//! Speculation in a served session: its drafts run in one pass while no other
//! session could share the step, and the tokens a pass verified are delivered
//! one per step.

use std::collections::VecDeque;

use super::*;
use crate::first_native_runtime::reuse::{
    control_failed, speculation_failed, speculation_for_request,
};
use crate::generation::{GenerationDiagnostic, GenerationDiagnosticKind};
use crate::inference_api::SelectedToken;
use crate::speculation_control::SpeculationController;
use crate::speculative_generation::{
    DraftSourceKind, NgramDraftSource, SPECULATION_DISABLE_ENV, SpeculationStats,
};

/// What a served session whose request speculates keeps between its steps.
pub(super) struct ServedDrafts {
    source: NgramDraftSource,
    controller: SpeculationController,
    /// The prompt and the committed tokens, where drafts are looked up.
    history: Vec<TokenId>,
    /// Committed tokens still to be delivered, oldest first.
    ahead: VecDeque<SelectedToken>,
    stats: SpeculationStats,
    /// Whether the model was asked if it verifies drafts for this session.
    asked: bool,
    /// Why the session runs without drafts, once it does.
    refusal: Option<GenerationDiagnostic>,
}

impl ServedDrafts {
    /// For a request that speculates over `prompt`; `None` for any other.
    pub(super) fn for_request(
        parameters: &GenerationParameters,
        prompt: &[TokenId],
    ) -> Result<Option<Self>, InferenceApiError> {
        let disabled = std::env::var(SPECULATION_DISABLE_ENV).ok();
        let settings = speculation_for_request(&parameters.speculation, disabled.as_deref());
        if !settings.enabled {
            return Ok(None);
        }
        let DraftSourceKind::NGram { max_ngram } = settings.source;
        Ok(Some(Self {
            source: NgramDraftSource::new(max_ngram).map_err(speculation_failed)?,
            controller: SpeculationController::for_request(&settings).map_err(control_failed)?,
            history: prompt.to_vec(),
            ahead: VecDeque::new(),
            stats: SpeculationStats::default(),
            asked: false,
            refusal: None,
        }))
    }

    /// Takes the next token an earlier pass verified.
    pub(super) fn next_ahead(&mut self) -> Option<SelectedToken> {
        self.ahead.pop_front()
    }

    pub(super) fn has_ahead(&self) -> bool {
        !self.ahead.is_empty()
    }

    /// Whether nothing has made the session give up its drafts.
    pub(super) fn may_verify(&self) -> bool {
        self.refusal.is_none()
    }

    /// Counts a step that ran without drafts.
    pub(super) fn count_plain_step(&mut self) {
        self.stats.steps += 1;
        self.stats.target_only_steps += 1;
    }

    /// Adds what the drafts did to the output of the session. Those a pass
    /// accepted and the session never gave do not count as accepted.
    pub(super) fn report(self, output: &mut GenerationOutput) {
        if self.refusal.is_none() || self.stats.drafted_tokens > 0 {
            // The last token of a pass is not a draft.
            let never_given = self.ahead.len().saturating_sub(1) as u64;
            output.usage.speculation = Some(SpeculationStats {
                accepted_tokens: self.stats.accepted_tokens - never_given,
                generated_tokens: output.generated_token_ids.len() as u64,
                ..self.stats
            });
        }
        output.diagnostics.extend(self.refusal);
    }

    /// Runs one pass over the drafts of `step`, selects from its rows as the
    /// generation loop would step after step, and commits what was selected.
    /// Returns the first token; the others wait for the next steps. `None`
    /// when there is nothing to verify: the session then runs a decode step.
    pub(super) fn verify(
        &mut self,
        model: &mut ProductionLoadedModel,
        step: &mut FirstNativeStepSession,
        selector: &mut StepSelector,
    ) -> Result<Option<SelectedToken>, InferenceApiError> {
        if !std::mem::replace(&mut self.asked, true) {
            self.refusal = match model.speculation_refusal(step) {
                // The loop refuses the request. This one has begun its answer.
                Err(InferenceApiError::Unsupported { reason }) => Some(target_only(reason)),
                asked => asked?,
            };
        }
        if self.refusal.is_some() {
            return Ok(None);
        }
        let known = self.history.len() - step.request.input_token_ids.len();
        self.history.extend_from_slice(&step.committed[known..]);
        // The last token of a pass is the model's own choice, never a draft.
        let room = (step.request.max_new_tokens - step.committed.len()).saturating_sub(1);
        let drafts = self
            .source
            .propose(&self.history, self.controller.draft_length().min(room));
        if drafts.is_empty() {
            return Ok(None);
        }
        let rows = match model.step_verify(step, &drafts) {
            Ok(rows) => rows,
            // Nothing was selected or committed: the answer goes on without
            // drafts, unless the model closed the session.
            Err(error) if step.phase() == FirstNativeStepPhase::Committed => {
                self.refusal = Some(target_only(format!("a verification pass failed: {error}")));
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let mut generated = step.committed.clone();
        let mut accepted = 0;
        for (index, row) in rows.into_iter().enumerate() {
            let selected = selector.select_row(&step.request, &generated, row)?;
            let token = selected.token_id;
            let goes_on = selected.finish_reason.is_none() && drafts.get(index) == Some(&token);
            self.ahead.push_back(selected);
            if !goes_on {
                model.step_commit_verified(step, accepted, token)?;
                break;
            }
            accepted += 1;
            generated.push(token);
        }
        self.stats.steps += 1;
        self.stats.drafted_tokens += drafts.len() as u64;
        self.stats.accepted_tokens += accepted as u64;
        self.controller
            .observe_step(drafts.len(), accepted)
            .map_err(control_failed)?;
        Ok(self.ahead.pop_front())
    }
}

/// What the result says of a session that stopped drafting for `reason`.
fn target_only(reason: String) -> GenerationDiagnostic {
    GenerationDiagnostic {
        kind: GenerationDiagnosticKind::SpeculationUnsupported,
        message: format!("{reason}; generation continued target-only"),
    }
}
