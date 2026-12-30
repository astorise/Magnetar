//! Exact speculative generation (`verify-speculative-and-mtp-generation`).
//!
//! A draft source proposes up to `k` tokens from one request's own tokens. A
//! verification step runs the target once over the pending token plus those
//! drafts, accepts the longest prefix the target agrees with, and emits the
//! target's own selection after that prefix. The emitted tokens equal
//! target-only decoding, under greedy selection and under sampling.
//!
//! Why this is exact: row `i` of a pass holds the target's logits after the
//! committed tokens and the first `i` drafts. The target selects from the rows
//! in order, with the request's own selector and random stream, and stops at
//! the first selected token that differs from its draft. It never selects from
//! a later row. So the stream advances once per emitted token, and each token
//! is selected from the same logits and history as without drafts. For a draft
//! that does not depend on the stream this is rejection sampling with a one-hot
//! proposal: a draft is accepted with the probability the target gives it.
//!
//! This takes a row of a pass to equal the logits of the decode step it stands
//! for. A Provider that computes one row and several rows with Kernels that
//! round differently can select another token on a near-tie.
//!
//! KV rule: rows the target writes for drafts are written in place beyond the
//! committed row count. Only the pending token's row and the accepted drafts'
//! rows advance the committed count; rows of rejected drafts sit beyond it and
//! are overwritten by the next step, never read.
//!
//! This module is hardware-agnostic. The target is a [`VerifyTarget`]; the
//! extend-graph execution that backs it on a Component is not part of this
//! module. [`accept_stochastic`] is a separate host-side primitive for drafts
//! sampled from a draft model's own distribution.

use crate::draft_source::{DraftSource, DraftSourceError};
use crate::speculation_control::{SpeculationControlError, SpeculationController};
use crate::{FinishReason, GenerationUsage, TokenId};
use std::{error::Error, fmt};

/// Largest draft length accepted by validation. A verification step carries
/// `k + 1` rows, and the decode matmul Kernels serve up to eight rows per
/// weight read (`Q8_MATMUL_ROWS`), so `k` is capped at seven.
pub const MAX_SPECULATIVE_DRAFT_TOKENS: usize = 7;

/// Largest n-gram length a draft source may match.
pub const MAX_NGRAM_LENGTH: usize = 8;

/// Number of speculative steps before the acceptance fallback is evaluated.
pub const ACCEPTANCE_WINDOW_STEPS: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftSourceKind {
    /// Suffix match over the request's prompt and generated tokens.
    NGram { max_ngram: usize },
}

/// Environment variable that mirrors the speculation disable control for CI.
/// Any of `1`, `true`, `yes` or `on` (case-insensitive) turns speculation off
/// for every session created in the process, whatever its settings say.
pub const SPECULATION_DISABLE_ENV: &str = "MAGNETAR_DISABLE_SPECULATION";

/// Speculation controls. Disabled by default; a Model Instance or request
/// enables it with a maximum draft length.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeculationSettings {
    pub enabled: bool,
    pub source: DraftSourceKind,
    /// Maximum drafts per verification step (`k`), at most
    /// [`MAX_SPECULATIVE_DRAFT_TOKENS`].
    pub max_draft_tokens: usize,
    /// Once [`ACCEPTANCE_WINDOW_STEPS`] steps have run, a request whose
    /// accepted/drafted ratio falls below this value stops speculating.
    pub min_acceptance_rate: f32,
}

impl Default for SpeculationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            source: DraftSourceKind::NGram { max_ngram: 3 },
            max_draft_tokens: 4,
            min_acceptance_rate: 0.25,
        }
    }
}

impl SpeculationSettings {
    /// Applies the environment disable switch. `value` is the raw content of
    /// [`SPECULATION_DISABLE_ENV`]; a truthy value turns speculation off and
    /// any other value (or none) leaves the settings unchanged.
    pub fn with_disable_override(mut self, value: Option<&str>) -> Self {
        let disabled = value.is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        if disabled {
            self.enabled = false;
        }
        self
    }

    pub fn validate(&self) -> Result<(), SpeculationError> {
        if !self.enabled {
            return Ok(());
        }
        if self.max_draft_tokens == 0 || self.max_draft_tokens > MAX_SPECULATIVE_DRAFT_TOKENS {
            return Err(SpeculationError::SettingsInvalid {
                message: format!(
                    "max draft tokens must be between 1 and {MAX_SPECULATIVE_DRAFT_TOKENS}"
                ),
            });
        }
        match self.source {
            DraftSourceKind::NGram { max_ngram } => {
                if max_ngram == 0 || max_ngram > MAX_NGRAM_LENGTH {
                    return Err(SpeculationError::SettingsInvalid {
                        message: format!("n-gram length must be between 1 and {MAX_NGRAM_LENGTH}"),
                    });
                }
            }
        }
        if !self.min_acceptance_rate.is_finite() || !(0.0..=1.0).contains(&self.min_acceptance_rate)
        {
            return Err(SpeculationError::SettingsInvalid {
                message: "minimum acceptance rate must be finite and within 0..=1".into(),
            });
        }
        Ok(())
    }

    /// Whether a request under these settings speculates. Any selection,
    /// greedy or sampled, can be verified.
    pub fn applies_to(&self) -> bool {
        self.enabled
    }
}

/// Per-request speculation counts, reported with usage.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SpeculationStats {
    pub steps: u64,
    pub target_only_steps: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub generated_tokens: u64,
}

impl SpeculationStats {
    /// Accepted over drafted tokens, or `None` before any draft was proposed.
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.drafted_tokens > 0)
            .then_some(self.accepted_tokens as f64 / self.drafted_tokens as f64)
    }
}

/// The fewest tokens a suffix must repeat before drafts follow from it, for a
/// source that may match as many. After one or two repeated tokens the next one
/// is too often another: over recorded answers of a chat model, such drafts cost
/// more than they save (`tools/draft_rule_replay.py`).
pub const MIN_NGRAM_MATCH: usize = 3;

/// Stage 1 draft source: no model, host-side suffix match.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NgramDraftSource {
    max_ngram: usize,
}

impl NgramDraftSource {
    pub fn new(max_ngram: usize) -> Result<Self, SpeculationError> {
        if max_ngram == 0 || max_ngram > MAX_NGRAM_LENGTH {
            return Err(SpeculationError::SettingsInvalid {
                message: format!("n-gram length must be between 1 and {MAX_NGRAM_LENGTH}"),
            });
        }
        Ok(Self { max_ngram })
    }

    /// Proposes up to `k` tokens that followed the most recent earlier
    /// occurrence of the longest suffix of `history` that occurs earlier.
    ///
    /// The suffix is tried from `max_ngram` tokens down to [`MIN_NGRAM_MATCH`],
    /// or at `max_ngram` alone when it is shorter. The occurrence must start
    /// before the suffix itself, so it always has at least one following token.
    /// Returns an empty vector when nothing matches.
    pub fn propose(&self, history: &[TokenId], k: usize) -> Vec<TokenId> {
        let len = history.len();
        if k == 0 || len < 2 {
            return Vec::new();
        }
        let shortest = self.max_ngram.min(MIN_NGRAM_MATCH);
        for n in (shortest..=self.max_ngram.min(len - 1)).rev() {
            let suffix = &history[len - n..];
            let found = (0..len - n)
                .rev()
                .find(|&start| &history[start..start + n] == suffix);
            if let Some(start) = found {
                let begin = start + n;
                let end = (begin + k).min(len);
                return history[begin..end].to_vec();
            }
        }
        Vec::new()
    }
}

/// Outcome of the verification of one step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DraftAcceptance {
    /// Length of the accepted draft prefix (`j`).
    pub accepted_drafts: usize,
    /// The `j` accepted drafts followed by the target's selection after them.
    /// Always `j + 1` tokens long.
    pub emitted: Vec<TokenId>,
}

/// Acceptance of the target's selections. `selections[i]` is the target's
/// choice after the pending token and drafts `0..i`. The selections end at the
/// first one that differs from its draft; when none differs, there is one more
/// selection than drafts. Any other length is refused.
pub fn accept_selected(
    drafts: &[TokenId],
    selections: &[TokenId],
) -> Result<DraftAcceptance, SpeculationError> {
    let accepted_drafts = drafts
        .iter()
        .zip(selections)
        .take_while(|(draft, selected)| draft == selected)
        .count();
    if selections.len() != accepted_drafts + 1 {
        return Err(SpeculationError::ShapeMismatch {
            message: format!(
                "verification returned {} selections for {} drafts of which {accepted_drafts} match; expected {}",
                selections.len(),
                drafts.len(),
                accepted_drafts + 1
            ),
        });
    }
    let mut emitted = drafts[..accepted_drafts].to_vec();
    emitted.push(selections[accepted_drafts]);
    Ok(DraftAcceptance {
        accepted_drafts,
        emitted,
    })
}

/// Outcome of stochastic (rejection-sampling) verification of one step.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticAcceptance {
    pub accepted_drafts: usize,
    /// Accepted drafts, then either the residual sample at the first
    /// rejection or the bonus sample from the target after the last draft.
    pub emitted: Vec<TokenId>,
}

/// Rejection sampling that preserves the target distribution.
///
/// `draft_probs[i]` is the distribution the draft `drafts[i]` was sampled
/// from; `target_probs[i]` is the target distribution at the same position,
/// and `target_probs` has one extra row for the bonus token. Each row is over
/// the full vocabulary. A deterministic draft is passed as a one-hot row.
/// `uniform` yields values in `[0, 1)`.
pub fn accept_stochastic(
    drafts: &[TokenId],
    draft_probs: &[Vec<f32>],
    target_probs: &[Vec<f32>],
    uniform: &mut impl FnMut() -> f64,
) -> Result<StochasticAcceptance, SpeculationError> {
    if draft_probs.len() != drafts.len() || target_probs.len() != drafts.len() + 1 {
        return Err(SpeculationError::ShapeMismatch {
            message:
                "stochastic verification needs one draft row per draft and one extra target row"
                    .into(),
        });
    }
    let vocabulary = target_probs.first().map_or(0, Vec::len);
    for row in draft_probs.iter().chain(target_probs) {
        validate_distribution(row, vocabulary)?;
    }
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    for (index, &draft) in drafts.iter().enumerate() {
        let draft_index = draft as usize;
        let q = draft_probs[index][draft_index];
        if q <= 0.0 {
            return Err(SpeculationError::ProbabilityInvalid {
                message: format!(
                    "draft token {draft} has zero probability under its draft distribution"
                ),
            });
        }
        let p = target_probs[index][draft_index];
        let ratio = (p / q).min(1.0);
        if uniform() < f64::from(ratio) {
            emitted.push(draft);
            continue;
        }
        let residual: Vec<f32> = target_probs[index]
            .iter()
            .zip(&draft_probs[index])
            .map(|(target, draft)| (target - draft).max(0.0))
            .collect();
        let token = if residual.iter().sum::<f32>() > 0.0 {
            sample_from(&residual, uniform())
        } else {
            sample_from(&target_probs[index], uniform())
        };
        emitted.push(token);
        return Ok(StochasticAcceptance {
            accepted_drafts: index,
            emitted,
        });
    }
    let bonus = sample_from(&target_probs[drafts.len()], uniform());
    emitted.push(bonus);
    Ok(StochasticAcceptance {
        accepted_drafts: drafts.len(),
        emitted,
    })
}

fn validate_distribution(row: &[f32], vocabulary: usize) -> Result<(), SpeculationError> {
    if row.len() != vocabulary || row.is_empty() {
        return Err(SpeculationError::ShapeMismatch {
            message: "probability rows must share one non-empty vocabulary length".into(),
        });
    }
    if row.iter().any(|value| !value.is_finite() || *value < 0.0) {
        return Err(SpeculationError::ProbabilityInvalid {
            message: "probabilities must be finite and non-negative".into(),
        });
    }
    let total: f32 = row.iter().sum();
    if !(0.999..=1.001).contains(&total) {
        return Err(SpeculationError::ProbabilityInvalid {
            message: format!("probability row sums to {total}, expected 1"),
        });
    }
    Ok(())
}

/// Inverse-CDF sample from an unnormalized non-negative row.
fn sample_from(weights: &[f32], uniform: f64) -> TokenId {
    let total: f64 = weights.iter().map(|value| f64::from(*value)).sum();
    let target = uniform * total;
    let mut cumulative = 0.0_f64;
    let mut last_positive = 0;
    for (index, weight) in weights.iter().enumerate() {
        if *weight > 0.0 {
            last_positive = index;
        }
        cumulative += f64::from(*weight);
        if target < cumulative {
            return index as TokenId;
        }
    }
    last_positive as TokenId
}

/// The target side of a verification step.
pub trait VerifyTarget {
    /// Runs the whole prompt, commits its rows, and returns the target's
    /// selection after its last row: the session's first pending token.
    fn prefill(&mut self, prompt: &[TokenId]) -> Result<TokenId, String>;

    /// Runs the target over `tokens`, whose positions start at
    /// `committed_rows`. The rows are written in place beyond the committed
    /// count and are not committed by this call.
    ///
    /// Returns the target's selections after the input tokens, in order, up to
    /// and including the first one that differs from the next input token; all
    /// of them when none differs. A target with a random stream must not select
    /// from a later row, so the stream advances once per returned token.
    fn verify(&mut self, committed_rows: usize, tokens: &[TokenId])
    -> Result<Vec<TokenId>, String>;

    /// Commits the verification that just ran: the pending token's row and the
    /// first `accepted.len()` drafts' rows are kept, and `next` (the target's
    /// correction) becomes the pending token, whose row the next verification
    /// writes. Called once per successful verification, after acceptance.
    fn commit_verified(&mut self, accepted: &[TokenId], next: TokenId) -> Result<(), String>;
}

/// What one speculative step did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeculativeStepReport {
    pub drafted: usize,
    pub accepted: usize,
    pub emitted: Vec<TokenId>,
    pub finish_reason: Option<FinishReason>,
}

/// Final output of a speculative generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeculativeOutput {
    pub generated_token_ids: Vec<TokenId>,
    pub finish_reason: FinishReason,
    pub stats: SpeculationStats,
}

impl SpeculativeOutput {
    /// Usage for this generation, with the drafted/accepted counts in
    /// [`GenerationUsage::speculation`]. Timing fields are left unset: this
    /// module does not measure them.
    pub fn usage(&self, prompt_tokens: usize) -> GenerationUsage {
        let mut usage = GenerationUsage::new(
            prompt_tokens,
            self.generated_token_ids.len(),
            self.finish_reason,
        );
        usage.speculation = Some(self.stats);
        usage
    }
}

/// One generation of one request with speculation.
///
/// The session owns the request's history, committed row count and pending
/// token. Draft sources receive only this history. A failed verification
/// leaves every field unchanged.
#[derive(Clone, Debug)]
pub struct SpeculativeSession {
    settings: SpeculationSettings,
    max_new_tokens: usize,
    eos_token_ids: Vec<TokenId>,
    history: Vec<TokenId>,
    generated: Vec<TokenId>,
    committed_rows: usize,
    pending: Option<TokenId>,
    draft_length: usize,
    finish_reason: Option<FinishReason>,
    stats: SpeculationStats,
    prefilled: bool,
    /// Opt-in adaptive control. When set, it replaces the inline `adapt` rule
    /// and can move the session to target-only for the rest of the request.
    controller: Option<SpeculationController>,
    /// Whether the session speculated when the controller was attached. A
    /// session disabled by its settings or the kill switch stays target-only
    /// whatever the controller later reports.
    controller_eligible: bool,
}

impl SpeculativeSession {
    /// Starts a session. It speculates when `settings` enable it, and every
    /// step is target-only otherwise. How a token is selected is the target's
    /// business.
    pub fn new(
        prompt: &[TokenId],
        settings: SpeculationSettings,
        max_new_tokens: usize,
        eos_token_ids: Vec<TokenId>,
    ) -> Result<Self, SpeculationError> {
        let settings =
            settings.with_disable_override(std::env::var(SPECULATION_DISABLE_ENV).ok().as_deref());
        settings.validate()?;
        if prompt.is_empty() {
            return Err(SpeculationError::SettingsInvalid {
                message: "prompt must not be empty".into(),
            });
        }
        if max_new_tokens == 0 {
            return Err(SpeculationError::SettingsInvalid {
                message: "max new tokens must be greater than zero".into(),
            });
        }
        let draft_length = if settings.applies_to() {
            settings.max_draft_tokens
        } else {
            0
        };
        Ok(Self {
            settings,
            max_new_tokens,
            eos_token_ids,
            history: prompt.to_vec(),
            generated: Vec::new(),
            committed_rows: 0,
            pending: None,
            draft_length,
            finish_reason: None,
            stats: SpeculationStats::default(),
            prefilled: false,
            controller: None,
            controller_eligible: false,
        })
    }

    /// Hands the draft length to `controller` (opt-in). The controller replaces
    /// the inline adaptation rule for this session. A session whose settings
    /// do not speculate stays target-only whatever the controller says. The
    /// controller's largest rung must not exceed the settings' draft bound.
    pub fn with_controller(
        mut self,
        controller: SpeculationController,
    ) -> Result<Self, SpeculationError> {
        let bound = controller.ladder().rungs().last().copied().unwrap_or(0);
        if bound > self.settings.max_draft_tokens {
            return Err(SpeculationError::SettingsInvalid {
                message: format!(
                    "controller draft bound {bound} exceeds the session bound {}",
                    self.settings.max_draft_tokens
                ),
            });
        }
        self.controller_eligible = self.draft_length > 0;
        if self.controller_eligible {
            self.draft_length = controller.draft_length();
        }
        self.controller = Some(controller);
        Ok(self)
    }

    /// The controller that drives this session, when one was attached.
    pub fn controller(&self) -> Option<&SpeculationController> {
        self.controller.as_ref()
    }

    pub fn committed_rows(&self) -> usize {
        self.committed_rows
    }

    pub fn generated(&self) -> &[TokenId] {
        &self.generated
    }

    pub fn pending(&self) -> Option<TokenId> {
        self.pending
    }

    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.finish_reason
    }

    pub fn stats(&self) -> SpeculationStats {
        self.stats
    }

    /// The current adaptive draft length; zero once speculation is off.
    pub fn draft_length(&self) -> usize {
        self.draft_length
    }

    /// Runs the prompt through the target and emits its first token. Prompt
    /// rows are committed; prefill is never speculated.
    pub fn prefill(&mut self, target: &mut impl VerifyTarget) -> Result<(), SpeculationError> {
        if self.prefilled {
            return Err(SpeculationError::Unsupported {
                message: "prefill already ran for this session".into(),
            });
        }
        let prompt_len = self.history.len();
        let first = target
            .prefill(&self.history)
            .map_err(|message| SpeculationError::Target { message })?;
        self.prefilled = true;
        self.committed_rows = prompt_len;
        self.emit(first);
        self.stats.generated_tokens = self.generated.len() as u64;
        self.pending = (self.finish_reason.is_none()).then_some(first);
        Ok(())
    }

    /// One verification step. Speculates with the current draft length when
    /// the session is still speculating, and is target-only otherwise.
    pub fn step(
        &mut self,
        target: &mut impl VerifyTarget,
        drafter: &NgramDraftSource,
    ) -> Result<SpeculativeStepReport, SpeculationError> {
        let mut source = *drafter;
        self.step_with_source(target, &mut source)
    }

    /// One verification step whose drafts come from `source`. The source is
    /// told the accepted count after the commit (see [`DraftSource`]). A
    /// finished session proposes nothing, so a stateful source is not fed.
    pub fn step_with_source(
        &mut self,
        target: &mut impl VerifyTarget,
        source: &mut dyn DraftSource,
    ) -> Result<SpeculativeStepReport, SpeculationError> {
        if !self.prefilled {
            return Err(SpeculationError::Unsupported {
                message: "step called before prefill".into(),
            });
        }
        if self.pending.is_none() {
            return self.verify_drafts(target, Vec::new(), None);
        }
        let remaining = self.max_new_tokens - self.generated.len();
        let k = self.draft_length.min(remaining.saturating_sub(1));
        let drafts = source
            .propose(&self.history, k)
            .map_err(SpeculationError::from)?;
        self.verify_drafts(target, drafts, Some(source))
    }

    /// Prefill, then steps with `source` until a stop condition.
    pub fn run_with_source(
        mut self,
        target: &mut impl VerifyTarget,
        source: &mut dyn DraftSource,
    ) -> Result<SpeculativeOutput, SpeculationError> {
        if !self.prefilled {
            self.prefill(target)?;
        }
        while self.finish_reason.is_none() {
            self.step_with_source(target, source)?;
        }
        Ok(SpeculativeOutput {
            generated_token_ids: self.generated.clone(),
            finish_reason: self.finish_reason.unwrap_or(FinishReason::Error),
            stats: self.stats,
        })
    }

    /// One verification step over drafts the caller gives, as [`Self::step`]
    /// does with its n-gram drafts. Drafts past the remaining budget are
    /// dropped, so the step never commits more than the budget allows.
    pub fn step_with_drafts(
        &mut self,
        target: &mut impl VerifyTarget,
        mut drafts: Vec<TokenId>,
    ) -> Result<SpeculativeStepReport, SpeculationError> {
        if !self.prefilled {
            return Err(SpeculationError::Unsupported {
                message: "step called before prefill".into(),
            });
        }
        let remaining = self.max_new_tokens - self.generated.len();
        drafts.truncate(remaining.saturating_sub(1));
        self.verify_drafts(target, drafts, None)
    }

    fn verify_drafts(
        &mut self,
        target: &mut impl VerifyTarget,
        drafts: Vec<TokenId>,
        source: Option<&mut dyn DraftSource>,
    ) -> Result<SpeculativeStepReport, SpeculationError> {
        let Some(pending) = self.pending else {
            return Ok(SpeculativeStepReport {
                drafted: 0,
                accepted: 0,
                emitted: Vec::new(),
                finish_reason: self.finish_reason,
            });
        };
        let mut input = Vec::with_capacity(drafts.len() + 1);
        input.push(pending);
        input.extend_from_slice(&drafts);
        let selections = target
            .verify(self.committed_rows, &input)
            .map_err(|message| SpeculationError::Target { message })?;
        let acceptance = accept_selected(&drafts, &selections)?;
        // The target commits the accepted rows and takes the correction as
        // its pending token. If it refuses, this session changes nothing.
        let correction =
            *acceptance
                .emitted
                .last()
                .ok_or_else(|| SpeculationError::ShapeMismatch {
                    message: "acceptance emitted no selection".into(),
                })?;
        target
            .commit_verified(&drafts[..acceptance.accepted_drafts], correction)
            .map_err(|message| SpeculationError::Target { message })?;
        // Verification and commit succeeded: only from here does session state change.
        self.committed_rows += acceptance.accepted_drafts + 1;

        let generated_before = self.generated.len();
        for token in &acceptance.emitted {
            if self.finish_reason.is_some() {
                break;
            }
            self.emit(*token);
        }
        let emitted = self.generated[generated_before..].to_vec();
        self.pending = if self.finish_reason.is_none() {
            emitted.last().copied()
        } else {
            None
        };

        let drafted = drafts.len();
        self.stats.steps += 1;
        self.stats.drafted_tokens += drafted as u64;
        self.stats.accepted_tokens += acceptance.accepted_drafts as u64;
        self.stats.generated_tokens += emitted.len() as u64;
        if drafted == 0 {
            self.stats.target_only_steps += 1;
        }
        match self.controller.as_mut() {
            Some(controller) => {
                controller
                    .observe_step(drafted, acceptance.accepted_drafts)
                    .map_err(SpeculationError::from)?;
                self.draft_length = if self.controller_eligible {
                    controller.draft_length()
                } else {
                    0
                };
            }
            None => self.adapt(drafted, acceptance.accepted_drafts),
        }
        // The target has committed, so the source keeps pace with it: a
        // stateful source trims to the accepted prefix here.
        if let Some(source) = source {
            source
                .sync_after_verify(acceptance.accepted_drafts)
                .map_err(SpeculationError::from)?;
        }

        Ok(SpeculativeStepReport {
            drafted,
            accepted: acceptance.accepted_drafts,
            emitted,
            finish_reason: self.finish_reason,
        })
    }

    /// Prefill, then steps until a stop condition.
    pub fn run(
        self,
        target: &mut impl VerifyTarget,
        drafter: &NgramDraftSource,
    ) -> Result<SpeculativeOutput, SpeculationError> {
        let mut source = *drafter;
        self.run_with_source(target, &mut source)
    }

    fn emit(&mut self, token: TokenId) {
        if self.eos_token_ids.contains(&token) {
            self.finish_reason = Some(FinishReason::EosToken);
            return;
        }
        self.generated.push(token);
        self.history.push(token);
        if self.generated.len() >= self.max_new_tokens {
            self.finish_reason = Some(FinishReason::MaxNewTokens);
        }
    }

    fn adapt(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            if accepted == drafted && self.draft_length < self.settings.max_draft_tokens {
                self.draft_length += 1;
            } else if accepted * 2 < drafted && self.draft_length > 1 {
                self.draft_length -= 1;
            }
        }
        if self.stats.steps >= ACCEPTANCE_WINDOW_STEPS
            && self
                .stats
                .acceptance_rate()
                .is_some_and(|rate| rate < f64::from(self.settings.min_acceptance_rate))
        {
            self.draft_length = 0;
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpeculationError {
    SettingsInvalid {
        message: String,
    },
    ShapeMismatch {
        message: String,
    },
    ProbabilityInvalid {
        message: String,
    },
    Target {
        message: String,
    },
    Unsupported {
        message: String,
    },
    /// A draft source refused or failed (tokenizer mismatch, decoder or KV).
    Draft {
        message: String,
    },
}

impl fmt::Display for SpeculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SettingsInvalid { message } => {
                write!(f, "speculation settings invalid: {message}")
            }
            Self::ShapeMismatch { message } => write!(f, "speculation shape mismatch: {message}"),
            Self::ProbabilityInvalid { message } => {
                write!(f, "speculation probability invalid: {message}")
            }
            Self::Target { message } => write!(f, "speculation target failed: {message}"),
            Self::Unsupported { message } => write!(f, "speculation unsupported: {message}"),
            Self::Draft { message } => write!(f, "speculation draft source: {message}"),
        }
    }
}

impl Error for SpeculationError {}

impl From<DraftSourceError> for SpeculationError {
    fn from(error: DraftSourceError) -> Self {
        Self::Draft {
            message: error.to_string(),
        }
    }
}

impl From<SpeculationControlError> for SpeculationError {
    fn from(error: SpeculationControlError) -> Self {
        match error {
            SpeculationControlError::Settings(inner) => inner,
            other => Self::ShapeMismatch {
                message: other.to_string(),
            },
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
