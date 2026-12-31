//! The token each step of a generation selects.

use super::*;
use crate::output_constraints::{ConstraintRuntime, ConstraintStep};
use crate::sampling_plan::SamplingPlan;

/// What one generation selects its tokens with, step after step: its output
/// constraint, its sampling plan and its random stream. The generation loop,
/// the served sessions and the step path select through it, so the same request
/// gets the same tokens from all of them.
pub(crate) struct StepSelector {
    policy: SamplingPolicy,
    plan: Option<SamplingPlan>,
    constraint: Option<ConstraintRuntime>,
    rng_state: Option<SamplingRngState>,
}

/// A token selected and not committed yet.
pub(crate) struct SelectedToken {
    pub(crate) token_id: TokenId,
    pub(crate) token_index: usize,
    /// Why the generation ends once this token is committed.
    pub(crate) finish_reason: Option<FinishReason>,
    /// `device`, or `reference: <reason>`, when a sampling plan decided.
    pub(crate) plan: Option<String>,
}

impl StepSelector {
    /// Compiles the output constraint and builds the sampling plan of
    /// `request`. A grammar that is unsupported, over budget or without a
    /// vocabulary, or a plan the planner rejects, fails here, before any step.
    pub(crate) fn new(
        request: &GenerationRequest,
        policy: SamplingPolicy,
    ) -> Result<Self, InferenceApiError> {
        Ok(Self {
            policy,
            constraint: ConstraintRuntime::for_request(
                &request.parameters,
                &request.stop_conditions.eos.eos_token_ids,
            )?,
            plan: crate::generation::sampling_plan_for_request(request)?,
            rng_state: None,
        })
    }

    /// The request, without logits, that a Provider may select the next token
    /// or its candidates with on the Device, with the tokens that the output
    /// constraint allows. `None` when the step has to be selected from its
    /// logits: under a sampling plan, or when the constraint allows no token,
    /// which selecting reports.
    pub(crate) fn for_device(
        &mut self,
        request: &GenerationRequest,
        generated: &[TokenId],
    ) -> Option<SamplingRequest> {
        if self.plan.is_some() {
            return None;
        }
        let mut sampling = crate::generation::sampling_request_for(
            request,
            generated,
            Vec::new(),
            self.policy.clone(),
            None,
        )
        .ok()?;
        if let Some(constraint) = &mut self.constraint {
            sampling.allowed_token_mask = Some(constraint.allowed_tokens().ok()?);
        }
        Some(sampling)
    }

    /// Selects the token of `step`, which ran after `generated`. `for_device`
    /// is what the step was executed with. Takes the logits: a commit does not
    /// read them.
    pub(crate) fn select(
        &mut self,
        request: &GenerationRequest,
        generated: &[TokenId],
        step: &mut RuntimeModelExecutionStep,
        for_device: Option<SamplingRequest>,
    ) -> Result<SelectedToken, InferenceApiError> {
        self.decide(
            request,
            generated,
            &mut step.logits,
            step.device_selection.as_ref(),
            for_device,
        )
    }

    /// Selects the token of one logits row computed after `generated`: a
    /// verification row, or a step session's prefill or decode logits.
    pub(crate) fn select_row(
        &mut self,
        request: &GenerationRequest,
        generated: &[TokenId],
        mut logits: Vec<f32>,
    ) -> Result<SelectedToken, InferenceApiError> {
        self.decide(request, generated, &mut logits, None, None)
    }

    /// Selects a token from `logits`, or from what the Provider settled of them
    /// (`device_selection`) for the request `for_device` gave it.
    pub(crate) fn decide(
        &mut self,
        request: &GenerationRequest,
        generated: &[TokenId],
        logits: &mut Vec<f32>,
        device_selection: Option<&crate::sampling::DeviceSelection>,
        for_device: Option<SamplingRequest>,
    ) -> Result<SelectedToken, InferenceApiError> {
        let settled = (device_selection.zip(for_device)).filter(|_| self.plan.is_none());
        // What the Device settled already follows the constraint.
        if let (Some(constraint), None) = (&mut self.constraint, &settled) {
            constraint.mask_logits(logits)?;
        }
        let rng_state = self.rng_state.take();
        let mut decided_by = None;
        let (updated_rng_state, selected) = match (&self.plan, settled) {
            (Some(plan), _) => {
                let planned = crate::generation::decode_step_from_plan(
                    request,
                    plan,
                    generated,
                    std::mem::take(logits),
                    self.policy.clone(),
                    rng_state,
                )?;
                decided_by = Some(planned.plan);
                (planned.updated_rng_state, planned.step)
            }
            (None, Some((selection, mut sampling))) => {
                sampling.rng_state = rng_state;
                let (sampling, step) = crate::generation::decode_step_from_device_selection(
                    request, generated, &sampling, selection,
                )?;
                (sampling.updated_rng_state, step)
            }
            (None, None) => {
                let (sampling, step) = decode_step_from_sampling_with_rng(
                    request,
                    generated,
                    std::mem::take(logits),
                    self.policy.clone(),
                    rng_state,
                )?;
                (sampling.updated_rng_state, step)
            }
        };
        self.rng_state = updated_rng_state;
        let mut finish_reason = selected.finish_reason;
        if let Some(constraint) = &mut self.constraint
            && constraint.advance(selected.token_id)? == ConstraintStep::Finished
        {
            // EOS under a constraint ends the output even in an EOS mode that
            // does not stop on it.
            finish_reason = finish_reason.or(Some(FinishReason::EosToken));
        }
        Ok(SelectedToken {
            token_id: selected.token_id,
            token_index: selected.token_index,
            finish_reason,
            plan: decided_by,
        })
    }
}

/// `output` with the time its steps took: `decode_millis` is `None` when no
/// decode step ran.
pub(crate) fn with_step_times(
    mut output: GenerationOutput,
    prefill_millis: Option<u64>,
    decode_millis: Option<u64>,
) -> GenerationOutput {
    output.usage.prefill_duration_millis = prefill_millis;
    output.usage.decode_duration_millis = decode_millis;
    output.usage.tokens_per_second = measured_tokens_per_second(
        output.usage.generated_tokens,
        prefill_millis
            .unwrap_or(0)
            .saturating_add(decode_millis.unwrap_or(0)),
    );
    output
}
