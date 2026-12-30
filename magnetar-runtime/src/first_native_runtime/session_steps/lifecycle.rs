//! Step session lifecycle: begin, the prefill, decode, commit, finish and cancel steps.

use super::*;
use crate::kernel_registry::RevocationInFlightPolicy;

impl ProductionLoadedModel {
    /// Begins a step session: validates and tokenizes the prompt, opens an
    /// inference session and prepares the plans its steps run against. No KV
    /// is written until the first prefill step.
    pub fn begin_step_session(
        &mut self,
        prompt: PromptInput,
        max_new_tokens: usize,
    ) -> Result<FirstNativeStepSession, InferenceApiError> {
        self.begin_step_session_in_scope(prompt, max_new_tokens, None)
    }

    /// [`Self::begin_step_session`] under a sharing scope: sessions begun with
    /// the same `scope` key may reuse each other's prefix rows
    /// (`step_prefill_from_prefix`); any other pairing is a safe miss.
    pub fn begin_step_session_in_scope(
        &mut self,
        prompt: PromptInput,
        max_new_tokens: usize,
        scope: Option<&str>,
    ) -> Result<FirstNativeStepSession, InferenceApiError> {
        let prepared = self.prepare_generation(
            ProductionGenerationRequest {
                prompt,
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(max_new_tokens),
                max_generation_millis: None,
            },
            None,
        )?;
        let sequence = STEP_SESSION_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut request = prepared.generation_request;
        request.request_id = GenerationRequestId::new(format!("step-session-{sequence}"))?;
        let selection = request.parameters.clone();
        Ok(FirstNativeStepSession {
            session: prepared.session,
            request,
            plans: prepared.prepared_plans,
            phase: FirstNativeStepPhase::Open,
            committed: Vec::new(),
            staged: None,
            span_length: None,
            pending: None,
            verify: None,
            scope: scope.map(str::to_owned),
            selection,
            pinned_dispatched: BTreeMap::new(),
        })
    }

    /// Prefill step over the whole prompt. Returns the logits of the last
    /// prompt row; the caller picks a token and commits it.
    pub fn step_prefill(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<Vec<f32>, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Open], "prefill")?;
        let step = self.run_step(session, StepKind::Prefill, false)?;
        Ok(park_step(
            session,
            step,
            FirstNativeStepPhase::PrefillPending,
        ))
    }

    /// Decode step: feeds the last committed token and returns the logits of
    /// the next position. The step writes one KV row once its token commits.
    pub fn step_decode(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<Vec<f32>, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "decode")?;
        let step = self.run_step(session, StepKind::Decode, true)?;
        Ok(park_step(
            session,
            step,
            FirstNativeStepPhase::DecodePending,
        ))
    }

    /// Commits `token` as the outcome of the pending prefill or decode step.
    /// A prefill commits the prompt's KV rows; a decode commits one row.
    pub fn step_commit(
        &mut self,
        session: &mut FirstNativeStepSession,
        token: TokenId,
    ) -> Result<(), InferenceApiError> {
        require_phase(
            session,
            &[
                FirstNativeStepPhase::PrefillPending,
                FirstNativeStepPhase::DecodePending,
            ],
            "commit",
        )?;
        // A revocation between the step and its commit refuses the token under
        // the policy, as it refuses the step before it runs.
        self.refuse_revoked(session)?;
        let step = session
            .pending
            .take()
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "commit has no pending step".into(),
            })?;
        let engine = self.step_engine()?;
        if let Err(error) = engine.commit_generation_step(
            &mut self.runtime,
            &session.request,
            &session.committed,
            token,
            &step,
        ) {
            // The engine keeps the pending KV for a retry or for cleanup.
            session.pending = Some(step);
            return Err(error);
        }
        session.committed.push(token);
        session.phase = FirstNativeStepPhase::Committed;
        Ok(())
    }

    /// Finishes a session whose tokens are all committed, releasing its KV.
    pub fn step_finish(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "finish")?;
        self.close_step_session(session)
    }

    /// Cancels a session at any point before it is closed, discarding its
    /// pending step and releasing its staged, committed and pending KV.
    pub fn step_cancel(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        require_phase(
            session,
            &[
                FirstNativeStepPhase::Open,
                FirstNativeStepPhase::Prefilling,
                FirstNativeStepPhase::PrefillPending,
                FirstNativeStepPhase::Committed,
                FirstNativeStepPhase::DecodePending,
                FirstNativeStepPhase::VerifyPending,
            ],
            "cancel",
        )?;
        session.pending = None;
        session.verify = None;
        session.staged = None;
        self.close_step_session(session)
    }

    pub(super) fn step_engine(
        &self,
    ) -> Result<SharedRuntimeModelExecutionEngine, InferenceApiError> {
        self.runtime
            .model_execution_engine()
            .cloned()
            .ok_or_else(|| InferenceApiError::ProviderUnavailable {
                reason: "no Runtime generation executor is registered".into(),
            })
    }

    /// Runs one prefill or decode step against the session's plan for it,
    /// bracketed in the phase ledger like the generation loop's steps.
    pub(super) fn run_step(
        &mut self,
        session: &mut FirstNativeStepSession,
        kind: StepKind,
        decode: bool,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        self.refuse_revoked(session)?;
        let engine = self.step_engine()?;
        if decode {
            // As the generation loop does before each decode, let the engine
            // advance the decode plan to this step's history position.
            engine.prepare_decode_step(
                &mut self.runtime,
                &session.request,
                &session.committed,
                &mut session.plans.decode,
            )?;
        }
        self.runtime.phase_ledger_mut().begin_step(kind);
        let result = if decode {
            engine.execute_generation_step(
                &mut self.runtime,
                &session.request,
                &session.committed,
                Some(&mut session.plans.decode),
            )
        } else {
            engine.execute_generation_step(
                &mut self.runtime,
                &session.request,
                &[],
                Some(&mut session.plans.prefill),
            )
        };
        self.runtime.phase_ledger_mut().end_step();
        result
    }

    /// Called before a step of `session` runs. If a kernel of its pins was
    /// revoked and the policy does not let it complete, the session is closed
    /// and the step refused. The pins decide, not the plans: rows the kernel
    /// already computed count too.
    pub(super) fn refuse_revoked(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        let registry = self.runtime.kernel_registry();
        let epoch = registry.revocation_epoch();
        let plans = &session.plans;
        if plans.prefill.revocation_epoch == epoch && plans.decode.revocation_epoch == epoch {
            return Ok(());
        }
        // Both plans are checked: each carries its own pin set, and a step
        // runs against the plan it names, so a kernel pinned by either counts.
        let Some(kernel) = registry
            .revoked_kernel_in(&plans.prefill.pin_set)
            .or_else(|| registry.revoked_kernel_in(&plans.decode.pin_set))
        else {
            return Ok(());
        };
        let refusal = match self.runtime.runtime_config().kernel_revocation_in_flight {
            RevocationInFlightPolicy::AllowToComplete => return Ok(()),
            RevocationInFlightPolicy::CancelIfSafe => InferenceApiError::GenerationCancelled,
            RevocationInFlightPolicy::FailClosed | RevocationInFlightPolicy::ProviderSpecific => {
                InferenceApiError::KernelRevoked {
                    kernel: kernel.to_owned(),
                }
            }
        };
        // The refusal is what the caller has to see, not a release failure.
        let _ = self.step_cancel(session);
        Err(refusal)
    }

    pub(super) fn close_step_session(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        let engine = self.step_engine()?;
        let released = engine.release_request_state(&mut self.runtime, &session.request);
        session.phase = FirstNativeStepPhase::Closed;
        session.committed.clear();
        session.release_pins();
        let closed = close_inference_session(&mut self.runtime, &session.session);
        let forgotten = if closed.is_ok() {
            self.runtime
                .forget_closed_inference_session(&session.session)
                .map_err(InferenceApiError::from)
        } else {
            Ok(())
        };
        self.release_unused_kernels();
        released.and(closed).and(forgotten)
    }
}
