//! Serving over step sessions: a batch of served sessions on one production model.

use super::*;

/// Runs the continuous serving loop's steps on a production model through the
/// step API: the loop plans each step (chunked prefill budgets, admission,
/// cancellation, deadlines), and this executor runs it. Each token is the
/// greedy choice of its step's logits, so a session's tokens equal the
/// generation loop's tokens for the same prompt.
/// One session served on a production model: its loop request, its prompt, and
/// the settings its tokens are selected and stopped under. Selection is the
/// generation loop's (`loop_selected_token` under `parameters`), and stopping
/// is the loop's `stop_reason_for` under `stop`, so the served tokens are the
/// tokens the loop returns for the same request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ServingSessionSpec {
    pub request: ServingRequest,
    pub prompt: Vec<TokenId>,
    pub parameters: GenerationParameters,
    pub stop: StopConditions,
    /// The wall-clock budget of the session, as `ProductionGenerationRequest`
    /// carries it. It starts when the batch is served, and a session whose
    /// budget has run out stops before it selects its next token, as the
    /// generation loop does. `None` runs without a clock.
    pub max_generation_millis: Option<u64>,
    /// Opt-in QoS profile for the batch this session is served in. `None`
    /// serves the policy and the request exactly as given. When set, the batch
    /// runs under the profile's policy (prefill chunk, and aging for `Batch`),
    /// and the session's priority class is the profile's. Every session of one
    /// batch must name the same profile, or none.
    pub qos: Option<QosProfile>,
}

/// The clock `max_generation_millis` is read against: milliseconds since an
/// origin the clock fixes, never decreasing. A closure returning milliseconds
/// is a clock, so tests inject a deterministic one.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub trait ServingClock {
    fn now_millis(&self) -> u64;
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<F: Fn() -> u64> ServingClock for F {
    fn now_millis(&self) -> u64 {
        self()
    }
}

/// The system clock: the monotonic clock the generation loop's own deadline
/// reads (`std::time::Instant`), from the moment it is created.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct SystemServingClock {
    origin: std::time::Instant,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl SystemServingClock {
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl Default for SystemServingClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ServingClock for SystemServingClock {
    fn now_millis(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// A session's wall-clock budget: where it started on the clock, and how long
/// it may run.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct GenerationBudget {
    started_at: u64,
    max_millis: u64,
}

/// What a served batch did with shared prefixes
/// (`reuse-compatible-prefixes-in-batches`). A hit bound a registered
/// prefix's rows; a miss was a safe miss, and the prefix rows were prefilled
/// instead. Only `prefill_rows_avoided` is saved work; lookups are not.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ServingPrefixReport {
    pub hits: u64,
    pub misses: u64,
    pub prefill_rows_avoided: u64,
}

/// A served batch: the tokens each session delivered, in order, and the
/// shared-prefix report.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ServedOnModel {
    pub tokens: BTreeMap<ServingSessionId, Vec<u32>>,
    /// How each session ended: completed its budget, stopped at EOS, or failed.
    pub outcomes: BTreeMap<ServingSessionId, SessionOutcome>,
    /// Each session's step-count metrics (plan ticks, not wall-clock time):
    /// admission, first token, and finish. TTFT and TPOT fairness read these.
    pub metrics: BTreeMap<ServingSessionId, SessionMetrics>,
    pub prefix: ServingPrefixReport,
}

/// A session not yet begun: its spec, its sharing key, and the boundary the
/// loop was credited with when it was submitted.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct WaitingSession {
    spec: ServingSessionSpec,
    key: Option<String>,
    boundary: Option<usize>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct StepServingExecutor<'a> {
    model: &'a mut ProductionLoadedModel,
    span_length: u64,
    /// Sessions not yet begun.
    waiting: BTreeMap<ServingSessionId, WaitingSession>,
    active: BTreeMap<ServingSessionId, ServingStepSession>,
    report: ServingPrefixReport,
    clock: &'a dyn ServingClock,
    /// Sessions with a wall-clock budget.
    budgets: BTreeMap<ServingSessionId, GenerationBudget>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct ServingStepSession {
    step: FirstNativeStepSession,
    max_new_tokens: usize,
    /// The tokens selected so far, the history the loop's stop check reads.
    generated: Vec<TokenId>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<'a> StepServingExecutor<'a> {
    /// `span_length` is the pass length every chunked prefill runs; a serving
    /// policy's largest prefill chunk is the natural choice. `boundary` is the
    /// prefix the loop was credited with for a session, if any. Each session's
    /// wall-clock budget starts now, on `clock`.
    pub fn new(
        model: &'a mut ProductionLoadedModel,
        span_length: u64,
        sessions: impl IntoIterator<Item = (ServingSessionSpec, Option<usize>)>,
        clock: &'a dyn ServingClock,
    ) -> Self {
        let started_at = clock.now_millis();
        let mut budgets = BTreeMap::new();
        let waiting = sessions
            .into_iter()
            .map(|(spec, boundary)| {
                if let Some(max_millis) = spec.max_generation_millis {
                    budgets.insert(
                        spec.request.id,
                        GenerationBudget {
                            started_at,
                            max_millis,
                        },
                    );
                }
                let key = spec
                    .parameters
                    .prefix_scope
                    .as_deref()
                    .map(|scope| sharing_key(scope, None));
                (
                    spec.request.id,
                    WaitingSession {
                        spec,
                        key,
                        boundary,
                    },
                )
            })
            .collect();
        Self {
            model,
            span_length,
            waiting,
            active: BTreeMap::new(),
            report: ServingPrefixReport::default(),
            clock,
            budgets,
        }
    }

    /// Whether `id`'s wall-clock budget has run out: the generation loop's own
    /// test (`elapsed >= deadline`), read on the injected clock.
    fn budget_expired(&self, id: ServingSessionId) -> bool {
        self.budgets.get(&id).is_some_and(|budget| {
            self.clock.now_millis().saturating_sub(budget.started_at) >= budget.max_millis
        })
    }

    /// The shared-prefix report so far.
    pub fn prefix_report(&self) -> ServingPrefixReport {
        self.report.clone()
    }

    /// Prefills the first `boundary` prompt rows of `step` in spans, for a
    /// session whose prefix could not be bound: the same rows a whole-prompt
    /// chunked prefill commits, so the decode that follows is unchanged.
    pub(super) fn prefill_prefix_rows(
        &mut self,
        step: &mut FirstNativeStepSession,
        boundary: usize,
    ) -> Result<(), String> {
        let mut done = 0u64;
        while done < boundary as u64 {
            let rows = self.span_length.min(boundary as u64 - done);
            match self
                .model
                .step_prefill_span(step, rows)
                .map_err(|error| error.to_string())?
            {
                None => done += rows,
                Some(_) => {
                    return Err("the prefix rows completed the prompt before its suffix".into());
                }
            }
        }
        Ok(())
    }

    /// Begins a waiting session, at its first chunk. A session credited with a
    /// registered prefix binds that prefix's rows here, when the loop admits
    /// it; a safe miss prefills them instead, so the credit never changes the
    /// session's rows.
    pub(super) fn begin(&mut self, id: ServingSessionId) -> Result<(), String> {
        let waiting = self
            .waiting
            .remove(&id)
            .ok_or_else(|| format!("session {id} has no prompt"))?;
        let spec = &waiting.spec;
        let max_new_tokens = spec.request.max_new_tokens;
        let mut step = self
            .model
            .begin_step_session_in_scope(
                PromptInput::TokenIds(spec.prompt.clone()),
                max_new_tokens,
                waiting.key.as_deref(),
            )
            .map_err(|error| error.to_string())?;
        let configured = (|| -> Result<(), String> {
            step.set_span_length(self.span_length)
                .map_err(|error| error.to_string())?;
            step.set_selection(&spec.parameters);
            step.set_stop_conditions(&spec.stop);
            if let (Some(key), Some(boundary)) = (waiting.key.as_deref(), waiting.boundary) {
                let bound = self
                    .model
                    .bind_serving_prefix(&mut step, &spec.prompt, key, boundary)
                    .map_err(|error| error.to_string())?;
                if bound {
                    self.report.hits += 1;
                    self.report.prefill_rows_avoided += boundary as u64;
                } else {
                    self.report.misses += 1;
                    self.prefill_prefix_rows(&mut step, boundary)?;
                }
            }
            Ok(())
        })();
        if let Err(reason) = configured {
            let _ = self.model.step_cancel(&mut step);
            return Err(reason);
        }
        self.active.insert(
            id,
            ServingStepSession {
                step,
                max_new_tokens,
                generated: Vec::new(),
            },
        );
        Ok(())
    }

    /// Commits the greedy token of `logits` for `id` and reports it.
    pub(super) fn emit(&mut self, id: ServingSessionId, logits: &[f32]) -> StepOutcome {
        // The loop checks its cancellation before it selects a token. A session
        // whose budget has run out selects none: it is released now, and the
        // tokens it delivered before stand. The loop records the cancellation.
        if self.budget_expired(id) {
            if let Some(mut ended) = self.active.remove(&id) {
                let _ = self.model.step_cancel(&mut ended.step);
            }
            return StepOutcome::Cancel(CancelReason::DeadlineExpired);
        }
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} is not open"));
        };
        let token = match session.step.select_token(logits.to_vec()) {
            Ok(token) => token,
            Err(error) => return StepOutcome::Failed(error.to_string()),
        };
        session.generated.push(token);
        // The loop's own stop check, over the history including this token.
        let reason = stop_reason_for(session.step.generation_request(), &session.generated);
        let withheld = session
            .step
            .generation_request()
            .stop_conditions
            .eos
            .output
            .withholds(reason);
        match reason {
            // The loop stops on its EOS, stop token or stop sequence. Its output
            // carries that token (a stop sequence's tokens are all kept), unless
            // the EOS output policy withholds an EOS token. The session's KV is
            // released now: nothing more runs for it.
            Some(FinishReason::EosToken | FinishReason::StopToken | FinishReason::StopSequence) => {
                if let Some(mut ended) = self.active.remove(&id) {
                    let _ = self.model.step_cancel(&mut ended.step);
                }
                if withheld {
                    StepOutcome::Stop
                } else {
                    StepOutcome::StopAfter(token)
                }
            }
            None | Some(FinishReason::MaxNewTokens | FinishReason::MaxTotalTokens) => {
                if let Err(error) = self.model.step_commit(&mut session.step, token) {
                    return StepOutcome::Failed(error.to_string());
                }
                if reason.is_some()
                    && let Err(error) = self.model.step_finish(&mut session.step)
                {
                    return StepOutcome::Failed(error.to_string());
                }
                StepOutcome::Token(token)
            }
            // Cancellation is not requested on the serving path, and the budget
            // is checked above, so the loop cannot stop here for another reason.
            Some(other) => {
                StepOutcome::Failed(format!("the serving path does not stop on {other:?}"))
            }
        }
    }

    pub(super) fn prefill(&mut self, chunk: &PrefillChunk) -> Option<StepOutcome> {
        if !self.active.contains_key(&chunk.session)
            && let Err(reason) = self.begin(chunk.session)
        {
            return Some(StepOutcome::Failed(reason));
        }
        let session = self.active.get_mut(&chunk.session)?;
        match self
            .model
            .step_prefill_span(&mut session.step, chunk.len as u64)
        {
            Ok(None) if chunk.completes_prefill => Some(StepOutcome::Failed(
                "the prefill chunk did not complete the prompt".into(),
            )),
            Ok(None) => None,
            Ok(Some(logits)) if chunk.completes_prefill => Some(self.emit(chunk.session, &logits)),
            Ok(Some(_)) => Some(StepOutcome::Failed(
                "the prefill completed before its planned last chunk".into(),
            )),
            Err(error) => Some(self.step_refused(chunk.session, error)),
        }
    }

    pub(super) fn decode(&mut self, id: ServingSessionId) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} has no open step session"));
        };
        match self.model.step_decode(&mut session.step) {
            Ok(logits) => self.emit(id, &logits),
            Err(error) => self.step_refused(id, error),
        }
    }

    /// The outcome of a step the model did not run.
    fn step_refused(&mut self, id: ServingSessionId, error: InferenceApiError) -> StepOutcome {
        let cancelled = error == InferenceApiError::GenerationCancelled;
        // The model closed the session itself, under its revocation policy.
        if cancelled || matches!(error, InferenceApiError::KernelRevoked { .. }) {
            self.active.remove(&id);
        }
        if cancelled {
            return StepOutcome::Cancel(CancelReason::Requested);
        }
        StepOutcome::Failed(error.to_string())
    }

    /// The model, for a test that changes it between two steps.
    #[cfg(test)]
    pub(crate) fn model_for_tests(&mut self) -> &mut ProductionLoadedModel {
        self.model
    }

    /// Cancels every session the loop did not finish, releasing its KV.
    pub fn close(&mut self) {
        for session in self.active.values_mut() {
            let _ = self.model.step_cancel(&mut session.step);
        }
        self.active.clear();
        self.waiting.clear();
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ServingStepExecutor for StepServingExecutor<'_> {
    fn execute(&mut self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome> {
        let mut outcomes = BTreeMap::new();
        for chunk in &step.prefill {
            if let Some(outcome) = self.prefill(chunk) {
                outcomes.insert(chunk.session, outcome);
            }
        }
        for id in &step.decode {
            outcomes.insert(*id, self.decode(*id));
        }
        outcomes
    }
}

/// Serves `sessions` (each request with its prompt token ids) through the
/// continuous serving loop on `model`. Returns the tokens each session
/// delivered, in order.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[(ServingRequest, Vec<TokenId>)],
) -> Result<BTreeMap<ServingSessionId, Vec<u32>>, ServingError> {
    let specs: Vec<ServingSessionSpec> = sessions
        .iter()
        .map(|(request, prompt)| ServingSessionSpec {
            request: *request,
            prompt: prompt.clone(),
            parameters: GenerationParameters::greedy(),
            stop: StopConditions::default(),
            max_generation_millis: None,
            qos: None,
        })
        .collect();
    serve_on_production_model_with(model, policy, &specs).map(|served| served.tokens)
}

/// Refuses a session setting the serving path does not carry. Every refusal
/// names the setting, so no session runs with tokens the loop would not
/// produce for its request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn validate_serving_spec(spec: &ServingSessionSpec) -> Result<(), ServingError> {
    let refuse = |reason: &'static str| Err(ServingError::InvalidRequest { reason });
    if spec.request.prompt_tokens != spec.prompt.len() {
        return refuse("a request's prompt_tokens must equal its prompt length");
    }
    if spec.parameters.validate().is_err() {
        return refuse("a session's generation parameters are invalid");
    }
    if !(spec.parameters.greedy || !spec.parameters.sampling_enabled) {
        return refuse("serving selects greedily only");
    }
    if spec.parameters.speculation.enabled {
        return refuse("serving does not run speculative decoding");
    }
    if spec.parameters.adapter_set.is_some() {
        return refuse("serving sessions do not carry an adapter set");
    }
    if spec.parameters.kv_precisions.is_some() {
        return refuse("serving sessions do not carry a request-level KV precision");
    }
    if !spec.parameters.logits_processors.is_empty() {
        return refuse("serving sessions do not run logits processors");
    }
    Ok(())
}

/// The stop conditions a served session runs under, as the generation loop
/// prepares them: its text stop sequences are resolved against the model's
/// tokenizer (overwriting any prepared form, as the loop does), and every stop
/// token must lie in the tokenizer's range.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn prepared_stop_conditions(
    model: &ProductionLoadedModel,
    stop: &StopConditions,
) -> Result<StopConditions, ServingError> {
    let mut prepared = stop.clone();
    prepared.prepared_stop_sequences = stop
        .stop_text_sequences
        .iter()
        .map(|text| model.fixture.tokenizer.resolve_stop_sequence(text))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ServingError::InvalidRequest {
            reason: "a session's stop text sequence does not tokenize",
        })?;
    prepared
        .validate(model.fixture.tokenizer.metadata())
        .map_err(|_| ServingError::InvalidRequest {
            reason: "a session's stop token is outside the tokenizer range",
        })?;
    Ok(prepared)
}

/// The QoS profile a batch is served under: `None` when no session names one,
/// the shared profile when every session names the same one, and an explicit
/// refusal when the sessions disagree.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn batch_qos(sessions: &[ServingSessionSpec]) -> Result<Option<QosProfile>, ServingError> {
    let Some(first) = sessions.first() else {
        return Ok(None);
    };
    if sessions.iter().any(|spec| spec.qos != first.qos) {
        return Err(ServingError::InvalidRequest {
            reason: "sessions of one batch must name the same QoS profile, or none",
        });
    }
    Ok(first.qos)
}

/// Serves `sessions` through the continuous serving loop on `model`, each
/// under its own generation parameters and stop conditions. Shared prefixes
/// are used where a session's scope has a registered prefix of its prompt:
/// the loop is credited with the prefix, and the executor binds its rows when
/// the loop admits the session. Wall-clock budgets read the system clock.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model_with(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[ServingSessionSpec],
) -> Result<ServedOnModel, ServingError> {
    serve_on_production_model_with_clock(model, policy, sessions, &SystemServingClock::new())
}

/// [`serve_on_production_model_with`], reading each session's wall-clock
/// budget (`max_generation_millis`) on `clock`. A budget that runs out stops
/// the session before its next token, and its outcome is
/// `Cancelled { DeadlineExpired }`, as the loop's own budget reports.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model_with_clock(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[ServingSessionSpec],
    clock: &dyn ServingClock,
) -> Result<ServedOnModel, ServingError> {
    let qos = batch_qos(sessions)?;
    let policy = match qos {
        Some(profile) => profile.policy(policy),
        None => policy,
    };
    let mut loop_state = ContinuousServingLoop::new(policy)?;
    let mut credited = Vec::with_capacity(sessions.len());
    for spec in sessions {
        validate_serving_spec(spec)?;
        let mut spec = spec.clone();
        if let Some(profile) = qos {
            spec.request.priority = profile.priority();
        }
        spec.stop = prepared_stop_conditions(model, &spec.stop)?;
        // Only the request's own scope is looked up: adapters are refused above.
        let boundary = spec
            .parameters
            .prefix_scope
            .as_deref()
            .map(|scope| sharing_key(scope, None))
            .and_then(|key| model.serving_prefix_boundary(&key, &spec.prompt));
        match boundary {
            Some(boundary) => loop_state.submit_with_prefilled_prefix(spec.request, boundary)?,
            None => loop_state.submit(spec.request)?,
        }
        credited.push((spec, boundary));
    }
    let ids: Vec<ServingSessionId> = sessions.iter().map(|spec| spec.request.id).collect();
    let mut executor = StepServingExecutor::new(
        model,
        policy.max_prefill_chunk_tokens as u64,
        credited,
        clock,
    );
    let served = drive_to_completion(&mut loop_state, &mut executor, &ids);
    let prefix = executor.prefix_report();
    executor.close();
    let outcomes: BTreeMap<ServingSessionId, SessionOutcome> = ids
        .iter()
        .filter_map(|id| Some((*id, loop_state.outcome(*id)?.clone())))
        .collect();
    let metrics: BTreeMap<ServingSessionId, SessionMetrics> = ids
        .iter()
        .filter_map(|id| loop_state.metrics(*id).map(|metrics| (*id, metrics)))
        .collect();
    served.map(|tokens| ServedOnModel {
        tokens,
        outcomes,
        metrics,
        prefix,
    })
}
