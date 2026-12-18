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
    /// prefix the loop was credited with for a session, if any.
    pub fn new(
        model: &'a mut ProductionLoadedModel,
        span_length: u64,
        sessions: impl IntoIterator<Item = (ServingSessionSpec, Option<usize>)>,
    ) -> Self {
        Self {
            model,
            span_length,
            waiting: sessions
                .into_iter()
                .map(|(spec, boundary)| {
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
                .collect(),
            active: BTreeMap::new(),
            report: ServingPrefixReport::default(),
        }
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
            // The loop stops on its EOS or stop token. Its output carries that
            // token, unless the EOS output policy withholds an EOS token. The
            // session's KV is released now: nothing more runs for it.
            Some(FinishReason::EosToken | FinishReason::StopToken) => {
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
            // Validation refuses stop tokens, stop sequences and cancellation
            // for serving, so the loop cannot stop here for another reason.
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
            Err(error) => Some(StepOutcome::Failed(error.to_string())),
        }
    }

    pub(super) fn decode(&mut self, id: ServingSessionId) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} has no open step session"));
        };
        match self.model.step_decode(&mut session.step) {
            Ok(logits) => self.emit(id, &logits),
            Err(error) => StepOutcome::Failed(error.to_string()),
        }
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
    if !spec.stop.stop_token_patterns.is_empty()
        || !spec.stop.stop_text_sequences.is_empty()
        || !spec.stop.prepared_stop_sequences.is_empty()
    {
        return refuse("serving honors the EOS and stop-token conditions only");
    }
    Ok(())
}

/// Serves `sessions` through the continuous serving loop on `model`, each
/// under its own generation parameters and stop conditions. Shared prefixes
/// are used where a session's scope has a registered prefix of its prompt:
/// the loop is credited with the prefix, and the executor binds its rows when
/// the loop admits the session.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model_with(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[ServingSessionSpec],
) -> Result<ServedOnModel, ServingError> {
    let mut loop_state = ContinuousServingLoop::new(policy)?;
    let mut credited = Vec::with_capacity(sessions.len());
    for spec in sessions {
        validate_serving_spec(spec)?;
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
        credited.push((spec.clone(), boundary));
    }
    let ids: Vec<ServingSessionId> = sessions.iter().map(|spec| spec.request.id).collect();
    let mut executor =
        StepServingExecutor::new(model, policy.max_prefill_chunk_tokens as u64, credited);
    let served = drive_to_completion(&mut loop_state, &mut executor, &ids);
    let prefix = executor.prefix_report();
    executor.close();
    let outcomes: BTreeMap<ServingSessionId, SessionOutcome> = ids
        .iter()
        .filter_map(|id| {
            loop_state
                .outcome(*id)
                .map(|outcome| (*id, outcome.clone()))
        })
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
