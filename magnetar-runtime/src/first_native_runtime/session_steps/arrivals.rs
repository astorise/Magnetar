//! Serving sessions as they arrive, beside those already running.

use super::serving::{ServingSessionSpec, StepServingExecutor, boundary_of, unserved_setting};
use super::text_deltas::TextDeltas;
use super::*;

/// What happened to one session of a [`ProductionServing`].
#[derive(Clone, Debug)]
pub struct ServedEvent {
    pub session: ServingSessionId,
    pub update: ServedUpdate,
}

#[derive(Clone, Debug)]
pub enum ServedUpdate {
    /// An event of the session's stream, as
    /// [`ProductionLoadedModel::generate_streaming`] delivers it.
    Stream(GenerationStreamEvent),
    /// The session is over, and this is the last thing said of it: the result
    /// `generate_streaming` returns for its request. The durations of its
    /// usage are those of its own steps. A session that ended before its first
    /// step has no result: [`InferenceApiError::GenerationCancelled`].
    Ended(Box<Result<GenerationResult, InferenceApiError>>),
}

/// Sessions served together on one production model, each joining and leaving
/// while the others run.
///
/// Every [`Self::step`] gives each decoding session one token and lets the
/// waiting prompts advance by a bounded number of rows, so a long answer or a
/// long prompt does not hold the others back. Where the model and its Provider
/// can, one pass computes the next token of all the decoding sessions. The
/// prompts always run one after the other, and so do the decode steps
/// elsewhere: the sessions then share the Device's time and get no more tokens
/// per second together than one would alone.
///
/// Each session gets the tokens [`ProductionLoadedModel::generate_streaming`]
/// gives its request, whatever runs beside it, on a Provider whose Kernels
/// compute a row alike alone and among others, as the Reference CPU's do. Dropping this cancels the
/// sessions left and releases their KV.
pub struct ProductionServing<'a> {
    pub(super) scheduler: ContinuousServingLoop,
    pub(super) executor: StepServingExecutor<'a>,
    /// The text of each session that is not over.
    streams: BTreeMap<ServingSessionId, TextDeltas<FixtureTokenizer>>,
    next_id: u64,
}

impl ProductionLoadedModel {
    /// Serves sessions together under `policy` until the returned value is
    /// dropped. The model answers nothing else meanwhile.
    pub fn serve(&mut self, policy: ServingPolicy) -> Result<ProductionServing<'_>, ServingError> {
        let scheduler = ContinuousServingLoop::new(policy)?;
        let span_length = policy.max_prefill_chunk_tokens as u64;
        if self.runs_spans() {
            // A padded pass stays within the positions the model knows.
            let longest = match self.fixture.config.architecture.context_length {
                0 => span_length,
                positions => span_length.min(positions),
            };
            self.graph_cache.set_served_chunk(longest);
        }
        Ok(ProductionServing {
            scheduler,
            executor: StepServingExecutor::empty(self, span_length, None),
            streams: BTreeMap::new(),
            next_id: 0,
        })
    }

    /// Whether a prompt longer than `chunk_tokens` may run in chunks of that
    /// many rows with the result of one pass, so that other sessions run
    /// between them. It takes a graph that keeps its whole history in place, on
    /// one Device: recurrent state would advance over the padding of the last
    /// chunk. Such a prompt runs in one step otherwise, and the policy's
    /// `max_step_tokens` has to hold it.
    pub fn splits_prompts(&mut self, chunk_tokens: usize) -> Result<bool, InferenceApiError> {
        if !self.runs_spans() {
            return Ok(false);
        }
        let graphs = self.prompt_graphs(chunk_tokens as u64)?;
        Ok(
            !graphs.recurrent
                && !graphs.history_input
                && prefill_continues_history(&graphs.prefill),
        )
    }
}

impl ProductionServing<'_> {
    /// Adds the session of `request`, which waits for its turn to begin.
    /// `profile` gives its priority class; the policy is the same for all.
    ///
    /// Refuses what a served session does not carry (an adapter set) and a
    /// request the policy can never admit. A request that speculates verifies
    /// its drafts in the steps where no other session decodes. What
    /// `generate_streaming` would refuse otherwise ends the session when it
    /// begins.
    pub fn submit(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        profile: QosProfile,
    ) -> Result<ServingSessionId, InferenceApiError> {
        crate::first_native_runtime::graph_execution::span("submit", || {
            self.submit_inner(request, chat_formatter, profile)
        })
    }

    fn submit_inner(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        profile: QosProfile,
    ) -> Result<ServingSessionId, InferenceApiError> {
        let ProductionGenerationRequest {
            prompt,
            parameters,
            stop_conditions: stop,
            max_new_tokens,
            max_generation_millis,
        } = request;
        parameters.validate()?;
        if let Some(setting) = unserved_setting(&parameters) {
            return Err(InferenceApiError::Unsupported {
                reason: setting.into(),
            });
        }
        let model = self.executor.model();
        let prompt = tokenize_prompt_input(
            &model.fixture.tokenizer,
            prompt_tokenization_request(prompt),
            chat_formatter,
        )?
        .token_ids;
        let max_new_tokens = model.max_new_tokens(max_new_tokens);
        // A prompt of one chunk runs whole, as the generation loop runs it.
        let chunk = self.scheduler.policy().max_prefill_chunk_tokens;
        let splits = prompt.len() > chunk && model.splits_prompts(chunk)?;
        if splits {
            model.graph_cache.set_served_splits(true);
        }
        let id = ServingSessionId::new(self.next_id);
        let spec = ServingSessionSpec {
            request: profile.request(id, prompt.len(), max_new_tokens, None, splits),
            prompt,
            parameters,
            stop,
            max_generation_millis,
            qos: Some(profile),
        };
        let boundary = boundary_of(model, &spec);
        let stream = TextDeltas::new(model.fixture.tokenizer.clone());
        match boundary {
            Some(rows) => self
                .scheduler
                .submit_with_prefilled_prefix(spec.request, rows),
            None => self.scheduler.submit(spec.request),
        }
        .map_err(|error| InferenceApiError::GenerationRejected {
            reason: error.to_string(),
        })?;
        self.executor.add(spec, boundary);
        self.streams.insert(id, stream);
        self.next_id += 1;
        Ok(id)
    }

    /// Whether no session is left: neither running nor waiting.
    pub fn is_idle(&self) -> bool {
        self.streams.is_empty()
    }

    /// The sessions the scheduler and the executor still know.
    #[cfg(test)]
    pub(super) fn sessions_known(&self) -> usize {
        self.scheduler.session_count() + self.executor.session_count()
    }

    /// Runs one step and returns what it did, session by session. Without a
    /// session it does nothing.
    pub fn step(&mut self) -> Vec<ServedEvent> {
        crate::first_native_runtime::graph_execution::span("loop", || self.step_inner())
    }

    fn step_inner(&mut self) -> Vec<ServedEvent> {
        let planned = self.scheduler.plan_step();
        let stuck = match &planned {
            Ok(Some(step)) => {
                let outcomes = self.executor.execute(step);
                self.scheduler
                    .complete_step(step.id, &outcomes)
                    .or_else(|error| self.scheduler.fail_step(step.id, &error.to_string()))
                    .err()
                    .map(|error| error.to_string())
            }
            Ok(None) => Some("no session can run".to_string()),
            Err(error) => Some(error.to_string()),
        };
        let mut events = Vec::new();
        let sessions: Vec<ServingSessionId> = self.streams.keys().copied().collect();
        for session in sessions {
            crate::first_native_runtime::graph_execution::span("report", || {
                self.report(session, stuck.as_deref(), &mut events)
            });
        }
        events
    }

    /// Reports the tokens of `session` since the last step, then its end if it
    /// is over. A scheduler that is `stuck` would keep it forever: it ends too.
    fn report(
        &mut self,
        session: ServingSessionId,
        stuck: Option<&str>,
        events: &mut Vec<ServedEvent>,
    ) {
        let mut push = |update| events.push(ServedEvent { session, update });
        let tokens = self
            .scheduler
            .drain_stream(session, usize::MAX)
            .unwrap_or_default();
        if let Some(stream) = self.streams.get_mut(&session) {
            for token in tokens {
                push(ServedUpdate::Stream(stream.event(token.value)));
            }
        }
        let failure = match (self.scheduler.outcome(session), stuck) {
            (Some(SessionOutcome::Failed { reason }), _) => Some(reason.clone()),
            (Some(_), _) => None,
            (None, Some(reason)) => Some(format!("the serving loop stopped: {reason}")),
            (None, None) => return,
        };
        let rest = self.streams.remove(&session).and_then(TextDeltas::rest);
        let ended = self
            .end(session)
            .unwrap_or(Err(InferenceApiError::GenerationCancelled));
        // The executor names its own failures; any other is the scheduler's.
        let ended = match (failure, ended) {
            (Some(reason), Ok(_) | Err(InferenceApiError::GenerationCancelled)) => {
                Err(InferenceApiError::GenerationFailed { reason })
            }
            (_, ended) => ended,
        };
        if let Ok(result) = &ended {
            push(ServedUpdate::Stream(GenerationStreamEvent::Finished {
                text_delta: rest,
                finish_reason: result.output.finish_reason,
                usage: result.output.usage.clone(),
            }));
        }
        push(ServedUpdate::Ended(Box::new(ended)));
    }

    /// Ends `session` now, at the caller's request, and returns its result:
    /// [`FinishReason::Cancelled`] and the tokens delivered so far. No event
    /// names it any more. `None` when it is over already, or unknown.
    pub fn cancel(
        &mut self,
        session: ServingSessionId,
    ) -> Option<Result<GenerationResult, InferenceApiError>> {
        self.streams.remove(&session)?;
        self.end(session)
    }

    /// Takes the session out of the executor, which releases what it holds, and
    /// of the scheduler.
    fn end(
        &mut self,
        session: ServingSessionId,
    ) -> Option<Result<GenerationResult, InferenceApiError>> {
        let _ = self.scheduler.cancel(session);
        self.scheduler.forget(session);
        self.executor.cancel(session);
        self.executor.take_ended(session)
    }
}

impl Drop for ProductionServing<'_> {
    fn drop(&mut self) {
        self.executor.model().graph_cache.set_served_chunk(0);
        // The sessions are closed on a panic too, so their stores go back.
        // A panic that escapes a drop while unwinding would end the whole
        // process, so there it is caught and the first panic is what remains.
        if std::thread::panicking() {
            let close = std::panic::AssertUnwindSafe(|| self.executor.close());
            let _ = std::panic::catch_unwind(close);
        } else {
            self.executor.close();
        }
    }
}
