//! Serving over step sessions: a batch of served sessions on one production model.

use super::pass_ahead::PassAhead;
use super::served_drafts::ServedDrafts;
use super::together::{Ahead, NotShared, PassRow};
use super::*;

/// One session served on a production model: its loop request, its prompt, and
/// the settings its tokens are selected and stopped under, as the generation
/// loop selects and stops them.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ServingSessionSpec {
    pub request: ServingRequest,
    pub prompt: Vec<TokenId>,
    pub parameters: GenerationParameters,
    pub stop: StopConditions,
    /// The wall-clock budget of the session, as `ProductionGenerationRequest`
    /// carries it. It starts when the session is submitted, so the wait for
    /// its turn counts. A session whose budget has run out stops before its
    /// next step, as the generation loop does. `None` runs without a clock.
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

/// A session that ended: what the generation loop returns for its request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) type EndedSession = Result<GenerationResult, InferenceApiError>;

/// A decode step that ran with those of other sessions.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct SharedStep {
    /// How long the host was at it: preparing the pass and waiting for it.
    millis: u64,
    selected: Result<SelectedToken, InferenceApiError>,
}

/// Runs the continuous serving loop's steps on a production model through the
/// step API: the loop plans each step (chunked prefill budgets, admission,
/// cancellation, deadlines), and this executor runs it: the prefills one after
/// the other, and the decode steps in one pass where the model can
/// (`step_decode_together`). Each session selects its tokens as the generation
/// loop does for its request (`StepSelector`), so its tokens are the loop's.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct StepServingExecutor<'a> {
    model: &'a mut ProductionLoadedModel,
    span_length: u64,
    /// Sessions not yet begun.
    waiting: BTreeMap<ServingSessionId, WaitingSession>,
    active: BTreeMap<ServingSessionId, ServingStepSession>,
    /// Sessions that ended and whose result was not taken yet.
    ended: BTreeMap<ServingSessionId, EndedSession>,
    report: ServingPrefixReport,
    clock: Option<&'a dyn ServingClock>,
    system_clock: SystemServingClock,
    /// Sessions with a wall-clock budget.
    budgets: BTreeMap<ServingSessionId, GenerationBudget>,
    /// Steps still to run one session at a time, after a pass failed.
    pub(super) lone_steps: u32,
    /// The passes that ran the decode step of several sessions.
    pub(super) shared_passes: u64,
    /// Those of them that the Device was given before their turn.
    pub(super) passes_begun: u64,
    /// The next pass, when the Device was given it. Nothing else of the model
    /// runs, and nothing it reads is released, before it ended.
    pub(super) ahead: Option<PassAhead>,
}

/// How many steps run one session at a time after a shared pass failed. A
/// failure that lasts then costs one pass in this many.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) const LONE_STEPS_AFTER_A_FAILED_PASS: u32 = 64;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
struct ServingStepSession {
    /// What it began from, to begin again if memory runs out.
    origin: WaitingSession,
    step: FirstNativeStepSession,
    selector: StepSelector,
    /// The drafts of a request that speculates.
    drafts: Option<ServedDrafts>,
    /// The tokens of the session's output.
    generated: Vec<TokenId>,
    /// The time its own steps took, without those of other sessions.
    prefill_millis: Option<u64>,
    decode_millis: Option<u64>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ServingStepSession {
    fn has_tokens_ahead(&self) -> bool {
        self.drafts.as_ref().is_some_and(ServedDrafts::has_ahead)
    }

    /// Runs the next pass of the session: over its drafts if it `may_draft`
    /// and has some, else a decode step. Returns the token to deliver, and
    /// whether it is committed already.
    fn run_step(
        &mut self,
        model: &mut ProductionLoadedModel,
        may_draft: bool,
    ) -> Result<(SelectedToken, bool), InferenceApiError> {
        if let Some(drafts) = &mut self.drafts {
            if may_draft
                && let Some(selected) = drafts.verify(model, &mut self.step, &mut self.selector)?
            {
                return Ok((selected, true));
            }
            drafts.count_plain_step();
        }
        let selected = model.step_select(&mut self.step, &mut self.selector)?;
        Ok((selected, false))
    }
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
        let mut executor = Self::empty(model, span_length, Some(clock));
        for (spec, boundary) in sessions {
            executor.add(spec, boundary);
        }
        executor
    }

    /// An executor without a session yet. `None` is the system clock.
    pub(super) fn empty(
        model: &'a mut ProductionLoadedModel,
        span_length: u64,
        clock: Option<&'a dyn ServingClock>,
    ) -> Self {
        Self {
            model,
            span_length,
            waiting: BTreeMap::new(),
            active: BTreeMap::new(),
            ended: BTreeMap::new(),
            report: ServingPrefixReport::default(),
            clock,
            system_clock: SystemServingClock::new(),
            budgets: BTreeMap::new(),
            lone_steps: 0,
            shared_passes: 0,
            passes_begun: 0,
            ahead: None,
        }
    }

    /// Adds a session, which begins at the first step that names it. Its
    /// wall-clock budget starts now.
    pub(super) fn add(&mut self, spec: ServingSessionSpec, boundary: Option<usize>) {
        let id = spec.request.id;
        if let Some(max_millis) = spec.max_generation_millis {
            let started_at = self.now_millis();
            self.budgets.insert(
                id,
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
        self.waiting.insert(
            id,
            WaitingSession {
                spec,
                key,
                boundary,
            },
        );
    }

    fn now_millis(&self) -> u64 {
        match self.clock {
            Some(clock) => clock.now_millis(),
            None => self.system_clock.now_millis(),
        }
    }

    /// Whether `id`'s wall-clock budget has run out: the generation loop's own
    /// test (`elapsed >= deadline`), read on the injected clock.
    fn budget_expired(&self, id: ServingSessionId) -> bool {
        self.budgets.get(&id).is_some_and(|budget| {
            self.now_millis().saturating_sub(budget.started_at) >= budget.max_millis
        })
    }

    /// The shared-prefix report so far. A session counts each time it begins,
    /// so again after it was sent back to waiting for lack of memory.
    pub fn prefix_report(&self) -> ServingPrefixReport {
        self.report.clone()
    }

    /// The model the sessions run on.
    pub(super) fn model(&mut self) -> &mut ProductionLoadedModel {
        self.model
    }

    /// Prefills the first `boundary` prompt rows of `step` in spans, for a
    /// session whose prefix could not be bound: the same rows a whole-prompt
    /// chunked prefill commits, so the decode that follows is unchanged.
    fn prefill_prefix_rows(
        &mut self,
        step: &mut FirstNativeStepSession,
        boundary: usize,
    ) -> Result<(), InferenceApiError> {
        let mut done = 0u64;
        while done < boundary as u64 {
            let rows = self.span_length.min(boundary as u64 - done);
            if self.model.step_prefill_span(step, rows)?.is_some() {
                return Err(InferenceApiError::GenerationFailed {
                    reason: "the prefix rows completed the prompt before its suffix".into(),
                });
            }
            done += rows;
        }
        Ok(())
    }

    /// Begins `origin`, at its first chunk. A session credited with a
    /// registered prefix binds that prefix's rows here, when the loop admits
    /// it; a safe miss prefills them instead, so the credit never changes the
    /// session's rows.
    fn begin(
        &mut self,
        origin: &WaitingSession,
    ) -> Result<(FirstNativeStepSession, StepSelector, Option<ServedDrafts>), InferenceApiError>
    {
        let spec = &origin.spec;
        let key = origin.key.as_deref();
        let mut step = self.model.begin_request_session(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(spec.prompt.clone()),
                parameters: spec.parameters.clone(),
                stop_conditions: spec.stop.clone(),
                max_new_tokens: Some(spec.request.max_new_tokens),
                max_generation_millis: None,
            },
            key,
        )?;
        let configured = (|| {
            step.set_span_length(self.span_length)?;
            let policy = self.model.sampling_policy.clone();
            let selector = StepSelector::new(step.generation_request(), policy)?;
            let drafts = ServedDrafts::for_request(&spec.parameters, &spec.prompt)?;
            if let (Some(key), Some(boundary)) = (key, origin.boundary) {
                if self
                    .model
                    .bind_serving_prefix(&mut step, &spec.prompt, key, boundary)?
                {
                    self.report.hits += 1;
                    self.report.prefill_rows_avoided += boundary as u64;
                } else {
                    self.report.misses += 1;
                    self.prefill_prefix_rows(&mut step, boundary)?;
                }
            }
            Ok((selector, drafts))
        })();
        match configured {
            Ok((selector, drafts)) => Ok((step, selector, drafts)),
            Err(error) => {
                let _ = self.model.step_cancel(&mut step);
                Err(error)
            }
        }
    }

    pub(super) fn prefill(&mut self, chunk: &PrefillChunk) -> Option<StepOutcome> {
        let id = chunk.session;
        use crate::first_native_runtime::graph_execution::PASS_STAGE;
        use std::sync::atomic::Ordering::Relaxed;
        PASS_STAGE.store(0, Relaxed);
        let started = std::time::Instant::now();
        let mut ran =
            crate::first_native_runtime::graph_execution::span("prompt", || self.run_chunk(chunk));
        eprintln!(
            "[pass] prompt {} {} {}",
            chunk.len.next_power_of_two(),
            ["node", "replay", "capture"][PASS_STAGE.load(Relaxed) as usize],
            started.elapsed().as_micros()
        );
        // The stores the pool keeps for later requests go first.
        if matches!(ran, Err(InferenceApiError::MemoryAdmissionFailed { .. }))
            && self.model.release_free_kv_sets()
        {
            self.wait_again(id);
            if chunk.start_position > 0 {
                return Some(StepOutcome::Defer);
            }
            ran = self.run_chunk(chunk);
        }
        ran.unwrap_or_else(|error| Some(self.prefill_refused(id, error)))
    }

    fn run_chunk(
        &mut self,
        chunk: &PrefillChunk,
    ) -> Result<Option<StepOutcome>, InferenceApiError> {
        let id = chunk.session;
        if let Some(origin) = self.waiting.remove(&id) {
            match crate::first_native_runtime::graph_execution::span("open", || self.begin(&origin))
            {
                Ok((step, selector, drafts)) => {
                    self.active.insert(
                        id,
                        ServingStepSession {
                            origin,
                            step,
                            selector,
                            drafts,
                            generated: Vec::new(),
                            prefill_millis: None,
                            decode_millis: None,
                        },
                    );
                }
                Err(error) => {
                    self.waiting.insert(id, origin);
                    return Err(error);
                }
            }
        }
        // The loop checks its budget before its first step. Here the chunks of
        // a prompt wait for other sessions, so each one checks it.
        if self.active.contains_key(&id) && self.budget_expired(id) {
            self.end(id, Ok(FinishReason::Cancelled));
            return Ok(Some(StepOutcome::Cancel(CancelReason::DeadlineExpired)));
        }
        let Some(session) = self.active.get_mut(&id) else {
            let reason = format!("session {id} has no prompt");
            return Ok(Some(StepOutcome::Failed(reason)));
        };
        let started_at = std::time::Instant::now();
        // A prompt that runs in one chunk takes the loop's own prefill: a span
        // would pad it to the span length.
        let whole = chunk.start_position == 0 && chunk.completes_prefill;
        let selected = if whole {
            self.model
                .step_select(&mut session.step, &mut session.selector)
                .map(Some)
        } else {
            match self
                .model
                .step_prefill_span(&mut session.step, chunk.len as u64)
            {
                Ok(logits) if logits.is_some() != chunk.completes_prefill => {
                    Err(InferenceApiError::GenerationFailed {
                        reason: "the prefill did not complete at its planned last chunk".into(),
                    })
                }
                Ok(None) => Ok(None),
                Ok(Some(_)) => session
                    .step
                    .select_pending(&mut session.selector, None)
                    .map(Some),
                Err(error) => Err(error),
            }
        };
        let millis = started_at.elapsed().as_millis() as u64;
        session.prefill_millis = Some(session.prefill_millis.unwrap_or(0) + millis);
        Ok(selected?.map(|selected| self.deliver(id, selected, false)))
    }

    /// Runs the decode step of the sessions of `ids` that can share a pass,
    /// as many at a time as the model takes, or of a single one where the pass
    /// after it can begin early. Returns those whose step ran, with the token it
    /// selected. The others run alone. `only` is whether this step runs no
    /// prompt: the next one is then likely to decode the same sessions, whose
    /// pass may begin.
    pub(super) fn decode_together(
        &mut self,
        ids: &[ServingSessionId],
        only: bool,
    ) -> BTreeMap<ServingSessionId, SharedStep> {
        let mut ran = BTreeMap::new();
        // Waited for on every way out, unless a pass takes it.
        let mut running = self.ahead.take();
        let open = self.active.len();
        let early = self.model.begins_passes_early();
        if self.lone_steps > 0 {
            self.lone_steps -= 1;
            return ran;
        }
        let Ok(most) = self.model.sessions_per_pass() else {
            return ran;
        };
        let mut left: Vec<ServingSessionId> = ids
            .iter()
            .copied()
            .filter(|id| {
                // One with tokens ahead has no step to run.
                (self.active.get(id)).is_some_and(|session| !session.has_tokens_ahead())
                    && !self.budget_expired(*id)
            })
            .collect();
        while let Some(first) = left.first().map(|id| &self.active[id].step) {
            let (group, others): (Vec<_>, Vec<_>) = left[1..]
                .iter()
                .partition(|id| first.decodes_beside(&self.active[id].step));
            let group: BTreeSet<ServingSessionId> = group.into_iter().chain([left[0]]).collect();
            left = others;
            let mut sessions: Vec<_> = self
                .active
                .iter_mut()
                .filter(|(id, _)| group.contains(id))
                .collect();
            // Of several passes, the first then has the largest stores: its
            // recording serves the others that have as many sessions.
            if sessions.len() > most {
                sessions.sort_by_cached_key(|(_, session)| self.model.store_order(&session.step));
            }
            // One that guesses its next tokens decodes by itself: its passes
            // hold several of its own.
            let gains = |pass: &&mut [(&ServingSessionId, &mut ServingStepSession)]| {
                pass.len() > 1 || early && pass.iter().all(|(_, session)| session.drafts.is_none())
            };
            for pass in sessions.chunks_mut(most).filter(gains) {
                let started_at = std::time::Instant::now();
                let ahead = Ahead {
                    running: running.take(),
                    goes_on: only && pass.len() == open,
                };
                let rows = (pass.iter_mut())
                    .map(|(_, session)| PassRow {
                        session: &mut session.step,
                        selector: Some(&mut session.selector),
                    })
                    .collect();
                match crate::first_native_runtime::graph_execution::span("together", || {
                    self.model.step_decode_together(rows, ahead)
                }) {
                    Ok(shared) => {
                        let millis = started_at.elapsed().as_millis() as u64;
                        self.shared_passes += 1;
                        self.passes_begun += u64::from(shared.begun);
                        self.ahead = shared.next;
                        ran.extend((pass.iter().zip(shared.tokens)).filter_map(
                            |((id, _), selected)| {
                                let selected = selected?;
                                Some((**id, SharedStep { millis, selected }))
                            },
                        ));
                    }
                    Err(NotShared::Unsupported(_)) => {}
                    // Each session runs its step alone, now and for a while:
                    // what failed may fail again.
                    Err(NotShared::Failed(_)) => {
                        self.lone_steps = LONE_STEPS_AFTER_A_FAILED_PASS;
                        return ran;
                    }
                }
            }
        }
        ran
    }

    /// Delivers the token of a step that ran with others.
    pub(super) fn deliver_decoded(&mut self, id: ServingSessionId, ran: SharedStep) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} has no open step session"));
        };
        session.decode_millis = Some(session.decode_millis.unwrap_or(0) + ran.millis);
        if let Some(drafts) = &mut session.drafts {
            drafts.count_plain_step();
        }
        match ran.selected {
            Ok(selected) => self.deliver(id, selected, false),
            Err(error) => self.step_refused(id, error),
        }
    }

    /// Gives the next token of a session that decodes by itself in this step.
    /// `may_draft` is whether it may verify drafts: a pass over several of its
    /// own tokens would keep it out of one shared with other sessions.
    pub(super) fn decode(&mut self, id: ServingSessionId, may_draft: bool) -> StepOutcome {
        // The loop checks its budget before each step. The tokens delivered
        // before stand; the loop records the cancellation.
        if self.active.contains_key(&id) && self.budget_expired(id) {
            self.end(id, Ok(FinishReason::Cancelled));
            return StepOutcome::Cancel(CancelReason::DeadlineExpired);
        }
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} has no open step session"));
        };
        if let Some(selected) = session.drafts.as_mut().and_then(ServedDrafts::next_ahead) {
            return self.deliver(id, selected, true);
        }
        let started_at = std::time::Instant::now();
        let selected = crate::first_native_runtime::graph_execution::span("alone", || {
            session.run_step(self.model, may_draft)
        });
        let millis = started_at.elapsed().as_millis() as u64;
        session.decode_millis = Some(session.decode_millis.unwrap_or(0) + millis);
        match selected {
            Ok((selected, committed)) => self.deliver(id, selected, committed),
            Err(error) => self.step_refused(id, error),
        }
    }

    /// Adds the selected token to the session's output and commits it, unless
    /// the pass that verified it did, or ends the session where the generation
    /// loop ends: its output then carries the last token (a stop sequence's
    /// tokens are all kept), unless the EOS output policy withholds an EOS
    /// token.
    fn deliver(
        &mut self,
        id: ServingSessionId,
        selected: SelectedToken,
        committed: bool,
    ) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} is not open"));
        };
        // A revocation since its pass refuses a verified token, the last one of
        // an answer too: its own step would have been refused.
        if committed && let Err(error) = self.model.refuse_revoked(&mut session.step) {
            return self.step_refused(id, error);
        }
        let token = selected.token_id;
        let eos = &session.step.generation_request().stop_conditions.eos;
        let withheld = eos.output.withholds(selected.finish_reason);
        if !withheld {
            session.generated.push(token);
        }
        if let Some(reason) = selected.finish_reason {
            self.end(id, Ok(reason));
            return if withheld {
                StepOutcome::Stop
            } else {
                StepOutcome::StopAfter(token)
            };
        }
        if !committed
            && let Err(error) = crate::first_native_runtime::graph_execution::span("commit", || {
                self.model.step_commit(&mut session.step, token)
            })
        {
            session.generated.pop();
            return self.step_refused(id, error);
        }
        StepOutcome::Token(token)
    }

    /// The outcome of a prefill that did not run. For lack of memory beside
    /// other sessions, which hold some, the session goes back to waiting: alone
    /// it may fit, as it does in the generation loop. It selected no token yet,
    /// so it begins again from its prompt.
    fn prefill_refused(&mut self, id: ServingSessionId, error: InferenceApiError) -> StepOutcome {
        let beside_others = self.active.keys().any(|other| *other != id);
        if !beside_others || !matches!(error, InferenceApiError::MemoryAdmissionFailed { .. }) {
            return self.step_refused(id, error);
        }
        self.wait_again(id);
        StepOutcome::Defer
    }

    /// Takes a session back to before its prompt.
    fn wait_again(&mut self, id: ServingSessionId) {
        self.ahead = None;
        if let Some(mut session) = self.active.remove(&id) {
            self.release(&mut session.step);
            self.waiting.insert(id, session.origin);
        }
    }

    /// The outcome of a step the model did not run. The session is over.
    fn step_refused(&mut self, id: ServingSessionId, error: InferenceApiError) -> StepOutcome {
        // The model closed the session itself, under its revocation policy.
        let outcome = if error == InferenceApiError::GenerationCancelled {
            StepOutcome::Cancel(CancelReason::Requested)
        } else {
            StepOutcome::Failed(error.to_string())
        };
        self.end(id, Err(error));
        outcome
    }

    /// Ends a session, releasing its KV, and keeps its result.
    fn end(&mut self, id: ServingSessionId, finish: Result<FinishReason, InferenceApiError>) {
        self.ahead = None;
        self.waiting.remove(&id);
        self.budgets.remove(&id);
        let ended = match self.active.remove(&id) {
            Some(mut session) => crate::first_native_runtime::graph_execution::span("end", || {
                self.release(&mut session.step);
                finish.map(|reason| self.result_of(session, reason))
            }),
            None => finish.and(Err(InferenceApiError::GenerationCancelled)),
        };
        self.ended.insert(id, ended);
    }

    fn release(&mut self, step: &mut FirstNativeStepSession) {
        if step.phase() != FirstNativeStepPhase::Closed {
            // The session is over either way, and its outcome is known.
            let _ = self.model.step_cancel(step);
        }
    }

    /// What the generation loop returns for the session's request.
    fn result_of(&self, session: ServingStepSession, reason: FinishReason) -> GenerationResult {
        let text = self.model.decoded_text(&session.generated);
        let mut output = with_step_times(
            GenerationOutput::new(session.step.generation_request(), session.generated, reason),
            session.prefill_millis,
            session.decode_millis,
        );
        if let Some(drafts) = session.drafts {
            drafts.report(&mut output);
        }
        GenerationResult::new(output)
            .with_session(Some(session.step.session_id().clone()))
            .with_decoded_text(text)
    }

    /// Ends a session at the caller's request. A session that was still
    /// waiting has no result: `GenerationCancelled`.
    pub(super) fn cancel(&mut self, id: ServingSessionId) {
        if self.active.contains_key(&id) || self.waiting.contains_key(&id) {
            self.end(id, Ok(FinishReason::Cancelled));
        }
    }

    /// Takes the result of a session that ended.
    pub(super) fn take_ended(&mut self, id: ServingSessionId) -> Option<EndedSession> {
        self.ended.remove(&id)
    }

    #[cfg(test)]
    pub(super) fn has_tokens_ahead(&self, id: ServingSessionId) -> bool {
        (self.active.get(&id)).is_some_and(ServingStepSession::has_tokens_ahead)
    }

    #[cfg(test)]
    pub(super) fn session_count(&self) -> usize {
        self.waiting.len() + self.active.len() + self.ended.len() + self.budgets.len()
    }

    /// The model, for a test that changes it between two steps.
    #[cfg(test)]
    pub(crate) fn model_for_tests(&mut self) -> &mut ProductionLoadedModel {
        self.model
    }

    /// Cancels every session the loop did not finish, releasing its KV.
    pub fn close(&mut self) {
        self.ahead = None;
        while let Some((_, mut session)) = self.active.pop_first() {
            self.release(&mut session.step);
        }
        self.waiting.clear();
        self.budgets.clear();
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ServingStepExecutor for StepServingExecutor<'_> {
    fn execute(&mut self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome> {
        let mut outcomes = BTreeMap::new();
        // The pass that the Device has already ends before a prompt begins.
        let decodes_first = self.ahead.is_some();
        if decodes_first {
            self.decode_all(step, &mut outcomes);
        }
        for chunk in &step.prefill {
            if let Some(outcome) = self.prefill(chunk) {
                outcomes.insert(chunk.session, outcome);
            }
        }
        if !decodes_first {
            self.decode_all(step, &mut outcomes);
        }
        outcomes
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl StepServingExecutor<'_> {
    /// Runs the decode steps of `step`.
    fn decode_all(
        &mut self,
        step: &ServingStep,
        outcomes: &mut BTreeMap<ServingSessionId, StepOutcome>,
    ) {
        let mut ran = self.decode_together(&step.decode, step.prefill.is_empty());
        let may_draft = step.decode.len() == 1 || self.model.sessions_per_pass().is_err();
        for id in &step.decode {
            let outcome = match ran.remove(id) {
                Some(shared) => self.deliver_decoded(*id, shared),
                None => self.decode(*id, may_draft),
            };
            outcomes.insert(*id, outcome);
        }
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
fn validate_serving_spec(spec: &ServingSessionSpec) -> Result<(), ServingError> {
    let refuse = |reason: &'static str| Err(ServingError::InvalidRequest { reason });
    if spec.request.prompt_tokens != spec.prompt.len() {
        return refuse("a request's prompt_tokens must equal its prompt length");
    }
    if spec.parameters.validate().is_err() {
        return refuse("a session's generation parameters are invalid");
    }
    match unserved_setting(&spec.parameters) {
        Some(setting) => refuse(setting),
        None => Ok(()),
    }
}

/// The setting of `parameters` that a served session does not carry, if any.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn unserved_setting(parameters: &GenerationParameters) -> Option<&'static str> {
    // Refused by `generate` too.
    if parameters.speculation.enabled && parameters.kv_precisions.is_some() {
        return Some("a request-level KV precision is not supported with speculation");
    }
    if parameters.adapter_set.is_some() {
        return Some("serving sessions do not carry an adapter set");
    }
    if parameters.prefix_scope.is_some() {
        // Refused by `generate` too.
        if parameters.output_constraint.is_some() {
            return Some("an output constraint is not supported with prefix reuse");
        }
        if parameters.kv_precisions.is_some() {
            return Some("a request-level KV precision is not supported with prefix reuse");
        }
    }
    None
}

/// The rows of a registered prefix that `spec`'s session starts from, when its
/// scope has one. Only its own scope is looked up: adapters are refused.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn boundary_of(
    model: &ProductionLoadedModel,
    spec: &ServingSessionSpec,
) -> Option<usize> {
    let key = sharing_key(spec.parameters.prefix_scope.as_deref()?, None);
    model.serving_prefix_boundary(&key, &spec.prompt)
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
        let boundary = boundary_of(model, &spec);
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
