//! Continuous serving loop core (E01 mixed decode, E02 chunked prefill, E06 QoS).
//!
//! This is the Runtime-side scheduling model of one local serving loop. It
//! decides which sessions join each mixed step, how prefill is segmented under
//! a token budget with absolute positions preserved, when per-session KV
//! commitments are taken and released, and how bounded per-session stream
//! queues apply backpressure. Deadlines, per-session cancellation, stall
//! budgets and priority aging (starvation protection) are enforced here too.
//!
//! The loop does not execute kernels, hold Provider or Device handles, or
//! allocate memory. The caller executes each planned [`ServingStep`] and
//! reports per-session [`StepOutcome`]s back through
//! [`ContinuousServingLoop::complete_step`].
//!
//! The in-flight window has a configurable depth (see
//! [`ContinuousServingLoop::with_pipeline_depth`]). The default depth is one,
//! which keeps a single step in flight. With depth `d`, up to `d` steps may be
//! planned before the oldest one completes. Steps are completed strictly in
//! planning order, and the contract that holds at every depth is:
//!
//! - a session that belongs to any in-flight step is never planned into a
//!   later step, so its next token is not planned before its current step
//!   reports back;
//! - tokens and prefill progress are applied only by `complete_step`, so a
//!   later step never observes an earlier step's outputs early;
//! - a failed step ([`ContinuousServingLoop::fail_step`]) fails only its own
//!   sessions; later steps keep running with their sessions intact;
//! - a session cancelled while a step is in flight stops producing output
//!   immediately, but its KV commitment (its slot) is retired only when every
//!   in-flight step that contains it has completed or failed.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ServingSessionId(u64);

impl ServingSessionId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ServingSessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "session-{}", self.0)
    }
}

/// Budgets that shape every step of the loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServingPolicy {
    /// Token budget of one mixed step (decode tokens plus prefill tokens).
    pub max_step_tokens: usize,
    /// Largest prefill segment a chunkable session may take in one step.
    pub max_prefill_chunk_tokens: usize,
    /// Sessions that may hold a prefill or decode role at the same time.
    pub max_active_sessions: usize,
    /// KV commitment budget: sum of `prompt + max_new` over held sessions.
    pub kv_capacity_tokens: usize,
    /// Bounded per-session stream queue length.
    pub stream_capacity: usize,
    /// Plan ticks a session may stay backpressured before it is cancelled.
    pub stall_budget_steps: u64,
    /// Waiting steps that buy one priority level (starvation protection).
    pub aging_steps_per_level: u64,
    /// Optional time budget, in estimated microseconds, for the chunkable
    /// prefill tokens of one step (E02). `None` keeps segmentation bounded by
    /// the token budgets only. The budget is applied to an estimate, not to a
    /// wall clock, so planning stays deterministic.
    pub prefill_time_budget_micros: Option<u64>,
    /// Estimated cost of one prefill token in microseconds. Used only with
    /// `prefill_time_budget_micros`; zero means no estimate is available.
    pub prefill_token_cost_micros: u64,
}

impl ServingPolicy {
    pub fn validate(&self) -> Result<(), ServingError> {
        let positive = [
            self.max_step_tokens,
            self.max_prefill_chunk_tokens,
            self.max_active_sessions,
            self.kv_capacity_tokens,
            self.stream_capacity,
        ];
        if positive.contains(&0) {
            return Err(ServingError::InvalidPolicy {
                reason: "budgets and capacities must be non-zero",
            });
        }
        if self.aging_steps_per_level == 0 {
            return Err(ServingError::InvalidPolicy {
                reason: "aging interval must be non-zero",
            });
        }
        if let Some(budget) = self.prefill_time_budget_micros
            && (self.prefill_token_cost_micros == 0 || budget < self.prefill_token_cost_micros)
        {
            return Err(ServingError::InvalidPolicy {
                reason: "prefill time budget must cover at least one estimated prefill token",
            });
        }
        // Guarantees that a chunkable prefill never takes more than half of a
        // step, so decode work always keeps at least the other half.
        if self.max_step_tokens < self.max_prefill_chunk_tokens.saturating_mul(2) {
            return Err(ServingError::InvalidPolicy {
                reason: "step budget must hold at least two prefill chunks",
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServingRequest {
    pub id: ServingSessionId,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
    pub priority: u8,
    /// Last plan tick at which the session may still make progress.
    pub deadline_step: Option<u64>,
    /// Whether the model supports segmenting this prompt across steps.
    pub supports_chunked_prefill: bool,
}

/// A serving quality-of-service profile (E06; `docs/owner-decisions.md` I4).
///
/// The numbers below are defaults to be confirmed by the real-checkpoint
/// campaign (`serve-continuous-batches-with-qos` task 6.4). They are counted in
/// plan steps and tokens. No wall-clock target is implied by them.
///
/// Priority follows the loop's convention: a larger priority value is admitted
/// and scheduled first. I4 makes `interactive` the highest class, so
/// `Interactive` is class 1 and `Batch` is class 0, which aging then raises so
/// a batch session never starves.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QosProfile {
    /// Sessions that stream. The default, so existing behaviour does not change.
    #[default]
    Interactive,
    /// Sessions that do not stream: larger prefill chunks and priority aging.
    Batch,
}

impl QosProfile {
    /// Largest prefill segment an interactive session takes in one step.
    pub const INTERACTIVE_PREFILL_CHUNK_TOKENS: usize = 256;
    /// Largest prefill segment a batch session takes in one step.
    pub const BATCH_PREFILL_CHUNK_TOKENS: usize = 1024;
    /// Waiting steps that buy a batch session one priority level.
    pub const BATCH_AGING_STEPS_PER_LEVEL: u64 = 32;

    /// The priority class of sessions under this profile.
    pub const fn priority(self) -> u8 {
        match self {
            Self::Interactive => 1,
            Self::Batch => 0,
        }
    }

    /// The largest prefill chunk a session under this profile takes in one step.
    pub const fn max_prefill_chunk_tokens(self) -> usize {
        match self {
            Self::Interactive => Self::INTERACTIVE_PREFILL_CHUNK_TOKENS,
            Self::Batch => Self::BATCH_PREFILL_CHUNK_TOKENS,
        }
    }

    /// `base` with this profile's prefill chunk. The batch profile also sets
    /// the aging interval. The interactive profile keeps `base`'s aging. A
    /// profile policy can still be refused by validation, for example when the
    /// step budget cannot hold two chunks of the profile's size.
    pub fn policy(self, base: ServingPolicy) -> ServingPolicy {
        let mut policy = base;
        policy.max_prefill_chunk_tokens = self.max_prefill_chunk_tokens();
        if self == Self::Batch {
            policy.aging_steps_per_level = Self::BATCH_AGING_STEPS_PER_LEVEL;
        }
        policy
    }

    /// A request under this profile: its priority class is the profile's.
    pub const fn request(
        self,
        id: ServingSessionId,
        prompt_tokens: usize,
        max_new_tokens: usize,
        deadline_step: Option<u64>,
        supports_chunked_prefill: bool,
    ) -> ServingRequest {
        ServingRequest {
            id,
            prompt_tokens,
            max_new_tokens,
            priority: self.priority(),
            deadline_step,
            supports_chunked_prefill,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionPhase {
    Waiting,
    Prefill,
    Decode,
    Finished,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelReason {
    Requested,
    DeadlineExpired,
    StreamBudgetExhausted,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionOutcome {
    /// Generated `max_new_tokens`.
    Completed,
    /// The executor reported a stop condition.
    Stopped,
    Failed {
        reason: String,
    },
    Cancelled {
        reason: CancelReason,
    },
}

/// One output token attributed to its session. `position` is the absolute
/// sequence position (`prompt_tokens + index`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamToken {
    pub index: usize,
    pub position: usize,
    pub value: u32,
}

/// Step-count measurements. Units are plan ticks, not wall-clock time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionMetrics {
    pub submitted_at: u64,
    pub admitted_at: Option<u64>,
    pub first_token_at: Option<u64>,
    pub finished_at: Option<u64>,
    pub tokens: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefillChunk {
    pub session: ServingSessionId,
    /// Absolute position of the first prompt token in this segment.
    pub start_position: usize,
    pub len: usize,
    pub completes_prefill: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ServingStep {
    pub id: u64,
    pub time_step: u64,
    pub decode: Vec<ServingSessionId>,
    pub prefill: Vec<PrefillChunk>,
    /// Ids of the earlier steps that were still in flight when this step was
    /// planned. The step is ordered after each of them: it is completed (or
    /// failed) only once they are. Empty at depth one.
    depends_on: Vec<u64>,
}

impl ServingStep {
    pub fn token_count(&self) -> usize {
        self.decode.len() + self.prefill.iter().map(|chunk| chunk.len).sum::<usize>()
    }

    /// Earlier in-flight steps this step was planned after.
    pub fn depends_on(&self) -> &[u64] {
        &self.depends_on
    }

    fn contains(&self, id: &ServingSessionId) -> bool {
        self.decode.contains(id) || self.prefill.iter().any(|chunk| chunk.session == *id)
    }

    /// Sessions this step carries, in decode then prefill order.
    fn sessions(&self) -> impl Iterator<Item = ServingSessionId> + '_ {
        self.decode
            .iter()
            .copied()
            .chain(self.prefill.iter().map(|chunk| chunk.session))
    }
}

/// Executor-reported result of one session in a step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StepOutcome {
    Token(u32),
    /// The token is delivered, then the session stops: the generation loop
    /// delivers its EOS token before it stops.
    StopAfter(u32),
    Stop,
    Failed(String),
    /// The executor cancels the session itself (for example, its wall-clock
    /// budget ran out before its next token). The loop records
    /// `Cancelled { reason }`, stops the session's future work, and releases its
    /// KV commitment under the same rules as [`ContinuousServingLoop::cancel`].
    /// Like a failure, it is accepted whether or not the step expected a token.
    Cancel(CancelReason),
    /// A prefill the executor could not run for lack of memory while other
    /// sessions hold some. Nothing of the session is kept: it goes back to
    /// waiting, at the head of its class, until another session has ended.
    Defer,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ServingError {
    InvalidPolicy {
        reason: &'static str,
    },
    InvalidRequest {
        reason: &'static str,
    },
    DuplicateSession(ServingSessionId),
    SessionNotFound(ServingSessionId),
    RequestExceedsKvCapacity {
        commit_tokens: usize,
        capacity_tokens: usize,
    },
    ChunkingUnsupported {
        prompt_tokens: usize,
        max_step_tokens: usize,
    },
    StepInFlight {
        step: u64,
    },
    NoStepInFlight,
    StepMismatch {
        expected: u64,
        actual: u64,
    },
    MissingStepOutcome(ServingSessionId),
    UnexpectedStepOutcome(ServingSessionId),
    StreamOverflow(ServingSessionId),
}

impl fmt::Display for ServingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy { reason } => write!(formatter, "invalid serving policy: {reason}"),
            Self::InvalidRequest { reason } => {
                write!(formatter, "invalid serving request: {reason}")
            }
            Self::DuplicateSession(id) => write!(formatter, "{id} is already submitted"),
            Self::SessionNotFound(id) => write!(formatter, "{id} is not known"),
            Self::RequestExceedsKvCapacity {
                commit_tokens,
                capacity_tokens,
            } => write!(
                formatter,
                "request commits {commit_tokens} tokens, above KV capacity {capacity_tokens}"
            ),
            Self::ChunkingUnsupported {
                prompt_tokens,
                max_step_tokens,
            } => write!(
                formatter,
                "prompt of {prompt_tokens} tokens exceeds the step budget {max_step_tokens} and the model does not support chunked prefill"
            ),
            Self::StepInFlight { step } => write!(formatter, "step {step} is still in flight"),
            Self::NoStepInFlight => write!(formatter, "no step is in flight"),
            Self::StepMismatch { expected, actual } => {
                write!(formatter, "completed step {actual}, expected {expected}")
            }
            Self::MissingStepOutcome(id) => {
                write!(formatter, "step outcome for {id} is required")
            }
            Self::UnexpectedStepOutcome(id) => {
                write!(formatter, "step outcome for {id} was not expected")
            }
            Self::StreamOverflow(id) => write!(formatter, "stream queue of {id} overflowed"),
        }
    }
}

impl Error for ServingError {}

#[derive(Debug)]
struct Session {
    request: ServingRequest,
    phase: SessionPhase,
    /// Prompt tokens bound from a shared prefix, which no step computes.
    prefilled: usize,
    processed: usize,
    generated: usize,
    holds_commit: bool,
    /// Sent back to waiting by [`StepOutcome::Defer`]; no session has ended
    /// since.
    deferred: bool,
    last_scheduled: u64,
    stalled_ticks: u64,
    stream: VecDeque<StreamToken>,
    metrics: SessionMetrics,
    outcome: Option<SessionOutcome>,
}

impl Session {
    fn commit_tokens(&self) -> usize {
        self.request.prompt_tokens + self.request.max_new_tokens
    }
}

#[derive(Debug)]
pub struct ContinuousServingLoop {
    policy: ServingPolicy,
    now: u64,
    next_step: u64,
    sessions: BTreeMap<ServingSessionId, Session>,
    committed_kv_tokens: usize,
    /// Maximum number of steps in flight at once (at least one).
    depth: usize,
    /// Steps planned and not yet completed or failed, oldest first.
    in_flight: VecDeque<ServingStep>,
}

impl ContinuousServingLoop {
    /// Creates a loop with one step in flight at a time.
    pub fn new(policy: ServingPolicy) -> Result<Self, ServingError> {
        Self::with_pipeline_depth(policy, 1)
    }

    /// Creates a loop that keeps up to `depth` steps in flight. Depth one is
    /// the default behavior of [`ContinuousServingLoop::new`].
    pub fn with_pipeline_depth(policy: ServingPolicy, depth: usize) -> Result<Self, ServingError> {
        policy.validate()?;
        if depth == 0 {
            return Err(ServingError::InvalidPolicy {
                reason: "pipeline depth must be non-zero",
            });
        }
        Ok(Self {
            policy,
            now: 0,
            next_step: 1,
            sessions: BTreeMap::new(),
            committed_kv_tokens: 0,
            depth,
            in_flight: VecDeque::new(),
        })
    }

    pub fn policy(&self) -> ServingPolicy {
        self.policy
    }

    pub fn pipeline_depth(&self) -> usize {
        self.depth
    }

    pub fn now(&self) -> u64 {
        self.now
    }

    pub fn committed_kv_tokens(&self) -> usize {
        self.committed_kv_tokens
    }

    /// The oldest step in flight, the one `complete_step` or `fail_step` must
    /// name next.
    pub fn in_flight(&self) -> Option<&ServingStep> {
        self.in_flight.front()
    }

    /// Every step in flight, oldest first.
    pub fn in_flight_steps(&self) -> impl Iterator<Item = &ServingStep> + '_ {
        self.in_flight.iter()
    }

    /// Whether `id` belongs to some step in flight.
    fn is_in_flight(&self, id: &ServingSessionId) -> bool {
        self.in_flight.iter().any(|step| step.contains(id))
    }

    pub fn phase(&self, id: ServingSessionId) -> Option<SessionPhase> {
        self.sessions.get(&id).map(|session| session.phase)
    }

    pub fn outcome(&self, id: ServingSessionId) -> Option<&SessionOutcome> {
        self.sessions
            .get(&id)
            .and_then(|session| session.outcome.as_ref())
    }

    pub fn metrics(&self, id: ServingSessionId) -> Option<SessionMetrics> {
        self.sessions.get(&id).map(|session| session.metrics)
    }

    pub fn stream_len(&self, id: ServingSessionId) -> Option<usize> {
        self.sessions.get(&id).map(|session| session.stream.len())
    }

    /// Whether any submitted session has not reached a terminal outcome.
    pub fn has_unfinished_sessions(&self) -> bool {
        self.sessions
            .values()
            .any(|session| session.phase != SessionPhase::Finished)
    }

    /// Prefill tokens one step may take under the time budget (E02). Always at
    /// least one token when a budget is set, because validation requires the
    /// budget to cover one estimated token.
    fn prefill_time_cap(&self) -> usize {
        match self.policy.prefill_time_budget_micros {
            Some(budget) => usize::try_from(budget / self.policy.prefill_token_cost_micros)
                .unwrap_or(usize::MAX),
            None => usize::MAX,
        }
    }

    pub fn submit(&mut self, request: ServingRequest) -> Result<(), ServingError> {
        if request.prompt_tokens == 0 || request.max_new_tokens == 0 {
            return Err(ServingError::InvalidRequest {
                reason: "prompt and generation budgets must be non-zero",
            });
        }
        if self.sessions.contains_key(&request.id) {
            return Err(ServingError::DuplicateSession(request.id));
        }
        let commit_tokens = request
            .prompt_tokens
            .checked_add(request.max_new_tokens)
            .ok_or(ServingError::InvalidRequest {
                reason: "token budget overflows",
            })?;
        if commit_tokens > self.policy.kv_capacity_tokens {
            return Err(ServingError::RequestExceedsKvCapacity {
                commit_tokens,
                capacity_tokens: self.policy.kv_capacity_tokens,
            });
        }
        // Explicit rejection instead of a partial, unsegmented prefill.
        if request.prompt_tokens > self.policy.max_step_tokens && !request.supports_chunked_prefill
        {
            return Err(ServingError::ChunkingUnsupported {
                prompt_tokens: request.prompt_tokens,
                max_step_tokens: self.policy.max_step_tokens,
            });
        }
        self.sessions.insert(
            request.id,
            Session {
                request,
                phase: SessionPhase::Waiting,
                prefilled: 0,
                processed: 0,
                generated: 0,
                holds_commit: false,
                deferred: false,
                last_scheduled: 0,
                stalled_ticks: 0,
                stream: VecDeque::new(),
                metrics: SessionMetrics {
                    submitted_at: self.now,
                    admitted_at: None,
                    first_token_at: None,
                    finished_at: None,
                    tokens: 0,
                },
                outcome: None,
            },
        );
        Ok(())
    }

    /// Submits a session whose first `prefilled` prompt tokens are already
    /// bound from a shared prefix (`reuse-compatible-prefixes-in-batches`).
    /// The loop plans only the remaining prompt, starting at `prefilled`; the
    /// executor is responsible for those rows being in the session's KV before
    /// its first chunk runs. `prefilled` must be strictly below the prompt
    /// length, so the suffix always produces the first token's logits.
    pub fn submit_with_prefilled_prefix(
        &mut self,
        request: ServingRequest,
        prefilled: usize,
    ) -> Result<(), ServingError> {
        if prefilled == 0 || prefilled >= request.prompt_tokens {
            return Err(ServingError::InvalidRequest {
                reason: "a bound prefix must be a non-empty strict prefix of the prompt",
            });
        }
        self.submit(request)?;
        if let Some(session) = self.sessions.get_mut(&request.id) {
            session.prefilled = prefilled;
            session.processed = prefilled;
        }
        Ok(())
    }

    /// Cancels a session. Its future work stops now. If it is part of the
    /// step in flight, its KV commitment is kept until that step completes.
    pub fn cancel(&mut self, id: ServingSessionId) -> Result<(), ServingError> {
        if !self.sessions.contains_key(&id) {
            return Err(ServingError::SessionNotFound(id));
        }
        self.finish_session(
            id,
            SessionOutcome::Cancelled {
                reason: CancelReason::Requested,
            },
        );
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Forgets a finished session: its stream, outcome and metrics. A loop
    /// that serves sessions as they arrive calls it, or it grows with every
    /// session it ever served. `false` when the session is unknown, still
    /// running, or part of a step in flight; it is then kept.
    pub fn forget(&mut self, id: ServingSessionId) -> bool {
        let forgettable = self.phase(id) == Some(SessionPhase::Finished) && !self.is_in_flight(&id);
        forgettable && self.sessions.remove(&id).is_some()
    }

    /// Removes up to `max` queued tokens for a consumer.
    pub fn drain_stream(
        &mut self,
        id: ServingSessionId,
        max: usize,
    ) -> Result<Vec<StreamToken>, ServingError> {
        let session = self
            .sessions
            .get_mut(&id)
            .ok_or(ServingError::SessionNotFound(id))?;
        let count = max.min(session.stream.len());
        Ok(session.stream.drain(..count).collect())
    }

    /// Plans the next mixed step, or returns `None` when nothing is runnable.
    pub fn plan_step(&mut self) -> Result<Option<ServingStep>, ServingError> {
        if self.in_flight.len() >= self.depth
            && let Some(oldest) = self.in_flight.front()
        {
            return Err(ServingError::StepInFlight { step: oldest.id });
        }
        self.now += 1;
        self.expire_deadlines();
        self.apply_stream_budgets();
        self.admit_waiting();

        let budget = self.policy.max_step_tokens;

        let mut prefill_order = self.ready_ids(SessionPhase::Prefill);
        prefill_order.sort_by_key(|id| {
            let session = &self.sessions[id];
            (
                std::cmp::Reverse(self.effective_priority(session)),
                session.last_scheduled,
                *id,
            )
        });
        // The head prefill's segment is reserved first so decode cannot starve it.
        let reserve = prefill_order
            .first()
            .map(|id| self.required_prefill_tokens(id))
            .unwrap_or(0);

        let mut decode_order = self.ready_ids(SessionPhase::Decode);
        decode_order.sort_by_key(|id| (self.sessions[id].last_scheduled, *id));
        let decode: Vec<ServingSessionId> = decode_order
            .into_iter()
            .take(budget.saturating_sub(reserve))
            .collect();

        let mut left = budget - decode.len();
        // Time budget (E02) limits chunkable prefill only; an unsegmentable
        // prompt that fits the token budget still runs whole, so it cannot
        // starve behind the time cap.
        let mut time_left = self.prefill_time_cap();
        let mut prefill = Vec::new();
        for id in prefill_order {
            if left == 0 {
                break;
            }
            let session = &self.sessions[&id];
            let remaining = session.request.prompt_tokens - session.processed;
            let len = if session.request.supports_chunked_prefill {
                remaining
                    .min(self.policy.max_prefill_chunk_tokens)
                    .min(left)
                    .min(time_left)
            } else if remaining <= left {
                remaining
            } else {
                0
            };
            if len == 0 {
                continue;
            }
            prefill.push(PrefillChunk {
                session: id,
                start_position: session.processed,
                len,
                completes_prefill: len == remaining,
            });
            left -= len;
            time_left = time_left.saturating_sub(len);
        }

        if decode.is_empty() && prefill.is_empty() {
            return Ok(None);
        }
        for id in decode
            .iter()
            .copied()
            .chain(prefill.iter().map(|chunk| chunk.session))
        {
            if let Some(session) = self.sessions.get_mut(&id) {
                session.last_scheduled = self.now;
            }
        }
        let step = ServingStep {
            id: self.next_step,
            time_step: self.now,
            decode,
            prefill,
            depends_on: self.in_flight.iter().map(|earlier| earlier.id).collect(),
        };
        self.next_step += 1;
        self.in_flight.push_back(step.clone());
        Ok(Some(step))
    }

    /// Applies the executor's outcomes for the in-flight step. Outcomes are
    /// validated before any state changes; on error the step stays in flight.
    pub fn complete_step(
        &mut self,
        step_id: u64,
        outcomes: &BTreeMap<ServingSessionId, StepOutcome>,
    ) -> Result<(), ServingError> {
        let step = self.oldest_step_for(step_id)?;
        for id in outcomes.keys() {
            if !step.contains(id) {
                return Err(ServingError::UnexpectedStepOutcome(*id));
            }
        }
        // (session, whether a token or stop is expected from this step)
        let mut expectations: Vec<(ServingSessionId, bool)> = Vec::new();
        expectations.extend(step.decode.iter().map(|id| (*id, true)));
        expectations.extend(
            step.prefill
                .iter()
                .map(|chunk| (chunk.session, chunk.completes_prefill)),
        );
        for (id, emits) in &expectations {
            let session = &self.sessions[id];
            if session.phase == SessionPhase::Finished {
                continue;
            }
            match outcomes.get(id) {
                None if *emits => return Err(ServingError::MissingStepOutcome(*id)),
                Some(StepOutcome::Token(_) | StepOutcome::StopAfter(_) | StepOutcome::Stop)
                    if !*emits =>
                {
                    return Err(ServingError::UnexpectedStepOutcome(*id));
                }
                Some(StepOutcome::Defer) if session.phase != SessionPhase::Prefill => {
                    return Err(ServingError::UnexpectedStepOutcome(*id));
                }
                Some(StepOutcome::Token(_) | StepOutcome::StopAfter(_))
                    if session.stream.len() >= self.policy.stream_capacity =>
                {
                    return Err(ServingError::StreamOverflow(*id));
                }
                _ => {}
            }
        }

        self.in_flight.pop_front();
        // First, so that a session ending in this very step ends the wait.
        for (id, _) in &expectations {
            if outcomes.get(id) == Some(&StepOutcome::Defer) {
                self.defer(*id);
            }
        }
        for (id, _) in &expectations {
            if matches!(
                self.sessions[id].phase,
                SessionPhase::Finished | SessionPhase::Waiting
            ) {
                continue;
            }
            let outcome = outcomes.get(id).cloned();
            if let Some(chunk) = step.prefill.iter().find(|chunk| chunk.session == *id) {
                self.apply_prefill(*chunk, outcome);
            } else {
                self.apply_decode(*id, outcome);
            }
        }
        self.release_retired();
        Ok(())
    }

    /// Fails the oldest in-flight step as a whole. Only the sessions of that
    /// step fail, with `reason`. Their progress is not applied and their KV
    /// commitments are retired once no other in-flight step holds them. Later
    /// in-flight steps carry disjoint sessions and continue unchanged, and
    /// must still be completed or failed in order.
    pub fn fail_step(&mut self, step_id: u64, reason: &str) -> Result<(), ServingError> {
        let step = self.oldest_step_for(step_id)?;
        self.in_flight.pop_front();
        for id in step.sessions() {
            self.finish_session(
                id,
                SessionOutcome::Failed {
                    reason: reason.to_owned(),
                },
            );
        }
        self.release_retired();
        Ok(())
    }

    /// The oldest in-flight step, provided the caller names it. Errors leave
    /// the in-flight window unchanged.
    fn oldest_step_for(&self, step_id: u64) -> Result<ServingStep, ServingError> {
        match self.in_flight.front() {
            None => Err(ServingError::NoStepInFlight),
            Some(step) if step.id != step_id => Err(ServingError::StepMismatch {
                expected: step.id,
                actual: step_id,
            }),
            Some(step) => Ok(step.clone()),
        }
    }

    fn apply_decode(&mut self, id: ServingSessionId, outcome: Option<StepOutcome>) {
        match outcome {
            Some(StepOutcome::Token(value)) => self.emit_token(id, value),
            Some(StepOutcome::StopAfter(value)) => {
                self.emit_token(id, value);
                self.finish_session(id, SessionOutcome::Stopped);
            }
            Some(StepOutcome::Stop) => {
                self.finish_session(id, SessionOutcome::Stopped);
            }
            Some(StepOutcome::Failed(reason)) => {
                self.finish_session(id, SessionOutcome::Failed { reason });
            }
            Some(StepOutcome::Cancel(reason)) => {
                self.finish_session(id, SessionOutcome::Cancelled { reason });
            }
            Some(StepOutcome::Defer) | None => {}
        }
    }

    /// Sends a prefilling session back to waiting, with nothing processed.
    fn defer(&mut self, id: ServingSessionId) {
        let Some(session) = self.sessions.get_mut(&id) else {
            return;
        };
        if session.phase != SessionPhase::Prefill {
            return;
        }
        session.phase = SessionPhase::Waiting;
        session.processed = session.prefilled;
        session.deferred = true;
        if std::mem::take(&mut session.holds_commit) {
            self.committed_kv_tokens -= session.commit_tokens();
        }
    }

    fn apply_prefill(&mut self, chunk: PrefillChunk, outcome: Option<StepOutcome>) {
        let id = chunk.session;
        if let Some(session) = self.sessions.get_mut(&id) {
            session.processed += chunk.len;
        }
        if !chunk.completes_prefill {
            match outcome {
                Some(StepOutcome::Failed(reason)) => {
                    self.finish_session(id, SessionOutcome::Failed { reason });
                }
                Some(StepOutcome::Cancel(reason)) => {
                    self.finish_session(id, SessionOutcome::Cancelled { reason });
                }
                _ => {}
            }
            return;
        }
        match outcome {
            Some(StepOutcome::Token(value)) => {
                if let Some(session) = self.sessions.get_mut(&id) {
                    session.phase = SessionPhase::Decode;
                }
                self.emit_token(id, value);
            }
            Some(StepOutcome::StopAfter(value)) => {
                if let Some(session) = self.sessions.get_mut(&id) {
                    session.phase = SessionPhase::Decode;
                }
                self.emit_token(id, value);
                self.finish_session(id, SessionOutcome::Stopped);
            }
            Some(StepOutcome::Stop) => {
                self.finish_session(id, SessionOutcome::Stopped);
            }
            Some(StepOutcome::Failed(reason)) => {
                self.finish_session(id, SessionOutcome::Failed { reason });
            }
            Some(StepOutcome::Cancel(reason)) => {
                self.finish_session(id, SessionOutcome::Cancelled { reason });
            }
            Some(StepOutcome::Defer) | None => {}
        }
    }

    fn emit_token(&mut self, id: ServingSessionId, value: u32) {
        let now = self.now;
        let Some(session) = self.sessions.get_mut(&id) else {
            return;
        };
        let index = session.generated;
        session.stream.push_back(StreamToken {
            index,
            position: session.request.prompt_tokens + index,
            value,
        });
        session.generated += 1;
        session.metrics.tokens = session.generated;
        if session.metrics.first_token_at.is_none() {
            session.metrics.first_token_at = Some(now);
        }
        let done = session.generated >= session.request.max_new_tokens;
        if done {
            self.finish_session(id, SessionOutcome::Completed);
        }
    }

    fn finish_session(&mut self, id: ServingSessionId, outcome: SessionOutcome) {
        let now = self.now;
        let Some(session) = self.sessions.get_mut(&id) else {
            return;
        };
        if session.phase == SessionPhase::Finished {
            return;
        }
        session.phase = SessionPhase::Finished;
        session.outcome = Some(outcome);
        session.metrics.finished_at = Some(now);
        for session in self.sessions.values_mut() {
            session.deferred = false;
        }
        self.release_retired();
    }

    /// Releases the KV commitment of finished sessions that are no longer part
    /// of any step in flight. Their slots become reusable only at this point.
    fn release_retired(&mut self) {
        let mut released = 0;
        for (id, session) in self.sessions.iter_mut() {
            if session.holds_commit
                && session.phase == SessionPhase::Finished
                && !self.in_flight.iter().any(|step| step.contains(id))
            {
                session.holds_commit = false;
                released += session.commit_tokens();
            }
        }
        self.committed_kv_tokens -= released;
    }

    fn expire_deadlines(&mut self) {
        let now = self.now;
        let expired: Vec<ServingSessionId> = self
            .sessions
            .iter()
            .filter(|(_, session)| {
                session.phase != SessionPhase::Finished
                    && session.request.deadline_step.is_some_and(|step| now > step)
            })
            .map(|(id, _)| *id)
            .collect();
        for id in expired {
            self.finish_session(
                id,
                SessionOutcome::Cancelled {
                    reason: CancelReason::DeadlineExpired,
                },
            );
        }
    }

    fn apply_stream_budgets(&mut self) {
        let capacity = self.policy.stream_capacity;
        let budget = self.policy.stall_budget_steps;
        let mut exhausted = Vec::new();
        for (id, session) in self.sessions.iter_mut() {
            if matches!(session.phase, SessionPhase::Prefill | SessionPhase::Decode) {
                if session.stream.len() >= capacity {
                    session.stalled_ticks += 1;
                    if session.stalled_ticks > budget {
                        exhausted.push(*id);
                    }
                } else {
                    session.stalled_ticks = 0;
                }
            }
        }
        for id in exhausted {
            self.finish_session(
                id,
                SessionOutcome::Cancelled {
                    reason: CancelReason::StreamBudgetExhausted,
                },
            );
        }
    }

    /// Admits waiting sessions in priority order. Admission is head-of-line:
    /// a blocked higher-ranked session is never bypassed, so it cannot starve.
    fn admit_waiting(&mut self) {
        let mut waiting = self.ids_in_phase(SessionPhase::Waiting);
        waiting.sort_by_key(|id| {
            let session = &self.sessions[id];
            (
                std::cmp::Reverse(self.effective_priority(session)),
                session.metrics.submitted_at,
                *id,
            )
        });
        let active = self.ids_in_phase(SessionPhase::Prefill).len()
            + self.ids_in_phase(SessionPhase::Decode).len();
        let free_slots = self.policy.max_active_sessions.saturating_sub(active);
        let now = self.now;
        for id in waiting.into_iter().take(free_slots) {
            let commit = self.sessions[&id].commit_tokens();
            let held = self.committed_kv_tokens;
            // A deferred session waits only while another holds memory.
            if (self.sessions[&id].deferred && held > 0)
                || held + commit > self.policy.kv_capacity_tokens
            {
                break;
            }
            let session = self.sessions.get_mut(&id).expect("waiting session exists");
            session.phase = SessionPhase::Prefill;
            session.holds_commit = true;
            session.metrics.admitted_at = Some(now);
            self.committed_kv_tokens += commit;
        }
    }

    /// Base priority plus one level per `aging_steps_per_level` ticks waited.
    fn effective_priority(&self, session: &Session) -> u64 {
        let waited = self.now.saturating_sub(session.metrics.submitted_at);
        u64::from(session.request.priority) + waited / self.policy.aging_steps_per_level
    }

    fn required_prefill_tokens(&self, id: &ServingSessionId) -> usize {
        let session = &self.sessions[id];
        let remaining = session.request.prompt_tokens - session.processed;
        let needed = if session.request.supports_chunked_prefill {
            remaining.min(self.policy.max_prefill_chunk_tokens)
        } else {
            remaining
        };
        needed.min(self.policy.max_step_tokens)
    }

    /// Sessions of `phase` that can take part in the next step. A session that
    /// belongs to a step in flight is excluded: its progress and its next token
    /// are not known until that step completes.
    fn ready_ids(&self, phase: SessionPhase) -> Vec<ServingSessionId> {
        let capacity = self.policy.stream_capacity;
        self.sessions
            .iter()
            .filter(|(id, session)| {
                session.phase == phase && session.stream.len() < capacity && !self.is_in_flight(id)
            })
            .map(|(id, _)| *id)
            .collect()
    }

    fn ids_in_phase(&self, phase: SessionPhase) -> Vec<ServingSessionId> {
        self.sessions
            .iter()
            .filter(|(_, session)| session.phase == phase)
            .map(|(id, _)| *id)
            .collect()
    }
}

/// Sessions that hold KV commitments right now, for invariant checks.
pub fn held_sessions(loop_state: &ContinuousServingLoop) -> BTreeSet<ServingSessionId> {
    loop_state
        .sessions
        .iter()
        .filter(|(_, session)| session.holds_commit)
        .map(|(id, _)| *id)
        .collect()
}

/// Executes one planned step and reports the outcome of every session the
/// step expects to emit (decode sessions, and prefill chunks that complete a
/// prompt).
pub trait ServingStepExecutor {
    fn execute(&mut self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome>;
}

/// Executor that replays token sequences computed ahead of time, one token per
/// emitting step. A session whose sequence is exhausted stops.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrecomputedTokenExecutor {
    streams: BTreeMap<ServingSessionId, VecDeque<u32>>,
}

impl PrecomputedTokenExecutor {
    pub fn new(sequences: impl IntoIterator<Item = (ServingSessionId, Vec<u32>)>) -> Self {
        Self {
            streams: sequences
                .into_iter()
                .map(|(id, tokens)| (id, tokens.into_iter().collect()))
                .collect(),
        }
    }
}

impl ServingStepExecutor for PrecomputedTokenExecutor {
    fn execute(&mut self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome> {
        step.decode
            .iter()
            .copied()
            .chain(
                step.prefill
                    .iter()
                    .filter(|chunk| chunk.completes_prefill)
                    .map(|chunk| chunk.session),
            )
            .map(|id| {
                let outcome = match self.streams.get_mut(&id).and_then(VecDeque::pop_front) {
                    Some(token) => StepOutcome::Token(token),
                    None => StepOutcome::Stop,
                };
                (id, outcome)
            })
            .collect()
    }
}

/// Drives the loop until every submitted session is finished. Stream tokens
/// are drained after each step, so the bounded per-session queues never
/// overflow for a consumer that keeps up. Returns the tokens per session.
pub fn drive_to_completion(
    loop_state: &mut ContinuousServingLoop,
    executor: &mut dyn ServingStepExecutor,
    sessions: &[ServingSessionId],
) -> Result<BTreeMap<ServingSessionId, Vec<u32>>, ServingError> {
    let mut delivered: BTreeMap<ServingSessionId, Vec<u32>> =
        sessions.iter().map(|id| (*id, Vec::new())).collect();
    while loop_state.has_unfinished_sessions() {
        let Some(step) = loop_state.plan_step()? else {
            // Planning expires deadlines and applies cancellation, so the last
            // unfinished session may reach a terminal outcome during planning.
            // That is normal termination, not lack of progress.
            if !loop_state.has_unfinished_sessions() {
                break;
            }
            return Err(ServingError::InvalidRequest {
                reason: "serving loop made no progress with unfinished sessions",
            });
        };
        let outcomes = executor.execute(&step);
        loop_state.complete_step(step.id, &outcomes)?;
        for id in sessions {
            let tokens = loop_state.drain_stream(*id, usize::MAX)?;
            delivered
                .entry(*id)
                .or_default()
                .extend(tokens.into_iter().map(|token| token.value));
        }
    }
    Ok(delivered)
}

/// Selects how precomputed per-session generations are served.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ServingEntry {
    /// Tokens are returned exactly as produced. The default.
    #[default]
    Direct,
    /// Tokens are delivered through the continuous serving loop with the given
    /// policy: admission against KV capacity, bounded stream queues, deadlines
    /// and cancellation. Tokens are unchanged by construction.
    ContinuousLoop(ServingPolicy),
}

/// Serves already generated token sequences under the selected entry. Each
/// request's `max_new_tokens` must equal its sequence length.
pub fn serve_precomputed(
    entry: ServingEntry,
    sessions: &[(ServingRequest, Vec<u32>)],
) -> Result<BTreeMap<ServingSessionId, Vec<u32>>, ServingError> {
    for (request, tokens) in sessions {
        if request.max_new_tokens != tokens.len() {
            return Err(ServingError::InvalidRequest {
                reason: "max_new_tokens must equal the precomputed sequence length",
            });
        }
    }
    match entry {
        ServingEntry::Direct => Ok(sessions
            .iter()
            .map(|(request, tokens)| (request.id, tokens.clone()))
            .collect()),
        ServingEntry::ContinuousLoop(policy) => {
            let mut loop_state = ContinuousServingLoop::new(policy)?;
            for (request, _) in sessions {
                loop_state.submit(*request)?;
            }
            let ids: Vec<ServingSessionId> = sessions.iter().map(|(r, _)| r.id).collect();
            let mut executor = PrecomputedTokenExecutor::new(
                sessions
                    .iter()
                    .map(|(request, tokens)| (request.id, tokens.clone())),
            );
            drive_to_completion(&mut loop_state, &mut executor, &ids)
        }
    }
}

#[cfg(test)]
mod tests;
