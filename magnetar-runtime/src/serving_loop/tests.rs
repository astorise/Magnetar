//! Unit and contract tests for the continuous serving loop core.
//!
//! The executor here is a deterministic simulator: a token is a pure function
//! of (session, absolute position). The tests prove scheduling, accounting,
//! stream attribution and isolation. They do not prove model numerics.

use super::*;

fn policy() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 8,
        max_prefill_chunk_tokens: 4,
        max_active_sessions: 4,
        kv_capacity_tokens: 1024,
        stream_capacity: 4,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    }
}

fn request(id: u64, prompt: usize, max_new: usize) -> ServingRequest {
    ServingRequest {
        id: ServingSessionId::new(id),
        prompt_tokens: prompt,
        max_new_tokens: max_new,
        priority: 0,
        deadline_step: None,
        supports_chunked_prefill: true,
    }
}

fn sid(id: u64) -> ServingSessionId {
    ServingSessionId::new(id)
}

fn reference_token(id: ServingSessionId, position: usize) -> u32 {
    (id.get() as u32)
        .wrapping_mul(7919)
        .wrapping_add(position as u32)
}

/// The per-session reference: what an isolated run of `request` must emit.
fn expected_trace(request: ServingRequest) -> Vec<StreamToken> {
    (0..request.max_new_tokens)
        .map(|index| {
            let position = request.prompt_tokens + index;
            StreamToken {
                index,
                position,
                value: reference_token(request.id, position),
            }
        })
        .collect()
}

/// Drives the loop with a simulated executor and records every token per session.
struct Harness {
    lp: ContinuousServingLoop,
    requests: BTreeMap<ServingSessionId, ServingRequest>,
    processed: BTreeMap<ServingSessionId, usize>,
    emitted: BTreeMap<ServingSessionId, usize>,
    traces: BTreeMap<ServingSessionId, Vec<StreamToken>>,
    undrained: BTreeSet<ServingSessionId>,
}

impl Harness {
    fn new(policy: ServingPolicy) -> Self {
        Self {
            lp: ContinuousServingLoop::new(policy).expect("valid policy"),
            requests: BTreeMap::new(),
            processed: BTreeMap::new(),
            emitted: BTreeMap::new(),
            traces: BTreeMap::new(),
            undrained: BTreeSet::new(),
        }
    }

    fn submit(&mut self, request: ServingRequest) {
        self.lp.submit(request).expect("submit accepted");
        self.requests.insert(request.id, request);
        self.processed.insert(request.id, 0);
        self.emitted.insert(request.id, 0);
        self.traces.insert(request.id, Vec::new());
    }

    /// One plan / execute / complete cycle. `fail` makes that session report
    /// a failure instead of its token.
    fn tick(&mut self, fail: Option<ServingSessionId>) -> Option<ServingStep> {
        let step = self.lp.plan_step().expect("plan")?;
        let mut outcomes = self.executor_outcomes(&step);
        if let Some(id) = fail {
            outcomes.insert(id, StepOutcome::Failed("executor error".into()));
        }
        self.complete(&step, &outcomes);
        Some(step)
    }

    /// The simulated executor: a decode emits the token at the next position;
    /// a completing prefill emits the token at the prompt boundary.
    fn executor_outcomes(&self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome> {
        let mut outcomes = BTreeMap::new();
        for id in &step.decode {
            let position = self.requests[id].prompt_tokens + self.emitted[id];
            outcomes.insert(*id, StepOutcome::Token(reference_token(*id, position)));
        }
        for chunk in &step.prefill {
            // Absolute positions: each segment starts exactly where the last ended.
            assert_eq!(chunk.start_position, self.processed[&chunk.session]);
            if chunk.completes_prefill {
                let position = self.requests[&chunk.session].prompt_tokens;
                outcomes.insert(
                    chunk.session,
                    StepOutcome::Token(reference_token(chunk.session, position)),
                );
            }
        }
        outcomes
    }

    fn complete(&mut self, step: &ServingStep, outcomes: &BTreeMap<ServingSessionId, StepOutcome>) {
        let live: BTreeSet<ServingSessionId> = step
            .decode
            .iter()
            .copied()
            .chain(step.prefill.iter().map(|chunk| chunk.session))
            .filter(|id| self.lp.phase(*id) != Some(SessionPhase::Finished))
            .collect();
        self.lp
            .complete_step(step.id, outcomes)
            .expect("complete step");
        for chunk in &step.prefill {
            *self.processed.get_mut(&chunk.session).unwrap() += chunk.len;
        }
        for id in &live {
            if matches!(outcomes.get(id), Some(StepOutcome::Token(_))) {
                *self.emitted.get_mut(id).unwrap() += 1;
            }
        }
        self.drain_all();
        self.check_invariants();
    }

    fn drain_all(&mut self) {
        for id in self.requests.keys().copied().collect::<Vec<_>>() {
            if self.undrained.contains(&id) {
                continue;
            }
            let tokens = self.lp.drain_stream(id, usize::MAX).expect("drain");
            self.traces.get_mut(&id).unwrap().extend(tokens);
        }
    }

    fn check_invariants(&self) {
        let capacity = self.lp.policy().stream_capacity;
        for id in self.requests.keys() {
            assert!(self.lp.stream_len(*id).unwrap() <= capacity);
        }
        let held_total: usize = held_sessions(&self.lp)
            .iter()
            .map(|id| {
                let request = self.requests[id];
                request.prompt_tokens + request.max_new_tokens
            })
            .sum();
        assert_eq!(self.lp.committed_kv_tokens(), held_total);
        assert!(self.lp.committed_kv_tokens() <= self.lp.policy().kv_capacity_tokens);
    }

    fn run_to_idle(&mut self) {
        for _ in 0..10_000 {
            if !self.lp.has_unfinished_sessions() {
                return;
            }
            self.tick(None);
        }
        panic!("serving loop did not drain");
    }
}

#[test]
fn policy_validation_rejects_invalid_budgets() {
    let mut zero = policy();
    zero.stream_capacity = 0;
    assert!(matches!(
        ContinuousServingLoop::new(zero),
        Err(ServingError::InvalidPolicy { .. })
    ));

    // A chunk may take at most half of a step so decode keeps the other half.
    let mut oversized_chunk = policy();
    oversized_chunk.max_prefill_chunk_tokens = 5;
    assert!(matches!(
        ContinuousServingLoop::new(oversized_chunk),
        Err(ServingError::InvalidPolicy { .. })
    ));

    let mut no_aging = policy();
    no_aging.aging_steps_per_level = 0;
    assert!(ContinuousServingLoop::new(no_aging).is_err());
}

#[test]
fn submit_rejects_invalid_requests_without_changing_state() {
    let mut lp = ContinuousServingLoop::new(policy()).unwrap();
    assert!(matches!(
        lp.submit(request(1, 0, 1)),
        Err(ServingError::InvalidRequest { .. })
    ));
    lp.submit(request(1, 2, 2)).unwrap();
    assert_eq!(
        lp.submit(request(1, 2, 2)),
        Err(ServingError::DuplicateSession(sid(1)))
    );

    let mut tight = policy();
    tight.kv_capacity_tokens = 10;
    let mut lp = ContinuousServingLoop::new(tight).unwrap();
    assert_eq!(
        lp.submit(request(2, 8, 4)),
        Err(ServingError::RequestExceedsKvCapacity {
            commit_tokens: 12,
            capacity_tokens: 10,
        })
    );
    assert_eq!(lp.phase(sid(2)), None);

    // A prompt above the step budget needs chunking; without it, reject explicitly.
    let mut unchunkable = request(3, 9, 1);
    unchunkable.supports_chunked_prefill = false;
    let mut lp = ContinuousServingLoop::new(policy()).unwrap();
    assert_eq!(
        lp.submit(unchunkable),
        Err(ServingError::ChunkingUnsupported {
            prompt_tokens: 9,
            max_step_tokens: 8,
        })
    );
    assert_eq!(lp.phase(sid(3)), None);
    assert_eq!(lp.committed_kv_tokens(), 0);
}

#[test]
fn single_session_prefill_is_segmented_with_absolute_positions() {
    let mut harness = Harness::new(policy());
    let session = request(1, 10, 3);
    harness.submit(session);

    let chunks: Vec<(usize, usize, bool)> = (0..3)
        .map(|_| {
            let step = harness.tick(None).expect("prefill step");
            assert!(step.decode.is_empty());
            let chunk = step.prefill[0];
            (chunk.start_position, chunk.len, chunk.completes_prefill)
        })
        .collect();
    assert_eq!(chunks, vec![(0, 4, false), (4, 4, false), (8, 2, true)]);

    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(1)], expected_trace(session));
    assert_eq!(harness.lp.outcome(sid(1)), Some(&SessionOutcome::Completed));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
}

#[test]
fn long_prefill_does_not_starve_active_decode() {
    let mut harness = Harness::new(policy());
    let decoder = request(1, 2, 60);
    let long = request(2, 40, 1);
    harness.submit(decoder);
    harness.tick(None); // decoder prefills and emits its first token
    harness.submit(long);

    let mut long_steps = 0;
    while harness.lp.phase(sid(2)) != Some(SessionPhase::Finished) {
        let step = harness.tick(None).expect("work remains");
        if step.prefill.iter().any(|chunk| chunk.session == sid(2)) {
            long_steps += 1;
            // While the long prompt is segmented, the decoder still advances every step.
            assert!(
                step.decode.contains(&sid(1)),
                "decode starved at step {}",
                step.id
            );
            for chunk in step.prefill.iter().filter(|c| c.session == sid(2)) {
                assert!(chunk.len <= policy().max_prefill_chunk_tokens);
            }
        }
    }
    // 40 prompt tokens at 4 per step (budget 8 minus the decode reservation of 4).
    assert_eq!(long_steps, 10);
    assert_eq!(harness.traces[&sid(2)], expected_trace(long));
}

#[test]
fn sessions_entering_and_leaving_match_per_session_reference() {
    let sessions = [
        request(1, 5, 6),
        request(2, 9, 2),
        request(3, 3, 7),
        request(4, 12, 4),
    ];

    // Mixed run: sessions enter at different ticks while others are still running.
    let mut mixed = Harness::new(policy());
    mixed.submit(sessions[0]);
    mixed.tick(None);
    mixed.submit(sessions[1]);
    mixed.tick(None);
    mixed.tick(None);
    mixed.submit(sessions[2]);
    mixed.tick(None);
    mixed.submit(sessions[3]);
    mixed.run_to_idle();

    for session in sessions {
        // Isolated reference: the same session alone through the same loop.
        let mut alone = Harness::new(policy());
        alone.submit(session);
        alone.run_to_idle();
        assert_eq!(mixed.traces[&session.id], alone.traces[&session.id]);
        assert_eq!(mixed.traces[&session.id], expected_trace(session));
        assert_eq!(
            mixed.lp.outcome(session.id),
            Some(&SessionOutcome::Completed)
        );
    }
}

#[test]
fn released_slot_is_reused_only_after_its_step_completes() {
    let mut tight = policy();
    tight.kv_capacity_tokens = 8; // one session (commit 4 + 4) at a time
    let mut harness = Harness::new(tight);
    harness.submit(request(1, 4, 4));
    harness.submit(request(2, 4, 4));

    for _ in 0..3 {
        harness.tick(None);
    }
    // The fourth (final) token of session 1 is in flight.
    let step = harness.lp.plan_step().unwrap().expect("final token step");
    assert_eq!(step.decode, vec![sid(1)]);
    assert_eq!(harness.lp.phase(sid(2)), Some(SessionPhase::Waiting));
    assert_eq!(harness.lp.committed_kv_tokens(), 8);

    let outcomes = harness.executor_outcomes(&step);
    harness.complete(&step, &outcomes);
    assert_eq!(harness.lp.outcome(sid(1)), Some(&SessionOutcome::Completed));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);

    harness.tick(None);
    assert_ne!(harness.lp.phase(sid(2)), Some(SessionPhase::Waiting));
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(1)], expected_trace(request(1, 4, 4)));
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 4)));
}

#[test]
fn mid_flight_cancel_stops_future_work_and_keeps_slot_until_completion() {
    let mut exact = policy();
    exact.kv_capacity_tokens = 28; // exactly two sessions of commit 14
    let mut harness = Harness::new(exact);
    harness.submit(request(1, 4, 10));
    harness.submit(request(2, 4, 10));
    harness.tick(None); // both prefill and emit their first token
    harness.submit(request(3, 4, 10));

    let step = harness.lp.plan_step().unwrap().expect("decode step");
    assert_eq!(step.decode, vec![sid(1), sid(2)]);
    let emitted_by_a = harness.traces[&sid(1)].len();

    harness.lp.cancel(sid(1)).unwrap();
    assert_eq!(harness.lp.phase(sid(1)), Some(SessionPhase::Finished));
    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::Requested
        })
    );
    // The cancelled session's slot is still held by the in-flight step.
    assert_eq!(harness.lp.committed_kv_tokens(), 28);
    assert_eq!(harness.lp.phase(sid(3)), Some(SessionPhase::Waiting));

    // The executor still reports a token for the cancelled session; it must be discarded.
    let mut outcomes = BTreeMap::new();
    outcomes.insert(sid(1), StepOutcome::Token(1));
    outcomes.insert(sid(2), StepOutcome::Token(reference_token(sid(2), 5)));
    harness.complete(&step, &outcomes);
    assert_eq!(harness.lp.committed_kv_tokens(), 14);
    assert_eq!(harness.lp.stream_len(sid(1)), Some(0));
    assert_eq!(harness.traces[&sid(1)].len(), emitted_by_a);

    // The freed slot admits the waiting session; the cancelled one is never planned again.
    let next = harness.tick(None).expect("work remains");
    assert!(!next.decode.contains(&sid(1)));
    assert!(next.prefill.iter().all(|c| c.session != sid(1)));
    // A single-chunk prompt completes its prefill in this step and starts decoding.
    assert_eq!(harness.lp.phase(sid(3)), Some(SessionPhase::Decode));
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 10)));
    assert_eq!(harness.traces[&sid(3)], expected_trace(request(3, 4, 10)));
}

#[test]
fn step_failure_is_isolated_to_the_failing_session() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 6));
    harness.submit(request(2, 4, 6));
    harness.tick(None);
    harness.tick(Some(sid(1)));

    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Failed {
            reason: "executor error".into()
        })
    );
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 6)));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
}

#[test]
fn expired_deadline_cancels_only_that_session() {
    let mut harness = Harness::new(policy());
    let mut timed = request(1, 4, 50);
    timed.deadline_step = Some(3);
    harness.submit(timed);
    harness.submit(request(2, 4, 8));
    harness.run_to_idle();

    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::DeadlineExpired
        })
    );
    // Tokens only up to the deadline tick: prefill token at tick 1, one per tick after.
    assert_eq!(harness.traces[&sid(1)].len(), 3);
    assert_eq!(harness.lp.metrics(sid(1)).unwrap().finished_at, Some(4));
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 8)));
}

#[test]
fn slow_consumer_is_backpressured_then_cancelled_within_budget() {
    let mut slow = policy();
    slow.stream_capacity = 2;
    slow.stall_budget_steps = 1;
    let mut harness = Harness::new(slow);
    harness.submit(request(1, 4, 10));
    harness.submit(request(2, 4, 10));
    harness.undrained.insert(sid(1));

    for _ in 0..20 {
        if !harness.lp.has_unfinished_sessions() {
            break;
        }
        harness.tick(None);
    }
    // The queue filled to capacity (two tokens), then the stall budget ran out.
    assert_eq!(harness.lp.stream_len(sid(1)), Some(2));
    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::StreamBudgetExhausted
        })
    );
    assert_eq!(harness.lp.metrics(sid(1)).unwrap().tokens, 2);
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 10)));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
}

#[test]
fn drained_consumer_resumes_decoding_after_backpressure() {
    let mut slow = policy();
    slow.stream_capacity = 2;
    slow.stall_budget_steps = 5;
    let mut harness = Harness::new(slow);
    harness.submit(request(1, 4, 6));
    harness.undrained.insert(sid(1));

    harness.tick(None); // prefill token
    harness.tick(None); // decode token: queue is now full
    assert_eq!(harness.lp.stream_len(sid(1)), Some(2));

    // Backpressured: no decode is planned while the queue is full.
    assert!(harness.tick(None).is_none());
    assert_eq!(harness.lp.phase(sid(1)), Some(SessionPhase::Decode));

    // Draining the queue lets decoding resume.
    harness.undrained.remove(&sid(1));
    harness.drain_all();
    let step = harness.tick(None).expect("resumes after drain");
    assert_eq!(step.decode, vec![sid(1)]);
    // The harness drains after each step; the resumed step produced exactly one more token.
    assert_eq!(harness.traces[&sid(1)].len(), 3);
}

#[test]
fn aging_bounds_wait_of_a_low_priority_session_under_high_priority_arrivals() {
    fn low_priority_admission_tick(aging: u64) -> Option<u64> {
        let mut p = policy();
        p.max_active_sessions = 1;
        p.aging_steps_per_level = aging;
        let mut harness = Harness::new(p);
        harness.submit(request(1, 4, 1)); // priority 0
        for tick in 1..=50u64 {
            let mut high = request(100 + tick, 4, 1);
            high.priority = 5;
            harness.submit(high);
            harness.tick(None);
            if let Some(admitted) = harness.lp.metrics(sid(1)).and_then(|m| m.admitted_at) {
                return Some(admitted);
            }
        }
        None
    }

    // Without effective aging the low-priority session is starved for the whole run.
    assert_eq!(low_priority_admission_tick(1_000_000), None);
    // With one level of aging per step it overtakes the priority-5 arrivals within a few ticks.
    let admitted = low_priority_admission_tick(1).expect("admitted");
    assert!(admitted <= 6, "admitted at tick {admitted}");
}

#[test]
fn concurrency_levels_complete_with_bounded_tail_and_no_admission_wait() {
    for concurrency in [1usize, 4, 16, 32] {
        let mut p = policy();
        p.max_active_sessions = concurrency;
        p.kv_capacity_tokens = concurrency * 12;
        let mut harness = Harness::new(p);
        let sessions: Vec<ServingRequest> = (0..concurrency as u64)
            .map(|id| request(id + 1, 8, 4))
            .collect();
        for session in &sessions {
            harness.submit(*session);
        }
        harness.run_to_idle();

        let mut ttfts = Vec::new();
        for session in &sessions {
            assert_eq!(harness.traces[&session.id], expected_trace(*session));
            let metrics = harness.lp.metrics(session.id).unwrap();
            // Every session fits at once, so none waits for admission.
            assert_eq!(metrics.admitted_at, Some(1));
            ttfts.push(metrics.first_token_at.unwrap() - metrics.submitted_at);
        }
        ttfts.sort_unstable();
        let p99 = ttfts[(ttfts.len() * 99).div_ceil(100) - 1];
        // Each step guarantees the head prefill at least one chunk of progress, so all
        // prompt work (concurrency * 8 tokens) finishes within ceil(work / chunk) steps.
        let bound = (concurrency * 8).div_ceil(p.max_prefill_chunk_tokens) as u64 + 2;
        assert!(
            p99 <= bound,
            "concurrency {concurrency}: p99 {p99} > {bound}"
        );
    }
}

#[test]
fn step_protocol_errors_leave_the_in_flight_step_intact() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 2));
    harness.submit(request(2, 4, 2));
    let step = harness.lp.plan_step().unwrap().expect("step");

    assert_eq!(
        harness.lp.plan_step(),
        Err(ServingError::StepInFlight { step: step.id })
    );
    assert_eq!(
        harness.lp.complete_step(step.id + 1, &BTreeMap::new()),
        Err(ServingError::StepMismatch {
            expected: step.id,
            actual: step.id + 1,
        })
    );

    // Session 1 completes its prefill here, so it owes a token; omitting it must not mutate state.
    let mut partial = BTreeMap::new();
    partial.insert(sid(2), StepOutcome::Token(7));
    assert_eq!(
        harness.lp.complete_step(step.id, &partial),
        Err(ServingError::MissingStepOutcome(sid(1)))
    );
    assert!(harness.lp.in_flight().is_some());
    assert_eq!(harness.lp.stream_len(sid(2)), Some(0));

    let mut stray = BTreeMap::new();
    stray.insert(sid(9), StepOutcome::Token(1));
    assert_eq!(
        harness.lp.complete_step(step.id, &stray),
        Err(ServingError::UnexpectedStepOutcome(sid(9)))
    );

    let outcomes = harness.executor_outcomes(&step);
    harness.complete(&step, &outcomes);
    assert!(harness.lp.in_flight().is_none());
    assert_eq!(
        harness.lp.complete_step(step.id, &outcomes),
        Err(ServingError::NoStepInFlight)
    );
}

#[test]
fn cancellation_at_higher_concurrency_frees_only_the_cancelled_commitment() {
    for concurrency in [1usize, 4, 16, 32] {
        let mut p = policy();
        p.max_active_sessions = concurrency;
        p.kv_capacity_tokens = concurrency * 12;
        let mut harness = Harness::new(p);
        for id in 0..concurrency as u64 {
            harness.submit(request(id + 1, 8, 4));
        }
        harness.tick(None);
        harness.lp.cancel(sid(1)).unwrap();
        harness.drain_all();
        assert_eq!(harness.lp.committed_kv_tokens(), (concurrency - 1) * 12);
        harness.run_to_idle();
        for id in 2..=concurrency as u64 {
            assert_eq!(
                harness.traces[&sid(id)],
                expected_trace(request(id, 8, 4)),
                "concurrency {concurrency}, session {id}"
            );
        }
    }
}

fn time_policy(budget: Option<u64>) -> ServingPolicy {
    ServingPolicy {
        prefill_time_budget_micros: budget,
        prefill_token_cost_micros: 1000,
        ..policy()
    }
}

#[test]
fn prefill_time_budget_must_cover_one_estimated_token() {
    assert!(matches!(
        ContinuousServingLoop::new(time_policy(Some(500))),
        Err(ServingError::InvalidPolicy { .. })
    ));
    let without_cost = ServingPolicy {
        prefill_time_budget_micros: Some(2000),
        prefill_token_cost_micros: 0,
        ..policy()
    };
    assert!(matches!(
        ContinuousServingLoop::new(without_cost),
        Err(ServingError::InvalidPolicy { .. })
    ));
    assert!(ContinuousServingLoop::new(time_policy(None)).is_ok());
}

#[test]
fn prefill_time_budget_caps_each_step_and_still_completes() {
    // 2000 us budget at 1000 us per token: at most two prefill tokens per step.
    let mut serving = ContinuousServingLoop::new(time_policy(Some(2000))).unwrap();
    serving.submit(request(1, 8, 2)).unwrap();
    let mut executor = PrecomputedTokenExecutor::new([(sid(1), vec![11, 12])]);
    let mut largest_chunk = 0;
    let mut tokens = Vec::new();
    while serving.has_unfinished_sessions() {
        let step = serving.plan_step().unwrap().expect("progress");
        for chunk in &step.prefill {
            largest_chunk = largest_chunk.max(chunk.len);
        }
        let outcomes = executor.execute(&step);
        serving.complete_step(step.id, &outcomes).unwrap();
        tokens.extend(
            serving
                .drain_stream(sid(1), usize::MAX)
                .unwrap()
                .into_iter()
                .map(|token| token.value),
        );
    }
    assert!(
        largest_chunk <= 2,
        "chunk of {largest_chunk} exceeds the time cap"
    );
    assert_eq!(tokens, vec![11, 12]);
}

#[test]
fn serving_entry_delivers_precomputed_tokens_unchanged_with_and_without_loop() {
    let sessions = vec![
        (request(1, 3, 4), vec![5, 6, 7, 8]),
        (request(2, 9, 2), vec![40, 41]),
    ];
    let direct = serve_precomputed(ServingEntry::Direct, &sessions).unwrap();
    assert_eq!(direct[&sid(1)], vec![5, 6, 7, 8]);
    assert_eq!(direct[&sid(2)], vec![40, 41]);
    let looped = serve_precomputed(ServingEntry::ContinuousLoop(policy()), &sessions).unwrap();
    assert_eq!(looped, direct);
    let timed = serve_precomputed(
        ServingEntry::ContinuousLoop(time_policy(Some(2000))),
        &sessions,
    )
    .unwrap();
    assert_eq!(timed, direct);
}

#[test]
fn serving_loop_completes_when_the_last_session_expires_during_planning() {
    let mut timed = request(1, 3, 4);
    timed.deadline_step = Some(0);
    let sessions = vec![(timed, vec![5, 6, 7, 8])];
    let served = serve_precomputed(ServingEntry::ContinuousLoop(policy()), &sessions)
        .expect("expiry during planning is normal termination");
    assert_eq!(served[&sid(1)], Vec::<u32>::new());
}

#[test]
fn serving_entry_rejects_length_mismatch() {
    let sessions = vec![(request(1, 3, 4), vec![5, 6])];
    assert!(matches!(
        serve_precomputed(ServingEntry::Direct, &sessions),
        Err(ServingError::InvalidRequest { .. })
    ));
}

#[test]
fn serving_loop_on_reference_cpu_generation_is_token_identical() {
    let generation =
        crate::first_native_runtime::run_first_native_fixture_generation("hi").unwrap();
    let tokens = generation.result.output.generated_token_ids.clone();
    assert!(
        !tokens.is_empty(),
        "reference generation produced no tokens"
    );
    let prompt_tokens = generation.result.output.usage.prompt_tokens.max(1);
    let id = sid(7);
    let sessions = vec![(
        ServingRequest {
            id,
            prompt_tokens,
            max_new_tokens: tokens.len(),
            priority: 0,
            deadline_step: None,
            supports_chunked_prefill: true,
        },
        tokens.clone(),
    )];
    let direct = serve_precomputed(ServingEntry::Direct, &sessions).unwrap();
    let looped = serve_precomputed(ServingEntry::ContinuousLoop(policy()), &sessions).unwrap();
    let timed = serve_precomputed(
        ServingEntry::ContinuousLoop(time_policy(Some(2000))),
        &sessions,
    )
    .unwrap();
    assert_eq!(direct[&id], tokens);
    assert_eq!(looped, direct);
    assert_eq!(timed, direct);
}

/// Admission defers what does not fit and never publishes partial KV. A session
/// whose commitment would exceed the KV budget waits with nothing committed,
/// and a prompt that cannot be segmented runs whole in one chunk or not at all.
#[test]
fn admission_defers_without_partial_kv_for_memory_and_unsegmentable_prompts() {
    let mut tight = policy();
    tight.kv_capacity_tokens = 12;
    let mut harness = Harness::new(tight);
    let first = request(1, 4, 4); // commits 8 of 12
    let second = request(2, 4, 4); // would commit 16 in total: must wait
    harness.submit(first);
    harness.submit(second);

    let step = harness.tick(None).expect("first session runs");
    assert!(
        step.prefill.iter().all(|chunk| chunk.session != sid(2)),
        "a session over the KV budget is never planned"
    );
    assert_eq!(harness.lp.phase(sid(2)), Some(SessionPhase::Waiting));
    assert_eq!(harness.lp.committed_kv_tokens(), 8);
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(1)], expected_trace(first));
    assert_eq!(harness.traces[&sid(2)], expected_trace(second));
    assert_eq!(harness.lp.outcome(sid(2)), Some(&SessionOutcome::Completed));
    harness.check_invariants();

    // An unsegmentable 8-token prompt (the whole step budget) beside a decoder:
    // every chunk it is planned with covers its whole prompt, never a part.
    let mut harness = Harness::new(policy());
    let decoder = request(1, 2, 12);
    let mut unsegmentable = request(3, 8, 2);
    unsegmentable.supports_chunked_prefill = false;
    harness.submit(decoder);
    harness.submit(unsegmentable);
    while harness.lp.has_unfinished_sessions() {
        let Some(step) = harness.tick(None) else {
            break;
        };
        for chunk in step.prefill.iter().filter(|c| c.session == sid(3)) {
            assert_eq!(
                (chunk.start_position, chunk.len, chunk.completes_prefill),
                (0, 8, true),
                "an unsegmentable prompt is never prefilled in part"
            );
        }
    }
    assert_eq!(harness.traces[&sid(1)], expected_trace(decoder));
    assert_eq!(harness.traces[&sid(3)], expected_trace(unsegmentable));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
}

// Pipeline depth (E03 contract). Depth one is the default and is covered by
// every test above; the tests below exercise depth two.

fn outcome_map(entries: &[(u64, StepOutcome)]) -> BTreeMap<ServingSessionId, StepOutcome> {
    entries
        .iter()
        .map(|(id, outcome)| (sid(*id), outcome.clone()))
        .collect()
}

#[test]
fn pipeline_depth_defaults_to_one_and_rejects_zero() {
    assert_eq!(
        ContinuousServingLoop::new(policy())
            .unwrap()
            .pipeline_depth(),
        1
    );
    assert_eq!(
        ContinuousServingLoop::with_pipeline_depth(policy(), 2)
            .unwrap()
            .pipeline_depth(),
        2
    );
    assert!(matches!(
        ContinuousServingLoop::with_pipeline_depth(policy(), 0),
        Err(ServingError::InvalidPolicy { .. })
    ));
}

#[test]
fn depth_one_refuses_a_second_step_while_one_is_in_flight() {
    let mut lp = ContinuousServingLoop::new(policy()).unwrap();
    lp.submit(request(1, 2, 2)).unwrap();
    let first = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 2)).unwrap();
    assert_eq!(
        lp.plan_step(),
        Err(ServingError::StepInFlight { step: first.id })
    );
    assert!(first.depends_on().is_empty());
}

#[test]
fn depth_two_plans_a_disjoint_successor_while_the_first_step_is_in_flight() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    lp.submit(request(1, 2, 3)).unwrap();
    let s1 = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 3)).unwrap();
    let s2 = lp.plan_step().unwrap().expect("step 2");

    assert_eq!(s2.depends_on(), &[s1.id]);
    assert_eq!(s2.prefill.len(), 1);
    assert_eq!(s2.prefill[0].session, sid(2));
    // The window is full: a third plan names the oldest step.
    assert_eq!(
        lp.plan_step(),
        Err(ServingError::StepInFlight { step: s1.id })
    );
    // Nothing of step 1 is applied before its completion barrier.
    assert_eq!(lp.stream_len(sid(1)), Some(0));
    assert_eq!(lp.phase(sid(1)), Some(SessionPhase::Prefill));
}

#[test]
fn depth_two_never_replans_a_session_for_its_next_token_while_it_is_in_flight() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    lp.submit(request(1, 2, 3)).unwrap();
    let s1 = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 3)).unwrap();
    let s2 = lp.plan_step().unwrap().expect("step 2");
    lp.complete_step(s1.id, &outcome_map(&[(1, StepOutcome::Token(7))]))
        .unwrap();

    // Session 1 has its token now. Session 2 is still in step 2 and must not
    // be replanned for its next token before step 2 completes.
    let s3 = lp.plan_step().unwrap().expect("step 3");
    assert_eq!(s3.decode, vec![sid(1)]);
    assert_eq!(s3.depends_on(), &[s2.id]);
    assert!(!s3.contains(&sid(2)));
    lp.complete_step(s2.id, &outcome_map(&[(2, StepOutcome::Token(8))]))
        .unwrap();
    let s4 = lp.plan_step().unwrap().expect("step 4");
    assert_eq!(s4.decode, vec![sid(2)]);
}

#[test]
fn planned_step_generations_are_immutable_while_later_steps_are_planned() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    lp.submit(request(1, 2, 3)).unwrap();
    let _s1 = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 3)).unwrap();
    let _s2 = lp.plan_step().unwrap().expect("step 2");
    let snapshot: Vec<ServingStep> = lp.in_flight_steps().cloned().collect();

    lp.complete_step(snapshot[0].id, &outcome_map(&[(1, StepOutcome::Token(7))]))
        .unwrap();
    lp.submit(request(3, 2, 3)).unwrap();
    let _s3 = lp.plan_step().unwrap().expect("step 3");

    let still_in_flight: Vec<ServingStep> = lp.in_flight_steps().cloned().collect();
    assert_eq!(still_in_flight[0], snapshot[1]);
}

#[test]
fn cancel_of_an_in_flight_session_keeps_its_commitment_until_its_step_completes() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    lp.submit(request(1, 2, 3)).unwrap();
    let s1 = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 3)).unwrap();
    let _s2 = lp.plan_step().unwrap().expect("step 2");
    assert_eq!(lp.committed_kv_tokens(), 10);

    lp.cancel(sid(1)).unwrap();
    assert_eq!(
        lp.committed_kv_tokens(),
        10,
        "slot held while step 1 is in flight"
    );
    lp.complete_step(s1.id, &BTreeMap::new()).unwrap();
    assert_eq!(
        lp.committed_kv_tokens(),
        5,
        "only session 2 remains committed"
    );
    assert_eq!(
        lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::Requested
        })
    );
}

#[test]
fn failed_step_fails_only_its_own_sessions_and_later_steps_continue() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    lp.submit(request(1, 2, 3)).unwrap();
    let s1 = lp.plan_step().unwrap().expect("step 1");
    lp.submit(request(2, 2, 3)).unwrap();
    let s2 = lp.plan_step().unwrap().expect("step 2");

    lp.fail_step(s1.id, "device lost").unwrap();
    assert_eq!(
        lp.outcome(sid(1)),
        Some(&SessionOutcome::Failed {
            reason: "device lost".to_owned()
        })
    );
    assert_eq!(lp.outcome(sid(2)), None);
    assert_eq!(
        lp.committed_kv_tokens(),
        5,
        "failed session retired, session 2 kept"
    );
    assert_eq!(lp.in_flight().map(|step| step.id), Some(s2.id));

    // Steps still complete in order: failing or completing out of order is refused
    // and leaves the window unchanged.
    assert_eq!(
        lp.fail_step(s1.id, "again"),
        Err(ServingError::StepMismatch {
            expected: s2.id,
            actual: s1.id,
        })
    );
    assert_eq!(lp.in_flight().map(|step| step.id), Some(s2.id));

    lp.complete_step(s2.id, &outcome_map(&[(2, StepOutcome::Token(9))]))
        .unwrap();
    assert_eq!(lp.phase(sid(2)), Some(SessionPhase::Decode));
    assert_eq!(lp.stream_len(sid(2)), Some(1));
}

#[test]
fn failing_with_no_step_in_flight_is_an_explicit_error() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    assert_eq!(lp.fail_step(1, "none"), Err(ServingError::NoStepInFlight));
}

#[test]
fn executor_cancel_records_its_reason_and_releases_the_slot() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 10));
    harness.submit(request(2, 4, 10));
    harness.tick(None); // both finish prefill and emit their first token
    let step = harness.lp.plan_step().unwrap().expect("decode step");
    assert_eq!(step.decode, vec![sid(1), sid(2)]);
    assert_eq!(harness.lp.committed_kv_tokens(), 28);

    let mut outcomes = BTreeMap::new();
    outcomes.insert(sid(1), StepOutcome::Cancel(CancelReason::DeadlineExpired));
    outcomes.insert(sid(2), StepOutcome::Token(reference_token(sid(2), 5)));
    harness.complete(&step, &outcomes);

    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::DeadlineExpired
        })
    );
    // The cancelled session's slot is released with the step that reported it.
    assert_eq!(harness.lp.committed_kv_tokens(), 14);
    assert_eq!(harness.traces[&sid(1)].len(), 1);
    harness.run_to_idle();
    assert_eq!(
        harness.traces[&sid(1)].len(),
        1,
        "no token after the cancel"
    );
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 10)));
}

#[test]
fn executor_cancel_on_a_partial_prefill_chunk_is_accepted_and_releases_the_slot() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 8, 4)); // two chunks of four: the first is not the last
    let step = harness.lp.plan_step().unwrap().expect("prefill step");
    assert_eq!(step.prefill.len(), 1);
    assert!(!step.prefill[0].completes_prefill);
    assert_eq!(harness.lp.committed_kv_tokens(), 12);

    let mut outcomes = BTreeMap::new();
    outcomes.insert(
        sid(1),
        StepOutcome::Cancel(CancelReason::StreamBudgetExhausted),
    );
    harness.complete(&step, &outcomes);

    assert_eq!(
        harness.lp.outcome(sid(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::StreamBudgetExhausted
        })
    );
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
    assert_eq!(harness.lp.plan_step().unwrap(), None);
}

#[test]
fn executor_cancel_keeps_a_later_in_flight_step_and_retires_only_its_own_slot() {
    let mut harness = Harness::new(policy());
    harness.lp = ContinuousServingLoop::with_pipeline_depth(policy(), 2).unwrap();
    harness.submit(request(1, 4, 10));
    harness.submit(request(2, 4, 10));
    harness.tick(None); // 1 and 2 finish prefill and emit their first tokens

    let step_a = harness.lp.plan_step().unwrap().expect("decode step");
    assert_eq!(step_a.decode, vec![sid(1), sid(2)]);
    // Submitted after step A is planned, so its first chunk goes into step B.
    harness.submit(request(3, 8, 4));
    let step_b = harness.lp.plan_step().unwrap().expect("prefill step");
    assert!(step_b.decode.is_empty());
    assert_eq!(step_b.prefill.len(), 1);
    assert_eq!(step_b.prefill[0].session, sid(3));
    assert_eq!(harness.lp.committed_kv_tokens(), 28 + 12);

    // Session 1 is only in step A, so its slot goes when step A completes;
    // step B is still in flight and its session is untouched.
    let mut outcomes = BTreeMap::new();
    outcomes.insert(sid(1), StepOutcome::Cancel(CancelReason::DeadlineExpired));
    outcomes.insert(sid(2), StepOutcome::Token(reference_token(sid(2), 5)));
    harness.complete(&step_a, &outcomes);
    assert_eq!(harness.lp.committed_kv_tokens(), 26);
    assert_eq!(harness.lp.in_flight().map(|step| step.id), Some(step_b.id));
    assert_eq!(harness.lp.phase(sid(3)), Some(SessionPhase::Prefill));

    harness.complete(&step_b, &BTreeMap::new());
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 10)));
    assert_eq!(harness.traces[&sid(3)], expected_trace(request(3, 8, 4)));
    assert_eq!(harness.lp.committed_kv_tokens(), 0);
}

#[test]
fn qos_profile_defaults_and_numbers_are_as_declared() {
    assert_eq!(QosProfile::default(), QosProfile::Interactive);
    assert_eq!(QosProfile::Interactive.priority(), 1);
    assert_eq!(QosProfile::Batch.priority(), 0);
    assert_eq!(QosProfile::Interactive.max_prefill_chunk_tokens(), 256);
    assert_eq!(QosProfile::Batch.max_prefill_chunk_tokens(), 1024);
    assert_eq!(
        QosProfile::Batch.request(sid(7), 10, 5, Some(9), true),
        ServingRequest {
            id: sid(7),
            prompt_tokens: 10,
            max_new_tokens: 5,
            priority: 0,
            deadline_step: Some(9),
            supports_chunked_prefill: true,
        }
    );
}

/// A policy large enough for both profiles: a step holds two 1024-token chunks.
fn roomy_policy() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 4096,
        max_prefill_chunk_tokens: 4,
        max_active_sessions: 4,
        kv_capacity_tokens: 1 << 20,
        stream_capacity: 4,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    }
}

#[test]
fn batch_profile_policy_takes_1024_token_chunks_and_ages_every_32_steps() {
    let batch = QosProfile::Batch.policy(roomy_policy());
    assert_eq!(batch.max_prefill_chunk_tokens, 1024);
    assert_eq!(batch.aging_steps_per_level, 32);
    assert_eq!(batch.max_step_tokens, 4096, "other budgets are kept");

    let mut lp = ContinuousServingLoop::new(batch).unwrap();
    lp.submit(QosProfile::Batch.request(sid(1), 3000, 4, None, true))
        .unwrap();
    let step = lp.plan_step().unwrap().expect("prefill step");
    assert_eq!(step.prefill.len(), 1);
    assert_eq!(step.prefill[0].len, 1024);
    assert!(!step.prefill[0].completes_prefill);
}

#[test]
fn interactive_profile_policy_takes_256_token_chunks_and_keeps_the_base_aging() {
    let interactive = QosProfile::Interactive.policy(roomy_policy());
    assert_eq!(interactive.max_prefill_chunk_tokens, 256);
    assert_eq!(interactive.aging_steps_per_level, 4, "base aging is kept");

    let mut lp = ContinuousServingLoop::new(interactive).unwrap();
    lp.submit(QosProfile::Interactive.request(sid(1), 1000, 4, None, true))
        .unwrap();
    let step = lp.plan_step().unwrap().expect("prefill step");
    assert_eq!(step.prefill[0].len, 256);
}

#[test]
fn a_profile_policy_is_refused_when_the_step_budget_cannot_hold_two_chunks() {
    // The test policy's step budget (8) holds neither profile's chunks.
    for profile in [QosProfile::Interactive, QosProfile::Batch] {
        assert!(
            matches!(
                ContinuousServingLoop::new(profile.policy(policy())),
                Err(ServingError::InvalidPolicy { .. })
            ),
            "{profile:?} must not be applied to a step budget of 8"
        );
    }
}

#[test]
fn interactive_sessions_are_planned_before_batch_sessions_under_one_slot() {
    // I4 makes `interactive` the highest class: with a single free slot the
    // interactive session is admitted first, whatever the submission order.
    let mut policy = roomy_policy();
    policy.max_active_sessions = 1;
    let mut lp = ContinuousServingLoop::new(policy).unwrap();
    lp.submit(QosProfile::Batch.request(sid(1), 4, 2, None, true))
        .unwrap();
    lp.submit(QosProfile::Interactive.request(sid(2), 4, 2, None, true))
        .unwrap();
    let step = lp.plan_step().unwrap().expect("first step");
    let planned: Vec<ServingSessionId> = step.prefill.iter().map(|chunk| chunk.session).collect();
    assert_eq!(planned, vec![sid(2)], "the interactive session is admitted");
}

#[test]
fn a_session_is_forgotten_only_once_it_is_over() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 2));
    harness.submit(request(2, 4, 3));
    assert!(!harness.lp.forget(sid(1)), "it waits");
    assert!(!harness.lp.forget(sid(9)), "it is unknown");
    harness.tick(None);
    let step = harness.lp.plan_step().unwrap().expect("a decode step");
    harness.lp.cancel(sid(2)).expect("cancelled");
    assert!(!harness.lp.forget(sid(2)), "its step is in flight");
    harness.complete(&step, &harness.executor_outcomes(&step));
    for id in [sid(1), sid(2)] {
        assert!(harness.lp.forget(id));
        assert_eq!(harness.lp.phase(id), None);
        assert!(!harness.lp.forget(id));
    }
    assert_eq!(harness.lp.session_count(), 0);
    harness
        .lp
        .submit(request(1, 4, 2))
        .expect("the name is free again");
}

/// The sessions of the prefill chunks of the next step, which is completed
/// with `outcomes` over the simulated executor's own.
fn prefill_step(harness: &mut Harness, outcomes: &[(u64, StepOutcome)]) -> Vec<PrefillChunk> {
    let step = harness.lp.plan_step().unwrap().expect("a step");
    let mut all = harness.executor_outcomes(&step);
    all.extend(outcome_map(outcomes));
    harness.lp.complete_step(step.id, &all).expect("completed");
    harness.drain_all();
    for id in &step.decode {
        *harness.emitted.get_mut(id).unwrap() += 1;
    }
    for chunk in &step.prefill {
        let deferred = all.get(&chunk.session) == Some(&StepOutcome::Defer);
        let processed = harness.processed.get_mut(&chunk.session).unwrap();
        *processed = if deferred { 0 } else { *processed + chunk.len };
        *harness.emitted.get_mut(&chunk.session).unwrap() +=
            usize::from(chunk.completes_prefill && !deferred);
    }
    step.prefill
}

/// A deferred session gives up its commitment and its progress, keeps its place
/// before those that came after it, and begins again once another has ended.
#[test]
fn a_deferred_session_waits_for_another_to_end_and_keeps_its_place() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 4));
    prefill_step(&mut harness, &[]);
    harness.submit(request(2, 8, 2));
    harness.submit(request(3, 4, 2));
    // Its first chunk ran, its second did not.
    let first = prefill_step(&mut harness, &[]);
    assert_eq!(first[0].session, sid(2));
    prefill_step(
        &mut harness,
        &[(2, StepOutcome::Defer), (3, StepOutcome::Defer)],
    );
    assert_eq!(harness.lp.phase(sid(2)), Some(SessionPhase::Waiting));
    assert_eq!(harness.lp.committed_kv_tokens(), 8, "session 1 alone");

    // Session 1 gives its last token in the next step, which defers nobody.
    let step = harness.lp.plan_step().unwrap().expect("a decode step");
    assert_eq!(
        (step.decode.as_slice(), step.prefill.len()),
        (&[sid(1)][..], 0)
    );
    harness
        .lp
        .complete_step(step.id, &harness.executor_outcomes(&step))
        .expect("completed");
    *harness.emitted.get_mut(&sid(1)).unwrap() += 1;
    harness.drain_all();
    assert_eq!(harness.lp.phase(sid(1)), Some(SessionPhase::Finished));

    let again = prefill_step(&mut harness, &[]);
    assert_eq!((again[0].session, again[0].start_position), (sid(2), 0));
    harness.run_to_idle();
    for id in [1, 2, 3] {
        let request = harness.requests[&sid(id)];
        assert_eq!(harness.traces[&sid(id)], expected_trace(request));
    }
}

/// With nobody to wait for, a deferred session is planned again at once: also
/// when the last one ends in the very step that defers it.
#[test]
fn a_deferred_session_does_not_wait_for_nobody() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 1));
    harness.submit(request(2, 4, 2));
    let planned = prefill_step(&mut harness, &[(2, StepOutcome::Defer)]);
    assert_eq!(planned.len(), 2);
    assert_eq!(harness.lp.phase(sid(1)), Some(SessionPhase::Finished));
    let planned = prefill_step(&mut harness, &[(2, StepOutcome::Defer)]);
    assert_eq!(planned[0].session, sid(2));
    let planned = prefill_step(&mut harness, &[]);
    assert_eq!(planned[0].session, sid(2));
    harness.run_to_idle();
    assert_eq!(harness.traces[&sid(2)], expected_trace(request(2, 4, 2)));
}

/// It takes one session ending, not all of them.
#[test]
fn a_deferred_session_is_tried_again_while_others_still_run() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 3));
    harness.submit(request(2, 4, 20));
    prefill_step(&mut harness, &[]);
    harness.submit(request(3, 4, 2));
    prefill_step(&mut harness, &[(3, StepOutcome::Defer)]);
    let planned = prefill_step(&mut harness, &[]);
    assert_eq!(planned, [], "nobody has ended");
    assert_eq!(harness.lp.phase(sid(1)), Some(SessionPhase::Finished));
    let planned = prefill_step(&mut harness, &[]);
    assert_eq!(planned[0].session, sid(3));
    assert_eq!(harness.lp.phase(sid(2)), Some(SessionPhase::Decode));
}

/// The rows of a shared prefix stay credited: they are bound again.
#[test]
fn a_deferred_session_keeps_its_prefix() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 8));
    prefill_step(&mut harness, &[]);
    let with_prefix = request(2, 8, 2);
    harness
        .lp
        .submit_with_prefilled_prefix(with_prefix, 4)
        .expect("submitted");
    let step = harness.lp.plan_step().unwrap().expect("a step");
    assert_eq!(step.prefill[0].start_position, 4);
    let outcomes = outcome_map(&[(1, StepOutcome::Token(0)), (2, StepOutcome::Defer)]);
    harness
        .lp
        .complete_step(step.id, &outcomes)
        .expect("completed");
    harness.lp.cancel(sid(1)).expect("cancelled");
    let step = harness.lp.plan_step().unwrap().expect("a step");
    assert_eq!(step.prefill[0].start_position, 4);
}

#[test]
fn only_a_prefill_is_deferred() {
    let mut harness = Harness::new(policy());
    harness.submit(request(1, 4, 4));
    harness.tick(None);
    let step = harness.lp.plan_step().unwrap().expect("a decode step");
    assert_eq!(
        harness
            .lp
            .complete_step(step.id, &outcome_map(&[(1, StepOutcome::Defer)])),
        Err(ServingError::UnexpectedStepOutcome(sid(1)))
    );
}
