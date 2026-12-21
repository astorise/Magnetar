//! Unit and contract tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use super::*;

fn completed_prepare(
    pipeline: &mut OverlapPipeline<&'static str>,
    metadata: &'static str,
) -> StepId {
    let step = pipeline.begin_prepare().expect("reserve");
    pipeline.complete_prepare(step, metadata).expect("prepare");
    step
}

#[test]
fn step_n_plus_one_prepares_while_step_n_is_in_flight() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    let submission = pipeline.submit().expect("submit N");
    assert_eq!(submission.step(), n);
    assert_eq!(submission.metadata(), &"meta-0");

    // N is in flight; N+1 is prepared on the CPU in the meantime.
    let n_plus_one = completed_prepare(&mut pipeline, "meta-1");
    assert_eq!(pipeline.in_flight(), Some(n));
    assert_eq!(pipeline.prepared_step(), Some(n_plus_one));
    // Overlap is evidenced only once N reaches its completion barrier.
    assert!(!pipeline.overlap_observed());
    pipeline.complete(n).expect("complete N");
    assert!(pipeline.overlap_observed());
}

#[test]
fn successor_submission_waits_for_completion_barrier() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    let n_plus_one = completed_prepare(&mut pipeline, "meta-1");

    assert_eq!(
        pipeline.submit().map(|_| ()),
        Err(OverlapError::InFlight { step: n })
    );
    pipeline.complete(n).expect("complete N");
    let submission = pipeline.submit().expect("submit N+1 after barrier");
    assert_eq!(submission.step(), n_plus_one);
    assert_eq!(submission.metadata(), &"meta-1");
}

#[test]
fn trace_orders_overlap_between_submit_and_complete() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    completed_prepare(&mut pipeline, "meta-1");
    pipeline.complete(n).expect("complete N");

    let kinds: Vec<_> = pipeline.events().iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            OverlapEventKind::PrepareStarted,
            OverlapEventKind::PrepareCompleted,
            OverlapEventKind::Submitted,
            OverlapEventKind::PrepareStarted,
            OverlapEventKind::PrepareCompleted,
            OverlapEventKind::Completed,
        ]
    );
    assert!(pipeline.overlap_observed());
}

#[test]
fn serial_execution_is_not_reported_as_overlap() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    pipeline.complete(n).expect("complete N");
    completed_prepare(&mut pipeline, "meta-1");
    assert!(!pipeline.overlap_observed());
}

#[test]
fn buffers_are_bounded_to_one_prepared_successor() {
    let mut pipeline = OverlapPipeline::new();
    completed_prepare(&mut pipeline, "meta-0");
    assert_eq!(pipeline.begin_prepare(), Err(OverlapError::BufferFull));
    pipeline.submit().expect("submit N");
    completed_prepare(&mut pipeline, "meta-1");
    assert_eq!(pipeline.begin_prepare(), Err(OverlapError::BufferFull));
}

#[test]
fn submit_without_prepared_metadata_is_rejected() {
    let mut pipeline: OverlapPipeline<&'static str> = OverlapPipeline::new();
    assert_eq!(
        pipeline.submit().map(|_| ()),
        Err(OverlapError::NotPrepared)
    );
    let step = pipeline.begin_prepare().expect("reserve");
    assert_eq!(
        pipeline.submit().map(|_| ()),
        Err(OverlapError::NotPrepared)
    );
    pipeline.complete_prepare(step, "meta").expect("prepare");
}

#[test]
fn prepare_must_be_reserved_before_install() {
    let mut pipeline = OverlapPipeline::new();
    let bogus = StepId(7);
    assert_eq!(
        pipeline.complete_prepare(bogus, "meta"),
        Err(OverlapError::PrepareNotReserved { step: bogus })
    );
}

#[test]
fn completion_and_failure_require_the_in_flight_step() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    let other = StepId(99);
    assert_eq!(
        pipeline.complete(other),
        Err(OverlapError::NotInFlight { step: other })
    );
    assert_eq!(
        pipeline.fail(other),
        Err(OverlapError::NotInFlight { step: other })
    );
    pipeline.submit().expect("submit N");
    assert_eq!(
        pipeline.complete(other),
        Err(OverlapError::NotInFlight { step: other })
    );
    pipeline.complete(n).expect("complete N");
}

#[test]
fn cancellation_withholds_prepared_successor_and_keeps_in_flight_lease() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    completed_prepare(&mut pipeline, "meta-1");

    pipeline.cancel();
    assert!(pipeline.is_cancelled());
    assert_eq!(pipeline.prepared_step(), None);
    assert!(pipeline.events().iter().any(|event| {
        event.kind == OverlapEventKind::Withheld && event.step == Some(StepId(1))
    }));
    assert_eq!(pipeline.submit().map(|_| ()), Err(OverlapError::Cancelled));
    assert_eq!(pipeline.begin_prepare(), Err(OverlapError::Cancelled));

    // N keeps its resources until its completion is reported.
    assert!(pipeline.is_retained(n));
    pipeline.complete(n).expect("complete N after cancel");
    assert!(!pipeline.is_retained(n));
}

#[test]
fn prepare_racing_with_cancel_is_withheld_not_submitted() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    let n_plus_one = pipeline.begin_prepare().expect("reserve N+1");

    pipeline.cancel();
    assert_eq!(
        pipeline.complete_prepare(n_plus_one, "meta-1"),
        Err(OverlapError::Cancelled)
    );
    assert_eq!(pipeline.prepared_step(), None);
    pipeline.complete(n).expect("complete N");
    assert_eq!(pipeline.submit().map(|_| ()), Err(OverlapError::Cancelled));
}

#[test]
fn failed_completion_fences_successor_and_retains_resources_until_resolved() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    completed_prepare(&mut pipeline, "meta-1");

    pipeline.fail(n).expect("report failure of N");
    assert_eq!(pipeline.failure(), Some(n));
    assert_eq!(pipeline.prepared_step(), None, "successor withheld");
    assert!(
        pipeline.is_retained(n),
        "resources protected until resolution"
    );
    assert_eq!(
        pipeline.submit().map(|_| ()),
        Err(OverlapError::FenceActive { failed_step: n })
    );
    assert_eq!(
        pipeline.begin_prepare(),
        Err(OverlapError::FenceActive { failed_step: n })
    );

    let released = pipeline.resolve_failure().expect("resolve");
    assert_eq!(released, vec![n]);
    assert!(!pipeline.is_retained(n));
    assert_eq!(pipeline.resolve_failure(), Err(OverlapError::NoFailure));
    completed_prepare(&mut pipeline, "meta-2");
    assert!(
        pipeline.submit().is_ok(),
        "pipeline usable after resolution"
    );
}

#[test]
fn prepare_racing_with_failure_is_withheld() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    pipeline.submit().expect("submit N");
    let n_plus_one = pipeline.begin_prepare().expect("reserve N+1");

    pipeline.fail(n).expect("fail N");
    assert_eq!(
        pipeline.complete_prepare(n_plus_one, "meta-1"),
        Err(OverlapError::FenceActive { failed_step: n })
    );
    assert_eq!(pipeline.prepared_step(), None);
}

#[test]
fn generations_are_immutable_once_installed() {
    let mut pipeline = OverlapPipeline::new();
    let n = completed_prepare(&mut pipeline, "meta-0");
    let first = pipeline.submit().expect("submit N");
    // The submitted generation is shared, never rebuilt in place: a later
    // reservation cannot reuse or overwrite it.
    let n_plus_one = completed_prepare(&mut pipeline, "meta-1");
    assert_eq!(first.metadata(), &"meta-0");
    assert_eq!(first.step(), n);
    assert_eq!(pipeline.prepared_step(), Some(n_plus_one));
    assert_ne!(first.step(), n_plus_one);
}

// Serving-loop pipeline (E03 on the continuous serving loop). The executor is
// a deterministic simulator: submission queues a step, collection produces
// its outcomes. Nothing runs concurrently, so these tests prove the contract's
// ordering and attribution, not device overlap.

use std::collections::{BTreeSet, VecDeque};

use crate::serving_loop::{
    CancelReason, ContinuousServingLoop, ServingPolicy, ServingRequest, ServingSessionId,
    ServingStep, SessionOutcome, StepOutcome,
};

use super::serving_pipeline::{DeferredServingExecutor, drive_pipelined};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Trace {
    Submitted(u64),
    Collected(u64),
}

/// Simulated deferred executor. Token values are a pure function of the
/// session and its ordinal, so per-session output is checkable.
#[derive(Default)]
struct SimulatedDeferredExecutor {
    pending: VecDeque<ServingStep>,
    trace: Vec<Trace>,
    generated: std::collections::BTreeMap<ServingSessionId, u32>,
    /// Submissions that named a session already present in a pending step.
    conflicts: usize,
    max_pending: usize,
}

fn sessions_of(step: &ServingStep) -> Vec<ServingSessionId> {
    step.decode
        .iter()
        .copied()
        .chain(step.prefill.iter().map(|chunk| chunk.session))
        .collect()
}

fn simulated_token(id: ServingSessionId, ordinal: u32) -> u32 {
    (id.get() as u32).wrapping_mul(7919).wrapping_add(ordinal)
}

impl DeferredServingExecutor for SimulatedDeferredExecutor {
    fn submit(&mut self, step: &ServingStep) {
        let busy: BTreeSet<ServingSessionId> = self.pending.iter().flat_map(sessions_of).collect();
        if sessions_of(step).iter().any(|id| busy.contains(id)) {
            self.conflicts += 1;
        }
        self.trace.push(Trace::Submitted(step.id));
        self.pending.push_back(step.clone());
        self.max_pending = self.max_pending.max(self.pending.len());
    }

    fn collect(
        &mut self,
        step_id: u64,
    ) -> std::collections::BTreeMap<ServingSessionId, StepOutcome> {
        let step = self.pending.pop_front().expect("a submitted step");
        assert_eq!(step.id, step_id, "collection follows submission order");
        self.trace.push(Trace::Collected(step_id));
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
                let ordinal = self.generated.entry(id).or_insert(0);
                let value = simulated_token(id, *ordinal);
                *ordinal += 1;
                (id, StepOutcome::Token(value))
            })
            .collect()
    }
}

fn pipeline_policy() -> ServingPolicy {
    ServingPolicy {
        // A small step budget leaves a disjoint session for step N+1 while
        // step N, which holds the first two prompts, is in flight.
        max_step_tokens: 4,
        max_prefill_chunk_tokens: 2,
        max_active_sessions: 4,
        kv_capacity_tokens: 1024,
        stream_capacity: 4,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    }
}

fn pipeline_request(id: u64, prompt: usize, max_new: usize) -> ServingRequest {
    ServingRequest {
        id: ServingSessionId::new(id),
        prompt_tokens: prompt,
        max_new_tokens: max_new,
        priority: 0,
        deadline_step: None,
        supports_chunked_prefill: true,
    }
}

fn pipeline_sessions() -> Vec<ServingRequest> {
    vec![
        pipeline_request(1, 2, 4),
        pipeline_request(2, 2, 4),
        pipeline_request(3, 6, 3),
    ]
}

/// True when some step N+1 was submitted before step N was collected.
fn successor_submitted_before_collection(trace: &[Trace]) -> bool {
    trace.iter().any(|event| {
        let Trace::Submitted(next) = event else {
            return false;
        };
        trace.iter().any(|later| {
            *later == Trace::Collected(next - 1)
                && trace.iter().position(|e| e == event) < trace.iter().position(|e| e == later)
        })
    })
}

fn run_pipelined(
    depth: usize,
) -> (
    std::collections::BTreeMap<ServingSessionId, Vec<u32>>,
    SimulatedDeferredExecutor,
    ContinuousServingLoop,
) {
    let requests = pipeline_sessions();
    let ids: Vec<ServingSessionId> = requests.iter().map(|r| r.id).collect();
    let mut lp =
        ContinuousServingLoop::with_pipeline_depth(pipeline_policy(), depth).expect("loop");
    for request in &requests {
        lp.submit(*request).expect("submit");
    }
    let mut executor = SimulatedDeferredExecutor::default();
    let delivered = drive_pipelined(&mut lp, &mut executor, &ids).expect("drive");
    (delivered, executor, lp)
}

fn expected_sequence(id: u64, max_new: usize) -> Vec<u32> {
    (0..max_new)
        .map(|ordinal| simulated_token(ServingSessionId::new(id), ordinal as u32))
        .collect()
}

#[test]
fn pipelined_depth_two_prepares_successor_while_predecessor_is_in_flight() {
    let (delivered, executor, lp) = run_pipelined(2);

    assert!(successor_submitted_before_collection(&executor.trace));
    assert!(
        executor.max_pending <= 2,
        "at most depth steps are buffered"
    );
    assert_eq!(
        executor.conflicts, 0,
        "no session is in two in-flight steps"
    );
    assert_eq!(
        delivered[&ServingSessionId::new(1)],
        expected_sequence(1, 4)
    );
    assert_eq!(
        delivered[&ServingSessionId::new(2)],
        expected_sequence(2, 4)
    );
    assert_eq!(
        delivered[&ServingSessionId::new(3)],
        expected_sequence(3, 3)
    );
    assert_eq!(
        lp.committed_kv_tokens(),
        0,
        "all slots retired after completion"
    );
}

#[test]
fn pipelined_depth_one_matches_the_sequential_order_and_never_overlaps() {
    let (delivered, executor, _lp) = run_pipelined(1);

    assert!(!successor_submitted_before_collection(&executor.trace));
    assert_eq!(executor.max_pending, 1);
    assert_eq!(
        delivered[&ServingSessionId::new(1)],
        expected_sequence(1, 4)
    );
    assert_eq!(
        delivered[&ServingSessionId::new(3)],
        expected_sequence(3, 3)
    );
}

#[test]
fn pipelined_depth_two_is_token_identical_to_depth_one() {
    let (sequential, _, _) = run_pipelined(1);
    let (pipelined, _, _) = run_pipelined(2);
    assert_eq!(sequential, pipelined);
}

#[test]
fn pipelined_driver_fails_a_step_without_losing_other_sessions() {
    // A failed step is isolated: drive the loop by hand with the same executor
    // and fail the oldest step. Its sessions fail; the successor's sessions
    // keep their tokens.
    let mut lp = ContinuousServingLoop::with_pipeline_depth(pipeline_policy(), 2).expect("loop");
    lp.submit(pipeline_request(1, 2, 4)).expect("submit");
    let first = lp.plan_step().expect("plan").expect("step 1");
    lp.submit(pipeline_request(2, 2, 4)).expect("submit");
    let second = lp.plan_step().expect("plan").expect("step 2");

    lp.fail_step(first.id, "executor fault").expect("fail");
    assert_eq!(
        lp.outcome(ServingSessionId::new(1)),
        Some(&SessionOutcome::Failed {
            reason: "executor fault".to_owned()
        })
    );
    let mut executor = SimulatedDeferredExecutor::default();
    executor.submit(&second);
    let outcomes = executor.collect(second.id);
    lp.complete_step(second.id, &outcomes).expect("complete");
    assert_eq!(lp.stream_len(ServingSessionId::new(2)), Some(1));
    assert!(lp.has_unfinished_sessions());
}

#[test]
fn pipelined_driver_cancellation_retires_the_slot_only_after_its_step() {
    let mut lp = ContinuousServingLoop::with_pipeline_depth(pipeline_policy(), 2).expect("loop");
    lp.submit(pipeline_request(1, 2, 4)).expect("submit");
    let first = lp.plan_step().expect("plan").expect("step 1");
    lp.submit(pipeline_request(2, 2, 4)).expect("submit");
    let _second = lp.plan_step().expect("plan").expect("step 2");
    lp.cancel(ServingSessionId::new(1)).expect("cancel");
    assert_eq!(
        lp.outcome(ServingSessionId::new(1)),
        Some(&SessionOutcome::Cancelled {
            reason: CancelReason::Requested
        })
    );
    assert_eq!(lp.committed_kv_tokens(), 12);
    lp.complete_step(first.id, &std::collections::BTreeMap::new())
        .expect("complete");
    assert_eq!(lp.committed_kv_tokens(), 6);
    assert_eq!(
        lp.in_flight_steps().count(),
        1,
        "only step 2 remains in flight"
    );
}

#[test]
fn pipelined_driver_drains_in_flight_steps_after_every_session_is_terminal() {
    // Depth 3, a two-token step budget and three unchunkable two-token prompts
    // with a deadline: every session can become terminal while submitted steps
    // still wait for collection.
    let mut policy = pipeline_policy();
    policy.max_step_tokens = 2;
    policy.max_prefill_chunk_tokens = 1;
    let requests: Vec<ServingRequest> = (1..=3)
        .map(|id| ServingRequest {
            supports_chunked_prefill: false,
            deadline_step: Some(3),
            ..pipeline_request(id, 2, 1)
        })
        .collect();
    let ids: Vec<ServingSessionId> = requests.iter().map(|r| r.id).collect();
    let mut lp = ContinuousServingLoop::with_pipeline_depth(policy, 3).expect("loop");
    for request in &requests {
        lp.submit(*request).expect("submit");
    }
    let mut executor = SimulatedDeferredExecutor::default();
    drive_pipelined(&mut lp, &mut executor, &ids).expect("drive");
    assert!(lp.in_flight().is_none(), "no step is left in flight");
    assert!(
        executor.pending.is_empty(),
        "no submitted step is left uncollected"
    );
    assert_eq!(lp.committed_kv_tokens(), 0, "no KV commitment is retained");
}
