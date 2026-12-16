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
