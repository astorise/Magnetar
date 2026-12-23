//! Unit tests: when a decode program is built, replayed, dropped and refused,
//! against the same steps run per node, bit for bit.

use super::super::tests::*;
use crate::ModelInstanceMutationKind;
use crate::inference_api::RuntimeModelExecutionEngine;
use std::sync::atomic::Ordering;

/// A lifecycle whose steps no capture serves: they are a program's, or per
/// node when `programs` is false.
fn lifecycle(programs: bool) -> ReplayingLifecycle {
    let lifecycle = ReplayingLifecycle::new();
    lifecycle.engine.step_replay.set_enabled(false);
    lifecycle.engine.step_replay.set_program_enabled(programs);
    lifecycle
}

/// The logits of a prefill and `count` decode steps run per node.
fn per_node(count: usize) -> Vec<Vec<u32>> {
    let mut lifecycle = lifecycle(false);
    let mut request = lifecycle.start("per-node", None);
    lifecycle.decode(&mut request, count);
    assert_eq!(
        lifecycle.engine.step_replay.program_stats(),
        Default::default(),
        "the reference runs no program"
    );
    request.steps
}

/// (built, replayed, declined, invalidated)
fn counts(lifecycle: &ReplayingLifecycle) -> (u64, u64, u64, u64) {
    let stats = lifecycle.engine.step_replay.program_stats();
    (
        stats.built,
        stats.replayed,
        stats.declined,
        stats.invalidated,
    )
}

#[test]
fn a_program_is_built_from_two_steps_and_replays_the_next_ones_bit_for_bit() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("program", None);
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (1, 0, 0, 0));
    lifecycle.decode(&mut request, 4);
    assert_eq!(counts(&lifecycle), (1, 4, 0, 0));
    assert_eq!(request.steps, per_node(6));
}

/// A mutation of the Model Instance between two steps: what the program
/// recorded may name weights the instance no longer has, so the next step
/// runs per node and a program is built again from the steps after it.
#[test]
fn a_program_does_not_outlive_the_instance_revision_it_was_built_under() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("mutated", None);
    lifecycle.decode(&mut request, 3);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 0));
    let instance = lifecycle.instance.clone();
    lifecycle
        .runtime
        .model_instances_mut()
        .invalidate_for_mutation(&instance, ModelInstanceMutationKind::Reload)
        .unwrap();
    lifecycle.decode(&mut request, 1);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 1));
    // Observed under the new revision, built again, replayed again.
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (2, 2, 0, 1));
    assert_eq!(request.steps, per_node(6));
}

/// The step before a mutation and the one after it do not make a program.
#[test]
fn two_steps_under_different_revisions_do_not_make_a_program() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("mutated-early", None);
    lifecycle.decode(&mut request, 1);
    let instance = lifecycle.instance.clone();
    lifecycle
        .runtime
        .model_instances_mut()
        .invalidate_for_mutation(&instance, ModelInstanceMutationKind::Reload)
        .unwrap();
    lifecycle.decode(&mut request, 1);
    assert_eq!(counts(&lifecycle), (0, 0, 0, 0));
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 0));
    assert_eq!(request.steps, per_node(4));
}

/// Turning programs off drops the one held, and the steps after it run per
/// node; turning them on again observes from the start.
#[test]
fn disabling_programs_drops_the_ones_held() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("disabled", None);
    lifecycle.decode(&mut request, 3);
    assert_eq!(lifecycle.engine.step_replay.held_programs(), 1);
    lifecycle.engine.step_replay.set_program_enabled(false);
    assert_eq!(lifecycle.engine.step_replay.held_programs(), 0);
    lifecycle.decode(&mut request, 1);
    assert_eq!(lifecycle.engine.step_replay.held_programs(), 0);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 0));
    lifecycle.engine.step_replay.set_program_enabled(true);
    lifecycle.decode(&mut request, 3);
    assert_eq!(counts(&lifecycle), (2, 2, 0, 0));
    assert_eq!(request.steps, per_node(7));
}

/// A Kernel that fails in the middle of a replayed step fails the step, as it
/// does per node; the program is dropped and a retry of the same step gives
/// the per-node step's logits, whatever the failed replay had written.
#[test]
fn a_failure_in_a_replayed_step_is_the_steps_error_and_leaves_a_retry_correct() {
    let reference = per_node(6);
    // From the first submission of the step to one near its end.
    for submission in [1, 5, 12] {
        let mut lifecycle = lifecycle(true);
        let mut request = lifecycle.start("failing", None);
        lifecycle.decode(&mut request, 3);
        lifecycle
            .executor
            .fail_submission_in
            .store(submission, Ordering::SeqCst);
        lifecycle
            .decode_uncommitted(&mut request)
            .expect_err("the replayed step fails");
        assert_eq!(
            lifecycle.executor.fail_submission_in.load(Ordering::SeqCst),
            0,
            "the step reached submission {submission}"
        );
        assert_eq!(lifecycle.engine.step_replay.held_programs(), 0);
        lifecycle.decode(&mut request, 3);
        assert_eq!(request.steps, reference, "submission {submission}");
    }
}

/// A request released between two replayed steps leaves no program behind, and
/// the next request builds its own.
#[test]
fn a_released_request_leaves_no_program_for_the_next_one() {
    let mut lifecycle = lifecycle(true);
    let mut first = lifecycle.start("abandoned", None);
    lifecycle.decode(&mut first, 4);
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &first.request)
        .unwrap();
    assert_eq!(lifecycle.engine.step_replay.held_programs(), 0);
    let mut second = lifecycle.start("next", None);
    lifecycle.decode(&mut second, 4);
    assert_eq!(counts(&lifecycle), (2, 4, 0, 0));
    assert_eq!(second.steps, per_node(4));
}

/// A Provider that captures the step serves it: no program is built. One
/// whose capture fails leaves the request to a program.
#[test]
fn a_program_serves_only_the_steps_no_capture_serves() {
    let mut captured = ReplayingLifecycle::new();
    let mut request = captured.start("captured", None);
    captured.decode(&mut request, 5);
    assert_eq!(captured.executor.counts(), (1, 3, 1));
    assert_eq!(counts(&captured), (0, 0, 0, 0));
    assert_eq!(request.steps, per_node(5));

    let mut declined = ReplayingLifecycle::new();
    declined.executor.fail_capture.store(true, Ordering::SeqCst);
    let mut request = declined.start("not-captured", None);
    declined.decode(&mut request, 5);
    assert_eq!(declined.executor.counts(), (0, 0, 0));
    assert_eq!(counts(&declined), (1, 2, 0, 0));
    assert_eq!(request.steps, per_node(5));
}
