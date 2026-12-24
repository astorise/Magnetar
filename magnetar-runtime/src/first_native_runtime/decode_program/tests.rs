//! Unit tests: when a decode program is built, replayed, dropped and refused,
//! against the same steps run per node, bit for bit.

use super::super::tests::*;
use super::*;
use crate::ModelInstanceMutationKind;
use crate::inference_api::RuntimeModelExecutionEngine;
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationOwner, MemoryAllocationRequest, MemoryPlacement,
};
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

/// A request whose fourth decode step the Memory Manager refuses, because
/// another owner holds all of the Runtime's memory but `left` bytes, and which
/// is then run to its sixth. Returns how many Kernels the refused step
/// submitted, and the request.
fn refused_for_memory(programs: bool, left: u64) -> (u64, ReplayingRequest) {
    const LIMIT: u64 = 1 << 22;
    // Counts the submissions of a step, which has fewer Kernels than this.
    const UNREACHED: u64 = 1_000;
    let mut lifecycle = ReplayingLifecycle::with_max_runtime_bytes(Some(LIMIT));
    lifecycle.engine.step_replay.set_enabled(false);
    lifecycle.engine.step_replay.set_program_enabled(programs);
    let mut request = lifecycle.start("refused", None);
    lifecycle.decode(&mut request, 3);
    let before = counts(&lifecycle);
    assert_eq!(before.1, u64::from(programs), "the third step is replayed");
    let memory = lifecycle.runtime.memory_mut();
    let used = memory.pressure_snapshot().used_bytes;
    let other = memory
        .allocate(MemoryAllocationRequest::new(
            MemoryAllocationClass::TemporaryWorkspace,
            LIMIT - used - left,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::Session("other".into()),
        ))
        .unwrap();
    let countdown = &lifecycle.executor.fail_submission_in;
    countdown.store(UNREACHED, Ordering::SeqCst);
    let error = lifecycle
        .decode_uncommitted(&mut request)
        .expect_err("the step is refused");
    assert!(
        format!("{error:?}").contains("memory"),
        "{left} bytes left: {error:?}"
    );
    let countdown = &lifecycle.executor.fail_submission_in;
    let submitted = UNREACHED - countdown.swap(0, Ordering::SeqCst);
    assert_eq!(counts(&lifecycle), before);
    assert_eq!(lifecycle.engine.step_replay.held_programs(), 0);
    lifecycle.runtime.memory_mut().release(other.id).unwrap();
    lifecycle.decode(&mut request, 3);
    (submitted, request)
}

/// A refusal of the Memory Manager during a replayed step is the step's error,
/// as it is per node: the step is not run again behind it, the program is
/// dropped, and once the memory is back a retry gives the per-node step's
/// logits. What it proves is the refusal of a Kernel's workspace after earlier
/// Kernels of the step ran (`allocate_workspace` in `decode_program.rs`, the
/// 600,000-byte case). The 0-byte case is refused earlier, by the step's token-id
/// write under saturated pressure. It does not reach the output re-admission
/// (`admit_kernel_output`): where the token-id write passes, the grown output
/// fits too, so removing that re-admission leaves this test passing.
#[test]
fn a_memory_refusal_in_a_replayed_step_is_the_steps_error_and_leaves_a_retry_correct() {
    let reference = per_node(6);
    // With nothing left, the step's first write is refused. With 600,000
    // bytes left, the 1 MiB workspace of a later Kernel is.
    for (left, kernels_run) in [(0, false), (600_000, true)] {
        let (per_node_submitted, _) = refused_for_memory(false, left);
        let (submitted, request) = refused_for_memory(true, left);
        assert_eq!(submitted, per_node_submitted, "{left} bytes left");
        assert_eq!(submitted > 0, kernels_run, "{submitted} Kernels ran");
        assert_eq!(request.steps, reference, "{left} bytes left");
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

/// Anything that moves the Kernel Registry's revision ends the program, even
/// when every Kernel it names is still the one the step would use.
#[test]
fn a_program_does_not_outlive_the_registry_revision_it_was_built_under() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("registry", None);
    lifecycle.decode(&mut request, 3);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 0));
    lifecycle
        .runtime
        .kernel_registry_mut()
        .set_provider_features(
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            std::collections::BTreeSet::<String>::new(),
        );
    lifecycle.decode(&mut request, 1);
    assert_eq!(counts(&lifecycle), (1, 1, 0, 1));
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (2, 2, 0, 1));
    assert_eq!(request.steps, per_node(6));
}

/// A Kernel revoked between two steps ends the program before any of its
/// Kernels runs: the step is the per-node step's refusal, not a replay that
/// stops at the revoked Kernel.
#[test]
fn a_revoked_kernel_ends_the_program_before_a_kernel_runs() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("revoked", None);
    lifecycle.decode(&mut request, 3);
    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&request.request);
    let ProgramSlot::Ready(program) = lifecycle.engine.step_replay.take_program(&key) else {
        panic!("the request has a program");
    };
    let last = program
        .events
        .iter()
        .rev()
        .find_map(|event| match event {
            ProgramEvent::Submission(submission) => {
                Some(submission.recorded.invocation.kernel.clone())
            }
            ProgramEvent::Copy { .. } => None,
        })
        .expect("a program submits Kernels");
    lifecycle
        .engine
        .step_replay
        .put_program(key, ProgramSlot::Ready(program));
    lifecycle
        .runtime
        .kernel_registry_mut()
        .revoke_kernel(&last, "revoked between two steps");
    let mut reference = super::tests::lifecycle(false);
    let mut per_node = reference.start("revoked", None);
    reference.decode(&mut per_node, 3);
    reference
        .runtime
        .kernel_registry_mut()
        .revoke_kernel(&last, "revoked between two steps");
    let refusal = reference
        .decode_uncommitted(&mut per_node)
        .expect_err("the per-node step refuses a revoked Kernel");
    let error = lifecycle
        .decode_uncommitted(&mut request)
        .expect_err("so does the step of a request with a program");
    assert_eq!(format!("{error:?}"), format!("{refusal:?}"));
    assert_eq!(counts(&lifecycle), (1, 1, 0, 1));
}

/// A program reads the KV history the step at hand has. When a layer it reads
/// has none, it declines the step before any Kernel runs.
#[test]
fn a_program_declines_a_step_without_a_history_it_reads() {
    let mut lifecycle = lifecycle(true);
    lifecycle.engine = new_copy_based_kv_lifecycle_engine(&lifecycle.fixture);
    lifecycle.engine.step_replay.set_program_enabled(true);
    let mut request = lifecycle.start("copied-history", None);
    lifecycle.decode(&mut request, 4);
    assert_eq!(counts(&lifecycle), (1, 2, 0, 0));

    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&request.request);
    let ProgramSlot::Ready(mut program) = lifecycle.engine.step_replay.take_program(&key) else {
        panic!("the request has a program");
    };
    let state = lifecycle
        .engine
        .decode_kv_state(&mut lifecycle.runtime, &request.request)
        .unwrap();
    let graphs = first_native_component_graphs_for_prompt(&lifecycle.fixture, 2).unwrap();
    // The first Kernel to run would use this failure up.
    lifecycle
        .executor
        .fail_submission_in
        .store(1, Ordering::SeqCst);
    let mut history = state.layer_kv.clone();
    history.pop_last().expect("the model has layers");
    let position = program.position() + 2;
    let declined = replay(
        &mut lifecycle.runtime,
        &mut program,
        ReplayStep {
            cache: &state.cache,
            model_instance: &lifecycle.instance,
            graph: &graphs.decode,
            kv_history: &history,
            position,
            ids: HostTensor::new([1], vec![1.0]).unwrap(),
            selecting: None,
        },
    )
    .expect("a declined step is not an error");
    assert!(declined.is_none());
    assert_eq!(
        lifecycle.executor.fail_submission_in.load(Ordering::SeqCst),
        1,
        "no Kernel ran"
    );
    // With its history, the same program replays the step.
    lifecycle
        .executor
        .fail_submission_in
        .store(0, Ordering::SeqCst);
    lifecycle
        .engine
        .step_replay
        .put_program(key, ProgramSlot::Ready(program));
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (1, 4, 0, 0));
    assert_eq!(request.steps, per_node(6));
}

/// A replayed step that is never accepted leaves the request where it was:
/// the same step run again gives the same logits.
#[test]
fn a_replayed_step_that_is_discarded_can_be_run_again() {
    let mut lifecycle = lifecycle(true);
    let mut request = lifecycle.start("discarded", None);
    lifecycle.decode(&mut request, 4);
    lifecycle.decode_uncommitted(&mut request).unwrap();
    assert_eq!(counts(&lifecycle), (1, 3, 0, 0));
    lifecycle.decode(&mut request, 2);
    assert_eq!(counts(&lifecycle), (1, 5, 0, 0));
    assert_eq!(request.steps, per_node(6));
}

/// Review finding #481.6: a Component receives no handle to a decode program.
/// The Component's graph interface (`model-component-graph.wit`) names no
/// program, so no decode program can cross into a Component through it. A
/// static guard on the interface text: a `program` identifier added to the
/// WIT fails this test.
#[test]
fn the_component_graph_interface_exposes_no_decode_program_handle() {
    let wit = include_str!("../../../wit/model-component-graph.wit");
    assert!(
        !wit.to_ascii_lowercase().contains("program"),
        "the Component's graph interface must not name a decode program"
    );
}
