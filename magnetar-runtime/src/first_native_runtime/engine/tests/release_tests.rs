//! Unit tests: step outputs are released on every exit path.

use super::*;

/// A finished generation (prefill and decode steps, all committed) releases
/// every allocation its steps admitted, with the step capture on and off.
#[test]
fn a_finished_generation_releases_its_step_outputs() {
    for replay in [false, true] {
        let mut lifecycle = ReplayingLifecycle::new();
        lifecycle.engine.step_replay.set_enabled(replay);
        let baseline = live_allocation_ids(&lifecycle.runtime);
        let mut request = lifecycle.start("finished", None);
        lifecycle.decode(&mut request, 3);
        assert!(
            !live_kv_session_allocations(&lifecycle.runtime).is_empty(),
            "the generation admitted step outputs under its cache"
        );
        lifecycle
            .engine
            .release_request_state(&mut lifecycle.runtime, &request.request)
            .unwrap();
        assert_released_to_baseline(&lifecycle.runtime, &baseline);
    }
}

/// A request cancelled mid-decode, after a step ran but before its commit,
/// releases that step's outputs with the committed ones.
#[test]
fn a_request_cancelled_mid_decode_releases_its_step_outputs() {
    let mut lifecycle = ReplayingLifecycle::new();
    lifecycle.engine.step_replay.set_enabled(false);
    let baseline = live_allocation_ids(&lifecycle.runtime);
    let mut request = lifecycle.start("cancelled", None);
    lifecycle.decode(&mut request, 2);
    lifecycle
        .decode_uncommitted(&mut request)
        .expect("the uncommitted step runs");
    assert!(!live_kv_session_allocations(&lifecycle.runtime).is_empty());
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &request.request)
        .unwrap();
    assert_released_to_baseline(&lifecycle.runtime, &baseline);
}

/// A decode step that fails partway through its graph, after some of its node
/// outputs were admitted, leaves nothing live once the request is released.
#[test]
fn a_request_whose_decode_step_fails_releases_its_step_outputs() {
    let mut lifecycle = ReplayingLifecycle::new();
    lifecycle.engine.step_replay.set_enabled(false);
    let baseline = live_allocation_ids(&lifecycle.runtime);
    let mut request = lifecycle.start("failed", None);
    lifecycle.decode(&mut request, 2);
    lifecycle.break_a_decode_weight();
    let error = lifecycle
        .decode_uncommitted(&mut request)
        .expect_err("the decode step fails on the released weight");
    assert!(error.to_string().contains("down_proj"), "{error}");
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &request.request)
        .unwrap();
    assert_released_to_baseline(&lifecycle.runtime, &baseline);
}

/// A prefill that runs but is cancelled before its first commit leaves no
/// committed state: its cache and step outputs must still be released with it.
#[test]
fn a_prefill_cancelled_before_its_commit_releases_its_step_outputs() {
    let mut lifecycle = ReplayingLifecycle::new();
    lifecycle.engine.step_replay.set_enabled(false);
    let baseline = live_allocation_ids(&lifecycle.runtime);
    let (uncommitted, outcome) = lifecycle.prefill_uncommitted("prefill-cancelled", None);
    outcome.expect("the prefill runs");
    assert!(!live_kv_session_allocations(&lifecycle.runtime).is_empty());
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &uncommitted)
        .unwrap();
    assert_released_to_baseline(&lifecycle.runtime, &baseline);
}

/// Two sessions on one engine share the step outputs' resource ids. Releasing
/// one request leaves the other's live outputs and KV layers alone: only the
/// releasing cache's own admissions are freed.
#[test]
fn releasing_one_session_keeps_the_outputs_another_session_still_holds() {
    let mut lifecycle = ReplayingLifecycle::new();
    lifecycle.engine.step_replay.set_enabled(false);
    let session_a = create_inference_session(
        &mut lifecycle.runtime,
        kv_lifecycle_session_request(&lifecycle.fixture, &lifecycle.instance),
    )
    .unwrap();
    let session_b = create_inference_session(
        &mut lifecycle.runtime,
        kv_lifecycle_session_request(&lifecycle.fixture, &lifecycle.instance),
    )
    .unwrap();
    let baseline = live_allocation_ids(&lifecycle.runtime);
    let mut a = lifecycle.start("tenant-a", Some(session_a));
    let mut b = lifecycle.start("tenant-b", Some(session_b.clone()));
    lifecycle.decode(&mut a, 2);
    lifecycle.decode(&mut b, 2);
    let cache_b = lifecycle
        .runtime
        .kv_caches()
        .caches()
        .find(|cache| cache.session.as_ref() == Some(&session_b))
        .map(|cache| cache.id.clone())
        .expect("the second session's cache");
    let b_layers: Vec<MemoryAllocationId> = lifecycle
        .runtime
        .kv_cache(&cache_b)
        .unwrap()
        .layer_resources
        .values()
        .flat_map(|binding| [binding.k_allocation, binding.v_allocation])
        .collect();
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &a.request)
        .unwrap();
    assert!(
        b_layers
            .iter()
            .all(|id| lifecycle.runtime.memory().is_live_allocation(*id)),
        "the other cache's KV layers stay live"
    );
    // The other cache's step outputs: edges it last wrote, owned by its session.
    let b_outputs = lifecycle
        .runtime
        .memory()
        .tensor_residencies()
        .filter(|residency| {
            residency.tensor.as_str().starts_with("edge.")
                && residency.allocation.is_some_and(|id| {
                    lifecycle.runtime.memory().allocations().any(|allocation| {
                        allocation.id == id
                            && allocation.state == MemoryAllocationState::Active
                            && allocation.request.owner
                                == MemoryAllocationOwner::Session(cache_b.to_string())
                    })
                })
        })
        .count();
    assert!(b_outputs > 0, "the other cache's step outputs stay live");
    lifecycle.decode(&mut b, 1);
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &b.request)
        .unwrap();
    assert_released_to_baseline(&lifecycle.runtime, &baseline);
}
