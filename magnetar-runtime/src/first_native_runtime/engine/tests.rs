//! Unit tests for the parent module.
//!
//! Shared mock executors and fixtures live in `first_native_runtime/tests.rs`.

use super::super::tests::*;
use super::*;
use std::sync::atomic::Ordering;

mod fusion_disable_tests;
mod fusion_refusal_tests;
mod graph_lengths_tests;
mod kv_tests;
mod release_tests;
mod step_tests;

/// A prompt that fills exactly one KV page (`DEFAULT_KV_PAGE_SIZE_TOKENS`),
/// so the one-token decode after it must open a second page.
fn kv_quota_prompt() -> Vec<TokenId> {
    vec![1; crate::kv_cache::DEFAULT_KV_PAGE_SIZE_TOKENS as usize]
}

/// Runs the prefill and decode commits under a quota with ample headroom and
/// returns `(residency, prefill_kv_bytes, decode_kv_bytes)`: the quota
/// charges of the instance after each commit, net of its residency.
fn probe_kv_quota_charges(fixture: &E2eFixture) -> (u64, u64, u64) {
    let mut runtime = build_runtime_with_model_execution_engine(fixture);
    runtime.enable_model_memory_quota(1 << 30).unwrap();
    let (instance, _) = load_fixture_instance(fixture, &mut runtime).unwrap();
    runtime
        .reserve_model_memory_quota(&instance, 1 << 20)
        .unwrap();
    let quota = |runtime: &Runtime| {
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap()
    };
    let residency = quota(&runtime);
    let engine = new_copy_based_kv_lifecycle_engine(fixture);
    let prompt = kv_quota_prompt();
    let request =
        kv_lifecycle_test_request(fixture, &runtime, &instance, "quota-probe", None, &prompt)
            .unwrap();
    let mut plans =
        first_native_plans_for_prompt(&runtime, fixture, &instance, prompt.len() as u64).unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let prefill_bytes = quota(&runtime) - residency;
    let decode = engine
        .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
        .unwrap();
    let decode_bytes = quota(&runtime) - residency;
    (residency, prefill_bytes, decode_bytes)
}

fn live_allocation_ids(runtime: &Runtime) -> BTreeSet<MemoryAllocationId> {
    runtime
        .memory()
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .map(|allocation| allocation.id)
        .collect()
}

/// Live allocations a KV cache's session owns: the step outputs, KV layers
/// and pending state of every request on a cache.
fn live_kv_session_allocations(runtime: &Runtime) -> Vec<MemoryAllocationId> {
    runtime
        .memory()
        .allocations()
        .filter(|allocation| {
            allocation.state == MemoryAllocationState::Active
                && matches!(
                    &allocation.request.owner,
                    MemoryAllocationOwner::Session(name) if name.starts_with("kv-cache")
                )
        })
        .map(|allocation| allocation.id)
        .collect()
}

/// After a request's state is released, the Runtime holds no KV layer, output
/// or pending allocation of its session, and nothing new is live but:
/// - the Provider's own kernel scratch (`{operation}.out`, shared by id across
///   caches, owned by the Provider rather than by a request);
/// - at most the step's token input (`input.token_ids`, one allocation): the
///   Provider admits that write in its private table, with no residency, so
///   the release cannot reach it. This is the one allocation not covered here.
fn assert_released_to_baseline(runtime: &Runtime, baseline: &BTreeSet<MemoryAllocationId>) {
    let left = live_kv_session_allocations(runtime);
    // Only a Provider-private admission (no residency) can be left: the token input.
    let is_token_input = |id: &MemoryAllocationId| {
        !runtime
            .memory()
            .tensor_residencies()
            .any(|residency| residency.allocation == Some(*id))
    };
    assert!(
        left.len() <= 1 && left.iter().all(is_token_input),
        "KV session allocations left live after the request was released: {left:?}"
    );
    for allocation in runtime.memory().allocations() {
        if allocation.state == MemoryAllocationState::Active && !baseline.contains(&allocation.id) {
            assert!(
                matches!(allocation.request.owner, MemoryAllocationOwner::Provider(_))
                    || left.contains(&allocation.id),
                "allocation {:?} of {:?} left live by the released request",
                allocation.id,
                allocation.request.owner,
            );
        }
    }
}
