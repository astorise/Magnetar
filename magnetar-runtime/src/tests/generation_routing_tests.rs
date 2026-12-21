//! Contract tests for the Runtime-level generation routing entry
//! (`Runtime::route_generation_instance`) and the selection helper.

use crate::affinity::{FallbackClass, ResourceAffinity};
use crate::compute::ComputeDType;
use crate::generation::GenerationModelReference;
use crate::inference_api::{ModelLoadingApiRequest, load_model};
use crate::instance_routing::*;
use crate::kv_cache::{
    KvCache, KvCacheCompatibility, KvCacheId, KvCacheLayoutMetadata, KvCacheScope,
    KvCacheSharingPolicy, KvTenantId,
};
use crate::kv_page_pool::KvForkScope;
use crate::model::ModelTrustStore;
use crate::model_instance::{ModelInstanceId, ModelInstanceLifecycleState, ModelInstanceReadiness};
use crate::model_loading::{
    ModelArchitectureImplementation, ModelArchitectureImplementationKind, ModelLoadingCoordinator,
    ModelLoadingRequest, ModelLoadingRequestId,
};
use crate::reference_cpu::ReferenceCpuProvider;
use crate::runtime::Runtime;
use crate::serving_routing::RouteRequest;
use crate::tests::manifest_with_tensors;
use crate::tokenizer::TokenizerId;
use std::sync::Arc;

/// KV pool of 8 pages of the default page size (128 tokens). Every test fills
/// it through real caches.
const PAGE_COUNT: u32 = 8;

/// A Runtime whose KV pool is small and real, with `instances` Ready Model
/// Instances of one artifact. Ids are issued in creation order, so the first
/// id sorts before the others.
fn runtime_with_instances(instances: usize) -> (Runtime, Vec<ModelInstanceId>) {
    let manifest = manifest_with_tensors(vec![("weight.a", vec![2, 2]), ("weight.b", vec![2, 2])]);
    let architecture = ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    };
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(architecture.clone());
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    runtime.replace_kv_page_pool_for_tests(PAGE_COUNT);
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(ModelLoadingRequest::new(
            ModelLoadingRequestId::new("load-routing"),
            manifest.id.clone(),
        )),
        &manifest,
    )
    .unwrap();
    let mut ids = Vec::new();
    for _ in 0..instances {
        let id = runtime
            .create_model_instance(
                &loaded,
                architecture.clone(),
                ResourceAffinity::new(FallbackClass::Transparent),
            )
            .unwrap();
        let instance = runtime.model_instances_mut().instance_mut(&id).unwrap();
        instance.lifecycle = ModelInstanceLifecycleState::Ready;
        instance.readiness = ModelInstanceReadiness::Ready;
        ids.push(id);
    }
    (runtime, ids)
}

/// Creates a cache of `instance` and commits `tokens` to it in the real pool.
fn occupy(runtime: &mut Runtime, instance: &ModelInstanceId, name: &str, tokens: u32) {
    let id = runtime
        .create_kv_cache(KvCache::new(
            KvCacheId::new(name).unwrap(),
            KvCacheScope::Session,
            KvCacheCompatibility::new(
                GenerationModelReference::ModelInstance(instance.clone()),
                TokenizerId::new("tokenizer").unwrap(),
            ),
            KvCacheLayoutMetadata::contiguous(1, 1, 2, 4096, ComputeDType::Float32),
        ))
        .unwrap();
    runtime.prefill_kv_cache_completed(&id, tokens).unwrap();
}

fn request(
    runtime: &Runtime,
    instance: &ModelInstanceId,
    context_tokens: usize,
) -> InstanceRouteRequest {
    InstanceRouteRequest {
        model: runtime.model_instance(instance).unwrap().status().artifact,
        adapter_set: None,
        context_tokens,
        flop_cost: 100,
        memory_bytes: 0,
        route: RouteRequest::default(),
    }
}

/// FLOP quota and TTFT supplied for every instance in `ids`.
fn full_signals(ids: &[ModelInstanceId]) -> InstanceSignalOverrides {
    ids.iter()
        .map(|id| {
            (
                id.clone(),
                InstanceSignalOverride {
                    flop_quota_remaining: Some(u64::MAX),
                    estimated_ttft_steps: Some(2),
                },
            )
        })
        .collect()
}

/// Two instances; the first holds 5 of the 8 pool pages (80 tokens), the
/// second holds none. Equal FLOP cost, so pool pressure alone separates them.
fn pressured_first_instance() -> (Runtime, ModelInstanceId, ModelInstanceId) {
    let (mut runtime, ids) = runtime_with_instances(2);
    let (first, second) = (ids[0].clone(), ids[1].clone());
    assert!(first < second, "the pressured instance must sort first");
    occupy(&mut runtime, &first, "first-cache", 80);
    (runtime, first, second)
}

/// The real KV pool's pressure changes the choice: the instance that holds
/// most of the pool costs more, so the empty instance is routed to.
#[test]
fn kv_pool_pressure_from_real_pages_changes_the_choice() {
    let (runtime, first, second) = pressured_first_instance();
    let signals = full_signals(&[first.clone(), second.clone()]);

    let decision = runtime
        .route_generation_instance(&request(&runtime, &first, 4), &signals)
        .unwrap();

    assert_eq!(decision.instance, second);
    // 5 of 8 pages is 62 percent: cost 100 * 162 / 100. The empty one costs 100.
    let cost_of = |id: &ModelInstanceId| {
        decision
            .considered
            .iter()
            .find(|c| c.instance == id.as_str())
            .and_then(|c| c.cost)
    };
    assert_eq!(cost_of(&first), Some(162));
    assert_eq!(cost_of(&second), Some(100));
}

/// The instance's capacity is its own tokens plus the pool's free tokens. A
/// context that fits neither is refused for both, so the pool bounds routing.
#[test]
fn real_pool_free_pages_bound_each_instances_context() {
    let (runtime, first, second) = pressured_first_instance();
    let signals = full_signals(&[first.clone(), second.clone()]);

    // Free pages: 3 of 8, so 48 free tokens. First capacity 80 + 48 = 128;
    // second capacity 0 + 48 = 48. A 49-token context fits neither.
    let error = runtime
        .route_generation_instance(&request(&runtime, &first, 49), &signals)
        .unwrap_err();
    let InstanceRoutingError::NoEligibleInstance { considered, .. } = error else {
        panic!("expected no eligible instance, got {error:?}");
    };
    assert_eq!(considered.len(), 2);
    assert!(
        considered
            .iter()
            .all(|c| c.exclusion == Some(crate::serving_routing::CandidateExclusion::KvCapacity))
    );

    // A 48-token context fits exactly: first (80 + 48) and second (0 + 48).
    // Only the pool's free tokens make it fit, so this is accepted, and the
    // empty instance is still the cheaper one.
    let decision = runtime
        .route_generation_instance(&request(&runtime, &first, 48), &signals)
        .unwrap();
    assert_eq!(decision.instance, second);
}

/// No FLOP quota supplied for an admitted instance: the route is refused with
/// the named signal, and no instance is ranked on a guessed figure.
#[test]
fn missing_flop_quota_signal_is_refused_not_guessed() {
    let (runtime, first, second) = pressured_first_instance();
    let mut signals = full_signals(&[first.clone(), second.clone()]);
    signals.get_mut(&first).unwrap().flop_quota_remaining = None;

    let error = runtime
        .route_generation_instance(&request(&runtime, &first, 4), &signals)
        .unwrap_err();
    assert_eq!(
        error,
        InstanceRoutingError::MissingSignal {
            instance: first,
            signal: RouteSignal::FlopQuota,
        }
    );
}

/// A TTFT objective needs a TTFT figure. Without the objective, the same
/// missing figure is not needed and the route succeeds.
#[test]
fn missing_ttft_signal_is_refused_only_when_an_objective_needs_it() {
    let (runtime, first, second) = pressured_first_instance();
    let mut signals = full_signals(&[first.clone(), second.clone()]);
    for signal in signals.values_mut() {
        signal.estimated_ttft_steps = None;
    }

    let mut with_objective = request(&runtime, &first, 4);
    with_objective.route.ttft_objective_steps = Some(5);
    assert_eq!(
        runtime
            .route_generation_instance(&with_objective, &signals)
            .unwrap_err(),
        InstanceRoutingError::MissingSignal {
            instance: first.clone(),
            signal: RouteSignal::Ttft,
        }
    );

    let without_objective = request(&runtime, &first, 4);
    let decision = runtime
        .route_generation_instance(&without_objective, &signals)
        .unwrap();
    assert_eq!(decision.instance, second);
}

/// Routing reads the Runtime and changes nothing: the instance states, the
/// manager's observations and the KV pool counters are the same afterwards.
#[test]
fn routing_leaves_the_manager_and_the_kv_pool_unchanged() {
    let (runtime, first, second) = pressured_first_instance();
    let signals = full_signals(&[first.clone(), second.clone()]);
    let statuses = |runtime: &Runtime| {
        runtime
            .model_instances()
            .instances()
            .map(|instance| instance.status())
            .collect::<Vec<_>>()
    };
    let before = (
        statuses(&runtime),
        runtime.model_instances().observations().len(),
        runtime.kv_page_pool_stats(),
        runtime.kv_cache_observations().len(),
    );

    runtime
        .route_generation_instance(&request(&runtime, &first, 4), &signals)
        .unwrap();

    let after = (
        statuses(&runtime),
        runtime.model_instances().observations().len(),
        runtime.kv_page_pool_stats(),
        runtime.kv_cache_observations().len(),
    );
    assert_eq!(before, after);
}

/// The Runtime entry builds the same snapshots a caller would pass to
/// `route_instance` by hand, from the same KV pool state.
#[test]
fn runtime_entry_matches_the_direct_router_with_its_snapshots() {
    let (runtime, first, second) = pressured_first_instance();
    let signals = full_signals(&[first.clone(), second.clone()]);
    let route_request = request(&runtime, &first, 4);

    let loads = [
        (
            first.clone(),
            InstanceRouteLoad {
                occupied_kv_tokens: 80,
                kv_capacity_tokens: 128,
                flop_quota_remaining: u64::MAX,
                pressure_percent: 62,
                estimated_ttft_steps: 2,
            },
        ),
        (
            second.clone(),
            InstanceRouteLoad {
                occupied_kv_tokens: 0,
                kv_capacity_tokens: 48,
                flop_quota_remaining: u64::MAX,
                pressure_percent: 0,
                estimated_ttft_steps: 2,
            },
        ),
    ]
    .into_iter()
    .collect();
    let direct = route_instance(runtime.model_instances(), &route_request, &loads).unwrap();

    let entry = runtime
        .route_generation_instance(&route_request, &signals)
        .unwrap();
    assert_eq!(entry, direct);
}

/// The selection helper returns the decision's instance, not the first
/// considered one, and logs every exclusion and ranked candidate with its
/// reason.
#[test]
fn selection_returns_the_chosen_instance_with_its_routing_log() {
    let (mut runtime, ids) = runtime_with_instances(3);
    let (first, second, draining) = (ids[0].clone(), ids[1].clone(), ids[2].clone());
    occupy(&mut runtime, &first, "first-cache", 80);
    {
        let instance = runtime
            .model_instances_mut()
            .instance_mut(&draining)
            .unwrap();
        instance.lifecycle = ModelInstanceLifecycleState::Draining;
        instance.readiness = ModelInstanceReadiness::Draining;
    }
    let signals = full_signals(&[first.clone(), second.clone(), draining.clone()]);

    let decision = runtime
        .route_generation_instance(&request(&runtime, &first, 4), &signals)
        .unwrap();
    let selection = select_instance(&decision);

    assert_eq!(selection.instance, second);
    assert_eq!(selection.cost, 100);
    assert_eq!(selection.log.len(), 3);
    assert!(matches!(
        &selection.log[0],
        InstanceRoutingLogEntry::Excluded(InstanceExclusion::NotAdmitted { instance, .. })
            if *instance == draining
    ));
    assert_eq!(
        selection.log[1],
        InstanceRoutingLogEntry::Considered {
            instance: first.as_str().to_owned(),
            cost: Some(162),
            exclusion: None,
        }
    );
    assert_eq!(
        selection.log[2],
        InstanceRoutingLogEntry::Considered {
            instance: second.as_str().to_owned(),
            cost: Some(100),
            exclusion: None,
        }
    );
}

/// Prefix forks share physical pages, so pressure counts each physical page
/// once. The first instance holds two physical pages through three caches
/// (an original and two forks): 25 percent. The second holds three distinct
/// pages: 37 percent. Counting page-table lengths would put the first at 75
/// percent and send the request to the heavier instance.
#[test]
fn forked_caches_count_their_shared_physical_pages_once() {
    let (mut runtime, ids) = runtime_with_instances(2);
    let (first, second) = (ids[0].clone(), ids[1].clone());
    assert!(first < second);
    let tenant = KvTenantId::new("tenant").unwrap();
    let requested = KvCacheCompatibility::new(
        GenerationModelReference::ModelInstance(first.clone()),
        TokenizerId::new("tokenizer").unwrap(),
    );
    // Forks need an owning tenant, so the source is created for one.
    let source = runtime
        .kv_caches_mut()
        .create_for_tenant(&tenant, {
            let mut cache = KvCache::new(
                KvCacheId::new("shared-original").unwrap(),
                KvCacheScope::Session,
                requested.clone(),
                KvCacheLayoutMetadata::contiguous(1, 1, 2, 4096, ComputeDType::Float32),
            );
            cache.policy.sharing = KvCacheSharingPolicy::AllowWithinSession;
            cache
        })
        .unwrap();
    runtime.prefill_kv_cache_completed(&source, 32).unwrap();
    occupy(&mut runtime, &second, "distinct", 48);

    for _ in 0..2 {
        runtime
            .kv_caches_mut()
            .fork_prefix(&tenant, &source, &requested, KvForkScope::Full)
            .expect("the fork shares the source's pages");
    }
    assert_eq!(runtime.kv_page_pool_stats().live_pages, 5);

    let signals = full_signals(&[first.clone(), second.clone()]);
    let decision = runtime
        .route_generation_instance(&request(&runtime, &first, 4), &signals)
        .unwrap();

    let cost_of = |id: &ModelInstanceId| {
        decision
            .considered
            .iter()
            .find(|c| c.instance == id.as_str())
            .and_then(|c| c.cost)
    };
    assert_eq!(cost_of(&first), Some(125));
    assert_eq!(cost_of(&second), Some(137));
    assert_eq!(decision.instance, first);
}
