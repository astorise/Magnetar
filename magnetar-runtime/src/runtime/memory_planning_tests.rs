//! Runtime-level tests for weight residency bound to the MemoryManager.

use super::*;
use crate::affinity::{FallbackClass, ResourceAffinity};

use crate::compute::{ComputeDType, DTypeDescriptor, ShapeDescriptor, TensorDescriptor};
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationOwner, MemoryAllocationRequest, MemoryManagerConfig,
    MemoryPlacement,
};
use crate::weight_residency::{
    ClassQuotas, EvictOutcome, ResidencyClass, ResidencyError, ResidencyTier,
    WeightResidencyOptions, WeightShardId,
};
use magnetar_core::ProviderBinding;

const LIMIT: u64 = 1000;

fn new_runtime() -> Runtime {
    Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(LIMIT),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    })
}

fn shard(value: u64) -> WeightShardId {
    WeightShardId::new(value)
}

/// A dense f32 tensor of `elements` values: `4 * elements` bytes.
fn descriptor(elements: u64) -> TensorDescriptor {
    TensorDescriptor::materialized(
        ShapeDescriptor::new([elements]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    )
}

fn config(total: u64, ram: u64, vram: u64) -> WeightResidencyRuntimeConfig {
    WeightResidencyRuntimeConfig::new(
        WeightResidencyOptions::enabled(10),
        ClassQuotas::new(total, [(ResidencyClass::Weights, total)]).unwrap(),
        [
            (ResidencyTier::Ssd, 10_000),
            (ResidencyTier::Ram, ram),
            (ResidencyTier::Vram, vram),
        ],
    )
    .with_vram_provider(ProviderBinding::new("vram-provider"))
}

fn enabled(total: u64, ram: u64, vram: u64) -> Runtime {
    let mut runtime = new_runtime();
    runtime
        .enable_weight_residency(config(total, ram, vram))
        .unwrap();
    runtime
}

fn used(runtime: &Runtime) -> u64 {
    runtime.memory.pressure_snapshot().used_bytes
}

fn weights_used(runtime: &Runtime) -> u64 {
    runtime
        .weight_residency()
        .unwrap()
        .budget()
        .used(ResidencyClass::Weights)
}

#[test]
fn weight_residency_is_off_unless_enabled() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    assert!(runtime.weight_residency().is_none());
    assert_eq!(
        runtime.register_weight_shard(shard(1), &descriptor(10)),
        Err(WeightPlacementRefusal::Disabled)
    );
    assert_eq!(
        runtime.place_weight_replica(shard(1), ResidencyTier::Ram),
        Err(WeightPlacementRefusal::Disabled)
    );
    assert_eq!(runtime.memory.allocations().count(), 0);
}

#[test]
fn disabled_options_cannot_switch_residency_on() {
    let mut runtime = new_runtime();
    let disabled = WeightResidencyRuntimeConfig::new(
        WeightResidencyOptions::disabled(),
        ClassQuotas::new(LIMIT, [(ResidencyClass::Weights, LIMIT)]).unwrap(),
        [(ResidencyTier::Ram, LIMIT)],
    );
    assert_eq!(
        runtime.enable_weight_residency(disabled),
        Err(ResidencyError::Disabled)
    );
    assert!(runtime.weight_residency().is_none());
}

#[test]
fn enabling_twice_is_refused() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    assert_eq!(
        runtime.enable_weight_residency(config(LIMIT, LIMIT, LIMIT)),
        Err(ResidencyError::AlreadyEnabled)
    );
}

#[test]
fn host_tiers_larger_than_the_runtime_limit_are_refused() {
    let mut runtime = new_runtime();
    assert_eq!(
        runtime.enable_weight_residency(config(LIMIT, LIMIT + 1, LIMIT)),
        Err(ResidencyError::InvalidQuota(
            "runtime-backed tier capacity exceeds the runtime memory limit"
        ))
    );
    assert!(runtime.weight_residency().is_none());
    // SSD is artifact storage, not runtime memory, so it may exceed the limit.
    let mut runtime = new_runtime();
    runtime
        .enable_weight_residency(WeightResidencyRuntimeConfig::new(
            WeightResidencyOptions::enabled(10),
            ClassQuotas::new(LIMIT, [(ResidencyClass::Weights, LIMIT)]).unwrap(),
            [(ResidencyTier::Ssd, LIMIT * 4), (ResidencyTier::Ram, LIMIT)],
        ))
        .unwrap();
}

#[test]
fn registered_shard_size_follows_the_tensor_dtype() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(3))
        .unwrap();
    assert_eq!(
        runtime.weight_residency().unwrap().shard_bytes(shard(1)),
        Some(12)
    );
}

#[test]
fn replicas_are_charged_once_to_the_runtime_pool() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(50))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();

    assert_eq!(used(&runtime), 200);
    assert_eq!(weights_used(&runtime), 200);
    let live: Vec<_> = runtime
        .memory
        .allocations()
        .filter(|allocation| allocation.request.class == MemoryAllocationClass::ModelArtifact)
        .collect();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].request.size_bytes, 200);
}

#[test]
fn resident_weights_reduce_the_existing_runtime_admission() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(175))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();

    // 700 of 1000 bytes are resident; the shared admission sees only 300 free.
    let workspace = |bytes| {
        MemoryAllocationRequest::new(
            MemoryAllocationClass::TemporaryWorkspace,
            bytes,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::Runtime,
        )
    };
    assert!(!runtime.memory.feasibility(&workspace(400)).feasible);
    assert!(runtime.memory.feasibility(&workspace(300)).feasible);
}

#[test]
fn ssd_replicas_hold_no_runtime_memory() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(50))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ssd)
        .unwrap();

    assert_eq!(used(&runtime), 0);
    assert_eq!(runtime.memory.allocations().count(), 0);
    assert_eq!(weights_used(&runtime), 200);
}

#[test]
fn exhaustion_by_the_runtime_limit_is_reported_and_changes_nothing() {
    let mut runtime = enabled(4 * LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(200))
        .unwrap();
    runtime
        .register_weight_shard(shard(2), &descriptor(100))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();

    // 800 bytes resident; 400 more on VRAM overruns the shared 1000-byte limit,
    // and nothing is in flight that could free bytes.
    assert_eq!(
        runtime.place_weight_replica(shard(2), ResidencyTier::Vram),
        Err(WeightPlacementRefusal::Exhausted(
            WeightExhaustion::RuntimeMemory {
                requested: 400,
                used: 800,
                limit: LIMIT,
            }
        ))
    );
    assert_eq!(used(&runtime), 800);
    assert_eq!(weights_used(&runtime), 800);
}

#[test]
fn a_placement_waiting_on_a_deferred_eviction_is_awaiting_recycle() {
    let mut runtime = enabled(4 * LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(75))
        .unwrap();
    runtime
        .register_weight_shard(shard(2), &descriptor(200))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();
    let lease = runtime
        .lease_weight_shard(shard(1), &ResourceAffinity::new(FallbackClass::Transparent))
        .unwrap();
    assert_eq!(
        runtime.request_weight_eviction(shard(1)),
        Ok(EvictOutcome::Deferred)
    );
    // The leased shard still holds its 300 bytes, so 800 more on VRAM would
    // overrun the 1000-byte limit by 100 bytes that the eviction will free.
    assert_eq!(
        runtime.place_weight_replica(shard(2), ResidencyTier::Vram),
        Err(WeightPlacementRefusal::AwaitingRecycle {
            requested: 800,
            shortfall: 100,
            recyclable: 300,
        })
    );
    assert_eq!(used(&runtime), 300);

    assert_eq!(
        runtime.release_weight_lease(lease),
        Ok(Some(EvictOutcome::Evicted { freed_bytes: 300 }))
    );
    assert_eq!(used(&runtime), 0);
    runtime
        .place_weight_replica(shard(2), ResidencyTier::Vram)
        .unwrap();
    assert_eq!(used(&runtime), 800);
}

#[test]
fn a_pinned_shard_is_not_evicted_and_keeps_its_bytes() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(50))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();
    runtime
        .weight_residency
        .as_mut()
        .unwrap()
        .planner
        .pin(shard(1))
        .unwrap();

    assert_eq!(
        runtime.request_weight_eviction(shard(1)),
        Err(WeightPlacementRefusal::Planner(
            ResidencyError::ShardPinned(shard(1))
        ))
    );
    assert_eq!(used(&runtime), 200);
}

#[test]
fn a_plan_taken_before_a_later_change_is_refused() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(50))
        .unwrap();
    runtime
        .register_weight_shard(shard(2), &descriptor(10))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Ram)
        .unwrap();
    let plan = runtime.weight_residency_plan().unwrap();
    let consumer = consumer_affinity_for(&ResourceAffinity::new(FallbackClass::Transparent));
    runtime.validate_weight_plan(&plan, &consumer).unwrap();

    runtime
        .place_weight_replica(shard(2), ResidencyTier::Ssd)
        .unwrap();
    assert!(matches!(
        runtime.validate_weight_plan(&plan, &consumer),
        Err(WeightPlacementRefusal::Planner(
            ResidencyError::StalePlan { .. }
        ))
    ));
}

#[test]
fn vram_replicas_need_a_provider_binding() {
    let mut runtime = new_runtime();
    runtime
        .enable_weight_residency(WeightResidencyRuntimeConfig::new(
            WeightResidencyOptions::enabled(10),
            ClassQuotas::new(LIMIT, [(ResidencyClass::Weights, LIMIT)]).unwrap(),
            [(ResidencyTier::Vram, LIMIT)],
        ))
        .unwrap();
    runtime
        .register_weight_shard(shard(1), &descriptor(10))
        .unwrap();
    assert_eq!(
        runtime.place_weight_replica(shard(1), ResidencyTier::Vram),
        Err(WeightPlacementRefusal::Planner(
            ResidencyError::Unsupported {
                operation: "vram placement without a provider binding",
            }
        ))
    );
    assert_eq!(used(&runtime), 0);
    assert_eq!(weights_used(&runtime), 0);
}

#[test]
fn vram_leases_follow_the_consumer_affinity() {
    let mut runtime = enabled(LIMIT, LIMIT, LIMIT);
    runtime
        .register_weight_shard(shard(1), &descriptor(10))
        .unwrap();
    runtime
        .place_weight_replica(shard(1), ResidencyTier::Vram)
        .unwrap();

    let host = ResourceAffinity::new(FallbackClass::Transparent);
    assert_eq!(
        runtime.lease_weight_shard(shard(1), &host),
        Err(WeightPlacementRefusal::Planner(
            ResidencyError::NotReachable {
                shard: shard(1),
                tier: ResidencyTier::Vram,
            }
        ))
    );
    let bound = ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new("vram-provider"));
    let lease = runtime.lease_weight_shard(shard(1), &bound).unwrap();
    runtime.release_weight_lease(lease).unwrap();
}
