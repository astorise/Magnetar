//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::adapter::AdapterName;
use crate::adapter::tests::{artifact, base};
use crate::adapter::{AdapterArtifact, AdapterDigest, AdapterRevision, AdapterTrustStatus};
use crate::{AdapterError, InferenceSessionId};

fn session(name: &str) -> InferenceSessionId {
    InferenceSessionId::new(name).unwrap()
}

/// Distinct artifact per name: the digest is derived from the name because
/// `AdapterSetId` identity is digest-based.
fn adapter_named(name: &str) -> AdapterArtifact {
    let hash = name.bytes().fold(0u64, |acc, byte| {
        acc.wrapping_mul(131).wrapping_add(u64::from(byte))
    });
    let mut adapter = artifact();
    adapter.id = AdapterArtifactId::new(
        AdapterName::new(name).unwrap(),
        AdapterRevision::new("r1").unwrap(),
        AdapterDigest::parse(format!("sha256:{hash:064x}")).unwrap(),
    );
    adapter
}

fn pool(max_slots: usize, budget: Option<u64>) -> AdapterSlotPool {
    AdapterSlotPool::new(
        GenerationModelReference::LoadedModelContext("qwen-loaded".into()),
        base(),
        AdapterSlotPoolConfig {
            max_slots,
            adapter_byte_budget: budget,
        },
    )
    .unwrap()
}

#[test]
fn zero_slots_and_zero_budget_are_rejected() {
    let model = GenerationModelReference::LoadedModelContext("qwen-loaded".into());
    assert!(matches!(
        AdapterSlotPool::new(
            model.clone(),
            base(),
            AdapterSlotPoolConfig {
                max_slots: 0,
                adapter_byte_budget: None,
            },
        ),
        Err(AdapterSlotError::InvalidConfig { .. })
    ));
    assert!(matches!(
        AdapterSlotPool::new(
            model,
            base(),
            AdapterSlotPoolConfig {
                max_slots: 2,
                adapter_byte_budget: Some(0),
            },
        ),
        Err(AdapterSlotError::InvalidConfig { .. })
    ));
}

#[test]
fn identical_adapter_is_shared_across_sessions_and_counted_once() {
    let mut pool = pool(4, None);
    let adapter = adapter_named("support-lora");

    let first = pool.attach(&adapter, 1_000, &session("s1")).unwrap();
    let second = pool.attach(&adapter, 1_000, &session("s2")).unwrap();

    assert_ne!(first.id, second.id);
    assert_eq!(first.adapter_set, second.adapter_set);
    assert_eq!(pool.resident_count(), 1);
    assert_eq!(pool.resident_bytes(), 1_000);
    assert_eq!(pool.leases_on(&adapter.id), 2);
}

#[test]
fn distinct_adapters_have_distinct_cache_identities() {
    let mut pool = pool(4, None);
    let left = adapter_named("tenant-a");
    let right = adapter_named("tenant-b");

    let lease_a = pool.attach(&left, 10, &session("s1")).unwrap();
    let lease_b = pool.attach(&right, 10, &session("s2")).unwrap();

    assert_ne!(lease_a.adapter_set, lease_b.adapter_set);
    let compat_a = pool.cache_compatibility(&lease_a, AdapterMergePolicy::Overlay);
    let compat_b = pool.cache_compatibility(&lease_b, AdapterMergePolicy::Overlay);
    assert_eq!(
        compat_a.validate_reuse(&compat_b),
        Err(AdapterError::KvCacheIncompatible)
    );
    assert_eq!(compat_a.validate_reuse(&compat_a.clone()), Ok(()));
}

#[test]
fn incompatible_base_model_is_rejected_before_any_slot_is_used() {
    let mut pool = pool(2, None);
    let mut adapter = adapter_named("support-lora");
    adapter.base_model.model_revision = crate::ModelRevision::new("v2").unwrap();

    assert_eq!(
        pool.attach(&adapter, 10, &session("s1")),
        Err(AdapterSlotError::Adapter(
            AdapterError::BaseModelIncompatible
        ))
    );
    assert_eq!(pool.resident_count(), 0);
    assert_eq!(pool.active_lease_count(), 0);
}

#[test]
fn untrusted_adapter_is_rejected() {
    let mut pool = pool(2, None);
    let mut adapter = adapter_named("support-lora");
    adapter.trust = AdapterTrustStatus::Untrusted;

    assert_eq!(
        pool.attach(&adapter, 10, &session("s1")),
        Err(AdapterSlotError::Adapter(
            AdapterError::AdapterArtifactUntrusted
        ))
    );
    assert_eq!(pool.resident_count(), 0);
}

#[test]
fn session_cannot_compose_two_different_adapters() {
    let mut pool = pool(4, None);
    let first = adapter_named("first");
    let second = adapter_named("second");
    let s1 = session("s1");

    pool.attach(&first, 10, &s1).unwrap();

    assert_eq!(
        pool.attach(&second, 10, &s1),
        Err(AdapterSlotError::Adapter(
            AdapterError::MultipleAdaptersUnsupported
        ))
    );
    assert!(!pool.is_resident(&second.id));
    assert_eq!(pool.resident_count(), 1);
}

#[test]
fn bounded_slots_never_evict_adapters_with_active_leases() {
    let mut pool = pool(1, None);
    let first = adapter_named("first");
    let second = adapter_named("second");

    let lease = pool.attach(&first, 10, &session("s1")).unwrap();
    assert_eq!(
        pool.attach(&second, 10, &session("s2")),
        Err(AdapterSlotError::SlotsExhausted { max_slots: 1 })
    );
    assert!(pool.is_resident(&first.id));

    pool.release(lease.id).unwrap();
    pool.attach(&second, 10, &session("s2")).unwrap();
    assert!(!pool.is_resident(&first.id));
    assert!(pool.is_resident(&second.id));
}

#[test]
fn idle_least_recently_used_adapter_is_evicted_for_byte_budget() {
    let mut pool = pool(4, Some(100));
    let a = adapter_named("a");
    let b = adapter_named("b");
    let c = adapter_named("c");

    let lease_a = pool.attach(&a, 60, &session("s1")).unwrap();
    pool.release(lease_a.id).unwrap();
    let lease_b = pool.attach(&b, 30, &session("s2")).unwrap();
    pool.release(lease_b.id).unwrap();

    // Placing `c` (60) needs 60 + 30 + ... <= 100, so the LRU idle adapter `a` goes.
    pool.attach(&c, 60, &session("s3")).unwrap();
    assert!(!pool.is_resident(&a.id));
    assert!(pool.is_resident(&b.id));
    assert!(pool.resident_bytes() <= 100);
}

#[test]
fn adapter_larger_than_byte_budget_is_rejected_without_eviction() {
    let mut pool = pool(4, Some(100));
    let small = adapter_named("small");
    let huge = adapter_named("huge");

    pool.attach(&small, 40, &session("s1")).unwrap();

    assert_eq!(
        pool.attach(&huge, 200, &session("s2")),
        Err(AdapterSlotError::ByteBudgetExceeded {
            required: 200,
            budget: 100,
        })
    );
    assert!(pool.is_resident(&small.id));
}

#[test]
fn adapter_change_is_rejected_during_active_work_and_applied_at_safe_boundary() {
    let mut pool = pool(2, None);
    let adapter = adapter_named("support-lora");
    let lease = pool.attach(&adapter, 10, &session("s1")).unwrap();

    assert_eq!(
        pool.retire(&adapter.id),
        Err(AdapterSlotError::SlotBusy {
            adapter: adapter.id.clone(),
            active_leases: 1,
        })
    );
    assert!(pool.is_resident(&adapter.id));

    // In-flight work keeps the lease until it completes.
    pool.release(lease.id).unwrap();
    let invalidation = pool.retire(&adapter.id).unwrap();
    assert_eq!(invalidation.adapter_set, lease.adapter_set);
    assert!(!pool.is_resident(&adapter.id));
    assert_eq!(pool.resident_bytes(), 0);
}

#[test]
fn released_or_unknown_lease_cannot_be_released_twice() {
    let mut pool = pool(2, None);
    let adapter = adapter_named("support-lora");
    let lease = pool.attach(&adapter, 10, &session("s1")).unwrap();

    pool.release(lease.id).unwrap();
    assert_eq!(
        pool.release(lease.id),
        Err(AdapterSlotError::UnknownLease(lease.id))
    );
    assert_eq!(
        pool.retire(&adapter_named("never-loaded").id),
        Err(AdapterSlotError::NotResident(
            adapter_named("never-loaded").id
        ))
    );
}
