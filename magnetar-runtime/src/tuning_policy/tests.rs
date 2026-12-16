
use super::*;

fn gpus(count: usize) -> Vec<DeviceId> {
    (0..count)
        .map(|i| DeviceId::new(format!("gpu{i}")))
        .collect()
}

#[test]
fn default_policy_is_unbounded_and_refuses_nothing_early() {
    let policy = TuningPolicy::default();
    assert!(!policy.early_prefill_refusal);
    let quota = policy.host_memory_quota("cuda", 0, &gpus(2)).unwrap();
    assert_eq!(quota.bound(), None);
    assert_eq!(quota.share(&DeviceId::new("gpu0")), None);
}

#[test]
fn bounded_provider_splits_the_bound_equally_between_devices() {
    let policy = TuningPolicy::default();
    let quota = policy.host_memory_quota("cuda", 24, &gpus(2)).unwrap();
    assert_eq!(quota.bound(), Some(24));
    assert_eq!(quota.share(&DeviceId::new("gpu0")), Some(12));
    assert_eq!(quota.share(&DeviceId::new("gpu1")), Some(12));
}

#[test]
fn a_declared_provider_bound_overrides_the_node_bound() {
    let mut policy = TuningPolicy::default();
    policy.host_memory.provider_bounds.insert("cuda".into(), 8);
    let quota = policy.host_memory_quota("cuda", 24, &gpus(1)).unwrap();
    assert_eq!(quota.bound(), Some(8));
    // Another Provider keeps the node bound.
    let other = policy.host_memory_quota("other", 24, &gpus(1)).unwrap();
    assert_eq!(other.bound(), Some(24));
}

#[test]
fn declared_shares_that_exceed_the_bound_are_rejected_before_any_allocation() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu0"), 16);
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu1"), 16);
    let error = policy.host_memory_quota("cuda", 24, &gpus(2)).unwrap_err();
    let TuningPolicyError::Quota(HostMemoryQuotaError::SharesExceedBound {
        sum_bytes,
        bound_bytes,
    }) = error
    else {
        panic!("expected a sum error, got {error:?}");
    };
    assert_eq!((sum_bytes, bound_bytes), (32, 24));
}

#[test]
fn a_share_for_an_unknown_device_is_rejected_naming_it() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu7"), 4);
    let error = policy.host_memory_quota("cuda", 24, &gpus(2)).unwrap_err();
    assert!(error.to_string().contains("gpu7"));
    assert!(matches!(error, TuningPolicyError::UnknownDevice { .. }));
}

#[test]
fn two_devices_asking_for_the_round_32_tiers_are_cut_to_shares_inside_the_bound() {
    // Round 32: two tiers of 12 GiB in a 24 GiB container. Shares of the
    // one bound sum to the bound, so the second tier cannot exceed it.
    let gib = 1u64 << 30;
    let policy = TuningPolicy::default();
    let quota = policy
        .host_memory_quota("cuda", 24 * gib, &gpus(2))
        .unwrap();
    let total: u64 = quota.shares().map(|(_, bytes)| bytes).sum();
    assert!(total <= 24 * gib);
}
