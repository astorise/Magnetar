
use super::*;

fn device(name: &str) -> DeviceId {
    DeviceId::new(name)
}

fn quota(bound: Option<u64>, shares: &[(&str, u64)]) -> HostMemoryQuota {
    HostMemoryQuota::new(
        bound,
        shares
            .iter()
            .map(|(name, bytes)| (device(name), *bytes))
            .collect(),
    )
    .expect("valid quota")
}

#[test]
fn unbounded_quota_admits_any_reservation() {
    let mut ledger = HostMemoryLedger::default();
    ledger
        .reserve(&device("gpu0"), "tier", u64::MAX / 2)
        .unwrap();
    assert_eq!(ledger.pinned_on(&device("gpu0")), u64::MAX / 2);
}

#[test]
fn shares_that_exceed_the_bound_are_rejected_at_construction() {
    let error = HostMemoryQuota::new(
        Some(100),
        [(device("gpu0"), 60), (device("gpu1"), 60)]
            .into_iter()
            .collect(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        HostMemoryQuotaError::SharesExceedBound {
            sum_bytes: 120,
            bound_bytes: 100
        }
    );
    assert!(error.to_string().contains("120"));
    let single =
        HostMemoryQuota::new(Some(100), [(device("gpu0"), 101)].into_iter().collect()).unwrap_err();
    assert!(matches!(
        single,
        HostMemoryQuotaError::ShareExceedsBound { .. }
    ));
}

#[test]
fn reservation_beyond_the_device_share_is_refused_before_counting() {
    let mut ledger = HostMemoryLedger::new(quota(Some(100), &[("gpu0", 40), ("gpu1", 40)]));
    ledger.reserve(&device("gpu0"), "host tier", 30).unwrap();
    let refused = ledger
        .reserve(&device("gpu0"), "host tier", 20)
        .unwrap_err();
    assert_eq!(refused.limit, "device share");
    assert_eq!(refused.remaining_bytes, 10);
    // The refusal counted nothing.
    assert_eq!(ledger.pinned_on(&device("gpu0")), 30);
    assert_eq!(ledger.pinned_total(), 30);
}

#[test]
fn reservations_on_two_devices_cannot_exceed_the_provider_bound() {
    // Two Devices with no share of their own: only the bound limits them.
    let mut ledger = HostMemoryLedger::new(quota(Some(24), &[]));
    ledger.reserve(&device("gpu0"), "host tier", 12).unwrap();
    ledger.reserve(&device("gpu1"), "host tier", 12).unwrap();
    let refused = ledger
        .reserve(&device("gpu1"), "host signal", 1)
        .unwrap_err();
    assert_eq!(refused.limit, "provider bound");
    assert_eq!(refused.remaining_bytes, 0);
    assert!(refused.to_string().contains("host signal"));
    assert_eq!(ledger.pinned_total(), 24);
}

#[test]
fn release_returns_bytes_and_clamps_at_zero() {
    let mut ledger = HostMemoryLedger::new(quota(Some(10), &[]));
    ledger.reserve(&device("gpu0"), "ring", 8).unwrap();
    ledger.release(&device("gpu0"), 100);
    assert_eq!(ledger.pinned_total(), 0);
    ledger.reserve(&device("gpu0"), "ring", 10).unwrap();
}
