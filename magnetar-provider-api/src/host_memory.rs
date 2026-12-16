//! Pinned host memory quota handed by the Runtime to a Provider
//! (`govern-provider-tuning-and-host-memory`, owner decisions D9 and F8).
//!
//! The Runtime owns the host-memory budget: it computes a [`HostMemoryQuota`]
//! for one Provider (a bound for the Provider, and a share for each of its
//! Devices) and hands it over before any page-locked allocation. The Provider
//! owns the mechanism: it allocates, pins and reports, and it checks every
//! request against a [`HostMemoryLedger`] *before* it allocates, so a request
//! beyond the quota is refused with the exhausted class named rather than left
//! to the kernel's out-of-memory killer.
//!
//! An unbounded quota (`bound` and every share absent) is the default. A
//! Provider that pins nothing ignores the quota.

use crate::DeviceId;
use std::collections::BTreeMap;
use std::fmt;

/// The shares of one Provider's pinned host memory.
///
/// `bound` is the Provider's total; `None` means unbounded. Each share is a
/// Device's part of the bound; a Device without a share is limited only by the
/// bound. Construction validates that no share exceeds the bound and that the
/// shares together fit inside it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostMemoryQuota {
    bound: Option<u64>,
    shares: BTreeMap<DeviceId, u64>,
}

/// A quota that does not fit its own bound. Raised at load, before any
/// allocation, and naming the offending figures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HostMemoryQuotaError {
    /// One Device's share is larger than the Provider's bound.
    ShareExceedsBound {
        device: DeviceId,
        share_bytes: u64,
        bound_bytes: u64,
    },
    /// The shares of the Devices sum to more than the Provider's bound.
    SharesExceedBound { sum_bytes: u64, bound_bytes: u64 },
}

impl fmt::Display for HostMemoryQuotaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShareExceedsBound {
                device,
                share_bytes,
                bound_bytes,
            } => write!(
                f,
                "pinned host memory share of device {device} is {share_bytes} bytes, above the provider bound of {bound_bytes} bytes"
            ),
            Self::SharesExceedBound {
                sum_bytes,
                bound_bytes,
            } => write!(
                f,
                "pinned host memory shares sum to {sum_bytes} bytes, above the provider bound of {bound_bytes} bytes"
            ),
        }
    }
}

impl std::error::Error for HostMemoryQuotaError {}

impl HostMemoryQuota {
    /// The quota that limits nothing.
    pub fn unbounded() -> Self {
        Self {
            bound: None,
            shares: BTreeMap::new(),
        }
    }

    /// A validated quota. Every share must fit the bound, and the shares
    /// together must fit it too. With no bound, shares are accepted as given.
    pub fn new(
        bound: Option<u64>,
        shares: BTreeMap<DeviceId, u64>,
    ) -> Result<Self, HostMemoryQuotaError> {
        if let Some(bound_bytes) = bound {
            let mut sum_bytes: u64 = 0;
            for (device, share_bytes) in &shares {
                if *share_bytes > bound_bytes {
                    return Err(HostMemoryQuotaError::ShareExceedsBound {
                        device: device.clone(),
                        share_bytes: *share_bytes,
                        bound_bytes,
                    });
                }
                sum_bytes = sum_bytes.saturating_add(*share_bytes);
            }
            if sum_bytes > bound_bytes {
                return Err(HostMemoryQuotaError::SharesExceedBound {
                    sum_bytes,
                    bound_bytes,
                });
            }
        }
        Ok(Self { bound, shares })
    }

    /// The Provider's total, or `None` when unbounded.
    pub fn bound(&self) -> Option<u64> {
        self.bound
    }

    /// One Device's share, or `None` when that Device has no share.
    pub fn share(&self, device: &DeviceId) -> Option<u64> {
        self.shares.get(device).copied()
    }

    /// Every declared share.
    pub fn shares(&self) -> impl Iterator<Item = (&DeviceId, u64)> {
        self.shares.iter().map(|(device, bytes)| (device, *bytes))
    }
}

impl Default for HostMemoryQuota {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A request that the quota refuses. Its message names the class and the
/// figures, so a run can say what was exhausted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostMemoryExhausted {
    pub class: String,
    pub device: Option<DeviceId>,
    pub requested_bytes: u64,
    pub remaining_bytes: u64,
    pub limit: &'static str,
}

impl fmt::Display for HostMemoryExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.device {
            Some(device) => write!(
                f,
                "pinned host memory for {} on device {device} exceeds its {}: {} bytes requested, {} bytes left",
                self.class, self.limit, self.requested_bytes, self.remaining_bytes
            ),
            None => write!(
                f,
                "pinned host memory for {} exceeds its {}: {} bytes requested, {} bytes left",
                self.class, self.limit, self.requested_bytes, self.remaining_bytes
            ),
        }
    }
}

impl std::error::Error for HostMemoryExhausted {}

/// Counts a Provider's pinned bytes against its quota.
///
/// A Provider calls [`HostMemoryLedger::reserve`] before it page-locks memory;
/// a refused reservation changes nothing, so the caller can shrink an optional
/// allocation and retry. [`HostMemoryLedger::release`] returns bytes when the
/// memory is unpinned.
#[derive(Clone, Debug, Default)]
pub struct HostMemoryLedger {
    quota: HostMemoryQuota,
    pinned: BTreeMap<DeviceId, u64>,
    pinned_total: u64,
}

impl HostMemoryLedger {
    pub fn new(quota: HostMemoryQuota) -> Self {
        Self {
            quota,
            pinned: BTreeMap::new(),
            pinned_total: 0,
        }
    }

    pub fn quota(&self) -> &HostMemoryQuota {
        &self.quota
    }

    /// Bytes pinned on one Device through this ledger.
    pub fn pinned_on(&self, device: &DeviceId) -> u64 {
        self.pinned.get(device).copied().unwrap_or(0)
    }

    /// Bytes pinned through this ledger, all Devices together.
    pub fn pinned_total(&self) -> u64 {
        self.pinned_total
    }

    /// Reserves `bytes` on `device` for `class`, or refuses without counting.
    /// The Device's share is checked first, then the Provider's bound.
    pub fn reserve(
        &mut self,
        device: &DeviceId,
        class: &str,
        bytes: u64,
    ) -> Result<(), HostMemoryExhausted> {
        if let Some(share) = self.quota.share(device) {
            let used = self.pinned_on(device);
            let remaining = share.saturating_sub(used);
            if bytes > remaining {
                return Err(HostMemoryExhausted {
                    class: class.to_owned(),
                    device: Some(device.clone()),
                    requested_bytes: bytes,
                    remaining_bytes: remaining,
                    limit: "device share",
                });
            }
        }
        if let Some(bound) = self.quota.bound() {
            let remaining = bound.saturating_sub(self.pinned_total);
            if bytes > remaining {
                return Err(HostMemoryExhausted {
                    class: class.to_owned(),
                    device: Some(device.clone()),
                    requested_bytes: bytes,
                    remaining_bytes: remaining,
                    limit: "provider bound",
                });
            }
        }
        *self.pinned.entry(device.clone()).or_insert(0) += bytes;
        self.pinned_total = self.pinned_total.saturating_add(bytes);
        Ok(())
    }

    /// Returns `bytes` pinned on `device`. Releasing more than was reserved
    /// clamps at zero rather than underflowing.
    pub fn release(&mut self, device: &DeviceId, bytes: u64) {
        let entry = self.pinned.entry(device.clone()).or_insert(0);
        let freed = bytes.min(*entry);
        *entry -= freed;
        self.pinned_total = self.pinned_total.saturating_sub(freed);
    }
}

#[cfg(test)]
mod tests {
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
        let single = HostMemoryQuota::new(Some(100), [(device("gpu0"), 101)].into_iter().collect())
            .unwrap_err();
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
}
