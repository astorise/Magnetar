//! The typed tuning policy the Runtime owns (`govern-provider-tuning-and-host-memory`,
//! owner decisions F9, F10 and D9).
//!
//! A [`TuningPolicy`] is a field of [`crate::RuntimeConfig`]. It declares the
//! values that set a memory budget or a performance budget. Diagnostics are not
//! part of it: they stay environment switches (F10). With the default policy
//! every value is what it was before the policy existed, so introducing it
//! changes no default (proposal, "No default changes").
//!
//! The host-memory part hands each Provider a [`HostMemoryQuota`]: a bound for
//! the Provider and a share for each of its Devices. The bound of a Provider is
//! `provider_bounds[name]` when declared, else the node bound
//! `RuntimeConfig::memory.max_pinned_host_bytes`; zero means unbounded, as that
//! field always did. A share declared in `device_shares` is used as given; a
//! Device without one gets an equal part of a bounded Provider's bound.

use magnetar_core::DeviceId;
use magnetar_provider_api::{HostMemoryQuota, HostMemoryQuotaError};
use std::collections::BTreeMap;
use std::fmt;

/// Share of the free Device memory that one prefill's working set may take
/// (owner decision A3, "Memory": the other 10 % stays reserved).
pub const PREFILL_FREE_MEMORY_BUDGET_PERCENT: u64 = 90;

/// The typed tuning policy of a Runtime.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TuningPolicy {
    /// The pinned host memory budget, per Provider and per Device.
    pub host_memory: HostMemoryPolicy,
    /// Refuse a prefill that cannot fit before its first layer runs (owner
    /// decision H1). Off by default: with `false` no free-memory query is made
    /// and the prefill path is unchanged.
    pub early_prefill_refusal: bool,
}

/// The declared host-memory budget.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HostMemoryPolicy {
    /// Bound on one Provider's pinned host bytes, overriding the node bound for
    /// that Provider. Zero means unbounded.
    pub provider_bounds: BTreeMap<String, u64>,
    /// Explicit share of one Device's pinned host bytes.
    pub device_shares: BTreeMap<DeviceId, u64>,
}

/// A tuning policy that cannot be applied. Raised at load, before any
/// allocation, naming the offending value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuningPolicyError {
    /// A declared share is for a Device the Provider does not have.
    UnknownDevice { device: DeviceId, provider: String },
    /// The quota the declared values make does not fit its bound.
    Quota(HostMemoryQuotaError),
}

impl fmt::Display for TuningPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownDevice { device, provider } => write!(
                f,
                "host memory share declared for device {device}, which provider '{provider}' does not expose"
            ),
            Self::Quota(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for TuningPolicyError {}

impl From<HostMemoryQuotaError> for TuningPolicyError {
    fn from(error: HostMemoryQuotaError) -> Self {
        Self::Quota(error)
    }
}

impl TuningPolicy {
    /// The quota handed to `provider`, which exposes `devices`, under a node
    /// bound of `node_bound` bytes (`RuntimeConfig::memory.max_pinned_host_bytes`).
    pub fn host_memory_quota(
        &self,
        provider: &str,
        node_bound: u64,
        devices: &[DeviceId],
    ) -> Result<HostMemoryQuota, TuningPolicyError> {
        let bound = self
            .host_memory
            .provider_bounds
            .get(provider)
            .copied()
            .unwrap_or(node_bound);
        for device in self.host_memory.device_shares.keys() {
            if !devices.contains(device) {
                return Err(TuningPolicyError::UnknownDevice {
                    device: device.clone(),
                    provider: provider.to_owned(),
                });
            }
        }
        if bound == 0 {
            // Unbounded, as `max_pinned_host_bytes` has always meant. An
            // explicit share with no bound is still a declared limit.
            let shares = self.host_memory.device_shares.clone();
            return Ok(HostMemoryQuota::new(None, shares)?);
        }
        let mut shares = self.host_memory.device_shares.clone();
        if !devices.is_empty() {
            let equal = bound / devices.len() as u64;
            for device in devices {
                shares.entry(device.clone()).or_insert(equal);
            }
        }
        Ok(HostMemoryQuota::new(Some(bound), shares)?)
    }
}

#[cfg(test)]
mod tests {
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
}
