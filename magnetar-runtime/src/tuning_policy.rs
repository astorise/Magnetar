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
mod tests;
