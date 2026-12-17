//! Early refusal of a prefill that cannot fit (`govern-provider-tuning-and-host-memory`
//! task group B, owner decision H1, and the 90 % rule of A3).
//!
//! Before the first prefill, the Runtime asks each Device for its free memory
//! ([`magnetar_provider_api::Provider::free_memory_bytes`]) and bounds the peak
//! of the prefill's working set on that Device from below. A request is refused
//! only when that lower bound is already above 90 % of the free memory, so a
//! refusal never rests on an estimate that could be too high. A Device whose
//! free memory is unknown is never refused.
//!
//! The lower bound used here is the residual stream: one `rows x hidden_size`
//! f32 block must be resident for the first layer to run, whatever the
//! attention or the expert routing needs on top. Nothing smaller can be a
//! valid peak, so the bound is sound.
//!
//! The check is pure. The caller supplies the free-memory answers, so the same
//! code runs on the Reference CPU, on a test Provider and on a Device.

use crate::kernel_execution_plan::PreparedExecutionPlan;
use crate::runtime::Runtime;
use crate::tuning_policy::PREFILL_FREE_MEMORY_BUDGET_PERCENT;
use magnetar_core::DeviceId;
use std::collections::BTreeMap;
use std::fmt;

/// Bytes of one f32 activation element, the dtype of the residual stream
/// in the Runtime's host tensors.
pub const RESIDUAL_ELEMENT_BYTES: u64 = 4;

/// A lower bound on what one prefill pass needs on one Device.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefillDeviceDemand {
    pub device: DeviceId,
    pub lower_bound_bytes: u64,
}

/// The lower bound of a pass of `rows` rows of width `hidden_size`. Saturates
/// rather than wrapping, so an absurd shape is refused, not admitted.
pub fn residual_stream_lower_bound(rows: u64, hidden_size: u64) -> u64 {
    rows.saturating_mul(hidden_size)
        .saturating_mul(RESIDUAL_ELEMENT_BYTES)
}

/// A prefill the free memory of a Device cannot hold. Its message names the
/// Device and the shortfall.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefillRefusal {
    pub device: DeviceId,
    pub required_lower_bound_bytes: u64,
    pub free_bytes: u64,
}

impl PrefillRefusal {
    /// The budget the lower bound was compared with: 90 % of the free memory,
    /// rounded down (the bound is compared exactly, see [`admit_prefill`]).
    pub fn budget_bytes(&self) -> u64 {
        budget_of(self.free_bytes)
    }

    /// Bytes by which the lower bound exceeds the budget.
    pub fn shortfall_bytes(&self) -> u64 {
        self.required_lower_bound_bytes
            .saturating_sub(self.budget_bytes())
    }
}

impl fmt::Display for PrefillRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "prefill refused before its first layer: device {} needs at least {} bytes, \
             its budget is {} bytes ({}% of {} free), shortfall {} bytes",
            self.device,
            self.required_lower_bound_bytes,
            self.budget_bytes(),
            PREFILL_FREE_MEMORY_BUDGET_PERCENT,
            self.free_bytes,
            self.shortfall_bytes(),
        )
    }
}

impl std::error::Error for PrefillRefusal {}

fn budget_of(free_bytes: u64) -> u64 {
    // u128 keeps the product exact; the result is at most `free_bytes`.
    ((free_bytes as u128 * PREFILL_FREE_MEMORY_BUDGET_PERCENT as u128) / 100) as u64
}

/// Decides whether the demands fit the free memory of their Devices.
///
/// With `enabled == false` nothing is queried and nothing is refused. Otherwise
/// a demand is refused when `lower_bound * 100 > free * 90`, compared exactly.
/// A Device for which `free_bytes` returns `None` is skipped, never refused.
/// The first refusal in `demands` order is returned.
pub fn admit_prefill(
    enabled: bool,
    free_bytes: impl Fn(&DeviceId) -> Option<u64>,
    demands: &[PrefillDeviceDemand],
) -> Result<(), PrefillRefusal> {
    if !enabled {
        return Ok(());
    }
    for demand in demands {
        let Some(free) = free_bytes(&demand.device) else {
            continue;
        };
        let lower = demand.lower_bound_bytes as u128 * 100;
        let budget = free as u128 * PREFILL_FREE_MEMORY_BUDGET_PERCENT as u128;
        if lower > budget {
            return Err(PrefillRefusal {
                device: demand.device.clone(),
                required_lower_bound_bytes: demand.lower_bound_bytes,
                free_bytes: free,
            });
        }
    }
    Ok(())
}

/// The check the prefill path runs before its first layer: it bounds a pass of
/// `rows` rows of `hidden_size` from below, asks the Provider that executes
/// `plan` for the free memory of the Devices the plan's nodes name, and admits
/// or refuses.
///
/// With the policy off (the default) it returns at once and queries nothing.
/// The executing Provider is the one the plan binds, as the execution path
/// resolves it (its first node binding); only the Devices of the plan are
/// consulted, so a Device the plan does not use cannot refuse the pass. A Device
/// that reports no free memory, or a plan that names no Device, is skipped: a
/// refusal never rests on an unknown answer.
pub(crate) fn admit_runtime_prefill(
    runtime: &Runtime,
    plan: &PreparedExecutionPlan,
    rows: u64,
    hidden_size: u64,
) -> Result<(), PrefillRefusal> {
    if !runtime.runtime_config().tuning.early_prefill_refusal {
        return Ok(());
    }
    let Some(executing) = plan.node_bindings.first() else {
        return Ok(());
    };
    let Some(provider) = runtime.providers().provider(executing.provider.as_str()) else {
        return Ok(());
    };
    let mut free: BTreeMap<DeviceId, u64> = BTreeMap::new();
    for binding in &plan.node_bindings {
        let Some(device) = binding.device.as_ref() else {
            continue;
        };
        let id = device.id().clone();
        if let Some(bytes) = provider.free_memory_bytes(&id) {
            free.insert(id, bytes);
        }
    }
    let lower_bound_bytes = residual_stream_lower_bound(rows, hidden_size);
    let demands: Vec<PrefillDeviceDemand> = free
        .keys()
        .map(|device| PrefillDeviceDemand {
            device: device.clone(),
            lower_bound_bytes,
        })
        .collect();
    admit_prefill(true, |device| free.get(device).copied(), &demands)
}

#[cfg(test)]
mod tests;
