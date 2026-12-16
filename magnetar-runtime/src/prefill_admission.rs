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

/// The check the prefill path runs before its first layer: it gathers the free
/// memory every registered Provider reports for its Devices, bounds a pass of
/// `rows` rows of `hidden_size` from below, and admits or refuses.
///
/// With the policy off (the default) it returns at once and queries nothing.
/// Several Providers are consulted, since the step does not yet carry the
/// placement; a Device that reports no free memory is skipped, so a Provider
/// that does not implement the query can never cause a refusal.
pub(crate) fn admit_runtime_prefill(
    runtime: &Runtime,
    rows: u64,
    hidden_size: u64,
) -> Result<(), PrefillRefusal> {
    if !runtime.runtime_config().tuning.early_prefill_refusal {
        return Ok(());
    }
    let mut free: BTreeMap<DeviceId, u64> = BTreeMap::new();
    for name in runtime.providers().provider_names() {
        let Some(provider) = runtime.providers().provider(name) else {
            continue;
        };
        for device in provider.devices() {
            let id = device.id().clone();
            if let Some(bytes) = provider.free_memory_bytes(&id) {
                free.insert(id, bytes);
            }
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
mod tests {
    use super::*;

    fn dev(name: &str) -> DeviceId {
        DeviceId::new(name)
    }

    fn demand(name: &str, bytes: u64) -> PrefillDeviceDemand {
        PrefillDeviceDemand {
            device: dev(name),
            lower_bound_bytes: bytes,
        }
    }

    #[test]
    fn disabled_admission_queries_nothing_and_refuses_nothing() {
        let asked = std::cell::Cell::new(false);
        let result = admit_prefill(
            false,
            |_| {
                asked.set(true);
                Some(0)
            },
            &[demand("gpu0", 1 << 40)],
        );
        assert!(result.is_ok());
        assert!(!asked.get(), "a disabled check must not query the Device");
    }

    #[test]
    fn unknown_free_memory_is_never_a_refusal() {
        let result = admit_prefill(true, |_| None, &[demand("gpu0", u64::MAX)]);
        assert!(result.is_ok());
    }

    #[test]
    fn a_bound_within_the_budget_is_admitted() {
        // free 1000, budget 900: a bound of 900 is exactly on the line.
        let result = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 900)]);
        assert!(result.is_ok());
    }

    #[test]
    fn a_bound_above_the_budget_is_refused_with_the_shortfall_named() {
        let refusal = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 901)]).unwrap_err();
        assert_eq!(refusal.device, dev("gpu0"));
        assert_eq!(refusal.budget_bytes(), 900);
        assert_eq!(refusal.shortfall_bytes(), 1);
        let text = refusal.to_string();
        assert!(text.contains("before its first layer"), "{text}");
        assert!(text.contains("shortfall 1 bytes"), "{text}");
    }

    #[test]
    fn a_bound_that_exceeds_free_memory_is_refused_even_when_free_is_tiny() {
        // The lower bound alone is above what the Device has: the strictest
        // case of the rule, reached without any estimate of attention.
        let refusal = admit_prefill(true, |_| Some(176 << 20), &[demand("gpu1", 1 << 30)]);
        assert!(refusal.is_err());
    }

    #[test]
    fn only_the_device_that_cannot_hold_its_demand_is_named() {
        let answers = |device: &DeviceId| match device.as_str() {
            "gpu0" => Some(10_000),
            "gpu1" => Some(100),
            _ => None,
        };
        let refusal = admit_prefill(
            true,
            answers,
            &[
                demand("gpu0", 1_000),
                demand("gpu1", 1_000),
                demand("gpu2", u64::MAX),
            ],
        )
        .unwrap_err();
        assert_eq!(refusal.device, dev("gpu1"));
    }

    #[test]
    fn residual_stream_bound_scales_with_rows_and_saturates() {
        assert_eq!(residual_stream_lower_bound(16_384, 2048), 16_384 * 2048 * 4);
        assert_eq!(residual_stream_lower_bound(u64::MAX, 2), u64::MAX);
    }

    #[test]
    fn budget_comparison_is_exact_for_large_values() {
        let free = u64::MAX;
        let budget = budget_of(free);
        assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget)]).is_ok());
        assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget + 1)]).is_err());
    }
}
