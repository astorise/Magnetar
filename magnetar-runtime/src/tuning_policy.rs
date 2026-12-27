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
//! Device without one gets an equal part of a bounded Provider's bound. Every
//! share, declared or equal, must hold at least [`MIN_DEVICE_SHARE_BYTES`].
//!
//! The node bound itself can be computed from the container's memory limit and
//! the host's total memory ([`node_pinned_host_bound`]). That computation reads
//! its inputs through [`HostMemoryFiles`], so tests inject the figures and no
//! real file is read.

use crate::memory::MemoryManager;
use magnetar_core::DeviceId;
use magnetar_provider_api::{
    DEFAULT_MIN_DEVICE_SHARE_BYTES, HostMemoryQuota, HostMemoryQuotaError, ProviderExecutionApi,
};
use std::collections::BTreeMap;
use std::fmt;

/// Share of the free Device memory that one prefill's working set may take
/// (owner decision A3, "Memory": the other 10 % stays reserved).
pub const PREFILL_FREE_MEMORY_BUDGET_PERCENT: u64 = 90;

/// The share of the container's memory limit that the node's pinned host
/// memory may take when nothing is declared: the 60 % that capped each host
/// tier before the policy existed (design P5). It is a value, not a claim that
/// 60 % is right.
pub const DEFAULT_NODE_SHARE_PERCENT: u32 = 60;

/// The smallest share a Device may hold by default: one page, the floor of its
/// signal words (`HostSignal` in the CUDA Provider rounds up to a page). A share
/// below it cannot hold the words a routed server needs, so loading refuses it.
/// A Provider signals its own floor through
/// `ProviderExecutionApi::min_device_host_memory_share_bytes`; this is the value
/// of that method's default.
pub const MIN_DEVICE_SHARE_BYTES: u64 = DEFAULT_MIN_DEVICE_SHARE_BYTES;

/// Cgroup v2 limit of the container, `max` when unlimited.
pub const CGROUP_V2_MEMORY_MAX: &str = "/sys/fs/cgroup/memory.max";
/// Cgroup v1 limit of the container, a very large number when unlimited.
pub const CGROUP_V1_MEMORY_LIMIT: &str = "/sys/fs/cgroup/memory/memory.limit_in_bytes";
/// The host's memory figures; `MemTotal` is in kibibytes.
pub const PROC_MEMINFO: &str = "/proc/meminfo";

/// The typed tuning policy of a Runtime.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TuningPolicy {
    /// The pinned host memory budget, per Provider and per Device.
    pub host_memory: HostMemoryPolicy,
    /// Refuse a prefill that cannot fit before its first layer runs (owner
    /// decision H1). Off by default: with `false` no free-memory query is made
    /// and the prefill path is unchanged.
    pub early_prefill_refusal: bool,
    /// Targeted disables of named optimizations
    /// (`select-kernels-from-measured-context`, task 4.1, C09; typed field per
    /// owner decision F9). Keys are the operator-facing names
    /// [`Optimization::name`] gives each optimization, values the diagnostic
    /// reasons operators declared. Empty by default: every path is what it was
    /// before the field existed. The names and reasons are validated at load
    /// ([`validate_disabled_optimizations`]) and read where the optimization
    /// acts ([`select_path_under`]): the engine's graph paths for `fusion`,
    /// the Runtime's kernel promotions for `adaptive_retuning`.
    pub disabled_optimizations: BTreeMap<String, String>,
    /// Explicit values of the tuning values Providers declare, by Provider name then value name
    /// (design P8): resolved at load before the value's environment variable and its default,
    /// and refused there when a Provider does not declare the name or the value is out of its
    /// bounds. Empty by default: every Provider reads what it read before.
    pub provider_values:
        BTreeMap<String, BTreeMap<String, magnetar_provider_api::ProviderTuningValue>>,
}

/// An optimization that an operator can disable by name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Optimization {
    /// Graph fusion.
    Fusion,
    /// Kernel promotion and rollback from measurements. Disabled, every
    /// operator's promotions are held.
    AdaptiveRetuning,
}

impl Optimization {
    pub const ALL: [Optimization; 2] = [Self::Fusion, Self::AdaptiveRetuning];

    /// The stable operator-facing name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fusion => "fusion",
            Self::AdaptiveRetuning => "adaptive_retuning",
        }
    }
}

/// Which of the two paths runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizationPath {
    Optimized,
    /// The reference path, taken when the optimization is disabled.
    Reference,
}

/// A targeted disable that cannot be applied.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DisabledOptimizationError {
    /// The name does not match any [`Optimization`].
    UnknownOptimization(String),
    EmptyReason,
}

/// The path the targeted disables `disabled` make `optimization` take, with the
/// declared reason when it is the reference one.
pub fn select_path_under(
    optimization: Optimization,
    disabled: &BTreeMap<String, String>,
) -> (OptimizationPath, Option<&str>) {
    match disabled.get(optimization.name()) {
        Some(reason) => (OptimizationPath::Reference, Some(reason.as_str())),
        None => (OptimizationPath::Optimized, None),
    }
}

/// Refuses a targeted disable of an unknown name or without a reason, so that a
/// typo stops the load instead of disabling nothing.
pub fn validate_disabled_optimizations(
    disabled: &BTreeMap<String, String>,
) -> Result<(), DisabledOptimizationError> {
    for (name, reason) in disabled {
        if !Optimization::ALL.iter().any(|known| known.name() == name) {
            return Err(DisabledOptimizationError::UnknownOptimization(name.clone()));
        }
        if reason.trim().is_empty() {
            return Err(DisabledOptimizationError::EmptyReason);
        }
    }
    Ok(())
}

impl fmt::Display for DisabledOptimizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOptimization(name) => {
                let known: Vec<&str> = Optimization::ALL.iter().map(|o| o.name()).collect();
                write!(
                    f,
                    "targeted disable of unknown optimization '{name}' (known: {})",
                    known.join(", ")
                )
            }
            Self::EmptyReason => write!(f, "targeted disable declares no reason"),
        }
    }
}

/// The declared host-memory budget.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HostMemoryPolicy {
    /// Bound on one Provider's pinned host bytes, overriding the node bound for
    /// that Provider. Zero means unbounded.
    pub provider_bounds: BTreeMap<String, u64>,
    /// Explicit share of one Device's pinned host bytes.
    pub device_shares: BTreeMap<DeviceId, u64>,
    /// The node's share of the container's memory limit, in percent (1 to 100),
    /// from which [`node_pinned_host_bound`] computes the node bound. `None`
    /// means [`DEFAULT_NODE_SHARE_PERCENT`].
    pub node_share_percent: Option<u32>,
}

/// A tuning policy that cannot be applied. Raised at load, before any
/// allocation, naming the offending value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuningPolicyError {
    /// A declared share is for a Device the Provider does not have.
    UnknownDevice { device: DeviceId, provider: String },
    /// The quota the declared values make does not fit its bound.
    Quota(HostMemoryQuotaError),
    /// A Device's share is below the floor its Provider signals (one page by default).
    ShareBelowMinimum {
        device: DeviceId,
        provider: String,
        share_bytes: u64,
        minimum_bytes: u64,
    },
}

impl fmt::Display for TuningPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownDevice { device, provider } => write!(
                f,
                "host memory share declared for device {device}, which provider '{provider}' does not expose"
            ),
            Self::Quota(error) => write!(f, "{error}"),
            Self::ShareBelowMinimum {
                device,
                provider,
                share_bytes,
                minimum_bytes,
            } => write!(
                f,
                "pinned host memory share of device {device} for provider '{provider}' is {share_bytes} bytes, below the {minimum_bytes} bytes its signal words need (rule: the provider's minimum, one page by default)"
            ),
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
        self.host_memory_quota_with_minimum(provider, node_bound, devices, MIN_DEVICE_SHARE_BYTES)
    }

    /// As [`Self::host_memory_quota`], refusing any share below `minimum_share`
    /// bytes: the floor the Provider signals through
    /// `ProviderExecutionApi::min_device_host_memory_share_bytes`.
    pub fn host_memory_quota_with_minimum(
        &self,
        provider: &str,
        node_bound: u64,
        devices: &[DeviceId],
        minimum_share: u64,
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
        let mut shares = self.host_memory.device_shares.clone();
        let quota = if bound == 0 {
            // Unbounded, as `max_pinned_host_bytes` has always meant. An
            // explicit share with no bound is still a declared limit.
            HostMemoryQuota::new(None, shares)?
        } else {
            if !devices.is_empty() {
                let equal = bound / devices.len() as u64;
                for device in devices {
                    shares.entry(device.clone()).or_insert(equal);
                }
            }
            HostMemoryQuota::new(Some(bound), shares)?
        };
        for (device, share_bytes) in quota.shares() {
            if share_bytes < minimum_share {
                return Err(TuningPolicyError::ShareBelowMinimum {
                    device: device.clone(),
                    provider: provider.to_owned(),
                    share_bytes,
                    minimum_bytes: minimum_share,
                });
            }
        }
        Ok(quota)
    }

    /// The node bound computed from `files` with this policy's declared share
    /// (see [`node_pinned_host_bound`]).
    pub fn node_pinned_bound(
        &self,
        files: &dyn HostMemoryFiles,
    ) -> Result<Option<u64>, HostMemoryBoundError> {
        node_pinned_host_bound(files, self.host_memory.node_share_percent)
    }
}

/// Reads the files the node bound is computed from. Injected, so the
/// computation is a pure function of what `read` returns.
pub trait HostMemoryFiles {
    /// The text of `path`, or `None` when the file does not exist or cannot be read.
    fn read(&self, path: &str) -> Option<String>;
}

/// Reads the real files, on a host. Not built for `wasm32`, which has none.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemHostMemoryFiles;

#[cfg(not(target_arch = "wasm32"))]
impl HostMemoryFiles for SystemHostMemoryFiles {
    fn read(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }
}

/// A node bound that cannot be computed from what was read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HostMemoryBoundError {
    /// The declared share is zero or above 100 percent.
    ShareOutOfRange { percent: u32 },
    /// A file the bound is read from does not hold the expected figure.
    Malformed { source: &'static str, text: String },
}

impl fmt::Display for HostMemoryBoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShareOutOfRange { percent } => write!(
                f,
                "node pinned host memory share must be between 1 and 100 percent, got {percent}"
            ),
            Self::Malformed { source, text } => {
                write!(f, "cannot read the memory limit from {source}: {text:?}")
            }
        }
    }
}

impl std::error::Error for HostMemoryBoundError {}

/// The node's pinned host memory bound: `declared_percent` (default
/// [`DEFAULT_NODE_SHARE_PERCENT`]) of the smaller of the container's memory
/// limit and the host's `MemTotal`.
///
/// `Ok(None)` means no figure could be read, so the bound is unbounded, as
/// `max_pinned_host_bytes` zero has always meant. A container limit of `max`
/// (cgroup v2, unlimited) is not a limit, so the host's total alone applies.
/// A share outside 1 to 100 percent is an error, whatever the files hold.
pub fn node_pinned_host_bound(
    files: &dyn HostMemoryFiles,
    declared_percent: Option<u32>,
) -> Result<Option<u64>, HostMemoryBoundError> {
    let percent = declared_percent.unwrap_or(DEFAULT_NODE_SHARE_PERCENT);
    if percent == 0 || percent > 100 {
        return Err(HostMemoryBoundError::ShareOutOfRange { percent });
    }
    let container = container_limit(files)?;
    let host = host_total(files)?;
    let Some(limit) = [container, host].into_iter().flatten().min() else {
        return Ok(None);
    };
    let bound = u128::from(limit) * u128::from(percent) / 100;
    Ok(Some(bound as u64))
}

/// The container's memory limit: cgroup v2 when present, else cgroup v1.
/// `None` when neither file exists or the v2 limit is `max`.
fn container_limit(files: &dyn HostMemoryFiles) -> Result<Option<u64>, HostMemoryBoundError> {
    for (source, path) in [
        ("cgroup v2 memory.max", CGROUP_V2_MEMORY_MAX),
        ("cgroup v1 memory.limit_in_bytes", CGROUP_V1_MEMORY_LIMIT),
    ] {
        if let Some(text) = files.read(path) {
            return parse_cgroup_limit(source, &text);
        }
    }
    Ok(None)
}

/// Parses a cgroup limit: `max` is unlimited (`None`), otherwise a byte count.
pub fn parse_cgroup_limit(
    source: &'static str,
    text: &str,
) -> Result<Option<u64>, HostMemoryBoundError> {
    let trimmed = text.trim();
    if trimmed == "max" {
        return Ok(None);
    }
    trimmed
        .parse::<u64>()
        .map(Some)
        .map_err(|_| HostMemoryBoundError::Malformed {
            source,
            text: text.trim().to_owned(),
        })
}

/// The host's total memory in bytes, from the `MemTotal` line of `/proc/meminfo`.
fn host_total(files: &dyn HostMemoryFiles) -> Result<Option<u64>, HostMemoryBoundError> {
    let Some(text) = files.read(PROC_MEMINFO) else {
        return Ok(None);
    };
    parse_mem_total(&text).map(Some)
}

/// Parses the `MemTotal` figure (kibibytes in the file) into bytes.
pub fn parse_mem_total(text: &str) -> Result<u64, HostMemoryBoundError> {
    let malformed = || HostMemoryBoundError::Malformed {
        source: PROC_MEMINFO,
        text: text
            .lines()
            .find(|line| line.starts_with("MemTotal:"))
            .unwrap_or("")
            .to_owned(),
    };
    let line = text
        .lines()
        .find(|line| line.starts_with("MemTotal:"))
        .ok_or_else(malformed)?;
    let mut fields = line.split_whitespace().skip(1);
    let kib: u64 = fields
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(malformed)?;
    if fields.next() != Some("kB") {
        return Err(malformed());
    }
    kib.checked_mul(1024).ok_or_else(malformed)
}

/// Copies a Provider's reported pinned bytes into the Runtime's memory manager,
/// replacing the previous report (`govern-provider-tuning-and-host-memory`, task
/// 2.4). The Provider's ledger stays the one count; the manager only mirrors its
/// total, so a report made twice is not counted twice.
pub fn mirror_reported_pinned_bytes(
    memory: &mut MemoryManager,
    execution: &dyn ProviderExecutionApi,
) {
    mirror_reported_pinned_bytes_total(memory, [execution.reported_pinned_host_bytes()]);
}

/// Replaces the Memory Manager's reported pinned bytes with the sum of the
/// figures the Providers report now. The sum replaces the previous total, so a
/// refresh that repeats a figure never counts it twice.
pub fn mirror_reported_pinned_bytes_total(
    memory: &mut MemoryManager,
    reported: impl IntoIterator<Item = u64>,
) {
    let total = reported.into_iter().fold(0u64, u64::saturating_add);
    memory.set_reported_pinned_bytes(total);
}

#[cfg(test)]
mod tests;
