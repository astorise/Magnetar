//! What a Device is, for evidence measured on it
//! (`serve-kernel-bundles-and-swap-generations` 3.1).

use std::collections::BTreeSet;

/// The device part of a hardware target.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DeviceTarget {
    /// An accelerator identified by its architecture, for example `sm_86`.
    Accelerator { architecture: String },
    /// A CPU identified by its model and the set of features it exposes.
    Cpu {
        model: String,
        features: BTreeSet<String>,
    },
}

/// What a Provider reads from one of its Devices
/// ([`crate::Provider::hardware_identity`]): a kernel measured on one identity
/// is not known to be faster on another.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HardwareIdentity {
    pub device: DeviceTarget,
    /// The major version of the driver, or of the runtime, the Device runs with.
    pub driver_major: u32,
}
