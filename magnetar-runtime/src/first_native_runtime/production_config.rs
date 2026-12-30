//! The Runtime configuration the production loaders build their Runtime with
//! (`govern-provider-tuning-and-host-memory`, design P8).
//!
//! The production entry points build their own `Runtime`, so an embedder
//! (`magnetar-cli`, a server) has no Runtime to configure. It declares the
//! configuration once for the process with [`set_production_runtime_config`],
//! as it pushes the Qwen Component with `register_qwen_component_artifact`.
//! Every production load that starts afterwards builds its `Runtime` with it, so
//! the tuning policy reaches the load: the values each Provider declares
//! (`TuningPolicy::provider_values`) and the node share of the pinned host
//! memory quota (`TuningPolicy::host_memory`). With nothing declared the
//! Runtime gets [`RuntimeConfig::default`], which is what it got before.

use std::sync::Mutex;

use crate::RuntimeConfig;

/// One process's production configuration: none until an embedder declares
/// one. A struct of its own so that its tests use their own slot instead of the
/// process's, which concurrent production loads in the same test binary read.
pub(super) struct ProductionConfigSlot(Mutex<Option<RuntimeConfig>>);

impl ProductionConfigSlot {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(super) fn set(&self, config: Option<RuntimeConfig>) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = config;
    }

    /// The declared configuration, or the default when none is declared.
    pub(super) fn get(&self) -> RuntimeConfig {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or_default()
    }
}

static PRODUCTION_RUNTIME_CONFIG: ProductionConfigSlot = ProductionConfigSlot::new();

/// Declares the Runtime configuration that every production load starting
/// after this call builds its Runtime with; `None` gives the default back.
/// A load already under way keeps the configuration it started with. The
/// configuration's tuning values are checked at load, not here: a value a
/// Provider does not declare, or one outside its bounds, stops that load with
/// an error naming the value and its source.
pub fn set_production_runtime_config(config: Option<RuntimeConfig>) {
    PRODUCTION_RUNTIME_CONFIG.set(config);
}

/// The configuration a production load builds its Runtime with now.
pub(super) fn production_runtime_config() -> RuntimeConfig {
    #[cfg(test)]
    if let Some(config) = THREAD_CONFIG.with_borrow(Clone::clone) {
        return config;
    }
    PRODUCTION_RUNTIME_CONFIG.get()
}

#[cfg(test)]
thread_local! {
    static THREAD_CONFIG: std::cell::RefCell<Option<RuntimeConfig>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `load` with `config` for the production loads of this thread alone:
/// the tests of one binary share the process's slot.
#[cfg(test)]
pub(super) fn with_production_runtime_config<T>(
    config: RuntimeConfig,
    load: impl FnOnce() -> T,
) -> T {
    THREAD_CONFIG.set(Some(config));
    let loaded = load();
    THREAD_CONFIG.set(None);
    loaded
}

#[cfg(test)]
mod tests;
