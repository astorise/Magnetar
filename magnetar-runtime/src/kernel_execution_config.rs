//! Kernel execution permissions as deployment configuration
//! (`define-kernel-artifact-sources`, task 2.2; owner decision F9).
//!
//! A deployment declares the (Provider, artifact format, publisher) triples
//! it grants in [`KernelExecutionConfig`], a typed field of
//! [`crate::RuntimeConfig`]: the typed policy field F9 decides for policy
//! configuration, the same pattern as
//! [`TuningPolicy::disabled_optimizations`](crate::tuning_policy::TuningPolicy::disabled_optimizations).
//! [`load_kernel_execution_policy`] turns the declared entries into the
//! deny-by-default [`KernelExecutionPolicy`] of `magnetar-kernel`, refusing
//! any entry with an empty field so a mistyped grant stops the load instead
//! of silently permitting nothing (fail closed, owner-decisions principle 4,
//! as `validate_disabled_optimizations` does for targeted disables).
//!
//! The default config declares nothing, so the loaded policy permits nothing
//! and no behavior changes. No delivery path reads the policy yet: wiring it
//! into `KernelDeliveryRecord::advance_prepared` is the runtime loader work
//! tracked in the change's delivery gate note, and it is not started here.

use magnetar_kernel::kernel_execution_trust::{KernelExecutionPermission, KernelExecutionPolicy};
use std::collections::BTreeSet;
use std::fmt;

/// The kernel execution permissions a deployment declares, carried by
/// [`crate::RuntimeConfig::kernel_execution`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KernelExecutionConfig {
    /// The granted (Provider, artifact format, publisher) triples, as
    /// [`KernelExecutionPermission`] names them. Empty by default: an empty
    /// declaration loads the deny-by-default policy, which permits nothing.
    pub permissions: BTreeSet<KernelExecutionPermission>,
}

/// A declared kernel execution permission that cannot be loaded. Raised at
/// load, before any bundle is prepared, naming the offending entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelExecutionConfigError {
    /// A declared permission has an empty Provider, artifact format or
    /// publisher. A grant that names nothing grants nothing, so the load
    /// refuses it instead of dropping it silently.
    EmptyField {
        /// The refused entry.
        permission: KernelExecutionPermission,
        /// Which field is empty: `provider`, `artifact_format` or `publisher`.
        field: &'static str,
    },
}

impl fmt::Display for KernelExecutionConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField { permission, field } => write!(
                f,
                "kernel execution permission ({}, {}, {}) declares an empty {field}",
                permission.provider, permission.artifact_format, permission.publisher
            ),
        }
    }
}

impl std::error::Error for KernelExecutionConfigError {}

/// Loads the declared permissions into the deny-by-default
/// [`KernelExecutionPolicy`]. Every entry must name a non-empty Provider,
/// artifact format and publisher; the first invalid entry refuses the whole
/// load, so a configuration never loads partially. Each value is trimmed
/// before the grant, so a declared `" cuda"` matches the `"cuda"` a
/// preparation path asks about; a whitespace-only value is empty and is
/// refused like an empty one.
pub fn load_kernel_execution_policy(
    config: &KernelExecutionConfig,
) -> Result<KernelExecutionPolicy, KernelExecutionConfigError> {
    let mut policy = KernelExecutionPolicy::default();
    for permission in &config.permissions {
        let provider = permission.provider.trim();
        let artifact_format = permission.artifact_format.trim();
        let publisher = permission.publisher.trim();
        for (field, value) in [
            ("provider", provider),
            ("artifact_format", artifact_format),
            ("publisher", publisher),
        ] {
            if value.is_empty() {
                return Err(KernelExecutionConfigError::EmptyField {
                    permission: permission.clone(),
                    field,
                });
            }
        }
        policy = policy.grant(provider, artifact_format, publisher);
    }
    Ok(policy)
}

#[cfg(test)]
mod tests;
