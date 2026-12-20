//! Cold-path interface for precompiled kernels. Capability discovery grants no
//! execution permission. The Runtime must authorize and qualify a bundle first.

use crate::{
    CudaLaunchLimits, KernelAdvertisement, KernelArtifactFormat, KernelBlobDigest,
    KernelBundleIdentity, KernelManifestSpecialization, KernelSemanticBinding, LaunchDescriptor,
    LaunchDescriptorError, PreparedKernelId,
};
use magnetar_core::DeviceBinding;
use std::sync::Arc;

pub mod cpu_elf;
#[cfg(test)]
mod tests;

/// One format, target and set of limits per supported device.
#[derive(Clone, Debug)]
pub struct KernelPreparationTarget {
    pub device: DeviceBinding,
    pub format: KernelArtifactFormat,
    pub architecture: String,
    pub limits: CudaLaunchLimits,
}

#[derive(Clone, Debug, Default)]
pub struct KernelPreparationCapability {
    pub targets: Vec<KernelPreparationTarget>,
}

/// Staged bytes are owned across the cold-path call. Providers must check
/// the digest, actual device and launch limits again before loading an image.
#[derive(Clone, Debug)]
pub struct KernelPreparationRequest {
    pub bundle: KernelBundleIdentity,
    pub blob: KernelBlobDigest,
    pub bytes: Arc<[u8]>,
    pub format: KernelArtifactFormat,
    pub architecture: String,
    pub launch: LaunchDescriptor,
    pub semantic: KernelSemanticBinding,
    pub specialization: KernelManifestSpecialization,
    pub device: DeviceBinding,
}

impl KernelPreparationRequest {
    /// Checks transport integrity and target compatibility only. This check
    /// does not replace publisher trust, execution policy or qualification.
    pub fn check_target(
        &self,
        capability: &KernelPreparationCapability,
    ) -> Result<CudaLaunchLimits, KernelPreparationError> {
        if self.bytes.is_empty()
            || !self
                .bundle
                .blob_digests()
                .any(|digest| digest == &self.blob)
            || KernelBlobDigest::of_bytes(&self.bytes) != self.blob
        {
            return Err(KernelPreparationError::BlobMismatch);
        }
        capability
            .targets
            .iter()
            .find(|t| {
                t.device == self.device
                    && t.format == self.format
                    && !self.architecture.is_empty()
                    && t.architecture == self.architecture
            })
            .map(|t| t.limits)
            .ok_or(KernelPreparationError::IncompatibleTarget)
    }
}

#[derive(Debug)]
pub struct PreparedKernelHandle {
    pub id: PreparedKernelId,
    pub advertisement: KernelAdvertisement,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KernelPreparationError {
    IncompatibleTarget,
    BlobMismatch,
    MissingSymbol(String),
    InvalidLaunchDescriptor(LaunchDescriptorError),
    ResourceLimit(String),
    InUse,
    ProviderFailure(String),
}

pub trait ProviderKernelPreparationApi: Send + Sync {
    fn capability(&self) -> KernelPreparationCapability;
    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError>;
    /// Return `InUse` while a capture or live launch still needs the handle.
    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError>;
}
