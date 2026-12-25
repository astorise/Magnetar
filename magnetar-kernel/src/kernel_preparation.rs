//! Cold-path interface for precompiled kernels. Capability discovery grants no
//! execution permission. The Runtime must authorize and qualify a bundle first.

use crate::{
    CUDA_LAUNCH_NAMESPACE, CudaLaunchLimits, KernelAdvertisement, KernelArtifactFormat,
    KernelBlobDigest, KernelBundleIdentity, KernelManifestArtifact, KernelManifestSpecialization,
    KernelManifestV1, KernelOperandShapes, KernelSemanticBinding, LaunchDescriptor,
    LaunchDescriptorError, PreparedKernelId, parse_cuda_launch_descriptor,
};
use magnetar_core::{DeviceBinding, OperatorId, shared_initial_operator_catalog};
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

/// Whether `namespace` is a launch extension this Runtime can parse.
pub fn is_launch_namespace(namespace: &str) -> bool {
    namespace == CUDA_LAUNCH_NAMESPACE
}

/// How `artifact` is launched on `target`, from the manifest's one launch
/// extension.
pub fn artifact_launch_descriptor(
    manifest: &KernelManifestV1,
    artifact: &KernelManifestArtifact,
    target: &KernelPreparationTarget,
) -> Result<LaunchDescriptor, LaunchDescriptorError> {
    let mut extensions = manifest
        .extensions
        .iter()
        .filter(|extension| is_launch_namespace(&extension.namespace));
    let (Some(extension), None) = (extensions.next(), extensions.next()) else {
        return Err(LaunchDescriptorError::Malformed(
            "expected one launch extension",
        ));
    };
    let semantic = artifact
        .semantic_binding
        .as_ref()
        .ok_or(LaunchDescriptorError::SemanticBinding("none is declared"))?;
    parse_cuda_launch_descriptor(
        extension,
        semantic,
        &artifact.specialization,
        &target.limits,
    )
}

/// The specialization dimensions that give an input its shape, for the
/// operators an external kernel can implement.
pub(crate) fn input_axes(operator: &OperatorId, input: usize) -> Option<&'static [&'static str]> {
    match (operator.name(), input) {
        ("matmul", 0) => Some(&["m", "k"]),
        ("matmul", 1) => Some(&["k", "n"]),
        ("silu-mul", 0 | 1) | ("rmsnorm", 0) => Some(&["rows", "width"]),
        ("rmsnorm", 1) => Some(&["width"]),
        _ => None,
    }
}

/// The only shapes a kernel built for `specialization` takes: its required
/// and bound inputs and its output. `None` when the specialization does not fix
/// them.
pub fn specialized_operand_shapes(
    operator: &OperatorId,
    specialization: &KernelManifestSpecialization,
) -> Option<KernelOperandShapes> {
    let shape = |axes: &[&str]| {
        axes.iter()
            .map(|axis| specialization.exact_dimensions.get(*axis).copied())
            .collect::<Option<Vec<u64>>>()
    };
    let output: &[&str] = match operator.name() {
        "matmul" => &["m", "n"],
        "silu-mul" | "rmsnorm" => &["rows", "width"],
        _ => return None,
    };
    let spec = shared_initial_operator_catalog().get(operator).ok()?;
    let inputs = spec.min_inputs + specialization.bound_inputs.len();
    let trailing = (spec.min_inputs..inputs)
        .all(|input| specialization.bound_inputs.contains(&(input as u64)));
    if !trailing || inputs > spec.inputs {
        return None;
    }
    Some(KernelOperandShapes {
        inputs: (0..inputs)
            .map(|input| shape(input_axes(operator, input)?))
            .collect::<Option<_>>()?,
        outputs: vec![shape(output)?],
    })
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
