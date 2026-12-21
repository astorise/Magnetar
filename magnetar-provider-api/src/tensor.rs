//! Tensor Resource and Layout contract.
//!
//! Compute (`compute.rs`) describes portable Tensor Descriptors, dtypes,
//! layouts and operations. Memory Manager (`memory.rs`) owns allocation,
//! placement and residency. This module is the Runtime-owned home for the
//! parts of the tensor contract that live above those two: lifecycle state,
//! readiness distinct from lifecycle, fine-grained mutability and aliasing,
//! Tensor Resource memory-class classification, view lifetime, and the
//! structured error/observability surface that ties a `TensorResourceId` to
//! a live, tracked `TensorResource` without exposing raw pointers, native
//! handles, or Provider internals.

use crate::compute_types::redact_backend_diagnostic;
pub use crate::compute_types::{
    DimensionRole, TensorAliasingKind, TensorError, TensorMemoryClass, TensorMutabilityKind,
};
use crate::{
    CorrelationId, DTypeDescriptor, KernelError, ResourceAffinity, ShapeDescriptor,
    TensorDescriptor, TensorResidency, TensorResourceId, ViewDescriptor,
};
use std::{error::Error, fmt};

/// Lifecycle of one Tensor Resource, owned by Runtime and Memory Manager.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorLifecycleState {
    /// Metadata exists but no allocation is guaranteed.
    #[default]
    Declared,
    /// Runtime has planned allocation or binding.
    Planned,
    /// Memory Manager is allocating.
    Allocating,
    /// Data is available according to metadata.
    Ready,
    /// Resource is currently used by an operation.
    InUse,
    /// Resource represents a view over another resource.
    View,
    /// Resource is being modified by a Runtime-authorized operation.
    Mutating,
    /// Resource was released.
    Released,
    /// Resource was evicted according to policy.
    Evicted,
    /// Resource is no longer safe to use.
    Invalid,
    /// Creation or update failed.
    Failed,
}
impl TensorLifecycleState {
    pub const fn can_transition_to(self, next: Self) -> bool {
        use TensorLifecycleState::*;
        matches!(
            (self, next),
            (Declared, Planned)
                | (Declared, Failed)
                | (Planned, Allocating)
                | (Planned, Failed)
                | (Allocating, Ready)
                | (Allocating, Failed)
                | (Ready, InUse)
                | (Ready, View)
                | (Ready, Mutating)
                | (Ready, Released)
                | (Ready, Evicted)
                | (InUse, Ready)
                | (View, Ready)
                | (Mutating, Ready)
                | (Mutating, Failed)
                | (Evicted, Allocating)
                | (_, Invalid)
        )
    }
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Released | Self::Invalid | Self::Failed)
    }
    pub const fn is_dispatchable(self) -> bool {
        matches!(self, Self::Ready | Self::InUse)
    }
}

/// Tensor Resource readiness, tracked separately from lifecycle state.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorReadiness {
    #[default]
    NotReady,
    Ready,
    PendingTransfer,
    PendingConversion,
    PendingCompute,
    Invalid,
    Failed,
}
impl TensorReadiness {
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }
    pub const fn blocks_dispatch(self) -> bool {
        !self.is_ready()
    }
}

/// Validate aliasing before Kernel dispatch. A Kernel SHALL not mutate an
/// input unless mutation is declared and allowed.
pub fn validate_aliasing_for_dispatch(
    aliasing: TensorAliasingKind,
    kernel_supports_in_place: bool,
) -> Result<(), TensorError> {
    if aliasing.requires_in_place_support() && !kernel_supports_in_place {
        return Err(TensorError::aliasing_violation(
            "kernel does not support in-place mutation for aliased input/output",
        ));
    }
    Ok(())
}

/// Validate mutability before scheduling and dispatch.
pub fn validate_mutability_for_dispatch(
    mutability: TensorMutabilityKind,
    requests_mutation: bool,
) -> Result<(), TensorError> {
    if requests_mutation && !mutability.allows_mutation() {
        return Err(TensorError::mutability_violation(
            "kernel requested mutation of an immutable tensor resource",
        ));
    }
    Ok(())
}

/// Validate that a Tensor Resource's memory class is one a Kernel accepts.
/// An empty `supported` list means the Kernel does not constrain placement.
pub fn validate_memory_class_for_kernel(
    resource_class: TensorMemoryClass,
    supported: &[TensorMemoryClass],
) -> Result<(), TensorError> {
    if supported.is_empty() || supported.contains(&resource_class) {
        Ok(())
    } else {
        Err(TensorError::MemoryClassUnsupported {
            class: resource_class,
        })
    }
}

/// Subsystem that currently owns a Tensor Resource's lifecycle transitions.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorOwnerSubsystem {
    Runtime,
    MemoryManager,
    ExecutionGraph,
    Kernel,
    Provider,
}

/// Runtime-managed tensor storage, or Provider-owned opaque storage with
/// Runtime-visible metadata. Owned by Runtime and Memory Manager.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorResource {
    pub id: TensorResourceId,
    pub descriptor: TensorDescriptor,
    pub residency: TensorResidency,
    pub memory_class: TensorMemoryClass,
    pub lifecycle: TensorLifecycleState,
    pub readiness: TensorReadiness,
    pub mutability: TensorMutabilityKind,
    pub aliasing: TensorAliasingKind,
    pub owner: TensorOwnerSubsystem,
    pub correlation: Option<CorrelationId>,
}
impl TensorResource {
    pub fn new(
        id: TensorResourceId,
        descriptor: TensorDescriptor,
        residency: TensorResidency,
    ) -> Self {
        let memory_class = residency.memory_class();
        Self {
            id,
            descriptor,
            residency,
            memory_class,
            lifecycle: TensorLifecycleState::Declared,
            readiness: TensorReadiness::NotReady,
            mutability: TensorMutabilityKind::Immutable,
            aliasing: TensorAliasingKind::NoAlias,
            owner: TensorOwnerSubsystem::Runtime,
            correlation: None,
        }
    }
    pub fn with_mutability(mut self, mutability: TensorMutabilityKind) -> Self {
        self.mutability = mutability;
        self
    }
    pub fn with_aliasing(mut self, aliasing: TensorAliasingKind) -> Self {
        self.aliasing = aliasing;
        self
    }
    pub fn with_owner(mut self, owner: TensorOwnerSubsystem) -> Self {
        self.owner = owner;
        self
    }
    pub fn with_correlation(mut self, correlation: CorrelationId) -> Self {
        self.correlation = Some(correlation);
        self
    }
    /// Move to `next` if the lifecycle transition is valid.
    pub fn transition_to(&mut self, next: TensorLifecycleState) -> Result<(), TensorError> {
        if self.lifecycle.can_transition_to(next) {
            self.lifecycle = next;
            Ok(())
        } else {
            Err(TensorError::resource_invalid(format!(
                "tensor resource cannot transition from {:?} to {next:?}",
                self.lifecycle
            )))
        }
    }
    pub fn mark_ready(&mut self) -> Result<(), TensorError> {
        self.transition_to(TensorLifecycleState::Ready)?;
        self.readiness = TensorReadiness::Ready;
        Ok(())
    }
    /// Reject use of a resource that is released, invalid, failed, not yet
    /// dispatchable, or not ready.
    pub fn ensure_usable(&self) -> Result<(), TensorError> {
        match self.lifecycle {
            TensorLifecycleState::Released => Err(TensorError::ResourceReleased),
            TensorLifecycleState::Invalid => {
                Err(TensorError::resource_invalid("tensor resource is invalid"))
            }
            TensorLifecycleState::Failed => Err(TensorError::resource_invalid(
                "tensor resource creation or update failed",
            )),
            state if !state.is_dispatchable() => Err(TensorError::resource_not_ready(format!(
                "tensor resource lifecycle is {state:?}"
            ))),
            _ if self.readiness.blocks_dispatch() => Err(TensorError::resource_not_ready(format!(
                "tensor resource readiness is {:?}",
                self.readiness
            ))),
            _ => Ok(()),
        }
    }
}

/// A Runtime-authorized view over a Tensor Resource. A Tensor View SHALL not
/// outlive its base resource.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorView {
    pub base: TensorResourceId,
    pub view: ViewDescriptor,
    pub shape: ShapeDescriptor,
    pub dtype: DTypeDescriptor,
    pub mutability: TensorMutabilityKind,
    pub aliasing: TensorAliasingKind,
    pub affinity: ResourceAffinity,
}
impl TensorView {
    pub fn new(
        base: TensorResourceId,
        view: ViewDescriptor,
        shape: ShapeDescriptor,
        dtype: DTypeDescriptor,
        affinity: ResourceAffinity,
    ) -> Self {
        Self {
            base,
            view,
            shape,
            dtype,
            mutability: TensorMutabilityKind::Immutable,
            aliasing: TensorAliasingKind::ViewAlias,
            affinity,
        }
    }
    pub fn with_mutability(mut self, mutability: TensorMutabilityKind) -> Self {
        self.mutability = mutability;
        self
    }
    /// A view becomes invalid or unavailable once its base resource reaches
    /// a terminal lifecycle state.
    pub fn validate_against_base(
        &self,
        base_lifecycle: TensorLifecycleState,
    ) -> Result<(), TensorError> {
        if base_lifecycle.is_terminal() {
            Err(TensorError::ViewBaseUnavailable {
                base: self.base.clone(),
            })
        } else {
            Ok(())
        }
    }
}

/// Kinds of Tensor observations Runtime SHOULD emit.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorObservationKind {
    DescriptorCreated,
    ResourcePlanned,
    ResourceAllocated,
    ResourceReady,
    ViewCreated,
    ResourceUsed,
    ResourceMutated,
    ConversionPlanned,
    ConversionCompleted,
    ConversionFailed,
    TransferPlanned,
    TransferCompleted,
    TransferFailed,
    Released,
    Evicted,
    Invalidated,
    AliasingViolation,
    ResourceAffinityConflict,
}

/// One redacted Tensor observation. Never carries raw tensor values,
/// prompts, weights, cache contents, handles, or memory pointers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorObservation {
    pub kind: TensorObservationKind,
    pub resource: Option<TensorResourceId>,
    pub message: String,
}
impl TensorObservation {
    pub fn new(kind: TensorObservationKind) -> Self {
        Self {
            kind,
            resource: None,
            message: String::new(),
        }
    }
    pub fn with_resource(mut self, id: TensorResourceId) -> Self {
        self.resource = Some(id);
        self
    }
    pub fn with_message(mut self, message: impl AsRef<str>) -> Self {
        self.message = redact_backend_diagnostic(message.as_ref());
        self
    }
}

// ---------------------------------------------------------------------------
// Host tensor storage and its error model
// ---------------------------------------------------------------------------
//
// Moved here from `reference_cpu.rs` (`docs/audits/cuda-provider-full-audit-
// 2026-09-05.md`'s P2 finding: `TensorValue::Host`/`ProviderExecutionApi`'s
// `write_tensor`/`read_tensor`/`write_tensor_admitted` are typed against
// `HostTensor`, which every optimized Provider -- CUDA included -- now
// genuinely depends on, not just Reference CPU internally). `tensor.rs` is
// this crate's neutral, Provider-agnostic tensor contract module; Reference
// CPU's own executor (`reference_cpu.rs`) now imports these types like any
// other consumer instead of owning them. `crate::HostTensor`/
// `crate::ReferenceCpuError`/`crate::ReferenceCpuErrorCode` (the paths every
// external caller, including `providers/cpu`/`providers/cuda`, already uses)
// are preserved as SemVer-compatible type aliases for
// `HostOperatorError`/`HostOperatorErrorCode`: both this module and
// `reference_cpu` are glob-re-exported at the crate root, so this move and
// rename are not an API break.

/// A concrete, host-visible tensor. The Provider-agnostic transport type
/// [`crate::TensorValue::Host`] carries; only whichever Provider owns a given
/// [`TensorResourceId`] reads or writes the actual bytes, the Runtime only
/// ever sees `TensorResourceId`/[`TensorDescriptor`] metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    pub shape: Vec<u64>,
    pub data: Vec<f32>,
}

impl HostTensor {
    pub fn new(
        shape: impl Into<Vec<u64>>,
        data: impl Into<Vec<f32>>,
    ) -> Result<Self, HostOperatorError> {
        let shape = shape.into();
        let data = data.into();
        let expected = host_tensor_element_count(&shape)?;
        if expected != data.len() {
            return Err(HostOperatorError::new(
                HostOperatorErrorCode::ShapeUnsupported,
                format!(
                    "shape {shape:?} expects {expected} elements, got {}",
                    data.len()
                ),
            ));
        }
        Ok(Self { shape, data })
    }

    pub fn rows_cols(&self) -> Result<(u64, u64), HostOperatorError> {
        match self.shape.as_slice() {
            [rows, cols] => Ok((*rows, *cols)),
            other => Err(HostOperatorError::new(
                HostOperatorErrorCode::ShapeUnsupported,
                format!("expected rank-2 tensor, got shape {other:?}"),
            )),
        }
    }

    /// This tensor's canonical content byte representation: `data`'s `f32`
    /// values concatenated as little-endian bytes, in order. Used to
    /// compute and verify content digests
    /// (`bind-materialized-weight-content-to-model-artifact-digests`) --
    /// callers combine this with `ModelDigest::sha256`/`verify_bytes`
    /// rather than this module depending on `model.rs`'s digest type
    /// directly. `shape` deliberately does not participate: a digest binds
    /// tensor *content*, and shape mismatches are already caught
    /// separately (residency/binding validation), not by this
    /// content-only check.
    pub fn content_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.data.len() * 4);
        for value in &self.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// Element count for a host tensor shape.
///
/// Uses checked arithmetic throughout: `Iterator::product` wraps silently in
/// release builds, and the subsequent `usize` narrowing truncates on 32-bit
/// targets such as `wasm32-unknown-unknown`. A wrapped count would let a
/// mismatched buffer pass the length check in [`HostTensor::new`] and turn a
/// structured shape rejection into a slice-index panic inside a kernel.
fn host_tensor_element_count(shape: &[u64]) -> Result<usize, HostOperatorError> {
    let overflow = || {
        HostOperatorError::new(
            HostOperatorErrorCode::ShapeUnsupported,
            format!("shape {shape:?} element count overflows the host address space"),
        )
    };
    shape
        .iter()
        .try_fold(1_u64, |count, dimension| count.checked_mul(*dimension))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(overflow)
}

/// Error code for provider-neutral host tensor and shared operator semantics
/// helpers.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum HostOperatorErrorCode {
    ProviderUnavailable,
    ProviderDisabledByPolicy,
    DeviceUnavailable,
    KernelNotFound,
    DTypeUnsupported,
    LayoutUnsupported,
    ShapeUnsupported,
    MemoryClassUnsupported,
    WorkspaceUnavailable,
    ExecutionFailed,
    DeterministicModeUnsupported,
    PrecisionUnsupported,
    ConformanceFailed,
    FallbackDenied,
    BrowserFeatureUnsupported,
    Internal,
}

impl HostOperatorErrorCode {
    /// Returns the stable error identifier string.
    ///
    /// Historical `"reference-cpu-..."` wire identifiers are retained for
    /// SemVer compatibility with existing diagnostics and tests.
    pub const fn id(self) -> &'static str {
        match self {
            Self::ProviderUnavailable => "reference-cpu-provider-unavailable",
            Self::ProviderDisabledByPolicy => "reference-cpu-provider-disabled-by-policy",
            Self::DeviceUnavailable => "reference-cpu-device-unavailable",
            Self::KernelNotFound => "reference-cpu-kernel-not-found",
            Self::DTypeUnsupported => "reference-cpu-dtype-unsupported",
            Self::LayoutUnsupported => "reference-cpu-layout-unsupported",
            Self::ShapeUnsupported => "reference-cpu-shape-unsupported",
            Self::MemoryClassUnsupported => "reference-cpu-memory-class-unsupported",
            Self::WorkspaceUnavailable => "reference-cpu-workspace-unavailable",
            Self::ExecutionFailed => "reference-cpu-execution-failed",
            Self::DeterministicModeUnsupported => "reference-cpu-deterministic-mode-unsupported",
            Self::PrecisionUnsupported => "reference-cpu-precision-unsupported",
            Self::ConformanceFailed => "reference-cpu-conformance-failed",
            Self::FallbackDenied => "reference-cpu-fallback-denied",
            Self::BrowserFeatureUnsupported => "reference-cpu-browser-feature-unsupported",
            Self::Internal => "internal-reference-cpu",
        }
    }
}

/// Error returned by provider-neutral [`HostTensor`] constructors and shared
/// host operator semantics helpers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostOperatorError {
    pub code: HostOperatorErrorCode,
    pub reason: String,
}

impl HostOperatorError {
    pub fn new(code: HostOperatorErrorCode, reason: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
        }
    }

    pub const fn id(&self) -> &'static str {
        self.code.id()
    }
}

impl fmt::Display for HostOperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.id(), self.reason)
    }
}

impl Error for HostOperatorError {}

impl From<HostOperatorError> for KernelError {
    fn from(error: HostOperatorError) -> Self {
        match error.code {
            HostOperatorErrorCode::DTypeUnsupported => Self::KernelDTypeUnsupported {
                dtype: error.reason,
            },
            HostOperatorErrorCode::LayoutUnsupported => Self::KernelLayoutUnsupported {
                layout: error.reason,
            },
            HostOperatorErrorCode::ShapeUnsupported => Self::KernelShapeUnsupported {
                reason: error.reason,
            },
            HostOperatorErrorCode::MemoryClassUnsupported => Self::KernelMemoryClassUnsupported {
                memory_class: error.reason,
            },
            HostOperatorErrorCode::WorkspaceUnavailable => Self::KernelWorkspaceUnavailable,
            HostOperatorErrorCode::KernelNotFound => Self::KernelNotFound {
                kernel: error.reason,
            },
            HostOperatorErrorCode::DeviceUnavailable => Self::KernelDeviceUnsupported {
                device: error.reason,
            },
            HostOperatorErrorCode::ProviderUnavailable
            | HostOperatorErrorCode::ProviderDisabledByPolicy => Self::KernelProviderUnavailable {
                provider: error.reason,
            },
            HostOperatorErrorCode::DeterministicModeUnsupported => {
                Self::KernelDeterminismUnsupported
            }
            HostOperatorErrorCode::PrecisionUnsupported => Self::KernelPrecisionUnsupported,
            HostOperatorErrorCode::ConformanceFailed => Self::KernelConformanceFailed {
                report: error.reason,
            },
            HostOperatorErrorCode::BrowserFeatureUnsupported => {
                Self::KernelBrowserFeatureUnsupported {
                    feature: error.reason,
                }
            }
            HostOperatorErrorCode::FallbackDenied
            | HostOperatorErrorCode::ExecutionFailed
            | HostOperatorErrorCode::Internal => Self::KernelExecutionFailed {
                reason: error.reason,
            },
        }
    }
}

/// SemVer compatibility alias for [`HostOperatorErrorCode`].
pub type ReferenceCpuErrorCode = HostOperatorErrorCode;

/// SemVer compatibility alias for [`HostOperatorError`].
pub type ReferenceCpuError = HostOperatorError;

#[cfg(test)]
mod tests;
