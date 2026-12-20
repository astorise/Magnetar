//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::compute_types::TensorAliasingKind;

#[test]
fn kernel_result_tracks_aliasing_updates_alongside_readiness_and_residency() {
    let result = KernelResult::success(KernelInvocationId::new("aliasing-update"))
        .with_aliasing_update("output", TensorAliasingKind::InputOutputAlias);
    assert_eq!(
        result.updated_aliasing.get("output"),
        Some(&TensorAliasingKind::InputOutputAlias)
    );
}

#[test]
fn kernel_implementation_family_includes_rocm_and_tpu() {
    let families = [
        KernelImplementationFamily::CpuScalar,
        KernelImplementationFamily::CpuVector,
        KernelImplementationFamily::Cuda,
        KernelImplementationFamily::Metal,
        KernelImplementationFamily::OpenVino,
        KernelImplementationFamily::Qnn,
        KernelImplementationFamily::Rocm,
        KernelImplementationFamily::Tpu,
        KernelImplementationFamily::Wasm,
        KernelImplementationFamily::WebGpu,
        KernelImplementationFamily::ProviderFused,
        KernelImplementationFamily::TestFixture,
    ];
    let unique: std::collections::BTreeSet<_> = families.into_iter().collect();
    assert_eq!(unique.len(), 12);
}
