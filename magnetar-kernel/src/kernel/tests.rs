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

/// The Kernel path shares the `attention` input gate through
/// `OperatorSpec::validate_invocation` (issue #595): a direct invocation
/// carrying an input no attribute names is refused here, not only on the
/// graph path, and one whose attribute names it is accepted.
#[test]
fn kernel_invocation_refuses_an_attention_input_no_attribute_names() {
    let operator = crate::OperatorId::magnetar("attention", 1, crate::OperatorFamily::Attention);
    let spec = crate::initial_operator_catalog()
        .get(&operator)
        .unwrap()
        .clone();
    let advertisement = KernelAdvertisement::new(KernelId::new(
        crate::ProviderBinding::new("cpu"),
        "cpu.attention.reference",
        crate::CapabilityVersion::new(1, 0, 0),
        operator.clone(),
        KernelOperatorVersionRange::exact(1),
        KernelImplementationFamily::CpuScalar,
    ));
    let affinity = crate::ResourceAffinity::new(crate::FallbackClass::Transparent);
    let tensor = |id: &str| {
        KernelResource::new(
            crate::TensorResourceDescriptor::new(
                crate::TensorResourceId::new(id),
                crate::TensorDescriptor::materialized(
                    crate::ShapeDescriptor::new([2, 8]),
                    crate::DTypeDescriptor::portable(crate::ComputeDType::Float32),
                ),
                affinity.clone(),
            ),
            KernelMemoryClass::Host,
        )
    };
    let invocation = |count: usize| {
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new("invocation:attention"),
            operator.clone(),
            advertisement.id.clone(),
            crate::ProviderBinding::new("cpu"),
            affinity.clone(),
        )
        .with_output(tensor("out"))
        .with_attributes(BTreeMap::from([
            (
                "head_count".into(),
                crate::OperatorAttributeValue::Integer(2),
            ),
            (
                "head_dimension".into(),
                crate::OperatorAttributeValue::Integer(4),
            ),
        ]));
        for index in 0..count {
            invocation = invocation.with_input(tensor(&format!("in{index}")));
        }
        invocation
    };

    assert_eq!(
        advertisement.validate_invocation(&spec, &invocation(3)),
        Ok(())
    );
    assert_eq!(
        advertisement.validate_invocation(&spec, &invocation(4)),
        Err(KernelError::KernelAttributeUnsupported {
            attribute: "token_selection".into(),
        })
    );
    let mut named = invocation(4);
    named.attributes.insert(
        "token_selection".into(),
        crate::OperatorAttributeValue::Boolean(true),
    );
    assert_eq!(advertisement.validate_invocation(&spec, &named), Ok(()));
}
