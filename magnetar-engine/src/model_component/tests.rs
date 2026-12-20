//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than implementation source.

use super::*;

#[test]
fn portable_operators_are_accepted() {
    for name in ["matmul", "attention", "rmsnorm", "silu"] {
        let req =
            OperatorRequirement::new(OperatorId::magnetar(name, 1, OperatorFamily::LinearAlgebra));
        assert!(req.validate().is_ok(), "{name} should be accepted");
    }
}

#[test]
fn backend_prefixed_operators_are_rejected() {
    for prefix in [
        "cuda", "metal", "openvino", "qnn", "rocm", "hip", "tpu", "webgpu", "wgpu", "vulkan",
        "directml",
    ] {
        let operator_name = format!("{prefix}_matmul");
        let primary = OperatorRequirement::new(OperatorId::magnetar(
            operator_name.clone(),
            1,
            OperatorFamily::LinearAlgebra,
        ));
        assert_eq!(
            primary.validate(),
            Err(ModelComponentError::OperatorCatalogIncompatible),
            "primary operator '{operator_name}' should be rejected"
        );

        let mut alternative = OperatorRequirement::new(OperatorId::magnetar(
            "matmul",
            1,
            OperatorFamily::LinearAlgebra,
        ));
        alternative.alternatives.push(OperatorId::magnetar(
            format!("{prefix}-kernel"),
            1,
            OperatorFamily::LinearAlgebra,
        ));
        assert_eq!(
            alternative.validate(),
            Err(ModelComponentError::OperatorCatalogIncompatible),
            "alternative operator for '{prefix}' should be rejected"
        );
    }

    let mixed_case = OperatorRequirement::new(OperatorId::magnetar(
        "ROCm_flash_attention",
        1,
        OperatorFamily::Attention,
    ));
    assert_eq!(
        mixed_case.validate(),
        Err(ModelComponentError::OperatorCatalogIncompatible)
    );
}
