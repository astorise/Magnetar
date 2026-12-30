//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::{ShapeDescriptor, TensorDescriptor};

use crate::compute_types::LayoutDescriptor;

#[test]
fn l2_normalize_contract_checks_epsilon_shapes_and_dtype() {
    let catalog = initial_operator_catalog();
    let operator = catalog
        .get(&OperatorId::magnetar(
            "l2-normalize",
            1,
            OperatorFamily::Normalization,
        ))
        .unwrap();
    let tensor = |shape: &[u64], dtype| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(dtype),
        )
    };
    let input = tensor(&[2, 4], ComputeDType::Float32);
    let attrs = BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(1e-12))]);
    operator
        .validate_invocation(
            std::slice::from_ref(&input),
            std::slice::from_ref(&input),
            &attrs,
        )
        .unwrap();
    for shape in [&[][..], &[2, 0], &[2, 67_108_865]] {
        let invalid = tensor(shape, ComputeDType::Float32);
        assert!(
            operator
                .validate_invocation(
                    std::slice::from_ref(&invalid),
                    std::slice::from_ref(&invalid),
                    &attrs,
                )
                .is_err()
        );
    }
    assert!(
        operator
            .validate_invocation(
                std::slice::from_ref(&input),
                &[tensor(&[2, 3], ComputeDType::Float32)],
                &attrs,
            )
            .is_err()
    );
    let float16 = tensor(&[2, 4], ComputeDType::Float16);
    assert!(
        operator
            .validate_invocation(
                std::slice::from_ref(&float16),
                std::slice::from_ref(&float16),
                &attrs,
            )
            .is_err()
    );
    for epsilon in [0.0, -1.0, f64::INFINITY, f64::NAN, 1e-100] {
        let invalid = BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(epsilon))]);
        assert!(
            operator
                .validate_invocation(
                    std::slice::from_ref(&input),
                    std::slice::from_ref(&input),
                    &invalid
                )
                .is_err()
        );
    }
    assert!(
        operator
            .validate_invocation(
                std::slice::from_ref(&input),
                std::slice::from_ref(&input),
                &BTreeMap::new(),
            )
            .is_err()
    );
}

#[test]
fn mamba3_operators_validate_four_state_tensors_and_geometry() {
    let catalog = initial_operator_catalog();
    let tensor = |shape: &[u64]| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        )
    };
    let geometry = BTreeMap::from([
        ("heads".into(), OperatorAttributeValue::Integer(2)),
        ("groups".into(), OperatorAttributeValue::Integer(1)),
        ("rank".into(), OperatorAttributeValue::Integer(2)),
        ("head_dim".into(), OperatorAttributeValue::Integer(2)),
        ("state_dim".into(), OperatorAttributeValue::Integer(4)),
        ("angles".into(), OperatorAttributeValue::Integer(1)),
    ]);
    let mimo_inputs = vec![
        tensor(&[2, 2, 1, 4]),
        tensor(&[2, 2, 1, 4]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2]),
        tensor(&[2, 2]),
        tensor(&[2, 2]),
        tensor(&[2, 2, 1]),
        tensor(&[2, 1]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2, 2]),
        tensor(&[2]),
    ];
    let states = [
        tensor(&[2, 1]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2]),
    ];
    let mut mimo_outputs = vec![tensor(&[2, 2, 2])];
    mimo_outputs.extend(states.clone());
    let mimo = catalog
        .get(&OperatorId::magnetar(
            "mamba3-mimo",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    mimo.validate_invocation(&mimo_inputs, &mimo_outputs, &geometry)
        .unwrap();
    for index in 8..12 {
        let mut invalid = mimo_inputs.clone();
        invalid[index] = tensor(&[1]);
        assert!(
            mimo.validate_invocation(&invalid, &mimo_outputs, &geometry)
                .is_err()
        );
    }
    let mixer_inputs = vec![
        tensor(&[2, 2]),
        states[0].clone(),
        states[1].clone(),
        states[2].clone(),
        states[3].clone(),
        tensor(&[2, 14]),
        tensor(&[2, 17]),
        tensor(&[2]),
        tensor(&[4]),
        tensor(&[4]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 4]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2, 2]),
        tensor(&[2, 2, 2]),
        tensor(&[2]),
    ];
    let mut mixer_outputs = vec![tensor(&[2, 4])];
    mixer_outputs.extend(states);
    let mut mixer_attrs = geometry.clone();
    mixer_attrs.insert("epsilon".into(), OperatorAttributeValue::Float(1e-5));
    mixer_attrs.insert("decay_floor".into(), OperatorAttributeValue::Float(1e-4));
    mixer_attrs.insert(
        "zero_centered_norm".into(),
        OperatorAttributeValue::Boolean(false),
    );
    let mixer = catalog
        .get(&OperatorId::magnetar(
            "mamba3-mixer",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    mixer
        .validate_invocation(&mixer_inputs, &mixer_outputs, &mixer_attrs)
        .unwrap();
    for index in 1..5 {
        let mut invalid = mixer_outputs.clone();
        invalid[index] = tensor(&[1]);
        assert!(
            mixer
                .validate_invocation(&mixer_inputs, &invalid, &mixer_attrs)
                .is_err()
        );
    }
    for (key, value) in [
        ("angles", OperatorAttributeValue::Integer(2)),
        ("groups", OperatorAttributeValue::Integer(2)),
        ("head_dim", OperatorAttributeValue::Integer(i64::MAX)),
        ("epsilon", OperatorAttributeValue::Float(0.0)),
        ("decay_floor", OperatorAttributeValue::Float(-1.0)),
    ] {
        let mut invalid = mixer_attrs.clone();
        invalid.insert(key.into(), value);
        assert!(
            mixer
                .validate_invocation(&mixer_inputs, &mixer_outputs, &invalid)
                .is_err(),
            "{key}"
        );
    }
}

#[test]
fn mamba2_mixer_validates_state_shapes_biases_and_numerics_before_dispatch() {
    let catalog = initial_operator_catalog();
    let spec = catalog
        .get(&OperatorId::magnetar(
            "mamba2-mixer",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    let tensor = |shape: &[u64]| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        )
    };
    for conv_bias in [false, true] {
        for linear_bias in [false, true] {
            let mut inputs = vec![
                tensor(&[3, 6]),
                tensor(&[10, 2]),
                tensor(&[2, 2, 3]),
                tensor(&[6, 16]),
                tensor(&[10, 2]),
                tensor(&[2]),
                tensor(&[2]),
                tensor(&[2]),
                tensor(&[4]),
                tensor(&[4, 6]),
            ];
            if conv_bias {
                inputs.push(tensor(&[10]));
            }
            if linear_bias {
                inputs.extend([tensor(&[16]), tensor(&[6])]);
            }
            let outputs = vec![tensor(&[3, 6]), tensor(&[10, 2]), tensor(&[2, 2, 3])];
            let mut attrs = BTreeMap::from([
                ("heads".into(), OperatorAttributeValue::Integer(2)),
                ("head_dim".into(), OperatorAttributeValue::Integer(2)),
                ("groups".into(), OperatorAttributeValue::Integer(1)),
                ("state_dim".into(), OperatorAttributeValue::Integer(3)),
                ("conv_kernel".into(), OperatorAttributeValue::Integer(2)),
                ("epsilon".into(), OperatorAttributeValue::Float(1e-5)),
                ("dt_min".into(), OperatorAttributeValue::Float(0.0)),
                (
                    "conv_bias".into(),
                    OperatorAttributeValue::Boolean(conv_bias),
                ),
                (
                    "linear_bias".into(),
                    OperatorAttributeValue::Boolean(linear_bias),
                ),
            ]);
            spec.validate_invocation(&inputs, &outputs, &attrs).unwrap();
            for index in [1, 2, 3, 4, 9] {
                let mut bad = inputs.clone();
                bad[index] = tensor(&[1]);
                assert!(spec.validate_invocation(&bad, &outputs, &attrs).is_err());
            }
            let mut bad_outputs = outputs.clone();
            bad_outputs[2] = tensor(&[2, 2, 4]);
            assert!(
                spec.validate_invocation(&inputs, &bad_outputs, &attrs)
                    .is_err()
            );
            let mut missing = inputs.clone();
            missing.pop();
            assert!(
                spec.validate_invocation(&missing, &outputs, &attrs)
                    .is_err()
            );
            for (key, invalid) in [
                ("groups", OperatorAttributeValue::Integer(3)),
                ("state_dim", OperatorAttributeValue::Integer(i64::MAX)),
                ("epsilon", OperatorAttributeValue::Float(0.0)),
                ("dt_min", OperatorAttributeValue::Float(-0.1)),
                ("dt_max", OperatorAttributeValue::Float(-0.1)),
            ] {
                let previous = attrs.insert(key.into(), invalid);
                assert!(
                    spec.validate_invocation(&inputs, &outputs, &attrs).is_err(),
                    "{key}"
                );
                if let Some(previous) = previous {
                    attrs.insert(key.into(), previous);
                } else {
                    attrs.remove(key);
                }
            }
        }
    }
}

#[test]
fn add_scalar_catalog_requires_f32_same_shape_and_a_float_attribute() {
    let catalog = initial_operator_catalog();
    let spec = catalog
        .get(&OperatorId::magnetar(
            "add-scalar",
            1,
            OperatorFamily::Tensor,
        ))
        .unwrap();
    let tensor = |shape: &[u64], dtype| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(dtype),
        )
    };
    let input = tensor(&[2, 3], ComputeDType::Float32);
    let attrs = BTreeMap::from([("value".into(), OperatorAttributeValue::Float(1.15))]);
    assert!(
        spec.validate_invocation(
            std::slice::from_ref(&input),
            std::slice::from_ref(&input),
            &attrs
        )
        .is_ok()
    );
    assert!(
        spec.validate_invocation(
            std::slice::from_ref(&input),
            &[tensor(&[3, 2], ComputeDType::Float32)],
            &attrs
        )
        .is_err()
    );
    let other_dtype = tensor(&[2, 3], ComputeDType::Float16);
    assert!(
        spec.validate_invocation(
            std::slice::from_ref(&other_dtype),
            std::slice::from_ref(&other_dtype),
            &attrs
        )
        .is_err()
    );
    assert!(
        spec.validate_invocation(
            std::slice::from_ref(&input),
            std::slice::from_ref(&input),
            &BTreeMap::new()
        )
        .is_err()
    );
    let wrong = BTreeMap::from([("value".into(), OperatorAttributeValue::Integer(1))]);
    assert!(
        spec.validate_invocation(
            std::slice::from_ref(&input),
            std::slice::from_ref(&input),
            &wrong
        )
        .is_err()
    );
}

#[test]
fn geodesic_residual_requires_matching_tensors_scalar_parameters_and_layer_index() {
    let catalog = initial_operator_catalog();
    let spec = catalog
        .get(&OperatorId::magnetar(
            "geodesic-residual",
            1,
            OperatorFamily::Tensor,
        ))
        .unwrap();
    let tensor = |shape: &[u64], dtype| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(dtype),
        )
    };
    let x = tensor(&[2, 4], ComputeDType::Float32);
    let scale = tensor(&[1], ComputeDType::Float32);
    let bias = tensor(&[], ComputeDType::Float32);
    let inputs = vec![x.clone(), x.clone(), scale, bias];
    let attributes = BTreeMap::from([("layer_index".into(), OperatorAttributeValue::Integer(7))]);
    assert!(
        spec.validate_invocation(&inputs, std::slice::from_ref(&x), &attributes)
            .is_ok()
    );
    let mut bad = inputs.clone();
    bad[1] = tensor(&[1, 4], ComputeDType::Float32);
    assert!(
        spec.validate_invocation(&bad, std::slice::from_ref(&x), &attributes)
            .is_err()
    );
    bad = inputs.clone();
    bad[2] = tensor(&[2], ComputeDType::Float32);
    assert!(
        spec.validate_invocation(&bad, std::slice::from_ref(&x), &attributes)
            .is_err()
    );
    bad = inputs.clone();
    bad[2] = tensor(&[1], ComputeDType::Float16);
    assert!(
        spec.validate_invocation(&bad, std::slice::from_ref(&x), &attributes)
            .is_err()
    );
    for index in [-1, u32::MAX as i64] {
        let attributes =
            BTreeMap::from([("layer_index".into(), OperatorAttributeValue::Integer(index))]);
        assert!(
            spec.validate_invocation(&inputs, std::slice::from_ref(&x), &attributes)
                .is_err()
        );
    }
    assert!(
        spec.validate_invocation(&inputs, std::slice::from_ref(&x), &BTreeMap::new())
            .is_err()
    );
}
#[test]
fn operator_catalog_contains_required_families_and_initial_operators() {
    let families = OperatorFamily::ALL
        .into_iter()
        .map(OperatorFamily::id)
        .collect::<BTreeSet<_>>();
    assert!(families.contains("attention"));
    let catalog = initial_operator_catalog();
    for name in ["matmul", "attention", "rmsnorm", "rope", "sampling-helper"] {
        assert!(
            catalog
                .operators
                .keys()
                .any(|operator| operator.name() == name)
        );
    }
}

#[test]
fn operator_attributes_reject_provider_device_and_unknown_selectors() {
    let catalog = initial_operator_catalog();
    let matmul = catalog
        .get(&OperatorId::magnetar(
            "matmul",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "provider".into(),
        OperatorAttributeValue::String("cuda".into()),
    );
    assert!(matches!(
        matmul.attributes.validate(&attributes),
        Err(OperatorError::OperatorAttributeInvalid { .. })
    ));
}

/// `make-first-native-cuda-hot-path-device-resident` task 3.2: the `rope`
/// Operator's real `OperatorAttributeSchema` (which rejects any attribute
/// it does not declare) must accept the new `head_count` attribute with
/// its correct kind and reject a wrong one, while still rejecting a
/// genuinely unknown attribute name -- the exact gap the audit found (a
/// dispatch setting `head_count` would have failed validation before ever
/// reaching a Kernel).
#[test]
fn rope_schema_accepts_head_count_with_correct_kind_only() {
    let catalog = initial_operator_catalog();
    let rope = catalog
        .get(&OperatorId::magnetar(
            "rope",
            1,
            OperatorFamily::PositionEncoding,
        ))
        .unwrap();
    let base_attrs = || {
        let mut attributes = BTreeMap::new();
        attributes.insert("base".into(), OperatorAttributeValue::Float(10000.0));
        attributes.insert("dimension".into(), OperatorAttributeValue::Integer(2));
        attributes
    };

    // head_count absent -> accepted (today's exact existing behavior).
    assert!(rope.attributes.validate(&base_attrs()).is_ok());

    // head_count = 1 -> accepted.
    let mut attrs = base_attrs();
    attrs.insert("head_count".into(), OperatorAttributeValue::Integer(1));
    assert!(rope.attributes.validate(&attrs).is_ok());

    // head_count > 1 -> accepted.
    let mut attrs = base_attrs();
    attrs.insert("head_count".into(), OperatorAttributeValue::Integer(8));
    assert!(rope.attributes.validate(&attrs).is_ok());

    // Wrong kind (Float instead of Integer) -> rejected.
    let mut attrs = base_attrs();
    attrs.insert("head_count".into(), OperatorAttributeValue::Float(8.0));
    assert!(matches!(
        rope.attributes.validate(&attrs),
        Err(OperatorError::OperatorAttributeInvalid { .. })
    ));

    // A still-unknown attribute name is still rejected -- this schema
    // change did not accidentally loosen validation generally.
    let mut attrs = base_attrs();
    attrs.insert("totally_unknown".into(), OperatorAttributeValue::Integer(1));
    assert!(matches!(
        rope.attributes.validate(&attrs),
        Err(OperatorError::OperatorAttributeInvalid { .. })
    ));
}

#[test]
fn operator_validation_rejects_shape_dtype_layout_errors() {
    let catalog = initial_operator_catalog();
    let matmul = catalog
        .get(&OperatorId::magnetar(
            "matmul",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    let a = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 3]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let b = TensorDescriptor::materialized(
        ShapeDescriptor::new([4, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let out = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    assert!(matches!(
        matmul.validate_invocation(&[a, b], &[out], &BTreeMap::new()),
        Err(OperatorError::ShapeMismatch { .. })
    ));
}

#[test]
fn opaque_layout_is_not_component_visible() {
    assert!(!TensorLayoutKind::ProviderOpaque.component_visible());
}

/// `implement-device-resident-multi-step-cuda-decode` task 1.3:
/// `ShapeRule::RowConcat` accepts a valid row-concatenation (same trailing
/// dimensions, output row count additive) and rejects a trailing-dimension
/// mismatch -- KV-history concatenation's exact contract, mirroring
/// `ShapeRule::RowBroadcastAdd`'s own precedent for testing a purpose-built
/// shape rule directly against the catalog.
#[test]
fn concat_shape_rule_accepts_additive_rows_and_rejects_column_mismatch() {
    let catalog = initial_operator_catalog();
    let concat = catalog
        .get(&OperatorId::magnetar("concat", 1, OperatorFamily::Tensor))
        .unwrap();

    let a = TensorDescriptor::materialized(
        ShapeDescriptor::new([3, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let b = TensorDescriptor::materialized(
        ShapeDescriptor::new([1, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let valid_output = TensorDescriptor::materialized(
        ShapeDescriptor::new([4, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    assert!(
        concat
            .validate_invocation(&[a.clone(), b.clone()], &[valid_output], &BTreeMap::new())
            .is_ok()
    );

    let wrong_row_count_output = TensorDescriptor::materialized(
        ShapeDescriptor::new([3, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    assert!(matches!(
        concat.validate_invocation(
            &[a.clone(), b.clone()],
            &[wrong_row_count_output],
            &BTreeMap::new()
        ),
        Err(OperatorError::ShapeMismatch { .. })
    ));

    let mismatched_columns = TensorDescriptor::materialized(
        ShapeDescriptor::new([1, 5]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let output_for_mismatch = TensorDescriptor::materialized(
        ShapeDescriptor::new([4, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    assert!(matches!(
        concat.validate_invocation(
            &[a, mismatched_columns],
            &[output_for_mismatch],
            &BTreeMap::new()
        ),
        Err(OperatorError::ShapeMismatch { .. })
    ));
}

#[test]
fn operator_layout_kind_maps_every_layout_descriptor_variant() {
    assert_eq!(
        layout_kind(&LayoutDescriptor::Blocked {
            block_dimensions: vec![4],
        }),
        TensorLayoutKind::Blocked
    );
    assert_eq!(
        layout_kind(&LayoutDescriptor::Paged {
            page_size_elements: 16,
            block_size_elements: 4,
            capacity_pages: None,
            current_length_elements: None,
            logical_to_physical: None,
            append_behavior: None,
        }),
        TensorLayoutKind::Paged
    );
    assert_eq!(
        layout_kind(&LayoutDescriptor::PackedQuantized {
            method: "int4".into(),
            bits_per_value: 4,
            group_size: None,
            scale_dtype: None,
            zero_point_dtype: None,
            packing_order: None,
            dequantization_requirements: None,
        }),
        TensorLayoutKind::QuantizedPacked
    );
}

/// Fused matmul Operators take the matmul they replace's attributes, so a
/// fused node keeping explicit ones still validates.
#[test]
fn fused_matmul_operators_accept_the_matmul_attributes() {
    let catalog = initial_operator_catalog();
    let mut attributes = BTreeMap::new();
    attributes.insert("transpose_a".into(), OperatorAttributeValue::Boolean(false));
    attributes.insert("transpose_b".into(), OperatorAttributeValue::Boolean(false));
    for name in ["matmul", "matmul-bias", "matmul-residual", "gated-matmul"] {
        let spec = catalog
            .get(&OperatorId::magnetar(
                name,
                1,
                OperatorFamily::LinearAlgebra,
            ))
            .unwrap_or_else(|error| panic!("{name} is in the catalog: {error:?}"));
        spec.attributes
            .validate(&attributes)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

/// `extend-portable-operator-attributes`: optional trailing inputs, the
/// `[1]` scalar operand of `mul`, the per-head RMSNorm weight and the new
/// attributes.
#[test]
fn optional_inputs_scalar_mul_and_the_layered_model_attributes_validate() {
    let catalog = initial_operator_catalog();
    let f32_tensor = |shape: &[u64]| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        )
    };
    let attributes = |pairs: &[(&str, OperatorAttributeValue)]| -> BTreeMap<_, _> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_string(), value.clone()))
            .collect()
    };
    let rmsnorm = catalog
        .get(&OperatorId::magnetar(
            "rmsnorm",
            1,
            OperatorFamily::Normalization,
        ))
        .unwrap();
    let epsilon = attributes(&[("epsilon", OperatorAttributeValue::Float(1e-6))]);
    let x = f32_tensor(&[2, 8]);
    // Scale-less: one input. None at all is refused.
    assert!(
        rmsnorm
            .validate_invocation(std::slice::from_ref(&x), std::slice::from_ref(&x), &epsilon)
            .is_ok()
    );
    assert!(matches!(
        rmsnorm.validate_invocation(&[], std::slice::from_ref(&x), &epsilon),
        Err(OperatorError::InputArityInvalid { expected: 1, .. })
    ));
    // Per head: a [head_dimension] weight dividing the row.
    let heads = attributes(&[
        ("epsilon", OperatorAttributeValue::Float(1e-6)),
        ("head_count", OperatorAttributeValue::Integer(2)),
        ("head_dimension", OperatorAttributeValue::Integer(4)),
    ]);
    assert!(
        rmsnorm
            .validate_invocation(
                &[x.clone(), f32_tensor(&[4])],
                std::slice::from_ref(&x),
                &heads
            )
            .is_ok()
    );
    assert!(
        rmsnorm
            .validate_invocation(
                &[x.clone(), f32_tensor(&[3])],
                std::slice::from_ref(&x),
                &heads
            )
            .is_err()
    );

    let mul = catalog
        .get(&OperatorId::magnetar("mul", 1, OperatorFamily::Tensor))
        .unwrap();
    let none = BTreeMap::new();
    assert!(
        mul.validate_invocation(
            &[x.clone(), f32_tensor(&[1])],
            std::slice::from_ref(&x),
            &none
        )
        .is_ok()
    );
    assert!(
        mul.validate_invocation(&[x.clone(), x.clone()], std::slice::from_ref(&x), &none)
            .is_ok()
    );
    assert!(matches!(
        mul.validate_invocation(
            &[x.clone(), f32_tensor(&[8])],
            std::slice::from_ref(&x),
            &none
        ),
        Err(OperatorError::ShapeMismatch { .. })
    ));
    // The scalar may only be the second operand.
    assert!(
        mul.validate_invocation(
            &[f32_tensor(&[1]), x.clone()],
            std::slice::from_ref(&x),
            &none
        )
        .is_err()
    );

    let moe = catalog
        .get(&OperatorId::magnetar(
            "moe-experts",
            1,
            OperatorFamily::LinearAlgebra,
        ))
        .unwrap();
    assert_eq!((moe.min_inputs, moe.inputs), (5, 7));

    for (operator, family, name, value) in [
        (
            "attention",
            OperatorFamily::Attention,
            "scale",
            OperatorAttributeValue::Float(1.0),
        ),
        (
            "rope",
            OperatorFamily::PositionEncoding,
            "partial_rotary_factor",
            OperatorAttributeValue::Float(0.25),
        ),
        (
            "gelu",
            OperatorFamily::Activation,
            "approximate",
            OperatorAttributeValue::String("tanh".into()),
        ),
        (
            "activation",
            OperatorFamily::Activation,
            "cap",
            OperatorAttributeValue::Float(30.0),
        ),
        (
            "activation",
            OperatorFamily::Activation,
            "factor",
            OperatorAttributeValue::Float(0.5),
        ),
        (
            "embedding",
            OperatorFamily::Tensor,
            "scale",
            OperatorAttributeValue::Float(2.0),
        ),
        (
            "moe-experts",
            OperatorFamily::LinearAlgebra,
            "activation",
            OperatorAttributeValue::String("gelu_tanh".into()),
        ),
    ] {
        let spec = catalog
            .get(&OperatorId::magnetar(operator, 1, family))
            .unwrap();
        let rule = spec
            .attributes
            .rules
            .get(name)
            .unwrap_or_else(|| panic!("{operator} defines {name}"));
        assert!(!rule.required, "{operator}.{name} is optional");
        assert_eq!(rule.kind, value.kind(), "{operator}.{name}");
    }
}

/// `dispatch-layered-model-forms`: only the optional forms a Kernel could
/// ignore need a declared feature; the baseline forms and the attributes'
/// default values need none.
#[test]
fn required_kernel_features_name_only_non_baseline_forms() {
    let attributes = |pairs: &[(&str, OperatorAttributeValue)]| {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let none = BTreeMap::new();
    assert!(required_kernel_features("attention", &none, 3).is_empty());
    assert!(required_kernel_features("rmsnorm", &none, 2).is_empty());
    assert!(required_kernel_features("rope", &none, 1).is_empty());
    assert!(required_kernel_features("moe-experts", &none, 5).is_empty());
    assert!(required_kernel_features("matmul", &none, 2).is_empty());
    assert_eq!(
        required_kernel_features(
            "attention",
            &attributes(&[("scale", OperatorAttributeValue::Float(1.0))]),
            3
        ),
        vec![ATTENTION_SCALE_FEATURE]
    );
    // A fourth input is a latent weight, unless it is the token selection.
    assert_eq!(
        required_kernel_features("attention", &none, 5),
        vec![ATTENTION_LATENT_KV_FEATURE]
    );
    assert_eq!(
        required_kernel_features(
            "attention",
            &attributes(&[("token_selection", OperatorAttributeValue::Boolean(true))]),
            4
        ),
        vec![ATTENTION_TOKEN_SELECTION_FEATURE]
    );
    // The n-gram embedding reads a whole table unless it says the third input
    // holds the rows the step reads.
    assert!(required_kernel_features("ngram-embedding", &none, 3).is_empty());
    assert_eq!(
        required_kernel_features(
            "ngram-embedding",
            &attributes(&[("gathered_rows", OperatorAttributeValue::Boolean(true))]),
            3
        ),
        vec![NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE]
    );
    assert!(
        required_kernel_features(
            "ngram-embedding",
            &attributes(&[("gathered_rows", OperatorAttributeValue::Boolean(false))]),
            3
        )
        .is_empty()
    );
    // The mixer's output gate is `silu` unless it says otherwise.
    for (kind, expected) in [
        (None, Vec::new()),
        (Some("silu"), Vec::new()),
        (Some("sigmoid"), vec![GATED_DELTA_SIGMOID_GATE_FEATURE]),
    ] {
        let given = kind
            .map(|kind| {
                attributes(&[(
                    "output_gate_type",
                    OperatorAttributeValue::String(kind.into()),
                )])
            })
            .unwrap_or_default();
        assert_eq!(
            required_kernel_features("gated-delta-mixer", &given, 12),
            expected,
            "output gate {kind:?}"
        );
    }
    assert_eq!(
        required_kernel_features(
            "embedding",
            &attributes(&[("scale", OperatorAttributeValue::Float(2.0))]),
            2
        ),
        vec![EMBEDDING_SCALE_FEATURE]
    );
    assert_eq!(
        required_kernel_features(
            "rmsnorm",
            &attributes(&[
                ("head_count", OperatorAttributeValue::Integer(2)),
                ("head_dimension", OperatorAttributeValue::Integer(4)),
            ]),
            1
        ),
        vec![RMSNORM_PER_HEAD_FEATURE, RMSNORM_WITHOUT_WEIGHT_FEATURE]
    );
    assert!(
        required_kernel_features(
            "rope",
            &attributes(&[("partial_rotary_factor", OperatorAttributeValue::Float(1.0))]),
            1
        )
        .is_empty()
    );
    assert_eq!(
        required_kernel_features(
            "rope",
            &attributes(&[("partial_rotary_factor", OperatorAttributeValue::Float(0.25))]),
            1
        ),
        vec![ROPE_PARTIAL_ROTARY_FEATURE]
    );
    assert!(
        required_kernel_features(
            "moe-experts",
            &attributes(&[("activation", OperatorAttributeValue::String("silu".into()))]),
            5
        )
        .is_empty()
    );
    assert_eq!(
        required_kernel_features(
            "moe-experts",
            &attributes(&[(
                "activation",
                OperatorAttributeValue::String("gelu_tanh".into())
            )]),
            6
        ),
        vec![MOE_EXPERTS_ACTIVATION_FEATURE, MOE_PER_EXPERT_SCALE_FEATURE]
    );
    let sigmoid = attributes(&[(
        "routing_scoring",
        OperatorAttributeValue::String("sigmoid".into()),
    )]);
    assert_eq!(
        required_kernel_features("moe-experts", &sigmoid, 6),
        vec![MOE_SIGMOID_ROUTING_FEATURE]
    );
    assert_eq!(
        required_kernel_features("moe-experts", &sigmoid, 7),
        vec![MOE_SIGMOID_ROUTING_FEATURE, MOE_PER_EXPERT_SCALE_FEATURE]
    );
    let relu_squared = attributes(&[
        (
            "activation",
            OperatorAttributeValue::String("relu_squared".into()),
        ),
        (
            "routing_scoring",
            OperatorAttributeValue::String("sigmoid".into()),
        ),
    ]);
    assert_eq!(
        required_kernel_features("moe-experts", &relu_squared, 5),
        vec![
            MOE_EXPERTS_ACTIVATION_FEATURE,
            MOE_RELU_SQUARED_FEATURE,
            MOE_SIGMOID_ROUTING_FEATURE,
        ]
    );
    assert_eq!(
        required_kernel_features("moe-experts", &relu_squared, 6),
        vec![
            MOE_EXPERTS_ACTIVATION_FEATURE,
            MOE_RELU_SQUARED_FEATURE,
            MOE_SIGMOID_ROUTING_FEATURE,
            MOE_PER_EXPERT_SCALE_FEATURE,
        ]
    );
    assert_eq!(
        required_kernel_features(
            "activation",
            &attributes(&[(
                "kind",
                OperatorAttributeValue::String("relu_squared".into())
            )]),
            1
        ),
        vec![ACTIVATION_RELU_SQUARED_FEATURE]
    );
    for name in [
        "routing_scale",
        "routing_group_count",
        "routing_group_selected",
        "routing_normalization",
    ] {
        assert_eq!(
            required_kernel_features(
                "moe-experts",
                &attributes(&[(name, OperatorAttributeValue::Boolean(false))]),
                5
            ),
            vec![MOE_SIGMOID_ROUTING_FEATURE]
        );
    }
}

/// `express-latent-attention-forms`: the value width, head-wise `concat`
/// and YaRN each need their Kernel feature; row `concat` needs none.
#[test]
fn latent_attention_forms_require_their_kernel_features() {
    let attributes = |pairs: &[(&str, OperatorAttributeValue)]| {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(
        required_kernel_features(
            "attention",
            &attributes(&[("value_head_dimension", OperatorAttributeValue::Integer(128))]),
            3
        ),
        vec![ATTENTION_VALUE_HEAD_DIMENSION_FEATURE]
    );
    assert!(required_kernel_features("concat", &BTreeMap::new(), 2).is_empty());
    assert_eq!(
        required_kernel_features(
            "concat",
            &attributes(&[("axis", OperatorAttributeValue::String("heads".into()))]),
            2
        ),
        vec![CONCAT_HEADS_FEATURE]
    );
    let mut yarn = BTreeMap::new();
    RopeYarnFrequencyScaling {
        factor: 40.0,
        original_context_length: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: 1.0,
        truncate: true,
    }
    .insert_attributes(&mut yarn);
    assert_eq!(
        required_kernel_features("rope", &yarn, 1),
        vec![ROPE_YARN_FREQUENCY_SCALING_FEATURE]
    );
    // YaRN attributes round-trip, and the banded parser refuses them.
    assert!(
        RopeYarnFrequencyScaling::from_attributes(&yarn)
            .unwrap()
            .is_some()
    );
    assert!(RopeBandedFrequencyScaling::from_attributes(&yarn).is_err());
}

#[test]
fn concat_across_heads_validates_its_widths() {
    let catalog = initial_operator_catalog();
    let concat = catalog
        .get(&OperatorId::magnetar("concat", 1, OperatorFamily::Tensor))
        .unwrap();
    let tensor = |dimensions: [u64; 2]| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(dimensions),
            DTypeDescriptor::portable(ComputeDType::Float32),
        )
    };
    let heads = |second: i64| {
        [
            ("axis", OperatorAttributeValue::String("heads".into())),
            ("head_count", OperatorAttributeValue::Integer(16)),
            ("second_head_count", OperatorAttributeValue::Integer(second)),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect::<BTreeMap<_, _>>()
    };
    // q = [q_nope | q_pe]: 16 heads of 128 and 16 of 64.
    assert!(
        concat
            .validate_invocation(
                &[tensor([5, 2048]), tensor([5, 1024])],
                &[tensor([5, 3072])],
                &heads(16)
            )
            .is_ok()
    );
    // k = [k_nope | k_pe]: one shared 64-wide head for all 16.
    assert!(
        concat
            .validate_invocation(
                &[tensor([5, 2048]), tensor([5, 64])],
                &[tensor([5, 3072])],
                &heads(1)
            )
            .is_ok()
    );
    for (inputs, output, attributes) in [
        // A wrong output width.
        (
            [tensor([5, 2048]), tensor([5, 64])],
            tensor([5, 2112]),
            heads(1),
        ),
        // Different row counts.
        (
            [tensor([5, 2048]), tensor([4, 64])],
            tensor([5, 3072]),
            heads(1),
        ),
        // A second input of neither 1 nor 16 heads.
        (
            [tensor([5, 2048]), tensor([5, 64])],
            tensor([5, 2560]),
            heads(4),
        ),
    ] {
        assert!(matches!(
            concat.validate_invocation(&inputs, &[output], &attributes),
            Err(OperatorError::ShapeMismatch { .. })
        ));
    }
    let unknown_axis = [(
        "axis".to_string(),
        OperatorAttributeValue::String("columns".into()),
    )]
    .into_iter()
    .collect::<BTreeMap<_, _>>();
    assert!(matches!(
        concat.validate_invocation(
            &[tensor([5, 2048]), tensor([5, 2048])],
            &[tensor([10, 2048])],
            &unknown_axis
        ),
        Err(OperatorError::OperatorAttributeInvalid { .. })
    ));
}

#[test]
fn qwen35_norm_offset_and_per_head_split_are_kernel_features() {
    let attributes = |pairs: &[(&str, OperatorAttributeValue)]| {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(
        required_kernel_features(
            "rmsnorm",
            &attributes(&[
                ("epsilon", OperatorAttributeValue::Float(1e-6)),
                ("weight_offset", OperatorAttributeValue::Float(1.0)),
            ]),
            2
        ),
        vec![RMSNORM_WEIGHT_OFFSET_FEATURE]
    );
    // A zero offset is the baseline form.
    assert!(
        required_kernel_features(
            "rmsnorm",
            &attributes(&[("weight_offset", OperatorAttributeValue::Float(0.0))]),
            2
        )
        .is_empty()
    );
    assert_eq!(
        required_kernel_features(
            "split",
            &attributes(&[("head_count", OperatorAttributeValue::Integer(8))]),
            1
        ),
        vec![SPLIT_PER_HEAD_FEATURE]
    );
    assert!(
        required_kernel_features(
            "split",
            &attributes(&[("head_count", OperatorAttributeValue::Integer(1))]),
            1
        )
        .is_empty()
    );

    let catalog = initial_operator_catalog();
    let tensor = |dimensions: &[u64]| {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(dimensions.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        )
    };
    let split = catalog
        .get(&OperatorId::magnetar("split", 1, OperatorFamily::Tensor))
        .unwrap();
    // Qwen3.5-0.8B's q_proj: 8 heads of [query 256 | gate 256].
    let heads = attributes(&[("head_count", OperatorAttributeValue::Integer(8))]);
    assert!(
        split
            .validate_invocation(
                &[tensor(&[5, 4096])],
                &[tensor(&[5, 2048]), tensor(&[5, 2048])],
                &heads
            )
            .is_ok()
    );
    for (input, output, attributes) in [
        // Blocks that do not split in half.
        (
            tensor(&[5, 24]),
            tensor(&[5, 12]),
            attributes(&[("head_count", OperatorAttributeValue::Integer(8))]),
        ),
        // A wrong output width.
        (tensor(&[5, 32]), tensor(&[5, 8]), heads.clone()),
        // A non-positive head count.
        (
            tensor(&[5, 32]),
            tensor(&[5, 16]),
            attributes(&[("head_count", OperatorAttributeValue::Integer(0))]),
        ),
    ] {
        assert!(
            split
                .validate_invocation(&[input], &[output.clone(), output], &attributes)
                .is_err()
        );
    }
    let rmsnorm = catalog
        .get(&OperatorId::magnetar(
            "rmsnorm",
            1,
            OperatorFamily::Normalization,
        ))
        .unwrap();
    let offset = |value: f64| {
        attributes(&[
            ("epsilon", OperatorAttributeValue::Float(1e-6)),
            ("weight_offset", OperatorAttributeValue::Float(value)),
        ])
    };
    assert!(
        rmsnorm
            .validate_invocation(
                &[tensor(&[2, 8]), tensor(&[8])],
                &[tensor(&[2, 8])],
                &offset(1.0)
            )
            .is_ok()
    );
    assert!(
        rmsnorm
            .validate_invocation(
                &[tensor(&[2, 8]), tensor(&[8])],
                &[tensor(&[2, 8])],
                &offset(f64::NAN)
            )
            .is_err()
    );
}

#[test]
fn attention_takes_the_inputs_its_attributes_name_and_no_others() {
    let catalog = initial_operator_catalog();
    let attention = catalog
        .get(&OperatorId::magnetar(
            "attention",
            1,
            OperatorFamily::Attention,
        ))
        .unwrap();
    let tensor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 8]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let validate = |count: usize, extra: &[(&str, OperatorAttributeValue)]| {
        let mut attributes = BTreeMap::from([
            ("head_count".into(), OperatorAttributeValue::Integer(2)),
            ("head_dimension".into(), OperatorAttributeValue::Integer(4)),
        ]);
        for (name, value) in extra {
            attributes.insert((*name).into(), value.clone());
        }
        attention.validate_invocation(
            &vec![tensor.clone(); count],
            std::slice::from_ref(&tensor),
            &attributes,
        )
    };
    let selection = ("token_selection", OperatorAttributeValue::Boolean(true));
    let no_selection = ("token_selection", OperatorAttributeValue::Boolean(false));
    let latent = ("latent_kv_width", OperatorAttributeValue::Integer(4));

    assert_eq!(validate(3, &[]), Ok(()));
    assert_eq!(validate(3, std::slice::from_ref(&no_selection)), Ok(()));
    assert_eq!(validate(4, std::slice::from_ref(&selection)), Ok(()));
    assert_eq!(validate(5, std::slice::from_ref(&latent)), Ok(()));
    assert_eq!(validate(5, &[latent.clone(), no_selection.clone()]), Ok(()));

    let refused = |attribute: &str, reason: &str| {
        Err(OperatorError::OperatorAttributeInvalid {
            attribute: attribute.into(),
            reason: reason.into(),
        })
    };
    let plain = "attention without token_selection or latent_kv_width takes 3 inputs, got";
    for extra in [&[][..], std::slice::from_ref(&no_selection)] {
        assert_eq!(
            validate(4, extra),
            refused("token_selection", &format!("{plain} 4"))
        );
        assert_eq!(
            validate(5, extra),
            refused("latent_kv_width", &format!("{plain} 5"))
        );
    }
    for count in [3, 5] {
        assert_eq!(
            validate(count, std::slice::from_ref(&selection)),
            refused(
                "token_selection",
                &format!("attention with token_selection takes 4 inputs, got {count}")
            )
        );
    }
    for count in [3, 4] {
        assert_eq!(
            validate(count, std::slice::from_ref(&latent)),
            refused(
                "latent_kv_width",
                &format!("attention with latent_kv_width takes 5 inputs, got {count}")
            )
        );
    }
    for count in [3, 4, 5] {
        assert_eq!(
            validate(count, &[selection.clone(), latent.clone()]),
            refused("token_selection", "does not combine with latent_kv_width")
        );
    }
}

/// The `attention` input gate matches the Operator's namespace as well as
/// its name (issue #595): a foreign Operator named `attention` keeps its own
/// input contract instead of inheriting the magnetar one.
#[test]
fn attention_input_gate_matches_the_magnetar_namespace() {
    let tensor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 8]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let foreign = OperatorSpec::new(
        OperatorId::new("acme", "attention", 1, OperatorFamily::Attention),
        4,
        1,
    )
    .with_dtype_contract(OperatorDTypeContract::new(TensorRole::Input, []));
    assert_eq!(
        foreign.validate_invocation(
            &vec![tensor.clone(); 4],
            std::slice::from_ref(&tensor),
            &BTreeMap::new(),
        ),
        Ok(())
    );
    let catalog = initial_operator_catalog();
    let attention = catalog
        .get(&OperatorId::magnetar(
            "attention",
            1,
            OperatorFamily::Attention,
        ))
        .unwrap();
    assert!(
        attention
            .validate_invocation(
                &vec![tensor.clone(); 4],
                std::slice::from_ref(&tensor),
                &BTreeMap::new(),
            )
            .is_err()
    );
}

/// `paged-attention` takes exactly Q, K and V: an input past them is refused
/// by arity whatever the attributes, so no unnamed input can reach a Kernel
/// and the `attention` gate does not apply (issue #595 decision, recorded on
/// the catalog entry).
#[test]
fn paged_attention_refuses_any_input_past_q_k_v() {
    let catalog = initial_operator_catalog();
    let paged = catalog
        .get(&OperatorId::magnetar(
            "paged-attention",
            1,
            OperatorFamily::Attention,
        ))
        .unwrap();
    let tensor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 8]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let attributes = BTreeMap::from([
        ("head_count".into(), OperatorAttributeValue::Integer(2)),
        ("head_dimension".into(), OperatorAttributeValue::Integer(4)),
    ]);
    assert_eq!(
        paged.validate_invocation(
            &vec![tensor.clone(); 3],
            std::slice::from_ref(&tensor),
            &attributes,
        ),
        Ok(())
    );
    for extra in [
        &[][..],
        &[("token_selection", OperatorAttributeValue::Boolean(true))][..],
        &[("latent_kv_width", OperatorAttributeValue::Integer(4))][..],
    ] {
        let mut named = attributes.clone();
        for (name, value) in extra {
            named.insert((*name).into(), value.clone());
        }
        assert_eq!(
            paged.validate_invocation(
                &vec![tensor.clone(); 4],
                std::slice::from_ref(&tensor),
                &named,
            ),
            Err(OperatorError::InputArityInvalid {
                expected: 3,
                actual: 4,
            })
        );
    }
}

/// The operators that run one decode step of several sessions: no attribute
/// carries a position, so one plan serves every step.
#[test]
fn by_row_operators_take_positions_and_stores_as_inputs() {
    let catalog = initial_operator_catalog();
    let row = |name: &str, family: OperatorFamily| {
        catalog
            .get(&OperatorId::magnetar(name, 1, family))
            .unwrap_or_else(|_| panic!("'{name}' is in the catalog"))
    };
    let rope = row("rope-by-row", OperatorFamily::PositionEncoding);
    let attention = row("attention-by-row", OperatorFamily::Attention);
    assert!(attention.memory.mutates_input);
    assert!(!rope.memory.mutates_input);

    let f32_tensor = |shape: &[u64]| {
        TensorDescriptor::new(
            ShapeDescriptor::new(shape.to_vec()),
            crate::DTypeDescriptor::portable(ComputeDType::Float32),
            LayoutDescriptor::Contiguous,
        )
    };
    let geometry = BTreeMap::from([
        ("head_count".to_string(), OperatorAttributeValue::Integer(2)),
        ("head_dimension".into(), OperatorAttributeValue::Integer(4)),
    ]);
    let inputs = |rows: u64| {
        let mut inputs = vec![f32_tensor(&[rows, 8]); 3];
        inputs.push(f32_tensor(&[rows]));
        inputs.extend(vec![f32_tensor(&[16, 8]); 2 * rows as usize]);
        inputs
    };
    let attend = |attributes: &BTreeMap<String, OperatorAttributeValue>, inputs: &[_]| {
        attention.validate_invocation(inputs, &[f32_tensor(&[1, 8])], attributes)
    };
    let most = ATTENTION_BY_ROW_MAX_ROWS as u64;
    for rows in [1, 2, most] {
        attend(&geometry, &inputs(rows)).unwrap_or_else(|error| panic!("{rows} rows: {error}"));
    }
    assert!(attend(&geometry, &inputs(most + 1)).is_err());
    assert!(attend(&geometry, &inputs(1)[..5]).is_err(), "no V store");
    for (name, value) in [
        ("position_offset", OperatorAttributeValue::Integer(3)),
        ("causal", OperatorAttributeValue::Boolean(true)),
        ("latent_kv_width", OperatorAttributeValue::Integer(8)),
    ] {
        let mut attributes = geometry.clone();
        attributes.insert(name.into(), value);
        assert!(attend(&attributes, &inputs(2)).is_err(), "{name}");
    }

    let turn = |name: &str, value: OperatorAttributeValue| {
        let attributes = BTreeMap::from([
            ("base".to_string(), OperatorAttributeValue::Float(10_000.0)),
            ("dimension".into(), OperatorAttributeValue::Integer(4)),
            (name.into(), value),
        ]);
        rope.validate_invocation(
            &[f32_tensor(&[2, 8]), f32_tensor(&[2])],
            &[f32_tensor(&[2, 8])],
            &attributes,
        )
    };
    turn("head_count", OperatorAttributeValue::Integer(2)).expect("rope's attributes");
    assert!(turn("position_offset", OperatorAttributeValue::Integer(3)).is_err());
}

/// A Kernel that ignores a frequency scaling never gets a node that asks for
/// it: the by-row form names each scheme.
#[test]
fn rope_by_row_names_every_scaling_a_kernel_must_honour() {
    let of = |operator: &str, name: &str, value: OperatorAttributeValue| {
        required_kernel_features(operator, &BTreeMap::from([(name.to_string(), value)]), 2)
    };
    let scheme = |value: &str| OperatorAttributeValue::String(value.into());
    assert!(required_kernel_features("rope-by-row", &BTreeMap::new(), 2).is_empty());
    assert_eq!(
        of(
            "rope-by-row",
            "frequency_scaling",
            scheme(RopeBandedFrequencyScaling::ATTRIBUTE_VALUE)
        ),
        vec![ROPE_BANDED_FREQUENCY_SCALING_FEATURE]
    );
    for (name, value) in [
        ("partial_rotary_factor", OperatorAttributeValue::Float(0.25)),
        ("frequency_scaling", scheme("yarn")),
    ] {
        let features = of("rope-by-row", name, value.clone());
        assert!(!features.is_empty(), "{name}");
        assert_eq!(features, of("rope", name, value));
    }
}
