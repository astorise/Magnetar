//! Cross-check the Olala windowed plan against the portable CPU operator.

use magnetar_component_olala::attention_profile::{AttentionInvocationPlan, AttentionProfile};
use magnetar_runtime::{
    ComputeDType, DTypeDescriptor, HostTensor, OperatorAttributeValue, OperatorFamily, OperatorId,
    ShapeDescriptor, TensorDescriptor, initial_operator_catalog, operator_semantics,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn attributes(
    profile: &AttentionProfile,
    plan: &AttentionInvocationPlan,
) -> BTreeMap<String, OperatorAttributeValue> {
    let mut attrs = BTreeMap::new();
    for (name, value) in [
        ("query_heads", profile.query_heads),
        ("kv_heads", profile.kv_heads),
        ("head_dim", profile.head_dim),
        ("rank", profile.rank),
        ("past_length", plan.past_length),
        ("window_left", plan.window_left.unwrap()),
    ] {
        attrs.insert(name.into(), OperatorAttributeValue::Integer(value as i64));
    }
    for (name, value) in [
        ("epsilon", plan.epsilon),
        ("scale", plan.score_scale),
        ("softcap", plan.softcap),
    ] {
        attrs.insert(name.into(), OperatorAttributeValue::Float(value));
    }
    attrs.insert(
        "zero_centered_norm".into(),
        OperatorAttributeValue::Boolean(plan.zero_centered_norm),
    );
    attrs.insert(
        "round_bfloat16".into(),
        OperatorAttributeValue::Boolean(plan.round_bfloat16),
    );
    attrs
}

fn descriptor(shape: &[usize]) -> TensorDescriptor {
    TensorDescriptor::materialized(
        ShapeDescriptor::new(shape.iter().map(|&n| n as u64).collect::<Vec<_>>()),
        DTypeDescriptor::portable(ComputeDType::Float32),
    )
}

fn validate_plan(profile: &AttentionProfile, plan: &AttentionInvocationPlan) {
    let catalog = initial_operator_catalog();
    let operator = catalog
        .get(&OperatorId::magnetar(
            plan.operator,
            1,
            OperatorFamily::Attention,
        ))
        .unwrap();
    let inputs: Vec<_> = plan
        .input_shapes
        .iter()
        .map(|shape| descriptor(shape))
        .collect();
    let outputs: Vec<_> = plan
        .output_shapes
        .iter()
        .map(|shape| descriptor(shape))
        .collect();
    operator
        .validate_invocation(&inputs, &outputs, &attributes(profile, plan))
        .unwrap();
}

fn values(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn tensor(shape: &[usize], data: Vec<f32>) -> HostTensor {
    HostTensor::new(shape.iter().map(|&n| n as u64).collect::<Vec<_>>(), data).unwrap()
}

fn close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 4e-6 + 1e-6 * expected.abs(),
            "{label}[{index}]: {actual} != {expected}"
        );
    }
}

#[test]
fn olala_windowed_plans_execute_the_pinned_upstream_attention_fixture() {
    let mut config: Value = serde_json::from_slice(include_bytes!(
        "../../../components/olala/tests/fixtures/olala-mini.config.json"
    ))
    .unwrap();
    for (name, value) in [
        ("hidden_size", json!(5)),
        ("num_attention_heads", json!(8)),
        ("num_signal_heads_diff", json!(6)),
        ("head_dim", json!(4)),
        ("tpa_rank", json!(3)),
        ("max_position_embeddings", json!(100)),
        ("slw_wsize", json!(3)),
        ("softcap_attn", json!(1.4)),
    ] {
        config[name] = value;
    }
    let profile =
        AttentionProfile::from_huggingface_config(&serde_json::to_vec(&config).unwrap()).unwrap();
    let reference: Value = serde_json::from_slice(include_bytes!(
        "../../../magnetar-runtime/fixtures/olala-projected-attention-reference.json"
    ))
    .unwrap();
    let hidden = values(&reference["hidden"]);
    let weights = &reference["weights"];
    let names = [
        "query",
        "a_key",
        "b_key",
        "a_value",
        "b_value",
        "shift_key",
        "shift_value",
        "lambda",
        "q_norm",
        "k_norm",
        "softmax_scaler",
    ];
    let mut state: Option<[HostTensor; 4]> = None;
    for case in reference["chunks"].as_array().unwrap() {
        let start = case["start"].as_u64().unwrap() as usize;
        let end = case["end"].as_u64().unwrap() as usize;
        let plan = profile
            .plan_windowed_sequence(4, end - start, start)
            .unwrap();
        assert_eq!(plan.position_offset, start);
        validate_plan(&profile, &plan);

        let mut inputs = vec![tensor(
            &plan.input_shapes[0],
            hidden[start * profile.hidden_size..end * profile.hidden_size].to_vec(),
        )];
        let previous = state.take().unwrap_or_else(|| {
            std::array::from_fn(|index| {
                let shape = &plan.input_shapes[index + 1];
                tensor(shape, vec![0.0; shape.iter().product()])
            })
        });
        inputs.extend(previous);
        inputs.push(tensor(
            &plan.input_shapes[5],
            (start..end).map(|position| position as f32).collect(),
        ));
        for (index, name) in names.iter().enumerate() {
            inputs.push(tensor(
                &plan.input_shapes[index + 6],
                values(&weights[*name]),
            ));
        }
        let config = operator_semantics::projected_differential_attention_from_attributes(
            &attributes(&profile, &plan),
        )
        .unwrap();
        let output =
            operator_semantics::windowed_projected_differential_attention(&inputs, config).unwrap();
        for (actual, shape) in output.iter().zip(&plan.output_shapes) {
            assert_eq!(
                actual.shape,
                shape.iter().map(|&n| n as u64).collect::<Vec<_>>()
            );
        }
        for (index, name) in ["output", "raw_key", "raw_value"].iter().enumerate() {
            close(&output[index].data, &values(&case[*name]), name);
        }
        let retained_elements = end.min(3) * profile.kv_heads * profile.head_dim;
        for (index, name) in ["keys", "values"].iter().enumerate() {
            let full_history = values(&case[*name]);
            close(
                &output[index + 3].data,
                &full_history[full_history.len() - retained_elements..],
                name,
            );
        }
        state = Some([
            output[1].clone(),
            output[2].clone(),
            output[3].clone(),
            output[4].clone(),
        ]);
    }
}

#[test]
fn published_olala_windowed_plan_matches_the_runtime_catalog_at_the_context_limit() {
    let profile = AttentionProfile::from_huggingface_config(include_bytes!(
        "../../../components/olala/tests/fixtures/olala-mini.config.json"
    ))
    .unwrap();
    for (position, tokens) in [(0, 3), (32_767, 3), (99_999, 1)] {
        let plan = profile.plan_windowed_sequence(4, tokens, position).unwrap();
        validate_plan(&profile, &plan);
        assert_eq!(plan.position_offset, position);
        assert_eq!(plan.past_length, position.min(32_768));
        assert_eq!(plan.output_shapes[3][0], (position + tokens).min(32_768));
    }
    assert!(profile.plan_windowed_sequence(4, 1, 100_000).is_err());
}
