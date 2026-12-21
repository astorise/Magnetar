//! Optional real-weight Olala differential-attention comparison.

use magnetar_component_olala::attention_profile::AttentionProfile;
use magnetar_loader_huggingface::olala_attention_weights::{
    OlalaAttentionWeightPlan, plan_pinned_mini_attention_weights,
};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionIngestionError, ProductionPayloadRange,
};
use magnetar_runtime::{
    HostTensor, ModelDType, ModelTensorMetadata, OperatorAttributeValue, operator_semantics,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};

const CONFIG: &[u8] =
    include_bytes!("../../../components/olala/tests/fixtures/olala-mini.config.json");

fn checked_plans(
    profile: &AttentionProfile,
    tensors: &[ModelTensorMetadata],
    layer: usize,
) -> Vec<OlalaAttentionWeightPlan> {
    let specs = profile.weight_specs(layer).unwrap();
    let plans = plan_pinned_mini_attention_weights(CONFIG, tensors, layer).unwrap();
    assert_eq!(plans.len(), specs.len());
    for (plan, spec) in plans.iter().zip(&specs) {
        assert_eq!(plan.checkpoint_name(), spec.checkpoint_name);
        assert_eq!(
            plan.checkpoint_shape(),
            spec.checkpoint_shape
                .iter()
                .map(|&n| n as u64)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            plan.operator_shape(),
            spec.operator_shape
                .iter()
                .map(|&n| n as u64)
                .collect::<Vec<_>>()
        );
        let dtype = if spec.checkpoint_name.ends_with("softmax_scaler") {
            ModelDType::F32
        } else {
            ModelDType::Bf16
        };
        assert_eq!(plan.storage_dtype(), dtype);
    }
    plans
}

#[test]
fn pinned_olala_loader_and_component_agree_on_attention_weight_plans() {
    let profile = AttentionProfile::from_huggingface_config(CONFIG).unwrap();
    let header = include_bytes!("../../../loaders/huggingface/testdata/olala-mini/model.header");
    assert_eq!(
        Sha256::digest(header)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"
    );
    let tensors = magnetar_format_safetensors::parse_header(header, 13_579_677_592)
        .unwrap()
        .tensors;
    assert_eq!(profile.attention_layers.len(), 7);
    for &layer in &profile.attention_layers {
        assert_eq!(checked_plans(&profile, &tensors, layer).len(), 11);
    }
}

struct CheckpointRegions<'a> {
    f32: &'a [u8],
    bf16: &'a [u8],
}

impl ProductionArtifactPayloadSource for CheckpointRegions<'_> {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        let (base, bytes) = if range.identity.ends_with("softmax_scaler") {
            (55_829_544, self.f32)
        } else {
            (11_481_542_688, self.bf16)
        };
        let invalid = || ProductionIngestionError::MalformedMetadata {
            reason: "attention tensor is outside the verified checkpoint ranges".into(),
        };
        let start = range
            .offset
            .checked_sub(base)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(invalid)?;
        let length = usize::try_from(range.length).map_err(|_| invalid())?;
        let end = start.checked_add(length).ok_or_else(invalid)?;
        bytes
            .get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(invalid)
    }
}

fn checked(path: &Path, expected: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(digest, expected);
    bytes
}

fn values(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let (chunks, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty());
    chunks
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut maximum = 0.0_f32;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let difference = (actual - expected).abs();
        maximum = maximum.max(difference);
        assert!(
            difference <= 7e-5 + 1e-5 * expected.abs(),
            "{label}[{index}]: {actual} != {expected} (error {difference})"
        );
    }
    eprintln!("{label}: maximum absolute error {maximum}");
}

/// No checkpoint data is checked in; see the fixture README for generation.
#[test]
#[ignore = "requires pinned Olala attention byte ranges and PyTorch reference"]
fn real_olala_attention_weights_match_pytorch_in_f32() {
    let root = std::env::var_os("MAGNETAR_OLALA_ATTENTION_DIR")
        .expect("set MAGNETAR_OLALA_ATTENTION_DIR to the reference directory");
    let root = Path::new(&root);
    let header = checked(
        &root.join("olala-header.bin"),
        "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5",
    );
    let f32_range = checked(
        &root.join("olala-attention-layer4-f32.bin"),
        "589d98523668c2226beea57b4e69d073b8bd88d686672a32b1798d07c03366eb",
    );
    let bf16_range = checked(
        &root.join("olala-attention-layer4-bf16.bin"),
        "90c8e3ac8d85c7e17d0bb8370d9d41cd66fa656996ab0322a42b467a8e94d03f",
    );
    let tensors = magnetar_format_safetensors::parse_header(&header, 13_579_677_592)
        .unwrap()
        .tensors;
    let profile = AttentionProfile::from_huggingface_config(CONFIG).unwrap();
    let plans = checked_plans(&profile, &tensors, 4);
    let source = CheckpointRegions {
        f32: &f32_range,
        bf16: &bf16_range,
    };
    let weights: Vec<HostTensor> = plans
        .iter()
        .map(|plan| plan.read_f32(&source).unwrap())
        .collect();
    let reference = root.join("olala-attention-reference");
    let hidden = values(&reference.join("input.f32"));
    assert_eq!(hidden.len(), 4 * profile.hidden_size);
    let run = |start: usize, tokens: usize, state: Option<&[HostTensor]>| {
        let plan = profile.plan_sequence(4, tokens, start).unwrap();
        let mut tensors = vec![
            HostTensor::new(
                [tokens as u64, profile.hidden_size as u64],
                hidden[start * profile.hidden_size..(start + tokens) * profile.hidden_size]
                    .to_vec(),
            )
            .unwrap(),
        ];
        if let Some(state) = state {
            tensors.extend_from_slice(state);
        } else {
            for shape in &plan.input_shapes[1..5] {
                tensors.push(
                    HostTensor::new(
                        shape.iter().map(|&n| n as u64).collect::<Vec<_>>(),
                        vec![0.0; shape.iter().product()],
                    )
                    .unwrap(),
                );
            }
        }
        tensors.push(
            HostTensor::new(
                [tokens as u64],
                (start..start + tokens)
                    .map(|position| position as f32)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        tensors.extend_from_slice(&weights);
        let mut attrs = BTreeMap::new();
        for (name, value) in [
            ("query_heads", profile.query_heads),
            ("kv_heads", profile.kv_heads),
            ("head_dim", profile.head_dim),
            ("rank", profile.rank),
            ("past_length", start),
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
        let config =
            operator_semantics::projected_differential_attention_from_attributes(&attrs).unwrap();
        operator_semantics::projected_differential_attention(&tensors, config).unwrap()
    };
    let compare = |name: &str, actual: &[HostTensor; 5]| {
        for (index, suffix) in ["output", "raw_key", "raw_value", "keys", "values"]
            .iter()
            .enumerate()
        {
            close(
                &actual[index].data,
                &values(&reference.join(format!("{name}.{suffix}.f32"))),
                &format!("{name} {suffix}"),
            );
        }
    };
    compare("full", &run(0, 4, None));
    let prefill = run(0, 2, None);
    compare("prefill", &prefill);
    let mut state = prefill[1..].to_vec();
    for index in 0..2 {
        let output = run(index + 2, 1, Some(&state));
        compare(&format!("decode{index}"), &output);
        state = output[1..].to_vec();
    }
}
