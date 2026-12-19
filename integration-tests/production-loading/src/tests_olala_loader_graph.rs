//! Build real Component graph segments from the pinned loader's Olala plans.
//!
//! The full-size profile is used for graph construction only. The separate
//! tiny synthetic checkpoint supplies the Runtime CPU test's weight bytes.

use magnetar_loader_huggingface::{
    olala_attention_weights::plan_pinned_mini_attention_weights,
    olala_block_weights::plan_pinned_mini_block_weights,
    olala_mamba_weights::plan_pinned_mini_mamba_weights, olala_profile::parse_pinned_mini_config,
};
use magnetar_runtime::{
    ComponentDigest, ComponentTrustStore, FirstNativeHistoryPrefillGraphRequest, ModelComponentId,
    ModelComponentIdentity, ModelComponentImplementationKind, ModelComponentVersion, TensorEdgeId,
    build_first_native_history_prefill_graph_from_named_component,
    register_inference_component_artifact,
};
use std::collections::BTreeMap;

const CONFIG: &[u8] =
    include_bytes!("../../../components/olala/tests/fixtures/olala-mini.config.json");
const HEADER: &[u8] =
    include_bytes!("../../../loaders/huggingface/testdata/olala-mini/model.header");

fn component() -> (ComponentDigest, ModelComponentIdentity) {
    let bytes = include_bytes!(
        "../../../magnetar-runtime/fixtures/components/olala-hybrid-history.component.wasm"
    );
    let digest = ComponentDigest::sha256(bytes);
    let manifest = include_str!(
        "../../../magnetar-runtime/fixtures/components/qwen-1.14.0-template.magnetar-component.yaml"
    )
    .replace(
        "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
        &digest.value,
    )
    .replace("magnetar.qwen.real", "magnetar.olala.loader-profile-test")
    .replace("qwen-model-component", "olala-model-component")
    .replace("    - qwen2\r\n", "    - olala\r\n")
    .replace("    - qwen2\n", "    - olala\n")
    .replace("1.14.0", "1.19.0");
    register_inference_component_artifact(
        bytes.to_vec(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();
    let identity = ModelComponentIdentity::new(
        ModelComponentId::new("olala-loader-profile-test").unwrap(),
        ModelComponentVersion::new(1, 0, 0),
        ModelComponentImplementationKind::WebAssemblyComponent,
    )
    .trusted()
    .with_architecture_family("olala");
    (digest, identity)
}

#[test]
fn pinned_olala_loader_plans_build_mamba_and_attention_component_segments() {
    let profile = parse_pinned_mini_config(CONFIG).unwrap();
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    let (digest, identity) = component();

    for (layer, operator, recurrent_count, history_count) in [
        (1_usize, "mamba3-mixer", 4, 0),
        (4_usize, "windowed-projected-differential-attention", 2, 2),
    ] {
        let mut weights = BTreeMap::new();
        if layer == 1 {
            for plan in plan_pinned_mini_mamba_weights(CONFIG, &inventory, layer).unwrap() {
                assert!(
                    weights
                        .insert(
                            plan.logical_name().to_owned(),
                            plan.operator_shape().to_vec()
                        )
                        .is_none()
                );
            }
        } else {
            for plan in plan_pinned_mini_attention_weights(CONFIG, &inventory, layer).unwrap() {
                assert!(
                    weights
                        .insert(
                            plan.logical_name().to_owned(),
                            plan.operator_shape().to_vec()
                        )
                        .is_none()
                );
            }
        }
        for plan in plan_pinned_mini_block_weights(CONFIG, &inventory, layer).unwrap() {
            assert!(
                weights
                    .insert(
                        plan.logical_name().to_owned(),
                        plan.operator_shape().to_vec()
                    )
                    .is_none()
            );
        }
        let request = FirstNativeHistoryPrefillGraphRequest {
            architecture: &profile.architecture,
            weight_shapes: &weights,
            identity: &identity,
            sequence_length: 2,
            cached_token_count: 2,
            max_positions: profile.max_positions,
            segment: Some((layer as u32, layer as u32 + 1)),
        };
        let graph =
            build_first_native_history_prefill_graph_from_named_component(&digest, &request)
                .unwrap();
        assert!(
            graph
                .nodes
                .values()
                .any(|node| node.operator.name() == operator)
        );
        assert_eq!(
            graph.recurrent_state_bindings().unwrap().len(),
            recurrent_count
        );
        assert_eq!(graph.kv_history_bindings().unwrap().len(), history_count);
        for (name, shape) in &weights {
            let edge = &graph.edges[&TensorEdgeId::new(format!("weight.{name}"))];
            assert_eq!(&edge.descriptor.shape.dimensions, shape, "{name}");
        }
        let missing_mixer = if layer == 1 {
            "mamba3.in_proj"
        } else {
            "attention.query"
        };
        for missing in [missing_mixer, "moe.router"] {
            let mut incomplete = weights.clone();
            assert!(
                incomplete
                    .remove(&format!("layers.{layer}.{missing}"))
                    .is_some()
            );
            let request = FirstNativeHistoryPrefillGraphRequest {
                architecture: &profile.architecture,
                weight_shapes: &incomplete,
                identity: &identity,
                sequence_length: 2,
                cached_token_count: 2,
                max_positions: profile.max_positions,
                segment: Some((layer as u32, layer as u32 + 1)),
            };
            assert!(
                build_first_native_history_prefill_graph_from_named_component(&digest, &request)
                    .is_err()
            );
        }
    }
}

#[test]
fn tiny_olala_checkpoint_matches_the_runtime_inventory_and_upstream_weights() {
    let bytes = include_bytes!("../../../magnetar-runtime/fixtures/olala-tiny.safetensors");
    let checkpoint = magnetar_format_safetensors::parse(bytes).unwrap();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../magnetar-runtime/fixtures/olala-hybrid-reference.json"
    ))
    .unwrap();
    let weights = reference["weights"].as_object().unwrap();
    assert_eq!(checkpoint.tensors.len(), weights.len());
    // The CPU fixture consumes contiguous, name-sorted F32 payloads. Validate
    // that contract here with the real format parser and per-tensor digests.
    let mut offset = 0;
    for tensor in checkpoint.tensors {
        let expected = &weights[&tensor.name];
        let shape: Vec<u64> = serde_json::from_value(expected["shape"].clone()).unwrap();
        let data: Vec<f32> = serde_json::from_value(expected["data"].clone()).unwrap();
        let payload: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(tensor.storage_dtype, magnetar_runtime::ModelDType::F32);
        assert_eq!(tensor.shape, shape, "{}", tensor.name);
        assert_eq!(tensor.offset_bytes, Some(offset), "{}", tensor.name);
        assert_eq!(tensor.size_bytes, Some(payload.len() as u64));
        assert_eq!(
            tensor.digest,
            Some(magnetar_runtime::ModelDigest::sha256(&payload)),
            "{}",
            tensor.name
        );
        offset += payload.len() as u64;
    }
}
