//! Build real Component graph segments from the pinned loader's Olala plans.
//!
//! This validates graph construction only; no checkpoint payload is loaded.

use magnetar_component_olala::block_profile::MiniBlockProfile;
use magnetar_loader_huggingface::{
    olala_attention_weights::plan_pinned_mini_attention_weights,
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
    let manifest = include_str!("../../../magnetar-runtime/fixtures/components/qwen-real.component.wasm.magnetar-component.yaml")
        .replace("sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f", &digest.value)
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

fn non_mixer_name(suffix: &str) -> &str {
    match suffix {
        "mixer_proj.weight" => "mixer_proj",
        "gate_proj.weight" => "attention.gate_proj",
        "geodesic_mixer.scale" => "geodesic_mixer.scale",
        "geodesic_mixer.bias" => "geodesic_mixer.bias",
        "geodesic_mlp.scale" => "geodesic_mlp.scale",
        "geodesic_mlp.bias" => "geodesic_mlp.bias",
        "mlp.moe_gate.weight" => "moe.router",
        "mlp.expert_bias" => "moe.selection_bias",
        "mlp.down_proj.weight" => "moe.routed_down",
        "mlp.up_proj.weight" => "moe.routed_up",
        "mlp.experts.experts.weight" => "moe.experts_in",
        "mlp.experts.output_experts.weight" => "moe.experts_out",
        "mlp.shared_experts.fc_1.weight" => "moe.shared.in",
        "mlp.shared_experts.fc_2.weight" => "moe.shared.out",
        other => panic!("unexpected Olala block weight {other}"),
    }
}

#[test]
fn pinned_olala_loader_plans_build_mamba_and_attention_component_segments() {
    let profile = parse_pinned_mini_config(CONFIG).unwrap();
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    let block = MiniBlockProfile::from_huggingface_config(CONFIG).unwrap();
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
        let prefix = format!("model.layers.{layer}.");
        for spec in block.plan_layer(layer).unwrap().weights {
            let suffix = spec.checkpoint_name.strip_prefix(&prefix).unwrap();
            let name = format!("layers.{layer}.{}", non_mixer_name(suffix));
            let shape = spec.operator_shape.iter().map(|&n| n as u64).collect();
            assert!(weights.insert(name, shape).is_none());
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
        let missing = if layer == 1 {
            "mamba3.in_proj"
        } else {
            "attention.query"
        };
        weights.remove(&format!("layers.{layer}.{missing}"));
        let request = FirstNativeHistoryPrefillGraphRequest {
            architecture: &profile.architecture,
            weight_shapes: &weights,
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
