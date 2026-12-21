//! Cross-check the pinned loader's Olala graph profile against the Component.

use magnetar_component_olala::{
    LayerKind, LayerLayout, attention_profile::AttentionProfile, block_profile::MiniBlockProfile,
    mamba3_profile::Mamba3Profile,
};
use magnetar_loader_huggingface::{
    olala_attention_weights::plan_pinned_mini_attention_weights,
    olala_mamba_weights::plan_pinned_mini_mamba_weights, olala_profile::parse_pinned_mini_config,
};
use magnetar_runtime::GeodesicHybridMixer;
use std::collections::BTreeSet;

const CONFIG: &[u8] =
    include_bytes!("../../../components/olala/tests/fixtures/olala-mini.config.json");
const HEADER: &[u8] =
    include_bytes!("../../../loaders/huggingface/testdata/olala-mini/model.header");

#[test]
fn pinned_olala_loader_configuration_and_names_match_component_profiles() {
    let profile = parse_pinned_mini_config(CONFIG).unwrap();
    let architecture = &profile.architecture;
    let hybrid = architecture
        .decoder_extensions
        .geodesic_hybrid
        .as_ref()
        .unwrap();
    let layout = LayerLayout::from_huggingface_config(CONFIG).unwrap();
    let mamba = Mamba3Profile::from_huggingface_config(CONFIG).unwrap();
    let attention = AttentionProfile::from_huggingface_config(CONFIG).unwrap();
    let block = MiniBlockProfile::from_huggingface_config(CONFIG).unwrap();
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;

    assert_eq!(
        profile.max_positions as usize,
        attention.max_position_tokens
    );
    assert_eq!(architecture.hidden_size as usize, attention.hidden_size);
    assert_eq!(hybrid.max_positions, profile.max_positions);
    assert_eq!(hybrid.layers.len(), layout.layers().len());
    let a = hybrid.attention;
    assert_eq!(
        (
            a.query_heads as usize,
            a.signal_heads as usize,
            a.kv_heads as usize,
            a.head_dim as usize,
            a.rank as usize
        ),
        (
            attention.query_heads,
            attention.signal_heads,
            attention.kv_heads,
            attention.head_dim,
            attention.rank
        )
    );
    assert_eq!(
        (
            a.epsilon,
            a.zero_centered_norm,
            a.score_scale,
            a.softcap,
            Some(a.window_left as usize)
        ),
        (
            attention.epsilon,
            attention.zero_centered_norm,
            attention.score_scale,
            attention.softcap,
            attention.window_left
        )
    );
    assert!(a.round_bfloat16);
    let m = mamba.plan_sequence(0, 1).unwrap();
    let graph_mamba = hybrid.mamba3;
    assert_eq!(
        (
            graph_mamba.heads as usize,
            graph_mamba.head_dim as usize,
            graph_mamba.groups as usize,
            graph_mamba.rank as usize,
            graph_mamba.state_dim as usize,
            graph_mamba.angles as usize
        ),
        (m.heads, m.head_dim, m.groups, m.rank, m.state_dim, m.angles)
    );
    assert_eq!(
        (
            graph_mamba.epsilon,
            graph_mamba.decay_floor,
            graph_mamba.zero_centered_norm
        ),
        (m.epsilon, m.decay_floor, m.zero_centered_norm)
    );

    // These are the ordered graph weight edges emitted by the Olala Component.
    let mamba_names = [
        "in_proj",
        "in_proj_dyn",
        "dt_bias",
        "b_norm",
        "c_norm",
        "q_bias",
        "k_bias",
        "x_proj",
        "z_proj",
        "out_proj",
        "skip",
    ];
    let attention_names = [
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
    let mut names = BTreeSet::new();
    for (layer, (&graph_layer, &component_layer)) in
        hybrid.layers.iter().zip(layout.layers()).enumerate()
    {
        let block_plan = block.plan_layer(layer).unwrap();
        let moe = architecture.mixture_of_experts.unwrap();
        let routing = architecture.expert_routing.unwrap();
        assert_eq!(
            (
                moe.experts as usize,
                moe.experts_per_token as usize,
                hybrid.routed_input_size as usize,
                moe.expert_intermediate_size as usize,
                moe.shared_expert_intermediate_size.unwrap() as usize
            ),
            (
                block_plan.experts,
                block_plan.active_experts,
                block_plan.routed_input,
                block_plan.routed_intermediate,
                block_plan.shared_intermediate
            )
        );
        assert_eq!(
            routing.routed_scaling_factor,
            block_plan.routed_scaling_factor
        );
        match (graph_layer, component_layer) {
            (GeodesicHybridMixer::Mamba3, LayerKind::Mamba3) => {
                let specs = mamba.plan_sequence(layer, 1).unwrap().weights;
                let plans = plan_pinned_mini_mamba_weights(CONFIG, &inventory, layer).unwrap();
                assert_eq!(plans.len(), mamba_names.len());
                assert_eq!(plans.len(), specs.len());
                for ((plan, spec), name) in plans.iter().zip(&specs).zip(mamba_names) {
                    assert_eq!(plan.logical_name(), format!("layers.{layer}.mamba3.{name}"));
                    assert_eq!(plan.checkpoint_name(), spec.checkpoint_name);
                    assert_eq!(
                        plan.operator_shape(),
                        spec.operator_shape
                            .iter()
                            .map(|&n| n as u64)
                            .collect::<Vec<_>>()
                    );
                    assert!(names.insert(plan.logical_name().to_owned()));
                }
            }
            (GeodesicHybridMixer::DifferentialTpa, LayerKind::DifferentialTpaAttention) => {
                assert_eq!(
                    hybrid.attention_gate.unwrap().offset,
                    block_plan.attention_gate_bias.unwrap()
                );
                let specs = attention.weight_specs(layer).unwrap();
                let plans = plan_pinned_mini_attention_weights(CONFIG, &inventory, layer).unwrap();
                assert_eq!(plans.len(), attention_names.len());
                assert_eq!(plans.len(), specs.len());
                for ((plan, spec), name) in plans.iter().zip(&specs).zip(attention_names) {
                    assert_eq!(
                        plan.logical_name(),
                        format!("layers.{layer}.attention.{name}")
                    );
                    assert_eq!(plan.checkpoint_name(), spec.checkpoint_name);
                    assert_eq!(
                        plan.operator_shape(),
                        spec.operator_shape
                            .iter()
                            .map(|&n| n as u64)
                            .collect::<Vec<_>>()
                    );
                    assert!(names.insert(plan.logical_name().to_owned()));
                }
            }
            _ => panic!("loader and Component disagree on mixer at layer {layer}"),
        }
    }
    assert_eq!(names.len(), 36 * 11);
}
