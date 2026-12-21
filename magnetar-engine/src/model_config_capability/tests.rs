//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::{DecoderExtensions, DifferentialOutputGate, DifferentialTpaConfig, Mamba3MixerConfig};

fn sample_config() -> ModelArchitectureConfig {
    ModelArchitectureConfig {
        hidden_size: 896,
        intermediate_size: 4864,
        num_hidden_layers: 24,
        num_attention_heads: 14,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size: 151936,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling_factor: None,
        rope_frequency_scaling: None,
        rope_layers: None,
        hidden_activation: None,
        tie_word_embeddings: true,
        attention_bias: true,
        mixture_of_experts: None,
        layer_layout: None,
        final_logit_softcapping: None,
        per_layer_input_size: None,
        latent_attention: None,
        moe_layers: None,
        expert_routing: None,
        linear_attention: None,
        norm_weight_offset: None,
        attention_output_gate: false,
        decoder_extensions: Default::default(),
        bos_token_id: None,
        eos_token_id: Some(151643),
    }
}

#[test]
fn mamba2_hybrid_is_exposed_and_must_be_read_by_each_instance() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.num_hidden_layers = 3;
    config.rope_layers = Some(vec![false; 3]);
    config.hidden_activation = Some("relu_squared".into());
    config.decoder_extensions.mamba2_hybrid = Some(Mamba2HybridConfig {
        layers: vec![
            HybridDecoderBlock::Mamba2,
            HybridDecoderBlock::Attention,
            HybridDecoderBlock::DenseMlp,
        ],
        heads: 4,
        head_dim: 8,
        groups: 2,
        state_dim: 3,
        conv_kernel: 4,
        epsilon: 1e-5,
        dt_min: 0.01,
        dt_max: Some(0.5),
        conv_bias: true,
        linear_bias: false,
    });
    config.validate().unwrap();
    capability.bind_config("hybrid", config.clone());
    capability.bind_config("other", config);
    capability.call("hybrid", "hidden-activation", &[]).unwrap();
    capability.call("hybrid", "rope-layers", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("hybrid"),
        vec!["mamba2-hybrid"]
    );

    let values = capability.call("hybrid", "mamba2-hybrid", &[]).unwrap();
    let [ComponentValue::Option(Some(value))] = values.as_slice() else {
        panic!("missing hybrid configuration")
    };
    let ComponentValue::Record(fields) = value.as_ref() else {
        panic!("invalid hybrid configuration")
    };
    assert_eq!(
        fields[0],
        (
            "layers".into(),
            ComponentValue::List(vec![
                ComponentValue::Enum("mamba2".into()),
                ComponentValue::Enum("attention".into()),
                ComponentValue::Enum("dense-mlp".into()),
            ])
        )
    );
    assert_eq!(fields[1], ("heads".into(), ComponentValue::U32(4)));
    assert_eq!(fields[2], ("head-dimension".into(), ComponentValue::S64(8)));
    assert_eq!(
        fields[4],
        ("state-dimension".into(), ComponentValue::S64(3))
    );
    assert_eq!(fields[7], ("dt-min".into(), ComponentValue::F64(0.01)));
    assert_eq!(
        fields[8],
        (
            "dt-max".into(),
            ComponentValue::Option(Some(Box::new(ComponentValue::F64(0.5))))
        )
    );
    assert_eq!(fields[9], ("conv-bias".into(), ComponentValue::Bool(true)));
    assert_eq!(
        fields[10],
        ("linear-bias".into(), ComponentValue::Bool(false))
    );
    assert!(capability.unread_declared_features("hybrid").is_empty());
    assert!(
        capability
            .unread_declared_features("other")
            .contains(&"mamba2-hybrid")
    );

    capability.bind_config("plain", sample_config());
    assert_eq!(
        capability.call("plain", "mamba2-hybrid", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
}

#[test]
fn geodesic_hybrid_and_expert_configuration_must_be_read_per_instance() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.hidden_size = 8;
    config.intermediate_size = 12;
    config.num_hidden_layers = 2;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 1;
    config.head_dim = 2;
    config.attention_bias = false;
    config.hidden_activation = Some("relu_squared".into());
    config.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 6,
        shared_expert_intermediate_size: Some(8),
        normalize_top_k: true,
    });
    config.expert_routing = Some(ExpertRoutingConfig {
        scoring: ExpertScoring::Sigmoid,
        groups: None,
        routed_scaling_factor: 1.0,
        selection_bias: true,
        normalization: Some(ExpertNormalization::MultipleExperts),
        shared_expert_gated: false,
    });
    config.decoder_extensions.geodesic_hybrid = Some(GeodesicHybridConfig {
        layers: vec![
            GeodesicHybridMixer::Mamba3,
            GeodesicHybridMixer::DifferentialTpa,
        ],
        mamba3: Mamba3MixerConfig {
            heads: 4,
            head_dim: 4,
            groups: 1,
            rank: 2,
            state_dim: 8,
            angles: 2,
            epsilon: 0.125,
            decay_floor: 0.25,
            zero_centered_norm: true,
        },
        attention: DifferentialTpaConfig {
            query_heads: 4,
            signal_heads: 3,
            kv_heads: 1,
            head_dim: 2,
            rank: 2,
            epsilon: 0.125,
            zero_centered_norm: false,
            score_scale: 0.5,
            softcap: 0.0,
            window_left: 0,
            round_bfloat16: true,
        },
        attention_gate: Some(DifferentialOutputGate {
            activation: DifferentialGateActivation::Sigmoid,
            offset: -0.5,
        }),
        routed_input_size: 4,
        embedding_l2_epsilon: 0.125,
        max_positions: 128,
    });
    config.validate().unwrap();
    capability.bind_config("hybrid", config.clone());
    capability.bind_config("other", config);
    assert_eq!(
        capability.unread_declared_features("hybrid"),
        vec![
            "geodesic-hybrid",
            "mixture-of-experts",
            "expert-routing",
            "hidden-activation",
            "expert-normalization"
        ]
    );
    let values = capability.call("hybrid", "geodesic-hybrid", &[]).unwrap();
    let [ComponentValue::Option(Some(value))] = values.as_slice() else {
        panic!("missing geodesic hybrid configuration")
    };
    let ComponentValue::Record(fields) = value.as_ref() else {
        panic!("invalid geodesic hybrid configuration")
    };
    assert_eq!(
        fields[0].1,
        ComponentValue::List(vec![
            ComponentValue::Enum("mamba3".into()),
            ComponentValue::Enum("differential-tpa".into()),
        ])
    );
    let ComponentValue::Record(mamba) = &fields[1].1 else {
        panic!("missing mixer")
    };
    assert_eq!(mamba[5], ("angles".into(), ComponentValue::S64(2)));
    let ComponentValue::Record(attention) = &fields[2].1 else {
        panic!("missing attention")
    };
    assert_eq!(attention[9], ("window-left".into(), ComponentValue::S64(0)));
    assert_eq!(
        attention[10],
        ("round-bfloat16".into(), ComponentValue::Bool(true))
    );
    let ComponentValue::Option(Some(gate)) = &fields[3].1 else {
        panic!("missing gate")
    };
    assert_eq!(
        gate.as_ref(),
        &ComponentValue::Record(vec![
            ("activation".into(), ComponentValue::Enum("sigmoid".into())),
            ("offset".into(), ComponentValue::F64(-0.5)),
        ])
    );
    assert_eq!(
        fields[4],
        ("routed-input-size".into(), ComponentValue::S64(4))
    );
    assert_eq!(
        fields[6],
        ("max-positions".into(), ComponentValue::S64(128))
    );
    for operation in [
        "mixture-of-experts",
        "expert-routing",
        "hidden-activation",
        "expert-normalization",
    ] {
        capability.call("hybrid", operation, &[]).unwrap();
    }
    assert!(capability.unread_declared_features("hybrid").is_empty());
    assert!(
        capability
            .unread_declared_features("other")
            .contains(&"geodesic-hybrid")
    );
    assert!(
        capability
            .call("hybrid", "geodesic-hybrid", &[ComponentValue::U32(1)])
            .is_err()
    );
    let mut plain = sample_config();
    plain.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 6,
        shared_expert_intermediate_size: None,
        normalize_top_k: true,
    });
    capability.bind_config("plain", plain);
    assert_eq!(
        capability.call("plain", "geodesic-hybrid", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    assert!(
        !capability
            .unread_declared_features("plain")
            .contains(&"mixture-of-experts")
    );
}

#[test]
fn encoder_configuration_is_validated_bound_per_instance_and_must_be_read() {
    let capability = ModelConfigCapability::new();
    let mut architecture = sample_config();
    architecture.hidden_size = 8;
    architecture.intermediate_size = 12;
    architecture.num_hidden_layers = 2;
    architecture.num_attention_heads = 2;
    architecture.num_key_value_heads = 2;
    architecture.head_dim = 4;
    architecture.vocab_size = 24;
    architecture.attention_bias = false;
    architecture.hidden_activation = Some("gelu".into());
    let encoder = EncoderGraphConfig {
        norm_epsilon: 1e-5,
        max_positions: 64,
        norm_bias: false,
        attention_bias: false,
        mlp_bias: true,
        layers: vec![
            EncoderLayerConfig {
                local_radius: None,
                rope_theta: 160_000.0,
                attention_normalization: false,
            },
            EncoderLayerConfig {
                local_radius: Some(2),
                rope_theta: 10_000.0,
                attention_normalization: true,
            },
        ],
    };
    assert!(
        capability
            .bind_encoder_config("missing", encoder.clone())
            .is_err()
    );
    capability.bind_config("first", architecture.clone());
    capability.bind_config("second", architecture.clone());
    capability
        .bind_encoder_config("first", encoder.clone())
        .unwrap();
    capability.call("first", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("first"),
        vec!["encoder-config"]
    );
    assert_eq!(
        capability.call("second", "encoder-config", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    let values = capability.call("first", "encoder-config", &[]).unwrap();
    let [ComponentValue::Option(Some(value))] = values.as_slice() else {
        panic!("missing encoder configuration")
    };
    let ComponentValue::Record(fields) = value.as_ref() else {
        panic!("invalid encoder configuration record")
    };
    assert_eq!(
        fields[0],
        ("norm-epsilon".into(), ComponentValue::F64(1e-5))
    );
    assert_eq!(fields[1], ("max-positions".into(), ComponentValue::S64(64)));
    assert_eq!(fields[4], ("mlp-bias".into(), ComponentValue::Bool(true)));
    let ComponentValue::List(layers) = &fields[5].1 else {
        panic!("missing encoder layers")
    };
    assert_eq!(layers.len(), 2);
    let ComponentValue::Record(local) = &layers[1] else {
        panic!("invalid encoder layer")
    };
    assert_eq!(
        local[0],
        (
            "local-radius".into(),
            ComponentValue::Option(Some(Box::new(ComponentValue::U32(2))))
        )
    );
    assert_eq!(
        local[1],
        ("rope-theta".into(), ComponentValue::F64(10_000.0))
    );
    assert!(capability.unread_declared_features("first").is_empty());
    capability
        .bind_encoder_config("first", encoder.clone())
        .unwrap();
    assert_eq!(
        capability.unread_declared_features("first"),
        vec!["encoder-config"]
    );
    capability.bind_config("first", architecture.clone());
    assert_eq!(
        capability.call("first", "encoder-config", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    let mut invalid = encoder;
    invalid.layers[1].local_radius = Some(0);
    assert!(capability.bind_encoder_config("first", invalid).is_err());
    assert!(capability.call("first", "model-config", &[]).is_err());
    assert!(capability.call("second", "model-config", &[]).is_ok());
}

#[test]
fn per_layer_rope_is_exposed_and_must_be_read() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.rope_layers = Some((0..24).map(|layer| layer % 4 != 3).collect());
    capability.bind_config("a", config);
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("a"),
        vec!["rope-layers"]
    );
    let result = capability.call("a", "rope-layers", &[]).unwrap();
    let [ComponentValue::Option(Some(value))] = result.as_slice() else {
        panic!("missing RoPE selection")
    };
    let ComponentValue::List(layers) = value.as_ref() else {
        panic!("wrong RoPE selection type")
    };
    assert_eq!(layers.len(), 24);
    assert_eq!(layers[3], ComponentValue::Bool(false));
    assert!(capability.unread_declared_features("a").is_empty());
}

#[test]
fn expert_normalization_distinguishes_top_one_and_must_be_read() {
    let capability = ModelConfigCapability::new();
    for (normalization, expected) in [
        (ExpertNormalization::Never, "never"),
        (ExpertNormalization::MultipleExperts, "multiple-experts"),
        (ExpertNormalization::Always, "always"),
    ] {
        let mut config = sample_config();
        config.expert_routing = Some(ExpertRoutingConfig {
            scoring: ExpertScoring::Sigmoid,
            groups: None,
            routed_scaling_factor: 2.45,
            selection_bias: true,
            normalization: Some(normalization),
            shared_expert_gated: false,
        });
        capability.bind_config("a", config);
        capability.call("a", "hidden-activation", &[]).unwrap();
        capability.call("a", "expert-routing", &[]).unwrap();
        assert_eq!(
            capability.unread_declared_features("a"),
            vec!["expert-normalization"]
        );
        assert_eq!(
            capability.call("a", "expert-normalization", &[]).unwrap(),
            vec![ComponentValue::Option(Some(Box::new(
                ComponentValue::Enum(expected.into())
            )))]
        );
        assert!(capability.unread_declared_features("a").is_empty());
    }
}

#[test]
fn latent_norm_epsilon_must_be_read_when_declared() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.latent_attention = Some(LatentAttentionConfig {
        q_lora_rank: Some(16),
        kv_lora_rank: 16,
        qk_nope_head_dim: 4,
        qk_rope_head_dim: 4,
        v_head_dim: 8,
        norm_eps: Some(1e-6),
    });
    capability.bind_config("a", config);
    capability.call("a", "hidden-activation", &[]).unwrap();
    capability
        .call("a", "multi-head-latent-attention", &[])
        .unwrap();
    assert_eq!(
        capability.unread_declared_features("a"),
        vec!["latent-norm-epsilon"]
    );
    assert_eq!(
        capability.call("a", "latent-norm-epsilon", &[]).unwrap(),
        vec![ComponentValue::Option(Some(Box::new(ComponentValue::F64(
            1e-6
        ))))]
    );
    assert!(capability.unread_declared_features("a").is_empty());
}

#[test]
fn unbound_instance_is_rejected() {
    let capability = ModelConfigCapability::new();
    let error = capability
        .call("instance-1", "model-config", &[])
        .unwrap_err();
    assert!(matches!(
        error,
        ComponentError::CapabilityCallRejected { .. }
    ));
}

#[test]
fn bound_config_round_trips_through_encoding() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("instance-1", sample_config());
    let result = capability.call("instance-1", "model-config", &[]).unwrap();
    let [ComponentValue::Record(fields)] = result.as_slice() else {
        panic!("expected a single record value, got {result:?}");
    };
    let field = |name: &str| {
        fields
            .iter()
            .find(|(field_name, _)| field_name == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("missing field '{name}'"))
    };
    assert_eq!(field("hidden-size"), ComponentValue::S64(896));
    assert_eq!(field("num-hidden-layers"), ComponentValue::U32(24));
    assert_eq!(field("num-attention-heads"), ComponentValue::U32(14));
    assert_eq!(field("num-key-value-heads"), ComponentValue::U32(2));
    assert_eq!(field("tie-word-embeddings"), ComponentValue::Bool(true));
    assert_eq!(field("attention-bias"), ComponentValue::Bool(true));
    assert_eq!(field("rope-scaling-factor"), ComponentValue::Option(None));
}

#[test]
fn cleared_config_is_rejected_again() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("instance-1", sample_config());
    capability.clear_config("instance-1");
    let error = capability
        .call("instance-1", "model-config", &[])
        .unwrap_err();
    assert!(matches!(
        error,
        ComponentError::CapabilityCallRejected { .. }
    ));
}

#[test]
fn rope_scaling_is_none_without_and_a_llama3_variant_with_a_declared_scheme() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("instance-1", sample_config());
    assert_eq!(
        capability.call("instance-1", "rope-scaling", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    let mut config = sample_config();
    config.rope_frequency_scaling = Some(RopeFrequencyScaling::Banded(
        crate::operator::RopeBandedFrequencyScaling {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_context_length: 8192,
        },
    ));
    capability.bind_config("instance-2", config);
    let result = capability.call("instance-2", "rope-scaling", &[]).unwrap();
    let [ComponentValue::Option(Some(variant))] = result.as_slice() else {
        panic!("expected some(variant), got {result:?}");
    };
    let ComponentValue::Variant(case, Some(payload)) = variant.as_ref() else {
        panic!("expected a variant with a payload, got {variant:?}");
    };
    assert_eq!(case, "banded");
    assert_eq!(
        **payload,
        ComponentValue::Record(vec![
            ("factor".into(), ComponentValue::F64(32.0)),
            ("low-freq-factor".into(), ComponentValue::F64(1.0)),
            ("high-freq-factor".into(), ComponentValue::F64(4.0)),
            (
                "original-max-position-embeddings".into(),
                ComponentValue::S64(8192)
            ),
        ])
    );
    assert!(
        capability
            .call("instance-2", "rope-scaling", &[ComponentValue::U32(1)])
            .is_err()
    );
}

#[test]
fn mixture_of_experts_is_none_for_a_dense_model_and_a_record_for_a_routed_one() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("dense", sample_config());
    assert_eq!(
        capability.call("dense", "mixture-of-experts", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    let mut config = sample_config();
    config.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts: 60,
        experts_per_token: 4,
        expert_intermediate_size: 1408,
        shared_expert_intermediate_size: Some(5632),
        normalize_top_k: false,
    });
    capability.bind_config("routed", config);
    assert_eq!(
        capability
            .call("routed", "mixture-of-experts", &[])
            .unwrap(),
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::Record(vec![
                ("experts".into(), ComponentValue::U32(60)),
                ("experts-per-token".into(), ComponentValue::U32(4)),
                ("expert-intermediate-size".into(), ComponentValue::S64(1408)),
                (
                    "shared-expert-intermediate-size".into(),
                    ComponentValue::Option(Some(Box::new(ComponentValue::S64(5632))))
                ),
                ("normalize-top-k".into(), ComponentValue::Bool(false)),
            ])
        )))]
    );
}

fn sample_layer(sliding_window: Option<u32>, kv_source_layer: Option<u32>) -> LayerSpec {
    LayerSpec {
        sliding_window,
        head_dim: 64,
        num_key_value_heads: 2,
        rope_theta: 10_000.0,
        partial_rotary_factor: None,
        value_from_key: false,
        kv_source_layer,
        intermediate_size: 4864,
    }
}

#[test]
fn layer_layout_and_options_are_none_for_a_uniform_model() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("uniform", sample_config());
    assert_eq!(
        capability.call("uniform", "layer-layout", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
    assert_eq!(
        capability.call("uniform", "options", &[]).unwrap(),
        vec![ComponentValue::Record(vec![
            (
                "final-logit-softcapping".into(),
                ComponentValue::Option(None)
            ),
            ("per-layer-input-size".into(), ComponentValue::Option(None)),
        ])]
    );
}

#[test]
fn declared_layer_layout_and_options_must_be_read_per_instance() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.layer_layout = Some(vec![
        sample_layer(Some(32), None);
        config.num_hidden_layers as usize
    ]);
    config.final_logit_softcapping = Some(30.0);
    capability.bind_config("first", config.clone());
    capability.bind_config("second", config);
    capability.call("first", "hidden-activation", &[]).unwrap();
    capability.call("second", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("first"),
        vec!["layer-layout", "options"]
    );
    capability.call("first", "layer-layout", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("first"),
        vec!["options"]
    );
    assert_eq!(
        capability.unread_declared_features("second"),
        vec!["layer-layout", "options"]
    );
    capability.call("first", "options", &[]).unwrap();
    assert!(capability.unread_declared_features("first").is_empty());
}

#[test]
fn activation_requires_a_read_even_when_unknown() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    capability.bind_config("unknown", config.clone());
    assert_eq!(
        capability.unread_declared_features("unknown"),
        vec!["hidden-activation"]
    );
    assert_eq!(
        capability
            .call("unknown", "hidden-activation", &[])
            .unwrap(),
        vec![ComponentValue::Option(None)]
    );
    assert!(capability.unread_declared_features("unknown").is_empty());
    config.hidden_activation = Some("silu".into());
    capability.bind_config("legacy", config.clone());
    assert_eq!(
        capability.unread_declared_features("legacy"),
        vec!["hidden-activation"]
    );
    config.hidden_activation = Some("gelu".into());
    capability.bind_config("configured", config);
    assert_eq!(
        capability.unread_declared_features("configured"),
        vec!["hidden-activation"]
    );
    assert_eq!(
        capability
            .call("configured", "hidden-activation", &[])
            .unwrap(),
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::String("gelu".into())
        )))]
    );
    assert!(capability.unread_declared_features("configured").is_empty());
}

#[test]
fn layer_layout_encodes_one_record_per_layer_and_options_their_values() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    let mut global = sample_layer(None, None);
    global.head_dim = 128;
    global.num_key_value_heads = 1;
    global.rope_theta = 1_000_000.0;
    global.partial_rotary_factor = Some(0.25);
    global.value_from_key = true;
    config.layer_layout = Some(vec![sample_layer(Some(512), None), global]);
    config.final_logit_softcapping = Some(30.0);
    config.per_layer_input_size = Some(256);
    capability.bind_config("layered", config);
    let some = |value: ComponentValue| ComponentValue::Option(Some(Box::new(value)));
    let record = |window: ComponentValue,
                  head: i64,
                  kv_heads: u32,
                  theta: f64,
                  partial: ComponentValue,
                  value_from_key: bool| {
        ComponentValue::Record(vec![
            ("sliding-window".into(), window),
            ("head-dimension".into(), ComponentValue::S64(head)),
            ("num-key-value-heads".into(), ComponentValue::U32(kv_heads)),
            ("rope-theta".into(), ComponentValue::F64(theta)),
            ("partial-rotary-factor".into(), partial),
            (
                "value-from-key".into(),
                ComponentValue::Bool(value_from_key),
            ),
            ("kv-source-layer".into(), ComponentValue::Option(None)),
            ("intermediate-size".into(), ComponentValue::S64(4864)),
        ])
    };
    assert_eq!(
        capability.call("layered", "layer-layout", &[]).unwrap(),
        vec![some(ComponentValue::List(vec![
            record(
                some(ComponentValue::U32(512)),
                64,
                2,
                10_000.0,
                ComponentValue::Option(None),
                false
            ),
            record(
                ComponentValue::Option(None),
                128,
                1,
                1_000_000.0,
                some(ComponentValue::F64(0.25)),
                true
            ),
        ]))]
    );
    assert_eq!(
        capability.call("layered", "options", &[]).unwrap(),
        vec![ComponentValue::Record(vec![
            (
                "final-logit-softcapping".into(),
                some(ComponentValue::F64(30.0))
            ),
            (
                "per-layer-input-size".into(),
                some(ComponentValue::U32(256))
            ),
        ])]
    );
}

#[test]
fn layer_layout_rejects_arguments() {
    let capability = ModelConfigCapability::new();
    capability.bind_config("uniform", sample_config());
    assert!(
        capability
            .call("uniform", "layer-layout", &[ComponentValue::U32(0)])
            .is_err()
    );
}

#[test]
fn layer_layout_validation_refuses_inconsistent_layouts() {
    let mut config = sample_config();
    config.num_hidden_layers = 3;
    config.num_attention_heads = 14;
    config.num_key_value_heads = 2;
    let valid = vec![
        sample_layer(Some(512), None),
        sample_layer(None, None),
        sample_layer(Some(512), Some(0)),
    ];
    config.layer_layout = Some(valid);
    config.validate().expect("a consistent layout validates");

    let refused = |edit: &dyn Fn(&mut ModelArchitectureConfig)| {
        let mut config = config.clone();
        edit(&mut config);
        assert!(config.validate().is_err(), "{:?}", config.layer_layout);
    };
    refused(&|config| {
        config.layer_layout.as_mut().unwrap().pop();
    });
    refused(&|config| config.layer_layout.as_mut().unwrap()[1].head_dim = 0);
    refused(&|config| config.layer_layout.as_mut().unwrap()[1].num_key_value_heads = 3);
    refused(&|config| config.layer_layout.as_mut().unwrap()[0].sliding_window = Some(0));
    refused(&|config| config.layer_layout.as_mut().unwrap()[0].rope_theta = f64::NAN);
    refused(&|config| config.layer_layout.as_mut().unwrap()[0].partial_rotary_factor = Some(1.5));
    // A KV source must be earlier, compute its own K/V, and match geometry.
    refused(&|config| config.layer_layout.as_mut().unwrap()[0].kv_source_layer = Some(0));
    refused(&|config| config.layer_layout.as_mut().unwrap()[1].kv_source_layer = Some(2));
    refused(&|config| {
        let layout = config.layer_layout.as_mut().unwrap();
        layout[1].kv_source_layer = Some(0);
        layout[2].kv_source_layer = Some(1);
    });
    refused(&|config| config.layer_layout.as_mut().unwrap()[2].head_dim = 128);
    refused(&|config| config.final_logit_softcapping = Some(0.0));
    refused(&|config| config.per_layer_input_size = Some(0));
}

/// `express-latent-attention-forms`: a declared `1.7.0` feature stays
/// "unread" until the instance calls its function, and a new binding resets
/// what was read.
#[test]
fn unread_declared_features_track_the_1_7_0_functions_each_instance_calls() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    assert!(capability.unread_declared_features("a").is_empty());
    capability.bind_config("a", config.clone());
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert!(capability.unread_declared_features("a").is_empty());

    config.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 8,
        shared_expert_intermediate_size: None,
        normalize_top_k: true,
    });
    config.moe_layers = Some(vec![true; config.num_hidden_layers as usize]);
    config.latent_attention = Some(crate::LatentAttentionConfig {
        q_lora_rank: None,
        kv_lora_rank: 32,
        qk_nope_head_dim: 48,
        qk_rope_head_dim: 16,
        v_head_dim: 48,
        norm_eps: None,
    });
    capability.bind_config("a", config.clone());
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("a"),
        vec!["multi-head-latent-attention", "mixture-of-experts-layers"]
    );
    let latent = capability
        .call("a", "multi-head-latent-attention", &[])
        .unwrap();
    assert!(matches!(&latent[..], [ComponentValue::Option(Some(_))]));
    assert_eq!(
        capability.unread_declared_features("a"),
        vec!["mixture-of-experts-layers"]
    );
    capability
        .call("a", "mixture-of-experts-layers", &[])
        .unwrap();
    assert!(capability.unread_declared_features("a").is_empty());
    // Another instance, and a fresh binding of the same one, start over.
    capability.bind_config("b", config.clone());
    capability.call("b", "hidden-activation", &[]).unwrap();
    assert_eq!(capability.unread_declared_features("b").len(), 2);
    capability.bind_config("a", config);
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert_eq!(capability.unread_declared_features("a").len(), 2);
    capability.clear_config("a");
    assert!(capability.unread_declared_features("a").is_empty());
}

#[test]
fn hybrid_decoder_forms_are_exposed_and_must_be_read() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.linear_attention = Some(LinearAttentionConfig {
        layers: (0..24).map(|layer| (layer + 1) % 4 != 0).collect(),
        key_heads: 16,
        value_heads: 16,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel: 4,
    });
    config.norm_weight_offset = Some(1.0);
    config.attention_output_gate = true;
    capability.bind_config("a", config);
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("a"),
        vec!["linear-attention", "decoder-variants"]
    );
    let result = capability.call("a", "linear-attention", &[]).unwrap();
    let [ComponentValue::Option(Some(value))] = result.as_slice() else {
        panic!("missing linear attention")
    };
    let ComponentValue::Record(fields) = value.as_ref() else {
        panic!("wrong linear attention type")
    };
    let field = |name: &str| &fields.iter().find(|(key, _)| key == name).unwrap().1;
    let ComponentValue::List(layers) = field("layers") else {
        panic!("wrong layer list")
    };
    assert_eq!(layers.len(), 24);
    assert_eq!(layers[3], ComponentValue::Bool(false));
    assert_eq!(field("value-heads"), &ComponentValue::U32(16));
    assert_eq!(field("key-head-dimension"), &ComponentValue::S64(128));
    assert_eq!(field("conv-kernel"), &ComponentValue::U32(4));
    let result = capability.call("a", "decoder-variants", &[]).unwrap();
    assert_eq!(
        result,
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::Record(vec![
                ("norm-weight-offset".into(), ComponentValue::F64(1.0)),
                ("attention-output-gate".into(), ComponentValue::Bool(true)),
            ])
        )))]
    );
    assert!(capability.unread_declared_features("a").is_empty());

    // A plain decoder declares neither.
    capability.bind_config("b", sample_config());
    capability.call("b", "hidden-activation", &[]).unwrap();
    assert!(capability.unread_declared_features("b").is_empty());
    assert_eq!(
        capability.call("b", "decoder-variants", &[]).unwrap(),
        vec![ComponentValue::Option(None)]
    );
}

/// `1.14.0` (`support-qwen38-flash-next`): residual streams, n-gram
/// embeddings, token selection and the linear layers' gate are exposed
/// as their own functions, each must be read when declared, and a plain
/// decoder declares none of them.
#[test]
fn qwen4_exp_decoder_forms_are_exposed_and_must_be_read() {
    let capability = ModelConfigCapability::new();
    let mut config = sample_config();
    config.decoder_extensions = DecoderExtensions {
        hyper_connections: Some(HyperConnectionConfig {
            streams: 4,
            lowrank: 320,
        }),
        ngram_embeddings: Some(NgramEmbeddingConfig {
            layers: (0..24).map(|layer| layer == 1).collect(),
            embedding_dim: 256,
            conv_kernel: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            vocabulary_base: 20_000_000,
            vocabulary_multiple: 128,
            seed: 1234,
            eos_token: 7,
        }),
        token_selection: Some(TokenSelectionConfig {
            heads: 4,
            key_heads: 1,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        }),
        sigmoid_linear_gate: true,
        ..Default::default()
    };
    capability.bind_config("a", config);
    capability.call("a", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("a"),
        vec![
            "hyper-connections",
            "ngram-embeddings",
            "token-selection",
            "linear-attention-gate"
        ]
    );
    let record = |function: &str| {
        let result = capability.call("a", function, &[]).unwrap();
        let [ComponentValue::Option(Some(value))] = result.as_slice() else {
            panic!("{function} is absent")
        };
        let ComponentValue::Record(fields) = value.as_ref().clone() else {
            panic!("{function} is not a record")
        };
        fields
    };
    let field = |fields: &Vec<(String, ComponentValue)>, name: &str| {
        fields
            .iter()
            .find(|(key, _)| key == name)
            .unwrap()
            .1
            .clone()
    };
    let streams = record("hyper-connections");
    assert_eq!(field(&streams, "streams"), ComponentValue::U32(4));
    assert_eq!(field(&streams, "lowrank"), ComponentValue::U32(320));
    let ngram = record("ngram-embeddings");
    let ComponentValue::List(layers) = field(&ngram, "layers") else {
        panic!("wrong layer list")
    };
    assert_eq!(layers.len(), 24);
    assert_eq!(layers[1], ComponentValue::Bool(true));
    assert_eq!(layers[0], ComponentValue::Bool(false));
    assert_eq!(field(&ngram, "embedding-dim"), ComponentValue::S64(256));
    assert_eq!(field(&ngram, "ngram-size"), ComponentValue::U32(3));
    assert_eq!(
        field(&ngram, "vocabulary-base"),
        ComponentValue::S64(20_000_000)
    );
    assert_eq!(field(&ngram, "seed"), ComponentValue::S64(1234));
    assert_eq!(field(&ngram, "eos-token"), ComponentValue::U32(7));
    let selection = record("token-selection");
    assert_eq!(field(&selection, "budget"), ComponentValue::U32(2048));
    assert_eq!(field(&selection, "key-heads"), ComponentValue::U32(1));
    assert_eq!(
        capability.call("a", "linear-attention-gate", &[]).unwrap(),
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::Enum("sigmoid".into())
        )))]
    );
    assert!(capability.unread_declared_features("a").is_empty());

    // A plain decoder declares none of them.
    capability.bind_config("b", sample_config());
    capability.call("b", "hidden-activation", &[]).unwrap();
    assert!(capability.unread_declared_features("b").is_empty());
    for function in [
        "hyper-connections",
        "ngram-embeddings",
        "token-selection",
        "linear-attention-gate",
    ] {
        assert_eq!(
            capability.call("b", function, &[]).unwrap(),
            vec![ComponentValue::Option(None)],
            "{function}"
        );
    }
    // A silu gate is the default and declares nothing.
    let mut silu = sample_config();
    silu.decoder_extensions.hyper_connections = Some(HyperConnectionConfig {
        streams: 2,
        lowrank: 8,
    });
    capability.bind_config("c", silu);
    capability.call("c", "hidden-activation", &[]).unwrap();
    assert_eq!(
        capability.unread_declared_features("c"),
        vec!["hyper-connections"]
    );
}
