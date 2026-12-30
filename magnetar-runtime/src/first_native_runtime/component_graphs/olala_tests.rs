//! Experimental Olala graph production through the real Component engine.

use super::*;
use std::collections::BTreeMap;

/// A synthetic embedding mapping that records the rows read by production.
#[derive(Debug)]
struct TokenMapping {
    bytes: Vec<u8>,
    reads: std::sync::Mutex<Vec<(u64, usize)>>,
}

impl crate::MappedPayload for TokenMapping {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), crate::ProductionIngestionError> {
        let invalid = || crate::ProductionIngestionError::PayloadOutOfBounds {
            identity: "token_embedding".into(),
        };
        let start = usize::try_from(offset).map_err(|_| invalid())?;
        let end = start.checked_add(out.len()).ok_or_else(invalid)?;
        out.copy_from_slice(self.bytes.get(start..end).ok_or_else(invalid)?);
        self.reads.lock().unwrap().push((offset, out.len()));
        Ok(())
    }

    fn prefetch(&self, _: &[(u64, u64)]) {}
}

struct MappedEmbeddingSource<'a> {
    inner: &'a super::super::tests::ProductionIntegrationPayloadSource,
    mapping: Arc<TokenMapping>,
}

impl crate::ProductionArtifactPayloadSource for MappedEmbeddingSource<'_> {
    fn read_payload(
        &self,
        range: &crate::ProductionPayloadRange,
    ) -> Result<Vec<u8>, crate::ProductionIngestionError> {
        if range.identity == "token_embedding" {
            return Err(crate::ProductionIngestionError::UnsupportedFormat {
                reason: "the embedding must be read by row".into(),
            });
        }
        crate::ProductionArtifactPayloadSource::read_payload(self.inner, range)
    }

    fn map_payload(
        &self,
        range: &crate::ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn crate::MappedPayload>>, crate::ProductionIngestionError> {
        if range.identity != "token_embedding" {
            return Ok(None);
        }
        if range.length != self.mapping.bytes.len() as u64
            || range.digest.as_ref() != Some(&ModelDigest::sha256(&self.mapping.bytes))
        {
            return Err(crate::ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            });
        }
        Ok(Some(self.mapping.clone()))
    }
}

#[derive(serde::Deserialize)]
struct ReferenceTensor {
    shape: Vec<u64>,
    data: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Reference {
    ids: Vec<u32>,
    weights: BTreeMap<String, ReferenceTensor>,
    prefix: ReferenceTensor,
    prefix_state: BTreeMap<String, ReferenceTensor>,
    full: ReferenceTensor,
    full_state: BTreeMap<String, ReferenceTensor>,
    steps: Vec<BTreeMap<String, ReferenceTensor>>,
}

fn close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 3e-5 + 2e-5 * b.abs(),
            "{label}[{index}]: {a} != {b}"
        );
    }
}

#[test]
fn olala_component_matches_synthetic_upstream_prefill_decode_and_state() {
    let bytes = include_bytes!("../../../fixtures/components/olala-hybrid.component.wasm");
    let digest = ComponentDigest::sha256(bytes);
    let manifest =
        include_str!("../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml")
            .replace(
                "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
                &digest.value,
            )
            .replace("magnetar.qwen.real", "magnetar.olala.hybrid-test")
            .replace("qwen-model-component", "olala-model-component")
            .replace("1.14.0", "1.18.0");
    register_inference_component_artifact(
        bytes.to_vec(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();

    let fixture = e2e_fixture().unwrap();
    let mut config = architecture_config_from_first_native_model_config(&fixture.config);
    config.hidden_size = 4;
    config.intermediate_size = 4;
    config.num_hidden_layers = 2;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 1;
    config.head_dim = 2;
    config.vocab_size = 11;
    config.rope_theta = 0.0;
    config.rope_layers = Some(vec![false; 2]);
    config.hidden_activation = Some("relu_squared".into());
    config.tie_word_embeddings = false;
    config.attention_bias = false;
    config.mixture_of_experts = Some(crate::MixtureOfExpertsConfig {
        experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 4,
        shared_expert_intermediate_size: Some(6),
        normalize_top_k: true,
    });
    config.expert_routing = Some(crate::ExpertRoutingConfig {
        scoring: crate::ExpertScoring::Sigmoid,
        groups: None,
        routed_scaling_factor: 2.45,
        selection_bias: true,
        normalization: Some(crate::ExpertNormalization::MultipleExperts),
        shared_expert_gated: false,
    });
    config.decoder_extensions.geodesic_hybrid = Some(crate::GeodesicHybridConfig {
        layers: vec![
            crate::GeodesicHybridMixer::Mamba3,
            crate::GeodesicHybridMixer::DifferentialTpa,
        ],
        mamba3: crate::Mamba3MixerConfig {
            heads: 4,
            head_dim: 2,
            groups: 1,
            rank: 2,
            state_dim: 4,
            angles: 1,
            epsilon: 1e-6,
            decay_floor: 1e-4,
            zero_centered_norm: true,
        },
        attention: crate::DifferentialTpaConfig {
            query_heads: 4,
            signal_heads: 3,
            kv_heads: 1,
            head_dim: 2,
            rank: 2,
            epsilon: 1e-6,
            zero_centered_norm: true,
            score_scale: 0.5,
            softcap: 1.4,
            window_left: 3,
            round_bfloat16: true,
        },
        attention_gate: Some(crate::DifferentialOutputGate {
            activation: crate::DifferentialGateActivation::Silu,
            offset: 1.15,
        }),
        routed_input_size: 3,
        embedding_l2_epsilon: 1e-12,
        max_positions: 64,
    });
    config.validate().unwrap();

    let mut weights = BTreeMap::from([
        ("token_embedding".to_string(), vec![11, 4]),
        ("lm_head".to_string(), vec![4, 11]),
    ]);
    let mut add = |layer: u64, name: &str, dimensions: &[u64]| {
        weights.insert(format!("layers.{layer}.{name}"), dimensions.to_vec());
    };
    for (name, dimensions) in [
        ("mamba3.in_proj", vec![4, 28]),
        ("mamba3.in_proj_dyn", vec![4, 17]),
        ("mamba3.dt_bias", vec![4]),
        ("mamba3.b_norm", vec![4]),
        ("mamba3.c_norm", vec![4]),
        ("mamba3.q_bias", vec![2, 4, 4]),
        ("mamba3.k_bias", vec![2, 4, 4]),
        ("mamba3.x_proj", vec![2, 4, 2]),
        ("mamba3.z_proj", vec![2, 4, 2]),
        ("mamba3.out_proj", vec![2, 4, 2]),
        ("mamba3.skip", vec![4]),
        ("mixer_proj", vec![8, 4]),
    ] {
        add(0, name, &dimensions);
    }
    for (name, dimensions) in [
        ("attention.query", vec![4, 8]),
        ("attention.a_key", vec![4, 2]),
        ("attention.b_key", vec![4, 4]),
        ("attention.a_value", vec![4, 2]),
        ("attention.b_value", vec![4, 4]),
        ("attention.shift_key", vec![4, 1]),
        ("attention.shift_value", vec![4, 1]),
        ("attention.lambda", vec![4, 1]),
        ("attention.q_norm", vec![2]),
        ("attention.k_norm", vec![2]),
        ("attention.softmax_scaler", vec![4]),
        ("attention.gate_proj", vec![4, 6]),
        ("mixer_proj", vec![6, 4]),
    ] {
        add(1, name, &dimensions);
    }
    for layer in 0..2 {
        for (name, dimensions) in [
            ("geodesic_mixer.scale", vec![1]),
            ("geodesic_mixer.bias", vec![1]),
            ("geodesic_mlp.scale", vec![1]),
            ("geodesic_mlp.bias", vec![1]),
            ("moe.router", vec![4, 4]),
            ("moe.routed_down", vec![4, 3]),
            ("moe.experts_in", vec![3, 16]),
            ("moe.experts_out", vec![4, 12]),
            ("moe.selection_bias", vec![4]),
            ("moe.routed_up", vec![3, 4]),
            ("moe.shared.in", vec![4, 6]),
            ("moe.shared.out", vec![6, 4]),
        ] {
            add(layer, name, &dimensions);
        }
    }
    let runtime = named_component_runtime(&digest).unwrap();
    let build = |inventory: BTreeMap<String, Vec<u64>>, tokens| {
        build_first_native_graphs_with_runtime(
            &runtime.manager,
            &runtime.capability,
            &runtime.model_config_capability,
            runtime.definition,
            &config,
            inventory,
            &fixture.identity,
            tokens,
        )
    };
    let (graphs, _, _) = build(weights.clone(), 3).unwrap();
    for graph in [&graphs.prefill, &graphs.decode] {
        graph.validate(&initial_operator_catalog()).unwrap();
        for operator in [
            "l2-normalize",
            "mamba3-mixer",
            "windowed-projected-differential-attention",
            "add-scalar",
            "geodesic-residual",
            "moe-experts",
        ] {
            assert!(
                graph
                    .nodes
                    .values()
                    .any(|node| node.operator.name() == operator),
                "{operator}"
            );
        }
    }
    let reference: Reference = serde_json::from_str(include_str!(
        "../../../fixtures/olala-hybrid-reference.json"
    ))
    .unwrap();
    assert_eq!(weights.len(), reference.weights.len());
    for (name, tensor) in &reference.weights {
        assert_eq!(weights.get(name), Some(&tensor.shape), "{name}");
    }
    let mut execution_fixture = fixture.clone();
    execution_fixture.config.architecture =
        first_native_architecture_metadata(4, 2, 4, 1, 2, 4, 11, 64);
    let mut execution_runtime = build_runtime_trusting_fixture(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut execution_runtime).unwrap();
    let revision = require_ready_first_native_instance(&execution_runtime, &instance)
        .unwrap()
        .status()
        .mutation_version;
    let provider = ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME);
    let executor = resolve_kernel_execution_provider(&execution_runtime, &provider).unwrap();
    let new_cache = |runtime: &mut Runtime, name: &str| {
        runtime
            .create_kv_cache(KvCache::new(
                KvCacheId::new(name).unwrap(),
                KvCacheScope::Session,
                KvCacheCompatibility::new(
                    GenerationModelReference::ModelInstance(instance.clone()),
                    TokenizerId::new("tokenizer").unwrap(),
                ),
                KvCacheLayoutMetadata::contiguous(2, 1, 2, 64, ComputeDType::Float32),
            ))
            .unwrap()
    };
    let bindings = |ids: &[u32]| {
        let mut result: BTreeMap<_, _> = reference
            .weights
            .iter()
            .map(|(name, tensor)| {
                (
                    TensorEdgeId::new(format!("weight.{name}")),
                    HostTensor::new(tensor.shape.clone(), tensor.data.clone()).unwrap(),
                )
            })
            .collect();
        result.insert(
            TensorEdgeId::new("input.token_ids"),
            HostTensor::new(
                [ids.len() as u64],
                ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        result
    };
    let compare_state = |graph: &ExecutionGraph,
                         outputs: &BTreeMap<TensorEdgeId, HostTensor>,
                         pending: &LayerKvMap,
                         expected: &BTreeMap<String, ReferenceTensor>| {
        for (layer, slot, name) in [
            (0, "angle", "mamba.angle"),
            (0, "ssm", "mamba.ssm"),
            (0, "key", "mamba.key"),
            (0, "input", "mamba.input"),
            (1, "raw-key", "attention.raw-key"),
            (1, "raw-value", "attention.raw-value"),
        ] {
            let (edge, _) = graph
                .edges
                .iter()
                .find(|(_, edge)| {
                    edge.recurrent_state.as_ref().is_some_and(|state| {
                        state.layer == layer
                            && state.slot == slot
                            && state.behavior == GraphRecurrentStateBehavior::Output
                    })
                })
                .unwrap();
            assert_eq!(outputs[edge].shape, expected[name].shape, "{name}");
            close(&outputs[edge].data, &expected[name].data, name);
        }
        for (name, resource) in [
            ("attention.keys", &pending[&1].k),
            ("attention.values", &pending[&1].v),
        ] {
            let actual = executor.read_tensor(resource).unwrap();
            assert_eq!(actual.shape, expected[name].shape, "{name}");
            close(&actual.data, &expected[name].data, name);
        }
    };
    let commit = |runtime: &mut Runtime, cache: &KvCacheId, pending: &LayerKvMap| {
        let mut transaction = KvUpdateTransaction {
            provider_binding: provider.clone(),
            executor: executor.clone(),
            promoted: Vec::new(),
        };
        for (&layer, state) in pending {
            transaction
                .promote_layer(runtime, cache, layer, state)
                .unwrap();
        }
        transaction.commit(runtime, cache).unwrap()
    };

    let cache = new_cache(&mut execution_runtime, "olala-hybrid-prefix");
    let mut plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &graphs.prefill,
        &instance,
        revision,
        3,
        PreparedExecutionPlanGeneration::new(1),
        &provider,
    )
    .unwrap();
    let (_, outputs, pending, _) = execute_first_native_graph_materializing(
        &mut execution_runtime,
        &execution_fixture,
        &instance,
        &cache,
        &graphs.prefill,
        &mut plan,
        bindings(&reference.ids[..3]),
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        Some(KvStoreSpec::owned(64)),
    )
    .unwrap();
    assert_eq!(
        outputs[&TensorEdgeId::new("logits")].shape,
        reference.prefix.shape
    );
    close(
        &outputs[&TensorEdgeId::new("logits")].data,
        &reference.prefix.data,
        "prefix logits",
    );
    compare_state(&graphs.prefill, &outputs, &pending, &reference.prefix_state);
    let mut history = commit(&mut execution_runtime, &cache, &pending);
    let mut decode_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &graphs.decode,
        &instance,
        revision,
        1,
        PreparedExecutionPlanGeneration::new(2),
        &provider,
    )
    .unwrap();
    // At position three the history window is full, so its graph can be
    // reused while the Runtime supplies the actual absolute position.
    for (index, expected) in reference.steps.iter().enumerate() {
        let position = index + 3;
        let (_, outputs, pending, _) = execute_first_native_graph_materializing(
            &mut execution_runtime,
            &execution_fixture,
            &instance,
            &cache,
            &graphs.decode,
            &mut decode_plan,
            bindings(&reference.ids[position..position + 1]),
            Some(&history),
            Some(position as u64),
            &mut Vec::new(),
            MaterializedEdges::All,
            None,
            Some(KvStoreSpec::owned(64)),
        )
        .unwrap();
        assert_eq!(
            outputs[&TensorEdgeId::new("logits")].shape,
            expected["logits"].shape
        );
        close(
            &outputs[&TensorEdgeId::new("logits")].data,
            &expected["logits"].data,
            "decode logits",
        );
        compare_state(&graphs.decode, &outputs, &pending, expected);
        history = commit(&mut execution_runtime, &cache, &pending);
    }
    execution_runtime.release_kv_cache(&cache).unwrap();

    let cache = new_cache(&mut execution_runtime, "olala-hybrid-full");
    let (full_graphs, _, _) = build(weights.clone(), 7).unwrap();
    let mut full_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &full_graphs.prefill,
        &instance,
        revision,
        7,
        PreparedExecutionPlanGeneration::new(3),
        &provider,
    )
    .unwrap();
    let (_, outputs, pending, _) = execute_first_native_graph_materializing(
        &mut execution_runtime,
        &execution_fixture,
        &instance,
        &cache,
        &full_graphs.prefill,
        &mut full_plan,
        bindings(&reference.ids),
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        Some(KvStoreSpec::owned(64)),
    )
    .unwrap();
    assert_eq!(
        outputs[&TensorEdgeId::new("logits")].shape,
        reference.full.shape
    );
    close(
        &outputs[&TensorEdgeId::new("logits")].data,
        &reference.full.data,
        "full prefill logits",
    );
    compare_state(
        &full_graphs.prefill,
        &outputs,
        &pending,
        &reference.full_state,
    );
    execution_runtime.release_kv_cache(&cache).unwrap();

    // A 1.19 Component can build each prefill pass for its actual
    // committed position. Keep the 1.18 Component above as a compatibility
    // check; this second artifact only exercises the experimental exports.
    let legacy_digest = digest.clone();
    let bytes = include_bytes!("../../../fixtures/components/olala-hybrid-history.component.wasm");
    let digest = ComponentDigest::sha256(bytes);
    let manifest =
        include_str!("../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml")
            .replace(
                "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
                &digest.value,
            )
            .replace("magnetar.qwen.real", "magnetar.olala.hybrid-history-test")
            .replace("qwen-model-component", "olala-history-model-component")
            .replace("1.14.0", "1.19.0");
    register_inference_component_artifact(
        bytes.to_vec(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();
    assert!(!registered_component_targets_history_prefill_contract(&legacy_digest).unwrap());
    assert!(registered_component_targets_history_prefill_contract(&digest).unwrap());
    let request = |tokens, position, segment| FirstNativeHistoryPrefillGraphRequest {
        architecture: &config,
        weight_shapes: &weights,
        identity: &fixture.identity,
        sequence_length: tokens,
        cached_token_count: position,
        max_positions: 64,
        segment,
    };
    let build_history = |tokens, position, segment| {
        build_first_native_history_prefill_graph_from_named_component(
            &digest,
            &request(tokens, position, segment),
        )
    };
    assert!(build_history(0, 0, None).is_err());
    assert!(build_history(1, u64::MAX, None).is_err());
    assert!(build_history(2, 63, None).is_err());
    let mut limited = request(2, 3, None);
    limited.max_positions = 4;
    assert!(
        build_first_native_history_prefill_graph_from_named_component(&digest, &limited).is_err()
    );
    assert!(build_history(2, 3, Some((1, 0))).is_err());
    assert!(build_history(2, 3, Some((0, 3))).is_err());
    assert!(
        build_first_native_history_prefill_graph_from_named_component(
            &legacy_digest,
            &request(2, 3, None),
        )
        .is_err()
    );
    // Run each span as two independently prepared graphs in one CPU
    // session. Only the hidden rows cross the boundary. Publish the Mamba
    // and token-shift slots together with attention history after layer 1.
    let cache = new_cache(&mut execution_runtime, "olala-hybrid-segments");
    let mut segment_history = None;
    for (start, end, expected) in [
        (0, 3, &reference.prefix_state),
        (3, 5, &reference.steps[1]),
        // Continuations retain the unwrapped angle. A single full prefill
        // instead wraps its final angle modulo 2*pi.
        (5, 7, &reference.steps[3]),
    ] {
        let tokens = (end - start) as u64;
        let mut hidden = None;
        for layer in 0..2 {
            let graph = build_history(tokens, start as u64, Some((layer, layer + 1))).unwrap();
            let mut segment_plan = prepare_first_native_plan_for_graph(
                &execution_runtime,
                &graph,
                &instance,
                revision,
                tokens,
                PreparedExecutionPlanGeneration::new(10 + start as u64 + u64::from(layer)),
                &provider,
            )
            .unwrap();
            // The second segment must check the actual hidden row count,
            // not the one-token fallback used for graphs without a sequence.
            segment_plan.add_guard(PlanGuard::SequenceRange {
                min: tokens,
                max: tokens,
            });
            let mut inputs = bindings(&reference.ids[start..end]);
            inputs.retain(|id, _| graph.edges.contains_key(id));
            if let Some(rows) = hidden.take() {
                inputs.insert(TensorEdgeId::new("input.hidden_states_in"), rows);
            }
            let (_, mut outputs, pending, _) = execute_first_native_graph_materializing(
                &mut execution_runtime,
                &execution_fixture,
                &instance,
                &cache,
                &graph,
                &mut segment_plan,
                inputs,
                segment_history.as_ref(),
                Some(start as u64),
                &mut Vec::new(),
                MaterializedEdges::All,
                None,
                None,
            )
            .unwrap();
            let states = graph.recurrent_state_bindings().unwrap();
            assert_eq!(states.len(), if layer == 0 { 4 } else { 2 });
            for state in states {
                assert_eq!(state.layout.layer, layer);
                let mixer = if layer == 0 { "mamba" } else { "attention" };
                let name = format!("{mixer}.{}", state.layout.slot);
                let actual = &outputs[&state.output_edge];
                assert_eq!(actual.shape, expected[&name].shape, "{name}");
                close(&actual.data, &expected[&name].data, &name);
            }
            let result = outputs.remove(&TensorEdgeId::new("logits")).unwrap();
            if layer == 0 {
                assert!(pending.is_empty());
                assert_eq!(result.shape, [tokens, 4]);
                let staged = execution_runtime.kv_cache(&cache).unwrap();
                assert_eq!(staged.pending_recurrent_resources.len(), 4);
                assert_eq!(
                    staged.recurrent_resources.len(),
                    if start == 0 { 0 } else { 6 }
                );
                hidden = Some(result);
            } else {
                assert_eq!(result.shape, [tokens, 11]);
                close(
                    &result.data,
                    &reference.full.data[start * 11..end * 11],
                    "segment logits",
                );
                for (name, resource) in [
                    ("attention.keys", &pending[&1].k),
                    ("attention.values", &pending[&1].v),
                ] {
                    let actual = executor.read_tensor(resource).unwrap();
                    assert_eq!(actual.shape, expected[name].shape, "{name}");
                    close(&actual.data, &expected[name].data, name);
                }
                segment_history = Some(commit(&mut execution_runtime, &cache, &pending));
                let committed = execution_runtime.kv_cache(&cache).unwrap();
                assert!(committed.pending_recurrent_resources.is_empty());
                assert_eq!(committed.recurrent_resources.len(), 6);
            }
        }
    }
    execution_runtime.release_kv_cache(&cache).unwrap();
    let history_runtime = named_component_runtime(&digest).unwrap();
    let (baseline, _, _) = build_first_native_graphs_with_runtime(
        &history_runtime.manager,
        &history_runtime.capability,
        &history_runtime.model_config_capability,
        history_runtime.definition,
        &config,
        weights.clone(),
        &fixture.identity,
        reference.ids.len() as u64,
    )
    .unwrap();
    let mut chunk_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &baseline.prefill,
        &instance,
        revision,
        reference.ids.len() as u64,
        PreparedExecutionPlanGeneration::new(3),
        &provider,
    )
    .unwrap();
    let cache = new_cache(&mut execution_runtime, "olala-hybrid-chunks");
    let mut history = None;
    let mut previous_graph = None;
    let mut start = 0;
    for tokens in [2_u64, 1, 2, 2] {
        let graph = build_history(tokens, start, None).unwrap();
        if let Some((previous, position, count)) = &previous_graph {
            super::super::history_decode_planning::advance_first_native_history_prefill_plan(
                &execution_runtime,
                &instance,
                previous,
                *position,
                *count,
                &graph,
                start,
                tokens,
                &mut chunk_plan,
            )
            .unwrap();
        } else {
            super::super::history_decode_planning::start_first_native_history_prefill_plan(
                &execution_runtime,
                &instance,
                &baseline.prefill,
                reference.ids.len() as u64,
                &graph,
                tokens,
                &mut chunk_plan,
            )
            .unwrap();
        }
        let end = start + tokens;
        let (_, outputs, pending, _) = execute_first_native_graph_materializing(
            &mut execution_runtime,
            &execution_fixture,
            &instance,
            &cache,
            &graph,
            &mut chunk_plan,
            bindings(&reference.ids[start as usize..end as usize]),
            history.as_ref(),
            Some(start),
            &mut Vec::new(),
            MaterializedEdges::All,
            None,
            Some(KvStoreSpec::owned(64)),
        )
        .unwrap();
        close(
            &outputs[&TensorEdgeId::new("logits")].data,
            &reference.full.data[start as usize * 11..end as usize * 11],
            "chunk logits",
        );
        let expected = match end {
            3 => Some(&reference.prefix_state),
            5 => Some(&reference.steps[1]),
            7 => Some(&reference.steps[3]),
            _ => None,
        };
        if let Some(expected) = expected {
            compare_state(&graph, &outputs, &pending, expected);
        }
        // Each pass consumes the previous staged history, but no partial
        // chunk is published to the session before the whole prefill succeeds.
        if let Some(previous) = history.replace(pending) {
            for (layer, old) in previous {
                let next = &history.as_ref().unwrap()[&layer];
                for (prior, current) in [(&old.k, &next.k), (&old.v, &next.v)] {
                    if prior != current {
                        release_pending_kv_resource(&mut execution_runtime, &executor, prior);
                    }
                }
            }
        }
        let staged_cache = execution_runtime.kv_cache(&cache).unwrap();
        assert!(staged_cache.layer_resources.is_empty());
        assert!(staged_cache.recurrent_resources.is_empty());
        previous_graph = Some((graph, start, tokens));
        start = end;
    }
    let pending = history.unwrap();
    let _committed = commit(&mut execution_runtime, &cache, &pending);
    for state in pending.values() {
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.k);
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.v);
    }
    execution_runtime.release_kv_cache(&cache).unwrap();

    // A rejected continuation must leave the entire prefill attempt
    // unpublished. Discard its staged state, then retry from position zero.
    let cache = new_cache(&mut execution_runtime, "olala-hybrid-failed-chunks");
    let first_graph = build_history(2, 0, None).unwrap();
    let mut first_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &first_graph,
        &instance,
        revision,
        2,
        PreparedExecutionPlanGeneration::new(20),
        &provider,
    )
    .unwrap();
    let (_, _, first_pending, _) = execute_first_native_graph_materializing(
        &mut execution_runtime,
        &execution_fixture,
        &instance,
        &cache,
        &first_graph,
        &mut first_plan,
        bindings(&reference.ids[..2]),
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        Some(KvStoreSpec::owned(64)),
    )
    .unwrap();
    let staged_before = execution_runtime
        .kv_cache(&cache)
        .unwrap()
        .pending_recurrent_resources
        .clone();
    assert!(!staged_before.is_empty());
    let next_graph = build_history(1, 2, None).unwrap();
    let mut next_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &next_graph,
        &instance,
        revision,
        1,
        PreparedExecutionPlanGeneration::new(21),
        &provider,
    )
    .unwrap();
    assert!(
        execute_first_native_graph_materializing(
            &mut execution_runtime,
            &execution_fixture,
            &instance,
            &cache,
            &next_graph,
            &mut next_plan,
            bindings(&reference.ids[2..3]),
            Some(&first_pending),
            Some(3),
            &mut Vec::new(),
            MaterializedEdges::All,
            None,
            Some(KvStoreSpec::owned(64)),
        )
        .is_err()
    );
    let failed = execution_runtime.kv_cache(&cache).unwrap();
    assert!(failed.layer_resources.is_empty());
    assert!(failed.recurrent_resources.is_empty());
    assert_eq!(failed.pending_recurrent_resources, staged_before);

    // Force a failure in a real operator after earlier nodes have run. The
    // staged boundary from the first chunk must remain available for discard.
    let prior_key = executor.read_tensor(&first_pending[&1].k).unwrap();
    let prior_value = executor.read_tensor(&first_pending[&1].v).unwrap();
    let prior_recurrent: BTreeMap<_, _> = staged_before
        .iter()
        .map(|(name, binding)| {
            (
                name.clone(),
                executor.read_tensor(&binding.resource).unwrap(),
            )
        })
        .collect();
    let mut invalid_inputs = bindings(&reference.ids[2..3]);
    invalid_inputs
        .get_mut(&TensorEdgeId::new("weight.layers.0.geodesic_mixer.scale"))
        .unwrap()
        .data[0] = f32::NAN;
    let mut events = Vec::new();
    assert!(
        execute_first_native_graph_namespaced(
            &mut execution_runtime,
            &execution_fixture,
            &instance,
            &cache,
            &next_graph,
            &mut next_plan,
            invalid_inputs,
            Some(&first_pending),
            Some(2),
            &mut events,
            MaterializedEdges::All,
            None,
            Some(KvStoreSpec::owned(64)),
            None,
            true,
        )
        .is_err()
    );
    assert!(
        events
            .iter()
            .any(|event| event.kind == InferenceApiObservationKind::TensorResourceProduced)
    );
    let failed = execution_runtime.kv_cache(&cache).unwrap();
    assert!(failed.layer_resources.is_empty());
    assert!(failed.recurrent_resources.is_empty());
    assert_eq!(failed.pending_recurrent_resources, staged_before);
    assert_eq!(
        executor.read_tensor(&first_pending[&1].k).unwrap(),
        prior_key
    );
    assert_eq!(
        executor.read_tensor(&first_pending[&1].v).unwrap(),
        prior_value
    );
    for (name, binding) in &failed.pending_recurrent_resources {
        assert_eq!(
            executor.read_tensor(&binding.resource).unwrap(),
            prior_recurrent[name]
        );
    }
    for state in first_pending.values() {
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.k);
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.v);
    }
    super::super::recurrent_state::discard_recurrent_state(
        &mut execution_runtime,
        &executor,
        &cache,
    );
    assert!(
        execution_runtime
            .kv_cache(&cache)
            .unwrap()
            .pending_recurrent_resources
            .is_empty()
    );
    let (_, retried, pending, _) = execute_first_native_graph_materializing(
        &mut execution_runtime,
        &execution_fixture,
        &instance,
        &cache,
        &first_graph,
        &mut first_plan,
        bindings(&reference.ids[..2]),
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        Some(KvStoreSpec::owned(64)),
    )
    .unwrap();
    close(
        &retried[&TensorEdgeId::new("logits")].data,
        &reference.full.data[..22],
        "retry logits",
    );
    for state in pending.values() {
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.k);
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.v);
    }
    super::super::recurrent_state::discard_recurrent_state(
        &mut execution_runtime,
        &executor,
        &cache,
    );
    execution_runtime.release_kv_cache(&cache).unwrap();

    // Load the tiny synthetic checkpoint through the Model Artifact path.
    // The external format integration test verifies the exact canonical
    // inventory and offsets. Keep the Runtime independent of format crates.
    let checkpoint = include_bytes!("../../../fixtures/olala-tiny.safetensors");
    assert_eq!(
        ModelDigest::sha256(checkpoint).value,
        "sha256:e8b420c973d1f143d8a85802c9df0725fb18ad349bee318fde4b814c0701575e"
    );
    let payload_start = 8 + u64::from_le_bytes(checkpoint[..8].try_into().unwrap()) as usize;
    let payload_bytes = &checkpoint[payload_start..];
    let (mut production, _) = super::super::tests::production_shaped_canonical_fixture();
    production.config = first_native_model_config_from_architecture_config(
        &config,
        64,
        production.manifest.architecture.family.clone(),
    );
    production.manifest.architecture_config = Some(config.clone());
    let template = production.manifest.tensors[0].clone();
    let mut offset = 0;
    let mut bytes_by_name = BTreeMap::new();
    production.manifest.tensors = reference
        .weights
        .iter()
        .map(|(name, value)| {
            let start = offset as usize;
            let bytes = payload_bytes[start..start + 4 * value.data.len()].to_vec();
            let mut tensor = template.clone();
            tensor.name = name.clone();
            tensor.shape = value.shape.clone();
            tensor.offset_bytes = Some(offset);
            tensor.size_bytes = Some(bytes.len() as u64);
            tensor.digest = Some(ModelDigest::sha256(&bytes));
            offset += bytes.len() as u64;
            bytes_by_name.insert(name.clone(), bytes);
            tensor
        })
        .collect();
    assert_eq!(offset as usize, payload_bytes.len());
    let mut tokenizer = production.tokenizer.metadata().clone();
    tokenizer.vocabulary_size = 11;
    tokenizer.token_id_range = TokenIdRange::new(0, 10);
    tokenizer
        .special_tokens
        .retain(|token| token.kind == SpecialTokenKind::Eos);
    tokenizer.added_token_count = 1;
    production.tokenizer = FixtureTokenizer::new(tokenizer);
    let payload = super::super::tests::ProductionIntegrationPayloadSource { bytes_by_name };
    let trust =
        ModelTrustStore::default().trust_digest(production.manifest.id.digest.value.clone());
    let mut model = ProductionLoadedModel::load_with_component(
        production.clone(),
        &payload,
        trust.clone(),
        Arc::new(ReferenceCpuProvider::new()),
        Some(legacy_digest),
    )
    .unwrap();
    assert!(!model.graph_cache.supports_history_prefill());
    model.set_prefill_buckets(Vec::new());
    model.set_prefill_chunk(0);
    let mut logits = Vec::new();
    model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(reference.ids.clone()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(1),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |step| logits.push(step.to_vec()),
        )
        .unwrap();
    assert_eq!(logits.len(), 1);
    close(
        &logits[0],
        &reference.full.data[6 * 11..7 * 11],
        "production prefill logits",
    );
    model.set_prefill_chunk(2);
    let mut legacy_logits = Vec::new();
    model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(reference.ids.clone()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(1),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |step| legacy_logits.push(step.to_vec()),
        )
        .unwrap();
    assert_eq!(model.prefill_chunk(), 0);
    close(&legacy_logits[0], &logits[0], "legacy production fallback");
    drop(model);

    // The 1.19 Component must take the actual unpadded production path,
    // then decode from its committed KV and recurrent state. Compare with
    // both a full prefill and the independent synthetic PyTorch reference.
    let mamba_node = graphs
        .prefill
        .nodes
        .values()
        .find(|node| node.operator.name() == "mamba3-mixer")
        .unwrap()
        .id
        .as_str()
        .to_string();
    let mapping = Arc::new(TokenMapping {
        bytes: payload.bytes_by_name["token_embedding"].clone(),
        reads: std::sync::Mutex::new(Vec::new()),
    });
    let mapped_payload = MappedEmbeddingSource {
        inner: &payload,
        mapping: mapping.clone(),
    };
    let mut model = ProductionLoadedModel::load_with_component(
        production,
        &mapped_payload,
        trust,
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest.clone()),
    )
    .unwrap();
    assert!(
        model
            .runtime
            .model_instance(&model.instance)
            .unwrap()
            .row_table("token_embedding")
            .is_some()
    );
    assert!(model.graph_cache.supports_history_prefill());
    assert_eq!(
        model.prefill_chunk(),
        0,
        "experimental chunking starts disabled"
    );
    model.set_prefill_buckets(Vec::new());
    let generate = |model: &mut ProductionLoadedModel, ids: &[u32], max_new_tokens| {
        let mut logits = Vec::new();
        let generation = model
            .generate_streaming_with_logits(
                ProductionGenerationRequest {
                    prompt: PromptInput::TokenIds(ids.to_vec()),
                    parameters: GenerationParameters::greedy(),
                    stop_conditions: StopConditions::default(),
                    max_new_tokens: Some(max_new_tokens),
                    max_generation_millis: None,
                },
                None,
                &mut |_| std::ops::ControlFlow::Continue(()),
                &mut |step| logits.push(step.to_vec()),
            )
            .unwrap();
        let mamba_calls = generation
            .observer
            .observations()
            .iter()
            .filter(|observation| {
                observation.kind == InferenceApiObservationKind::GraphNodeReady
                    && observation
                        .message
                        .split_once("node=")
                        .and_then(|(_, suffix)| suffix.split_whitespace().next())
                        == Some(mamba_node.as_str())
            })
            .count();
        (
            generation.result.output.generated_token_ids,
            logits,
            mamba_calls,
        )
    };
    let full = generate(&mut model, &reference.ids, 1);
    assert_eq!(full.2, 1);
    assert_eq!(mapping.reads.lock().unwrap().len(), reference.ids.len());
    assert!(
        mapping
            .reads
            .lock()
            .unwrap()
            .iter()
            .all(|&(_, len)| len == 16)
    );
    close(
        &full.1[0],
        &reference.full.data[6 * 11..7 * 11],
        "production 1.19 full prefill logits",
    );
    let full_decode = generate(&mut model, &reference.ids, 4);
    assert!(
        full_decode.1.len() > 1,
        "the comparison must exercise decode"
    );
    model.set_prefill_chunk(reference.ids.len() as u64);
    let exact = generate(&mut model, &reference.ids, 1);
    assert_eq!(exact.2, 1);
    assert!(!model.graph_cache.get(7).unwrap().serves_longer_prompts);
    close(&exact.1[0], &full.1[0], "production exact-length prefill");
    model.set_prefill_chunk(2);
    let chunked = generate(&mut model, &reference.ids, 1);
    assert_eq!(chunked.2, 4, "seven tokens require chunks [2, 2, 2, 1]");
    assert_eq!(chunked.0, full.0);
    close(&chunked.1[0], &full.1[0], "production chunked prefill");
    let chunked_decode = generate(&mut model, &reference.ids, 4);
    assert_eq!(chunked_decode.0, full_decode.0);
    assert_eq!(chunked_decode.1.len(), full_decode.1.len());
    for (actual, expected) in chunked_decode.1.iter().zip(&full_decode.1) {
        close(actual, expected, "production chunked decode");
    }
    let repeated = generate(&mut model, &reference.ids, 1);
    assert_eq!(repeated.2, 4, "a new session must run every chunk");
    close(&repeated.1[0], &full.1[0], "production repeated session");
    model.set_prefill_chunk(0);
    let disabled = generate(&mut model, &reference.ids, 1);
    assert_eq!(disabled.2, 1, "chunking can be disabled again");
    close(&disabled.1[0], &full.1[0], "production disabled chunking");

    // Teacher-force the same tokens as the pinned upstream run. Comparing
    // greedy decode to another Runtime run alone cannot detect shared drift.
    // Cancel with an uncommitted last step and retry on the same loaded model.
    assert_eq!(reference.steps.len(), reference.ids.len() - 3);
    for _ in 0..2 {
        let mut session = model
            .begin_step_session(PromptInput::TokenIds(reference.ids[..3].to_vec()), 5)
            .unwrap();
        let prefix = model.step_prefill(&mut session).unwrap();
        close(
            &prefix,
            &reference.prefix.data[2 * 11..],
            "checkpoint prefix",
        );
        for (&token, expected) in reference.ids[3..].iter().zip(&reference.steps) {
            model.step_commit(&mut session, token).unwrap();
            let logits = model.step_decode(&mut session).unwrap();
            close(&logits, &expected["logits"].data, "checkpoint decode");
        }
        model.step_cancel(&mut session).unwrap();
    }

    // Exercise the same staged operation through the reusable attempt runner.
    let cache = new_cache(&mut execution_runtime, "olala-history-attempt");
    let mut attempt_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &baseline.prefill,
        &instance,
        revision,
        reference.ids.len() as u64,
        PreparedExecutionPlanGeneration::new(30),
        &provider,
    )
    .unwrap();
    let attempt = super::super::prefill_chunks::HistoryPrefillAttempt {
        fixture: &execution_fixture,
        instance: &instance,
        cache: &cache,
        baseline: &baseline.prefill,
        tokens: reference.ids.len() as u64,
        chunk: 2,
    };
    let attempt_stats = crate::sampling::SharedDeviceSelectionStats::default();
    let output = super::super::prefill_chunks::execute_history_prefill_attempt(
        &mut execution_runtime,
        &attempt,
        &mut attempt_plan,
        &mut Vec::new(),
        attempt_stats.clone(),
        |rows, position| {
            build_history(rows, position, None).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })
        },
        |start, rows| {
            Ok(bindings(
                &reference.ids[start as usize..(start + rows) as usize],
            ))
        },
    )
    .unwrap();
    close(
        &output.1[&TensorEdgeId::new("logits")].data,
        &reference.full.data[6 * 11..7 * 11],
        "attempt logits",
    );
    assert_eq!(attempt_plan.generation.value(), 34);
    // Four passes of two rows each materialized their own logits row on the
    // host; every one is counted where it happened, not once for the whole
    // prefill.
    let stats = attempt_stats.lock().unwrap();
    assert_eq!(stats.full_row_readbacks, 4);
    assert_eq!(
        stats.logit_values_read,
        4 * output.1[&TensorEdgeId::new("logits")].data.len() as u64
    );
    let staged = execution_runtime.kv_cache(&cache).unwrap();
    assert!(staged.layer_resources.is_empty());
    assert!(staged.recurrent_resources.is_empty());
    assert!(!staged.pending_recurrent_resources.is_empty());
    let _committed = commit(&mut execution_runtime, &cache, &output.2);
    for state in output.2.values() {
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.k);
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.v);
    }
    execution_runtime.release_kv_cache(&cache).unwrap();

    // A graph-build failure after the first chunk discards staged state and
    // leaves the caller's full-prompt plan available for a clean retry.
    let cache = new_cache(&mut execution_runtime, "olala-history-attempt-failure");
    let mut attempt_plan = prepare_first_native_plan_for_graph(
        &execution_runtime,
        &baseline.prefill,
        &instance,
        revision,
        reference.ids.len() as u64,
        PreparedExecutionPlanGeneration::new(40),
        &provider,
    )
    .unwrap();
    let original_plan = attempt_plan.clone();
    let attempt = super::super::prefill_chunks::HistoryPrefillAttempt {
        fixture: &execution_fixture,
        instance: &instance,
        cache: &cache,
        baseline: &baseline.prefill,
        tokens: reference.ids.len() as u64,
        chunk: 2,
    };
    assert!(
        super::super::prefill_chunks::execute_history_prefill_attempt(
            &mut execution_runtime,
            &attempt,
            &mut attempt_plan,
            &mut Vec::new(),
            crate::sampling::SharedDeviceSelectionStats::default(),
            |rows, position| if position > 0 {
                Err(InferenceApiError::GraphPlanningFailed {
                    reason: "injected graph failure".into(),
                })
            } else {
                build_history(rows, position, None).map_err(|error| {
                    InferenceApiError::GraphPlanningFailed {
                        reason: error.to_string(),
                    }
                })
            },
            |start, rows| Ok(bindings(
                &reference.ids[start as usize..(start + rows) as usize]
            )),
        )
        .is_err()
    );
    assert_eq!(attempt_plan, original_plan);
    let failed = execution_runtime.kv_cache(&cache).unwrap();
    assert!(failed.layer_resources.is_empty());
    assert!(failed.recurrent_resources.is_empty());
    assert!(failed.pending_recurrent_resources.is_empty());

    // Fail an actual operator during the second chunk, after both chunks
    // have already dispatched the recurrent mixer. No attempt-owned KV or
    // recurrent tensors may survive, and the original plan must still work.
    let mut failure_events = Vec::new();
    let result = super::super::prefill_chunks::execute_history_prefill_attempt(
        &mut execution_runtime,
        &attempt,
        &mut attempt_plan,
        &mut failure_events,
        crate::sampling::SharedDeviceSelectionStats::default(),
        |rows, position| {
            build_history(rows, position, None).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })
        },
        |start, rows| {
            let mut values = bindings(&reference.ids[start as usize..(start + rows) as usize]);
            if start > 0 {
                values
                    .get_mut(&TensorEdgeId::new("weight.layers.0.geodesic_mixer.scale"))
                    .unwrap()
                    .data[0] = f32::NAN;
            }
            Ok(values)
        },
    );
    assert!(result.is_err());
    assert_eq!(
        failure_events
            .iter()
            .filter(|event| {
                event.kind == InferenceApiObservationKind::GraphNodeReady
                    && event.node.as_str() == mamba_node
            })
            .count(),
        2,
        "the failure must occur after execution starts in the second chunk"
    );
    assert_eq!(attempt_plan, original_plan);
    let failed = execution_runtime.kv_cache(&cache).unwrap();
    assert!(failed.layer_resources.is_empty());
    assert!(failed.recurrent_resources.is_empty());
    assert!(failed.pending_recurrent_resources.is_empty());
    let kv_prefix = format!("kv.{cache}.");
    let recurrent_prefix = format!("recurrent.{cache}.");
    assert!(
        execution_runtime
            .memory()
            .tensor_residencies()
            .all(|resident| {
                !resident.tensor.as_str().starts_with(&kv_prefix)
                    && !resident.tensor.as_str().starts_with(&recurrent_prefix)
            })
    );

    let output = super::super::prefill_chunks::execute_history_prefill_attempt(
        &mut execution_runtime,
        &attempt,
        &mut attempt_plan,
        &mut Vec::new(),
        crate::sampling::SharedDeviceSelectionStats::default(),
        |rows, position| {
            build_history(rows, position, None).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })
        },
        |start, rows| {
            Ok(bindings(
                &reference.ids[start as usize..(start + rows) as usize],
            ))
        },
    )
    .unwrap();
    close(
        &output.1[&TensorEdgeId::new("logits")].data,
        &reference.full.data[6 * 11..7 * 11],
        "attempt retry logits",
    );
    assert_eq!(attempt_plan.generation.value(), 44);
    for state in output.2.values() {
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.k);
        release_pending_kv_resource(&mut execution_runtime, &executor, &state.v);
    }
    super::super::recurrent_state::discard_recurrent_state(
        &mut execution_runtime,
        &executor,
        &cache,
    );
    execution_runtime.release_kv_cache(&cache).unwrap();

    weights.remove("layers.1.attention.gate_proj");
    assert!(build(weights, 3).is_err());
}
