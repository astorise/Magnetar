//! Unit tests for the parent module.
//!
//! Shared mock executors and fixtures live in `first_native_runtime/tests.rs`.

use super::super::tests::*;
use super::*;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn decoder_segments_reject_inverted_or_out_of_range_layers() {
    let fixture = e2e_fixture().unwrap();
    let count = fixture.config.architecture.layer_count as u32;
    for (start, end) in [(0, 0), (0, count), (count, count)] {
        validate_segment_bounds(&fixture.config, start, end).unwrap();
    }
    for (start, end) in [(1, 0), (0, count + 1), (count + 1, count + 1)] {
        assert!(
            build_first_native_prefill_graph_segment_for_config(
                &fixture.config,
                &fixture.identity,
                2,
                start,
                end
            )
            .is_err(),
            "accepted invalid prefill segment {start}..{end}"
        );
        assert!(
            build_first_native_decode_graph_segment_for_config(
                &fixture.config,
                &fixture.identity,
                2,
                start,
                end
            )
            .is_err(),
            "accepted invalid decode segment {start}..{end}"
        );
        let loading = load_first_native_segment_with_provider_and_weights(
            Arc::new(ReferenceCpuProvider::new()),
            &fixture,
            &fixture.weights,
            start,
            end,
        );
        assert!(matches!(
            loading,
            Err(E2eConformanceError::ModelComponentFailed { reason })
                if reason.contains("invalid decoder segment")
        ));
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn decoder_graph_pair_requires_matching_recurrent_schemas() {
    let make_graph = |phase| {
        let input_id = TensorEdgeId::new("state.in");
        let output_id = TensorEdgeId::new("state.out");
        let state = |behavior| GraphRecurrentStateMetadata {
            resource_id: "model.state.layer0.conv".into(),
            layer: 0,
            slot: "conv".into(),
            behavior,
            compatibility_key: "component-v1".into(),
        };
        let mut input =
            TensorEdge::new(input_id.clone(), f32_tensor_descriptor_from_shape(&[2, 3]));
        input.recurrent_state = Some(state(GraphRecurrentStateBehavior::Input));
        let mut output =
            TensorEdge::new(output_id.clone(), f32_tensor_descriptor_from_shape(&[2, 3]));
        output.recurrent_state = Some(state(GraphRecurrentStateBehavior::Output));
        ExecutionGraph::new(ExecutionGraphId::new("pair-test"), phase)
            .with_edge(input)
            .with_edge(output)
            .with_node(
                ExecutionNode::new(
                    ExecutionNodeId::new("update"),
                    OperatorId::magnetar("gelu", 1, OperatorFamily::Activation),
                )
                .with_input(input_id)
                .with_output(output_id),
            )
    };
    let prefill = make_graph(ExecutionGraphPhase::Prefill);
    let decode = make_graph(ExecutionGraphPhase::Decode);
    for graph in [&prefill, &decode] {
        graph.validate(&initial_operator_catalog()).unwrap();
    }
    validate_recurrent_graph_pair(&prefill, &decode, 1).unwrap();
    for difference in ["shape", "slot", "compatibility", "missing"] {
        let mut incompatible = decode.clone();
        for edge in incompatible.edges.values_mut() {
            match difference {
                "shape" => edge.descriptor = f32_tensor_descriptor_from_shape(&[2, 4]),
                "slot" => {
                    let state = edge.recurrent_state.as_mut().unwrap();
                    state.slot = "ssm".into();
                    state.resource_id = "model.state.layer0.ssm".into();
                }
                "compatibility" => {
                    edge.recurrent_state.as_mut().unwrap().compatibility_key =
                        "another-component".into();
                }
                "missing" => edge.recurrent_state = None,
                _ => unreachable!(),
            }
        }
        incompatible.validate(&initial_operator_catalog()).unwrap();
        assert!(
            validate_recurrent_graph_pair(&prefill, &incompatible, 1).is_err(),
            "accepted incompatible {difference}"
        );
    }
    assert!(validate_recurrent_graph_pair(&decode, &prefill, 1).is_err());
    assert!(validate_recurrent_graph_pair(&prefill, &decode, 0).is_err());

    // Do not accept an input-only slot even if its input matches prefill.
    // Both edges must be checked before a state can cross a graph boundary.
    let mut missing_output = decode.clone();
    missing_output
        .edges
        .get_mut(&TensorEdgeId::new("state.out"))
        .unwrap()
        .recurrent_state = None;
    assert!(validate_recurrent_graph_pair(&prefill, &missing_output, 1).is_err());

    // Edge names are graph-local and may differ between prefill and decode.
    let mut renamed = decode.clone();
    for (old, new) in [("state.in", "decode.in"), ("state.out", "decode.out")] {
        let old_id = TensorEdgeId::new(old);
        let new_id = TensorEdgeId::new(new);
        let mut edge = renamed.edges.remove(&old_id).unwrap();
        edge.id = new_id.clone();
        renamed.edges.insert(new_id.clone(), edge);
        for node in renamed.nodes.values_mut() {
            for id in node.inputs.iter_mut().chain(&mut node.outputs) {
                if *id == old_id {
                    *id = new_id.clone();
                }
            }
        }
    }
    renamed.validate(&initial_operator_catalog()).unwrap();
    validate_recurrent_graph_pair(&prefill, &renamed, 1).unwrap();

    assert!(validate_segment_recurrent_scope(&prefill, ExecutionGraphPhase::Prefill, 0, 1).is_ok());
    assert!(
        validate_segment_recurrent_scope(&prefill, ExecutionGraphPhase::Prefill, 1, 2).is_err()
    );
    assert!(validate_segment_recurrent_scope(&prefill, ExecutionGraphPhase::Decode, 0, 1).is_err());
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn failed_decoder_graph_builds_release_host_capability_state() {
    struct RecordingCapability {
        inner: Arc<dyn HostCapability>,
        keys: Arc<Mutex<Vec<String>>>,
        reject_weights: bool,
    }
    impl HostCapability for RecordingCapability {
        fn call(
            &self,
            key: &str,
            operation: &str,
            arguments: &[ComponentValue],
        ) -> Result<Vec<ComponentValue>, ComponentError> {
            self.keys.lock().unwrap().push(key.to_string());
            if self.reject_weights && operation == "weight-edge" {
                return Err(ComponentError::CapabilityCallRejected {
                    capability: "graph-builder".into(),
                    instance_key: key.into(),
                    message: "injected missing weight".into(),
                });
            }
            self.inner.call(key, operation, arguments)
        }
    }

    let graph = Arc::new(GraphBuilderCapability::new());
    let config = Arc::new(ModelConfigCapability::new());
    let keys = Arc::new(Mutex::new(Vec::new()));
    let mut manager = ComponentManager::with_engine(Box::new(
        crate::component_wasmtime::WasmtimeComponentEngine::new().unwrap(),
    ));
    manager.set_resource_limits(inference_component_runtime_limits());
    manager
        .set_trust_store(ComponentTrustStore::default().trust_digest(QWEN_REAL_COMPONENT_DIGEST));
    for (name, inner) in [
        (
            "magnetar:model-component-graph/graph-builder",
            graph.clone() as Arc<dyn HostCapability>,
        ),
        (
            "magnetar:model-component-graph/model-config",
            config.clone() as Arc<dyn HostCapability>,
        ),
    ] {
        let recording: Arc<dyn HostCapability> = Arc::new(RecordingCapability {
            inner,
            keys: keys.clone(),
            reject_weights: name.ends_with("graph-builder"),
        });
        // The checked-in Component is built against the 1.21.0 contract.
        for version in ["1.14.0", "1.20.0", "1.21.0"] {
            manager.provide_capability(WitInterface::new(name, version), recording.clone());
        }
    }
    for version in ["1.20.0", "1.21.0"] {
        manager.provide_interface(WitInterface::new(
            "magnetar:model-component-graph/expert-popularity",
            version,
        ));
    }
    let definition = manager
        .prepare_pushed_package(qwen_real_component_package().unwrap())
        .unwrap();
    let manager = Mutex::new(manager);
    let fixture = e2e_fixture().unwrap();
    let architecture = architecture_config_from_first_native_model_config(&fixture.config);
    for stage in ["full", "prefill-segment", "decode-segment"] {
        keys.lock().unwrap().clear();
        let failed = match stage {
            "full" => build_first_native_graphs_with_runtime(
                &manager,
                &graph,
                &config,
                definition,
                &architecture,
                weight_shapes_for_architecture_config(&architecture),
                &fixture.identity,
                2,
            )
            .is_err(),
            "prefill-segment" => build_first_native_prefill_graph_segment_with_runtime(
                &manager,
                &graph,
                &config,
                definition,
                &fixture.config,
                &fixture.identity,
                2,
                0,
                architecture.num_hidden_layers,
            )
            .is_err(),
            _ => build_first_native_decode_graph_segment_with_runtime(
                &manager,
                &graph,
                &config,
                definition,
                &fixture.config,
                &fixture.identity,
                2,
                0,
                architecture.num_hidden_layers,
            )
            .is_err(),
        };
        assert!(failed, "{stage} must fail on the missing weight");
        let recorded = keys.lock().unwrap().clone();
        let key = recorded
            .first()
            .expect("the Component invoked a capability");
        assert!(recorded.iter().all(|recorded| recorded == key));
        assert!(
            graph
                .call(
                    key,
                    "kv-resource",
                    &[ComponentValue::S64(0), ComponentValue::Enum("k".into())],
                )
                .is_err(),
            "{stage} left a graph-builder session"
        );
        assert!(
            config.call(key, "model-config", &[]).is_err(),
            "{stage} left a model configuration"
        );
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn encoder_graph_boundary_rejects_missing_or_incompatible_inputs_and_outputs() {
    let fixture = e2e_fixture().unwrap();
    let request = FirstNativeEncoderGraphRequest {
        architecture: architecture_config_from_first_native_model_config(&fixture.config),
        encoder: EncoderGraphConfig {
            norm_epsilon: 1e-5,
            max_positions: 16,
            norm_bias: false,
            attention_bias: false,
            mlp_bias: false,
            layers: vec![],
        },
        weight_shapes: BTreeMap::new(),
        identity: fixture.identity,
        sequence_length: 3,
    };
    let token_ids = TensorEdgeId::new("input.token_ids");
    let mask = TensorEdgeId::new("input.attention_mask");
    let output = TensorEdgeId::new("hidden_states");
    let mut graph = ExecutionGraph::new(
        ExecutionGraphId::new("boundary-test"),
        ExecutionGraphPhase::Encode,
    );
    for (id, shape) in [
        (token_ids.clone(), vec![3]),
        (mask.clone(), vec![3]),
        (output.clone(), vec![3, request.architecture.hidden_size]),
    ] {
        graph = graph.with_edge(TensorEdge::new(
            id,
            f32_tensor_descriptor_from_shape(&shape),
        ));
    }
    graph = graph.with_node(
        ExecutionNode::new(
            ExecutionNodeId::new("test"),
            OperatorId::magnetar("add", 1, OperatorFamily::Tensor),
        )
        .with_input(token_ids)
        .with_input(mask.clone())
        .with_output(output.clone()),
    );
    assert!(validate_encoder_graph_boundary(&graph, &request).is_ok());
    let mut wrong = graph.clone();
    wrong.phase = ExecutionGraphPhase::Prefill;
    assert!(validate_encoder_graph_boundary(&wrong, &request).is_err());
    wrong = graph.clone();
    wrong.edges.get_mut(&output).unwrap().descriptor = f32_tensor_descriptor_from_shape(&[3, 1]);
    assert!(validate_encoder_graph_boundary(&wrong, &request).is_err());
    wrong = graph.clone();
    wrong
        .nodes
        .values_mut()
        .next()
        .unwrap()
        .inputs
        .retain(|id| id != &mask);
    assert!(validate_encoder_graph_boundary(&wrong, &request).is_err());
    wrong = graph.clone();
    let unexpected = TensorEdgeId::new("input.extra");
    wrong = wrong.with_edge(TensorEdge::new(
        unexpected,
        f32_tensor_descriptor_from_shape(&[3]),
    ));
    assert!(validate_encoder_graph_boundary(&wrong, &request).is_err());
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn encoder_graph_boundary_rejects_inputs_used_only_by_disconnected_nodes() {
    let fixture = e2e_fixture().unwrap();
    let request = FirstNativeEncoderGraphRequest {
        architecture: architecture_config_from_first_native_model_config(&fixture.config),
        encoder: EncoderGraphConfig {
            norm_epsilon: 1e-5,
            max_positions: 16,
            norm_bias: false,
            attention_bias: false,
            mlp_bias: false,
            layers: vec![],
        },
        weight_shapes: BTreeMap::new(),
        identity: fixture.identity,
        sequence_length: 3,
    };
    for disconnected in ["input.token_ids", "input.attention_mask"] {
        let live = if disconnected == "input.token_ids" {
            "input.attention_mask"
        } else {
            "input.token_ids"
        };
        let mut graph = ExecutionGraph::new(
            ExecutionGraphId::new("disconnected-encoder-input"),
            ExecutionGraphPhase::Encode,
        );
        for (name, shape) in [
            ("input.token_ids", vec![3]),
            ("input.attention_mask", vec![3]),
            (
                "weight.embedding",
                vec![8, request.architecture.hidden_size],
            ),
            ("hidden_states", vec![3, request.architecture.hidden_size]),
            ("unused", vec![3]),
        ] {
            graph = graph.with_edge(TensorEdge::new(
                TensorEdgeId::new(name),
                f32_tensor_descriptor_from_shape(&shape),
            ));
        }
        graph = graph.with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("encode"),
                OperatorId::magnetar("embedding", 1, OperatorFamily::Tensor),
            )
            .with_input(TensorEdgeId::new(live))
            .with_input(TensorEdgeId::new("weight.embedding"))
            .with_output(TensorEdgeId::new("hidden_states")),
        );
        graph = graph.with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("irrelevant"),
                OperatorId::magnetar("add", 1, OperatorFamily::Tensor),
            )
            .with_input(TensorEdgeId::new(disconnected))
            .with_input(TensorEdgeId::new(disconnected))
            .with_output(TensorEdgeId::new("unused")),
        );
        graph.validate(&initial_operator_catalog()).unwrap();
        validate_first_scope_graph(&graph).unwrap();
        assert!(
            validate_encoder_graph_boundary(&graph, &request).is_err(),
            "the {disconnected} input must contribute to hidden_states"
        );
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn fixed_silu_components_reject_unknown_and_incompatible_activations() {
    let fixtures: &[(&[u8], &[u8])] = &[
        (
            QWEN_REAL_COMPONENT_BYTES,
            QWEN_REAL_COMPONENT_MANIFEST_BYTES,
        ),
        (
            LLAMA_REAL_COMPONENT_BYTES,
            LLAMA_REAL_COMPONENT_MANIFEST_BYTES,
        ),
        (
            include_bytes!("../../../fixtures/components/deepseek-real.component.wasm"),
            include_bytes!(
                "../../../fixtures/components/deepseek-real.component.wasm.magnetar-component.yaml"
            ),
        ),
    ];
    let fixture = e2e_fixture().unwrap();
    for (bytes, manifest) in fixtures {
        let digest = ComponentDigest::sha256(bytes);
        let trust = ComponentTrustStore::default().trust_digest(&digest.value);
        register_inference_component_artifact(bytes.to_vec(), manifest.to_vec(), &trust).unwrap();
        for activation in [None, Some("gelu"), Some("unknown")] {
            let mut config = architecture_config_from_first_native_model_config(&fixture.config);
            config.hidden_activation = activation.map(str::to_string);
            assert!(
                build_first_native_graphs_from_named_component(
                    &digest,
                    &config,
                    &fixture.identity,
                    2
                )
                .is_err(),
                "component {digest:?} accepted activation {activation:?}"
            );
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn mistral_component_reads_activation_and_per_layer_windows() {
    let bytes = include_bytes!("../../../fixtures/components/mistral-real.component.wasm");
    let manifest = include_bytes!(
        "../../../fixtures/components/mistral-real.component.wasm.magnetar-component.yaml"
    );
    let digest = ComponentDigest::sha256(bytes);
    let trust = ComponentTrustStore::default().trust_digest(&digest.value);
    register_inference_component_artifact(bytes.to_vec(), manifest.to_vec(), &trust).unwrap();
    let fixture = e2e_fixture().unwrap();
    let mut config = architecture_config_from_first_native_model_config(&fixture.config);
    config.hidden_activation = Some("silu".into());
    config.layer_layout = Some(vec![
        crate::LayerSpec {
            sliding_window: Some(2),
            head_dim: config.head_dim,
            num_key_value_heads: config.num_key_value_heads,
            rope_theta: config.rope_theta,
            partial_rotary_factor: None,
            value_from_key: false,
            kv_source_layer: None,
            intermediate_size: config.intermediate_size,
        };
        config.num_hidden_layers as usize
    ]);
    let (graphs, _, _) =
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4)
            .expect("the new component reads its required configuration");
    for graph in [&graphs.prefill, &graphs.decode] {
        let attention = graph
            .nodes
            .values()
            .find(|node| node.operator.name() == "attention")
            .unwrap();
        assert_eq!(
            attention.attributes.get("window_size"),
            Some(&OperatorAttributeValue::Integer(2))
        );
    }
    config.hidden_activation = None;
    assert!(
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4)
            .is_err()
    );
    config.hidden_activation = Some("gelu".into());
    assert!(
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4)
            .is_err()
    );
    config.hidden_activation = Some("silu".into());
    config.layer_layout = None;
    let (graphs, _, _) =
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4)
            .unwrap();
    assert!(
        graphs
            .prefill
            .nodes
            .values()
            .filter(|node| node.operator.name() == "attention")
            .all(|node| !node.attributes.contains_key("window_size"))
    );
    config.rope_layers = Some(vec![false; config.num_hidden_layers as usize]);
    assert!(
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4)
            .is_err(),
        "a pre-1.9 component must not ignore the declared per-layer positional encoding"
    );
    config.rope_layers = None;
    let mut tensors = fixture.manifest.tensors.clone();
    build_first_native_graphs_from_named_component_for_artifact(
        &digest,
        &config,
        &tensors,
        &fixture.identity,
        4,
    )
    .expect("the Component can build from the real inventory");
    tensors.retain(|tensor| tensor.name != "layers.0.input_norm");
    assert!(
        build_first_native_graphs_from_named_component_for_artifact(
            &digest,
            &config,
            &tensors,
            &fixture.identity,
            4,
        )
        .is_err(),
        "a missing weight cannot be fabricated from architecture defaults"
    );
    let mut tensors = fixture.manifest.tensors.clone();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "layers.0.self_attn.q_proj")
        .unwrap()
        .shape = vec![1, 1];
    assert!(
        build_first_native_graphs_from_named_component_for_artifact(
            &digest,
            &config,
            &tensors,
            &fixture.identity,
            4,
        )
        .is_err(),
        "a declared weight with the wrong shape must fail graph validation"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn e2e_two_segment_split_produces_identical_output_to_full_graph() {
    check_two_segment_split_produces_identical_output_to_full_graph().expect(
        "splitting a real forward pass into two segment Model Instances, bridged \
                  through a real hidden-state hand-off, must bit-for-bit match running the \
                  same prompt through the one full graph",
    );
}

/// Consolidates every assertion that depends on `QWEN_REAL_COMPONENT_BYTES`'s
/// digest into one sequential test, deliberately -- not split across
/// several `#[test]` functions. `REGISTERED_COMPONENT_RUNTIMES` is one
/// process-wide registry shared by every test in this binary, keyed by real
/// content digest; every one of these assertions registers (or attempts to
/// register) the *same* fixture bytes, so the same digest.
///
/// Splitting the untrusted-rejection assertions into their own `#[test]`
/// functions used to be genuinely racy under Rust's default parallel test
/// execution: whichever test's *trusted* registration ran first populated
/// the shared cache entry, after which a *later*, deliberately-untrusted
/// registration attempt for that same digest hit the idempotent-return fast
/// path before ever re-evaluating trust, making the "untrusted artifacts
/// are rejected" assertion pass or fail based on test scheduling instead of
/// behavior -- caught by a real CI failure (this exact race), not found by
/// inspection. That fast path turned out not to be only a test-scheduling
/// hazard: it was the identical bug in production code (Tachyon
/// integration audit MAG-03, tracked as #71) -- `register_inference_component_artifact`'s
/// cache hit returned `Ok(digest)` without ever consulting *this* caller's
/// own `trust`, so any caller could receive an artifact only some other,
/// earlier caller had actually authorized. Fixed by re-evaluating trust
/// against the cache hit on every call, which also means the scheduling
/// race described above can no longer happen -- the mid-test
/// untrusted-after-cached assertion below now passes deterministically
/// regardless of the order these tests run in. Assertions stay
/// consolidated here anyway, both for locality (everything about this one
/// digest's lifecycle in one place) and because splitting them still
/// wouldn't be free of shared-state ordering to reason about.
///
/// This same reasoning is why the Tachyon integration audit MAG-07 proof
/// (two distinct, independently-registered Components served at once) lives
/// at the end of this function instead of its own `#[test]`: a second test
/// that trusts and registers `QWEN_REAL_COMPONENT_BYTES` under its own
/// fresh `ComponentTrustStore` would still share this function's own
/// digest-keyed cache entry.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn register_inference_component_artifact_enforces_trust_is_idempotent_and_matches_the_singleton_path()
 {
    let expected_digest = ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES);

    // No trust granted at all: real bytes, real (matching) declared digest,
    // but an empty ComponentTrustStore -- must be rejected, never silently
    // accepted just because the artifact is well-formed. Must run before
    // any trusted registration below (see this test's own doc comment).
    let untrusted = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default(),
    );
    assert!(
        untrusted.is_err(),
        "an artifact trusted by nothing must not register: {untrusted:?}"
    );

    // The caller's own trust store, naming this artifact's real digest --
    // never `QWEN_REAL_COMPONENT_DIGEST` or any other hardcoded constant.
    let trust = ComponentTrustStore::default().trust_digest(&expected_digest.value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("a caller-trusted, well-formed artifact must register")
    .digest;
    assert_eq!(
        digest, expected_digest,
        "the registry must key by the artifact's own real sha256, not a claim"
    );

    // Idempotent: re-registering the identical bytes under the same trust
    // is a harmless no-op, not an error, and returns the same digest.
    let second = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("re-registering the same bytes is a harmless no-op, not an error")
    .digest;
    assert_eq!(digest, second);

    // Tachyon integration audit MAG-03 / #71: this digest is now cached
    // (registered and trusted above), so this call exercises exactly the
    // cache-hit path -- and must still be rejected for a caller whose own
    // trust store does not name it, the same as the untrusted call at the
    // top of this test did before anything was cached. Before the MAG-03
    // fix, the cache-hit fast path returned `Ok(digest)` unconditionally
    // without ever consulting `trust`, so a caller who authorized nothing
    // would silently receive an artifact only some *other*, earlier caller
    // had actually authorized -- an authorization bypass, not merely the
    // test-scheduling hazard this function's own doc comment above
    // describes. Reject-then-cache-then-reject-again in one sequential
    // test (like every other assertion here) rather than splitting the
    // second rejection into its own `#[test]`, for the identical
    // shared-registry reason.
    let untrusted_after_cached = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default(),
    );
    assert!(
        untrusted_after_cached.is_err(),
        "a caller-trusted digest must not become implicitly trusted for a \
         later caller whose own trust store authorizes nothing, just \
         because the compiled runtime is already cached: {untrusted_after_cached:?}"
    );

    // The load-bearing correctness proof for this generic registry: a
    // Component registered above (a caller-supplied digest/trust, no
    // hardcoded Qwen constant anywhere in the call) produces *exactly* the
    // same graphs -- same operator-sequence hashes, not just the same node
    // counts -- as the pre-existing, hardcoded single-Qwen-singleton path
    // (`build_first_native_graphs_from_real_qwen_component`) does for the
    // identical underlying Component bytes and the identical fixture
    // config/identity. Graph production itself was never Qwen-specific;
    // this proves the generic entry point reaches the exact same real
    // behavior, not a parallel implementation that merely looks similar.
    let fixture = e2e_fixture().expect("fixture builds");
    let prompt_token_count = 2u64;

    let (via_named, _definition, _instance) = build_first_native_graphs_from_named_component(
        &digest,
        &architecture_config_from_first_native_model_config(&fixture.config),
        &fixture.identity,
        prompt_token_count,
    )
    .expect("named-component graph production succeeds");
    let (via_singleton, _definition, _instance) =
        build_first_native_graphs_from_real_qwen_component(&fixture, prompt_token_count)
            .expect("singleton-path graph production succeeds");

    assert_eq!(
        via_named.prefill_node_count,
        via_singleton.prefill_node_count
    );
    assert_eq!(via_named.decode_node_count, via_singleton.decode_node_count);
    let named_prefill_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&via_named.prefill).unwrap());
    let singleton_prefill_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&via_singleton.prefill).unwrap());
    assert_eq!(named_prefill_hash, singleton_prefill_hash);
    let named_decode_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&via_named.decode).unwrap());
    let singleton_decode_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&via_singleton.decode).unwrap());
    assert_eq!(named_decode_hash, singleton_decode_hash);

    // Tachyon integration audit MAG-07: the registry must genuinely serve a
    // *second*, structurally unrelated Component at the same time as the
    // real Qwen Component registered above -- not merely accept a
    // caller-supplied digest that happens to resolve to the one hardcoded
    // Qwen singleton. `SYNTHETIC_MINIMAL_COMPONENT_BYTES` implements the
    // same `model-component-graph-producer` world but with every decoder
    // layer omitted (`embedding -> rmsnorm -> matmul`), so its node count
    // and operator-sequence hash can never coincide with Qwen's.
    let synthetic_digest = ComponentDigest::sha256(SYNTHETIC_MINIMAL_COMPONENT_BYTES);
    assert_ne!(
        synthetic_digest, expected_digest,
        "the two fixtures must be genuinely distinct artifacts"
    );
    let synthetic_trust = ComponentTrustStore::default().trust_digest(&synthetic_digest.value);
    let registered_synthetic_digest = register_inference_component_artifact(
        SYNTHETIC_MINIMAL_COMPONENT_BYTES.to_vec(),
        SYNTHETIC_MINIMAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &synthetic_trust,
    )
    .expect("the synthetic minimal Component must also register, alongside Qwen")
    .digest;
    assert_eq!(registered_synthetic_digest, synthetic_digest);

    let (synthetic_graphs, _definition, _instance) =
        build_first_native_graphs_from_named_component(
            &synthetic_digest,
            &architecture_config_from_first_native_model_config(&fixture.config),
            &fixture.identity,
            prompt_token_count,
        )
        .expect("named-component graph production succeeds for the synthetic Component too");
    assert_ne!(
        via_named.prefill_node_count, synthetic_graphs.prefill_node_count,
        "a full Qwen layer's worth of nodes must never coincide with the layer-less synthetic graph"
    );
    assert_ne!(
        via_named.decode_node_count,
        synthetic_graphs.decode_node_count
    );
    let synthetic_prefill_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&synthetic_graphs.prefill).unwrap());
    assert_ne!(named_prefill_hash, synthetic_prefill_hash);
    let mut no_activation = architecture_config_from_first_native_model_config(&fixture.config);
    no_activation.hidden_activation = None;
    build_first_native_graphs_from_named_component(
        &synthetic_digest,
        &no_activation,
        &fixture.identity,
        prompt_token_count,
    )
    .expect("a Component with no MLP may explicitly accept an unknown activation");

    // This real older Component can otherwise build a graph, but cannot
    // observe the newer hybrid schema and must never silently omit it.
    let mut hybrid = architecture_config_from_first_native_model_config(&fixture.config);
    hybrid.decoder_extensions.mamba2_hybrid = Some(crate::Mamba2HybridConfig {
        layers: vec![crate::HybridDecoderBlock::Mamba2; hybrid.num_hidden_layers as usize],
        heads: 2,
        head_dim: 2,
        groups: 1,
        state_dim: 2,
        conv_kernel: 3,
        epsilon: 1e-5,
        dt_min: 0.0,
        dt_max: None,
        conv_bias: false,
        linear_bias: false,
    });
    hybrid.validate().unwrap();
    let error = build_first_native_graphs_from_named_component(
        &synthetic_digest,
        &hybrid,
        &fixture.identity,
        prompt_token_count,
    )
    .map(|_| ())
    .expect_err("an older Component must not ignore a hybrid decoder")
    .to_string();
    assert!(error.contains("mamba2-hybrid"), "{error}");

    // The same old Component must also refuse a declared 1.18 geodesic form
    // and its explicit expert counts, even when it can build a trivial graph.
    let mut geodesic = architecture_config_from_first_native_model_config(&fixture.config);
    geodesic.num_key_value_heads = 1;
    geodesic.attention_bias = false;
    geodesic.mixture_of_experts = Some(crate::MixtureOfExpertsConfig {
        experts: 2,
        experts_per_token: 1,
        expert_intermediate_size: 4,
        shared_expert_intermediate_size: None,
        normalize_top_k: false,
    });
    geodesic.expert_routing = Some(crate::ExpertRoutingConfig {
        scoring: crate::ExpertScoring::Sigmoid,
        groups: None,
        routed_scaling_factor: 1.0,
        selection_bias: false,
        normalization: Some(crate::ExpertNormalization::Never),
        shared_expert_gated: false,
    });
    geodesic.decoder_extensions.geodesic_hybrid = Some(crate::GeodesicHybridConfig {
        layers: vec![crate::GeodesicHybridMixer::Mamba3],
        mamba3: crate::Mamba3MixerConfig {
            heads: 2,
            head_dim: 4,
            groups: 1,
            rank: 1,
            state_dim: 4,
            angles: 1,
            epsilon: 1e-5,
            decay_floor: 1e-4,
            zero_centered_norm: false,
        },
        attention: crate::DifferentialTpaConfig {
            query_heads: 2,
            signal_heads: 1,
            kv_heads: 1,
            head_dim: 2,
            rank: 1,
            epsilon: 1e-5,
            zero_centered_norm: false,
            score_scale: 0.5,
            softcap: 0.0,
            window_left: 2,
            round_bfloat16: false,
        },
        attention_gate: None,
        routed_input_size: 2,
        embedding_l2_epsilon: 1e-5,
        max_positions: 32,
    });
    geodesic.validate().unwrap();
    let error = build_first_native_graphs_from_named_component(
        &synthetic_digest,
        &geodesic,
        &fixture.identity,
        prompt_token_count,
    )
    .map(|_| ())
    .expect_err("an older Component must not ignore a geodesic hybrid")
    .to_string();
    assert!(error.contains("geodesic-hybrid"), "{error}");
    assert!(error.contains("mixture-of-experts"), "{error}");

    // A real 1.18 Component can read and validate the same configuration.
    // It is synthetic and deliberately constructs no hybrid decoder layers.
    let geodesic_bytes =
        include_bytes!("../../../fixtures/components/geodesic-hybrid-graph-probe.component.wasm");
    let geodesic_digest = ComponentDigest::sha256(geodesic_bytes);
    let geodesic_manifest = include_str!(
        "../../../fixtures/components/synthetic-minimal.component.wasm.magnetar-component.yaml"
    )
    .replace(
        "sha256:d2f51fb85cf7a33edadc3adcdd8bc7c37f2083e6c18bd461da269092b0ebe114",
        &geodesic_digest.value,
    )
    .replace(
        "magnetar.test.synthetic-minimal",
        "magnetar.test.geodesic-config",
    )
    .replace("1.8.0", "1.18.0");
    register_inference_component_artifact(
        geodesic_bytes.to_vec(),
        geodesic_manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&geodesic_digest.value),
    )
    .unwrap();
    let build_geodesic = |length| {
        build_first_native_graphs_from_named_component(
            &geodesic_digest,
            &geodesic,
            &fixture.identity,
            length,
        )
    };
    build_geodesic(2).expect("the 1.18 Component reads the complete configuration");
    let error = build_geodesic(3)
        .map(|_| ())
        .expect_err("omitting expert counts must be refused")
        .to_string();
    assert!(error.contains("mixture-of-experts"), "{error}");
    let error = build_geodesic(4)
        .map(|_| ())
        .expect_err("omitting geodesic configuration must be refused")
        .to_string();
    assert!(error.contains("geodesic-hybrid"), "{error}");

    // The pre-1.8 version of this same fixture cannot distinguish known and
    // unknown activation values. It must be rejected for both, even though
    // it could otherwise construct a graph successfully.
    let legacy_bytes =
        include_bytes!("../../../fixtures/components/synthetic-legacy.component.wasm");
    let legacy_manifest = include_bytes!(
        "../../../fixtures/components/synthetic-legacy.component.wasm.magnetar-component.yaml"
    );
    let legacy_digest = ComponentDigest::sha256(legacy_bytes);
    let legacy_trust = ComponentTrustStore::default().trust_digest(&legacy_digest.value);
    register_inference_component_artifact(
        legacy_bytes.to_vec(),
        legacy_manifest.to_vec(),
        &legacy_trust,
    )
    .expect("the legacy fixture registers before graph validation");
    for activation in [None, Some("silu")] {
        let mut config = architecture_config_from_first_native_model_config(&fixture.config);
        config.hidden_activation = activation.map(str::to_string);
        let error = build_first_native_graphs_from_named_component(
            &legacy_digest,
            &config,
            &fixture.identity,
            prompt_token_count,
        )
        .map(|_| ())
        .expect_err("an older Component must not ignore activation")
        .to_string();
        assert!(error.contains("hidden-activation"), "{error}");
    }

    // Building the synthetic Component's graphs must not disturb the real
    // Qwen Component's own registered runtime: building from the Qwen
    // digest again still succeeds and still matches the singleton path.
    let (qwen_graphs_again, _definition, _instance) = build_first_native_graphs_from_named_component(
        &digest,
        &architecture_config_from_first_native_model_config(&fixture.config),
        &fixture.identity,
        prompt_token_count,
    )
    .expect("the real Qwen Component's own runtime remains usable after another Component registers");
    let qwen_again_prefill_hash = qwen_operator_sequence_hash(
        &qwen_graph_operator_codes(&qwen_graphs_again.prefill).unwrap(),
    );
    assert_eq!(qwen_again_prefill_hash, singleton_prefill_hash);
}

/// Proves the generic Component registry genuinely serves a second,
/// *real* production model architecture family -- not merely a synthetic
/// fixture (see the registry test above) or a caller-supplied digest that
/// always resolves back to the one hardcoded Qwen singleton. The real
/// Llama Component (`components/llama`) implements graph-building logic
/// structurally identical to the real Qwen Component's own: both are real
/// instances of the same pre-norm/RoPE/grouped-query-attention/SwiGLU
/// decoder block (Qwen2's architecture is Llama's with an added QKV bias
/// term, not a different block shape), so this test proves two distinct
/// claims that together justify that design: (1) for the *same*
/// `architecture-config` the independently-compiled Llama binary produces
/// byte-identical graphs (node counts and operator-sequence hashes) to the
/// Qwen binary -- the contract's genericity is real, not merely a
/// documentation claim; and (2) the same Llama binary produces genuinely
/// different graphs when `attention-bias` differs, driven entirely by
/// `model-config`, never by a hardcoded branch in either Component --
/// a real Llama checkpoint's own bias-free config and a real Qwen2
/// checkpoint's own bias-bearing config reach this same code path
/// correctly.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn build_first_native_graphs_from_named_component_serves_a_real_second_architecture_family() {
    let llama_digest = ComponentDigest::sha256(LLAMA_REAL_COMPONENT_BYTES);
    let qwen_digest = ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES);
    assert_ne!(
        llama_digest, qwen_digest,
        "independently-compiled Llama and Qwen Component binaries must have distinct real digests"
    );
    let trust = ComponentTrustStore::default().trust_digest(&llama_digest.value);
    let registered = register_inference_component_artifact(
        LLAMA_REAL_COMPONENT_BYTES.to_vec(),
        LLAMA_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("the real Llama Component must register")
    .digest;
    assert_eq!(registered, llama_digest);
    assert!(
        registered_component_exports_extend_graph(&llama_digest).unwrap(),
        "the prepared real Llama 1.21.0 executable exports build-extend-graph"
    );

    // e2e_fixture()'s own config has `attention_bias: false` (`FirstNativeModelConfig::
    // new`'s default) -- the same value a real, bias-free Llama checkpoint
    // would carry, and (not coincidentally) what the pre-existing Qwen
    // singleton path itself already builds graphs against elsewhere in
    // this file.
    let fixture = e2e_fixture().expect("fixture builds");
    assert!(
        !fixture.config.attention_bias,
        "this comparison assumes the fixture's own default (no QKV bias)"
    );
    let prompt_token_count = 2u64;

    let (llama_graphs, _definition, _instance) = build_first_native_graphs_from_named_component(
        &llama_digest,
        &architecture_config_from_first_native_model_config(&fixture.config),
        &fixture.identity,
        prompt_token_count,
    )
    .expect("named-component graph production succeeds for the real Llama Component");
    let (qwen_singleton_graphs, _definition, _instance) =
        build_first_native_graphs_from_real_qwen_component(&fixture, prompt_token_count)
            .expect("singleton-path graph production succeeds");

    assert_eq!(
        llama_graphs.prefill_node_count, qwen_singleton_graphs.prefill_node_count,
        "for the same bias-free config, the independently-compiled Llama and Qwen binaries must \
         produce the same node count -- their graph-building logic is the same generic decoder"
    );
    assert_eq!(
        llama_graphs.decode_node_count,
        qwen_singleton_graphs.decode_node_count
    );
    let llama_prefill_hash =
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&llama_graphs.prefill).unwrap());
    let qwen_singleton_prefill_hash = qwen_operator_sequence_hash(
        &qwen_graph_operator_codes(&qwen_singleton_graphs.prefill).unwrap(),
    );
    assert_eq!(
        llama_prefill_hash, qwen_singleton_prefill_hash,
        "the same operator sequence, not just the same node count"
    );

    // Now prove the same real Llama binary correctly reacts to a
    // bias-bearing config (what a real Qwen2 checkpoint would carry): more
    // nodes (one `add` per q/k/v bias), a different operator sequence --
    // driven entirely by `model-config`, not a hardcoded per-family branch
    // in the Component.
    let mut biased_config = fixture.config.clone();
    biased_config.attention_bias = true;
    let (llama_biased_graphs, _definition, _instance) =
        build_first_native_graphs_from_named_component(
            &llama_digest,
            &architecture_config_from_first_native_model_config(&biased_config),
            &fixture.identity,
            prompt_token_count,
        )
        .expect(
            "the same real Llama Component binary also handles a bias-bearing config correctly",
        );
    assert_ne!(
        llama_graphs.prefill_node_count, llama_biased_graphs.prefill_node_count,
        "attention_bias must add one bias node per q/k/v projection, per layer"
    );
    let llama_biased_prefill_hash = qwen_operator_sequence_hash(
        &qwen_graph_operator_codes(&llama_biased_graphs.prefill).unwrap(),
    );
    assert_ne!(llama_prefill_hash, llama_biased_prefill_hash);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn build_first_native_graphs_from_named_component_fails_closed_for_an_unregistered_digest() {
    let never_registered = ComponentDigest::parse(
        "sha256",
        "0000000000000000000000000000000000000000000000000000000000000000",
    );
    let fixture = e2e_fixture().expect("fixture builds");
    let result = build_first_native_graphs_from_named_component(
        &never_registered,
        &architecture_config_from_first_native_model_config(&fixture.config),
        &fixture.identity,
        2,
    );
    match result {
        Err(E2eConformanceError::ModelComponentFailed { .. }) => {}
        Err(other) => panic!(
            "an unregistered digest must fail with ModelComponentFailed, got a different error: {other:?}"
        ),
        Ok(_) => {
            panic!("an unregistered digest must fail closed, not silently build a fallback graph")
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn extend_export_detection_uses_root_executable_exports_not_import_versions() {
    let mut contract = ComponentContract::default();
    contract.imports.insert(ComponentImportRequirement::new(
        WitInterface::new("magnetar:model-component-graph/graph-builder", "1.21.0"),
        ComponentInterfaceShape::Interface,
    ));
    assert!(
        !contract_exports_root_function(&contract, "build-extend-graph"),
        "a 1.21 import alone proves nothing about exports"
    );
    contract.exports.insert(ComponentExportDescription::new(
        WitInterface::new("build-extend-graph", "1.21.0"),
        ComponentInterfaceShape::Function,
    ));
    assert!(
        !contract_exports_root_function(&contract, "build-extend-graph"),
        "a versioned interface function is not a root world export"
    );
    contract.exports.insert(ComponentExportDescription::new(
        WitInterface::new("build-extend-graph", ""),
        ComponentInterfaceShape::Interface,
    ));
    assert!(
        !contract_exports_root_function(&contract, "build-extend-graph"),
        "an interface with the same name is not the required function"
    );
    contract.exports.insert(ComponentExportDescription::new(
        WitInterface::new("build-extend-graph", ""),
        ComponentInterfaceShape::Function,
    ));
    assert!(contract_exports_root_function(
        &contract,
        "build-extend-graph"
    ));
}

/// Contract 1.20.0/1.21.0 generic-authorization and linking evidence
/// (`verify-speculative-and-mtp-generation`): the generic registry links both
/// real Qwen binaries under Wasmtime and builds equivalent prefill/decode
/// graphs. The current fixture imports `graph-builder`, `model-config` and the
/// types-only `expert-popularity` interface at 1.21.0; the retained fixture
/// keeps the 1.20.0 coverage explicit instead of silently moving to 1.21.0.
///
/// Non-executable custom sections give both real binaries fresh digests, so
/// registration cannot be satisfied by a cache entry populated by another
/// test and the current fixture's `expert-priors` count starts at zero. An
/// equal-length 1.21.0 -> 1.22.0 byte replacement retains a synthetic
/// unauthorized-version case. Registration validates digest, manifest/
/// executable contract and trust, but the first instantiate/link must fail
/// closed for 1.22.0. This proves import authorization, existing graph
/// behavior, executable-export detection and extend-graph construction. It
/// claims no multi-row attention execution or GPU evidence; those are covered
/// separately on the production verify path and the CUDA runner.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn generic_registry_links_real_1_20_and_1_21_components_and_rejects_1_22() {
    // Same-length byte replacement keeps every offset in the component
    // binary valid for the unauthorized case below. Registration compares the
    // manifest with the executable's actual imports; this is not a manifest-
    // only version bump, and the first instantiate/link must reject 1.22.0.
    fn relink_version(bytes: &[u8], from: &[u8], to: &[u8]) -> (Vec<u8>, usize) {
        assert_eq!(
            from.len(),
            to.len(),
            "the replacement must keep the binary's length"
        );
        let mut out = Vec::with_capacity(bytes.len());
        let mut rest = bytes;
        let mut replacements = 0;
        while let Some(position) = rest.windows(from.len()).position(|window| window == from) {
            out.extend_from_slice(&rest[..position]);
            out.extend_from_slice(to);
            rest = &rest[position + from.len()..];
            replacements += 1;
        }
        out.extend_from_slice(rest);
        (out, replacements)
    }

    // Append a custom section, never executable code, to obtain a fresh
    // digest while preserving the real Component's imports and exports.
    fn fresh_artifact(
        bytes: &[u8],
        manifest_bytes: &[u8],
        original_digest: &str,
        marker: &str,
    ) -> (Vec<u8>, Vec<u8>, ComponentDigest) {
        let name = format!("contract-link-test {marker}");
        assert!(name.len() < 127, "the custom-section name fits one byte");
        let mut fresh = bytes.to_vec();
        fresh.extend([0, name.len() as u8 + 1, name.len() as u8]);
        fresh.extend(name.as_bytes());
        let digest = ComponentDigest::sha256(&fresh);
        let manifest = String::from_utf8(manifest_bytes.to_vec())
            .expect("the checked-in manifest is UTF-8")
            .replace(original_digest, &digest.value)
            .into_bytes();
        (fresh, manifest, digest)
    }

    let original_digest = ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES);
    assert_eq!(original_digest.value, QWEN_REAL_COMPONENT_DIGEST);
    let original_legacy_digest = ComponentDigest::sha256(QWEN_1_20_COMPONENT_BYTES);
    let (current_bytes, current_manifest, digest) = fresh_artifact(
        QWEN_REAL_COMPONENT_BYTES,
        QWEN_REAL_COMPONENT_MANIFEST_BYTES,
        &original_digest.value,
        "current-1.21",
    );
    let (legacy_bytes, legacy_manifest, legacy_digest) = fresh_artifact(
        QWEN_1_20_COMPONENT_BYTES,
        QWEN_1_20_COMPONENT_MANIFEST_BYTES,
        &original_legacy_digest.value,
        "legacy-1.20",
    );
    assert_ne!(digest, original_digest);
    assert_ne!(legacy_digest, original_legacy_digest);

    let registered = register_inference_component_artifact(
        current_bytes.clone(),
        current_manifest.clone(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .expect("the real 1.21.0 Component must register through the generic registry");
    assert_eq!(registered.digest, digest);
    assert!(
        registered_component_targets_history_prefill_contract(&digest).unwrap(),
        "1.21.0 imports satisfy the 1.19.0 history-prefill gate"
    );

    let legacy_registered = register_inference_component_artifact(
        legacy_bytes,
        legacy_manifest,
        &ComponentTrustStore::default().trust_digest(&legacy_digest.value),
    )
    .expect("the retained real 1.20.0 Component must still register");
    assert_eq!(legacy_registered.digest, legacy_digest);
    assert!(
        registered_component_targets_history_prefill_contract(&legacy_digest).unwrap(),
        "1.20.0 imports satisfy the 1.19.0 history-prefill gate"
    );
    assert!(
        registered_component_exports_extend_graph(&digest).unwrap(),
        "the prepared 1.21.0 executable exports build-extend-graph"
    );
    assert!(
        !registered_component_exports_extend_graph(&legacy_digest).unwrap(),
        "the prepared 1.20.0 executable has no extend export"
    );
    assert!(qwen_real_component_exports_extend_graph().unwrap());

    // Real Wasmtime linking for both actual binaries. Node counts alone are
    // insufficient: compare the operator-sequence hashes as well.
    let fixture = e2e_fixture().expect("fixture builds");
    let config = architecture_config_from_first_native_model_config(&fixture.config);
    let prompt_token_count = 2u64;
    let graph_evidence = |component: &ComponentDigest| {
        let (graphs, _, _) = build_first_native_graphs_from_named_component(
            component,
            &config,
            &fixture.identity,
            prompt_token_count,
        )
        .expect("a registered real Component builds graphs through real Wasmtime imports");
        let prefill_hash =
            qwen_operator_sequence_hash(&qwen_graph_operator_codes(&graphs.prefill).unwrap());
        let decode_hash =
            qwen_operator_sequence_hash(&qwen_graph_operator_codes(&graphs.decode).unwrap());
        (
            graphs.prefill_node_count,
            graphs.decode_node_count,
            prefill_hash,
            decode_hash,
        )
    };
    let current = graph_evidence(&digest);
    let legacy = graph_evidence(&legacy_digest);
    let (singleton_graphs, _, _) =
        build_first_native_graphs_from_real_qwen_component(&fixture, prompt_token_count)
            .expect("singleton-path graph production succeeds");
    let singleton = (
        singleton_graphs.prefill_node_count,
        singleton_graphs.decode_node_count,
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&singleton_graphs.prefill).unwrap()),
        qwen_operator_sequence_hash(&qwen_graph_operator_codes(&singleton_graphs.decode).unwrap()),
    );
    assert_eq!(
        current, singleton,
        "the generic 1.21.0 path must match the digest-locked singleton"
    );
    assert_eq!(
        legacy, current,
        "the additive 1.21.0 contract must preserve the real 1.20.0 graphs"
    );

    // The new export is really invoked with (cached, length), not merely
    // detected. At length one it is the very same Decode graph as the old
    // export. Qwen records the requested position in begin-graph's identity
    // and bounds; its nodes and edges are position-independent because
    // execution receives the advancing absolute-position override. The
    // production all-rejected test executes one cached graph at several
    // positions and checks token identity against target-only generation.
    let weight_shapes = weight_shapes_for_architecture_config(&config);
    let extend = |component: &ComponentDigest, cached_token_count, sequence_length| {
        build_first_native_extend_graph_from_named_component(
            component,
            &FirstNativeExtendGraphRequest {
                architecture: &config,
                weight_shapes: &weight_shapes,
                identity: &fixture.identity,
                cached_token_count,
                sequence_length,
                max_positions: fixture.config.architecture.context_length,
            },
        )
    };
    let (decode_at_two, _, _) =
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 2)
            .unwrap();
    let extend_at_two = extend(&digest, 2, 1).expect("the real extend export runs");
    assert_eq!(
        semantic_graph_fingerprint(&extend_at_two),
        semantic_graph_fingerprint(&decode_at_two.decode),
        "build-extend-graph(c, 1) must equal build-decode-graph(c)"
    );
    let multi_at_two = extend(&digest, 2, 3).expect("three rows at position two");
    let multi_at_four = extend(&digest, 4, 3).expect("three rows at position four");
    assert!(
        multi_at_two.id.to_string().ends_with("-3-2"),
        "the graph identity records length 3 at cached position 2"
    );
    assert!(
        multi_at_four.id.to_string().ends_with("-3-4"),
        "the graph identity records length 3 at cached position 4"
    );
    assert!(
        crate::first_native_runtime::session_steps::extend_graph_nodes_and_edges_match(
            &multi_at_two,
            &multi_at_four
        ),
        "the requested position changes neither Qwen's nodes nor its tensor/KV edges"
    );
    let mut position_baked = multi_at_four.clone();
    position_baked
        .nodes
        .values_mut()
        .next()
        .expect("the real graph has nodes")
        .attributes
        .insert(
            "position_offset".into(),
            OperatorAttributeValue::Integer(99),
        );
    assert!(
        !crate::first_native_runtime::session_steps::extend_graph_nodes_and_edges_match(
            &multi_at_two,
            &position_baked
        ),
        "a position-baked node fails the length-only reuse qualification"
    );
    assert_ne!(
        multi_at_two.identity_key(),
        multi_at_four.identity_key(),
        "begin-graph still validates each requested position on a build"
    );
    assert!(
        extend(&legacy_digest, 2, 3).is_err(),
        "an old Component fails closed instead of substituting another graph recipe"
    );

    // The fresh digest makes this count independent of every other test. The
    // types-only 1.21.0 interface is authorized and the real export serves a
    // valid ranking exactly once, independently of the extend-graph checks.
    let outcome =
        request_expert_ranking_from_named_component(&digest, &expert_shaped_config(48, 512))
            .expect("the expert-priors request succeeds for the fresh 1.21.0 Component");
    let ExpertRankingOutcome::Valid(ranking) = &outcome else {
        panic!("expected a valid ranking from the fresh 1.21.0 Component, got {outcome:?}");
    };
    assert_eq!(ranking.len(), 24_576);
    assert_eq!((ranking.layers(), ranking.experts_per_layer()), (48, 512));
    assert_eq!(
        registered_component_expert_priors_invocations(&digest).unwrap(),
        1,
        "the Runtime asked the fresh 1.21.0 Component for its ranking exactly once"
    );

    // Registration validates digest, manifest/executable contract and trust,
    // not import authorization. The first instantiate/link is therefore the
    // fail-closed boundary for a version still absent from the allow-list.
    let (unauthorized, unauthorized_replacements) =
        relink_version(&current_bytes, b"1.21.0", b"1.22.0");
    assert!(
        unauthorized_replacements > 0,
        "the checked-in Component must import the 1.21.0 contract"
    );
    let unauthorized_digest = ComponentDigest::sha256(&unauthorized);
    assert_ne!(unauthorized_digest, digest);
    let unauthorized_manifest = String::from_utf8(current_manifest)
        .expect("the checked-in manifest is UTF-8")
        .replace("1.21.0", "1.22.0")
        .replace(&digest.value, &unauthorized_digest.value);
    register_inference_component_artifact(
        unauthorized,
        unauthorized_manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&unauthorized_digest.value),
    )
    .expect("registration validates the artifact before import authorization");
    let error = build_first_native_graphs_from_named_component(
        &unauthorized_digest,
        &config,
        &fixture.identity,
        prompt_token_count,
    )
    .map(|_| ())
    .expect_err("a still-unauthorized 1.22.0 Component must not instantiate")
    .to_string();
    assert!(
        error.contains("is not authorized to import WIT interface"),
        "{error}"
    );
    assert!(error.contains("1.22.0"), "{error}");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn probe_qwen_component_at_contract_1_20_0() {
    // Exploration only: reads a Qwen Component compiled against 1.20.0 from
    // MAGNETAR_QWEN_120_COMPONENT and reports, stage by stage, what the Runtime
    // does with it. It skips when the variable is not set, silently in CI:
    // no workflow sets it, so this probe checks nothing there. The enforced
    // 1.20.0 tests are `probe_qwen_1_20_history_prefill_matches_the_whole_prompt`,
    // `probe_qwen_1_20_hybrid_history_prefill_matches_the_whole_prompt` and
    // `the_qwen_components_history_prefill_continues_the_tiny_qwen3_5_checkpoint`
    // (`qwen3_5_tests.rs`): they do not skip, and run in every `cargo test` on
    // the retained 1.20.0 compatibility fixture.
    let Ok(path) = std::env::var("MAGNETAR_QWEN_120_COMPONENT") else {
        eprintln!("probe skipped: MAGNETAR_QWEN_120_COMPONENT is not set");
        return;
    };
    let _turn = qwen_component_test_lock();
    let bytes = std::fs::read(&path).unwrap();
    let digest = ComponentDigest::sha256(&bytes);
    let manifest =
        include_str!("../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml")
            .replace(
                "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
                &digest.value,
            )
            .replace("1.14.0", "1.20.0")
            .replace("  exports: []", "  exports: []\n");
    // The executable also imports the types-only `expert-popularity` interface.
    let manifest = manifest.replace(
        "      interface: \"model-config\"\n      version: \"1.20.0\"\n",
        "      interface: \"model-config\"\n      version: \"1.20.0\"\n    - package: \"magnetar:model-component-graph\"\n      interface: \"expert-popularity\"\n      version: \"1.20.0\"\n",
    );
    assert!(manifest.contains("expert-popularity"));
    let registered = register_inference_component_artifact(
        bytes.clone(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    );
    eprintln!(
        "PROBE stage 1, registration: {:?}",
        registered.as_ref().map(|_| "ok")
    );
    if let Err(error) = &registered {
        eprintln!("PROBE stage 1 error: {error:?}");
        panic!("registration failed (see PROBE lines)");
    }
    let history = registered_component_targets_history_prefill_contract(&digest);
    eprintln!("PROBE stage 2, history prefill contract flag: {history:?}");
    let fixture = e2e_fixture().unwrap();
    let mut config = architecture_config_from_first_native_model_config(&fixture.config);
    config.hidden_activation = Some("silu".into());
    let graphs =
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 4);
    eprintln!(
        "PROBE stage 3, prefill and decode graph: {:?}",
        graphs
            .as_ref()
            .map(|(g, _, _)| (g.prefill.nodes.len(), g.decode.nodes.len()))
            .map_err(|e| format!("{e:?}"))
    );

    // Stage 4: the history-aware prefill exports, validated by the Runtime.
    let weights = weight_shapes_for_architecture_config(&config);
    let history_request = |tokens, position, segment| FirstNativeHistoryPrefillGraphRequest {
        architecture: &config,
        weight_shapes: &weights,
        identity: &fixture.identity,
        sequence_length: tokens,
        cached_token_count: position,
        max_positions: 64,
        segment,
    };
    for (tokens, position) in [(2u64, 0u64), (2, 3), (1, 5)] {
        let built = build_first_native_history_prefill_graph_from_named_component(
            &digest,
            &history_request(tokens, position, None),
        );
        eprintln!(
            "PROBE stage 4, history prefill of {tokens} token(s) after {position}: {:?}",
            built
                .as_ref()
                .map(|graph| graph.nodes.len())
                .map_err(|e| format!("{e:?}"))
        );
    }
    let layers = config.num_hidden_layers;
    let built = build_first_native_history_prefill_graph_from_named_component(
        &digest,
        &history_request(2, 3, Some((0, layers))),
    );
    eprintln!(
        "PROBE stage 4, whole-stack segment: {:?}",
        built
            .as_ref()
            .map(|graph| graph.nodes.len())
            .map_err(|e| format!("{e:?}"))
    );
    for rejected in [(0u64, 0u64), (2, 63), (1, u64::MAX)] {
        let built = build_first_native_history_prefill_graph_from_named_component(
            &digest,
            &history_request(rejected.0, rejected.1, None),
        );
        eprintln!(
            "PROBE stage 4, rejected {rejected:?}: is_err={}",
            built.is_err()
        );
    }

    // Stage 5: the optional `expert-priors` export, with a Qwen4-Exp shaped
    // configuration (48 layers, 512 routed experts) bound to the instance.
    let runtime = named_component_runtime(&digest).unwrap();
    let mut manager = runtime.manager.lock().unwrap();
    let instance = manager
        .instantiate_prepared_component(runtime.definition)
        .unwrap();
    let engine_key = manager.engine_instance_key(instance).unwrap().to_string();
    let invoke_priors = |manager: &mut ComponentManager, key: &str, shape: (u32, u32)| {
        let mut shaped = config.clone();
        shaped.num_hidden_layers = shape.0;
        shaped.mixture_of_experts = Some(MixtureOfExpertsConfig {
            experts: shape.1,
            experts_per_token: 10,
            expert_intermediate_size: 512,
            shared_expert_intermediate_size: Some(512),
            normalize_top_k: true,
        });
        runtime.model_config_capability.bind_config(key, shaped);
        manager.invoke(ComponentInvocation::new(
            instance,
            WitInterface::new(
                "magnetar:model-component-graph/model-component-graph-producer",
                "1.0.0",
            ),
            "expert-priors",
        ))
    };
    for shape in [(48u32, 512u32), (48, 256), (40, 256), (24, 64)] {
        match invoke_priors(&mut manager, &engine_key, shape) {
            Ok(result) => match result.values.as_slice() {
                [ComponentValue::Option(Some(ranking))] => {
                    if let ComponentValue::Record(fields) = ranking.as_ref() {
                        let get = |name: &str| {
                            fields
                                .iter()
                                .find(|(n, _)| n == name)
                                .map(|(_, v)| v.clone())
                        };
                        let pairs = match get("pairs") {
                            Some(ComponentValue::List(list)) => list,
                            _ => Vec::new(),
                        };
                        let head: Vec<_> = pairs.iter().take(4).collect();
                        eprintln!(
                            "PROBE stage 5, shape {shape:?}: layers={:?} experts-per-layer={:?} pairs={} head={head:?} source={:?}",
                            get("layers"),
                            get("experts-per-layer"),
                            pairs.len(),
                            get("source"),
                        );
                    } else {
                        eprintln!("PROBE stage 5, shape {shape:?}: unexpected payload {ranking:?}");
                    }
                }
                [ComponentValue::Option(None)] => {
                    eprintln!("PROBE stage 5, shape {shape:?}: none (no bundled ranking)")
                }
                other => eprintln!("PROBE stage 5, shape {shape:?}: unexpected result {other:?}"),
            },
            Err(error) => eprintln!("PROBE stage 5, shape {shape:?}: invocation failed: {error}"),
        }
    }
    // The manager holds one instance at a time: give it back, or the next
    // test that shares this Component cannot instantiate it.
    runtime.model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
}

/// Tests using the current or retained legacy Qwen Component take turns:
/// each registered Component's manager caps how many instances it holds at
/// once (`exceeded resource limit 'instances'`).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
static QWEN_COMPONENT_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn qwen_component_test_lock() -> std::sync::MutexGuard<'static, ()> {
    QWEN_COMPONENT_TESTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Registers the retained real Qwen 1.20.0 compatibility fixture and holds
/// the lock above for the test that asked. The current `qwen-real` fixture is
/// 1.21.0; these tests deliberately keep using the older binary so their name
/// and contract evidence stay accurate. `MAGNETAR_QWEN_120_COMPONENT` names
/// another 1.20.0 build to run the same tests on, registered the way a caller
/// would, with the `expert-popularity` import its manifest declares.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn register_qwen_1_20_component() -> (ComponentDigest, std::sync::MutexGuard<'static, ()>)
{
    let guard = qwen_component_test_lock();
    let Ok(path) = std::env::var("MAGNETAR_QWEN_120_COMPONENT") else {
        let digest = register_inference_component_artifact(
            QWEN_1_20_COMPONENT_BYTES.to_vec(),
            QWEN_1_20_COMPONENT_MANIFEST_BYTES.to_vec(),
            &ComponentTrustStore::default()
                .trust_digest(&ComponentDigest::sha256(QWEN_1_20_COMPONENT_BYTES).value),
        )
        .expect("the retained Qwen 1.20.0 fixture must register")
        .digest;
        return (digest, guard);
    };
    let bytes = std::fs::read(&path).unwrap();
    let digest = ComponentDigest::sha256(&bytes);
    let manifest = include_str!(
        "../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml"
    )
    .replace(
        "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
        &digest.value,
    )
    .replace("1.14.0", "1.20.0")
    .replace(
        "      interface: \"model-config\"\n      version: \"1.20.0\"\n",
        "      interface: \"model-config\"\n      version: \"1.20.0\"\n    - package: \"magnetar:model-component-graph\"\n      interface: \"expert-popularity\"\n      version: \"1.20.0\"\n",
    );
    register_inference_component_artifact(
        bytes,
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();
    (digest, guard)
}

/// A mixture-of-experts configuration of `layers` layers of `experts`
/// routed experts, over the e2e fixture's architecture.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn expert_shaped_config(layers: u32, experts: u32) -> ModelArchitectureConfig {
    let fixture = e2e_fixture().unwrap();
    let mut config = architecture_config_from_first_native_model_config(&fixture.config);
    config.num_hidden_layers = layers;
    config.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts,
        experts_per_token: 10,
        expert_intermediate_size: 512,
        shared_expert_intermediate_size: Some(512),
        normalize_top_k: true,
    });
    config
}

/// `serve-expert-popularity-from-components` 3.2, request/validate leg: the
/// Runtime asks the Qwen Component for its ranking with `model-config`
/// bound and checks what it served; for a Component compiled against an
/// earlier contract the call returns `NotServed`, which does not prove the
/// export was not invoked (PR #458 review: the wording alternative, not a
/// call counter). This registers the checked-in 1.21.0 fixture
/// (`QWEN_REAL_COMPONENT_BYTES`, rebuilt from the current pin) directly, so it runs in
/// every quality job with no environment variable and no silent skip: it
/// fails loudly -- at registration, at the call, or at the outcome match --
/// if the fixture cannot register or serve the rankings. It does not prove
/// the once-per-Model-Instance invocation or the lifetime retention of the
/// kept ranking; those clauses stay open in task 3.5.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn the_runtime_requests_and_validates_the_qwen_components_ranking() {
    // Tests using the current or retained legacy Qwen Component take turns
    // (`qwen_component_test_lock`) because each manager has an instance cap.
    let _turn = qwen_component_test_lock();
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default()
            .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value),
    )
    .expect("the checked-in Qwen 1.21.0 fixture must register")
    .digest;
    // The three checkpoints Strata ranked, with their pair counts.
    for (layers, experts, pairs) in [
        (48u32, 512u32, 24_576usize),
        (48, 256, 12_288),
        (40, 256, 10_240),
    ] {
        let outcome = request_expert_ranking_from_named_component(
            &digest,
            &expert_shaped_config(layers, experts),
        )
        .unwrap();
        let ExpertRankingOutcome::Valid(ranking) = &outcome else {
            panic!("{layers}x{experts}: expected a valid ranking, got {outcome:?}");
        };
        assert_eq!(ranking.len(), pairs, "{layers}x{experts}");
        assert_eq!(
            (ranking.layers(), ranking.experts_per_layer()),
            (layers, experts)
        );
        assert!(ranking.source().contains("Strata"), "{}", ranking.source());
        // Every pair is in range and appears once, as the validator checked.
        let distinct: BTreeSet<_> = ranking.pairs().collect();
        assert_eq!(distinct.len(), pairs);
        assert!(
            distinct
                .iter()
                .all(|&(layer, expert)| layer < layers && expert < experts),
            "{layers}x{experts}: a served pair is out of range"
        );
    }
    // A shape the Component has no ranking for: not served, not an error.
    assert_eq!(
        request_expert_ranking_from_named_component(&digest, &expert_shaped_config(24, 64))
            .unwrap(),
        ExpertRankingOutcome::NotServed
    );

    // The retained real Llama 1.8.0 Component predates `expert-priors` and
    // returns NotServed; this does not prove the export was not invoked
    // (PR #458 review). The current `llama-real` fixture is 1.21.0 and must
    // not silently replace this legacy compatibility case.
    let legacy = ComponentDigest::sha256(LLAMA_1_8_COMPONENT_BYTES);
    register_inference_component_artifact(
        LLAMA_1_8_COMPONENT_BYTES.to_vec(),
        LLAMA_1_8_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default().trust_digest(&legacy.value),
    )
    .unwrap();
    assert_eq!(
        request_expert_ranking_from_named_component(&legacy, &expert_shaped_config(48, 512))
            .unwrap(),
        ExpertRankingOutcome::NotServed
    );
    // A digest nothing registered is a failure of the caller, not advice.
    assert!(
        request_expert_ranking_from_named_component(
            &ComponentDigest::sha256(b"not registered"),
            &expert_shaped_config(48, 512)
        )
        .is_err()
    );
}

/// The whole prompt against the same prompt asked in history-aware chunks,
/// through the Qwen Component built for 1.20.0, on the reference CPU Provider
/// with the fixture's real weights. The logits of every row must agree.
/// Enforced in CI: it runs in every `cargo test` on the checked-in Component and
/// does not skip; `MAGNETAR_QWEN_120_COMPONENT` only swaps in another build.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn probe_qwen_1_20_history_prefill_matches_the_whole_prompt() {
    let (digest, _turn) = register_qwen_1_20_component();

    let fixture = e2e_fixture().unwrap();
    let mut config = architecture_config_from_first_native_model_config(&fixture.config);
    config.hidden_activation = Some("silu".into());
    let weights = weight_shapes_for_architecture_config(&config);
    let real_weights = e2e_fixture_weights_from_real_artifact(&fixture.config).unwrap();
    let mut runtime = build_runtime_trusting_fixture(&fixture);
    let instance =
        load_fixture_instance_with_weights(&fixture, &mut runtime, &real_weights).unwrap();
    let revision = require_ready_first_native_instance(&runtime, &instance)
        .unwrap()
        .status()
        .mutation_version;
    let provider = ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME);
    let vocab = config.vocab_size as u32;
    let ids: Vec<u32> = (0..6u32).map(|index| (index * 7 + 1) % vocab).collect();
    let new_cache = |runtime: &mut Runtime, name: &str| {
        runtime
            .create_kv_cache(KvCache::new(
                KvCacheId::new(name).unwrap(),
                KvCacheScope::Session,
                KvCacheCompatibility::new(
                    GenerationModelReference::ModelInstance(instance.clone()),
                    TokenizerId::new("tokenizer").unwrap(),
                ),
                KvCacheLayoutMetadata::contiguous(
                    config.num_hidden_layers,
                    config.num_key_value_heads,
                    config.head_dim as u32,
                    64,
                    ComputeDType::Float32,
                ),
            ))
            .unwrap()
    };
    let token_bindings = |ids: &[u32]| {
        BTreeMap::from([(
            TensorEdgeId::new("input.token_ids"),
            HostTensor::new(
                [ids.len() as u64],
                ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
            )
            .unwrap(),
        )])
    };

    // The whole prompt in one prefill.
    let (graphs, _, _) =
        build_first_native_graphs_from_named_component(&digest, &config, &fixture.identity, 6)
            .unwrap();
    let whole_cache = new_cache(&mut runtime, "probe-1-20-whole");
    let mut whole_plan = prepare_first_native_plan_for_graph(
        &runtime,
        &graphs.prefill,
        &instance,
        revision,
        6,
        PreparedExecutionPlanGeneration::new(1),
        &provider,
    )
    .unwrap();
    let (_, whole_outputs, _, _) = execute_first_native_graph_materializing(
        &mut runtime,
        &fixture,
        &instance,
        &whole_cache,
        &graphs.prefill,
        &mut whole_plan,
        token_bindings(&ids),
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        Some(KvStoreSpec::owned(64)),
    )
    .unwrap();
    let whole = whole_outputs[&TensorEdgeId::new("logits")].clone();
    let width = whole.data.len() / 6;
    eprintln!("PROBE whole prompt logits shape {:?}", whole.shape);

    // The same prompt in history-aware chunks of 2, 1 and 3 tokens. A second
    // run changes only the first token: the later chunks must then differ,
    // which shows the committed history really reaches them.
    let spread = whole.data.iter().cloned().fold(f32::MIN, f32::max)
        - whole.data.iter().cloned().fold(f32::MAX, f32::min);
    eprintln!("PROBE whole prompt logits spread {spread}");
    assert!(spread > 1e-3, "the whole prompt's logits are degenerate");
    let run_chunks = |runtime: &mut Runtime, cache_name: &str, chunk_ids: &[u32]| {
        let chunk_cache = new_cache(runtime, cache_name);
        let mut history: Option<LayerKvMap> = None;
        let mut start = 0u64;
        let mut per_chunk = Vec::new();
        for (index, tokens) in [2u64, 1, 3].into_iter().enumerate() {
            let request = FirstNativeHistoryPrefillGraphRequest {
                architecture: &config,
                weight_shapes: &weights,
                identity: &fixture.identity,
                sequence_length: tokens,
                cached_token_count: start,
                max_positions: 64,
                segment: None,
            };
            let graph =
                build_first_native_history_prefill_graph_from_named_component(&digest, &request)
                    .unwrap();
            let mut plan = prepare_first_native_plan_for_graph(
                runtime,
                &graph,
                &instance,
                revision,
                tokens,
                PreparedExecutionPlanGeneration::new(2 + index as u64),
                &provider,
            )
            .unwrap();
            let end = start + tokens;
            let (_, outputs, pending, _) = execute_first_native_graph_materializing(
                runtime,
                &fixture,
                &instance,
                &chunk_cache,
                &graph,
                &mut plan,
                token_bindings(&chunk_ids[start as usize..end as usize]),
                history.as_ref(),
                Some(start),
                &mut Vec::new(),
                MaterializedEdges::All,
                None,
                Some(KvStoreSpec::owned(64)),
            )
            .unwrap();
            let logits = &outputs[&TensorEdgeId::new("logits")];
            assert_eq!(
                logits.data.len(),
                tokens as usize * width,
                "chunk {index} shape"
            );
            let expected = &whole.data[start as usize * width..end as usize * width];
            let diff = logits
                .data
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs() / (1e-4 + b.abs()))
                .fold(0.0f32, f32::max);
            per_chunk.push(diff);
            history = Some(pending);
            start = end;
        }
        per_chunk
    };
    let same = run_chunks(&mut runtime, "probe-1-20-chunks", &ids);
    eprintln!("PROBE chunks of the same prompt, worst relative differences per chunk: {same:?}");
    assert!(
        same.iter().all(|diff| *diff < 1e-3),
        "chunked prefill diverges from the whole prompt"
    );
    let mut changed = ids.clone();
    changed[0] = (changed[0] + 3) % vocab;
    let control = run_chunks(&mut runtime, "probe-1-20-control", &changed);
    eprintln!("PROBE control with the first token changed, differences per chunk: {control:?}");
    assert!(
        control[1] > 1e-3 && control[2] > 1e-3,
        "changing the first token did not reach the later chunks"
    );
}

/// What the hybrid history-prefill checks share: a Reference CPU Runtime
/// with one Model Instance for a model configuration and its weights, and
/// the means to run a prompt whole or in chunks of history prefills.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct HistoryRig {
    digest: ComponentDigest,
    config: ModelArchitectureConfig,
    weights: BTreeMap<String, Vec<u64>>,
    weight_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    fixture: E2eFixture,
    runtime: Runtime,
    instance: ModelInstanceId,
    revision: u64,
    provider: ProviderBinding,
    layout: KvCacheLayoutMetadata,
    plans: u64,
}

/// A chunked run: each chunk's worst relative difference from the whole
/// prompt, and every row's logits in order.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct ChunkedRun {
    pub(super) diffs: Vec<f32>,
    pub(super) logits: Vec<f32>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl HistoryRig {
    const MAX_POSITIONS: u64 = 64;

    /// `weights_for` makes the weight tensors from the graph-facing shapes
    /// the Component expects for `config`.
    pub(super) fn new(
        digest: &ComponentDigest,
        model_config: FirstNativeModelConfig,
        config: ModelArchitectureConfig,
        weights_for: impl FnOnce(&BTreeMap<String, Vec<u64>>) -> BTreeMap<String, HostTensor>,
    ) -> Self {
        let weights = weight_shapes_for_architecture_config(&config);
        let weight_bindings = weights_for(&weights)
            .into_iter()
            .map(|(name, tensor)| (TensorEdgeId::new(format!("weight.{name}")), tensor))
            .collect();
        let dense_fixture = e2e_fixture().unwrap();
        let mut runtime = build_runtime_trusting_fixture(&dense_fixture);
        let (instance, _) = load_fixture_instance(&dense_fixture, &mut runtime).unwrap();
        let revision = require_ready_first_native_instance(&runtime, &instance)
            .unwrap()
            .status()
            .mutation_version;
        let layout = KvCacheLayoutMetadata::contiguous(
            model_config.kv_layer_count() as u32,
            config.num_key_value_heads,
            config.head_dim as u32,
            Self::MAX_POSITIONS as u32,
            ComputeDType::Float32,
        )
        .with_layer_row_widths(model_config.kv_row_widths())
        .with_layer_value_row_widths(model_config.kv_value_row_widths());
        let mut fixture = dense_fixture;
        fixture.config = model_config;
        Self {
            digest: digest.clone(),
            config,
            weights,
            weight_bindings,
            fixture,
            runtime,
            instance,
            revision,
            provider: ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME),
            layout,
            plans: 0,
        }
    }

    pub(super) fn new_cache(&mut self, name: &str) -> KvCacheId {
        self.runtime
            .create_kv_cache(KvCache::new(
                KvCacheId::new(name).unwrap(),
                KvCacheScope::Session,
                KvCacheCompatibility::new(
                    GenerationModelReference::ModelInstance(self.instance.clone()),
                    TokenizerId::new("tokenizer").unwrap(),
                ),
                self.layout.clone(),
            ))
            .unwrap()
    }

    fn bindings(&self, ids: &[u32]) -> BTreeMap<TensorEdgeId, HostTensor> {
        let mut result = self.weight_bindings.clone();
        result.insert(
            TensorEdgeId::new("input.token_ids"),
            HostTensor::new(
                [ids.len() as u64],
                ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        result
    }

    /// Runs `graph` for `tokens` rows starting at `start`.
    fn execute(
        &mut self,
        cache: &KvCacheId,
        graph: &ExecutionGraph,
        tokens: u64,
        bindings: BTreeMap<TensorEdgeId, HostTensor>,
        history: Option<&LayerKvMap>,
        start: u64,
    ) -> (HostTensor, LayerKvMap) {
        self.plans += 1;
        let mut plan = prepare_first_native_plan_for_graph(
            &self.runtime,
            graph,
            &self.instance,
            self.revision,
            tokens,
            PreparedExecutionPlanGeneration::new(self.plans),
            &self.provider,
        )
        .unwrap();
        let (_, mut outputs, pending, _) = execute_first_native_graph_materializing(
            &mut self.runtime,
            &self.fixture,
            &self.instance,
            cache,
            graph,
            &mut plan,
            bindings,
            history,
            Some(start),
            &mut Vec::new(),
            MaterializedEdges::All,
            None,
            Some(KvStoreSpec::owned(Self::MAX_POSITIONS)),
        )
        .unwrap();
        (
            outputs.remove(&TensorEdgeId::new("logits")).unwrap(),
            pending,
        )
    }

    /// The whole prompt in one prefill: its logits and its graph.
    pub(super) fn whole_prompt(
        &mut self,
        cache_name: &str,
        ids: &[u32],
    ) -> (HostTensor, ExecutionGraph) {
        let tokens = ids.len() as u64;
        let (graphs, _, _) = build_first_native_graphs_from_named_component(
            &self.digest,
            &self.config,
            &self.fixture.identity,
            tokens,
        )
        .unwrap();
        let cache = self.new_cache(cache_name);
        let bindings = self.bindings(ids);
        let (logits, _) = self.execute(&cache, &graphs.prefill, tokens, bindings, None, 0);
        (logits, graphs.prefill)
    }

    fn history_graph(
        &self,
        tokens: u64,
        start: u64,
        segment: Option<(u32, u32)>,
    ) -> ExecutionGraph {
        let request = FirstNativeHistoryPrefillGraphRequest {
            architecture: &self.config,
            weight_shapes: &self.weights,
            identity: &self.fixture.identity,
            sequence_length: tokens,
            cached_token_count: start,
            max_positions: Self::MAX_POSITIONS,
            segment,
        };
        build_first_native_history_prefill_graph_from_named_component(&self.digest, &request)
            .unwrap()
    }

    /// The prompt as history prefills of `chunks` tokens each, the KV
    /// history travelling from one to the next, compared with the whole
    /// prompt's logits. `reset_state` gives every chunk a fresh cache: the
    /// KV history still travels, but the convolution and delta-rule state
    /// restart from zero. With `split`, every chunk after the first runs as
    /// two segments, layers `[0, split)` then `[split, layers)`, the first's
    /// hidden states feeding the second.
    pub(super) fn run_chunks(
        &mut self,
        cache_name: &str,
        ids: &[u32],
        chunks: &[u64],
        reset_state: bool,
        split: Option<u32>,
        whole: &HostTensor,
    ) -> ChunkedRun {
        assert_eq!(chunks.iter().sum::<u64>(), ids.len() as u64);
        let width = whole.data.len() / ids.len();
        let layers = self.config.num_hidden_layers;
        let mut cache = self.new_cache(cache_name);
        let mut history: Option<LayerKvMap> = None;
        let mut start = 0u64;
        let mut diffs = Vec::new();
        let mut rows = Vec::new();
        for (index, &tokens) in chunks.iter().enumerate() {
            if reset_state && index > 0 {
                cache = self.new_cache(&format!("{cache_name}-{index}"));
            }
            let end = start + tokens;
            let chunk_ids = &ids[start as usize..end as usize];
            let (logits, pending) = match split.filter(|_| index > 0) {
                None => {
                    let graph = self.history_graph(tokens, start, None);
                    let bindings = self.bindings(chunk_ids);
                    self.execute(&cache, &graph, tokens, bindings, history.as_ref(), start)
                }
                Some(boundary) => {
                    let first = self.history_graph(tokens, start, Some((0, boundary)));
                    let bindings = self.bindings(chunk_ids);
                    let (hidden, mut pending) =
                        self.execute(&cache, &first, tokens, bindings, history.as_ref(), start);
                    assert_eq!(
                        hidden.shape,
                        [tokens, self.config.hidden_size],
                        "chunk {index}: the first segment's output is not hidden states"
                    );
                    let second = self.history_graph(tokens, start, Some((boundary, layers)));
                    let mut bindings = self.weight_bindings.clone();
                    bindings.insert(TensorEdgeId::new("input.hidden_states_in"), hidden);
                    let (logits, later) =
                        self.execute(&cache, &second, tokens, bindings, history.as_ref(), start);
                    pending.extend(later);
                    (logits, pending)
                }
            };
            assert_eq!(
                logits.data.len(),
                tokens as usize * width,
                "chunk {index} shape"
            );
            let expected = &whole.data[start as usize * width..end as usize * width];
            diffs.push(
                logits
                    .data
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs() / (1e-4 + b.abs()))
                    .fold(0.0f32, f32::max),
            );
            rows.extend_from_slice(&logits.data);
            history = Some(pending);
            start = end;
        }
        ChunkedRun {
            diffs,
            logits: rows,
        }
    }
}

/// The same comparison on a tiny Qwen3.5-style hybrid
/// (a gated-delta layer and a full-attention layer with an output gate),
/// whose linear layer keeps a convolution and a delta-rule state between
/// chunks instead of KV rows. The weights are deterministic and synthetic.
/// Enforced in CI like the dense probe above: it does not skip, and
/// `MAGNETAR_QWEN_120_COMPONENT` only swaps in another build.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn probe_qwen_1_20_hybrid_history_prefill_matches_the_whole_prompt() {
    let (digest, _turn) = register_qwen_1_20_component();

    // Two layers: gated delta, then gated full attention.
    let mut model_config = crate::FirstNativeModelConfig::new(
        crate::first_native_architecture_metadata(16, 2, 2, 1, 8, 24, 32, 64),
        crate::FirstNativeRopeConfig::standard(8),
    );
    model_config.linear_attention = Some(crate::LinearAttentionConfig {
        layers: vec![true, false],
        key_heads: 1,
        value_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        conv_kernel: 3,
    });
    model_config.attention_output_gate = true;
    model_config.norm_weight_offset = Some(1.0);
    let mut config = architecture_config_from_first_native_model_config(&model_config);
    config.hidden_activation = Some("silu".into());
    let weights = weight_shapes_for_architecture_config(&config);
    for (name, shape) in &weights {
        eprintln!("PROBE hybrid weight {name} {shape:?}");
    }

    let synthetic = |name: &str, shape: &[u64]| -> HostTensor {
        // FNV-1a of the name seeds a small xorshift generator.
        let mut state = name.bytes().fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        }) | 1;
        let count: u64 = shape.iter().product();
        let norm_like = name.contains("norm");
        let data: Vec<f32> = (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                if norm_like {
                    1.0 + 0.1 * unit
                } else {
                    0.7 * unit
                }
            })
            .collect();
        HostTensor::new(shape.to_vec(), data).unwrap()
    };
    let mut rig = HistoryRig::new(&digest, model_config.clone(), config.clone(), |weights| {
        weights
            .iter()
            .map(|(name, shape)| (name.clone(), synthetic(name, shape)))
            .collect()
    });
    let vocab = config.vocab_size as u32;
    let ids: Vec<u32> = (0..6u32).map(|index| (index * 7 + 1) % vocab).collect();

    // The whole prompt in one prefill.
    let (whole, graph) = rig.whole_prompt("probe-hybrid-whole", &ids);
    assert!(
        graph
            .nodes
            .values()
            .any(|node| node.operator.name() == "gated-delta-mixer"),
        "the hybrid prefill graph has no gated-delta node: the comparison would be vacuous"
    );
    let spread = whole.data.iter().cloned().fold(f32::MIN, f32::max)
        - whole.data.iter().cloned().fold(f32::MAX, f32::min);
    eprintln!(
        "PROBE hybrid whole prompt logits shape {:?} spread {spread}",
        whole.shape
    );
    assert!(spread > 1e-3, "the whole prompt's logits are degenerate");

    let chunks = [2u64, 1, 3];
    let same = rig
        .run_chunks("probe-hybrid-chunks", &ids, &chunks, false, None, &whole)
        .diffs;
    eprintln!("PROBE hybrid chunks of the same prompt, worst relative differences: {same:?}");
    assert!(
        same.iter().all(|diff| *diff < 1e-3),
        "chunked hybrid prefill diverges from the whole prompt"
    );
    let reset = rig
        .run_chunks("probe-hybrid-reset", &ids, &chunks, true, None, &whole)
        .diffs;
    eprintln!("PROBE hybrid control with the recurrent state reset per chunk: {reset:?}");
    assert!(
        reset[1] > 1e-3 || reset[2] > 1e-3,
        "resetting the recurrent state changed nothing: the comparison is vacuous"
    );
    let mut changed = ids.clone();
    changed[0] = (changed[0] + 3) % vocab;
    let control = rig
        .run_chunks(
            "probe-hybrid-control",
            &changed,
            &chunks,
            false,
            None,
            &whole,
        )
        .diffs;
    eprintln!("PROBE hybrid control with the first token changed: {control:?}");
    assert!(
        control[1] > 1e-3 && control[2] > 1e-3,
        "changing the first token did not reach the later chunks"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn component_decode_graph_can_be_built_at_a_later_history_position() {
    let bytes = include_bytes!("../../../fixtures/components/kv-history-probe.component.wasm");
    let digest = ComponentDigest::sha256(bytes);
    let manifest =
        include_str!("../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml")
            .replace(
                "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
                &digest.value,
            )
            .replace("magnetar.qwen.real", "magnetar.history.probe")
            .replace("1.14.0", "1.16.0");
    register_inference_component_artifact(
        bytes.to_vec(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();
    let fixture = e2e_fixture().unwrap();
    let config = architecture_config_from_first_native_model_config(&fixture.config);
    let build = |cached| {
        build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
            &digest,
            &config,
            &fixture.manifest.tensors,
            &fixture.identity,
            4,
            cached,
        )
    };
    let (first, _, _) = build(4).unwrap();
    let (later, _, _) = build(6).unwrap();
    let (empty, _, _) = build(0).unwrap();
    assert!(empty.decode.id.as_str().ends_with("-0"));
    assert_eq!(
        semantic_graph_fingerprint(&first.prefill),
        semantic_graph_fingerprint(&later.prefill)
    );
    assert_ne!(
        semantic_graph_fingerprint(&first.decode),
        semantic_graph_fingerprint(&later.decode)
    );
    for (graph, expected) in [(&first.decode, 4), (&later.decode, 6)] {
        let histories = graph.kv_history_bindings().unwrap();
        assert_eq!(histories.len(), 2);
        for history in histories {
            assert_eq!(
                graph.edges[&history.input_edge].descriptor.shape.dimensions,
                [expected, 2]
            );
        }
    }
    assert!(build(u64::MAX).is_err());

    // A differently sized graph must not execute through the old plan.
    let mut runtime = build_runtime_trusting_fixture(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let revision = require_ready_first_native_instance(&runtime, &instance)
        .unwrap()
        .status()
        .mutation_version;
    let mut old_plan = prepare_first_native_plan_for_graph(
        &runtime,
        &first.decode,
        &instance,
        revision,
        1,
        PreparedExecutionPlanGeneration::new(1),
        &ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    assert!(matches!(
        PreparedExecutionPlanExecutor::new().prepare_node_execution(
            &later.decode,
            &mut old_plan,
            runtime.kernel_registry(),
            &first_native_plan_context(PreparedExecutionPhase::Decode, 1),
            later.decode.nodes.keys().next().unwrap(),
        ),
        Err(PreparedExecutionPlanError::PlanValidationFailed)
    ));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_generation_replans_component_owned_copy_histories() {
    exercise_component_owned_copy_histories(false);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_generation_replans_windowed_component_owned_histories() {
    exercise_component_owned_copy_histories(true);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn exercise_component_owned_copy_histories(windowed: bool) {
    let (mut model, embedding, head) = copy_history_probe_model(windowed);
    let mut logits = Vec::new();
    let result = model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(vec![1, 2, 3]),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions {
                    eos: EosPolicy {
                        mode: EosMode::Ignore,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                max_new_tokens: Some(4),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |step| logits.push(step.to_vec()),
        )
        .unwrap();
    assert_eq!(logits.len(), 4);
    assert_eq!(result.result.output.generated_token_ids.len(), 4);
    let simple_projection: Vec<f32> = (0..258)
        .map(|column| {
            (0..4)
                .map(|row| embedding[3 * 4 + row] * head[row * 258 + column])
                .sum()
        })
        .collect();
    assert!(
        logits[0]
            .iter()
            .zip(simple_projection)
            .any(|(a, b)| (a - b).abs() > 1e-7)
    );
    for (step, actual) in logits.iter().enumerate() {
        let mut prefix = vec![1, 2, 3];
        prefix.extend_from_slice(&result.result.output.generated_token_ids[..step]);
        let mut full_prefill = Vec::new();
        model
            .generate_streaming_with_logits(
                ProductionGenerationRequest {
                    prompt: PromptInput::TokenIds(prefix),
                    parameters: GenerationParameters::greedy(),
                    stop_conditions: StopConditions {
                        eos: EosPolicy {
                            mode: EosMode::Ignore,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    max_new_tokens: Some(1),
                    max_generation_millis: None,
                },
                None,
                &mut |_| std::ops::ControlFlow::Continue(()),
                &mut |row| full_prefill.push(row.to_vec()),
            )
            .unwrap();
        assert_eq!(full_prefill.len(), 1);
        for (cached, reference) in actual.iter().zip(&full_prefill[0]) {
            assert!((cached - reference).abs() <= 4e-6 + reference.abs() * 1e-6);
        }
    }
    let generations: Vec<_> = result
        .observer
        .observations()
        .iter()
        .filter(|event| {
            event.kind == InferenceApiObservationKind::PlanSelected
                && event.message.contains("phase=decode")
        })
        .filter_map(|event| {
            event
                .message
                .split_whitespace()
                .find_map(|part| part.strip_prefix("plan_generation="))
        })
        .collect();
    assert_eq!(generations, ["1", "1", "2", "3"]);

    // A new session resets both fixed recurrent slots and copy-based history.
    // Chunking or right padding cannot be used for this copy-based graph.
    model.set_prefill_buckets(vec![4]);
    model.set_prefill_chunk(2);
    let mut repeated_logits = Vec::new();
    let repeated = model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(vec![1, 2, 3]),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions {
                    eos: EosPolicy {
                        mode: EosMode::Ignore,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                max_new_tokens: Some(4),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |step| repeated_logits.push(step.to_vec()),
        )
        .unwrap();
    assert_eq!(
        repeated.result.output.generated_token_ids,
        result.result.output.generated_token_ids
    );
    assert_eq!(repeated_logits, logits);
    assert_eq!(model.prefill_chunk(), 0);

    // A stale token list, foreign session or invalidated plan must not
    // advance the plan. An uncommitted step can then be retried safely.
    let mut prepared = model
        .prepare_generation(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(vec![1, 2, 3]),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(4),
                max_generation_millis: None,
            },
            None,
        )
        .unwrap();
    let engine = model.runtime.model_execution_engine().cloned().unwrap();
    let request = &prepared.generation_request;
    let prefill = engine
        .execute_generation_step(
            &mut model.runtime,
            request,
            &[],
            Some(&mut prepared.prepared_plans.prefill),
        )
        .unwrap();
    let cache = match &prefill.kv_commit {
        Some(RuntimeKvCacheCommit::PrefillCompleted { cache, .. }) => cache.clone(),
        _ => panic!("prefill must stage a KV cache"),
    };
    engine
        .commit_generation_step(&mut model.runtime, request, &[], 7, &prefill)
        .unwrap();
    engine
        .prepare_decode_step(
            &mut model.runtime,
            request,
            &[7],
            &mut prepared.prepared_plans.decode,
        )
        .unwrap();
    let first_decode = engine
        .execute_generation_step(
            &mut model.runtime,
            request,
            &[7],
            Some(&mut prepared.prepared_plans.decode),
        )
        .unwrap();
    engine
        .commit_generation_step(&mut model.runtime, request, &[7], 8, &first_decode)
        .unwrap();
    let layers = model
        .runtime
        .kv_cache(&cache)
        .unwrap()
        .layer_resources
        .clone();
    let recurrent = model
        .runtime
        .kv_cache(&cache)
        .unwrap()
        .recurrent_resources
        .clone();
    let before = prepared.prepared_plans.decode.clone();
    let mut foreign = request.clone();
    foreign.session = Some(InferenceSessionId::new("foreign-history-session").unwrap());
    assert!(
        engine
            .prepare_decode_step(
                &mut model.runtime,
                &foreign,
                &[7, 8],
                &mut prepared.prepared_plans.decode,
            )
            .is_err()
    );
    assert!(
        engine
            .prepare_decode_step(
                &mut model.runtime,
                request,
                &[7, 9],
                &mut prepared.prepared_plans.decode,
            )
            .is_err()
    );
    assert_eq!(prepared.prepared_plans.decode, before);
    model
        .runtime
        .kv_caches_mut()
        .cache_mut(&cache)
        .unwrap()
        .layout
        .current_token_length += 1;
    assert!(
        engine
            .prepare_decode_step(
                &mut model.runtime,
                request,
                &[7, 8],
                &mut prepared.prepared_plans.decode,
            )
            .is_err()
    );
    assert_eq!(prepared.prepared_plans.decode, before);
    model
        .runtime
        .kv_caches_mut()
        .cache_mut(&cache)
        .unwrap()
        .layout
        .current_token_length -= 1;
    let mut invalidated = before.clone();
    invalidated
        .transition_to(crate::kernel_execution_plan::PreparedExecutionPlanState::Invalidated)
        .unwrap();
    assert!(
        engine
            .prepare_decode_step(&mut model.runtime, request, &[7, 8], &mut invalidated,)
            .is_err()
    );
    engine
        .prepare_decode_step(
            &mut model.runtime,
            request,
            &[7, 8],
            &mut prepared.prepared_plans.decode,
        )
        .unwrap();
    assert_eq!(prepared.prepared_plans.decode.generation.value(), 2);
    let attempt = engine
        .execute_generation_step(
            &mut model.runtime,
            request,
            &[7, 8],
            Some(&mut prepared.prepared_plans.decode),
        )
        .unwrap();
    assert_eq!(
        model.runtime.kv_cache(&cache).unwrap().layer_resources,
        layers
    );
    assert_eq!(
        model.runtime.kv_cache(&cache).unwrap().recurrent_resources,
        recurrent
    );
    engine
        .prepare_decode_step(
            &mut model.runtime,
            request,
            &[7, 8],
            &mut prepared.prepared_plans.decode,
        )
        .unwrap();
    let retry = engine
        .execute_generation_step(
            &mut model.runtime,
            request,
            &[7, 8],
            Some(&mut prepared.prepared_plans.decode),
        )
        .unwrap();
    assert_eq!(retry.logits, attempt.logits);
    assert_eq!(
        model.runtime.kv_cache(&cache).unwrap().layer_resources,
        layers
    );
    assert_eq!(
        model.runtime.kv_cache(&cache).unwrap().recurrent_resources,
        recurrent
    );
    engine
        .commit_generation_step(&mut model.runtime, request, &[7, 8], 9, &retry)
        .unwrap();
    engine
        .release_request_state(&mut model.runtime, request)
        .unwrap();
    close_inference_session(&mut model.runtime, &prepared.session).unwrap();
    model
        .runtime
        .forget_closed_inference_session(&prepared.session)
        .unwrap();
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn e2e_qwen_component_wasm_reported_wrong_operator_hash_fails_before_planning() {
    let wat = qwen_component_fixture_wat(
        r#"(func (export "prefill-node-count") (result i32) i32.const 19)"#,
        r#"(func (export "decode-node-count") (result i32) i32.const 19)"#,
        r#"(func (export "provider-authority-count") (result i32) i32.const 0)"#,
        r#"(func (export "prefill-operator-hash") (result i32) i32.const -559038737)"#,
        &format!(
            r#"(func (export "decode-operator-hash") (result i32) i32.const {})"#,
            QWEN_COMPONENT_FIXTURE_OPERATOR_HASH as i32
        ),
    );
    let (component_package, digest) = qwen_component_preflight_package(&wat, None);
    let request = trusted_preflight_request_for_temp_component(component_package, &digest);

    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) =
        load_fixture_instance(&fixture, &mut runtime).expect("fixture instance loads");

    let preflight = validate_and_instantiate_qwen_component_before_first_native_planning(request)
        .expect("component with valid counts and one wrong hash still instantiates");
    let result =
        build_first_native_graphs_from_component_output(&fixture, 2, preflight.graph_semantics)
            .and_then(|graphs| {
                prepare_first_native_execution_plans(&runtime, &instance, graphs, 2)
            });

    assert!(
        matches!(
            result,
            Err(E2eConformanceError::GraphValidationFailed { .. })
        ),
        "Qwen Component's own wrong operator-hash export was not rejected"
    );
}

/// `model-config` 1.4.0's `rope-scaling`: the real Llama Component reads a
/// checkpoint's Llama 3 frequency scaling and declares it on every `rope`
/// node itself (the Runtime only forwards node attributes), while a
/// Component that does not apply it (the real Qwen Component) refuses to
/// build a graph for a scaled checkpoint -- it traps on a declared
/// `rope-scaling` (1.5.0), and a Component predating 1.4.0 would be
/// refused by the Runtime's own check -- instead of silently building an
/// unscaled graph.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn llama3_rope_scaling_is_declared_by_the_component_and_required_of_it() {
    let llama_digest = ComponentDigest::sha256(LLAMA_REAL_COMPONENT_BYTES);
    let trust = ComponentTrustStore::default().trust_digest(&llama_digest.value);
    register_inference_component_artifact(
        LLAMA_REAL_COMPONENT_BYTES.to_vec(),
        LLAMA_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("the real Llama Component must register");
    let scaling = crate::operator::RopeBandedFrequencyScaling {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context_length: 8192,
    };
    let mut fixture = e2e_fixture().expect("fixture builds");
    fixture.config.rope.frequency_scaling = Some(crate::RopeFrequencyScaling::Banded(scaling));
    let architecture = architecture_config_from_first_native_model_config(&fixture.config);
    assert_eq!(
        architecture.rope_frequency_scaling, fixture.config.rope.frequency_scaling,
        "the configuration conversion keeps the scaling"
    );

    let (graphs, _definition, _instance) = build_first_native_graphs_from_named_component(
        &llama_digest,
        &architecture,
        &fixture.identity,
        2,
    )
    .expect("the Llama Component builds graphs for a Llama 3 scaled checkpoint");
    let mut rope_nodes = 0;
    for graph in [&graphs.prefill, &graphs.decode] {
        for node in graph.nodes.values() {
            if node.operator.name() == "rope" {
                rope_nodes += 1;
                assert_eq!(
                    crate::operator::RopeBandedFrequencyScaling::from_attributes(&node.attributes),
                    Ok(Some(scaling))
                );
            }
        }
    }
    assert!(rope_nodes > 0);

    let Err(error) = build_first_native_graphs_from_real_qwen_component(&fixture, 2) else {
        panic!("a Component that does not declare the scaling must be refused");
    };
    assert!(
        error.to_string().contains("frequency scaling")
            || error.to_string().starts_with("e2e-model-component-failed"),
        "unexpected error: {error}"
    );
}

/// `model-config` 1.5.0's `mixture-of-experts` (`execute-and-cache-moe-
/// experts` F02): for a checkpoint that declares one, the real Qwen
/// Component replaces every layer's dense MLP with `moe-experts` over the
/// router logits and stacked expert weights, plus the shared expert scaled
/// by `sigmoid` through `row-scale`; a dense checkpoint keeps its dense
/// MLP and no MoE node.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn the_qwen_component_builds_a_mixture_of_experts_graph_when_the_config_declares_one() {
    let digest = ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES);
    let trust = ComponentTrustStore::default().trust_digest(&digest.value);
    register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("the real Qwen Component must register");
    let fixture = e2e_fixture().expect("fixture builds");
    let dense = architecture_config_from_first_native_model_config(&fixture.config);
    let moe = crate::MixtureOfExpertsConfig {
        experts: 6,
        experts_per_token: 2,
        expert_intermediate_size: 4,
        shared_expert_intermediate_size: Some(8),
        normalize_top_k: false,
    };
    let routed = ModelArchitectureConfig {
        mixture_of_experts: Some(moe),
        ..dense.clone()
    };
    let operators = |config: &ModelArchitectureConfig| {
        let (graphs, _definition, _instance) =
            build_first_native_graphs_from_named_component(&digest, config, &fixture.identity, 2)
                .expect("the Qwen Component builds graphs");
        let mut nodes = Vec::new();
        for graph in [&graphs.prefill, &graphs.decode] {
            nodes.extend(graph.nodes.values().cloned());
        }
        nodes
    };

    let dense_nodes = operators(&dense);
    assert!(
        dense_nodes
            .iter()
            .all(|node| node.operator.name() != "moe-experts")
    );

    let nodes = operators(&routed);
    let layers = u64::from(dense.num_hidden_layers);
    let moe_nodes: Vec<_> = nodes
        .iter()
        .filter(|node| node.operator.name() == "moe-experts")
        .collect();
    assert_eq!(
        moe_nodes.len() as u64,
        2 * layers,
        "one per layer and phase"
    );
    for node in &moe_nodes {
        assert_eq!(node.inputs.len(), 5);
        assert_eq!(
            node.attributes.get("experts"),
            Some(&OperatorAttributeValue::Integer(6))
        );
        assert_eq!(
            node.attributes.get("top_k"),
            Some(&OperatorAttributeValue::Integer(2))
        );
        assert_eq!(
            node.attributes.get("normalize_top_k"),
            Some(&OperatorAttributeValue::Boolean(false))
        );
        assert!(node.inputs[2].as_str().ends_with("moe.experts_gate_proj"));
        assert!(node.inputs[4].as_str().ends_with("moe.experts_down_proj"));
    }
    let count = |operator: &str| {
        nodes
            .iter()
            .filter(|node| node.operator.name() == operator)
            .count() as u64
    };
    assert_eq!(count("row-scale"), 2 * layers);
    assert!(nodes.iter().any(|node| {
        node.operator.name() == "activation"
            && node.attributes.get("kind")
                == Some(&OperatorAttributeValue::String("sigmoid".into()))
    }));

    // Tensor parallelism: whole experts split, the shared expert split like
    // a dense MLP, the router and the shared expert's gate replicated.
    let (graphs, _definition, _instance) =
        build_first_native_graphs_from_named_component(&digest, &routed, &fixture.identity, 2)
            .expect("the Qwen Component builds graphs");
    let plan = crate::tensor_parallel::TensorParallelPlan::from_graphs(
        [&graphs.prefill, &graphs.decode],
        vec![DeviceId::new("a"), DeviceId::new("b")],
    )
    .expect("the plan is consistent");
    use crate::tensor_parallel::WeightShard;
    let shard = |suffix: &str| plan.shard_for_weight(&format!("layers.0.{suffix}"));
    let experts = Some(WeightShard::Experts { experts: 6 });
    let named = |suffix: &str| {
        moe_nodes[0]
            .inputs
            .iter()
            .chain(nodes.iter().flat_map(|node| &node.inputs))
            .filter_map(|edge| edge.as_str().strip_prefix("weight."))
            .find(|name| name.starts_with("layers.0.") && name.ends_with(suffix))
            .map(str::to_string)
            .unwrap_or_else(|| panic!("no layer 0 weight ending in {suffix}"))
    };
    for (suffix, expected) in [
        ("experts_gate_proj", experts),
        ("experts_up_proj", experts),
        ("experts_down_proj", experts),
        ("shared_gate_proj", Some(WeightShard::Columns)),
        ("shared_up_proj", Some(WeightShard::Columns)),
        ("shared_down_proj", Some(WeightShard::Rows)),
        ("router_proj", None),
        ("shared_expert_gate", None),
    ] {
        let name = named(suffix);
        let canonical = name.strip_prefix("layers.0.").unwrap();
        assert_eq!(shard(canonical), expected, "{name}");
    }
}

/// `express-latent-attention-forms`: the real Qwen Component predates
/// `model-config` 1.7.0, so it never reads mixed expert layers or expert
/// routing. A checkpoint declaring either is refused instead of being built
/// as if every layer were routed the `1.5.0` way.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_component_that_never_reads_a_declared_1_7_0_feature_is_refused() {
    let digest = ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES);
    let trust = ComponentTrustStore::default().trust_digest(&digest.value);
    register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &trust,
    )
    .expect("the real Qwen Component must register");
    let fixture = e2e_fixture().expect("fixture builds");
    let dense = architecture_config_from_first_native_model_config(&fixture.config);
    let routed = ModelArchitectureConfig {
        mixture_of_experts: Some(crate::MixtureOfExpertsConfig {
            experts: 6,
            experts_per_token: 2,
            expert_intermediate_size: 4,
            shared_expert_intermediate_size: Some(8),
            normalize_top_k: false,
        }),
        ..dense.clone()
    };
    let build = |config: &ModelArchitectureConfig| {
        build_first_native_graphs_from_named_component(&digest, config, &fixture.identity, 2)
            .map(|_| ())
            .map_err(|error| error.to_string())
    };
    build(&routed).expect("an all-MoE checkpoint still builds");

    let layers = dense.num_hidden_layers as usize;
    let mixed = ModelArchitectureConfig {
        moe_layers: Some((0..layers).map(|layer| layer > 0).collect()),
        ..routed.clone()
    };
    // Its dense first layer has no expert weights, so the Component, which
    // routes every layer, fails as soon as it asks for them.
    build(&mixed).expect_err("unread mixed expert layers are refused");

    // Routing that keeps every weight the Component asks for (a gated
    // shared expert, no selection bias): the graph builds, and is refused
    // for the unread function.
    let custom_routing = ModelArchitectureConfig {
        expert_routing: Some(crate::ExpertRoutingConfig {
            scoring: crate::ExpertScoring::Softmax,
            groups: None,
            routed_scaling_factor: 2.0,
            selection_bias: false,
            normalization: None,
            shared_expert_gated: true,
        }),
        ..routed
    };
    let error = build(&custom_routing).expect_err("unread expert routing is refused");
    assert!(error.contains("expert-routing"), "{error}");

    // An old component can otherwise construct a full-attention graph with
    // exactly the same weights as a checkpoint requiring a sliding window.
    let windowed = ModelArchitectureConfig {
        layer_layout: Some(vec![
            crate::LayerSpec {
                sliding_window: Some(2),
                head_dim: dense.head_dim,
                num_key_value_heads: dense.num_key_value_heads,
                rope_theta: dense.rope_theta,
                partial_rotary_factor: None,
                value_from_key: false,
                kv_source_layer: None,
                intermediate_size: dense.intermediate_size,
            };
            dense.num_hidden_layers as usize
        ]),
        ..dense.clone()
    };
    let error = build(&windowed).expect_err("unread sliding window is refused");
    assert!(error.contains("layer-layout"), "{error}");

    // A YaRN checkpoint: the Component's `1.5.0` view of `rope-scaling` has no
    // `yarn` case, so it cannot build an unscaled graph for it.
    let yarn = ModelArchitectureConfig {
        rope_frequency_scaling: Some(crate::RopeFrequencyScaling::Yarn {
            scaling: crate::operator::RopeYarnFrequencyScaling {
                factor: 40.0,
                original_context_length: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: 1.0,
                truncate: true,
            },
            mscale_all_dim: Some(0.707),
        }),
        ..dense
    };
    build(&yarn).expect_err("a YaRN checkpoint is refused to a Component predating it");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn generic_decoder_namespace_and_compatibility_key_follow_component_identity() {
    let version = ModelComponentVersion::new(2, 1, 0);
    let kind = ModelComponentImplementationKind::WebAssemblyComponent;

    // Legacy single-family Qwen fixture keeps "qwen" unchanged.
    let qwen_identity = e2e_fixture_identity();
    let qwen_ns = first_native_component_kv_namespace(&qwen_identity);
    assert_eq!(qwen_ns, "qwen");
    assert_eq!(
        first_native_component_compatibility_key(&qwen_identity, &qwen_ns),
        qwen_component_compatibility_key(&qwen_identity)
    );

    // Single non-Qwen family uses its own normalized family name.
    let llama_identity = ModelComponentIdentity::new(
        ModelComponentId::new("llama-component").unwrap(),
        version,
        kind,
    )
    .with_architecture_family("Llama_3");
    let llama_ns = first_native_component_kv_namespace(&llama_identity);
    assert_eq!(llama_ns, "llama_3");
    assert_eq!(
        first_native_component_compatibility_key(&llama_identity, &llama_ns),
        "llama_3.llama-component.2.1.0"
    );

    // Empty or multi-family identity falls back to "decoder" (matching "encoder").
    let unspecified = ModelComponentIdentity::new(
        ModelComponentId::new("generic-decoder").unwrap(),
        version,
        kind,
    );
    let unspecified_ns = first_native_component_kv_namespace(&unspecified);
    assert_eq!(unspecified_ns, "decoder");
    assert_eq!(
        first_native_component_compatibility_key(&unspecified, &unspecified_ns),
        "decoder.generic-decoder.2.1.0"
    );

    let multi = unspecified
        .with_architecture_family("llama")
        .with_architecture_family("mistral");
    assert_eq!(first_native_component_kv_namespace(&multi), "decoder");

    // Dotted family names are sanitized so they cannot confuse ".layer" parsing.
    let dotted = ModelComponentIdentity::new(
        ModelComponentId::new("deepseek-component").unwrap(),
        version,
        kind,
    )
    .with_architecture_family("deepseek.v3");
    assert_eq!(first_native_component_kv_namespace(&dotted), "deepseek-v3");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn non_qwen_named_component_does_not_receive_qwen_kv_namespace_or_compatibility_key() {
    let bytes = include_bytes!("../../../fixtures/components/kv-history-probe.component.wasm");
    let digest = ComponentDigest::sha256(bytes);
    let manifest =
        include_str!("../../../fixtures/components/qwen-1.14.0-template.magnetar-component.yaml")
            .replace(
                "sha256:321b42b83773544e1ba553cc7196d3d742cd9ef1e2af3f04da72b66e402a730f",
                &digest.value,
            )
            .replace("magnetar.qwen.real", "magnetar.llama.namespace-probe")
            .replace("1.14.0", "1.16.0");
    register_inference_component_artifact(
        bytes.to_vec(),
        manifest.into_bytes(),
        &ComponentTrustStore::default().trust_digest(&digest.value),
    )
    .unwrap();

    let fixture = e2e_fixture().unwrap();
    let config = architecture_config_from_first_native_model_config(&fixture.config);
    let llama_identity = ModelComponentIdentity::new(
        ModelComponentId::new("llama-namespace-probe").unwrap(),
        ModelComponentVersion::new(1, 0, 0),
        ModelComponentImplementationKind::WebAssemblyComponent,
    )
    .trusted()
    .with_architecture_family("llama");

    let (graphs, _, _) =
        build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
            &digest,
            &config,
            &fixture.manifest.tensors,
            &llama_identity,
            4,
            4,
        )
        .unwrap();

    let histories = graphs.decode.kv_history_bindings().unwrap();
    assert!(!histories.is_empty());
    for history in histories {
        assert!(
            history.cache_id.starts_with("llama.layer"),
            "unexpected cache_id: {}",
            history.cache_id
        );
        assert!(
            !history.cache_id.contains("qwen"),
            "cache_id leaked qwen namespace: {}",
            history.cache_id
        );
        assert_eq!(
            history.compatibility_key,
            "llama.llama-namespace-probe.1.0.0"
        );
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn weight_name_in_layer_range_retains_unknown_top_level_weights() {
    assert!(first_native_weight_name_in_layer_range(
        "layers.0.attn.q",
        0,
        1,
        2
    ));
    assert!(!first_native_weight_name_in_layer_range(
        "layers.1.attn.q",
        0,
        1,
        2
    ));
    assert!(!first_native_weight_name_in_layer_range(
        "layers.invalid.attn.q",
        0,
        2,
        2
    ));
    assert!(first_native_weight_name_in_layer_range(
        "token_embedding",
        0,
        1,
        2
    ));
    assert!(!first_native_weight_name_in_layer_range(
        "token_embedding",
        1,
        2,
        2
    ));
    assert!(first_native_weight_name_in_layer_range(
        "final_norm",
        1,
        2,
        2
    ));
    assert!(!first_native_weight_name_in_layer_range(
        "final_norm",
        0,
        1,
        2
    ));
    assert!(first_native_weight_name_in_layer_range("lm_head", 1, 2, 2));
    assert!(first_native_weight_name_in_layer_range(
        "final_hyper.norm",
        1,
        2,
        2
    ));
    // Non-layer top-level weights from other architectures are kept rather than
    // silently dropped from every segment.
    for top_level in [
        "rotary_emb.inv_freq",
        "global_output_scale",
        "embedding_norm",
    ] {
        assert!(
            first_native_weight_name_in_layer_range(top_level, 0, 1, 2),
            "top-level weight {top_level} should be retained"
        );
        assert!(
            first_native_weight_name_in_layer_range(top_level, 1, 2, 2),
            "top-level weight {top_level} should be retained"
        );
    }
}
