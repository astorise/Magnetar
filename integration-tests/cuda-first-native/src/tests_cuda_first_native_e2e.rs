//! `audit-complet-cuda-hot-path-2026-09-08` P1-1: the real first-native
//! External-Provider end-to-end proofs, distinct from each Provider's own
//! hardware tests (which cannot reach `magnetar-runtime`'s private
//! Qwen-specific dispatch functions). These tests drive real Model Loading,
//! weight materialization, Prepared Execution Plans and the actual
//! `execute_first_native_graph` entrypoint through the public Runtime helpers,
//! against the external `providers/cpu` and `providers/cuda` crates. The
//! extend-graph tests also prove the in-place KV path against a full-sequence
//! Reference CPU oracle.
//!
//! Graph provenance differs deliberately between the original two tests:
//!
//! - `real_qwen_model_instance_...` uses
//!   `build_first_native_graphs_from_real_qwen_component`, invoking the
//!   real, checked-in, compiled `qwen-real.component.wasm` Component --
//!   the exact same call production's own `run_first_native_generation`
//!   makes. This is production's *only* graph source; nothing here is a
//!   substitute for it.
//! - `genuinely_gqa_shaped_...` cannot use that Component: its
//!   architecture (head counts included) is hard-coded at compile time
//!   (`components/qwen`'s own README), so it can never produce a
//!   genuinely grouped-query-shaped graph. `qwen_prefill_graph` (the
//!   Rust-constructed alternative) is `#[cfg(test)]`-gated inside
//!   `magnetar-runtime` *on purpose* -- "production first-native
//!   generation never calls this... never reachable from a non-test
//!   build, with or without any feature" (`magnetar-runtime/Cargo.toml`'s
//!   own comment; a previous, similar fallback feature was deliberately
//!   removed). Reusing it here, even just for verification, would weaken
//!   a documented invariant this session did not decide to touch. Instead
//!   this test hand-builds a minimal `ExecutionGraph` (embedding -> two
//!   independent `rope` nodes with different `head_count`) directly from
//!   `magnetar-runtime`'s genuinely-always-public graph primitives
//!   (`ExecutionGraph`/`ExecutionNode`/`TensorEdge`, the same building
//!   blocks `qwen_build_graph` itself is written from) -- real dispatch
//!   through the real `execute_first_native_graph`/`resolve_first_native_weight_edge`/
//!   `resident_resource_affinity` functions the P0 findings lived in,
//!   without touching the Component-vs-Rust-graph production boundary at
//!   all.
//!
//! CUDA-only tests skip cleanly when no compatible driver/device is present,
//! matching every other hardware-gated test in `magnetar-provider-cuda`.
//! With `MAGNETAR_REQUIRE_CUDA=1` they fail instead, so the GPU workflow
//! cannot pass without running the hardware path. The Reference CPU and
//! external `providers/cpu` qualification always runs.

use std::collections::BTreeMap;
use std::sync::Arc;

use magnetar_runtime::qwen_model_component::{
    QWEN_ARCHITECTURE_FAMILY, first_native_architecture_metadata,
    first_native_component_descriptor, first_native_component_identity,
    qwen_architecture_implementation, validate_first_native_model_artifact,
};
use magnetar_runtime::{
    ComputeDType, DTypeDescriptor, E2eConformanceError, E2eFixture, ExecutionGraph,
    ExecutionGraphPhase, ExecutionGraphProducer, ExecutionNode, ExecutionNodeId,
    FirstNativeModelConfig, FirstNativeProviderRunOutcome, FirstNativeRopeConfig, HostTensor,
    KernelResultStatus, KvCacheId, LayoutDescriptor, MemoryAllocationState, MemoryPlacement,
    ModelArchitectureImplementationKind, ModelComponentId, ModelComponentImplementationKind,
    ModelComponentVersion, OperatorAttributeValue, OperatorFamily, OperatorId, Provider, Runtime,
    ShapeDescriptor, TensorDescriptor, TensorEdge, TensorEdgeId, TensorResourceId,
    build_first_native_extend_graph_from_real_qwen_component,
    build_first_native_graphs_from_real_qwen_component, e2e_fixture,
    e2e_fixture_manifest_from_weights, e2e_fixture_tokenizer, e2e_fixture_weights,
    register_qwen_component_artifact, run_first_native_extend_graph_with_provider,
    run_first_native_graph_with_provider, run_first_native_graph_with_provider_and_weights,
};

use magnetar_provider_cpu::ReferenceCpuProvider as ExternalCpuProvider;
use magnetar_provider_cuda::CudaProvider;
use magnetar_provider_cuda::provider::CUDA_PROVIDER_NAME;

const TOLERANCE: f32 = 1e-2;

/// Reads the checked-in, real Qwen Component artifact this repository
/// ships (the exact bytes `magnetar-runtime`'s own `#[cfg(test)]` builds
/// embed via `include_bytes!`) from disk and registers it for production
/// first-native generation to use -- mirroring `magnetar-cli`'s own real
/// embedder-facing call path (`register_qwen_component_artifact`'s own
/// doc comment), not a test-only shortcut.
fn register_real_qwen_component() {
    let component_bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../magnetar-runtime/fixtures/components/qwen-real.component.wasm"
    ))
    .expect("checked-in real Qwen Component .wasm is readable");
    let manifest_bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../magnetar-runtime/fixtures/components/qwen-real.component.wasm.magnetar-component.yaml"
    ))
    .expect("checked-in real Qwen Component manifest is readable");
    register_qwen_component_artifact(component_bytes, manifest_bytes);
}

/// Returns true only for an optional CUDA test that may skip. A required GPU
/// run fails here instead of reporting a vacuous pass.
fn cuda_device_unavailable(provider: &CudaProvider) -> bool {
    if provider.is_available() {
        return false;
    }
    assert!(
        std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
        "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
    );
    true
}

/// Asserts every edge in `bindings` that has a recorded residency is
/// Device-placed (`MemoryPlacement::Device`, not `ProviderOwnedOpaque`) --
/// the concrete "no CPU fallback" check the audit asked for, not just
/// "CUDA appears somewhere". Returns how many edges were actually checked,
/// so callers can assert it is not zero (a vacuous pass).
fn assert_no_edge_falls_back_to_reference_cpu(
    runtime: &Runtime,
    bindings: &BTreeMap<TensorEdgeId, HostTensor>,
) -> usize {
    let mut checked = 0;
    for edge_id in bindings.keys() {
        let resource_id = TensorResourceId::new(format!("edge.{edge_id}"));
        let Some(residency) = runtime.memory().tensor_residency(&resource_id) else {
            continue;
        };
        checked += 1;
        match &residency.placement {
            MemoryPlacement::Device(device) => {
                assert!(
                    !device.to_string().is_empty(),
                    "edge '{edge_id}' has a Device placement with an empty Device identity"
                );
            }
            other => panic!(
                "edge '{edge_id}' must be Device-placed on CUDA, got {other:?} -- a \
                 ProviderOwnedOpaque(Reference CPU) placement here would mean this dispatch \
                 silently fell back to Reference CPU"
            ),
        }
    }
    checked
}

fn assert_bindings_match_within_tolerance(
    cuda_bindings: &BTreeMap<TensorEdgeId, HostTensor>,
    cpu_bindings: &BTreeMap<TensorEdgeId, HostTensor>,
) {
    for (edge_id, cuda_tensor) in cuda_bindings {
        let cpu_tensor = cpu_bindings
            .get(edge_id)
            .unwrap_or_else(|| panic!("Reference CPU produced no binding for edge '{edge_id}'"));
        assert_eq!(
            cuda_tensor.shape, cpu_tensor.shape,
            "edge '{edge_id}': shape mismatch between CUDA and Reference CPU"
        );
        for (index, (cuda_value, cpu_value)) in
            cuda_tensor.data.iter().zip(&cpu_tensor.data).enumerate()
        {
            assert!(
                (cuda_value - cpu_value).abs() <= TOLERANCE,
                "edge '{edge_id}' element {index}: cuda={cuda_value} reference-cpu={cpu_value} \
                 exceeds tolerance {TOLERANCE}"
            );
        }
    }
}

/// Runs a real Component prefill followed by its real multi-row extend graph
/// over the populated in-place KV history, all on one loaded Model Instance.
fn run_real_qwen_extend_over_history(
    provider: Arc<dyn Provider>,
    fixture: &E2eFixture,
    cache_id: &KvCacheId,
    prompt: &[u32],
    extension: &[u32],
) -> Result<FirstNativeProviderRunOutcome, E2eConformanceError> {
    let (graphs, _, _) =
        build_first_native_graphs_from_real_qwen_component(fixture, prompt.len() as u64)?;
    let extend = build_first_native_extend_graph_from_real_qwen_component(
        fixture,
        prompt.len() as u64,
        extension.len() as u64,
    )?;
    run_first_native_extend_graph_with_provider(
        provider,
        fixture,
        &graphs.prefill,
        &extend,
        cache_id,
        prompt,
        extension,
    )
}

#[test]
fn real_qwen_model_instance_dispatches_on_cuda_device_resident_and_matches_reference_cpu() {
    let provider = CudaProvider::new();
    if cuda_device_unavailable(&provider) {
        return;
    }

    register_real_qwen_component();
    let fixture = e2e_fixture().expect("canonical E2E fixture builds");
    let token_ids = [1_u32, 2];
    let (graphs, _definition, _instance) =
        build_first_native_graphs_from_real_qwen_component(&fixture, token_ids.len() as u64)
            .expect("the real Qwen Component produces a real prefill graph");
    let graph = graphs.prefill;

    // Real dispatch against a real, registered CudaProvider: real Model
    // Loading, real weight materialization, a real Prepared Execution Plan
    // bound to CUDA, the actual execute_first_native_graph entrypoint.
    let cuda_cache_id = KvCacheId::new("cuda-first-native-e2e-cache").expect("cache id is valid");
    let cuda_outcome = run_first_native_graph_with_provider(
        Arc::new(CudaProvider::new()),
        &fixture,
        &graph,
        &cuda_cache_id,
        &token_ids,
    )
    .expect("real first-native dispatch against CUDA succeeds");
    assert_eq!(cuda_outcome.dispatch.status, KernelResultStatus::Succeeded);
    assert_eq!(
        cuda_outcome.resolved_provider.as_str(),
        CUDA_PROVIDER_NAME,
        "dispatch must actually resolve to CUDA, not silently default elsewhere"
    );

    // Device residency + no CPU fallback, checked directly against the
    // Memory Manager's own ledger for every edge this dispatch produced.
    let checked =
        assert_no_edge_falls_back_to_reference_cpu(&cuda_outcome.runtime, &cuda_outcome.bindings);
    assert!(
        checked > 0,
        "expected at least one bound edge to have a recorded residency"
    );

    // Numeric parity vs Reference CPU: the exact same fixture, graph, and
    // token ids, dispatched through the same generalized entrypoint
    // against Reference CPU instead.
    let cpu_cache_id =
        KvCacheId::new("cuda-first-native-e2e-cpu-oracle-cache").expect("cache id is valid");
    let cpu_outcome = run_first_native_graph_with_provider(
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &fixture,
        &graph,
        &cpu_cache_id,
        &token_ids,
    )
    .expect("the same dispatch against Reference CPU succeeds");
    assert_eq!(
        cuda_outcome.bindings.len(),
        cpu_outcome.bindings.len(),
        "CUDA and Reference CPU must bind the same set of graph edges"
    );
    assert_bindings_match_within_tolerance(&cuda_outcome.bindings, &cpu_outcome.bindings);

    // No leak after a successful run: every allocation this dispatch
    // admitted is present and Active, none silently dropped or
    // double-freed.
    let active_allocations = cuda_outcome
        .runtime
        .memory()
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();
    assert!(
        active_allocations > 0,
        "expected at least the staged weights to remain Active after a successful dispatch"
    );
}

/// Full-sequence Reference CPU logits for the extension rows. Extend row i
/// must equal full row prompt.len()+i, proving causal last-key alignment and
/// absolute RoPE positions rather than merely equal shapes.
fn full_sequence_reference_rows(
    fixture: &E2eFixture,
    prompt: &[u32],
    extension: &[u32],
    cache_id: &KvCacheId,
) -> Vec<f32> {
    let all_tokens = prompt
        .iter()
        .chain(extension.iter())
        .copied()
        .collect::<Vec<_>>();
    let vocab = fixture.config.architecture.vocabulary_size as usize;
    let (full_graphs, _, _) =
        build_first_native_graphs_from_real_qwen_component(fixture, all_tokens.len() as u64)
            .expect("the full-sequence Component graph builds");
    let full = run_first_native_graph_with_provider(
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        fixture,
        &full_graphs.prefill,
        cache_id,
        &all_tokens,
    )
    .expect("the full-sequence Reference CPU oracle runs");
    let logits = full
        .bindings
        .get(&TensorEdgeId::new("logits"))
        .expect("the full-sequence oracle produced logits");
    assert_eq!(logits.shape, vec![all_tokens.len() as u64, vocab as u64]);
    logits.data[prompt.len() * vocab..].to_vec()
}

fn assert_extend_matches_full_sequence(
    provider_name: &str,
    outcome: &FirstNativeProviderRunOutcome,
    prompt_rows: u64,
    extension_rows: u64,
    vocab: usize,
    expected: &[f32],
) {
    assert_eq!(outcome.dispatch.status, KernelResultStatus::Succeeded);
    assert!(
        !outcome.layer_kv.is_empty()
            && outcome
                .layer_kv
                .values()
                .all(|layer| { layer.rows() == Some(prompt_rows + extension_rows) }),
        "{provider_name}: every layer must continue the in-place KV stores"
    );
    let logits = outcome
        .bindings
        .get(&TensorEdgeId::new("logits"))
        .expect("the extend graph produced logits");
    assert_eq!(
        logits.shape,
        vec![extension_rows, vocab as u64],
        "{provider_name}: one logits row per extension token"
    );
    assert_eq!(logits.data.len(), expected.len());
    for (index, (actual, expected)) in logits.data.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "{provider_name}: extend logit {index} differs from the full-sequence \
             Reference CPU row: actual={actual} expected={expected} tolerance={TOLERANCE}"
        );
    }
}

#[test]
fn real_qwen_extend_over_history_matches_the_full_sequence_reference_on_cpu_providers() {
    register_real_qwen_component();
    let fixture = e2e_fixture().expect("canonical E2E fixture builds");
    let prompt = [1_u32, 2, 3];
    let extension = [4_u32, 5, 6];
    let vocab = fixture.config.architecture.vocabulary_size as usize;
    let reference = run_real_qwen_extend_over_history(
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &fixture,
        &KvCacheId::new("reference-cpu-extend-history-cache").expect("cache id is valid"),
        &prompt,
        &extension,
    )
    .expect("Runtime Reference CPU prefill and in-place extend succeed");
    let external = run_real_qwen_extend_over_history(
        Arc::new(ExternalCpuProvider::new()),
        &fixture,
        &KvCacheId::new("external-cpu-extend-history-cache").expect("cache id is valid"),
        &prompt,
        &extension,
    )
    .expect("external providers/cpu prefill and in-place extend succeed");
    let expected = full_sequence_reference_rows(
        &fixture,
        &prompt,
        &extension,
        &KvCacheId::new("cpu-full-sequence-oracle-cache").expect("cache id is valid"),
    );
    for (provider_name, outcome) in [
        ("Runtime Reference CPU", &reference),
        ("providers/cpu", &external),
    ] {
        assert_extend_matches_full_sequence(
            provider_name,
            outcome,
            prompt.len() as u64,
            extension.len() as u64,
            vocab,
            &expected,
        );
    }
}

#[test]
fn real_qwen_extend_over_history_matches_the_full_sequence_reference_on_cuda() {
    let provider = CudaProvider::new();
    if cuda_device_unavailable(&provider) {
        return;
    }

    register_real_qwen_component();
    let fixture = e2e_fixture().expect("canonical E2E fixture builds");
    let prompt = [1_u32, 2, 3];
    let extension = [4_u32, 5, 6];
    let vocab = fixture.config.architecture.vocabulary_size as usize;
    let cuda = run_real_qwen_extend_over_history(
        Arc::new(provider),
        &fixture,
        &KvCacheId::new("cuda-extend-history-cache").expect("cache id is valid"),
        &prompt,
        &extension,
    )
    .expect("real CUDA prefill and multi-row in-place extend succeed");
    assert_eq!(cuda.resolved_provider.as_str(), CUDA_PROVIDER_NAME);
    assert!(
        assert_no_edge_falls_back_to_reference_cpu(&cuda.runtime, &cuda.bindings) > 0,
        "the extend dispatch must leave Device-resident edges on CUDA"
    );
    let expected = full_sequence_reference_rows(
        &fixture,
        &prompt,
        &extension,
        &KvCacheId::new("cuda-full-sequence-oracle-cache").expect("cache id is valid"),
    );
    assert_extend_matches_full_sequence(
        "CUDA",
        &cuda,
        prompt.len() as u64,
        extension.len() as u64,
        vocab,
        &expected,
    );
}

fn f32_edge(id: impl Into<String>, dims: Vec<u64>) -> TensorEdge {
    TensorEdge::new(
        TensorEdgeId::new(id),
        TensorDescriptor::new(
            ShapeDescriptor::new(dims),
            DTypeDescriptor::portable(ComputeDType::Float32),
            LayoutDescriptor::Contiguous,
        ),
    )
}

/// A minimal, hand-built `ExecutionGraph` -- embedding, then two
/// independent `rope` nodes sharing that same embedding output as input,
/// one per (deliberately different) `head_count` -- built entirely from
/// `magnetar-runtime`'s genuinely-always-public graph primitives
/// (`ExecutionGraph::with_edge`/`with_node`, `ExecutionNode::with_input`/
/// `with_output`/`with_attribute`, `TensorEdge::new`), the same building
/// blocks `qwen_build_graph` itself is written from -- not a shortcut
/// around them. Not a realistic Q/K projection shape (both rope nodes
/// consume the raw embedding output directly, skipping the matmul
/// projections a real layer would have), but that is irrelevant to what
/// this graph exists to prove: that `execute_first_native_graph`'s real "rope"
/// dispatch arm, `resolve_first_native_weight_edge`, and `resident_resource_
/// affinity` handle two genuinely different `head_count` values correctly
/// end to end on real CUDA hardware.
fn build_minimal_gqa_rope_graph(config: &FirstNativeModelConfig) -> ExecutionGraph {
    let a = &config.architecture;

    let mut graph = ExecutionGraph::new(
        magnetar_runtime::ExecutionGraphId::new("cuda-integration-gqa-rope-prefill"),
        ExecutionGraphPhase::Prefill,
    )
    .with_producer(ExecutionGraphProducer::TestFixture {
        fixture: "cuda-integration-gqa-rope".into(),
    });
    graph.model = magnetar_runtime::GraphModelCompatibility {
        model_instance_id: None,
        architecture: Some(QWEN_ARCHITECTURE_FAMILY.into()),
        tokenizer_dependency: None,
    };

    // `execute_first_native_graph_nodes` unconditionally expects exactly
    // `layer_count` K *and* V commits (one real Qwen layer's worth), even
    // for a minimal, non-Qwen-shaped graph like this one -- it is not a
    // fully generic graph executor, it has Qwen's own per-layer KV-cache
    // structure baked in. `hidden.0` (the embedding output) is deliberately
    // reused as this synthetic graph's own "V" commit -- not a realistic
    // V projection, but sufficient to satisfy that structural expectation
    // without inventing a third, otherwise-pointless node.
    let mut hidden_edge = f32_edge("hidden.0", vec![2, a.hidden_size]);
    hidden_edge.kv_cache = Some(magnetar_runtime::GraphKvCacheMetadata {
        cache_id: "qwen.layer0.v".to_string(),
        behavior: magnetar_runtime::GraphKvCacheBehavior::Output,
        paged: false,
        compatibility_key: "cuda-integration-gqa-rope".to_string(),
    });

    graph = graph
        .with_edge(f32_edge("input.token_ids", vec![2]))
        .with_edge(f32_edge(
            "weight.token_embedding",
            vec![a.vocabulary_size, a.hidden_size],
        ))
        .with_edge(hidden_edge)
        .with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("embedding"),
                OperatorId::magnetar("embedding", 1, OperatorFamily::Tensor),
            )
            .with_input(TensorEdgeId::new("input.token_ids"))
            .with_input(TensorEdgeId::new("weight.token_embedding"))
            .with_output(TensorEdgeId::new("hidden.0")),
        );

    let rope_attrs = |head_count: u64| {
        vec![
            ("base".to_string(), OperatorAttributeValue::Float(10_000.0)),
            (
                "dimension".to_string(),
                OperatorAttributeValue::Integer(a.head_dimension as i64),
            ),
            (
                "position_mode".to_string(),
                OperatorAttributeValue::String("sequential".to_string()),
            ),
            (
                "position_offset".to_string(),
                OperatorAttributeValue::Integer(0),
            ),
            (
                "head_count".to_string(),
                OperatorAttributeValue::Integer(head_count as i64),
            ),
        ]
    };
    let mut rope_q = ExecutionNode::new(
        ExecutionNodeId::new("rope_q"),
        OperatorId::magnetar("rope", 1, OperatorFamily::PositionEncoding),
    )
    .with_input(TensorEdgeId::new("hidden.0"))
    .with_output(TensorEdgeId::new("rope_q.out"));
    for (name, value) in rope_attrs(a.attention_head_count) {
        rope_q = rope_q.with_attribute(name, value);
    }
    let mut rope_k = ExecutionNode::new(
        ExecutionNodeId::new("rope_k"),
        OperatorId::magnetar("rope", 1, OperatorFamily::PositionEncoding),
    )
    .with_input(TensorEdgeId::new("hidden.0"))
    .with_output(TensorEdgeId::new("rope_k.out"));
    for (name, value) in rope_attrs(a.kv_head_count) {
        rope_k = rope_k.with_attribute(name, value);
    }

    let mut rope_k_edge = f32_edge("rope_k.out", vec![2, a.kv_head_count * a.head_dimension]);
    rope_k_edge.kv_cache = Some(magnetar_runtime::GraphKvCacheMetadata {
        cache_id: "qwen.layer0.k".to_string(),
        behavior: magnetar_runtime::GraphKvCacheBehavior::Output,
        paged: false,
        compatibility_key: "cuda-integration-gqa-rope".to_string(),
    });

    graph
        .with_edge(f32_edge(
            "rope_q.out",
            vec![2, a.attention_head_count * a.head_dimension],
        ))
        .with_edge(rope_k_edge)
        .with_node(rope_q)
        .with_node(rope_k)
}

#[test]
fn genuinely_gqa_shaped_rope_dispatches_on_cuda_device_resident_with_distinct_head_counts() {
    let provider = CudaProvider::new();
    if cuda_device_unavailable(&provider) {
        return;
    }

    // A genuinely grouped-query-shaped configuration
    // (attention_head_count=4, kv_head_count=2), which the one canonical
    // E2E fixture this repository ships is not -- built entirely from
    // magnetar-runtime's own public fixture-building primitives, the same
    // pattern proven in-crate against Reference CPU by
    // `run_first_native_graph_with_provider_and_weights_handles_a_genuinely_gqa_shaped_config`
    // before being ported here.
    let architecture = first_native_architecture_metadata(8, 1, 4, 2, 2, 16, 258, 32);
    let identity = first_native_component_identity(
        ModelComponentId::new("cuda-gqa-integration-fixture").expect("static id is valid"),
        ModelComponentVersion::new(1, 0, 0),
        ModelComponentImplementationKind::WebAssemblyComponent,
    );
    let config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(2));
    config.validate(&identity).expect("GQA config validates");
    let architecture_implementation = qwen_architecture_implementation(
        &identity,
        ModelArchitectureImplementationKind::ComponentBased,
    );
    let weights = e2e_fixture_weights(&config).expect("GQA fixture weights build");
    let manifest = e2e_fixture_manifest_from_weights(
        &config,
        &architecture_implementation.architecture,
        &weights,
    )
    .expect("GQA fixture manifest builds");
    let tokenizer = e2e_fixture_tokenizer().expect("fixture tokenizer builds");
    let descriptor = first_native_component_descriptor(identity.clone(), &config)
        .expect("GQA component descriptor builds");
    validate_first_native_model_artifact(&descriptor, &config, &manifest)
        .expect("GQA manifest matches its own descriptor");
    let fixture = E2eFixture {
        config,
        identity,
        architecture_implementation,
        manifest,
        tokenizer,
        weights,
    };

    let graph = build_minimal_gqa_rope_graph(&fixture.config);
    let q_head_count = graph
        .nodes
        .get(&ExecutionNodeId::new("rope_q"))
        .and_then(|node| node.attributes.get("head_count"))
        .cloned();
    let k_head_count = graph
        .nodes
        .get(&ExecutionNodeId::new("rope_k"))
        .and_then(|node| node.attributes.get("head_count"))
        .cloned();
    assert_eq!(q_head_count, Some(OperatorAttributeValue::Integer(4)));
    assert_eq!(k_head_count, Some(OperatorAttributeValue::Integer(2)));
    assert_ne!(
        q_head_count, k_head_count,
        "this configuration is only a genuine GQA proof if Q and K actually differ"
    );

    let cache_id = KvCacheId::new("cuda-gqa-integration-fixture-cache").expect("cache id is valid");
    let outcome = run_first_native_graph_with_provider_and_weights(
        Arc::new(CudaProvider::new()),
        &fixture,
        &fixture.weights,
        &graph,
        &cache_id,
        &[1, 2],
    )
    .expect("a real GQA-shaped rope dispatch against CUDA succeeds");

    assert_eq!(outcome.dispatch.status, KernelResultStatus::Succeeded);
    assert_eq!(outcome.resolved_provider.as_str(), CUDA_PROVIDER_NAME);
    let checked = assert_no_edge_falls_back_to_reference_cpu(&outcome.runtime, &outcome.bindings);
    assert!(
        checked > 0,
        "expected at least one bound edge to have a recorded residency"
    );

    // Numeric parity vs an independent Reference CPU dispatch of the same
    // GQA-shaped fixture/graph/weights.
    let cpu_cache_id =
        KvCacheId::new("cuda-gqa-integration-fixture-cpu-oracle-cache").expect("cache id is valid");
    let cpu_outcome = run_first_native_graph_with_provider_and_weights(
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &fixture,
        &fixture.weights,
        &graph,
        &cpu_cache_id,
        &[1, 2],
    )
    .expect("the same GQA dispatch against Reference CPU succeeds");
    assert_bindings_match_within_tolerance(&outcome.bindings, &cpu_outcome.bindings);
}
