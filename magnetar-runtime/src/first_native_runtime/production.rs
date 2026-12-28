//! Production generation: Component artifact resolution, loaded models, generation requests and streaming.

use super::*;

/// The tokenization of a production generation's prompt
/// (`encode-plain-text-prompts-with-special-tokens`). A plain-text prompt is
/// encoded with the tokenizer's special tokens -- the beginning-of-sequence
/// token of a model whose tokenizer declares one -- as `transformers`'
/// `tokenizer(text)` and llama.cpp encode it. Chat messages are rendered by
/// their template, which writes those tokens itself, so the rendered text
/// is encoded as is; token ids are used as given.
pub(crate) fn prompt_tokenization_request(prompt: PromptInput) -> TokenizationRequest {
    let add_special_tokens = matches!(prompt, PromptInput::PlainText(_));
    TokenizationRequest {
        add_special_tokens,
        ..TokenizationRequest::new(prompt)
    }
}

/// The first real, minimal Qwen Model Component (task 11.4/11.5,
/// `model-component-graph-contract`): a compiled `components/qwen`
/// Component binary, built via `cargo build --target wasm32-unknown-unknown
/// --release` then `wasm-tools component new`. Unlike
/// [`QWEN_GRAPH_COMPONENT_BYTES`] (a hand-written, imports-free checksum
/// fixture), this Component genuinely imports `graph-builder` and produces
/// its graphs through it -- this is what the strict, default production
/// path (`build_first_native_graphs_from_real_qwen_component`) actually
/// loads; `QWEN_GRAPH_COMPONENT_BYTES` remains in use only by tests
/// exercising Component-loading conformance generically (trust, digest,
/// resource limits), not by anything claiming to produce a real graph.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) const QWEN_REAL_COMPONENT_NAME: &str = "magnetar.qwen.real";

/// The digest a Qwen Component artifact MUST have to be accepted, in
/// production or in tests -- not merely a description of whatever bytes
/// happen to be embedded. `prepare_distributed_package` computes the real
/// sha256 of whatever bytes it actually receives and rejects a mismatch
/// (`ComponentDistributionErrorCategory::DigestMismatch`), so a stale or
/// substituted artifact -- from either loading branch below -- is rejected
/// structurally, not just by convention.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) const QWEN_REAL_COMPONENT_DIGEST: &str =
    "sha256:c5001a3f619849ef88e6d5ba2ffc63521a6bd48ce6a95b7abc37b1f13cee2b6b";

/// A Component artifact an embedder (e.g. `magnetar-cli`, the "deployment /
/// CLI / Component source adapter" layer in this task's own design) has
/// explicitly pushed for production first-native generation to use --
/// [`register_qwen_component_artifact`] is the only way to populate this.
/// Process-wide and set-once by design (`qwen_real_component_runtime`
/// itself already caches the *compiled* Component process-wide for the
/// same reason: compiling a real Component is expensive, and first-native
/// generation today has exactly one caller-facing model, `"qwen-test"`
/// (see [`run_first_native_generation`]), not a fleet of distinct
/// artifacts that would need per-call selection).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) static QWEN_COMPONENT_ARTIFACT: std::sync::OnceLock<ComponentArtifactPackage> =
    std::sync::OnceLock::new();

/// Lets an embedder push a real Qwen Component artifact for production
/// first-native generation to use (`reach-architecture-freeze-1` task
/// 12.4's "deployment / CLI / Component source adapter" boundary --
/// `magnetar-cli` calls this with a Component binary and manifest it owns
/// and embeds itself, e.g. for the bundled `"qwen-test"` self-test/demo
/// alias). Idempotent: a second call with the process already holding a
/// registered artifact is a harmless no-op, not an error -- a caller like
/// `magnetar-cli` can call this unconditionally before every generation
/// request rather than tracking its own "have I registered yet" state.
/// The pushed bytes still go through the same digest verification every
/// other loading path already required (`QWEN_REAL_COMPONENT_DIGEST`,
/// checked in `ComponentManager::prepare_distributed_package`): pushing the
/// wrong bytes fails closed exactly like a missing or corrupted external
/// source would, it does not bypass trust.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn register_qwen_component_artifact(component_bytes: Vec<u8>, manifest_bytes: Vec<u8>) {
    let _ = QWEN_COMPONENT_ARTIFACT.set(ComponentArtifactPackage::new(
        component_bytes,
        manifest_bytes,
        ComponentDigest::parse("sha256", QWEN_REAL_COMPONENT_DIGEST),
        ComponentDistributionSource::new(
            // Not `DevelopmentFixture`: this function is not test-gated --
            // it is `magnetar-cli`'s real, production embedder-facing call
            // path (see this function's own doc comment), which supplies
            // bytes it owns and embeds itself. `DevelopmentFixture` stays
            // reserved for the `#[cfg(test)]`-gated fixture packages
            // elsewhere in this file (`ClientProvided instead of
            // DevelopmentFixture` GitHub issue).
            ComponentDistributionSourceKind::ClientProvided,
            QWEN_REAL_COMPONENT_NAME,
        ),
    ));
}

/// Production Qwen Component loading (`reach-architecture-freeze-1` task
/// 12.4): no `include_bytes!` here, no silent fallback. First checks for an
/// artifact an embedder has explicitly pushed via
/// [`register_qwen_component_artifact`]; if none was pushed, falls back to
/// a caller-configured local path (`MAGNETAR_QWEN_COMPONENT_PATH` names the
/// Component `.wasm` file itself, with its manifest expected alongside it
/// as `<path>.magnetar-component.yaml`) -- the minimal external-source
/// resolution mechanisms this task calls for, deliberately not a full
/// Component registry/distribution service (a separate, larger piece of
/// infrastructure that does not exist yet and this task does not invent).
/// Neither configured, an unreadable file, or bytes that do not hash to
/// [`QWEN_REAL_COMPONENT_DIGEST`] all fail closed with a structured error --
/// never a fallback to an embedded fixture, because this crate has none.
#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    not(test)
))]
pub(super) fn qwen_real_component_package() -> Result<ComponentArtifactPackage, E2eConformanceError>
{
    if let Some(package) = QWEN_COMPONENT_ARTIFACT.get() {
        return Ok(package.clone());
    }
    resolve_qwen_component_from_env_var("MAGNETAR_QWEN_COMPONENT_PATH")
}

/// The actual local-path resolution logic behind
/// [`qwen_real_component_package`]'s fallback branch, extracted as its own
/// testable function taking the env var *name* as a parameter (never
/// `#[cfg(not(test))]` itself, unlike its one production caller) so tests
/// can point it at a controlled variable instead of depending on -- or
/// polluting -- the real process environment. `env_var_name` names the
/// Component `.wasm` file itself; its manifest is expected alongside it as
/// `<path>.magnetar-component.yaml`.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn resolve_qwen_component_from_env_var(
    env_var_name: &str,
) -> Result<ComponentArtifactPackage, E2eConformanceError> {
    resolve_qwen_component_from_lookup(env_var_name, std::env::var(env_var_name))
}

/// The pure part of [`resolve_qwen_component_from_env_var`]'s logic,
/// split out so tests can supply `lookup` directly (`Ok(path)` or
/// `Err(VarError::NotPresent)`) instead of mutating the real process
/// environment via `std::env::set_var`/`remove_var` (#68: those are
/// `unsafe` in Rust 2024 precisely because they race with any *concurrent*
/// environment access on another thread, and `cargo test` runs tests in
/// parallel threads within one process -- each test previously using its
/// own uniquely-named variable avoided colliding on the same key, but not
/// the actual hazard, which is any concurrent access at all).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn resolve_qwen_component_from_lookup(
    env_var_name: &str,
    lookup: Result<String, std::env::VarError>,
) -> Result<ComponentArtifactPackage, E2eConformanceError> {
    let component_path = lookup.map_err(|_| E2eConformanceError::ModelComponentFailed {
        reason: format!(
            "no Qwen Component artifact was registered (see \
             register_qwen_component_artifact) and {env_var_name} is not set; production \
             first-native generation requires an externally provided Qwen Model Component \
             artifact and has no embedded development fixture of its own to fall back to"
        ),
    })?;
    let component_bytes = std::fs::read(&component_path).map_err(|error| {
        E2eConformanceError::ModelComponentFailed {
            reason: format!(
                "failed to read Qwen Component bytes from '{component_path}' \
                 ({env_var_name}): {error}"
            ),
        }
    })?;
    let manifest_path = format!("{component_path}.magnetar-component.yaml");
    let manifest_bytes = std::fs::read(&manifest_path).map_err(|error| {
        E2eConformanceError::ModelComponentFailed {
            reason: format!(
                "failed to read Qwen Component manifest from '{manifest_path}': {error}"
            ),
        }
    })?;
    Ok(ComponentArtifactPackage::new(
        component_bytes,
        manifest_bytes,
        ComponentDigest::parse("sha256", QWEN_REAL_COMPONENT_DIGEST),
        ComponentDistributionSource::new(
            ComponentDistributionSourceKind::LocalDirectory,
            QWEN_REAL_COMPONENT_NAME,
        ),
    ))
}

/// Real per-weight dimensions for `config`'s architecture, keyed by the
/// canonical Model Artifact tensor name (`"layers.{N}.self_attn.q_proj"`,
/// `"token_embedding"`, ...) -- the same names `fixture.weights` is keyed
/// by, and what the real Qwen Component's `weight-edge` calls now supply
/// directly as their logical name (see `components/qwen/src/lib.rs`'s
/// `weight_tensor_name`), rather than a Component-internal shorthand the
/// Runtime would need its own mapping table to translate. Derived purely
/// from `config` (the same static architecture metadata `qwen_build_graph`
/// itself reads to size these edges), not from any bound `TensorResourceId`
/// -- weight *shape* is architecture metadata, resolving the real bytes
/// behind a weight edge happens later, at execution time
/// (`resolve_first_native_weight_edge`), unaffected by this function.
///
/// Takes the generic, WIT-facing [`ModelArchitectureConfig`] (#73 / Tachyon
/// integration audit MAG-02), not a Qwen-specific type: despite the name
/// this crate's [`FirstNativeModelConfig`] carried, the shape this function computes
/// (pre-norm decoder blocks, GQA-capable q/k/v/o projections, a gated MLP,
/// tied or untied embeddings) is the same generic decoder-only transformer
/// layout a real, independently-compiled Llama Component's weights need
/// too -- see `build_first_native_graphs_from_named_component_serves_a_
/// real_second_architecture_family`, which proves the Llama and Qwen
/// binaries produce identical graphs for the identical `architecture-
/// config`. Nothing here reads a Qwen-only field; every value comes
/// straight off [`ModelArchitectureConfig`].
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn weight_shapes_for_architecture_config(
    config: &ModelArchitectureConfig,
) -> BTreeMap<String, Vec<u64>> {
    let mut shapes = BTreeMap::new();
    shapes.insert(
        "token_embedding".to_string(),
        vec![config.vocab_size, config.hidden_size],
    );
    // With residual streams (`support-qwen38-flash-next`) the final mix of
    // the streams replaces the final norm.
    let hyper = config.decoder_extensions.hyper_connections;
    match hyper {
        None => {
            shapes.insert("final_norm".to_string(), vec![config.hidden_size]);
        }
        Some(connections) => insert_hyper_shapes(
            &mut shapes,
            "final_hyper",
            config.hidden_size,
            connections,
            false,
        ),
    }
    shapes.insert(
        "lm_head".to_string(),
        vec![config.hidden_size, config.vocab_size],
    );
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("layers.{layer}");
        // Each layer's own geometry when the layers differ
        // (`per-layer-kv-geometry`): a layer reusing an earlier layer's K/V
        // has no K/V projections, and one deriving V from K no V projection.
        let spec = config
            .layer_layout
            .as_ref()
            .and_then(|layout| layout.get(layer as usize));
        let head_dim = spec.map_or(config.head_dim, |spec| spec.head_dim);
        let kv_heads = spec.map_or(config.num_key_value_heads, |spec| spec.num_key_value_heads);
        let intermediate_size =
            spec.map_or(config.intermediate_size, |spec| spec.intermediate_size);
        let own_kv = spec.is_none_or(|spec| spec.kv_source_layer.is_none());
        let own_v = own_kv && spec.is_none_or(|spec| !spec.value_from_key);
        let q_dim = config.num_attention_heads as u64 * head_dim;
        let kv_dim = kv_heads as u64 * head_dim;
        match hyper {
            None => {
                shapes.insert(format!("{prefix}.input_norm"), vec![config.hidden_size]);
                shapes.insert(format!("{prefix}.post_attn_norm"), vec![config.hidden_size]);
            }
            // Each block reads its own mix of the streams and writes back
            // to every stream.
            Some(connections) => {
                for block in ["attn_hyper", "mlp_hyper"] {
                    insert_hyper_shapes(
                        &mut shapes,
                        &format!("{prefix}.{block}"),
                        config.hidden_size,
                        connections,
                        true,
                    );
                }
            }
        }
        // An n-gram embedding added before the layer's first block.
        if let (Some(ngram), Some(connections)) =
            (config.decoder_extensions.ngram_embeddings.as_ref(), hyper)
            && ngram.layers.get(layer as usize).copied().unwrap_or(false)
        {
            insert_ngram_shapes(&mut shapes, &prefix, config, connections, layer);
        }
        // A gated-delta linear-attention layer (`support-qwen38-flash-next`):
        // the mixer's projections in checkpoint `[out, in]` order.
        if let Some(linear) = config
            .linear_attention
            .as_ref()
            .filter(|linear| linear.is_linear(layer as usize))
        {
            let hidden = config.hidden_size;
            let keys = u64::from(linear.key_heads) * linear.key_head_dim;
            let value_heads = u64::from(linear.value_heads);
            let values = value_heads * linear.value_head_dim;
            let channels = 2 * keys + values;
            for (name, shape) in [
                ("in_qkv", vec![channels, hidden]),
                ("in_z", vec![values, hidden]),
                ("in_a", vec![value_heads, hidden]),
                ("in_b", vec![value_heads, hidden]),
                ("conv1d", vec![channels, u64::from(linear.conv_kernel)]),
                ("a_log", vec![value_heads]),
                ("dt_bias", vec![value_heads]),
                ("norm", vec![linear.value_head_dim]),
                ("out", vec![hidden, values]),
            ] {
                shapes.insert(format!("{prefix}.linear_attn.{name}"), shape);
            }
            insert_mlp_shapes(&mut shapes, &prefix, config, layer, intermediate_size);
            continue;
        }
        if let Some(mla) = &config.latent_attention {
            // `express-latent-attention-forms`: the split latent-attention
            // projections replace q/k/v/o.
            for (projection, shape) in
                crate::qwen_model_component::latent_attention_projection_shapes(
                    config.hidden_size,
                    u64::from(config.num_attention_heads),
                    mla,
                )
            {
                shapes.insert(format!("{prefix}.{projection}"), shape);
            }
        } else {
            insert_attention_projection_shapes(
                &mut shapes,
                &prefix,
                config,
                (q_dim, kv_dim),
                (own_kv, own_v),
            );
            // Qwen3.5's gated attention: each head's query is followed by
            // its gate, and both query and key are normalized per head.
            if config.attention_output_gate {
                shapes.insert(
                    format!("{prefix}.self_attn.q_proj"),
                    vec![config.hidden_size, 2 * q_dim],
                );
                shapes.insert(format!("{prefix}.self_attn.q_norm"), vec![head_dim]);
                shapes.insert(format!("{prefix}.self_attn.k_norm"), vec![head_dim]);
            }
            // A token indexer reads the layer's input through one
            // projection for its queries and one for its single key head
            // (the loaders split the checkpoint's fused `index_qk_proj`).
            if let Some(selection) = config.decoder_extensions.token_selection {
                shapes.insert(
                    format!("{prefix}.self_attn.index_q_proj"),
                    vec![
                        config.hidden_size,
                        u64::from(selection.heads) * selection.head_dim,
                    ],
                );
                shapes.insert(
                    format!("{prefix}.self_attn.index_k_proj"),
                    vec![
                        config.hidden_size,
                        u64::from(selection.key_heads) * selection.head_dim,
                    ],
                );
                shapes.insert(
                    format!("{prefix}.self_attn.index_q_norm"),
                    vec![selection.head_dim],
                );
                shapes.insert(
                    format!("{prefix}.self_attn.index_k_norm"),
                    vec![selection.head_dim],
                );
            }
        }
        insert_mlp_shapes(&mut shapes, &prefix, config, layer, intermediate_size);
    }
    shapes
}

/// One gated residual's weights, in checkpoint `[out, in]` order: its
/// norm over the streams, the low-rank input mixer and, for a block's
/// (not the final mix's), the injection weights.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn insert_hyper_shapes(
    shapes: &mut BTreeMap<String, Vec<u64>>,
    prefix: &str,
    hidden: u64,
    connections: crate::HyperConnectionConfig,
    inject: bool,
) {
    let streams = u64::from(connections.streams);
    let width = streams * hidden;
    let rank = u64::from(connections.lowrank);
    shapes.insert(format!("{prefix}.norm"), vec![width]);
    shapes.insert(format!("{prefix}.down"), vec![rank, width]);
    shapes.insert(format!("{prefix}.up"), vec![width, rank]);
    if inject {
        shapes.insert(format!("{prefix}.inject"), vec![streams, width]);
    }
}

/// A layer's n-gram embedding: the hashed table (the heads' vocabularies
/// one after another, padded to the declared multiple), the projections of
/// the embedding into the streams' gate and the value, the three norms and
/// the depthwise convolution, in checkpoint `[out, in]` order.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn insert_ngram_shapes(
    shapes: &mut BTreeMap<String, Vec<u64>>,
    prefix: &str,
    config: &ModelArchitectureConfig,
    connections: crate::HyperConnectionConfig,
    layer: u32,
) {
    let Some(ngram) = config.decoder_extensions.ngram_embeddings.as_ref() else {
        return;
    };
    let hash = crate::operator_semantics::NgramEmbedding {
        ngram_size: ngram.ngram_size as usize,
        heads_per_ngram: ngram.heads_per_ngram as usize,
        vocab_size: config.vocab_size,
        vocab_base: ngram.vocabulary_base,
        layer_index: ngram.layers[..layer as usize]
            .iter()
            .filter(|layer| **layer)
            .count() as u64,
        seed: ngram.seed,
        eos_token_id: 0,
        gathered_rows: false,
    };
    let heads = hash.heads() as u64;
    let head_dim = ngram.embedding_dim / heads;
    let rows = hash
        .head_vocab_sizes()
        .iter()
        .sum::<u64>()
        .next_multiple_of(u64::from(ngram.vocabulary_multiple));
    let hidden = config.hidden_size;
    let width = u64::from(connections.streams) * hidden;
    for (name, shape) in [
        ("table", vec![rows, head_dim]),
        ("key", vec![width, ngram.embedding_dim]),
        ("value", vec![hidden, ngram.embedding_dim]),
        ("norm_key", vec![width]),
        ("norm_query", vec![width]),
        ("norm_conv", vec![width]),
        ("conv1d", vec![width, u64::from(ngram.conv_kernel)]),
    ] {
        shapes.insert(format!("{prefix}.ple.{name}"), shape);
    }
}

/// A layer's ordinary query, key, value and output projections (and biases).
fn insert_attention_projection_shapes(
    shapes: &mut BTreeMap<String, Vec<u64>>,
    prefix: &str,
    config: &ModelArchitectureConfig,
    (q_dim, kv_dim): (u64, u64),
    (own_kv, own_v): (bool, bool),
) {
    shapes.insert(
        format!("{prefix}.self_attn.q_proj"),
        vec![config.hidden_size, q_dim],
    );
    if own_kv {
        shapes.insert(
            format!("{prefix}.self_attn.k_proj"),
            vec![config.hidden_size, kv_dim],
        );
    }
    if own_v {
        shapes.insert(
            format!("{prefix}.self_attn.v_proj"),
            vec![config.hidden_size, kv_dim],
        );
    }
    if config.attention_bias {
        shapes.insert(format!("{prefix}.self_attn.q_bias"), vec![q_dim]);
        if own_kv {
            shapes.insert(format!("{prefix}.self_attn.k_bias"), vec![kv_dim]);
        }
        if own_v {
            shapes.insert(format!("{prefix}.self_attn.v_bias"), vec![kv_dim]);
        }
    }
    shapes.insert(
        format!("{prefix}.self_attn.o_proj"),
        vec![q_dim, config.hidden_size],
    );
}

/// A layer's MLP: the routed experts (and shared expert) when the layer is
/// one of the mixture of experts' (`moe_layers`, every layer when unset),
/// the dense MLP otherwise.
fn insert_mlp_shapes(
    shapes: &mut BTreeMap<String, Vec<u64>>,
    prefix: &str,
    config: &ModelArchitectureConfig,
    layer: u32,
    intermediate_size: u64,
) {
    let routed = config
        .moe_layers
        .as_ref()
        .is_none_or(|layers| layers.get(layer as usize).copied().unwrap_or(true));
    if let Some(moe) = config.mixture_of_experts.as_ref().filter(|_| routed) {
        // `execute-and-cache-moe-experts` F02: stacked expert weights,
        // each expert a column range (see the `moe-experts` Operator).
        let hidden = config.hidden_size;
        let experts = u64::from(moe.experts);
        let intermediate = moe.expert_intermediate_size;
        shapes.insert(format!("{prefix}.moe.router_proj"), vec![hidden, experts]);
        shapes.insert(
            format!("{prefix}.moe.experts_gate_proj"),
            vec![hidden, experts * intermediate],
        );
        shapes.insert(
            format!("{prefix}.moe.experts_up_proj"),
            vec![hidden, experts * intermediate],
        );
        shapes.insert(
            format!("{prefix}.moe.experts_down_proj"),
            vec![intermediate, experts * hidden],
        );
        if let Some(shared) = moe.shared_expert_intermediate_size {
            shapes.insert(
                format!("{prefix}.moe.shared_gate_proj"),
                vec![hidden, shared],
            );
            shapes.insert(format!("{prefix}.moe.shared_up_proj"), vec![hidden, shared]);
            shapes.insert(
                format!("{prefix}.moe.shared_down_proj"),
                vec![shared, hidden],
            );
            // An ungated shared expert has no gate
            // (`express-latent-attention-forms`).
            if config
                .expert_routing
                .is_none_or(|routing| routing.shared_expert_gated)
            {
                shapes.insert(format!("{prefix}.moe.shared_expert_gate"), vec![hidden, 1]);
            }
        }
        // A selection-only bias per expert.
        if config
            .expert_routing
            .is_some_and(|routing| routing.selection_bias)
        {
            shapes.insert(format!("{prefix}.moe.selection_bias"), vec![experts]);
        }
        return;
    }
    shapes.insert(
        format!("{prefix}.mlp.gate_proj"),
        vec![config.hidden_size, intermediate_size],
    );
    shapes.insert(
        format!("{prefix}.mlp.up_proj"),
        vec![config.hidden_size, intermediate_size],
    );
    shapes.insert(
        format!("{prefix}.mlp.down_proj"),
        vec![intermediate_size, config.hidden_size],
    );
}

/// The shapes actually present in a Model Artifact's inventory. A Component
/// can request any declared tensor; an absent weight must fail graph building
/// rather than receiving a fabricated baseline-decoder shape. A tied output
/// projection may be aliased to the declared token embedding by the Component.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn weight_shapes_for_artifact(
    config: &ModelArchitectureConfig,
    tensors: &[ModelTensorMetadata],
) -> BTreeMap<String, Vec<u64>> {
    let mut shapes: BTreeMap<_, _> = tensors
        .iter()
        .map(|tensor| (tensor.name.clone(), tensor.shape.clone()))
        .collect();
    if config.tie_word_embeddings && shapes.contains_key("token_embedding") {
        shapes
            .entry("lm_head".into())
            .or_insert_with(|| vec![config.hidden_size, config.vocab_size]);
    }
    shapes
}

/// Bridges the Rust-side [`FirstNativeModelConfig`] (this crate's own test-oracle
/// architecture representation) into the generic, WIT-facing
/// [`ModelArchitectureConfig`] the `model-config` Capability hands to a
/// configurable Component (`implement-production-qwen-model-loading`
/// Decision 6). `FirstNativeModelConfig` carries no token id metadata today, so
/// `bos_token_id`/`eos_token_id` are `None` here -- real production
/// ingestion (task group 3) populates those from `config.json`.
///
/// Deliberately *not* `cfg`-gated to `wasmtime-component-engine`/non-`wasm32`
/// like most of this module's Component-engine machinery: both
/// `FirstNativeModelConfig` and `ModelArchitectureConfig` are plain, portable structs
/// with no Wasmtime dependency, and `E2eRuntimeModelExecutionEngine::
/// execute_generation_step` (itself never `cfg`-gated, since it must build
/// for every target/feature combination this crate supports) calls this
/// unconditionally before delegating to whichever `cfg`-selected variant of
/// `build_first_native_graphs_from_named_component` is actually compiled
/// (Tachyon integration audit MAG-03: gating this function specifically to
/// the non-`wasm32` Component-engine build broke `cargo check --target
/// wasm32-unknown-unknown` for exactly this call site).
pub(super) fn architecture_config_from_first_native_model_config(
    config: &FirstNativeModelConfig,
) -> ModelArchitectureConfig {
    let a = &config.architecture;
    ModelArchitectureConfig {
        hidden_size: a.hidden_size,
        intermediate_size: a.intermediate_size,
        num_hidden_layers: a.layer_count as u32,
        num_attention_heads: a.attention_head_count as u32,
        num_key_value_heads: a.kv_head_count as u32,
        head_dim: a.head_dimension,
        vocab_size: a.vocabulary_size,
        rms_norm_eps: config.rmsnorm_epsilon,
        rope_theta: config.rope.base,
        rope_scaling_factor: config.rope.scale.map(|value| value as f32),
        rope_frequency_scaling: config.rope.frequency_scaling,
        rope_layers: config.rope_layers.clone(),
        hidden_activation: config.hidden_activation.clone(),
        tie_word_embeddings: config.tied_embeddings,
        attention_bias: config.attention_bias,
        mixture_of_experts: config.mixture_of_experts,
        layer_layout: config.layer_layout.clone(),
        final_logit_softcapping: config.final_logit_softcapping,
        per_layer_input_size: config.per_layer_input_size,
        latent_attention: config.latent_attention,
        linear_attention: config.linear_attention.clone(),
        norm_weight_offset: config.norm_weight_offset,
        attention_output_gate: config.attention_output_gate,
        decoder_extensions: config.decoder_extensions.clone(),
        moe_layers: config.moe_layers.clone(),
        expert_routing: config.expert_routing,
        bos_token_id: None,
        eos_token_id: None,
    }
}

/// The inverse of [`architecture_config_from_first_native_model_config`]: builds a
/// [`FirstNativeModelConfig`] from a Runtime-authorized [`ModelArchitectureConfig`]
/// (production ingestion's normalized output) plus `context_length`
/// (`config.json`'s `max_position_embeddings`, not yet a field of
/// `ModelArchitectureConfig` itself -- threaded separately here rather
/// than widening that WIT-facing type for one production-only value), and
/// `family` -- the real ingested Model Artifact's own declared architecture
/// family (astorise/Magnetar#83: `first_native_architecture_metadata`
/// itself still defaults to `QWEN_ARCHITECTURE_FAMILY`, correct for its
/// other, genuinely Qwen-singleton callers, but wrong here; this
/// constructor overrides it with the real value instead of widening that
/// shared helper's own signature for its one production-only caller).
/// `require_bos`/`require_pad`/`chat_template_required` default to
/// permissive (`false`)/absent: production loading validates tokenizer
/// compatibility separately (task group 9), not through this constructor.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn first_native_model_config_from_architecture_config(
    config: &ModelArchitectureConfig,
    context_length: u64,
    family: impl Into<String>,
) -> FirstNativeModelConfig {
    let mut architecture = first_native_architecture_metadata(
        config.hidden_size,
        config.num_hidden_layers as u64,
        config.num_attention_heads as u64,
        config.num_key_value_heads as u64,
        config.head_dim,
        config.intermediate_size,
        config.vocab_size,
        context_length,
    );
    architecture.family = family.into();
    if config
        .rope_layers
        .as_ref()
        .is_some_and(|layers| !layers.is_empty() && layers.iter().all(|enabled| !enabled))
    {
        architecture.position_encoding = crate::PositionEncodingKind::None;
    }
    FirstNativeModelConfig {
        architecture,
        rope: FirstNativeRopeConfig {
            base: config.rope_theta,
            scale: config.rope_scaling_factor.map(f64::from),
            dimension: config.head_dim,
            position_mode: FirstNativeRopePositionMode::Sequential,
            dynamic_scaling_supported: false,
            frequency_scaling: config.rope_frequency_scaling,
        },
        hidden_activation: config.hidden_activation.clone(),
        rope_layers: config.rope_layers.clone(),
        rmsnorm_epsilon: config.rms_norm_eps,
        tied_embeddings: config.tie_word_embeddings,
        attention_bias: config.attention_bias,
        mixture_of_experts: config.mixture_of_experts,
        layer_layout: config.layer_layout.clone(),
        final_logit_softcapping: config.final_logit_softcapping,
        per_layer_input_size: config.per_layer_input_size,
        latent_attention: config.latent_attention,
        linear_attention: config.linear_attention.clone(),
        norm_weight_offset: config.norm_weight_offset,
        attention_output_gate: config.attention_output_gate,
        decoder_extensions: config.decoder_extensions.clone(),
        moe_layers: config.moe_layers.clone(),
        expert_routing: config.expert_routing,
        require_bos: false,
        require_pad: false,
        expected_added_tokens: None,
        chat_template_required: false,
    }
}

/// The compiled Qwen Component identity production loading uses --
/// distinct from [`e2e_fixture_identity`] (a fixture-only id) but bound
/// to the same real, checkpoint-configurable Component artifact
/// [`qwen_real_component_runtime`] trusts by digest
/// (`QWEN_REAL_COMPONENT_DIGEST`), independent of `ModelComponentId`/
/// version: trust here is digest-based, not identity-based, so any
/// consistent identity works, and every production-loaded Model Instance
/// uses this same one.
///
/// Deliberately does *not* restrict `supported_architecture_families`
/// (astorise/Magnetar#83), unlike [`first_native_component_identity`]'s own
/// default: this identity backs the *generic* production path, which
/// threads the real ingested Model Artifact's own family through
/// (`production_model_fixture`) rather than assuming one. Restricting it to
/// a single hardcoded family here would reject every real architecture
/// whose family isn't literally that one string -- including real Qwen2
/// checkpoints, which declare `"qwen2"`, not `"qwen"`. An empty set means
/// no restriction at this layer (`ModelComponentIdentity::
/// supports_architecture`'s own documented semantics) -- the real
/// per-Component family compatibility check belongs where a specific
/// Component's own declared support is known, not here.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn production_model_component_identity() -> ModelComponentIdentity {
    ModelComponentIdentity::new(
        ModelComponentId::new("production-model").expect("static id is valid"),
        ModelComponentVersion::new(1, 0, 0),
        ModelComponentImplementationKind::WebAssemblyComponent,
    )
    .trusted()
    .with_model_artifact_schema_version(MODEL_ARTIFACT_SCHEMA_VERSION)
}

/// Builds a real [`E2eFixture`] from production ingestion output (task
/// group 10): the same graph-execution/KV-cache/
/// `RuntimeModelExecutionEngine` machinery every existing first-native
/// caller already uses, driven by real Hugging Face bundle data instead
/// of the canonical tiny fixture. `weights` is deliberately empty --
/// production weight materialization goes through
/// [`stream_materialize_model_instance_weights`] against Provider-bound
/// Tensor Resources, never through this field (only the Rust-side test-
/// oracle forward-pass functions and the whole-map fixture loading path
/// read `E2eFixture::weights`; the real Component-graph execution path
/// resolves weights by Provider resource id per node -- see
/// `execute_first_native_graph`'s own doc comment).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn production_model_fixture(
    manifest: ModelManifest,
    tokenizer_metadata: TokenizerMetadata,
    tokenizer: std::sync::Arc<dyn crate::tokenizer::Tokenizer + Send + Sync>,
) -> Result<E2eFixture, E2eConformanceError> {
    let architecture_config = manifest.architecture_config.clone().ok_or_else(|| {
        E2eConformanceError::ModelResolutionFailed {
            reason: "production Model Artifact has no Runtime-authorized architecture \
                     configuration bound to it"
                .into(),
        }
    })?;
    // See this function's doc comment: max_position_embeddings is not
    // yet threaded through ModelArchitectureConfig, so a generous
    // context length stands in until that gap closes. Documented, not
    // silent: a caller inspecting this fixture's config sees exactly
    // this value, and it never came from an unrecorded assumption.
    let context_length = 1_000_000u64;
    let config = first_native_model_config_from_architecture_config(
        &architecture_config,
        context_length,
        manifest.architecture.family.clone(),
    );
    let identity = production_model_component_identity();
    config
        .validate(&identity)
        .map_err(E2eConformanceError::from)?;
    let architecture_implementation = ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::ComponentBased,
        required_capabilities: Vec::new(),
    };
    let descriptor = first_native_component_descriptor(identity.clone(), &config)
        .map_err(E2eConformanceError::from)?;
    // A real Component owns its graph and weight requirements. The baseline
    // decoder's inventory is not valid for every architecture, so admission
    // checks the generic artifact contract here and lets graph construction
    // verify each requested tensor against the actual inventory.
    manifest.validate().map_err(E2eConformanceError::from)?;
    descriptor
        .validate_model_artifact(&manifest)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    if config.chat_template_required && manifest.chat_template.is_none() {
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "chat template metadata required but not present in Model Artifact".into(),
        });
    }
    Ok(E2eFixture {
        config,
        identity,
        architecture_implementation,
        manifest,
        tokenizer: FixtureTokenizer::wrapping(tokenizer_metadata, tokenizer),
        weights: BTreeMap::new(),
    })
}

/// Loads a production-ingested [`ModelManifest`] into a ready
/// [`ModelInstanceId`] through the same generic Runtime Inference API
/// primitives ([`load_model`]/[`create_model_instance`]) every loading
/// path already uses, then streams weight materialization from
/// `payload_source` without requiring the whole model to first exist as
/// a host `BTreeMap<String, HostTensor>` (task group 6's streaming
/// transactional materialization). No fixture manifest, no `qwen-test`
/// requirement -- this is the public production loading surface task
/// groups 10-11 describe: an authorized source's ingested output goes
/// straight to a ready Model Instance.
pub fn load_production_model_instance(
    runtime: &mut Runtime,
    manifest: &ModelManifest,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
) -> Result<ModelInstanceId, InferenceApiError> {
    load_production_model_instance_for_provider(
        runtime,
        manifest,
        payload_source,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
}

/// [`load_production_model_instance`], generalized to bind the resulting
/// Model Instance's placement to an arbitrary registered Provider instead
/// of hardcoding Reference CPU. Matters even though
/// `WeightMaterializationTransaction::begin` itself resolves the
/// Provider it stages weights through from the instance's *own*
/// placement -- with no explicit `provider_binding` here that placement
/// carries no Provider, and `begin` falls back to Reference CPU
/// unconditionally when that happens (`generalize-first-native-provider-
/// dispatch`'s own "Runtime Treats Reference CPU As Normal Provider"
/// fix), which fails closed for a CUDA-only Runtime with a structured
/// "provider not registered" error rather than silently materializing
/// weights through the wrong Provider.
pub fn load_production_model_instance_for_provider(
    runtime: &mut Runtime,
    manifest: &ModelManifest,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    provider_binding: &ProviderBinding,
) -> Result<ModelInstanceId, InferenceApiError> {
    load_production_model_instance_for_provider_with_row_tables(
        runtime,
        manifest,
        payload_source,
        provider_binding,
        &std::collections::BTreeSet::new(),
    )
}

/// Load a production instance with additional explicitly row-addressed
/// tensors, alongside the tables selected from its architecture config.
/// Each additional name must identify a supported matrix in the manifest
/// and must not also be selected as an expert table. The caller must ensure
/// the graph consumer supports the table's stored orientation: a mapped
/// transposed table is not a dense graph weight. If a source cannot map a
/// table, normal dense staging remains the fallback; a caller requiring
/// bounded reads must supply a source that refuses whole-tensor reads.
pub fn load_production_model_instance_for_provider_with_row_tables(
    runtime: &mut Runtime,
    manifest: &ModelManifest,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    provider_binding: &ProviderBinding,
    additional_row_tables: &std::collections::BTreeSet<String>,
) -> Result<ModelInstanceId, InferenceApiError> {
    load_production_model_instance_with_policy(
        runtime,
        manifest,
        payload_source,
        provider_binding,
        additional_row_tables,
        ModelQuantizationPolicy::RejectUnsupported,
    )
}

fn load_production_model_instance_with_policy(
    runtime: &mut Runtime,
    manifest: &ModelManifest,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    provider_binding: &ProviderBinding,
    additional_row_tables: &std::collections::BTreeSet<String>,
    quantization_policy: ModelQuantizationPolicy,
) -> Result<ModelInstanceId, InferenceApiError> {
    let expert_tables = expert_tables(manifest.architecture_config.as_ref());
    for name in additional_row_tables {
        let Some(tensor) = manifest.tensors.iter().find(|tensor| &tensor.name == name) else {
            return Err(InferenceApiError::ModelLoadingFailed {
                reason: format!("row-addressed tensor '{name}' is absent from the manifest"),
            });
        };
        if expert_tables.contains_key(name)
            || tensor.shape.len() != 2
            || crate::RowTableDType::from_model(tensor.storage_dtype).is_none()
            || !matches!(
                tensor.layout.as_deref(),
                None | Some(crate::packed_weight::TRANSPOSED_STORAGE_LAYOUT)
            )
        {
            return Err(InferenceApiError::ModelLoadingFailed {
                reason: format!("tensor '{name}' cannot be requested as a row table"),
            });
        }
    }
    let mut row_tables = row_addressed_tables(manifest.architecture_config.as_ref());
    row_tables.extend(additional_row_tables.iter().cloned());
    let mut coordinator = ModelLoadingCoordinator::new();
    let architecture_implementation = ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::ComponentBased,
        required_capabilities: Vec::new(),
    };
    coordinator.register_architecture(architecture_implementation.clone());
    let mut request = ModelLoadingRequest::new(
        ModelLoadingRequestId::new(format!("production-{}", manifest.id.name.as_str())),
        manifest.id.clone(),
    );
    request.quantization_policy = quantization_policy;
    let loaded = load_model(
        &mut coordinator,
        runtime,
        ModelLoadingApiRequest::new(request),
        manifest,
    )?;
    let instance = create_model_instance(
        runtime,
        &loaded,
        architecture_implementation,
        ResourceAffinity::new(FallbackClass::Transparent).with_provider(provider_binding.clone()),
    )?;
    stream_materialize_model_instance_weights_with_tables(
        runtime,
        &instance,
        manifest.id.name.as_str(),
        &manifest.tensors,
        payload_source,
        &row_tables,
        &expert_tables,
    )?;
    Ok(instance)
}

/// Tensors a model can keep in its artifact and read by row: the n-gram
/// tables of declared layers and the token embedding of a geodesic hybrid.
/// A source that cannot map a table still stages it whole; only a source that
/// maps (`map_payload`) makes it a row table.
pub fn row_addressed_tables(
    config: Option<&crate::ModelArchitectureConfig>,
) -> std::collections::BTreeSet<String> {
    let Some(config) = config else {
        return std::collections::BTreeSet::new();
    };
    let mut tables = std::collections::BTreeSet::new();
    if let Some(ngram) = &config.decoder_extensions.ngram_embeddings {
        tables.extend(
            ngram
                .layers
                .iter()
                .enumerate()
                .filter(|(_, has_embedding)| **has_embedding)
                .map(|(layer, _)| format!("layers.{layer}.ple.table")),
        );
    }
    if config.decoder_extensions.geodesic_hybrid.is_some() {
        tables.insert("token_embedding".to_string());
    }
    tables
}

/// The tensors a model's artifact offers its Provider as expert tables
/// instead of staging (`support-qwen38-flash-next`, design D11), with the
/// number of experts each stacks: the gate, up and down projections of every
/// layer's routed experts. A Provider that reads experts from tables, and a
/// source that maps, keep them in the artifact; any other stages them whole.
pub fn expert_tables(
    config: Option<&crate::ModelArchitectureConfig>,
) -> std::collections::BTreeMap<String, u64> {
    let Some((config, moe)) = config.and_then(|config| {
        config
            .mixture_of_experts
            .as_ref()
            .map(|moe| (config, u64::from(moe.experts)))
    }) else {
        return std::collections::BTreeMap::new();
    };
    (0..config.num_hidden_layers as usize)
        .filter(|layer| {
            config
                .moe_layers
                .as_ref()
                .is_none_or(|routed| routed.get(*layer).copied().unwrap_or(true))
        })
        .flat_map(|layer| {
            ["gate", "up", "down"]
                .into_iter()
                .map(move |projection| format!("layers.{layer}.moe.experts_{projection}_proj"))
        })
        .map(|name| (name, moe))
        .collect()
}

/// [`load_production_model_instance_for_provider`], restricted to decoder
/// layer range `[start_layer, end_layer)` (`add-real-multi-device-model-
/// instance-placement`): filters `manifest`'s own real tensor inventory
/// (`filter_manifest_for_layer_range`) down to exactly this segment's own
/// subset before streaming materialization, so only that subset's real
/// bytes are ever read from `payload_source` -- the other segment's
/// weights are never fetched, buffered, or admitted at all. Unlike the
/// fixture-based segment loader (`load_fixture_instance_segment_with_
/// weights_for_provider`), a real ingested production manifest already
/// carries a real, independently materializable `lm_head` tensor entry
/// when tied (the Hugging Face loader's own `DerivedLmHeadPayloadSource`
/// derives it once, ahead of this call), so no separate lm-head-
/// derivation step is needed here.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn load_production_model_instance_segment_for_provider(
    runtime: &mut Runtime,
    manifest: &ModelManifest,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    provider_binding: &ProviderBinding,
    start_layer: u32,
    end_layer: u32,
) -> Result<ModelInstanceId, InferenceApiError> {
    let num_hidden_layers = manifest
        .architecture_config
        .as_ref()
        .ok_or_else(|| InferenceApiError::ModelLoadingFailed {
            reason: "manifest has no Runtime-authorized architecture configuration bound to it \
                      -- segment loading needs its real num_hidden_layers"
                .into(),
        })?
        .num_hidden_layers;
    let segment_manifest =
        filter_manifest_for_layer_range(manifest, start_layer, end_layer, num_hidden_layers);
    let mut coordinator = ModelLoadingCoordinator::new();
    let architecture_implementation = ModelArchitectureImplementation {
        architecture: segment_manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::ComponentBased,
        required_capabilities: Vec::new(),
    };
    coordinator.register_architecture(architecture_implementation.clone());
    let mut request = ModelLoadingRequest::new(
        ModelLoadingRequestId::new(format!(
            "production-{}-segment-{start_layer}-{end_layer}",
            segment_manifest.id.name.as_str()
        )),
        segment_manifest.id.clone(),
    );
    request.quantization_policy = ModelQuantizationPolicy::RejectUnsupported;
    let loaded = load_model(
        &mut coordinator,
        runtime,
        ModelLoadingApiRequest::new(request),
        &segment_manifest,
    )?;
    let instance = create_model_instance(
        runtime,
        &loaded,
        architecture_implementation,
        ResourceAffinity::new(FallbackClass::Transparent).with_provider(provider_binding.clone()),
    )?;
    stream_materialize_model_instance_weights_with_tables(
        runtime,
        &instance,
        segment_manifest.id.name.as_str(),
        &segment_manifest.tensors,
        payload_source,
        &row_addressed_tables(segment_manifest.architecture_config.as_ref()),
        &expert_tables(segment_manifest.architecture_config.as_ref()),
    )?;
    Ok(instance)
}

/// One-shot production generation (task group 12): authorized source's
/// ingested manifest -> ready Model Instance -> real Component-produced
/// graphs -> real Provider dispatch -> decoded output, in one call. Builds
/// its own `Runtime` internally -- Runtime's execution-engine wiring is
/// deliberately not exposed to external callers at all (`Runtime::
/// builder().model_execution_engine` stays `pub(crate)`, a guarded
/// invariant `first_native_implementation_cut.rs` checks explicitly), so
/// this is the supported way an embedder actually drives generation for a
/// production-loaded instance, mirroring [`run_first_native_generation`]'s
/// own one-shot shape (fresh `Runtime`/session per call) but for real
/// ingested data instead of the `qwen-test` fixture.
///
/// `fixture` is [`production_model_fixture`]'s output; `payload_source` is
/// the same one the caller's ingestor produced; `trust_store` is the
/// caller's own trust policy (Decision 2: this function grants no trust
/// of its own -- an untrusted manifest fails inside `load_model` before
/// any materialization, exactly like every other loading path).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn run_production_qwen_generation(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    prompt: &str,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    run_production_qwen_generation_for_provider(
        fixture,
        payload_source,
        trust_store,
        prompt,
        std::sync::Arc::new(ReferenceCpuProvider::new()),
    )
}

/// [`run_production_qwen_generation`], generalized to an arbitrary
/// registered Provider instead of hardcoding Reference CPU -- task
/// 10.6/12.3: the same production-loaded instance and Component-produced
/// graph can target CUDA (or any other registered Provider) this way,
/// with zero Provider-specific code in `magnetar-runtime` itself.
/// `provider` arrives as a `Provider` trait object the caller constructs
/// and owns; this function never imports or references a concrete non-
/// Reference-CPU Provider crate.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn run_production_qwen_generation_for_provider(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    prompt: &str,
    provider: Arc<dyn Provider>,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    run_production_qwen_generation_for_provider_with_prompt(
        fixture,
        payload_source,
        trust_store,
        PromptInput::PlainText(prompt.into()),
        None,
        provider,
    )
}

/// [`run_production_qwen_generation_for_provider`], generalized to accept
/// any [`PromptInput`] and an optional [`ChatTemplateFormatter`]
/// (`close-tachyon-scope-audit-gaps` task group 3): a caller whose
/// ingested manifest declares a real chat template renders
/// `PromptInput::ChatMessages` through it here, closing the gap where
/// every production generation call previously sent a bare, unformatted
/// prompt string even to an Instruct-tuned checkpoint expecting real chat
/// markup (a real Qwen2.5-Instruct checkpoint's own incoherent output on
/// a plain-text prompt is what this closes). `chat_formatter` is
/// consulted only for `PromptInput::ChatMessages`, matching
/// `tokenize_prompt_input`'s existing Prompt Input Boundary; passing
/// `PromptInput::PlainText` and `None` reproduces
/// `run_production_qwen_generation_for_provider`'s exact prior behavior,
/// which is exactly what that function's own thin wrapper above now does.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn run_production_qwen_generation_for_provider_with_prompt(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    prompt: PromptInput,
    chat_formatter: Option<&dyn ChatTemplateFormatter>,
    provider: Arc<dyn Provider>,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    run_production_qwen_generation_for_provider_with_request(
        fixture,
        payload_source,
        trust_store,
        ProductionGenerationRequest {
            prompt,
            parameters: GenerationParameters::greedy(),
            stop_conditions: StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        chat_formatter,
        provider,
    )
}

/// Caller-supplied generation configuration for production Qwen generation
/// (`expose-production-generation-parameters`): the shape an embedder
/// (e.g. Tachyon translating an OpenAI-style request) fills in to reach
/// the real sampling/stop-matching contract every other Runtime
/// generation path already honors, without reimplementing any of it.
///
/// `max_new_tokens: None` preserves the checkpoint manifest's own
/// configured default (`fixture.manifest.generation.max_tokens`,
/// falling back to 64); `Some(n)` overrides it.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ProductionGenerationRequest {
    pub prompt: PromptInput,
    pub parameters: GenerationParameters,
    pub stop_conditions: StopConditions,
    pub max_new_tokens: Option<usize>,
    pub max_generation_millis: Option<u64>,
}

/// [`run_production_qwen_generation_for_provider_with_prompt`],
/// generalized to accept caller-supplied [`GenerationParameters`] and
/// [`StopConditions`] instead of the hardcoded greedy/default values
/// every other entry point in this family still passes
/// (`expose-production-generation-parameters`). `run_production_qwen_generation_for_provider_with_prompt`
/// is now a thin wrapper over this function reproducing its exact prior
/// hardcoded defaults, so no existing caller's behavior changes.
///
/// Text stop sequences (`request.stop_conditions.stop_text_sequences`)
/// are prepared against the real tokenizer here via
/// [`prepare_stop_sequences`] before generation starts -- a caller
/// supplies plain strings (e.g. an OpenAI `stop: ["END"]` list) and
/// never needs to construct the tokenizer-aware `prepared_stop_sequences`
/// form itself.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn run_production_qwen_generation_for_provider_with_request(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    request: ProductionGenerationRequest,
    chat_formatter: Option<&dyn ChatTemplateFormatter>,
    provider: Arc<dyn Provider>,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    let mut prepared = prepare_production_generation(
        fixture,
        payload_source,
        trust_store,
        request,
        chat_formatter,
        provider,
    )?;

    let mut execution_plans = RuntimeGenerationExecutionPlans {
        prefill: &mut prepared.prepared_plans.prefill,
        decode: &mut prepared.prepared_plans.decode,
    };
    let deadline_started_at = std::time::Instant::now();
    let max_generation_duration = prepared
        .max_generation_millis
        .map(std::time::Duration::from_millis);
    let generation_result = run_generation_loop_with_execution_plans(
        &mut prepared.runtime,
        &prepared.generation_request,
        SamplingPolicy::default(),
        CacheUsageSummary::default(),
        |_generated_so_far| {
            max_generation_duration
                .is_some_and(|deadline| deadline_started_at.elapsed() >= deadline)
        },
        &mut prepared.observer,
        &mut execution_plans,
    )?;

    finish_production_generation(
        prepared.runtime,
        &prepared.fixture,
        &prepared.instance,
        &prepared.session,
        generation_result,
        prepared.observer,
    )
}

/// Every field [`run_production_qwen_generation_for_provider_with_request`]
/// and [`run_production_qwen_generation_for_provider_streaming`] both need
/// after setup (session creation, tokenization, graph/plan preparation)
/// completes -- extracted so the two entry points share exactly one setup
/// path rather than risking drift between a streaming and non-streaming
/// generation of the same request (`stream-production-generation-events`).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct PreparedProductionGeneration {
    pub(super) fixture: E2eFixture,
    pub(super) runtime: Runtime,
    pub(super) instance: ModelInstanceId,
    pub(super) session: InferenceSessionId,
    pub(super) generation_request: GenerationRequest,
    pub(super) prepared_plans: FirstNativePreparedPlans,
    pub(super) observer: InferenceApiObserver,
    pub(super) max_generation_millis: Option<u64>,
}

/// Shared setup for every production generation entry point from
/// `run_production_qwen_generation_for_provider_with_request` onward:
/// resolves the token budget and the multi-step-decode `Unsupported` gate,
/// builds the `Runtime`, loads the Model Instance, creates the session,
/// tokenizes the prompt, resolves stop sequences against the real
/// tokenizer, and prepares prefill/decode execution plans -- everything
/// up to but not including running the generation loop itself, since the
/// streaming and non-streaming callers run that loop differently.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn prepare_production_generation(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    request: ProductionGenerationRequest,
    chat_formatter: Option<&dyn ChatTemplateFormatter>,
    provider: Arc<dyn Provider>,
) -> Result<PreparedProductionGeneration, InferenceApiError> {
    let ProductionGenerationRequest {
        prompt,
        mut parameters,
        mut stop_conditions,
        max_new_tokens,
        max_generation_millis,
    } = request;
    crate::output_constraints::bind_vocabulary(&mut parameters, &fixture.tokenizer)?;

    let max_tokens = max_new_tokens.unwrap_or_else(|| {
        fixture
            .manifest
            .generation
            .as_ref()
            .and_then(|defaults| defaults.max_tokens)
            .unwrap_or(64) as usize
    });
    if max_tokens > 1 && !provider.supports_multi_step_decode() {
        return Err(InferenceApiError::Unsupported {
            reason: format!(
                "provider '{}' does not support multi-step decode (its KV history is not \
                 host-readable), but this request needs {max_tokens} decode steps",
                provider.metadata().name
            ),
        });
    }

    let provider_binding = ProviderBinding::new(provider.metadata().name.clone());
    let mut runtime = Runtime::builder()
        .config(production_runtime_config())
        .register_provider(provider.clone())
        .model_execution_engine(std::sync::Arc::new(E2eRuntimeModelExecutionEngine {
            fixture: fixture.clone(),
            kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            pending_kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            model_bound_instance: Arc::new(Mutex::new(None)),
            component_digest: None,
            forced_token: None,
            graph_cache: None,
            copy_based_kv: false,
            step_replay: StepReplay::default(),
            kv_pool: KvStorePool::default(),
        }))
        .trust_store(trust_store)
        .build()
        .map_err(|error| InferenceApiError::InferenceApiUnavailable {
            reason: error.to_string(),
        })?;
    register_prepared_kernels_for_provider(&mut runtime, &*provider).map_err(|error| {
        InferenceApiError::KernelUnavailable {
            reason: error.to_string(),
        }
    })?;

    let instance = load_production_model_instance_for_provider(
        &mut runtime,
        &fixture.manifest,
        payload_source,
        &provider_binding,
    )?;
    require_ready_first_native_instance(&runtime, &instance)?;

    let session_request = SessionCreationRequest {
        model: GenerationModelReference::ModelInstance(instance.clone()),
        tokenizer: generation_tokenizer_reference(&fixture),
        generation_defaults: parameters.clone(),
        policy: SessionPolicy::default(),
        memory: SessionMemoryBudget::default(),
        allowed_capabilities: BTreeSet::new(),
        correlation_id: None,
        created_at_millis: 0,
    };
    let session = create_inference_session(&mut runtime, session_request)?;

    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        prompt_tokenization_request(prompt),
        chat_formatter,
    )?;
    stop_conditions.prepared_stop_sequences = stop_conditions
        .stop_text_sequences
        .iter()
        .map(|text| fixture.tokenizer.resolve_stop_sequence(text))
        .collect::<Result<Vec<_>, _>>()
        .map_err(
            |error: TokenizerError| InferenceApiError::TokenizationFailed {
                reason: error.to_string(),
            },
        )?;
    let observer = InferenceApiObserver::new();

    let (component_graphs, _definition, _component_instance) =
        build_first_native_graphs_from_real_qwen_component(
            &fixture,
            tokenized.token_ids.len() as u64,
        )
        .map_err(|error| InferenceApiError::GraphPlanningFailed {
            reason: error.to_string(),
        })?;
    let prepared_plans = prepare_first_native_execution_plans_for_provider(
        &runtime,
        &instance,
        component_graphs,
        tokenized.token_ids.len() as u64,
        &provider_binding,
    )
    .map_err(|error| InferenceApiError::GraphPlanningFailed {
        reason: error.to_string(),
    })?;

    let generation_request = build_generation_request(
        GenerationRequestId::new("production-generation")?,
        Some(session.clone()),
        GenerationModelReference::ModelInstance(instance.clone()),
        generation_tokenizer_reference(&fixture),
        tokenized,
        max_tokens,
        parameters,
        stop_conditions,
        StreamingMode::TokenIds,
    );
    let generation_request = prepare_generation(&runtime, generation_request)?;

    Ok(PreparedProductionGeneration {
        fixture,
        runtime,
        instance,
        session,
        generation_request,
        prepared_plans,
        observer,
        max_generation_millis,
    })
}

/// Shared tail for every production generation entry point: decodes the
/// final text, closes the session, unloads the Model Instance, and builds
/// the returned [`FirstNativeFixtureGeneration`] -- run identically after
/// either the streaming or non-streaming generation loop, so both report
/// the same usage/finish-reason shape for an otherwise-identical request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn finish_production_generation(
    mut runtime: Runtime,
    fixture: &E2eFixture,
    instance: &ModelInstanceId,
    session: &InferenceSessionId,
    generation_result: GenerationResult,
    observer: InferenceApiObserver,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    let decoded_text = decode_tokens_streaming(
        &fixture.tokenizer,
        StreamingDecodeRequest::new(generation_result.output.generated_token_ids.clone()),
    )
    .map(|decoded| decoded.text)
    .unwrap_or_else(|_| {
        let tokens = generation_result
            .output
            .generated_token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        format!("[generated token ids: {tokens}]")
    });
    let generation_result = generation_result.with_decoded_text(decoded_text);

    close_inference_session(&mut runtime, session)?;
    unload_model_instance(
        &mut runtime,
        instance,
        ModelInstanceUnloadPolicy::DrainActiveUse,
    )?;

    let text = generation_result.decoded_text.clone().ok_or_else(|| {
        InferenceApiError::GenerationFailed {
            reason: "production generation produced no decoded text".into(),
        }
    })?;
    Ok(FirstNativeFixtureGeneration {
        text,
        result: generation_result,
        observer,
    })
}

/// Opt-in settings for [`ProductionLoadedModel::load_with_options`]. The
/// default is the behaviour of [`ProductionLoadedModel::load_with_component`].
/// More settings may be added: start from the default and set the fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct ProductionLoadOptions {
    /// Enables warmup tracking before the instance is created
    /// (`ModelInstanceManager::enable_warmup_tracking`). Off by default.
    /// With it on, the production load's transition to `Ready` (the
    /// materialization commit, `ModelInstanceManager::mark_ready`) is a tracked
    /// warmup attempt, so the loaded instance has a serving identity and its
    /// model-bound scopes are non-empty. Limit: the tracker's clock is the
    /// fixed [`crate::ManualWarmupClock`] at zero, not a wall clock, so the
    /// recorded warmup latency is always zero.
    pub warmup_tracking: bool,
    /// Loads a model whose loader dequantized some of its weights, in a
    /// quantization or a group layout the Runtime has no packed format for
    /// (BitsAndBytes, and GPTQ or AWQ whose groups are scattered or are not
    /// whole blocks of 32 inputs). Off by default: the load is refused, since
    /// these weights take several times their artifact's memory and are not
    /// computed from their quantized form
    /// (`execute-direct-quantized-weights` 3.3). With it on,
    /// [`ProductionLoadedModel::weight_storage`] reports them apart.
    pub allow_dequantized_weights: bool,
}

/// Production model state loaded once into a Magnetar [`Runtime`].
/// Embedders with an external model registry keep this object behind their
/// own `LoadedModel` lifecycle and create per-request sessions on top of the
/// same ready [`ModelInstanceId`].
///
/// Despite [`E2eFixture::config`]'s own [`FirstNativeModelConfig`] type name, this state
/// machine carries no real Qwen-family-only gating: `component_digest`, when
/// set, makes an arbitrary caller-registered Component (any architecture the
/// registered Component's own graph producer implements, not just Qwen) the
/// real graph-production authority for both `prepare_generation` and
/// `E2eRuntimeModelExecutionEngine::execute_generation_step` (Tachyon
/// integration audit MAG-01/MAG-02, #72/#73) -- see
/// `loaded_inference_component_load_runs_a_real_second_architecture_end_to_end`
/// in `inference-components` for the proof that a real, independently-
/// compiled non-Qwen Component drives this exact type correctly end to end,
/// through `LoadedInferenceComponent::load` rather than only this crate's
/// own lower-level entry points.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct ProductionLoadedModel {
    pub(super) fixture: E2eFixture,
    pub(super) runtime: Runtime,
    pub(super) instance: ModelInstanceId,
    pub(super) provider_binding: ProviderBinding,
    pub(super) provider_supports_multi_step_decode: bool,
    pub(super) materialization_count: usize,
    /// `Some(digest)` when this instance was loaded against a caller-
    /// registered Component (`register_inference_component_artifact`,
    /// `wire-generic-inference-component-runtime`) instead of the CLI's
    /// single built-in `"qwen-test"` singleton -- threaded into both
    /// `prepare_generation` (plan production) and this instance's
    /// `E2eRuntimeModelExecutionEngine` (dispatch-time production), which
    /// must stay in lockstep: a plan's `graph_fingerprint` only matches the
    /// graph actually dispatched if both steps built it from the exact same
    /// Component. `None` preserves the pre-existing hardcoded-singleton
    /// behavior exactly, unchanged.
    pub(super) component_digest: Option<ComponentDigest>,
    /// Shared with this instance's execution engine.
    pub(super) graph_cache: ComponentGraphCache,
    /// Shared with this instance's execution engine.
    pub(super) step_replay: StepReplay,
    /// The policy of every step this instance samples.
    pub(super) sampling_policy: SamplingPolicy,
    /// Pooled in-place KV stores of bucketed prefills, shared with the
    /// engine (`replay-bucketed-prefill`).
    pub(super) kv_pool: KvStorePool,
    /// What the Component's `expert-priors` export returned, asked once when
    /// the instance was loaded and checked against its `model-config`
    /// (`serve-expert-popularity-from-components`). Advisory: no request,
    /// step or Device asks again, and a Provider that ignores it computes the
    /// same tokens.
    pub(super) expert_ranking: ExpertRankingOutcome,
    /// What became of that ranking at the instance's Provider, offered once
    /// when the instance was loaded.
    pub(super) expert_ranking_handoff: ExpertRankingHandoff,
    /// The concrete engine this instance's Runtime executes through, kept
    /// beside it so the step API (`session_steps`) can reach the engine's
    /// own KV state. Shares every map with the registered executor.
    pub(super) execution_engine: E2eRuntimeModelExecutionEngine,
    /// Prefixes registered for reuse under a sharing scope
    /// (`reuse-compatible-prefixes-in-batches`), with the reuse counters.
    pub(super) prefix_store: PrefixStore,
}

/// `enforce-local-multigpu-and-expert-placement` tensor parallelism: with
/// `MAGNETAR_MULTI_GPU=tensor` and a Provider exposing several Devices,
/// the Runtime builds the Model Component's graphs, derives from the parallel
/// semantics it declared which weights are split
/// ([`crate::tensor_parallel::TensorParallelPlan`]) and hands the plan to the
/// Provider before any weight is written. `false` when no plan applies
/// (the layer placement then decides).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn apply_production_tensor_parallel(
    provider: &dyn Provider,
    fixture: &E2eFixture,
    component_digest: Option<&ComponentDigest>,
) -> Result<bool, InferenceApiError> {
    if std::env::var("MAGNETAR_MULTI_GPU").as_deref() != Ok("tensor") {
        return Ok(false);
    }
    let devices: Vec<_> = provider
        .devices()
        .iter()
        .map(|device| device.metadata().id.clone())
        .collect();
    let (Some(digest), Some(config), true) = (
        component_digest,
        fixture.manifest.architecture_config.as_ref(),
        devices.len() > 1,
    ) else {
        return Ok(false);
    };
    let failed = |reason: String| InferenceApiError::ModelLoadingFailed { reason };
    let (graphs, _definition, _instance) =
        build_first_native_graphs_from_named_component_for_artifact(
            digest,
            config,
            &fixture.manifest.tensors,
            &fixture.identity,
            2,
        )
        .map_err(|error| failed(format!("tensor parallelism: {error}")))?;
    let plan = crate::tensor_parallel::TensorParallelPlan::from_graphs(
        [&graphs.prefill, &graphs.decode],
        devices,
    )
    .map_err(|error| failed(format!("tensor parallelism: {error}")))?;
    if !plan.splits() {
        return Ok(false);
    }
    provider
        .execution_api()
        .ok_or_else(|| failed("a multi-Device Provider exposes no execution API".into()))?
        .apply_tensor_parallel(&plan)
        .map_err(|error| failed(format!("tensor parallelism: {error}")))?;
    Ok(true)
}

/// The share of a Device's memory a layer placement may fill with weights:
/// the rest holds activations, KV history and Kernel workspace.
pub(super) const LAYER_PLACEMENT_WEIGHT_SHARE: (u64, u64) = (85, 100);

/// What [`apply_production_layer_placement`] places: each weight's
/// resident bytes by layer, every layer reusing an earlier layer's K/V
/// (`per-layer-kv-geometry`) kept on that layer's Device. The tensors in
/// `mapped_tables` (the experts a Provider reads from tables, [`expert_tables`],
/// and the embedding tables read by row, [`row_addressed_tables`]: both stay in
/// the artifact) take no Device memory and are not counted.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn layer_placement_bytes(
    layer_count: u32,
    tensors: &[ModelTensorMetadata],
    layout: Option<&[crate::LayerSpec]>,
    mapped_tables: &std::collections::BTreeMap<String, u64>,
) -> crate::layer_placement::LayerWeightBytes {
    let mut bytes = crate::layer_placement::LayerWeightBytes::from_weights(
        layer_count,
        tensors
            .iter()
            .filter(|tensor| !mapped_tables.contains_key(&tensor.name))
            .map(|tensor| {
                // What each weight occupies on its Device, not its checkpoint
                // bytes: an F16 or a dequantized quantized weight is larger.
                (
                    tensor.name.as_str(),
                    crate::model_loading::resident_weight_bytes(tensor),
                )
            }),
    );
    if let Some(layout) = layout {
        bytes.keep_kv_sources_together(
            layout.iter().enumerate().filter_map(|(layer, spec)| {
                spec.kv_source_layer.map(|source| (layer as u32, source))
            }),
        );
    }
    bytes
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
/// Resolves the tuning values `provider` declares (`govern-provider-tuning-and-host-memory`, P4
/// and P8): the Runtime's configuration first, then each value's environment variable, then its
/// default. A value the resolution refuses, or a configured value for a Provider with no
/// execution API, stops the load with an error naming the value and its source; otherwise the
/// Provider gets what was resolved before its quota and its first weight. A Provider that
/// declares nothing, with nothing configured for it, is not called.
pub(super) fn apply_production_tuning(
    runtime: &Runtime,
    provider: &dyn Provider,
) -> Result<(), InferenceApiError> {
    let name = provider.metadata().name.clone();
    let configured = runtime
        .runtime_config()
        .tuning
        .provider_values
        .get(&name)
        .cloned()
        .unwrap_or_default();
    let Some(execution) = provider.execution_api() else {
        return match configured.keys().next() {
            None => Ok(()),
            Some(value) => Err(InferenceApiError::ModelLoadingFailed {
                reason: format!(
                    "tuning value '{value}' is configured for provider '{name}', which has no \
                     execution API to take it"
                ),
            }),
        };
    };
    let declarations = execution.tuning_declarations();
    if declarations.is_empty() && configured.is_empty() {
        return Ok(());
    }
    let tuning = magnetar_provider_api::ProviderTuning::resolve(
        &name,
        &declarations,
        &configured,
        &|variable| std::env::var(variable).ok(),
    )
    .map_err(|error| InferenceApiError::ModelLoadingFailed {
        reason: error.to_string(),
    })?;
    execution
        .apply_tuning(&tuning)
        .map_err(|error| InferenceApiError::ModelLoadingFailed {
            reason: error.to_string(),
        })
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
/// Hands `provider` its pinned host memory quota, computed by the Runtime's
/// tuning policy from the node bound and the Provider's Devices. With the
/// default policy the quota is unbounded and a Provider that pins nothing
/// ignores it.
pub(super) fn apply_production_host_memory_quota(
    runtime: &Runtime,
    provider: &dyn Provider,
) -> Result<(), InferenceApiError> {
    let config = runtime.runtime_config();
    let metadata = provider.metadata();
    let devices: Vec<_> = provider
        .devices()
        .iter()
        .map(|device| device.id().clone())
        .collect();
    let execution = provider.execution_api();
    // The floor each share must reach is the Provider's own signal, one page
    // by default (`min_device_host_memory_share_bytes`).
    let minimum_share = execution
        .as_ref()
        .map_or(crate::tuning_policy::MIN_DEVICE_SHARE_BYTES, |execution| {
            execution.min_device_host_memory_share_bytes()
        });
    let node_bound = production_node_pinned_bound(config)?;
    let quota = config
        .tuning
        .host_memory_quota_with_minimum(&metadata.name, node_bound, &devices, minimum_share)
        .map_err(|error| InferenceApiError::ModelLoadingFailed {
            reason: error.to_string(),
        })?;
    let Some(execution) = execution else {
        return Ok(());
    };
    execution.apply_host_memory_quota(&quota).map_err(|error| {
        InferenceApiError::ModelLoadingFailed {
            reason: error.to_string(),
        }
    })
}

/// The node bound the production quota is derived from. With no node share
/// declared it is `RuntimeConfig::memory.max_pinned_host_bytes`, as before. With
/// a share declared on the Runtime's tuning policy it is computed by
/// [`crate::tuning_policy::node_pinned_host_bound`] from the real host files;
/// no readable figure gives zero, which is unbounded.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn production_node_pinned_bound(config: &crate::RuntimeConfig) -> Result<u64, InferenceApiError> {
    if config.tuning.host_memory.node_share_percent.is_none() {
        return Ok(config.memory.max_pinned_host_bytes);
    }
    let bound = config
        .tuning
        .node_pinned_bound(&crate::tuning_policy::SystemHostMemoryFiles)
        .map_err(|error| InferenceApiError::ModelLoadingFailed {
            reason: error.to_string(),
        })?;
    Ok(bound.unwrap_or(0))
}

/// `enforce-local-multigpu-and-expert-placement` G05: when `provider`
/// exposes several Devices, the Runtime places the Model Instance's decoder
/// layers across them ([`crate::layer_placement::LayerPlacement::plan`],
/// policy from [`crate::layer_placement::LayerPlacementPolicy::from_env`], its
/// spread weighted by `MAGNETAR_LAYER_PLACEMENT_SHARES` when set)
/// and hands the plan to the Provider before any weight is written. A
/// single-Device Provider gets no plan. Returns the plan handed over.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn apply_production_layer_placement(
    provider: &dyn Provider,
    manifest: &ModelManifest,
) -> Result<Option<crate::layer_placement::LayerPlacement>, InferenceApiError> {
    use crate::layer_placement::{LayerPlacement, LayerPlacementPolicy};
    let devices: Vec<_> = provider
        .devices()
        .iter()
        .map(|device| {
            let metadata = device.metadata();
            let budget = metadata.memory_capacity / LAYER_PLACEMENT_WEIGHT_SHARE.1
                * LAYER_PLACEMENT_WEIGHT_SHARE.0;
            (metadata.id.clone(), budget)
        })
        .collect();
    if devices.len() < 2 {
        return Ok(None);
    }
    let Some(layer_count) = manifest
        .architecture_config
        .as_ref()
        .map(|config| config.num_hidden_layers)
    else {
        return Ok(None);
    };
    let failed = |reason: String| InferenceApiError::ModelLoadingFailed { reason };
    let execution = provider.execution_api().ok_or_else(|| {
        failed("a multi-Device Provider exposes no execution API to place layers on".into())
    })?;
    // What stays in the artifact is not placed (`support-qwen38-flash-next`,
    // D12): the experts a Provider reads from tables, and the n-gram tables
    // read by row on the host (28.8 GB for the real export).
    let mut mapped_tables = if execution.reads_expert_tables() {
        expert_tables(manifest.architecture_config.as_ref())
    } else {
        std::collections::BTreeMap::new()
    };
    mapped_tables.extend(
        row_addressed_tables(manifest.architecture_config.as_ref())
            .into_iter()
            // Mapping availability is not known at placement time. Keep
            // the geodesic token table in the budget in case it is staged.
            .filter(|name| name != "token_embedding")
            .map(|name| (name, 0)),
    );
    let bytes = layer_placement_bytes(
        layer_count,
        &manifest.tensors,
        manifest
            .architecture_config
            .as_ref()
            .and_then(|config| config.layer_layout.as_deref()),
        &mapped_tables,
    );
    let shares = LayerPlacementPolicy::shares_from_env(devices.len())
        .map_err(|error| failed(format!("layer placement: {error}")))?;
    let placement = LayerPlacement::plan_with_shares(
        &bytes,
        &devices,
        LayerPlacementPolicy::from_env(),
        shares.as_deref(),
    )
    .map_err(|error| failed(format!("layer placement: {error}")))?;
    execution
        .apply_layer_placement(&placement)
        .map_err(|error| failed(format!("layer placement: {error}")))?;
    Ok(Some(placement))
}

/// [`HeldWeightReport`] over the instance's stored weights. A weight with no
/// resource binding is not loaded, which is an error here, not a silent
/// "not reported"; a Provider that does not hold a bound weight answers
/// `None` for it, as before.
fn held_weight_report(
    storage: &crate::weight_storage::WeightStorageReport,
    bindings: &BTreeMap<String, TensorResourceId>,
    held: impl Fn(&TensorResourceId) -> Option<u64>,
) -> Result<crate::weight_storage::HeldWeightReport, InferenceApiError> {
    let mut resources = BTreeMap::new();
    for (name, _) in storage.iter() {
        let resource =
            bindings
                .get(name)
                .ok_or_else(|| InferenceApiError::ModelInstanceNotReady {
                    reason: format!(
                        "weight '{name}' has no resource binding in the loaded instance"
                    ),
                })?;
        resources.insert(name, resource);
    }
    Ok(crate::weight_storage::HeldWeightReport::new(
        storage,
        |name| held(resources.get(name)?),
    ))
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
    pub fn load(
        fixture: E2eFixture,
        payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
        trust_store: ModelTrustStore,
        provider: Arc<dyn Provider>,
    ) -> Result<Self, InferenceApiError> {
        Self::load_with_component(fixture, payload_source, trust_store, provider, None)
    }

    /// [`Self::load`], additionally accepting which registered Component
    /// (`register_inference_component_artifact`) this instance's graph
    /// production should use instead of the CLI's single built-in
    /// `"qwen-test"` singleton. `None` reproduces [`Self::load`]'s exact
    /// existing behavior; `Some(digest)` is threaded into both this
    /// instance (`prepare_generation`) and its `E2eRuntimeModelExecutionEngine`
    /// (`execute_generation_step`), which must stay in lockstep for a
    /// published plan's `graph_fingerprint` to match what dispatch actually
    /// builds.
    pub fn load_with_component(
        fixture: E2eFixture,
        payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
        trust_store: ModelTrustStore,
        provider: Arc<dyn Provider>,
        component_digest: Option<ComponentDigest>,
    ) -> Result<Self, InferenceApiError> {
        Self::load_with_options(
            fixture,
            payload_source,
            trust_store,
            provider,
            component_digest,
            ProductionLoadOptions::default(),
        )
    }

    /// [`Self::load_with_component`], with explicit [`ProductionLoadOptions`].
    /// The default options reproduce [`Self::load_with_component`] exactly.
    pub fn load_with_options(
        fixture: E2eFixture,
        payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
        trust_store: ModelTrustStore,
        provider: Arc<dyn Provider>,
        component_digest: Option<ComponentDigest>,
        options: ProductionLoadOptions,
    ) -> Result<Self, InferenceApiError> {
        // astorise/Magnetar#83 steps 6-7: the real Component-vs-family
        // compatibility gate. `None` (the pre-existing hardcoded-singleton
        // path) is unaffected -- there is no caller-registered manifest to
        // check against. `Some(digest)` looks up what that *specific*
        // registered Component itself declared at registration time
        // (`register_inference_component_artifact`, via `.magnetar-
        // component.yaml`'s `compatibility.architecture_families`) and
        // compares it against the real ingested Model Artifact's own
        // `fixture.manifest.architecture.family` -- mirroring
        // `ModelComponentIdentity::supports_architecture`'s exact
        // semantics (empty set means permissive) without constructing a
        // full identity for what is otherwise a one-shot boolean check.
        // Checked before building the Runtime below: rejecting a mismatch
        // here fails fast, instead of materializing weights and an
        // instance for a Component that was never going to be allowed to
        // execute them.
        if let Some(digest) = &component_digest {
            let registered = named_component_runtime(digest).map_err(|error| {
                InferenceApiError::ModelComponentUnavailable {
                    reason: error.to_string(),
                }
            })?;
            let declared = &registered.supported_architecture_families;
            if !declared.is_empty() && !declared.contains(&fixture.manifest.architecture.family) {
                return Err(InferenceApiError::ModelComponentUnavailable {
                    reason: ModelComponentError::ArchitectureUnsupported.to_string(),
                });
            }
            // astorise/Magnetar#75: the same gate one level down -- this
            // specific registered Component's own declared
            // `compatibility.artifact_formats` against the real ingested
            // Model Artifact's own declared `artifact_format`. Empty
            // declared set means permissive, exactly like
            // `supported_architecture_families` above.
            let declared_formats = &registered.supported_artifact_formats;
            if !declared_formats.is_empty()
                && !declared_formats.contains(fixture.manifest.artifact_format.as_str())
            {
                return Err(InferenceApiError::ModelComponentUnavailable {
                    reason: ModelComponentError::ArtifactFormatUnsupported.to_string(),
                });
            }
        }
        let provider_binding = ProviderBinding::new(provider.metadata().name.clone());
        let provider_supports_multi_step_decode = provider.supports_multi_step_decode();
        let graph_cache = ComponentGraphCache::default();
        let history_prefill = if provider_binding.as_str() == REFERENCE_CPU_PROVIDER_NAME
            && fixture.config.architecture.context_length > 0
        {
            match &component_digest {
                Some(digest) => registered_component_targets_history_prefill_contract(digest)
                    .map_err(|error| InferenceApiError::ModelComponentUnavailable {
                        reason: error.to_string(),
                    })?,
                None => false,
            }
        } else {
            false
        };
        graph_cache.set_history_prefill_contract(history_prefill);
        let extend_graph_export = match &component_digest {
            Some(digest) => registered_component_exports_extend_graph(digest),
            None => qwen_real_component_exports_extend_graph(),
        }
        .map_err(|error| InferenceApiError::ModelComponentUnavailable {
            reason: error.to_string(),
        })?;
        graph_cache.set_extend_graph_export(extend_graph_export);
        let step_replay = StepReplay::default();
        step_replay
            .set_prefill_enabled(std::env::var("MAGNETAR_PREFILL_REPLAY").as_deref() != Ok("0"));
        let kv_pool = KvStorePool::default();
        // A precision no store has stops the load, as a bad tuning value does.
        // One the Provider does not advertise falls back to f32 instead.
        if let Some(reason) = kv_pool.unreadable_precisions() {
            return Err(InferenceApiError::ModelLoadingFailed { reason });
        }
        let execution_engine = E2eRuntimeModelExecutionEngine {
            fixture: fixture.clone(),
            kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            pending_kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            model_bound_instance: Arc::new(Mutex::new(None)),
            component_digest: component_digest.clone(),
            forced_token: None,
            graph_cache: Some(graph_cache.clone()),
            copy_based_kv: false,
            step_replay: step_replay.clone(),
            kv_pool: kv_pool.clone(),
        };
        let mut runtime = Runtime::builder()
            .config(production_runtime_config())
            .register_provider(provider.clone())
            .model_execution_engine(std::sync::Arc::new(execution_engine.clone()))
            .trust_store(trust_store)
            .build()
            .map_err(|error| InferenceApiError::InferenceApiUnavailable {
                reason: error.to_string(),
            })?;
        register_prepared_kernels_for_provider(&mut runtime, &*provider).map_err(|error| {
            InferenceApiError::KernelUnavailable {
                reason: error.to_string(),
            }
        })?;
        let tensor_parallel =
            apply_production_tensor_parallel(&*provider, &fixture, component_digest.as_ref())?;
        // The pinned host memory quota is handed over before any placement
        // or allocation (`govern-provider-tuning-and-host-memory`, F8).
        apply_production_tuning(&runtime, &*provider)?;
        apply_production_host_memory_quota(&runtime, &*provider)?;
        let placement = if tensor_parallel {
            None
        } else {
            apply_production_layer_placement(&*provider, &fixture.manifest)?
        };
        graph_cache.set_tensor_parallel(tensor_parallel);
        graph_cache.set_layer_placement(placement);
        graph_cache.set_prefill_buckets(super::prefill_buckets::buckets_within_context(
            super::prefill_buckets::prefill_buckets_from_env(),
            fixture.config.architecture.context_length,
        ));
        // Warmup tracking must be on before the first instance exists: the
        // manager refuses to enable it later. Off by default, so the instance
        // and its cache scopes are unchanged unless the caller asked.
        if options.warmup_tracking {
            runtime
                .model_instances_mut()
                .enable_warmup_tracking(crate::ManualWarmupClock::new(0))
                .map_err(|error| InferenceApiError::ModelLoadingFailed {
                    reason: error.to_string(),
                })?;
        }
        let instance = load_production_model_instance_with_policy(
            &mut runtime,
            &fixture.manifest,
            payload_source,
            &provider_binding,
            &std::collections::BTreeSet::new(),
            if options.allow_dequantized_weights {
                ModelQuantizationPolicy::DequantizeAtLoad
            } else {
                ModelQuantizationPolicy::RejectUnsupported
            },
        )?;
        require_ready_first_native_instance(&runtime, &instance)?;
        // Asked once, now that the instance is ready. A ranking that cannot
        // be had or kept is dropped with its diagnostic and the instance runs
        // as if the export were absent.
        let expert_ranking = match &component_digest {
            Some(digest) => request_expert_ranking_from_named_component(
                digest,
                &architecture_config_from_first_native_model_config(&fixture.config),
            )
            .unwrap_or_else(|error| {
                ExpertRankingOutcome::Dropped(ExpertRankingRejection::InvocationFailed(
                    error.to_string(),
                ))
            }),
            None => ExpertRankingOutcome::NotServed,
        };
        // Offered once, here: the Provider has its host memory quota and holds
        // the weights, and no request has run yet.
        let expert_ranking_handoff = offer_expert_ranking(&expert_ranking, &*provider);
        // Task 4.1 (C09): the tuning policy's targeted disables choose between
        // the engine's two graph paths here. A disabled `fusion` keeps every
        // graph exactly as its Component built it (the Reference path) and
        // retains the operator's reason on the cache; the default policy
        // disables nothing, so the fused path is what it was before. A disable
        // that names no known optimization or declares no reason stops the
        // load, as a bad tuning value does.
        crate::tuning_policy::validate_disabled_optimizations(
            &runtime.runtime_config().tuning.disabled_optimizations,
        )
        .map_err(|error| InferenceApiError::ModelLoadingFailed {
            reason: format!("{error:?}"),
        })?;
        graph_cache.set_fusion_provider_under_policy(
            &runtime.runtime_config().tuning,
            Some(provider_binding.clone()),
        );
        // Copy-history chunking is experimental and starts disabled. A
        // caller must opt in explicitly via `set_prefill_chunk`. Existing
        // in-place paths retain their configured default.
        if !in_place_kv_supported(&runtime, &provider_binding) {
            graph_cache.set_prefill_buckets(Vec::new());
        } else if !graph_cache.supports_history_prefill() {
            graph_cache.set_prefill_chunk(super::prefill_chunks::prefill_chunk_from_env());
        }
        Ok(Self {
            fixture,
            runtime,
            instance,
            provider_binding,
            provider_supports_multi_step_decode,
            materialization_count: 1,
            component_digest,
            graph_cache,
            step_replay,
            sampling_policy: SamplingPolicy {
                allow_provider_assisted: std::env::var("MAGNETAR_DEVICE_SELECTION").as_deref()
                    != Ok("0"),
                ..SamplingPolicy::default()
            },
            kv_pool,
            expert_ranking,
            expert_ranking_handoff,
            execution_engine,
            prefix_store: PrefixStore::default(),
        })
    }

    /// The expert ranking the Model Component served for this instance, if
    /// any (asked once at load, never per request).
    pub fn expert_ranking(&self) -> &ExpertRankingOutcome {
        &self.expert_ranking
    }

    /// What became of that ranking at this instance's Provider (offered once at
    /// load, never per request).
    pub fn expert_ranking_handoff(&self) -> &ExpertRankingHandoff {
        &self.expert_ranking_handoff
    }

    pub fn model_instance_id(&self) -> &ModelInstanceId {
        &self.instance
    }

    pub fn materialization_count(&self) -> usize {
        self.materialization_count
    }

    /// Whether this instance runs split across Devices by tensor
    /// parallelism (`MAGNETAR_MULTI_GPU=tensor` with a plan that splits).
    pub fn tensor_parallel(&self) -> bool {
        self.graph_cache.tensor_parallel()
    }

    /// [`Runtime::deliver_kernel`] on this instance's Runtime. Delivery is
    /// allowed by its `RuntimeConfig` alone (`set_production_runtime_config`).
    pub fn deliver_kernel(
        &mut self,
        request: &crate::KernelDeliveryRequest<'_>,
        clock: &mut dyn FnMut() -> u64,
    ) -> Result<crate::DeliveredKernel, crate::KernelDeliveryError> {
        let delivered = self.runtime.deliver_kernel(request, clock);
        self.release_unused_kernels();
        delivered
    }

    /// [`Runtime::swap_kernel_pin`] on this instance's Runtime.
    pub fn swap_kernel_pin(
        &mut self,
        operator: &crate::OperatorId,
        bundle: Option<&crate::kernel_artifact_source::KernelBundleIdentity>,
        reason: &str,
    ) -> Result<Option<crate::kernel_artifact_source::KernelBundleIdentity>, crate::KernelSwapError>
    {
        let previous = self.runtime.swap_kernel_pin(operator, bundle, reason);
        self.release_unused_kernels();
        previous
    }

    /// [`Runtime::revoke_delivered_kernels`] on this instance's Runtime.
    pub fn revoke_delivered_kernels(
        &mut self,
        trust: &crate::kernel_execution_trust::KernelTrustStore,
    ) -> Vec<crate::KernelRevocation> {
        let revocations = self.runtime.revoke_delivered_kernels(trust);
        self.release_unused_kernels();
        revocations
    }

    /// Turns graph fusion (`graph_fusion`) on or off for later requests. On
    /// by default; it only fuses what this instance's Provider advertises. A
    /// tuning-policy disable of `fusion` (task 4.1, C09), validated when the
    /// instance was loaded, wins over this toggle.
    pub fn set_graph_fusion(&mut self, enabled: bool) {
        self.graph_cache.set_fusion_provider_under_policy(
            &self.runtime.runtime_config().tuning,
            enabled.then(|| self.provider_binding.clone()),
        );
    }

    /// Sets the prompt buckets of later prefills (`replay-bucketed-prefill`):
    /// a prompt runs its bucket's prefill graph, right-padded. Empty runs
    /// every prefill at the prompt's exact length. Defaults to
    /// `MAGNETAR_PREFILL_BUCKETS` (16, 32, 64, 128 when unset), or none with
    /// `MAGNETAR_PREFILL_REPLAY=0`.
    /// Buckets longer than the model's context length are dropped.
    pub fn set_prefill_buckets(&mut self, buckets: Vec<u64>) {
        if !in_place_kv_supported(&self.runtime, &self.provider_binding) {
            self.graph_cache.set_prefill_buckets(Vec::new());
            return;
        }
        self.graph_cache
            .set_prefill_buckets(super::prefill_buckets::buckets_within_context(
                buckets,
                self.fixture.config.architecture.context_length,
            ));
    }

    /// Turns bucketed prefill replay (`replay-bucketed-prefill`) on or off
    /// for later requests: prompt buckets, pooled KV stores for bucketed
    /// requests, and prefill capture and replay together. On by default
    /// where the Provider supports step capture; off with
    /// `MAGNETAR_PREFILL_REPLAY=0`. Off, every prefill runs at its prompt's
    /// exact length, per node.
    pub fn set_prefill_replay(&mut self, enabled: bool) {
        self.step_replay.set_prefill_enabled(enabled);
        self.set_prefill_buckets(if enabled {
            super::prefill_buckets::parse_prefill_buckets(
                std::env::var("MAGNETAR_PREFILL_BUCKETS").ok().as_deref(),
            )
        } else {
            Vec::new()
        });
    }

    /// Sets the chunk length of later prefills (`chunk-long-prefills`): a
    /// longer prompt runs in passes of this many rows, each continuing the
    /// KV history the passes before it wrote, so a pass's activations are
    /// bounded by the chunk instead of the prompt. `0` runs every prompt in
    /// one pass. For in-place history, defaults to `MAGNETAR_PREFILL_CHUNK`
    /// (2048 when unset). Copy-history Components targeting 1.19 can also
    /// use unpadded chunks on the Reference CPU Provider, but start disabled
    /// until this method explicitly sets a nonzero length. Other Providers
    /// without in-place KV, or tensor parallelism, run every prompt in one
    /// pass, as does a model whose prefill cannot continue a history (an
    /// attention reading K or V other than its KV history's), from its first
    /// long prompt on.
    pub fn set_prefill_chunk(&mut self, chunk: u64) {
        let chunk = if in_place_kv_supported(&self.runtime, &self.provider_binding)
            || self.graph_cache.supports_history_prefill()
        {
            chunk
        } else {
            0
        };
        self.graph_cache.set_prefill_chunk(chunk);
    }

    /// The chunk length of later prefills, `0` when every prompt runs in
    /// one pass (`chunk-long-prefills`).
    pub fn prefill_chunk(&self) -> u64 {
        self.graph_cache.prefill_chunk()
    }

    /// Bytes the pooled KV store sets hold, free or in use
    /// (`replay-bucketed-prefill`).
    pub fn kv_pool_bytes(&self) -> u64 {
        self.kv_pool.held_bytes()
    }

    /// Turns decode-step capture and replay (`capture-and-replay-cuda-graphs`)
    /// on or off for later steps. On by default; it only applies where this
    /// instance's Provider supports step capture.
    pub fn set_step_replay(&mut self, enabled: bool) {
        self.step_replay.set_enabled(enabled);
    }

    /// Whether the Provider may select a step's token, or the candidates it
    /// is drawn from, where the logits are (`keep-sampling-on-device`), for
    /// later requests. On by default, off with `MAGNETAR_DEVICE_SELECTION=0`;
    /// the tokens are the same either way.
    pub fn set_device_selection(&mut self, enabled: bool) {
        self.sampling_policy.allow_provider_assisted = enabled;
    }

    /// Turns decode programs (`compile-decode-programs-at-load`) on or off
    /// for later steps. On by default unless `MAGNETAR_DECODE_PROGRAM=0`; a
    /// request whose steps cannot be a program's runs every step per node.
    pub fn set_decode_program(&mut self, enabled: bool) {
        self.step_replay.set_program_enabled(enabled);
    }

    /// The form every weight was stored in: kept packed, or dequantized to
    /// `f32` and why (`execute-direct-quantized-weights`).
    pub fn weight_storage(&self) -> Option<&crate::weight_storage::WeightStorageReport> {
        let instance = self.runtime.model_instance(&self.instance).ok()?;
        Some(instance.weight_storage())
    }

    /// How many rewrites of this model's graphs the graph gate has checked
    /// and refused. Graphs are built at generation, so both are `0` before
    /// the first request.
    pub fn graph_rewrite_stats(&self) -> super::engine::GraphRewriteStats {
        self.graph_cache.rewrite_stats()
    }

    /// What the Provider holds of every weight now, beside the bytes accounted
    /// for it. Asked at each call: the form can change after the load.
    pub fn held_weights(
        &self,
    ) -> Result<crate::weight_storage::HeldWeightReport, InferenceApiError> {
        let instance = self.runtime.model_instance(&self.instance)?;
        let execution = resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)?;
        held_weight_report(
            instance.weight_storage(),
            &instance.definition.resource_bindings.weights,
            |resource| execution.stored_weight_bytes(resource),
        )
    }

    /// What the decode programs did since this model was loaded.
    pub fn decode_program_stats(&self) -> super::engine::DecodeProgramStats {
        self.step_replay.program_stats()
    }

    /// What the Device selections and the full-logit host read-backs did
    /// since this model was loaded or the counters were last reset
    /// (`keep-sampling-on-device`): every step either settled its token or
    /// its candidates on the Device or read its logits row back to the host.
    pub fn device_selection_stats(&self) -> crate::sampling::DeviceSelectionStats {
        self.step_replay.device_selection_stats()
    }

    /// Zeroes the Device-selection and read-back counters, so a measurement
    /// started now reports only what it does.
    pub fn reset_device_selection_stats(&self) {
        self.step_replay.reset_device_selection_stats();
    }

    /// Asks for KV stores in `precisions` instead of what
    /// `MAGNETAR_KV_PRECISION` names (`turboquant-kv-history`). Takes
    /// effect at the next prefill that creates stores, before any
    /// resolution.
    pub fn request_kv_precisions(&mut self, precisions: KvPrecisions) {
        self.kv_pool.request_precisions(precisions);
    }

    /// The bytes one token of KV history takes on this model, in the
    /// precisions its stores use (f32 until a prefill resolved them;
    /// `turboquant-kv-history`).
    pub fn kv_bytes_per_token(&self) -> u64 {
        let precisions = self
            .kv_pool
            .precision_resolution()
            .map(|resolution| resolution.resolved)
            .unwrap_or_default();
        kv_bytes_per_token(&self.fixture.config, precisions)
    }

    /// The tokens of KV history that fit `budget_bytes` at this model's
    /// stored size per token (`quantize-kv-history` 1.4): the longest context
    /// a KV budget admits in the precisions the stores use. `None` when a
    /// token takes no KV bytes.
    pub fn kv_context_tokens_within(&self, budget_bytes: u64) -> Option<u64> {
        match self.kv_bytes_per_token() {
            0 => None,
            bytes_per_token => Some(budget_bytes / bytes_per_token),
        }
    }

    /// The precisions this model's KV stores use and why a requested one
    /// was not used, once a prefill resolved them.
    pub fn kv_precision_resolution(&self) -> Option<KvPrecisionResolution> {
        self.kv_pool.precision_resolution()
    }

    /// Starts attributing every later generation step's host time to its
    /// phases (A06). Off by default.
    pub fn enable_phase_attribution(&mut self) {
        self.runtime.phase_ledger_mut().enable();
    }

    /// Stops attribution and forgets anything not yet taken.
    pub fn disable_phase_attribution(&mut self) {
        self.runtime.phase_ledger_mut().disable();
    }

    /// Drains the steps attributed since the last call.
    pub fn take_phase_attribution(&mut self) -> PhaseAttributionReport {
        self.runtime.phase_ledger_mut().take_report()
    }

    pub fn generate(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        let generation = self.generate_request(request, chat_formatter);
        // The request's plans are gone, however it ended.
        self.release_unused_kernels();
        generation
    }

    fn generate_request(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        if request.parameters.uses_step_path() {
            if let Some(refusal) = crate::output_constraints::step_path_refusal(&request.parameters)
            {
                return Err(refusal);
            }
            return self.generate_by_steps(request, chat_formatter, &mut |_| {
                std::ops::ControlFlow::Continue(())
            });
        }
        let mut prepared = self.prepare_generation(request, chat_formatter)?;
        let mut execution_plans = RuntimeGenerationExecutionPlans {
            prefill: &mut prepared.prepared_plans.prefill,
            decode: &mut prepared.prepared_plans.decode,
        };
        let deadline_started_at = std::time::Instant::now();
        let max_generation_duration = prepared
            .max_generation_millis
            .map(std::time::Duration::from_millis);
        let generation_result = run_generation_loop_with_execution_plans(
            &mut self.runtime,
            &prepared.generation_request,
            self.sampling_policy.clone(),
            CacheUsageSummary::default(),
            |_generated_so_far| {
                max_generation_duration
                    .is_some_and(|deadline| deadline_started_at.elapsed() >= deadline)
            },
            &mut prepared.observer,
            &mut execution_plans,
        );
        let generation_result = match generation_result {
            Ok(result) => result,
            Err(error) => {
                return Err(self.cleanup_failed_request(
                    &prepared.session,
                    Some(&prepared.generation_request),
                    error,
                ));
            }
        };
        self.finish_generation(
            prepared.session,
            &prepared.generation_request,
            generation_result,
            prepared.observer,
        )
    }

    pub fn generate_streaming(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_event: &mut dyn FnMut(GenerationStreamEvent) -> std::ops::ControlFlow<()>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        self.generate_streaming_inner(request, chat_formatter, on_event, None)
    }

    /// [`Self::generate_streaming`], additionally handing each step's full
    /// next-token logits (host-visible, vocabulary-sized, pre-sampling) to
    /// `on_logits`, once per step and before that step's `Token` event
    /// (`qualify-real-checkpoint-performance` A02). Observation only: the
    /// logits, sampling and every event are exactly what
    /// [`Self::generate_streaming`] produces for the same request.
    pub fn generate_streaming_with_logits(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_event: &mut dyn FnMut(GenerationStreamEvent) -> std::ops::ControlFlow<()>,
        on_logits: &mut dyn FnMut(&[f32]),
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        self.generate_streaming_inner(request, chat_formatter, on_event, Some(on_logits))
    }

    pub(super) fn generate_streaming_inner(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_event: &mut dyn FnMut(GenerationStreamEvent) -> std::ops::ControlFlow<()>,
        on_logits: Option<LogitsObserver<'_>>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        let generation = self.stream_request(request, chat_formatter, on_event, on_logits);
        self.release_unused_kernels();
        generation
    }

    fn stream_request(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_event: &mut dyn FnMut(GenerationStreamEvent) -> std::ops::ControlFlow<()>,
        on_logits: Option<LogitsObserver<'_>>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        if request.parameters.uses_step_path() {
            if let Some(refusal) = crate::output_constraints::step_path_refusal(&request.parameters)
            {
                return Err(refusal);
            }
            if on_logits.is_some() {
                return Err(InferenceApiError::Unsupported {
                    reason: "per-step logits are not observable on the prefix-reuse and \
                             speculation path"
                        .into(),
                });
            }
            return self.generate_streaming_by_steps(request, chat_formatter, on_event);
        }
        let mut prepared = self.prepare_generation(request, chat_formatter)?;
        let prepared_tokenizer = self.fixture.tokenizer.clone();
        let mut generated_so_far: Vec<TokenId> = Vec::new();
        let mut previously_emitted_text = String::new();
        let mut on_token = |token_id: TokenId| -> std::ops::ControlFlow<()> {
            generated_so_far.push(token_id);
            let full_text = decode_tokens_streaming(
                &prepared_tokenizer,
                StreamingDecodeRequest::new(generated_so_far.clone()),
            )
            .map(|decoded| decoded.text)
            .ok();
            let text_delta = full_text.as_ref().and_then(|full_text| {
                full_text
                    .strip_prefix(previously_emitted_text.as_str())
                    .filter(|delta| !delta.is_empty())
                    .map(str::to_string)
            });
            if let Some(full_text) = full_text {
                previously_emitted_text = full_text;
            }
            on_event(GenerationStreamEvent::Token {
                token_id,
                text_delta,
            })
        };
        let mut execution_plans = RuntimeGenerationExecutionPlans {
            prefill: &mut prepared.prepared_plans.prefill,
            decode: &mut prepared.prepared_plans.decode,
        };
        let deadline_started_at = std::time::Instant::now();
        let max_generation_duration = prepared
            .max_generation_millis
            .map(std::time::Duration::from_millis);
        let should_cancel = |_generated_so_far: &[TokenId]| {
            max_generation_duration
                .is_some_and(|deadline| deadline_started_at.elapsed() >= deadline)
        };
        let generation_result = match on_logits {
            Some(on_logits) => {
                crate::inference_api::run_generation_loop_with_execution_plans_streaming_and_logits(
                    &mut self.runtime,
                    &prepared.generation_request,
                    self.sampling_policy.clone(),
                    CacheUsageSummary::default(),
                    should_cancel,
                    &mut prepared.observer,
                    &mut execution_plans,
                    &mut on_token,
                    on_logits,
                )
            }
            None => run_generation_loop_with_execution_plans_streaming(
                &mut self.runtime,
                &prepared.generation_request,
                self.sampling_policy.clone(),
                CacheUsageSummary::default(),
                should_cancel,
                &mut prepared.observer,
                &mut execution_plans,
                &mut on_token,
            ),
        };
        let generation_result = match generation_result {
            Ok(result) => result,
            Err(error) => {
                return Err(self.cleanup_failed_request(
                    &prepared.session,
                    Some(&prepared.generation_request),
                    error,
                ));
            }
        };
        let _ = on_event(GenerationStreamEvent::Finished {
            finish_reason: generation_result.output.finish_reason,
            usage: generation_result.output.usage.clone(),
        });
        self.finish_generation(
            prepared.session,
            &prepared.generation_request,
            generation_result,
            prepared.observer,
        )
    }

    pub fn unload(mut self) -> Result<(), InferenceApiError> {
        self.clear_registered_prefixes()?;
        unload_model_instance(
            &mut self.runtime,
            &self.instance,
            ModelInstanceUnloadPolicy::DrainActiveUse,
        )
        .map(|_| ())
    }

    pub(super) fn prepare_generation(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
    ) -> Result<PreparedResidentProductionGeneration, InferenceApiError> {
        let ProductionGenerationRequest {
            prompt,
            mut parameters,
            mut stop_conditions,
            max_new_tokens,
            max_generation_millis,
        } = request;
        crate::output_constraints::bind_vocabulary(&mut parameters, &self.fixture.tokenizer)?;
        let max_tokens = max_new_tokens.unwrap_or_else(|| {
            self.fixture
                .manifest
                .generation
                .as_ref()
                .and_then(|defaults| defaults.max_tokens)
                .unwrap_or(64) as usize
        });
        if max_tokens > 1 && !self.provider_supports_multi_step_decode {
            return Err(InferenceApiError::Unsupported {
                reason: format!(
                    "provider '{}' does not support multi-step decode, but this request needs {max_tokens} decode steps",
                    self.provider_binding.as_str()
                ),
            });
        }
        let session_request = SessionCreationRequest {
            model: GenerationModelReference::ModelInstance(self.instance.clone()),
            tokenizer: generation_tokenizer_reference(&self.fixture),
            generation_defaults: parameters.clone(),
            policy: SessionPolicy::default(),
            memory: SessionMemoryBudget::default(),
            allowed_capabilities: BTreeSet::new(),
            correlation_id: None,
            created_at_millis: 0,
        };
        self.runtime
            .phase_ledger_mut()
            .begin_step(StepKind::RequestPreparation);
        let clock = self.runtime.phase_ledger().clock();
        let session = match create_inference_session(&mut self.runtime, session_request) {
            Ok(session) => session,
            Err(error) => {
                self.runtime.phase_ledger_mut().end_step();
                return Err(error);
            }
        };
        self.runtime
            .phase_ledger_mut()
            .record(clock, StepPhase::SessionCreate);
        let result = (|| {
            let clock = self.runtime.phase_ledger().clock();
            let tokenized = tokenize_prompt_input(
                &self.fixture.tokenizer,
                prompt_tokenization_request(prompt),
                chat_formatter,
            )?;
            stop_conditions.prepared_stop_sequences = stop_conditions
                .stop_text_sequences
                .iter()
                .map(|text| self.fixture.tokenizer.resolve_stop_sequence(text))
                .collect::<Result<Vec<_>, _>>()
                .map_err(
                    |error: TokenizerError| InferenceApiError::TokenizationFailed {
                        reason: error.to_string(),
                    },
                )?;
            self.runtime
                .phase_ledger_mut()
                .record(clock, StepPhase::Tokenize);
            let observer = InferenceApiObserver::new();
            let prompt_token_count = tokenized.token_ids.len() as u64;
            // A bucketed prefill's graph and plan have its bucket's length
            // (`replay-bucketed-prefill`), as the engine's step expects.
            let clock = self.runtime.phase_ledger().clock();
            let (graph_length, component_graphs) = loop {
                let graph_length = self.graph_cache.prefill_graph_length(prompt_token_count);
                let component_graphs = match self.graph_cache.get(graph_length) {
                    Some(graphs) => graphs,
                    None => {
                        let graphs = Arc::new(
                            match &self.component_digest {
                                Some(digest) => {
                                    build_first_native_graphs_from_named_component_for_artifact(
                                        digest,
                                        &architecture_config_from_first_native_model_config(
                                            &self.fixture.config,
                                        ),
                                        &self.fixture.manifest.tensors,
                                        &self.fixture.identity,
                                        graph_length,
                                    )
                                }
                                .map(|(graphs, _definition, _instance)| graphs),
                                None => build_first_native_graphs_from_real_qwen_component(
                                    &self.fixture,
                                    graph_length,
                                )
                                .map(|(graphs, _definition, _instance)| graphs),
                            }
                            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                                reason: error.to_string(),
                            })
                            .map(|graphs| {
                                self.graph_cache
                                    .prepare(&self.runtime, graphs, graph_length)
                            })?,
                        );
                        self.graph_cache.insert(graph_length, Arc::clone(&graphs));
                        graphs
                    }
                };
                if component_graphs.history_input
                    && (graph_length != prompt_token_count
                        || self.graph_cache.is_prefill_bucket(graph_length))
                {
                    self.graph_cache.set_prefill_buckets(Vec::new());
                    self.graph_cache.set_prefill_chunk(0);
                    continue;
                }
                if component_graphs.history_input {
                    super::history_decode_planning::validate_history_graph_pair(
                        &component_graphs.prefill,
                        &component_graphs.decode,
                        prompt_token_count,
                    )?;
                }
                // A chunked prefill's later passes read the earlier passes' rows
                // through the KV history alone (`chunk-long-prefills`): a graph
                // whose attention reads K or V from elsewhere runs every prompt
                // in one pass.
                if graph_length < prompt_token_count
                    && !super::prefill_chunks::prefill_continues_history(&component_graphs.prefill)
                {
                    self.graph_cache.set_prefill_chunk(0);
                    continue;
                }
                // Padding rows are only invisible to KV history kept in place,
                // where attention reads the first `key_count` rows: a graph whose
                // KV edges have other readers runs at the prompt's exact length,
                // outside every bucket and the chunk.
                if (graph_length != prompt_token_count
                    || self.graph_cache.is_prefill_bucket(graph_length))
                    && !component_graphs
                        .prefill_memo
                        .kv_edges_feed_only_attention(&component_graphs.prefill)
                {
                    self.graph_cache.set_prefill_buckets(Vec::new());
                    self.graph_cache.set_prefill_chunk(0);
                    continue;
                }
                // Padding rows would advance recurrent state past the prompt.
                // A chunked prefill is safe when every pass is full: the
                // executor stages each pass's state for the next one. Keep
                // non-divisible prompts and padded buckets at exact length.
                let full_recurrent_chunks = graph_length > 0
                    && graph_length < prompt_token_count
                    && prompt_token_count.is_multiple_of(graph_length)
                    && super::prefill_chunks::recurrent_prefill_continues_history(
                        &component_graphs.prefill,
                    );
                if component_graphs.recurrent
                    && graph_length != prompt_token_count
                    && !full_recurrent_chunks
                {
                    self.graph_cache.set_prefill_buckets(Vec::new());
                    self.graph_cache.set_prefill_chunk(0);
                    continue;
                }
                break (graph_length, component_graphs);
            };
            self.runtime
                .phase_ledger_mut()
                .record(clock, StepPhase::GraphBuild);
            let clock = self.runtime.phase_ledger().clock();
            let prepared_plans = component_graphs
                .prepared_plans(
                    &self.runtime,
                    &self.instance,
                    graph_length,
                    &self.provider_binding,
                )
                .map_err(super::prepared_plans::plan_preparation_error)?;
            let generation_request = build_generation_request(
                GenerationRequestId::new("production-generation")?,
                Some(session.clone()),
                GenerationModelReference::ModelInstance(self.instance.clone()),
                generation_tokenizer_reference(&self.fixture),
                tokenized,
                max_tokens,
                parameters,
                stop_conditions,
                StreamingMode::TokenIds,
            );
            self.runtime
                .phase_ledger_mut()
                .record(clock, StepPhase::PlanPrepare);
            let clock = self.runtime.phase_ledger().clock();
            let generation_request = prepare_generation(&self.runtime, generation_request)?;
            self.runtime
                .phase_ledger_mut()
                .record(clock, StepPhase::RequestValidate);
            self.runtime.phase_ledger_mut().end_step();
            Ok(PreparedResidentProductionGeneration {
                session: session.clone(),
                generation_request,
                prepared_plans,
                observer,
                max_generation_millis,
            })
        })();
        match result {
            Ok(prepared) => Ok(prepared),
            Err(error) => Err(self.cleanup_failed_request(&session, None, error)),
        }
    }

    /// Retire request-owned state even when the generation loop returns early.
    /// Preserve the original error unless cleanup itself also fails.
    pub(super) fn cleanup_failed_request(
        &mut self,
        session: &InferenceSessionId,
        request: Option<&GenerationRequest>,
        original: InferenceApiError,
    ) -> InferenceApiError {
        self.runtime.phase_ledger_mut().end_step();
        let release = match (self.runtime.model_execution_engine().cloned(), request) {
            (Some(engine), Some(request)) => {
                engine.release_request_state(&mut self.runtime, request)
            }
            _ => Ok(()),
        };
        let close = close_inference_session(&mut self.runtime, session);
        let forget = if close.is_ok() {
            self.runtime
                .forget_closed_inference_session(session)
                .map_err(InferenceApiError::from)
        } else {
            Ok(())
        };
        match release
            .err()
            .or_else(|| close.err())
            .or_else(|| forget.err())
        {
            Some(cleanup) => InferenceApiError::GenerationFailed {
                reason: format!("generation failed: {original}; cleanup failed: {cleanup}"),
            },
            None => original,
        }
    }

    pub(super) fn finish_generation(
        &mut self,
        session: InferenceSessionId,
        request: &GenerationRequest,
        generation_result: GenerationResult,
        observer: InferenceApiObserver,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        // A resident instance outlives every request it serves: release
        // the engine's per-request KV state before the session closes, or
        // each request's final KV tensors stay in Provider storage
        // (`bound-memory-manager-bookkeeping`).
        if let Some(engine) = self.runtime.model_execution_engine().cloned() {
            engine.release_request_state(&mut self.runtime, request)?;
        }
        let decoded_text = decode_tokens_streaming(
            &self.fixture.tokenizer,
            StreamingDecodeRequest::new(generation_result.output.generated_token_ids.clone()),
        )
        .map(|decoded| decoded.text)
        .unwrap_or_else(|_| {
            let tokens = generation_result
                .output
                .generated_token_ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            format!("[generated token ids: {tokens}]")
        });
        let generation_result = generation_result.with_decoded_text(decoded_text);
        close_inference_session(&mut self.runtime, &session)?;
        self.runtime
            .forget_closed_inference_session(&session)
            .map_err(InferenceApiError::from)?;
        let text = generation_result.decoded_text.clone().ok_or_else(|| {
            InferenceApiError::GenerationFailed {
                reason: "production generation produced no decoded text".into(),
            }
        })?;
        Ok(FirstNativeFixtureGeneration {
            text,
            result: generation_result,
            observer,
        })
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct PreparedResidentProductionGeneration {
    pub(super) session: InferenceSessionId,
    pub(super) generation_request: GenerationRequest,
    pub(super) prepared_plans: FirstNativePreparedPlans,
    pub(super) observer: InferenceApiObserver,
    pub(super) max_generation_millis: Option<u64>,
}

/// An incrementally-delivered production generation event
/// (`stream-production-generation-events`): `Token` is delivered once per
/// produced token, in production order, carrying an incremental,
/// tokenizer-decoded text delta (`Tokenizer::streaming_decode`'s own
/// UTF-8-boundary-safe accumulation -- never a duplicated or truncated
/// character); `Finished` is delivered exactly once, after the last
/// `Token`, whether generation ended by a stop condition, the token
/// budget, or caller-requested cancellation.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug, PartialEq)]
pub enum GenerationStreamEvent {
    Token {
        token_id: TokenId,
        text_delta: Option<String>,
    },
    Finished {
        finish_reason: FinishReason,
        usage: GenerationUsage,
    },
}

/// [`run_production_qwen_generation_for_provider_with_request`], delivering
/// each produced token to `on_event` as it happens instead of only
/// returning a final result (`stream-production-generation-events`,
/// MAG-P1-2). `on_event` returning `std::ops::ControlFlow::Break(())`
/// requests that generation stop after the token just delivered; it stops
/// cleanly (the exact same `FinishReason::Cancelled` path and resource
/// cleanup any other generation completion uses), not with a hard error.
/// Also returns the same `Result<FirstNativeFixtureGeneration, _>` shape
/// every other production entry point returns, once generation finishes,
/// for a caller that wants the aggregate result in addition to (or
/// instead of processing) the live stream.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn run_production_qwen_generation_for_provider_streaming(
    fixture: E2eFixture,
    payload_source: &dyn crate::production_model_ingestion::ProductionArtifactPayloadSource,
    trust_store: ModelTrustStore,
    request: ProductionGenerationRequest,
    chat_formatter: Option<&dyn ChatTemplateFormatter>,
    provider: Arc<dyn Provider>,
    on_event: &mut dyn FnMut(GenerationStreamEvent) -> std::ops::ControlFlow<()>,
) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
    let mut prepared = prepare_production_generation(
        fixture,
        payload_source,
        trust_store,
        request,
        chat_formatter,
        provider,
    )?;

    // Not built on `Tokenizer::streaming_decode`/`StreamingDecodeState`:
    // the real production tokenizer (`loaders/huggingface`'s
    // `HuggingFaceTokenizer`, reached through `FixtureTokenizer`'s
    // delegate) does not implement genuine incremental decode -- its
    // `decode()` ignores `streaming_state` entirely and simply decodes
    // whatever token slice it is given, discovered via this change's own
    // multi-token streaming test producing "!chi!" (per-token decode,
    // losing the underlying BPE decoder's inter-token joining) instead of
    // the correct "! c hi !" (whole-sequence decode). Full-redecoding the
    // cumulative token list every step and diffing against the
    // previously emitted text is slower (`O(n)` work per step) but is
    // correct for any `Tokenizer` implementation, including one that
    // (like the real production tokenizer today) carries no genuine
    // incremental state at all.
    let prepared_tokenizer = prepared.fixture.tokenizer.clone();
    let mut generated_so_far: Vec<TokenId> = Vec::new();
    let mut previously_emitted_text = String::new();
    let mut on_token = |token_id: TokenId| -> std::ops::ControlFlow<()> {
        generated_so_far.push(token_id);
        let full_text = decode_tokens_streaming(
            &prepared_tokenizer,
            StreamingDecodeRequest::new(generated_so_far.clone()),
        )
        .map(|decoded| decoded.text)
        .ok();
        let text_delta = full_text.as_ref().and_then(|full_text| {
            full_text
                .strip_prefix(previously_emitted_text.as_str())
                .filter(|delta| !delta.is_empty())
                .map(str::to_string)
        });
        if let Some(full_text) = full_text {
            previously_emitted_text = full_text;
        }
        on_event(GenerationStreamEvent::Token {
            token_id,
            text_delta,
        })
    };

    let mut execution_plans = RuntimeGenerationExecutionPlans {
        prefill: &mut prepared.prepared_plans.prefill,
        decode: &mut prepared.prepared_plans.decode,
    };
    let generation_result = run_generation_loop_with_execution_plans_streaming(
        &mut prepared.runtime,
        &prepared.generation_request,
        SamplingPolicy::default(),
        CacheUsageSummary::default(),
        |_generated_so_far| false,
        &mut prepared.observer,
        &mut execution_plans,
        &mut on_token,
    )?;

    let _ = on_event(GenerationStreamEvent::Finished {
        finish_reason: generation_result.output.finish_reason,
        usage: generation_result.output.usage.clone(),
    });

    finish_production_generation(
        prepared.runtime,
        &prepared.fixture,
        &prepared.instance,
        &prepared.session,
        generation_result,
        prepared.observer,
    )
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn expect_single_string_invocation_result(
    result: &ComponentInvocationResult,
    operation: &str,
) -> Result<String, E2eConformanceError> {
    match result.values.as_slice() {
        [ComponentValue::String(value)] => Ok(value.clone()),
        values => Err(E2eConformanceError::GraphValidationFailed {
            reason: format!(
                "Model Component export '{operation}' returned {values:?}, expected a single string"
            ),
        }),
    }
}

#[cfg(test)]
mod tests;
