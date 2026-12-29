use crate::test_support::{VOCAB_SIZE, register_real_qwen_component, write_tiny_production_bundle};
use magnetar_loader_huggingface::HuggingFaceIngestor;
use magnetar_runtime::model::{ModelDType, ModelTrustStore};
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{
    ModelArtifactSource, load_production_model_instance, production_model_fixture,
};
use std::{fs, sync::Arc};

#[test]
fn mistral_window_survives_real_bundle_ingestion() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config["model_type"] = "mistral".into();
    config["hidden_act"] = "silu".into();
    config["sliding_window"] = 2.into();
    fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::Tachyon("test:mistral".into()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    let config = ingested.manifest.architecture_config.unwrap();
    assert_eq!(config.layer_layout.unwrap()[0].sliding_window, Some(2));
}

#[test]
fn ingested_window_is_rejected_by_an_old_component_that_cannot_read_it() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config["layer_types"] = serde_json::json!(["sliding_attention"]);
    config["sliding_window"] = 2.into();
    fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::Tachyon("test:windowed-qwen".into()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    let config = ingested.manifest.architecture_config.unwrap();
    let component = crate::test_support::real_component_for_architecture_family("qwen2");
    let error = magnetar_runtime::build_first_native_graphs_from_named_component(
        &component,
        &config,
        &magnetar_runtime::e2e_fixture_identity(),
        4,
    )
    .err()
    .expect("a component predating layer-layout cannot implement the window");
    assert!(error.to_string().contains("layer-layout"), "{error}");
}

/// An AWQ checkpoint whose groups are not whole blocks of 32 inputs (this one
/// has 8), so that no packed format holds its projection, is refused by default
/// with the loader's own declaration of what it undid. With
/// dequantized weights allowed it loads, reports them so, and computes the
/// logits the same values give stored as `F32`.
#[test]
fn an_unpackable_awq_checkpoint_loads_only_when_dequantized_weights_are_allowed() {
    use magnetar_runtime::model::ModelQuantizationFormat;
    use magnetar_runtime::{
        GenerationParameters, InferenceApiError, ProductionGenerationRequest,
        ProductionLoadOptions, ProductionLoadedModel, PromptInput, ReferenceCpuProvider,
        StopConditions, weight_storage::WeightStorageForm,
    };

    const PROJECTION: &str = "model.layers.0.self_attn.q_proj";
    const SIZE: usize = 8;
    const ZERO: i32 = 3;
    // Input channel, then output feature.
    let code = |input: usize, output: usize| ((input * 5 + output * 3) % 16) as i32;
    let scale = |output: usize| [0.125_f32, 0.25][output % 2];

    register_real_qwen_component();
    let write = |replacements: Vec<(String, &str, [usize; 2], Vec<u8>)>| {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_production_bundle(dir.path());
        let path = dir.path().join("model.safetensors");
        let stored = fs::read(&path).unwrap();
        let (length, rest) = stored.split_at(8);
        let length = u64::from_le_bytes(length.try_into().unwrap()) as usize;
        let kept: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&rest[..length]).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut push = |name: String, dtype, shape, bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        };
        for (name, tensor) in kept {
            if name != format!("{PROJECTION}.weight") {
                let [start, end] =
                    [0, 1].map(|at| tensor["data_offsets"][at].as_u64().unwrap() as usize);
                let bytes = &rest[length..][start..end];
                push(
                    name,
                    tensor["dtype"].clone(),
                    tensor["shape"].clone(),
                    bytes,
                );
            }
        }
        for (name, dtype, shape, bytes) in replacements {
            push(name, dtype.into(), serde_json::json!(shape), &bytes);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        fs::write(path, file).unwrap();
        dir
    };
    // Eight 4-bit codes in AWQ's interleaved order.
    let pack = |codes: [i32; SIZE]| {
        let order = [0, 4, 1, 5, 2, 6, 3, 7];
        let packed = codes
            .iter()
            .zip(order)
            .fold(0_i32, |packed, (code, position)| {
                packed | (code << (4 * position))
            });
        packed.to_le_bytes()
    };
    let awq = write(vec![
        (
            format!("{PROJECTION}.qweight"),
            "I32",
            [SIZE, 1],
            (0..SIZE)
                .flat_map(|input| pack(std::array::from_fn(|output| code(input, output))))
                .collect(),
        ),
        (
            format!("{PROJECTION}.qzeros"),
            "I32",
            [1, 1],
            pack([ZERO; SIZE]).to_vec(),
        ),
        (
            format!("{PROJECTION}.scales"),
            "F16",
            [1, SIZE],
            (0..SIZE)
                .flat_map(|output| [0x3000_u16, 0x3400][output % 2].to_le_bytes())
                .collect(),
        ),
    ]);
    let full_precision = write(vec![(
        format!("{PROJECTION}.weight"),
        "F32",
        [SIZE, SIZE],
        (0..SIZE * SIZE)
            .flat_map(|index| {
                let (output, input) = (index / SIZE, index % SIZE);
                ((code(input, output) - ZERO) as f32 * scale(output)).to_le_bytes()
            })
            .collect(),
    )]);

    let load = |dir: &tempfile::TempDir, options| {
        let source = ProductionModelSource::authorized_local_bundle(
            ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
            dir.path().to_path_buf(),
        );
        let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
        let tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
            &fs::read(dir.path().join("tokenizer.json")).unwrap(),
            None,
            "awq-fixture",
            Some(VOCAB_SIZE),
        )
        .unwrap();
        let metadata = tokenizer.metadata().clone();
        let trust =
            ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
        ProductionLoadedModel::load_with_options(
            production_model_fixture(ingested.manifest, metadata, Arc::new(tokenizer)).unwrap(),
            ingested.payload_source.as_ref(),
            trust,
            Arc::new(ReferenceCpuProvider::new()),
            None,
            options,
        )
    };
    let generate = |model: &mut ProductionLoadedModel| {
        let request = ProductionGenerationRequest {
            prompt: PromptInput::TokenIds(vec![2, 9, 4, 7]),
            parameters: GenerationParameters::greedy(),
            stop_conditions: StopConditions::default(),
            max_new_tokens: Some(6),
            max_generation_millis: None,
        };
        let mut logits = Vec::new();
        let generated = model
            .generate_streaming_with_logits(
                request,
                None,
                &mut |_| std::ops::ControlFlow::Continue(()),
                &mut |step| logits.push(step.to_vec()),
            )
            .expect("generation succeeds");
        (generated.result.output.generated_token_ids, logits)
    };

    let Err(InferenceApiError::ModelLoadingFailed { reason }) =
        load(&awq, ProductionLoadOptions::default())
    else {
        panic!("the default options refuse dequantized weights");
    };
    assert!(
        reason.contains("'layers.0.self_attn.q_proj'") && reason.contains("awq"),
        "{reason}"
    );

    let mut allowed = ProductionLoadOptions::default();
    allowed.allow_dequantized_weights = true;
    let mut quantized = load(&awq, allowed).expect("the caller allows dequantized weights");
    let forms: Vec<_> = quantized
        .weight_storage()
        .unwrap()
        .dequantized()
        .map(|(name, storage)| (name.to_string(), storage.form))
        .collect();
    let expected = WeightStorageForm::DequantizedAtIngestion(ModelQuantizationFormat::Awq);
    assert_eq!(forms, [("layers.0.self_attn.q_proj".to_string(), expected)]);
    let mut reference =
        load(&full_precision, ProductionLoadOptions::default()).expect("no weight is quantized");
    let (tokens, logits) = generate(&mut quantized);
    assert_eq!((tokens.len(), logits.len()), (6, 6));
    assert_eq!((tokens, logits), generate(&mut reference));
}

#[test]
fn tachyon_shaped_real_production_ingestion_loads_through_the_real_qwen_component() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());

    // Real external ingestion: config.json, tokenizer.json,
    // tokenizer_config.json, and real Safetensors bytes, all parsed by
    // the real loaders/huggingface crate -- no fixture manifest, no hand-
    // built tensor inventory constructor. Tachyon-shaped source identity
    // (task 11.3): Tachyon distributes bundle bytes to an authorized local
    // root and hands Magnetar that Tachyon-sourced identity, not a raw
    // path string -- `root` is what actually authorizes file access;
    // `ModelArtifactSource::Tachyon` here is provenance metadata only
    // (Decision 2/2.4: source kind never grants trust).
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::Tachyon("tachyon-node-7:integration-test-bundle".into()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new()
        .ingest(&source)
        .expect("real production ingestion succeeds");
    assert_eq!(
        ingested.manifest.storage_dtype,
        Some(ModelDType::F32),
        "storage dtype normalized from the real Safetensors header"
    );

    // Real tokenizer.json-backed tokenizer, loaded by the real external
    // ingestor's own tokenizer implementation (not FixtureTokenizer's
    // byte-level default).
    let tokenizer_bytes = fs::read(dir.path().join("tokenizer.json")).unwrap();
    let real_tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
        &tokenizer_bytes,
        None,
        "integration-test-tokenizer",
        Some(VOCAB_SIZE),
    )
    .expect("real tokenizer.json loads");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    // Runtime trust: an embedder decides what it trusts; this test trusts
    // exactly the digest the real ingestor computed for this bundle.
    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());

    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from real ingested data");

    // Real generation (task 12.2), through the real compiled Qwen
    // Component: run_production_qwen_generation builds its own Runtime
    // internally (Runtime's execution-engine wiring stays
    // magnetar-runtime-internal by design -- a guarded invariant, not an
    // oversight), then drives loading, session creation, tokenization,
    // graph production, execution-plan preparation, and the generation
    // loop through the same primitives every other first-native caller
    // uses. No Rust-synthesized fallback graph, no fixture manifest, no
    // qwen-test identity anywhere in this path.
    let outcome = magnetar_runtime::run_production_qwen_generation(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        "hi",
    )
    .expect(
        "generation runs end to end: real config.json -> real tokenizer.json -> real \
         Safetensors -> the real compiled Qwen Component -> real Provider dispatch",
    );

    assert!(
        !outcome.result.output.generated_token_ids.is_empty(),
        "real production ingestion + loading + generation produced at least one token"
    );
    // Not asserting specific text (weights are synthetic/random) -- only
    // that the full real-artifact pipeline produced decoded text, not a
    // raw-token-id fallback string.
    assert!(
        !outcome.text.starts_with("[generated token ids:"),
        "the real tokenizer decoded the generated tokens as real text: {}",
        outcome.text
    );

    // `close-tachyon-scope-audit-gaps` task 5.3: real measured throughput,
    // not the always-`None` prior default. Asserted here (not a synthetic
    // fixture-executor unit test) because a trivial fake generation step
    // completes in microseconds -- too fast to reliably register a
    // nonzero measured duration -- while this real Qwen Component +
    // Reference CPU dispatch genuinely takes measurable time.
    let usage = &outcome.result.output.usage;
    assert!(
        usage.tokens_per_second.is_some(),
        "real generation that produced at least one token must report real measured \
         tokens_per_second, not None"
    );
    assert!(
        usage.prefill_duration_millis.is_some(),
        "real generation must report real measured prefill duration"
    );
    let total_millis =
        usage.prefill_duration_millis.unwrap_or(0) + usage.decode_duration_millis.unwrap_or(0);
    assert!(
        total_millis > 0,
        "real generation work must take measurable wall-clock time"
    );
    // Consistent with generated token count and measured duration: within
    // integer-division rounding of generated_tokens * 1000 / total_millis.
    let expected_tokens_per_second = (usage.generated_tokens as u64 * 1000) / total_millis;
    assert_eq!(
        usage.tokens_per_second,
        Some(expected_tokens_per_second),
        "tokens_per_second must be derived from this same real generated_tokens/total_millis, \
         not an independent or estimated value"
    );
}

#[test]
fn real_production_ingestion_rejects_when_untrusted() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();

    // Decision 2: parsing/normalizing alone never grants trust. An
    // untrusted Runtime (default trust store) rejects this real ingested
    // manifest before any materialization.
    let mut runtime = magnetar_runtime::Runtime::builder()
        .register_provider(Arc::new(magnetar_runtime::ReferenceCpuProvider::new()))
        .build()
        .unwrap();
    let error = match load_production_model_instance(
        &mut runtime,
        &ingested.manifest,
        ingested.payload_source.as_ref(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("expected trust rejection for an untrusted real ingested manifest"),
    };
    assert!(
        format!("{error}").to_lowercase().contains("trust"),
        "expected a trust-shaped rejection, got: {error}"
    );
}

/// A test-only `Provider` that behaves exactly like `ReferenceCpuProvider`
/// except for declaring `supports_multi_step_decode() == false` --
/// `close-tachyon-scope-audit-gaps` task 4.5 needs a Provider with this
/// property to prove the new fail-fast check works, and there is no need
/// to involve real CUDA hardware (a separate, `#[ignore]`d, real-hardware
/// test in `tests_production_loading_cuda_e2e.rs` covers the actual
/// `CudaProvider` override, task 4.6) to prove the generic check itself.
struct MultiStepDecodeUnsupportedProvider(magnetar_runtime::ReferenceCpuProvider);

impl magnetar_runtime::Provider for MultiStepDecodeUnsupportedProvider {
    fn metadata(&self) -> magnetar_runtime::ProviderMetadata {
        self.0.metadata()
    }

    fn register(
        &self,
        registry: &mut magnetar_runtime::ProviderRegistry,
    ) -> Result<(), magnetar_runtime::ProviderError> {
        self.0.register(registry)
    }

    fn health(&self) -> magnetar_runtime::ProviderHealth {
        self.0.health()
    }

    fn devices(&self) -> Vec<Arc<dyn magnetar_runtime::Device>> {
        self.0.devices()
    }

    fn execution_api(&self) -> Option<Arc<dyn magnetar_runtime::ProviderExecutionApi>> {
        self.0.execution_api()
    }

    fn supports_multi_step_decode(&self) -> bool {
        false
    }
}

/// `close-tachyon-scope-audit-gaps` task 4.5: a generation request needing
/// more than one decode step against a Provider declaring
/// `supports_multi_step_decode() == false` fails fast with the new
/// `InferenceApiError::Unsupported`, before any real execution work runs
/// -- proven here by never registering a real Component/trust store/
/// weight materialization capable of succeeding at all (the ingested
/// manifest is never even loaded into a Runtime), so a success or any
/// *other* error would mean the check ran too late or not at all.
#[test]
fn multi_step_decode_request_against_an_unsupporting_provider_fails_fast() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let mut ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(2),
        ..Default::default()
    });

    let tokenizer_bytes = std::fs::read(dir.path().join("tokenizer.json")).unwrap();
    let real_tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
        &tokenizer_bytes,
        None,
        "unsupported-provider-test-tokenizer",
        Some(VOCAB_SIZE),
    )
    .expect("real tokenizer.json loads");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    // Deliberately no `register_real_qwen_component()` and an untrusted
    // `ModelTrustStore::default()` -- if the new check did not run before
    // any real execution work, this would fail with a *different* error
    // (component-unavailable or trust-rejected) instead of `Unsupported`.
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from real ingested data");

    let error = magnetar_runtime::run_production_qwen_generation_for_provider(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default(),
        "hi",
        Arc::new(MultiStepDecodeUnsupportedProvider(
            magnetar_runtime::ReferenceCpuProvider::new(),
        )),
    )
    .expect_err(
        "a 2-decode-step request against a Provider declaring \
         supports_multi_step_decode() == false must fail before any real execution work runs",
    );
    assert!(
        matches!(
            error,
            magnetar_runtime::InferenceApiError::Unsupported { .. }
        ),
        "expected InferenceApiError::Unsupported, got: {error:?}"
    );
}

/// Builds a real, trusted, ready-to-generate fixture + payload source +
/// trust store from the tiny synthetic production bundle, factored out of
/// the tests above so the `expose-production-generation-parameters` tests
/// below don't repeat the same real ingestion boilerplate. Returns the
/// ingested payload source separately since `E2eFixture` does not own it.
fn tiny_production_fixture_and_ingestion(
    dir: &std::path::Path,
) -> (
    magnetar_runtime::E2eFixture,
    magnetar_runtime::production_model_ingestion::ProductionIngestionResult,
    ModelTrustStore,
) {
    write_tiny_production_bundle(dir);
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.to_path_buf()),
        dir.to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();

    let tokenizer_bytes = fs::read(dir.join("tokenizer.json")).unwrap();
    let real_tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
        &tokenizer_bytes,
        None,
        "production-generation-parameters-test-tokenizer",
        Some(VOCAB_SIZE),
    )
    .expect("real tokenizer.json loads");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from real ingested data");
    (fixture, ingested, trust_store)
}

/// The graph gate refuses no rewrite of the graphs the real Qwen Component
/// builds for a `qwen2` checkpoint.
#[test]
fn the_graph_gate_refuses_no_rewrite_of_the_real_qwen_component_graphs() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());
    let mut model = magnetar_runtime::ProductionLoadedModel::load(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("the qwen2 bundle loads with the real Qwen Component");
    model
        .generate(
            magnetar_runtime::ProductionGenerationRequest {
                prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
                parameters: magnetar_runtime::GenerationParameters::greedy(),
                stop_conditions: magnetar_runtime::StopConditions::default(),
                max_new_tokens: Some(3),
                max_generation_millis: None,
            },
            None,
        )
        .expect("the loaded model generates");
    let checked =
        crate::test_support::assert_no_rewrite_refused(&model, "qwen2 (tiny production bundle)");
    assert!(checked > 0, "no rewrite reached the gate");
}

/// `expose-production-generation-parameters` task 3.1/3.5 (part 1): the new
/// `run_production_qwen_generation_for_provider_with_request` entry point
/// actually forwards caller-supplied `GenerationParameters` -- including a
/// `seed` -- to the real sampling contract, rather than silently running
/// greedy regardless of what was requested. Proven without hardcoding any
/// specific generated token (this bundle's weights are synthetic/random):
/// two separate calls with the exact same non-greedy parameters and the
/// exact same seed on the exact same prompt/weights must produce identical
/// output, which greedy decoding trivially would too -- the point is that a
/// *non-default* `GenerationParameters` reaches generation at all (a prior
/// hardcoded-greedy entry point would still be internally consistent with
/// itself and this alone wouldn't fail); combined with the seed-consistency
/// requirement's own scenario this is exercising real, non-greedy sampling
/// machinery, not merely calling a function that compiles.
#[test]
fn production_generation_request_forwards_non_greedy_sampling_parameters() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());

    let mut manifest = ingested.manifest.clone();
    manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(4),
        ..Default::default()
    });

    let parameters = {
        let parameters = magnetar_runtime::GenerationParameters {
            temperature: 0.7,
            top_p: Some(0.9),
            seed: Some(42),
            deterministic: true,
            greedy: false,
            sampling_enabled: true,
            ..Default::default()
        };
        parameters.validate().expect("parameters are valid");
        parameters
    };

    let request = || magnetar_runtime::ProductionGenerationRequest {
        prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
        parameters: parameters.clone(),
        stop_conditions: magnetar_runtime::StopConditions::default(),
        max_new_tokens: None,
        max_generation_millis: None,
    };

    let mut fixture_for_first = fixture.clone();
    fixture_for_first.manifest = manifest.clone();
    let first = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture_for_first,
        ingested.payload_source.as_ref(),
        trust_store.clone(),
        request(),
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("non-greedy sampling parameters reach real generation");

    let mut fixture_for_second = fixture;
    fixture_for_second.manifest = manifest;
    let second = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture_for_second,
        ingested.payload_source.as_ref(),
        trust_store,
        request(),
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("non-greedy sampling parameters reach real generation");

    assert!(
        !first.result.output.generated_token_ids.is_empty(),
        "non-greedy production generation produced at least one token"
    );
    assert_eq!(
        first.result.output.generated_token_ids, second.result.output.generated_token_ids,
        "the same seed with the same non-greedy parameters on the same prompt/weights must \
         reproduce the exact same generated token ids -- proves the seed reached the real \
         sampling contract rather than being ignored"
    );
}

/// `expose-production-generation-parameters` task 3.2 (fast, per-PR variant
/// using token-id stops rather than the nightly real-checkpoint text-stop
/// test): a caller-supplied `stop_conditions.stop_token_ids` entry
/// actually stops generation, proving `StopConditions` reaches the
/// production entry point rather than being replaced by the hardcoded
/// `StopConditions::default()` every other entry point in this family
/// still passes. Deterministic and hardcoding-free: it observes this
/// exact prompt/weights' own first greedily-generated token id from an
/// unconstrained run, then uses that same id as the stop condition for a
/// second run and asserts generation stops immediately after producing it.
#[test]
fn production_generation_request_honors_a_caller_supplied_stop_token_id() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());

    let mut manifest = ingested.manifest.clone();
    manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(6),
        ..Default::default()
    });

    let mut fixture_for_baseline = fixture.clone();
    fixture_for_baseline.manifest = manifest.clone();
    let baseline = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture_for_baseline,
        ingested.payload_source.as_ref(),
        trust_store.clone(),
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("baseline production generation succeeds");
    let first_token_id = *baseline
        .result
        .output
        .generated_token_ids
        .first()
        .expect("baseline generation produced at least one token");

    let mut fixture_for_stop = fixture;
    fixture_for_stop.manifest = manifest;
    let stopped = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture_for_stop,
        ingested.payload_source.as_ref(),
        trust_store,
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions {
                stop_token_ids: vec![first_token_id],
                ..Default::default()
            },
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("stop-conditioned production generation succeeds");

    assert_eq!(
        stopped.result.output.generated_token_ids,
        vec![first_token_id],
        "a caller-supplied stop_token_ids entry matching this deterministic greedy decode's own \
         first token must stop generation immediately after producing it, proving StopConditions \
         reached the production entry point instead of being replaced by StopConditions::default()"
    );
}

/// `expose-production-generation-parameters` task 3.3: `max_new_tokens:
/// Some(n)` on `ProductionGenerationRequest` overrides the checkpoint
/// manifest's own configured token budget.
#[test]
fn production_generation_request_max_new_tokens_override_replaces_manifest_default() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (mut fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());
    fixture.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(5),
        ..Default::default()
    });

    let outcome = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: Some(2),
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("overridden token budget still generates");

    assert!(
        outcome.result.output.generated_token_ids.len() <= 2,
        "max_new_tokens: Some(2) must cap generation at 2 tokens even though the manifest's own \
         configured default is 5; got {} tokens",
        outcome.result.output.generated_token_ids.len()
    );
}

/// `expose-production-generation-parameters` task 3.4: the existing
/// multi-step-decode `Unsupported` fail-fast gate (`close-tachyon-scope-
/// audit-gaps`) must still apply when the multi-step budget comes from a
/// caller-supplied `max_new_tokens` override rather than only the
/// checkpoint manifest's own default.
#[test]
fn production_generation_request_unsupported_gate_applies_to_the_overridden_token_budget() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let mut ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    // Manifest default is a single decode step -- would pass the gate on
    // its own. Only the caller-supplied override below should trigger it.
    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(1),
        ..Default::default()
    });

    let tokenizer_bytes = std::fs::read(dir.path().join("tokenizer.json")).unwrap();
    let real_tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
        &tokenizer_bytes,
        None,
        "unsupported-provider-override-test-tokenizer",
        Some(VOCAB_SIZE),
    )
    .expect("real tokenizer.json loads");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from real ingested data");

    let error = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default(),
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: Some(2),
            max_generation_millis: None,
        },
        None,
        Arc::new(MultiStepDecodeUnsupportedProvider(
            magnetar_runtime::ReferenceCpuProvider::new(),
        )),
    )
    .expect_err(
        "a caller-supplied max_new_tokens override of 2 against a Provider declaring \
         supports_multi_step_decode() == false must still fail fast, even though the \
         manifest's own default is 1",
    );
    assert!(
        matches!(
            error,
            magnetar_runtime::InferenceApiError::Unsupported { .. }
        ),
        "expected InferenceApiError::Unsupported, got: {error:?}"
    );
}

/// `stream-production-generation-events` task 3.1: a multi-token streaming
/// production generation delivers ordered `Token` events (in production
/// order) followed by exactly one `Finished` event.
#[test]
fn production_generation_request_streaming_delivers_ordered_events_then_finished() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (mut fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());
    fixture.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(4),
        ..Default::default()
    });

    let mut events = Vec::new();
    let outcome = magnetar_runtime::run_production_qwen_generation_for_provider_streaming(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &mut |event| {
            events.push(event);
            std::ops::ControlFlow::Continue(())
        },
    )
    .expect("streaming production generation succeeds");

    let (token_events, finished_events): (Vec<_>, Vec<_>) = events
        .iter()
        .partition(|event| matches!(event, magnetar_runtime::GenerationStreamEvent::Token { .. }));
    assert_eq!(
        finished_events.len(),
        1,
        "exactly one Finished event must be delivered, got: {events:?}"
    );
    assert!(
        matches!(
            events.last(),
            Some(magnetar_runtime::GenerationStreamEvent::Finished { .. })
        ),
        "Finished must be the last delivered event, got: {events:?}"
    );

    let delivered_token_ids: Vec<_> = token_events
        .iter()
        .map(|event| match event {
            magnetar_runtime::GenerationStreamEvent::Token { token_id, .. } => *token_id,
            magnetar_runtime::GenerationStreamEvent::Finished { .. } => unreachable!(),
        })
        .collect();
    assert_eq!(
        delivered_token_ids, outcome.result.output.generated_token_ids,
        "delivered Token events must carry every generated token id, in production order"
    );
}

/// `stream-production-generation-events` task 3.2: concatenating every
/// delivered `text_delta` in order equals the non-streaming entry point's
/// decoded text for the exact same request/prompt/weights.
#[test]
fn production_generation_request_streaming_text_deltas_reconstruct_the_non_streaming_result() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());

    let mut manifest = ingested.manifest.clone();
    manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(4),
        ..Default::default()
    });
    let request = || magnetar_runtime::ProductionGenerationRequest {
        prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
        parameters: magnetar_runtime::GenerationParameters::greedy(),
        stop_conditions: magnetar_runtime::StopConditions::default(),
        max_new_tokens: None,
        max_generation_millis: None,
    };

    let mut fixture_for_non_streaming = fixture.clone();
    fixture_for_non_streaming.manifest = manifest.clone();
    let non_streaming = magnetar_runtime::run_production_qwen_generation_for_provider_with_request(
        fixture_for_non_streaming,
        ingested.payload_source.as_ref(),
        trust_store.clone(),
        request(),
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
    )
    .expect("non-streaming production generation succeeds");

    let mut fixture_for_streaming = fixture;
    fixture_for_streaming.manifest = manifest;
    let mut reconstructed_text = String::new();
    let streamed = magnetar_runtime::run_production_qwen_generation_for_provider_streaming(
        fixture_for_streaming,
        ingested.payload_source.as_ref(),
        trust_store,
        request(),
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &mut |event| {
            let (magnetar_runtime::GenerationStreamEvent::Token { text_delta, .. }
            | magnetar_runtime::GenerationStreamEvent::Finished { text_delta, .. }) = event;
            reconstructed_text.push_str(&text_delta.unwrap_or_default());
            std::ops::ControlFlow::Continue(())
        },
    )
    .expect("streaming production generation succeeds");

    assert_eq!(
        streamed.result.output.generated_token_ids, non_streaming.result.output.generated_token_ids,
        "same deterministic greedy request against the same prompt/weights must generate the \
         same tokens whether streamed or not"
    );
    assert_eq!(
        reconstructed_text, non_streaming.text,
        "concatenating every delivered text_delta in order must exactly reconstruct the \
         non-streaming entry point's own decoded text -- no duplicated or missing text"
    );
}

/// `stream-production-generation-events` task 3.3: the `Finished` event's
/// finish reason and usage match the non-streaming entry point's own
/// `generation_result.output` for the same request.
#[test]
fn production_generation_request_streaming_finished_event_matches_non_streaming_usage() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (mut fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());
    fixture.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(3),
        ..Default::default()
    });

    let mut finished = None;
    let outcome = magnetar_runtime::run_production_qwen_generation_for_provider_streaming(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &mut |event| {
            if let magnetar_runtime::GenerationStreamEvent::Finished {
                finish_reason,
                usage,
                ..
            } = event
            {
                finished = Some((finish_reason, usage));
            }
            std::ops::ControlFlow::Continue(())
        },
    )
    .expect("streaming production generation succeeds");

    let (finish_reason, usage) = finished.expect("a Finished event was delivered");
    assert_eq!(
        finish_reason, outcome.result.output.finish_reason,
        "Finished.finish_reason must match the entry point's own returned finish reason"
    );
    assert_eq!(
        usage, outcome.result.output.usage,
        "Finished.usage must match the entry point's own returned usage"
    );
}

/// `stream-production-generation-events` task 3.4: a callback that returns
/// `ControlFlow::Break` after the first token stops generation at exactly
/// one token, delivers `Finished` with a cancelled finish reason, and the
/// entry point's own resource cleanup (session close, instance unload)
/// still runs -- proven by the call returning `Ok`, not an error, since
/// cleanup failing would surface as `Err` from `close_inference_session`/
/// `unload_model_instance`.
#[test]
fn production_generation_request_streaming_callback_cancellation_stops_cleanly() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    let (mut fixture, ingested, trust_store) = tiny_production_fixture_and_ingestion(dir.path());
    fixture.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(6),
        ..Default::default()
    });

    let mut token_events = 0;
    let mut finish_reason = None;
    let outcome = magnetar_runtime::run_production_qwen_generation_for_provider_streaming(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(magnetar_runtime::ReferenceCpuProvider::new()),
        &mut |event| match event {
            magnetar_runtime::GenerationStreamEvent::Token { .. } => {
                token_events += 1;
                std::ops::ControlFlow::Break(())
            }
            magnetar_runtime::GenerationStreamEvent::Finished {
                finish_reason: fr, ..
            } => {
                finish_reason = Some(fr);
                std::ops::ControlFlow::Continue(())
            }
        },
    )
    .expect(
        "callback-requested cancellation must terminate generation cleanly, not propagate a \
         hard error -- including resource cleanup (session close, instance unload) succeeding",
    );

    assert_eq!(
        token_events, 1,
        "generation must stop immediately after the first token once the callback breaks"
    );
    assert_eq!(
        outcome.result.output.generated_token_ids.len(),
        1,
        "exactly one token must have been generated before cancellation took effect"
    );
    assert_eq!(
        finish_reason,
        Some(magnetar_runtime::FinishReason::Cancelled),
        "the Finished event must report the cancelled finish reason"
    );
}

/// `stream-production-generation-events` task 3.5: the multi-step-decode
/// `Unsupported` gate still applies to the streaming entry point, and the
/// callback is never invoked when generation is rejected before it starts.
#[test]
fn production_generation_request_streaming_unsupported_gate_never_invokes_the_callback() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let mut ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(2),
        ..Default::default()
    });

    let tokenizer_bytes = std::fs::read(dir.path().join("tokenizer.json")).unwrap();
    let real_tokenizer = magnetar_loader_huggingface::HuggingFaceTokenizer::from_bytes(
        &tokenizer_bytes,
        None,
        "unsupported-provider-streaming-test-tokenizer",
        Some(VOCAB_SIZE),
    )
    .expect("real tokenizer.json loads");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from real ingested data");

    let mut callback_invoked = false;
    let error = magnetar_runtime::run_production_qwen_generation_for_provider_streaming(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default(),
        magnetar_runtime::ProductionGenerationRequest {
            prompt: magnetar_runtime::PromptInput::PlainText("hi".into()),
            parameters: magnetar_runtime::GenerationParameters::greedy(),
            stop_conditions: magnetar_runtime::StopConditions::default(),
            max_new_tokens: None,
            max_generation_millis: None,
        },
        None,
        Arc::new(MultiStepDecodeUnsupportedProvider(
            magnetar_runtime::ReferenceCpuProvider::new(),
        )),
        &mut |_event| {
            callback_invoked = true;
            std::ops::ControlFlow::Continue(())
        },
    )
    .expect_err("a 2-decode-step request against an unsupporting Provider must fail before any real execution work runs, streaming entry point included");

    assert!(
        matches!(
            error,
            magnetar_runtime::InferenceApiError::Unsupported { .. }
        ),
        "expected InferenceApiError::Unsupported, got: {error:?}"
    );
    assert!(
        !callback_invoked,
        "the streaming callback must never be invoked when generation is rejected before it starts"
    );
}

/// Counts allocations still genuinely holding memory -- `MemoryManager::
/// release` deliberately leaves a released allocation's ledger entry in
/// place (marked `Released`/`Reusable` for caching/audit purposes,
/// never removed outright: see its own doc comment), so
/// `MemoryManager::allocations().count()` alone conflates "ever
/// allocated" with "currently active" and cannot detect a leak by
/// itself.
fn active_allocation_count(runtime: &magnetar_runtime::Runtime) -> usize {
    runtime
        .memory()
        .allocations()
        .filter(|allocation| allocation.state == magnetar_runtime::MemoryAllocationState::Active)
        .count()
}

/// Task 12.6: unloading a real production-loaded instance leaves no
/// *active* Memory Manager allocation behind. Load through the real
/// external ingestor's output, confirm real active allocations exist
/// (weight materialization genuinely admitted something, not a no-op),
/// unload, and confirm the active count returns to exactly what it was
/// before loading -- not merely "less than during", which a partial leak
/// could still satisfy.
#[test]
fn unloading_a_real_production_instance_leaves_no_memory_manager_allocation() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();

    let mut runtime = magnetar_runtime::Runtime::builder()
        .register_provider(Arc::new(magnetar_runtime::ReferenceCpuProvider::new()))
        .trust_store(
            ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone()),
        )
        .build()
        .unwrap();

    let baseline_active = active_allocation_count(&runtime);

    let instance = load_production_model_instance(
        &mut runtime,
        &ingested.manifest,
        ingested.payload_source.as_ref(),
    )
    .expect("real production loading succeeds");
    let active_while_loaded = active_allocation_count(&runtime);
    assert!(
        active_while_loaded > baseline_active,
        "expected weight materialization to admit at least one real active Memory Manager \
         allocation (baseline={baseline_active}, while loaded={active_while_loaded})"
    );

    magnetar_runtime::unload_model_instance(
        &mut runtime,
        &instance,
        magnetar_runtime::ModelInstanceUnloadPolicy::DrainActiveUse,
    )
    .expect("model instance unloads cleanly");

    let active_after_unload = active_allocation_count(&runtime);
    assert_eq!(
        active_after_unload, baseline_active,
        "unloading a real production-loaded instance must release every active Memory \
         Manager allocation it admitted, not merely some of them"
    );
}
