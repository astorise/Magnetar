//! Unit tests for the parent module.
//!
//! Shared mock executors and fixtures live in `first_native_runtime/tests.rs`.

use super::super::tests::*;
use super::*;

#[test]
fn explicit_row_tables_reject_invalid_requests_before_reading() {
    struct NeverRead;
    impl crate::ProductionArtifactPayloadSource for NeverRead {
        fn read_payload(
            &self,
            _: &crate::ProductionPayloadRange,
        ) -> Result<Vec<u8>, crate::ProductionIngestionError> {
            panic!("invalid requests must not read payloads")
        }
        fn map_payload(
            &self,
            _: &crate::ProductionPayloadRange,
        ) -> Result<Option<Arc<dyn crate::MappedPayload>>, crate::ProductionIngestionError>
        {
            panic!("invalid requests must not map payloads")
        }
    }
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let check = |manifest: &ModelManifest, name: &str| {
        let mut runtime = build_runtime();
        assert!(
            load_production_model_instance_for_provider_with_row_tables(
                &mut runtime,
                manifest,
                &NeverRead,
                &provider,
                &BTreeSet::from([name.to_string()]),
            )
            .is_err()
        );
    };
    let mut manifest = crate::tests::manifest_with_tensors(vec![("weight", vec![2, 3])]);
    check(&manifest, "missing");
    manifest.tensors[0].shape = vec![6];
    check(&manifest, "weight");
    manifest.tensors[0].shape = vec![2, 3];
    manifest.tensors[0].storage_dtype = ModelDType::Q8;
    check(&manifest, "weight");
    manifest.tensors[0].storage_dtype = ModelDType::F32;
    manifest.tensors[0].layout = Some("unknown".into());
    check(&manifest, "weight");
    manifest.tensors[0].layout = None;
    manifest.tensors[0].name = "layers.0.moe.experts_up_proj".into();
    let config = ModelArchitectureConfig {
        num_hidden_layers: 1,
        mixture_of_experts: Some(MixtureOfExpertsConfig {
            experts: 2,
            experts_per_token: 1,
            expert_intermediate_size: 4,
            shared_expert_intermediate_size: None,
            normalize_top_k: false,
        }),
        ..Default::default()
    };
    manifest.architecture_config = Some(config);
    check(&manifest, "layers.0.moe.experts_up_proj");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_config_round_trips_explicit_nonrotary_layers() {
    let mut architecture =
        architecture_config_from_first_native_model_config(&e2e_fixture_config());
    architecture.rope_layers = Some(vec![false; architecture.num_hidden_layers as usize]);
    architecture.rope_theta = 0.0;
    let native = first_native_model_config_from_architecture_config(&architecture, 64, "olala");
    assert_eq!(
        native.architecture.position_encoding,
        crate::PositionEncodingKind::None
    );
    native
        .validate(&production_model_component_identity())
        .unwrap();
    let round_trip = architecture_config_from_first_native_model_config(&native);
    assert_eq!(round_trip.rope_layers, architecture.rope_layers);
    assert_eq!(round_trip.rope_theta, 0.0);

    architecture.rope_layers.as_mut().unwrap()[0] = true;
    let mixed = first_native_model_config_from_architecture_config(&architecture, 64, "olala");
    assert_eq!(
        mixed.architecture.position_encoding,
        crate::PositionEncodingKind::Rotary
    );
    assert!(
        mixed
            .validate(&production_model_component_identity())
            .is_err()
    );
    architecture.rope_layers = None;
    let unspecified =
        first_native_model_config_from_architecture_config(&architecture, 64, "olala");
    assert_eq!(
        unspecified.architecture.position_encoding,
        crate::PositionEncodingKind::Rotary
    );
    assert!(
        unspecified
            .validate(&production_model_component_identity())
            .is_err()
    );
}

/// `register_qwen_component_artifact` must be safe to call unconditionally,
/// every time a caller might need first-native generation, without the
/// caller tracking its own "have I registered yet" state (task 12.4's
/// design: `magnetar-cli` calls this before every `one_shot`/`ChatSession::
/// open`). Proves the second call is a genuine no-op, not a panic or an
/// error, regardless of whether the bytes differ from the first call's.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
/// A TurboQuant KV precision asked for a model whose heads are not a power
/// of two of at least 8 falls back to f32 stores, records why, and
/// generates exactly as with f32 stores (`turboquant-kv-history`).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn turboquant_kv_stores_fall_back_to_f32_for_unsupported_head_widths() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let generate = |precisions: Option<KvPrecisions>| {
        let mut model = ProductionLoadedModel::load(
            fixture.clone(),
            &payload_source,
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
            Arc::new(ReferenceCpuProvider::new()),
        )
        .expect("the model loads");
        if let Some(precisions) = precisions {
            model.request_kv_precisions(precisions);
        }
        let outcome = model
            .generate(
                ProductionGenerationRequest {
                    prompt: PromptInput::TokenIds(vec![5, 6, 7]),
                    parameters: GenerationParameters::greedy(),
                    stop_conditions: StopConditions::default(),
                    max_new_tokens: Some(3),
                    max_generation_millis: None,
                },
                None,
            )
            .expect("generation succeeds");
        (
            outcome.result.output.generated_token_ids,
            model.kv_precision_resolution(),
        )
    };
    let (f32_tokens, _) = generate(None);
    let (tq_tokens, resolution) = generate(Some(KvPrecisions::uniform(KvStorePrecision::Tq4)));
    let resolution = resolution.expect("the prefill resolved the precisions");
    assert_eq!(
        resolution.requested,
        KvPrecisions::uniform(KvStorePrecision::Tq4)
    );
    assert_eq!(resolution.resolved, KvPrecisions::default());
    assert_eq!(resolution.fallbacks.len(), 2, "{:?}", resolution.fallbacks);
    assert!(
        resolution
            .fallbacks
            .iter()
            .all(|reason| reason.contains("2 wide")),
        "{:?}",
        resolution.fallbacks
    );
    assert_eq!(tq_tokens, f32_tokens);
}

/// Two layers of two KV heads, 32 wide: every block precision's head width
/// (`quantize-kv-history`), unlike the 2-wide canonical fixture.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn wide_head_fixture_config() -> FirstNativeModelConfig {
    let architecture = first_native_architecture_metadata(64, 2, 2, 2, 32, 64, 258, 32);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    config
}

/// The bytes a 256-row pooled set of [`wide_head_fixture_config`] takes in
/// `precision`: 2 layers of K and V, 2 heads of 32 values each per row.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn wide_head_pool_set_bytes(precision: KvStorePrecision) -> u64 {
    let row = precision.stored_bytes(1, 64, 32).expect("whole heads");
    2 * 2 * 256 * row
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn load_wide_head_model() -> ProductionLoadedModel {
    let (fixture, payload_source) = production_shaped_fixture(wide_head_fixture_config());
    ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads")
}

/// A loaded model says how each of its weights is stored: the one Q8_0 matrix
/// of this artifact, which the Reference CPU declines, as dequantized, and
/// every other weight at full precision.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_loaded_model_says_how_each_weight_is_stored() {
    use crate::packed_weight::PackedWeightFormat;
    use crate::weight_storage::{DequantizedReason, WeightStorage, WeightStorageForm};

    let (mut fixture, mut payload_source) = production_shaped_fixture(wide_head_fixture_config());
    let matrix = fixture
        .manifest
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name.contains("up_proj") && tensor.shape == [64, 64])
        .expect("a 64 by 64 projection");
    let quantized = matrix.name.clone();
    // 128 blocks: a scale of 1.0, then 32 codes.
    let blocks = [&[0x00, 0x3C][..], &[3; 32]].concat().repeat(128);
    matrix.storage_dtype = ModelDType::Q8;
    matrix.size_bytes = Some(blocks.len() as u64);
    payload_source
        .bytes_by_name
        .insert(quantized.clone(), blocks);
    let expected: BTreeMap<_, _> = fixture
        .manifest
        .tensors
        .iter()
        .map(|tensor| {
            let form = if tensor.name == quantized {
                WeightStorageForm::Dequantized {
                    from: PackedWeightFormat::Q8_0,
                    reason: DequantizedReason::DeclinedByProvider,
                }
            } else {
                WeightStorageForm::FullPrecision
            };
            let bytes = 4 * tensor.shape.iter().product::<u64>();
            (tensor.name.as_str(), WeightStorage { form, bytes })
        })
        .collect();

    let model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads");
    let report = model.weight_storage().expect("the instance is loaded");
    assert_eq!(report.iter().collect::<BTreeMap<_, _>>(), expected);
    let dequantized: Vec<_> = report.dequantized().map(|(name, _)| name).collect();
    assert_eq!(dequantized, [quantized.as_str()]);

    // The Reference CPU holds four bytes a value, which is what is accounted.
    let held = model.held_weights().expect("the instance is loaded");
    assert_eq!(held.not_reported(), 0);
    assert_eq!(held.iter().count(), expected.len());
    for (name, weight) in held.iter() {
        assert_eq!(weight.held, Some(expected[name].bytes), "{name}");
        assert_eq!(weight.accounted, expected[name].bytes, "{name}");
    }
}

/// What the Provider holds is asked at each call: a weight it keeps in half
/// the accounted bytes shows so, and shows its full size once expanded.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn held_weights_follow_what_the_provider_holds_now() {
    let (fixture, payload_source) = production_shaped_fixture(wide_head_fixture_config());
    let executor = Arc::new(ReplayingExecutor::new());
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReplayingProvider {
            inner: ReferenceCpuProvider::new(),
            executor: executor.clone(),
        }),
    )
    .expect("the model loads");
    let count = fixture.manifest.tensors.len();

    let silent = model.held_weights().expect("the instance is loaded");
    assert_eq!(silent.not_reported(), count);
    assert_eq!(silent.held_bytes(), None);
    assert!(silent.iter().all(|(_, weight)| weight.held.is_none()));

    let matrices: BTreeSet<_> = fixture
        .manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.shape.len() == 2)
        .map(|tensor| tensor.name.as_str())
        .collect();
    assert!(!matrices.is_empty() && matrices.len() < count);
    let instance = model
        .runtime
        .model_instance(&model.instance)
        .expect("the instance is loaded");
    let resources = instance.definition.resource_bindings.weights.clone();
    *executor.compact_weights.lock().unwrap() = Some(
        matrices
            .iter()
            .map(|name| resources[*name].clone())
            .collect(),
    );
    let compact = model.held_weights().expect("the instance is loaded");
    for (name, weight) in compact.iter() {
        let divisor = if matrices.contains(name) { 2 } else { 1 };
        assert_eq!(weight.held, Some(weight.accounted / divisor), "{name}");
    }

    let expanded = *matrices.first().expect("a matrix");
    executor
        .compact_weights
        .lock()
        .unwrap()
        .as_mut()
        .expect("listed above")
        .remove(&resources[expanded]);
    let after = model.held_weights().expect("the instance is loaded");
    let weight = |report: &crate::weight_storage::HeldWeightReport| {
        report
            .iter()
            .find(|(name, _)| *name == expanded)
            .expect("reported")
            .1
    };
    assert_eq!(weight(&after).held, Some(weight(&after).accounted));
    assert_eq!(
        after.held_bytes().expect("reported") - compact.held_bytes().expect("reported"),
        weight(&after).accounted / 2
    );

    // A Provider that cannot be asked is an error, not an empty answer.
    model.provider_binding = ProviderBinding::new("absent");
    assert!(matches!(
        model.held_weights(),
        Err(InferenceApiError::ProviderUnavailable { .. })
    ));
    // An instance that is not there is an error too, not an empty report.
    model.provider_binding = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    model.instance = ModelInstanceId::new("absent-instance").expect("instance id");
    assert!(matches!(
        model.held_weights(),
        Err(InferenceApiError::ModelInstanceUnavailable { .. })
    ));
}

/// A model some of whose weights its loader dequantized loads only when the
/// caller allows it (`execute-direct-quantized-weights` 3.3): the refusal
/// names the quantization and the memory, comes before any payload is read,
/// and the option keeps these weights apart in the record. What a loader cut
/// out of a GGUF block tensor is recorded too, but not counted in the refusal.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn weights_a_loader_dequantized_load_only_when_allowed() {
    use crate::model::{ModelQuantization, ModelQuantizationFormat};
    use crate::weight_storage::WeightStorageForm;

    struct NeverRead;
    impl crate::ProductionArtifactPayloadSource for NeverRead {
        fn read_payload(
            &self,
            range: &crate::ProductionPayloadRange,
        ) -> Result<Vec<u8>, crate::ProductionIngestionError> {
            panic!("a refused load read '{}'", range.identity)
        }
    }

    let (mut fixture, payload_source) = production_shaped_canonical_fixture();
    let mut dequantized = Vec::new();
    for (tensor, format) in fixture
        .manifest
        .tensors
        .iter_mut()
        .filter(|tensor| tensor.name.contains("_proj"))
        .zip([
            ModelQuantizationFormat::Gptq,
            ModelQuantizationFormat::Awq,
            ModelQuantizationFormat::GgufQ8,
        ])
    {
        tensor.quantization = Some(ModelQuantization {
            format,
            group_size: None,
            block_size: None,
            scale_dtype: None,
            zero_point_dtype: None,
            per_channel: false,
            workspace_bytes: None,
            required_capabilities: Vec::new(),
        });
        let bytes = 4 * tensor.shape.iter().product::<u64>();
        dequantized.push((tensor.name.clone(), format, bytes));
    }
    assert_eq!(dequantized.len(), 3);
    let load_fixture =
        |fixture: &E2eFixture, source: &dyn crate::ProductionArtifactPayloadSource, options| {
            ProductionLoadedModel::load_with_options(
                fixture.clone(),
                source,
                ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
                Arc::new(ReferenceCpuProvider::new()),
                None,
                options,
            )
        };
    let load = |source: &dyn crate::ProductionArtifactPayloadSource, options| {
        load_fixture(&fixture, source, options)
    };

    let Err(InferenceApiError::ModelLoadingFailed { reason }) =
        load(&NeverRead, ProductionLoadOptions::default())
    else {
        panic!("the default options refuse dequantized weights");
    };
    let bytes: u64 = dequantized[..2].iter().map(|(_, _, bytes)| bytes).sum();
    let mebibytes = format!("{:.1} MiB", bytes as f64 / f64::from(1 << 20));
    for expected in [
        "2 weights",
        dequantized[0].0.as_str(),
        "(awq, gptq)",
        mebibytes.as_str(),
        "allow_dequantized_weights",
    ] {
        assert!(reason.contains(expected), "no '{expected}' in: {reason}");
    }
    assert!(!reason.contains("q8_0"), "{reason}");

    // A weight a loader cut out of a GGUF block tensor needs no option.
    let mut gguf_only = fixture.clone();
    for tensor in &mut gguf_only.manifest.tensors {
        let format = tensor.quantization.as_ref().map(|q| q.format);
        if format != Some(ModelQuantizationFormat::GgufQ8) {
            tensor.quantization = None;
        }
    }
    let model = load_fixture(
        &gguf_only,
        &payload_source,
        ProductionLoadOptions::default(),
    )
    .expect("a GGUF file's cut weight is not refused");
    let forms: Vec<_> = model
        .weight_storage()
        .expect("the instance is loaded")
        .dequantized()
        .map(|(name, storage)| (name.to_string(), storage.form))
        .collect();
    let (name, format, _) = dequantized[2].clone();
    assert_eq!(
        forms,
        [(name, WeightStorageForm::DequantizedAtIngestion(format))]
    );

    let model = load(
        &payload_source,
        ProductionLoadOptions {
            allow_dequantized_weights: true,
            ..Default::default()
        },
    )
    .expect("the caller allows them");
    let report = model.weight_storage().expect("the instance is loaded");
    let recorded: BTreeMap<_, _> = report
        .dequantized()
        .map(|(name, storage)| (name.to_string(), (storage.form, storage.bytes)))
        .collect();
    let expected: BTreeMap<_, _> = dequantized
        .into_iter()
        .map(|(name, format, bytes)| {
            (
                name,
                (WeightStorageForm::DequantizedAtIngestion(format), bytes),
            )
        })
        .collect();
    assert_eq!(recorded, expected);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn generate_three_greedy_tokens(
    model: &mut ProductionLoadedModel,
    parameters: GenerationParameters,
) -> Vec<TokenId> {
    model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(vec![5, 6, 7]),
                parameters,
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(3),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation succeeds")
        .result
        .output
        .generated_token_ids
}

/// A request's KV precision override (`quantize-kv-history` 1.1) stores its
/// K and V at their stored size in every precision the Reference CPU
/// advertises, and wins over the model's own request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_request_kv_override_admits_its_stores_at_their_stored_size() {
    for precision in [
        KvStorePrecision::F32,
        KvStorePrecision::Bf16,
        KvStorePrecision::Q8_0,
        KvStorePrecision::Q4_0,
        KvStorePrecision::Q2_0,
    ] {
        let mut model = load_wide_head_model();
        let tokens = generate_three_greedy_tokens(
            &mut model,
            GenerationParameters::greedy().with_kv_precisions(KvPrecisions::uniform(precision)),
        );
        assert_eq!(tokens.len(), 3, "{}", precision.as_str());
        assert_eq!(
            model.kv_pool_bytes(),
            wide_head_pool_set_bytes(precision),
            "{}: the pooled set holds its stores at their stored size",
            precision.as_str()
        );
    }

    // The request's override wins over the model's request.
    let mut model = load_wide_head_model();
    model.request_kv_precisions(KvPrecisions::uniform(KvStorePrecision::Bf16));
    let tokens = generate_three_greedy_tokens(
        &mut model,
        GenerationParameters::greedy()
            .with_kv_precisions(KvPrecisions::uniform(KvStorePrecision::Q4_0)),
    );
    assert_eq!(tokens.len(), 3);
    assert_eq!(
        model.kv_pool_bytes(),
        wide_head_pool_set_bytes(KvStorePrecision::Q4_0)
    );
}

/// A block precision asked for a model whose heads are not whole 32-value
/// blocks falls back to f32 stores, records why, and admits f32 bytes
/// (`quantize-kv-history` 1.1).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn block_kv_precisions_fall_back_to_f32_for_narrow_heads() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads");
    model.request_kv_precisions(KvPrecisions::uniform(KvStorePrecision::Q8_0));
    generate_three_greedy_tokens(&mut model, GenerationParameters::greedy());
    let resolution = model
        .kv_precision_resolution()
        .expect("the prefill resolved the precisions");
    assert_eq!(resolution.resolved, KvPrecisions::default());
    assert_eq!(resolution.fallbacks.len(), 2, "{:?}", resolution.fallbacks);
    assert!(
        resolution
            .fallbacks
            .iter()
            .all(|reason| reason.contains("cannot store")),
        "{:?}",
        resolution.fallbacks
    );
    assert_eq!(model.kv_pool_bytes(), 256 * model.kv_bytes_per_token());
}

/// A precision no store has, named by the environment, stops the load and is
/// named in the error (`quantize-kv-history` 1.1). Run again in processes of
/// their own, whose variables no other test sees.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_misspelt_kv_precision_stops_the_load() {
    const CHILD: &str = "MAGNETAR_TEST_MISSPELT_KV_PRECISION";
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let load = || {
        ProductionLoadedModel::load(
            fixture.clone(),
            &payload_source,
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
            Arc::new(ReferenceCpuProvider::new()),
        )
    };
    if let Some(named) = std::env::var_os(CHILD) {
        let named = named.into_string().expect("a variable and its value");
        match load() {
            Err(InferenceApiError::ModelLoadingFailed { reason }) => {
                assert!(reason.contains(&named), "{reason}");
            }
            Err(error) => panic!("another error: {error}"),
            Ok(_) => panic!("the model loads with {named}"),
        }
        return;
    }
    let path = concat!(module_path!(), "::a_misspelt_kv_precision_stops_the_load");
    let name = path.split_once("::").expect("the crate's name first").1;
    for (variable, value) in [
        ("MAGNETAR_KV_PRECISION", "q9_0"),
        ("MAGNETAR_KV_PRECISION_K", "f16"),
        ("MAGNETAR_KV_PRECISION_V", ""),
        ("MAGNETAR_KV_EXACT_ROWS", "many"),
    ] {
        let child = std::process::Command::new(std::env::current_exe().expect("this binary"))
            .args([name, "--exact"])
            .env(CHILD, format!("{variable}='{value}'"))
            .env(variable, value)
            .output()
            .expect("the test runs again");
        let output = String::from_utf8_lossy(&child.stdout);
        assert!(child.status.success(), "{output}");
        assert!(output.contains("1 passed"), "it ran nothing: {output}");
    }
}

/// K and V are resolved apart (`quantize-kv-history` 1.1): each keeps the
/// precision asked for it, or falls back alone, and a token's bytes are those
/// of what was resolved, not of what was asked.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn k_and_v_are_resolved_apart_and_counted_as_resolved() {
    use KvStorePrecision::{Bf16, F32, Q8_0};
    let pair = |k, v| KvPrecisions {
        k,
        v,
        exact_rows: 0,
    };
    // Two layers of 64 values for K and 64 for V: a role takes 512 bytes in
    // f32, 256 in bf16, and 136 in q8_0, 34 for each block of 32.
    for ((k, v), bytes_per_token) in [
        ((Q8_0, Bf16), 392),
        ((Bf16, Q8_0), 392),
        ((Q8_0, F32), 648),
        ((F32, Q8_0), 648),
    ] {
        let mut model = load_wide_head_model();
        model.request_kv_precisions(pair(k, v));
        generate_three_greedy_tokens(&mut model, GenerationParameters::greedy());
        let resolution = model.kv_precision_resolution().expect("resolved");
        assert_eq!(resolution.resolved, pair(k, v));
        assert!(resolution.fallbacks.is_empty(), "{resolution:?}");
        assert_eq!(
            model.kv_bytes_per_token(),
            bytes_per_token,
            "K {k:?}, V {v:?}"
        );
    }

    // Two-wide heads store bf16 but no block: K alone falls back.
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads");
    let f32_bytes = model.kv_bytes_per_token();
    model.request_kv_precisions(pair(Q8_0, Bf16));
    generate_three_greedy_tokens(&mut model, GenerationParameters::greedy());
    let resolution = model.kv_precision_resolution().expect("resolved");
    assert_eq!(resolution.requested, pair(Q8_0, Bf16));
    assert_eq!(resolution.resolved, pair(F32, Bf16));
    assert_eq!(resolution.fallbacks.len(), 1, "{resolution:?}");
    assert!(resolution.fallbacks[0].starts_with("K:"), "{resolution:?}");
    // K and V rows are as wide: V's half of the bytes is halved.
    assert_eq!(model.kv_bytes_per_token(), f32_bytes / 4 * 3);

    // Heads that could store what a Provider declined: still f32 bytes.
    let mut model = load_wide_head_model();
    let f32_bytes = model.kv_bytes_per_token();
    model.request_kv_precisions(pair(Q8_0, Bf16));
    let declined = |_| (KvPrecisions::default(), vec!["declined".into()]);
    model.kv_pool.resolve_precisions(declined);
    assert_eq!(model.kv_bytes_per_token(), f32_bytes);
}

/// A KV budget admits the context its model's stored bytes per token allow
/// (`quantize-kv-history` 1.4): the budget over one token's K and V bytes at
/// every layer, `f32` until a prefill resolves another precision.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_kv_budget_admits_the_context_its_stored_bytes_per_token_allow() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads");
    let config = &model.fixture.config;
    let f32_per_token: u64 = config
        .kv_row_widths()
        .into_iter()
        .zip(config.kv_value_row_widths())
        .filter_map(|(key, value)| key.zip(value))
        .map(|(key, value)| (key + value) * 4)
        .sum();
    let per_token = model.kv_bytes_per_token();
    assert_eq!(per_token, f32_per_token);
    assert_eq!(
        model.kv_context_tokens_within(per_token * 4096 + per_token - 1),
        Some(4096)
    );
    assert_eq!(model.kv_context_tokens_within(per_token - 1), Some(0));
    assert_eq!(model.kv_context_tokens_within(0), Some(0));
}

/// A production generation encodes a plain-text prompt with the
/// tokenizer's special tokens (its beginning-of-sequence token); a chat
/// prompt, whose template writes them, and token ids are used as they are
/// (`encode-plain-text-prompts-with-special-tokens`).
#[test]
fn plain_text_prompts_are_encoded_with_the_tokenizer_special_tokens() {
    let mut metadata = crate::tests::generation_tokenizer_metadata();
    metadata
        .special_tokens
        .push(SpecialToken::new(SpecialTokenKind::Bos, "<s>", 297));
    let tokenizer = FixtureTokenizer::new(metadata);
    let encode = |prompt| {
        tokenize_prompt_input(&tokenizer, prompt_tokenization_request(prompt), None)
            .expect("the prompt encodes")
            .token_ids
    };
    let plain = encode(PromptInput::PlainText("hi".into()));
    assert_eq!(plain.first(), Some(&297), "{plain:?} starts with the BOS");
    assert!(!prompt_tokenization_request(PromptInput::ChatMessages(Vec::new())).add_special_tokens);
    assert_eq!(encode(PromptInput::TokenIds(vec![5, 6])), vec![5, 6]);
}

/// Registering the Qwen artifact repeatedly is a no-op, even when the bytes
/// differ, so callers do not have to track whether they registered it already.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn register_qwen_component_artifact_is_idempotent() {
    register_qwen_component_artifact(
        b"first-call-bytes".to_vec(),
        b"first-call-manifest".to_vec(),
    );
    register_qwen_component_artifact(
        b"second-call-different-bytes".to_vec(),
        b"second-call-different-manifest".to_vec(),
    );
}

/// Task groups 10-11 end to end: a `FirstNativeModelConfig` deliberately different
/// from the canonical E2E fixture (hidden_size=8, attention_head_count=4,
/// kv_head_count=2 -- genuinely GQA-shaped, unlike the fixture's 2/2) is
/// wrapped as a production-shaped `ModelManifest` (no fixture manifest
/// constructor, real `architecture_config`, a real payload source keyed
/// only by canonical tensor name/bytes) and driven through
/// `load_production_model_instance` -> `production_model_fixture` ->
/// the same real Qwen Component graph production, generic Runtime
/// Inference API, and generation loop every other first-native caller
/// uses -- with no `qwen-test` identity or fixture manifest anywhere in
/// this path.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_loading_generates_end_to_end_with_a_non_canonical_qwen_config() {
    // vocab_size=258 (not 64): the delegate tokenizer below is the real
    // byte-level FixtureTokenizer (each byte encodes to `byte + 1`, up to
    // 256, plus BOS/EOS), so the vocabulary must cover that range
    // regardless of this test's otherwise-deliberately-non-canonical
    // dimensions.
    let architecture = first_native_architecture_metadata(8, 1, 4, 2, 2, 16, 258, 1_000_000);
    let config = FirstNativeModelConfig {
        architecture,
        rope: FirstNativeRopeConfig {
            base: 10_000.0,
            scale: None,
            dimension: 2,
            position_mode: FirstNativeRopePositionMode::Sequential,
            dynamic_scaling_supported: false,
            frequency_scaling: None,
        },
        hidden_activation: Some("silu".into()),
        rope_layers: None,
        rmsnorm_epsilon: 1e-6,
        tied_embeddings: false,
        attention_bias: false,
        mixture_of_experts: None,
        layer_layout: None,
        final_logit_softcapping: None,
        per_layer_input_size: None,
        latent_attention: None,
        linear_attention: None,
        norm_weight_offset: None,
        attention_output_gate: false,
        decoder_extensions: Default::default(),
        moe_layers: None,
        expert_routing: None,
        require_bos: false,
        require_pad: false,
        expected_added_tokens: None,
        chat_template_required: false,
    };

    let weights = e2e_fixture_weights(&config).expect("synthetic weights build");
    let tensors = e2e_fixture_weight_inventory(&config).expect("tensor inventory builds");
    let mut bytes_by_name = BTreeMap::new();
    for tensor in &tensors {
        let host_tensor = weights
            .get(&tensor.name)
            .expect("a weight exists for every inventory tensor");
        let mut bytes = Vec::with_capacity(host_tensor.data.len() * 4);
        for value in &host_tensor.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes_by_name.insert(tensor.name.clone(), bytes);
    }
    let payload_source = ProductionIntegrationPayloadSource { bytes_by_name };

    let digest = ModelDigest::parse(format!("sha256:{}", "7".repeat(64))).unwrap();
    let id = ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("production-integration-test").unwrap(),
        ModelRevision::new("r1").unwrap(),
        digest,
    );
    let mut parts = BTreeMap::new();
    parts.insert(
        "weights".to_string(),
        ModelArtifactPart {
            name: "weights".to_string(),
            kind: ModelArtifactKind::ModelWeights,
            digest: ModelDigest::parse(format!("sha256:{}", "8".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    parts.insert(
        "config".to_string(),
        ModelArtifactPart {
            name: "config".to_string(),
            kind: ModelArtifactKind::ModelConfig,
            digest: ModelDigest::parse(format!("sha256:{}", "9".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    let manifest = ModelManifest {
        schema_version: crate::MODEL_ARTIFACT_SCHEMA_VERSION,
        id,
        architecture: ModelArchitecture::new("qwen", "production-integration-test"),
        parts,
        storage_dtype: Some(ModelDType::F32),
        compute_dtype: None,
        supported_compute_dtypes: BTreeSet::from([ModelDType::F32]),
        tensors,
        tokenizer: None,
        tokenizer_config: None,
        chat_template: None,
        prompt_template: None,
        generation: None,
        quantization: None,
        shards: Vec::new(),
        runtime_features: BTreeSet::new(),
        memory_features: BTreeSet::new(),
        provider_capabilities: Vec::new(),
        component: None,
        license: None,
        provenance: None,
        signatures: Vec::new(),
        source: None,
        architecture_config: Some(architecture_config_from_first_native_model_config(&config)),
        artifact_format: ArtifactFormat::HuggingFace,
    };

    let tokenizer_metadata = e2e_fixture_tokenizer().unwrap().metadata().clone();
    let delegate_tokenizer: std::sync::Arc<dyn crate::tokenizer::Tokenizer + Send + Sync> =
        std::sync::Arc::new(e2e_fixture_tokenizer().unwrap());
    let fixture = production_model_fixture(
        manifest.clone(),
        tokenizer_metadata,
        delegate_tokenizer,
    )
    .expect(
        "production fixture builds against a genuinely different config than the canonical fixture",
    );
    assert_eq!(fixture.config.architecture.attention_head_count, 4);
    assert_eq!(fixture.config.architecture.kv_head_count, 2);

    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let instance = load_production_model_instance(&mut runtime, &manifest, &payload_source).expect(
        "production loading succeeds through the generic Inference API, not a fixture loader",
    );
    require_ready_first_native_instance(&runtime, &instance)
        .expect("a production-loaded instance is genuinely ready");

    let session_request = SessionCreationRequest {
        model: GenerationModelReference::ModelInstance(instance.clone()),
        tokenizer: generation_tokenizer_reference(&fixture),
        generation_defaults: GenerationParameters::greedy(),
        policy: SessionPolicy::default(),
        memory: SessionMemoryBudget::default(),
        allowed_capabilities: BTreeSet::new(),
        correlation_id: None,
        created_at_millis: 0,
    };
    let session = create_inference_session(&mut runtime, session_request).expect("session creates");

    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::PlainText("hi".into())),
        None,
    )
    .expect("tokenization succeeds");

    let (component_graphs, _definition, _component_instance) =
        build_first_native_graphs_from_real_qwen_component(
            &fixture,
            tokenized.token_ids.len() as u64,
        )
        .expect("the real Qwen Component produces graphs for this non-canonical config");

    let mut prepared_plans = prepare_first_native_execution_plans(
        &runtime,
        &instance,
        component_graphs,
        tokenized.token_ids.len() as u64,
    )
    .expect("execution plans prepare");

    let mut observer = InferenceApiObserver::new();
    let request = build_generation_request(
        GenerationRequestId::new("production-integration-test").unwrap(),
        Some(session.clone()),
        GenerationModelReference::ModelInstance(instance.clone()),
        generation_tokenizer_reference(&fixture),
        tokenized,
        4,
        GenerationParameters::greedy(),
        StopConditions {
            eos: EosPolicy {
                eos_token_ids: vec![E2E_FIXTURE_EOS_TOKEN],
                ..EosPolicy::default()
            },
            ..StopConditions::default()
        },
        StreamingMode::TokenIds,
    );
    let request = prepare_generation(&runtime, request).expect("generation request validates");

    let mut execution_plans = RuntimeGenerationExecutionPlans {
        prefill: &mut prepared_plans.prefill,
        decode: &mut prepared_plans.decode,
    };
    let generation_result = run_generation_loop_with_execution_plans(
        &mut runtime,
        &request,
        SamplingPolicy::default(),
        CacheUsageSummary::default(),
        |_generated_so_far| false,
        &mut observer,
        &mut execution_plans,
    )
    .expect("generation runs end to end through the real Component graph and Provider dispatch");

    assert!(
        !generation_result.output.generated_token_ids.is_empty(),
        "production loading + generation produced at least one token"
    );

    close_inference_session(&mut runtime, &session).expect("session closes");
    unload_model_instance(
        &mut runtime,
        &instance,
        ModelInstanceUnloadPolicy::DrainActiveUse,
    )
    .expect("model instance unloads cleanly, no leaked resources");
}

/// Steps 3-4 of the auditor's astorise/Magnetar#83 remediation plan,
/// proven directly: `production_model_fixture` no longer hardcodes the
/// reconstructed `FirstNativeModelConfig`'s architecture family to
/// `QWEN_ARCHITECTURE_FAMILY` -- it threads through whatever family the
/// real ingested `ModelManifest.architecture.family` actually carries
/// (`first_native_model_config_from_architecture_config`'s new `family`
/// parameter), and `production_model_component_identity`'s deliberately
/// unrestricted `supported_architecture_families` (see its own doc
/// comment) means a non-"qwen" family is not rejected by
/// `ModelComponentDescriptor::validate_model_artifact` either.
///
/// This is the honestly-achievable half of the auditor's steps 6-7 (a
/// real Component-vs-family compatibility test): today's
/// `.magnetar-component.yaml` schema has no field for a *specific*
/// Component to declare its own supported families, so a genuine "Llama
/// Artifact + Qwen Component -> reject" test cannot yet be written --
/// that remains an open follow-up tracked on astorise/Magnetar#83. What
/// *can* be proven today, and is proven here, is that the generic path
/// stops silently discarding/overwriting a real non-"qwen" family --
/// exactly what steps 3-4 fix, and the regression this test guards
/// against (before this fix, every family below would have been
/// silently rewritten to `"qwen"`, and the loop's `assert_eq!` would
/// have caught it).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_model_fixture_threads_the_real_ingested_architecture_family() {
    let config = e2e_fixture_config();
    let weights = e2e_fixture_weights(&config).expect("synthetic weights build");

    for family in ["llama", "mistral", "gemma"] {
        let architecture = ModelArchitecture::new(family, "architecture-family-test");
        let mut manifest = e2e_fixture_manifest_from_weights(&config, &architecture, &weights)
            .unwrap_or_else(|e| panic!("{family}: manifest builds: {e}"));
        manifest.architecture_config =
            Some(architecture_config_from_first_native_model_config(&config));

        let tokenizer_metadata = e2e_fixture_tokenizer().unwrap().metadata().clone();
        let delegate_tokenizer: std::sync::Arc<dyn crate::tokenizer::Tokenizer + Send + Sync> =
            std::sync::Arc::new(e2e_fixture_tokenizer().unwrap());

        let fixture = production_model_fixture(manifest, tokenizer_metadata, delegate_tokenizer)
            .unwrap_or_else(|e| {
                panic!("family '{family}' must not be rejected by the generic production path: {e}")
            });

        assert_eq!(
            fixture.config.architecture.family, family,
            "the real ingested family must be threaded through unchanged, not \
             silently rewritten to '{QWEN_ARCHITECTURE_FAMILY}'"
        );
    }
}

/// The load-bearing correctness proof for `ProductionLoadedModel::
/// load_with_component` (`wire-generic-inference-component-runtime`'s
/// follow-up phase, closing the Tachyon integration audit's MAG-02): a
/// model loaded against an *explicitly registered* Component digest
/// generates *exactly* the same tokens as the same model loaded through
/// [`ProductionLoadedModel::load`]'s pre-existing hardcoded-singleton
/// path, for the identical underlying Component bytes. This proves the
/// registered Component genuinely drives generation end to end (plan
/// production in `prepare_generation` and dispatch-time graph production in
/// `E2eRuntimeModelExecutionEngine::execute_generation_step` both honor the
/// same digest), not merely that graph construction alone matches (already
/// proven by `register_inference_component_artifact_enforces_trust_is_
/// idempotent_and_matches_the_singleton_path`).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_loaded_model_load_with_component_matches_the_singleton_path() {
    // `e2e_fixture()`'s own manifest is shaped for the in-memory,
    // fixture-only `E2eRuntimeModelExecutionEngine` path (no declared
    // per-tensor byte offset/size) -- `load_production_qwen_instance_for_
    // provider` (the real production-loading path `ProductionLoadedModel::
    // load` drives) requires those, so this test builds its own
    // production-shaped manifest around the same canonical config, exactly
    // like `production_loading_generates_end_to_end_with_a_non_canonical_
    // qwen_config` does for its own deliberately-different config.
    // `tied_embeddings: false` (unlike the canonical fixture's own `true`):
    // this test drives loading through the real production path
    // (`load_production_model_instance_for_provider`), which expects a
    // literal `lm_head` weight resource bound -- tied-embedding derivation
    // is an ingestion-layer concern (`loaders/huggingface`'s
    // `append_synthetic_lm_head_if_tied`) this hand-built manifest
    // deliberately bypasses, exactly like `production_loading_generates_
    // end_to_end_with_a_non_canonical_qwen_config`'s own config already
    // does. Otherwise identical to the canonical fixture the real
    // `qwen-real.component.wasm` Component already exercises elsewhere.
    let (fixture, payload_source) = production_shaped_canonical_fixture();

    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;

    let model_trust =
        || ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };

    let mut via_singleton = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        model_trust(),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("singleton-path loading succeeds");
    let singleton_result = via_singleton
        .generate(request(), None)
        .expect("singleton-path generation succeeds");

    let mut via_named = ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        model_trust(),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("named-component loading succeeds");
    let named_result = via_named
        .generate(request(), None)
        .expect("named-component generation succeeds");

    assert_eq!(
        singleton_result.result.output.generated_token_ids,
        named_result.result.output.generated_token_ids,
        "loading via an explicitly registered Component digest must produce identical \
         generation to the hardcoded singleton path, for the identical underlying Component \
         bytes"
    );
}

/// astorise/Magnetar#83 steps 6-7's required backward-compatibility proof:
/// a Component manifest with no `compatibility` block at all (every
/// manifest written before this field existed, e.g. `synthetic-minimal.
/// component.wasm.magnetar-component.yaml`, deliberately left untouched by
/// this change) must keep behaving exactly as permissively as before --
/// loading must not start rejecting real callers just because they have
/// not yet adopted the new declaration. `family: "gemma"` is deliberately
/// nothing the synthetic Component could plausibly declare support for
/// (it declares nothing at all): if the absent-block-means-permissive
/// semantics were ever accidentally inverted, this load would start
/// failing with `ArchitectureUnsupported` even though nothing about this
/// specific Component's own manifest changed.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_loaded_model_load_with_component_permits_a_component_with_no_declared_compatibility()
{
    let mut config = e2e_fixture_config();
    config.tied_embeddings = false;
    let weights = e2e_fixture_weights(&config).expect("synthetic weights build");
    let tensors = e2e_fixture_weight_inventory(&config).expect("tensor inventory builds");
    let mut bytes_by_name = BTreeMap::new();
    for tensor in &tensors {
        let host_tensor = weights
            .get(&tensor.name)
            .expect("a weight exists for every inventory tensor");
        let mut bytes = Vec::with_capacity(host_tensor.data.len() * 4);
        for value in &host_tensor.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes_by_name.insert(tensor.name.clone(), bytes);
    }
    let payload_source = ProductionIntegrationPayloadSource { bytes_by_name };

    let digest_seed = ModelDigest::parse(format!("sha256:{}", "d".repeat(64))).unwrap();
    let id = ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("no-declared-compatibility-test").unwrap(),
        ModelRevision::new("r1").unwrap(),
        digest_seed,
    );
    let mut parts = BTreeMap::new();
    parts.insert(
        "weights".to_string(),
        ModelArtifactPart {
            name: "weights".to_string(),
            kind: ModelArtifactKind::ModelWeights,
            digest: ModelDigest::parse(format!("sha256:{}", "e".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    parts.insert(
        "config".to_string(),
        ModelArtifactPart {
            name: "config".to_string(),
            kind: ModelArtifactKind::ModelConfig,
            digest: ModelDigest::parse(format!("sha256:{}", "f".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    let manifest = ModelManifest {
        schema_version: crate::MODEL_ARTIFACT_SCHEMA_VERSION,
        id,
        architecture: ModelArchitecture::new("gemma", "no-declared-compatibility-test"),
        parts,
        storage_dtype: Some(ModelDType::F32),
        compute_dtype: None,
        supported_compute_dtypes: BTreeSet::from([ModelDType::F32]),
        tensors,
        tokenizer: None,
        tokenizer_config: None,
        chat_template: None,
        prompt_template: None,
        generation: None,
        quantization: None,
        shards: Vec::new(),
        runtime_features: BTreeSet::new(),
        memory_features: BTreeSet::new(),
        provider_capabilities: Vec::new(),
        component: None,
        license: None,
        provenance: None,
        signatures: Vec::new(),
        source: None,
        architecture_config: Some(architecture_config_from_first_native_model_config(&config)),
        artifact_format: ArtifactFormat::HuggingFace,
    };

    let tokenizer_metadata = e2e_fixture_tokenizer().unwrap().metadata().clone();
    let delegate_tokenizer: std::sync::Arc<dyn crate::tokenizer::Tokenizer + Send + Sync> =
        std::sync::Arc::new(e2e_fixture_tokenizer().unwrap());
    let fixture =
        production_model_fixture(manifest.clone(), tokenizer_metadata, delegate_tokenizer)
            .expect("production fixture builds for a family the generic path never rejects");

    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(SYNTHETIC_MINIMAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        SYNTHETIC_MINIMAL_COMPONENT_BYTES.to_vec(),
        SYNTHETIC_MINIMAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;

    let model_trust =
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());

    let via_named = ProductionLoadedModel::load_with_component(
        fixture,
        &payload_source,
        model_trust,
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect(
        "a Component with no declared `compatibility.architecture_families` must remain \
         permissive, exactly like every manifest written before this field existed",
    );
    via_named
        .unload()
        .expect("model instance unloads cleanly, no leaked resources");
}

/// astorise/Magnetar#75's required negative proof, at the same
/// `ProductionLoadedModel::load_with_component` layer
/// `production_loaded_model_load_with_component_matches_the_singleton_path`
/// exercises for the family gate: the real checked-in Llama Component,
/// registered with its manifest narrowed to
/// `compatibility.artifact_formats: [huggingface]` (the checked-in one
/// declares both formats). Pairing it with a hand-built Model Artifact
/// manifest whose `architecture.family` is `"llama"` (so the *family* gate
/// passes) but
/// whose `artifact_format` is [`ArtifactFormat::Gguf`] must be rejected by
/// the *format* gate alone -- proving `load_with_component`'s new
/// `artifact_formats` check is real and independent of the pre-existing
/// family check, before this fix no such rejection existed anywhere in
/// this call chain and this exact pairing would have loaded successfully.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_loaded_model_load_with_component_rejects_a_format_mismatched_component() {
    let mut config = e2e_fixture_config();
    config.tied_embeddings = false;
    let weights = e2e_fixture_weights(&config).expect("synthetic weights build");
    let tensors = e2e_fixture_weight_inventory(&config).expect("tensor inventory builds");
    let mut bytes_by_name = BTreeMap::new();
    for tensor in &tensors {
        let host_tensor = weights
            .get(&tensor.name)
            .expect("a weight exists for every inventory tensor");
        let mut bytes = Vec::with_capacity(host_tensor.data.len() * 4);
        for value in &host_tensor.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes_by_name.insert(tensor.name.clone(), bytes);
    }
    let payload_source = ProductionIntegrationPayloadSource { bytes_by_name };

    let digest_seed = ModelDigest::parse(format!("sha256:{}", "1".repeat(64))).unwrap();
    let id = ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("format-mismatch-test").unwrap(),
        ModelRevision::new("r1").unwrap(),
        digest_seed,
    );
    let mut parts = BTreeMap::new();
    parts.insert(
        "weights".to_string(),
        ModelArtifactPart {
            name: "weights".to_string(),
            kind: ModelArtifactKind::ModelWeights,
            digest: ModelDigest::parse(format!("sha256:{}", "2".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    parts.insert(
        "config".to_string(),
        ModelArtifactPart {
            name: "config".to_string(),
            kind: ModelArtifactKind::ModelConfig,
            digest: ModelDigest::parse(format!("sha256:{}", "3".repeat(64))).unwrap(),
            size_bytes: None,
            required: true,
        },
    );
    let manifest = ModelManifest {
        schema_version: crate::MODEL_ARTIFACT_SCHEMA_VERSION,
        id,
        architecture: ModelArchitecture::new("llama", "format-mismatch-test"),
        parts,
        storage_dtype: Some(ModelDType::F32),
        compute_dtype: None,
        supported_compute_dtypes: BTreeSet::from([ModelDType::F32]),
        tensors,
        tokenizer: None,
        tokenizer_config: None,
        chat_template: None,
        prompt_template: None,
        generation: None,
        quantization: None,
        shards: Vec::new(),
        runtime_features: BTreeSet::new(),
        memory_features: BTreeSet::new(),
        provider_capabilities: Vec::new(),
        component: None,
        license: None,
        provenance: None,
        signatures: Vec::new(),
        source: None,
        architecture_config: Some(architecture_config_from_first_native_model_config(&config)),
        // The real Llama Component, registered below with a manifest that
        // declares `compatibility.artifact_formats: [huggingface]` only --
        // `Gguf` here is the one and only thing that must trigger the
        // rejection below.
        artifact_format: ArtifactFormat::Gguf,
    };

    let tokenizer_metadata = e2e_fixture_tokenizer().unwrap().metadata().clone();
    let delegate_tokenizer: std::sync::Arc<dyn crate::tokenizer::Tokenizer + Send + Sync> =
        std::sync::Arc::new(e2e_fixture_tokenizer().unwrap());
    let fixture = production_model_fixture(manifest, tokenizer_metadata, delegate_tokenizer)
        .expect("production fixture builds against the canonical config");

    let huggingface_only = String::from_utf8(LLAMA_REAL_COMPONENT_MANIFEST_BYTES.to_vec())
        .unwrap()
        .replace("    - gguf\n", "");
    assert!(!huggingface_only.contains("- gguf"));
    // The registry caches a manifest per Component digest, so the narrowed
    // manifest goes with a byte-distinct copy of the same Component: one
    // trailing custom section (id 0, name "magnetar-test") changes its
    // digest and nothing it does.
    let mut component_bytes = LLAMA_REAL_COMPONENT_BYTES.to_vec();
    let name = b"magnetar-test";
    component_bytes.extend([0, (name.len() + 1) as u8, name.len() as u8]);
    component_bytes.extend(name);
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(&component_bytes).value);
    let huggingface_only = huggingface_only.replace(
        &ComponentDigest::sha256(LLAMA_REAL_COMPONENT_BYTES).value,
        &ComponentDigest::sha256(&component_bytes).value,
    );
    let digest = register_inference_component_artifact(
        component_bytes,
        huggingface_only.into_bytes(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;

    let model_trust =
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());

    // `ProductionLoadedModel` does not implement `Debug`, so this checks
    // the `Result` by hand rather than via `expect_err` (which requires
    // `T: Debug` to format the Ok value in its panic message).
    match ProductionLoadedModel::load_with_component(
        fixture,
        &payload_source,
        model_trust,
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    ) {
        Ok(_) => panic!(
            "a GGUF-declared Model Artifact paired with a real Component that declares \
             `compatibility.artifact_formats: [huggingface]` must be rejected, even though the \
             architecture family (`llama`) matches"
        ),
        Err(error) => {
            assert!(
                matches!(
                    error,
                    InferenceApiError::ModelComponentUnavailable { ref reason }
                        if reason.contains("artifact format unsupported")
                ),
                "expected the rejection to be the artifact-format compatibility gate \
                 (`ModelComponentError::ArtifactFormatUnsupported`), got: {error:#?}"
            );
        }
    }
}

/// `bound-memory-manager-bookkeeping`: a resident [`ProductionLoadedModel`]
/// serving many requests must keep every Runtime/Provider bookkeeping table
/// proportional to live state, not to every request it ever served. Real
/// CUDA campaigns slowed down by ~20 ms per previously generated token:
/// `MemoryManager` kept every released allocation in the map its admission
/// scans walk, edges both pre-admitted and explicitly written orphaned one
/// allocation per step, superseded KV generations left Provider tracking
/// entries behind, and each finished request left its final KV tensors,
/// session and cache records in place. This records each table after every
/// request: the two bounded logs must stay within their caps, everything
/// else must not grow after the second request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn resident_production_model_bookkeeping_stays_bounded_across_requests() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let provider = Arc::new(ReferenceCpuProvider::new());
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        provider.clone(),
    )
    .expect("production loading succeeds");
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(8),
        max_generation_millis: None,
    };
    let bounded_logs = BTreeMap::from([
        (
            "memory.retired_allocations",
            crate::memory::RETIRED_ALLOCATION_HISTORY_CAPACITY,
        ),
        (
            "memory.observations",
            2 * crate::memory::MEMORY_OBSERVATION_LOG_CAPACITY,
        ),
        (
            "memory.residency_observations",
            2 * crate::memory::MEMORY_OBSERVATION_LOG_CAPACITY,
        ),
    ]);
    let mut history = Vec::new();
    for _ in 0..6 {
        model
            .generate(request(), None)
            .expect("generation succeeds");
        let mut sizes: BTreeMap<String, usize> = model
            .runtime
            .memory()
            .bookkeeping_sizes()
            .into_iter()
            .map(|(name, size)| (format!("memory.{name}"), size))
            .collect();
        model.runtime.memory().assert_allocation_totals_consistent();
        sizes.insert("sessions".into(), model.runtime.sessions().count());
        sizes.insert(
            "kv_caches".into(),
            model.runtime.kv_caches().caches().count(),
        );
        sizes.insert(
            "provider.stored_tensors".into(),
            provider.executor().stored_tensor_count(),
        );
        sizes.insert(
            "provider.tracked_allocations".into(),
            provider.executor().tracked_allocations().len(),
        );
        history.push(sizes);
    }

    let orphaned = {
        let memory = model.runtime.memory();
        let tracked: BTreeSet<_> = provider
            .executor()
            .tracked_allocations()
            .into_values()
            .collect();
        let resident = memory.residency_allocations();
        memory
            .allocations()
            .filter(|allocation| memory.is_live_allocation(allocation.id))
            .filter(|allocation| {
                !tracked.contains(&allocation.id) && !resident.contains(&allocation.id)
            })
            .count()
    };
    assert_eq!(
        orphaned, 0,
        "every live allocation is referenced by a residency record or its Provider"
    );
    let (second, last) = (&history[1], &history[history.len() - 1]);
    for (name, size) in last {
        match bounded_logs.get(name.as_str()) {
            Some(cap) => assert!(size <= cap, "{name} = {size} exceeds its cap {cap}"),
            None => assert!(
                *size <= second[name],
                "{name} grows with every served request: {} after request 1, {size} after \
                 request {}",
                second[name],
                history.len() - 1
            ),
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn failed_streaming_generation_releases_request_state_and_session() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let provider = Arc::new(ReferenceCpuProvider::new());
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        provider.clone(),
    )
    .unwrap();
    // Run per node so removing a weight after the first token deterministically
    // makes the next decode fail after a committed prefill.
    model.step_replay.set_enabled(false);
    model.set_prefill_buckets(Vec::new());
    let weight = model
        .runtime
        .model_instances()
        .instance(&model.instance)
        .unwrap()
        .definition()
        .resource_bindings
        .weights["layers.0.self_attn.q_proj"]
        .clone();
    let executor = provider.executor();
    let saved = executor.read_tensor(&weight).unwrap();
    let sessions_before = model.runtime.sessions().count();
    let caches_before = model.runtime.kv_caches().caches().count();
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![5, 6, 7]),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(3),
        max_generation_millis: None,
    };
    for observe_logits in [false, true] {
        let mut removed = false;
        let mut observed = 0;
        let mut on_event = |event| {
            if matches!(event, GenerationStreamEvent::Token { .. }) && !removed {
                assert!(executor.release_tensor(&weight));
                removed = true;
            }
            std::ops::ControlFlow::Continue(())
        };
        let result = if observe_logits {
            model.generate_streaming_with_logits(request(), None, &mut on_event, &mut |_| {
                observed += 1
            })
        } else {
            model.generate_streaming(request(), None, &mut on_event)
        };
        assert!(removed, "the prefill produced a token");
        assert_eq!(observed > 0, observe_logits);
        assert!(
            result.is_err(),
            "decode should fail after its weight is removed"
        );
        assert_eq!(
            model.runtime.sessions().count(),
            sessions_before,
            "failed request left a session"
        );
        assert_eq!(
            model.runtime.kv_caches().caches().count(),
            caches_before,
            "failed request left a KV cache"
        );
        executor.write_tensor(weight.clone(), saved.clone());
    }
    model
        .generate(request(), None)
        .expect("later requests still succeed");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn failed_generation_releases_session_before_a_first_commit() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let provider = Arc::new(ReferenceCpuProvider::new());
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        provider.clone(),
    )
    .unwrap();
    model.set_prefill_buckets(Vec::new());
    let executor = provider.executor();
    let sessions_before = model.runtime.sessions().count();
    let caches_before = model.runtime.kv_caches().caches().count();
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![5, 6, 7]),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };
    for name in [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.mlp.down_proj",
    ] {
        let weight = model
            .runtime
            .model_instances()
            .instance(&model.instance)
            .unwrap()
            .definition()
            .resource_bindings
            .weights[name]
            .clone();
        let saved = executor.read_tensor(&weight).unwrap();
        assert!(executor.release_tensor(&weight));
        let observation_start = model.runtime.kv_caches().observations().len();
        assert!(model.generate(request(), None).is_err());
        assert_eq!(model.runtime.sessions().count(), sessions_before);
        assert_eq!(model.runtime.kv_caches().caches().count(), caches_before);
        let cache = model.runtime.kv_caches().observations()[observation_start..]
            .iter()
            .find_map(|observation| observation.cache.clone())
            .unwrap();
        assert!(!model.runtime.memory().allocations().any(|allocation| {
            allocation.state == MemoryAllocationState::Active
                && allocation.request.owner == MemoryAllocationOwner::Session(cache.to_string())
        }));
        executor.write_tensor(weight, saved);
    }
    model
        .generate(request(), None)
        .expect("a later request can succeed");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn failed_request_preparation_closes_its_session() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .unwrap();
    let before = model.runtime.sessions().count();
    let request = ProductionGenerationRequest {
        prompt: PromptInput::ChatMessages(vec![ChatMessage::new("user", "hello")]),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };
    assert!(matches!(
        model.generate(request, None),
        Err(InferenceApiError::PolicyDenied { .. })
    ));
    assert_eq!(
        model.runtime.sessions().count(),
        before,
        "tokenization failure left a session"
    );
    let invalid_token = ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![u32::MAX]),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };
    assert!(matches!(
        model.generate(invalid_token, None),
        Err(InferenceApiError::TokenizationFailed { .. })
    ));
    assert_eq!(model.runtime.sessions().count(), before);
    let valid_request = ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![5, 6, 7]),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };
    model
        .generate(valid_request, None)
        .expect("a later request can succeed");
}

/// `attribute-redacted-inference-costs` A06 (tasks 2.2/2.3): a request that
/// crosses graph build, input upload, dispatch, materialization, sampling
/// and commit is attributed per step with leaves that never exceed the
/// step's wall time, device time and overlap are reported unavailable
/// rather than guessed, and nothing request-specific -- here a sentinel in
/// the prompt -- reaches the exported report.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn production_generation_steps_are_attributed_by_phase_without_leaking_the_prompt() {
    use crate::phase_attribution::{CounterAvailability, StepKind, StepPhase};

    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("production loading succeeds");
    let sentinel = "zq-sentinel-4b1d";
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::PlainText(sentinel.into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(4),
        max_generation_millis: None,
    };

    model
        .generate(request(), None)
        .expect("generation succeeds");
    assert!(
        model.take_phase_attribution().steps.is_empty(),
        "attribution is off by default"
    );

    model.enable_phase_attribution();
    let outcome = model
        .generate(request(), None)
        .expect("generation succeeds");
    let report = model.take_phase_attribution();
    let generated = outcome.result.output.usage.generated_tokens as u64;
    assert_eq!(report.device_time, CounterAvailability::Unavailable);
    assert_eq!(report.host_device_overlap, CounterAvailability::Unavailable);
    assert_eq!(report.host_time, CounterAvailability::Measured);
    assert_eq!(report.summary(StepKind::Prefill).unwrap().steps, 1);
    assert_eq!(
        report.summary(StepKind::Decode).unwrap().steps,
        generated - 1
    );
    let preparation = report.summary(StepKind::RequestPreparation).unwrap();
    assert_eq!(preparation.steps, 1);
    let preparation_phases: Vec<StepPhase> = preparation
        .phases
        .iter()
        .map(|(key, _)| key.phase)
        .collect();
    assert_eq!(
        preparation_phases,
        vec![
            StepPhase::SessionCreate,
            StepPhase::Tokenize,
            StepPhase::PlanPrepare,
            StepPhase::RequestValidate,
            StepPhase::GraphBuild,
        ]
    );
    for step in &report.steps {
        assert!(step.attributed_micros() <= step.wall_micros, "{step:?}");
        if step.kind == StepKind::RequestPreparation {
            continue;
        }
        let phases: Vec<StepPhase> = step.phases.iter().map(|(key, _)| key.phase).collect();
        for expected in [
            StepPhase::GraphBuild,
            StepPhase::InstanceCheck,
            StepPhase::KvStatePrepare,
            StepPhase::InputUpload,
            StepPhase::NodeInputResolve,
            StepPhase::NodeDispatch,
            StepPhase::OutputMaterialize,
            StepPhase::LogitsExtract,
            StepPhase::KvStateStore,
            StepPhase::Sampling,
            StepPhase::Commit,
        ] {
            assert!(phases.contains(&expected), "{expected:?} missing: {step:?}");
        }
        // A step's KV update: a pending write (copy-based history) or an
        // in-place store write (`append-kv-history-in-place`).
        assert!(
            phases.contains(&StepPhase::KvPendingWrite) || phases.contains(&StepPhase::KvAppend),
            "no KV update phase: {step:?}"
        );
        assert!(
            step.phases
                .iter()
                .filter(|(key, _)| key.phase == StepPhase::NodeDispatch)
                .all(|(key, _)| key.operator.is_some())
        );
    }
    let decode = report
        .steps
        .iter()
        .find(|step| step.kind == StepKind::Decode)
        .unwrap();
    assert!(
        decode
            .phases
            .iter()
            .any(|(key, _)| key.phase == StepPhase::KvAppend),
        "decode appends to the KV history: {decode:?}"
    );

    let exported = serde_json::to_string(&report).unwrap();
    assert!(!exported.contains(sentinel));
    assert!(!exported.contains("kv."));
    assert!(!exported.contains("edge."));
    assert!(!exported.contains("session-"));
    assert!(!exported.contains("request="));

    model.disable_phase_attribution();
    model
        .generate(request(), None)
        .expect("generation succeeds");
    assert!(model.take_phase_attribution().steps.is_empty());
}

/// `per-layer-kv-geometry`: the multi-Device layer placement keeps every
/// layer reusing an earlier layer's K/V with that layer, so no segment
/// starts between them.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn layer_placement_keeps_kv_sharing_layers_with_their_source() {
    let tensor = |name: &str| ModelTensorMetadata {
        name: name.into(),
        shape: vec![4],
        storage_dtype: ModelDType::F32,
        layout: None,
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(16),
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    };
    let tensors: Vec<_> = (0..4)
        .map(|layer| tensor(&format!("layers.{layer}.input_norm")))
        .chain([tensor("token_embedding"), tensor("final_norm")])
        .collect();
    let layer = |kv_source_layer: Option<u32>| crate::LayerSpec {
        sliding_window: None,
        head_dim: 2,
        num_key_value_heads: 1,
        rope_theta: 10_000.0,
        partial_rotary_factor: None,
        value_from_key: false,
        kv_source_layer,
        intermediate_size: 4,
    };
    // Layer 3 reuses layer 1's K/V.
    let layout = [layer(None), layer(None), layer(None), layer(Some(1))];
    let none = std::collections::BTreeMap::new();
    let bytes = layer_placement_bytes(4, &tensors, Some(&layout), &none);
    assert_eq!(bytes.layers, vec![16; 4]);
    assert_eq!((bytes.first, bytes.last), (16, 16));
    assert_eq!(bytes.joined, vec![false, false, true, true]);
    let uniform = layer_placement_bytes(4, &tensors, None, &none);
    assert!(uniform.joined.is_empty());
}

/// `support-qwen38-flash-next` D12: the experts a Provider reads from tables
/// stay in the artifact, so the placement of layers across Devices counts
/// what is resident (the layer's attention, mixer and shared weights), not
/// the tens of gigabytes of its routed experts.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn layer_placement_does_not_count_the_expert_tables_a_provider_maps() {
    let tensor = |name: &str, size: u64| ModelTensorMetadata {
        name: name.into(),
        shape: vec![size / 4],
        storage_dtype: ModelDType::F32,
        layout: None,
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(size),
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    };
    let tensors = vec![
        tensor("layers.0.input_norm", 16),
        tensor("layers.0.moe.experts_gate_proj", 1 << 30),
        tensor("layers.1.input_norm", 16),
        tensor("layers.1.moe.experts_gate_proj", 1 << 30),
    ];
    let tables: std::collections::BTreeMap<String, u64> = [
        ("layers.0.moe.experts_gate_proj".to_string(), 8),
        ("layers.1.moe.experts_gate_proj".to_string(), 8),
    ]
    .into();
    let staged = layer_placement_bytes(2, &tensors, None, &Default::default());
    assert_eq!(staged.layers, vec![(1 << 30) + 16; 2]);
    let mapped = layer_placement_bytes(2, &tensors, None, &tables);
    assert_eq!(mapped.layers, vec![16; 2]);
}

/// A loaded artifact's graph session exposes actual inventory shapes and
/// does not fabricate weights from the baseline decoder configuration.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn artifact_weight_shapes_use_the_declared_inventory() {
    let config = ModelArchitectureConfig {
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 2,
        vocab_size: 10,
        ..Default::default()
    };
    let tensor = |name: &str, shape: Vec<u64>| ModelTensorMetadata {
        name: name.into(),
        shape,
        storage_dtype: ModelDType::F32,
        layout: None,
        shard: None,
        offset_bytes: None,
        size_bytes: None,
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    };
    let shapes = weight_shapes_for_artifact(
        &config,
        &[
            tensor("layers.0.self_attn.q_norm", vec![2]),
            tensor("layers.0.layer_scalar", vec![1]),
            tensor("layers.0.self_attn.q_proj", vec![1, 1]),
        ],
    );
    assert_eq!(shapes["layers.0.self_attn.q_norm"], vec![2]);
    assert_eq!(shapes["layers.0.layer_scalar"], vec![1]);
    assert_eq!(shapes["layers.0.self_attn.q_proj"], vec![1, 1]);
    assert!(!shapes.contains_key("layers.0.input_norm"));
    assert_eq!(shapes.len(), 3);
}

/// `per-layer-kv-geometry`: the weight shapes a Component's graph session
/// gets follow each layer's geometry, and omit the K/V projections a layer
/// does not have.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn weight_shapes_follow_the_layer_layout() {
    let layer = |head_dim: u64,
                 kv_heads: u32,
                 intermediate_size: u64,
                 value_from_key: bool,
                 kv_source_layer: Option<u32>| crate::LayerSpec {
        sliding_window: None,
        head_dim,
        num_key_value_heads: kv_heads,
        rope_theta: 10_000.0,
        partial_rotary_factor: None,
        value_from_key,
        kv_source_layer,
        intermediate_size,
    };
    let config = ModelArchitectureConfig {
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 2,
        vocab_size: 10,
        layer_layout: Some(vec![
            layer(2, 2, 16, false, None),
            layer(4, 1, 32, true, None),
            layer(2, 2, 16, false, Some(0)),
        ]),
        ..Default::default()
    };
    let shapes = weight_shapes_for_architecture_config(&config);
    assert_eq!(shapes["layers.0.self_attn.k_proj"], vec![8, 4]);
    assert_eq!(shapes["layers.0.self_attn.v_proj"], vec![8, 4]);
    // Layer 1: wider heads, one KV head, V derived from K, wider MLP.
    assert_eq!(shapes["layers.1.self_attn.q_proj"], vec![8, 16]);
    assert_eq!(shapes["layers.1.self_attn.k_proj"], vec![8, 4]);
    assert!(!shapes.contains_key("layers.1.self_attn.v_proj"));
    assert_eq!(shapes["layers.1.self_attn.o_proj"], vec![16, 8]);
    assert_eq!(shapes["layers.1.mlp.down_proj"], vec![32, 8]);
    // Layer 2 reuses layer 0's K/V.
    assert_eq!(shapes["layers.2.self_attn.q_proj"], vec![8, 8]);
    assert!(!shapes.contains_key("layers.2.self_attn.k_proj"));
    assert!(!shapes.contains_key("layers.2.self_attn.v_proj"));
}

/// `express-latent-attention-forms`: a DeepSeek-V2-Lite-shaped configuration
/// derives the split latent-attention projections instead of q/k/v, a dense
/// first layer and routed later ones, no gate for an ungated shared expert,
/// and the selection bias when routing declares one.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn latent_attention_and_mixed_expert_layers_derive_their_weight_shapes() {
    let mla = crate::LatentAttentionConfig {
        q_lora_rank: None,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        norm_eps: None,
    };
    let config = ModelArchitectureConfig {
        hidden_size: 2048,
        intermediate_size: 10944,
        num_hidden_layers: 2,
        num_attention_heads: 16,
        num_key_value_heads: 16,
        head_dim: 192,
        vocab_size: 102400,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        mixture_of_experts: Some(crate::MixtureOfExpertsConfig {
            experts: 64,
            experts_per_token: 6,
            expert_intermediate_size: 1408,
            shared_expert_intermediate_size: Some(2816),
            normalize_top_k: false,
        }),
        latent_attention: Some(mla),
        moe_layers: Some(vec![false, true]),
        expert_routing: Some(crate::ExpertRoutingConfig {
            scoring: crate::ExpertScoring::Softmax,
            groups: None,
            routed_scaling_factor: 1.0,
            selection_bias: true,
            normalization: None,
            shared_expert_gated: false,
        }),
        ..Default::default()
    };
    let shapes = weight_shapes_for_architecture_config(&config);
    for (name, shape) in [
        ("layers.0.self_attn.q_nope_proj", vec![2048, 16 * 128]),
        ("layers.0.self_attn.q_rope_proj", vec![2048, 16 * 64]),
        ("layers.0.self_attn.kv_a_proj", vec![2048, 512]),
        ("layers.0.self_attn.kv_a_norm", vec![512]),
        ("layers.0.self_attn.k_rope_proj", vec![2048, 64]),
        ("layers.0.self_attn.k_nope_proj", vec![512, 16 * 128]),
        ("layers.0.self_attn.v_proj", vec![512, 16 * 128]),
        ("layers.0.self_attn.o_proj", vec![16 * 128, 2048]),
        ("layers.0.mlp.gate_proj", vec![2048, 10944]),
        ("layers.1.moe.router_proj", vec![2048, 64]),
        ("layers.1.moe.shared_down_proj", vec![2816, 2048]),
        ("layers.1.moe.selection_bias", vec![64]),
    ] {
        assert_eq!(shapes.get(name), Some(&shape), "{name}");
    }
    for absent in [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.q_a_proj",
        "layers.0.moe.router_proj",
        "layers.1.mlp.gate_proj",
        "layers.1.moe.shared_expert_gate",
    ] {
        assert!(!shapes.contains_key(absent), "{absent}");
    }
    // A low-rank query adds its projection and norm and narrows the split
    // query projections' input.
    let low_rank = ModelArchitectureConfig {
        latent_attention: Some(crate::LatentAttentionConfig {
            q_lora_rank: Some(1536),
            ..mla
        }),
        ..config
    };
    let shapes = weight_shapes_for_architecture_config(&low_rank);
    assert_eq!(shapes["layers.0.self_attn.q_a_proj"], vec![2048, 1536]);
    assert_eq!(shapes["layers.0.self_attn.q_a_norm"], vec![1536]);
    assert_eq!(
        shapes["layers.0.self_attn.q_nope_proj"],
        vec![1536, 16 * 128]
    );
}

/// `support-qwen38-flash-next`: residual streams replace the decoder's
/// norms with each block's gated residual (checkpoint `[out, in]` order)
/// and the final mix, and an indexed attention layer adds its indexer's
/// projection and norms.
/// `support-qwen38-flash-next`, design D8: the tables a model keeps and reads
/// by row are the n-gram embedding tables of the layers that declare one.
#[test]
fn the_row_addressed_tables_are_the_ngram_tables_of_the_declared_layers() {
    assert!(row_addressed_tables(None).is_empty());
    let mut config = crate::ModelArchitectureConfig::default();
    assert!(row_addressed_tables(Some(&config)).is_empty());
    config.decoder_extensions.ngram_embeddings = Some(crate::NgramEmbeddingConfig {
        layers: vec![false, true, false, true],
        ngram_size: 3,
        heads_per_ngram: 2,
        embedding_dim: 8,
        conv_kernel: 4,
        vocabulary_base: 40,
        vocabulary_multiple: 8,
        seed: 1,
        eos_token: 0,
    });
    assert_eq!(
        row_addressed_tables(Some(&config)),
        std::collections::BTreeSet::from([
            "layers.1.ple.table".to_string(),
            "layers.3.ple.table".to_string()
        ])
    );
}

/// `support-qwen38-flash-next`, design D11: the tensors offered as expert
/// tables are the three projections of the routed experts of every layer that
/// has them, each with the number of experts it stacks.
#[test]
fn the_expert_tables_are_the_routed_experts_projections_of_the_moe_layers() {
    assert!(expert_tables(None).is_empty());
    let mut config = crate::ModelArchitectureConfig {
        num_hidden_layers: 3,
        ..Default::default()
    };
    assert!(expert_tables(Some(&config)).is_empty(), "a dense model");
    config.mixture_of_experts = Some(crate::MixtureOfExpertsConfig {
        experts: 8,
        experts_per_token: 2,
        expert_intermediate_size: 4,
        shared_expert_intermediate_size: None,
        normalize_top_k: true,
    });
    let every_layer = expert_tables(Some(&config));
    assert_eq!(every_layer.len(), 9);
    assert!(every_layer.values().all(|experts| *experts == 8));
    assert!(every_layer.contains_key("layers.2.moe.experts_down_proj"));
    config.moe_layers = Some(vec![false, true, false]);
    assert_eq!(
        expert_tables(Some(&config))
            .keys()
            .cloned()
            .collect::<Vec<_>>(),
        [
            "layers.1.moe.experts_down_proj",
            "layers.1.moe.experts_gate_proj",
            "layers.1.moe.experts_up_proj"
        ]
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen4_exp_residual_streams_and_indexer_derive_their_weight_shapes() {
    let config = ModelArchitectureConfig {
        hidden_size: 32,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        vocab_size: 64,
        linear_attention: Some(crate::LinearAttentionConfig {
            layers: vec![true, false],
            key_heads: 2,
            value_heads: 4,
            key_head_dim: 8,
            value_head_dim: 8,
            conv_kernel: 4,
        }),
        attention_output_gate: true,
        mixture_of_experts: Some(crate::MixtureOfExpertsConfig {
            experts: 4,
            experts_per_token: 2,
            expert_intermediate_size: 12,
            shared_expert_intermediate_size: Some(12),
            normalize_top_k: true,
        }),
        decoder_extensions: crate::DecoderExtensions {
            hyper_connections: Some(crate::HyperConnectionConfig {
                streams: 4,
                lowrank: 6,
            }),
            token_selection: Some(crate::TokenSelectionConfig {
                heads: 2,
                key_heads: 1,
                head_dim: 8,
                budget: 32,
                compress_ratio: 4,
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    let shapes = weight_shapes_for_architecture_config(&config);
    // No decoder norms: every block has its own gated residual.
    for name in [
        "final_norm",
        "layers.0.input_norm",
        "layers.1.post_attn_norm",
    ] {
        assert!(!shapes.contains_key(name), "{name}");
    }
    for block in ["layers.0.attn_hyper", "layers.1.mlp_hyper"] {
        assert_eq!(shapes[&format!("{block}.norm")], vec![128]);
        assert_eq!(shapes[&format!("{block}.down")], vec![6, 128]);
        assert_eq!(shapes[&format!("{block}.up")], vec![128, 6]);
        assert_eq!(shapes[&format!("{block}.inject")], vec![4, 128]);
    }
    // The final mix has no injection.
    assert_eq!(shapes["final_hyper.down"], vec![6, 128]);
    assert!(!shapes.contains_key("final_hyper.inject"));
    // The linear layer keeps no attention weights or indexer.
    assert!(!shapes.contains_key("layers.0.self_attn.index_q_proj"));
    assert_eq!(shapes["layers.0.linear_attn.in_qkv"], vec![64, 32]);
    // The indexed layer: gated query, indexer projection and norms.
    assert_eq!(shapes["layers.1.self_attn.q_proj"], vec![32, 64]);
    assert_eq!(shapes["layers.1.self_attn.index_q_proj"], vec![32, 16]);
    assert_eq!(shapes["layers.1.self_attn.index_k_proj"], vec![32, 8]);
    assert_eq!(shapes["layers.1.self_attn.index_q_norm"], vec![8]);
    assert_eq!(shapes["layers.1.self_attn.index_k_norm"], vec![8]);
    // Every layer is a mixture of experts with a gated shared expert.
    assert_eq!(shapes["layers.1.moe.router_proj"], vec![32, 4]);
    assert_eq!(shapes["layers.0.moe.shared_expert_gate"], vec![32, 1]);
}

/// `support-qwen38-flash-next`: a layer's n-gram embedding derives its
/// table (the 16 heads' prime vocabularies above 40, padded to a multiple of
/// 8: the 1,176 rows the tiny Qwen4-Exp bundle stores in four shards), the
/// projections into the streams, the norms and the convolution.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen4_exp_ngram_embedding_derives_its_weight_shapes() {
    let config = ModelArchitectureConfig {
        hidden_size: 32,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        vocab_size: 64,
        decoder_extensions: crate::DecoderExtensions {
            hyper_connections: Some(crate::HyperConnectionConfig {
                streams: 4,
                lowrank: 6,
            }),
            ngram_embeddings: Some(crate::NgramEmbeddingConfig {
                layers: vec![true, false],
                embedding_dim: 32,
                conv_kernel: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                vocabulary_base: 40,
                vocabulary_multiple: 8,
                seed: 1234,
                eos_token: 2,
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    let shapes = weight_shapes_for_architecture_config(&config);
    assert_eq!(shapes["layers.0.ple.table"], vec![1176, 2]);
    assert_eq!(shapes["layers.0.ple.key"], vec![128, 32]);
    assert_eq!(shapes["layers.0.ple.value"], vec![32, 32]);
    for norm in ["norm_key", "norm_query", "norm_conv"] {
        assert_eq!(shapes[&format!("layers.0.ple.{norm}")], vec![128]);
    }
    assert_eq!(shapes["layers.0.ple.conv1d"], vec![128, 4]);
    // Only the layers that declare one.
    assert!(!shapes.contains_key("layers.1.ple.table"));
}

// ---------------------------------------------------------------------------
// Output constraints (`enforce-precompiled-output-constraints`) on the Qwen
// fixture. The fixture tokenizer is byte-level: token `t` in `1..=256` emits
// byte `t - 1`, token 0 is EOS and token 257 is BOS.
// ---------------------------------------------------------------------------

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn load_constraint_fixture_model() -> ProductionLoadedModel {
    let (fixture, payload_source) =
        production_shaped_fixture(crate::first_native_runtime::fixture::e2e_fixture_config());
    ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads")
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn constrained_request(
    constraint: crate::output_constraints::OutputConstraint,
    max_new_tokens: usize,
) -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![5, 6, 7]),
        parameters: GenerationParameters {
            output_constraint: Some(constraint),
            ..GenerationParameters::greedy()
        },
        stop_conditions: StopConditions {
            eos: crate::EosPolicy {
                eos_token_ids: vec![crate::first_native_runtime::fixture::E2E_FIXTURE_EOS_TOKEN],
                ..crate::EosPolicy::default()
            },
            ..StopConditions::default()
        },
        max_new_tokens: Some(max_new_tokens),
        max_generation_millis: None,
    }
}

/// The bytes of the non-EOS tokens in `tokens`, or `None` if a token is
/// neither a byte token nor EOS.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn fixture_output_bytes(tokens: &[TokenId]) -> Option<Vec<u8>> {
    let eos = crate::first_native_runtime::fixture::E2E_FIXTURE_EOS_TOKEN;
    tokens
        .iter()
        .filter(|token| **token != eos)
        .map(|token| match token {
            1..=256 => Some((token - 1) as u8),
            _ => None,
        })
        .collect()
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_regex_constraint_emits_only_grammar_tokens_and_finishes_on_eos() {
    let grammar = crate::output_constraints::OutputGrammar::Regex("[a-c]{2,4}".into());
    let automaton = crate::output_constraints::compile(
        &grammar,
        &crate::output_constraints::ConstraintBudgets::default(),
    )
    .expect("the pattern compiles");
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::regex("[a-c]{2,4}"),
                12,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    let bytes = fixture_output_bytes(&output.generated_token_ids)
        .expect("every emitted token is a byte token or EOS");
    assert!(automaton.run(automaton.start(), &bytes).is_some());
    assert_eq!(output.finish_reason, FinishReason::EosToken);
    assert!(
        automaton.matches(&bytes),
        "{:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert!((2..=4).contains(&bytes.len()));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_json_schema_constraint_finishes_on_eos_with_a_valid_document() {
    // Deliberately bounded: a free integer can hit MaxNewTokens; the next test keeps that prefix case.
    let schema =
        r#"{"type":"object","properties":{"n":{"type":"integer","const":7}},"required":["n"]}"#;
    let automaton = crate::output_constraints::compile(
        &crate::output_constraints::OutputGrammar::JsonSchema(schema.into()),
        &crate::output_constraints::ConstraintBudgets::default(),
    )
    .expect("the schema compiles");
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::json_schema(schema),
                28,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    let bytes = fixture_output_bytes(&output.generated_token_ids)
        .expect("every emitted token is a byte token or EOS");
    assert!(
        automaton.run(automaton.start(), &bytes).is_some(),
        "emitted bytes left the grammar: {:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(output.finish_reason, FinishReason::EosToken);
    assert!(
        automaton.matches(&bytes),
        "the complete document must be accepted: {:?}",
        String::from_utf8_lossy(&bytes)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&bytes).expect("a finished output is JSON");
    assert!(document["n"].is_i64() || document["n"].is_u64());
    assert_eq!(document["n"], serde_json::json!(7));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_json_schema_constraint_ends_on_max_new_tokens_with_valid_prefix() {
    // Deliberately bounded to one token: this covers an incomplete valid prefix,
    // not the companion EOS/full-document case.
    let schema = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}"#;
    let automaton = crate::output_constraints::compile(
        &crate::output_constraints::OutputGrammar::JsonSchema(schema.into()),
        &crate::output_constraints::ConstraintBudgets::default(),
    )
    .expect("the schema compiles");
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::json_schema(schema),
                1,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    assert_eq!(output.finish_reason, FinishReason::MaxNewTokens);
    let bytes = fixture_output_bytes(&output.generated_token_ids)
        .expect("every emitted token is a byte token or EOS");
    assert!(!bytes.is_empty(), "the bounded run must emit a prefix");
    assert!(
        automaton.run(automaton.start(), &bytes).is_some(),
        "emitted bytes left the grammar: {:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(!automaton.matches(&bytes), "the prefix must be incomplete");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_constraint_with_no_valid_token_fails_with_a_structured_error() {
    // The first byte of "é" is not a whole-UTF-8 token in the byte fixture,
    // so no token can start the output.
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(
            constrained_request(crate::output_constraints::OutputConstraint::regex("é"), 4),
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("no unconstrained fallback is produced"));
    assert!(
        matches!(&error, InferenceApiError::GenerationFailed { reason } if reason.contains("no valid token")),
        "{error:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_unsupported_constraint_fails_with_a_structured_error() {
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(
            constrained_request(crate::output_constraints::OutputConstraint::regex("a."), 4),
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("the wildcard is refused"));
    assert!(
        matches!(&error, InferenceApiError::Unsupported { reason } if reason.contains("'.' wildcard")),
        "{error:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_constraint_is_refused_on_the_prefix_reuse_step_path() {
    let mut model = load_constraint_fixture_model();
    let mut request = constrained_request(
        crate::output_constraints::OutputConstraint::regex("[a-c]+"),
        4,
    );
    request.parameters.prefix_scope = Some("constraint-scope".into());
    let error = model
        .generate(request, None)
        .err()
        .unwrap_or_else(|| panic!("the step path refuses the constraint"));
    assert!(
        matches!(&error, InferenceApiError::Unsupported { reason } if reason.contains("step path")),
        "{error:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn the_fixture_vocabulary_maps_byte_tokens_and_refuses_special_and_partial_ones() {
    let tokenizer =
        crate::first_native_runtime::fixture::e2e_fixture_tokenizer().expect("fixture tokenizer");
    let vocabulary =
        crate::output_constraints::vocabulary_from_tokenizer(&tokenizer).expect("vocabulary");
    assert_eq!(vocabulary.len(), 258);
    assert_eq!(
        vocabulary.bytes(66),
        b"A",
        "token byte+1 emits the byte (66 is 65 = A)"
    );
    assert!(vocabulary.bytes(0).is_empty(), "EOS has no bytes");
    assert!(vocabulary.bytes(257).is_empty(), "BOS has no bytes");
    assert!(
        vocabulary.bytes(200).is_empty(),
        "a lone non-ASCII byte is not whole UTF-8"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_boolean_schema_finishes_with_a_document_that_validates() {
    let schema = r#"{"type":"boolean"}"#;
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::json_schema(schema),
                8,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    assert_eq!(output.finish_reason, FinishReason::EosToken);
    let bytes = fixture_output_bytes(&output.generated_token_ids).expect("byte tokens");
    let document: serde_json::Value = serde_json::from_slice(&bytes).expect("the output is JSON");
    assert!(document.is_boolean(), "{document}");
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_constraint_over_its_budget_is_a_structured_rejection() {
    let mut constraint = crate::output_constraints::OutputConstraint::regex("[a-c]{2,4}");
    constraint.budgets.max_dfa_states = 2;
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(constrained_request(constraint, 4), None)
        .err()
        .unwrap_or_else(|| panic!("the budget refuses the constraint"));
    assert!(
        matches!(&error, InferenceApiError::GenerationRejected { reason } if reason.contains("dfa states")),
        "{error:?}"
    );
}

// ---------------------------------------------------------------------------
// The EBNF kind (`enforce-precompiled-output-constraints` tasks 2.2 and 2.3)
// on the Qwen fixture, through the same request path and helpers as the
// regex and JSON Schema tests above.
// ---------------------------------------------------------------------------

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_ebnf_constraint_emits_only_grammar_tokens_and_finishes_on_eos() {
    let grammar = crate::output_constraints::OutputGrammar::Ebnf("s = \"a\" \"b\" ;".into());
    let automaton = crate::output_constraints::compile(
        &grammar,
        &crate::output_constraints::ConstraintBudgets::default(),
    )
    .expect("the grammar compiles");
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::ebnf("s = \"a\" \"b\" ;"),
                8,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    let bytes = fixture_output_bytes(&output.generated_token_ids)
        .expect("every emitted token is a byte token or EOS");
    // Every prefix of the output stays on the grammar, and the finished
    // output is the grammar's only word: in each state exactly one token is
    // allowed, so the loop emits "a", then "b", then EOS.
    assert!(
        automaton.run(automaton.start(), &bytes).is_some(),
        "emitted bytes left the grammar: {:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        automaton.matches(&bytes),
        "{:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(bytes.as_slice(), b"ab".as_slice());
    assert_eq!(output.finish_reason, FinishReason::EosToken);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_ebnf_alternation_constraint_finishes_on_eos() {
    let grammar =
        crate::output_constraints::OutputGrammar::Ebnf("s = \"a\" \"b\" | \"c\" ;".into());
    let automaton = crate::output_constraints::compile(
        &grammar,
        &crate::output_constraints::ConstraintBudgets::default(),
    )
    .expect("the grammar compiles");
    let mut model = load_constraint_fixture_model();
    let generation = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::ebnf("s = \"a\" \"b\" | \"c\" ;"),
                8,
            ),
            None,
        )
        .expect("constrained generation succeeds");
    let output = &generation.result.output;
    let bytes = fixture_output_bytes(&output.generated_token_ids)
        .expect("every emitted token is a byte token or EOS");
    // Both branches end in an accepting state with no continuation, so EOS
    // is the only allowed token there and the loop finishes on it.
    assert!(
        automaton.run(automaton.start(), &bytes).is_some(),
        "emitted bytes left the grammar: {:?}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        automaton.matches(&bytes),
        "{:?}",
        String::from_utf8_lossy(&bytes)
    );
    let text = String::from_utf8_lossy(&bytes);
    assert!(text == "ab" || text == "c", "unexpected output {text:?}");
    assert_eq!(output.finish_reason, FinishReason::EosToken);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_ebnf_unsupported_constraint_fails_with_a_structured_error() {
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::ebnf("s = s \"a\" | \"b\" ;"),
                4,
            ),
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("left recursion is refused"));
    assert!(
        matches!(&error, InferenceApiError::Unsupported { reason } if reason.contains("left recursion in rule `s`")),
        "{error:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_ebnf_constraint_over_its_budget_is_a_structured_rejection() {
    // A shared ConstraintBudgets knob, as the regex budget test above does.
    let mut shared = crate::output_constraints::OutputConstraint::ebnf("s = \"a\" \"b\" ;");
    shared.budgets.max_source_bytes = 8;
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(constrained_request(shared, 4), None)
        .err()
        .unwrap_or_else(|| panic!("the source-byte budget refuses the grammar"));
    assert!(
        matches!(&error, InferenceApiError::GenerationRejected { reason } if reason.contains("source bytes")),
        "{error:?}"
    );

    // The default GrammarBudgets rule limit (64) has no request knob:
    // 66 distinct rule names exceed it through the request path, as in
    // ebnf_default_rule_budget_is_enforced_through_the_shared_entry.
    let mut text = String::from("s = r0 ;\n");
    for index in 0..65 {
        text.push_str(&format!("r{index} = \"a\" ;\n"));
    }
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(
            constrained_request(crate::output_constraints::OutputConstraint::ebnf(text), 4),
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("the rule budget refuses the grammar"));
    assert!(
        matches!(&error, InferenceApiError::GenerationRejected { reason } if reason.contains("grammar rules")),
        "{error:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn qwen_fixture_ebnf_constraint_with_no_valid_token_fails_with_a_structured_error() {
    // The first byte of "é" (0xC3) is not a whole-UTF-8 token in the byte
    // fixture, so no token can start the output.
    let mut model = load_constraint_fixture_model();
    let error = model
        .generate(
            constrained_request(
                crate::output_constraints::OutputConstraint::ebnf("s = \"é\" ;"),
                4,
            ),
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("no unconstrained fallback is produced"));
    assert!(
        matches!(&error, InferenceApiError::GenerationFailed { reason } if reason.contains("no valid token")),
        "{error:?}"
    );
}

#[test]
fn a_provider_answers_only_for_a_weight_it_holds_and_can_measure() {
    use crate::{KvStorePrecision, ProviderExecutionApi, ReferenceCpuExecutor, TensorResourceId};

    let id = TensorResourceId::new("weight");
    assert_eq!(MockKernelExecutor::new().stored_weight_bytes(&id), None);
    let cpu = ReferenceCpuExecutor::new();
    let answer = || ProviderExecutionApi::stored_weight_bytes(&cpu, &id);
    assert_eq!(answer(), None);
    // A compact KV store is not a weight.
    assert!(cpu.write_zeroed_kv_store(&id, &[4, 32], KvStorePrecision::Tq4, 32));
    assert_eq!(answer(), None);
}

/// Two stored weights, `a` and `b`, of two bytes each.
fn two_stored_weights() -> crate::weight_storage::WeightStorageReport {
    use crate::weight_storage::{WeightStorage, WeightStorageForm, WeightStorageReport};
    let mut storage = WeightStorageReport::default();
    for name in ["a", "b"] {
        let form = WeightStorageForm::FullPrecision;
        storage.record(name.into(), WeightStorage { form, bytes: 2 });
    }
    storage
}

#[test]
fn a_weight_with_no_binding_is_a_structured_error_not_a_silent_gap() {
    let storage = two_stored_weights();
    let bindings = BTreeMap::from([
        ("a".to_string(), TensorResourceId::new("resource-a")),
        ("b".to_string(), TensorResourceId::new("resource-b")),
    ]);
    let report = held_weight_report(&storage, &bindings, |_| Some(1)).expect("both bound");
    assert_eq!(report.held_bytes(), Some(2));
    assert_eq!(report.not_reported(), 0);

    // Not loaded: `b` has no resource, which is an error, not "not reported".
    let unbound = BTreeMap::from([("a".to_string(), TensorResourceId::new("resource-a"))]);
    let error = held_weight_report(&storage, &unbound, |_| Some(1)).expect_err("b is not loaded");
    assert!(
        matches!(&error, InferenceApiError::ModelInstanceNotReady { reason } if reason.contains("'b'")),
        "{error:?}"
    );
}

#[test]
fn a_provider_that_does_not_hold_a_bound_weight_reports_it_as_not_reported() {
    let storage = two_stored_weights();
    let bindings = BTreeMap::from([
        ("a".to_string(), TensorResourceId::new("resource-a")),
        ("b".to_string(), TensorResourceId::new("resource-b")),
    ]);
    // The Provider answers for `a` only: `b` is silent, which is not an error.
    let report = held_weight_report(&storage, &bindings, |resource| {
        (resource.as_str() == "resource-a").then_some(1)
    })
    .expect("both bound");
    assert_eq!(report.held_bytes(), Some(1));
    assert_eq!(report.not_reported(), 1);
}

/// Streams a greedy generation that may only emit `allowed` tokens (the
/// synthetic model picks among them), returning its generated tokens and every
/// event delivered.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn stream_restricted_to(
    model: &mut ProductionLoadedModel,
    allowed: &[TokenId],
) -> (Vec<TokenId>, Vec<GenerationStreamEvent>) {
    let mut parameters = GenerationParameters::greedy();
    parameters.allowed_token_ids = Some(allowed.to_vec());
    let request = ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(vec![5, 6, 7]),
        parameters,
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(allowed.len()),
        max_generation_millis: None,
    };
    let mut events = Vec::new();
    let generation = model
        .generate_streaming(request, None, &mut |event| {
            events.push(event);
            std::ops::ControlFlow::Continue(())
        })
        .expect("streaming generation succeeds");
    (generation.result.output.generated_token_ids, events)
}

/// The text the events carry, in delivery order.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn streamed_text(events: &[GenerationStreamEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            GenerationStreamEvent::Token { text_delta, .. }
            | GenerationStreamEvent::Finished { text_delta, .. } => text_delta.clone(),
        })
        .collect()
}

/// U+00E1 (`á`, bytes C3 A1) generated as two byte tokens. The
/// first token leaves the character incomplete, so it carries nothing; the
/// second completes it and carries it whole.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_character_spanning_two_tokens_is_delivered_whole_by_the_second() {
    let mut model = lossy_fixture_model();
    // Byte b is token b + 1 in the fixture tokenizer.
    let (lead, continuation) = (0xC3 + 1, 0xA1 + 1);
    let (tokens, events) = stream_restricted_to(&mut model, &[lead, continuation]);
    assert_eq!(tokens, vec![lead, continuation], "the premise: C3 then A1");
    match events.as_slice() {
        [
            GenerationStreamEvent::Token {
                token_id: first,
                text_delta: first_delta,
            },
            GenerationStreamEvent::Token {
                token_id: second,
                text_delta: second_delta,
            },
            GenerationStreamEvent::Finished {
                text_delta: end,
                finish_reason,
                ..
            },
        ] => {
            assert_eq!((*first, *second), (lead, continuation));
            assert_eq!(
                first_delta, &None,
                "the incomplete character is not delivered"
            );
            assert_eq!(second_delta.as_deref(), Some("\u{e1}"));
            assert_eq!(end, &None);
            assert_eq!(finish_reason, &FinishReason::MaxNewTokens);
        }
        other => panic!("unexpected events: {other:?}"),
    }
    assert_eq!(
        streamed_text(&events),
        "\u{e1}",
        "the deltas join to the text"
    );
}

/// A tokenizer that decodes the bytes of its tokens lossily, as a Hugging
/// Face decoder does: an incomplete character decodes to U+FFFD until the
/// token that completes it. The byte fixture's decoder reports the incomplete
/// bytes as an error instead, so the streaming path never sees U+FFFD from it.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
struct LossyByteTokenizer(FixtureTokenizer);

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl crate::tokenizer::Tokenizer for LossyByteTokenizer {
    fn metadata(&self) -> &crate::tokenizer::TokenizerMetadata {
        self.0.metadata()
    }

    fn encode(
        &self,
        input: crate::tokenizer::EncodeInput,
    ) -> Result<crate::tokenizer::EncodeOutput, crate::tokenizer::TokenizerError> {
        self.0.encode(input)
    }

    fn decode(
        &self,
        input: crate::tokenizer::DecodeInput,
    ) -> Result<crate::tokenizer::DecodeOutput, crate::tokenizer::TokenizerError> {
        let bytes: Vec<u8> = input
            .token_ids
            .iter()
            .filter_map(|id| id.checked_sub(1))
            .filter_map(|id| u8::try_from(id).ok())
            .collect();
        Ok(crate::tokenizer::DecodeOutput {
            text: String::from_utf8_lossy(&bytes).into_owned(),
            consumed_token_count: input.token_ids.len(),
            pending_partial_state: None,
            diagnostics: Vec::new(),
        })
    }
}

/// The fixture's model, decoding its tokens with [`LossyByteTokenizer`].
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn lossy_fixture_model() -> ProductionLoadedModel {
    let (mut fixture, payload_source) = production_shaped_canonical_fixture();
    let metadata = fixture.tokenizer.metadata().clone();
    fixture.tokenizer = FixtureTokenizer::wrapping(
        metadata,
        Arc::new(LossyByteTokenizer(fixture.tokenizer.clone())),
    );
    ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .unwrap()
}

/// A generation that ends before the token completing its character: the
/// character is incomplete, so no `Token` event carries it and the `Finished`
/// event does, as U+FFFD.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_generation_ending_in_an_incomplete_character_carries_replacement_in_finished() {
    let mut model = lossy_fixture_model();
    // The first byte of a two-byte character, and nothing after it.
    let lead = 0xC3 + 1;
    let (tokens, events) = stream_restricted_to(&mut model, &[lead]);
    assert_eq!(tokens, vec![lead], "the premise: a lone C3");
    match events.as_slice() {
        [
            GenerationStreamEvent::Token {
                text_delta: None, ..
            },
            GenerationStreamEvent::Finished {
                text_delta: end, ..
            },
        ] => assert_eq!(end.as_deref(), Some("\u{fffd}")),
        other => panic!("unexpected events: {other:?}"),
    }
    assert_eq!(
        streamed_text(&events),
        "\u{fffd}",
        "the deltas join to the text"
    );
}

/// The fixture's model, decoding its tokens with the strict byte fixture: an
/// incomplete or invalid byte sequence is a decode error, not U+FFFD.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn strict_fixture_model() -> ProductionLoadedModel {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .unwrap()
}

/// The strict byte fixture cannot decode a lone lead byte as text, yet the
/// generation still carries it as U+FFFD in `Finished`, as a Hugging Face
/// decoder would.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_strict_tokenizer_generation_ending_in_an_incomplete_character_carries_replacement() {
    let mut model = strict_fixture_model();
    let lead = 0xC3 + 1;
    let (tokens, events) = stream_restricted_to(&mut model, &[lead]);
    assert_eq!(tokens, vec![lead], "the premise: a lone C3");
    match events.as_slice() {
        [
            GenerationStreamEvent::Token {
                text_delta: None, ..
            },
            GenerationStreamEvent::Finished {
                text_delta: end, ..
            },
        ] => assert_eq!(end.as_deref(), Some("\u{fffd}")),
        other => panic!("unexpected events: {other:?}"),
    }
}

/// An invalid byte in the middle of a generation: the strict byte fixture
/// cannot decode the tokens from it on, but the stream keeps delivering, so
/// the byte after it still carries its text.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_stream_survives_an_invalid_byte_in_the_middle_of_a_generation() {
    let mut model = strict_fixture_model();
    // `a`, then the invalid byte FF, then `b`.
    let (a, invalid, b) = (0x61 + 1, 0xFF + 1, 0x62 + 1);
    let (tokens, events) = stream_restricted_to(&mut model, &[a, invalid, b]);
    assert_eq!(tokens, vec![a, invalid, b], "the premise: a, FF, b");
    match events.as_slice() {
        [
            GenerationStreamEvent::Token {
                text_delta: first_delta,
                ..
            },
            GenerationStreamEvent::Token {
                text_delta: second_delta,
                ..
            },
            GenerationStreamEvent::Token {
                text_delta: third_delta,
                ..
            },
            GenerationStreamEvent::Finished {
                text_delta: end, ..
            },
        ] => {
            assert_eq!(first_delta.as_deref(), Some("a"));
            assert_eq!(second_delta, &None, "FF alone is an incomplete character");
            assert_eq!(third_delta.as_deref(), Some("\u{fffd}b"));
            assert_eq!(end, &None);
        }
        other => panic!("unexpected events: {other:?}"),
    }
    assert_eq!(streamed_text(&events), "a\u{fffd}b");
}
