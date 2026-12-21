//! `qualify-real-checkpoint-performance` A02, issue #187's last acceptance
//! item: the real Gemma 4 E2B instruct checkpoint, pinned by revision and
//! content digest, against a checked-in `transformers` reference corpus --
//! the same weights on both sides, so the comparison tests the Runtime's
//! handling of the model, not a quantization error.
//!
//! The corpus (`fixtures/qualification/gemma4-e2b-it-4adf157-transformers-f32.json`)
//! is produced independently of Magnetar by
//! `tools/qualification/gemma4_real_reference_logits.py`, which runs
//! `transformers` 5.23's `Gemma4ForCausalLM` in float32 on the pinned
//! `google/gemma-4-E2B-it` bundle, greedy, recomputing the whole sequence at
//! every step. Magnetar ingests the same bundle through the real
//! `HuggingFaceIngestor` (the vision and audio towers are left out of the
//! inventory), loads it with the Gemma 4 Model Component its family selects
//! and generates one prefill plus decode steps that carry the KV cache,
//! the shared-KV layers' history and the per-layer input tables.
//!
//! To run:
//! 1. Download `config.json`, `tokenizer.json`, `tokenizer_config.json` and
//!    `model.safetensors` from `google/gemma-4-E2B-it` at the pinned
//!    revision into one directory (about 10.2 GB).
//! 2. `MAGNETAR_GEMMA4_E2B_HF_REAL_CHECKPOINT_DIR=<that directory>`, and
//!    optionally `MAGNETAR_GEMMA4_E2B_REFERENCE_CORPUS` (defaults to the
//!    checked-in corpus), `MAGNETAR_QUALIFICATION_PROVIDERS` (comma-separated
//!    among `reference-cpu`, `cpu-native` and `cuda`; default `cpu-native`),
//!    `MAGNETAR_CUDA_DEVICES` (GPU ordinals for one multi-Device CUDA
//!    Provider) and `MAGNETAR_QUALIFICATION_REQUIRE_CUDA=1`.
//! 3. `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!      gemma4_e2b_real_checkpoint -- --include-ignored --nocapture`
//!
//! Neither extra Provider fits this repository's GPU runner: CUDA admits
//! the BF16 weights at 4 bytes per value (~20.2 GB), over the two 12 GB
//! Devices' placement budget (run 50766931858 refused the load), and
//! reference-cpu's f32 copy (~20.5 GB) OOM-killed the 31 GB host (exit 137,
//! run 50773442428). Both pass on larger hosts: reference-cpu measured
//! 9.758e-3 with identical tokens on the development workstation, and
//! cpu-native measured 9.879e-3 on the runner itself. Real-weight CUDA
//! coverage for this family is the QAT Q4_0 GGUF generation smoke test.

use crate::test_support::real_component_for_architecture_family;
use crate::tests_real_checkpoint_smoke::{RealCheckpointProfile, verified_profile_source};
use magnetar_inference_qualification::campaign::CheckpointIdentity;
use magnetar_inference_qualification::numerics::{
    LogitRecorder, LogitReference, NumericalProfile, compare_logit_references,
};
use magnetar_loader_huggingface::{
    HuggingFaceIngestor, HuggingFaceTokenizer, parse_tokenizer_config,
};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::ProductionModelArtifactIngestor;
use magnetar_runtime::tokenizer::{EncodeInput, SpecialTokenKind, Tokenizer};
use magnetar_runtime::{
    GenerationParameters, ProductionGenerationRequest, ProductionLoadedModel, PromptInput,
    Provider, ReferenceCpuProvider, StopConditions, production_model_fixture,
};
use std::{fs, ops::ControlFlow, path::PathBuf, sync::Arc};

/// <https://huggingface.co/google/gemma-4-E2B-it/commit/4adf15748de9e1a0097b6274cee9c15836c41c37>:
/// the any-to-any E2B instruct export -- 35 text layers (a full-attention
/// layer every fifth), sliding and full head widths of 256 and 512, shared
/// KV on 20 layers, per-layer input tables of 262,144 rows, the logit
/// soft-cap -- beside its vision and audio towers, which the loader leaves
/// out. `model.safetensors`' sha256 at that revision, as the Hub declares it.
const GEMMA4_E2B_IT: RealCheckpointProfile = RealCheckpointProfile {
    id: "gemma4-e2b-it",
    repo: "google/gemma-4-E2B-it",
    revision: "4adf15748de9e1a0097b6274cee9c15836c41c37",
    weights_sha256: "sha256:2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550",
    vocab_size: 262_144,
};
const PROMPT: &str = "The capital of France is";

fn corpus_path() -> PathBuf {
    std::env::var_os("MAGNETAR_GEMMA4_E2B_REFERENCE_CORPUS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/qualification/gemma4-e2b-it-4adf157-transformers-f32.json")
        })
}

/// `MAGNETAR_QUALIFICATION_PROVIDERS` (default: the optimized CPU Provider,
/// the only one that fits the GPU runner; `reference-cpu` and `cuda` are
/// selectable on larger hosts); `cuda` is skipped without a CUDA Device
/// unless `MAGNETAR_QUALIFICATION_REQUIRE_CUDA=1`. `MAGNETAR_CUDA_DEVICES`
/// lists GPU ordinals for one multi-Device CUDA Provider.
fn providers() -> Vec<(&'static str, Arc<dyn Provider>)> {
    let selection =
        std::env::var("MAGNETAR_QUALIFICATION_PROVIDERS").unwrap_or_else(|_| "cpu-native".into());
    let require_cuda = std::env::var("MAGNETAR_QUALIFICATION_REQUIRE_CUDA").as_deref() == Ok("1");
    let mut providers: Vec<(&'static str, Arc<dyn Provider>)> = Vec::new();
    for name in selection
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        match name {
            "reference-cpu" => {
                providers.push(("reference-cpu", Arc::new(ReferenceCpuProvider::new())))
            }
            "cpu-native" => {
                use magnetar_provider_cpu::native::{NativeCpuExecutor, NativeCpuProvider};
                providers.push((
                    "cpu-native",
                    Arc::new(NativeCpuProvider::with_executor(
                        NativeCpuExecutor::with_settings(true, false, 4),
                    )),
                ))
            }
            "cuda" => {
                let ordinals: Option<Vec<usize>> =
                    std::env::var("MAGNETAR_CUDA_DEVICES").ok().map(|list| {
                        list.split(',')
                            .map(|ordinal| {
                                ordinal
                                    .trim()
                                    .parse()
                                    .expect("MAGNETAR_CUDA_DEVICES lists GPU ordinals")
                            })
                            .collect()
                    });
                let (cuda, available): (Arc<dyn Provider>, bool) = match ordinals {
                    Some(ordinals) => {
                        let multi = magnetar_provider_cuda::multi::CudaMultiProvider::for_devices(
                            &ordinals,
                            "magnetar:provider/cuda",
                        );
                        let available = multi.is_available();
                        (Arc::new(multi), available)
                    }
                    None => {
                        let single = magnetar_provider_cuda::CudaProvider::new();
                        let available = single.is_available();
                        (Arc::new(single), available)
                    }
                };
                if available {
                    assert_eq!(
                        std::env::var("MAGNETAR_CUDA_INT8_ACTIVATIONS").as_deref(),
                        Ok("0"),
                        "run the CUDA comparison with MAGNETAR_CUDA_INT8_ACTIVATIONS=0: int8 \
                         activations round beyond the comparison's tolerance"
                    );
                    providers.push(("cuda", cuda));
                } else {
                    assert!(
                        !require_cuda,
                        "MAGNETAR_QUALIFICATION_REQUIRE_CUDA=1 but no CUDA Device"
                    );
                    eprintln!("CUDA comparison skipped: no CUDA-capable Device");
                }
            }
            other => panic!("MAGNETAR_QUALIFICATION_PROVIDERS names unknown Provider {other:?}"),
        }
    }
    providers
}

#[test]
#[ignore = "holds a 10.2 GB real checkpoint; manual or nightly qualification only"]
fn gemma4_e2b_real_checkpoint_logits_match_the_transformers_corpus() {
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_GEMMA4_E2B_HF_REAL_CHECKPOINT_DIR").expect(
            "MAGNETAR_GEMMA4_E2B_HF_REAL_CHECKPOINT_DIR names the pinned google/gemma-4-E2B-it \
         directory (config.json, tokenizer.json, tokenizer_config.json, model.safetensors)",
        ),
    );
    let source = verified_profile_source(&dir, &GEMMA4_E2B_IT);
    let ingested = HuggingFaceIngestor::new()
        .ingest(&source)
        .expect("the real Gemma 4 E2B bundle ingests");
    let family = ingested.manifest.architecture.family.clone();
    assert_eq!(family, "gemma4", "the bundle declares the gemma4 family");
    let config = ingested.manifest.architecture_config.clone().unwrap();
    assert_eq!(config.num_hidden_layers, 35);
    let component = real_component_for_architecture_family(&family);
    let tokenizer_config =
        parse_tokenizer_config(&fs::read(dir.join("tokenizer_config.json")).unwrap()).unwrap();
    let tokenizer = HuggingFaceTokenizer::from_bytes(
        &fs::read(dir.join("tokenizer.json")).unwrap(),
        Some(&tokenizer_config),
        GEMMA4_E2B_IT.id,
        Some(GEMMA4_E2B_IT.vocab_size),
    )
    .unwrap();
    // The way production encodes a plain-text prompt: the declared
    // beginning-of-sequence token first (this tokenizer's own
    // post-processor adds none; without it the instruct checkpoint
    // degenerates into repeating the prompt), then the raw encoding.
    let mut prompt_token_ids: Vec<u32> = tokenizer
        .metadata()
        .special_token(SpecialTokenKind::Bos)
        .map(|bos| vec![bos.id])
        .unwrap_or_default();
    prompt_token_ids.extend(
        tokenizer
            .encode(EncodeInput::new(PROMPT))
            .expect("the prompt encodes")
            .token_ids,
    );
    let corpus: LogitReference =
        serde_json::from_slice(&fs::read(corpus_path()).expect("the corpus is readable"))
            .expect("the corpus parses");
    assert_eq!(
        corpus.prompt_token_ids, prompt_token_ids,
        "the corpus prompt is the checkpoint's own encoding of the prompt, BOS first"
    );
    assert_eq!(
        corpus.checkpoint.weights_digest.as_deref(),
        Some(GEMMA4_E2B_IT.weights_sha256),
        "the corpus is bound to the pinned checkpoint"
    );
    assert_eq!(corpus.checkpoint.name, GEMMA4_E2B_IT.repo);
    assert_eq!(
        corpus.checkpoint.revision.as_deref(),
        Some(GEMMA4_E2B_IT.revision)
    );
    let tokenizer_metadata = tokenizer.metadata().clone();
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let checkpoint = CheckpointIdentity {
        name: GEMMA4_E2B_IT.repo.into(),
        revision: Some(GEMMA4_E2B_IT.revision.into()),
        weights_digest: Some(GEMMA4_E2B_IT.weights_sha256.into()),
        digest_verified: true,
    };
    let profile = NumericalProfile::f32_cross_provider();

    let mut diverged = Vec::new();
    for (name, provider) in providers() {
        let fixture = production_model_fixture(
            ingested.manifest.clone(),
            tokenizer_metadata.clone(),
            Arc::clone(&tokenizer),
        )
        .unwrap();
        let mut model = ProductionLoadedModel::load_with_component(
            fixture,
            ingested.payload_source.as_ref(),
            trust_store.clone(),
            provider,
            Some(component.clone()),
        )
        .expect("the real checkpoint loads");
        let started = std::time::Instant::now();
        let mut recorder = LogitRecorder::default();
        let outcome = model
            .generate_streaming_with_logits(
                ProductionGenerationRequest {
                    prompt: PromptInput::TokenIds(prompt_token_ids.clone()),
                    parameters: GenerationParameters::greedy(),
                    stop_conditions: StopConditions::default(),
                    max_new_tokens: Some(corpus.steps.len()),
                    max_generation_millis: None,
                },
                None,
                &mut |_| ControlFlow::Continue(()),
                &mut |logits| recorder.observe(logits),
            )
            .expect("generation with logit capture succeeds");
        let elapsed = started.elapsed();
        let captured = recorder.finish(
            checkpoint.clone(),
            name,
            "f32",
            prompt_token_ids.clone(),
            outcome.result.output.generated_token_ids.clone(),
        );
        let comparison = compare_logit_references(&corpus, &captured, &profile);
        eprintln!(
            "[{name}] max |logit diff| vs transformers: {:.3e} over {} steps in {elapsed:.1?}; \
             tokens {:?} (reference {:?})",
            comparison.max_abs_difference,
            comparison.steps.len(),
            captured.generated_token_ids,
            corpus.generated_token_ids,
        );
        if !comparison.passed() {
            diverged.push(format!("{name}: {:?}", comparison.failures));
        }
        model.unload().unwrap();
    }
    assert!(
        diverged.is_empty(),
        "diverged from transformers: {diverged:#?}"
    );
}
