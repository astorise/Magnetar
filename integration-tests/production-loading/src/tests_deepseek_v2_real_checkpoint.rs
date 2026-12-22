//! `qualify-real-checkpoint-performance` A02, issue #198's remaining
//! acceptance item: the real DeepSeek-V2-Lite-Chat checkpoint against a
//! `transformers` reference corpus computed on the original Hugging Face
//! weights.
//!
//! The two sides run different formats of the same model, and the
//! comparison says so:
//! - the reference (`fixtures/qualification/deepseek-v2-lite-chat-8586474-transformers-bf16.json`)
//!   is produced independently of Magnetar by
//!   `tools/qualification/deepseek_v2_real_reference_logits.py`, which runs
//!   `transformers` 5.23's `DeepseekV2ForCausalLM` on the pinned
//!   `deepseek-ai/DeepSeek-V2-Lite-Chat` BF16 bundle (about 31.4 GB, sharded
//!   across Devices with accelerate), greedy, recomputing the whole sequence
//!   at every step;
//! - the candidate is the pinned `Q8_0` GGUF export
//!   (`legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF`), ingested through the
//!   real `GgufIngestor` and loaded with the DeepSeek Model Component its
//!   family selects -- 27 layers of multi-head latent attention, YaRN, a
//!   dense first layer, then 64 routed experts (top 6) beside 2 shared ones.
//!
//! Because the weights differ by the Q8_0 quantization (and the reference
//! computes in BF16), the comparison uses
//! `compare_logit_references_across_formats` under a profile whose tolerance
//! covers that rounding; identical greedy tokens are still required at every
//! step. Both checkpoint identities stay recorded in the two documents.
//!
//! Runner evidence (run 50766931858, arc-gpu-magnetar): the reference
//! generates [8913, 13, 185, 185, 40619, 317, 254, 6077] over the 8 steps
//! and the candidate matches it token for token on CUDA (multi-Device) and
//! cpu-native, max |logit difference| 3.806e-1 on both, within the
//! provisional 0.5 screening profile.
//!
//! Status of that profile: `q8_0-gguf-vs-hf-bf16-v1` and its 0.5
//! `max_abs_logit_difference` are a PROVISIONAL screening tolerance, not a
//! qualification threshold. The 0.5 was tightened from a 1.0 placeholder to
//! sit just above the single measured 3.806e-1 of run 50766931858; no owner
//! decision (A3-A6) ratified it, and a passing run ticks no task in
//! `qualify-real-checkpoint-performance`. The owner-decision A3 gates
//! (identical greedy tokens over 128 new tokens and the pinned-perplexity
//! delta) and the A08 downstream-quality and lifecycle gates remain open;
//! this 8-step token-identity comparison is screening evidence only.
//!
//! To run:
//! 1. Download `DeepSeek-V2-Lite-Chat.Q8_0.gguf` from
//!    `legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF` at the pinned revision
//!    into a directory as `model.gguf` (16.7 GB).
//! 2. `MAGNETAR_DEEPSEEK_V2_LITE_GGUF_Q8_0_REAL_CHECKPOINT_DIR=<that directory>`,
//!    and optionally `MAGNETAR_DEEPSEEK_V2_LITE_REFERENCE_CORPUS` (defaults
//!    to the checked-in corpus), `MAGNETAR_QUALIFICATION_PROVIDERS`
//!    (comma-separated among `cuda` and `cpu-native`; default `cuda,cpu-native`),
//!    `MAGNETAR_CUDA_DEVICES` (GPU ordinals for one multi-Device CUDA
//!    Provider) and `MAGNETAR_QUALIFICATION_REQUIRE_CUDA=1`.
//! 3. `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!      deepseek_v2_lite_real_checkpoint -- --include-ignored --nocapture`

use crate::test_support::real_component_for_architecture_family;
use magnetar_inference_qualification::campaign::CheckpointIdentity;
use magnetar_inference_qualification::numerics::{
    LogitRecorder, LogitReference, NumericalProfile, compare_logit_references_across_formats,
};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, SpecialTokenKind, Tokenizer};
use magnetar_runtime::{
    GenerationParameters, ModelArtifactSource, ProductionGenerationRequest, ProductionLoadedModel,
    PromptInput, Provider, StopConditions, production_model_fixture,
};
use std::{fs, ops::ControlFlow, path::PathBuf, sync::Arc};

/// `legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF`'s exact pinned commit:
/// llama.cpp's May 2024 exports of `deepseek-ai/DeepSeek-V2-Lite-Chat`.
const GGUF_REPO: &str = "legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF";
const GGUF_REVISION: &str = "b6350f4c672640e949652ae480226b25deb88091";
/// `DeepSeek-V2-Lite-Chat.Q8_0.gguf`'s sha256 (16,702,517,568 bytes) at that
/// revision, as Hugging Face declares it: every matrix `Q8_0`.
const GGUF_SHA256: &str = "sha256:458d8dbb5c64109623751f3c7e691f285770a6521bf06bf86172980b995b3bde";

/// The reference corpus's checkpoint: the original BF16 Hugging Face bundle
/// the reference was computed on.
const HF_REPO: &str = "deepseek-ai/DeepSeek-V2-Lite-Chat";
const HF_REVISION: &str = "85864749cd611b4353ce1decdb286193298f64c7";

const PROMPT: &str = "The capital of France is";

fn corpus_path() -> PathBuf {
    std::env::var_os("MAGNETAR_DEEPSEEK_V2_LITE_REFERENCE_CORPUS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/qualification/deepseek-v2-lite-chat-8586474-transformers-bf16.json")
        })
}

/// The cross-format profile: the candidate reads the Q8_0 GGUF, the
/// reference computed on the original BF16 weights in BF16, so the tolerance
/// covers the quantization and the reference's own rounding. Measured on
/// this pinned pair on the GPU runner (run 50766931858): max |logit
/// difference| 3.806e-1 on both CUDA and cpu-native with identical greedy
/// tokens over the 8 steps; the tolerance keeps headroom over that.
/// PROVISIONAL screening only, not a qualification threshold: the 0.5 is
/// anchored to that single measurement (tightened from a 1.0 placeholder)
/// and no owner decision A3-A6 ratified it; a passing run ticks no task.
/// See this file's module doc for the open A3 and A08 gates.
fn cross_format_profile() -> NumericalProfile {
    NumericalProfile {
        name: "q8_0-gguf-vs-hf-bf16-v1".into(),
        dtype: "bf16".into(),
        max_abs_logit_difference: 0.5,
        require_identical_tokens: true,
        compared_top_k: 8,
    }
}

/// `MAGNETAR_QUALIFICATION_PROVIDERS` (default: CUDA and the optimized CPU
/// Provider); `cuda` is skipped without a CUDA Device unless
/// `MAGNETAR_QUALIFICATION_REQUIRE_CUDA=1`. `MAGNETAR_CUDA_DEVICES` lists
/// GPU ordinals for one multi-Device CUDA Provider. The Reference CPU
/// Provider is not selectable: its f32 copy of the weights needs about
/// 63 GB.
fn providers() -> Vec<(&'static str, Arc<dyn Provider>)> {
    let selection = std::env::var("MAGNETAR_QUALIFICATION_PROVIDERS")
        .unwrap_or_else(|_| "cuda,cpu-native".into());
    let require_cuda = std::env::var("MAGNETAR_QUALIFICATION_REQUIRE_CUDA").as_deref() == Ok("1");
    let mut providers: Vec<(&'static str, Arc<dyn Provider>)> = Vec::new();
    for name in selection
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        match name {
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
            other => panic!(
                "MAGNETAR_QUALIFICATION_PROVIDERS names unknown or unsupported Provider {other:?} \
                 (this checkpoint selects among cuda and cpu-native)"
            ),
        }
    }
    providers
}

#[test]
#[ignore = "holds a 16.7 GB real checkpoint; manual or nightly qualification only"]
fn deepseek_v2_lite_real_checkpoint_logits_match_the_transformers_corpus() {
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_DEEPSEEK_V2_LITE_GGUF_Q8_0_REAL_CHECKPOINT_DIR").expect(
            "MAGNETAR_DEEPSEEK_V2_LITE_GGUF_Q8_0_REAL_CHECKPOINT_DIR names the directory holding \
             the pinned DeepSeek-V2-Lite-Chat Q8_0 GGUF as model.gguf",
        ),
    );
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::HuggingFace(format!("{GGUF_REPO}@{GGUF_REVISION}")),
        dir.clone(),
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("the real quantized GGUF file ingests");
    assert_eq!(
        ingested.manifest.id.digest.value, GGUF_SHA256,
        "the downloaded model.gguf does not match revision {GGUF_REVISION}'s declared content \
         digest -- re-download it"
    );
    let family = ingested.manifest.architecture.family.clone();
    let component = real_component_for_architecture_family(&family);
    let vocab_size = ingested
        .manifest
        .architecture_config
        .as_ref()
        .expect("architecture config was normalized")
        .vocab_size;
    let tokenizer = magnetar_loader_gguf::load_gguf_tokenizer(
        &source,
        format!("{}-tokenizer", ingested.manifest.id.name.as_str()),
        Some(vocab_size),
    )
    .expect("the real tokenizer builds from the checkpoint's own embedded vocabulary");
    // The way production encodes a plain-text prompt: the declared
    // beginning-of-sequence token first, then the raw encoding.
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
    assert_eq!(corpus.checkpoint.name, HF_REPO);
    assert_eq!(
        corpus.checkpoint.revision.as_deref(),
        Some(HF_REVISION),
        "the corpus is bound to the pinned Hugging Face bundle"
    );
    let tokenizer_metadata = tokenizer.metadata().clone();
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    // The candidate's own identity: the quantized GGUF, distinct from the
    // reference's BF16 bundle by design (see this file's module doc).
    let checkpoint = CheckpointIdentity {
        name: GGUF_REPO.into(),
        revision: Some(GGUF_REVISION.into()),
        weights_digest: Some(GGUF_SHA256.into()),
        digest_verified: true,
    };
    let profile = cross_format_profile();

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
        let comparison = compare_logit_references_across_formats(&corpus, &captured, &profile);
        eprintln!(
            "[{name}] family {family}, max |logit diff| vs transformers (HF BF16): {:.3e} over \
             {} steps in {elapsed:.1?}; tokens {:?} (reference {:?})",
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
