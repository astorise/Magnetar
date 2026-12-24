//! Real, public GGUF checkpoint smoke tests, pinned by exact revision and
//! content digest -- not the tiny synthetic bundle
//! `tests_gguf_loading_e2e.rs` uses for per-PR speed. Two variants of the
//! same real `Qwen2.5-0.5B-Instruct` checkpoint: an unquantized F16
//! export, and a genuinely `Q8_0`-quantized export (the real target
//! `resolve-gguf-quantized-projection-transpose-sequencing` exists for --
//! before that fix, every projection weight in the quantized export would
//! have been rejected structurally). Both run through the full production
//! pipeline, so both are `#[ignore]`d by default and meant for a manual or
//! nightly run, never per-PR -- mirrors `tests_real_checkpoint_smoke.rs`'s
//! own rationale exactly.
//!
//! To run the unquantized export:
//! 1. `curl -L "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/<revision>/qwen2.5-0.5b-instruct-fp16.gguf" -o DIR/model.gguf`
//! 2. `MAGNETAR_QWEN_GGUF_REAL_CHECKPOINT_DIR=<that directory>`
//! 3. `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!      real_public_gguf_checkpoint -- --include-ignored --nocapture`
//!
//! To run the `Q8_0`-quantized export instead, substitute
//! `qwen2.5-0.5b-instruct-q8_0.gguf` and
//! `MAGNETAR_QWEN_GGUF_Q8_0_REAL_CHECKPOINT_DIR`, and filter on
//! `real_public_q8_0_gguf_checkpoint` instead.
//!
//! Both tests verify the downloaded file's real sha256 against the digest
//! this revision declares (a download/CDN-tamper check, independent of
//! and prior to the Runtime's own trust-store evaluation, which only ever
//! trusts a digest each test computed itself from the *ingested* manifest
//! -- Decision 2 still holds).

use crate::test_support::register_real_qwen_component;
use magnetar_loader_gguf::{GgufIngestor, GgufTokenizer};
use magnetar_runtime::model::{ModelDigest, ModelTrustStore};
use magnetar_runtime::production_model_ingestion::{
    ProductionIngestionResult, ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{ModelArtifactSource, production_model_fixture};
use magnetar_runtime::{
    packed_weight::PackedWeightFormat,
    weight_storage::{WeightStorageForm, WeightStorageReport},
};
use std::{fs, path::PathBuf, sync::Arc, time::Instant};

/// `Qwen/Qwen2.5-0.5B-Instruct-GGUF`'s exact pinned commit on Hugging
/// Face: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/commit/9217f5db79a29953eb74d5343926648285ec7e67>.
pub(crate) const CHECKPOINT_REVISION: &str = "9217f5db79a29953eb74d5343926648285ec7e67";
/// `qwen2.5-0.5b-instruct-fp16.gguf`'s real sha256 at that exact
/// revision, computed from the real downloaded bytes and verified before
/// this test trusts them at all.
pub(crate) const CHECKPOINT_SHA256: &str =
    "sha256:8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc";

fn checkpoint_dir() -> Option<PathBuf> {
    std::env::var_os("MAGNETAR_QWEN_GGUF_REAL_CHECKPOINT_DIR").map(PathBuf::from)
}

fn require_checkpoint_dir() -> PathBuf {
    checkpoint_dir().unwrap_or_else(|| {
        panic!(
            "MAGNETAR_QWEN_GGUF_REAL_CHECKPOINT_DIR is not set. Download Qwen/Qwen2.5-0.5B-\
             Instruct-GGUF revision {CHECKPOINT_REVISION}'s qwen2.5-0.5b-instruct-fp16.gguf into \
             a directory as 'model.gguf' and set that env var to it before running this test \
             with --include-ignored -- see this file's own module doc comment for the exact \
             recipe."
        )
    })
}

fn verified_checkpoint_source(dir: &std::path::Path) -> ProductionModelSource {
    let bytes = fs::read(dir.join("model.gguf"))
        .expect("model.gguf is readable in the checkpoint directory");
    let actual_digest = ModelDigest::sha256(&bytes);
    assert_eq!(
        actual_digest.value, CHECKPOINT_SHA256,
        "the downloaded model.gguf does not match revision {CHECKPOINT_REVISION}'s declared \
         content digest -- re-download it"
    );
    ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::HuggingFace(format!(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF@{CHECKPOINT_REVISION}"
        )),
        dir.to_path_buf(),
    )
}

/// A real public GGUF-format checkpoint, pinned by revision/digest, loads
/// through the real `GgufIngestor`, the real compiled Qwen Component, and
/// real Reference CPU generation -- not a synthetic tiny bundle.
/// `max_tokens` is deliberately bounded so a manual/nightly run finishes
/// in a reasonable time.
#[test]
#[ignore = "downloads/holds a ~1.2GB real checkpoint; manual/nightly profile only"]
fn real_public_gguf_checkpoint_loads_and_generates_on_reference_cpu() {
    let dir = require_checkpoint_dir();
    let source = verified_checkpoint_source(&dir);

    register_real_qwen_component();

    let mut ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("real Qwen2.5-0.5B-Instruct GGUF file ingests");
    let config = ingested
        .manifest
        .architecture_config
        .as_ref()
        .expect("architecture config was normalized");
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.hidden_size, 896);
    assert_eq!(config.num_attention_heads, 14);
    assert_eq!(config.num_key_value_heads, 2);
    // `Qwen2.5-0.5B-Instruct`'s own `config.json` declares
    // `tie_word_embeddings: true`, and a Hugging Face/Safetensors export
    // of it genuinely omits `lm_head.weight` (see
    // `tests_real_checkpoint_smoke.rs`) -- but this checkpoint's real
    // llama.cpp-produced GGUF export, discovered running this test
    // against the real downloaded file, includes an explicit
    // `output.weight` tensor regardless (llama.cpp's own conversion
    // convention does not omit it just because the source model is
    // tied). This ingestor's `tie_word_embeddings` is evidence-based
    // (whether a real `lm_head`-canonical tensor was discovered), so it
    // correctly reports `false` here -- the real, present `output.weight`
    // tensor is used directly, which is exactly as correct as deriving a
    // synthetic one would have been.
    assert!(
        ingested
            .manifest
            .tensors
            .iter()
            .any(|tensor| tensor.name == "lm_head"),
        "a real lm_head tensor (whether declared by the file or derived from token_embedding) \
         must be present"
    );
    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(8),
        ..Default::default()
    });

    let file_bytes = fs::read(dir.join("model.gguf")).unwrap();
    let artifact = magnetar_format_gguf::parse(&file_bytes).expect("real GGUF file parses");
    let real_tokenizer = GgufTokenizer::from_gguf_metadata(
        &artifact.metadata,
        "qwen2.5-0.5b-instruct-gguf",
        Some(config.vocab_size),
    )
    .expect("real tokenizer builds from the checkpoint's own embedded vocabulary");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from the real ingested GGUF checkpoint");

    let outcome = magnetar_runtime::run_production_qwen_generation(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        "The capital of France is",
    )
    .expect(
        "generation runs end to end on a real public GGUF checkpoint: real GGUF file -> real \
         embedded tokenizer -> real Safetensors-equivalent weights -> the real compiled Qwen \
         Component -> real Reference CPU dispatch",
    );

    assert!(
        !outcome.result.output.generated_token_ids.is_empty(),
        "real GGUF checkpoint generation produced at least one token"
    );
    assert!(
        !outcome.text.starts_with("[generated token ids:"),
        "the real embedded tokenizer decoded the generated tokens as real text: {}",
        outcome.text
    );
    eprintln!(
        "real Qwen2.5-0.5B-Instruct GGUF generated: {:?}",
        outcome.text
    );
}

/// `qwen2.5-0.5b-instruct-q8_0.gguf`'s real sha256 at the same pinned
/// revision as the unquantized export above.
pub(crate) const Q8_0_CHECKPOINT_SHA256: &str =
    "sha256:ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e";

fn q8_0_checkpoint_dir() -> Option<PathBuf> {
    std::env::var_os("MAGNETAR_QWEN_GGUF_Q8_0_REAL_CHECKPOINT_DIR").map(PathBuf::from)
}

fn require_q8_0_checkpoint_dir() -> PathBuf {
    q8_0_checkpoint_dir().unwrap_or_else(|| {
        panic!(
            "MAGNETAR_QWEN_GGUF_Q8_0_REAL_CHECKPOINT_DIR is not set. Download Qwen/Qwen2.5-0.5B-\
             Instruct-GGUF revision {CHECKPOINT_REVISION}'s qwen2.5-0.5b-instruct-q8_0.gguf into \
             a directory as 'model.gguf' and set that env var to it before running this test \
             with --include-ignored."
        )
    })
}

fn verified_q8_0_checkpoint_source(dir: &std::path::Path) -> ProductionModelSource {
    let bytes = fs::read(dir.join("model.gguf"))
        .expect("model.gguf is readable in the checkpoint directory");
    let actual_digest = ModelDigest::sha256(&bytes);
    assert_eq!(
        actual_digest.value, Q8_0_CHECKPOINT_SHA256,
        "the downloaded model.gguf does not match revision {CHECKPOINT_REVISION}'s declared \
         content digest -- re-download it"
    );
    ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::HuggingFace(format!(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF@{CHECKPOINT_REVISION}"
        )),
        dir.to_path_buf(),
    )
}

/// The real target this whole chantier exists for: a genuinely
/// `Q8_0`-quantized real public checkpoint, loading and generating end to
/// end through the same real production pipeline the unquantized export
/// above already proves -- the dequantize-then-transpose sequencing fix
/// (`resolve-gguf-quantized-projection-transpose-sequencing`) is what
/// makes this possible at all; before it, every projection weight in this
/// file would have been rejected structurally.
#[test]
#[ignore = "downloads/holds a ~650MB real quantized checkpoint; manual/nightly profile only"]
fn real_public_q8_0_gguf_checkpoint_loads_and_generates_on_reference_cpu() {
    let dir = require_q8_0_checkpoint_dir();
    let source = verified_q8_0_checkpoint_source(&dir);

    register_real_qwen_component();

    let mut ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("real quantized Qwen2.5-0.5B-Instruct GGUF file ingests");
    let config = ingested
        .manifest
        .architecture_config
        .as_ref()
        .expect("architecture config was normalized");
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.hidden_size, 896);
    // Every projection weight in a real Q8_0 export is quantized, and now
    // reaches Model Loading packed (`execute-direct-quantized-weights`):
    // its storage dtype is kept and every quantized projection declares
    // transposed storage instead of being transposed byte by byte, which
    // would corrupt its blocks. Model Loading dequantizes them for Reference
    // CPU, which declines packed weights.
    let quantized: Vec<_> = ingested
        .manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.storage_dtype == magnetar_runtime::model::ModelDType::Q8)
        .collect();
    assert!(
        !quantized.is_empty(),
        "a Q8_0 export keeps quantized tensors"
    );
    for tensor in &quantized {
        let projection = tensor.name == "lm_head" || tensor.name.contains("proj");
        assert_eq!(
            tensor.layout.as_deref()
                == Some(magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT),
            projection,
            "{} declares transposed storage exactly when it is a projection",
            tensor.name
        );
    }
    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(8),
        ..Default::default()
    });

    let file_bytes = fs::read(dir.join("model.gguf")).unwrap();
    let artifact = magnetar_format_gguf::parse(&file_bytes).expect("real GGUF file parses");
    let real_tokenizer = GgufTokenizer::from_gguf_metadata(
        &artifact.metadata,
        "qwen2.5-0.5b-instruct-q8-0-gguf",
        Some(config.vocab_size),
    )
    .expect("real tokenizer builds from the checkpoint's own embedded vocabulary");
    let tokenizer_metadata = real_tokenizer.metadata().clone();
    let real_tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(real_tokenizer);

    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        real_tokenizer,
    )
    .expect("production fixture builds from the real ingested quantized GGUF checkpoint");

    let outcome = magnetar_runtime::run_production_qwen_generation(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        "The capital of France is",
    )
    .expect(
        "generation runs end to end on a real public, genuinely quantized GGUF checkpoint: real \
         Q8_0 blocks -> real dequantization -> real transpose -> the real compiled Qwen \
         Component -> real Reference CPU dispatch",
    );

    assert!(
        !outcome.result.output.generated_token_ids.is_empty(),
        "real quantized GGUF checkpoint generation produced at least one token"
    );
    assert!(
        !outcome.text.starts_with("[generated token ids:"),
        "the real embedded tokenizer decoded the generated tokens as real text: {}",
        outcome.text
    );
    // Not asserted equal to the unquantized export's own output: Q8_0
    // quantization is real, lossy numerical approximation, so a
    // difference here would not by itself indicate a bug -- coherent,
    // non-crashing real generation is this test's actual bar.
    eprintln!(
        "real Qwen2.5-0.5B-Instruct Q8_0 GGUF generated: {:?}",
        outcome.text
    );
}

/// A real, pinned `Q8_0` GGUF checkpoint generated on CUDA by
/// [`generate_q8_0_gguf_on_cuda`].
struct CudaQ8Checkpoint {
    /// Prefixes every printed line, which the GPU workflow greps.
    label: &'static str,
    /// The environment variable naming the directory holding `model.gguf`.
    dir_env: &'static str,
    /// `repo@revision` and file, for the error and the artifact source.
    repository: &'static str,
    revision: &'static str,
    file: &'static str,
    sha256: &'static str,
    /// The plain-text prompt, which the Runtime tokenizes with the
    /// beginning-of-sequence token the file declares.
    prompt: &'static str,
}

/// A completion prompt: the checkpoints that continue raw text answer it
/// with " Paris".
const DEFAULT_PROMPT: &str = "The capital of France is";

/// Gemma 4 12B instruct only answers inside its chat template (the file's
/// own `tokenizer.chat_template`: a user turn, then the model's, with the
/// empty thought channel of a request that does not think). The bare
/// prompt makes it continue with digits (`0111...`), on CUDA and on the
/// optimized CPU Provider alike; run 45572734242.
const GEMMA4_12B_PROMPT: &str = "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

/// `execute-direct-quantized-weights` (B03): a real `Q8_0` export on CUDA,
/// its quantized matrices stored packed and read packed by the decode
/// matmul -- or, with `MAGNETAR_CUDA_PACKED_WEIGHTS=0` (the disable
/// control), dequantized to f32 at load as before. The Model Component is
/// the one declaring the file's own architecture family. Prints the greedy
/// tokens and the warm TTFT/TPOT so the GPU workflow can compare the two
/// runs. Skips without a CUDA Device unless `MAGNETAR_REQUIRE_CUDA=1`. The
/// file is never read whole: ingestion streams its digest, checked against
/// the pinned one before anything is trusted.
fn generate_q8_0_gguf_on_cuda(checkpoint: &CudaQ8Checkpoint) -> Option<WeightStorageReport> {
    let (cuda, device_count) = cuda_provider()?;
    let devices = format!("{device_count} GPU(s)");
    Some(generate_gguf_with(checkpoint, cuda, device_count, &devices))
}

/// Fails unless the quantized matrices of a checkpoint, so many in each of
/// `formats`, were all kept packed -- or, with the Provider's packed weights
/// turned off, all dequantized.
pub(crate) fn assert_kept_packed(
    weights: &WeightStorageReport,
    formats: &[(PackedWeightFormat, usize)],
) {
    let declined = [
        "MAGNETAR_CUDA_PACKED_WEIGHTS",
        "MAGNETAR_CPU_PACKED_WEIGHTS",
    ]
    .iter()
    .any(|variable| std::env::var(variable).as_deref() == Ok("0"));
    let mut all = 0;
    for (format, expected) in formats {
        let packed = weights
            .iter()
            .filter(|(_, weight)| weight.form == WeightStorageForm::Packed(*format))
            .count();
        let kept = if declined { 0 } else { *expected };
        assert_eq!(
            packed,
            kept,
            "kept packed as {}: {weights}",
            format.as_str()
        );
        all += expected;
    }
    let dequantized = if declined { all } else { 0 };
    assert_eq!(
        weights.dequantized().count(),
        dequantized,
        "dequantized: {weights}"
    );
}

/// The CUDA Provider and how many GPUs it spans, or `None`, said once, when
/// there is none and `MAGNETAR_REQUIRE_CUDA` does not ask for one.
pub(crate) fn cuda_provider() -> Option<(Arc<dyn magnetar_runtime::Provider>, usize)> {
    use magnetar_runtime::Provider;

    // `MAGNETAR_CUDA_DEVICES=0,1`: one Provider spanning those GPUs, the
    // Runtime placing the layers across them
    // (`enforce-local-multigpu-and-expert-placement` G05).
    let ordinals: Option<Vec<usize>> = std::env::var("MAGNETAR_CUDA_DEVICES").ok().map(|list| {
        list.split(',')
            .map(|ordinal| {
                ordinal
                    .trim()
                    .parse()
                    .expect("MAGNETAR_CUDA_DEVICES lists GPU ordinals")
            })
            .collect()
    });
    let (cuda, device_count): (Arc<dyn Provider>, usize) = match &ordinals {
        Some(ordinals) => {
            let multi = magnetar_provider_cuda::multi::CudaMultiProvider::for_devices(
                ordinals,
                "magnetar:provider/cuda",
            );
            let available = multi.is_available();
            (Arc::new(multi), if available { ordinals.len() } else { 0 })
        }
        None => {
            let single = magnetar_provider_cuda::CudaProvider::new();
            let available = single.is_available();
            (Arc::new(single), usize::from(available))
        }
    };
    if device_count == 0 {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("skipped: no CUDA-capable Device");
        return None;
    }
    Some((cuda, device_count))
}

/// The real GGUF checkpoint on the optimized CPU Provider
/// (`execute-quantized-weights-on-cpu`): packed weights stay in host memory
/// in their checkpoint encoding.
fn generate_gguf_on_native_cpu(checkpoint: &CudaQ8Checkpoint) -> WeightStorageReport {
    let (provider, devices) = native_cpu_provider();
    generate_gguf_with(checkpoint, provider, 1, &devices)
}

/// The optimized CPU Provider and what it runs on.
pub(crate) fn native_cpu_provider() -> (Arc<dyn magnetar_runtime::Provider>, String) {
    let executor = magnetar_provider_cpu::native::NativeCpuExecutor::new();
    let devices = format!(
        "cpu-native {} thread(s) {:?}",
        executor.threads(),
        magnetar_provider_cpu::native::simd_level()
    );
    (
        Arc::new(magnetar_provider_cpu::native::NativeCpuProvider::with_executor(executor)),
        devices,
    )
}

fn generate_gguf_with(
    checkpoint: &CudaQ8Checkpoint,
    cuda: Arc<dyn magnetar_runtime::Provider>,
    device_count: usize,
    devices: &str,
) -> WeightStorageReport {
    let dir = std::env::var_os(checkpoint.dir_env)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "{} is not set. Download {} revision {}'s {} into a directory as 'model.gguf' \
                 and set that env var to it before running this test with --include-ignored.",
                checkpoint.dir_env, checkpoint.repository, checkpoint.revision, checkpoint.file
            )
        });
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::HuggingFace(format!(
            "{}@{}",
            checkpoint.repository, checkpoint.revision
        )),
        dir.clone(),
    );
    let load_started = Instant::now();
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("the real quantized GGUF file ingests");
    assert_eq!(
        ingested.manifest.id.digest.value, checkpoint.sha256,
        "the downloaded model.gguf does not match revision {}'s declared content digest -- \
         re-download it",
        checkpoint.revision
    );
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
    .expect("real tokenizer builds from the checkpoint's own embedded vocabulary");
    generate_ingested(
        checkpoint.label,
        checkpoint.prompt,
        ingested,
        Arc::new(tokenizer),
        load_started,
        cuda,
        device_count,
        devices,
    )
}

/// Loads an ingested checkpoint on `provider`, with its architecture's own
/// Component, to generate `max_tokens` tokens at most.
pub(crate) fn load_ingested(
    ingested: &mut ProductionIngestionResult,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    provider: Arc<dyn magnetar_runtime::Provider>,
    max_tokens: u32,
    options: magnetar_runtime::ProductionLoadOptions,
) -> magnetar_runtime::ProductionLoadedModel {
    use magnetar_runtime::ProductionLoadedModel;

    ingested.manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(max_tokens),
        ..Default::default()
    });
    let tokenizer_metadata = tokenizer.metadata().clone();
    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let component = crate::test_support::real_component_for_architecture_family(
        &ingested.manifest.architecture.family,
    );
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer_metadata,
        Arc::clone(&tokenizer),
    )
    .expect("production fixture builds from the real ingested quantized checkpoint");

    ProductionLoadedModel::load_with_options(
        fixture,
        ingested.payload_source.as_ref(),
        trust_store,
        provider,
        Some(component),
        options,
    )
    .expect("the real checkpoint loads")
}

/// Loads `ingested` on `provider`, generates from `prompt`, and reports the
/// load since `load_started`, the speed, the forms of the weights and the
/// tokens. Returns those forms.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_ingested(
    label: &str,
    prompt: &str,
    mut ingested: ProductionIngestionResult,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    load_started: Instant,
    provider: Arc<dyn magnetar_runtime::Provider>,
    device_count: usize,
    devices: &str,
) -> WeightStorageReport {
    use magnetar_runtime::{
        GenerationParameters, GenerationStreamEvent, ProductionGenerationRequest, PromptInput,
        StopConditions,
    };
    use std::ops::ControlFlow;

    let mut model = load_ingested(&mut ingested, tokenizer, provider, 64, Default::default());
    let tensor_parallel = model.tensor_parallel();
    if std::env::var("MAGNETAR_MULTI_GPU").as_deref() == Ok("tensor") && device_count > 1 {
        assert!(
            tensor_parallel,
            "MAGNETAR_MULTI_GPU=tensor over {device_count} GPUs must split the model"
        );
    }
    let load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;
    let request = |max_new_tokens| ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt.into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(max_new_tokens),
        max_generation_millis: None,
    };
    // Two warmups: with bucketed prefill replay (`replay-bucketed-prefill`)
    // the first runs its prefill per node and the second captures it, so
    // the measured request replays it, as every later request would.
    for _ in 0..2 {
        model.generate(request(4), None).expect("warmup generates");
    }

    // The measured request's prefill, by phase: what replaying it costs
    // against running it per node (`replay-bucketed-prefill`).
    model.enable_phase_attribution();
    let mut token_times = Vec::new();
    let started = Instant::now();
    let outcome = model
        .generate_streaming(request(64), None, &mut |event| {
            if let GenerationStreamEvent::Token { .. } = event {
                token_times.push(started.elapsed().as_secs_f64() * 1_000.0);
            }
            ControlFlow::Continue(())
        })
        .expect("the real quantized checkpoint generates");
    let tokens = &outcome.result.output.generated_token_ids;
    assert!(tokens.len() > 1, "generated more than one token");
    let ttft = token_times[0];
    let tpot = (token_times[token_times.len() - 1] - ttft) / (token_times.len() - 1) as f64;
    let packed = std::env::var("MAGNETAR_CUDA_PACKED_WEIGHTS").as_deref() != Ok("0")
        && std::env::var("MAGNETAR_CPU_PACKED_WEIGHTS").as_deref() != Ok("0");
    eprintln!(
        "[{label}] family {}, {devices}, placement {:?}, tensor parallel {}: \
         packed weights {}: load \
         {load_ms:.0} ms; warm TTFT {ttft:.1} ms, TPOT {tpot:.2} ms over {} tokens",
        ingested.manifest.architecture.family,
        std::env::var("MAGNETAR_LAYER_PLACEMENT").unwrap_or_else(|_| "fill".into()),
        if tensor_parallel { "on" } else { "off" },
        if packed { "on" } else { "off" },
        tokens.len()
    );
    let attribution = model.take_phase_attribution();
    model.disable_phase_attribution();
    // Where the prefill's and the decode steps' host time goes, largest
    // leaves first.
    for (kind, name) in [
        (
            magnetar_runtime::phase_attribution::StepKind::Prefill,
            "prefill",
        ),
        (
            magnetar_runtime::phase_attribution::StepKind::Decode,
            "decode steps",
        ),
    ] {
        let Some(summary) = attribution.summary(kind) else {
            continue;
        };
        let mut phases: Vec<_> = summary.phases.iter().collect();
        phases.sort_by_key(|(_, total)| std::cmp::Reverse(total.host_micros));
        let phases: Vec<String> = phases
            .into_iter()
            .take(8)
            .map(|(key, total)| {
                format!(
                    "{:?}{} {:.2} ms",
                    key.phase,
                    key.operator
                        .as_deref()
                        .map(|operator| format!("({operator})"))
                        .unwrap_or_default(),
                    total.host_micros as f64 / 1_000.0
                )
            })
            .collect();
        eprintln!(
            "[{label}] {name} ({}): {:.2} ms, {}",
            summary.steps,
            summary.wall_micros as f64 / 1_000.0,
            phases.join(", ")
        );
    }
    if let Some(resolution) = model.kv_precision_resolution() {
        eprintln!(
            "[{label}] kv precisions K {} V {}{}{}",
            resolution.resolved.k.as_str(),
            resolution.resolved.v.as_str(),
            match resolution.resolved.exact_rows {
                0 => String::new(),
                rows => format!(", exact head {rows} rows"),
            },
            if resolution.fallbacks.is_empty() {
                String::new()
            } else {
                format!(" (fallbacks: {})", resolution.fallbacks.join("; "))
            }
        );
    }
    let weights = model.weight_storage().cloned().unwrap_or_default();
    eprintln!("[{label}] {weights}");
    eprintln!("[{label}] generated token ids {tokens:?}");
    eprintln!("[{label}] generated text {:?}", outcome.text);
    model.unload().expect("the real checkpoint unloads");
    weights
}

/// The quantized matrices of the 0.5B `Q8_0` export: seven a layer, the
/// embedding and the output head.
const QWEN_0_5B_Q8_0_MATRICES: &[(PackedWeightFormat, usize)] = &[(PackedWeightFormat::Q8_0, 170)];

/// The real `Qwen2.5-0.5B-Instruct` `Q8_0` export on the optimized CPU
/// Provider.
#[test]
#[ignore = "downloads/holds a ~650MB real quantized checkpoint"]
fn real_public_q8_0_gguf_checkpoint_generates_on_native_cpu() {
    let weights = generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native q8_0 gguf",
        dir_env: "MAGNETAR_QWEN_GGUF_Q8_0_REAL_CHECKPOINT_DIR",
        repository: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision: CHECKPOINT_REVISION,
        file: "qwen2.5-0.5b-instruct-q8_0.gguf",
        sha256: Q8_0_CHECKPOINT_SHA256,
        prompt: DEFAULT_PROMPT,
    });
    assert_kept_packed(&weights, QWEN_0_5B_Q8_0_MATRICES);
}

/// The real `Mistral-7B-Instruct-v0.3` `Q4_K_M` export on the optimized
/// CPU Provider.
#[test]
#[ignore = "downloads/holds a 4.4GB real quantized checkpoint"]
fn real_public_mistral_7b_q4_k_m_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native mistral-7b q4_k_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q4_K_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        sha256: MISTRAL_7B_Q4_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// The real `Qwen2.5-0.5B-Instruct` `Q8_0` export on CUDA.
#[test]
#[ignore = "downloads/holds a ~650MB real quantized checkpoint and needs a CUDA Device"]
fn real_public_q8_0_gguf_checkpoint_generates_on_cuda() {
    let weights = generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda q8_0 gguf",
        dir_env: "MAGNETAR_QWEN_GGUF_Q8_0_REAL_CHECKPOINT_DIR",
        repository: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision: CHECKPOINT_REVISION,
        file: "qwen2.5-0.5b-instruct-q8_0.gguf",
        sha256: Q8_0_CHECKPOINT_SHA256,
        prompt: DEFAULT_PROMPT,
    });
    if let Some(weights) = weights {
        assert_kept_packed(&weights, QWEN_0_5B_Q8_0_MATRICES);
    }
}

/// `bartowski/Mistral-7B-Instruct-v0.3-GGUF`'s exact pinned commit:
/// <https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/commit/61fd4167fff3ab01ee1cfe0da183fa27a944db48>
/// (Apache-2.0). The file declares `general.architecture = llama`, so the
/// Llama Model Component serves it; its query and key projections arrive
/// in llama.cpp's interleaved row order, which the GGUF loader restores.
const MISTRAL_7B_Q8_0_REVISION: &str = "61fd4167fff3ab01ee1cfe0da183fa27a944db48";
/// `Mistral-7B-Instruct-v0.3-Q8_0.gguf`'s sha256 (7,702,565,088 bytes) at
/// that revision, as Hugging Face declares it.
const MISTRAL_7B_Q8_0_SHA256: &str =
    "sha256:404857e776114baada71a08ebd3bba79d721ec7fca99705e7e7b892ae8bc583f";

/// Mistral 7B Instruct v0.3 `Q8_0` on CUDA: 7.7 GB packed, which fits a
/// 12 GB Device only because the quantized matrices stay packed.
#[test]
#[ignore = "downloads/holds a 7.7GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_q8_0_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b q8_0 gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q8_0_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q8_0.gguf",
        sha256: MISTRAL_7B_Q8_0_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`'s sha256 (4,372,812,000 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: `Q4_K`
/// matrices, with `Q6_K` for some (llama.cpp's `Q4_K_M` mix).
const MISTRAL_7B_Q4_K_M_SHA256: &str =
    "sha256:1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6";

/// The real `Mistral-7B-Instruct-v0.3` `Q4_K_M` export on CUDA: its `Q4_K`
/// matrices stored packed and read packed by the decode matmul, its `Q6_K`
/// ones dequantized at load.
#[test]
#[ignore = "downloads/holds a 4.4GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_q4_k_m_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b q4_k_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q4_K_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        sha256: MISTRAL_7B_Q4_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-Q3_K_M.gguf`'s sha256 (3,522,941,152 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `Q3_K`
/// matrices, with `Q4_K` and `Q6_K` for some (llama.cpp's `Q3_K_M` mix).
const MISTRAL_7B_Q3_K_M_SHA256: &str =
    "sha256:145b11df092f04bbecb9fd99e83d1f3d8a6d1e53805682bfba1fe314f306e1d5";

/// The real `Mistral-7B-Instruct-v0.3` `Q3_K_M` export on CUDA, every
/// k-quant matrix stored packed.
#[test]
#[ignore = "downloads/holds a 3.5GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_q3_k_m_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b q3_k_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q3_K_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q3_K_M.gguf",
        sha256: MISTRAL_7B_Q3_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// The real `Mistral-7B-Instruct-v0.3` `Q3_K_M` export on the optimized
/// CPU Provider.
#[test]
#[ignore = "downloads/holds a 3.5GB real quantized checkpoint"]
fn real_public_mistral_7b_q3_k_m_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native mistral-7b q3_k_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q3_K_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q3_K_M.gguf",
        sha256: MISTRAL_7B_Q3_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Qwen/Qwen2.5-1.5B-Instruct-GGUF`'s pinned revision.
const QWEN_1_5B_REVISION: &str = "91cad51170dc346986eccefdc2dd33a9da36ead9";
/// `qwen2.5-1.5b-instruct-q5_k_m.gguf`'s sha256 (1,285,494,304 bytes) at that
/// revision, as Hugging Face declares it: mostly `Q5_K` matrices, some `Q6_K`.
/// The 0.5B export would not do: its rows are not whole `Q5_K` blocks.
const QWEN_1_5B_Q5_K_M_SHA256: &str =
    "sha256:b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c";

/// Its quantized matrices, by format.
const QWEN_1_5B_Q5_K_M_MATRICES: &[(PackedWeightFormat, usize)] = &[
    (PackedWeightFormat::Q5K, 169),
    (PackedWeightFormat::Q6K, 29),
];

/// The real `Qwen2.5-1.5B-Instruct` `Q5_K_M` export on CUDA.
#[test]
#[ignore = "downloads/holds a 1.3GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_qwen_1_5b_q5_k_m_gguf_checkpoint_generates_on_cuda() {
    let weights = generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda qwen2.5-1.5b q5_k_m gguf",
        dir_env: "MAGNETAR_QWEN_1_5B_GGUF_Q5_K_M_REAL_CHECKPOINT_DIR",
        repository: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        revision: QWEN_1_5B_REVISION,
        file: "qwen2.5-1.5b-instruct-q5_k_m.gguf",
        sha256: QWEN_1_5B_Q5_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
    if let Some(weights) = weights {
        assert_kept_packed(&weights, QWEN_1_5B_Q5_K_M_MATRICES);
    }
}

/// The real `Qwen2.5-1.5B-Instruct` `Q5_K_M` export on the optimized CPU
/// Provider.
#[test]
#[ignore = "downloads/holds a 1.3GB real quantized checkpoint"]
fn real_public_qwen_1_5b_q5_k_m_gguf_checkpoint_generates_on_native_cpu() {
    let weights = generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native qwen2.5-1.5b q5_k_m gguf",
        dir_env: "MAGNETAR_QWEN_1_5B_GGUF_Q5_K_M_REAL_CHECKPOINT_DIR",
        repository: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        revision: QWEN_1_5B_REVISION,
        file: "qwen2.5-1.5b-instruct-q5_k_m.gguf",
        sha256: QWEN_1_5B_Q5_K_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
    assert_kept_packed(&weights, QWEN_1_5B_Q5_K_M_MATRICES);
}

/// `Mistral-7B-Instruct-v0.3-Q2_K.gguf`'s sha256 (2,722,877,664 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `Q2_K`
/// matrices, with `Q3_K`, `Q4_K` and `Q6_K` for some (llama.cpp's `Q2_K`
/// mix).
const MISTRAL_7B_Q2_K_SHA256: &str =
    "sha256:6696020e424ccf3bc4ab6ac2bc639220f3d09ad6a225d5c3e16033a1ff9a4885";

/// The real `Mistral-7B-Instruct-v0.3` `Q2_K` export on CUDA, every
/// k-quant matrix stored packed.
#[test]
#[ignore = "downloads/holds a 2.7GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_q2_k_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b q2_k gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_Q2_K_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-Q2_K.gguf",
        sha256: MISTRAL_7B_Q2_K_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ4_XS.gguf`'s sha256 (3,911,962,848 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly
/// `IQ4_XS` matrices.
const MISTRAL_7B_IQ4_XS_SHA256: &str =
    "sha256:0f027bb80c65d1a81c5c4b88b9bc79337d30058b7a78b036a033b9f0b44b7a0d";

/// The real `Mistral-7B-Instruct-v0.3` `IQ4_XS` export on CUDA, its
/// i-quant and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 4GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq4_xs_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq4_xs gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ4_XS_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ4_XS.gguf",
        sha256: MISTRAL_7B_IQ4_XS_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// The real `Mistral-7B-Instruct-v0.3` `IQ4_XS` export on the optimized
/// CPU Provider.
#[test]
#[ignore = "downloads/holds a 4GB real quantized checkpoint"]
fn real_public_mistral_7b_iq4_xs_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native mistral-7b iq4_xs gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ4_XS_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ4_XS.gguf",
        sha256: MISTRAL_7B_IQ4_XS_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ4_NL.gguf`'s sha256 (4,130,066,656 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly
/// `IQ4_NL` matrices.
const MISTRAL_7B_IQ4_NL_SHA256: &str =
    "sha256:c2048801d2895ac26048eae97ccf4d502f07fbde782564f12692063d54415643";

/// The real `Mistral-7B-Instruct-v0.3` `IQ4_NL` export on CUDA, its
/// i-quant and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 4GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq4_nl_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq4_nl gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ4_NL_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ4_NL.gguf",
        sha256: MISTRAL_7B_IQ4_NL_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ3_M.gguf`'s sha256 (3,288,846,560 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `IQ3_S`
/// matrices.
const MISTRAL_7B_IQ3_M_SHA256: &str =
    "sha256:4ea14c5a6c787ac2703505f04a4ee746f746d1ace3ffd907af28f6f179e6b224";

/// The real `Mistral-7B-Instruct-v0.3` `IQ3_M` export on CUDA, its i-quant
/// and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 3.3 GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq3_m_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq3_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ3_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ3_M.gguf",
        sha256: MISTRAL_7B_IQ3_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// The real `Mistral-7B-Instruct-v0.3` `IQ3_M` export on the optimized
/// CPU Provider.
#[test]
#[ignore = "downloads/holds a real quantized checkpoint"]
fn real_public_mistral_7b_iq3_m_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native mistral-7b iq3_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ3_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ3_M.gguf",
        sha256: MISTRAL_7B_IQ3_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ3_XXS.gguf`'s sha256 (2,830,880,992 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `IQ3_XXS`
/// matrices.
const MISTRAL_7B_IQ3_XXS_SHA256: &str =
    "sha256:131c8b3e5ab9877dd921c81cc8674e797d7ca701a828c54552ae31d24111c123";

/// The real `Mistral-7B-Instruct-v0.3` `IQ3_XXS` export on CUDA, its i-quant
/// and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 2.8 GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq3_xxs_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq3_xxs gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ3_XXS_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ3_XXS.gguf",
        sha256: MISTRAL_7B_IQ3_XXS_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ2_M.gguf`'s sha256 (2,504,249,568 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `IQ2_S`
/// matrices.
const MISTRAL_7B_IQ2_M_SHA256: &str =
    "sha256:b54e1139f0940dd0d59369389064488bc9663bfcd985e7c6e6d74da2ad2b4654";

/// The real `Mistral-7B-Instruct-v0.3` `IQ2_M` export on CUDA, its i-quant
/// and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 2.5 GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq2_m_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq2_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ2_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ2_M.gguf",
        sha256: MISTRAL_7B_IQ2_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// The real `Mistral-7B-Instruct-v0.3` `IQ2_M` export on the optimized
/// CPU Provider.
#[test]
#[ignore = "downloads/holds a real quantized checkpoint"]
fn real_public_mistral_7b_iq2_m_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native mistral-7b iq2_m gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ2_M_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ2_M.gguf",
        sha256: MISTRAL_7B_IQ2_M_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ2_XS.gguf`'s sha256 (2,201,473,248 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `IQ2_XS`
/// matrices.
const MISTRAL_7B_IQ2_XS_SHA256: &str =
    "sha256:da7cb13e0d184c15e32dd1a7ceb3e496463a95eadb75e8497d006f8786e4e414";

/// The real `Mistral-7B-Instruct-v0.3` `IQ2_XS` export on CUDA, its i-quant
/// and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 2.2 GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq2_xs_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq2_xs gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ2_XS_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ2_XS.gguf",
        sha256: MISTRAL_7B_IQ2_XS_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `Mistral-7B-Instruct-v0.3-IQ2_XXS.gguf`'s sha256 (1,994,903,776 bytes) at
/// [`MISTRAL_7B_Q8_0_REVISION`], as Hugging Face declares it: mostly `IQ2_XXS`
/// matrices.
const MISTRAL_7B_IQ2_XXS_SHA256: &str =
    "sha256:5d993ed907dfdfe24e24d4f081a7b999c45498ecce39902983115d0d09d013db";

/// The real `Mistral-7B-Instruct-v0.3` `IQ2_XXS` export on CUDA, its i-quant
/// and k-quant matrices stored packed.
#[test]
#[ignore = "downloads/holds a 2.0 GB real quantized checkpoint and needs a CUDA Device"]
fn real_public_mistral_7b_iq2_xxs_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda mistral-7b iq2_xxs gguf",
        dir_env: "MAGNETAR_MISTRAL_7B_GGUF_IQ2_XXS_REAL_CHECKPOINT_DIR",
        repository: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        revision: MISTRAL_7B_Q8_0_REVISION,
        file: "Mistral-7B-Instruct-v0.3-IQ2_XXS.gguf",
        sha256: MISTRAL_7B_IQ2_XXS_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `RichardErkhov/Qwen_-_Qwen1.5-MoE-A2.7B-Chat-gguf`'s exact pinned commit
/// (the `Q8_0` export of `Qwen/Qwen1.5-MoE-A2.7B-Chat`): 24 layers of 60
/// routed experts (top 4) and a shared expert.
const QWEN_MOE_Q8_0_REVISION: &str = "947580e7b3904cd4081810d0efec4520a75609c7";
/// `Qwen1.5-MoE-A2.7B-Chat.Q8_0.gguf`'s sha256 (15,226,010,336 bytes) at
/// that revision, as Hugging Face declares it.
const QWEN_MOE_Q8_0_SHA256: &str =
    "sha256:d20e59b6180c775c648703fd63b8df7d01fc107672441fc3746c41f1dcaf904c";

/// Qwen1.5-MoE-A2.7B-Chat `Q8_0` on CUDA (`execute-and-cache-moe-experts`
/// F02): 15 GB packed, more than one 12 GB GPU holds, so it runs with
/// `MAGNETAR_CUDA_DEVICES` listing two, the Runtime placing its layers
/// across them.
#[test]
#[ignore = "downloads/holds a 15GB real quantized checkpoint and needs two CUDA Devices"]
fn real_public_qwen_moe_a2_7b_q8_0_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda qwen1.5-moe-a2.7b q8_0 gguf",
        dir_env: "MAGNETAR_QWEN_MOE_GGUF_Q8_0_REAL_CHECKPOINT_DIR",
        repository: "RichardErkhov/Qwen_-_Qwen1.5-MoE-A2.7B-Chat-gguf",
        revision: QWEN_MOE_Q8_0_REVISION,
        file: "Qwen1.5-MoE-A2.7B-Chat.Q8_0.gguf",
        sha256: QWEN_MOE_Q8_0_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF`'s exact pinned commit:
/// llama.cpp's May 2024 exports of `deepseek-ai/DeepSeek-V2-Lite-Chat`,
/// whose latent attention's up-projection is one `attn_kv_b` matrix.
const DEEPSEEK_V2_LITE_REVISION: &str = "b6350f4c672640e949652ae480226b25deb88091";
/// `DeepSeek-V2-Lite-Chat.Q8_0.gguf`'s sha256 (16,702,517,568 bytes) at
/// [`DEEPSEEK_V2_LITE_REVISION`], as Hugging Face declares it: every matrix
/// `Q8_0`.
const DEEPSEEK_V2_LITE_Q8_0_SHA256: &str =
    "sha256:458d8dbb5c64109623751f3c7e691f285770a6521bf06bf86172980b995b3bde";

/// DeepSeek-V2-Lite-Chat `Q8_0` on CUDA, through the DeepSeek Model
/// Component: 27 layers of multi-head latent attention (expanded), YaRN, a
/// dense first layer, then 64 routed experts (top 6) beside 2 shared ones.
/// 16.7 GB packed, more than one 12 GB GPU holds, so it runs with
/// `MAGNETAR_CUDA_DEVICES` listing two, the Runtime placing its layers
/// across them.
#[test]
#[ignore = "downloads/holds a 16.7GB real quantized checkpoint and needs two CUDA Devices"]
fn real_public_deepseek_v2_lite_q8_0_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda deepseek-v2-lite-chat q8_0 gguf",
        dir_env: "MAGNETAR_DEEPSEEK_V2_LITE_GGUF_Q8_0_REAL_CHECKPOINT_DIR",
        repository: "legraphista/DeepSeek-V2-Lite-Chat-IMat-GGUF",
        revision: DEEPSEEK_V2_LITE_REVISION,
        file: "DeepSeek-V2-Lite-Chat.Q8_0.gguf",
        sha256: DEEPSEEK_V2_LITE_Q8_0_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `google/gemma-4-E2B-it-qat-q4_0-gguf`'s exact pinned commit: Google's
/// quantization-aware-trained `Q4_0` export of Gemma 4 E2B instruct.
const GEMMA4_E2B_QAT_REVISION: &str = "675cff42a74c774d6cb76f76d8eacb49b48c9b93";
/// `gemma-4-E2B_q4_0-it.gguf`'s sha256 (3,349,516,256 bytes) at
/// [`GEMMA4_E2B_QAT_REVISION`], as Hugging Face declares it: `Q4_0`
/// projections, `Q6_K` token and per-layer input tables, an `F16`
/// per-layer projection.
const GEMMA4_E2B_QAT_SHA256: &str =
    "sha256:fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634";

/// Gemma 4 E2B instruct (QAT `Q4_0`) on CUDA, through the Gemma 4 Model
/// Component: 35 layers, four sliding-window layers to each full one, each
/// kind with its own head width; the last 20 read the KV of earlier layers;
/// per-layer inputs from a 262,144-row `Q6_K` table; the logit soft-cap.
/// 3.3 GB packed: one 12 GB GPU holds it.
#[test]
#[ignore = "downloads/holds a 3.3GB real quantized checkpoint"]
fn real_public_gemma4_e2b_qat_q4_0_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda gemma-4-e2b-it qat q4_0 gguf",
        dir_env: "MAGNETAR_GEMMA4_E2B_GGUF_QAT_REAL_CHECKPOINT_DIR",
        repository: "google/gemma-4-E2B-it-qat-q4_0-gguf",
        revision: GEMMA4_E2B_QAT_REVISION,
        file: "gemma-4-E2B_q4_0-it.gguf",
        sha256: GEMMA4_E2B_QAT_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}

/// `ggml-org/gemma-4-12B-it-GGUF`'s exact pinned commit: llama.cpp's
/// exports of `google/gemma-4-12B-it`, whose Hugging Face bundle declares
/// `gemma4_unified` (`read-unified-text-decoder`). The GGUF files declare
/// `gemma4` and leave the vision embedder to the `mmproj` file.
const GEMMA4_12B_REVISION: &str = "501d13dba70e3c02b1b12c78fd9e6b08ad413960";
/// `gemma-4-12B-it-Q4_0.gguf`'s sha256 (7,219,673,216 bytes) at
/// [`GEMMA4_12B_REVISION`], as Hugging Face declares it.
const GEMMA4_12B_Q4_0_SHA256: &str =
    "sha256:3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70";

/// Gemma 4 12B instruct (`Q4_0`) on CUDA, through the Gemma 4 Model
/// Component: five sliding-window layers to each full one, full layers with
/// one K/V head of width 512 that derives V from K, a quarter of each full
/// head rotated through `rope_freqs`, no per-layer inputs and no experts.
/// 7.2 GB packed: one 12 GB GPU holds it.
#[test]
#[ignore = "downloads/holds a 7.2GB real quantized checkpoint"]
fn real_public_gemma4_12b_q4_0_gguf_checkpoint_generates_on_cuda() {
    generate_q8_0_gguf_on_cuda(&CudaQ8Checkpoint {
        label: "cuda gemma-4-12b-it q4_0 gguf",
        dir_env: "MAGNETAR_GEMMA4_12B_GGUF_Q4_0_REAL_CHECKPOINT_DIR",
        repository: "ggml-org/gemma-4-12B-it-GGUF",
        revision: GEMMA4_12B_REVISION,
        file: "gemma-4-12B-it-Q4_0.gguf",
        sha256: GEMMA4_12B_Q4_0_SHA256,
        prompt: GEMMA4_12B_PROMPT,
    });
}

/// The same Gemma 4 12B checkpoint on the optimized CPU Provider: the
/// first run on real weights produced a degenerate continuation on CUDA,
/// and this one says whether the fault is in a CUDA Kernel or in what both
/// Providers share (the Component's graph, the loader's layout).
#[test]
#[ignore = "downloads/holds a 7.2GB real quantized checkpoint"]
fn real_public_gemma4_12b_q4_0_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native gemma-4-12b-it q4_0 gguf",
        dir_env: "MAGNETAR_GEMMA4_12B_GGUF_Q4_0_REAL_CHECKPOINT_DIR",
        repository: "ggml-org/gemma-4-12B-it-GGUF",
        revision: GEMMA4_12B_REVISION,
        file: "gemma-4-12B-it-Q4_0.gguf",
        sha256: GEMMA4_12B_Q4_0_SHA256,
        prompt: GEMMA4_12B_PROMPT,
    });
}

/// The same Gemma 4 E2B checkpoint on the optimized CPU Provider, its
/// packed `Q4_0`, `Q6_K` and `F16` weights read in their checkpoint
/// encoding.
#[test]
#[ignore = "downloads/holds a 3.3GB real quantized checkpoint"]
fn real_public_gemma4_e2b_qat_q4_0_gguf_checkpoint_generates_on_native_cpu() {
    generate_gguf_on_native_cpu(&CudaQ8Checkpoint {
        label: "cpu-native gemma-4-e2b-it qat q4_0 gguf",
        dir_env: "MAGNETAR_GEMMA4_E2B_GGUF_QAT_REAL_CHECKPOINT_DIR",
        repository: "google/gemma-4-E2B-it-qat-q4_0-gguf",
        revision: GEMMA4_E2B_QAT_REVISION,
        file: "gemma-4-E2B_q4_0-it.gguf",
        sha256: GEMMA4_E2B_QAT_SHA256,
        prompt: DEFAULT_PROMPT,
    });
}
