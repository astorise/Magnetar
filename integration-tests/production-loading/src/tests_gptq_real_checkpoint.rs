//! Real, public GPTQ and AWQ checkpoints, pinned by exact revision and content
//! digest (`execute-direct-quantized-weights`, B04): their projections stay
//! packed from the file to the Provider's Kernels, the symmetric GPTQ ones as
//! `Q4_0` blocks and the AWQ ones, each group with a zero point, as `Q4Zp`
//! blocks.
//!
//! `#[ignore]`d by default, for a manual or scheduled run. To run it,
//! download `config.json`, `generation_config.json`, `tokenizer.json`,
//! `tokenizer_config.json` and `model.safetensors` of [`QWEN_GPTQ`]'s and
//! [`QWEN_AWQ`]'s revisions into one directory each, name these in
//! `MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR` and
//! `MAGNETAR_QWEN_AWQ_REAL_CHECKPOINT_DIR`, and run
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml
//! real_public_gptq_checkpoint -- --include-ignored --nocapture`, or
//! `real_public_awq_checkpoint`.
//!
//! The quality tests also take [`QWEN2_5_0_5B_INSTRUCT`], the checkpoint both
//! were quantized from, in `MAGNETAR_QWEN_GPTQ_REFERENCE_DIR`.

use crate::{
    tests_gguf_real_checkpoint_smoke::{
        cuda_provider, generate_ingested, load_ingested, native_cpu_provider,
    },
    tests_kv_precision_quality::{Run, corpus, corpus_prompts, median, parse_cases, run},
    tests_real_checkpoint_smoke::{
        QWEN2_5_0_5B_INSTRUCT, RealCheckpointProfile, verified_profile_source,
    },
    tests_turboquant_kv_gains::env_or,
};
use magnetar_inference_qualification::quality::{
    COMPARED_NEW_TOKENS as NEW_TOKENS, LogitDifferences, TextQuality,
};
use magnetar_loader_huggingface::{
    HuggingFaceIngestor, HuggingFaceTokenizer, parse_tokenizer_config,
};
use magnetar_runtime::{
    KvPrecisions, Provider,
    packed_weight::PackedWeightFormat,
    production_model_ingestion::{ProductionIngestionResult, ProductionModelArtifactIngestor},
    weight_storage::{WeightStorageForm, WeightStorageReport},
};
use std::{fs, path::PathBuf, sync::Arc, time::Instant};

/// <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/commit/c34a4a91629f09f73a285f32dbd26106b033c654>
/// (Apache-2.0): 4 bits, `group_size: 128`, `sym: true`, `desc_act: false`.
const QWEN_GPTQ: RealCheckpointProfile = RealCheckpointProfile {
    id: "qwen2.5-0.5b-instruct-gptq-int4",
    repo: "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
    revision: "c34a4a91629f09f73a285f32dbd26106b033c654",
    weights_sha256: "sha256:44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a",
    vocab_size: 151_936,
};

/// <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/commit/db09cd27ead7fee40cdee309693cf83601b9c899>
/// (Apache-2.0): 4 bits, `group_size: 128`, `zero_point: true`.
const QWEN_AWQ: RealCheckpointProfile = RealCheckpointProfile {
    id: "qwen2.5-0.5b-instruct-awq",
    repo: "Qwen/Qwen2.5-0.5B-Instruct-AWQ",
    revision: "db09cd27ead7fee40cdee309693cf83601b9c899",
    weights_sha256: "sha256:c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b",
    vocab_size: 151_936,
};

/// The 24 layers of either checkpoint each quantize four attention and three
/// feed-forward projections.
const PROJECTIONS: usize = 24 * 7;

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint"]
fn real_public_gptq_checkpoint_generates_on_native_cpu() {
    let (provider, devices) = native_cpu_provider();
    generate("cpu-native", &GPTQ, provider, 1, &devices);
}

#[test]
#[ignore = "downloads/holds a ~700MB real quantized checkpoint"]
fn real_public_awq_checkpoint_generates_on_native_cpu() {
    let (provider, devices) = native_cpu_provider();
    generate("cpu-native", &AWQ, provider, 1, &devices);
}

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint and needs a CUDA Device"]
fn real_public_gptq_checkpoint_generates_on_cuda() {
    if let Some((cuda, device_count)) = cuda_provider() {
        let devices = format!("{device_count} GPU(s)");
        generate("cuda", &GPTQ, cuda, device_count, &devices);
    }
}

#[test]
#[ignore = "downloads/holds a ~700MB real quantized checkpoint and needs a CUDA Device"]
fn real_public_awq_checkpoint_generates_on_cuda() {
    if let Some((cuda, device_count)) = cuda_provider() {
        let devices = format!("{device_count} GPU(s)");
        generate("cuda", &AWQ, cuda, device_count, &devices);
    }
}

/// Ingests `profile`, and its tokenizer, from the directory `dir_env` names,
/// and tells when that began, its digest verified.
fn ingest(
    dir_env: &str,
    profile: &RealCheckpointProfile,
) -> (
    ProductionIngestionResult,
    Arc<HuggingFaceTokenizer>,
    Instant,
) {
    let dir = std::env::var_os(dir_env)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "{dir_env} is not set. Download {} revision {} into a directory and name it \
                 there -- see this file's own module doc comment",
                profile.repo, profile.revision
            )
        });
    let source = verified_profile_source(&dir, profile);
    let load_started = Instant::now();
    let ingested = HuggingFaceIngestor::new()
        .ingest(&source)
        .expect("the real bundle ingests");
    let tokenizer_config = parse_tokenizer_config(
        &fs::read(dir.join("tokenizer_config.json")).expect("tokenizer_config.json is readable"),
    )
    .expect("tokenizer_config.json parses");
    let tokenizer = HuggingFaceTokenizer::from_bytes(
        &fs::read(dir.join("tokenizer.json")).expect("tokenizer.json is readable"),
        Some(&tokenizer_config),
        profile.id,
        Some(profile.vocab_size),
    )
    .expect("tokenizer.json loads and matches the declared vocab_size");
    (ingested, Arc::new(tokenizer), load_started)
}

/// A checkpoint, and the blocks its projections are kept as.
struct Checkpoint {
    name: &'static str,
    dir_env: &'static str,
    profile: &'static RealCheckpointProfile,
    /// `None` for a full-precision one.
    blocks: Option<PackedWeightFormat>,
}

const GPTQ: Checkpoint = Checkpoint {
    name: "GPTQ",
    dir_env: "MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR",
    profile: &QWEN_GPTQ,
    blocks: Some(PackedWeightFormat::Q4_0),
};

const AWQ: Checkpoint = Checkpoint {
    name: "AWQ",
    dir_env: "MAGNETAR_QWEN_AWQ_REAL_CHECKPOINT_DIR",
    profile: &QWEN_AWQ,
    blocks: Some(PackedWeightFormat::Q4Zp),
};

const UNQUANTIZED: Checkpoint = Checkpoint {
    name: "unquantized",
    dir_env: "MAGNETAR_QWEN_GPTQ_REFERENCE_DIR",
    profile: &QWEN2_5_0_5B_INSTRUCT,
    blocks: None,
};

impl Checkpoint {
    /// Every projection must be kept as the checkpoint's blocks, or, with the
    /// Provider's packed weights turned off, be recorded as dequantized from
    /// them.
    fn assert_projections_packed(&self, weights: &WeightStorageReport) {
        let Some(blocks) = self.blocks else {
            return;
        };
        let packed = weights
            .iter()
            .filter(|(_, weight)| weight.form == WeightStorageForm::Packed(blocks))
            .count();
        let declined = [
            "MAGNETAR_CUDA_PACKED_WEIGHTS",
            "MAGNETAR_CPU_PACKED_WEIGHTS",
        ]
        .iter()
        .any(|variable| std::env::var(variable).as_deref() == Ok("0"));
        assert_eq!(
            (packed, weights.dequantized().count()),
            if declined {
                (0, PROJECTIONS)
            } else {
                (PROJECTIONS, 0)
            },
            "projections kept as {} blocks, and dequantized: {weights}",
            blocks.as_str()
        );
    }
}

fn generate(
    provider_label: &str,
    checkpoint: &Checkpoint,
    provider: Arc<dyn Provider>,
    device_count: usize,
    devices: &str,
) {
    let (ingested, tokenizer, load_started) = ingest(checkpoint.dir_env, checkpoint.profile);
    let weights = generate_ingested(
        &format!("{provider_label} {}", checkpoint.name.to_lowercase()),
        "The capital of France is",
        ingested,
        tokenizer,
        load_started,
        provider,
        device_count,
        devices,
    );
    checkpoint.assert_projections_packed(&weights);
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference"]
fn real_public_gptq_checkpoint_quality_on_native_cpu() {
    quality("cpu-native", &GPTQ, &|| native_cpu_provider().0);
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference"]
fn real_public_awq_checkpoint_quality_on_native_cpu() {
    quality("cpu-native", &AWQ, &|| native_cpu_provider().0);
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference, and needs a CUDA Device"]
fn real_public_gptq_checkpoint_quality_on_cuda() {
    if cuda_provider().is_some() {
        quality("cuda", &GPTQ, &|| {
            cuda_provider().expect("it was available").0
        });
    }
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference, and needs a CUDA Device"]
fn real_public_awq_checkpoint_quality_on_cuda() {
    if cuda_provider().is_some() {
        quality("cuda", &AWQ, &|| {
            cuda_provider().expect("it was available").0
        });
    }
}

/// How far the quantized checkpoint may move the perplexity of its reference.
/// The loss is its publisher's, so this is no quality target: it is twice what
/// the first texts lose (11.5 %), to catch codes or scales read in the wrong
/// place.
const MAX_PERPLEXITY_CHANGE: f64 = 0.25;

/// The quantized checkpoint against the one it was quantized from, on the pinned
/// corpus (`execute-direct-quantized-weights` 3.2): perplexity and logits over
/// the tokens that follow each text, greedy tokens, weight bytes and times.
/// Both run the same token ids. A3 has nothing to say here: it judges two paths
/// of one checkpoint, and these are two checkpoints.
fn quality(
    provider_label: &str,
    checkpoint: &Checkpoint,
    provider: &dyn Fn() -> Arc<dyn Provider>,
) {
    let label = &format!("{provider_label} {}", checkpoint.name);
    // 48 shares of the corpus: the shortest holds 721 tokens, prompt and
    // scored tokens together.
    let cases = parse_cases(&env_or("MAGNETAR_QWEN_GPTQ_QUALITY_CASES", "512x48"));
    let [case] = cases[..] else {
        panic!("one case, as in 512x48: {cases:?}");
    };
    let mut prompts = Vec::new();
    let mut sides = Vec::new();
    for side in [&UNQUANTIZED, checkpoint] {
        let name = side.name;
        let (mut ingested, tokenizer, load_started) = ingest(side.dir_env, side.profile);
        let texts = corpus_prompts(tokenizer.as_ref(), case);
        if prompts.is_empty() {
            prompts = texts;
        } else {
            assert_eq!(texts, prompts, "the two tokenizers encode the corpus alike");
        }
        let mut model = load_ingested(&mut ingested, tokenizer, provider(), NEW_TOKENS as u32);
        let load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;
        let weights = model.weight_storage().cloned().unwrap_or_default();
        eprintln!("[{label} quality] {name}: load {load_ms:.0} ms, {weights}");
        side.assert_projections_packed(&weights);
        let runs: Vec<Run> = prompts
            .iter()
            .map(|(prompt, following)| run(&mut model, KvPrecisions::default(), prompt, following))
            .collect();
        model.unload().expect("the checkpoint unloads");
        sides.push((name, runs));
    }

    let [(_, reference), (_, quantized)] = &sides[..] else {
        unreachable!("two checkpoints");
    };
    let perplexity = |runs: &[Run]| {
        let scored: Vec<TextQuality> = prompts
            .iter()
            .zip(runs)
            .map(|((prompt, following), run)| {
                TextQuality::new(prompt, following, run.tokens.clone(), &run.forced)
            })
            .collect();
        let loss: f64 = scored.iter().map(|text| text.loss_sum).sum();
        let tokens: usize = scored.iter().map(|text| text.scored_tokens).sum();
        (loss / tokens as f64).exp()
    };
    let mut logits = LogitDifferences::default();
    let mut same_top = 0;
    let mut same_tokens = 0;
    let top = |logits: &[f32]| (0..logits.len()).max_by(|a, b| logits[*a].total_cmp(&logits[*b]));
    for (expected, actual) in reference.iter().zip(quantized) {
        same_tokens += usize::from(expected.tokens == actual.tokens);
        for (expected, actual) in expected.forced.iter().zip(&actual.forced) {
            logits.observe(expected, actual);
            same_top += usize::from(top(expected) == top(actual));
        }
    }
    let dataset = corpus();
    eprintln!(
        "[{label} quality] {} {}, {} texts of {} tokens, {NEW_TOKENS} scored after each",
        dataset.name, dataset.revision, case.texts, case.prompt_tokens
    );
    for (name, runs) in &sides {
        let of = |time: fn(&Run) -> f64| median(&runs.iter().map(time).collect::<Vec<_>>());
        eprintln!(
            "[{label} quality] {name}: perplexity {:.5}, median TTFT {:.1} ms, TPOT {:.2} ms",
            perplexity(runs),
            of(|run| run.ttft_ms),
            of(|run| run.tpot_ms),
        );
    }
    let change = perplexity(quantized) / perplexity(reference) - 1.0;
    eprintln!(
        "[{label} quality] {} against unquantized: perplexity {:+.3} %, logits differ by \
         {:.3} on average and {:.2} at most, same most likely token at {same_top} of {} positions, \
         same {NEW_TOKENS} greedy tokens on {same_tokens} of {} texts",
        checkpoint.name,
        change * 100.0,
        logits.mean_abs(),
        logits.max_abs,
        case.texts * NEW_TOKENS,
        case.texts,
    );
    assert_eq!(logits.invalid, 0, "every logit is finite on both sides");
    assert!(
        change.abs() <= MAX_PERPLEXITY_CHANGE,
        "the perplexity moves by {:+.1} %: the checkpoint is not read as it was written",
        change * 100.0
    );
}
