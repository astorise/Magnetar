//! A real, public GPTQ checkpoint, pinned by exact revision and content
//! digest (`execute-direct-quantized-weights`, B04): its symmetric
//! projections stay packed, as `Q4_0` blocks, from the file to the
//! Provider's Kernels.
//!
//! `#[ignore]`d by default, for a manual or scheduled run. To run it,
//! download `config.json`, `generation_config.json`, `tokenizer.json`,
//! `tokenizer_config.json` and `model.safetensors` of [`QWEN_GPTQ`]'s
//! revision into one directory, name it in
//! `MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR`, and run
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml
//! real_public_gptq_checkpoint -- --include-ignored --nocapture`.
//!
//! The quality tests also take [`QWEN2_5_0_5B_INSTRUCT`], the checkpoint that
//! one was quantized from, in `MAGNETAR_QWEN_GPTQ_REFERENCE_DIR`.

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
    weight_storage::WeightStorageForm,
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

/// Its 24 layers each quantize four attention and three feed-forward
/// projections.
const PROJECTIONS: usize = 24 * 7;

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint"]
fn real_public_gptq_checkpoint_generates_on_native_cpu() {
    let (provider, devices) = native_cpu_provider();
    generate("cpu-native gptq", provider, 1, &devices);
}

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint and needs a CUDA Device"]
fn real_public_gptq_checkpoint_generates_on_cuda() {
    if let Some((cuda, device_count)) = cuda_provider() {
        let devices = format!("{device_count} GPU(s)");
        generate("cuda gptq", cuda, device_count, &devices);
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

/// Generates from the checkpoint. Every projection must be kept as `Q4_0`
/// blocks, or, with the Provider's packed weights turned off, be recorded as
/// dequantized from them.
fn generate(label: &str, provider: Arc<dyn Provider>, device_count: usize, devices: &str) {
    let (ingested, tokenizer, load_started) =
        ingest("MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR", &QWEN_GPTQ);
    let weights = generate_ingested(
        label,
        "The capital of France is",
        ingested,
        tokenizer,
        load_started,
        provider,
        device_count,
        devices,
    );
    let packed = weights
        .iter()
        .filter(|(_, weight)| weight.form == WeightStorageForm::Packed(PackedWeightFormat::Q4_0))
        .count();
    let dequantized = weights.dequantized().count();
    let declined = [
        "MAGNETAR_CUDA_PACKED_WEIGHTS",
        "MAGNETAR_CPU_PACKED_WEIGHTS",
    ]
    .iter()
    .any(|variable| std::env::var(variable).as_deref() == Ok("0"));
    assert_eq!(
        (packed, dequantized),
        if declined {
            (0, PROJECTIONS)
        } else {
            (PROJECTIONS, 0)
        },
        "projections kept as Q4_0 blocks, and dequantized: {weights}"
    );
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference"]
fn real_public_gptq_checkpoint_quality_on_native_cpu() {
    quality("cpu-native", &|| native_cpu_provider().0);
}

#[test]
#[ignore = "downloads/holds a real quantized checkpoint and its ~1GB reference, and needs a CUDA Device"]
fn real_public_gptq_checkpoint_quality_on_cuda() {
    if cuda_provider().is_some() {
        quality("cuda", &|| cuda_provider().expect("it was available").0);
    }
}

/// How far the quantized checkpoint may move the perplexity of its reference.
/// The loss is its publisher's, so this is no quality target: it is twice what
/// the first texts lose (11.5 %), to catch codes or scales read in the wrong
/// place.
const MAX_PERPLEXITY_CHANGE: f64 = 0.25;

/// The GPTQ checkpoint against the one it was quantized from, on the pinned
/// corpus (`execute-direct-quantized-weights` 3.2): perplexity and logits over
/// the tokens that follow each text, greedy tokens, weight bytes and times.
/// Both run the same token ids. A3 has nothing to say here: it judges two paths
/// of one checkpoint, and these are two checkpoints.
fn quality(label: &str, provider: &dyn Fn() -> Arc<dyn Provider>) {
    // 48 shares of the corpus: the shortest holds 721 tokens, prompt and
    // scored tokens together.
    let cases = parse_cases(&env_or("MAGNETAR_QWEN_GPTQ_QUALITY_CASES", "512x48"));
    let [case] = cases[..] else {
        panic!("one case, as in 512x48: {cases:?}");
    };
    let mut prompts = Vec::new();
    let mut sides = Vec::new();
    for (name, dir_env, profile) in [
        (
            "unquantized",
            "MAGNETAR_QWEN_GPTQ_REFERENCE_DIR",
            &QWEN2_5_0_5B_INSTRUCT,
        ),
        ("GPTQ", "MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR", &QWEN_GPTQ),
    ] {
        let (mut ingested, tokenizer, _) = ingest(dir_env, profile);
        let texts = corpus_prompts(tokenizer.as_ref(), case);
        if prompts.is_empty() {
            prompts = texts;
        } else {
            assert_eq!(texts, prompts, "the two tokenizers encode the corpus alike");
        }
        let mut model = load_ingested(&mut ingested, tokenizer, provider(), NEW_TOKENS as u32);
        let runs: Vec<Run> = prompts
            .iter()
            .map(|(prompt, following)| run(&mut model, KvPrecisions::default(), prompt, following))
            .collect();
        eprintln!(
            "[{label} gptq quality] {name}: {}",
            model.weight_storage().cloned().unwrap_or_default()
        );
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
        "[{label} gptq quality] {} {}, {} texts of {} tokens, {NEW_TOKENS} scored after each",
        dataset.name, dataset.revision, case.texts, case.prompt_tokens
    );
    for (name, runs) in &sides {
        let of = |time: fn(&Run) -> f64| median(&runs.iter().map(time).collect::<Vec<_>>());
        eprintln!(
            "[{label} gptq quality] {name}: perplexity {:.5}, median TTFT {:.1} ms, TPOT {:.2} ms",
            perplexity(runs),
            of(|run| run.ttft_ms),
            of(|run| run.tpot_ms),
        );
    }
    let change = perplexity(quantized) / perplexity(reference) - 1.0;
    eprintln!(
        "[{label} gptq quality] GPTQ against unquantized: perplexity {:+.3} %, logits differ by \
         {:.3} on average and {:.2} at most, same most likely token at {same_top} of {} positions, \
         same {NEW_TOKENS} greedy tokens on {same_tokens} of {} texts",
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
