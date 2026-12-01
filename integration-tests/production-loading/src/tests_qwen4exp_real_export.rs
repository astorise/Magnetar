//! `support-qwen38-flash-next` task 4.1, the last item: the real ISTA-DASLab
//! export of Qwen3.8-Flash-Next (`IQ2_XS`, a split set of 39.2 GB and 28.8 GB)
//! on the optimized CPU Provider, its routed experts read by expert from the
//! loader's read-only mapping (design D11) and its n-gram table read by row
//! (D8).
//!
//! There is no `transformers` reference at this size (the model is 120 billion
//! parameters), so this is not a numerical qualification: it checks that the
//! model loads without staging an expert, that every step's logits are finite,
//! and that the text it generates is text, and it reports what the run cost:
//! how long ingestion, loading and every step took, the bytes of experts and
//! of n-gram rows each step read, and the memory the process and the page
//! cache held. That is the baseline the GPU expert cache (task 4.2) is
//! measured against.
//!
//! The ignored test is run by `.github/workflows/qwen4exp-real-export.yml`,
//! which downloads the two files, pinned by revision, size and digest.
//! To run it by hand: put both files in one directory and
//!
//!     MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR=<that directory> \
//!     cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!       qwen4exp_real_export -- --include-ignored --nocapture
//!
//! `MAGNETAR_QWEN4EXP_PROMPT` (default "The capital of France is"),
//! `MAGNETAR_QWEN4EXP_MAX_TOKENS` (default 8) and `MAGNETAR_QWEN4EXP_REPORT`
//! (a Markdown file the report is written to) tune it.

use crate::mapped_tables::MappedTables;
use magnetar_loader_gguf::{GgufIngestor, GgufTokenizer};
use magnetar_provider_cpu::native::{NativeCpuExecutor, NativeCpuProvider};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{
    GenerationParameters, ModelArtifactSource, ProductionGenerationRequest, ProductionLoadedModel,
    PromptInput, StopConditions, production_model_fixture,
};
use std::fmt::Write as _;
use std::io::Read;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

fn export_dir() -> PathBuf {
    std::env::var_os("MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR")
        .map(PathBuf::from)
        .expect(
            "MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR names the directory holding the export's two \
             files (`...-00001-of-00002.gguf` and `...-00002-of-00002.gguf`)",
        )
}

/// The first shard of the split set in `dir` (or its `model.gguf`, which is
/// how this test is tried on a tiny file before it is run on the export).
fn first_shard(dir: &Path) -> PathBuf {
    if dir.join("model.gguf").exists() {
        return dir.join("model.gguf");
    }
    let mut firsts: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the export's directory is readable")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("-00001-of-00002.gguf"))
        })
        .collect();
    firsts.sort();
    assert_eq!(firsts.len(), 1, "one split set in {dir:?}: {firsts:?}");
    firsts.remove(0)
}

/// The GGUF metadata of `path`, parsed from a prefix of the file (the
/// vocabulary and merges are a few megabytes of a 39 GB file).
fn read_metadata(
    path: &Path,
) -> std::collections::BTreeMap<String, magnetar_format_gguf::GgufMetadataValue> {
    let mut file = std::fs::File::open(path).expect("the first shard opens");
    let length = file.metadata().expect("the first shard has a length").len();
    let mut prefix = Vec::new();
    let mut want = (16u64 << 20).min(length);
    loop {
        let have = prefix.len() as u64;
        (&mut file)
            .take(want - have)
            .read_to_end(&mut prefix)
            .expect("the first shard reads");
        match magnetar_format_gguf::parse_prefix(&prefix, length) {
            Err(magnetar_format_gguf::GgufError::UnexpectedEof { .. }) if want < length => {
                want = want.saturating_mul(2).min(length);
            }
            parsed => return parsed.expect("the first shard's header parses").metadata,
        }
    }
}

/// `/proc/meminfo`'s `Cached`, in bytes.
fn page_cache_bytes() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|line| line.starts_with("Cached:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// A field of `/proc/self/status` (`VmRSS`, `VmHWM`), in bytes.
fn process_bytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with(field))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

fn gib(bytes: Option<u64>) -> String {
    bytes.map_or("?".to_string(), |bytes| {
        format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
    })
}

#[test]
#[ignore = "needs the 68 GB ISTA-DASLab export (MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR); run by qwen4exp-real-export.yml"]
fn qwen4exp_real_export_generates_on_the_cpu() {
    let dir = export_dir();
    let prompt = std::env::var("MAGNETAR_QWEN4EXP_PROMPT")
        .unwrap_or_else(|_| "The capital of France is".to_string());
    let max_tokens: usize = std::env::var("MAGNETAR_QWEN4EXP_MAX_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let mut report = String::new();

    // The loader reads the header of the first shard, lists the second's
    // tensors and hashes every file once.
    let ingest_clock = Instant::now();
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.clone()),
        dir.clone(),
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .unwrap_or_else(|error| panic!("the export ingests: {error}"));
    let ingest = ingest_clock.elapsed();
    assert_eq!(ingested.manifest.architecture.family, "qwen4exp");
    let config = ingested
        .manifest
        .architecture_config
        .as_ref()
        .expect("the architecture config was normalized");
    let layers = config.num_hidden_layers as usize;
    let vocab = config.vocab_size;
    let tokenizer = GgufTokenizer::from_gguf_metadata(
        &read_metadata(&first_shard(&dir)),
        "qwen3.8-flash-next",
        Some(vocab),
    )
    .expect("the export's own vocabulary builds a tokenizer");
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let component = crate::test_support::real_component_for_architecture_family("qwen4exp");
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer.metadata().clone(),
        tokenizer,
    )
    .expect("the production fixture builds");

    // The experts' and the n-gram table's mappings, counted. Nothing else is
    // wrapped: every other weight is staged as for any model.
    let (ngram_source, ngram) =
        MappedTables::observing(ingested.payload_source.clone(), ".ple.table");
    let (expert_source, experts) = MappedTables::observing(Arc::new(ngram_source), ".moe.experts_");
    let expert_source: Arc<dyn ProductionArtifactPayloadSource> = Arc::new(expert_source);

    let load_clock = Instant::now();
    let provider = Arc::new(NativeCpuProvider::with_executor(NativeCpuExecutor::new()));
    let mut model = ProductionLoadedModel::load_with_component(
        fixture,
        expert_source.as_ref(),
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone()),
        provider,
        Some(component),
    )
    .unwrap_or_else(|error| panic!("the export loads: {error}"));
    let load = load_clock.elapsed();
    let after_load = (process_bytes("VmRSS"), page_cache_bytes());

    let mapped = experts.mapped.lock().unwrap().clone();
    let whole = experts.read_whole.lock().unwrap().clone();
    let _ = writeln!(
        report,
        "## Qwen3.8-Flash-Next `IQ2_XS` on the optimized CPU Provider\n"
    );
    let _ = writeln!(
        report,
        "- ingestion {:.1} s, loading {:.1} s; {} layers, vocabulary {vocab}",
        ingest.as_secs_f64(),
        load.as_secs_f64(),
        layers
    );
    let _ = writeln!(
        report,
        "- expert tensors mapped as tables: {} (read whole: {}); n-gram tables mapped: {}",
        mapped.len(),
        whole.len(),
        ngram.mapped.lock().unwrap().len()
    );
    let _ = writeln!(
        report,
        "- after loading: process {}, page cache {}",
        gib(after_load.0),
        gib(after_load.1)
    );
    eprintln!("{report}");
    assert_eq!(
        mapped.len(),
        3 * layers,
        "gate, up and down of every layer are mapped as tables: {mapped:?}"
    );
    assert!(
        whole.is_empty(),
        "no expert tensor is read whole: {whole:?}"
    );

    // One prefill, then a decode step per token: each step's time, and the
    // bytes of experts and rows of the n-gram table it read.
    let steps: std::sync::Mutex<Vec<(Duration, u64, u64)>> = std::sync::Mutex::new(Vec::new());
    let clock = std::cell::Cell::new(Instant::now());
    let (mut expert_seen, mut ngram_seen) = (0u64, 0u64);
    let non_finite = std::cell::Cell::new(0usize);
    let request = ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt.clone()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(max_tokens),
        max_generation_millis: None,
    };
    clock.set(Instant::now());
    let outcome = model
        .generate_streaming_with_logits(
            request,
            None,
            &mut |_| ControlFlow::Continue(()),
            &mut |logits| {
                let elapsed = clock.get().elapsed();
                let (experts_now, ngram_now) = (
                    experts.bytes_read.load(Ordering::Relaxed),
                    ngram.bytes_read.load(Ordering::Relaxed),
                );
                steps.lock().unwrap().push((
                    elapsed,
                    experts_now - expert_seen,
                    ngram_now - ngram_seen,
                ));
                expert_seen = experts_now;
                ngram_seen = ngram_now;
                non_finite.set(non_finite.get() + logits.iter().filter(|v| !v.is_finite()).count());
                clock.set(Instant::now());
            },
        )
        .unwrap_or_else(|error| panic!("the export generates: {error}"));

    let generated = &outcome.result.output.generated_token_ids;
    let _ = writeln!(
        report,
        "\n| step | seconds | expert bytes read | n-gram bytes read |"
    );
    let _ = writeln!(report, "| --- | ---: | ---: | ---: |");
    for (index, (elapsed, expert_bytes, ngram_bytes)) in steps.lock().unwrap().iter().enumerate() {
        let label = if index == 0 {
            "prefill".to_string()
        } else {
            format!("decode {index}")
        };
        let _ = writeln!(
            report,
            "| {label} | {:.2} | {expert_bytes} | {ngram_bytes} |",
            elapsed.as_secs_f64()
        );
    }
    let _ = writeln!(
        report,
        "\n- prompt {prompt:?}; generated {} tokens {generated:?}: {:?}",
        generated.len(),
        outcome.text
    );
    let _ = writeln!(
        report,
        "- expert reads {} ({} bytes), prefetch hints {}; n-gram row reads {}",
        experts.reads.load(Ordering::Relaxed),
        experts.bytes_read.load(Ordering::Relaxed),
        experts.prefetches.load(Ordering::Relaxed),
        ngram.reads.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        report,
        "- at the end: process {} (peak {}), page cache {}",
        gib(process_bytes("VmRSS")),
        gib(process_bytes("VmHWM")),
        gib(page_cache_bytes())
    );
    eprintln!("{report}");
    if let Some(path) = std::env::var_os("MAGNETAR_QWEN4EXP_REPORT") {
        std::fs::write(&path, &report).expect("the report is written");
    }

    assert!(!generated.is_empty(), "the export generated a token");
    assert_eq!(non_finite.get(), 0, "every step's logits are finite");
    assert!(
        !outcome.text.starts_with("[generated token ids:"),
        "the generated tokens decode as text: {}",
        outcome.text
    );
}
