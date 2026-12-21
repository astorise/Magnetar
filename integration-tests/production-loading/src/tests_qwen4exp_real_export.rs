//! `support-qwen38-flash-next` task 4.1, the last item: the real ISTA-DASLab
//! export of Qwen3.8-Flash-Next (`IQ2_XS`, a split set of 39.2 GB and 28.8 GB)
//! on the optimized CPU Provider, its routed experts read by expert from the
//! loader's read-only mapping (design D11) and its n-gram table read by row
//! (D8).
//!
//! There is no `transformers` reference at this size (the model is 120 billion
//! parameters), so this is not a numerical qualification: it checks that the
//! model loads without staging an expert, that every step's logits are finite,
//! and that the text it generates is text, and it reports what the run cost
//! and where it went. That is the baseline the GPU expert cache (task 4.2) is
//! measured against, and the profile of a decode step that says what to
//! speed up first.
//!
//! The same prompt runs several times on one loaded model: **cold** (the
//! page cache dropped when the system allows it, so the experts come off the
//! disk), then **warm** (the experts the first pass touched are cached, so
//! what is left is compute), with the Runtime's phase attribution on. Each
//! pass reports every step's time, the bytes of experts it read and the
//! time spent copying them out of the mapping, the optimized CPU Provider's
//! per-Kernel profile, and how the table-reading `moe-experts` split its
//! time between the router, reading the experts and the packed matmuls.
//! `MAGNETAR_QWEN4EXP_SCALING_THREADS` (a comma-separated list, e.g.
//! `4,2`) then reloads the model with that many threads and runs the warm
//! prompt again: a run that does not slow down as threads leave is not
//! bound by them.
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
//! (a Markdown file the report is written to) tune it, and
//! `MAGNETAR_QWEN4EXP_SCALING_THREADS` adds the thread-scaling runs.
//! `MAGNETAR_QWEN4EXP_STALL_SECONDS` ends a generation that makes no progress
//! for that long, after printing what every thread was doing (`stall_watch.rs`).

use crate::mapped_tables::{MappedTables, TableUse};
use crate::stall_watch::StallWatch;
use magnetar_loader_gguf::{GgufIngestor, GgufTokenizer};
use magnetar_provider_cpu::native::{CpuProfile, NativeCpuExecutor, NativeCpuProvider};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::phase_attribution::{PhaseAttributionReport, StepKind};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, Tokenizer};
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
use std::time::Instant;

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

/// One step of a pass: its time, and what it read.
struct Step {
    seconds: f64,
    expert_bytes: u64,
    /// Seconds spent copying experts out of the mapping (serial, in the
    /// Kernel's own thread).
    expert_read_seconds: f64,
    ngram_bytes: u64,
    /// The best logit less the second best: how far the step's choice is from
    /// being a tie, which another summation order could flip.
    margin: f32,
}

/// One generation of the prompt.
struct Pass {
    steps: Vec<Step>,
    generated: Vec<u32>,
    text: String,
    non_finite: usize,
    /// Every step's full logits (the vocabulary is 248,320 values, 1 MB a
    /// step), to compare passes.
    logits: Vec<Vec<f32>>,
}

/// Generates `prompt` on `model`, one record per step (the prefill, then a
/// decode step for every token after the first).
fn generate(
    model: &mut ProductionLoadedModel,
    prompt: &str,
    max_tokens: usize,
    experts: &TableUse,
    ngram: &TableUse,
) -> Pass {
    generate_with(model, prompt, max_tokens, experts, ngram, &mut || {})
}

/// [`generate`], calling `after_prefill` once the first step (the prefill) has
/// produced its logits and before the second one starts: the moment a report
/// can split what the prefill did from what the decode steps do.
fn generate_with(
    model: &mut ProductionLoadedModel,
    prompt: &str,
    max_tokens: usize,
    experts: &TableUse,
    ngram: &TableUse,
    after_prefill: &mut dyn FnMut(),
) -> Pass {
    let steps = std::cell::RefCell::new(Vec::new());
    let clock = std::cell::Cell::new(Instant::now());
    let non_finite = std::cell::Cell::new(0usize);
    let all_logits = std::cell::RefCell::new(Vec::new());
    let seen = std::cell::Cell::new((
        experts.bytes_read.load(Ordering::Relaxed),
        experts.read_nanos.load(Ordering::Relaxed),
        ngram.bytes_read.load(Ordering::Relaxed),
    ));
    let request = ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt.to_string()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(max_tokens),
        max_generation_millis: None,
    };
    // `MAGNETAR_QWEN4EXP_STALL_SECONDS` arms a watch that dumps what the
    // process is doing, and ends it, when a step's logits do not arrive.
    let stall_watch = StallWatch::arm(format!(
        "generating a prompt of {} bytes, up to {max_tokens} tokens",
        prompt.len()
    ));
    clock.set(Instant::now());
    let outcome = model
        .generate_streaming_with_logits(
            request,
            None,
            &mut |_| ControlFlow::Continue(()),
            &mut |logits| {
                if let Some(watch) = &stall_watch {
                    watch.beat();
                }
                let seconds = clock.get().elapsed().as_secs_f64();
                let now = (
                    experts.bytes_read.load(Ordering::Relaxed),
                    experts.read_nanos.load(Ordering::Relaxed),
                    ngram.bytes_read.load(Ordering::Relaxed),
                );
                let before = seen.replace(now);
                let (mut best, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &logit in logits {
                    if logit > best {
                        (best, second) = (logit, best);
                    } else if logit > second {
                        second = logit;
                    }
                }
                steps.borrow_mut().push(Step {
                    seconds,
                    expert_bytes: now.0 - before.0,
                    expert_read_seconds: (now.1 - before.1) as f64 / 1e9,
                    ngram_bytes: now.2 - before.2,
                    margin: best - second,
                });
                non_finite.set(non_finite.get() + logits.iter().filter(|v| !v.is_finite()).count());
                all_logits.borrow_mut().push(logits.to_vec());
                if steps.borrow().len() == 1 {
                    after_prefill();
                }
                clock.set(Instant::now());
            },
        )
        .unwrap_or_else(|error| panic!("the export generates: {error}"));
    Pass {
        steps: steps.into_inner(),
        generated: outcome.result.output.generated_token_ids.clone(),
        text: outcome.text,
        non_finite: non_finite.get(),
        logits: all_logits.into_inner(),
    }
}

/// How far one pass's logits are from another's at one step.
struct LogitDifference {
    step: usize,
    /// The largest `|difference|`, where, and the reference logit there.
    max_abs: f32,
    at: usize,
    reference_there: f32,
    /// The root mean square of the differences.
    rms: f64,
    /// The largest `|logit|` of the reference's step: the scale the
    /// difference is read against.
    scale: f32,
    same_top: bool,
}

/// `other`'s logits against `reference`'s, step by step, for the steps that
/// compute from the same context: every step while the two passes generate
/// the same tokens, and the first step they differ at (it chooses from the
/// same context; the ones after it do not).
fn compare_logits(reference: &Pass, other: &Pass) -> Vec<LogitDifference> {
    let comparable = reference.logits.len().min(other.logits.len());
    let agreeing = reference
        .generated
        .iter()
        .zip(&other.generated)
        .take_while(|(a, b)| a == b)
        .count();
    let until = (agreeing + 1).min(comparable);
    (0..until)
        .map(|step| {
            let (a, b) = (&reference.logits[step], &other.logits[step]);
            let (mut max_abs, mut at, mut sum_squares) = (0.0_f32, 0, 0.0_f64);
            for (index, (x, y)) in a.iter().zip(b).enumerate() {
                let difference = (x - y).abs();
                sum_squares += f64::from(difference) * f64::from(difference);
                if difference > max_abs {
                    (max_abs, at) = (difference, index);
                }
            }
            let top = |logits: &[f32]| {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .map(|(index, _)| index)
            };
            LogitDifference {
                step,
                max_abs,
                at,
                reference_there: a[at],
                rms: (sum_squares / a.len() as f64).sqrt(),
                scale: a
                    .iter()
                    .fold(0.0_f32, |scale, value| scale.max(value.abs())),
                same_top: top(a) == top(b),
            }
        })
        .collect()
}

fn write_logit_differences(report: &mut String, title: &str, differences: &[LogitDifference]) {
    let _ = writeln!(report, "\n{title}\n");
    let _ = writeln!(
        report,
        "| step | max abs difference | at token (reference logit) | rms difference | largest logit | same top token |"
    );
    let _ = writeln!(report, "| --- | ---: | ---: | ---: | ---: | --- |");
    for difference in differences {
        let _ = writeln!(
            report,
            "| {} | {:.3e} | {} ({:.2}) | {:.3e} | {:.2} | {} |",
            step_label(difference.step),
            difference.max_abs,
            difference.at,
            difference.reference_there,
            difference.rms,
            difference.scale,
            difference.same_top
        );
    }
}

fn step_label(index: usize) -> String {
    if index == 0 {
        "prefill".to_string()
    } else {
        format!("decode {index}")
    }
}

/// The median of the decode steps' seconds (the steps after the prefill).
fn median_decode(pass: &Pass) -> f64 {
    let mut decode: Vec<f64> = pass.steps.iter().skip(1).map(|step| step.seconds).collect();
    decode.sort_by(f64::total_cmp);
    decode.get(decode.len() / 2).copied().unwrap_or(f64::NAN)
}

/// A pass's steps, the Provider's profile of the whole pass, and where the
/// table-reading `moe-experts` spent its time.
fn write_pass(report: &mut String, title: &str, pass: &Pass, profile: &CpuProfile) {
    let _ = writeln!(report, "\n### {title}\n");
    let _ = writeln!(
        report,
        "| step | seconds | expert MB read | seconds copying experts | n-gram bytes | top-2 margin |"
    );
    let _ = writeln!(report, "| --- | ---: | ---: | ---: | ---: | ---: |");
    for (index, step) in pass.steps.iter().enumerate() {
        let _ = writeln!(
            report,
            "| {} | {:.2} | {:.0} | {:.2} | {} | {:.3} |",
            step_label(index),
            step.seconds,
            step.expert_bytes as f64 / 1e6,
            step.expert_read_seconds,
            step.ngram_bytes,
            step.margin
        );
    }
    let _ = writeln!(
        report,
        "\ngenerated {} tokens {:?}: {:?}; median decode step {:.2} s",
        pass.generated.len(),
        pass.generated,
        pass.text,
        median_decode(pass)
    );
    let total: f64 = pass.steps.iter().map(|step| step.seconds).sum();
    let experts = &profile.experts;
    let _ = writeln!(
        report,
        "\n`moe-experts` over the pass ({} calls, {} experts run, {:.0} MB read): router and hints {:.2} s, \
         reading the experts {:.2} s, the packed matmuls with the activation and the combine {:.2} s \
         (of {total:.1} s)",
        experts.calls,
        experts.experts,
        experts.bytes_read as f64 / 1e6,
        experts.route_seconds,
        experts.read_seconds,
        experts.compute_seconds
    );
    if !profile.kernels.is_empty() {
        let _ = writeln!(report, "\n| Kernel | calls | seconds | ms each |");
        let _ = writeln!(report, "| --- | ---: | ---: | ---: |");
        for (name, calls, seconds) in profile.kernels.iter().take(14) {
            let _ = writeln!(
                report,
                "| {name} | {calls} | {seconds:.2} | {:.2} |",
                seconds * 1e3 / (*calls).max(1) as f64
            );
        }
        let _ = writeln!(
            report,
            "\npacked weights expanded to f32 for a Kernel without a packed path: {} ({:.2} s)",
            profile.expanded.0, profile.expanded.1
        );
    }
}

/// The Runtime's phase attribution of the decode and prefill steps: the
/// leaves that took the most host time.
fn write_phases(report: &mut String, phases: &PhaseAttributionReport) {
    for summary in &phases.summaries {
        if !matches!(summary.kind, StepKind::Decode | StepKind::Prefill) {
            continue;
        }
        let steps = summary.steps.max(1) as f64;
        let _ = writeln!(
            report,
            "\nPhase attribution, {:?}: {} steps, {:.2} s of wall time ({:.2} ms a step), {:.2} s unattributed ({:.2} ms a step)\n",
            summary.kind,
            summary.steps,
            summary.wall_micros as f64 / 1e6,
            summary.wall_micros as f64 / 1e3 / steps,
            summary.unattributed_micros as f64 / 1e6,
            summary.unattributed_micros as f64 / 1e3 / steps
        );
        let _ = writeln!(
            report,
            "| phase | operator | count | seconds | ms a step | us each |"
        );
        let _ = writeln!(report, "| --- | --- | ---: | ---: | ---: | ---: |");
        let mut leaves: Vec<_> = summary.phases.iter().collect();
        leaves.sort_by_key(|(_, total)| std::cmp::Reverse(total.host_micros));
        // Every leaf of a decode step: the point of the table is to say where
        // the host's time goes, so no row is dropped for being small.
        let limit = if summary.kind == StepKind::Decode {
            usize::MAX
        } else {
            12
        };
        for (key, total) in leaves.into_iter().take(limit) {
            let _ = writeln!(
                report,
                "| {:?} | {} | {} | {:.3} | {:.2} | {:.1} |",
                key.phase,
                key.operator.as_deref().unwrap_or(""),
                total.count,
                total.host_micros as f64 / 1e6,
                total.host_micros as f64 / 1e3 / steps,
                total.host_micros as f64 / total.count.max(1) as f64
            );
        }
        // The same time by phase, the operator set aside.
        let mut by_phase = std::collections::BTreeMap::new();
        for (key, total) in &summary.phases {
            let entry = by_phase
                .entry(format!("{:?}", key.phase))
                .or_insert((0u64, 0u64));
            entry.0 += total.count;
            entry.1 += total.host_micros;
        }
        let mut by_phase: Vec<_> = by_phase.into_iter().collect();
        by_phase.sort_by_key(|(_, (_, micros))| std::cmp::Reverse(*micros));
        let _ = writeln!(report, "\n| phase, all operators | count | ms a step |");
        let _ = writeln!(report, "| --- | ---: | ---: |");
        for (phase, (count, micros)) in by_phase {
            let _ = writeln!(
                report,
                "| {phase} | {count} | {:.2} |",
                micros as f64 / 1e3 / steps
            );
        }
    }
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
    // Each entry reloads the model on a Provider of that many threads; a
    // trailing `f` gives it f32 activations instead of int8 ones. An entry
    // twice reloads the same configuration twice.
    let scaling: Vec<(usize, bool)> = std::env::var("MAGNETAR_QWEN4EXP_SCALING_THREADS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|entry| {
            let entry = entry.trim();
            let (threads, int8) = match entry.strip_suffix('f') {
                Some(threads) => (threads, false),
                None => (entry, true),
            };
            threads.parse().ok().map(|threads| (threads, int8))
        })
        .collect();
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

    // The experts' and the n-gram table's mappings, counted. Nothing else is
    // wrapped: every other weight is staged as for any model.
    let (ngram_source, ngram) =
        MappedTables::observing(ingested.payload_source.clone(), ".ple.table");
    let (expert_source, experts) = MappedTables::observing(Arc::new(ngram_source), ".moe.experts_");
    let expert_source: Arc<dyn ProductionArtifactPayloadSource> = Arc::new(expert_source);

    // A model on a Provider of `threads` threads (all the CPU's when `None`),
    // profiling, with the handle to read its profile.
    let load = |configuration: Option<(usize, bool)>| {
        let started = Instant::now();
        let executor = match configuration {
            Some((threads, true)) => NativeCpuExecutor::with_threads(threads),
            // The other controls are the defaults `new()` takes.
            Some((threads, false)) => NativeCpuExecutor::with_pools(true, false, threads, None),
            None => NativeCpuExecutor::new(),
        }
        .profiled();
        let provider = Arc::new(NativeCpuProvider::with_executor(executor));
        let handle = provider.executor();
        let fixture = production_model_fixture(
            ingested.manifest.clone(),
            tokenizer.metadata().clone(),
            tokenizer.clone(),
        )
        .expect("the production fixture builds");
        let model = ProductionLoadedModel::load_with_component(
            fixture,
            expert_source.as_ref(),
            ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone()),
            provider,
            Some(crate::test_support::real_component_for_architecture_family(
                "qwen4exp",
            )),
        )
        .unwrap_or_else(|error| panic!("the export loads: {error}"));
        (model, handle, started.elapsed())
    };
    let (mut model, executor, loading) = load(None);
    let after_load = (process_bytes("VmRSS"), page_cache_bytes());

    let mapped = experts.mapped.lock().unwrap().clone();
    let whole = experts.read_whole.lock().unwrap().clone();
    let _ = writeln!(
        report,
        "## Qwen3.8-Flash-Next `IQ2_XS` on the optimized CPU Provider\n"
    );
    let _ = writeln!(
        report,
        "- ingestion {:.1} s, loading {:.1} s; {layers} layers, vocabulary {vocab}",
        ingest.as_secs_f64(),
        loading.as_secs_f64(),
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
    let write_report = |report: &str| {
        eprintln!("{report}");
        if let Some(path) = std::env::var_os("MAGNETAR_QWEN4EXP_REPORT") {
            std::fs::write(&path, report).expect("the report is written");
        }
    };

    // Cold: the experts come off the disk when the page cache can be
    // dropped (it needs the right to write `/proc/sys/vm/drop_caches`).
    let dropped = crate::mapped_tables::drop_page_cache();
    let _ = writeln!(
        report,
        "- page cache dropped before the cold pass: {dropped} (now {})",
        gib(page_cache_bytes())
    );
    let _ = executor.take_profile();
    let cold = generate(&mut model, &prompt, max_tokens, &experts, &ngram);
    write_pass(&mut report, "Cold pass", &cold, &executor.take_profile());
    write_report(&report);

    // Warm, with the phase attribution on: the same prompt chooses the same
    // experts, now in the page cache.
    model.enable_phase_attribution();
    let warm = generate(&mut model, &prompt, max_tokens, &experts, &ngram);
    let phases = model.take_phase_attribution();
    model.disable_phase_attribution();
    write_pass(&mut report, "Warm pass", &warm, &executor.take_profile());
    write_phases(&mut report, &phases);
    // The same threads, run twice: identical bit for bit when nothing in the
    // Provider depends on timing.
    let all = std::thread::available_parallelism().map_or(1, |count| count.get());
    write_logit_differences(
        &mut report,
        &format!("Logits, the cold pass against the warm one ({all} threads both)"),
        &compare_logits(&warm, &cold),
    );
    let _ = writeln!(
        report,
        "\n- at the end: process {} (peak {}), page cache {}",
        gib(process_bytes("VmRSS")),
        gib(process_bytes("VmHWM")),
        gib(page_cache_bytes())
    );
    write_report(&report);

    // The warm prompt again on a reloaded model with other settings: how the
    // median decode step moves tells whether the threads bound it, and how
    // the logits move says what depends on them (or on the reload, or on the
    // int8 activations).
    if !scaling.is_empty() {
        let label = |(threads, int8): (usize, bool)| {
            if int8 {
                format!("{threads} threads")
            } else {
                format!("{threads} threads, f32 activations")
            }
        };
        let mut rows = vec![format!(
            "| {all} threads (the warm pass above) | {:.2} | {:.2} |",
            warm.steps[0].seconds,
            median_decode(&warm)
        )];
        let mut notes = Vec::new();
        let mut done: Vec<((usize, bool), Pass)> = Vec::new();
        let mut differences = Vec::new();
        drop(model);
        for configuration in scaling {
            let (mut model, executor, _) = load(Some(configuration));
            let pass = generate(&mut model, &prompt, max_tokens, &experts, &ngram);
            let profile = executor.take_profile();
            let name = label(configuration);
            rows.push(format!(
                "| {name} | {:.2} | {:.2} |",
                pass.steps[0].seconds,
                median_decode(&pass)
            ));
            notes.push(format!(
                "- {name}: `moe-experts` read {:.2} s and computed {:.2} s over {} experts",
                profile.experts.read_seconds,
                profile.experts.compute_seconds,
                profile.experts.experts
            ));
            // Another configuration may sum in another order: the same tokens
            // unless a step was close to a tie. Say where it was not.
            let agreement = match pass
                .generated
                .iter()
                .zip(&warm.generated)
                .position(|(other, first)| other != first)
            {
                None => "the same tokens".to_string(),
                Some(step) => format!(
                    "different from the token {} on ({:?} against {:?}); the {all}-thread \
                     margin at that step was {:.3}",
                    step + 1,
                    pass.generated,
                    warm.generated,
                    warm.steps[step].margin
                ),
            };
            notes.push(format!("- {name}: {agreement}"));
            differences.push((
                format!("{name} against {all} threads"),
                compare_logits(&warm, &pass),
            ));
            // An f32-activation pass against the first one: with no int8
            // rounding to amplify it, another thread count should differ by
            // f32 reordering only.
            if !configuration.1
                && let Some((first, base)) = done.iter().find(|((_, int8), _)| !*int8)
            {
                let same_tokens = if base.generated == pass.generated {
                    "the same tokens".to_string()
                } else {
                    format!(
                        "other tokens ({:?} against {:?})",
                        pass.generated, base.generated
                    )
                };
                notes.push(format!(
                    "- {name}, against the first f32-activation pass ({}): {same_tokens}",
                    label(*first)
                ));
                differences.push((
                    format!(
                        "{name} against the first f32-activation pass ({})",
                        label(*first)
                    ),
                    compare_logits(base, &pass),
                ));
            }
            // Against the earlier reload of the same configuration, if any.
            if let Some((_, earlier)) = done.iter().find(|(seen, _)| *seen == configuration) {
                differences.push((
                    format!("{name}, reloaded, against the first load of the same"),
                    compare_logits(earlier, &pass),
                ));
            }
            done.push((configuration, pass));
        }
        let _ = writeln!(report, "\n### Threads\n");
        let _ = writeln!(
            report,
            "| configuration | prefill seconds | median decode step seconds |"
        );
        let _ = writeln!(report, "| --- | ---: | ---: |");
        for row in rows {
            let _ = writeln!(report, "{row}");
        }
        let _ = writeln!(report);
        for note in notes {
            let _ = writeln!(report, "{note}");
        }
        for (title, differences) in &differences {
            write_logit_differences(&mut report, &format!("Logits, {title}"), differences);
        }
        write_report(&report);
    }

    assert!(!warm.generated.is_empty(), "the export generated a token");
    assert_eq!(cold.generated, warm.generated, "the passes agree");
    assert_eq!(
        cold.non_finite + warm.non_finite,
        0,
        "every step's logits are finite"
    );
    assert!(
        !warm.text.starts_with("[generated token ids:"),
        "the generated tokens decode as text: {}",
        warm.text
    );
}

/// The tokens `text` encodes to.
fn token_count(tokenizer: &dyn Tokenizer, text: &str) -> usize {
    tokenizer
        .encode(EncodeInput::new(text))
        .expect("the prompt encodes")
        .token_count
}

/// A text of at least `tokens` tokens: sentences on varied subjects, so the
/// router does not see one phrase 300 times.
fn prompt_of(tokenizer: &dyn Tokenizer, tokens: usize) -> String {
    prompt_shifted(tokenizer, tokens, 0)
}

/// [`prompt_of`], starting `shift` sentences in (and taking them in the reverse order when the
/// shift is odd): another text of the same size and subjects, so another routing.
fn prompt_shifted(tokenizer: &dyn Tokenizer, tokens: usize, shift: usize) -> String {
    const SENTENCES: [&str; 12] = [
        "The harbour town sits where a cold river meets the sea, and its fishing boats leave before dawn.",
        "A compiler turns text into a tree, the tree into a simpler tree, and that tree into instructions.",
        "In the eighteenth century, astronomers timed the transit of Venus from stations around the world.",
        "Bread rises because yeast eats sugar and releases gas that the stretched dough cannot let go.",
        "A good proof says why a statement is true, not only that every case has been checked.",
        "The orchestra tuned to a single note from the oboe while the audience settled into silence.",
        "Glaciers move slowly, carving valleys that look, from above, like long scars across the rock.",
        "To route a packet, each router only needs to know the next hop, never the whole path.",
        "The market opens at six, when the first trucks arrive with crates of apples and cabbages.",
        "Enzymes lower the energy a reaction needs, which is why a warm cell can do what a furnace does.",
        "She kept a notebook of every bird she saw, with the date, the weather and the sound it made.",
        "A bridge stays up because every piece either pulls or pushes, and none of them is asked for more.",
    ];
    let mut text = String::new();
    let mut index = 0;
    while token_count(tokenizer, &text) < tokens {
        let at = if shift % 2 == 1 {
            SENTENCES.len() - 1 - (index + shift) % SENTENCES.len()
        } else {
            (index + shift) % SENTENCES.len()
        };
        text.push_str(SENTENCES[at]);
        text.push(' ');
        index += 1;
    }
    text
}

/// [`prompt_shifted`] cut back, a word at a time, to at most `tokens` tokens: a text of that
/// size to within a word, where the sentences it is made of overshoot by up to a sentence.
fn prompt_exact(tokenizer: &dyn Tokenizer, tokens: usize, shift: usize) -> String {
    let mut text = prompt_shifted(tokenizer, tokens, shift);
    while token_count(tokenizer, &text) > tokens {
        match text.trim_end().rsplit_once(' ') {
            Some((head, _)) => text = head.to_string(),
            None => break,
        }
    }
    text
}

/// The look-ahead mode a name stands for (`always`, `adaptive`, `off`).
fn look_ahead_named(name: &str) -> Option<magnetar_provider_cuda::kernels::LookAhead> {
    use magnetar_provider_cuda::kernels::LookAhead;
    match name {
        "always" => Some(LookAhead::Always),
        "adaptive" => Some(LookAhead::Adaptive),
        "off" => Some(LookAhead::Off),
        _ => None,
    }
}

/// The container's CPU throttling so far, from its control group: the periods in which it ran out
/// of quota and the microseconds it waited.
fn cpu_throttling() -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat").ok()?;
    let value = |name: &str| {
        stat.lines()
            .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
    };
    Some((value("nr_throttled")?, value("throttled_usec")?))
}

/// What the process has read so far, by which way: the bytes fetched from the storage (`read_bytes`
/// of `/proc/self/io`, whether a direct read, a read call or a fault of the mapping brought them),
/// the bytes the read calls returned (`rchar`, the cache's hits included), the mapping's major
/// page faults, and the container's file cache. A prompt's difference says how much of its
/// reading the loader's read-ahead (direct reads) did and how much fell to the mapping.
#[derive(Clone, Copy)]
struct ProcessIo {
    storage: u64,
    calls: u64,
    major_faults: u64,
    file_cache: Option<u64>,
    /// The microseconds some task (`.0`) and every task (`.1`) of the container stalled on
    /// memory (`memory.pressure`) and on the drive (`io.pressure`).
    memory_stall: Option<(u64, u64)>,
    drive_stall: Option<(u64, u64)>,
    /// The pages the container's direct reclaim scanned (`pgscan_direct`: the allocating task
    /// itself freeing page cache) and the times it hit its memory limit (`memory.events`' `max`).
    direct_scan: Option<u64>,
    limit_hits: Option<u64>,
}

/// A pressure file's `total=` (microseconds) of its `some` and `full` lines.
fn pressure_totals(path: &str) -> Option<(u64, u64)> {
    let text = std::fs::read_to_string(path).ok()?;
    let total = |kind: &str| {
        text.lines()
            .find(|line| line.starts_with(kind))?
            .split_whitespace()
            .find_map(|word| word.strip_prefix("total=")?.parse::<u64>().ok())
    };
    Some((total("some ")?, total("full ")?))
}

fn process_io() -> Option<ProcessIo> {
    let io = std::fs::read_to_string("/proc/self/io").ok()?;
    let field = |name: &str| {
        io.lines()
            .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
    };
    // The command's name is in parentheses and may hold spaces: the fields count from after it,
    // and the major faults are the tenth (`majflt`, the twelfth of the line).
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let major_faults = stat
        .rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(9)?
        .parse()
        .ok()?;
    let memory_stat = std::fs::read_to_string("/sys/fs/cgroup/memory.stat").ok();
    let stat_field = |name: &str| {
        memory_stat.as_ref().and_then(|stat| {
            stat.lines()
                .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
        })
    };
    let limit_hits = std::fs::read_to_string("/sys/fs/cgroup/memory.events")
        .ok()
        .and_then(|events| {
            events
                .lines()
                .find_map(|line| line.strip_prefix("max ")?.trim().parse::<u64>().ok())
        });
    Some(ProcessIo {
        storage: field("read_bytes:")?,
        calls: field("rchar:")?,
        major_faults,
        file_cache: stat_field("file "),
        memory_stall: pressure_totals("/sys/fs/cgroup/memory.pressure"),
        drive_stall: pressure_totals("/sys/fs/cgroup/io.pressure"),
        direct_scan: stat_field("pgscan_direct "),
        limit_hits,
    })
}

/// The container's CPU quota (`cpu.max`: microseconds of CPU per period, then the period).
fn cpu_quota() -> String {
    std::fs::read_to_string("/sys/fs/cgroup/cpu.max")
        .map(|text| text.trim().to_string())
        .unwrap_or_else(|_| "no cgroup limit read".to_string())
}

/// Strata's protocol (`strata_bench.py`, benchmark/README.md): a short
/// question of about 46 tokens answered with 100 (first token and decode),
/// three times, and, with `long`, a prompt of about 4,019 tokens for the
/// prefill. The numbers to meet are Strata's of run 50529470989 (fork commit 1503ce9, 2026-12-19,
/// both GPUs, the pod held to 24 GiB, no drafter): 27.5 tokens/s (36.4 ms a token, 35.0 ms in the
/// median of the six warm requests), 0.91 s to the first token and 236 tokens/s for the prefill
/// (17.0 s). Its earlier run 48482270287 (commit 7db5058, same pod) was 24.9 tokens/s (40.2 ms,
/// 34.9 ms on a question asked again), 0.85 s and 232 tokens/s (17.3 s): the median moved because
/// the cold first round got faster, not the warm decode. Its run of 2026-11-24 (45446491115,
/// before the pod's limit) was 23.3 tokens/s, 1.15 s and 353 tokens/s.
/// With `MAGNETAR_QWEN4EXP_QUESTIONS=3` the questions are Strata's benchmark's way: three different
/// texts, the whole series asked three times, so a question comes back after the other two.
/// Each generation is measured with the cache's counts since the one before,
/// and, when nodes are synchronized, the Kernels' time by name.
#[allow(clippy::too_many_arguments)]
fn strata_protocol(
    report: &mut String,
    model: &mut ProductionLoadedModel,
    tokenizer: &dyn Tokenizer,
    rig: &CudaRig,
    experts: &TableUse,
    ngram: &TableUse,
    long: bool,
    write_report: &dyn Fn(&str),
) {
    let _ = writeln!(report, "\n### Strata protocol\n");
    let _ = writeln!(
        report,
        "| measure | tokens in | time to the first token | decode median | decode tokens/s | Strata |"
    );
    let _ = writeln!(report, "| --- | ---: | ---: | ---: | ---: | --- |");
    let short = prompt_of(tokenizer, 46);
    // A job's prefill options (the experts' preload, the readers of a prompt's reads, the mixers'
    // int8 projections), set before it runs; `None` leaves them as the environment has them.
    type Options = Option<(
        bool,
        usize,
        bool,
        u64,
        Option<magnetar_provider_cuda::kernels::LookAhead>,
    )>;
    let three_questions = std::env::var("MAGNETAR_QWEN4EXP_QUESTIONS")
        .map(|value| value.trim() == "3")
        .unwrap_or(false);
    let mut jobs: Vec<(&'static str, String, usize, &'static str, Options)> = if three_questions {
        // Sentences 0-2, 4-6 and 8-10 of the text: three texts of the same size with no sentence
        // in common, hence three routings.
        // `MAGNETAR_QWEN4EXP_QUESTION_SIZES` (three sizes in tokens, comma-separated) cuts each
        // question to that size, as Strata's three are 51, 43 and 46 tokens: the sentences
        // alone make ours 60, 60 and 66, and a prompt over 64 tokens takes other Kernels.
        let sizes: Option<Vec<usize>> = std::env::var("MAGNETAR_QWEN4EXP_QUESTION_SIZES")
            .ok()
            .map(|list| {
                list.split(',')
                    .filter_map(|size| size.trim().parse().ok())
                    .collect::<Vec<usize>>()
            })
            .filter(|sizes| sizes.len() == 3 && sizes.iter().all(|size| *size > 0));
        let questions = match &sizes {
            Some(sizes) => [
                prompt_exact(tokenizer, sizes[0], 0),
                prompt_exact(tokenizer, sizes[1], 4),
                prompt_exact(tokenizer, sizes[2], 8),
            ],
            None => [
                prompt_shifted(tokenizer, 46, 0),
                prompt_shifted(tokenizer, 46, 4),
                prompt_shifted(tokenizer, 46, 8),
            ],
        };
        // `MAGNETAR_QWEN4EXP_QUESTION_TOKENS` is how many tokens each question asks for (100, as
        // Strata's protocol does): at 1 a pass is the prefill alone, and the kernel and node
        // tables printed after it are the first token's.
        let asked: usize = std::env::var("MAGNETAR_QWEN4EXP_QUESTION_TOKENS")
            .ok()
            .and_then(|count| count.trim().parse().ok())
            .filter(|count| *count > 0)
            .unwrap_or(100);
        let mut jobs = Vec::new();
        for run in 1..=3usize {
            for (number, text) in questions.iter().enumerate() {
                let title: &'static str =
                    Box::leak(format!("question {}, run {run}", number + 1).into_boxed_str());
                let strata = if run == 1 && number == 0 {
                    "27.5 tok/s, 0.91 s"
                } else {
                    ""
                };
                jobs.push((title, text.clone(), asked, strata, None));
            }
        }
        jobs
    } else {
        vec![
            (
                "short question, run 1",
                short.clone(),
                100,
                "27.5 tok/s, 0.91 s",
                None,
            ),
            ("short question, run 2", short.clone(), 100, "", None),
            ("short question, run 3", short, 100, "", None),
        ]
    };
    // The prompt of about 4K tokens, `MAGNETAR_QWEN4EXP_LONG_RUNS` times (one by default):
    // Strata's protocol takes the median of three after a warm-up, its caches kept as
    // they evolve, where a first run reads the experts cold.
    let long_runs = std::env::var("MAGNETAR_QWEN4EXP_LONG_RUNS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|runs| *runs > 0)
        .unwrap_or(1);
    // `MAGNETAR_QWEN4EXP_LONG_VARIANTS` runs the prompt in turn with each of several settings of
    // the prefill's host side, in the same process and over the same drive (the runs of a
    // variant are not alone in a job, where the storage varies by a factor of two between two
    // of them): a comma-separated list, each variant a `+`-joined list of `preload` (the layer's
    // experts loaded while the host waits for the router) and `readersN` (N threads for the
    // reads of a prompt, none for the Provider's default) and `int8` (the mixers' packed
    // projections read as int8 codes on the Tensor Cores) and `tierN` (N GiB of page-locked host
    // memory keeping the first expert tables a prompt reads) and `other` (a different text of
    // the same size, so another routing: what the tier holds of it is what a second prompt
    // finds). `base` is none of them.
    let variants: Vec<(String, Options)> = std::env::var("MAGNETAR_QWEN4EXP_LONG_VARIANTS")
        .ok()
        .map(|list| {
            list.split(',')
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(|name| {
                    let parts: Vec<&str> = name.split('+').map(str::trim).collect();
                    let readers = parts
                        .iter()
                        .find_map(|part| part.strip_prefix("readers")?.parse::<usize>().ok())
                        .unwrap_or(0);
                    let tier_gib = parts
                        .iter()
                        .find_map(|part| part.strip_prefix("tier")?.parse::<u64>().ok())
                        .unwrap_or(0);
                    let look_ahead = parts
                        .iter()
                        .find_map(|part| look_ahead_named(part.strip_prefix("la_")?));
                    (
                        name.to_string(),
                        Some((
                            parts.contains(&"preload"),
                            readers,
                            parts.contains(&"int8"),
                            tier_gib,
                            look_ahead,
                        )),
                    )
                })
                .collect()
        })
        .filter(|variants: &Vec<(String, Options)>| !variants.is_empty())
        .unwrap_or_else(|| vec![(String::new(), None)]);
    // The rows up to which a matmul reads a packed weight as it is, for the sweep's prompts that
    // set one (`MAGNETAR_QWEN4EXP_SWEEP_PACKED`); every other job runs on the Provider's own.
    let mut packed_rows: std::collections::HashMap<&'static str, u64> =
        std::collections::HashMap::new();
    // The prefill logits and token of the first prompt of each text of the sweep that set one:
    // the same text under another setting is compared with them.
    let mut packed_reference: std::collections::HashMap<String, (Vec<f32>, Vec<u32>)> =
        std::collections::HashMap::new();
    let mut long_seconds: Vec<(String, usize, f64)> = Vec::new();
    // The first long run's prefill logits and token: the other runs, whatever their variant, are
    // compared with them (the preload and the readers change when and how the experts reach the
    // Device, not the arithmetic, so their values are expected to be the same bit for bit; the
    // int8 projections round the activations to 8 bits, so theirs differ by that rounding).
    let mut long_reference: Option<(Vec<f32>, Vec<u32>)> = None;
    if long {
        let prompt = prompt_of(tokenizer, 4_019);
        let other = prompt_shifted(tokenizer, 4_019, 5);
        for run in 1..=long_runs {
            for (name, options) in &variants {
                let text = if name.split('+').any(|part| part.trim() == "other") {
                    &other
                } else {
                    &prompt
                };
                let title: &'static str = match (long_runs, name.is_empty()) {
                    (1, true) => "prompt of about 4K tokens",
                    (_, true) => {
                        Box::leak(format!("prompt of about 4K tokens, run {run}").into_boxed_str())
                    }
                    (_, false) => Box::leak(
                        format!("prompt of about 4K tokens, run {run} [{name}]").into_boxed_str(),
                    ),
                };
                jobs.push((title, text.clone(), 1, "236 tok/s prefill", *options));
            }
        }
    }
    // `MAGNETAR_QWEN4EXP_SWEEP`: prompts of each of these sizes (tokens, comma-separated), one
    // token asked of each, with each of `MAGNETAR_QWEN4EXP_SWEEP_MODES` (the look-ahead's modes,
    // `always` and `adaptive` by default) in turn: how the first token's time follows a prompt's
    // size, and what the look-ahead's whole-table hint costs the sizes it does not pay for
    // (a 66-token prompt: run 48512819431). Each mode reads its own text of the size, and the
    // order of the modes rotates from one size to the next, so that what one mode leaves in the
    // page cache is not always what the other reads.
    if let Ok(list) = std::env::var("MAGNETAR_QWEN4EXP_SWEEP") {
        let sizes: Vec<usize> = list
            .split(',')
            .filter_map(|size| size.trim().parse().ok())
            .filter(|size| *size > 0)
            .collect();
        let modes: Vec<&str> = std::env::var("MAGNETAR_QWEN4EXP_SWEEP_MODES")
            .unwrap_or_else(|_| "always,adaptive".into())
            .split(',')
            .map(|mode| &*Box::leak(mode.trim().to_string().into_boxed_str()))
            .filter(|mode| look_ahead_named(mode).is_some())
            .collect();
        // `MAGNETAR_QWEN4EXP_SWEEP_REPEAT` asks each prompt that many times in a row, the same
        // text: what the second and third asking cost is what the page cache and the arena
        // saved, and what the first one costs is the drive's.
        let repeat: usize = std::env::var("MAGNETAR_QWEN4EXP_SWEEP_REPEAT")
            .ok()
            .and_then(|count| count.trim().parse().ok())
            .filter(|count| *count > 0)
            .unwrap_or(1);
        // `MAGNETAR_QWEN4EXP_SWEEP_PACKED` (rows, comma-separated): each size also at each of these
        // values of the row count up to which a matmul reads a packed weight as it is (64 by
        // default; over it the weight is dequantized to f32 for the call). The values of a size
        // share its text, whose prefill logits the later ones are compared with, and take it in
        // an order that rotates from one size to the next.
        let packed: Vec<Option<u64>> = std::env::var("MAGNETAR_QWEN4EXP_SWEEP_PACKED")
            .ok()
            .map(|list| {
                list.split(',')
                    .filter_map(|rows| rows.trim().parse().ok())
                    .filter(|rows| *rows > 0)
                    .map(Some)
                    .collect::<Vec<_>>()
            })
            .filter(|values| !values.is_empty())
            .unwrap_or_else(|| vec![None]);
        for (index, size) in sizes.iter().enumerate() {
            for turn in 0..modes.len() {
                let at = (index + turn) % modes.len();
                let mode = modes[at];
                let text = prompt_shifted(tokenizer, *size, 2 * (at + 1));
                for step in 0..packed.len() {
                    let rows = packed[(step + index) % packed.len()];
                    let label = rows
                        .map(|rows| format!(" [packed {rows}]"))
                        .unwrap_or_default();
                    for asking in 1..=repeat {
                        let title: &'static str = Box::leak(
                            if repeat > 1 {
                                format!(
                                    "prompt of about {size} tokens [la_{mode}]{label}, asking {asking}"
                                )
                            } else {
                                format!("prompt of about {size} tokens [la_{mode}]{label}")
                            }
                            .into_boxed_str(),
                        );
                        if let Some(rows) = rows {
                            packed_rows.insert(title, rows);
                        }
                        jobs.push((
                            title,
                            text.clone(),
                            1,
                            "",
                            Some((false, 0, false, 0, look_ahead_named(mode))),
                        ));
                    }
                }
            }
        }
    }
    for (title, prompt, max_tokens, strata, options) in jobs {
        // Some(0) hands the limit back to the Provider's own (64 rows, or the environment's).
        magnetar_provider_cuda::kernels::set_packed_matmul_max_rows(Some(
            packed_rows.get(title).copied().unwrap_or(0),
        ));
        if let Some((preload, readers, int8, tier_gib, look_ahead)) = options {
            magnetar_provider_cuda::kernels::set_look_ahead(look_ahead);
            magnetar_provider_cuda::kernels::set_prefill_options(Some(preload), Some(readers));
            magnetar_provider_cuda::kernels::set_int8_projections(Some(int8));
            magnetar_provider_cuda::kernels::set_host_tier_mib(Some(tier_gib << 10));
        }
        let prompt = &prompt;
        let tokens = token_count(tokenizer, prompt);
        (rig.reset)();
        (rig.reset_timings)();
        // What the cache did in the prefill step, kept apart from the decode steps' (the
        // counts are reset when the prefill ends): a short question's 60 tokens read most of
        // the experts, and the decode's misses are what is left to compare with Strata.
        let prefill_stats = std::cell::RefCell::new(None);
        let prefill_reads = std::cell::RefCell::new(Vec::new());
        let throttled_before = cpu_throttling();
        let io_before = process_io();
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            generate_with(model, prompt, max_tokens, experts, ngram, &mut || {
                *prefill_stats.borrow_mut() = Some((rig.stats)());
                *prefill_reads.borrow_mut() = experts.read_histogram();
                (rig.reset)();
            })
        }));
        let pass = match attempt {
            Ok(pass) => pass,
            Err(_) => {
                let _ = writeln!(report, "| {title} | {tokens} | failed | | | {strata} |");
                let _ = writeln!(report, "\n{}", cache_lines(&(rig.stats)()));
                // What ran before it failed, node by node.
                write_kernel_timings(report, &(rig.timings)(), 1);
                let _ = writeln!(report, "- Device memory: {}", (rig.memory)());
                write_report(report);
                return;
            }
        };
        if let (Some((periods, micros)), Some((periods_before, micros_before))) =
            (cpu_throttling(), throttled_before)
        {
            let _ = writeln!(
                report,
                "\n  {title}: the container's CPU quota ({}) throttled it {} times, for {:.0} ms",
                cpu_quota(),
                periods - periods_before,
                (micros - micros_before) as f64 / 1e3,
            );
        }
        if let (Some(now), Some(before)) = (process_io(), io_before) {
            let _ = writeln!(
                report,
                "\n  {title}: process I/O: {:.0} MB fetched from the storage, {:.0} MB returned by read calls, {} major page faults of the mapping; the container's file cache {} -> {}",
                now.storage.saturating_sub(before.storage) as f64 / 1e6,
                now.calls.saturating_sub(before.calls) as f64 / 1e6,
                now.major_faults.saturating_sub(before.major_faults),
                gib(before.file_cache),
                gib(now.file_cache),
            );
            let stall = |now: Option<(u64, u64)>, before: Option<(u64, u64)>| match (now, before) {
                (Some(now), Some(before)) => format!(
                    "{:.0} ms ({:.0} ms with every task stalled)",
                    now.0.saturating_sub(before.0) as f64 / 1e3,
                    now.1.saturating_sub(before.1) as f64 / 1e3
                ),
                _ => "not read".to_string(),
            };
            let count = |now: Option<u64>, before: Option<u64>| match (now, before) {
                (Some(now), Some(before)) => now.saturating_sub(before).to_string(),
                _ => "not read".to_string(),
            };
            let _ = writeln!(
                report,
                "\n  {title}: stalled on memory {}, on the drive {}; direct reclaim scanned {} pages; the container hit its memory limit {} times",
                stall(now.memory_stall, before.memory_stall),
                stall(now.drive_stall, before.drive_stall),
                count(now.direct_scan, before.direct_scan),
                count(now.limit_hits, before.limit_hits),
            );
        }
        let first = pass.steps[0].seconds;
        if title.starts_with("prompt of about 4K tokens") {
            let variant = title
                .split_once(" [")
                .map(|(_, rest)| rest.trim_end_matches(']').to_string())
                .unwrap_or_default();
            long_seconds.push((variant, tokens, first));
            if title.contains("other") {
                // Another text: its logits have nothing to be compared with.
            } else if let Some(logits) = pass.logits.first() {
                match &long_reference {
                    None => long_reference = Some((logits.clone(), pass.generated.clone())),
                    Some((reference, generated)) => {
                        let apart = logits
                            .iter()
                            .zip(reference)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f32, f32::max);
                        let rms = |values: &mut dyn Iterator<Item = f32>| {
                            let (sum, count) = values
                                .fold((0.0_f64, 0_usize), |(sum, count), value| {
                                    (sum + f64::from(value).powi(2), count + 1)
                                });
                            (sum / count.max(1) as f64).sqrt()
                        };
                        let difference = rms(&mut logits.iter().zip(reference).map(|(a, b)| a - b));
                        let scale = rms(&mut reference.iter().copied());
                        let _ = writeln!(
                            report,
                            "\n  {title}: the prefill's logits differ from the first long run's by \
                             at most {apart:e} (rms {difference:e} of the logits' rms {scale:e}); \
                             the token {:?} (the first run's {:?}).",
                            pass.generated, generated
                        );
                    }
                }
            }
        }
        if title.contains(" [packed ")
            && let Some(logits) = pass.logits.first()
        {
            match packed_reference.get(prompt) {
                None => {
                    packed_reference
                        .insert(prompt.clone(), (logits.clone(), pass.generated.clone()));
                }
                Some((reference, generated)) => {
                    let apart = logits
                        .iter()
                        .zip(reference)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let rms = |values: &mut dyn Iterator<Item = f32>| {
                        let (sum, count) = values
                            .fold((0.0_f64, 0_usize), |(sum, count), value| {
                                (sum + f64::from(value).powi(2), count + 1)
                            });
                        (sum / count.max(1) as f64).sqrt()
                    };
                    let difference = rms(&mut logits.iter().zip(reference).map(|(a, b)| a - b));
                    let scale = rms(&mut reference.iter().copied());
                    let _ = writeln!(
                        report,
                        "\n  {title}: the prefill's logits differ from the first setting's of the same text by \
                             at most {apart:e} (rms {difference:e} of the logits' rms {scale:e}); \
                             the token {:?} (the first setting's {:?}).",
                        pass.generated, generated
                    );
                }
            }
        }
        let decode = median_decode(&pass);
        let _ = writeln!(
            report,
            "| {title} | {tokens} | {first:.2} s ({:.0} tokens/s) | {} | {} | {strata} |",
            tokens as f64 / first,
            if decode.is_finite() {
                format!("{decode:.3} s")
            } else {
                "-".to_string()
            },
            if decode.is_finite() {
                format!("{:.2}", 1.0 / decode)
            } else {
                "-".to_string()
            },
        );
        match prefill_stats.take() {
            Some(prefill) if pass.steps.len() > 1 => {
                let _ = writeln!(
                    report,
                    "\n  {title}, the prefill step: {}",
                    cache_lines(&prefill).replace('\n', " ")
                );
                let decode_stats = (rig.stats)();
                let _ = writeln!(
                    report,
                    "\n  {title}, the {} decode steps: {}",
                    pass.steps.len() - 1,
                    cache_lines(&decode_stats).replace('\n', " ")
                );
                let steps = (pass.steps.len() - 1) as f64;
                write_read_histogram(
                    report,
                    title,
                    &prefill_reads.borrow(),
                    &experts.read_histogram(),
                    steps,
                );
                for (gpu, stats) in decode_stats.iter().enumerate() {
                    let _ = writeln!(
                        report,
                        "\n  {title}, GPU {gpu}, a decode step: {:.1} misses of {:.1} lookups \
                         ({:.1} MB read); host time: routing {:.1} ms, reading the files {:.1} ms \
                         (staging wait {:.1} ms, reading the bytes {:.1} ms), uploading {:.1} ms, \
                         launching {:.1} ms",
                        stats.misses as f64 / steps,
                        (stats.hits + stats.misses) as f64 / steps,
                        stats.bytes_read as f64 / 1e6 / steps,
                        1e3 * stats.route_seconds / steps,
                        1e3 * stats.read_seconds / steps,
                        1e3 * stats.wait_seconds / steps,
                        1e3 * stats.file_seconds / steps,
                        1e3 * stats.upload_seconds / steps,
                        1e3 * stats.launch_seconds / steps,
                    );
                }
            }
            // A prompt that generates one token (the 4K prompts) is all prefill: its counts
            // were taken when the prefill ended and reset then, so the cache's own counts
            // read zero lookups here.
            Some(prefill) => {
                let _ = writeln!(
                    report,
                    "\n  {title}, the prefill step: {}",
                    cache_lines(&prefill).replace('\n', " ")
                );
            }
            None => {
                let _ = writeln!(
                    report,
                    "\n  {title}: {}",
                    cache_lines(&(rig.stats)()).replace('\n', " ")
                );
            }
        }
        let routed = (rig.routed)();
        if !routed.is_empty() {
            let _ = writeln!(report, "  {title}: {routed}");
        }
        write_kernel_timings(report, &(rig.timings)(), pass.steps.len());
        write_report(report);
    }
    // The median of each variant's runs (of all of them when there are no variants).
    let mut names: Vec<&str> = Vec::new();
    for (name, _, _) in &long_seconds {
        if !names.contains(&name.as_str()) {
            names.push(name);
        }
    }
    for name in names {
        let mut times: Vec<f64> = long_seconds
            .iter()
            .filter(|(variant, _, _)| variant == name)
            .map(|(_, _, seconds)| *seconds)
            .collect();
        if times.len() < 2 {
            continue;
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        let tokens = long_seconds[0].1;
        let _ = writeln!(
            report,
            "\nThe prompt of about 4K tokens{}, median of {} runs: {median:.2} s ({:.0} tokens/s; \
             Strata 232), from {:.2} to {:.2} s.",
            if name.is_empty() {
                String::new()
            } else {
                format!(" [{name}]")
            },
            times.len(),
            tokens as f64 / median,
            times[0],
            times[times.len() - 1],
        );
        write_report(report);
    }
    // The next jobs of the process start from the environment's settings again.
    magnetar_provider_cuda::kernels::reset_prefill_options();
}

/// The experts' reads of a decode step by how long each took, from the counts at the end of
/// the prefill step to the counts now: a read that waited for the drive takes hundreds of
/// microseconds, one the page cache served tens.
fn write_read_histogram(
    report: &mut String,
    title: &str,
    at_prefill: &[(u64, u64, u64)],
    now: &[(u64, u64, u64)],
    steps: f64,
) {
    use crate::mapped_tables::READ_BUCKETS;
    if at_prefill.len() != now.len() || now.is_empty() {
        return;
    }
    let _ = writeln!(
        report,
        "\n  {title}, the decode steps' reads of the experts by the time each took (a step):\n"
    );
    let _ = writeln!(
        report,
        "| a read took | reads | MB | thread time | MB/s a thread |"
    );
    let _ = writeln!(report, "| --- | ---: | ---: | ---: | ---: |");
    for (index, (after, before)) in now.iter().zip(at_prefill).enumerate() {
        let (reads, bytes, nanos) = (after.0 - before.0, after.1 - before.1, after.2 - before.2);
        let label = match index {
            0 => format!("under {} us", READ_BUCKETS[0]),
            last if last == READ_BUCKETS.len() - 1 => {
                format!("{} us and more", READ_BUCKETS[last - 1])
            }
            other => format!("{} to {} us", READ_BUCKETS[other - 1], READ_BUCKETS[other]),
        };
        let _ = writeln!(
            report,
            "| {label} | {:.1} | {:.1} | {:.1} ms | {:.0} |",
            reads as f64 / steps,
            bytes as f64 / 1e6 / steps,
            nanos as f64 / 1e6 / steps,
            if nanos == 0 {
                0.0
            } else {
                bytes as f64 / (nanos as f64 / 1e9) / 1e6
            }
        );
    }
}

/// What the Device has free, and has in all.
fn device_memory(provider: &magnetar_provider_cuda::CudaProvider) -> String {
    provider
        .context()
        .and_then(|context| context.mem_get_info().ok())
        .map_or("?".to_string(), |(free, total)| {
            format!(
                "{:.2} GiB free of {:.2} GiB",
                free as f64 / (1u64 << 30) as f64,
                total as f64 / (1u64 << 30) as f64
            )
        })
}

/// A GPU's Kernel timings: (name, dispatches, seconds).
type KernelTimings = Vec<(String, u64, f64)>;

/// The Provider of the CUDA test and how to read what it holds: one GPU, or,
/// with `MAGNETAR_CUDA_DEVICES=0,1`, one Provider spanning those GPUs with
/// the Runtime placing the layers across them (`MAGNETAR_LAYER_PLACEMENT=
/// balanced` splits them by bytes) and each GPU caching the experts of its own
/// layers.
struct CudaRig {
    provider: Arc<dyn magnetar_runtime::Provider>,
    stats: Box<dyn Fn() -> Vec<magnetar_provider_cuda::kernels::ExpertCacheStats>>,
    reset: Box<dyn Fn()>,
    memory: Box<dyn Fn() -> String>,
    /// Each GPU's Kernel timings (empty unless nodes are synchronized).
    timings: Box<dyn Fn() -> Vec<KernelTimings>>,
    reset_timings: Box<dyn Fn()>,
    /// Seeds each GPU's arena with the ranking in force (`set_expert_seed`): for each GPU one
    /// line of the report, what it admitted or why it admitted nothing, and whether the seed was
    /// applied (it admitted at least one pair).
    seed: Box<dyn Fn() -> Vec<(String, bool)>>,
    /// What the routed-decode server has done since the process started, as one line, or an
    /// empty string when the mode is not running (it is off unless `MAGNETAR_CUDA_ROUTED_DECODE=1`
    /// and `CUDA_MODULE_LOADING=EAGER` are set; one GPU only).
    routed: Box<dyn Fn() -> String>,
}

/// What a seeding of one GPU's arena did, for the report, and whether it was applied: an error,
/// no ranking in force and a seeding that admitted nothing all leave the arena as an unseeded
/// run's, so none of them may be reported as the seeded arm.
fn seed_line<E: std::fmt::Debug>(
    result: Result<Option<magnetar_provider_cuda::kernels::SeedReport>, E>,
) -> (String, bool) {
    let applied = matches!(&result, Ok(Some(report)) if report.pairs > 0);
    let line = match result {
        Ok(Some(report)) => format!(
            "{} pairs admitted ({} matrices, {:.0} MB read) in {:.2} s; left out: {} on another \
             Device, {} without an arena class, {} without a free slot; already held: {}",
            report.pairs,
            report.matrices,
            report.bytes_read as f64 / 1e6,
            report.seconds,
            report.other_device,
            report.unplanned,
            report.no_slot,
            report.held,
        ),
        Ok(None) => {
            "nothing to seed (no ranking in force, or no expert table of its layers)".into()
        }
        Err(error) => format!("the seeding failed: {error:?}"),
    };
    (line, applied)
}

/// The rig, or `None` when the CUDA Device(s) are not available.
fn cuda_rig() -> Option<CudaRig> {
    if let Ok(list) = std::env::var("MAGNETAR_CUDA_DEVICES") {
        let ordinals: Vec<usize> = list
            .split(',')
            .map(|ordinal| {
                ordinal
                    .trim()
                    .parse()
                    .expect("MAGNETAR_CUDA_DEVICES lists GPU ordinals")
            })
            .collect();
        let multi = Arc::new(
            magnetar_provider_cuda::multi::CudaMultiProvider::for_devices(
                &ordinals,
                "magnetar:provider/cuda",
            ),
        );
        let executor = multi.executor()?;
        let (stats, reset, timings, seed, reset_timings) = (
            executor.clone(),
            executor.clone(),
            executor.clone(),
            executor.clone(),
            executor,
        );
        let provider = multi.clone();
        return Some(CudaRig {
            provider,
            seed: Box::new(move || {
                seed.seed_expert_cache()
                    .into_iter()
                    .enumerate()
                    .map(|(gpu, result)| {
                        let (line, applied) = seed_line(result);
                        (format!("GPU {gpu}: {line}"), applied)
                    })
                    .collect()
            }),
            stats: Box::new(move || stats.expert_cache_stats()),
            reset: Box::new(move || reset.reset_expert_cache_stats()),
            routed: Box::new(String::new),
            timings: Box::new(move || timings.kernel_timings()),
            reset_timings: Box::new(move || reset_timings.reset_kernel_timings()),
            memory: Box::new(move || {
                multi
                    .free_memory()
                    .iter()
                    .enumerate()
                    .map(|(gpu, free)| {
                        free.map_or(format!("GPU {gpu}: ?"), |free| {
                            format!(
                                "GPU {gpu}: {:.2} GiB free",
                                free as f64 / (1u64 << 30) as f64
                            )
                        })
                    })
                    .collect::<Vec<_>>()
                    .join("; ")
            }),
        });
    }
    let provider = Arc::new(magnetar_provider_cuda::CudaProvider::new());
    if !provider.is_available() {
        return None;
    }
    let executor = provider.executor()?;
    let (stats, reset, timings, seed, reset_timings, routed) = (
        executor.clone(),
        executor.clone(),
        executor.clone(),
        executor.clone(),
        executor.clone(),
        executor,
    );
    let memory = provider.clone();
    Some(CudaRig {
        provider,
        seed: Box::new(move || vec![seed_line(seed.seed_expert_cache())]),
        stats: Box::new(move || vec![stats.expert_cache_stats()]),
        reset: Box::new(move || reset.reset_expert_cache_stats()),
        routed: Box::new(move || {
            routed.routed_server_stats().map_or_else(String::new, |stats| {
                format!(
                    "routed decode server since the start: {} layers queued, {} requests served, {} matrices loaded, {:.3} s serving",
                    stats.layers, stats.requests, stats.matrices, stats.serve_seconds
                )
            })
        }),
        timings: Box::new(move || vec![timings.kernel_timings()]),
        reset_timings: Box::new(move || reset_timings.reset_kernel_timings()),
        memory: Box::new(move || device_memory(&memory)),
    })
}

/// `MAGNETAR_QWEN4EXP_EXPERT_SEED` seeds each GPU's arena with the ranking the Component served
/// (`expert-priors`), once the model is loaded and before any request
/// (`serve-expert-popularity-from-components`, task 4.1): `1` hands over the whole ranking, a
/// number N its first N pairs (the arena takes what has a slot). Unset, `0` or empty seeds
/// nothing, which is what a Provider does without a ranking. The lines are the report's: what the
/// ranking was, what each arena admitted and what it then held.
///
/// Asking for a seed the Model Instance does not have is an error, not a silent run without it:
/// the measurement would compare the baseline with itself.
fn seed_from_ranking(model: &ProductionLoadedModel, rig: &CudaRig) -> Vec<String> {
    let Ok(setting) = std::env::var("MAGNETAR_QWEN4EXP_EXPERT_SEED") else {
        return Vec::new();
    };
    let setting = setting.trim();
    if setting.is_empty() || setting == "0" {
        return Vec::new();
    }
    let first = match setting {
        "1" => usize::MAX,
        count => count
            .parse()
            .expect("MAGNETAR_QWEN4EXP_EXPERT_SEED is 0, 1 or the number of pairs to seed"),
    };
    let ranking = model.expert_ranking().ranking().unwrap_or_else(|| {
        panic!(
            "the seed was asked for and the Model Instance has no ranking: {:?}",
            model.expert_ranking()
        )
    });
    let pairs: Vec<u32> = ranking
        .pairs()
        .take(first)
        .map(|(layer, expert)| (layer << 16) | expert)
        .collect();
    let taken = pairs.len();
    let seed = magnetar_provider_cuda::kernels::ExpertSeed::new(
        ranking.layers(),
        ranking.experts_per_layer(),
        pairs,
    )
    .unwrap_or_else(|error| panic!("the ranking does not make a seed: {error:?}"));
    magnetar_provider_cuda::kernels::set_expert_seed(Some(seed));
    let mut lines = vec![format!(
        "- expert seed: the Component's ranking ({} layers of {} experts, {} pairs, source {:?}), \
         the first {taken} handed to the arenas",
        ranking.layers(),
        ranking.experts_per_layer(),
        ranking.len(),
        ranking.source(),
    )];
    let started = Instant::now();
    let mut not_applied = Vec::new();
    for (line, applied) in (rig.seed)() {
        if !applied {
            not_applied.push(line.clone());
        }
        lines.push(format!("- expert seed, {line}"));
    }
    lines.push(format!(
        "- expert seed: {:.2} s from the call to the last arena done",
        started.elapsed().as_secs_f64()
    ));
    // The arenas are filled on the copy stream: what they held when the seeding returned, and
    // what the Device had left.
    lines.push(format!(
        "- after the seed: {}; Device memory: {}",
        cache_lines(&(rig.stats)()).replace('\n', " "),
        (rig.memory)()
    ));
    // The diagnostics first: a seeding that did not apply fails the run after they are printed,
    // so it cannot pass as the seeded arm of an A/B.
    if !not_applied.is_empty() {
        eprintln!("{}", lines.join("\n"));
        panic!("the seed was asked for and was not applied: {not_applied:?}");
    }
    lines
}

/// The Kernels' synchronized time per name, the longest first (a table per
/// GPU): what a step's time is made of when nodes are synchronized.
fn write_kernel_timings(report: &mut String, timings: &[KernelTimings], steps: usize) {
    for (gpu, all) in timings.iter().enumerate() {
        if all.is_empty() {
            continue;
        }
        // The rows named `operator: phase` split an operator's own row (the
        // total and the first table leave them out); those named `device: kernel` are
        // the Device's time by node, from events, and are a table of their own.
        let (device, rest): (Vec<_>, Vec<_>) =
            all.iter().partition(|row| row.0.starts_with("device: "));
        let (phases, rows): (Vec<_>, Vec<_>) =
            rest.into_iter().partition(|row| row.0.contains(": "));
        let total: f64 = rows.iter().map(|row| row.2).sum();
        // Synchronized, a node's time is its Device time; with
        // `MAGNETAR_CUDA_HOST_TIMINGS=1` it is the host's time to enqueue it (a
        // node that waits for the Device, `moe-experts` at its routing, counts the wait).
        let how = if std::env::var("MAGNETAR_CUDA_SYNC_NODES").as_deref() == Ok("1") {
            "nodes synchronized"
        } else {
            "host time of each dispatch, nodes not synchronized"
        };
        let table =
            |report: &mut String, rows: &[&(String, u64, f64)], first: &str, limit: usize| {
                let _ = writeln!(
                    report,
                    "| {first} | dispatches | seconds | ms each | ms a step |"
                );
                let _ = writeln!(report, "| --- | ---: | ---: | ---: | ---: |");
                for (name, count, seconds) in rows.iter().take(limit).map(|row| &**row) {
                    let _ = writeln!(
                        report,
                        "| {name} | {count} | {seconds:.3} | {:.3} | {:.1} |",
                        1e3 * seconds / (*count).max(1) as f64,
                        1e3 * seconds / steps.max(1) as f64
                    );
                }
            };
        if !rows.is_empty() {
            let _ = writeln!(
                report,
                "\nKernel time per name, GPU {gpu}, {steps} steps, {total:.2} s in all ({how}):\n"
            );
            table(report, &rows, "kernel", 20);
        }
        if !phases.is_empty() {
            let _ = writeln!(
                report,
                "\nPhases inside those operators, GPU {gpu} (each waits for the Device):\n"
            );
            table(report, &phases, "phase", usize::MAX);
        }
        if !device.is_empty() {
            let total: f64 = device.iter().map(|row| row.2).sum();
            let _ = writeln!(
                report,
                "\nDevice time per node, GPU {gpu}, {steps} steps, {total:.2} s in all, the gaps between nodes \
                 included (two events around each node, nothing waited for):\n"
            );
            table(report, &device, "node", 24);
        }
    }
}

/// [`cache_line`] for every GPU's cache, one per line.
fn cache_lines(stats: &[magnetar_provider_cuda::kernels::ExpertCacheStats]) -> String {
    match stats {
        [one] => cache_line(*one),
        many => many
            .iter()
            .enumerate()
            .map(|(gpu, stats)| format!("GPU {gpu}: {}", cache_line(*stats)))
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// The cache of experts on the Device since `before` (taken after a
/// `reset_expert_cache_stats`): one line of the report.
fn cache_line(stats: magnetar_provider_cuda::kernels::ExpertCacheStats) -> String {
    let lookups = stats.hits + stats.misses;
    format!(
        "{} lookups of expert matrices: {} hits ({:.1} %), {} misses, {} evictions; {:.0} MB read \
         from the files; on the Device {} matrices, {:.2} GiB of a {:.2} GiB budget; {} experts run \
         in {} calls; the Device ran out of memory {} times and the cache gave back {:.0} MB; host \
         time: routing {:.2} s, reading the files {:.2} s (waiting for a staging buffer {:.2} s, \
         reading the bytes {:.2} s), expanding and uploading {:.2} s, launching the experts \
         {:.2} s",
        lookups,
        stats.hits,
        100.0 * stats.hits as f64 / lookups.max(1) as f64,
        stats.misses,
        stats.evictions,
        stats.bytes_read as f64 / 1e6,
        stats.resident,
        stats.resident_bytes as f64 / (1u64 << 30) as f64,
        stats.budget_bytes as f64 / (1u64 << 30) as f64,
        stats.experts_run,
        stats.calls,
        stats.pressure_releases,
        stats.pressure_released_bytes as f64 / 1e6,
        stats.route_seconds,
        stats.read_seconds,
        stats.wait_seconds,
        stats.file_seconds,
        stats.upload_seconds,
        stats.launch_seconds
    ) + &if stats.tier_hits + stats.tier_admitted + stats.tier_resident > 0 {
        format!(
            "; host tier: {} matrices served from it, {} read into it, {} held ({:.2} GiB, \
             {:.2} GiB page-locked)",
            stats.tier_hits,
            stats.tier_admitted,
            stats.tier_resident,
            stats.tier_resident_bytes as f64 / (1u64 << 30) as f64,
            stats.tier_allocated_bytes as f64 / (1u64 << 30) as f64,
        )
    } else {
        String::new()
    } + &if stats.preloaded > 0 {
        format!(
            "; {} of the matrices loaded ahead of the router in {:.2} s of the host's wait for it, \
             and the node waited a further {:.2} s for them",
            stats.preloaded, stats.preload_seconds, stats.preload_late_seconds
        )
    } else {
        String::new()
    } + &if stats.look_ahead_tables + stats.look_ahead_held_back > 0 {
        format!(
            "; look-ahead: {} tables hinted whole to the loader, {} hints held back",
            stats.look_ahead_tables, stats.look_ahead_held_back
        )
    } else {
        String::new()
    }
}

/// The export on the CUDA Provider (`support-qwen38-flash-next` task 4.2):
/// the experts read through the cache of the Device's free memory, the rest
/// of the model on the Device (the four-stream residual and the n-gram
/// embedding through the host forms for now). The same passes as on the CPU:
/// cold (the cache fills), warm (the experts the cold pass chose are on the
/// Device), and a second warm one for the hit rate of a repeated prompt. It
/// is the baseline the next Kernels are measured against; the target is
/// Strata's 27.5 tokens a second (36 ms a token, run 50529470989) on this runner.
///
/// Run by `.github/workflows/qwen4exp-cuda.yml`; by hand, as the CPU test
/// (`MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR`, `MAGNETAR_QWEN4EXP_PROMPT`,
/// `MAGNETAR_QWEN4EXP_MAX_TOKENS`, `MAGNETAR_QWEN4EXP_REPORT`), with
/// `MAGNETAR_CUDA_EXPERT_CACHE_BYTES` to size the cache.
#[test]
#[ignore = "needs the export (MAGNETAR_QWEN4EXP_REAL_EXPORT_DIR) and a CUDA Device"]
fn qwen4exp_real_export_generates_on_cuda() {
    let Some(rig) = cuda_rig() else {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("skipped: no CUDA-capable Device");
        return;
    };
    let dir = export_dir();
    let prompt = std::env::var("MAGNETAR_QWEN4EXP_PROMPT")
        .unwrap_or_else(|_| "The capital of France is".to_string());
    let max_tokens: usize = std::env::var("MAGNETAR_QWEN4EXP_MAX_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let mut report = String::new();

    let ingest_clock = Instant::now();
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.clone()),
        dir.clone(),
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .unwrap_or_else(|error| panic!("the export ingests: {error}"));
    let ingest = ingest_clock.elapsed();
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
    let (ngram_source, ngram) =
        MappedTables::observing(ingested.payload_source.clone(), ".ple.table");
    let (expert_source, experts) = MappedTables::observing(Arc::new(ngram_source), ".moe.experts_");
    let expert_source: Arc<dyn ProductionArtifactPayloadSource> = Arc::new(expert_source);

    let started = Instant::now();
    let fixture = production_model_fixture(
        ingested.manifest.clone(),
        tokenizer.metadata().clone(),
        tokenizer.clone(),
    )
    .expect("the production fixture builds");
    let mut model = ProductionLoadedModel::load_with_component(
        fixture,
        expert_source.as_ref(),
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone()),
        rig.provider.clone(),
        Some(crate::test_support::real_component_for_architecture_family(
            "qwen4exp",
        )),
    )
    .unwrap_or_else(|error| panic!("the export loads: {error}"));
    let loading = started.elapsed();
    let memory_after_loading = (rig.memory)();
    let seeding = seed_from_ranking(&model, &rig);
    let mapped = experts.mapped.lock().unwrap().clone();
    let whole = experts.read_whole.lock().unwrap().clone();
    let _ = writeln!(
        report,
        "## Qwen3.8-Flash-Next `IQ2_XS` on the CUDA Provider\n"
    );
    let _ = writeln!(
        report,
        "- Device memory after loading: {memory_after_loading}"
    );
    for line in &seeding {
        let _ = writeln!(report, "{line}");
    }
    let _ = writeln!(
        report,
        "- ingestion {:.1} s, loading {:.1} s; {layers} layers, vocabulary {vocab}",
        ingest.as_secs_f64(),
        loading.as_secs_f64(),
    );
    let _ = writeln!(
        report,
        "- expert tensors mapped as tables: {} (read whole: {}); n-gram tables mapped: {}",
        mapped.len(),
        whole.len(),
        ngram.mapped.lock().unwrap().len()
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
    let write_report = |report: &str| {
        eprintln!("{report}");
        if let Some(path) = std::env::var_os("MAGNETAR_QWEN4EXP_REPORT") {
            std::fs::write(&path, report).expect("the report is written");
        }
    };

    let mut passes = Vec::new();
    for title in ["Cold pass", "Warm pass", "Second warm pass"] {
        (rig.reset)();
        (rig.reset_timings)();
        // The last pass with the Runtime's phase attribution on (with
        // `MAGNETAR_CUDA_SYNC_NODES=1` a node's time is its Device time).
        let last = title == "Second warm pass";
        if last {
            model.enable_phase_attribution();
        }
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            generate(&mut model, &prompt, max_tokens, &experts, &ngram)
        }));
        let pass = match attempt {
            Ok(pass) => pass,
            Err(panic) => {
                // What the cache and the Device held when the pass failed.
                let _ = writeln!(report, "\n### {title}: failed\n");
                let _ = writeln!(report, "{}", cache_lines(&(rig.stats)()));
                let _ = writeln!(report, "- Device memory: {}", (rig.memory)());
                write_report(&report);
                std::panic::resume_unwind(panic);
            }
        };
        let stats = (rig.stats)();
        let phases = last.then(|| {
            let phases = model.take_phase_attribution();
            model.disable_phase_attribution();
            phases
        });
        let _ = writeln!(report, "\n### {title}\n");
        let _ = writeln!(report, "| step | seconds | expert MB read from the files |");
        let _ = writeln!(report, "| --- | ---: | ---: |");
        for (index, step) in pass.steps.iter().enumerate() {
            let _ = writeln!(
                report,
                "| {} | {:.3} | {:.0} |",
                step_label(index),
                step.seconds,
                step.expert_bytes as f64 / 1e6
            );
        }
        let _ = writeln!(
            report,
            "\ngenerated {} tokens {:?}: {:?}; median decode step {:.3} s ({:.2} tokens/s)",
            pass.generated.len(),
            pass.generated,
            pass.text,
            median_decode(&pass),
            1.0 / median_decode(&pass)
        );
        let _ = writeln!(report, "\n{}", cache_lines(&stats));
        let _ = writeln!(report, "- Device memory: {}", (rig.memory)());
        write_kernel_timings(&mut report, &(rig.timings)(), pass.steps.len());
        if let Some(phases) = &phases {
            write_phases(&mut report, phases);
        }
        write_report(&report);
        passes.push(pass);
    }
    for pass in &passes {
        assert_eq!(pass.non_finite, 0, "every logit is finite");
        assert!(
            pass.text.trim_start().starts_with("Paris"),
            "the greedy continuation of the prompt starts with Paris: {:?}",
            pass.text
        );
    }
    // The cache holds what the cold pass chose, so the warm pass reads no
    // file at all unless the budget could not keep it.
    let _ = writeln!(
        report,
        "\n- Strata (run 50529470989): 27.5 tokens/s, 0.91 s to the first token; this run: median \
         decode {:.3} s warm, first token {:.2} s warm",
        median_decode(&passes[1]),
        passes[1].steps[0].seconds
    );
    write_report(&report);
    // The same prompt with the decode programs off: the per-node step is the
    // reference a program is held to (`compile-decode-programs-at-load`).
    let programs = model.decode_program_stats();
    model.set_decode_program(false);
    (rig.reset)();
    (rig.reset_timings)();
    let per_node = generate(&mut model, &prompt, max_tokens, &experts, &ngram);
    model.set_decode_program(true);
    let _ = writeln!(
        report,
        "\n### Decode programs\n\n- programs over the three passes: {programs:?}\n- median decode \
         step: {:.3} s with programs (second warm pass), {:.3} s per node ({:.2} against {:.2} \
         tokens/s)",
        median_decode(&passes[2]),
        median_decode(&per_node),
        1.0 / median_decode(&passes[2]),
        1.0 / median_decode(&per_node),
    );
    write_report(&report);
    assert_eq!(
        per_node.generated, passes[2].generated,
        "the decode programs generate the tokens the per-node step does"
    );
    // Programs are on unless `MAGNETAR_DECODE_PROGRAM=0` turned them off for
    // the run: then none may have been built.
    if std::env::var("MAGNETAR_DECODE_PROGRAM").as_deref() == Ok("0") {
        assert_eq!(programs.built, 0, "{programs:?}");
    } else {
        assert!(
            programs.replayed > 0,
            "no decode step was replayed: {programs:?}"
        );
        assert_eq!(programs.invalidated, 0, "{programs:?}");
    }
    // `1`: the short questions; `all`: and the prompt of about 4K tokens.
    let strata = std::env::var("MAGNETAR_QWEN4EXP_STRATA").unwrap_or_default();
    if matches!(strata.as_str(), "1" | "all") {
        strata_protocol(
            &mut report,
            &mut model,
            tokenizer.as_ref(),
            &rig,
            &experts,
            &ngram,
            strata == "all",
            &write_report,
        );
    }
}
