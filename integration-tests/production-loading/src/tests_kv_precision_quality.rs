//! What a KV precision costs in quality on a real checkpoint
//! (`quantize-kv-history`, task 4.1), run by
//! `.github/workflows/turboquant-kv-gains.yml` with its `quality` input.
//!
//! One GGUF checkpoint is loaded once on one GPU. Its prompts are pieces of a
//! fixed corpus ([`corpus`]), of each length asked for, and every precision of
//! `MAGNETAR_KV_GAINS_PRECISIONS` runs each of them twice:
//!
//! - greedily, for [`NEW_TOKENS`] tokens: whether they are f32's, TTFT and
//!   TPOT;
//! - forced through the [`NEW_TOKENS`] tokens that follow in the text: the
//!   loss on them (their perplexity) and every step's logits against f32's.
//!
//! `magnetar_inference_qualification::quality` then holds each precision to A3
//! of `docs/owner-decisions.md` (A08 of
//! `qualify-real-checkpoint-performance`): a default needs f32's tokens on
//! every prompt and a perplexity within 0.5 %, an option a perplexity within
//! 2 %, and a precision that is neither leaves f32 selected. A4's limits on
//! the logits are not applied: those derived so far do not hold on real
//! checkpoints (`openspec/changes/quantize-kv-history/design.md`), so the
//! logit differences are measurements only. The comparisons are written next
//! to the report, as JSON.
//!
//! The run MEASURES every precision and GATES only the precisions it declares
//! a default (`MAGNETAR_KV_QUALITY_DEFAULTS`, the workflow's `quality_defaults`
//! input): a declared default fails the test unless A3 allows it as a default,
//! and every other precision is measured and printed, never gated. Every run
//! also asserts that it generates in the precision asked for. f32 is the
//! reference and is compared with nothing; list it twice (`f32,f32,bf16`) to
//! see what a second run repeats.
//!
//! Without CUDA the test prints a line starting `SKIPPED` and passes: nothing
//! was measured. With `MAGNETAR_REQUIRE_CUDA=1`, which the workflow sets, a
//! missing Device fails the test. Each report records the repository commit
//! (`GITHUB_SHA`, or `unknown`) and the corpus revision it was measured on.

use crate::test_support::{VOCAB_SIZE, register_real_qwen_component, write_tiny_production_bundle};
use crate::tests_turboquant_kv_gains::{env_or, parse_precisions, precision_label};
use magnetar_inference_qualification::campaign::{CheckpointIdentity, EvidenceClass};
use magnetar_inference_qualification::quality::{
    COMPARED_NEW_TOKENS as NEW_TOKENS, LogitDifferences, QualityComparison, QualityDataset,
    QualityMeasurement, QualityProfile, TextQuality, compare_quality,
};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_loader_huggingface::{HuggingFaceIngestor, HuggingFaceTokenizer};
use magnetar_runtime::generation::{EosMode, EosPolicy};
use magnetar_runtime::model::{ModelDigest, ModelTrustStore};
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, Tokenizer};
use magnetar_runtime::{
    GenerationParameters, GenerationStreamEvent, KvPrecisions, ModelArtifactSource,
    ProductionGenerationRequest, ProductionLoadedModel, PromptInput, Provider,
    ReferenceCpuProvider, StopConditions, production_model_fixture,
};
use std::fmt::Write as _;
use std::{ops::ControlFlow, path::PathBuf, sync::Arc, time::Instant};

/// 48 pieces of this repository's documentation, specifications and sources
/// (MIT), 4,300 characters at most each, as they were at commit `efea80b0`.
const CORPUS: &str = include_str!("../fixtures/qualification/quality-corpus-v1.txt");
const CORPUS_SHA256: &str = "d39d35235dcb8941548316bc6ddee07f2228857ead156762bb6e33003d392708";

/// The dataset's identity, its bytes checked. Another text is another
/// revision: perplexities compare within one revision only.
pub(crate) fn corpus() -> QualityDataset {
    QualityDataset::verified(
        "magnetar-quality-corpus",
        "v1",
        CORPUS_SHA256,
        CORPUS.as_bytes(),
    )
    .expect("the corpus is the pinned one")
}

/// The line of a run without a CUDA Device: nothing was measured, so it is
/// not a pass.
const SKIPPED: &str = "SKIPPED kv_precision_quality_on_cuda: no CUDA-capable Device, nothing was measured (MAGNETAR_REQUIRE_CUDA=1 fails instead)";

/// The repository commit a report is stamped with: `GITHUB_SHA` when set.
pub(crate) fn commit_label(github_sha: Option<&str>) -> String {
    github_sha
        .filter(|sha| !sha.is_empty())
        .unwrap_or("unknown")
        .into()
}

/// The precisions of `MAGNETAR_KV_QUALITY_DEFAULTS`, `f32,bf16` style; empty
/// declares none.
fn parse_declared(value: &str) -> Vec<KvPrecisions> {
    value
        .split(',')
        .map(str::trim)
        .filter(|precision| !precision.is_empty())
        .map(parse_precisions)
        .collect()
}

/// What fails the run for its declared defaults: a declared precision that was
/// not measured, or whose A3 verdict is not `default`. The first row is the
/// reference, compared with nothing, so a declared f32 passes. An undeclared
/// precision is never a failure.
fn declared_default_failures(
    measured: &[KvPrecisions],
    verdicts: &[(KvPrecisions, &'static str)],
    declared: &[KvPrecisions],
) -> Vec<String> {
    declared
        .iter()
        .filter_map(|precision| {
            let label = precision_label(precision);
            if !measured.contains(precision) {
                return Some(format!("{label} is declared a default but not measured"));
            }
            match verdicts.iter().find(|(judged, _)| judged == precision) {
                None | Some((_, "default")) => None,
                Some((_, verdict)) => Some(format!(
                    "{label} is declared a default, but A3 allows it as {verdict}"
                )),
            }
        })
        .collect()
}

/// The A3 verdict of every row but the first, `precisions` naming the rows.
/// The reference is not a result, so it has none.
fn verdicts(precisions: &[KvPrecisions], rows: &[Quality]) -> Vec<(KvPrecisions, &'static str)> {
    precisions
        .iter()
        .zip(rows)
        .skip(1)
        .map(|(precision, row)| (*precision, row.judge(&rows[0]).0))
        .collect()
}

/// The prompts of one length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Case {
    pub(crate) prompt_tokens: usize,
    pub(crate) texts: usize,
}

/// `512x48,4096x8`: 48 prompts of 512 tokens, then 8 of 4,096.
pub(crate) fn parse_cases(value: &str) -> Vec<Case> {
    value
        .split(',')
        .map(|case| {
            let (tokens, texts) = case.trim().split_once('x').expect("TOKENSxTEXTS");
            Case {
                prompt_tokens: tokens.parse().expect("a prompt length"),
                texts: texts.parse().expect("a count of texts"),
            }
        })
        .collect()
}

/// One precision on one text.
pub(crate) struct Run {
    pub(crate) ttft_ms: f64,
    pub(crate) tpot_ms: f64,
    pub(crate) tokens: Vec<u32>,
    /// The logits of each forced step.
    pub(crate) forced: Vec<Vec<f32>>,
}

/// One precision, or another path of one checkpoint, over the texts of a case,
/// against the first one's runs.
pub(crate) struct Quality {
    ttft_ms: Vec<f64>,
    tpot_ms: Vec<f64>,
    same_first: usize,
    pub(crate) logits: LogitDifferences,
    measurement: QualityMeasurement,
}

impl Quality {
    pub(crate) fn new(
        path: String,
        (provider, evidence_class): (&str, EvidenceClass),
        checkpoint: &CheckpointIdentity,
        dataset: &QualityDataset,
    ) -> Self {
        Self {
            ttft_ms: Vec::new(),
            tpot_ms: Vec::new(),
            same_first: 0,
            logits: LogitDifferences::default(),
            measurement: QualityMeasurement {
                path,
                provider: provider.into(),
                evidence_class,
                checkpoint: checkpoint.clone(),
                dataset: dataset.clone(),
                texts: Vec::new(),
            },
        }
    }

    pub(crate) fn add(
        &mut self,
        (prompt, following): &(Vec<u32>, Vec<u32>),
        reference: &Run,
        run: &Run,
    ) {
        self.ttft_ms.push(run.ttft_ms);
        self.tpot_ms.push(run.tpot_ms);
        self.same_first += usize::from(reference.tokens.first() == run.tokens.first());
        self.measurement.texts.push(TextQuality::new(
            prompt,
            following,
            run.tokens.clone(),
            &run.forced,
        ));
        for (expected, logits) in reference.forced.iter().zip(&run.forced) {
            self.logits.observe(expected, logits);
        }
    }

    /// What A3 allows this precision, and the comparison that says so: the
    /// default's, then the option's when that one failed.
    fn judge(&self, reference: &Quality) -> (&'static str, QualityComparison) {
        let (baseline, texts) = (&reference.measurement, reference.measurement.texts.len());
        let compare = |profile: fn(String, QualityDataset, usize) -> QualityProfile| {
            compare_quality(
                baseline,
                &self.measurement,
                self.logits,
                &profile(baseline.path.clone(), baseline.dataset.clone(), texts),
            )
        };
        let default = compare(QualityProfile::default_path);
        if default.passed() {
            return ("default", default);
        }
        let option = compare(QualityProfile::opt_in_path);
        if option.passed() {
            ("option", option)
        } else {
            ("neither", option)
        }
    }
}

pub(crate) fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// `case`'s prompts, each the start of an equal share of the corpus, with the
/// [`NEW_TOKENS`] tokens that follow it there.
pub(crate) fn corpus_prompts(tokenizer: &dyn Tokenizer, case: Case) -> Vec<(Vec<u32>, Vec<u32>)> {
    let characters: Vec<char> = CORPUS.chars().collect();
    let end = case.prompt_tokens + NEW_TOKENS;
    characters
        .chunks_exact(characters.len() / case.texts)
        .take(case.texts)
        .map(|share| {
            let tokens = tokenizer
                .encode(EncodeInput::new(share.iter().collect::<String>()))
                .expect("the corpus encodes")
                .token_ids;
            assert!(
                tokens.len() >= end,
                "a share of the corpus has {} tokens, {case:?} needs {end}",
                tokens.len()
            );
            let (prompt, following) = tokens[..end].split_at(case.prompt_tokens);
            (prompt.to_vec(), following.to_vec())
        })
        .collect()
}

/// `prompt` run in `precision`, greedily then forced through `following`.
pub(crate) fn run(
    model: &mut ProductionLoadedModel,
    precision: KvPrecisions,
    prompt: &[u32],
    following: &[u32],
) -> Run {
    model.request_kv_precisions(precision);
    let mut times = Vec::new();
    let started = Instant::now();
    let outcome = model
        .generate_streaming(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(prompt.to_vec()),
                parameters: GenerationParameters::greedy(),
                // All of the tokens A3 compares, past an end token too.
                stop_conditions: StopConditions {
                    eos: EosPolicy {
                        mode: EosMode::Ignore,
                        ..EosPolicy::default()
                    },
                    ..StopConditions::default()
                },
                max_new_tokens: Some(NEW_TOKENS),
                max_generation_millis: None,
            },
            None,
            &mut |event| {
                if let GenerationStreamEvent::Token { .. } = event {
                    times.push(started.elapsed().as_secs_f64() * 1_000.0);
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap_or_else(|error| panic!("{} prompt tokens generate: {error}", prompt.len()));
    let resolution = model
        .kv_precision_resolution()
        .expect("the prefill resolved the KV precisions");
    assert_eq!(
        resolution.resolved,
        precision,
        "{} stores were asked for: {:?}",
        precision_label(&precision),
        resolution.fallbacks
    );

    let mut session = model
        .begin_step_session(PromptInput::TokenIds(prompt.to_vec()), following.len() + 1)
        .expect("the session begins");
    let mut forced = vec![
        model
            .step_prefill(&mut session)
            .expect("the prompt prefills"),
    ];
    for (index, token) in following.iter().enumerate() {
        model
            .step_commit(&mut session, *token)
            .expect("the token commits");
        if index + 1 < following.len() {
            forced.push(model.step_decode(&mut session).expect("the step decodes"));
        }
    }
    model
        .step_finish(&mut session)
        .expect("the session finishes");
    let (first, last) = (times[0], times[times.len() - 1]);
    Run {
        ttft_ms: first,
        tpot_ms: (last - first) / (times.len() - 1).max(1) as f64,
        tokens: outcome.result.output.generated_token_ids,
        forced,
    }
}

/// `case`'s table, the reference first, and the comparisons behind it.
/// `column` heads the paths' names.
pub(crate) fn quality_report(
    title: &str,
    column: &str,
    commit: &str,
    case: Case,
    rows: &[Quality],
) -> (String, Vec<QualityComparison>) {
    let reference = &rows[0];
    let dataset = &reference.measurement.dataset;
    let mut report = format!(
        "### {title}, {} texts of {} tokens, at commit `{commit}`\n\n\
         {} {}. Greedy tokens and logits against {}'s; the logits and the perplexity over the \
         {NEW_TOKENS} tokens that follow each text. Medians for TTFT and TPOT.\n\n\
         | {column} | Same {NEW_TOKENS} greedy tokens | Same first token | Perplexity | \
         Change | Max \\|Δ logit\\| | Mean \\|Δ logit\\| | TTFT (ms) | TPOT (ms) | \
         A3 allows |\n|---|---|---|---|---|---|---|---|---|---|\n\
         | {} | - | - | {:.5} | - | - | - | {:.1} | {:.2} | reference |\n",
        case.texts,
        case.prompt_tokens,
        dataset.name,
        dataset.revision,
        reference.measurement.path,
        reference.measurement.path,
        reference.measurement.perplexity(),
        median(&reference.ttft_ms),
        median(&reference.tpot_ms),
    );
    let mut notes = String::new();
    let mut comparisons = Vec::new();
    for row in &rows[1..] {
        let (allowed, comparison) = row.judge(reference);
        let path = &row.measurement.path;
        let _ = writeln!(
            report,
            "| {path} | {} of {} | {} | {:.5} | {:+.4} % | {:.3e} | {:.3e} | {:.1} | {:.2} | \
             {allowed} |",
            case.texts - comparison.divergences.len(),
            case.texts,
            row.same_first,
            comparison.candidate_perplexity,
            comparison.relative_perplexity_change * 100.0,
            row.logits.max_abs,
            row.logits.mean_abs(),
            median(&row.ttft_ms),
            median(&row.tpot_ms),
        );
        if !comparison.divergences.is_empty() {
            let steps: Vec<String> = comparison
                .divergences
                .iter()
                .map(|divergence| {
                    format!("{} from {}", divergence.text, divergence.agreeing_tokens)
                })
                .collect();
            let _ = writeln!(
                notes,
                "- {path}: the texts whose tokens differ, and from which one: {}",
                steps.join(", ")
            );
        }
        if !comparison.passed() {
            let _ = writeln!(
                notes,
                "- {path}: {} stays selected: {}",
                comparison.selected_path(),
                comparison.failures.join("; ")
            );
        }
        comparisons.push(comparison);
    }
    (format!("{report}\n{notes}\n"), comparisons)
}

/// `prompts` run in every precision, f32 first: the table's rows.
fn measure(
    model: &mut ProductionLoadedModel,
    prompts: &[(Vec<u32>, Vec<u32>)],
    precisions: &[KvPrecisions],
    new_row: &dyn Fn(&KvPrecisions) -> Quality,
    after_text: &mut dyn FnMut(usize, Instant),
) -> Vec<Quality> {
    let mut rows: Vec<Quality> = precisions.iter().map(new_row).collect();
    for (index, text) in prompts.iter().enumerate() {
        let started = Instant::now();
        let mut reference = None;
        for (precision, row) in precisions.iter().zip(&mut rows) {
            let run = run(model, *precision, &text.0, &text.1);
            row.add(text, reference.as_ref().unwrap_or(&run), &run);
            if reference.is_none() {
                reference = Some(run);
            }
        }
        after_text(index, started);
    }
    rows
}

#[test]
#[ignore = "needs a CUDA Device and a real checkpoint (turboquant-kv-gains workflow, quality)"]
fn kv_precision_quality_on_cuda() {
    let cuda = Arc::new(magnetar_provider_cuda::CudaProvider::new());
    if !cuda.is_available() {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("{SKIPPED}");
        return;
    }
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_KV_GAINS_CHECKPOINT_DIR")
            .expect("MAGNETAR_KV_GAINS_CHECKPOINT_DIR names the directory holding model.gguf"),
    );
    let label = env_or("MAGNETAR_KV_GAINS_LABEL", "checkpoint");
    // The shortest of 48 shares holds 721 Qwen2.5 tokens, which the prompt
    // and the tokens after it have to fit in.
    let cases = parse_cases(&env_or("MAGNETAR_KV_QUALITY_CASES", "512x48"));
    let precisions: Vec<KvPrecisions> = env_or("MAGNETAR_KV_GAINS_PRECISIONS", "f32,bf16")
        .split(',')
        .map(parse_precisions)
        .collect();
    assert_eq!(
        precisions.first(),
        Some(&KvPrecisions::default()),
        "f32 runs first: every other precision is compared with it"
    );
    let declared = parse_declared(&env_or("MAGNETAR_KV_QUALITY_DEFAULTS", ""));
    let commit = commit_label(std::env::var("GITHUB_SHA").ok().as_deref());
    let mut failures = Vec::new();

    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.clone()),
        dir,
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("the checkpoint ingests");
    let vocab_size = ingested
        .manifest
        .architecture_config
        .as_ref()
        .expect("architecture config was normalized")
        .vocab_size;
    let tokenizer = magnetar_loader_gguf::load_gguf_tokenizer(
        &source,
        format!("{label}-tokenizer"),
        Some(vocab_size),
    )
    .expect("the tokenizer builds");
    let tokenizer_metadata = tokenizer.metadata().clone();
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let mut manifest = ingested.manifest.clone();
    manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(NEW_TOKENS as u32),
        ..Default::default()
    });
    let fixture =
        production_model_fixture(manifest.clone(), tokenizer_metadata, Arc::clone(&tokenizer))
            .expect("the production fixture builds");
    let component =
        crate::test_support::real_component_for_architecture_family(&manifest.architecture.family);
    let provider: Arc<dyn Provider> = cuda;
    let mut model = ProductionLoadedModel::load_with_component(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()),
        provider,
        Some(component),
    )
    .expect("the checkpoint loads");

    let checkpoint = CheckpointIdentity {
        name: label.clone(),
        revision: std::env::var("MAGNETAR_KV_GAINS_REVISION").ok(),
        weights_digest: Some(manifest.id.digest.value.clone()),
        // The ingestion hashed the file it reads.
        digest_verified: true,
    };
    let dataset = corpus();
    let (mut report, mut comparisons) = (String::new(), Vec::new());
    for case in cases {
        let rows = measure(
            &mut model,
            &corpus_prompts(tokenizer.as_ref(), case),
            &precisions,
            &|precision| {
                let source = ("cuda", EvidenceClass::RealCheckpoint);
                Quality::new(precision_label(precision), source, &checkpoint, &dataset)
            },
            &mut |index, started| {
                eprintln!(
                    "[kv quality] {label}, {} tokens, text {} of {}: {:.0} s",
                    case.prompt_tokens,
                    index + 1,
                    case.texts,
                    started.elapsed().as_secs_f64()
                );
            },
        );
        failures.extend(
            declared_default_failures(&precisions, &verdicts(&precisions, &rows), &declared)
                .into_iter()
                .map(|failure| format!("{} tokens: {failure}", case.prompt_tokens)),
        );
        let (table, compared) = quality_report(
            &format!("KV precision quality: {label}"),
            "KV precision",
            &commit,
            case,
            &rows,
        );
        report.push_str(&table);
        comparisons.extend(compared);
        // The cases so far: a run stopped by its time limit keeps them.
        if let Some(path) = std::env::var_os("MAGNETAR_KV_GAINS_REPORT").map(PathBuf::from) {
            std::fs::write(&path, &report).expect("the report is writable");
            let evidence = serde_json::to_vec_pretty(&comparisons).expect("the evidence is JSON");
            std::fs::write(path.with_extension("json"), evidence).expect("the evidence is written");
        }
    }
    let _ = model.unload();
    eprintln!("{report}");
    assert!(
        failures.is_empty(),
        "{label}: the declared defaults fail A3: {}",
        failures.join("; ")
    );
}

#[test]
fn the_cases_and_the_corpus_are_read_as_declared() {
    assert_eq!(
        parse_cases("512x48, 4096x8"),
        [(512, 48), (4096, 8)].map(|(prompt_tokens, texts)| Case {
            prompt_tokens,
            texts
        })
    );
    assert_eq!(corpus().sha256, CORPUS_SHA256);
}

/// The fast lane, on the tiny synthetic bundle and the Reference CPU: `bf16`
/// histories are held to A3 against f32's, and a threshold tighter than their
/// rounding leaves f32 selected although every token is the same.
#[test]
fn fixture_kv_quality_is_held_to_its_profile() {
    register_real_qwen_component();
    let dir = tempfile::tempdir().unwrap();
    write_tiny_production_bundle(dir.path());
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let ingested = HuggingFaceIngestor::new().ingest(&source).unwrap();
    let tokenizer = HuggingFaceTokenizer::from_bytes(
        &std::fs::read(dir.path().join("tokenizer.json")).unwrap(),
        None,
        "quality-fixture",
        Some(VOCAB_SIZE),
    )
    .unwrap();
    let metadata = tokenizer.metadata().clone();
    let digest = ingested.manifest.id.digest.value.clone();
    let mut model = ProductionLoadedModel::load(
        production_model_fixture(ingested.manifest.clone(), metadata, Arc::new(tokenizer)).unwrap(),
        ingested.payload_source.as_ref(),
        ModelTrustStore::default().trust_digest(digest.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .unwrap();

    // Token ids of its 16-token vocabulary, past the special ones.
    let ids = |seed: usize, count: usize| -> Vec<u32> {
        (0..count)
            .map(|index| 2 + ((seed + index * index) % 14) as u32)
            .collect()
    };
    let prompts: Vec<_> = (0..3)
        .map(|text| (ids(text, 24), ids(text + 5, 16)))
        .collect();
    let dataset = QualityDataset {
        name: "synthetic-token-ids".into(),
        revision: "v1".into(),
        // Computed from the prompts above, so it pins nothing: only the corpus's
        // digest is declared apart from its text.
        sha256: ModelDigest::sha256(format!("{prompts:?}").as_bytes()).value,
    };
    let checkpoint = CheckpointIdentity {
        name: "tiny-synthetic-production-bundle".into(),
        revision: None,
        weights_digest: Some(digest),
        digest_verified: false,
    };
    let precisions = ["f32", "bf16"].map(parse_precisions);
    let rows = measure(
        &mut model,
        &prompts,
        &precisions,
        &|precision| {
            let source = ("reference-cpu", EvidenceClass::FixtureOnly);
            Quality::new(precision_label(precision), source, &checkpoint, &dataset)
        },
        &mut |_, _| {},
    );

    let (allowed, comparison) = rows[1].judge(&rows[0]);
    assert_eq!(allowed, "default", "{:?}", comparison.failures);
    assert_eq!(comparison.selected_path(), "bf16");
    assert!(comparison.logits.max_abs > 0.0, "bf16 stores round");
    assert!(!comparison.qualifies_production(), "a fixture never does");

    let tight = compare_quality(
        &rows[0].measurement,
        &rows[1].measurement,
        rows[1].logits,
        &QualityProfile {
            max_relative_perplexity_change: comparison.relative_perplexity_change.abs() / 2.0,
            ..comparison.profile.clone()
        },
    );
    assert!(tight.divergences.is_empty());
    assert!(
        tight
            .failures
            .iter()
            .any(|failure| failure.contains("perplexity"))
    );
    assert_eq!(tight.selected_path(), "f32");
    // The fallback is a path that runs: f32 again, bit for bit.
    let again = run(
        &mut model,
        parse_precisions(tight.selected_path()),
        &prompts[0].0,
        &prompts[0].1,
    );
    let text = TextQuality::new(&prompts[0].0, &prompts[0].1, again.tokens, &again.forced);
    assert_eq!(text, rows[0].measurement.texts[0]);

    let case = Case {
        prompt_tokens: 24,
        texts: 3,
    };
    let (report, comparisons) = quality_report("tiny", "KV precision", "abc", case, &rows);
    assert_eq!(comparisons, [comparison]);
    let lines: Vec<&str> = report
        .lines()
        .filter(|line| line.starts_with("| "))
        .collect();
    // f32 is compared with nothing unless it ran twice.
    assert!(lines[1].starts_with("| f32 | - | - |") && lines[1].ends_with("| reference |"));
    assert!(lines[2].starts_with("| bf16 | 3 of 3 | 3 |") && lines[2].ends_with("| default |"));
    let _ = model.unload();
}

#[test]
fn a_declared_default_must_be_allowed_by_a3() {
    let f32 = KvPrecisions::default();
    let (bf16, tq4) = (parse_precisions("bf16"), parse_precisions("tq4"));
    let measured = [f32, bf16, tq4];
    // The reference has no verdict; bf16 is a default and tq4 an option.
    let judged = [(bf16, "default"), (tq4, "option")];
    // Undeclared, nothing fails: tq4 is an option and is only measured.
    assert!(declared_default_failures(&measured, &judged, &[]).is_empty());
    // bf16 is allowed as a default; the reference is compared with nothing.
    assert!(declared_default_failures(&measured, &judged, &[bf16, f32]).is_empty());
    // tq4 is declared a default but A3 allows it only as an option.
    let failures = declared_default_failures(&measured, &judged, &[tq4]);
    assert_eq!(failures.len(), 1);
    assert!(
        failures[0].contains("A3 allows it as option"),
        "{failures:?}"
    );
    // A declared precision the run did not measure is a failure too.
    let failures = declared_default_failures(&measured, &judged, &[parse_precisions("tq3")]);
    assert_eq!(failures.len(), 1);
    assert!(failures[0].contains("not measured"), "{failures:?}");
    assert_eq!(parse_declared(""), []);
    assert_eq!(parse_declared("f32, bf16"), [f32, bf16]);
}

#[test]
fn a_report_records_its_commit_and_a_skip_is_loud() {
    assert_eq!(commit_label(Some("0123abc")), "0123abc");
    assert_eq!(commit_label(Some("")), "unknown");
    assert_eq!(commit_label(None), "unknown");
    assert!(SKIPPED.starts_with("SKIPPED "), "{SKIPPED}");
}
