//! What a KV precision costs in quality on a real checkpoint
//! (`quantize-kv-history`, task 4.1), run by
//! `.github/workflows/turboquant-kv-gains.yml` with its `quality` input.
//!
//! One GGUF checkpoint is loaded once on one GPU. Its prompts are different
//! pieces of this repository's prose and code, of each length asked for, and
//! every precision of `MAGNETAR_KV_GAINS_PRECISIONS` runs each of them twice:
//!
//! - greedily, for [`NEW_TOKENS`] tokens: whether they are f32's, TTFT and
//!   TPOT;
//! - forced through the [`NEW_TOKENS`] tokens that follow in the text: the
//!   loss on them (their perplexity) and every step's logits against f32's.
//!
//! The report says what A3 of `docs/owner-decisions.md` would allow each
//! precision: a default needs f32's tokens on every prompt and a perplexity
//! within 0.5 %, an option a perplexity within 2 %.
//!
//! The run MEASURES every precision and GATES only the precisions it declares
//! a default (`MAGNETAR_KV_QUALITY_DEFAULTS`, the workflow's `quality_defaults`
//! input). A declared default fails the test unless A3 allows it as a default;
//! every other precision is measured and printed, never gated. Every run also
//! asserts that it generates in the precision asked for. No threshold is
//! changed here.
//!
//! A4's logit limits are not applied. A4 sets maximum and mean logit limits
//! per format, but the ones derived from the synthetic fixture (0.18 and 0.02
//! for bf16) do not hold on real checkpoints: the largest error is 3 to 33
//! times its limit (`openspec/changes/quantize-kv-history/design.md`). Gating
//! on them would gate on numbers known to be wrong, so the maximum and mean
//! logit differences are printed as measurements only, until they are derived
//! again from these campaigns.
//!
//! f32 is the reference, not a result: its row says so, it is compared with
//! nothing, and it is left out of the verdict count. List it twice
//! (`f32,f32,bf16`) to see what a second run repeats.
//!
//! Without CUDA the test prints a line starting `SKIPPED` and passes: nothing
//! was measured. With `MAGNETAR_REQUIRE_CUDA=1`, which the workflow sets, a
//! missing Device fails the test. Each report records the repository commit
//! (`GITHUB_SHA`, or `unknown`). The texts change with this repository, so
//! perplexities compare within one run only.

use crate::tests_turboquant_kv_gains::{env_or, parse_precisions, precision_label};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, Tokenizer};
use magnetar_runtime::{
    GenerationParameters, GenerationStreamEvent, KvPrecisions, ModelArtifactSource,
    ProductionGenerationRequest, ProductionLoadedModel, PromptInput, Provider, StopConditions,
    production_model_fixture,
};
use std::fmt::Write as _;
use std::{ops::ControlFlow, path::PathBuf, sync::Arc, time::Instant};

/// The greedy tokens, and the tokens of the text after the prompt, compared.
const NEW_TOKENS: usize = 128;
/// The largest perplexity change of a default and of an option, in percent.
const DEFAULT_PERCENT: f64 = 0.5;
const OPTION_PERCENT: f64 = 2.0;
/// The line of a run without a CUDA Device: nothing was measured, so it is
/// not a pass.
const SKIPPED: &str = "SKIPPED kv_precision_quality_on_cuda: no CUDA-capable Device, nothing was measured (MAGNETAR_REQUIRE_CUDA=1 fails instead)";

/// The prompts of one length.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    prompt_tokens: usize,
    texts: usize,
}

/// `600x48,4096x8`: 48 prompts of 600 tokens, then 8 of 4,096.
fn parse_cases(value: &str) -> Vec<Case> {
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
struct Run {
    ttft_ms: f64,
    tpot_ms: f64,
    tokens: Vec<u32>,
    /// The logits of each forced step.
    forced: Vec<Vec<f32>>,
}

/// One precision over the texts of a case, against f32.
#[derive(Default)]
struct Quality {
    ttft_ms: Vec<f64>,
    tpot_ms: Vec<f64>,
    same_tokens: usize,
    same_first: usize,
    /// The first differing step of each text whose tokens differ, by text.
    differing: Vec<(usize, usize)>,
    /// The mean loss on the forced tokens, a text.
    losses: Vec<f64>,
    max_difference: f32,
    difference_sum: f64,
    compared: usize,
}

impl Quality {
    fn add(&mut self, text: usize, following: &[u32], reference: &Run, run: &Run) {
        self.ttft_ms.push(run.ttft_ms);
        self.tpot_ms.push(run.tpot_ms);
        self.same_first += usize::from(reference.tokens.first() == run.tokens.first());
        if reference.tokens == run.tokens {
            self.same_tokens += 1;
        } else {
            let agreeing = reference
                .tokens
                .iter()
                .zip(&run.tokens)
                .take_while(|(a, b)| a == b)
                .count();
            self.differing.push((text, agreeing));
        }
        let loss: f64 = run
            .forced
            .iter()
            .zip(following)
            .map(|(logits, token)| loss_on(logits, *token))
            .sum();
        self.losses.push(loss / following.len() as f64);
        for (expected, logits) in reference.forced.iter().zip(&run.forced) {
            for (a, b) in expected.iter().zip(logits) {
                let difference = (a - b).abs();
                self.max_difference = self.max_difference.max(difference);
                self.difference_sum += f64::from(difference);
            }
            self.compared += expected.len();
        }
    }

    fn perplexity(&self) -> f64 {
        (self.losses.iter().sum::<f64>() / self.losses.len() as f64).exp()
    }

    /// What A3 would allow this precision, `change` its perplexity's change in
    /// percent.
    fn verdict(&self, texts: usize, change: f64) -> &'static str {
        if self.same_tokens == texts && change.abs() <= DEFAULT_PERCENT {
            "default"
        } else if change.abs() <= OPTION_PERCENT {
            "option"
        } else {
            "neither"
        }
    }
}

/// The negative log-probability of `token`.
fn loss_on(logits: &[f32], token: u32) -> f64 {
    let largest = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let total: f64 = logits.iter().map(|x| (f64::from(*x) - largest).exp()).sum();
    total.ln() + largest - f64::from(logits[token as usize])
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The repository commit a report is stamped with: `GITHUB_SHA` when set.
fn commit_label(github_sha: Option<&str>) -> String {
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

fn change_percent(row: &Quality, reference: &Quality) -> f64 {
    (row.perplexity() / reference.perplexity() - 1.0) * 100.0
}

/// The A3 verdict of every row but the first. The reference is not a result,
/// so it has none.
fn verdicts(texts: usize, rows: &[(KvPrecisions, Quality)]) -> Vec<(KvPrecisions, &'static str)> {
    let reference = &rows[0].1;
    rows.iter()
        .skip(1)
        .map(|(precision, row)| {
            (
                *precision,
                row.verdict(texts, change_percent(row, reference)),
            )
        })
        .collect()
}

/// `1 default, 0 option, 0 neither` over verdicts (the reference is not one).
fn verdict_summary(verdicts: &[(KvPrecisions, &'static str)]) -> String {
    let count = |name: &str| {
        verdicts
            .iter()
            .filter(|(_, verdict)| *verdict == name)
            .count()
    };
    format!(
        "{} default, {} option, {} neither",
        count("default"),
        count("option"),
        count("neither")
    )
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

/// `case`'s prompts, each a piece of a different file of this repository's
/// documentation, specifications and sources, with the [`NEW_TOKENS`] tokens
/// that follow it there. A file is read from a third of the way in, or from as
/// far as leaves it long enough.
fn repository_prompts(tokenizer: &dyn Tokenizer, case: Case) -> Vec<(Vec<u32>, Vec<u32>)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    let mut folders: Vec<PathBuf> = ["docs", "openspec/specs", "magnetar-runtime/src", "tools"]
        .iter()
        .map(|folder| root.join(folder))
        .collect();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a folder of the repository") {
            let path = entry.expect("an entry").path();
            let kind = path.extension().and_then(|extension| extension.to_str());
            if path.is_dir() {
                folders.push(path);
            } else if matches!(kind, Some("md" | "rs" | "py")) {
                files.push(path);
            }
        }
    }
    files.sort();
    let end = case.prompt_tokens + NEW_TOKENS;
    // More characters than `end` tokens take, and fewer than any file with
    // that many tokens has.
    let (most, least) = (8 * end, 2 * end);
    let encoded: Vec<_> = files
        .iter()
        .filter_map(|path| {
            let characters: Vec<char> = std::fs::read_to_string(path).ok()?.chars().collect();
            if characters.len() < least {
                return None;
            }
            let start = (characters.len() / 3).min(characters.len().saturating_sub(most));
            let piece: String = characters[start..].iter().take(most).collect();
            let tokens = tokenizer.encode(EncodeInput::new(piece)).ok()?.token_ids;
            (tokens.len() >= end).then(|| {
                let (prompt, following) = tokens[..end].split_at(case.prompt_tokens);
                (prompt.to_vec(), following.to_vec())
            })
        })
        .collect();
    assert!(
        encoded.len() >= case.texts,
        "{} texts have {end} tokens, not {}",
        encoded.len(),
        case.texts
    );
    (0..case.texts)
        .map(|index| encoded[index * encoded.len() / case.texts].clone())
        .collect()
}

/// `prompt` run in `precision`, greedily then forced through `following`.
fn run(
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
                stop_conditions: StopConditions::default(),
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

/// `case`'s table, f32 first, measured at `commit`.
fn quality_report(
    label: &str,
    commit: &str,
    case: Case,
    rows: &[(KvPrecisions, Quality)],
) -> String {
    let reference = rows[0].1.perplexity();
    let mut report = format!(
        "### KV precision quality: {label}, {} texts of {} tokens, at commit `{commit}`\n\n\
         Greedy tokens and logits against f32's; the logits and the perplexity over the \
         {NEW_TOKENS} tokens that follow each text. Medians for TTFT and TPOT. The first row \
         is the reference (f32 itself): the comparison, not a result, and not in the verdict \
         count.\n\n\
         | KV precision | Same {NEW_TOKENS} greedy tokens | Same first token | Perplexity | \
         Change | Max \\|Δ logit\\| | Mean \\|Δ logit\\| | TTFT (ms) | TPOT (ms) | \
         A3 would allow |\n|---|---|---|---|---|---|---|---|---|---|\n",
        case.texts, case.prompt_tokens
    );
    for (index, (precision, row)) in rows.iter().enumerate() {
        if index == 0 {
            let _ = writeln!(
                report,
                "| {} | - | - | {:.5} | - | - | - | {:.1} | {:.2} | reference |",
                precision_label(precision),
                row.perplexity(),
                median(&row.ttft_ms),
                median(&row.tpot_ms),
            );
            continue;
        }
        let change = (row.perplexity() / reference - 1.0) * 100.0;
        let _ = writeln!(
            report,
            "| {} | {} of {} | {} | {:.5} | {change:+.4} % | {:.3e} | {:.3e} | {:.1} | {:.2} | {} |",
            precision_label(precision),
            row.same_tokens,
            case.texts,
            row.same_first,
            row.perplexity(),
            row.max_difference,
            row.difference_sum / row.compared.max(1) as f64,
            median(&row.ttft_ms),
            median(&row.tpot_ms),
            row.verdict(case.texts, change)
        );
    }
    let _ = writeln!(
        report,
        "\nVerdicts, reference excluded: {}.",
        verdict_summary(&verdicts(case.texts, rows))
    );
    report.push('\n');
    for (precision, row) in rows {
        if !row.differing.is_empty() {
            let steps: Vec<String> = row
                .differing
                .iter()
                .map(|(text, step)| format!("{text} from {step}"))
                .collect();
            let _ = writeln!(
                report,
                "- {}: the texts whose tokens differ, and from which one: {}",
                precision_label(precision),
                steps.join(", ")
            );
        }
    }
    report.push('\n');
    report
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
    let cases = parse_cases(&env_or("MAGNETAR_KV_QUALITY_CASES", "600x48"));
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

    let mut report = String::new();
    for case in cases {
        let prompts = repository_prompts(tokenizer.as_ref(), case);
        let mut rows: Vec<(KvPrecisions, Quality)> = precisions
            .iter()
            .map(|precision| (*precision, Quality::default()))
            .collect();
        for (index, (prompt, following)) in prompts.iter().enumerate() {
            let started = Instant::now();
            let mut reference = None;
            for (precision, row) in &mut rows {
                let run = run(&mut model, *precision, prompt, following);
                let expected = reference.as_ref().unwrap_or(&run);
                row.add(index, following, expected, &run);
                if reference.is_none() {
                    reference = Some(run);
                }
            }
            eprintln!(
                "[kv quality] {label}, {} tokens, text {} of {}: {:.0} s",
                case.prompt_tokens,
                index + 1,
                case.texts,
                started.elapsed().as_secs_f64()
            );
        }
        let judged = verdicts(case.texts, &rows);
        failures.extend(
            declared_default_failures(&precisions, &judged, &declared)
                .into_iter()
                .map(|failure| format!("{} tokens: {failure}", case.prompt_tokens)),
        );
        report.push_str(&quality_report(&label, &commit, case, &rows));
        // The cases so far: a run stopped by its time limit keeps them.
        if let Some(path) = std::env::var_os("MAGNETAR_KV_GAINS_REPORT") {
            std::fs::write(path, &report).expect("the report is writable");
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
fn a_precision_is_judged_from_its_runs() {
    assert_eq!(
        parse_cases("600x48, 4096x8"),
        [(600, 48), (4096, 8)].map(|(prompt_tokens, texts)| Case {
            prompt_tokens,
            texts
        })
    );
    // Two equal logits: each token has half the probability.
    assert!((loss_on(&[3.0, 3.0], 1) - 2.0_f64.ln()).abs() < 1e-12);
    let run = |tokens: &[u32], logit: f32| Run {
        ttft_ms: 1.0,
        tpot_ms: 1.0,
        tokens: tokens.to_vec(),
        forced: vec![vec![0.0, logit]; 2],
    };
    let reference = run(&[1, 2, 3], 0.0);
    let judge = |tokens: &[u32], logit: f32| {
        let mut rows = [Quality::default(), Quality::default()];
        for (row, run) in rows.iter_mut().zip([&reference, &run(tokens, logit)]) {
            row.add(0, &[1, 1], &reference, run);
        }
        let change = (rows[1].perplexity() / rows[0].perplexity() - 1.0) * 100.0;
        let verdict = rows[1].verdict(1, change);
        let [f32_row, row] = rows;
        let rows = [f32_row, row].map(|row| (KvPrecisions::default(), row));
        let case = Case {
            prompt_tokens: 2,
            texts: 1,
        };
        let report = quality_report("model", "abc", case, &rows);
        let lines: Vec<&str> = report
            .lines()
            .filter(|line| line.starts_with("| f32"))
            .collect();
        // Nothing passes for a comparison of f32 with itself unless it ran twice.
        assert!(lines[0].contains("| - | - |") && lines[0].ends_with("| reference |"));
        assert!(lines[1].contains(" of 1 |") && lines[1].ends_with(&format!("| {verdict} |")));
        let [_, (_, row)] = rows;
        (verdict, row)
    };
    assert_eq!(judge(&[1, 2, 3], 0.0).0, "default");
    // The same tokens and a perplexity 1 % lower, then other tokens.
    assert_eq!(judge(&[1, 2, 3], 0.02).0, "option");
    let (verdict, row) = judge(&[1, 9, 3], 0.001);
    assert_eq!(verdict, "option");
    assert_eq!((row.same_tokens, row.same_first), (0, 1));
    assert_eq!(row.differing, [(0, 1)]);
    let (verdict, row) = judge(&[1, 2, 3], 1.0);
    assert_eq!(verdict, "neither");
    assert_eq!((row.max_difference, row.difference_sum), (1.0, 2.0));
    assert_eq!(row.compared, 4);
}

/// Rows judged against the first, each from one text of `[1, 1]` next tokens:
/// `(precision, tokens, logit)`, the logit of the second step's token.
fn judged_rows(runs: &[(KvPrecisions, &[u32], f32)]) -> Vec<(KvPrecisions, Quality)> {
    let run = |tokens: &[u32], logit: f32| Run {
        ttft_ms: 1.0,
        tpot_ms: 1.0,
        tokens: tokens.to_vec(),
        forced: vec![vec![0.0, logit]; 2],
    };
    let reference = run(runs[0].1, runs[0].2);
    runs.iter()
        .map(|(precision, tokens, logit)| {
            let mut row = Quality::default();
            row.add(0, &[1, 1], &reference, &run(tokens, *logit));
            (*precision, row)
        })
        .collect()
}

#[test]
fn the_reference_row_is_not_in_the_verdict_count() {
    let f32 = KvPrecisions::default();
    let rows = judged_rows(&[
        (f32, &[1, 2, 3], 0.0),
        (parse_precisions("bf16"), &[1, 2, 3], 0.0),
        (parse_precisions("tq4"), &[1, 9, 3], 0.0),
    ]);
    let judged = verdicts(1, &rows);
    // Two rows are judged: the reference is not one of them.
    assert_eq!(judged.len(), 2);
    assert_eq!(verdict_summary(&judged), "1 default, 1 option, 0 neither");
    let report = quality_report(
        "model",
        "abc",
        Case {
            prompt_tokens: 2,
            texts: 1,
        },
        &rows,
    );
    assert!(report.contains("Verdicts, reference excluded: 1 default, 1 option, 0 neither."));
    assert!(
        report
            .lines()
            .any(|line| line.starts_with("| f32") && line.ends_with("| reference |"))
    );
}

#[test]
fn a_declared_default_must_be_allowed_by_a3() {
    let f32 = KvPrecisions::default();
    let (bf16, tq4) = (parse_precisions("bf16"), parse_precisions("tq4"));
    let rows = judged_rows(&[
        (f32, &[1, 2, 3], 0.0),
        (bf16, &[1, 2, 3], 0.0),
        (tq4, &[1, 9, 3], 0.0),
    ]);
    let measured = [f32, bf16, tq4];
    let judged = verdicts(1, &rows);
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
