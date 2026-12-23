//! What two bfloat16 terms of each operand, and int8 products, give instead of
//! three terms on a long prompt's matmuls against packed weights
//! (`magnetar_provider_cuda::kernels::set_packed_prefill_two_terms` and
//! `set_packed_prefill_int8`), run by
//! `.github/workflows/turboquant-kv-gains.yml` with its `packed_terms` input.
//!
//! One real GGUF checkpoint is loaded once on one GPU. For each context
//! length, the settings are warmed, then measured in turn three times: TTFT,
//! the greedy tokens, and the first step's logits against the three-term
//! ones. Then one longer context (`MAGNETAR_PACKED_TERMS_LONG`) runs once with
//! each, for which of them has the memory for it; with no other context
//! (`MAGNETAR_PACKED_TERMS_CONTEXTS=none`) nothing an earlier setting
//! allocated counts against the first, the int8 products. Then
//! `MAGNETAR_PACKED_TERMS_TEXTS` prompts of 600 tokens, each a different piece
//! of this repository's prose and code, are held to the rule a default Kernel
//! must pass (`docs/owner-decisions.md`, A3): the same 128 greedy tokens as the
//! three terms on every prompt, and a perplexity of the 128 tokens that follow
//! in the text within 0.5 % of theirs. With `MAGNETAR_CUDA_NODE_EVENTS=1` the
//! same prompts run once per setting for the Device time of each Kernel
//! instead, and nothing else is reported: the events add to the times.
//!
//! This is a measurement. It asserts only that every run generates and that
//! the setting reached the Kernels.

use crate::tests_turboquant_kv_gains::{PARAGRAPH, env_or};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_provider_cuda::kernels::{set_packed_prefill_int8, set_packed_prefill_two_terms};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, Tokenizer};
use magnetar_runtime::{
    GenerationParameters, GenerationStreamEvent, ModelArtifactSource, ProductionGenerationRequest,
    ProductionLoadedModel, PromptInput, Provider, StopConditions, production_model_fixture,
};
use std::fmt::Write as _;
use std::{ops::ControlFlow, path::PathBuf, sync::Arc, time::Instant};

const ROUNDS: usize = 3;

struct Run {
    ttft_ms: f64,
    tokens: Vec<u32>,
    first_logits: Vec<f32>,
    /// How far the second logit is below the first, a step.
    margins: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Setting {
    ThreeTerms,
    TwoTerms,
    Int8,
}

impl Setting {
    /// The first is what the others are compared with.
    const ALL: [Self; 3] = [Self::ThreeTerms, Self::TwoTerms, Self::Int8];

    fn apply(self) {
        set_packed_prefill_two_terms(Some(!matches!(self, Self::ThreeTerms)));
        set_packed_prefill_int8(Some(matches!(self, Self::Int8)));
    }

    fn name(self) -> &'static str {
        match self {
            Self::ThreeTerms => "three terms",
            Self::TwoTerms => "two terms",
            Self::Int8 => "int8",
        }
    }
}

const TEXT_TOKENS: usize = 600;
/// The greedy tokens, and the tokens of the text after the prompt, that A3 compares.
const TEXT_NEW_TOKENS: usize = 128;

/// What a setting gave over the texts, against the three terms.
#[derive(Clone, Default)]
struct Quality {
    same_first: usize,
    divergence: f64,
    largest_divergence: f64,
    loss: f64,
    all_agree: usize,
    /// For each text whose greedy tokens differ: its index, the first step that does, and by how
    /// much the three terms preferred their token there.
    differing: Vec<(usize, usize, f32)>,
}

impl Quality {
    fn add(&mut self, text: usize, reference: &Run, run: &Run, loss: f64) {
        let (p, q) = (
            log_softmax(&reference.first_logits),
            log_softmax(&run.first_logits),
        );
        let divergence: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        self.same_first += usize::from(reference.tokens.first() == run.tokens.first());
        self.divergence += divergence;
        self.largest_divergence = self.largest_divergence.max(divergence);
        self.loss += loss;
        let agreeing = reference
            .tokens
            .iter()
            .zip(&run.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        if agreeing == reference.tokens.len() && agreeing == run.tokens.len() {
            self.all_agree += 1;
        } else {
            let margin = reference.margins.get(agreeing).copied().unwrap_or(f32::NAN);
            self.differing.push((text, agreeing, margin));
        }
    }
}

/// The mean loss on `following`, each token read from the logits of the step before it: the
/// prompt's prefill, then a decode step a token of the text.
fn forced_loss(model: &mut ProductionLoadedModel, prompt: &[u32], following: &[u32]) -> f64 {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(prompt.to_vec()), following.len() + 1)
        .expect("the session begins");
    let mut logits = model
        .step_prefill(&mut session)
        .expect("the prompt prefills");
    let mut loss = 0.0;
    for (index, token) in following.iter().enumerate() {
        loss -= log_softmax(&logits)[*token as usize];
        model
            .step_commit(&mut session, *token)
            .expect("the token commits");
        if index + 1 < following.len() {
            logits = model.step_decode(&mut session).expect("the step decodes");
        }
    }
    model
        .step_finish(&mut session)
        .expect("the session finishes");
    loss / following.len() as f64
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let largest = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let total: f64 = logits.iter().map(|x| (f64::from(*x) - largest).exp()).sum();
    logits
        .iter()
        .map(|x| f64::from(*x) - largest - total.ln())
        .collect()
}

/// `count` prompts of [`TEXT_TOKENS`] tokens, each from the middle of a different file of this
/// repository's documentation, specifications and sources, with the [`TEXT_NEW_TOKENS`] tokens
/// that follow it there.
fn repository_prompts(tokenizer: &dyn Tokenizer, count: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    let mut folders: Vec<PathBuf> = ["docs", "openspec/specs", "magnetar-runtime/src", "tools"]
        .iter()
        .map(|folder| root.join(folder))
        .collect();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a folder of the repository") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path
                .extension()
                .is_some_and(|extension| ["md", "rs", "py"].iter().any(|kind| extension == *kind))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    let encoded = files.iter().filter_map(|path| {
        let text = std::fs::read_to_string(path).ok()?;
        let characters: Vec<char> = text.chars().collect();
        let start = characters.len() / 3;
        let piece: String = characters[start..].iter().take(6_000).collect();
        let tokens = tokenizer.encode(EncodeInput::new(piece)).ok()?.token_ids;
        let end = TEXT_TOKENS + TEXT_NEW_TOKENS;
        (tokens.len() > end).then(|| {
            (
                tokens[..TEXT_TOKENS].to_vec(),
                tokens[TEXT_TOKENS..end].to_vec(),
            )
        })
    });
    let encoded: Vec<_> = encoded.collect();
    assert!(
        encoded.len() >= count,
        "{} texts are long enough",
        encoded.len()
    );
    (0..count)
        .map(|index| encoded[index * encoded.len() / count].clone())
        .collect()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The largest logit and how far the second one is below it.
fn top(logits: &[f32]) -> (usize, f32) {
    let (mut best, mut second) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
    for (index, value) in logits.iter().copied().enumerate() {
        if value > best.1 {
            second = best.1;
            best = (index, value);
        } else if value > second {
            second = value;
        }
    }
    (best.0, best.1 - second)
}

fn generate(model: &mut ProductionLoadedModel, prompt: &[u32], new_tokens: usize) -> Run {
    try_generate(model, prompt, new_tokens)
        .unwrap_or_else(|error| panic!("{} prompt tokens generate: {error}", prompt.len()))
}

fn try_generate(
    model: &mut ProductionLoadedModel,
    prompt: &[u32],
    new_tokens: usize,
) -> Result<Run, String> {
    let mut first_logits: Vec<f32> = Vec::new();
    let mut margins = Vec::new();
    let mut ttft_ms = 0.0;
    let started = Instant::now();
    let outcome = model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(prompt.to_vec()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(new_tokens),
                max_generation_millis: None,
            },
            None,
            &mut |event| {
                if let GenerationStreamEvent::Token { .. } = event
                    && ttft_ms == 0.0
                {
                    ttft_ms = started.elapsed().as_secs_f64() * 1_000.0;
                }
                ControlFlow::Continue(())
            },
            &mut |logits| {
                if first_logits.is_empty() {
                    first_logits = logits.to_vec();
                }
                margins.push(top(logits).1);
            },
        )
        .map_err(|error| error.to_string())?;
    Ok(Run {
        ttft_ms,
        tokens: outcome.result.output.generated_token_ids,
        first_logits,
        margins,
    })
}

#[test]
#[ignore = "needs a CUDA Device and a real checkpoint (turboquant-kv-gains, packed_terms)"]
fn packed_prefill_terms_on_cuda() {
    let cuda = Arc::new(magnetar_provider_cuda::CudaProvider::new());
    if !cuda.is_available() {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("skipped: no CUDA-capable Device");
        return;
    }
    let profile = std::env::var("MAGNETAR_CUDA_NODE_EVENTS").as_deref() == Ok("1");
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_KV_GAINS_CHECKPOINT_DIR")
            .expect("MAGNETAR_KV_GAINS_CHECKPOINT_DIR names the directory holding model.gguf"),
    );
    let label = env_or("MAGNETAR_KV_GAINS_LABEL", "checkpoint");
    let contexts: Vec<usize> = env_or("MAGNETAR_PACKED_TERMS_CONTEXTS", "512,4096")
        .split(',')
        .filter(|value| *value != "none")
        .map(|value| value.trim().parse().expect("a context length"))
        .collect();
    let texts: usize = env_or("MAGNETAR_PACKED_TERMS_TEXTS", "0")
        .parse()
        .expect("a count of texts");
    let long: usize = env_or("MAGNETAR_PACKED_TERMS_LONG", "0")
        .parse()
        .expect("a context length");
    let new_tokens: usize = env_or("MAGNETAR_KV_GAINS_NEW_TOKENS", "64")
        .parse()
        .expect("a token count");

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
    let encode = |special: bool| {
        let mut input = EncodeInput::new(PARAGRAPH);
        input.add_special_tokens = special;
        tokenizer
            .encode(input)
            .expect("the paragraph encodes")
            .token_ids
    };
    let (opening, body) = (encode(true), encode(false));
    let mut manifest = ingested.manifest.clone();
    manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
        max_tokens: Some(new_tokens as u32),
        ..Default::default()
    });
    let fixture =
        production_model_fixture(manifest.clone(), tokenizer_metadata, Arc::clone(&tokenizer))
            .expect("the production fixture builds");
    let component =
        crate::test_support::real_component_for_architecture_family(&manifest.architecture.family);
    let provider: Arc<dyn Provider> = cuda.clone();
    let mut model = ProductionLoadedModel::load_with_component(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()),
        provider,
        Some(component),
    )
    .expect("the checkpoint loads");

    let mut report = String::new();
    let mut same = Vec::new();
    let prompt_of = |context: usize| -> Vec<u32> {
        opening
            .iter()
            .chain(body.iter().cycle())
            .take(context)
            .copied()
            .collect()
    };
    for context in contexts {
        let prompt = prompt_of(context);
        for setting in Setting::ALL {
            setting.apply();
            generate(&mut model, &prompt, 2);
        }
        if profile {
            let executor = cuda.executor().expect("an available Device has one");
            for setting in Setting::ALL {
                setting.apply();
                executor.reset_kernel_timings();
                // One token: the prefill alone.
                let run = generate(&mut model, &prompt, 1);
                let _ = writeln!(
                    report,
                    "### {label}, {context} tokens, {}, by Kernel\n\nTTFT with the events: \
                     {:.0} ms.\n\n| Kernel | Dispatches | Seconds |\n|---|---|---|",
                    setting.name(),
                    run.ttft_ms
                );
                for (name, count, seconds) in executor.kernel_timings().iter().take(24) {
                    let _ = writeln!(report, "| {name} | {count} | {seconds:.3} |");
                }
                report.push('\n');
            }
            continue;
        }
        let mut runs: [Vec<Run>; 3] = Default::default();
        for _ in 0..ROUNDS {
            for (setting, runs) in Setting::ALL.into_iter().zip(&mut runs) {
                setting.apply();
                let run = generate(&mut model, &prompt, new_tokens);
                eprintln!(
                    "[packed terms] {context} tokens, {}: TTFT {:.1} ms",
                    setting.name(),
                    run.ttft_ms
                );
                runs.push(run);
            }
        }
        let ttft = |runs: &[Run]| median(runs.iter().map(|run| run.ttft_ms).collect());
        let base = &runs[0];
        let (first, margin) = top(&base[0].first_logits);
        let _ = writeln!(
            report,
            "### {label}, {context} tokens\n\nMedians of {ROUNDS}. With three terms the first \
             token is {first}, {margin:.3} above the next.\n\n\
             | Setting | TTFT | Faster | Leading tokens that agree | First token | Largest logit \
             difference | RMS |\n|---|---|---|---|---|---|---|"
        );
        for (setting, runs) in Setting::ALL.into_iter().zip(&runs) {
            let differences = base[0]
                .first_logits
                .iter()
                .zip(&runs[0].first_logits)
                .map(|(a, b)| (a - b).abs());
            let largest = differences.clone().fold(0.0_f32, f32::max);
            let squares: f64 = differences.map(|d| f64::from(d).powi(2)).sum();
            let rms = (squares / base[0].first_logits.len() as f64).sqrt();
            if largest == 0.0 && !matches!(setting, Setting::ThreeTerms) {
                same.push(setting.name());
            }
            let agreeing = base[0]
                .tokens
                .iter()
                .zip(&runs[0].tokens)
                .take_while(|(a, b)| a == b)
                .count();
            let _ = writeln!(
                report,
                "| {} | {:.1} ms | {:.2} times | {agreeing} of {} | {} | {largest:.3e} | {rms:.3e} |",
                setting.name(),
                ttft(runs),
                ttft(base) / ttft(runs),
                base[0].tokens.len(),
                top(&runs[0].first_logits).0
            );
        }
        report.push('\n');
    }
    if !profile && long > 0 {
        let prompt = prompt_of(long);
        let _ = writeln!(report, "### {label}, {long} tokens, once each\n");
        // The smallest scratch first: what a setting allocates stays with the Device's pool.
        for setting in Setting::ALL.into_iter().rev() {
            setting.apply();
            let line = match try_generate(&mut model, &prompt, 2) {
                Ok(run) => format!("TTFT {:.1} s", run.ttft_ms / 1_000.0),
                Err(error) => format!("fails: {error}"),
            };
            eprintln!("[packed terms] {long} tokens, {}: {line}", setting.name());
            let _ = writeln!(report, "- {}: {line}", setting.name());
        }
    }
    if !profile && texts > 0 {
        let prompts = repository_prompts(tokenizer.as_ref(), texts);
        // The three terms a second time: what a run repeats of itself.
        let settings = [
            (Setting::ThreeTerms, "three terms"),
            (Setting::ThreeTerms, "three terms, again"),
            (Setting::TwoTerms, "two terms"),
            (Setting::Int8, "int8"),
        ];
        let mut rows: [Quality; 4] = Default::default();
        for (index, (prompt, following)) in prompts.iter().enumerate() {
            let mut base: Option<Run> = None;
            for ((setting, _), row) in settings.iter().zip(&mut rows) {
                setting.apply();
                let run = generate(&mut model, prompt, TEXT_NEW_TOKENS);
                let loss = forced_loss(&mut model, prompt, following);
                row.add(index, base.as_ref().unwrap_or(&run), &run, loss);
                if base.is_none() {
                    base = Some(run);
                }
            }
            eprintln!("[packed terms] text {} of {}", index + 1, prompts.len());
        }
        let count = prompts.len() as f64;
        let reference = (rows[0].loss / count).exp();
        let _ = writeln!(
            report,
            "### {label}, {} texts of {TEXT_TOKENS} tokens\n\n\
             | Setting | Same {TEXT_NEW_TOKENS} greedy tokens | Same first token | Perplexity of \
             the next {TEXT_NEW_TOKENS} tokens | Change | KL of the first step, mean | largest \
             |\n|---|---|---|---|---|---|---|",
            prompts.len()
        );
        for ((_, name), row) in settings.iter().zip(&rows) {
            let perplexity = (row.loss / count).exp();
            let _ = writeln!(
                report,
                "| {} | {} | {} | {perplexity:.5} | {:+.4} % | {:.2e} | {:.2e} |",
                name,
                row.all_agree,
                row.same_first,
                (perplexity / reference - 1.0) * 100.0,
                row.divergence / count,
                row.largest_divergence
            );
        }
        report.push('\n');
        for ((_, name), row) in settings.iter().zip(&rows) {
            for (text, step, margin) in &row.differing {
                let _ = writeln!(
                    report,
                    "- {}: text {text} differs from token {step}, where three terms preferred \
                     theirs by {margin:.4}",
                    name
                );
            }
        }
        report.push('\n');
    }
    set_packed_prefill_two_terms(None);
    set_packed_prefill_int8(None);
    let _ = model.unload();
    eprintln!("{report}");
    if let Some(path) = std::env::var_os("MAGNETAR_KV_GAINS_REPORT") {
        std::fs::write(path, &report).expect("the report writes");
    }
    assert!(
        same.is_empty(),
        "{same:?} give the three terms' logits: the setting did not reach the Kernels"
    );
}
