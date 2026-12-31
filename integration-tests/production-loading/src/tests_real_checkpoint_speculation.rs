//! The real checkpoint with and without speculation
//! (`verify-speculative-and-mtp-generation`, tasks 2.4 to 2.6): the tokens are
//! the same whatever the number of guesses, and the time per token says what
//! the guesses gain.
//!
//! Run as `tests_real_checkpoint_qualification.rs` describes, with
//! `real_checkpoint_speculation` as the test's name. That also times one pass of
//! each length on its own.

use crate::tests_real_checkpoint_qualification::{
    RealCheckpoint, env_usize, load_real_checkpoint, selected_real_providers,
};
use magnetar_runtime::speculative_generation::{SpeculationSettings, SpeculationStats};
use magnetar_runtime::{
    GenerationParameters, GenerationStreamEvent, ProductionGenerationRequest,
    ProductionLoadedModel, PromptInput, Provider, StopConditions, TokenId,
    production_model_fixture,
};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

/// The answer copies most of the prompt.
const CODE: &str =
    "Rewrite this Python class with every method documented by a one-line docstring. \
Give only the code.

class Account:
    def __init__(self, owner, balance):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError(\"the amount must be positive\")
        self.balance = self.balance + amount
        return self.balance

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError(\"the amount must be positive\")
        if amount > self.balance:
            raise ValueError(\"the balance is too low\")
        self.balance = self.balance - amount
        return self.balance

    def transfer(self, other, amount):
        self.withdraw(amount)
        other.deposit(amount)
        return self.balance
";

/// The answer repeats its own structure.
const JSON: &str = "Turn this list into a JSON array of objects with the keys \"name\", \"city\" \
and \"age\". Give only the JSON.

Alice Martin, Lyon, 34
Bruno Petit, Lille, 41
Chloe Durand, Nantes, 29
David Moreau, Lyon, 52
Emma Laurent, Paris, 38
Fabien Simon, Lille, 45
Gaelle Michel, Nantes, 31
Hugo Lefebvre, Paris, 27
";

/// The answer repeats next to nothing.
const STORY: &str = "Write a short story about a lighthouse keeper who finds a letter in a bottle.";

fn load(real: &RealCheckpoint, provider: Arc<dyn Provider>) -> ProductionLoadedModel {
    let fixture = production_model_fixture(
        real.ingested.manifest.clone(),
        real.tokenizer_metadata.clone(),
        Arc::clone(&real.tokenizer),
    )
    .expect("the fixture builds");
    ProductionLoadedModel::load_with_component(
        fixture,
        real.ingested.payload_source.as_ref(),
        real.trust_store.clone(),
        provider,
        Some(real.component.clone()),
    )
    .expect("the real checkpoint loads")
}

/// The most guesses of a pass, none first.
const GUESSES: [usize; 4] = [0, 2, 4, 7];

struct Run {
    tokens: Vec<TokenId>,
    /// Without the first token, whose time is the prompt's.
    tokens_per_second: f64,
    guesses: SpeculationStats,
}

fn run(
    model: &mut ProductionLoadedModel,
    message: &str,
    selection: &GenerationParameters,
    guesses: usize,
    max_new_tokens: usize,
) -> Run {
    let mut parameters = selection.clone();
    if guesses > 0 {
        parameters = parameters.with_speculation(SpeculationSettings {
            enabled: true,
            max_draft_tokens: guesses,
            ..SpeculationSettings::default()
        });
    }
    let mut first = None;
    let output = model
        .generate_streaming(
            ProductionGenerationRequest {
                prompt: PromptInput::PlainText(format!(
                    "<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
                )),
                parameters,
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(max_new_tokens),
                max_generation_millis: None,
            },
            None,
            &mut |event| {
                if let GenerationStreamEvent::Token { .. } = event {
                    first.get_or_insert_with(Instant::now);
                }
                ControlFlow::Continue(())
            },
        )
        .expect("the request generates")
        .result
        .output;
    let seconds = first.expect("a first token").elapsed().as_secs_f64();
    assert!(output.diagnostics.is_empty(), "{:?}", output.diagnostics);
    Run {
        tokens_per_second: (output.generated_token_ids.len() - 1) as f64 / seconds,
        tokens: output.generated_token_ids,
        guesses: output.usage.speculation.unwrap_or_default(),
    }
}

#[test]
#[ignore = "downloads/holds a ~1GB real checkpoint; manual/nightly qualification profile only"]
fn real_checkpoint_speculation_changes_no_token() {
    let providers = selected_real_providers();
    let max_new_tokens = env_usize("MAGNETAR_QUALIFICATION_MAX_NEW_TOKENS", 150);
    let measured_runs = env_usize("MAGNETAR_QUALIFICATION_MEASURED_RUNS", 5);
    let real = load_real_checkpoint(max_new_tokens);
    let sampled = GenerationParameters {
        greedy: false,
        sampling_enabled: true,
        temperature: 0.7,
        top_p: Some(0.9),
        seed: Some(1),
        ..GenerationParameters::greedy()
    };
    let selections = [
        ("greedy", GenerationParameters::greedy()),
        ("sampled", sampled),
    ];
    for (device, provider) in providers {
        let mut model = load(&real, provider);
        let mut summary = format!(
            "### Speculation: {device}\n\n{max_new_tokens} new tokens, tokens per second after \
             the first one: median (range) of {measured_runs} alternating runs.\n\n\
             | Request | Selection | Most guesses | Tokens/s | Guessed | Right |\n\
             |---|---|---|---|---|---|\n",
        );
        // Every comparison is reported before the first difference fails.
        let mut different = Vec::new();
        for (request, message) in [("code", CODE), ("JSON", JSON), ("story", STORY)] {
            for (selection, parameters) in &selections {
                let mut rates = GUESSES.map(|_| Vec::new());
                let mut counts = GUESSES.map(|_| SpeculationStats::default());
                let expected = run(&mut model, message, parameters, 0, max_new_tokens).tokens;
                for round in 0..measured_runs {
                    let mut order: Vec<usize> = (0..GUESSES.len()).collect();
                    order.rotate_left(round % GUESSES.len());
                    for index in order {
                        let guesses = GUESSES[index];
                        let run = run(&mut model, message, parameters, guesses, max_new_tokens);
                        let same = expected.iter().zip(&run.tokens).take_while(|(a, b)| a == b);
                        let same = same.count();
                        if same < expected.len() || run.tokens.len() != expected.len() {
                            different.push(format!(
                                "{request}, {selection}, up to {guesses} guesses: the first \
                                 {same} of {} tokens are the same",
                                expected.len()
                            ));
                        }
                        rates[index].push(run.tokens_per_second);
                        counts[index] = run.guesses;
                    }
                }
                for ((guesses, mut rates), counts) in GUESSES.into_iter().zip(rates).zip(counts) {
                    rates.sort_by(f64::total_cmp);
                    let line = format!(
                        "| {request} | {selection} | {guesses} | {:.1} ({:.1}-{:.1}) | {} | {} |\n",
                        rates[rates.len() / 2],
                        rates[0],
                        rates[rates.len() - 1],
                        counts.drafted_tokens,
                        counts.accepted_tokens,
                    );
                    eprint!("[{device}] {line}");
                    summary.push_str(&line);
                }
            }
        }
        model.unload().expect("the real checkpoint unloads");
        if let Some(path) = std::env::var_os("MAGNETAR_QUALIFICATION_SUMMARY_PATH") {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("the summary opens");
            std::io::Write::write_all(&mut file, format!("{summary}\n").as_bytes())
                .expect("the summary is written");
        }
        assert!(different.is_empty(), "[{device}] {different:#?}");
    }
}

/// The time of one pass of each length, between ordinary steps of one session.
/// No guess is kept. Median and quartiles, once every length is recorded.
#[test]
#[ignore = "downloads/holds a ~1GB real checkpoint; manual/nightly qualification profile only"]
fn real_checkpoint_speculation_times_a_pass_of_each_length() {
    const CYCLES: usize = 60;
    const LENGTHS: [usize; 5] = [0, 1, 2, 4, 7];
    let tokens = LENGTHS.len() * CYCLES + 20;
    let real = load_real_checkpoint(tokens);
    let top = |row: &[f32]| {
        let highest = (0..row.len()).max_by(|a, b| row[*a].total_cmp(&row[*b]));
        highest.expect("a vocabulary") as TokenId
    };
    for (device, provider) in selected_real_providers() {
        let mut model = load(&real, provider);
        let prompt = "The lighthouse keeper wrote a line every evening. ".repeat(20);
        let mut session = model
            .begin_step_session(PromptInput::PlainText(prompt), tokens)
            .expect("a session");
        let logits = model.step_prefill(&mut session).expect("the prompt");
        model
            .step_commit(&mut session, top(&logits))
            .expect("a first token");
        let mut times = LENGTHS.map(|_| Vec::new());
        for cycle in 0..CYCLES {
            for (guesses, times) in LENGTHS.into_iter().zip(&mut times) {
                let begun = Instant::now();
                let rows = if guesses == 0 {
                    vec![model.step_decode(&mut session).expect("a step")]
                } else {
                    let guessed = vec![7; guesses];
                    model.step_verify(&mut session, &guessed).expect("a pass")
                };
                let took = begun.elapsed().as_secs_f64() * 1e3;
                let next = top(&rows[0]);
                if guesses == 0 {
                    model.step_commit(&mut session, next).expect("commit");
                } else {
                    (model.step_commit_verified(&mut session, 0, next)).expect("commit");
                }
                // The first runs operator by operator, the second is recorded.
                if cycle >= 5 {
                    times.push(took);
                }
            }
        }
        for (guesses, mut times) in LENGTHS.into_iter().zip(times) {
            times.sort_by(f64::total_cmp);
            let [low, median, high] = [1, 2, 3].map(|quarter| times[times.len() * quarter / 4]);
            eprintln!(
                "[{device}] a pass over {guesses} guesses: {median:.2} ms ({low:.2}-{high:.2})"
            );
        }
        model.step_finish(&mut session).expect("finish");
        model.unload().expect("the real checkpoint unloads");
    }
}
