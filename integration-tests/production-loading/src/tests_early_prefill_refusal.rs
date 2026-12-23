//! Acceptance of the early prefill refusal on CUDA
//! (`enforce-local-multigpu-and-expert-placement`, the "early refusal"
//! task), run by `.github/workflows/turboquant-kv-gains.yml` with its
//! `early_refusal` input. One real GGUF checkpoint is loaded twice on one
//! GPU with f32 KV history, first with
//! `TuningPolicy::early_prefill_refusal` off, then on:
//!
//! - a context that fits is warmed and measured three times;
//! - a long context that fits must run with and without the option, and give
//!   the same tokens: the refusal takes nothing away;
//! - a context between the budget and the free memory, the 10 % the rule keeps
//!   in reserve, is recorded with and without the option. With it, the context
//!   may be refused but must not run out of memory on the way;
//! - a context whose KV history cannot fit is attempted once: without the
//!   option it fails as it always did, with it it is refused before its
//!   first layer, with the shortfall named;
//! - the fitting context runs once more, so the failure left the model
//!   usable.
//!
//! The case is Mistral 7B Q4_K_M on an RTX 3060: 256 KiB of history per
//! token. Once a request has run, about 6.5 GiB are free and the budget is
//! 5.9 GiB: 24,576 tokens fall in the reserve and 32,768 fit nowhere. The
//! bound counts the history, not the memory a Kernel takes while it runs, so
//! it admits contexts that still fail: 22,528 tokens ran out of memory at
//! layer 28 (run 51339992736). The long context is 18,432 tokens, 4.5 GiB of
//! history. Each measure is
//! printed as it ends and the report is rewritten after it, so a run stopped
//! by its time limit keeps what it measured. Assertions come last, so a
//! failed run still leaves its report.

use crate::tests_turboquant_kv_gains::{PARAGRAPH, env_or};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::{EncodeInput, Tokenizer};
use magnetar_runtime::tuning_policy::TuningPolicy;
use magnetar_runtime::{
    GenerationParameters, GenerationStreamEvent, ModelArtifactSource, ProductionGenerationRequest,
    ProductionLoadedModel, PromptInput, Provider, RuntimeConfig, StopConditions,
    production_model_fixture, set_production_runtime_config,
};
use std::{ops::ControlFlow, path::PathBuf, sync::Arc, time::Instant};

/// What the refusal says, and an ordinary failure must not.
const REFUSAL: &str = "refused before its first layer";

/// How long a refusal may take: it runs no layer.
const REFUSAL_SECONDS: f64 = 2.0;

/// The most the option may slow a request that fits (the project's 5 %).
const MAX_RATIO: f64 = 1.05;

/// The tokens a warmup generates.
const WARMUP_TOKENS: usize = 2;

/// What a run is for.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Warmup,
    Measured,
    Long,
    Reserve,
    TooLarge,
    After,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Measured => "measured",
            Self::Long => "long",
            Self::Reserve => "in the reserve",
            Self::TooLarge => "too large",
            Self::After => "after the too large context",
        }
    }
}

/// One request's outcome.
struct Run {
    /// Whether the early refusal was on.
    on: bool,
    role: Role,
    context: u64,
    /// Seconds from the request to its end, or to its error.
    seconds: f64,
    ttft_ms: f64,
    tpot_ms: f64,
    tokens: Vec<u32>,
    error: Option<String>,
}

/// Everything measured so far.
struct Report {
    header: String,
    free_memory: Vec<String>,
    runs: Vec<Run>,
}

fn arm(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

impl Report {
    /// Writes the report to `MAGNETAR_KV_GAINS_REPORT`, when set.
    fn write(&self) {
        if let Ok(path) = std::env::var("MAGNETAR_KV_GAINS_REPORT")
            && let Err(error) = std::fs::write(&path, self.markdown())
        {
            eprintln!("[early refusal] the report is not writable: {error}");
        }
    }

    fn push(&mut self, run: Run) {
        let outcome = match &run.error {
            None => format!(
                "ran, TTFT {:.1} ms, TPOT {:.2} ms, {} tokens",
                run.ttft_ms,
                run.tpot_ms,
                run.tokens.len()
            ),
            Some(error) => format!("failed: {error}"),
        };
        eprintln!(
            "[early refusal] option {}, context {}, {}: {outcome} ({:.2} s)",
            arm(run.on),
            run.context,
            run.role.as_str(),
            run.seconds
        );
        self.runs.push(run);
        self.write();
    }

    fn note_free_memory(&mut self, line: String) {
        eprintln!("[early refusal] {line}");
        self.free_memory.push(line);
        self.write();
    }

    /// The run of one arm with one role, the first of them.
    fn first(&self, on: bool, role: Role) -> Option<&Run> {
        self.runs
            .iter()
            .find(|run| run.on == on && run.role == role)
    }

    /// The median TTFT and TPOT of an arm's measured runs, when all three ran.
    fn medians(&self, on: bool) -> Option<(f64, f64)> {
        let measured: Vec<&Run> = self
            .runs
            .iter()
            .filter(|run| run.on == on && run.role == Role::Measured && run.error.is_none())
            .collect();
        if measured.len() != 3 {
            return None;
        }
        let median = |value: fn(&Run) -> f64| {
            let mut values: Vec<f64> = measured.iter().map(|run| value(run)).collect();
            values.sort_by(f64::total_cmp);
            values[1]
        };
        Some((median(|run| run.ttft_ms), median(|run| run.tpot_ms)))
    }

    /// TTFT and TPOT with the option on over those with it off.
    fn ratios(&self) -> Option<(f64, f64)> {
        let (off, on) = (self.medians(false)?, self.medians(true)?);
        Some((on.0 / off.0, on.1 / off.1))
    }

    fn markdown(&self) -> String {
        let mut text = format!(
            "{}\n\n\
             | Early refusal | Context | Outcome | Seconds | TTFT (ms) | TPOT (ms) |\n\
             |---|---|---|---|---|---|\n",
            self.header
        );
        for run in &self.runs {
            let (outcome, ttft, tpot) = match run.error {
                None => (
                    "ran",
                    format!("{:.1}", run.ttft_ms),
                    format!("{:.2}", run.tpot_ms),
                ),
                Some(_) => ("failed", "-".into(), "-".into()),
            };
            text.push_str(&format!(
                "| {} | {} | {}: {outcome} | {:.2} | {ttft} | {tpot} |\n",
                arm(run.on),
                run.context,
                run.role.as_str(),
                run.seconds
            ));
        }
        text.push_str("\nFree GPU memory:\n\n");
        for line in &self.free_memory {
            text.push_str(&format!("- {line}\n"));
        }
        for run in &self.runs {
            if let Some(error) = &run.error {
                text.push_str(&format!(
                    "\nError, option {}, context {}, {}:\n\n```\n{error}\n```\n",
                    arm(run.on),
                    run.context,
                    run.role.as_str()
                ));
            }
        }
        text.push_str("\nMedians of the three measured runs at the fitting context:\n\n");
        for on in [false, true] {
            if let Some((ttft, tpot)) = self.medians(on) {
                text.push_str(&format!(
                    "- option {}: TTFT {ttft:.1} ms, TPOT {tpot:.2} ms\n",
                    arm(on)
                ));
            }
        }
        if let Some((ttft, tpot)) = self.ratios() {
            text.push_str(&format!("- on / off: TTFT {ttft:.3}, TPOT {tpot:.3}\n"));
        }
        text
    }
}

/// Gives the default production configuration back, also when an arm panics.
struct ProductionConfigGuard;

impl Drop for ProductionConfigGuard {
    fn drop(&mut self) {
        set_production_runtime_config(None);
    }
}

fn context_from(name: &str, default: &str) -> u64 {
    env_or(name, default).parse().expect("a context length")
}

/// One greedy request, timed; a failure is returned in the run.
fn run_once(
    model: &mut ProductionLoadedModel,
    on: bool,
    role: Role,
    prompt: Vec<u32>,
    new_tokens: usize,
) -> Run {
    let context = prompt.len() as u64;
    let request = ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(prompt),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(new_tokens),
        max_generation_millis: None,
    };
    let mut token_times = Vec::new();
    let started = Instant::now();
    let outcome = model.generate_streaming_with_logits(
        request,
        None,
        &mut |event| {
            if let GenerationStreamEvent::Token { .. } = event {
                token_times.push(started.elapsed().as_secs_f64() * 1_000.0);
            }
            ControlFlow::Continue(())
        },
        &mut |_| {},
    );
    let seconds = started.elapsed().as_secs_f64();
    let ttft_ms = token_times.first().copied().unwrap_or(0.0);
    let tpot_ms = match token_times.len() {
        0 | 1 => 0.0,
        n => (token_times[n - 1] - ttft_ms) / (n - 1) as f64,
    };
    let (tokens, error) = match outcome {
        Ok(outcome) => (outcome.result.output.generated_token_ids, None),
        Err(error) => (Vec::new(), Some(error.to_string())),
    };
    Run {
        on,
        role,
        context,
        seconds,
        ttft_ms,
        tpot_ms,
        tokens,
        error,
    }
}

#[test]
#[ignore = "needs a CUDA Device and a real checkpoint (turboquant-kv-gains workflow)"]
fn early_prefill_refusal_on_cuda() {
    if !magnetar_provider_cuda::CudaProvider::new().is_available() {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("skipped: no CUDA-capable Device");
        return;
    }
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_KV_GAINS_CHECKPOINT_DIR")
            .expect("MAGNETAR_KV_GAINS_CHECKPOINT_DIR names the directory holding model.gguf"),
    );
    let label = env_or("MAGNETAR_KV_GAINS_LABEL", "checkpoint");
    let fits = context_from("MAGNETAR_EARLY_REFUSAL_FITS", "4096");
    let long = context_from("MAGNETAR_EARLY_REFUSAL_LONG", "18432");
    let reserve = context_from("MAGNETAR_EARLY_REFUSAL_RESERVE", "24576");
    let too_large = context_from("MAGNETAR_EARLY_REFUSAL_TOO_LARGE", "32768");
    let new_tokens: usize = env_or("MAGNETAR_KV_GAINS_NEW_TOKENS", "64")
        .parse()
        .expect("a token count");
    assert!(new_tokens >= 2, "TPOT needs at least two tokens");

    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.clone()),
        dir.clone(),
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
    // The paragraph with its beginning-of-sequence token, then the
    // paragraph alone, repeated to each context length.
    let encode = |special: bool| {
        let mut input = EncodeInput::new(PARAGRAPH);
        input.add_special_tokens = special;
        tokenizer
            .encode(input)
            .expect("the paragraph encodes")
            .token_ids
    };
    let (opening, body) = (encode(true), encode(false));
    let prompt = |context: u64| -> Vec<u32> {
        opening
            .iter()
            .chain(body.iter().cycle())
            .take(context as usize)
            .copied()
            .collect()
    };

    let mut report = Report {
        header: format!(
            "### Early prefill refusal: {label}\n\n\
             Greedy decoding of {new_tokens} tokens on one GPU with f32 KV history, the \
             checkpoint loaded with `early_prefill_refusal` off and then on. Each load warms and \
             measures a context of {fits} tokens three times, runs one of {long} tokens, attempts \
             one of {reserve} and one of {too_large}, and runs {fits} tokens again."
        ),
        free_memory: Vec::new(),
        runs: Vec::new(),
    };
    let _config_guard = ProductionConfigGuard;
    for on in [false, true] {
        set_production_runtime_config(on.then(|| RuntimeConfig {
            tuning: TuningPolicy {
                early_prefill_refusal: true,
                ..Default::default()
            },
            ..Default::default()
        }));
        let mut manifest = ingested.manifest.clone();
        manifest.generation = Some(magnetar_runtime::model::ModelGenerationDefaults {
            max_tokens: Some(new_tokens as u32),
            ..Default::default()
        });
        let fixture = production_model_fixture(
            manifest.clone(),
            tokenizer_metadata.clone(),
            Arc::clone(&tokenizer),
        )
        .expect("the production fixture builds");
        let component = crate::test_support::real_component_for_architecture_family(
            &manifest.architecture.family,
        );
        let single = Arc::new(magnetar_provider_cuda::CudaProvider::new());
        let provider: Arc<dyn Provider> = single.clone();
        let mut model = ProductionLoadedModel::load_with_component(
            fixture,
            ingested.payload_source.as_ref(),
            ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()),
            provider,
            Some(component),
        )
        .expect("the checkpoint loads");
        // What the driver has free, and what the refusal reads: the Provider
        // adds the idle memory of its own pool.
        let free_memory = |when: &str| {
            let mib = |bytes: Option<u64>| {
                bytes.map_or("unknown".to_string(), |bytes| {
                    format!("{} MiB", bytes >> 20)
                })
            };
            let driver = single
                .context()
                .and_then(|context| context.mem_get_info().ok())
                .map(|(free, _)| free as u64);
            let reported = single
                .devices()
                .first()
                .and_then(|device| single.free_memory_bytes(&device.metadata().id));
            format!(
                "option {}, {when}: {} free for the driver, {} reported by the Provider",
                arm(on),
                mib(driver),
                mib(reported)
            )
        };
        report.note_free_memory(free_memory("after the load"));

        report.push(run_once(
            &mut model,
            on,
            Role::Warmup,
            prompt(fits),
            WARMUP_TOKENS,
        ));
        for _ in 0..3 {
            report.push(run_once(
                &mut model,
                on,
                Role::Measured,
                prompt(fits),
                new_tokens,
            ));
        }
        report.note_free_memory(free_memory("after the measured runs"));
        report.push(run_once(
            &mut model,
            on,
            Role::Long,
            prompt(long),
            new_tokens,
        ));
        report.note_free_memory(free_memory("after the long context"));
        report.push(run_once(
            &mut model,
            on,
            Role::Reserve,
            prompt(reserve),
            new_tokens,
        ));
        report.note_free_memory(free_memory("after the context in the reserve"));
        report.push(run_once(
            &mut model,
            on,
            Role::TooLarge,
            prompt(too_large),
            new_tokens,
        ));
        report.note_free_memory(free_memory("after the too large context"));
        report.push(run_once(
            &mut model,
            on,
            Role::After,
            prompt(fits),
            new_tokens,
        ));
        let _ = model.unload();
        set_production_runtime_config(None);
    }

    report.write();
    eprintln!("{}", report.markdown());

    let refused = report
        .first(true, Role::TooLarge)
        .expect("the option-on arm attempted the too large context");
    let error = refused.error.as_deref().unwrap_or("");
    assert!(
        error.contains(REFUSAL)
            && error.contains("shortfall")
            && error.contains("dominated by the KV history"),
        "{label}: with the option, {too_large} tokens must be refused: {error:?}"
    );
    assert!(
        refused.seconds < REFUSAL_SECONDS,
        "{label}: the refusal took {:.2} s",
        refused.seconds
    );
    let unrefused = report
        .first(false, Role::TooLarge)
        .and_then(|run| run.error.as_deref());
    assert!(
        unrefused.is_some_and(|error| !error.contains(REFUSAL)),
        "{label}: without the option, {too_large} tokens must fail without a refusal: {unrefused:?}"
    );
    let reference = &report
        .first(false, Role::Measured)
        .expect("the option-off arm measured the fitting context")
        .tokens;
    for run in &report.runs {
        // Without the option the run after a real out-of-memory is only
        // recorded.
        let required = run.role == Role::Measured || (run.on && run.role == Role::After);
        let compared = required || (run.role == Role::After && run.error.is_none());
        assert!(
            !required || run.error.is_none(),
            "{label}: option {}, {} at {fits} tokens failed: {:?}",
            arm(run.on),
            run.role.as_str(),
            run.error
        );
        if compared {
            assert_eq!(
                &run.tokens,
                reference,
                "{label}: option {}, {}: other tokens at {fits}",
                arm(run.on),
                run.role.as_str()
            );
        }
    }
    let [without, with] = [false, true].map(|on| {
        let run = report
            .first(on, Role::Long)
            .expect("both arms ran the long context");
        assert!(
            run.error.is_none(),
            "{label}: option {}, {long} tokens must run: {:?}",
            arm(on),
            run.error
        );
        &run.tokens
    });
    assert_eq!(
        without, with,
        "{label}: the option changed the tokens at {long}"
    );
    let reserve_error = report
        .first(true, Role::Reserve)
        .expect("the option-on arm attempted the context in the reserve")
        .error
        .as_deref();
    assert!(
        reserve_error.is_none_or(|error| error.contains(REFUSAL)),
        "{label}: with the option, {reserve} tokens must run or be refused: {reserve_error:?}"
    );
    let (ttft, tpot) = report
        .ratios()
        .expect("both arms measured the fitting context three times");
    assert!(
        ttft < MAX_RATIO,
        "{label}: TTFT with the option is {ttft:.3} times that without"
    );
    assert!(
        tpot < MAX_RATIO,
        "{label}: TPOT with the option is {tpot:.3} times that without"
    );
}
