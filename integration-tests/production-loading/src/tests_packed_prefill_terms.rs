//! What two bfloat16 terms of each operand give, instead of three, on a long
//! prompt's matmuls against packed weights
//! (`magnetar_provider_cuda::kernels::set_packed_prefill_two_terms`), run by
//! `.github/workflows/turboquant-kv-gains.yml` with its `packed_terms` input.
//!
//! One real GGUF checkpoint is loaded once on one GPU. For each context
//! length, both settings are warmed, then measured in turn three times: TTFT,
//! the greedy tokens, and the first step's logits against the three-term
//! ones. With `MAGNETAR_CUDA_NODE_EVENTS=1` the same prompts run once per
//! setting for the Device time of each Kernel instead, and nothing else is
//! reported: the events add to the times.
//!
//! This is a measurement. It asserts only that every run generates and that
//! the setting reached the Kernels.

use crate::tests_turboquant_kv_gains::{PARAGRAPH, env_or};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_provider_cuda::kernels::set_packed_prefill_two_terms;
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
}

fn setting(two_terms: bool) -> &'static str {
    if two_terms { "two" } else { "three" }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The largest logit and how far the second one is below it.
fn top(logits: &[f32]) -> (usize, f32) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    (order[0], logits[order[0]] - logits[order[1]])
}

fn generate(model: &mut ProductionLoadedModel, prompt: &[u32], new_tokens: usize) -> Run {
    let mut first_logits: Vec<f32> = Vec::new();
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
            },
        )
        .unwrap_or_else(|error| panic!("{} prompt tokens generate: {error}", prompt.len()));
    Run {
        ttft_ms,
        tokens: outcome.result.output.generated_token_ids,
        first_logits,
    }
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
        .map(|value| value.trim().parse().expect("a context length"))
        .collect();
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
    let mut differs = false;
    for context in contexts {
        let prompt: Vec<u32> = opening
            .iter()
            .chain(body.iter().cycle())
            .take(context)
            .copied()
            .collect();
        for two_terms in [false, true] {
            set_packed_prefill_two_terms(Some(two_terms));
            generate(&mut model, &prompt, 2);
        }
        if profile {
            let executor = cuda.executor().expect("an available Device has one");
            for two_terms in [false, true] {
                set_packed_prefill_two_terms(Some(two_terms));
                executor.reset_kernel_timings();
                // One token: the prefill alone.
                let run = generate(&mut model, &prompt, 1);
                let _ = writeln!(
                    report,
                    "### {label}, {context} tokens, {} terms, by Kernel\n\nTTFT with the events: \
                     {:.0} ms.\n\n| Kernel | Dispatches | Seconds |\n|---|---|---|",
                    setting(two_terms),
                    run.ttft_ms
                );
                for (name, count, seconds) in executor.kernel_timings().iter().take(24) {
                    let _ = writeln!(report, "| {name} | {count} | {seconds:.3} |");
                }
                report.push('\n');
            }
            continue;
        }
        let mut runs: [Vec<Run>; 2] = [Vec::new(), Vec::new()];
        for _ in 0..ROUNDS {
            for two_terms in [false, true] {
                set_packed_prefill_two_terms(Some(two_terms));
                let run = generate(&mut model, &prompt, new_tokens);
                eprintln!(
                    "[packed terms] {context} tokens, {} terms: TTFT {:.1} ms",
                    setting(two_terms),
                    run.ttft_ms
                );
                runs[usize::from(two_terms)].push(run);
            }
        }
        let [three, two] = &runs;
        let difference = three[0]
            .first_logits
            .iter()
            .zip(&two[0].first_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        differs |= difference > 0.0;
        let agreeing = three[0]
            .tokens
            .iter()
            .zip(&two[0].tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let ((first, margin), (other, _)) =
            (top(&three[0].first_logits), top(&two[0].first_logits));
        let ttft = |runs: &[Run]| median(runs.iter().map(|run| run.ttft_ms).collect());
        let (slow, fast) = (ttft(three), ttft(two));
        let _ = writeln!(
            report,
            "### {label}, {context} tokens\n\n\
             - TTFT, medians of {ROUNDS}: {slow:.1} ms with three terms, {fast:.1} ms with two \
             ({:.2} times faster)\n\
             - leading tokens that agree: {agreeing} of {}\n\
             - first step: largest logit difference {difference:.3e}; the top token is {first} \
             with three terms, {margin:.3} above the next, and {other} with two\n",
            slow / fast,
            three[0].tokens.len()
        );
    }
    set_packed_prefill_two_terms(None);
    let _ = model.unload();
    eprintln!("{report}");
    if let Some(path) = std::env::var_os("MAGNETAR_KV_GAINS_REPORT") {
        std::fs::write(path, &report).expect("the report writes");
    }
    assert!(
        profile || differs,
        "both settings give the same logits: the setting did not reach the Kernels"
    );
}
