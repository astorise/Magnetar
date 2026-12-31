//! Tests of the production prefix-reuse and speculation path. They run on the
//! real Qwen Component fixture over Reference CPU, as the step-API tests do.

use super::super::production::*;
use super::super::session_steps::greedy_token_from_logits;
use super::super::tests::*;
use super::*;
use crate::prefix_cache::lookup_model::{IndexedPrefix, LookupCost, TrieIndex};
use crate::prefix_cache::{PREFIX_FINGERPRINT_VERSION, PrefixCacheCompatibility};
use crate::sampling_plan::{FallbackPolicy, ProviderSamplingCapability, REFERENCE_PROCESSORS};
use crate::speculative_generation::SpeculationSettings;
use crate::tokenizer::{FixtureTokenizer, SpecialToken, SpecialTokenKind, Tokenizer};
use crate::{AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision};
use std::hint::black_box;
use std::ops::ControlFlow;
use std::sync::atomic::Ordering;
use std::time::Instant;

const SCOPE: &str = "tenant-a";

fn loaded_model() -> ProductionLoadedModel {
    loaded_model_over(production_shaped_canonical_fixture())
}

fn loaded_model_over(
    source: (E2eFixture, ProductionIntegrationPayloadSource),
) -> ProductionLoadedModel {
    loaded_model_on(source, Arc::new(ReferenceCpuProvider::new()))
}

fn loaded_model_on(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
    provider: Arc<dyn Provider>,
) -> ProductionLoadedModel {
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        provider,
        Some(digest),
    )
    .expect("production loading succeeds")
}

fn loaded_legacy_model() -> ProductionLoadedModel {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let digest = register_inference_component_artifact(
        QWEN_1_20_COMPONENT_BYTES.to_vec(),
        QWEN_1_20_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default()
            .trust_digest(&ComponentDigest::sha256(QWEN_1_20_COMPONENT_BYTES).value),
    )
    .expect("the retained 1.20 component registers")
    .digest;
    ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("the old Component still loads for ordinary generation")
}

fn wide_head_config() -> FirstNativeModelConfig {
    let architecture = first_native_architecture_metadata(64, 2, 2, 2, 32, 64, 258, 32);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    config
}

/// The model with `precision` requested for its KV stores (model-level, as
/// the step API resolves it).
fn kv_precision_model(precision: KvStorePrecision, wide_heads: bool) -> ProductionLoadedModel {
    let mut model = if wide_heads {
        loaded_model_over(production_shaped_fixture(wide_head_config()))
    } else {
        loaded_model()
    };
    model.request_kv_precisions(KvPrecisions::uniform(precision));
    model
}

/// Releases a request prepared but not run, closing its inference session.
fn release(model: &mut ProductionLoadedModel, prepared: PreparedResidentProductionGeneration) {
    let _ = model.cleanup_failed_request(
        &prepared.session,
        Some(&prepared.generation_request),
        InferenceApiError::Unsupported {
            reason: "test cleanup".into(),
        },
    );
}

/// The prompt's token ids, encoded as the request path encodes them.
fn prompt_tokens(model: &mut ProductionLoadedModel, prompt: &str) -> Vec<TokenId> {
    let prepared = model
        .prepare_generation(
            ProductionGenerationRequest {
                prompt: PromptInput::PlainText(prompt.into()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(1),
                max_generation_millis: None,
            },
            None,
        )
        .expect("prepares");
    let tokens = prepared.generation_request.input_token_ids.clone();
    release(model, prepared);
    tokens
}

fn request(
    tokens: &[TokenId],
    parameters: GenerationParameters,
    max_new: usize,
) -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::TokenIds(tokens.to_vec()),
        parameters,
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(max_new),
        max_generation_millis: None,
    }
}

/// The generation loop's greedy tokens: the reference every setting must match.
fn baseline(model: &mut ProductionLoadedModel, tokens: &[TokenId], max_new: usize) -> Vec<TokenId> {
    model
        .generate(
            request(tokens, GenerationParameters::greedy(), max_new),
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids
}

/// Generates with `parameters` through the production entry point.
fn generate_with(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    parameters: GenerationParameters,
    max_new: usize,
) -> FirstNativeFixtureGeneration {
    model
        .generate(request(tokens, parameters, max_new), None)
        .expect("generation succeeds")
}

/// Drafts after one repeated token, where a request drafts after three by
/// default: the fixture's short answers repeat no longer run, and these tests
/// are about passes with drafts. The default source has a test of its own,
/// `the_default_source_gives_the_loops_tokens`.
fn speculative(k: usize) -> SpeculationSettings {
    SpeculationSettings {
        enabled: true,
        max_draft_tokens: k,
        source: DraftSourceKind::NGram { max_ngram: 1 },
        ..SpeculationSettings::default()
    }
}

fn adapter(nibble: char) -> AdapterSetId {
    let digest = AdapterDigest::parse(format!("sha256:{}", nibble.to_string().repeat(64)))
        .expect("digest is valid");
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("name is valid"),
        AdapterRevision::new("r1").expect("revision is valid"),
        digest,
    )])
}

// -- Parameter validation and refusals (no model needed) ---------------------

#[test]
fn defaults_leave_both_settings_off() {
    let parameters = GenerationParameters::default();
    assert!(!parameters.speculation.enabled);
    assert_eq!(parameters.prefix_scope, None);
    assert_eq!(parameters.adapter_set, None);
    assert!(!parameters.uses_step_path());
    assert!(GenerationParameters::greedy().validate().is_ok());
}

#[test]
fn speculation_is_accepted_for_sampled_selection() {
    // The default parameters sample (temperature 1, sampling enabled).
    let sampled = GenerationParameters::default().with_speculation(speculative(4));
    assert!(sampled.validate().is_ok());
    assert!(
        GenerationParameters::greedy()
            .with_speculation(speculative(4))
            .validate()
            .is_ok()
    );
}

#[test]
fn prefix_scope_must_be_a_bounded_non_empty_key() {
    assert!(
        GenerationParameters::greedy()
            .with_prefix_scope("")
            .validate()
            .is_err()
    );
    let long = "s".repeat(MAX_PREFIX_SCOPE_BYTES + 1);
    assert!(
        GenerationParameters::greedy()
            .with_prefix_scope(long)
            .validate()
            .is_err()
    );
    assert!(
        GenerationParameters::greedy()
            .with_prefix_scope(SCOPE)
            .validate()
            .is_ok()
    );
}

#[test]
fn the_step_path_refuses_settings_it_does_not_implement() {
    let greedy = GenerationParameters::greedy().with_prefix_scope(SCOPE);
    assert_eq!(step_path_refusal(&greedy), None);
    // Sampling, token filters and penalties select through the request's
    // selector, as in the generation loop.
    let sampled = GenerationParameters::default().with_prefix_scope(SCOPE);
    assert_eq!(step_path_refusal(&sampled), None);
    let filtered = GenerationParameters {
        banned_token_ids: vec![3],
        repetition_penalty: Some(1.1),
        ..greedy.clone()
    };
    assert_eq!(step_path_refusal(&filtered), None);
    let precision = greedy
        .clone()
        .with_kv_precisions(KvPrecisions::uniform(KvStorePrecision::Bf16));
    assert!(step_path_refusal(&precision).is_some_and(|reason| reason.contains("KV precision")));
    // An adapter set is served: its identity is part of the fingerprint, and it
    // changes no computation the step path runs that the loop does not also run.
    let with_adapter = greedy.with_adapter_set(adapter('a'));
    assert_eq!(step_path_refusal(&with_adapter), None);
}

#[test]
fn sharing_keys_separate_scopes_and_adapter_sets() {
    let base = sharing_key(SCOPE, None);
    assert_eq!(base, sharing_key(SCOPE, Some(&AdapterSetId::empty())));
    assert_ne!(base, sharing_key("tenant-b", None));
    assert_ne!(base, sharing_key(SCOPE, Some(&adapter('a'))));
    assert_ne!(
        sharing_key(SCOPE, Some(&adapter('a'))),
        sharing_key(SCOPE, Some(&adapter('b')))
    );
    // Length-prefixed: a scope cannot be confused with a scope plus adapter text.
    assert_ne!(
        sharing_key("a", None),
        sharing_key("a|adapter-set:none", None)
    );
}

// -- Greedy identity across settings and KV precisions -----------------------

/// Prompts: one that the n-gram source drafts on, one that it does not.
const PROMPTS: [&str; 2] = ["abababab", "abcdefgh"];

#[test]
fn greedy_tokens_are_identical_with_and_without_reuse_and_speculation_on_f32() {
    let mut model = loaded_model();
    for text in PROMPTS {
        let tokens = prompt_tokens(&mut model, text);
        let expected = baseline(&mut model, &tokens, 6);
        assert_eq!(expected.len(), 6, "{text}: reference stopped early");
        for k in [1, 2, 4] {
            let run = generate_with(
                &mut model,
                &tokens,
                GenerationParameters::greedy().with_speculation(speculative(k)),
                6,
            );
            assert_eq!(
                run.result.output.generated_token_ids, expected,
                "{text}: k={k}"
            );
        }
        let run = generate_with(
            &mut model,
            &tokens,
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            6,
        );
        assert_eq!(
            run.result.output.generated_token_ids, expected,
            "{text}: scope, no prefix"
        );
    }
    // The repeating prompt gave the n-gram source drafts, so the identity above
    // covers accepted and rejected drafts on the production path.
    let tokens = prompt_tokens(&mut model, "abababab");
    let run = generate_with(
        &mut model,
        &tokens,
        GenerationParameters::greedy().with_speculation(speculative(4)),
        6,
    );
    let stats = run
        .result
        .output
        .usage
        .speculation
        .expect("speculation stats are reported");
    assert!(
        stats.drafted_tokens > 0,
        "no drafts were proposed: {stats:?}"
    );
    assert_eq!(stats.generated_tokens, 6);
}

/// Under bf16 and q8_0 KV stores the step path does not speculate (verification
/// is f32-only), so the tokens are the loop's and no drafts are proposed.
#[test]
fn greedy_tokens_are_identical_under_bf16_and_q8_0_kv() {
    for (precision, wide_heads) in [
        (KvStorePrecision::Bf16, false),
        (KvStorePrecision::Q8_0, true),
    ] {
        let mut model = kv_precision_model(precision, wide_heads);
        let tokens = prompt_tokens(&mut model, "abababab");
        let expected = baseline(&mut model, &tokens, 6);
        assert_eq!(expected.len(), 6, "{precision:?}: reference stopped early");
        let speculated = generate_with(
            &mut model,
            &tokens,
            GenerationParameters::greedy().with_speculation(speculative(4)),
            6,
        );
        assert_eq!(
            speculated.result.output.generated_token_ids, expected,
            "{precision:?}: speculation enabled"
        );
        // The target-only fallback reports no speculation stats at all.
        let drafted = speculated
            .result
            .output
            .usage
            .speculation
            .map_or(0, |stats| stats.drafted_tokens);
        assert_eq!(drafted, 0, "{precision:?}: quantized stores must not draft");
        assert!(
            speculated
                .result
                .output
                .diagnostics
                .iter()
                .any(|diagnostic| {
                    diagnostic.kind == GenerationDiagnosticKind::SpeculationUnsupported
                        && diagnostic.message.contains("f32 KV stores")
                }),
            "{precision:?}: the target-only fallback is reported"
        );
        // A registered prefix under a quantized store is a safe miss: the copy
        // covers f32 rows only, so the whole prompt prefills, to the same tokens.
        model
            .register_prefix(SCOPE, None, &tokens[..tokens.len() - 2])
            .expect("prefix registers");
        let scoped = generate_with(
            &mut model,
            &tokens,
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            6,
        );
        assert_eq!(
            scoped.result.output.generated_token_ids, expected,
            "{precision:?}: prefix scope enabled"
        );
        assert_eq!(
            model.prefix_reuse_hits(),
            0,
            "{precision:?}: no reuse under quantized KV"
        );
        assert_eq!(
            model.prefix_reuse_misses(),
            1,
            "{precision:?}: the lookup was a miss"
        );
        model.clear_registered_prefixes().expect("clears");
    }
}

#[test]
fn streaming_with_reuse_and_speculation_delivers_the_loop_tokens() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    let expected = baseline(&mut model, &tokens, 6);
    let mut streamed = Vec::new();
    let mut finished = None;
    let generation = model
        .generate_streaming(
            request(
                &tokens,
                GenerationParameters::greedy().with_speculation(speculative(4)),
                6,
            ),
            None,
            &mut |event| {
                match event {
                    GenerationStreamEvent::Token { token_id, .. } => streamed.push(token_id),
                    GenerationStreamEvent::Finished { finish_reason, .. } => {
                        finished = Some(finish_reason)
                    }
                }
                ControlFlow::Continue(())
            },
        )
        .expect("streaming generation succeeds");
    assert_eq!(streamed, expected);
    assert_eq!(finished, Some(FinishReason::MaxNewTokens));
    assert_eq!(generation.result.output.generated_token_ids, expected);
}

// -- Sampled identity ----------------------------------------------------------

/// Seeds of the sampled runs.
const SEEDS: [u64; 3] = [1, 42, 7777];

/// Tokens per sampled run: enough for several passes and rejections.
const SAMPLED_TOKENS: usize = 16;

/// Sampled parameters under `seed`.
fn sampled(seed: u64) -> GenerationParameters {
    GenerationParameters {
        temperature: 0.8,
        seed: Some(seed),
        ..GenerationParameters::default()
    }
}

/// Another token than `token`, inside the vocabulary.
fn other_token(token: TokenId) -> TokenId {
    if token == 0 { 1 } else { token - 1 }
}

/// What the drafts of [`run_flawed`] did over one or more runs.
#[derive(Default)]
struct DraftCounts {
    accepted: u64,
    rejected: u64,
}

/// Speculates under `parameters` with drafts taken from `expected`, every
/// third one wrong, so passes accept some drafts and reject others.
fn run_flawed(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    parameters: &GenerationParameters,
    expected: &[TokenId],
    counts: &mut DraftCounts,
) -> Vec<TokenId> {
    let prompt_len = tokens.len();
    let mut propose = |history: &[TokenId], k: usize| {
        (history.len() - prompt_len..expected.len())
            .take(k)
            .map(|index| {
                if index % 3 == 2 {
                    other_token(expected[index])
                } else {
                    expected[index]
                }
            })
            .collect::<Vec<_>>()
    };
    let run = model
        .generate_tokens_by_steps(
            tokens,
            parameters,
            expected.len(),
            None,
            &speculative(4),
            EosStop {
                ids: &[],
                output: EosOutputPolicy::Exclude,
            },
            &mut propose,
            &mut |_| false,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("speculative generation runs");
    let stats = run.speculation.expect("stats");
    counts.accepted += stats.accepted_tokens;
    counts.rejected += stats.drafted_tokens - stats.accepted_tokens;
    run.tokens
}

/// The tokens of the generation loop under `parameters`, checked against
/// speculation with the request's own n-gram drafts and with flawed drafts.
///
/// The runs are long and reject drafts early, so their tail also checks that a
/// pass consumes the random stream once per emitted token: a draw taken from a
/// rejected row would shift every later token.
fn assert_speculation_matches_the_loop(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    parameters: &GenerationParameters,
    counts: &mut DraftCounts,
    label: &str,
) -> Vec<TokenId> {
    let expected = generate_with(model, tokens, parameters.clone(), SAMPLED_TOKENS)
        .result
        .output
        .generated_token_ids;
    assert_eq!(
        expected.len(),
        SAMPLED_TOKENS,
        "{label}: the loop stopped early"
    );
    for k in [1, 4] {
        let run = generate_with(
            model,
            tokens,
            parameters.clone().with_speculation(speculative(k)),
            SAMPLED_TOKENS,
        );
        assert_eq!(
            run.result.output.generated_token_ids, expected,
            "{label}: n-gram drafts, k={k}"
        );
    }
    let flawed = run_flawed(model, tokens, parameters, &expected, counts);
    assert_eq!(flawed, expected, "{label}: flawed drafts");
    expected
}

#[test]
fn sampled_tokens_are_identical_with_speculation() {
    let mut model = loaded_model();
    for text in PROMPTS {
        let tokens = prompt_tokens(&mut model, text);
        let greedy = baseline(&mut model, &tokens, SAMPLED_TOKENS);
        let mut counts = DraftCounts::default();
        for seed in SEEDS {
            let plain = sampled(seed);
            let truncated = GenerationParameters {
                temperature: 1.0,
                top_k: Some(12),
                top_p: Some(0.95),
                ..plain.clone()
            };
            for (name, parameters) in [("temperature", plain), ("top-k and top-p", truncated)] {
                let label = format!("{text}: seed {seed}, {name}");
                let expected = assert_speculation_matches_the_loop(
                    &mut model,
                    &tokens,
                    &parameters,
                    &mut counts,
                    &label,
                );
                assert_ne!(expected, greedy, "{label}: the run really sampled");
            }
        }
        assert!(counts.accepted > 0, "{text}: no draft was accepted");
        assert!(counts.rejected > 0, "{text}: no draft was rejected");
    }
}

/// A model whose replayed steps select their token, or the candidates it is
/// drawn from, where their logits are.
fn model_selecting_on_its_device() -> (ProductionLoadedModel, Arc<ReplayingExecutor>) {
    let executor = Arc::new(ReplayingExecutor::new());
    executor.follow_storage.store(true, Ordering::Relaxed);
    executor.select_greedy.store(true, Ordering::SeqCst);
    let provider = ReplayingProvider {
        inner: ReferenceCpuProvider::new(),
        executor: executor.clone(),
    };
    let model = loaded_model_on(production_shaped_canonical_fixture(), Arc::new(provider));
    (model, executor)
}

#[test]
fn penalties_filters_and_processors_are_identical_with_speculation() {
    let on_the_host = compare_penalties_filters_and_processors(&mut loaded_model());
    let (mut model, _) = model_selecting_on_its_device();
    let on_the_device = compare_penalties_filters_and_processors(&mut model);
    assert_eq!(on_the_device, on_the_host);
    let stats = model.device_selection_stats();
    assert!(stats.settled_greedy_columns > 0, "{stats:?}");
    assert!(stats.settled_candidate_selections > 0, "{stats:?}");
}

/// The answers of `model`, each checked to be the same with speculation.
fn compare_penalties_filters_and_processors(
    model: &mut ProductionLoadedModel,
) -> Vec<Vec<TokenId>> {
    let mut answers = Vec::new();
    let tokens = prompt_tokens(model, "abababab");
    for base in [GenerationParameters::greedy(), sampled(42), sampled(7777)] {
        let unfiltered = generate_with(model, &tokens, base.clone(), SAMPLED_TOKENS)
            .result
            .output
            .generated_token_ids;
        let penalised = GenerationParameters {
            repetition_penalty: Some(1.8),
            frequency_penalty: Some(0.3),
            presence_penalty: Some(0.3),
            ..base.clone()
        };
        let banned = GenerationParameters {
            banned_token_ids: unfiltered[..3].to_vec(),
            ..base.clone()
        };
        let allowed = GenerationParameters {
            allowed_token_ids: Some((97..123).collect()),
            ..base.clone()
        };
        let processed = GenerationParameters {
            logits_processors: vec![crate::generation::LogitsProcessorReference {
                id: "custom-processor".into(),
                policy_controlled: false,
            }],
            ..base.clone()
        };
        let mut counts = DraftCounts::default();
        for (name, parameters, changes_tokens) in [
            ("penalties", penalised, true),
            ("banned tokens", banned, true),
            ("allow list", allowed, true),
            // A custom processor changes no score.
            ("logits processor", processed, false),
        ] {
            let label = format!("{name}, seed {:?}", parameters.seed);
            let expected = assert_speculation_matches_the_loop(
                model,
                &tokens,
                &parameters,
                &mut counts,
                &label,
            );
            assert_eq!(expected != unfiltered, changes_tokens, "{label}");
            answers.push(expected);
        }
        assert!(
            counts.accepted > 0,
            "{:?}: no draft was accepted",
            base.seed
        );
        assert!(
            counts.rejected > 0,
            "{:?}: no draft was rejected",
            base.seed
        );
    }
    answers
}

#[test]
fn planned_sampling_is_identical_with_speculation() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    // A Device that runs the whole plan, and one without the stochastic draw,
    // which takes the Reference path.
    for stochastic in [true, false] {
        let mut counts = DraftCounts::default();
        for seed in SEEDS {
            let parameters = GenerationParameters {
                top_k: Some(12),
                top_p: Some(0.95),
                repetition_penalty: Some(1.1),
                device_sampling: Some(crate::generation::DeviceSamplingSettings {
                    capability: ProviderSamplingCapability::new(REFERENCE_PROCESSORS, stochastic),
                    fallback: FallbackPolicy::AllowReference,
                }),
                ..sampled(seed)
            };
            assert_speculation_matches_the_loop(
                &mut model,
                &tokens,
                &parameters,
                &mut counts,
                &format!("planned, device draw {stochastic}, seed {seed}"),
            );
        }
        assert!(counts.accepted > 0 && counts.rejected > 0, "{stochastic}");
    }
}

#[test]
fn sampled_tokens_are_identical_over_a_registered_prefix() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abababab");
    model
        .register_prefix(SCOPE, None, &full[..full.len() - 3])
        .expect("prefix registers");
    let mut hits = 0;
    for seed in SEEDS {
        let parameters = GenerationParameters {
            repetition_penalty: Some(1.2),
            ..sampled(seed)
        };
        let expected = generate_with(&mut model, &full, parameters.clone(), SAMPLED_TOKENS)
            .result
            .output
            .generated_token_ids;
        let scoped = parameters.with_prefix_scope(SCOPE);
        for (name, parameters) in [
            ("reuse", scoped.clone()),
            (
                "reuse with speculation",
                scoped.with_speculation(speculative(4)),
            ),
        ] {
            let run = generate_with(&mut model, &full, parameters, SAMPLED_TOKENS);
            assert_eq!(
                run.result.output.generated_token_ids, expected,
                "seed {seed}: {name}"
            );
            hits += 1;
            assert_eq!(model.prefix_reuse_hits(), hits, "seed {seed}: {name}");
        }
    }
}

#[test]
fn a_sampled_run_that_stops_inside_a_batch_returns_the_loops_tokens() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let parameters = sampled(42);
    let expected = generate_with(&mut model, &tokens, parameters.clone(), 6)
        .result
        .output
        .generated_token_ids;
    let stop = expected[3];
    assert!(!expected[..3].contains(&stop), "{expected:?}");
    let eos = eos_policy(EosMode::Stop, EosOutputPolicy::Exclude, stop);
    let looped = model
        .generate(request_with_eos(&tokens, parameters.clone(), eos, 6), None)
        .expect("the loop runs")
        .result
        .output
        .generated_token_ids;
    assert_eq!(looped, expected[..3]);
    // Correct drafts: the first pass accepts the whole batch, past the stop.
    let prompt_len = tokens.len();
    let mut correct = |history: &[TokenId], k: usize| {
        expected[history.len() - prompt_len..]
            .iter()
            .take(k)
            .copied()
            .collect::<Vec<_>>()
    };
    let run = model
        .generate_tokens_by_steps(
            &tokens,
            &parameters,
            6,
            None,
            &speculative(4),
            EosStop {
                ids: &[stop],
                output: EosOutputPolicy::Exclude,
            },
            &mut correct,
            &mut |_| false,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("speculative generation runs");
    assert_eq!(run.tokens, looped);
    assert_eq!(run.finish_reason, FinishReason::EosToken);
}

// -- Prefix reuse -------------------------------------------------------------

#[test]
fn a_registered_shared_prefix_is_reused_and_counted() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("prefix registers");
    assert_eq!(model.registered_prefix_count(), 1);
    assert_eq!(model.prefix_reuse_hits(), 0);

    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(
        run.result.output.generated_token_ids, expected,
        "reused tokens"
    );
    assert_eq!(
        model.prefix_reuse_hits(),
        1,
        "the suffix ran over the prefix rows"
    );
    assert_eq!(model.prefix_reuse_misses(), 0);

    // The registration is still usable by a second request.
    let again = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(again.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 2);
}

#[test]
fn reuse_with_speculation_matches_the_loop_and_counts_the_hit() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abababab");
    let expected = baseline(&mut model, &full, 6);
    model
        .register_prefix(SCOPE, None, &full[..full.len() - 3])
        .expect("prefix registers");
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy()
            .with_prefix_scope(SCOPE)
            .with_speculation(speculative(4)),
        6,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 1);
}

#[test]
fn a_prefix_is_never_shared_across_scopes_or_adapter_sets() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 3);
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("prefix registers");

    // Another scope: a safe miss, with the whole prompt prefilled.
    let other_scope = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope("tenant-b"),
        3,
    );
    assert_eq!(other_scope.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 1);

    // The same scope under a different adapter identity is also a miss: the
    // base-model registration is not shared with a request under adapter 'a'.
    let adapted_expected = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_adapter_set(adapter('a')),
        3,
    )
    .result
    .output
    .generated_token_ids;
    let under_a = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy()
            .with_prefix_scope(SCOPE)
            .with_adapter_set(adapter('a')),
        3,
    );
    assert_eq!(under_a.result.output.generated_token_ids, adapted_expected);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 2);
}

#[test]
fn a_registered_prefix_that_is_not_the_prompts_prefix_is_not_reused() {
    let mut model = loaded_model();
    let registered = prompt_tokens(&mut model, "abcdefgh");
    model
        .register_prefix(SCOPE, None, &registered[..registered.len() - 2])
        .expect("prefix registers");
    let other = prompt_tokens(&mut model, "hey you");
    let expected = baseline(&mut model, &other, 3);
    let run = generate_with(
        &mut model,
        &other,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        3,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(
        model.prefix_reuse_hits(),
        0,
        "a different prompt must not reuse the prefix"
    );
    assert_eq!(model.prefix_reuse_misses(), 1);
}

#[test]
fn a_prefix_registered_under_an_adapter_set_is_reused_and_matches_generate() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let set = adapter('a');
    let expected = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_adapter_set(set.clone()),
        4,
    )
    .result
    .output
    .generated_token_ids;
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, Some(&set), &full[..boundary])
        .expect("prefix registers under the adapter set");

    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy()
            .with_prefix_scope(SCOPE)
            .with_adapter_set(set.clone()),
        4,
    );
    assert_eq!(
        run.result.output.generated_token_ids, expected,
        "the reused step path equals generate() under the same adapter set"
    );
    assert_eq!(model.prefix_reuse_hits(), 1);
    assert_eq!(model.prefix_reuse_misses(), 0);
    assert_eq!(model.prefix_reuse_false_matches(), 0);
}

#[test]
fn a_different_adapter_set_or_none_against_some_is_a_counted_false_match() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let boundary = full.len() - 2;
    let base = baseline(&mut model, &full, 3);
    let under_a = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_adapter_set(adapter('a')),
        3,
    )
    .result
    .output
    .generated_token_ids;
    let under_b = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_adapter_set(adapter('b')),
        3,
    )
    .result
    .output
    .generated_token_ids;
    let scoped = |nibble: Option<char>| {
        let parameters = GenerationParameters::greedy().with_prefix_scope(SCOPE);
        match nibble {
            Some(nibble) => parameters.with_adapter_set(adapter(nibble)),
            None => parameters,
        }
    };

    // Registered under no adapter set, requested under 'a': some against none.
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("base prefix registers");
    let run = generate_with(&mut model, &full, scoped(Some('a')), 3);
    assert_eq!(run.result.output.generated_token_ids, under_a);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 1);
    assert_eq!(model.prefix_reuse_false_matches(), 1);

    // Registered under 'a', requested under no set: none against some.
    model.clear_registered_prefixes().expect("clears");
    model
        .register_prefix(SCOPE, Some(&adapter('a')), &full[..boundary])
        .expect("adapter prefix registers");
    let run = generate_with(&mut model, &full, scoped(None), 3);
    assert_eq!(run.result.output.generated_token_ids, base);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 2);
    assert_eq!(model.prefix_reuse_false_matches(), 2);

    // Registered under 'a', requested under 'b': a different set.
    let run = generate_with(&mut model, &full, scoped(Some('b')), 3);
    assert_eq!(run.result.output.generated_token_ids, under_b);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 3);
    assert_eq!(model.prefix_reuse_false_matches(), 3);

    // The registration under 'a' still serves its own set.
    let run = generate_with(&mut model, &full, scoped(Some('a')), 3);
    assert_eq!(run.result.output.generated_token_ids, under_a);
    assert_eq!(model.prefix_reuse_hits(), 1);
    assert_eq!(model.prefix_reuse_false_matches(), 3);
}

#[test]
fn the_step_path_serves_an_adapter_set_and_keeps_its_kv_identity() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_adapter_set(adapter('a')),
        2,
    )
    .result
    .output
    .generated_token_ids;
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy()
            .with_prefix_scope(SCOPE)
            .with_adapter_set(adapter('a')),
        2,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);

    // The plain loop computes its K/V under the request's adapter set.
    let prepared = model
        .prepare_generation(
            request(
                &full,
                GenerationParameters::greedy().with_adapter_set(adapter('a')),
                2,
            ),
            None,
        )
        .expect("prepares");
    assert_eq!(
        model
            .execution_engine
            .kv_compatibility(&prepared.generation_request)
            .adapter,
        Some(adapter('a'))
    );
    let base = model
        .prepare_generation(request(&full, GenerationParameters::greedy(), 2), None)
        .expect("prepares");
    assert_eq!(
        model
            .execution_engine
            .kv_compatibility(&base.generation_request)
            .adapter,
        None
    );
    release(&mut model, prepared);
    release(&mut model, base);
}

#[test]
fn the_registered_prefix_store_is_bounded_and_clearable() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let filler = full[0];
    for length in 1..=MAX_REGISTERED_PREFIXES + 1 {
        let prefix = vec![filler; length];
        model
            .register_prefix(SCOPE, None, &prefix)
            .expect("prefix registers");
    }
    assert_eq!(model.registered_prefix_count(), MAX_REGISTERED_PREFIXES);
    model.clear_registered_prefixes().expect("clears");
    assert_eq!(model.registered_prefix_count(), 0);
}

#[test]
fn the_recurrence_check_reads_the_prefill_graphs_of_a_real_model() {
    // The recurrence check depends on the prefill graph cache key. This makes
    // the dependency explicit: after a prefill, the cache holds the prompt's
    // graphs under its length, and the fixture is not recurrent.
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 2)
        .expect("session begins");
    model.step_prefill(&mut session).expect("prefill");
    let graph_length = model.graph_cache.prefill_graph_length(tokens.len() as u64);
    assert!(
        model.graph_cache.get(graph_length).is_some(),
        "the whole-prompt prefill graphs are cached under the bucketed length"
    );
    assert!(!model.prompt_graphs_recurrent(tokens.len()));
    model.step_cancel(&mut session).expect("cancel");
}

// -- Speculation: accepted and rejected drafts --------------------------------

/// Runs speculation with `propose` over the loop's `expected` tokens.
fn speculate_with(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    max_new: usize,
    propose: &mut DraftProposer<'_>,
) -> StepGeneration {
    model
        .generate_tokens_by_steps(
            tokens,
            &GenerationParameters::greedy(),
            max_new,
            None,
            &speculative(4),
            EosStop {
                ids: &[],
                output: EosOutputPolicy::Exclude,
            },
            propose,
            &mut |_| false,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("speculative generation runs")
}

#[test]
fn speculation_accepts_correct_drafts_and_rejects_wrong_ones() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, 6);
    assert_eq!(expected.len(), 6, "reference stopped early");

    // Correct drafts: the loop's own next tokens, so every draft is accepted.
    let correct = expected.clone();
    let prompt_len = tokens.len();
    let mut right = |history: &[TokenId], k: usize| {
        let emitted = history.len() - prompt_len;
        correct[emitted..]
            .iter()
            .take(k)
            .copied()
            .collect::<Vec<_>>()
    };
    let accepted = speculate_with(&mut model, &tokens, 6, &mut right);
    assert_eq!(
        accepted.tokens, expected,
        "all-accepted run is the loop's tokens"
    );
    let stats = accepted.speculation.expect("stats");
    assert!(stats.drafted_tokens > 0, "{stats:?}");
    assert_eq!(stats.accepted_tokens, stats.drafted_tokens, "{stats:?}");
    assert!(
        model
            .graph_cache
            .entries
            .lock()
            .unwrap()
            .iter()
            .any(|(key, _)| {
                matches!(
                    key,
                    ComponentGraphCacheKey::Extend(sequence_length) if *sequence_length > 1
                )
            }),
        "the production verify pass really built and cached a multi-row extend graph"
    );

    // Wrong drafts: one above the loop's next token, so every draft is rejected
    // and the target's own correction is emitted instead.
    let wrong_truth = expected.clone();
    let mut wrong = |history: &[TokenId], k: usize| {
        let emitted = history.len() - prompt_len;
        wrong_truth[emitted..]
            .iter()
            .take(k)
            .map(|token| token.wrapping_add(1))
            .collect::<Vec<_>>()
    };
    let rejected = speculate_with(&mut model, &tokens, 6, &mut wrong);
    assert_eq!(
        rejected.tokens, expected,
        "all-rejected run is the loop's tokens"
    );
    let stats = rejected.speculation.expect("stats");
    assert!(stats.drafted_tokens > 0, "{stats:?}");
    assert_eq!(stats.accepted_tokens, 0, "{stats:?}");
}

/// The default source drafts after three repeated tokens. A request that may
/// only give two tokens soon repeats as many.
#[test]
fn the_default_source_gives_the_loops_tokens() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    // Two tokens that the model gives at this temperature.
    let free = generate_with(&mut model, &tokens, sampled(SEEDS[0]), SAMPLED_TOKENS);
    let free = free.result.output.generated_token_ids;
    let other = free.iter().find(|token| **token != free[0]);
    let allowed = vec![free[0], *other.expect("two tokens")];
    let (mut drafted, mut accepted) = (0, 0);
    for seed in SEEDS {
        let parameters = GenerationParameters {
            allowed_token_ids: Some(allowed.clone()),
            ..sampled(seed)
        };
        let expected = generate_with(&mut model, &tokens, parameters.clone(), SAMPLED_TOKENS);
        for k in [1, 4, 7] {
            let settings = SpeculationSettings {
                enabled: true,
                max_draft_tokens: k,
                ..SpeculationSettings::default()
            };
            let parameters = parameters.clone().with_speculation(settings);
            let run = generate_with(&mut model, &tokens, parameters, SAMPLED_TOKENS);
            assert_eq!(
                run.result.output.generated_token_ids, expected.result.output.generated_token_ids,
                "seed {seed}, k={k}"
            );
            let stats = run.result.output.usage.speculation.expect("stats");
            drafted += stats.drafted_tokens;
            accepted += stats.accepted_tokens;
        }
    }
    assert!(
        0 < accepted && accepted < drafted,
        "{accepted} of {drafted}"
    );
}

/// Without speculation, the Device may select the tokens. With it, the host
/// selects them from the rows of each pass. They are the same tokens.
#[test]
fn speculation_gives_the_tokens_that_the_device_selects() {
    let executor = Arc::new(ReplayingExecutor::new());
    executor.select_greedy.store(true, Ordering::Relaxed);
    let mut model = loaded_model_on(
        production_shaped_canonical_fixture(),
        Arc::new(ReplayingProvider {
            inner: ReferenceCpuProvider::new(),
            executor: executor.clone(),
        }),
    );
    let tokens = prompt_tokens(&mut model, "abababab");
    // The Device selects from the steps it replays: the prompt's and the decode
    // step are recorded first.
    for _ in 0..2 {
        baseline(&mut model, &tokens, SAMPLED_TOKENS);
    }
    let drawn = GenerationParameters {
        top_p: Some(0.9),
        ..sampled(SEEDS[0])
    };
    let penalized = GenerationParameters {
        repetition_penalty: Some(1.3),
        ..GenerationParameters::greedy()
    };
    let (columns, candidates) = (&executor.greedy_selections, &executor.candidate_selections);
    let mut counts = DraftCounts::default();
    for (label, parameters, selections) in [
        ("greedy", GenerationParameters::greedy(), columns),
        ("drawn", drawn, candidates),
        ("penalized", penalized, candidates),
    ] {
        let before = selections.load(Ordering::Relaxed);
        generate_with(&mut model, &tokens, parameters.clone(), SAMPLED_TOKENS);
        let on_the_device = selections.load(Ordering::Relaxed) - before;
        assert_eq!(on_the_device, SAMPLED_TOKENS as u64, "{label}");
        assert_speculation_matches_the_loop(&mut model, &tokens, &parameters, &mut counts, label);
    }
    assert!(counts.accepted > 0 && counts.rejected > 0);
}

/// A step that has no draft to check is an ordinary decode step: on a Provider
/// that captures its steps, one runs per node, one is captured and the others
/// are replayed, with verification passes in between. Here the first step
/// verifies drafts, so the first ordinary one is not the request's first: it
/// must not be captured, since it still allocates its outputs.
#[test]
fn a_step_without_drafts_is_a_recorded_decode_step() {
    const TOKENS: usize = 16;
    let (tokens, expected) = {
        let mut model = loaded_model();
        let tokens = prompt_tokens(&mut model, "abcabcabc");
        let expected = baseline(&mut model, &tokens, TOKENS);
        (tokens, expected)
    };
    for pooled in [true, false] {
        let (mut model, executor) = model_selecting_on_its_device();
        if !pooled {
            model.kv_pool.set_max_bytes(0);
        }
        let mut without_drafts = 0;
        let mut propose = |history: &[TokenId], _: usize| {
            let generated = history.len() - tokens.len();
            match generated {
                // Two right drafts, then a wrong one after a right one.
                1 => expected[1..3].to_vec(),
                9 => vec![expected[9], other_token(expected[10])],
                _ => {
                    without_drafts += 1;
                    Vec::new()
                }
            }
        };
        let run = speculate_with(&mut model, &tokens, TOKENS, &mut propose);
        assert_eq!(run.tokens, expected, "pooled {pooled}");
        let stats = run.speculation.expect("stats");
        assert_eq!((stats.drafted_tokens, stats.accepted_tokens), (4, 3));
        let (captured, replayed, _) = executor.counts();
        // A replayed step selects its token where its logits are, as the
        // generation loop's does.
        assert_eq!(
            model.device_selection_stats().settled_greedy_columns,
            replayed
        );
        // The second verification pass is captured too, for itself.
        assert_eq!(
            (captured, replayed),
            (1 + 1, without_drafts - 2),
            "pooled {pooled}: {without_drafts} steps without drafts"
        );
    }
}

#[test]
fn a_component_without_extend_graph_reports_unsupported_and_generates_target_only() {
    let mut model = loaded_legacy_model();
    assert!(!model.graph_cache.supports_extend_graph());
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, 6);
    let mut proposals = 0usize;
    let mut propose = |_: &[TokenId], _: usize| {
        proposals += 1;
        vec![0]
    };
    let run = model
        .generate_tokens_by_steps(
            &tokens,
            &GenerationParameters::greedy(),
            6,
            None,
            &speculative(4),
            EosStop {
                ids: &[],
                output: EosOutputPolicy::Exclude,
            },
            &mut propose,
            &mut |_| false,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("ordinary generation continues without the export");
    assert_eq!(run.tokens, expected);
    assert!(run.speculation.is_none());
    assert_eq!(
        proposals, 0,
        "no draft source is invoked on the old Component"
    );
    assert_eq!(
        run.speculation_unsupported
            .expect("Unsupported is reported")
            .kind,
        GenerationDiagnosticKind::SpeculationUnsupported
    );

    let public = generate_with(
        &mut model,
        &tokens,
        GenerationParameters::greedy().with_speculation(speculative(4)),
        6,
    );
    assert_eq!(public.result.output.generated_token_ids, expected);
    assert!(public.result.output.usage.speculation.is_none());
    assert!(
        public.result.output.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == GenerationDiagnosticKind::SpeculationUnsupported
        })
    );

    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens), 2)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    let first = session.select_token(logits).expect("select");
    model.step_commit(&mut session, first).expect("commit");
    assert!(
        matches!(
            model.step_verify(&mut session, &[first]),
            Err(InferenceApiError::Unsupported { .. })
        ),
        "direct verification refuses the old Component explicitly"
    );
    model.step_cancel(&mut session).expect("cancel");
}

#[test]
fn speculation_stops_on_eos_and_budget_like_the_loop() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, 3);
    let mut none = |_: &[TokenId], _: usize| Vec::new();
    let run = speculate_with(&mut model, &tokens, 3, &mut none);
    assert_eq!(run.tokens, expected);
    assert_eq!(run.finish_reason, FinishReason::MaxNewTokens);
}

// -- EOS policy and cancellation inside a verified batch ----------------------

/// The request with `eos` as its EOS policy.
fn request_with_eos(
    tokens: &[TokenId],
    parameters: GenerationParameters,
    eos: EosPolicy,
    max_new: usize,
) -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        stop_conditions: StopConditions {
            eos,
            ..StopConditions::default()
        },
        ..request(tokens, parameters, max_new)
    }
}

/// Streams `request`: the token ids the consumer received, the finish reason
/// the stream reported, and the returned `generated_token_ids`.
fn stream(
    model: &mut ProductionLoadedModel,
    request: ProductionGenerationRequest,
) -> (Vec<TokenId>, Option<FinishReason>, Vec<TokenId>) {
    let mut streamed = Vec::new();
    let mut finished = None;
    let generation = model
        .generate_streaming(request, None, &mut |event| {
            match event {
                GenerationStreamEvent::Token { token_id, .. } => streamed.push(token_id),
                GenerationStreamEvent::Finished { finish_reason, .. } => {
                    finished = Some(finish_reason)
                }
            }
            ControlFlow::Continue(())
        })
        .expect("streaming generation succeeds");
    (
        streamed,
        finished,
        generation.result.output.generated_token_ids,
    )
}

/// Under `eos`, every route must return the generation loop's tokens and finish
/// reason: the loop itself, prefix reuse, and speculation, each non-streaming
/// and streaming. Returns the loop's tokens.
fn assert_eos_policy_matches_the_loop(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    eos: EosPolicy,
) -> (Vec<TokenId>, FinishReason) {
    assert_eos_policy_matches_the_loop_within(model, tokens, eos, 6)
}

/// [`assert_eos_policy_matches_the_loop`] with a budget of `max_new` tokens.
fn assert_eos_policy_matches_the_loop_within(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    eos: EosPolicy,
    max_new: usize,
) -> (Vec<TokenId>, FinishReason) {
    let reference = generate_with_request(
        model,
        request_with_eos(tokens, GenerationParameters::greedy(), eos.clone(), max_new),
    );
    let (expected, expected_finish) = reference;
    let routes = [
        ("loop", GenerationParameters::greedy()),
        (
            "prefix reuse",
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
        ),
        (
            "speculation",
            GenerationParameters::greedy().with_speculation(speculative(4)),
        ),
    ];
    for (route, parameters) in routes {
        let (tokens_out, finish) = generate_with_request(
            model,
            request_with_eos(tokens, parameters.clone(), eos.clone(), max_new),
        );
        assert_eq!(tokens_out, expected, "{route}: returned tokens");
        assert_eq!(finish, expected_finish, "{route}: finish reason");
        let (streamed, finished, returned) = stream(
            model,
            request_with_eos(tokens, parameters, eos.clone(), max_new),
        );
        assert_eq!(streamed, expected, "{route}: streamed tokens");
        assert_eq!(finished, Some(expected_finish), "{route}: streamed finish");
        assert_eq!(
            returned, expected,
            "{route}: streamed run's returned tokens"
        );
    }
    (expected, expected_finish)
}

/// Non-streaming generation of `request`: its tokens and finish reason.
fn generate_with_request(
    model: &mut ProductionLoadedModel,
    request: ProductionGenerationRequest,
) -> (Vec<TokenId>, FinishReason) {
    let output = model
        .generate(request, None)
        .expect("generation succeeds")
        .result
        .output;
    (output.generated_token_ids, output.finish_reason)
}

#[test]
fn eos_ignored_by_policy_runs_the_loops_budget_on_every_route() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    let eos = EosPolicy {
        mode: EosMode::Ignore,
        output: EosOutputPolicy::Exclude,
        eos_token_ids: vec![loop_tokens[2]],
    };
    let (returned, finish) = assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
    assert_eq!(returned, loop_tokens, "EOS ids are ordinary tokens");
    assert_eq!(finish, FinishReason::MaxNewTokens);
}

#[test]
fn eos_stop_returns_the_loops_tokens_on_every_route_with_either_output_policy() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    let eos_id = loop_tokens[2];
    for output in [EosOutputPolicy::Exclude, EosOutputPolicy::Include] {
        let eos = EosPolicy {
            mode: EosMode::Stop,
            output,
            eos_token_ids: vec![eos_id],
        };
        let (returned, finish) = assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
        // The EOS token is at index 2. `Exclude` withholds it; `Include` returns it.
        let kept = match output {
            EosOutputPolicy::Exclude => 2,
            EosOutputPolicy::Include => 3,
        };
        assert_eq!(returned, loop_tokens[..kept], "{output:?}");
        assert_eq!(finish, FinishReason::EosToken, "{output:?}");
    }
}

/// A pass may check the end of the answer among its guesses, and right guesses
/// after it: the answer stops there all the same.
#[test]
fn an_end_of_sequence_among_right_guesses_ends_the_answer() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, 6);
    for (output, kept) in [(EosOutputPolicy::Exclude, 2), (EosOutputPolicy::Include, 3)] {
        let mut checked = Vec::new();
        let run = model
            .generate_tokens_by_steps(
                &tokens,
                &GenerationParameters::greedy(),
                6,
                None,
                &speculative(4),
                EosStop {
                    ids: &expected[2..3],
                    output,
                },
                &mut |history, most| {
                    let next = &expected[history.len() - tokens.len()..];
                    checked.push(next[..most.min(next.len())].to_vec());
                    checked.last().cloned().unwrap_or_default()
                },
                &mut |_| false,
                &mut |_| ControlFlow::Continue(()),
            )
            .expect("speculative generation runs");
        assert_eq!(checked, [expected[1..5].to_vec()], "one pass checks it");
        assert_eq!(run.tokens, expected[..kept], "{output:?}");
        assert_eq!(run.finish_reason, FinishReason::EosToken, "{output:?}");
    }
}

#[test]
fn a_consumer_break_inside_a_verified_batch_returns_only_the_delivered_tokens() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, 6);
    // Correct drafts: the first verification accepts the whole batch at once.
    let truth = expected.clone();
    let prompt_len = tokens.len();
    let mut correct = |history: &[TokenId], k: usize| {
        let emitted = history.len() - prompt_len;
        truth[emitted..].iter().take(k).copied().collect::<Vec<_>>()
    };
    // The consumer stops after three tokens: the prefill's token, then the
    // second and third of a five-token batch.
    let mut seen = Vec::new();
    let run = model
        .generate_tokens_by_steps(
            &tokens,
            &GenerationParameters::greedy(),
            6,
            None,
            &speculative(4),
            EosStop {
                ids: &[],
                output: EosOutputPolicy::Exclude,
            },
            &mut correct,
            &mut |_| false,
            &mut |token| {
                seen.push(token);
                if seen.len() == 3 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .expect("speculative generation runs");
    assert_eq!(seen, expected[..3]);
    assert_eq!(run.tokens, seen, "returned tokens are the delivered ones");
    assert_eq!(run.finish_reason, FinishReason::Cancelled);
    let stats = run.speculation.expect("stats");
    assert_eq!(stats.generated_tokens, 3, "{stats:?}");
    assert!(stats.accepted_tokens >= 2, "{stats:?}");
}

#[test]
fn a_streaming_break_at_any_position_returns_exactly_the_streamed_tokens() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    let expected = baseline(&mut model, &tokens, 6);
    for stop_after in 1..=5 {
        let mut streamed = Vec::new();
        let generation = model
            .generate_streaming(
                request(
                    &tokens,
                    GenerationParameters::greedy().with_speculation(speculative(4)),
                    6,
                ),
                None,
                &mut |event| {
                    if let GenerationStreamEvent::Token { token_id, .. } = event {
                        streamed.push(token_id);
                        if streamed.len() == stop_after {
                            return ControlFlow::Break(());
                        }
                    }
                    ControlFlow::Continue(())
                },
            )
            .expect("streaming generation succeeds");
        let output = &generation.result.output;
        assert_eq!(streamed, expected[..stop_after], "break after {stop_after}");
        assert_eq!(
            output.generated_token_ids, streamed,
            "break after {stop_after}"
        );
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
        let speculation = output.usage.speculation.expect("stats");
        assert_eq!(
            speculation.generated_tokens, stop_after as u64,
            "break after {stop_after}"
        );
    }
}

/// Whichever path generates, whether the caller lets it finish or stops it.
/// The Runtime's own record says which sessions a request opened: the first is
/// the request's, and the step path runs in a second one.
///
/// The record is read by index from the length before the call. That window is
/// valid only while the observation buffer drops nothing during the call, so
/// the test checks the drop count first; if the buffer wrapped, it fails.
#[test]
fn a_result_names_the_session_of_its_request() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    let greedy = GenerationParameters::greedy();
    for parameters in [
        greedy.clone(),
        greedy.clone().with_speculation(speculative(4)),
    ] {
        for stopped in [false, true] {
            let recorded = model.runtime.session_observations().len();
            let dropped = model.runtime.dropped_session_observations();
            let generation = model
                .generate_streaming(request(&tokens, parameters.clone(), 4), None, &mut |_| {
                    if stopped {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .expect("streaming generation succeeds");
            assert_eq!(
                generation.result.output.finish_reason == FinishReason::Cancelled,
                stopped
            );
            assert_eq!(
                model.runtime.dropped_session_observations(),
                dropped,
                "the observation window is only valid when nothing was dropped"
            );
            let session_of = |kind| {
                let mut recorded = model.runtime.session_observations().range(recorded..);
                recorded
                    .find(|observation| observation.kind == kind)
                    .and_then(|observation| observation.session.clone())
            };
            let session = generation.result.session;
            assert!(session.is_some());
            assert_eq!(session, session_of(SessionObservationKind::Created));
        }
    }
}

/// Two requests of one model name two different sessions, and each name
/// has exactly one creation record in the Runtime's observations: no other
/// session of this process has it. The lookup is by session id, not by
/// position, so it does not depend on the observation buffer's window.
#[test]
fn two_requests_of_one_model_name_two_different_sessions() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abababab");
    let mut names = Vec::new();
    for _ in 0..2 {
        let generation = model
            .generate(request(&tokens, GenerationParameters::greedy(), 4), None)
            .expect("generation succeeds");
        let session = generation.result.session.expect("the request's session");
        let created = model
            .runtime
            .session_observations()
            .iter()
            .filter(|observation| {
                observation.kind == SessionObservationKind::Created
                    && observation.session.as_ref() == Some(&session)
            })
            .count();
        assert_eq!(created, 1, "{session} has one creation record");
        names.push(session);
    }
    assert_ne!(names[0], names[1]);
}

#[test]
fn prefilled_target_hands_back_its_first_token_only_for_its_prompt() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 2)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    let first = greedy_token_from_logits(&logits).expect("a token");
    model.step_commit(&mut session, first).expect("commit");
    let mut selector = RequestSelector::new(&session, SamplingPolicy::default()).expect("selector");
    let mut target = PrefilledTarget {
        inner: ProductionVerifyTarget::new(&mut model, &mut session, &mut selector),
        prompt: tokens.clone(),
        first,
    };
    let other = vec![tokens[0]];
    assert!(target.prefill(&other).is_err());
    assert_eq!(target.prefill(&tokens), Ok(first));
    drop(target);
    model.step_cancel(&mut session).expect("cancel");
}

/// The production model with `token` declared a special token of `kind` in
/// the fixture's tokenizer metadata. Its logits are unchanged: only the
/// generation loop's exclusions see the declaration.
fn model_with_special_token(kind: SpecialTokenKind, token: TokenId) -> ProductionLoadedModel {
    let (mut fixture, payload_source) = production_shaped_canonical_fixture();
    let mut metadata = Tokenizer::metadata(&fixture.tokenizer).clone();
    metadata
        .special_tokens
        .push(SpecialToken::new(kind, format!("<test-{token}>"), token));
    metadata.validate().expect("the extended metadata is valid");
    fixture.tokenizer = FixtureTokenizer::new(metadata);
    loaded_model_over((fixture, payload_source))
}

/// The ids the fixture's tokenizer already declares special.
fn fixture_special_tokens() -> Vec<TokenId> {
    let (fixture, _) = production_shaped_canonical_fixture();
    let metadata = Tokenizer::metadata(&fixture.tokenizer);
    metadata
        .special_tokens
        .iter()
        .chain(metadata.additional_special_tokens.iter())
        .map(|token| token.id)
        .collect()
}

/// The raw argmax of the first `steps` rows the loop computes for `tokens`:
/// the token the unmodified model ranks first at each step, before any
/// exclusion.
fn raw_argmax_per_step(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    steps: usize,
) -> Vec<TokenId> {
    let mut rows: Vec<Vec<f32>> = Vec::new();
    model
        .generate_streaming_with_logits(
            request(tokens, GenerationParameters::greedy(), steps),
            None,
            &mut |_| ControlFlow::Continue(()),
            &mut |logits: &[f32]| rows.push(logits.to_vec()),
        )
        .expect("the loop runs");
    rows.iter()
        .map(|row| greedy_token_from_logits(row).expect("a logits row"))
        .collect()
}

#[test]
fn a_special_token_ranked_first_at_a_step_is_never_selected_on_any_route() {
    // Each case declares the token the unmodified model ranks first at a step
    // at or after `from` a special token of `kind`: the first such step whose
    // raw choice is new, so earlier steps are unaffected. Beginning-of-sequence
    // tokens are suppressed only after the first token, so that case starts
    // later.
    let cases = [
        (SpecialTokenKind::Pad, 0),
        (SpecialTokenKind::Unknown, 1),
        (SpecialTokenKind::Additional, 2),
        (SpecialTokenKind::Bos, 1),
    ];
    for text in ["abcdefgh", "abababab"] {
        let mut plain = loaded_model();
        let tokens = prompt_tokens(&mut plain, text);
        let raw = raw_argmax_per_step(&mut plain, &tokens, 6);
        for (kind, from) in cases {
            let step = (from..raw.len())
                .find(|&step| !raw[..step].contains(&raw[step]))
                .unwrap_or_else(|| panic!("no new raw choice: {raw:?} for {text}"));
            let token = raw[step];
            assert!(
                !fixture_special_tokens().contains(&token),
                "{text}: the raw choice is already special"
            );
            let mut model = model_with_special_token(kind, token);
            let expected = baseline(&mut model, &tokens, 6);
            assert_eq!(expected.len(), 6, "{text}: the loop stopped early");
            assert_ne!(expected[step], token, "{text}: the loop excluded the token");
            let label = format!("{text}: {kind:?} at step {step}");
            for k in [1, 2, 4] {
                let run = generate_with(
                    &mut model,
                    &tokens,
                    GenerationParameters::greedy().with_speculation(speculative(k)),
                    6,
                );
                assert_eq!(
                    run.result.output.generated_token_ids, expected,
                    "{label}: speculation k={k}"
                );
            }
            let run = generate_with(
                &mut model,
                &tokens,
                GenerationParameters::greedy().with_prefix_scope(SCOPE),
                6,
            );
            assert_eq!(
                run.result.output.generated_token_ids, expected,
                "{label}: prefix scope"
            );
            let (streamed, finished, returned) = stream(
                &mut model,
                request(
                    &tokens,
                    GenerationParameters::greedy().with_speculation(speculative(4)),
                    6,
                ),
            );
            assert_eq!(streamed, expected, "{label}: streamed speculation");
            assert_eq!(returned, expected, "{label}: returned speculation");
            assert_eq!(finished, Some(FinishReason::MaxNewTokens), "{label}");
        }
    }
}

#[test]
fn verification_rows_select_the_loops_token_at_each_row() {
    // The special token is the raw choice at step 2, a new choice on this
    // prompt. Row `i` of a pass over the pending token and the loop's next
    // drafts is the choice after input `i`, which is the loop's token `i + 1`;
    // row 1 is step 2.
    let mut plain = loaded_model();
    let tokens = prompt_tokens(&mut plain, "abcdefgh");
    let raw = raw_argmax_per_step(&mut plain, &tokens, 6);
    let mut model = model_with_special_token(SpecialTokenKind::Additional, raw[2]);
    let expected = baseline(&mut model, &tokens, 6);
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 6)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    let first = session.select_token(logits).expect("selects");
    assert_eq!(first, expected[0]);
    model.step_commit(&mut session, first).expect("commit");
    let committed_rows = session.committed_rows() as usize;
    let input = expected[..4].to_vec();
    let mut selector = RequestSelector::new(&session, SamplingPolicy::default()).expect("selector");
    let rows = ProductionVerifyTarget::new(&mut model, &mut session, &mut selector)
        .verify(committed_rows, &input)
        .expect("verification runs");
    assert_eq!(rows, expected[1..5].to_vec());
    model.step_cancel(&mut session).expect("cancel");
}

#[test]
fn an_expired_deadline_cancels_before_any_work_on_every_route() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let with_deadline = |parameters: GenerationParameters, max_new: usize, deadline: u64| {
        ProductionGenerationRequest {
            max_generation_millis: Some(deadline),
            ..request(&tokens, parameters, max_new)
        }
    };
    for max_new in [1, 6] {
        let reference = model
            .generate(
                with_deadline(GenerationParameters::greedy(), max_new, 0),
                None,
            )
            .expect("the loop runs")
            .result
            .output;
        assert!(reference.generated_token_ids.is_empty(), "{max_new}");
        assert_eq!(reference.finish_reason, FinishReason::Cancelled);
        for parameters in [
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            GenerationParameters::greedy().with_speculation(speculative(4)),
        ] {
            let misses = model.prefix_reuse_misses();
            let run = model
                .generate(with_deadline(parameters, max_new, 0), None)
                .expect("the step path runs")
                .result
                .output;
            assert_eq!(run.generated_token_ids, reference.generated_token_ids);
            assert_eq!(
                run.finish_reason, reference.finish_reason,
                "budget {max_new}"
            );
            assert_eq!(run.usage, reference.usage, "budget {max_new}");
            assert_eq!(
                model.prefix_reuse_misses(),
                misses,
                "an expired request looks up no prefix"
            );
        }
        for parameters in [
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            GenerationParameters::greedy().with_speculation(speculative(4)),
        ] {
            let (streamed, finished, returned) =
                stream(&mut model, with_deadline(parameters, max_new, 0));
            assert!(
                streamed.is_empty(),
                "budget {max_new}: streamed {streamed:?}"
            );
            assert!(returned.is_empty(), "budget {max_new}");
            assert_eq!(finished, Some(FinishReason::Cancelled), "budget {max_new}");
        }
    }
    // A deadline that has not passed changes nothing.
    let expected = baseline(&mut model, &tokens, 6);
    let run = model
        .generate(
            with_deadline(
                GenerationParameters::greedy().with_prefix_scope(SCOPE),
                6,
                60_000,
            ),
            None,
        )
        .expect("the step path runs");
    assert_eq!(run.result.output.generated_token_ids, expected);
}

// -- EOS output policy (`EosOutputPolicy`, decision I1) ------------------------

/// The EOS policy stopping on `eos_id` under `mode` and `output`.
fn eos_policy(mode: EosMode, output: EosOutputPolicy, eos_id: TokenId) -> EosPolicy {
    EosPolicy {
        mode,
        output,
        eos_token_ids: vec![eos_id],
    }
}

/// The text the fixture tokenizer gives `tokens`: it renders the token ids.
fn fixture_text(tokens: &[TokenId]) -> String {
    let ids: Vec<String> = tokens.iter().map(ToString::to_string).collect();
    format!("[generated token ids: {}]", ids.join(" "))
}

/// The KV commits the classic loop observed for one run, in order, without
/// the cache's id (each run builds its own cache).
fn kv_commit_messages(generation: &FirstNativeFixtureGeneration) -> Vec<String> {
    generation
        .observer
        .observations()
        .iter()
        .filter(|observation| {
            observation.kind == crate::inference_api::InferenceApiObservationKind::KvCacheCommitted
        })
        .map(|observation| {
            observation
                .message
                .split(' ')
                .filter(|part| !part.starts_with("kv_cache="))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

#[test]
fn the_default_output_policy_withholds_the_eos_token_everywhere() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    assert_eq!(EosPolicy::default().output, EosOutputPolicy::Exclude);
    let eos = EosPolicy {
        eos_token_ids: vec![loop_tokens[2]],
        ..EosPolicy::default()
    };

    // Classic loop: tokens, text, finish reason, and the KV it committed.
    let excluded = model
        .generate(
            request_with_eos(&tokens, GenerationParameters::greedy(), eos.clone(), 6),
            None,
        )
        .expect("generation succeeds");
    let output = &excluded.result.output;
    assert_eq!(output.generated_token_ids, loop_tokens[..2]);
    assert_eq!(output.generated_token_count, 2);
    assert_eq!(output.usage.generated_tokens, 2);
    assert_eq!(output.finish_reason, FinishReason::EosToken);
    assert_eq!(excluded.text, fixture_text(&loop_tokens[..2]));

    // The EOS token is committed to the KV all the same: the run writes the
    // same KV as the run that returns it.
    let included = model
        .generate(
            request_with_eos(
                &tokens,
                GenerationParameters::greedy(),
                EosPolicy {
                    output: EosOutputPolicy::Include,
                    ..eos.clone()
                },
                6,
            ),
            None,
        )
        .expect("generation succeeds");
    assert_eq!(included.result.output.generated_token_ids, loop_tokens[..3]);
    assert_eq!(included.text, fixture_text(&loop_tokens[..3]));
    // The run samples the EOS token and commits that step to the KV as the
    // run that returns it does: one commit per sampled token, EOS included.
    assert_eq!(
        kv_commit_messages(&excluded),
        kv_commit_messages(&included),
        "the withheld EOS token is committed to the KV exactly as the returned one is"
    );
    assert_eq!(
        kv_commit_messages(&excluded).len(),
        output.generated_token_count + 1
    );

    // Streaming: no event for the EOS token, and the finish is still EosToken.
    let (streamed, finished, returned) = stream(
        &mut model,
        request_with_eos(&tokens, GenerationParameters::greedy(), eos.clone(), 6),
    );
    assert_eq!(streamed, loop_tokens[..2]);
    assert_eq!(finished, Some(FinishReason::EosToken));
    assert_eq!(returned, loop_tokens[..2]);

    // Every route returns the same as the loop.
    assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
}

#[test]
fn include_returns_the_eos_token_on_the_loop_and_the_stream() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    let eos = eos_policy(EosMode::Stop, EosOutputPolicy::Include, loop_tokens[2]);

    let included = model
        .generate(
            request_with_eos(&tokens, GenerationParameters::greedy(), eos.clone(), 6),
            None,
        )
        .expect("generation succeeds");
    assert_eq!(included.result.output.generated_token_ids, loop_tokens[..3]);
    assert_eq!(included.result.output.finish_reason, FinishReason::EosToken);
    assert_eq!(included.text, fixture_text(&loop_tokens[..3]));

    let (streamed, finished, returned) = stream(
        &mut model,
        request_with_eos(&tokens, GenerationParameters::greedy(), eos.clone(), 6),
    );
    assert_eq!(streamed, loop_tokens[..3]);
    assert_eq!(finished, Some(FinishReason::EosToken));
    assert_eq!(returned, loop_tokens[..3]);
    assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
}

#[test]
fn eos_ignored_returns_the_same_tokens_under_either_output_policy() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    for output in [EosOutputPolicy::Exclude, EosOutputPolicy::Include] {
        let eos = eos_policy(EosMode::Ignore, output, loop_tokens[2]);
        let (returned, finish) = assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
        assert_eq!(returned, loop_tokens, "{output:?}");
        assert_eq!(finish, FinishReason::MaxNewTokens, "{output:?}");
    }
}

#[test]
fn eos_on_the_last_budgeted_token_is_not_withheld() {
    // The budget ends the run on the EOS token: the run finishes on the budget
    // and returns the token, under either policy. The EOS id first appears at
    // the third token, so it is the budget's last token.
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 3);
    assert_eq!(
        loop_tokens.iter().position(|&t| t == loop_tokens[2]),
        Some(2)
    );
    for output in [EosOutputPolicy::Exclude, EosOutputPolicy::Include] {
        let eos = eos_policy(EosMode::Stop, output, loop_tokens[2]);
        let (returned, finish) =
            assert_eos_policy_matches_the_loop_within(&mut model, &tokens, eos, 3);
        assert_eq!(returned, loop_tokens, "{output:?}");
        assert_eq!(finish, FinishReason::MaxNewTokens, "{output:?}");
    }
}

#[test]
fn eos_as_the_first_token_leaves_an_empty_output_under_exclude() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let loop_tokens = baseline(&mut model, &tokens, 6);
    for (output, kept) in [(EosOutputPolicy::Exclude, 0), (EosOutputPolicy::Include, 1)] {
        let eos = eos_policy(EosMode::Stop, output, loop_tokens[0]);
        let (returned, finish) = assert_eos_policy_matches_the_loop(&mut model, &tokens, eos);
        assert_eq!(returned, loop_tokens[..kept], "{output:?}");
        assert_eq!(finish, FinishReason::EosToken, "{output:?}");
    }
}

// -- The v2 fingerprint on the production path --------------------------------

/// The compatibility a prefix of `tokens` carries under the model: read from a
/// probe session that is cancelled again.
fn probe_compatibility(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
) -> PrefixCacheCompatibility {
    let mut probe = model
        .begin_step_session_in_scope(PromptInput::TokenIds(tokens.to_vec()), 1, None)
        .expect("probe session opens");
    let compatibility = model.prefix_compatibility(&probe, None);
    model
        .step_cancel(&mut probe)
        .expect("probe session cancels");
    compatibility
}

#[test]
fn a_registration_is_keyed_by_the_v2_fingerprint_of_its_tokens() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let prefix = full[..full.len() - 2].to_vec();
    model
        .register_prefix(SCOPE, None, &prefix)
        .expect("prefix registers");
    let compatibility = probe_compatibility(&mut model, &full);
    let expected = PrefixCacheFingerprint::from_compatibility(&prefix, &compatibility, SCOPE)
        .expect("declared");
    let entry = &model.prefix_store.entries[0];
    assert_eq!(entry.fingerprint.version(), PREFIX_FINGERPRINT_VERSION);
    assert_eq!(entry.fingerprint, expected);
}

#[test]
fn a_registration_under_any_other_compatibility_field_is_a_safe_miss() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let prefix = full[..full.len() - 2].to_vec();
    model
        .register_prefix(SCOPE, None, &prefix)
        .expect("prefix registers");
    let base = probe_compatibility(&mut model, &full);
    let recorded = model.prefix_store.entries[0].fingerprint.clone();

    type Mutate = fn(&mut PrefixCacheCompatibility);
    let mutations: [(&str, Mutate); 8] = [
        ("model revision", |c| {
            c.model_revision = Some("other-revision".into())
        }),
        ("tokenizer revision", |c| {
            c.tokenizer_revision = Some("other-tokenizer".into())
        }),
        ("template", |c| c.template = Some("other-template".into())),
        ("position encoding", |c| {
            c.position_encoding = Some("other-position".into())
        }),
        ("attention", |c| {
            c.attention_implementation = Some("other-attention".into())
        }),
        ("KV precision", |c| {
            c.quantization_mode = Some("kv-precision-other".into())
        }),
        ("adapter set", |c| c.adapter = Some(adapter('a'))),
        ("KV layout", |c| c.kv_layout = Some("copied".into())),
    ];
    for (field, mutate) in mutations {
        let mut other = base.clone();
        mutate(&mut other);
        model.prefix_store.entries[0].fingerprint =
            PrefixCacheFingerprint::from_compatibility(&prefix, &other, SCOPE).expect("declared");
        let hits = model.prefix_reuse_hits();
        let misses = model.prefix_reuse_misses();
        let run = generate_with(
            &mut model,
            &full,
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            4,
        );
        assert_eq!(
            run.result.output.generated_token_ids, expected,
            "{field}: tokens"
        );
        assert_eq!(model.prefix_reuse_hits(), hits, "{field}: nothing reused");
        assert_eq!(
            model.prefix_reuse_misses(),
            misses + 1,
            "{field}: a counted safe miss"
        );
    }

    // The recorded fingerprint restored, the same registration is reused.
    model.prefix_store.entries[0].fingerprint = recorded;
    let hits = model.prefix_reuse_hits();
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), hits + 1);
}

#[test]
fn a_prefix_reused_by_a_request_outlives_the_unused_ones_when_the_store_is_full() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    assert!(
        full.len() > MAX_REGISTERED_PREFIXES + 1,
        "the prompt is long enough"
    );
    for length in 1..=MAX_REGISTERED_PREFIXES {
        model
            .register_prefix(SCOPE, None, &full[..length])
            .expect("prefix registers");
    }
    // This prompt shares only the one-token prefix, so its request reuses it
    // and makes it the most recently used registration.
    let other: TokenId = if full[1] == 5 { 6 } else { 5 };
    let touching = vec![full[0], other];
    let expected = baseline(&mut model, &touching, 2);
    let run = generate_with(
        &mut model,
        &touching,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        2,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 1);

    model
        .register_prefix(SCOPE, None, &[full[0], other])
        .expect("another prefix registers");
    let kept: Vec<Vec<TokenId>> = model
        .prefix_store
        .entries
        .iter()
        .map(|entry| entry.tokens.clone())
        .collect();
    assert!(
        kept.contains(&full[..1].to_vec()),
        "the reused prefix is kept"
    );
    assert!(
        !kept.contains(&full[..2].to_vec()),
        "the least recently used prefix is the one evicted"
    );
}

#[test]
fn a_step_session_under_an_adapter_set_labels_its_kv_with_that_adapter() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let parameters = GenerationParameters::greedy().with_adapter_set(adapter('a'));
    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full), 2, None)
        .expect("session");
    // Before the selection is set the session is a base-model session.
    assert_eq!(
        model
            .execution_engine
            .kv_compatibility(session.request_for_tests())
            .adapter,
        None
    );
    session.set_selection(&parameters);
    assert_eq!(
        model
            .execution_engine
            .kv_compatibility(session.request_for_tests())
            .adapter,
        Some(adapter('a')),
        "committed K/V must carry the adapter the session runs under"
    );
}

// -- Tokenizer identity, KV layout and template -------------------------------

#[test]
fn a_tokenizer_with_the_same_id_and_revision_but_other_content_is_a_safe_miss() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let prefix = full[..full.len() - 2].to_vec();
    model
        .register_prefix(SCOPE, None, &prefix)
        .expect("prefix registers");
    let base = probe_compatibility(&mut model, &full);

    let original = model.fixture.tokenizer.clone();
    let mut metadata = original.metadata().clone();
    metadata.digest = crate::ModelDigest::sha256(b"another tokenizer");
    assert_eq!(metadata.id, original.metadata().id);
    assert_eq!(metadata.revision, original.metadata().revision);
    model.fixture.tokenizer = FixtureTokenizer::wrapping(metadata, Arc::new(original));

    let mut probe = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
        .expect("probe session opens");
    assert_eq!(
        base.validate_reuse(&model.prefix_compatibility(&probe, None)),
        Err(crate::PrefixCacheError::PrefixTokenizerMismatch)
    );
    let entry = &model.prefix_store.entries[0];
    assert!(!model.registered_prefix_serves(&probe, entry, &full, None));
    model
        .step_cancel(&mut probe)
        .expect("probe session cancels");

    let expected = baseline(&mut model, &full, 4);
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 1);
}

/// Makes `model` keep its KV history by copy, in the engine its steps run on
/// too. No production load configures this.
fn keep_history_by_copy(model: &mut ProductionLoadedModel) {
    model.execution_engine.copy_based_kv = true;
    model
        .runtime
        .replace_model_execution_engine(Arc::new(model.execution_engine.clone()));
    // Copy-based history never pads, so the plans must not be bucketed.
    model.graph_cache.set_prefill_buckets(Vec::new());
}

#[test]
fn a_prefix_held_by_copy_is_a_safe_miss() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    assert_eq!(probe_compatibility(&mut model, &full).kv_layout, None);
    let expected = baseline(&mut model, &full, 4);
    keep_history_by_copy(&mut model);
    assert_eq!(
        probe_compatibility(&mut model, &full).kv_layout.as_deref(),
        Some("copied")
    );
    model
        .register_prefix(SCOPE, None, &full[..full.len() - 2])
        .expect("prefix registers");
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(run.result.output.generated_token_ids, expected);
    assert_eq!(model.prefix_reuse_hits(), 0);
    assert_eq!(model.prefix_reuse_misses(), 1);
}

#[test]
fn a_registration_in_place_does_not_serve_a_session_that_keeps_history_by_copy() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    model
        .register_prefix(SCOPE, None, &full[..full.len() - 2])
        .expect("prefix registers");
    let mut probe = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
        .expect("probe session opens");
    let serves = |model: &ProductionLoadedModel| {
        model.registered_prefix_serves(&probe, &model.prefix_store.entries[0], &full, None)
    };
    assert!(serves(&model));
    model.execution_engine.copy_based_kv = true;
    assert!(!serves(&model));
    model
        .step_cancel(&mut probe)
        .expect("probe session cancels");
}

#[test]
fn a_component_taking_history_as_inputs_declares_that_layout() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let mut probe = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
        .expect("probe session opens");
    // The fixture's Component writes in place; its cached graphs are marked as
    // a history-input Component's would be.
    let length = model
        .execution_engine
        .prefill_graph_length(full.len() as u64);
    let cached = model.graph_cache.get(length).expect("graphs are cached");
    let mut marked = CachedGraphs::new(cached.graphs.clone());
    marked.history_input = true;
    model.graph_cache.insert(length, Arc::new(marked));
    assert_eq!(
        model
            .prefix_compatibility(&probe, None)
            .kv_layout
            .as_deref(),
        Some("history-inputs")
    );
    // The key must not change with what the cache still holds: the graphs go,
    // the Component's way of keeping its history stays.
    model.graph_cache.set_fusion_provider(None);
    assert!(model.graph_cache.get(length).is_none());
    assert_eq!(
        model
            .prefix_compatibility(&probe, None)
            .kv_layout
            .as_deref(),
        Some("history-inputs")
    );
    model
        .step_cancel(&mut probe)
        .expect("probe session cancels");
}

#[test]
fn the_step_api_misses_over_a_prefix_whose_history_is_bound_as_inputs() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let boundary = full.len() - 2;
    let mut prefix = model
        .begin_step_session_in_scope(
            PromptInput::TokenIds(full[..boundary].to_vec()),
            1,
            Some(SCOPE),
        )
        .expect("prefix session opens");
    let logits = model.step_prefill(&mut prefix).expect("prefix prefill");
    let token = prefix.select_token(logits).expect("a token");
    model
        .step_commit(&mut prefix, token)
        .expect("prefix commit");
    // Its committed layers marked as a history-input Component's would be.
    for state in model
        .execution_engine
        .kv_states
        .lock()
        .unwrap()
        .values_mut()
    {
        for layer in state.layer_kv.values_mut() {
            let role = ("layer".to_string(), "history".to_string(), None);
            layer.history_schema = Some([role.clone(), role]);
        }
    }
    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full), 1, Some(SCOPE))
        .expect("session opens");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary)
        .expect("a safe miss, not an error");
    assert!(matches!(outcome, FirstNativePrefixPrefill::Miss { .. }));
    model.step_cancel(&mut session).expect("cancel");
    model.step_cancel(&mut prefix).expect("cancel prefix");
}

/// Renders each message as `<tag>content`.
struct TaggedTemplate(&'static str);

impl crate::ChatTemplateFormatter for TaggedTemplate {
    fn format(&self, messages: &[crate::ChatMessage]) -> Result<String, InferenceApiError> {
        Ok(messages
            .iter()
            .map(|message| format!("{}{}", self.0, message.content))
            .collect())
    }
}

/// The token ids the production path gives `messages` under `template`.
fn chat_tokens(
    model: &mut ProductionLoadedModel,
    messages: &[crate::ChatMessage],
    template: &TaggedTemplate,
) -> Vec<TokenId> {
    let prepared = model
        .prepare_generation(
            ProductionGenerationRequest {
                prompt: PromptInput::ChatMessages(messages.to_vec()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(1),
                max_generation_millis: None,
            },
            Some(template),
        )
        .expect("prepares");
    let tokens = prepared.generation_request.input_token_ids.clone();
    release(model, prepared);
    tokens
}

#[test]
fn a_prefix_rendered_by_another_template_never_matches() {
    let mut model = loaded_model();
    let messages = vec![crate::ChatMessage::new("user", "abcdef")];
    let (registered, requested) = (TaggedTemplate("a:"), TaggedTemplate("b:"));
    let prefix = chat_tokens(&mut model, &messages, &registered);
    model
        .register_prefix(SCOPE, None, &prefix)
        .expect("prefix registers");
    let request = ProductionGenerationRequest {
        prompt: PromptInput::ChatMessages(vec![crate::ChatMessage::new("user", "abcdefgh")]),
        parameters: GenerationParameters::greedy().with_prefix_scope(SCOPE),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(2),
        max_generation_millis: None,
    };

    // The same messages under the registered template reuse it.
    model
        .generate(request.clone(), Some(&registered))
        .expect("generation succeeds");
    assert_eq!(model.prefix_reuse_hits(), 1);

    // Under the other template the tokens differ, so nothing matches.
    let other = chat_tokens(&mut model, &messages, &requested);
    assert_ne!(other, prefix);
    let compatibility = probe_compatibility(&mut model, &other);
    assert_ne!(
        PrefixCacheFingerprint::from_compatibility(&other, &compatibility, SCOPE),
        PrefixCacheFingerprint::from_compatibility(&prefix, &compatibility, SCOPE)
    );
    model
        .generate(request, Some(&requested))
        .expect("generation succeeds");
    assert_eq!(model.prefix_reuse_hits(), 1);
    assert_eq!(model.prefix_reuse_misses(), 1);
}

// -- Lookup timing: the registry scan against a token trie ---------------------

/// The median over several samples of the mean time of one `work` call, in
/// microseconds.
fn median_microseconds(mut work: impl FnMut()) -> f64 {
    const SAMPLES: usize = 15;
    let once = Instant::now();
    work();
    // About two milliseconds a sample, so the clock's grain does not show.
    let calls = (2_000_000 / once.elapsed().as_nanos().max(1)).clamp(1, 100_000) as u32;
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..calls {
                work();
            }
            start.elapsed().as_secs_f64() * 1e6 / f64::from(calls)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Prints the production lookup's time (`reusable_prefix_index`, unchanged)
/// against a token trie in front of the same compatibility check. In the "hit"
/// and "miss" rows the registered prefixes share every token but their last, so
/// a scan compares each one to its end. In the "nested" rows each one extends
/// the one before it, as the turns of a conversation do: the scan then
/// fingerprints every candidate.
#[test]
#[ignore = "a timing table, not a check: run it in release mode with --ignored --nocapture"]
fn prefix_lookup_timing_scan_against_trie() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let request = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
        .expect("request session opens");
    let compatibility = model.prefix_compatibility(&request, None);
    let key = sharing_key(SCOPE, None);

    let sizes = [1_usize, 8, 64]
        .into_iter()
        .flat_map(|count| [64_usize, 1_024, 4_096].map(|length| (count, length)));
    println!("registered | tokens | case | scan us | trie us");
    for (count, length) in sizes {
        for nested in [false, true] {
            // One nested prefix is the "hit" row again.
            if nested && count == 1 {
                continue;
            }
            let tokens_of = |last: usize| {
                let mut tokens: Vec<TokenId> = (0..length as u32).collect();
                if nested {
                    tokens.truncate(length + 1 + last - count);
                } else {
                    tokens[length - 1] = 1_000_000 + last as u32;
                }
                tokens
            };
            let mut indexed = Vec::new();
            for index in 0..count {
                let tokens = tokens_of(index);
                let fingerprint =
                    PrefixCacheFingerprint::from_compatibility(&tokens, &compatibility, SCOPE)
                        .expect("declared");
                indexed.push(IndexedPrefix {
                    tokens: tokens.clone(),
                    fingerprint: fingerprint.clone(),
                });
                // Pushed past the registration cap, to measure beyond it.
                let session = model
                    .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
                    .expect("entry session opens");
                model.prefix_store.entries.push(RegisteredPrefix {
                    key: key.clone(),
                    scope: SCOPE.into(),
                    fingerprint,
                    tokens,
                    session,
                });
            }
            let trie = TrieIndex::new(indexed);
            // The hit is the last registration, the scan's furthest.
            let cases = if nested {
                vec![("nested", count - 1, Some(count - 1))]
            } else {
                vec![("hit", count - 1, Some(count - 1)), ("miss", count, None)]
            };
            for (case, last, expected) in cases {
                let mut prompt = tokens_of(last);
                prompt.extend([1, 2, 3, 4]);
                let scan = || model.reusable_prefix_index(&request, &prompt, &key, None, None);
                let indexed_lookup = || {
                    trie.longest_prefix(&prompt, &mut LookupCost::default())
                        .filter(|&index| {
                            let entry = &model.prefix_store.entries[index];
                            model.registered_prefix_serves(&request, entry, &prompt, None)
                        })
                };
                assert_eq!(scan(), expected);
                assert_eq!(indexed_lookup(), expected);
                let scan_time = median_microseconds(|| {
                    black_box(scan());
                });
                let trie_time = median_microseconds(|| {
                    black_box(indexed_lookup());
                });
                println!("{count} | {length} | {case} | {scan_time:.2} | {trie_time:.2}");
            }
            for mut entry in std::mem::take(&mut model.prefix_store.entries) {
                model
                    .step_cancel(&mut entry.session)
                    .expect("entry session cancels");
            }
        }
    }

    // For scale: one prefill of this fixture's few tokens through a tiny model.
    let mut samples: Vec<f64> = (0..15)
        .map(|_| {
            let mut session = model
                .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 1, None)
                .expect("session opens");
            let start = Instant::now();
            black_box(model.step_prefill(&mut session).expect("prefill"));
            let elapsed = start.elapsed().as_secs_f64() * 1e6;
            model.step_cancel(&mut session).expect("session cancels");
            elapsed
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    println!(
        "one prefill step of {} tokens, fixture model: {:.2} us",
        full.len(),
        samples[samples.len() / 2]
    );
}
