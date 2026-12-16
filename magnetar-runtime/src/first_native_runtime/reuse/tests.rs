//! Tests of the production prefix-reuse and speculation path. They run on the
//! real Qwen Component fixture over Reference CPU, as the step-API tests do.

use super::super::production::*;
use super::super::tests::*;
use super::*;
use crate::speculative_generation::SpeculationSettings;
use crate::{AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision};
use std::ops::ControlFlow;

const SCOPE: &str = "tenant-a";

fn loaded_model() -> ProductionLoadedModel {
    loaded_model_over(production_shaped_canonical_fixture())
}

fn loaded_model_over(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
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
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("production loading succeeds")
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

fn speculative(k: usize) -> SpeculationSettings {
    SpeculationSettings {
        enabled: true,
        max_draft_tokens: k,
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
fn speculation_is_refused_for_stochastic_selection() {
    // The default parameters sample (temperature 1, sampling enabled).
    let stochastic = GenerationParameters::default().with_speculation(speculative(4));
    let error = stochastic
        .validate()
        .expect_err("stochastic speculation is refused");
    assert!(
        matches!(&error, GenerationError::ParameterInvalid { parameter, .. } if *parameter == "speculation"),
        "{error:?}"
    );
    // Greedy selection is accepted, and so is the disabled default.
    assert!(
        GenerationParameters::greedy()
            .with_speculation(speculative(4))
            .validate()
            .is_ok()
    );
    assert!(GenerationParameters::default().validate().is_ok());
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
    let sampled = GenerationParameters::default().with_prefix_scope(SCOPE);
    assert!(step_path_refusal(&sampled).is_some_and(|reason| reason.contains("greedy")));
    let banned = GenerationParameters {
        banned_token_ids: vec![3],
        ..greedy.clone()
    };
    assert!(step_path_refusal(&banned).is_some());
    let penalised = GenerationParameters {
        repetition_penalty: Some(1.1),
        ..greedy.clone()
    };
    assert!(step_path_refusal(&penalised).is_some());
    let precision = greedy
        .clone()
        .with_kv_precisions(KvPrecisions::uniform(KvStorePrecision::Bf16));
    assert!(step_path_refusal(&precision).is_some_and(|reason| reason.contains("KV precision")));
    let with_adapter = greedy.with_adapter_set(adapter('a'));
    assert!(step_path_refusal(&with_adapter).is_some_and(|reason| reason.contains("adapter")));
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

    // The same scope under a different adapter identity is also a miss. The
    // request is refused on the step path (no adapter support there), so the
    // lookup is exercised through the key directly.
    model
        .register_prefix(SCOPE, Some(&adapter('a')), &full[..boundary])
        .expect("adapter-scoped prefix registers");
    assert_eq!(model.registered_prefix_count(), 2);
    let mut reject = |_: &[TokenId], _: usize| Vec::new();
    let generation = model
        .generate_tokens_by_steps(
            &full,
            3,
            Some(&sharing_key(SCOPE, None)),
            &SpeculationSettings::default(),
            &[],
            &mut reject,
            &mut |_| false,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("generation runs");
    assert_eq!(generation.tokens, expected);
    assert_eq!(
        model.prefix_reuse_hits(),
        1,
        "only the base-model registration matched"
    );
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
fn the_adapter_identity_is_refused_on_the_step_path_and_carried_by_kv_compatibility() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let Err(error) = model.generate(
        request(
            &full,
            GenerationParameters::greedy()
                .with_prefix_scope(SCOPE)
                .with_adapter_set(adapter('a')),
            2,
        ),
        None,
    ) else {
        panic!("the step path must refuse an adapter set");
    };
    assert!(
        matches!(&error, InferenceApiError::Unsupported { reason } if reason.contains("adapter")),
        "{error:?}"
    );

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
            max_new,
            None,
            &speculative(4),
            &[],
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
    let mut target = PrefilledTarget {
        inner: ProductionVerifyTarget::new(&mut model, &mut session),
        prompt: tokens.clone(),
        first,
    };
    let other = vec![tokens[0]];
    assert!(target.prefill_greedy(&other).is_err());
    assert_eq!(target.prefill_greedy(&tokens), Ok(first));
    drop(target);
    model.step_cancel(&mut session).expect("cancel");
}
