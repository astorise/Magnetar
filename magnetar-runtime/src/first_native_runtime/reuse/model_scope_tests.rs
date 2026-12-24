//! Model-bound prefix keys on the production step path
//! (`multiplex-models-and-lora-adapters`, task 3.1). Each test runs the real
//! Qwen Component fixture over Reference CPU through `register_prefix` and the
//! generation entry point, so the scope reaches the fingerprint that decides
//! reuse. Scope is opt-in: with it off the keys are the unscoped ones.

use super::super::production::*;
use super::super::tests::*;
use super::*;
use crate::{
    AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, ModelInstanceId,
    ModelInstanceReadinessChecks, ModelInstanceWarmupPlan, ModelInstanceWarmupPolicy,
};

const SCOPE: &str = "tenant-a";

fn loaded_model() -> ProductionLoadedModel {
    loaded_model_with(ProductionLoadOptions::default())
}

/// The Qwen fixture loaded with `options`. The default options are exactly
/// [`loaded_model`]'s load.
fn loaded_model_with(options: ProductionLoadOptions) -> ProductionLoadedModel {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    ProductionLoadedModel::load_with_options(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
        options,
    )
    .expect("production loading succeeds")
}

/// The KV compatibility a request for `tokens` builds, carrying `scope` as its
/// model scope. Only the scope varies between two calls on one prompt.
fn kv_compatibility_in_scope(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    scope: Option<String>,
) -> crate::KvCacheCompatibility {
    let prepared = model
        .prepare_generation(request(tokens, GenerationParameters::greedy(), 1), None)
        .expect("prepares");
    let generation = &prepared.generation_request;
    let mut compatibility = crate::KvCacheCompatibility::new(
        generation.model.clone(),
        generation.tokenizer.tokenizer_id.clone(),
    );
    compatibility.model_scope = scope;
    let _ = model.cleanup_failed_request(
        &prepared.session,
        Some(generation),
        InferenceApiError::Unsupported {
            reason: "test cleanup".into(),
        },
    );
    compatibility
}

/// A second Model Instance of the same runtime, warmed to serving: the same
/// architecture loaded twice, as multiplexing does.
fn second_serving_instance(model: &mut ProductionLoadedModel) -> ModelInstanceId {
    let id = second_instance(model);
    model
        .runtime
        .model_instances_mut()
        .warmup(
            &id,
            &ModelInstanceWarmupPlan::for_policy(ModelInstanceWarmupPolicy::ValidateMetadataOnly),
            &ModelInstanceReadinessChecks::default(),
        )
        .expect("the second instance warms");
    id
}

/// A second Model Instance of the loaded artifact that is created but not
/// warmed, so not serving. Its definition is the loaded instance's own, so the
/// two differ only in their instance id: the same architecture and artifact.
fn second_instance(model: &mut ProductionLoadedModel) -> ModelInstanceId {
    let definition = model
        .runtime
        .model_instances()
        .instance(model.model_instance_id())
        .expect("the loaded instance is known")
        .definition
        .clone();
    model
        .runtime
        .model_instances_mut()
        .create(definition)
        .expect("the second instance is created")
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
    let _ = model.cleanup_failed_request(
        &prepared.session,
        Some(&prepared.generation_request),
        InferenceApiError::Unsupported {
            reason: "test cleanup".into(),
        },
    );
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

/// The model scope of the compatibility a production step session for
/// `tokens` builds, as the prefix fingerprint sees it.
fn compatibility_scope(model: &mut ProductionLoadedModel, tokens: &[TokenId]) -> Option<String> {
    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(tokens.to_vec()), 1, None)
        .expect("a step session begins");
    let scope = model.prefix_compatibility(&session, None).model_scope;
    model
        .step_cancel(&mut session)
        .expect("the session cancels");
    scope
}

/// Generates with `parameters` through the production entry point.
fn generate_with(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    parameters: GenerationParameters,
    max_new: usize,
) -> Vec<TokenId> {
    model
        .generate(request(tokens, parameters, max_new), None)
        .expect("generation succeeds")
        .result
        .output
        .generated_token_ids
}

#[test]
fn model_scope_is_off_by_default_and_leaves_the_keys_unscoped() {
    let mut model = loaded_model();
    assert_eq!(model.model_bound_prefix_scope(), None);
    assert_eq!(model.model_bound_prefix_instance(), None);

    let full = prompt_tokens(&mut model, "abcdefgh");
    assert_eq!(compatibility_scope(&mut model, &full), None);
    let expected = baseline(&mut model, &full, 4);
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("an unscoped prefix registers");
    let reused = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(reused, expected, "unscoped reuse yields the loop's tokens");
    assert_eq!(model.prefix_reuse_hits(), 1, "unscoped reuse still hits");

    // Setting the opt-in back to None returns to the unscoped keys.
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance));
    model.set_model_bound_prefix_cache(None);
    assert_eq!(model.model_bound_prefix_scope(), None);
}

#[test]
fn same_model_instance_scope_reuses_with_the_loops_tokens() {
    let mut model = loaded_model();
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance));
    let full = prompt_tokens(&mut model, "abcdefgh");
    let scope = compatibility_scope(&mut model, &full)
        .expect("the opted-in step compatibility carries a scope");
    assert!(
        !scope.is_empty(),
        "a serving instance has a non-empty scope"
    );
    assert_eq!(
        Some(scope),
        model.model_bound_prefix_scope(),
        "the compatibility carries the model's bound scope"
    );
    let expected = baseline(&mut model, &full, 4);
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("the scoped prefix registers");
    let reused = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(reused, expected, "scoped reuse yields the loop's tokens");
    assert_eq!(model.prefix_reuse_hits(), 1, "same scope reuses the prefix");
    assert_eq!(model.prefix_reuse_false_matches(), 0);
}

#[test]
fn two_distinct_model_instance_scopes_never_reuse_each_others_prefix() {
    let mut model = loaded_model();
    let first = model.model_instance_id().clone();
    let second = second_serving_instance(&mut model);
    model.set_model_bound_prefix_cache(Some(first));
    let first_scope = model.model_bound_prefix_scope().expect("first scope");
    model.set_model_bound_prefix_cache(Some(second.clone()));
    let second_scope = model.model_bound_prefix_scope().expect("second scope");
    assert_ne!(
        first_scope, second_scope,
        "two instances of one architecture have distinct scopes"
    );

    // Register under the first instance, then look up under the second with
    // identical tokens, adapter set and dtype.
    model.set_model_bound_prefix_cache(Some(model.model_instance_id().clone()));
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let boundary = full.len() - 2;
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("the first instance's prefix registers");
    model.set_model_bound_prefix_cache(Some(second));
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(run, expected, "the second instance computes its own prefix");
    assert_eq!(model.prefix_reuse_hits(), 0, "no cross-scope reuse");
    assert_eq!(model.prefix_reuse_misses(), 1, "the lookup missed");
    assert_eq!(
        model.prefix_reuse_false_matches(),
        1,
        "the same-scope registration was refused by its scope"
    );
}

#[test]
fn a_model_instance_that_is_not_serving_fails_the_scope_closed() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let cold = second_instance(&mut model);
    model.set_model_bound_prefix_cache(Some(cold));
    assert_eq!(
        model.model_bound_prefix_scope().as_deref(),
        Some(""),
        "a non-serving instance yields the empty scope"
    );

    let boundary = full.len() - 2;
    assert!(
        model
            .register_prefix(SCOPE, None, &full[..boundary])
            .is_err(),
        "an empty scope fails the fingerprint closed, so nothing registers"
    );
    assert_eq!(model.registered_prefix_count(), 0);
    // The engine's KV carries the same empty scope, which KV compatibility
    // refuses, so the opted-in generation fails closed instead of running on
    // unscoped KV. Generation with the opt-in off is unaffected.
    let refused = model.generate(
        request(
            &full,
            GenerationParameters::greedy().with_prefix_scope(SCOPE),
            4,
        ),
        None,
    );
    assert!(
        refused.is_err(),
        "KV under an empty scope is refused: nothing is generated on it"
    );
    assert_eq!(model.prefix_reuse_hits(), 0);
    model.set_model_bound_prefix_cache(None);
    assert_eq!(
        generate_with(&mut model, &full, GenerationParameters::greedy(), 4),
        expected,
        "with the opt-in off the loop's tokens are unchanged"
    );
}

#[test]
fn load_leaves_warmup_tracking_off_unless_the_option_is_set() {
    let model = loaded_model();
    assert!(
        model.runtime.model_instances().warmup_tracker().is_none(),
        "the default load does not track warmup"
    );
}

#[test]
fn the_warmup_tracking_load_option_enables_tracking_and_the_loaded_instance_is_served() {
    let mut model = loaded_model_with(ProductionLoadOptions {
        warmup_tracking: true,
        ..Default::default()
    });
    assert!(
        model.runtime.model_instances().warmup_tracker().is_some(),
        "the option enables tracking before the instance is created"
    );
    let instance = model.model_instance_id().clone();
    let identity = model
        .runtime
        .model_instances()
        .serving_identity(&instance)
        .expect("the tracked load's Ready transition is a warmup, so the instance is served");
    model.set_model_bound_prefix_cache(Some(instance));
    assert_eq!(
        model.model_bound_prefix_scope(),
        Some(identity.cache_scope()),
        "the opted-in scope is the loaded instance's serving identity"
    );
}

#[test]
fn kv_scope_is_unset_by_default_and_matches_the_unscoped_compatibility() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let scope = model.model_bound_prefix_scope();
    assert_eq!(scope, None);
    let compatibility = kv_compatibility_in_scope(&mut model, &full, scope);
    assert_eq!(compatibility.model_scope, None);
    assert_eq!(compatibility.validate_reuse(&compatibility), Ok(()));
}

#[test]
fn kv_from_two_model_scopes_never_reuse_each_other_and_the_same_scope_does() {
    let mut model = loaded_model();
    let first = model.model_instance_id().clone();
    let second = second_serving_instance(&mut model);
    let full = prompt_tokens(&mut model, "abcdefgh");

    model.set_model_bound_prefix_cache(Some(first));
    let first_scope = model.model_bound_prefix_scope();
    let cached = kv_compatibility_in_scope(&mut model, &full, first_scope.clone());
    let same_scope = kv_compatibility_in_scope(&mut model, &full, first_scope);

    model.set_model_bound_prefix_cache(Some(second));
    let second_scope = model.model_bound_prefix_scope();
    let other_scope = kv_compatibility_in_scope(&mut model, &full, second_scope);
    let unscoped = kv_compatibility_in_scope(&mut model, &full, None);

    assert_eq!(cached.validate_reuse(&same_scope), Ok(()));
    assert_eq!(
        cached.validate_reuse(&other_scope),
        Err(crate::KvCacheError::CacheModelMismatch),
        "identical tokens under another instance's scope are refused"
    );
    assert_eq!(
        cached.validate_reuse(&unscoped),
        Err(crate::KvCacheError::CacheModelMismatch),
        "a scoped cache is never reused unscoped"
    );
}

#[test]
fn a_non_serving_instance_scope_fails_kv_reuse_closed() {
    let mut model = loaded_model();
    let cold = second_instance(&mut model);
    model.set_model_bound_prefix_cache(Some(cold));
    let full = prompt_tokens(&mut model, "abcdefgh");
    let scope = model.model_bound_prefix_scope();
    assert_eq!(
        scope.as_deref(),
        Some(""),
        "the scope of a non-serving instance is empty"
    );
    let empty = kv_compatibility_in_scope(&mut model, &full, scope);
    assert_eq!(
        empty.validate_reuse(&empty),
        Err(crate::KvCacheError::CacheModelMismatch),
        "an empty scope never matches, even against an identical compatibility"
    );
}

#[test]
fn an_adapter_activation_that_advances_the_serving_generation_refuses_prior_kv() {
    let mut model = loaded_model_with(ProductionLoadOptions {
        warmup_tracking: true,
        ..Default::default()
    });
    let serving = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(serving.clone()));
    let full = prompt_tokens(&mut model, "abcdefgh");

    let before = model.model_bound_prefix_scope();
    assert!(
        before.as_deref().is_some_and(|scope| !scope.is_empty()),
        "the tracked, serving instance has a non-empty scope"
    );
    let prior = kv_compatibility_in_scope(&mut model, &full, before.clone());
    assert_eq!(prior.validate_reuse(&prior), Ok(()));

    let adapter = AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("a valid adapter name"),
        AdapterRevision::new("1").expect("a valid adapter revision"),
        AdapterDigest::parse(format!("sha256:{}", "a".repeat(64))).expect("a valid digest"),
    )]);
    model
        .runtime
        .model_instances_mut()
        .activate_adapters(&serving, adapter, "session:opaque", true)
        .expect("the adapter set activates");

    let after = model.model_bound_prefix_scope();
    assert!(
        after.as_deref().is_some_and(|scope| !scope.is_empty()),
        "the instance still serves after the activation"
    );
    assert_ne!(
        before, after,
        "the activation advanced the serving generation"
    );
    let current = kv_compatibility_in_scope(&mut model, &full, after);
    assert_eq!(
        prior.validate_reuse(&current),
        Err(crate::KvCacheError::CacheModelMismatch),
        "KV computed before the activation is not reused after it"
    );
}

/// The model scopes of every KV state the engine holds, committed or pending.
fn held_kv_scopes(model: &ProductionLoadedModel) -> Vec<Option<String>> {
    let engine = &model.execution_engine;
    let mut scopes = Vec::new();
    for states in [&engine.kv_states, &engine.pending_kv_states] {
        let states = states.lock().expect("the KV state lock is not poisoned");
        scopes.extend(
            states
                .values()
                .map(|state| state.compatibility.model_scope.clone()),
        );
    }
    scopes
}

/// Greedy tokens of a step session over `tokens`: prefill, then commit and
/// decode each step, as the generation loop does.
fn stepped_tokens(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    max_new: usize,
) -> Vec<TokenId> {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.to_vec()), max_new)
        .expect("a step session begins");
    let mut logits = model.step_prefill(&mut session).expect("prefill");
    let mut produced = Vec::new();
    for index in 0..max_new {
        let token = crate::first_native_runtime::session_steps::greedy_token_from_logits(&logits)
            .expect("the logits pick a token");
        produced.push(token);
        model
            .step_commit(&mut session, token)
            .expect("the token commits");
        if index + 1 < max_new {
            logits = model.step_decode(&mut session).expect("decode");
        }
    }
    model.step_finish(&mut session).expect("finish");
    produced
}

#[test]
fn engine_kv_scope_is_none_while_the_opt_in_is_off() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 1)
        .expect("a step session begins");
    model.step_prefill(&mut session).expect("prefill");
    let scopes = held_kv_scopes(&model);
    assert!(!scopes.is_empty(), "the prefill holds a KV state");
    assert!(
        scopes.iter().all(Option::is_none),
        "with the opt-in off the engine's KV is unscoped: {scopes:?}"
    );
    model.step_cancel(&mut session).expect("cancel");
}

#[test]
fn opt_in_off_step_path_matches_the_generation_loop_and_stays_unscoped() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    assert_eq!(
        stepped_tokens(&mut model, &full, 4),
        expected,
        "the unscoped step path yields the loop's tokens"
    );
    assert_eq!(model.model_bound_prefix_scope(), None);
}

#[test]
fn engine_kv_is_scoped_by_the_opted_in_instance_on_the_step_path() {
    let mut model = loaded_model_with(ProductionLoadOptions {
        warmup_tracking: true,
        ..Default::default()
    });
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance));
    let expected = model
        .model_bound_prefix_scope()
        .expect("the opted-in scope");
    assert!(!expected.is_empty(), "a tracked loaded instance is served");
    let full = prompt_tokens(&mut model, "abcdefgh");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 1)
        .expect("a step session begins");
    model.step_prefill(&mut session).expect("prefill");
    let scopes = held_kv_scopes(&model);
    assert!(
        !scopes.is_empty()
            && scopes
                .iter()
                .all(|scope| scope.as_deref() == Some(expected.as_str())),
        "the KV the engine computes carries the opted-in instance's scope: {scopes:?}"
    );
    model.step_cancel(&mut session).expect("cancel");
}

#[test]
fn same_scope_step_session_reuses_its_kv_and_its_tokens_equal_the_loops() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance));
    assert_eq!(
        stepped_tokens(&mut model, &full, 4),
        expected,
        "decode under the same scope reads the KV the prefill committed"
    );
}

#[test]
fn kv_from_two_model_scopes_is_never_decoded_under_the_other_scope() {
    let mut model = loaded_model();
    let first = model.model_instance_id().clone();
    let second = second_serving_instance(&mut model);
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);

    model.set_model_bound_prefix_cache(Some(first.clone()));
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 4)
        .expect("a step session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    let token = crate::first_native_runtime::session_steps::greedy_token_from_logits(&logits)
        .expect("a token");
    model.step_commit(&mut session, token).expect("commit");

    // Identical tokens and adapter set, another instance's scope: refused.
    model.set_model_bound_prefix_cache(Some(second.clone()));
    assert!(
        model.step_decode(&mut session).is_err(),
        "KV computed under the first scope is not decoded under the second"
    );
    model.set_model_bound_prefix_cache(Some(first));
    let resumed = model
        .step_decode(&mut session)
        .expect("the same scope decodes its own KV");
    let next = crate::first_native_runtime::session_steps::greedy_token_from_logits(&resumed)
        .expect("a token");
    assert_eq!(
        next, expected[1],
        "the resumed decode yields the loop's token"
    );
    model.step_cancel(&mut session).expect("cancel");

    // A fresh session under the second scope computes its own KV and matches.
    model.set_model_bound_prefix_cache(Some(second));
    assert_eq!(
        stepped_tokens(&mut model, &full, 4),
        expected,
        "the second scope computes its own prefill and yields the loop's tokens"
    );
}

#[test]
fn adapter_activation_on_the_tracked_instance_refuses_kv_computed_before_it() {
    let mut model = loaded_model_with(ProductionLoadOptions {
        warmup_tracking: true,
        ..Default::default()
    });
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance.clone()));
    let full = prompt_tokens(&mut model, "abcdefgh");
    let before = model.model_bound_prefix_scope();
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 4)
        .expect("a step session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    let token = crate::first_native_runtime::session_steps::greedy_token_from_logits(&logits)
        .expect("a token");
    model.step_commit(&mut session, token).expect("commit");

    let adapter = AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("a valid adapter name"),
        AdapterRevision::new("1").expect("a valid adapter revision"),
        AdapterDigest::parse(format!("sha256:{}", "a".repeat(64))).expect("a valid digest"),
    )]);
    model
        .runtime
        .model_instances_mut()
        .activate_adapters(&instance, adapter, "session:opaque", true)
        .expect("the adapter set activates");
    let after = model.model_bound_prefix_scope();
    assert_ne!(before, after, "the activation advances the scope");
    assert!(
        model.step_decode(&mut session).is_err(),
        "KV computed before the activation is refused after it"
    );
    model.step_cancel(&mut session).expect("cancel");
}

/// A chunked (span) prefill continues through `take_pending_kv_state`, which
/// re-verifies the model scope like `decode_kv_state` does: the pending KV a
/// first span stored under one instance's scope is refused when the
/// continuation runs under another instance's scope, and taken again when
/// the opt-in returns to the first scope, which then finishes the prefill
/// and yields the generation loop's tokens.
#[test]
fn span_prefill_continuation_refuses_a_pending_kv_from_another_model_scope() {
    let mut model = loaded_model();
    let first = model.model_instance_id().clone();
    let second = second_serving_instance(&mut model);
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);

    model.set_model_bound_prefix_cache(Some(first.clone()));
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 4)
        .expect("a step session begins");
    // Two spans: the first fixes the pass length, the second continues it.
    let prompt_len = session.prompt_token_count();
    let first_rows = prompt_len.div_ceil(2);
    let rest = prompt_len - first_rows;
    assert!(
        model
            .step_prefill_span(&mut session, first_rows)
            .expect("the first span runs")
            .is_none(),
        "the prompt is still arriving after the first span"
    );

    // The continuation under the second instance's scope is refused at the
    // take: the pending state carries the first instance's scope.
    model.set_model_bound_prefix_cache(Some(second));
    assert!(
        matches!(
            model.step_prefill_span(&mut session, rest),
            Err(InferenceApiError::KvCacheUnavailable { reason })
                if reason.contains("model scope")
        ),
        "a pending KV state from another model scope is refused at take_pending_kv_state"
    );

    // Back under the first scope the same pending state is taken, the
    // prefill completes and the generation matches the loop's tokens.
    model.set_model_bound_prefix_cache(Some(first));
    let mut logits = model
        .step_prefill_span(&mut session, rest)
        .expect("the same scope continues its own prefill")
        .expect("the last span returns the prompt's logits");
    let mut produced = Vec::new();
    for index in 0..4 {
        let token = crate::first_native_runtime::session_steps::greedy_token_from_logits(&logits)
            .expect("the logits pick a token");
        produced.push(token);
        model
            .step_commit(&mut session, token)
            .expect("the token commits");
        if index + 1 < 4 {
            logits = model.step_decode(&mut session).expect("decode");
        }
    }
    model.step_finish(&mut session).expect("finish");
    assert_eq!(
        produced, expected,
        "the same-scope continuation yields the loop's tokens"
    );
}

/// The scenario task 3.1 named: an adapter activation between two prefill
/// spans advances the serving generation, so the pending KV the first span
/// stored is refused at the continuation's take. Cancelling the session
/// still cleans the refused state up: discard does not re-check the scope.
#[test]
fn adapter_activation_between_prefill_spans_refuses_the_pending_kv() {
    let mut model = loaded_model_with(ProductionLoadOptions {
        warmup_tracking: true,
        ..Default::default()
    });
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance.clone()));
    let before = model.model_bound_prefix_scope();
    assert!(
        before.as_deref().is_some_and(|scope| !scope.is_empty()),
        "the tracked, serving instance has a non-empty scope"
    );
    let full = prompt_tokens(&mut model, "abcdefgh");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 4)
        .expect("a step session begins");
    let prompt_len = session.prompt_token_count();
    let first_rows = prompt_len.div_ceil(2);
    let rest = prompt_len - first_rows;
    assert!(
        model
            .step_prefill_span(&mut session, first_rows)
            .expect("the first span runs")
            .is_none(),
        "the prompt is still arriving after the first span"
    );

    let adapter = AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("a valid adapter name"),
        AdapterRevision::new("1").expect("a valid adapter revision"),
        AdapterDigest::parse(format!("sha256:{}", "a".repeat(64))).expect("a valid digest"),
    )]);
    model
        .runtime
        .model_instances_mut()
        .activate_adapters(&instance, adapter, "session:opaque", true)
        .expect("the adapter set activates");
    let after = model.model_bound_prefix_scope();
    assert_ne!(before, after, "the activation advances the scope");

    assert!(
        matches!(
            model.step_prefill_span(&mut session, rest),
            Err(InferenceApiError::KvCacheUnavailable { reason })
                if reason.contains("model scope")
        ),
        "the pending KV computed before the activation is refused at the take"
    );
    model
        .step_cancel(&mut session)
        .expect("cancel cleans the refused pending state up");
}
