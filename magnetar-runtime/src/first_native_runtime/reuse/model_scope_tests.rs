//! Model-bound prefix keys on the production step path
//! (`multiplex-models-and-lora-adapters`, task 3.1). Each test runs the real
//! Qwen Component fixture over Reference CPU through `register_prefix` and the
//! generation entry point, so the scope reaches the fingerprint that decides
//! reuse. Scope is opt-in: with it off the keys are the unscoped ones.

use super::super::production::*;
use super::super::tests::*;
use super::*;
use crate::{
    ModelInstanceId, ModelInstanceReadinessChecks, ModelInstanceWarmupPlan,
    ModelInstanceWarmupPolicy,
};

const SCOPE: &str = "tenant-a";

fn loaded_model() -> ProductionLoadedModel {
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
    ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("production loading succeeds")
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
    let cold = second_instance(&mut model);
    model.set_model_bound_prefix_cache(Some(cold));
    assert_eq!(
        model.model_bound_prefix_scope().as_deref(),
        Some(""),
        "a non-serving instance yields the empty scope"
    );

    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &full, 4);
    let boundary = full.len() - 2;
    assert!(
        model
            .register_prefix(SCOPE, None, &full[..boundary])
            .is_err(),
        "an empty scope fails the fingerprint closed, so nothing registers"
    );
    assert_eq!(model.registered_prefix_count(), 0);
    let run = generate_with(
        &mut model,
        &full,
        GenerationParameters::greedy().with_prefix_scope(SCOPE),
        4,
    );
    assert_eq!(
        run, expected,
        "the whole prompt prefills to the loop's tokens"
    );
    assert_eq!(model.prefix_reuse_hits(), 0);
}
