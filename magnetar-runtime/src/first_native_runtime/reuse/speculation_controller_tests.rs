//! Production-path tests of the speculation controller (`verify-speculative-and-
//! mtp-generation`, task 2.4). The step path runs on the real Qwen Component
//! fixture over Reference CPU. Each test checks the observable outcome of the
//! controller: tokens equal the generation loop's, draft lengths follow the
//! ladder within the bound, low acceptance turns a request target-only for its
//! remaining steps, and the kill switch keeps a request target-only throughout.

use super::super::production::*;
use super::super::tests::*;
use super::*;
use crate::speculative_generation::SpeculationSettings;
use std::ops::ControlFlow;

const NEW_TOKENS: usize = 12;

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

/// The generation loop's greedy tokens: the reference every route must match.
fn baseline(model: &mut ProductionLoadedModel, tokens: &[TokenId], max_new: usize) -> Vec<TokenId> {
    model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(tokens.to_vec()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(max_new),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids
}

fn enabled(k: usize) -> SpeculationSettings {
    SpeculationSettings {
        enabled: true,
        max_draft_tokens: k,
        ..SpeculationSettings::default()
    }
}

/// Runs the step path under `settings` with `propose`, the way the production
/// speculative loop does, and returns the generation.
fn run_steps(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    settings: &SpeculationSettings,
    propose: &mut DraftProposer<'_>,
) -> StepGeneration {
    model
        .generate_tokens_by_steps(
            tokens,
            &GenerationParameters::greedy(),
            NEW_TOKENS,
            None,
            settings,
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

/// Drafts that are the loop's own next tokens: every draft is accepted.
fn correct_drafts(
    truth: Vec<TokenId>,
    prompt_len: usize,
) -> impl FnMut(&[TokenId], usize) -> Vec<TokenId> {
    move |history: &[TokenId], k: usize| {
        let emitted = history.len() - prompt_len;
        truth[emitted..].iter().take(k).copied().collect()
    }
}

/// Drafts one above the loop's next token: every draft is rejected.
fn wrong_drafts(
    truth: Vec<TokenId>,
    prompt_len: usize,
) -> impl FnMut(&[TokenId], usize) -> Vec<TokenId> {
    move |history: &[TokenId], k: usize| {
        let emitted = history.len() - prompt_len;
        truth[emitted..]
            .iter()
            .take(k)
            .map(|token| token.wrapping_add(1))
            .collect()
    }
}

#[test]
fn controlled_greedy_tokens_match_the_loop_and_report_usage() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, NEW_TOKENS);
    assert_eq!(expected.len(), NEW_TOKENS, "reference stopped early");
    let settings = enabled(4);

    // All drafts accepted: the controller stays at the bound.
    let mut seen = Vec::new();
    let mut right = correct_drafts(expected.clone(), tokens.len());
    let mut propose = |history: &[TokenId], k: usize| {
        seen.push(k);
        right(history, k)
    };
    let accepted = run_steps(&mut model, &tokens, &settings, &mut propose);
    assert_eq!(
        accepted.tokens, expected,
        "all-accepted run is the loop's tokens"
    );
    assert!(seen.iter().all(|&k| k == 4), "lengths {seen:?}");
    let stats = accepted.speculation.expect("usage reports speculation");
    assert!(stats.drafted_tokens > 0, "{stats:?}");
    assert_eq!(stats.accepted_tokens, stats.drafted_tokens, "{stats:?}");
    assert_eq!(stats.generated_tokens, NEW_TOKENS as u64, "{stats:?}");

    // All drafts rejected: tokens still equal the loop's, and usage counts zero
    // accepted drafts against the drafted ones.
    let mut wrong = wrong_drafts(expected.clone(), tokens.len());
    let mut propose = |history: &[TokenId], k: usize| wrong(history, k);
    let rejected = run_steps(&mut model, &tokens, &settings, &mut propose);
    assert_eq!(
        rejected.tokens, expected,
        "all-rejected run is the loop's tokens"
    );
    let stats = rejected.speculation.expect("usage reports speculation");
    assert!(stats.drafted_tokens > 0, "{stats:?}");
    assert_eq!(stats.accepted_tokens, 0, "{stats:?}");
}

#[test]
fn draft_length_adapts_down_within_the_bound_on_rejection() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, NEW_TOKENS);
    assert_eq!(expected.len(), NEW_TOKENS, "reference stopped early");

    let mut seen = Vec::new();
    let mut wrong = wrong_drafts(expected.clone(), tokens.len());
    let mut propose = |history: &[TokenId], k: usize| {
        seen.push(k);
        wrong(history, k)
    };
    let run = run_steps(&mut model, &tokens, &enabled(4), &mut propose);
    assert_eq!(run.tokens, expected);
    // Ladder over bound 4 is [1, 2, 4]: two rejected steps back off to one
    // draft, then the window (8 speculative steps, all rejected) ends the
    // request's speculation, so the remaining steps draft nothing.
    assert_eq!(seen, vec![4, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0]);
    assert!(seen.iter().all(|&k| k <= 4), "lengths {seen:?}");
}

#[test]
fn low_acceptance_falls_back_to_target_only_for_the_rest_of_the_request() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, NEW_TOKENS);
    assert_eq!(expected.len(), NEW_TOKENS, "reference stopped early");

    let mut wrong = wrong_drafts(expected.clone(), tokens.len());
    let mut propose = |history: &[TokenId], k: usize| wrong(history, k);
    let run = run_steps(&mut model, &tokens, &enabled(4), &mut propose);
    assert_eq!(run.tokens, expected, "fallback keeps the loop's tokens");
    let stats = run.speculation.expect("usage reports speculation");
    // Eight drafted steps (4, 2, 1, 1, 1, 1, 1, 1 drafts) are the window; the
    // three steps after it run target-only and draft nothing.
    assert_eq!(stats.steps, 11, "{stats:?}");
    assert_eq!(stats.drafted_tokens, 4 + 2 + 6, "{stats:?}");
    assert_eq!(stats.accepted_tokens, 0, "{stats:?}");
    assert_eq!(stats.target_only_steps, 3, "{stats:?}");
}

#[test]
fn kill_switch_keeps_every_step_target_only() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = baseline(&mut model, &tokens, NEW_TOKENS);
    assert_eq!(expected.len(), NEW_TOKENS, "reference stopped early");

    for value in ["1", "true", "YES", " on "] {
        let settings = speculation_for_request(&enabled(4), Some(value));
        assert!(!settings.enabled, "{value:?} must disable speculation");
        // Proposals that would be accepted, if the session ever asked for them.
        let mut asked = 0usize;
        let mut right = correct_drafts(expected.clone(), tokens.len());
        let mut propose = |history: &[TokenId], k: usize| {
            asked += 1;
            right(history, k)
        };
        let run = run_steps(&mut model, &tokens, &settings, &mut propose);
        assert_eq!(run.tokens, expected, "{value:?}: target-only tokens");
        assert!(run.speculation.is_none(), "{value:?}: no speculation stats");
        assert_eq!(asked, 0, "{value:?}: no draft was requested for any step");
    }
}

#[test]
fn kill_switch_leaves_speculation_on_when_unset_or_falsy() {
    let requested = enabled(4);
    assert!(speculation_for_request(&requested, None).enabled);
    assert!(speculation_for_request(&requested, Some("0")).enabled);
    assert!(speculation_for_request(&requested, Some("off")).enabled);
}
