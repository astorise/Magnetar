//! Recurrent state through the step API on the tiny Qwen3.5 hybrid checkpoint
//! (`fixtures/qwen3_5/hybrid`, `support-qwen38-flash-next`).
//!
//! Two paths that used to be safe misses or refusals:
//! - prefix reuse forks the prefix's recurrent state at its committed boundary
//!   into the reusing session, so the suffix continues from it;
//! - a verification pass that accepts only some drafts replays its accepted
//!   rows, so the recurrent state is the state at the accepted frontier.
//!
//! Every result is compared with a whole-prompt step session over the same
//! tokens, on logits (the state reaches the logits, so a wrong state moves
//! them) and on the tokens the session then generates.

use crate::logit_comparison::{Format, cpu_providers, load_checkpoint};
use magnetar_runtime::{
    FirstNativePrefixPrefill, FirstNativeStepPhase, FirstNativeStepSession, ProductionLoadedModel,
    PromptInput, TokenId,
};

/// The reference prompt of the checkpoint (`fixtures/qwen3_5/README.md`).
const PROMPT: [TokenId; 18] = [
    5, 17, 33, 8, 41, 3, 60, 12, 9, 27, 44, 19, 7, 52, 30, 11, 38, 21,
];

/// Largest tolerated logit difference between two computations of one state.
const TOLERANCE: f32 = 1e-3;

/// The sharing scope the prefix and the reusing session both carry.
const SCOPE: &str = "recurrent-step-session-test";

fn hybrid_model() -> ProductionLoadedModel {
    let provider = cpu_providers()[0].0.clone();
    load_checkpoint(
        provider,
        "qwen3_5",
        "hybrid",
        Format::HuggingFace,
        "qwen3_5_text",
        None,
    )
    .0
}

/// Lowest index of the largest logit, the greedy choice.
fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as TokenId
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: row length");
    let difference = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        difference <= TOLERANCE,
        "{what}: max |logit difference| {difference:e}"
    );
    assert_eq!(argmax(actual), argmax(expected), "{what}: greedy choice");
}

/// The whole-prompt step session's last-row logits for `tokens`, prefilled in
/// one pass and cancelled afterwards.
fn whole_prefill_logits(model: &mut ProductionLoadedModel, tokens: &[TokenId]) -> Vec<f32> {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.to_vec()), 1)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("whole prefill");
    model.step_cancel(&mut session).expect("cancel");
    logits
}

/// The greedy continuation of `prompt`: `count` tokens, each the argmax of the
/// whole-prompt prefill over everything before it.
fn greedy_reference(
    model: &mut ProductionLoadedModel,
    prompt: &[TokenId],
    count: usize,
) -> Vec<TokenId> {
    let mut sequence = prompt.to_vec();
    let mut tokens = Vec::new();
    for _ in 0..count {
        let token = argmax(&whole_prefill_logits(model, &sequence));
        tokens.push(token);
        sequence.push(token);
    }
    tokens
}

/// Commits `token` on `session` and decodes one row, returning the logits
/// that predict the token after it.
fn commit_and_decode(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    token: TokenId,
) -> Vec<f32> {
    model.step_commit(session, token).expect("commit");
    model.step_decode(session).expect("decode step")
}

#[test]
fn recurrent_prefix_reuse_forks_the_state_at_the_boundary() {
    let mut model = hybrid_model();
    let boundary = 9;
    let expected_logits = whole_prefill_logits(&mut model, &PROMPT);
    let expected_tokens = greedy_reference(&mut model, &PROMPT, 3);

    // A prefix prefilled over exactly the boundary, its first token committed.
    let mut prefix = model
        .begin_step_session_in_scope(
            PromptInput::TokenIds(PROMPT[..boundary].to_vec()),
            4,
            Some(SCOPE),
        )
        .expect("prefix session begins");
    let prefix_logits = model.step_prefill(&mut prefix).expect("prefix prefill");
    model
        .step_commit(&mut prefix, argmax(&prefix_logits))
        .expect("prefix commit");

    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(PROMPT.to_vec()), 4, Some(SCOPE))
        .expect("session begins");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary)
        .expect("prefix reuse");
    let FirstNativePrefixPrefill::Reused { logits } = outcome else {
        panic!("a committed frontier must be reused, got {outcome:?}");
    };
    assert_close(&logits, &expected_logits, "reused prompt logits");
    assert_eq!(session.phase(), FirstNativeStepPhase::PrefillPending);

    let mut tokens = vec![argmax(&logits)];
    let mut next = commit_and_decode(&mut model, &mut session, tokens[0]);
    for _ in 1..3 {
        let token = argmax(&next);
        tokens.push(token);
        next = commit_and_decode(&mut model, &mut session, token);
    }
    assert_eq!(tokens, expected_tokens, "tokens after the reused prefix");
    model.step_cancel(&mut session).expect("cancel");
    model.step_cancel(&mut prefix).expect("cancel prefix");
}

#[test]
fn a_prefix_still_pending_is_a_safe_miss_for_recurrent_graphs() {
    let mut model = hybrid_model();
    let boundary = 9;
    let mut prefix = model
        .begin_step_session_in_scope(
            PromptInput::TokenIds(PROMPT[..boundary].to_vec()),
            4,
            Some(SCOPE),
        )
        .expect("prefix session begins");
    model.step_prefill(&mut prefix).expect("prefix prefill");

    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(PROMPT.to_vec()), 4, Some(SCOPE))
        .expect("session begins");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary)
        .expect("a miss is not an error");
    assert!(
        matches!(outcome, FirstNativePrefixPrefill::Miss { .. }),
        "{outcome:?}"
    );
    assert_eq!(session.phase(), FirstNativeStepPhase::Open);

    // The caller's whole-prompt fallback still matches the uncached logits.
    let logits = model.step_prefill(&mut session).expect("whole prefill");
    assert_close(
        &logits,
        &whole_prefill_logits(&mut model, &PROMPT),
        "fallback logits",
    );
    model.step_cancel(&mut session).expect("cancel");
    model.step_cancel(&mut prefix).expect("cancel prefix");
}

/// A verification pass over `[pending, g1, wrong]` accepting `accepted` of its
/// drafts commits and then decodes exactly as the whole sequence does.
fn partial_verify_matches_whole_sequence(accepted: usize) {
    let mut model = hybrid_model();
    let expected = greedy_reference(&mut model, &PROMPT, 3);
    let (t0, g1, g2) = (expected[0], expected[1], expected[2]);
    // Drafts after the pending token: the true continuation, then a token
    // the target rejects, so the pass has rows past the accepted frontier.
    let wrong = (g2 + 1) % 64;
    let drafts = [g1, wrong];

    let mut session = model
        .begin_step_session(PromptInput::TokenIds(PROMPT.to_vec()), 4)
        .expect("session begins");
    let prefill = model.step_prefill(&mut session).expect("prefill");
    assert_eq!(argmax(&prefill), t0);
    model.step_commit(&mut session, t0).expect("commit");

    let rows = model.step_verify(&mut session, &drafts).expect("verify");
    assert_close(
        &rows[0],
        &whole_prefill_logits(&mut model, &[PROMPT.as_slice(), &[t0]].concat()),
        "verify row after the pending token",
    );
    assert_close(
        &rows[1],
        &whole_prefill_logits(&mut model, &[PROMPT.as_slice(), &[t0, g1]].concat()),
        "verify row after the first draft",
    );
    let next = argmax(&rows[accepted]);
    model
        .step_commit_verified(&mut session, accepted, next)
        .expect("partial verified commit");
    assert_eq!(session.phase(), FirstNativeStepPhase::Committed);

    // The decode row of `next` predicts the token after it: the whole
    // sequence's prediction, which the replayed state has to reproduce.
    let committed: Vec<TokenId> = [&[t0][..], &drafts[..accepted], &[next]].concat();
    let decoded = model
        .step_decode(&mut session)
        .expect("decode after commit");
    let expected_next = whole_prefill_logits(&mut model, &[PROMPT.as_slice(), &committed].concat());
    assert_close(&decoded, &expected_next, "logits after a partial commit");
    model.step_cancel(&mut session).expect("cancel");
}

#[test]
fn partial_verify_commit_replays_to_the_accepted_frontier_after_one_draft() {
    partial_verify_matches_whole_sequence(1);
}

#[test]
fn partial_verify_commit_replays_to_the_accepted_frontier_with_no_draft() {
    partial_verify_matches_whole_sequence(0);
}
