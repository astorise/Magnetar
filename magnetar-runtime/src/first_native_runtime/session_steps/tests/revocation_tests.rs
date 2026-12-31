//! A step session whose kernel is revoked between two of its steps.

use super::super::super::kernel_delivery_tests::{delivered_in, names};
use super::super::super::kernel_release_tests::{Model, load};
use super::super::together::NotShared;
use super::together_tests::rows;
use super::*;
use crate::KernelObservationKind;
use crate::KernelSwapState;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{Delivery, config};
use crate::kernel_registry::RevocationInFlightPolicy;

const POLICIES: [RevocationInFlightPolicy; 4] = [
    RevocationInFlightPolicy::AllowToComplete,
    RevocationInFlightPolicy::CancelIfSafe,
    RevocationInFlightPolicy::FailClosed,
    RevocationInFlightPolicy::ProviderSpecific,
];

const PROMPT: &str = "abcdefgh";

/// Where the session is when its kernel is revoked.
#[derive(Clone, Copy, Debug)]
enum At {
    Begun,
    Prefilling,
    Decoding,
}

fn load_under(policy: RevocationInFlightPolicy) -> Model {
    let mut model = load();
    let mut config = config();
    config.kernel_revocation_in_flight = policy;
    model.model.runtime.set_config_for_test(config);
    model
}

/// Delivers and pins a kernel, and records captures that launch it, so the
/// Provider refuses its release while a session holds it.
fn pinned(model: &mut Model) -> (Delivery, DeliveredKernel) {
    let delivery = model.bundle("n");
    let kernel = model.deliver(&delivery);
    model.pin(&kernel);
    model.generate();
    model.generate();
    (delivery, kernel)
}

fn revoke(model: &mut Model, delivery: &Delivery) {
    let revoked = delivery
        .trust
        .clone()
        .revoke_manifest_digest(delivery.identity.manifest_digest());
    model.model.revoke_delivered_kernels(&revoked);
}

fn begin(model: &mut Model) -> FirstNativeStepSession {
    model
        .model
        .begin_step_session(PromptInput::PlainText(PROMPT.into()), 16)
        .expect("session begins")
}

fn at(model: &mut Model, state: At) -> FirstNativeStepSession {
    let mut session = begin(model);
    match state {
        At::Begun => {}
        At::Prefilling => {
            // One more span then completes the prompt.
            let rest = session.prompt_token_count() - 4;
            session.set_span_length(rest).expect("span length");
            let staged = model.model.step_prefill_span(&mut session, 4);
            assert_eq!(staged.expect("first span"), None);
        }
        At::Decoding => {
            let logits = model.model.step_prefill(&mut session).expect("prefill");
            model.commit(&mut session, logits);
            model.decode(&mut session);
        }
    }
    session
}

/// The next step of a session in `state`, and its token's commit.
fn step(
    model: &mut Model,
    session: &mut FirstNativeStepSession,
    state: At,
) -> Result<(), InferenceApiError> {
    let logits = match state {
        At::Begun => Some(model.model.step_prefill(session)?),
        At::Prefilling => {
            let rows = session.prompt_token_count() - 4;
            model.model.step_prefill_span(session, rows)?
        }
        At::Decoding => Some(model.model.step_decode(session)?),
    };
    let token = greedy_token_from_logits(&logits.expect("the prompt is complete")).unwrap();
    model.model.step_commit(session, token)
}

/// The refusal `policy` gives for a session holding `kernel`.
fn assert_refusal(
    policy: RevocationInFlightPolicy,
    kernel: &DeliveredKernel,
    error: InferenceApiError,
) {
    if policy == RevocationInFlightPolicy::CancelIfSafe {
        assert_eq!(error, InferenceApiError::GenerationCancelled);
    } else {
        let expected = InferenceApiError::KernelRevoked {
            kernel: kernel.kernel.stable_key(),
        };
        assert_eq!(error, expected, "{policy:?}");
    }
}

/// The session's KV states the engine still holds.
fn kv_states(model: &Model) -> usize {
    let engine = &model.model.execution_engine;
    engine.kv_states.lock().unwrap().len() + engine.pending_kv_states.lock().unwrap().len()
}

fn submissions_and_replays(model: &Model) -> (u64, u64) {
    // Armed and not consumed: nothing was submitted.
    let left = model
        .executor
        .fail_submission_in
        .load(std::sync::atomic::Ordering::SeqCst);
    (left, model.executor.counts().1)
}

#[test]
fn a_running_session_follows_the_revocation_policy() {
    let mut reference = load();
    let mut unrevoked = begin(&mut reference);
    let logits = reference.model.step_prefill(&mut unrevoked).unwrap();
    reference.commit(&mut unrevoked, logits);
    for _ in 0..3 {
        reference.decode(&mut unrevoked);
    }
    let expected = unrevoked.committed_tokens().to_vec();

    for policy in POLICIES {
        for state in [At::Begun, At::Prefilling, At::Decoding] {
            let case = format!("{policy:?} {state:?}");
            let mut model = load_under(policy);
            let (delivery, kernel) = pinned(&mut model);
            let mut session = at(&mut model, state);
            revoke(&mut model, &delivery);
            assert_eq!(model.released(), 0, "{case}");
            assert!(
                matches!(model.state(&kernel), KernelSwapState::Draining { .. }),
                "{case}"
            );
            let tokens = session.committed_tokens().to_vec();
            model
                .executor
                .fail_submission_in
                .store(u64::MAX, std::sync::atomic::Ordering::SeqCst);
            let before = submissions_and_replays(&model);

            let stepped = step(&mut model, &mut session, state);

            if policy == RevocationInFlightPolicy::AllowToComplete {
                stepped.expect(&case);
                while session.committed_tokens().len() < expected.len() {
                    model.decode(&mut session);
                }
                assert_eq!(session.committed_tokens(), expected, "{case}");
                assert!(!model.launched_by_captures(&kernel), "{case}");
                model.model.step_finish(&mut session).expect(&case);
                continue;
            }
            assert_refusal(policy, &kernel, stepped.expect_err(&case));
            assert_eq!(submissions_and_replays(&model), before, "{case}");
            assert_eq!(session.phase(), FirstNativeStepPhase::Closed, "{case}");
            assert_eq!(kv_states(&model), 0, "{case}");
            assert_eq!(model.state(&kernel), KernelSwapState::Released, "{case}");
            assert_eq!(model.released(), 1, "{case}");
            // The tokens delivered before the revocation were the request's.
            assert!(expected.starts_with(&tokens), "{case}");
        }
    }
}

#[test]
fn a_session_that_does_not_hold_the_revoked_kernel_goes_on() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    // Begun before any pin, so its pins are empty.
    let mut earlier = at(&mut model, At::Decoding);
    let (delivery, kernel) = pinned(&mut model);
    revoke(&mut model, &delivery);
    step(&mut model, &mut earlier, At::Decoding).expect("never held it");
    model.model.step_finish(&mut earlier).expect("finish");

    let mut later = at(&mut model, At::Decoding);
    step(&mut model, &mut later, At::Decoding).expect("begun after the revocation");
    assert!(!model.launched_by_captures(&kernel));
}

#[test]
fn the_observation_names_the_policy_in_force() {
    for policy in POLICIES {
        let mut model = load_under(policy);
        let delivery = model.bundle("n");
        model.deliver(&delivery);
        revoke(&mut model, &delivery);
        let registry = model.model.runtime.kernel_registry();
        let observed: Vec<_> = registry
            .observations()
            .iter()
            .filter(|observation| observation.kind == KernelObservationKind::KernelRevoked)
            .map(|observation| observation.redacted_metadata["in-flight-policy"].clone())
            .collect();
        assert_eq!(observed, [format!("{policy:?}")]);
    }
}

/// The first revocation is of a kernel the session does not hold.
#[test]
fn a_later_revocation_still_reaches_a_session_that_followed_one() {
    for policy in [
        RevocationInFlightPolicy::AllowToComplete,
        RevocationInFlightPolicy::FailClosed,
    ] {
        let mut model = load_under(policy);
        let other = model.bundle("n+1");
        model.deliver(&other);
        let (delivery, kernel) = pinned(&mut model);
        let mut session = at(&mut model, At::Decoding);
        revoke(&mut model, &other);
        step(&mut model, &mut session, At::Decoding).expect("does not hold it");
        assert_eq!(delivered_in(&session.plans.decode), names(&[&kernel]));

        revoke(&mut model, &delivery);
        let stepped = step(&mut model, &mut session, At::Decoding);
        if policy == RevocationInFlightPolicy::AllowToComplete {
            stepped.expect("completes");
            assert!(delivered_in(&session.plans.decode).is_empty());
        } else {
            assert_refusal(policy, &kernel, stepped.expect_err("refused"));
        }
    }
}

#[test]
fn a_verification_pass_is_a_step() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    let (delivery, kernel) = pinned(&mut model);
    let mut session = at(&mut model, At::Decoding);
    revoke(&mut model, &delivery);
    let error = model.model.step_verify(&mut session, &[1]).unwrap_err();
    assert_refusal(RevocationInFlightPolicy::FailClosed, &kernel, error);
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
}

/// A partial acceptance over recurrent state runs the pass again.
#[test]
fn a_replayed_verification_pass_is_a_step() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    let (delivery, kernel) = pinned(&mut model);
    let mut session = at(&mut model, At::Decoding);
    model.model.step_verify(&mut session, &[1]).expect("verify");
    // The fixture keeps no recurrent state: only the flag makes it replay.
    session.verify.as_mut().expect("a pass").recurrent = true;
    revoke(&mut model, &delivery);
    let error = model
        .model
        .step_commit_verified(&mut session, 0, 1)
        .unwrap_err();
    assert_refusal(RevocationInFlightPolicy::FailClosed, &kernel, error);
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
    assert_eq!(kv_states(&model), 0);
}

/// The binding copies the prefix's rows before any span runs.
#[test]
fn a_prefix_binding_is_a_step() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    let (delivery, kernel) = pinned(&mut model);
    let mut session = begin(&mut model);
    let prefix = begin(&mut model);
    revoke(&mut model, &delivery);
    let error = model
        .model
        .step_prefill_from_prefix(&mut session, &prefix, 4)
        .unwrap_err();
    assert_refusal(RevocationInFlightPolicy::FailClosed, &kernel, error);
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
}

/// A revocation between a step and its commit is checked before the token
/// is committed: under a refusing policy the token is not committed.
#[test]
fn a_revocation_between_a_step_and_its_commit_is_checked() {
    for policy in POLICIES {
        for state in [At::Begun, At::Decoding] {
            let case = format!("{policy:?} {state:?}");
            let mut model = load_under(policy);
            let (delivery, kernel) = pinned(&mut model);
            let mut session = at(&mut model, state);
            let logits = match state {
                At::Decoding => model.model.step_decode(&mut session),
                _ => model.model.step_prefill(&mut session),
            }
            .expect(&case);
            let token = greedy_token_from_logits(&logits).unwrap();
            let before = session.committed_tokens().to_vec();
            revoke(&mut model, &delivery);

            let committed = model.model.step_commit(&mut session, token);
            if policy == RevocationInFlightPolicy::AllowToComplete {
                committed.expect(&case);
                assert_eq!(session.committed_tokens().len(), before.len() + 1, "{case}");
                continue;
            }
            assert_refusal(policy, &kernel, committed.expect_err(&case));
            // Closing clears the committed tokens, so the token is not kept either way.
            assert!(session.committed_tokens().len() <= before.len(), "{case}");
            assert_eq!(session.phase(), FirstNativeStepPhase::Closed, "{case}");
            assert_eq!(kv_states(&model), 0, "{case}");
            assert_eq!(model.released(), 1, "{case}");
        }
    }
}

/// A kernel pinned by the decode plan alone is refused: the check reads
/// both plans' pin sets, not only the prefill one.
#[test]
fn a_kernel_pinned_only_by_the_decode_plan_is_refused() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    let (delivery, kernel) = pinned(&mut model);
    let mut session = at(&mut model, At::Decoding);
    session.plans.prefill.pin_set = crate::kernel_registry::KernelPinSet::default();
    revoke(&mut model, &delivery);
    let error = step(&mut model, &mut session, At::Decoding).expect_err("refused");
    assert_refusal(RevocationInFlightPolicy::FailClosed, &kernel, error);
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
}

/// A pass runs under one set of pins. Sessions begun before and after a swap
/// decode alone, and so does a session older than a revocation: its own step
/// follows the policy.
#[test]
fn a_pass_takes_sessions_under_the_same_pins_and_no_older_than_a_revocation() {
    let mut model = load_under(RevocationInFlightPolicy::FailClosed);
    let mut before = at(&mut model, At::Decoding);
    let (delivery, kernel) = pinned(&mut model);
    let mut after = at(&mut model, At::Decoding);
    let mut beside = at(&mut model, At::Decoding);
    assert!(!before.decodes_beside(&after), "another set of pins");
    let mixed = model
        .model
        .step_decode_together(rows([&mut before, &mut after]));
    assert!(matches!(mixed, Err(NotShared::Unsupported(_))), "{mixed:?}");

    assert!(after.decodes_beside(&beside));
    model
        .model
        .step_decode_together(rows([&mut after, &mut beside]))
        .expect("both hold the pinned kernel");
    for session in [&mut after, &mut beside] {
        let logits = session.pending.as_ref().expect("a step").logits.clone();
        model.commit(session, logits);
    }

    revoke(&mut model, &delivery);
    let revoked = model
        .model
        .step_decode_together(rows([&mut after, &mut beside]));
    assert!(
        matches!(revoked, Err(NotShared::Unsupported(_))),
        "{revoked:?}"
    );
    for session in [&mut after, &mut beside] {
        assert_eq!(session.phase(), FirstNativeStepPhase::Committed);
        let refused = step(&mut model, session, At::Decoding).expect_err("it holds the kernel");
        assert_refusal(RevocationInFlightPolicy::FailClosed, &kernel, refused);
    }
    step(&mut model, &mut before, At::Decoding).expect("it never held the kernel");
}
