//! A step session whose plans are prepared again after a pin changed.

use super::super::super::kernel_delivery_tests::{delivered_in, names, repin, revoke_another};
use super::*;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{Delivery, ScriptedProvider, config, delivery_for};

/// [`loaded_model`] over a scripted Provider, with `first` pinned and
/// `second` prepared beside it.
pub(super) fn model_with_generations(
    first: &Delivery,
    second: &Delivery,
) -> (ProductionLoadedModel, DeliveredKernel, DeliveredKernel) {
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
    let provider = ScriptedProvider::new();
    provider.run_prepared_as_matmul();
    let mut model = ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(provider),
        Some(digest),
    )
    .expect("production loading succeeds");
    model.runtime.set_config_for_test(config());
    let deliver = |model: &mut ProductionLoadedModel, delivery: &Delivery| {
        model
            .deliver_kernel(&delivery.request(), &mut || 0)
            .expect("delivered")
    };
    let n = deliver(&mut model, first);
    let next = deliver(&mut model, second);
    model
        .swap_kernel_pin(&n.operator, Some(n.record.identity()), "test")
        .expect("pins");
    (model, n, next)
}

/// The width of the fixture's prompt projections.
pub(super) fn projection(model: &ProductionLoadedModel, rows: u64, seed: &str) -> Delivery {
    let architecture = &model.fixture.config.architecture;
    let width = architecture.hidden_size;
    delivery_for(seed, rows, width, width)
}

#[test]
fn a_span_prefill_keeps_the_sessions_pins() {
    let shapes = loaded_model();
    let rows = 4;
    let first = projection(&shapes, rows, "n");
    let second = projection(&shapes, rows, "n+1");
    let (mut model, n, next) = model_with_generations(&first, &second);
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let length = prompt.len() as u64;
    assert!(length > rows, "{length}");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(prompt), 1)
        .expect("session begins");
    repin(&mut model.runtime, &n, &next);

    model
        .step_prefill_span(&mut session, rows)
        .expect("first span");
    assert_eq!(delivered_in(&session.plans.prefill), names(&[&n]));
    revoke_another(&mut model.runtime, &n);
    for start in (rows..length).step_by(rows as usize) {
        model
            .step_prefill_span(&mut session, rows.min(length - start))
            .expect("later span");
        assert_eq!(delivered_in(&session.plans.prefill), names(&[&n]));
    }
}

/// Verification passes select under their session's pins, and sessions of two
/// pin sets do not replace each other's cached plan.
#[test]
fn verify_passes_keep_their_sessions_pins() {
    let shapes = loaded_model();
    // The pending token and one draft.
    let rows = 2;
    let first = projection(&shapes, rows, "n");
    let second = projection(&shapes, rows, "n+1");
    let (mut model, n, next) = model_with_generations(&first, &second);
    let begin = |model: &mut ProductionLoadedModel| {
        let mut session = model
            .begin_step_session(PromptInput::PlainText("hi".into()), 16)
            .expect("session begins");
        let logits = model.step_prefill(&mut session).expect("prefill");
        model
            .step_commit(&mut session, greedy_token_from_logits(&logits).unwrap())
            .expect("commit");
        session
    };
    let verify = |model: &mut ProductionLoadedModel, session: &mut FirstNativeStepSession| {
        model.step_verify(session, &[1]).expect("verify");
        model
            .step_commit_verified(session, 0, 1)
            .expect("commit the pending row");
    };
    let mut a = begin(&mut model);
    repin(&mut model.runtime, &n, &next);
    let mut b = begin(&mut model);
    for _ in 0..3 {
        verify(&mut model, &mut a);
        verify(&mut model, &mut b);
    }
    let cached = model
        .graph_cache
        .get_extend(rows)
        .expect("the two-row extend graph is cached");
    assert_eq!(cached.preparations(), 2);
    let held: Vec<_> = cached.cached_plans().iter().map(delivered_in).collect();
    assert_eq!(held, [names(&[&n]), names(&[&next])]);
}

/// Span prefill and verification both count the pinned dispatches they make:
/// the count of the pinned Kernel grows on each of the two paths.
#[test]
fn span_prefill_and_verify_count_the_pinned_dispatches() {
    let shapes = loaded_model();
    let rows = 2;
    let first = projection(&shapes, rows, "n");
    let second = projection(&shapes, rows, "n+1");
    let (mut model, n, next) = model_with_generations(&first, &second);
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let length = prompt.len() as u64;
    assert!(length > rows, "{length}");
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(prompt), 16)
        .expect("session begins");
    repin(&mut model.runtime, &n, &next);
    let count = |session: &FirstNativeStepSession| {
        session
            .pinned_kernel_dispatches()
            .get(&n.kernel)
            .copied()
            .unwrap_or(0)
    };

    let mut logits = None;
    for start in (0..length).step_by(rows as usize) {
        let before = count(&session);
        logits = model
            .step_prefill_span(&mut session, rows.min(length - start))
            .expect("span");
        assert!(
            count(&session) > before,
            "span at {start} counts its dispatch"
        );
    }
    let logits = logits.expect("the last span returns the prompt's logits");
    model
        .step_commit(&mut session, greedy_token_from_logits(&logits).unwrap())
        .expect("commit");

    let before = count(&session);
    model.step_verify(&mut session, &[1]).expect("verify");
    assert!(count(&session) > before, "verification counts its dispatch");
}
