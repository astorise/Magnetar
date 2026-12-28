//! A production model releases the kernels nothing uses any more, over the
//! scripted Provider of `kernel_delivery::tests` with step captures.

use super::kernel_delivery_tests::{CapturingScripted, captured};
use super::session_steps::greedy_token_from_logits;
use super::tests::{
    ProductionIntegrationPayloadSource, ReplayingExecutor, production_shaped_canonical_fixture,
};
use super::*;
use crate::kernel_delivery::tests::{
    Delivery, ScriptedProvider, config, delivery_for, pin_refusal,
};
use crate::kernel_delivery::{
    DeliveredKernel, KERNEL_SWAP_REASON_MAX_BYTES, KernelPinRefusalReason,
};
use crate::kernel_preparation::KernelPreparationError;
use crate::{KernelPinCause, KernelPinChange, KernelSwapState, KernelSwapStatus};

pub(super) struct Model {
    pub(super) model: ProductionLoadedModel,
    pub(super) executor: Arc<ReplayingExecutor>,
    pub(super) script: ScriptedProvider,
    pub(super) width: u64,
    /// Of the products [`Self::bundle`] is for: 1 in a decode step.
    pub(super) rows: u64,
}

pub(super) fn load() -> Model {
    load_on(ScriptedProvider::new())
}

/// [`load`] on the Provider `scripted`, which may declare a Device's memory.
pub(super) fn load_on(scripted: ScriptedProvider) -> Model {
    let (fixture, payloads): (E2eFixture, ProductionIntegrationPayloadSource) =
        production_shaped_canonical_fixture();
    let width = fixture.config.architecture.hidden_size;
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    let executor = Arc::new(ReplayingExecutor::new());
    executor
        .inner
        .prepared_as_matmul
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let script = scripted.sharing();
    let mut model = ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payloads,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(CapturingScripted {
            scripted,
            executor: executor.clone(),
            names: Mutex::default(),
        }),
        Some(digest),
    )
    .expect("production loading succeeds");
    model.runtime.set_config_for_test(config());
    model.set_prefill_buckets(vec![8]);
    Model {
        model,
        executor,
        script,
        width,
        rows: 1,
    }
}

impl Model {
    /// A decode step's projection, under `seed`'s bundle.
    pub(super) fn bundle(&self, seed: &str) -> Delivery {
        delivery_for(seed, self.rows, self.width, self.width)
    }

    pub(super) fn deliver(&mut self, delivery: &Delivery) -> DeliveredKernel {
        self.model
            .deliver_kernel(&delivery.request(), &mut || 0)
            .expect("delivered")
    }

    pub(super) fn pin(&mut self, kernel: &DeliveredKernel) {
        self.model
            .swap_kernel_pin(&kernel.operator, Some(kernel.record.identity()), "test")
            .expect("pins");
    }

    /// Two delivered generations, the first pinned.
    fn two_generations(&mut self) -> (DeliveredKernel, DeliveredKernel) {
        let first = self.bundle("n");
        let second = self.bundle("n+1");
        let n = self.deliver(&first);
        let next = self.deliver(&second);
        self.pin(&n);
        (n, next)
    }

    /// Pins `to` and ends the window that keeps the replaced kernel.
    fn replace(&mut self, to: &DeliveredKernel) {
        self.pin(to);
        self.model.end_kernel_rollback(&to.operator);
    }

    fn status(&self, kernel: &DeliveredKernel) -> KernelSwapStatus {
        let report = self.model.kernel_swap_report();
        report
            .kernels
            .into_iter()
            .find(|status| &status.bundle == kernel.record.identity())
            .expect("reported")
    }

    pub(super) fn state(&self, kernel: &DeliveredKernel) -> KernelSwapState {
        self.status(kernel).state
    }

    pub(super) fn released(&self) -> usize {
        self.script.script.released.lock().unwrap().len()
    }

    pub(super) fn generate(&mut self) -> Vec<TokenId> {
        self.model
            .generate(request(), None)
            .expect("generates")
            .result
            .output
            .generated_token_ids
    }

    /// A step session that has prefilled and decoded `steps` tokens.
    pub(super) fn session(&mut self, steps: usize) -> FirstNativeStepSession {
        let mut session = self
            .model
            .begin_step_session(PromptInput::PlainText("hi".into()), 16)
            .expect("session begins");
        let logits = self.model.step_prefill(&mut session).expect("prefill");
        self.commit(&mut session, logits);
        for _ in 0..steps {
            self.decode(&mut session);
        }
        session
    }

    pub(super) fn commit(&mut self, session: &mut FirstNativeStepSession, logits: Vec<f32>) {
        let token = greedy_token_from_logits(&logits).expect("a token");
        self.model.step_commit(session, token).expect("commit");
    }

    pub(super) fn decode(&mut self, session: &mut FirstNativeStepSession) {
        let logits = self.model.step_decode(session).expect("decode");
        self.commit(session, logits);
    }

    pub(super) fn launched_by_captures(&self, kernel: &DeliveredKernel) -> bool {
        captured(&self.executor)
            .values()
            .any(|kernels| kernels.contains(&kernel.kernel.name))
    }

    fn recordings(&self) -> (usize, usize) {
        (
            self.model.step_replay.prefill_recordings(),
            self.model.step_replay.pooled_decode_recordings(),
        )
    }
}

fn request() -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(5),
        max_generation_millis: None,
    }
}

/// The holders of one running request: its prefill and its decode plan.
const ONE_REQUEST: KernelSwapState = KernelSwapState::Draining { holders: 2 };

#[derive(Clone, Copy, Debug)]
enum Ending {
    Finish,
    Cancel,
    FailedStep,
}

#[test]
fn a_replaced_kernel_is_released_after_the_request_that_holds_it() {
    for ending in [Ending::Finish, Ending::Cancel, Ending::FailedStep] {
        let mut model = load();
        let (n, next) = model.two_generations();
        if matches!(ending, Ending::FailedStep) {
            // A replayed step submits nothing that could fail.
            model.model.set_step_replay(false);
        }
        let mut session = model.session(3);
        model.replace(&next);
        assert_eq!(model.state(&n), ONE_REQUEST, "{ending:?}");
        model.decode(&mut session);
        assert_eq!(model.released(), 0, "{ending:?}");

        match ending {
            Ending::Finish => model.model.step_finish(&mut session).expect("finish"),
            Ending::Cancel => model.model.step_cancel(&mut session).expect("cancel"),
            Ending::FailedStep => {
                model
                    .executor
                    .fail_submission_in
                    .store(1, std::sync::atomic::Ordering::Relaxed);
                assert!(model.model.step_decode(&mut session).is_err());
                assert_eq!(model.state(&n), ONE_REQUEST);
                model.model.step_cancel(&mut session).expect("cancel");
            }
        }
        // The closed session is still alive and holds nothing.
        assert_eq!(model.state(&n), KernelSwapState::Released, "{ending:?}");
        assert_eq!(model.released(), 1, "{ending:?}");
        assert!(!model.launched_by_captures(&n), "{ending:?}");
        let identity = Some(n.record.identity());
        let refusal = pin_refusal(model.model.swap_kernel_pin(&n.operator, identity, "test"));
        assert_eq!(refusal.reason, KernelPinRefusalReason::Released);
    }
}

#[test]
fn a_replaced_kernel_waits_for_every_request_that_holds_it() {
    let mut model = load();
    let (n, next) = model.two_generations();
    let mut first = model.session(1);
    let mut second = model.session(1);
    model.replace(&next);
    assert_eq!(model.state(&n), KernelSwapState::Draining { holders: 4 });
    model.model.step_finish(&mut first).expect("finish");
    assert_eq!(model.state(&n), ONE_REQUEST);
    assert_eq!(model.released(), 0);
    model.model.step_finish(&mut second).expect("finish");
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.released(), 1);
}

#[test]
fn the_replaced_kernel_is_kept_until_the_next_swap() {
    let mut model = load();
    let (n, next) = model.two_generations();
    let expected = model.generate();
    model.pin(&next);
    assert_eq!(model.state(&n), KernelSwapState::KeptForRollback);
    // Back within the window.
    model.pin(&n);
    assert_eq!(model.state(&n), KernelSwapState::Pinned);
    assert_eq!(model.state(&next), KernelSwapState::KeptForRollback);
    assert_eq!(model.released(), 0);
    let report = model.model.kernel_swap_report();
    // None to n, n to n+1, n+1 back to n.
    assert_eq!((report.swaps, report.rollbacks), (3, 1));

    let third = model.bundle("n+2");
    let last = model.deliver(&third);
    assert_eq!(model.state(&last), KernelSwapState::Prepared);
    model.pin(&last);
    assert_eq!(model.state(&next), KernelSwapState::Released);
    assert_eq!(model.state(&n), KernelSwapState::KeptForRollback);
    assert_eq!(model.released(), 1);
    let identity = Some(next.record.identity());
    let refusal = pin_refusal(
        model
            .model
            .swap_kernel_pin(&next.operator, identity, "test"),
    );
    assert_eq!(refusal.reason, KernelPinRefusalReason::Released);

    let second = model.bundle("n+1");
    let again = model.deliver(&second);
    assert_eq!(model.state(&again), KernelSwapState::Prepared);
    model.pin(&again);
    assert_eq!(model.state(&again), KernelSwapState::Pinned);
    assert_eq!(model.generate(), expected);
}

#[test]
fn a_refused_release_is_tried_again_by_the_next_drain() {
    let mut model = load();
    let (n, next) = model.two_generations();
    *model.script.script.in_use.lock().unwrap() = true;
    model.replace(&next);
    assert_eq!(model.state(&n), KernelSwapState::Draining { holders: 0 });
    *model.script.script.in_use.lock().unwrap() = false;
    assert_eq!(model.released(), 0);
    // The end of a request.
    model.generate();
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.released(), 1);

    // And of a streamed one.
    *model.script.script.in_use.lock().unwrap() = true;
    let third = model.bundle("n+2");
    let last = model.deliver(&third);
    model.replace(&last);
    *model.script.script.in_use.lock().unwrap() = false;
    model
        .model
        .generate_streaming(
            request(),
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
        )
        .expect("streams");
    assert_eq!(model.state(&next), KernelSwapState::Released);
}

/// The Provider refuses while a capture launches the kernel, and no second
/// revocation is needed: with the request stepping on, or ending at once.
#[test]
fn a_revoked_kernel_held_by_a_capture_is_released_by_a_drain() {
    for steps_on in [true, false] {
        let mut model = load();
        let delivery = model.bundle("n");
        let n = model.deliver(&delivery);
        model.pin(&n);
        // The third request replays what the first two recorded.
        model.generate();
        model.generate();
        let mut session = model.session(3);
        assert!(model.launched_by_captures(&n));

        let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
        let revoked = delivery.trust.clone().revoke_key(key_id);
        let revocations = model.model.revoke_delivered_kernels(&revoked);
        assert_eq!(
            revocations[0].release_error,
            Some(KernelPreparationError::InUse)
        );
        assert!(model.status(&n).revoked);
        assert_eq!(model.state(&n), ONE_REQUEST);
        if steps_on {
            model.decode(&mut session);
            assert_eq!(model.released(), 0);
        }
        model.model.step_finish(&mut session).expect("finish");
        assert_eq!(model.state(&n), KernelSwapState::Released);
        assert!(model.status(&n).revoked);
        assert_eq!(model.released(), 1);
        let report = model.model.kernel_swap_report();
        assert_eq!((report.revocations, report.releases), (1, 1));
    }
}

/// With no request left, the revocation itself drops the recordings in the
/// way and releases the kernel.
#[test]
fn a_revocation_between_requests_releases_at_once() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    model.pin(&n);
    for _ in 0..3 {
        model.generate();
    }
    assert!(model.launched_by_captures(&n));
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    model.model.revoke_delivered_kernels(&revoked);
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.released(), 1);
}

/// A running request does not hold a revoked kernel's release back when no
/// capture launches it: its next step no longer dispatches the kernel.
#[test]
fn a_revocation_releases_under_a_running_request() {
    let mut model = load();
    let expected = model.generate();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    model.pin(&n);
    let mut session = model.session(0);
    assert!(!model.launched_by_captures(&n));

    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    let revocations = model.model.revoke_delivered_kernels(&revoked);
    assert_eq!(revocations[0].release_error, None);
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.released(), 1);
    assert_eq!(
        model
            .model
            .runtime
            .kernel_registry()
            .old_pin_set_holders(&n.kernel),
        Some(2)
    );

    // From here a dispatch of the released kernel fails.
    model
        .executor
        .inner
        .prepared_as_matmul
        .store(false, std::sync::atomic::Ordering::Relaxed);
    for _ in 0..3 {
        model.decode(&mut session);
    }
    model.model.step_finish(&mut session).expect("finish");
    assert_eq!(model.generate(), expected);
    let report = model.model.kernel_swap_report();
    assert_eq!((report.revocations, report.releases), (1, 1));
}

/// Dropping a step session without `close()` drains nothing: its holds go
/// with it, and the kernel is released by the next drain, here an explicit
/// one.
#[test]
fn an_abandoned_session_holds_no_kernel() {
    let mut model = load();
    // Without pooled stores the capture is the request's own.
    model.model.set_prefill_buckets(Vec::new());
    let (n, next) = model.two_generations();
    let session = model.session(3);
    assert!(model.launched_by_captures(&n));
    model.pin(&next);
    model.model.end_kernel_rollback(&next.operator);
    assert_eq!(model.state(&n), ONE_REQUEST);
    drop(session);
    assert_eq!(model.state(&n), KernelSwapState::Draining { holders: 0 });
    assert_eq!(model.released(), 0);
    model.model.release_unused_kernels();
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.released(), 1);
    assert!(!model.launched_by_captures(&n));
}

#[test]
fn recordings_of_a_replaced_set_stay_until_it_has_no_holder() {
    let mut model = load();
    let (n, next) = model.two_generations();
    let expected = model.generate();
    model.generate();
    model.generate();
    let recorded = model.recordings();
    assert!(recorded.0 > 0 && recorded.1 > 0, "{recorded:?}");
    let pooled = model.model.kv_pool_bytes();
    assert!(pooled > 0);
    let mut session = model.session(1);
    model.replace(&next);
    assert_eq!(model.recordings(), recorded);
    model.decode(&mut session);
    model.model.step_finish(&mut session).expect("finish");
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.recordings(), (0, 0));
    assert!(captured(&model.executor).is_empty());
    assert_eq!(model.released(), 1);

    // The pooled store sets serve the next generation.
    assert_eq!(model.model.kv_pool_bytes(), pooled);
    for _ in 0..3 {
        assert_eq!(model.generate(), expected);
    }
    assert_eq!(model.recordings(), recorded);
    assert_eq!(model.model.kv_pool_bytes(), pooled);
}

#[test]
fn an_unloaded_or_dropped_model_gives_its_kernels_back() {
    for unload in [true, false] {
        let mut model = load();
        let (n, _) = model.two_generations();
        for _ in 0..3 {
            model.generate();
        }
        assert!(model.launched_by_captures(&n));
        assert_eq!(model.released(), 0);
        let Model {
            model,
            script,
            executor,
            ..
        } = model;
        if unload {
            model.unload().expect("unloads");
        } else {
            drop(model);
        }
        assert!(captured(&executor).is_empty());
        // The pinned kernel and the one never pinned.
        assert_eq!(script.script.released.lock().unwrap().len(), 2, "{unload}");
    }
}

/// A model that delivered no kernel has nothing for its Runtime to give back,
/// so dropping it drops none of its recordings and releases nothing. The step
/// replay is kept by a handle here, so its recordings can be counted after the
/// model is gone: they and their captures are still there.
#[test]
fn dropping_a_model_with_no_delivered_kernel_drops_no_recording() {
    let mut model = load();
    model.generate();
    model.generate();
    model.generate();
    assert!(model.model.runtime.delivered_kernels().next().is_none());
    let recorded = model.recordings();
    assert!(recorded.0 > 0 && recorded.1 > 0, "{recorded:?}");
    let captures = captured(&model.executor);
    assert!(!captures.is_empty());
    let replay = model.model.step_replay.clone();

    let Model {
        model,
        script,
        executor,
        ..
    } = model;
    drop(model);
    assert_eq!(
        (
            replay.prefill_recordings(),
            replay.pooled_decode_recordings()
        ),
        recorded
    );
    assert_eq!(captured(&executor), captures);
    assert_eq!(script.script.released.lock().unwrap().len(), 0);
}

/// What ran before the first pin goes like any replaced generation.
#[test]
fn recordings_of_the_built_in_kernels_go_with_their_last_request() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    let expected = model.generate();
    model.generate();
    model.generate();
    let recorded = model.recordings();
    assert!(recorded.0 > 0 && recorded.1 > 0, "{recorded:?}");

    let mut session = model.session(1);
    model.pin(&n);
    assert_eq!(model.recordings(), recorded);
    assert_eq!(model.model.kernel_swap_report().old_pin_sets, 1);
    model.decode(&mut session);
    model.model.step_finish(&mut session).expect("finish");
    assert_eq!(model.recordings(), (0, 0));
    assert!(captured(&model.executor).is_empty());

    for _ in 0..3 {
        assert_eq!(model.generate(), expected);
    }
    assert_eq!(model.recordings(), recorded);
    assert!(model.launched_by_captures(&n));

    // And back: the external kernel's recordings go in turn.
    model
        .model
        .swap_kernel_pin(&n.operator, None, "test")
        .expect("unpins");
    assert_eq!(model.recordings(), (0, 0));
    assert_eq!(model.generate(), expected);
}

#[test]
fn a_registered_prefix_holds_no_kernel() {
    let mut model = load();
    let (n, next) = model.two_generations();
    let tokens: Vec<TokenId> = vec![1, 2, 3, 4];
    model
        .model
        .register_prefix("tenant", None, &tokens)
        .expect("registers");
    model.replace(&next);
    assert_eq!(model.state(&n), KernelSwapState::Released);
    assert_eq!(model.model.registered_prefix_count(), 1);
}

#[test]
fn repeated_swaps_leave_nothing_behind() {
    let mut model = load();
    let (n, next) = model.two_generations();
    let expected = model.generate();
    let mut plans = 0;
    let mut recordings = (0, 0);
    let mut captures = 0;
    let mut marked = 0;
    for round in 0..100 {
        model.pin(if round % 2 == 0 { &next } else { &n });
        assert_eq!(model.generate(), expected);
        if round == 3 {
            plans = model.model.graph_cache.cached_plan_count();
            recordings = model.recordings();
            captures = captured(&model.executor).len();
            marked = model.model.step_replay.marked_keys();
        }
    }
    // Only two kernels alternate: the plans, recordings and captures made by
    // round 3 serve every later round, so nothing grows.
    let report = model.model.kernel_swap_report();
    assert_eq!(report.old_pin_sets, 0);
    assert_eq!(model.model.graph_cache.cached_plan_count(), plans);
    assert_eq!(model.recordings(), recordings);
    assert_eq!(captured(&model.executor).len(), captures);
    assert_eq!(model.model.step_replay.marked_keys(), marked);
    // The first pin, then 100 changes, each but the first of them back.
    assert_eq!(
        (report.swaps, report.rollbacks, report.releases),
        (101, 99, 0)
    );

    let bounded = |model: &Model| {
        let report = model.model.kernel_swap_report();
        assert_eq!(report.old_pin_sets, 0);
        assert!(model.model.graph_cache.cached_plan_count() <= plans);
        let now = model.recordings();
        assert!(now.0 <= recordings.0 && now.1 <= recordings.1, "{now:?}");
        assert!(captured(&model.executor).len() <= captures);
        assert!(model.model.step_replay.marked_keys() <= marked);
        report
    };

    for round in 0..100 {
        let delivery = model.bundle(&format!("new-{round}"));
        let new = model.deliver(&delivery);
        model.pin(&new);
        assert_eq!(model.generate(), expected);
    }
    let report = bounded(&model);
    assert_eq!((report.swaps, report.releases), (201, 100));
    assert_eq!(model.released(), 100);
    let held = report
        .kernels
        .iter()
        .filter(|status| status.state != KernelSwapState::Released)
        .count();
    // The kernel pinned and the one kept.
    assert_eq!(held, 2);
    // The Provider's own count: the modules it prepared and has not released
    // are the kernels the report still holds, and no more.
    let prepared = model.script.script.requests.lock().unwrap().len();
    assert_eq!(prepared - model.released(), held);
}

/// The Provider refuses to release a kernel while it is in use. The Runtime
/// is dropped with the refusal, and it is reported rather than lost: the
/// next attempt releases the kernel.
#[test]
fn a_refused_release_is_reported_when_the_runtime_is_dropped() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    *model.script.script.in_use.lock().unwrap() = true;
    let refused = model.model.runtime.refused_releases();
    assert_eq!(refused, [(n.kernel.clone(), KernelPreparationError::InUse)]);
    assert_eq!(model.released(), 0);

    *model.script.script.in_use.lock().unwrap() = false;
    assert_eq!(model.model.runtime.refused_releases(), []);
    assert_eq!(model.released(), 1);
}

/// A revoked kernel that was in force is a pin change: the built-in kernels
/// serve its operator from then on.
#[test]
fn a_revoked_pinned_kernel_is_the_last_change_of_its_operator() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    model.pin(&n);
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    model.model.revoke_delivered_kernels(&revoked);
    let report = model.model.kernel_swap_report();
    assert_eq!(report.revocations, 1);
    assert_eq!(
        report.last_changes,
        [KernelPinChange {
            operator: n.operator.clone(),
            from: Some(n.record.identity().clone()),
            to: None,
            cause: KernelPinCause::Revocation,
        }]
    );
}

/// A reason longer than the cap is kept cut to it, at a character boundary.
#[test]
fn a_swap_reason_is_kept_up_to_its_cap() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    let long = "é".repeat(200);
    model
        .model
        .swap_kernel_pin(&n.operator, Some(n.record.identity()), &long)
        .expect("pins");
    let kept = |model: &Model| match &model.model.kernel_swap_report().last_changes[0].cause {
        KernelPinCause::Swap { reason } => reason.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(kept(&model), "é".repeat(KERNEL_SWAP_REASON_MAX_BYTES / 2));

    model
        .model
        .swap_kernel_pin(&n.operator, None, &"a".repeat(1000))
        .expect("unpins");
    assert_eq!(kept(&model).len(), KERNEL_SWAP_REASON_MAX_BYTES);
}

/// A refused swap changes nothing in the last changes.
#[test]
fn a_refused_swap_leaves_the_last_changes_untouched() {
    let mut model = load();
    let (n, _) = model.two_generations();
    let before = model.model.kernel_swap_report().last_changes;
    assert_eq!(before.len(), 1);
    let unknown = model.bundle("never-delivered").identity;
    let refused = model
        .model
        .swap_kernel_pin(&n.operator, Some(&unknown), "refused");
    assert!(refused.is_err());
    assert_eq!(model.model.kernel_swap_report().last_changes, before);
}

#[test]
fn without_a_replaced_or_revoked_kernel_a_drain_does_nothing() {
    let mut model = load();
    model.generate();
    let mut session = model.session(1);
    model.model.step_finish(&mut session).expect("finish");
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    model.generate();
    let report = model.model.kernel_swap_report();
    assert_eq!((report.drains, report.old_pin_sets), (0, 0));

    // One pinned kernel and nothing replaced: the swap looks once.
    model.pin(&n);
    let drains = model.model.kernel_swap_report().drains;
    model.generate();
    model.model.release_unused_kernels();
    assert_eq!(model.model.kernel_swap_report().drains, drains);
}

/// A second revocation of a kernel already revoked and released finds nothing
/// to do: it returns no revocation and changes no count.
#[test]
fn revoking_twice_finds_nothing_the_second_time() {
    let mut model = load();
    let delivery = model.bundle("n");
    let n = model.deliver(&delivery);
    model.pin(&n);
    model.generate();
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    assert_eq!(model.model.revoke_delivered_kernels(&revoked).len(), 1);
    let before = model.model.kernel_swap_report();

    assert!(model.model.revoke_delivered_kernels(&revoked).is_empty());
    let after = model.model.kernel_swap_report();
    assert_eq!(
        (after.revocations, after.releases),
        (before.revocations, before.releases)
    );
    assert_eq!(model.released(), 1);
    assert_eq!(model.state(&n), KernelSwapState::Released);
}
