//! Scripted measurements drive the live pin of a production model
//! (`serve-kernel-bundles-and-swap-generations` task 3.5).

use super::kernel_delivery_tests::captured;
use super::kernel_release_tests::{Model, load};
use super::kernel_trial_tests::identity;
use super::*;
use crate::ab_comparison::compare_interleaved;
use crate::ab_comparison::{AbSpec, Arm, Bootstrap, DEFAULT_RESAMPLES, RunSample};
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_delivery::tests::{ARCHITECTURE, pin_refusal};
use crate::kernel_delivery::{DeliveredKernel, KernelPinRefusalReason};
use crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardObservation, GuardedMetric, HardwareTarget, ObservationOutcome,
    ObservationWindows, PromotionDecision, PromotionPolicy, PromotionRecord, RejectReason,
    RollbackReason, TuningPromotionError,
};
use crate::{KernelPinCause, KernelPinChange, KernelPromotionError, KernelSwapState, OperatorId};

pub(super) fn target_of(architecture: &str) -> HardwareTarget {
    let device = DeviceTarget::Accelerator {
        architecture: architecture.to_owned(),
    };
    HardwareTarget::new(REFERENCE_CPU_PROVIDER_NAME, device, 1).expect("target")
}

/// One run of an arm, at 1 ms and 1000 MiB unless a script says otherwise.
fn run(arm: Arm) -> RunSample {
    RunSample {
        arm,
        primary_latency_us: 1000.0,
        ttft_us: 1000.0,
        tpot_us: 1000.0,
        p95_latency_us: 1000.0,
        peak_memory_bytes: 1000 << 20,
        errors: 0,
        requests: 10,
        correct: true,
    }
}

/// Five interleaved runs an arm; `script` changes the candidate's `n`th.
fn runs(script: impl Fn(usize, &mut RunSample)) -> Vec<RunSample> {
    (0..5)
        .flat_map(|n| {
            let mut candidate = run(Arm::Candidate);
            script(n, &mut candidate);
            [run(Arm::Incumbent), candidate]
        })
        .collect()
}

pub(super) fn latency(us: f64) -> impl Fn(usize, &mut RunSample) {
    move |_, run| run.primary_latency_us = us
}

/// Two delivered kernels, `n` pinned, and promotions started.
pub(super) struct Campaign {
    pub(super) model: Model,
    pub(super) operator: OperatorId,
    pub(super) n: DeliveredKernel,
    pub(super) next: DeliveredKernel,
}

pub(super) fn windows() -> ObservationWindows {
    ObservationWindows::new(10, 20).expect("windows")
}

pub(super) fn start() -> Campaign {
    start_on(load())
}

/// [`start`] on a tuning policy that disables adaptive retuning.
pub(super) fn start_under_policy(reason: &str) -> Campaign {
    let mut model = load();
    let mut config = model.model.runtime.runtime_config().clone();
    config
        .tuning
        .disabled_optimizations
        .insert("adaptive_retuning".into(), reason.into());
    model.model.runtime.set_config_for_test(config);
    start_on(model)
}

/// The default policy, with the workload of these tests qualified.
pub(super) fn policy() -> PromotionPolicy {
    PromotionPolicy::default()
        .with_qualified_workloads(["qwen-decode"])
        .expect("policy")
}

pub(super) fn start_on(mut model: Model) -> Campaign {
    let first = model.bundle("n");
    let second = model.bundle("n+1");
    let n = model.deliver(&first);
    let next = model.deliver(&second);
    model.pin(&n);
    let operator = n.operator.clone();
    model
        .model
        .start_kernel_promotions(&operator, target_of(ARCHITECTURE), policy(), windows())
        .expect("starts");
    Campaign {
        model,
        operator,
        n,
        next,
    }
}

impl Campaign {
    /// The comparison of `candidate` against what serves.
    pub(super) fn measure(
        &mut self,
        id: &str,
        candidate: &DeliveredKernel,
        script: impl Fn(usize, &mut RunSample),
    ) -> AbEvidence {
        let incumbent = self.report().generation;
        let candidate = self
            .model
            .model
            .kernel_generation(&self.operator, Some(candidate.record.identity()))
            .expect("delivered");
        let spec = AbSpec {
            evidence_id: id.into(),
            workload_id: "qwen-decode".into(),
            target: target_of(ARCHITECTURE),
            candidate,
            incumbent,
            free_device_memory_bytes: 8 << 30,
            loaded_memory_bytes: 0,
        };
        let bootstrap = Bootstrap {
            resamples: DEFAULT_RESAMPLES,
            seed: 7,
        };
        compare_interleaved(&spec, &runs(script), &policy(), bootstrap)
            .expect("comparable")
            .evidence
    }

    pub(super) fn submit(&mut self, evidence: AbEvidence, approved: bool) -> PromotionRecord {
        self.model
            .model
            .submit_kernel_evidence(&self.operator, evidence, approved)
            .expect("decided")
    }

    /// Promotes `n+1` on an 11% gain.
    pub(super) fn promote(&mut self) {
        let next = self.next.clone();
        let evidence = self.measure("gain", &next, latency(890.0));
        assert!(self.submit(evidence, false).promoted);
    }

    /// What the script measures of the promoted kernel against the baseline.
    pub(super) fn observe(&mut self, script: impl Fn(usize, &mut RunSample)) -> ObservationOutcome {
        let n = self.n.clone();
        let next = self.next.clone();
        // Only the guards are read: any two generations name the arms.
        let measured = if self.report().bundle.as_ref() == Some(n.record.identity()) {
            self.measure("observed", &next, script)
        } else {
            self.measure("observed", &n, script)
        };
        let observation = GuardObservation {
            correctness_passed: true,
            guards: measured.guards,
        };
        self.model
            .model
            .observe_promoted_kernel(&self.operator, &observation)
            .expect("observed")
    }

    pub(super) fn report(&mut self) -> crate::KernelPromotionReport {
        self.model
            .model
            .kernel_promotion_report(&self.operator)
            .expect("started")
    }

    /// What the swap report says of the last change of the pin.
    fn last_change(&self) -> KernelPinChange {
        let changes = self.model.model.kernel_swap_report().last_changes;
        let [change] = changes.as_slice() else {
            panic!("one operator changed: {changes:?}");
        };
        change.clone()
    }

    pub(super) fn advance(&mut self, ticks: u64) {
        self.model
            .model
            .advance_kernel_promotions(&self.operator, ticks)
            .expect("advances");
    }

    /// The delivered kernels the next requests launch.
    pub(super) fn serving(&mut self) -> BTreeSet<String> {
        let executor = self.model.executor.clone();
        // The first two record, the third replays.
        self.model.generate();
        self.model.generate();
        executor.state.lock().unwrap().replays.clear();
        self.model.generate();
        replayed_kernels(&executor)
    }

    /// Asserts that `kernel` serves, `None` being the built-in kernels, and
    /// that the controller says so.
    pub(super) fn assert_serves(&mut self, kernel: Option<&DeliveredKernel>) {
        let expected: BTreeSet<String> = kernel
            .iter()
            .map(|kernel| kernel.kernel.name.clone())
            .collect();
        assert_eq!(self.serving(), expected);
        let report = self.report();
        assert_eq!(
            report.bundle.as_ref(),
            kernel.map(|kernel| kernel.record.identity())
        );
    }
}

pub(super) fn replayed_kernels(executor: &super::tests::ReplayingExecutor) -> BTreeSet<String> {
    let replays = std::mem::take(&mut executor.state.lock().unwrap().replays);
    let captures = captured(executor);
    assert!(!replays.is_empty());
    replays
        .iter()
        .flat_map(|id| captures.get(id).cloned().unwrap_or_default())
        .collect()
}

pub(super) const P95_REGRESSION: fn(usize, &mut RunSample) = |_, run| run.p95_latency_us = 1060.0;

#[test]
fn a_significant_gain_of_eleven_percent_is_promoted_on_the_next_request() {
    let mut campaign = start();
    let expected = campaign.model.session(3).committed_tokens().to_vec();
    let mut running = campaign.model.session(1);
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.assert_serves(Some(&n));

    let evidence = campaign.measure("gain", &next, latency(890.0));
    let record = campaign.submit(evidence, false);
    assert_eq!(record.decision, PromotionDecision::AutoPromote);
    assert!(record.promoted);

    let executor = campaign.model.executor.clone();
    executor.state.lock().unwrap().replays.clear();
    campaign.model.decode(&mut running);
    campaign.model.decode(&mut running);
    assert_eq!(
        replayed_kernels(&executor),
        BTreeSet::from([n.kernel.name.clone()])
    );
    assert_eq!(running.committed_tokens(), expected);
    campaign.assert_serves(Some(&next));
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    let report = campaign.report();
    assert_eq!(report.target, target_of(ARCHITECTURE));
    assert_eq!(report.decisions, [record]);
}

#[test]
fn a_noisy_or_small_gain_is_not_promoted() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());

    // A mean of 880 against 1000, from runs on both sides of it.
    let noisy = [400.0, 400.0, 1400.0, 1000.0, 1200.0];
    let evidence = campaign.measure("noisy", &next, move |n, run| {
        run.primary_latency_us = noisy[n];
    });
    assert_eq!(evidence.gain_permille, 120);
    let record = campaign.submit(evidence, true);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );

    let evidence = campaign.measure("small", &next, latency(970.0));
    let record = campaign.submit(evidence, true);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::GainBelowManualOffer { gain_permille: 30 })
    );
    assert!(!record.promoted);
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_gain_of_seven_percent_waits_for_an_operator() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let evidence = campaign.measure("offer", &next, latency(930.0));
    let record = campaign.submit(evidence.clone(), false);
    assert_eq!(record.decision, PromotionDecision::OfferManual);
    assert!(!record.promoted);
    campaign.assert_serves(Some(&n));

    assert!(campaign.submit(evidence, true).promoted);
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_memory_regression_blocks_a_gain_and_is_named() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let evidence = campaign.measure("memory", &next, |_, run| {
        run.primary_latency_us = 880.0;
        run.peak_memory_bytes = 1080 << 20;
    });
    let record = campaign.submit(evidence, true);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::PeakMemory,
            regression_permille: 80,
            tolerance_permille: 20,
        })
    );
    campaign.assert_serves(Some(&n));
}

#[test]
fn evidence_and_promotions_keep_to_the_target() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let mut evidence = campaign.measure("elsewhere", &next, latency(850.0));
    evidence.target = target_of("sm_86");
    let record = campaign.submit(evidence, true);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::TargetMismatch)
    );
    campaign.assert_serves(Some(&n));

    let operator = campaign.operator.clone();
    let mut start_on = |target| {
        campaign
            .model
            .model
            .start_kernel_promotions(&operator, target, policy(), windows())
    };
    assert_eq!(
        start_on(target_of(ARCHITECTURE)),
        Err(KernelPromotionError::AlreadyStarted)
    );
    let mut fresh = load();
    let mut start_on = |target| {
        fresh
            .model
            .start_kernel_promotions(&n.operator, target, policy(), windows())
    };
    assert_eq!(
        start_on(target_of("sm_86")),
        Err(KernelPromotionError::UndeclaredArchitecture {
            architecture: "sm_86".into()
        })
    );
    let device = DeviceTarget::Accelerator {
        architecture: ARCHITECTURE.into(),
    };
    assert_eq!(
        start_on(HardwareTarget::new("magnetar:provider/absent", device, 1).expect("target")),
        Err(KernelPromotionError::UnknownProvider {
            provider: "magnetar:provider/absent".into()
        })
    );
    assert!(fresh.model.kernel_promotion_report(&n.operator).is_none());
}

#[test]
fn a_regression_after_promotion_is_rolled_back_and_barred() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let gain = campaign.measure("gain", &next, latency(890.0));
    assert!(campaign.submit(gain.clone(), false).promoted);
    assert_eq!(campaign.observe(|_, _| {}), ObservationOutcome::Healthy);
    let mut running = campaign.model.session(1);

    let ObservationOutcome::RolledBack(rollback) = campaign.observe(P95_REGRESSION) else {
        panic!("rolled back");
    };
    assert!(matches!(
        rollback.reason,
        RollbackReason::GuardedRegression {
            metric: GuardedMetric::P95Latency,
            ..
        }
    ));
    assert_eq!(
        campaign.model.state(&next),
        KernelSwapState::Draining { holders: 2 }
    );
    campaign
        .model
        .model
        .step_finish(&mut running)
        .expect("finish");
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
    campaign.assert_serves(Some(&n));
    let report = campaign.report();
    assert_eq!(report.rollbacks, [rollback]);
    assert_eq!(report.barred, [next.record.identity().clone()]);

    // Delivered again, it keeps its number and its bar.
    let delivery = campaign.model.bundle("n+1");
    let again = campaign.model.deliver(&delivery);
    let record = campaign.submit(gain, false);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::RePromotionBarred)
    );
    campaign.assert_serves(Some(&n));
    let evidence = campaign.measure("new", &again, latency(890.0));
    assert!(campaign.submit(evidence, false).promoted);
    campaign.assert_serves(Some(&again));
    assert!(campaign.report().barred.is_empty());
}

#[test]
fn an_operator_can_roll_back_within_the_rollback_window() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    let decided = campaign.report().decisions[0].evidence.evidence_id.clone();
    let (of_n, of_next) = (identity(&n), identity(&next));
    let change = |from: &KernelBundleIdentity, to: &KernelBundleIdentity, cause| KernelPinChange {
        operator: n.operator.clone(),
        from: Some(from.clone()),
        to: Some(to.clone()),
        cause,
    };
    let promoted = KernelPinCause::Promotion {
        evidence_id: decided,
    };
    assert_eq!(campaign.last_change(), change(&of_n, &of_next, promoted));
    assert_eq!(campaign.model.state(&next), KernelSwapState::Pinned);
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    // Past the observation window, inside the rollback window.
    campaign.advance(20);
    assert!(matches!(
        campaign.observe(P95_REGRESSION),
        ObservationOutcome::Closed {
            regression: Some(_)
        }
    ));
    // The regression closed the observation window, but the rollback window
    // is still open: `n` is kept, so the rollback below can pin it.
    assert_eq!(campaign.model.state(&next), KernelSwapState::Pinned);
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    campaign.assert_serves(Some(&next));
    let record = campaign
        .model
        .model
        .request_kernel_rollback(&campaign.operator, "slower in production")
        .expect("rolls back");
    assert_eq!(record.reason, RollbackReason::OperatorRequest);
    assert_eq!(
        record.operator_reason.as_deref(),
        Some("slower in production")
    );
    assert_eq!(campaign.report().rollbacks, std::slice::from_ref(&record));
    let undone = KernelPinCause::Rollback(record);
    assert_eq!(campaign.last_change(), change(&of_next, &of_n, undone));
    // Checked before any request runs, which would release `next` anyway.
    assert_eq!(campaign.model.state(&n), KernelSwapState::Pinned);
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
    campaign.assert_serves(Some(&n));
    assert_eq!(campaign.model.state(&n), KernelSwapState::Pinned);
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
}

#[test]
fn a_revoked_previous_kernel_leaves_the_built_in_ones_to_serve() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    let first = campaign.model.bundle("n");
    assert_eq!(n.record.identity(), &first.identity);
    let revoked = first
        .trust
        .clone()
        .revoke_manifest_digest(first.identity.manifest_digest());
    campaign.model.model.revoke_delivered_kernels(&revoked);
    campaign.assert_serves(Some(&next));

    let ObservationOutcome::RolledBack(record) = campaign.observe(P95_REGRESSION) else {
        panic!("not rolled back");
    };
    campaign.assert_serves(None);
    // The change says what serves, and so does the record of the rollback:
    // `n` could not be pinned, so `to` is the built-in generation.
    let change = campaign.last_change();
    assert_eq!((change.from, change.to), (Some(identity(&next)), None));
    assert_eq!(change.cause, KernelPinCause::Rollback(record.clone()));
    assert_eq!(record.to.value(), 0);
    assert_eq!(campaign.report().rollbacks, [record]);
    assert_eq!(campaign.report().generation.value(), 0);
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
}

/// What a rollback restores must still be prepared: a released kernel is not
/// brought back, even one that is still trusted.
#[test]
fn a_rollback_to_a_released_kernel_leaves_the_built_in_ones_to_serve() {
    for asked in [true, false] {
        let mut campaign = start();
        let (n, next) = (campaign.n.clone(), campaign.next.clone());
        campaign.promote();
        campaign.model.model.end_kernel_rollback(&campaign.operator);
        assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
        campaign.assert_serves(Some(&next));

        let record = if asked {
            campaign.rollback().expect("rolls back")
        } else {
            match campaign.observe(P95_REGRESSION) {
                ObservationOutcome::RolledBack(record) => record,
                other => panic!("not rolled back: {other:?}"),
            }
        };
        assert_eq!(record.to.value(), 0, "{asked}");
        assert_eq!(campaign.report().generation.value(), 0, "{asked}");
        assert_eq!(campaign.report().rollbacks, [record], "{asked}");
        campaign.assert_serves(None);
        assert_eq!(campaign.model.state(&next), KernelSwapState::Released);

        // Delivered again, it can serve again.
        let again = campaign.model.bundle("n");
        let again = campaign.model.deliver(&again);
        campaign.model.pin(&again);
        campaign.assert_serves(Some(&again));
    }
}

/// A rollback is for the requests that start after it.
#[test]
fn a_running_request_keeps_its_kernel_through_a_rollback() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    let mut running = campaign.model.session(2);
    campaign.rollback().expect("rolls back");

    let executor = campaign.model.executor.clone();
    executor.state.lock().unwrap().replays.clear();
    campaign.model.decode(&mut running);
    let of_next = BTreeSet::from([next.kernel.name.clone()]);
    assert_eq!(replayed_kernels(&executor), of_next);
    campaign.assert_serves(Some(&n));
    executor.state.lock().unwrap().replays.clear();
    campaign.model.decode(&mut running);
    assert_eq!(replayed_kernels(&executor), of_next);

    let model = &mut campaign.model.model;
    model.step_finish(&mut running).expect("finish");
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
}

/// An operator's pin is only changed by the operator, unless promotions were
/// started for it.
#[test]
fn nothing_replaces_a_pin_before_its_promotions_start() {
    let mut elsewhere = start();
    let next = elsewhere.next.clone();
    let evidence = elsewhere.measure("gain", &next, latency(890.0));
    let observation = GuardObservation {
        correctness_passed: false,
        guards: evidence.guards,
    };

    let mut model = load();
    let (first, second) = (model.bundle("n"), model.bundle("n+1"));
    let n = model.deliver(&first);
    let next = model.deliver(&second);
    model.pin(&n);
    let not_started = KernelPromotionError::NotStarted;
    assert_eq!(
        model
            .model
            .submit_kernel_evidence(&n.operator, evidence.clone(), true),
        Err(not_started.clone())
    );
    assert_eq!(
        model
            .model
            .observe_promoted_kernel(&n.operator, &observation),
        Err(not_started)
    );
    assert_eq!(model.state(&n), KernelSwapState::Pinned);
    assert_eq!(model.state(&next), KernelSwapState::Prepared);
    assert_eq!(model.model.kernel_swap_report().swaps, 1);

    // The control: once they are started, the same evidence promotes.
    model
        .model
        .start_kernel_promotions(
            &n.operator,
            target_of(ARCHITECTURE),
            PromotionPolicy::default(),
            windows(),
        )
        .expect("starts");
    let candidate = model
        .model
        .kernel_generation(&n.operator, Some(next.record.identity()));
    assert_eq!(candidate, Some(evidence.candidate));
    let record = model
        .model
        .submit_kernel_evidence(&n.operator, evidence, false)
        .expect("decided");
    assert!(record.promoted, "{record:?}");
    assert_eq!(model.state(&next), KernelSwapState::Pinned);
}

#[test]
fn an_explicit_swap_ends_the_promotion() {
    let mut campaign = start();
    let n = campaign.n.clone();
    campaign.promote();
    campaign.model.pin(&n);

    assert_eq!(
        campaign.observe(P95_REGRESSION),
        ObservationOutcome::NotObserving
    );
    campaign.assert_serves(Some(&n));
    assert!(campaign.report().rollbacks.is_empty());
    assert!(campaign.report().barred.is_empty());
    // The window of the promotion no longer releases anything.
    let next = campaign.next.clone();
    campaign.advance(21);
    assert_eq!(
        campaign.model.state(&next),
        KernelSwapState::KeptForRollback
    );
    assert_eq!(
        campaign
            .model
            .model
            .request_kernel_rollback(&campaign.operator, "back"),
        Err(KernelPromotionError::Controller(
            TuningPromotionError::NothingToRollBack
        ))
    );
    // A swap is not a hold: later evidence still promotes over the pin.
    let evidence = campaign.measure("again", &next, latency(890.0));
    assert!(campaign.submit(evidence, false).promoted);
    campaign.assert_serves(Some(&next));
}

/// The swap back is not seen, so the promotion goes on; what the last swap
/// keeps is no longer what the promotion replaced.
#[test]
fn the_rollback_window_releases_only_what_its_promotion_replaced() {
    let mut campaign = start();
    let next = campaign.next.clone();
    campaign.promote();
    let third = campaign.model.bundle("n+2");
    let other = campaign.model.deliver(&third);
    campaign.model.pin(&other);
    campaign.model.pin(&next);
    campaign.advance(21);
    assert_eq!(
        campaign.model.state(&other),
        KernelSwapState::KeptForRollback
    );
}

#[test]
fn only_a_delivered_bundle_is_a_generation() {
    let mut model = load();
    let delivery = model.bundle("n");
    let operator = delivery.operator.clone();
    let identity = Some(&delivery.identity);
    assert_eq!(model.model.kernel_generation(&operator, identity), None);
    let built_in = model.model.kernel_generation(&operator, None);
    assert_eq!(built_in.map(|generation| generation.value()), Some(0));
    model.deliver(&delivery);
    let numbered = model.model.kernel_generation(&operator, identity);
    assert_eq!(numbered.map(|generation| generation.value()), Some(1));
}

#[test]
fn the_end_of_the_rollback_window_releases_the_replaced_kernel() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    campaign.advance(20);
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    campaign.advance(1);
    assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
    assert_eq!(campaign.model.released(), 1);
    assert_eq!(
        campaign
            .model
            .model
            .request_kernel_rollback(&campaign.operator, "back"),
        Err(KernelPromotionError::Controller(
            TuningPromotionError::RollbackWindowExpired {
                tick: 21,
                deadline: 20
            }
        ))
    );
    campaign.assert_serves(Some(&next));
}

/// The promotion is over, but not the time its replaced kernel is kept.
#[test]
fn a_revoked_promotion_still_releases_what_it_replaced() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    let second = campaign.model.bundle("n+1");
    assert_eq!(next.record.identity(), &second.identity);
    let revoked = second
        .trust
        .clone()
        .revoke_manifest_digest(second.identity.manifest_digest());
    campaign.model.model.revoke_delivered_kernels(&revoked);
    campaign.assert_serves(None);

    campaign.advance(20);
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    campaign.advance(1);
    assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
}

#[test]
fn a_refused_swap_leaves_the_controller_on_what_serves() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let next = campaign.next.clone();
    let evidence = campaign.measure("gain", &next, latency(890.0));
    let second = campaign.model.bundle("n+1");
    let revoked = second
        .trust
        .clone()
        .revoke_manifest_digest(second.identity.manifest_digest());
    campaign.model.model.revoke_delivered_kernels(&revoked);

    let error = campaign
        .model
        .model
        .submit_kernel_evidence(&campaign.operator, evidence, false)
        .expect_err("revoked");
    let KernelPromotionError::Pin(refusal) = error else {
        panic!("{error}");
    };
    assert_eq!(refusal.reason, KernelPinRefusalReason::Revoked);
    campaign.assert_serves(Some(&n));
    let report = campaign.report();
    assert!(report.decisions.is_empty() && report.rollbacks.is_empty());
    assert_eq!(
        campaign
            .model
            .model
            .request_kernel_rollback(&campaign.operator, "back"),
        Err(KernelPromotionError::Controller(
            TuningPromotionError::NothingToRollBack
        ))
    );
}

impl Campaign {
    pub(super) fn hold(&mut self, reason: &str) -> Result<(), KernelPromotionError> {
        self.model
            .model
            .hold_kernel_promotions(&self.operator, reason)
    }

    pub(super) fn resume(&mut self, reason: &str) -> Result<(), KernelPromotionError> {
        self.model
            .model
            .resume_kernel_promotions(&self.operator, reason)
    }

    pub(super) fn rollback(
        &mut self,
    ) -> Result<crate::tuning_promotion::RollbackRecord, KernelPromotionError> {
        self.model
            .model
            .request_kernel_rollback(&self.operator, "asked")
    }

    /// Revokes the bundle delivered under `seed`.
    pub(super) fn revoke(&mut self, seed: &str) {
        let delivery = self.model.bundle(seed);
        let revoked = delivery
            .trust
            .clone()
            .revoke_manifest_digest(delivery.identity.manifest_digest());
        self.model.model.revoke_delivered_kernels(&revoked);
    }
}

pub(super) fn held(reason: &str) -> KernelPromotionError {
    KernelPromotionError::Held {
        reason: reason.into(),
    }
}

#[test]
fn held_promotions_refuse_evidence_that_would_promote() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let evidence = campaign.measure("gain", &next, latency(890.0));
    campaign.advance(3);
    campaign.hold("qualified profile").expect("held");

    for approved in [false, true] {
        assert_eq!(
            campaign.model.model.submit_kernel_evidence(
                &campaign.operator,
                evidence.clone(),
                approved
            ),
            Err(held("qualified profile"))
        );
    }
    campaign.assert_serves(Some(&n));
    let report = campaign.report();
    assert_eq!(report.held.as_deref(), Some("qualified profile"));
    let mut hold = crate::KernelPromotionHold {
        tick: 3,
        generation: evidence.incumbent,
        reason: "qualified profile".into(),
        resumed: None,
    };
    assert_eq!(report.holds, [hold.clone()]);
    assert!(report.decisions.is_empty());

    campaign.advance(4);
    campaign.resume("profile left").expect("resumed");
    hold.resumed = Some(crate::KernelPromotionResume {
        tick: 7,
        reason: "profile left".into(),
    });
    let report = campaign.report();
    assert_eq!(report.held, None);
    assert_eq!(report.holds, [hold]);
    // The refusal recorded nothing: the same evidence promotes.
    assert!(campaign.submit(evidence, false).promoted);
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_held_promotion_is_not_rolled_back_without_an_operator() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    let guards = campaign.measure("observed", &n, P95_REGRESSION).guards;
    campaign.hold("incident").expect("held");
    let observation = GuardObservation {
        correctness_passed: false,
        guards,
    };
    assert_eq!(
        campaign
            .model
            .model
            .observe_promoted_kernel(&campaign.operator, &observation),
        Err(held("incident"))
    );
    campaign.assert_serves(Some(&next));
    assert!(campaign.report().rollbacks.is_empty());

    let record = campaign.rollback().expect("an operator's rollback acts");
    assert_eq!(record.operator_reason.as_deref(), Some("asked"));
    campaign.assert_serves(Some(&n));
    assert_eq!(campaign.report().held.as_deref(), Some("incident"));
}

#[test]
fn a_swap_and_the_ticks_act_under_a_hold() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    campaign.hold("incident").expect("held");
    campaign.advance(21);
    assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
    campaign.model.pin(&next);
    let again = campaign.model.bundle("n");
    let again = campaign.model.deliver(&again);
    campaign.model.pin(&again);
    campaign.assert_serves(Some(&again));
    assert_eq!(campaign.report().held.as_deref(), Some("incident"));
}

#[test]
fn a_hold_resume_or_rollback_out_of_turn_is_refused() {
    let mut fresh = load();
    let operator = fresh.bundle("n").operator.clone();
    assert_eq!(
        fresh.model.hold_kernel_promotions(&operator, "why"),
        Err(KernelPromotionError::NotStarted)
    );
    assert_eq!(
        fresh.model.resume_kernel_promotions(&operator, "why"),
        Err(KernelPromotionError::NotStarted)
    );

    let mut campaign = start();
    let next = campaign.next.clone();
    campaign.promote();
    let blank = Err(KernelPromotionError::EmptyReason);
    assert_eq!(campaign.hold(" "), blank);
    assert_eq!(campaign.resume("why"), Err(KernelPromotionError::NotHeld));
    assert_eq!(
        campaign
            .model
            .model
            .request_kernel_rollback(&campaign.operator, "\t"),
        Err(KernelPromotionError::EmptyReason)
    );
    campaign.assert_serves(Some(&next));
    campaign.hold("first").expect("held");
    assert_eq!(
        campaign.hold("second"),
        Err(KernelPromotionError::AlreadyHeld {
            reason: "first".into()
        })
    );
    assert_eq!(campaign.resume(""), blank);
    let report = campaign.report();
    assert_eq!(report.held.as_deref(), Some("first"));
    assert_eq!(report.holds.len(), 1);
}

#[test]
fn a_held_kernel_that_is_revoked_stops_serving_new_work() {
    let mut campaign = start();
    campaign.promote();
    campaign.hold("incident").expect("held");
    campaign.revoke("n+1");
    campaign.assert_serves(None);
    assert_eq!(campaign.report().held.as_deref(), Some("incident"));
    // The revocation ended the promotion: there is nothing to roll back.
    assert_eq!(
        campaign.rollback(),
        Err(KernelPromotionError::Controller(
            TuningPromotionError::NothingToRollBack
        ))
    );
    campaign.assert_serves(None);
}

#[test]
fn a_rollback_under_a_hold_never_revives_a_revoked_kernel() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    campaign.hold("incident").expect("held");
    campaign.revoke("n");
    campaign.assert_serves(Some(&next));
    campaign.rollback().expect("rolls back");
    campaign.assert_serves(None);
    let refusal = pin_refusal(campaign.model.model.swap_kernel_pin(
        &campaign.operator,
        Some(n.record.identity()),
        "test",
    ));
    assert_eq!(refusal.reason, KernelPinRefusalReason::Revoked);
    campaign.assert_serves(None);
}

#[test]
fn a_policy_that_would_hold_nothing_by_mistake_starts_no_promotion() {
    for (name, reason) in [("adaptive_retunning", "frozen"), ("adaptive_retuning", " ")] {
        let mut model = load();
        let operator = model.bundle("n").operator.clone();
        let mut config = model.model.runtime.runtime_config().clone();
        config
            .tuning
            .disabled_optimizations
            .insert(name.into(), reason.into());
        model.model.runtime.set_config_for_test(config);
        assert!(
            matches!(
                model.model.start_kernel_promotions(
                    &operator,
                    target_of(ARCHITECTURE),
                    policy(),
                    windows(),
                ),
                Err(KernelPromotionError::Policy(_))
            ),
            "{name}"
        );
        assert_eq!(model.model.kernel_promotion_report(&operator), None);
    }
}

#[test]
fn the_tuning_policy_holds_every_operator_and_no_resume_lifts_it() {
    let mut campaign = start_under_policy("frozen for an audit");
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let evidence = campaign.measure("gain", &next, latency(890.0));
    assert_eq!(
        campaign
            .model
            .model
            .submit_kernel_evidence(&campaign.operator, evidence, true),
        Err(held("frozen for an audit"))
    );
    assert_eq!(
        campaign.resume("audit over"),
        Err(KernelPromotionError::HeldByPolicy {
            reason: "frozen for an audit".into()
        })
    );
    assert_eq!(
        campaign.hold("mine"),
        Err(KernelPromotionError::AlreadyHeld {
            reason: "frozen for an audit".into()
        })
    );
    campaign.assert_serves(Some(&n));
    let report = campaign.report();
    assert_eq!(report.held.as_deref(), Some("frozen for an audit"));
    assert_eq!(report.holds.len(), 1);
    assert_eq!(report.holds[0].resumed, None);
    // An operator's swap still acts.
    campaign.model.pin(&next);
    campaign.assert_serves(Some(&next));
}

/// Evidence for the generation already in force promotes nothing: the
/// decision names why, and what serves does not change.
#[test]
fn evidence_for_the_generation_already_in_force_promotes_nothing() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let evidence = campaign.measure("gain", &next, latency(890.0));
    assert!(campaign.submit(evidence.clone(), false).promoted);

    let record = campaign.submit(evidence, false);
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::AlreadyActive)
    );
    assert!(!record.promoted);
    campaign.assert_serves(Some(&next));
}
