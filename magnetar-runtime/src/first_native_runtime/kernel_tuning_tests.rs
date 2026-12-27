//! Tuning campaigns drive the live pin of a production model through its
//! kernel promotion, over the kernels of `kernel_promotion_tests`
//! (`run-bounded-external-autotuning` tasks 2.1 to 2.3).

use super::kernel_promotion_tests::{
    Campaign, P95_REGRESSION, held, latency, replayed_kernels, start,
};
use super::kernel_release_tests::load;
use super::*;
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_delivery::DeliveredKernel;
use crate::tuning_campaign::{
    BudgetDimension, CampaignBudget, CampaignConfig, CampaignPhase, CampaignUsage, CanarySample,
    StopReason, TuningCampaignError, TuningCampaignReport,
};
use crate::tuning_promotion::{AbEvidence, ObservationOutcome, PromotionDecision};
use crate::{KernelPromotionError, KernelSwapState};

const STEADY: CanarySample = CanarySample {
    candidate_p95_us: 100,
    incumbent_p95_us: 100,
};

const SLOWER: CanarySample = CanarySample {
    candidate_p95_us: 1021,
    incumbent_p95_us: 1000,
};

const CANARY: CampaignPhase = CampaignPhase::Canary {
    index: 0,
    passed_windows: 0,
};

const SERVING_CHANGED: CampaignPhase = CampaignPhase::Stopped(StopReason::ServingChanged);

pub(super) fn budget() -> CampaignBudget {
    CampaignBudget::new(10, 100, 1 << 40, 100).expect("budget")
}

pub(super) fn config(rounds: u32, cooldown: u64, windows: u32) -> CampaignConfig {
    CampaignConfig::new(rounds, cooldown, windows, false).expect("config")
}

fn bundle(kernel: &DeliveredKernel) -> KernelBundleIdentity {
    kernel.record.identity().clone()
}

fn finished(phase: &'static str) -> TuningCampaignError {
    TuningCampaignError::Finished { phase }
}

impl Campaign {
    /// A third delivered kernel.
    pub(super) fn third(&mut self) -> DeliveredKernel {
        let delivery = self.model.bundle("n+2");
        self.model.deliver(&delivery)
    }

    pub(super) fn start_tuning(
        &mut self,
        candidates: &[&DeliveredKernel],
        budget: CampaignBudget,
        config: CampaignConfig,
    ) -> Result<(), TuningCampaignError> {
        let candidates = candidates.iter().map(|kernel| bundle(kernel)).collect();
        self.model
            .model
            .start_tuning_campaign(&self.operator, candidates, budget, config)
    }

    /// An 11% gain of `candidate` over what serves.
    pub(super) fn gain(&mut self, id: &str, candidate: &DeliveredKernel) -> AbEvidence {
        self.measure(id, candidate, latency(890.0))
    }

    pub(super) fn tune(
        &mut self,
        evidence: AbEvidence,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.model
            .model
            .submit_tuning_evidence(&self.operator, evidence)
    }

    fn canary(&mut self, sample: CanarySample) -> Result<CampaignPhase, TuningCampaignError> {
        self.model
            .model
            .observe_tuning_canary(&self.operator, sample)
    }

    fn charge(&mut self, compute: u64, memory: u64) -> Result<(), TuningCampaignError> {
        self.model
            .model
            .charge_tuning_campaign(&self.operator, compute, memory)
    }

    pub(super) fn end(&mut self) -> Result<(), TuningCampaignError> {
        self.model.model.end_tuning_campaign(&self.operator)
    }

    pub(super) fn tuning(&mut self) -> TuningCampaignReport {
        self.model
            .model
            .tuning_campaign_report(&self.operator)
            .expect("a campaign")
    }

    /// A campaign over `n+1` whose evidence passed: the next canary window
    /// promotes it.
    fn at_the_canary(&mut self) {
        let next = self.next.clone();
        self.start_tuning(&[&next], budget(), config(1, 0, 1))
            .expect("starts");
        let evidence = self.gain("gain", &next);
        assert_eq!(self.tune(evidence), Ok(CANARY));
    }
}

#[test]
fn a_qualified_improvement_is_promoted_after_its_canary_checks() {
    let mut campaign = start();
    let expected = campaign.model.session(3).committed_tokens().to_vec();
    let mut running = campaign.model.session(1);
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign
        .start_tuning(&[&next], budget(), config(2, 0, 2))
        .expect("starts");

    let first = campaign.gain("ev-1", &next);
    assert_eq!(
        campaign.tune(first),
        Ok(CampaignPhase::Evaluating {
            index: 0,
            qualifying: 1
        })
    );
    let second = campaign.gain("ev-2", &next);
    assert_eq!(campaign.tune(second.clone()), Ok(CANARY));
    assert_eq!(
        campaign.canary(STEADY),
        Ok(CampaignPhase::Canary {
            index: 0,
            passed_windows: 1
        })
    );
    campaign.assert_serves(Some(&n));
    assert!(campaign.report().decisions.is_empty());

    assert_eq!(campaign.canary(STEADY), Ok(CampaignPhase::Completed));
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

    // The record and the rollback window of any other promotion.
    let decisions = campaign.report().decisions;
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].evidence, second);
    assert_eq!(decisions[0].decision, PromotionDecision::AutoPromote);
    assert!(decisions[0].promoted);
    assert_eq!(
        campaign.tuning(),
        TuningCampaignReport {
            phase: CampaignPhase::Completed,
            usage: CampaignUsage {
                candidate_evaluations: 2,
                ..CampaignUsage::default()
            },
            budget: budget(),
            candidates: vec![bundle(&next)],
        }
    );
    campaign
        .model
        .model
        .request_kernel_rollback(&campaign.operator, "back")
        .expect("within the window");
    campaign.assert_serves(Some(&n));
    assert_eq!(campaign.tuning().phase, CampaignPhase::Completed);
}

#[test]
fn a_canary_tail_regression_stops_the_campaign_and_decode_goes_on() {
    let mut campaign = start();
    let expected = campaign.model.session(3).committed_tokens().to_vec();
    let mut running = campaign.model.session(1);
    let n = campaign.n.clone();
    campaign.at_the_canary();

    let stopped = CampaignPhase::Stopped(StopReason::CanaryTailRegression {
        candidate_p95_us: 1021,
        incumbent_p95_us: 1000,
    });
    assert_eq!(campaign.canary(SLOWER), Ok(stopped));
    campaign.model.decode(&mut running);
    campaign.model.decode(&mut running);
    assert_eq!(running.committed_tokens(), expected);
    assert_eq!(campaign.canary(STEADY), Err(finished("stopped")));
    campaign.assert_serves(Some(&n));
    assert!(campaign.report().decisions.is_empty());
}

#[test]
fn an_exhausted_campaign_promotes_nothing() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let dimensions = [
        BudgetDimension::CandidateEvaluations,
        BudgetDimension::ComputeTicks,
        BudgetDimension::MemoryBytes,
        BudgetDimension::WallTicks,
    ];
    for dimension in dimensions {
        let tight = CampaignBudget::new(2, 10, 100, 10).expect("budget");
        campaign
            .start_tuning(&[&next], tight, config(2, 0, 1))
            .expect("a new one starts after the last");
        let first = campaign.gain("ev-1", &next);
        campaign.tune(first).expect("round 1");
        let second = campaign.gain("ev-2", &next);
        // Every budget is at its maximum, which is allowed.
        campaign.charge(10, 100).expect("charge");
        campaign.advance(10);
        assert_eq!(campaign.tune(second.clone()), Ok(CANARY));

        let exhausted = CampaignPhase::Exhausted(dimension);
        match dimension {
            // A third round needs a candidate still under evaluation.
            BudgetDimension::CandidateEvaluations => {
                campaign.end().expect("ends");
                campaign
                    .start_tuning(&[&next], tight, config(3, 0, 1))
                    .expect("starts");
                for id in ["ev-3", "ev-4"] {
                    let evidence = campaign.gain(id, &next);
                    campaign.tune(evidence).expect("round");
                }
                let third = campaign.gain("ev-5", &next);
                assert_eq!(campaign.tune(third), Ok(exhausted));
            }
            BudgetDimension::ComputeTicks => {
                campaign.charge(1, 0).expect("charge");
                assert_eq!(campaign.tuning().phase, CANARY);
                assert_eq!(campaign.canary(STEADY), Ok(exhausted));
            }
            BudgetDimension::MemoryBytes => {
                campaign.charge(0, 1).expect("charge");
                assert_eq!(campaign.canary(STEADY), Ok(exhausted));
            }
            // The ticks of the promotions are the clock.
            BudgetDimension::WallTicks => {
                campaign.advance(1);
                assert_eq!(campaign.tuning().phase, exhausted);
                assert_eq!(campaign.tuning().usage.wall_ticks, 11);
                assert_eq!(campaign.canary(STEADY), Err(finished("exhausted")));
            }
        }
        assert_eq!(campaign.tuning().phase, exhausted);
        assert_eq!(campaign.tune(second), Err(finished("exhausted")));
        assert_eq!(campaign.charge(1, 1), Err(finished("exhausted")));
        campaign.assert_serves(Some(&n));
    }
    assert!(campaign.report().decisions.is_empty());
}

#[test]
fn a_start_is_refused_with_its_reason() {
    let mut fresh = load();
    let delivery = fresh.bundle("n");
    let start_on = fresh.model.start_tuning_campaign(
        &delivery.operator,
        vec![delivery.identity.clone()],
        budget(),
        config(1, 0, 1),
    );
    assert_eq!(start_on, Err(KernelPromotionError::NotStarted.into()));

    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let third = campaign.third();
    let mut refused = |candidates: &[&DeliveredKernel], budget| {
        let error = campaign.start_tuning(candidates, budget, config(1, 0, 1));
        assert_eq!(
            campaign
                .model
                .model
                .tuning_campaign_report(&campaign.operator),
            None
        );
        error.expect_err("refused")
    };
    assert_eq!(
        refused(&[], budget()),
        TuningCampaignError::EmptyCandidateList
    );
    let one = CampaignBudget::new(1, 1, 1, 1).expect("budget");
    assert_eq!(
        refused(&[&next, &third], one),
        TuningCampaignError::TooManyCandidates { count: 2, max: 1 }
    );
    let named = |kernel: &DeliveredKernel| Box::new(bundle(kernel));
    assert_eq!(
        refused(&[&next, &next], budget()),
        TuningCampaignError::DuplicateCandidate {
            bundle: named(&next)
        }
    );
    assert_eq!(
        refused(&[&next, &n], budget()),
        TuningCampaignError::ServingCandidate { bundle: named(&n) }
    );
    let undelivered = campaign.model.bundle("n+3").identity;
    assert_eq!(
        campaign.model.model.start_tuning_campaign(
            &campaign.operator,
            vec![undelivered.clone()],
            budget(),
            config(1, 0, 1)
        ),
        Err(TuningCampaignError::UndeliveredCandidate {
            bundle: Box::new(undelivered)
        })
    );

    campaign.revoke("n+2");
    assert_eq!(
        campaign.start_tuning(&[&third], budget(), config(1, 0, 1)),
        Err(TuningCampaignError::RevokedCandidate {
            bundle: named(&third)
        })
    );

    campaign.hold("incident").expect("held");
    assert_eq!(
        campaign.start_tuning(&[&next], budget(), config(1, 0, 1)),
        Err(held("incident").into())
    );
    campaign.resume("over").expect("resumed");
    campaign
        .start_tuning(&[&next], budget(), config(1, 0, 1))
        .expect("starts");
    assert_eq!(
        campaign.start_tuning(&[&next], budget(), config(1, 0, 1)),
        Err(TuningCampaignError::AlreadyRunning)
    );
}

#[test]
fn a_released_or_barred_bundle_is_no_candidate() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.promote();
    assert!(matches!(
        campaign.observe(P95_REGRESSION),
        ObservationOutcome::RolledBack(_)
    ));
    assert_eq!(campaign.model.state(&next), KernelSwapState::Released);
    assert_eq!(
        campaign.start_tuning(&[&next], budget(), config(1, 0, 1)),
        Err(TuningCampaignError::ReleasedCandidate {
            bundle: Box::new(bundle(&next))
        })
    );
    // Delivered again, it keeps its bar.
    let delivery = campaign.model.bundle("n+1");
    campaign.model.deliver(&delivery);
    assert_eq!(
        campaign.start_tuning(&[&next], budget(), config(1, 0, 1)),
        Err(TuningCampaignError::BarredCandidate {
            bundle: Box::new(bundle(&next))
        })
    );
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_held_campaign_takes_no_step_and_spends_nothing() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.at_the_canary();
    let before = campaign.tuning();
    campaign.hold("incident").expect("held");

    let refused: TuningCampaignError = held("incident").into();
    let evidence = campaign.gain("held", &next);
    assert_eq!(campaign.tune(evidence), Err(refused.clone()));
    assert_eq!(campaign.canary(STEADY), Err(refused.clone()));
    assert_eq!(campaign.canary(SLOWER), Err(refused.clone()));
    assert_eq!(campaign.charge(1000, 1000), Err(refused));
    assert_eq!(campaign.tuning(), before);
    campaign.assert_serves(Some(&n));

    campaign.resume("over").expect("resumed");
    assert_eq!(campaign.canary(STEADY), Ok(CampaignPhase::Completed));
    campaign.assert_serves(Some(&next));
    // The first promotion's rollback window ends before a campaign starts.
    campaign.advance(21);

    let third = campaign.third();
    campaign
        .start_tuning(&[&third], budget(), config(1, 0, 1))
        .expect("starts");
    campaign.hold("again").expect("held");
    campaign.end().expect("a held campaign can end");
    assert_eq!(campaign.tuning().phase, CampaignPhase::Ended);
}

#[test]
fn an_ended_campaign_takes_no_step() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let none = Err(TuningCampaignError::NoCampaign);
    assert_eq!(campaign.end(), none);
    assert_eq!(
        campaign.canary(STEADY),
        Err(TuningCampaignError::NoCampaign)
    );
    campaign.at_the_canary();
    campaign.end().expect("ends");
    assert_eq!(campaign.canary(STEADY), Err(finished("ended")));
    assert_eq!(campaign.end(), Err(finished("ended")));
    campaign.assert_serves(Some(&n));
    campaign.at_the_canary();
}

#[derive(Clone, Copy, Debug)]
enum Outside {
    Swap,
    SwapAndBack,
    Revocation,
    OtherEvidence,
}

#[test]
fn a_change_of_what_serves_stops_the_campaign() {
    for change in [
        Outside::Swap,
        Outside::SwapAndBack,
        Outside::Revocation,
        Outside::OtherEvidence,
    ] {
        let mut campaign = start();
        let n = campaign.n.clone();
        let third = campaign.third();
        campaign.at_the_canary();
        let serves = match change {
            Outside::Swap => {
                campaign.model.pin(&third);
                Some(third)
            }
            Outside::SwapAndBack => {
                campaign.model.pin(&third);
                campaign.model.pin(&n);
                Some(n)
            }
            Outside::Revocation => {
                campaign.revoke("n");
                None
            }
            Outside::OtherEvidence => {
                let evidence = campaign.gain("other", &third);
                assert!(campaign.submit(evidence, false).promoted);
                Some(third)
            }
        };
        assert_eq!(
            campaign.canary(STEADY),
            Err(finished("stopped")),
            "{change:?}"
        );
        assert_eq!(campaign.tuning().phase, SERVING_CHANGED, "{change:?}");
        campaign.assert_serves(serves.as_ref());
    }
}

#[test]
fn a_rollback_of_what_the_campaign_promoted_stops_it() {
    for asked in [true, false] {
        let mut campaign = start();
        let (n, next) = (campaign.n.clone(), campaign.next.clone());
        let third = campaign.third();
        campaign
            .start_tuning(&[&next, &third], budget(), config(1, 21, 1))
            .expect("starts");
        let evidence = campaign.gain("gain", &next);
        campaign.tune(evidence).expect("round");
        campaign.canary(STEADY).expect("promotes");
        if asked {
            campaign.rollback().expect("rolls back");
        } else {
            assert!(matches!(
                campaign.observe(P95_REGRESSION),
                ObservationOutcome::RolledBack(_)
            ));
        }
        assert_eq!(campaign.tuning().phase, SERVING_CHANGED, "{asked}");
        campaign.assert_serves(Some(&n));
        assert_eq!(campaign.canary(STEADY), Err(finished("stopped")));
    }
}

#[test]
fn a_candidate_revoked_or_released_before_its_turn_stops_the_campaign() {
    for revoked in [true, false] {
        let mut campaign = start();
        let (n, next) = (campaign.n.clone(), campaign.next.clone());
        let third = campaign.third();
        // Pinned once, so that it can be released.
        campaign.model.pin(&third);
        campaign.model.pin(&n);
        campaign
            .start_tuning(&[&next, &third], budget(), config(1, 21, 1))
            .expect("starts");
        let reason = if revoked {
            campaign.revoke("n+2");
            StopReason::CandidateRevoked { index: 1 }
        } else {
            campaign.model.model.end_kernel_rollback(&campaign.operator);
            assert_eq!(campaign.model.state(&third), KernelSwapState::Released);
            StopReason::CandidateReleased { index: 1 }
        };
        // Not yet its turn.
        let small = campaign.measure("small", &next, latency(970.0));
        assert_eq!(
            campaign.tune(small),
            Ok(CampaignPhase::Evaluating {
                index: 1,
                qualifying: 0
            })
        );
        assert_eq!(campaign.tuning().phase, CampaignPhase::Stopped(reason));
        campaign.assert_serves(Some(&n));
    }
}

#[test]
fn a_candidate_revoked_during_its_canary_is_not_promoted() {
    let mut campaign = start();
    let n = campaign.n.clone();
    campaign.at_the_canary();
    campaign.revoke("n+1");
    assert_eq!(campaign.canary(STEADY), Err(finished("stopped")));
    assert_eq!(
        campaign.tuning().phase,
        CampaignPhase::Stopped(StopReason::CandidateRevoked { index: 0 })
    );
    campaign.assert_serves(Some(&n));
    assert!(campaign.report().decisions.is_empty());
}

#[test]
fn a_manual_offer_needs_the_approval_of_the_campaign() {
    for approved in [false, true] {
        let mut campaign = start();
        let (n, next) = (campaign.n.clone(), campaign.next.clone());
        let config = CampaignConfig::new(1, 0, 1, approved).expect("config");
        campaign
            .start_tuning(&[&next], budget(), config)
            .expect("starts");
        let offer = campaign.measure("offer", &next, latency(930.0));
        assert_eq!(campaign.tune(offer), Ok(CANARY));
        let phase = if approved {
            CampaignPhase::Completed
        } else {
            CampaignPhase::AwaitingOperator { index: 0 }
        };
        assert_eq!(campaign.canary(STEADY), Ok(phase));
        campaign.assert_serves(Some(if approved { &next } else { &n }));
        let decisions = campaign.report().decisions;
        assert_eq!(decisions[0].decision, PromotionDecision::OfferManual);
        assert_eq!(decisions[0].promoted, approved);
    }
}

#[test]
fn a_second_promotion_waits_for_the_first_rollback_window_to_end() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let third = campaign.third();
    // The rollback window of `windows()` is 20 ticks: the cool-down is one more.
    campaign
        .start_tuning(&[&next, &third], budget(), config(1, 21, 1))
        .expect("starts");
    let evidence = campaign.gain("first", &next);
    campaign.tune(evidence).expect("round");
    assert_eq!(
        campaign.canary(STEADY),
        Ok(CampaignPhase::Evaluating {
            index: 1,
            qualifying: 0
        })
    );
    // Measured against what the campaign itself promoted.
    let evidence = campaign.gain("second", &third);
    campaign.tune(evidence).expect("round");
    let waiting = CampaignPhase::Canary {
        index: 1,
        passed_windows: 0,
    };
    campaign.advance(20);
    assert_eq!(campaign.canary(STEADY), Ok(waiting));
    campaign.assert_serves(Some(&next));
    // The first kernel is still kept for its rollback, to the last tick.
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);

    campaign.advance(1);
    // Its window ended before the second promotion: it is given back by the
    // clock, not taken over by the next promotion.
    assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
    assert_eq!(campaign.canary(STEADY), Ok(CampaignPhase::Completed));
    campaign.assert_serves(Some(&third));
}

#[test]
fn a_campaign_that_could_promote_twice_inside_one_rollback_window_is_refused() {
    let invalid = |reason: &'static str| Err(TuningCampaignError::InvalidConfig { reason });
    // The rollback window is 20 ticks: a cool-down of 20 still lets the second
    // promotion take the first one's place on the last tick of its window.
    for cooldown in [0, 5, 20] {
        let mut campaign = start();
        let (next, third) = (campaign.next.clone(), campaign.third());
        assert_eq!(
            campaign.start_tuning(&[&next, &third], budget(), config(1, cooldown, 1)),
            invalid(
                "the cool-down must be longer than the rollback window when a campaign can promote twice"
            ),
            "cool-down {cooldown}"
        );
        assert_eq!(campaign.report().decisions.len(), 0);
    }
    // One candidate can promote once, so any cool-down is fine.
    let mut campaign = start();
    let next = campaign.next.clone();
    assert_eq!(
        campaign.start_tuning(&[&next], budget(), config(1, 0, 1)),
        Ok(())
    );
}

#[test]
fn no_campaign_starts_while_a_promotion_keeps_its_replaced_kernel() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let third = campaign.third();
    campaign
        .start_tuning(&[&next], budget(), config(1, 0, 1))
        .expect("starts");
    let evidence = campaign.gain("first", &next);
    campaign.tune(evidence).expect("round");
    assert_eq!(campaign.canary(STEADY), Ok(CampaignPhase::Completed));
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);

    assert_eq!(
        campaign.start_tuning(&[&third], budget(), config(1, 0, 1)),
        Err(TuningCampaignError::InvalidConfig {
            reason: "a rollback window is still open: a new promotion would take its place"
        })
    );
    // The first kernel keeps its rollback and what serves is unchanged.
    assert_eq!(campaign.model.state(&n), KernelSwapState::KeptForRollback);
    campaign.assert_serves(Some(&next));

    campaign.advance(21);
    assert_eq!(campaign.model.state(&n), KernelSwapState::Released);
    assert_eq!(
        campaign.start_tuning(&[&third], budget(), config(1, 0, 1)),
        Ok(())
    );
}

#[test]
fn a_refused_pin_at_the_final_canary_leaves_the_controller_and_the_pins_on_the_incumbent() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    // Two canary windows: the second one is the final one, which decides.
    campaign
        .start_tuning(&[&next], budget(), config(1, 0, 2))
        .expect("starts");
    let evidence = campaign.gain("gain", &next);
    assert_eq!(campaign.tune(evidence), Ok(CANARY));
    assert_eq!(
        campaign.canary(STEADY),
        Ok(CampaignPhase::Canary {
            index: 0,
            passed_windows: 1
        })
    );
    // The registry forgets the candidate before the final window decides: the
    // campaign still stands on it, but it can no longer be pinned.
    campaign
        .model
        .model
        .runtime
        .kernel_registry_mut()
        .forget_external_kernel(&next.kernel);

    let error = campaign
        .canary(STEADY)
        .expect_err("the final canary's pin is refused");
    assert!(
        matches!(
            error,
            TuningCampaignError::Promotion(KernelPromotionError::Pin(_))
        ),
        "{error}"
    );
    let registry = campaign.model.model.runtime.kernel_registry();
    assert!(registry.is_pinned(&n.kernel));
    assert!(!registry.is_pinned(&next.kernel));
    campaign.assert_serves(Some(&n));
    let report = campaign.report();
    assert!(report.decisions.is_empty() && report.rollbacks.is_empty());
    assert_eq!(
        campaign.tuning().phase,
        CampaignPhase::Canary {
            index: 0,
            passed_windows: 1
        }
    );
}

#[test]
fn after_a_canary_tail_regression_the_last_valid_generation_is_still_acquirable() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let incumbent = campaign
        .model
        .model
        .runtime
        .kernel_registry()
        .active_prepared_kernel(&n.kernel)
        .map(|prepared| prepared.id)
        .expect("the incumbent is the active generation");
    campaign.at_the_canary();
    assert_eq!(
        campaign.canary(SLOWER),
        Ok(CampaignPhase::Stopped(StopReason::CanaryTailRegression {
            candidate_p95_us: 1021,
            incumbent_p95_us: 1000,
        }))
    );
    // Promotion has stopped; the incumbent is still acquirable by new work.
    let registry = campaign.model.model.runtime.kernel_registry();
    assert_eq!(registry.admit_new_batch_work(&n.kernel), Some(incumbent));
    assert_eq!(
        registry
            .active_prepared_kernel(&n.kernel)
            .map(|prepared| prepared.id),
        Some(incumbent)
    );
    campaign.assert_serves(Some(&n));
}
