//! Unit tests for the state machine of `crate::tuning_campaign`. What it does
//! to the live pin is in `first_native_runtime::kernel_tuning_tests`.

use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::tuning_campaign::*;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardSet, HardwareTarget, PromotionDecision, PromotionPolicy,
    PromotionRecord, RejectReason,
};

const TOLERANCE: u32 = 20;

fn prepared(value: u64) -> PreparedKernelGeneration {
    PreparedKernelGeneration::new(value)
}

fn target() -> HardwareTarget {
    let device = DeviceTarget::Accelerator {
        architecture: "sm_86".to_owned(),
    };
    HardwareTarget::new("magnetar:provider/cuda", device, 12).expect("target")
}

fn budget() -> CampaignBudget {
    CampaignBudget::new(10, 100, 1 << 40, 100).expect("budget")
}

fn config(rounds: u32, cooldown: u64, windows: u32) -> CampaignConfig {
    CampaignConfig::new(rounds, cooldown, windows, false).expect("config")
}

/// A campaign started at `now` on generation 1.
fn campaign_at(
    now: u64,
    candidates: &[u64],
    budget: CampaignBudget,
    config: CampaignConfig,
) -> TuningCampaign {
    let candidates = candidates
        .iter()
        .map(|&value| {
            let digest = KernelBlobDigest::of_bytes(&value.to_le_bytes());
            let bundle = KernelBundleIdentity::from_digests(digest, []);
            (bundle, prepared(value))
        })
        .collect();
    TuningCampaign::new(candidates, budget, config, now, prepared(1))
}

fn campaign(candidates: &[u64], budget: CampaignBudget, config: CampaignConfig) -> TuningCampaign {
    campaign_at(0, candidates, budget, config)
}

/// A gain of 150 permille with a lower bound of 50.
fn auto(candidate: u64, incumbent: u64) -> AbEvidence {
    AbEvidence {
        evidence_id: "ev".to_owned(),
        target: target(),
        workload_id: "qwen-128-token".to_owned(),
        candidate: prepared(candidate),
        incumbent: prepared(incumbent),
        interleaved: true,
        candidate_runs: 10,
        incumbent_runs: 10,
        gain_permille: 150,
        gain_lower_bound_permille: 50,
        quality_canary_passed: true,
        guards: GuardSet::default(),
        candidate_peak_memory_bytes: 1 << 30,
        candidate_p95_latency_us: 100,
        free_device_memory_bytes: 10 << 30,
        loaded_memory_bytes: 0,
    }
}

fn submit(
    campaign: &mut TuningCampaign,
    now: u64,
    evidence: AbEvidence,
) -> Result<CampaignPhase, TuningCampaignError> {
    let policy = PromotionPolicy::default()
        .with_qualified_workloads(["qwen-128-token"])
        .expect("policy");
    campaign.submit_evidence(now, evidence, &target(), &policy)
}

fn sample(candidate_p95_us: u64, incumbent_p95_us: u64) -> CanarySample {
    CanarySample {
        candidate_p95_us,
        incumbent_p95_us,
    }
}

/// Whether the window passed the last canary: the evidence is then due.
fn window(campaign: &mut TuningCampaign, now: u64) -> bool {
    campaign
        .observe_canary(now, sample(100, 100), TOLERANCE)
        .expect("window")
        .is_some()
}

fn answer(decision: PromotionDecision, promoted: bool) -> PromotionRecord {
    PromotionRecord {
        evidence: auto(2, 1),
        decision,
        promoted,
    }
}

fn evaluating(index: usize, qualifying: u32) -> CampaignPhase {
    CampaignPhase::Evaluating { index, qualifying }
}

#[test]
fn rejects_every_zero_budget() {
    for (budget, field) in [
        (CampaignBudget::new(0, 1, 1, 1), "candidate evaluations"),
        (CampaignBudget::new(1, 0, 1, 1), "compute ticks"),
        (CampaignBudget::new(1, 1, 0, 1), "memory bytes"),
        (CampaignBudget::new(1, 1, 1, 0), "wall ticks"),
    ] {
        assert_eq!(
            budget.unwrap_err(),
            TuningCampaignError::InvalidBudget { field }
        );
    }
}

#[test]
fn rejects_zero_hysteresis_and_zero_canary_windows() {
    for (rounds, windows) in [(0, 1), (1, 0)] {
        assert!(matches!(
            CampaignConfig::new(rounds, 0, windows, false),
            Err(TuningCampaignError::InvalidConfig { .. })
        ));
    }
    // A zero cool-down is allowed.
    assert!(CampaignConfig::new(1, 0, 1, false).is_ok());
}

#[test]
fn a_round_that_does_not_qualify_drops_the_candidate_and_its_streak() {
    let mut campaign = campaign(&[2, 3], budget(), config(2, 0, 1));
    submit(&mut campaign, 0, auto(2, 1)).expect("qualifying");
    let mut failing = auto(2, 1);
    failing.quality_canary_passed = false;
    assert_eq!(submit(&mut campaign, 0, failing), Ok(evaluating(1, 0)));
    // One qualifying round for candidate 3 is not two in a row.
    assert_eq!(submit(&mut campaign, 0, auto(3, 1)), Ok(evaluating(1, 1)));
}

/// A round measured on a workload the policy does not name ends the candidate's
/// evaluation and counts as one, like any other rejected round.
#[test]
fn a_round_on_a_workload_the_policy_does_not_name_ends_the_candidate() {
    let mut campaign = campaign(&[2, 3], budget(), config(1, 0, 1));
    let evidence = AbEvidence {
        workload_id: "another".to_owned(),
        ..auto(2, 1)
    };
    assert_eq!(submit(&mut campaign, 0, evidence), Ok(evaluating(1, 0)));
    assert_eq!(campaign.report().usage.candidate_evaluations, 1);
    // The same gain on a workload the policy names does qualify.
    let canary = CampaignPhase::Canary {
        index: 1,
        passed_windows: 0,
    };
    assert_eq!(submit(&mut campaign, 0, auto(3, 1)), Ok(canary));
    assert_eq!(campaign.report().usage.candidate_evaluations, 2);
}

#[test]
fn the_evidence_is_due_when_every_canary_window_has_passed() {
    let mut campaign = campaign(&[2], budget(), config(1, 0, 2));
    submit(&mut campaign, 0, auto(2, 1)).expect("round");
    assert!(!window(&mut campaign, 0));
    assert!(window(&mut campaign, 0));
}

#[test]
fn a_tail_beyond_the_tolerance_or_an_overflow_stops_the_campaign() {
    for (candidate, incumbent, stops) in [
        (1020, 1000, false),
        (1021, 1000, true),
        (u64::MAX, u64::MAX, true),
    ] {
        let mut campaign = campaign(&[2], budget(), config(1, 0, 1));
        submit(&mut campaign, 0, auto(2, 1)).expect("round");
        let due = campaign
            .observe_canary(0, sample(candidate, incumbent), TOLERANCE)
            .expect("window");
        assert_eq!(due.is_none(), stops, "{candidate}");
        let stopped = CampaignPhase::Stopped(StopReason::CanaryTailRegression {
            candidate_p95_us: candidate,
            incumbent_p95_us: incumbent,
        });
        assert_eq!(campaign.phase() == stopped, stops, "{candidate}");
    }
}

#[test]
fn canary_windows_inside_the_cool_down_do_not_count() {
    let mut campaign = campaign(&[2, 3], budget(), config(1, 5, 1));
    submit(&mut campaign, 0, auto(2, 1)).expect("round 2");
    assert_eq!(campaign.cooldown_gate_tick(), None);
    assert!(window(&mut campaign, 2));
    campaign.decided(
        2,
        &answer(PromotionDecision::AutoPromote, true),
        prepared(2),
    );
    assert_eq!(campaign.phase(), evaluating(1, 0));
    assert_eq!(campaign.cooldown_gate_tick(), Some(7));
    submit(&mut campaign, 2, auto(3, 2)).expect("round 3");
    assert!(!window(&mut campaign, 6));
    assert!(window(&mut campaign, 7));
}

#[test]
fn a_promotion_that_says_no_ends_the_campaign() {
    let reason = RejectReason::RePromotionBarred;
    for (decision, phase) in [
        (
            PromotionDecision::OfferManual,
            CampaignPhase::AwaitingOperator { index: 0 },
        ),
        (
            PromotionDecision::Reject(reason),
            CampaignPhase::Stopped(StopReason::ControllerRefused { reason }),
        ),
    ] {
        let mut campaign = campaign(&[2, 3], budget(), config(1, 0, 1));
        submit(&mut campaign, 0, auto(2, 1)).expect("round");
        campaign.decided(0, &answer(decision, false), prepared(1));
        assert_eq!(campaign.phase(), phase);
    }
}

#[test]
fn an_automatic_promotion_that_was_not_applied_does_not_wait_for_an_operator() {
    let mut campaign = campaign(&[2, 3], budget(), config(1, 0, 1));
    submit(&mut campaign, 0, auto(2, 1)).expect("round");
    campaign.decided(
        0,
        &answer(PromotionDecision::AutoPromote, false),
        prepared(1),
    );
    assert_eq!(
        campaign.phase(),
        CampaignPhase::Stopped(StopReason::ControllerRefused {
            reason: RejectReason::MalformedEvidence {
                reason: "an automatic promotion was not applied",
            },
        })
    );
}

#[test]
fn charges_are_enforced_at_the_next_step() {
    let tight = CampaignBudget::new(10, 10, 100, 100).expect("budget");
    for (compute, memory, dimension) in [
        (11, 0, BudgetDimension::ComputeTicks),
        (0, 101, BudgetDimension::MemoryBytes),
    ] {
        let mut campaign = campaign(&[2], tight, config(1, 0, 1));
        campaign.charge(compute, memory).expect("charge");
        assert_eq!(campaign.phase(), evaluating(0, 0));
        assert_eq!(
            submit(&mut campaign, 0, auto(2, 1)),
            Ok(CampaignPhase::Exhausted(dimension))
        );
    }
}

#[test]
fn a_charge_that_overflows_records_nothing() {
    let mut campaign = campaign(&[2], budget(), config(1, 0, 1));
    campaign.charge(1, u64::MAX).expect("charge");
    assert_eq!(
        campaign.charge(1, 1),
        Err(TuningCampaignError::ArithmeticOverflow)
    );
    assert_eq!(campaign.report().usage.compute_ticks, 1);
}

#[test]
fn the_evaluation_budget_allows_exactly_its_maximum() {
    let limited = CampaignBudget::new(2, 100, 1 << 40, 100).expect("budget");
    let mut campaign = campaign(&[2], limited, config(3, 0, 1));
    assert_eq!(submit(&mut campaign, 0, auto(2, 1)), Ok(evaluating(0, 1)));
    assert_eq!(submit(&mut campaign, 0, auto(2, 1)), Ok(evaluating(0, 2)));
    assert_eq!(
        submit(&mut campaign, 0, auto(2, 1)),
        Ok(CampaignPhase::Exhausted(
            BudgetDimension::CandidateEvaluations
        ))
    );
}

#[test]
fn the_wall_budget_counts_from_the_start_of_the_campaign() {
    let limited = CampaignBudget::new(10, 100, 1 << 40, 10).expect("budget");
    let mut campaign = campaign_at(50, &[2], limited, config(1, 0, 1));
    campaign.refresh_budget(60);
    assert_eq!(campaign.phase(), evaluating(0, 0));
    assert_eq!(campaign.report().usage.wall_ticks, 10);
    campaign.refresh_budget(61);
    assert_eq!(
        campaign.phase(),
        CampaignPhase::Exhausted(BudgetDimension::WallTicks)
    );
}

#[test]
fn evidence_for_another_candidate_or_a_stale_incumbent_spends_nothing() {
    let mut campaign = campaign(&[2], budget(), config(1, 0, 1));
    assert_eq!(
        submit(&mut campaign, 0, auto(3, 1)),
        Err(TuningCampaignError::CandidateMismatch {
            expected: prepared(2),
            found: prepared(3)
        })
    );
    assert_eq!(
        submit(&mut campaign, 0, auto(2, 5)),
        Err(TuningCampaignError::IncumbentMismatch {
            active: prepared(1),
            measured_against: prepared(5)
        })
    );
    assert_eq!(campaign.report().usage.candidate_evaluations, 0);
}

#[test]
fn a_step_out_of_its_phase_is_refused() {
    let mut campaign = campaign(&[2], budget(), config(1, 0, 1));
    assert_eq!(
        campaign.observe_canary(0, sample(1, 1), TOLERANCE),
        Err(TuningCampaignError::InvalidPhase {
            phase: "evaluating",
            step: "observe_canary"
        })
    );
    submit(&mut campaign, 0, auto(2, 1)).expect("round");
    assert_eq!(
        submit(&mut campaign, 0, auto(2, 1)),
        Err(TuningCampaignError::InvalidPhase {
            phase: "canary",
            step: "submit_evidence"
        })
    );
}
