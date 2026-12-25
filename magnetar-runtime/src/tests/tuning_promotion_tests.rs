//! Unit tests for `crate::tuning_promotion`.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use crate::kernel_artifact::PreparedKernelGeneration;
use crate::tuning_promotion::*;
use std::collections::BTreeSet;

const PAYLOAD_DIGEST: &str = "sha256:0a1b2c";
const SIGNER: &str = "signer-1";

fn generation(value: u64) -> PreparedKernelGeneration {
    PreparedKernelGeneration::new(value)
}

fn accelerator(architecture: &str) -> DeviceTarget {
    DeviceTarget::Accelerator {
        architecture: architecture.to_owned(),
    }
}

fn target() -> HardwareTarget {
    HardwareTarget::new("cuda", accelerator("sm_86"), 12).expect("target")
}

fn clean_guards() -> GuardSet {
    GuardSet::default()
}

fn set_guard(guards: &mut GuardSet, metric: GuardedMetric, comparison: GuardComparison) {
    match metric {
        GuardedMetric::Ttft => guards.ttft = comparison,
        GuardedMetric::Tpot => guards.tpot = comparison,
        GuardedMetric::P95Latency => guards.p95_latency = comparison,
        GuardedMetric::PeakMemory => guards.peak_memory = comparison,
        GuardedMetric::ErrorRate => guards.error_rate = comparison,
    }
}

/// Evidence for `gain` with a lower bound `ci`, on the current target, that passes
/// every other check: 10 runs each, interleaved, canary passed, no guarded regression,
/// 1 GiB peak in 10 GiB free, and a 100 us p95.
fn evidence(gain: i32, ci: i32) -> AbEvidence {
    AbEvidence {
        evidence_id: "ev-1".to_owned(),
        target: target(),
        workload_id: "qwen-128-token".to_owned(),
        candidate: generation(2),
        incumbent: generation(1),
        interleaved: true,
        candidate_runs: 10,
        incumbent_runs: 10,
        gain_permille: gain,
        gain_lower_bound_permille: ci,
        quality_canary_passed: true,
        guards: clean_guards(),
        candidate_peak_memory_bytes: 1 << 30,
        candidate_p95_latency_us: 100,
        free_device_memory_bytes: 10 << 30,
    }
}

fn decide(evidence: &AbEvidence) -> PromotionDecision {
    decide_promotion(evidence, &target(), &PromotionPolicy::default()).decision
}

fn windows() -> ObservationWindows {
    ObservationWindows::new(10, 20).expect("windows")
}

fn controller() -> TargetPromotionController {
    TargetPromotionController::new(
        target(),
        generation(1),
        PromotionPolicy::default(),
        windows(),
    )
}

// ---------------------------------------------------------------------
// Hardware target identity (serve task 3.1)
// ---------------------------------------------------------------------

#[test]
fn target_identity_rejects_empty_and_ambiguous_identifiers() {
    assert!(matches!(
        HardwareTarget::new("", accelerator("sm_86"), 12),
        Err(TuningPromotionError::InvalidIdentifier {
            field: "provider",
            ..
        })
    ));
    assert!(matches!(
        HardwareTarget::new("cu/da", accelerator("sm_86"), 12),
        Err(TuningPromotionError::InvalidIdentifier {
            field: "provider",
            ..
        })
    ));
    assert!(matches!(
        HardwareTarget::new("cuda", accelerator("sm 86"), 12),
        Err(TuningPromotionError::InvalidIdentifier {
            field: "device architecture",
            ..
        })
    ));
    let bad_model = DeviceTarget::Cpu {
        model: String::new(),
        features: BTreeSet::new(),
    };
    assert!(matches!(
        HardwareTarget::new("cpu", bad_model, 1),
        Err(TuningPromotionError::InvalidIdentifier {
            field: "cpu model",
            ..
        })
    ));
    let comma_feature = DeviceTarget::Cpu {
        model: "zen4".to_owned(),
        features: BTreeSet::from(["avx,512".to_owned()]),
    };
    assert!(matches!(
        HardwareTarget::new("cpu", comma_feature, 1),
        Err(TuningPromotionError::InvalidIdentifier {
            field: "cpu feature",
            ..
        })
    ));
}

#[test]
fn zero_driver_major_is_not_a_target() {
    assert_eq!(
        HardwareTarget::new("cuda", accelerator("sm_86"), 0),
        Err(TuningPromotionError::ZeroDriverMajor)
    );
}

#[test]
fn target_key_separates_provider_architecture_driver_and_features() {
    let base = target();
    let other_arch = HardwareTarget::new("cuda", accelerator("sm_90"), 12).unwrap();
    let other_driver = HardwareTarget::new("cuda", accelerator("sm_86"), 13).unwrap();
    let other_provider = HardwareTarget::new("rocm", accelerator("sm_86"), 12).unwrap();
    let cpu = |features: &[&str]| {
        HardwareTarget::new(
            "cpu",
            DeviceTarget::Cpu {
                model: "zen4".to_owned(),
                features: features.iter().map(|f| (*f).to_owned()).collect(),
            },
            1,
        )
        .unwrap()
    };
    let keys = [
        base.key(),
        other_arch.key(),
        other_driver.key(),
        other_provider.key(),
        cpu(&["avx2"]).key(),
        cpu(&["avx2", "fma"]).key(),
    ];
    let distinct: BTreeSet<_> = keys.iter().collect();
    assert_eq!(distinct.len(), keys.len(), "keys collide: {keys:?}");
    assert_ne!(base, other_arch);
    assert_ne!(base, other_driver);
    assert_ne!(base, other_provider);
}

#[test]
fn feature_insertion_order_does_not_change_cpu_identity() {
    let forward = HardwareTarget::new(
        "cpu",
        DeviceTarget::Cpu {
            model: "zen4".to_owned(),
            features: BTreeSet::from(["avx2".to_owned(), "fma".to_owned()]),
        },
        1,
    )
    .unwrap();
    let backward = HardwareTarget::new(
        "cpu",
        DeviceTarget::Cpu {
            model: "zen4".to_owned(),
            features: ["fma", "avx2"].iter().map(|f| (*f).to_owned()).collect(),
        },
        1,
    )
    .unwrap();
    assert_eq!(forward, backward);
    assert_eq!(forward.key(), backward.key());
    assert_eq!(forward.key(), "cpu/cpu:zen4[avx2,fma]/driver-1");
}

// ---------------------------------------------------------------------
// Policy and windows
// ---------------------------------------------------------------------

#[test]
fn default_policy_is_the_owner_defaults() {
    let policy = PromotionPolicy::default();
    assert_eq!(policy.min_runs_per_generation(), 5);
    assert_eq!(policy.guard_tolerance_permille(), 20);
    assert_eq!(policy.max_peak_memory_bytes(), None);
    assert_eq!(policy.max_p95_latency_us(), None);
}

#[test]
fn policy_cannot_be_loosened_below_the_owner_floors() {
    assert!(matches!(
        PromotionPolicy::new(4, 20, None, None),
        Err(TuningPromotionError::InvalidPolicy { .. })
    ));
    assert!(matches!(
        PromotionPolicy::new(5, 21, None, None),
        Err(TuningPromotionError::InvalidPolicy { .. })
    ));
    // Tightening is allowed: more runs, a smaller tolerance.
    let tighter = PromotionPolicy::new(10, 5, None, None).expect("tighter policy");
    assert_eq!(tighter.min_runs_per_generation(), 10);
    assert_eq!(tighter.guard_tolerance_permille(), 5);
    assert!(PromotionPolicy::new(5, 20, None, None).is_ok());
}

#[test]
fn rollback_window_must_cover_the_observation_window() {
    assert!(matches!(
        ObservationWindows::new(10, 9),
        Err(TuningPromotionError::InvalidWindows { .. })
    ));
    let equal = ObservationWindows::new(10, 10).expect("equal windows");
    assert_eq!(equal.observation_ticks(), 10);
    assert_eq!(equal.rollback_window_ticks(), 10);
}

// ---------------------------------------------------------------------
// Bands (serve task 3.3)
// ---------------------------------------------------------------------

#[test]
fn eleven_percent_significant_gain_promotes_automatically() {
    assert_eq!(decide(&evidence(110, 20)), PromotionDecision::AutoPromote);
}

#[test]
fn twelve_percent_that_is_not_significant_is_refused() {
    assert_eq!(
        decide(&evidence(120, 0)),
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );
    assert_eq!(
        decide(&evidence(120, -5)),
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );
}

#[test]
fn seven_percent_is_offered_for_manual_promotion_only() {
    assert_eq!(decide(&evidence(70, 10)), PromotionDecision::OfferManual);
}

#[test]
fn three_percent_is_refused() {
    assert_eq!(
        decide(&evidence(30, 5)),
        PromotionDecision::Reject(RejectReason::GainBelowManualOffer { gain_permille: 30 })
    );
}

#[test]
fn band_boundaries_are_exact() {
    // Exactly 10 percent promotes; 9.9 percent is only offered.
    assert_eq!(decide(&evidence(100, 1)), PromotionDecision::AutoPromote);
    assert_eq!(decide(&evidence(99, 1)), PromotionDecision::OfferManual);
    // Exactly 5 percent is offered; 4.9 percent is refused.
    assert_eq!(decide(&evidence(50, 1)), PromotionDecision::OfferManual);
    assert_eq!(
        decide(&evidence(49, 1)),
        PromotionDecision::Reject(RejectReason::GainBelowManualOffer { gain_permille: 49 })
    );
}

#[test]
fn significance_needs_a_lower_bound_strictly_above_zero() {
    assert_eq!(
        decide(&evidence(100, 0)),
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );
    assert_eq!(decide(&evidence(100, 1)), PromotionDecision::AutoPromote);
}

#[test]
fn quality_canary_failure_rejects_whatever_the_gain() {
    let mut failing = evidence(500, 200);
    failing.quality_canary_passed = false;
    assert_eq!(
        decide(&failing),
        PromotionDecision::Reject(RejectReason::QualityCanaryFailed)
    );
}

#[test]
fn twelve_percent_with_a_significant_memory_regression_is_refused() {
    let mut regressed = evidence(120, 40);
    set_guard(
        &mut regressed.guards,
        GuardedMetric::PeakMemory,
        GuardComparison {
            regression_permille: 80,
            significant: true,
        },
    );
    assert_eq!(
        decide(&regressed),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::PeakMemory,
            regression_permille: 80,
            tolerance_permille: 20,
        })
    );
}

#[test]
fn insignificant_regression_does_not_block_promotion() {
    let mut noisy = evidence(120, 40);
    set_guard(
        &mut noisy.guards,
        GuardedMetric::Tpot,
        GuardComparison {
            regression_permille: 80,
            significant: false,
        },
    );
    assert_eq!(decide(&noisy), PromotionDecision::AutoPromote);
}

#[test]
fn guard_tolerance_boundary_is_exact() {
    let regressed_by = |permille: i32| {
        let mut e = evidence(120, 40);
        set_guard(
            &mut e.guards,
            GuardedMetric::P95Latency,
            GuardComparison {
                regression_permille: permille,
                significant: true,
            },
        );
        e
    };
    // A regression of exactly the 2 percent tolerance is allowed.
    assert_eq!(decide(&regressed_by(20)), PromotionDecision::AutoPromote);
    assert_eq!(
        decide(&regressed_by(21)),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::P95Latency,
            regression_permille: 21,
            tolerance_permille: 20,
        })
    );
}

#[test]
fn each_guarded_metric_blocks_a_significant_regression() {
    for metric in GuardedMetric::ALL {
        let mut e = evidence(120, 40);
        set_guard(
            &mut e.guards,
            metric,
            GuardComparison {
                regression_permille: 50,
                significant: true,
            },
        );
        assert_eq!(
            decide(&e),
            PromotionDecision::Reject(RejectReason::GuardedRegression {
                metric,
                regression_permille: 50,
                tolerance_permille: 20,
            }),
            "guard {metric:?} did not block"
        );
    }
}

#[test]
fn a_tighter_policy_tolerance_blocks_what_the_default_allows() {
    let mut e = evidence(120, 40);
    set_guard(
        &mut e.guards,
        GuardedMetric::Ttft,
        GuardComparison {
            regression_permille: 10,
            significant: true,
        },
    );
    assert_eq!(decide(&e), PromotionDecision::AutoPromote);
    let tight = PromotionPolicy::new(5, 5, None, None).unwrap();
    assert!(matches!(
        decide_promotion(&e, &target(), &tight).decision,
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::Ttft,
            ..
        })
    ));
}

#[test]
fn evidence_for_another_target_never_promotes_here() {
    let other_architecture = HardwareTarget::new("cuda", accelerator("sm_90"), 12).unwrap();
    let other_driver = HardwareTarget::new("cuda", accelerator("sm_86"), 13).unwrap();
    for foreign in [other_architecture, other_driver] {
        let mut e = evidence(500, 200);
        e.target = foreign;
        assert_eq!(
            decide(&e),
            PromotionDecision::Reject(RejectReason::TargetMismatch)
        );
    }
}

#[test]
fn peak_memory_budget_boundary_is_exact() {
    let budgeted = |bytes: u64| {
        let mut e = evidence(120, 40);
        e.candidate_peak_memory_bytes = bytes;
        e
    };
    let policy = PromotionPolicy::new(5, 20, Some(1 << 30), None).unwrap();
    assert_eq!(
        decide_promotion(&budgeted(1 << 30), &target(), &policy).decision,
        PromotionDecision::AutoPromote
    );
    assert_eq!(
        decide_promotion(&budgeted((1 << 30) + 1), &target(), &policy).decision,
        PromotionDecision::Reject(RejectReason::PeakMemoryOverBudget {
            bytes: (1 << 30) + 1,
            budget_bytes: 1 << 30,
        })
    );
}

#[test]
fn tail_latency_budget_boundary_is_exact() {
    let policy = PromotionPolicy::new(5, 20, None, Some(200)).unwrap();
    let mut at = evidence(120, 40);
    at.candidate_p95_latency_us = 200;
    assert_eq!(
        decide_promotion(&at, &target(), &policy).decision,
        PromotionDecision::AutoPromote
    );
    let mut over = evidence(120, 40);
    over.candidate_p95_latency_us = 201;
    assert_eq!(
        decide_promotion(&over, &target(), &policy).decision,
        PromotionDecision::Reject(RejectReason::TailLatencyOverBudget {
            p95_us: 201,
            budget_us: 200,
        })
    );
}

#[test]
fn free_memory_rule_is_exactly_ninety_percent() {
    // 900 of 1000 free bytes is exactly 90 percent: it fits.
    assert!(fits_free_memory_budget(900, 1000));
    assert!(!fits_free_memory_budget(901, 1000));
    assert!(fits_free_memory_budget(0, 0));
    // An overflowing comparison fails closed.
    assert!(!fits_free_memory_budget(u64::MAX, u64::MAX));

    let mut fits = evidence(120, 40);
    fits.candidate_peak_memory_bytes = 900;
    fits.free_device_memory_bytes = 1000;
    assert_eq!(decide(&fits), PromotionDecision::AutoPromote);

    let mut too_big = fits.clone();
    too_big.candidate_peak_memory_bytes = 901;
    assert_eq!(
        decide(&too_big),
        PromotionDecision::Reject(RejectReason::FreeMemoryBudgetExceeded {
            bytes: 901,
            free_bytes: 1000,
        })
    );
}

#[test]
fn fewer_than_the_minimum_runs_are_refused_on_either_side() {
    let mut five = evidence(120, 40);
    five.candidate_runs = 5;
    five.incumbent_runs = 5;
    assert_eq!(decide(&five), PromotionDecision::AutoPromote);

    let mut four = evidence(120, 40);
    four.incumbent_runs = 4;
    assert_eq!(
        decide(&four),
        PromotionDecision::Reject(RejectReason::InsufficientRuns {
            required: 5,
            found: 4,
        })
    );
}

#[test]
fn a_tighter_minimum_run_count_is_enforced() {
    let policy = PromotionPolicy::new(10, 20, None, None).unwrap();
    let mut e = evidence(120, 40);
    e.candidate_runs = 9;
    assert_eq!(
        decide_promotion(&e, &target(), &policy).decision,
        PromotionDecision::Reject(RejectReason::InsufficientRuns {
            required: 10,
            found: 9,
        })
    );
}

#[test]
fn unpaired_measurements_are_refused() {
    let mut e = evidence(120, 40);
    e.interleaved = false;
    assert_eq!(
        decide(&e),
        PromotionDecision::Reject(RejectReason::NotInterleaved)
    );
}

#[test]
fn malformed_evidence_is_refused_with_its_reason() {
    let mut bound_above_gain = evidence(120, 40);
    bound_above_gain.gain_lower_bound_permille = 121;
    assert!(matches!(
        decide(&bound_above_gain),
        PromotionDecision::Reject(RejectReason::MalformedEvidence { .. })
    ));

    let mut same_generation = evidence(120, 40);
    same_generation.incumbent = same_generation.candidate;
    assert!(matches!(
        decide(&same_generation),
        PromotionDecision::Reject(RejectReason::MalformedEvidence { .. })
    ));

    let mut empty_id = evidence(120, 40);
    empty_id.evidence_id = String::new();
    assert!(matches!(
        decide(&empty_id),
        PromotionDecision::Reject(RejectReason::MalformedEvidence { .. })
    ));
}

#[test]
fn every_decision_is_recorded_with_the_evidence_it_was_made_on() {
    let e = evidence(70, 10);
    let record = decide_promotion(&e, &target(), &PromotionPolicy::default());
    assert_eq!(record.evidence, e);
    assert_eq!(record.decision, PromotionDecision::OfferManual);
    assert!(!record.promoted, "a decision alone does not promote");
}

// ---------------------------------------------------------------------
// Controller: promotion, observation, rollback and the re-promotion bar
// (serve task 3.4)
// ---------------------------------------------------------------------

#[test]
fn automatic_promotion_makes_the_candidate_active_and_keeps_the_previous_one() {
    let mut c = controller();
    assert_eq!(c.active(), generation(1));
    let decision = c.submit(evidence(120, 40), false);
    assert_eq!(decision, PromotionDecision::AutoPromote);
    assert_eq!(c.active(), generation(2));
    assert_eq!(c.decisions().len(), 1);
    assert!(c.decisions()[0].promoted);
}

#[test]
fn manual_offer_is_applied_only_with_operator_approval() {
    let mut without = controller();
    assert_eq!(
        without.submit(evidence(70, 10), false),
        PromotionDecision::OfferManual
    );
    assert_eq!(without.active(), generation(1));
    assert!(!without.decisions()[0].promoted);

    let mut with = controller();
    assert_eq!(
        with.submit(evidence(70, 10), true),
        PromotionDecision::OfferManual
    );
    assert_eq!(with.active(), generation(2));
    assert!(with.decisions()[0].promoted);
}

#[test]
fn a_rejected_candidate_never_changes_the_active_generation() {
    let mut c = controller();
    let mut bad = evidence(500, 200);
    bad.quality_canary_passed = false;
    assert_eq!(
        c.submit(bad, true),
        PromotionDecision::Reject(RejectReason::QualityCanaryFailed)
    );
    assert_eq!(c.active(), generation(1));
}

#[test]
fn evidence_for_another_target_never_promotes_through_the_controller() {
    let mut c = controller();
    let mut foreign = evidence(500, 200);
    foreign.target = HardwareTarget::new("cuda", accelerator("sm_90"), 12).unwrap();
    assert_eq!(
        c.submit(foreign, true),
        PromotionDecision::Reject(RejectReason::TargetMismatch)
    );
    assert_eq!(c.active(), generation(1));
}

#[test]
fn a_regression_inside_the_observation_window_rolls_back_with_its_reason() {
    let mut c = controller();
    c.submit(evidence(120, 40), false);
    c.advance(3).unwrap();
    let mut guards = clean_guards();
    set_guard(
        &mut guards,
        GuardedMetric::Tpot,
        GuardComparison {
            regression_permille: 30,
            significant: true,
        },
    );
    let outcome = c
        .observe(&GuardObservation {
            correctness_passed: true,
            guards,
        })
        .unwrap();
    let expected = RollbackRecord {
        from: generation(2),
        to: generation(1),
        tick: 3,
        reason: RollbackReason::GuardedRegression {
            metric: GuardedMetric::Tpot,
            regression_permille: 30,
        },
        evidence_id: "ev-1".to_owned(),
    };
    assert_eq!(outcome, ObservationOutcome::RolledBack(expected.clone()));
    assert_eq!(c.active(), generation(1));
    assert!(c.is_barred(generation(2)));
    assert_eq!(c.rollbacks(), &[expected]);
}

#[test]
fn the_observation_window_boundary_is_exact() {
    // Windows: observe for 10 ticks after the promotion at tick 0.
    let bad = GuardObservation {
        correctness_passed: false,
        guards: clean_guards(),
    };

    let mut at_end = controller();
    at_end.submit(evidence(120, 40), false);
    at_end.advance(10).unwrap();
    assert!(matches!(
        at_end.observe(&bad).unwrap(),
        ObservationOutcome::RolledBack(_)
    ));

    let mut after_end = controller();
    after_end.submit(evidence(120, 40), false);
    after_end.advance(11).unwrap();
    assert_eq!(
        after_end.observe(&bad).unwrap(),
        ObservationOutcome::Closed {
            regression: Some(RollbackReason::CorrectnessFailure),
        }
    );
    assert_eq!(
        after_end.active(),
        generation(2),
        "a closed window changes nothing"
    );
    assert!(after_end.rollbacks().is_empty());
}

#[test]
fn a_correctness_failure_rolls_back() {
    let mut c = controller();
    c.submit(evidence(120, 40), false);
    let outcome = c
        .observe(&GuardObservation {
            correctness_passed: false,
            guards: clean_guards(),
        })
        .unwrap();
    assert!(matches!(
        outcome,
        ObservationOutcome::RolledBack(RollbackRecord {
            reason: RollbackReason::CorrectnessFailure,
            ..
        })
    ));
    assert_eq!(c.active(), generation(1));
}

#[test]
fn a_healthy_observation_and_no_promotion_change_nothing() {
    let mut c = controller();
    let healthy = GuardObservation {
        correctness_passed: true,
        guards: clean_guards(),
    };
    assert_eq!(
        c.observe(&healthy).unwrap(),
        ObservationOutcome::NotObserving
    );
    c.submit(evidence(120, 40), false);
    assert_eq!(c.observe(&healthy).unwrap(), ObservationOutcome::Healthy);
    assert_eq!(c.active(), generation(2));
    assert!(c.rollbacks().is_empty());
}

#[test]
fn a_rolled_back_generation_is_not_repromoted_with_the_same_evidence() {
    let mut c = controller();
    c.submit(evidence(120, 40), false);
    c.request_rollback().unwrap();
    assert!(c.is_barred(generation(2)));

    // The same evidence id is not new evidence, so the bar holds even for a strong gain.
    assert_eq!(
        c.submit(evidence(300, 100), true),
        PromotionDecision::Reject(RejectReason::RePromotionBarred)
    );
    assert_eq!(c.active(), generation(1));
}

#[test]
fn new_evidence_clears_the_bar_on_re_promotion() {
    let mut c = controller();
    c.submit(evidence(120, 40), false);
    c.request_rollback().unwrap();

    let mut fresh = evidence(120, 40);
    fresh.evidence_id = "ev-2".to_owned();
    assert_eq!(c.submit(fresh, false), PromotionDecision::AutoPromote);
    assert_eq!(c.active(), generation(2));
    assert!(!c.is_barred(generation(2)));
}

#[test]
fn a_bar_does_not_stop_a_different_generation() {
    let mut c = controller();
    c.submit(evidence(120, 40), false);
    c.request_rollback().unwrap();

    let mut other = evidence(120, 40);
    other.candidate = generation(3);
    other.evidence_id = "ev-other".to_owned();
    assert_eq!(c.submit(other, false), PromotionDecision::AutoPromote);
    assert_eq!(c.active(), generation(3));
}

#[test]
fn request_rollback_is_refused_after_the_rollback_window() {
    let mut c = TargetPromotionController::new(
        target(),
        generation(1),
        PromotionPolicy::default(),
        ObservationWindows::new(2, 4).unwrap(),
    );
    c.submit(evidence(120, 40), false);
    c.advance(5).unwrap();
    assert_eq!(
        c.request_rollback(),
        Err(TuningPromotionError::RollbackWindowExpired {
            tick: 5,
            deadline: 4,
        })
    );
    assert_eq!(c.active(), generation(2));
}

#[test]
fn request_rollback_after_the_observation_window_but_inside_the_rollback_window_succeeds() {
    let mut c = TargetPromotionController::new(
        target(),
        generation(1),
        PromotionPolicy::default(),
        ObservationWindows::new(2, 4).unwrap(),
    );
    c.submit(evidence(120, 40), false);
    c.advance(3).unwrap();
    let record = c.request_rollback().expect("inside the rollback window");
    assert_eq!(record.reason, RollbackReason::OperatorRequest);
    assert_eq!(c.active(), generation(1));
}

#[test]
fn rollback_without_a_promotion_is_refused() {
    let mut c = controller();
    assert_eq!(
        c.request_rollback(),
        Err(TuningPromotionError::NothingToRollBack)
    );
}

#[test]
fn tick_arithmetic_is_checked() {
    let mut c = controller();
    assert_eq!(c.advance(u64::MAX), Ok(u64::MAX));
    assert_eq!(c.advance(1), Err(TuningPromotionError::ArithmeticOverflow));
    assert_eq!(c.now_tick(), u64::MAX);
}

#[test]
fn an_observation_window_that_cannot_end_in_range_is_an_error() {
    let mut c = controller();
    c.advance(u64::MAX - 1).unwrap();
    c.submit(evidence(120, 40), false);
    let healthy = GuardObservation {
        correctness_passed: true,
        guards: clean_guards(),
    };
    assert_eq!(
        c.observe(&healthy),
        Err(TuningPromotionError::ArithmeticOverflow)
    );
}

// ---------------------------------------------------------------------
// Admission of an external recommendation (autotuning tasks 3.1 and 3.3)
// ---------------------------------------------------------------------

struct Accepting(bool);

impl DetachedSignatureCheck for Accepting {
    fn verifies(&self, _signer_key_id: &str, _signed_digest: &str) -> bool {
        self.0
    }
}

struct Fixture {
    target: HardwareTarget,
    trusted: BTreeSet<String>,
    revoked_signers: BTreeSet<String>,
    revoked_recommendations: BTreeSet<String>,
    current: PreparedKernelGeneration,
}

impl Fixture {
    fn new() -> Self {
        Self {
            target: target(),
            trusted: BTreeSet::from([SIGNER.to_owned()]),
            revoked_signers: BTreeSet::new(),
            revoked_recommendations: BTreeSet::new(),
            current: generation(2),
        }
    }

    fn context<'a>(&'a self, check: &'a dyn DetachedSignatureCheck) -> AdmissionContext<'a> {
        AdmissionContext {
            current_target: &self.target,
            current_generation: self.current,
            trusted_signers: &self.trusted,
            revoked_signers: &self.revoked_signers,
            revoked_recommendations: &self.revoked_recommendations,
            signature_check: check,
        }
    }

    /// A recommendation whose payload digest is the digest of its own fields,
    /// signed over that digest.
    fn recommendation(&self) -> ExternalRecommendation {
        let mut rec = ExternalRecommendation {
            recommendation_id: "rec-1".to_owned(),
            target: self.target.clone(),
            generation: generation(3),
            based_on_generation: self.current,
            payload_digest: PAYLOAD_DIGEST.to_owned(),
            signature: None,
            requested_privileges: BTreeSet::new(),
        };
        let digest = rec.canonical_digest();
        rec.payload_digest = digest.clone();
        rec.signature = Some(DetachedSignature {
            signer_key_id: SIGNER.to_owned(),
            signed_digest: digest,
        });
        rec
    }
}

fn rejection(outcome: AdmissionOutcome) -> (AdmissionRejection, PreparedKernelGeneration) {
    match outcome {
        AdmissionOutcome::Rejected { reason, continuing } => (reason, continuing),
        AdmissionOutcome::Accepted { .. } => panic!("expected a rejection, got {outcome:?}"),
    }
}

#[test]
fn a_signed_current_compatible_recommendation_without_privileges_is_accepted() {
    let f = Fixture::new();
    let check = Accepting(true);
    let outcome = admit_recommendation(&f.recommendation(), &f.context(&check));
    assert_eq!(
        outcome,
        AdmissionOutcome::Accepted {
            recommendation_id: "rec-1".to_owned(),
            generation: generation(3),
        }
    );
}

#[test]
fn an_unsigned_recommendation_is_rejected_and_the_pinned_generation_continues() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.signature = None;
    let (reason, continuing) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(reason, AdmissionRejection::Unsigned);
    assert_eq!(continuing, generation(2));
}

#[test]
fn a_signature_by_an_untrusted_signer_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.signature = Some(DetachedSignature {
        signer_key_id: "stranger".to_owned(),
        signed_digest: PAYLOAD_DIGEST.to_owned(),
    });
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(reason, AdmissionRejection::SignerUntrusted);
}

#[test]
fn a_signature_over_another_digest_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.signature = Some(DetachedSignature {
        signer_key_id: SIGNER.to_owned(),
        signed_digest: "sha256:ffff".to_owned(),
    });
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(reason, AdmissionRejection::SignedDigestMismatch);
}

#[test]
fn a_signature_that_does_not_verify_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(false);
    let (reason, _) = rejection(admit_recommendation(
        &f.recommendation(),
        &f.context(&check),
    ));
    assert_eq!(reason, AdmissionRejection::SignatureNotVerified);
}

#[test]
fn a_revoked_signer_or_a_revoked_recommendation_is_rejected() {
    let check = Accepting(true);

    let mut signer_revoked = Fixture::new();
    signer_revoked.revoked_signers.insert(SIGNER.to_owned());
    let (reason, _) = rejection(admit_recommendation(
        &signer_revoked.recommendation(),
        &signer_revoked.context(&check),
    ));
    assert_eq!(reason, AdmissionRejection::SignerRevoked);

    let mut rec_revoked = Fixture::new();
    rec_revoked
        .revoked_recommendations
        .insert("rec-1".to_owned());
    let (reason, continuing) = rejection(admit_recommendation(
        &rec_revoked.recommendation(),
        &rec_revoked.context(&check),
    ));
    assert_eq!(reason, AdmissionRejection::RecommendationRevoked);
    assert_eq!(continuing, generation(2));
}

#[test]
fn a_recommendation_based_on_an_older_generation_is_stale() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.based_on_generation = generation(1);
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(
        reason,
        AdmissionRejection::Stale {
            based_on: generation(1),
            current: generation(2),
        }
    );
}

#[test]
fn a_recommendation_based_on_the_current_generation_is_not_stale() {
    let f = Fixture::new();
    let check = Accepting(true);
    let rec = f.recommendation();
    assert!(matches!(
        admit_recommendation(&rec, &f.context(&check)),
        AdmissionOutcome::Accepted { .. }
    ));
}

#[test]
fn a_recommendation_based_on_a_future_generation_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.based_on_generation = generation(9);
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(
        reason,
        AdmissionRejection::BasedOnFutureGeneration {
            based_on: generation(9),
            current: generation(2),
        }
    );
}

#[test]
fn a_recommendation_for_another_hardware_target_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.target = HardwareTarget::new("cuda", accelerator("sm_90"), 12).unwrap();
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(reason, AdmissionRejection::TargetMismatch);
}

#[test]
fn a_recommendation_that_requests_an_execution_privilege_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.requested_privileges = BTreeSet::from(["execute-kernel".to_owned()]);
    let (reason, continuing) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(
        reason,
        AdmissionRejection::ExecutionPrivilegeRequested {
            privilege: "execute-kernel".to_owned(),
        }
    );
    assert_eq!(continuing, generation(2));
}

#[test]
fn a_recommendation_with_a_malformed_payload_digest_is_rejected() {
    let f = Fixture::new();
    let check = Accepting(true);
    let mut rec = f.recommendation();
    rec.payload_digest = String::new();
    rec.signature = Some(DetachedSignature {
        signer_key_id: SIGNER.to_owned(),
        signed_digest: String::new(),
    });
    let (reason, _) = rejection(admit_recommendation(&rec, &f.context(&check)));
    assert_eq!(
        reason,
        AdmissionRejection::Malformed {
            field: "payload digest",
        }
    );
}

#[test]
fn evidence_measured_against_another_generation_is_refused() {
    let mut c = controller();
    // Generation 2 is promoted over generation 1.
    assert_eq!(
        c.submit(evidence(120, 40), false),
        PromotionDecision::AutoPromote
    );
    assert_eq!(c.active(), generation(2));

    // Generation 3 measured against generation 1 says nothing about the gain
    // over generation 2, which is the one serving.
    let mut stale = evidence(120, 40);
    stale.evidence_id = "ev-2".to_owned();
    stale.candidate = generation(3);
    stale.incumbent = generation(1);
    assert_eq!(
        c.submit(stale, true),
        PromotionDecision::Reject(RejectReason::IncumbentMismatch {
            active: generation(2),
            measured_against: generation(1),
        })
    );
    assert_eq!(c.active(), generation(2), "the active generation is kept");

    // The same candidate measured against the active generation promotes.
    let mut current = evidence(120, 40);
    current.evidence_id = "ev-3".to_owned();
    current.candidate = generation(3);
    current.incumbent = generation(2);
    assert_eq!(c.submit(current, false), PromotionDecision::AutoPromote);
    assert_eq!(c.active(), generation(3));
}

// A signature is trusted only over the digest of the fields admission acts on.

#[test]
fn a_digest_that_does_not_hash_the_fields_is_rejected_whatever_the_signature_says() {
    let f = Fixture::new();
    let check = Accepting(true);

    // A genuine signed digest for one recommendation, reattached to another.
    let genuine = f.recommendation();
    let mut generation_swapped = genuine.clone();
    generation_swapped.generation = generation(9);
    let mut id_swapped = genuine.clone();
    id_swapped.recommendation_id = "rec-2".to_owned();

    for forged in [generation_swapped, id_swapped] {
        let (reason, continuing) = rejection(admit_recommendation(&forged, &f.context(&check)));
        assert_eq!(reason, AdmissionRejection::PayloadDigestMismatch);
        assert_eq!(continuing, generation(2), "the pinned generation continues");
    }
}

#[test]
fn the_canonical_digest_follows_every_field_and_has_the_documented_shape() {
    let f = Fixture::new();
    let base = f.recommendation();
    let digest = base.canonical_digest();
    let hex = digest.strip_prefix("sha256:").expect("sha256 prefix");
    assert_eq!(hex.len(), 64);
    assert!(
        hex.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    );
    assert_eq!(digest, base.clone().canonical_digest(), "deterministic");

    let mut changed = Vec::new();
    let mut with_id = base.clone();
    with_id.recommendation_id = "rec-2".to_owned();
    changed.push(with_id);
    let mut with_generation = base.clone();
    with_generation.generation = generation(4);
    changed.push(with_generation);
    let mut with_base = base.clone();
    with_base.based_on_generation = generation(7);
    changed.push(with_base);
    let mut with_privilege = base.clone();
    with_privilege
        .requested_privileges
        .insert("exec".to_owned());
    changed.push(with_privilege);
    let mut with_target = base.clone();
    with_target.target =
        HardwareTarget::new("other-provider", accelerator("sm_90"), 550).expect("target");
    changed.push(with_target);
    for other in changed {
        assert_ne!(other.canonical_digest(), digest, "{other:?}");
    }
}

#[test]
fn the_canonical_encoding_is_unambiguous_across_adjacent_privileges() {
    // Two privilege sets whose sorted members concatenate to the same bytes
    // ("abc") must not share a digest: only the length prefixes tell them apart.
    let f = Fixture::new();
    let mut left = f.recommendation();
    left.requested_privileges = BTreeSet::from(["a".to_owned(), "bc".to_owned()]);
    let mut right = f.recommendation();
    right.requested_privileges = BTreeSet::from(["ab".to_owned(), "c".to_owned()]);
    assert_ne!(left.canonical_digest(), right.canonical_digest());
}

#[test]
fn a_target_takes_a_provider_by_its_full_name() {
    let named = |name| HardwareTarget::new(name, accelerator("sm_86"), 12);
    assert_eq!(
        named("magnetar:provider/cuda:1")
            .expect("target")
            .provider(),
        "magnetar:provider/cuda:1"
    );
    assert!(named("magnetar:provider/cu/da").is_err());
    assert!(named("magnetar:provider/").is_err());
}

#[test]
fn a_generation_put_in_force_elsewhere_ends_the_promotion() {
    let mut controller = controller();
    controller.submit(evidence(110, 80), false);
    assert_eq!(controller.active(), generation(2));

    // The one already active changes nothing.
    controller.continue_from(generation(2));
    assert!(controller.clone().request_rollback().is_ok());

    controller.continue_from(generation(3));
    assert_eq!(controller.active(), generation(3));
    let observation = GuardObservation {
        correctness_passed: false,
        guards: clean_guards(),
    };
    assert_eq!(
        controller.observe(&observation),
        Ok(ObservationOutcome::NotObserving)
    );
    assert_eq!(
        controller.request_rollback(),
        Err(TuningPromotionError::NothingToRollBack)
    );
    assert_eq!(controller.decisions().len(), 1);
}
