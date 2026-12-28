//! Unit tests for `crate::ab_comparison`.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use crate::ab_comparison::*;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::tuning_promotion::*;

fn target() -> HardwareTarget {
    HardwareTarget::new(
        "magnetar:provider/cuda",
        DeviceTarget::Accelerator {
            architecture: "sm_86".to_owned(),
        },
        12,
    )
    .expect("target")
}

fn spec() -> AbSpec {
    AbSpec {
        evidence_id: "ab-1".to_owned(),
        workload_id: "qwen-128-token".to_owned(),
        target: target(),
        candidate: PreparedKernelGeneration::new(2),
        incumbent: PreparedKernelGeneration::new(1),
        free_device_memory_bytes: 10 << 30,
        loaded_memory_bytes: 0,
    }
}

fn bootstrap(seed: u64) -> Bootstrap {
    Bootstrap {
        resamples: 2_000,
        seed,
    }
}

fn policy() -> PromotionPolicy {
    PromotionPolicy::default()
        .with_qualified_workloads(["qwen-128-token"])
        .expect("policy")
}

/// Deterministic noise in [-1, 1], centred on zero.
fn wobble(k: usize) -> f64 {
    ((k * 37) % 21) as f64 / 10.0 - 1.0
}

/// One run with constant TTFT, TPOT and p95, so a test changes one metric.
fn run(arm: Arm, primary_latency_us: f64) -> RunSample {
    RunSample {
        arm,
        primary_latency_us,
        ttft_us: 50.0,
        tpot_us: 10.0,
        p95_latency_us: 120.0,
        peak_memory_bytes: 1 << 30,
        errors: 0,
        requests: 100,
        correct: true,
    }
}

/// `pairs` incumbent runs, each followed by a candidate run. Primary latency
/// is `base * (1 + spread * wobble(k))`. The candidate's noise index is shifted
/// by `shift`, so `shift == 0` with equal bases gives identical arms.
fn interleaved(
    pairs: usize,
    incumbent: f64,
    candidate: f64,
    spread: f64,
    shift: usize,
) -> Vec<RunSample> {
    (0..pairs)
        .flat_map(|i| {
            [
                run(Arm::Incumbent, incumbent * (1.0 + spread * wobble(i))),
                run(
                    Arm::Candidate,
                    candidate * (1.0 + spread * wobble(i + shift)),
                ),
            ]
        })
        .collect()
}

fn candidates(runs: &mut [RunSample], mut change: impl FnMut(&mut RunSample)) {
    for run in runs.iter_mut().filter(|run| run.arm == Arm::Candidate) {
        change(run);
    }
}

fn compare(runs: &[RunSample]) -> AbComparison {
    compare_interleaved(&spec(), runs, &policy(), bootstrap(7)).expect("comparison")
}

fn decision(comparison: &AbComparison) -> PromotionDecision {
    decide_promotion(&comparison.evidence, &target(), &policy()).decision
}

// ---------------------------------------------------------------------
// Bootstrap interval properties
// ---------------------------------------------------------------------

#[test]
fn identical_distributions_give_an_interval_containing_zero() {
    for seed in [1, 2, 3] {
        let runs = interleaved(10, 1000.0, 1000.0, 0.05, 0);
        let result =
            compare_interleaved(&spec(), &runs, &policy(), bootstrap(seed)).expect("comparison");
        let evidence = &result.evidence;
        assert_eq!(evidence.gain_permille, 0);
        assert!(evidence.gain_lower_bound_permille < 0, "seed {seed}");
        assert!(result.gain_upper_bound_permille > 0, "seed {seed}");
        assert_eq!(
            decision(&result),
            PromotionDecision::Reject(RejectReason::NotSignificant)
        );
    }
}

#[test]
fn clear_twenty_percent_gain_has_a_lower_bound_near_200() {
    let runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    let result = compare(&runs);
    let evidence = &result.evidence;
    // Pinned on seed 7 with 2000 resamples: the point gain is 200 and the
    // interval is [195, 205] permille.
    assert_eq!(evidence.gain_permille, 200);
    assert_eq!(evidence.gain_lower_bound_permille, 195);
    assert_eq!(result.gain_upper_bound_permille, 205);
    assert!(evidence.gain_lower_bound_permille > 0);
}

#[test]
fn clear_gain_is_auto_promoted_when_the_guards_are_clean() {
    let result = compare(&interleaved(10, 1000.0, 800.0, 0.01, 0));
    assert_eq!(decision(&result), PromotionDecision::AutoPromote);
}

#[test]
fn same_seed_gives_identical_output() {
    let runs = interleaved(10, 1000.0, 900.0, 0.05, 3);
    let first = compare_interleaved(&spec(), &runs, &policy(), bootstrap(42)).expect("first");
    let second = compare_interleaved(&spec(), &runs, &policy(), bootstrap(42)).expect("second");
    assert_eq!(first, second);
}

#[test]
fn seed_and_resample_count_are_recorded() {
    let runs = interleaved(10, 1000.0, 900.0, 0.05, 3);
    let bounds = Bootstrap {
        resamples: 1_500,
        seed: 99,
    };
    let result = compare_interleaved(&spec(), &runs, &policy(), bounds).expect("comparison");
    assert_eq!(result.seed, 99);
    assert_eq!(result.resamples, 1_500);
}

#[test]
fn different_seeds_give_valid_bounds_that_may_differ_slightly() {
    let runs = interleaved(10, 1000.0, 900.0, 0.05, 3);
    let results: Vec<AbComparison> = [1_u64, 2, 3]
        .into_iter()
        .map(|seed| {
            compare_interleaved(&spec(), &runs, &policy(), bootstrap(seed)).expect("comparison")
        })
        .collect();
    for result in &results {
        let evidence = &result.evidence;
        assert!(evidence.gain_lower_bound_permille <= evidence.gain_permille);
        assert!(result.gain_upper_bound_permille >= evidence.gain_permille);
        assert!(evidence.gain_lower_bound_permille <= result.gain_upper_bound_permille);
    }
    let lowers: Vec<i32> = results
        .iter()
        .map(|result| result.evidence.gain_lower_bound_permille)
        .collect();
    let spread = lowers.iter().max().expect("max") - lowers.iter().min().expect("min");
    assert!(spread <= 15, "lower bounds {lowers:?}");
    let distinct = results.windows(2).any(|pair| {
        pair[0].gain_upper_bound_permille != pair[1].gain_upper_bound_permille
            || pair[0].evidence.gain_lower_bound_permille
                != pair[1].evidence.gain_lower_bound_permille
    });
    assert!(distinct, "the seed has no effect on the bounds");
}

#[test]
fn wider_noise_widens_the_interval() {
    let narrow = compare(&interleaved(10, 1000.0, 800.0, 0.01, 0));
    let wide = compare(&interleaved(10, 1000.0, 800.0, 0.20, 0));
    let narrow_width = narrow.gain_upper_bound_permille - narrow.evidence.gain_lower_bound_permille;
    let wide_width = wide.gain_upper_bound_permille - wide.evidence.gain_lower_bound_permille;
    assert!(
        wide_width > narrow_width,
        "wide {wide_width} narrow {narrow_width}"
    );
}

#[test]
fn zero_spread_gives_a_degenerate_interval_at_the_point() {
    let result = compare(&interleaved(10, 1000.0, 800.0, 0.0, 0));
    assert_eq!(result.evidence.gain_permille, 200);
    assert_eq!(result.evidence.gain_lower_bound_permille, 200);
    assert_eq!(result.gain_upper_bound_permille, 200);
}

#[test]
fn a_degenerate_resample_counts_as_the_least_favourable_value() {
    // Four zero incumbent runs and one 1000 us run: most resamples draw only
    // zeros, a zero denominator, which must pull the lower bound to the floor.
    let mut runs = interleaved(5, 0.0, 800.0, 0.0, 0);
    let mut seen = 0;
    for run in runs.iter_mut().filter(|run| run.arm == Arm::Incumbent) {
        seen += 1;
        if seen == 5 {
            run.primary_latency_us = 1000.0;
        }
    }
    let result = compare(&runs);
    assert_eq!(result.evidence.gain_lower_bound_permille, i32::MIN);
    assert_eq!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );
}

#[test]
fn rounding_is_down_for_a_gain_and_up_for_a_regression() {
    let mut runs = interleaved(5, 1000.0, 1000.0, 0.0, 0);
    // The candidate's last run is 1 us slower: a gain of -0.2 permille.
    let last = runs.len() - 1;
    runs[last].primary_latency_us = 1001.0;
    // Its TTFT is 0.01 us higher on one run: a regression of 0.04 permille.
    runs[last].ttft_us = 50.01;
    let result = compare(&runs);
    assert_eq!(result.evidence.gain_permille, -1);
    assert!(result.evidence.gain_lower_bound_permille <= -1);
    assert_eq!(result.evidence.guards.ttft.regression_permille, 1);
}

// ---------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------

#[test]
fn refuses_fewer_than_five_runs_per_arm_and_accepts_five() {
    let refused = compare_interleaved(
        &spec(),
        &interleaved(4, 1000.0, 800.0, 0.01, 0),
        &policy(),
        bootstrap(1),
    );
    assert_eq!(
        refused,
        Err(AbRefusal::TooFewRuns {
            required: 5,
            found: 4
        })
    );
    let accepted = compare_interleaved(
        &spec(),
        &interleaved(5, 1000.0, 800.0, 0.01, 0),
        &policy(),
        bootstrap(1),
    );
    assert!(accepted.is_ok());
}

#[test]
fn a_policy_can_raise_the_minimum_runs() {
    let raised = PromotionPolicy::new(8, 20, None, None).expect("policy");
    let refused = compare_interleaved(
        &spec(),
        &interleaved(5, 1000.0, 800.0, 0.01, 0),
        &raised,
        bootstrap(1),
    );
    assert_eq!(
        refused,
        Err(AbRefusal::TooFewRuns {
            required: 8,
            found: 5
        })
    );
    let accepted = compare_interleaved(
        &spec(),
        &interleaved(8, 1000.0, 800.0, 0.01, 0),
        &raised,
        bootstrap(1),
    );
    assert!(accepted.is_ok());
}

#[test]
fn refuses_unbalanced_run_counts() {
    // Seven incumbent runs and six candidate runs, still alternating.
    let mut runs = interleaved(6, 1000.0, 800.0, 0.01, 0);
    runs.push(run(Arm::Incumbent, 1000.0));
    let refused = compare_interleaved(&spec(), &runs, &policy(), bootstrap(1));
    assert_eq!(
        refused,
        Err(AbRefusal::Unbalanced {
            candidate: 6,
            incumbent: 7
        })
    );
}

#[test]
fn the_smaller_arm_sets_the_minimum_when_counts_differ_by_one() {
    // Five incumbent runs and four candidate runs alternate, so the counts
    // are unbalanced and the smaller arm is below the minimum.
    let mut runs = interleaved(4, 1000.0, 800.0, 0.01, 0);
    runs.push(run(Arm::Incumbent, 1000.0));
    assert_eq!(
        compare_interleaved(&spec(), &runs, &policy(), bootstrap(1)),
        Err(AbRefusal::TooFewRuns {
            required: 5,
            found: 4
        })
    );
}

#[test]
fn refuses_a_sequence_that_does_not_alternate() {
    let mut runs = interleaved(5, 1000.0, 800.0, 0.01, 0);
    runs.swap(1, 2);
    let refused = compare_interleaved(&spec(), &runs, &policy(), bootstrap(1));
    assert_eq!(refused, Err(AbRefusal::NotInterleaved { run: 1 }));
}

#[test]
fn refuses_a_failed_correctness_check_whichever_arm_it_is_on() {
    let mut runs = interleaved(5, 1000.0, 800.0, 0.01, 0);
    runs[3].correct = false;
    assert_eq!(
        compare_interleaved(&spec(), &runs, &policy(), bootstrap(1)),
        Err(AbRefusal::CorrectnessFailed { run: 3 })
    );
}

#[test]
fn refuses_a_zero_primary_baseline() {
    let runs = interleaved(5, 0.0, 800.0, 0.0, 0);
    assert_eq!(
        compare_interleaved(&spec(), &runs, &policy(), bootstrap(1)),
        Err(AbRefusal::ZeroBaseline {
            metric: MeasuredMetric::PrimaryLatency
        })
    );
}

#[test]
fn refuses_a_zero_peak_memory_baseline() {
    let mut runs = interleaved(5, 1000.0, 800.0, 0.01, 0);
    for run in runs.iter_mut().filter(|run| run.arm == Arm::Incumbent) {
        run.peak_memory_bytes = 0;
    }
    assert_eq!(
        compare_interleaved(&spec(), &runs, &policy(), bootstrap(1)),
        Err(AbRefusal::ZeroBaseline {
            metric: MeasuredMetric::PeakMemory
        })
    );
}

#[test]
fn refuses_nan_and_infinite_samples() {
    let mut nan = interleaved(5, 1000.0, 800.0, 0.01, 0);
    nan[4].primary_latency_us = f64::NAN;
    assert_eq!(
        compare_interleaved(&spec(), &nan, &policy(), bootstrap(1)),
        Err(AbRefusal::NonFiniteSample {
            run: 4,
            metric: MeasuredMetric::PrimaryLatency
        })
    );
    let mut infinite = interleaved(5, 1000.0, 800.0, 0.01, 0);
    infinite[5].ttft_us = f64::INFINITY;
    assert_eq!(
        compare_interleaved(&spec(), &infinite, &policy(), bootstrap(1)),
        Err(AbRefusal::NonFiniteSample {
            run: 5,
            metric: MeasuredMetric::Ttft
        })
    );
}

#[test]
fn refuses_negative_and_oversized_samples() {
    let mut negative = interleaved(5, 1000.0, 800.0, 0.01, 0);
    negative[0].tpot_us = -1.0;
    assert_eq!(
        compare_interleaved(&spec(), &negative, &policy(), bootstrap(1)),
        Err(AbRefusal::NegativeSample {
            run: 0,
            metric: MeasuredMetric::Tpot
        })
    );
    let mut oversized = interleaved(5, 1000.0, 800.0, 0.01, 0);
    oversized[0].p95_latency_us = MAX_SAMPLE_US * 2.0;
    assert_eq!(
        compare_interleaved(&spec(), &oversized, &policy(), bootstrap(1)),
        Err(AbRefusal::SampleTooLarge {
            run: 0,
            metric: MeasuredMetric::P95Latency
        })
    );
}

#[test]
fn refuses_runs_without_requests_or_with_more_errors_than_requests() {
    let mut no_requests = interleaved(5, 1000.0, 800.0, 0.01, 0);
    no_requests[2].requests = 0;
    assert_eq!(
        compare_interleaved(&spec(), &no_requests, &policy(), bootstrap(1)),
        Err(AbRefusal::ZeroRequests { run: 2 })
    );
    let mut too_many = interleaved(5, 1000.0, 800.0, 0.01, 0);
    too_many[3].errors = 101;
    assert_eq!(
        compare_interleaved(&spec(), &too_many, &policy(), bootstrap(1)),
        Err(AbRefusal::ErrorsExceedRequests { run: 3 })
    );
}

#[test]
fn refuses_resample_counts_outside_the_bounds() {
    let runs = interleaved(5, 1000.0, 800.0, 0.01, 0);
    for resamples in [MIN_RESAMPLES - 1, MAX_RESAMPLES + 1, 0] {
        let refused =
            compare_interleaved(&spec(), &runs, &policy(), Bootstrap { resamples, seed: 1 });
        assert_eq!(
            refused,
            Err(AbRefusal::ResamplesOutOfRange {
                requested: resamples
            })
        );
    }
    for resamples in [MIN_RESAMPLES, MAX_RESAMPLES] {
        let accepted =
            compare_interleaved(&spec(), &runs, &policy(), Bootstrap { resamples, seed: 1 });
        assert!(accepted.is_ok(), "resamples {resamples}");
    }
}

// ---------------------------------------------------------------------
// Evidence and decisions
// ---------------------------------------------------------------------

#[test]
fn evidence_carries_the_identity_and_the_measured_maxima() {
    let mut runs = interleaved(5, 1000.0, 800.0, 0.01, 0);
    // The incumbent's peak is far above the candidate's, so reading the
    // incumbent instead of the candidate would show in the result.
    for run in runs.iter_mut().filter(|run| run.arm == Arm::Incumbent) {
        run.peak_memory_bytes = 9 << 30;
    }
    let candidate_peaks = [1_u64 << 29, 3 << 28];
    for (index, run) in runs
        .iter_mut()
        .filter(|run| run.arm == Arm::Candidate)
        .enumerate()
    {
        run.peak_memory_bytes = candidate_peaks[index % 2];
        run.p95_latency_us = 100.0 + index as f64;
    }
    let result = compare(&runs);
    let evidence = &result.evidence;
    assert_eq!(evidence.evidence_id, "ab-1");
    assert_eq!(evidence.workload_id, "qwen-128-token");
    assert_eq!(evidence.target, target());
    assert_eq!(evidence.candidate, PreparedKernelGeneration::new(2));
    assert_eq!(evidence.incumbent, PreparedKernelGeneration::new(1));
    assert!(evidence.interleaved);
    assert!(evidence.quality_canary_passed);
    assert_eq!(evidence.candidate_runs, 5);
    assert_eq!(evidence.incumbent_runs, 5);
    assert_eq!(evidence.free_device_memory_bytes, 10 << 30);
    assert_eq!(evidence.candidate_peak_memory_bytes, 3 << 28);
    assert_eq!(evidence.candidate_p95_latency_us, 104);
}

#[test]
fn a_twenty_percent_gain_is_not_blocked_by_a_one_point_five_percent_tpot_change() {
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    candidates(&mut runs, |run| run.tpot_us = 10.15);
    let result = compare(&runs);
    assert_eq!(decision(&result), PromotionDecision::AutoPromote);
}

#[test]
fn a_significant_ttft_regression_beyond_tolerance_blocks() {
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    candidates(&mut runs, |run| run.ttft_us = 55.0);
    let result = compare(&runs);
    let ttft = result.evidence.guards.ttft;
    assert!(ttft.significant);
    assert!((100..=101).contains(&ttft.regression_permille), "{ttft:?}");
    assert!(matches!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::Ttft,
            ..
        })
    ));
}

#[test]
fn a_significant_p95_regression_beyond_tolerance_blocks() {
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    candidates(&mut runs, |run| run.p95_latency_us = 126.0);
    let result = compare(&runs);
    assert!(matches!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::P95Latency,
            ..
        })
    ));
}

#[test]
fn a_significant_peak_memory_regression_beyond_tolerance_blocks() {
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    candidates(&mut runs, |run| {
        run.peak_memory_bytes = (1 << 30) + (1 << 30) / 20
    });
    let result = compare(&runs);
    assert!(matches!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::PeakMemory,
            ..
        })
    ));
}

#[test]
fn an_error_rate_increase_beyond_tolerance_blocks() {
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    candidates(&mut runs, |run| run.errors = 3);
    let result = compare(&runs);
    let error_rate = result.evidence.guards.error_rate;
    assert!(error_rate.significant);
    assert!(
        (30..=31).contains(&error_rate.regression_permille),
        "{error_rate:?}"
    );
    assert!(matches!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric: GuardedMetric::ErrorRate,
            ..
        })
    ));
}

#[test]
fn a_regression_that_its_interval_does_not_separate_from_zero_does_not_block() {
    // The candidate's TPOT alternates between 0 and 20.6 us, so its mean is a
    // 30 permille regression, but the interval of that regression covers zero.
    let mut runs = interleaved(10, 1000.0, 800.0, 0.01, 0);
    let mut toggle = false;
    candidates(&mut runs, |run| {
        run.tpot_us = if toggle { 20.6 } else { 0.0 };
        toggle = !toggle;
    });
    let result = compare(&runs);
    assert!(!result.evidence.guards.tpot.significant);
    assert_eq!(decision(&result), PromotionDecision::AutoPromote);
}

#[test]
fn a_gain_of_seven_percent_is_offered_and_three_percent_is_below_the_offer() {
    let seven = compare(&interleaved(10, 1000.0, 930.0, 0.0, 0));
    assert_eq!(decision(&seven), PromotionDecision::OfferManual);
    let three = compare(&interleaved(10, 1000.0, 970.0, 0.0, 0));
    assert!(matches!(
        decision(&three),
        PromotionDecision::Reject(RejectReason::GainBelowManualOffer { .. })
    ));
}

#[test]
fn a_candidate_slower_than_the_incumbent_is_not_significant() {
    let result = compare(&interleaved(10, 1000.0, 1200.0, 0.01, 0));
    assert!(result.evidence.gain_permille < 0);
    assert_eq!(
        decision(&result),
        PromotionDecision::Reject(RejectReason::NotSignificant)
    );
}

// ---------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------

#[test]
fn splitmix64_is_deterministic_and_matches_the_reference_first_output() {
    let mut first = SplitMix64::new(0);
    assert_eq!(first.next_u64(), 0xE220_A839_7B1D_CDAF);
    let mut a = SplitMix64::new(5);
    let mut b = SplitMix64::new(5);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
}

#[test]
fn splitmix64_below_stays_in_range_and_covers_every_bucket() {
    let mut rng = SplitMix64::new(11);
    let mut hits = [0_u32; 5];
    for _ in 0..5_000 {
        let index = rng.below(5);
        assert!(index < 5);
        hits[index] += 1;
    }
    assert!(hits.iter().all(|&count| count > 500), "{hits:?}");
}

// ---------------------------------------------------------------------
// Interval ranks, rounding and the significance boundary
// ---------------------------------------------------------------------

#[test]
fn interval_takes_the_ranks_at_two_and_a_half_and_ninety_seven_and_a_half_percent() {
    // Reversed input, so the test also checks that the values are sorted.
    let mut values: Vec<f64> = (0..1_000).rev().map(f64::from).collect();
    let (low, high) = interval(&mut values);
    assert_eq!(low, 25.0);
    assert_eq!(high, 975.0);
}

#[test]
fn permille_floor_rounds_down_and_saturates() {
    assert_eq!(permille_floor(0.0019), 1);
    assert_eq!(permille_floor(0.0009), 0);
    assert_eq!(permille_floor(-0.0004), -1);
    assert_eq!(permille_floor(f64::NEG_INFINITY), i32::MIN);
    assert_eq!(permille_floor(f64::INFINITY), i32::MAX);
}

#[test]
fn permille_ceil_rounds_up_and_saturates() {
    assert_eq!(permille_ceil(0.0004), 1);
    assert_eq!(permille_ceil(0.0), 0);
    assert_eq!(permille_ceil(-0.0004), 0);
    assert_eq!(permille_ceil(f64::NEG_INFINITY), i32::MIN);
    assert_eq!(permille_ceil(f64::INFINITY), i32::MAX);
}

#[test]
fn a_guard_is_significant_when_its_unrounded_lower_bound_is_positive() {
    let mut zero = vec![0.0; 1_000];
    assert!(!guard(0.0, &mut zero).significant);
    // A positive bound below one permille still excludes zero: rounding it
    // down first would disable the guard.
    let mut below_one = vec![0.0009; 1_000];
    let below_one = guard(0.0009, &mut below_one);
    assert!(below_one.significant);
    assert_eq!(below_one.regression_permille, 1);
    let mut negative = vec![-0.0001; 1_000];
    assert!(!guard(-0.0001, &mut negative).significant);
}

#[test]
fn a_zero_baseline_resample_is_an_adverse_regression_not_an_improvement() {
    // Incumbent TTFT is [0, 0, 0, 0, 1] against a candidate at 10, while the
    // primary latency improves by 20 percent. Resamples that draw only zero
    // incumbent runs are unbounded regressions and must not hide the guard.
    let mut runs = interleaved(5, 1000.0, 800.0, 0.0, 0);
    let mut seen = 0;
    for run in runs.iter_mut() {
        if run.arm == Arm::Incumbent {
            seen += 1;
            run.ttft_us = if seen == 5 { 1.0 } else { 0.0 };
        } else {
            run.ttft_us = 10.0;
        }
    }
    let result = compare(&runs);
    assert!(
        result.evidence.guards.ttft.significant,
        "the TTFT regression is significant"
    );
    assert!(
        matches!(decision(&result), PromotionDecision::Reject(_)),
        "a significant TTFT regression blocks promotion, got {:?}",
        decision(&result)
    );
}

#[test]
fn a_tiny_positive_error_rate_bound_still_blocks_promotion() {
    // Zero incumbent errors; candidate errors [0, 0, 1, 1, 200] over 1000
    // requests each. The interval excludes zero and the reported regression is
    // far above the tolerance.
    let mut runs = interleaved(5, 1000.0, 800.0, 0.0, 0);
    let mut errors = [0u64, 0, 1, 1, 200].into_iter();
    for run in runs.iter_mut() {
        run.requests = 1_000;
        if run.arm == Arm::Candidate {
            run.errors = errors.next().expect("five candidate runs");
        }
    }
    let result = compare(&runs);
    assert!(result.evidence.guards.error_rate.significant);
    assert!(
        matches!(decision(&result), PromotionDecision::Reject(_)),
        "a significant error-rate increase blocks promotion, got {:?}",
        decision(&result)
    );
}

#[test]
fn the_resample_count_changes_the_interval() {
    let runs = interleaved(10, 1000.0, 800.0, 0.05, 0);
    let few = compare_interleaved(
        &spec(),
        &runs,
        &policy(),
        Bootstrap {
            resamples: MIN_RESAMPLES,
            seed: 7,
        },
    )
    .expect("few");
    let many = compare_interleaved(
        &spec(),
        &runs,
        &policy(),
        Bootstrap {
            resamples: MAX_RESAMPLES,
            seed: 7,
        },
    )
    .expect("many");
    assert_ne!(
        (
            few.evidence.gain_lower_bound_permille,
            few.gain_upper_bound_permille
        ),
        (
            many.evidence.gain_lower_bound_permille,
            many.gain_upper_bound_permille
        )
    );
}
