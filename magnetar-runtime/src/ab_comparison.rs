//! Interleaved A/B comparison of a candidate kernel generation against the
//! incumbent (`serve-kernel-bundles-and-swap-generations` task 3.2).
//!
//! This is pure and deterministic: no clock, no threads, no I/O. The caller
//! supplies the runs in execution order, each tagged with the arm it measured.
//! The comparison refuses any input that cannot support a decision, and
//! otherwise returns an [`AbEvidence`] that [`decide_promotion`](crate::tuning_promotion::decide_promotion) consumes.
//!
//! - Runs must alternate between the arms, with the same number of runs per
//!   arm, and every arm needs at least the policy's minimum (5 by owner
//!   decision A6, or more when the policy raises it).
//! - Every run must pass its correctness check. A failed check refuses the
//!   whole comparison, whatever the timings say.
//! - The gain is the relative reduction of the mean primary latency, in
//!   permille (positive is a gain). Its 95 percent interval is a percentile
//!   bootstrap over the runs of each arm, resampled with replacement from a
//!   [`SplitMix64`] generator seeded by the caller. The seed and the number
//!   of resamples are recorded in the result.
//! - Each guarded metric (TTFT, TPOT, p95, peak memory) is a relative
//!   regression against the incumbent, with its own bootstrap. Its
//!   significance says that the lower bound of the regression's interval is
//!   above zero. The error rate guard is an absolute increase in permille,
//!   because a relative change from a zero incumbent error rate is undefined.
//! - Rounding is chosen on the conservative side. Gains and lower bounds round
//!   down. Regressions and upper bounds round up. A degenerate resample (a
//!   zero denominator) counts as the least favourable value.
//!
//! The timing samples are `f64` only so that a NaN or an infinity can be
//! refused rather than silently ordered. Run counts, error counts, request
//! counts and memory bytes are integers, and the result's memory and p95
//! figures are integers.
//!
//! Nothing here runs a workload. `ProductionLoadedModel::begin_kernel_trial`
//! produces these runs on a loaded model; a caller that measures them itself
//! can too. The evidence goes to `Runtime::submit_kernel_evidence`.

use crate::kernel_artifact::PreparedKernelGeneration;
use crate::tuning_promotion::{
    AbEvidence, GuardComparison, GuardSet, HardwareTarget, PromotionPolicy,
};
use std::fmt;

/// The fewest bootstrap resamples a comparison may use.
pub const MIN_RESAMPLES: u32 = 1_000;

/// The most bootstrap resamples a comparison may use.
pub const MAX_RESAMPLES: u32 = 100_000;

/// The resample count used when the caller has no reason to choose another.
pub const DEFAULT_RESAMPLES: u32 = 2_000;

/// The largest accepted timing sample, in microseconds (1e15 us, about 31
/// years). It keeps every sum finite for the run counts a comparison accepts.
pub const MAX_SAMPLE_US: f64 = 1.0e15;

/// The arm a run measured.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Arm {
    Incumbent,
    Candidate,
}

/// A timing or memory metric of one run, named in refusals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeasuredMetric {
    PrimaryLatency,
    Ttft,
    Tpot,
    P95Latency,
    PeakMemory,
}

/// One measured run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunSample {
    pub arm: Arm,
    /// The primary latency metric, in microseconds.
    pub primary_latency_us: f64,
    /// Time to first token, in microseconds.
    pub ttft_us: f64,
    /// Time per output token, in microseconds.
    pub tpot_us: f64,
    /// p95 latency of the run, in microseconds.
    pub p95_latency_us: f64,
    /// Peak memory of the run, in bytes.
    pub peak_memory_bytes: u64,
    /// Requests that failed in the run.
    pub errors: u64,
    /// Requests served in the run. Must be positive.
    pub requests: u64,
    /// Whether the run's correctness checks passed.
    pub correct: bool,
}

/// What the comparison is about: the identity and the budget of the evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbSpec {
    pub evidence_id: String,
    pub workload_id: String,
    pub target: HardwareTarget,
    pub candidate: PreparedKernelGeneration,
    pub incumbent: PreparedKernelGeneration,
    /// Free device memory at load, in bytes, passed through to the evidence.
    pub free_device_memory_bytes: u64,
    /// Device memory in use when the trial began, in bytes, passed through to
    /// the evidence. It is already counted in the candidate's peak.
    pub loaded_memory_bytes: u64,
}

/// The bootstrap parameters: how many resamples, and the seed of the generator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bootstrap {
    pub resamples: u32,
    pub seed: u64,
}

/// A comparison that passed every check. The evidence is what
/// [`decide_promotion`](crate::tuning_promotion::decide_promotion) takes. The rest records how the interval was computed.
#[derive(Clone, Debug, PartialEq)]
pub struct AbComparison {
    pub evidence: AbEvidence,
    /// Upper bound of the 95 percent interval of the gain, in permille.
    pub gain_upper_bound_permille: i32,
    /// The resample count the interval was computed with.
    pub resamples: u32,
    /// The seed the interval was computed with.
    pub seed: u64,
}

/// Why a comparison is refused. The current generation continues.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbRefusal {
    /// The resample count is outside [`MIN_RESAMPLES`, `MAX_RESAMPLES`].
    ResamplesOutOfRange { requested: u32 },
    /// One arm has fewer runs than the policy requires.
    TooFewRuns { required: u32, found: u32 },
    /// The two arms have different run counts.
    Unbalanced { candidate: u32, incumbent: u32 },
    /// The runs do not alternate between the arms. `run` is the first run
    /// that repeats the arm of the run before it.
    NotInterleaved { run: usize },
    /// A run's correctness check failed.
    CorrectnessFailed { run: usize },
    /// A sample is NaN or infinite.
    NonFiniteSample { run: usize, metric: MeasuredMetric },
    /// A timing sample is negative.
    NegativeSample { run: usize, metric: MeasuredMetric },
    /// A timing sample is above [`MAX_SAMPLE_US`].
    SampleTooLarge { run: usize, metric: MeasuredMetric },
    /// A run served no requests, so its error rate is undefined.
    ZeroRequests { run: usize },
    /// A run reports more errors than requests.
    ErrorsExceedRequests { run: usize },
    /// The incumbent's mean of a relative metric is zero, so the relative
    /// change is undefined.
    ZeroBaseline { metric: MeasuredMetric },
    /// More runs than a `u32` count can hold.
    TooManyRuns,
}

impl fmt::Display for AbRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResamplesOutOfRange { requested } => write!(
                f,
                "bootstrap resamples {requested} outside {MIN_RESAMPLES}..={MAX_RESAMPLES}"
            ),
            Self::TooFewRuns { required, found } => {
                write!(f, "{found} runs per arm, {required} required")
            }
            Self::Unbalanced {
                candidate,
                incumbent,
            } => write!(
                f,
                "unbalanced runs: candidate {candidate}, incumbent {incumbent}"
            ),
            Self::NotInterleaved { run } => write!(f, "runs do not alternate at run {run}"),
            Self::CorrectnessFailed { run } => write!(f, "correctness check failed at run {run}"),
            Self::NonFiniteSample { run, metric } => {
                write!(f, "{metric:?} is not finite at run {run}")
            }
            Self::NegativeSample { run, metric } => {
                write!(f, "{metric:?} is negative at run {run}")
            }
            Self::SampleTooLarge { run, metric } => {
                write!(f, "{metric:?} is above the sample bound at run {run}")
            }
            Self::ZeroRequests { run } => write!(f, "run {run} served no requests"),
            Self::ErrorsExceedRequests { run } => {
                write!(f, "run {run} reports more errors than requests")
            }
            Self::ZeroBaseline { metric } => write!(f, "incumbent {metric:?} mean is zero"),
            Self::TooManyRuns => write!(f, "more runs than a u32 count holds"),
        }
    }
}

impl std::error::Error for AbRefusal {}

// Row layout of one run, as f64, in the order of the sums.
const PRIMARY: usize = 0;
const TTFT: usize = 1;
const TPOT: usize = 2;
const P95: usize = 3;
const PEAK: usize = 4;
const ERRORS: usize = 5;
const REQUESTS: usize = 6;
const ROWS: usize = 7;

// Statistic layout: the gain, then the four relative guards, then the error
// increase.
const GAIN: usize = 0;
const GUARD_TTFT: usize = 1;
const GUARD_TPOT: usize = 2;
const GUARD_P95: usize = 3;
const GUARD_PEAK: usize = 4;
const GUARD_ERROR: usize = 5;
const STATS: usize = 6;

/// SplitMix64: a small, fast, fully deterministic generator. It is used only
/// to choose bootstrap indices, so statistical quality beyond that is not
/// needed, and it has no dependency.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// An index in `0..bound`, from the high bits of a 128-bit product so the
    /// choice is not biased by a modulus. `bound` must be positive.
    pub fn below(&mut self, bound: usize) -> usize {
        let product = u128::from(self.next_u64()) * (bound as u128);
        (product >> 64) as usize
    }
}

/// Compares `runs` (in execution order) of the candidate against the
/// incumbent. Checks run in this order, and the first failure is the refusal:
/// the bootstrap parameters, the minimum runs, the balance, the alternation,
/// each run's samples, the correctness checks, then the zero baselines.
pub fn compare_interleaved(
    spec: &AbSpec,
    runs: &[RunSample],
    policy: &PromotionPolicy,
    bootstrap: Bootstrap,
) -> Result<AbComparison, AbRefusal> {
    if !(MIN_RESAMPLES..=MAX_RESAMPLES).contains(&bootstrap.resamples) {
        return Err(AbRefusal::ResamplesOutOfRange {
            requested: bootstrap.resamples,
        });
    }
    let candidate_runs = count_arm(runs, Arm::Candidate)?;
    let incumbent_runs = count_arm(runs, Arm::Incumbent)?;
    let required = policy.min_runs_per_generation();
    let found = candidate_runs.min(incumbent_runs);
    if found < required {
        return Err(AbRefusal::TooFewRuns { required, found });
    }
    if candidate_runs != incumbent_runs {
        return Err(AbRefusal::Unbalanced {
            candidate: candidate_runs,
            incumbent: incumbent_runs,
        });
    }
    for (index, pair) in runs.windows(2).enumerate() {
        if pair[0].arm == pair[1].arm {
            return Err(AbRefusal::NotInterleaved { run: index + 1 });
        }
    }
    for (index, run) in runs.iter().enumerate() {
        if !run.correct {
            return Err(AbRefusal::CorrectnessFailed { run: index });
        }
    }
    for (index, run) in runs.iter().enumerate() {
        validate_run(index, run)?;
    }

    let mut incumbent_rows = Vec::with_capacity(incumbent_runs as usize);
    let mut candidate_rows = Vec::with_capacity(candidate_runs as usize);
    for run in runs {
        match run.arm {
            Arm::Incumbent => incumbent_rows.push(row(run)),
            Arm::Candidate => candidate_rows.push(row(run)),
        }
    }
    let baseline = sum_rows(&incumbent_rows);
    let measured = sum_rows(&candidate_rows);
    for (metric, index) in [
        (MeasuredMetric::PrimaryLatency, PRIMARY),
        (MeasuredMetric::Ttft, TTFT),
        (MeasuredMetric::Tpot, TPOT),
        (MeasuredMetric::P95Latency, P95),
        (MeasuredMetric::PeakMemory, PEAK),
    ] {
        if baseline[index] <= 0.0 {
            return Err(AbRefusal::ZeroBaseline { metric });
        }
    }

    let point = statistics(&baseline, &measured);
    let resamples = bootstrap.resamples as usize;
    let mut rng = SplitMix64::new(bootstrap.seed);
    let mut distribution: [Vec<f64>; STATS] =
        std::array::from_fn(|_| Vec::with_capacity(resamples));
    for _ in 0..resamples {
        let resampled_baseline = resample_sums(&incumbent_rows, &mut rng);
        let resampled_measured = resample_sums(&candidate_rows, &mut rng);
        let stats = statistics(&resampled_baseline, &resampled_measured);
        for (column, value) in distribution.iter_mut().zip(stats) {
            column.push(value);
        }
    }

    // The bounds are not clamped to the point estimate. A lower bound above
    // the gain is refused by `decide_promotion` as malformed evidence, which
    // fails closed.
    let gain_permille = permille_floor(point[GAIN]);
    let (gain_low, gain_high) = interval(&mut distribution[GAIN]);
    let gain_lower_bound_permille = permille_floor(gain_low);
    let gain_upper_bound_permille = permille_ceil(gain_high);

    let guards = GuardSet {
        ttft: guard(point[GUARD_TTFT], &mut distribution[GUARD_TTFT]),
        tpot: guard(point[GUARD_TPOT], &mut distribution[GUARD_TPOT]),
        p95_latency: guard(point[GUARD_P95], &mut distribution[GUARD_P95]),
        peak_memory: guard(point[GUARD_PEAK], &mut distribution[GUARD_PEAK]),
        error_rate: guard(point[GUARD_ERROR], &mut distribution[GUARD_ERROR]),
    };

    let candidate_peak_memory_bytes = runs
        .iter()
        .filter(|run| run.arm == Arm::Candidate)
        .map(|run| run.peak_memory_bytes)
        .max()
        .unwrap_or(0);
    let candidate_p95_latency_us = candidate_rows
        .iter()
        .map(|row| row[P95].ceil() as u64)
        .max()
        .unwrap_or(0);

    let evidence = AbEvidence {
        evidence_id: spec.evidence_id.clone(),
        target: spec.target.clone(),
        workload_id: spec.workload_id.clone(),
        candidate: spec.candidate,
        incumbent: spec.incumbent,
        interleaved: true,
        candidate_runs,
        incumbent_runs,
        gain_permille,
        gain_lower_bound_permille,
        quality_canary_passed: true,
        guards,
        candidate_peak_memory_bytes,
        candidate_p95_latency_us,
        free_device_memory_bytes: spec.free_device_memory_bytes,
        loaded_memory_bytes: spec.loaded_memory_bytes,
    };
    Ok(AbComparison {
        evidence,
        gain_upper_bound_permille,
        resamples: bootstrap.resamples,
        seed: bootstrap.seed,
    })
}

/// The p95 latency of an arm as the tail guard compares it: the mean over its
/// runs. NaN without a run.
pub(crate) fn mean_p95_us(runs: &[RunSample], arm: Arm) -> f64 {
    let rows: Vec<_> = runs.iter().filter(|run| run.arm == arm).map(row).collect();
    sum_rows(&rows)[P95] / rows.len() as f64
}

fn count_arm(runs: &[RunSample], arm: Arm) -> Result<u32, AbRefusal> {
    let count = runs.iter().filter(|run| run.arm == arm).count();
    u32::try_from(count).map_err(|_| AbRefusal::TooManyRuns)
}

fn validate_run(index: usize, run: &RunSample) -> Result<(), AbRefusal> {
    for (metric, value) in [
        (MeasuredMetric::PrimaryLatency, run.primary_latency_us),
        (MeasuredMetric::Ttft, run.ttft_us),
        (MeasuredMetric::Tpot, run.tpot_us),
        (MeasuredMetric::P95Latency, run.p95_latency_us),
    ] {
        if !value.is_finite() {
            return Err(AbRefusal::NonFiniteSample { run: index, metric });
        }
        if value < 0.0 {
            return Err(AbRefusal::NegativeSample { run: index, metric });
        }
        if value > MAX_SAMPLE_US {
            return Err(AbRefusal::SampleTooLarge { run: index, metric });
        }
    }
    if run.requests == 0 {
        return Err(AbRefusal::ZeroRequests { run: index });
    }
    if run.errors > run.requests {
        return Err(AbRefusal::ErrorsExceedRequests { run: index });
    }
    Ok(())
}

fn row(run: &RunSample) -> [f64; ROWS] {
    [
        run.primary_latency_us,
        run.ttft_us,
        run.tpot_us,
        run.p95_latency_us,
        run.peak_memory_bytes as f64,
        run.errors as f64,
        run.requests as f64,
    ]
}

fn sum_rows(rows: &[[f64; ROWS]]) -> [f64; ROWS] {
    let mut sums = [0.0; ROWS];
    for row in rows {
        for (sum, value) in sums.iter_mut().zip(row) {
            *sum += value;
        }
    }
    sums
}

/// The column sums of one bootstrap resample of `rows`, drawn with
/// replacement. Each arm draws as many runs as it has.
fn resample_sums(rows: &[[f64; ROWS]], rng: &mut SplitMix64) -> [f64; ROWS] {
    let mut sums = [0.0; ROWS];
    for _ in 0..rows.len() {
        let drawn = &rows[rng.below(rows.len())];
        for (sum, value) in sums.iter_mut().zip(drawn) {
            *sum += value;
        }
    }
    sums
}

/// The statistics of one comparison of sums, with the incumbent as the
/// baseline. Both arms have the same run count, so the sums stand for the
/// means. A zero denominator takes the adverse value for its statistic:
/// negative infinity for the gain, positive infinity for a regression.
fn statistics(baseline: &[f64; ROWS], measured: &[f64; ROWS]) -> [f64; STATS] {
    let mut stats = [0.0; STATS];
    stats[GAIN] = relative_gain(baseline[PRIMARY], measured[PRIMARY]);
    stats[GUARD_TTFT] = relative_regression(baseline[TTFT], measured[TTFT]);
    stats[GUARD_TPOT] = relative_regression(baseline[TPOT], measured[TPOT]);
    stats[GUARD_P95] = relative_regression(baseline[P95], measured[P95]);
    stats[GUARD_PEAK] = relative_regression(baseline[PEAK], measured[PEAK]);
    // Every run serves at least one request, so the request sums are positive.
    stats[GUARD_ERROR] =
        measured[ERRORS] / measured[REQUESTS] - baseline[ERRORS] / baseline[REQUESTS];
    stats
}

fn relative_gain(baseline: f64, measured: f64) -> f64 {
    if baseline > 0.0 {
        (baseline - measured) / baseline
    } else {
        f64::NEG_INFINITY
    }
}

/// The relative increase of a guarded metric. A resample whose baseline is zero
/// but whose measured sum is positive is an unbounded regression, so it counts
/// as positive infinity: the adverse direction for a regression, where negative
/// infinity would read as an improvement and hide the guard. Zero over zero is
/// no change.
fn relative_regression(baseline: f64, measured: f64) -> f64 {
    if baseline > 0.0 {
        (measured - baseline) / baseline
    } else if measured > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

/// The 2.5 and 97.5 percent values of a distribution, sorted in place. The
/// indices are integer ranks, so the result is the same on every platform.
pub(crate) fn interval(distribution: &mut [f64]) -> (f64, f64) {
    distribution.sort_by(f64::total_cmp);
    let last = distribution.len() - 1;
    let low = (distribution.len() * 25 / 1_000).min(last);
    let high = (distribution.len() * 975 / 1_000).min(last);
    (distribution[low], distribution[high])
}

pub(crate) fn guard(point: f64, distribution: &mut [f64]) -> GuardComparison {
    let (low, _) = interval(distribution);
    GuardComparison {
        regression_permille: permille_ceil(point),
        // The unrounded bound is compared with zero: rounding it down to a
        // permille first would hide a positive bound below one permille.
        significant: low > 0.0,
    }
}

/// A fraction in permille, rounded down and saturated to the `i32` range. The
/// fraction is never NaN: every one is a ratio of finite sums over positive
/// denominators, and negative infinity saturates to the lowest value.
pub(crate) fn permille_floor(fraction: f64) -> i32 {
    (fraction * 1_000.0)
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// A fraction in permille, rounded up and saturated to the `i32` range. The
/// fraction is never NaN, for the reason given at [`permille_floor`].
pub(crate) fn permille_ceil(fraction: f64) -> i32 {
    (fraction * 1_000.0)
        .ceil()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}
