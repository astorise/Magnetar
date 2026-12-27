//! Promotion decisions for tuned kernel generations, automatic rollback, and
//! admission of externally produced recommendations
//! (`serve-kernel-bundles-and-swap-generations` tasks 3.1, 3.3 and 3.4;
//! `run-bounded-external-autotuning` tasks 3.1 and 3.3).
//!
//! This is pure decision logic. It does not measure a workload, compute a
//! bootstrap interval, swap a generation in a Provider or read a wall clock.
//! The caller supplies the measured summary as integer permille figures, the
//! tick counter, and the revocation and trust sets. The values come from
//! `docs/owner-decisions.md`: promotion at a significant gain of 10 percent or
//! more, a manual offer from 5 percent to below 10 percent, nothing below 5
//! percent, a 2 percent tolerance on guarded metrics, at least 5 runs per
//! generation, and the 90 percent free-memory rule.
//!
//! - [`HardwareTarget`]: the identity that evidence and promotions are keyed
//!   on. Evidence for another target never promotes here.
//! - [`AbEvidence`] and [`decide_promotion`]: the bands, the quality canary,
//!   the budgets and the guarded metrics. Every decision is returned as a
//!   [`PromotionRecord`] that keeps the evidence it was made on.
//! - [`TargetPromotionController`]: promotion records, automatic rollback
//!   within an observation window and a rollback window, and the bar on
//!   re-promotion until new evidence is presented.
//! - [`ExternalRecommendation`] and [`admit_recommendation`]: admission of an
//!   externally produced recommendation. It is accepted only when it is signed,
//!   current, not revoked, compatible with the current target, and requests no
//!   execution privilege. Any violation is a named rejection and the current
//!   generation continues.
//!
//! The bootstrap that produces the gain interval is `ab_comparison`, and the
//! swap of the pinned kernel is `kernel_delivery::promotion`, which drives a
//! controller per operator. Not wired: the cryptographic check of a signature.
//! It is an injected trait, so this module has no crypto dependency.

use crate::binding::ProviderBinding;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::tuning_policy::PREFILL_FREE_MEMORY_BUDGET_PERCENT;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;

/// A significant gain at or above this many permille promotes automatically
/// (owner decision A3: "10 % or more").
pub const AUTO_PROMOTE_MIN_PERMILLE: i32 = 100;

/// A significant gain at or above this many permille, and below
/// [`AUTO_PROMOTE_MIN_PERMILLE`], may be promoted by an operator (owner
/// decision A3: "from 5 % to below 10 %"). Below it nothing is promoted.
pub const OFFER_MANUAL_MIN_PERMILLE: i32 = 50;

/// The fewest measured runs per generation a deployment may use (owner decision
/// A6). A deployment may require more, never fewer.
pub const DEFAULT_MIN_RUNS_PER_GENERATION: u32 = 5;

/// The tolerance on a guarded metric, in permille (owner decision A6: 2 %). A
/// deployment may tighten it, never loosen it.
pub const DEFAULT_GUARD_TOLERANCE_PERMILLE: u32 = 20;

/// A failure of this module's constructors, policy, windows or ticks, or of
/// a rollback that cannot be performed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuningPromotionError {
    /// An identifier is empty, too long, or uses characters outside the
    /// identifier alphabet (`[A-Za-z0-9_.:+-]`). Keys are built from these, so
    /// the alphabet keeps the key unambiguous.
    InvalidIdentifier { field: &'static str, value: String },
    /// A driver or runtime major version of zero means "unknown", so it cannot
    /// identify a target.
    ZeroDriverMajor,
    /// The policy weakens an owner floor or ceiling.
    InvalidPolicy { reason: &'static str },
    /// The observation window is longer than the rollback window, so a rollback
    /// could be needed after it is no longer possible.
    InvalidWindows { reason: &'static str },
    /// A checked addition overflowed.
    ArithmeticOverflow,
    /// No promotion is held, or there is no generation to return to.
    NothingToRollBack,
    /// The rollback window of the held promotion has ended.
    RollbackWindowExpired { tick: u64, deadline: u64 },
}

impl fmt::Display for TuningPromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentifier { field, value } => {
                write!(f, "{field} '{value}' is not a valid identifier")
            }
            Self::ZeroDriverMajor => {
                write!(f, "driver or runtime major version must be at least 1")
            }
            Self::InvalidPolicy { reason } => write!(f, "invalid promotion policy: {reason}"),
            Self::InvalidWindows { reason } => write!(f, "invalid observation windows: {reason}"),
            Self::ArithmeticOverflow => write!(f, "tick arithmetic overflowed"),
            Self::NothingToRollBack => write!(f, "no promoted generation to roll back"),
            Self::RollbackWindowExpired { tick, deadline } => write!(
                f,
                "rollback window ended at tick {deadline}, current tick is {tick}"
            ),
        }
    }
}

impl std::error::Error for TuningPromotionError {}

/// Whether `value` is a valid identifier: non-empty, at most 128 bytes, and
/// made only of ASCII letters, digits and `_ . : + -`.
fn is_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'+' | b'-')
        })
}

fn validate_identifier(field: &'static str, value: &str) -> Result<(), TuningPromotionError> {
    if is_identifier(value) {
        Ok(())
    } else {
        Err(TuningPromotionError::InvalidIdentifier {
            field,
            value: value.to_owned(),
        })
    }
}

/// How Providers are named: `magnetar:provider/cuda`.
const PROVIDER_NAMESPACE: &str = "magnetar:provider/";

// ---------------------------------------------------------------------
// Hardware target identity (serve task 3.1)
// ---------------------------------------------------------------------

/// The device part of a hardware target.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DeviceTarget {
    /// An accelerator identified by its architecture, for example `sm_86`.
    Accelerator { architecture: String },
    /// A CPU identified by its model and the set of features it exposes.
    Cpu {
        model: String,
        features: BTreeSet<String>,
    },
}

/// The hardware a generation is measured on and promoted on: the Provider, the
/// Device (architecture, or CPU model with its feature set) and the driver or
/// runtime major version. Two targets are the same only when all three match.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HardwareTarget {
    provider: ProviderBinding,
    device: DeviceTarget,
    driver_major: u32,
}

impl HardwareTarget {
    /// Builds a target, rejecting identifiers outside the identifier alphabet
    /// and a driver major version of zero. A Provider may be given by its full
    /// name, `magnetar:provider/<identifier>`.
    pub fn new(
        provider: &str,
        device: DeviceTarget,
        driver_major: u32,
    ) -> Result<Self, TuningPromotionError> {
        // The only `/` accepted: the key stays unambiguous.
        let short = provider
            .strip_prefix(PROVIDER_NAMESPACE)
            .unwrap_or(provider);
        if !is_identifier(short) {
            return Err(TuningPromotionError::InvalidIdentifier {
                field: "provider",
                value: provider.to_owned(),
            });
        }
        match &device {
            DeviceTarget::Accelerator { architecture } => {
                validate_identifier("device architecture", architecture)?;
            }
            DeviceTarget::Cpu { model, features } => {
                validate_identifier("cpu model", model)?;
                for feature in features {
                    validate_identifier("cpu feature", feature)?;
                }
            }
        }
        if driver_major == 0 {
            return Err(TuningPromotionError::ZeroDriverMajor);
        }
        Ok(Self {
            provider: ProviderBinding::new(provider),
            device,
            driver_major,
        })
    }

    /// The Provider name.
    pub fn provider(&self) -> &str {
        self.provider.as_str()
    }

    /// The Device part.
    pub fn device(&self) -> &DeviceTarget {
        &self.device
    }

    /// The driver or runtime major version.
    pub fn driver_major(&self) -> u32 {
        self.driver_major
    }

    /// A stable, unambiguous key for the target, for logs and for keying
    /// stores. Features appear in sorted order, so their insertion order does
    /// not change the key.
    pub fn key(&self) -> String {
        let device = match &self.device {
            DeviceTarget::Accelerator { architecture } => format!("accelerator:{architecture}"),
            DeviceTarget::Cpu { model, features } => {
                let features = features.iter().map(String::as_str).collect::<Vec<_>>();
                format!("cpu:{model}[{}]", features.join(","))
            }
        };
        format!("{}/{device}/driver-{}", self.provider, self.driver_major)
    }
}

// ---------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------

/// The deployment's promotion policy. The minimum run count can only be raised
/// above [`DEFAULT_MIN_RUNS_PER_GENERATION`], and the guard tolerance can only
/// be lowered below [`DEFAULT_GUARD_TOLERANCE_PERMILLE`]. Both are checked at
/// construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PromotionPolicy {
    min_runs_per_generation: u32,
    guard_tolerance_permille: u32,
    max_peak_memory_bytes: Option<u64>,
    max_p95_latency_us: Option<u64>,
}

impl Default for PromotionPolicy {
    /// The owner defaults: 5 runs, a 2 percent tolerance, and no absolute
    /// budgets (the free-memory rule still applies).
    fn default() -> Self {
        Self {
            min_runs_per_generation: DEFAULT_MIN_RUNS_PER_GENERATION,
            guard_tolerance_permille: DEFAULT_GUARD_TOLERANCE_PERMILLE,
            max_peak_memory_bytes: None,
            max_p95_latency_us: None,
        }
    }
}

impl PromotionPolicy {
    /// Builds a policy, refusing any value that weakens an owner floor or ceiling.
    pub fn new(
        min_runs_per_generation: u32,
        guard_tolerance_permille: u32,
        max_peak_memory_bytes: Option<u64>,
        max_p95_latency_us: Option<u64>,
    ) -> Result<Self, TuningPromotionError> {
        if min_runs_per_generation < DEFAULT_MIN_RUNS_PER_GENERATION {
            return Err(TuningPromotionError::InvalidPolicy {
                reason: "minimum runs per generation cannot be below 5",
            });
        }
        if guard_tolerance_permille > DEFAULT_GUARD_TOLERANCE_PERMILLE {
            return Err(TuningPromotionError::InvalidPolicy {
                reason: "guard tolerance cannot be above 2 percent",
            });
        }
        Ok(Self {
            min_runs_per_generation,
            guard_tolerance_permille,
            max_peak_memory_bytes,
            max_p95_latency_us,
        })
    }

    /// The fewest runs each generation must have.
    pub fn min_runs_per_generation(&self) -> u32 {
        self.min_runs_per_generation
    }

    /// The tolerance on a significant guarded regression, in permille.
    pub fn guard_tolerance_permille(&self) -> u32 {
        self.guard_tolerance_permille
    }

    /// The absolute peak-memory budget of the candidate, if declared.
    pub fn max_peak_memory_bytes(&self) -> Option<u64> {
        self.max_peak_memory_bytes
    }

    /// The absolute p95 latency budget of the candidate, if declared.
    pub fn max_p95_latency_us(&self) -> Option<u64> {
        self.max_p95_latency_us
    }
}

/// The two observation windows that follow a promotion, in ticks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservationWindows {
    observation_ticks: u64,
    rollback_window_ticks: u64,
}

impl ObservationWindows {
    /// Builds the windows. The rollback window must be at least as long as the
    /// observation window, so every automatic rollback falls inside it.
    pub fn new(
        observation_ticks: u64,
        rollback_window_ticks: u64,
    ) -> Result<Self, TuningPromotionError> {
        if rollback_window_ticks < observation_ticks {
            return Err(TuningPromotionError::InvalidWindows {
                reason: "rollback window must be at least the observation window",
            });
        }
        Ok(Self {
            observation_ticks,
            rollback_window_ticks,
        })
    }

    /// The length of the window in which guarded metrics trigger a rollback.
    pub fn observation_ticks(&self) -> u64 {
        self.observation_ticks
    }

    /// The length of the window in which the previous generation is retained
    /// and a rollback is possible.
    pub fn rollback_window_ticks(&self) -> u64 {
        self.rollback_window_ticks
    }
}

// ---------------------------------------------------------------------
// Evidence
// ---------------------------------------------------------------------

/// A guarded metric (owner decision A3, "guarded metrics"). The set is fixed.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum GuardedMetric {
    Ttft,
    Tpot,
    P95Latency,
    PeakMemory,
    ErrorRate,
}

impl GuardedMetric {
    /// Every guarded metric, in the order regressions are reported.
    pub const ALL: [GuardedMetric; 5] = [
        GuardedMetric::Ttft,
        GuardedMetric::Tpot,
        GuardedMetric::P95Latency,
        GuardedMetric::PeakMemory,
        GuardedMetric::ErrorRate,
    ];
}

/// One guarded metric compared with the incumbent. `regression_permille` is
/// positive when the candidate is worse. `significant` says that the
/// regression's confidence interval excludes zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuardComparison {
    pub regression_permille: i32,
    pub significant: bool,
}

/// Every guarded metric compared with the incumbent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuardSet {
    pub ttft: GuardComparison,
    pub tpot: GuardComparison,
    pub p95_latency: GuardComparison,
    pub peak_memory: GuardComparison,
    pub error_rate: GuardComparison,
}

impl GuardSet {
    /// The comparison for `metric`.
    pub fn get(&self, metric: GuardedMetric) -> GuardComparison {
        match metric {
            GuardedMetric::Ttft => self.ttft,
            GuardedMetric::Tpot => self.tpot,
            GuardedMetric::P95Latency => self.p95_latency,
            GuardedMetric::PeakMemory => self.peak_memory,
            GuardedMetric::ErrorRate => self.error_rate,
        }
    }
}

/// The first guarded metric whose significant regression is beyond the
/// tolerance. A tolerance boundary is allowed: a regression equal to the
/// tolerance does not block.
fn guard_regression(guards: &GuardSet, tolerance_permille: u32) -> Option<(GuardedMetric, i32)> {
    GuardedMetric::ALL.into_iter().find_map(|metric| {
        let comparison = guards.get(metric);
        (comparison.significant
            && i64::from(comparison.regression_permille) > i64::from(tolerance_permille))
        .then_some((metric, comparison.regression_permille))
    })
}

/// Interleaved A/B evidence for one candidate generation against the incumbent
/// on a qualified workload. All quantities are integers, and the gain is in
/// permille (100 is 10 percent). The caller computes the gain and its 95 percent
/// lower bound (a bootstrap over the runs, which this module does not run).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbEvidence {
    /// Identity of this evidence. Presenting an id again is not new evidence.
    pub evidence_id: String,
    /// The target the measurements were taken on. Keys the decision.
    pub target: HardwareTarget,
    /// The qualified workload the measurements were taken on.
    pub workload_id: String,
    pub candidate: PreparedKernelGeneration,
    pub incumbent: PreparedKernelGeneration,
    /// Whether candidate and incumbent were run interleaved on the same host.
    pub interleaved: bool,
    pub candidate_runs: u32,
    pub incumbent_runs: u32,
    /// Relative gain on the primary latency metric, in permille. Positive is a gain.
    pub gain_permille: i32,
    /// Lower bound of the 95 percent interval of the gain, in permille. The
    /// gain counts only when this bound is above zero.
    pub gain_lower_bound_permille: i32,
    /// Whether the quality canary (correctness checks) passed.
    pub quality_canary_passed: bool,
    /// Guarded metrics against the incumbent.
    pub guards: GuardSet,
    /// Peak memory the candidate needs, in bytes.
    pub candidate_peak_memory_bytes: u64,
    /// p95 latency of the candidate, in microseconds.
    pub candidate_p95_latency_us: u64,
    /// Free device memory at load, in bytes. The candidate must fit in 90
    /// percent of it.
    pub free_device_memory_bytes: u64,
}

impl AbEvidence {
    /// The reason this evidence is not well formed, if it is not.
    fn malformed_reason(&self) -> Option<&'static str> {
        if !is_identifier(&self.evidence_id) {
            return Some("evidence id is not a valid identifier");
        }
        if !is_identifier(&self.workload_id) {
            return Some("workload id is not a valid identifier");
        }
        if self.candidate == self.incumbent {
            return Some("candidate and incumbent are the same generation");
        }
        if self.gain_lower_bound_permille > self.gain_permille {
            return Some("gain lower bound is above the gain");
        }
        None
    }
}

/// Whether `footprint_bytes` is at most 90 percent of `free_bytes` (owner
/// decision A3: "at most 90 % of the free device memory at load"). An overflow
/// in the comparison fails closed.
pub fn fits_free_memory_budget(footprint_bytes: u64, free_bytes: u64) -> bool {
    match (
        footprint_bytes.checked_mul(100),
        free_bytes.checked_mul(PREFILL_FREE_MEMORY_BUDGET_PERCENT),
    ) {
        (Some(footprint), Some(free)) => footprint <= free,
        _ => false,
    }
}

// ---------------------------------------------------------------------
// Decision
// ---------------------------------------------------------------------

/// Why a candidate is not promoted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RejectReason {
    /// The evidence is internally inconsistent. The reason names the problem.
    MalformedEvidence { reason: &'static str },
    /// The evidence was measured on another hardware target.
    TargetMismatch,
    /// The candidate and incumbent were not run interleaved.
    NotInterleaved,
    /// One of the generations has fewer runs than the policy requires.
    InsufficientRuns { required: u32, found: u32 },
    /// The quality canary (correctness) failed. No gain overrides this.
    QualityCanaryFailed,
    /// The candidate's peak memory is above the declared budget.
    PeakMemoryOverBudget { bytes: u64, budget_bytes: u64 },
    /// The candidate does not fit in 90 percent of the free device memory.
    FreeMemoryBudgetExceeded { bytes: u64, free_bytes: u64 },
    /// The candidate's p95 latency is above the declared budget.
    TailLatencyOverBudget { p95_us: u64, budget_us: u64 },
    /// A guarded metric regressed significantly beyond the tolerance.
    GuardedRegression {
        metric: GuardedMetric,
        regression_permille: i32,
        tolerance_permille: u32,
    },
    /// The gain's 95 percent interval includes zero.
    NotSignificant,
    /// The gain is significant but below the manual offer threshold (5 percent).
    GainBelowManualOffer { gain_permille: i32 },
    /// The candidate was rolled back earlier, and this evidence is not new.
    RePromotionBarred,
    /// The candidate is already the active generation.
    AlreadyActive,
    /// The evidence was measured against a generation other than the active
    /// one, so it says nothing about the gain over what is serving.
    IncumbentMismatch {
        active: PreparedKernelGeneration,
        measured_against: PreparedKernelGeneration,
    },
}

/// The outcome of a promotion decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PromotionDecision {
    /// A significant gain of at least 10 percent with no significant guarded
    /// regression. Promoted automatically on the target.
    AutoPromote,
    /// A significant gain from 5 percent to below 10 percent. Promoted only by
    /// an operator.
    OfferManual,
    /// Not promoted, for the given reason.
    Reject(RejectReason),
}

/// A decision and the evidence it was made on, recorded together.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromotionRecord {
    pub evidence: AbEvidence,
    pub decision: PromotionDecision,
    /// Whether the candidate became the active generation. False for
    /// [`decide_promotion`]. The controller sets it when it applies the decision.
    pub promoted: bool,
}

/// Decides one candidate from its evidence, on `current` target under `policy`.
/// Checks run in this order, and the first failure is the reason:
///
/// 1. the evidence is well formed;
/// 2. it was measured on `current` (evidence for another target never promotes);
/// 3. it was interleaved;
/// 4. both generations have the required runs;
/// 5. the quality canary passed;
/// 6. the candidate is within its absolute and free-memory budgets, and its
///    p95 latency is within its budget;
/// 7. no guarded metric regressed significantly beyond the tolerance;
/// 8. the gain is significant (its lower bound is above zero);
/// 9. the gain is in a band: at least 10 percent promotes, at least 5 percent
///    is offered for manual promotion, and less is rejected.
///
/// The gain is compared with the band boundaries exactly: 100 permille promotes
/// and 99 is offered; 50 is offered and 49 is rejected. A quality or budget
/// failure rejects whatever the gain is.
pub fn decide_promotion(
    evidence: &AbEvidence,
    current: &HardwareTarget,
    policy: &PromotionPolicy,
) -> PromotionRecord {
    let decision = decide(evidence, current, policy);
    PromotionRecord {
        evidence: evidence.clone(),
        decision,
        promoted: false,
    }
}

fn decide(
    evidence: &AbEvidence,
    current: &HardwareTarget,
    policy: &PromotionPolicy,
) -> PromotionDecision {
    if let Some(reason) = evidence.malformed_reason() {
        return PromotionDecision::Reject(RejectReason::MalformedEvidence { reason });
    }
    if evidence.target != *current {
        return PromotionDecision::Reject(RejectReason::TargetMismatch);
    }
    if !evidence.interleaved {
        return PromotionDecision::Reject(RejectReason::NotInterleaved);
    }
    let required = policy.min_runs_per_generation();
    let found = evidence.candidate_runs.min(evidence.incumbent_runs);
    if found < required {
        return PromotionDecision::Reject(RejectReason::InsufficientRuns { required, found });
    }
    if !evidence.quality_canary_passed {
        return PromotionDecision::Reject(RejectReason::QualityCanaryFailed);
    }
    if let Some(budget_bytes) = policy.max_peak_memory_bytes()
        && evidence.candidate_peak_memory_bytes > budget_bytes
    {
        return PromotionDecision::Reject(RejectReason::PeakMemoryOverBudget {
            bytes: evidence.candidate_peak_memory_bytes,
            budget_bytes,
        });
    }
    if !fits_free_memory_budget(
        evidence.candidate_peak_memory_bytes,
        evidence.free_device_memory_bytes,
    ) {
        return PromotionDecision::Reject(RejectReason::FreeMemoryBudgetExceeded {
            bytes: evidence.candidate_peak_memory_bytes,
            free_bytes: evidence.free_device_memory_bytes,
        });
    }
    if let Some(budget_us) = policy.max_p95_latency_us()
        && evidence.candidate_p95_latency_us > budget_us
    {
        return PromotionDecision::Reject(RejectReason::TailLatencyOverBudget {
            p95_us: evidence.candidate_p95_latency_us,
            budget_us,
        });
    }
    if let Some((metric, regression_permille)) =
        guard_regression(&evidence.guards, policy.guard_tolerance_permille())
    {
        return PromotionDecision::Reject(RejectReason::GuardedRegression {
            metric,
            regression_permille,
            tolerance_permille: policy.guard_tolerance_permille(),
        });
    }
    if evidence.gain_lower_bound_permille <= 0 {
        return PromotionDecision::Reject(RejectReason::NotSignificant);
    }
    if evidence.gain_permille >= AUTO_PROMOTE_MIN_PERMILLE {
        PromotionDecision::AutoPromote
    } else if evidence.gain_permille >= OFFER_MANUAL_MIN_PERMILLE {
        PromotionDecision::OfferManual
    } else {
        PromotionDecision::Reject(RejectReason::GainBelowManualOffer {
            gain_permille: evidence.gain_permille,
        })
    }
}

// ---------------------------------------------------------------------
// Automatic rollback and re-promotion bar (serve task 3.4)
// ---------------------------------------------------------------------

/// Why a promoted generation was rolled back.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RollbackReason {
    /// A guarded metric regressed significantly beyond the tolerance.
    GuardedRegression {
        metric: GuardedMetric,
        regression_permille: i32,
    },
    /// The correctness check of the observation failed.
    CorrectnessFailure,
    /// An operator asked for the rollback.
    OperatorRequest,
}

/// A rollback that was performed, with its reason and the evidence of the
/// promotion it undid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RollbackRecord {
    pub from: PreparedKernelGeneration,
    pub to: PreparedKernelGeneration,
    pub tick: u64,
    pub reason: RollbackReason,
    pub evidence_id: String,
}

/// One observation of the promoted generation, against the pre-promotion baseline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuardObservation {
    pub correctness_passed: bool,
    pub guards: GuardSet,
}

/// What an observation did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObservationOutcome {
    /// No generation is promoted, so there is nothing to observe.
    NotObserving,
    /// Inside the observation window, with no regression.
    Healthy,
    /// The observation window has ended. A regression seen now does not roll back
    /// automatically. It is reported, and an operator can still request a rollback
    /// within the rollback window.
    Closed { regression: Option<RollbackReason> },
    /// Inside the observation window, with a regression. The generation was rolled back.
    RolledBack(RollbackRecord),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Promotion {
    generation: PreparedKernelGeneration,
    tick: u64,
    evidence_id: String,
}

/// The promotion state of one hardware target: the active generation, the
/// generation retained for rollback, and the bar on re-promotion. Time is the
/// tick counter, advanced only by [`TargetPromotionController::advance`].
#[derive(Clone, Debug)]
pub struct TargetPromotionController {
    target: HardwareTarget,
    policy: PromotionPolicy,
    windows: ObservationWindows,
    now_tick: u64,
    active: PreparedKernelGeneration,
    promoted: Option<Promotion>,
    retained: Option<PreparedKernelGeneration>,
    barred: BTreeSet<PreparedKernelGeneration>,
    presented_evidence: BTreeSet<String>,
    decisions: Vec<PromotionRecord>,
    rollbacks: Vec<RollbackRecord>,
}

impl TargetPromotionController {
    /// Starts on `pinned`, the qualified generation that stays active until a
    /// promotion is applied.
    pub fn new(
        target: HardwareTarget,
        pinned: PreparedKernelGeneration,
        policy: PromotionPolicy,
        windows: ObservationWindows,
    ) -> Self {
        Self {
            target,
            policy,
            windows,
            now_tick: 0,
            active: pinned,
            promoted: None,
            retained: None,
            barred: BTreeSet::new(),
            presented_evidence: BTreeSet::new(),
            decisions: Vec::new(),
            rollbacks: Vec::new(),
        }
    }

    /// The target this controller promotes on.
    pub fn target(&self) -> &HardwareTarget {
        &self.target
    }

    /// The active generation.
    pub fn active(&self) -> PreparedKernelGeneration {
        self.active
    }

    /// The promotion policy this controller decides under.
    pub fn policy(&self) -> &PromotionPolicy {
        &self.policy
    }

    /// The current tick.
    pub fn now_tick(&self) -> u64 {
        self.now_tick
    }

    /// Every decision made, in order, each with its evidence.
    pub fn decisions(&self) -> &[PromotionRecord] {
        &self.decisions
    }

    /// Every rollback performed, in order.
    pub fn rollbacks(&self) -> &[RollbackRecord] {
        &self.rollbacks
    }

    /// Whether `generation` is barred from automatic re-promotion until new evidence.
    pub fn is_barred(&self, generation: PreparedKernelGeneration) -> bool {
        self.barred.contains(&generation)
    }

    /// Advances the tick counter by `ticks`.
    pub fn advance(&mut self, ticks: u64) -> Result<u64, TuningPromotionError> {
        self.now_tick = self
            .now_tick
            .checked_add(ticks)
            .ok_or(TuningPromotionError::ArithmeticOverflow)?;
        Ok(self.now_tick)
    }

    /// Decides `evidence` and applies the decision. An automatic promotion
    /// applies at once. An offer for manual promotion applies only when
    /// `operator_approves_manual` is true. A candidate that was rolled back is
    /// refused when the evidence id was presented before. The return value is
    /// the decision as recorded.
    pub fn submit(
        &mut self,
        evidence: AbEvidence,
        operator_approves_manual: bool,
    ) -> PromotionDecision {
        let candidate = evidence.candidate;
        let mut record = decide_promotion(&evidence, &self.target, &self.policy);
        if matches!(
            record.decision,
            PromotionDecision::AutoPromote | PromotionDecision::OfferManual
        ) {
            if candidate == self.active {
                record.decision = PromotionDecision::Reject(RejectReason::AlreadyActive);
            } else if evidence.incumbent != self.active {
                record.decision = PromotionDecision::Reject(RejectReason::IncumbentMismatch {
                    active: self.active,
                    measured_against: evidence.incumbent,
                });
            } else if self.barred.contains(&candidate)
                && self.presented_evidence.contains(&evidence.evidence_id)
            {
                record.decision = PromotionDecision::Reject(RejectReason::RePromotionBarred);
            }
        }
        let evidence_id = evidence.evidence_id.clone();
        self.presented_evidence.insert(evidence_id.clone());
        let promote = match record.decision {
            PromotionDecision::AutoPromote => true,
            PromotionDecision::OfferManual => operator_approves_manual,
            PromotionDecision::Reject(_) => false,
        };
        if promote {
            self.promote(candidate, evidence_id);
            self.barred.remove(&candidate);
            record.promoted = true;
        }
        let decision = record.decision;
        self.decisions.push(record);
        decision
    }

    fn promote(&mut self, candidate: PreparedKernelGeneration, evidence_id: String) {
        self.retained = Some(self.active);
        self.active = candidate;
        self.promoted = Some(Promotion {
            generation: candidate,
            tick: self.now_tick,
            evidence_id,
        });
    }

    /// Continues from `generation`, put in force by something else than this
    /// controller: the promotion in progress ends, and with it its rollback.
    /// Bars, decisions and rollbacks stay. Does nothing if it is active.
    pub fn continue_from(&mut self, generation: PreparedKernelGeneration) {
        if generation != self.active {
            self.active = generation;
            self.promoted = None;
            self.retained = None;
        }
    }

    /// Feeds one observation of the promoted generation. A correctness failure or
    /// a significant regression beyond the tolerance, seen inside the observation
    /// window, rolls the generation back to the retained one and bars it from
    /// automatic re-promotion until new evidence is presented. An observation
    /// after the window is reported as [`ObservationOutcome::Closed`] and changes
    /// nothing.
    pub fn observe(
        &mut self,
        observation: &GuardObservation,
    ) -> Result<ObservationOutcome, TuningPromotionError> {
        let Some(promotion) = self.promoted.as_ref() else {
            return Ok(ObservationOutcome::NotObserving);
        };
        let deadline = promotion
            .tick
            .checked_add(self.windows.observation_ticks())
            .ok_or(TuningPromotionError::ArithmeticOverflow)?;
        let regression = regression_in(observation, self.policy.guard_tolerance_permille());
        if self.now_tick > deadline {
            return Ok(ObservationOutcome::Closed { regression });
        }
        match regression {
            None => Ok(ObservationOutcome::Healthy),
            Some(reason) => self.roll_back(reason).map(ObservationOutcome::RolledBack),
        }
    }

    /// Rolls the promoted generation back on an operator request, while the
    /// rollback window is open.
    pub fn request_rollback(&mut self) -> Result<RollbackRecord, TuningPromotionError> {
        self.roll_back(RollbackReason::OperatorRequest)
    }

    fn roll_back(
        &mut self,
        reason: RollbackReason,
    ) -> Result<RollbackRecord, TuningPromotionError> {
        let promotion = self
            .promoted
            .as_ref()
            .ok_or(TuningPromotionError::NothingToRollBack)?;
        let to = self
            .retained
            .ok_or(TuningPromotionError::NothingToRollBack)?;
        let deadline = promotion
            .tick
            .checked_add(self.windows.rollback_window_ticks())
            .ok_or(TuningPromotionError::ArithmeticOverflow)?;
        if self.now_tick > deadline {
            return Err(TuningPromotionError::RollbackWindowExpired {
                tick: self.now_tick,
                deadline,
            });
        }
        let from = self.active;
        let record = RollbackRecord {
            from,
            to,
            tick: self.now_tick,
            reason,
            evidence_id: promotion.evidence_id.clone(),
        };
        self.promoted = None;
        self.barred.insert(from);
        self.active = to;
        self.retained = None;
        self.rollbacks.push(record.clone());
        Ok(record)
    }
}

/// The reason an observation counts as a regression, if it does.
fn regression_in(
    observation: &GuardObservation,
    tolerance_permille: u32,
) -> Option<RollbackReason> {
    if !observation.correctness_passed {
        return Some(RollbackReason::CorrectnessFailure);
    }
    guard_regression(&observation.guards, tolerance_permille).map(
        |(metric, regression_permille)| RollbackReason::GuardedRegression {
            metric,
            regression_permille,
        },
    )
}

// ---------------------------------------------------------------------
// Admission of an external recommendation (autotuning tasks 3.1 and 3.3)
// ---------------------------------------------------------------------

/// A detached signature, carried beside the payload it covers. The signature
/// is identified by its signer key and the digest it signs. Checking the
/// signature is the caller's job, through [`DetachedSignatureCheck`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetachedSignature {
    pub signer_key_id: String,
    /// The digest that was signed, as `sha256:<hex>`. It must equal the payload digest.
    pub signed_digest: String,
}

/// Verifies a detached signature. Injected so this module carries no crypto
/// dependency. A production implementation checks the signature bytes against the
/// trusted key of `signer_key_id`.
pub trait DetachedSignatureCheck {
    /// Whether the signature by `signer_key_id` over `signed_digest` is valid.
    fn verifies(&self, signer_key_id: &str, signed_digest: &str) -> bool;
}

/// An externally produced recommendation: a candidate generation for one target,
/// with the revision it was produced against. It is inert data. It names no
/// execution authority, and a non-empty `requested_privileges` is itself a
/// rejection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalRecommendation {
    pub recommendation_id: String,
    pub target: HardwareTarget,
    pub generation: PreparedKernelGeneration,
    /// The generation the campaign was run against.
    pub based_on_generation: PreparedKernelGeneration,
    /// The digest of the canonical payload, as `sha256:<hex>`. Admission
    /// recomputes it with [`ExternalRecommendation::canonical_digest`] and
    /// refuses a recommendation whose fields do not hash to it, so a signature
    /// over this digest covers the fields that admission acts on.
    pub payload_digest: String,
    pub signature: Option<DetachedSignature>,
    /// Execution privileges the recommendation asks for. Must be empty.
    pub requested_privileges: BTreeSet<String>,
}

impl ExternalRecommendation {
    /// The digest of the fields admission acts on, as `sha256:<hex>`: the
    /// recommendation id, the hardware target, the candidate and base
    /// generations and the requested privileges. Every field is length-prefixed
    /// under a domain tag, so two different payloads never share an encoding,
    /// and the privileges are hashed in sorted order. The digest and the
    /// signature are not part of the payload.
    pub fn canonical_digest(&self) -> String {
        fn field(hasher: &mut Sha256, bytes: &[u8]) {
            hasher.update((bytes.len() as u64).to_be_bytes());
            hasher.update(bytes);
        }
        let mut hasher = Sha256::new();
        field(&mut hasher, b"magnetar.external-recommendation.v1");
        field(&mut hasher, self.recommendation_id.as_bytes());
        field(&mut hasher, self.target.key().as_bytes());
        field(&mut hasher, &self.generation.value().to_be_bytes());
        field(&mut hasher, &self.based_on_generation.value().to_be_bytes());
        hasher.update((self.requested_privileges.len() as u64).to_be_bytes());
        for privilege in &self.requested_privileges {
            field(&mut hasher, privilege.as_bytes());
        }
        let digest = hasher.finalize();
        let mut text = String::from("sha256:");
        for byte in digest {
            text.push_str(&format!("{byte:02x}"));
        }
        text
    }
}

/// What admission checks against.
pub struct AdmissionContext<'a> {
    /// The hardware target of this Runtime.
    pub current_target: &'a HardwareTarget,
    /// The current qualified generation. It is the one that continues on rejection.
    pub current_generation: PreparedKernelGeneration,
    /// Signer keys the operator trusts.
    pub trusted_signers: &'a BTreeSet<String>,
    /// Signer keys that have been revoked.
    pub revoked_signers: &'a BTreeSet<String>,
    /// Recommendation ids that have been revoked.
    pub revoked_recommendations: &'a BTreeSet<String>,
    /// Verifies the detached signature.
    pub signature_check: &'a dyn DetachedSignatureCheck,
}

/// A named reason an external recommendation is not admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdmissionRejection {
    /// A field is empty or outside the identifier alphabet.
    Malformed { field: &'static str },
    /// The recommendation id is revoked.
    RecommendationRevoked,
    /// The payload digest is not the digest of the recommendation's fields, so
    /// the signature does not cover what admission would act on.
    PayloadDigestMismatch,
    /// The recommendation carries no signature.
    Unsigned,
    /// The signer key is revoked.
    SignerRevoked,
    /// The signer key is not trusted.
    SignerUntrusted,
    /// The signature covers a digest other than the payload digest.
    SignedDigestMismatch,
    /// The signature does not verify.
    SignatureNotVerified,
    /// The recommendation asks for an execution privilege.
    ExecutionPrivilegeRequested { privilege: String },
    /// The recommendation was produced for another hardware target.
    TargetMismatch,
    /// The campaign ran against an older generation than the current one.
    Stale {
        based_on: PreparedKernelGeneration,
        current: PreparedKernelGeneration,
    },
    /// The campaign claims a generation newer than the Runtime has.
    BasedOnFutureGeneration {
        based_on: PreparedKernelGeneration,
        current: PreparedKernelGeneration,
    },
}

/// The result of admitting a recommendation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdmissionOutcome {
    /// Admitted. The candidate becomes eligible for an A/B comparison with
    /// [`decide_promotion`]. It is not active, and admission grants no execution
    /// privilege.
    Accepted {
        recommendation_id: String,
        generation: PreparedKernelGeneration,
    },
    /// Not admitted. `continuing` is the current qualified generation, which
    /// stays in use.
    Rejected {
        reason: AdmissionRejection,
        continuing: PreparedKernelGeneration,
    },
}

/// Admits or rejects an external recommendation. Checks run in this order, and
/// the first failure is the rejection: well-formed fields, not revoked, signed by a
/// trusted and unrevoked signer over the payload digest, verified, no execution
/// privilege, the current target, not stale and not from the future.
pub fn admit_recommendation(
    recommendation: &ExternalRecommendation,
    context: &AdmissionContext<'_>,
) -> AdmissionOutcome {
    match check_admission(recommendation, context) {
        Ok(()) => AdmissionOutcome::Accepted {
            recommendation_id: recommendation.recommendation_id.clone(),
            generation: recommendation.generation,
        },
        Err(reason) => AdmissionOutcome::Rejected {
            reason,
            continuing: context.current_generation,
        },
    }
}

fn check_admission(
    recommendation: &ExternalRecommendation,
    context: &AdmissionContext<'_>,
) -> Result<(), AdmissionRejection> {
    if !is_identifier(&recommendation.recommendation_id) {
        return Err(AdmissionRejection::Malformed {
            field: "recommendation id",
        });
    }
    if !is_identifier(&recommendation.payload_digest) {
        return Err(AdmissionRejection::Malformed {
            field: "payload digest",
        });
    }
    if context
        .revoked_recommendations
        .contains(&recommendation.recommendation_id)
    {
        return Err(AdmissionRejection::RecommendationRevoked);
    }
    let signature = recommendation
        .signature
        .as_ref()
        .ok_or(AdmissionRejection::Unsigned)?;
    if context.revoked_signers.contains(&signature.signer_key_id) {
        return Err(AdmissionRejection::SignerRevoked);
    }
    if !context.trusted_signers.contains(&signature.signer_key_id) {
        return Err(AdmissionRejection::SignerUntrusted);
    }
    if signature.signed_digest != recommendation.payload_digest {
        return Err(AdmissionRejection::SignedDigestMismatch);
    }
    if !context
        .signature_check
        .verifies(&signature.signer_key_id, &signature.signed_digest)
    {
        return Err(AdmissionRejection::SignatureNotVerified);
    }
    if let Some(privilege) = recommendation.requested_privileges.iter().next() {
        return Err(AdmissionRejection::ExecutionPrivilegeRequested {
            privilege: privilege.clone(),
        });
    }
    if recommendation.target != *context.current_target {
        return Err(AdmissionRejection::TargetMismatch);
    }
    if context
        .current_generation
        .is_newer_than(recommendation.based_on_generation)
    {
        return Err(AdmissionRejection::Stale {
            based_on: recommendation.based_on_generation,
            current: context.current_generation,
        });
    }
    if recommendation
        .based_on_generation
        .is_newer_than(context.current_generation)
    {
        return Err(AdmissionRejection::BasedOnFutureGeneration {
            based_on: recommendation.based_on_generation,
            current: context.current_generation,
        });
    }
    // Last, so a tampered field is still named by its own check when it has one.
    // A signature is trusted only over the digest of the fields acted on.
    if recommendation.canonical_digest() != recommendation.payload_digest {
        return Err(AdmissionRejection::PayloadDigestMismatch);
    }
    Ok(())
}
