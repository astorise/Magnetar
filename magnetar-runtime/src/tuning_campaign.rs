//! Bounded, off-path autotuning campaigns (`run-bounded-external-autotuning`
//! task 2.1, C06).
//!
//! A campaign is a gate in front of the live kernel promotion of one operator
//! (`Runtime::start_tuning_campaign`). It walks a list of delivered bundles:
//! for each, qualifying A/B evidence, then a canary over tail latency. Only
//! then is the last evidence submitted to the promotion, which alone decides
//! and pins. The caller measures: nothing here runs a benchmark, spawns a
//! thread, reads a clock or is called on a token step.
//!
//! - **Budgets.** Candidate evaluations (one per evidence round), compute
//!   ticks, memory bytes and wall ticks, each exceeded when `used > budget`.
//!   Charges are enforced at the next step. Wall ticks are the ticks of the
//!   operator's promotions since the start.
//! - **Hysteresis.** `hysteresis_rounds` consecutive qualifying rounds
//!   (automatic or manual offer). A round that does not qualify drops the
//!   candidate.
//! - **Canary.** A tail latency beyond the policy's guard tolerance stops the
//!   campaign. A sample exactly at the tolerance does not.
//! - **Not comparable.** A candidate that gives other tokens, or that the
//!   workload never runs, is dropped like one that does not qualify. In its
//!   canary it stops the campaign.
//! - **Cool-down.** After a promotion by the campaign, canary windows before
//!   `promotion + cooldown_ticks` are not counted.
//! - **Outside changes.** The campaign stops if what serves changes and it did
//!   not do it, or if the candidate whose turn it is was revoked or released.
//!   It does not skip such a candidate: the list the caller gave no longer
//!   stands, and a new start says which one is gone.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::KernelPromotionError;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_source::{KernelBundleIdentity, signed_digest_string};
use crate::tuning_promotion::{
    AbEvidence, HardwareTarget, PromotionDecision, PromotionPolicy, PromotionRecord, RejectReason,
    decide_promotion,
};
use std::fmt;

/// The explicit budgets of one campaign. Every value must be at least 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CampaignBudget {
    max_candidate_evaluations: u32,
    max_compute_ticks: u64,
    max_memory_bytes: u64,
    max_wall_ticks: u64,
}

impl CampaignBudget {
    /// Builds the budget, refusing any zero value.
    pub fn new(
        max_candidate_evaluations: u32,
        max_compute_ticks: u64,
        max_memory_bytes: u64,
        max_wall_ticks: u64,
    ) -> Result<Self, TuningCampaignError> {
        for (field, value) in [
            (
                "candidate evaluations",
                u64::from(max_candidate_evaluations),
            ),
            ("compute ticks", max_compute_ticks),
            ("memory bytes", max_memory_bytes),
            ("wall ticks", max_wall_ticks),
        ] {
            if value == 0 {
                return Err(TuningCampaignError::InvalidBudget { field });
            }
        }
        Ok(Self {
            max_candidate_evaluations,
            max_compute_ticks,
            max_memory_bytes,
            max_wall_ticks,
        })
    }

    /// The most evidence rounds the campaign may submit, and so the most
    /// candidates it may list.
    pub fn max_candidate_evaluations(&self) -> u32 {
        self.max_candidate_evaluations
    }

    /// The most compute ticks the campaign may charge.
    pub fn max_compute_ticks(&self) -> u64 {
        self.max_compute_ticks
    }

    /// The most memory bytes the campaign may charge in total.
    pub fn max_memory_bytes(&self) -> u64 {
        self.max_memory_bytes
    }

    /// The most ticks the campaign may span, measured from its start.
    pub fn max_wall_ticks(&self) -> u64 {
        self.max_wall_ticks
    }
}

/// The behaviour of a campaign that is not the budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CampaignConfig {
    hysteresis_rounds: u32,
    cooldown_ticks: u64,
    canary_windows: u32,
    operator_approves_manual: bool,
}

impl CampaignConfig {
    /// Builds the configuration. `hysteresis_rounds` and `canary_windows` must
    /// be at least 1. A zero cool-down is allowed.
    pub fn new(
        hysteresis_rounds: u32,
        cooldown_ticks: u64,
        canary_windows: u32,
        operator_approves_manual: bool,
    ) -> Result<Self, TuningCampaignError> {
        if hysteresis_rounds == 0 {
            return Err(TuningCampaignError::InvalidConfig {
                reason: "hysteresis needs at least one qualifying round",
            });
        }
        if canary_windows == 0 {
            return Err(TuningCampaignError::InvalidConfig {
                reason: "the canary needs at least one window",
            });
        }
        Ok(Self {
            hysteresis_rounds,
            cooldown_ticks,
            canary_windows,
            operator_approves_manual,
        })
    }

    /// Consecutive qualifying rounds needed before the canary starts.
    pub fn hysteresis_rounds(&self) -> u32 {
        self.hysteresis_rounds
    }

    /// Ticks after a promotion before another promotion may apply.
    pub fn cooldown_ticks(&self) -> u64 {
        self.cooldown_ticks
    }

    /// Canary windows that must pass before a promotion.
    pub fn canary_windows(&self) -> u32 {
        self.canary_windows
    }

    /// Whether an operator has approved manual promotion of 5 to 10 percent offers.
    pub fn operator_approves_manual(&self) -> bool {
        self.operator_approves_manual
    }
}

/// One tail-latency sample of a canary window: the candidate's p95 and the
/// incumbent's p95 measured in the same window, in microseconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CanarySample {
    pub candidate_p95_us: u64,
    pub incumbent_p95_us: u64,
}

/// Which budget a campaign ran out of.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetDimension {
    CandidateEvaluations,
    ComputeTicks,
    MemoryBytes,
    WallTicks,
}

/// Why a campaign stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    /// The canary's tail latency regressed beyond the tolerance.
    CanaryTailRegression {
        candidate_p95_us: u64,
        incumbent_p95_us: u64,
    },
    /// In its canary, the candidate at `index` gave other tokens than what
    /// serves, or never ran.
    CanaryNotComparable { index: usize },
    /// The promotion refused a candidate that the campaign had found
    /// qualifying: a fail-closed backstop.
    ControllerRefused { reason: RejectReason },
    /// A swap, a revocation, a rollback or a promotion on other evidence
    /// changed what serves.
    ServingChanged,
    /// The candidate at `index` was revoked.
    CandidateRevoked { index: usize },
    /// The candidate at `index` was released: it must be delivered again.
    CandidateReleased { index: usize },
}

/// The phase of a campaign. Only `Evaluating` and `Canary` are running; the
/// others are terminal. `index` is into the candidates of the report.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CampaignPhase {
    /// Collecting evidence; `qualifying` is the current consecutive streak.
    Evaluating {
        index: usize,
        qualifying: u32,
    },
    /// The candidate met the hysteresis; `passed_windows` canary windows have
    /// passed so far.
    Canary {
        index: usize,
        passed_windows: u32,
    },
    /// Every candidate was considered.
    Completed,
    /// The candidate qualified only as a manual offer and no operator approved it.
    AwaitingOperator {
        index: usize,
    },
    Stopped(StopReason),
    /// A budget was exceeded.
    Exhausted(BudgetDimension),
    /// The caller ended it.
    Ended,
}

impl CampaignPhase {
    fn name(&self) -> &'static str {
        match self {
            Self::Evaluating { .. } => "evaluating",
            Self::Canary { .. } => "canary",
            Self::Completed => "completed",
            Self::AwaitingOperator { .. } => "awaiting operator",
            Self::Stopped(_) => "stopped",
            Self::Exhausted(_) => "exhausted",
            Self::Ended => "ended",
        }
    }

    /// Whether the campaign still has something to measure.
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Evaluating { .. } | Self::Canary { .. })
    }
}

/// What the campaign has spent so far.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CampaignUsage {
    pub candidate_evaluations: u32,
    pub compute_ticks: u64,
    pub memory_bytes: u64,
    /// Ticks since the campaign started.
    pub wall_ticks: u64,
}

/// The campaign of one operator, running or over.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningCampaignReport {
    pub phase: CampaignPhase,
    pub usage: CampaignUsage,
    pub budget: CampaignBudget,
    pub candidates: Vec<KernelBundleIdentity>,
}

/// A refused start or step. A budget that is exceeded is a phase, not an error.
#[derive(Clone, Debug, PartialEq)]
pub enum TuningCampaignError {
    /// What the operator's promotion refused: not started, held, or a
    /// candidate it could not pin.
    Promotion(KernelPromotionError),
    NoCampaign,
    AlreadyRunning,
    EmptyCandidateList,
    TooManyCandidates {
        count: usize,
        max: u32,
    },
    DuplicateCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    /// The bundle was never delivered for the operator.
    UndeliveredCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    RevokedCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    ReleasedCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    /// The candidate was prepared by another Provider, or for another
    /// architecture, than the target's: `reason` says which.
    ElsewhereCandidate {
        bundle: Box<KernelBundleIdentity>,
        reason: Box<KernelPromotionError>,
    },
    /// The candidate was rolled back: only new evidence can promote it.
    BarredCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    ServingCandidate {
        bundle: Box<KernelBundleIdentity>,
    },
    InvalidBudget {
        field: &'static str,
    },
    InvalidConfig {
        reason: &'static str,
    },
    /// The evidence is for a different candidate than the one under evaluation.
    CandidateMismatch {
        expected: PreparedKernelGeneration,
        found: PreparedKernelGeneration,
    },
    /// The evidence was measured against a generation that does not serve.
    IncumbentMismatch {
        active: PreparedKernelGeneration,
        measured_against: PreparedKernelGeneration,
    },
    /// The step does not apply in the current phase.
    InvalidPhase {
        phase: &'static str,
        step: &'static str,
    },
    /// The campaign is over and takes no more steps.
    Finished {
        phase: &'static str,
    },
    ArithmeticOverflow,
}

impl fmt::Display for TuningCampaignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let named = |bundle: &KernelBundleIdentity| signed_digest_string(bundle.manifest_digest());
        match self {
            Self::Promotion(error) => write!(f, "{error}"),
            Self::NoCampaign => f.write_str("the operator has no tuning campaign"),
            Self::AlreadyRunning => f.write_str("a tuning campaign is running for the operator"),
            Self::EmptyCandidateList => f.write_str("a campaign needs at least one candidate"),
            Self::TooManyCandidates { count, max } => {
                write!(f, "{count} candidates exceed the budget of {max}")
            }
            Self::DuplicateCandidate { bundle } => {
                write!(f, "candidate {} is listed twice", named(bundle))
            }
            Self::UndeliveredCandidate { bundle } => write!(
                f,
                "candidate {} was not delivered for the operator",
                named(bundle)
            ),
            Self::RevokedCandidate { bundle } => {
                write!(f, "candidate {} is revoked", named(bundle))
            }
            Self::ReleasedCandidate { bundle } => {
                write!(f, "candidate {} is released", named(bundle))
            }
            Self::ElsewhereCandidate { bundle, reason } => {
                write!(f, "candidate {}: {reason}", named(bundle))
            }
            Self::BarredCandidate { bundle } => {
                write!(f, "candidate {} is barred", named(bundle))
            }
            Self::ServingCandidate { bundle } => {
                write!(f, "candidate {} already serves", named(bundle))
            }
            Self::InvalidBudget { field } => write!(f, "budget for {field} must be at least 1"),
            Self::InvalidConfig { reason } => write!(f, "invalid campaign config: {reason}"),
            Self::CandidateMismatch { expected, found } => write!(
                f,
                "evidence for candidate {} but candidate {} is under evaluation",
                found.value(),
                expected.value()
            ),
            Self::IncumbentMismatch {
                active,
                measured_against,
            } => write!(
                f,
                "evidence measured against {} but generation {} serves",
                measured_against.value(),
                active.value()
            ),
            Self::InvalidPhase { phase, step } => {
                write!(f, "{step} does not apply while the campaign is {phase}")
            }
            Self::Finished { phase } => {
                write!(f, "the campaign is {phase} and takes no more steps")
            }
            Self::ArithmeticOverflow => f.write_str("campaign arithmetic overflowed"),
        }
    }
}

impl std::error::Error for TuningCampaignError {}

impl From<KernelPromotionError> for TuningCampaignError {
    fn from(error: KernelPromotionError) -> Self {
        Self::Promotion(error)
    }
}

/// Whether a canary sample regresses beyond `tolerance_permille`. The check is
/// `candidate * 1000 > incumbent * (1000 + tolerance)`, so a candidate exactly
/// at the tolerance does not regress. An overflow fails closed.
fn tail_regressed(sample: CanarySample, tolerance_permille: u32) -> bool {
    let limit_permille = 1000_u64.checked_add(u64::from(tolerance_permille));
    let bound = limit_permille.and_then(|limit| sample.incumbent_p95_us.checked_mul(limit));
    let candidate = sample.candidate_p95_us.checked_mul(1000);
    match (bound, candidate) {
        (Some(bound), Some(candidate)) => candidate > bound,
        _ => true,
    }
}

/// The state of one campaign. It decides nothing about what serves: the
/// promotion it gates does.
#[derive(Clone, Debug)]
pub(crate) struct TuningCampaign {
    /// Of no other campaign of this process, whatever its Runtime.
    number: u64,
    candidates: Vec<(KernelBundleIdentity, PreparedKernelGeneration)>,
    budget: CampaignBudget,
    config: CampaignConfig,
    phase: CampaignPhase,
    usage: CampaignUsage,
    start_tick: u64,
    /// What served when the campaign started, or what it promoted since.
    incumbent: PreparedKernelGeneration,
    last_promotion_tick: Option<u64>,
    last_evidence: Option<AbEvidence>,
}

/// Whose turn it is, for a [`crate::KernelTuner`].
pub(crate) struct TuningTurn {
    /// The campaign's [`TuningCampaign::number`].
    pub(crate) campaign: u64,
    pub(crate) phase: CampaignPhase,
    /// `None` once the campaign is over.
    pub(crate) candidate: Option<KernelBundleIdentity>,
}

impl TuningCampaign {
    /// `candidates` are not empty, within the budget and distinct.
    pub(crate) fn new(
        candidates: Vec<(KernelBundleIdentity, PreparedKernelGeneration)>,
        budget: CampaignBudget,
        config: CampaignConfig,
        now: u64,
        incumbent: PreparedKernelGeneration,
    ) -> Self {
        static STARTED: AtomicU64 = AtomicU64::new(0);
        Self {
            number: STARTED.fetch_add(1, Ordering::Relaxed),
            candidates,
            budget,
            config,
            phase: CampaignPhase::Evaluating {
                index: 0,
                qualifying: 0,
            },
            usage: CampaignUsage::default(),
            start_tick: now,
            incumbent,
            last_promotion_tick: None,
            last_evidence: None,
        }
    }

    pub(crate) fn number(&self) -> u64 {
        self.number
    }

    pub(crate) fn phase(&self) -> CampaignPhase {
        self.phase
    }

    pub(crate) fn config(&self) -> CampaignConfig {
        self.config
    }

    pub(crate) fn incumbent(&self) -> PreparedKernelGeneration {
        self.incumbent
    }

    pub(crate) fn report(&self) -> TuningCampaignReport {
        TuningCampaignReport {
            phase: self.phase,
            usage: self.usage,
            budget: self.budget,
            candidates: self
                .candidates
                .iter()
                .map(|(bundle, _)| bundle.clone())
                .collect(),
        }
    }

    /// The candidate whose turn it is, while the campaign runs.
    pub(crate) fn current(&self) -> Option<(usize, &KernelBundleIdentity)> {
        match self.phase {
            CampaignPhase::Evaluating { index, .. } | CampaignPhase::Canary { index, .. } => {
                Some((index, &self.candidates[index].0))
            }
            _ => None,
        }
    }

    /// The tick from which a canary window counts again.
    pub(crate) fn cooldown_gate_tick(&self) -> Option<u64> {
        self.last_promotion_tick
            .map(|tick| tick.saturating_add(self.config.cooldown_ticks))
    }

    /// A terminal campaign stays as it is.
    pub(crate) fn stop(&mut self, reason: StopReason) {
        self.finish(CampaignPhase::Stopped(reason));
    }

    fn finish(&mut self, phase: CampaignPhase) {
        if self.phase.is_running() {
            self.phase = phase;
            self.last_evidence = None;
        }
    }

    pub(crate) fn end(&mut self) -> Result<(), TuningCampaignError> {
        self.ensure_running()?;
        self.finish(CampaignPhase::Ended);
        Ok(())
    }

    /// Exhausts a running campaign whose budget is over, checked in the order
    /// candidate evaluations, compute, memory, wall.
    pub(crate) fn refresh_budget(&mut self, now: u64) {
        if !self.phase.is_running() {
            return;
        }
        self.usage.wall_ticks = now.saturating_sub(self.start_tick);
        let (usage, budget) = (self.usage, self.budget);
        let exhausted = if usage.candidate_evaluations > budget.max_candidate_evaluations {
            BudgetDimension::CandidateEvaluations
        } else if usage.compute_ticks > budget.max_compute_ticks {
            BudgetDimension::ComputeTicks
        } else if usage.memory_bytes > budget.max_memory_bytes {
            BudgetDimension::MemoryBytes
        } else if usage.wall_ticks > budget.max_wall_ticks {
            BudgetDimension::WallTicks
        } else {
            return;
        };
        self.finish(CampaignPhase::Exhausted(exhausted));
    }

    /// Records what a step spent. A charge alone never stops the campaign.
    pub(crate) fn charge(
        &mut self,
        compute_ticks: u64,
        memory_bytes: u64,
    ) -> Result<(), TuningCampaignError> {
        self.ensure_running()?;
        let add = |used: u64, more| {
            used.checked_add(more)
                .ok_or(TuningCampaignError::ArithmeticOverflow)
        };
        let compute_ticks = add(self.usage.compute_ticks, compute_ticks)?;
        self.usage.memory_bytes = add(self.usage.memory_bytes, memory_bytes)?;
        self.usage.compute_ticks = compute_ticks;
        Ok(())
    }

    /// One evidence round for the candidate under evaluation.
    pub(crate) fn submit_evidence(
        &mut self,
        now: u64,
        evidence: AbEvidence,
        target: &HardwareTarget,
        policy: &PromotionPolicy,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.ensure_running()?;
        self.refresh_budget(now);
        if !self.phase.is_running() {
            return Ok(self.phase);
        }
        let CampaignPhase::Evaluating { index, qualifying } = self.phase else {
            return Err(self.invalid_phase("submit_evidence"));
        };
        let expected = self.candidates[index].1;
        if evidence.candidate != expected {
            return Err(TuningCampaignError::CandidateMismatch {
                expected,
                found: evidence.candidate,
            });
        }
        if evidence.incumbent != self.incumbent {
            return Err(TuningCampaignError::IncumbentMismatch {
                active: self.incumbent,
                measured_against: evidence.incumbent,
            });
        }
        self.usage.candidate_evaluations = self.usage.candidate_evaluations.saturating_add(1);
        self.refresh_budget(now);
        if !self.phase.is_running() {
            return Ok(self.phase);
        }

        match decide_promotion(&evidence, target, policy).decision {
            PromotionDecision::AutoPromote | PromotionDecision::OfferManual => {
                let qualifying = qualifying.saturating_add(1);
                self.last_evidence = Some(evidence);
                self.phase = if qualifying >= self.config.hysteresis_rounds {
                    CampaignPhase::Canary {
                        index,
                        passed_windows: 0,
                    }
                } else {
                    CampaignPhase::Evaluating { index, qualifying }
                };
            }
            PromotionDecision::Reject(_) => {
                self.last_evidence = None;
                self.phase = self.after(index);
            }
        }
        Ok(self.phase)
    }

    /// The candidate under evaluation cannot be compared with what serves, and
    /// measuring it again would not change that.
    pub(crate) fn drop_candidate(&mut self) {
        match self.phase {
            CampaignPhase::Evaluating { index, .. } => {
                self.last_evidence = None;
                self.phase = self.after(index);
            }
            CampaignPhase::Canary { index, .. } => {
                self.stop(StopReason::CanaryNotComparable { index });
            }
            _ => {}
        }
    }

    /// One canary window. Returns the evidence to submit to the promotion once
    /// every window has passed; [`Self::decided`] then takes its answer.
    pub(crate) fn observe_canary(
        &mut self,
        now: u64,
        sample: CanarySample,
        tolerance_permille: u32,
    ) -> Result<Option<AbEvidence>, TuningCampaignError> {
        self.ensure_running()?;
        self.refresh_budget(now);
        if !self.phase.is_running() {
            return Ok(None);
        }
        let CampaignPhase::Canary {
            index,
            passed_windows,
        } = self.phase
        else {
            return Err(self.invalid_phase("observe_canary"));
        };
        if tail_regressed(sample, tolerance_permille) {
            self.stop(StopReason::CanaryTailRegression {
                candidate_p95_us: sample.candidate_p95_us,
                incumbent_p95_us: sample.incumbent_p95_us,
            });
            return Ok(None);
        }
        if self.cooldown_gate_tick().is_some_and(|gate| now < gate) {
            return Ok(None);
        }
        let passed_windows = passed_windows.saturating_add(1);
        if passed_windows < self.config.canary_windows {
            self.phase = CampaignPhase::Canary {
                index,
                passed_windows,
            };
            return Ok(None);
        }
        Ok(self.last_evidence.clone())
    }

    /// What the promotion answered to the evidence of a passed canary, and what
    /// serves since.
    pub(crate) fn decided(
        &mut self,
        now: u64,
        record: &PromotionRecord,
        serving: PreparedKernelGeneration,
    ) {
        let CampaignPhase::Canary { index, .. } = self.phase else {
            return;
        };
        if record.promoted {
            self.incumbent = serving;
            self.last_promotion_tick = Some(now);
            self.last_evidence = None;
            self.phase = self.after(index);
        } else {
            match record.decision {
                PromotionDecision::Reject(reason) => {
                    self.stop(StopReason::ControllerRefused { reason });
                }
                // The real path sets `promoted` for an automatic promotion, so
                // this arm is reached only by a hand-built record that says the
                // promotion was not applied. It must not wait for an operator.
                PromotionDecision::AutoPromote => {
                    self.stop(StopReason::ControllerRefused {
                        reason: RejectReason::MalformedEvidence {
                            reason: "an automatic promotion was not applied",
                        },
                    });
                }
                PromotionDecision::OfferManual => {
                    self.finish(CampaignPhase::AwaitingOperator { index });
                }
            }
        }
    }

    /// The phase once candidate `index` is done.
    fn after(&self, index: usize) -> CampaignPhase {
        if index + 1 < self.candidates.len() {
            CampaignPhase::Evaluating {
                index: index + 1,
                qualifying: 0,
            }
        } else {
            CampaignPhase::Completed
        }
    }

    fn ensure_running(&self) -> Result<(), TuningCampaignError> {
        if self.phase.is_running() {
            Ok(())
        } else {
            Err(TuningCampaignError::Finished {
                phase: self.phase.name(),
            })
        }
    }

    fn invalid_phase(&self, step: &'static str) -> TuningCampaignError {
        TuningCampaignError::InvalidPhase {
            phase: self.phase.name(),
            step,
        }
    }
}
