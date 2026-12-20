//! Bounded, off-path autotuning campaigns (`run-bounded-external-autotuning`
//! tasks 2.1 to 2.3, C06).
//!
//! A [`TuningCampaign`] walks an ordered list of candidate generations that
//! are already qualified. For each candidate it collects A/B evidence, then a
//! canary over tail-latency samples, and only then promotes through the
//! existing [`TargetPromotionController`] and [`GenerationRegistry`]. The
//! campaign is a pure state machine stepped by its caller:
//!
//! - it runs no benchmark, spawns no thread and never reads a clock. Time is
//!   the tick counter of the controller, advanced only by [`TuningCampaign::advance`];
//! - it is not on the token path. Nothing here is called by dispatch, and no
//!   production code calls it yet;
//! - a failed or exhausted campaign leaves the last valid generation as the
//!   active one. Promotion is the only mutation of the registry, and it is
//!   reached only through a qualified, canary-checked decision.
//!
//! Guards, in the order a step checks them:
//!
//! - **Qualification.** A candidate must be [`KernelAutotuningCandidate::is_eligible`]
//!   and [`GenerationLifecycle::Prepared`] in the registry, or construction fails.
//! - **Budgets.** Four explicit budgets: candidate evaluations (one per
//!   evidence round), compute ticks, memory bytes and wall ticks. Each is
//!   checked with `used > budget`; a campaign over budget is
//!   [`CampaignPhase::Exhausted`] and never promotes. Charges are recorded at
//!   once and enforced at the next step boundary.
//! - **Hysteresis.** A candidate needs `hysteresis_rounds` consecutive
//!   qualifying evidence rounds (auto-promote or manual offer). A non-qualifying
//!   round drops the candidate and resets the streak.
//! - **Canary.** A tail-latency regression beyond the policy's guard tolerance
//!   (2 percent, the floor of [`PromotionPolicy`]) stops the campaign. A
//!   sample exactly at the tolerance does not.
//! - **Cool-down.** After a promotion, canary windows observed before
//!   `last_promotion + cooldown_ticks` are not counted.
//! - **Promotion.** The controller decides the evidence again. An automatic
//!   promotion applies at once. A 5 to 10 percent offer applies only when the
//!   configuration approves manual promotion. The registry is prechecked for
//!   the same incumbent and a prepared candidate before the controller is
//!   changed, so the two stay in step.

use crate::kernel::KernelId;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_autotuning::KernelAutotuningCandidate;
use crate::kernel_generation_leases::{
    GenerationLeaseError, GenerationLifecycle, GenerationRef, GenerationRegistry,
};
use crate::tuning_promotion::{
    AbEvidence, PromotionDecision, PromotionPolicy, RejectReason, TargetPromotionController,
    TuningPromotionError, decide_promotion,
};
use std::fmt;

/// The explicit budgets of one campaign. Every value must be at least 1: a
/// campaign that may spend nothing is refused at construction rather than
/// silently exhausted on its first step.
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
        if max_candidate_evaluations == 0 {
            return Err(TuningCampaignError::InvalidBudget {
                field: "candidate evaluations",
            });
        }
        if max_compute_ticks == 0 {
            return Err(TuningCampaignError::InvalidBudget {
                field: "compute ticks",
            });
        }
        if max_memory_bytes == 0 {
            return Err(TuningCampaignError::InvalidBudget {
                field: "memory bytes",
            });
        }
        if max_wall_ticks == 0 {
            return Err(TuningCampaignError::InvalidBudget {
                field: "wall ticks",
            });
        }
        Ok(Self {
            max_candidate_evaluations,
            max_compute_ticks,
            max_memory_bytes,
            max_wall_ticks,
        })
    }

    /// The most evidence rounds the campaign may submit.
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

/// One candidate of a campaign: a prepared generation and its qualification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CampaignCandidate {
    generation: PreparedKernelGeneration,
    assessment: KernelAutotuningCandidate,
}

impl CampaignCandidate {
    /// Pairs a generation with its assessment. Qualification is checked when a
    /// campaign is built, not here.
    pub fn new(
        generation: PreparedKernelGeneration,
        assessment: KernelAutotuningCandidate,
    ) -> Self {
        Self {
            generation,
            assessment,
        }
    }

    /// The generation this candidate would promote.
    pub fn generation(&self) -> PreparedKernelGeneration {
        self.generation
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

/// Why a campaign stopped without promoting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    /// The canary's tail latency regressed beyond the tolerance.
    CanaryTailRegression {
        candidate_p95_us: u64,
        incumbent_p95_us: u64,
    },
    /// The controller refused a candidate that the campaign had found
    /// qualifying. This is a fail-closed backstop: the two checks are the same
    /// decision, so it is reached only when the active generation changed.
    ControllerRefused { reason: RejectReason },
}

/// The phase of a campaign. Only `Evaluating` and `Canary` are running. The
/// others are terminal, and the active generation is whatever it was when the
/// campaign reached them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CampaignPhase {
    /// Collecting evidence for the candidate at `index`; `qualifying` is the
    /// current consecutive streak.
    Evaluating { index: usize, qualifying: u32 },
    /// The candidate at `index` met the hysteresis; `passed_windows` canary
    /// windows have passed so far.
    Canary { index: usize, passed_windows: u32 },
    /// Every candidate was considered.
    Completed,
    /// A candidate qualified only as a manual offer and no operator approved it.
    AwaitingOperator {
        generation: PreparedKernelGeneration,
    },
    /// Stopped by a canary regression or a controller refusal.
    Stopped(StopReason),
    /// A budget was exceeded.
    Exhausted(BudgetDimension),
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
        }
    }

    fn is_running(&self) -> bool {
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

/// A failure of a campaign's constructor or step. A budget that is exceeded
/// is a phase, not an error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuningCampaignError {
    EmptyCandidateList,
    TooManyCandidates {
        count: usize,
        max: u32,
    },
    DuplicateCandidate {
        generation: PreparedKernelGeneration,
    },
    UnqualifiedCandidate {
        generation: PreparedKernelGeneration,
    },
    UnpreparedCandidate {
        generation: PreparedKernelGeneration,
    },
    InvalidBudget {
        field: &'static str,
    },
    InvalidConfig {
        reason: &'static str,
    },
    /// The registry and the controller disagree about the active generation,
    /// or a candidate is not prepared.
    RegistryMismatch {
        reason: &'static str,
    },
    /// The evidence is for a different candidate than the one under evaluation.
    CandidateMismatch {
        expected: PreparedKernelGeneration,
        found: PreparedKernelGeneration,
    },
    /// The evidence was measured against a generation other than the active one.
    IncumbentMismatch {
        active: PreparedKernelGeneration,
        measured_against: PreparedKernelGeneration,
    },
    /// The step does not apply in the current phase.
    InvalidPhase {
        phase: &'static str,
        step: &'static str,
    },
    /// The campaign is terminal and takes no more steps.
    Finished {
        phase: &'static str,
    },
    ArithmeticOverflow,
    Promotion(TuningPromotionError),
    Registry(GenerationLeaseError),
}

impl fmt::Display for TuningCampaignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCandidateList => write!(f, "a campaign needs at least one candidate"),
            Self::TooManyCandidates { count, max } => {
                write!(f, "{count} candidates exceed the budget of {max}")
            }
            Self::DuplicateCandidate { generation } => {
                write!(f, "candidate {} is listed twice", generation.value())
            }
            Self::UnqualifiedCandidate { generation } => {
                write!(f, "candidate {} is not qualified", generation.value())
            }
            Self::UnpreparedCandidate { generation } => {
                write!(
                    f,
                    "candidate {} is not prepared in the registry",
                    generation.value()
                )
            }
            Self::InvalidBudget { field } => write!(f, "budget for {field} must be at least 1"),
            Self::InvalidConfig { reason } => write!(f, "invalid campaign config: {reason}"),
            Self::RegistryMismatch { reason } => write!(f, "registry mismatch: {reason}"),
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
                "evidence measured against {} but generation {} is active",
                measured_against.value(),
                active.value()
            ),
            Self::InvalidPhase { phase, step } => {
                write!(f, "{step} does not apply while the campaign is {phase}")
            }
            Self::Finished { phase } => {
                write!(f, "the campaign is {phase} and takes no more steps")
            }
            Self::ArithmeticOverflow => write!(f, "campaign arithmetic overflowed"),
            Self::Promotion(error) => write!(f, "promotion controller: {error}"),
            Self::Registry(error) => write!(f, "generation registry: {error:?}"),
        }
    }
}

impl std::error::Error for TuningCampaignError {}

impl From<TuningPromotionError> for TuningCampaignError {
    fn from(error: TuningPromotionError) -> Self {
        Self::Promotion(error)
    }
}

impl From<GenerationLeaseError> for TuningCampaignError {
    fn from(error: GenerationLeaseError) -> Self {
        Self::Registry(error)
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

/// A bounded autotuning campaign over already-qualified candidates.
///
/// Holds the controller that decides promotions, so the controller's active
/// generation is the campaign's incumbent. The registry is passed to each step
/// that can promote, which keeps the leases in one place.
#[derive(Debug)]
pub struct TuningCampaign {
    kernel: KernelId,
    controller: TargetPromotionController,
    policy: PromotionPolicy,
    budget: CampaignBudget,
    config: CampaignConfig,
    candidates: Vec<CampaignCandidate>,
    phase: CampaignPhase,
    usage: CampaignUsage,
    start_tick: u64,
    last_promotion_tick: Option<u64>,
    last_evidence: Option<AbEvidence>,
}

impl TuningCampaign {
    /// Builds a campaign on `kernel`. Every candidate must be qualified, must be
    /// prepared in `registry`, and must be unique. The registry's active
    /// generation must be the controller's active generation.
    pub fn new(
        registry: &GenerationRegistry,
        kernel: KernelId,
        controller: TargetPromotionController,
        candidates: Vec<CampaignCandidate>,
        budget: CampaignBudget,
        config: CampaignConfig,
    ) -> Result<Self, TuningCampaignError> {
        if candidates.is_empty() {
            return Err(TuningCampaignError::EmptyCandidateList);
        }
        if candidates.len() > budget.max_candidate_evaluations() as usize {
            return Err(TuningCampaignError::TooManyCandidates {
                count: candidates.len(),
                max: budget.max_candidate_evaluations(),
            });
        }
        for (position, candidate) in candidates.iter().enumerate() {
            if !candidate.assessment.is_eligible() {
                return Err(TuningCampaignError::UnqualifiedCandidate {
                    generation: candidate.generation,
                });
            }
            if candidates[..position]
                .iter()
                .any(|earlier| earlier.generation == candidate.generation)
            {
                return Err(TuningCampaignError::DuplicateCandidate {
                    generation: candidate.generation,
                });
            }
            let reference = GenerationRef::new(kernel.clone(), candidate.generation);
            if registry.phase(&reference) != Some(GenerationLifecycle::Prepared) {
                return Err(TuningCampaignError::UnpreparedCandidate {
                    generation: candidate.generation,
                });
            }
        }
        if registry.active(&kernel) != Some(GenerationRef::new(kernel.clone(), controller.active()))
        {
            return Err(TuningCampaignError::RegistryMismatch {
                reason: "the registry and the controller disagree about the active generation",
            });
        }
        let start_tick = controller.now_tick();
        Ok(Self {
            kernel,
            policy: *controller.policy(),
            controller,
            budget,
            config,
            candidates,
            phase: CampaignPhase::Evaluating {
                index: 0,
                qualifying: 0,
            },
            usage: CampaignUsage::default(),
            start_tick,
            last_promotion_tick: None,
            last_evidence: None,
        })
    }

    /// The current phase.
    pub fn phase(&self) -> CampaignPhase {
        self.phase
    }

    /// What the campaign has spent so far.
    pub fn usage(&self) -> CampaignUsage {
        self.usage
    }

    /// The controller, with the active generation and every decision.
    pub fn controller(&self) -> &TargetPromotionController {
        &self.controller
    }

    /// The budgets this campaign runs under.
    pub fn budget(&self) -> CampaignBudget {
        self.budget
    }

    /// The tick at which the next canary window may count, if a promotion has
    /// happened and the cool-down has not ended.
    pub fn cooldown_gate_tick(&self) -> Result<Option<u64>, TuningCampaignError> {
        self.last_promotion_tick
            .map(|tick| {
                tick.checked_add(self.config.cooldown_ticks())
                    .ok_or(TuningCampaignError::ArithmeticOverflow)
            })
            .transpose()
    }

    /// Advances the injected tick counter by `ticks`. The wall budget is
    /// enforced here, and the advance is also applied to the controller.
    pub fn advance(&mut self, ticks: u64) -> Result<CampaignPhase, TuningCampaignError> {
        self.controller.advance(ticks)?;
        self.refresh_budget()?;
        Ok(self.phase)
    }

    /// Records the compute and memory a step spent. The budget is enforced at
    /// the next step boundary, so a charge never promotes or stops by itself.
    pub fn charge(
        &mut self,
        compute_ticks: u64,
        memory_bytes: u64,
    ) -> Result<(), TuningCampaignError> {
        self.usage.compute_ticks = self
            .usage
            .compute_ticks
            .checked_add(compute_ticks)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        self.usage.memory_bytes = self
            .usage
            .memory_bytes
            .checked_add(memory_bytes)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        Ok(())
    }

    /// Submits one evidence round for the candidate under evaluation.
    pub fn submit_evidence(
        &mut self,
        evidence: AbEvidence,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.ensure_running()?;
        self.refresh_budget()?;
        if !self.phase.is_running() {
            return Ok(self.phase);
        }
        let CampaignPhase::Evaluating { index, qualifying } = self.phase else {
            return Err(self.invalid_phase("submit_evidence"));
        };
        let expected = self.candidates[index].generation;
        if evidence.candidate != expected {
            return Err(TuningCampaignError::CandidateMismatch {
                expected,
                found: evidence.candidate,
            });
        }
        let active = self.controller.active();
        if evidence.incumbent != active {
            return Err(TuningCampaignError::IncumbentMismatch {
                active,
                measured_against: evidence.incumbent,
            });
        }
        self.usage.candidate_evaluations = self
            .usage
            .candidate_evaluations
            .checked_add(1)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        self.refresh_budget()?;
        if !self.phase.is_running() {
            return Ok(self.phase);
        }

        let decision = decide_promotion(&evidence, self.controller.target(), &self.policy).decision;
        match decision {
            PromotionDecision::AutoPromote | PromotionDecision::OfferManual => {
                let streak = qualifying
                    .checked_add(1)
                    .ok_or(TuningCampaignError::ArithmeticOverflow)?;
                self.last_evidence = Some(evidence);
                self.phase = if streak >= self.config.hysteresis_rounds() {
                    CampaignPhase::Canary {
                        index,
                        passed_windows: 0,
                    }
                } else {
                    CampaignPhase::Evaluating {
                        index,
                        qualifying: streak,
                    }
                };
            }
            PromotionDecision::Reject(_) => {
                // A non-qualifying round drops the candidate and resets the
                // streak, so the next candidate starts from zero.
                self.last_evidence = None;
                self.phase = self.next_candidate(index)?;
            }
        }
        Ok(self.phase)
    }

    /// Submits one canary window of tail-latency samples for the candidate
    /// under canary. A regression stops the campaign. When the required windows
    /// have passed, the candidate is promoted through the controller and the
    /// registry.
    pub fn observe_canary(
        &mut self,
        registry: &GenerationRegistry,
        sample: CanarySample,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.ensure_running()?;
        self.refresh_budget()?;
        if !self.phase.is_running() {
            return Ok(self.phase);
        }
        let CampaignPhase::Canary {
            index,
            passed_windows,
        } = self.phase
        else {
            return Err(self.invalid_phase("observe_canary"));
        };
        if tail_regressed(sample, self.policy.guard_tolerance_permille()) {
            self.phase = CampaignPhase::Stopped(StopReason::CanaryTailRegression {
                candidate_p95_us: sample.candidate_p95_us,
                incumbent_p95_us: sample.incumbent_p95_us,
            });
            return Ok(self.phase);
        }
        if let Some(gate) = self.cooldown_gate_tick()?
            && self.controller.now_tick() < gate
        {
            // Inside the cool-down the window is not counted.
            return Ok(self.phase);
        }
        let passed_windows = passed_windows
            .checked_add(1)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        if passed_windows < self.config.canary_windows() {
            self.phase = CampaignPhase::Canary {
                index,
                passed_windows,
            };
            return Ok(self.phase);
        }
        self.promote(registry, index)
    }

    fn promote(
        &mut self,
        registry: &GenerationRegistry,
        index: usize,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        let candidate = self.candidates[index].generation;
        let evidence = self
            .last_evidence
            .clone()
            .ok_or(TuningCampaignError::InvalidPhase {
                phase: "canary",
                step: "promotion",
            })?;
        let reference = GenerationRef::new(self.kernel.clone(), candidate);
        if registry.phase(&reference) != Some(GenerationLifecycle::Prepared) {
            return Err(TuningCampaignError::RegistryMismatch {
                reason: "the candidate is no longer prepared",
            });
        }
        let active = self.controller.active();
        if registry.active(&self.kernel) != Some(GenerationRef::new(self.kernel.clone(), active)) {
            return Err(TuningCampaignError::RegistryMismatch {
                reason: "the registry and the controller disagree about the active generation",
            });
        }

        // The controller decision is staged on a copy. A promotion commits it
        // only after the registry accepted the same promotion, so a registry
        // refusal (a revoked or retired candidate, a counter overflow) leaves
        // the controller and the registry agreeing about the active generation.
        let mut staged = self.controller.clone();
        let decision = staged.submit(evidence, self.config.operator_approves_manual());
        if staged.active() == candidate {
            registry.promote(&reference)?;
            self.controller = staged;
            self.last_promotion_tick = Some(self.controller.now_tick());
            self.last_evidence = None;
            self.phase = self.next_candidate(index)?;
            return Ok(self.phase);
        }
        self.controller = staged;
        self.phase = match decision {
            PromotionDecision::OfferManual => CampaignPhase::AwaitingOperator {
                generation: candidate,
            },
            PromotionDecision::Reject(reason) => {
                CampaignPhase::Stopped(StopReason::ControllerRefused { reason })
            }
            PromotionDecision::AutoPromote => {
                return Err(TuningCampaignError::RegistryMismatch {
                    reason: "the controller accepted a promotion it did not apply",
                });
            }
        };
        Ok(self.phase)
    }

    /// The phase after candidate `index` is done: the next candidate, or
    /// completion when none is left.
    fn next_candidate(&self, index: usize) -> Result<CampaignPhase, TuningCampaignError> {
        let next = index
            .checked_add(1)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        Ok(if next < self.candidates.len() {
            CampaignPhase::Evaluating {
                index: next,
                qualifying: 0,
            }
        } else {
            CampaignPhase::Completed
        })
    }

    /// Moves a running campaign to `Exhausted` when a budget is over. Checked in
    /// the order candidate evaluations, compute, memory, wall.
    fn refresh_budget(&mut self) -> Result<(), TuningCampaignError> {
        if !self.phase.is_running() {
            return Ok(());
        }
        let wall = self
            .controller
            .now_tick()
            .checked_sub(self.start_tick)
            .ok_or(TuningCampaignError::ArithmeticOverflow)?;
        self.usage.wall_ticks = wall;
        let exhausted =
            if self.usage.candidate_evaluations > self.budget.max_candidate_evaluations() {
                Some(BudgetDimension::CandidateEvaluations)
            } else if self.usage.compute_ticks > self.budget.max_compute_ticks() {
                Some(BudgetDimension::ComputeTicks)
            } else if self.usage.memory_bytes > self.budget.max_memory_bytes() {
                Some(BudgetDimension::MemoryBytes)
            } else if wall > self.budget.max_wall_ticks() {
                Some(BudgetDimension::WallTicks)
            } else {
                None
            };
        if let Some(dimension) = exhausted {
            self.last_evidence = None;
            self.phase = CampaignPhase::Exhausted(dimension);
        }
        Ok(())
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
