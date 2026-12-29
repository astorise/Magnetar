//! A kernel trial: the loaded model measures a candidate kernel against what
//! serves, for [`compare_interleaved`] (design D6).
//!
//! The caller holds the [`KernelTrial`] and chooses when each step runs, for
//! example while idle. A step takes `&mut self`, so it never runs inside a
//! request and nothing here is on the token path. It runs one arm under that
//! arm's pins and puts the pins back, so a trial changes nothing that serves:
//! between steps the host serves as before.
//!
//! The trial holds both arms' sets of pins, so their recordings stay until it
//! is over or dropped. The peak memory of a run therefore includes the
//! recordings of both arms: it compares runs, and is not the footprint of one
//! kernel. It is read at the start of each request and at every token, so
//! what a step takes and gives back between two readings is not in it. Only
//! the Device of the trial's kernels is measured.

use std::{error::Error, fmt, ops::ControlFlow, sync::Arc, time::Duration};

use super::*;
use crate::ab_comparison::{
    AbComparison, AbRefusal, AbSpec, Arm, Bootstrap, RunSample, compare_interleaved,
};
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_delivery::TrialPinError;
use crate::kernel_registry::{KernelPinSet, KernelRegistryError};
use crate::tuning_promotion::{HardwareTarget, PromotionPolicy, is_identifier};
use crate::{KernelCampaignResult, KernelPinRefusal, KernelPromotionError, OperatorId};

/// The latency a workload is judged on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimaryLatency {
    EndToEnd,
    Ttft,
    Tpot,
}

/// What one run does: every request once, in order.
#[derive(Clone, Debug)]
pub struct KernelTrialWorkload {
    pub id: String,
    /// Greedy, off the step path, with `max_new_tokens` of 2 or more. No chat
    /// template formatter is applied.
    pub requests: Vec<ProductionGenerationRequest>,
    pub primary: PrimaryLatency,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelTrialConfig {
    /// Measured runs per arm, at least the promotion policy's minimum.
    pub measured_pairs: u32,
    /// The Device's total memory, used only if the Device declares none.
    pub device_memory_bytes: Option<u64>,
}

/// What a step ran.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelTrialProgress {
    pub arm: Arm,
    /// A warm-up run, not counted.
    pub warmup: bool,
    /// Pairs of measured runs done.
    pub measured_pairs: u32,
    pub finished: bool,
}

/// Why a trial is refused or stopped. An error of a step ends the trial, but
/// for [`Self::OtherModel`].
#[derive(Clone, Debug, PartialEq)]
pub enum KernelTrialError {
    Promotion(KernelPromotionError),
    Pin(KernelPinRefusal),
    CandidateIsIncumbent,
    /// The built-in kernels are no bundle a campaign result can name.
    CandidateIsBuiltIn,
    /// The target is not of the model's Provider.
    OtherProvider {
        provider: String,
    },
    EmptyWorkload,
    /// The workload or evidence id is not one a decision accepts.
    InvalidId {
        id: String,
    },
    /// The operator's promotion policy does not name the workload.
    UnqualifiedWorkload {
        id: String,
    },
    Request {
        index: usize,
        reason: &'static str,
    },
    TooFewPairs {
        required: u32,
        found: u32,
    },
    /// The Provider does not report the Device's free memory.
    NoFreeMemory,
    /// Neither the Device nor the configuration says its total memory.
    NoDeviceMemoryTotal,
    /// The total is not above the free memory seen.
    DeviceMemoryTotalTooSmall {
        total: u64,
        free: u64,
    },
    /// The pins of an arm could not be put back after its step: what serves
    /// is not what it was.
    PinsNotRestored(KernelRegistryError),
    /// A swap, promotion, rollback or revocation changed the pins.
    ServingChanged,
    CandidateRevoked,
    CandidateReleased,
    /// A request of the incumbent's warm-up failed: nothing to compare with.
    WarmupFailed {
        index: usize,
        error: Box<InferenceApiError>,
    },
    /// The arm's kernel was never dispatched: there is nothing to compare.
    NotDispatched {
        arm: Arm,
    },
    /// The arm of the built-in kernels dispatched a delivered one.
    BuiltInDispatchedDelivered {
        arm: Arm,
    },
    /// No request of a run succeeded with two tokens or more.
    NoLatency {
        arm: Arm,
    },
    /// The trial is finished or stopped: it takes no more steps.
    Over,
    /// Another loaded model began the trial, which goes on there.
    OtherModel,
    NotFinished,
    Comparison(AbRefusal),
}

impl From<TrialPinError> for KernelTrialError {
    fn from(error: TrialPinError) -> Self {
        match error {
            TrialPinError::Enter(refusal) => Self::Pin(refusal),
            TrialPinError::NotRestored(error) => Self::PinsNotRestored(error),
        }
    }
}

impl fmt::Display for KernelTrialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Promotion(error) => write!(f, "{error}"),
            Self::Pin(refusal) => write!(f, "{refusal}"),
            Self::CandidateIsIncumbent => f.write_str("the candidate is what already serves"),
            Self::CandidateIsBuiltIn => {
                f.write_str("a campaign result names a bundle, not the built-in kernels")
            }
            Self::OtherProvider { provider } => {
                write!(f, "the model does not run on Provider '{provider}'")
            }
            Self::EmptyWorkload => f.write_str("the workload has no request"),
            Self::InvalidId { id } => write!(f, "'{id}' is not a valid identifier"),
            Self::UnqualifiedWorkload { id } => {
                write!(
                    f,
                    "the promotion policy does not qualify the workload '{id}'"
                )
            }
            Self::Request { index, reason } => write!(f, "request {index} {reason}"),
            Self::TooFewPairs { required, found } => {
                write!(f, "{found} measured pairs, {required} required")
            }
            Self::NoFreeMemory => f.write_str("the Provider does not report free Device memory"),
            Self::NoDeviceMemoryTotal => {
                f.write_str("the Device declares no total memory and the configuration gives none")
            }
            Self::DeviceMemoryTotalTooSmall { total, free } => {
                write!(
                    f,
                    "total Device memory {total} is not above the free {free}"
                )
            }
            Self::PinsNotRestored(error) => {
                write!(f, "the pins of an arm were not put back: {error}")
            }
            Self::ServingChanged => f.write_str("what serves changed during the trial"),
            Self::CandidateRevoked => f.write_str("the candidate is revoked"),
            Self::CandidateReleased => f.write_str("the candidate is released"),
            Self::WarmupFailed { index, error } => {
                write!(
                    f,
                    "request {index} failed in the incumbent's warm-up: {error}"
                )
            }
            Self::NotDispatched { arm } => {
                write!(f, "the {arm:?} arm never dispatched its kernel")
            }
            Self::BuiltInDispatchedDelivered { arm } => {
                write!(f, "the built-in {arm:?} arm dispatched a delivered kernel")
            }
            Self::NoLatency { arm } => write!(f, "a {arm:?} run has no latency to measure"),
            Self::Over => f.write_str("the trial is over"),
            Self::OtherModel => f.write_str("another loaded model began the trial"),
            Self::NotFinished => f.write_str("the trial is not finished"),
            Self::Comparison(refusal) => write!(f, "{refusal}"),
        }
    }
}

impl Error for KernelTrialError {}

/// Time since some fixed point.
pub(super) type Clock = Arc<dyn Fn() -> Duration + Send + Sync>;

pub(super) fn monotonic_clock() -> Clock {
    let origin = std::time::Instant::now();
    Arc::new(move || origin.elapsed())
}

struct TrialArm {
    bundle: Option<KernelBundleIdentity>,
    generation: PreparedKernelGeneration,
    /// `None` once the trial is over.
    pins: Option<KernelPinSet>,
    /// A warm-up token differed from the reference.
    diverged: bool,
}

/// A comparison in progress, advanced by
/// [`ProductionLoadedModel::step_kernel_trial`].
pub struct KernelTrial {
    /// The model that began it: pins and generations are numbered per Runtime.
    runtime: ExecutionContextId,
    operator: OperatorId,
    target: HardwareTarget,
    policy: PromotionPolicy,
    workload: KernelTrialWorkload,
    pairs: u32,
    /// The incumbent, then the candidate.
    arms: [TrialArm; 2],
    device: DeviceId,
    total_memory: u64,
    /// The free Device memory the trial read when it began: the evidence's.
    free_at_start: u64,
    /// The most Device memory seen in use: at the start, then in any run.
    used_at_start: u64,
    most_used: u64,
    /// The incumbent's warm-up tokens, one list per request.
    reference: Vec<Vec<TokenId>>,
    steps: u32,
    runs: Vec<RunSample>,
    over: bool,
    clock: Clock,
}

impl fmt::Debug for KernelTrial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelTrial")
            .field("operator", &self.operator)
            .field("workload", &self.workload.id)
            .field("steps", &self.steps)
            .field("over", &self.over)
            .finish_non_exhaustive()
    }
}

impl KernelTrial {
    /// The measured runs so far, in execution order.
    pub fn runs(&self) -> &[RunSample] {
        &self.runs
    }

    pub fn is_finished(&self) -> bool {
        self.runs.len() == 2 * self.pairs as usize
    }

    /// The evidence of a finished trial, for
    /// [`ProductionLoadedModel::submit_kernel_evidence`] or
    /// [`ProductionLoadedModel::submit_tuning_evidence`]. Its free memory is
    /// the one the trial read when it began, not a figure of the caller.
    pub fn comparison(
        &self,
        evidence_id: &str,
        bootstrap: Bootstrap,
    ) -> Result<AbComparison, KernelTrialError> {
        if !self.is_finished() {
            return Err(KernelTrialError::NotFinished);
        }
        check_id(evidence_id)?;
        let spec = AbSpec {
            evidence_id: evidence_id.to_owned(),
            workload_id: self.workload.id.clone(),
            target: self.target.clone(),
            candidate: self.arms[1].generation,
            incumbent: self.arms[0].generation,
            free_device_memory_bytes: self.free_at_start,
            loaded_memory_bytes: self.used_at_start,
        };
        compare_interleaved(&spec, &self.runs, &self.policy, bootstrap)
            .map_err(KernelTrialError::Comparison)
    }

    /// [`Self::comparison`] as a campaign result, for another Runtime to decide
    /// once it is signed. It leaves out this machine's free memory: whoever
    /// submits the result gives that of the other machine.
    pub fn campaign_result(
        &self,
        id: &str,
        bootstrap: Bootstrap,
    ) -> Result<KernelCampaignResult, KernelTrialError> {
        let [incumbent, candidate] = &self.arms;
        let candidate = candidate
            .bundle
            .as_ref()
            .ok_or(KernelTrialError::CandidateIsBuiltIn)?;
        let evidence = self.comparison(id, bootstrap)?.evidence;
        Ok(KernelCampaignResult::of_comparison(
            &self.operator,
            candidate,
            incumbent.bundle.as_ref(),
            evidence,
        ))
    }

    fn end(&mut self) {
        self.over = true;
        for arm in &mut self.arms {
            arm.pins = None;
        }
    }

    pub(super) fn set_clock(&mut self, clock: Clock) {
        self.clock = clock;
    }

    pub(super) fn incumbent(&self) -> Option<&KernelBundleIdentity> {
        self.arms[0].bundle.as_ref()
    }

    pub(super) fn candidate(&self) -> Option<&KernelBundleIdentity> {
        self.arms[1].bundle.as_ref()
    }

    /// The Device memory in use when the trial began.
    pub(super) fn used_at_start(&self) -> u64 {
        self.used_at_start
    }

    /// The most Device memory in use seen so far, warm-ups included.
    pub(super) fn most_used(&self) -> u64 {
        self.most_used
    }

    fn note_free_memory(&mut self, free: Option<u64>) {
        if let Some(free) = free {
            self.most_used = self.most_used.max(self.total_memory.saturating_sub(free));
        }
    }
}

/// One successful request of a run.
pub(super) struct Timing {
    /// Time to the first token, if there was one, in microseconds.
    pub(super) ttft_us: Option<f64>,
    /// Mean time between tokens, if there were two.
    pub(super) tpot_us: Option<f64>,
    pub(super) end_to_end_us: f64,
}

/// Every request of the workload once.
#[derive(Default)]
struct Pass {
    timings: Vec<Timing>,
    /// `None` for a request that failed.
    tokens: Vec<Option<Vec<TokenId>>>,
    first_error: Option<(usize, InferenceApiError)>,
    errors: u64,
    least_free: Option<u64>,
    /// A reading found the Provider reporting no free memory.
    unreported: bool,
}

impl Pass {
    fn matches(&self, reference: &[Vec<TokenId>]) -> bool {
        self.tokens
            .iter()
            .zip(reference)
            .all(|(tokens, expected)| tokens.as_ref().is_none_or(|tokens| tokens == expected))
    }

    fn read(&mut self, free: Option<u64>) {
        match free {
            Some(free) => {
                self.least_free = Some(self.least_free.map_or(free, |least| least.min(free)));
            }
            None => self.unreported = true,
        }
    }
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0_u32), |(sum, count), value| (sum + value, count + 1));
    (count > 0).then(|| sum / f64::from(count))
}

/// The latencies of one run: mean TTFT and TPOT, the nearest-rank p95 of the
/// end-to-end latencies, and the primary one.
pub(super) fn latencies(timings: &[Timing], primary: PrimaryLatency) -> Option<[f64; 4]> {
    let ttft = mean(timings.iter().filter_map(|timing| timing.ttft_us))?;
    let tpot = mean(timings.iter().filter_map(|timing| timing.tpot_us))?;
    let mut ends: Vec<f64> = timings.iter().map(|timing| timing.end_to_end_us).collect();
    ends.sort_by(f64::total_cmp);
    let p95 = *ends.get((ends.len() * 95).div_ceil(100).checked_sub(1)?)?;
    let primary = match primary {
        PrimaryLatency::EndToEnd => mean(ends.into_iter())?,
        PrimaryLatency::Ttft => ttft,
        PrimaryLatency::Tpot => tpot,
    };
    Some([primary, ttft, tpot, p95])
}

/// The Device's declared total, else the configured one. 0 declares none.
pub(super) fn device_total(declared: u64, configured: Option<u64>) -> Option<u64> {
    Some(declared)
        .filter(|total| *total > 0)
        .or(configured)
        .filter(|total| *total > 0)
}

/// Why the pinned kernels `dispatched` do not show the arm of `bundle`.
/// `kernels` are the operator's, so another operator's pins do not count.
/// A kernel is matched by its whole identity: a name two bundles share
/// does not let one of them pass for the other.
pub(super) fn dispatch_fault(
    arm: Arm,
    bundle: Option<&KernelBundleIdentity>,
    kernels: &[(KernelId, KernelBundleIdentity)],
    dispatched: &BTreeSet<KernelId>,
) -> Option<KernelTrialError> {
    let ran = |of: Option<&KernelBundleIdentity>| {
        kernels.iter().any(|(kernel, identity)| {
            of.is_none_or(|of| identity == of) && dispatched.contains(kernel)
        })
    };
    match bundle {
        Some(bundle) if !ran(Some(bundle)) => Some(KernelTrialError::NotDispatched { arm }),
        None if ran(None) => Some(KernelTrialError::BuiltInDispatchedDelivered { arm }),
        _ => None,
    }
}

/// Refused before measuring: a decision would call the evidence malformed.
fn check_id(id: &str) -> Result<(), KernelTrialError> {
    if is_identifier(id) {
        Ok(())
    } else {
        Err(KernelTrialError::InvalidId { id: id.to_owned() })
    }
}

fn check_request(request: &ProductionGenerationRequest) -> Result<(), &'static str> {
    if !crate::sampling::is_greedy(&request.parameters) {
        return Err("is not greedy");
    }
    if request.parameters.uses_step_path() {
        return Err("takes the step path");
    }
    if request.max_new_tokens.is_none_or(|tokens| tokens < 2) {
        return Err("does not ask for two new tokens or more");
    }
    Ok(())
}

/// One arm's pins in force. [`Self::leave`] puts back what served and reports
/// a failure. Dropped without it, on a panic, it still tries to put it back.
struct ArmInForce<'a> {
    model: &'a mut ProductionLoadedModel,
    operator: OperatorId,
    /// `None` once left.
    previous: Option<Vec<KernelId>>,
}

impl ArmInForce<'_> {
    fn leave(mut self) -> Result<(), KernelTrialError> {
        let previous = self.previous.take().unwrap_or_default();
        self.model.runtime.take_pinned_dispatches();
        self.model.runtime.set_trial_step(false);
        self.model
            .runtime
            .leave_trial_arm(&self.operator, &previous)
            .map_err(KernelTrialError::PinsNotRestored)
    }
}

impl Drop for ArmInForce<'_> {
    fn drop(&mut self) {
        // Only a panic gets here: nothing can be returned from a drop. The next
        // step then finds other pins than the trial began with, and stops.
        if let Some(previous) = self.previous.take() {
            self.model.runtime.take_pinned_dispatches();
            let _ = self
                .model
                .runtime
                .leave_trial_arm(&self.operator, &previous);
            self.model.runtime.set_trial_step(false);
        }
    }
}

/// The step replay flags of a warm-up, put back when it ends on any path,
/// a panic included.
struct ReplayFlags {
    replay: StepReplay,
    enabled: bool,
    prefill: bool,
}

impl Drop for ReplayFlags {
    fn drop(&mut self) {
        self.replay.set_enabled(self.enabled);
        self.replay.set_prefill_enabled(self.prefill);
    }
}

impl ProductionLoadedModel {
    /// Prepares a comparison of `candidate` against what serves `operator`;
    /// `None` is the built-in kernels. The operator's promotions are started:
    /// its target and policy are theirs. A hold does not prevent measuring.
    /// Nothing runs yet.
    pub fn begin_kernel_trial(
        &mut self,
        operator: &OperatorId,
        candidate: Option<&KernelBundleIdentity>,
        workload: KernelTrialWorkload,
        config: KernelTrialConfig,
    ) -> Result<KernelTrial, KernelTrialError> {
        use KernelTrialError as Refusal;

        let terms = self
            .runtime
            .kernel_trial_terms(operator)
            .map_err(Refusal::Promotion)?;
        let incumbent = terms.incumbent;
        if candidate == incumbent.as_ref() {
            return Err(Refusal::CandidateIsIncumbent);
        }
        check_id(&workload.id)?;
        if !terms.policy.qualifies(&workload.id) {
            return Err(Refusal::UnqualifiedWorkload { id: workload.id });
        }
        if workload.requests.is_empty() {
            return Err(Refusal::EmptyWorkload);
        }
        for (index, request) in workload.requests.iter().enumerate() {
            check_request(request).map_err(|reason| Refusal::Request { index, reason })?;
        }
        let required = terms.policy.min_runs_per_generation();
        if config.measured_pairs < required {
            return Err(Refusal::TooFewPairs {
                required,
                found: config.measured_pairs,
            });
        }
        let provider = self.provider_binding.as_str().to_owned();
        if terms.target.provider() != provider {
            return Err(Refusal::OtherProvider {
                provider: terms.target.provider().to_owned(),
            });
        }
        for bundle in candidate.into_iter().chain(&incumbent) {
            self.runtime
                .check_delivered_on(operator, bundle, &terms.target)
                .map_err(Refusal::Promotion)?;
        }
        let incumbent_pins = self.runtime.kernel_registry().pins().clone();
        let candidate_pins = self.runtime.trial_pin_set(operator, candidate)?;
        // A refusal below leaves a set the next drain forgets.
        self.runtime.set_trial_step(false);

        // The two differ, so one of them is a delivered bundle.
        let device = self
            .runtime
            .delivered_kernels()
            .find(|kernel| {
                let identity = Some(kernel.record.identity());
                kernel.operator == *operator
                    && (identity == candidate || identity == incumbent.as_ref())
            })
            .map(|kernel| kernel.device.id().clone())
            .ok_or(Refusal::CandidateReleased)?;
        let free = self
            .free_device_memory(&device)
            .ok_or(Refusal::NoFreeMemory)?;
        let declared = self
            .runtime
            .providers()
            .registry()
            .devices_for_provider(&provider)
            .find(|known| known.id() == &device)
            .map_or(0, |known| known.metadata().memory_capacity);
        let total_memory = device_total(declared, config.device_memory_bytes)
            .ok_or(Refusal::NoDeviceMemoryTotal)?;

        let mut arm = |bundle: Option<KernelBundleIdentity>, pins| {
            // What serves or was just pinned was delivered: it has a number.
            let generation = self
                .runtime
                .kernel_generation(operator, bundle.as_ref())
                .ok_or(Refusal::CandidateReleased)?;
            Ok::<_, KernelTrialError>(TrialArm {
                bundle,
                generation,
                pins: Some(pins),
                diverged: false,
            })
        };
        let arms = [
            arm(incumbent, incumbent_pins)?,
            arm(candidate.cloned(), candidate_pins)?,
        ];
        let used = total_memory.saturating_sub(free);
        Ok(KernelTrial {
            runtime: self.runtime.context().id(),
            operator: operator.clone(),
            target: terms.target,
            policy: terms.policy,
            workload,
            pairs: config.measured_pairs,
            arms,
            device,
            total_memory,
            free_at_start: free,
            used_at_start: used,
            most_used: used,
            reference: Vec::new(),
            steps: 0,
            runs: Vec::new(),
            over: false,
            clock: monotonic_clock(),
        })
    }

    /// Runs one arm once: first a warm-up of each, then measured runs that
    /// alternate, the incumbent first. A warm-up is not counted and runs the
    /// workload three times. A measured run runs it twice and times the second.
    pub fn step_kernel_trial(
        &mut self,
        trial: &mut KernelTrial,
    ) -> Result<KernelTrialProgress, KernelTrialError> {
        if trial.over {
            return Err(KernelTrialError::Over);
        }
        if trial.runtime != self.runtime.context().id() {
            return Err(KernelTrialError::OtherModel);
        }
        let progress = self.run_trial_step(trial);
        // A failed step ends the trial, and so does the last one.
        if !matches!(&progress, Ok(progress) if !progress.finished) {
            trial.end();
        }
        progress
    }

    fn run_trial_step(
        &mut self,
        trial: &mut KernelTrial,
    ) -> Result<KernelTrialProgress, KernelTrialError> {
        use KernelTrialError as Stop;

        let [incumbent, candidate] = &trial.arms;
        if let Some(bundle) = &candidate.bundle
            && let Some(revoked) = self.runtime.trial_candidate_gone(&trial.operator, bundle)
        {
            return Err(if revoked {
                Stop::CandidateRevoked
            } else {
                Stop::CandidateReleased
            });
        }
        let serving = incumbent.pins.as_ref().ok_or(Stop::Over)?;
        if !self
            .runtime
            .trial_serving_is(&trial.operator, serving, incumbent.bundle.as_ref())
        {
            return Err(Stop::ServingChanged);
        }

        let index = (trial.steps % 2) as usize;
        let arm = [Arm::Incumbent, Arm::Candidate][index];
        let warmup = trial.steps < 2;
        let bundle = trial.arms[index].bundle.clone();
        let previous = self
            .runtime
            .enter_trial_arm(&trial.operator, bundle.as_ref())
            .map_err(Stop::Pin)?;
        self.runtime.set_trial_step(true);
        let in_force = ArmInForce {
            model: self,
            operator: trial.operator.clone(),
            previous: Some(previous),
        };
        // The arm's pins are put back whatever the step did, and a failure to
        // put them back is an error of the step too.
        let outcome = if warmup {
            in_force.model.warm_up(trial, index, arm)
        } else {
            in_force.model.measure(trial, arm, index).map(|run| {
                trial.runs.push(run);
            })
        };
        let left = in_force.leave();
        outcome?;
        left?;
        trial.steps += 1;
        Ok(KernelTrialProgress {
            arm,
            warmup,
            measured_pairs: trial.runs.len() as u32 / 2,
            finished: trial.is_finished(),
        })
    }

    /// The first pass runs with the replay of steps and prefills off: a
    /// replay reports no dispatch. The other two let the arm's steps warm and
    /// then record, so that measured runs replay them. The flags are put back
    /// when the warm-up ends, on every path.
    fn warm_up(
        &mut self,
        trial: &mut KernelTrial,
        index: usize,
        arm: Arm,
    ) -> Result<(), KernelTrialError> {
        self.runtime.count_pinned_dispatches();
        let flags = ReplayFlags {
            replay: self.step_replay.clone(),
            enabled: self.step_replay.is_enabled(),
            prefill: self.step_replay.prefill_enabled(),
        };
        for pass in 0..3 {
            self.step_replay.set_enabled(flags.enabled && pass > 0);
            self.step_replay
                .set_prefill_enabled(flags.prefill && pass > 0);
            let pass = self.run_workload(trial)?;
            // The memory of a pass is charged even when the pass fails.
            trial.note_free_memory(pass.least_free);
            if pass.unreported {
                return Err(KernelTrialError::NoFreeMemory);
            }
            if arm == Arm::Incumbent {
                if let Some((index, error)) = pass.first_error {
                    return Err(KernelTrialError::WarmupFailed {
                        index,
                        error: Box::new(error),
                    });
                }
                if trial.reference.is_empty() {
                    trial.reference = pass.tokens.into_iter().flatten().collect();
                    continue;
                }
            } else if pass.timings.is_empty() {
                return Err(KernelTrialError::NoLatency { arm });
            }
            trial.arms[index].diverged |= !pass.matches(&trial.reference);
        }
        let dispatched = self.runtime.take_pinned_dispatches();
        let kernels = self.runtime.trial_kernels(&trial.operator);
        match dispatch_fault(
            arm,
            trial.arms[index].bundle.as_ref(),
            &kernels,
            &dispatched,
        ) {
            Some(fault) => Err(fault),
            None => Ok(()),
        }
    }

    /// Runs the workload twice and times the second pass. A change of pins
    /// ends every cached plan, so the first pass prepares them again, and it
    /// leaves both arms in the same state whatever ran before the step. Its
    /// failures, its tokens and its memory count like the second's. A first
    /// pass that counted a failure is not timed: the request is not run twice.
    fn measure(
        &mut self,
        trial: &mut KernelTrial,
        arm: Arm,
        index: usize,
    ) -> Result<RunSample, KernelTrialError> {
        let settling = self.run_workload(trial)?;
        trial.note_free_memory(settling.least_free);
        if settling.unreported {
            return Err(KernelTrialError::NoFreeMemory);
        }
        let timed = if settling.errors > 0 {
            None
        } else {
            let mut pass = self.run_workload(trial)?;
            trial.note_free_memory(pass.least_free);
            if pass.unreported {
                return Err(KernelTrialError::NoFreeMemory);
            }
            pass.read(settling.least_free);
            Some(pass)
        };
        let passes = if timed.is_some() { 2 } else { 1 };
        let pass = timed.as_ref().unwrap_or(&settling);
        let no_latency = KernelTrialError::NoLatency { arm };
        let [primary, ttft, tpot, p95] =
            latencies(&pass.timings, trial.workload.primary).ok_or(no_latency.clone())?;
        let free = pass.least_free.ok_or(no_latency)?;
        let peak = trial
            .total_memory
            .checked_sub(free)
            .filter(|peak| *peak > 0)
            .ok_or(KernelTrialError::DeviceMemoryTotalTooSmall {
                total: trial.total_memory,
                free,
            })?;
        Ok(RunSample {
            arm,
            primary_latency_us: primary,
            ttft_us: ttft,
            tpot_us: tpot,
            p95_latency_us: p95,
            peak_memory_bytes: peak,
            errors: settling.errors + timed.as_ref().map_or(0, |pass| pass.errors),
            requests: passes * trial.workload.requests.len() as u64,
            correct: !trial.arms[index].diverged
                && settling.matches(&trial.reference)
                && pass.matches(&trial.reference),
        })
    }

    fn free_device_memory(&self, device: &DeviceId) -> Option<u64> {
        self.runtime
            .providers()
            .provider_arc(self.provider_binding.as_str())?
            .free_memory_bytes(device)
    }

    fn run_workload(&mut self, trial: &KernelTrial) -> Result<Pass, KernelTrialError> {
        let provider = self
            .runtime
            .providers()
            .provider_arc(self.provider_binding.as_str())
            .ok_or(KernelTrialError::NoFreeMemory)?;
        let micros = |from: Duration, to: Duration| to.saturating_sub(from).as_secs_f64() * 1e6;
        let mut pass = Pass::default();
        for (index, request) in trial.workload.requests.iter().enumerate() {
            let mut tokens = Vec::new();
            let mut arrivals = Vec::new();
            // Read at the start of the request, so that a peak before its first
            // token is seen, and again at each token.
            pass.read(provider.free_memory_bytes(&trial.device));
            let started = (trial.clock)();
            let generation = self.generate_streaming(request.clone(), None, &mut |event| {
                if let GenerationStreamEvent::Token { token_id, .. } = event {
                    arrivals.push((trial.clock)());
                    tokens.push(token_id);
                    pass.read(provider.free_memory_bytes(&trial.device));
                }
                ControlFlow::Continue(())
            });
            let ended = (trial.clock)();
            if let Err(error) = generation {
                pass.errors += 1;
                pass.first_error.get_or_insert((index, error));
                pass.tokens.push(None);
                continue;
            }
            pass.timings.push(Timing {
                ttft_us: arrivals.first().map(|first| micros(started, *first)),
                tpot_us: match arrivals.as_slice() {
                    [first, .., last] => Some(micros(*first, *last) / (arrivals.len() - 1) as f64),
                    _ => None,
                },
                end_to_end_us: micros(started, ended),
            });
            pass.tokens.push(Some(tokens));
        }
        Ok(pass)
    }
}
