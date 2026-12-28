//! A tuning campaign that a loaded model runs itself, one step at a time
//! (`run-bounded-external-autotuning` task 2.1): a [`KernelTrial`] measures,
//! and the campaign in the Runtime decides.
//!
//! The host starts the campaign, advances the ticks, and calls
//! [`ProductionLoadedModel::step_kernel_tuning`] while it is idle. Idle is the
//! host's contract, and the types enforce it on one loaded model: a request and
//! a step both take the model mutably, so they never overlap. A host that
//! shares the model across threads holds its lock for both. The tuner keeps no
//! copy of the phase. A rollback after promotion stays with
//! `observe_promoted_kernel`.
//!
//! - **Compute** is charged in microseconds: what a step took, a failed one
//!   included, and at least 1 for it.
//! - **Memory** is charged in bytes: only what the Device memory in use rose
//!   above the highest already charged, starting from the memory in use when
//!   the tuner's first trial of the campaign began.

use std::{
    error::Error,
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

use super::kernel_trial::{Clock, monotonic_clock};
use super::*;
use crate::OperatorId;
use crate::ab_comparison::{
    AbRefusal, Arm, Bootstrap, MAX_RESAMPLES, MIN_RESAMPLES, RunSample, mean_p95_us,
};
use crate::kernel_artifact_source::{KernelBundleIdentity, signed_digest_string};
use crate::tuning_campaign::{CampaignPhase, CanarySample, TuningCampaignError, TuningTurn};
use crate::tuning_promotion::is_identifier;

/// An evidence id has 128 characters: the prefix, the manifest digest (71), the
/// round number (20) and two separators.
const MAX_EVIDENCE_PREFIX: usize = 128 - 71 - 20 - 2;

/// The evidence rounds of every tuner in the process. A round is numbered
/// once, so two tuners with one prefix never give two evidence ids alike.
static EVIDENCE_ROUNDS: AtomicU64 = AtomicU64::new(0);

/// How a [`KernelTuner`] measures.
#[derive(Clone, Debug)]
pub struct KernelTunerConfig {
    pub trial: KernelTrialConfig,
    /// Evidence ids are `<prefix>:<manifest digest>:<round>`, the round
    /// numbered across the process, so tuners may share a prefix. At most 35
    /// characters of `[A-Za-z0-9_.:+-]`.
    pub evidence_prefix: String,
    pub bootstrap: Bootstrap,
}

/// What one call did.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTuningStep {
    /// The campaign's phase after the call.
    pub phase: CampaignPhase,
    /// The run of the call, if it ran one.
    pub ran: Option<KernelTrialProgress>,
    /// Whether the call gave the campaign a finished trial.
    pub submitted: bool,
    /// Why the call gave up the candidate: it gives other tokens than what
    /// serves, or the workload never runs it.
    pub dropped: Option<KernelTrialError>,
}

impl KernelTuningStep {
    fn at(phase: CampaignPhase) -> Self {
        Self {
            phase,
            ran: None,
            submitted: false,
            dropped: None,
        }
    }
}

/// Why a call did nothing, or what ended its trial.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelTuningError {
    Campaign(TuningCampaignError),
    Trial(KernelTrialError),
    /// The configuration could not give evidence.
    Config(&'static str),
}

impl fmt::Display for KernelTuningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Campaign(error) => write!(f, "{error}"),
            Self::Trial(error) => write!(f, "{error}"),
            Self::Config(reason) => f.write_str(reason),
        }
    }
}

impl Error for KernelTuningError {}

/// A trial and the kind of turn it was begun for.
struct Turn {
    canary: bool,
    trial: KernelTrial,
}

/// The host's side of a campaign, for
/// [`ProductionLoadedModel::step_kernel_tuning`].
pub struct KernelTuner {
    operator: OperatorId,
    workload: KernelTrialWorkload,
    pub(super) config: KernelTunerConfig,
    /// The campaign the turn and the charged memory are of.
    campaign: Option<u64>,
    turn: Option<Turn>,
    charged_memory: Option<u64>,
    clock: Clock,
}

impl KernelTuner {
    /// Refuses a configuration that could not give evidence.
    pub fn new(
        operator: OperatorId,
        workload: KernelTrialWorkload,
        config: KernelTunerConfig,
    ) -> Result<Self, KernelTuningError> {
        let prefix = &config.evidence_prefix;
        if !is_identifier(prefix) || prefix.len() > MAX_EVIDENCE_PREFIX {
            return Err(KernelTuningError::Config(
                "the evidence prefix is not an identifier of at most 35 characters",
            ));
        }
        if !(MIN_RESAMPLES..=MAX_RESAMPLES).contains(&config.bootstrap.resamples) {
            return Err(KernelTuningError::Config(
                "the bootstrap resamples are out of range",
            ));
        }
        Ok(Self {
            operator,
            workload,
            config,
            campaign: None,
            turn: None,
            charged_memory: None,
            clock: monotonic_clock(),
        })
    }

    #[cfg(test)]
    pub(super) fn set_clock(&mut self, clock: Clock) {
        self.clock = clock;
    }

    /// The id of the next round's evidence, `<prefix>:<digest>:<round>`.
    pub(super) fn next_evidence_id(&self, candidate: &KernelBundleIdentity) -> String {
        let round = EVIDENCE_ROUNDS.fetch_add(1, Ordering::Relaxed);
        format!(
            "{}:{}:{round}",
            self.config.evidence_prefix,
            signed_digest_string(candidate.manifest_digest()),
        )
    }
}

/// Whether `error` is the candidate's own: another trial would give it again.
fn is_not_comparable(error: &KernelTrialError) -> bool {
    matches!(
        error,
        KernelTrialError::NotDispatched {
            arm: Arm::Candidate
        } | KernelTrialError::Comparison(AbRefusal::CorrectnessFailed { .. })
    )
}

/// The tail latencies of a canary trial. The candidate rounds up and the
/// incumbent down, so that rounding never hides a regression.
pub(super) fn canary_sample(runs: &[RunSample]) -> CanarySample {
    CanarySample {
        candidate_p95_us: mean_p95_us(runs, Arm::Candidate).ceil() as u64,
        incumbent_p95_us: mean_p95_us(runs, Arm::Incumbent).floor() as u64,
    }
}

impl ProductionLoadedModel {
    /// Takes the next step of the operator's tuning campaign: at most one step
    /// of one arm of a trial, or the submission of a finished trial. A step of
    /// a warm-up runs the workload three times; a measured run, twice.
    ///
    /// A campaign that is over runs nothing. A running one of a held operator
    /// is refused, and goes on once the hold is lifted. A candidate that gives
    /// other tokens or never runs is given up. Another error of a trial ends
    /// the trial: a later call begins another while the campaign runs.
    pub fn step_kernel_tuning(
        &mut self,
        tuner: &mut KernelTuner,
    ) -> Result<KernelTuningStep, KernelTuningError> {
        use KernelTuningError::Campaign;

        let TuningTurn {
            campaign,
            phase,
            candidate,
        } = self
            .runtime
            .tuning_turn(&tuner.operator)
            .map_err(Campaign)?;
        // Another campaign, even of the same candidates, measures and pays for
        // itself.
        if tuner.campaign.replace(campaign) != Some(campaign) {
            self.drop_tuning_turn(tuner);
            tuner.charged_memory = None;
        }
        let Some(candidate) = candidate else {
            self.drop_tuning_turn(tuner);
            return Ok(KernelTuningStep::at(phase));
        };
        let canary = matches!(phase, CampaignPhase::Canary { .. });
        let serving = self
            .runtime
            .kernel_trial_terms(&tuner.operator)
            .map_err(|error| Campaign(error.into()))?
            .incumbent;
        let moved_on = tuner.turn.as_ref().is_some_and(|turn| {
            turn.canary != canary
                || turn.trial.candidate() != Some(&candidate)
                || turn.trial.incumbent() != serving.as_ref()
        });
        if moved_on {
            self.drop_tuning_turn(tuner);
        }
        match tuner.turn.take() {
            Some(turn) if turn.trial.is_finished() => {
                self.submit_tuning_turn(tuner, &candidate, turn)
            }
            turn => self.run_tuning_turn(tuner, &candidate, canary, turn),
        }
    }

    /// Forgets the trial in progress and its pin sets.
    fn drop_tuning_turn(&mut self, tuner: &mut KernelTuner) {
        if tuner.turn.take().is_some() {
            self.release_unused_kernels();
        }
    }

    fn run_tuning_turn(
        &mut self,
        tuner: &mut KernelTuner,
        candidate: &KernelBundleIdentity,
        canary: bool,
        turn: Option<Turn>,
    ) -> Result<KernelTuningStep, KernelTuningError> {
        let started = (tuner.clock)();
        let mut turn = match turn {
            Some(turn) => Ok(turn),
            None => self
                .begin_kernel_trial(
                    &tuner.operator,
                    Some(candidate),
                    tuner.workload.clone(),
                    tuner.config.trial,
                )
                .map(|mut trial| {
                    trial.set_clock(tuner.clock.clone());
                    tuner.charged_memory.get_or_insert(trial.used_at_start());
                    Turn { canary, trial }
                }),
        };
        let ran = turn
            .as_mut()
            .map_err(|error| error.clone())
            .and_then(|turn| self.step_kernel_trial(&mut turn.trial));
        let spent = (tuner.clock)().saturating_sub(started);
        let compute = u64::try_from(spent.as_nanos().div_ceil(1000))
            .unwrap_or(u64::MAX)
            .max(1);
        let most_used = turn.as_ref().map_or(0, |turn| turn.trial.most_used());
        let charged = tuner.charged_memory.unwrap_or(0);
        match self.charge_tuning_campaign(
            &tuner.operator,
            compute,
            most_used.saturating_sub(charged),
        ) {
            Ok(()) => tuner.charged_memory = tuner.charged_memory.map(|c| c.max(most_used)),
            // The campaign stopped itself: nothing is left to charge.
            Err(TuningCampaignError::Finished { .. }) => {}
            Err(error) => return Err(KernelTuningError::Campaign(error)),
        }
        let ran = match ran {
            Ok(progress) => {
                tuner.turn = turn.ok();
                Some(progress)
            }
            Err(error) => {
                self.release_unused_kernels();
                if is_not_comparable(&error) {
                    return self.give_up_candidate(tuner, error);
                }
                // What served changed: the campaign stops itself if it was the
                // operator's kernels, and measures again otherwise.
                if error != KernelTrialError::ServingChanged {
                    return Err(KernelTuningError::Trial(error));
                }
                None
            }
        };
        // The charge may have ended the campaign.
        let now = self
            .runtime
            .tuning_turn(&tuner.operator)
            .map_err(KernelTuningError::Campaign)?;
        if now.candidate.is_none() {
            self.drop_tuning_turn(tuner);
        }
        Ok(KernelTuningStep {
            ran,
            ..KernelTuningStep::at(now.phase)
        })
    }

    fn give_up_candidate(
        &mut self,
        tuner: &KernelTuner,
        error: KernelTrialError,
    ) -> Result<KernelTuningStep, KernelTuningError> {
        let phase = self
            .runtime
            .drop_tuning_candidate(&tuner.operator)
            .map_err(KernelTuningError::Campaign)?;
        Ok(KernelTuningStep {
            dropped: Some(error),
            ..KernelTuningStep::at(phase)
        })
    }

    fn submit_tuning_turn(
        &mut self,
        tuner: &mut KernelTuner,
        candidate: &KernelBundleIdentity,
        turn: Turn,
    ) -> Result<KernelTuningStep, KernelTuningError> {
        let id = tuner.next_evidence_id(candidate);
        // Also for a canary: it refuses a candidate whose tokens differ.
        let comparison = turn.trial.comparison(&id, tuner.config.bootstrap);
        let sample = canary_sample(turn.trial.runs());
        // The trial's pins are forgotten before the campaign swaps any.
        drop(turn.trial);
        self.release_unused_kernels();
        let evidence = match comparison {
            Ok(comparison) => comparison.evidence,
            Err(error) if is_not_comparable(&error) => {
                return self.give_up_candidate(tuner, error);
            }
            Err(error) => return Err(KernelTuningError::Trial(error)),
        };
        let phase = if turn.canary {
            self.observe_tuning_canary(&tuner.operator, sample)
        } else {
            self.submit_tuning_evidence(&tuner.operator, evidence)
        }
        .map_err(KernelTuningError::Campaign)?;
        Ok(KernelTuningStep {
            submitted: true,
            ..KernelTuningStep::at(phase)
        })
    }
}
