//! Promotion of delivered kernels: one [`TargetPromotionController`] per
//! operator drives the pin in force.
//!
//! A generation is what serves an operator: 0 is no pin, the built-in
//! kernels, and each delivered bundle has its own number. The caller measures
//! (`ab_comparison`) and observes; nothing here measures, reads a clock or
//! runs on a token step. A swap reaches the next plan, never a running one.
//!
//! A swap or a revocation made outside can change what serves. Every method
//! looks first, and the controller continues from what it finds.
//!
//! While an operator's promotions are held, evidence and observations are
//! refused: what serves then changes only by a swap, a rollback asked for or a
//! revocation.

use std::{error::Error, fmt};

use super::*;
use crate::device::DeviceId;
use crate::tuning_campaign::{StopReason, TuningCampaign};
use crate::tuning_policy::{
    DisabledOptimizationError, Optimization, select_path_under, validate_disabled_optimizations,
};
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardObservation, HardwareTarget, ObservationOutcome,
    ObservationWindows, PromotionPolicy, PromotionRecord, RollbackRecord,
    TargetPromotionController, TuningPromotionError,
};

const BUILT_IN: PreparedKernelGeneration = PreparedKernelGeneration::new(0);

/// The promotion of one operator.
pub(super) struct OperatorPromotion {
    pub(super) controller: TargetPromotionController,
    windows: ObservationWindows,
    /// The last tick of the rollback window of the last promotion, and the
    /// bundle it replaced. A revocation of the promoted kernel leaves it: the
    /// bundle replaced is still kept, and until then only.
    release: Option<(u64, KernelBundleIdentity)>,
    /// In order; only the last can be open.
    holds: Vec<KernelPromotionHold>,
    /// The last tuning campaign, running or over.
    pub(super) campaign: Option<TuningCampaign>,
}

impl OperatorPromotion {
    /// A swap made outside: what it keeps is no longer the promotion's, and the
    /// campaign stops.
    pub(super) fn swapped(&mut self) {
        self.release = None;
        if let Some(campaign) = &mut self.campaign {
            campaign.stop(StopReason::ServingChanged);
        }
    }

    /// The reason of the hold in force.
    fn held(&self) -> Option<&str> {
        let last = self.holds.last().filter(|hold| hold.resumed.is_none())?;
        Some(&last.reason)
    }

    /// The length of the rollback window of a promotion, in ticks.
    pub(super) fn rollback_window(&self) -> u64 {
        self.windows.rollback_window_ticks()
    }

    /// Whether a promotion's replaced kernel is still kept for a rollback. A
    /// new promotion now would take its place and the kernel would lose it.
    pub(super) fn rollback_pending(&self) -> bool {
        self.release.is_some()
    }

    pub(super) fn refuse_if_held(&self) -> Result<(), KernelPromotionError> {
        match self.held() {
            Some(reason) => Err(KernelPromotionError::Held {
                reason: reason.to_owned(),
            }),
            None => Ok(()),
        }
    }

    fn hold(&mut self, reason: &str) {
        self.holds.push(KernelPromotionHold {
            tick: self.controller.now_tick(),
            generation: self.controller.active(),
            reason: reason.to_owned(),
            resumed: None,
        });
    }
}

#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum KernelPromotionError {
    /// [`Runtime::start_kernel_promotions`] was not called for the operator.
    NotStarted,
    /// The operator has its promotions: starting again would forget its bars.
    AlreadyStarted,
    UnknownProvider {
        provider: String,
    },
    /// The Provider prepares no kernel for the architecture, or CPU model.
    UndeclaredArchitecture {
        architecture: String,
    },
    /// The Provider does not say what the Device is.
    UnreportedHardware,
    /// The Provider reports other hardware than the target: another driver, or
    /// another set of CPU features.
    OtherHardware {
        target: String,
        reported: Vec<String>,
    },
    /// No bundle of the operator has this number.
    UnknownGeneration(PreparedKernelGeneration),
    /// The candidate was delivered to another Provider than the target's.
    OtherProvider {
        provider: String,
    },
    /// The candidate was prepared for another architecture, or CPU model, than
    /// the target's.
    OtherArchitecture {
        architecture: String,
    },
    /// The candidate cannot be pinned, and is not promoted.
    Pin(KernelPinRefusal),
    Controller(TuningPromotionError),
    /// A hold, resume or rollback gave a blank reason.
    EmptyReason,
    /// The operator's promotions are held: nothing was decided or observed.
    Held {
        reason: String,
    },
    AlreadyHeld {
        reason: String,
    },
    NotHeld,
    /// The tuning policy disables an optimization nothing knows, or without a
    /// reason: it may have meant to hold the promotions.
    Policy(DisabledOptimizationError),
    /// The tuning policy disables `adaptive_retuning`: no resume lifts it.
    HeldByPolicy {
        reason: String,
    },
}

impl fmt::Display for KernelPromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotStarted => f.write_str("kernel promotions are not started for the operator"),
            Self::AlreadyStarted => {
                f.write_str("kernel promotions are already started for the operator")
            }
            Self::UnknownProvider { provider } => write!(f, "no Provider '{provider}'"),
            Self::UndeclaredArchitecture { architecture } => {
                write!(f, "the Provider prepares no kernel for '{architecture}'")
            }
            Self::UnreportedHardware => {
                f.write_str("the Provider does not report what the Device is")
            }
            Self::OtherHardware { target, reported } => write!(
                f,
                "the target is '{target}' and the Provider reports '{}'",
                reported.join("', '")
            ),
            Self::UnknownGeneration(generation) => {
                write!(f, "no bundle is generation {}", generation.value())
            }
            Self::OtherProvider { provider } => {
                write!(f, "the bundle was delivered to Provider '{provider}'")
            }
            Self::OtherArchitecture { architecture } => {
                write!(f, "the bundle was prepared for '{architecture}'")
            }
            Self::Pin(refusal) => write!(f, "{refusal}"),
            Self::Controller(error) => write!(f, "{error}"),
            Self::EmptyReason => f.write_str("the reason is blank"),
            Self::Held { reason } => write!(f, "kernel promotions are held: {reason}"),
            Self::AlreadyHeld { reason } => {
                write!(f, "kernel promotions are already held: {reason}")
            }
            Self::Policy(DisabledOptimizationError::UnknownOptimization(name)) => {
                write!(
                    f,
                    "the tuning policy disables an unknown optimization '{name}'"
                )
            }
            Self::Policy(DisabledOptimizationError::EmptyReason) => {
                f.write_str("the tuning policy disables an optimization without a reason")
            }
            Self::NotHeld => f.write_str("kernel promotions are not held"),
            Self::HeldByPolicy { reason } => {
                write!(f, "the tuning policy holds kernel promotions: {reason}")
            }
        }
    }
}

impl Error for KernelPromotionError {}

/// One hold of an operator's promotions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelPromotionHold {
    pub tick: u64,
    /// What served when the hold began.
    pub generation: PreparedKernelGeneration,
    pub reason: String,
    /// `None` while the hold is in force.
    pub resumed: Option<KernelPromotionResume>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelPromotionResume {
    pub tick: u64,
    pub reason: String,
}

fn require_reason(reason: &str) -> Result<(), KernelPromotionError> {
    if reason.trim().is_empty() {
        return Err(KernelPromotionError::EmptyReason);
    }
    Ok(())
}

/// The promotions of one operator. It names bundles and holds measured
/// summaries, never a payload.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelPromotionReport {
    pub target: HardwareTarget,
    /// What serves now.
    pub generation: PreparedKernelGeneration,
    /// Its bundle; `None` for the built-in kernels.
    pub bundle: Option<KernelBundleIdentity>,
    pub decisions: Vec<PromotionRecord>,
    pub rollbacks: Vec<RollbackRecord>,
    /// The bundles that only new evidence can promote again.
    pub barred: Vec<KernelBundleIdentity>,
    /// Why the promotions are held now, if they are.
    pub held: Option<String>,
    pub holds: Vec<KernelPromotionHold>,
}

/// The accelerator architecture, or CPU model, of `target`.
fn architecture_of(target: &HardwareTarget) -> &str {
    match target.device() {
        DeviceTarget::Accelerator { architecture } => architecture,
        DeviceTarget::Cpu { model, .. } => model,
    }
}

impl Runtime {
    /// The number of `bundle` among the generations of `operator`, 0 for no
    /// bundle: what `ab_comparison::AbSpec` names. It stays for the life of
    /// the Runtime. `None` if the bundle was never delivered for the operator.
    pub fn kernel_generation(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
    ) -> Option<PreparedKernelGeneration> {
        let Some(bundle) = bundle else {
            return Some(BUILT_IN);
        };
        let state = &mut self.kernel_delivery;
        let numbered = state.generations.entry(operator.clone()).or_default();
        let index = match numbered.iter().position(|known| known == bundle) {
            Some(index) => index,
            None => {
                state.delivered.values().find(|kernel| {
                    kernel.operator == *operator && kernel.record.identity() == bundle
                })?;
                numbered.push(bundle.clone());
                numbered.len() - 1
            }
        };
        Some(PreparedKernelGeneration::new(index as u64 + 1))
    }

    /// The bundle of a generation: `Some(None)` for the built-in kernels.
    fn generation_bundle(
        &self,
        operator: &OperatorId,
        generation: PreparedKernelGeneration,
    ) -> Option<Option<KernelBundleIdentity>> {
        if generation == BUILT_IN {
            return Some(None);
        }
        let index = usize::try_from(generation.value() - 1).ok()?;
        let bundle = self.kernel_delivery.generations.get(operator)?.get(index)?;
        Some(Some(bundle.clone()))
    }

    pub(super) fn generation_in_force(
        &mut self,
        operator: &OperatorId,
    ) -> PreparedKernelGeneration {
        let bundle = self.pinned_bundle(operator).cloned();
        // A pinned bundle was delivered, so it has a number.
        self.kernel_generation(operator, bundle.as_ref())
            .unwrap_or(BUILT_IN)
    }

    /// The hardware target of `device`, as its Provider reports it: what
    /// evidence measured here is evidence for.
    pub fn hardware_target(
        &self,
        provider: &str,
        device: &DeviceId,
    ) -> Result<HardwareTarget, KernelPromotionError> {
        let reported = self
            .providers()
            .provider_arc(provider)
            .ok_or_else(|| KernelPromotionError::UnknownProvider {
                provider: provider.to_owned(),
            })?
            .hardware_identity(device)
            .ok_or(KernelPromotionError::UnreportedHardware)?;
        HardwareTarget::new(provider, reported.device, reported.driver_major)
            .map_err(KernelPromotionError::Controller)
    }

    /// Starts deciding the promotions of `operator` on `target`, from what
    /// serves it now. The target must be hardware the Provider prepares kernels
    /// for, and what it reports of it ([`Self::hardware_target`]). Its driver or
    /// runtime major version is the caller's word where the Provider reports
    /// nothing.
    pub fn start_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        target: HardwareTarget,
        policy: PromotionPolicy,
        windows: ObservationWindows,
    ) -> Result<(), KernelPromotionError> {
        if self.kernel_delivery.promotions.contains_key(operator) {
            return Err(KernelPromotionError::AlreadyStarted);
        }
        validate_disabled_optimizations(&self.runtime_config().tuning.disabled_optimizations)
            .map_err(KernelPromotionError::Policy)?;
        let provider = self
            .providers()
            .provider_arc(target.provider())
            .ok_or_else(|| KernelPromotionError::UnknownProvider {
                provider: target.provider().to_owned(),
            })?;
        let architecture = architecture_of(&target);
        let mut declared = provider
            .kernel_preparation_api()
            .map(|api| api.capability().targets)
            .unwrap_or_default();
        declared.retain(|declared| declared.architecture == architecture);
        if declared.is_empty() {
            return Err(KernelPromotionError::UndeclaredArchitecture {
                architecture: architecture.to_owned(),
            });
        }
        let mut reported = Vec::new();
        for declared in &declared {
            match self.hardware_target(target.provider(), declared.device.id()) {
                Ok(found) if reported.contains(&found) => {}
                Ok(found) => reported.push(found),
                Err(KernelPromotionError::UnreportedHardware) => {}
                Err(error) => return Err(error),
            }
        }
        if !reported.is_empty() && !reported.contains(&target) {
            return Err(KernelPromotionError::OtherHardware {
                target: target.key(),
                reported: reported.iter().map(HardwareTarget::key).collect(),
            });
        }
        let active = self.generation_in_force(operator);
        let mut promotion = OperatorPromotion {
            controller: TargetPromotionController::new(target, active, policy, windows),
            windows,
            release: None,
            holds: Vec::new(),
            campaign: None,
        };
        if let Some(reason) = self.policy_hold() {
            promotion.hold(reason);
        }
        self.kernel_delivery
            .promotions
            .insert(operator.clone(), promotion);
        Ok(())
    }

    /// The reason the tuning policy holds every operator, if it does.
    fn policy_hold(&self) -> Option<&str> {
        let disabled = &self.runtime_config().tuning.disabled_optimizations;
        select_path_under(Optimization::AdaptiveRetuning, disabled).1
    }

    /// Holds the operator's promotions: until resumed, no evidence promotes and
    /// no observation rolls back. [`Self::swap_kernel_pin`],
    /// [`Self::request_kernel_rollback`] and
    /// [`Self::advance_kernel_promotions`] still act, and ticks still count
    /// against the windows.
    pub fn hold_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<(), KernelPromotionError> {
        require_reason(reason)?;
        self.with_promotion(operator, |_, promotion| {
            if let Some(reason) = promotion.held() {
                return Err(KernelPromotionError::AlreadyHeld {
                    reason: reason.to_owned(),
                });
            }
            promotion.hold(reason);
            Ok(())
        })
    }

    /// Ends the hold in force. A hold of the tuning policy stays.
    pub fn resume_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<(), KernelPromotionError> {
        require_reason(reason)?;
        self.with_promotion(operator, |runtime, promotion| {
            if let Some(reason) = runtime.policy_hold() {
                return Err(KernelPromotionError::HeldByPolicy {
                    reason: reason.to_owned(),
                });
            }
            let tick = promotion.controller.now_tick();
            let hold = promotion
                .holds
                .last_mut()
                .filter(|hold| hold.resumed.is_none())
                .ok_or(KernelPromotionError::NotHeld)?;
            hold.resumed = Some(KernelPromotionResume {
                tick,
                reason: reason.to_owned(),
            });
            Ok(())
        })
    }

    /// Runs `run` on the operator's promotion, brought up to what serves now.
    pub(super) fn with_promotion<T>(
        &mut self,
        operator: &OperatorId,
        run: impl FnOnce(&mut Self, &mut OperatorPromotion) -> Result<T, KernelPromotionError>,
    ) -> Result<T, KernelPromotionError> {
        let in_force = self.generation_in_force(operator);
        let mut promotion = self
            .kernel_delivery
            .promotions
            .remove(operator)
            .ok_or(KernelPromotionError::NotStarted)?;
        promotion.controller.continue_from(in_force);
        self.check_campaign(operator, &mut promotion);
        let result = run(self, &mut promotion);
        self.kernel_delivery
            .promotions
            .insert(operator.clone(), promotion);
        result
    }

    /// Decides `evidence` and, if it promotes, pins its candidate. An offer
    /// for manual promotion applies only with `operator_approves_manual`. A
    /// candidate that cannot be pinned, or that was prepared by another Provider
    /// or for another architecture than the target's, leaves the controller as
    /// it was. Refused while the promotions are held.
    pub fn submit_kernel_evidence(
        &mut self,
        operator: &OperatorId,
        evidence: AbEvidence,
        operator_approves_manual: bool,
    ) -> Result<PromotionRecord, KernelPromotionError> {
        self.with_promotion(operator, |runtime, promotion| {
            promotion.refuse_if_held()?;
            runtime.decide_and_pin(operator, promotion, evidence, operator_approves_manual)
        })
    }

    /// [`Self::submit_kernel_evidence`] on a promotion that is not held.
    pub(super) fn decide_and_pin(
        &mut self,
        operator: &OperatorId,
        promotion: &mut OperatorPromotion,
        evidence: AbEvidence,
        operator_approves_manual: bool,
    ) -> Result<PromotionRecord, KernelPromotionError> {
        let mut controller = promotion.controller.clone();
        let previous = controller.active();
        let candidate = evidence.candidate;
        let decision = controller.submit(evidence.clone(), operator_approves_manual);
        let promoted = controller.active() != previous;
        if promoted {
            let bundle = self
                .generation_bundle(operator, candidate)
                .ok_or(KernelPromotionError::UnknownGeneration(candidate))?;
            if let Some(bundle) = &bundle {
                self.check_delivered_on(operator, bundle, controller.target())?;
            }
            let cause = KernelPinCause::Promotion {
                evidence_id: evidence.evidence_id.clone(),
            };
            let replaced = self
                .change_kernel_pin(operator, bundle.as_ref(), cause)
                .map_err(KernelPromotionError::Pin)?;
            let deadline = controller
                .now_tick()
                .saturating_add(promotion.windows.rollback_window_ticks());
            promotion.release = replaced.map(|replaced| (deadline, replaced));
        }
        promotion.controller = controller;
        Ok(PromotionRecord {
            evidence,
            decision,
            promoted,
        })
    }

    /// Refuses a bundle whose kernel runs on another Provider or architecture
    /// than `target`: what was measured there says nothing of it.
    pub(crate) fn check_delivered_on(
        &self,
        operator: &OperatorId,
        bundle: &KernelBundleIdentity,
        target: &HardwareTarget,
    ) -> Result<(), KernelPromotionError> {
        let kernels = self
            .delivered_kernels()
            .filter(|kernel| kernel.operator == *operator && kernel.record.identity() == bundle);
        for kernel in kernels {
            if kernel.provider.as_str() != target.provider() {
                return Err(KernelPromotionError::OtherProvider {
                    provider: kernel.provider.as_str().to_owned(),
                });
            }
            if kernel.architecture != architecture_of(target) {
                return Err(KernelPromotionError::OtherArchitecture {
                    architecture: kernel.architecture.clone(),
                });
            }
        }
        Ok(())
    }

    /// Feeds one observation of the promoted kernel. A regression inside the
    /// observation window pins what it replaced, or nothing if that can no
    /// longer be pinned, and releases the regressed kernel. Refused while the
    /// promotions are held.
    pub fn observe_promoted_kernel(
        &mut self,
        operator: &OperatorId,
        observation: &GuardObservation,
    ) -> Result<ObservationOutcome, KernelPromotionError> {
        self.with_promotion(operator, |runtime, promotion| {
            promotion.refuse_if_held()?;
            let mut outcome = promotion
                .controller
                .observe(observation)
                .map_err(KernelPromotionError::Controller)?;
            if let ObservationOutcome::RolledBack(record) = &mut outcome {
                *record = runtime.pin_rolled_back(operator, promotion, record);
            }
            Ok(outcome)
        })
    }

    /// An operator's rollback of the promotion in force, while its rollback
    /// window is open. The record keeps `reason`.
    pub fn request_kernel_rollback(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<RollbackRecord, KernelPromotionError> {
        require_reason(reason)?;
        self.with_promotion(operator, |runtime, promotion| {
            let record = promotion
                .controller
                .request_rollback_because(reason)
                .map_err(KernelPromotionError::Controller)?;
            Ok(runtime.pin_rolled_back(operator, promotion, &record))
        })
    }

    /// Puts the generation a rollback restored in force, or the built-in
    /// kernels when it cannot be pinned. Returns the record with `to` set to
    /// what serves, and settles the controller's record of it the same way.
    fn pin_rolled_back(
        &mut self,
        operator: &OperatorId,
        promotion: &mut OperatorPromotion,
        record: &RollbackRecord,
    ) -> RollbackRecord {
        let pinned = self
            .generation_bundle(operator, record.to)
            .is_some_and(|bundle| {
                self.change_kernel_pin(
                    operator,
                    bundle.as_ref(),
                    KernelPinCause::Rollback(record.clone()),
                )
                .is_ok()
            });
        let record = if pinned {
            record.clone()
        } else {
            RollbackRecord {
                to: BUILT_IN,
                ..record.clone()
            }
        };
        if !pinned {
            // Unpinning is never refused.
            let _ =
                self.change_kernel_pin(operator, None, KernelPinCause::Rollback(record.clone()));
            promotion.controller.settle_last_rollback(BUILT_IN);
        }
        // The regressed kernel is not one to swap back to.
        self.end_kernel_rollback(operator);
        promotion.release = None;
        record
    }

    /// Advances the operator's ticks. Once the rollback window of the
    /// promotion in force has ended, the kernel it replaced is no longer kept.
    pub fn advance_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        ticks: u64,
    ) -> Result<u64, KernelPromotionError> {
        self.with_promotion(operator, |runtime, promotion| {
            let now = promotion
                .controller
                .advance(ticks)
                .map_err(KernelPromotionError::Controller)?;
            if let Some(campaign) = &mut promotion.campaign {
                campaign.refresh_budget(now);
            }
            if let Some((_, replaced)) = promotion.release.take_if(|(deadline, _)| now > *deadline)
                // An explicit swap may have kept another bundle since.
                && runtime.kernel_delivery.rollback.get(operator) == Some(&replaced)
            {
                runtime.end_kernel_rollback(operator);
            }
            Ok(now)
        })
    }

    /// What serves `operator` and what was decided for it. `None` if its
    /// promotions were not started.
    pub fn kernel_promotion_report(
        &mut self,
        operator: &OperatorId,
    ) -> Option<KernelPromotionReport> {
        self.with_promotion(operator, |runtime, promotion| {
            let controller = &promotion.controller;
            let numbered = runtime.kernel_delivery.generations.get(operator);
            let barred = numbered
                .into_iter()
                .flatten()
                .zip(1..)
                .filter(|(_, number)| controller.is_barred(PreparedKernelGeneration::new(*number)))
                .map(|(bundle, _)| bundle.clone())
                .collect();
            Ok(KernelPromotionReport {
                target: controller.target().clone(),
                generation: controller.active(),
                bundle: runtime
                    .generation_bundle(operator, controller.active())
                    .flatten(),
                decisions: controller.decisions().to_vec(),
                rollbacks: controller.rollbacks().to_vec(),
                barred,
                held: promotion.held().map(str::to_owned),
                holds: promotion.holds.clone(),
            })
        })
        .ok()
    }
}
