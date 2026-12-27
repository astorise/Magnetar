//! What a kernel trial (`ProductionLoadedModel::begin_kernel_trial`) asks of
//! the Runtime: the pins of one arm for the length of one step.
//!
//! These pins are not a swap. Nothing is recorded, no campaign stops, the
//! bundle kept to swap back to stays and no kernel counts as pinned before.

use super::tuning::Gone;
use super::*;
use crate::kernel_registry::{KernelPinSet, KernelRegistryError};
use crate::tuning_promotion::{HardwareTarget, PromotionPolicy};

/// Why the pins of a trial arm could not be read: the arm was refused, or
/// the pins it replaced could not be put back after the reading.
pub(crate) enum TrialPinError {
    Enter(KernelPinRefusal),
    NotRestored(KernelRegistryError),
}

/// What a trial takes from an operator's promotions.
pub(crate) struct KernelTrialTerms {
    pub(crate) target: HardwareTarget,
    pub(crate) policy: PromotionPolicy,
    /// What serves the operator now; `None` for the built-in kernels.
    pub(crate) incumbent: Option<KernelBundleIdentity>,
}

impl Runtime {
    pub(crate) fn kernel_trial_terms(
        &mut self,
        operator: &OperatorId,
    ) -> Result<KernelTrialTerms, KernelPromotionError> {
        self.with_promotion(operator, |runtime, promotion| {
            Ok(KernelTrialTerms {
                target: promotion.controller.target().clone(),
                policy: *promotion.controller.policy(),
                incumbent: runtime.pinned_bundle(operator).cloned(),
            })
        })
    }

    /// Pins `bundle`, or nothing, for `operator` and returns the kernels that
    /// were pinned, for [`Self::leave_trial_arm`]. The registry's revision
    /// moves even if the pins do not, so every arm prepares its plans anew.
    pub(crate) fn enter_trial_arm(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
    ) -> Result<Vec<KernelId>, KernelPinRefusal> {
        let (unpin, pin) = self.pin_change(operator, bundle)?;
        let previous = unpin
            .iter()
            .filter(|kernel| self.kernel_registry().is_pinned(kernel))
            .cloned()
            .collect();
        if let Err(error) = self.kernel_registry_mut().swap_pins(&unpin, &pin) {
            let error = refuse(
                KernelDeliveryStep::Registration,
                KernelDeliveryCause::Registry(error),
            );
            return Err(KernelPinRefusal {
                operator: operator.clone(),
                bundle: bundle.expect("only a pin can be refused").clone(),
                reason: KernelPinRefusalReason::NotPrepared(error),
            });
        }
        Ok(previous)
    }

    /// Puts back the pins that were in force before the arm, and returns the
    /// registry's refusal if it cannot. Nothing revokes during a step, so a
    /// refusal means the pins of the step are not what served.
    pub(crate) fn leave_trial_arm(
        &mut self,
        operator: &OperatorId,
        previous: &[KernelId],
    ) -> Result<(), KernelRegistryError> {
        let unpin: Vec<KernelId> = self
            .delivered_kernels()
            .filter(|kernel| kernel.operator == *operator)
            .map(|kernel| kernel.kernel.clone())
            .collect();
        self.kernel_registry_mut().swap_pins(&unpin, previous)
    }

    /// The pins that stand for `bundle`, or for the built-in kernels.
    pub(crate) fn trial_pin_set(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
    ) -> Result<KernelPinSet, TrialPinError> {
        let previous = self
            .enter_trial_arm(operator, bundle)
            .map_err(TrialPinError::Enter)?;
        let pins = self.kernel_registry().pins().clone();
        self.leave_trial_arm(operator, &previous)
            .map_err(TrialPinError::NotRestored)?;
        Ok(pins)
    }

    /// What serves `operator`, if the pins in force are still `pins`.
    pub(crate) fn trial_serving_is(
        &self,
        operator: &OperatorId,
        pins: &KernelPinSet,
        bundle: Option<&KernelBundleIdentity>,
    ) -> bool {
        self.kernel_registry().pins().id() == pins.id() && self.pinned_bundle(operator) == bundle
    }

    /// `Some(true)` if `bundle` was revoked, `Some(false)` if it was
    /// released, `None` if it can still be pinned.
    pub(crate) fn trial_candidate_gone(
        &self,
        operator: &OperatorId,
        bundle: &KernelBundleIdentity,
    ) -> Option<bool> {
        self.candidate_gone(operator, bundle)
            .map(|gone| matches!(gone, Gone::Revoked))
    }

    /// The names of the operator's delivered kernels, each with its bundle.
    pub(crate) fn trial_kernel_names(
        &self,
        operator: &OperatorId,
    ) -> Vec<(String, KernelBundleIdentity)> {
        self.delivered_kernels()
            .filter(|kernel| kernel.operator == *operator)
            .map(|kernel| (kernel.kernel.name.clone(), kernel.record.identity().clone()))
            .collect()
    }

    /// While `running`, nothing is released. Afterwards the next drain looks
    /// at the sets of pins the trial made.
    pub(crate) fn set_trial_step(&mut self, running: bool) {
        self.kernel_delivery.trial_step = running;
        self.kernel_delivery.release_pending = true;
    }

    pub(crate) fn count_pinned_dispatches(&mut self) {
        self.kernel_delivery.trial_dispatched = Some(BTreeSet::new());
    }

    pub(crate) fn take_pinned_dispatches(&mut self) -> BTreeSet<String> {
        self.kernel_delivery
            .trial_dispatched
            .take()
            .unwrap_or_default()
    }

    pub(crate) fn note_pinned_dispatch(&mut self, name: &str) {
        if let Some(dispatched) = &mut self.kernel_delivery.trial_dispatched
            && !dispatched.contains(name)
        {
            dispatched.insert(name.to_owned());
        }
    }
}
