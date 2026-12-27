//! Which delivered kernels nothing uses any more, and their release.
//!
//! Running requests hold the set of pins their plans were prepared under
//! (`KernelRegistry::drop_unheld_pin_sets`). A kernel replaced, and no longer
//! kept to swap back to, is released once no such set holds it. A revocation
//! asks for the release at once; one the Provider refused waits the same way.
//! Whoever keeps recordings drops those of the dropped sets first
//! (`ProductionLoadedModel::release_unused_kernels`).

use super::*;
use crate::kernel_registry::KernelPinSetId;
use crate::tuning_promotion::RollbackRecord;

/// What happened to delivered kernels since the Runtime started.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Counters {
    swaps: u64,
    rollbacks: u64,
    pub(super) revocations: u64,
    pub(super) releases: u64,
    drains: u64,
}

/// Where a delivered kernel is in its life.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelSwapState {
    /// Prepared and never replaced.
    Prepared,
    Pinned,
    /// Replaced by its operator's last swap, and kept to swap back to.
    KeptForRollback,
    /// To be released. `holders` counts the prepared plans that still hold a
    /// set of pins with it; at zero, the next drain releases it, or the
    /// Provider has refused to so far.
    Draining {
        holders: usize,
    },
    Released,
}

/// One delivered kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSwapStatus {
    pub bundle: KernelBundleIdentity,
    pub operator: OperatorId,
    pub state: KernelSwapState,
    pub revoked: bool,
}

/// What changed a pin.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelPinCause {
    /// [`Runtime::swap_kernel_pin`], with the reason given.
    Swap { reason: String },
    /// The evidence with this id promoted it.
    Promotion { evidence_id: String },
    /// A promotion was undone, by an observation or on request.
    Rollback(RollbackRecord),
    /// The pinned kernel was revoked: the built-in kernels serve the operator.
    Revocation,
}

/// A change of the bundle pinned for an operator. `None` is the built-in
/// kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelPinChange {
    pub operator: OperatorId,
    pub from: Option<KernelBundleIdentity>,
    pub to: Option<KernelBundleIdentity>,
    pub cause: KernelPinCause,
}

/// The delivered kernels and what was done with them.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSwapReport {
    pub kernels: Vec<KernelSwapStatus>,
    /// The last change of each operator's pin, a revocation of the pinned
    /// kernel included ([`KernelPinCause::Revocation`]).
    pub last_changes: Vec<KernelPinChange>,
    /// Swaps that changed the pinned bundle.
    pub swaps: u64,
    /// Those of them that went back to the bundle kept.
    pub rollbacks: u64,
    pub revocations: u64,
    pub releases: u64,
    /// How many times unused kernels were looked for.
    pub drains: u64,
    /// The sets of pins no longer in force that a request still holds.
    pub old_pin_sets: usize,
}

/// The Provider can outlive the Runtime, and prepares a bundle once: a kernel
/// left there could not be delivered to the next Runtime.
impl Drop for Runtime {
    fn drop(&mut self) {
        // Nothing is left to retry with: each refusal is reported instead.
        for (kernel, error) in self.refused_releases() {
            eprintln!(
                "[kernel release] {}: the Provider refused to release it when the Runtime \
                 was dropped: {error:?}",
                kernel.stable_key()
            );
        }
    }
}

impl Runtime {
    /// Records a swap of `operator` from `previous` to `bundle`: the bundle
    /// replaced is kept until the next one.
    pub(super) fn record_swap(
        &mut self,
        operator: &OperatorId,
        previous: Option<&KernelBundleIdentity>,
        bundle: Option<&KernelBundleIdentity>,
        cause: KernelPinCause,
    ) {
        let state = &mut self.kernel_delivery;
        state.release_pending = true;
        if previous == bundle {
            return;
        }
        state.counters.swaps += 1;
        let change = KernelPinChange {
            operator: operator.clone(),
            from: previous.cloned(),
            to: bundle.cloned(),
            cause,
        };
        state.last_changes.insert(operator.clone(), change);
        // A promotion's own swap runs while it is taken out of here.
        if let Some(promotion) = state.promotions.get_mut(operator) {
            promotion.swapped();
        }
        if bundle.is_some() && state.rollback.get(operator) == bundle {
            state.counters.rollbacks += 1;
        }
        match previous {
            Some(previous) => state.rollback.insert(operator.clone(), previous.clone()),
            None => state.rollback.remove(operator),
        };
    }

    /// Stops keeping the bundle `operator`'s last swap replaced, and returns
    /// it. Its kernel is released once nothing uses it.
    pub fn end_kernel_rollback(&mut self, operator: &OperatorId) -> Option<KernelBundleIdentity> {
        let kept = self.kernel_delivery.rollback.remove(operator);
        self.kernel_delivery.release_pending |= kept.is_some();
        kept
    }

    /// Whether the kernel was replaced and is not kept.
    fn is_retired(&self, delivered: &DeliveredKernel) -> bool {
        delivered.was_pinned
            && !self.kernel_registry().is_pinned(&delivered.kernel)
            && !self.is_kept(delivered)
    }

    fn is_kept(&self, delivered: &DeliveredKernel) -> bool {
        self.kernel_delivery.rollback.get(&delivered.operator) == Some(delivered.record.identity())
    }

    /// Whether the Provider still holds a kernel that is to be released.
    fn is_to_release(&self, delivered: &DeliveredKernel) -> bool {
        delivered.handle.is_some() && (delivered.revoked || self.is_retired(delivered))
    }

    pub(crate) fn kernel_release_pending(&self) -> bool {
        self.kernel_delivery.release_pending && !self.kernel_delivery.trial_step
    }

    /// Releases every kernel the Runtime still holds, and returns those the
    /// Provider refused. Used as the Runtime is dropped.
    pub(crate) fn refused_releases(&self) -> Vec<(KernelId, KernelPreparationError)> {
        self.kernel_delivery
            .delivered
            .values()
            .filter_map(|delivered| {
                let handle = delivered.handle.as_ref()?;
                let provider = self.providers().provider_arc(delivered.provider.as_str());
                release_handle(provider.as_ref(), handle)
                    .map(|error| (delivered.kernel.clone(), error))
            })
            .collect()
    }

    /// The first half of a drain: the sets of pins nobody holds any more.
    pub(crate) fn drop_unheld_kernel_pin_sets(&mut self) -> Vec<KernelPinSetId> {
        self.kernel_delivery.counters.drains += 1;
        self.kernel_registry_mut().drop_unheld_pin_sets()
    }

    /// The second half, once no recording of a dropped set is left: releases
    /// the kernels to release that no set holds. A Provider that refuses is
    /// asked again by the next drain.
    pub(crate) fn release_unheld_kernels(&mut self) {
        let due: Vec<String> = self
            .kernel_delivery
            .delivered
            .iter()
            .filter(|(_, delivered)| {
                self.is_to_release(delivered)
                    && self
                        .kernel_registry()
                        .old_pin_set_holders(&delivered.kernel)
                        .is_none()
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in due {
            let delivered = &self.kernel_delivery.delivered[&key];
            let (kernel, revoked) = (delivered.kernel.clone(), delivered.revoked);
            let provider = self.providers().provider_arc(delivered.provider.as_str());
            let Some(handle) = delivered.handle else {
                continue;
            };
            if release_handle(provider.as_ref(), &handle).is_some() {
                continue;
            }
            // A revoked kernel stays registered as revoked.
            if !revoked {
                self.kernel_registry_mut().forget_external_kernel(&kernel);
            }
            if let Some(delivered) = self.kernel_delivery.delivered.get_mut(&key) {
                delivered.handle = None;
                self.kernel_delivery.counters.releases += 1;
            }
        }
        let registry = self.kernel_registry();
        self.kernel_delivery.release_pending = registry.old_pin_set_count() > 0
            || self
                .kernel_delivery
                .delivered
                .values()
                .any(|delivered| self.is_to_release(delivered));
    }

    /// The delivered kernels, their states and what was done with them.
    pub fn kernel_swap_report(&self) -> KernelSwapReport {
        let registry = self.kernel_registry();
        let status = |delivered: &DeliveredKernel| {
            let state = if delivered.handle.is_none() {
                KernelSwapState::Released
            } else if registry.is_pinned(&delivered.kernel) {
                KernelSwapState::Pinned
            } else if self.is_to_release(delivered) {
                KernelSwapState::Draining {
                    holders: registry.old_pin_set_holders(&delivered.kernel).unwrap_or(0),
                }
            } else if self.is_kept(delivered) {
                KernelSwapState::KeptForRollback
            } else {
                KernelSwapState::Prepared
            };
            KernelSwapStatus {
                bundle: delivered.record.identity().clone(),
                operator: delivered.operator.clone(),
                state,
                revoked: delivered.revoked,
            }
        };
        let counters = self.kernel_delivery.counters;
        KernelSwapReport {
            kernels: self.delivered_kernels().map(status).collect(),
            last_changes: self
                .kernel_delivery
                .last_changes
                .values()
                .cloned()
                .collect(),
            swaps: counters.swaps,
            rollbacks: counters.rollbacks,
            revocations: counters.revocations,
            releases: counters.releases,
            drains: counters.drains,
            old_pin_sets: registry.old_pin_set_count(),
        }
    }
}
