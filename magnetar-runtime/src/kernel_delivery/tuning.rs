//! Tuning campaigns in front of the kernel promotions, one at most per
//! operator, stored with its promotion.

use super::promotion::OperatorPromotion;
use super::*;
use crate::tuning_campaign::{
    CampaignBudget, CampaignConfig, CampaignPhase, CanarySample, StopReason, TuningCampaign,
    TuningCampaignError, TuningCampaignReport, TuningTurn,
};
use crate::tuning_promotion::AbEvidence;

impl Runtime {
    /// Starts a campaign over `candidates`, in order, for an operator whose
    /// promotions are started. A candidate was delivered for the operator,
    /// which required its trust, permission and qualification evidence. It is
    /// neither revoked, released, barred nor what serves, and the target's
    /// Provider prepared it. A campaign that is over is replaced.
    pub fn start_tuning_campaign(
        &mut self,
        operator: &OperatorId,
        candidates: Vec<KernelBundleIdentity>,
        budget: CampaignBudget,
        config: CampaignConfig,
    ) -> Result<(), TuningCampaignError> {
        self.with_promotion(operator, |runtime, promotion| {
            promotion.refuse_if_held()?;
            if promotion
                .campaign
                .as_ref()
                .is_some_and(|campaign| campaign.phase().is_running())
            {
                return Ok(Err(TuningCampaignError::AlreadyRunning));
            }
            Ok(runtime
                .admit_candidates(operator, promotion, candidates, budget)
                .and_then(|candidates| {
                    // One promotion keeps one replaced kernel for a rollback. A
                    // second promotion inside that window would take its place,
                    // so a campaign that can promote twice waits past the whole
                    // window between two promotions (the replaced kernel is
                    // given back once the window is over), and none starts
                    // while a window is open.
                    if candidates.len() > 1
                        && config.cooldown_ticks() <= promotion.rollback_window()
                    {
                        return Err(TuningCampaignError::InvalidConfig {
                            reason: "the cool-down must be longer than the rollback window when a campaign can promote twice",
                        });
                    }
                    if promotion.rollback_pending() {
                        return Err(TuningCampaignError::InvalidConfig {
                            reason: "a rollback window is still open: a new promotion would take its place",
                        });
                    }
                    promotion.campaign = Some(TuningCampaign::new(
                        candidates,
                        budget,
                        config,
                        promotion.controller.now_tick(),
                        promotion.controller.active(),
                    ));
                    Ok(())
                }))
        })?
    }

    fn admit_candidates(
        &mut self,
        operator: &OperatorId,
        promotion: &OperatorPromotion,
        candidates: Vec<KernelBundleIdentity>,
        budget: CampaignBudget,
    ) -> Result<Vec<(KernelBundleIdentity, PreparedKernelGeneration)>, TuningCampaignError> {
        use TuningCampaignError as Refusal;

        if candidates.is_empty() {
            return Err(Refusal::EmptyCandidateList);
        }
        let max = budget.max_candidate_evaluations();
        if candidates.len() > max as usize {
            return Err(Refusal::TooManyCandidates {
                count: candidates.len(),
                max,
            });
        }
        let mut admitted: Vec<(KernelBundleIdentity, PreparedKernelGeneration)> = Vec::new();
        for bundle in candidates {
            let named = || Box::new(bundle.clone());
            if admitted.iter().any(|(earlier, _)| *earlier == bundle) {
                return Err(Refusal::DuplicateCandidate { bundle: named() });
            }
            let Some(generation) = self.kernel_generation(operator, Some(&bundle)) else {
                return Err(Refusal::UndeliveredCandidate { bundle: named() });
            };
            match self.candidate_gone(operator, &bundle) {
                Some(Gone::Revoked) => return Err(Refusal::RevokedCandidate { bundle: named() }),
                Some(Gone::Released) => {
                    return Err(Refusal::ReleasedCandidate { bundle: named() });
                }
                None => {}
            }
            self.check_delivered_on(operator, &bundle, promotion.controller.target())
                .map_err(|reason| Refusal::ElsewhereCandidate {
                    bundle: named(),
                    reason: Box::new(reason),
                })?;
            if promotion.controller.is_barred(generation) {
                return Err(Refusal::BarredCandidate { bundle: named() });
            }
            if generation == promotion.controller.active() {
                return Err(Refusal::ServingCandidate { bundle: named() });
            }
            admitted.push((bundle, generation));
        }
        Ok(admitted)
    }

    /// Why no kernel of a delivered bundle can be pinned for the operator.
    pub(super) fn candidate_gone(
        &self,
        operator: &OperatorId,
        bundle: &KernelBundleIdentity,
    ) -> Option<Gone> {
        let mut revoked = false;
        for kernel in self
            .delivered_kernels()
            .filter(|kernel| kernel.operator == *operator && kernel.record.identity() == bundle)
        {
            if !kernel.revoked && kernel.handle.is_some() {
                return None;
            }
            revoked |= kernel.revoked;
        }
        Some(if revoked {
            Gone::Revoked
        } else {
            Gone::Released
        })
    }

    /// Stops the operator's campaign if what it stands on is gone.
    pub(super) fn check_campaign(&self, operator: &OperatorId, promotion: &mut OperatorPromotion) {
        let serving = promotion.controller.active();
        let Some(campaign) = promotion.campaign.as_mut() else {
            return;
        };
        if campaign.incumbent() != serving {
            campaign.stop(StopReason::ServingChanged);
        }
        let gone = campaign.current().and_then(|(index, bundle)| {
            Some(match self.candidate_gone(operator, bundle)? {
                Gone::Revoked => StopReason::CandidateRevoked { index },
                Gone::Released => StopReason::CandidateReleased { index },
            })
        });
        if let Some(reason) = gone {
            campaign.stop(reason);
        }
    }

    /// Runs a step on the operator's campaign. A held operator takes none.
    fn campaign_step<T>(
        &mut self,
        operator: &OperatorId,
        step: impl FnOnce(
            &mut Self,
            &mut OperatorPromotion,
            &mut TuningCampaign,
        ) -> Result<T, TuningCampaignError>,
    ) -> Result<T, TuningCampaignError> {
        self.with_promotion(operator, |runtime, promotion| {
            promotion.refuse_if_held()?;
            let Some(mut campaign) = promotion.campaign.take() else {
                return Ok(Err(TuningCampaignError::NoCampaign));
            };
            let result = step(runtime, promotion, &mut campaign);
            promotion.campaign = Some(campaign);
            Ok(result)
        })?
    }

    /// One evidence round for the candidate under evaluation, against what
    /// serves. It changes nothing that serves.
    pub fn submit_tuning_evidence(
        &mut self,
        operator: &OperatorId,
        evidence: AbEvidence,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.campaign_step(operator, |_, promotion, campaign| {
            let controller = &promotion.controller;
            campaign.submit_evidence(
                controller.now_tick(),
                evidence,
                controller.target(),
                controller.policy(),
            )
        })
    }

    /// One canary window of the candidate that met the hysteresis. The last
    /// one submits its evidence as [`Self::submit_kernel_evidence`] does.
    pub fn observe_tuning_canary(
        &mut self,
        operator: &OperatorId,
        sample: CanarySample,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.campaign_step(operator, |runtime, promotion, campaign| {
            let now = promotion.controller.now_tick();
            let tolerance = promotion.controller.policy().guard_tolerance_permille();
            if let Some(evidence) = campaign.observe_canary(now, sample, tolerance)? {
                let approved = campaign.config().operator_approves_manual();
                let record = runtime.decide_and_pin(operator, promotion, evidence, approved)?;
                campaign.decided(now, &record, promotion.controller.active());
            }
            Ok(campaign.phase())
        })
    }

    /// The campaign's phase, its budget checked now, and the candidate whose
    /// turn it is. A running campaign of a held operator is refused.
    pub(crate) fn tuning_turn(
        &mut self,
        operator: &OperatorId,
    ) -> Result<TuningTurn, TuningCampaignError> {
        self.with_promotion(operator, |_, promotion| {
            let now = promotion.controller.now_tick();
            let Some(campaign) = promotion.campaign.as_mut() else {
                return Ok(Err(TuningCampaignError::NoCampaign));
            };
            campaign.refresh_budget(now);
            let turn = TuningTurn {
                campaign: campaign.number(),
                phase: campaign.phase(),
                candidate: campaign.current().map(|(_, bundle)| bundle.clone()),
            };
            if turn.phase.is_running() {
                promotion.refuse_if_held()?;
            }
            Ok(Ok(turn))
        })?
    }

    /// Gives up the candidate whose turn it is: it is not comparable. A
    /// campaign that is over stays as it is.
    pub(crate) fn drop_tuning_candidate(
        &mut self,
        operator: &OperatorId,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.campaign_step(operator, |_, promotion, campaign| {
            campaign.refresh_budget(promotion.controller.now_tick());
            campaign.drop_candidate();
            Ok(campaign.phase())
        })
    }

    /// Records the compute and memory the caller spent on the campaign,
    /// enforced at its next step.
    pub fn charge_tuning_campaign(
        &mut self,
        operator: &OperatorId,
        compute_ticks: u64,
        memory_bytes: u64,
    ) -> Result<(), TuningCampaignError> {
        self.campaign_step(operator, |_, _, campaign| {
            campaign.charge(compute_ticks, memory_bytes)
        })
    }

    /// Ends the running campaign, held or not. What serves stays.
    pub fn end_tuning_campaign(
        &mut self,
        operator: &OperatorId,
    ) -> Result<(), TuningCampaignError> {
        self.with_promotion(operator, |_, promotion| {
            Ok(match promotion.campaign.as_mut() {
                Some(campaign) => campaign.end(),
                None => Err(TuningCampaignError::NoCampaign),
            })
        })?
    }

    /// The operator's last campaign.
    pub fn tuning_campaign_report(
        &mut self,
        operator: &OperatorId,
    ) -> Option<TuningCampaignReport> {
        self.with_promotion(operator, |_, promotion| {
            Ok(promotion.campaign.as_ref().map(TuningCampaign::report))
        })
        .ok()
        .flatten()
    }
}

pub(super) enum Gone {
    Revoked,
    Released,
}
