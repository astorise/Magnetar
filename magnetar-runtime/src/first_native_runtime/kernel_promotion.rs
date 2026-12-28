//! [`Runtime`]'s kernel promotions on a production model, which releases what
//! a swap leaves unused.

use super::*;
use crate::device::DeviceId;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_execution_trust::KernelTrustStore;
use crate::tuning_campaign::{
    CampaignBudget, CampaignConfig, CampaignPhase, CanarySample, TuningCampaignError,
    TuningCampaignReport,
};
use crate::tuning_promotion::{
    AbEvidence, GuardObservation, HardwareTarget, ObservationOutcome, ObservationWindows,
    PromotionPolicy, PromotionRecord, RollbackRecord,
};
use crate::{KernelCampaignRefusal, KernelPromotionError, KernelPromotionReport, OperatorId};

use magnetar_core::artifact_signature::SignatureRecord;

impl ProductionLoadedModel {
    /// [`Runtime::kernel_generation`] on this instance's Runtime.
    pub fn kernel_generation(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
    ) -> Option<PreparedKernelGeneration> {
        self.runtime.kernel_generation(operator, bundle)
    }

    /// [`Runtime::hardware_target`] on this instance's Runtime.
    pub fn hardware_target(
        &self,
        provider: &str,
        device: &DeviceId,
    ) -> Result<HardwareTarget, KernelPromotionError> {
        self.runtime.hardware_target(provider, device)
    }

    /// [`Runtime::start_kernel_promotions`] on this instance's Runtime.
    pub fn start_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        target: HardwareTarget,
        policy: PromotionPolicy,
        windows: ObservationWindows,
    ) -> Result<(), KernelPromotionError> {
        self.runtime
            .start_kernel_promotions(operator, target, policy, windows)
    }

    /// [`Runtime::hold_kernel_promotions`] on this instance's Runtime.
    pub fn hold_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<(), KernelPromotionError> {
        self.runtime.hold_kernel_promotions(operator, reason)
    }

    /// [`Runtime::resume_kernel_promotions`] on this instance's Runtime.
    pub fn resume_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<(), KernelPromotionError> {
        self.runtime.resume_kernel_promotions(operator, reason)
    }

    /// [`Runtime::submit_kernel_evidence`] on this instance's Runtime.
    pub fn submit_kernel_evidence(
        &mut self,
        operator: &OperatorId,
        evidence: AbEvidence,
        operator_approves_manual: bool,
    ) -> Result<PromotionRecord, KernelPromotionError> {
        let record =
            self.runtime
                .submit_kernel_evidence(operator, evidence, operator_approves_manual);
        self.release_unused_kernels();
        record
    }

    /// [`Runtime::submit_campaign_result`] on this instance's Runtime.
    pub fn submit_campaign_result(
        &mut self,
        document: &str,
        signature: Option<&SignatureRecord>,
        trust: &KernelTrustStore,
        free_device_memory_bytes: u64,
        operator_approves_manual: bool,
    ) -> Result<PromotionRecord, KernelCampaignRefusal> {
        let record = self.runtime.submit_campaign_result(
            document,
            signature,
            trust,
            free_device_memory_bytes,
            operator_approves_manual,
        );
        self.release_unused_kernels();
        record
    }

    /// [`Runtime::observe_promoted_kernel`] on this instance's Runtime.
    pub fn observe_promoted_kernel(
        &mut self,
        operator: &OperatorId,
        observation: &GuardObservation,
    ) -> Result<ObservationOutcome, KernelPromotionError> {
        let outcome = self.runtime.observe_promoted_kernel(operator, observation);
        self.release_unused_kernels();
        outcome
    }

    /// [`Runtime::request_kernel_rollback`] on this instance's Runtime.
    pub fn request_kernel_rollback(
        &mut self,
        operator: &OperatorId,
        reason: &str,
    ) -> Result<RollbackRecord, KernelPromotionError> {
        let record = self.runtime.request_kernel_rollback(operator, reason);
        self.release_unused_kernels();
        record
    }

    /// [`Runtime::advance_kernel_promotions`] on this instance's Runtime.
    pub fn advance_kernel_promotions(
        &mut self,
        operator: &OperatorId,
        ticks: u64,
    ) -> Result<u64, KernelPromotionError> {
        let now = self.runtime.advance_kernel_promotions(operator, ticks);
        self.release_unused_kernels();
        now
    }

    /// [`Runtime::kernel_promotion_report`] on this instance's Runtime.
    pub fn kernel_promotion_report(
        &mut self,
        operator: &OperatorId,
    ) -> Option<KernelPromotionReport> {
        self.runtime.kernel_promotion_report(operator)
    }

    /// [`Runtime::start_tuning_campaign`] on this instance's Runtime.
    pub fn start_tuning_campaign(
        &mut self,
        operator: &OperatorId,
        candidates: Vec<KernelBundleIdentity>,
        budget: CampaignBudget,
        config: CampaignConfig,
    ) -> Result<(), TuningCampaignError> {
        self.runtime
            .start_tuning_campaign(operator, candidates, budget, config)
    }

    /// [`Runtime::submit_tuning_evidence`] on this instance's Runtime.
    pub fn submit_tuning_evidence(
        &mut self,
        operator: &OperatorId,
        evidence: AbEvidence,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        self.runtime.submit_tuning_evidence(operator, evidence)
    }

    /// [`Runtime::observe_tuning_canary`] on this instance's Runtime.
    pub fn observe_tuning_canary(
        &mut self,
        operator: &OperatorId,
        sample: CanarySample,
    ) -> Result<CampaignPhase, TuningCampaignError> {
        let phase = self.runtime.observe_tuning_canary(operator, sample);
        self.release_unused_kernels();
        phase
    }

    /// [`Runtime::charge_tuning_campaign`] on this instance's Runtime.
    pub fn charge_tuning_campaign(
        &mut self,
        operator: &OperatorId,
        compute_ticks: u64,
        memory_bytes: u64,
    ) -> Result<(), TuningCampaignError> {
        self.runtime
            .charge_tuning_campaign(operator, compute_ticks, memory_bytes)
    }

    /// [`Runtime::end_tuning_campaign`] on this instance's Runtime.
    pub fn end_tuning_campaign(
        &mut self,
        operator: &OperatorId,
    ) -> Result<(), TuningCampaignError> {
        self.runtime.end_tuning_campaign(operator)
    }

    /// [`Runtime::tuning_campaign_report`] on this instance's Runtime.
    pub fn tuning_campaign_report(
        &mut self,
        operator: &OperatorId,
    ) -> Option<TuningCampaignReport> {
        self.runtime.tuning_campaign_report(operator)
    }
}
