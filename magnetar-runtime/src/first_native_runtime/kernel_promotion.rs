//! [`Runtime`]'s kernel promotions on a production model, which releases what
//! a swap leaves unused.

use super::*;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_execution_trust::KernelTrustStore;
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
}
