//! Kernel delivery lifecycle: one stage sequence per bundle and Provider, with
//! each transition owned by one authority. Receiving bytes never implies
//! preparation, and preparation never implies activation.
//!
//! Implements `openspec/changes/define-kernel-artifact-sources` tasks 1.4 and
//! 3.4 (design D4). The record is derived, never authoritative: the
//! authoritative state stays in ingestion and in the registry.

use std::{error::Error, fmt};

use crate::kernel_artifact_ingestion::{IngestionDecisionKind, IngestionState};
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_execution_trust::{
    KernelExecutionPolicy, KernelTrustDecision, PreparationRefusal, PreparationRequest,
    preparation_eligibility,
};

/// Stages in delivery order. The three ingestion outcomes are distinct stages,
/// and `Quarantined` and `Rejected` are terminal.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KernelDeliveryStage {
    Discovered,
    Staged,
    Accepted,
    Quarantined,
    Rejected,
    Qualified,
    Prepared,
    Benchmarked,
    Ready,
    Active,
    Draining,
    Retired,
    RolledBack,
}

impl KernelDeliveryStage {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Discovered => "discovered",
            Self::Staged => "staged",
            Self::Accepted => "accepted",
            Self::Quarantined => "quarantined",
            Self::Rejected => "rejected",
            Self::Qualified => "qualified",
            Self::Prepared => "prepared",
            Self::Benchmarked => "benchmarked",
            Self::Ready => "ready",
            Self::Active => "active",
            Self::Draining => "draining",
            Self::Retired => "retired",
            Self::RolledBack => "rolled-back",
        }
    }

    /// The stage that must come next on the main path, if any.
    const fn main_path_next(self) -> Option<Self> {
        match self {
            Self::Discovered => Some(Self::Staged),
            Self::Staged => Some(Self::Accepted),
            Self::Accepted => Some(Self::Qualified),
            Self::Qualified => Some(Self::Prepared),
            Self::Prepared => Some(Self::Benchmarked),
            Self::Benchmarked => Some(Self::Ready),
            Self::Ready => Some(Self::Active),
            Self::Active => Some(Self::Draining),
            Self::Draining => Some(Self::Retired),
            Self::Quarantined | Self::Rejected | Self::Retired | Self::RolledBack => None,
        }
    }
}

/// The authority that moves a bundle from one stage to the next.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum KernelStageAuthority {
    /// The source describes the bundle.
    Source,
    /// The ingestion gateway stages the bytes.
    Gateway,
    /// The ingestion policy accepts, quarantines or rejects.
    IngestionPolicy,
    /// Qualification evidence is current.
    Qualification,
    /// The Provider prepares the kernel.
    Provider,
    /// The benchmark profile records its evidence.
    BenchmarkProfile,
    /// The registry makes a candidate eligible, or retires it.
    Registry,
    /// Promotion or rollback of a generation.
    Promotion,
}

impl KernelStageAuthority {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Gateway => "gateway",
            Self::IngestionPolicy => "ingestion-policy",
            Self::Qualification => "qualification",
            Self::Provider => "provider",
            Self::BenchmarkProfile => "benchmark-profile",
            Self::Registry => "registry",
            Self::Promotion => "promotion",
        }
    }
}

/// The only legal transitions and the authority each one needs.
pub const fn required_authority(
    from: KernelDeliveryStage,
    to: KernelDeliveryStage,
) -> Option<KernelStageAuthority> {
    use KernelDeliveryStage as S;
    use KernelStageAuthority as A;
    match (from, to) {
        (S::Discovered, S::Staged) => Some(A::Gateway),
        (S::Staged, S::Accepted | S::Quarantined | S::Rejected) => Some(A::IngestionPolicy),
        (S::Accepted, S::Qualified) => Some(A::Qualification),
        (S::Qualified, S::Prepared) => Some(A::Provider),
        (S::Prepared, S::Benchmarked) => Some(A::BenchmarkProfile),
        (S::Benchmarked, S::Ready) => Some(A::Registry),
        (S::Ready, S::Active) => Some(A::Promotion),
        (S::Active, S::Draining) => Some(A::Registry),
        (S::Draining, S::Retired) => Some(A::Registry),
        (S::Active, S::RolledBack) => Some(A::Promotion),
        _ => None,
    }
}

/// Derives the ingestion-side stage of a bundle from its transaction state and
/// decision. Returns `None` while ingestion has not decided.
pub fn stage_from_ingestion(
    state: IngestionState,
    decision: Option<&IngestionDecisionKind>,
) -> Option<KernelDeliveryStage> {
    match (state, decision) {
        (IngestionState::Staged, _) => Some(KernelDeliveryStage::Staged),
        (_, Some(IngestionDecisionKind::Accept)) => Some(KernelDeliveryStage::Accepted),
        (_, Some(IngestionDecisionKind::Quarantine(_))) => Some(KernelDeliveryStage::Quarantined),
        (_, Some(IngestionDecisionKind::Reject(_))) => Some(KernelDeliveryStage::Rejected),
        _ => None,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelLifecycleError {
    /// A later stage was requested before a stage in between.
    SkippedStage {
        missing: KernelDeliveryStage,
        requested: KernelDeliveryStage,
    },
    /// The transition exists, but another authority owns it.
    WrongAuthority {
        required: KernelStageAuthority,
        given: KernelStageAuthority,
    },
    IllegalTransition {
        from: KernelDeliveryStage,
        to: KernelDeliveryStage,
    },
    /// `Prepared` is reached only through [`KernelDeliveryRecord::advance_prepared`],
    /// which checks trust, permission, qualification and target first.
    PreparationNotChecked,
    /// Preparation was checked and refused. The stage did not move.
    PreparationRefused(PreparationRefusal),
    /// The request names another Provider than the one this record tracks.
    ProviderMismatch { record: String, request: String },
}

impl fmt::Display for KernelLifecycleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SkippedStage { missing, requested } => write!(
                f,
                "kernel delivery requires stage {} before {}",
                missing.id(),
                requested.id()
            ),
            Self::WrongAuthority { required, given } => write!(
                f,
                "kernel delivery transition needs authority {}, not {}",
                required.id(),
                given.id()
            ),
            Self::IllegalTransition { from, to } => write!(
                f,
                "kernel delivery cannot move from {} to {}",
                from.id(),
                to.id()
            ),
            Self::PreparationNotChecked => write!(
                f,
                "kernel delivery reaches prepared only after trust and permission checks"
            ),
            Self::PreparationRefused(refusal) => {
                write!(f, "kernel delivery refused preparation: {refusal}")
            }
            Self::ProviderMismatch { record, request } => write!(
                f,
                "kernel delivery for provider {record} cannot be prepared by {request}"
            ),
        }
    }
}

impl Error for KernelLifecycleError {}

/// The delivery record of one bundle for one Provider. It keeps which
/// authority moved each stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelDeliveryRecord {
    identity: KernelBundleIdentity,
    provider: String,
    stage: KernelDeliveryStage,
    history: Vec<(KernelDeliveryStage, KernelStageAuthority)>,
}

impl KernelDeliveryRecord {
    /// A bundle enters delivery as discovered. The source claims it, and
    /// nothing else happens yet.
    pub fn discovered(identity: KernelBundleIdentity, provider: impl Into<String>) -> Self {
        Self {
            identity,
            provider: provider.into(),
            stage: KernelDeliveryStage::Discovered,
            history: vec![(
                KernelDeliveryStage::Discovered,
                KernelStageAuthority::Source,
            )],
        }
    }

    pub fn identity(&self) -> &KernelBundleIdentity {
        &self.identity
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn stage(&self) -> KernelDeliveryStage {
        self.stage
    }

    pub fn history(&self) -> &[(KernelDeliveryStage, KernelStageAuthority)] {
        &self.history
    }

    /// Moves to `to` when `authority` owns that transition. A later stage
    /// that skips one on the main path is refused, and the error names the
    /// missing stage. `Prepared` is refused here: it needs
    /// [`Self::advance_prepared`].
    pub fn advance(
        &mut self,
        to: KernelDeliveryStage,
        authority: KernelStageAuthority,
    ) -> Result<(), KernelLifecycleError> {
        if to == KernelDeliveryStage::Prepared && required_authority(self.stage, to).is_some() {
            return Err(KernelLifecycleError::PreparationNotChecked);
        }
        self.move_to(to, authority)
    }

    /// Moves a qualified bundle to `Prepared` under the Provider's authority,
    /// only when [`preparation_eligibility`] passes: trusted, permitted for
    /// this Provider and format, qualified, target compatible, not revoked.
    /// A refusal leaves the stage unchanged.
    pub fn advance_prepared(
        &mut self,
        trust: &KernelTrustDecision,
        policy: &KernelExecutionPolicy,
        request: &PreparationRequest<'_>,
    ) -> Result<(), KernelLifecycleError> {
        if request.provider != self.provider {
            return Err(KernelLifecycleError::ProviderMismatch {
                record: self.provider.clone(),
                request: request.provider.to_owned(),
            });
        }
        let from = self.stage;
        if required_authority(from, KernelDeliveryStage::Prepared).is_none() {
            return Err(refusal_for(from, KernelDeliveryStage::Prepared));
        }
        preparation_eligibility(trust, policy, request)
            .map_err(KernelLifecycleError::PreparationRefused)?;
        self.move_to(
            KernelDeliveryStage::Prepared,
            KernelStageAuthority::Provider,
        )
    }

    fn move_to(
        &mut self,
        to: KernelDeliveryStage,
        authority: KernelStageAuthority,
    ) -> Result<(), KernelLifecycleError> {
        let from = self.stage;
        let Some(required) = required_authority(from, to) else {
            return Err(refusal_for(from, to));
        };
        if required != authority {
            return Err(KernelLifecycleError::WrongAuthority {
                required,
                given: authority,
            });
        }
        self.stage = to;
        self.history.push((to, authority));
        Ok(())
    }
}

fn refusal_for(from: KernelDeliveryStage, to: KernelDeliveryStage) -> KernelLifecycleError {
    // Walk the main path from `from`. If `to` is further along, the first
    // stage that was skipped is named.
    let mut cursor = from.main_path_next();
    let mut first_after = None;
    while let Some(next) = cursor {
        if first_after.is_none() {
            first_after = Some(next);
        }
        if next == to {
            return KernelLifecycleError::SkippedStage {
                missing: first_after.unwrap_or(next),
                requested: to,
            };
        }
        cursor = next.main_path_next();
    }
    KernelLifecycleError::IllegalTransition { from, to }
}

#[cfg(test)]
mod tests;
