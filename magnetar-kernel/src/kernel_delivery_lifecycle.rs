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
    /// missing stage.
    pub fn advance(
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
mod tests {
    use super::*;
    use crate::kernel_artifact_manifest::KernelManifestV1;
    use crate::kernel_registry::KernelRegistrationAuthority;
    use KernelDeliveryStage as S;
    use KernelStageAuthority as A;

    fn record() -> KernelDeliveryRecord {
        let identity = KernelBundleIdentity::from_manifest(&KernelManifestV1::new());
        KernelDeliveryRecord::discovered(identity, "cuda")
    }

    #[test]
    fn full_path_advances_only_with_the_owning_authority() {
        let mut record = record();
        record.advance(S::Staged, A::Gateway).expect("staged");
        record
            .advance(S::Accepted, A::IngestionPolicy)
            .expect("accepted");
        record
            .advance(S::Qualified, A::Qualification)
            .expect("qualified");
        record.advance(S::Prepared, A::Provider).expect("prepared");
        record
            .advance(S::Benchmarked, A::BenchmarkProfile)
            .expect("benchmarked");
        record.advance(S::Ready, A::Registry).expect("ready");
        record.advance(S::Active, A::Promotion).expect("active");
        assert_eq!(record.stage(), S::Active);
        assert_eq!(record.history().len(), 8);
    }

    #[test]
    fn receiving_bytes_does_not_imply_preparation() {
        let mut record = record();
        record.advance(S::Staged, A::Gateway).expect("staged");
        record
            .advance(S::Accepted, A::IngestionPolicy)
            .expect("accepted");
        // Accepted but not qualified: no Provider may prepare it.
        assert_eq!(
            record.advance(S::Prepared, A::Provider),
            Err(KernelLifecycleError::SkippedStage {
                missing: S::Qualified,
                requested: S::Prepared,
            })
        );
        assert_eq!(record.stage(), S::Accepted);
    }

    #[test]
    fn preparation_does_not_imply_activation() {
        let mut record = record();
        record.advance(S::Staged, A::Gateway).expect("staged");
        record
            .advance(S::Accepted, A::IngestionPolicy)
            .expect("accepted");
        record
            .advance(S::Qualified, A::Qualification)
            .expect("qualified");
        record.advance(S::Prepared, A::Provider).expect("prepared");
        assert_eq!(
            record.advance(S::Active, A::Promotion),
            Err(KernelLifecycleError::SkippedStage {
                missing: S::Benchmarked,
                requested: S::Active,
            })
        );
    }

    #[test]
    fn a_transition_under_another_authority_is_refused() {
        let mut record = record();
        assert_eq!(
            record.advance(S::Staged, A::Provider),
            Err(KernelLifecycleError::WrongAuthority {
                required: A::Gateway,
                given: A::Provider,
            })
        );
        assert_eq!(record.stage(), S::Discovered);
    }

    #[test]
    fn quarantined_and_rejected_bundles_have_no_further_stage() {
        for terminal in [S::Quarantined, S::Rejected] {
            let mut record = record();
            record.advance(S::Staged, A::Gateway).expect("staged");
            record
                .advance(terminal, A::IngestionPolicy)
                .expect("decided");
            assert!(
                record.advance(S::Accepted, A::IngestionPolicy).is_err(),
                "{}",
                terminal.id()
            );
        }
    }

    #[test]
    fn rollback_is_a_promotion_transition_from_active() {
        let mut record = record();
        let stages = [
            (S::Staged, A::Gateway),
            (S::Accepted, A::IngestionPolicy),
            (S::Qualified, A::Qualification),
            (S::Prepared, A::Provider),
            (S::Benchmarked, A::BenchmarkProfile),
            (S::Ready, A::Registry),
            (S::Active, A::Promotion),
        ];
        for (stage, authority) in stages {
            record.advance(stage, authority).expect("path");
        }
        record
            .advance(S::RolledBack, A::Promotion)
            .expect("rolled back");
        assert_eq!(record.stage(), S::RolledBack);
    }

    #[test]
    fn stage_is_derived_from_ingestion_outcome() {
        assert_eq!(
            stage_from_ingestion(IngestionState::Staged, None),
            Some(S::Staged)
        );
        assert_eq!(
            stage_from_ingestion(
                IngestionState::Committed,
                Some(&IngestionDecisionKind::Accept)
            ),
            Some(S::Accepted)
        );
        assert_eq!(
            stage_from_ingestion(
                IngestionState::Quarantined,
                Some(&IngestionDecisionKind::Reject("bad".into()))
            ),
            Some(S::Rejected)
        );
        assert_eq!(stage_from_ingestion(IngestionState::Receiving, None), None);
    }

    #[test]
    fn component_registration_authority_still_cannot_register_kernels() {
        assert!(!KernelRegistrationAuthority::Component.may_register_kernel());
    }
}
