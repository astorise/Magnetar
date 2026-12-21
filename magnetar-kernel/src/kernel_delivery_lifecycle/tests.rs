use super::*;
use crate::kernel_artifact_manifest::KernelManifestV1;
use crate::kernel_execution_trust::{KernelTrustDecision, KernelTrustOutcome};
use crate::kernel_registry::KernelRegistrationAuthority;
use KernelDeliveryStage as S;
use KernelStageAuthority as A;
use magnetar_core::artifact_signature::PublisherIdentity;

fn record() -> KernelDeliveryRecord {
    let identity = KernelBundleIdentity::from_manifest(&KernelManifestV1::new());
    KernelDeliveryRecord::discovered(identity, "cuda")
}

const FORMAT: &str = "nvidia:cubin";

fn trusted() -> KernelTrustDecision {
    KernelTrustDecision {
        outcome: KernelTrustOutcome::Trusted,
        publisher: Some(PublisherIdentity::new("kernel-publisher")),
        key_id: None,
        reason: "fixture".into(),
    }
}

fn untrusted() -> KernelTrustDecision {
    KernelTrustDecision {
        outcome: KernelTrustOutcome::Untrusted,
        publisher: None,
        key_id: None,
        reason: "unsigned".into(),
    }
}

fn permitted() -> KernelExecutionPolicy {
    KernelExecutionPolicy::default().grant("cuda", FORMAT, "kernel-publisher")
}

fn request(provider: &str) -> PreparationRequest<'_> {
    PreparationRequest {
        provider,
        artifact_format: FORMAT,
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    }
}

fn qualified_record() -> KernelDeliveryRecord {
    let mut record = record();
    record.advance(S::Staged, A::Gateway).expect("staged");
    record
        .advance(S::Accepted, A::IngestionPolicy)
        .expect("accepted");
    record
        .advance(S::Qualified, A::Qualification)
        .expect("qualified");
    record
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
    record
        .advance_prepared(&trusted(), &permitted(), &request("cuda"))
        .expect("prepared");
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
    record
        .advance_prepared(&trusted(), &permitted(), &request("cuda"))
        .expect("prepared");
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
        (S::Benchmarked, A::BenchmarkProfile),
        (S::Ready, A::Registry),
        (S::Active, A::Promotion),
    ];
    record.advance(S::Staged, A::Gateway).expect("path");
    record
        .advance(S::Accepted, A::IngestionPolicy)
        .expect("path");
    record
        .advance(S::Qualified, A::Qualification)
        .expect("path");
    record
        .advance_prepared(&trusted(), &permitted(), &request("cuda"))
        .expect("prepared");
    for (stage, authority) in stages.into_iter().skip(3) {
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

#[test]
fn plain_advance_cannot_reach_prepared_without_the_trust_check() {
    let mut record = qualified_record();
    assert_eq!(
        record.advance(S::Prepared, A::Provider),
        Err(KernelLifecycleError::PreparationNotChecked)
    );
    assert_eq!(record.stage(), S::Qualified);
}

#[test]
fn unverified_bundle_is_refused_preparation_and_stays_qualified() {
    let mut record = qualified_record();
    let refusal = record
        .advance_prepared(&untrusted(), &permitted(), &request("cuda"))
        .expect_err("untrusted");
    assert!(matches!(
        refusal,
        KernelLifecycleError::PreparationRefused(PreparationRefusal::Untrusted { .. })
    ));
    assert_eq!(record.stage(), S::Qualified);
}

#[test]
fn trusted_bundle_without_permission_is_refused_preparation() {
    let mut record = qualified_record();
    assert_eq!(
        record.advance_prepared(
            &trusted(),
            &KernelExecutionPolicy::default(),
            &request("cuda")
        ),
        Err(KernelLifecycleError::PreparationRefused(
            PreparationRefusal::PermissionMissing {
                provider: "cuda".into(),
                artifact_format: FORMAT.into(),
                publisher: "kernel-publisher".into(),
            }
        ))
    );
    assert_eq!(record.stage(), S::Qualified);
}

#[test]
fn preparation_by_another_provider_is_refused() {
    let mut record = qualified_record();
    assert_eq!(
        record.advance_prepared(&trusted(), &permitted(), &request("rocm")),
        Err(KernelLifecycleError::ProviderMismatch {
            record: "cuda".into(),
            request: "rocm".into(),
        })
    );
    assert_eq!(record.stage(), S::Qualified);
}

#[test]
fn checked_preparation_skips_are_still_refused_before_trust_is_read() {
    let mut record = record();
    assert_eq!(
        record.advance_prepared(&trusted(), &permitted(), &request("cuda")),
        Err(KernelLifecycleError::SkippedStage {
            missing: S::Staged,
            requested: S::Prepared,
        })
    );
    assert_eq!(record.stage(), S::Discovered);
}

#[test]
fn verified_and_permitted_bundle_is_prepared_by_the_provider() {
    let mut record = qualified_record();
    record
        .advance_prepared(&trusted(), &permitted(), &request("cuda"))
        .expect("prepared");
    assert_eq!(record.stage(), S::Prepared);
    assert_eq!(record.history().last(), Some(&(S::Prepared, A::Provider)));
}
