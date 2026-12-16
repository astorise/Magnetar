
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
