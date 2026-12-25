//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::kernel_artifact::CompiledKernelArtifactId;

#[test]
fn qualification_status_transitions_reject_skipping_qualifying() {
    let mut record = QualificationRecord::new(
        QualificationIdentity::new(
            CompiledKernelArtifactId::from_digest("digest"),
            1,
            "suite-1",
            "sm90",
            "provider-1",
        ),
        QualificationProfile::baseline_correctness(),
        reference_cpu_oracle("1"),
    );
    assert!(matches!(record.status(), QualificationStatus::Unqualified));
    assert!(record.mark_qualified(None).is_err());
    assert!(record.start_qualifying().is_ok());
    assert!(record.mark_qualified(None).is_ok());
    assert!(record.status().is_eligible());
}

#[test]
fn qualification_profile_does_not_infer_stricter_profile_from_weaker_evidence() {
    let baseline = QualificationProfile::baseline_correctness();
    let strict = QualificationProfile::strict_correctness();
    assert!(!baseline.satisfies(&strict));
    assert!(baseline.satisfies(&baseline.clone()));
}

#[test]
fn oracle_required_when_reference_cpu_does_not_support_operator() {
    assert!(require_oracle(false, None).is_err());
    assert!(require_oracle(true, None).is_ok());
    assert!(require_oracle(false, Some(&reference_cpu_oracle("1"))).is_ok());
}

#[test]
fn kernel_qualification_conformance_report_is_conformant() {
    let report = run_kernel_qualification_conformance();
    assert!(!report.results.is_empty());
    for result in &report.results {
        assert!(
            result.passed,
            "{} failed: {:?}",
            result.requirement, result.diagnostic
        );
    }
    assert!(report.is_conformant());
}

struct Subject {
    bundle: crate::KernelBundleIdentity,
    blob: crate::KernelBlobDigest,
    operator: OperatorId,
}

impl Subject {
    fn new() -> Self {
        let blob = crate::KernelBlobDigest::of_bytes(b"blob");
        Self {
            bundle: crate::KernelBundleIdentity::from_digests(
                crate::KernelBlobDigest::of_bytes(b"manifest"),
                [blob.clone()],
            ),
            blob,
            operator: OperatorId::magnetar("matmul", 1, crate::OperatorFamily::LinearAlgebra),
        }
    }

    fn evidence(
        &self,
        spoil: impl FnOnce(&mut QualificationRecord),
    ) -> KernelQualificationEvidence {
        let mut identity = QualificationIdentity::new(
            CompiledKernelArtifactId::from_digest(crate::signed_digest_string(&self.blob)),
            self.operator.version(),
            "suite-1",
            "sm90",
            "provider-1",
        );
        identity.dtype.insert(ComputeDType::Float32);
        identity.layout.insert(TensorLayoutKind::Contiguous);
        let mut record = QualificationRecord::new(
            identity,
            QualificationProfile::baseline_correctness(),
            reference_cpu_oracle("1"),
        );
        record.start_qualifying().unwrap();
        spoil(&mut record);
        KernelQualificationEvidence {
            bundle: self.bundle.clone(),
            operator: self.operator.clone(),
            record,
        }
    }

    fn passing(&self) -> KernelQualificationEvidence {
        self.evidence(|record| record.mark_qualified(None).unwrap())
    }

    fn verify(
        &self,
        evidence: &[KernelQualificationEvidence],
        provider: &str,
    ) -> Result<(), KernelQualificationRefusal> {
        verify_kernel_qualification(
            evidence,
            &KernelQualificationRequirement {
                suite_version: "suite-1".into(),
                profile: QualificationProfile::baseline_correctness(),
            },
            &KernelQualificationSubject {
                bundle: &self.bundle,
                blob: &self.blob,
                operator: &self.operator,
                architecture: "sm90",
                provider,
                provider_version: "provider-1",
                dtype: ComputeDType::Float32,
                layout: TensorLayoutKind::Contiguous,
            },
        )
    }
}

#[test]
fn only_current_passing_evidence_qualifies_a_delivered_kernel() {
    use KernelQualificationRefusal::{Missing, Negative, Stale};
    let subject = Subject::new();
    assert_eq!(subject.verify(&[subject.passing()], "cuda"), Ok(()));
    assert_eq!(subject.verify(&[], "cuda"), Err(Missing));
    // Still qualifying.
    assert_eq!(
        subject.verify(&[subject.evidence(|_| {})], "cuda"),
        Err(Stale)
    );
    // Valid only inside a shape envelope.
    let limited = subject.evidence(|record| {
        record
            .mark_qualified(Some(ShapeEnvelope::default()))
            .unwrap()
    });
    assert_eq!(subject.verify(&[limited], "cuda"), Err(Stale));
    let mut limited = subject.passing();
    limited.record.compatibility_envelope = Some(ShapeEnvelope::default());
    assert_eq!(subject.verify(&[limited], "cuda"), Err(Stale));
    // Run under another version of the suite.
    let mut requirement_changed = subject.passing();
    requirement_changed
        .record
        .identity
        .qualification_suite_version = "suite-0".into();
    assert_eq!(subject.verify(&[requirement_changed], "cuda"), Err(Stale));
    // The Provider being qualified was its own oracle.
    assert_eq!(
        subject.verify(&[subject.passing()], "reference-cpu"),
        Err(Stale)
    );
    // A rejection outweighs a pass, whichever comes first.
    let rejected = subject.evidence(|record| record.reject().unwrap());
    for both in [
        [subject.passing(), rejected.clone()],
        [rejected, subject.passing()],
    ] {
        assert_eq!(subject.verify(&both, "cuda"), Err(Negative));
    }
}

#[test]
fn evidence_of_another_bundle_does_not_qualify() {
    let subject = Subject::new();
    let mut other = subject.passing();
    other.bundle = crate::KernelBundleIdentity::from_digests(
        crate::KernelBlobDigest::of_bytes(b"another manifest"),
        [subject.blob.clone()],
    );
    assert_eq!(
        subject.verify(&[other], "cuda"),
        Err(KernelQualificationRefusal::Missing)
    );
}
