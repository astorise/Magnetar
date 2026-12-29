use super::*;
use ed25519_dalek::{Signer, SigningKey};

fn manifest_digest(label: &str) -> KernelBlobDigest {
    KernelBlobDigest::of_bytes(label.as_bytes())
}

fn signing_key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn signed(key: &SigningKey, digest: &KernelBlobDigest) -> SignatureRecord {
    let key_id = key_id_for(&key.verifying_key().to_bytes());
    let signature = key.sign(signed_digest_string(digest).as_bytes()).to_bytes();
    SignatureRecord::new(key_id, signature, signed_digest_string(digest))
}

fn store_trusting(key: &SigningKey) -> KernelTrustStore {
    KernelTrustStore::default().trust_publisher_key(
        key.verifying_key().to_bytes(),
        PublisherIdentity::new("kernel-publisher"),
    )
}

#[test]
fn signed_bundle_from_an_authorized_publisher_is_trusted() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let decision = store_trusting(&key).evaluate(&digest, Some(&signed(&key, &digest)));
    assert_eq!(decision.outcome, KernelTrustOutcome::Trusted);
    assert_eq!(
        decision.publisher,
        Some(PublisherIdentity::new("kernel-publisher"))
    );
    assert!(decision.key_id.is_some());
}

#[test]
fn signature_over_another_digest_is_invalid() {
    let key = signing_key(1);
    let signed_digest = manifest_digest("manifest-a");
    let bundle_digest = manifest_digest("manifest-b");
    let record = signed(&key, &signed_digest);
    let decision = store_trusting(&key).evaluate(&bundle_digest, Some(&record));
    assert_eq!(decision.outcome, KernelTrustOutcome::Invalid);
}

#[test]
fn revoked_key_makes_the_bundle_revoked() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let record = signed(&key, &digest);
    let store = store_trusting(&key).revoke_key(record.key_id.clone());
    let decision = store.evaluate(&digest, Some(&record));
    assert_eq!(decision.outcome, KernelTrustOutcome::Revoked);
}

#[test]
fn envelope_metadata_without_a_verifying_signature_is_not_trust() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let decision = store_trusting(&key).evaluate(&digest, None);
    assert_eq!(decision.outcome, KernelTrustOutcome::Untrusted);
    assert!(decision.publisher.is_none());
}

#[test]
fn pinned_manifest_digest_is_trusted_without_a_publisher() {
    let digest = manifest_digest("manifest-a");
    let store = KernelTrustStore::default().pin_manifest_digest(&digest);
    let decision = store.evaluate(&digest, None);
    assert_eq!(decision.outcome, KernelTrustOutcome::Trusted);
    assert!(decision.publisher.is_none());
}

#[test]
fn pinned_manifest_digest_does_not_trust_another_manifest() {
    let pinned = manifest_digest("manifest-a");
    let store = KernelTrustStore::default().pin_manifest_digest(&pinned);
    let other = manifest_digest("manifest-b");
    assert_eq!(
        store.evaluate(&other, None).outcome,
        KernelTrustOutcome::Untrusted
    );
}

#[test]
fn revoked_manifest_digest_is_revoked_even_when_pinned() {
    let digest = manifest_digest("manifest-a");
    let store = KernelTrustStore::default()
        .pin_manifest_digest(&digest)
        .revoke_manifest_digest(&digest);
    assert_eq!(
        store.evaluate(&digest, None).outcome,
        KernelTrustOutcome::Revoked
    );
}

#[test]
fn valid_signature_under_an_unauthorized_key_is_untrusted() {
    let operator_key = signing_key(1);
    let publisher_key = signing_key(2);
    let digest = manifest_digest("manifest-a");
    let decision =
        store_trusting(&operator_key).evaluate(&digest, Some(&signed(&publisher_key, &digest)));
    assert_eq!(decision.outcome, KernelTrustOutcome::Untrusted);
    assert!(
        decision.reason.contains("not authorized"),
        "{}",
        decision.reason
    );
}

#[test]
fn a_component_naming_its_own_key_gains_no_trust() {
    // The key is known to the bundle's own record only: the operator's
    // store does not contain it, so the record cannot establish trust.
    let component_key = signing_key(3);
    let digest = manifest_digest("kernel-bundle");
    let decision =
        KernelTrustStore::default().evaluate(&digest, Some(&signed(&component_key, &digest)));
    assert_eq!(decision.outcome, KernelTrustOutcome::Untrusted);
}

/// Decentralized signing, centralized authorization (design D3): no WIT
/// contract carries key material or a signing operation. Scans the WIT
/// files shipped by the Runtime for those vocabularies.
#[test]
fn no_wit_contract_carries_key_material_or_a_signing_operation() {
    let wit_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../magnetar-runtime/wit");
    let forbidden = [
        "private", "signing", "signer", "sign-", "secret", "password",
    ];
    let mut scanned = 0;
    for entry in std::fs::read_dir(wit_dir).expect("WIT directory exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("wit") {
            continue;
        }
        scanned += 1;
        let text = std::fs::read_to_string(&path)
            .expect("WIT file is readable")
            .to_ascii_lowercase();
        for word in forbidden {
            assert!(
                !text.contains(word),
                "{} mentions {word}: no WIT may expose key material or signing",
                path.display()
            );
        }
    }
    assert!(scanned > 0, "the scan must see the Runtime WIT files");
}

#[test]
fn unsigned_bundle_is_untrusted_under_production_policy() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    assert_eq!(
        store_trusting(&key).evaluate(&digest, None).outcome,
        KernelTrustOutcome::Untrusted
    );
}

#[test]
fn trust_store_document_is_read_with_the_component_schema_and_revocations() {
    let key = signing_key(4);
    let key_hex: String = key
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let key_id = key_id_for(&key.verifying_key().to_bytes());
    let revoked = format!("sha256:{}", "b".repeat(64));
    let document = format!(
        "schema: magnetar-component-trust\n\
             schema_version: 1\n\
             revoked_digests:\n  - {revoked}\n\
             trusted_publisher_keys:\n  {key_id}:\n    public_key: {key_hex}\n    publisher:\n      name: kernel-publisher\n\
             revoked_keys:\n  - 00000000000000000000000000000000\n"
    );
    let store = KernelTrustStore::from_trust_store_document(&document).expect("parses");
    let digest = manifest_digest("manifest-a");
    let record = signed(&key, &digest);
    assert_eq!(
        store.evaluate(&digest, Some(&record)).outcome,
        KernelTrustOutcome::Trusted
    );
    let revoked_digest = KernelBlobDigest::sha256("b".repeat(64));
    assert_eq!(
        store.evaluate(&revoked_digest, None).outcome,
        KernelTrustOutcome::Revoked
    );
}

#[test]
fn trust_store_document_rejects_a_key_id_that_does_not_match_its_key() {
    let key = signing_key(4);
    let key_hex: String = key
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let document = format!(
        "schema: magnetar-component-trust\nschema_version: 1\n\
             trusted_publisher_keys:\n  {}:\n    public_key: {key_hex}\n    publisher:\n      name: x\n",
        "0".repeat(32)
    );
    assert_eq!(
        KernelTrustStore::from_trust_store_document(&document),
        Err(KernelTrustStoreError::KeyIdMismatch)
    );
}

#[test]
fn trust_store_document_with_another_schema_is_refused() {
    assert_eq!(
        KernelTrustStore::from_trust_store_document("schema: other\nschema_version: 1\n"),
        Err(KernelTrustStoreError::UnsupportedSchema)
    );
}

#[test]
fn trusted_bundle_without_permission_is_not_prepared() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let trust = store_trusting(&key).evaluate(&digest, Some(&signed(&key, &digest)));
    let request = PreparationRequest {
        provider: "cuda",
        artifact_format: "nvidia:cubin",
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    };
    assert_eq!(
        preparation_eligibility(&trust, &KernelExecutionPolicy::default(), &request),
        Err(PreparationRefusal::PermissionMissing {
            provider: "cuda".into(),
            artifact_format: "nvidia:cubin".into(),
            publisher: "kernel-publisher".into(),
        })
    );
}

#[test]
fn permission_is_per_format_and_per_provider() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let trust = store_trusting(&key).evaluate(&digest, Some(&signed(&key, &digest)));
    let policy = KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
    let cubin = PreparationRequest {
        provider: "cuda",
        artifact_format: "nvidia:cubin",
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    };
    assert_eq!(preparation_eligibility(&trust, &policy, &cubin), Ok(()));
    let shared_object = PreparationRequest {
        artifact_format: "cpu:shared-object",
        ..cubin
    };
    assert!(matches!(
        preparation_eligibility(&trust, &policy, &shared_object),
        Err(PreparationRefusal::PermissionMissing { .. })
    ));
    let other_provider = PreparationRequest {
        provider: "cpu",
        ..cubin
    };
    assert!(matches!(
        preparation_eligibility(&trust, &policy, &other_provider),
        Err(PreparationRefusal::PermissionMissing { .. })
    ));
}

#[test]
fn pinned_bundle_has_no_publisher_to_permit() {
    let digest = manifest_digest("manifest-a");
    let trust = KernelTrustStore::default()
        .pin_manifest_digest(&digest)
        .evaluate(&digest, None);
    let policy = KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
    let request = PreparationRequest {
        provider: "cuda",
        artifact_format: "nvidia:cubin",
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    };
    assert_eq!(
        preparation_eligibility(&trust, &policy, &request),
        Err(PreparationRefusal::NoPublisherToPermit)
    );
}

#[test]
fn revocation_after_qualification_makes_the_bundle_ineligible() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let record = signed(&key, &digest);
    let policy = KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
    let request = PreparationRequest {
        provider: "cuda",
        artifact_format: "nvidia:cubin",
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    };
    let before = store_trusting(&key).evaluate(&digest, Some(&record));
    assert_eq!(preparation_eligibility(&before, &policy, &request), Ok(()));
    let after = store_trusting(&key)
        .revoke_key(record.key_id.clone())
        .evaluate(&digest, Some(&record));
    assert!(matches!(
        preparation_eligibility(&after, &policy, &request),
        Err(PreparationRefusal::Untrusted { .. })
    ));
}

#[test]
fn unqualified_or_incompatible_or_quarantined_bundles_are_refused_in_order() {
    let key = signing_key(1);
    let digest = manifest_digest("manifest-a");
    let trust = store_trusting(&key).evaluate(&digest, Some(&signed(&key, &digest)));
    let policy = KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
    let base = PreparationRequest {
        provider: "cuda",
        artifact_format: "nvidia:cubin",
        qualified: true,
        target_compatible: true,
        revoked_or_quarantined: false,
    };
    assert_eq!(
        preparation_eligibility(
            &trust,
            &policy,
            &PreparationRequest {
                qualified: false,
                ..base
            }
        ),
        Err(PreparationRefusal::NotQualified)
    );
    assert_eq!(
        preparation_eligibility(
            &trust,
            &policy,
            &PreparationRequest {
                target_compatible: false,
                ..base
            }
        ),
        Err(PreparationRefusal::TargetIncompatible)
    );
    assert_eq!(
        preparation_eligibility(
            &trust,
            &policy,
            &PreparationRequest {
                revoked_or_quarantined: true,
                ..base
            }
        ),
        Err(PreparationRefusal::RevokedOrQuarantined)
    );
}

#[test]
fn trust_store_document_with_a_repeated_key_is_malformed() {
    let document = "schema: magnetar-component-trust\nschema_version: 1\nrevoked_keys:\n  - 00000000000000000000000000000000\nschema_version: 2\n";
    assert!(matches!(
        KernelTrustStore::from_trust_store_document(document),
        Err(KernelTrustStoreError::Malformed { .. })
    ));
}

fn store_trusting_for(key: &SigningKey, purposes: &[SigningPurpose]) -> KernelTrustStore {
    KernelTrustStore::default().trust_publisher_key_for(
        key.verifying_key().to_bytes(),
        PublisherIdentity::new("kernel-publisher"),
        purposes,
    )
}

#[test]
fn a_bundle_publishing_only_key_is_refused_for_a_campaign_result() {
    let key = signing_key(3);
    let digest = manifest_digest("campaign-document-a");
    let store = store_trusting_for(&key, &[SigningPurpose::BundlePublishing]);
    let decision = store.evaluate_for(
        SigningPurpose::CampaignResult,
        &digest,
        Some(&signed(&key, &digest)),
    );
    assert_eq!(decision.outcome, KernelTrustOutcome::Untrusted);
    assert!(
        decision.reason.contains("campaign results"),
        "{}",
        decision.reason
    );
}

#[test]
fn a_campaign_result_key_is_authorized_for_a_campaign_result() {
    let key = signing_key(3);
    let digest = manifest_digest("campaign-document-b");
    let store = store_trusting_for(&key, &[SigningPurpose::CampaignResult]);
    let decision = store.evaluate_for(
        SigningPurpose::CampaignResult,
        &digest,
        Some(&signed(&key, &digest)),
    );
    assert_eq!(decision.outcome, KernelTrustOutcome::Trusted);
}

#[test]
fn a_campaign_result_only_key_cannot_publish_a_bundle() {
    let key = signing_key(3);
    let digest = manifest_digest("bundle-c");
    let store = store_trusting_for(&key, &[SigningPurpose::CampaignResult]);
    let decision = store.evaluate(&digest, Some(&signed(&key, &digest)));
    assert_eq!(decision.outcome, KernelTrustOutcome::Untrusted);
    assert!(
        decision.reason.contains("bundle publishing"),
        "{}",
        decision.reason
    );
}

#[test]
fn a_key_without_a_purpose_list_carries_both_purposes() {
    let key = signing_key(3);
    let digest = manifest_digest("both-d");
    let record = signed(&key, &digest);
    let store = store_trusting(&key);
    assert_eq!(
        store.evaluate(&digest, Some(&record)).outcome,
        KernelTrustOutcome::Trusted
    );
    assert_eq!(
        store
            .evaluate_for(SigningPurpose::CampaignResult, &digest, Some(&record))
            .outcome,
        KernelTrustOutcome::Trusted
    );
}

#[test]
fn a_trust_store_document_narrows_a_key_to_its_purposes() {
    let key = signing_key(3);
    let digest = manifest_digest("document-e");
    let record = signed(&key, &digest);
    let key_id = key_id_for(&key.verifying_key().to_bytes());
    let key_hex: String = key
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let document = format!(
        "schema: magnetar-component-trust\nschema_version: 1\ntrusted_publisher_keys:\n  {key_id}:\n    public_key: {key_hex}\n    publisher:\n      name: x\n    purposes:\n      - campaign_result\n"
    );
    let store = KernelTrustStore::from_trust_store_document(&document).expect("parsed");
    assert_eq!(
        store
            .evaluate_for(SigningPurpose::CampaignResult, &digest, Some(&record))
            .outcome,
        KernelTrustOutcome::Trusted
    );
    assert_eq!(
        store.evaluate(&digest, Some(&record)).outcome,
        KernelTrustOutcome::Untrusted
    );
}

#[test]
fn a_trust_store_document_rejects_an_unknown_or_empty_purpose() {
    let key = signing_key(3);
    let key_id = key_id_for(&key.verifying_key().to_bytes());
    let key_hex: String = key
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    for purposes in ["[sign_anything]", "[]"] {
        let document = format!(
            "schema: magnetar-component-trust\nschema_version: 1\ntrusted_publisher_keys:\n  {key_id}:\n    public_key: {key_hex}\n    publisher:\n      name: x\n    purposes: {purposes}\n"
        );
        assert!(
            matches!(
                KernelTrustStore::from_trust_store_document(&document),
                Err(KernelTrustStoreError::Malformed { .. })
            ),
            "{purposes}"
        );
    }
}
