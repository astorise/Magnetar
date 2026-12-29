use std::fmt::Debug;

use ed25519_dalek::pkcs8::spki::der::pem::LineEnding;
use ed25519_dalek::pkcs8::{EncodePrivateKey, KeypairBytes};
use magnetar_runtime::artifact_signature::PublisherIdentity;
use magnetar_runtime::kernel_execution_trust::{
    KernelTrustOutcome, KernelTrustStore, SigningPurpose,
};
use magnetar_runtime::operator::OperatorFamily;
use magnetar_runtime::tuning_promotion::{DeviceTarget, GuardSet, HardwareTarget};
use magnetar_runtime::{OperatorId, campaign_signature_document, parse_campaign_signature};

use super::*;

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn trusting(key: &SigningKey) -> KernelTrustStore {
    KernelTrustStore::default().trust_publisher_key(
        key.verifying_key().to_bytes(),
        PublisherIdentity::new("bench"),
    )
}

fn result() -> KernelCampaignResult {
    let device = DeviceTarget::Accelerator {
        architecture: "sm_86".into(),
    };
    KernelCampaignResult {
        id: "campaign-1".into(),
        operator: OperatorId::new("magnetar", "silu-mul", 1, OperatorFamily::Activation),
        target: HardwareTarget::new("magnetar:provider/cuda", device, 595).expect("a target"),
        candidate: KernelBlobDigest::sha256("a".repeat(64)),
        based_on: None,
        workload: "two-short-prompts".into(),
        interleaved: true,
        candidate_runs: 10,
        incumbent_runs: 10,
        gain_permille: 110,
        gain_lower_bound_permille: 80,
        correctness_passed: true,
        guards: GuardSet::default(),
        candidate_peak_memory_bytes: 1 << 30,
        candidate_p95_latency_us: 900,
        requested_privileges: Vec::new(),
    }
}

fn untrusted<T: Debug>(outcome: Result<T, KernelCampaignRefusal>) -> KernelTrustOutcome {
    match outcome {
        Err(KernelCampaignRefusal::Untrusted(decision)) => decision.outcome,
        other => panic!("trusted or refused for another reason: {other:?}"),
    }
}

#[test]
fn a_signed_result_verifies_once_its_signature_is_written_and_read() {
    let (key, document) = (key(1), result().document().expect("written"));
    let (signed, signature) = sign(&document, &key).expect("signs");
    assert_eq!(signed, result());
    let written = campaign_signature_document(&signature).expect("written");
    let read = parse_campaign_signature(&written);
    assert_eq!(read.as_ref(), Ok(&signature));
    assert_eq!(
        KernelCampaignResult::verify(&document, &signature, &trusting(&key)),
        Ok(result())
    );
}

#[test]
fn a_signature_covers_the_exact_bytes_of_one_document_and_one_key() {
    let (key, other) = (key(1), key(2));
    let document = result().document().expect("written");
    let (_, signature) = sign(&document, &key).expect("signs");
    let trust = trusting(&key);
    let spaced = format!("{document}\n");
    assert_eq!(
        untrusted(KernelCampaignResult::verify(&spaced, &signature, &trust)),
        KernelTrustOutcome::Invalid
    );
    assert_eq!(
        untrusted(KernelCampaignResult::verify(
            &document,
            &signature,
            &trusting(&other)
        )),
        KernelTrustOutcome::Untrusted
    );
    let revoked = trust.revoke_key(signature.key_id.clone());
    assert_eq!(
        untrusted(KernelCampaignResult::verify(
            &document, &signature, &revoked
        )),
        KernelTrustOutcome::Revoked
    );
}

#[test]
fn a_check_refuses_what_every_runtime_with_this_store_would() {
    let (key, document) = (key(1), result().document().expect("written"));
    let (_, signature) = sign(&document, &key).expect("signs");
    // The digest the operator pinned for a development bundle signs nothing.
    let digest = KernelBlobDigest::of_bytes(document.as_bytes());
    let pinned = KernelTrustStore::default().pin_manifest_digest(&digest);
    assert_eq!(
        untrusted(KernelCampaignResult::verify(&document, &signature, &pinned)),
        KernelTrustOutcome::Untrusted
    );
    let publishing = KernelTrustStore::default().trust_publisher_key_for(
        key.verifying_key().to_bytes(),
        PublisherIdentity::new("bench"),
        &[SigningPurpose::BundlePublishing],
    );
    assert_eq!(
        untrusted(KernelCampaignResult::verify(
            &document,
            &signature,
            &publishing
        )),
        KernelTrustOutcome::Untrusted
    );
    let candidate = result().candidate;
    let revoking = trusting(&key).revoke_manifest_digest(&candidate);
    assert_eq!(
        KernelCampaignResult::verify(&document, &signature, &revoking),
        Err(KernelCampaignRefusal::CandidateRevoked { candidate })
    );
    // Signed by a program that does not refuse privileges.
    let asking = asking_for_a_privilege();
    let digest = signed_digest_string(&KernelBlobDigest::of_bytes(asking.as_bytes()));
    let signature = SignatureRecord::new(
        signature.key_id,
        key.sign(digest.as_bytes()).to_bytes(),
        digest,
    );
    assert_eq!(
        KernelCampaignResult::verify(&asking, &signature, &trusting(&key)),
        Err(KernelCampaignRefusal::Privilege {
            privilege: "filesystem".into()
        })
    );
}

fn asking_for_a_privilege() -> String {
    let asking = KernelCampaignResult {
        requested_privileges: vec!["filesystem".into()],
        ..result()
    };
    asking.document().expect("written")
}

#[test]
fn nothing_but_a_result_every_runtime_could_accept_is_signed() {
    let manifest = r#"{"schema": "magnetar.kernel-artifact.v1"}"#;
    assert!(matches!(
        sign(manifest, &key(1)),
        Err(KernelCampaignRefusal::Schema { .. })
    ));
    assert!(matches!(
        sign("sha256:aa", &key(1)),
        Err(KernelCampaignRefusal::Document(_))
    ));
    assert_eq!(
        sign(&asking_for_a_privilege(), &key(1)),
        Err(KernelCampaignRefusal::Privilege {
            privilege: "filesystem".into()
        })
    );
}

#[test]
fn a_key_is_read_with_or_without_its_public_half() {
    let key = key(3);
    // `openssl genpkey` leaves the public half out.
    let without = KeypairBytes {
        secret_key: key.to_bytes(),
        public_key: None,
    };
    for pem in [
        key.to_pkcs8_pem(LineEnding::LF).expect("encodes"),
        without.to_pkcs8_pem(LineEnding::LF).expect("encodes"),
    ] {
        assert_eq!(read_key(&pem).expect("reads").to_bytes(), key.to_bytes());
    }
    assert!(read_key("").is_err());
    assert!(read_key(&"0".repeat(64)).is_err());
}

#[test]
fn a_file_longer_than_any_document_is_not_read_whole() {
    let name = format!("campaign-result-long-{}", std::process::id());
    let path = std::env::temp_dir().join(name);
    let limit = KernelManifestLimits::default().max_manifest_bytes;
    let file = File::create(&path).expect("a file");
    let read = [limit, limit + 1].map(|length| {
        file.set_len(length as u64).expect("grows");
        read_file(&path).map(|text| text.len())
    });
    std::fs::remove_file(&path).expect("removes");
    assert_eq!(read[0].as_ref().ok(), Some(&limit));
    assert!(matches!(read[1], Err(FileRefusal::TooLong { limit: at }) if at == limit));
}

#[test]
fn a_file_that_is_no_text_is_refused() {
    let name = format!("campaign-result-bytes-{}", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, [0xFF]).expect("writes");
    let read = read_file(&path);
    std::fs::remove_file(&path).expect("removes");
    assert!(matches!(read, Err(FileRefusal::NotText)), "{read:?}");
    assert!(matches!(read_file(&path), Err(FileRefusal::Unreadable(_))));
}
