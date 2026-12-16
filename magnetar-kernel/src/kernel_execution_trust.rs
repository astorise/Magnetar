//! Kernel execution trust: whether a publisher's bytes are trusted, and
//! whether a Provider may execute them. Two separate decisions.
//!
//! Implements `openspec/changes/define-kernel-artifact-sources` tasks 2.1 to
//! 2.3. Signature verification is the one used for Component and Model
//! Artifacts (`magnetar_core::artifact_signature`). Revocation is read from the
//! same trust-store document as Components and Models (owner decision C4), so
//! there is one revocation mechanism. Trust never implies permission, and no
//! permission is granted by default.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
};

use magnetar_core::artifact_signature::{
    PublisherIdentity, SignatureRecord, SignatureVerification, VerifyingKeyBytes, decode_hex,
    key_id_for, verify_signature,
};
use serde::Deserialize;

use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::kernel_artifact_source::signed_digest_string;

/// Schema of the trust-store document shared by Components, Models and
/// kernels. It keeps the name it has today; kernels read the same document.
pub const TRUST_STORE_DOCUMENT_SCHEMA: &str = "magnetar-component-trust";
/// Version of that document, as `magnetar-engine` checks it.
pub const TRUST_STORE_DOCUMENT_SCHEMA_VERSION: u64 = 1;

/// Trust store for kernel bundles. Trusted publisher keys and revocations
/// come from the operator's trust-store document. Pinned manifest digests are
/// set in code, for development only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelTrustStore {
    /// Manifest digests (`sha256:<hex>`) trusted without a signature.
    pub pinned_manifest_digests: BTreeSet<String>,
    /// Manifest digests whose bundles are rejected outright.
    pub revoked_manifest_digests: BTreeSet<String>,
    /// Ed25519 keys the operator authorized, by key id.
    pub trusted_publisher_keys: BTreeMap<String, (VerifyingKeyBytes, PublisherIdentity)>,
    /// Key ids whose signatures are rejected outright.
    pub revoked_keys: BTreeSet<String>,
}

/// The outcome of a kernel trust evaluation. Same four states as the
/// Component and Model trust stores, without the Component-only ones.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelTrustOutcome {
    Trusted,
    Untrusted,
    Revoked,
    Invalid,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelTrustDecision {
    pub outcome: KernelTrustOutcome,
    /// Set only for a verified signature. A pinned digest carries no
    /// publisher, so it can never match an execution permission.
    pub publisher: Option<PublisherIdentity>,
    pub key_id: Option<String>,
    pub reason: String,
}

impl KernelTrustDecision {
    fn new(outcome: KernelTrustOutcome, reason: impl Into<String>) -> Self {
        Self {
            outcome,
            publisher: None,
            key_id: None,
            reason: reason.into(),
        }
    }

    pub fn is_trusted(&self) -> bool {
        self.outcome == KernelTrustOutcome::Trusted
    }
}

impl KernelTrustStore {
    pub fn pin_manifest_digest(mut self, digest: &KernelBlobDigest) -> Self {
        self.pinned_manifest_digests
            .insert(signed_digest_string(digest));
        self
    }

    pub fn revoke_manifest_digest(mut self, digest: &KernelBlobDigest) -> Self {
        self.revoked_manifest_digests
            .insert(signed_digest_string(digest));
        self
    }

    pub fn trust_publisher_key(
        mut self,
        public_key: VerifyingKeyBytes,
        publisher: PublisherIdentity,
    ) -> Self {
        self.trusted_publisher_keys
            .insert(key_id_for(&public_key), (public_key, publisher));
        self
    }

    pub fn revoke_key(mut self, key_id: impl Into<String>) -> Self {
        self.revoked_keys.insert(key_id.into().to_ascii_lowercase());
        self
    }

    /// Reads the operator's trust-store document. Its Component and Model
    /// fields are ignored here, except `revoked_digests` and `revoked_keys`,
    /// which apply to kernels too. Its `trusted_publisher_keys` must name
    /// each key by its id.
    pub fn from_trust_store_document(text: &str) -> Result<Self, KernelTrustStoreError> {
        let raw: TrustStoreDocument =
            serde_norway::from_str(text).map_err(|source| KernelTrustStoreError::Malformed {
                reason: source.to_string(),
            })?;
        if raw.schema != TRUST_STORE_DOCUMENT_SCHEMA {
            return Err(KernelTrustStoreError::UnsupportedSchema);
        }
        if raw.schema_version != TRUST_STORE_DOCUMENT_SCHEMA_VERSION {
            return Err(KernelTrustStoreError::UnsupportedSchemaVersion);
        }
        for digest in &raw.revoked_digests {
            if !is_sha256_digest(digest) {
                return Err(KernelTrustStoreError::InvalidDigest);
            }
        }
        let mut store = Self::default();
        for digest in raw.revoked_digests {
            store
                .revoked_manifest_digests
                .insert(digest.to_ascii_lowercase());
        }
        for (declared_key_id, entry) in raw.trusted_publisher_keys {
            let public_key: VerifyingKeyBytes =
                decode_hex(&entry.public_key).ok_or(KernelTrustStoreError::InvalidPublicKey)?;
            let actual_key_id = key_id_for(&public_key);
            if declared_key_id.to_ascii_lowercase() != actual_key_id {
                return Err(KernelTrustStoreError::KeyIdMismatch);
            }
            store.trusted_publisher_keys.insert(
                actual_key_id,
                (public_key, PublisherIdentity::new(entry.publisher.name)),
            );
        }
        store.revoked_keys = raw
            .revoked_keys
            .into_iter()
            .map(|key_id| key_id.to_ascii_lowercase())
            .collect();
        Ok(store)
    }

    /// Evaluates a bundle by its manifest digest and its signature record, if
    /// any. Order matches the Component store: revoked digest, pinned digest,
    /// then the signature (revoked key, unauthorized key, verification).
    /// Envelope metadata is not an input: a claim that does not verify is not
    /// trust.
    pub fn evaluate(
        &self,
        manifest_digest: &KernelBlobDigest,
        signature: Option<&SignatureRecord>,
    ) -> KernelTrustDecision {
        let digest = signed_digest_string(manifest_digest);
        if self.revoked_manifest_digests.contains(&digest) {
            return KernelTrustDecision::new(
                KernelTrustOutcome::Revoked,
                "manifest digest revoked",
            );
        }
        if self.pinned_manifest_digests.contains(&digest) {
            return KernelTrustDecision::new(
                KernelTrustOutcome::Trusted,
                "manifest digest pinned by the operator",
            );
        }
        let Some(record) = signature else {
            return KernelTrustDecision::new(
                KernelTrustOutcome::Untrusted,
                "no signature verifies this manifest; envelope metadata is a claim only",
            );
        };
        let key_id = record.key_id.to_ascii_lowercase();
        if self.revoked_keys.contains(&key_id) {
            return KernelTrustDecision {
                key_id: Some(key_id),
                ..KernelTrustDecision::new(KernelTrustOutcome::Revoked, "signature key revoked")
            };
        }
        let Some((public_key, publisher)) = self.trusted_publisher_keys.get(&key_id) else {
            return KernelTrustDecision {
                key_id: Some(key_id.clone()),
                ..KernelTrustDecision::new(
                    KernelTrustOutcome::Untrusted,
                    format!("signing key {key_id} is not authorized by the operator"),
                )
            };
        };
        match verify_signature(record, public_key, &digest) {
            SignatureVerification::Verified => KernelTrustDecision {
                outcome: KernelTrustOutcome::Trusted,
                publisher: Some(publisher.clone()),
                key_id: Some(key_id),
                reason: "signature verified against an operator-authorized key".into(),
            },
            SignatureVerification::DigestMismatch => KernelTrustDecision {
                key_id: Some(key_id),
                ..KernelTrustDecision::new(
                    KernelTrustOutcome::Invalid,
                    "signed digest is not the manifest digest",
                )
            },
            SignatureVerification::Invalid => KernelTrustDecision {
                key_id: Some(key_id),
                ..KernelTrustDecision::new(
                    KernelTrustOutcome::Invalid,
                    "signature does not verify under the authorized key",
                )
            },
        }
    }
}

/// One (provider, artifact format, publisher) triple the deployment granted.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct KernelExecutionPermission {
    pub provider: String,
    pub artifact_format: String,
    pub publisher: String,
}

/// Execution permissions. Denied by default: an empty policy permits nothing.
/// Trust, qualification and a Component's own signature never add an entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelExecutionPolicy {
    permissions: BTreeSet<KernelExecutionPermission>,
}

impl KernelExecutionPolicy {
    pub fn grant(
        mut self,
        provider: impl Into<String>,
        artifact_format: impl Into<String>,
        publisher: impl Into<String>,
    ) -> Self {
        self.permissions.insert(KernelExecutionPermission {
            provider: provider.into(),
            artifact_format: artifact_format.into(),
            publisher: publisher.into(),
        });
        self
    }

    pub fn permits(&self, provider: &str, artifact_format: &str, publisher: &str) -> bool {
        self.permissions.iter().any(|permission| {
            permission.provider == provider
                && permission.artifact_format == artifact_format
                && permission.publisher == publisher
        })
    }
}

/// What a Provider preparation asks about a bundle, besides its trust.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparationRequest<'a> {
    pub provider: &'a str,
    pub artifact_format: &'a str,
    pub qualified: bool,
    pub target_compatible: bool,
    /// True when the bundle is revoked or quarantined by the registry.
    pub revoked_or_quarantined: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PreparationRefusal {
    Untrusted {
        reason: String,
    },
    NoPublisherToPermit,
    PermissionMissing {
        provider: String,
        artifact_format: String,
        publisher: String,
    },
    NotQualified,
    TargetIncompatible,
    RevokedOrQuarantined,
}

impl fmt::Display for PreparationRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Untrusted { reason } => write!(f, "kernel bundle is not trusted: {reason}"),
            Self::NoPublisherToPermit => {
                write!(
                    f,
                    "kernel bundle has no verified publisher to hold an execution permission"
                )
            }
            Self::PermissionMissing {
                provider,
                artifact_format,
                publisher,
            } => write!(
                f,
                "no execution permission for {provider} to run {artifact_format} from {publisher}"
            ),
            Self::NotQualified => write!(f, "kernel bundle is not qualified for this envelope"),
            Self::TargetIncompatible => write!(f, "kernel bundle does not match the target"),
            Self::RevokedOrQuarantined => write!(f, "kernel bundle is revoked or quarantined"),
        }
    }
}

impl Error for PreparationRefusal {}

/// Preparation eligibility, checked in this order: not revoked or quarantined,
/// trusted, permitted for this Provider and format, qualified, target
/// compatible. The first failing condition is the refusal.
pub fn preparation_eligibility(
    trust: &KernelTrustDecision,
    policy: &KernelExecutionPolicy,
    request: &PreparationRequest<'_>,
) -> Result<(), PreparationRefusal> {
    if request.revoked_or_quarantined {
        return Err(PreparationRefusal::RevokedOrQuarantined);
    }
    if !trust.is_trusted() {
        return Err(PreparationRefusal::Untrusted {
            reason: trust.reason.clone(),
        });
    }
    let Some(publisher) = &trust.publisher else {
        return Err(PreparationRefusal::NoPublisherToPermit);
    };
    if !policy.permits(request.provider, request.artifact_format, &publisher.name) {
        return Err(PreparationRefusal::PermissionMissing {
            provider: request.provider.to_owned(),
            artifact_format: request.artifact_format.to_owned(),
            publisher: publisher.name.clone(),
        });
    }
    if !request.qualified {
        return Err(PreparationRefusal::NotQualified);
    }
    if !request.target_compatible {
        return Err(PreparationRefusal::TargetIncompatible);
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelTrustStoreError {
    Malformed { reason: String },
    UnsupportedSchema,
    UnsupportedSchemaVersion,
    InvalidDigest,
    InvalidPublicKey,
    KeyIdMismatch,
}

impl fmt::Display for KernelTrustStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { reason } => write!(f, "trust store is malformed: {reason}"),
            Self::UnsupportedSchema => write!(f, "unsupported trust store schema"),
            Self::UnsupportedSchemaVersion => write!(f, "unsupported trust store schema version"),
            Self::InvalidDigest => write!(f, "trust store digests must be canonical sha256 values"),
            Self::InvalidPublicKey => write!(f, "trusted publisher key is not valid hex"),
            Self::KeyIdMismatch => write!(f, "trusted publisher key id does not match its key"),
        }
    }
}

impl Error for KernelTrustStoreError {}

#[derive(Deserialize)]
struct TrustStoreDocument {
    schema: String,
    schema_version: u64,
    #[serde(default)]
    revoked_digests: BTreeSet<String>,
    #[serde(default)]
    trusted_publisher_keys: BTreeMap<String, TrustedPublisherKeyEntry>,
    #[serde(default)]
    revoked_keys: BTreeSet<String>,
}

#[derive(Deserialize)]
struct TrustedPublisherKeyEntry {
    public_key: String,
    publisher: TrustedPublisherName,
}

#[derive(Deserialize)]
struct TrustedPublisherName {
    name: String,
}

fn is_sha256_digest(value: &str) -> bool {
    value
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests {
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
        let policy =
            KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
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
        let policy =
            KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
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
        let policy =
            KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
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
        let policy =
            KernelExecutionPolicy::default().grant("cuda", "nvidia:cubin", "kernel-publisher");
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
}
