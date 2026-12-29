//! Kernel execution trust: whether a publisher's bytes are trusted, and
//! whether a Provider may execute them. Two separate decisions.
//!
//! Implements the `kernel-execution-trust` specification. Signature
//! verification is the one used for Component and Model Artifacts
//! (`magnetar_core::artifact_signature`). Revocation is read from the same
//! trust-store document as Components and Models (owner decision C4), so there
//! is one revocation mechanism. Trust never implies permission, and no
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
use magnetar_model::yaml_value::parse_yaml_value;
use serde_json::{Map, Value};

use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::kernel_artifact_source::signed_digest_string;

/// Schema of the trust-store document shared by Components, Models and
/// kernels. It keeps the name it has today; kernels read the same document.
pub const TRUST_STORE_DOCUMENT_SCHEMA: &str = "magnetar-component-trust";
/// Version of that document, as `magnetar-engine` checks it.
pub const TRUST_STORE_DOCUMENT_SCHEMA_VERSION: u64 = 1;

/// What an authorized key may sign. A key authorized without a purpose list
/// carries both.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SigningPurpose {
    /// A kernel bundle, by its manifest digest.
    BundlePublishing,
    /// A campaign result document (`magnetar.kernel-campaign-result.v1`).
    CampaignResult,
}

impl SigningPurpose {
    fn describe(self) -> &'static str {
        match self {
            Self::BundlePublishing => "bundle publishing",
            Self::CampaignResult => "campaign results",
        }
    }
}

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
    /// Purposes narrowed by the operator, by key id. A key listed here may
    /// sign only the purposes in its set; a key not listed carries both.
    pub key_purposes: BTreeMap<String, BTreeSet<SigningPurpose>>,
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

    /// Authorizes a key for every purpose.
    pub fn trust_publisher_key(
        mut self,
        public_key: VerifyingKeyBytes,
        publisher: PublisherIdentity,
    ) -> Self {
        let key_id = key_id_for(&public_key);
        self.key_purposes.remove(&key_id);
        self.trusted_publisher_keys
            .insert(key_id, (public_key, publisher));
        self
    }

    /// Authorizes a key for the given purposes only.
    pub fn trust_publisher_key_for(
        mut self,
        public_key: VerifyingKeyBytes,
        publisher: PublisherIdentity,
        purposes: &[SigningPurpose],
    ) -> Self {
        let key_id = key_id_for(&public_key);
        self.key_purposes
            .insert(key_id.clone(), purposes.iter().copied().collect());
        self.trusted_publisher_keys
            .insert(key_id, (public_key, publisher));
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
        let tree =
            parse_yaml_value(text).map_err(|reason| KernelTrustStoreError::Malformed { reason })?;
        let raw = TrustStoreDocument::from_value(&tree)
            .map_err(|reason| KernelTrustStoreError::Malformed { reason })?;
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
            if let Some(purposes) = entry.purposes {
                store
                    .key_purposes
                    .insert(actual_key_id.clone(), purposes.into_iter().collect());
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

    /// Whether `key_id` may sign for `purpose`.
    fn key_allows(&self, key_id: &str, purpose: SigningPurpose) -> bool {
        self.key_purposes
            .get(key_id)
            .is_none_or(|purposes| purposes.contains(&purpose))
    }

    /// Evaluates a bundle by its manifest digest and its signature record, if
    /// any, for bundle publishing. See [`Self::evaluate_for`].
    pub fn evaluate(
        &self,
        manifest_digest: &KernelBlobDigest,
        signature: Option<&SignatureRecord>,
    ) -> KernelTrustDecision {
        self.evaluate_for(SigningPurpose::BundlePublishing, manifest_digest, signature)
    }

    /// Evaluates a digest and its signature record, if any, for `purpose`.
    /// Order matches the Component store: revoked digest, pinned digest,
    /// then the signature (revoked key, unauthorized key, purpose, verification).
    /// Envelope metadata is not an input: a claim that does not verify is not
    /// trust.
    pub fn evaluate_for(
        &self,
        purpose: SigningPurpose,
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
        if !self.key_allows(&key_id, purpose) {
            return KernelTrustDecision {
                key_id: Some(key_id.clone()),
                ..KernelTrustDecision::new(
                    KernelTrustOutcome::Untrusted,
                    format!(
                        "signing key {key_id} is not authorized for {}",
                        purpose.describe()
                    ),
                )
            };
        }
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

/// The fields of the trust-store document that kernels read. Filled from the
/// YAML tree by hand: unknown fields are ignored, the three optional sets
/// default to empty, and a field of the wrong type is a malformed document.
struct TrustStoreDocument {
    schema: String,
    schema_version: u64,
    revoked_digests: BTreeSet<String>,
    trusted_publisher_keys: BTreeMap<String, TrustedPublisherKeyEntry>,
    revoked_keys: BTreeSet<String>,
}

struct TrustedPublisherKeyEntry {
    public_key: String,
    publisher: TrustedPublisherName,
    /// None when the entry names no purposes: the key carries both.
    purposes: Option<BTreeSet<SigningPurpose>>,
}

struct TrustedPublisherName {
    name: String,
}

impl TrustStoreDocument {
    fn from_value(tree: &Value) -> Result<Self, String> {
        let root = expect_mapping(tree, "trust store")?;
        Ok(Self {
            schema: expect_string(required(root, "schema")?, "schema")?,
            schema_version: required(root, "schema_version")?
                .as_u64()
                .ok_or_else(|| invalid_type("schema_version", "an unsigned integer"))?,
            revoked_digests: optional_string_set(root, "revoked_digests")?,
            trusted_publisher_keys: optional_publisher_keys(root)?,
            revoked_keys: optional_string_set(root, "revoked_keys")?,
        })
    }
}

impl TrustedPublisherKeyEntry {
    fn from_value(tree: &Value) -> Result<Self, String> {
        let entry = expect_mapping(tree, "trusted_publisher_keys entry")?;
        let publisher = expect_mapping(required(entry, "publisher")?, "publisher")?;
        Ok(Self {
            public_key: expect_string(required(entry, "public_key")?, "public_key")?,
            publisher: TrustedPublisherName {
                name: expect_string(required(publisher, "name")?, "name")?,
            },
            purposes: optional_purposes(entry)?,
        })
    }
}

/// The optional `purposes` of a key entry: a non-empty sequence of
/// `bundle_publishing` and `campaign_result`.
fn optional_purposes(map: &Map<String, Value>) -> Result<Option<BTreeSet<SigningPurpose>>, String> {
    let Some(tree) = map.get("purposes") else {
        return Ok(None);
    };
    let items = tree
        .as_array()
        .ok_or_else(|| invalid_type("purposes", "a sequence"))?;
    let mut purposes = BTreeSet::new();
    for item in items {
        purposes.insert(match expect_string(item, "purposes")?.as_str() {
            "bundle_publishing" => SigningPurpose::BundlePublishing,
            "campaign_result" => SigningPurpose::CampaignResult,
            other => return Err(format!("unknown signing purpose `{other}`")),
        });
    }
    if purposes.is_empty() {
        return Err("`purposes` names no purpose".into());
    }
    Ok(Some(purposes))
}

fn required<'a>(map: &'a Map<String, Value>, field: &str) -> Result<&'a Value, String> {
    map.get(field)
        .ok_or_else(|| format!("missing field `{field}`"))
}

fn expect_mapping<'a>(tree: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    tree.as_object()
        .ok_or_else(|| invalid_type(what, "a mapping"))
}

fn expect_string(tree: &Value, field: &str) -> Result<String, String> {
    tree.as_str()
        .map(str::to_owned)
        .ok_or_else(|| invalid_type(field, "a string"))
}

fn optional_string_set(map: &Map<String, Value>, field: &str) -> Result<BTreeSet<String>, String> {
    match map.get(field) {
        None => Ok(BTreeSet::new()),
        Some(tree) => tree
            .as_array()
            .ok_or_else(|| invalid_type(field, "a sequence"))?
            .iter()
            .map(|item| expect_string(item, field))
            .collect(),
    }
}

fn optional_publisher_keys(
    map: &Map<String, Value>,
) -> Result<BTreeMap<String, TrustedPublisherKeyEntry>, String> {
    match map.get("trusted_publisher_keys") {
        None => Ok(BTreeMap::new()),
        Some(tree) => expect_mapping(tree, "trusted_publisher_keys")?
            .iter()
            .map(|(key_id, entry)| {
                Ok((key_id.clone(), TrustedPublisherKeyEntry::from_value(entry)?))
            })
            .collect(),
    }
}

fn invalid_type(field: &str, expected: &str) -> String {
    format!("invalid type for `{field}`: expected {expected}")
}

fn is_sha256_digest(value: &str) -> bool {
    value
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests;
