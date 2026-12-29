//! The JSON documents that a host reads from files to deliver or to promote a
//! kernel: a detached signature, the evidence of a test bench, a campaign
//! result. They are untrusted text, and all are read the same way. Reading one
//! checks its form; what it says is judged where it is submitted.

use std::{collections::BTreeSet, error::Error, fmt};

use magnetar_core::artifact_signature::{SignatureRecord, decode_hex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::kernel_artifact::CompiledKernelArtifactId;
use crate::kernel_artifact_manifest::{
    KernelBlobDigest, KernelManifestError, KernelManifestLimits, parse_operator,
    scan_manifest_structure,
};
use crate::kernel_artifact_source::{KernelBundleIdentity, signed_digest_string};
use crate::kernel_qualification::{
    CorrectnessOracleIdentity, KernelQualificationEvidence, QualificationIdentity,
    QualificationProfile, QualificationRecord, QualificationStatus,
};
use crate::{ComputeDType, OperatorId, ProviderBinding};

/// The schema of the evidence of a test bench.
pub const KERNEL_QUALIFICATION_EVIDENCE_SCHEMA: &str = "magnetar.kernel-qualification-evidence.v1";

/// The one signature algorithm of a [`SignatureRecord`].
const SIGNATURE_ALGORITHM: &str = "ed25519";

/// Why a document is not read, or not written.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelDocumentError {
    /// Over the size or nesting limit, a duplicate key, or not JSON.
    Document(KernelManifestError),
    Schema {
        schema: String,
    },
    /// A field is missing, unknown or of the wrong form.
    Malformed {
        reason: String,
    },
}

impl fmt::Display for KernelDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Document(error) => write!(f, "{error}"),
            Self::Schema { schema } => write!(f, "unsupported schema '{schema}'"),
            Self::Malformed { reason } => f.write_str(reason),
        }
    }
}

impl Error for KernelDocumentError {}

pub(super) fn malformed(reason: impl Into<String>) -> KernelDocumentError {
    KernelDocumentError::Malformed {
        reason: reason.into(),
    }
}

/// A `sha256:<64 lowercase hex>` string.
pub(super) fn digest(field: &str, text: &str) -> Result<KernelBlobDigest, KernelDocumentError> {
    text.strip_prefix("sha256:")
        .map(|value| KernelBlobDigest {
            algorithm: "sha256".into(),
            value: value.into(),
        })
        .filter(KernelBlobDigest::is_well_formed)
        .ok_or_else(|| malformed(format!("{field} is not 'sha256:<64 lowercase hex>'")))
}

/// The operator of a document, which names nothing else.
pub(super) fn operator(value: &Value) -> Result<OperatorId, KernelDocumentError> {
    let known = ["namespace", "name", "version", "family"];
    if let Some(field) = value
        .as_object()
        .and_then(|object| object.keys().find(|key| !known.contains(&key.as_str())))
    {
        return Err(malformed(format!("unknown field `operator.{field}`")));
    }
    parse_operator(value).map_err(KernelDocumentError::Document)
}

pub(super) fn operator_value(operator: &OperatorId) -> Value {
    json!({
        "namespace": operator.namespace(),
        "name": operator.name(),
        "version": operator.version(),
        "family": operator.family().id(),
    })
}

/// Whether the arrays of `value` are lists of strings, the only ones there are.
/// The derived readers take an array for a structure too, and its fields would
/// go unnamed.
fn names_its_fields(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().all(Value::is_string),
        Value::Object(fields) => fields.values().all(names_its_fields),
        _ => true,
    }
}

/// Reads an untrusted JSON object, in the order of manifest v1: size limit,
/// then the duplicate-key and nesting scan, then the value.
fn untrusted_json(text: &str) -> Result<Value, KernelDocumentError> {
    let limits = KernelManifestLimits::default();
    if text.len() > limits.max_manifest_bytes {
        return Err(KernelDocumentError::Document(
            KernelManifestError::TooLarge {
                limit: limits.max_manifest_bytes,
                actual: text.len(),
            },
        ));
    }
    scan_manifest_structure(text, &limits).map_err(KernelDocumentError::Document)?;
    let value: Value = serde_json::from_str(text).map_err(|error| {
        KernelDocumentError::Document(KernelManifestError::InvalidJson {
            reason: error.to_string(),
        })
    })?;
    if value.is_object() && names_its_fields(&value) {
        Ok(value)
    } else {
        Err(malformed("an object is expected where another value is"))
    }
}

/// Reads an untrusted JSON object that says it is of `schema`.
pub(super) fn untrusted_document<T: for<'de> Deserialize<'de>>(
    text: &str,
    schema: &str,
) -> Result<T, KernelDocumentError> {
    let value = untrusted_json(text)?;
    // Before the fields: another schema has other ones.
    if let Some(named) = value.get("schema").and_then(Value::as_str)
        && named != schema
    {
        return Err(KernelDocumentError::Schema {
            schema: named.into(),
        });
    }
    serde_json::from_value(value).map_err(|error| malformed(error.to_string()))
}

pub(super) fn to_json(document: &impl Serialize) -> String {
    // Strings, integers and booleans under string keys: nothing can fail.
    serde_json::to_string_pretty(document).expect("a document of plain values")
}

/// The detached signature of a kernel bundle or of a campaign result, with the
/// field names of a kernel manifest's signature.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SignatureDocument {
    algorithm: String,
    key_id: String,
    signed_digest: String,
    /// In hex.
    signature: String,
}

/// Parses the detached signature of a kernel bundle, for
/// [`super::KernelDeliveryRequest::signature`], or of a campaign result, for
/// [`crate::Runtime::submit_campaign_result`]. Nothing is verified here.
pub fn parse_kernel_signature(text: &str) -> Result<SignatureRecord, KernelDocumentError> {
    let document: SignatureDocument = serde_json::from_value(untrusted_json(text)?)
        .map_err(|error| malformed(format!("signature: {error}")))?;
    if document.algorithm != SIGNATURE_ALGORITHM {
        return Err(malformed(format!(
            "signature: unsupported algorithm '{}'",
            document.algorithm
        )));
    }
    let signature = decode_hex(&document.signature)
        .ok_or_else(|| malformed("signature: not 128 hex digits"))?;
    Ok(SignatureRecord::new(
        document.key_id,
        signature,
        document.signed_digest,
    ))
}

/// The JSON document of a signature, which [`parse_kernel_signature`] reads.
pub fn kernel_signature_document(signature: &SignatureRecord) -> String {
    let hex = signature.signature.iter();
    to_json(&SignatureDocument {
        algorithm: SIGNATURE_ALGORITHM.into(),
        key_id: signature.key_id.clone(),
        signed_digest: signature.signed_digest.clone(),
        signature: hex.map(|byte| format!("{byte:02x}")).collect(),
    })
}

/// The evidence of a test bench, as it is read and as it is written. It has
/// what `verify_kernel_qualification` compares, for a kernel of the one dtype
/// and the one layout that a delivery prepares.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EvidenceDocument {
    schema: String,
    /// The manifest digest and the blob digests of the bundle.
    manifest: String,
    blobs: BTreeSet<String>,
    operator: Value,
    /// The blob that was qualified.
    artifact: String,
    architecture: String,
    provider_version: String,
    dtype: Dtype,
    layout: Layout,
    suite: String,
    profile: Profile,
    oracle: Oracle,
    status: Status,
    /// Why the kernel was revoked or its evidence expired.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Dtype {
    F32,
    Bf16,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Layout {
    Contiguous,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    name: String,
    version: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Oracle {
    provider: String,
    version: String,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Qualified,
    Rejected,
    Revoked,
    Expired,
}

/// Parses the evidence of a test bench, for
/// [`super::KernelDeliveryRequest::evidence`]. The document is not signed: a
/// host reads it from where its operator put it, and the operator answers for
/// the bench, as for the trust store.
pub fn parse_qualification_evidence(
    text: &str,
) -> Result<KernelQualificationEvidence, KernelDocumentError> {
    let document: EvidenceDocument =
        untrusted_document(text, KERNEL_QUALIFICATION_EVIDENCE_SCHEMA)?;
    let blobs = document
        .blobs
        .iter()
        .map(|blob| digest("blobs", blob))
        .collect::<Result<BTreeSet<_>, _>>()?;
    let artifact = digest("artifact", &document.artifact)?;
    if !blobs.contains(&artifact) {
        return Err(malformed("artifact is not one of the bundle's blobs"));
    }
    let bundle = KernelBundleIdentity::from_digests(digest("manifest", &document.manifest)?, blobs);
    let operator = operator(&document.operator)?;

    let mut identity = QualificationIdentity::new(
        CompiledKernelArtifactId::from_digest(signed_digest_string(&artifact)),
        operator.version(),
        document.suite,
        document.architecture,
        document.provider_version,
    );
    identity.dtype.insert(match document.dtype {
        Dtype::F32 => ComputeDType::Float32,
        Dtype::Bf16 => ComputeDType::BrainFloat16,
    });
    identity.layout.insert(match document.layout {
        Layout::Contiguous => super::LAYOUT,
    });
    let mut record = QualificationRecord::new(
        identity,
        QualificationProfile::new(document.profile.name, document.profile.version),
        CorrectnessOracleIdentity {
            provider: ProviderBinding::new(document.oracle.provider),
            version: document.oracle.version,
        },
    );
    settle(&mut record, document.status, document.reason)?;
    Ok(KernelQualificationEvidence {
        bundle,
        operator,
        record,
    })
}

/// Takes a new record to `status`, through the transitions of a bench.
fn settle(
    record: &mut QualificationRecord,
    status: Status,
    reason: Option<String>,
) -> Result<(), KernelDocumentError> {
    record
        .start_qualifying()
        .and_then(|()| match (status, reason) {
            (Status::Qualified, None) => Ok(Ok(record.mark_qualified(None)?)),
            (Status::Rejected, None) => Ok(Ok(record.reject()?)),
            (Status::Revoked, Some(reason)) => {
                record.mark_qualified(None)?;
                Ok(Ok(record.revoke(reason)?))
            }
            (Status::Expired, Some(reason)) => {
                record.mark_qualified(None)?;
                Ok(Ok(record.expire(reason)?))
            }
            _ => Ok(Err(malformed(
                "a revoked or expired status has a reason, and no other has one",
            ))),
        })
        .map_err(|error| malformed(error.to_string()))?
}

/// The JSON document of `evidence`, which [`parse_qualification_evidence`]
/// reads. It refuses evidence that the document cannot say, such as evidence
/// limited to some shapes, rather than leave that out.
pub fn qualification_evidence_document(
    evidence: &KernelQualificationEvidence,
) -> Result<String, KernelDocumentError> {
    let record = &evidence.record;
    let identity = &record.identity;
    let status = match record.status() {
        QualificationStatus::Qualified => Status::Qualified,
        QualificationStatus::Rejected => Status::Rejected,
        QualificationStatus::Revoked => Status::Revoked,
        QualificationStatus::Expired => Status::Expired,
        QualificationStatus::Unqualified
        | QualificationStatus::Qualifying
        | QualificationStatus::QualifiedWithLimitations => return Err(unwritable()),
    };
    let dtype = if identity.dtype.contains(&ComputeDType::BrainFloat16) {
        Dtype::Bf16
    } else {
        Dtype::F32
    };
    let text = to_json(&EvidenceDocument {
        schema: KERNEL_QUALIFICATION_EVIDENCE_SCHEMA.into(),
        manifest: signed_digest_string(evidence.bundle.manifest_digest()),
        blobs: evidence
            .bundle
            .blob_digests()
            .map(signed_digest_string)
            .collect(),
        operator: operator_value(&evidence.operator),
        artifact: identity.compiled_artifact.digest().into(),
        architecture: identity.target_architecture.clone(),
        provider_version: identity.provider_version.clone(),
        dtype,
        layout: Layout::Contiguous,
        suite: identity.qualification_suite_version.clone(),
        profile: Profile {
            name: record.profile.name.clone(),
            version: record.profile.version,
        },
        oracle: Oracle {
            provider: record.oracle.provider.as_str().into(),
            version: record.oracle.version.clone(),
        },
        status,
        reason: record.revocation_reason.clone(),
    });
    // Whatever the document has no field for is found here.
    if parse_qualification_evidence(&text).as_ref() == Ok(evidence) {
        Ok(text)
    } else {
        Err(unwritable())
    }
}

fn unwritable() -> KernelDocumentError {
    malformed("the evidence says more than its document can, or is not settled")
}

#[cfg(test)]
mod tests;
