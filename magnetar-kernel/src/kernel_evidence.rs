//! Kernel Evidence Document (`publish-accelerator-packages` task 1.2,
//! design D2; spec `accelerator-package-publication`'s "Evidence Bound To
//! The Artifact").
//!
//! An evidence document records, for one kernel bundle:
//!
//! - the bundle's manifest digest and blob digest ([`KernelBlobDigest`]);
//! - a **descriptive** target (Device, driver, Provider revision) --
//!   [`EvidenceTargetDescription`] carries plain strings, exactly like
//!   [`crate::kernel_artifact_manifest::KernelEvidenceReference`]'s `device_context` /
//!   `provider_context`:
//!   descriptive only, never a native handle, and with **no comparison
//!   semantics** attached;
//! - the qualification profile ([`QualificationProfile`], in its existing
//!   `name@version` [`QualificationProfile::stable_key`] form), its result
//!   ([`KernelEvidenceStatus`], parsed with the manifest's own status
//!   vocabulary via [`parse_evidence_status`]) and the oracle identity
//!   ([`CorrectnessOracleIdentity`]);
//! - optionally a benchmark workload profile ([`BenchmarkProfile`]) and its
//!   measurements ([`BenchmarkMetrics`]).
//!
//! The document is published under [`KERNEL_EVIDENCE_MEDIA_TYPE`] as an OCI
//! referrer of the bundle it describes; the referrer manifest construction
//! itself lives in `tools/release-publish` (PR #449), not here.
//!
//! **What this module deliberately does not do** -- task 1.2 stays only
//! partially implemented (see the dated notes in
//! `openspec/changes/publish-accelerator-packages/tasks.md`):
//!
//! - **no revalidation against the local target**: the canonical
//!   driver/Device comparison keys and the Runtime consumer are not defined
//!   yet, so this module defines no target comparison whatsoever;
//! - no Runtime wiring, no publication, and no trust, qualification or
//!   selection decision: parsing and structural validation only. A parsed
//!   document grants nothing, exactly like an accelerator package envelope
//!   ([`crate::accelerator_package`]).
//!
//! Parsing mirrors [`crate::accelerator_package`]'s order: size limit, then
//! the duplicate-key and nesting scan, then the JSON value, then the
//! fields -- every limit fails with a structured error rather than an
//! unbounded allocation.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value};

use crate::ProviderBinding;
use crate::compiled_graph::{
    CompiledGraphError, digest_of, known_fields, object_of, required, string_of, u32_of,
};
use crate::kernel_artifact_manifest::{
    KernelBlobDigest, KernelEvidenceStatus, KernelManifestError, KernelManifestLimits,
    parse_evidence_status, scan_manifest_structure,
};
use crate::kernel_benchmark::{BenchmarkMetrics, BenchmarkProfile};
use crate::kernel_qualification::{CorrectnessOracleIdentity, QualificationProfile};

/// The schema identifier of an evidence document, following the
/// `namespace:name@version` pattern of `magnetar:accelerator-package@1`
/// ([`crate::accelerator_package::ACCELERATOR_PACKAGE_SCHEMA`]).
pub const KERNEL_EVIDENCE_SCHEMA: &str = "magnetar:kernel-evidence@1";

/// The OCI media type an evidence document is published under, per
/// `publish-accelerator-packages`'s `component-artifact-distribution` spec.
/// Must stay in sync with `tools/release-publish`'s
/// `KERNEL_EVIDENCE_MEDIA_TYPE_V1` (PR #449); mirroring this crate's own
/// [`crate::kernel_artifact_manifest::KERNEL_MANIFEST_MEDIA_TYPE`] pattern.
pub const KERNEL_EVIDENCE_MEDIA_TYPE: &str = "application/vnd.magnetar.kernel-evidence.v1+json";

/// The descriptive target an evidence document was produced on.
///
/// Plain strings only, mirroring
/// [`crate::kernel_artifact_manifest::KernelEvidenceReference`]'s
/// `device_context` / `provider_context`: **descriptive only, never a
/// native Device or Provider handle, and never a qualification decision**.
/// No canonical driver/Device comparison key is defined yet, so this type
/// deliberately carries no comparison method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceTargetDescription {
    pub device: String,
    pub driver: String,
    pub provider_revision: String,
}

/// The optional benchmark block of an evidence document: the workload
/// profile and its measurements, reusing the benchmark domain's own types.
/// Freshness ([`crate::kernel_benchmark::BenchmarkFreshness`]) is a Runtime-side
/// evaluation and is
/// deliberately not part of the published document in this slice.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceBenchmark {
    pub profile: BenchmarkProfile,
    pub metrics: BenchmarkMetrics,
}

/// A parsed kernel evidence document (design D2). Recording one grants
/// nothing: trust, qualification currency and selection stay with their own
/// authorities.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelEvidenceDocument {
    /// The digest of the kernel bundle manifest this evidence describes.
    pub bundle_manifest_digest: KernelBlobDigest,
    /// The digest of the bundle blob this evidence describes.
    pub blob_digest: KernelBlobDigest,
    /// Descriptive target only -- see [`EvidenceTargetDescription`].
    pub target: EvidenceTargetDescription,
    /// The qualification profile the result was produced under.
    pub profile: QualificationProfile,
    /// The evidence lifecycle result, in the manifest's own status
    /// vocabulary.
    pub result: KernelEvidenceStatus,
    /// The correctness oracle the result was measured against.
    pub oracle: CorrectnessOracleIdentity,
    /// Optional benchmark workload profile and measurements.
    pub benchmark: Option<EvidenceBenchmark>,
}

/// Why an evidence document is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelEvidenceError {
    /// Size, nesting, duplicate-key, JSON or status-vocabulary failures,
    /// from the manifest family's own parsers.
    Manifest(KernelManifestError),
    SchemaUnsupported {
        schema: String,
    },
    Malformed {
        field: String,
        reason: String,
    },
    UnknownField {
        field: String,
    },
    /// Field-shape failures from the shared `compiled_graph` helpers.
    Compiled(CompiledGraphError),
}

impl fmt::Display for KernelEvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest(error) => write!(f, "{error}"),
            Self::SchemaUnsupported { schema } => {
                write!(f, "unsupported evidence schema '{schema}'")
            }
            Self::Malformed { field, reason } => write!(f, "{field}: {reason}"),
            Self::UnknownField { field } => write!(f, "unknown field '{field}'"),
            Self::Compiled(error) => write!(f, "{error:?}"),
        }
    }
}

impl KernelEvidenceDocument {
    /// Parses untrusted evidence document JSON. The order is the one of
    /// manifest v1 and of [`crate::accelerator_package`]: size limit, then
    /// the duplicate-key and nesting scan, then the JSON value, then the
    /// fields. Nothing is resolved, compared or decided here.
    pub fn parse(text: &str, limits: &KernelManifestLimits) -> Result<Self, KernelEvidenceError> {
        if text.len() > limits.max_manifest_bytes {
            return Err(KernelEvidenceError::Manifest(
                KernelManifestError::TooLarge {
                    limit: limits.max_manifest_bytes,
                    actual: text.len(),
                },
            ));
        }
        scan_manifest_structure(text, limits).map_err(KernelEvidenceError::Manifest)?;
        let value: Value = serde_json::from_str(text).map_err(|error| {
            KernelEvidenceError::Manifest(KernelManifestError::InvalidJson {
                reason: error.to_string(),
            })
        })?;
        let root = object(&value, "evidence")?;
        let schema = string(root, "schema", "evidence")?;
        if schema != KERNEL_EVIDENCE_SCHEMA {
            return Err(KernelEvidenceError::SchemaUnsupported {
                schema: schema.into(),
            });
        }
        known_fields(
            root,
            "evidence",
            &[
                "schema",
                "bundle_manifest_digest",
                "blob_digest",
                "target",
                "profile",
                "result",
                "oracle",
                "benchmark",
            ],
        )
        .map_err(map_field_error)?;

        let bundle_manifest_digest = digest_of(
            required_field(root, "bundle_manifest_digest", "evidence")?,
            "evidence.bundle_manifest_digest",
        )
        .map_err(KernelEvidenceError::Compiled)?;
        let blob_digest = digest_of(
            required_field(root, "blob_digest", "evidence")?,
            "evidence.blob_digest",
        )
        .map_err(KernelEvidenceError::Compiled)?;

        let target_value = required_field(root, "target", "evidence")?;
        let target_object = object(target_value, "evidence.target")?;
        known_fields(
            target_object,
            "evidence.target",
            &["device", "driver", "provider_revision"],
        )
        .map_err(map_field_error)?;
        let target = EvidenceTargetDescription {
            device: non_empty(
                string(target_object, "device", "evidence.target")?,
                "evidence.target.device",
            )?
            .to_string(),
            driver: non_empty(
                string(target_object, "driver", "evidence.target")?,
                "evidence.target.driver",
            )?
            .to_string(),
            provider_revision: non_empty(
                string(target_object, "provider_revision", "evidence.target")?,
                "evidence.target.provider_revision",
            )?
            .to_string(),
        };

        let profile = parse_profile(string(root, "profile", "evidence")?)?;

        let result = parse_evidence_status(string(root, "result", "evidence")?)
            .map_err(KernelEvidenceError::Manifest)?;

        let oracle_value = required_field(root, "oracle", "evidence")?;
        let oracle_object = object(oracle_value, "evidence.oracle")?;
        known_fields(oracle_object, "evidence.oracle", &["provider", "version"])
            .map_err(map_field_error)?;
        let oracle = CorrectnessOracleIdentity {
            provider: ProviderBinding::new(non_empty(
                string(oracle_object, "provider", "evidence.oracle")?,
                "evidence.oracle.provider",
            )?),
            version: non_empty(
                string(oracle_object, "version", "evidence.oracle")?,
                "evidence.oracle.version",
            )?
            .to_string(),
        };

        let benchmark = match root.get("benchmark") {
            None => None,
            Some(value) => Some(parse_benchmark(value, limits)?),
        };

        let document = Self {
            bundle_manifest_digest,
            blob_digest,
            target,
            profile,
            result,
            oracle,
            benchmark,
        };
        document.validate()?;
        Ok(document)
    }

    /// Re-checks a document's own consistency, so a hand-constructed
    /// [`KernelEvidenceDocument`] (not parsed) is held to the same rules as
    /// a parsed one -- mirroring
    /// [`crate::kernel_artifact_manifest::KernelEvidenceReference::validate`].
    pub fn validate(&self) -> Result<(), KernelEvidenceError> {
        if !self.bundle_manifest_digest.is_well_formed() {
            return Err(malformed(
                "bundle_manifest_digest",
                "is not a well-formed sha256 digest",
            ));
        }
        if !self.blob_digest.is_well_formed() {
            return Err(malformed(
                "blob_digest",
                "is not a well-formed sha256 digest",
            ));
        }
        non_empty(&self.target.device, "target.device")?;
        non_empty(&self.target.driver, "target.driver")?;
        non_empty(&self.target.provider_revision, "target.provider_revision")?;
        non_empty(&self.profile.name, "profile.name")?;
        non_empty(self.oracle.provider.as_str(), "oracle.provider")?;
        non_empty(&self.oracle.version, "oracle.version")?;
        Ok(())
    }
}

/// Parses a qualification profile in its existing `name@version`
/// [`QualificationProfile::stable_key`] form, mirroring
/// `KernelManifestSchemaVersion::parse`'s `namespace@version` splitting.
fn parse_profile(text: &str) -> Result<QualificationProfile, KernelEvidenceError> {
    let (name, version) = text
        .split_once('@')
        .ok_or_else(|| malformed("evidence.profile", "expected 'name@version'"))?;
    let version: u32 = version
        .parse()
        .map_err(|_| malformed("evidence.profile", "expected a numeric version after '@'"))?;
    non_empty(name, "evidence.profile")?;
    Ok(QualificationProfile::new(name, version))
}

fn parse_benchmark(
    value: &Value,
    limits: &KernelManifestLimits,
) -> Result<EvidenceBenchmark, KernelEvidenceError> {
    let object = object(value, "evidence.benchmark")?;
    known_fields(object, "evidence.benchmark", &["profile", "metrics"]).map_err(map_field_error)?;
    let profile =
        parse_benchmark_profile(required_field(object, "profile", "evidence.benchmark")?)?;
    let metrics = parse_benchmark_metrics(
        required_field(object, "metrics", "evidence.benchmark")?,
        limits,
    )?;
    Ok(EvidenceBenchmark { profile, metrics })
}

fn parse_benchmark_profile(value: &Value) -> Result<BenchmarkProfile, KernelEvidenceError> {
    let object = object(value, "evidence.benchmark.profile")?;
    known_fields(
        object,
        "evidence.benchmark.profile",
        &[
            "target_device",
            "hardware_architecture",
            "provider_version",
            "driver_runtime_version",
            "input_shapes",
            "dtype_layout",
            "batch_size",
            "sequence_length",
            "warmup_count",
            "measurement_count",
            "synchronization_policy",
            "benchmark_version",
        ],
    )
    .map_err(map_field_error)?;
    let parent = "evidence.benchmark.profile";
    Ok(BenchmarkProfile {
        target_device: string(object, "target_device", parent)?.to_string(),
        hardware_architecture: string(object, "hardware_architecture", parent)?.to_string(),
        provider_version: string(object, "provider_version", parent)?.to_string(),
        driver_runtime_version: optional_string(object, "driver_runtime_version", parent)?,
        input_shapes: string(object, "input_shapes", parent)?.to_string(),
        dtype_layout: string(object, "dtype_layout", parent)?.to_string(),
        batch_size: optional_u64(object, "batch_size", parent)?,
        sequence_length: optional_u64(object, "sequence_length", parent)?,
        warmup_count: u32_of(object, "warmup_count", parent)
            .map_err(KernelEvidenceError::Compiled)?,
        measurement_count: u32_of(object, "measurement_count", parent)
            .map_err(KernelEvidenceError::Compiled)?,
        synchronization_policy: string(object, "synchronization_policy", parent)?.to_string(),
        benchmark_version: string(object, "benchmark_version", parent)?.to_string(),
    })
}

fn parse_benchmark_metrics(
    value: &Value,
    limits: &KernelManifestLimits,
) -> Result<BenchmarkMetrics, KernelEvidenceError> {
    let metrics = object(value, "evidence.benchmark.metrics")?;
    known_fields(
        metrics,
        "evidence.benchmark.metrics",
        &[
            "latency_millis",
            "throughput_per_second",
            "launch_overhead_millis",
            "memory_bandwidth_gb_per_second",
            "workspace_bytes",
            "tail_latency_p99_millis",
            "extra",
        ],
    )
    .map_err(map_field_error)?;
    let parent = "evidence.benchmark.metrics";
    let mut extra = BTreeMap::new();
    if let Some(extra_value) = metrics.get("extra") {
        let extra_object = object(extra_value, "evidence.benchmark.metrics.extra")?;
        if extra_object.len() > limits.max_extensions {
            return Err(KernelEvidenceError::Manifest(
                KernelManifestError::LimitExceeded {
                    limit: "evidence-metric-count".into(),
                },
            ));
        }
        for (name, value) in extra_object {
            let metric = value.as_f64().ok_or_else(|| {
                malformed(
                    format!("evidence.benchmark.metrics.extra.{name}"),
                    "expected a number",
                )
            })?;
            extra.insert(name.clone(), metric);
        }
    }
    Ok(BenchmarkMetrics {
        latency_millis: optional_f64(metrics, "latency_millis", parent)?,
        throughput_per_second: optional_f64(metrics, "throughput_per_second", parent)?,
        launch_overhead_millis: optional_f64(metrics, "launch_overhead_millis", parent)?,
        memory_bandwidth_gb_per_second: optional_f64(
            metrics,
            "memory_bandwidth_gb_per_second",
            parent,
        )?,
        workspace_bytes: optional_u64(metrics, "workspace_bytes", parent)?,
        tail_latency_p99_millis: optional_f64(metrics, "tail_latency_p99_millis", parent)?,
        extra,
    })
}

// ---------------------------------------------------------------------
// Field helpers, mirroring `accelerator_package`'s wrappers over the
// shared `compiled_graph` helpers.
// ---------------------------------------------------------------------

fn malformed(field: impl Into<String>, reason: impl Into<String>) -> KernelEvidenceError {
    KernelEvidenceError::Malformed {
        field: field.into(),
        reason: reason.into(),
    }
}

fn non_empty<'a>(value: &'a str, field: &str) -> Result<&'a str, KernelEvidenceError> {
    if value.trim().is_empty() {
        return Err(malformed(field, "must not be empty"));
    }
    Ok(value)
}

fn object<'a>(
    value: &'a Value,
    field: &str,
) -> Result<&'a Map<String, Value>, KernelEvidenceError> {
    object_of(value, field).map_err(KernelEvidenceError::Compiled)
}

fn string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<&'a str, KernelEvidenceError> {
    string_of(object, key, parent).map_err(KernelEvidenceError::Compiled)
}

fn required_field<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<&'a Value, KernelEvidenceError> {
    required(object, key, parent).map_err(KernelEvidenceError::Compiled)
}

fn optional_string(
    object: &Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<Option<String>, KernelEvidenceError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.to_string()))
            .ok_or_else(|| malformed(format!("{parent}.{key}"), "expected a string")),
    }
}

fn optional_u64(
    object: &Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<Option<u64>, KernelEvidenceError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| malformed(format!("{parent}.{key}"), "expected an unsigned integer")),
    }
}

fn optional_f64(
    object: &Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<Option<f64>, KernelEvidenceError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| malformed(format!("{parent}.{key}"), "expected a number")),
    }
}

/// `known_fields` reports unknown keys as a [`CompiledGraphError`]; this maps
/// them to the evidence document's own error, mirroring
/// `accelerator_package`'s `map_field_error`.
fn map_field_error(error: CompiledGraphError) -> KernelEvidenceError {
    match error {
        CompiledGraphError::UnknownField { field } => KernelEvidenceError::UnknownField { field },
        other => KernelEvidenceError::Compiled(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_qualification::QualificationProfile;

    fn hex(character: char) -> String {
        character.to_string().repeat(64)
    }

    fn nominal_value() -> Value {
        serde_json::json!({
            "schema": KERNEL_EVIDENCE_SCHEMA,
            "bundle_manifest_digest": format!("sha256:{}", hex('a')),
            "blob_digest": format!("sha256:{}", hex('b')),
            "target": {
                "device": "gpu-0",
                "driver": "cuda-12.4",
                "provider_revision": "cuda-provider-1.3.0"
            },
            "profile": "baseline-correctness@1",
            "result": "passed",
            "oracle": { "provider": "reference-cpu", "version": "1.0.0" },
            "benchmark": {
                "profile": {
                    "target_device": "gpu-0",
                    "hardware_architecture": "sm_90",
                    "provider_version": "1.3.0",
                    "driver_runtime_version": "12.4",
                    "input_shapes": "decode-256",
                    "dtype_layout": "f16-row-major",
                    "batch_size": 1,
                    "sequence_length": 256,
                    "warmup_count": 10,
                    "measurement_count": 100,
                    "synchronization_policy": "device-wide",
                    "benchmark_version": "1"
                },
                "metrics": {
                    "latency_millis": 1.5,
                    "throughput_per_second": 667.0,
                    "workspace_bytes": 1024,
                    "extra": { "tokens_per_second": 667.0 }
                }
            }
        })
    }

    fn nominal_text() -> String {
        nominal_value().to_string()
    }

    fn default_limits() -> KernelManifestLimits {
        KernelManifestLimits::default()
    }

    fn parse_value(value: &Value) -> Result<KernelEvidenceDocument, KernelEvidenceError> {
        KernelEvidenceDocument::parse(&value.to_string(), &default_limits())
    }

    #[test]
    fn parses_a_nominal_evidence_document() {
        let document = KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
        assert_eq!(
            document.bundle_manifest_digest,
            KernelBlobDigest::sha256(hex('a'))
        );
        assert_eq!(document.blob_digest, KernelBlobDigest::sha256(hex('b')));
        assert_eq!(document.target.device, "gpu-0");
        assert_eq!(document.target.driver, "cuda-12.4");
        assert_eq!(document.target.provider_revision, "cuda-provider-1.3.0");
        assert_eq!(
            document.profile,
            QualificationProfile::baseline_correctness()
        );
        assert_eq!(document.result, KernelEvidenceStatus::Passed);
        assert_eq!(document.oracle.provider.as_str(), "reference-cpu");
        assert_eq!(document.oracle.version, "1.0.0");
        let benchmark = document.benchmark.expect("benchmark present");
        assert_eq!(benchmark.profile.hardware_architecture, "sm_90");
        assert_eq!(benchmark.profile.warmup_count, 10);
        assert_eq!(benchmark.profile.measurement_count, 100);
        assert_eq!(benchmark.metrics.latency_millis, Some(1.5));
        assert_eq!(benchmark.metrics.workspace_bytes, Some(1024));
        assert_eq!(
            benchmark.metrics.extra.get("tokens_per_second"),
            Some(&667.0)
        );
    }

    #[test]
    fn parses_an_evidence_document_without_a_benchmark() {
        let mut value = nominal_value();
        value.as_object_mut().unwrap().remove("benchmark");
        let document = parse_value(&value).unwrap();
        assert!(document.benchmark.is_none());
        // Optional benchmark profile fields may be null or absent.
        let mut value = nominal_value();
        {
            let profile = value
                .pointer_mut("/benchmark/profile")
                .and_then(Value::as_object_mut)
                .unwrap();
            profile.insert("driver_runtime_version".into(), Value::Null);
            profile.remove("batch_size");
        }
        let document = parse_value(&value).unwrap();
        let benchmark = document.benchmark.expect("benchmark present");
        assert_eq!(benchmark.profile.driver_runtime_version, None);
        assert_eq!(benchmark.profile.batch_size, None);
    }

    #[test]
    fn rejects_evidence_documents_with_missing_required_fields() {
        for field in [
            "bundle_manifest_digest",
            "blob_digest",
            "target",
            "profile",
            "result",
            "oracle",
        ] {
            let mut value = nominal_value();
            value.as_object_mut().unwrap().remove(field);
            assert!(
                parse_value(&value).is_err(),
                "missing '{field}' must be refused"
            );
        }
        // Nested required fields too.
        let mut value = nominal_value();
        value
            .pointer_mut("/target")
            .and_then(Value::as_object_mut)
            .unwrap()
            .remove("driver");
        assert!(parse_value(&value).is_err());
        let mut value = nominal_value();
        value
            .pointer_mut("/oracle")
            .and_then(Value::as_object_mut)
            .unwrap()
            .remove("version");
        assert!(parse_value(&value).is_err());
    }

    #[test]
    fn rejects_malformed_evidence_digests() {
        for bad in [
            "not-a-digest".to_string(),
            "sha256:xyz".to_string(),
            format!("md5:{}", hex('a')),
            format!("sha256:{}", "a".repeat(63)),
        ] {
            let mut value = nominal_value();
            value
                .as_object_mut()
                .unwrap()
                .insert("blob_digest".into(), Value::String(bad.clone()));
            assert!(
                parse_value(&value).is_err(),
                "digest '{bad}' must be refused"
            );
        }
        // A non-string digest is refused as well.
        let mut value = nominal_value();
        value
            .as_object_mut()
            .unwrap()
            .insert("blob_digest".into(), Value::from(42));
        assert!(parse_value(&value).is_err());
        // And validate() holds hand-constructed documents to the same rule.
        let mut document =
            KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
        document.blob_digest = KernelBlobDigest::sha256("xyz");
        assert!(document.validate().is_err());
    }

    #[test]
    fn rejects_evidence_documents_exceeding_limits() {
        // Size limit, before any parsing.
        let tiny = KernelManifestLimits {
            max_manifest_bytes: 32,
            ..KernelManifestLimits::default()
        };
        assert!(matches!(
            KernelEvidenceDocument::parse(&nominal_text(), &tiny),
            Err(KernelEvidenceError::Manifest(
                KernelManifestError::TooLarge { .. }
            ))
        ));
        // Duplicate keys, caught by the structural scan.
        let duplicated = format!(
            "{{\"schema\":\"{KERNEL_EVIDENCE_SCHEMA}\",\"schema\":\"{KERNEL_EVIDENCE_SCHEMA}\"}}"
        );
        assert!(matches!(
            KernelEvidenceDocument::parse(&duplicated, &default_limits()),
            Err(KernelEvidenceError::Manifest(
                KernelManifestError::DuplicateKey { .. }
            ))
        ));
        // Nesting depth.
        let shallow = KernelManifestLimits {
            max_nesting_depth: 2,
            ..KernelManifestLimits::default()
        };
        assert!(KernelEvidenceDocument::parse("[[[[[1]]]]]", &shallow).is_err());
        // Benchmark extra-metric count.
        let few = KernelManifestLimits {
            max_extensions: 1,
            ..KernelManifestLimits::default()
        };
        let mut value = nominal_value();
        value
            .pointer_mut("/benchmark/metrics/extra")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert("second_metric".into(), Value::from(1.0));
        assert!(matches!(
            KernelEvidenceDocument::parse(&value.to_string(), &few),
            Err(KernelEvidenceError::Manifest(
                KernelManifestError::LimitExceeded { .. }
            ))
        ));
    }

    #[test]
    fn rejects_an_invalid_evidence_oracle() {
        for (provider, version) in [("", "1.0.0"), ("reference-cpu", ""), ("  ", "1.0.0")] {
            let mut value = nominal_value();
            {
                let oracle = value
                    .pointer_mut("/oracle")
                    .and_then(Value::as_object_mut)
                    .unwrap();
                oracle.insert("provider".into(), Value::String(provider.into()));
                oracle.insert("version".into(), Value::String(version.into()));
            }
            assert!(
                parse_value(&value).is_err(),
                "oracle provider '{provider}' version '{version}' must be refused"
            );
        }
        // A non-object oracle is refused.
        let mut value = nominal_value();
        value
            .as_object_mut()
            .unwrap()
            .insert("oracle".into(), Value::String("reference-cpu".into()));
        assert!(parse_value(&value).is_err());
        // And validate() re-checks hand-constructed documents.
        let mut document =
            KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
        document.oracle.version = String::new();
        assert!(document.validate().is_err());
    }

    #[test]
    fn rejects_unknown_evidence_schema_fields_statuses_and_profiles() {
        // Unknown schema version.
        let mut value = nominal_value();
        value.as_object_mut().unwrap().insert(
            "schema".into(),
            Value::String("magnetar:kernel-evidence@2".into()),
        );
        assert!(matches!(
            parse_value(&value),
            Err(KernelEvidenceError::SchemaUnsupported { .. })
        ));
        // Unknown top-level field.
        let mut value = nominal_value();
        value
            .as_object_mut()
            .unwrap()
            .insert("surprise".into(), Value::from(1));
        assert!(matches!(
            parse_value(&value),
            Err(KernelEvidenceError::UnknownField { .. })
        ));
        // Unknown result status: the manifest's own vocabulary is the authority.
        let mut value = nominal_value();
        value
            .as_object_mut()
            .unwrap()
            .insert("result".into(), Value::String("green".into()));
        assert!(matches!(
            parse_value(&value),
            Err(KernelEvidenceError::Manifest(
                KernelManifestError::EvidenceReferenceInvalid { .. }
            ))
        ));
        // Malformed profiles.
        for bad in ["baseline-correctness", "baseline-correctness@abc", "@1"] {
            let mut value = nominal_value();
            value
                .as_object_mut()
                .unwrap()
                .insert("profile".into(), Value::String(bad.into()));
            assert!(
                parse_value(&value).is_err(),
                "profile '{bad}' must be refused"
            );
        }
        // Empty descriptive target fields.
        let mut value = nominal_value();
        value
            .pointer_mut("/target")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert("device".into(), Value::String("  ".into()));
        assert!(parse_value(&value).is_err());
    }

    #[test]
    fn validate_accepts_a_well_formed_hand_constructed_evidence_document() {
        let document = KernelEvidenceDocument {
            bundle_manifest_digest: KernelBlobDigest::sha256(hex('a')),
            blob_digest: KernelBlobDigest::sha256(hex('b')),
            target: EvidenceTargetDescription {
                device: "cpu-0".into(),
                driver: "none".into(),
                provider_revision: "reference-cpu-1.0.0".into(),
            },
            profile: QualificationProfile::strict_correctness(),
            result: KernelEvidenceStatus::Passed,
            oracle: CorrectnessOracleIdentity {
                provider: ProviderBinding::new("reference-cpu"),
                version: "1.0.0".into(),
            },
            benchmark: None,
        };
        assert!(document.validate().is_ok());
    }
}
