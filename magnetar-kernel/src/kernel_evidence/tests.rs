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
    let mut document = KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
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
    let mut document = KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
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

fn document_with_metrics(mutate: impl FnOnce(&mut BenchmarkMetrics)) -> KernelEvidenceDocument {
    let mut document = KernelEvidenceDocument::parse(&nominal_text(), &default_limits()).unwrap();
    mutate(&mut document.benchmark.as_mut().unwrap().metrics);
    document
}

#[test]
fn validate_rejects_non_finite_optional_evidence_metrics() {
    // Codex review P2 (PR #452): validate() must not ignore the benchmark
    // block of a hand-constructed document. JSON parsing cannot produce
    // NaN/infinities (serde_json refuses them), so these are built in
    // memory -- exactly the case validate() exists for. No qualification
    // threshold is invented: only finiteness is checked.
    let cases: [(&str, f64); 6] = [
        ("latency_millis", f64::NAN),
        ("throughput_per_second", f64::INFINITY),
        ("launch_overhead_millis", f64::NEG_INFINITY),
        ("memory_bandwidth_gb_per_second", f64::NAN),
        ("tail_latency_p99_millis", f64::INFINITY),
        ("latency_millis", f64::NEG_INFINITY),
    ];
    for (field, bad) in cases {
        let document = document_with_metrics(|metrics| match field {
            "latency_millis" => metrics.latency_millis = Some(bad),
            "throughput_per_second" => metrics.throughput_per_second = Some(bad),
            "launch_overhead_millis" => metrics.launch_overhead_millis = Some(bad),
            "memory_bandwidth_gb_per_second" => metrics.memory_bandwidth_gb_per_second = Some(bad),
            "tail_latency_p99_millis" => metrics.tail_latency_p99_millis = Some(bad),
            _ => unreachable!("unknown field {field}"),
        });
        match document.validate() {
            Err(KernelEvidenceError::Malformed { field: name, .. }) => {
                assert_eq!(name, format!("benchmark.metrics.{field}"));
            }
            other => panic!("expected Malformed for {field}={bad:?}, got {other:?}"),
        }
    }
}

#[test]
fn validate_rejects_non_finite_evidence_extra_metrics() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let document = document_with_metrics(|metrics| {
            metrics.extra.insert("bad_metric".into(), bad);
        });
        match document.validate() {
            Err(KernelEvidenceError::Malformed { field, .. }) => {
                assert_eq!(field, "benchmark.metrics.extra.bad_metric");
            }
            other => panic!("expected Malformed for extra={bad:?}, got {other:?}"),
        }
    }
}

#[test]
fn validate_accepts_finite_evidence_metrics() {
    // No qualification threshold is invented: any finite value passes,
    // including zero and negative ones.
    let document = document_with_metrics(|metrics| {
        metrics.latency_millis = Some(0.0);
        metrics.throughput_per_second = Some(-1.5);
        metrics.extra.insert("zero".into(), 0.0);
    });
    assert!(document.validate().is_ok());
}
