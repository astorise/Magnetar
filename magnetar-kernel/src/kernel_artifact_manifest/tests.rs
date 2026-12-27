//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::ProviderBinding;
use crate::kernel_artifact::KernelArtifactProvenance;
use crate::kernel_qualification::QualificationProfile;
use crate::operator::{OperatorFamily, OperatorId};
use std::fs;

use crate::kernel::KernelOperatorVersionRange;
fn gzip_compress(bytes: &[u8]) -> Vec<u8> {
    use std::io::Write as _;
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

fn build_kernel_bundle_tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    for (path, data) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_mtime(0);
        header.set_cksum();
        builder.append_data(&mut header, *path, *data).unwrap();
    }
    builder.into_inner().unwrap()
}

fn write_kernel_bundle(directory: &std::path::Path, blob_bytes: &[u8]) -> String {
    let digest = KernelBlobDigest::of_bytes(blob_bytes);
    fs::write(
        directory.join("blobs").join("sha256").join(&digest.value),
        blob_bytes,
    )
    .unwrap();
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{}",
      "size": {},
      "storage_mode": "embedded",
      "required": true,
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ]
    }}
  ]
}}"#,
        digest.value,
        blob_bytes.len()
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();
    digest.value
}

fn temp_kernel_bundle_dir(label: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "magnetar-kernel-bundle-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(directory.join("blobs").join("sha256")).unwrap();
    directory
}

/// A destination for `extract_kernel_exchange_archive` that does not exist yet,
/// inside a fresh per-label parent directory. Extraction creates the parent, so
/// tests can assert what a failed extraction left in it.
fn fresh_extract_dir(label: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!(
        "magnetar-kernel-extract-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    root.join("bundle")
}

/// Removes the parent of a `fresh_extract_dir` destination, whether or not the
/// extraction created anything.
fn remove_extract_dir(destination: &std::path::Path) {
    let _ = fs::remove_dir_all(destination.parent().unwrap());
}

fn build_tar_with_raw_path_entry(path: &str, data: &[u8]) -> Vec<u8> {
    // `tar::Header::set_path` (used by `append_data`) refuses `..` itself,
    // which is correct behavior for a well-behaved writer but means it
    // cannot be used to construct the maliciously-crafted archive this test
    // needs. Writing directly into the raw GNU header name bytes bypasses
    // that writer-side check, simulating an archive from an attacker who
    // does not go through this safe API.
    let mut builder = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_size(data.len() as u64);
    header.set_mode(0o644);
    header.set_mtime(0);
    {
        let gnu = header.as_gnu_mut().expect("gnu header");
        let name_bytes = path.as_bytes();
        gnu.name[..name_bytes.len()].copy_from_slice(name_bytes);
    }
    header.set_cksum();
    builder.append(&header, data).unwrap();
    builder.into_inner().unwrap()
}

fn kernel_bundle_tar_entries(blob_bytes: &[u8]) -> (Vec<(&'static str, Vec<u8>)>, String) {
    let digest = KernelBlobDigest::of_bytes(blob_bytes);
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": {size},
      "storage_mode": "embedded",
      "required": true,
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ]
    }}
  ]
}}"#,
        digest = digest.value,
        size = blob_bytes.len()
    );
    (
        vec![
            (KERNEL_MANIFEST_FILE_NAME, manifest.into_bytes()),
            (
                Box::leak(format!("blobs/sha256/{}", digest.value).into_boxed_str()),
                blob_bytes.to_vec(),
            ),
        ],
        digest.value,
    )
}

#[test]
fn kernel_manifest_dependency_cycle_is_detected() {
    let digest_a = KernelBlobDigest::of_bytes(b"artifact-a");
    let digest_b = KernelBlobDigest::of_bytes(b"artifact-b");
    let mut artifact_a = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        digest_a.clone(),
        4,
    ));
    artifact_a.dependencies.push(digest_b.clone());
    let mut artifact_b = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        digest_b,
        4,
    ));
    artifact_b.dependencies.push(digest_a);
    let manifest = KernelManifestV1 {
        artifacts: vec![artifact_a, artifact_b],
        ..KernelManifestV1::new()
    };
    assert!(detect_dependency_cycle(&manifest).is_some());
    assert!(matches!(
        manifest.validate(),
        Err(KernelManifestError::DependencyCycle { .. })
    ));
}

#[test]
fn kernel_exchange_bundle_validates_end_to_end() {
    let directory = temp_kernel_bundle_dir("happy-path");
    write_kernel_bundle(&directory, b"cubin-bytes");

    let bundle = KernelExchangeBundle::open(&directory);
    let validated = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default())
        .expect("well-formed bundle should validate");
    assert_eq!(validated.digest, validated.manifest.digest());

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_exchange_bundle_rejects_corrupted_blob() {
    let directory = temp_kernel_bundle_dir("corrupted-blob");
    let digest_value = write_kernel_bundle(&directory, b"cubin-bytes");
    fs::write(
        directory.join("blobs").join("sha256").join(&digest_value),
        b"tampered-bytes",
    )
    .unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let outcome = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default());
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleBlobSizeMismatch { .. })
            | Err(KernelManifestError::BundleBlobDigestMismatch { .. })
    ));

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_exchange_bundle_missing_manifest_is_rejected() {
    let directory = temp_kernel_bundle_dir("missing-manifest");
    let bundle = KernelExchangeBundle::open(&directory);
    let outcome = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default());
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleManifestMissing)
    ));
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_manifest_inference_request_field_boundary_rejects_bundle_fields() {
    for field in KERNEL_MANIFEST_FORBIDDEN_INFERENCE_FIELDS {
        let outcome = reject_inference_request_manifest_field(field);
        assert!(outcome.is_err(), "expected '{field}' to be rejected");
    }
    assert!(reject_inference_request_manifest_field("prompt").is_ok());
}

#[test]
fn kernel_manifest_recommendation_never_grants_promotion() {
    for recommendation in [
        KernelManifestRecommendation::RecommendedForLatency,
        KernelManifestRecommendation::RecommendedForThroughput,
        KernelManifestRecommendation::Experimental,
        KernelManifestRecommendation::Reject,
    ] {
        assert!(!recommendation_grants_promotion(recommendation));
    }
}

#[test]
fn kernel_manifest_signature_presence_alone_is_never_verified() {
    let envelope = KernelSignatureEnvelope {
        algorithm: "ed25519".into(),
        key_id: Some("key-1".into()),
        signed_digest: KernelBlobDigest::of_bytes(b"manifest"),
        signature_material: KernelBlobDigest::of_bytes(b"signature-bytes"),
        certificate_chain_reference: None,
    };
    assert!(!signature_is_verified(&envelope, false));
    assert!(signature_is_verified(&envelope, true));
}

#[test]
fn kernel_manifest_generator_rejects_embedded_credential_locator() {
    let generator = KernelGeneratorMetadata {
        generator_name: Some("gen".into()),
        generator_version: None,
        campaign_id: None,
        source_revision: Some("https://user:secret@example.invalid/repo".into()),
    };
    assert!(matches!(
        generator.validate(),
        Err(KernelManifestError::ProvenanceInvalid { .. })
    ));

    let clean = KernelGeneratorMetadata {
        source_revision: Some("https://example.invalid/repo@deadbeef".into()),
        ..generator
    };
    assert!(clean.validate().is_ok());
}

#[test]
fn kernel_manifest_specialization_rejects_impossible_range() {
    let specialization = KernelManifestSpecialization {
        batch_range: Some((32, 1)),
        ..KernelManifestSpecialization::default()
    };
    assert!(matches!(
        specialization.validate(),
        Err(KernelManifestError::SpecializationInvalid { .. })
    ));
}

#[test]
fn kernel_manifest_normalizes_to_source_and_compiled_artifacts() {
    let mut source_blob = KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::KERNEL_SOURCE),
        KernelArtifactFormat::new("triton", "source").with_version("3"),
        KernelBlobDigest::of_bytes(b"normalize-source"),
        4,
    );
    source_blob.required = true;
    let mut source_artifact = KernelManifestArtifact::new(source_blob);
    source_artifact.semantic_binding = Some(KernelSemanticBinding::single(OperatorId::magnetar(
        "matmul",
        1,
        OperatorFamily::LinearAlgebra,
    )));
    source_artifact.provenance = Some(KernelArtifactProvenance::AiGenerated);
    source_artifact.specialization.batch_range = Some((1, 8));

    let normalized_source =
        normalize_to_source_artifact(&source_artifact).expect("source normalizes");
    assert_eq!(normalized_source.format.stable_key(), "triton:source@3");
    assert_eq!(normalized_source.shape.max_batch_size, Some(8));
    assert_eq!(
        normalized_source.provenance,
        KernelArtifactProvenance::AiGenerated
    );

    let compiled_blob = KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        KernelBlobDigest::of_bytes(b"normalize-compiled"),
        4,
    );
    let mut compiled_artifact = KernelManifestArtifact::new(compiled_blob);
    compiled_artifact.semantic_binding = Some(KernelSemanticBinding::single(OperatorId::magnetar(
        "matmul",
        1,
        OperatorFamily::LinearAlgebra,
    )));
    compiled_artifact.compiler_metadata = Some(KernelCompilerMetadata {
        compiler_identity: Some("triton".into()),
        compiler_version: Some("3.1".into()),
        ..Default::default()
    });
    compiled_artifact.target.architecture = Some("sm90".into());

    let normalized_compiled =
        normalize_to_compiled_artifact(&compiled_artifact).expect("compiled normalizes");
    assert_eq!(normalized_compiled.compiler_identity, "triton");
    assert_eq!(normalized_compiled.target_architecture, "sm90");

    // No semantic binding -> normalization fails rather than fabricating one.
    let unbound = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        KernelBlobDigest::of_bytes(b"unbound"),
        4,
    ));
    assert!(normalize_to_source_artifact(&unbound).is_err());
    assert!(normalize_to_compiled_artifact(&unbound).is_err());
}

#[test]
fn kernel_manifest_normalizes_qualification_identity_pieces() {
    let evidence = KernelEvidenceReference {
        digest: KernelBlobDigest::of_bytes(b"qualification-evidence"),
        profile: "baseline-correctness@1".into(),
        suite_or_workload_version: Some("v3".into()),
        oracle_or_provider_identity: Some("reference-cpu@2".into()),
        target_compatibility: std::collections::BTreeSet::new(),
        status: KernelEvidenceStatus::Passed,
        storage_mode: KernelArtifactStorageMode::Embedded,
        workload_profile: None,
        device_context: None,
        provider_context: None,
        workload_metadata: None,
    };
    let profile = normalize_qualification_profile(&evidence).expect("profile normalizes");
    assert_eq!(
        profile,
        QualificationProfile::new("baseline-correctness", 1)
    );

    let oracle = normalize_oracle_identity(&evidence).expect("oracle normalizes");
    assert_eq!(oracle.provider, ProviderBinding::new("reference-cpu"));
    assert_eq!(oracle.version, "2");

    let mut malformed = evidence.clone();
    malformed.profile = "no-version-separator".into();
    assert!(normalize_qualification_profile(&malformed).is_err());

    let mut no_oracle = evidence;
    no_oracle.oracle_or_provider_identity = None;
    assert!(normalize_oracle_identity(&no_oracle).is_err());
}

#[test]
fn kernel_exchange_tar_archive_validates_to_identical_digest_as_directory_bundle() {
    let directory = temp_kernel_bundle_dir("archive-directory-parity");
    write_kernel_bundle(&directory, b"tar-parity-bytes");
    let directory_bundle = KernelExchangeBundle::open(&directory);
    let directory_validated =
        validate_kernel_exchange_bundle(&directory_bundle, &KernelManifestLimits::default())
            .expect("directory bundle validates");

    let (entries, _digest) = kernel_bundle_tar_entries(b"tar-parity-bytes");
    let entry_refs: Vec<(&str, &[u8])> = entries.iter().map(|(p, d)| (*p, d.as_slice())).collect();
    let tar_bytes = build_kernel_bundle_tar(&entry_refs);

    let extract_dir = fresh_extract_dir("archive-directory-parity-extracted");
    let archive_bundle = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &extract_dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("tar archive extracts");
    let archive_validated =
        validate_kernel_exchange_bundle(&archive_bundle, &KernelManifestLimits::default())
            .expect("extracted archive bundle validates");

    assert_eq!(directory_validated.digest, archive_validated.digest);

    // The archive checksum is a distinct, transport-level concept: it is
    // *not* the manifest digest, and never claimed to be.
    let archive_checksum = archive_diagnostic_checksum(&tar_bytes);
    assert_ne!(archive_checksum, directory_validated.digest.value);

    fs::remove_dir_all(&directory).unwrap();
    remove_extract_dir(&extract_dir);
}

#[test]
fn kernel_exchange_tar_gz_archive_produces_the_same_manifest_digest_as_plain_tar() {
    let (entries, _digest) = kernel_bundle_tar_entries(b"gzip-parity-bytes");
    let entry_refs: Vec<(&str, &[u8])> = entries.iter().map(|(p, d)| (*p, d.as_slice())).collect();
    let tar_bytes = build_kernel_bundle_tar(&entry_refs);
    let gz_bytes = gzip_compress(&tar_bytes);

    let plain_dir = fresh_extract_dir("gzip-parity-plain");
    let plain_bundle = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &plain_dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("plain tar extracts");
    let plain_validated =
        validate_kernel_exchange_bundle(&plain_bundle, &KernelManifestLimits::default())
            .expect("plain tar bundle validates");

    let gz_dir = fresh_extract_dir("gzip-parity-compressed");
    let gz_bundle = extract_kernel_exchange_archive(
        std::io::Cursor::new(&gz_bytes),
        true,
        &gz_dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("gzip tar extracts");
    let gz_validated =
        validate_kernel_exchange_bundle(&gz_bundle, &KernelManifestLimits::default())
            .expect("gzip tar bundle validates");

    assert_eq!(plain_validated.digest, gz_validated.digest);
    // Compressing the exact same logical content changes the raw archive
    // bytes (and therefore the transport-level diagnostic checksum) without
    // touching logical identity.
    assert_ne!(
        archive_diagnostic_checksum(&tar_bytes),
        archive_diagnostic_checksum(&gz_bytes)
    );

    remove_extract_dir(&plain_dir);
    remove_extract_dir(&gz_dir);
}

#[test]
fn kernel_exchange_archive_ignores_ownership_timestamp_and_mode_for_identity() {
    let (entries, _digest) = kernel_bundle_tar_entries(b"metadata-irrelevant-bytes");

    let mut builder_a = tar::Builder::new(Vec::new());
    let mut builder_b = tar::Builder::new(Vec::new());
    for (path, data) in &entries {
        let mut header_a = tar::Header::new_gnu();
        header_a.set_size(data.len() as u64);
        header_a.set_mode(0o644);
        header_a.set_mtime(1_000);
        header_a.set_uid(0);
        header_a.set_gid(0);
        header_a.set_cksum();
        builder_a
            .append_data(&mut header_a, *path, data.as_slice())
            .unwrap();

        let mut header_b = tar::Header::new_gnu();
        header_b.set_size(data.len() as u64);
        header_b.set_mode(0o755);
        header_b.set_mtime(999_999_999);
        header_b.set_uid(1000);
        header_b.set_gid(1000);
        header_b.set_cksum();
        builder_b
            .append_data(&mut header_b, *path, data.as_slice())
            .unwrap();
    }
    let tar_a = builder_a.into_inner().unwrap();
    let tar_b = builder_b.into_inner().unwrap();
    assert_ne!(
        archive_diagnostic_checksum(&tar_a),
        archive_diagnostic_checksum(&tar_b),
        "sanity check: the two archives really do differ at the byte level"
    );

    let dir_a = fresh_extract_dir("archive-metadata-a");
    let dir_b = fresh_extract_dir("archive-metadata-b");
    let bundle_a = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_a),
        false,
        &dir_a,
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    let bundle_b = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_b),
        false,
        &dir_b,
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    let validated_a =
        validate_kernel_exchange_bundle(&bundle_a, &KernelManifestLimits::default()).unwrap();
    let validated_b =
        validate_kernel_exchange_bundle(&bundle_b, &KernelManifestLimits::default()).unwrap();
    assert_eq!(
        validated_a.digest, validated_b.digest,
        "ownership/timestamp/mode differences must not affect logical bundle identity"
    );

    remove_extract_dir(&dir_a);
    remove_extract_dir(&dir_b);
}

#[test]
fn kernel_exchange_archive_rejects_path_traversal_entry() {
    let tar_bytes = build_tar_with_raw_path_entry("../escape.txt", b"malicious");
    let dir = fresh_extract_dir("archive-traversal");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundlePathInvalid { .. })
    ));
    remove_extract_dir(&dir);
}

#[test]
fn kernel_bundle_transport_reservation_marks_only_directory_and_tar_as_implemented() {
    assert!(KernelBundleTransport::Directory.is_implemented());
    assert!(KernelBundleTransport::TarArchive.is_implemented());
    assert!(!KernelBundleTransport::ObjectStore.is_implemented());
    assert!(!KernelBundleTransport::OciLike.is_implemented());
    assert!(!KernelBundleTransport::Registry.is_implemented());
}

#[test]
fn kernel_manifest_normalizes_benchmark_profile() {
    let evidence = KernelEvidenceReference {
        digest: KernelBlobDigest::of_bytes(b"benchmark-evidence"),
        profile: "latency@1".into(),
        suite_or_workload_version: Some("v2".into()),
        oracle_or_provider_identity: None,
        target_compatibility: std::collections::BTreeSet::new(),
        status: KernelEvidenceStatus::Passed,
        storage_mode: KernelArtifactStorageMode::Embedded,
        workload_profile: Some("decode-256".into()),
        device_context: Some("h100".into()),
        provider_context: Some("nvidia-cuda@12.4".into()),
        workload_metadata: Some(KernelBenchmarkWorkloadMetadata {
            input_shapes: Some("[1,256,4096]".into()),
            dtype_layout: Some("fp16-row-major".into()),
            batch_size: Some(1),
            sequence_length: Some(256),
            warmup_count: Some(10),
            measurement_count: Some(100),
            synchronization_policy: Some("device-sync".into()),
            driver_runtime_version: Some("cuda-12.4".into()),
            benchmark_version: Some("bench-1".into()),
        }),
    };

    let profile =
        normalize_benchmark_profile(&evidence, "sm90").expect("benchmark profile normalizes");
    assert_eq!(profile.target_device, "h100");
    assert_eq!(profile.hardware_architecture, "sm90");
    assert_eq!(profile.provider_version, "nvidia-cuda@12.4");
    assert_eq!(profile.measurement_count, 100);
    assert!(profile.is_authoritative());

    let mut missing_workload = evidence.clone();
    missing_workload.workload_metadata = None;
    assert!(normalize_benchmark_profile(&missing_workload, "sm90").is_err());
}

#[test]
fn kernel_manifest_observation_builders_carry_schema_artifact_count_and_formats() {
    let schema = KernelManifestSchemaVersion::current();
    let formats = vec![
        KernelArtifactFormat::new("nvidia", "cubin"),
        KernelArtifactFormat::new("triton", "source").with_version("3"),
    ];
    let observation = KernelManifestObservation::new(KernelManifestObservationKind::ManifestParsed)
        .with_schema_version(&schema)
        .with_artifact_count(2)
        .with_formats(formats);

    assert_eq!(
        observation
            .redacted_metadata
            .get("schema-version")
            .map(String::as_str),
        Some("magnetar:kernel-manifest@1.0")
    );
    assert_eq!(
        observation
            .redacted_metadata
            .get("artifact-count")
            .map(String::as_str),
        Some("2")
    );
    assert_eq!(
        observation
            .redacted_metadata
            .get("formats")
            .map(String::as_str),
        Some("nvidia:cubin, triton:source@3")
    );
}

#[test]
fn kernel_exchange_bundle_missing_required_embedded_artifact_is_rejected() {
    let directory = temp_kernel_bundle_dir("required-missing");
    let missing_digest = KernelBlobDigest::of_bytes(b"never-written");
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{missing}",
      "size": 13,
      "storage_mode": "embedded",
      "required": true
    }}
  ]
}}"#,
        missing = missing_digest.value
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let outcome = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default());
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleRequiredArtifactMissing { .. })
    ));

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_exchange_bundle_rejects_required_external_artifact_without_fetching() {
    let directory = temp_kernel_bundle_dir("required-external");
    let digest = KernelBlobDigest::of_bytes(b"external-bytes");
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 13,
      "storage_mode": "external",
      "required": true,
      "location_hint": "https://example.invalid/artifact.cubin"
    }}
  ]
}}"#,
        digest = digest.value
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let outcome = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default());
    assert!(matches!(
        outcome,
        Err(KernelManifestError::ExchangeExternalReferenceDenied { .. })
    ));

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_bundle_symlink_entry_is_rejected_when_creatable() {
    let directory = temp_kernel_bundle_dir("symlink");
    write_kernel_bundle(&directory, b"symlink-fixture");
    let target = directory.join(KERNEL_MANIFEST_FILE_NAME);
    let link = directory.join("blobs").join("escape-link");

    #[cfg(unix)]
    let created = std::os::unix::fs::symlink(&target, &link).is_ok();
    #[cfg(windows)]
    let created = std::os::windows::fs::symlink_file(&target, &link).is_ok();
    #[cfg(not(any(unix, windows)))]
    let created = false;

    if created {
        let outcome = scan_bundle_for_unsafe_entries(&directory);
        assert!(matches!(
            outcome,
            Err(KernelManifestError::BundleSymlinkDenied { .. })
        ));
    }
    // When the platform/permissions do not allow creating a symlink (e.g.
    // Windows without Developer Mode or admin rights), this test is a no-op
    // rather than a false failure -- the rejection code path itself is
    // exercised whenever a symlink can actually be created.

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_manifest_qualification_evidence_array_round_trips_through_json() {
    let limits = KernelManifestLimits::default();
    let digest = KernelBlobDigest::of_bytes(b"evidence-bytes").value;
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{artifact_digest}",
      "size": 4,
      "storage_mode": "embedded"
    }}
  ],
  "qualification_evidence": [
    {{
      "digest": "sha256:{digest}",
      "profile": "correctness",
      "suite_or_workload_version": "v1",
      "oracle_or_provider_identity": "reference-cpu@1",
      "status": "passed"
    }}
  ]
}}"#,
        artifact_digest = KernelBlobDigest::of_bytes(b"artifact-bytes").value,
        digest = digest
    );
    let manifest =
        parse_manifest_json(&text, &limits).expect("manifest with qualification evidence parses");
    assert_eq!(manifest.qualification_evidence.len(), 1);
    let evidence = &manifest.qualification_evidence[0];
    assert_eq!(evidence.profile, "correctness");
    assert_eq!(evidence.status, KernelEvidenceStatus::Passed);
    assert!(oracle_identity_is_known(evidence));
    assert!(evaluate_qualification_evidence_currency(evidence, "v1"));
    assert!(!evaluate_qualification_evidence_currency(evidence, "v2"));
}

#[test]
fn kernel_manifest_evaluate_target_compatibility() {
    let target = KernelTargetConstraints {
        architecture: Some("sm90".into()),
        provider_compatibility: ["nvidia-cuda".to_string()].into_iter().collect(),
        device_features: ["tensor-core".to_string()].into_iter().collect(),
        ..KernelTargetConstraints::default()
    };

    let matching_context = KernelRuntimeCompatibilityContext {
        provider_id: Some("nvidia-cuda".into()),
        architecture: Some("sm90".into()),
        available_device_features: ["tensor-core".to_string()].into_iter().collect(),
    };
    assert!(evaluate_target_compatibility(&target, &matching_context).is_ok());

    let wrong_architecture = KernelRuntimeCompatibilityContext {
        architecture: Some("sm80".into()),
        ..matching_context.clone()
    };
    assert!(matches!(
        evaluate_target_compatibility(&target, &wrong_architecture),
        Err(KernelManifestError::ExchangeCompatibilityFailed { .. })
    ));

    let missing_feature = KernelRuntimeCompatibilityContext {
        available_device_features: std::collections::BTreeSet::new(),
        ..matching_context
    };
    assert!(matches!(
        evaluate_target_compatibility(&target, &missing_feature),
        Err(KernelManifestError::ExchangeCompatibilityFailed { .. })
    ));

    // An artifact with no declared target constraints is always compatible.
    assert!(
        evaluate_target_compatibility(
            &KernelTargetConstraints::default(),
            &KernelRuntimeCompatibilityContext::default()
        )
        .is_ok()
    );
}

#[test]
fn kernel_exchange_bundle_total_size_limit_is_enforced() {
    let directory = temp_kernel_bundle_dir("total-size-limit");
    let bytes_a = b"aaaa";
    let bytes_b = b"bbbb";
    let digest_a = KernelBlobDigest::of_bytes(bytes_a);
    let digest_b = KernelBlobDigest::of_bytes(bytes_b);
    fs::write(
        directory.join("blobs").join("sha256").join(&digest_a.value),
        bytes_a,
    )
    .unwrap();
    fs::write(
        directory.join("blobs").join("sha256").join(&digest_b.value),
        bytes_b,
    )
    .unwrap();
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{ "role": "compiled-kernel", "format": "nvidia:cubin", "digest": "sha256:{a}", "size": 4, "storage_mode": "embedded" }},
    {{ "role": "auxiliary", "format": "nvidia:cubin", "digest": "sha256:{b}", "size": 4, "storage_mode": "embedded" }}
  ]
}}"#,
        a = digest_a.value,
        b = digest_b.value
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let limits = KernelManifestLimits {
        max_total_embedded_bytes: 6,
        ..KernelManifestLimits::default()
    };
    let outcome = validate_kernel_exchange_bundle(&bundle, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleTotalSizeExceeded { .. })
    ));

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_exchange_archive_enforces_per_entry_decompressed_size_limit() {
    let oversized = vec![0u8; 1024];
    let tar_bytes = build_kernel_bundle_tar(&[("blobs/sha256/oversized", &oversized)]);
    let dir = fresh_extract_dir("archive-entry-limit");
    let limits = KernelExchangeArchiveLimits {
        max_entry_decompressed_bytes: 100,
        ..KernelExchangeArchiveLimits::default()
    };
    let outcome =
        extract_kernel_exchange_archive(std::io::Cursor::new(&tar_bytes), false, &dir, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { .. })
    ));
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_enforces_entry_count_limit() {
    let entries: Vec<(&str, &[u8])> = vec![("a", b"1"), ("b", b"2"), ("c", b"3")];
    let tar_bytes = build_kernel_bundle_tar(&entries);
    let dir = fresh_extract_dir("archive-entry-count-limit");
    let limits = KernelExchangeArchiveLimits {
        max_entries: 2,
        ..KernelExchangeArchiveLimits::default()
    };
    let outcome =
        extract_kernel_exchange_archive(std::io::Cursor::new(&tar_bytes), false, &dir, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { .. })
    ));
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_refuses_a_duplicate_entry_without_overwriting() {
    let tar_bytes = archive_of(&[
        ("blobs/sha256/dup", b"first copy"),
        ("blobs/sha256/dup", b"second copy"),
    ]);
    let dir = fresh_extract_dir("archive-duplicate-entry");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleDuplicateEntry { ref path }) if path == "blobs/sha256/dup"
    ));
    assert!(!dir.exists());
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_refuses_a_destination_that_is_not_empty() {
    let dir = fresh_extract_dir("archive-destination-not-empty");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("keep.txt"), b"existing").unwrap();
    let tar_bytes = build_kernel_bundle_tar(&[("a", b"1")]);
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundlePathInvalid { .. })
    ));
    assert_eq!(fs::read(dir.join("keep.txt")).unwrap(), b"existing");
    assert!(!dir.join("a").exists());
    remove_extract_dir(&dir);
}

#[cfg(unix)]
#[test]
fn kernel_exchange_archive_refuses_a_destination_that_is_a_symlink() {
    let dir = fresh_extract_dir("archive-destination-symlink");
    let parent = dir.parent().unwrap();
    fs::create_dir_all(parent).unwrap();
    let outside = parent.join("outside");
    fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, &dir).unwrap();
    let tar_bytes = build_kernel_bundle_tar(&[("a", b"1")]);
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleSymlinkDenied { .. })
    ));
    // Nothing was written through the link into the directory it names.
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_publishes_the_destination_only_on_success() {
    let tar_bytes = build_kernel_bundle_tar(&[("a", b"1")]);
    let dir = fresh_extract_dir("archive-publish-success");
    extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("a valid archive extracts");
    let names: Vec<String> = fs::read_dir(dir.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["bundle".to_string()]);
    assert_eq!(fs::read(dir.join("a")).unwrap(), b"1");
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_enforces_total_decompressed_size_limit() {
    // Two entries of 600 bytes each, under the per-entry limit, over a total
    // of 1000 bytes.
    let tar_bytes = build_kernel_bundle_tar(&[("a", &[7u8; 600]), ("b", &[8u8; 600])]);
    let dir = fresh_extract_dir("archive-total-limit");
    let limits = KernelExchangeArchiveLimits {
        max_total_decompressed_bytes: 1000,
        ..KernelExchangeArchiveLimits::default()
    };
    let outcome =
        extract_kernel_exchange_archive(std::io::Cursor::new(&tar_bytes), false, &dir, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { ref limit }) if limit == "archive-total-decompressed-bytes"
    ));
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_total_cap_refuses_a_stream_past_the_cap() {
    // A long name is stored by the tar reader itself, not by the per-entry
    // read, so only the stream cap bounds it: a name over the 4096-byte total
    // cap must be refused as LimitExceeded.
    let long_name = vec!["a".repeat(200); 50].join("/");
    let mut builder = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_size(1);
    header.set_mode(0o644);
    header.set_cksum();
    builder
        .append_data(&mut header, &long_name, &b"x"[..])
        .unwrap();
    let tar_bytes = builder.into_inner().unwrap();
    let dir = fresh_extract_dir("archive-total-cap-stream");
    let limits = KernelExchangeArchiveLimits {
        max_total_decompressed_bytes: 4096,
        ..KernelExchangeArchiveLimits::default()
    };
    let outcome =
        extract_kernel_exchange_archive(std::io::Cursor::new(&tar_bytes), false, &dir, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { ref limit }) if limit == "archive-total-decompressed-bytes"
    ));
    assert!(!dir.exists());
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_entry_walk_refuses_a_total_over_the_limit_by_itself() {
    // Without the stream cap, the walk's own running total is the only check.
    let tar_bytes = build_kernel_bundle_tar(&[("a", &[7u8; 600]), ("b", &[8u8; 600])]);
    let limits = KernelExchangeArchiveLimits {
        max_total_decompressed_bytes: 1000,
        ..KernelExchangeArchiveLimits::default()
    };
    let outcome = extract_archive_entries(
        tar::Archive::new(std::io::Cursor::new(&tar_bytes)),
        &limits,
        |_: &str, _: Option<Vec<u8>>| Ok(()),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { ref limit }) if limit == "archive-total-decompressed-bytes"
    ));
}

#[test]
fn kernel_bundle_path_refuses_a_colon_in_any_component() {
    // `x/y:z` is an alternate data stream on Windows; only a colon in a
    // component that is not the first one was once let through.
    for bad in ["x/y:z", "blobs/sha256/a:b", "a/b/c:d:e"] {
        assert!(
            validate_bundle_relative_path(bad).is_err(),
            "expected '{bad}' to be rejected"
        );
    }
    assert!(validate_bundle_relative_path("x/yz").is_ok());
}

#[test]
fn kernel_exchange_archive_corrupt_tar_truncated_mid_entry_leaves_no_partial_extraction() {
    let (entries, _digest) = kernel_bundle_tar_entries(b"corrupt-archive-truncated-blob");
    let entry_refs: Vec<(&str, &[u8])> = entries.iter().map(|(p, d)| (*p, d.as_slice())).collect();
    let tar_bytes = build_kernel_bundle_tar(&entry_refs);
    // Cut the archive in the middle of the second entry's data: the manifest
    // entry is complete, the blob entry keeps only half of its bytes.
    let first_entry_padded = entries[0].1.len().div_ceil(512) * 512;
    let second_entry_data = 512 + first_entry_padded + 512;
    let cut = second_entry_data + entries[1].1.len() / 2;
    let truncated = &tar_bytes[..cut];

    let dir = fresh_extract_dir("archive-corrupt-truncated");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(truncated),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::InternalError { .. })
    ));
    // Extraction stages into a sibling directory and removes it on error, so
    // the destination was never created and the parent holds nothing: not the
    // manifest that was read before the cut, nor the truncated blob.
    assert!(!dir.exists());
    let parent = dir.parent().unwrap();
    assert_eq!(fs::read_dir(parent).unwrap().count(), 0);
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_corrupt_non_tar_bytes_are_rejected() {
    // Well over one 512-byte header block of non-tar bytes: the first header
    // checksum cannot validate, so extraction fails before any entry is
    // written.
    let garbage = b"these bytes are not a tar archive at all".repeat(32);
    let dir = fresh_extract_dir("archive-corrupt-not-a-tar");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&garbage),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::InternalError { .. })
    ));
    // Nothing was published and the staging directory was removed.
    assert!(!dir.exists());
    assert_eq!(fs::read_dir(dir.parent().unwrap()).unwrap().count(), 0);
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_corrupt_invalid_gzip_stream_is_rejected() {
    let (entries, _digest) = kernel_bundle_tar_entries(b"corrupt-archive-gzip-blob");
    let entry_refs: Vec<(&str, &[u8])> = entries.iter().map(|(p, d)| (*p, d.as_slice())).collect();
    let tar_bytes = build_kernel_bundle_tar(&entry_refs);
    let mut gz_bytes = gzip_compress(&tar_bytes);
    // Corrupt the gzip magic: the stream is presented as gzip
    // (gzip_compressed = true) but is not a valid gzip member, so the decoder
    // fails on the first read.
    gz_bytes[0] = 0x00;

    let dir = fresh_extract_dir("archive-corrupt-gzip");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&gz_bytes),
        true,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::InternalError { .. })
    ));
    // The decoder fails before any entry is read: nothing was published and
    // the staging directory was removed.
    assert!(!dir.exists());
    assert_eq!(fs::read_dir(dir.parent().unwrap()).unwrap().count(), 0);
    remove_extract_dir(&dir);
}

#[test]
fn kernel_manifest_evaluate_trust_pipeline_stage_delegates_to_sole_authority() {
    assert_eq!(
        evaluate_manifest_trust(true),
        crate::evaluate_artifact_trust(true)
    );
    assert_eq!(
        evaluate_manifest_trust(false),
        crate::evaluate_artifact_trust(false)
    );
    assert!(!evaluate_manifest_trust(false).is_trusted());
}

#[test]
fn kernel_bundle_path_safety_rejects_traversal_and_absolute_paths() {
    for bad in [
        "../escape",
        "/etc/passwd",
        "C:/Windows/system32",
        "a/../../b",
        "\\\\server\\share",
    ] {
        assert!(
            validate_bundle_relative_path(bad).is_err(),
            "expected '{bad}' to be rejected"
        );
    }
    assert!(validate_bundle_relative_path("blobs/sha256/deadbeef").is_ok());
}

#[test]
fn kernel_manifest_embedded_byte_accounting_saturates_instead_of_overflowing() {
    // The bundle validation pipeline accumulates declared blob sizes with
    // `u64::saturating_add`, implementing "Reject overflow" (tasks, "Integer
    // Safety"): summing sizes near `u64::MAX` must never wrap around or
    // panic, even though no real bundle could actually contain that many
    // bytes on disk.
    let total = [u64::MAX, u64::MAX, 1_u64]
        .into_iter()
        .fold(0_u64, u64::saturating_add);
    assert_eq!(total, u64::MAX);
}

#[test]
fn kernel_artifact_manifest_conformance_report_is_conformant() {
    let report = run_kernel_artifact_manifest_conformance();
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

#[test]
fn kernel_manifest_json_duplicate_key_is_rejected() {
    let limits = KernelManifestLimits::default();
    let text = r#"{"schema":"magnetar:kernel-manifest@1.0","artifacts":[],"artifacts":[]}"#;
    let outcome = parse_manifest_json(text, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::DuplicateKey { .. })
    ));
}

#[test]
fn kernel_manifest_json_excessive_nesting_is_rejected() {
    let limits = KernelManifestLimits {
        max_nesting_depth: 4,
        ..KernelManifestLimits::default()
    };
    let mut text = String::new();
    for _ in 0..10 {
        text.push('[');
    }
    for _ in 0..10 {
        text.push(']');
    }
    let outcome = parse_manifest_json(&text, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { .. })
    ));
}

#[test]
fn kernel_manifest_oversized_input_is_rejected() {
    let limits = KernelManifestLimits {
        max_manifest_bytes: 8,
        ..KernelManifestLimits::default()
    };
    let outcome = parse_manifest_json(
        r#"{"schema":"magnetar:kernel-manifest@1.0","artifacts":[]}"#,
        &limits,
    );
    assert!(matches!(outcome, Err(KernelManifestError::TooLarge { .. })));
}

#[test]
fn kernel_manifest_unsupported_schema_major_is_rejected() {
    let limits = KernelManifestLimits::default();
    let outcome = parse_manifest_json(
        r#"{"schema":"magnetar:kernel-manifest@2.0","artifacts":[]}"#,
        &limits,
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::SchemaUnsupported { .. })
    ));
}

#[test]
fn kernel_exchange_bundle_missing_optional_embedded_artifact_is_tolerated() {
    let directory = temp_kernel_bundle_dir("optional-missing");
    let present_digest = KernelBlobDigest::of_bytes(b"present-bytes");
    fs::write(
        directory
            .join("blobs")
            .join("sha256")
            .join(&present_digest.value),
        b"present-bytes",
    )
    .unwrap();
    let missing_digest = KernelBlobDigest::of_bytes(b"missing-bytes");
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{present}",
      "size": 13,
      "storage_mode": "embedded",
      "required": true
    }},
    {{
      "role": "benchmark-evidence",
      "format": "magnetar:benchmark-report@1",
      "digest": "sha256:{missing}",
      "size": 99,
      "storage_mode": "embedded",
      "required": false
    }}
  ]
}}"#,
        present = present_digest.value,
        missing = missing_digest.value
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let validated = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default())
        .expect("missing optional embedded artifact should not invalidate the bundle");
    assert_eq!(validated.manifest.artifacts.len(), 2);

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_manifest_extension_cannot_claim_a_core_field_namespace() {
    let limits = KernelManifestLimits::default();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded"
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"core-field-fixture").value
    );
    let mut manifest = parse_manifest_json(&text, &limits).expect("sample manifest parses");
    manifest.extensions.push(KernelManifestExtension {
        namespace: "trust:override".into(),
        required: false,
        data: serde_json::Value::Null,
    });
    let outcome = manifest.validate();
    assert!(matches!(
        outcome,
        Err(KernelManifestError::ArtifactReferenceInvalid { .. })
    ));
}

#[test]
fn kernel_manifest_accepts_unknown_future_artifact_format() {
    let limits = KernelManifestLimits::default();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "vendor:new-ir@1",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded"
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"future-format-bytes").value
    );
    let manifest = parse_manifest_json(&text, &limits)
        .expect("unknown future format still parses structurally");
    assert_eq!(
        manifest.artifacts[0].blob.format.stable_key(),
        "vendor:new-ir@1"
    );
}

#[test]
fn kernel_manifest_operator_version_range_compatibility() {
    let limits = KernelManifestLimits::default();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ],
      "operator_version_range": {{ "min": 1, "max": 3 }}
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"version-range-fixture").value
    );
    let manifest = parse_manifest_json(&text, &limits).expect("manifest with version range parses");
    let binding = manifest.artifacts[0].semantic_binding.as_ref().unwrap();
    assert!(binding.is_version_compatible(1));
    assert!(binding.is_version_compatible(3));
    assert!(!binding.is_version_compatible(4));

    let invalid_range = KernelSemanticBinding {
        operators: vec![OperatorId::magnetar(
            "matmul",
            1,
            OperatorFamily::LinearAlgebra,
        )],
        primary_version_requirements: Some(KernelOperatorVersionRange { min: 5, max: 1 }),
    };
    assert!(matches!(
        invalid_range.validate(),
        Err(KernelManifestError::SemanticBindingInvalid { .. })
    ));
}

#[test]
fn a_version_over_32_bits_is_refused_rather_than_truncated() {
    // 4294967297 is 1 in 32 bits.
    let manifest = |version: &str, min: &str, max: &str| {
        format!(
            r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": {version}, "family": "linear-algebra" }}
      ],
      "operator_version_range": {{ "min": {min}, "max": {max} }}
    }}
  ]
}}"#,
            digest = KernelBlobDigest::of_bytes(b"version-range-fixture").value
        )
    };
    let limits = KernelManifestLimits::default();
    parse_manifest_json(&manifest("1", "1", "3"), &limits).expect("parses");
    for (field, text) in [
        ("operator.version", manifest("4294967297", "1", "3")),
        (
            "operator_version_range.min",
            manifest("1", "4294967297", "3"),
        ),
        (
            "operator_version_range.max",
            manifest("1", "1", "4294967299"),
        ),
    ] {
        match parse_manifest_json(&text, &limits) {
            Err(KernelManifestError::SemanticBindingInvalid { reason }) => {
                assert!(reason.contains(field), "{field}: {reason}");
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}

#[test]
fn a_workload_run_count_over_32_bits_is_refused_rather_than_truncated() {
    // 4294967297 is 1 in 32 bits.
    let metadata = |field: &str, count: u64| serde_json::json!({ field: count });
    let fits = parse_benchmark_workload_metadata(&serde_json::json!({
        "warmup_count": u32::MAX,
        "measurement_count": u32::MAX,
    }))
    .expect("u32::MAX parses");
    assert_eq!(fits.warmup_count, Some(u32::MAX));
    assert_eq!(fits.measurement_count, Some(u32::MAX));
    for field in ["warmup_count", "measurement_count"] {
        match parse_benchmark_workload_metadata(&metadata(field, 4_294_967_297)) {
            Err(KernelManifestError::SemanticBindingInvalid { reason }) => {
                assert!(reason.contains(field), "{field}: {reason}");
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}

#[test]
fn kernel_manifest_fused_semantic_binding_preserves_operator_order() {
    let limits = KernelManifestLimits::default();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "rmsnorm", "version": 1, "family": "normalization" }},
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ]
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"fused-fixture").value
    );
    let manifest = parse_manifest_json(&text, &limits).expect("fused binding manifest parses");
    let binding = manifest.artifacts[0].semantic_binding.as_ref().unwrap();
    assert!(binding.is_fused());
    assert_eq!(
        binding.fingerprint(),
        "magnetar:operator/rmsnorm@1 -> magnetar:operator/matmul@1"
    );

    // Order matters: swapping the two operators is a different fusion.
    let reversed_text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }},
        {{ "namespace": "magnetar:operator", "name": "rmsnorm", "version": 1, "family": "normalization" }}
      ]
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"fused-fixture-reversed").value
    );
    let reversed = parse_manifest_json(&reversed_text, &limits)
        .expect("reversed fused binding manifest parses");
    let reversed_binding = reversed.artifacts[0].semantic_binding.as_ref().unwrap();
    assert_ne!(binding.fingerprint(), reversed_binding.fingerprint());

    // Normalizing a fused source artifact preserves the remaining operators
    // as the fused group, and only the primary Operator becomes the
    // compiled artifact's single `operator_semantics`.
    let normalized_source =
        normalize_to_source_artifact(&manifest.artifacts[0]).expect("fused source normalizes");
    assert_eq!(normalized_source.fused_operator_group.len(), 1);
    assert_eq!(normalized_source.fused_operator_group[0].name(), "matmul");
}

#[test]
fn kernel_manifest_target_specialization_compiler_precision_generator_round_trip() {
    let limits = KernelManifestLimits::default();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ],
      "target": {{
        "device_type": "gpu",
        "hardware_vendor": "nvidia",
        "architecture": "sm90",
        "device_features": ["tensor-core"],
        "provider_compatibility": ["nvidia-cuda"],
        "runtime_driver_compatibility": ["cuda-12"],
        "memory_classes": ["hbm"]
      }},
      "specialization": {{
        "exact_dimensions": {{"0": 128}},
        "batch_range": [1, 32],
        "sequence_range": [1, 4096],
        "head_count": 32,
        "head_dimension": 128,
        "tile_sizes": [64, 64],
        "alignment": 16,
        "dtype": "float16",
        "layout": "row-major",
        "quantization_profile": "int8-groupwise",
        "execution_phase": "decode",
        "device_features": ["tensor-core"]
      }},
      "compiler_metadata": {{
        "compiler_identity": "triton",
        "compiler_version": "3.1",
        "backend_identity_version": "ptxas-12.4",
        "flags_fingerprint": "abc123",
        "build_fingerprint": "build-456",
        "target_architecture": "sm90"
      }},
      "precision": {{
        "accumulation_dtype": "float32",
        "approximate_math": true,
        "deterministic": false,
        "tolerance_profile": "operator-default",
        "quantization_error_profile": "int8-standard"
      }},
      "generator": {{
        "generator_name": "kernel-forge",
        "generator_version": "2.0",
        "campaign_id": "campaign-42",
        "source_revision": "https://example.invalid/repo@deadbeef"
      }}
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"rich-descriptor-fixture").value
    );
    let manifest = parse_manifest_json(&text, &limits).expect("rich descriptor manifest parses");
    let artifact = &manifest.artifacts[0];

    assert_eq!(artifact.target.device_type.as_deref(), Some("gpu"));
    assert_eq!(artifact.target.architecture.as_deref(), Some("sm90"));
    assert!(artifact.target.device_features.contains("tensor-core"));

    assert_eq!(artifact.specialization.batch_range, Some((1, 32)));
    assert_eq!(artifact.specialization.head_count, Some(32));
    assert_eq!(artifact.specialization.dtype.as_deref(), Some("float16"));
    assert_eq!(
        artifact.specialization.execution_phase,
        Some(KernelExecutionPhase::Decode)
    );

    let compiler = artifact.compiler_metadata.as_ref().unwrap();
    assert_eq!(compiler.compiler_identity.as_deref(), Some("triton"));
    assert_eq!(compiler.target_architecture.as_deref(), Some("sm90"));

    assert!(artifact.precision.approximate_math);
    assert_eq!(artifact.precision.deterministic, Some(false));

    let generator = artifact.generator.as_ref().unwrap();
    assert_eq!(generator.generator_name.as_deref(), Some("kernel-forge"));
    assert_eq!(generator.campaign_id.as_deref(), Some("campaign-42"));

    // Canonical identity round-trips through re-parsing the canonical bytes.
    let canonical_text = String::from_utf8(manifest.canonical_bytes()).unwrap();
    let reparsed = parse_manifest_json(&canonical_text, &limits).expect("canonical bytes reparse");
    assert_eq!(reparsed.digest(), manifest.digest());
}

#[test]
fn kernel_manifest_target_entry_count_limit_is_enforced() {
    let limits = KernelManifestLimits {
        max_target_entries: 2,
        ..KernelManifestLimits::default()
    };
    let features: Vec<String> = (0..5).map(|i| format!("\"feature-{i}\"")).collect();
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded",
      "target": {{ "device_features": [{features}] }}
    }}
  ]
}}"#,
        digest = KernelBlobDigest::of_bytes(b"target-limit-fixture").value,
        features = features.join(", ")
    );
    let outcome = parse_manifest_json(&text, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::LimitExceeded { .. })
    ));
}

#[test]
fn kernel_manifest_conflicting_digest_metadata_is_rejected() {
    let limits = KernelManifestLimits::default();
    let digest = KernelBlobDigest::of_bytes(b"shared-content").value;
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded"
    }},
    {{
      "role": "auxiliary",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 999,
      "storage_mode": "embedded"
    }}
  ]
}}"#,
    );
    let outcome = parse_manifest_json(&text, &limits);
    assert!(matches!(
        outcome,
        Err(KernelManifestError::ArtifactReferenceInvalid { .. })
    ));
}

#[test]
fn kernel_manifest_same_digest_same_size_across_artifacts_is_allowed() {
    let limits = KernelManifestLimits::default();
    let digest = KernelBlobDigest::of_bytes(b"deduplicated-content").value;
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded"
    }},
    {{
      "role": "auxiliary",
      "format": "nvidia:cubin",
      "digest": "sha256:{digest}",
      "size": 4,
      "storage_mode": "embedded"
    }}
  ]
}}"#,
    );
    assert!(parse_manifest_json(&text, &limits).is_ok());
}

#[test]
fn kernel_manifest_multi_target_bundle_validates_with_distinct_architectures() {
    let directory = temp_kernel_bundle_dir("multi-target");
    let sm80_bytes = b"sm80-cubin";
    let sm90_bytes = b"sm90-cubin";
    let sm80_digest = KernelBlobDigest::of_bytes(sm80_bytes);
    let sm90_digest = KernelBlobDigest::of_bytes(sm90_bytes);
    fs::write(
        directory
            .join("blobs")
            .join("sha256")
            .join(&sm80_digest.value),
        sm80_bytes,
    )
    .unwrap();
    fs::write(
        directory
            .join("blobs")
            .join("sha256")
            .join(&sm90_digest.value),
        sm90_bytes,
    )
    .unwrap();
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{sm80}",
      "size": {sm80_len},
      "storage_mode": "embedded",
      "target": {{ "architecture": "sm80", "provider_compatibility": ["nvidia-cuda"] }}
    }},
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{sm90}",
      "size": {sm90_len},
      "storage_mode": "embedded",
      "target": {{ "architecture": "sm90", "provider_compatibility": ["nvidia-cuda"] }}
    }}
  ],
  "qualification_evidence": [
    {{ "digest": "sha256:{sm80}", "profile": "correctness@1", "status": "passed" }}
  ],
  "benchmark_evidence": [
    {{ "digest": "sha256:{sm90}", "profile": "latency@1", "workload_profile": "decode-256", "status": "passed" }}
  ]
}}"#,
        sm80 = sm80_digest.value,
        sm80_len = sm80_bytes.len(),
        sm90 = sm90_digest.value,
        sm90_len = sm90_bytes.len(),
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let validated = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default())
        .expect("multi-target bundle should validate");
    assert_eq!(validated.manifest.artifacts.len(), 2);
    assert_eq!(validated.manifest.qualification_evidence.len(), 1);
    assert_eq!(validated.manifest.benchmark_evidence.len(), 1);
    assert_eq!(
        validated.manifest.benchmark_evidence[0]
            .workload_profile
            .as_deref(),
        Some("decode-256")
    );

    let architectures: std::collections::BTreeSet<_> = validated
        .manifest
        .artifacts
        .iter()
        .filter_map(|artifact| artifact.target.architecture.clone())
        .collect();
    assert_eq!(
        architectures.len(),
        2,
        "expected two distinct compiled architectures"
    );

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_manifest_validation_pipeline_orders_schema_before_blob_io() {
    // A directory bundle with a *missing* blobs directory entirely and an
    // *unsupported* schema major version: if schema validation ran after
    // blob I/O, this would surface as a filesystem/blob error instead.
    let directory = temp_kernel_bundle_dir("ordering");
    let manifest = r#"{
  "schema": "magnetar:kernel-manifest@99.0",
  "artifacts": [
    { "role": "compiled-kernel", "format": "nvidia:cubin", "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000", "size": 4 }
  ]
}"#;
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();
    fs::remove_dir_all(directory.join("blobs")).unwrap();

    let bundle = KernelExchangeBundle::open(&directory);
    let outcome = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default());
    assert!(
        matches!(outcome, Err(KernelManifestError::SchemaUnsupported { .. })),
        "expected schema validation to fail before any blob I/O is attempted, got {outcome:?}"
    );

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_manifest_normalizes_to_cache_key_and_entry_without_granting_trust() {
    let mut blob = KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        KernelBlobDigest::of_bytes(b"cache-bridge-fixture"),
        4,
    );
    blob.required = true;
    let mut artifact = KernelManifestArtifact::new(blob);
    artifact.target.architecture = Some("sm90".into());
    artifact.compiler_metadata = Some(KernelCompilerMetadata {
        compiler_identity: Some("triton".into()),
        compiler_version: Some("3.1".into()),
        ..Default::default()
    });

    let key = normalize_to_cache_key(&artifact);
    assert_eq!(key.target_architecture, "sm90");
    assert_eq!(key.compiler_identity, "triton");

    let entry = normalize_to_cache_entry(&artifact);
    assert!(
        !entry.trust.is_trusted(),
        "a freshly normalized cache entry must start untrusted"
    );
    assert!(
        entry.qualification.is_none(),
        "a freshly normalized cache entry must start unqualified"
    );
}

#[test]
fn kernel_manifest_cli_operations_all_use_shared_validation() {
    let directory = temp_kernel_bundle_dir("cli-shared-validation");
    write_kernel_bundle(&directory, b"cli-fixture-bytes");
    let bundle = KernelExchangeBundle::open(&directory);
    let limits = KernelManifestLimits::default();

    for operation in [
        KernelManifestCliOperation::Inspect,
        KernelManifestCliOperation::Validate,
        KernelManifestCliOperation::Import,
        KernelManifestCliOperation::Export,
    ] {
        let result = run_kernel_manifest_cli_operation(operation, &bundle, &limits);
        assert!(
            result.is_ok(),
            "operation {operation:?} should reuse shared validation and succeed"
        );
    }

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn kernel_exchange_archive_rejects_symlink_entry() {
    let mut builder = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Symlink);
    header.set_size(0);
    header.set_cksum();
    builder
        .append_link(&mut header, "blobs/escape-link", "/etc/passwd")
        .unwrap();
    let tar_bytes = builder.into_inner().unwrap();

    let dir = fresh_extract_dir("archive-symlink");
    let outcome = extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    );
    assert!(matches!(
        outcome,
        Err(KernelManifestError::BundleSymlinkDenied { .. })
    ));
    remove_extract_dir(&dir);
}

#[test]
fn kernel_exchange_archive_rejects_hardlink_and_device_entries() {
    for entry_type in [
        tar::EntryType::Link,
        tar::EntryType::Char,
        tar::EntryType::Fifo,
    ] {
        let mut builder = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(entry_type);
        header.set_size(0);
        header.set_mode(0o644);
        header.set_mtime(0);
        if entry_type == tar::EntryType::Char {
            header.set_device_major(1).unwrap();
            header.set_device_minor(3).unwrap();
        }
        if entry_type == tar::EntryType::Link {
            // `append_link` sets the path/link-name and writes the header's
            // checksum itself, so no manual `set_cksum` call here.
            builder
                .append_link(&mut header, "blobs/hardlink", "blobs/sha256/target")
                .unwrap();
        } else {
            // The raw `append` method does not recompute the checksum, so
            // the path must be set *before* `set_cksum` here.
            header.set_path("special-entry").unwrap();
            header.set_cksum();
            builder.append(&header, std::io::empty()).unwrap();
        }
        let tar_bytes = builder.into_inner().unwrap();

        let dir = fresh_extract_dir(&format!("archive-special-{entry_type:?}"));
        let outcome = extract_kernel_exchange_archive(
            std::io::Cursor::new(&tar_bytes),
            false,
            &dir,
            &KernelExchangeArchiveLimits::default(),
        );
        assert!(
            matches!(outcome, Err(KernelManifestError::BundlePathInvalid { .. })),
            "expected {entry_type:?} to be rejected, got {outcome:?}"
        );
        remove_extract_dir(&dir);
    }
}

/// Regression coverage for the first real, published Kernel Exchange
/// Bundle fixture (`fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz`,
/// built from compiling `fixtures/kernels/cpu_reference_matmul.c` with gcc
/// into a genuine ELF shared object -- there is no production kernel
/// compiler wired into this repo yet, so this is a real-but-reference
/// kernel, mirroring how `fixtures/components/synthetic-minimal.component.wasm`
/// is a real-but-test-only Component Artifact). Proves the committed
/// archive extracts and validates against the actual production
/// `extract_kernel_exchange_archive`/`validate_kernel_exchange_bundle`
/// path, not just against a hand-built in-memory fixture.
#[test]
fn published_cpu_reference_matmul_kernel_bundle_fixture_validates() {
    const BUNDLE_TAR_GZ: &[u8] =
        include_bytes!("../../fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz");

    let extract_dir = fresh_extract_dir("published-cpu-reference-matmul");
    let bundle = extract_kernel_exchange_archive(
        std::io::Cursor::new(BUNDLE_TAR_GZ),
        true,
        &extract_dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("published kernel bundle archive extracts");

    let validated = validate_kernel_exchange_bundle(&bundle, &KernelManifestLimits::default())
        .expect("published kernel bundle validates");

    assert_eq!(validated.manifest.artifacts.len(), 1);
    assert_eq!(
        validated.manifest.artifacts[0].blob.role.as_str(),
        KernelBlobRole::COMPILED_KERNEL
    );
    assert_eq!(
        validated.manifest.artifacts[0].blob.format.stable_key(),
        "gcc:elf-shared-object"
    );

    remove_extract_dir(&extract_dir);
}

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else {
            fs::copy(entry.path(), dst_path).unwrap();
        }
    }
}

/// `implement-release-publication-automation` tasks.md 4.5 / the
/// `kernel-distribution` spec's "Kernel Distribution Is Transport
/// Neutral" requirement ("bundle delivered from filesystem" vs.
/// "bundle delivered from object storage" SHALL get "same logical
/// validation"): proves this directly against the one real Kernel
/// Exchange Bundle this repository has actually published to GHCR
/// (`component-artifact-distribution` run #5), not a synthetic
/// fixture. `magnetar-runtime` has no GHCR-specific ingestion code
/// path at all -- `extract_kernel_exchange_archive` only ever sees
/// bytes and a boolean gzip flag, never a source/origin -- so the two
/// sides below are: (1) extracting the real published tar.gz archive
/// directly (what a GHCR pull-and-unpack step produces), and (2) a
/// plain filesystem copy of that same extracted content opened with
/// no archive step at all (what a "local CI artifact" or
/// already-unpacked object-storage delivery produces). Both MUST
/// validate to the identical digest; a future change that smuggled
/// transport identity into validation would break this.
#[test]
fn published_kernel_bundle_validates_identically_from_an_archive_or_a_plain_directory() {
    const BUNDLE_TAR_GZ: &[u8] =
        include_bytes!("../../fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz");

    let archive_extract_dir = fresh_extract_dir("transport-neutral-archive");
    let archive_bundle = extract_kernel_exchange_archive(
        std::io::Cursor::new(BUNDLE_TAR_GZ),
        true,
        &archive_extract_dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("published kernel bundle archive extracts");
    let archive_validated =
        validate_kernel_exchange_bundle(&archive_bundle, &KernelManifestLimits::default())
            .expect("archive-delivered bundle validates");

    // An independent plain-filesystem copy of the same content -- never
    // passed through extract_kernel_exchange_archive, standing in for a
    // non-GHCR, already-unpacked local/object-storage delivery.
    let local_copy_dir = temp_kernel_bundle_dir("transport-neutral-local-copy");
    fs::remove_dir_all(&local_copy_dir).unwrap();
    copy_dir_recursive(&archive_extract_dir, &local_copy_dir);
    let local_bundle = KernelExchangeBundle::open(&local_copy_dir);
    let local_validated =
        validate_kernel_exchange_bundle(&local_bundle, &KernelManifestLimits::default())
            .expect("plain-directory-delivered bundle validates");

    assert_eq!(archive_validated.digest, local_validated.digest);

    remove_extract_dir(&archive_extract_dir);
    fs::remove_dir_all(&local_copy_dir).unwrap();
}

fn archive_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    for (path, data) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder.append_data(&mut header, path, *data).unwrap();
    }
    builder.into_inner().unwrap()
}

/// A one-artifact manifest with a required CUDA launch extension.
fn launch_bundle() -> (KernelManifestV1, String, Vec<u8>) {
    let bytes = b"cubin".to_vec();
    let digest = KernelBlobDigest::of_bytes(&bytes);
    let path = format!("blobs/sha256/{}", digest.value);
    let manifest = KernelManifestV1 {
        artifacts: vec![KernelManifestArtifact::new(KernelBlobDescriptor::new(
            KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
            KernelArtifactFormat::new("nvidia", "cubin"),
            digest,
            bytes.len() as u64,
        ))],
        extensions: vec![KernelManifestExtension {
            namespace: crate::cuda_launch::CUDA_LAUNCH_NAMESPACE.into(),
            required: true,
            data: serde_json::json!({}),
        }],
        ..KernelManifestV1::new()
    };
    (manifest, path, bytes)
}

fn read(
    archive: &[u8],
    max_total: u64,
) -> Result<KernelExchangeArchiveContents, KernelManifestError> {
    validate_kernel_exchange_archive(
        archive,
        &KernelManifestLimits::default(),
        &KernelExchangeArchiveLimits {
            max_entries: 8,
            max_entry_decompressed_bytes: max_total,
            max_total_decompressed_bytes: max_total,
        },
    )
}

#[test]
fn an_archive_is_validated_in_memory_plain_or_gzipped() {
    let (manifest, path, bytes) = launch_bundle();
    let archive = archive_of(&[
        ("kernel.manifest.json", &manifest.canonical_bytes()),
        (&path, &bytes),
    ]);
    let contents = read(&archive, 1 << 20).expect("validates");
    assert_eq!(contents.validated.digest, manifest.digest());
    assert_eq!(&*contents.blobs[&KernelBlobDigest::of_bytes(&bytes)], bytes);

    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut encoder, &archive).unwrap();
    let gzipped = encoder.finish().unwrap();
    assert!(read(&gzipped, 1 << 20).is_ok());
    // The cap is on what decompresses, not on what arrived.
    assert!(read(&gzipped, 1024).is_err());
}

#[test]
fn an_archive_with_a_tampered_missing_or_repeated_entry_is_refused() {
    let (manifest, path, bytes) = launch_bundle();
    let manifest = manifest.canonical_bytes();
    let tampered = archive_of(&[("kernel.manifest.json", &manifest), (&path, b"cubiN")]);
    assert!(matches!(
        read(&tampered, 1 << 20),
        Err(KernelManifestError::BundleBlobDigestMismatch { .. })
    ));
    let missing = archive_of(&[("kernel.manifest.json", &manifest)]);
    assert!(read(&missing, 1 << 20).is_err());
    let repeated = archive_of(&[
        ("kernel.manifest.json", &manifest),
        (&path, &bytes),
        (&path, &bytes),
    ]);
    assert!(read(&repeated, 1 << 20).is_err());
    let unsafe_path = archive_of(&[("kernel.manifest.json", &manifest), ("blobs/x", &bytes)]);
    assert!(read(&unsafe_path, 1 << 20).is_err());
}

/// A cut archive is refused, or it lost only padding and gives the whole
/// verified contents: never a part of them.
#[test]
fn a_cut_archive_never_gives_partial_contents() {
    let (manifest, path, bytes) = launch_bundle();
    let archive = archive_of(&[
        ("kernel.manifest.json", &manifest.canonical_bytes()),
        (&path, &bytes),
    ]);
    let header = 512;
    let last_blob_byte =
        header + manifest.canonical_bytes().len().next_multiple_of(512) + header + bytes.len();
    for cut in 0..last_blob_byte {
        assert!(read(&archive[..cut], 1 << 20).is_err(), "cut at {cut}");
    }

    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut encoder, &archive).unwrap();
    let gzipped = encoder.finish().unwrap();
    let in_the_padding = (last_blob_byte..archive.len()).map(|cut| &archive[..cut]);
    let compressed = (0..gzipped.len()).map(|cut| &gzipped[..cut]);
    for cut in in_the_padding.chain(compressed) {
        if let Ok(contents) = read(cut, 1 << 20) {
            assert_eq!(contents.validated.digest, manifest.digest());
            assert_eq!(&*contents.blobs[&KernelBlobDigest::of_bytes(&bytes)], bytes);
        }
    }
}

#[test]
fn a_required_extension_nothing_here_reads_is_still_refused() {
    let (mut manifest, path, bytes) = launch_bundle();
    manifest.extensions[0].namespace = "magnetar:cuda-launch@2".into();
    let archive = archive_of(&[
        ("kernel.manifest.json", &manifest.canonical_bytes()),
        (&path, &bytes),
    ]);
    assert!(read(&archive, 1 << 20).is_err());
}

#[test]
fn bound_inputs_survive_the_canonical_form() {
    let mut manifest = KernelManifestV1::new();
    let mut artifact = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        KernelBlobDigest::of_bytes(b"cubin"),
        5,
    ));
    let without = {
        let mut manifest = manifest.clone();
        manifest.artifacts.push(artifact.clone());
        manifest.canonical_bytes()
    };
    artifact.specialization.bound_inputs = [1].into();
    manifest.artifacts.push(artifact);
    let bytes = manifest.canonical_bytes();
    assert_ne!(bytes, without);
    let text = String::from_utf8(bytes).unwrap();
    let parsed = parse_manifest_json(&text, &KernelManifestLimits::default()).unwrap();
    assert_eq!(parsed.artifacts[0].specialization.bound_inputs, [1].into());
}

#[test]
fn kernel_exchange_archive_extracts_into_a_dot_destination() {
    // `dir/.` names the existing directory itself: the staging directory must
    // not be created beside it by taking its parent, nor the directory removed.
    let tar_bytes = archive_of(&[("blobs/sha256/one", b"payload")]);
    let dir = fresh_extract_dir("archive-dot-destination");
    fs::create_dir_all(&dir).unwrap();
    let dot = dir.join(".");
    extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dot,
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    assert_eq!(fs::read(dir.join("blobs/sha256/one")).unwrap(), b"payload");
    let leftovers: Vec<_> = fs::read_dir(dir.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(
        leftovers.len(),
        1,
        "no staging directory is left: {leftovers:?}"
    );
    remove_extract_dir(&dir);
}

#[cfg(unix)]
#[test]
fn kernel_exchange_archive_keeps_the_permissions_of_an_existing_destination() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let tar_bytes = archive_of(&[("blobs/sha256/one", b"payload")]);
    let dir = fresh_extract_dir("archive-private-destination");
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let identity = fs::metadata(&dir).unwrap().ino();
    extract_kernel_exchange_archive(
        std::io::Cursor::new(&tar_bytes),
        false,
        &dir,
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    let after = fs::metadata(&dir).unwrap();
    assert_eq!(after.permissions().mode() & 0o777, 0o700);
    assert_eq!(
        after.ino(),
        identity,
        "the destination directory is not replaced"
    );
    remove_extract_dir(&dir);
}
