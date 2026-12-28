//! Builds an OCI Image Manifest (OCI Image Spec v1.1) for a Component
//! Artifact or Kernel Exchange Bundle without any network access (tasks.md
//! section 3, item 3.2): every digest is computed locally from the actual
//! bytes handed to [`build_artifact_manifest`], so the manifest this
//! function returns is exactly what a real registry push would record --
//! there is nothing left for a push step to fill in beyond the HTTP calls
//! themselves.

use std::collections::BTreeMap;

use magnetar_kernel::{
    KERNEL_MANIFEST_DIGEST_ANNOTATION, KernelExchangeArchiveLimits, KernelManifestLimits,
    validate_kernel_exchange_archive,
};
use serde::{Deserialize, Serialize};

use crate::{
    ReleasePublishError,
    checksum::sha256_hex,
    oci::media_types::{ArtifactKind, KERNEL_EVIDENCE_MEDIA_TYPE_V1},
};

const EMPTY_CONFIG_MEDIA_TYPE: &str = "application/vnd.oci.empty.v1+json";
const EMPTY_CONFIG_BYTES: &[u8] = b"{}";
const OCI_IMAGE_MANIFEST_MEDIA_TYPE: &str = "application/vnd.oci.image.manifest.v1+json";

/// `sha256:<hex>` -- the OCI digest form used everywhere a digest is
/// recorded (manifest, layer, config), per
/// `component-artifact-distribution`'s "OCI Digest Is The Only Trust
/// Identity" requirement: this is the only identity this module ever
/// produces for an artifact; nothing here produces or accepts a mutable
/// tag as identity.
pub fn digest_sha256(bytes: &[u8]) -> String {
    format!("sha256:{}", sha256_hex(bytes))
}

fn is_sha256_digest(digest: &str) -> bool {
    digest.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64
            && hex
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Whether `bytes` starts with the gzip format's own two-byte magic
/// number (RFC 1952 section 2.3.1), the simplest real check that content
/// claiming to be gzip-compressed actually is (MAG-09).
fn looks_like_gzip(bytes: &[u8]) -> bool {
    bytes.first_chunk::<2>() == Some(&[0x1f, 0x8b])
}

/// One OCI content descriptor: a digest, size, media type, and optional
/// annotations.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OciDescriptor {
    #[serde(rename = "mediaType")]
    pub media_type: String,
    pub digest: String,
    pub size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<BTreeMap<String, String>>,
}

/// An OCI Image Manifest (schema version 2): a config descriptor plus the
/// artifact's layer descriptors.
///
/// `artifact_type` and `subject` are the OCI Image Spec v1.1 referrer
/// fields (added for `publish-accelerator-packages` task 1.1's local,
/// credential-free slice). Both are `Option`al and skipped when `None`, so
/// every manifest built by [`build_artifact_manifest`] serializes to
/// exactly the same bytes as before this field was added -- existing
/// published digests are not invalidated.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OciManifest {
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    #[serde(rename = "mediaType")]
    pub media_type: String,
    #[serde(rename = "artifactType", skip_serializing_if = "Option::is_none")]
    pub artifact_type: Option<String>,
    pub config: OciDescriptor,
    pub layers: Vec<OciDescriptor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject: Option<OciDescriptor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<BTreeMap<String, String>>,
}

/// The manifest, its serialized bytes, and its own digest, plus the
/// primary layer's digest, for one artifact (`layer_bytes`, e.g. a
/// Component Artifact's WASM binary or a Kernel Exchange Bundle's
/// tar+zstd archive).
pub struct BuiltArtifactManifest {
    pub manifest: OciManifest,
    pub manifest_bytes: Vec<u8>,
    pub manifest_digest: String,
    pub layer_digest: String,
    /// The embedded Component manifest sidecar's own digest (MAG-08) --
    /// `Some` only for `ArtifactKind::ComponentArtifact`, where
    /// [`build_artifact_manifest`] requires one; `None` for every other
    /// kind, which have no such sidecar to embed.
    pub component_manifest_digest: Option<String>,
}

/// Builds a complete, self-contained OCI manifest for `layer_bytes` of
/// `kind`, titled `title`, with every digest computed from the actual
/// bytes given -- see this module's own doc comment.
///
/// `component_manifest_bytes` embeds the Component's own
/// `*.magnetar-component.yaml` sidecar as a second real layer (MAG-08: an
/// OCI Component package that only carries the WASM bytes cannot be
/// reconstructed from OCI alone -- a consumer like Tachyon has to stage
/// the manifest separately, out of band, with no digest tying it to the
/// published Component). Required (an error if absent) when `kind` is
/// `ComponentArtifact`, since every real Component always has one on
/// disk; rejected (an error if present) for every other kind, which has
/// no such sidecar.
pub fn build_artifact_manifest(
    kind: ArtifactKind,
    layer_bytes: &[u8],
    title: &str,
    component_manifest_bytes: Option<&[u8]>,
) -> Result<BuiltArtifactManifest, ReleasePublishError> {
    match (kind, component_manifest_bytes) {
        (ArtifactKind::ComponentArtifact, None) => {
            return Err(ReleasePublishError::Metadata(
                "ArtifactKind::ComponentArtifact requires its component manifest sidecar bytes (MAG-08): without it, the published OCI package cannot be reconstructed from OCI alone".into(),
            ));
        }
        (other, Some(_)) if other != ArtifactKind::ComponentArtifact => {
            return Err(ReleasePublishError::Metadata(format!(
                "a component manifest sidecar was given but {other:?} has no such sidecar to embed"
            )));
        }
        _ => {}
    }

    // MAG-09: KERNEL_BUNDLE_MEDIA_TYPE_V1 declares `+tar+gzip`; verify the
    // actual bytes before publishing a package whose declared format does
    // not match its real content (exactly how a `+tar+zstd` label ended
    // up on a gzip-compressed bundle in the first place -- nothing ever
    // checked the two agreed).
    if kind == ArtifactKind::KernelExchangeBundle && !looks_like_gzip(layer_bytes) {
        return Err(ReleasePublishError::Metadata(
            "Kernel Exchange Bundle bytes do not start with the gzip magic bytes (0x1f 0x8b) declared by KERNEL_BUNDLE_MEDIA_TYPE_V1 (+tar+gzip) -- MAG-09: refusing to publish a package whose declared format does not match its actual bytes".into(),
        ));
    }

    let layer_digest = digest_sha256(layer_bytes);
    let config_digest = digest_sha256(EMPTY_CONFIG_BYTES);

    let mut annotations = BTreeMap::new();
    annotations.insert(
        "org.opencontainers.image.title".to_string(),
        title.to_string(),
    );
    annotations.insert(
        "org.magnetar.artifact-manifest-media-type".to_string(),
        kind.manifest_media_type().to_string(),
    );
    // The Runtime looks a bundle up by the digest of its kernel manifest. A
    // bundle whose manifest or blobs are not valid is not published.
    if kind == ArtifactKind::KernelExchangeBundle {
        let contents = validate_kernel_exchange_archive(
            layer_bytes,
            &KernelManifestLimits::default(),
            &KernelExchangeArchiveLimits::default(),
        )
        .map_err(|error| {
            ReleasePublishError::Metadata(format!("invalid Kernel Exchange Bundle: {error}"))
        })?;
        annotations.insert(
            KERNEL_MANIFEST_DIGEST_ANNOTATION.to_string(),
            contents.validated.digest.to_string(),
        );
    }

    let mut layers = vec![OciDescriptor {
        media_type: kind.layer_media_type().to_string(),
        digest: layer_digest.clone(),
        size: layer_bytes.len() as u64,
        annotations: None,
    }];

    let component_manifest_digest = component_manifest_bytes.map(|manifest_bytes| {
        let digest = digest_sha256(manifest_bytes);
        let mut manifest_annotations = BTreeMap::new();
        manifest_annotations.insert(
            "org.opencontainers.image.title".to_string(),
            format!("{title}.magnetar-component.yaml"),
        );
        layers.push(OciDescriptor {
            media_type: kind.manifest_media_type().to_string(),
            digest: digest.clone(),
            size: manifest_bytes.len() as u64,
            annotations: Some(manifest_annotations),
        });
        digest
    });

    let manifest = OciManifest {
        schema_version: 2,
        media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
        artifact_type: None,
        config: OciDescriptor {
            media_type: EMPTY_CONFIG_MEDIA_TYPE.to_string(),
            digest: config_digest,
            size: EMPTY_CONFIG_BYTES.len() as u64,
            annotations: None,
        },
        layers,
        subject: None,
        annotations: Some(annotations),
    };

    let manifest_bytes = serde_json::to_vec(&manifest)?;
    let manifest_digest = digest_sha256(&manifest_bytes);

    Ok(BuiltArtifactManifest {
        manifest,
        manifest_bytes,
        manifest_digest,
        layer_digest,
        component_manifest_digest,
    })
}

/// Builds an OCI Image Spec v1.1 **referrer** manifest for a kernel
/// evidence document: the evidence bytes become the single layer, the
/// manifest carries `artifactType` = [`KERNEL_EVIDENCE_MEDIA_TYPE_V1`] and
/// `subject` = the descriptor of the kernel bundle manifest it describes,
/// so the evidence is bound to the exact artifact digest it speaks about
/// (`publish-accelerator-packages` design D2, spec "Evidence Bound To The
/// Artifact").
///
/// This is the local, credential-free half of task 1.1 only: it constructs
/// and digests the referrer manifest exactly like [`build_artifact_manifest`]
/// does for artifacts -- no registry call, no push, no tag identity. The
/// evidence *document format* itself (task 1.2) is deliberately out of
/// scope here: `evidence_bytes` are treated as opaque bytes.
///
/// `subject` must be the bundle manifest's own descriptor (media type,
/// `sha256:` digest, size) as it would be pushed; a malformed digest is
/// refused rather than recorded.
pub fn build_evidence_referrer_manifest(
    evidence_bytes: &[u8],
    subject: &OciDescriptor,
    title: &str,
) -> Result<BuiltArtifactManifest, ReleasePublishError> {
    if !is_sha256_digest(&subject.digest) {
        return Err(ReleasePublishError::Metadata(format!(
            "evidence referrer subject digest '{}' is not a sha256 digest -- a referrer must bind to the exact bundle manifest digest it describes",
            subject.digest
        )));
    }

    let layer_digest = digest_sha256(evidence_bytes);
    let config_digest = digest_sha256(EMPTY_CONFIG_BYTES);

    let mut annotations = BTreeMap::new();
    annotations.insert(
        "org.opencontainers.image.title".to_string(),
        title.to_string(),
    );

    let manifest = OciManifest {
        schema_version: 2,
        media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
        artifact_type: Some(KERNEL_EVIDENCE_MEDIA_TYPE_V1.to_string()),
        config: OciDescriptor {
            media_type: EMPTY_CONFIG_MEDIA_TYPE.to_string(),
            digest: config_digest,
            size: EMPTY_CONFIG_BYTES.len() as u64,
            annotations: None,
        },
        layers: vec![OciDescriptor {
            media_type: KERNEL_EVIDENCE_MEDIA_TYPE_V1.to_string(),
            digest: layer_digest.clone(),
            size: evidence_bytes.len() as u64,
            annotations: None,
        }],
        subject: Some(subject.clone()),
        annotations: Some(annotations),
    };

    let manifest_bytes = serde_json::to_vec(&manifest)?;
    let manifest_digest = digest_sha256(&manifest_bytes);

    Ok(BuiltArtifactManifest {
        manifest,
        manifest_bytes,
        manifest_digest,
        layer_digest,
        component_manifest_digest: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bundle this repository published to GHCR.
    const BUNDLE: &[u8] = include_bytes!(
        "../../../../magnetar-kernel/fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz"
    );

    #[test]
    fn component_layer_uses_the_component_media_type() {
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"fake wasm bytes",
            "demo",
            Some(b"fake manifest yaml"),
        )
        .unwrap();
        assert_eq!(
            built.manifest.layers[0].media_type,
            "application/vnd.magnetar.component.v1+wasm"
        );
    }

    #[test]
    fn kernel_bundle_layer_uses_the_kernel_bundle_media_type() {
        let built = build_artifact_manifest(
            ArtifactKind::KernelExchangeBundle,
            BUNDLE,
            "demo-kernel",
            None,
        )
        .unwrap();
        assert_eq!(
            built.manifest.layers[0].media_type,
            "application/vnd.magnetar.kernel-bundle.v1+tar+gzip"
        );
    }

    #[test]
    fn a_kernel_bundle_names_the_digest_of_its_kernel_manifest() {
        let built = build_artifact_manifest(
            ArtifactKind::KernelExchangeBundle,
            BUNDLE,
            "demo-kernel",
            None,
        )
        .unwrap();
        let contents = validate_kernel_exchange_archive(
            BUNDLE,
            &KernelManifestLimits::default(),
            &KernelExchangeArchiveLimits::default(),
        )
        .unwrap();
        let named = &built.manifest.annotations.unwrap()[KERNEL_MANIFEST_DIGEST_ANNOTATION];
        assert_eq!(*named, contents.validated.digest.to_string());
        assert!(is_sha256_digest(named));
        // The transport digest is another one.
        assert_ne!(*named, built.layer_digest);
    }

    #[test]
    fn gzip_bytes_that_hold_no_valid_kernel_bundle_are_rejected() {
        let mut truncated = BUNDLE.to_vec();
        truncated.truncate(BUNDLE.len() / 2);
        let fake = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03fake gzip payload";
        for bytes in [&truncated[..], &fake[..]] {
            let result = build_artifact_manifest(
                ArtifactKind::KernelExchangeBundle,
                bytes,
                "demo-kernel",
                None,
            );
            assert!(matches!(result, Err(ReleasePublishError::Metadata(_))));
        }
    }

    #[test]
    fn only_a_kernel_bundle_carries_the_kernel_manifest_digest() {
        for (kind, sidecar) in [
            (ArtifactKind::ComponentArtifact, Some(&b"component: {}"[..])),
            (ArtifactKind::ConformanceFixture, None),
        ] {
            let built = build_artifact_manifest(kind, b"bytes", "demo", sidecar).unwrap();
            let annotations = built.manifest.annotations.unwrap();
            assert!(!annotations.contains_key(KERNEL_MANIFEST_DIGEST_ANNOTATION));
        }
    }

    #[test]
    fn kernel_bundle_bytes_that_do_not_look_like_gzip_are_rejected() {
        // MAG-09: a declared +tar+gzip format must actually be gzip.
        let result = build_artifact_manifest(
            ArtifactKind::KernelExchangeBundle,
            b"not actually gzip-compressed bytes",
            "demo-kernel",
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn conformance_fixture_layer_uses_the_conformance_media_type() {
        let built = build_artifact_manifest(
            ArtifactKind::ConformanceFixture,
            br#"{"passed":true}"#,
            "demo-conformance",
            None,
        )
        .unwrap();
        assert_eq!(
            built.manifest.layers[0].media_type,
            "application/vnd.magnetar.conformance.v1+json"
        );
    }

    #[test]
    fn manifest_digest_is_stable_across_repeated_construction() {
        let first = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"same bytes",
            "x",
            Some(b"same manifest"),
        )
        .unwrap();
        let second = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"same bytes",
            "x",
            Some(b"same manifest"),
        )
        .unwrap();
        assert_eq!(first.manifest_digest, second.manifest_digest);
        assert_eq!(first.layer_digest, second.layer_digest);
    }

    #[test]
    fn different_bytes_produce_a_different_layer_digest() {
        let a = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"bytes-a",
            "x",
            Some(b"manifest"),
        )
        .unwrap();
        let b = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"bytes-b",
            "x",
            Some(b"manifest"),
        )
        .unwrap();
        assert_ne!(a.layer_digest, b.layer_digest);
        assert_ne!(a.manifest_digest, b.manifest_digest);
    }

    #[test]
    fn digest_sha256_has_the_sha256_prefix() {
        assert!(digest_sha256(b"anything").starts_with("sha256:"));
    }

    #[test]
    fn component_artifact_without_a_manifest_sidecar_is_rejected() {
        // MAG-08: a Component OCI package without its manifest sidecar
        // cannot be reconstructed from OCI alone -- this must fail
        // closed, not silently publish an incomplete package.
        let result = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"fake wasm bytes",
            "demo",
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn non_component_kind_with_a_manifest_sidecar_is_rejected() {
        let result = build_artifact_manifest(
            ArtifactKind::KernelExchangeBundle,
            b"fake tar+zstd bytes",
            "demo-kernel",
            Some(b"unexpected manifest"),
        );
        assert!(result.is_err());
    }

    #[test]
    fn component_manifest_sidecar_is_embedded_as_its_own_layer_with_the_right_media_type() {
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"fake wasm bytes",
            "demo",
            Some(b"component: {}\n"),
        )
        .unwrap();
        assert_eq!(built.manifest.layers.len(), 2);
        assert_eq!(
            built.manifest.layers[1].media_type,
            "application/vnd.magnetar.component-manifest.v1+yaml"
        );
        assert_eq!(
            built.manifest.layers[1].digest,
            digest_sha256(b"component: {}\n")
        );
        assert_eq!(
            built.component_manifest_digest,
            Some(digest_sha256(b"component: {}\n"))
        );
    }

    #[test]
    fn existing_artifact_manifests_serialize_without_the_referrer_fields() {
        // The additive artifactType/subject fields must not change what
        // existing manifests serialize to -- a changed byte would mean a
        // changed digest for every artifact built from the same inputs.
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            b"fake wasm bytes",
            "demo",
            Some(b"component: {}\n"),
        )
        .unwrap();
        let json = String::from_utf8(built.manifest_bytes.clone()).unwrap();
        assert!(!json.contains("artifactType"));
        assert!(!json.contains("subject"));
        assert!(built.manifest.artifact_type.is_none());
        assert!(built.manifest.subject.is_none());

        // And they deserialize back to None, so old serialized manifests
        // remain readable by the new struct shape.
        let reparsed: OciManifest = serde_json::from_slice(&built.manifest_bytes).unwrap();
        assert_eq!(reparsed, built.manifest);
        assert!(reparsed.artifact_type.is_none());
        assert!(reparsed.subject.is_none());
    }

    #[test]
    fn evidence_referrer_carries_artifact_type_subject_and_the_evidence_layer() {
        let subject = OciDescriptor {
            media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
            digest: digest_sha256(b"bundle manifest bytes"),
            size: 21,
            annotations: None,
        };
        let built = build_evidence_referrer_manifest(
            br#"{"profile":"baseline-correctness@1"}"#,
            &subject,
            "evidence-1",
        )
        .unwrap();

        assert_eq!(
            built.manifest.artifact_type.as_deref(),
            Some("application/vnd.magnetar.kernel-evidence.v1+json")
        );
        assert_eq!(built.manifest.subject, Some(subject.clone()));
        assert_eq!(built.manifest.layers.len(), 1);
        assert_eq!(
            built.manifest.layers[0].media_type,
            "application/vnd.magnetar.kernel-evidence.v1+json"
        );
        assert_eq!(
            built.manifest.layers[0].digest,
            digest_sha256(br#"{"profile":"baseline-correctness@1"}"#)
        );
        assert_eq!(built.component_manifest_digest, None);

        // The referrer fields really are in the serialized bytes a registry
        // push would record.
        let json = String::from_utf8(built.manifest_bytes.clone()).unwrap();
        assert!(
            json.contains("\"artifactType\":\"application/vnd.magnetar.kernel-evidence.v1+json\"")
        );
        assert!(json.contains("\"subject\":"));
    }

    #[test]
    fn evidence_referrer_digest_is_stable_and_subject_bound() {
        let subject_a = OciDescriptor {
            media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
            digest: digest_sha256(b"bundle manifest A"),
            size: 18,
            annotations: None,
        };
        let subject_b = OciDescriptor {
            media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
            digest: digest_sha256(b"bundle manifest B"),
            size: 18,
            annotations: None,
        };
        let evidence = br#"{"result":"passed"}"#;

        let first = build_evidence_referrer_manifest(evidence, &subject_a, "e").unwrap();
        let second = build_evidence_referrer_manifest(evidence, &subject_a, "e").unwrap();
        let other_subject = build_evidence_referrer_manifest(evidence, &subject_b, "e").unwrap();

        assert_eq!(first.manifest_digest, second.manifest_digest);
        assert_ne!(
            first.manifest_digest, other_subject.manifest_digest,
            "the same evidence describing a different bundle must get a different digest"
        );
    }

    #[test]
    fn evidence_referrer_refuses_a_malformed_subject_digest() {
        for digest in [
            "sha512:abcd",
            "sha256:abc",
            "sha256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "sha256:gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg",
        ] {
            let subject = OciDescriptor {
                media_type: OCI_IMAGE_MANIFEST_MEDIA_TYPE.to_string(),
                digest: digest.to_string(),
                size: 4,
                annotations: None,
            };
            let result = build_evidence_referrer_manifest(b"{}", &subject, "e");
            assert!(
                matches!(result, Err(ReleasePublishError::Metadata(_))),
                "malformed subject digest was accepted: {digest}"
            );
        }
    }
}
