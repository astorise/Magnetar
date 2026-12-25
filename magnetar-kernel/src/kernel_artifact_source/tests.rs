use super::*;
use std::cell::Cell;

/// A source that serves `bytes` for any digest, with a scripted size claim.
struct ScriptedSource {
    bytes: Vec<u8>,
    /// Ticks the clock advances per read, to model a slow source.
    ticks_per_read: u64,
    clock: Cell<u64>,
}

impl ScriptedSource {
    fn new(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.to_vec(),
            ticks_per_read: 0,
            clock: Cell::new(0),
        }
    }
}

impl KernelArtifactSource for ScriptedSource {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::ComponentServed
    }

    fn locator(&self) -> &str {
        "scripted://bundle"
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(vec![descriptor(self.bytes.len() as u64, None)])
    }

    fn read_chunk(
        &self,
        _manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        self.clock.set(self.clock.get() + self.ticks_per_read);
        let start = (offset as usize).min(self.bytes.len());
        let end = (start + max_bytes).min(self.bytes.len());
        Ok(self.bytes[start..end].to_vec())
    }
}

/// Returns `max_bytes + 1` bytes on every read: a contract violation.
struct OversizingSource;

impl KernelArtifactSource for OversizingSource {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::LocalPath
    }

    fn locator(&self) -> &str {
        "local://oversize"
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(vec![descriptor(4, None)])
    }

    fn read_chunk(
        &self,
        _manifest_digest: &KernelBlobDigest,
        _offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        Ok(vec![7; max_bytes + 1])
    }
}

/// A source that never ends: every read returns one byte.
struct EndlessSource;

impl KernelArtifactSource for EndlessSource {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::ComponentServed
    }

    fn locator(&self) -> &str {
        "endless"
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(Vec::new())
    }

    fn read_chunk(
        &self,
        _manifest_digest: &KernelBlobDigest,
        _offset: u64,
        _max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        Ok(vec![1])
    }
}

fn descriptor(
    declared_size: u64,
    transport: Option<KernelTransportDigest>,
) -> SourceBundleDescriptor {
    SourceBundleDescriptor {
        manifest_digest: KernelBlobDigest::sha256("a".repeat(64)),
        declared_size,
        transport_digest: transport,
    }
}

fn limits(chunk: usize, total: u64, chunks: u32, deadline: u64) -> SourceReadLimits {
    SourceReadLimits {
        chunk_bytes: chunk,
        max_total_bytes: total,
        max_chunks: chunks,
        deadline_ticks: deadline,
    }
}

fn no_clock() -> impl FnMut() -> u64 {
    || 0
}

#[test]
fn bounded_read_stages_exact_bytes_and_hashes_them() {
    let source = ScriptedSource::new(b"kernel bundle bytes");
    let staged = read_bounded_bundle(
        &source,
        &descriptor(19, None),
        &limits(4, 64, 16, 100),
        &mut no_clock(),
    )
    .expect("bounded read succeeds");
    assert_eq!(staged.bytes, b"kernel bundle bytes");
    assert_eq!(staged.chunks, 5);
    assert_eq!(
        staged.transport_digest.0,
        KernelBlobDigest::of_bytes(b"kernel bundle bytes")
    );
}

#[test]
fn declared_size_is_a_claim_checked_against_actual_bytes() {
    let source = ScriptedSource::new(b"12345678");
    let error = read_bounded_bundle(
        &source,
        &descriptor(4, None),
        &limits(4, 64, 16, 100),
        &mut no_clock(),
    )
    .expect_err("a size lie is refused");
    assert_eq!(
        error,
        SourceError::DeclaredSizeMismatch {
            declared: 4,
            observed: 8
        }
    );
}

#[test]
fn source_that_keeps_returning_bytes_past_the_quota_fails_at_the_quota() {
    // Declares 4 bytes, delivers 8, quota is 4: the probe byte exposes it.
    let source = ScriptedSource::new(b"12345678");
    let error = read_bounded_bundle(
        &source,
        &descriptor(4, None),
        &limits(4, 4, 16, 100),
        &mut no_clock(),
    )
    .expect_err("quota is enforced");
    assert_eq!(error, SourceError::QuotaExceeded { limit: 4 });
}

#[test]
fn oversized_chunk_is_rejected_before_any_byte_is_kept() {
    let error = read_bounded_bundle(
        &OversizingSource,
        &descriptor(4, None),
        &limits(4, 64, 16, 100),
        &mut no_clock(),
    )
    .expect_err("oversized chunk is refused");
    assert_eq!(
        error,
        SourceError::OversizedChunk {
            requested: 4,
            returned: 5
        }
    );
}

#[test]
fn endless_source_is_stopped_by_the_chunk_limit() {
    let error = read_bounded_bundle(
        &EndlessSource,
        &descriptor(0, None),
        &limits(1, u64::MAX, 8, u64::MAX),
        &mut no_clock(),
    )
    .expect_err("endless reads stop");
    assert_eq!(error, SourceError::ChunkLimitExceeded { limit: 8 });
}

#[test]
fn source_answering_past_the_deadline_is_cancelled() {
    let source = ScriptedSource {
        ticks_per_read: 10,
        ..ScriptedSource::new(b"0123456789abcdef")
    };
    let error = read_bounded_bundle(
        &source,
        &descriptor(16, None),
        &limits(4, 64, 16, 25),
        &mut || source.clock.get(),
    )
    .expect_err("deadline is enforced");
    assert_eq!(error, SourceError::DeadlineExceeded { deadline_ticks: 25 });
}

#[test]
fn wrong_pinned_transport_digest_is_refused() {
    let source = ScriptedSource::new(b"payload");
    let pinned = KernelTransportDigest(KernelBlobDigest::of_bytes(b"other payload"));
    let error = read_bounded_bundle(
        &source,
        &descriptor(7, Some(pinned)),
        &limits(4, 64, 16, 100),
        &mut no_clock(),
    )
    .expect_err("transport pin is checked");
    assert_eq!(error, SourceError::TransportDigestMismatch);
}

#[test]
fn failed_read_cancels_the_transaction_and_stages_nothing() {
    use crate::kernel_artifact_ingestion::{
        IngestionQuotas, IngestionState, IngestionTransactionIdAllocator, ObservedIngestionSource,
    };
    let mut allocator = IngestionTransactionIdAllocator::default();
    let mut transaction = KernelIngestionTransaction::new(
        allocator.allocate(),
        ObservedIngestionSource::ExternalArtifactSource,
        "policy-v1",
        IngestionQuotas::default(),
    );
    let result = stage_bounded_bundle(
        &mut transaction,
        &EndlessSource,
        &descriptor(0, None),
        &limits(1, u64::MAX, 3, u64::MAX),
        &mut no_clock(),
    );
    assert!(result.is_err());
    assert_eq!(transaction.state, IngestionState::Cancelled);
}

#[test]
fn successful_read_moves_the_transaction_to_staged() {
    use crate::kernel_artifact_ingestion::{
        IngestionQuotas, IngestionState, IngestionTransactionIdAllocator, ObservedIngestionSource,
    };
    let mut allocator = IngestionTransactionIdAllocator::default();
    let mut transaction = KernelIngestionTransaction::new(
        allocator.allocate(),
        ObservedIngestionSource::LocalTooling,
        "policy-v1",
        IngestionQuotas::default(),
    );
    let source = ScriptedSource::new(b"abc");
    stage_bounded_bundle(
        &mut transaction,
        &source,
        &descriptor(3, None),
        &limits(2, 64, 8, 100),
        &mut no_clock(),
    )
    .expect("staged");
    assert_eq!(transaction.state, IngestionState::Staged);
}

#[test]
fn locators_outside_the_source_authority_are_refused() {
    let authority = ArtifactSourceAuthority {
        authorized_prefixes: BTreeSet::from(["/srv/kernels/".to_owned()]),
        ..ArtifactSourceAuthority::default()
    };
    assert!(
        authorize_source_locator(
            KernelArtifactSourceKind::LocalPath,
            "/srv/kernels/a.tar",
            &authority
        )
        .is_ok()
    );
    assert_eq!(
        authorize_source_locator(
            KernelArtifactSourceKind::OciLocator,
            "oci://evil.example/kernel",
            &authority
        ),
        Err(SourceError::Unauthorized {
            locator: "oci://evil.example/kernel".into()
        })
    );
    // Component-served bytes need no locator authority: the Component is
    // authorized by the deployment that loaded it.
    assert!(
        authorize_source_locator(
            KernelArtifactSourceKind::ComponentServed,
            "anything",
            &ArtifactSourceAuthority::default()
        )
        .is_ok()
    );
}

#[test]
fn a_locator_cannot_leave_its_authorized_prefix() {
    let authorized = |prefix: &str, locator: &str| {
        let authority = ArtifactSourceAuthority {
            authorized_prefixes: BTreeSet::from([prefix.to_owned()]),
            ..ArtifactSourceAuthority::default()
        };
        authorize_source_locator(KernelArtifactSourceKind::LocalPath, locator, &authority).is_ok()
    };
    for prefix in ["/srv/kernels", "/srv/kernels/"] {
        assert!(authorized(prefix, "/srv/kernels/a.tar"));
        assert!(authorized(prefix, "/srv/kernels/v1..2/a.tar"));
        for escape in [
            "/srv/kernels-other/a.tar",
            "/srv/kernels/../other/a.tar",
            "/srv/kernels/x/..",
            "/srv/kernels/%2e%2E/other/a.tar",
            "/srv/kernels/..%2Fother/a.tar",
            "/srv/kernels/..\\other\\a.tar",
        ] {
            assert!(!authorized(prefix, escape), "{prefix} let {escape} through");
        }
    }
    assert!(authorized(
        "oci://registry.internal/k",
        "oci://registry.internal/k"
    ));
    assert!(authorized(
        "oci://registry.internal/k:",
        "oci://registry.internal/k:v1"
    ));
    assert!(!authorized(
        "oci://registry.internal",
        "oci://registry.internal@evil.example/k"
    ));
    assert!(!authorized("", "/srv/kernels/a.tar"));
}

#[test]
fn transport_digest_does_not_change_the_bundle_identity() {
    let manifest = KernelManifestV1::default();
    let identity = KernelBundleIdentity::from_manifest(&manifest);
    // Two packagings of the same manifest: different transport digests,
    // one identity, because identity is derived from the manifest alone.
    let first = KernelTransportDigest(KernelBlobDigest::of_bytes(b"archive one"));
    let second = KernelTransportDigest(KernelBlobDigest::of_bytes(b"archive two"));
    assert_ne!(first, second);
    assert_eq!(identity, KernelBundleIdentity::from_manifest(&manifest));
    assert_eq!(
        identity.key(),
        KernelBundleIdentity::from_manifest(&manifest).key()
    );
}

#[test]
fn bundle_identity_names_the_manifest_and_its_blobs() {
    let manifest = KernelManifestV1::default();
    let identity = KernelBundleIdentity::from_manifest(&manifest);
    assert_eq!(identity.manifest_digest(), &manifest.digest());
    assert_eq!(identity.blob_digests().count(), 0);
    assert!(identity.key().starts_with("bundle:sha256:"));
}

#[test]
fn bundle_identity_includes_the_referenced_blob_digests() {
    use crate::kernel_artifact_manifest::{
        KernelArtifactFormat, KernelBlobDescriptor, KernelBlobRole, KernelManifestArtifact,
    };
    let manifest_with = |blob: &KernelBlobDigest| KernelManifestV1 {
        artifacts: vec![KernelManifestArtifact::new(KernelBlobDescriptor::new(
            KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
            KernelArtifactFormat::new("nvidia", "cubin"),
            blob.clone(),
            11,
        ))],
        ..KernelManifestV1::new()
    };
    let blob = KernelBlobDigest::of_bytes(b"cubin-bytes");
    let identity = KernelBundleIdentity::from_manifest(&manifest_with(&blob));
    assert_eq!(identity.blob_digests().collect::<Vec<_>>(), vec![&blob]);
    assert!(
        identity
            .key()
            .ends_with(&format!("+{}", signed_digest_string(&blob)))
    );
    // Another blob under the same format is another bundle.
    let other = KernelBlobDigest::of_bytes(b"other-cubin-bytes");
    let other_identity = KernelBundleIdentity::from_manifest(&manifest_with(&other));
    assert_ne!(identity, other_identity);
    assert_ne!(identity.key(), other_identity.key());
}

#[test]
fn component_served_is_the_only_kind_without_locator_authority_besides_cache() {
    for kind in [
        KernelArtifactSourceKind::ComponentServed,
        KernelArtifactSourceKind::Cache,
    ] {
        assert!(!kind.requires_source_authority(), "{}", kind.id());
    }
    for kind in [
        KernelArtifactSourceKind::LocalPath,
        KernelArtifactSourceKind::OciLocator,
    ] {
        assert!(kind.requires_source_authority(), "{}", kind.id());
    }
}
