//! Kernel Artifact Sources: where Kernel Exchange Bundle bytes come from, and
//! the bounded gateway read loop that stages them.
//!
//! Implements `openspec/changes/define-kernel-artifact-sources` tasks 1.1 to
//! 1.3. A source describes bundles and serves chunked reads; it never grants
//! trust, and it never redirects the Runtime: the gateway owns the loop, so
//! every bound (chunk size, cumulative quota, chunk count, deadline, declared
//! size) is enforced by the Runtime whatever the source claims. Staged bytes
//! then enter the existing [`KernelIngestionTransaction`], whose validation is
//! unchanged.
//!
//! Four identities are kept apart: the manifest digest, each blob digest, the
//! bundle identity ([`KernelBundleIdentity`]: manifest digest plus the blob
//! digests the manifest references) and the transport digest
//! ([`KernelTransportDigest`], audit only).

use std::{collections::BTreeSet, error::Error, fmt};

use sha2::{Digest, Sha256};

use crate::kernel_artifact_ingestion::{
    ArtifactSourceAuthority, IngestionError, KernelIngestionTransaction,
};
use crate::kernel_artifact_manifest::{KernelBlobDigest, KernelManifestV1};

/// The kinds of Kernel Artifact Source named by the accelerator packages RFC.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KernelArtifactSourceKind {
    /// Bytes served by a `kernel-package` Component (lot 2 specifies the export).
    ComponentServed,
    /// A local file or directory, reached only through an operator authority.
    LocalPath,
    /// An OCI locator, reached only through an operator authority.
    OciLocator,
    /// An entry of the Runtime's own kernel cache.
    Cache,
}

impl KernelArtifactSourceKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::ComponentServed => "component-served",
            Self::LocalPath => "local-path",
            Self::OciLocator => "oci-locator",
            Self::Cache => "cache",
        }
    }

    /// Whether reaching this kind needs an operator-configured
    /// [`ArtifactSourceAuthority`] entry. A Component is authorized by the
    /// deployment that loaded it, and the cache is the Runtime's own storage.
    pub const fn requires_source_authority(self) -> bool {
        matches!(self, Self::LocalPath | Self::OciLocator)
    }
}

/// Checks that a locator may be read. Implements "OCI and local sources are
/// reached only through `ArtifactSourceAuthority`" (tasks 1.2): an empty
/// authority authorizes nothing, and a locator a source names on its own
/// authority is never followed.
pub fn authorize_source_locator(
    kind: KernelArtifactSourceKind,
    locator: &str,
    authority: &ArtifactSourceAuthority,
) -> Result<(), SourceError> {
    if kind.requires_source_authority() && !authority.is_authorized(locator) {
        return Err(SourceError::Unauthorized {
            locator: locator.to_owned(),
        });
    }
    Ok(())
}

/// One bundle a source offers. `declared_size` is a claim: the gateway
/// verifies it against the bytes it actually reads. `transport_digest`, when
/// the deployment pins one, is checked against the bytes as transported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceBundleDescriptor {
    pub manifest_digest: KernelBlobDigest,
    pub declared_size: u64,
    pub transport_digest: Option<KernelTransportDigest>,
}

/// The read contract a Kernel Artifact Source satisfies. The source exposes
/// descriptors and chunked reads only: no handle, path, URL or credential
/// the Runtime would follow on the source's own authority.
pub trait KernelArtifactSource {
    fn kind(&self) -> KernelArtifactSourceKind;

    /// The locator checked against an [`ArtifactSourceAuthority`] when
    /// [`KernelArtifactSourceKind::requires_source_authority`] holds.
    fn locator(&self) -> &str;

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError>;

    /// Returns at most `max_bytes` bytes starting at `offset`. An empty vector
    /// means the end of the bundle. Returning more than `max_bytes` is a
    /// contract violation that the gateway rejects.
    fn read_chunk(
        &self,
        manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError>;
}

/// Bounds the Runtime enforces on every source read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceReadLimits {
    /// Largest chunk the gateway requests.
    pub chunk_bytes: usize,
    /// Cumulative byte quota, whatever the declared size says.
    pub max_total_bytes: u64,
    /// Maximum number of non-empty chunks.
    pub max_chunks: u32,
    /// Ticks, measured by the caller's clock, after which the read is cancelled.
    pub deadline_ticks: u64,
}

impl Default for SourceReadLimits {
    fn default() -> Self {
        Self {
            chunk_bytes: 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_chunks: 4096,
            deadline_ticks: 10_000,
        }
    }
}

/// Bytes the gateway read and hashed. The transport digest is the SHA-256 of
/// these bytes as transported; it identifies one packaging, never trust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedSourceBytes {
    pub bytes: Vec<u8>,
    pub transport_digest: KernelTransportDigest,
    pub chunks: u32,
}

/// Reads one bundle under `limits`, hashing progressively. Nothing from a
/// chunk is kept if that chunk breaks a bound. `clock` returns the current
/// tick; the deadline is measured from its first call.
pub fn read_bounded_bundle(
    source: &dyn KernelArtifactSource,
    descriptor: &SourceBundleDescriptor,
    limits: &SourceReadLimits,
    clock: &mut dyn FnMut() -> u64,
) -> Result<StagedSourceBytes, SourceError> {
    let start = clock();
    let mut hasher = Sha256::new();
    let mut bytes = Vec::new();
    let mut chunks: u32 = 0;
    let mut offset: u64 = 0;
    loop {
        if clock().saturating_sub(start) >= limits.deadline_ticks {
            return Err(SourceError::DeadlineExceeded {
                deadline_ticks: limits.deadline_ticks,
            });
        }
        if chunks >= limits.max_chunks {
            return Err(SourceError::ChunkLimitExceeded {
                limit: limits.max_chunks,
            });
        }
        // Once the quota is spent, probe with one byte: any byte means the
        // source keeps going past the quota, an empty read means it ended.
        let remaining = limits.max_total_bytes.saturating_sub(offset);
        let probing = remaining == 0;
        let requested = if probing {
            1
        } else {
            usize::try_from(remaining)
                .unwrap_or(usize::MAX)
                .min(limits.chunk_bytes)
        };
        let chunk = source.read_chunk(&descriptor.manifest_digest, offset, requested)?;
        if chunk.len() > requested {
            return Err(SourceError::OversizedChunk {
                requested,
                returned: chunk.len(),
            });
        }
        if chunk.is_empty() {
            break;
        }
        if probing {
            return Err(SourceError::QuotaExceeded {
                limit: limits.max_total_bytes,
            });
        }
        chunks += 1;
        offset += chunk.len() as u64;
        hasher.update(&chunk);
        bytes.extend_from_slice(&chunk);
    }
    if offset != descriptor.declared_size {
        return Err(SourceError::DeclaredSizeMismatch {
            declared: descriptor.declared_size,
            observed: offset,
        });
    }
    let transport_digest =
        KernelTransportDigest(KernelBlobDigest::sha256(hex_digest(&hasher.finalize())));
    if let Some(pinned) = &descriptor.transport_digest
        && *pinned != transport_digest
    {
        return Err(SourceError::TransportDigestMismatch);
    }
    Ok(StagedSourceBytes {
        bytes,
        transport_digest,
        chunks,
    })
}

/// Reads a bundle and stages it into `transaction` (`Created` to `Staged`).
/// The staged bytes are then handed to the existing ingestion validation.
/// Any failure cancels the transaction, which discards its staged bytes.
pub fn stage_bounded_bundle(
    transaction: &mut KernelIngestionTransaction,
    source: &dyn KernelArtifactSource,
    descriptor: &SourceBundleDescriptor,
    limits: &SourceReadLimits,
    clock: &mut dyn FnMut() -> u64,
) -> Result<StagedSourceBytes, SourceError> {
    transaction
        .mark_receiving()
        .map_err(SourceError::Ingestion)?;
    let staged = match read_bounded_bundle(source, descriptor, limits, clock) {
        Ok(staged) => staged,
        Err(error) => {
            let _ = transaction.cancel();
            return Err(error);
        }
    };
    if let Err(error) = transaction
        .quotas
        .check_staging_bytes(staged.bytes.len() as u64)
    {
        let _ = transaction.cancel();
        return Err(SourceError::Ingestion(error));
    }
    transaction.mark_staged().map_err(SourceError::Ingestion)?;
    Ok(staged)
}

/// The transport digest: the SHA-256 of one packaging (an archive or an OCI
/// manifest) of a bundle. Recorded for audit. It is not an input to
/// [`KernelBundleIdentity`], trust or cache selection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct KernelTransportDigest(pub KernelBlobDigest);

/// The logical identity of a bundle: the manifest digest and the set of blob
/// digests the manifest references. Trust, cache, registry and audit records
/// key on it. It is derived from the manifest alone, so repacking the same
/// manifest and blobs keeps the identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct KernelBundleIdentity {
    manifest_digest: KernelBlobDigest,
    blob_digests: BTreeSet<KernelBlobDigest>,
}

impl KernelBundleIdentity {
    pub fn from_manifest(manifest: &KernelManifestV1) -> Self {
        Self {
            manifest_digest: manifest.digest(),
            blob_digests: manifest
                .artifacts
                .iter()
                .map(|artifact| artifact.blob.digest.clone())
                .collect(),
        }
    }

    pub fn manifest_digest(&self) -> &KernelBlobDigest {
        &self.manifest_digest
    }

    pub fn blob_digests(&self) -> impl Iterator<Item = &KernelBlobDigest> {
        self.blob_digests.iter()
    }

    /// A stable key: `bundle:<manifest digest>` followed by the blob digests.
    pub fn key(&self) -> String {
        let mut key = format!("bundle:{}", signed_digest_string(&self.manifest_digest));
        for blob in &self.blob_digests {
            key.push('+');
            key.push_str(&signed_digest_string(blob));
        }
        key
    }
}

/// The string form of a digest that a publisher signs, e.g. `sha256:<hex>`.
/// Components sign the same `algorithm:value` form.
pub fn signed_digest_string(digest: &KernelBlobDigest) -> String {
    format!("{}:{}", digest.algorithm, digest.value)
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Structured failures of the source contract. Each names what was refused,
/// never the bytes themselves.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceError {
    Unauthorized { locator: String },
    Unavailable { reason: String },
    OversizedChunk { requested: usize, returned: usize },
    QuotaExceeded { limit: u64 },
    ChunkLimitExceeded { limit: u32 },
    DeadlineExceeded { deadline_ticks: u64 },
    DeclaredSizeMismatch { declared: u64, observed: u64 },
    TransportDigestMismatch,
    Ingestion(IngestionError),
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthorized { locator } => {
                write!(f, "kernel source locator is not authorized: {locator}")
            }
            Self::Unavailable { reason } => write!(f, "kernel source unavailable: {reason}"),
            Self::OversizedChunk {
                requested,
                returned,
            } => write!(
                f,
                "kernel source returned {returned} bytes for a {requested}-byte request"
            ),
            Self::QuotaExceeded { limit } => {
                write!(
                    f,
                    "kernel source exceeded the cumulative quota of {limit} bytes"
                )
            }
            Self::ChunkLimitExceeded { limit } => {
                write!(f, "kernel source exceeded the chunk limit of {limit}")
            }
            Self::DeadlineExceeded { deadline_ticks } => {
                write!(
                    f,
                    "kernel source read passed its deadline of {deadline_ticks} ticks"
                )
            }
            Self::DeclaredSizeMismatch { declared, observed } => write!(
                f,
                "kernel source declared {declared} bytes but delivered {observed}"
            ),
            Self::TransportDigestMismatch => {
                write!(
                    f,
                    "kernel bundle transport digest does not match the pinned value"
                )
            }
            Self::Ingestion(error) => {
                write!(f, "kernel ingestion refused the staged bytes: {error}")
            }
        }
    }
}

impl Error for SourceError {}

#[cfg(test)]
mod tests {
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
            IngestionQuotas, IngestionState, IngestionTransactionIdAllocator,
            ObservedIngestionSource,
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
            IngestionQuotas, IngestionState, IngestionTransactionIdAllocator,
            ObservedIngestionSource,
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
}
