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

    /// An identity written out by deployment configuration (a pin), from the
    /// digests a bundle is published with. It names a bundle and grants
    /// nothing.
    pub fn from_digests(
        manifest_digest: KernelBlobDigest,
        blob_digests: impl IntoIterator<Item = KernelBlobDigest>,
    ) -> Self {
        Self {
            manifest_digest,
            blob_digests: blob_digests.into_iter().collect(),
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
mod tests;
