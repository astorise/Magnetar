//! Asynchronous, Provider-backed bounded weight streaming for
//! `operate-budgeted-weight-residency` (D04 task 4.1).
//!
//! This module is the real execution path behind the simulated planner in
//! [`crate::weight_streaming`]. Where that module's I/O is synchronous and its
//! profile support is a test flag, here:
//!
//! - Streaming support is **derived from the Provider's own
//!   [`ProviderMetadata`]** ([`derive_stream_support`]): an `Upload` data
//!   movement declaring f32, contiguous (dense) layouts, raw-byte host
//!   encoding and host staging. Any gap is refused by name, before any read.
//! - Reads stay inside the authorized, validated artifact boundary and use
//!   **exact production payload semantics**: every layer carries the caller-
//!   supplied payload identity and its exact declared offset/length, and the
//!   worker builds the real [`ProductionPayloadRange`] from those values.
//!   A source that can `map_payload` is read in bounded chunks at relative
//!   offsets through the mapping; otherwise exactly ONE whole-range
//!   `read_payload` call is made. Length and SHA-256 are always verified by
//!   this module itself, and the manifest digest is declared to the source.
//! - Host staging and device buffers are **real [`MemoryManager`]
//!   allocations** (`TransferStaging` on the host, `ModelArtifact` provider-
//!   owned for the device), admitted at each scheduled `Load` and held until
//!   the worker has been joined and the consumer has finished.
//! - Prefetch is **real asynchronous overlap**: each `Load` spawns a worker
//!   thread that reads, verifies and writes the range into the Provider's
//!   storage through [`ProviderExecutionApi::write_tensor_value`] while the
//!   main thread keeps scheduling. `std::thread` only; no async runtime.
//! - The Provider's execution API must explicitly declare
//!   [`ProviderExecutionApi::supports_host_tensor_weight_streaming`]; the
//!   default no-op write is never trusted, and a Provider that has not opted
//!   in is refused before any read.
//! - A consumer only ever sees bytes **read back out of Provider storage**
//!   ([`ProviderExecutionApi::read_tensor_value`]) and re-verified against the
//!   manifest digest and length.
//! - Cancellation and every failure path join all workers **before**
//!   releasing any allocation or Provider storage, and never publish
//!   unverified bytes.
//!
//! Honest limits: the only Provider this is exercised against here is the
//! Reference CPU (host-memory storage standing in for device memory). This is
//! a correctness and accounting path, not a performance measurement, and it
//! makes no CUDA, production-qualification or quality claim. On targets
//! without thread support (wasm32) the worker spawn fails and the run refuses
//! with a structured [`AsyncStreamError::WorkerSpawn`] before any read.

use crate::ModelDigest;
use crate::affinity::ProviderBinding;
use crate::compute::{
    ComputeDType, ComputeDataMovementKind, ComputeLayout, HostBufferEncoding, TensorResourceId,
};
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryAllocationRequest,
    MemoryError, MemoryManager, MemoryPlacement,
};
use crate::production_model_ingestion::{ProductionArtifactPayloadSource, ProductionPayloadRange};
use crate::provider::{ProviderExecutionApi, ProviderMetadata, TensorValue};
use crate::scheduler::ProviderExecutionError;
use crate::tensor::HostTensor;
use crate::weight_residency::{
    BufferError, BufferLease, BufferState, LoadOutcome, RangeAuthorization, RangeRequest,
    StagedBuffer, StreamError, validate_range,
};
use crate::weight_streaming::{
    ArtifactManifest, LayerConsumer, MAX_PREFETCH_DEPTH, RunState, StreamAction, StreamBudget,
    StreamClass,
};
use magnetar_core::CompletionTokenId;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;

/// Unique ordinal per run, so worker tensor ids never collide inside one
/// Provider's storage across runs.
static NEXT_RUN_ORDINAL: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why an asynchronous weight stream was refused or failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsyncStreamError {
    /// No Provider with this name is registered on the Runtime.
    UnknownProvider {
        provider: String,
    },
    /// The Provider declares streaming support but exposes no execution API
    /// to move bytes through.
    NoExecutionApi {
        provider: String,
    },
    /// The Provider's own metadata does not declare the required support.
    Unsupported {
        provider: String,
        operation: &'static str,
    },
    /// The Provider's execution API does not implement the host-tensor
    /// weight-streaming path (its default write is a no-op that reports
    /// success); refused before any read.
    ExecutionUnsupported {
        provider: String,
    },
    ZeroBudget,
    InvalidPrefetchDepth {
        depth: u32,
    },
    NoLayers,
    /// A layer carries no payload identity for the production payload source
    /// to look up.
    EmptyIdentity {
        layer: usize,
    },
    UnvalidatedDigest {
        layer: usize,
    },
    /// The Reference CPU profile moves f32 values; a range that is not a
    /// whole number of f32 values cannot be streamed through it.
    NotF32Aligned {
        layer: usize,
        len: u64,
    },
    Range {
        layer: usize,
        error: StreamError,
    },
    OutOfOrder {
        layer: usize,
    },
    Overlap {
        layer: usize,
    },
    OverBudget {
        layer: usize,
        class: StreamClass,
        needed: u64,
        budget: u64,
    },
    NoLoadableLayer {
        layer: usize,
    },
    Arithmetic,
    Buffer(BufferError),
    /// A real MemoryManager admission or release failed.
    Memory {
        layer: usize,
        error: MemoryError,
    },
    /// The verified artifact read failed inside a worker.
    Read {
        layer: usize,
        error: StreamError,
    },
    /// The Provider's own storage write, readback or release failed.
    Provider {
        layer: usize,
        error: ProviderExecutionError,
    },
    /// The verified bytes could not be shaped into the profile's f32 tensor.
    WorkerShape {
        layer: usize,
        reason: String,
    },
    WorkerPanicked {
        layer: usize,
    },
    WorkerSpawn {
        layer: usize,
        reason: String,
    },
    /// The Provider holds nothing under the id the worker wrote to.
    ReadbackMissing {
        layer: usize,
    },
    /// The Provider declined to materialize the stored bytes to the host.
    ReadbackDeclined {
        layer: usize,
    },
    ReadbackLength {
        layer: usize,
        expected: u64,
        actual: u64,
    },
    /// The bytes read back from Provider storage do not match the manifest
    /// digest; they are dropped, never published.
    ReadbackDigestMismatch {
        layer: usize,
    },
    ConsumerFailed {
        layer: usize,
        reason: String,
    },
    /// The run was cancelled or aborted; it takes no further steps.
    RunEnded,
}

impl fmt::Display for AsyncStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProvider { provider } => {
                write!(f, "provider '{provider}' is not registered")
            }
            Self::NoExecutionApi { provider } => {
                write!(
                    f,
                    "provider '{provider}' exposes no execution API for streaming"
                )
            }
            Self::ExecutionUnsupported { provider } => {
                write!(
                    f,
                    "provider '{provider}' execution API does not implement host-tensor weight streaming; refused before any read"
                )
            }
            Self::Unsupported {
                provider,
                operation,
            } => {
                write!(
                    f,
                    "provider '{provider}' does not declare {operation}; refused before any read"
                )
            }
            Self::ZeroBudget => write!(f, "device and host staging budgets must be non-zero"),
            Self::InvalidPrefetchDepth { depth } => {
                write!(
                    f,
                    "prefetch depth {depth} is outside 1..={MAX_PREFETCH_DEPTH}"
                )
            }
            Self::NoLayers => write!(f, "a stream needs at least one layer"),
            Self::EmptyIdentity { layer } => {
                write!(f, "layer {layer} has no payload identity")
            }
            Self::UnvalidatedDigest { layer } => {
                write!(f, "layer {layer} has no validated manifest digest")
            }
            Self::NotF32Aligned { layer, len } => {
                write!(
                    f,
                    "layer {layer} length {len} is not a whole number of f32 values"
                )
            }
            Self::Range { layer, error } => write!(f, "layer {layer} range refused: {error}"),
            Self::OutOfOrder { layer } => write!(f, "layer {layer} starts before its predecessor"),
            Self::Overlap { layer } => write!(f, "layer {layer} overlaps its predecessor"),
            Self::OverBudget {
                layer,
                class,
                needed,
                budget,
            } => write!(
                f,
                "layer {layer} needs {needed} {class:?} bytes over a budget of {budget}"
            ),
            Self::NoLoadableLayer { layer } => write!(f, "layer {layer} cannot be loaded"),
            Self::Arithmetic => write!(f, "byte accounting overflowed"),
            Self::Buffer(error) => write!(f, "staged buffer: {error}"),
            Self::Memory { layer, error } => {
                write!(f, "layer {layer} memory admission failed: {error}")
            }
            Self::Read { layer, error } => write!(f, "layer {layer} read refused: {error}"),
            Self::Provider { layer, error } => {
                write!(f, "layer {layer} provider storage failed: {error}")
            }
            Self::WorkerShape { layer, reason } => {
                write!(
                    f,
                    "layer {layer} verified bytes are not streamable: {reason}"
                )
            }
            Self::WorkerPanicked { layer } => write!(f, "layer {layer} worker thread panicked"),
            Self::WorkerSpawn { layer, reason } => {
                write!(f, "layer {layer} worker thread could not start: {reason}")
            }
            Self::ReadbackMissing { layer } => {
                write!(
                    f,
                    "layer {layer} provider storage holds nothing to read back"
                )
            }
            Self::ReadbackDeclined { layer } => {
                write!(f, "layer {layer} provider declined host readback")
            }
            Self::ReadbackLength {
                layer,
                expected,
                actual,
            } => write!(
                f,
                "layer {layer} readback length {actual} does not match the expected {expected}"
            ),
            Self::ReadbackDigestMismatch { layer } => {
                write!(
                    f,
                    "layer {layer} readback bytes do not match the manifest digest"
                )
            }
            Self::ConsumerFailed { layer, reason } => {
                write!(f, "consumer of layer {layer} failed: {reason}")
            }
            Self::RunEnded => write!(f, "stream run has ended"),
        }
    }
}

impl std::error::Error for AsyncStreamError {}

// ---------------------------------------------------------------------------
// Support derived from Provider metadata
// ---------------------------------------------------------------------------

/// The streaming support a Provider declares about itself, derived from its
/// [`ProviderMetadata`] -- never from a caller-supplied flag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderStreamSupport {
    provider: String,
}

impl ProviderStreamSupport {
    pub fn provider(&self) -> &str {
        &self.provider
    }
}

/// Derives bounded-streaming support from the Provider's own metadata: an
/// `Upload` data movement that declares f32, contiguous (dense) layouts,
/// raw-byte host encoding and host staging. Anything less is refused by name
/// before any read happens.
pub fn derive_stream_support(
    metadata: &ProviderMetadata,
) -> Result<ProviderStreamSupport, AsyncStreamError> {
    let provider = metadata.name.clone();
    let unsupported = |operation: &'static str| AsyncStreamError::Unsupported {
        provider: provider.clone(),
        operation,
    };
    let Some(upload) = metadata
        .compute_data_movement_support
        .get(&ComputeDataMovementKind::Upload)
    else {
        return Err(unsupported("host-to-device upload movement"));
    };
    if !upload.dtypes.contains(&ComputeDType::Float32) {
        return Err(unsupported("f32 upload dtype"));
    }
    if !upload.layouts.contains(&ComputeLayout::Dense) {
        return Err(unsupported("contiguous upload layout"));
    }
    if !upload
        .host_encodings
        .contains(&HostBufferEncoding::RawBytes)
    {
        return Err(unsupported("raw-byte host buffer encoding"));
    }
    if !upload.allow_host_staging {
        return Err(unsupported("host staging"));
    }
    Ok(ProviderStreamSupport { provider })
}

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

/// Host bytes one load holds at once, counted conservatively: the verified
/// byte copy (`len`), the f32 value vector `host_tensor_from_le_bytes`
/// allocates while the byte copy is still alive (`len`), and the chunk
/// buffer a mapped read fills while hashing (`min(chunk, len)`).
fn host_read_bytes(len: u64, chunk_bytes: usize) -> Result<u64, AsyncStreamError> {
    let chunk = u64::try_from(chunk_bytes)
        .map_err(|_| AsyncStreamError::Arithmetic)?
        .min(len);
    len.checked_mul(2)
        .and_then(|double| double.checked_add(chunk))
        .ok_or(AsyncStreamError::Arithmetic)
}

/// Host bytes one Provider read-back holds at once: the materialized
/// `HostTensor` clone (`len`) plus its `content_bytes` copy (`len`).
fn readback_host_bytes(len: u64) -> Result<u64, AsyncStreamError> {
    len.checked_mul(2).ok_or(AsyncStreamError::Arithmetic)
}

/// One layer's weight range inside the artifact, with the **exact payload
/// identity and declared location** a real [`ProductionArtifactPayloadSource`]
/// looks up (Safetensors-style sources resolve the identity and require the
/// range to match the tensor's full declared offset/length).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsyncLayerRange {
    pub identity: String,
    pub offset: u64,
    pub len: u64,
    /// The manifest digest; `None` means the range was never validated and is
    /// refused.
    pub sha256: Option<[u8; 32]>,
}

/// One planned layer: its exact payload identity plus the validated range.
#[derive(Clone, Debug, Eq, PartialEq)]
struct PlannedLayer {
    identity: String,
    request: RangeRequest,
}

/// A validated, admitted schedule for one Provider. Only [`plan_async_stream`]
/// builds one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsyncStreamSchedule {
    provider: String,
    manifest: ArtifactManifest,
    authorization: RangeAuthorization,
    budget: StreamBudget,
    layers: Vec<PlannedLayer>,
    actions: Vec<StreamAction>,
    buffer_count: usize,
    peak_device_bytes: u64,
    peak_host_bytes: u64,
    io_bytes: u64,
}

impl AsyncStreamSchedule {
    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub const fn manifest(&self) -> &ArtifactManifest {
        &self.manifest
    }

    pub fn actions(&self) -> &[StreamAction] {
        &self.actions
    }

    pub const fn buffer_count(&self) -> usize {
        self.buffer_count
    }

    pub const fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub const fn budget(&self) -> StreamBudget {
        self.budget
    }

    /// Largest number of device bytes the schedule holds loaded but not
    /// yet released.
    pub const fn peak_device_bytes(&self) -> u64 {
        self.peak_device_bytes
    }

    /// Largest single verified read held in host staging.
    pub const fn peak_host_bytes(&self) -> u64 {
        self.peak_host_bytes
    }

    /// Total bytes the schedule reads from the artifact.
    pub const fn io_bytes(&self) -> u64 {
        self.io_bytes
    }
}

/// Plans the streamed schedule for `layers`, in order, against the support
/// [`derive_stream_support`] derived from the Provider's metadata.
///
/// Refuses, before any read, an unauthorized or out-of-bounds range, a missing
/// payload identity or digest, a range that is not a whole number of f32
/// values, out-of-order or overlapping ranges, and a layer that cannot fit
/// the budget on its own. Loads run ahead of consumption only while the slot
/// count and the device budget allow.
pub fn plan_async_stream(
    support: &ProviderStreamSupport,
    manifest: &ArtifactManifest,
    authorization: &RangeAuthorization,
    budget: StreamBudget,
    layers: &[AsyncLayerRange],
) -> Result<AsyncStreamSchedule, AsyncStreamError> {
    if budget.device_bytes == 0 || budget.host_staging_bytes == 0 {
        return Err(AsyncStreamError::ZeroBudget);
    }
    if budget.prefetch_depth == 0 || budget.prefetch_depth > MAX_PREFETCH_DEPTH {
        return Err(AsyncStreamError::InvalidPrefetchDepth {
            depth: budget.prefetch_depth,
        });
    }
    if layers.is_empty() {
        return Err(AsyncStreamError::NoLayers);
    }

    let mut planned = Vec::with_capacity(layers.len());
    let mut previous: Option<(u64, u64)> = None;
    for (layer, range) in layers.iter().enumerate() {
        if range.identity.is_empty() {
            return Err(AsyncStreamError::EmptyIdentity { layer });
        }
        let Some(sha256) = range.sha256 else {
            return Err(AsyncStreamError::UnvalidatedDigest { layer });
        };
        if !range.len.is_multiple_of(4) {
            return Err(AsyncStreamError::NotF32Aligned {
                layer,
                len: range.len,
            });
        }
        let request = RangeRequest {
            offset: range.offset,
            len: range.len,
            sha256,
        };
        validate_range(
            &manifest.source_id,
            manifest.len_bytes,
            authorization,
            &request,
        )
        .map_err(|error| AsyncStreamError::Range { layer, error })?;
        let end = range
            .offset
            .checked_add(range.len)
            .ok_or(AsyncStreamError::Arithmetic)?;
        if let Some((previous_offset, previous_end)) = previous {
            if range.offset < previous_offset {
                return Err(AsyncStreamError::OutOfOrder { layer });
            }
            if range.offset < previous_end {
                return Err(AsyncStreamError::Overlap { layer });
            }
        }
        let host = host_read_bytes(range.len, authorization.chunk_bytes)?;
        if host > budget.host_staging_bytes {
            return Err(AsyncStreamError::OverBudget {
                layer,
                class: StreamClass::HostStaging,
                needed: host,
                budget: budget.host_staging_bytes,
            });
        }
        // The consume-time Provider read-back materializes host copies
        // (2 * len); a layer whose read-back exceeds the host budget is
        // refused here, before any read.
        let readback = readback_host_bytes(range.len)?;
        if readback > budget.host_staging_bytes {
            return Err(AsyncStreamError::OverBudget {
                layer,
                class: StreamClass::HostStaging,
                needed: readback,
                budget: budget.host_staging_bytes,
            });
        }
        if range.len > budget.device_bytes {
            return Err(AsyncStreamError::OverBudget {
                layer,
                class: StreamClass::Device,
                needed: range.len,
                budget: budget.device_bytes,
            });
        }
        previous = Some((range.offset, end));
        planned.push(PlannedLayer {
            identity: range.identity.clone(),
            request,
        });
    }

    let buffer_count = usize::try_from(budget.prefetch_depth)
        .map_err(|_| AsyncStreamError::Arithmetic)?
        .checked_add(1)
        .ok_or(AsyncStreamError::Arithmetic)?;
    let layer_count = planned.len();
    let mut free = vec![true; buffer_count];
    let mut slot_of = vec![0usize; layer_count];
    let mut actions = Vec::with_capacity(layer_count.saturating_mul(3));
    let mut resident: u64 = 0;
    let mut peak_device: u64 = 0;
    let mut peak_host: u64 = 0;
    let mut io_bytes: u64 = 0;
    let mut generation: u64 = 0;
    let mut next_load = 0usize;
    let mut next_consume = 0usize;

    while next_consume < layer_count {
        while next_load < layer_count && next_load - next_consume < buffer_count {
            let len = planned[next_load].request.len;
            let Some(buffer) = free.iter().position(|slot| *slot) else {
                break;
            };
            let Some(next_resident) = resident.checked_add(len) else {
                break;
            };
            if next_resident > budget.device_bytes {
                break;
            }
            generation = generation
                .checked_add(1)
                .ok_or(AsyncStreamError::Arithmetic)?;
            free[buffer] = false;
            slot_of[next_load] = buffer;
            resident = next_resident;
            peak_device = peak_device.max(resident);
            peak_host = peak_host.max(host_read_bytes(len, authorization.chunk_bytes)?);
            io_bytes = io_bytes
                .checked_add(len)
                .ok_or(AsyncStreamError::Arithmetic)?;
            actions.push(StreamAction::Load {
                layer: next_load,
                buffer,
                generation,
            });
            next_load += 1;
        }
        if next_load == next_consume {
            return Err(AsyncStreamError::NoLoadableLayer {
                layer: next_consume,
            });
        }
        let buffer = slot_of[next_consume];
        actions.push(StreamAction::Consume {
            layer: next_consume,
            buffer,
        });
        actions.push(StreamAction::Release {
            layer: next_consume,
            buffer,
        });
        resident = resident
            .checked_sub(planned[next_consume].request.len)
            .ok_or(AsyncStreamError::Arithmetic)?;
        free[buffer] = true;
        next_consume += 1;
    }

    Ok(AsyncStreamSchedule {
        provider: support.provider.clone(),
        manifest: manifest.clone(),
        authorization: authorization.clone(),
        budget,
        layers: planned,
        actions,
        buffer_count,
        peak_device_bytes: peak_device,
        peak_host_bytes: peak_host,
        io_bytes,
    })
}

// ---------------------------------------------------------------------------
// Worker: verified read + Provider storage write, off the main thread
// ---------------------------------------------------------------------------

/// A worker failure. `Send` so it can cross the thread boundary.
#[derive(Debug)]
enum WorkerFailure {
    Read(StreamError),
    Shape(String),
    Provider(ProviderExecutionError),
    Panicked,
}

/// The manifest digest declared to the payload source, so a real
/// implementation verifies it too (defense in depth; this module always
/// verifies length and SHA-256 itself regardless).
fn declared_digest(sha256: &[u8; 32]) -> ModelDigest {
    let hex: String = sha256.iter().map(|byte| format!("{byte:02x}")).collect();
    ModelDigest {
        algorithm: "sha256".into(),
        value: format!("sha256:{hex}"),
    }
}

/// Reads one layer's payload with exact production loader semantics and
/// verifies it here, whatever the source did:
///
/// - When the source can [`ProductionArtifactPayloadSource::map_payload`]
///   the range, the mapping is read in bounded chunks at **relative**
///   offsets and hashed as it goes.
/// - Otherwise exactly ONE whole-range [`ProductionArtifactPayloadSource::read_payload`]
///   call is made, with the range's exact declared identity, offset and
///   length -- real sources look up the identity and require the full
///   declared location, so no chunked or invented-identity reads are ever
///   issued.
///
/// The returned bytes are accepted only when their length equals the
/// declared length and their SHA-256 equals the manifest digest.
fn read_verified_payload(
    source: &Arc<dyn ProductionArtifactPayloadSource>,
    identity: &str,
    offset: u64,
    len: u64,
    sha256: &[u8; 32],
    chunk_bytes: usize,
) -> Result<Vec<u8>, StreamError> {
    let range = ProductionPayloadRange {
        identity: identity.to_string(),
        offset,
        length: len,
        digest: Some(declared_digest(sha256)),
    };
    let read_failed = |error: crate::production_model_ingestion::ProductionIngestionError| {
        StreamError::ReadFailed(error.to_string())
    };
    match source.map_payload(&range) {
        Ok(Some(mapping)) => {
            if mapping.len() != len {
                return Err(StreamError::ReadFailed(format!(
                    "mapped payload for '{identity}' holds {} bytes, not the declared {len}",
                    mapping.len()
                )));
            }
            let total = usize::try_from(len).map_err(|_| StreamError::OutOfBounds)?;
            let mut staged = Vec::with_capacity(total);
            let mut chunk = vec![0u8; chunk_bytes.min(total)];
            let mut hasher = Sha256::new();
            let mut done = 0usize;
            while done < total {
                let take = (total - done).min(chunk.len());
                let slice = &mut chunk[..take];
                // Relative offset inside the mapped range.
                mapping.read_at(done as u64, slice).map_err(read_failed)?;
                hasher.update(&*slice);
                staged.extend_from_slice(slice);
                done += take;
            }
            if hasher.finalize().as_slice() != sha256 {
                return Err(StreamError::DigestMismatch);
            }
            Ok(staged)
        }
        Ok(None) => {
            // Mapping unavailable: one exact whole-range read.
            let bytes = source.read_payload(&range).map_err(read_failed)?;
            let actual = u64::try_from(bytes.len()).map_err(|_| StreamError::OutOfBounds)?;
            if actual != len {
                return Err(StreamError::ReadFailed(format!(
                    "payload source returned {actual} bytes for the declared {len}-byte range '{identity}'"
                )));
            }
            if Sha256::digest(&bytes).as_slice() != sha256 {
                return Err(StreamError::DigestMismatch);
            }
            Ok(bytes)
        }
        Err(error) => Err(read_failed(error)),
    }
}

/// Interprets verified little-endian f32 bytes as the profile's host tensor.
fn host_tensor_from_le_bytes(bytes: &[u8]) -> Result<HostTensor, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "{} verified bytes are not a whole number of f32 values",
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let values: Vec<f32> = chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    let elements = u64::try_from(values.len()).map_err(|_| "element count overflow".to_string())?;
    HostTensor::new([elements], values).map_err(|error| error.to_string())
}

/// The worker body: build the exact [`ProductionPayloadRange`] from the
/// planned identity/offset/length, read and verify it through the payload
/// boundary, and write it into the Provider's storage. It touches no
/// MemoryManager state; the main thread admitted the accounting allocations
/// before spawning it and releases them after joining it.
fn run_load_worker(
    source: Arc<dyn ProductionArtifactPayloadSource>,
    identity: String,
    request: RangeRequest,
    chunk_bytes: usize,
    execution: Arc<dyn ProviderExecutionApi>,
    tensor_id: TensorResourceId,
) -> Result<(), WorkerFailure> {
    let bytes = read_verified_payload(
        &source,
        &identity,
        request.offset,
        request.len,
        &request.sha256,
        chunk_bytes,
    )
    .map_err(WorkerFailure::Read)?;
    let tensor = host_tensor_from_le_bytes(&bytes).map_err(WorkerFailure::Shape)?;
    execution
        .write_tensor_value(tensor_id, TensorValue::Host(tensor))
        .map_err(WorkerFailure::Provider)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

/// Per-slot state of one in-flight or settled load.
struct SlotState {
    buffer: StagedBuffer,
    layer: usize,
    generation: u64,
    load_fence: CompletionTokenId,
    tensor_id: TensorResourceId,
    host_bytes: u64,
    host_allocation: Option<MemoryAllocationId>,
    device_allocation: Option<MemoryAllocationId>,
    /// Read-back host staging admitted at consume, held during
    /// read-back + digest + consumer and released after the consumer.
    readback_allocation: Option<MemoryAllocationId>,
    readback_bytes: u64,
    worker: Option<JoinHandle<Result<(), WorkerFailure>>>,
    lease: Option<BufferLease>,
}

/// Executes an [`AsyncStreamSchedule`] one action at a time with real
/// asynchronous prefetch, real MemoryManager allocations and real Provider
/// storage movement.
///
/// A `Load` admits the host staging and device allocations, begins the
/// staged-buffer load and spawns a worker thread; it does not wait for the
/// read. A `Consume` joins that layer's worker (this is where real overlap
/// is realized), records the load fence, reads the bytes back out of Provider
/// storage, re-verifies length and digest, leases the buffer and invokes the
/// consumer. A `Release` records the synchronous consumer fence, reclaims the
/// slot only when every fence has completed, then releases the Provider
/// storage and the device allocation.
///
/// Any failure or [`Self::cancel`] aborts the run: every worker is joined
/// before any allocation or Provider storage is released, and nothing is
/// committed. Dropping a still-running run aborts it.
pub struct AsyncStreamRun<'a> {
    memory: &'a mut MemoryManager,
    provider: ProviderBinding,
    execution: Arc<dyn ProviderExecutionApi>,
    schedule: AsyncStreamSchedule,
    source: Arc<dyn ProductionArtifactPayloadSource>,
    cursor: usize,
    state: RunState,
    slots: Vec<SlotState>,
    completed: BTreeSet<CompletionTokenId>,
    committed: Vec<usize>,
    live_host_bytes: u64,
    live_device_bytes: u64,
    device_peak: u64,
    host_peak: u64,
    io_read: u64,
    /// Slots with a live worker, in load order.
    inflight: Vec<usize>,
    run_ordinal: u64,
}

impl<'a> AsyncStreamRun<'a> {
    /// Creates a run over `schedule`. `execution` must be the execution API
    /// of the Provider the schedule was planned against, and `source` the
    /// payload source for the schedule's manifest. The source is not checked
    /// against the manifest (the trait exposes no identity); the per-layer
    /// digests, declared by the caller, are the only check on the bytes.
    ///
    /// Refused before any read when the execution API has not explicitly
    /// declared [`ProviderExecutionApi::supports_host_tensor_weight_streaming`]
    /// -- its default write is a no-op that reports success, so an
    /// undeclared Provider would silently drop the uploaded bytes.
    ///
    /// Crate-visible only: external callers go through
    /// `Runtime::begin_provider_weight_stream`, which wires the correct
    /// Provider's execution API.
    pub(crate) fn new(
        memory: &'a mut MemoryManager,
        execution: Arc<dyn ProviderExecutionApi>,
        schedule: AsyncStreamSchedule,
        source: Arc<dyn ProductionArtifactPayloadSource>,
    ) -> Result<Self, AsyncStreamError> {
        if !execution.supports_host_tensor_weight_streaming() {
            return Err(AsyncStreamError::ExecutionUnsupported {
                provider: schedule.provider().to_string(),
            });
        }
        let run_ordinal = NEXT_RUN_ORDINAL.fetch_add(1, Ordering::Relaxed);
        let mut slots = Vec::with_capacity(schedule.buffer_count);
        for index in 0..schedule.buffer_count {
            let id = u64::try_from(index).map_err(|_| AsyncStreamError::Arithmetic)?;
            slots.push(SlotState {
                buffer: StagedBuffer::new(id, 1).map_err(AsyncStreamError::Buffer)?,
                layer: 0,
                generation: 0,
                load_fence: CompletionTokenId::new(0, 1),
                tensor_id: TensorResourceId::new(format!(
                    "weight-stream:{run_ordinal}:slot:{index}"
                )),
                host_bytes: 0,
                host_allocation: None,
                device_allocation: None,
                readback_allocation: None,
                readback_bytes: 0,
                worker: None,
                lease: None,
            });
        }
        let provider = ProviderBinding::new(schedule.provider());
        Ok(Self {
            memory,
            provider,
            execution,
            schedule,
            source,
            cursor: 0,
            state: RunState::Running,
            slots,
            completed: BTreeSet::new(),
            committed: Vec::new(),
            live_host_bytes: 0,
            live_device_bytes: 0,
            device_peak: 0,
            host_peak: 0,
            io_read: 0,
            inflight: Vec::new(),
            run_ordinal,
        })
    }

    pub const fn state(&self) -> RunState {
        self.state
    }

    /// Read-only view of the MemoryManager the run admits against.
    pub fn memory(&self) -> &MemoryManager {
        self.memory
    }

    /// Total live MemoryManager bytes right now (host staging + device).
    pub fn memory_used_bytes(&self) -> u64 {
        self.memory.pressure_snapshot().used_bytes
    }

    /// Host staging bytes currently held by live or unjoined workers.
    pub const fn live_host_bytes(&self) -> u64 {
        self.live_host_bytes
    }

    /// Device bytes currently held by loaded, not yet released slots. After
    /// an abort this is the device bytes whose release was refused and that
    /// therefore stay counted.
    pub const fn live_device_bytes(&self) -> u64 {
        self.live_device_bytes
    }

    /// Largest device occupancy the run observed, measured after each load.
    pub const fn device_peak(&self) -> u64 {
        self.device_peak
    }

    /// Largest live host staging occupancy the run observed.
    pub const fn host_peak(&self) -> u64 {
        self.host_peak
    }

    /// Bytes read from the artifact, counted when each load is issued.
    pub const fn io_read(&self) -> u64 {
        self.io_read
    }

    pub fn buffer_states(&self) -> Vec<BufferState> {
        self.slots.iter().map(|slot| slot.buffer.state()).collect()
    }

    /// The layers committed in order. `Some` only once the run has finished.
    pub fn committed_layers(&self) -> Option<&[usize]> {
        (self.state == RunState::Finished).then_some(self.committed.as_slice())
    }

    /// Executes the next action. Returns `None` once every action has run.
    pub fn step(
        &mut self,
        consumer: &mut LayerConsumer<'_>,
    ) -> Result<Option<StreamAction>, AsyncStreamError> {
        match self.state {
            RunState::Aborted => return Err(AsyncStreamError::RunEnded),
            RunState::Finished => return Ok(None),
            RunState::Running => {}
        }
        let Some(action) = self.schedule.actions.get(self.cursor).copied() else {
            self.state = RunState::Finished;
            return Ok(None);
        };
        let result = match action {
            StreamAction::Load {
                layer,
                buffer,
                generation,
            } => self.load(layer, buffer, generation),
            StreamAction::Consume { layer, buffer } => self.consume(layer, buffer, consumer),
            StreamAction::Release { layer, buffer } => self.release(layer, buffer),
        };
        match result {
            Ok(()) => {
                self.cursor += 1;
                Ok(Some(action))
            }
            Err(error) => {
                self.abort();
                Err(error)
            }
        }
    }

    /// Executes every remaining action.
    pub fn run(&mut self, consumer: &mut LayerConsumer<'_>) -> Result<(), AsyncStreamError> {
        while self.step(consumer)?.is_some() {}
        Ok(())
    }

    /// Cancels a running stream. Every worker is joined, every slot released
    /// and nothing committed.
    pub fn cancel(&mut self) {
        if self.state == RunState::Running {
            self.abort();
        }
    }

    fn load(
        &mut self,
        layer: usize,
        buffer: usize,
        generation: u64,
    ) -> Result<(), AsyncStreamError> {
        let planned = self
            .schedule
            .layers
            .get(layer)
            .cloned()
            .ok_or(AsyncStreamError::NoLoadableLayer { layer })?;
        let request = planned.request;
        let state = self
            .slots
            .get(buffer)
            .ok_or(AsyncStreamError::NoLoadableLayer { layer })?
            .buffer
            .state();
        if state != BufferState::Empty {
            return Err(AsyncStreamError::Buffer(BufferError::InvalidTransition {
                from: state,
                action: "load into",
            }));
        }
        let host_needed = host_read_bytes(request.len, self.schedule.authorization.chunk_bytes)?;
        // Bound live host staging to the schedule's host budget: harvest the
        // oldest inflight workers (join + release their staging) until the new
        // allocation fits. A single load always fits -- the planner checked --
        // so this terminates.
        self.make_host_room(layer, host_needed)?;

        // The staged buffer is prepared locally first, so every failure below
        // leaves the slot untouched and holds no allocation.
        let slot_id = u64::try_from(buffer).map_err(|_| AsyncStreamError::Arithmetic)?;
        let fence = CompletionTokenId::new(generation, 1);
        let mut staged =
            StagedBuffer::new(slot_id, request.len).map_err(AsyncStreamError::Buffer)?;
        staged
            .begin_load(generation, fence)
            .map_err(AsyncStreamError::Buffer)?;

        // Real MemoryManager admissions, held until safe release.
        let host_allocation = self
            .memory
            .allocate(MemoryAllocationRequest::new(
                MemoryAllocationClass::TransferStaging,
                host_needed,
                MemoryPlacement::HostOrdinary,
                MemoryAllocationOwner::Runtime,
            ))
            .map_err(|error| AsyncStreamError::Memory { layer, error })?
            .id;
        let device_allocation = match self.memory.allocate(MemoryAllocationRequest::new(
            MemoryAllocationClass::ModelArtifact,
            request.len,
            MemoryPlacement::ProviderOwnedOpaque(self.provider.clone()),
            MemoryAllocationOwner::Provider(self.provider.clone()),
        )) {
            Ok(allocation) => allocation.id,
            Err(error) => {
                let _ = self.memory.release(host_allocation);
                return Err(AsyncStreamError::Memory { layer, error });
            }
        };

        let tensor_id =
            TensorResourceId::new(format!("weight-stream:{}:{generation}", self.run_ordinal));
        // The worker builds the exact ProductionPayloadRange from the
        // planned identity and declared location -- never an invented
        // identity or a chunked read_payload.
        let worker_source = self.source.clone();
        let worker_identity = planned.identity.clone();
        let worker_request = request.clone();
        let worker_chunk_bytes = self.schedule.authorization.chunk_bytes;
        let worker_execution = self.execution.clone();
        let worker_tensor_id = tensor_id.clone();
        let worker = std::thread::Builder::new()
            .name(format!("weight-stream-{generation}"))
            .spawn(move || {
                run_load_worker(
                    worker_source,
                    worker_identity,
                    worker_request,
                    worker_chunk_bytes,
                    worker_execution,
                    worker_tensor_id,
                )
            });
        let worker = match worker {
            Ok(worker) => worker,
            Err(error) => {
                let _ = self.memory.release(host_allocation);
                let _ = self.memory.release(device_allocation);
                return Err(AsyncStreamError::WorkerSpawn {
                    layer,
                    reason: error.to_string(),
                });
            }
        };

        self.slots[buffer] = SlotState {
            buffer: staged,
            layer,
            generation,
            load_fence: fence,
            tensor_id,
            host_bytes: host_needed,
            host_allocation: Some(host_allocation),
            device_allocation: Some(device_allocation),
            readback_allocation: None,
            readback_bytes: 0,
            worker: Some(worker),
            lease: None,
        };
        self.live_host_bytes = self
            .live_host_bytes
            .checked_add(host_needed)
            .ok_or(AsyncStreamError::Arithmetic)?;
        self.live_device_bytes = self
            .live_device_bytes
            .checked_add(request.len)
            .ok_or(AsyncStreamError::Arithmetic)?;
        self.host_peak = self.host_peak.max(self.live_host_bytes);
        self.device_peak = self.device_peak.max(self.live_device_bytes);
        self.io_read = self
            .io_read
            .checked_add(request.len)
            .ok_or(AsyncStreamError::Arithmetic)?;
        self.inflight.push(buffer);
        Ok(())
    }

    fn consume(
        &mut self,
        layer: usize,
        buffer: usize,
        consumer: &mut LayerConsumer<'_>,
    ) -> Result<(), AsyncStreamError> {
        // Join this layer's worker: the verified read and the Provider write
        // are complete only now, and host staging is released with the join.
        self.join_worker(buffer)?;

        // Admit the read-back host staging BEFORE reading back: a Provider
        // read-back may materialize a HostTensor clone plus its content
        // bytes (2 * len), and the bounded caller must have admitted that
        // host memory before the call. Harvest inflight workers first, with
        // the same logic as load, so live host staging plus the read-back
        // fits the schedule's host budget.
        let len = self.schedule.layers[layer].request.len;
        let readback_bytes = readback_host_bytes(len)?;
        self.make_host_room(layer, readback_bytes)?;
        let readback_allocation = self
            .memory
            .allocate(MemoryAllocationRequest::new(
                MemoryAllocationClass::TransferStaging,
                readback_bytes,
                MemoryPlacement::HostOrdinary,
                MemoryAllocationOwner::Runtime,
            ))
            .map_err(|error| AsyncStreamError::Memory { layer, error })?
            .id;
        self.slots[buffer].readback_allocation = Some(readback_allocation);
        self.slots[buffer].readback_bytes = readback_bytes;
        self.live_host_bytes = self
            .live_host_bytes
            .checked_add(readback_bytes)
            .ok_or(AsyncStreamError::Arithmetic)?;
        self.host_peak = self.host_peak.max(self.live_host_bytes);

        // Consume only bytes read back out of Provider storage, re-verified
        // against the manifest digest and length. Every failure below aborts
        // the run, and abort releases the read-back staging.
        let tensor_id = self.slots[buffer].tensor_id.clone();
        let bytes = match self.execution.read_tensor_value(&tensor_id) {
            Some(TensorValue::Host(tensor)) => tensor.content_bytes(),
            Some(TensorValue::Opaque) => {
                return Err(AsyncStreamError::ReadbackDeclined { layer });
            }
            None => return Err(AsyncStreamError::ReadbackMissing { layer }),
        };
        let request = &self.schedule.layers[layer].request;
        let actual = u64::try_from(bytes.len()).map_err(|_| AsyncStreamError::Arithmetic)?;
        if actual != request.len {
            return Err(AsyncStreamError::ReadbackLength {
                layer,
                expected: request.len,
                actual,
            });
        }
        if Sha256::digest(&bytes).as_slice() != request.sha256 {
            return Err(AsyncStreamError::ReadbackDigestMismatch { layer });
        }

        let generation = self.slots[buffer].generation;
        let lease = self.slots[buffer]
            .buffer
            .lease(generation)
            .map_err(AsyncStreamError::Buffer)?;
        self.slots[buffer].lease = Some(lease);
        consumer(layer, &bytes)
            .map_err(|reason| AsyncStreamError::ConsumerFailed { layer, reason })?;
        // The read-back staging is held through read-back + digest +
        // consumer and released now that the consumer returned.
        self.release_readback_allocation(buffer)
    }

    fn release(&mut self, layer: usize, buffer: usize) -> Result<(), AsyncStreamError> {
        let lease = self.slots[buffer]
            .lease
            .take()
            .ok_or(AsyncStreamError::Buffer(BufferError::UnknownLease))?;
        // The consumer ran synchronously on this thread, so its fence is
        // complete now; the slot is reclaimed only once every fence is.
        let consumer_fence = CompletionTokenId::new(self.slots[buffer].generation, 2);
        self.slots[buffer]
            .buffer
            .release(lease, Some(consumer_fence))
            .map_err(AsyncStreamError::Buffer)?;
        self.completed.insert(consumer_fence);
        self.slots[buffer]
            .buffer
            .retire()
            .map_err(AsyncStreamError::Buffer)?;
        let reclaimed = self.slots[buffer]
            .buffer
            .try_reclaim(&self.completed)
            .map_err(AsyncStreamError::Buffer)?;
        if reclaimed != BufferState::Empty {
            return Err(AsyncStreamError::Buffer(BufferError::InvalidTransition {
                from: reclaimed,
                action: "reclaim",
            }));
        }
        // Provider storage first, then the device allocation that accounted
        // for it: both must go for the resource to be fully gone.
        let tensor_id = self.slots[buffer].tensor_id.clone();
        self.execution
            .release_tensor(&tensor_id)
            .map_err(|error| AsyncStreamError::Provider { layer, error })?;
        if let Some(id) = self.slots[buffer].device_allocation {
            self.memory
                .release(id)
                .map_err(|error| AsyncStreamError::Memory { layer, error })?;
            self.slots[buffer].device_allocation = None;
            let len = self.schedule.layers[layer].request.len;
            self.live_device_bytes = self.live_device_bytes.saturating_sub(len);
        }
        self.committed.push(layer);
        Ok(())
    }

    /// Joins a slot's worker, records the load outcome and fence completion on
    /// the staged buffer, and releases the host staging allocation. On worker
    /// failure the buffer is settled as failed (never READY) and the error is
    /// returned after the host allocation is released.
    fn join_worker(&mut self, buffer: usize) -> Result<(), AsyncStreamError> {
        let Some(handle) = self.slots[buffer].worker.take() else {
            return Ok(());
        };
        self.inflight.retain(|slot| *slot != buffer);
        let layer = self.slots[buffer].layer;
        let fence = self.slots[buffer].load_fence;
        let failure = match handle.join() {
            Ok(Ok(())) => None,
            Ok(Err(failure)) => Some(failure),
            Err(_) => Some(WorkerFailure::Panicked),
        };
        match failure {
            None => {
                self.slots[buffer]
                    .buffer
                    .complete_io(LoadOutcome::Finished { validated: true })
                    .map_err(AsyncStreamError::Buffer)?;
                self.completed.insert(fence);
                let state = self.slots[buffer].buffer.settle(&self.completed);
                if state != BufferState::Ready {
                    return Err(AsyncStreamError::Buffer(BufferError::InvalidTransition {
                        from: state,
                        action: "publish",
                    }));
                }
                self.release_host_allocation(buffer)?;
                Ok(())
            }
            Some(failure) => {
                let _ = self.slots[buffer].buffer.complete_io(LoadOutcome::Failed);
                self.completed.insert(fence);
                let _ = self.slots[buffer].buffer.settle(&self.completed);
                let _ = self.release_host_allocation(buffer);
                Err(match failure {
                    WorkerFailure::Read(error) => AsyncStreamError::Read { layer, error },
                    WorkerFailure::Shape(reason) => AsyncStreamError::WorkerShape { layer, reason },
                    WorkerFailure::Provider(error) => AsyncStreamError::Provider { layer, error },
                    WorkerFailure::Panicked => AsyncStreamError::WorkerPanicked { layer },
                })
            }
        }
    }

    /// Makes room for `needed` more live host-staging bytes under the schedule's
    /// host budget by harvesting the oldest inflight workers (join + release
    /// their staging), the same logic load and consume both use. Refuses with a
    /// structured error rather than exceeding the budget if no inflight worker
    /// can free enough (unreachable in practice: the planner guarantees a single
    /// load and a single read-back each fit).
    fn make_host_room(&mut self, layer: usize, needed: u64) -> Result<(), AsyncStreamError> {
        while self.live_host_bytes.saturating_add(needed) > self.schedule.budget.host_staging_bytes
        {
            let Some(oldest) = self.inflight.first().copied() else {
                break;
            };
            self.join_worker(oldest)?;
        }
        if self.live_host_bytes.saturating_add(needed) > self.schedule.budget.host_staging_bytes {
            return Err(AsyncStreamError::OverBudget {
                layer,
                class: StreamClass::HostStaging,
                needed: self.live_host_bytes.saturating_add(needed),
                budget: self.schedule.budget.host_staging_bytes,
            });
        }
        Ok(())
    }

    fn release_host_allocation(&mut self, buffer: usize) -> Result<(), AsyncStreamError> {
        let Some(id) = self.slots[buffer].host_allocation else {
            return Ok(());
        };
        let layer = self.slots[buffer].layer;
        self.memory
            .release(id)
            .map_err(|error| AsyncStreamError::Memory { layer, error })?;
        self.slots[buffer].host_allocation = None;
        self.live_host_bytes = self
            .live_host_bytes
            .saturating_sub(self.slots[buffer].host_bytes);
        Ok(())
    }

    /// Releases a slot's read-back staging allocation, if any.
    fn release_readback_allocation(&mut self, buffer: usize) -> Result<(), AsyncStreamError> {
        let Some(id) = self.slots[buffer].readback_allocation else {
            return Ok(());
        };
        let layer = self.slots[buffer].layer;
        self.memory
            .release(id)
            .map_err(|error| AsyncStreamError::Memory { layer, error })?;
        self.slots[buffer].readback_allocation = None;
        self.live_host_bytes = self
            .live_host_bytes
            .saturating_sub(self.slots[buffer].readback_bytes);
        Ok(())
    }

    /// Releases every slot and drops every staged byte.
    ///
    /// Every live worker is joined first -- these joins BLOCK until each
    /// worker's payload read and Provider write finish, so a worker stuck
    /// forever inside a payload source blocks abort with it (payload reads
    /// are expected to complete; the run never abandons a thread that could
    /// still write into Provider storage after its allocations are
    /// released). After the joins, every fence the run itself owns -- load
    /// fences of joined workers and consumer fences of released leases -- is
    /// recorded complete before reclamation is attempted, so no slot is left
    /// quarantined waiting on a fence that can never complete: there is no
    /// dead quarantine, every slot returns to Empty. Provider storage and
    /// the real host/device/read-back allocations are then released, and
    /// nothing is committed.
    ///
    /// A device allocation is released only after its Provider storage was
    /// released. If the Provider refuses that release, or the MemoryManager
    /// refuses the release of the allocation, the allocation stays counted:
    /// its bytes remain in [`Self::live_device_bytes`] and in
    /// [`Self::memory_used_bytes`]. Abort cannot return the error (it also
    /// runs from `Drop`), so this counted state is the report.
    fn abort(&mut self) {
        for buffer in 0..self.slots.len() {
            if self.slots[buffer].worker.is_some() {
                let _ = self.join_worker(buffer);
            }
        }
        for buffer in 0..self.slots.len() {
            match self.slots[buffer].buffer.state() {
                BufferState::Empty | BufferState::Reclaim => {}
                BufferState::Inflight => {
                    let _ = self.slots[buffer].buffer.cancel();
                    let fence = self.slots[buffer].load_fence;
                    self.completed.insert(fence);
                    let _ = self.slots[buffer].buffer.settle(&self.completed);
                }
                BufferState::Ready => {
                    let _ = self.slots[buffer].buffer.retire();
                }
                BufferState::Leased => {
                    if let Some(lease) = self.slots[buffer].lease.take() {
                        let _ = self.slots[buffer].buffer.release(lease, None);
                    }
                    let _ = self.slots[buffer].buffer.retire();
                }
            }
            let _ = self.slots[buffer].buffer.try_reclaim(&self.completed);
            // Idempotent: drops whatever the Provider holds for this slot.
            let tensor_id = self.slots[buffer].tensor_id.clone();
            let provider_released = self.execution.release_tensor(&tensor_id).is_ok();
            let _ = self.release_readback_allocation(buffer);
            let _ = self.release_host_allocation(buffer);
            // The device allocation accounts for Provider storage, so it is
            // released only once that storage is gone; otherwise it stays
            // counted and the slot keeps its id.
            if let (true, Some(id)) = (provider_released, self.slots[buffer].device_allocation)
                && self.memory.release(id).is_ok()
            {
                self.slots[buffer].device_allocation = None;
            }
        }
        self.live_host_bytes = 0;
        // Device bytes of every slot whose allocation is still counted.
        self.live_device_bytes = self
            .slots
            .iter()
            .filter(|slot| slot.device_allocation.is_some())
            .map(|slot| {
                self.schedule
                    .layers
                    .get(slot.layer)
                    .map_or(0, |planned| planned.request.len)
            })
            .sum();
        self.inflight.clear();
        self.committed.clear();
        self.state = RunState::Aborted;
    }
}

/// Dropping a running run calls [`AsyncStreamRun::abort`], so a stalled
/// payload source blocks the drop that owns the run, the same as it blocks
/// `cancel`. Teardown does not bound that join: a worker may still write
/// into Provider storage, so the run never releases it early.
impl Drop for AsyncStreamRun<'_> {
    fn drop(&mut self) {
        if self.state == RunState::Running {
            self.abort();
        }
    }
}
