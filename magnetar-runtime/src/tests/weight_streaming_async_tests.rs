//! Tests for the asynchronous, Provider-backed bounded weight streaming in
//! `weight_streaming_async` (D04 task 4.1): real prefetch overlap, real
//! MemoryManager charge and release, Provider-readback digest checks,
//! support derived from Provider metadata, exact production payload
//! semantics (strict identity + exact full-range reads, mapping preferred),
//! explicit execution-API capability refusal, and failure/cancellation
//! cleanup.

use super::TestProvider;
use crate::affinity::{FallbackClass, ProviderBinding, ResourceAffinity};
use crate::compute::{
    ComputeDType, ComputeDataMovementDescriptor, ComputeDataMovementKind,
    ComputeDataMovementSupport, ComputeLayout, DTypeDescriptor, HostBufferDescriptor,
    HostBufferEncoding, ShapeDescriptor, TensorDescriptor, TensorResourceDescriptor,
    TensorResourceId,
};
use crate::memory::{MemoryAllocationClass, MemoryAllocationState, MemoryManagerConfig};
use crate::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};
use crate::provider::{
    Provider, ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry, TensorValue,
};
use crate::reference_cpu::{
    REFERENCE_CPU_PROVIDER_NAME, ReferenceCpuExecutor, ReferenceCpuProvider,
    reference_cpu_provider_metadata,
};
use crate::runtime::{Runtime, RuntimeConfig};
use crate::scheduler::{
    ProviderCancellationOutcome, ProviderExecutionError, ProviderExecutionErrorCode,
    ProviderExecutionHandle, ProviderExecutionPhase, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus,
};
use crate::weight_residency::{BufferState, RangeAuthorization, StreamError};
use crate::weight_streaming::{
    ArtifactManifest, MAX_PREFETCH_DEPTH, RunState, StreamAction, StreamBudget, StreamClass,
};
use crate::weight_streaming_async::{
    AsyncLayerRange, AsyncStreamError, AsyncStreamRun, AsyncStreamSchedule, derive_stream_support,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const SOURCE: &str = "artifact-async";
const LAYER: u64 = 64; // 16 f32 values per layer
const CHUNK: usize = 16;
/// Conservative per-load host staging: verified bytes (len) + f32 values
/// (len) + chunk buffer -- see `host_read_bytes`.
const HOST_PER_LOAD: u64 = 2 * LAYER + CHUNK as u64;
/// Read-back host staging admitted at consume: HostTensor clone + content
/// bytes -- see `readback_host_bytes`.
const READBACK_HOST: u64 = 2 * LAYER;

// ---------------------------------------------------------------------------
// Synchronization helpers
// ---------------------------------------------------------------------------

/// Identities whose first reads must be inside the payload source at the same
/// time. A serial implementation deadlocks against the deadline and fails the
/// read.
struct Rendezvous {
    state: Mutex<RendezvousState>,
    condvar: Condvar,
}

struct RendezvousState {
    required: BTreeSet<String>,
    arrived: BTreeSet<String>,
    opened: bool,
}

impl Rendezvous {
    fn new(required: BTreeSet<String>) -> Self {
        Self {
            state: Mutex::new(RendezvousState {
                required,
                arrived: BTreeSet::new(),
                opened: false,
            }),
            condvar: Condvar::new(),
        }
    }

    fn wait(&self, identity: &str) -> Result<(), ProductionIngestionError> {
        let mut state = self.state.lock().unwrap();
        if state.opened || !state.required.contains(identity) || state.arrived.contains(identity) {
            return Ok(());
        }
        state.arrived.insert(identity.to_string());
        if state.arrived == state.required {
            state.opened = true;
            self.condvar.notify_all();
            return Ok(());
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (guard, _) = self
                .condvar
                .wait_timeout(state, Duration::from_millis(20))
                .unwrap();
            state = guard;
            if state.opened {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(ProductionIngestionError::PayloadUnavailable {
                    identity: format!("rendezvous for '{identity}' timed out: reads are serial"),
                });
            }
        }
    }
}

/// A read gate that blocks one identity until opened, with a deadline so a
/// broken test fails instead of hanging forever.
struct Gate {
    open: Mutex<bool>,
    condvar: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            condvar: Condvar::new(),
        }
    }

    fn wait(&self) -> Result<(), ProductionIngestionError> {
        let mut open = self.open.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while !*open {
            let (guard, _) = self
                .condvar
                .wait_timeout(open, Duration::from_millis(20))
                .unwrap();
            open = guard;
            if Instant::now() >= deadline {
                return Err(ProductionIngestionError::PayloadUnavailable {
                    identity: "gated read timed out".to_string(),
                });
            }
        }
        Ok(())
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.condvar.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Strict payload source with real loader semantics
// ---------------------------------------------------------------------------

/// Observation/injection state shared by `read_payload` and mapping reads.
struct StrictShared {
    inflight: AtomicUsize,
    max_inflight: AtomicUsize,
    read_payload_calls: AtomicUsize,
    map_calls: AtomicUsize,
    /// (identity, relative offset) of every mapping chunk read.
    chunk_offsets: Mutex<Vec<(String, u64)>>,
    rendezvous: Option<Arc<Rendezvous>>,
    gate: Option<(Arc<Gate>, String)>,
    /// Identities that have entered a gated read, with a Condvar so helper
    /// threads can wait for the event deterministically.
    entered: Mutex<BTreeSet<String>>,
    entered_condvar: Condvar,
    /// Signaled whenever the inflight count drops to zero; paired with
    /// `idle_mutex` so waiters cannot miss the notification.
    idle_mutex: Mutex<()>,
    idle_condvar: Condvar,
}

impl StrictShared {
    fn new() -> Self {
        Self {
            inflight: AtomicUsize::new(0),
            max_inflight: AtomicUsize::new(0),
            read_payload_calls: AtomicUsize::new(0),
            map_calls: AtomicUsize::new(0),
            chunk_offsets: Mutex::new(Vec::new()),
            rendezvous: None,
            gate: None,
            entered: Mutex::new(BTreeSet::new()),
            entered_condvar: Condvar::new(),
            idle_mutex: Mutex::new(()),
            idle_condvar: Condvar::new(),
        }
    }

    fn enter(&self) {
        let inflight = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inflight.fetch_max(inflight, Ordering::SeqCst);
    }

    fn exit(&self) {
        let _guard = self.idle_mutex.lock().unwrap();
        if self.inflight.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.idle_condvar.notify_all();
        }
    }

    fn block(&self, identity: &str) -> Result<(), ProductionIngestionError> {
        if let Some((gate, gated)) = &self.gate
            && gated == identity
        {
            {
                let mut entered = self.entered.lock().unwrap();
                entered.insert(identity.to_string());
                self.entered_condvar.notify_all();
            }
            gate.wait()?;
        }
        if let Some(rendezvous) = &self.rendezvous {
            rendezvous.wait(identity)?;
        }
        Ok(())
    }

    /// Waits until `identity` has entered its gated read (bounded).
    fn wait_for_entered(&self, identity: &str, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut entered = self.entered.lock().unwrap();
        loop {
            if entered.contains(identity) {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (guard, _) = self
                .entered_condvar
                .wait_timeout(entered, remaining)
                .unwrap();
            entered = guard;
        }
    }

    /// Waits until no read is in flight (bounded). Returns false on timeout.
    fn wait_for_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.idle_mutex.lock().unwrap();
        loop {
            if self.inflight.load(Ordering::SeqCst) == 0 {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, _) = self.idle_condvar.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
    }
}

/// A payload source with real loader semantics: tensors are looked up by
/// their EXACT identity, `read_payload` accepts ONLY the tensor's full
/// declared offset/length (any chunked or partial read is rejected), a
/// declared digest is verified, and `map_payload` optionally hands out a
/// mapping read at relative offsets.
struct StrictPayloadSource {
    /// exact identity -> (declared artifact offset, tensor bytes)
    tensors: BTreeMap<String, (u64, Vec<u8>)>,
    allow_mapping: bool,
    fail_identity: Option<String>,
    corrupt_identity: Option<String>,
    /// Mapping only: hands out a mapping holding half the declared bytes.
    short_mapping_identity: Option<String>,
    /// Mapping only: hands out a mapping whose first byte is flipped.
    corrupt_mapping_identity: Option<String>,
    /// Read path only: the worker thread panics inside `read_payload`.
    panic_identity: Option<String>,
    shared: Arc<StrictShared>,
}

impl StrictPayloadSource {
    fn new(tensors: BTreeMap<String, (u64, Vec<u8>)>, allow_mapping: bool) -> Self {
        Self {
            tensors,
            allow_mapping,
            fail_identity: None,
            corrupt_identity: None,
            short_mapping_identity: None,
            corrupt_mapping_identity: None,
            panic_identity: None,
            shared: Arc::new(StrictShared::new()),
        }
    }

    /// Validates the exact identity and full declared location, and verifies
    /// a declared digest -- the semantics real sources implement.
    fn locate(&self, range: &ProductionPayloadRange) -> Result<&Vec<u8>, ProductionIngestionError> {
        let Some((offset, bytes)) = self.tensors.get(&range.identity) else {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        };
        if range.offset != *offset || range.length != bytes.len() as u64 {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            });
        }
        if let Some(digest) = &range.digest
            && digest.verify_bytes(bytes).is_err()
        {
            return Err(ProductionIngestionError::IntegrityMismatch {
                identity: range.identity.clone(),
            });
        }
        Ok(bytes)
    }

    fn max_inflight(&self) -> usize {
        self.shared.max_inflight.load(Ordering::SeqCst)
    }

    fn read_payload_calls(&self) -> usize {
        self.shared.read_payload_calls.load(Ordering::SeqCst)
    }

    fn map_calls(&self) -> usize {
        self.shared.map_calls.load(Ordering::SeqCst)
    }

    fn chunk_offsets(&self) -> Vec<(String, u64)> {
        self.shared.chunk_offsets.lock().unwrap().clone()
    }

    fn inflight(&self) -> usize {
        self.shared.inflight.load(Ordering::SeqCst)
    }
}

impl ProductionArtifactPayloadSource for StrictPayloadSource {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        self.shared
            .read_payload_calls
            .fetch_add(1, Ordering::SeqCst);
        if self.panic_identity.as_deref() == Some(range.identity.as_str()) {
            panic!("test payload source panics for '{}'", range.identity);
        }
        self.shared.enter();
        let result = self.read_payload_inner(range);
        self.shared.exit();
        result
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        self.shared.map_calls.fetch_add(1, Ordering::SeqCst);
        let bytes = self.locate(range)?;
        if !self.allow_mapping {
            return Ok(None);
        }
        if self.fail_identity.as_deref() == Some(range.identity.as_str()) {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        }
        let mut mapped = bytes.clone();
        if self.short_mapping_identity.as_deref() == Some(range.identity.as_str()) {
            mapped.truncate(mapped.len() / 2);
        }
        if self.corrupt_mapping_identity.as_deref() == Some(range.identity.as_str())
            && let Some(first) = mapped.first_mut()
        {
            *first ^= 0xff;
        }
        Ok(Some(Arc::new(StrictMapping {
            identity: range.identity.clone(),
            bytes: mapped,
            shared: self.shared.clone(),
        })))
    }
}

impl StrictPayloadSource {
    fn read_payload_inner(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        let bytes = self.locate(range)?;
        if self.fail_identity.as_deref() == Some(range.identity.as_str()) {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        }
        self.shared.block(&range.identity)?;
        let mut out = bytes.clone();
        if self.corrupt_identity.as_deref() == Some(range.identity.as_str())
            && let Some(first) = out.first_mut()
        {
            *first ^= 0xff;
        }
        Ok(out)
    }
}

/// A mapping over one tensor's bytes, read at RELATIVE offsets; spans
/// leaving the range are rejected.
struct StrictMapping {
    identity: String,
    bytes: Vec<u8>,
    shared: Arc<StrictShared>,
}

impl std::fmt::Debug for StrictMapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrictMapping")
            .field("identity", &self.identity)
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl MappedPayload for StrictMapping {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        self.shared.enter();
        let result = self.read_at_inner(offset, out);
        self.shared.exit();
        result
    }

    fn prefetch(&self, _spans: &[(u64, u64)]) {}
}

impl StrictMapping {
    fn read_at_inner(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        self.shared
            .chunk_offsets
            .lock()
            .unwrap()
            .push((self.identity.clone(), offset));
        self.shared.block(&self.identity)?;
        let start =
            usize::try_from(offset).map_err(|_| ProductionIngestionError::PayloadOutOfBounds {
                identity: self.identity.clone(),
            })?;
        let end = start.checked_add(out.len()).ok_or_else(|| {
            ProductionIngestionError::PayloadOutOfBounds {
                identity: self.identity.clone(),
            }
        })?;
        let source = self.bytes.get(start..end).ok_or_else(|| {
            ProductionIngestionError::PayloadOutOfBounds {
                identity: self.identity.clone(),
            }
        })?;
        out.copy_from_slice(source);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| u8::try_from(index % 251).expect("value below 251 fits in u8"))
        .collect()
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(bytes));
    out
}

/// Consecutive layers with exact payload identities (`weight.0`, ...) and
/// their true manifest digests.
fn layers_for(bytes: &[u8], sizes: &[u64]) -> Vec<AsyncLayerRange> {
    let mut offset = 0u64;
    let mut layers = Vec::with_capacity(sizes.len());
    for (index, len) in sizes.iter().enumerate() {
        let start = usize::try_from(offset).expect("offset fits");
        let end = usize::try_from(offset.checked_add(*len).expect("sum fits")).expect("fits");
        layers.push(AsyncLayerRange {
            identity: format!("weight.{index}"),
            offset,
            len: *len,
            sha256: Some(digest(&bytes[start..end])),
        });
        offset += *len;
    }
    layers
}

/// A strict source holding exactly the tensors `layers` declares.
fn strict_source_for(
    bytes: &[u8],
    layers: &[AsyncLayerRange],
    allow_mapping: bool,
) -> StrictPayloadSource {
    let tensors = layers
        .iter()
        .map(|layer| {
            let start = usize::try_from(layer.offset).expect("offset fits");
            let end = start + layer.len as usize;
            (
                layer.identity.clone(),
                (layer.offset, bytes[start..end].to_vec()),
            )
        })
        .collect();
    StrictPayloadSource::new(tensors, allow_mapping)
}

fn auth() -> RangeAuthorization {
    RangeAuthorization {
        source_id: SOURCE.to_string(),
        max_range_bytes: 1 << 20,
        chunk_bytes: CHUNK,
    }
}

fn manifest(len: u64) -> ArtifactManifest {
    ArtifactManifest {
        source_id: SOURCE.to_string(),
        len_bytes: len,
    }
}

fn budget(device: u64, host: u64, depth: u32) -> StreamBudget {
    StreamBudget {
        device_bytes: device,
        host_staging_bytes: host,
        prefetch_depth: depth,
    }
}

fn reference_runtime() -> (Runtime, Arc<ReferenceCpuExecutor>) {
    let provider = Arc::new(ReferenceCpuProvider::new());
    let executor = provider.executor();
    let runtime = Runtime::builder()
        .register_provider(provider)
        .build()
        .unwrap();
    (runtime, executor)
}

fn plan(
    runtime: &Runtime,
    bytes: &[u8],
    sizes: &[u64],
    device: u64,
    host: u64,
    depth: u32,
) -> AsyncStreamSchedule {
    runtime
        .plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(u64::try_from(bytes.len()).expect("fits")),
            &auth(),
            budget(device, host, depth),
            &layers_for(bytes, sizes),
        )
        .expect("plan succeeds")
}

/// Active MemoryManager bytes of one allocation class.
fn active_bytes_of_class(run: &AsyncStreamRun<'_>, class: MemoryAllocationClass) -> u64 {
    run.memory()
        .allocations()
        .filter(|allocation| {
            allocation.state == MemoryAllocationState::Active && allocation.request.class == class
        })
        .map(|allocation| allocation.request.size_bytes)
        .sum()
}

/// A Provider metadata declaration of exactly the support streaming needs.
fn streaming_metadata(name: &str) -> ProviderMetadata {
    let mut metadata = ProviderMetadata::new(name, "1", "test", "test");
    metadata.compute_data_movement_support.insert(
        ComputeDataMovementKind::Upload,
        ComputeDataMovementSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense])
            .with_host_encodings([HostBufferEncoding::RawBytes])
            .with_host_staging(),
    );
    metadata
}

// ---------------------------------------------------------------------------
// Execution API doubles
// ---------------------------------------------------------------------------

/// Delegates everything to a Reference CPU executor except the one behavior
/// under test. Both doubles genuinely implement the streaming path, so they
/// declare the capability.
macro_rules! delegating_execution_api {
    () => {
        fn submit(
            &self,
            request: ProviderExecutionRequest,
        ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
            ProviderExecutionApi::submit(&*self.inner, request)
        }

        fn status(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
            ProviderExecutionApi::status(&*self.inner, handle)
        }

        fn cancel(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
            ProviderExecutionApi::cancel(&*self.inner, handle)
        }

        fn complete(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
            ProviderExecutionApi::complete(&*self.inner, handle)
        }

        fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
            ProviderExecutionApi::release(&*self.inner, handle)
        }

        fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
            ProviderExecutionApi::read_tensor_value(&*self.inner, id)
        }

        fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
            ProviderExecutionApi::release_tensor(&*self.inner, id)
        }

        fn supports_host_tensor_weight_streaming(&self) -> bool {
            true
        }
    };
}

struct FailingWriteApi {
    inner: Arc<ReferenceCpuExecutor>,
}

impl ProviderExecutionApi for FailingWriteApi {
    delegating_execution_api!();

    fn write_tensor_value(
        &self,
        _id: TensorResourceId,
        _value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        Err(ProviderExecutionError::new(
            ProviderExecutionErrorCode::MaterializationFailed,
            ProviderExecutionPhase::Submit,
            ProviderBinding::new("failing-write"),
            None,
            "injected write failure",
        ))
    }
}

/// Corrupts one bit of the stored tensor: the worker's verified bytes are
/// fine, only the Provider's storage copy is wrong.
struct CorruptingWriteApi {
    inner: Arc<ReferenceCpuExecutor>,
}

impl ProviderExecutionApi for CorruptingWriteApi {
    delegating_execution_api!();

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        let corrupted = match value {
            TensorValue::Host(mut tensor) => {
                if let Some(first) = tensor.data.first_mut() {
                    *first = f32::from_bits(first.to_bits() ^ 0x1);
                }
                TensorValue::Host(tensor)
            }
            other => other,
        };
        ProviderExecutionApi::write_tensor_value(&*self.inner, id, corrupted)
    }
}

/// A no-op execution API: only the required plan-level methods are
/// implemented (as unsupported); `write_tensor_value` keeps its default
/// no-op `Ok(())` and the streaming capability keeps its default `false`.
struct NoOpExecutionApi;

impl ProviderExecutionApi for NoOpExecutionApi {
    fn submit(
        &self,
        _request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        Err(ProviderExecutionError::new(
            ProviderExecutionErrorCode::UnsupportedOperation,
            ProviderExecutionPhase::Submit,
            ProviderBinding::new("no-op"),
            None,
            "not implemented",
        ))
    }

    fn status(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        Err(ProviderExecutionError::new(
            ProviderExecutionErrorCode::UnsupportedOperation,
            ProviderExecutionPhase::Observe,
            ProviderBinding::new("no-op"),
            None,
            "not implemented",
        ))
    }

    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        Err(ProviderExecutionError::new(
            ProviderExecutionErrorCode::UnsupportedOperation,
            ProviderExecutionPhase::Cancel,
            ProviderBinding::new("no-op"),
            None,
            "not implemented",
        ))
    }

    fn complete(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        Err(ProviderExecutionError::new(
            ProviderExecutionErrorCode::UnsupportedOperation,
            ProviderExecutionPhase::Complete,
            ProviderBinding::new("no-op"),
            None,
            "not implemented",
        ))
    }

    fn release(&self, _handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        Ok(())
    }
}

struct ApiProvider {
    metadata: ProviderMetadata,
    api: Arc<dyn ProviderExecutionApi>,
}

impl Provider for ApiProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.api.clone())
    }
}

// ---------------------------------------------------------------------------
// Support derivation
// ---------------------------------------------------------------------------

#[test]
fn support_is_derived_from_reference_cpu_metadata() {
    let support = derive_stream_support(&reference_cpu_provider_metadata()).expect("supported");
    assert_eq!(support.provider(), REFERENCE_CPU_PROVIDER_NAME);
}

#[test]
fn support_derivation_refuses_every_gap_by_name() {
    let no_upload = ProviderMetadata::new("no-upload", "1", "test", "test");
    assert_eq!(
        derive_stream_support(&no_upload),
        Err(AsyncStreamError::Unsupported {
            provider: "no-upload".to_string(),
            operation: "host-to-device upload movement",
        })
    );

    let mut no_f32 = streaming_metadata("no-f32");
    no_f32
        .compute_data_movement_support
        .get_mut(&ComputeDataMovementKind::Upload)
        .unwrap()
        .dtypes
        .clear();
    assert_eq!(
        derive_stream_support(&no_f32),
        Err(AsyncStreamError::Unsupported {
            provider: "no-f32".to_string(),
            operation: "f32 upload dtype",
        })
    );

    let mut no_dense = streaming_metadata("no-dense");
    no_dense
        .compute_data_movement_support
        .get_mut(&ComputeDataMovementKind::Upload)
        .unwrap()
        .layouts
        .clear();
    assert_eq!(
        derive_stream_support(&no_dense),
        Err(AsyncStreamError::Unsupported {
            provider: "no-dense".to_string(),
            operation: "contiguous upload layout",
        })
    );

    let mut no_raw = streaming_metadata("no-raw");
    no_raw
        .compute_data_movement_support
        .get_mut(&ComputeDataMovementKind::Upload)
        .unwrap()
        .host_encodings
        .clear();
    assert_eq!(
        derive_stream_support(&no_raw),
        Err(AsyncStreamError::Unsupported {
            provider: "no-raw".to_string(),
            operation: "raw-byte host buffer encoding",
        })
    );

    let mut no_staging = streaming_metadata("no-staging");
    no_staging
        .compute_data_movement_support
        .get_mut(&ComputeDataMovementKind::Upload)
        .unwrap()
        .allow_host_staging = false;
    assert_eq!(
        derive_stream_support(&no_staging),
        Err(AsyncStreamError::Unsupported {
            provider: "no-staging".to_string(),
            operation: "host staging",
        })
    );
}

// ---------------------------------------------------------------------------
// Refusals before any read
// ---------------------------------------------------------------------------

#[test]
fn unsupported_provider_is_refused_before_any_read() {
    let runtime = Runtime::builder()
        .register_provider(Arc::new(TestProvider::new("no-streaming")))
        .build()
        .unwrap();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let error = runtime
        .plan_provider_weight_stream(
            "no-streaming",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Unsupported {
            provider: "no-streaming".to_string(),
            operation: "host-to-device upload movement",
        }
    );

    let error = runtime
        .plan_provider_weight_stream(
            "missing-provider",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::UnknownProvider {
            provider: "missing-provider".to_string(),
        }
    );

    // The planner takes no payload source, so it cannot read anything; the
    // "no read before refusal" claim for a passed source is covered by the
    // begin-refusal tests. Here the same kind of source is handed to a
    // streaming Provider, so the read counter is shown to be live.
    let (mut reference, _) = reference_runtime();
    let schedule = plan(
        &reference,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = reference
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> { Ok(()) };
    run.run(&mut consumer).expect("run succeeds");
    assert_eq!(
        source.read_payload_calls(),
        2,
        "one whole-range read per layer"
    );
}

#[test]
fn provider_without_execution_api_is_refused_before_any_read() {
    let mut provider = TestProvider::new("no-exec-api");
    provider.metadata = streaming_metadata("no-exec-api");
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = runtime
        .plan_provider_weight_stream(
            "no-exec-api",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .expect("metadata declares support, so planning succeeds");
    let error = match runtime.begin_provider_weight_stream(schedule, source.clone()) {
        Ok(_) => panic!("a provider without an execution API must be refused"),
        Err(error) => error,
    };
    assert_eq!(
        error,
        AsyncStreamError::NoExecutionApi {
            provider: "no-exec-api".to_string(),
        }
    );
    assert_eq!(
        source.read_payload_calls(),
        0,
        "no read may happen before refusal"
    );
    assert_eq!(source.map_calls(), 0);
}

#[test]
fn default_noop_execution_api_is_refused_before_any_read() {
    // The execution API exists and its default write_tensor_value reports
    // success while doing nothing -- exactly the silent-drop hazard. The
    // default-false capability must refuse it before any I/O.
    let provider = ApiProvider {
        metadata: streaming_metadata("no-op-api"),
        api: Arc::new(NoOpExecutionApi),
    };
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = runtime
        .plan_provider_weight_stream(
            "no-op-api",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .expect("metadata declares support, so planning succeeds");
    let error = match runtime.begin_provider_weight_stream(schedule, source.clone()) {
        Ok(_) => panic!("a default no-op execution API must be refused"),
        Err(error) => error,
    };
    assert_eq!(
        error,
        AsyncStreamError::ExecutionUnsupported {
            provider: "no-op-api".to_string(),
        }
    );
    assert_eq!(
        source.read_payload_calls(),
        0,
        "no read may happen before the capability refusal"
    );
    assert_eq!(source.map_calls(), 0);
}

#[test]
fn planner_refuses_unvalidated_unaligned_and_unidentified_ranges() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);

    let mut unvalidated = layers.clone();
    unvalidated[0].sha256 = None;
    assert_eq!(
        runtime
            .plan_provider_weight_stream(
                REFERENCE_CPU_PROVIDER_NAME,
                &manifest(2 * LAYER),
                &auth(),
                budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
                &unvalidated,
            )
            .unwrap_err(),
        AsyncStreamError::UnvalidatedDigest { layer: 0 }
    );

    let mut unaligned = layers.clone();
    unaligned[1].len = 6;
    assert_eq!(
        runtime
            .plan_provider_weight_stream(
                REFERENCE_CPU_PROVIDER_NAME,
                &manifest(2 * LAYER),
                &auth(),
                budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
                &unaligned,
            )
            .unwrap_err(),
        AsyncStreamError::NotF32Aligned { layer: 1, len: 6 }
    );

    let mut unidentified = layers.clone();
    unidentified[0].identity = String::new();
    assert_eq!(
        runtime
            .plan_provider_weight_stream(
                REFERENCE_CPU_PROVIDER_NAME,
                &manifest(2 * LAYER),
                &auth(),
                budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
                &unidentified,
            )
            .unwrap_err(),
        AsyncStreamError::EmptyIdentity { layer: 0 }
    );
}

// ---------------------------------------------------------------------------
// Exact production payload semantics
// ---------------------------------------------------------------------------

#[test]
fn read_path_issues_one_exact_whole_range_read_per_layer() {
    // Drives the implementation: with mapping unavailable, the loader must
    // issue one whole-range read_payload per layer with the exact identity and
    // declared location. The strict source refuses chunked or invented reads,
    // so a regression fails the run here.
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let received = std::cell::RefCell::new(Vec::new());
    let mut consumer = |layer: usize, bytes: &[u8]| -> Result<(), String> {
        received.borrow_mut().push((layer, bytes.to_vec()));
        Ok(())
    };
    run.run(&mut consumer).expect("run succeeds");

    assert_eq!(source.map_calls(), 2, "mapping is probed once per layer");
    assert_eq!(
        source.read_payload_calls(),
        2,
        "one whole-range read per layer"
    );
    assert!(source.chunk_offsets().is_empty(), "no mapping chunk reads");
    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1][..]));
    for (layer, received_bytes) in received.borrow().iter() {
        let start = *layer * LAYER as usize;
        assert_eq!(
            received_bytes.as_slice(),
            &bytes[start..start + LAYER as usize],
            "layer {layer} bytes"
        );
    }
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn unknown_payload_identity_fails_the_run_cleanly() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let mut layers = layers_for(&bytes, &[LAYER, LAYER]);
    // The plan is valid, but the source does not hold this identity.
    layers[1].identity = "weight.unknown".to_string();
    let source = Arc::new(strict_source_for(
        &bytes,
        &layers_for(&bytes, &[LAYER, LAYER]),
        false,
    ));
    let schedule = runtime
        .plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap();
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Read {
            layer: 1,
            error: StreamError::ReadFailed(
                "production-ingestion-payload-unavailable: weight.unknown".to_string()
            ),
        }
    );
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
    // Layer 0 was consumed before layer 1's read failed.
    assert_eq!(calls, 1);
}

#[test]
fn mapping_path_reads_bounded_chunks_at_relative_offsets() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, true));
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let received = std::cell::RefCell::new(Vec::new());
    let mut consumer = |layer: usize, bytes: &[u8]| -> Result<(), String> {
        received.borrow_mut().push((layer, bytes.to_vec()));
        Ok(())
    };
    run.run(&mut consumer).expect("run succeeds");

    // The mapping path was used: one map per layer, chunk reads at RELATIVE
    // offsets, and no whole-range read_payload call at all. Workers run
    // concurrently, so assert per identity rather than a global order.
    assert_eq!(source.map_calls(), 2);
    assert_eq!(source.read_payload_calls(), 0);
    let chunk_offsets = source.chunk_offsets();
    assert_eq!(chunk_offsets.len(), 8);
    for identity in ["weight.0", "weight.1"] {
        let offsets: Vec<u64> = chunk_offsets
            .iter()
            .filter(|(name, _)| name == identity)
            .map(|(_, offset)| *offset)
            .collect();
        assert_eq!(
            offsets,
            vec![0, 16, 32, 48],
            "relative chunks of {identity}"
        );
    }
    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1][..]));
    assert_eq!(received.borrow().len(), 2);
    for (layer, received_bytes) in received.borrow().iter() {
        let start = *layer * LAYER as usize;
        assert_eq!(
            received_bytes.as_slice(),
            &bytes[start..start + LAYER as usize],
            "layer {layer} bytes"
        );
    }
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

// ---------------------------------------------------------------------------
// Real asynchronous overlap
// ---------------------------------------------------------------------------

#[test]
fn async_stream_overlaps_real_prefetch_reads() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(3 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER, LAYER]);
    // Layer 0's and layer 1's first reads must be in flight together.
    let mut source = strict_source_for(&bytes, &layers, false);
    source.shared = Arc::new(StrictShared {
        rendezvous: Some(Arc::new(Rendezvous::new(BTreeSet::from([
            "weight.0".to_string(),
            "weight.1".to_string(),
        ])))),
        ..StrictShared::new()
    });
    let source = Arc::new(source);

    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let mut received: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut consumer = |layer: usize, bytes: &[u8]| -> Result<(), String> {
        received.push((layer, bytes.to_vec()));
        Ok(())
    };
    run.run(&mut consumer).expect("run succeeds");

    // Real overlap: two reads were inside the payload source at once, and the
    // rendezvous (which a serial implementation cannot pass) opened.
    assert!(
        source.max_inflight() >= 2,
        "expected at least two concurrent prefetch reads, saw {}",
        source.max_inflight()
    );
    assert_eq!(
        source.read_payload_calls(),
        3,
        "one exact whole-range read per layer"
    );

    // Every consumed byte is the artifact byte, through the Provider round trip.
    assert_eq!(received.len(), 3);
    for (layer, received_bytes) in &received {
        let start = *layer * LAYER as usize;
        assert_eq!(
            received_bytes.as_slice(),
            &bytes[start..start + LAYER as usize],
            "layer {layer} bytes"
        );
    }
    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1, 2][..]));
    assert_eq!(run.device_peak(), 2 * LAYER);
    assert_eq!(run.host_peak(), 2 * HOST_PER_LOAD);
    assert_eq!(run.io_read(), 3 * LAYER);
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(run.live_host_bytes(), 0);
    assert_eq!(run.live_device_bytes(), 0);
    assert_eq!(
        executor.stored_tensor_count(),
        0,
        "every Provider storage release happened"
    );
    assert_eq!(source.inflight(), 0, "no worker left running");
}

// ---------------------------------------------------------------------------
// Real MemoryManager charge and release
// ---------------------------------------------------------------------------

#[test]
fn async_stream_charges_and_releases_real_memory() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(3 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    assert_eq!(
        schedule.actions(),
        &[
            StreamAction::Load {
                layer: 0,
                buffer: 0,
                generation: 1,
            },
            StreamAction::Load {
                layer: 1,
                buffer: 1,
                generation: 2,
            },
            StreamAction::Consume {
                layer: 0,
                buffer: 0,
            },
            StreamAction::Release {
                layer: 0,
                buffer: 0,
            },
            StreamAction::Load {
                layer: 2,
                buffer: 0,
                generation: 3,
            },
            StreamAction::Consume {
                layer: 1,
                buffer: 1,
            },
            StreamAction::Release {
                layer: 1,
                buffer: 1,
            },
            StreamAction::Consume {
                layer: 2,
                buffer: 0,
            },
            StreamAction::Release {
                layer: 2,
                buffer: 0,
            },
        ]
    );

    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();
    let received = std::cell::RefCell::new(Vec::new());
    let mut consumer = |layer: usize, bytes: &[u8]| -> Result<(), String> {
        received.borrow_mut().push((layer, bytes.to_vec()));
        Ok(())
    };

    assert_eq!(run.memory_used_bytes(), 0);
    run.step(&mut consumer).expect("step succeeds");
    // Load 0: real host staging + device allocations, both charged.
    assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + LAYER);
    assert_eq!(
        active_bytes_of_class(&run, MemoryAllocationClass::TransferStaging),
        HOST_PER_LOAD
    );
    assert_eq!(
        active_bytes_of_class(&run, MemoryAllocationClass::ModelArtifact),
        LAYER
    );

    run.step(&mut consumer).expect("step succeeds");
    // Load 1: both loads hold real allocations concurrently.
    assert_eq!(run.memory_used_bytes(), 2 * (HOST_PER_LOAD + LAYER));

    run.step(&mut consumer).expect("step succeeds");
    // Consume 0: worker joined, host staging released, device still held.
    assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + 2 * LAYER);
    assert_eq!(received.borrow().len(), 1);
    assert_eq!(received.borrow()[0].1.as_slice(), &bytes[..LAYER as usize]);
    assert!(
        executor.stored_tensor_count() >= 1,
        "the joined worker really wrote Provider storage"
    );
    assert_eq!(run.buffer_states()[0], BufferState::Leased);

    run.step(&mut consumer).expect("step succeeds");
    // Release 0: consumer fence complete, slot reclaimed, device released.
    assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + LAYER);
    assert_eq!(run.buffer_states()[0], BufferState::Empty);

    run.step(&mut consumer).expect("step succeeds");
    // Load 2 reuses slot 0 with fresh real allocations.
    assert_eq!(run.memory_used_bytes(), 2 * (HOST_PER_LOAD + LAYER));

    run.step(&mut consumer).expect("step succeeds");
    assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + 2 * LAYER);
    run.step(&mut consumer).expect("step succeeds");
    assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + LAYER);
    run.step(&mut consumer).expect("step succeeds");
    assert_eq!(run.memory_used_bytes(), LAYER);
    run.step(&mut consumer).expect("step succeeds");
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");

    assert_eq!(run.step(&mut consumer).expect("step succeeds"), None);
    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1, 2][..]));
    assert_eq!(received.borrow().len(), 3);
    assert_eq!(executor.stored_tensor_count(), 0);
}

// ---------------------------------------------------------------------------
// Failure and cancellation cleanup
// ---------------------------------------------------------------------------

#[test]
fn read_failure_aborts_without_allocations_or_published_bytes() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(3 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER, LAYER]);
    let mut source = strict_source_for(&bytes, &layers, false);
    source.fail_identity = Some("weight.1".to_string());
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let calls = std::cell::Cell::new(0usize);
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls.set(calls.get() + 1);
        Ok(())
    };
    // Load 0, Load 1, Consume 0, Release 0, Load 2 all succeed...
    for _ in 0..5 {
        run.step(&mut consumer).expect("step succeeds");
    }
    // ...then Consume 1 joins the failed worker.
    let error = run.step(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Read {
            layer: 1,
            error: StreamError::ReadFailed(
                "production-ingestion-payload-unavailable: weight.1".to_string()
            ),
        }
    );
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(
        run.committed_layers(),
        None,
        "an aborted run commits nothing"
    );
    assert_eq!(
        calls.get(),
        1,
        "only layer 0 was consumed before the failure"
    );
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(run.live_host_bytes(), 0);
    assert_eq!(run.live_device_bytes(), 0);
    assert_eq!(
        executor.stored_tensor_count(),
        0,
        "Provider storage cleaned"
    );
    assert_eq!(source.inflight(), 0, "every worker joined");
    assert_eq!(
        run.step(&mut consumer),
        Err(AsyncStreamError::RunEnded),
        "an aborted run takes no further steps"
    );
}

#[test]
fn digest_mismatch_publishes_nothing() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let mut source = strict_source_for(&bytes, &layers, false);
    // The source verifies the declared digest against its true bytes, then
    // returns a corrupted copy: only our own verification can catch this.
    source.corrupt_identity = Some("weight.0".to_string());
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Read {
            layer: 0,
            error: StreamError::DigestMismatch,
        }
    );
    assert_eq!(calls, 0, "unverified bytes are never published");
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn provider_write_failure_cleans_everything() {
    let executor = Arc::new(ReferenceCpuExecutor::new());
    let provider = ApiProvider {
        metadata: streaming_metadata("failing-write"),
        api: Arc::new(FailingWriteApi {
            inner: executor.clone(),
        }),
    };
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = runtime
        .plan_provider_weight_stream(
            "failing-write",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap();
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    run.step(&mut consumer).expect("load 0 succeeds");
    run.step(&mut consumer).expect("load 1 succeeds");
    // Consume 0 joins the worker whose Provider write failed.
    let error = run.step(&mut consumer).unwrap_err();
    assert!(
        matches!(error, AsyncStreamError::Provider { layer: 0, .. }),
        "unexpected error: {error:?}"
    );
    assert_eq!(calls, 0);
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn readback_digest_mismatch_publishes_nothing() {
    // The worker's verified bytes are correct; only the Provider's storage
    // copy is corrupted. Catching this proves the consumer path reads back
    // and re-verifies Provider storage instead of trusting the worker.
    let executor = Arc::new(ReferenceCpuExecutor::new());
    let provider = ApiProvider {
        metadata: streaming_metadata("corrupting-write"),
        api: Arc::new(CorruptingWriteApi {
            inner: executor.clone(),
        }),
    };
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = runtime
        .plan_provider_weight_stream(
            "corrupting-write",
            &manifest(2 * LAYER),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap();
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(error, AsyncStreamError::ReadbackDigestMismatch { layer: 0 });
    assert_eq!(calls, 0, "corrupted readback bytes are never published");
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn consumer_failure_cleans_everything() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(3 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut consumer = |layer: usize, _bytes: &[u8]| -> Result<(), String> {
        if layer == 1 {
            Err("boom".to_string())
        } else {
            Ok(())
        }
    };
    // Load 0, Load 1, Consume 0, Release 0, Load 2 succeed...
    for _ in 0..5 {
        run.step(&mut consumer).expect("step succeeds");
    }
    // ...then Consume 1's consumer fails.
    let error = run.step(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::ConsumerFailed {
            layer: 1,
            reason: "boom".to_string(),
        }
    );
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(
        run.committed_layers(),
        None,
        "an aborted run commits nothing"
    );
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn cancel_joins_workers_before_releasing_allocations() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let gate = Arc::new(Gate::new());
    let mut source = strict_source_for(&bytes, &layers, false);
    // Layer 1's read blocks until the gate opens.
    source.shared = Arc::new(StrictShared {
        gate: Some((gate.clone(), "weight.1".to_string())),
        ..StrictShared::new()
    });
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    run.step(&mut consumer).expect("load 0 succeeds");
    run.step(&mut consumer).expect("load 1 succeeds");
    // Both loads hold real allocations while worker 1 is blocked mid-read.
    assert_eq!(run.memory_used_bytes(), 2 * (HOST_PER_LOAD + LAYER));
    assert_eq!(calls, 0);

    // Open the gate on a bounded timer after worker 1 has observably entered
    // its gated read. A cleanup that released Provider storage without
    // joining worker 1 returns from `cancel` immediately while the worker is
    // still blocked, so the inflight assertion right after `cancel` fails
    // deterministically; a joining cleanup blocks until the gate opens.
    let gate_thread = {
        let gate = gate.clone();
        let shared = source.shared.clone();
        std::thread::spawn(move || {
            assert!(
                shared.wait_for_entered("weight.1", Duration::from_secs(10)),
                "worker 1 never entered its gated read"
            );
            std::thread::sleep(Duration::from_millis(300));
            gate.open();
        })
    };
    run.cancel();
    gate_thread.join().unwrap();

    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(calls, 0, "a cancelled run publishes nothing");
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(run.live_host_bytes(), 0);
    assert_eq!(run.live_device_bytes(), 0);
    assert_eq!(
        source.inflight(),
        0,
        "cancel returned only after every worker was joined"
    );
    assert_eq!(
        executor.stored_tensor_count(),
        0,
        "Provider storage cleaned"
    );

    // Deterministic late-write check: wait (bounded) for any wrongly
    // unjoined worker to finish, then confirm nothing landed in Provider
    // storage after cleanup released it.
    assert!(
        source.shared.wait_for_idle(Duration::from_secs(10)),
        "a worker was still in flight after cancel returned"
    );
    assert_eq!(
        executor.stored_tensor_count(),
        0,
        "no worker wrote after cleanup released Provider storage"
    );
    assert_eq!(source.inflight(), 0);
}

#[test]
fn dropping_a_running_run_aborts_it_safely() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    {
        let mut run = runtime
            .begin_provider_weight_stream(schedule, source.clone())
            .unwrap();
        let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> { Ok(()) };
        run.step(&mut consumer).expect("load succeeds");
        assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + LAYER);
        // Dropped here, mid-flight: the drop must join the worker and release.
    }
    assert_eq!(
        runtime.memory().pressure_snapshot().used_bytes,
        0,
        "dropping the run released every allocation"
    );
    assert_eq!(executor.stored_tensor_count(), 0);
    assert_eq!(source.inflight(), 0, "dropping joined every worker");
}

// ---------------------------------------------------------------------------
// Read-back host bounding (F1): the consume-time read-back is admitted
// against the host budget and harvests in-flight workers first
// ---------------------------------------------------------------------------

#[test]
fn consume_harvests_inflight_workers_before_readback() {
    // Host budget 208: one load (144) fits, two loads (288) do not, and one
    // load plus one read-back (144 + 128 = 272) does not either. So Load1
    // must harvest worker 0, and Consume0's read-back admission must harvest
    // the still-gated worker 1 BEFORE reading back. The consumer therefore
    // observes zero in-flight reads. Before read-back host accounting
    // existed, Consume0 ran the consumer while worker 1 was still blocked in
    // its gated read and this test fails deterministically (the gate opens
    // on a bounded timer 1.5s after worker 1 entered, while the consumer
    // would run within microseconds).
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let gate = Arc::new(Gate::new());
    let mut source = strict_source_for(&bytes, &layers, false);
    source.shared = Arc::new(StrictShared {
        gate: Some((gate.clone(), "weight.1".to_string())),
        ..StrictShared::new()
    });
    let source = Arc::new(source);
    let host_budget = HOST_PER_LOAD + READBACK_HOST / 2;
    let schedule = plan(&runtime, &bytes, &[LAYER, LAYER], 2 * LAYER, host_budget, 2);
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let gate_thread = {
        let gate = gate.clone();
        let shared = source.shared.clone();
        std::thread::spawn(move || {
            assert!(
                shared.wait_for_entered("weight.1", Duration::from_secs(10)),
                "worker 1 never entered its gated read"
            );
            std::thread::sleep(Duration::from_millis(1500));
            gate.open();
        })
    };

    let observed = Arc::new(Mutex::new(Vec::new()));
    let mut consumer = {
        let observed = observed.clone();
        let source = source.clone();
        move |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
            observed.lock().unwrap().push(source.inflight());
            Ok(())
        }
    };
    run.run(&mut consumer).expect("run completes");
    gate_thread.join().unwrap();

    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1][..]));
    let observed = observed.lock().unwrap();
    assert_eq!(observed.len(), 2, "both layers were consumed");
    assert!(
        observed.iter().all(|inflight| *inflight == 0),
        "every consumer call observed zero in-flight reads (the read-back \
         admission harvested them first): {observed:?}"
    );
    // Without the load-side harvest, Load1 would hold worker 0's staging and
    // its own (288 > 208); the peak is the bound the budget promises.
    assert!(
        run.host_peak() <= host_budget,
        "host staging peaked at {} over the host budget {host_budget}",
        run.host_peak()
    );
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(run.live_host_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

// ---------------------------------------------------------------------------
// Planner refusals (round-2 review item 6)
// ---------------------------------------------------------------------------

#[test]
fn planner_refuses_invalid_budgets_depths_and_layer_sets() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let plan_with = |budget: StreamBudget, layers: &[AsyncLayerRange]| {
        runtime.plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(2 * LAYER),
            &auth(),
            budget,
            layers,
        )
    };

    assert_eq!(
        plan_with(budget(0, 2 * HOST_PER_LOAD, 2), &layers).unwrap_err(),
        AsyncStreamError::ZeroBudget
    );
    assert_eq!(
        plan_with(budget(2 * LAYER, 0, 2), &layers).unwrap_err(),
        AsyncStreamError::ZeroBudget
    );
    assert_eq!(
        plan_with(budget(2 * LAYER, 2 * HOST_PER_LOAD, 0), &layers).unwrap_err(),
        AsyncStreamError::InvalidPrefetchDepth { depth: 0 }
    );
    assert_eq!(
        plan_with(
            budget(2 * LAYER, 2 * HOST_PER_LOAD, MAX_PREFETCH_DEPTH + 1),
            &layers
        )
        .unwrap_err(),
        AsyncStreamError::InvalidPrefetchDepth {
            depth: MAX_PREFETCH_DEPTH + 1
        }
    );
    assert_eq!(
        plan_with(budget(2 * LAYER, 2 * HOST_PER_LOAD, 2), &[]).unwrap_err(),
        AsyncStreamError::NoLayers
    );
}

#[test]
fn planner_refuses_out_of_bounds_out_of_order_and_overlapping_ranges() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let plan_with = |manifest_len: u64, layers: &[AsyncLayerRange]| {
        runtime.plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(manifest_len),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            layers,
        )
    };

    // A range past the end of the artifact.
    assert_eq!(
        plan_with(LAYER, &layers).unwrap_err(),
        AsyncStreamError::Range {
            layer: 1,
            error: StreamError::OutOfBounds,
        }
    );

    // Descending offsets.
    let descending = vec![layers[1].clone(), layers[0].clone()];
    assert_eq!(
        plan_with(2 * LAYER, &descending).unwrap_err(),
        AsyncStreamError::OutOfOrder { layer: 1 }
    );

    // Layer 1 starts inside layer 0's range.
    let mut overlapping = layers.clone();
    overlapping[1].offset = LAYER / 2;
    overlapping[1].sha256 = Some(digest(
        &bytes[LAYER as usize / 2..LAYER as usize / 2 + LAYER as usize],
    ));
    assert_eq!(
        plan_with(2 * LAYER, &overlapping).unwrap_err(),
        AsyncStreamError::Overlap { layer: 1 }
    );
}

#[test]
fn planner_refuses_unauthorized_oversized_and_zero_chunk_ranges() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let plan_with = |manifest_source: &str, authorization: &RangeAuthorization| {
        runtime.plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &ArtifactManifest {
                source_id: manifest_source.to_string(),
                len_bytes: 2 * LAYER,
            },
            authorization,
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
    };

    // The manifest names an artifact other than the authorized one.
    assert_eq!(
        plan_with("other-artifact", &auth()).unwrap_err(),
        AsyncStreamError::Range {
            layer: 0,
            error: StreamError::Unauthorized,
        }
    );

    // Each layer is longer than the authorized maximum range.
    let small = RangeAuthorization {
        max_range_bytes: LAYER - 4,
        ..auth()
    };
    assert_eq!(
        plan_with(SOURCE, &small).unwrap_err(),
        AsyncStreamError::Range {
            layer: 0,
            error: StreamError::RangeTooLarge {
                len: LAYER,
                max: LAYER - 4,
            },
        }
    );

    // A zero chunk size is refused.
    let zero_chunk = RangeAuthorization {
        chunk_bytes: 0,
        ..auth()
    };
    assert_eq!(
        plan_with(SOURCE, &zero_chunk).unwrap_err(),
        AsyncStreamError::Range {
            layer: 0,
            error: StreamError::InvalidChunk { chunk: 0 },
        }
    );
}

#[test]
fn planner_refuses_layers_over_host_or_device_budget() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let plan_with = |device: u64, host: u64| {
        runtime.plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(2 * LAYER),
            &auth(),
            budget(device, host, 2),
            &layers,
        )
    };

    // Host budget below one layer's conservative read staging. The load
    // bound (2*len + chunk) subsumes the read-back bound (2*len), so any
    // read-back overflow is refused here at plan time, before any read.
    assert_eq!(
        plan_with(2 * LAYER, HOST_PER_LOAD - 1).unwrap_err(),
        AsyncStreamError::OverBudget {
            layer: 0,
            class: StreamClass::HostStaging,
            needed: HOST_PER_LOAD,
            budget: HOST_PER_LOAD - 1,
        }
    );

    // Device budget below one layer's bytes.
    assert_eq!(
        plan_with(LAYER - 4, 2 * HOST_PER_LOAD).unwrap_err(),
        AsyncStreamError::OverBudget {
            layer: 0,
            class: StreamClass::Device,
            needed: LAYER,
            budget: LAYER - 4,
        }
    );
}

// ---------------------------------------------------------------------------
// Read-back refusals: missing, declined and short Provider read-backs
// ---------------------------------------------------------------------------

/// Delegates everything to a Reference CPU executor except `read_tensor_value`
/// (overridden per test below). Like the other streaming doubles it declares
/// the capability, so only the read-back behavior is under test.
macro_rules! delegating_execution_api_no_readback {
    () => {
        fn submit(
            &self,
            request: ProviderExecutionRequest,
        ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
            ProviderExecutionApi::submit(&*self.inner, request)
        }

        fn status(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
            ProviderExecutionApi::status(&*self.inner, handle)
        }

        fn cancel(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
            ProviderExecutionApi::cancel(&*self.inner, handle)
        }

        fn complete(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
            ProviderExecutionApi::complete(&*self.inner, handle)
        }

        fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
            ProviderExecutionApi::release(&*self.inner, handle)
        }

        fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
            ProviderExecutionApi::release_tensor(&*self.inner, id)
        }

        fn supports_host_tensor_weight_streaming(&self) -> bool {
            true
        }
    };
}

#[derive(Clone, Copy, Debug)]
enum ReadbackMode {
    Missing,
    Declined,
    Short,
}

struct ReadbackOverrideApi {
    inner: Arc<ReferenceCpuExecutor>,
    mode: ReadbackMode,
}

impl ProviderExecutionApi for ReadbackOverrideApi {
    delegating_execution_api_no_readback!();

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        ProviderExecutionApi::write_tensor_value(&*self.inner, id, value)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        match self.mode {
            ReadbackMode::Missing => None,
            ReadbackMode::Declined => Some(TensorValue::Opaque),
            ReadbackMode::Short => {
                match ProviderExecutionApi::read_tensor_value(&*self.inner, id) {
                    Some(TensorValue::Host(mut tensor)) => {
                        tensor.data.truncate(tensor.data.len() / 2);
                        Some(TensorValue::Host(tensor))
                    }
                    other => other,
                }
            }
        }
    }
}

#[test]
fn readback_missing_declined_and_short_are_refused_cleanly() {
    for (mode, expected) in [
        (
            ReadbackMode::Missing,
            AsyncStreamError::ReadbackMissing { layer: 0 },
        ),
        (
            ReadbackMode::Declined,
            AsyncStreamError::ReadbackDeclined { layer: 0 },
        ),
        (
            ReadbackMode::Short,
            AsyncStreamError::ReadbackLength {
                layer: 0,
                expected: LAYER,
                actual: LAYER / 2,
            },
        ),
    ] {
        let executor = Arc::new(ReferenceCpuExecutor::new());
        let provider = ApiProvider {
            metadata: streaming_metadata("readback-override"),
            api: Arc::new(ReadbackOverrideApi {
                inner: executor.clone(),
                mode,
            }),
        };
        let mut runtime = Runtime::builder()
            .register_provider(Arc::new(provider))
            .build()
            .unwrap();
        let bytes = pattern(LAYER as usize);
        let layers = layers_for(&bytes, &[LAYER]);
        let source = Arc::new(strict_source_for(&bytes, &layers, false));
        let schedule = runtime
            .plan_provider_weight_stream(
                "readback-override",
                &manifest(LAYER),
                &auth(),
                budget(LAYER, 2 * HOST_PER_LOAD, 1),
                &layers,
            )
            .unwrap();
        let mut run = runtime
            .begin_provider_weight_stream(schedule, source)
            .unwrap();

        let mut calls = 0usize;
        let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
            calls += 1;
            Ok(())
        };
        let error = run.run(&mut consumer).unwrap_err();
        assert_eq!(error, expected, "mode {mode:?}");
        assert_eq!(calls, 0, "unverified read-back bytes are never published");
        assert_eq!(run.state(), RunState::Aborted);
        assert_eq!(run.memory_used_bytes(), 0, "mode {mode:?}: no leak");
        assert_eq!(
            run.live_host_bytes(),
            0,
            "mode {mode:?}: host staging released"
        );
        assert_eq!(
            executor.stored_tensor_count(),
            0,
            "mode {mode:?}: Provider storage cleaned"
        );
    }
}

// ---------------------------------------------------------------------------
// F3: the Reference CPU data-movement declaration validates end to end
// ---------------------------------------------------------------------------

#[test]
fn reference_cpu_declared_upload_validates_and_undeclared_movements_are_refused() {
    let (runtime, _) = reference_runtime();
    let tensor = TensorDescriptor::materialized(
        ShapeDescriptor::new([1]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );

    // The exact declaration the streaming path relies on: f32, dense,
    // RawBytes host encoding, host staging permitted.
    let upload = ComputeDataMovementDescriptor::upload(
        HostBufferDescriptor::new(4, HostBufferEncoding::RawBytes),
        tensor.clone(),
    );
    runtime
        .validate_compute_data_movement(REFERENCE_CPU_PROVIDER_NAME, &[upload])
        .expect("the declared f32/RawBytes/host-staging upload validates");

    // An upload with an undeclared host encoding is still refused.
    let big_endian = ComputeDataMovementDescriptor::upload(
        HostBufferDescriptor::new(4, HostBufferEncoding::BigEndian),
        tensor.clone(),
    );
    assert!(
        runtime
            .validate_compute_data_movement(REFERENCE_CPU_PROVIDER_NAME, &[big_endian])
            .is_err(),
        "an undeclared host encoding remains refused"
    );

    // An undeclared movement kind (Download) is still refused.
    let resource = TensorResourceDescriptor::new(
        TensorResourceId::new("readback-resource"),
        tensor.clone(),
        ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
    );
    let download = ComputeDataMovementDescriptor::download(resource, tensor.clone());
    assert!(
        runtime
            .validate_compute_data_movement(REFERENCE_CPU_PROVIDER_NAME, &[download])
            .is_err(),
        "an undeclared movement kind remains refused"
    );
}

// ---------------------------------------------------------------------------
// Teardown (issue #694 box 6): a refused Provider release keeps the device
// allocation counted
// ---------------------------------------------------------------------------

mod teardown {
    use super::*;

    /// Delegates to a Reference CPU executor, except that it refuses to drop
    /// Provider storage: `release_tensor` fails and the stored bytes stay.
    struct RefusingReleaseApi {
        inner: Arc<ReferenceCpuExecutor>,
    }

    impl ProviderExecutionApi for RefusingReleaseApi {
        fn submit(
            &self,
            request: ProviderExecutionRequest,
        ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
            ProviderExecutionApi::submit(&*self.inner, request)
        }

        fn status(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
            ProviderExecutionApi::status(&*self.inner, handle)
        }

        fn cancel(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
            ProviderExecutionApi::cancel(&*self.inner, handle)
        }

        fn complete(
            &self,
            handle: &ProviderExecutionHandle,
        ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
            ProviderExecutionApi::complete(&*self.inner, handle)
        }

        fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
            ProviderExecutionApi::release(&*self.inner, handle)
        }

        fn write_tensor_value(
            &self,
            id: TensorResourceId,
            value: TensorValue,
        ) -> Result<(), ProviderExecutionError> {
            ProviderExecutionApi::write_tensor_value(&*self.inner, id, value)
        }

        fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
            ProviderExecutionApi::read_tensor_value(&*self.inner, id)
        }

        fn release_tensor(&self, _id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
            Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Release,
                ProviderBinding::new("refusing-release"),
                None,
                "injected release refusal",
            ))
        }

        fn supports_host_tensor_weight_streaming(&self) -> bool {
            true
        }
    }

    #[test]
    fn refused_provider_release_keeps_device_allocation_counted() {
        let executor = Arc::new(ReferenceCpuExecutor::new());
        let provider = ApiProvider {
            metadata: streaming_metadata("refusing-release"),
            api: Arc::new(RefusingReleaseApi {
                inner: executor.clone(),
            }),
        };
        let mut runtime = Runtime::builder()
            .register_provider(Arc::new(provider))
            .build()
            .unwrap();
        let bytes = pattern(LAYER as usize);
        let layers = layers_for(&bytes, &[LAYER]);
        let source = Arc::new(strict_source_for(&bytes, &layers, false));
        let schedule = runtime
            .plan_provider_weight_stream(
                "refusing-release",
                &manifest(LAYER),
                &auth(),
                budget(LAYER, 2 * HOST_PER_LOAD, 1),
                &layers,
            )
            .unwrap();
        let mut run = runtime
            .begin_provider_weight_stream(schedule, source)
            .unwrap();

        let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> { Ok(()) };
        run.step(&mut consumer).expect("load 0 succeeds");
        // The loaded layer is in Provider storage and holds its device
        // allocation; cancel aborts the run.
        assert_eq!(run.memory_used_bytes(), HOST_PER_LOAD + LAYER);
        run.cancel();

        assert_eq!(run.state(), RunState::Aborted);
        assert_eq!(
            executor.stored_tensor_count(),
            1,
            "the refused release left the Provider storage in place"
        );
        assert_eq!(
            active_bytes_of_class(&run, MemoryAllocationClass::ModelArtifact),
            LAYER,
            "the device allocation for the bytes the Provider still holds stays active"
        );
        assert_eq!(
            run.live_device_bytes(),
            LAYER,
            "abort reports the device bytes it could not release"
        );
        assert_eq!(
            run.memory_used_bytes(),
            LAYER,
            "only the device bytes remain"
        );
        assert_eq!(run.live_host_bytes(), 0, "host staging was still released");
    }
}

// ---------------------------------------------------------------------------
// Mapping-path, planner-overflow, worker-panic and MemoryManager refusals
// ---------------------------------------------------------------------------

#[test]
fn mapping_short_read_is_refused_before_any_chunk_is_read() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let mut source = strict_source_for(&bytes, &layers, true);
    source.short_mapping_identity = Some("weight.0".to_string());
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source.clone())
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Read {
            layer: 0,
            error: StreamError::ReadFailed(format!(
                "mapped payload for 'weight.0' holds {} bytes, not the declared {LAYER}",
                LAYER / 2
            )),
        }
    );
    assert_eq!(calls, 0, "a short mapping publishes nothing");
    assert!(
        source
            .chunk_offsets()
            .iter()
            .all(|(identity, _)| identity != "weight.0"),
        "the short mapping is refused before any chunk read"
    );
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn mapping_digest_mismatch_publishes_nothing() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let mut source = strict_source_for(&bytes, &layers, true);
    // The source verifies the declared digest against its true bytes, then
    // hands out a mapping of corrupted bytes: only the worker's own
    // verification of the mapped bytes can catch this.
    source.corrupt_mapping_identity = Some("weight.0".to_string());
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Read {
            layer: 0,
            error: StreamError::DigestMismatch,
        }
    );
    assert_eq!(calls, 0, "unverified mapped bytes are never published");
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(run.memory_used_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

#[test]
fn planner_refuses_offset_plus_length_overflow_before_any_read() {
    let (runtime, _) = reference_runtime();
    let bytes = pattern(LAYER as usize);
    let layers = vec![AsyncLayerRange {
        identity: "weight.0".to_string(),
        offset: u64::MAX - 8,
        len: LAYER,
        sha256: Some(digest(&bytes)),
    }];
    let error = runtime
        .plan_provider_weight_stream(
            REFERENCE_CPU_PROVIDER_NAME,
            &manifest(u64::MAX),
            &auth(),
            budget(2 * LAYER, 2 * HOST_PER_LOAD, 2),
            &layers,
        )
        .unwrap_err();
    assert_eq!(
        error,
        AsyncStreamError::Range {
            layer: 0,
            error: StreamError::OutOfBounds,
        }
    );
}

#[test]
fn worker_panic_is_reported_and_aborts_cleanly() {
    let (mut runtime, executor) = reference_runtime();
    let bytes = pattern(2 * LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER, LAYER]);
    let mut source = strict_source_for(&bytes, &layers, false);
    source.panic_identity = Some("weight.0".to_string());
    let source = Arc::new(source);
    let schedule = plan(
        &runtime,
        &bytes,
        &[LAYER, LAYER],
        2 * LAYER,
        2 * HOST_PER_LOAD,
        2,
    );
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();

    let mut calls = 0usize;
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> {
        calls += 1;
        Ok(())
    };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(error, AsyncStreamError::WorkerPanicked { layer: 0 });
    assert_eq!(calls, 0, "a panicked load publishes nothing");
    assert_eq!(run.state(), RunState::Aborted);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(run.memory_used_bytes(), 0, "every allocation released");
    assert_eq!(run.live_host_bytes(), 0);
    assert_eq!(run.live_device_bytes(), 0);
    assert_eq!(executor.stored_tensor_count(), 0);
}

/// Runs the first load of a 1-layer stream on a Runtime whose MemoryManager
/// holds at most `max_runtime_bytes`, returning the run's error and the
/// bytes it still holds.
fn first_load_under_memory_limit(max_runtime_bytes: u64) -> (AsyncStreamError, u64) {
    let provider = Arc::new(ReferenceCpuProvider::new());
    let executor = provider.executor();
    let mut runtime = Runtime::builder()
        .config(RuntimeConfig {
            memory: MemoryManagerConfig {
                max_runtime_bytes: Some(max_runtime_bytes),
                ..MemoryManagerConfig::default()
            },
            ..RuntimeConfig::default()
        })
        .register_provider(provider)
        .build()
        .unwrap();
    let bytes = pattern(LAYER as usize);
    let layers = layers_for(&bytes, &[LAYER]);
    let source = Arc::new(strict_source_for(&bytes, &layers, false));
    let schedule = plan(&runtime, &bytes, &[LAYER], LAYER, 2 * HOST_PER_LOAD, 1);
    let mut run = runtime
        .begin_provider_weight_stream(schedule, source)
        .unwrap();
    let mut consumer = |_layer: usize, _bytes: &[u8]| -> Result<(), String> { Ok(()) };
    let error = run.run(&mut consumer).unwrap_err();
    assert_eq!(executor.stored_tensor_count(), 0);
    (error, run.memory_used_bytes())
}

#[test]
fn memory_manager_refusing_host_staging_aborts_the_run() {
    // Host staging for the first load needs HOST_PER_LOAD bytes; the limit
    // holds less than that, so the first admission is refused.
    let (error, held) = first_load_under_memory_limit(HOST_PER_LOAD - 1);
    assert!(
        matches!(error, AsyncStreamError::Memory { layer: 0, .. }),
        "expected a MemoryManager refusal of layer 0, got {error:?}"
    );
    assert_eq!(held, 0, "a refused load holds no allocation");
}

#[test]
fn memory_manager_refusing_device_allocation_releases_host_staging() {
    // Host staging (HOST_PER_LOAD) fits, but the device allocation
    // (LAYER more) does not: the host admission must be released again.
    let (error, held) = first_load_under_memory_limit(HOST_PER_LOAD + LAYER - 1);
    assert!(
        matches!(error, AsyncStreamError::Memory { layer: 0, .. }),
        "expected a MemoryManager refusal of layer 0, got {error:?}"
    );
    assert_eq!(held, 0, "the host staging admission is released");
}
