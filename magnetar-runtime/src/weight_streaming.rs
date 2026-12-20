//! D04 authorized bounded weight streaming for `operate-budgeted-weight-residency`.
//!
//! A pure, deterministic planner and executor. [`plan_stream`] turns an ordered
//! list of layer weight ranges, taken from one validated artifact manifest, into
//! a schedule of `Load`, `Consume` and `Release` actions. Loads run ahead of
//! consumption by at most the prefetch depth, and every load is admitted
//! against the device and host staging budgets with the same arithmetic the
//! executor uses. [`StreamRun`] executes that schedule against an injected
//! [`ArtifactRangeSource`]. Device slots move through the D05 transitions of
//! [`StagedBuffer`], and every read goes through [`read_verified_range`], so a
//! consumer sees bytes only after they match their manifest digest.
//!
//! Limits: I/O is synchronous and simulated, so "prefetch" here means schedule
//! order only. Stall and overlap counts are structural, not timed. Nothing
//! reads real files, nothing touches a Provider and nothing is wired into the
//! Runtime. A profile without declared streaming support, or without
//! host-to-device movement, is refused by name before any read.

use crate::weight_residency::{
    ArtifactRangeSource, BufferError, BufferLease, BufferState, LoadOutcome, ProviderMovement,
    RangeAuthorization, RangeRequest, StagedBuffer, StreamError, read_verified_range,
    validate_range,
};
use magnetar_core::CompletionTokenId;
use std::collections::BTreeSet;
use std::fmt;

/// Largest prefetch depth a schedule may request.
pub const MAX_PREFETCH_DEPTH: u32 = 8;

/// The validated artifact a streamed range must belong to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactManifest {
    pub source_id: String,
    pub len_bytes: u64,
}

/// A Provider profile. Streaming is refused unless the profile declares it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamProfile {
    pub name: &'static str,
    pub streaming: bool,
    pub movement: ProviderMovement,
}

/// Bounds for one streamed model. `prefetch_depth` layers may load ahead of
/// the layer being consumed, so at most `prefetch_depth + 1` slots exist.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamBudget {
    pub device_bytes: u64,
    pub host_staging_bytes: u64,
    pub prefetch_depth: u32,
}

/// One layer's weight range inside the artifact. `sha256` is the manifest
/// digest; `None` means the range was never validated and is refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerRange {
    pub offset: u64,
    pub len: u64,
    pub sha256: Option<[u8; 32]>,
}

/// The budget a refused load belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamClass {
    Device,
    HostStaging,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightStreamError {
    ProfileWithoutStreaming {
        profile: &'static str,
    },
    Unsupported {
        profile: &'static str,
        operation: &'static str,
    },
    ZeroBudget,
    InvalidPrefetchDepth {
        depth: u32,
    },
    NoLayers,
    UnvalidatedDigest {
        layer: usize,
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
    Read {
        layer: usize,
        error: StreamError,
    },
    ConsumerFailed {
        layer: usize,
        reason: String,
    },
    /// The run was cancelled or aborted; it takes no further steps.
    RunEnded,
}

impl fmt::Display for WeightStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProfileWithoutStreaming { profile } => {
                write!(f, "provider profile {profile} does not declare streaming")
            }
            Self::Unsupported { profile, operation } => {
                write!(f, "provider profile {profile} does not support {operation}")
            }
            Self::ZeroBudget => write!(f, "device and host staging budgets must be non-zero"),
            Self::InvalidPrefetchDepth { depth } => {
                write!(
                    f,
                    "prefetch depth {depth} is outside 1..={MAX_PREFETCH_DEPTH}"
                )
            }
            Self::NoLayers => write!(f, "a stream needs at least one layer"),
            Self::UnvalidatedDigest { layer } => {
                write!(f, "layer {layer} has no validated manifest digest")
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
            Self::Read { layer, error } => write!(f, "layer {layer} read refused: {error}"),
            Self::ConsumerFailed { layer, reason } => {
                write!(f, "consumer of layer {layer} failed: {reason}")
            }
            Self::RunEnded => write!(f, "stream run has ended"),
        }
    }
}

impl std::error::Error for WeightStreamError {}

/// Consumes one verified layer. The bytes are valid only during the call.
pub type LayerConsumer<'a> = dyn FnMut(usize, &[u8]) -> Result<(), String> + 'a;

/// Host bytes one verified read holds at once: the staged copy of the whole
/// range plus the chunk buffer `read_verified_range` fills while hashing.
fn host_read_bytes(len: u64, chunk_bytes: usize) -> Result<u64, WeightStreamError> {
    let chunk = u64::try_from(chunk_bytes)
        .map_err(|_| WeightStreamError::Arithmetic)?
        .min(len);
    len.checked_add(chunk).ok_or(WeightStreamError::Arithmetic)
}

/// Admits `len` more bytes on top of `resident` device bytes. The host staging
/// budget bounds the single verified read that holds `len` bytes. Only the
/// planner admits loads: a schedule is the sole input to the executor, so the
/// executor needs no second admission.
fn admit(
    resident: u64,
    layer: usize,
    len: u64,
    chunk_bytes: usize,
    budget: &StreamBudget,
) -> Result<u64, WeightStreamError> {
    let host = host_read_bytes(len, chunk_bytes)?;
    if host > budget.host_staging_bytes {
        return Err(WeightStreamError::OverBudget {
            layer,
            class: StreamClass::HostStaging,
            needed: host,
            budget: budget.host_staging_bytes,
        });
    }
    let needed = resident
        .checked_add(len)
        .ok_or(WeightStreamError::Arithmetic)?;
    if needed > budget.device_bytes {
        return Err(WeightStreamError::OverBudget {
            layer,
            class: StreamClass::Device,
            needed,
            budget: budget.device_bytes,
        });
    }
    Ok(needed)
}

/// One step of a schedule. A layer is consumed only after its load, and it is
/// released only after its consume step has returned success.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamAction {
    Load {
        layer: usize,
        buffer: usize,
        generation: u64,
    },
    Consume {
        layer: usize,
        buffer: usize,
    },
    Release {
        layer: usize,
        buffer: usize,
    },
}

/// A validated, admitted schedule. Only [`plan_stream`] builds one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamSchedule {
    profile: &'static str,
    authorization: RangeAuthorization,
    budget: StreamBudget,
    requests: Vec<RangeRequest>,
    actions: Vec<StreamAction>,
    buffer_count: usize,
    peak_device_bytes: u64,
    peak_host_bytes: u64,
    io_bytes: u64,
    overlapped_loads: usize,
    stalled_loads: usize,
}

impl StreamSchedule {
    pub const fn profile(&self) -> &'static str {
        self.profile
    }

    pub fn actions(&self) -> &[StreamAction] {
        &self.actions
    }

    pub const fn buffer_count(&self) -> usize {
        self.buffer_count
    }

    pub const fn layer_count(&self) -> usize {
        self.requests.len()
    }

    pub const fn budget(&self) -> StreamBudget {
        self.budget
    }

    /// Largest number of device bytes held by loaded, not yet released, slots.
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

    /// Loads issued while an earlier layer was still awaiting consumption.
    pub const fn overlapped_loads(&self) -> usize {
        self.overlapped_loads
    }

    /// Loads issued with nothing ahead of the consumer; the consumer waits.
    pub const fn stalled_loads(&self) -> usize {
        self.stalled_loads
    }
}

/// Plans the streamed schedule for `layers`, in order.
///
/// Refuses, before any read, an unauthorized or out-of-bounds range, a missing
/// digest, out-of-order or overlapping ranges, and a layer that cannot fit the
/// budget on its own. Loads run ahead of consumption only while the slot count
/// and the device budget allow.
pub fn plan_stream(
    profile: StreamProfile,
    manifest: &ArtifactManifest,
    authorization: &RangeAuthorization,
    budget: StreamBudget,
    layers: &[LayerRange],
) -> Result<StreamSchedule, WeightStreamError> {
    if !profile.streaming {
        return Err(WeightStreamError::ProfileWithoutStreaming {
            profile: profile.name,
        });
    }
    if !profile.movement.host_to_device {
        return Err(WeightStreamError::Unsupported {
            profile: profile.name,
            operation: "host_to_device",
        });
    }
    if budget.device_bytes == 0 || budget.host_staging_bytes == 0 {
        return Err(WeightStreamError::ZeroBudget);
    }
    if budget.prefetch_depth == 0 || budget.prefetch_depth > MAX_PREFETCH_DEPTH {
        return Err(WeightStreamError::InvalidPrefetchDepth {
            depth: budget.prefetch_depth,
        });
    }
    if layers.is_empty() {
        return Err(WeightStreamError::NoLayers);
    }

    let mut requests = Vec::with_capacity(layers.len());
    let mut previous: Option<(u64, u64)> = None;
    for (layer, range) in layers.iter().enumerate() {
        let Some(sha256) = range.sha256 else {
            return Err(WeightStreamError::UnvalidatedDigest { layer });
        };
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
        .map_err(|error| WeightStreamError::Range { layer, error })?;
        let end = range
            .offset
            .checked_add(range.len)
            .ok_or(WeightStreamError::Arithmetic)?;
        if let Some((previous_offset, previous_end)) = previous {
            if range.offset < previous_offset {
                return Err(WeightStreamError::OutOfOrder { layer });
            }
            if range.offset < previous_end {
                return Err(WeightStreamError::Overlap { layer });
            }
        }
        admit(0, layer, range.len, authorization.chunk_bytes, &budget)?;
        previous = Some((range.offset, end));
        requests.push(request);
    }

    let buffer_count = usize::try_from(budget.prefetch_depth)
        .map_err(|_| WeightStreamError::Arithmetic)?
        .checked_add(1)
        .ok_or(WeightStreamError::Arithmetic)?;
    let layer_count = requests.len();
    let mut free = vec![true; buffer_count];
    let mut slot_of = vec![0usize; layer_count];
    let mut actions = Vec::with_capacity(layer_count.saturating_mul(3));
    let mut resident: u64 = 0;
    let mut peak_device: u64 = 0;
    let mut peak_host: u64 = 0;
    let mut io_bytes: u64 = 0;
    let mut overlapped = 0usize;
    let mut stalled = 0usize;
    let mut generation: u64 = 0;
    let mut next_load = 0usize;
    let mut next_consume = 0usize;

    while next_consume < layer_count {
        while next_load < layer_count && next_load - next_consume < buffer_count {
            let len = requests[next_load].len;
            let Some(buffer) = free.iter().position(|slot| *slot) else {
                break;
            };
            let Ok(next_resident) =
                admit(resident, next_load, len, authorization.chunk_bytes, &budget)
            else {
                break;
            };
            generation = generation
                .checked_add(1)
                .ok_or(WeightStreamError::Arithmetic)?;
            free[buffer] = false;
            slot_of[next_load] = buffer;
            resident = next_resident;
            peak_device = peak_device.max(resident);
            peak_host = peak_host.max(host_read_bytes(len, authorization.chunk_bytes)?);
            io_bytes = io_bytes
                .checked_add(len)
                .ok_or(WeightStreamError::Arithmetic)?;
            if next_load > next_consume {
                overlapped += 1;
            } else {
                stalled += 1;
            }
            actions.push(StreamAction::Load {
                layer: next_load,
                buffer,
                generation,
            });
            next_load += 1;
        }
        if next_load == next_consume {
            return Err(WeightStreamError::NoLoadableLayer {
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
            .checked_sub(requests[next_consume].len)
            .ok_or(WeightStreamError::Arithmetic)?;
        free[buffer] = true;
        next_consume += 1;
    }

    Ok(StreamSchedule {
        profile: profile.name,
        authorization: authorization.clone(),
        budget,
        requests,
        actions,
        buffer_count,
        peak_device_bytes: peak_device,
        peak_host_bytes: peak_host,
        io_bytes,
        overlapped_loads: overlapped,
        stalled_loads: stalled,
    })
}

/// Whether a run is still executing, has consumed every layer, or was aborted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunState {
    Running,
    Finished,
    Aborted,
}

/// Executes a [`StreamSchedule`] one action at a time.
///
/// A failed read, a digest mismatch, a consumer failure or a cancel aborts the
/// run. Abort releases every slot and drops every staged byte, and the run
/// commits nothing: [`Self::committed_layers`] answers only for a finished run.
pub struct StreamRun {
    schedule: StreamSchedule,
    cursor: usize,
    state: RunState,
    buffers: Vec<StagedBuffer>,
    payloads: Vec<Option<Vec<u8>>>,
    leases: Vec<Option<BufferLease>>,
    completed: BTreeSet<CompletionTokenId>,
    committed: Vec<usize>,
    device_peak: u64,
    io_read: u64,
}

impl StreamRun {
    pub fn new(schedule: StreamSchedule) -> Result<Self, WeightStreamError> {
        let slots = schedule.buffer_count;
        let mut buffers = Vec::with_capacity(slots);
        for index in 0..slots {
            let id = u64::try_from(index).map_err(|_| WeightStreamError::Arithmetic)?;
            buffers.push(StagedBuffer::new(id, 1).map_err(WeightStreamError::Buffer)?);
        }
        Ok(Self {
            schedule,
            cursor: 0,
            state: RunState::Running,
            buffers,
            payloads: vec![None; slots],
            leases: vec![None; slots],
            completed: BTreeSet::new(),
            committed: Vec::new(),
            device_peak: 0,
            io_read: 0,
        })
    }

    pub const fn state(&self) -> RunState {
        self.state
    }

    pub fn buffer_states(&self) -> Vec<BufferState> {
        self.buffers.iter().map(StagedBuffer::state).collect()
    }

    /// Device bytes held by every slot that is not EMPTY.
    pub fn device_in_use(&self) -> Result<u64, WeightStreamError> {
        self.buffers
            .iter()
            .filter(|buffer| buffer.state() != BufferState::Empty)
            .try_fold(0u64, |sum, buffer| {
                sum.checked_add(buffer.bytes())
                    .ok_or(WeightStreamError::Arithmetic)
            })
    }

    /// Largest device occupancy the run observed, measured after each load.
    pub const fn device_peak(&self) -> u64 {
        self.device_peak
    }

    /// Bytes read from the artifact, counted when each read is attempted.
    pub const fn io_read(&self) -> u64 {
        self.io_read
    }

    /// The layers committed in order. `Some` only once the run has finished.
    pub fn committed_layers(&self) -> Option<&[usize]> {
        (self.state == RunState::Finished).then_some(self.committed.as_slice())
    }

    /// Executes the next action. Returns `None` once every action has run.
    pub fn step(
        &mut self,
        source: &mut dyn ArtifactRangeSource,
        consumer: &mut LayerConsumer<'_>,
    ) -> Result<Option<StreamAction>, WeightStreamError> {
        match self.state {
            RunState::Aborted => return Err(WeightStreamError::RunEnded),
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
            } => self.load(layer, buffer, generation, source),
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
    pub fn run(
        &mut self,
        source: &mut dyn ArtifactRangeSource,
        consumer: &mut LayerConsumer<'_>,
    ) -> Result<(), WeightStreamError> {
        while self.step(source, consumer)?.is_some() {}
        Ok(())
    }

    /// Cancels a running stream. Every slot is released and nothing is committed.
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
        source: &mut dyn ArtifactRangeSource,
    ) -> Result<(), WeightStreamError> {
        let request = self
            .schedule
            .requests
            .get(layer)
            .cloned()
            .ok_or(WeightStreamError::NoLoadableLayer { layer })?;
        let state = self
            .buffers
            .get(buffer)
            .ok_or(WeightStreamError::NoLoadableLayer { layer })?
            .state();
        if state != BufferState::Empty {
            return Err(WeightStreamError::Buffer(BufferError::InvalidTransition {
                from: state,
                action: "load into",
            }));
        }
        let id = u64::try_from(buffer).map_err(|_| WeightStreamError::Arithmetic)?;
        self.buffers[buffer] =
            StagedBuffer::new(id, request.len).map_err(WeightStreamError::Buffer)?;
        let fence = CompletionTokenId::new(generation, 1);
        self.buffers[buffer]
            .begin_load(generation, fence)
            .map_err(WeightStreamError::Buffer)?;
        self.io_read = self
            .io_read
            .checked_add(request.len)
            .ok_or(WeightStreamError::Arithmetic)?;
        self.device_peak = self.device_peak.max(self.device_in_use()?);

        let read = read_verified_range(source, &self.schedule.authorization, &request);
        let outcome = match &read {
            Ok(_) => LoadOutcome::Finished { validated: true },
            Err(_) => LoadOutcome::Failed,
        };
        self.buffers[buffer]
            .complete_io(outcome)
            .map_err(WeightStreamError::Buffer)?;
        // The simulated device finishes the copy before the slot settles.
        self.completed.insert(fence);
        let settled = self.buffers[buffer].settle(&self.completed);
        match read {
            Ok(bytes) if settled == BufferState::Ready => {
                self.payloads[buffer] = Some(bytes);
                Ok(())
            }
            Ok(_) => Err(WeightStreamError::Buffer(BufferError::InvalidTransition {
                from: settled,
                action: "publish",
            })),
            Err(error) => Err(WeightStreamError::Read { layer, error }),
        }
    }

    fn consume(
        &mut self,
        layer: usize,
        buffer: usize,
        consumer: &mut LayerConsumer<'_>,
    ) -> Result<(), WeightStreamError> {
        let generation = self
            .buffers
            .get(buffer)
            .and_then(StagedBuffer::generation)
            .ok_or(WeightStreamError::Buffer(BufferError::NotReady))?;
        let lease = self
            .buffers
            .get_mut(buffer)
            .ok_or(WeightStreamError::NoLoadableLayer { layer })?
            .lease(generation)
            .map_err(WeightStreamError::Buffer)?;
        self.leases[buffer] = Some(lease);
        let bytes = self
            .payloads
            .get(buffer)
            .and_then(Option::as_deref)
            .ok_or(WeightStreamError::Buffer(BufferError::NotReady))?;
        consumer(layer, bytes).map_err(|reason| WeightStreamError::ConsumerFailed { layer, reason })
    }

    fn release(&mut self, layer: usize, buffer: usize) -> Result<(), WeightStreamError> {
        let lease = self
            .leases
            .get_mut(buffer)
            .and_then(Option::take)
            .ok_or(WeightStreamError::Buffer(BufferError::UnknownLease))?;
        let slot = self
            .buffers
            .get_mut(buffer)
            .ok_or(WeightStreamError::NoLoadableLayer { layer })?;
        slot.release(lease, None)
            .map_err(WeightStreamError::Buffer)?;
        slot.retire().map_err(WeightStreamError::Buffer)?;
        slot.try_reclaim(&self.completed)
            .map_err(WeightStreamError::Buffer)?;
        self.payloads[buffer] = None;
        self.committed.push(layer);
        Ok(())
    }

    /// Releases every slot and drops every staged byte. A slot still waiting on
    /// a device fence stays quarantined until that fence completes.
    fn abort(&mut self) {
        for (index, slot) in self.buffers.iter_mut().enumerate() {
            match slot.state() {
                BufferState::Empty | BufferState::Reclaim => {}
                BufferState::Inflight => {
                    let _ = slot.cancel();
                    let _ = slot.settle(&self.completed);
                }
                BufferState::Ready => {
                    let _ = slot.retire();
                }
                BufferState::Leased => {
                    if let Some(lease) = self.leases[index].take() {
                        let _ = slot.release(lease, None);
                    }
                    let _ = slot.retire();
                }
            }
            let _ = slot.try_reclaim(&self.completed);
            self.payloads[index] = None;
            self.leases[index] = None;
        }
        self.committed.clear();
        self.state = RunState::Aborted;
    }
}
