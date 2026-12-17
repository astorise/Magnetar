//! Logical weight residency for `operate-budgeted-weight-residency`
//! (D02 plan, D03 cost-aware policy, D04 verified range reads, D05
//! completion-safe staged buffers, D11 class quotas and pressure admission).
//!
//! This is host-side bookkeeping. It owns decisions and accounting; it never
//! allocates device memory, never talks to a Provider and never receives
//! native handles. Byte payloads are only handed back to the caller once a
//! buffer is `READY`, which requires a successful, validated load and a
//! completed device fence. The whole planner is disabled by default; every
//! mutating operation returns [`ResidencyError::Disabled`] until
//! [`WeightResidencyOptions::enabled`] is used.

use crate::ModelInstanceId;
use crate::model_instance_quota::{ModelInstanceQuotaError, ModelInstanceQuotaLedger};
use magnetar_core::CompletionTokenId;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Largest chunk a verified range read may use as its bounded host buffer.
pub const MAX_RANGE_CHUNK_BYTES: usize = 1 << 20;

/// Residency tiers a weight replica can occupy, from coldest to hottest.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ResidencyTier {
    Ssd,
    Ram,
    Vram,
}

/// Memory classes that share one model instance's residency budget.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ResidencyClass {
    Weights,
    Kv,
    Workspace,
    Prefetch,
    Capture,
}

impl ResidencyClass {
    /// Classes that speculative work uses. They are the first to be refused
    /// as memory pressure rises.
    const fn is_speculative(self) -> bool {
        matches!(self, Self::Prefetch | Self::Capture)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum PressureLevel {
    #[default]
    Normal,
    High,
    Critical,
}

impl PressureLevel {
    /// Share of the weight budget the policy may keep resident under pressure.
    const fn budget_percent(self) -> u64 {
        match self {
            Self::Normal => 100,
            Self::High => 50,
            Self::Critical => 25,
        }
    }
}

/// Off by default. A planner built with [`Self::disabled`] changes no state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightResidencyOptions {
    enabled: bool,
    /// A candidate policy must cut predicted stall by more than this share of
    /// the current plan's stall before the plan switches (hysteresis).
    hysteresis_percent: u64,
}

impl WeightResidencyOptions {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            hysteresis_percent: 10,
        }
    }

    pub const fn enabled(hysteresis_percent: u64) -> Self {
        Self {
            enabled: true,
            hysteresis_percent,
        }
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl Default for WeightResidencyOptions {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyError {
    Disabled,
    InvalidQuota(&'static str),
    ZeroBytes,
    UnknownShard(WeightShardId),
    DuplicateShard(WeightShardId),
    Budget(BudgetRefusal),
    Tier(TierRefusal),
    ShardPinned(WeightShardId),
    NoReplica(WeightShardId),
    NotReachable {
        shard: WeightShardId,
        tier: ResidencyTier,
    },
    AlreadyPlaced {
        shard: WeightShardId,
        tier: ResidencyTier,
    },
    UnknownLease,
    ReleaseExceedsUsage(ResidencyClass),
    Buffer(BufferError),
    Unsupported {
        operation: &'static str,
    },
    Stream(StreamError),
    /// The plan was taken before a later state change; it must be re-planned.
    StalePlan {
        plan_epoch: u64,
        current_epoch: u64,
    },
    AlreadyEnabled,
}

impl fmt::Display for ResidencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => write!(f, "weight residency is disabled"),
            Self::InvalidQuota(reason) => write!(f, "invalid residency quota: {reason}"),
            Self::ZeroBytes => write!(f, "residency requests must be non-empty"),
            Self::UnknownShard(id) => write!(f, "weight shard {id:?} is not registered"),
            Self::DuplicateShard(id) => write!(f, "weight shard {id:?} is already registered"),
            Self::Budget(refusal) => write!(f, "residency budget refused: {refusal:?}"),
            Self::Tier(refusal) => write!(f, "tier capacity refused: {refusal:?}"),
            Self::ShardPinned(id) => write!(f, "weight shard {id:?} is pinned"),
            Self::NoReplica(id) => write!(f, "weight shard {id:?} has no resident replica"),
            Self::NotReachable { shard, tier } => {
                write!(f, "weight shard {shard:?} on {tier:?} is not reachable")
            }
            Self::AlreadyPlaced { shard, tier } => {
                write!(f, "weight shard {shard:?} already has a {tier:?} replica")
            }
            Self::UnknownLease => write!(f, "residency lease is not active"),
            Self::ReleaseExceedsUsage(class) => {
                write!(f, "release exceeds the {class:?} usage")
            }
            Self::Buffer(error) => write!(f, "staged buffer: {error}"),
            Self::Unsupported { operation } => {
                write!(
                    f,
                    "provider does not support {operation}; refused before any read"
                )
            }
            Self::Stream(error) => write!(f, "verified range read: {error}"),
            Self::StalePlan {
                plan_epoch,
                current_epoch,
            } => write!(
                f,
                "residency plan epoch {plan_epoch} is stale; current epoch is {current_epoch}"
            ),
            Self::AlreadyEnabled => write!(f, "weight residency is already enabled"),
        }
    }
}

impl std::error::Error for ResidencyError {}

/// Identity of one weight shard (a tensor group that moves as a unit).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct WeightShardId(u64);

impl WeightShardId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }
}

// ---------------------------------------------------------------------------
// D11: class quotas and pressure-driven admission
// ---------------------------------------------------------------------------

/// Separate quotas per class plus one total. A class that is not listed has a
/// zero quota. Classes may oversubscribe the total; admission enforces both.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClassQuotas {
    total_bytes: u64,
    class_bytes: BTreeMap<ResidencyClass, u64>,
}

impl ClassQuotas {
    pub fn new(
        total_bytes: u64,
        classes: impl IntoIterator<Item = (ResidencyClass, u64)>,
    ) -> Result<Self, ResidencyError> {
        if total_bytes == 0 {
            return Err(ResidencyError::InvalidQuota(
                "total must be greater than zero",
            ));
        }
        let mut class_bytes = BTreeMap::new();
        for (class, bytes) in classes {
            if bytes == 0 {
                return Err(ResidencyError::InvalidQuota(
                    "class quota must be greater than zero",
                ));
            }
            if bytes > total_bytes {
                return Err(ResidencyError::InvalidQuota(
                    "class quota exceeds the total",
                ));
            }
            if class_bytes.insert(class, bytes).is_some() {
                return Err(ResidencyError::InvalidQuota("class listed twice"));
            }
        }
        Ok(Self {
            total_bytes,
            class_bytes,
        })
    }

    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn quota_of(&self, class: ResidencyClass) -> u64 {
        self.class_bytes.get(&class).copied().unwrap_or(0)
    }

    /// Checks that the whole residency budget fits the instance's quota in the
    /// shared ledger. Nothing is changed.
    pub fn check_fits_instance(
        &self,
        ledger: &ModelInstanceQuotaLedger,
        model: &ModelInstanceId,
    ) -> Result<(), ResidencyError> {
        let quota = ledger
            .quota_of(model)
            .map_err(|error: ModelInstanceQuotaError| {
                ResidencyError::InvalidQuota(match error {
                    ModelInstanceQuotaError::UnknownModel(_) => "model is not registered",
                    _ => "model quota unavailable",
                })
            })?;
        if self.total_bytes > quota {
            return Err(ResidencyError::InvalidQuota(
                "residency total exceeds the instance quota",
            ));
        }
        Ok(())
    }
}

/// Why an admission was refused. `exhausted` names the class or the total
/// (or the pressure level) that refused it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetRefusal {
    pub class: ResidencyClass,
    pub requested: u64,
    pub class_remaining: u64,
    pub total_remaining: u64,
    pub exhausted: Exhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Exhausted {
    Class(ResidencyClass),
    Total,
    Pressure(PressureLevel),
}

/// Accounting of admitted bytes against [`ClassQuotas`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClassBudget {
    quotas: ClassQuotas,
    used: BTreeMap<ResidencyClass, u64>,
    total_used: u64,
}

impl ClassBudget {
    pub fn new(quotas: ClassQuotas) -> Self {
        Self {
            quotas,
            used: BTreeMap::new(),
            total_used: 0,
        }
    }

    pub fn used(&self, class: ResidencyClass) -> u64 {
        self.used.get(&class).copied().unwrap_or(0)
    }

    pub const fn total_used(&self) -> u64 {
        self.total_used
    }

    /// Admits `bytes` of `class` under `pressure`. Speculative classes are
    /// refused at `High` and above; `Workspace` is refused at `Critical`.
    /// Nothing changes on refusal.
    pub fn admit(
        &mut self,
        class: ResidencyClass,
        bytes: u64,
        pressure: PressureLevel,
    ) -> Result<(), BudgetRefusal> {
        let class_remaining = self.quotas.quota_of(class).saturating_sub(self.used(class));
        let total_remaining = self.quotas.total_bytes().saturating_sub(self.total_used);
        let refuse = |exhausted| BudgetRefusal {
            class,
            requested: bytes,
            class_remaining,
            total_remaining,
            exhausted,
        };
        let pressure_refuses = match pressure {
            PressureLevel::Normal => false,
            PressureLevel::High => class.is_speculative(),
            PressureLevel::Critical => class.is_speculative() || class == ResidencyClass::Workspace,
        };
        if pressure_refuses {
            return Err(refuse(Exhausted::Pressure(pressure)));
        }
        if bytes > class_remaining {
            return Err(refuse(Exhausted::Class(class)));
        }
        if bytes > total_remaining {
            return Err(refuse(Exhausted::Total));
        }
        *self.used.entry(class).or_insert(0) += bytes;
        self.total_used += bytes;
        Ok(())
    }

    pub fn release(&mut self, class: ResidencyClass, bytes: u64) -> Result<(), ResidencyError> {
        let used = self.used(class);
        if bytes > used {
            return Err(ResidencyError::ReleaseExceedsUsage(class));
        }
        self.used.insert(class, used - bytes);
        self.total_used -= bytes;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Physical tier capacity with accounted leases (D02)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TierRefusal {
    pub tier: ResidencyTier,
    pub requested: u64,
    pub remaining: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct TierLedger {
    capacity: BTreeMap<ResidencyTier, u64>,
    reserved: BTreeMap<ResidencyTier, u64>,
    leases: BTreeMap<u64, (ResidencyTier, u64)>,
    next_lease: u64,
}

impl TierLedger {
    fn reserve(&mut self, tier: ResidencyTier, bytes: u64) -> Result<u64, TierRefusal> {
        let capacity = self.capacity.get(&tier).copied().unwrap_or(0);
        let reserved = self.reserved.get(&tier).copied().unwrap_or(0);
        let remaining = capacity - reserved;
        if bytes > remaining {
            return Err(TierRefusal {
                tier,
                requested: bytes,
                remaining,
            });
        }
        self.reserved.insert(tier, reserved + bytes);
        self.next_lease += 1;
        self.leases.insert(self.next_lease, (tier, bytes));
        Ok(self.next_lease)
    }

    fn release(&mut self, lease: u64) -> Option<(ResidencyTier, u64)> {
        let (tier, bytes) = self.leases.remove(&lease)?;
        let reserved = self.reserved.get(&tier).copied().unwrap_or(0);
        self.reserved.insert(tier, reserved - bytes);
        Some((tier, bytes))
    }
}

// ---------------------------------------------------------------------------
// D05: completion-safe staged buffers
// ---------------------------------------------------------------------------

/// Observable buffer state, in the order of the design's transitions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BufferState {
    Empty,
    Inflight,
    Ready,
    Leased,
    Reclaim,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Slot {
    Empty,
    /// Load submitted. `io` is `None` until the I/O outcome is known.
    /// `cancelled` is sticky: a cancelled load can never become READY.
    Inflight {
        generation: u64,
        fence: CompletionTokenId,
        io: Option<bool>,
    },
    /// `fences` are the consumer fences of every lease released so far for
    /// this generation; they carry through to RECLAIM.
    Ready {
        generation: u64,
        fences: BTreeSet<CompletionTokenId>,
    },
    Leased {
        generation: u64,
        leases: BTreeSet<u64>,
        retiring: bool,
        fences: BTreeSet<CompletionTokenId>,
    },
    /// Quarantined or retired. Memory is reusable only once every fence in
    /// `fences` has completed.
    Reclaim {
        fences: BTreeSet<CompletionTokenId>,
    },
}

/// Opaque lease on a READY generation. Released exactly once.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferLease {
    buffer: u64,
    generation: u64,
    serial: u64,
}

impl BufferLease {
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoadOutcome {
    /// I/O finished; `validated` is true only when every byte was verified.
    Finished { validated: bool },
    /// I/O failed or was cancelled before completion.
    Failed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BufferError {
    ZeroBytes,
    InvalidTransition {
        from: BufferState,
        action: &'static str,
    },
    GenerationNotNewer {
        requested: u64,
        last: u64,
    },
    StaleGeneration {
        requested: u64,
        current: u64,
    },
    Retiring,
    NotReady,
    UnknownLease,
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBytes => write!(f, "buffer size must be greater than zero"),
            Self::InvalidTransition { from, action } => {
                write!(f, "cannot {action} a buffer in state {from:?}")
            }
            Self::GenerationNotNewer { requested, last } => {
                write!(f, "generation {requested} is not newer than {last}")
            }
            Self::StaleGeneration { requested, current } => {
                write!(f, "generation {requested} is not the current {current}")
            }
            Self::Retiring => write!(f, "buffer is retiring and takes no new leases"),
            Self::NotReady => write!(f, "buffer is not READY"),
            Self::UnknownLease => write!(f, "buffer lease is not active"),
        }
    }
}

/// Double/triple-buffer slot following EMPTY -> INFLIGHT -> READY -> LEASED
/// -> RECLAIM. READY is reached only from a validated, successful load whose
/// device fence has completed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StagedBuffer {
    id: u64,
    bytes: u64,
    slot: Slot,
    last_generation: Option<u64>,
    next_serial: u64,
}

impl StagedBuffer {
    pub fn new(id: u64, bytes: u64) -> Result<Self, BufferError> {
        if bytes == 0 {
            return Err(BufferError::ZeroBytes);
        }
        Ok(Self {
            id,
            bytes,
            slot: Slot::Empty,
            last_generation: None,
            next_serial: 0,
        })
    }

    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn state(&self) -> BufferState {
        match self.slot {
            Slot::Empty => BufferState::Empty,
            Slot::Inflight { .. } => BufferState::Inflight,
            Slot::Ready { .. } => BufferState::Ready,
            Slot::Leased { .. } => BufferState::Leased,
            Slot::Reclaim { .. } => BufferState::Reclaim,
        }
    }

    /// The generation the buffer holds, when it holds one.
    pub fn generation(&self) -> Option<u64> {
        match self.slot {
            Slot::Inflight { generation, .. }
            | Slot::Ready { generation, .. }
            | Slot::Leased { generation, .. } => Some(generation),
            Slot::Empty | Slot::Reclaim { .. } => None,
        }
    }

    /// Starts a load for `generation`, which must be newer than any earlier one.
    pub fn begin_load(
        &mut self,
        generation: u64,
        fence: CompletionTokenId,
    ) -> Result<(), BufferError> {
        let from = self.state();
        if from != BufferState::Empty {
            return Err(BufferError::InvalidTransition {
                from,
                action: "begin a load on",
            });
        }
        if let Some(last) = self.last_generation
            && generation <= last
        {
            return Err(BufferError::GenerationNotNewer {
                requested: generation,
                last,
            });
        }
        self.last_generation = Some(generation);
        self.slot = Slot::Inflight {
            generation,
            fence,
            io: None,
        };
        Ok(())
    }

    /// Records the I/O outcome of the inflight load. Only the first outcome counts.
    pub fn complete_io(&mut self, outcome: LoadOutcome) -> Result<(), BufferError> {
        let from = self.state();
        match &mut self.slot {
            Slot::Inflight { io, .. } if io.is_none() => {
                *io = Some(match outcome {
                    LoadOutcome::Finished { validated } => validated,
                    LoadOutcome::Failed => false,
                });
                Ok(())
            }
            _ => Err(BufferError::InvalidTransition {
                from,
                action: "complete I/O on",
            }),
        }
    }

    /// Cancels the inflight load. It can never become READY afterwards.
    pub fn cancel(&mut self) -> Result<(), BufferError> {
        let from = self.state();
        match &mut self.slot {
            Slot::Inflight { io, .. } => {
                *io = Some(false);
                Ok(())
            }
            _ => Err(BufferError::InvalidTransition {
                from,
                action: "cancel",
            }),
        }
    }

    /// Advances an inflight load once its I/O has finished. A validated load
    /// with a completed fence becomes READY. A rejected load is quarantined
    /// until its fence completes, then becomes EMPTY. Returns the new state.
    pub fn settle(&mut self, completed: &BTreeSet<CompletionTokenId>) -> BufferState {
        let Slot::Inflight {
            generation,
            fence,
            io,
        } = &self.slot
        else {
            return self.state();
        };
        let (generation, fence, io) = (*generation, *fence, *io);
        let fence_done = completed.contains(&fence);
        match io {
            Some(true) if fence_done => {
                self.slot = Slot::Ready {
                    generation,
                    fences: BTreeSet::new(),
                };
            }
            Some(false) if fence_done => {
                self.slot = Slot::Empty;
            }
            Some(false) => {
                self.slot = Slot::Reclaim {
                    fences: BTreeSet::from([fence]),
                };
            }
            _ => {}
        }
        self.state()
    }

    /// Leases the READY generation `generation`. Fails for any other state.
    pub fn lease(&mut self, generation: u64) -> Result<BufferLease, BufferError> {
        match &mut self.slot {
            Slot::Ready {
                generation: current,
                fences,
            } => {
                if *current != generation {
                    return Err(BufferError::StaleGeneration {
                        requested: generation,
                        current: *current,
                    });
                }
                let fences = std::mem::take(fences);
                self.next_serial += 1;
                let serial = self.next_serial;
                let mut leases = BTreeSet::new();
                leases.insert(serial);
                self.slot = Slot::Leased {
                    generation,
                    leases,
                    retiring: false,
                    fences,
                };
                Ok(BufferLease {
                    buffer: self.id,
                    generation,
                    serial,
                })
            }
            Slot::Leased {
                generation: current,
                leases,
                retiring,
                ..
            } => {
                if *current != generation {
                    return Err(BufferError::StaleGeneration {
                        requested: generation,
                        current: *current,
                    });
                }
                if *retiring {
                    return Err(BufferError::Retiring);
                }
                self.next_serial += 1;
                let serial = self.next_serial;
                leases.insert(serial);
                Ok(BufferLease {
                    buffer: self.id,
                    generation,
                    serial,
                })
            }
            _ => Err(BufferError::NotReady),
        }
    }

    /// Releases a lease. `consumer_fence`, when given, is retained with every
    /// other consumer fence of this generation: the buffer cannot be reclaimed
    /// until all of them have completed, whether or not the generation is
    /// retiring and whether the buffer returns to READY or not.
    pub fn release(
        &mut self,
        lease: BufferLease,
        consumer_fence: Option<CompletionTokenId>,
    ) -> Result<BufferState, BufferError> {
        if lease.buffer != self.id {
            return Err(BufferError::UnknownLease);
        }
        let Slot::Leased {
            generation,
            leases,
            retiring,
            fences,
        } = &mut self.slot
        else {
            return Err(BufferError::UnknownLease);
        };
        if *generation != lease.generation || !leases.remove(&lease.serial) {
            return Err(BufferError::UnknownLease);
        }
        if let Some(fence) = consumer_fence {
            fences.insert(fence);
        }
        if leases.is_empty() {
            let fences = std::mem::take(fences);
            self.slot = if *retiring {
                Slot::Reclaim { fences }
            } else {
                Slot::Ready {
                    generation: lease.generation,
                    fences,
                }
            };
        }
        Ok(self.state())
    }

    /// Retires a READY buffer, or marks a leased one to retire on its last
    /// release. An inflight load must be cancelled, not retired.
    pub fn retire(&mut self) -> Result<BufferState, BufferError> {
        let from = self.state();
        match &mut self.slot {
            Slot::Ready { fences, .. } => {
                let fences = std::mem::take(fences);
                self.slot = Slot::Reclaim { fences };
            }
            Slot::Leased { retiring, .. } => *retiring = true,
            _ => {
                return Err(BufferError::InvalidTransition {
                    from,
                    action: "retire",
                });
            }
        }
        Ok(self.state())
    }

    /// Returns the buffer to EMPTY once every quarantine fence has completed.
    pub fn try_reclaim(
        &mut self,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<BufferState, BufferError> {
        let from = self.state();
        match &self.slot {
            Slot::Reclaim { fences } if fences.is_subset(completed) => {
                self.slot = Slot::Empty;
            }
            Slot::Reclaim { .. } => {}
            _ => {
                return Err(BufferError::InvalidTransition {
                    from,
                    action: "reclaim",
                });
            }
        }
        Ok(self.state())
    }
}

// ---------------------------------------------------------------------------
// D04: authorized, bounded, verified range reads
// ---------------------------------------------------------------------------

/// A local artifact the caller authorized for streaming.
pub trait ArtifactRangeSource {
    fn source_id(&self) -> &str;
    fn len_bytes(&self) -> u64;
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String>;
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RangeAuthorization {
    pub source_id: String,
    pub max_range_bytes: u64,
    pub chunk_bytes: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RangeRequest {
    pub offset: u64,
    pub len: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamError {
    Unauthorized,
    OutOfBounds,
    Empty,
    RangeTooLarge { len: u64, max: u64 },
    InvalidChunk { chunk: usize },
    ReadFailed(String),
    DigestMismatch,
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthorized => write!(f, "source is not authorized"),
            Self::OutOfBounds => write!(f, "range exceeds the artifact"),
            Self::Empty => write!(f, "range is empty"),
            Self::RangeTooLarge { len, max } => write!(f, "range of {len} bytes exceeds {max}"),
            Self::InvalidChunk { chunk } => write!(f, "chunk size {chunk} is out of bounds"),
            Self::ReadFailed(reason) => write!(f, "source read failed: {reason}"),
            Self::DigestMismatch => write!(f, "range bytes do not match the expected digest"),
        }
    }
}

/// Checks authorization and bounds of a range request without reading. Returns
/// the range length as `usize`.
pub fn validate_range(
    source_id: &str,
    source_len: u64,
    authorization: &RangeAuthorization,
    request: &RangeRequest,
) -> Result<usize, StreamError> {
    if source_id != authorization.source_id {
        return Err(StreamError::Unauthorized);
    }
    if request.len == 0 {
        return Err(StreamError::Empty);
    }
    if request.len > authorization.max_range_bytes {
        return Err(StreamError::RangeTooLarge {
            len: request.len,
            max: authorization.max_range_bytes,
        });
    }
    let end = request
        .offset
        .checked_add(request.len)
        .ok_or(StreamError::OutOfBounds)?;
    if end > source_len {
        return Err(StreamError::OutOfBounds);
    }
    if authorization.chunk_bytes == 0 || authorization.chunk_bytes > MAX_RANGE_CHUNK_BYTES {
        return Err(StreamError::InvalidChunk {
            chunk: authorization.chunk_bytes,
        });
    }
    usize::try_from(request.len).map_err(|_| StreamError::RangeTooLarge {
        len: request.len,
        max: authorization.max_range_bytes,
    })
}

/// Reads one authorized range in bounded chunks and returns its bytes only
/// when the whole range matches its SHA-256. Unverified bytes are dropped.
pub fn read_verified_range(
    source: &mut dyn ArtifactRangeSource,
    authorization: &RangeAuthorization,
    request: &RangeRequest,
) -> Result<Vec<u8>, StreamError> {
    let total = validate_range(
        source.source_id(),
        source.len_bytes(),
        authorization,
        request,
    )?;
    let mut staged = Vec::with_capacity(total);
    let mut chunk = vec![0u8; authorization.chunk_bytes.min(total)];
    let mut hasher = Sha256::new();
    let mut done: u64 = 0;
    while done < request.len {
        let remaining = request.len - done;
        let take = usize::try_from(remaining).map_or(chunk.len(), |left| left.min(chunk.len()));
        let slice = &mut chunk[..take];
        source
            .read_at(request.offset + done, slice)
            .map_err(StreamError::ReadFailed)?;
        hasher.update(&*slice);
        staged.extend_from_slice(slice);
        done += take as u64;
    }
    let digest = hasher.finalize();
    if digest.as_slice() != request.sha256 {
        return Err(StreamError::DigestMismatch);
    }
    Ok(staged)
}

/// What the Provider can move. Movement to a device is refused up front.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProviderMovement {
    pub host_to_device: bool,
}

// ---------------------------------------------------------------------------
// D03: measured transfer cost and the cost-aware residency policy
// ---------------------------------------------------------------------------

const COST_WINDOW_SAMPLES: u32 = 32;

/// Measured transfer cost. Keeps a bounded, decaying window of samples.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TransferCostModel {
    observed_bytes: u64,
    observed_ns: u64,
    samples: u32,
}

impl TransferCostModel {
    pub fn record(&mut self, bytes: u64, nanos: u64) {
        self.observed_bytes = self.observed_bytes.saturating_add(bytes);
        self.observed_ns = self.observed_ns.saturating_add(nanos);
        self.samples += 1;
        if self.samples >= COST_WINDOW_SAMPLES {
            self.observed_bytes /= 2;
            self.observed_ns /= 2;
            self.samples = COST_WINDOW_SAMPLES / 2;
        }
    }

    /// Predicted nanoseconds to move `bytes`, or `None` without measurements.
    pub fn predict_ns(&self, bytes: u64) -> Option<u64> {
        if self.observed_bytes == 0 {
            return None;
        }
        let predicted =
            u128::from(bytes) * u128::from(self.observed_ns) / u128::from(self.observed_bytes);
        Some(u64::try_from(predicted).unwrap_or(u64::MAX))
    }
}

/// One weight shard the policy may keep resident.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidencyCandidate {
    pub shard: WeightShardId,
    pub bytes: u64,
    /// Uses observed in the recent window.
    pub uses_in_window: u32,
    /// Predicted time until next use, in nanoseconds. `None` is unknown.
    pub predicted_next_use_ns: Option<u64>,
    /// Measured conversion cost paid on each reload, in nanoseconds.
    pub conversion_ns: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolicyKind {
    CostAware,
    FixedBudgetSoonest,
    StreamAll,
    Conservative,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolicyReason {
    Selected,
    /// The best candidate did not beat the current plan by the hysteresis margin.
    Hysteresis,
    /// A prediction or measurement is missing.
    PredictionMissing,
    /// The keep set changed on too many recent decisions.
    Oscillation,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlternativeCost {
    pub kind: PolicyKind,
    pub keep_bytes: u64,
    pub predicted_stall_ns: u64,
}

/// Auditable record of one residency decision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolicyDecision {
    pub kind: PolicyKind,
    pub reason: PolicyReason,
    pub keep: BTreeSet<WeightShardId>,
    pub effective_budget_bytes: u64,
    pub predicted_stall_ns: u64,
    pub alternatives: Vec<AlternativeCost>,
}

/// Decision memory used for hysteresis and oscillation detection.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PolicyHistory {
    last_keep: Option<BTreeSet<WeightShardId>>,
    /// One entry per decision: true when the keep set changed.
    changes: std::collections::VecDeque<bool>,
}

const OSCILLATION_WINDOW: usize = 8;
const OSCILLATION_CHANGES: usize = 4;

impl PolicyHistory {
    fn record(&mut self, keep: &BTreeSet<WeightShardId>) {
        let changed = self.last_keep.as_ref().is_some_and(|last| last != keep);
        self.changes.push_back(changed);
        if self.changes.len() > OSCILLATION_WINDOW {
            self.changes.pop_front();
        }
        self.last_keep = Some(keep.clone());
    }

    fn oscillating(&self) -> bool {
        self.changes.iter().filter(|changed| **changed).count() >= OSCILLATION_CHANGES
    }
}

/// Stall cost of keeping `keep` resident: every candidate outside it reloads
/// on each of its uses. Returns `None` when a reload cost is unknown.
fn predicted_stall(
    candidates: &[ResidencyCandidate],
    keep: &BTreeSet<WeightShardId>,
    cost: &TransferCostModel,
) -> Option<u64> {
    let mut stall: u64 = 0;
    for candidate in candidates {
        if keep.contains(&candidate.shard) {
            continue;
        }
        let reload = cost
            .predict_ns(candidate.bytes)?
            .saturating_add(candidate.conversion_ns);
        stall = stall.saturating_add(reload.saturating_mul(u64::from(candidate.uses_in_window)));
    }
    Some(stall)
}

fn keep_under_budget(
    order: &[&ResidencyCandidate],
    budget_bytes: u64,
) -> (BTreeSet<WeightShardId>, u64) {
    let mut keep = BTreeSet::new();
    let mut used: u64 = 0;
    for candidate in order {
        if used.saturating_add(candidate.bytes) <= budget_bytes {
            used += candidate.bytes;
            keep.insert(candidate.shard);
        }
    }
    (keep, used)
}

/// Chooses the residency set for `candidates` under `budget_bytes`, scaled by
/// `pressure`. `current` is the set resident now. Missing predictions fall back
/// to a conservative policy that keeps only what is already resident and fits.
pub fn decide_residency(
    candidates: &[ResidencyCandidate],
    budget_bytes: u64,
    pressure: PressureLevel,
    cost: &TransferCostModel,
    current: &BTreeSet<WeightShardId>,
    options: WeightResidencyOptions,
    history: &mut PolicyHistory,
) -> PolicyDecision {
    let effective = budget_bytes.saturating_mul(pressure.budget_percent()) / 100;
    let conservative = |reason: PolicyReason, history: &mut PolicyHistory| {
        let mut order: Vec<&ResidencyCandidate> = candidates
            .iter()
            .filter(|c| current.contains(&c.shard))
            .collect();
        order.sort_by_key(|c| (std::cmp::Reverse(c.uses_in_window), c.shard));
        let (keep, _) = keep_under_budget(&order, effective);
        history.record(&keep);
        PolicyDecision {
            kind: PolicyKind::Conservative,
            reason,
            predicted_stall_ns: 0,
            effective_budget_bytes: effective,
            alternatives: Vec::new(),
            keep,
        }
    };

    if history.oscillating() {
        return conservative(PolicyReason::Oscillation, history);
    }
    let all_predicted = candidates
        .iter()
        .all(|c| c.predicted_next_use_ns.is_some() && cost.predict_ns(c.bytes).is_some());
    if candidates.is_empty() {
        let keep = BTreeSet::new();
        history.record(&keep);
        return PolicyDecision {
            kind: PolicyKind::StreamAll,
            reason: PolicyReason::Selected,
            keep,
            effective_budget_bytes: effective,
            predicted_stall_ns: 0,
            alternatives: Vec::new(),
        };
    }
    if !all_predicted {
        return conservative(PolicyReason::PredictionMissing, history);
    }

    // Cost-aware order: value per byte, value = uses * reload cost.
    let mut by_density: Vec<&ResidencyCandidate> = candidates.iter().collect();
    by_density.sort_by(|a, b| {
        let density = |c: &ResidencyCandidate| {
            let reload = cost
                .predict_ns(c.bytes)
                .unwrap_or(0)
                .saturating_add(c.conversion_ns);
            let value = u128::from(reload) * u128::from(c.uses_in_window);
            value * 1_000_000 / u128::from(c.bytes.max(1))
        };
        density(b).cmp(&density(a)).then(a.shard.cmp(&b.shard))
    });
    // Fixed-budget alternative: keep whatever is needed soonest.
    let mut by_soonest: Vec<&ResidencyCandidate> = candidates.iter().collect();
    by_soonest.sort_by(|a, b| {
        a.predicted_next_use_ns
            .cmp(&b.predicted_next_use_ns)
            .then(a.shard.cmp(&b.shard))
    });

    let (cost_keep, cost_used) = keep_under_budget(&by_density, effective);
    let (soon_keep, soon_used) = keep_under_budget(&by_soonest, effective);
    let stream_keep = BTreeSet::new();

    let mut scored: Vec<(PolicyKind, BTreeSet<WeightShardId>, u64, u64)> = Vec::new();
    for (kind, keep, used) in [
        (PolicyKind::CostAware, cost_keep, cost_used),
        (PolicyKind::FixedBudgetSoonest, soon_keep, soon_used),
        (PolicyKind::StreamAll, stream_keep, 0),
    ] {
        let stall = predicted_stall(candidates, &keep, cost).unwrap_or(u64::MAX);
        scored.push((kind, keep, used, stall));
    }
    let alternatives = scored
        .iter()
        .map(|(kind, _, used, stall)| AlternativeCost {
            kind: *kind,
            keep_bytes: *used,
            predicted_stall_ns: *stall,
        })
        .collect();
    let (best_kind, best_keep, _, best_stall) = scored
        .iter()
        .min_by_key(|(_, _, _, stall)| *stall)
        .cloned()
        .unwrap_or((PolicyKind::StreamAll, BTreeSet::new(), 0, u64::MAX));

    // Hysteresis: stay on the current plan unless the switch saves enough.
    let current_feasible: BTreeSet<WeightShardId> = {
        let mut order: Vec<&ResidencyCandidate> = candidates
            .iter()
            .filter(|c| current.contains(&c.shard))
            .collect();
        order.sort_by_key(|c| c.shard);
        keep_under_budget(&order, effective).0
    };
    let current_stall = predicted_stall(candidates, &current_feasible, cost).unwrap_or(u64::MAX);
    let margin = current_stall / 100 * options.hysteresis_percent;
    if best_keep != current_feasible && best_stall.saturating_add(margin) >= current_stall {
        let keep = current_feasible;
        history.record(&keep);
        return PolicyDecision {
            kind: PolicyKind::Conservative,
            reason: PolicyReason::Hysteresis,
            keep,
            effective_budget_bytes: effective,
            predicted_stall_ns: current_stall,
            alternatives,
        };
    }
    history.record(&best_keep);
    PolicyDecision {
        kind: best_kind,
        reason: PolicyReason::Selected,
        keep: best_keep,
        effective_budget_bytes: effective,
        predicted_stall_ns: best_stall,
        alternatives,
    }
}

// ---------------------------------------------------------------------------
// D02: the planner: placements, pins, leases, deferred eviction, plan snapshot
// ---------------------------------------------------------------------------

/// Generation identity of a plan snapshot.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PlanGeneration(u64);

impl PlanGeneration {
    pub const fn value(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyDecision {
    /// Replica resident on a tier.
    Resident,
    /// Resident and pinned against eviction.
    Pinned,
    /// Loaded through the verified streaming path.
    Streamed,
    /// A load for this shard is inflight.
    Prefetch,
    /// Eviction is deferred until active work completes.
    Evict,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplicaRecord {
    pub tier: ResidencyTier,
    pub bytes: u64,
    lease: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlanEntry {
    pub shard: WeightShardId,
    pub decision: ResidencyDecision,
    pub replicas: Vec<ReplicaRecord>,
}

/// Snapshot of residency decisions at one generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightResidencyPlan {
    pub generation: PlanGeneration,
    /// Planner epoch the snapshot was taken at; see [`ResidencyError::StalePlan`].
    pub epoch: u64,
    pub entries: Vec<PlanEntry>,
}

/// Compute consumer. It only reads replicas on tiers it can reach.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConsumerAffinity {
    pub reachable: BTreeSet<ResidencyTier>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct ShardRecord {
    bytes: u64,
    replicas: BTreeMap<ResidencyTier, u64>,
    pins: u32,
    leases: BTreeSet<u64>,
    inflight: u32,
    deferred_evict: bool,
    streamed: bool,
}

/// Answer of [`WeightResidencyPlanner::placement_outlook`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlacementOutlook {
    /// Fits in every budget and tier right now.
    Fits,
    /// Does not fit now, but deferred evictions will release enough bytes once
    /// their consumers finish. The caller should retry after recycling.
    AwaitingRecycle {
        requested: u64,
        shortfall: u64,
        recyclable: u64,
    },
    /// No recycling in flight can free enough. The inner error is
    /// [`ResidencyError::Budget`] or [`ResidencyError::Tier`].
    Exhausted(ResidencyError),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvictOutcome {
    /// Released now; the shard's replicas freed this many bytes.
    Evicted { freed_bytes: u64 },
    /// Waits until its leases and inflight loads finish.
    Deferred,
}

/// Lease on a shard that a consumer is reading.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShardLease {
    shard: WeightShardId,
    serial: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightResidencyPlanner {
    options: WeightResidencyOptions,
    budget: ClassBudget,
    tiers: TierLedger,
    shards: BTreeMap<WeightShardId, ShardRecord>,
    pressure: PressureLevel,
    generation: u64,
    next_serial: u64,
    /// Bumped by every mutating call. A plan taken at an older epoch is stale.
    epoch: u64,
    policy_history: PolicyHistory,
}

impl WeightResidencyPlanner {
    pub fn new(
        options: WeightResidencyOptions,
        quotas: ClassQuotas,
        tier_capacity: impl IntoIterator<Item = (ResidencyTier, u64)>,
    ) -> Self {
        Self {
            options,
            budget: ClassBudget::new(quotas),
            tiers: TierLedger {
                capacity: tier_capacity.into_iter().collect(),
                ..TierLedger::default()
            },
            shards: BTreeMap::new(),
            pressure: PressureLevel::Normal,
            generation: 0,
            next_serial: 0,
            epoch: 0,
            policy_history: PolicyHistory::default(),
        }
    }

    /// Every mutating call passes through here. Any attempt (even one that is
    /// refused later) advances the epoch, so earlier plans are conservatively stale.
    fn ensure_enabled(&mut self) -> Result<(), ResidencyError> {
        if self.options.is_enabled() {
            self.epoch += 1;
            Ok(())
        } else {
            Err(ResidencyError::Disabled)
        }
    }

    fn shard_mut(&mut self, shard: WeightShardId) -> Result<&mut ShardRecord, ResidencyError> {
        self.shards
            .get_mut(&shard)
            .ok_or(ResidencyError::UnknownShard(shard))
    }

    pub fn budget(&self) -> &ClassBudget {
        &self.budget
    }

    pub fn tier_reserved(&self, tier: ResidencyTier) -> u64 {
        self.tiers.reserved.get(&tier).copied().unwrap_or(0)
    }

    pub fn set_pressure(&mut self, pressure: PressureLevel) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        self.pressure = pressure;
        Ok(())
    }

    pub fn register_shard(
        &mut self,
        shard: WeightShardId,
        bytes: u64,
    ) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        if bytes == 0 {
            return Err(ResidencyError::ZeroBytes);
        }
        if self.shards.contains_key(&shard) {
            return Err(ResidencyError::DuplicateShard(shard));
        }
        self.shards.insert(
            shard,
            ShardRecord {
                bytes,
                ..ShardRecord::default()
            },
        );
        Ok(())
    }

    /// Places a replica of `shard` on `tier`. The bytes are charged to the
    /// Weights class and reserved on the tier. Both are rolled back on refusal.
    pub fn place(
        &mut self,
        shard: WeightShardId,
        tier: ResidencyTier,
    ) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        let record = self
            .shards
            .get(&shard)
            .ok_or(ResidencyError::UnknownShard(shard))?;
        if record.replicas.contains_key(&tier) {
            return Err(ResidencyError::AlreadyPlaced { shard, tier });
        }
        let bytes = record.bytes;
        self.budget
            .admit(ResidencyClass::Weights, bytes, self.pressure)
            .map_err(ResidencyError::Budget)?;
        let lease = match self.tiers.reserve(tier, bytes) {
            Ok(lease) => lease,
            Err(refusal) => {
                self.budget
                    .release(ResidencyClass::Weights, bytes)
                    .map_err(|_| ResidencyError::ReleaseExceedsUsage(ResidencyClass::Weights))?;
                return Err(ResidencyError::Tier(refusal));
            }
        };
        let record = self.shard_mut(shard)?;
        record.replicas.insert(tier, lease);
        Ok(())
    }

    pub fn pin(&mut self, shard: WeightShardId) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        let record = self.shard_mut(shard)?;
        record.pins += 1;
        Ok(())
    }

    pub fn unpin(&mut self, shard: WeightShardId) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        let record = self.shard_mut(shard)?;
        record.pins = record.pins.saturating_sub(1);
        Ok(())
    }

    /// Leases `shard` for a consumer. Requires a replica the consumer can reach.
    pub fn lease_shard(
        &mut self,
        shard: WeightShardId,
        consumer: &ConsumerAffinity,
    ) -> Result<ShardLease, ResidencyError> {
        self.ensure_enabled()?;
        let serial = {
            self.next_serial += 1;
            self.next_serial
        };
        let record = self
            .shards
            .get_mut(&shard)
            .ok_or(ResidencyError::UnknownShard(shard))?;
        if record.replicas.is_empty() {
            return Err(ResidencyError::NoReplica(shard));
        }
        if !record
            .replicas
            .keys()
            .any(|tier| consumer.reachable.contains(tier))
        {
            let tier = record
                .replicas
                .keys()
                .copied()
                .next()
                .unwrap_or(ResidencyTier::Ssd);
            return Err(ResidencyError::NotReachable { shard, tier });
        }
        record.leases.insert(serial);
        Ok(ShardLease { shard, serial })
    }

    /// Releases a consumer lease. A deferred eviction runs once nothing else holds the shard.
    pub fn release_shard(
        &mut self,
        lease: ShardLease,
    ) -> Result<Option<EvictOutcome>, ResidencyError> {
        self.ensure_enabled()?;
        let record = self.shard_mut(lease.shard)?;
        if !record.leases.remove(&lease.serial) {
            return Err(ResidencyError::UnknownLease);
        }
        let ready = record.deferred_evict && record.leases.is_empty() && record.inflight == 0;
        if ready {
            return self.evict_now(lease.shard).map(Some);
        }
        Ok(None)
    }

    /// Requests eviction of every replica of `shard`. A pinned shard is
    /// rejected. A shard with active leases or inflight loads is deferred.
    pub fn request_evict(&mut self, shard: WeightShardId) -> Result<EvictOutcome, ResidencyError> {
        self.ensure_enabled()?;
        let record = self.shard_mut(shard)?;
        if record.pins > 0 {
            return Err(ResidencyError::ShardPinned(shard));
        }
        if !record.leases.is_empty() || record.inflight > 0 {
            record.deferred_evict = true;
            return Ok(EvictOutcome::Deferred);
        }
        self.evict_now(shard)
    }

    fn evict_now(&mut self, shard: WeightShardId) -> Result<EvictOutcome, ResidencyError> {
        let record = self.shard_mut(shard)?;
        let replicas = std::mem::take(&mut record.replicas);
        record.deferred_evict = false;
        record.streamed = false;
        let mut freed = 0;
        for (_, lease) in replicas {
            if let Some((_, bytes)) = self.tiers.release(lease) {
                self.budget
                    .release(ResidencyClass::Weights, bytes)
                    .map_err(|_| ResidencyError::ReleaseExceedsUsage(ResidencyClass::Weights))?;
                freed += bytes;
            }
        }
        Ok(EvictOutcome::Evicted { freed_bytes: freed })
    }

    /// Starts a load of `shard` into `buffer` for `generation`. The shard is
    /// counted as inflight until the buffer leaves INFLIGHT.
    pub fn begin_load(
        &mut self,
        shard: WeightShardId,
        buffer: &mut StagedBuffer,
        generation: u64,
        fence: CompletionTokenId,
    ) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        self.shard_mut(shard)?;
        buffer
            .begin_load(generation, fence)
            .map_err(ResidencyError::Buffer)?;
        self.shard_mut(shard)?.inflight += 1;
        Ok(())
    }

    /// Records the I/O outcome of an inflight load and settles it against the
    /// completed device fences. Returns the resulting buffer state.
    pub fn finish_load(
        &mut self,
        shard: WeightShardId,
        buffer: &mut StagedBuffer,
        outcome: LoadOutcome,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<BufferState, ResidencyError> {
        self.ensure_enabled()?;
        buffer
            .complete_io(outcome)
            .map_err(ResidencyError::Buffer)?;
        self.settle_inflight(shard, buffer, completed)
    }

    /// Cancels an inflight load. The buffer is quarantined until its fence completes.
    pub fn cancel_load(
        &mut self,
        shard: WeightShardId,
        buffer: &mut StagedBuffer,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<BufferState, ResidencyError> {
        self.ensure_enabled()?;
        buffer.cancel().map_err(ResidencyError::Buffer)?;
        self.settle_inflight(shard, buffer, completed)
    }

    /// Re-checks an inflight load after more device completions arrived.
    pub fn settle_load(
        &mut self,
        shard: WeightShardId,
        buffer: &mut StagedBuffer,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<BufferState, ResidencyError> {
        self.ensure_enabled()?;
        self.settle_inflight(shard, buffer, completed)
    }

    fn settle_inflight(
        &mut self,
        shard: WeightShardId,
        buffer: &mut StagedBuffer,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<BufferState, ResidencyError> {
        let was_inflight = buffer.state() == BufferState::Inflight;
        let state = buffer.settle(completed);
        if was_inflight && state != BufferState::Inflight {
            let record = self.shard_mut(shard)?;
            record.inflight = record.inflight.saturating_sub(1);
            let ready = record.deferred_evict && record.leases.is_empty() && record.inflight == 0;
            if ready {
                self.evict_now(shard)?;
            }
        }
        Ok(state)
    }

    /// Admits `bytes` of a non-weight class under the current pressure.
    pub fn admit(&mut self, class: ResidencyClass, bytes: u64) -> Result<(), ResidencyError> {
        self.ensure_enabled()?;
        if bytes == 0 {
            return Err(ResidencyError::ZeroBytes);
        }
        self.budget
            .admit(class, bytes, self.pressure)
            .map_err(ResidencyError::Budget)
    }

    /// Frees Weights budget so `bytes` fit, evicting in the order `preferred`
    /// (earlier entries first; unlisted shards after them, by id). Only idle,
    /// unpinned shards with no leases and no inflight load are eligible. When
    /// the eligible bytes cannot cover the request, nothing is evicted and the
    /// refusal names the exhausted class.
    pub fn make_room(
        &mut self,
        bytes: u64,
        preferred: &[WeightShardId],
    ) -> Result<Vec<WeightShardId>, ResidencyError> {
        self.ensure_enabled()?;
        let class_remaining = self.weights_remaining();
        if class_remaining >= bytes {
            return Ok(Vec::new());
        }
        let needed = bytes - class_remaining;
        let mut eligible: Vec<(usize, WeightShardId, u64)> = self
            .shards
            .iter()
            .filter(|(_, r)| {
                r.pins == 0 && r.leases.is_empty() && r.inflight == 0 && !r.replicas.is_empty()
            })
            .map(|(id, r)| {
                let rank = preferred.iter().position(|p| p == id).unwrap_or(usize::MAX);
                let freed = r.bytes.saturating_mul(r.replicas.len() as u64);
                (rank, *id, freed)
            })
            .collect();
        eligible.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let reclaimable = eligible
            .iter()
            .fold(0u64, |acc, (_, _, freed)| acc.saturating_add(*freed));
        if reclaimable < needed {
            return Err(ResidencyError::Budget(BudgetRefusal {
                class: ResidencyClass::Weights,
                requested: bytes,
                class_remaining,
                total_remaining: self
                    .budget
                    .quotas
                    .total_bytes()
                    .saturating_sub(self.budget.total_used()),
                exhausted: Exhausted::Class(ResidencyClass::Weights),
            }));
        }
        let mut evicted = Vec::new();
        for (_, shard, _) in eligible {
            if self.weights_remaining() >= bytes {
                break;
            }
            self.evict_now(shard)?;
            evicted.push(shard);
        }
        Ok(evicted)
    }

    fn weights_remaining(&self) -> u64 {
        self.budget
            .quotas
            .quota_of(ResidencyClass::Weights)
            .saturating_sub(self.budget.used(ResidencyClass::Weights))
    }

    /// Applies a residency decision: shards outside `keep` are evicted through
    /// the normal path (pins and active leases still apply).
    pub fn apply_decision(
        &mut self,
        decision: &PolicyDecision,
    ) -> Result<Vec<(WeightShardId, EvictOutcome)>, ResidencyError> {
        self.ensure_enabled()?;
        let resident: Vec<WeightShardId> = self
            .shards
            .iter()
            .filter(|(_, r)| !r.replicas.is_empty())
            .map(|(id, _)| *id)
            .collect();
        let mut outcomes = Vec::new();
        for shard in resident {
            if !decision.keep.contains(&shard) {
                let outcome = self.request_evict(shard)?;
                outcomes.push((shard, outcome));
            }
        }
        Ok(outcomes)
    }

    /// Byte size registered for `shard`.
    pub fn shard_bytes(&self, shard: WeightShardId) -> Option<u64> {
        self.shards.get(&shard).map(|record| record.bytes)
    }

    /// Every replica as `(shard, tier, bytes)`, in shard and tier order.
    pub fn replicas(&self) -> Vec<(WeightShardId, ResidencyTier, u64)> {
        self.shards
            .iter()
            .flat_map(|(id, record)| {
                record
                    .replicas
                    .keys()
                    .map(move |tier| (*id, *tier, record.bytes))
            })
            .collect()
    }

    /// Bytes that deferred evictions will release once their consumers
    /// finish. `None` counts every tier; `Some(tier)` counts one tier.
    pub fn recyclable_bytes(&self, tier: Option<ResidencyTier>) -> u64 {
        self.shards
            .values()
            .filter(|record| record.deferred_evict)
            .flat_map(|record| {
                record
                    .replicas
                    .keys()
                    .filter(move |replica| tier.is_none_or(|wanted| **replica == wanted))
                    .map(move |_| record.bytes)
            })
            .fold(0u64, |acc, bytes| acc.saturating_add(bytes))
    }

    /// Whether a new replica of `shard` on `tier` fits now, would fit once
    /// deferred evictions complete, or is exhausted. Nothing changes.
    ///
    /// The class quota, the total and the tier capacity are checked in that
    /// order. Recycling counts only when the bytes it frees cover every
    /// shortfall; otherwise the first unrecoverable refusal is reported.
    pub fn placement_outlook(
        &self,
        shard: WeightShardId,
        tier: ResidencyTier,
    ) -> Result<PlacementOutlook, ResidencyError> {
        let record = self
            .shards
            .get(&shard)
            .ok_or(ResidencyError::UnknownShard(shard))?;
        if record.replicas.contains_key(&tier) {
            return Err(ResidencyError::AlreadyPlaced { shard, tier });
        }
        let bytes = record.bytes;
        let class_remaining = self.weights_remaining();
        let total_remaining = self
            .budget
            .quotas
            .total_bytes()
            .saturating_sub(self.budget.total_used());
        let tier_capacity = self.tiers.capacity.get(&tier).copied().unwrap_or(0);
        let tier_remaining = tier_capacity.saturating_sub(self.tier_reserved(tier));
        let class_short = bytes.saturating_sub(class_remaining);
        let total_short = bytes.saturating_sub(total_remaining);
        let tier_short = bytes.saturating_sub(tier_remaining);
        if class_short == 0 && total_short == 0 && tier_short == 0 {
            return Ok(PlacementOutlook::Fits);
        }
        let budget_short = class_short.max(total_short);
        let budget_recyclable = self.recyclable_bytes(None);
        let tier_recyclable = self.recyclable_bytes(Some(tier));
        let budget_ok = budget_short <= budget_recyclable;
        let tier_ok = tier_short <= tier_recyclable;
        if budget_ok && tier_ok {
            return Ok(PlacementOutlook::AwaitingRecycle {
                requested: bytes,
                shortfall: budget_short.max(tier_short),
                recyclable: budget_recyclable,
            });
        }
        if !budget_ok {
            let exhausted = if class_short > 0 {
                Exhausted::Class(ResidencyClass::Weights)
            } else {
                Exhausted::Total
            };
            return Ok(PlacementOutlook::Exhausted(ResidencyError::Budget(
                BudgetRefusal {
                    class: ResidencyClass::Weights,
                    requested: bytes,
                    class_remaining,
                    total_remaining,
                    exhausted,
                },
            )));
        }
        Ok(PlacementOutlook::Exhausted(ResidencyError::Tier(
            TierRefusal {
                tier,
                requested: bytes,
                remaining: tier_remaining,
            },
        )))
    }

    /// Shards that currently hold at least one replica.
    pub fn resident_shards(&self) -> BTreeSet<WeightShardId> {
        self.shards
            .iter()
            .filter(|(_, r)| !r.replicas.is_empty())
            .map(|(id, _)| *id)
            .collect()
    }

    /// Runs the residency policy over `candidates` and records its history.
    pub fn decide(
        &mut self,
        candidates: &[ResidencyCandidate],
        cost: &TransferCostModel,
    ) -> Result<PolicyDecision, ResidencyError> {
        self.ensure_enabled()?;
        let current = self.resident_shards();
        let budget = self.budget.quotas.quota_of(ResidencyClass::Weights);
        Ok(decide_residency(
            candidates,
            budget,
            self.pressure,
            cost,
            &current,
            self.options,
            &mut self.policy_history,
        ))
    }

    /// Snapshot of the current decisions under a new plan generation.
    pub fn plan(&mut self) -> Result<WeightResidencyPlan, ResidencyError> {
        self.ensure_enabled()?;
        self.generation += 1;
        let entries = self
            .shards
            .iter()
            .filter(|(_, r)| !r.replicas.is_empty() || r.inflight > 0 || r.deferred_evict)
            .map(|(id, r)| {
                let decision = if r.deferred_evict {
                    ResidencyDecision::Evict
                } else if r.inflight > 0 {
                    ResidencyDecision::Prefetch
                } else if r.pins > 0 {
                    ResidencyDecision::Pinned
                } else if r.streamed {
                    ResidencyDecision::Streamed
                } else {
                    ResidencyDecision::Resident
                };
                let replicas = r
                    .replicas
                    .iter()
                    .map(|(tier, lease)| ReplicaRecord {
                        tier: *tier,
                        bytes: r.bytes,
                        lease: *lease,
                    })
                    .collect();
                PlanEntry {
                    shard: *id,
                    decision,
                    replicas,
                }
            })
            .collect();
        Ok(WeightResidencyPlan {
            generation: PlanGeneration(self.generation),
            epoch: self.epoch,
            entries,
        })
    }

    /// Checks that every replica of `plan` has an accounted tier lease of the
    /// same tier and size, and that `consumer` can reach its tier.
    pub fn validate_plan(
        &self,
        plan: &WeightResidencyPlan,
        consumer: &ConsumerAffinity,
    ) -> Result<(), ResidencyError> {
        if plan.epoch != self.epoch {
            return Err(ResidencyError::StalePlan {
                plan_epoch: plan.epoch,
                current_epoch: self.epoch,
            });
        }
        for entry in &plan.entries {
            for replica in &entry.replicas {
                let accounted = self
                    .tiers
                    .leases
                    .get(&replica.lease)
                    .is_some_and(|(tier, bytes)| *tier == replica.tier && *bytes == replica.bytes);
                if !accounted {
                    return Err(ResidencyError::UnknownLease);
                }
                if !consumer.reachable.contains(&replica.tier) {
                    return Err(ResidencyError::NotReachable {
                        shard: entry.shard,
                        tier: replica.tier,
                    });
                }
            }
        }
        Ok(())
    }

    /// Streams `shard` into `buffer` through the verified range path, for
    /// `tier`. A movement the Provider cannot do is refused before any read.
    /// The replica is accounted only once the buffer is READY; the verified
    /// bytes are returned only with READY. A failed or unsettled load never
    /// creates a replica.
    #[allow(clippy::too_many_arguments)]
    pub fn load_verified_range(
        &mut self,
        shard: WeightShardId,
        tier: ResidencyTier,
        buffer: &mut StagedBuffer,
        source: &mut dyn ArtifactRangeSource,
        authorization: &RangeAuthorization,
        request: &RangeRequest,
        generation: u64,
        fence: CompletionTokenId,
        movement: ProviderMovement,
        completed: &BTreeSet<CompletionTokenId>,
    ) -> Result<(BufferState, Option<Vec<u8>>), ResidencyError> {
        self.ensure_enabled()?;
        if !movement.host_to_device {
            return Err(ResidencyError::Unsupported {
                operation: "host_to_device",
            });
        }
        if self.shard_mut(shard)?.replicas.contains_key(&tier) {
            return Err(ResidencyError::AlreadyPlaced { shard, tier });
        }
        validate_range(
            source.source_id(),
            source.len_bytes(),
            authorization,
            request,
        )
        .map_err(ResidencyError::Stream)?;
        self.begin_load(shard, buffer, generation, fence)?;
        let read = read_verified_range(source, authorization, request);
        let outcome = match read {
            Ok(_) => LoadOutcome::Finished { validated: true },
            Err(_) => LoadOutcome::Failed,
        };
        let state = self.finish_load(shard, buffer, outcome, completed)?;
        match read {
            Ok(bytes) if state == BufferState::Ready => {
                if let Err(error) = self.place(shard, tier) {
                    // The bytes never reach a replica: retire the READY buffer.
                    let _ = buffer.retire();
                    return Err(error);
                }
                self.shard_mut(shard)?.streamed = true;
                Ok((state, Some(bytes)))
            }
            Ok(_) => Ok((state, None)),
            Err(error) => Err(ResidencyError::Stream(error)),
        }
    }
}

#[cfg(test)]
mod tests;
