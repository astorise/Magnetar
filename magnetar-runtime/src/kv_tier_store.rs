//! Bounded, completion-aware KV tiering on the Reference CPU
//! (`quantize-and-tier-kv-storage`, D09 tasks 3.1 to 3.3).
//!
//! The GPU, RAM and SSD tiers are modelled as bounded in-memory stores with
//! declared transfer costs in abstract units. No wall-clock time is measured.
//! A session's KV rows are offloaded page by page into a tier, each page with
//! its own integrity checksum. A restore binds fresh leases from a
//! [`KvPagePool`] and is atomic: every page must be committed, present and
//! checksum-clean before the pool is touched, and any failure leaves both the
//! pool and the tier untouched. Only an explicitly authorised re-prefill
//! fallback proceeds past a failed restore.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};

use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::{KvPagePool, KvPagePoolConfig, KvPagePoolError, KvReadFence};

/// A storage tier. The model does not distinguish devices within a tier.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KvTier {
    Gpu,
    Ram,
    Ssd,
}

impl KvTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Ram => "ram",
            Self::Ssd => "ssd",
        }
    }
}

/// A tier's bounds and the abstract cost of moving bytes to or from it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TierSpec {
    pub tier: KvTier,
    pub capacity_bytes: u64,
    /// Units charged once per transfer to or from this tier.
    pub fixed_units: u64,
    /// Units charged per KiB (rounded up) moved to or from this tier.
    pub units_per_kib: u64,
}

impl TierSpec {
    /// The declared cost of moving `bytes` to or from this tier, in units.
    pub fn transfer_units(&self, bytes: u64) -> Option<u64> {
        let kibs = bytes.checked_add(1023)? / 1024;
        self.fixed_units
            .checked_add(self.units_per_kib.checked_mul(kibs)?)
    }
}

/// The abstract cost of re-running prefill for a session, per token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReprefillModel {
    pub units_per_token: u64,
}

impl ReprefillModel {
    pub fn units_for(&self, tokens: u32) -> Option<u64> {
        self.units_per_token.checked_mul(u64::from(tokens))
    }
}

/// Restore against re-prefill, counted in units. Restore is cheaper only when
/// strictly below re-prefill; a tie re-prefills.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CostComparison {
    pub restore_units: u64,
    pub reprefill_units: u64,
}

impl CostComparison {
    pub fn restore_is_cheaper(&self) -> bool {
        self.restore_units < self.reprefill_units
    }
}

/// Errors of the tier store. A restore error never leaves a partly bound
/// session behind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvTierError {
    /// Two specs name the same tier, or a spec is unusable.
    InvalidSpec(KvTier),
    /// No tier is configured for the requested tier.
    UnknownTier(KvTier),
    TierUnavailable(KvTier),
    CapacityExceeded {
        tier: KvTier,
        needed: u64,
        free: u64,
    },
    /// A page transfer is larger than the store's bound.
    TransferTooLarge {
        limit: u64,
        requested: u64,
    },
    /// A copy already exists for this session.
    AlreadyStored(KvCacheId),
    NotStored(KvCacheId),
    /// The copy is still being written, so it cannot be restored.
    StillBeingWritten {
        page: usize,
    },
    /// A page is missing, short, or its checksum does not match.
    Corrupted {
        page: usize,
    },
    /// The copy has more or fewer pages than its token count declares.
    PageCountMismatch {
        expected: usize,
        found: usize,
    },
    /// A page write does not match the rows it was declared to hold.
    PageShapeMismatch {
        page: usize,
    },
    /// The restore target id already exists in the pool.
    TargetExists(KvCacheId),
    /// The destination pool stores rows of another width than the copy.
    RowWidthMismatch {
        stored: u32,
        pool: u32,
    },
    Pool(KvPagePoolError),
    Arithmetic,
}

impl From<KvPagePoolError> for KvTierError {
    fn from(error: KvPagePoolError) -> Self {
        Self::Pool(error)
    }
}

/// What a restore does when the copy cannot be restored.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RestoreFallback {
    /// Report the error; nothing is re-prefilled.
    Refuse,
    /// The caller authorises a re-prefill of `tokens` tokens in its place.
    ReprefillAuthorized { tokens: u32 },
}

/// A restore that bound fresh pool leases.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RestoredSession {
    pub id: KvCacheId,
    pub tier: KvTier,
    pub tokens: u32,
    pub pages: usize,
    pub transfer_units: u64,
    pub cost: CostComparison,
}

/// The outcome of a restore that did not fail outright.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RestoreOutcome {
    Restored(RestoredSession),
    /// The copy was refused and the caller authorised a re-prefill. The pool
    /// holds nothing for this session; the caller must prefill it fresh.
    Reprefill {
        reason: KvTierError,
        tokens: u32,
        reprefill_units: u64,
    },
}

/// The receipt of a completed offload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OffloadReceipt {
    pub id: KvCacheId,
    pub tier: KvTier,
    pub tokens: u32,
    pub pages: usize,
    pub bytes: u64,
    pub transfer_units: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TierPage {
    tokens: u32,
    row_width: u32,
    payload: Vec<u8>,
    checksum: [u8; 32],
    committed: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TierCopy {
    tier: KvTier,
    tokens: u32,
    row_width: u32,
    page_size_tokens: u32,
    expected_pages: usize,
    pages: Vec<TierPage>,
    reserved_bytes: u64,
    committed: bool,
}

impl TierCopy {
    fn page_tokens(&self, page: usize) -> u32 {
        let start = page as u64 * u64::from(self.page_size_tokens);
        let remaining = u64::from(self.tokens).saturating_sub(start);
        remaining.min(u64::from(self.page_size_tokens)) as u32
    }
}

fn page_checksum(tokens: u32, row_width: u32, payload: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(tokens.to_le_bytes());
    hasher.update(row_width.to_le_bytes());
    hasher.update(payload);
    hasher.finalize().into()
}

/// An opaque entry: one page of bytes (an exported state envelope), checksummed
/// as a whole.
#[derive(Clone, Debug, Eq, PartialEq)]
struct TierEntry {
    tier: KvTier,
    payload: Vec<u8>,
    checksum: [u8; 32],
}

fn entry_checksum(payload: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"kv-tier-entry\0");
    hasher.update(payload);
    hasher.finalize().into()
}

fn copy_bytes(tokens: u32, row_width: u32) -> Option<u64> {
    u64::from(tokens)
        .checked_mul(u64::from(row_width))?
        .checked_mul(4)
}

/// Bounded in-memory tiers holding offloaded KV copies, one per session.
#[derive(Clone, Debug, PartialEq)]
pub struct KvTierStore {
    specs: BTreeMap<KvTier, TierSpec>,
    used: BTreeMap<KvTier, u64>,
    available: BTreeMap<KvTier, bool>,
    copies: BTreeMap<KvCacheId, TierCopy>,
    entries: BTreeMap<KvCacheId, TierEntry>,
    max_transfer_bytes: u64,
    reprefill: ReprefillModel,
}

impl KvTierStore {
    /// A store over `specs` (one per tier), refusing any page transfer larger
    /// than `max_transfer_bytes`.
    pub fn new(
        specs: &[TierSpec],
        max_transfer_bytes: u64,
        reprefill: ReprefillModel,
    ) -> Result<Self, KvTierError> {
        if max_transfer_bytes == 0 {
            return Err(KvTierError::InvalidSpec(KvTier::Ram));
        }
        let mut map = BTreeMap::new();
        for spec in specs {
            if spec.capacity_bytes == 0 || map.insert(spec.tier, *spec).is_some() {
                return Err(KvTierError::InvalidSpec(spec.tier));
            }
        }
        let used = map.keys().map(|tier| (*tier, 0)).collect();
        let available = map.keys().map(|tier| (*tier, true)).collect();
        Ok(Self {
            specs: map,
            used,
            available,
            copies: BTreeMap::new(),
            entries: BTreeMap::new(),
            max_transfer_bytes,
            reprefill,
        })
    }

    pub fn spec(&self, tier: KvTier) -> Option<&TierSpec> {
        self.specs.get(&tier)
    }

    /// Bytes reserved in `tier`, including copies still being written.
    pub fn used_bytes(&self, tier: KvTier) -> u64 {
        self.used.get(&tier).copied().unwrap_or(0)
    }

    pub fn contains(&self, id: &KvCacheId) -> bool {
        self.copies.contains_key(id) || self.entries.contains_key(id)
    }

    /// Marks `tier` reachable or not. A restore from an unreachable tier fails.
    pub fn set_available(&mut self, tier: KvTier, available: bool) -> Result<(), KvTierError> {
        let slot = self
            .available
            .get_mut(&tier)
            .ok_or(KvTierError::UnknownTier(tier))?;
        *slot = available;
        Ok(())
    }

    fn ready_tier(&self, tier: KvTier) -> Result<TierSpec, KvTierError> {
        let spec = *self
            .specs
            .get(&tier)
            .ok_or(KvTierError::UnknownTier(tier))?;
        if !self.available.get(&tier).copied().unwrap_or(false) {
            return Err(KvTierError::TierUnavailable(tier));
        }
        Ok(spec)
    }

    /// Reserves the bytes of a copy of `tokens` rows of `row_width` values in
    /// `tier` and opens it for writing. Its pages are written with
    /// [`Self::write_page`] and sealed with [`Self::commit_write`].
    pub fn begin_write(
        &mut self,
        id: &KvCacheId,
        tier: KvTier,
        tokens: u32,
        row_width: u32,
        page_size_tokens: u32,
    ) -> Result<(), KvTierError> {
        let spec = self.ready_tier(tier)?;
        if self.copies.contains_key(id) {
            return Err(KvTierError::AlreadyStored(id.clone()));
        }
        if page_size_tokens == 0 {
            return Err(KvTierError::InvalidSpec(tier));
        }
        let needed = copy_bytes(tokens, row_width).ok_or(KvTierError::Arithmetic)?;
        let used = self.used_bytes(tier);
        let free = spec.capacity_bytes.saturating_sub(used);
        if needed > free {
            return Err(KvTierError::CapacityExceeded { tier, needed, free });
        }
        let expected_pages = (tokens as usize).div_ceil(page_size_tokens as usize);
        self.used.insert(tier, used + needed);
        self.copies.insert(
            id.clone(),
            TierCopy {
                tier,
                tokens,
                row_width,
                page_size_tokens,
                expected_pages,
                pages: Vec::with_capacity(expected_pages),
                reserved_bytes: needed,
                committed: false,
            },
        );
        Ok(())
    }

    /// Appends the next page of an open copy. `payload` holds the page's rows
    /// as little-endian `f32` values. The page is refused above the transfer
    /// bound, or when it does not match the rows the copy declares.
    pub fn write_page(&mut self, id: &KvCacheId, payload: &[u8]) -> Result<(), KvTierError> {
        let limit = self.max_transfer_bytes;
        let requested = payload.len() as u64;
        if requested > limit {
            return Err(KvTierError::TransferTooLarge { limit, requested });
        }
        let copy = self
            .copies
            .get_mut(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        if copy.committed || copy.pages.len() >= copy.expected_pages {
            return Err(KvTierError::PageCountMismatch {
                expected: copy.expected_pages,
                found: copy.pages.len() + 1,
            });
        }
        let index = copy.pages.len();
        let tokens = copy.page_tokens(index);
        let expected = copy_bytes(tokens, copy.row_width).ok_or(KvTierError::Arithmetic)?;
        if requested != expected {
            return Err(KvTierError::PageShapeMismatch { page: index });
        }
        let checksum = page_checksum(tokens, copy.row_width, payload);
        copy.pages.push(TierPage {
            tokens,
            row_width: copy.row_width,
            payload: payload.to_vec(),
            checksum,
            committed: false,
        });
        Ok(())
    }

    /// Seals the pages of an open copy. Every declared page must be written;
    /// each is then committed. A copy with a missing page stays open.
    pub fn commit_write(&mut self, id: &KvCacheId) -> Result<(), KvTierError> {
        let copy = self
            .copies
            .get_mut(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        if copy.pages.len() != copy.expected_pages {
            return Err(KvTierError::PageCountMismatch {
                expected: copy.expected_pages,
                found: copy.pages.len(),
            });
        }
        for page in &mut copy.pages {
            page.committed = true;
        }
        copy.committed = true;
        Ok(())
    }

    /// Flips one bit of a stored page, to model silent corruption in a tier.
    #[cfg(test)]
    pub(crate) fn tamper_for_test(&mut self, id: &KvCacheId, page: usize, byte: usize) {
        if let Some(stored) = self
            .copies
            .get_mut(id)
            .and_then(|copy| copy.pages.get_mut(page))
        {
            stored.payload[byte] ^= 0x01;
        }
    }

    /// Drops an open or committed copy and returns its reservation.
    pub fn discard(&mut self, id: &KvCacheId) -> Result<(), KvTierError> {
        let copy = self
            .copies
            .remove(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        self.release_reservation(copy.tier, copy.reserved_bytes);
        Ok(())
    }

    fn release_reservation(&mut self, tier: KvTier, bytes: u64) {
        if let Some(used) = self.used.get_mut(&tier) {
            *used = used.saturating_sub(bytes);
        }
    }

    /// Stores `payload` as one opaque entry `id` in `tier`, reserving its bytes.
    /// The entry is a single transfer: it is refused above the transfer bound
    /// (`TransferTooLarge`) and when the tier cannot hold it, and nothing is
    /// stored in either case. Returns the transfer cost in units.
    pub fn put_entry(
        &mut self,
        id: &KvCacheId,
        tier: KvTier,
        payload: &[u8],
    ) -> Result<u64, KvTierError> {
        let spec = self.ready_tier(tier)?;
        if self.contains(id) {
            return Err(KvTierError::AlreadyStored(id.clone()));
        }
        let limit = self.max_transfer_bytes;
        let requested = payload.len() as u64;
        if requested > limit {
            return Err(KvTierError::TransferTooLarge { limit, requested });
        }
        let used = self.used_bytes(tier);
        let free = spec.capacity_bytes.saturating_sub(used);
        if requested > free {
            return Err(KvTierError::CapacityExceeded {
                tier,
                needed: requested,
                free,
            });
        }
        let units = spec
            .transfer_units(requested)
            .ok_or(KvTierError::Arithmetic)?;
        self.used.insert(tier, used + requested);
        self.entries.insert(
            id.clone(),
            TierEntry {
                tier,
                payload: payload.to_vec(),
                checksum: entry_checksum(payload),
            },
        );
        Ok(units)
    }

    /// Reads entry `id` after verifying its checksum. A corrupted entry is
    /// refused with `Corrupted`. The read is non-destructive: the entry stays
    /// stored either way.
    pub fn read_entry(&self, id: &KvCacheId) -> Result<&[u8], KvTierError> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        self.ready_tier(entry.tier)?;
        if entry_checksum(&entry.payload) != entry.checksum {
            return Err(KvTierError::Corrupted { page: 0 });
        }
        Ok(&entry.payload)
    }

    /// Drops entry `id` and returns its reservation.
    pub fn discard_entry(&mut self, id: &KvCacheId) -> Result<(), KvTierError> {
        let entry = self
            .entries
            .remove(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        self.release_reservation(entry.tier, entry.payload.len() as u64);
        Ok(())
    }

    /// The declared cost of restoring entry `id` (its transfer) against
    /// re-prefilling `tokens` tokens.
    pub fn compare_entry_cost(
        &self,
        id: &KvCacheId,
        tokens: u32,
    ) -> Result<CostComparison, KvTierError> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        let spec = self
            .specs
            .get(&entry.tier)
            .ok_or(KvTierError::UnknownTier(entry.tier))?;
        Ok(CostComparison {
            restore_units: spec
                .transfer_units(entry.payload.len() as u64)
                .ok_or(KvTierError::Arithmetic)?,
            reprefill_units: self
                .reprefill
                .units_for(tokens)
                .ok_or(KvTierError::Arithmetic)?,
        })
    }

    /// Flips one bit of a stored entry, to model silent corruption in a tier.
    #[cfg(test)]
    pub(crate) fn tamper_entry_for_test(&mut self, id: &KvCacheId, byte: usize) {
        if let Some(stored) = self
            .entries
            .get_mut(id)
            .and_then(|entry| entry.payload.get_mut(byte))
        {
            *stored ^= 0x01;
        }
    }

    /// Copies the committed KV of `id` from the pool into `tier`, then ends
    /// the pool sequence. The pool's pages stay leased until the read fence
    /// completes, and the sequence is released only after the copy is
    /// committed. A failed copy leaves the pool sequence as it was.
    pub fn offload(
        &mut self,
        pool: &mut KvPagePool,
        id: &KvCacheId,
        tier: KvTier,
    ) -> Result<OffloadReceipt, KvTierError> {
        self.ready_tier(tier)?;
        if self.copies.contains_key(id) {
            return Err(KvTierError::AlreadyStored(id.clone()));
        }
        let fence = pool.begin_read(id)?;
        // The transfer cost is validated before anything is committed or the
        // source is released, so an arithmetic failure leaves the pool intact.
        let cost = copy_bytes(fence.token_count(), pool.config().row_width)
            .ok_or(KvTierError::Arithmetic)
            .and_then(|bytes| {
                self.ready_tier(tier)?
                    .transfer_units(bytes)
                    .ok_or(KvTierError::Arithmetic)
            });
        if let Err(error) = cost {
            pool.complete_read(fence)?;
            return Err(error);
        }
        let copied = self.copy_out(pool, &fence, id, tier);
        // The pool's pages stay pinned until this completes; the sequence is
        // released only after the copy has been committed.
        pool.complete_read(fence)?;
        let (tokens, pages, bytes) = copied?;
        pool.release(id)?;
        pool.forget(id)?;
        let spec = self.ready_tier(tier)?;
        let transfer_units = spec.transfer_units(bytes).ok_or(KvTierError::Arithmetic)?;
        Ok(OffloadReceipt {
            id: id.clone(),
            tier,
            tokens,
            pages,
            bytes,
            transfer_units,
        })
    }

    fn copy_out(
        &mut self,
        pool: &KvPagePool,
        fence: &KvReadFence,
        id: &KvCacheId,
        tier: KvTier,
    ) -> Result<(u32, usize, u64), KvTierError> {
        let config = pool.config();
        let tokens = fence.token_count();
        self.begin_write(id, tier, tokens, config.row_width, config.page_size_tokens)?;
        let result = self.write_pages(pool, fence, id, tokens, config);
        match result {
            Ok(()) => {
                let copy = self
                    .copies
                    .get(id)
                    .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
                let bytes = copy_bytes(tokens, config.row_width).ok_or(KvTierError::Arithmetic)?;
                Ok((tokens, copy.pages.len(), bytes))
            }
            Err(error) => {
                self.discard(id)?;
                Err(error)
            }
        }
    }

    fn write_pages(
        &mut self,
        pool: &KvPagePool,
        fence: &KvReadFence,
        id: &KvCacheId,
        tokens: u32,
        config: KvPagePoolConfig,
    ) -> Result<(), KvTierError> {
        let page_size = config.page_size_tokens;
        let mut position = 0u32;
        while position < tokens {
            let page_end = position.saturating_add(page_size).min(tokens);
            let mut payload =
                Vec::with_capacity((page_end - position) as usize * config.row_width as usize * 4);
            for row in position..page_end {
                for value in pool.read_row(fence, row)? {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
            }
            self.write_page(id, &payload)?;
            position = page_end;
        }
        self.commit_write(id)
    }

    /// The cost of restoring `id` against re-prefilling its `tokens`.
    pub fn compare_cost(&self, id: &KvCacheId) -> Result<CostComparison, KvTierError> {
        let copy = self
            .copies
            .get(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        let spec = self
            .specs
            .get(&copy.tier)
            .ok_or(KvTierError::UnknownTier(copy.tier))?;
        let bytes = copy_bytes(copy.tokens, copy.row_width).ok_or(KvTierError::Arithmetic)?;
        Ok(CostComparison {
            restore_units: spec.transfer_units(bytes).ok_or(KvTierError::Arithmetic)?,
            reprefill_units: self
                .reprefill
                .units_for(copy.tokens)
                .ok_or(KvTierError::Arithmetic)?,
        })
    }

    /// Restores `id` into a fresh pool sequence `target`. Every page is
    /// checked before the pool is touched. A failure leaves the pool and the
    /// stored copy untouched, and returns an error, or a re-prefill outcome
    /// when the caller authorised one. On success the copy moves out of the
    /// tier, so it cannot be restored twice.
    pub fn restore(
        &mut self,
        pool: &mut KvPagePool,
        id: &KvCacheId,
        target: KvCacheId,
        fallback: RestoreFallback,
    ) -> Result<RestoreOutcome, KvTierError> {
        match (self.try_restore(pool, id, target), fallback) {
            (Ok(session), _) => Ok(RestoreOutcome::Restored(session)),
            (Err(reason), RestoreFallback::Refuse) => Err(reason),
            (Err(reason), RestoreFallback::ReprefillAuthorized { tokens }) => {
                let reprefill_units = self
                    .reprefill
                    .units_for(tokens)
                    .ok_or(KvTierError::Arithmetic)?;
                Ok(RestoreOutcome::Reprefill {
                    reason,
                    tokens,
                    reprefill_units,
                })
            }
        }
    }

    fn try_restore(
        &mut self,
        pool: &mut KvPagePool,
        id: &KvCacheId,
        target: KvCacheId,
    ) -> Result<RestoredSession, KvTierError> {
        let rows = self.verified_rows(id)?;
        let copy = self
            .copies
            .get(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        let (tier, tokens, pages) = (copy.tier, copy.tokens, copy.pages.len());
        let bytes = copy_bytes(tokens, copy.row_width).ok_or(KvTierError::Arithmetic)?;
        let cost = self.compare_cost(id)?;
        let transfer_units = self
            .specs
            .get(&tier)
            .ok_or(KvTierError::UnknownTier(tier))?
            .transfer_units(bytes)
            .ok_or(KvTierError::Arithmetic)?;
        if pool.config().row_width != copy.row_width {
            return Err(KvTierError::RowWidthMismatch {
                stored: copy.row_width,
                pool: pool.config().row_width,
            });
        }
        bind_fresh(pool, &target, &rows)?;
        if let Some(copy) = self.copies.remove(id) {
            self.release_reservation(copy.tier, copy.reserved_bytes);
        }
        Ok(RestoredSession {
            id: target,
            tier,
            tokens,
            pages,
            transfer_units,
            cost,
        })
    }

    /// The copy's rows as `f32` values, or the first reason it cannot be used.
    /// Reads nothing that is not committed, present and checksum-clean.
    fn verified_rows(&self, id: &KvCacheId) -> Result<Vec<f32>, KvTierError> {
        let copy = self
            .copies
            .get(id)
            .ok_or_else(|| KvTierError::NotStored(id.clone()))?;
        self.ready_tier(copy.tier)?;
        if !copy.committed {
            return Err(KvTierError::StillBeingWritten {
                page: copy.pages.len(),
            });
        }
        if copy.pages.len() != copy.expected_pages {
            return Err(KvTierError::PageCountMismatch {
                expected: copy.expected_pages,
                found: copy.pages.len(),
            });
        }
        let mut rows = Vec::with_capacity(copy.tokens as usize * copy.row_width as usize);
        for (index, page) in copy.pages.iter().enumerate() {
            if !page.committed {
                return Err(KvTierError::StillBeingWritten { page: index });
            }
            if page.tokens != copy.page_tokens(index)
                || page.row_width != copy.row_width
                || page.payload.len() as u64
                    != copy_bytes(page.tokens, page.row_width).ok_or(KvTierError::Arithmetic)?
                || page_checksum(page.tokens, page.row_width, &page.payload) != page.checksum
            {
                return Err(KvTierError::Corrupted { page: index });
            }
            let (values, remainder) = page.payload.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(KvTierError::Corrupted { page: index });
            }
            rows.extend(values.iter().map(|bytes| f32::from_le_bytes(*bytes)));
        }
        Ok(rows)
    }
}

/// Binds `target` as a fresh pool sequence holding `rows`. Admission covers
/// every page before the first write; on refusal the new sequence is removed
/// again, so the pool is left as it was.
fn bind_fresh(pool: &mut KvPagePool, target: &KvCacheId, rows: &[f32]) -> Result<(), KvTierError> {
    if pool.sequence_state(target).is_ok() {
        return Err(KvTierError::TargetExists(target.clone()));
    }
    pool.create_sequence(target.clone())?;
    if let Err(error) = pool.append(target, rows) {
        pool.release(target)?;
        pool.forget(target)?;
        return Err(error.into());
    }
    Ok(())
}
