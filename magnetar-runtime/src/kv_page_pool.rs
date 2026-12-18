//! Operational paged KV page pool (`operate-paged-kv-storage`, D06).
//!
//! This is the single page pool of the Runtime. It owns a fixed set of
//! equally sized physical pages, a logical-to-physical page table per
//! sequence, reference counts held by sequences (owners) and by in-flight
//! reads (completion fences), and copy-on-write for a shared partially filled
//! tail page. It reports [`crate::KvCachePageMetadata`] for a sequence.
//!
//! Two storage modes share the same allocator and accounting:
//!
//! - rows: [`KvPagePool::new`] stores F32 rows of `row_width` elements per
//!   token, used by the Reference CPU contract tests and by readers that need
//!   committed values through a [`KvReadFence`];
//! - ledger: [`KvPagePool::new_ledger`] stores no row data and only accounts
//!   pages and token counts. [`crate::KvCacheManager`] drives this mode: the
//!   Provider-owned K/V tensors stay where they are, and the pool is the page
//!   authority for cache lifecycle admission, sharing and release.
//!
//! Invariants, checked by the contract tests:
//!
//! - a physical page is free exactly when no owner and no fence references it;
//! - a page still pinned by a fence after every owner released it is pending
//!   recycle: it is never handed out again before its fences complete;
//! - a full page is sealed and is never written again, so sealed pages are
//!   shared without copying;
//! - a shared partially filled tail is copied before an owner writes to it;
//! - an append is transactional: page count and copy-on-write are decided
//!   before any state changes, so a rejected append leaves the pool unchanged;
//! - a cancelled sequence stops future work at once, but its pages stay
//!   leased until every fence taken before the cancellation completes.
//!
//! Cost model: taking a free page is O(1) (fresh pages are handed out in index
//! order, then recycled pages in the order they became free). Free, pending-
//! recycle, live, shared, sealed, occupied and fragmented counts are maintained
//! incrementally on every page-state change, so [`KvPagePool::stats`],
//! [`KvPagePool::pressure`] and admission checks do not scan the page table.
//! The page table grows lazily, so a large budget costs memory only for pages
//! that have been used. A sequence's page list is shared by reference count:
//! opening a read fence or forking a whole sequence clones a handle, not the
//! list, and the list is copied only when an owner changes it while a fence or
//! fork still holds the previous version. Append performs no heap allocation
//! beyond amortized growth of the page table vector. Fence pins and fork owner
//! references still touch each page once, so they cost O(pages) counter
//! updates, not a page-list copy.
//!
//! Accounting keeps two conditions apart. Internal fragmentation is unused
//! token slots in partially filled live pages. True exhaustion is the state in
//! which no page is free and no page is pending recycle. Pages pending recycle
//! are reported separately because they become free on completion.
//!
//! Scope: one pool per owner of KV state (the Runtime's [`crate::KvCacheManager`]
//! in production). Provider page operations and device placement are outside
//! this module.

use crate::{KvCacheId, KvCachePageMetadata};
use magnetar_core::CompletionTokenId;
use std::{
    collections::{BTreeMap, VecDeque},
    error::Error,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Index of one fixed-size physical page inside a [`KvPagePool`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct KvPhysicalPage(u32);

impl KvPhysicalPage {
    pub const fn index(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvPagePoolConfig {
    pub page_size_tokens: u32,
    pub page_count: u32,
    /// F32 elements per token row (K or V row of one layer, flattened).
    /// Zero for a ledger pool, which stores no rows.
    pub row_width: u32,
}

impl KvPagePoolConfig {
    fn validate(self) -> Result<(), KvPagePoolError> {
        if self.page_size_tokens == 0 || self.page_count == 0 || self.row_width == 0 {
            return Err(KvPagePoolError::InvalidConfig);
        }
        (self.page_count as usize)
            .checked_mul(self.page_size_tokens as usize)
            .and_then(|slots| slots.checked_mul(self.row_width as usize))
            .map(|_| ())
            .ok_or(KvPagePoolError::InvalidConfig)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvSequenceState {
    Active,
    Cancelled,
    Released,
}

/// Which pages a fork shares with its source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvForkScope {
    /// Only the full, sealed pages. The fork starts at a page boundary and
    /// never needs copy-on-write.
    SealedPrefix,
    /// Every page, including a partially filled tail. The first owner to
    /// append copies the tail.
    Full,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvPoolPressure {
    /// At least one page is free.
    Available,
    /// No page is free, but pages pending recycle will return on completion.
    AwaitingRecycle,
    /// No page is free and none is pending recycle. Only owners releasing
    /// their pages can make room.
    Exhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvTruncateOutcome {
    pub token_count: u32,
    /// Page-table entries the sequence dropped.
    pub pages_released: u32,
    pub copy_on_write_copies: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvAppendOutcome {
    pub tokens_appended: u32,
    pub token_count: u32,
    pub pages_allocated: u32,
    pub copy_on_write_copies: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvPoolStats {
    pub page_count: u32,
    pub free_pages: u32,
    /// Pages with at least one owner.
    pub live_pages: u32,
    /// Pages with no owner that a completion fence still pins.
    pub pending_recycle_pages: u32,
    /// Live pages held by more than one owner.
    pub shared_pages: u32,
    /// Live pages holding `page_size_tokens` tokens.
    pub sealed_pages: u32,
    /// Token slots written in live pages.
    pub occupied_token_slots: u64,
    /// Unused token slots in live, partially filled pages.
    pub internal_fragmentation_slots: u64,
    pub pressure: KvPoolPressure,
    /// Pages returned to the free list after being released or unpinned.
    pub reclaimed_pages: u64,
    pub copy_on_write_copies: u64,
}

/// Read access to one sequence's committed rows, held while attention reads
/// them. Dropping it does nothing: call [`KvPagePool::complete_read`] so the
/// pages it pins can be recycled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvReadFence {
    /// Identity of the pool that issued the fence. Fence tokens are numbered
    /// per pool, so a token alone does not identify a fence.
    pool: u64,
    token: CompletionTokenId,
    sequence: KvCacheId,
    token_count: u32,
}

impl KvReadFence {
    pub fn completion_token(&self) -> CompletionTokenId {
        self.token
    }

    pub fn sequence(&self) -> &KvCacheId {
        &self.sequence
    }

    pub fn token_count(&self) -> u32 {
        self.token_count
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PageSlot {
    owners: u32,
    fences: u32,
    occupied: u32,
}

impl PageSlot {
    fn is_allocated(self) -> bool {
        self.owners > 0 || self.fences > 0
    }
}

/// What one page contributes to the pool-wide counters. A page with no owner
/// contributes nothing: pending-recycle pages are counted separately.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PageTally {
    live: u32,
    shared: u32,
    sealed: u32,
    occupied: u64,
    fragmented: u64,
}

impl PageTally {
    fn of(slot: PageSlot, page_size: u32) -> Self {
        if slot.owners == 0 {
            return Self::default();
        }
        Self {
            live: 1,
            shared: u32::from(slot.owners > 1),
            sealed: u32::from(slot.occupied == page_size),
            occupied: u64::from(slot.occupied),
            fragmented: u64::from(page_size - slot.occupied),
        }
    }

    /// Replaces a page's old contribution `before` with `after`. The pool's
    /// totals always include `before`, so subtracting it first cannot wrap.
    fn replace(&mut self, before: Self, after: Self) {
        self.live = self.live - before.live + after.live;
        self.shared = self.shared - before.shared + after.shared;
        self.sealed = self.sealed - before.sealed + after.sealed;
        self.occupied = self.occupied - before.occupied + after.occupied;
        self.fragmented = self.fragmented - before.fragmented + after.fragmented;
    }
}

/// Free-page bookkeeping. Pages `0..slots.len()` have been handed out at
/// least once and have a slot; pages past that are fresh and free. Recycled
/// pages wait in `recycled` in the order they became free. Every change to a
/// slot goes through [`PageAllocator::edit`], which keeps `tally` current.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct PageAllocator {
    page_size: u32,
    slots: Vec<PageSlot>,
    recycled: VecDeque<KvPhysicalPage>,
    /// Pages with no owner that at least one fence still pins.
    pending_recycle: u32,
    reclaimed: u64,
    tally: PageTally,
}

impl PageAllocator {
    fn new(page_size: u32) -> Self {
        Self {
            page_size,
            ..Self::default()
        }
    }

    fn free_count(&self, page_count: u32) -> u32 {
        let fresh = page_count - self.slots.len() as u32;
        fresh + self.recycled.len() as u32
    }

    /// Applies `change` to one slot and updates the counters it affects.
    fn edit(&mut self, page: KvPhysicalPage, change: impl FnOnce(&mut PageSlot)) {
        let index = page.0 as usize;
        let before = PageTally::of(self.slots[index], self.page_size);
        change(&mut self.slots[index]);
        let after = PageTally::of(self.slots[index], self.page_size);
        self.tally.replace(before, after);
    }

    /// Takes one free page. The caller has already checked admission.
    fn take(&mut self, page_count: u32) -> Result<KvPhysicalPage, KvPagePoolError> {
        if (self.slots.len() as u32) < page_count {
            let page = KvPhysicalPage(self.slots.len() as u32);
            self.slots.push(PageSlot::default());
            return Ok(page);
        }
        self.recycled.pop_front().ok_or(KvPagePoolError::Internal)
    }

    /// Drops one owner reference. A page left with no owner either waits for
    /// its fences (pending recycle) or returns to the free list.
    fn drop_owner(&mut self, page: KvPhysicalPage) {
        self.edit(page, |slot| slot.owners -= 1);
        if self.slots[page.0 as usize].owners == 0 {
            if self.slots[page.0 as usize].fences > 0 {
                self.pending_recycle += 1;
            } else {
                self.reclaim(page);
            }
        }
    }

    /// Returns a page with no owner and no fence to the free list.
    fn reclaim(&mut self, page: KvPhysicalPage) {
        // An unowned page contributes nothing to the tally, so no edit.
        self.slots[page.0 as usize].occupied = 0;
        self.recycled.push_back(page);
        self.reclaimed += 1;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PoolSequence {
    state: KvSequenceState,
    /// Shared with any fence or fork that snapshotted it; copied on the first
    /// change made while such a holder still exists.
    pages: Arc<Vec<KvPhysicalPage>>,
    token_count: u32,
}

/// Planned page demand of one append, computed before any state changes.
#[derive(Clone, Copy, Debug)]
struct AppendPlan {
    token_count: u32,
    tail: Option<KvPhysicalPage>,
    tail_fill: usize,
    copy_tail: bool,
    new_pages: usize,
}

impl AppendPlan {
    fn pages_needed(self) -> usize {
        self.new_pages + usize::from(self.copy_tail)
    }
}

/// Source of [`KvReadFence`] pool identities.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq)]
pub struct KvPagePool {
    id: u64,
    config: KvPagePoolConfig,
    has_rows: bool,
    alloc: PageAllocator,
    /// Row storage, `page_count * page_size_tokens * row_width` elements. Empty
    /// for a ledger pool.
    data: Vec<f32>,
    sequences: BTreeMap<KvCacheId, PoolSequence>,
    fences: BTreeMap<CompletionTokenId, Arc<Vec<KvPhysicalPage>>>,
    next_fence: u64,
    copy_on_write_copies: u64,
}

impl KvPagePool {
    /// A pool that stores F32 rows of `config.row_width` elements per token.
    pub fn new(config: KvPagePoolConfig) -> Result<Self, KvPagePoolError> {
        config.validate()?;
        let elements = config.page_count as usize
            * config.page_size_tokens as usize
            * config.row_width as usize;
        Ok(Self::with_storage(config, true, vec![0.0; elements]))
    }

    /// A pool that accounts pages and tokens only. It stores no rows, so
    /// [`KvPagePool::append`] and [`KvPagePool::read_row`] are refused.
    pub fn new_ledger(page_size_tokens: u32, page_count: u32) -> Result<Self, KvPagePoolError> {
        if page_size_tokens == 0 || page_count == 0 {
            return Err(KvPagePoolError::InvalidConfig);
        }
        let config = KvPagePoolConfig {
            page_size_tokens,
            page_count,
            row_width: 0,
        };
        Ok(Self::with_storage(config, false, Vec::new()))
    }

    fn with_storage(config: KvPagePoolConfig, has_rows: bool, data: Vec<f32>) -> Self {
        Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            has_rows,
            alloc: PageAllocator::new(config.page_size_tokens),
            data,
            sequences: BTreeMap::new(),
            fences: BTreeMap::new(),
            next_fence: 1,
            copy_on_write_copies: 0,
        }
    }

    pub fn config(&self) -> KvPagePoolConfig {
        self.config
    }

    /// Whether the pool stores rows (`true`) or only accounts pages (`false`).
    pub fn stores_rows(&self) -> bool {
        self.has_rows
    }

    pub fn pressure(&self) -> KvPoolPressure {
        if self.alloc.free_count(self.config.page_count) > 0 {
            KvPoolPressure::Available
        } else if self.alloc.pending_recycle > 0 {
            KvPoolPressure::AwaitingRecycle
        } else {
            KvPoolPressure::Exhausted
        }
    }

    /// Pool counters. Every field is read from maintained counters, so this
    /// is O(1) regardless of how many pages are in use.
    pub fn stats(&self) -> KvPoolStats {
        let tally = self.alloc.tally;
        KvPoolStats {
            page_count: self.config.page_count,
            free_pages: self.alloc.free_count(self.config.page_count),
            live_pages: tally.live,
            pending_recycle_pages: self.alloc.pending_recycle,
            shared_pages: tally.shared,
            sealed_pages: tally.sealed,
            occupied_token_slots: tally.occupied,
            internal_fragmentation_slots: tally.fragmented,
            pressure: self.pressure(),
            reclaimed_pages: self.alloc.reclaimed,
            copy_on_write_copies: self.copy_on_write_copies,
        }
    }

    pub fn sequence_state(&self, id: &KvCacheId) -> Result<KvSequenceState, KvPagePoolError> {
        Ok(self.sequence(id)?.state)
    }

    pub fn token_count(&self, id: &KvCacheId) -> Result<u32, KvPagePoolError> {
        Ok(self.sequence(id)?.token_count)
    }

    pub fn pages_of(&self, id: &KvCacheId) -> Result<&[KvPhysicalPage], KvPagePoolError> {
        Ok(self.sequence(id)?.pages.as_slice())
    }

    /// Reports the sequence in the existing [`KvCachePageMetadata`] shape:
    /// `page_count` is the sequence's page table length, `occupied_pages` the
    /// table pages holding tokens, `prefix_shared_pages` the table pages with
    /// another owner, and `reusable_free_pages` the pool-wide free count.
    pub fn page_metadata(&self, id: &KvCacheId) -> Result<KvCachePageMetadata, KvPagePoolError> {
        let sequence = self.sequence(id)?;
        let occupied = sequence
            .pages
            .iter()
            .filter(|page| self.alloc.slots[page.0 as usize].occupied > 0)
            .count();
        let shared = sequence
            .pages
            .iter()
            .filter(|page| self.alloc.slots[page.0 as usize].owners > 1)
            .count();
        Ok(KvCachePageMetadata {
            page_size_tokens: self.config.page_size_tokens,
            page_count: sequence.pages.len() as u32,
            occupied_pages: occupied as u32,
            reusable_free_pages: self.alloc.free_count(self.config.page_count),
            prefix_shared_pages: shared as u32,
        })
    }

    pub fn create_sequence(&mut self, id: KvCacheId) -> Result<(), KvPagePoolError> {
        if self.sequences.contains_key(&id) {
            return Err(KvPagePoolError::SequenceExists);
        }
        self.sequences.insert(
            id,
            PoolSequence {
                state: KvSequenceState::Active,
                pages: Arc::new(Vec::new()),
                token_count: 0,
            },
        );
        Ok(())
    }

    /// Appends whole token rows. `rows` holds `row_width` elements per token.
    /// Admission covers every new page and any copy-on-write before the first
    /// write, so a failed append changes nothing.
    pub fn append(
        &mut self,
        id: &KvCacheId,
        rows: &[f32],
    ) -> Result<KvAppendOutcome, KvPagePoolError> {
        if !self.has_rows {
            return Err(KvPagePoolError::NoRowStorage);
        }
        let width = self.config.row_width as usize;
        if !rows.len().is_multiple_of(width) {
            return Err(KvPagePoolError::InvalidRowShape {
                row_width: self.config.row_width,
                elements: rows.len(),
            });
        }
        self.extend(id, rows.len() / width, Some(rows))
    }

    /// Appends `count` tokens to a ledger pool: pages and token count advance
    /// with the same admission and copy-on-write rules as [`Self::append`],
    /// but no row is stored.
    pub fn append_tokens(
        &mut self,
        id: &KvCacheId,
        count: u32,
    ) -> Result<KvAppendOutcome, KvPagePoolError> {
        if self.has_rows {
            return Err(KvPagePoolError::RowStorageRequired);
        }
        self.extend(id, count as usize, None)
    }

    /// Creates `id` already holding `tokens` tokens. Admission covers every
    /// page first, so a refused create leaves no sequence behind.
    pub fn create_sequence_with_tokens(
        &mut self,
        id: KvCacheId,
        tokens: u32,
    ) -> Result<(), KvPagePoolError> {
        if self.sequences.contains_key(&id) {
            return Err(KvPagePoolError::SequenceExists);
        }
        let page_size = self.config.page_size_tokens as usize;
        self.admit((tokens as usize).div_ceil(page_size))?;
        self.create_sequence(id.clone())?;
        if let Err(error) = self.append_tokens(&id, tokens) {
            // Unreachable after admission; drop the empty record so the
            // failed create is not observable.
            self.sequences.remove(&id);
            return Err(error);
        }
        Ok(())
    }

    /// Reports whether `count` more tokens would be admitted now, without
    /// changing the pool. Pages pending recycle are not counted, so `Ok`
    /// means the append would not wait for a completion.
    pub fn check_append(&self, id: &KvCacheId, count: u32) -> Result<(), KvPagePoolError> {
        let plan = self.plan(id, count as usize)?;
        self.admit(plan.pages_needed())
    }

    /// Creates `target` as a view of `source`'s pages, without copying data.
    pub fn fork(
        &mut self,
        source: &KvCacheId,
        target: KvCacheId,
        scope: KvForkScope,
    ) -> Result<(), KvPagePoolError> {
        if self.sequences.contains_key(&target) {
            return Err(KvPagePoolError::SequenceExists);
        }
        let parent = self.active_sequence(source)?;
        let page_size = self.config.page_size_tokens;
        let (pages, token_count) = match scope {
            // Shares the parent's page list; the first change either side
            // makes copies it, so the child's list is its own from then on.
            KvForkScope::Full => (Arc::clone(&parent.pages), parent.token_count),
            KvForkScope::SealedPrefix => {
                let full = (parent.token_count / page_size) as usize;
                (
                    Arc::new(parent.pages[..full].to_vec()),
                    full as u32 * page_size,
                )
            }
        };
        for page in pages.iter() {
            self.alloc.edit(*page, |slot| slot.owners += 1);
        }
        self.sequences.insert(
            target,
            PoolSequence {
                state: KvSequenceState::Active,
                pages,
                token_count,
            },
        );
        Ok(())
    }

    /// Stops future work on `id`. Its owner references drop at once; pages
    /// still pinned by a fence stay leased until that fence completes.
    pub fn cancel(&mut self, id: &KvCacheId) -> Result<(), KvPagePoolError> {
        self.retire(id, KvSequenceState::Cancelled)
    }

    /// Number of read fences that are open, for accounting and tests.
    pub fn open_fences(&self) -> usize {
        self.fences.len()
    }

    /// Releases `id` as a normal owner. Pages with no other owner or fence
    /// return to the free list at once.
    pub fn release(&mut self, id: &KvCacheId) -> Result<(), KvPagePoolError> {
        self.retire(id, KvSequenceState::Released)
    }

    /// Removes the record of a cancelled or released sequence.
    pub fn forget(&mut self, id: &KvCacheId) -> Result<(), KvPagePoolError> {
        let state = self.sequence(id)?.state;
        if state == KvSequenceState::Active {
            return Err(KvPagePoolError::SequenceActive);
        }
        self.sequences.remove(id);
        Ok(())
    }

    /// Adds `additional_pages` free pages to the pool. Existing pages and
    /// their leases are unaffected.
    pub fn grow(&mut self, additional_pages: u32) -> Result<(), KvPagePoolError> {
        let page_count = self
            .config
            .page_count
            .checked_add(additional_pages)
            .ok_or(KvPagePoolError::InvalidConfig)?;
        if self.has_rows {
            let elements = (page_count as usize)
                .checked_mul(self.config.page_size_tokens as usize)
                .and_then(|slots| slots.checked_mul(self.config.row_width as usize))
                .ok_or(KvPagePoolError::InvalidConfig)?;
            self.data.resize(elements, 0.0);
        }
        self.config.page_count = page_count;
        Ok(())
    }

    /// Pins the sequence's current pages for an in-flight read. Future appends
    /// to the sequence do not affect this fence's rows. A ledger pool can pin
    /// too, so retirement still waits for an in-flight read; only
    /// [`Self::read_row`] needs row storage.
    pub fn begin_read(&mut self, id: &KvCacheId) -> Result<KvReadFence, KvPagePoolError> {
        let sequence = self.active_sequence(id)?;
        let pages = Arc::clone(&sequence.pages);
        let token_count = sequence.token_count;
        let token = CompletionTokenId::new(self.next_fence, 0);
        self.next_fence += 1;
        for page in pages.iter() {
            self.alloc.edit(*page, |slot| slot.fences += 1);
        }
        self.fences.insert(token, pages);
        Ok(KvReadFence {
            pool: self.id,
            token,
            sequence: id.clone(),
            token_count,
        })
    }

    /// Returns one committed token row to an attention read under `fence`.
    pub fn read_row(&self, fence: &KvReadFence, position: u32) -> Result<&[f32], KvPagePoolError> {
        if !self.has_rows {
            return Err(KvPagePoolError::NoRowStorage);
        }
        let pages = self.fence_pages(fence)?;
        if position >= fence.token_count {
            return Err(KvPagePoolError::PositionOutOfRange);
        }
        let page_size = self.config.page_size_tokens;
        let page = pages[(position / page_size) as usize];
        let width = self.config.row_width as usize;
        let start = offset(self.config, page, (position % page_size) as usize);
        Ok(&self.data[start..start + width])
    }

    /// Ends a read. Pages it was the last holder of return to the free list.
    pub fn complete_read(&mut self, fence: KvReadFence) -> Result<(), KvPagePoolError> {
        self.fence_pages(&fence)?;
        let pages = self
            .fences
            .remove(&fence.token)
            .ok_or(KvPagePoolError::FenceNotFound)?;
        for page in pages.iter() {
            self.alloc.edit(*page, |slot| slot.fences -= 1);
            if !self.alloc.slots[page.0 as usize].is_allocated() {
                self.alloc.pending_recycle -= 1;
                self.alloc.reclaim(*page);
            }
        }
        Ok(())
    }

    /// Drops the last `rows` tokens of `id`, for speculative-decoding rollback.
    /// Pages that no longer hold a token drop their owner reference: they
    /// return to the free list, or wait for a fence that still pins them.
    /// A partially kept tail that another owner or a fence also holds is
    /// copied first, so no other holder's rows or counts change. Admission for
    /// that one copy is checked before any state changes.
    pub fn truncate(
        &mut self,
        id: &KvCacheId,
        rows: u32,
    ) -> Result<KvTruncateOutcome, KvPagePoolError> {
        let sequence = self.active_sequence(id)?;
        let token_count = sequence.token_count;
        if rows > token_count {
            return Err(KvPagePoolError::TruncateOutOfRange);
        }
        let unchanged = KvTruncateOutcome {
            token_count,
            pages_released: 0,
            copy_on_write_copies: 0,
        };
        if rows == 0 {
            return Ok(unchanged);
        }
        let new_count = token_count - rows;
        let page_size = self.config.page_size_tokens;
        let keep = new_count.div_ceil(page_size) as usize;
        let fill = (new_count % page_size) as usize;
        let copy_tail = fill > 0 && {
            let tail = sequence.pages[keep - 1];
            let slot = self.alloc.slots[tail.0 as usize];
            slot.owners > 1 || slot.fences > 0
        };
        // Dropped pages that no other owner or fence holds return to the free
        // list as soon as they are dropped, so they count toward the one page
        // the tail copy needs. Pages a fence pins only become free later.
        let releasing = sequence.pages[keep..]
            .iter()
            .filter(|page| {
                let slot = self.alloc.slots[page.0 as usize];
                slot.owners == 1 && slot.fences == 0
            })
            .count();
        self.admit_releasing(usize::from(copy_tail), releasing)?;

        let page_count = self.config.page_count;
        let config = self.config;
        let has_rows = self.has_rows;
        let width = config.row_width as usize;
        let sequence = self
            .sequences
            .get_mut(id)
            .ok_or(KvPagePoolError::SequenceNotFound)?;
        let pages = Arc::make_mut(&mut sequence.pages);
        let dropped = pages.split_off(keep);
        let released = dropped.len() as u32;
        for page in dropped {
            self.alloc.drop_owner(page);
        }
        if copy_tail {
            let old = *pages.last().ok_or(KvPagePoolError::Internal)?;
            let fresh = self.alloc.take(page_count)?;
            if has_rows {
                let src = offset(config, old, 0);
                let dst = offset(config, fresh, 0);
                self.data.copy_within(src..src + fill * width, dst);
            }
            self.alloc.edit(fresh, |slot| {
                *slot = PageSlot {
                    owners: 1,
                    fences: 0,
                    occupied: fill as u32,
                }
            });
            self.alloc.drop_owner(old);
            *pages.last_mut().ok_or(KvPagePoolError::Internal)? = fresh;
            self.copy_on_write_copies += 1;
        } else if fill > 0 {
            let tail = *pages.last().ok_or(KvPagePoolError::Internal)?;
            self.alloc.edit(tail, |slot| slot.occupied = fill as u32);
        }
        sequence.token_count = new_count;
        Ok(KvTruncateOutcome {
            token_count: new_count,
            pages_released: released,
            copy_on_write_copies: u32::from(copy_tail),
        })
    }

    /// Shared by [`Self::append`] and [`Self::append_tokens`]. `rows` is `None`
    /// for a ledger pool; otherwise it holds `total_rows` rows of `row_width`.
    fn extend(
        &mut self,
        id: &KvCacheId,
        total_rows: usize,
        rows: Option<&[f32]>,
    ) -> Result<KvAppendOutcome, KvPagePoolError> {
        let plan = self.plan(id, total_rows)?;
        if total_rows == 0 {
            return Ok(KvAppendOutcome {
                tokens_appended: 0,
                token_count: plan.token_count,
                pages_allocated: 0,
                copy_on_write_copies: 0,
            });
        }
        self.admit(plan.pages_needed())?;

        // Mutate. Admission reserved the free pages, so `take` cannot run out.
        let page_count = self.config.page_count;
        let page_size = self.config.page_size_tokens as usize;
        let width = self.config.row_width as usize;
        let config = self.config;
        let has_rows = self.has_rows;
        let copies = usize::from(plan.copy_tail);
        let sequence = self
            .sequences
            .get_mut(id)
            .ok_or(KvPagePoolError::SequenceNotFound)?;

        if plan.copy_tail {
            let old = plan.tail.ok_or(KvPagePoolError::Internal)?;
            let fresh = self.alloc.take(page_count)?;
            if has_rows {
                let src = offset(config, old, 0);
                let dst = offset(config, fresh, 0);
                self.data
                    .copy_within(src..src + plan.tail_fill * width, dst);
            }
            self.alloc.edit(fresh, |slot| {
                *slot = PageSlot {
                    owners: 1,
                    fences: 0,
                    occupied: plan.tail_fill as u32,
                }
            });
            // The old tail had more than one owner, so it stays allocated.
            self.alloc.drop_owner(old);
            let last = Arc::make_mut(&mut sequence.pages)
                .last_mut()
                .ok_or(KvPagePoolError::Internal)?;
            *last = fresh;
            self.copy_on_write_copies += 1;
        }

        let mut row = 0usize;
        if plan.tail_fill > 0 {
            let page = *sequence.pages.last().ok_or(KvPagePoolError::Internal)?;
            let space_in_tail = page_size - plan.tail_fill;
            let take = space_in_tail.min(total_rows);
            if let Some(rows) = rows {
                write_rows(
                    config,
                    &mut self.data,
                    page,
                    plan.tail_fill,
                    &rows[..take * width],
                );
            }
            self.alloc.edit(page, |slot| slot.occupied += take as u32);
            row = take;
        }

        let mut pages_allocated = 0u32;
        while row < total_rows {
            let page = self.alloc.take(page_count)?;
            let take = page_size.min(total_rows - row);
            self.alloc.edit(page, |slot| {
                *slot = PageSlot {
                    owners: 1,
                    fences: 0,
                    occupied: take as u32,
                }
            });
            if let Some(rows) = rows {
                write_rows(
                    config,
                    &mut self.data,
                    page,
                    0,
                    &rows[row * width..(row + take) * width],
                );
            }
            Arc::make_mut(&mut sequence.pages).push(page);
            pages_allocated += 1;
            row += take;
        }

        sequence.token_count = plan.token_count + total_rows as u32;
        Ok(KvAppendOutcome {
            tokens_appended: total_rows as u32,
            token_count: sequence.token_count,
            pages_allocated,
            copy_on_write_copies: copies as u32,
        })
    }

    /// Decides the page demand of appending `total_rows` tokens to `id`
    /// without changing state. Fails if `id` is unknown or not active.
    fn plan(&self, id: &KvCacheId, total_rows: usize) -> Result<AppendPlan, KvPagePoolError> {
        let sequence = self.active_sequence(id)?;
        let page_size = self.config.page_size_tokens as usize;
        let token_count = sequence.token_count;
        // Reject before any state changes: the new count must be representable.
        u32::try_from(total_rows)
            .ok()
            .and_then(|rows| token_count.checked_add(rows))
            .ok_or(KvPagePoolError::TokenCountOverflow)?;
        let tail_fill = token_count as usize % page_size;
        let tail = if tail_fill > 0 {
            sequence.pages.last().copied()
        } else {
            None
        };
        let copy_tail = tail.is_some_and(|page| self.alloc.slots[page.0 as usize].owners > 1);
        let space_in_tail = if tail_fill > 0 {
            page_size - tail_fill
        } else {
            0
        };
        let overflow = total_rows.saturating_sub(space_in_tail);
        Ok(AppendPlan {
            token_count,
            tail,
            tail_fill,
            copy_tail,
            new_pages: overflow.div_ceil(page_size),
        })
    }

    /// Stops future work on `id` and drops its owner references.
    fn retire(&mut self, id: &KvCacheId, state: KvSequenceState) -> Result<(), KvPagePoolError> {
        self.active_sequence(id)?;
        let pages = {
            let sequence = self
                .sequences
                .get_mut(id)
                .ok_or(KvPagePoolError::SequenceNotFound)?;
            sequence.state = state;
            std::mem::take(&mut sequence.pages)
        };
        for page in pages.iter() {
            self.alloc.drop_owner(*page);
        }
        Ok(())
    }

    fn admit(&self, needed: usize) -> Result<(), KvPagePoolError> {
        self.admit_releasing(needed, 0)
    }

    /// [`Self::admit`] for a change that first drops `releasing` owner
    /// references on pages no other holder keeps. Those pages are free for
    /// the change, so they count as free here; the refusal reports them so.
    fn admit_releasing(&self, needed: usize, releasing: usize) -> Result<(), KvPagePoolError> {
        let free = self.alloc.free_count(self.config.page_count) as usize + releasing;
        if needed <= free {
            return Ok(());
        }
        let pending_recycle = self.alloc.pending_recycle;
        let needed = saturating_u32(needed);
        let free = saturating_u32(free);
        if needed as usize <= free as usize + pending_recycle as usize {
            Err(KvPagePoolError::AwaitingRecycle {
                needed,
                free,
                pending_recycle,
            })
        } else {
            Err(KvPagePoolError::PoolExhausted {
                needed,
                free,
                pending_recycle,
            })
        }
    }

    /// The pages a fence pins. A fence issued by another pool is refused even
    /// when its token matches an open fence here.
    fn fence_pages(
        &self,
        fence: &KvReadFence,
    ) -> Result<&Arc<Vec<KvPhysicalPage>>, KvPagePoolError> {
        if fence.pool != self.id {
            return Err(KvPagePoolError::FenceNotFound);
        }
        self.fences
            .get(&fence.token)
            .ok_or(KvPagePoolError::FenceNotFound)
    }

    fn sequence(&self, id: &KvCacheId) -> Result<&PoolSequence, KvPagePoolError> {
        self.sequences
            .get(id)
            .ok_or(KvPagePoolError::SequenceNotFound)
    }

    fn active_sequence(&self, id: &KvCacheId) -> Result<&PoolSequence, KvPagePoolError> {
        let sequence = self.sequence(id)?;
        if sequence.state != KvSequenceState::Active {
            return Err(KvPagePoolError::SequenceNotActive(sequence.state));
        }
        Ok(sequence)
    }
}

fn offset(config: KvPagePoolConfig, page: KvPhysicalPage, slot: usize) -> usize {
    let width = config.row_width as usize;
    let page_size = config.page_size_tokens as usize;
    (page.0 as usize * page_size + slot) * width
}

fn write_rows(
    config: KvPagePoolConfig,
    data: &mut [f32],
    page: KvPhysicalPage,
    first_slot: usize,
    rows: &[f32],
) {
    let start = offset(config, page, first_slot);
    data[start..start + rows.len()].copy_from_slice(rows);
}

fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvPagePoolError {
    InvalidConfig,
    InvalidRowShape {
        row_width: u32,
        elements: usize,
    },
    /// The pool stores no rows (ledger mode), so rows cannot be appended or read.
    NoRowStorage,
    /// The pool stores rows, so token-only appends are refused.
    RowStorageRequired,
    SequenceExists,
    SequenceNotFound,
    SequenceNotActive(KvSequenceState),
    SequenceActive,
    /// Not enough free pages, and the pending-recycle pages would not cover
    /// the shortfall either. Only owners releasing pages can make room.
    PoolExhausted {
        needed: u32,
        free: u32,
        pending_recycle: u32,
    },
    /// Enough pages will return once their completion fences finish.
    AwaitingRecycle {
        needed: u32,
        free: u32,
        pending_recycle: u32,
    },
    FenceNotFound,
    PositionOutOfRange,
    /// A truncate asked to drop more tokens than the sequence holds.
    TruncateOutOfRange,
    TokenCountOverflow,
    Internal,
}

impl fmt::Display for KvPagePoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("kv page pool configuration invalid"),
            Self::InvalidRowShape {
                row_width,
                elements,
            } => write!(
                f,
                "kv page pool rows of {elements} elements do not divide into rows of {row_width}"
            ),
            Self::NoRowStorage => f.write_str("kv page pool stores no rows"),
            Self::RowStorageRequired => {
                f.write_str("kv page pool stores rows; use append with row data")
            }
            Self::SequenceExists => f.write_str("kv page pool sequence exists"),
            Self::SequenceNotFound => f.write_str("kv page pool sequence not found"),
            Self::SequenceNotActive(state) => {
                write!(f, "kv page pool sequence is {state:?}, not active")
            }
            Self::SequenceActive => f.write_str("kv page pool sequence is still active"),
            Self::PoolExhausted {
                needed,
                free,
                pending_recycle,
            } => write!(
                f,
                "kv page pool exhausted: {needed} pages needed, {free} free, {pending_recycle} pending recycle"
            ),
            Self::AwaitingRecycle {
                needed,
                free,
                pending_recycle,
            } => write!(
                f,
                "kv page pool awaiting recycle: {needed} pages needed, {free} free, {pending_recycle} pending recycle"
            ),
            Self::FenceNotFound => f.write_str("kv page pool read fence not found"),
            Self::PositionOutOfRange => f.write_str("kv page pool position out of range"),
            Self::TruncateOutOfRange => {
                f.write_str("kv page pool truncate drops more tokens than the sequence holds")
            }
            Self::TokenCountOverflow => f.write_str("kv page pool token count overflow"),
            Self::Internal => f.write_str("kv page pool internal error"),
        }
    }
}

impl Error for KvPagePoolError {}

#[cfg(test)]
mod tests;
