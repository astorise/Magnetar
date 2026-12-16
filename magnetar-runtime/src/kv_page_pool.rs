//! Operational paged KV page pool (`operate-paged-kv-storage`, D06).
//!
//! The pool is the Runtime-side page table and allocator behind the
//! [`KvCacheId`] records of [`crate::kv_cache`]. It owns a fixed set of
//! equally sized physical pages, a logical-to-physical page table per
//! sequence, reference counts held by sequences (owners) and by in-flight
//! reads (completion fences), and copy-on-write for a shared partially filled
//! tail page. It reports [`crate::KvCachePageMetadata`] for a sequence and
//! does not replace the contiguous KV path.
//!
//! Invariants, checked by the contract tests:
//!
//! - a physical page is on the free list exactly when no owner and no fence
//!   references it;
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
//! Accounting keeps two conditions apart. Internal fragmentation is unused
//! token slots in partially filled live pages. True exhaustion is the state in
//! which no page is free and no page is pending recycle. Pages pending recycle
//! are reported separately because they become free on completion.
//!
//! Scope: F32 rows on the Reference CPU path, one pool, no Provider handles and
//! no portable WIT surface. Provider page operations and device placement are
//! outside this module.

use crate::{KvCacheId, KvCachePageMetadata};
use magnetar_core::CompletionTokenId;
use std::{
    collections::{BTreeMap, VecDeque},
    error::Error,
    fmt,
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

    fn is_pending_recycle(self) -> bool {
        self.owners == 0 && self.fences > 0
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PoolSequence {
    state: KvSequenceState,
    pages: Vec<KvPhysicalPage>,
    token_count: u32,
}

#[derive(Clone, Debug)]
pub struct KvPagePool {
    config: KvPagePoolConfig,
    slots: Vec<PageSlot>,
    free: VecDeque<KvPhysicalPage>,
    data: Vec<f32>,
    sequences: BTreeMap<KvCacheId, PoolSequence>,
    fences: BTreeMap<CompletionTokenId, Vec<KvPhysicalPage>>,
    next_fence: u64,
    copy_on_write_copies: u64,
    reclaimed_pages: u64,
}

impl KvPagePool {
    pub fn new(config: KvPagePoolConfig) -> Result<Self, KvPagePoolError> {
        config.validate()?;
        let elements = config.page_count as usize
            * config.page_size_tokens as usize
            * config.row_width as usize;
        Ok(Self {
            config,
            slots: vec![PageSlot::default(); config.page_count as usize],
            free: (0..config.page_count).map(KvPhysicalPage).collect(),
            data: vec![0.0; elements],
            sequences: BTreeMap::new(),
            fences: BTreeMap::new(),
            next_fence: 1,
            copy_on_write_copies: 0,
            reclaimed_pages: 0,
        })
    }

    pub fn config(&self) -> KvPagePoolConfig {
        self.config
    }

    pub fn pressure(&self) -> KvPoolPressure {
        if !self.free.is_empty() {
            KvPoolPressure::Available
        } else if self.pending_recycle_count() > 0 {
            KvPoolPressure::AwaitingRecycle
        } else {
            KvPoolPressure::Exhausted
        }
    }

    pub fn stats(&self) -> KvPoolStats {
        let page_size = self.config.page_size_tokens;
        let mut live = 0u32;
        let mut shared = 0u32;
        let mut sealed = 0u32;
        let mut occupied_total = 0u64;
        let mut fragmented = 0u64;
        for slot in self.slots.iter().filter(|slot| slot.owners > 0) {
            live += 1;
            if slot.owners > 1 {
                shared += 1;
            }
            if slot.occupied == page_size {
                sealed += 1;
            }
            occupied_total += u64::from(slot.occupied);
            fragmented += u64::from(page_size - slot.occupied);
        }
        KvPoolStats {
            page_count: self.config.page_count,
            free_pages: self.free.len() as u32,
            live_pages: live,
            pending_recycle_pages: self.pending_recycle_count(),
            shared_pages: shared,
            sealed_pages: sealed,
            occupied_token_slots: occupied_total,
            internal_fragmentation_slots: fragmented,
            pressure: self.pressure(),
            reclaimed_pages: self.reclaimed_pages,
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
        Ok(&self.sequence(id)?.pages)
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
            .filter(|page| self.slots[page.0 as usize].occupied > 0)
            .count();
        let shared = sequence
            .pages
            .iter()
            .filter(|page| self.slots[page.0 as usize].owners > 1)
            .count();
        Ok(KvCachePageMetadata {
            page_size_tokens: self.config.page_size_tokens,
            page_count: sequence.pages.len() as u32,
            occupied_pages: occupied as u32,
            reusable_free_pages: self.free.len() as u32,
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
                pages: Vec::new(),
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
        let width = self.config.row_width as usize;
        let page_size = self.config.page_size_tokens as usize;
        if !rows.len().is_multiple_of(width) {
            return Err(KvPagePoolError::InvalidRowShape {
                row_width: self.config.row_width,
                elements: rows.len(),
            });
        }
        let token_count = self.active_sequence(id)?.token_count;
        let total_rows = rows.len() / width;
        if total_rows == 0 {
            return Ok(KvAppendOutcome {
                tokens_appended: 0,
                token_count,
                pages_allocated: 0,
                copy_on_write_copies: 0,
            });
        }

        // Plan: decide every page count before touching state.
        let tail_fill = token_count as usize % page_size;
        let tail = if tail_fill > 0 {
            self.sequence(id)?.pages.last().copied()
        } else {
            None
        };
        let copy_tail = tail.is_some_and(|page| self.slots[page.0 as usize].owners > 1);
        let space_in_tail = if tail_fill > 0 {
            page_size - tail_fill
        } else {
            0
        };
        let overflow = total_rows.saturating_sub(space_in_tail);
        let new_pages = overflow.div_ceil(page_size);
        let copies = usize::from(copy_tail);
        self.admit(new_pages + copies)?;

        // Mutate. Admission reserved the free pages, so these drains cannot
        // run short. The sequence is taken out of the map for the writes.
        let mut sequence = self
            .sequences
            .remove(id)
            .ok_or(KvPagePoolError::SequenceNotFound)?;
        let mut reserved = self
            .free
            .drain(..new_pages + copies)
            .collect::<VecDeque<_>>();
        let mut row = 0usize;

        if copy_tail {
            let old = tail.ok_or(KvPagePoolError::Internal)?;
            let fresh = reserved.pop_front().ok_or(KvPagePoolError::Internal)?;
            let src = self.offset(old, 0);
            let dst = self.offset(fresh, 0);
            self.data.copy_within(src..src + tail_fill * width, dst);
            self.slots[fresh.0 as usize] = PageSlot {
                owners: 1,
                fences: 0,
                occupied: tail_fill as u32,
            };
            // The old tail had more than one owner, so it stays allocated.
            self.slots[old.0 as usize].owners -= 1;
            if let Some(last) = sequence.pages.last_mut() {
                *last = fresh;
            }
            self.copy_on_write_copies += 1;
        }

        if tail_fill > 0
            && let Some(&page) = sequence.pages.last()
        {
            let take = space_in_tail.min(total_rows);
            self.write_rows(page, tail_fill, &rows[..take * width]);
            self.slots[page.0 as usize].occupied += take as u32;
            row = take;
        }

        let mut pages_allocated = 0u32;
        while row < total_rows {
            let page = reserved.pop_front().ok_or(KvPagePoolError::Internal)?;
            let take = page_size.min(total_rows - row);
            self.slots[page.0 as usize] = PageSlot {
                owners: 1,
                fences: 0,
                occupied: take as u32,
            };
            self.write_rows(page, 0, &rows[row * width..(row + take) * width]);
            sequence.pages.push(page);
            pages_allocated += 1;
            row += take;
        }
        debug_assert!(reserved.is_empty(), "admission reserved an unused page");

        sequence.token_count = token_count + total_rows as u32;
        let new_token_count = sequence.token_count;
        self.sequences.insert(id.clone(), sequence);
        Ok(KvAppendOutcome {
            tokens_appended: total_rows as u32,
            token_count: new_token_count,
            pages_allocated,
            copy_on_write_copies: copies as u32,
        })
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
            KvForkScope::Full => (parent.pages.clone(), parent.token_count),
            KvForkScope::SealedPrefix => {
                let full = (parent.token_count / page_size) as usize;
                (parent.pages[..full].to_vec(), full as u32 * page_size)
            }
        };
        for page in &pages {
            self.slots[page.0 as usize].owners += 1;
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

    /// Pins the sequence's current pages for an in-flight read. Future appends
    /// to the sequence do not affect this fence's rows.
    pub fn begin_read(&mut self, id: &KvCacheId) -> Result<KvReadFence, KvPagePoolError> {
        let sequence = self.active_sequence(id)?;
        let pages = sequence.pages.clone();
        let token_count = sequence.token_count;
        let token = CompletionTokenId::new(self.next_fence, 0);
        self.next_fence += 1;
        for page in &pages {
            self.slots[page.0 as usize].fences += 1;
        }
        self.fences.insert(token, pages);
        Ok(KvReadFence {
            token,
            sequence: id.clone(),
            token_count,
        })
    }

    /// Returns one committed token row to an attention read under `fence`.
    pub fn read_row(&self, fence: &KvReadFence, position: u32) -> Result<&[f32], KvPagePoolError> {
        let pages = self
            .fences
            .get(&fence.token)
            .ok_or(KvPagePoolError::FenceNotFound)?;
        if position >= fence.token_count {
            return Err(KvPagePoolError::PositionOutOfRange);
        }
        let page_size = self.config.page_size_tokens;
        let page = pages[(position / page_size) as usize];
        let width = self.config.row_width as usize;
        let start = self.offset(page, (position % page_size) as usize);
        Ok(&self.data[start..start + width])
    }

    /// Ends a read. Pages it was the last holder of return to the free list.
    pub fn complete_read(&mut self, fence: KvReadFence) -> Result<(), KvPagePoolError> {
        let pages = self
            .fences
            .remove(&fence.token)
            .ok_or(KvPagePoolError::FenceNotFound)?;
        for page in pages {
            let slot = &mut self.slots[page.0 as usize];
            slot.fences -= 1;
            if !slot.is_allocated() {
                slot.occupied = 0;
                self.free.push_back(page);
                self.reclaimed_pages += 1;
            }
        }
        Ok(())
    }

    fn retire(&mut self, id: &KvCacheId, state: KvSequenceState) -> Result<(), KvPagePoolError> {
        self.active_sequence(id)?;
        let sequence = self
            .sequences
            .get_mut(id)
            .ok_or(KvPagePoolError::SequenceNotFound)?;
        sequence.state = state;
        let pages = std::mem::take(&mut sequence.pages);
        for page in pages {
            let slot = &mut self.slots[page.0 as usize];
            slot.owners -= 1;
            if !slot.is_allocated() {
                slot.occupied = 0;
                self.free.push_back(page);
                self.reclaimed_pages += 1;
            }
        }
        Ok(())
    }

    fn admit(&self, needed: usize) -> Result<(), KvPagePoolError> {
        let free = self.free.len();
        if needed <= free {
            return Ok(());
        }
        let pending = self.pending_recycle_count() as usize;
        let needed = saturating_u32(needed);
        let free = saturating_u32(free);
        let pending_recycle = saturating_u32(pending);
        if needed as usize <= free as usize + pending {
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

    fn pending_recycle_count(&self) -> u32 {
        self.slots
            .iter()
            .filter(|slot| slot.is_pending_recycle())
            .count() as u32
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

    fn offset(&self, page: KvPhysicalPage, slot: usize) -> usize {
        let width = self.config.row_width as usize;
        let page_size = self.config.page_size_tokens as usize;
        (page.0 as usize * page_size + slot) * width
    }

    fn write_rows(&mut self, page: KvPhysicalPage, first_slot: usize, rows: &[f32]) {
        let start = self.offset(page, first_slot);
        self.data[start..start + rows.len()].copy_from_slice(rows);
    }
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
            Self::Internal => f.write_str("kv page pool internal error"),
        }
    }
}

impl Error for KvPagePoolError {}

#[cfg(test)]
mod tests;
