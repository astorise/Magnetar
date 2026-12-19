//! Prefix cache entries and their memory on the Runtime.

use super::*;
use std::num::NonZeroUsize;

impl Runtime {
    pub fn create_prefix_cache_entry(
        &mut self,
        entry: PrefixCacheEntry,
        policy: &PrefixCachePolicy,
    ) -> Result<PrefixCacheEntryId, PrefixCacheError> {
        let (id, evicted) = self.prefix_caches.create_with_evictions(entry, policy)?;
        // Entries evicted to stay within the index bound give back their memory.
        // Admission is all or nothing: every victim is attempted even when one
        // release fails, and a failure withdraws the new entry, so the call
        // returns an error with no entry inserted.
        let mut first_failure = None;
        for victim in &evicted {
            if let Err(error) = self.release_prefix_cache_memory(victim) {
                first_failure.get_or_insert(error);
            }
        }
        match first_failure {
            None => Ok(id),
            Some(error) => {
                self.prefix_caches.withdraw(&id)?;
                Err(error)
            }
        }
    }

    /// Bounds the Runtime's prefix index to `max_entries` live entries; past
    /// the bound, the least recently used reusable entry is evicted and its
    /// memory released (see [`PrefixCacheManager::create_with_evictions`]).
    pub fn set_prefix_cache_max_entries(&mut self, max_entries: Option<NonZeroUsize>) {
        self.prefix_caches.set_max_entries(max_entries);
    }

    pub fn allocate_prefix_cache_memory(
        &mut self,
        entry: &PrefixCacheEntryId,
    ) -> Result<MemoryAllocationId, PrefixCacheError> {
        self.refresh_reported_pinned_bytes();
        self.prefix_caches.allocate_memory(entry, &mut self.memory)
    }

    pub fn prefix_cache_entry(
        &self,
        entry: &PrefixCacheEntryId,
    ) -> Result<&PrefixCacheEntry, PrefixCacheError> {
        self.prefix_caches.entry(entry)
    }

    pub fn lookup_prefix_cache(
        &mut self,
        request: &PrefixCacheLookupRequest,
    ) -> PrefixCacheLookupResult {
        self.prefix_caches.lookup(request)
    }

    pub fn validate_prefix_cache_reuse(
        &mut self,
        entry: &PrefixCacheEntryId,
        request: &PrefixCacheLookupRequest,
    ) -> Result<(), PrefixCacheError> {
        self.prefix_caches.validate_reuse(entry, request)
    }

    pub fn evict_prefix_cache_entry(
        &mut self,
        entry: &PrefixCacheEntryId,
    ) -> Result<(), PrefixCacheError> {
        self.release_prefix_cache_memory(entry)?;
        self.prefix_caches.evict(entry)
    }

    pub fn invalidate_prefix_cache_entry(
        &mut self,
        entry: &PrefixCacheEntryId,
    ) -> Result<(), PrefixCacheError> {
        self.prefix_caches.invalidate(entry)
    }

    pub fn release_prefix_cache_entry(
        &mut self,
        entry: &PrefixCacheEntryId,
    ) -> Result<(), PrefixCacheError> {
        self.release_prefix_cache_memory(entry)?;
        self.prefix_caches.release(entry)
    }

    fn release_prefix_cache_memory(
        &mut self,
        entry: &PrefixCacheEntryId,
    ) -> Result<(), PrefixCacheError> {
        if let Some(allocation) = self.prefix_cache_entry(entry)?.memory_allocation {
            self.memory
                .release(allocation)
                .map_err(|_| PrefixCacheError::PrefixAllocationFailed)?;
        }
        Ok(())
    }
}
