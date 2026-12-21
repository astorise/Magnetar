//! KV cache lifecycle, tenant access and quota charging on the Runtime.

use super::*;

impl Runtime {
    /// Creates a cache. Its initial pages are charged to the owning Model
    /// Instance's quota; when that quota refuses them, the cache is removed
    /// again and the refusal is returned.
    pub fn create_kv_cache(&mut self, cache: KvCache) -> Result<KvCacheId, KvCacheError> {
        let id = self.kv_caches.create(cache)?;
        self.admit_created_kv_cache(id)
    }

    /// Creates a cache owned by `tenant`. Only `tenant`'s tenant-scoped
    /// methods reach it. Quota admission as in [`Self::create_kv_cache`].
    pub fn create_kv_cache_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: KvCache,
    ) -> Result<KvCacheId, KvCacheError> {
        let id = self.kv_caches.create_for_tenant(tenant, cache)?;
        self.admit_created_kv_cache(id)
    }

    /// Charges the pages of a cache just created to its quota. A refusal
    /// releases and forgets the cache, so no page or charge is left behind.
    fn admit_created_kv_cache(&mut self, id: KvCacheId) -> Result<KvCacheId, KvCacheError> {
        if let Err(error) = self.sync_kv_quota(&id) {
            let _ = self.release_kv_cache(&id);
            let _ = self.kv_caches.forget_released(&id);
            return Err(error);
        }
        Ok(id)
    }

    /// The cache `id`, when `tenant` owns it. Any other tenant gets
    /// `CacheNotFound`, as does an unknown id.
    pub fn kv_cache_for_tenant(
        &self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<&KvCache, KvCacheError> {
        self.kv_caches.cache_for_tenant(tenant, id)
    }

    /// Page accounting of a cache `tenant` owns.
    pub fn kv_cache_page_metadata_for_tenant(
        &self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<KvCachePageMetadata, KvCacheError> {
        self.kv_caches.page_metadata_for_tenant(tenant, id)
    }

    /// Pool-wide page counters across every tenant. Carries no sequence data.
    pub fn kv_page_pool_stats(&self) -> KvPoolStats {
        self.kv_caches.page_pool_stats()
    }

    /// Redacted KV cache observations, all tenants.
    pub fn kv_cache_observations(&self) -> &[KvCacheObservation] {
        self.kv_caches.observations()
    }

    /// Reuse check for a cache `tenant` owns.
    pub fn validate_kv_cache_reuse_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: &KvCacheId,
        compatibility: &KvCacheCompatibility,
        affinity: Option<&ResourceAffinity>,
    ) -> Result<(), KvCacheError> {
        self.kv_caches
            .validate_reuse_for_tenant(tenant, cache, compatibility, affinity)
    }

    /// Forks `source`, a cache `tenant` owns, into a new cache owned by
    /// `tenant`. The fork's page charge must fit its Model Instance's quota,
    /// or the fork is refused and removed again.
    pub fn fork_kv_prefix_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        source: &KvCacheId,
        requested: &KvCacheCompatibility,
        scope: KvForkScope,
    ) -> Result<KvCacheId, KvCacheError> {
        let fork = self
            .kv_caches
            .fork_prefix(tenant, source, requested, scope)?;
        if let Err(error) = self.sync_kv_quota(&fork) {
            let _ = self.release_kv_cache(&fork);
            let _ = self.kv_caches.forget_released(&fork);
            return Err(error);
        }
        Ok(fork)
    }

    /// Drops the last `rows` committed tokens of a cache `tenant` owns.
    pub fn truncate_kv_cache_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: &KvCacheId,
        rows: u32,
    ) -> Result<(), KvCacheError> {
        self.kv_caches.truncate(tenant, cache, rows)?;
        self.sync_kv_quota(cache)
    }

    /// Releases a cache `tenant` owns, with its memory and prefix entries.
    pub fn release_kv_cache_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: &KvCacheId,
    ) -> Result<(), KvCacheError> {
        self.kv_caches.cache_for_tenant(tenant, cache)?;
        self.release_kv_cache(cache)
    }

    /// Evicts a cache `tenant` owns, with its memory.
    pub fn evict_kv_cache_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: &KvCacheId,
    ) -> Result<(), KvCacheError> {
        self.kv_caches.cache_for_tenant(tenant, cache)?;
        self.evict_kv_cache(cache)
    }

    /// Releases every live KV cache of a Model Instance, through the same path
    /// as an unload: MemoryManager allocations, prefix entries and the quota
    /// charge all go with each cache.
    pub fn release_model_instance_kv_caches(
        &mut self,
        instance: &ModelInstanceId,
    ) -> Result<Vec<KvCacheId>, KvCacheError> {
        let model = GenerationModelReference::ModelInstance(instance.clone());
        let ids = self
            .kv_caches
            .caches()
            .filter(|cache| cache.compatibility.model == model)
            .filter(|cache| cache.lifecycle != KvCacheLifecycleState::Released)
            .map(|cache| cache.id.clone())
            .collect::<Vec<_>>();
        for id in &ids {
            self.release_kv_cache(id)?;
        }
        Ok(ids)
    }

    pub fn allocate_kv_cache_memory(
        &mut self,
        cache: &KvCacheId,
    ) -> Result<MemoryAllocationId, KvCacheError> {
        self.refresh_reported_pinned_bytes();
        self.kv_caches.allocate_memory(cache, &mut self.memory)
    }

    pub fn kv_cache(&self, cache: &KvCacheId) -> Result<&KvCache, KvCacheError> {
        self.kv_caches.cache(cache)
    }

    pub fn validate_kv_cache_reuse(
        &mut self,
        cache: &KvCacheId,
        compatibility: &KvCacheCompatibility,
        affinity: Option<&ResourceAffinity>,
    ) -> Result<(), KvCacheError> {
        self.kv_caches
            .validate_reuse(cache, compatibility, affinity)
    }

    /// Checks, without changing state, that `tokens` more committed tokens
    /// are admitted by the KV page ledger for `cache` and, when the owning
    /// model instance has a memory quota, by that quota. Callers that publish
    /// state before committing use this to refuse early, so a refusal leaves
    /// their pending step retryable.
    pub fn kv_cache_can_append(&self, cache: &KvCacheId, tokens: u32) -> Result<(), KvCacheError> {
        self.kv_caches.can_append_tokens(cache, tokens)?;
        self.admit_kv_commit(cache, tokens)
    }

    pub fn prefill_kv_cache_completed(
        &mut self,
        cache: &KvCacheId,
        tokens: u32,
    ) -> Result<(), KvCacheError> {
        self.admit_kv_commit(cache, tokens)?;
        self.kv_caches.prefill_completed(cache, tokens)?;
        self.sync_kv_quota(cache)
    }

    pub fn append_decode_kv_cache(
        &mut self,
        cache: &KvCacheId,
        tokens: u32,
    ) -> Result<(), KvCacheError> {
        self.admit_kv_commit(cache, tokens)?;
        self.kv_caches.decode_append(cache, tokens)?;
        self.sync_kv_quota(cache)
    }

    pub fn seal_kv_cache(&mut self, cache: &KvCacheId) -> Result<(), KvCacheError> {
        self.kv_caches.seal(cache)
    }

    pub fn evict_kv_cache(&mut self, cache: &KvCacheId) -> Result<(), KvCacheError> {
        self.release_kv_cache_memory(cache)?;
        let result = self.kv_caches.evict(cache);
        if result.is_ok() {
            self.prefix_caches
                .mark_backing_kv_cache_state(cache, KvCacheLifecycleState::Evicted);
            self.sync_kv_quota(cache)?;
        }
        result
    }

    pub fn release_kv_cache(&mut self, cache: &KvCacheId) -> Result<(), KvCacheError> {
        self.release_kv_cache_memory(cache)?;
        let result = self.kv_caches.release(cache);
        if result.is_ok() {
            self.prefix_caches
                .mark_backing_kv_cache_state(cache, KvCacheLifecycleState::Released);
            self.sync_kv_quota(cache)?;
        }
        result
    }

    /// The Model Instance whose quota a cache's pages are charged to: the
    /// owner of a cache bound to a Model Instance, while the quota is enabled.
    fn kv_quota_owner(&self, cache: &KvCacheId) -> Option<ModelInstanceId> {
        self.model_instances.memory_quota()?;
        match &self.kv_caches.cache(cache).ok()?.compatibility.model {
            GenerationModelReference::ModelInstance(instance) => Some(instance.clone()),
            _ => None,
        }
    }

    /// Refuses a commit of `tokens` that would push the owning Model
    /// Instance's quota past its limit. Checked before the commit, so a
    /// refusal changes nothing.
    fn admit_kv_commit(&self, cache: &KvCacheId, tokens: u32) -> Result<(), KvCacheError> {
        let Some(owner) = self.kv_quota_owner(cache) else {
            return Ok(());
        };
        let bytes = self.kv_caches.pool_charge_after_commit(cache, tokens)?;
        self.model_instances
            .memory_quota()
            .ok_or(KvCacheError::CacheInternal)?
            .can_set_charge(&owner, &ModelCharge::KvCache(cache.clone()), bytes)
            .map_err(|_| KvCacheError::CacheMemoryPressure)
    }

    /// Sets the quota charge of `cache` to the pages it now holds. Called
    /// after every change to a cache's pages, so each cache is charged once,
    /// at its current size. A cache whose owner has already unloaded has no
    /// account left to charge, and nothing is charged for it.
    pub(super) fn sync_kv_quota(&mut self, cache: &KvCacheId) -> Result<(), KvCacheError> {
        let Some(owner) = self.kv_quota_owner(cache) else {
            return Ok(());
        };
        let bytes = self.kv_caches.pool_charge_bytes(cache)?;
        let Some(ledger) = self.model_instances.memory_quota_mut() else {
            return Ok(());
        };
        if !ledger.is_registered(&owner) {
            return Ok(());
        }
        ledger
            .set_charge(&owner, ModelCharge::KvCache(cache.clone()), bytes)
            .map_err(|_| KvCacheError::CacheMemoryPressure)
    }

    fn release_kv_cache_memory(&mut self, cache: &KvCacheId) -> Result<(), KvCacheError> {
        if let Some(allocation) = self.kv_cache(cache)?.residency.memory_allocation {
            // Already released (possibly so long ago that it has left the
            // MemoryManager's bounded retired history): skip this allocation,
            // but still release any live per-layer allocations below.
            if self.memory.is_live_allocation(allocation) {
                self.memory
                    .release(allocation)
                    .map_err(|_| KvCacheError::CacheReleased)?;
            }
        }
        // Release every layer's committed K/V tensor resource allocation
        // (task 7.1/7.4 cleanup) -- these are separate, per-layer
        // allocations created as decode commits replace earlier ones, not
        // covered by the single coarse `residency.memory_allocation` above.
        let layer_allocations: Vec<MemoryAllocationId> = self
            .kv_cache(cache)?
            .layer_resources
            .values()
            .flat_map(|binding| [binding.k_allocation, binding.v_allocation])
            .collect();
        // And every recurrent state slot's, committed or pending.
        let cache_entry = self.kv_cache(cache)?;
        let layer_allocations: Vec<MemoryAllocationId> = layer_allocations
            .into_iter()
            .chain(
                cache_entry
                    .recurrent_resources
                    .values()
                    .chain(cache_entry.pending_recurrent_resources.values())
                    .map(|binding| binding.allocation),
            )
            .collect();
        for allocation in layer_allocations {
            let _ = self.memory.release(allocation);
        }
        Ok(())
    }

    pub(super) fn releasable_session_kv_cache_ids(
        &self,
        session: &InferenceSessionId,
    ) -> Vec<KvCacheId> {
        self.kv_caches
            .caches()
            .filter(|cache| cache.session.as_ref() == Some(session))
            .filter(|cache| {
                matches!(
                    cache.policy.retention,
                    KvCacheRetentionPolicy::ReleaseOnOperationEnd
                        | KvCacheRetentionPolicy::ReleaseOnSessionClose
                )
            })
            .map(|cache| cache.id.clone())
            .collect()
    }
}
