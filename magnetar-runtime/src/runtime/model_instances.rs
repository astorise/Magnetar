//! Model Instance lifecycle, usage, memory quota and adapter slots on the Runtime.

use super::*;

impl Runtime {
    pub fn create_model_instance(
        &mut self,
        loaded: &LoadedModelContext,
        architecture: ModelArchitectureImplementation,
        affinity: ResourceAffinity,
    ) -> Result<ModelInstanceId, ModelInstanceError> {
        if architecture.architecture != loaded.plan().architecture {
            return Err(ModelInstanceError::ArchitectureMismatch {
                expected: loaded.plan().architecture.clone(),
                actual: architecture.architecture.clone(),
            });
        }
        if let Some(expected_provider) = loaded.plan().provider_binding.as_ref()
            && affinity.provider() != Some(expected_provider)
        {
            return Err(ModelInstanceError::AffinityMismatch {
                reason: format!(
                    "affinity provider disagrees with the loading phase's resolved provider binding '{expected_provider:?}'"
                ),
            });
        }
        if let Some(expected_device) = loaded.plan().device_binding.as_ref()
            && affinity.device() != Some(expected_device)
        {
            return Err(ModelInstanceError::AffinityMismatch {
                reason: format!(
                    "affinity device disagrees with the loading phase's resolved device binding '{expected_device:?}'"
                ),
            });
        }
        let definition =
            ModelInstanceDefinition::from_loaded_context(loaded, architecture, affinity);
        // With the quota enabled, the instance's residency must also fit the
        // MemoryManager right now. The ledger check happens inside
        // `create`, so a refusal from either leaves no instance behind.
        // The load's reservation, while it is still live in this MemoryManager,
        // already holds `covered` bytes of the model, so only the residency
        // beyond it needs admission: a budget that fits the model once admits
        // it, and a second model-sized allocation is not required. A snapshot
        // whose reservation was already released (by an earlier instance
        // creation from the same context) covers nothing.
        self.refresh_reported_pinned_bytes();
        let covered = loaded
            .allocation
            .as_ref()
            .filter(|allocation| self.memory.is_live_allocation(allocation.id))
            .map_or(0, |allocation| allocation.request.size_bytes);
        let uncovered = definition.usage.residency_bytes.saturating_sub(covered);
        if self.model_instances.memory_quota().is_some() && uncovered > 0 {
            let (placement, owner) = match &loaded.allocation {
                Some(allocation) => (
                    allocation.request.placement.clone(),
                    allocation.request.owner.clone(),
                ),
                None => (
                    MemoryPlacement::HostOrdinary,
                    MemoryAllocationOwner::Runtime,
                ),
            };
            let request = MemoryAllocationRequest::new(
                MemoryAllocationClass::ModelArtifact,
                uncovered,
                placement,
                owner,
            );
            if !self.memory.feasibility(&request).feasible {
                return Err(ModelInstanceError::ModelInstanceMemoryPressure);
            }
        }
        let instance = self.model_instances.create(definition)?;
        // `loaded.allocation` is the whole-artifact-level Memory Manager
        // reservation `ModelLoadingCoordinator::load` admitted, proving
        // residency was feasible before this instance existed --
        // `ModelInstances::create` deliberately resets every newly created
        // instance's `resource_bindings` to empty regardless of what
        // `definition` carried (a security fix against cross-instance
        // resource aliasing -- see its own doc comment), so this
        // allocation is never transferred into the instance's own
        // tracking and `unload_model_instance` (which only releases what
        // an instance's `resource_bindings.memory_allocations` names)
        // would otherwise never release it. Its bookkeeping purpose is
        // already fully superseded the moment a real instance exists:
        // `from_loaded_context` copies `plan.expected_resident_bytes`
        // into the instance's own `usage.residency_bytes`, and the actual
        // per-tensor allocations `WeightMaterializationTransaction`
        // admits later are the ones with real per-tensor granularity.
        // Releasing it here, not leaving it to outlive every instance
        // built from this load, closes a real, previously-unverified gap
        // found by `implement-production-qwen-model-loading` task 12.6's
        // allocation-count-before/after-unload check.
        if let Some(allocation) = &loaded.allocation {
            let _ = self.memory.release(allocation.id);
        }
        Ok(instance)
    }

    pub fn model_instance(
        &self,
        instance: &ModelInstanceId,
    ) -> Result<&ModelInstance, ModelInstanceError> {
        self.model_instances.instance(instance)
    }

    pub fn model_instance_status(
        &self,
        instance: &ModelInstanceId,
    ) -> Result<ModelInstanceStatus, ModelInstanceError> {
        Ok(self.model_instance(instance)?.status())
    }

    pub fn model_instance_generation_reference(
        &self,
        instance: &ModelInstanceId,
    ) -> Result<GenerationModelReference, ModelInstanceError> {
        self.model_instances.generation_reference(instance)
    }

    pub fn acquire_model_instance_usage(
        &mut self,
        instance: &ModelInstanceId,
        now_millis: u64,
    ) -> Result<(), ModelInstanceError> {
        self.model_instances.acquire_usage(instance, now_millis)
    }

    pub fn release_model_instance_usage(
        &mut self,
        instance: &ModelInstanceId,
    ) -> Result<(), ModelInstanceError> {
        self.model_instances.release_usage(instance)
    }

    /// Grows a Model Instance's quota by `bytes` out of the unreserved budget.
    /// The quota is sized to the instance's residency when it is created, and
    /// KV pages and adapters charge against the same quota, so an instance that
    /// will hold caches or adapters reserves headroom for them here.
    pub fn reserve_model_memory_quota(
        &mut self,
        instance: &ModelInstanceId,
        bytes: u64,
    ) -> Result<(), crate::model_instance_quota::ModelInstanceQuotaError> {
        self.model_instances.reserve_model_quota(instance, bytes)
    }

    /// Enables per-model memory quotas under a shared `budget_bytes`. Off by
    /// default. Must be called before the first Model Instance is created.
    pub fn enable_model_memory_quota(
        &mut self,
        budget_bytes: u64,
    ) -> Result<(), crate::model_instance_quota::ModelInstanceQuotaError> {
        self.model_instances.enable_memory_quota(budget_bytes)
    }

    /// The per-model quota ledger, when enabled.
    pub fn model_memory_quota(
        &self,
    ) -> Option<&crate::model_instance_quota::ModelInstanceQuotaLedger> {
        self.model_instances.memory_quota()
    }

    /// Enables a bounded adapter slot pool for a Model Instance.
    pub fn enable_model_adapter_slots(
        &mut self,
        instance: &ModelInstanceId,
        base: crate::adapter::AdapterBaseModelCompatibility,
        config: crate::adapter_slots::AdapterSlotPoolConfig,
    ) -> Result<(), crate::adapter_slots::AdapterSlotError> {
        self.model_instances
            .enable_adapter_slots(instance, base, config)
    }

    /// Attaches an adapter on a Model Instance's pool for `session`.
    pub fn attach_model_adapter(
        &mut self,
        instance: &ModelInstanceId,
        artifact: &crate::adapter::AdapterArtifact,
        estimated_bytes: u64,
        session: &InferenceSessionId,
    ) -> Result<crate::adapter_slots::AdapterSlotLease, crate::adapter_slots::AdapterSlotError>
    {
        self.model_instances
            .attach_adapter(instance, artifact, estimated_bytes, session)
    }

    /// Releases an adapter lease on a Model Instance's pool.
    pub fn release_model_adapter_lease(
        &mut self,
        instance: &ModelInstanceId,
        lease: crate::adapter_slots::AdapterLeaseId,
    ) -> Result<(), crate::adapter_slots::AdapterSlotError> {
        self.model_instances.release_adapter_lease(instance, lease)
    }

    /// Retires an idle adapter from a Model Instance's pool. The returned
    /// invalidation names the adapter set whose dependent caches must go.
    pub fn retire_model_adapter(
        &mut self,
        instance: &ModelInstanceId,
        adapter: &crate::adapter::AdapterArtifactId,
    ) -> Result<crate::adapter_slots::AdapterSetInvalidation, crate::adapter_slots::AdapterSlotError>
    {
        self.model_instances.retire_adapter(instance, adapter)
    }

    /// A Model Instance's adapter slot pool, when enabled.
    pub fn model_adapter_slots(
        &self,
        instance: &ModelInstanceId,
    ) -> Option<&crate::adapter_slots::AdapterSlotPool> {
        self.model_instances.adapter_slots(instance)
    }

    pub fn unload_model_instance(
        &mut self,
        instance: &ModelInstanceId,
        policy: ModelInstanceUnloadPolicy,
    ) -> Result<ModelInstanceUnloadReport, ModelInstanceError> {
        self.model_instance(instance)?;
        let cache_ids = self
            .kv_caches
            .caches()
            .filter(|cache| {
                cache.compatibility.model
                    == GenerationModelReference::ModelInstance(instance.clone())
            })
            .filter(|cache| cache.lifecycle != KvCacheLifecycleState::Released)
            .map(|cache| cache.id.clone())
            .collect::<Vec<_>>();
        let report = self.model_instances.unload(instance, policy)?;
        for cache in &cache_ids {
            self.release_kv_cache(cache).map_err(|error| {
                ModelInstanceError::InternalModelInstance {
                    reason: format!("failed to release model instance KV cache memory: {error}"),
                }
            })?;
        }
        // Release the Provider-owned weight Tensor Resources themselves,
        // not only their Memory Manager allocation accounting below --
        // otherwise Provider storage accumulates orphaned weight tensors
        // across every load/unload cycle even though the Memory Manager
        // ledger looks clean (`transactional-weight-materialization`).
        // Resolved generically from each resource's own recorded Tensor
        // Residency (its Provider affinity, set when it was materialized),
        // not a hardcoded Provider name -- this file is generic Core and
        // SHALL NOT know about any specific model family's Provider choice.
        for resource_id in &report.released_weight_resources {
            if let Some(provider_binding) = self
                .memory
                .tensor_residency(resource_id)
                .and_then(|residency| residency.affinity.provider())
                && let Some(executor) = self
                    .providers
                    .provider(provider_binding.as_str())
                    .and_then(|provider| provider.execution_api())
            {
                executor.release_tensor(resource_id).map_err(|error| {
                    ModelInstanceError::InternalModelInstance {
                        reason: format!(
                            "failed to release Provider-owned weight resource '{resource_id}': {error}"
                        ),
                    }
                })?;
            }
            // Remove the residency record itself, now that its Provider
            // tensor is gone -- read only after the Provider lookup above,
            // which needs it to resolve the owning Provider; otherwise
            // `tensor_residency()` would keep reporting this resource as
            // resident indefinitely across every load/unload cycle
            // (Correctif: `invalidate-tensor-residency-on-release`).
            self.memory.remove_tensor_residency(resource_id);
        }
        // Release this instance's own MemoryManager allocations (weight/
        // constant tensor resources and any other Runtime-owned allocation
        // bound to it) now that unload has moved them into
        // `released_memory_allocations` -- unloading an instance frees the
        // resources it owns, not just its KV caches.
        for allocation in &report.released_memory_allocations {
            let _ = self.memory.release(*allocation);
        }
        // Clear this instance's materialization evidence: its weight
        // bindings are gone (or about to be replaced by a future load), so
        // stale evidence must not outlive them (`bind-model-loading-
        // evidence-to-validated-artifact`).
        self.model_instances
            .clear_materialization_evidence(instance);
        Ok(report)
    }
}
