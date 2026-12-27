//! Compute memory planning and memory validation on the Runtime.

use super::*;
use crate::memory::{
    MemoryAllocationId, MemoryAllocationOwner, MemoryError, MemoryPlacement, MemoryPressureLevel,
};
use crate::production_model_ingestion::ProductionArtifactPayloadSource;
use crate::weight_residency::{
    ClassQuotas, ConsumerAffinity, EvictOutcome, PlacementOutlook, RangeAuthorization,
    ResidencyError, ResidencyTier, ShardLease, WeightResidencyOptions, WeightResidencyPlan,
    WeightResidencyPlanner, WeightShardId,
};
use crate::weight_streaming::{ArtifactManifest, StreamBudget};
use crate::weight_streaming_async::{
    AsyncLayerRange, AsyncStreamError, AsyncStreamRun, AsyncStreamSchedule, derive_stream_support,
    plan_async_stream,
};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Opt-in weight residency for one Runtime. Without one, the Runtime keeps
/// no residency state and changes nothing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightResidencyRuntimeConfig {
    options: WeightResidencyOptions,
    quotas: ClassQuotas,
    tier_capacity: Vec<(ResidencyTier, u64)>,
    vram_provider: Option<ProviderBinding>,
}

impl WeightResidencyRuntimeConfig {
    pub fn new(
        options: WeightResidencyOptions,
        quotas: ClassQuotas,
        tier_capacity: impl IntoIterator<Item = (ResidencyTier, u64)>,
    ) -> Self {
        Self {
            options,
            quotas,
            tier_capacity: tier_capacity.into_iter().collect(),
            vram_provider: None,
        }
    }

    /// Provider that owns the VRAM replicas. Required when VRAM is a tier.
    pub fn with_vram_provider(mut self, provider: ProviderBinding) -> Self {
        self.vram_provider = Some(provider);
        self
    }
}

/// Residency planner bound to the Runtime's MemoryManager. Every RAM and VRAM
/// replica holds exactly one live MemoryManager allocation of the same size;
/// SSD replicas are artifact storage and hold none.
pub(super) struct WeightResidencyBinding {
    planner: WeightResidencyPlanner,
    allocations: BTreeMap<(WeightShardId, ResidencyTier), MemoryAllocationId>,
    vram_provider: Option<ProviderBinding>,
}

impl WeightResidencyBinding {
    /// Bytes of runtime-backed replicas that deferred evictions will release.
    fn recyclable_runtime_bytes(&self) -> u64 {
        self.planner
            .recyclable_bytes(Some(ResidencyTier::Ram))
            .saturating_add(self.planner.recyclable_bytes(Some(ResidencyTier::Vram)))
    }
}

/// Why a residency operation on the Runtime was refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightPlacementRefusal {
    /// The Runtime has no weight residency configured.
    Disabled,
    /// No recycling in flight can free enough bytes. Retrying will not help
    /// until the caller frees memory or lowers the request.
    Exhausted(WeightExhaustion),
    /// The request fits once deferred evictions release their bytes. Retry
    /// after the consumers holding the leases finish.
    AwaitingRecycle {
        requested: u64,
        shortfall: u64,
        recyclable: u64,
    },
    /// The tensor's byte size cannot be determined from its descriptor.
    UnknownSize(String),
    /// Residency rule refused the operation (pinned, unknown shard, ...).
    Planner(ResidencyError),
    /// MemoryManager refused the allocation for a reason other than the
    /// runtime limit or pressure.
    RuntimeAllocation(MemoryError),
}

/// Which limit an exhausted placement hit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightExhaustion {
    /// The weights class quota or the total residency budget.
    Budget(crate::weight_residency::BudgetRefusal),
    /// The physical tier capacity.
    Tier(crate::weight_residency::TierRefusal),
    /// The Runtime's MemoryManager limit, shared with every other allocation.
    RuntimeMemory {
        requested: u64,
        used: u64,
        limit: u64,
    },
    /// The Runtime memory pressure is saturated.
    RuntimePressure,
}

/// Consumer reachability derived from a ResourceAffinity. Host tiers are
/// always reachable; VRAM needs a Provider or Device binding on the consumer.
pub fn consumer_affinity_for(affinity: &ResourceAffinity) -> ConsumerAffinity {
    let mut reachable = BTreeSet::from([ResidencyTier::Ssd, ResidencyTier::Ram]);
    if affinity.provider().is_some() || affinity.device().is_some() {
        reachable.insert(ResidencyTier::Vram);
    }
    ConsumerAffinity { reachable }
}

impl Runtime {
    /// Turns weight residency on for this Runtime. Refused when already on, when
    /// the options are disabled, or when a host-backed tier is larger than the
    /// Runtime memory limit, since those replicas are charged to that limit.
    pub fn enable_weight_residency(
        &mut self,
        config: WeightResidencyRuntimeConfig,
    ) -> Result<(), ResidencyError> {
        if self.weight_residency.is_some() {
            return Err(ResidencyError::AlreadyEnabled);
        }
        if !config.options.is_enabled() {
            return Err(ResidencyError::Disabled);
        }
        if let Some(limit) = self.memory.config().max_runtime_bytes {
            for (tier, capacity) in &config.tier_capacity {
                if *tier != ResidencyTier::Ssd && *capacity > limit {
                    return Err(ResidencyError::InvalidQuota(
                        "runtime-backed tier capacity exceeds the runtime memory limit",
                    ));
                }
            }
        }
        let planner =
            WeightResidencyPlanner::new(config.options, config.quotas, config.tier_capacity);
        self.weight_residency = Some(WeightResidencyBinding {
            planner,
            allocations: BTreeMap::new(),
            vram_provider: config.vram_provider,
        });
        Ok(())
    }

    /// Read-only view of the planner; `None` when residency is off.
    pub fn weight_residency(&self) -> Option<&WeightResidencyPlanner> {
        self.weight_residency
            .as_ref()
            .map(|binding| &binding.planner)
    }

    /// Plans an asynchronous bounded weight stream against the named Provider
    /// (`operate-budgeted-weight-residency` D04 task 4.1).
    ///
    /// Support is derived from the Provider's own [`ProviderMetadata`] data
    /// movement declaration -- an `Upload` movement supporting f32, contiguous
    /// layouts, raw-byte host encoding and host staging -- never from a
    /// caller-supplied flag, and any gap is refused by name before any read.
    /// Each layer carries the exact payload identity and declared
    /// offset/length a real [`ProductionArtifactPayloadSource`] looks up; the
    /// ranges themselves are validated against the authorized manifest and
    /// [`RangeAuthorization`] exactly like the simulated planner in
    /// [`crate::weight_streaming`].
    pub fn plan_provider_weight_stream(
        &self,
        provider: &str,
        manifest: &ArtifactManifest,
        authorization: &RangeAuthorization,
        budget: StreamBudget,
        layers: &[AsyncLayerRange],
    ) -> Result<AsyncStreamSchedule, AsyncStreamError> {
        let metadata = self
            .providers
            .provider(provider)
            .map(Provider::metadata)
            .ok_or_else(|| AsyncStreamError::UnknownProvider {
                provider: provider.to_string(),
            })?;
        let support = derive_stream_support(&metadata)?;
        plan_async_stream(&support, manifest, authorization, budget, layers)
    }

    /// Begins executing a planned stream on this Runtime: real MemoryManager
    /// host-staging (`TransferStaging`) and device (`ModelArtifact`) allocations,
    /// real worker-thread prefetch overlap, and explicit host-to-device movement
    /// through the Provider's own [`ProviderExecutionApi`] storage
    /// (write / read-back / release).
    ///
    /// `source` is not checked against the schedule's manifest: the
    /// [`ProductionArtifactPayloadSource`] trait exposes no identity to compare.
    /// The bytes read are checked for length and SHA-256 against each layer's
    /// digest, which the caller declares (the planner only requires that one is
    /// present), so binding the stream to the manifest rests on the caller
    /// supplying the source and digests for that artifact. Support is re-derived
    /// from the live Provider metadata before any read, so a schedule cannot
    /// outlive the support it was planned against, and the execution API must
    /// explicitly declare
    /// [`ProviderExecutionApi::supports_host_tensor_weight_streaming`]: a
    /// Provider that has not opted in is refused here, before any read, because
    /// its default write is a no-op that reports success. The returned run
    /// borrows this Runtime's MemoryManager until it finishes, is cancelled or
    /// is dropped (dropping a running run aborts it safely).
    pub fn begin_provider_weight_stream(
        &mut self,
        schedule: AsyncStreamSchedule,
        source: Arc<dyn ProductionArtifactPayloadSource>,
    ) -> Result<AsyncStreamRun<'_>, AsyncStreamError> {
        let provider_name = schedule.provider().to_string();
        let provider = self.providers.provider(&provider_name).ok_or_else(|| {
            AsyncStreamError::UnknownProvider {
                provider: provider_name.clone(),
            }
        })?;
        derive_stream_support(&provider.metadata())?;
        let execution =
            provider
                .execution_api()
                .ok_or_else(|| AsyncStreamError::NoExecutionApi {
                    provider: provider_name.clone(),
                })?;
        if !execution.supports_host_tensor_weight_streaming() {
            return Err(AsyncStreamError::ExecutionUnsupported {
                provider: provider_name.clone(),
            });
        }
        AsyncStreamRun::new(&mut self.memory, execution, schedule, source)
    }

    /// Registers a weight shard. Its size is the descriptor's byte size, so the
    /// element type and layout decide the reservation; an undeterminable size is refused.
    pub fn register_weight_shard(
        &mut self,
        shard: WeightShardId,
        descriptor: &TensorDescriptor,
    ) -> Result<(), WeightPlacementRefusal> {
        let bytes = descriptor
            .byte_size()
            .map_err(|error| WeightPlacementRefusal::UnknownSize(error.to_string()))?;
        let binding = self
            .weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        binding
            .planner
            .register_shard(shard, bytes)
            .map_err(WeightPlacementRefusal::Planner)
    }

    /// Places a replica of `shard` on `tier`. RAM and VRAM replicas are admitted
    /// by the MemoryManager like any other allocation; the planner then books
    /// the same bytes. A refusal changes nothing.
    pub fn place_weight_replica(
        &mut self,
        shard: WeightShardId,
        tier: ResidencyTier,
    ) -> Result<(), WeightPlacementRefusal> {
        let allocation = self.admit_weight_replica(shard, tier)?;
        let Runtime {
            memory,
            weight_residency,
            ..
        } = self;
        let binding = weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        match binding.planner.place(shard, tier) {
            Ok(()) => {
                if let Some(id) = allocation {
                    binding.allocations.insert((shard, tier), id);
                }
                Ok(())
            }
            Err(error) => {
                if let Some(id) = allocation {
                    let _ = memory.release(id);
                }
                Err(WeightPlacementRefusal::Planner(error))
            }
        }
    }

    /// Requests eviction of every replica of `shard`. A pinned shard is
    /// refused; a shard with active leases or loads is deferred. MemoryManager
    /// bytes are released only once the planner has evicted the replicas.
    pub fn request_weight_eviction(
        &mut self,
        shard: WeightShardId,
    ) -> Result<EvictOutcome, WeightPlacementRefusal> {
        let binding = self
            .weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        let outcome = binding
            .planner
            .request_evict(shard)
            .map_err(WeightPlacementRefusal::Planner)?;
        self.reconcile_weight_replicas()?;
        Ok(outcome)
    }

    /// Leases `shard` for a consumer described by its ResourceAffinity. The
    /// lease keeps the shard's replicas until it is released.
    pub fn lease_weight_shard(
        &mut self,
        shard: WeightShardId,
        consumer: &ResourceAffinity,
    ) -> Result<ShardLease, WeightPlacementRefusal> {
        let binding = self
            .weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        binding
            .planner
            .lease_shard(shard, &consumer_affinity_for(consumer))
            .map_err(WeightPlacementRefusal::Planner)
    }

    /// Releases a lease. A deferred eviction that this completes runs now, and
    /// its MemoryManager bytes are released with it.
    pub fn release_weight_lease(
        &mut self,
        lease: ShardLease,
    ) -> Result<Option<EvictOutcome>, WeightPlacementRefusal> {
        let binding = self
            .weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        let outcome = binding
            .planner
            .release_shard(lease)
            .map_err(WeightPlacementRefusal::Planner)?;
        self.reconcile_weight_replicas()?;
        Ok(outcome)
    }

    /// Snapshot of the current residency decisions.
    pub fn weight_residency_plan(&mut self) -> Result<WeightResidencyPlan, WeightPlacementRefusal> {
        let binding = self
            .weight_residency
            .as_mut()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        binding
            .planner
            .plan()
            .map_err(WeightPlacementRefusal::Planner)
    }

    /// Checks that `plan` is current and that every replica is accounted and reachable.
    pub fn validate_weight_plan(
        &self,
        plan: &WeightResidencyPlan,
        consumer: &ConsumerAffinity,
    ) -> Result<(), WeightPlacementRefusal> {
        let binding = self
            .weight_residency
            .as_ref()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        binding
            .planner
            .validate_plan(plan, consumer)
            .map_err(WeightPlacementRefusal::Planner)
    }

    /// Admits a replica's runtime bytes. Returns the allocation to keep for
    /// RAM and VRAM, or `None` for SSD. Nothing is allocated on refusal.
    fn admit_weight_replica(
        &mut self,
        shard: WeightShardId,
        tier: ResidencyTier,
    ) -> Result<Option<MemoryAllocationId>, WeightPlacementRefusal> {
        let Runtime {
            memory,
            weight_residency,
            ..
        } = self;
        let binding = weight_residency
            .as_ref()
            .ok_or(WeightPlacementRefusal::Disabled)?;
        let bytes = binding
            .planner
            .shard_bytes(shard)
            .ok_or(WeightPlacementRefusal::Planner(
                ResidencyError::UnknownShard(shard),
            ))?;
        match binding
            .planner
            .placement_outlook(shard, tier)
            .map_err(WeightPlacementRefusal::Planner)?
        {
            PlacementOutlook::Fits => {}
            PlacementOutlook::AwaitingRecycle {
                requested,
                shortfall,
                recyclable,
            } => {
                return Err(WeightPlacementRefusal::AwaitingRecycle {
                    requested,
                    shortfall,
                    recyclable,
                });
            }
            PlacementOutlook::Exhausted(ResidencyError::Budget(refusal)) => {
                return Err(WeightPlacementRefusal::Exhausted(WeightExhaustion::Budget(
                    refusal,
                )));
            }
            PlacementOutlook::Exhausted(ResidencyError::Tier(refusal)) => {
                return Err(WeightPlacementRefusal::Exhausted(WeightExhaustion::Tier(
                    refusal,
                )));
            }
            PlacementOutlook::Exhausted(other) => {
                return Err(WeightPlacementRefusal::Planner(other));
            }
        }
        let placement = match tier {
            ResidencyTier::Ssd => return Ok(None),
            ResidencyTier::Ram => MemoryPlacement::HostOrdinary,
            ResidencyTier::Vram => {
                let provider =
                    binding
                        .vram_provider
                        .clone()
                        .ok_or(WeightPlacementRefusal::Planner(
                            ResidencyError::Unsupported {
                                operation: "vram placement without a provider binding",
                            },
                        ))?;
                MemoryPlacement::ProviderOwnedOpaque(provider)
            }
        };
        let owner = match &binding.vram_provider {
            Some(provider) if tier == ResidencyTier::Vram => {
                MemoryAllocationOwner::Provider(provider.clone())
            }
            _ => MemoryAllocationOwner::Runtime,
        };
        let affinity = match tier {
            ResidencyTier::Vram => ResourceAffinity::new(FallbackClass::ProviderPinned)
                .with_provider(binding.vram_provider.clone().ok_or(
                    WeightPlacementRefusal::Planner(ResidencyError::Unsupported {
                        operation: "vram placement without a provider binding",
                    }),
                )?),
            _ => ResourceAffinity::new(FallbackClass::Transparent),
        };
        let recyclable = binding.recyclable_runtime_bytes();
        let request = MemoryAllocationRequest::new(
            MemoryAllocationClass::ModelArtifact,
            bytes,
            placement,
            owner,
        )
        .with_affinity(affinity);
        let snapshot = memory.pressure_snapshot();
        let used = snapshot.used_bytes;
        match memory.allocate(request) {
            Ok(allocation) => Ok(Some(allocation.id)),
            Err(error) => {
                let Some(limit) = snapshot.limit_bytes else {
                    return Err(WeightPlacementRefusal::RuntimeAllocation(error));
                };
                if bytes > limit {
                    return Err(WeightPlacementRefusal::Exhausted(
                        WeightExhaustion::RuntimeMemory {
                            requested: bytes,
                            used,
                            limit,
                        },
                    ));
                }
                let shortfall = used.saturating_add(bytes).saturating_sub(limit);
                if shortfall > 0 {
                    return Err(if recyclable >= shortfall {
                        WeightPlacementRefusal::AwaitingRecycle {
                            requested: bytes,
                            shortfall,
                            recyclable,
                        }
                    } else {
                        WeightPlacementRefusal::Exhausted(WeightExhaustion::RuntimeMemory {
                            requested: bytes,
                            used,
                            limit,
                        })
                    });
                }
                if snapshot.runtime == MemoryPressureLevel::Saturated {
                    return Err(WeightPlacementRefusal::Exhausted(
                        WeightExhaustion::RuntimePressure,
                    ));
                }
                Err(WeightPlacementRefusal::RuntimeAllocation(error))
            }
        }
    }

    /// Releases the MemoryManager allocation of every RAM or VRAM replica the
    /// planner no longer holds. Runs after each planner mutation.
    fn reconcile_weight_replicas(&mut self) -> Result<(), WeightPlacementRefusal> {
        let Runtime {
            memory,
            weight_residency,
            ..
        } = self;
        let Some(binding) = weight_residency.as_mut() else {
            return Ok(());
        };
        let live: BTreeSet<(WeightShardId, ResidencyTier)> = binding
            .planner
            .replicas()
            .into_iter()
            .map(|(shard, tier, _)| (shard, tier))
            .collect();
        let gone: Vec<(WeightShardId, ResidencyTier)> = binding
            .allocations
            .keys()
            .filter(|key| !live.contains(key))
            .copied()
            .collect();
        for key in gone {
            if let Some(id) = binding.allocations.remove(&key) {
                memory
                    .release(id)
                    .map_err(WeightPlacementRefusal::RuntimeAllocation)?;
            }
        }
        Ok(())
    }

    pub fn memory_admission_for_plan(
        &self,
        plan: &MemoryPlan,
        queue_allowed: bool,
    ) -> MemoryAdmissionDecision {
        let request = MemoryAllocationRequest::new(
            MemoryAllocationClass::TemporaryWorkspace,
            plan.pressure.estimated_peak_bytes,
            MemoryPlacement::ProviderOwnedOpaque(plan.provider.clone()),
            MemoryAllocationOwner::Provider(plan.provider.clone()),
        )
        .with_affinity(plan.output_affinity.clone());
        self.memory.admit(MemoryAdmissionRequest {
            allocation: request,
            pressure: self.memory.pressure_snapshot(),
            queue_allowed,
        })
    }

    pub fn plan_compute_data_movement_memory(
        &self,
        provider: &str,
        movements: &[ComputeDataMovementDescriptor],
    ) -> Result<MemoryPlan, MemoryPlanningError> {
        let metadata = self
            .providers
            .provider(provider)
            .map(Provider::metadata)
            .ok_or_else(|| MemoryPlanningError::MemoryPlanningFailed {
                reason: format!("provider '{provider}' is unavailable"),
                report: MemoryPressureReport::default(),
            })?;
        let provider_binding = ProviderBinding::new(&metadata.name);
        let mut plan = MemoryPlan::new(provider_binding.clone(), None, self.context.id);
        let advertisement = effective_compute_advertisement(&metadata);

        for (index, movement) in movements.iter().enumerate() {
            let support = advertisement
                .data_movement
                .get(&movement.kind)
                .ok_or_else(|| MemoryPlanningError::TransferRequired {
                    reason: format!("provider does not advertise '{}'", movement.kind.id()),
                    report: plan.pressure.clone(),
                })?;
            let host_staging_permitted = movement.host_staging == HostStagingPolicy::Permit;
            if host_staging_permitted && !support.allow_host_staging {
                return Err(MemoryPlanningError::TransferRequired {
                    reason: "host staging must be permitted by the component and advertised".into(),
                    report: plan.pressure.clone(),
                });
            }
            let output_bytes = memory_bytes(&movement.output, &plan.pressure)?;
            let staging = self
                .memory
                .staging_feasibility(movement.host_staging, output_bytes);
            if host_staging_permitted && !staging.feasible {
                return Err(MemoryPlanningError::TransferRequired {
                    reason: staging.reason,
                    report: plan.pressure.clone(),
                });
            }
            let mut affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
                .with_provider(provider_binding.clone())
                .with_capability(CapabilityBinding::new(
                    CapabilityId::new(COMPUTE_CAPABILITY_ID),
                    COMPUTE_CAPABILITY_VERSION,
                ))
                .with_execution_context(self.context.id);
            if movement.placement == ComputePlacementIntent::PreserveSourceAffinity
                && let Some(source) = movement.source.tensor()
                && let Some(device) = source.affinity.device()
            {
                affinity = affinity.with_device(device.clone());
            }
            let requirement_id = format!("movement:{index}:{}", movement.kind.id());
            let region = match movement.kind {
                ComputeDataMovementKind::Materialize => MemoryRegionKind::Materialization,
                ComputeDataMovementKind::Transfer => MemoryRegionKind::Transfer,
                ComputeDataMovementKind::Upload
                | ComputeDataMovementKind::Download
                | ComputeDataMovementKind::Copy
                | ComputeDataMovementKind::DTypeConversion
                | ComputeDataMovementKind::PlacementConversion => MemoryRegionKind::Transfer,
            };
            plan.add_requirement(MemoryRequirement::new(
                requirement_id.clone(),
                region,
                output_bytes,
                affinity.clone(),
            ))?;
            plan.decisions.push(match movement.kind {
                ComputeDataMovementKind::Materialize => {
                    plan.pressure.materialization_cost_bytes = plan
                        .pressure
                        .materialization_cost_bytes
                        .checked_add(output_bytes)
                        .ok_or_else(|| MemoryPlanningError::SizeOverflow {
                            reason: "materialization memory cost overflows u64".into(),
                            report: plan.pressure.clone(),
                        })?;
                    MemoryPlanningDecision::RequireMaterialization {
                        requirement: requirement_id.clone(),
                    }
                }
                _ if host_staging_permitted => {
                    plan.pressure.transfer_buffer_cost_bytes = plan
                        .pressure
                        .transfer_buffer_cost_bytes
                        .checked_add(output_bytes)
                        .ok_or_else(|| MemoryPlanningError::SizeOverflow {
                            reason: "transfer memory cost overflows u64".into(),
                            report: plan.pressure.clone(),
                        })?;
                    MemoryPlanningDecision::AccountHostStaging {
                        requirement: requirement_id.clone(),
                    }
                }
                _ => MemoryPlanningDecision::RequireTransfer {
                    requirement: requirement_id.clone(),
                },
            });
            plan.tensor_lifetimes.push(TensorLifetime {
                id: requirement_id,
                first_step: index,
                last_step: index,
                byte_size: output_bytes,
                affinity,
            });
        }
        self.validate_memory_plan(&metadata, &mut plan)?;
        Ok(plan)
    }

    pub fn plan_compute_graph_memory(
        &self,
        provider: &str,
        graph: &ComputeGraph,
    ) -> Result<MemoryPlan, MemoryPlanningError> {
        let metadata = self
            .providers
            .provider(provider)
            .map(Provider::metadata)
            .ok_or_else(|| MemoryPlanningError::MemoryPlanningFailed {
                reason: format!("provider '{provider}' is unavailable"),
                report: MemoryPressureReport::default(),
            })?;
        let provider_binding = ProviderBinding::new(&metadata.name);
        let mut plan = MemoryPlan::new(
            provider_binding.clone(),
            Some(graph.id.clone()),
            self.context.id,
        );
        let mut input_descriptors = BTreeMap::new();
        let mut input_affinities = BTreeMap::new();
        let mut output_descriptors = BTreeMap::new();
        let mut completed_nodes = BTreeSet::new();
        let graph_end = graph.nodes.len() + 1;
        let target = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(provider_binding.clone())
            .with_capability(CapabilityBinding::new(
                CapabilityId::new(COMPUTE_CAPABILITY_ID),
                COMPUTE_CAPABILITY_VERSION,
            ))
            .with_execution_context(self.context.id);

        for input in &graph.inputs {
            input_descriptors.insert(input.id.clone(), input.value.descriptor().clone());
            let affinity = input
                .value
                .affinity()
                .cloned()
                .unwrap_or_else(|| target.clone());
            if let ComputeInputValue::TensorResource(resource) = &input.value {
                if let Some(source_provider) = resource.affinity.provider()
                    && source_provider.as_str() != provider
                {
                    return Err(MemoryPlanningError::TransferRequired {
                        reason: format!(
                            "input resource '{}' is bound to provider '{source_provider}'",
                            resource.id
                        ),
                        report: plan.pressure.clone(),
                    });
                }
                if resource.affinity.fallback() == FallbackClass::ProviderPinned {
                    plan.decisions
                        .push(MemoryPlanningDecision::PreservePinnedResource {
                            resource: resource.id.clone(),
                        });
                }
            }
            let bytes = memory_bytes(input.value.descriptor(), &plan.pressure)?;
            let id = format!("input:{}", input.id);
            plan.add_requirement(MemoryRequirement::new(
                id.clone(),
                MemoryRegionKind::GraphInput,
                bytes,
                affinity.clone(),
            ))?;
            plan.tensor_lifetimes.push(TensorLifetime {
                id,
                first_step: 0,
                last_step: last_use_for_input(graph, &input.id).unwrap_or(graph_end),
                byte_size: bytes,
                affinity: affinity.clone(),
            });
            input_affinities.insert(input.id.clone(), affinity);
        }

        for (node_index, node) in graph.nodes.iter().enumerate() {
            let step = node_index + 1;
            for input in &node.inputs {
                let descriptor = resolve_compute_value_descriptor(
                    Some(&node.id),
                    input,
                    &input_descriptors,
                    &output_descriptors,
                    &completed_nodes,
                )
                .map_err(memory_error_from_compute_validation)?;
                if descriptor.view.is_some() && descriptor.layout.kind() != ComputeLayout::Dense {
                    let bytes = memory_bytes(descriptor, &plan.pressure)?;
                    let requirement_id = format!("materialize:{}:{step}", node.id);
                    plan.add_requirement(MemoryRequirement::new(
                        requirement_id.clone(),
                        MemoryRegionKind::Materialization,
                        bytes,
                        target.clone(),
                    ))?;
                    plan.pressure.materialization_cost_bytes = plan
                        .pressure
                        .materialization_cost_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| MemoryPlanningError::SizeOverflow {
                            reason: "materialization memory cost overflows u64".into(),
                            report: plan.pressure.clone(),
                        })?;
                    plan.decisions
                        .push(MemoryPlanningDecision::RequireMaterialization {
                            requirement: requirement_id,
                        });
                }
            }
            for output in &node.outputs {
                let bytes = memory_bytes(&output.descriptor, &plan.pressure)?;
                let id = format!("node:{}:{}", node.id, output.id);
                let lifetime = TensorLifetime {
                    id: id.clone(),
                    first_step: step,
                    last_step: last_use_for_node_output(graph, &node.id, &output.id)
                        .unwrap_or(step),
                    byte_size: bytes,
                    affinity: target.clone(),
                };
                let reuses = plan.find_reusable_buffer(&lifetime);
                let mut requirement = MemoryRequirement::new(
                    id.clone(),
                    if graph_output_uses(graph, &node.id, &output.id) {
                        MemoryRegionKind::GraphOutput
                    } else {
                        MemoryRegionKind::Intermediate
                    },
                    bytes,
                    target.clone(),
                );
                if !graph_output_uses(graph, &node.id, &output.id) {
                    requirement = requirement.reusable();
                }
                plan.add_requirement(requirement)?;
                plan.buffer_lifetimes.push(BufferLifetime {
                    id: format!("buffer:{id}"),
                    source: id.clone(),
                    first_step: lifetime.first_step,
                    last_step: lifetime.last_step,
                    byte_size: bytes,
                    affinity: target.clone(),
                    reuses: reuses.clone(),
                });
                plan.decisions.push(match reuses {
                    Some(buffer) => MemoryPlanningDecision::Reuse {
                        requirement: id.clone(),
                        buffer,
                    },
                    None => MemoryPlanningDecision::Allocate {
                        requirement: id.clone(),
                    },
                });
                output_descriptors.insert(
                    (node.id.clone(), output.id.clone()),
                    output.descriptor.clone(),
                );
                plan.tensor_lifetimes.push(lifetime);
            }
            completed_nodes.insert(node.id.clone());
        }

        for output in &graph.outputs {
            match &output.source {
                ComputeValueRef::Input(input) => {
                    if let Some(affinity) = input_affinities.get(input) {
                        plan.output_affinity = affinity.clone();
                    }
                }
                ComputeValueRef::NodeOutput { .. } => {
                    plan.output_affinity = target.clone();
                }
            }
        }
        self.validate_memory_plan(&metadata, &mut plan)?;
        Ok(plan)
    }

    pub fn validate_memory_plan(
        &self,
        metadata: &ProviderMetadata,
        plan: &mut MemoryPlan,
    ) -> Result<(), MemoryPlanningError> {
        let provider_limit = provider_memory_limit(metadata);
        if provider_limit != u64::MAX {
            plan.diagnostics
                .push(MemoryPlanningDiagnostic::ProviderLimit {
                    provider: plan.provider.clone(),
                    max_bytes: provider_limit,
                });
        }
        for requirement in &plan.requirements {
            if requirement.byte_size > provider_limit {
                return Err(MemoryPlanningError::ProviderMemoryLimitExceeded {
                    provider: plan.provider.clone(),
                    required: requirement.byte_size,
                    limit: provider_limit,
                    report: plan.pressure.clone(),
                });
            }
        }
        let selected_device = plan
            .requirements
            .iter()
            .find_map(|requirement| requirement.affinity.device().cloned())
            .or_else(|| {
                self.providers
                    .registry()
                    .devices_for_provider(plan.provider.as_str())
                    .find(|device| device.metadata().memory_capacity > 0)
                    .map(|device| DeviceBinding::new(device.id().clone()))
            });
        if let Some(device) = selected_device
            && let Some(runtime_device) = self.device(device.id())
        {
            let limit = runtime_device.metadata().memory_capacity;
            if limit > 0 {
                plan.pressure.selected_device = Some(device.clone());
                plan.diagnostics
                    .push(MemoryPlanningDiagnostic::DeviceLimit {
                        device: device.clone(),
                        max_bytes: limit,
                    });
                if plan.pressure.estimated_peak_bytes > limit {
                    plan.pressure.rejected_device_limit = Some(limit);
                    return Err(MemoryPlanningError::DeviceMemoryLimitExceeded {
                        device,
                        required: plan.pressure.estimated_peak_bytes,
                        limit,
                        report: plan.pressure.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "memory_planning_tests.rs"]
mod tests;
