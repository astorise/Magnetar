//! Compute memory planning and memory validation on the Runtime.

use super::*;

impl Runtime {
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
