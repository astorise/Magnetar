//! Compute execution planning on the Runtime.

use super::*;

impl Runtime {
    pub fn plan_compute_execution(
        &self,
        graph: &ComputeGraph,
    ) -> Result<ComputeExecutionPlan, ComputePlanningError> {
        if !self.initialized {
            return Err(ComputePlanningError::PlanningFailed {
                reason: "runtime is not initialized".into(),
            });
        }

        let dependencies = graph
            .inputs
            .iter()
            .filter_map(|input| input.value.affinity())
            .collect::<Vec<_>>();
        let mut constraints = AffinityConstraints::try_from_affinities(dependencies)
            .map_err(ComputePlanningError::IncompatibleResourceAffinity)?;
        constraints.require_fallback(FallbackClass::ProviderPinned);
        constraints
            .merge(
                &ResourceAffinity::new(FallbackClass::ProviderPinned)
                    .with_capability(CapabilityBinding::new(
                        CapabilityId::new(COMPUTE_CAPABILITY_ID),
                        COMPUTE_CAPABILITY_VERSION,
                    ))
                    .with_execution_context(self.context.id),
            )
            .map_err(ComputePlanningError::IncompatibleResourceAffinity)?;
        if !graph.inputs.is_empty() && constraints.affinity().group().is_none() {
            constraints
                .merge(
                    &ResourceAffinity::new(FallbackClass::Transparent)
                        .with_group(next_affinity_group_id()),
                )
                .map_err(ComputePlanningError::IncompatibleResourceAffinity)?;
        }

        let compute = compute_capability();
        let (provider, capability, decision) = self
            .providers
            .resolve_with_constraints(
                &compute,
                &constraints,
                self.context.config.resolution_policy,
                ExecutionPhase::BeforeResourceCreation,
                true,
            )
            .map_err(planning_error_from_affinity)?;
        let metadata = provider.metadata();
        let provider_binding = ProviderBinding::new(&metadata.name);
        let selected_device = decision.selected_device.clone().or_else(|| {
            constraints.affinity().device().cloned().or_else(|| {
                self.providers
                    .registry()
                    .devices_for_provider(provider_binding.as_str())
                    .find(|device| device.availability().accepts_new_work_by_default())
                    .map(|device| DeviceBinding::new(device.id().clone()))
            })
        });
        if let Some(device) = &selected_device
            && self.device(device.id()).is_none()
        {
            return Err(ComputePlanningError::DeviceUnavailable(device.clone()));
        }

        self.validate_compute_graph(provider_binding.as_str(), graph)
            .map_err(planning_error_from_validation)?;
        let memory_plan = self
            .plan_compute_graph_memory(provider_binding.as_str(), graph)
            .map_err(ComputePlanningError::MemoryPlanFailed)?;

        let target_affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(provider_binding.clone())
            .with_capability(CapabilityBinding::new(
                capability.id.clone(),
                capability.version,
            ))
            .with_execution_context(self.context.id);
        let mut input_descriptors = BTreeMap::new();
        let mut output_descriptors = BTreeMap::new();
        let mut completed_nodes = BTreeSet::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut constraints_out = vec![
            ExecutionConstraint::ResolutionPolicy(decision.policy_id.clone()),
            ExecutionConstraint::Provider(provider_binding.clone()),
            ExecutionConstraint::CapabilityVersion(CapabilityBinding::new(
                capability.id.clone(),
                capability.version,
            )),
            ExecutionConstraint::NoHiddenCpuStaging,
            ExecutionConstraint::NoImplicitProviderMigration,
            ExecutionConstraint::DeterministicBehavior,
        ];
        if let Some(device) = &selected_device {
            constraints_out.push(ExecutionConstraint::Device(device.clone()));
        }

        for input in &graph.inputs {
            let descriptor = input.value.descriptor().clone();
            input_descriptors.insert(input.id.clone(), descriptor.clone());
            let affinity = input
                .value
                .affinity()
                .cloned()
                .unwrap_or_else(|| target_affinity.clone());
            if let Some(group) = affinity.group() {
                constraints_out.push(ExecutionConstraint::AffinityGroup(group));
            }
            constraints_out.push(ExecutionConstraint::ResourceAffinity(affinity.clone()));
            let resource = match &input.value {
                ComputeInputValue::TensorResource(resource) => Some(resource.id.clone()),
                ComputeInputValue::TensorDescriptor(_) | ComputeInputValue::Constant(_) => None,
            };
            inputs.push(ExecutionInput {
                id: input.id.clone(),
                descriptor,
                resource,
                affinity,
            });
        }

        for node in &graph.nodes {
            if let Some(schema_id) = &node.operation.schema_id {
                constraints_out.push(ExecutionConstraint::OperationSchema(schema_id.clone()));
            }
            if let Some(dtype) = node.operation.dtype {
                constraints_out.push(ExecutionConstraint::DType(dtype));
            }
            if let Some(layout) = node.operation.layout {
                constraints_out.push(ExecutionConstraint::Layout(layout));
            }
            if let Some(precision) = node.operation.precision {
                constraints_out.push(ExecutionConstraint::PrecisionPolicy(precision));
            }
            for output in &node.outputs {
                output_descriptors.insert(
                    (node.id.clone(), output.id.clone()),
                    output.descriptor.clone(),
                );
            }
            completed_nodes.insert(node.id.clone());
        }

        for requirement in &memory_plan.requirements {
            constraints_out.push(ExecutionConstraint::MemoryRequirement(
                requirement.id.clone(),
            ));
        }
        for decision in &memory_plan.decisions {
            match decision {
                MemoryPlanningDecision::RequireTransfer { requirement }
                | MemoryPlanningDecision::AccountHostStaging { requirement } => {
                    constraints_out.push(ExecutionConstraint::ExplicitTransferRequirement(
                        requirement.clone(),
                    ));
                }
                MemoryPlanningDecision::RequireMaterialization { requirement } => {
                    constraints_out.push(ExecutionConstraint::ExplicitMaterializationRequired(
                        requirement.clone(),
                    ));
                }
                MemoryPlanningDecision::PreservePinnedResource { .. } => {}
                MemoryPlanningDecision::Allocate { .. } | MemoryPlanningDecision::Reuse { .. } => {}
            }
        }

        for output in &graph.outputs {
            let descriptor = resolve_compute_value_descriptor(
                None,
                &output.source,
                &input_descriptors,
                &output_descriptors,
                &completed_nodes,
            )
            .map_err(planning_error_from_validation)?
            .clone();
            let affinity = match &output.source {
                ComputeValueRef::Input(input) => inputs
                    .iter()
                    .find(|candidate| &candidate.id == input)
                    .map(|input| input.affinity.clone())
                    .unwrap_or_else(|| target_affinity.clone()),
                ComputeValueRef::NodeOutput { .. } => memory_plan.output_affinity.clone(),
            };
            outputs.push(ExecutionOutput {
                id: output.id.clone(),
                descriptor,
                affinity,
            });
        }

        let mut steps = vec![
            ExecutionStep::new(
                "validate:graph",
                ComputeExecutionPhase::Validation,
                ExecutionStepKind::ValidateGraph,
                provider_binding.clone(),
            )
            .with_device(selected_device.clone()),
            ExecutionStep::new(
                "resolve:provider",
                ComputeExecutionPhase::Resolution,
                ExecutionStepKind::ResolveProvider,
                provider_binding.clone(),
            )
            .with_device(selected_device.clone())
            .depends_on("validate:graph"),
        ];
        if selected_device.is_some() {
            steps.push(
                ExecutionStep::new(
                    "resolve:device",
                    ComputeExecutionPhase::Resolution,
                    ExecutionStepKind::ResolveDevice,
                    provider_binding.clone(),
                )
                .with_device(selected_device.clone())
                .depends_on("resolve:provider"),
            );
        }
        for input in &inputs {
            let kind = if input.affinity.fallback() == FallbackClass::ProviderPinned {
                ExecutionStepKind::PreserveProviderPinnedAffinity
            } else if input.affinity.device().is_some() {
                ExecutionStepKind::PreserveDeviceBoundAffinity
            } else if input.affinity.group().is_some() {
                ExecutionStepKind::PreserveAffinityGroup
            } else {
                ExecutionStepKind::BindInputResource
            };
            steps.push(
                ExecutionStep::new(
                    format!("bind:input:{}", input.id),
                    ComputeExecutionPhase::Planning,
                    kind,
                    provider_binding.clone(),
                )
                .with_device(selected_device.clone())
                .depends_on("resolve:provider"),
            );
        }
        for decision in &memory_plan.decisions {
            let kind = execution_step_kind_from_memory_decision(decision);
            steps.push(
                ExecutionStep::new(
                    format!("memory:{decision:?}"),
                    execution_phase_from_step_kind(&kind),
                    kind,
                    provider_binding.clone(),
                )
                .with_device(selected_device.clone())
                .depends_on("resolve:provider"),
            );
        }
        steps.push(
            ExecutionStep::new(
                "validate:memory",
                ComputeExecutionPhase::MemoryAllocation,
                ExecutionStepKind::ValidateMemory,
                provider_binding.clone(),
            )
            .with_device(selected_device.clone())
            .depends_on("resolve:provider"),
        );
        for output in &outputs {
            steps.push(
                ExecutionStep::new(
                    format!("bind:output:{}", output.id),
                    ComputeExecutionPhase::Planning,
                    ExecutionStepKind::BindOutputResource,
                    provider_binding.clone(),
                )
                .with_device(selected_device.clone())
                .depends_on("validate:memory"),
            );
        }
        steps.push(
            ExecutionStep::new(
                "submit:provider",
                ComputeExecutionPhase::ProviderSubmission,
                ExecutionStepKind::SubmitToProvider,
                provider_binding.clone(),
            )
            .with_device(selected_device.clone())
            .depends_on("validate:memory"),
        );

        let mut diagnostics = vec![
            ExecutionDiagnostic::SelectedProvider(provider_binding.clone()),
            ExecutionDiagnostic::SelectedCapability(CapabilityBinding::new(
                capability.id.clone(),
                capability.version,
            )),
            ExecutionDiagnostic::PolicyDecisionReason(decision.reason.clone()),
            ExecutionDiagnostic::ResolutionDecision(decision.clone()),
        ];
        if let Some(device) = &selected_device {
            diagnostics.push(ExecutionDiagnostic::SelectedDevice(device.clone()));
        }
        diagnostics.extend(decision.rejected_candidates.iter().map(|rejection| {
            ExecutionDiagnostic::RejectedProviderCandidate {
                provider: rejection.provider.clone(),
                reason: rejection.reason.clone(),
            }
        }));
        diagnostics.extend(
            memory_plan
                .diagnostics
                .iter()
                .cloned()
                .map(ExecutionDiagnostic::Memory),
        );

        let mut plan = ComputeExecutionPlan {
            id: execution_plan_id(&graph.id, &provider_binding),
            trace_id: TraceId::new(format!("trace:{}", graph.id)),
            graph: graph.id.clone(),
            provider: provider_binding,
            device: selected_device,
            capability: CapabilityBinding::new(capability.id.clone(), capability.version),
            policy: decision.policy_id,
            classification: classify_execution_plan(&inputs),
            inputs,
            outputs,
            constraints: constraints_out,
            steps,
            memory_plan,
            diagnostics,
            validated: false,
        };
        self.validate_compute_execution_plan(&plan)?;
        plan.validated = true;
        Ok(plan)
    }
}
