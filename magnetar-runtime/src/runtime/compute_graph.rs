//! Compute graph validation, submission and output wrapping on the Runtime.

use super::*;

impl Runtime {
    pub fn validate_compute_graph(
        &self,
        provider: &str,
        graph: &ComputeGraph,
    ) -> Result<ComputeGraphValidationReport, ComputeValidationError> {
        ensure_non_empty_id("graph", graph.id.as_str())?;

        let mut input_ids = BTreeSet::new();
        let mut input_descriptors = BTreeMap::new();
        let mut resource_affinities = Vec::new();
        for input in &graph.inputs {
            ensure_non_empty_id("input", input.id.as_str())?;
            insert_unique(&mut input_ids, "input", &input.id)?;
            input
                .value
                .descriptor()
                .validate(&TensorDescriptorLimits::default())?;
            input_descriptors.insert(input.id.clone(), input.value.descriptor().clone());
            if let Some(affinity) = input.value.affinity() {
                resource_affinities.push(affinity);
            }
        }

        let mut node_ids = BTreeSet::new();
        let mut completed_nodes = BTreeSet::new();
        let mut output_descriptors = BTreeMap::new();
        let mut operations = Vec::new();
        for node in &graph.nodes {
            ensure_non_empty_id("node", node.id.as_str())?;
            insert_unique(&mut node_ids, "node", &node.id)?;

            let mut node_output_ids = BTreeSet::new();
            for output in &node.outputs {
                ensure_non_empty_id("node output", output.id.as_str())?;
                insert_unique(&mut node_output_ids, "node output", &output.id)?;
                output
                    .descriptor
                    .validate(&TensorDescriptorLimits::default())?;
                output_descriptors.insert(
                    (node.id.clone(), output.id.clone()),
                    output.descriptor.clone(),
                );
            }

            let mut operation = node.operation.clone();
            for input in &node.inputs {
                operation.tensors.push(
                    resolve_compute_value_descriptor(
                        Some(&node.id),
                        input,
                        &input_descriptors,
                        &output_descriptors,
                        &completed_nodes,
                    )?
                    .clone(),
                );
            }
            operation
                .tensors
                .extend(node.outputs.iter().map(|output| output.descriptor.clone()));
            operations.push(operation);
            completed_nodes.insert(node.id.clone());
        }

        let mut graph_output_ids = BTreeSet::new();
        for output in &graph.outputs {
            ensure_non_empty_id("graph output", output.id.as_str())?;
            insert_unique(&mut graph_output_ids, "graph output", &output.id)?;
            resolve_compute_value_descriptor(
                None,
                &output.source,
                &input_descriptors,
                &output_descriptors,
                &completed_nodes,
            )?;
        }

        self.validate_compute_operations(provider, &operations)?;
        self.plan_compute_graph_memory(provider, graph)
            .map_err(ComputeValidationError::MemoryPlanning)?;
        if !resource_affinities.is_empty() {
            let resources = graph
                .inputs
                .iter()
                .filter_map(|input| match &input.value {
                    ComputeInputValue::TensorResource(resource) => Some(resource.clone()),
                    ComputeInputValue::TensorDescriptor(_) | ComputeInputValue::Constant(_) => None,
                })
                .collect::<Vec<_>>();
            self.validate_compute_tensor_resources(provider, &resources)?;
        }

        Ok(ComputeGraphValidationReport {
            provider: ProviderBinding::new(provider),
            graph: graph.id.clone(),
            node_count: graph.nodes.len(),
            input_count: graph.inputs.len(),
            output_count: graph.outputs.len(),
        })
    }

    pub fn submit_validated_compute_graph(
        &self,
        provider: &str,
        graph: &ComputeGraph,
    ) -> Result<ComputeSubmission, ComputeValidationError> {
        self.validate_compute_graph(provider, graph)?;
        let dependencies = graph
            .inputs
            .iter()
            .filter_map(|input| input.value.affinity())
            .collect::<Vec<_>>();
        let mut constraints = AffinityConstraints::try_from_affinities(dependencies)
            .map_err(ComputeValidationError::IncompatibleResourceAffinity)?;
        constraints.require_fallback(FallbackClass::ProviderPinned);
        constraints
            .merge(
                &ResourceAffinity::new(FallbackClass::ProviderPinned)
                    .with_provider(ProviderBinding::new(provider))
                    .with_capability(CapabilityBinding::new(
                        CapabilityId::new(COMPUTE_CAPABILITY_ID),
                        COMPUTE_CAPABILITY_VERSION,
                    ))
                    .with_execution_context(self.context.id),
            )
            .map_err(ComputeValidationError::IncompatibleResourceAffinity)?;
        if constraints.affinity().group().is_none() {
            constraints
                .merge(
                    &ResourceAffinity::new(FallbackClass::Transparent)
                        .with_group(next_affinity_group_id()),
                )
                .map_err(ComputeValidationError::IncompatibleResourceAffinity)?;
        }
        let affinity = constraints.into_affinity();
        Ok(ComputeSubmission::new(
            graph.id.clone(),
            ProviderBinding::new(provider),
            affinity,
        ))
    }

    pub fn wrap_compute_outputs(
        &self,
        submission: &ComputeSubmission,
        outputs: impl IntoIterator<Item = (TensorResourceId, TensorDescriptor)>,
    ) -> Vec<TensorResourceDescriptor> {
        outputs
            .into_iter()
            .map(|(id, descriptor)| {
                TensorResourceDescriptor::new(id, descriptor, submission.affinity.clone())
            })
            .collect()
    }

    pub fn wrap_compute_data_movement_output(
        &self,
        provider: &str,
        movement: &ComputeDataMovementDescriptor,
        id: TensorResourceId,
    ) -> Result<TensorResourceDescriptor, ComputeValidationError> {
        self.validate_compute_data_movement(provider, std::slice::from_ref(movement))?;
        let mut affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(ProviderBinding::new(provider))
            .with_capability(CapabilityBinding::new(
                CapabilityId::new(COMPUTE_CAPABILITY_ID),
                COMPUTE_CAPABILITY_VERSION,
            ))
            .with_execution_context(self.context.id);
        if let Some(source) = movement.source.tensor() {
            if movement.placement == ComputePlacementIntent::PreserveSourceAffinity
                && let Some(device) = source.affinity.device()
            {
                affinity = affinity.with_device(device.clone());
            }
            if let Some(group) = source.affinity.group() {
                affinity = affinity.with_group(group);
            }
        }
        Ok(TensorResourceDescriptor::new(
            id,
            movement.output.clone(),
            affinity,
        ))
    }
}
