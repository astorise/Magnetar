//! Compute operation and tensor validation on the Runtime.

use super::*;

impl Runtime {
    pub fn validate_compute_operation_requests(
        &self,
        provider: &str,
        operations: &[ComputeOperationRequest],
    ) -> Result<Vec<ComputeOperationDescriptor>, ComputeValidationError> {
        let descriptors = operations
            .iter()
            .map(|operation| {
                let family =
                    ComputeOperationFamily::from_id(&operation.family_id).ok_or_else(|| {
                        ComputeValidationError::UnknownOperationFamily(operation.family_id.clone())
                    })?;
                Ok(ComputeOperationDescriptor {
                    schema_id: None,
                    family,
                    dtype: operation.dtype,
                    layout: operation.layout,
                    precision: operation.precision,
                    attributes: BTreeMap::new(),
                    tensors: operation.tensors.clone(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.validate_compute_operations(provider, &descriptors)?;
        Ok(descriptors)
    }

    pub fn validate_compute_operations(
        &self,
        provider: &str,
        operations: &[ComputeOperationDescriptor],
    ) -> Result<(), ComputeValidationError> {
        let metadata = self
            .providers
            .provider(provider)
            .map(Provider::metadata)
            .ok_or_else(|| {
                ComputeValidationError::ProviderUnavailable(ProviderBinding::new(provider))
            })?;
        let advertisement = effective_compute_advertisement(&metadata);
        if !advertisement.supports_capability_version(COMPUTE_CAPABILITY_VERSION) {
            return Err(ComputeValidationError::UnsupportedAdvertisement {
                provider: ProviderBinding::new(&metadata.name),
                reason: format!(
                    "provider does not advertise compatible '{}' version {}",
                    COMPUTE_CAPABILITY_ID, COMPUTE_CAPABILITY_VERSION
                ),
            });
        }
        for operation in operations {
            if let Some(schema_id) = &operation.schema_id
                && advertisement
                    .unsupported_operation_schemas
                    .contains(schema_id)
            {
                return Err(ComputeValidationError::UnsupportedOperationSchema {
                    provider: ProviderBinding::new(&metadata.name),
                    operation: schema_id.clone(),
                });
            }
            let schema_result = validate_compute_operation_schema(operation)?;
            let support = if let Some(schema_id) = &operation.schema_id {
                advertisement
                    .operation_schemas
                    .get(schema_id)
                    .map(OperationSchemaSupport::operation_support)
                    .or_else(|| {
                        advertisement
                            .operation_families
                            .get(&operation.family)
                            .map(OperationFamilySupport::operation_support)
                    })
                    .ok_or_else(|| ComputeValidationError::UnsupportedOperationFamily {
                        provider: ProviderBinding::new(&metadata.name),
                        family: operation.family,
                    })?
            } else {
                advertisement
                    .operation_families
                    .get(&operation.family)
                    .map(OperationFamilySupport::operation_support)
                    .ok_or_else(|| ComputeValidationError::UnsupportedOperationFamily {
                        provider: ProviderBinding::new(&metadata.name),
                        family: operation.family,
                    })?
            };
            support.supports(operation)?;
            drop(schema_result);
        }
        Ok(())
    }

    pub fn validate_compute_tensor_resources(
        &self,
        provider: &str,
        resources: &[TensorResourceDescriptor],
    ) -> Result<(), ComputeValidationError> {
        let target = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(ProviderBinding::new(provider))
            .with_capability(CapabilityBinding::new(
                CapabilityId::new(COMPUTE_CAPABILITY_ID),
                COMPUTE_CAPABILITY_VERSION,
            ));
        for resource in resources {
            target
                .validate_with(&resource.affinity)
                .map_err(ComputeValidationError::IncompatibleResourceAffinity)?;
        }
        Ok(())
    }

    pub fn validate_compute_data_movement(
        &self,
        provider: &str,
        movements: &[ComputeDataMovementDescriptor],
    ) -> Result<(), ComputeValidationError> {
        let metadata = self
            .providers
            .provider(provider)
            .map(Provider::metadata)
            .ok_or_else(|| {
                ComputeValidationError::ProviderUnavailable(ProviderBinding::new(provider))
            })?;
        let provider_binding = ProviderBinding::new(&metadata.name);
        let advertisement = effective_compute_advertisement(&metadata);
        let target = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(provider_binding.clone())
            .with_capability(CapabilityBinding::new(
                CapabilityId::new(COMPUTE_CAPABILITY_ID),
                COMPUTE_CAPABILITY_VERSION,
            ));
        for movement in movements {
            let support = advertisement
                .data_movement
                .get(&movement.kind)
                .map(DataMovementSupport::movement_support)
                .ok_or_else(|| ComputeValidationError::UnsupportedDataMovement {
                    provider: provider_binding.clone(),
                    kind: movement.kind,
                })?;
            support.supports(&provider_binding, movement)?;
            if let Some(source) = movement.source.tensor() {
                let permits_explicit_replacement = matches!(
                    movement.placement,
                    ComputePlacementIntent::RuntimeSelected
                        | ComputePlacementIntent::HostAccessible
                ) && matches!(
                    movement.kind,
                    ComputeDataMovementKind::Transfer
                        | ComputeDataMovementKind::PlacementConversion
                        | ComputeDataMovementKind::Download
                );
                if !permits_explicit_replacement
                    || source
                        .affinity
                        .provider()
                        .is_none_or(|source_provider| source_provider.as_str() == provider)
                {
                    target
                        .validate_with(&source.affinity)
                        .map_err(ComputeValidationError::IncompatibleResourceAffinity)?;
                }
            }
        }
        Ok(())
    }
}
