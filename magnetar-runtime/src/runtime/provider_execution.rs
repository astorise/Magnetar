//! Provider execution lifecycle (prepare, submit, observe, cancel, complete, release).

use super::*;

impl Runtime {
    pub fn prepare_provider_execution(
        &self,
        operation: &ScheduledOperation,
    ) -> Result<ProviderExecutionRequest, ProviderExecutionError> {
        self.validate_scheduler_plan(&operation.plan)
            .map_err(|error| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::InvalidExecutionPlan,
                    ProviderExecutionPhase::Prepare,
                    operation.plan.provider.clone(),
                    operation.plan.device.clone(),
                    error.to_string(),
                )
            })?;
        self.validate_provider_execution_bindings(
            &operation.plan.provider,
            operation.plan.device.as_ref(),
            ProviderExecutionPhase::Prepare,
        )?;
        if operation.plan.provider != operation.plan.memory_plan.provider {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::MemoryPlanRejected,
                ProviderExecutionPhase::Prepare,
                operation.plan.provider.clone(),
                operation.plan.device.clone(),
                "memory plan provider does not match selected Provider",
            ));
        }
        let provider_affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(operation.plan.provider.clone())
            .with_capability(operation.plan.capability.clone());
        provider_affinity
            .validate_with(&operation.plan.memory_plan.output_affinity)
            .map_err(|error| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::IncompatibleResourceAffinity,
                    ProviderExecutionPhase::Prepare,
                    operation.plan.provider.clone(),
                    operation.plan.device.clone(),
                    error.to_string(),
                )
            })?;
        if !operation
            .plan
            .steps
            .iter()
            .any(|step| step.kind == ExecutionStepKind::SubmitToProvider)
        {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::InvalidExecutionPlan,
                ProviderExecutionPhase::Prepare,
                operation.plan.provider.clone(),
                operation.plan.device.clone(),
                "execution plan does not contain a Provider submission step",
            ));
        }
        Ok(ProviderExecutionRequest::from_operation(operation))
    }

    pub fn submit_provider_execution(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.validate_compute_execution_plan(&request.plan)
            .map_err(|error| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::InvalidExecutionPlan,
                    ProviderExecutionPhase::Submit,
                    request.provider.clone(),
                    request.device.clone(),
                    error.to_string(),
                )
            })?;
        if !request.plan.is_validated() {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::InvalidExecutionPlan,
                ProviderExecutionPhase::Submit,
                request.provider.clone(),
                request.device.clone(),
                "Provider execution accepts only validated execution plans",
            ));
        }
        if request.provider != request.plan.provider || request.device != request.plan.device {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::InvalidExecutionPlan,
                ProviderExecutionPhase::Submit,
                request.provider.clone(),
                request.device.clone(),
                "Provider execution request changed selected Provider or Device",
            ));
        }
        self.validate_provider_execution_bindings(
            &request.provider,
            request.device.as_ref(),
            ProviderExecutionPhase::Submit,
        )?;
        let api = self.provider_execution_api(
            &request.provider,
            request.device.as_ref(),
            ProviderExecutionPhase::Submit,
        )?;
        let handle = api.submit(request.clone())?;
        if handle.operation != request.operation
            || handle.plan != request.plan.id
            || handle.provider != request.provider
            || handle.device != request.device
        {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::SubmissionFailed,
                ProviderExecutionPhase::Submit,
                request.provider,
                request.device,
                "Provider returned a handle that does not match the scheduled operation",
            ));
        }
        Ok(handle)
    }

    pub fn observe_provider_execution(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        let api = self.provider_execution_api(
            &handle.provider,
            handle.device.as_ref(),
            ProviderExecutionPhase::Observe,
        )?;
        let status = api.status(handle)?;
        if status.handle != *handle {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Observe,
                handle.provider.clone(),
                handle.device.clone(),
                "Provider returned status for a different execution handle",
            ));
        }
        Ok(status)
    }

    pub fn cancel_provider_execution(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        let api = self.provider_execution_api(
            &handle.provider,
            handle.device.as_ref(),
            ProviderExecutionPhase::Cancel,
        )?;
        api.cancel(handle)
    }

    pub fn complete_provider_execution(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        let api = self.provider_execution_api(
            &handle.provider,
            handle.device.as_ref(),
            ProviderExecutionPhase::Complete,
        )?;
        let result = api.complete(handle)?;
        if result.handle != *handle {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Complete,
                handle.provider.clone(),
                handle.device.clone(),
                "Provider returned result for a different execution handle",
            ));
        }
        if !result.state.is_terminal() {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Complete,
                handle.provider.clone(),
                handle.device.clone(),
                "Provider completion result must be terminal",
            ));
        }
        let expected_affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(handle.provider.clone())
            .with_capability(CapabilityBinding::new(
                CapabilityId::new(COMPUTE_CAPABILITY_ID),
                COMPUTE_CAPABILITY_VERSION,
            ));
        for output in &result.outputs {
            expected_affinity
                .validate_with(&output.affinity)
                .map_err(|error| {
                    ProviderExecutionError::new(
                        ProviderExecutionErrorCode::IncompatibleResourceAffinity,
                        ProviderExecutionPhase::Complete,
                        handle.provider.clone(),
                        handle.device.clone(),
                        error.to_string(),
                    )
                })?;
        }
        Ok(result)
    }

    pub fn release_provider_execution(
        &self,
        handle: ProviderExecutionHandle,
    ) -> Result<(), ProviderExecutionError> {
        let api = self.provider_execution_api(
            &handle.provider,
            handle.device.as_ref(),
            ProviderExecutionPhase::Release,
        )?;
        api.release(handle)
    }

    fn provider_execution_api(
        &self,
        provider: &ProviderBinding,
        device: Option<&DeviceBinding>,
        phase: ProviderExecutionPhase,
    ) -> Result<Arc<dyn ProviderExecutionApi>, ProviderExecutionError> {
        self.validate_provider_execution_bindings(provider, device, phase)?;
        let provider_ref = self.providers.provider(provider.as_str()).ok_or_else(|| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::ProviderUnavailable,
                phase,
                provider.clone(),
                device.cloned(),
                "selected Provider is unavailable",
            )
        })?;
        provider_ref.execution_api().ok_or_else(|| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::UnsupportedOperation,
                phase,
                provider.clone(),
                device.cloned(),
                "selected Provider does not implement ProviderExecutionApi",
            )
        })
    }

    fn validate_provider_execution_bindings(
        &self,
        provider: &ProviderBinding,
        device: Option<&DeviceBinding>,
        phase: ProviderExecutionPhase,
    ) -> Result<(), ProviderExecutionError> {
        let provider_ref = self.providers.provider(provider.as_str()).ok_or_else(|| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::ProviderUnavailable,
                phase,
                provider.clone(),
                device.cloned(),
                "selected Provider is unavailable",
            )
        })?;
        let provider_status = provider_ref.status_snapshot();
        if matches!(provider_status.health_reason, ProviderStatusReason::Stale) {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::StaleHealthReport,
                phase,
                provider.clone(),
                device.cloned(),
                "selected Provider status is stale",
            ));
        }
        if let Some(code) =
            provider_execution_error_for_health(provider_status.provider_health_compat())
        {
            return Err(ProviderExecutionError::new(
                code,
                phase,
                provider.clone(),
                device.cloned(),
                format!(
                    "selected Provider status is {:?}/{:?}/{:?}/{:?}",
                    provider_status.lifecycle,
                    provider_status.health,
                    provider_status.readiness,
                    provider_status.pressure
                ),
            ));
        }
        if let Some(device) = device {
            let Some(runtime_device) = self.device(device.id()) else {
                return Err(ProviderExecutionError::new(
                    ProviderExecutionErrorCode::DeviceUnavailable,
                    phase,
                    provider.clone(),
                    Some(device.clone()),
                    "selected Device is unavailable",
                ));
            };
            if let Some(code) = device_execution_error_for_health(runtime_device.availability()) {
                return Err(ProviderExecutionError::new(
                    code,
                    phase,
                    provider.clone(),
                    Some(device.clone()),
                    format!(
                        "selected Device health is {:?}",
                        runtime_device.availability()
                    ),
                ));
            }
            if runtime_device.metadata().provider != provider.as_str() {
                return Err(ProviderExecutionError::new(
                    ProviderExecutionErrorCode::IncompatibleResourceAffinity,
                    phase,
                    provider.clone(),
                    Some(device.clone()),
                    "selected Device is owned by a different Provider",
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn provider_execution_error_for_health(
    health: ProviderHealth,
) -> Option<ProviderExecutionErrorCode> {
    match health {
        HealthState::Unknown => Some(ProviderExecutionErrorCode::ProviderHealthUnknown),
        HealthState::Initializing => Some(ProviderExecutionErrorCode::ProviderInitializing),
        HealthState::Available | HealthState::Degraded => None,
        HealthState::Saturated => Some(ProviderExecutionErrorCode::ProviderSaturated),
        HealthState::Draining => Some(ProviderExecutionErrorCode::ProviderDraining),
        HealthState::Unavailable => Some(ProviderExecutionErrorCode::ProviderUnavailable),
        HealthState::Interrupted => Some(ProviderExecutionErrorCode::ProviderInterrupted),
    }
}

pub(crate) fn device_execution_error_for_health(
    health: DeviceAvailability,
) -> Option<ProviderExecutionErrorCode> {
    match health {
        HealthState::Unknown | HealthState::Initializing => {
            Some(ProviderExecutionErrorCode::DeviceHealthUnknown)
        }
        HealthState::Available | HealthState::Degraded | HealthState::Draining => None,
        HealthState::Saturated => Some(ProviderExecutionErrorCode::DeviceSaturated),
        HealthState::Unavailable | HealthState::Interrupted => {
            Some(ProviderExecutionErrorCode::DeviceUnavailable)
        }
    }
}
