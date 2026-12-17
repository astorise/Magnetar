use super::*;

/// Implements `seal-model-instance-readiness-authority` round 3, audit
/// test 25 "Residency synthétique": a `TensorResidency` recorded manually
/// (real Memory Manager allocation, real `record_tensor_residency` call)
/// but with no matching `Provider::write_tensor` ever having run must not
/// count as materialized. Round 2's fix only checked a residency record
/// existed; it did not check the Provider it claims to describe actually
/// holds the tensor. **Mechanism note (`bind-model-loading-evidence-to-
/// validated-artifact`):** this scenario now also fails the newer
/// evidence-matching check (no `MaterializationEvidence` exists for a
/// hand-constructed binding at all, regardless of whether `write_tensor`
/// ran) -- kept as its own test anyway since it demonstrates the
/// `TensorResidency`-presence check on a *different* axis than evidence
/// does (residency answers "is it still resident now", not "did an
/// authorized transaction produce it").
#[test]
fn inference_api_warm_model_instance_rejects_residency_without_provider_write() {
    let mut runtime = Runtime::builder()
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .build()
        .unwrap();
    let mut definition = model_instance_definition();
    definition.placement = ModelInstancePlacement::new(
        ResourceAffinity::new(FallbackClass::Transparent)
            .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
    );
    let instance = runtime.model_instances_mut().create(definition).unwrap();

    let allocation = runtime
        .memory_mut()
        .allocate(MemoryAllocationRequest::new(
            MemoryAllocationClass::Tensor,
            1,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::InferenceArtifact("test".into()),
        ))
        .unwrap();
    let weight_resource = TensorResourceId::new("test.weight.never-written");
    // Record a real residency -- but never call `write_tensor` on the
    // Provider it claims. This is exactly what a caller with mutable
    // access to `Runtime::memory_mut()` and `resource_bindings.weights`
    // could always do; the Provider's own storage is the one thing they
    // cannot forge without actually writing real bytes to it.
    runtime
        .memory_mut()
        .record_tensor_residency(
            TensorResidency::new(
                weight_resource.clone(),
                MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(
                    REFERENCE_CPU_PROVIDER_NAME,
                )),
                ResourceAffinity::new(FallbackClass::Transparent)
                    .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
            )
            .with_allocation(allocation.id),
        )
        .unwrap();
    assert!(
        runtime
            .providers()
            .provider(REFERENCE_CPU_PROVIDER_NAME)
            .and_then(|provider| provider.execution_api())
            .unwrap()
            .read_tensor(&weight_resource)
            .is_none(),
        "test precondition: nothing was ever written to the Provider for this resource"
    );
    runtime
        .model_instances_mut()
        .instance_mut(&instance)
        .unwrap()
        .definition
        .resource_bindings
        .weights
        .insert("weight".into(), weight_resource);

    let plan = ModelInstanceWarmupPlan {
        policy: ModelInstanceWarmupPolicy::ValidateMetadataOnly,
        steps: Vec::new(),
    };
    warm_model_instance(
        &mut runtime,
        &instance,
        &plan,
        &ModelInstanceReadinessChecks::default(),
    )
    .unwrap_err();

    let status = model_instance_status(&runtime, &instance).unwrap();
    assert_ne!(status.lifecycle, ModelInstanceLifecycleState::Ready);
    assert!(!status.readiness.accepts_generation());
}

/// `bind-model-loading-evidence-to-validated-artifact`: a weight binding
/// assembled by hand -- real Memory Manager allocation, real
/// `Provider::write_tensor` call, real `TensorResidency` record, real
/// binding -- but never produced by `WeightMaterializationTransaction`
/// itself must not count as materialized, because no
/// `MaterializationEvidence` exists for it. This is the general property
/// the audit's `bind_fake_weight`-in-`contract_tests` finding demonstrated
/// concretely: every individual piece of state a caller can construct with
/// ordinary public/`pub(crate)` access looks legitimate, but the one thing
/// a caller cannot fabricate without the real transaction is Runtime-issued
/// evidence.
#[test]
fn inference_api_warm_model_instance_rejects_hand_assembled_binding_without_evidence() {
    let mut runtime = Runtime::builder()
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .build()
        .unwrap();
    let mut definition = model_instance_definition();
    definition.placement = ModelInstancePlacement::new(
        ResourceAffinity::new(FallbackClass::Transparent)
            .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
    );
    let instance = runtime.model_instances_mut().create(definition).unwrap();

    let allocation = runtime
        .memory_mut()
        .allocate(MemoryAllocationRequest::new(
            MemoryAllocationClass::Tensor,
            1,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::InferenceArtifact("test".into()),
        ))
        .unwrap();
    let resource_id = TensorResourceId::new("test.weight.hand-assembled");
    let executor = runtime
        .providers()
        .provider(REFERENCE_CPU_PROVIDER_NAME)
        .and_then(|provider| provider.execution_api())
        .unwrap();
    executor
        .write_tensor(resource_id.clone(), HostTensor::new([1], [0.0]).unwrap())
        .unwrap();
    runtime
        .memory_mut()
        .record_tensor_residency(
            TensorResidency::new(
                resource_id.clone(),
                MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(
                    REFERENCE_CPU_PROVIDER_NAME,
                )),
                ResourceAffinity::new(FallbackClass::Transparent)
                    .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
            )
            .with_allocation(allocation.id),
        )
        .unwrap();
    runtime
        .model_instances_mut()
        .instance_mut(&instance)
        .unwrap()
        .definition
        .resource_bindings
        .weights
        .insert("weight".into(), resource_id);

    let plan = ModelInstanceWarmupPlan {
        policy: ModelInstanceWarmupPolicy::ValidateMetadataOnly,
        steps: Vec::new(),
    };
    warm_model_instance(
        &mut runtime,
        &instance,
        &plan,
        &ModelInstanceReadinessChecks::default(),
    )
    .unwrap_err();

    let status = model_instance_status(&runtime, &instance).unwrap();
    assert_ne!(status.lifecycle, ModelInstanceLifecycleState::Ready);
    assert!(!status.readiness.accepts_generation());
}

/// Audit scenario "Provider non-ready": a complete mandatory inventory
/// staged and evidenced for real, but the pinned Provider's own status
/// model reports it does not currently accept new work -- `commit` must
/// not mark the instance Ready anyway. Proven at the materialize
/// entrypoint directly, the same reasoning as the two tests above: this is
/// specifically about what `commit` itself does after staging succeeds,
/// not about `warm_model_instance`'s already-correct behavior.
#[test]
fn inference_api_materialize_model_instance_weights_does_not_ready_when_provider_rejects_work() {
    let mut provider = TestProvider::new(REFERENCE_CPU_PROVIDER_NAME);
    provider.execution_api = Some(Arc::new(TestProviderExecutionApi::new()));
    let mut snapshot = ProviderStatusSnapshot::from_health_report(ProviderHealthReport::new(
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        HealthState::Available,
    ));
    snapshot.pressure = ProviderPressureLevel::Saturated;
    snapshot.admission = provider_admission_from_dimensions(
        snapshot.lifecycle,
        snapshot.health,
        snapshot.readiness,
        snapshot.pressure,
    );
    provider.status_snapshot = Some(snapshot);
    assert!(
        !provider.status_snapshot().accepts_new_work_by_default(),
        "test precondition: this Provider's own status model rejects new work"
    );

    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let mut definition = model_instance_definition();
    definition.placement = ModelInstancePlacement::new(
        ResourceAffinity::new(FallbackClass::Transparent)
            .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
    );
    let instance = runtime.model_instances_mut().create(definition).unwrap();

    let weights = BTreeMap::from([("weight".to_string(), HostTensor::new([1], [0.0]).unwrap())]);
    materialize_model_instance_weights(&mut runtime, &instance, "test", &weights).unwrap();

    let status = model_instance_status(&runtime, &instance).unwrap();
    assert_ne!(status.lifecycle, ModelInstanceLifecycleState::Ready);
    assert!(!status.readiness.accepts_generation());
}
