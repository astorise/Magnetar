use super::*;

#[test]
fn kernel_dispatcher_revalidate_accepts_a_fully_consistent_plan() {
    let (registry, mut plan) = matmul_dispatch_plan_for_revalidation_tests();
    KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .expect("a plan whose invocation, resources, and affinity all agree must revalidate");
}

/// audit-complet-cuda-hot-path-2026-09-08 P0-1, Correctif A test list item
/// "provider mismatch".
#[test]
fn kernel_dispatcher_revalidate_rejects_provider_mismatch() {
    let (registry, mut plan) = matmul_dispatch_plan_for_revalidation_tests();
    plan.invocation.provider = ProviderBinding::new("magnetar:provider/somewhere-else");
    let error = KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .unwrap_err();
    assert!(matches!(
        error,
        KernelDispatchError::ResourceAffinityConflict(_)
    ));
}

/// audit-complet-cuda-hot-path-2026-09-08 P0-1, Correctif A test list item
/// "device mismatch même Provider" -- the exact regression the previous,
/// Provider-only `validate_invocation_provider_matches_affinity` (removed
/// in favor of this generic boundary check) could not catch: the same
/// Provider resolving to the *wrong* Device among several it exposes.
#[test]
fn kernel_dispatcher_revalidate_rejects_device_mismatch_with_the_same_provider() {
    let (registry, mut plan) = matmul_dispatch_plan_for_revalidation_tests();
    plan.invocation.affinity = plan
        .invocation
        .affinity
        .clone()
        .with_device(DeviceBinding::new(DeviceId::new("gpu-0")));
    plan.invocation.device = Some(DeviceBinding::new(DeviceId::new("gpu-1")));
    let error = KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .unwrap_err();
    assert!(matches!(
        error,
        KernelDispatchError::ResourceAffinityConflict(_)
    ));
}

/// audit-complet-cuda-hot-path-2026-09-08 P0-1, Correctif A test list item
/// "input resource mismatch" -- the generic check now walks
/// `input_bindings`, not only `output_bindings` (the previous check's own
/// gap).
#[test]
fn kernel_dispatcher_revalidate_rejects_input_resource_affinity_mismatch() {
    let (registry, mut plan) = matmul_dispatch_plan_for_revalidation_tests();
    plan.invocation.inputs[0].resource.affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new("magnetar:provider/somewhere-else"));
    plan.input_bindings[0].resource.affinity = plan.invocation.inputs[0].resource.affinity.clone();
    let error = KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .unwrap_err();
    assert!(matches!(
        error,
        KernelDispatchError::ResourceAffinityConflict(_)
    ));
}

/// audit-complet-cuda-hot-path-2026-09-08 P0-1, Correctif A test list item
/// "output resource mismatch".
#[test]
fn kernel_dispatcher_revalidate_rejects_output_resource_affinity_mismatch() {
    let (registry, mut plan) = matmul_dispatch_plan_for_revalidation_tests();
    plan.invocation.outputs[0].resource.affinity =
        ResourceAffinity::new(FallbackClass::Transparent)
            .with_provider(ProviderBinding::new("magnetar:provider/somewhere-else"));
    plan.output_bindings[0].resource.affinity =
        plan.invocation.outputs[0].resource.affinity.clone();
    let error = KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .unwrap_err();
    assert!(matches!(
        error,
        KernelDispatchError::ResourceAffinityConflict(_)
    ));
}

/// audit-complet-cuda-hot-path-2026-09-08 P0-1, Correctif A test list item
/// "prepared plan device mismatch" -- the same invariant, checked through
/// `KernelDispatchPlan::from_prepared_node_execution`'s construction path
/// (a published Plan's binding), not only `from_selection`'s.
#[test]
fn kernel_dispatcher_revalidate_rejects_prepared_plan_device_mismatch() {
    let mut registry = KernelRegistry::new();
    for advertisement in ReferenceCpuProvider::new().kernel_advertisements() {
        registry
            .register_provider_advertisement(advertisement)
            .unwrap();
    }
    registry.set_provider_status(ProviderStatusSnapshot::from_health_report(
        ProviderHealthReport::new(
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            HealthState::Available,
        ),
    ));
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME));
    let (_a_id, a_resource) = reference_cpu_resource("revalidate-prepared-a", [2, 2]);
    let (_b_id, b_resource) = reference_cpu_resource("revalidate-prepared-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("revalidate-prepared-out", [2, 2]);
    let matmul_operator = OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra);
    let mut request =
        KernelSelectionRequest::new("revalidate-prepared-matmul", matmul_operator, affinity)
            .with_input(a_resource)
            .with_input(b_resource)
            .with_output(out_resource);
    let selection = registry.select(&request).unwrap();
    let candidate = selection
        .selected
        .expect("a compatible Reference CPU candidate should be selected");
    let advertisement = registry
        .active_advertisement(&candidate.kernel)
        .expect("just-selected candidate's advertisement must still be active")
        .clone();
    // Bound after the selection, which refuses a Device the Kernel is not on.
    request.affinity = request
        .affinity
        .with_device(DeviceBinding::new(DeviceId::new("gpu-0")));
    let prepared = PreparedPlanNodeExecution {
        graph_node: ExecutionNodeId::new("revalidate-prepared-node"),
        kernel: candidate.kernel.clone(),
        prepared_kernel: PreparedKernelIdAllocator::default().allocate(),
        prepared_kernel_generation: PreparedKernelGeneration::new(1),
        provider: candidate.provider.clone(),
        // Diverges from the request's own `affinity.device` (`gpu-0`)
        // above -- a published Plan binding naming the wrong Device for
        // this resource's declared affinity.
        device: Some(DeviceBinding::new(DeviceId::new("gpu-1"))),
        plan: PreparedExecutionPlanId::new("revalidate-prepared-plan")
            .expect("a simple ascii identifier is a valid Prepared Execution Plan id"),
        plan_generation: PreparedExecutionPlanGeneration::new(1),
    };
    let mut plan = KernelDispatchPlan::from_prepared_node_execution(
        KernelDispatchPlanId::new("revalidate-prepared-matmul-dispatch"),
        &request,
        &prepared,
        &advertisement,
        KernelInvocationId::new("revalidate-prepared-matmul-invocation"),
    )
    .expect("a compatible prepared node execution builds a valid dispatch plan");
    let error = KernelDispatcher::new()
        .revalidate(&registry, &mut plan)
        .unwrap_err();
    assert!(matches!(
        error,
        KernelDispatchError::ResourceAffinityConflict(_)
    ));
}

#[test]
fn tensor_lifecycle_rejects_declared_to_ready_skip() {
    let mut resource = tensor_resource_for_test("tensor-lifecycle-2");
    let error = resource
        .transition_to(TensorLifecycleState::Ready)
        .unwrap_err();
    assert!(matches!(error, TensorError::ResourceInvalid { .. }));
}

#[test]
fn operator_validate_invocation_rejects_aliasing_intent_without_in_place_support() {
    let spec = permissive_operator_spec(OperatorMemoryBehavior::pure());
    let output = contiguous_f32_tensor().with_aliasing_intent(TensorAliasingKind::InputOutputAlias);
    let error = spec
        .validate_invocation(&[contiguous_f32_tensor()], &[output], &BTreeMap::new())
        .unwrap_err();
    assert!(matches!(error, OperatorError::AliasingUnsupported { .. }));
}

#[test]
fn operator_validate_invocation_accepts_aliasing_intent_when_in_place_supported() {
    let memory = OperatorMemoryBehavior {
        supports_in_place: true,
        ..OperatorMemoryBehavior::pure()
    };
    let spec = permissive_operator_spec(memory);
    let output = contiguous_f32_tensor().with_aliasing_intent(TensorAliasingKind::InputOutputAlias);
    assert!(
        spec.validate_invocation(&[contiguous_f32_tensor()], &[output], &BTreeMap::new())
            .is_ok()
    );
}

#[test]
fn operator_validate_invocation_rejects_memory_class_conflict() {
    let memory = OperatorMemoryBehavior {
        requires_host_visible: true,
        ..OperatorMemoryBehavior::pure()
    };
    let spec = permissive_operator_spec(memory);
    let input = contiguous_f32_tensor().with_memory_class_intent(TensorMemoryClass::Device);
    let error = spec
        .validate_invocation(&[input], &[contiguous_f32_tensor()], &BTreeMap::new())
        .unwrap_err();
    assert!(matches!(
        error,
        OperatorError::MemoryBehaviorUnsupported { .. }
    ));
}

#[test]
fn operator_validate_invocation_rejects_mutation_of_immutable_input() {
    let memory = OperatorMemoryBehavior {
        mutates_input: true,
        ..OperatorMemoryBehavior::pure()
    };
    let spec = permissive_operator_spec(memory);
    let input = contiguous_f32_tensor().with_mutability_intent(TensorMutabilityKind::Immutable);
    let error = spec
        .validate_invocation(&[input], &[contiguous_f32_tensor()], &BTreeMap::new())
        .unwrap_err();
    assert!(matches!(
        error,
        OperatorError::MemoryBehaviorUnsupported { .. }
    ));
}

#[test]
fn model_instance_kernel_selection_policy_is_explicit() {
    let dynamic = KernelSelectionPolicy::Dynamic;
    assert!(!dynamic.is_pinned());

    let kernel = KernelId::new(
        ProviderBinding::new("conformance-provider"),
        "conformance-kernel",
        crate::CapabilityVersion::new(1, 0, 0),
        OperatorId::magnetar("matmul", 1, crate::OperatorFamily::LinearAlgebra),
        KernelOperatorVersionRange::exact(1),
        crate::KernelImplementationFamily::TestFixture,
    );
    let mut pinned = PinnedKernelSelection::new(kernel, "digest-pinned");
    assert!(pinned.validate().is_ok());
    pinned.prepared_generation = Some(3);
    pinned.qualification_profile = Some("baseline-correctness@1".into());
    let policy = KernelSelectionPolicy::Pinned(pinned);
    assert!(policy.is_pinned());

    let empty_digest = PinnedKernelSelection::new(
        KernelId::new(
            ProviderBinding::new("conformance-provider"),
            "conformance-kernel",
            crate::CapabilityVersion::new(1, 0, 0),
            OperatorId::magnetar("matmul", 1, crate::OperatorFamily::LinearAlgebra),
            KernelOperatorVersionRange::exact(1),
            crate::KernelImplementationFamily::TestFixture,
        ),
        "",
    );
    assert!(matches!(
        empty_digest.validate(),
        Err(ModelInstanceError::ModelInstancePolicyDenied)
    ));
}

#[test]
fn session_inherits_model_instance_kernel_policy_and_owns_no_native_kernel_state() {
    // Structural fact: `InferenceSession`'s fields (id, lifecycle, model,
    // tokenizer, generation_defaults, policy, memory, resources, operation,
    // affinity, correlation_id, timestamps, last_error) contain no
    // KernelSelectionPolicy, KernelId, PreparedKernelId, or native handle --
    // a Session has nothing to override, so it can only inherit.
    let policy = KernelSelectionPolicy::Pinned(PinnedKernelSelection::new(
        KernelId::new(
            ProviderBinding::new("conformance-provider"),
            "conformance-kernel",
            crate::CapabilityVersion::new(1, 0, 0),
            OperatorId::magnetar("matmul", 1, crate::OperatorFamily::LinearAlgebra),
            KernelOperatorVersionRange::exact(1),
            crate::KernelImplementationFamily::TestFixture,
        ),
        "digest-pinned",
    ));
    let inherited = session_kernel_policy_is_inherited(&policy);
    assert_eq!(inherited, &policy);
}

#[test]
fn selection_cache_invalidate_all_clears_every_entry() {
    let mut cache = SelectionCache::new();
    let key = SelectionCacheKey {
        operator: OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        provider: ProviderBinding::new("selection-policy-provider"),
        dtype: ComputeDType::Float32,
        layout: TensorLayoutKind::Contiguous,
        shape_bucket: "b1s128".into(),
        batch_bucket: "b1".into(),
        sequence_bucket: "s128".into(),
        generation_phase: Some(GenerationPhase::Decode),
        optimization_profile: OptimizationProfile::Latency,
        policy_version: KernelSelectionPolicyVersion(1),
    };
    cache.insert(key.clone(), selection_policy_identity("cached"));
    assert_eq!(cache.len(), 1);
    cache.invalidate_all(SelectionCacheInvalidationTrigger::PolicyChanged);
    assert!(cache.is_empty());
    assert!(cache.get(&key).is_none());
}

#[test]
fn apply_promotion_recommendation_only_promotes_the_registry_when_approved() {
    let kernel = selection_policy_kernel_id("promotable");
    let device = DeviceBinding::new(crate::DeviceId::new("selection-policy-device"));
    let mut allocator = PreparedKernelIdAllocator::default();
    let mut registry = KernelRegistry::new();
    let mut generation = PreparedKernel::new(
        allocator.allocate(),
        kernel.clone(),
        CompiledKernelArtifactId::from_digest("digest-selection-policy"),
        ProviderBinding::new("selection-policy-provider"),
        device,
        PreparedKernelGeneration::new(1),
    );
    generation.mark_ready().unwrap();
    let generation_id = generation.id;
    registry.register_prepared_kernel(generation);

    let candidate = selection_policy_identity("promotable");
    let denied = PromotionRecommendation {
        candidate: candidate.clone(),
        approved: false,
        reason: Some("hysteresis threshold not met".into()),
    };
    assert_eq!(
        apply_promotion_recommendation(&denied, &mut registry, generation_id),
        Err(KernelSelectionError::PromotionThresholdNotMet)
    );

    let approved = PromotionRecommendation {
        candidate,
        approved: true,
        reason: None,
    };
    assert!(apply_promotion_recommendation(&approved, &mut registry, generation_id).is_ok());
}

#[test]
fn apply_exploration_failure_action_only_rolls_back_for_trigger_rollback() {
    let kernel = selection_policy_kernel_id("exploring");
    let device = DeviceBinding::new(crate::DeviceId::new("selection-policy-device"));
    let mut allocator = PreparedKernelIdAllocator::default();
    let mut registry = KernelRegistry::new();

    let mut generation_one = PreparedKernel::new(
        allocator.allocate(),
        kernel.clone(),
        CompiledKernelArtifactId::from_digest("digest-exploring-v1"),
        ProviderBinding::new("selection-policy-provider"),
        device.clone(),
        PreparedKernelGeneration::new(1),
    );
    generation_one.mark_ready().unwrap();
    registry.register_prepared_kernel(generation_one.clone());
    registry
        .promote_generation(&kernel, generation_one.id)
        .unwrap();

    let mut generation_two = PreparedKernel::new(
        allocator.allocate(),
        kernel.clone(),
        CompiledKernelArtifactId::from_digest("digest-exploring-v2"),
        ProviderBinding::new("selection-policy-provider"),
        device,
        PreparedKernelGeneration::new(2),
    );
    generation_two.mark_ready().unwrap();
    registry.register_prepared_kernel(generation_two.clone());
    registry
        .promote_generation(&kernel, generation_two.id)
        .unwrap();

    // A bookkeeping-only action never touches the Registry.
    assert!(
        apply_exploration_failure_action(
            ExplorationFailureAction::MarkUnhealthy,
            &mut registry,
            &kernel,
        )
        .is_ok()
    );

    // Only `TriggerRollback` reaches `rollback_generation`, and it succeeds
    // because a previous generation is still retained and dispatchable.
    assert!(
        apply_exploration_failure_action(
            ExplorationFailureAction::TriggerRollback,
            &mut registry,
            &kernel,
        )
        .is_ok()
    );
}

#[test]
fn model_instance_definition_can_reference_a_kernel_selection_policy() {
    let mut definition = model_instance_definition();
    assert!(definition.kernel_selection_policy.is_none());
    definition.kernel_selection_policy = Some(KernelSelectionPolicyId::new("latency-profile-v1"));
    assert_eq!(
        definition
            .kernel_selection_policy
            .as_ref()
            .map(|id| id.as_str()),
        Some("latency-profile-v1")
    );
}
