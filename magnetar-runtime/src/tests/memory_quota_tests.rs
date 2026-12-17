use super::*;

/// `unify-provider-output-admission-and-residency` task 1.2/1.3:
/// `admit_kernel_output` is the Runtime-owned pre-admission helper a
/// dispatch caller uses to admit a Kernel output's *final* resource
/// identity before submission, under a caller-chosen owner, instead of
/// letting the Provider admit (and own) it itself.
#[test]
fn admit_kernel_output_replaces_and_releases_the_previous_allocation_for_the_same_id() {
    let mut manager = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(4096),
        ..MemoryManagerConfig::default()
    });
    let id = TensorResourceId::new("edge.layer0.attention.out");
    let descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([2, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    let affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new("cuda"));
    let owner = MemoryAllocationOwner::Session("cache-1".into());
    let placement = MemoryPlacement::Device(DeviceBinding::new(DeviceId::new("cuda:0")));

    let resource = manager
        .admit_kernel_output(
            id.clone(),
            &descriptor,
            placement.clone(),
            owner.clone(),
            affinity.clone(),
        )
        .unwrap();
    assert_eq!(resource.id, id);
    let first_allocation = manager.tensor_residency(&id).unwrap().allocation.unwrap();
    assert!(
        manager
            .allocations()
            .any(|allocation| allocation.id == first_allocation
                && allocation.state == MemoryAllocationState::Active)
    );

    // Re-admitting the same id with the same request (a later generation
    // step dispatching the same graph node) keeps the still-active
    // allocation: one allocation, not one per step.
    manager
        .admit_kernel_output(
            id.clone(),
            &descriptor,
            placement.clone(),
            owner.clone(),
            affinity.clone(),
        )
        .unwrap();
    assert_eq!(
        manager.tensor_residency(&id).unwrap().allocation,
        Some(first_allocation)
    );
    let active_for_owner = |manager: &MemoryManager| {
        manager
            .allocations()
            .filter(|allocation| {
                allocation.state == MemoryAllocationState::Active
                    && allocation.request.owner == owner
            })
            .count()
    };
    assert_eq!(active_for_owner(&manager), 1);

    // Re-admitting it with a different request (here a larger tensor) must
    // replace and release the previous allocation, not accumulate a second
    // one.
    let larger = TensorDescriptor::new(
        ShapeDescriptor::new([4, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    manager
        .admit_kernel_output(id.clone(), &larger, placement, owner.clone(), affinity)
        .unwrap();
    let second_allocation = manager.tensor_residency(&id).unwrap().allocation.unwrap();
    assert_ne!(first_allocation, second_allocation);
    assert!(
        !manager
            .allocations()
            .any(|allocation| allocation.id == first_allocation
                && allocation.state == MemoryAllocationState::Active),
        "the first allocation must no longer be Active after re-admission"
    );
    assert_eq!(active_for_owner(&manager), 1);
}

/// `unify-provider-output-admission-and-residency` task 2.4: an output
/// resource id a caller already admitted via `MemoryManager::
/// admit_kernel_output` (under a caller-chosen owner, e.g. `Session`) is
/// honored as-is by `execute_invocation_with_memory_manager` -- no second,
/// Provider-owned allocation, no overwritten residency.
#[test]
fn reference_cpu_honors_a_caller_pre_admitted_output_without_double_admitting() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (a_id, a_resource) = reference_cpu_resource("mm-preadmit-a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("mm-preadmit-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("mm-preadmit-out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 0.0, 0.0, 1.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );

    let owner = MemoryAllocationOwner::Session("preadmit-cache".into());
    let placement = MemoryPlacement::HostOrdinary;
    memory
        .admit_kernel_output(
            out_resource.resource.id.clone(),
            &out_resource.resource.descriptor,
            placement.clone(),
            owner,
            out_resource.resource.affinity.clone(),
        )
        .expect("caller pre-admission must succeed");
    assert_eq!(memory.allocations().count(), 1);

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-preadmitted"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource.clone());

    let result = executor.execute_invocation_with_memory_manager(
        advertisement,
        operator,
        &invocation,
        &mut memory,
    );
    assert_eq!(result.status, KernelResultStatus::Succeeded);

    // Still exactly one allocation -- the Provider did not admit a second,
    // Provider-owned allocation for the same resource id.
    assert_eq!(memory.allocations().count(), 1);
    let residency = memory
        .tensor_residency(&out_resource.resource.id)
        .expect("residency record must still exist");
    // The caller's own placement is preserved, not overwritten with the
    // Provider's own `ProviderOwnedOpaque` default.
    assert_eq!(residency.placement, placement);
    assert!(
        executor
            .read_tensor(&out_resource.resource.id)
            .is_some_and(|tensor| tensor.data == vec![1.0, 2.0, 3.0, 4.0]),
        "the Kernel must still have written its actual output into the pre-admitted resource id"
    );
}

#[test]
fn reference_cpu_denies_dispatch_when_output_admission_is_rejected() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    // A runtime byte budget too small for any tensor allocation to be admitted.
    let mut memory = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(1),
        ..MemoryManagerConfig::default()
    });

    let (a_id, a_resource) = reference_cpu_resource("mem-fail-a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("mem-fail-b", [2, 2]);
    let (out_id, out_resource) = reference_cpu_resource("mem-fail-out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [5.0, 6.0, 7.0, 8.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-memory-fail"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);

    let result = executor.execute_invocation_with_memory_manager(
        advertisement,
        operator,
        &invocation,
        &mut memory,
    );
    // Memory Admission Precedes Provider Materialization: when the declared
    // output cannot be admitted, the Kernel is never dispatched to the
    // Provider at all (no numerical work runs, no bytes are written).
    assert_eq!(result.status, KernelResultStatus::Failed);
    assert!(executor.read_tensor(&out_id).is_none());
    assert!(executor.observations().iter().any(
        |observation| observation.kind == KernelObservationKind::KernelMemoryFeasibilityFailed
    ));
    assert!(
        !executor
            .observations()
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelDispatchStarted)
    );
    assert!(memory.allocations().next().is_none());
}

/// Correctif 1: `write_tensor_admitted` (unlike plain `write_tensor`, which
/// takes no `MemoryManager` at all) SHALL reject a write whose byte size
/// cannot be admitted, before the Provider's storage is touched.
#[test]
fn reference_cpu_write_tensor_admitted_rejects_write_when_budget_exhausted() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(1),
        ..MemoryManagerConfig::default()
    });
    let id = TensorResourceId::new("admitted-write-oom");
    let result = executor.write_tensor_admitted(
        &mut memory,
        id.clone(),
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
        MemoryAllocationClass::Tensor,
        MemoryAllocationOwner::Session("test-session".into()),
    );
    assert!(
        result.is_err(),
        "write must be rejected under an exhausted budget"
    );
    assert!(
        executor.read_tensor(&id).is_none(),
        "a rejected admission must not materialize the tensor into Provider storage"
    );
    assert!(memory.allocations().next().is_none());
}

/// Correctif 1: writing to the *same* resource id twice through
/// `write_tensor_admitted` SHALL release the allocation the first write
/// admitted, not accumulate a second, independent one -- otherwise a
/// resource id a caller rewrites every generation step (first-native graph
/// edges, KV-pending writes) would grow the memory ledger unboundedly over
/// a long-running session even though Provider storage itself does not
/// grow (each write overwrites the same entry).
#[test]
fn reference_cpu_write_tensor_admitted_releases_previous_allocation_for_same_resource_id() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::default();
    let id = TensorResourceId::new("admitted-write-replaced");
    let owner = || MemoryAllocationOwner::Session("test-session".into());

    executor
        .write_tensor_admitted(
            &mut memory,
            id.clone(),
            reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .expect("first admitted write succeeds");
    let active_after_first = memory
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();
    assert_eq!(active_after_first, 1);

    executor
        .write_tensor_admitted(
            &mut memory,
            id.clone(),
            reference_cpu_host_tensor([2, 2], [5.0, 6.0, 7.0, 8.0]),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .expect("second admitted write to the same resource id succeeds");
    let active_after_second = memory
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();
    assert_eq!(
        active_after_second, 1,
        "the first write's allocation must be released when the second replaces it, \
         not left active alongside the new one"
    );
    assert_eq!(
        executor
            .read_tensor(&id)
            .expect("resource is still present")
            .data,
        vec![5.0, 6.0, 7.0, 8.0],
        "Provider storage must reflect the second write's value"
    );
}

/// A second copy to the same destination identity replaces (and releases)
/// the first, matching `write_tensor_admitted`'s own replacement
/// discipline -- the exact bounded-growth requirement the KV pending/
/// commit paths depend on.
#[test]
fn reference_cpu_copy_tensor_admitted_replaces_a_previous_allocation_at_the_same_destination() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::default();
    let source_id = TensorResourceId::new("copy-source-2");
    executor
        .write_tensor_admitted(
            &mut memory,
            source_id.clone(),
            reference_cpu_host_tensor([2], [1.0, 2.0]),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("source write succeeds");

    let dest_id = TensorResourceId::new("copy-destination-stable");
    executor
        .copy_tensor_admitted(
            &mut memory,
            &source_id,
            dest_id.clone(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("first copy succeeds");
    let active_after_first_copy = memory
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();

    for _ in 0..4 {
        executor
            .copy_tensor_admitted(
                &mut memory,
                &source_id,
                dest_id.clone(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test-session".into()),
            )
            .expect("repeated copy to the same destination succeeds");
    }
    let active_after_repeated_copies = memory
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();
    assert_eq!(
        active_after_repeated_copies, active_after_first_copy,
        "repeated copies to the same destination id must not accumulate allocations"
    );
}

#[test]
fn runtime_memory_quota_gates_instance_creation_and_is_off_by_default() {
    let manifest = sealed_creation_manifest();
    let architecture = sealed_creation_implementation;
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(architecture());
    let mut runtime = Runtime::builder()
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    let core = ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(core),
        &manifest,
    )
    .unwrap();
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);
    let residency = loaded.plan().expected_resident_bytes;
    assert!(residency > 1, "the fixture must have residency to account");

    // Off by default: no ledger, so nothing is gated.
    assert!(runtime.model_memory_quota().is_none());

    // A budget below the residency refuses creation and leaves nothing charged.
    runtime.enable_model_memory_quota(residency - 1).unwrap();
    assert_eq!(
        runtime.create_model_instance(&loaded, architecture(), affinity()),
        Err(ModelInstanceError::ModelInstanceMemoryPressure)
    );
    assert_eq!(runtime.model_memory_quota().unwrap().reserved_bytes(), 0);

    // A budget that fits admits the instance and charges its residency.
    runtime.enable_model_memory_quota(residency).unwrap();
    let instance = runtime
        .create_model_instance(&loaded, architecture(), affinity())
        .unwrap();
    let quota = runtime.model_memory_quota().unwrap();
    assert_eq!(quota.charged_of(&instance).unwrap(), residency);
    assert_eq!(quota.reserved_bytes(), residency);
}

/// With a budget that holds the model once, the load's own reservation has
/// already taken it. Instance creation must count that reservation as the
/// model's bytes, not demand a second model-sized allocation.
#[test]
fn quota_admission_counts_the_load_reservation_instead_of_a_second_copy() {
    let manifest = sealed_creation_manifest();
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);
    let residency = load_creation_model(&mut creation_runtime(None, &manifest), &manifest)
        .plan()
        .expected_resident_bytes;

    let mut runtime = creation_runtime(Some(residency), &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    runtime.enable_model_memory_quota(residency).unwrap();
    let instance = runtime
        .create_model_instance(&loaded, sealed_creation_implementation(), affinity())
        .expect("the budget holds the model once, which is all creation needs");
    let quota = runtime.model_memory_quota().unwrap();
    assert_eq!(quota.charged_of(&instance).unwrap(), residency);
}

/// A budget below the model's residency still refuses: loading cannot reserve
/// the model, and creation without a live reservation must fit on its own.
#[test]
fn quota_admission_still_refuses_a_model_that_exceeds_the_budget() {
    let manifest = sealed_creation_manifest();
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);
    let residency = load_creation_model(&mut creation_runtime(None, &manifest), &manifest)
        .plan()
        .expected_resident_bytes;

    let mut too_small = creation_runtime(Some(residency - 1), &manifest);
    let core = ModelLoadingRequest::new(ModelLoadingRequestId::new("load-2"), manifest.id.clone());
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(sealed_creation_implementation());
    assert!(
        load_model(
            &mut coordinator,
            &mut too_small,
            ModelLoadingApiRequest::new(core),
            &manifest,
        )
        .is_err(),
        "the load reservation itself does not fit"
    );

    let mut loaded = load_creation_model(&mut creation_runtime(None, &manifest), &manifest);
    loaded.allocation = None;
    too_small.enable_model_memory_quota(residency).unwrap();
    assert_eq!(
        too_small.create_model_instance(&loaded, sealed_creation_implementation(), affinity()),
        Err(ModelInstanceError::ModelInstanceMemoryPressure)
    );
    assert_eq!(too_small.model_memory_quota().unwrap().reserved_bytes(), 0);
}

/// A reused `LoadedModelContext` still carries the load's allocation snapshot
/// after its reservation was released by the first instance's creation. That
/// released reservation must not count as covering the model: with the runtime
/// budget refilled by other allocations, a second instance has no room and must
/// be refused, even though the separate model quota still has room for it.
#[test]
fn quota_admission_ignores_a_released_load_reservation_when_the_budget_is_full() {
    let manifest = sealed_creation_manifest();
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);
    let residency = load_creation_model(&mut creation_runtime(None, &manifest), &manifest)
        .plan()
        .expected_resident_bytes;

    let mut runtime = creation_runtime(Some(residency), &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    // The quota holds two instances, so only the runtime budget can refuse the second.
    runtime.enable_model_memory_quota(residency * 2).unwrap();
    runtime
        .create_model_instance(&loaded, sealed_creation_implementation(), affinity())
        .expect("the first instance is covered by the load reservation");
    let released = loaded
        .allocation
        .as_ref()
        .expect("the load took a reservation");
    assert!(
        !runtime.memory().is_live_allocation(released.id),
        "the first creation released the load reservation"
    );

    // Other allocations take the freed budget, leaving no room for the model.
    runtime
        .memory_mut()
        .allocate(MemoryAllocationRequest::new(
            MemoryAllocationClass::Tensor,
            residency,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::InferenceArtifact("test".into()),
        ))
        .unwrap();
    assert_eq!(
        runtime.create_model_instance(&loaded, sealed_creation_implementation(), affinity()),
        Err(ModelInstanceError::ModelInstanceMemoryPressure)
    );
    assert_eq!(
        runtime.model_memory_quota().unwrap().reserved_bytes(),
        residency,
        "only the first instance is charged"
    );
}

/// An adapter whose identity differs by `name`: adapter set identity is
/// digest-based, so each name gets its own digest.
fn quota_adapter(name: &str) -> crate::adapter::AdapterArtifact {
    let hash = name.bytes().fold(0u64, |acc, byte| {
        acc.wrapping_mul(131).wrapping_add(u64::from(byte))
    });
    let mut adapter = crate::adapter::tests::artifact();
    adapter.id = crate::adapter::AdapterArtifactId::new(
        crate::adapter::AdapterName::new(name).unwrap(),
        crate::adapter::AdapterRevision::new("r1").unwrap(),
        crate::adapter::AdapterDigest::parse(format!("sha256:{hash:064x}")).unwrap(),
    );
    adapter
}

/// A Ready Model Instance on a quota-enabled Runtime, with `headroom` bytes of
/// quota beyond its residency for adapters and caches.
fn ready_instance_with_headroom(headroom: u64) -> (Runtime, ModelInstanceId, u64) {
    let manifest = sealed_creation_manifest();
    let residency = load_creation_model(&mut creation_runtime(None, &manifest), &manifest)
        .plan()
        .expected_resident_bytes;
    let mut runtime = creation_runtime(None, &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    runtime
        .enable_model_memory_quota(residency + headroom)
        .unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            sealed_creation_implementation(),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();
    runtime
        .reserve_model_memory_quota(&instance, headroom)
        .unwrap();
    runtime.model_instances_mut().mark_ready(&instance).unwrap();
    (runtime, instance, residency)
}

/// F06/F08 on the Runtime: adapter bytes count against the owning Model
/// Instance's quota, an eviction frees them, and release or retire credits
/// them back. Off by default: with no pool enabled, nothing is attached.
#[test]
fn runtime_adapter_slots_charge_the_model_quota_and_eviction_releases_it() {
    let (mut runtime, instance, residency) = ready_instance_with_headroom(100);
    let session = InferenceSessionId::new("adapter-session").unwrap();
    let first = quota_adapter("lora-first");
    let second = quota_adapter("lora-second");

    // Off by default.
    assert_eq!(
        runtime.attach_model_adapter(&instance, &first, 40, &session),
        Err(crate::adapter_slots::AdapterSlotError::UnknownModel(
            instance.clone()
        ))
    );

    runtime
        .enable_model_adapter_slots(
            &instance,
            crate::adapter::tests::base(),
            crate::adapter_slots::AdapterSlotPoolConfig {
                max_slots: 1,
                adapter_byte_budget: None,
            },
        )
        .unwrap();

    // Activation counts in the quota.
    let lease = runtime
        .attach_model_adapter(&instance, &first, 40, &session)
        .unwrap();
    let quota = runtime.model_memory_quota().unwrap();
    assert_eq!(
        quota
            .keyed_charge_of(
                &instance,
                &crate::model_instance_quota::ModelCharge::AdapterPool
            )
            .unwrap(),
        40
    );
    assert_eq!(quota.charged_of(&instance).unwrap(), residency + 40);

    // An idle adapter stays resident and charged after its lease is released.
    runtime
        .release_model_adapter_lease(&instance, lease.id)
        .unwrap();
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        residency + 40
    );

    // Evicting it for a second adapter frees its bytes: the charge is the
    // resident set, not the sum of every adapter ever attached.
    let second_lease = runtime
        .attach_model_adapter(&instance, &second, 60, &session)
        .unwrap();
    let pool = runtime.model_adapter_slots(&instance).unwrap();
    assert!(!pool.is_resident(&first.id));
    assert!(pool.is_resident(&second.id));
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        residency + 60
    );

    // A refused attach changes nothing: the second adapter stays resident and
    // charged, and the pool is untouched.
    let oversized = quota_adapter("lora-oversized");
    runtime
        .release_model_adapter_lease(&instance, second_lease.id)
        .unwrap();
    assert!(matches!(
        runtime.attach_model_adapter(&instance, &oversized, 500, &session),
        Err(crate::adapter_slots::AdapterSlotError::ModelQuotaExceeded { .. })
    ));
    assert!(
        runtime
            .model_adapter_slots(&instance)
            .unwrap()
            .is_resident(&second.id)
    );
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        residency + 60
    );

    // Retiring the idle adapter credits its bytes back.
    runtime.retire_model_adapter(&instance, &second.id).unwrap();
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        residency
    );
}
