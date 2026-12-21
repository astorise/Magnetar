//! Unit tests for the parent module.
//!
//! Shared mock executors and fixtures live in `first_native_runtime/tests.rs`.

use super::super::tests::*;
use super::*;
use crate::device::{DeviceDescriptor, DeviceMetadata, DeviceType};

#[test]
fn e2e_first_native_generation_requires_ready_model_instance() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_first_native_generation_requires_ready_model_instance(&fixture)
        .expect("non-ready model instance is rejected");
}

#[test]
fn e2e_missing_prepared_plan_fails_closed() {
    check_missing_prepared_plan_fails_closed().expect("missing prepared plan is rejected");
}

#[test]
fn e2e_invalidated_prepared_plan_rejects_new_work() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_invalidated_prepared_plan_rejects_new_work(&fixture)
        .expect("invalidated prepared plan is rejected");
}

#[test]
fn e2e_stale_plan_outside_policy_fails_closed() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_stale_plan_outside_policy_fails_closed(&fixture)
        .expect("plan stale outside its rebuild policy is rejected");
}

fn default_host_edge() -> TensorEdge {
    let descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([1, 4]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    TensorEdge::new(TensorEdgeId::new("edge.x"), descriptor)
}

#[test]
fn kernel_memory_class_for_edge_uses_provider_capabilities_not_name() {
    let mut runtime = Runtime::builder().build().unwrap();

    // Custom host-memory provider advertising DeviceType::Cpu + Host.
    let host_name = "magnetar:provider/custom-host";
    let mut host_provider = crate::tests::TestProvider::new(host_name);
    let mut host_meta = DeviceMetadata::new(
        DeviceId::new("custom-host:0"),
        "Custom Host",
        DeviceType::Cpu,
        host_name,
    );
    host_meta
        .memory_class_support
        .insert(KernelMemoryClass::Host);
    host_provider
        .devices
        .push(Arc::new(DeviceDescriptor::new(host_meta)));
    runtime.register_provider(Arc::new(host_provider)).unwrap();

    // Custom unified-memory provider with no device descriptor, only kernel ads.
    let unified_name = "magnetar:provider/custom-unified";
    let mut unified_provider = crate::tests::TestProvider::new(unified_name);
    unified_provider.kernel_advertisements.push(
        KernelAdvertisement::new(test_kernel_id(unified_name, "matmul"))
            .with_memory_classes([KernelMemoryClass::Unified]),
    );
    runtime
        .register_provider(Arc::new(unified_provider))
        .unwrap();

    // Custom GPU provider advertising DeviceType::Gpu + Device.
    let gpu_name = "magnetar:provider/custom-gpu";
    let mut gpu_provider = crate::tests::TestProvider::new(gpu_name);
    let mut gpu_meta = DeviceMetadata::new(
        DeviceId::new("custom-gpu:0"),
        "Custom GPU",
        DeviceType::Gpu,
        gpu_name,
    );
    gpu_meta
        .memory_class_support
        .insert(KernelMemoryClass::Device);
    gpu_provider
        .devices
        .push(Arc::new(DeviceDescriptor::new(gpu_meta)));
    runtime.register_provider(Arc::new(gpu_provider)).unwrap();

    let host_edge = default_host_edge();
    assert_eq!(
        kernel_memory_class_for_edge(&runtime, &host_edge, &ProviderBinding::new(host_name)),
        KernelMemoryClass::Host
    );
    assert_eq!(
        kernel_memory_class_for_edge(&runtime, &host_edge, &ProviderBinding::new(unified_name)),
        KernelMemoryClass::Unified
    );
    assert_eq!(
        kernel_memory_class_for_edge(&runtime, &host_edge, &ProviderBinding::new(gpu_name)),
        KernelMemoryClass::Device
    );

    // Explicit edge residency and allocation class constraints still win.
    let mut device_edge = default_host_edge();
    device_edge.residency = TensorResidencyConstraint::Device;
    assert_eq!(
        kernel_memory_class_for_edge(&runtime, &device_edge, &ProviderBinding::new(host_name)),
        KernelMemoryClass::Device
    );
    let mut pinned_edge = default_host_edge();
    pinned_edge.memory_class = MemoryAllocationClass::HostPinned;
    assert_eq!(
        kernel_memory_class_for_edge(&runtime, &pinned_edge, &ProviderBinding::new(gpu_name)),
        KernelMemoryClass::PinnedHost
    );
}
