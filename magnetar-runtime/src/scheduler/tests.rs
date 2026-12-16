//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::affinity::ProviderBinding;

use crate::affinity::{
    CapabilityBinding, CapabilityHealth, DeviceBinding, DeviceHealth, HealthState,
    HealthTimeToLive, HealthTimestamp, ProviderHealth, ProviderHealthReport,
    ProviderLifecycleState, ProviderReadinessState, ProviderStatusSnapshot,
};
use crate::capability::{Capability, CapabilityId};
use crate::compute::{
    COMPUTE_CAPABILITY_VERSION, ComputeDType, ComputeGraph, ComputeGraphId, ComputeLayout,
    ComputeNode, ComputeNodeId, ComputeNodeOutput, ComputeOperationDescriptor,
    ComputeOperationFamily, ComputeOperationSupport, ComputeOutput, ComputeOutputId,
    ComputeValueRef, DTypeDescriptor, ShapeDescriptor, TensorDescriptor, compute_capability,
};
use crate::device::{Device, DeviceId};
use crate::kernel::KernelAdvertisement;
use crate::observability::RuntimeEventKind;
use crate::provider::{
    Provider, ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry,
};
use crate::runtime::Runtime;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
#[test]
fn provider_execution_diagnostics_redact_native_details() {
    let diagnostic = ProviderExecutionDiagnostic::new(
        ProviderBinding::new("provider"),
        ProviderExecutionPhase::Submit,
    )
    .with_detail("backend handle=0xdeadbeef");

    assert_eq!(
        diagnostic.detail.as_deref(),
        Some("[redacted backend diagnostic]")
    );
}

fn provider_with_capabilities(
    name: &str,
    capabilities: impl IntoIterator<Item = Capability>,
) -> TestProvider {
    let mut provider = TestProvider::new(name);
    provider.metadata.capabilities.extend(capabilities);
    provider
}

struct TestProvider {
    metadata: ProviderMetadata,
    initialized: AtomicBool,
    shut_down: AtomicBool,
    fail_initialization: bool,
    health: ProviderHealth,
    status_snapshot: Option<ProviderStatusSnapshot>,
    capability_health: BTreeMap<CapabilityId, HealthState>,
    devices: Vec<Arc<dyn Device>>,
    execution_api: Option<Arc<dyn ProviderExecutionApi>>,
    kernel_advertisements: Vec<KernelAdvertisement>,
}

impl TestProvider {
    fn new(name: &str) -> Self {
        Self {
            metadata: ProviderMetadata::new(name, "1", "test", "test"),
            initialized: AtomicBool::new(false),
            shut_down: AtomicBool::new(false),
            fail_initialization: false,
            health: ProviderHealth::Available,
            status_snapshot: None,
            capability_health: BTreeMap::new(),
            devices: Vec::new(),
            execution_api: None,
            kernel_advertisements: Vec::new(),
        }
    }
}

impl Provider for TestProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.kernel_advertisements.clone()
    }
    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }
    fn health(&self) -> ProviderHealth {
        self.health
    }
    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.status_snapshot
            .clone()
            .unwrap_or_else(|| ProviderStatusSnapshot::from_health_report(self.health_report()))
    }
    fn capability_health(&self, capability: &CapabilityBinding) -> Option<CapabilityHealth> {
        Some(CapabilityHealth::new(
            ProviderBinding::new(&self.metadata.name),
            capability.clone(),
            self.capability_health
                .get(capability.id())
                .copied()
                .unwrap_or(self.health),
        ))
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        if self.fail_initialization {
            return Err(ProviderError::Lifecycle("unavailable".into()));
        }
        self.initialized.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.devices.clone()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.shut_down.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.execution_api.clone()
    }
}

#[test]
fn scheduler_completion_exposes_terminal_result_without_native_handles() {
    let mut provider = provider_with_capabilities("portable-compute", [compute_capability()]);
    provider.metadata.compute_operation_support.insert(
        ComputeOperationFamily::Elementwise,
        ComputeOperationSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense]),
    );
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let graph = ComputeGraph::new(ComputeGraphId::new("completed"))
        .with_node(
            ComputeNode::new(
                ComputeNodeId::new("node"),
                ComputeOperationDescriptor::new(ComputeOperationFamily::Elementwise)
                    .with_dtype(ComputeDType::Float32)
                    .with_layout(ComputeLayout::Dense),
            )
            .with_output(ComputeNodeOutput::new(
                ComputeOutputId::new("out"),
                descriptor,
            )),
        )
        .with_output(ComputeOutput::new(
            ComputeOutputId::new("result"),
            ComputeValueRef::NodeOutput {
                node: ComputeNodeId::new("node"),
                output: ComputeOutputId::new("out"),
            },
        ));
    let plan = runtime.plan_compute_execution(&graph).unwrap();
    let mut scheduler = runtime.scheduler(1);
    let operation = scheduler.schedule(&runtime, plan).unwrap();

    scheduler.submit_next(&runtime).unwrap();
    scheduler.complete(operation).unwrap();

    let result = scheduler.result(operation).unwrap();
    assert_eq!(result.state, SchedulingState::Completed);
    assert_eq!(result.outputs.len(), 1);
    assert!(result.error.is_none());
}

#[test]
fn scheduler_interrupts_when_provider_is_unavailable_before_submission() {
    let mut healthy = provider_with_capabilities("portable-compute", [compute_capability()]);
    healthy.metadata.compute_operation_support.insert(
        ComputeOperationFamily::Elementwise,
        ComputeOperationSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense]),
    );
    let planning_runtime = Runtime::builder()
        .register_provider(Arc::new(healthy))
        .build()
        .unwrap();
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let graph = ComputeGraph::new(ComputeGraphId::new("interrupted")).with_node(
        ComputeNode::new(
            ComputeNodeId::new("node"),
            ComputeOperationDescriptor::new(ComputeOperationFamily::Elementwise)
                .with_dtype(ComputeDType::Float32)
                .with_layout(ComputeLayout::Dense),
        )
        .with_output(ComputeNodeOutput::new(
            ComputeOutputId::new("out"),
            descriptor,
        )),
    );
    let plan = planning_runtime.plan_compute_execution(&graph).unwrap();
    let mut unavailable = provider_with_capabilities("portable-compute", [compute_capability()]);
    unavailable.metadata.compute_operation_support.insert(
        ComputeOperationFamily::Elementwise,
        ComputeOperationSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense]),
    );
    unavailable.health = ProviderHealth::Unavailable;
    let submission_runtime = Runtime::builder()
        .register_provider(Arc::new(unavailable))
        .build()
        .unwrap();
    let mut scheduler = submission_runtime.scheduler(1);
    let operation = scheduler.schedule(&submission_runtime, plan).unwrap();

    assert!(matches!(
        scheduler.submit_next(&submission_runtime),
        Err(SchedulerError::ProviderUnavailable(provider))
            if provider.as_str() == "portable-compute"
    ));
    assert_eq!(
        scheduler.operation(operation).unwrap().state(),
        SchedulingState::Interrupted
    );
}

#[test]
fn provider_status_observations_cover_all_status_dimensions() {
    let mut report =
        ProviderHealthReport::new(ProviderBinding::new("provider-a"), HealthState::Draining);
    report.timestamp = Some(HealthTimestamp::unix_millis(10));
    report.time_to_live = Some(HealthTimeToLive::millis(5));
    report.devices.push(DeviceHealth::new(
        ProviderBinding::new("provider-a"),
        DeviceBinding::new(DeviceId::new("gpu:0")),
        HealthState::Available,
    ));
    report.capabilities.push(CapabilityHealth::new(
        ProviderBinding::new("provider-a"),
        CapabilityBinding::new(compute_capability().id, COMPUTE_CAPABILITY_VERSION),
        HealthState::Available,
    ));
    let mut snapshot = ProviderStatusSnapshot::from_health_report(report);
    snapshot.lifecycle = ProviderLifecycleState::Draining;
    snapshot.readiness = ProviderReadinessState::Draining;
    snapshot.in_flight_operations = 0;

    let events =
        runtime_events_for_provider_status(&snapshot, Some(HealthTimestamp::unix_millis(16)));
    let kinds = events
        .iter()
        .map(|event| event.kind.clone())
        .collect::<BTreeSet<_>>();

    assert!(kinds.contains(&RuntimeEventKind::ProviderLifecycleChanged));
    assert!(kinds.contains(&RuntimeEventKind::ProviderHealthChanged));
    assert!(kinds.contains(&RuntimeEventKind::ProviderReadinessChanged));
    assert!(kinds.contains(&RuntimeEventKind::ProviderPressureChanged));
    assert!(kinds.contains(&RuntimeEventKind::ProviderAdmissionChanged));
    assert!(kinds.contains(&RuntimeEventKind::ProviderStatusStale));
    assert!(kinds.contains(&RuntimeEventKind::ProviderDrainStarted));
    assert!(kinds.contains(&RuntimeEventKind::ProviderDrainCompleted));
    assert!(kinds.contains(&RuntimeEventKind::DeviceStatusChanged));
    assert!(kinds.contains(&RuntimeEventKind::CapabilityStatusChanged));
}

fn overlap_runtime() -> Runtime {
    let mut provider = provider_with_capabilities("portable-compute", [compute_capability()]);
    provider.metadata.compute_operation_support.insert(
        ComputeOperationFamily::Elementwise,
        ComputeOperationSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense]),
    );
    Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap()
}

fn elementwise_plan(runtime: &Runtime, name: &str) -> ComputeExecutionPlan {
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let graph = ComputeGraph::new(ComputeGraphId::new(name))
        .with_node(
            ComputeNode::new(
                ComputeNodeId::new("node"),
                ComputeOperationDescriptor::new(ComputeOperationFamily::Elementwise)
                    .with_dtype(ComputeDType::Float32)
                    .with_layout(ComputeLayout::Dense),
            )
            .with_output(ComputeNodeOutput::new(
                ComputeOutputId::new("out"),
                descriptor,
            )),
        )
        .with_output(ComputeOutput::new(
            ComputeOutputId::new("result"),
            ComputeValueRef::NodeOutput {
                node: ComputeNodeId::new("node"),
                output: ComputeOutputId::new("out"),
            },
        ));
    runtime.plan_compute_execution(&graph).unwrap()
}

#[test]
fn overlap_scheduling_is_off_by_default() {
    let runtime = overlap_runtime();
    let mut scheduler = runtime.scheduler(4);
    let a = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "a"))
        .unwrap();
    let b = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "b"))
        .unwrap();

    assert!(!scheduler.overlap_scheduling_enabled());
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(a));
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(b));
    assert!(scheduler.overlap_events().is_none());
    assert!(!scheduler.overlap_observed());
}

#[test]
fn overlap_gates_successor_until_completion_barrier_and_prepares_during_flight() {
    let runtime = overlap_runtime();
    let mut scheduler = runtime.scheduler(4).with_overlap_scheduling();
    let a = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "a"))
        .unwrap();
    let b = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "b"))
        .unwrap();

    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(a));
    // Successor is prepared but withheld until `a` reaches its barrier.
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), None);
    scheduler.complete(a).unwrap();
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(b));
    scheduler.complete(b).unwrap();

    assert!(scheduler.overlap_observed());
    assert_eq!(
        scheduler.result(b).unwrap().state,
        SchedulingState::Completed
    );
}

#[test]
fn overlap_scheduling_preserves_results_of_direct_submission() {
    let run = |overlap: bool| {
        let runtime = overlap_runtime();
        let mut scheduler = if overlap {
            runtime.scheduler(4).with_overlap_scheduling()
        } else {
            runtime.scheduler(4)
        };
        let ids: Vec<_> = ["a", "b", "c"]
            .into_iter()
            .map(|name| {
                scheduler
                    .schedule(&runtime, elementwise_plan(&runtime, name))
                    .unwrap()
            })
            .collect();
        let mut results = Vec::new();
        for _ in &ids {
            let id = scheduler
                .submit_next(&runtime)
                .unwrap()
                .expect("operation is submitted");
            scheduler.complete(id).unwrap();
            let result = scheduler.result(id).unwrap();
            // Execution context ids come from a process-wide counter, so the
            // comparison keys on output identity and descriptor only.
            let outputs: Vec<_> = result
                .outputs
                .iter()
                .map(|output| (output.id.clone(), output.descriptor.clone()))
                .collect();
            results.push((result.state, outputs, result.error.clone()));
        }
        results
    };

    let direct = run(false);
    assert_eq!(direct.len(), 3);
    assert_eq!(run(true), direct);
}

#[test]
fn overlap_failure_fences_successor_until_resolved() {
    let runtime = overlap_runtime();
    let mut scheduler = runtime.scheduler(4).with_overlap_scheduling();
    let a = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "a"))
        .unwrap();
    let b = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "b"))
        .unwrap();

    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(a));
    scheduler.fail(a, "device fault").unwrap();
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), None);
    assert!(scheduler.resolve_overlap_failure());
    assert!(!scheduler.resolve_overlap_failure());
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(b));
}

#[test]
fn overlap_cancelled_prepared_successor_is_never_submitted() {
    let runtime = overlap_runtime();
    let mut scheduler = runtime.scheduler(4).with_overlap_scheduling();
    let a = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "a"))
        .unwrap();
    let b = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "b"))
        .unwrap();
    let c = scheduler
        .schedule(&runtime, elementwise_plan(&runtime, "c"))
        .unwrap();

    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(a));
    scheduler.cancel(b).unwrap();
    scheduler.complete(a).unwrap();
    assert_eq!(scheduler.submit_next(&runtime).unwrap(), Some(c));
}
