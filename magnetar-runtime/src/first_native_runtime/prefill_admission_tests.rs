//! Early prefill refusal on the Reference CPU (`govern-provider-tuning-and-host-memory`
//! task group B). A test Provider wraps the Reference CPU Provider and reports
//! a configurable free memory; everything else delegates unchanged.

use super::tests::*;
use super::*;
use crate::affinity::{ProviderHealth, ProviderStatusSnapshot};
use crate::device::{Device, DeviceDescriptor, DeviceId, DeviceMetadata, DeviceType};
use crate::kernel::KernelAdvertisement;
use crate::tuning_policy::TuningPolicy;
use crate::{Provider, ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry};
use std::sync::Arc;

/// A Device the prefill plan never names, listed by the same Provider.
const UNRELATED_DEVICE_ID: &str = "unrelated-accelerator:0";

/// A Reference CPU Provider whose Devices report `free` bytes of free memory
/// (`None` = unknown). `unrelated` adds one Device the plan does not use, with
/// that many free bytes. Every other method is the Reference CPU's own.
struct FreeMemoryProvider {
    inner: ReferenceCpuProvider,
    free: Option<u64>,
    unrelated: Option<u64>,
}

impl Provider for FreeMemoryProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }

    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }

    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }

    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.inner.status_snapshot()
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        let mut devices = self.inner.devices();
        if self.unrelated.is_some() {
            let metadata = DeviceMetadata::new(
                DeviceId::new(UNRELATED_DEVICE_ID),
                "Unrelated accelerator",
                DeviceType::Gpu,
                REFERENCE_CPU_PROVIDER_NAME,
            );
            devices.push(Arc::new(DeviceDescriptor::new(metadata)));
        }
        devices
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        self.inner.initialize()
    }

    fn shutdown(&self) -> Result<(), ProviderError> {
        self.inner.shutdown()
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.inner.execution_api()
    }

    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        if device.as_str() == UNRELATED_DEVICE_ID {
            self.unrelated
        } else {
            self.free
        }
    }
}

fn runtime_with(
    fixture: &E2eFixture,
    tuning: TuningPolicy,
    free: Option<u64>,
    unrelated: Option<u64>,
) -> Runtime {
    let config = RuntimeConfig {
        tuning,
        ..RuntimeConfig::default()
    };
    let mut runtime = Runtime::builder()
        .config(config)
        .register_provider(Arc::new(FreeMemoryProvider {
            inner: ReferenceCpuProvider::new(),
            free,
            unrelated,
        }))
        .model_execution_engine(Arc::new(E2eRuntimeModelExecutionEngine {
            fixture: fixture.clone(),
            kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            pending_kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            model_bound_instance: Arc::new(Mutex::new(None)),
            component_digest: None,
            forced_token: None,
            graph_cache: None,
            copy_based_kv: false,
            step_replay: StepReplay::default(),
            kv_pool: KvStorePool::default(),
        }))
        .trust_store(
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        )
        .build()
        .expect("Reference CPU provider registers cleanly");
    register_reference_cpu_prepared_kernels(&mut runtime);
    runtime
}

fn early_refusal() -> TuningPolicy {
    TuningPolicy {
        early_prefill_refusal: true,
        ..TuningPolicy::default()
    }
}

/// Runs one prompt's first step and returns the result together with the
/// Reference CPU's observation log, rendered so two logs compare by content.
fn first_step(
    free: Option<u64>,
    tuning: TuningPolicy,
) -> (
    Result<RuntimeModelExecutionStep, InferenceApiError>,
    String,
    String,
) {
    first_step_with_unrelated(free, None, tuning)
}

/// [`first_step`], with an extra Device of `unrelated` free bytes that the
/// prefill plan does not use.
fn first_step_with_unrelated(
    free: Option<u64>,
    unrelated: Option<u64>,
    tuning: TuningPolicy,
) -> (
    Result<RuntimeModelExecutionStep, InferenceApiError>,
    String,
    String,
) {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = runtime_with(&fixture, tuning, free, unrelated);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let observations = |runtime: &Runtime| {
        let provider = runtime
            .providers()
            .provider_names()
            .next()
            .expect("one provider")
            .to_owned();
        let api = runtime
            .providers()
            .provider(&provider)
            .and_then(|provider| provider.execution_api())
            .expect("execution api");
        format!("{:?}", api.observations())
    };
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "prefill-admission",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let before = observations(&runtime);
    let result =
        engine.execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill));
    let after = observations(&runtime);
    (result, before, after)
}

#[test]
fn a_prefill_that_cannot_fit_is_refused_before_its_first_layer() {
    // One byte of free memory: no non-empty pass fits 90 % of it.
    let (result, before, after) = first_step(Some(1), early_refusal());
    match result {
        Err(InferenceApiError::MemoryAdmissionFailed { reason }) => {
            assert!(reason.contains("before its first layer"), "{reason}");
            assert!(reason.contains("shortfall"), "{reason}");
        }
        other => panic!("expected a structured refusal, got {other:?}"),
    }
    assert_eq!(
        before, after,
        "a refused prefill must submit no kernel: the refusal precedes the first layer"
    );
}

#[test]
fn a_prefill_that_fits_is_admitted_and_runs_its_layers() {
    let (result, before, after) = first_step(Some(1 << 30), early_refusal());
    assert!(result.is_ok(), "a fitting prefill is admitted: {result:?}");
    assert_ne!(before, after, "an admitted prefill runs its kernels");
}

#[test]
fn unknown_free_memory_never_refuses() {
    let (result, _, _) = first_step(None, early_refusal());
    assert!(
        result.is_ok(),
        "unknown free memory must not refuse: {result:?}"
    );
}

#[test]
fn with_the_policy_off_a_small_device_is_not_refused_and_nothing_is_queried() {
    let (result, _, _) = first_step(Some(1), TuningPolicy::default());
    assert!(
        result.is_ok(),
        "the default policy keeps the prefill path unchanged: {result:?}"
    );
}

#[test]
fn the_prefill_plan_names_the_reference_cpu_device() {
    // Precondition of the tests below: the plan binds its nodes to the
    // Reference CPU Device, so the free memory of that Device is what counts.
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = runtime_with(&fixture, early_refusal(), Some(1 << 30), Some(1));
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let named = plans.prefill.node_bindings.iter().any(|binding| {
        binding.device.as_ref().is_some_and(|device| {
            device.id().as_str() == crate::reference_cpu::REFERENCE_CPU_DEVICE_ID
        })
    });
    assert!(named, "the prefill plan must name the Reference CPU Device");
}

#[test]
fn a_device_the_plan_does_not_use_never_refuses_a_prefill() {
    // The plan's Device has room. The other Device of the same Provider has
    // one byte free, but no node of the plan runs on it: it must not refuse.
    let (result, before, after) =
        first_step_with_unrelated(Some(1 << 30), Some(1), early_refusal());
    assert!(
        result.is_ok(),
        "an unused Device must not refuse the prefill: {result:?}"
    );
    assert_ne!(before, after, "an admitted prefill runs its kernels");
}

#[test]
fn the_plan_device_is_still_checked_when_an_unused_device_has_room() {
    // The converse: the plan's Device is short, the unused one has room.
    // Room elsewhere must not admit a prefill that cannot fit on its own Device.
    let (result, before, after) =
        first_step_with_unrelated(Some(1), Some(1 << 30), early_refusal());
    assert!(
        matches!(result, Err(InferenceApiError::MemoryAdmissionFailed { .. })),
        "the plan's own Device must still refuse: {result:?}"
    );
    assert_eq!(before, after, "a refused prefill submits no kernel");
}
