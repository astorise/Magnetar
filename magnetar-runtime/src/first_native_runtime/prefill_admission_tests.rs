//! Early prefill refusal on the Reference CPU (`govern-provider-tuning-and-host-memory`
//! task group B). A test Provider wraps the Reference CPU Provider and reports
//! a configurable free memory; everything else delegates unchanged.

use super::tests::*;
use super::*;
use crate::affinity::{ProviderHealth, ProviderStatusSnapshot};
use crate::device::{Device, DeviceDescriptor, DeviceId, DeviceMetadata, DeviceType};
use crate::execution::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionRequest,
    ProviderExecutionStatus,
};
use crate::kernel::{KernelAdvertisement, KernelInvocation, KernelObservation, KernelResult};
use crate::operator::OperatorSpec;
use crate::tuning_policy::TuningPolicy;
use crate::{Provider, ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

/// A Device the prefill plan never names, listed by the same Provider.
const UNRELATED_DEVICE_ID: &str = "unrelated-accelerator:0";

/// A Reference CPU Provider whose Devices report `free` bytes of free memory
/// (`None` = unknown). `unrelated` adds one Device the plan does not use, with
/// that many free bytes. Every other method is the Reference CPU's own.
struct FreeMemoryProvider {
    inner: ReferenceCpuProvider,
    free: Option<u64>,
    unrelated: Option<u64>,
    /// When set, the execution API measures resident activations.
    peak: Option<Arc<ActivationMeasure>>,
}

/// What the memory manager held of node outputs (`edge.*` resources: not
/// weights, KV or graph inputs) whenever a Kernel had just run.
#[derive(Default)]
struct ActivationMeasure {
    /// The most bytes of all live node outputs at once.
    live: AtomicU64,
    /// The live node outputs, by resource id, when each Kernel had run.
    by_kernel: std::sync::Mutex<BTreeMap<String, BTreeMap<String, u64>>>,
}

/// The Reference CPU's execution API, which records after each Kernel the
/// bytes of live node-output allocations, the highest of which is the
/// measured peak. Every call is the Reference CPU's own.
struct PeakMeasuringApi {
    inner: Arc<dyn ProviderExecutionApi>,
    peak: Arc<ActivationMeasure>,
}

impl ProviderExecutionApi for PeakMeasuringApi {
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        self.inner.stored_weight_bytes(id)
    }
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.inner.submit(request)
    }
    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        self.inner.status(handle)
    }
    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        self.inner.cancel(handle)
    }
    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.inner.complete(handle)
    }
    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.inner.release(handle)
    }
    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = self
            .inner
            .submit_kernel(advertisement, operator, invocation, memory)?;
        // The Kernel has run: its inputs are still live and its outputs admitted.
        let resident = |id: &TensorResourceId| -> u64 {
            memory
                .tensor_residency(id)
                .and_then(|residency| residency.allocation)
                .and_then(|id| memory.allocations().find(|allocation| allocation.id == id))
                .filter(|allocation| allocation.state == MemoryAllocationState::Active)
                .map_or(0, |allocation| allocation.request.size_bytes)
        };
        let live: u64 = memory
            .tensor_residencies()
            .filter(|residency| residency.tensor.as_str().starts_with("edge."))
            .map(|residency| resident(&residency.tensor))
            .sum();
        self.peak.live.fetch_max(live, AtomicOrdering::Relaxed);
        let snapshot = memory
            .tensor_residencies()
            .filter(|residency| residency.tensor.as_str().starts_with("edge."))
            .map(|residency| (residency.tensor.to_string(), resident(&residency.tensor)))
            .collect();
        self.peak
            .by_kernel
            .lock()
            .unwrap()
            .insert(invocation.id.as_str().to_string(), snapshot);
        Ok(handle)
    }
    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.inner.complete_kernel(handle)
    }
    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.inner.write_tensor(id, tensor)
    }
    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.inner.read_tensor(id)
    }
    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        self.inner.release_tensor(id)
    }
    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        self.inner.release_admitted_tensor(memory, id)
    }
    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        self.inner
            .write_tensor_admitted(memory, resource_id, tensor, class, owner)
    }
    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.inner.read_tensor_value(id)
    }
    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.inner.resident_shape(id)
    }
    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        self.inner.write_tensor_value(id, value)
    }
    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        self.inner
            .write_tensor_value_admitted(memory, resource_id, value, class, owner)
    }
    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        self.inner
            .copy_tensor_admitted(memory, from, to, class, owner)
    }
    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.inner
            .write_zeroed_kv_store(id, shape, precision, head_dimension)
    }
    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.inner.write_zeroed_kv_store_with_exact_head(
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        )
    }
    fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        self.inner.allocate_workspace(memory, size_bytes)
    }
    fn observations(&self) -> Vec<KernelObservation> {
        self.inner.observations()
    }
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
        if self.unrelated.is_none() {
            return self.inner.devices();
        }
        let unrelated = DeviceMetadata::new(
            DeviceId::new(UNRELATED_DEVICE_ID),
            "Unrelated accelerator",
            DeviceType::Gpu,
            REFERENCE_CPU_PROVIDER_NAME,
        );
        // With room for the weights, so that a load can place its layers.
        self.inner
            .devices()
            .iter()
            .map(|device| device.metadata().clone())
            .chain([unrelated])
            .map(|mut metadata| {
                metadata.memory_capacity = 1 << 30;
                Arc::new(DeviceDescriptor::new(metadata)) as Arc<dyn Device>
            })
            .collect()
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
        let inner = self.inner.execution_api()?;
        Some(match &self.peak {
            Some(peak) => Arc::new(PeakMeasuringApi {
                inner,
                peak: Arc::clone(peak),
            }),
            None => inner,
        })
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
    runtime_measuring(fixture, tuning, free, unrelated, None)
}

fn runtime_measuring(
    fixture: &E2eFixture,
    tuning: TuningPolicy,
    free: Option<u64>,
    unrelated: Option<u64>,
    peak: Option<Arc<ActivationMeasure>>,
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
            peak,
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

/// A prompt of `rows` tokens the fixture's vocabulary holds.
fn prompt_of(rows: usize) -> Vec<TokenId> {
    (0..rows).map(|row| 1 + (row % 2) as TokenId).collect()
}

/// What the first step of a prompt of `rows` tokens gave, with the bound the
/// Runtime computed for it and the peak the memory manager measured.
struct MeasuredPrefill {
    result: Result<RuntimeModelExecutionStep, InferenceApiError>,
    /// The activation peak of the busiest node on the Reference CPU Device.
    activations: crate::prefill_admission::ActivationPeak,
    /// The residual stream bound, which the check also takes.
    residual: u64,
    /// The most bytes of node outputs live at once.
    measured_peak: u64,
    /// The bytes of the busiest node's own inputs and outputs that were
    /// resident when its Kernel had run.
    measured_node: u64,
    /// The KV history the check counts on the Reference CPU Device.
    history: u64,
    /// The bytes of the KV stores resident after the pass.
    measured_history: u64,
}

/// How an engine keeps a request's KV history: in stores of the request's
/// rows, which the check counts, or in tensors copied at each step, which it
/// does not.
#[derive(Clone, Copy, Debug, PartialEq)]
enum History {
    InPlace,
    Copied,
}

impl History {
    fn engine(self, fixture: &E2eFixture) -> E2eRuntimeModelExecutionEngine {
        match self {
            Self::InPlace => new_kv_lifecycle_engine(fixture),
            Self::Copied => new_copy_based_kv_lifecycle_engine(fixture),
        }
    }
}

/// The bytes of the KV stores `runtime`'s memory manager holds.
fn resident_kv_stores(runtime: &Runtime) -> u64 {
    let memory = runtime.memory();
    memory
        .tensor_residencies()
        .filter(|residency| {
            residency.tensor.as_str().starts_with("kv.")
                && residency.tensor.as_str().ends_with(".store")
        })
        .filter_map(|residency| residency.allocation)
        .filter_map(|id| memory.allocations().find(|allocation| allocation.id == id))
        .map(|allocation| allocation.request.size_bytes)
        .sum()
}

impl MeasuredPrefill {
    /// The bound the check compares to the free memory: the residual stream
    /// with the history, or the activations when they are more.
    fn bound(&self) -> u64 {
        self.activations.bytes.max(self.residual + self.history)
    }
}

fn measured_prefill(
    rows: usize,
    free: Option<u64>,
    tuning: TuningPolicy,
    kept: History,
) -> MeasuredPrefill {
    let fixture = e2e_fixture().expect("fixture builds");
    let peak = Arc::new(ActivationMeasure::default());
    let mut runtime = runtime_measuring(&fixture, tuning, free, None, Some(Arc::clone(&peak)));
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = kept.engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "prefill-peak",
        None,
        &prompt_of(rows),
    )
    .unwrap();
    let mut plans =
        first_native_plans_for_prompt(&runtime, &fixture, &instance, rows as u64).unwrap();
    let graphs =
        CachedGraphs::new(first_native_component_graphs_for_prompt(&fixture, rows as u64).unwrap());
    let device = DeviceId::new(crate::reference_cpu::REFERENCE_CPU_DEVICE_ID);
    let history = engine
        .new_kv_history_bytes(
            &runtime,
            &request,
            &plans.prefill,
            &graphs,
            None,
            false,
            (rows + request.max_new_tokens) as u64,
        )
        .remove(&device)
        .unwrap_or(0);
    let activations =
        crate::prefill_admission::activation_peaks(&graphs.prefill, &plans.prefill, None)
            .remove(&device)
            .expect("the plan binds nodes to the Reference CPU Device");
    let residual = crate::prefill_admission::residual_stream_lower_bound(
        rows as u64,
        fixture.config.architecture.hidden_size,
    );
    let result =
        engine.execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill));
    // The edges of the node that sets the bound, as the memory manager held
    // them when that node's Kernel had run.
    let measured_node = graphs.prefill.nodes[&activations.node]
        .inputs
        .iter()
        .chain(&graphs.prefill.nodes[&activations.node].outputs)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .filter_map(|edge| {
            let kernel = format!("e2e-runtime-{}-invocation", activations.node);
            peak.by_kernel
                .lock()
                .unwrap()
                .get(&kernel)?
                .get(&format!("edge.{edge}"))
                .copied()
        })
        .sum();
    MeasuredPrefill {
        result,
        activations,
        residual,
        measured_peak: peak.live.load(AtomicOrdering::Relaxed),
        measured_node,
        history,
        measured_history: resident_kv_stores(&runtime),
    }
}

#[test]
fn the_activation_bound_never_exceeds_the_measured_peak() {
    // The memory manager's live node-output bytes after each Kernel of a real
    // prefill (inputs still live, outputs admitted) are a floor on the pass's
    // peak. The bound counts one node's activations at the narrowest width,
    // so it must sit at or below that figure.
    for rows in [1, 2, 3, 5, 8, 13] {
        let run = measured_prefill(rows, Some(1 << 30), early_refusal(), History::InPlace);
        assert!(run.result.is_ok(), "{rows} rows: {:?}", run.result.err());
        assert!(
            run.activations.bytes > 0,
            "{rows} rows: the bound says something"
        );
        assert!(
            run.activations.bytes <= run.measured_peak,
            "{rows} rows: bound {} above the measured peak {}",
            run.activations.bytes,
            run.measured_peak
        );
        // The bound counts a float at 2 bytes where the Reference CPU keeps
        // 4: the busiest node's edges, measured when its Kernel had run, are
        // exactly twice the bound, so the bound neither misses nor adds an edge.
        assert_eq!(
            run.measured_node,
            2 * run.activations.bytes,
            "{rows} rows: the node's measured edges against its bound"
        );
    }
}

#[test]
fn a_prompt_is_refused_just_under_the_bounds_threshold_and_admitted_just_above() {
    let kinds = [History::InPlace, History::Copied];
    for (rows, kept) in [2, 5, 13]
        .into_iter()
        .flat_map(|rows| kinds.map(|kind| (rows, kind)))
    {
        // A free figure F admits the pass when bound x 100 <= F x 90.
        let probe = measured_prefill(rows, None, early_refusal(), kept);
        assert_eq!(
            probe.history > 0,
            kept == History::InPlace,
            "{rows} rows, {kept:?}"
        );
        let bound = probe.bound();
        let admitted = (bound * 10).div_ceil(9);
        let refused = admitted - 1;

        let under = measured_prefill(rows, Some(refused), early_refusal(), kept);
        match under.result {
            Err(InferenceApiError::MemoryAdmissionFailed { reason }) => {
                assert!(reason.contains("before its first layer"), "{reason}");
                assert!(
                    reason.contains(crate::reference_cpu::REFERENCE_CPU_DEVICE_ID),
                    "{reason}"
                );
                assert!(
                    reason.contains(&format!("needs at least {bound} bytes")),
                    "{rows} rows, bound {bound}: {reason}"
                );
                assert!(
                    reason.contains(&format!("shortfall {} bytes", bound - refused * 90 / 100)),
                    "{reason}"
                );
                assert!(reason.contains("dominated by"), "{reason}");
            }
            other => panic!("{rows} rows at {refused} free: expected a refusal, got {other:?}"),
        }

        let over = measured_prefill(rows, Some(admitted), early_refusal(), kept);
        assert!(
            over.result.is_ok(),
            "{rows} rows at {admitted} free: {:?}",
            over.result.err()
        );
    }
}

#[test]
fn the_refusal_names_the_node_when_the_activations_dominate() {
    // The Reference CPU keeps 4 bytes per element and the fixture's feed
    // forward is wider than its hidden size, so for some length a node's
    // activations exceed the residual stream; the refusal must say which.
    let run = measured_prefill(13, None, early_refusal(), History::Copied);
    assert!(
        run.activations.bytes > run.residual,
        "the fixture should have a node above the residual stream: {} vs {}",
        run.activations.bytes,
        run.residual
    );
    let refused = measured_prefill(
        13,
        Some(run.bound() * 9 / 10 - 1),
        early_refusal(),
        History::Copied,
    );
    let Err(InferenceApiError::MemoryAdmissionFailed { reason }) = refused.result else {
        panic!("expected a refusal");
    };
    assert!(
        reason.contains(&format!(
            "dominated by node '{}' ({})",
            run.activations.node, run.activations.operator
        )),
        "{reason}"
    );
}

#[test]
fn the_history_counted_is_the_stores_the_prefill_creates() {
    for rows in [1, 2, 5, 13] {
        let run = measured_prefill(rows, Some(1 << 30), early_refusal(), History::InPlace);
        assert!(run.result.is_ok(), "{rows} rows: {:?}", run.result.err());
        assert!(
            run.history > 0,
            "{rows} rows: a history kept in place counts"
        );
        assert_eq!(run.history, run.measured_history, "{rows} rows");
        let copied = measured_prefill(rows, Some(1 << 30), early_refusal(), History::Copied);
        assert_eq!((copied.history, copied.measured_history), (0, 0));
    }
}

/// A request on the fixture with `new_tokens` tokens to generate, and what the
/// check needs to bound it.
struct BoundedRequest {
    runtime: Runtime,
    engine: E2eRuntimeModelExecutionEngine,
    request: GenerationRequest,
    plans: FirstNativePreparedPlans,
    graphs: CachedGraphs,
}

impl BoundedRequest {
    fn new(fixture: &E2eFixture, free: u64, new_tokens: usize) -> Self {
        let mut runtime = runtime_with(fixture, early_refusal(), Some(free), None);
        let instance =
            load_fixture_instance_with_weights(fixture, &mut runtime, &fixture.weights).unwrap();
        let mut request = kv_lifecycle_test_request(
            fixture,
            &runtime,
            &instance,
            "prefill-history",
            None,
            &prompt_of(2),
        )
        .unwrap();
        request.max_new_tokens = new_tokens;
        let plans = first_native_plans_for_prompt(&runtime, fixture, &instance, 2).unwrap();
        let graphs = first_native_component_graphs_for_prompt(fixture, 2).unwrap();
        Self {
            engine: new_kv_lifecycle_engine(fixture),
            runtime,
            request,
            plans,
            graphs: CachedGraphs::new(graphs),
        }
    }

    fn history(
        &self,
        placement: Option<&crate::layer_placement::LayerPlacement>,
        bucketed: bool,
    ) -> BTreeMap<DeviceId, u64> {
        self.engine.new_kv_history_bytes(
            &self.runtime,
            &self.request,
            &self.plans.prefill,
            &self.graphs,
            placement,
            bucketed,
            2 + self.request.max_new_tokens as u64,
        )
    }

    fn first_step(&mut self) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        self.engine.execute_generation_step(
            &mut self.runtime,
            &self.request,
            &[],
            Some(&mut self.plans.prefill),
        )
    }
}

#[test]
fn a_short_prompt_whose_answer_cannot_fit_is_refused_for_its_history() {
    let fixture = e2e_fixture().expect("fixture builds");
    // The prompt's own pass needs little: the same request with a short
    // answer runs.
    const FREE: u64 = 4096;
    let short = BoundedRequest::new(&fixture, FREE, 4).first_step();
    assert!(short.is_ok(), "{:?}", short.err());
    let mut long = BoundedRequest::new(&fixture, FREE, 1000);
    let history: u64 = long.history(None, false).values().sum();
    assert!(history > FREE);
    let Err(InferenceApiError::MemoryAdmissionFailed { reason }) = long.first_step() else {
        panic!("a history of {history} bytes cannot fit {FREE}");
    };
    assert!(
        reason.contains(&format!("dominated by the KV history of {history} bytes")),
        "{reason}"
    );
    assert_eq!(resident_kv_stores(&long.runtime), 0, "no store was created");
}

#[test]
fn a_history_the_pool_may_already_hold_is_not_counted() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut bounded = BoundedRequest::new(&fixture, 1 << 30, 4);
    let owned = bounded.history(None, false);
    assert!(owned.values().sum::<u64>() > 0);
    // A bucket's request takes a set of the pool when the pool can hold it,
    // and that set may be a free one.
    assert!(bounded.history(None, true).is_empty());
    // A set the pool cannot hold is the request's own.
    bounded.engine.kv_pool = KvStorePool::with_max_bytes(0);
    assert_eq!(bounded.history(None, true), owned);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn each_device_counts_the_history_of_the_layers_it_holds() {
    use crate::layer_placement::{LayerPlacement, LayerSegment};
    let fixture = two_layer_segment_test_fixture().expect("fixture builds");
    let bounded = BoundedRequest::new(&fixture, 1 << 30, 4);
    let (first, second) = (DeviceId::new("gpu:0"), DeviceId::new("gpu:1"));
    let segment = |device: &DeviceId, first_layer, end_layer| LayerSegment {
        device: device.clone(),
        first_layer,
        end_layer,
    };
    let whole: u64 = bounded.history(None, false).values().sum();
    let split = LayerPlacement::new(vec![segment(&first, 0, 1), segment(&second, 1, 2)], 2)
        .expect("two layers on two Devices");
    assert_eq!(
        bounded.history(Some(&split), false),
        BTreeMap::from([(first, whole / 2), (second.clone(), whole / 2)])
    );
    let together = LayerPlacement::single(second.clone(), 2);
    assert_eq!(
        bounded.history(Some(&together), false),
        BTreeMap::from([(second, whole)])
    );
}

#[test]
fn a_refusal_gives_back_the_pools_free_sets_before_it_stands() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut bounded = BoundedRequest::new(&fixture, 1, 4);
    let provider = ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME);
    let pool = bounded.engine.kv_pool.clone();
    pool.acquire("earlier", 16, KvPrecisions::default(), 512, provider);
    pool.release("earlier");
    assert_eq!(pool.held_bytes(), 512);
    let refused = bounded.first_step();
    assert!(
        matches!(
            refused,
            Err(InferenceApiError::MemoryAdmissionFailed { .. })
        ),
        "{refused:?}"
    );
    assert_eq!(pool.held_bytes(), 0, "the free set was given back first");
}

#[test]
fn a_policy_that_is_off_computes_no_bound() {
    // The bound is behind a closure that only runs once the policy is on.
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = runtime_with(&fixture, TuningPolicy::default(), Some(1), None);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let result = crate::prefill_admission::admit_runtime_prefill(
        &runtime,
        &plans.prefill,
        2,
        fixture.config.architecture.hidden_size,
        None,
        || panic!("the policy is off: nothing may be computed"),
    );
    assert!(result.is_ok());
}

#[test]
fn the_bound_of_a_graph_is_walked_once_per_plan() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = runtime_with(&fixture, early_refusal(), Some(1 << 30), None);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 4).unwrap();
    let graphs = CachedGraphs::new(first_native_component_graphs_for_prompt(&fixture, 4).unwrap());
    let first = graphs.prefill_activation_peaks(&plans.prefill, None);
    let second = graphs.prefill_activation_peaks(&plans.prefill, None);
    assert!(
        Arc::ptr_eq(&first, &second),
        "the second call reuses the walk"
    );
    assert!(!first.is_empty());
}

/// The first step of a prompt of `rows` tokens on a model whose graph cache
/// `spread` changed, as the load of a model on several Devices does. `free` is
/// what the plan's Device has, `other` what the other Device has.
fn spread_prefill(
    rows: usize,
    free: u64,
    other: u64,
    kept: History,
    spread: impl FnOnce(&ComponentGraphCache),
) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = runtime_with(&fixture, early_refusal(), Some(free), Some(other));
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let mut engine = kept.engine(&fixture);
    let cache = ComponentGraphCache::default();
    spread(&cache);
    let length = rows as u64;
    let graphs = first_native_component_graphs_for_prompt(&fixture, length).unwrap();
    let graphs = Arc::new(cache.prepare(&runtime, graphs, length).expect("graphs"));
    let provider = ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME);
    let mut plans = graphs
        .prepared_plans(&runtime, &instance, length, &provider)
        .unwrap();
    cache.insert(length, graphs);
    engine.graph_cache = Some(cache);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "prefill-spread",
        None,
        &prompt_of(rows),
    )
    .unwrap();
    engine.execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
}

/// Every layer on the Device the plan does not name.
fn all_on_the_other_device(cache: &ComponentGraphCache) {
    let layers = e2e_fixture()
        .expect("fixture builds")
        .config
        .architecture
        .layer_count;
    cache.set_layer_placement(Some(crate::layer_placement::LayerPlacement::single(
        DeviceId::new(UNRELATED_DEVICE_ID),
        layers as u32,
    )));
}

const ROOM: u64 = 1 << 30;

#[test]
fn a_device_that_holds_the_layers_is_checked_though_the_plan_names_another() {
    for (kept, part) in [
        (History::Copied, "dominated by node"),
        (History::InPlace, "dominated by the KV history"),
    ] {
        let refused = spread_prefill(13, ROOM, 1, kept, all_on_the_other_device);
        let Err(InferenceApiError::MemoryAdmissionFailed { reason }) = refused else {
            panic!("the Device of the layers has one byte free: {refused:?}");
        };
        assert!(reason.contains(UNRELATED_DEVICE_ID), "{reason}");
        assert!(reason.contains(part), "{reason}");
        // The Device the plan names holds no layer here.
        let admitted = spread_prefill(13, 1, ROOM, kept, all_on_the_other_device);
        assert!(admitted.is_ok(), "{:?}", admitted.err());
    }
}

#[test]
fn under_tensor_parallelism_only_the_residual_stream_is_counted() {
    let hidden = e2e_fixture()
        .expect("fixture builds")
        .config
        .architecture
        .hidden_size;
    let residual = crate::prefill_admission::residual_stream_lower_bound(13, hidden);
    // Room for the residual stream, not for the busiest node's activations nor
    // for the history.
    let free = (residual * 10).div_ceil(9);
    let tensor_parallel = |cache: &ComponentGraphCache| cache.set_tensor_parallel(true);
    for (kept, part) in [
        (History::Copied, "dominated by node"),
        (History::InPlace, "dominated by the KV history"),
    ] {
        let whole = spread_prefill(13, free, ROOM, kept, |_| {});
        let Err(InferenceApiError::MemoryAdmissionFailed { reason }) = whole else {
            panic!("one Device holds everything whole: {whole:?}");
        };
        assert!(reason.contains(part), "{reason}");
        let split = spread_prefill(13, free, ROOM, kept, tensor_parallel);
        assert!(split.is_ok(), "{:?}", split.err());
    }
    let short = spread_prefill(13, free - 1, ROOM, History::InPlace, tensor_parallel);
    let Err(InferenceApiError::MemoryAdmissionFailed { reason }) = short else {
        panic!("the residual stream is whole on each Device: {short:?}");
    };
    assert!(
        reason.contains("dominated by the residual stream"),
        "{reason}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn a_load_on_several_devices_keeps_the_placement_the_admission_reads() {
    let placed = |unrelated| {
        let (fixture, payload) = production_shaped_canonical_fixture();
        let trust =
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());
        let provider = Arc::new(FreeMemoryProvider {
            inner: ReferenceCpuProvider::new(),
            free: None,
            unrelated,
            peak: None,
        });
        let layers = fixture.config.architecture.layer_count as u32;
        let model = ProductionLoadedModel::load(fixture, &payload, trust, provider).unwrap();
        (model.graph_cache.layer_placement(), layers)
    };
    assert_eq!(placed(None).0, None, "one Device needs no placement");
    let (placement, layers) = placed(Some(ROOM));
    let placement = placement.expect("two Devices get a placement");
    // The one layer goes to the first Device.
    let first = DeviceId::new(crate::reference_cpu::REFERENCE_CPU_DEVICE_ID);
    let whole = crate::layer_placement::LayerPlacement::single(first, layers);
    assert_eq!(*placement, whole);
}
