//! The Reference CPU Provider with every value held "on the Device": its
//! executor answers every `read_tensor_value` with [`TensorValue::Opaque`],
//! as a device Provider (CUDA) does, and forwards everything else to the
//! Reference CPU executor. A Model Component's graph that runs here never
//! asks the engine for host bytes of an intermediate value, so it does not
//! fail on a device Provider for that reason. A head-wise `concat` that did
//! made DeepSeek fail at graph planning on CUDA.

pub mod expert_ranking;
pub mod prepared_kernels;

use magnetar_runtime::compute_types::TensorResourceId;
use magnetar_runtime::execution::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus,
};
use magnetar_runtime::kernel::{KernelAdvertisement, KernelInvocation, KernelResult};
use magnetar_runtime::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryError, MemoryManager,
};
use magnetar_runtime::operator::OperatorSpec;
use magnetar_runtime::packed_weight::{PackedWeight, PackedWeightWrite};
use magnetar_runtime::tensor::HostTensor;
use magnetar_runtime::{
    Device, KernelObservation, Provider, ProviderBinding, ProviderError, ProviderExecutionApi,
    ProviderExecutionError, ProviderExecutionErrorCode, ProviderExecutionPhase, ProviderHealth,
    ProviderMetadata, ProviderRegistry, REFERENCE_CPU_PROVIDER_NAME, ReferenceCpuProvider,
    TensorValue, TensorValueAdmissionError,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// See the module documentation.
pub struct ResidentReferenceCpuProvider {
    inner: ReferenceCpuProvider,
    executor: Arc<ResidentExecutor>,
}

/// What a test asks of a [`ResidentReferenceCpuProvider`] while a model runs
/// on it, and what it saw: failures at a chosen point of a step, and the
/// recurrent state each step stages.
#[derive(Default)]
pub struct ResidentProbe {
    fail_submission_in: AtomicU64,
    fail_state_copy_in: AtomicU64,
    record_states: AtomicBool,
    staged_states: Mutex<Vec<(String, Vec<u32>)>>,
}

/// The prefix of the resources the Runtime keeps recurrent state under.
const RECURRENT_STATE_PREFIX: &str = "recurrent.";

impl ResidentProbe {
    /// Fails the Kernel submission this many submissions from now (1 is the
    /// next one).
    pub fn fail_submission_in(&self, count: u64) {
        self.fail_submission_in.store(count, Ordering::SeqCst);
    }

    /// Refuses the copy of a recurrent state this many such copies from now
    /// (1 is the next one).
    pub fn fail_state_copy_in(&self, count: u64) {
        self.fail_state_copy_in.store(count, Ordering::SeqCst);
    }

    /// Whether a failure asked for has not happened yet.
    pub fn failure_is_pending(&self) -> bool {
        self.fail_submission_in.load(Ordering::SeqCst) > 0
            || self.fail_state_copy_in.load(Ordering::SeqCst) > 0
    }

    /// Keeps what each recurrent state copy holds from now on.
    pub fn record_states(&self) {
        self.record_states.store(true, Ordering::SeqCst);
    }

    /// The recurrent state copies since the last call: each resource and the
    /// bits of its values, in the order they were made.
    pub fn take_staged_states(&self) -> Vec<(String, Vec<u32>)> {
        std::mem::take(&mut self.staged_states.lock().expect("staged states"))
    }

    /// Counts `failure` down; whether this call is the one to fail.
    fn is_due(failure: &AtomicU64) -> bool {
        failure
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok_and(|left| left == 1)
    }
}

impl ResidentReferenceCpuProvider {
    pub fn new() -> Self {
        let inner = ReferenceCpuProvider::new();
        let executor = Arc::new(ResidentExecutor {
            inner: inner
                .execution_api()
                .expect("the Reference CPU Provider executes Kernels"),
            probe: Arc::default(),
        });
        Self { inner, executor }
    }

    /// What a test asks of this Provider and reads from it.
    pub fn probe(&self) -> Arc<ResidentProbe> {
        self.executor.probe.clone()
    }

    /// Whether the resource is held now.
    pub fn holds(&self, resource: &str) -> bool {
        self.executor
            .inner
            .resident_shape(&TensorResourceId::new(resource))
            .is_some()
    }
}

impl Default for ResidentReferenceCpuProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for ResidentReferenceCpuProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.inner.devices()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.executor.clone())
    }
}

/// The failure a test asked for.
fn requested_failure() -> ProviderExecutionError {
    ProviderExecutionError::new(
        ProviderExecutionErrorCode::ExecutionFailed,
        ProviderExecutionPhase::Submit,
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        None,
        "a test asked for this failure",
    )
}

/// The Reference CPU executor, with every value reported resident.
struct ResidentExecutor {
    inner: Arc<dyn ProviderExecutionApi>,
    probe: Arc<ResidentProbe>,
}

impl ProviderExecutionApi for ResidentExecutor {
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
        if ResidentProbe::is_due(&self.probe.fail_submission_in) {
            return Err(requested_failure());
        }
        self.inner
            .submit_kernel(advertisement, operator, invocation, memory)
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
    fn write_weight_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.inner.write_weight_tensor(id, tensor)
    }
    fn write_packed_weight_tensor(
        &self,
        id: TensorResourceId,
        weight: PackedWeight,
    ) -> Result<PackedWeightWrite, ProviderExecutionError> {
        self.inner.write_packed_weight_tensor(id, weight)
    }
    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.inner.read_tensor(id)
    }
    fn read_tensor_rows(
        &self,
        id: &TensorResourceId,
        first_row: u64,
        rows: u64,
    ) -> Option<HostTensor> {
        self.inner.read_tensor_rows(id, first_row, rows)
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
    /// The one difference from the Reference CPU: a value it holds is
    /// reported resident, never as host bytes.
    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.inner
            .read_tensor_value(id)
            .map(|_| TensorValue::Opaque)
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
    fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<bool, ProviderExecutionError> {
        self.inner.write_zeroed_tensor(id, shape)
    }
    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: magnetar_runtime::KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.inner
            .write_zeroed_kv_store(id, shape, precision, head_dimension)
    }
    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: magnetar_runtime::KvStorePrecision,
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
        if !to.as_str().starts_with(RECURRENT_STATE_PREFIX) {
            return self
                .inner
                .copy_tensor_admitted(memory, from, to, class, owner);
        }
        if ResidentProbe::is_due(&self.probe.fail_state_copy_in) {
            return Err(TensorValueAdmissionError::Provider(requested_failure()));
        }
        let allocation = self
            .inner
            .copy_tensor_admitted(memory, from, to.clone(), class, owner)?;
        if self.probe.record_states.load(Ordering::SeqCst) {
            let state = self.inner.read_tensor(&to).expect("the copy is held");
            self.probe
                .staged_states
                .lock()
                .expect("staged states")
                .push((
                    to.as_str().to_string(),
                    state.data.iter().map(|value| value.to_bits()).collect(),
                ));
        }
        Ok(allocation)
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
    fn select_greedy_column(
        &self,
        logits: &TensorResourceId,
        row: u64,
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Option<u64> {
        self.inner
            .select_greedy_column(logits, row, excluded, temperature)
    }
}
