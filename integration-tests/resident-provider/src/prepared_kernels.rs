//! The Reference CPU Provider with the preparation of another Provider: an
//! invocation of a prepared kernel runs as the built-in kernel of its operator.
//! It gives the integration tests a swap of precompiled kernels without a
//! Device.

use magnetar_runtime::compute_types::TensorResourceId;
use magnetar_runtime::execution::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus,
};
use magnetar_runtime::kernel::{KernelAdvertisement, KernelInvocation, KernelResult};
use magnetar_runtime::kernel_preparation::ProviderKernelPreparationApi;
use magnetar_runtime::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryError, MemoryManager,
};
use magnetar_runtime::operator::OperatorSpec;
use magnetar_runtime::tensor::HostTensor;
use magnetar_runtime::{
    Device, DeviceId, KernelObservation, KvStorePrecision, Provider, ProviderError,
    ProviderExecutionApi, ProviderExecutionError, ProviderHealth, ProviderHealthReport,
    ProviderMetadata, ProviderRegistry, ProviderStatusSnapshot, ReferenceCpuProvider, TensorValue,
    TensorValueAdmissionError,
};
use std::sync::Arc;

/// See the module documentation.
pub struct RunsPreparedKernels<P> {
    cpu: ReferenceCpuProvider,
    preparer: P,
    executor: Arc<RunsBuiltIn>,
}

impl<P: Provider> RunsPreparedKernels<P> {
    /// `preparer` names its kernels with `prefix`.
    pub fn new(preparer: P, prefix: &'static str) -> Self {
        let cpu = ReferenceCpuProvider::new();
        let executor = Arc::new(RunsBuiltIn {
            inner: cpu.execution_api().expect("the Reference CPU executes"),
            built_in: cpu.kernel_advertisements(),
            prefix,
        });
        Self {
            cpu,
            preparer,
            executor,
        }
    }
}

impl<P: Provider> Provider for RunsPreparedKernels<P> {
    fn metadata(&self) -> ProviderMetadata {
        self.cpu.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.cpu.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.cpu.health()
    }
    fn health_report(&self) -> ProviderHealthReport {
        self.cpu.health_report()
    }
    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.cpu.status_snapshot()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.cpu.devices()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.cpu.kernel_advertisements()
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        self.cpu.initialize()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.cpu.shutdown()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.executor.clone())
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        self.preparer.kernel_preparation_api()
    }
    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        self.preparer.free_memory_bytes(device)
    }
    fn supports_multi_step_decode(&self) -> bool {
        self.cpu.supports_multi_step_decode()
    }
}

/// The Reference CPU executor, but for the kernel of a prepared invocation.
struct RunsBuiltIn {
    inner: Arc<dyn ProviderExecutionApi>,
    built_in: Vec<KernelAdvertisement>,
    prefix: &'static str,
}

impl ProviderExecutionApi for RunsBuiltIn {
    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        if !invocation.kernel.name.starts_with(self.prefix) {
            return self
                .inner
                .submit_kernel(advertisement, operator, invocation, memory);
        }
        let built_in = self
            .built_in
            .iter()
            .find(|built_in| built_in.id.operator == invocation.operator)
            .expect("the Reference CPU implements the operator");
        let mut invocation = invocation.clone();
        invocation.kernel = built_in.id.clone();
        self.inner
            .submit_kernel(built_in, operator, &invocation, memory)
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
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        self.inner.stored_weight_bytes(id)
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
    fn kv_store_stored_bytes(
        &self,
        precision: KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        self.inner
            .kv_store_stored_bytes(precision, capacity, width, head_dimension, exact_rows)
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
