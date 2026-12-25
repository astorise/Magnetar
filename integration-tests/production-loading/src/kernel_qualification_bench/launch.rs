//! One Kernel launch through a Provider's execution boundary.

use magnetar_runtime::affinity::{FallbackClass, ResourceAffinity};
use magnetar_runtime::kernel::{
    KernelAdvertisement, KernelInvocation, KernelInvocationId, KernelResource,
};
use magnetar_runtime::memory::{MemoryManager, MemoryManagerConfig};
use magnetar_runtime::tensor::HostTensor;
use magnetar_runtime::{
    ComputeDType, DTypeDescriptor, KernelMemoryClass, LayoutDescriptor, OperatorAttributeValue,
    Provider, ShapeDescriptor, TensorDescriptor, TensorResourceDescriptor, TensorResourceId,
    shared_initial_operator_catalog,
};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

pub(crate) struct Launched {
    pub(crate) output: Vec<f32>,
    /// Submission to completion.
    pub(crate) elapsed: Duration,
}

pub(super) fn epsilon(value: f64) -> BTreeMap<String, OperatorAttributeValue> {
    BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(value))])
}

/// Runs `advertisement` over `inputs`, each of `shape`, and reads its output.
pub(crate) fn launch_once(
    provider: &dyn Provider,
    advertisement: &KernelAdvertisement,
    inputs: &[Vec<f32>],
    shape: [u64; 2],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<Launched, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let launch = NEXT.fetch_add(1, Ordering::Relaxed);
    let executor = provider
        .execution_api()
        .ok_or("the Provider executes nothing")?;
    let affinity = ResourceAffinity::new(FallbackClass::Transparent);
    let memory_class = if advertisement
        .memory_classes
        .contains(&KernelMemoryClass::Device)
    {
        KernelMemoryClass::Device
    } else {
        KernelMemoryClass::Host
    };
    let resource = |id: &TensorResourceId| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                id.clone(),
                TensorDescriptor::new(
                    ShapeDescriptor::new(shape),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                    LayoutDescriptor::Contiguous,
                ),
                affinity.clone(),
            ),
            memory_class,
        )
    };
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new(format!("bench-{launch}")),
        advertisement.id.operator.clone(),
        advertisement.id.clone(),
        advertisement.id.provider.clone(),
        affinity.clone(),
    )
    .with_attributes(attributes.clone());
    let mut ids = Vec::new();
    for (index, data) in inputs.iter().enumerate() {
        let id = TensorResourceId::new(format!("bench-{launch}-input-{index}"));
        let tensor = HostTensor::new(shape, data.clone()).map_err(|error| error.to_string())?;
        executor
            .write_tensor(id.clone(), tensor)
            .map_err(|error| format!("{error:?}"))?;
        invocation = invocation.with_input(resource(&id));
        ids.push(id);
    }
    let output = TensorResourceId::new(format!("bench-{launch}-output"));
    invocation = invocation.with_output(resource(&output));
    ids.push(output.clone());
    let spec = shared_initial_operator_catalog()
        .get(&advertisement.id.operator)
        .map_err(|error| format!("{error:?}"))?;
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let started = Instant::now();
    let handle = executor
        .submit_kernel(advertisement, spec, &invocation, &mut memory)
        .map_err(|error| format!("{error:?}"))?;
    let result = executor
        .complete_kernel(&handle)
        .map_err(|error| format!("{error:?}"))?;
    let elapsed = started.elapsed();
    if let Some(error) = result.error {
        return Err(format!("{error:?}"));
    }
    let data = executor
        .read_tensor(&output)
        .ok_or("the kernel left no output")?
        .data;
    for id in &ids {
        executor
            .release_tensor(id)
            .map_err(|error| format!("{error:?}"))?;
    }
    Ok(Launched {
        output: data,
        elapsed,
    })
}
