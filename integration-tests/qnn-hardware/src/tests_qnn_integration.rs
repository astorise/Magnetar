//! End-to-end Qualcomm QNN + `magnetar-runtime` + `ReferenceCpu` integration tests.
//!
//! Contains:
//! - Host-safe integration test (`runtime_registers_cpu_and_unconfigured_qnn_provider_gracefully`)
//!   that runs unconditionally without any Qualcomm SDK or device.
//! - Six hardware-gated tests (`#[ignore]` + `MAGNETAR_QNN_HARDWARE=1`) for real
//!   Qualcomm devices (e.g. Nubia Z60 Ultra / SM8650 over Talos ADB).

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use magnetar_core::{
    ComputeDType, DTypeDescriptor, DeviceBinding, FallbackClass, LayoutDescriptor, ProviderBinding,
    ProviderHealth, ResourceAffinity, ScheduledOperationId, ShapeDescriptor, TensorDescriptor,
    TensorResourceDescriptor, TensorResourceId,
    operator::{
        OperatorAttributeValue, OperatorFamily, OperatorId, OperatorSpec,
        shared_initial_operator_catalog,
    },
};
use magnetar_graph::memory::{MemoryAllocationClass, MemoryAllocationOwner, MemoryPlacement};
use magnetar_kernel::{
    kernel::{
        KernelError, KernelInvocation, KernelInvocationId, KernelMemoryClass, KernelResource,
        KernelResultStatus,
    },
    kernel_dispatch::{KernelDispatchPlan, KernelDispatchPlanId, KernelDispatcher},
    kernel_registry::KernelSelectionRequest,
};
use magnetar_provider_api::{
    ExecutionPlanId, HostTensor, Provider, ProviderCancellationOutcome, ProviderExecutionApi,
    ProviderExecutionHandle,
};
use magnetar_provider_cpu::ReferenceCpuProvider;
use magnetar_provider_qnn::{
    BackendStatus, LoadPolicy, QNN_PROVIDER_NAME, QnnEngine, QnnExecutor, QnnGraphSpec,
    QnnInputData, QnnOpKind, QnnProvider, qnn_device_id, qnn_kernel_advertisements,
};
use magnetar_runtime::Runtime;

fn enabled() -> bool {
    let on = std::env::var("MAGNETAR_QNN_HARDWARE").is_ok_and(|v| v == "1");
    if !on {
        eprintln!("SKIPPED: MAGNETAR_QNN_HARDWARE=1 not set");
    }
    on
}

fn deterministic_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1_664_525).wrapping_add(seed) % 2001) as f32;
            ((x - 1000.0) / 1000.0) * scale
        })
        .collect()
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "tensor element count mismatch: actual {} vs expected {}",
        actual.len(),
        expected.len()
    );
    let mut max_err = 0.0_f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert!(
            a.is_finite() && e.is_finite(),
            "non-finite value encountered: actual={a}, expected={e}"
        );
        max_err = max_err.max((a - e).abs());
    }
    max_err
}

fn engine_tolerance(engine: QnnEngine) -> f32 {
    match engine {
        QnnEngine::Htp => 2.5e-2,
        QnnEngine::Gpu | QnnEngine::Cpu => 1.5e-4,
    }
}

fn descriptor_f32(shape: &[u64]) -> TensorDescriptor {
    TensorDescriptor::new(
        ShapeDescriptor::new(shape.to_vec()),
        DTypeDescriptor::Portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    )
}

fn resource_with(
    id: &str,
    shape: &[u64],
    affinity: &ResourceAffinity,
    memory_class: KernelMemoryClass,
) -> KernelResource {
    KernelResource::new(
        TensorResourceDescriptor::new(
            TensorResourceId::new(id),
            descriptor_f32(shape),
            affinity.clone(),
        ),
        memory_class,
    )
}

fn affinity_for(
    provider_name: &str,
    device_id: magnetar_core::device::DeviceId,
) -> ResourceAffinity {
    ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new(provider_name))
        .with_device(DeviceBinding::new(device_id))
}

fn operator_family(op_name: &str) -> OperatorFamily {
    match op_name {
        "matmul" | "matmul-bias" | "matmul-residual" => OperatorFamily::LinearAlgebra,
        "rmsnorm" => OperatorFamily::Normalization,
        "softmax" | "silu" | "silu-mul" | "gelu" => OperatorFamily::Activation,
        _ => OperatorFamily::Tensor,
    }
}

struct TargetStage<'a> {
    provider_name: &'a str,
    device_binding: DeviceBinding,
    memory_class: KernelMemoryClass,
    output_placement: MemoryPlacement,
    executor: &'a dyn ProviderExecutionApi,
}

fn oracle_silu_mul(gate: &HostTensor, up: &HostTensor) -> HostTensor {
    let sig_gate = magnetar_provider_cpu::silu(gate);
    magnetar_provider_cpu::mul(&sig_gate, up).expect("oracle silu-mul")
}

struct RuntimeDispatch<'a> {
    runtime: &'a mut Runtime,
    qnn_executor: Arc<QnnExecutor>,
    cpu_executor: Arc<dyn ProviderExecutionApi>,
    next_id: usize,
}

impl<'a> RuntimeDispatch<'a> {
    fn admit_qnn(&mut self, tag: &str, tensor: HostTensor) -> TensorResourceId {
        let id = TensorResourceId::new(format!("qnn_{tag}_{}", self.next_id));
        self.next_id += 1;
        self.qnn_executor
            .write_tensor_admitted(
                self.runtime.memory_mut(),
                id.clone(),
                tensor,
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Provider(ProviderBinding::new(QNN_PROVIDER_NAME)),
            )
            .expect("admit tensor for QNN");
        id
    }

    fn admit_cpu(&mut self, tag: &str, tensor: HostTensor) -> TensorResourceId {
        let id = TensorResourceId::new(format!("cpu_{tag}_{}", self.next_id));
        self.next_id += 1;
        self.cpu_executor
            .write_tensor_admitted(
                self.runtime.memory_mut(),
                id.clone(),
                tensor,
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Provider(ProviderBinding::new("reference-cpu")),
            )
            .expect("admit tensor for ReferenceCpu");
        id
    }

    fn dispatch_via_registry(
        &mut self,
        target: &TargetStage<'_>,
        op_name: &str,
        inputs: &[(&TensorResourceId, &[u64])],
        out_tag: &str,
        out_shape: &[u64],
        attributes: BTreeMap<String, OperatorAttributeValue>,
    ) -> (TensorResourceId, HostTensor, f64) {
        let out_id = TensorResourceId::new(format!("out_{out_tag}_{}", self.next_id));
        let req_id = format!("req_{out_tag}_{}", self.next_id);
        let plan_id = KernelDispatchPlanId::new(format!("plan_{out_tag}_{}", self.next_id));
        let inv_id = KernelInvocationId::new(format!("inv_{out_tag}_{}", self.next_id));
        self.next_id += 1;

        let affinity = affinity_for(target.provider_name, target.device_binding.id().clone());
        self.runtime
            .memory_mut()
            .admit_kernel_output(
                out_id.clone(),
                &descriptor_f32(out_shape),
                target.output_placement.clone(),
                MemoryAllocationOwner::Runtime,
                affinity.clone(),
            )
            .expect("admit kernel output");

        let operator_id = OperatorId::magnetar(op_name, 1, operator_family(op_name));
        let mut request = KernelSelectionRequest::new(req_id, operator_id, affinity.clone());
        request.dtype_requirements.insert(ComputeDType::Float32);
        for (res_id, shape) in inputs {
            request = request.with_input(resource_with(
                res_id.as_str(),
                shape,
                &affinity,
                target.memory_class,
            ));
        }
        request = request.with_output(resource_with(
            out_id.as_str(),
            out_shape,
            &affinity,
            target.memory_class,
        ));

        let selection = self
            .runtime
            .kernel_registry()
            .select(&request)
            .unwrap_or_else(|e| panic!("KernelRegistry::select failed for {op_name}: {e}"));

        let provider_binding = ProviderBinding::new(target.provider_name);
        let candidate = selection
            .candidates
            .iter()
            .find(|c| {
                c.compatible
                    && c.provider == provider_binding
                    && c.device.as_ref() == Some(&target.device_binding)
            })
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                    "no compatible '{op_name}' candidate for {}/{} among {} candidates",
                    target.provider_name,
                    target.device_binding,
                    selection.candidates.len()
                )
            });

        let advertisement = self
            .runtime
            .kernel_registry()
            .active_advertisement(&candidate.kernel)
            .expect("selected advertisement active")
            .clone();

        let mut plan = KernelDispatchPlan::from_selection(
            plan_id,
            &request,
            &candidate,
            &advertisement,
            inv_id,
        )
        .expect("KernelDispatchPlan::from_selection");
        plan.invocation.attributes = attributes;

        let mut dispatcher = KernelDispatcher::new();
        dispatcher
            .revalidate(self.runtime.kernel_registry(), &mut plan)
            .expect("KernelDispatcher::revalidate");

        let catalog = shared_initial_operator_catalog();
        let operator_spec: &OperatorSpec = catalog
            .get(&advertisement.implemented_operator)
            .unwrap_or_else(|e| panic!("missing OperatorSpec for {op_name}: {e}"));

        let t0 = Instant::now();
        let handle = target
            .executor
            .submit_kernel(
                &advertisement,
                operator_spec,
                &plan.invocation,
                self.runtime.memory_mut(),
            )
            .expect("submit_kernel");
        let result = target
            .executor
            .complete_kernel(&handle)
            .expect("complete_kernel");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(
            result.status,
            KernelResultStatus::Succeeded,
            "kernel {} on {} failed: {:?}",
            advertisement.id.name,
            target.device_binding,
            result.error
        );
        let out_tensor = target
            .executor
            .read_tensor(&out_id)
            .expect("output tensor readable from executor");
        (out_id, out_tensor, elapsed_ms)
    }

    fn dispatch_qnn(
        &mut self,
        engine: QnnEngine,
        op_name: &str,
        inputs: &[(&TensorResourceId, &[u64])],
        out_tag: &str,
        out_shape: &[u64],
        attributes: BTreeMap<String, OperatorAttributeValue>,
    ) -> (TensorResourceId, HostTensor, f64) {
        let executor = Arc::clone(&self.qnn_executor);
        let device_binding = DeviceBinding::new(qnn_device_id(engine, 0));
        let target = TargetStage {
            provider_name: QNN_PROVIDER_NAME,
            device_binding: device_binding.clone(),
            memory_class: KernelMemoryClass::Device,
            output_placement: MemoryPlacement::Device(device_binding),
            executor: executor.as_ref(),
        };
        self.dispatch_via_registry(&target, op_name, inputs, out_tag, out_shape, attributes)
    }
}

#[test]
fn runtime_registers_cpu_and_unconfigured_qnn_provider_gracefully() {
    let cpu = Arc::new(ReferenceCpuProvider::new());
    let qnn = Arc::new(QnnProvider::with_policy(LoadPolicy::default()));
    assert_eq!(qnn.health(), ProviderHealth::Unavailable);
    assert!(qnn.devices().is_empty());
    assert!(qnn.kernel_advertisements().is_empty());

    let mut runtime = Runtime::builder()
        .register_provider(cpu.clone())
        .register_provider(qnn.clone())
        .build()
        .expect("Runtime builds cleanly even when QNN is unconfigured");

    let cpu_device = cpu.devices().into_iter().next().expect("CPU device");
    let cpu_name = cpu.metadata().name.clone();
    let cpu_binding = DeviceBinding::new(cpu_device.id().clone());
    let cpu_executor = cpu.execution_api().expect("CPU execution API");

    assert!(runtime.device(cpu_device.id()).is_some());
    assert!(runtime.device(&qnn_device_id(QnnEngine::Htp, 0)).is_none());

    let affinity = affinity_for(&cpu_name, cpu_device.id().clone());
    let a = TensorResourceId::new("graceful_a");
    let b = TensorResourceId::new("graceful_b");
    let out = TensorResourceId::new("graceful_out");
    cpu_executor
        .write_tensor_admitted(
            runtime.memory_mut(),
            a.clone(),
            HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Provider(ProviderBinding::new(cpu_name.clone())),
        )
        .unwrap();
    cpu_executor
        .write_tensor_admitted(
            runtime.memory_mut(),
            b.clone(),
            HostTensor::new([2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Provider(ProviderBinding::new(cpu_name.clone())),
        )
        .unwrap();
    runtime
        .memory_mut()
        .admit_kernel_output(
            out.clone(),
            &descriptor_f32(&[2, 2]),
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::Runtime,
            affinity.clone(),
        )
        .unwrap();

    let mut request = KernelSelectionRequest::new(
        "req_graceful",
        OperatorId::magnetar("add", 1, OperatorFamily::Tensor),
        affinity.clone(),
    );
    request.dtype_requirements.insert(ComputeDType::Float32);
    request = request
        .with_input(resource_with(
            a.as_str(),
            &[2, 2],
            &affinity,
            KernelMemoryClass::Host,
        ))
        .with_input(resource_with(
            b.as_str(),
            &[2, 2],
            &affinity,
            KernelMemoryClass::Host,
        ))
        .with_output(resource_with(
            out.as_str(),
            &[2, 2],
            &affinity,
            KernelMemoryClass::Host,
        ));

    let selection = runtime.kernel_registry().select(&request).unwrap();
    let candidate = selection
        .candidates
        .iter()
        .find(|c| {
            c.compatible
                && c.provider == ProviderBinding::new(cpu_name.clone())
                && c.device.as_ref() == Some(&cpu_binding)
        })
        .cloned()
        .expect("ReferenceCpu add candidate");
    let adv = runtime
        .kernel_registry()
        .active_advertisement(&candidate.kernel)
        .unwrap()
        .clone();
    let plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new("plan_graceful"),
        &request,
        &candidate,
        &adv,
        KernelInvocationId::new("inv_graceful"),
    )
    .unwrap();
    let catalog = shared_initial_operator_catalog();
    let spec = catalog.get(&adv.implemented_operator).unwrap();
    let handle = cpu_executor
        .submit_kernel(&adv, spec, &plan.invocation, runtime.memory_mut())
        .unwrap();
    let res = cpu_executor.complete_kernel(&handle).unwrap();
    assert_eq!(res.status, KernelResultStatus::Succeeded);
    let actual = cpu_executor.read_tensor(&out).unwrap();
    assert_eq!(actual.data, vec![6.0, 8.0, 10.0, 12.0]);
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn runtime_registers_qnn_and_cpu_providers_on_device() {
    if !enabled() {
        return;
    }
    let cpu = Arc::new(ReferenceCpuProvider::new());
    let qnn = Arc::new(QnnProvider::new());
    assert!(qnn.is_executable(), "QNN provider must be executable");

    let runtime = Runtime::builder()
        .register_provider(cpu.clone())
        .register_provider(qnn.clone())
        .build()
        .expect("Runtime registration with ReferenceCpu + QNN succeeds");

    let device_ids: Vec<String> = runtime.devices().map(|d| d.id().to_string()).collect();
    eprintln!("Runtime registered devices: {device_ids:?}");
    for engine in QnnEngine::ALL {
        let dev_id = qnn_device_id(engine, 0);
        if qnn
            .backends()
            .iter()
            .any(|b| matches!(b, BackendStatus::Executable { probe, .. } if probe.engine == engine))
        {
            assert!(
                runtime.device(&dev_id).is_some(),
                "missing QNN device {dev_id} in Runtime"
            );
        }
    }
    let cpu_dev = cpu.devices().into_iter().next().expect("CPU device");
    assert!(runtime.device(cpu_dev.id()).is_some());
    assert!(qnn.kernel_advertisements().len() >= 13);
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn all_advertised_qnn_operators_match_reference_cpu_per_engine() {
    if !enabled() {
        return;
    }
    let cpu = Arc::new(ReferenceCpuProvider::new());
    let qnn = Arc::new(QnnProvider::new());
    let qnn_executor = qnn.executor().expect("QnnExecutor");
    let cpu_executor = cpu.execution_api().expect("CPU execution API");

    let executable_engines: Vec<QnnEngine> = qnn
        .backends()
        .iter()
        .filter_map(|status| match status {
            BackendStatus::Executable { probe, .. } => Some(probe.engine),
            _ => None,
        })
        .collect();
    assert!(!executable_engines.is_empty());

    let mut runtime = Runtime::builder()
        .register_provider(cpu)
        .register_provider(qnn)
        .build()
        .expect("Runtime builds");

    let mut ctx = RuntimeDispatch {
        runtime: &mut runtime,
        qnn_executor,
        cpu_executor,
        next_id: 1,
    };

    for &engine in &executable_engines {
        let tol = engine_tolerance(engine);

        // 1. add (same-shape & row-broadcast)
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 11, 2.0)).unwrap();
            let b = HostTensor::new([4, 16], deterministic_vec(64, 29, 2.0)).unwrap();
            let expected = magnetar_provider_cpu::add(&a, &b).unwrap();
            let ra = ctx.admit_qnn("add_a", a.clone());
            let rb = ctx.admit_qnn("add_b", b);
            let (_, _, cold_ms) = ctx.dispatch_qnn(
                engine,
                "add",
                &[(&ra, &[4, 16]), (&rb, &[4, 16])],
                "add_cold",
                &[4, 16],
                BTreeMap::new(),
            );
            let (_, warm_out, warm_ms) = ctx.dispatch_qnn(
                engine,
                "add",
                &[(&ra, &[4, 16]), (&rb, &[4, 16])],
                "add_warm",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&warm_out.data, &expected.data);
            eprintln!(
                "[{engine:?}] add (same): max_err={err:.6e} cold={cold_ms:.3}ms warm={warm_ms:.3}ms"
            );
            assert!(err <= tol, "[{engine:?}] add (same) err {err} > {tol}");

            let b_row = HostTensor::new([1, 16], deterministic_vec(16, 37, 2.0)).unwrap();
            let exp_row = magnetar_provider_cpu::add(&a, &b_row).unwrap();
            let rbr = ctx.admit_qnn("add_row_b", b_row);
            let (_, out_row, row_ms) = ctx.dispatch_qnn(
                engine,
                "add",
                &[(&ra, &[4, 16]), (&rbr, &[1, 16])],
                "add_row",
                &[4, 16],
                BTreeMap::new(),
            );
            let err_row = max_abs_diff(&out_row.data, &exp_row.data);
            eprintln!("[{engine:?}] add (row-bcast): max_err={err_row:.6e} cold={row_ms:.3}ms");
            assert!(err_row <= tol);
        }

        // 2. mul (same-shape & scalar)
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 41, 1.5)).unwrap();
            let b = HostTensor::new([4, 16], deterministic_vec(64, 53, 1.5)).unwrap();
            let exp_same = magnetar_provider_cpu::mul(&a, &b).unwrap();
            let ra = ctx.admit_qnn("mul_a", a.clone());
            let rb = ctx.admit_qnn("mul_b", b);
            let (_, out_same, ms) = ctx.dispatch_qnn(
                engine,
                "mul",
                &[(&ra, &[4, 16]), (&rb, &[4, 16])],
                "mul_same",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out_same.data, &exp_same.data);
            eprintln!("[{engine:?}] mul (same): max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);

            let s_qnn = HostTensor::new([1], vec![0.375]).unwrap();
            let s_ref = HostTensor::new([4, 16], vec![0.375; 64]).unwrap();
            let exp_s = magnetar_provider_cpu::mul(&a, &s_ref).unwrap();
            let rs = ctx.admit_qnn("mul_scalar", s_qnn);
            let (_, out_s, ms_s) = ctx.dispatch_qnn(
                engine,
                "mul",
                &[(&ra, &[4, 16]), (&rs, &[1])],
                "mul_scalar_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err_s = max_abs_diff(&out_s.data, &exp_s.data);
            eprintln!("[{engine:?}] mul (scalar): max_err={err_s:.6e} cold={ms_s:.3}ms");
            assert!(err_s <= tol);
        }

        // 3. residual-add
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 61, 2.0)).unwrap();
            let b = HostTensor::new([4, 16], deterministic_vec(64, 71, 2.0)).unwrap();
            let exp = magnetar_provider_cpu::residual_add(&a, &b).unwrap();
            let ra = ctx.admit_qnn("res_a", a);
            let rb = ctx.admit_qnn("res_b", b);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "residual-add",
                &[(&ra, &[4, 16]), (&rb, &[4, 16])],
                "res_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] residual-add: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 4. matmul (NN, NT square via Registry, NT rect via session)
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 83, 0.8)).unwrap();
            let b = HostTensor::new([16, 12], deterministic_vec(192, 97, 0.8)).unwrap();
            let bt_sq = HostTensor::new([16, 16], deterministic_vec(256, 101, 0.8)).unwrap();
            let exp_nn = magnetar_provider_cpu::matmul(&a, &b, false, false).unwrap();
            let exp_nt = magnetar_provider_cpu::matmul(&a, &bt_sq, false, true).unwrap();

            let ra = ctx.admit_qnn("mm_a", a.clone());
            let rb = ctx.admit_qnn("mm_b", b);
            let rbt = ctx.admit_qnn("mm_bt_sq", bt_sq);

            let (_, out_nn, ms_nn) = ctx.dispatch_qnn(
                engine,
                "matmul",
                &[(&ra, &[4, 16]), (&rb, &[16, 12])],
                "mm_nn",
                &[4, 12],
                BTreeMap::new(),
            );
            let err_nn = max_abs_diff(&out_nn.data, &exp_nn.data);
            eprintln!("[{engine:?}] matmul (NN): max_err={err_nn:.6e} cold={ms_nn:.3}ms");
            assert!(err_nn <= tol);

            let mut attrs = BTreeMap::new();
            attrs.insert("transpose_b".into(), OperatorAttributeValue::Boolean(true));
            let (_, out_nt, ms_nt) = ctx.dispatch_qnn(
                engine,
                "matmul",
                &[(&ra, &[4, 16]), (&rbt, &[16, 16])],
                "mm_nt_sq",
                &[4, 16],
                attrs,
            );
            let err_nt = max_abs_diff(&out_nt.data, &exp_nt.data);
            eprintln!("[{engine:?}] matmul (NT): max_err={err_nt:.6e} cold={ms_nt:.3}ms");
            assert!(err_nt <= tol);

            let bt_rect = HostTensor::new([12, 16], deterministic_vec(192, 107, 0.8)).unwrap();
            let exp_rect = magnetar_provider_cpu::matmul(&a, &bt_rect, false, true).unwrap();
            let rect_spec = QnnGraphSpec {
                op: QnnOpKind::MatMul {
                    transpose_a: false,
                    transpose_b: true,
                },
                input_shapes: vec![vec![4, 16], vec![12, 16]],
                output_shape: vec![4, 12],
            };
            let out_rect = ctx
                .qnn_executor
                .session(engine)
                .unwrap()
                .execute(
                    &rect_spec,
                    &[QnnInputData::F32(&a.data), QnnInputData::F32(&bt_rect.data)],
                )
                .unwrap();
            let err_rect = max_abs_diff(&out_rect, &exp_rect.data);
            eprintln!("[{engine:?}] matmul (NT rect): max_err={err_rect:.6e}");
            assert!(err_rect <= tol);
        }

        // 5. matmul-bias
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 113, 0.7)).unwrap();
            let b = HostTensor::new([16, 12], deterministic_vec(192, 127, 0.7)).unwrap();
            let bt_sq = HostTensor::new([16, 16], deterministic_vec(256, 131, 0.7)).unwrap();
            let bias12 = HostTensor::new([1, 12], deterministic_vec(12, 137, 0.5)).unwrap();
            let bias16 = HostTensor::new([1, 16], deterministic_vec(16, 139, 0.5)).unwrap();
            let exp_nn = magnetar_provider_cpu::add(
                &magnetar_provider_cpu::matmul(&a, &b, false, false).unwrap(),
                &bias12,
            )
            .unwrap();
            let exp_nt = magnetar_provider_cpu::add(
                &magnetar_provider_cpu::matmul(&a, &bt_sq, false, true).unwrap(),
                &bias16,
            )
            .unwrap();

            let ra = ctx.admit_qnn("mmb_a", a);
            let rb = ctx.admit_qnn("mmb_b", b);
            let rbt = ctx.admit_qnn("mmb_bt", bt_sq);
            let rbias12 = ctx.admit_qnn("mmb_bias12", bias12);
            let rbias16 = ctx.admit_qnn("mmb_bias16", bias16);

            let (_, out_nn, ms_nn) = ctx.dispatch_qnn(
                engine,
                "matmul-bias",
                &[(&ra, &[4, 16]), (&rb, &[16, 12]), (&rbias12, &[1, 12])],
                "mmb_nn",
                &[4, 12],
                BTreeMap::new(),
            );
            let err_nn = max_abs_diff(&out_nn.data, &exp_nn.data);
            eprintln!("[{engine:?}] matmul-bias (NN): max_err={err_nn:.6e} cold={ms_nn:.3}ms");
            assert!(err_nn <= tol);

            let mut attrs = BTreeMap::new();
            attrs.insert("transpose_b".into(), OperatorAttributeValue::Boolean(true));
            let (_, out_nt, ms_nt) = ctx.dispatch_qnn(
                engine,
                "matmul-bias",
                &[(&ra, &[4, 16]), (&rbt, &[16, 16]), (&rbias16, &[1, 16])],
                "mmb_nt",
                &[4, 16],
                attrs,
            );
            let err_nt = max_abs_diff(&out_nt.data, &exp_nt.data);
            eprintln!("[{engine:?}] matmul-bias (NT): max_err={err_nt:.6e} cold={ms_nt:.3}ms");
            assert!(err_nt <= tol);
        }

        // 6. matmul-residual
        {
            let a = HostTensor::new([4, 16], deterministic_vec(64, 149, 0.7)).unwrap();
            let b = HostTensor::new([16, 12], deterministic_vec(192, 151, 0.7)).unwrap();
            let res = HostTensor::new([4, 12], deterministic_vec(48, 157, 1.0)).unwrap();
            let exp = magnetar_provider_cpu::add(
                &magnetar_provider_cpu::matmul(&a, &b, false, false).unwrap(),
                &res,
            )
            .unwrap();
            let ra = ctx.admit_qnn("mmr_a", a);
            let rb = ctx.admit_qnn("mmr_b", b);
            let rres = ctx.admit_qnn("mmr_res", res);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "matmul-residual",
                &[(&ra, &[4, 16]), (&rb, &[16, 12]), (&rres, &[4, 12])],
                "mmr_out",
                &[4, 12],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] matmul-residual: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 7. rmsnorm (weight, no-weight, weight_offset)
        {
            let x = HostTensor::new([4, 16], deterministic_vec(64, 163, 1.5)).unwrap();
            let w = HostTensor::new([16], deterministic_vec(16, 173, 1.2)).unwrap();
            let ones = HostTensor::new([16], vec![1.0_f32; 16]).unwrap();
            let w_plus_1 =
                HostTensor::new([16], w.data.iter().map(|v| v + 1.0).collect::<Vec<_>>()).unwrap();
            let eps = 1e-6_f32;
            let exp_w = magnetar_provider_cpu::rmsnorm(&x, &w, eps).unwrap();
            let exp_no_w = magnetar_provider_cpu::rmsnorm(&x, &ones, eps).unwrap();
            let exp_off = magnetar_provider_cpu::rmsnorm(&x, &w_plus_1, eps).unwrap();

            let rx = ctx.admit_qnn("rms_x", x);
            let rw = ctx.admit_qnn("rms_w", w);

            let mut w_attrs = BTreeMap::new();
            w_attrs.insert(
                "epsilon".into(),
                OperatorAttributeValue::Float(f64::from(eps)),
            );
            let (_, out_w, ms_w) = ctx.dispatch_qnn(
                engine,
                "rmsnorm",
                &[(&rx, &[4, 16]), (&rw, &[16])],
                "rms_w_out",
                &[4, 16],
                w_attrs,
            );
            let err_w = max_abs_diff(&out_w.data, &exp_w.data);
            eprintln!("[{engine:?}] rmsnorm (weight): max_err={err_w:.6e} cold={ms_w:.3}ms");
            assert!(err_w <= tol);

            let mut no_w_attrs = BTreeMap::new();
            no_w_attrs.insert(
                "epsilon".into(),
                OperatorAttributeValue::Float(f64::from(eps)),
            );
            no_w_attrs.insert("with_scale".into(), OperatorAttributeValue::Boolean(false));
            let (_, out_no_w, ms_no_w) = ctx.dispatch_qnn(
                engine,
                "rmsnorm",
                &[(&rx, &[4, 16])],
                "rms_now_out",
                &[4, 16],
                no_w_attrs,
            );
            let err_no_w = max_abs_diff(&out_no_w.data, &exp_no_w.data);
            eprintln!(
                "[{engine:?}] rmsnorm (no-weight): max_err={err_no_w:.6e} cold={ms_no_w:.3}ms"
            );
            assert!(err_no_w <= tol);

            let mut off_attrs = BTreeMap::new();
            off_attrs.insert(
                "epsilon".into(),
                OperatorAttributeValue::Float(f64::from(eps)),
            );
            off_attrs.insert("weight_offset".into(), OperatorAttributeValue::Float(1.0));
            let (_, out_off, ms_off) = ctx.dispatch_qnn(
                engine,
                "rmsnorm",
                &[(&rx, &[4, 16]), (&rw, &[16])],
                "rms_off_out",
                &[4, 16],
                off_attrs,
            );
            let err_off = max_abs_diff(&out_off.data, &exp_off.data);
            eprintln!("[{engine:?}] rmsnorm (offset=1): max_err={err_off:.6e} cold={ms_off:.3}ms");
            assert!(err_off <= tol);
        }

        // 8. softmax
        {
            let x = HostTensor::new([4, 16], deterministic_vec(64, 181, 3.0)).unwrap();
            let exp = magnetar_provider_cpu::softmax_rows(&x).unwrap();
            let rx = ctx.admit_qnn("sm_x", x);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "softmax",
                &[(&rx, &[4, 16])],
                "sm_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] softmax: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 9. silu
        {
            let x = HostTensor::new([4, 16], deterministic_vec(64, 193, 3.0)).unwrap();
            let exp = magnetar_provider_cpu::silu(&x);
            let rx = ctx.admit_qnn("silu_x", x);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "silu",
                &[(&rx, &[4, 16])],
                "silu_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] silu: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 10. silu-mul
        {
            let gate = HostTensor::new([4, 16], deterministic_vec(64, 199, 2.5)).unwrap();
            let up = HostTensor::new([4, 16], deterministic_vec(64, 211, 1.5)).unwrap();
            let exp = oracle_silu_mul(&gate, &up);
            let rg = ctx.admit_qnn("sm_gate", gate);
            let ru = ctx.admit_qnn("sm_up", up);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "silu-mul",
                &[(&rg, &[4, 16]), (&ru, &[4, 16])],
                "sm_mul_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] silu-mul: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 11. gelu
        {
            let x = HostTensor::new([4, 16], deterministic_vec(64, 223, 2.5)).unwrap();
            let exp = magnetar_provider_cpu::gelu(&x);
            let rx = ctx.admit_qnn("gelu_x", x);
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "gelu",
                &[(&rx, &[4, 16])],
                "gelu_out",
                &[4, 16],
                BTreeMap::new(),
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] gelu: max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 12. concat
        {
            let a = HostTensor::new([3, 8], deterministic_vec(24, 229, 2.0)).unwrap();
            let b = HostTensor::new([2, 8], deterministic_vec(16, 239, 2.0)).unwrap();
            let exp = magnetar_provider_cpu::concat(&a, &b).unwrap();
            let ra = ctx.admit_qnn("cat_a", a);
            let rb = ctx.admit_qnn("cat_b", b);
            let mut attrs = BTreeMap::new();
            attrs.insert("axis".into(), OperatorAttributeValue::String("rows".into()));
            let (_, out, ms) = ctx.dispatch_qnn(
                engine,
                "concat",
                &[(&ra, &[3, 8]), (&rb, &[2, 8])],
                "cat_out",
                &[5, 8],
                attrs,
            );
            let err = max_abs_diff(&out.data, &exp.data);
            eprintln!("[{engine:?}] concat (rows): max_err={err:.6e} cold={ms:.3}ms");
            assert!(err <= tol);
        }

        // 13. embedding
        {
            let table = HostTensor::new([32, 16], deterministic_vec(32 * 16, 251, 1.0)).unwrap();
            let ids = HostTensor::new([4], vec![0.0, 7.0, 19.0, 31.0]).unwrap();
            let exp_raw = magnetar_provider_cpu::embedding_lookup(&table, &ids).unwrap();
            let scale = HostTensor::new([4, 16], vec![4.0; 64]).unwrap();
            let exp_scaled = magnetar_provider_cpu::mul(&exp_raw, &scale).unwrap();

            let rtable = ctx.admit_qnn("emb_table", table);
            let rids = ctx.admit_qnn("emb_ids", ids);
            let (_, out_raw, ms_raw) = ctx.dispatch_qnn(
                engine,
                "embedding",
                &[(&rtable, &[32, 16]), (&rids, &[4])],
                "emb_raw",
                &[4, 16],
                BTreeMap::new(),
            );
            let err_raw = max_abs_diff(&out_raw.data, &exp_raw.data);
            eprintln!(
                "[{engine:?}] embedding (unscaled): max_err={err_raw:.6e} cold={ms_raw:.3}ms"
            );
            assert!(err_raw <= tol);

            let mut s_attrs = BTreeMap::new();
            s_attrs.insert("scale".into(), OperatorAttributeValue::Float(4.0));
            let (_, out_scaled, ms_scaled) = ctx.dispatch_qnn(
                engine,
                "embedding",
                &[(&rtable, &[32, 16]), (&rids, &[4])],
                "emb_scaled",
                &[4, 16],
                s_attrs,
            );
            let err_scaled = max_abs_diff(&out_scaled.data, &exp_scaled.data);
            eprintln!(
                "[{engine:?}] embedding (scaled=4): max_err={err_scaled:.6e} cold={ms_scaled:.3}ms"
            );
            assert!(err_scaled <= tol);
        }
    }

    assert!(!ctx.qnn_executor.observations().is_empty());
    assert!(ctx.runtime.memory().allocations().next().is_some());
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn transformer_mlp_block_matches_reference_cpu_on_all_qnn_engines() {
    if !enabled() {
        return;
    }
    let cpu = Arc::new(ReferenceCpuProvider::new());
    let qnn = Arc::new(QnnProvider::new());
    let qnn_executor = qnn.executor().expect("QnnExecutor");
    let cpu_executor = cpu.execution_api().expect("CPU execution API");
    let executable_engines: Vec<QnnEngine> = qnn
        .backends()
        .iter()
        .filter_map(|s| match s {
            BackendStatus::Executable { probe, .. } => Some(probe.engine),
            _ => None,
        })
        .collect();
    assert!(!executable_engines.is_empty());

    let x = HostTensor::new([4, 64], deterministic_vec(4 * 64, 307, 0.7)).unwrap();
    let norm_w = HostTensor::new([64], deterministic_vec(64, 311, 1.0)).unwrap();
    let w_gate = HostTensor::new([64, 128], deterministic_vec(64 * 128, 313, 0.35)).unwrap();
    let w_up = HostTensor::new([64, 128], deterministic_vec(64 * 128, 317, 0.35)).unwrap();
    let w_down = HostTensor::new([128, 64], deterministic_vec(128 * 64, 331, 0.35)).unwrap();

    let cpu_h = magnetar_provider_cpu::rmsnorm(&x, &norm_w, 1e-6).unwrap();
    let cpu_gate = magnetar_provider_cpu::matmul(&cpu_h, &w_gate, false, false).unwrap();
    let cpu_up = magnetar_provider_cpu::matmul(&cpu_h, &w_up, false, false).unwrap();
    let cpu_act = oracle_silu_mul(&cpu_gate, &cpu_up);
    let cpu_proj = magnetar_provider_cpu::matmul(&cpu_act, &w_down, false, false).unwrap();
    let cpu_out = magnetar_provider_cpu::residual_add(&cpu_proj, &x).unwrap();

    let mut runtime = Runtime::builder()
        .register_provider(cpu)
        .register_provider(qnn)
        .build()
        .expect("Runtime builds");
    let mut ctx = RuntimeDispatch {
        runtime: &mut runtime,
        qnn_executor,
        cpu_executor,
        next_id: 10_000,
    };

    let rx = ctx.admit_qnn("mlp_x", x);
    let rnw = ctx.admit_qnn("mlp_nw", norm_w);
    let rwg = ctx.admit_qnn("mlp_wg", w_gate);
    let rwu = ctx.admit_qnn("mlp_wu", w_up);
    let rwd = ctx.admit_qnn("mlp_wd", w_down);

    let mut rms_attrs = BTreeMap::new();
    rms_attrs.insert("epsilon".into(), OperatorAttributeValue::Float(1e-6));

    for &engine in &executable_engines {
        let mut run_pass = |pass: &str| -> (HostTensor, f64) {
            let t0 = Instant::now();
            let (rh, _, _) = ctx.dispatch_qnn(
                engine,
                "rmsnorm",
                &[(&rx, &[4, 64]), (&rnw, &[64])],
                &format!("mlp_h_{pass}"),
                &[4, 64],
                rms_attrs.clone(),
            );
            let (rg, _, _) = ctx.dispatch_qnn(
                engine,
                "matmul",
                &[(&rh, &[4, 64]), (&rwg, &[64, 128])],
                &format!("mlp_gate_{pass}"),
                &[4, 128],
                BTreeMap::new(),
            );
            let (ru, _, _) = ctx.dispatch_qnn(
                engine,
                "matmul",
                &[(&rh, &[4, 64]), (&rwu, &[64, 128])],
                &format!("mlp_up_{pass}"),
                &[4, 128],
                BTreeMap::new(),
            );
            let (ract, _, _) = ctx.dispatch_qnn(
                engine,
                "silu-mul",
                &[(&rg, &[4, 128]), (&ru, &[4, 128])],
                &format!("mlp_act_{pass}"),
                &[4, 128],
                BTreeMap::new(),
            );
            let (rproj, _, _) = ctx.dispatch_qnn(
                engine,
                "matmul",
                &[(&ract, &[4, 128]), (&rwd, &[128, 64])],
                &format!("mlp_proj_{pass}"),
                &[4, 64],
                BTreeMap::new(),
            );
            let (_, out, _) = ctx.dispatch_qnn(
                engine,
                "residual-add",
                &[(&rproj, &[4, 64]), (&rx, &[4, 64])],
                &format!("mlp_out_{pass}"),
                &[4, 64],
                BTreeMap::new(),
            );
            (out, t0.elapsed().as_secs_f64() * 1_000.0)
        };

        let (_, cold_ms) = run_pass("cold");
        let (out_warm, warm_ms) = run_pass("warm");
        let err = max_abs_diff(&out_warm.data, &cpu_out.data);
        let tol = match engine {
            QnnEngine::Htp => 5.0e-2,
            QnnEngine::Gpu | QnnEngine::Cpu => 2.5e-4,
        };
        eprintln!(
            "[{engine:?}] Transformer SwiGLU MLP [4,64->128->64] via Runtime: max_err={err:.6e} | cold={cold_ms:.3}ms | warm={warm_ms:.3}ms"
        );
        assert!(err <= tol, "[{engine:?}] MLP err {err} > {tol}");
    }
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn heterogeneous_cpu_htp_gpu_pipeline_in_single_runtime() {
    if !enabled() {
        return;
    }
    let cpu = Arc::new(ReferenceCpuProvider::new());
    let qnn = Arc::new(QnnProvider::new());
    let qnn_executor = qnn.executor().expect("QnnExecutor");
    let cpu_executor = cpu.execution_api().expect("CPU execution API");
    assert!(
        qnn_executor.session(QnnEngine::Htp).is_some(),
        "HTP session required"
    );
    assert!(
        qnn_executor.session(QnnEngine::Gpu).is_some(),
        "GPU session required"
    );

    let cpu_name = cpu.metadata().name.clone();
    let cpu_device = cpu.devices().into_iter().next().expect("CPU device");
    let cpu_binding = DeviceBinding::new(cpu_device.id().clone());

    let x = HostTensor::new([4, 64], deterministic_vec(4 * 64, 503, 0.7)).unwrap();
    let norm_w = HostTensor::new([64], deterministic_vec(64, 509, 1.0)).unwrap();
    let w_gate = HostTensor::new([64, 128], deterministic_vec(64 * 128, 521, 0.35)).unwrap();
    let w_up = HostTensor::new([64, 128], deterministic_vec(64 * 128, 523, 0.35)).unwrap();
    let w_down = HostTensor::new([128, 64], deterministic_vec(128 * 64, 541, 0.35)).unwrap();

    let cpu_h = magnetar_provider_cpu::rmsnorm(&x, &norm_w, 1e-6).unwrap();
    let cpu_gate = magnetar_provider_cpu::matmul(&cpu_h, &w_gate, false, false).unwrap();
    let cpu_up = magnetar_provider_cpu::matmul(&cpu_h, &w_up, false, false).unwrap();
    let cpu_act = oracle_silu_mul(&cpu_gate, &cpu_up);
    let cpu_proj = magnetar_provider_cpu::matmul(&cpu_act, &w_down, false, false).unwrap();
    let expected = magnetar_provider_cpu::residual_add(&cpu_proj, &x).unwrap();

    let mut runtime = Runtime::builder()
        .register_provider(cpu)
        .register_provider(qnn)
        .build()
        .expect("Runtime builds");
    let mut ctx = RuntimeDispatch {
        runtime: &mut runtime,
        qnn_executor,
        cpu_executor: Arc::clone(&cpu_executor),
        next_id: 20_000,
    };

    // Stage 1 (ReferenceCpu): RMSNorm
    let cpu_rx = ctx.admit_cpu("het_x", x.clone());
    let cpu_rnw = ctx.admit_cpu("het_nw", norm_w);
    let mut rms_attrs = BTreeMap::new();
    rms_attrs.insert("epsilon".into(), OperatorAttributeValue::Float(1e-6));
    let cpu_target = TargetStage {
        provider_name: &cpu_name,
        device_binding: cpu_binding,
        memory_class: KernelMemoryClass::Host,
        output_placement: MemoryPlacement::HostOrdinary,
        executor: cpu_executor.as_ref(),
    };
    let (_, h_host, cpu_ms) = ctx.dispatch_via_registry(
        &cpu_target,
        "rmsnorm",
        &[(&cpu_rx, &[4, 64]), (&cpu_rnw, &[64])],
        "het_h_cpu",
        &[4, 64],
        rms_attrs,
    );

    // Stage 2 (QNN Hexagon HTP v75): Gate/Up MatMuls + SwiGLU
    let htp_rh = ctx.admit_qnn("het_h_htp", h_host);
    let htp_rwg = ctx.admit_qnn("het_wg", w_gate);
    let htp_rwu = ctx.admit_qnn("het_wu", w_up);
    let (htp_rg, _, _) = ctx.dispatch_qnn(
        QnnEngine::Htp,
        "matmul",
        &[(&htp_rh, &[4, 64]), (&htp_rwg, &[64, 128])],
        "het_gate_htp",
        &[4, 128],
        BTreeMap::new(),
    );
    let (htp_ru, _, _) = ctx.dispatch_qnn(
        QnnEngine::Htp,
        "matmul",
        &[(&htp_rh, &[4, 64]), (&htp_rwu, &[64, 128])],
        "het_up_htp",
        &[4, 128],
        BTreeMap::new(),
    );
    let (_, act_host, htp_silu_ms) = ctx.dispatch_qnn(
        QnnEngine::Htp,
        "silu-mul",
        &[(&htp_rg, &[4, 128]), (&htp_ru, &[4, 128])],
        "het_act_htp",
        &[4, 128],
        BTreeMap::new(),
    );

    // Stage 3 (QNN Adreno GPU): Down projection + residual-add
    let gpu_ract = ctx.admit_qnn("het_act_gpu", act_host);
    let gpu_rwd = ctx.admit_qnn("het_wd", w_down);
    let gpu_rx = ctx.admit_qnn("het_x_gpu", x);
    let (gpu_rproj, _, _) = ctx.dispatch_qnn(
        QnnEngine::Gpu,
        "matmul",
        &[(&gpu_ract, &[4, 128]), (&gpu_rwd, &[128, 64])],
        "het_proj_gpu",
        &[4, 64],
        BTreeMap::new(),
    );
    let (_, actual, gpu_res_ms) = ctx.dispatch_qnn(
        QnnEngine::Gpu,
        "residual-add",
        &[(&gpu_rproj, &[4, 64]), (&gpu_rx, &[4, 64])],
        "het_out_gpu",
        &[4, 64],
        BTreeMap::new(),
    );

    let err = max_abs_diff(&actual.data, &expected.data);
    eprintln!(
        "[Heterogeneous CPU -> HTP -> GPU] max_err={err:.6e} (cpu_rms={cpu_ms:.3}ms, htp_silu={htp_silu_ms:.3}ms, gpu_res={gpu_res_ms:.3}ms)"
    );
    assert!(
        err <= 5.0e-2,
        "heterogeneous CPU->HTP->GPU err {err} > 5.0e-2"
    );
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn htp_context_binary_cache_round_trip() {
    if !enabled() {
        return;
    }
    let provider = QnnProvider::new();
    let executor = provider.executor().expect("QnnExecutor");
    let session = executor.session(QnnEngine::Htp).expect("HTP session");
    assert!(session.capabilities().supports_caching);

    let a_data = deterministic_vec(4 * 64, 401, 0.7);
    let b_data = deterministic_vec(128 * 64, 409, 0.5);
    let a = HostTensor::new([4, 64], a_data.clone()).unwrap();
    let b = HostTensor::new([128, 64], b_data.clone()).unwrap();
    let expected = magnetar_provider_cpu::matmul(&a, &b, false, true).unwrap();

    let spec = QnnGraphSpec {
        op: QnnOpKind::MatMul {
            transpose_a: false,
            transpose_b: true,
        },
        input_shapes: vec![vec![4, 64], vec![128, 64]],
        output_shape: vec![4, 128],
    };

    let t_compile = Instant::now();
    let exported = executor
        .compile_context_binary(QnnEngine::Htp, &spec)
        .unwrap();
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1_000.0;
    assert!(!exported.binary.is_empty());

    let inputs = [QnnInputData::F32(&a_data), QnnInputData::F32(&b_data)];

    let t_reload = Instant::now();
    let reloaded = executor
        .execute_context_binary(QnnEngine::Htp, &exported, &inputs)
        .unwrap();
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1_000.0;

    let err = max_abs_diff(&reloaded, &expected.data);
    eprintln!(
        "[Htp] context binary cache: bytes={} | compile+export={compile_ms:.3}ms | reload+exec={reload_ms:.3}ms | err={err:.6e}",
        exported.binary.len()
    );
    assert!(err <= 2.5e-2);
}

#[test]
#[ignore = "requires a Qualcomm target with QAIRT runtime (MAGNETAR_QNN_HARDWARE=1)"]
fn strict_routing_and_unsupported_op_fail_explicitly() {
    if !enabled() {
        return;
    }
    let provider = QnnProvider::new();
    let executor = provider.executor().expect("QnnExecutor");
    let htp_ads = qnn_kernel_advertisements(QnnEngine::Htp, QNN_PROVIDER_NAME);
    let htp_add = htp_ads.iter().find(|adv| adv.id.name == "htp-add").unwrap();
    let add_spec = shared_initial_operator_catalog()
        .get(&htp_add.implemented_operator)
        .unwrap();

    let a_id = TensorResourceId::new("int_strict_a");
    let b_id = TensorResourceId::new("int_strict_b");
    let out_id = TensorResourceId::new("int_strict_out");
    executor.write_tensor(a_id.clone(), HostTensor::new([2, 4], vec![1.0; 8]).unwrap());
    executor.write_tensor(b_id.clone(), HostTensor::new([2, 4], vec![2.0; 8]).unwrap());

    let gpu_affinity = affinity_for(QNN_PROVIDER_NAME, qnn_device_id(QnnEngine::Gpu, 0));
    let mut wrong_device_inv = KernelInvocation::new(
        KernelInvocationId::new("int_wrong_dev"),
        htp_add.implemented_operator.clone(),
        htp_add.id.clone(),
        ProviderBinding::new(QNN_PROVIDER_NAME),
        gpu_affinity.clone(),
    )
    .with_input(resource_with(
        a_id.as_str(),
        &[2, 4],
        &gpu_affinity,
        KernelMemoryClass::Device,
    ))
    .with_input(resource_with(
        b_id.as_str(),
        &[2, 4],
        &gpu_affinity,
        KernelMemoryClass::Device,
    ))
    .with_output(resource_with(
        out_id.as_str(),
        &[2, 4],
        &gpu_affinity,
        KernelMemoryClass::Device,
    ));
    wrong_device_inv.device = Some(DeviceBinding::new(qnn_device_id(QnnEngine::Gpu, 0)));

    let res = executor.execute_invocation(htp_add, add_spec, &wrong_device_inv);
    assert_eq!(res.status, KernelResultStatus::Failed);
    assert!(matches!(
        res.error,
        Some(KernelError::KernelDeviceUnsupported { .. })
    ));

    let handle = ProviderExecutionHandle::new(
        ScheduledOperationId::new(7),
        ExecutionPlanId::new("int-strict"),
        ProviderBinding::new(QNN_PROVIDER_NAME),
        Some(DeviceBinding::new(qnn_device_id(QnnEngine::Htp, 0))),
    );
    assert_eq!(
        ProviderExecutionApi::cancel(&*executor, &handle).unwrap(),
        ProviderCancellationOutcome::Unsupported
    );
}
