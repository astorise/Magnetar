//! Per-operator dispatch through the Kernel Registry and prepared plans.

use super::*;
use crate::device::DeviceType;

/// A row-wise reference projection and the dispatches that produced it.
///
/// This experimental helper is separate from production graph execution.
/// It does not qualify native BF16, optimized Providers or GPU execution.
pub struct ReferenceRowProjection {
    /// `[activation_rows, selected_rows]` logits in table-row order.
    pub logits: HostTensor,
    /// One actual Reference CPU matmul dispatch per bounded tile.
    pub dispatches: Vec<KernelDispatchResult>,
}

const MAX_ROW_PROJECTION_TILE_ROWS: u64 = 64;
const MAX_ROW_PROJECTION_TILE_ELEMENTS: u64 = 1_048_576;

fn validate_row_projection(
    hidden: &HostTensor,
    table: &crate::RowTable,
    range: &std::ops::Range<u64>,
) -> Result<(u64, u64, u64), InferenceApiError> {
    let failed = |reason: String| InferenceApiError::GenerationFailed { reason };
    let (rows, columns) = hidden
        .rows_cols()
        .map_err(|error| failed(error.to_string()))?;
    if rows == 0
        || rows > MAX_ROW_PROJECTION_TILE_ELEMENTS
        || columns != table.columns()
        || columns > MAX_ROW_PROJECTION_TILE_ELEMENTS
        || rows
            .checked_mul(columns)
            .is_none_or(|elements| elements > MAX_ROW_PROJECTION_TILE_ELEMENTS)
    {
        return Err(failed(format!(
            "row projection requires nonempty [rows, {}] activations within the tile limit",
            table.columns()
        )));
    }
    if range.start >= range.end || range.end > table.rows() {
        return Err(failed(format!(
            "row projection range {}..{} is outside {} rows or empty",
            range.start,
            range.end,
            table.rows()
        )));
    }
    let tile_rows = MAX_ROW_PROJECTION_TILE_ROWS
        .min(MAX_ROW_PROJECTION_TILE_ELEMENTS / columns)
        .min(MAX_ROW_PROJECTION_TILE_ELEMENTS / rows);
    Ok((rows, columns, tile_rows))
}

/// Multiply `[activation_rows, hidden]` activations by a row-addressed
/// `[vocabulary, hidden]` weight table, using bounded tiles and Reference CPU
/// matmul dispatches. Only a tile is converted and transposed at a time; the
/// entire table is never staged or transposed. The returned logits still
/// occupy one f32 value per activation and vocabulary entry.
/// The activation matrix and each temporary tile are limited to 1,048,576
/// elements; the caller must split longer prefills into smaller batches.
///
/// The caller must ensure the table describes the authorized output weight.
/// A Reference CPU Provider must be registered with the Runtime. Temporary
/// tensors and their allocations are managed by that Provider and Runtime.
/// This is not a production graph operator or a GPU implementation.
pub fn project_row_table_reference_cpu(
    runtime: &mut Runtime,
    hidden: &HostTensor,
    table: &crate::RowTable,
) -> Result<ReferenceRowProjection, InferenceApiError> {
    project_row_table_range_reference_cpu(runtime, hidden, table, 0..table.rows())
}

/// Project the half-open range of stored table rows through the Reference CPU.
/// The returned logits follow that range's order and contain no other rows.
/// Like [`project_row_table_reference_cpu`], this is an experimental helper,
/// separate from production graph execution.
pub fn project_row_table_range_reference_cpu(
    runtime: &mut Runtime,
    hidden: &HostTensor,
    table: &crate::RowTable,
    range: std::ops::Range<u64>,
) -> Result<ReferenceRowProjection, InferenceApiError> {
    let failed = |reason: String| InferenceApiError::GenerationFailed { reason };
    let (rows, _, _) = validate_row_projection(hidden, table, &range)?;
    let selected_rows = range.end - range.start;
    let vocabulary = usize::try_from(selected_rows)
        .map_err(|_| failed("row projection range is too large".into()))?;
    let activation_rows = usize::try_from(rows)
        .map_err(|_| failed("row projection activation count is too large".into()))?;
    let output_elements = activation_rows
        .checked_mul(vocabulary)
        .ok_or_else(|| failed("row projection output is too large".into()))?;
    let mut logits = Vec::new();
    logits
        .try_reserve_exact(output_elements)
        .map_err(|error| failed(format!("cannot allocate row projection output: {error}")))?;
    logits.resize(output_elements, 0.0);
    let mut dispatches = Vec::new();
    let range_start = range.start;
    project_row_table_tiles_reference_cpu(
        runtime,
        hidden,
        table,
        range,
        |tile, output, dispatch| {
            let tile_width = usize::try_from(tile.end - tile.start)
                .map_err(|_| failed("row projection tile is too large".into()))?;
            let offset = usize::try_from(tile.start - range_start)
                .map_err(|_| failed("row projection offset is too large".into()))?;
            for activation in 0..activation_rows {
                let source = activation * tile_width;
                let destination = activation * vocabulary + offset;
                logits[destination..destination + tile_width]
                    .copy_from_slice(&output.data[source..source + tile_width]);
            }
            dispatches.push(dispatch.clone());
            Ok(())
        },
    )?;
    Ok(ReferenceRowProjection {
        logits: HostTensor::new([rows, selected_rows], logits)
            .map_err(|error| failed(error.to_string()))?,
        dispatches,
    })
}

/// Visit each bounded output tile in table-row order, without allocating the
/// full logits matrix. Each tensor has shape `[activation_rows, tile_rows]`.
/// The callback runs after the tile's Provider resources are released. If it
/// fails, the error is returned and no subsequent tile is read or dispatched;
/// side effects from earlier callbacks are not rolled back. This experimental
/// helper is separate from prepared graph execution.
pub fn project_row_table_tiles_reference_cpu(
    runtime: &mut Runtime,
    hidden: &HostTensor,
    table: &crate::RowTable,
    range: std::ops::Range<u64>,
    mut visit: impl FnMut(
        std::ops::Range<u64>,
        &HostTensor,
        &KernelDispatchResult,
    ) -> Result<(), InferenceApiError>,
) -> Result<(), InferenceApiError> {
    let failed = |reason: String| InferenceApiError::GenerationFailed { reason };
    let (rows, columns, tile_rows) = validate_row_projection(hidden, table, &range)?;
    let activation_rows = usize::try_from(rows)
        .map_err(|_| failed("row projection activation count is too large".into()))?;
    let binding = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let provider = super::graph_execution::resolve_kernel_execution_provider(runtime, &binding)?;
    static NEXT_ROW_PROJECTION: AtomicU64 = AtomicU64::new(0);
    let mut id = NEXT_ROW_PROJECTION.load(Ordering::Relaxed);
    loop {
        let next = id
            .checked_add(1)
            .ok_or_else(|| failed("row projection identifiers exhausted".into()))?;
        match NEXT_ROW_PROJECTION.compare_exchange_weak(
            id,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(current) => id = current,
        }
    }
    let namespace = format!("reference-row-projection-{id}");
    let mut temporary_inputs = Vec::new();
    let mut events = Vec::new();
    let mut ctx = FirstNativeDispatchContext {
        runtime,
        resource_namespace: Some(namespace.clone()),
        private_input_resources: Some(&mut temporary_inputs),
        provider,
        prepared_plan: None,
        graph: None,
        sequence_length: None,
        last_provider_execution: None,
        internal_selection: None,
        bounded_kv_edges: BTreeMap::new(),
        node_events: &mut events,
    };
    let mut start = range.start;
    while start < range.end {
        let end = start.saturating_add(tile_rows).min(range.end);
        let indices: Vec<_> = (start..end).collect();
        table.prefetch(&indices);
        let values = table
            .read_rows(&indices)
            .map_err(|error| failed(format!("cannot read projection rows: {error}")))?;
        let stored = HostTensor::new([end - start, columns], values)
            .map_err(|error| failed(error.to_string()))?;
        let transposed = transpose_rows_cols(&stored).map_err(|error| failed(error.to_string()))?;
        let output_id = TensorResourceId::new(format!("{namespace}.tile.{start}"));
        let target = (
            output_id.clone(),
            MemoryPlacement::ProviderOwnedOpaque(binding.clone()),
            MemoryAllocationOwner::Session(namespace.clone()),
        );
        let (dispatch, output) = dispatch_qwen_matmul(
            &mut ctx,
            "reference-row-projection",
            NodeValue::Host(hidden.clone()),
            NodeValue::Host(transposed),
            Some(target),
        )?;
        // This helper returns per-tile dispatch evidence through `visit` and
        // has no graph observer. Do not retain events for every vocabulary
        // tile when the caller uses the streaming API.
        ctx.node_events.clear();
        let output = output.into_host(&ctx.provider);
        let provider_release = ctx
            .provider
            .release_admitted_tensor(ctx.runtime.memory_mut(), &output_id)
            .map_err(|error| failed(format!("cannot release row projection output: {error}")));
        let allocation_release = if provider_release.is_ok()
            && let Some(allocation) = ctx
                .runtime
                .memory_mut()
                .remove_tensor_residency(&output_id)
                .and_then(|residency| residency.allocation)
                .filter(|allocation| ctx.runtime.memory().is_live_allocation(*allocation))
        {
            ctx.runtime
                .memory_mut()
                .release(allocation)
                .map_err(|error| {
                    failed(format!("cannot release row projection allocation: {error}"))
                })
        } else {
            Ok(())
        };
        provider_release?;
        allocation_release?;
        let output = output?;
        if output.shape.as_slice() != [rows, end - start] {
            return Err(failed(
                "row projection Provider returned an invalid tile shape".into(),
            ));
        }
        if dispatch.provider != binding {
            return Err(InferenceApiError::KernelUnavailable {
                reason: "row projection requires a Reference CPU dispatch".into(),
            });
        }
        let tile_width = usize::try_from(end - start)
            .map_err(|_| failed("row projection tile is too large".into()))?;
        if activation_rows.checked_mul(tile_width) != Some(output.data.len()) {
            return Err(failed(
                "row projection Provider returned invalid tile data".into(),
            ));
        }
        visit(start..end, &output, &dispatch)?;
        start = end;
    }
    Ok(())
}

/// Physically transposes a rank-2 [`HostTensor`], returning a `[cols, rows]`
/// tensor whose `[j, i]` entry is `tensor[i, j]`. [`dispatch_matmul`] always
/// runs an untransposed `a @ b` (matching what the portable `matmul`
/// Operator's shape rule validates -- `a[-1] == b[-2]` -- which does not
/// consult a `transpose_b` execution attribute), so a caller that needs
/// `a @ b^T` transposes `b` itself before dispatching.
pub(super) fn transpose_rows_cols(tensor: &HostTensor) -> Result<HostTensor, E2eConformanceError> {
    let (rows, cols) = tensor.rows_cols()?;
    let mut out = vec![0.0_f32; tensor.data.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[(col * rows + row) as usize] = tensor.data[(row * cols + col) as usize];
        }
    }
    HostTensor::new([cols, rows], out).map_err(E2eConformanceError::from)
}

/// Dispatches a genuine Kernel Registry -> Kernel Dispatch -> Reference CPU
/// Provider matmul computing `a @ b`, returning both the
/// [`KernelDispatchResult`] (used to build [`RuntimeGenerationExecutionEvidence`])
/// and the actual output tensor the Provider computed and wrote back.
///
/// This exists so evidence is always drawn from the dispatch that produced
/// the data a caller returns, rather than from an unrelated "proof"
/// computation whose result is discarded: the caller reads the returned
/// output tensor -- not a value it computed independently -- so a dispatch
/// that never ran, or that ran over different data, cannot produce evidence
/// for logits it did not causally produce.
pub(super) fn dispatch_matmul(
    runtime: &Runtime,
    a: &HostTensor,
    b: &HostTensor,
) -> Result<(KernelDispatchResult, HostTensor), InferenceApiError> {
    dispatch_matmul_with_prepared_plan(runtime, a, b, "matmul", None)
}

pub(super) fn dispatch_matmul_with_prepared_plan(
    runtime: &Runtime,
    a: &HostTensor,
    b: &HostTensor,
    operation_id: &str,
    prepared_plan: Option<&PreparedExecutionPlan>,
) -> Result<(KernelDispatchResult, HostTensor), InferenceApiError> {
    let advertisements = reference_cpu_kernel_advertisements();
    let matmul_operator = advertisements
        .iter()
        .find(|advertisement| advertisement.implemented_operator.name() == "matmul")
        .map(|advertisement| advertisement.implemented_operator.clone())
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: "Reference CPU fixture does not advertise matmul".into(),
        })?;
    let to_generation_failed = |error: ReferenceCpuError| InferenceApiError::GenerationFailed {
        reason: error.to_string(),
    };
    let (a_rows, a_cols) = a.rows_cols().map_err(to_generation_failed)?;
    let (b_rows, b_cols) = b.rows_cols().map_err(to_generation_failed)?;
    let out_rows = a_rows;
    let out_cols = b_cols;

    let dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    let a_descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([a_rows, a_cols]),
        dtype.clone(),
        LayoutDescriptor::Contiguous,
    );
    let b_descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([b_rows, b_cols]),
        dtype.clone(),
        LayoutDescriptor::Contiguous,
    );
    let output_descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([out_rows, out_cols]),
        dtype,
        LayoutDescriptor::Contiguous,
    );
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME))
        .with_execution_context(runtime.context().id());

    let input_a = TensorResourceDescriptor::new(
        TensorResourceId::new("e2e-runtime-generation-a"),
        a_descriptor,
        affinity.clone(),
    );
    let input_b = TensorResourceDescriptor::new(
        TensorResourceId::new("e2e-runtime-generation-b"),
        b_descriptor,
        affinity.clone(),
    );
    let output = TensorResourceDescriptor::new(
        TensorResourceId::new("e2e-runtime-generation-logits"),
        output_descriptor,
        affinity,
    );
    let selection_request = KernelSelectionRequest::new(
        "e2e-runtime-generation-step",
        matmul_operator,
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(KernelResource::new(
        input_a.clone(),
        KernelMemoryClass::Host,
    ))
    .with_input(KernelResource::new(
        input_b.clone(),
        KernelMemoryClass::Host,
    ))
    .with_output(KernelResource::new(output.clone(), KernelMemoryClass::Host));
    let selected = if let Some(prepared_plan) = prepared_plan {
        prepared_candidate_for_operation(
            runtime,
            prepared_plan,
            operation_id,
            &selection_request.operator,
        )?
    } else {
        runtime
            .kernel_registry()
            .select(&selection_request)
            .map_err(|error| InferenceApiError::KernelUnavailable {
                reason: error.to_string(),
            })?
            .selected
            .ok_or_else(|| InferenceApiError::KernelUnavailable {
                reason: "Kernel Registry selected no Reference CPU candidate".into(),
            })?
    };
    let advertisement = runtime
        .kernel_registry()
        .active_advertisement(&selected.kernel)
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: "selected Reference CPU advertisement is no longer active".into(),
        })?;
    let mut plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new("e2e-runtime-generation-dispatch"),
        &selection_request,
        &selected,
        advertisement,
        KernelInvocationId::new("e2e-runtime-generation-invocation"),
    )
    .map_err(|error| InferenceApiError::KernelUnavailable {
        reason: format!("{error:?}"),
    })?;
    let mut dispatcher = KernelDispatcher::new();
    dispatcher
        .revalidate(runtime.kernel_registry(), &mut plan)
        .map_err(|error| InferenceApiError::KernelUnavailable {
            reason: format!("{error:?}"),
        })?;
    let provider = ReferenceCpuExecutor::new();
    provider.write_tensor(input_a.id.clone(), a.clone());
    provider.write_tensor(input_b.id.clone(), b.clone());
    let mut memory = MemoryManager::default();
    let operator_catalog = initial_operator_catalog();
    let matmul_spec = operator_catalog
        .get(&advertisement.implemented_operator)
        .map_err(|error| InferenceApiError::KernelUnavailable {
            reason: error.to_string(),
        })?;
    let kernel_result = provider.execute_invocation_with_memory_manager(
        advertisement,
        matmul_spec,
        &plan.invocation,
        &mut memory,
    );
    let dispatch_result = KernelDispatchResult::from_kernel_result(&plan, kernel_result);
    if dispatch_result.status != KernelResultStatus::Succeeded {
        return Err(InferenceApiError::ProviderUnavailable {
            reason: format!(
                "Reference CPU matmul dispatch failed: {:?}",
                dispatch_result.error
            ),
        });
    }
    let output_tensor =
        provider
            .read_tensor(&output.id)
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "Reference CPU matmul dispatch produced no output tensor".into(),
            })?;
    Ok((dispatch_result, output_tensor))
}

pub(super) fn f32_tensor_descriptor(tensor: &HostTensor) -> TensorDescriptor {
    f32_tensor_descriptor_from_shape(&tensor.shape)
}

pub(super) fn shape_rows_cols(shape: &[u64]) -> Result<(u64, u64), InferenceApiError> {
    match shape {
        [rows, cols] => Ok((*rows, *cols)),
        other => Err(InferenceApiError::GraphPlanningFailed {
            reason: format!("expected rank-2 tensor, got shape {other:?}"),
        }),
    }
}

pub(super) fn f32_tensor_descriptor_from_shape(shape: &[u64]) -> TensorDescriptor {
    TensorDescriptor::new(
        ShapeDescriptor::new(shape.to_vec()),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    )
}

/// One node's resolved input *or* output: either real host bytes, or an
/// existing device-resident (or otherwise Provider-opaque) resource this
/// dispatch can reuse/leave in place instead of downloading and
/// re-uploading a copy under a fresh id
/// (`enable-device-resident-kernel-chaining`'s input-side passthrough
/// decision, extended to outputs by
/// `unify-provider-output-admission-and-residency`'s Decision 3). `shape`
/// is carried alongside `Resident` because `TensorValue::Opaque` itself
/// carries no metadata -- callers that only need shape (matmul's
/// `rows_cols`, embedding's `sequence_length`, `bindings`' own
/// bookkeeping, ...) never have to materialize the value just to read it.
#[derive(Clone)]
pub(super) enum NodeValue {
    Host(HostTensor),
    Resident {
        id: TensorResourceId,
        shape: Vec<u64>,
    },
}

impl NodeValue {
    pub(super) fn shape(&self) -> &[u64] {
        match self {
            Self::Host(tensor) => &tensor.shape,
            Self::Resident { shape, .. } => shape,
        }
    }

    pub(super) fn rows_cols(&self) -> Result<(u64, u64), InferenceApiError> {
        shape_rows_cols(self.shape())
    }

    /// Materializes to real host bytes, downloading only if this value
    /// wasn't already host-shaped. Used for the operators
    /// (`rmsnorm`'s weight broadcast, `rope`'s per-head slicing) that
    /// genuinely manipulate raw floats in Rust rather than only forwarding
    /// the value to a Kernel dispatch.
    pub(super) fn into_host(
        self,
        provider: &Arc<dyn ProviderExecutionApi>,
    ) -> Result<HostTensor, InferenceApiError> {
        match self {
            Self::Host(tensor) => Ok(tensor),
            Self::Resident { id, .. } => {
                provider
                    .read_tensor(&id)
                    .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                        reason: format!("no materialized data for resident resource '{id}'"),
                    })
            }
        }
    }
}

/// One input resource ready to hand to
/// [`dispatch_reference_cpu_operator_multi`]: either fresh host bytes that
/// still need writing under a newly synthesized id (today's behavior), or
/// an existing resource this dispatch reuses by id with no write at all.
pub(super) enum NodeInputResource {
    Fresh(TensorResourceId, TensorDescriptor, HostTensor),
    Resident(TensorResourceId, TensorDescriptor),
}

/// Builds a [`NodeInputResource`] for one named input argument (`suffix`,
/// e.g. `"a"`/`"b"`) of `operation_id`'s dispatch.
pub(super) fn node_input_resource(
    operation_id: &str,
    suffix: &str,
    value: NodeValue,
) -> NodeInputResource {
    match value {
        NodeValue::Host(tensor) => {
            let descriptor = f32_tensor_descriptor(&tensor);
            NodeInputResource::Fresh(
                TensorResourceId::new(format!("{operation_id}.{suffix}")),
                descriptor,
                tensor,
            )
        }
        NodeValue::Resident { id, shape } => {
            NodeInputResource::Resident(id, f32_tensor_descriptor_from_shape(&shape))
        }
    }
}

/// Whether a [`KernelMemoryClass`] is host-accessible (matching
/// [`TensorMemoryClass::is_host_accessible`]).
const fn is_host_memory_class(class: KernelMemoryClass) -> bool {
    matches!(
        class,
        KernelMemoryClass::Host
            | KernelMemoryClass::PinnedHost
            | KernelMemoryClass::Unified
            | KernelMemoryClass::Shared
    )
}

/// Bitmask helper for collecting advertised [`KernelMemoryClass`] values
/// without heap allocation on the per-node dispatch path.
#[derive(Clone, Copy, Default)]
struct MemoryClassFlags(u8);

impl MemoryClassFlags {
    const fn bit(class: KernelMemoryClass) -> u8 {
        match class {
            KernelMemoryClass::Host => 1 << 0,
            KernelMemoryClass::PinnedHost => 1 << 1,
            KernelMemoryClass::Device => 1 << 2,
            KernelMemoryClass::Unified => 1 << 3,
            KernelMemoryClass::Shared => 1 << 4,
            KernelMemoryClass::ProviderOwned => 1 << 5,
            KernelMemoryClass::BrowserLinearMemory => 1 << 6,
            KernelMemoryClass::FutureWebGpuBuffer => 1 << 7,
        }
    }

    fn extend(&mut self, classes: &BTreeSet<KernelMemoryClass>) {
        for &class in classes {
            self.0 |= Self::bit(class);
        }
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn contains(self, class: KernelMemoryClass) -> bool {
        (self.0 & Self::bit(class)) != 0
    }

    /// Selects the preferred memory class from this non-empty set.
    ///
    /// When `prefers_host` is true (e.g. a CPU device), host-accessible
    /// classes take precedence over `Device`; otherwise `Device` wins over
    /// host-accessible classes so multi-class GPU accelerators (such as Metal
    /// advertising `{Device, Unified}` or CUDA advertising
    /// `{Device, PinnedHost}`) remain device-resident.
    const fn preferred(self, prefers_host: bool) -> Option<KernelMemoryClass> {
        if self.is_empty() {
            return None;
        }
        let order = if prefers_host {
            [
                KernelMemoryClass::Host,
                KernelMemoryClass::Unified,
                KernelMemoryClass::Shared,
                KernelMemoryClass::PinnedHost,
                KernelMemoryClass::Device,
                KernelMemoryClass::ProviderOwned,
                KernelMemoryClass::BrowserLinearMemory,
                KernelMemoryClass::FutureWebGpuBuffer,
            ]
        } else {
            [
                KernelMemoryClass::Device,
                KernelMemoryClass::Host,
                KernelMemoryClass::Unified,
                KernelMemoryClass::Shared,
                KernelMemoryClass::PinnedHost,
                KernelMemoryClass::ProviderOwned,
                KernelMemoryClass::BrowserLinearMemory,
                KernelMemoryClass::FutureWebGpuBuffer,
            ]
        };
        let mut index = 0;
        while index < order.len() {
            let class = order[index];
            if self.contains(class) {
                return Some(class);
            }
            index += 1;
        }
        None
    }
}

fn preferred_memory_class(
    classes: &BTreeSet<KernelMemoryClass>,
    prefers_host: bool,
) -> Option<KernelMemoryClass> {
    let mut flags = MemoryClassFlags::default();
    flags.extend(classes);
    flags.preferred(prefers_host)
}

/// Resolves the [`KernelMemoryClass`] for a `(provider, device, kernel)`
/// combination from contractual capability metadata registered on `runtime`,
/// rather than matching hardcoded provider names:
///
/// 1. The bound kernel's active [`KernelAdvertisement::memory_classes`], if
///    non-empty.
/// 2. The bound device's [`DeviceMetadata::memory_class_support`], if
///    non-empty; otherwise its [`DeviceType`] (`Cpu` -> `Host`, else
///    `Device`).
/// 3. The provider's registered devices: the union of their
///    `memory_class_support`, else `Host` iff every registered device is
///    [`DeviceType::Cpu`].
/// 4. The provider's active kernel advertisements (for providers that
///    register kernel advertisements without registering a device descriptor).
/// 5. [`KernelMemoryClass::Device`] when no capability metadata is registered
///    for `provider` (fail-safe for unregistered device-bound plans).
pub(super) fn provider_memory_class(
    runtime: &Runtime,
    provider: &ProviderBinding,
    device: Option<&DeviceBinding>,
    kernel: Option<&KernelId>,
) -> KernelMemoryClass {
    let bound_device = device.and_then(|binding| runtime.device(binding.id()));
    let device_prefers_host = bound_device.map(|dev| dev.device_type() == DeviceType::Cpu);

    let mut scan_cache: Option<(MemoryClassFlags, usize, bool)> = None;
    let mut scan_provider_devices = || -> (MemoryClassFlags, usize, bool) {
        if let Some(summary) = scan_cache {
            return summary;
        }
        let mut flags = MemoryClassFlags::default();
        let mut count = 0usize;
        let mut all_cpu = true;
        for dev in runtime
            .providers()
            .registry()
            .devices_for_provider(provider.as_str())
        {
            count += 1;
            all_cpu &= dev.device_type() == DeviceType::Cpu;
            flags.extend(&dev.metadata().memory_class_support);
        }
        let summary = (flags, count, all_cpu);
        scan_cache = Some(summary);
        summary
    };

    if let Some(kernel_id) = kernel
        && let Some(advertisement) = runtime.kernel_registry().active_advertisement(kernel_id)
        && !advertisement.memory_classes.is_empty()
    {
        let prefers_host = device_prefers_host.unwrap_or_else(|| {
            let (_flags, count, all_cpu) = scan_provider_devices();
            count > 0 && all_cpu
        });
        if let Some(class) = preferred_memory_class(&advertisement.memory_classes, prefers_host) {
            return class;
        }
    }

    if let Some(dev) = bound_device {
        let prefers_host = dev.device_type() == DeviceType::Cpu;
        if let Some(class) =
            preferred_memory_class(&dev.metadata().memory_class_support, prefers_host)
        {
            return class;
        }
        return if prefers_host {
            KernelMemoryClass::Host
        } else {
            KernelMemoryClass::Device
        };
    }

    let (provider_device_flags, provider_device_count, provider_devices_all_cpu) =
        scan_provider_devices();
    if provider_device_count > 0 {
        if let Some(class) = provider_device_flags.preferred(provider_devices_all_cpu) {
            return class;
        }
        return if provider_devices_all_cpu {
            KernelMemoryClass::Host
        } else {
            KernelMemoryClass::Device
        };
    }

    let mut ad_flags = MemoryClassFlags::default();
    for entry in runtime.kernel_registry().selectable_entries() {
        if entry.advertisement.id.provider == *provider {
            ad_flags.extend(&entry.advertisement.memory_classes);
        }
    }
    if let Some(class) = ad_flags.preferred(false) {
        return class;
    }

    KernelMemoryClass::Device
}

/// The `KernelMemoryClass` this dispatch's resources should advertise:
/// derived from the Prepared Plan's resolved binding and the contractual
/// capability metadata registered on `runtime` (kernel advertisement
/// `memory_classes`, device `memory_class_support` / `DeviceType`),
/// defaulting to `Host` when no Prepared Plan binding exists (the fallback /
/// test-oracle path).
pub(super) fn resolved_kernel_memory_class(
    runtime: &Runtime,
    prepared_plan: Option<&PreparedExecutionPlan>,
    node: &ExecutionNodeId,
) -> KernelMemoryClass {
    let Some(prepared_plan) = prepared_plan else {
        return KernelMemoryClass::Host;
    };
    let Some(binding) = prepared_plan.node_binding(node) else {
        return KernelMemoryClass::Host;
    };
    provider_memory_class(
        runtime,
        &binding.provider,
        binding.device.as_ref(),
        Some(&binding.kernel),
    )
}

/// Resolves the fallback host-capable [`ProviderBinding`] from the providers
/// registered on `runtime`.
///
/// Order of resolution:
/// 1. [`REFERENCE_CPU_PROVIDER_NAME`] if explicitly registered (preserves
///    existing behavior when both a custom CPU provider and Reference CPU are
///    registered).
/// 2. The first registered provider (in deterministic `BTreeMap` name order)
///    whose registered devices are all [`DeviceType::Cpu`].
/// 3. The first registered provider with no registered devices whose active
///    kernel advertisements declare exclusively host-accessible memory classes.
/// 4. [`REFERENCE_CPU_PROVIDER_NAME`] when no host-capable provider is
///    registered (preserving fail-closed diagnostics for GPU-only or empty
///    runtimes).
pub(super) fn default_host_provider_binding(runtime: &Runtime) -> ProviderBinding {
    let providers = runtime.providers();
    if providers.provider(REFERENCE_CPU_PROVIDER_NAME).is_some() {
        return ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    }

    let registry = providers.registry();
    let mut deviceless_providers = Vec::new();
    for name in providers.provider_names() {
        let mut device_count = 0usize;
        let mut all_cpu = true;
        for device in registry.devices_for_provider(name) {
            device_count += 1;
            all_cpu &= device.device_type() == DeviceType::Cpu;
        }
        if device_count > 0 {
            if all_cpu {
                return ProviderBinding::new(name);
            }
        } else {
            deviceless_providers.push(name);
        }
    }

    for name in deviceless_providers {
        let mut has_host = false;
        let mut has_non_host = false;
        for entry in runtime.kernel_registry().selectable_entries() {
            if entry.advertisement.id.provider.as_str() == name {
                for &class in &entry.advertisement.memory_classes {
                    if is_host_memory_class(class) {
                        has_host = true;
                    } else {
                        has_non_host = true;
                    }
                }
            }
        }
        if has_host && !has_non_host {
            return ProviderBinding::new(name);
        }
    }

    ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)
}

/// The `MemoryPlacement` this dispatch's *output* should be pre-admitted
/// under (`unify-provider-output-admission-and-residency`'s Decision 3):
/// mirrors whichever placement the resolved Provider's own
/// `execute_invocation_with_memory_manager` would otherwise have chosen
/// itself (`ProviderOwnedOpaque` for host-accessible / unified memory classes,
/// `Device` for device-memory bindings) -- same capability lookup as
/// [`resolved_kernel_memory_class`], kept separate since the two describe
/// different things (`KernelMemoryClass` is Kernel-selection-facing,
/// `MemoryPlacement` is Memory-Manager-facing).
pub(super) fn resolved_output_placement(
    runtime: &Runtime,
    prepared_plan: Option<&PreparedExecutionPlan>,
    node: &ExecutionNodeId,
) -> MemoryPlacement {
    let Some(prepared_plan) = prepared_plan else {
        return MemoryPlacement::ProviderOwnedOpaque(default_host_provider_binding(runtime));
    };
    let Some(binding) = prepared_plan.node_binding(node) else {
        return MemoryPlacement::ProviderOwnedOpaque(default_host_provider_binding(runtime));
    };
    let memory_class = provider_memory_class(
        runtime,
        &binding.provider,
        binding.device.as_ref(),
        Some(&binding.kernel),
    );
    if is_host_memory_class(memory_class) {
        return MemoryPlacement::ProviderOwnedOpaque(binding.provider.clone());
    }
    match &binding.device {
        Some(device) => MemoryPlacement::Device(device.clone()),
        // A non-host-memory Provider binding with no Device named is not
        // expected in practice (Device-executing Kernels always bind a
        // Device), but fails safe to the same opaque placement Reference CPU
        // uses rather than fabricating a placeholder Device identity.
        None => MemoryPlacement::ProviderOwnedOpaque(binding.provider.clone()),
    }
}

/// The `ResourceAffinity` a freshly-admitted resource for this dispatch
/// should carry (`make-first-native-cuda-hot-path-device-resident`'s
/// Decision 6): mirrors `resolved_output_placement`'s exact lookup pattern
/// rather than the previous hardcoded `REFERENCE_CPU_PROVIDER_NAME` --
/// `dispatch_reference_cpu_operator_multi` no longer has to guess which
/// Provider a node actually resolved to when the Prepared Plan already
/// says so. When no plan binding is present, falls back to the registered
/// host-capable provider resolved by [`default_host_provider_binding`].
pub(super) fn resolved_resource_affinity(
    runtime: &Runtime,
    prepared_plan: Option<&PreparedExecutionPlan>,
    node: &ExecutionNodeId,
    execution_context: ExecutionContextId,
) -> ResourceAffinity {
    let base =
        ResourceAffinity::new(FallbackClass::Transparent).with_execution_context(execution_context);
    let Some(prepared_plan) = prepared_plan else {
        return base.with_provider(default_host_provider_binding(runtime));
    };
    let Some(binding) = prepared_plan.node_binding(node) else {
        return base.with_provider(default_host_provider_binding(runtime));
    };
    let base = base.with_provider(binding.provider.clone());
    match &binding.device {
        Some(device) => base.with_device(device.clone()),
        None => base,
    }
}

/// The `ResourceAffinity` a `NodeInputResource::Resident` resource should
/// carry for this dispatch (`make-first-native-cuda-hot-path-device-
/// resident`'s Decision 6): if `id` already has a recorded
/// `TensorResidency` (a Model-Load-time weight, or an earlier producer's
/// output), its own affinity is preserved and aggregated with `dispatch_
/// affinity` through `resource-affinity`'s existing "Affinity Constraint
/// Aggregation" contract (conflict rejected, not silently overwritten).
/// A resource with no recorded residency yet (should not normally happen
/// for a caller-asserted `Resident` value, but handled rather than
/// panicking) falls back to `dispatch_affinity` alone.
pub(super) fn resident_resource_affinity(
    memory: &MemoryManager,
    id: &TensorResourceId,
    dispatch_affinity: &ResourceAffinity,
    node: &ExecutionNodeId,
) -> Result<ResourceAffinity, InferenceApiError> {
    match memory.tensor_residency(id) {
        Some(residency) => {
            AffinityConstraints::try_from_affinities([&residency.affinity, dispatch_affinity])
                .map(AffinityConstraints::into_affinity)
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "resident resource '{id}' affinity conflicts with node '{node}'s resolved Provider/Device: {error:?}"
                    ),
                })
        }
        None => Ok(dispatch_affinity.clone()),
    }
}

pub(super) struct FirstNativeDispatchContext<'a> {
    /// A single exclusive borrow (Correctif 13 / task group 7), not split
    /// into separate `runtime`/`memory` fields: `MemoryManager` is a field
    /// of `Runtime` itself, so a caller outside `runtime.rs` cannot borrow
    /// it mutably alongside an independent shared borrow of the rest of
    /// `Runtime` without either destructively swapping it out (the
    /// `std::mem::take` this replaced) or holding one exclusive borrow for
    /// everything. Any value read through `runtime` that must stay alive
    /// across a later `runtime.memory_mut()` call (e.g. a `&KernelAdvertisement`
    /// from `active_advertisement`) is cloned to an owned value at the
    /// point of lookup instead, so the two never need to overlap.
    pub(super) runtime: &'a mut Runtime,
    /// The namespace of this execution's node outputs, when they must
    /// outlive the request and never share a resource with another graph's
    /// (a recordable bucketed prefill, `replay-bucketed-prefill`). `None`:
    /// `edge.{edge}`, owned by the request's KV cache.
    pub(super) resource_namespace: Option<String>,
    /// Fresh host inputs belonging to an isolated, non-replay execution.
    /// They are scoped to this namespace and released after each dispatch.
    pub(super) private_input_resources: Option<&'a mut Vec<TensorResourceId>>,
    /// Resolved generically from Runtime's provider registration through
    /// [`ProviderExecutionApi`] (Correctif 3): no downcast to a concrete
    /// Provider type is ever performed on this hot path.
    pub(super) provider: Arc<dyn ProviderExecutionApi>,
    pub(super) prepared_plan: Option<&'a mut PreparedExecutionPlan>,
    /// The semantic graph this dispatch's nodes belong to. Required
    /// alongside `prepared_plan` to route through
    /// `PreparedExecutionPlanExecutor::prepare_node_execution` (Correctif
    /// 4): that authority revalidates the plan's graph fingerprint against
    /// the graph actually being executed, not just the operation id string.
    /// `None` only for callers that have no full graph (e.g. hand-written
    /// test oracles), which fall back to a synthetic-candidate path that
    /// production dispatch never takes.
    /// Fingerprinted once per graph execution, not per node.
    pub(super) graph: Option<FingerprintedGraph<'a>>,
    /// This generation step's token count, used to populate
    /// `PlanGuardContext::sequence_length` when revalidating a published
    /// Plan's guards (Correctif 4). An absent value is treated by
    /// `PlanGuard::SequenceRange` as out of range (fail-closed), so this
    /// SHALL be set whenever `prepared_plan` and `graph` are both `Some`.
    pub(super) sequence_length: Option<u64>,
    /// The most recent dispatch's Provider submission/completion identity
    /// (task 5.3), recorded by `dispatch_reference_cpu_operator` via the
    /// registered Provider's own [`ProviderExecutionApi::complete`] rather
    /// than a caller-fabricated id. `None` until the first successful
    /// dispatch.
    pub(super) last_provider_execution: Option<ProviderExecutionResult>,
    /// The last selection made for an Operator the Runtime adds to the step
    /// itself (the KV history append's `concat` or `kv-write`), and what it
    /// was selected for. Every layer's K and V append in a step asks the
    /// registry the same question (same operator, affinity, memory class,
    /// tensor descriptors and affinities); the registry does not change
    /// while a graph executes, so the answer is reused.
    pub(super) internal_selection: Option<(InternalSelectionKey, KernelCandidate)>,
    /// KV edges bound to an in-place KV store, with the number of leading
    /// rows attention reads from it (`append-kv-history-in-place`).
    pub(super) bounded_kv_edges: BTreeMap<TensorEdgeId, u64>,
    /// Per-node causal-chain events (Correctif 17 / task group 17), pushed
    /// directly into the caller's own `Vec` (not accumulated locally and
    /// drained only on success) as each node's dispatch progresses through
    /// `dispatch_reference_cpu_operator` and the KV-write blocks in
    /// `execute_first_native_graph_nodes` -- so a node's real events survive even if
    /// a *later* node's dispatch fails and this whole call returns early via
    /// `?`. The ultimate caller (`inference_api.rs`'s generation loop) owns
    /// the real `InferenceApiObserver` and turns each one into a redacted
    /// `InferenceApiObservation`.
    pub(super) node_events: &'a mut Vec<PerNodeCausalEvent>,
}

/// One per-node causal-chain event captured during graph dispatch
/// (Correctif 17 / task group 17): names the `ExecutionNodeId` it belongs
/// to and, for the events that produce one, the `TensorResourceId` it
/// correlates to -- so a caller can walk a *complete* per-node chain
/// (`GraphNodeReady` -> ... -> `TensorResourceProduced`, per node) rather
/// than only confirming five global evidence categories were present
/// somewhere in the whole generation step, which `validate_e2e_no_shortcuts`
/// did before this task group.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PerNodeCausalEvent {
    pub(crate) kind: InferenceApiObservationKind,
    pub(crate) node: ExecutionNodeId,
    pub(crate) resource: Option<TensorResourceId>,
    /// The Kernel, when the configuration pinned it. Its whole identity, not
    /// its name: two bundles may name a kernel alike.
    pub(crate) pinned_kernel: Option<KernelId>,
}

impl PerNodeCausalEvent {
    pub(super) fn new(kind: InferenceApiObservationKind, node: ExecutionNodeId) -> Self {
        Self {
            kind,
            node,
            resource: None,
            pinned_kernel: None,
        }
    }

    /// Names `kernel` when `pins`, the plan's, hold it.
    pub(super) fn with_pin(mut self, pins: &KernelPinSet, kernel: &KernelId) -> Self {
        if pins.contains(kernel) {
            self.pinned_kernel = Some(kernel.clone());
        }
        self
    }

    pub(super) fn with_resource(mut self, resource: TensorResourceId) -> Self {
        self.resource = Some(resource);
        self
    }
}

/// Maps a dispatch `operation_id` back to the [`ExecutionNodeId`] published
/// in the plan. Two dispatch-side conventions do not exist at the graph
/// level and must be normalized away here: a `"decode."` prefix (the decode
/// phase's dispatch labels distinguish the same underlying node from its
/// prefill counterpart) and a trailing `".head{N}"` suffix (RoPE dispatches
/// once per attention head against a single whole-tensor `rope` graph node,
/// so every per-head sub-dispatch shares that node's one binding).
pub(super) fn first_native_plan_node_id(operation_id: &str) -> ExecutionNodeId {
    let node_id = operation_id.strip_prefix("decode.").unwrap_or(operation_id);
    let node_id = match node_id.rsplit_once(".head") {
        Some((base, suffix))
            if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => node_id,
    };
    ExecutionNodeId::new(node_id)
}

pub(super) fn prepared_candidate_for_operation(
    runtime: &Runtime,
    prepared_plan: &PreparedExecutionPlan,
    operation_id: &str,
    operator: &OperatorId,
) -> Result<KernelCandidate, InferenceApiError> {
    let node_id = first_native_plan_node_id(operation_id);
    let binding = prepared_plan
        .node_bindings
        .iter()
        .find(|binding| binding.graph_nodes.contains(&node_id))
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: format!("prepared execution plan has no binding for node {node_id}"),
        })?;
    if binding.kernel.operator != *operator {
        return Err(InferenceApiError::KernelUnavailable {
            reason: format!(
                "prepared binding for node {node_id} targets operator {}, not {operator}",
                binding.kernel.operator
            ),
        });
    }
    let prepared_kernel =
        binding
            .prepared_kernel
            .ok_or_else(|| InferenceApiError::KernelUnavailable {
                reason: format!("prepared binding for node {node_id} has no PreparedKernelId"),
            })?;
    let prepared_generation =
        binding
            .prepared_kernel_generation
            .ok_or_else(|| InferenceApiError::KernelUnavailable {
                reason: format!(
                    "prepared binding for node {node_id} has no PreparedKernel generation"
                ),
            })?;
    let prepared = runtime
        .kernel_registry()
        .prepared_kernel(&prepared_kernel)
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: format!("PreparedKernelId {prepared_kernel} for node {node_id} is not active"),
        })?;
    if !prepared.state.is_dispatchable() {
        return Err(InferenceApiError::KernelUnavailable {
            reason: format!("PreparedKernelId {prepared_kernel} for node {node_id} is not ready"),
        });
    }
    if prepared.kernel != binding.kernel || prepared.generation != prepared_generation {
        return Err(InferenceApiError::KernelUnavailable {
            reason: format!("prepared kernel for node {node_id} does not match plan binding"),
        });
    }
    Ok(KernelCandidate {
        kernel: binding.kernel.clone(),
        provider: binding.provider.clone(),
        device: binding.device.clone(),
        operator: operator.clone(),
        compatible: true,
        dtype_compatible: true,
        layout_compatible: true,
        shape_compatible: true,
        memory_compatible: true,
        workspace_feasible: true,
        affinity_compatible: true,
        deterministic_compatible: true,
        precision_compatible: true,
        provider_ready: true,
        device_ready: true,
        provider_status: None,
        device_status: None,
        pressure_score: 0,
        conformance_status: binding.qualification_profile.clone(),
        estimated_cost: 0,
        fallback_rank: 0,
        rejection_reason: None,
    })
}

/// A resolved Kernel for one dispatch: either the authoritative
/// `PreparedPlanNodeExecution` a published Plan already validated
/// (Correctif 4's production path), or a `KernelCandidate` from the
/// synthetic-candidate or live-selection fallback paths (test oracles / no
/// Plan bound).
pub(super) enum HotPathKernelSelection {
    Prepared(PreparedPlanNodeExecution),
    Candidate(KernelCandidate),
}

impl HotPathKernelSelection {
    pub(super) fn kernel(&self) -> &KernelId {
        match self {
            Self::Prepared(prepared) => &prepared.kernel,
            Self::Candidate(candidate) => &candidate.kernel,
        }
    }
}

/// Dispatches one Reference CPU Operator node with an arbitrary number of
/// outputs -- most callers have exactly one and use
/// [`dispatch_reference_cpu_operator`]'s single-output convenience wrapper
/// below, but a genuinely multi-output Operator (e.g. `split`) needs every
/// entry of the Kernel's `KernelResult::updated_resources` bound to its own
/// requested output, not just the first (GitHub issue "First-native graph
/// executor only propagates the first output of a multi-output node").
pub(super) fn dispatch_reference_cpu_operator_multi(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeInputResource>,
    outputs: Vec<(TensorResourceId, TensorDescriptor)>,
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let result = dispatch_reference_cpu_operator_multi_inner(
        ctx,
        operation_id,
        operator,
        inputs,
        outputs,
        attributes,
    );
    let cleanup = ctx.release_private_inputs();
    match (result, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

fn dispatch_reference_cpu_operator_multi_inner(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeInputResource>,
    outputs: Vec<(TensorResourceId, TensorDescriptor)>,
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    // Correctif 17 / task group 17: this node's causal chain starts here,
    // once its inputs (written just below) are resolved and it is about to
    // be dispatched. `node` is reused for every later event this call
    // pushes, so the whole chain correlates to the same `ExecutionNodeId`
    // regardless of which selection arm (published Plan, synthetic
    // candidate, or live selection) this dispatch actually takes.
    let node = first_native_plan_node_id(operation_id);
    ctx.node_events.push(PerNodeCausalEvent::new(
        InferenceApiObservationKind::GraphNodeReady,
        node.clone(),
    ));
    let affinity = resolved_resource_affinity(
        ctx.runtime,
        ctx.prepared_plan.as_deref(),
        &node,
        ctx.runtime.context().id(),
    );
    let memory_class =
        resolved_kernel_memory_class(ctx.runtime, ctx.prepared_plan.as_deref(), &node);
    let output_resources: Vec<TensorResourceDescriptor> = outputs
        .into_iter()
        .map(|(id, descriptor)| TensorResourceDescriptor::new(id, descriptor, affinity.clone()))
        .collect();
    let mut selection_request = KernelSelectionRequest::new(
        format!("e2e-runtime-{operation_id}"),
        operator,
        affinity.clone(),
    );
    selection_request
        .outputs
        .reserve_exact(output_resources.len());
    selection_request.inputs.reserve_exact(inputs.len());
    for output_resource in &output_resources {
        selection_request = selection_request
            .with_output(KernelResource::new(output_resource.clone(), memory_class));
    }
    let mut fresh_inputs = Vec::new();
    for (input_index, input) in inputs.into_iter().enumerate() {
        let resource = match input {
            NodeInputResource::Fresh(id, descriptor, tensor) => {
                let id = ctx.private_input_id(id);
                let resource =
                    TensorResourceDescriptor::new(id.clone(), descriptor, affinity.clone());
                if super::decode_program::is_recording() {
                    fresh_inputs.push((input_index, id.clone(), tensor.clone()));
                }
                ctx.provider
                    .write_tensor(id, tensor)
                    .map_err(|error| provider_write_failed(&error, error.to_string()))?;
                resource
            }
            // Already resident under `id` in the resolved Provider's own
            // storage (this dispatch's earlier producer wrote it there,
            // or a graph input/weight was admitted under it) -- reused by
            // reference, no download-then-reupload copy. Its own recorded
            // affinity (e.g. a Model-Load-time weight's) is preserved, not
            // overwritten by this dispatch's freshly-derived one --
            // `make-first-native-cuda-hot-path-device-resident`'s Decision
            // 6 -- via `resource-affinity`'s own existing aggregation
            // contract (conflict rejected, not silently replaced).
            NodeInputResource::Resident(id, descriptor) => {
                let resolved_affinity =
                    resident_resource_affinity(ctx.runtime.memory(), &id, &affinity, &node)?;
                TensorResourceDescriptor::new(id, descriptor, resolved_affinity)
            }
        };
        selection_request =
            selection_request.with_input(KernelResource::new(resource, memory_class));
    }
    // Correctif 4: once a Plan is published, a node's execution SHALL be
    // driven directly from its `PlanNodeBinding`/`PreparedKernelId` through
    // `PreparedExecutionPlanExecutor`, not by reconstructing a synthetic,
    // always-compatible `KernelCandidate` after the fact. The synthetic
    // path (`prepared_candidate_for_operation`) survives only for callers
    // that have a `PreparedExecutionPlan` but no full `ExecutionGraph` to
    // revalidate it against -- hand-written test oracles, never production.
    let resolve_clock = ctx.runtime.phase_ledger().clock();
    let selection = match (ctx.prepared_plan.as_deref_mut(), ctx.graph.as_ref()) {
        (Some(prepared_plan), Some(graph)) => {
            let guard_context = first_native_plan_context(
                prepared_plan.scope.phase,
                ctx.sequence_length.unwrap_or(1),
            );
            let prepared = PreparedExecutionPlanExecutor::new()
                .prepare_fingerprinted_node_execution(
                    graph,
                    prepared_plan,
                    ctx.runtime.kernel_registry(),
                    &guard_context,
                    &node,
                )
                .map_err(|error| InferenceApiError::KernelUnavailable {
                    reason: format!("{operation_id}: {error:?}"),
                })?;
            ctx.node_events.push(PerNodeCausalEvent::new(
                InferenceApiObservationKind::PlanBindingResolved,
                node.clone(),
            ));
            HotPathKernelSelection::Prepared(prepared)
        }
        (Some(prepared_plan), None) => {
            HotPathKernelSelection::Candidate(prepared_candidate_for_operation(
                ctx.runtime,
                prepared_plan,
                operation_id,
                &selection_request.operator,
            )?)
        }
        (None, _) => {
            let selection = ctx
                .runtime
                .kernel_registry()
                .select(&selection_request)
                .map_err(|error| InferenceApiError::KernelUnavailable {
                    reason: format!("{operation_id}: {error}"),
                })?;
            HotPathKernelSelection::Candidate(selection.selected.ok_or_else(|| {
                InferenceApiError::KernelUnavailable {
                    reason: format!("Kernel Registry selected no candidate for {operation_id}"),
                }
            })?)
        }
    };
    if operation_id == "reference-row-projection"
        && selection.kernel().provider != ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)
    {
        return Err(InferenceApiError::KernelUnavailable {
            reason: "row projection requires a Reference CPU dispatch".into(),
        });
    }
    // Borrowed from the registry for the rest of this dispatch alongside the
    // Memory Manager and the phase ledger (task group 7 / Correctif 13), so
    // the advertisement is not copied for every node.
    let (registry, memory, phases) = ctx.runtime.kernel_registry_memory_and_phases_mut();
    let advertisement = registry
        .active_advertisement(selection.kernel())
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: format!("selected advertisement for {operation_id} is no longer active"),
        })?;
    ctx.node_events.push(
        PerNodeCausalEvent::new(
            InferenceApiObservationKind::PreparedKernelResolved,
            node.clone(),
        )
        .with_pin(
            ctx.prepared_plan
                .as_deref()
                .map_or(registry.pins(), |plan| &plan.pin_set),
            selection.kernel(),
        ),
    );
    let mut plan = match &selection {
        HotPathKernelSelection::Prepared(prepared) => {
            KernelDispatchPlan::from_prepared_node_execution_owned(
                KernelDispatchPlanId::new(format!("e2e-runtime-{operation_id}-dispatch")),
                selection_request,
                prepared,
                advertisement,
                KernelInvocationId::new(format!("e2e-runtime-{operation_id}-invocation")),
            )
        }
        HotPathKernelSelection::Candidate(candidate) => KernelDispatchPlan::from_selection(
            KernelDispatchPlanId::new(format!("e2e-runtime-{operation_id}-dispatch")),
            &selection_request,
            candidate,
            advertisement,
            KernelInvocationId::new(format!("e2e-runtime-{operation_id}-invocation")),
        ),
    }
    .map_err(|error| InferenceApiError::KernelUnavailable {
        reason: format!("{error:?}"),
    })?;
    plan.invocation.attributes = attributes;
    if advertisement.workspace.required {
        let workspace = ctx
            .provider
            .allocate_workspace(
                memory,
                advertisement.workspace.size_bytes_upper_bound.unwrap_or(1),
            )
            .map_err(|error| InferenceApiError::MemoryAdmissionFailed {
                reason: error.to_string(),
            })?;
        plan.invocation.workspace = Some(workspace);
        plan.workspace_reservation = Some(workspace);
    }
    let mut dispatcher = KernelDispatcher::for_single_dispatch();
    dispatcher
        .revalidate(registry, &mut plan)
        .map_err(|error| InferenceApiError::KernelUnavailable {
            reason: format!("{error:?}"),
        })?;
    phases.record(resolve_clock, StepPhase::KernelResolve);
    let catalog_clock = phases.clock();
    let operator_catalog = shared_initial_operator_catalog();
    let operator_spec = operator_catalog
        .get(&advertisement.implemented_operator)
        .map_err(|error| InferenceApiError::KernelUnavailable {
            reason: error.to_string(),
        })?;
    phases.record(catalog_clock, StepPhase::OperatorCatalog);
    let execute_clock = phases.clock();
    // Provider submission/completion identity (Correctif 2): `submit_kernel`
    // is what causally triggers the numerical Kernel work (Reference CPU is
    // synchronous, so it runs as part of this call); the returned handle is
    // never constructed after the fact to merely dress up evidence that
    // already happened through a different call. Resolved generically
    // through `ProviderExecutionApi` (Correctif 3): `ctx.provider` is a
    // trait object, not a concrete `ReferenceCpuExecutor`.
    let handle = ctx
        .provider
        .submit_kernel(advertisement, operator_spec, &plan.invocation, memory)
        .map_err(|error| {
            let reason = format!(
                "Reference CPU dispatch for {operation_id} could not be submitted: {error}"
            );
            provider_run_failed(&error, reason)
        })?;
    ctx.node_events.push(PerNodeCausalEvent::new(
        InferenceApiObservationKind::ProviderSubmitted,
        node.clone(),
    ));
    // Workspace is invocation-scoped: release it back to Runtime's
    // MemoryManager once this dispatch has used it, whether or not the
    // dispatch succeeded, rather than letting it accumulate as a leaked
    // allocation across every node this graph executes (task 5.4/5.5/5.6).
    if let Some(workspace) = plan.workspace_reservation {
        let _ = memory.release(workspace);
    }
    // `complete_kernel` observes the SAME work `handle` was returned for
    // above -- correlated by that handle, not fabricated -- and fails
    // structurally if the handle is somehow unknown (it cannot be completed
    // twice from this single call site, but the check keeps this path
    // honest about what "complete" means).
    let kernel_result = ctx.provider.complete_kernel(&handle).map_err(|error| {
        let reason =
            format!("Reference CPU dispatch for {operation_id} could not be completed: {error}");
        provider_run_failed(&error, reason)
    })?;
    phases.record_operator(
        execute_clock,
        StepPhase::KernelExecute,
        advertisement.implemented_operator.name(),
    );
    let dispatch_result = KernelDispatchResult::from_kernel_result(&plan, kernel_result);
    if dispatch_result.status != KernelResultStatus::Succeeded {
        return Err(kernel_failed(&dispatch_result, operation_id));
    }
    if super::decode_program::is_recording() {
        super::decode_program::note_submission(
            operation_id,
            advertisement.implemented_operator.name(),
            &plan.invocation,
            advertisement
                .workspace
                .required
                .then(|| advertisement.workspace.size_bytes_upper_bound.unwrap_or(1)),
            fresh_inputs,
        );
    }
    ctx.node_events.push(PerNodeCausalEvent::new(
        InferenceApiObservationKind::ProviderCompleted,
        node.clone(),
    ));
    // Every requested output is read back and bound to its corresponding
    // graph edge in the same order `outputs` was given, not just the
    // first -- a genuinely multi-output Operator (e.g. `split`) produces
    // one `KernelResult::updated_resources` entry per output, and each
    // needs its own `TensorResourceProduced` causal event and its own
    // read-back, the same treatment the single-output case already got.
    // Reads back through `TensorValue` (`read_tensor_value`), not the
    // `HostTensor`-typed `read_tensor` -- a Device-resident output stays
    // Opaque here (no forced download) instead of being materialized
    // unconditionally on every single dispatch
    // (`unify-provider-output-admission-and-residency`'s Decision 3: this
    // is the output-side half of the round-trip
    // `enable-device-resident-kernel-chaining` deferred).
    let mut output_tensors = Vec::with_capacity(output_resources.len());
    for output_resource in &output_resources {
        let value = ctx
            .provider
            .read_tensor_value(&output_resource.id)
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: format!(
                    "Reference CPU dispatch for {operation_id} produced no output for resource '{}'",
                    output_resource.id
                ),
            })?;
        let output_tensor = match value {
            TensorValue::Host(tensor) => NodeValue::Host(tensor),
            TensorValue::Opaque => NodeValue::Resident {
                id: output_resource.id.clone(),
                shape: output_resource.descriptor.shape.dimensions.clone(),
            },
        };
        ctx.node_events.push(
            PerNodeCausalEvent::new(
                InferenceApiObservationKind::TensorResourceProduced,
                node.clone(),
            )
            .with_resource(output_resource.id.clone()),
        );
        output_tensors.push(output_tensor);
    }
    ctx.last_provider_execution = Some(ProviderExecutionResult::completed(
        handle,
        dispatch_result.updated_resources.clone(),
    ));
    Ok((dispatch_result, output_tensors))
}

/// Single-output convenience wrapper over
/// [`dispatch_reference_cpu_operator_multi`]: almost every graph node in
/// this file's Qwen dispatch has exactly one output, and threading a
/// `Vec` through every one of those call sites for a case that structurally
/// cannot produce more than one element would only add noise.
pub(super) fn dispatch_reference_cpu_operator(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeInputResource>,
    output: (TensorResourceId, TensorDescriptor),
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let (dispatch_result, mut outputs) = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        operator,
        inputs,
        vec![output],
        attributes,
    )?;
    let output_tensor = outputs
        .pop()
        .ok_or_else(|| InferenceApiError::GenerationFailed {
            reason: format!("Reference CPU dispatch for {operation_id} produced no output"),
        })?;
    Ok((dispatch_result, output_tensor))
}

/// Why a Provider did not hold a value. A full Device is a lack of memory, as a
/// refusal of the Memory Manager is: it ends when others give theirs back, so
/// a caller may wait for that. Any other failure is final.
pub(super) fn provider_write_failed(
    error: &ProviderExecutionError,
    reason: String,
) -> InferenceApiError {
    if out_of_memory(error.code) {
        InferenceApiError::MemoryAdmissionFailed { reason }
    } else {
        InferenceApiError::ProviderTensorWriteFailed { reason }
    }
}

/// Why a Kernel was not submitted or completed, a full Device told apart as in
/// [`provider_write_failed`].
pub(super) fn provider_run_failed(
    error: &ProviderExecutionError,
    reason: String,
) -> InferenceApiError {
    if out_of_memory(error.code) {
        InferenceApiError::MemoryAdmissionFailed { reason }
    } else {
        InferenceApiError::ProviderUnavailable { reason }
    }
}

fn out_of_memory(code: ProviderExecutionErrorCode) -> bool {
    matches!(
        code,
        ProviderExecutionErrorCode::OutOfMemory | ProviderExecutionErrorCode::ResourceExhausted
    )
}

/// Why a Kernel that ran did not succeed, a full Device told apart as in
/// [`provider_write_failed`].
fn kernel_failed(result: &KernelDispatchResult, operation_id: &str) -> InferenceApiError {
    let reason = format!(
        "Reference CPU dispatch for {operation_id} failed: {:?}",
        result.error
    );
    if matches!(result.error, Some(KernelDispatchError::MemoryInfeasible(_))) {
        InferenceApiError::MemoryAdmissionFailed { reason }
    } else {
        InferenceApiError::ProviderUnavailable { reason }
    }
}

pub(super) fn runtime_generation_failed(error: impl std::fmt::Display) -> InferenceApiError {
    InferenceApiError::GenerationFailed {
        reason: error.to_string(),
    }
}

pub(super) fn dispatch_operator_id(name: &str, family: OperatorFamily) -> OperatorId {
    OperatorId::magnetar(name, 1, family)
}

/// Where a leaf `dispatch_qwen_*` function's output should live, resolved
/// once by `dispatch_first_native_graph_node` (or left `None` by callers with no
/// edge identity of their own -- RoPE's internal per-head dispatches, test
/// oracles) and threaded down to whichever function actually computes the
/// output descriptor.
pub(super) type OutputTarget = (TensorResourceId, MemoryPlacement, MemoryAllocationOwner);

/// Resolves `(TensorResourceId, TensorDescriptor)` to hand to
/// `dispatch_reference_cpu_operator[_multi]`'s `output`/`outputs`
/// parameter: when `output_target` names the graph edge's own final
/// identity, pre-admits it there and now (Runtime-side, before
/// submission -- `unify-provider-output-admission-and-residency`'s
/// Decision 3), so the Kernel writes directly into it and no later
/// download-then-reupload is needed. Otherwise (no edge identity to target)
/// falls back to synthesizing a Kernel-internal id exactly as before,
/// leaving admission to the Provider's own fallback self-admission path
/// (`unify-provider-output-admission-and-residency`'s Decision 2).
impl FirstNativeDispatchContext<'_> {
    fn private_input_id(&mut self, id: TensorResourceId) -> TensorResourceId {
        match (&self.resource_namespace, &mut self.private_input_resources) {
            (Some(namespace), Some(resources)) => {
                let id = TensorResourceId::new(format!("{namespace}.fresh.{id}"));
                resources.push(id.clone());
                id
            }
            _ => id,
        }
    }

    fn release_private_inputs(&mut self) -> Result<(), InferenceApiError> {
        let mut failure = None;
        if let Some(resources) = &mut self.private_input_resources {
            for id in resources.drain(..) {
                if let Err(error) = self.provider.release_tensor(&id) {
                    failure.get_or_insert_with(|| InferenceApiError::ProviderTensorReleaseFailed {
                        reason: format!("could not release private input '{id}': {error}"),
                    });
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// The resource a node output edge is written under.
    pub(super) fn edge_resource(&self, edge: &str) -> TensorResourceId {
        match &self.resource_namespace {
            Some(namespace) => TensorResourceId::new(format!("{namespace}.edge.{edge}")),
            None => graph_edge_resource_id(edge),
        }
    }

    /// The Memory Manager owner of node outputs.
    pub(super) fn output_owner(&self, kv_cache_id: &KvCacheId) -> MemoryAllocationOwner {
        MemoryAllocationOwner::Session(match &self.resource_namespace {
            Some(namespace) => namespace.clone(),
            None => kv_cache_id.to_string(),
        })
    }
}

pub(super) fn resolve_output_target(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    descriptor: TensorDescriptor,
    output_target: Option<OutputTarget>,
) -> Result<(TensorResourceId, TensorDescriptor), InferenceApiError> {
    match output_target {
        Some((id, placement, owner)) => {
            super::decode_program::note_admission(&id, &placement, &owner);
            ctx.runtime
                .memory_mut()
                .admit_kernel_output(
                    id.clone(),
                    &descriptor,
                    placement,
                    owner,
                    ResourceAffinity::new(FallbackClass::Transparent),
                )
                .map_err(|error| InferenceApiError::MemoryAdmissionFailed {
                    reason: format!("cannot pre-admit output for {operation_id}: {error:?}"),
                })?;
            Ok((id, descriptor))
        }
        // A namespaced execution's synthesized outputs are its own too
        // (a RoPE over a KV edge), never another graph's buffer.
        None => Ok((
            TensorResourceId::new(match &ctx.resource_namespace {
                Some(namespace) => format!("{namespace}.{operation_id}.out"),
                None => format!("{operation_id}.out"),
            }),
            descriptor,
        )),
    }
}

/// Releases a caller's pre-admission for `id` on *both* sides of the
/// admission boundary -- this Provider's own opaque storage (if the failed
/// dispatch had actually gone as far as materializing something there
/// before failing) and the Memory Manager's `TensorResidency` record plus
/// the allocation it references -- leaving no trace behind on either.
/// Reached only when a dispatch that pre-admitted its output
/// (`resolve_output_target`'s `Some` branch) subsequently fails, at *any*
/// point after admission: Kernel Registry/dispatch-plan construction (a
/// "submit-time" failure, before the Provider ever sees the invocation) or
/// the Kernel's own execution/completion (`make-first-native-cuda-hot-
/// path-device-resident`'s Decision 7 -- both failure classes are handled
/// uniformly here, by wrapping the entire post-admission call rather than
/// distinguishing where exactly it failed).
///
/// `provider.release_admitted_tensor` runs first, Memory Manager second
/// (audit-complet-cuda-hot-path-2026-09-08's Correctif B): a submit-time
/// failure never reached the Provider, so the release is a
/// correctly-`Ok(false)` no-op there -- calling it unconditionally rather
/// than trying to guess whether the Provider materialized anything is simpler
/// and no less correct, since it is documented idempotent for exactly this
/// "nothing to release" case. It also gives back what the Provider admitted
/// itself for the resource, which an earlier step may have left: no later
/// step writes a resource of a request that ends here, so nothing else
/// would. Best-effort on both sides: this runs on
/// an already-failing path, so a further failure releasing either side is
/// not itself surfaced -- the original dispatch error is what the caller
/// needs to see.
pub(super) fn rollback_pre_admitted_output(
    provider: &dyn ProviderExecutionApi,
    memory: &mut MemoryManager,
    id: &TensorResourceId,
) {
    let _ = provider.release_admitted_tensor(memory, id);
    if let Some(residency) = memory.remove_tensor_residency(id)
        && let Some(allocation) = residency.allocation
    {
        let _ = memory.release(allocation);
    }
}

/// Dispatches through `dispatch_reference_cpu_operator`, rolling back a
/// caller-pre-admitted output if the dispatch itself fails afterward -- a
/// pre-admission is a real Memory Manager allocation the caller now owns;
/// leaving it behind after a failed dispatch would be an admission leak.
/// Replaces the `resolve_output_target` + `dispatch_reference_cpu_operator`
/// pair every leaf `dispatch_qwen_*` function used to call directly, so the
/// rollback is expressed once rather than duplicated across each of them.
pub(super) fn dispatch_reference_cpu_operator_pre_admitted(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeInputResource>,
    output_descriptor: TensorDescriptor,
    output_target: Option<OutputTarget>,
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let pre_admitted = output_target.is_some();
    let output = resolve_output_target(ctx, operation_id, output_descriptor, output_target)?;
    let output_id = output.0.clone();
    let result =
        dispatch_reference_cpu_operator(ctx, operation_id, operator, inputs, output, attributes);
    if result.is_err() && pre_admitted {
        rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), &output_id);
    }
    result
}

/// `graph_fusion`'s fused matmul nodes: `matmul(a, b)` plus `extra`
/// (`matmul-bias`'s `[cols]` bias row, or `matmul-residual`'s residual).
pub(super) fn dispatch_qwen_matmul_fused(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    a: NodeValue,
    b: NodeValue,
    extra: NodeValue,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let (rows, _) = a.rows_cols()?;
    let (_, cols) = b.rows_cols()?;
    let descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([rows, cols]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        operator,
        vec![
            node_input_resource(operation_id, "a", a),
            node_input_resource(operation_id, "b", b),
            node_input_resource(operation_id, "extra", extra),
        ],
        descriptor,
        output_target,
        BTreeMap::new(),
    )
}

pub(super) fn dispatch_qwen_matmul(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    a: NodeValue,
    b: NodeValue,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let (rows, _) = a.rows_cols()?;
    let (_, cols) = b.rows_cols()?;
    let descriptor = TensorDescriptor::new(
        ShapeDescriptor::new([rows, cols]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    );
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id("matmul", OperatorFamily::LinearAlgebra),
        vec![
            node_input_resource(operation_id, "a", a),
            node_input_resource(operation_id, "b", b),
        ],
        descriptor,
        output_target,
        BTreeMap::new(),
    )
}

/// Dispatches the "concat" Operator -- KV-history concatenation
/// (`implement-device-resident-multi-step-cuda-decode`): stacks `a`'s rows
/// above `b`'s rows through the exact same generic dispatch machinery
/// every other Qwen graph node uses, instead of downloading both to host
/// and concatenating in Rust (`concat_rows`, this function's predecessor
/// in the KV-history-append block). `a` is the previous steps' historical
/// K/V, `b` is this step's newly computed K/V; mirrors
/// `dispatch_qwen_matmul`'s own pattern of computing an output shape that
/// differs from either input's own shape.
/// Everything a `concat` selection depends on besides the registry: the
/// request's affinity and memory class and each resource's descriptor and
/// affinity (not its id).
pub(super) type InternalSelectionKey = (
    OperatorId,
    ResourceAffinity,
    KernelMemoryClass,
    Vec<(TensorDescriptor, ResourceAffinity)>,
);

/// Dispatches the "concat" Operator for KV-history concatenation
/// (`implement-device-resident-multi-step-cuda-decode`): stacks `a`'s rows
/// above `b`'s rows through a real Kernel Registry selection and real
/// Provider dispatch, instead of downloading both to host and
/// concatenating in Rust (`concat_rows`, this function's predecessor in
/// the KV-history-append block).
///
/// Deliberately does *not* go through `dispatch_reference_cpu_operator[_
/// multi/_pre_admitted]`: this is Runtime-internal bookkeeping tied to
/// `real_node`'s own output edge, not itself a node the static graph
/// declares, so there is no `PreparedExecutionPlan` node binding for it
/// under any id -- attempting one either fails outright (a synthetic id
/// the graph never declared) or would silently resolve `real_node`'s own
/// *original* Kernel binding (e.g. "rope") instead of "concat" (`prepare_
/// node_execution` binds purely by node id, not by requested operator).
/// This performs a real, live Kernel Registry selection instead -- the
/// same selection logic `dispatch_reference_cpu_operator_multi`'s own
/// `(None, _)` branch already uses for a caller with no Prepared Plan at
/// all, not `prepared_candidate_for_operation`'s synthetic always-
/// compatible path -- using `real_node`'s own already-resolved,
/// already-correct resource affinity (from its real Prepared Plan
/// binding) so the selection targets the actual bound Provider (CUDA or
/// Reference CPU), not a hardcoded/default one. Never participates in the
/// per-node causal-chain contract (`GraphNodeReady`/`PlanBindingResolved`
/// etc., `validate_e2e_per_node_causal_chain`) -- the same posture the
/// plain-Rust `concat_rows` this replaces already had (zero node-level
/// observability); what changed is that this now runs against the actual
/// bound Provider's real Kernel instead of Rust host code, not the
/// observability shape.
pub(super) fn dispatch_qwen_concat(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    real_node: &ExecutionNodeId,
    a: NodeValue,
    b: NodeValue,
    output_target: Option<OutputTarget>,
) -> Result<NodeValue, InferenceApiError> {
    let (a_rows, a_cols) = a.rows_cols()?;
    let (b_rows, b_cols) = b.rows_cols()?;
    if a_cols != b_cols {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: format!(
                "graph node '{operation_id}' (operator 'concat') expects both inputs to share \
                 the same column count, got {a_cols} and {b_cols}"
            ),
        });
    }
    let output_descriptor = f32_tensor_descriptor_from_shape(&[a_rows + b_rows, a_cols]);
    let output = resolve_output_target(ctx, operation_id, output_descriptor, output_target)?;
    dispatch_runtime_internal_operator(
        ctx,
        operation_id,
        real_node,
        dispatch_operator_id("concat", OperatorFamily::Tensor),
        [("a", a), ("b", b)],
        output,
        BTreeMap::new(),
    )
}

/// Dispatches an Operator the Runtime adds to a graph step itself (the KV
/// history append's `concat` or `kv-write`), not a node of the graph: there
/// is no Prepared Plan binding for it, so its Kernel comes from a live
/// Kernel Registry selection (reused while the same request repeats within
/// a graph execution), with `real_node`'s own resolved affinity so it
/// targets the Provider that node is bound to. `output` is the resource the
/// Kernel writes, already admitted by the caller when it needs to be.
pub(super) fn dispatch_runtime_internal_operator<const N: usize>(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    real_node: &ExecutionNodeId,
    operator: OperatorId,
    inputs: [(&str, NodeValue); N],
    output: (TensorResourceId, TensorDescriptor),
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<NodeValue, InferenceApiError> {
    let result = dispatch_runtime_internal_operator_inner(
        ctx,
        operation_id,
        real_node,
        operator,
        inputs,
        output,
        attributes,
    );
    let cleanup = ctx.release_private_inputs();
    match (result, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_runtime_internal_operator_inner<const N: usize>(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    real_node: &ExecutionNodeId,
    operator: OperatorId,
    inputs: [(&str, NodeValue); N],
    output: (TensorResourceId, TensorDescriptor),
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<NodeValue, InferenceApiError> {
    let (output_id, output_descriptor) = output;
    let affinity = resolved_resource_affinity(
        ctx.runtime,
        ctx.prepared_plan.as_deref(),
        real_node,
        ctx.runtime.context().id(),
    );
    let memory_class =
        resolved_kernel_memory_class(ctx.runtime, ctx.prepared_plan.as_deref(), real_node);
    let output_resource =
        TensorResourceDescriptor::new(output_id.clone(), output_descriptor, affinity.clone());
    let mut selection_request = KernelSelectionRequest::new(
        format!("e2e-runtime-{operation_id}"),
        operator.clone(),
        affinity.clone(),
    )
    .with_output(KernelResource::new(output_resource.clone(), memory_class));
    let mut fresh_inputs = Vec::new();
    for (input_index, (name, value)) in inputs.into_iter().enumerate() {
        let input = node_input_resource(operation_id, name, value);
        let resource = match input {
            NodeInputResource::Fresh(id, descriptor, tensor) => {
                let id = ctx.private_input_id(id);
                let resource =
                    TensorResourceDescriptor::new(id.clone(), descriptor, affinity.clone());
                if super::decode_program::is_recording() {
                    fresh_inputs.push((input_index, id.clone(), tensor.clone()));
                }
                ctx.provider
                    .write_tensor(id, tensor)
                    .map_err(|error| provider_write_failed(&error, error.to_string()))?;
                resource
            }
            NodeInputResource::Resident(id, descriptor) => {
                let resolved_affinity =
                    resident_resource_affinity(ctx.runtime.memory(), &id, &affinity, real_node)?;
                TensorResourceDescriptor::new(id, descriptor, resolved_affinity)
            }
        };
        selection_request =
            selection_request.with_input(KernelResource::new(resource, memory_class));
    }
    let selection_key: InternalSelectionKey = (
        operator,
        affinity.clone(),
        memory_class,
        selection_request
            .outputs
            .iter()
            .chain(&selection_request.inputs)
            .map(|resource| {
                (
                    resource.resource.descriptor.clone(),
                    resource.resource.affinity.clone(),
                )
            })
            .collect(),
    );
    let candidate = match &ctx.internal_selection {
        Some((key, candidate)) if *key == selection_key => candidate.clone(),
        _ => {
            let registry = ctx.runtime.kernel_registry();
            let pins = ctx.prepared_plan.as_deref().map(|plan| &plan.pin_set);
            let selection = registry
                .select_under(&selection_request, pins.unwrap_or(registry.pins()))
                .map_err(|error| InferenceApiError::KernelUnavailable {
                    reason: format!("{operation_id}: {error}"),
                })?;
            let candidate =
                selection
                    .selected
                    .ok_or_else(|| InferenceApiError::KernelUnavailable {
                        reason: format!("Kernel Registry selected no candidate for {operation_id}"),
                    })?;
            ctx.internal_selection = Some((selection_key, candidate.clone()));
            candidate
        }
    };
    // Borrowed alongside the Memory Manager instead of copied, as in
    // `dispatch_reference_cpu_operator_multi`.
    let (registry, memory, _phases) = ctx.runtime.kernel_registry_memory_and_phases_mut();
    let advertisement = registry
        .active_advertisement(&candidate.kernel)
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: format!("selected advertisement for {operation_id} is no longer active"),
        })?;
    let mut plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new(format!("e2e-runtime-{operation_id}-dispatch")),
        &selection_request,
        &candidate,
        advertisement,
        KernelInvocationId::new(format!("e2e-runtime-{operation_id}-invocation")),
    )
    .map_err(|error| InferenceApiError::KernelUnavailable {
        reason: format!("{error:?}"),
    })?;
    plan.invocation.attributes = attributes;
    let handle = ctx
        .provider
        .submit_kernel(
            advertisement,
            shared_initial_operator_catalog()
                .get(&advertisement.implemented_operator)
                .map_err(|error| InferenceApiError::KernelUnavailable {
                    reason: error.to_string(),
                })?,
            &plan.invocation,
            memory,
        )
        .map_err(|error| {
            let reason = format!(
                "Reference CPU dispatch for {operation_id} could not be submitted: {error}"
            );
            provider_run_failed(&error, reason)
        })?;
    if let Some(workspace) = plan.workspace_reservation.take() {
        let _ = memory.release(workspace);
    }
    let kernel_result = ctx.provider.complete_kernel(&handle).map_err(|error| {
        let reason =
            format!("Reference CPU dispatch for {operation_id} could not be completed: {error}");
        provider_run_failed(&error, reason)
    })?;
    let dispatch_result = KernelDispatchResult::from_kernel_result(&plan, kernel_result);
    if dispatch_result.status != KernelResultStatus::Succeeded {
        return Err(kernel_failed(&dispatch_result, operation_id));
    }
    if super::decode_program::is_recording() {
        super::decode_program::note_submission(
            operation_id,
            advertisement.implemented_operator.name(),
            &plan.invocation,
            None,
            fresh_inputs,
        );
    }
    let value = ctx
        .provider
        .read_tensor_value(&output_resource.id)
        .ok_or_else(|| InferenceApiError::GenerationFailed {
            reason: format!(
                "Reference CPU dispatch for {operation_id} produced no output for resource '{}'",
                output_resource.id
            ),
        })?;
    Ok(match value {
        TensorValue::Host(tensor) => NodeValue::Host(tensor),
        TensorValue::Opaque => NodeValue::Resident {
            id: output_resource.id.clone(),
            shape: output_resource.descriptor.shape.dimensions.clone(),
        },
    })
}

pub(super) fn dispatch_qwen_unary(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    name: &str,
    family: OperatorFamily,
    input: NodeValue,
    attributes: BTreeMap<String, OperatorAttributeValue>,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let output_descriptor = f32_tensor_descriptor_from_shape(input.shape());
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id(name, family),
        vec![node_input_resource(operation_id, "input", input)],
        output_descriptor,
        output_target,
        attributes,
    )
}

pub(super) fn dispatch_qwen_binary_same_shape(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    name: &str,
    family: OperatorFamily,
    a: NodeValue,
    b: NodeValue,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let output_descriptor = f32_tensor_descriptor_from_shape(a.shape());
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id(name, family),
        vec![
            node_input_resource(operation_id, "a", a),
            node_input_resource(operation_id, "b", b),
        ],
        output_descriptor,
        output_target,
        BTreeMap::new(),
    )
}

/// Dispatches the "split" Operator -- the one genuinely multi-output node
/// this graph executor produces (`define-provider-prepared-kernel-
/// execution-contract` task group 3): halves `input`'s last dimension into
/// two independently resolvable outputs via
/// [`dispatch_reference_cpu_operator_multi`] directly (there is no
/// single-output convenience wrapper to go through here). Pre-admits both
/// `output_targets` up front, same discipline as
/// `dispatch_reference_cpu_operator_pre_admitted`'s single-output rollback,
/// extended to roll back whichever of the two targets was actually admitted
/// if either admission or the dispatch itself fails.
pub(super) fn dispatch_qwen_split(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    input: NodeValue,
    output_targets: [Option<OutputTarget>; 2],
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let (rows, cols) = input.rows_cols()?;
    if cols % 2 != 0 || cols == 0 {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: format!(
                "graph node '{operation_id}' (operator 'split') expects an even, non-zero last dimension, got {cols}"
            ),
        });
    }
    let half_descriptor = f32_tensor_descriptor_from_shape(&[rows, cols / 2]);
    let [left_target, right_target] = output_targets;
    let left_pre_admitted = left_target.is_some();
    let left_output = resolve_output_target(
        ctx,
        &format!("{operation_id}.left"),
        half_descriptor.clone(),
        left_target,
    )?;
    let left_output_id = left_output.0.clone();
    let right_pre_admitted = right_target.is_some();
    let right_output = match resolve_output_target(
        ctx,
        &format!("{operation_id}.right"),
        half_descriptor,
        right_target,
    ) {
        Ok(output) => output,
        Err(error) => {
            if left_pre_admitted {
                rollback_pre_admitted_output(
                    &*ctx.provider,
                    ctx.runtime.memory_mut(),
                    &left_output_id,
                );
            }
            return Err(error);
        }
    };
    let right_output_id = right_output.0.clone();
    let result = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        dispatch_operator_id("split", OperatorFamily::Tensor),
        vec![node_input_resource(operation_id, "input", input)],
        vec![left_output, right_output],
        // `head_count` splits each head's block (`split-per-head`).
        attributes,
    );
    if result.is_err() {
        if left_pre_admitted {
            rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), &left_output_id);
        }
        if right_pre_admitted {
            rollback_pre_admitted_output(
                &*ctx.provider,
                ctx.runtime.memory_mut(),
                &right_output_id,
            );
        }
    }
    result
}

/// Admit all three pure mixer outputs before submission and release every
/// admitted resource if admission or execution fails.
pub(super) fn dispatch_three_output_mixer(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 3],
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let descriptors =
        [0, 1, 2].map(|index| f32_tensor_descriptor_from_shape(inputs[index].shape()));
    let resources: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(index, value)| node_input_resource(operation_id, &format!("input{index}"), value))
        .collect();
    for (index, target) in targets.iter().enumerate() {
        let aliases_input = resources.iter().any(|resource| match resource {
            NodeInputResource::Fresh(id, ..) | NodeInputResource::Resident(id, ..) => {
                id == &target.0
            }
        });
        if aliases_input || targets[..index].iter().any(|other| other.0 == target.0) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "graph node '{operation_id}' aliases a mixer output with an input or another output"
                ),
            });
        }
    }
    let mut outputs = Vec::with_capacity(3);
    for (index, (target, descriptor)) in targets.into_iter().zip(descriptors).enumerate() {
        match resolve_output_target(
            ctx,
            &format!("{operation_id}.output{index}"),
            descriptor,
            Some(target),
        ) {
            Ok(output) => outputs.push(output),
            Err(error) => {
                for (id, _) in &outputs {
                    rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
                }
                return Err(error);
            }
        }
    }
    let admitted: Vec<_> = outputs.iter().map(|(id, _)| id.clone()).collect();
    let result = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        operator,
        resources,
        outputs,
        attributes,
    );
    if result.is_err() {
        for id in &admitted {
            rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
        }
    }
    result
}

/// Admit every output of a pure operator whose output shapes are known up
/// front (`support-qwen38-flash-next` lot 3), submit it, and release every
/// admitted resource if admission or execution fails.
pub(super) fn dispatch_pure_operator_outputs(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeValue>,
    targets: Vec<OutputTarget>,
    shapes: &[Vec<u64>],
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    if targets.len() != shapes.len() {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: format!("graph node '{operation_id}' has mismatched output targets"),
        });
    }
    let resources: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(index, value)| node_input_resource(operation_id, &format!("input{index}"), value))
        .collect();
    for (index, target) in targets.iter().enumerate() {
        let aliases_input = resources.iter().any(|resource| match resource {
            NodeInputResource::Fresh(id, ..) | NodeInputResource::Resident(id, ..) => {
                id == &target.0
            }
        });
        if aliases_input || targets[..index].iter().any(|other| other.0 == target.0) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "graph node '{operation_id}' aliases an output with an input or another output"
                ),
            });
        }
    }
    let mut outputs = Vec::with_capacity(targets.len());
    for (index, (target, shape)) in targets.into_iter().zip(shapes).enumerate() {
        match resolve_output_target(
            ctx,
            &format!("{operation_id}.output{index}"),
            f32_tensor_descriptor_from_shape(shape),
            Some(target),
        ) {
            Ok(output) => outputs.push(output),
            Err(error) => {
                for (id, _) in &outputs {
                    rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
                }
                return Err(error);
            }
        }
    }
    let admitted: Vec<_> = outputs.iter().map(|(id, _)| id.clone()).collect();
    let result = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        operator,
        resources,
        outputs,
        attributes,
    );
    if result.is_err() {
        for id in &admitted {
            rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
        }
    }
    result
}

/// Admit all outputs of the pure Mamba-3 recurrence atomically and roll back
/// each admission if a later allocation or the Kernel submission fails.
pub(super) fn dispatch_mamba3_mimo(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 5],
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let descriptors =
        [2, 8, 9, 10, 11].map(|index| f32_tensor_descriptor_from_shape(inputs[index].shape()));
    dispatch_five_output(
        ctx,
        operation_id,
        dispatch_operator_id("mamba3-mimo", OperatorFamily::LinearAlgebra),
        inputs,
        targets,
        attributes,
        descriptors,
    )
}

/// Dispatch the projected mixer, whose first output flattens heads and channels.
pub(super) fn dispatch_mamba3_mixer(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 5],
    attributes: BTreeMap<String, OperatorAttributeValue>,
    output_shape: [u64; 2],
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let descriptors = [
        f32_tensor_descriptor_from_shape(&output_shape),
        f32_tensor_descriptor_from_shape(inputs[1].shape()),
        f32_tensor_descriptor_from_shape(inputs[2].shape()),
        f32_tensor_descriptor_from_shape(inputs[3].shape()),
        f32_tensor_descriptor_from_shape(inputs[4].shape()),
    ];
    dispatch_five_output(
        ctx,
        operation_id,
        dispatch_operator_id("mamba3-mixer", OperatorFamily::LinearAlgebra),
        inputs,
        targets,
        attributes,
        descriptors,
    )
}

/// Dispatch projected attention with distinct raw state and growing histories.
pub(super) fn dispatch_projected_differential_attention(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator_name: &str,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 5],
    attributes: BTreeMap<String, OperatorAttributeValue>,
    shapes: ([u64; 3], [u64; 3]),
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let (output_shape, history_shape) = shapes;
    let descriptors = [
        f32_tensor_descriptor_from_shape(&output_shape),
        f32_tensor_descriptor_from_shape(inputs[1].shape()),
        f32_tensor_descriptor_from_shape(inputs[2].shape()),
        f32_tensor_descriptor_from_shape(&history_shape),
        f32_tensor_descriptor_from_shape(&history_shape),
    ];
    dispatch_five_output(
        ctx,
        operation_id,
        dispatch_operator_id(operator_name, OperatorFamily::Attention),
        inputs,
        targets,
        attributes,
        descriptors,
    )
}

fn dispatch_five_output(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    operator: OperatorId,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 5],
    attributes: BTreeMap<String, OperatorAttributeValue>,
    descriptors: [TensorDescriptor; 5],
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let resources: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(index, value)| node_input_resource(operation_id, &format!("input{index}"), value))
        .collect();
    for (index, target) in targets.iter().enumerate() {
        let aliases_input = resources.iter().any(|resource| match resource {
            NodeInputResource::Fresh(id, ..) | NodeInputResource::Resident(id, ..) => {
                id == &target.0
            }
        });
        if aliases_input || targets[..index].iter().any(|other| other.0 == target.0) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "graph node '{operation_id}' aliases a multi-output value with an input or another output"
                ),
            });
        }
    }
    let mut outputs = Vec::with_capacity(5);
    for (index, (target, descriptor)) in targets.into_iter().zip(descriptors).enumerate() {
        match resolve_output_target(
            ctx,
            &format!("{operation_id}.output{index}"),
            descriptor,
            Some(target),
        ) {
            Ok(output) => outputs.push(output),
            Err(error) => {
                for (id, _) in &outputs {
                    rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
                }
                return Err(error);
            }
        }
    }
    let admitted: Vec<_> = outputs.iter().map(|(id, _)| id.clone()).collect();
    let result = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        operator,
        resources,
        outputs,
        attributes,
    );
    if result.is_err() {
        for id in &admitted {
            rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
        }
    }
    result
}

/// Admit both pure token-shift outputs together and discard them on failure.
pub(super) fn dispatch_token_shift(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    inputs: Vec<NodeValue>,
    targets: [OutputTarget; 2],
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let descriptors = [0, 3].map(|index| f32_tensor_descriptor_from_shape(inputs[index].shape()));
    let resources: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(index, value)| node_input_resource(operation_id, &format!("input{index}"), value))
        .collect();
    for (index, target) in targets.iter().enumerate() {
        let aliases_input = resources.iter().any(|resource| match resource {
            NodeInputResource::Fresh(id, ..) | NodeInputResource::Resident(id, ..) => {
                id == &target.0
            }
        });
        if aliases_input || targets[..index].iter().any(|other| other.0 == target.0) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "graph node '{operation_id}' aliases a token-shift output with an input or another output"
                ),
            });
        }
    }
    let mut outputs = Vec::with_capacity(2);
    for (index, (target, descriptor)) in targets.into_iter().zip(descriptors).enumerate() {
        match resolve_output_target(
            ctx,
            &format!("{operation_id}.output{index}"),
            descriptor,
            Some(target),
        ) {
            Ok(output) => outputs.push(output),
            Err(error) => {
                for (id, _) in &outputs {
                    rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
                }
                return Err(error);
            }
        }
    }
    let admitted: Vec<_> = outputs.iter().map(|(id, _)| id.clone()).collect();
    let result = dispatch_reference_cpu_operator_multi(
        ctx,
        operation_id,
        dispatch_operator_id("token-shift", OperatorFamily::Tensor),
        resources,
        outputs,
        attributes,
    );
    if result.is_err() {
        for id in &admitted {
            rollback_pre_admitted_output(&*ctx.provider, ctx.runtime.memory_mut(), id);
        }
    }
    result
}

/// Both real Kernels behind this Operator (`providers/cpu::rmsnorm`,
/// `providers/cuda::CudaKernels::rmsnorm`) derive `cols` from `input`'s own
/// shape and accept a `[cols]`-shaped `weight` directly, broadcasting it
/// internally -- confirmed by reading both directly
/// (`make-first-native-cuda-hot-path-device-resident` task 2.1). The
/// per-row broadcast this function used to perform in Rust before
/// dispatch was unneeded duplication of work every real Kernel already
/// does, and forced both inputs to materialize to `HostTensor` even when
/// one or both were already Device-resident. `input`/`weight` are
/// `NodeValue` now, passed straight through to `node_input_resource`
/// exactly like `dispatch_qwen_matmul`'s inputs.
pub(super) fn dispatch_qwen_rmsnorm(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    input: NodeValue,
    weight: NodeValue,
    epsilon: f32,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    dispatch_rmsnorm_node(
        ctx,
        operation_id,
        input,
        Some(weight),
        epsilon,
        &BTreeMap::new(),
        output_target,
    )
}

/// The `rmsnorm` node attributes forwarded to the Kernel when the graph sets
/// them (`dispatch-layered-model-forms`): per-head normalization, a
/// scale-less RMSNorm and a zero-centered weight (`support-qwen38-flash-next`).
const RMSNORM_NODE_ATTRIBUTES: [&str; 4] = [
    "head_count",
    "head_dimension",
    "with_scale",
    "weight_offset",
];

/// [`dispatch_qwen_rmsnorm`] for a graph node: no weight for a scale-less
/// RMSNorm, and the node's per-head attributes.
pub(super) fn dispatch_rmsnorm_node(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    input: NodeValue,
    weight: Option<NodeValue>,
    epsilon: f32,
    node_attributes: &BTreeMap<String, OperatorAttributeValue>,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "epsilon".into(),
        OperatorAttributeValue::Float(epsilon as f64),
    );
    for name in RMSNORM_NODE_ATTRIBUTES {
        if let Some(value) = node_attributes.get(name) {
            attributes.insert(name.into(), value.clone());
        }
    }
    let output_descriptor = f32_tensor_descriptor_from_shape(input.shape());
    let mut resources = vec![node_input_resource(operation_id, "input", input)];
    if let Some(weight) = weight {
        resources.push(node_input_resource(operation_id, "weight", weight));
    }
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id("rmsnorm", OperatorFamily::Normalization),
        resources,
        output_descriptor,
        output_target,
        attributes,
    )
}

/// A single Kernel invocation rotating all `head_count` head blocks of
/// `input` at once, via the `rope` Operator's `head_count` attribute
/// (`make-first-native-cuda-hot-path-device-resident`) -- replaces the
/// former `dispatch_qwen_rope_per_head`, which dispatched one Kernel
/// invocation per head by slicing/reassembling real bytes in Rust. `input`
/// is `NodeValue`-eligible for Resident passthrough like every other
/// operator here, since this is now a genuine single Kernel dispatch
/// rather than a Rust-computed reassembly of several.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_qwen_rope(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    input: NodeValue,
    head_count: u64,
    rope_config: &FirstNativeRopeConfig,
    pairing: RopePairing,
    frequency_scaling: Option<&crate::operator::RopeBandedFrequencyScaling>,
    position_offset: u64,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    dispatch_rope_node(
        ctx,
        operation_id,
        input,
        head_count,
        rope_config,
        pairing,
        frequency_scaling,
        None,
        None,
        RopePositions::From(position_offset),
        output_target,
    )
}

/// Where the rows of a rotation stand.
pub(super) enum RopePositions {
    /// Consecutive tokens of one sequence, the first at this position.
    From(u64),
    /// One token of as many sessions, each at its own position
    /// (`rope-by-row`, `decode-sessions-in-one-pass`).
    ByRow(NodeValue),
}

/// [`dispatch_qwen_rope`] for a graph node, with its partial rotation
/// (`dispatch-layered-model-forms`): only the first
/// `floor(factor * dimension / 2)` pairs rotate.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_rope_node(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    input: NodeValue,
    head_count: u64,
    rope_config: &FirstNativeRopeConfig,
    pairing: RopePairing,
    frequency_scaling: Option<&crate::operator::RopeBandedFrequencyScaling>,
    yarn: Option<&crate::operator::RopeYarnFrequencyScaling>,
    partial_rotary_factor: Option<f64>,
    positions: RopePositions,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let mut attributes = BTreeMap::new();
    // YaRN (`express-latent-attention-forms`): the graph executor already
    // refused a Provider whose `rope` Kernels do not all declare it.
    if let Some(yarn) = yarn {
        yarn.insert_attributes(&mut attributes);
    }
    attributes.insert(
        "rotation_pairing".into(),
        OperatorAttributeValue::String(pairing.as_attribute().into()),
    );
    attributes.insert(
        "base".into(),
        OperatorAttributeValue::Float(rope_config.base),
    );
    attributes.insert(
        "scale".into(),
        OperatorAttributeValue::Float(rope_config.scale.unwrap_or(1.0)),
    );
    attributes.insert(
        "dimension".into(),
        OperatorAttributeValue::Integer(rope_config.dimension as i64),
    );
    let operator = match &positions {
        RopePositions::From(position_offset) => {
            attributes.insert(
                "position_mode".into(),
                OperatorAttributeValue::String(rope_config.position_mode.as_str().into()),
            );
            attributes.insert(
                "position_offset".into(),
                OperatorAttributeValue::Integer(*position_offset as i64),
            );
            "rope"
        }
        RopePositions::ByRow(_) => "rope-by-row",
    };
    attributes.insert(
        "head_count".into(),
        OperatorAttributeValue::Integer(head_count as i64),
    );
    if let Some(factor) = partial_rotary_factor {
        attributes.insert(
            "partial_rotary_factor".into(),
            OperatorAttributeValue::Float(factor),
        );
    }
    if let Some(scaling) = frequency_scaling {
        // A Kernel that ignored these attributes would rotate with unscaled
        // frequencies and silently degrade every token: refuse a Provider
        // whose `rope` Kernels do not all declare that they honour them.
        // (The graph of `rope-by-row` is built only for Kernels that do.)
        if operator == "rope"
            && let Some(provider) = ctx
                .prepared_plan
                .as_ref()
                .and_then(|plan| plan.node_bindings.first())
                .map(|binding| binding.provider.clone())
            && !rope_banded_scaling_supported(ctx.runtime, &provider)
        {
            return Err(InferenceApiError::KernelUnavailable {
                reason: format!(
                    "operation '{operation_id}' needs banded RoPE frequency scaling, which \
                     Provider {provider:?} does not advertise ('{}')",
                    crate::operator::ROPE_BANDED_FREQUENCY_SCALING_FEATURE
                ),
            });
        }
        scaling.insert_attributes(&mut attributes);
    }
    let output_descriptor = f32_tensor_descriptor_from_shape(input.shape());
    let mut resources = vec![node_input_resource(operation_id, "input", input)];
    if let RopePositions::ByRow(positions) = positions {
        resources.push(node_input_resource(operation_id, "positions", positions));
    }
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id(operator, OperatorFamily::PositionEncoding),
        resources,
        output_descriptor,
        output_target,
        attributes,
    )
}

/// The `attention` node attributes forwarded to the Kernel when the graph
/// sets them (`per-layer-kv-geometry`): a layer's own head geometry, its
/// sliding window and its score scale. Absent geometry falls back to the
/// architecture's.
/// The inputs an attention node carries after q, k and v.
pub(super) enum AttentionExtraInputs {
    None,
    /// The key and value projections of latent K and V
    /// (`latent_kv_width`, `chunk-latent-prefills`).
    LatentWeights([NodeValue; 2]),
    /// The key positions each query reads (`token_selection`,
    /// `support-qwen38-flash-next`).
    Selection(NodeValue),
}

const ATTENTION_NODE_ATTRIBUTES: [&str; 9] = [
    "head_count",
    "kv_head_count",
    "head_dimension",
    "window_size",
    "scale",
    // `express-latent-attention-forms`: V rows and the output narrower or
    // wider than Q/K rows.
    "value_head_dimension",
    // `cache-latent-attention-history`: V heads wider than the value.
    "value_head_stride",
    // `chunk-latent-prefills`: latent K and V, expanded by two more inputs.
    "latent_kv_width",
    // `support-qwen38-flash-next`: the keys each query reads, a fourth input.
    "token_selection",
];

/// Default attention dimensions when a graph node does not override them.
#[derive(Clone, Copy)]
pub(super) struct AttentionGeometry {
    pub(super) heads: u64,
    pub(super) kv_heads: u64,
    pub(super) head_dimension: u64,
}

impl From<&ModelComponentArchitectureMetadata> for AttentionGeometry {
    fn from(architecture: &ModelComponentArchitectureMetadata) -> Self {
        Self {
            heads: architecture.attention_head_count,
            kv_heads: architecture.kv_head_count,
            head_dimension: architecture.head_dimension,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_qwen_attention(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    q: NodeValue,
    k: NodeValue,
    v: NodeValue,
    architecture: &ModelComponentArchitectureMetadata,
    node_attributes: &BTreeMap<String, OperatorAttributeValue>,
    output_target: Option<OutputTarget>,
    key_count: Option<u64>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    dispatch_attention_with_latent_weights(
        ctx,
        operation_id,
        [q, k, v],
        AttentionExtraInputs::None,
        &AttentionGeometry::from(architecture),
        node_attributes,
        output_target,
        key_count,
    )
}

/// [`dispatch_qwen_attention`], with the key and value projections of an
/// attention over latent K and V (`latent_kv_width`,
/// `chunk-latent-prefills`) as its fourth and fifth inputs.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_attention_with_latent_weights(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    [q, k, v]: [NodeValue; 3],
    extra_inputs: AttentionExtraInputs,
    architecture: &AttentionGeometry,
    node_attributes: &BTreeMap<String, OperatorAttributeValue>,
    output_target: Option<OutputTarget>,
    key_count: Option<u64>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let mut attributes = BTreeMap::new();
    attributes.insert("causal".into(), OperatorAttributeValue::Boolean(true));
    // K and V are in-place KV stores: only their first `key_count` rows are
    // the key sequence (`append-kv-history-in-place`).
    if let Some(key_count) = key_count {
        attributes.insert(
            "key_count".into(),
            OperatorAttributeValue::Integer(key_count as i64),
        );
    }
    attributes.insert(
        "head_count".into(),
        OperatorAttributeValue::Integer(architecture.heads as i64),
    );
    attributes.insert(
        "kv_head_count".into(),
        OperatorAttributeValue::Integer(architecture.kv_heads as i64),
    );
    attributes.insert(
        "head_dimension".into(),
        OperatorAttributeValue::Integer(architecture.head_dimension as i64),
    );
    attributes.insert(
        "attention_mask_kind".into(),
        OperatorAttributeValue::String("causal".into()),
    );
    for name in ATTENTION_NODE_ATTRIBUTES {
        if let Some(value) = node_attributes.get(name) {
            attributes.insert(name.into(), value.clone());
        }
    }
    // One output row per query, `head_count * value_head_dimension` wide:
    // Q's own width unless V's head width differs.
    let mut output_shape = q.shape().to_vec();
    if let (
        Some(OperatorAttributeValue::Integer(heads)),
        Some(OperatorAttributeValue::Integer(value_width)),
        Some(last),
    ) = (
        attributes.get("head_count"),
        attributes.get("value_head_dimension"),
        output_shape.last_mut(),
    ) {
        *last = (*heads as u64).saturating_mul(*value_width as u64);
    }
    let output_descriptor = f32_tensor_descriptor_from_shape(&output_shape);
    let mut resources = vec![
        node_input_resource(operation_id, "q", q),
        node_input_resource(operation_id, "k", k),
        node_input_resource(operation_id, "v", v),
    ];
    match extra_inputs {
        AttentionExtraInputs::None => {}
        AttentionExtraInputs::LatentWeights([w_k, w_v]) => {
            resources.push(node_input_resource(operation_id, "w_k", w_k));
            resources.push(node_input_resource(operation_id, "w_v", w_v));
        }
        AttentionExtraInputs::Selection(selection) => {
            resources.push(node_input_resource(operation_id, "selection", selection));
        }
    }
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id("attention", OperatorFamily::Attention),
        resources,
        output_descriptor,
        output_target,
        attributes,
    )
}

/// Dispatches a graph's head-wise `concat` (`express-latent-attention-forms`):
/// `[T, head_count * a]` and `[T, second_head_count * b]` joined head by head
/// into `[T, head_count * (a + b)]`.
pub(super) fn dispatch_concat_heads(
    ctx: &mut FirstNativeDispatchContext<'_>,
    operation_id: &str,
    first: NodeValue,
    second: NodeValue,
    head_count: u64,
    second_head_count: u64,
    output_target: Option<OutputTarget>,
) -> Result<(KernelDispatchResult, NodeValue), InferenceApiError> {
    let planning = |reason: String| InferenceApiError::GraphPlanningFailed {
        reason: format!("graph node '{operation_id}': {reason}"),
    };
    let (&[rows, first_width], &[_, second_width]) = (first.shape(), second.shape()) else {
        return Err(planning(
            "concat across heads takes two-dimensional inputs".into(),
        ));
    };
    let (a, b) = crate::operator::concat_heads_widths(
        first_width,
        second_width,
        head_count,
        second_head_count,
    )
    .map_err(planning)?;
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "axis".into(),
        OperatorAttributeValue::String("heads".into()),
    );
    attributes.insert(
        "head_count".into(),
        OperatorAttributeValue::Integer(head_count as i64),
    );
    attributes.insert(
        "second_head_count".into(),
        OperatorAttributeValue::Integer(second_head_count as i64),
    );
    dispatch_reference_cpu_operator_pre_admitted(
        ctx,
        operation_id,
        dispatch_operator_id("concat", OperatorFamily::Tensor),
        vec![
            node_input_resource(operation_id, "first", first),
            node_input_resource(operation_id, "second", second),
        ],
        f32_tensor_descriptor_from_shape(&[rows, head_count * (a + b)]),
        output_target,
        attributes,
    )
}

#[cfg(test)]
mod tests;
