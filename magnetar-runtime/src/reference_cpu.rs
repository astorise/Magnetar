//! Reference CPU Provider: a correctness-first, host-memory execution baseline
//! for portable Operators. It is not required to be fast; it exists to prove
//! portable semantics before optimized Providers (CUDA, Metal, OpenVINO, QNN,
//! WebGPU) define behavior.
//!
//! # In-crate test double, not the sole implementation
//!
//! The `providers/cpu` submodule (crate `magnetar-provider-cpu`) now holds
//! the real, externally-consumable extraction of this same implementation
//! (task group 14 / Correctif 15), depending on this crate's public
//! contracts rather than the reverse. This in-crate copy is kept
//! deliberately, not as leftover debt: magnetar-runtime's own ~1000-test
//! suite instantiates [`ReferenceCpuExecutor`] directly as its generic test
//! double, and migrating that suite onto an external crate dependency was
//! judged not worth the churn versus keeping a small in-crate copy. The two
//! implementations are independent and never reference each other. Three
//! types straddle the boundary the other direction: [`HostTensor`],
//! [`ReferenceCpuError`], and [`ReferenceCpuErrorCode`] are still what
//! [`crate::provider::ProviderExecutionApi`]'s `write_tensor`/`read_tensor`/
//! `write_tensor_admitted` are typed against (a provisional pre-Resource-based
//! transport, task group 5), so `providers/cpu` imports magnetar-runtime's
//! copies of exactly those three rather than redefining them -- everything
//! else in `providers/cpu` (kernels, [`ReferenceCpuExecutor`],
//! [`ReferenceCpuProvider`], SIMD detection) is its own, independent code.
//!
//! Tensor storage is Provider-owned and opaque to the rest of the Runtime, the
//! same way any other Provider's device buffers would be: the Kernel Contract
//! and Memory Manager only see resource identity and accounting, never raw
//! bytes. [`ReferenceCpuExecutor`] keeps the actual host-visible [`HostTensor`]
//! data behind [`TensorResourceId`] keys.
//!
//! # Versus an optimized CPU Provider
//!
//! An optimized CPU Provider (SIMD-vectorized, multi-threaded, quantization-
//! aware, kernel-fused) would advertise the same portable Operators but with
//! richer `KernelPrecisionMetadata`/`KernelDeterminism` (approximate math,
//! fused semantics, hardware-feature-dependent determinism) and would beat
//! Reference CPU on `estimated_cost` during Kernel candidate ranking.
//! Reference CPU exists to define what "correct" means first, independent of
//! any such optimization; it advertises `approximate_math: false` and
//! `deterministic: true` by leaving `KernelPrecisionMetadata`/`KernelDeterminism`
//! at their conservative defaults, and never advertises fused or quantized
//! kernels.
//!
//! # Versus CUDA/Metal/OpenVINO/QNN Providers
//!
//! Hardware-accelerated Providers execute on a different [`DeviceType`]
//! (`Gpu`/`Npu`) with device-resident memory classes and Provider-specific
//! ABI/dynamic-loading concerns (`ProviderAbiDescriptor`, `ProviderLoader::
//! load_dynamic`) that Reference CPU has no need for: it is always built-in
//! (`REFERENCE_CPU_BUILT_IN`), never dynamically loaded, and only ever
//! targets `DeviceType::Cpu`/`KernelMemoryClass::Host`. Reference CPU's
//! numeric outputs are meant to be the correctness baseline those Providers'
//! outputs get compared against within a declared tolerance profile (see the
//! Conformance capability), not a competing execution target.
//!
//! # Versus Model Component
//!
//! A Model Component owns model-level concerns (weights, tokenizer,
//! architecture, generation policy) and is Provider-agnostic; it never picks
//! a Provider or Device directly. Reference CPU sits one layer below: it is
//! one of the Providers a Model Component's execution graph might ultimately
//! be dispatched to (via Runtime-owned resolution), advertising Kernels for
//! individual portable Operators (matmul, attention, ...), never model-level
//! concepts. Reference CPU has no knowledge of Model Components at all — the
//! dependency only ever points from higher layers down to Kernel Contract
//! Providers like this one.
//!
//! # DType support
//!
//! Reference CPU only ever stores `f32` elements. Every advertised kernel
//! declares `Float32` as its only supported input/output dtype; any other
//! portable dtype (or a requested `accumulation_dtype` other than `f32`, for
//! `matmul`) is rejected explicitly via [`dtype_conversion`] and
//! `reference-cpu-dtype-unsupported` rather than silently converted.
//!
//! # Layout support
//!
//! Reference CPU only stores contiguous, row-major tensors. [`TensorLayoutKind::Strided`]
//! targets get a distinct "defined placeholder, not yet implemented" rejection from
//! [`layout_conversion`]; blocked, paged, and other provider-opaque layouts get the
//! generic `reference-cpu-layout-unsupported` rejection. Nothing is ever silently
//! reinterpreted into a different layout.
//!
//! # Attention baseline
//!
//! [`attention`] implements causal or unmasked scaled dot-product attention.
//! It supports grouped-query attention (`kv_head_count` dividing `head_count`,
//! each group of query heads sharing one key/value head) and sliding-window
//! attention (`window_size` restricting each query to its most recent keys).
//! Paged KV cache is not implemented: the `paged-attention` Operator is never
//! advertised, so Runtime never assumes Reference CPU can serve it.
//!
//! # RoPE baseline
//!
//! [`rope`] implements real rotary position embedding (not a stub): it
//! rotates consecutive element pairs within the first `dimension` elements of
//! each row using `position = row index`, `base`, and `scale`. Base and scale
//! must both be finite and positive.
//!
//! # RMSNorm baseline
//!
//! [`rmsnorm`] implements RMSNorm with `f32` accumulation: each row is scaled
//! by `1 / sqrt(mean(x^2) + epsilon)`, then multiplied element-wise by the
//! weight vector. `epsilon` must be positive and the weight width must match
//! the row width.
//!
//! # Browser limitations
//!
//! The Provider, Device, and Kernel contracts here are platform-neutral and
//! build cleanly on `wasm32-unknown-unknown` (`std::thread::available_parallelism`
//! and `std::env::consts::ARCH` both work there). Nothing in this module
//! requires native dynamic-library loading. `reference-cpu-browser-feature-unsupported`
//! is defined in the error model for future use if a browser-specific limitation
//! is identified; none is known today.

use crate::ExecutionPlanId;
// The operator semantics Providers reuse live in `operator_semantics`; the
// ones that were public here keep their paths.
use crate::affinity::{
    DeviceBinding, FallbackClass, ProviderBinding, ProviderHealth, ProviderPressureLevel,
    ProviderStatusSnapshot, ResourceAffinity,
};
use crate::capability::{CapabilityId, CapabilityVersion};
use crate::compute::{
    ComputeDType, ComputeDataMovementKind, ComputeDataMovementSupport, ComputeLayout,
    DTypeDescriptor, HostBufferEncoding, ShapeDescriptor, TensorDescriptor, TensorDescriptorLimits,
    TensorResourceDescriptor, TensorResourceId,
};
use crate::device::{
    Device, DeviceDescriptor, DeviceExecutionLimits, DeviceId, DeviceMetadata, DeviceType,
};
use crate::kernel::{
    KernelAdvertisement, KernelCancellationSupport, KernelError, KernelId,
    KernelImplementationFamily, KernelInvocation, KernelKvCacheMetadata, KernelMemoryClass,
    KernelObservation, KernelObservationKind, KernelOperatorVersionRange, KernelResult,
    KernelResultStatus, KernelWorkspaceRequirements,
};
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryAllocationRequest,
    MemoryError, MemoryManager, MemoryPlacement, TensorResidency,
};
use crate::operator::{
    ACTIVATION_RELU_SQUARED_FEATURE, ATTENTION_SCALE_FEATURE,
    ATTENTION_VALUE_HEAD_DIMENSION_FEATURE, CONCAT_HEADS_FEATURE, ConcatAxis,
    EMBEDDING_SCALE_FEATURE, MOE_EXPERTS_ACTIVATION_FEATURE, MOE_PER_EXPERT_SCALE_FEATURE,
    MOE_RELU_SQUARED_FEATURE, MOE_SIGMOID_ROUTING_FEATURE, OperatorAttributeValue, OperatorFamily,
    OperatorId, OperatorSpec, RMSNORM_PER_HEAD_FEATURE, RMSNORM_WEIGHT_OFFSET_FEATURE,
    RMSNORM_WITHOUT_WEIGHT_FEATURE, ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
    ROPE_PARTIAL_ROTARY_FEATURE, ROPE_YARN_FREQUENCY_SCALING_FEATURE, RopeBandedFrequencyScaling,
    RopeYarnFrequencyScaling, SPLIT_PER_HEAD_FEATURE, TensorLayoutKind, TensorRole, concat_axis,
};
use crate::operator_semantics::{AttentionByRow, row_positions};
pub use crate::operator_semantics::{
    MOE_EXPERT_COUNT_ATTRIBUTE, MOE_EXPERT_FIRST_ATTRIBUTE, MoeRouting, NATIVE_CPU_PROVIDER_NAME,
    batched_matmul, moe_experts, moe_experts_local, moe_local_experts, moe_route, row_scale,
    sigmoid, value_heads,
};
use crate::provider::{
    PROVIDER_API_VERSION, Provider, ProviderError, ProviderExecutionApi, ProviderMetadata,
    ProviderRegistry, TensorValue, TensorValueAdmissionError,
};
use crate::scheduler::{
    ProviderCancellationOutcome, ProviderExecutionError, ProviderExecutionErrorCode,
    ProviderExecutionHandle, ProviderExecutionId, ProviderExecutionPhase, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus, ScheduledOperationId, SchedulingState,
};
use crate::tensor::{
    HostTensor, ReferenceCpuError, ReferenceCpuErrorCode, TensorLifecycleState, TensorReadiness,
    TensorResource,
};
use magnetar_provider_api::kv_block_codec::{
    KV_BLOCK_ELEMENTS, Q2_0_KV_BLOCK_BYTES, Q4_0_KV_BLOCK_BYTES, Q8_0_KV_BLOCK_BYTES,
    decode_kv_row, encode_kv_row, kv_row_bytes,
};
use magnetar_provider_api::{
    KvStorePrecision, TurboQuantHead, turboquant_codebook, turboquant_dequantize_head,
    turboquant_pack, turboquant_quantize_head, turboquant_signs, turboquant_store_offsets,
    turboquant_unpack,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// Stable, package-qualified Reference CPU Provider identity.
pub const REFERENCE_CPU_PROVIDER_NAME: &str = "magnetar:provider/reference-cpu";

/// Legacy helper checking whether `provider` matches the built-in Reference
/// CPU or native CPU provider names.
///
/// Runtime dispatch and planning no longer call this helper; they resolve
/// memory classes from advertised provider, device, and kernel capability
/// metadata instead. Kept exported for SemVer compatibility.
pub fn host_memory_provider(provider: &str) -> bool {
    provider == REFERENCE_CPU_PROVIDER_NAME || provider == NATIVE_CPU_PROVIDER_NAME
}

/// How many recent Kernel observations an executor keeps.
pub const KERNEL_OBSERVATION_LOG_CAPACITY: usize = 4096;
pub const REFERENCE_CPU_PROVIDER_VERSION: &str = "0.1.0";
pub const REFERENCE_CPU_PROVIDER_VENDOR: &str = "magnetar";
pub const REFERENCE_CPU_DEVICE_ID: &str = "reference-cpu:host:0";
pub const REFERENCE_CPU_CONFORMANCE_PROFILE: &str = "reference-cpu-conformance-v1";
pub const REFERENCE_CPU_KERNEL_FAMILY: KernelImplementationFamily =
    KernelImplementationFamily::CpuScalar;

/// Reference CPU always ships built into the Runtime binary; it is never
/// loaded as an external dynamic library.
pub const REFERENCE_CPU_BUILT_IN: bool = true;

/// Runtime Provider ABI version range this build of Reference CPU was
/// validated against, expressed as `(min, max)` over [`PROVIDER_API_VERSION`].
pub const REFERENCE_CPU_SUPPORTED_RUNTIME_VERSION_RANGE: (u32, u32) =
    (PROVIDER_API_VERSION, PROVIDER_API_VERSION);

/// Explicit, non-default feature toggles for the Reference CPU Provider.
///
/// Registration decisions must be explicit (never an implicit default), so
/// callers construct flags deliberately rather than relying on `Default`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceCpuFeatureFlags {
    pub attention: bool,
    pub rope: bool,
    pub quantization: bool,
}

impl ReferenceCpuFeatureFlags {
    /// The correctness baseline: attention and RoPE implemented, quantization
    /// explicitly unsupported.
    pub const fn baseline() -> Self {
        Self {
            attention: true,
            rope: true,
            quantization: false,
        }
    }
}

fn same_shape(a: &HostTensor, b: &HostTensor) -> Result<(), ReferenceCpuError> {
    if a.shape != b.shape {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("shape mismatch: {:?} vs {:?}", a.shape, b.shape),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Correctness-first numeric kernels (pure functions, independently testable)
// ---------------------------------------------------------------------------

/// Correctness-first matmul: `a @ b` with optional logical transpose of
/// either operand and an explicit accumulation dtype (always `f32` here).
pub fn matmul(
    a: &HostTensor,
    b: &HostTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> Result<HostTensor, ReferenceCpuError> {
    let (a_rows, a_cols) = a.rows_cols()?;
    let (b_rows, b_cols) = b.rows_cols()?;
    let (m, k) = if transpose_a {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let (k2, n) = if transpose_b {
        (b_cols, b_rows)
    } else {
        (b_rows, b_cols)
    };
    if k != k2 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("matmul inner dimension mismatch: {k} vs {k2}"),
        ));
    }
    let (m, k, n) = (m as usize, k as usize, n as usize);
    // Both operands are row-major, so a logical transpose is just a swap of
    // the row and column strides. Hoisting them turns what was a per-element
    // branch inside the innermost loop into two values computed once.
    let (a_row_stride, a_inner_stride) = if transpose_a {
        (1, a_cols as usize)
    } else {
        (a_cols as usize, 1)
    };
    let (b_inner_stride, b_col_stride) = if transpose_b {
        (1, b_cols as usize)
    } else {
        (b_cols as usize, 1)
    };
    let mut out = vec![0.0_f32; m * n];
    // row -> inner -> col keeps the write row and, when b is untransposed, the
    // b row contiguous. The classic row -> col -> inner order walks b with
    // stride n on the innermost loop, which is the cache-hostile direction.
    for row in 0..m {
        let out_row = &mut out[row * n..(row + 1) * n];
        for inner in 0..k {
            // No zero-skip: this kernel is the correctness oracle other
            // Providers are checked against, and skipping a zero would drop
            // the NaN that 0.0 * NaN must produce.
            let a_value = a.data[row * a_row_stride + inner * a_inner_stride];
            let b_base = inner * b_inner_stride;
            for (col, out_value) in out_row.iter_mut().enumerate() {
                *out_value += a_value * b.data[b_base + col * b_col_stride];
            }
        }
    }
    HostTensor::new([m as u64, n as u64], out)
}

/// Correctness-first embedding lookup: `ids` select rows out of `table`.
pub fn embedding_lookup(
    table: &HostTensor,
    ids: &HostTensor,
) -> Result<HostTensor, ReferenceCpuError> {
    let (vocab, dim) = table.rows_cols()?;
    let mut out = Vec::with_capacity(ids.data.len() * dim as usize);
    for &raw_id in &ids.data {
        if raw_id < 0.0 || raw_id.fract() != 0.0 {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ShapeUnsupported,
                format!("token id {raw_id} is not a non-negative integer"),
            ));
        }
        let id = raw_id as u64;
        if id >= vocab {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ShapeUnsupported,
                format!("token id {id} exceeds vocabulary size {vocab}"),
            ));
        }
        let start = (id * dim) as usize;
        out.extend_from_slice(&table.data[start..start + dim as usize]);
    }
    HostTensor::new([ids.data.len() as u64, dim], out)
}

/// Correctness-first RMSNorm with `f32` accumulation.
pub fn rmsnorm(
    input: &HostTensor,
    weight: &HostTensor,
    epsilon: f32,
) -> Result<HostTensor, ReferenceCpuError> {
    let cols = *input.shape.last().ok_or_else(|| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm expects at least one dimension",
        )
    })?;
    if cols == 0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm hidden dimension must be non-zero",
        ));
    }
    if !input.data.len().is_multiple_of(cols as usize) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RMSNorm data length {} is not divisible by hidden dimension {cols}",
                input.data.len()
            ),
        ));
    }
    let rows = input.data.len() / cols as usize;
    let row_weight_stride = if weight.shape == [cols] || weight.shape == [1, cols] {
        0
    } else if weight.shape == input.shape || weight.shape == [rows as u64, cols] {
        cols as usize
    } else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RMSNorm weight shape must be [{cols}], [1, {cols}], input shape {:?}, or [{rows}, {cols}], got {:?}",
                input.shape, weight.shape
            ),
        ));
    };
    if epsilon <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm epsilon must be positive",
        ));
    }
    let mut out = vec![0.0_f32; input.data.len()];
    for row in 0..rows {
        let slice = &input.data[row * cols as usize..(row + 1) * cols as usize];
        let weight_base = row * row_weight_stride;
        let weight_values = &weight.data[weight_base..weight_base + cols as usize];
        let mean_square = slice.iter().map(|value| value * value).sum::<f32>() / cols as f32;
        let scale = 1.0 / (mean_square + epsilon).sqrt();
        for (col, value) in slice.iter().enumerate() {
            out[row * cols as usize + col] = value * scale * weight_values[col];
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// Rotary position embedding. Each row divides into `head_count` equal-width
/// blocks of `head_width = cols / head_count` columns; within each block
/// independently, the first `dimension` columns (`dimension <= head_width`,
/// partial RoPE is legal) are rotated in consecutive pairs, using the same
/// per-pair rotation formula for every block. Columns outside a rotated
/// range (partial RoPE's tail, if any) are left unchanged, not zeroed.
///
/// `head_count = 1` reproduces this function's pre-`make-first-native-cuda-
/// hot-path-device-resident` single-block behavior exactly (`head_width`
/// becomes `cols`) -- mirrors `providers/cpu::rope`'s identical fix; this is
/// magnetar-runtime's own in-crate copy (`reference_cpu.rs`'s module doc:
/// "in-crate test double, not the sole implementation"), independently
/// maintained.
///
/// The absolute position of row `r` is `position_offset + r`, the same for
/// every block in that row (RoPE's position dimension is per-token, not
/// per-head). The offset is an explicit parameter rather than a default
/// because a decode step passes a single row whose true position is
/// however many tokens precede it: deriving position from the row index
/// alone would rotate every generated token as if it were the first, which
/// is silently wrong rather than an error.
pub fn rope(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_with_pairing(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        RopePairing::Interleaved,
    )
}

/// Which elements of a RoPE head block form each rotated pair
/// (`fix-rope-rotation-pairing`). Model-family semantics, declared by the
/// Model Component through the `rope` Operator's `rotation_pairing`
/// attribute -- never inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    /// Pairs `(2i, 2i + 1)`: GPT-J / GGML "normal" mode. The default when
    /// the attribute is absent.
    Interleaved,
    /// Pairs `(i, i + dimension / 2)`: GPT-NeoX, Hugging Face Llama/Qwen2
    /// (`rotate_half`) and llama.cpp NeoX mode.
    HalfSplit,
}

impl RopePairing {
    /// Parses a `rotation_pairing` attribute value; `None` for an unknown
    /// value, which callers reject rather than substitute.
    pub fn from_attribute(value: &str) -> Option<Self> {
        match value {
            "interleaved" => Some(Self::Interleaved),
            "half_split" => Some(Self::HalfSplit),
            _ => None,
        }
    }

    pub fn as_attribute(self) -> &'static str {
        match self {
            Self::Interleaved => "interleaved",
            Self::HalfSplit => "half_split",
        }
    }
}

/// [`rope`] with an explicit [`RopePairing`]. Both pairings use the same
/// angle `position * base^(-2i / dimension)` for pair `i`; they differ only
/// in which two columns of the head block pair `i` rotates.
pub fn rope_with_pairing(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_with_frequency_scaling(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        None,
    )
}

/// [`rope_with_pairing`] with optional banded frequency scaling applied to
/// each pair's inverse frequency ([`RopeBandedFrequencyScaling::scale_frequency`]).
#[allow(clippy::too_many_arguments)]
pub fn rope_with_frequency_scaling(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequency_scaling: Option<&RopeBandedFrequencyScaling>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_partial(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        frequency_scaling,
        None,
    )
}

/// [`rope_with_frequency_scaling`] where only `floor(partial_rotary_factor
/// * dimension / 2)` pairs rotate when the factor is set
/// (`rope.partial_rotary_factor`, `extend-portable-operator-attributes`):
/// the other pairs have frequency 0 and are left unchanged. The pairing
/// and the frequency denominator still span the whole `dimension`.
#[allow(clippy::too_many_arguments)]
pub fn rope_partial(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequency_scaling: Option<&RopeBandedFrequencyScaling>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_scaled(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        RopeFrequencies::from_banded(frequency_scaling),
        partial_rotary_factor,
    )
}

/// The per-pair frequency scaling of a `rope` invocation.
#[derive(Clone, Copy, Debug, Default)]
pub enum RopeFrequencies<'a> {
    /// `base^(-2i/dimension)` unchanged.
    #[default]
    Unscaled,
    Banded(&'a RopeBandedFrequencyScaling),
    /// YaRN (`express-latent-attention-forms`), which also multiplies `cos`
    /// and `sin` by its `attention_factor`.
    Yarn(&'a RopeYarnFrequencyScaling),
}

impl<'a> RopeFrequencies<'a> {
    pub fn from_banded(scaling: Option<&'a RopeBandedFrequencyScaling>) -> Self {
        scaling.map_or(Self::Unscaled, Self::Banded)
    }

    fn validate(&self) -> Result<(), ReferenceCpuError> {
        let invalid =
            |reason| ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason);
        match self {
            Self::Unscaled => Ok(()),
            Self::Banded(scaling) => scaling.validate().map_err(invalid),
            Self::Yarn(scaling) => scaling.validate().map_err(invalid),
        }
    }

    /// Each of the `pairs` first rotated pairs' frequency, in `f32` as every
    /// Kernel computes it.
    fn table(&self, base: f32, dimension: u64, pairs: usize) -> Vec<f32> {
        let range = match self {
            Self::Yarn(scaling) => Some(scaling.correction_range(dimension, base)),
            _ => None,
        };
        (0..pairs)
            .map(|pair| {
                let frequency = base.powf(-2.0 * (pair as f32) / dimension as f32);
                match (self, range) {
                    (Self::Banded(scaling), _) => scaling.scale_frequency(frequency),
                    (Self::Yarn(scaling), Some(range)) => {
                        scaling.scale_frequency(frequency, pair, range)
                    }
                    _ => frequency,
                }
            })
            .collect()
    }

    /// The factor on `cos` and `sin`.
    fn amplitude(&self) -> f32 {
        match self {
            Self::Yarn(scaling) => scaling.attention_factor as f32,
            _ => 1.0,
        }
    }
}

/// [`rope_partial`] with any [`RopeFrequencies`].
#[allow(clippy::too_many_arguments)]
pub fn rope_scaled(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequencies: RopeFrequencies<'_>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_at(
        input,
        base,
        scale,
        dimension,
        |row| position_offset as usize + row,
        head_count,
        pairing,
        frequencies,
        partial_rotary_factor,
    )
}

/// [`rope_scaled`] whose row `row` stands at `position_of(row)`: the rows of
/// one sequence, or one row of as many sequences (`rope-by-row`).
#[allow(clippy::too_many_arguments)]
fn rope_at(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_of: impl Fn(usize) -> usize,
    head_count: u64,
    pairing: RopePairing,
    frequencies: RopeFrequencies<'_>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    if partial_rotary_factor
        .is_some_and(|factor| !(factor.is_finite() && factor > 0.0 && factor <= 1.0))
    {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE partial_rotary_factor must lie in (0, 1]",
        ));
    }
    frequencies.validate()?;
    let (rows, cols) = input.rows_cols()?;
    if head_count == 0 || !cols.is_multiple_of(head_count) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RoPE head_count {head_count} must be positive and evenly divide the row width {cols}"
            ),
        ));
    }
    let head_width = cols / head_count;
    if dimension == 0 || !dimension.is_multiple_of(2) || dimension > head_width {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RoPE dimension {dimension} must be positive, even, and at most the head width {head_width}"
            ),
        ));
    }
    if !base.is_finite() || base <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE base must be finite and positive",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE scale must be finite and positive",
        ));
    }
    let mut out = input.data.clone();
    let half = (dimension / 2) as usize;
    let rotated_pairs = partial_rotary_factor.map_or(half, |factor| {
        (factor as f64 * dimension as f64 / 2.0).floor() as usize
    });
    let head_width = head_width as usize;
    let table = frequencies.table(base, dimension, rotated_pairs.min(half));
    let amplitude = frequencies.amplitude();
    for row in 0..rows as usize {
        let position = (position_of(row) as f32) * scale;
        let row_start = row * cols as usize;
        for head in 0..head_count as usize {
            let col_base = row_start + head * head_width;
            for (pair, &frequency) in table.iter().enumerate() {
                let angle = position * frequency;
                let (sin, cos) = angle.sin_cos();
                let (sin, cos) = (sin * amplitude, cos * amplitude);
                let (first, second) = match pairing {
                    RopePairing::Interleaved => (col_base + 2 * pair, col_base + 2 * pair + 1),
                    RopePairing::HalfSplit => (col_base + pair, col_base + pair + half),
                };
                let a = input.data[first];
                let b = input.data[second];
                out[first] = a * cos - b * sin;
                out[second] = a * sin + b * cos;
            }
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// Numerically stable softmax, applied per row (subtracts the row max before
/// exponentiating).
pub fn softmax_rows(input: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    let (rows, cols) = input.rows_cols()?;
    let mut out = vec![0.0_f32; input.data.len()];
    for row in 0..rows as usize {
        let slice = &input.data[row * cols as usize..(row + 1) * cols as usize];
        let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // A fully masked row (every entry -inf) would make `value - max`
        // NaN for every column and silently poison the output with Ok.
        // Reject it explicitly instead, matching how the other Reference CPU
        // kernels refuse cases they cannot represent.
        if !max.is_finite() {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ExecutionFailed,
                format!("softmax row {row} has no finite entry to normalize"),
            ));
        }
        let exponentials = slice
            .iter()
            .map(|value| (value - max).exp())
            .collect::<Vec<_>>();
        let sum: f32 = exponentials.iter().sum();
        for (col, value) in exponentials.into_iter().enumerate() {
            out[row * cols as usize + col] = value / sum;
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// The `attention` Kernel feature a Provider advertises when it honours the
/// `key_count` attribute (`append-kv-history-in-place`).
pub const KEY_COUNT_FEATURE: &str = "key-count";

/// The first `count` rows of a rank-2 tensor.
pub fn leading_rows(tensor: &HostTensor, count: u64) -> Result<HostTensor, ReferenceCpuError> {
    let (rows, cols) = tensor.rows_cols()?;
    if count > rows {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("key_count {count} exceeds the {rows} rows of K/V"),
        ));
    }
    HostTensor::new(
        [count, cols],
        tensor.data[..(count * cols) as usize].to_vec(),
    )
    .map_err(|error| {
        ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
    })
}

/// `store` with `rows` written over its rows `row_offset..row_offset +
/// rows` (`kv-write`, `append-kv-history-in-place`). Rows outside that range
/// are unchanged.
pub fn kv_write(
    store: &HostTensor,
    rows: &HostTensor,
    row_offset: u64,
) -> Result<HostTensor, ReferenceCpuError> {
    let (capacity, width) = store.rows_cols()?;
    let (count, row_width) = rows.rows_cols()?;
    if row_width != width {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("kv-write rows have width {row_width}, the store {width}"),
        ));
    }
    if row_offset
        .checked_add(count)
        .is_none_or(|end| end > capacity)
    {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("kv-write of {count} rows at {row_offset} exceeds the store's {capacity} rows"),
        ));
    }
    let mut data = store.data.clone();
    let start = (row_offset * width) as usize;
    data[start..start + rows.data.len()].copy_from_slice(&rows.data);
    HostTensor::new([capacity, width], data).map_err(|error| {
        ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
    })
}

/// Simple causal (or unmasked) scaled dot-product attention over `head_count`
/// query heads of `head_dimension` each. `q` has shape
/// `[sequence_length, head_count * head_dimension]`; `k`/`v` have shape
/// `[sequence_length, kv_head_count * head_dimension]`, where `kv_head_count`
/// defaults to `head_count` (standard multi-head attention) but may be
/// smaller as long as it evenly divides `head_count` (grouped-query
/// attention: each group of `head_count / kv_head_count` query heads shares
/// one key/value head). `window_size`, when set, additionally restricts each
/// query to the last `window_size` keys (sliding-window attention).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
) -> Result<HostTensor, ReferenceCpuError> {
    attention_scaled(
        q,
        k,
        v,
        head_count,
        head_dimension,
        kv_head_count,
        window_size,
        causal,
        None,
    )
}

/// [`attention`] whose scores are scaled by `score_scale` instead of
/// `1/sqrt(head_dimension)` when set (`attention.scale`,
/// `extend-portable-operator-attributes`).
#[allow(clippy::too_many_arguments)]
pub fn attention_scaled(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
    score_scale: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    attention_with_value_width(
        q,
        k,
        v,
        head_count,
        head_dimension,
        head_dimension,
        kv_head_count,
        window_size,
        causal,
        score_scale,
    )
}

/// [`attention_scaled`] whose V rows and output are `value_head_dimension`
/// wide per head while Q and K rows are `head_dimension` wide
/// (`attention.value_head_dimension`, `express-latent-attention-forms`).
/// The output is `[T, head_count * value_head_dimension]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_with_value_width(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    value_head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
    score_scale: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    if score_scale.is_some_and(|scale| !scale.is_finite()) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "attention scale must be finite",
        ));
    }
    if value_head_dimension == head_dimension {
        same_shape(k, v)?;
    }
    let kv_head_count = kv_head_count.unwrap_or(head_count);
    if head_count == 0 || head_dimension == 0 || kv_head_count == 0 || value_head_dimension == 0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "head_count, kv_head_count, and head_dimension must all be positive",
        ));
    }
    if !head_count.is_multiple_of(kv_head_count) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "head_count {head_count} must be an exact multiple of kv_head_count {kv_head_count}"
            ),
        ));
    }
    if window_size == Some(0) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "window_size must be positive; a zero window admits no keys",
        ));
    }
    // The sliding window is anchored at the query position and bounds only the
    // oldest admissible key, which is a complete description of the mask only
    // when the newest admissible key is already the query itself. Bidirectional
    // attention has no such anchor, so the combination has no single defined
    // meaning here and is rejected rather than silently given one.
    if window_size.is_some() && !causal {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "window_size is only defined for causal attention",
        ));
    }
    let (seq_len, q_model_dim) = q.rows_cols()?;
    let (kv_seq_len, kv_model_dim) = k.rows_cols()?;
    if seq_len > kv_seq_len {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("q sequence length {seq_len} cannot exceed k/v sequence length {kv_seq_len}"),
        ));
    }
    if head_count * head_dimension != q_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "head_count * head_dimension must equal q row width {q_model_dim}, got {head_count} * {head_dimension}"
            ),
        ));
    }
    if kv_head_count * head_dimension != kv_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "kv_head_count * head_dimension must equal k/v row width {kv_model_dim}, got {kv_head_count} * {head_dimension}"
            ),
        ));
    }
    let (v_rows, v_model_dim) = v.rows_cols()?;
    if v_rows != kv_seq_len || kv_head_count * value_head_dimension != v_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "v must be [{kv_seq_len}, {kv_head_count} * {value_head_dimension}], got {:?}",
                v.shape
            ),
        ));
    }
    let group_size = (head_count / kv_head_count) as usize;
    let seq_len = seq_len as usize;
    let kv_seq_len = kv_seq_len as usize;
    let q_model_dim = q_model_dim as usize;
    let kv_model_dim = kv_model_dim as usize;
    let head_dimension = head_dimension as usize;
    let value_head_dimension = value_head_dimension as usize;
    let v_model_dim = v_model_dim as usize;
    let out_model_dim = head_count as usize * value_head_dimension;
    let scale = score_scale.unwrap_or(1.0 / (head_dimension as f32).sqrt());
    // Queries are the *last* `seq_len` positions of the sequence the keys
    // cover. For prefill the two lengths match and this offset is zero; for a
    // decode step against a populated cache it is what places the new token at
    // its true position, so causal masking and the sliding window bound the
    // right keys instead of treating the token as if it were at position 0.
    let query_position_offset = kv_seq_len - seq_len;
    let mut out = vec![0.0_f32; seq_len * out_model_dim];
    // Both scratch buffers are rewritten from scratch for every (head, query)
    // pair and carry nothing between iterations, so they are allocated once
    // here instead of twice per pair. Only the admitted key window is ever
    // read, so they are sized to the widest window rather than pre-filled with
    // a sentinel the code never consumes.
    let mut scores = Vec::with_capacity(seq_len);
    let mut exponentials = Vec::with_capacity(seq_len);
    for head in 0..head_count as usize {
        let kv_head = head / group_size;
        let q_offset = head * head_dimension;
        let kv_offset = kv_head * head_dimension;
        for query_index in 0..seq_len {
            let query_position = query_position_offset + query_index;
            let key_upper = if causal {
                query_position + 1
            } else {
                kv_seq_len
            };
            let key_lower = window_size
                .map(|window| query_position.saturating_sub((window as usize).saturating_sub(1)))
                .unwrap_or(0)
                .min(key_upper);
            let query_base = query_index * q_model_dim + q_offset;
            scores.clear();
            for key_index in key_lower..key_upper {
                let key_base = key_index * kv_model_dim + kv_offset;
                let mut dot = 0.0_f32;
                for dim in 0..head_dimension {
                    dot += q.data[query_base + dim] * k.data[key_base + dim];
                }
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            exponentials.clear();
            exponentials.extend(scores.iter().map(|value| (value - max).exp()));
            let sum: f32 = exponentials.iter().sum();
            let value_offset = kv_head * value_head_dimension;
            let out_base = query_index * out_model_dim + head * value_head_dimension;
            for dim in 0..value_head_dimension {
                let mut accumulator = 0.0_f32;
                for (offset, weight) in exponentials.iter().enumerate() {
                    let key_index = key_lower + offset;
                    accumulator +=
                        (weight / sum) * v.data[key_index * v_model_dim + value_offset + dim];
                }
                out[out_base + dim] = accumulator;
            }
        }
    }
    HostTensor::new(vec![seq_len as u64, out_model_dim as u64], out)
}

/// SiLU activation: `x * sigmoid(x)`.
pub fn silu(input: &HostTensor) -> HostTensor {
    let data = input
        .data
        .iter()
        .map(|&x| x * (1.0 / (1.0 + (-x).exp())))
        .collect::<Vec<_>>();
    HostTensor {
        shape: input.shape.clone(),
        data,
    }
}

/// GELU activation using the tanh approximation.
pub fn gelu(input: &HostTensor) -> HostTensor {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let data = input
        .data
        .iter()
        .map(|&x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh()))
        .collect::<Vec<_>>();
    HostTensor {
        shape: input.shape.clone(),
        data,
    }
}

/// `a + b`, element-wise. `b` may either exactly match `a`'s shape, or --
/// mirroring `rmsnorm`'s row-broadcast convention -- be a single row
/// (`b.shape == [cols]` or `[1, cols]` where `cols` is `a`'s last
/// dimension) broadcast across every row of `a` (real Qwen2/2.5 QKV
/// projection bias: `[seq, dim] + [dim] -> [seq, dim]`; `providers/cpu`'s
/// externalized copy of this function carries the identical extension).
/// Purely additive over the prior same-shape-only behavior.
pub fn add(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    if a.shape == b.shape {
        let data = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| x + y)
            .collect::<Vec<_>>();
        return Ok(HostTensor {
            shape: a.shape.clone(),
            data,
        });
    }
    let cols = *a.shape.last().ok_or_else(|| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "add expects at least one dimension",
        )
    })?;
    if b.shape != [cols] && b.shape != [1, cols] {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "add expects b to match a's shape {:?} or broadcast as [{cols}]/[1, {cols}], got {:?}",
                a.shape, b.shape
            ),
        ));
    }
    if !a.data.len().is_multiple_of(cols as usize) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "add data length {} is not divisible by broadcast dimension {cols}",
                a.data.len()
            ),
        ));
    }
    let data = a
        .data
        .iter()
        .enumerate()
        .map(|(index, value)| value + b.data[index % cols as usize])
        .collect::<Vec<_>>();
    Ok(HostTensor {
        shape: a.shape.clone(),
        data,
    })
}

pub fn mul(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    same_shape(a, b)?;
    let data = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| x * y)
        .collect::<Vec<_>>();
    Ok(HostTensor {
        shape: a.shape.clone(),
        data,
    })
}

/// Row-wise concatenation: `a` and `b` must share the same trailing
/// (column) dimensions; the result stacks `a`'s rows above `b`'s rows.
/// KV-history concatenation's exact contract
/// (`implement-device-resident-multi-step-cuda-decode`): `a` is the
/// previous steps' historical K/V, `b` is this step's newly computed K/V.
pub fn concat(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    let Some((&a_rows, a_rest)) = a.shape.split_first() else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "concat expects a to have at least one dimension",
        ));
    };
    let Some((&b_rows, b_rest)) = b.shape.split_first() else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "concat expects b to have at least one dimension",
        ));
    };
    if a_rest != b_rest {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "concat expects a and b to share trailing dimensions, got {:?} and {:?}",
                a.shape, b.shape
            ),
        ));
    }
    let mut shape = Vec::with_capacity(a.shape.len());
    shape.push(a_rows + b_rows);
    shape.extend_from_slice(a_rest);
    let mut data = Vec::with_capacity(a.data.len() + b.data.len());
    data.extend_from_slice(&a.data);
    data.extend_from_slice(&b.data);
    Ok(HostTensor { shape, data })
}

pub fn residual_add(
    input: &HostTensor,
    residual: &HostTensor,
) -> Result<HostTensor, ReferenceCpuError> {
    add(input, residual)
}

/// Splits `input`'s last dimension into two equal halves, producing two
/// tensors of the same rank with that one dimension halved (row-major
/// layout means each contiguous run of `last` elements is exactly one
/// "row" along that axis, regardless of the tensor's overall rank, so this
/// is correct for any rank). `reach-architecture-freeze-1` task 5.4/5.5:
/// the first portable Operator with more than one declared output,
/// existing to prove the Resource-based generic execution path's
/// already-existing multi-output support
/// (`KernelInvocation.outputs: Vec<..>`, `store_output(invocation, index,
/// ..)`) end to end -- not because any current graph needs a split
/// Operator.
/// `weight + offset`, element by element: the scale of a zero-centered
/// norm (`rmsnorm.weight_offset`).
pub fn offset_weight(weight: &HostTensor, offset: f32) -> Result<HostTensor, ReferenceCpuError> {
    HostTensor::new(
        weight.shape.clone(),
        weight
            .data
            .iter()
            .map(|value| value + offset)
            .collect::<Vec<_>>(),
    )
    .map_err(|error| {
        ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
    })
}

/// [`split_last_dim_in_half`] applied to each of `head_count` equal blocks
/// of the last dimension (`split.head_count`): the first halves of every
/// block, in order, then the second halves.
pub fn split_heads_in_half(
    input: &HostTensor,
    head_count: u64,
) -> Result<(HostTensor, HostTensor), ReferenceCpuError> {
    let Some((&last, outer)) = input.shape.split_last() else {
        return split_last_dim_in_half(input);
    };
    if head_count <= 1 {
        return split_last_dim_in_half(input);
    }
    if last == 0 || !last.is_multiple_of(2 * head_count) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "split of width {last} across {head_count} heads needs a multiple of {}",
                2 * head_count
            ),
        ));
    }
    // Row-major: one row of `head_count` blocks is `head_count` rows of one.
    let mut blocks = outer.to_vec();
    blocks.extend([head_count, last / head_count]);
    let reshaped = HostTensor::new(blocks, input.data.clone()).map_err(|error| {
        ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
    })?;
    let (left, right) = split_last_dim_in_half(&reshaped)?;
    let mut half = outer.to_vec();
    half.push(last / 2);
    let back = |tensor: HostTensor| {
        HostTensor::new(half.clone(), tensor.data).map_err(|error| {
            ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
        })
    };
    Ok((back(left)?, back(right)?))
}

pub fn split_last_dim_in_half(
    input: &HostTensor,
) -> Result<(HostTensor, HostTensor), ReferenceCpuError> {
    let Some((&last, outer_dims)) = input.shape.split_last() else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "split requires a tensor with at least one dimension",
        ));
    };
    if last == 0 || last % 2 != 0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("split requires a nonzero even last dimension, got {last}"),
        ));
    }
    let half = last / 2;
    let mut half_shape = outer_dims.to_vec();
    half_shape.push(half);
    let half_usize = usize::try_from(half).map_err(|_| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("split half-dimension {half} overflows this platform's usize"),
        )
    })?;
    let last_usize = usize::try_from(last).map_err(|_| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("split last dimension {last} overflows this platform's usize"),
        )
    })?;
    let row_count = input.data.len() / last_usize;
    let mut left_data = Vec::with_capacity(row_count * half_usize);
    let mut right_data = Vec::with_capacity(row_count * half_usize);
    for row in input.data.chunks_exact(last_usize) {
        left_data.extend_from_slice(&row[..half_usize]);
        right_data.extend_from_slice(&row[half_usize..]);
    }
    let left = HostTensor::new(half_shape.clone(), left_data)?;
    let right = HostTensor::new(half_shape, right_data)?;
    Ok((left, right))
}

/// Reference CPU only stores `f32`; any other portable dtype requires an
/// explicit conversion step and is never converted silently.
pub fn dtype_conversion(
    input: &HostTensor,
    from: ComputeDType,
    to: ComputeDType,
) -> Result<HostTensor, ReferenceCpuError> {
    if from != ComputeDType::Float32 || to != ComputeDType::Float32 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::DTypeUnsupported,
            format!("Reference CPU only supports explicit f32; requested {from:?} -> {to:?}"),
        ));
    }
    Ok(input.clone())
}

/// Reference CPU only stores contiguous, row-major layouts. Any other target
/// layout is explicitly rejected rather than silently reinterpreted. Strided
/// targets get a distinct, clearly-labeled placeholder rejection (strided
/// support is defined but not yet implemented); blocked, paged, and other
/// provider-opaque layouts get the generic unsupported-layout rejection.
pub fn layout_conversion(
    input: &HostTensor,
    from: TensorLayoutKind,
    to: TensorLayoutKind,
) -> Result<HostTensor, ReferenceCpuError> {
    if from == TensorLayoutKind::Contiguous && to == TensorLayoutKind::Contiguous {
        return Ok(input.clone());
    }
    if to == TensorLayoutKind::Strided || from == TensorLayoutKind::Strided {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::LayoutUnsupported,
            format!(
                "strided layout conversion is a defined placeholder, not yet implemented (requested {from:?} -> {to:?})"
            ),
        ));
    }
    Err(ReferenceCpuError::new(
        ReferenceCpuErrorCode::LayoutUnsupported,
        format!("Reference CPU only supports contiguous layout; requested {from:?} -> {to:?}"),
    ))
}

/// Quantized formats are not implemented; this always fails explicitly.
pub fn dequantize_placeholder() -> ReferenceCpuError {
    ReferenceCpuError::new(
        ReferenceCpuErrorCode::DTypeUnsupported,
        "Reference CPU has no quantized kernel implementation",
    )
}

/// Quantization mirrors [`dequantize_placeholder`]: Reference CPU declares
/// the operation explicitly rather than silently accepting a quantized
/// output, but does not implement it in the first scope.
pub fn quantize_placeholder() -> ReferenceCpuError {
    ReferenceCpuError::new(
        ReferenceCpuErrorCode::DTypeUnsupported,
        "Reference CPU has no quantized kernel implementation",
    )
}

// ---------------------------------------------------------------------------
// Fallback policy
// ---------------------------------------------------------------------------

/// Policy inputs that decide whether Reference CPU fallback is permitted for
/// one candidate resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FallbackPolicyContext {
    pub policy_allows_fallback: bool,
    pub dtype_conversion_required: bool,
    pub dtype_conversion_allowed: bool,
    pub layout_conversion_required: bool,
    pub layout_conversion_allowed: bool,
}

impl FallbackPolicyContext {
    /// The strictest default: fallback itself, and any conversion it would
    /// require, must each be explicitly permitted.
    pub const fn new(policy_allows_fallback: bool) -> Self {
        Self {
            policy_allows_fallback,
            dtype_conversion_required: false,
            dtype_conversion_allowed: false,
            layout_conversion_required: false,
            layout_conversion_allowed: false,
        }
    }

    pub const fn with_dtype_conversion(mut self, required: bool, allowed: bool) -> Self {
        self.dtype_conversion_required = required;
        self.dtype_conversion_allowed = allowed;
        self
    }

    pub const fn with_layout_conversion(mut self, required: bool, allowed: bool) -> Self {
        self.layout_conversion_required = required;
        self.layout_conversion_allowed = allowed;
        self
    }
}

/// Whether Reference CPU fallback is permitted for one candidate resource.
///
/// Fallback is denied unless the caller explicitly permits it, is always
/// denied when Resource Affinity forbids host movement, and is denied when it
/// would require a dtype or layout conversion that policy does not allow.
pub fn evaluate_fallback(
    affinity: &ResourceAffinity,
    context: &FallbackPolicyContext,
) -> Result<(), ReferenceCpuError> {
    if !context.policy_allows_fallback {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "Runtime policy does not permit Reference CPU fallback",
        ));
    }
    if matches!(affinity.fallback(), FallbackClass::ProviderPinned) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "Resource Affinity forbids host movement",
        ));
    }
    if context.dtype_conversion_required && !context.dtype_conversion_allowed {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "fallback would require a dtype conversion that policy forbids",
        ));
    }
    if context.layout_conversion_required && !context.layout_conversion_allowed {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "fallback would require a layout conversion that policy forbids",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Provider identity, Device, Kernel advertisement
// ---------------------------------------------------------------------------

pub fn reference_cpu_provider_metadata() -> ProviderMetadata {
    let mut metadata = ProviderMetadata::new(
        REFERENCE_CPU_PROVIDER_NAME,
        REFERENCE_CPU_PROVIDER_VERSION,
        REFERENCE_CPU_PROVIDER_VENDOR,
        "Correctness-first, host-memory reference implementation of portable Operators",
    );
    // Declared host-to-device movement support
    // (`operate-budgeted-weight-residency` D04 task 4.1): Reference CPU
    // genuinely accepts f32, contiguous, raw-byte host uploads with host
    // staging through its `ProviderExecutionApi` tensor storage
    // (`write_tensor_value` / `read_tensor_value` / `release_tensor`), which
    // is the movement bounded asynchronous weight streaming is derived from.
    // This is a support declaration about the storage API, not a performance
    // or production-qualification claim.
    metadata.compute_data_movement_support.insert(
        ComputeDataMovementKind::Upload,
        ComputeDataMovementSupport::new()
            .with_dtypes([ComputeDType::Float32])
            .with_layouts([ComputeLayout::Dense])
            .with_host_encodings([HostBufferEncoding::RawBytes])
            .with_host_staging(),
    );
    metadata
}

/// Runtime-detected SIMD feature ids, expressed as [`CapabilityId`]s under the
/// `magnetar:cpu-feature/*` namespace so they use the same extensibility
/// point as any other Device execution capability.
#[cfg(target_arch = "x86_64")]
fn detected_simd_capabilities() -> Vec<CapabilityId> {
    let mut features = Vec::new();
    if std::is_x86_feature_detected!("sse4.2") {
        features.push(CapabilityId::new("magnetar:cpu-feature/sse4.2"));
    }
    if std::is_x86_feature_detected!("avx2") {
        features.push(CapabilityId::new("magnetar:cpu-feature/avx2"));
    }
    if std::is_x86_feature_detected!("fma") {
        features.push(CapabilityId::new("magnetar:cpu-feature/fma"));
    }
    features
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_simd_capabilities() -> Vec<CapabilityId> {
    Vec::new()
}

pub fn reference_cpu_device() -> DeviceDescriptor {
    let mut metadata = DeviceMetadata::new(
        DeviceId::new(REFERENCE_CPU_DEVICE_ID),
        "Reference CPU",
        DeviceType::Cpu,
        REFERENCE_CPU_PROVIDER_NAME,
    );
    metadata.vendor = REFERENCE_CPU_PROVIDER_VENDOR.into();
    metadata.architecture = std::env::consts::ARCH.into();
    metadata.compute_units = std::thread::available_parallelism()
        .map(|count| count.get() as u32)
        .unwrap_or(1);
    metadata
        .execution_capabilities
        .extend(detected_simd_capabilities());
    // Mirrors the dtype/layout/memory-class support already advertised at
    // Kernel granularity (see `baseline_advertisement`): Reference CPU only
    // ever executes `f32`, contiguous, host-resident tensors.
    metadata.dtype_support = [ComputeDType::Float32].into_iter().collect();
    metadata.layout_support = [TensorLayoutKind::Contiguous].into_iter().collect();
    metadata.memory_class_support = [KernelMemoryClass::Host].into_iter().collect();
    metadata.execution_limits = DeviceExecutionLimits {
        max_concurrent_operations: Some(metadata.compute_units),
        max_workspace_bytes: Some(1 << 20),
    };
    metadata.pressure = ProviderPressureLevel::Low;
    DeviceDescriptor::new(metadata)
}

fn reference_cpu_kernel_id(operator: OperatorId, name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        name,
        CapabilityVersion::new(1, 0, 0),
        operator,
        KernelOperatorVersionRange::exact(1),
        REFERENCE_CPU_KERNEL_FAMILY,
    )
    .with_conformance_profile(REFERENCE_CPU_CONFORMANCE_PROFILE)
}

fn baseline_advertisement(name: &str, family: OperatorFamily) -> KernelAdvertisement {
    let operator = OperatorId::magnetar(name, 1, family);
    let id = reference_cpu_kernel_id(operator, name);
    let mut advertisement = KernelAdvertisement::new(id)
        .with_dtypes(TensorRole::Input, [ComputeDType::Float32])
        .with_dtypes(TensorRole::Output, [ComputeDType::Float32])
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::Host])
        .with_devices([DeviceBinding::new(DeviceId::new(REFERENCE_CPU_DEVICE_ID))]);
    // Reference CPU executes synchronously and cannot cooperatively cancel
    // mid-kernel, but it does honor a deadline that has already elapsed
    // before dispatch starts (see `execute_invocation`).
    advertisement.cancellation = KernelCancellationSupport::TimeoutOnly;
    // Kernels whose tensors are always rank-2 in this implementation advertise
    // that constraint explicitly; kernels that mix ranks across resources
    // (e.g. embedding's rank-1 ids against its rank-2 table, or RMSNorm's
    // vector/full-shape weights against rank-2 activations) or accept
    // arbitrary rank (elementwise, activations, conversions) are left
    // unconstrained.
    if matches!(name, "matmul" | "rope" | "attention" | "softmax") {
        advertisement.shape.rank = Some(2);
    }
    advertisement
}

/// The initial, correctness-first Reference CPU kernel set. Kernels that are
/// not implemented (quantized formats) are intentionally absent: unsupported
/// Operators are never assumed available just because Reference CPU exists.
pub fn reference_cpu_kernel_advertisements() -> Vec<KernelAdvertisement> {
    let mut attention = baseline_advertisement("attention", OperatorFamily::Attention);
    // Attention is the one Kernel that genuinely needs scratch space (the
    // per-query score buffer), so it requests it through the Memory
    // Manager rather than allocating it invisibly to the Runtime. It is
    // also not advertised as browser-compatible: Host-class workspace
    // allocation is not meaningful against browser linear memory (see
    // `run_invocation`, which explicitly rejects it on `wasm32`).
    attention.workspace =
        KernelWorkspaceRequirements::required(1 << 20, KernelMemoryClass::Host, 4);
    attention.browser_compatible = false;
    // No incremental/paged KV cache is implemented; state that explicitly
    // rather than leaving the metadata slot silently absent.
    attention.kv_cache = Some(KernelKvCacheMetadata {
        layouts: BTreeSet::new(),
        paged_cache: false,
        append: false,
        read: false,
        dtypes: BTreeSet::new(),
        memory_classes: BTreeSet::new(),
        affinity: None,
    });
    // Honours the `key_count` attribute (`append-kv-history-in-place`).
    attention.id.features.insert(KEY_COUNT_FEATURE.to_string());
    // Honours the `scale` attribute.
    attention
        .id
        .features
        .insert(ATTENTION_SCALE_FEATURE.to_string());
    // Honours `value_head_dimension` (`express-latent-attention-forms`).
    attention
        .id
        .features
        .insert(ATTENTION_VALUE_HEAD_DIMENSION_FEATURE.to_string());
    // Honours `value_head_stride` (`cache-latent-attention-history`).
    attention
        .id
        .features
        .insert(crate::operator::ATTENTION_VALUE_HEAD_STRIDE_FEATURE.to_string());
    // Honours `latent_kv_width` (`chunk-latent-prefills`).
    attention
        .id
        .features
        .insert(crate::operator::ATTENTION_LATENT_KV_FEATURE.to_string());
    // Honours `token_selection` (`support-qwen38-flash-next`).
    attention
        .id
        .features
        .insert(crate::operator::ATTENTION_TOKEN_SELECTION_FEATURE.to_string());
    // Reads compact KV stores through their codecs (`turboquant-kv-history`,
    // `quantize-kv-history`).
    attention
        .id
        .features
        .insert(crate::operator::ATTENTION_TURBOQUANT_KV_FEATURE.to_string());
    for feature in [
        crate::operator::ATTENTION_BF16_KV_FEATURE,
        crate::operator::ATTENTION_Q8_0_KV_FEATURE,
        crate::operator::ATTENTION_Q4_0_KV_FEATURE,
        crate::operator::ATTENTION_Q2_0_KV_FEATURE,
    ] {
        attention.id.features.insert(feature.to_string());
    }
    let with_features = |operator: &str, family: OperatorFamily, features: &[&str]| {
        let mut advertisement = baseline_advertisement(operator, family);
        advertisement
            .id
            .features
            .extend(features.iter().map(|feature| feature.to_string()));
        advertisement
    };
    // Honours every optional form of the layered-model attributes
    // (`dispatch-layered-model-forms`).
    let embedding = with_features(
        "embedding",
        OperatorFamily::Tensor,
        &[EMBEDDING_SCALE_FEATURE],
    );
    let rmsnorm = with_features(
        "rmsnorm",
        OperatorFamily::Normalization,
        &[
            RMSNORM_PER_HEAD_FEATURE,
            RMSNORM_WITHOUT_WEIGHT_FEATURE,
            RMSNORM_WEIGHT_OFFSET_FEATURE,
        ],
    );
    let moe_experts = with_features(
        "moe-experts",
        OperatorFamily::LinearAlgebra,
        &[
            MOE_EXPERTS_ACTIVATION_FEATURE,
            MOE_PER_EXPERT_SCALE_FEATURE,
            MOE_SIGMOID_ROUTING_FEATURE,
            MOE_RELU_SQUARED_FEATURE,
        ],
    );
    // Honours the banded frequency-scaling attributes and partial rotation.
    let rope = with_features(
        "rope",
        OperatorFamily::PositionEncoding,
        &[
            ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
            ROPE_PARTIAL_ROTARY_FEATURE,
            ROPE_YARN_FREQUENCY_SCALING_FEATURE,
        ],
    );
    // The decode step of several sessions (`decode-sessions-in-one-pass`).
    let rope_by_row = with_features(
        "rope-by-row",
        OperatorFamily::PositionEncoding,
        &[
            ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
            ROPE_PARTIAL_ROTARY_FEATURE,
            ROPE_YARN_FREQUENCY_SCALING_FEATURE,
        ],
    );
    let mut attention_by_row =
        baseline_advertisement("attention-by-row", OperatorFamily::Attention);
    attention_by_row.workspace = attention.workspace.clone();
    attention_by_row.browser_compatible = false;
    let concat = with_features("concat", OperatorFamily::Tensor, &[CONCAT_HEADS_FEATURE]);

    vec![
        baseline_advertisement("matmul", OperatorFamily::LinearAlgebra),
        baseline_advertisement("matmul-bias", OperatorFamily::LinearAlgebra),
        baseline_advertisement("matmul-residual", OperatorFamily::LinearAlgebra),
        baseline_advertisement("silu-mul", OperatorFamily::Activation),
        baseline_advertisement("gated-matmul", OperatorFamily::LinearAlgebra),
        baseline_advertisement("batched-matmul", OperatorFamily::LinearAlgebra),
        moe_experts,
        baseline_advertisement("row-scale", OperatorFamily::Tensor),
        embedding,
        rmsnorm,
        rope,
        rope_by_row,
        attention,
        attention_by_row,
        baseline_advertisement("encoder-attention", OperatorFamily::Attention),
        baseline_advertisement("differential-attention", OperatorFamily::Attention),
        baseline_advertisement(
            "projected-differential-attention",
            OperatorFamily::Attention,
        ),
        baseline_advertisement(
            "windowed-projected-differential-attention",
            OperatorFamily::Attention,
        ),
        baseline_advertisement("mamba2-mixer", OperatorFamily::LinearAlgebra),
        // Honours `output_gate_type` (Qwen4-Exp's sigmoid gate) and
        // `value_head_order` (the llama.cpp export's tiled value heads).
        with_features(
            "gated-delta-mixer",
            OperatorFamily::LinearAlgebra,
            &[
                crate::operator::GATED_DELTA_SIGMOID_GATE_FEATURE,
                crate::operator::GATED_DELTA_TILED_VALUE_HEADS_FEATURE,
            ],
        ),
        baseline_advertisement("gated-residual", OperatorFamily::LinearAlgebra),
        baseline_advertisement("gated-residual-final", OperatorFamily::LinearAlgebra),
        baseline_advertisement("gated-residual-inject", OperatorFamily::Tensor),
        baseline_advertisement("repeat-features", OperatorFamily::Tensor),
        baseline_advertisement("qsa-select", OperatorFamily::Tensor),
        // Honours `gathered_rows` (the n-gram table is read by row).
        with_features(
            "ngram-embedding",
            OperatorFamily::Tensor,
            &[crate::operator::NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE],
        ),
        baseline_advertisement("ngram-ple", OperatorFamily::LinearAlgebra),
        baseline_advertisement("mamba3-mimo", OperatorFamily::LinearAlgebra),
        baseline_advertisement("mamba3-mixer", OperatorFamily::LinearAlgebra),
        baseline_advertisement("token-shift", OperatorFamily::Tensor),
        baseline_advertisement("affine-layernorm", OperatorFamily::Normalization),
        baseline_advertisement("gelu-exact", OperatorFamily::Activation),
        baseline_advertisement("slice-last", OperatorFamily::Tensor),
        baseline_advertisement("position-range", OperatorFamily::Tensor),
        baseline_advertisement("flatten-heads", OperatorFamily::Tensor),
        baseline_advertisement("l2-normalize", OperatorFamily::Normalization),
        baseline_advertisement("remainder-scalar", OperatorFamily::Tensor),
        baseline_advertisement("add-scalar", OperatorFamily::Tensor),
        baseline_advertisement("softmax", OperatorFamily::Activation),
        baseline_advertisement("silu", OperatorFamily::Activation),
        baseline_advertisement("gelu", OperatorFamily::Activation),
        with_features(
            "activation",
            OperatorFamily::Activation,
            &[ACTIVATION_RELU_SQUARED_FEATURE],
        ),
        baseline_advertisement("add", OperatorFamily::Tensor),
        baseline_advertisement("mul", OperatorFamily::Tensor),
        concat,
        // Creates and writes TurboQuant stores (`turboquant-kv-history`),
        // with an exact head (`keep-turboquant-kv-head-exact`), and the
        // bf16 and block stores (`quantize-kv-history`).
        with_features(
            "kv-write",
            OperatorFamily::Tensor,
            &[
                crate::operator::KV_WRITE_TURBOQUANT_FEATURE,
                crate::operator::KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE,
                crate::operator::KV_WRITE_BF16_FEATURE,
                crate::operator::KV_WRITE_Q8_0_FEATURE,
                crate::operator::KV_WRITE_Q4_0_FEATURE,
                crate::operator::KV_WRITE_Q2_0_FEATURE,
            ],
        ),
        baseline_advertisement("residual-add", OperatorFamily::Tensor),
        baseline_advertisement("geodesic-residual", OperatorFamily::Tensor),
        baseline_advertisement("dtype-conversion", OperatorFamily::Tensor),
        baseline_advertisement("layout-conversion", OperatorFamily::Layout),
        with_features("split", OperatorFamily::Tensor, &[SPLIT_PER_HEAD_FEATURE]),
    ]
}

/// One check within a [`ReferenceCpuConformanceReport`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCpuConformanceCheck {
    pub name: &'static str,
    pub passed: bool,
    pub detail: Option<String>,
}

/// Reference CPU's own conformance report: a small, fixed set of
/// known-input/known-output checks against its Kernel functions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCpuConformanceReport {
    pub profile: &'static str,
    pub checks: Vec<ReferenceCpuConformanceCheck>,
}

impl ReferenceCpuConformanceReport {
    pub fn is_conformant(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }
}

/// Validates the Tensor Resource and Layout contract for the host
/// contiguous case Reference CPU supports: a valid `TensorDescriptor`
/// (shape, dtype, contiguous layout), a lifecycle walk from `Declared` to
/// `Ready`, and a readiness state Kernels can dispatch against, all
/// without touching raw pointers or Provider handles.
fn reference_cpu_tensor_resource_conformance_check() -> ReferenceCpuConformanceCheck {
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let descriptor_valid = descriptor
        .validate(&TensorDescriptorLimits::default())
        .is_ok();
    let residency = TensorResidency::new(
        TensorResourceId::new("conformance-tensor-resource"),
        MemoryPlacement::HostOrdinary,
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    let host_visible = residency.is_host_visible();
    let mut resource = TensorResource::new(
        TensorResourceId::new("conformance-tensor-resource"),
        descriptor,
        residency,
    );
    let lifecycle_ok = resource
        .transition_to(TensorLifecycleState::Planned)
        .is_ok()
        && resource
            .transition_to(TensorLifecycleState::Allocating)
            .is_ok()
        && resource.mark_ready().is_ok();
    let ready = resource.ensure_usable().is_ok() && resource.readiness == TensorReadiness::Ready;
    let passed = descriptor_valid && host_visible && lifecycle_ok && ready;
    ReferenceCpuConformanceCheck {
        name: "tensor-resource-metadata-and-readiness",
        passed,
        detail: (!passed).then(|| {
            format!(
                "descriptor_valid={descriptor_valid} host_visible={host_visible} lifecycle_ok={lifecycle_ok} ready={ready}"
            )
        }),
    }
}

// ---------------------------------------------------------------------------
// Executor: opaque host storage + ProviderExecutionApi + KernelInvocation execution
// ---------------------------------------------------------------------------

/// A KV store in a block-codec precision (`bf16`, `q8_0`, `q4_0`, `q2_0`)
/// physically persisted as its compact codec bytes (`quantize-kv-history`
/// task 1.5): the codec bytes themselves, not an f32 mirror of them.
///
/// Before task 1.5 the Reference CPU's `write_zeroed_kv_store_with_exact_head`
/// persisted a full f32 `HostTensor` mirror (`vec![0.0; capacity * width]`)
/// plus precision metadata while its `kv_store_stored_bytes` report counted
/// only the compact layout formula, so the report was not the Provider's
/// actual allocation. For the block-codec precisions this type is the real
/// allocation: `bytes` holds exactly what the store occupies -- `capacity`
/// row records back to back, each row exactly [`encode_kv_row`]'s bytes for
/// that row -- which is exactly the default `kv_store_stored_bytes` formula,
/// so no report override is needed. Reads dequantize `bytes` through
/// [`decode_kv_row`], bit-identically to the round trip the f32 mirror used
/// to hold.
///
/// A row never written holds its canonical zero pattern (below), which
/// decodes to `+0.0` for every value, bit for bit like the f32 mirror's
/// `vec![0.0; ..]` initialization did.
///
/// TurboQuant precisions (`tq4`, `tq3`) are persisted by
/// [`TurboQuantKvStore`].
#[derive(Clone, Debug)]
struct CompactKvStore {
    /// The block-codec precision this store persists.
    precision: KvStorePrecision,
    head_dimension: u64,
    capacity: u64,
    width: u64,
    /// Bytes one row's record takes: `heads * kv_row_bytes(precision,
    /// head_dimension)`, factored once so row arithmetic has one source.
    row_bytes: usize,
    /// The persisted compact bytes: `capacity` row records back to back.
    bytes: Vec<u8>,
}

/// The rows of a `kv-write` at `row_offset` into a compact store of `capacity`
/// rows of `width` values: `kv_write`'s own checks, in its order and with its
/// messages.
fn checked_kv_rows(
    rows: &HostTensor,
    capacity: u64,
    width: u64,
    row_offset: u64,
) -> Result<u64, ReferenceCpuError> {
    let unsupported =
        |reason: String| ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason);
    let (count, row_width) = rows.rows_cols()?;
    if row_width != width {
        return Err(unsupported(format!(
            "kv-write rows have width {row_width}, the store {width}"
        )));
    }
    if row_offset
        .checked_add(count)
        .is_none_or(|end| end > capacity)
    {
        return Err(unsupported(format!(
            "kv-write of {count} rows at {row_offset} exceeds the store's {capacity} rows"
        )));
    }
    Ok(count)
}

impl CompactKvStore {
    /// Bytes one row of `width` values takes in `precision`, its heads
    /// `head_dimension` wide; `None` when the geometry is unsupported.
    fn row_bytes(precision: KvStorePrecision, head_dimension: u64, width: u64) -> Option<usize> {
        let per_head = kv_row_bytes(precision, head_dimension)? as usize;
        let heads = usize::try_from(width / head_dimension).ok()?;
        per_head.checked_mul(heads)
    }

    /// The byte offset of row `row`'s record in `bytes`.
    fn row_offset(&self, row: usize) -> usize {
        row * self.row_bytes
    }

    /// A store of `capacity` rows of `width` values in `precision`, zeroed:
    /// every row holds its canonical zero pattern. `None` when the geometry
    /// is unsupported, the precision is not a block codec, or the byte sizes
    /// overflow.
    fn new(
        precision: KvStorePrecision,
        head_dimension: u64,
        capacity: u64,
        width: u64,
    ) -> Option<Self> {
        if precision.bits().is_some()
            || precision == KvStorePrecision::F32
            || !precision.supports_head_dimension(head_dimension)
            || width == 0
            || !width.is_multiple_of(head_dimension)
        {
            return None;
        }
        let row_bytes = Self::row_bytes(precision, head_dimension, width)?;
        let capacity_usize = usize::try_from(capacity).ok()?;
        let total = capacity_usize.checked_mul(row_bytes)?;
        let pattern = canonical_zero_row_bytes(precision, width)?;
        debug_assert_eq!(pattern.len(), row_bytes);
        let mut bytes = vec![0u8; total];
        for row in 0..capacity_usize {
            let start = row * row_bytes;
            bytes[start..start + row_bytes].copy_from_slice(&pattern);
        }
        Some(Self {
            precision,
            head_dimension,
            capacity,
            width,
            row_bytes,
            bytes,
        })
    }

    /// The store read back as the f32 values attention computes with:
    /// [`decode_kv_row`] over the persisted bytes, bit-identical to the round
    /// trip the old f32 mirror held. `None` when the persisted bytes are not
    /// whole records.
    fn read_back(&self) -> Option<HostTensor> {
        let data = decode_kv_row(&self.bytes, self.precision)?;
        HostTensor::new([self.capacity, self.width], data).ok()
    }

    /// Persists `rows` written at `row_offset` as their codec bytes.
    ///
    /// Every check runs before any byte is mutated (review F2): the
    /// whole-rows check lives in the dispatch arm (it maps to the same
    /// `KernelAttributeUnsupported` error the f32-mirror path produced), and
    /// this method validates the row width and bounds -- `kv_write`'s own
    /// checks, in its order and with its messages -- before splicing anything
    /// in. Rows outside the written range are untouched, so rollback stays
    /// copy-free: rows past the committed count are overwritten later.
    fn write_rows(&mut self, rows: &HostTensor, row_offset: u64) -> Result<(), ReferenceCpuError> {
        checked_kv_rows(rows, self.capacity, self.width, row_offset)?;
        debug_assert!(rows.data.len().is_multiple_of(self.width as usize));
        for (index, row) in rows.data.chunks_exact(self.width as usize).enumerate() {
            let encoded = encode_kv_row(row, self.precision).ok_or_else(|| {
                ReferenceCpuError::new(
                    ReferenceCpuErrorCode::ShapeUnsupported,
                    format!(
                        "kv-write rows of {:?} into a {} store of {}-wide heads",
                        rows.shape,
                        self.precision.as_str(),
                        self.head_dimension
                    ),
                )
            })?;
            debug_assert_eq!(encoded.len(), self.row_bytes);
            let start = self.row_offset(row_offset as usize + index);
            self.bytes[start..start + self.row_bytes].copy_from_slice(&encoded);
        }
        Ok(())
    }
}

/// The bytes a never-written row of `width` values holds in `precision`:
/// a pattern that decodes to `+0.0` for every value, bit-identical to the
/// f32 mirror's `vec![0.0; ..]` initialization. `None` for precisions this
/// store does not encode or a width that is not whole blocks.
///
/// The patterns were verified against `decode_kv_row` semantics: `bf16`
/// all-zero bytes (each `+0.0`); `q8_0` all-zero blocks (`+0.0` scale, code
/// 0, `+0.0 * 0`); `q4_0` a `+0.0` scale with every code 8 (`+0.0 * (8 - 8)`);
/// `q2_0` a `+0.0` scale with every code 1 (`+0.0 * (1 - 1)`). A written
/// all-zero row can encode differently (a `q4_0` zero row stores a `-0.0`
/// scale and reads back `-0.0`) -- exactly what the old mirror held through
/// the same encode/decode -- so written rows always go through
/// [`encode_kv_row`], never through these patterns.
fn canonical_zero_row_bytes(precision: KvStorePrecision, width: u64) -> Option<Vec<u8>> {
    let width = width as usize;
    match precision {
        KvStorePrecision::Bf16 => Some(vec![0u8; width * 2]),
        KvStorePrecision::Q8_0 => {
            if !width.is_multiple_of(KV_BLOCK_ELEMENTS) {
                return None;
            }
            Some(vec![0u8; width / KV_BLOCK_ELEMENTS * Q8_0_KV_BLOCK_BYTES])
        }
        KvStorePrecision::Q4_0 => {
            if !width.is_multiple_of(KV_BLOCK_ELEMENTS) {
                return None;
            }
            let mut bytes = Vec::with_capacity(width / KV_BLOCK_ELEMENTS * Q4_0_KV_BLOCK_BYTES);
            for _ in 0..width / KV_BLOCK_ELEMENTS {
                bytes.extend_from_slice(&0u16.to_le_bytes()); // +0.0 scale
                // Every code 8: +0.0 * (8 - 8) = +0.0.
                bytes.extend(std::iter::repeat_n(0x88u8, Q4_0_KV_BLOCK_BYTES - 2));
            }
            Some(bytes)
        }
        KvStorePrecision::Q2_0 => {
            if !width.is_multiple_of(KV_BLOCK_ELEMENTS) {
                return None;
            }
            let mut bytes = Vec::with_capacity(width / KV_BLOCK_ELEMENTS * Q2_0_KV_BLOCK_BYTES);
            for _ in 0..width / KV_BLOCK_ELEMENTS {
                bytes.extend_from_slice(&0u16.to_le_bytes()); // +0.0 scale
                // Every code 1: +0.0 * (1 - 1) = +0.0.
                bytes.extend(std::iter::repeat_n(0x55u8, Q2_0_KV_BLOCK_BYTES - 2));
            }
            Some(bytes)
        }
        KvStorePrecision::F32 | KvStorePrecision::Tq4 | KvStorePrecision::Tq3 => None,
    }
}

/// The norm of a head nothing has been written to since its store's history
/// started. A written head's norm is the root of a sum of squares, never
/// `-0.0`.
const UNWRITTEN_HEAD_NORM: f32 = -0.0;

/// A `[capacity, width]` KV store in a TurboQuant precision (`tq4`, `tq3`),
/// persisted as what the codec produces and no f32 mirror of it
/// (`quantize-kv-history` task 1.5). Reads dequantize it, bit-identically to
/// [`magnetar_provider_api::TurboQuantStoreState::write`]'s round trip.
///
/// A row never written reads back as `+0.0`. A write at row 0 starts a new
/// history: it sets the offsets, and since the codes of the previous history
/// mean nothing with other offsets, it drops them.
#[derive(Clone, Debug)]
struct TurboQuantKvStore {
    precision: KvStorePrecision,
    head_dimension: u64,
    capacity: u64,
    /// One a column, set by the write at row 0; zeros before it.
    offsets: Vec<f32>,
    /// `capacity` rows of a record a head: its packed indices, then its norm.
    codes: Vec<u8>,
    /// The first rows, kept exact beside their codes
    /// (`keep-turboquant-kv-head-exact`).
    exact: Vec<f32>,
}

impl TurboQuantKvStore {
    /// A store nothing has been written to. `None` for another kind of
    /// precision, an unsupported geometry, or sizes that overflow.
    fn new(
        precision: KvStorePrecision,
        head_dimension: u64,
        capacity: u64,
        width: u64,
        exact_rows: u64,
    ) -> Option<Self> {
        if !precision.is_turboquant() || width == 0 {
            return None;
        }
        let size = |bytes: Option<u64>| usize::try_from(bytes?).ok();
        let mut store = Self {
            precision,
            head_dimension,
            capacity,
            offsets: vec![0.0; size(Some(width))?],
            codes: vec![0; size(precision.stored_bytes(capacity, width, head_dimension))?],
            exact: vec![0.0; size(exact_rows.min(capacity).checked_mul(width))?],
        };
        store.forget();
        Some(store)
    }

    fn width(&self) -> usize {
        self.offsets.len()
    }

    fn record_bytes(&self) -> usize {
        self.precision.head_row_bytes(self.head_dimension) as usize
    }

    fn bits(&self) -> u32 {
        self.precision.bits().expect("a TurboQuant precision")
    }

    /// Makes every row one that was never written.
    fn forget(&mut self) {
        let record = self.record_bytes();
        for head in self.codes.chunks_exact_mut(record) {
            let (indices, norm) = head.split_at_mut(record - 4);
            indices.fill(0);
            norm.copy_from_slice(&UNWRITTEN_HEAD_NORM.to_le_bytes());
        }
        self.exact.fill(0.0);
    }

    fn byte_len(&self) -> u64 {
        let f32_values = self.offsets.len() + self.exact.len();
        (self.codes.len() + f32_values * std::mem::size_of::<f32>()) as u64
    }

    fn read_back(&self) -> Option<HostTensor> {
        let (width, dimension) = (self.width(), self.head_dimension as usize);
        let (signs, codebook) = (
            turboquant_signs(self.head_dimension),
            turboquant_codebook(self.head_dimension, self.bits()),
        );
        let mut data = vec![0.0_f32; self.capacity as usize * width];
        data[..self.exact.len()].copy_from_slice(&self.exact);
        let heads = data
            .chunks_exact_mut(dimension)
            .zip(self.codes.chunks_exact(self.record_bytes()))
            .enumerate()
            .skip(self.exact.len() / dimension);
        for (head, (values, record)) in heads {
            let (indices, norm) = record.split_at(record.len() - 4);
            let norm = f32::from_le_bytes(norm.try_into().ok()?);
            if norm.to_bits() == UNWRITTEN_HEAD_NORM.to_bits() {
                continue;
            }
            let indices = turboquant_unpack(indices, self.bits(), dimension);
            let stored =
                turboquant_dequantize_head(&TurboQuantHead { norm, indices }, &signs, &codebook);
            let column = head * dimension % width;
            for ((value, stored), offset) in
                values.iter_mut().zip(stored).zip(&self.offsets[column..])
            {
                *value = stored + offset;
            }
        }
        HostTensor::new([self.capacity, width as u64], data).ok()
    }

    /// Persists `rows` written at `row_offset`. Every check runs before any
    /// byte is mutated.
    fn write_rows(&mut self, rows: &HostTensor, row_offset: u64) -> Result<(), ReferenceCpuError> {
        let (width, dimension) = (self.width(), self.head_dimension as usize);
        if checked_kv_rows(rows, self.capacity, width as u64, row_offset)? == 0 {
            return Ok(());
        }
        if row_offset == 0 {
            self.forget();
            self.offsets = turboquant_store_offsets(&rows.data, width);
        }
        let (signs, codebook) = (
            turboquant_signs(self.head_dimension),
            turboquant_codebook(self.head_dimension, self.bits()),
        );
        let (bits, record_bytes) = (self.bits(), self.record_bytes());
        let first = row_offset as usize * width;
        let records = self.codes.chunks_exact_mut(record_bytes);
        for ((head, record), values) in records
            .enumerate()
            .skip(first / dimension)
            .zip(rows.data.chunks_exact(dimension))
        {
            let column = head * dimension % width;
            let centered: Vec<f32> = values
                .iter()
                .zip(&self.offsets[column..])
                .map(|(value, offset)| value - offset)
                .collect();
            let quantized = turboquant_quantize_head(&centered, &signs, &codebook);
            let (indices, norm) = record.split_at_mut(record_bytes - 4);
            indices.copy_from_slice(&turboquant_pack(&quantized.indices, bits));
            norm.copy_from_slice(&quantized.norm.to_le_bytes());
        }
        if let Some(exact) = self.exact.get_mut(first..) {
            let kept = exact.len().min(rows.data.len());
            exact[..kept].copy_from_slice(&rows.data[..kept]);
        }
        Ok(())
    }
}

/// A KV store the Reference CPU persists compactly, no f32 mirror beside it.
#[derive(Clone, Debug)]
enum CompactStore {
    Blocks(CompactKvStore),
    TurboQuant(TurboQuantKvStore),
}

impl CompactStore {
    /// A zeroed store; `None` for f32 and for an unsupported geometry.
    fn new(
        precision: KvStorePrecision,
        head_dimension: u64,
        capacity: u64,
        width: u64,
        exact_rows: u64,
    ) -> Option<Self> {
        if precision.is_turboquant() {
            TurboQuantKvStore::new(precision, head_dimension, capacity, width, exact_rows)
                .map(Self::TurboQuant)
        } else {
            CompactKvStore::new(precision, head_dimension, capacity, width).map(Self::Blocks)
        }
    }

    fn precision(&self) -> KvStorePrecision {
        match self {
            Self::Blocks(store) => store.precision,
            Self::TurboQuant(store) => store.precision,
        }
    }

    fn head_dimension(&self) -> u64 {
        match self {
            Self::Blocks(store) => store.head_dimension,
            Self::TurboQuant(store) => store.head_dimension,
        }
    }

    /// `[capacity, width]`.
    fn shape(&self) -> [u64; 2] {
        match self {
            Self::Blocks(store) => [store.capacity, store.width],
            Self::TurboQuant(store) => [store.capacity, store.width() as u64],
        }
    }

    /// The bytes of the buffers this store holds.
    fn byte_len(&self) -> u64 {
        match self {
            Self::Blocks(store) => store.bytes.len() as u64,
            Self::TurboQuant(store) => store.byte_len(),
        }
    }

    fn read_back(&self) -> Option<HostTensor> {
        match self {
            Self::Blocks(store) => store.read_back(),
            Self::TurboQuant(store) => store.read_back(),
        }
    }

    /// Persists the rows a `kv-write` puts at `row_offset`. Every check runs
    /// before any byte is mutated (review F2).
    fn write_rows(&mut self, rows: &HostTensor, row_offset: u64) -> Result<(), KernelError> {
        let [_, width] = self.shape();
        if !rows.data.len().is_multiple_of(width as usize) {
            return Err(KernelError::KernelAttributeUnsupported {
                attribute: format!(
                    "kv-write rows of {:?} into a {} store of {}-wide heads",
                    rows.shape,
                    self.precision().as_str(),
                    self.head_dimension()
                ),
            });
        }
        match self {
            Self::Blocks(store) => store.write_rows(rows, row_offset),
            Self::TurboQuant(store) => store.write_rows(rows, row_offset),
        }
        .map_err(KernelError::from)
    }
}

/// What the Reference CPU holds under one resource id.
#[derive(Clone, Debug)]
enum StoredTensor {
    Host(HostTensor),
    /// A KV store created in a precision other than `f32`, kept as its codec
    /// bytes: the Provider's real allocation, which its
    /// `kv_store_stored_bytes` report counts exactly.
    Compact(CompactStore),
}

impl StoredTensor {
    fn compact(&self) -> Option<&CompactStore> {
        match self {
            Self::Host(_) => None,
            Self::Compact(store) => Some(store),
        }
    }

    /// The bytes of the buffers held.
    fn byte_len(&self) -> u64 {
        match self {
            Self::Host(tensor) => tensor.data.len() as u64 * std::mem::size_of::<f32>() as u64,
            Self::Compact(store) => store.byte_len(),
        }
    }

    fn shape(&self) -> Vec<u64> {
        match self {
            Self::Host(tensor) => tensor.shape.clone(),
            Self::Compact(store) => store.shape().to_vec(),
        }
    }

    /// The f32 values: a compact store goes through its codecs.
    fn read_back(&self) -> Option<HostTensor> {
        match self {
            Self::Host(tensor) => Some(tensor.clone()),
            Self::Compact(store) => store.read_back(),
        }
    }
}

/// Reference CPU's execution boundary. Holds Provider-owned, opaque tensor
/// storage keyed by [`TensorResourceId`]; the Runtime only ever references
/// resources by identity.
pub struct ReferenceCpuExecutor {
    /// Lets a delivery test dispatch its scripted prepared kernel.
    #[cfg(test)]
    pub(crate) prepared_as_matmul: std::sync::atomic::AtomicBool,
    /// One map for f32 tensors and compact KV stores, so that a write of one
    /// kind replaces the other in a single step.
    storage: Mutex<BTreeMap<TensorResourceId, StoredTensor>>,
    observations: Mutex<Vec<KernelObservation>>,
    submitted: Mutex<BTreeMap<ProviderExecutionId, ProviderExecutionRequest>>,
    /// Results of Kernel invocations submitted through
    /// [`Self::submit_kernel_invocation`], keyed by the
    /// [`ProviderExecutionHandle`] returned at submission time and removed
    /// on the first [`Self::complete_kernel_invocation`] call that consumes
    /// them (single-consumption; task 5.3/Correctif 2 causality).
    kernel_executions: Mutex<BTreeMap<ProviderExecutionId, KernelResult>>,
    /// The current `MemoryManager` allocation backing each resource id
    /// written through [`Self::write_tensor_admitted`], so a later write
    /// to the *same* resource id can release the allocation it replaces
    /// instead of leaving it accounted forever. Resources written through
    /// plain [`Self::write_tensor`] are never tracked here -- that path
    /// remains genuinely unadmitted, unchanged.
    resource_allocations: Mutex<BTreeMap<TensorResourceId, MemoryAllocationId>>,
    next_execution_ordinal: AtomicU64,
}

impl Default for ReferenceCpuExecutor {
    fn default() -> Self {
        Self {
            #[cfg(test)]
            prepared_as_matmul: Default::default(),
            storage: Mutex::new(BTreeMap::new()),
            observations: Mutex::new(Vec::new()),
            submitted: Mutex::new(BTreeMap::new()),
            kernel_executions: Mutex::new(BTreeMap::new()),
            resource_allocations: Mutex::new(BTreeMap::new()),
            next_execution_ordinal: AtomicU64::new(0),
        }
    }
}

impl ReferenceCpuExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_tensor(&self, id: TensorResourceId, tensor: HostTensor) {
        // A tensor written whole is f32, whatever the id held before.
        self.storage
            .lock()
            .unwrap()
            .insert(id, StoredTensor::Host(tensor));
    }

    pub fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.storage.lock().unwrap().get(id)?.read_back()
    }

    #[cfg(test)]
    /// Drops a tensor from this executor's opaque storage. Returns `true`
    /// if `id` was present and removed, `false` if it was already absent.
    /// The allocations this executor tracks for its admitted resources.
    pub(crate) fn tracked_allocations(&self) -> BTreeMap<TensorResourceId, MemoryAllocationId> {
        self.resource_allocations.lock().unwrap().clone()
    }

    #[cfg(test)]
    /// How many tensors this executor's opaque storage currently holds,
    /// compact KV stores included (review F9: they are held resources too).
    pub(crate) fn stored_tensor_count(&self) -> usize {
        self.storage.lock().unwrap().len()
    }

    #[cfg(test)]
    /// The bytes this executor actually persists for `id` -- a compact store's
    /// buffers or an f32 tensor's data -- measured from the real persisted
    /// buffers, never from the layout formula. `None` when it does not hold
    /// `id`.
    ///
    /// Honest scope of this measurement (`quantize-kv-history` task 1.5): it
    /// detects f32-mirror or residue divergence from the Provider's report,
    /// but a compact store's code buffer is sized with the same arithmetic
    /// the default `kv_store_stored_bytes` report uses, so admitted == report
    /// == measured does NOT independently validate that formula -- the
    /// provider-api tests `stored_bytes_are_the_bytes_the_codec_writes` and
    /// `stored_sizes_are_the_bytes_the_codec_packs` do.
    pub(crate) fn actual_allocation_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        self.storage
            .lock()
            .unwrap()
            .get(id)
            .map(StoredTensor::byte_len)
    }

    pub fn release_tensor(&self, id: &TensorResourceId) -> bool {
        self.storage.lock().unwrap().remove(id).is_some()
    }

    /// See [`ProviderExecutionApi::write_zeroed_kv_store`]: a store of zeros
    /// whose `kv-write` rows are persisted as their compact codec bytes
    /// (`quantize-kv-history` task 1.5).
    /// `false` for a shape that is not `[capacity, whole heads]` or an
    /// unsupported head width.
    pub fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> bool {
        self.write_zeroed_kv_store_with_exact_head(id, shape, precision, head_dimension, 0)
    }

    /// See [`ProviderExecutionApi::write_zeroed_kv_store_with_exact_head`]:
    /// [`Self::write_zeroed_kv_store`] whose first `exact_rows` rows stay
    /// exact (`keep-turboquant-kv-head-exact`).
    ///
    /// A store in any precision but `f32` is persisted as its compact codec
    /// bytes (`CompactStore`) -- the real allocation the Provider's
    /// `kv_store_stored_bytes` report counts exactly -- with no f32 mirror. An
    /// f32 store is a plain zeroed `HostTensor`.
    pub fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> bool {
        let [capacity, width] = shape else {
            return false;
        };
        if !precision.supports_head_dimension(head_dimension)
            || !width.is_multiple_of(head_dimension)
        {
            return false;
        }
        if precision == KvStorePrecision::F32 {
            let Ok(zeros) = HostTensor::new(
                [*capacity, *width],
                vec![0.0; (*capacity * *width) as usize],
            ) else {
                return false;
            };
            self.write_tensor(id.clone(), zeros);
            return true;
        }
        let Some(store) =
            CompactStore::new(precision, head_dimension, *capacity, *width, exact_rows)
        else {
            return false;
        };
        self.storage
            .lock()
            .unwrap()
            .insert(id.clone(), StoredTensor::Compact(store));
        true
    }

    /// The precision a KV store was created in, with its head width, when
    /// it is not f32.
    pub fn kv_store_precision(&self, id: &TensorResourceId) -> Option<(KvStorePrecision, u64)> {
        let storage = self.storage.lock().unwrap();
        let store = storage.get(id)?.compact()?;
        Some((store.precision(), store.head_dimension()))
    }

    /// See [`ProviderExecutionApi::release_admitted_tensor`]: releases the
    /// `MemoryManager` allocation this executor tracked for `id` (from a
    /// prior [`Self::write_tensor_admitted`] call), if any, then drops `id`
    /// from storage exactly like [`Self::release_tensor`].
    pub fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> bool {
        if let Some(allocation) = self.resource_allocations.lock().unwrap().remove(id) {
            let _ = memory.release(allocation);
        }
        self.release_tensor(id)
    }

    /// See [`ProviderExecutionApi::write_tensor_admitted`]: admits `tensor`
    /// through `memory` before writing it, and releases whatever allocation
    /// this executor previously admitted for the same `id`, if any.
    pub fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        let byte_size = tensor.data.len() as u64 * std::mem::size_of::<f32>() as u64;
        let allocation = memory.allocate(MemoryAllocationRequest::new(
            class,
            byte_size,
            MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
            owner,
        ))?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(id.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.write_tensor(id, tensor);
        Ok(())
    }

    /// See [`ProviderExecutionApi::read_tensor_value`]: always
    /// [`TensorValue::Host`] -- Reference CPU never declines host
    /// materialization.
    pub fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.read_tensor(id).map(TensorValue::Host)
    }

    /// See [`ProviderExecutionApi::resident_shape`].
    pub fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.storage
            .lock()
            .unwrap()
            .get(id)
            .map(StoredTensor::shape)
    }

    /// See [`ProviderExecutionApi::copy_tensor_admitted`]: a copy under the
    /// new id, admitted with the same admit-then-store shape
    /// [`Self::write_tensor_admitted`] uses, but returning the allocation id
    /// (`write_tensor_admitted`'s own signature predates this need and stays
    /// unchanged for its existing callers). A compact KV store is copied as
    /// its compact bytes and admitted at its real compact size; any other
    /// tensor is a `HostTensor` clone admitted at its f32 size (review F9:
    /// the source is read once).
    pub fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        let copy = self
            .storage
            .lock()
            .unwrap()
            .get(from)
            .cloned()
            .ok_or_else(|| {
                TensorValueAdmissionError::Memory(MemoryError::AllocationDenied {
                    reason: format!("copy_tensor_admitted: source resource '{from}' not found"),
                })
            })?;
        let allocation = memory
            .allocate(MemoryAllocationRequest::new(
                class,
                copy.byte_len(),
                MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(
                    REFERENCE_CPU_PROVIDER_NAME,
                )),
                owner,
            ))
            .map_err(TensorValueAdmissionError::Memory)?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(to.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.storage.lock().unwrap().insert(to, copy);
        Ok(allocation.id)
    }

    /// See [`ProviderExecutionApi::write_tensor_value`]. Reference CPU only
    /// ever receives [`TensorValue::Host`]; an [`TensorValue::Opaque`] write
    /// (which would mean "store this, but I have no bytes for it") is not
    /// meaningful for a host-visible-only Provider, so it is a documented
    /// no-op rather than a panic. Reference CPU's own storage write is
    /// genuinely infallible (an in-memory map insert), so this always
    /// returns `Ok`; the `Result` shape exists for the trait's general
    /// contract (`generalize-first-native-provider-dispatch`'s "Provider
    /// TensorValue Mutation Error Channel"), not because this Provider can
    /// fail here.
    pub fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        if let TensorValue::Host(tensor) = value {
            self.write_tensor(id, tensor);
        }
        Ok(())
    }

    /// See [`ProviderExecutionApi::write_tensor_value_admitted`]. Same
    /// `Opaque`-is-a-no-op reasoning as [`Self::write_tensor_value`]; an
    /// `Opaque` write admits nothing and succeeds trivially, since there is
    /// no byte size to account for it. The `Host` case delegates to
    /// [`Self::write_tensor_admitted`], which already has the correct
    /// admit-then-write shape; wrapped in `TensorValueAdmissionError::Memory`
    /// since that delegate's own failure is always a Memory Manager
    /// admission failure for this Provider (its write is infallible).
    pub fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        match value {
            TensorValue::Host(tensor) => self
                .write_tensor_admitted(memory, id, tensor, class, owner)
                .map_err(TensorValueAdmissionError::Memory),
            TensorValue::Opaque => Ok(()),
        }
    }

    /// The most recent Kernel observations, oldest first, at most
    /// `KERNEL_OBSERVATION_LOG_CAPACITY` of them.
    pub fn observations(&self) -> Vec<KernelObservation> {
        let observations = self.observations.lock().unwrap();
        let start = observations
            .len()
            .saturating_sub(KERNEL_OBSERVATION_LOG_CAPACITY);
        observations[start..].to_vec()
    }

    fn observe(&self, observation: KernelObservation) {
        let mut observations = self.observations.lock().unwrap();
        // Bounded like the Runtime's own observation logs: a resident model
        // records two observations per dispatched Kernel for as long as it
        // serves. Dropping the oldest half at twice the capacity keeps the
        // cost per observation amortized O(1).
        if observations.len() >= 2 * KERNEL_OBSERVATION_LOG_CAPACITY {
            observations.drain(..KERNEL_OBSERVATION_LOG_CAPACITY);
        }
        observations.push(observation);
    }

    /// Runs a small, fixed set of known-input/known-output checks against
    /// this Provider's own correctness-first Kernel functions and records
    /// the result as a Kernel observation. This is Reference CPU's own
    /// conformance report; it is distinct from the shared
    /// `ProviderConformanceSuite` (which exercises Provider/Device/Kernel
    /// contract structure generically, not per-Operator numeric semantics).
    pub fn run_conformance_checks(&self) -> ReferenceCpuConformanceReport {
        let close = |a: &[f32], b: &[f32]| -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
        };
        let mut checks = Vec::new();

        let matmul_result = matmul(
            &HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap(),
            &HostTensor::new([2, 2], [5.0, 6.0, 7.0, 8.0]).unwrap(),
            false,
            false,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "matmul-known-output",
            passed: matches!(&matmul_result, Ok(output) if close(&output.data, &[19.0, 22.0, 43.0, 50.0])),
            detail: matmul_result.err().map(|error| error.to_string()),
        });

        let embedding_result = embedding_lookup(
            &HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap(),
            &HostTensor::new([1], [1.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "embedding-known-output",
            passed: matches!(&embedding_result, Ok(output) if close(&output.data, &[3.0, 4.0])),
            detail: embedding_result.err().map(|error| error.to_string()),
        });

        let rmsnorm_result = rmsnorm(
            &HostTensor::new([1, 2], [3.0, 4.0]).unwrap(),
            &HostTensor::new([2], [1.0, 1.0]).unwrap(),
            1e-6,
        );
        // mean_square = (3^2 + 4^2) / 2 = 12.5; scale = 1 / sqrt(12.5).
        let rmsnorm_scale = 1.0_f32 / 12.5_f32.sqrt();
        checks.push(ReferenceCpuConformanceCheck {
            name: "rmsnorm-known-output",
            passed: matches!(&rmsnorm_result, Ok(output) if close(&output.data, &[3.0 * rmsnorm_scale, 4.0 * rmsnorm_scale])),
            detail: rmsnorm_result.err().map(|error| error.to_string()),
        });

        let rope_result = rope(
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            10000.0,
            1.0,
            2,
            0,
            1,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "rope-baseline-known-output",
            passed: matches!(&rope_result, Ok(output) if close(&output.data, &[1.0, 0.0])),
            detail: rope_result.err().map(|error| error.to_string()),
        });

        let attention_result = attention(
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            &HostTensor::new([1, 2], [5.0, 6.0]).unwrap(),
            1,
            2,
            None,
            None,
            true,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "attention-single-token-known-output",
            passed: matches!(&attention_result, Ok(output) if close(&output.data, &[5.0, 6.0])),
            detail: attention_result.err().map(|error| error.to_string()),
        });

        let softmax_result = softmax_rows(&HostTensor::new([1, 2], [0.0, 0.0]).unwrap());
        checks.push(ReferenceCpuConformanceCheck {
            name: "softmax-uniform-input",
            passed: matches!(&softmax_result, Ok(output) if close(&output.data, &[0.5, 0.5])),
            detail: softmax_result.err().map(|error| error.to_string()),
        });

        let silu_result = silu(&HostTensor::new([1], [0.0]).unwrap());
        checks.push(ReferenceCpuConformanceCheck {
            name: "silu-zero-input",
            passed: close(&silu_result.data, &[0.0]),
            detail: None,
        });

        let add_result = add(
            &HostTensor::new([2], [1.0, 2.0]).unwrap(),
            &HostTensor::new([2], [3.0, 4.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "add-known-output",
            passed: matches!(&add_result, Ok(output) if close(&output.data, &[4.0, 6.0])),
            detail: add_result.err().map(|error| error.to_string()),
        });

        let mul_result = mul(
            &HostTensor::new([2], [2.0, 3.0]).unwrap(),
            &HostTensor::new([2], [4.0, 5.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "mul-known-output",
            passed: matches!(&mul_result, Ok(output) if close(&output.data, &[8.0, 15.0])),
            detail: mul_result.err().map(|error| error.to_string()),
        });

        let residual_add_result = residual_add(
            &HostTensor::new([2], [1.0, 2.0]).unwrap(),
            &HostTensor::new([2], [10.0, 20.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "residual-add-known-output",
            passed: matches!(&residual_add_result, Ok(output) if close(&output.data, &[11.0, 22.0])),
            detail: residual_add_result.err().map(|error| error.to_string()),
        });

        let dtype_conversion_result = dtype_conversion(
            &HostTensor::new([1], [1.0]).unwrap(),
            ComputeDType::Float32,
            ComputeDType::Float32,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "dtype-conversion-f32-explicit",
            passed: matches!(&dtype_conversion_result, Ok(output) if close(&output.data, &[1.0])),
            detail: dtype_conversion_result.err().map(|error| error.to_string()),
        });

        let layout_conversion_result = layout_conversion(
            &HostTensor::new([1], [1.0]).unwrap(),
            TensorLayoutKind::Contiguous,
            TensorLayoutKind::Contiguous,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "layout-conversion-contiguous-explicit",
            passed: matches!(&layout_conversion_result, Ok(output) if close(&output.data, &[1.0])),
            detail: layout_conversion_result
                .err()
                .map(|error| error.to_string()),
        });

        checks.push(reference_cpu_tensor_resource_conformance_check());

        let report = ReferenceCpuConformanceReport {
            profile: REFERENCE_CPU_CONFORMANCE_PROFILE,
            checks,
        };
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelConformanceResult)
                .with_redacted_metadata("profile", report.profile)
                .with_redacted_metadata("passed", report.is_conformant().to_string())
                .with_redacted_metadata("checks", report.checks.len().to_string()),
        );
        report
    }

    fn attribute_float(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: f32,
    ) -> f32 {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Float(value)) => *value as f32,
            _ => default,
        }
    }

    fn attribute_float_opt(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Option<f32> {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Float(value)) => Some(*value as f32),
            _ => None,
        }
    }

    fn attribute_integer(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Option<u64> {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Integer(value)) if *value >= 0 => Some(*value as u64),
            _ => None,
        }
    }

    fn attribute_bool(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: bool,
    ) -> bool {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Boolean(value)) => *value,
            _ => default,
        }
    }

    /// Evaluates [`evaluate_fallback`] and records the decision as a Kernel
    /// observation (considered, then used or failed) so fallback use is
    /// observable rather than silent.
    pub fn evaluate_fallback_observed(
        &self,
        kernel: &KernelId,
        affinity: &ResourceAffinity,
        context: &FallbackPolicyContext,
    ) -> Result<(), ReferenceCpuError> {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelFallbackConsidered)
                .with_kernel(kernel),
        );
        match evaluate_fallback(affinity, context) {
            Ok(()) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelFallbackUsed)
                        .with_kernel(kernel),
                );
                Ok(())
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelFallbackFailed)
                        .with_kernel(kernel)
                        .with_redacted_metadata("error", error.id()),
                );
                Err(error)
            }
        }
    }

    /// Requests scratch-space workspace through the Runtime's
    /// [`MemoryManager`] (used by Kernels, such as `attention`, that
    /// advertise a required workspace) and returns the allocation to attach
    /// to the [`KernelInvocation`] via `with_workspace`.
    pub fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
        let request = MemoryAllocationRequest::new(
            MemoryAllocationClass::TemporaryWorkspace,
            size_bytes,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::Provider(provider),
        );
        memory.allocate(request).map(|allocation| allocation.id)
    }

    /// Admits Runtime memory for every declared output of one
    /// [`KernelInvocation`] *before* dispatching it, then executes it and
    /// records tensor residency through the Runtime's [`MemoryManager`], so
    /// Provider materialization can never precede Runtime admission.
    ///
    /// If admission for any output is denied, the Kernel is never dispatched
    /// (`self.execute_invocation` is not called) and no bytes are written
    /// into Provider-owned storage. Reservations already admitted for this
    /// invocation are released before returning.
    pub fn execute_invocation_with_memory_manager(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> KernelResult {
        let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
        let mut admitted: Vec<(TensorResourceId, MemoryAllocationId)> =
            Vec::with_capacity(invocation.outputs.len());
        // Resource ids a caller already admitted before submission
        // (`MemoryManager::admit_kernel_output`,
        // `unify-provider-output-admission-and-residency`) -- this
        // Provider never self-admitted them (`resource_allocations` has no
        // entry), yet `memory` already has a residency record for them.
        // Honored as-is: no second, Provider-owned allocation, no
        // overwriting the caller's own residency/placement/ownership
        // choice.
        let mut preadmitted: std::collections::BTreeSet<TensorResourceId> =
            std::collections::BTreeSet::new();
        for output in &invocation.outputs {
            let resource = &output.resource;
            // Pre-admitted whenever the residency record names an
            // allocation other than the one this Provider tracks for the
            // id: the caller admitted it, or re-admitted it after this
            // Provider's own last write of the same id (an edge both
            // pre-admitted per step and explicitly written). Self-admitting
            // over it would overwrite the caller's residency record and
            // orphan the caller's allocation once per step
            // (`bound-memory-manager-bookkeeping`); instead the caller's
            // record stays authoritative and this Provider's stale
            // tracking entry for the id is dropped.
            let tracked = self
                .resource_allocations
                .lock()
                .unwrap()
                .get(&resource.id)
                .copied();
            let resident = memory
                .tensor_residency(&resource.id)
                .and_then(|residency| residency.allocation);
            if memory.tensor_residency(&resource.id).is_some() && resident != tracked {
                if let Some(stale) = self
                    .resource_allocations
                    .lock()
                    .unwrap()
                    .remove(&resource.id)
                {
                    let _ = memory.release(stale);
                }
                preadmitted.insert(resource.id.clone());
                continue;
            }
            let byte_size = match resource.descriptor.byte_size() {
                Ok(byte_size) => byte_size,
                Err(error) => {
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "cannot admit output {}: invalid tensor descriptor ({error:?})",
                                resource.id
                            ),
                        },
                    );
                }
            };
            let request = MemoryAllocationRequest::new(
                MemoryAllocationClass::Tensor,
                byte_size,
                MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
                MemoryAllocationOwner::Provider(provider.clone()),
            )
            .with_affinity(resource.affinity.clone());
            match memory.allocate(request) {
                Ok(allocation) => admitted.push((resource.id.clone(), allocation.id)),
                Err(error) => {
                    self.observe(
                        KernelObservation::new(
                            KernelObservationKind::KernelMemoryFeasibilityFailed,
                        )
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                    );
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "memory admission denied for output {}: {error:?}",
                                resource.id
                            ),
                        },
                    );
                }
            }
        }

        let result = self.execute_invocation(advertisement, operator, invocation);
        if result.status != KernelResultStatus::Succeeded {
            for (_, allocation_id) in &admitted {
                let _ = memory.release(*allocation_id);
            }
            return result;
        }
        for resource in &result.updated_resources {
            if preadmitted.contains(&resource.id) {
                // The caller's own residency record is already
                // authoritative -- do not overwrite it with a
                // Provider-chosen placement/affinity, and this Provider
                // does not own its lifecycle (no entry to add to
                // `resource_allocations`).
                continue;
            }
            let Some((_, allocation_id)) = admitted
                .iter()
                .find(|(resource_id, _)| *resource_id == resource.id)
                .map(|(resource_id, allocation_id)| (resource_id.clone(), *allocation_id))
            else {
                continue;
            };
            let _ = memory.record_tensor_residency(
                TensorResidency::new(
                    resource.id.clone(),
                    MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
                    resource.affinity.clone(),
                )
                .with_allocation(allocation_id),
            );
            // Replace-and-release whatever this same resource id's previous
            // Kernel invocation admitted, mirroring `write_tensor_admitted`'s
            // own pattern (`enable-device-resident-kernel-chaining`'s
            // discovered leak fix): a Kernel-internal output id (e.g.
            // `{operation_id}.out`) is stable across every generation step
            // that dispatches the same graph node, so without this, every
            // single node dispatch would admit a fresh `MemoryAllocationId`
            // that nothing ever releases -- an unbounded Memory Manager
            // ledger leak over a long-running session.
            let previous = self
                .resource_allocations
                .lock()
                .unwrap()
                .insert(resource.id.clone(), allocation_id);
            if let Some(previous) = previous {
                let _ = memory.release(previous);
            }
        }
        result
    }

    fn next_provider_execution_id(&self, label: &str) -> ProviderExecutionId {
        let ordinal = self.next_execution_ordinal.fetch_add(1, Ordering::Relaxed);
        ProviderExecutionId::new(format!("{REFERENCE_CPU_PROVIDER_NAME}:{label}:{ordinal}"))
    }

    /// Submits one Runtime-created [`KernelInvocation`] for execution and
    /// returns the [`ProviderExecutionHandle`] that causally identifies it:
    /// since Reference CPU is a synchronous Provider, the numerical work
    /// (via [`Self::execute_invocation_with_memory_manager`]) runs as part
    /// of this call, and the resulting [`KernelResult`] is stored under the
    /// returned handle for a later, single [`Self::complete_kernel_invocation`]
    /// call to observe. No [`ProviderExecutionHandle`] is ever constructed
    /// without a corresponding submission (Correctif 2: Provider submit and
    /// complete are causal, not post-hoc evidence).
    pub fn submit_kernel_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> ProviderExecutionHandle {
        let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
        let execution_id = self.next_provider_execution_id(invocation.id.as_str());
        let handle = ProviderExecutionHandle {
            id: execution_id.clone(),
            operation: ScheduledOperationId::new(
                self.next_execution_ordinal.load(Ordering::Relaxed),
            ),
            plan: ExecutionPlanId::new(invocation.id.as_str().to_string()),
            provider,
            device: None,
        };
        let result = self.execute_invocation_with_memory_manager(
            advertisement,
            operator,
            invocation,
            memory,
        );
        self.kernel_executions
            .lock()
            .unwrap()
            .insert(execution_id, result);
        handle
    }

    /// Observes the result of a Kernel invocation previously submitted
    /// through [`Self::submit_kernel_invocation`]. Fails with a structured
    /// error if `handle` was never returned by that method, or has already
    /// been completed once (single consumption: the stored result is
    /// removed on success).
    pub fn complete_kernel_invocation(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.kernel_executions
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no Kernel execution is associated with this handle: it was never \
                     submitted through submit_kernel_invocation, or has already been \
                     completed once",
                )
            })
    }

    /// Executes one Runtime-created [`KernelInvocation`] against this
    /// Provider's advertised Kernel, dispatching to the matching pure kernel
    /// function and recording its output(s) in opaque host storage.
    pub fn execute_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
    ) -> KernelResult {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelDispatchStarted)
                .with_kernel(&invocation.kernel)
                .with_invocation(invocation.id.clone()),
        );
        if invocation.deadline_millis == Some(0) {
            let error = KernelError::KernelTimeout;
            self.observe(
                KernelObservation::new(KernelObservationKind::KernelTimeout)
                    .with_kernel(&invocation.kernel)
                    .with_invocation(invocation.id.clone()),
            );
            return KernelResult::failure(invocation.id.clone(), error);
        }
        match advertisement
            .validate_invocation(operator, invocation)
            .and_then(|()| self.run_invocation(invocation))
        {
            Ok(result) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchCompleted)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                );
                result
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchFailed)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone())
                        .with_redacted_metadata("error", error.id()),
                );
                KernelResult::failure(invocation.id.clone(), error)
            }
        }
    }

    fn input_tensor(
        &self,
        invocation: &KernelInvocation,
        index: usize,
    ) -> Result<HostTensor, KernelError> {
        let resource =
            invocation
                .inputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing input at index {index}"),
                })?;
        self.read_tensor(&resource.resource.id)
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: format!(
                    "no materialized data for input resource {}",
                    resource.resource.id
                ),
            })
    }

    fn store_output(
        &self,
        invocation: &KernelInvocation,
        index: usize,
        tensor: HostTensor,
    ) -> Result<TensorResourceDescriptor, KernelError> {
        let resource =
            invocation
                .outputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing output at index {index}"),
                })?;
        self.write_tensor(resource.resource.id.clone(), tensor);
        Ok(resource.resource.clone())
    }

    /// `matmul` and `matmul-bias` accumulate in f32 only; any other
    /// requested `accumulation_dtype` is rejected rather than ignored.
    fn require_f32_accumulation(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<(), KernelError> {
        if let Some(OperatorAttributeValue::DType(dtype)) = attributes.get("accumulation_dtype")
            && *dtype != ComputeDType::Float32
        {
            return Err(KernelError::KernelDTypeUnsupported {
                dtype: format!("Reference CPU only accumulates in f32; requested {dtype:?}"),
            });
        }
        Ok(())
    }

    /// `attention-by-row`: writes each row of K and V after the rows its
    /// session holds, in place, then runs `attention` for that session's query
    /// over its own rows. Every row is checked before the first one is written.
    fn attention_by_row(&self, invocation: &KernelInvocation) -> Result<HostTensor, KernelError> {
        let shapes: Vec<&[u64]> = invocation
            .inputs
            .iter()
            .map(|input| &input.resource.descriptor.shape.dimensions[..])
            .collect();
        let config =
            AttentionByRow::new(&invocation.attributes, &shapes).map_err(KernelError::from)?;
        let [q, k, v, held] = [0, 1, 2, 3].map(|index| self.input_tensor(invocation, index));
        let (q, k, v) = (q?, k?, v?);
        let held = row_positions(&held?, config.rows).map_err(KernelError::from)?;
        let stores = &invocation.inputs[crate::operator::ATTENTION_BY_ROW_LEADING_INPUTS..];
        let failed = |reason: String| KernelError::KernelExecutionFailed { reason };
        let ids: BTreeSet<_> = stores.iter().map(|store| &store.resource.id).collect();
        if ids.len() != stores.len() {
            return Err(failed("two rows of attention-by-row share a store".into()));
        }
        let width = config.kv_width() as usize;
        let mut storage = self.storage.lock().unwrap();
        for (index, store) in stores.iter().enumerate() {
            let capacity = store.resource.descriptor.shape.dimensions[0];
            config
                .check_room(index / 2, held[index / 2], capacity)
                .map_err(KernelError::from)?;
            match storage.get(&store.resource.id) {
                Some(StoredTensor::Host(tensor))
                    if tensor.shape == store.resource.descriptor.shape.dimensions => {}
                _ => {
                    return Err(failed(format!(
                        "'{}' is not an f32 KV store of the shape given",
                        store.resource.id
                    )));
                }
            }
        }
        let row_of = |tensor: &HostTensor, row: usize| {
            let width = tensor.shape[1] as usize;
            HostTensor::new(
                [1, width as u64],
                tensor.data[row * width..(row + 1) * width].to_vec(),
            )
        };
        let mut output = Vec::with_capacity(q.data.len());
        for (row, &rows_held) in held.iter().enumerate() {
            let end = (rows_held as usize + 1) * width;
            let mut keys_and_values = Vec::with_capacity(2);
            for (store, rows) in stores[2 * row..2 * row + 2].iter().zip([&k, &v]) {
                let Some(StoredTensor::Host(tensor)) = storage.get_mut(&store.resource.id) else {
                    return Err(failed(format!("'{}' was released", store.resource.id)));
                };
                tensor.data[end - width..end]
                    .copy_from_slice(&rows.data[row * width..(row + 1) * width]);
                keys_and_values.push(
                    HostTensor::new([rows_held + 1, width as u64], tensor.data[..end].to_vec())
                        .map_err(KernelError::from)?,
                );
            }
            let attended = attention_scaled(
                &row_of(&q, row).map_err(KernelError::from)?,
                &keys_and_values[0],
                &keys_and_values[1],
                config.head_count,
                config.head_dimension,
                Some(config.kv_head_count),
                config.window_size,
                true,
                config.scale,
            )
            .map_err(KernelError::from)?;
            output.extend(attended.data);
        }
        HostTensor::new(q.shape.clone(), output).map_err(KernelError::from)
    }

    fn run_invocation(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        let name = invocation.kernel.name.as_str();
        #[cfg(test)]
        let name = if name.starts_with("test.prepared/")
            && self.prepared_as_matmul.load(Ordering::Relaxed)
        {
            "matmul"
        } else {
            name
        };
        if matches!(
            name,
            "affine-layernorm"
                | "gelu-exact"
                | "slice-last"
                | "remainder-scalar"
                | "add-scalar"
                | "position-range"
                | "flatten-heads"
                | "l2-normalize"
        ) && invocation.outputs.iter().any(|output| {
            invocation
                .inputs
                .iter()
                .any(|input| input.resource.id == output.resource.id)
        }) {
            return Err(KernelError::KernelAliasingUnsupported);
        }
        let mut result = KernelResult::success(invocation.id.clone());
        let output = match name {
            "matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?
            }
            // `graph_fusion::fuse_matmul_bias`: exactly `matmul` followed
            // by the row-broadcast `add` it replaces, so a fused graph is
            // bit-identical to the unfused one.
            "matmul-bias" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let bias = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let product =
                    matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?;
                add(&product, &bias).map_err(KernelError::from)?
            }
            // `graph_fusion::fuse_matmul_residual`: the matmul, then the
            // `residual-add` it replaces (residual first, as Qwen2 builds it).
            "matmul-residual" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let residual = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let product =
                    matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?;
                residual_add(&residual, &product).map_err(KernelError::from)?
            }
            // `graph_fusion::fuse_silu_mul`: `silu`, then the `mul` it
            // replaces.
            "silu-mul" => {
                let gate = self.input_tensor(invocation, 0)?;
                let up = self.input_tensor(invocation, 1)?;
                mul(&silu(&gate), &up).map_err(KernelError::from)?
            }
            // `graph_fusion::fuse_gated_matmul`: both matmuls, then the
            // `silu-mul` they fed.
            "gated-matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let gate = self.input_tensor(invocation, 1)?;
                let up = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let gate =
                    matmul(&a, &gate, transpose_a, transpose_b).map_err(KernelError::from)?;
                let up = matmul(&a, &up, transpose_a, transpose_b).map_err(KernelError::from)?;
                mul(&silu(&gate), &up).map_err(KernelError::from)?
            }
            "geodesic-residual" => {
                let layer_index = Self::attribute_integer(&invocation.attributes, "layer_index")
                    .and_then(|index| u32::try_from(index).ok())
                    .filter(|index| *index != u32::MAX)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "layer_index".into(),
                    })?;
                crate::operator_semantics::geodesic_residual(
                    &self.input_tensor(invocation, 0)?,
                    &self.input_tensor(invocation, 1)?,
                    &self.input_tensor(invocation, 2)?,
                    &self.input_tensor(invocation, 3)?,
                    layer_index,
                )
                .map_err(KernelError::from)?
            }
            "batched-matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let groups = Self::attribute_integer(&invocation.attributes, "group_count")
                    .filter(|groups| *groups > 0)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "group_count".into(),
                    })?;
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                batched_matmul(&a, &b, groups, transpose_b).map_err(KernelError::from)?
            }
            "moe-experts" => {
                let h = self.input_tensor(invocation, 0)?;
                let logits = self.input_tensor(invocation, 1)?;
                let gate = self.input_tensor(invocation, 2)?;
                let integer = |name: &str| {
                    Self::attribute_integer(&invocation.attributes, name)
                        .filter(|value| *value > 0)
                        .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: name.into(),
                        })
                };
                let normalize =
                    Self::attribute_bool(&invocation.attributes, "normalize_top_k", false);
                let routing = MoeRouting {
                    experts: integer("experts")?,
                    top_k: integer("top_k")?,
                    normalize,
                };
                let (first, count) = moe_local_experts(&invocation.attributes, routing.experts);
                let activation = match invocation.attributes.get("activation") {
                    None => crate::operator_semantics::MoeExpertActivation::Silu,
                    Some(OperatorAttributeValue::String(name)) => {
                        crate::operator_semantics::MoeExpertActivation::from_attribute(name)
                            .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                attribute: format!("moe-experts activation '{name}'"),
                            })?
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "moe-experts activation must be a string".into(),
                        });
                    }
                };
                let ungated =
                    activation == crate::operator_semantics::MoeExpertActivation::ReluSquared;
                let up = if ungated {
                    None
                } else {
                    Some(self.input_tensor(invocation, 3)?)
                };
                let down = self.input_tensor(invocation, if ungated { 3 } else { 4 })?;
                let sigmoid = crate::operator_semantics::sigmoid_routing_from_attributes(
                    &invocation.attributes,
                    routing.top_k,
                )
                .map_err(KernelError::from)?;
                let (bias, per_expert_scale) =
                    match (ungated, sigmoid.is_some(), invocation.inputs.len()) {
                        (false, false, 5) => (None, None),
                        (false, false, 6) => (None, Some(self.input_tensor(invocation, 5)?)),
                        (false, true, 6) => (Some(self.input_tensor(invocation, 5)?), None),
                        (false, true, 7) => (
                            Some(self.input_tensor(invocation, 5)?),
                            Some(self.input_tensor(invocation, 6)?),
                        ),
                        (true, true, 5) => (Some(self.input_tensor(invocation, 4)?), None),
                        (true, true, 6) => (
                            Some(self.input_tensor(invocation, 4)?),
                            Some(self.input_tensor(invocation, 5)?),
                        ),
                        _ => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "moe-experts input count does not match routing".into(),
                            });
                        }
                    };
                let options = crate::operator_semantics::MoeExpertOptions {
                    activation,
                    per_expert_scale: per_expert_scale.as_ref(),
                };
                let output = if let (Some(sigmoid), Some(bias)) = (sigmoid, bias.as_ref()) {
                    crate::operator_semantics::moe_experts_local_sigmoid_with(
                        &h,
                        &logits,
                        [&gate, up.as_ref().unwrap_or(&gate), &down],
                        routing,
                        first,
                        count,
                        crate::operator_semantics::MoeSigmoidExpertOptions {
                            experts: options,
                            routing: sigmoid,
                            selection_bias: bias,
                        },
                    )
                } else {
                    crate::operator_semantics::moe_experts_local_with(
                        &h,
                        &logits,
                        [&gate, up.as_ref().unwrap_or(&gate), &down],
                        routing,
                        first,
                        count,
                        options,
                    )
                };
                output.map_err(KernelError::from)?
            }
            "row-scale" => {
                let x = self.input_tensor(invocation, 0)?;
                let scale = self.input_tensor(invocation, 1)?;
                row_scale(&x, &scale).map_err(KernelError::from)?
            }
            "embedding" => {
                let table = self.input_tensor(invocation, 0)?;
                let ids = self.input_tensor(invocation, 1)?;
                let rows = embedding_lookup(&table, &ids).map_err(KernelError::from)?;
                match Self::attribute_float_opt(&invocation.attributes, "scale") {
                    Some(factor) => crate::operator_semantics::scale(&rows, factor)
                        .map_err(KernelError::from)?,
                    None => rows,
                }
            }
            "rmsnorm" => {
                let input = self.input_tensor(invocation, 0)?;
                let epsilon = Self::attribute_float(&invocation.attributes, "epsilon", 1e-6);
                // Present head attributes must both be positive integers:
                // a malformed one is refused, never read as absent.
                let head = |name: &str| match invocation.attributes.get(name) {
                    None => Ok(None),
                    Some(OperatorAttributeValue::Integer(value)) if *value > 0 => {
                        Ok(Some(*value as u64))
                    }
                    Some(other) => Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!("rmsnorm {name} {other:?} must be a positive integer"),
                    }),
                };
                let heads = match (head("head_count")?, head("head_dimension")?) {
                    (Some(count), Some(dimension)) => Some((count, dimension)),
                    (None, None) => None,
                    _ => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "rmsnorm head_count and head_dimension go together".into(),
                        });
                    }
                };
                let weight = match invocation.inputs.len() {
                    1 => None,
                    _ => Some(self.input_tensor(invocation, 1)?),
                };
                if let Some(OperatorAttributeValue::Boolean(with_scale)) =
                    invocation.attributes.get("with_scale")
                    && *with_scale != weight.is_some()
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!(
                            "rmsnorm with_scale {with_scale} contradicts its {} input(s)",
                            invocation.inputs.len()
                        ),
                    });
                }
                // Zero-centered norms scale by `weight_offset + weight`.
                let weight = match invocation.attributes.get("weight_offset") {
                    None => weight,
                    Some(OperatorAttributeValue::Float(offset)) if offset.is_finite() => {
                        let Some(weight) = weight else {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "rmsnorm weight_offset needs a weight".into(),
                            });
                        };
                        Some(offset_weight(&weight, *offset as f32).map_err(KernelError::from)?)
                    }
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("rmsnorm weight_offset {other:?}"),
                        });
                    }
                };
                match (&weight, heads) {
                    // Today's form keeps its own weight shapes.
                    (Some(weight), None) => {
                        rmsnorm(&input, weight, epsilon).map_err(KernelError::from)?
                    }
                    _ => crate::operator_semantics::rmsnorm_blocks(
                        &input,
                        weight.as_ref(),
                        epsilon,
                        heads,
                    )
                    .map_err(KernelError::from)?,
                }
            }
            "rope" | "rope-by-row" => {
                let input = self.input_tensor(invocation, 0)?;
                // One position per row, each row being a session's next token.
                let row_positions = match name {
                    "rope-by-row" => {
                        let (rows, _) = input.rows_cols().map_err(KernelError::from)?;
                        let positions = self.input_tensor(invocation, 1)?;
                        Some(row_positions(&positions, rows).map_err(KernelError::from)?)
                    }
                    _ => None,
                };
                let base = Self::attribute_float(&invocation.attributes, "base", 10000.0);
                let scale = Self::attribute_float(&invocation.attributes, "scale", 1.0);
                let dimension = Self::attribute_integer(&invocation.attributes, "dimension")
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "dimension".into(),
                    })?;
                // The portable `rope` Operator's attribute schema defines an
                // optional `position_mode` string. Reference CPU only
                // implements the default sequential mode (positions advance by
                // one per row from the offset below); anything else is
                // explicitly rejected rather than silently treated as
                // sequential.
                if let Some(OperatorAttributeValue::String(mode)) =
                    invocation.attributes.get("position_mode")
                    && mode != "sequential"
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!("position_mode '{mode}' is not implemented"),
                    });
                }
                // Absolute position of the first row. Absent for prefill,
                // where the sequence starts at zero; a decode step carries the
                // number of tokens already in the cache.
                // Read raw rather than through `attribute_integer`, which maps a
                // negative value to `None`. That would make a negative offset
                // indistinguishable from an absent one and silently rotate at
                // position zero, which is the exact failure this attribute
                // exists to prevent.
                let position_offset = match invocation.attributes.get("position_offset") {
                    None => 0,
                    Some(OperatorAttributeValue::Integer(offset)) if *offset >= 0 => *offset as u64,
                    Some(OperatorAttributeValue::Integer(offset)) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("position_offset {offset} must not be negative"),
                        });
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "position_offset must be an integer".into(),
                        });
                    }
                };
                // `make-first-native-cuda-hot-path-device-resident`:
                // absent means single-block, identical to this Kernel's
                // behavior before `head_count` existed.
                let head_count =
                    Self::attribute_integer(&invocation.attributes, "head_count").unwrap_or(1);
                // `fix-rope-rotation-pairing`: absent means interleaved,
                // this Kernel's behavior before the attribute existed.
                let pairing = match invocation.attributes.get("rotation_pairing") {
                    None => RopePairing::Interleaved,
                    Some(OperatorAttributeValue::String(value)) => {
                        RopePairing::from_attribute(value).ok_or_else(|| {
                            KernelError::KernelAttributeUnsupported {
                                attribute: format!("rotation_pairing '{value}' is not implemented"),
                            }
                        })?
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "rotation_pairing must be a string".into(),
                        });
                    }
                };
                let unsupported = |attribute| KernelError::KernelAttributeUnsupported { attribute };
                let yarn = RopeYarnFrequencyScaling::from_attributes(&invocation.attributes)
                    .map_err(unsupported)?;
                let banded = match yarn {
                    Some(_) => None,
                    None => RopeBandedFrequencyScaling::from_attributes(&invocation.attributes)
                        .map_err(unsupported)?,
                };
                let frequencies = match (&yarn, &banded) {
                    (Some(yarn), _) => RopeFrequencies::Yarn(yarn),
                    (None, banded) => RopeFrequencies::from_banded(banded.as_ref()),
                };
                rope_at(
                    &input,
                    base,
                    scale,
                    dimension,
                    |row| match &row_positions {
                        Some(positions) => positions[row] as usize,
                        None => position_offset as usize + row,
                    },
                    head_count,
                    pairing,
                    frequencies,
                    Self::attribute_float_opt(&invocation.attributes, "partial_rotary_factor"),
                )
                .map_err(KernelError::from)?
            }
            "attention-by-row" => self.attention_by_row(invocation)?,
            // Qwen4-Exp's blocks (`support-qwen38-flash-next` lot 3), through
            // the shared semantics.
            name @ ("gated-residual"
            | "gated-residual-final"
            | "gated-residual-inject"
            | "repeat-features"
            | "qsa-select"
            | "ngram-embedding"
            | "ngram-ple") => {
                let outputs = &invocation.outputs;
                for (i, output) in outputs.iter().enumerate() {
                    if outputs[..i]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = crate::operator_semantics::hyper_stream_operator(
                    name,
                    &inputs,
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                if outputs.len() != computed.len()
                    || outputs.iter().zip(&computed).any(|(resource, tensor)| {
                        resource.resource.descriptor.shape.dimensions != tensor.shape
                    })
                {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    result
                        .output_readiness
                        .insert(descriptor.id.to_string(), true);
                    result.updated_resources.push(descriptor);
                }
                return Ok(result);
            }
            name @ ("mamba2-mixer" | "gated-delta-mixer") => {
                if invocation.outputs.len() != 3 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} requires exactly three outputs"),
                    });
                }
                let outputs = &invocation.outputs;
                for (i, output) in outputs.iter().enumerate() {
                    if outputs[..i]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = if name == "mamba2-mixer" {
                    let config = crate::operator_semantics::mamba2_mixer_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                    crate::operator_semantics::mamba2_mixer(&inputs, config)
                } else {
                    let config = crate::operator_semantics::gated_delta_mixer_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                    crate::operator_semantics::gated_delta_mixer(&inputs, config)
                }
                .map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    result
                        .output_readiness
                        .insert(descriptor.id.to_string(), true);
                    result.updated_resources.push(descriptor);
                }
                return Ok(result);
            }
            name @ ("mamba3-mimo"
            | "mamba3-mixer"
            | "projected-differential-attention"
            | "windowed-projected-differential-attention") => {
                if invocation.outputs.len() != 5 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} requires exactly five outputs"),
                    });
                }
                let outputs = &invocation.outputs;
                for (index, output) in outputs.iter().enumerate() {
                    if outputs[..index]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = if name == "mamba3-mimo" {
                    let config = crate::operator_semantics::mamba3_mimo_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                    crate::operator_semantics::mamba3_mimo(&inputs, config)
                } else if name == "mamba3-mixer" {
                    let config = crate::operator_semantics::mamba3_mixer_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                    crate::operator_semantics::mamba3_mixer(&inputs, config)
                } else {
                    let config = crate::operator_semantics::projected_differential_attention_from_attributes(
                        &invocation.attributes,
                    ).map_err(KernelError::from)?;
                    if name == "windowed-projected-differential-attention" {
                        crate::operator_semantics::windowed_projected_differential_attention(&inputs, config)
                    } else {
                        crate::operator_semantics::projected_differential_attention(&inputs, config)
                    }
                }
                .map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    result
                        .output_readiness
                        .insert(descriptor.id.to_string(), true);
                    result.updated_resources.push(descriptor);
                }
                return Ok(result);
            }
            "token-shift" => {
                if invocation.inputs.len() != 4 || invocation.outputs.len() != 2 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "token-shift requires four inputs and two outputs".into(),
                    });
                }
                let outputs = &invocation.outputs;
                for (index, output) in outputs.iter().enumerate() {
                    if outputs[..index]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason:
                                "token-shift outputs must be distinct from all inputs and outputs"
                                    .into(),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed =
                    crate::operator_semantics::token_shift(&inputs).map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "token-shift output descriptor does not match computed shape"
                            .into(),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    result
                        .output_readiness
                        .insert(descriptor.id.to_string(), true);
                    result.updated_resources.push(descriptor);
                }
                return Ok(result);
            }
            "affine-layernorm" => {
                if !(2..=3).contains(&invocation.inputs.len()) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "affine-layernorm expects scale and optional bias".into(),
                    });
                }
                let epsilon =
                    crate::operator_semantics::affine_layernorm_epsilon(&invocation.attributes)
                        .map_err(KernelError::from)?;
                let input = self.input_tensor(invocation, 0)?;
                let scale = self.input_tensor(invocation, 1)?;
                let bias = if invocation.inputs.len() == 3 {
                    Some(self.input_tensor(invocation, 2)?)
                } else {
                    None
                };
                crate::operator_semantics::affine_layernorm(&input, &scale, bias.as_ref(), epsilon)
                    .map_err(KernelError::from)?
            }
            "gelu-exact" => {
                crate::operator_semantics::gelu_exact(&self.input_tensor(invocation, 0)?)
                    .map_err(KernelError::from)?
            }
            "remainder-scalar" => {
                let divisor =
                    crate::operator_semantics::remainder_scalar_divisor(&invocation.attributes)
                        .map_err(KernelError::from)?;
                crate::operator_semantics::remainder_scalar(
                    &self.input_tensor(invocation, 0)?,
                    divisor,
                )
                .map_err(KernelError::from)?
            }
            "add-scalar" => {
                if invocation.inputs.len() != 1 || invocation.outputs.len() != 1 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "add-scalar expects one input and one output".into(),
                    });
                }
                let value = crate::operator_semantics::add_scalar_value(&invocation.attributes)
                    .map_err(KernelError::from)?;
                crate::operator_semantics::add_scalar(&self.input_tensor(invocation, 0)?, value)
                    .map_err(KernelError::from)?
            }
            "slice-last" => {
                let (start, width) =
                    crate::operator_semantics::slice_last_attributes(&invocation.attributes)
                        .map_err(KernelError::from)?;
                crate::operator_semantics::slice_last(
                    &self.input_tensor(invocation, 0)?,
                    start,
                    width,
                )
                .map_err(KernelError::from)?
            }
            "position-range" => {
                if invocation.inputs.len() != 1 || invocation.outputs.len() != 1 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "position-range expects one input and one output".into(),
                    });
                }
                let offset =
                    crate::operator_semantics::position_range_offset(&invocation.attributes)
                        .map_err(KernelError::from)?;
                crate::operator_semantics::position_range(
                    &self.input_tensor(invocation, 0)?,
                    offset,
                )
                .map_err(KernelError::from)?
            }
            "flatten-heads" => {
                if invocation.inputs.len() != 1 || invocation.outputs.len() != 1 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "flatten-heads expects one input and one output".into(),
                    });
                }
                crate::operator_semantics::flatten_heads(&self.input_tensor(invocation, 0)?)
                    .map_err(KernelError::from)?
            }
            "l2-normalize" => {
                if invocation.inputs.len() != 1 || invocation.outputs.len() != 1 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "l2-normalize expects one input and one output".into(),
                    });
                }
                let epsilon =
                    crate::operator_semantics::l2_normalize_epsilon(&invocation.attributes)
                        .map_err(KernelError::from)?;
                crate::operator_semantics::l2_normalize(&self.input_tensor(invocation, 0)?, epsilon)
                    .map_err(KernelError::from)?
            }
            "differential-attention" => {
                if invocation.inputs.len() != 4
                    || invocation.outputs.len() != 1
                    || invocation
                        .inputs
                        .iter()
                        .any(|input| input.resource.id == invocation.outputs[0].resource.id)
                {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "differential-attention needs four inputs and a distinct output"
                            .into(),
                    });
                }
                let config = crate::operator_semantics::differential_attention_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                let inputs = (0..4)
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                crate::operator_semantics::differential_attention(&inputs, config)
                    .map_err(KernelError::from)?
            }
            "encoder-attention" => {
                let config = crate::operator_semantics::encoder_attention_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                crate::operator_semantics::encoder_attention(
                    &self.input_tensor(invocation, 0)?,
                    &self.input_tensor(invocation, 1)?,
                    &self.input_tensor(invocation, 2)?,
                    &self.input_tensor(invocation, 3)?,
                    config,
                )
                .map_err(KernelError::from)?
            }
            "attention" => {
                if cfg!(target_arch = "wasm32") {
                    // Attention requires a Memory-Manager-backed workspace
                    // (see the `Host` workspace requirement on its
                    // advertisement); Host-class workspace allocation is not
                    // meaningful against browser linear memory, so this
                    // Kernel is explicitly unsupported there rather than
                    // silently degraded.
                    return Err(KernelError::KernelBrowserFeatureUnsupported {
                        feature: "reference-cpu-attention-workspace".into(),
                    });
                }
                let q = self.input_tensor(invocation, 0)?;
                let k = self.input_tensor(invocation, 1)?;
                let v = self.input_tensor(invocation, 2)?;
                let head_count = Self::attribute_integer(&invocation.attributes, "head_count")
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "head_count".into(),
                    })?;
                let head_dimension =
                    Self::attribute_integer(&invocation.attributes, "head_dimension").ok_or_else(
                        || KernelError::KernelAttributeUnsupported {
                            attribute: "head_dimension".into(),
                        },
                    )?;
                let kv_head_count =
                    Self::attribute_integer(&invocation.attributes, "kv_head_count");
                let window_size = Self::attribute_integer(&invocation.attributes, "window_size");
                let causal = Self::attribute_bool(&invocation.attributes, "causal", false);
                // `attention_mask_kind` is a portable Operator attribute
                // already in the shared schema. Reference CPU supports the
                // two mask kinds expressible without a dedicated mask
                // tensor input (arity is fixed at q/k/v by the shared
                // Operator schema): "causal" and "bidirectional", and
                // requires them to agree with the `causal` boolean.
                if let Some(OperatorAttributeValue::String(mask_kind)) =
                    invocation.attributes.get("attention_mask_kind")
                {
                    let expected_causal = match mask_kind.as_str() {
                        "causal" => true,
                        "bidirectional" => false,
                        other => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "attention_mask_kind '{other}' is not implemented"
                                ),
                            });
                        }
                    };
                    if expected_causal != causal {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!(
                                "attention_mask_kind '{mask_kind}' is inconsistent with causal={causal}"
                            ),
                        });
                    }
                }
                // `append-kv-history-in-place`: only the first `key_count`
                // rows of K and V are the key sequence; the rows beyond them
                // are never read.
                let (k, v) = match Self::attribute_integer(&invocation.attributes, "key_count") {
                    None => (k, v),
                    Some(key_count) => (
                        leading_rows(&k, key_count).map_err(KernelError::from)?,
                        leading_rows(&v, key_count).map_err(KernelError::from)?,
                    ),
                };
                // `chunk-latent-prefills`: K and V are latent rows, each
                // head's keys and values expanded by the fourth and fifth
                // inputs.
                let (k, v) = match invocation.attributes.get("latent_kv_width") {
                    None => (k, v),
                    Some(OperatorAttributeValue::Integer(width)) if *width > 0 => {
                        let w_k = self.input_tensor(invocation, 3)?;
                        let w_v = self.input_tensor(invocation, 4)?;
                        (
                            crate::operator_semantics::latent_keys(
                                &k,
                                &w_k,
                                *width as u64,
                                head_count,
                            )
                            .map_err(KernelError::from)?,
                            crate::operator_semantics::latent_values(&v, &w_v, *width as u64)
                                .map_err(KernelError::from)?,
                        )
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "latent_kv_width must be a positive integer".into(),
                        });
                    }
                };
                // `express-latent-attention-forms`: V rows and the output
                // may be narrower or wider than Q/K rows.
                let value_head_dimension = match invocation.attributes.get("value_head_dimension") {
                    None => head_dimension,
                    Some(OperatorAttributeValue::Integer(width)) if *width > 0 => *width as u64,
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "value_head_dimension must be a positive integer".into(),
                        });
                    }
                };
                // `cache-latent-attention-history`: V's heads may be wider
                // than the value, which is their leading values.
                let v = match invocation.attributes.get("value_head_stride") {
                    None => v,
                    Some(OperatorAttributeValue::Integer(stride)) if *stride > 0 => value_heads(
                        &v,
                        kv_head_count.unwrap_or(head_count),
                        *stride as u64,
                        value_head_dimension,
                    )
                    .map_err(KernelError::from)?,
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "value_head_stride must be a positive integer".into(),
                        });
                    }
                };
                // `support-qwen38-flash-next`: the fourth input lists the
                // key positions each query reads.
                if Self::attribute_bool(&invocation.attributes, "token_selection", false) {
                    for unsupported in [
                        "latent_kv_width",
                        "value_head_dimension",
                        "value_head_stride",
                    ] {
                        if invocation.attributes.contains_key(unsupported) {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "token_selection does not combine with {unsupported}"
                                ),
                            });
                        }
                    }
                    let selection = self.input_tensor(invocation, 3)?;
                    crate::operator_semantics::attention_over_selection(
                        &q,
                        &k,
                        &v,
                        &selection,
                        head_count,
                        head_dimension,
                        kv_head_count,
                        window_size,
                        causal,
                        Self::attribute_float_opt(&invocation.attributes, "scale"),
                    )
                    .map_err(KernelError::from)?
                } else {
                    attention_with_value_width(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        value_head_dimension,
                        kv_head_count,
                        window_size,
                        causal,
                        Self::attribute_float_opt(&invocation.attributes, "scale"),
                    )
                    .map_err(KernelError::from)?
                }
            }
            "softmax" => {
                let input = self.input_tensor(invocation, 0)?;
                softmax_rows(&input).map_err(KernelError::from)?
            }
            "silu" => silu(&self.input_tensor(invocation, 0)?),
            "gelu" => {
                // The portable `gelu` is the tanh approximation.
                match invocation.attributes.get("approximate") {
                    None => {}
                    Some(OperatorAttributeValue::String(value)) if value == "tanh" => {}
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("gelu approximate {other:?} is not implemented"),
                        });
                    }
                }
                gelu(&self.input_tensor(invocation, 0)?)
            }
            "activation" => {
                let input = self.input_tensor(invocation, 0)?;
                let kind = match invocation.attributes.get("kind") {
                    Some(OperatorAttributeValue::String(kind)) => kind.as_str(),
                    _ => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "kind".into(),
                        });
                    }
                };
                let float = |name: &str| {
                    Self::attribute_float_opt(&invocation.attributes, name).ok_or_else(|| {
                        KernelError::KernelAttributeUnsupported {
                            attribute: format!("activation kind '{kind}' needs '{name}'"),
                        }
                    })
                };
                match kind {
                    "silu" => silu(&input),
                    "gelu" => gelu(&input),
                    "sigmoid" => sigmoid(&input),
                    "relu_squared" => crate::operator_semantics::relu_squared(&input)
                        .map_err(KernelError::from)?,
                    "softcap" => crate::operator_semantics::softcap(&input, float("cap")?)
                        .map_err(KernelError::from)?,
                    "scale" => crate::operator_semantics::scale(&input, float("factor")?)
                        .map_err(KernelError::from)?,
                    other => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("activation kind '{other}' is not implemented"),
                        });
                    }
                }
            }
            "add" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                add(&a, &b).map_err(KernelError::from)?
            }
            "mul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                crate::operator_semantics::mul_broadcast(&a, &b).map_err(KernelError::from)?
            }
            "concat" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                match concat_axis(&invocation.attributes) {
                    Some(ConcatAxis::Rows) => concat(&a, &b).map_err(KernelError::from)?,
                    // `express-latent-attention-forms`: head by head.
                    Some(ConcatAxis::Heads) => {
                        let head_count =
                            Self::attribute_integer(&invocation.attributes, "head_count")
                                .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                    attribute: "head_count".into(),
                                })?;
                        let second_head_count =
                            Self::attribute_integer(&invocation.attributes, "second_head_count")
                                .unwrap_or(head_count);
                        crate::operator_semantics::concat_heads(
                            &a,
                            &b,
                            head_count,
                            second_head_count,
                        )
                        .map_err(KernelError::from)?
                    }
                    None => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "concat axis must be 'rows' or 'heads'".into(),
                        });
                    }
                }
            }
            "kv-write" => {
                let store_id = invocation
                    .inputs
                    .first()
                    .map(|input| input.resource.id.clone());
                // A compact store (`quantize-kv-history` task 1.5) persists
                // the written rows as their codec bytes and needs no f32 read;
                // the write is complete once the bytes are spliced in, so this
                // arm returns early like `split` does. The fast path applies
                // ONLY to an in-place write -- the first output must be the
                // input store itself: a missing or distinct output id falls
                // through to the path below, which leaves the compact input
                // unchanged and stores the computed full tensor under the
                // distinct output through the normal tail. The store map's
                // lock is never held across `input_tensor`: `read_tensor`
                // takes the same lock, and std Mutexes are not re-entrant.
                let compact = store_id.filter(|id| {
                    invocation
                        .outputs
                        .first()
                        .is_some_and(|output| output.resource.id == *id)
                        && self.kv_store_precision(id).is_some()
                });
                if let Some(store_id) = compact {
                    let rows = self.input_tensor(invocation, 1)?;
                    let row_offset = Self::attribute_integer(&invocation.attributes, "row_offset")
                        .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: "row_offset".into(),
                        })?;
                    let mut storage = self.storage.lock().unwrap();
                    if let Some(StoredTensor::Compact(store)) = storage.get_mut(&store_id) {
                        store.write_rows(&rows, row_offset)?;
                        drop(storage);
                        let output = invocation.outputs.first().ok_or_else(|| {
                            KernelError::KernelExecutionFailed {
                                reason: "missing output at index 0".into(),
                            }
                        })?;
                        result
                            .output_readiness
                            .insert(output.resource.id.to_string(), true);
                        result.updated_resources.push(output.resource.clone());
                        return Ok(result);
                    }
                    // The store was released between the check and the write:
                    // fall through to the path below, which reports the
                    // missing input.
                }
                let rows = self.input_tensor(invocation, 1)?;
                let row_offset = Self::attribute_integer(&invocation.attributes, "row_offset")
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "row_offset".into(),
                    })?;
                // A compact store reaches this path only through a write whose
                // output is another resource: the rows go into a copy of it,
                // so they take the values an in-place write would store, and
                // the input keeps its own.
                let compact = invocation.inputs.first().and_then(|input| {
                    let storage = self.storage.lock().unwrap();
                    storage.get(&input.resource.id)?.compact().cloned()
                });
                match compact {
                    Some(mut copy) => {
                        copy.write_rows(&rows, row_offset)?;
                        copy.read_back()
                            .ok_or_else(|| KernelError::KernelExecutionFailed {
                                reason: "the written store does not read back".into(),
                            })?
                    }
                    None => {
                        let store = self.input_tensor(invocation, 0)?;
                        kv_write(&store, &rows, row_offset).map_err(KernelError::from)?
                    }
                }
            }
            "residual-add" => {
                let input = self.input_tensor(invocation, 0)?;
                let residual = self.input_tensor(invocation, 1)?;
                residual_add(&input, &residual).map_err(KernelError::from)?
            }
            "dtype-conversion" => {
                let input = self.input_tensor(invocation, 0)?;
                dtype_conversion(&input, ComputeDType::Float32, ComputeDType::Float32)
                    .map_err(KernelError::from)?
            }
            "layout-conversion" => {
                let input = self.input_tensor(invocation, 0)?;
                layout_conversion(
                    &input,
                    TensorLayoutKind::Contiguous,
                    TensorLayoutKind::Contiguous,
                )
                .map_err(KernelError::from)?
            }
            // Genuinely multi-output (task 5.4/5.5): returns early, storing
            // both outputs itself, rather than falling into the shared
            // single-output tail below (`store_output(invocation, 0, ..)`)
            // every other arm relies on.
            "split" => {
                let input = self.input_tensor(invocation, 0)?;
                let head_count = match invocation.attributes.get("head_count") {
                    None => 1,
                    Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("split head_count {other:?}"),
                        });
                    }
                };
                let (left, right) =
                    split_heads_in_half(&input, head_count).map_err(KernelError::from)?;
                let left_descriptor = self.store_output(invocation, 0, left)?;
                let right_descriptor = self.store_output(invocation, 1, right)?;
                result
                    .output_readiness
                    .insert(left_descriptor.id.to_string(), true);
                result
                    .output_readiness
                    .insert(right_descriptor.id.to_string(), true);
                result.updated_resources.push(left_descriptor);
                result.updated_resources.push(right_descriptor);
                return Ok(result);
            }
            "quantize" | "dequantize" => return Err(dequantize_placeholder().into()),
            other => {
                return Err(KernelError::KernelNotFound {
                    kernel: other.into(),
                });
            }
        };
        if matches!(
            name,
            "affine-layernorm"
                | "gelu-exact"
                | "slice-last"
                | "remainder-scalar"
                | "add-scalar"
                | "position-range"
                | "flatten-heads"
                | "l2-normalize"
                | "differential-attention"
        ) && invocation
            .outputs
            .first()
            .is_none_or(|resource| resource.resource.descriptor.shape.dimensions != output.shape)
        {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!("{name} output descriptor does not match computed shape"),
            });
        }
        let descriptor = self.store_output(invocation, 0, output)?;
        result
            .output_readiness
            .insert(descriptor.id.to_string(), true);
        result.updated_resources.push(descriptor);
        Ok(result)
    }
}

impl ProviderExecutionApi for ReferenceCpuExecutor {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = ProviderExecutionHandle::new(
            request.operation,
            request.plan.id.clone(),
            request.provider.clone(),
            request.device.clone(),
        );
        self.submitted
            .lock()
            .unwrap()
            .insert(handle.id.clone(), request);
        Ok(handle)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        if !self.submitted.lock().unwrap().contains_key(&handle.id) {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Observe,
                handle.provider.clone(),
                handle.device.clone(),
                "no submission is associated with this handle: it was never submitted, \
                 or has already been completed and released",
            ));
        }
        Ok(ProviderExecutionStatus::new(
            handle.clone(),
            SchedulingState::Completed,
        ))
    }

    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        Ok(ProviderCancellationOutcome::Unsupported)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        // Single consumption: a handle's submission is removed the first
        // time it is completed, so a second `complete()` call on the same
        // handle -- or a handle that was never `submit()`-ted -- is
        // rejected rather than silently echoed back as evidence of work
        // that never causally happened.
        self.submitted
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no submission is associated with this handle: it was never \
                     submitted, or has already been completed once",
                )
            })?;
        Ok(ProviderExecutionResult::completed(
            handle.clone(),
            Vec::new(),
        ))
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.submitted.lock().unwrap().remove(&handle.id);
        Ok(())
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        Ok(self.submit_kernel_invocation(advertisement, operator, invocation, memory))
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.complete_kernel_invocation(handle)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        // In-memory `Mutex<BTreeMap>` storage: genuinely infallible in
        // practice, unlike a real device Provider's write, but still
        // returns the trait's `Result` shape rather than a bare `()`.
        ReferenceCpuExecutor::write_tensor(self, id, tensor);
        Ok(())
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        ReferenceCpuExecutor::read_tensor(self, id)
    }

    /// Four bytes a value: every weight is kept as `f32`. A compact KV store
    /// is not a weight.
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        let storage = self.storage.lock().unwrap();
        let StoredTensor::Host(tensor) = storage.get(id)? else {
            return None;
        };
        Some(std::mem::size_of_val(tensor.data.as_slice()) as u64)
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::release_tensor(self, id))
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::release_admitted_tensor(
            self, memory, id,
        ))
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        ReferenceCpuExecutor::write_tensor_admitted(self, memory, resource_id, tensor, class, owner)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        ReferenceCpuExecutor::read_tensor_value(self, id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        ReferenceCpuExecutor::resident_shape(self, id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        ReferenceCpuExecutor::write_tensor_value(self, id, value)
    }

    fn supports_host_tensor_weight_streaming(&self) -> bool {
        // Reference CPU genuinely implements the path: write_tensor_value
        // stores the Host tensor in its opaque storage, read_tensor_value
        // reads it back and release_tensor drops it.
        true
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        ReferenceCpuExecutor::write_tensor_value_admitted(
            self,
            memory,
            resource_id,
            value,
            class,
            owner,
        )
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        ReferenceCpuExecutor::copy_tensor_admitted(self, memory, from, to, class, owner)
    }

    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::write_zeroed_kv_store(
            self,
            id,
            shape,
            precision,
            head_dimension,
        ))
    }

    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::write_zeroed_kv_store_with_exact_head(
            self,
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        ))
    }

    /// The buffers a store holds: the layout formula, plus the offsets a
    /// TurboQuant one keeps for each of its columns.
    fn kv_store_stored_bytes(
        &self,
        precision: KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        let layout =
            precision.stored_bytes_with_head(capacity, width, head_dimension, exact_rows)?;
        let offsets = if precision.is_turboquant() {
            width.checked_mul(std::mem::size_of::<f32>() as u64)?
        } else {
            0
        };
        layout.checked_add(offsets)
    }

    fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        ReferenceCpuExecutor::allocate_workspace(self, memory, size_bytes)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        ReferenceCpuExecutor::observations(self)
    }
}

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

/// The Reference CPU Provider itself: correctness baseline for portable
/// Operator semantics, enabled explicitly by policy (development, test,
/// conformance, local-runtime, fallback-policy).
pub struct ReferenceCpuProvider {
    metadata: ProviderMetadata,
    device: Arc<DeviceDescriptor>,
    executor: Arc<ReferenceCpuExecutor>,
    features: ReferenceCpuFeatureFlags,
    pressure: Mutex<ProviderPressureLevel>,
}

impl ReferenceCpuProvider {
    pub fn new() -> Self {
        Self::with_features(ReferenceCpuFeatureFlags::baseline())
    }

    pub fn with_features(features: ReferenceCpuFeatureFlags) -> Self {
        Self {
            metadata: reference_cpu_provider_metadata(),
            device: Arc::new(reference_cpu_device()),
            executor: Arc::new(ReferenceCpuExecutor::new()),
            features,
            pressure: Mutex::new(ProviderPressureLevel::Low),
        }
    }

    pub fn features(&self) -> ReferenceCpuFeatureFlags {
        self.features
    }

    pub fn executor(&self) -> Arc<ReferenceCpuExecutor> {
        self.executor.clone()
    }

    /// Reports this Provider's current pressure. Reference CPU has no
    /// automatic load model of its own (it executes synchronously with no
    /// queue), so pressure is reported explicitly by whoever observes real
    /// load (e.g. the Runtime, from concurrent invocation counts) rather
    /// than silently defaulting to `Low` regardless of actual usage.
    pub fn report_pressure(&self, level: ProviderPressureLevel) {
        *self.pressure.lock().unwrap() = level;
    }
}

impl Default for ReferenceCpuProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for ReferenceCpuProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        // Device registration is performed by the Runtime/ProviderLoader via
        // `devices()`; registering here too would double-register them.
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        ProviderHealth::Available
    }

    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        let mut snapshot = ProviderStatusSnapshot::from_health_report(self.health_report());
        snapshot.pressure = *self.pressure.lock().unwrap();
        snapshot
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        vec![self.device.clone()]
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        let mut advertisements = reference_cpu_kernel_advertisements();
        if !self.features.attention {
            advertisements.retain(|advertisement| advertisement.id.name != "attention");
        }
        if !self.features.rope {
            advertisements.retain(|advertisement| advertisement.id.name != "rope");
        }
        advertisements
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        // No Runtime-wide provider/device registration observability channel
        // exists yet for any Provider (see `design.md`), so these are
        // recorded on this Provider's own executor, inspectable by tests and
        // by any caller holding the executor handle.
        self.executor.observe(
            KernelObservation::new(KernelObservationKind::ProviderRegistered)
                .with_redacted_metadata("provider", REFERENCE_CPU_PROVIDER_NAME),
        );
        self.executor.observe(
            KernelObservation::new(KernelObservationKind::DeviceDetected)
                .with_redacted_metadata("device", REFERENCE_CPU_DEVICE_ID),
        );
        Ok(())
    }

    fn shutdown(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.executor.clone())
    }
}

#[cfg(test)]
mod tests;
