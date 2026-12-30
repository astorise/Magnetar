//! Portable Operator contract.
//!
//! Operators describe inference semantics. They are intentionally separate from
//! Provider kernels: Providers may advertise and execute compatible operators,
//! but operator identity, attributes, tensor contracts, and validation stay
//! Runtime-owned and platform-neutral.

use crate::{
    CapabilityVersion, ComputeDType, DTypeDescriptor, LayoutDescriptor, ResourceAffinity,
    TensorDescriptor, TensorMutabilityKind,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
};

pub const OPERATOR_CATALOG_VERSION: CapabilityVersion = CapabilityVersion::new(1, 0, 0);

/// Optional on every Operator (`enforce-local-multigpu-and-expert-placement`
/// tensor parallelism): how the Model Component declares the node may be
/// split across Devices. `column`: a matmul whose output features may be
/// split; `row`: a matmul whose input features are split, each Device
/// producing a partial sum; `heads`: a node operating per attention head;
/// `local`: an elementwise node applied to each Device's share;
/// `experts`: a `moe-experts` node whose experts may be split, whole, each
/// Device producing a partial sum over the experts it holds. A Provider
/// that does not split ignores it.
pub const TENSOR_PARALLEL_ATTRIBUTE: &str = "tensor_parallel";

/// The values [`TENSOR_PARALLEL_ATTRIBUTE`] takes.
pub const TENSOR_PARALLEL_KINDS: [&str; 5] = ["column", "row", "heads", "local", "experts"];
pub const OPERATOR_NAMESPACE: &str = "magnetar:operator";

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OperatorFamily {
    Tensor,
    LinearAlgebra,
    Normalization,
    PositionEncoding,
    Attention,
    Activation,
    Quantization,
    Layout,
    SamplingSupport,
    Control,
}

impl OperatorFamily {
    pub const ALL: [Self; 10] = [
        Self::Tensor,
        Self::LinearAlgebra,
        Self::Normalization,
        Self::PositionEncoding,
        Self::Attention,
        Self::Activation,
        Self::Quantization,
        Self::Layout,
        Self::SamplingSupport,
        Self::Control,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::LinearAlgebra => "linear-algebra",
            Self::Normalization => "normalization",
            Self::PositionEncoding => "position-encoding",
            Self::Attention => "attention",
            Self::Activation => "activation",
            Self::Quantization => "quantization",
            Self::Layout => "layout",
            Self::SamplingSupport => "sampling-support",
            Self::Control => "control",
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OperatorId {
    namespace: String,
    name: String,
    version: u32,
    family: OperatorFamily,
}

impl OperatorId {
    pub fn new(
        namespace: impl Into<String>,
        name: impl Into<String>,
        version: u32,
        family: OperatorFamily,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            name: name.into(),
            version,
            family,
        }
    }

    pub fn magnetar(name: impl Into<String>, version: u32, family: OperatorFamily) -> Self {
        Self::new(OPERATOR_NAMESPACE, name, version, family)
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub const fn family(&self) -> OperatorFamily {
        self.family
    }
}

impl fmt::Display for OperatorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}@{}", self.namespace, self.name, self.version)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorRole {
    Input,
    Output,
    Storage,
    Compute,
    Accumulation,
    Index,
    Mask,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorLayoutKind {
    Contiguous,
    Strided,
    Blocked,
    Paged,
    ProviderOpaque,
    QuantizedPacked,
    AttentionSpecific,
    BrowserCompatible,
}

impl TensorLayoutKind {
    pub const fn component_visible(self) -> bool {
        !matches!(self, Self::ProviderOpaque)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorDTypeContract {
    pub role: TensorRole,
    pub supported: BTreeSet<ComputeDType>,
}

impl OperatorDTypeContract {
    pub fn new(role: TensorRole, supported: impl IntoIterator<Item = ComputeDType>) -> Self {
        Self {
            role,
            supported: supported.into_iter().collect(),
        }
    }

    pub fn accepts(&self, dtype: ComputeDType) -> bool {
        self.supported.is_empty() || self.supported.contains(&dtype)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorLayoutContract {
    pub supported: BTreeSet<TensorLayoutKind>,
    pub explicit_conversion_required: bool,
}

impl OperatorLayoutContract {
    pub fn new(supported: impl IntoIterator<Item = TensorLayoutKind>) -> Self {
        Self {
            supported: supported.into_iter().collect(),
            explicit_conversion_required: true,
        }
    }

    pub fn accepts(&self, layout: TensorLayoutKind) -> bool {
        self.supported.is_empty() || self.supported.contains(&layout)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShapeRule {
    Any,
    SameRank,
    SameShape,
    /// One bounded nonempty tensor, normalized across its last dimension.
    L2Normalize,
    /// Every tensor has the first input's shape, except that the second
    /// input may instead have shape `[1]`: one value broadcast to every
    /// element (`extend-portable-operator-attributes`).
    SameShapeOrScalar,
    /// Two equally shaped nonempty vectors/row batches, followed by two
    /// scalar parameters; the output has the first input's shape.
    GeodesicResidual,
    /// One Mamba-2 mixer and its fixed-size convolution and SSM states.
    Mamba2Mixer,
    /// Gated-delta mixer with explicit convolution and recurrent states.
    GatedDeltaMixer,
    /// Mamba-3 recurrence or projected mixer with four explicit states.
    Mamba3Mimo,
    Mamba3Mixer,
    Matmul,
    RmsNorm,
    RowBroadcastAdd,
    RowConcat,
    /// The last dimension into two halves; with `head_count`, each head's
    /// block of it splits in half.
    Split,
    Rank(u64),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OperatorMemoryBehavior {
    pub reads_input: bool,
    pub writes_output: bool,
    pub mutates_input: bool,
    pub aliases_output: bool,
    pub requires_workspace: bool,
    pub supports_in_place: bool,
    pub requires_host_visible: bool,
    pub requires_device_resident: bool,
    pub requires_pinned_memory: bool,
    pub supports_streaming_output: bool,
    pub supports_paged_kv_cache: bool,
}

impl OperatorMemoryBehavior {
    pub const fn pure() -> Self {
        Self {
            reads_input: true,
            writes_output: true,
            mutates_input: false,
            aliases_output: false,
            requires_workspace: false,
            supports_in_place: false,
            requires_host_visible: false,
            requires_device_resident: false,
            requires_pinned_memory: false,
            supports_streaming_output: false,
            supports_paged_kv_cache: false,
        }
    }

    pub const fn with_workspace(mut self) -> Self {
        self.requires_workspace = true;
        self
    }

    pub const fn with_paged_kv_cache(mut self) -> Self {
        self.supports_paged_kv_cache = true;
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorDeterminism {
    pub deterministic: bool,
    pub influenced_by_dtype: bool,
    pub influenced_by_provider: bool,
    pub influenced_by_device: bool,
    pub influenced_by_kernel: bool,
    pub influenced_by_reduction: bool,
    pub influenced_by_layout: bool,
}

impl Default for OperatorDeterminism {
    fn default() -> Self {
        Self {
            deterministic: true,
            influenced_by_dtype: true,
            influenced_by_provider: true,
            influenced_by_device: true,
            influenced_by_kernel: true,
            influenced_by_reduction: false,
            influenced_by_layout: true,
        }
    }
}

/// Kernel feature a `rope` Kernel advertises when it honours the banded
/// frequency-scaling attributes ([`RopeBandedFrequencyScaling`]). The Runtime sends
/// those attributes only to a Provider whose every active `rope` Kernel
/// advertises it, and otherwise refuses the model: a Kernel that ignored them
/// would rotate with unscaled frequencies and silently degrade every token.
pub const ROPE_BANDED_FREQUENCY_SCALING_FEATURE: &str = "banded-frequency-scaling";

/// Kernel feature an `attention` Kernel advertises when it honours the
/// `scale` attribute (the factor on `QK^T`, replacing `1/sqrt(head_dimension)`).
/// The Runtime sends `scale` only to a Provider whose every active
/// `attention` Kernel advertises it: a Kernel that ignored it would compute
/// every score with the wrong temperature.
pub const ATTENTION_SCALE_FEATURE: &str = "attention-scale";

/// Kernel feature an `embedding` Kernel advertises when it honours `scale`.
pub const EMBEDDING_SCALE_FEATURE: &str = "embedding-scale";

/// Kernel feature an `rmsnorm` Kernel advertises when it honours
/// `head_count` and `head_dimension` (per-head normalization with a
/// `[head_dimension]` weight).
pub const RMSNORM_PER_HEAD_FEATURE: &str = "rmsnorm-per-head";

/// Kernel feature an `rmsnorm` Kernel advertises when it accepts a single
/// input (no weight, scale 1).
pub const RMSNORM_WITHOUT_WEIGHT_FEATURE: &str = "rmsnorm-without-weight";

/// Kernel feature an `rmsnorm` Kernel advertises when it honours
/// `weight_offset`: the normalized row is multiplied by `offset + weight`
/// (Qwen3.5's zero-centered norms, `support-qwen38-flash-next`).
pub const RMSNORM_WEIGHT_OFFSET_FEATURE: &str = "rmsnorm-weight-offset";

/// Kernel feature a `split` Kernel advertises when it honours `head_count`:
/// each of the `head_count` equal blocks of a row is split in half, the
/// first halves forming the first output and the second halves the second
/// (Qwen3.5's per-head query and gate, `support-qwen38-flash-next`).
pub const SPLIT_PER_HEAD_FEATURE: &str = "split-per-head";

/// Kernel feature a `rope` Kernel advertises when it honours
/// `partial_rotary_factor`.
pub const ROPE_PARTIAL_ROTARY_FEATURE: &str = "partial-rotary";

/// Kernel feature a `moe-experts` Kernel advertises when it honours
/// `activation`.
pub const MOE_EXPERTS_ACTIVATION_FEATURE: &str = "moe-experts-activation";

/// Kernel feature a `moe-experts` Kernel advertises when it accepts the
/// sixth input, `per_expert_scale`.
pub const MOE_PER_EXPERT_SCALE_FEATURE: &str = "per-expert-scale";

/// Kernel support for selection-biased sigmoid routing, optional grouping,
/// selected-score normalization and routed scaling.
pub const MOE_SIGMOID_ROUTING_FEATURE: &str = "sigmoid-expert-routing";

/// Ungated `relu(x)²` expert networks with compact two-weight operands.
pub const MOE_RELU_SQUARED_FEATURE: &str = "moe-relu-squared";

/// Elementwise `activation(kind = "relu_squared")`.
pub const ACTIVATION_RELU_SQUARED_FEATURE: &str = "activation-relu-squared";

/// Kernel feature an `attention` Kernel advertises when it honours
/// `value_head_dimension`: V rows and the output are that wide per head
/// while Q and K rows stay `head_dimension` wide (multi-head latent
/// attention, `express-latent-attention-forms`).
pub const ATTENTION_VALUE_HEAD_DIMENSION_FEATURE: &str = "attention-value-head-dimension";

/// Kernel feature an `attention` Kernel advertises when it honours
/// `value_head_stride`: V rows hold `kv_head_count` heads of that many
/// values, each head's value being its leading `value_head_dimension`
/// values, so V may be the key history itself
/// (`cache-latent-attention-history`).
pub const ATTENTION_VALUE_HEAD_STRIDE_FEATURE: &str = "attention-value-head-stride";

/// Kernel feature an `attention` Kernel advertises when it honours
/// `latent_kv_width`: K and V are latent rows `[c | k_rope]` and two more
/// inputs give each head's key `[c W_k_h | k_rope]` and value `c W_v_h`
/// (`chunk-latent-prefills`).
pub const ATTENTION_LATENT_KV_FEATURE: &str = "attention-latent-kv";

/// Kernel feature an `attention` Kernel advertises when it honours
/// `token_selection`: a fourth input lists, for each query row, the
/// ascending key positions the query may read (`-1` pads a row), and the
/// query reads no other key (`support-qwen38-flash-next`: the token
/// selection of `qsa-select`).
pub const ATTENTION_TOKEN_SELECTION_FEATURE: &str = "attention-token-selection";

/// Kernel feature an `ngram-embedding` Kernel advertises when it honours
/// `gathered_rows`: its third input holds the table rows the step reads,
/// `[tokens * heads, head_dim]` in (token, head) order, instead of the whole
/// table, and the Kernel does no lookup (`support-qwen38-flash-next`: the
/// n-gram table is read by row and never admitted, design D8).
pub const NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE: &str = "ngram-embedding-gathered-rows";

/// Kernel feature a `gated-delta-mixer` Kernel advertises when it honours
/// `output_gate_type = "sigmoid"`: the gated normalization multiplies by
/// `sigmoid(z)` instead of `silu(z)` (Qwen4-Exp's linear-attention layers,
/// `support-qwen38-flash-next`). A Kernel that ignored it would scale
/// every mixer output by the wrong gate.
pub const GATED_DELTA_SIGMOID_GATE_FEATURE: &str = "gated-delta-sigmoid-output-gate";

/// Kernel feature a `gated-delta-mixer` Kernel advertises when it honours
/// `value_head_order = "tiled"`: value head `v` reads key head `v %
/// key_heads` instead of `v / (value_heads / key_heads)`. llama.cpp's
/// converter writes every per-head tensor of the Qwen3.5 family in that order
/// (`support-qwen38-flash-next`, the ISTA-DASLab export). A Kernel that
/// ignored it would pair every value head with the wrong key head.
pub const GATED_DELTA_TILED_VALUE_HEADS_FEATURE: &str = "gated-delta-tiled-value-heads";

/// Kernel feature a `concat` Kernel advertises when it honours `axis =
/// "heads"`: the inputs joined head by head instead of row after row.
pub const CONCAT_HEADS_FEATURE: &str = "concat-heads";

/// Kernel feature a `rope` Kernel advertises when it honours YaRN frequency
/// scaling ([`RopeYarnFrequencyScaling`]).
pub const ROPE_YARN_FREQUENCY_SCALING_FEATURE: &str = "yarn-frequency-scaling";

/// The `kv-write` Kernel feature a Provider advertises when it creates and
/// writes TurboQuant KV stores (`turboquant-kv-history`).
pub const KV_WRITE_TURBOQUANT_FEATURE: &str = "turboquant-kv-store";

/// The `attention` Kernel feature a Provider advertises when its attention
/// reads K and V from TurboQuant KV stores (`turboquant-kv-history`).
pub const ATTENTION_TURBOQUANT_KV_FEATURE: &str = "turboquant-kv-read";

/// The `kv-write` Kernel feature a Provider advertises when it creates
/// TurboQuant KV stores whose first rows stay exact
/// (`keep-turboquant-kv-head-exact`).
pub const KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE: &str = "turboquant-kv-exact-head";

/// The `kv-write` Kernel feature a Provider advertises when it creates and
/// writes `bf16` KV stores (`quantize-kv-history`).
pub const KV_WRITE_BF16_FEATURE: &str = "kv-store-bf16";
/// The `kv-write` feature for `q8_0` KV stores (`quantize-kv-history`).
pub const KV_WRITE_Q8_0_FEATURE: &str = "kv-store-q8_0";
/// The `kv-write` feature for `q4_0` KV stores (`quantize-kv-history`).
pub const KV_WRITE_Q4_0_FEATURE: &str = "kv-store-q4_0";
/// The `kv-write` feature for `q2_0` KV stores (`quantize-kv-history`).
pub const KV_WRITE_Q2_0_FEATURE: &str = "kv-store-q2_0";

/// The `attention` Kernel feature a Provider advertises when its attention
/// reads K and V from `bf16` KV stores (`quantize-kv-history`).
pub const ATTENTION_BF16_KV_FEATURE: &str = "kv-read-bf16";
/// The `attention` feature for reading `q8_0` KV stores.
pub const ATTENTION_Q8_0_KV_FEATURE: &str = "kv-read-q8_0";
/// The `attention` feature for reading `q4_0` KV stores.
pub const ATTENTION_Q4_0_KV_FEATURE: &str = "kv-read-q4_0";
/// The `attention` feature for reading `q2_0` KV stores.
pub const ATTENTION_Q2_0_KV_FEATURE: &str = "kv-read-q2_0";

/// The most rows one `attention-by-row` invocation serves: each brings the two
/// stores of its own session as inputs.
pub const ATTENTION_BY_ROW_MAX_ROWS: usize = 16;

/// The inputs of `attention-by-row` before the stores: Q, K, V and the rows
/// each session already holds.
pub const ATTENTION_BY_ROW_LEADING_INPUTS: usize = 4;

/// The Kernel features an `operator` node with these `attributes` and
/// `input_count` inputs needs beyond the Operator's baseline form: the
/// optional attributes and operand forms a Kernel could otherwise ignore
/// and compute something else. A Runtime sends such a node only to a
/// Provider whose every active Kernel for that Operator advertises each of
/// them. Attributes whose absence or default value keeps the baseline
/// behaviour need nothing.
pub fn required_kernel_features(
    operator: &str,
    attributes: &BTreeMap<String, OperatorAttributeValue>,
    input_count: usize,
) -> Vec<&'static str> {
    let present = |name: &str| attributes.contains_key(name);
    let mut features = Vec::new();
    match operator {
        "attention" => {
            if present("scale") {
                features.push(ATTENTION_SCALE_FEATURE);
            }
            if present("value_head_dimension") {
                features.push(ATTENTION_VALUE_HEAD_DIMENSION_FEATURE);
            }
            if present("value_head_stride") {
                features.push(ATTENTION_VALUE_HEAD_STRIDE_FEATURE);
            }
            // With `token_selection` the fourth input is the selection,
            // not a latent weight.
            if present("token_selection") {
                features.push(ATTENTION_TOKEN_SELECTION_FEATURE);
            }
            if present("latent_kv_width") || (input_count > 3 && !present("token_selection")) {
                features.push(ATTENTION_LATENT_KV_FEATURE);
            }
        }
        "gated-delta-mixer" => {
            if matches!(
                attributes.get("output_gate_type"),
                Some(OperatorAttributeValue::String(kind)) if kind != "silu"
            ) {
                features.push(GATED_DELTA_SIGMOID_GATE_FEATURE);
            }
            if matches!(
                attributes.get("value_head_order"),
                Some(OperatorAttributeValue::String(order)) if order != "grouped"
            ) {
                features.push(GATED_DELTA_TILED_VALUE_HEADS_FEATURE);
            }
        }
        "ngram-embedding" => {
            if matches!(
                attributes.get("gathered_rows"),
                Some(OperatorAttributeValue::Boolean(true))
            ) {
                features.push(NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE);
            }
        }
        "concat" => {
            if concat_axis(attributes) == Some(ConcatAxis::Heads) {
                features.push(CONCAT_HEADS_FEATURE);
            }
        }
        "embedding" if present("scale") => features.push(EMBEDDING_SCALE_FEATURE),
        "split" => {
            if !matches!(
                attributes.get("head_count"),
                None | Some(OperatorAttributeValue::Integer(1))
            ) {
                features.push(SPLIT_PER_HEAD_FEATURE);
            }
        }
        "activation" => {
            if matches!(attributes.get("kind"), Some(OperatorAttributeValue::String(kind)) if kind == "relu_squared")
            {
                features.push(ACTIVATION_RELU_SQUARED_FEATURE);
            }
        }
        "rmsnorm" => {
            if present("head_count") || present("head_dimension") {
                features.push(RMSNORM_PER_HEAD_FEATURE);
            }
            if attributes.get("weight_offset").is_some_and(
                |value| !matches!(value, OperatorAttributeValue::Float(offset) if *offset == 0.0),
            ) {
                features.push(RMSNORM_WEIGHT_OFFSET_FEATURE);
            }
            if input_count < 2
                || matches!(
                    attributes.get("with_scale"),
                    Some(OperatorAttributeValue::Boolean(false))
                )
            {
                features.push(RMSNORM_WITHOUT_WEIGHT_FEATURE);
            }
        }
        "rope" | "rope-by-row" => {
            let full_rotation = match attributes.get("partial_rotary_factor") {
                None => true,
                Some(OperatorAttributeValue::Float(factor)) => *factor == 1.0,
                Some(_) => false,
            };
            if !full_rotation {
                features.push(ROPE_PARTIAL_ROTARY_FEATURE);
            }
            if matches!(
                attributes.get("frequency_scaling"),
                Some(OperatorAttributeValue::String(value))
                    if value == RopeYarnFrequencyScaling::ATTRIBUTE_VALUE
            ) {
                features.push(ROPE_YARN_FREQUENCY_SCALING_FEATURE);
            }
            // The Runtime checks this one itself where it dispatches `rope`.
            if operator == "rope-by-row"
                && matches!(
                    attributes.get("frequency_scaling"),
                    Some(OperatorAttributeValue::String(value))
                        if value == RopeBandedFrequencyScaling::ATTRIBUTE_VALUE
                )
            {
                features.push(ROPE_BANDED_FREQUENCY_SCALING_FEATURE);
            }
        }
        "moe-experts" => {
            let silu = match attributes.get("activation") {
                None => true,
                Some(OperatorAttributeValue::String(name)) => name == "silu",
                Some(_) => false,
            };
            if !silu {
                features.push(MOE_EXPERTS_ACTIVATION_FEATURE);
            }
            let relu_squared = matches!(
                attributes.get("activation"),
                Some(OperatorAttributeValue::String(name)) if name == "relu_squared"
            );
            if relu_squared {
                features.push(MOE_RELU_SQUARED_FEATURE);
            }
            // Any routing attribute requires the feature, even malformed or
            // partial declarations: an older Kernel must never silently
            // execute such a node with its baseline softmax routing.
            let sigmoid_form = [
                "routing_scoring",
                "routing_normalization",
                "routing_scale",
                "routing_group_count",
                "routing_group_selected",
            ]
            .iter()
            .any(|name| present(name));
            if sigmoid_form {
                features.push(MOE_SIGMOID_ROUTING_FEATURE);
            }
            let base_inputs = if sigmoid_form && relu_squared {
                5
            } else if sigmoid_form {
                6
            } else {
                5
            };
            if input_count > base_inputs {
                features.push(MOE_PER_EXPERT_SCALE_FEATURE);
            }
        }
        _ => {}
    }
    features
}

/// Wavelength-banded RoPE frequency scaling: a model-family-neutral scheme
/// (a source format may name it after the family that introduced it, e.g.
/// a Hugging Face `rope_type`; the loader maps that name onto this one).
/// Unlike linear position scaling it rescales each pair's
/// inverse frequency by its wavelength: short wavelengths (high frequencies)
/// are kept, wavelengths longer than `original_context_length /
/// low_freq_factor` are divided by `factor`, and the band in between is
/// interpolated smoothly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeBandedFrequencyScaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_context_length: u64,
}

impl RopeBandedFrequencyScaling {
    /// The `frequency_scaling` attribute value naming this scheme.
    pub const ATTRIBUTE_VALUE: &'static str = "banded";

    pub fn validate(&self) -> Result<(), String> {
        let positive = |name: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(format!("banded RoPE {name} must be finite and positive"))
            }
        };
        positive("factor", self.factor)?;
        positive("low_freq_factor", self.low_freq_factor)?;
        positive("high_freq_factor", self.high_freq_factor)?;
        if self.high_freq_factor <= self.low_freq_factor {
            return Err("banded RoPE high_freq_factor must exceed low_freq_factor".into());
        }
        if self.original_context_length == 0 {
            return Err("banded RoPE original_max_position_embeddings must be positive".into());
        }
        Ok(())
    }

    /// The scaled inverse frequency of one rotated pair, in `f32` exactly as
    /// every Kernel computes it so Providers agree bit for bit on the
    /// frequency table.
    pub fn scale_frequency(&self, frequency: f32) -> f32 {
        let factor = self.factor as f32;
        let low = self.low_freq_factor as f32;
        let high = self.high_freq_factor as f32;
        let original = self.original_context_length as f32;
        let wavelength = std::f32::consts::TAU / frequency;
        if wavelength < original / high {
            frequency
        } else if wavelength > original / low {
            frequency / factor
        } else {
            let smooth = (original / wavelength - low) / (high - low);
            (1.0 - smooth) * frequency / factor + smooth * frequency
        }
    }

    /// Writes this scaling as `rope` attributes.
    pub fn insert_attributes(&self, attributes: &mut BTreeMap<String, OperatorAttributeValue>) {
        attributes.insert(
            "frequency_scaling".into(),
            OperatorAttributeValue::String(Self::ATTRIBUTE_VALUE.into()),
        );
        attributes.insert(
            "frequency_scaling_factor".into(),
            OperatorAttributeValue::Float(self.factor),
        );
        attributes.insert(
            "low_frequency_factor".into(),
            OperatorAttributeValue::Float(self.low_freq_factor),
        );
        attributes.insert(
            "high_frequency_factor".into(),
            OperatorAttributeValue::Float(self.high_freq_factor),
        );
        attributes.insert(
            "original_context_length".into(),
            OperatorAttributeValue::Integer(self.original_context_length as i64),
        );
    }

    /// Reads the scaling a `rope` invocation carries: `None` when it has no
    /// `frequency_scaling` attribute, an error for an unknown scheme or a
    /// missing or invalid parameter (never a silent fallback to unscaled
    /// frequencies).
    pub fn from_attributes(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<Option<Self>, String> {
        match attributes.get("frequency_scaling") {
            None => return Ok(None),
            Some(OperatorAttributeValue::String(value)) if value == Self::ATTRIBUTE_VALUE => {}
            Some(OperatorAttributeValue::String(value)) => {
                return Err(format!("frequency_scaling '{value}' is not implemented"));
            }
            Some(_) => return Err("frequency_scaling must be a string".into()),
        }
        let float = |name: &str| match attributes.get(name) {
            Some(OperatorAttributeValue::Float(value)) => Ok(*value),
            _ => Err(format!(
                "banded frequency scaling requires a float '{name}'"
            )),
        };
        let original_context_length = match attributes.get("original_context_length") {
            Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
            _ => {
                return Err(
                    "banded frequency scaling requires a positive integer 'original_context_length'"
                        .into(),
                );
            }
        };
        let scaling = Self {
            factor: float("frequency_scaling_factor")?,
            low_freq_factor: float("low_frequency_factor")?,
            high_freq_factor: float("high_frequency_factor")?,
            original_context_length,
        };
        scaling.validate()?;
        Ok(Some(scaling))
    }
}

/// YaRN RoPE frequency scaling (`express-latent-attention-forms`): a
/// model-family-neutral scheme the loaders map a checkpoint's
/// `rope_scaling.type = "yarn"` onto. Each rotated pair `i` of a
/// `dimension`-wide rotation blends its frequency `f` with `f / factor`:
/// pairs below the correction range keep `f`, pairs above it take
/// `f / factor`, linearly in between. The correction range comes from the
/// numbers of rotations `beta_fast` and `beta_slow` complete over
/// `original_context_length` positions. Both `cos` and `sin` are multiplied
/// by `attention_factor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeYarnFrequencyScaling {
    pub factor: f64,
    pub original_context_length: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention_factor: f64,
    /// Whether the correction range is widened to whole pairs.
    pub truncate: bool,
}

impl RopeYarnFrequencyScaling {
    /// The `frequency_scaling` attribute value naming this scheme.
    pub const ATTRIBUTE_VALUE: &'static str = "yarn";

    pub fn validate(&self) -> Result<(), String> {
        let positive = |name: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(format!("YaRN RoPE {name} must be finite and positive"))
            }
        };
        positive("factor", self.factor)?;
        positive("beta_fast", self.beta_fast)?;
        positive("beta_slow", self.beta_slow)?;
        positive("attention_factor", self.attention_factor)?;
        if self.original_context_length == 0 {
            return Err("YaRN RoPE original_context_length must be positive".into());
        }
        Ok(())
    }

    /// The pairs `[low, high]` over which a `dimension`-wide rotation with
    /// RoPE base `base` blends the two frequencies, computed in `f64` and
    /// returned as the `f32` bounds every Kernel uses.
    pub fn correction_range(&self, dimension: u64, base: f32) -> (f32, f32) {
        let dimension = dimension as f64;
        let base = base as f64;
        let original = self.original_context_length as f64;
        let pair_for = |rotations: f64| {
            dimension * (original / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let (mut low, mut high) = (pair_for(self.beta_fast), pair_for(self.beta_slow));
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        (low.max(0.0) as f32, high.min(dimension - 1.0) as f32)
    }

    /// The scaled inverse frequency of rotated pair `pair`, whose unscaled
    /// frequency is `frequency`, given [`Self::correction_range`].
    pub fn scale_frequency(&self, frequency: f32, pair: usize, (low, high): (f32, f32)) -> f32 {
        let high = if low == high { high + 0.001 } else { high };
        let ramp = ((pair as f32 - low) / (high - low)).clamp(0.0, 1.0);
        let interpolated = frequency / self.factor as f32;
        interpolated * ramp + frequency * (1.0 - ramp)
    }

    /// Writes this scaling as `rope` attributes.
    pub fn insert_attributes(&self, attributes: &mut BTreeMap<String, OperatorAttributeValue>) {
        attributes.insert(
            "frequency_scaling".into(),
            OperatorAttributeValue::String(Self::ATTRIBUTE_VALUE.into()),
        );
        attributes.insert(
            "frequency_scaling_factor".into(),
            OperatorAttributeValue::Float(self.factor),
        );
        attributes.insert(
            "original_context_length".into(),
            OperatorAttributeValue::Integer(self.original_context_length as i64),
        );
        attributes.insert(
            "beta_fast".into(),
            OperatorAttributeValue::Float(self.beta_fast),
        );
        attributes.insert(
            "beta_slow".into(),
            OperatorAttributeValue::Float(self.beta_slow),
        );
        attributes.insert(
            "attention_factor".into(),
            OperatorAttributeValue::Float(self.attention_factor),
        );
        attributes.insert(
            "truncate".into(),
            OperatorAttributeValue::Boolean(self.truncate),
        );
    }

    /// Reads the YaRN scaling a `rope` invocation carries: `None` when its
    /// `frequency_scaling` is absent or names another scheme, an error for a
    /// missing or invalid parameter. Every parameter is required: a Kernel
    /// never assumes one.
    pub fn from_attributes(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<Option<Self>, String> {
        match attributes.get("frequency_scaling") {
            Some(OperatorAttributeValue::String(value)) if value == Self::ATTRIBUTE_VALUE => {}
            _ => return Ok(None),
        }
        let float = |name: &str| match attributes.get(name) {
            Some(OperatorAttributeValue::Float(value)) => Ok(*value),
            _ => Err(format!("YaRN frequency scaling requires a float '{name}'")),
        };
        let original_context_length = match attributes.get("original_context_length") {
            Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
            _ => {
                return Err(
                    "YaRN frequency scaling requires a positive integer 'original_context_length'"
                        .into(),
                );
            }
        };
        let truncate = match attributes.get("truncate") {
            Some(OperatorAttributeValue::Boolean(value)) => *value,
            _ => return Err("YaRN frequency scaling requires a boolean 'truncate'".into()),
        };
        let scaling = Self {
            factor: float("frequency_scaling_factor")?,
            original_context_length,
            beta_fast: float("beta_fast")?,
            beta_slow: float("beta_slow")?,
            attention_factor: float("attention_factor")?,
            truncate,
        };
        scaling.validate()?;
        Ok(Some(scaling))
    }
}

/// How `concat` joins its inputs (`axis`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConcatAxis {
    /// Row after row (absent `axis`): the KV-history concatenation.
    Rows,
    /// Head by head (`axis = "heads"`, `express-latent-attention-forms`):
    /// `[T, H * a]` and `[T, H * b]` (or `[T, b]`, one head given to every
    /// head) give `[T, H * (a + b)]`, each output head being the first
    /// input's head followed by the second's.
    Heads,
}

/// A `concat` node's axis; `None` for an unknown `axis` value.
pub fn concat_axis(attributes: &BTreeMap<String, OperatorAttributeValue>) -> Option<ConcatAxis> {
    match attributes.get("axis") {
        None => Some(ConcatAxis::Rows),
        Some(OperatorAttributeValue::String(value)) if value == "rows" => Some(ConcatAxis::Rows),
        Some(OperatorAttributeValue::String(value)) if value == "heads" => Some(ConcatAxis::Heads),
        Some(_) => None,
    }
}

/// The per-head widths `(a, b)` of a head-wise `concat` of `[T, first]` and
/// `[T, second]` rows into `head_count` heads, the second input holding
/// `second_head_count` heads (`1`: broadcast to every head, or
/// `head_count`).
pub fn concat_heads_widths(
    first: u64,
    second: u64,
    head_count: u64,
    second_head_count: u64,
) -> Result<(u64, u64), String> {
    if head_count == 0 || !first.is_multiple_of(head_count) {
        return Err(format!(
            "concat across {head_count} heads needs a first input width divisible by them, got {first}"
        ));
    }
    if second_head_count != 1 && second_head_count != head_count {
        return Err(format!(
            "concat's second input holds 1 or {head_count} heads, not {second_head_count}"
        ));
    }
    if !second.is_multiple_of(second_head_count) {
        return Err(format!(
            "concat's second input width {second} is not divisible by its {second_head_count} heads"
        ));
    }
    Ok((first / head_count, second / second_head_count))
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OperatorAttributeKind {
    Boolean,
    Integer,
    Float,
    String,
    DType,
    Layout,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OperatorAttributeValue {
    Boolean(bool),
    Integer(i64),
    Float(f64),
    String(String),
    DType(ComputeDType),
    Layout(TensorLayoutKind),
}

impl OperatorAttributeValue {
    pub const fn kind(&self) -> OperatorAttributeKind {
        match self {
            Self::Boolean(_) => OperatorAttributeKind::Boolean,
            Self::Integer(_) => OperatorAttributeKind::Integer,
            Self::Float(_) => OperatorAttributeKind::Float,
            Self::String(_) => OperatorAttributeKind::String,
            Self::DType(_) => OperatorAttributeKind::DType,
            Self::Layout(_) => OperatorAttributeKind::Layout,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorAttributeRule {
    pub kind: OperatorAttributeKind,
    pub required: bool,
}

impl OperatorAttributeRule {
    pub const fn required(kind: OperatorAttributeKind) -> Self {
        Self {
            kind,
            required: true,
        }
    }

    pub const fn optional(kind: OperatorAttributeKind) -> Self {
        Self {
            kind,
            required: false,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OperatorAttributeSchema {
    pub rules: BTreeMap<String, OperatorAttributeRule>,
}

impl OperatorAttributeSchema {
    pub fn with_rule(mut self, name: impl Into<String>, rule: OperatorAttributeRule) -> Self {
        self.rules.insert(name.into(), rule);
        self
    }

    pub fn validate(
        &self,
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<(), OperatorError> {
        for forbidden in ["provider", "provider_id", "device", "device_id", "kernel"] {
            if attributes.contains_key(forbidden) {
                return Err(OperatorError::OperatorAttributeInvalid {
                    attribute: forbidden.into(),
                    reason: "operator attributes must not select Provider, Device, or kernel"
                        .into(),
                });
            }
        }
        for (name, rule) in &self.rules {
            match attributes.get(name) {
                Some(value) if value.kind() == rule.kind => {}
                Some(_) => {
                    return Err(OperatorError::OperatorAttributeInvalid {
                        attribute: name.clone(),
                        reason: "attribute kind mismatch".into(),
                    });
                }
                None if rule.required => {
                    return Err(OperatorError::OperatorAttributeInvalid {
                        attribute: name.clone(),
                        reason: "required attribute missing".into(),
                    });
                }
                None => {}
            }
        }
        if let Some(value) = attributes.get(TENSOR_PARALLEL_ATTRIBUTE) {
            match value {
                OperatorAttributeValue::String(kind)
                    if TENSOR_PARALLEL_KINDS.contains(&kind.as_str()) => {}
                _ => {
                    return Err(OperatorError::OperatorAttributeInvalid {
                        attribute: TENSOR_PARALLEL_ATTRIBUTE.into(),
                        reason: format!("must be one of {TENSOR_PARALLEL_KINDS:?}"),
                    });
                }
            }
        }
        for name in attributes.keys() {
            if name == TENSOR_PARALLEL_ATTRIBUTE {
                continue;
            }
            if !self.rules.contains_key(name) {
                return Err(OperatorError::OperatorAttributeInvalid {
                    attribute: name.clone(),
                    reason: "attribute is not defined by schema".into(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorSpec {
    pub id: OperatorId,
    /// The most inputs an invocation takes.
    pub inputs: usize,
    /// The fewest inputs an invocation takes: the inputs past it are
    /// optional and trailing (`extend-portable-operator-attributes`).
    pub min_inputs: usize,
    pub outputs: usize,
    pub attributes: OperatorAttributeSchema,
    pub shape_rule: ShapeRule,
    pub dtype_contracts: Vec<OperatorDTypeContract>,
    pub layout_contract: OperatorLayoutContract,
    pub memory: OperatorMemoryBehavior,
    pub determinism: OperatorDeterminism,
}

impl OperatorSpec {
    pub fn new(id: OperatorId, inputs: usize, outputs: usize) -> Self {
        Self {
            id,
            inputs,
            min_inputs: inputs,
            outputs,
            attributes: OperatorAttributeSchema::default(),
            shape_rule: ShapeRule::Any,
            dtype_contracts: Vec::new(),
            layout_contract: OperatorLayoutContract::new([TensorLayoutKind::Contiguous]),
            memory: OperatorMemoryBehavior::pure(),
            determinism: OperatorDeterminism::default(),
        }
    }

    /// Accepts as few as `min_inputs` inputs, the rest trailing and optional.
    pub fn with_min_inputs(mut self, min_inputs: usize) -> Self {
        self.min_inputs = min_inputs.min(self.inputs);
        self
    }

    pub fn with_attributes(mut self, attributes: OperatorAttributeSchema) -> Self {
        self.attributes = attributes;
        self
    }

    pub fn with_shape_rule(mut self, shape_rule: ShapeRule) -> Self {
        self.shape_rule = shape_rule;
        self
    }

    pub fn with_dtype_contract(mut self, contract: OperatorDTypeContract) -> Self {
        self.dtype_contracts.push(contract);
        self
    }

    pub fn with_layouts(mut self, layouts: impl IntoIterator<Item = TensorLayoutKind>) -> Self {
        self.layout_contract = OperatorLayoutContract::new(layouts);
        self
    }

    pub const fn with_memory(mut self, memory: OperatorMemoryBehavior) -> Self {
        self.memory = memory;
        self
    }

    pub fn validate_invocation(
        &self,
        inputs: &[TensorDescriptor],
        outputs: &[TensorDescriptor],
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<(), OperatorError> {
        self.attributes.validate(attributes)?;
        if inputs.len() < self.min_inputs || inputs.len() > self.inputs {
            return Err(OperatorError::InputArityInvalid {
                expected: if inputs.len() < self.min_inputs {
                    self.min_inputs
                } else {
                    self.inputs
                },
                actual: inputs.len(),
            });
        }
        if outputs.len() != self.outputs {
            return Err(OperatorError::OutputArityInvalid {
                expected: self.outputs,
                actual: outputs.len(),
            });
        }
        // The gate encodes the magnetar `attention` Operator's attribute
        // semantics, so it matches the namespace as well as the name: a
        // foreign Operator named `attention` keeps its own input contract.
        if self.id.namespace() == OPERATOR_NAMESPACE && self.id.name() == "attention" {
            validate_attention_inputs(inputs.len(), attributes)?;
        }
        validate_shape_rule(&self.shape_rule, inputs, outputs, attributes)?;
        for tensor in inputs.iter().chain(outputs) {
            validate_dtype_contracts(&self.dtype_contracts, tensor)?;
            let layout = layout_kind(&tensor.layout);
            if !layout.component_visible() || !self.layout_contract.accepts(layout) {
                return Err(OperatorError::LayoutUnsupported { layout });
            }
        }
        validate_memory_behavior(&self.memory, inputs, outputs)?;
        validate_aliasing_intent(&self.memory, inputs, outputs)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorCatalog {
    pub version: CapabilityVersion,
    pub operators: BTreeMap<OperatorId, OperatorSpec>,
}

impl OperatorCatalog {
    pub fn new(version: CapabilityVersion) -> Self {
        Self {
            version,
            operators: BTreeMap::new(),
        }
    }

    pub fn with_operator(mut self, spec: OperatorSpec) -> Self {
        self.operators.insert(spec.id.clone(), spec);
        self
    }

    pub fn get(&self, id: &OperatorId) -> Result<&OperatorSpec, OperatorError> {
        self.operators.get(id).ok_or_else(|| {
            if self
                .operators
                .keys()
                .any(|known| known.namespace == id.namespace && known.name == id.name)
            {
                OperatorError::OperatorVersionUnsupported {
                    operator: id.clone(),
                }
            } else {
                OperatorError::OperatorNotFound {
                    operator: id.clone(),
                }
            }
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OperatorObservationKind {
    OperatorPlanned,
    DataMovementInserted,
    DTypeConversionInserted,
    LayoutConversionInserted,
    WorkspaceRequested,
    OperatorExecutionStarted,
    OperatorExecutionCompleted,
    OperatorExecutionFailed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorObservation {
    pub kind: OperatorObservationKind,
    pub operator: OperatorId,
    pub redacted_metadata: BTreeMap<String, String>,
}

impl OperatorObservation {
    pub fn new(kind: OperatorObservationKind, operator: OperatorId) -> Self {
        Self {
            kind,
            operator,
            redacted_metadata: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OperatorError {
    OperatorNotFound {
        operator: OperatorId,
    },
    OperatorVersionUnsupported {
        operator: OperatorId,
    },
    OperatorAttributeInvalid {
        attribute: String,
        reason: String,
    },
    InputArityInvalid {
        expected: usize,
        actual: usize,
    },
    OutputArityInvalid {
        expected: usize,
        actual: usize,
    },
    ShapeMismatch {
        reason: String,
    },
    ShapeUnsupported {
        reason: String,
    },
    DTypeUnsupported {
        dtype: ComputeDType,
    },
    DTypeConversionRequired {
        from: ComputeDType,
        to: ComputeDType,
    },
    DTypeConversionUnsupported {
        from: ComputeDType,
        to: ComputeDType,
    },
    LayoutUnsupported {
        layout: TensorLayoutKind,
    },
    LayoutConversionRequired {
        from: TensorLayoutKind,
        to: TensorLayoutKind,
    },
    LayoutConversionUnsupported {
        from: TensorLayoutKind,
        to: TensorLayoutKind,
    },
    MemoryBehaviorUnsupported {
        reason: String,
    },
    AliasingUnsupported {
        reason: String,
    },
    WorkspaceUnavailable {
        bytes: u64,
    },
    ResourceAffinityConflict {
        reason: String,
    },
    ProviderCapabilityUnavailable {
        capability: String,
    },
    KernelUnavailable {
        operator: OperatorId,
    },
    GraphValidationFailed {
        reason: String,
    },
    GraphPlanningFailed {
        reason: String,
    },
    GraphExecutionFailed {
        reason: String,
    },
    BrowserFeatureUnsupported {
        feature: String,
    },
    InternalOperator {
        reason: String,
    },
}

impl fmt::Display for OperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OperatorNotFound { operator } => write!(f, "operator not found: {operator}"),
            Self::OperatorVersionUnsupported { operator } => {
                write!(f, "operator version unsupported: {operator}")
            }
            Self::OperatorAttributeInvalid { attribute, reason } => {
                write!(f, "operator attribute invalid: {attribute}: {reason}")
            }
            Self::InputArityInvalid { expected, actual } => {
                write!(f, "input arity invalid: expected {expected}, got {actual}")
            }
            Self::OutputArityInvalid { expected, actual } => {
                write!(f, "output arity invalid: expected {expected}, got {actual}")
            }
            Self::ShapeMismatch { reason } => write!(f, "shape mismatch: {reason}"),
            Self::ShapeUnsupported { reason } => write!(f, "shape unsupported: {reason}"),
            Self::DTypeUnsupported { dtype } => write!(f, "dtype unsupported: {dtype:?}"),
            Self::DTypeConversionRequired { from, to } => {
                write!(f, "dtype conversion required: {from:?} to {to:?}")
            }
            Self::DTypeConversionUnsupported { from, to } => {
                write!(f, "dtype conversion unsupported: {from:?} to {to:?}")
            }
            Self::LayoutUnsupported { layout } => write!(f, "layout unsupported: {layout:?}"),
            Self::LayoutConversionRequired { from, to } => {
                write!(f, "layout conversion required: {from:?} to {to:?}")
            }
            Self::LayoutConversionUnsupported { from, to } => {
                write!(f, "layout conversion unsupported: {from:?} to {to:?}")
            }
            Self::MemoryBehaviorUnsupported { reason } => {
                write!(f, "memory behavior unsupported: {reason}")
            }
            Self::AliasingUnsupported { reason } => write!(f, "aliasing unsupported: {reason}"),
            Self::WorkspaceUnavailable { bytes } => write!(f, "workspace unavailable: {bytes}"),
            Self::ResourceAffinityConflict { reason } => {
                write!(f, "resource affinity conflict: {reason}")
            }
            Self::ProviderCapabilityUnavailable { capability } => {
                write!(f, "provider capability unavailable: {capability}")
            }
            Self::KernelUnavailable { operator } => write!(f, "kernel unavailable: {operator}"),
            Self::GraphValidationFailed { reason } => {
                write!(f, "graph validation failed: {reason}")
            }
            Self::GraphPlanningFailed { reason } => write!(f, "graph planning failed: {reason}"),
            Self::GraphExecutionFailed { reason } => write!(f, "graph execution failed: {reason}"),
            Self::BrowserFeatureUnsupported { feature } => {
                write!(f, "browser feature unsupported: {feature}")
            }
            Self::InternalOperator { reason } => write!(f, "internal operator error: {reason}"),
        }
    }
}

impl Error for OperatorError {}

pub fn layout_kind(layout: &LayoutDescriptor) -> TensorLayoutKind {
    match layout {
        LayoutDescriptor::Contiguous => TensorLayoutKind::Contiguous,
        LayoutDescriptor::Strided { .. } => TensorLayoutKind::Strided,
        LayoutDescriptor::Blocked { .. } => TensorLayoutKind::Blocked,
        LayoutDescriptor::Paged { .. } => TensorLayoutKind::Paged,
        LayoutDescriptor::PackedQuantized { .. } => TensorLayoutKind::QuantizedPacked,
        LayoutDescriptor::AttentionSpecific { .. } => TensorLayoutKind::AttentionSpecific,
        LayoutDescriptor::BrowserCompatible { .. } => TensorLayoutKind::BrowserCompatible,
        LayoutDescriptor::ProviderOpaque { .. } => TensorLayoutKind::ProviderOpaque,
    }
}

pub fn validate_affinity_compatibility(
    a: &ResourceAffinity,
    b: &ResourceAffinity,
) -> Result<(), OperatorError> {
    a.validate_with(b)
        .map_err(|error| OperatorError::ResourceAffinityConflict {
            reason: error.to_string(),
        })
}

/// [`initial_operator_catalog`], built once per process. The catalog is a
/// constant, so hot paths look Operators up here instead of rebuilding it
/// for every dispatch.
pub fn shared_initial_operator_catalog() -> &'static OperatorCatalog {
    static CATALOG: std::sync::OnceLock<OperatorCatalog> = std::sync::OnceLock::new();
    CATALOG.get_or_init(initial_operator_catalog)
}

pub fn initial_operator_catalog() -> OperatorCatalog {
    let floats = [
        ComputeDType::Float16,
        ComputeDType::BrainFloat16,
        ComputeDType::Float32,
        ComputeDType::Float64,
    ];
    let numeric = [
        ComputeDType::UInt8,
        ComputeDType::SInt8,
        ComputeDType::UInt16,
        ComputeDType::SInt16,
        ComputeDType::UInt32,
        ComputeDType::SInt32,
        ComputeDType::UInt64,
        ComputeDType::SInt64,
        ComputeDType::Float16,
        ComputeDType::BrainFloat16,
        ComputeDType::Float32,
        ComputeDType::Float64,
    ];
    let mut catalog = OperatorCatalog::new(OPERATOR_CATALOG_VERSION);
    for (name, family, inputs, outputs, shape) in [
        (
            "matmul",
            OperatorFamily::LinearAlgebra,
            2,
            1,
            ShapeRule::Matmul,
        ),
        (
            "batched-matmul",
            OperatorFamily::LinearAlgebra,
            2,
            1,
            ShapeRule::Any,
        ),
        // `cache-and-optimize-prepared-graphs` C03: `matmul(a, b) + bias`
        // with `bias` one row broadcast to every output row, produced only
        // by `graph_fusion::fuse_matmul_bias` from an existing matmul/add
        // pair, never by a Component.
        (
            "matmul-bias",
            OperatorFamily::LinearAlgebra,
            3,
            1,
            ShapeRule::Any,
        ),
        // C03: `residual + matmul(a, b)` and `silu(gate) * up`, likewise
        // produced only by `graph_fusion`.
        (
            "matmul-residual",
            OperatorFamily::LinearAlgebra,
            3,
            1,
            ShapeRule::Any,
        ),
        ("silu-mul", OperatorFamily::Activation, 2, 1, ShapeRule::Any),
        // `silu(matmul(a, gate)) * matmul(a, up)`, produced only by
        // `graph_fusion::fuse_gated_matmul`.
        (
            "gated-matmul",
            OperatorFamily::LinearAlgebra,
            3,
            1,
            ShapeRule::Any,
        ),
        // `execute-and-cache-moe-experts` F02: routed mixture of experts.
        // Inputs `h [T, H]`, router logits `[T, E]`, stacked expert
        // weights `gate [H, E*I]`, `up [H, E*I]`, `down [I, E*H]`; output
        // `[T, H]`. The sigmoid form adds a `[E]` selection-only bias, then
        // an optional `[E]` output scale. Its `routing_scoring` is
        // `sigmoid`, `routing_normalization` is `never`, `multiple`, or
        // `always`, and `routing_scale` is positive. Optional paired group
        // attributes rank groups by the sum of the top two biased scores.
        // A tie across a group or expert selection boundary is refused.
        // `activation = "relu_squared"` selects an ungated sigmoid form:
        // `h, logits, in, down, bias`, optionally followed by expert scale.
        (
            "moe-experts",
            OperatorFamily::LinearAlgebra,
            7,
            1,
            ShapeRule::Any,
        ),
        // One sequence's Mamba-2 activation and explicit next conv/SSM states.
        (
            "mamba2-mixer",
            OperatorFamily::LinearAlgebra,
            13,
            3,
            ShapeRule::Mamba2Mixer,
        ),
        // Qwen3.5-style mixer and two explicit, fixed-size next states.
        (
            "gated-delta-mixer",
            OperatorFamily::LinearAlgebra,
            13,
            3,
            ShapeRule::GatedDeltaMixer,
        ),
        // Preprocessed Mamba-3 sequence and four independent next states.
        (
            "mamba3-mimo",
            OperatorFamily::LinearAlgebra,
            18,
            5,
            ShapeRule::Mamba3Mimo,
        ),
        // Input projection, normalization and the explicit Mamba-3 states.
        (
            "mamba3-mixer",
            OperatorFamily::LinearAlgebra,
            16,
            5,
            ShapeRule::Mamba3Mixer,
        ),
        // Gate each token against the preceding raw value and retain it.
        ("token-shift", OperatorFamily::Tensor, 4, 2, ShapeRule::Any),
        // Causal signal/noise head attention over an explicit K/V history.
        (
            "differential-attention",
            OperatorFamily::Attention,
            4,
            1,
            ShapeRule::Any,
        ),
        (
            "projected-differential-attention",
            OperatorFamily::Attention,
            17,
            5,
            ShapeRule::Any,
        ),
        (
            "windowed-projected-differential-attention",
            OperatorFamily::Attention,
            17,
            5,
            ShapeRule::Any,
        ),
        // `out[t, :] = x[t, :] * s[t]` for `s` of shape `[T, 1]`.
        ("row-scale", OperatorFamily::Tensor, 2, 1, ShapeRule::Any),
        ("embedding", OperatorFamily::Tensor, 2, 1, ShapeRule::Any),
        (
            "rmsnorm",
            OperatorFamily::Normalization,
            2,
            1,
            ShapeRule::RmsNorm,
        ),
        (
            "layernorm",
            OperatorFamily::Normalization,
            2,
            1,
            ShapeRule::SameShape,
        ),
        (
            "affine-layernorm",
            OperatorFamily::Normalization,
            3,
            1,
            ShapeRule::Any,
        ),
        (
            "rope",
            OperatorFamily::PositionEncoding,
            1,
            1,
            ShapeRule::SameShape,
        ),
        // `rope` whose rows are the next token of as many sessions: the second
        // input gives each row's own position (`decode-sessions-in-one-pass`).
        // Produced only by the Runtime from a graph's `rope`: the operator
        // scope refuses it in a Component's graph.
        (
            "rope-by-row",
            OperatorFamily::PositionEncoding,
            2,
            1,
            ShapeRule::Any,
        ),
        // Q, K and V; with `token_selection`, the selection; with
        // `latent_kv_width`, the latent K and V's key and value projections
        // (`chunk-latent-prefills`).
        ("attention", OperatorFamily::Attention, 5, 1, ShapeRule::Any),
        // Q, K and V rows of one decode step for as many sessions, the rows
        // each session holds, then each session's K and V store. Row `b` of K
        // and V is written into the stores of session `b` after the rows it
        // holds, and row `b` of Q attends to that session's rows alone
        // (`decode-sessions-in-one-pass`). Produced only by the Runtime, over
        // the stores it holds: the operator scope refuses it in a Component's
        // graph, which could name any tensor as a store.
        (
            "attention-by-row",
            OperatorFamily::Attention,
            ATTENTION_BY_ROW_LEADING_INPUTS + 2 * ATTENTION_BY_ROW_MAX_ROWS,
            1,
            ShapeRule::Any,
        ),
        // Single-sequence bidirectional attention with a binary key mask and
        // an optional inclusive symmetric local radius.
        (
            "encoder-attention",
            OperatorFamily::Attention,
            4,
            1,
            ShapeRule::Any,
        ),
        // Exactly Q, K and V over a paged KV cache: an input past them is
        // already refused by arity, so no unnamed input can occur and the
        // `attention` input gate does not apply (issue #595). The shared
        // attribute schema still accepts `token_selection` and
        // `latent_kv_width`, which name inputs this Operator cannot take;
        // refusing them would reject currently accepted graphs, so the
        // decision is recorded here rather than enforced.
        (
            "paged-attention",
            OperatorFamily::Attention,
            3,
            1,
            ShapeRule::Any,
        ),
        (
            "softmax",
            OperatorFamily::Activation,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "activation",
            OperatorFamily::Activation,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "gelu",
            OperatorFamily::Activation,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "gelu-exact",
            OperatorFamily::Activation,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "silu",
            OperatorFamily::Activation,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "add",
            OperatorFamily::Tensor,
            2,
            1,
            ShapeRule::RowBroadcastAdd,
        ),
        (
            "mul",
            OperatorFamily::Tensor,
            2,
            1,
            ShapeRule::SameShapeOrScalar,
        ),
        ("concat", OperatorFamily::Tensor, 2, 1, ShapeRule::RowConcat),
        ("slice-last", OperatorFamily::Tensor, 1, 1, ShapeRule::Any),
        (
            "flatten-heads",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::Any,
        ),
        (
            "l2-normalize",
            OperatorFamily::Normalization,
            1,
            1,
            ShapeRule::L2Normalize,
        ),
        // Generate exact f32 absolute positions for the input's token rows.
        (
            "position-range",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::Any,
        ),
        (
            "remainder-scalar",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::SameShape,
        ),
        // Add an explicitly configured f32 scalar to each tensor element.
        (
            "add-scalar",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::SameShape,
        ),
        // `append-kv-history-in-place`: writes `rows` into `store` at
        // `row_offset`, in place; the output resource is the store itself.
        ("kv-write", OperatorFamily::Tensor, 2, 1, ShapeRule::Any),
        (
            "residual-add",
            OperatorFamily::Tensor,
            2,
            1,
            ShapeRule::SameShape,
        ),
        // A row-wise, learned geodesic residual update. Scale and bias are
        // tensor inputs so each mixer/MLP keeps its own checkpoint weights.
        (
            "geodesic-residual",
            OperatorFamily::Tensor,
            4,
            1,
            ShapeRule::GeodesicResidual,
        ),
        (
            "dtype-conversion",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "layout-conversion",
            OperatorFamily::Layout,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "quantize",
            OperatorFamily::Quantization,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "dequantize",
            OperatorFamily::Quantization,
            1,
            1,
            ShapeRule::SameShape,
        ),
        (
            "sampling-helper",
            OperatorFamily::SamplingSupport,
            1,
            1,
            ShapeRule::Any,
        ),
        // `reach-architecture-freeze-1` task 5.4/5.5: the first portable
        // Operator with more than one declared output, proving the
        // Resource-based generic execution path's already-existing
        // multi-output support (`KernelInvocation.outputs: Vec<..>`,
        // `store_output(invocation, index, ..)`) end to end, not just at
        // the type level. Splits a rank-2 input's last dimension in half
        // into two equally-shaped outputs; `ShapeRule::Any` because no
        // existing rule expresses "half the last dimension of the input,"
        // and inventing one for a single deliberately-minimal proof
        // operator is not warranted.
        ("split", OperatorFamily::Tensor, 1, 2, ShapeRule::Split),
        // `support-qwen38-flash-next` lot 3: Qwen4-Exp's blocks, defined by
        // Transformers' `qwen4_exp` (design D7). `ShapeRule::Any`: the
        // Reference semantics validate every shape, and no existing rule
        // expresses these.
        // The residual's `hc_count` streams mixed into a block's input and
        // the per-stream write weights, or (`-final`) the mixed input only.
        (
            "gated-residual",
            OperatorFamily::LinearAlgebra,
            5,
            2,
            ShapeRule::Any,
        ),
        (
            "gated-residual-final",
            OperatorFamily::LinearAlgebra,
            4,
            1,
            ShapeRule::Any,
        ),
        // A block's output written back into every stream.
        (
            "gated-residual-inject",
            OperatorFamily::Tensor,
            3,
            1,
            ShapeRule::Any,
        ),
        // `[T, H]` repeated along the features: the embedding becoming the
        // streams.
        (
            "repeat-features",
            OperatorFamily::Tensor,
            1,
            1,
            ShapeRule::Any,
        ),
        // QSA's token selection: queries, raw index keys, the key norm's
        // weight, and the kept token positions per query.
        ("qsa-select", OperatorFamily::Tensor, 3, 1, ShapeRule::Any),
        // The hashed n-gram rows of a token sequence and the next context.
        (
            "ngram-embedding",
            OperatorFamily::Tensor,
            3,
            2,
            ShapeRule::Any,
        ),
        // The PLE gate and dilated convolution, with the convolution's
        // history as an explicit state.
        (
            "ngram-ple",
            OperatorFamily::LinearAlgebra,
            9,
            2,
            ShapeRule::Any,
        ),
    ] {
        let mut spec = OperatorSpec::new(OperatorId::magnetar(name, 1, family), inputs, outputs)
            .with_shape_rule(shape)
            .with_dtype_contract(OperatorDTypeContract::new(TensorRole::Input, numeric))
            .with_dtype_contract(OperatorDTypeContract::new(TensorRole::Output, numeric))
            .with_layouts([
                TensorLayoutKind::Contiguous,
                TensorLayoutKind::Strided,
                TensorLayoutKind::Blocked,
                TensorLayoutKind::Paged,
                TensorLayoutKind::QuantizedPacked,
                TensorLayoutKind::AttentionSpecific,
                TensorLayoutKind::BrowserCompatible,
            ]);
        spec.attributes = default_attribute_schema(name);
        // Optional trailing inputs: a scale-less RMSNorm, the experts'
        // optional selection bias and per-expert output scale, and latent K
        // and V's projections.
        spec.min_inputs = match name {
            "rmsnorm" => 1,
            "moe-experts" => 5,
            "mamba2-mixer" => 10,
            "gated-delta-mixer" => 12,
            "affine-layernorm" => 2,
            "attention" => 3,
            "attention-by-row" => ATTENTION_BY_ROW_LEADING_INPUTS + 2,
            _ => inputs,
        };
        if name == "kv-write" {
            spec.memory = OperatorMemoryBehavior {
                mutates_input: true,
                aliases_output: true,
                supports_in_place: true,
                ..OperatorMemoryBehavior::pure()
            };
        }
        if matches!(family, OperatorFamily::Attention) {
            spec.memory = OperatorMemoryBehavior::pure()
                .with_workspace()
                .with_paged_kv_cache();
        }
        if matches!(
            name,
            "encoder-attention" | "windowed-projected-differential-attention"
        ) {
            spec.memory = OperatorMemoryBehavior::pure().with_workspace();
        }
        if name == "attention-by-row" {
            // The stores among its inputs take this step's K and V rows.
            spec.memory = OperatorMemoryBehavior {
                mutates_input: true,
                ..OperatorMemoryBehavior::pure().with_workspace()
            };
        }
        if matches!(
            name,
            "gated-delta-mixer" | "position-range" | "flatten-heads" | "l2-normalize"
        ) {
            spec.layout_contract = OperatorLayoutContract::new([TensorLayoutKind::Contiguous]);
        }
        if matches!(
            name,
            "encoder-attention"
                | "mamba2-mixer"
                | "gated-delta-mixer"
                | "gated-residual"
                | "gated-residual-final"
                | "gated-residual-inject"
                | "repeat-features"
                | "qsa-select"
                | "ngram-embedding"
                | "ngram-ple"
                | "mamba3-mimo"
                | "mamba3-mixer"
                | "token-shift"
                | "differential-attention"
                | "projected-differential-attention"
                | "windowed-projected-differential-attention"
                | "rope-by-row"
                | "attention-by-row"
        ) {
            spec.dtype_contracts = vec![
                OperatorDTypeContract::new(TensorRole::Input, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Output, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Accumulation, [ComputeDType::Float32]),
            ];
        }
        if matches!(
            family,
            OperatorFamily::Normalization | OperatorFamily::Activation
        ) {
            spec.dtype_contracts = vec![
                OperatorDTypeContract::new(TensorRole::Input, floats),
                OperatorDTypeContract::new(TensorRole::Output, floats),
                OperatorDTypeContract::new(TensorRole::Accumulation, floats),
            ];
        }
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
        ) {
            spec.dtype_contracts = vec![
                OperatorDTypeContract::new(TensorRole::Input, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Output, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Accumulation, [ComputeDType::Float32]),
            ];
        }
        if name == "geodesic-residual" {
            // Only the f32 profile is qualified; other output dtypes need
            // independently validated rounding and conversion semantics.
            spec.dtype_contracts = vec![
                OperatorDTypeContract::new(TensorRole::Input, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Output, [ComputeDType::Float32]),
                OperatorDTypeContract::new(TensorRole::Accumulation, [ComputeDType::Float32]),
            ];
        }
        catalog = catalog.with_operator(spec);
    }
    catalog
}

fn default_attribute_schema(name: &str) -> OperatorAttributeSchema {
    match name {
        "l2-normalize" => OperatorAttributeSchema::default().with_rule(
            "epsilon",
            OperatorAttributeRule::required(OperatorAttributeKind::Float),
        ),
        "position-range" => OperatorAttributeSchema::default().with_rule(
            "position_offset",
            OperatorAttributeRule::required(OperatorAttributeKind::Integer),
        ),
        "remainder-scalar" => OperatorAttributeSchema::default().with_rule(
            "divisor",
            OperatorAttributeRule::required(OperatorAttributeKind::Float),
        ),
        "add-scalar" => OperatorAttributeSchema::default().with_rule(
            "value",
            OperatorAttributeRule::required(OperatorAttributeKind::Float),
        ),
        "differential-attention" => OperatorAttributeSchema::default()
            .with_rule(
                "scale",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "softcap",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "window_left",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "round_bfloat16",
                OperatorAttributeRule::required(OperatorAttributeKind::Boolean),
            ),
        "projected-differential-attention" => default_attribute_schema("differential-attention")
            .with_rule(
                "query_heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "kv_heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "rank",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "past_length",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "zero_centered_norm",
                OperatorAttributeRule::required(OperatorAttributeKind::Boolean),
            ),
        "windowed-projected-differential-attention" => {
            default_attribute_schema("projected-differential-attention")
        }
        "affine-layernorm" => OperatorAttributeSchema::default().with_rule(
            "epsilon",
            OperatorAttributeRule::required(OperatorAttributeKind::Float),
        ),
        "slice-last" => OperatorAttributeSchema::default()
            .with_rule(
                "start",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "width",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            ),
        "mamba3-mimo" => OperatorAttributeSchema::default()
            .with_rule(
                "heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "groups",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "rank",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "state_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "angles",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            ),
        "mamba3-mixer" => default_attribute_schema("mamba3-mimo")
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "decay_floor",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "zero_centered_norm",
                OperatorAttributeRule::required(OperatorAttributeKind::Boolean),
            ),
        "gated-residual" | "gated-residual-final" => OperatorAttributeSchema::default()
            .with_rule(
                "hc_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "weight_offset",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        "repeat-features" => OperatorAttributeSchema::default().with_rule(
            "count",
            OperatorAttributeRule::required(OperatorAttributeKind::Integer),
        ),
        "qsa-select" => OperatorAttributeSchema::default()
            .with_rule(
                "head_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "compress_ratio",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "budget",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "rotary_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "rope_base",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "weight_offset",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        "ngram-embedding" => OperatorAttributeSchema::default()
            .with_rule(
                "ngram_size",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "heads_per_ngram",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "vocab_size",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "vocab_base",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "layer_index",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "seed",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "eos_token_id",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            // The third input is the rows the step reads, not the table.
            .with_rule(
                "gathered_rows",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            ),
        "ngram-ple" => OperatorAttributeSchema::default()
            .with_rule(
                "hc_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "conv_kernel",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "conv_dilation",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "weight_offset",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        "gated-delta-mixer" => OperatorAttributeSchema::default()
            .with_rule(
                "key_heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "value_heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "key_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "value_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "conv_kernel",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "output_gate_type",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            .with_rule(
                "value_head_order",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            ),
        "mamba2-mixer" => OperatorAttributeSchema::default()
            .with_rule(
                "heads",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "groups",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "state_dim",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "conv_kernel",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "dt_min",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "dt_max",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "conv_bias",
                OperatorAttributeRule::required(OperatorAttributeKind::Boolean),
            )
            .with_rule(
                "linear_bias",
                OperatorAttributeRule::required(OperatorAttributeKind::Boolean),
            ),
        "encoder-attention" => OperatorAttributeSchema::default()
            .with_rule(
                "head_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dimension",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "local_radius",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        "geodesic-residual" => OperatorAttributeSchema::default().with_rule(
            "layer_index",
            OperatorAttributeRule::required(OperatorAttributeKind::Integer),
        ),
        // `cache-latent-attention-history`: `a [T, G*K]` times `b` group by
        // group (`group_count = G`), each group's block `[K, N]` or, with
        // `transpose_b`, `[N, K]` used transposed, giving `[T, G*N]`
        // (`magnetar_provider_api::batched_matmul`).
        "batched-matmul" => OperatorAttributeSchema::default()
            .with_rule(
                "group_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "transpose_b",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            ),
        "matmul" | "matmul-bias" | "matmul-residual" | "gated-matmul" => {
            OperatorAttributeSchema::default()
                .with_rule(
                    "transpose_a",
                    OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
                )
                .with_rule(
                    "transpose_b",
                    OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
                )
                .with_rule(
                    "accumulation_dtype",
                    OperatorAttributeRule::optional(OperatorAttributeKind::DType),
                )
        }
        "attention" | "paged-attention" => OperatorAttributeSchema::default()
            .with_rule(
                "causal",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            )
            .with_rule(
                "window_size",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "kv_head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dimension",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "attention_mask_kind",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            // `append-kv-history-in-place`: attend to the first `key_count`
            // rows of K and V only (absent: every row). Set by the Runtime
            // only for Kernels advertising the `key-count` feature.
            .with_rule(
                "key_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // The factor applied to `QK^T` instead of `1/sqrt(head_dimension)`.
            .with_rule(
                "scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            // Width of each head's V rows and output, when it differs from
            // the Q/K `head_dimension` (`express-latent-attention-forms`).
            .with_rule(
                "value_head_dimension",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // Width of each KV head in V's rows, of which the value is the
            // leading `value_head_dimension` (`cache-latent-attention-history`).
            .with_rule(
                "value_head_stride",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // K and V are latent rows of this many values and one shared
            // rope key, expanded per head by the fourth and fifth inputs
            // (`chunk-latent-prefills`).
            .with_rule(
                "latent_kv_width",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // The fourth input lists the key positions each query reads
            // (`support-qwen38-flash-next`, `qsa-select`).
            .with_rule(
                "token_selection",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            ),
        // The masks are the operator's own: each row attends to the rows of
        // its session, all of them older or itself.
        "attention-by-row" => OperatorAttributeSchema::default()
            .with_rule(
                "head_count",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "kv_head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dimension",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "window_size",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        // `axis = "heads"` joins the inputs head by head (see [`ConcatAxis`]):
        // `head_count` heads, the second input holding `second_head_count`
        // of them (absent: `head_count`; `1`: broadcast).
        "concat" => OperatorAttributeSchema::default()
            .with_rule(
                "axis",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            .with_rule(
                "head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "second_head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            ),
        "kv-write" => OperatorAttributeSchema::default().with_rule(
            "row_offset",
            OperatorAttributeRule::required(OperatorAttributeKind::Integer),
        ),
        "rope" => OperatorAttributeSchema::default()
            .with_rule(
                "base",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "dimension",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "position_mode",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            // Which elements of a head block form each rotated pair
            // (`fix-rope-rotation-pairing`): `interleaved` (2i, 2i+1, the
            // default when absent) or `half_split` (i, i + dimension/2,
            // Hugging Face `rotate_half`). Set by the Model Component;
            // Providers reject any other value.
            .with_rule(
                "rotation_pairing",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            // Absolute position of the first row. Absent means the sequence
            // starts at zero, which is only true for a prefill; a decode step
            // against a populated cache carries the number of tokens already
            // there, without which every generated token would be rotated as
            // if it were the first.
            .with_rule(
                "position_offset",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // Number of equal-width head blocks this row's columns divide
            // into, each rotated independently (`make-first-native-cuda-
            // hot-path-device-resident`). Absent or `1` reproduces the
            // original single-block behavior. Set explicitly by whichever
            // component constructs the graph (the number of heads is
            // already known there -- Runtime must not infer it from a node
            // identifier or other naming convention).
            .with_rule(
                "head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // banded frequency scaling ([`RopeBandedFrequencyScaling`]); absent means
            // unscaled frequencies. Sent only to Kernels advertising
            // [`ROPE_BANDED_FREQUENCY_SCALING_FEATURE`].
            .with_rule(
                "frequency_scaling",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            .with_rule(
                "frequency_scaling_factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "low_frequency_factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "high_frequency_factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "original_context_length",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // Only `floor(factor * dimension / 2)` pairs rotate; the rest
            // keep frequency 0. In `(0, 1]`; absent: every pair rotates.
            .with_rule(
                "partial_rotary_factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            // `frequency_scaling = "yarn"` ([`RopeYarnFrequencyScaling`]).
            .with_rule(
                "beta_fast",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "beta_slow",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "attention_factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "truncate",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            ),
        // The attributes of `rope` but those of its one sequence: the second
        // input gives the positions.
        "rope-by-row" => {
            let mut schema = default_attribute_schema("rope");
            schema.rules.remove("position_mode");
            schema.rules.remove("position_offset");
            schema
        }
        "rmsnorm" | "layernorm" => OperatorAttributeSchema::default()
            .with_rule(
                "epsilon",
                OperatorAttributeRule::required(OperatorAttributeKind::Float),
            )
            .with_rule(
                "normalized_dimension",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "accumulation_dtype",
                OperatorAttributeRule::optional(OperatorAttributeKind::DType),
            )
            // Per-head normalization: `head_count` blocks of
            // `head_dimension`, each normalized alone, one shared weight.
            .with_rule(
                "head_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "head_dimension",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // Whether the node has a weight input: `false` with one input
            // (scale 1), `true` with two. The input count is authoritative;
            // a Kernel refuses a node whose `with_scale` contradicts it.
            .with_rule(
                "with_scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            )
            // The row is multiplied by `weight_offset + weight` (default 0).
            .with_rule(
                "weight_offset",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        // Each of `head_count` (default 1) equal row blocks splits in half.
        "split" => OperatorAttributeSchema::default().with_rule(
            "head_count",
            OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
        ),
        "moe-experts" => OperatorAttributeSchema::default()
            .with_rule(
                "experts",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "top_k",
                OperatorAttributeRule::required(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "normalize_top_k",
                OperatorAttributeRule::optional(OperatorAttributeKind::Boolean),
            )
            .with_rule(
                "routing_scoring",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            .with_rule(
                "routing_normalization",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            )
            .with_rule(
                "routing_scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            .with_rule(
                "routing_group_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "routing_group_selected",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "expert_first",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            .with_rule(
                "expert_count",
                OperatorAttributeRule::optional(OperatorAttributeKind::Integer),
            )
            // Gate activation `silu`/`gelu_tanh`, or ungated `relu_squared`.
            .with_rule(
                "activation",
                OperatorAttributeRule::optional(OperatorAttributeKind::String),
            ),
        "activation" => OperatorAttributeSchema::default()
            .with_rule(
                "kind",
                OperatorAttributeRule::required(OperatorAttributeKind::String),
            )
            // `kind = "softcap"`: `cap * tanh(x / cap)`.
            .with_rule(
                "cap",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            )
            // `kind = "scale"`: `x * factor`.
            .with_rule(
                "factor",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        // The portable `gelu` is the tanh approximation; `approximate`
        // states it (`"tanh"`), any other value is refused.
        "gelu" => OperatorAttributeSchema::default().with_rule(
            "approximate",
            OperatorAttributeRule::optional(OperatorAttributeKind::String),
        ),
        // The gathered rows multiplied by `scale`.
        "embedding" => OperatorAttributeSchema::default().with_rule(
            "scale",
            OperatorAttributeRule::optional(OperatorAttributeKind::Float),
        ),
        "quantize" | "dequantize" => OperatorAttributeSchema::default()
            .with_rule(
                "storage_dtype",
                OperatorAttributeRule::required(OperatorAttributeKind::DType),
            )
            .with_rule(
                "scale",
                OperatorAttributeRule::optional(OperatorAttributeKind::Float),
            ),
        "dtype-conversion" => OperatorAttributeSchema::default().with_rule(
            "dtype",
            OperatorAttributeRule::required(OperatorAttributeKind::DType),
        ),
        "layout-conversion" => OperatorAttributeSchema::default().with_rule(
            "layout",
            OperatorAttributeRule::required(OperatorAttributeKind::Layout),
        ),
        _ => OperatorAttributeSchema::default(),
    }
}

/// `attention` reads an input past Q, K and V only when an attribute names it.
/// A Kernel would ignore any other one, such as a mask.
fn validate_attention_inputs(
    count: usize,
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    let selection = matches!(
        attributes.get("token_selection"),
        Some(OperatorAttributeValue::Boolean(true))
    );
    let latent = attributes.contains_key("latent_kv_width");
    let (attribute, form, expected) = match (selection, latent) {
        (true, true) => {
            return Err(OperatorError::OperatorAttributeInvalid {
                attribute: "token_selection".into(),
                reason: "does not combine with latent_kv_width".into(),
            });
        }
        (true, false) => ("token_selection", "with token_selection", 4),
        (false, true) => ("latent_kv_width", "with latent_kv_width", 5),
        (false, false) => (
            // The attribute that would name the extra inputs.
            if count == 4 {
                "token_selection"
            } else {
                "latent_kv_width"
            },
            "without token_selection or latent_kv_width",
            3,
        ),
    };
    if count == expected {
        return Ok(());
    }
    Err(OperatorError::OperatorAttributeInvalid {
        attribute: attribute.into(),
        reason: format!("attention {form} takes {expected} inputs, got {count}"),
    })
}

/// `split`: the last dimension into two halves; with `head_count` heads,
/// each `width / head_count` block of it splits in half.
fn validate_split_shape(
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    let head_count = match attributes.get("head_count") {
        None => 1,
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
        Some(_) => {
            return Err(OperatorError::OperatorAttributeInvalid {
                attribute: "head_count".into(),
                reason: "must be a positive integer".into(),
            });
        }
    };
    let [input] = inputs else {
        return Err(OperatorError::InputArityInvalid {
            expected: 1,
            actual: inputs.len(),
        });
    };
    let Some((&width, outer)) = input.shape.dimensions.split_last() else {
        return Err(OperatorError::ShapeUnsupported {
            reason: "split takes an input with at least one dimension".into(),
        });
    };
    if width == 0 || !width.is_multiple_of(2 * head_count) {
        return Err(OperatorError::ShapeMismatch {
            reason: format!(
                "split of width {width} into halves of {head_count} head(s) needs a multiple of {}",
                2 * head_count
            ),
        });
    }
    let mut half = outer.to_vec();
    half.push(width / 2);
    for output in outputs {
        if output.shape.dimensions != half {
            return Err(OperatorError::ShapeMismatch {
                reason: format!(
                    "split expects outputs {half:?}, got {:?}",
                    output.shape.dimensions
                ),
            });
        }
    }
    Ok(())
}

/// A head-wise `concat` ([`ConcatAxis::Heads`]): `[T, H * a]` and `[T, b']`
/// rows (`b'` = `b` or `H * b`) giving `[T, H * (a + b)]`.
fn validate_concat_heads(
    a: &[u64],
    b: &[u64],
    output: &[u64],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    let integer = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => Ok(Some(*value as u64)),
        None => Ok(None),
        Some(_) => Err(OperatorError::OperatorAttributeInvalid {
            attribute: name.into(),
            reason: "must be a positive integer".into(),
        }),
    };
    let head_count =
        integer("head_count")?.ok_or_else(|| OperatorError::OperatorAttributeInvalid {
            attribute: "head_count".into(),
            reason: "concat across heads requires head_count".into(),
        })?;
    let second_head_count = integer("second_head_count")?.unwrap_or(head_count);
    let (&[a_rows, a_width], &[b_rows, b_width]) = (a, b) else {
        return Err(OperatorError::ShapeUnsupported {
            reason: "concat across heads takes two-dimensional inputs".into(),
        });
    };
    if a_rows != b_rows {
        return Err(OperatorError::ShapeMismatch {
            reason: "concat across heads needs inputs with the same rows".into(),
        });
    }
    let (first, second) = concat_heads_widths(a_width, b_width, head_count, second_head_count)
        .map_err(|reason| OperatorError::ShapeMismatch { reason })?;
    if output != [a_rows, head_count * (first + second)] {
        return Err(OperatorError::ShapeMismatch {
            reason: format!(
                "concat across heads expects output [{a_rows}, {}], got {output:?}",
                head_count * (first + second)
            ),
        });
    }
    Ok(())
}

/// Validate gated-delta geometry and all input/output shapes before planning.
fn validate_gated_delta_mixer_shape(
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    let invalid = || OperatorError::ShapeMismatch {
        reason: "invalid gated-delta mixer geometry, attributes or tensor shapes".into(),
    };
    // The trailing 0/1 token mask is optional: without it every token is
    // valid (`support-qwen38-flash-next`).
    if !(12..=13).contains(&inputs.len()) || outputs.len() != 3 {
        return Err(invalid());
    }
    let positive = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => Ok(*value as u64),
        _ => Err(invalid()),
    };
    let key_heads = positive("key_heads")?;
    let value_heads = positive("value_heads")?;
    let key_dim = positive("key_dim")?;
    let value_dim = positive("value_dim")?;
    let kernel = positive("conv_kernel")?;
    let epsilon_valid = matches!(
        attributes.get("epsilon"),
        Some(OperatorAttributeValue::Float(value))
            if value.is_finite() && (*value as f32).is_finite() && *value as f32 > 0.0
    );
    if !value_heads.is_multiple_of(key_heads) || !epsilon_valid {
        return Err(invalid());
    }
    let [tokens, hidden] = inputs[0].shape.dimensions.as_slice() else {
        return Err(invalid());
    };
    let keys = key_heads.checked_mul(key_dim).ok_or_else(invalid)?;
    let values = value_heads.checked_mul(value_dim).ok_or_else(invalid)?;
    let channels = keys
        .checked_mul(2)
        .and_then(|v| v.checked_add(values))
        .ok_or_else(invalid)?;
    let shapes = [
        vec![*tokens, *hidden],
        vec![channels, kernel],
        vec![value_heads, key_dim, value_dim],
        vec![channels, *hidden],
        vec![values, *hidden],
        vec![value_heads, *hidden],
        vec![value_heads, *hidden],
        vec![channels, kernel],
        vec![value_heads],
        vec![value_heads],
        vec![value_dim],
        vec![*hidden, values],
        vec![*tokens],
    ];
    let valid = |tensor: &TensorDescriptor, shape: &[u64]| {
        let f32_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
        tensor.shape.symbolic.is_none()
            && tensor.view.is_none()
            && tensor.dtype == f32_dtype
            && tensor
                .storage_dtype
                .as_ref()
                .is_none_or(|dtype| dtype == &f32_dtype)
            && tensor
                .compute_dtype
                .as_ref()
                .is_none_or(|dtype| dtype == &f32_dtype)
            && tensor.shape.dimensions == shape
            && shape
                .iter()
                .try_fold(1u64, |count, &dim| {
                    count
                        .checked_mul(dim)
                        .filter(|&size| dim > 0 && size <= 67_108_864)
                })
                .is_some()
    };
    if !inputs
        .iter()
        .zip(&shapes)
        .all(|(tensor, shape)| valid(tensor, shape))
        || !outputs
            .iter()
            .zip(&shapes[..3])
            .all(|(tensor, shape)| valid(tensor, shape))
    {
        return Err(invalid());
    }
    Ok(())
}

/// Validate fixed Mamba-2 geometry before dispatch or allocating state. The
/// numerical provider applies the same equations to actual tensor values.
fn validate_mamba2_mixer_shape(
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    let invalid = || OperatorError::ShapeMismatch {
        reason: "invalid mamba2-mixer geometry, attributes or tensor shapes".into(),
    };
    let positive = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => Ok(*value as u64),
        _ => Err(invalid()),
    };
    let boolean = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Boolean(value)) => Ok(*value),
        _ => Err(invalid()),
    };
    let float = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Float(value))
            if value.is_finite() && (*value as f32).is_finite() =>
        {
            Ok(*value as f32)
        }
        _ => Err(invalid()),
    };
    let heads = positive("heads")?;
    let head_dim = positive("head_dim")?;
    let groups = positive("groups")?;
    let state_dim = positive("state_dim")?;
    let kernel = positive("conv_kernel")?;
    let epsilon = float("epsilon")?;
    let dt_min = float("dt_min")?;
    let dt_max = if attributes.contains_key("dt_max") {
        float("dt_max")?
    } else {
        f32::INFINITY
    };
    let conv_bias = boolean("conv_bias")?;
    let linear_bias = boolean("linear_bias")?;
    if !heads.is_multiple_of(groups) || epsilon <= 0.0 || dt_min < 0.0 || dt_max < dt_min {
        return Err(invalid());
    }
    let expected_count = 10 + usize::from(conv_bias) + 2 * usize::from(linear_bias);
    if inputs.len() != expected_count {
        return Err(OperatorError::InputArityInvalid {
            expected: expected_count,
            actual: inputs.len(),
        });
    }
    let [tokens, hidden] = inputs[0].shape.dimensions.as_slice() else {
        return Err(invalid());
    };
    if *tokens == 0 || *hidden == 0 {
        return Err(invalid());
    }
    let inner = heads.checked_mul(head_dim).ok_or_else(invalid)?;
    let conv = groups
        .checked_mul(state_dim)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| inner.checked_add(value))
        .ok_or_else(invalid)?;
    let projection = inner
        .checked_add(conv)
        .and_then(|value| value.checked_add(heads))
        .ok_or_else(invalid)?;
    let mut expected = vec![
        vec![*tokens, *hidden],
        vec![conv, kernel],
        vec![heads, head_dim, state_dim],
        vec![*hidden, projection],
        vec![conv, kernel],
        vec![heads],
        vec![heads],
        vec![heads],
        vec![inner],
        vec![inner, *hidden],
    ];
    if conv_bias {
        expected.push(vec![conv]);
    }
    if linear_bias {
        expected.extend([vec![projection], vec![*hidden]]);
    }
    let valid = |tensor: &TensorDescriptor, shape: &[u64]| {
        tensor.shape.symbolic.is_none()
            && tensor.shape.dimensions == shape
            && shape
                .iter()
                .try_fold(1u64, |total, dim| total.checked_mul(*dim))
                .is_some_and(|elements| elements <= 67_108_864)
    };
    if !inputs
        .iter()
        .zip(&expected)
        .all(|(tensor, shape)| valid(tensor, shape))
        || !outputs
            .iter()
            .zip(&expected[..3])
            .all(|(tensor, shape)| valid(tensor, shape))
    {
        return Err(invalid());
    }
    Ok(())
}

fn validate_mamba3_shape(
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
    projected: bool,
) -> Result<(), OperatorError> {
    let invalid = || OperatorError::ShapeMismatch {
        reason: "invalid mamba3 geometry, attributes or tensor shapes".into(),
    };
    let positive = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => Ok(*value as u64),
        _ => Err(invalid()),
    };
    let h = positive("heads")?;
    let g = positive("groups")?;
    let r = positive("rank")?;
    let p = positive("head_dim")?;
    let n = positive("state_dim")?;
    let a = positive("angles")?;
    if !h.is_multiple_of(g) || !n.is_multiple_of(2) || a > n / 2 {
        return Err(invalid());
    }
    let tokens = inputs[0]
        .shape
        .dimensions
        .first()
        .copied()
        .ok_or_else(invalid)?;
    if tokens == 0 {
        return Err(invalid());
    }
    let size_ok = |shape: &[u64]| {
        shape
            .iter()
            .try_fold(1u64, |total, dim| total.checked_mul(*dim))
            .is_some_and(|elements| elements <= 67_108_864)
    };
    let (shapes, output_shapes) = if projected {
        let [_, hidden] = inputs[0].shape.dimensions.as_slice() else {
            return Err(invalid());
        };
        let inner = h.checked_mul(p).ok_or_else(invalid)?;
        let expected_inner = hidden.checked_mul(2).ok_or_else(invalid)?;
        let projected_width = p
            .checked_mul(2)
            .and_then(|v| v.checked_add(3))
            .and_then(|v| h.checked_mul(v))
            .ok_or_else(invalid)?;
        let dynamic_width = r
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(a))
            .ok_or_else(invalid)?;
        let positive_float = |name: &str| match attributes.get(name) {
            Some(OperatorAttributeValue::Float(value)) => {
                value.is_finite() && (*value as f32).is_finite() && (*value as f32) > 0.0
            }
            _ => false,
        };
        if *hidden == 0
            || g != 1
            || a != (n / 2) / 2
            || inner != expected_inner
            || !positive_float("epsilon")
            || !positive_float("decay_floor")
            || !size_ok(&[tokens, projected_width])
            || !size_ok(&[tokens, dynamic_width])
            || !size_ok(&[tokens, r, g, n])
            || !size_ok(&[tokens, h, a])
        {
            return Err(invalid());
        }
        let shapes = vec![
            vec![tokens, *hidden],
            vec![h, a],
            vec![h, p, n],
            vec![r, h, n],
            vec![h, p],
            vec![*hidden, projected_width],
            vec![*hidden, dynamic_width],
            vec![h],
            vec![n],
            vec![n],
            vec![r, h, n],
            vec![r, h, n],
            vec![r, h, p],
            vec![r, h, p],
            vec![r, h, p],
            vec![h],
        ];
        let output_shapes = vec![
            vec![tokens, inner],
            shapes[1].clone(),
            shapes[2].clone(),
            shapes[3].clone(),
            shapes[4].clone(),
        ];
        (shapes, output_shapes)
    } else {
        let shapes = vec![
            vec![tokens, r, g, n],
            vec![tokens, r, g, n],
            vec![tokens, h, p],
            vec![tokens, h, p],
            vec![tokens, h],
            vec![tokens, h],
            vec![tokens, h],
            vec![tokens, h, a],
            vec![h, a],
            vec![h, p, n],
            vec![r, h, n],
            vec![h, p],
            vec![r, h, n],
            vec![r, h, n],
            vec![r, h, p],
            vec![r, h, p],
            vec![r, h, p],
            vec![h],
        ];
        let output_shapes = vec![
            vec![tokens, h, p],
            shapes[8].clone(),
            shapes[9].clone(),
            shapes[10].clone(),
            shapes[11].clone(),
        ];
        (shapes, output_shapes)
    };
    let valid = |tensor: &TensorDescriptor, shape: &[u64]| {
        tensor.shape.symbolic.is_none() && tensor.shape.dimensions == shape && size_ok(shape)
    };
    if !inputs
        .iter()
        .zip(&shapes)
        .all(|(tensor, shape)| valid(tensor, shape))
        || !outputs
            .iter()
            .zip(&output_shapes)
            .all(|(tensor, shape)| valid(tensor, shape))
    {
        return Err(invalid());
    }
    Ok(())
}

fn validate_shape_rule(
    rule: &ShapeRule,
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<(), OperatorError> {
    match rule {
        ShapeRule::Any => Ok(()),
        ShapeRule::Mamba2Mixer => validate_mamba2_mixer_shape(inputs, outputs, attributes),
        ShapeRule::GatedDeltaMixer => validate_gated_delta_mixer_shape(inputs, outputs, attributes),
        ShapeRule::Mamba3Mimo => validate_mamba3_shape(inputs, outputs, attributes, false),
        ShapeRule::Mamba3Mixer => validate_mamba3_shape(inputs, outputs, attributes, true),
        ShapeRule::Rank(rank) => inputs
            .iter()
            .chain(outputs)
            .all(|tensor| tensor.shape.rank() == *rank)
            .then_some(())
            .ok_or_else(|| OperatorError::ShapeUnsupported {
                reason: format!("expected rank {rank}"),
            }),
        ShapeRule::SameRank => {
            let Some(first) = inputs.first().or_else(|| outputs.first()) else {
                return Ok(());
            };
            inputs
                .iter()
                .chain(outputs)
                .all(|tensor| tensor.shape.rank() == first.shape.rank())
                .then_some(())
                .ok_or_else(|| OperatorError::ShapeMismatch {
                    reason: "tensor ranks differ".into(),
                })
        }
        ShapeRule::SameShape => {
            let Some(first) = inputs.first().or_else(|| outputs.first()) else {
                return Ok(());
            };
            inputs
                .iter()
                .chain(outputs)
                .all(|tensor| tensor.shape.dimensions == first.shape.dimensions)
                .then_some(())
                .ok_or_else(|| OperatorError::ShapeMismatch {
                    reason: "tensor shapes differ".into(),
                })
        }
        ShapeRule::L2Normalize => {
            let input = &inputs[0];
            let dimensions = &input.shape.dimensions;
            let count = dimensions.iter().try_fold(1u64, |count, &dimension| {
                count
                    .checked_mul(dimension)
                    .filter(|&count| dimension > 0 && count <= 67_108_864)
            });
            if dimensions.is_empty()
                || input.shape.symbolic.is_some()
                || outputs[0].shape.symbolic.is_some()
                || outputs[0].shape.dimensions != *dimensions
                || count.is_none()
            {
                return Err(OperatorError::ShapeMismatch {
                    reason: "l2-normalize expects equal bounded nonempty shapes".into(),
                });
            }
            match attributes.get("epsilon") {
                Some(OperatorAttributeValue::Float(value))
                    if value.is_finite()
                        && (*value as f32).is_finite()
                        && (*value as f32) > 0.0 =>
                {
                    Ok(())
                }
                _ => Err(OperatorError::OperatorAttributeInvalid {
                    attribute: "epsilon".into(),
                    reason: "must be a positive finite F32 value".into(),
                }),
            }
        }
        ShapeRule::SameShapeOrScalar => {
            let Some(first) = inputs.first().or_else(|| outputs.first()) else {
                return Ok(());
            };
            inputs
                .iter()
                .chain(outputs)
                .enumerate()
                .all(|(index, tensor)| {
                    tensor.shape.dimensions == first.shape.dimensions
                        || (index == 1 && tensor.shape.dimensions.as_slice() == [1])
                })
                .then_some(())
                .ok_or_else(|| OperatorError::ShapeMismatch {
                    reason: "tensor shapes differ and the second input is not a [1] scalar".into(),
                })
        }
        ShapeRule::GeodesicResidual => {
            let input = &inputs[0].shape.dimensions;
            if input.is_empty()
                || input.contains(&0)
                || inputs[1].shape.dimensions != *input
                || outputs[0].shape.dimensions != *input
                || !inputs[2..].iter().all(|tensor| {
                    tensor.shape.dimensions.is_empty() || tensor.shape.dimensions == [1]
                })
            {
                return Err(OperatorError::ShapeMismatch {
                    reason: "geodesic residual expects equal nonempty input/output shapes and two scalar parameters".into(),
                });
            }
            match attributes.get("layer_index") {
                Some(OperatorAttributeValue::Integer(index))
                    if (0..u32::MAX as i64).contains(index) =>
                {
                    Ok(())
                }
                _ => Err(OperatorError::OperatorAttributeInvalid {
                    attribute: "layer_index".into(),
                    reason: "must be a nonnegative original layer index below u32::MAX".into(),
                }),
            }
        }
        ShapeRule::Matmul => {
            if inputs.len() < 2 {
                return Err(OperatorError::InputArityInvalid {
                    expected: 2,
                    actual: inputs.len(),
                });
            }
            let a = &inputs[0].shape.dimensions;
            let b = &inputs[1].shape.dimensions;
            if a.len() < 2 || b.len() < 2 || a[a.len() - 1] != b[b.len() - 2] {
                return Err(OperatorError::ShapeMismatch {
                    reason: "matmul inner dimensions differ".into(),
                });
            }
            Ok(())
        }
        ShapeRule::Split => validate_split_shape(inputs, outputs, attributes),
        ShapeRule::RmsNorm => {
            if inputs.is_empty() {
                return Err(OperatorError::InputArityInvalid {
                    expected: 1,
                    actual: inputs.len(),
                });
            }
            if outputs.is_empty() {
                return Err(OperatorError::OutputArityInvalid {
                    expected: 1,
                    actual: outputs.len(),
                });
            }
            let input = &inputs[0].shape.dimensions;
            let output = &outputs[0].shape.dimensions;
            if output != input {
                return Err(OperatorError::ShapeMismatch {
                    reason: "RMSNorm output shape must match input".into(),
                });
            }
            match attributes.get("weight_offset") {
                None => {}
                Some(OperatorAttributeValue::Float(offset)) if offset.is_finite() => {}
                Some(_) => {
                    return Err(OperatorError::OperatorAttributeInvalid {
                        attribute: "weight_offset".into(),
                        reason: "must be a finite float".into(),
                    });
                }
            }
            // A scale-less RMSNorm has no weight.
            let Some(weight) = inputs.get(1).map(|weight| &weight.shape.dimensions) else {
                return Ok(());
            };
            let Some(cols) = input.last() else {
                return Err(OperatorError::ShapeUnsupported {
                    reason: "RMSNorm input must have at least one dimension".into(),
                });
            };
            let row_broadcast_weight = weight.len() == 2 && weight[0] == 1 && weight[1] == *cols;
            // A per-head RMSNorm's `[head_dimension]` weight divides the
            // row (`head_count * head_dimension`); its kernel checks the
            // attributes against it.
            let head_weight =
                matches!(weight.as_slice(), [width] if *width > 0 && cols.is_multiple_of(*width));
            if weight.as_slice() != [*cols]
                && weight != input
                && !row_broadcast_weight
                && !head_weight
            {
                return Err(OperatorError::ShapeMismatch {
                    reason: "RMSNorm weight shape must be [cols], [1, cols], [head_dimension] \
                             dividing cols, or input-shaped"
                        .into(),
                });
            }
            Ok(())
        }
        // `add`'s second input may either match the first exactly (a
        // regular elementwise add, e.g. `residual-add`'s reuse of `add`'s
        // Kernel), or -- mirroring `ShapeRule::RmsNorm`'s already-
        // permissive weight-row-broadcast convention -- be a single row
        // (`[cols]`/`[1, cols]`, `cols` the first input's last dimension)
        // broadcast across every row (real Qwen2/2.5 QKV projection
        // bias). Additive over strict same-shape: every previously-valid
        // graph still validates identically.
        ShapeRule::RowBroadcastAdd => {
            if inputs.len() < 2 {
                return Err(OperatorError::InputArityInvalid {
                    expected: 2,
                    actual: inputs.len(),
                });
            }
            if outputs.is_empty() {
                return Err(OperatorError::OutputArityInvalid {
                    expected: 1,
                    actual: outputs.len(),
                });
            }
            let a = &inputs[0].shape.dimensions;
            let b = &inputs[1].shape.dimensions;
            let output = &outputs[0].shape.dimensions;
            if output != a {
                return Err(OperatorError::ShapeMismatch {
                    reason: "add output shape must match its first input".into(),
                });
            }
            if a == b {
                return Ok(());
            }
            let Some(cols) = a.last() else {
                return Err(OperatorError::ShapeUnsupported {
                    reason: "add input must have at least one dimension".into(),
                });
            };
            let row_broadcast = b.len() == 2 && b[0] == 1 && b[1] == *cols;
            if b.as_slice() != [*cols] && !row_broadcast {
                return Err(OperatorError::ShapeMismatch {
                    reason: "add's second input must match the first input's shape, or \
                             broadcast as [cols] or [1, cols]"
                        .into(),
                });
            }
            Ok(())
        }
        // Row-wise concatenation: both inputs must share the same column
        // count (last dimension), and the output's row count must equal
        // the sum of both inputs' row counts -- KV-history concatenation's
        // exact contract (`implement-device-resident-multi-step-cuda-
        // decode`). Deliberately does not validate against a graph edge's
        // own *declared* shape (a decode KV edge legitimately declares
        // `[1, kv_dim]` while the real dispatched shape grows every step,
        // the same permissive posture `ShapeRule::RowBroadcastAdd` already
        // takes) -- only the invocation's own real inputs/output are
        // checked against each other here.
        ShapeRule::RowConcat => {
            if inputs.len() < 2 {
                return Err(OperatorError::InputArityInvalid {
                    expected: 2,
                    actual: inputs.len(),
                });
            }
            if outputs.is_empty() {
                return Err(OperatorError::OutputArityInvalid {
                    expected: 1,
                    actual: outputs.len(),
                });
            }
            let a = &inputs[0].shape.dimensions;
            let b = &inputs[1].shape.dimensions;
            let output = &outputs[0].shape.dimensions;
            match concat_axis(attributes) {
                Some(ConcatAxis::Rows) => {}
                Some(ConcatAxis::Heads) => return validate_concat_heads(a, b, output, attributes),
                None => {
                    return Err(OperatorError::OperatorAttributeInvalid {
                        attribute: "axis".into(),
                        reason: "concat axis must be 'rows' or 'heads'".into(),
                    });
                }
            }
            let (Some((&a_rows, a_rest)), Some((&b_rows, b_rest))) =
                (a.split_first(), b.split_first())
            else {
                return Err(OperatorError::ShapeUnsupported {
                    reason: "concat inputs must have at least one dimension".into(),
                });
            };
            if a_rest != b_rest {
                return Err(OperatorError::ShapeMismatch {
                    reason: "concat inputs must share the same trailing dimensions".into(),
                });
            }
            let expected_output: Vec<u64> = std::iter::once(a_rows + b_rows)
                .chain(a_rest.iter().copied())
                .collect();
            if output.as_slice() != expected_output.as_slice() {
                return Err(OperatorError::ShapeMismatch {
                    reason: "concat output row count must equal the sum of both inputs' row \
                             counts, with matching trailing dimensions"
                        .into(),
                });
            }
            Ok(())
        }
    }
}

/// Reject an invocation whose tensors declare memory-class or mutability
/// intent that conflicts with the Operator's declared memory behavior.
fn validate_memory_behavior(
    memory: &OperatorMemoryBehavior,
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
) -> Result<(), OperatorError> {
    for tensor in inputs.iter().chain(outputs) {
        if let Some(class) = tensor.memory_class_intent {
            if memory.requires_host_visible && !class.is_host_accessible() {
                return Err(OperatorError::MemoryBehaviorUnsupported {
                    reason: format!(
                        "operator requires host-visible memory but tensor declares {class:?}"
                    ),
                });
            }
            if memory.requires_device_resident && class.is_host_accessible() {
                return Err(OperatorError::MemoryBehaviorUnsupported {
                    reason: format!(
                        "operator requires device-resident memory but tensor declares {class:?}"
                    ),
                });
            }
        }
    }
    for tensor in inputs {
        if memory.mutates_input
            && matches!(
                tensor.mutability_intent,
                Some(TensorMutabilityKind::Immutable)
            )
        {
            return Err(OperatorError::MemoryBehaviorUnsupported {
                reason:
                    "operator mutates its input but tensor declares immutable mutability intent"
                        .into(),
            });
        }
    }
    Ok(())
}

/// Reject an invocation whose tensors declare an aliasing intent that
/// requires in-place support the Operator does not advertise.
fn validate_aliasing_intent(
    memory: &OperatorMemoryBehavior,
    inputs: &[TensorDescriptor],
    outputs: &[TensorDescriptor],
) -> Result<(), OperatorError> {
    for tensor in inputs.iter().chain(outputs) {
        if let Some(aliasing) = tensor.aliasing_intent
            && aliasing.requires_in_place_support()
            && !memory.supports_in_place
        {
            return Err(OperatorError::AliasingUnsupported {
                reason: format!(
                    "tensor declares {aliasing:?} but operator does not support in-place mutation"
                ),
            });
        }
    }
    Ok(())
}

fn validate_dtype_contracts(
    contracts: &[OperatorDTypeContract],
    tensor: &TensorDescriptor,
) -> Result<(), OperatorError> {
    let DTypeDescriptor::Portable(dtype) = &tensor.dtype else {
        return Err(OperatorError::DTypeUnsupported {
            dtype: ComputeDType::UInt8,
        });
    };
    if contracts.iter().any(|contract| contract.accepts(*dtype)) {
        Ok(())
    } else {
        Err(OperatorError::DTypeUnsupported { dtype: *dtype })
    }
}

#[cfg(test)]
mod tests;
