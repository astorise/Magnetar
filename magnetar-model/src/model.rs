//! Model Artifact contracts.
//!
//! A Model Artifact is inference data: weights, configuration, tokenizer data,
//! templates, quantization metadata, adapters, and related manifests. It is not
//! executable Component code, not a Provider, not Device metadata, and not a
//! loaded Model Instance.

use crate::artifact_signature::{
    PublisherIdentity, SignatureRecord, SignatureVerification, VerifyingKeyBytes, key_id_for,
    verify_signature,
};
use crate::{
    CapabilityBinding, CapabilityId, CapabilityVersion, ComponentArtifactReference, ComputeDType,
    DTypeDescriptor, MemoryAllocationClass, MemoryAllocationOwner, MemoryAllocationRequest,
    MemoryDTypeRelation, MemoryFeasibility, MemoryManager, MemoryPlacement,
};
use serde::Deserialize;
use sha2::{Digest as ShaDigest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, fs,
    path::{Path, PathBuf},
};

pub const MODEL_ARTIFACT_SCHEMA: &str = "magnetar-model-artifact";
pub const MODEL_ARTIFACT_SCHEMA_VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ModelArtifactKind {
    ModelBundle,
    ModelWeights,
    ModelConfig,
    Tokenizer,
    TokenizerConfig,
    ChatTemplate,
    PromptTemplate,
    GenerationConfig,
    QuantizationConfig,
    Adapter,
    Vocabulary,
    SpecialTokens,
}

impl ModelArtifactKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelBundle => "model-bundle",
            Self::ModelWeights => "model-weights",
            Self::ModelConfig => "model-config",
            Self::Tokenizer => "tokenizer",
            Self::TokenizerConfig => "tokenizer-config",
            Self::ChatTemplate => "chat-template",
            Self::PromptTemplate => "prompt-template",
            Self::GenerationConfig => "generation-config",
            Self::QuantizationConfig => "quantization-config",
            Self::Adapter => "adapter",
            Self::Vocabulary => "vocabulary",
            Self::SpecialTokens => "special-tokens",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "model-bundle" => Some(Self::ModelBundle),
            "model-weights" => Some(Self::ModelWeights),
            "model-config" => Some(Self::ModelConfig),
            "tokenizer" => Some(Self::Tokenizer),
            "tokenizer-config" => Some(Self::TokenizerConfig),
            "chat-template" => Some(Self::ChatTemplate),
            "prompt-template" => Some(Self::PromptTemplate),
            "generation-config" => Some(Self::GenerationConfig),
            "quantization-config" => Some(Self::QuantizationConfig),
            "adapter" => Some(Self::Adapter),
            "vocabulary" => Some(Self::Vocabulary),
            "special-tokens" => Some(Self::SpecialTokens),
            _ => None,
        }
    }
}

impl fmt::Display for ModelArtifactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelName(String);

impl ModelName {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into();
        validate_identity_segment(&value, "model name")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelRevision(String);

impl ModelRevision {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into();
        validate_identity_segment(&value, "model revision")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelVariant(String);

impl ModelVariant {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into();
        validate_identity_segment(&value, "model variant")?;
        Ok(Self(value))
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelSourceIdentity(String);

impl ModelSourceIdentity {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(ModelArtifactError::InvalidManifest {
                message: "model source identity must not be empty".into(),
            });
        }
        Ok(Self(value))
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelShardId(String);

impl ModelShardId {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into();
        validate_identity_segment(&value, "model shard id")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelDigest {
    pub algorithm: String,
    pub value: String,
}

impl ModelDigest {
    pub fn sha256(bytes: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let digest = hasher.finalize();
        Self {
            algorithm: "sha256".into(),
            value: format!("sha256:{}", lower_hex(&digest)),
        }
    }

    pub fn parse(value: impl Into<String>) -> Result<Self, ModelArtifactError> {
        let value = value.into().to_ascii_lowercase();
        let Some(hex) = value.strip_prefix("sha256:") else {
            return Err(ModelArtifactError::UnsupportedDigestAlgorithm {
                algorithm: value.split(':').next().unwrap_or_default().into(),
            });
        };
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(ModelArtifactError::InvalidDigest { digest: value });
        }
        Ok(Self {
            algorithm: "sha256".into(),
            value,
        })
    }

    pub fn verify_bytes(&self, bytes: &[u8]) -> Result<(), ModelArtifactError> {
        let computed = Self::sha256(bytes);
        if &computed == self {
            Ok(())
        } else {
            Err(ModelArtifactError::DigestMismatch {
                declared: self.value.clone(),
                computed: computed.value,
            })
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelArtifactId {
    pub kind: ModelArtifactKind,
    pub name: ModelName,
    pub revision: ModelRevision,
    pub variant: Option<ModelVariant>,
    pub digest: ModelDigest,
    pub source: Option<ModelSourceIdentity>,
    pub shard: Option<ModelShardId>,
}

impl ModelArtifactId {
    pub fn new(
        kind: ModelArtifactKind,
        name: ModelName,
        revision: ModelRevision,
        digest: ModelDigest,
    ) -> Self {
        Self {
            kind,
            name,
            revision,
            variant: None,
            digest,
            source: None,
            shard: None,
        }
    }

    pub fn with_variant(mut self, variant: ModelVariant) -> Self {
        self.variant = Some(variant);
        self
    }

    pub fn with_source(mut self, source: ModelSourceIdentity) -> Self {
        self.source = Some(source);
        self
    }

    pub fn with_shard(mut self, shard: ModelShardId) -> Self {
        self.shard = Some(shard);
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelArchitecture {
    pub family: String,
    pub identifier: String,
    pub version: Option<String>,
    pub variant: Option<String>,
    pub required_component_role: Option<String>,
}

impl ModelArchitecture {
    pub fn new(family: impl Into<String>, identifier: impl Into<String>) -> Self {
        Self {
            family: family.into(),
            identifier: identifier.into(),
            version: None,
            variant: None,
            required_component_role: None,
        }
    }

    pub fn validate(&self) -> Result<(), ModelArtifactError> {
        validate_identity_segment(&self.family, "model architecture family")?;
        validate_identity_segment(&self.identifier, "model architecture identifier")?;
        if self.family.ends_with("provider") || self.identifier.ends_with("provider") {
            return Err(ModelArtifactError::ProviderSelectionNotAllowed {
                field: "architecture".into(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelArtifactPart {
    pub name: String,
    pub kind: ModelArtifactKind,
    pub digest: ModelDigest,
    pub size_bytes: Option<u64>,
    pub required: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelShard {
    pub id: ModelShardId,
    pub digest: ModelDigest,
    pub size_bytes: u64,
    pub order: u32,
}

impl ModelShard {
    pub fn verify_bytes(&self, bytes: &[u8]) -> Result<(), ModelArtifactError> {
        self.digest
            .verify_bytes(bytes)
            .map_err(|_| ModelArtifactError::ShardDigestMismatch {
                shard: self.id.as_str().into(),
            })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelTensorMetadata {
    pub name: String,
    pub shape: Vec<u64>,
    pub storage_dtype: ModelDType,
    pub layout: Option<String>,
    pub shard: Option<ModelShardId>,
    pub offset_bytes: Option<u64>,
    pub size_bytes: Option<u64>,
    pub quantization: Option<ModelQuantization>,
    pub expected_compute_dtype: Option<ModelDType>,
    /// The specific bytes that count as this tensor's content for the
    /// artifact it belongs to, when the artifact declares one
    /// (`bind-materialized-weight-content-to-model-artifact-digests`'s
    /// "Tensor Content Digest Binding" requirement). `None` means no
    /// digest was declared for this tensor -- permissive, not "no content
    /// required" -- mirroring `required_weight_names`'s existing
    /// "empty/absent means unknown" precedent rather than making every
    /// pre-existing manifest that predates this field suddenly fail.
    pub digest: Option<ModelDigest>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ModelDType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    Bf16,
    /// Finite-only E4M3 (PyTorch `float8_e4m3fn` / Safetensors
    /// `F8_E4M3`), distinct from E5M2 and E4M3FNUZ.
    F8E4M3Fn,
    F32,
    F64,
    /// GGUF `block_q2_K`: 256 values in 84 bytes (2-bit quants, sixteen
    /// 4-bit sub-block scales and mins, `f16` `d` and `dmin`).
    Q2K,
    /// GGUF `block_iq4_nl`: 32 values in 18 bytes (an `f16` scale and
    /// 4-bit indices into a fixed 16-value non-linear table).
    Iq4Nl,
    /// GGUF `block_iq4_xs`: 256 values in 136 bytes (an `f16` scale,
    /// eight 6-bit sub-block scales, 4-bit indices into the `IQ4_NL`
    /// table).
    Iq4Xs,
    /// GGUF `block_iq2_xxs`: 256 values in 66 bytes: an `f16` scale and, per 32 values, four 8-value grid indices, four 7-bit sign indices and a 4-bit scale.
    Iq2Xxs,
    /// GGUF `block_iq2_xs`: 256 values in 74 bytes: an `f16` scale, 9-bit grid indices with 7-bit sign indices, 4-bit scales per 16 values.
    Iq2Xs,
    /// GGUF `block_iq2_s`: 256 values in 82 bytes: an `f16` scale, 10-bit grid indices, explicit sign bytes, 4-bit scales per 16 values.
    Iq2S,
    /// GGUF `block_iq3_xxs`: 256 values in 98 bytes: an `f16` scale, 4-value grid indices and, per 32 values, four 7-bit sign indices and a 4-bit scale.
    Iq3Xxs,
    /// GGUF `block_iq3_s`: 256 values in 110 bytes: an `f16` scale, 9-bit 4-value grid indices, explicit sign bytes, 4-bit scales per 32 values.
    Iq3S,
    /// GGUF `block_iq1_m`: 256 values in 56 bytes: 11-bit grid indices (a byte plus three bits of `qh`), a sign bit per 8 values and two 3-bit scales per 32 values, under an `f16` scale spread over the scale words.
    Iq1M,
    /// Strata `block_q2_0` (GGML type 42): 64 values in 18 bytes: an `f16` scale and 2-bit codes, `value = scale * (code - 1)`.
    Q2,
    /// GGUF `block_q3_K`: 256 values in 110 bytes (2-bit quants plus a
    /// high-bit mask, sixteen 6-bit sub-block scales, one `f16` scale).
    Q3K,
    Q4K,
    Q5K,
    /// GGUF `block_q6_K`: 256 values in 210 bytes (6-bit quants, sixteen
    /// signed 8-bit sub-block scales, one `f16` scale).
    Q6K,
    /// GGUF `block_q4_0`: 32 values in 18 bytes (an `f16` scale and 4-bit
    /// quants, each value `d * (q - 8)`).
    Q4,
    /// 32 values in 20 bytes (an `f16` scale, a zero point and 4-bit quants,
    /// each value `d * (q - z)`): what a loader rewrites an AWQ or an
    /// asymmetric GPTQ projection as. No artifact stores it.
    Q4Zp,
    Q8,
}

impl ModelDType {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "bool" | "boolean" => Some(Self::Bool),
            "u8" | "uint8" => Some(Self::U8),
            "i8" | "int8" | "sint8" => Some(Self::I8),
            "u16" | "uint16" => Some(Self::U16),
            "i16" | "int16" | "sint16" => Some(Self::I16),
            "u32" | "uint32" => Some(Self::U32),
            "i32" | "int32" | "sint32" => Some(Self::I32),
            "u64" | "uint64" => Some(Self::U64),
            "i64" | "int64" | "sint64" => Some(Self::I64),
            "f16" | "fp16" | "float16" => Some(Self::F16),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "f8_e4m3" | "float8_e4m3fn" | "f8_e4m3fn" => Some(Self::F8E4M3Fn),
            "f32" | "fp32" | "float32" => Some(Self::F32),
            "f64" | "fp64" | "float64" => Some(Self::F64),
            "q2_k" | "q2k" => Some(Self::Q2K),
            "q3_k" | "q3k" => Some(Self::Q3K),
            "iq4_nl" | "iq4nl" => Some(Self::Iq4Nl),
            "iq4_xs" | "iq4xs" => Some(Self::Iq4Xs),
            "iq2_xxs" | "iq2xxs" => Some(Self::Iq2Xxs),
            "iq2_xs" | "iq2xs" => Some(Self::Iq2Xs),
            "iq2_s" | "iq2s" => Some(Self::Iq2S),
            "iq3_xxs" | "iq3xxs" => Some(Self::Iq3Xxs),
            "iq3_s" | "iq3s" => Some(Self::Iq3S),
            "iq1_m" | "iq1m" => Some(Self::Iq1M),
            "q2" | "q2_0" => Some(Self::Q2),
            "q4_k" | "q4k" => Some(Self::Q4K),
            "q5_k" | "q5k" => Some(Self::Q5K),
            "q6_k" | "q6k" => Some(Self::Q6K),
            "q4" | "q4_0" => Some(Self::Q4),
            "q4_zp" | "q4zp" => Some(Self::Q4Zp),
            "q8" | "q8_0" => Some(Self::Q8),
            _ => None,
        }
    }

    pub fn descriptor(self) -> DTypeDescriptor {
        match self {
            Self::Bool => DTypeDescriptor::portable(ComputeDType::Boolean),
            Self::U8 => DTypeDescriptor::portable(ComputeDType::UInt8),
            Self::I8 => DTypeDescriptor::portable(ComputeDType::SInt8),
            Self::U16 => DTypeDescriptor::portable(ComputeDType::UInt16),
            Self::I16 => DTypeDescriptor::portable(ComputeDType::SInt16),
            Self::U32 => DTypeDescriptor::portable(ComputeDType::UInt32),
            Self::I32 => DTypeDescriptor::portable(ComputeDType::SInt32),
            Self::U64 => DTypeDescriptor::portable(ComputeDType::UInt64),
            Self::I64 => DTypeDescriptor::portable(ComputeDType::SInt64),
            Self::F16 => DTypeDescriptor::portable(ComputeDType::Float16),
            Self::Bf16 => DTypeDescriptor::portable(ComputeDType::BrainFloat16),
            Self::F8E4M3Fn => DTypeDescriptor::ProviderSpecific {
                id: "fp8-e4m3fn".into(),
                size_bytes: 1,
            },
            Self::F32 => DTypeDescriptor::portable(ComputeDType::Float32),
            Self::F64 => DTypeDescriptor::portable(ComputeDType::Float64),
            Self::Q2K
            | Self::Q3K
            | Self::Iq4Nl
            | Self::Iq4Xs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq1M
            | Self::Q2 => DTypeDescriptor::ProviderSpecific {
                id: String::new(),
                size_bytes: 1,
            },
            Self::Q4K => DTypeDescriptor::ProviderSpecific {
                id: String::new(),
                size_bytes: 1,
            },
            Self::Q5K => DTypeDescriptor::ProviderSpecific {
                id: String::new(),
                size_bytes: 1,
            },
            Self::Q6K => DTypeDescriptor::ProviderSpecific {
                id: String::new(),
                size_bytes: 1,
            },
            Self::Q4 | Self::Q4Zp | Self::Q8 => DTypeDescriptor::ProviderSpecific {
                id: String::new(),
                size_bytes: 1,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ModelQuantizationFormat {
    GgufQ2K,
    GgufQ3K,
    GgufIq4Nl,
    GgufIq4Xs,
    GgufIq2Xxs,
    GgufIq2Xs,
    GgufIq2S,
    GgufIq3Xxs,
    GgufIq3S,
    GgufIq1M,
    /// Strata's `Q2_0` (`ggml_type` 42): 64 elements per 18-byte block,
    /// paired with [`ModelDType::Q2`].
    GgufQ2,
    GgufQ4K,
    GgufQ5K,
    GgufQ6K,
    /// GGUF's `Q4_0` block quantization (`ggml_type` 2): 32 elements per
    /// 18-byte block (2-byte `f16` scale + sixteen bytes of 4-bit quants),
    /// paired with [`ModelDType::Q4`].
    GgufQ4,
    /// GGUF's `Q8_0` block quantization (`ggml_type` 8): 32 elements per
    /// 34-byte block (2-byte `f16` scale + 32 `i8` quants). Paired with
    /// [`ModelDType::Q8`], which `ModelDType::parse` already accepts under
    /// `"q8"`/`"q8_0"`; this variant was missing even though that dtype
    /// existed, found while implementing `formats/gguf`'s real parser
    /// (`implement-model-format-parsers`).
    GgufQ8,
    Gptq,
    Awq,
    BitsAndBytes,
}

impl ModelQuantizationFormat {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "gguf-q2-k" | "q2_k" => Some(Self::GgufQ2K),
            "gguf-q3-k" | "q3_k" => Some(Self::GgufQ3K),
            "gguf-iq4-nl" | "iq4_nl" => Some(Self::GgufIq4Nl),
            "gguf-iq4-xs" | "iq4_xs" => Some(Self::GgufIq4Xs),
            "gguf-iq2-xxs" | "iq2_xxs" => Some(Self::GgufIq2Xxs),
            "gguf-iq2-xs" | "iq2_xs" => Some(Self::GgufIq2Xs),
            "gguf-iq2-s" | "iq2_s" => Some(Self::GgufIq2S),
            "gguf-iq3-xxs" | "iq3_xxs" => Some(Self::GgufIq3Xxs),
            "gguf-iq3-s" | "iq3_s" => Some(Self::GgufIq3S),
            "gguf-iq1-m" | "iq1_m" => Some(Self::GgufIq1M),
            "gguf-q2-0" | "q2_0" => Some(Self::GgufQ2),
            "gguf-q4-k" | "q4_k" => Some(Self::GgufQ4K),
            "gguf-q5-k" | "q5_k" => Some(Self::GgufQ5K),
            "gguf-q6-k" | "q6_k" => Some(Self::GgufQ6K),
            "gguf-q4-0" | "q4_0" => Some(Self::GgufQ4),
            "gguf-q8-0" | "q8_0" => Some(Self::GgufQ8),
            "gptq" => Some(Self::Gptq),
            "awq" => Some(Self::Awq),
            "bitsandbytes" | "bnb" => Some(Self::BitsAndBytes),
            _ => None,
        }
    }

    /// Its short name, which [`Self::parse`] reads back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GgufQ2K => "q2_k",
            Self::GgufQ3K => "q3_k",
            Self::GgufIq4Nl => "iq4_nl",
            Self::GgufIq4Xs => "iq4_xs",
            Self::GgufIq2Xxs => "iq2_xxs",
            Self::GgufIq2Xs => "iq2_xs",
            Self::GgufIq2S => "iq2_s",
            Self::GgufIq3Xxs => "iq3_xxs",
            Self::GgufIq3S => "iq3_s",
            Self::GgufIq1M => "iq1_m",
            Self::GgufQ2 => "q2_0",
            Self::GgufQ4K => "q4_k",
            Self::GgufQ5K => "q5_k",
            Self::GgufQ6K => "q6_k",
            Self::GgufQ4 => "q4_0",
            Self::GgufQ8 => "q8_0",
            Self::Gptq => "gptq",
            Self::Awq => "awq",
            Self::BitsAndBytes => "bitsandbytes",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelQuantization {
    pub format: ModelQuantizationFormat,
    pub group_size: Option<u32>,
    pub block_size: Option<u32>,
    pub scale_dtype: Option<ModelDType>,
    pub zero_point_dtype: Option<ModelDType>,
    pub per_channel: bool,
    pub workspace_bytes: Option<u64>,
    pub required_capabilities: Vec<CapabilityBinding>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelGenerationDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub max_tokens: Option<u32>,
    pub stop_tokens: Vec<String>,
    pub repetition_penalty: Option<f32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelAdapterCompatibility {
    pub target_architecture: String,
    pub base_model: ModelName,
    pub dtype: Option<ModelDType>,
    pub rank: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelLicenseMetadata {
    pub identifier: String,
    pub url: Option<String>,
    pub usage_restrictions: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct ModelProvenance {
    pub source_repository: Option<String>,
    pub source_model_id: Option<String>,
    pub conversion_tool: Option<String>,
    pub conversion_timestamp: Option<String>,
    pub builder: Option<String>,
    pub commit_digest: Option<String>,
    pub publisher: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelSignature {
    pub kind: String,
    /// The signing key's fingerprint (see [`key_id_for`]). `None`
    /// alongside `signature: None` is the non-authoritative placeholder
    /// shape.
    pub key_id: Option<String>,
    pub digest: ModelDigest,
    /// The raw Ed25519 signature bytes, present only for a real,
    /// verifiable signature.
    pub signature: Option<[u8; 64]>,
}

impl ModelSignature {
    /// Converts this entry into a [`SignatureRecord`] suitable for
    /// [`verify_signature`], when it carries both a key id and signature
    /// bytes.
    fn as_signature_record(&self) -> Option<SignatureRecord> {
        Some(SignatureRecord::new(
            self.key_id.clone()?,
            self.signature?,
            self.digest.value.clone(),
        ))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelArtifactSource {
    LocalPath(PathBuf),
    LocalCache(String),
    ClientProvided(String),
    Registry(String),
    HuggingFace(String),
    Oci(String),
    Tachyon(String),
}

/// Which on-disk bundle shape a Model Artifact is packaged as -- a Hugging
/// Face-style directory (`config.json`, `tokenizer.json`, separate weight
/// files) versus a single self-contained GGUF container. Orthogonal to
/// [`ModelArtifactSource`] (provenance -- where the bytes came from, not
/// what shape they are): the same source kind can carry either format.
///
/// astorise/Magnetar#75: this used to be *detected* at load time by
/// checking whether a well-known filename (`model.gguf`) exists next to
/// the bundle -- a filesystem heuristic a caller had no way to override or
/// make an ingestor's format selection explicit about. It is now a
/// declared, static compatibility property: every [`ModelManifest`]
/// carries its own `artifact_format`, and a production bundle declares it
/// explicitly via a small sidecar file (see
/// `crate::read_declared_artifact_format`)
/// rather than Magnetar inferring it. Extensible: a future third format
/// adds a variant here, not a new filesystem check.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ArtifactFormat {
    HuggingFace,
    Gguf,
}

impl ArtifactFormat {
    /// The stable, lowercase string form used in both the declared-format
    /// sidecar file and a Component manifest's own
    /// `compatibility.artifact_formats` list (astorise/Magnetar#75) --
    /// the same string on both sides of the compatibility check.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::HuggingFace => "huggingface",
            Self::Gguf => "gguf",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "huggingface" => Some(Self::HuggingFace),
            "gguf" => Some(Self::Gguf),
            _ => None,
        }
    }
}

impl fmt::Display for ArtifactFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelComponentRequirement {
    pub role: String,
    pub capability: Option<CapabilityBinding>,
    pub artifact: Option<ComponentArtifactReference<'static>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelManifest {
    pub schema_version: u64,
    pub id: ModelArtifactId,
    pub architecture: ModelArchitecture,
    pub parts: BTreeMap<String, ModelArtifactPart>,
    pub storage_dtype: Option<ModelDType>,
    pub compute_dtype: Option<ModelDType>,
    pub supported_compute_dtypes: BTreeSet<ModelDType>,
    pub tensors: Vec<ModelTensorMetadata>,
    pub tokenizer: Option<String>,
    pub tokenizer_config: Option<String>,
    pub chat_template: Option<String>,
    pub prompt_template: Option<String>,
    pub generation: Option<ModelGenerationDefaults>,
    pub quantization: Option<ModelQuantization>,
    pub shards: Vec<ModelShard>,
    pub runtime_features: BTreeSet<String>,
    pub memory_features: BTreeSet<String>,
    pub provider_capabilities: Vec<CapabilityBinding>,
    pub component: Option<ModelComponentRequirement>,
    pub license: Option<ModelLicenseMetadata>,
    pub provenance: Option<ModelProvenance>,
    pub signatures: Vec<ModelSignature>,
    pub source: Option<ModelArtifactSource>,
    /// Runtime-authorized normalized model architecture configuration
    /// (`implement-production-qwen-model-loading` Decision 5): the logical
    /// values a configurable Model Component may query through the
    /// versioned model-config Capability (`model-component-graph-contract`)
    /// to produce a production-shaped graph, normalized by ingestion from
    /// source-specific config metadata (e.g. Hugging Face `config.json`)
    /// before Component graph production. `None` for artifacts that carry
    /// no such configuration (every pre-existing fixture manifest).
    pub architecture_config: Option<ModelArchitectureConfig>,
    /// The on-disk bundle shape this Artifact was ingested as
    /// (astorise/Magnetar#75). Every concrete production ingestor stamps
    /// its own known format here (a `GgufIngestor` always produces
    /// [`ArtifactFormat::Gguf`], a `HuggingFaceIngestor` always
    /// [`ArtifactFormat::HuggingFace`]) -- Magnetar never infers it from
    /// filesystem structure. Compared against a registered Component's
    /// `compatibility.artifact_formats` to select/validate the ingestor
    /// path; see `crate::read_declared_artifact_format`
    /// for where a production bundle's declared format is read.
    pub artifact_format: ArtifactFormat,
}

/// See [`ModelManifest::architecture_config`]. Deliberately narrow: only
/// the specific architecture-shaped fields a Model Component needs to
/// derive weight names/shapes and graph structure -- never raw JSON,
/// arbitrary annotation maps, a file path, raw weight bytes, or
/// Provider/Device identity (Decision 6's Capability boundary).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelArchitectureConfig {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u64,
    pub vocab_size: u64,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub rope_scaling_factor: Option<f32>,
    /// Per-frequency RoPE scaling the checkpoint declares (e.g. Hugging
    /// Face `rope_scaling.rope_type = "llama3"`), exposed to the Model
    /// Component through `model-config`'s `rope-scaling` (`1.4.0`). The
    /// Component, not the Runtime, turns it into `rope` node attributes.
    pub rope_frequency_scaling: Option<RopeFrequencyScaling>,
    /// Per-layer RoPE selection. `true` rotates Q/K and `false` leaves
    /// them position-independent; `None` leaves the choice to the model
    /// component's documented baseline. Exposed by model-config 1.9.0.
    pub rope_layers: Option<Vec<bool>>,
    /// Checkpoint-declared MLP activation, normalized by ingestion. `None`
    /// means unknown, not an implicit SiLU choice. Exposed by model-config
    /// 1.8.0 so Components can reject unsupported activations.
    pub hidden_activation: Option<String>,
    pub tie_word_embeddings: bool,
    /// Whether `self_attn.{q,k,v}_proj` carry an additive bias term, a real
    /// Hugging Face Qwen2/2.5 architectural default (not `config.json`-
    /// declared -- every Qwen2-family checkpoint has it, driven by the
    /// model class itself). `o_proj`/MLP/`lm_head` never carry bias in this
    /// baseline.
    pub attention_bias: bool,
    /// The routed mixture of experts every decoder layer's MLP is, when the
    /// checkpoint declares one (`execute-and-cache-moe-experts` F02),
    /// exposed to the Model Component through `model-config`'s
    /// `mixture-of-experts` (`1.5.0`).
    pub mixture_of_experts: Option<MixtureOfExpertsConfig>,
    /// One entry per decoder layer when the layers differ (sliding vs.
    /// full attention, per-layer head width, shared KV, ...), exposed to
    /// the Model Component through `model-config`'s `layer-layout`
    /// (`1.6.0`). `None` when every layer is described by the fields above.
    pub layer_layout: Option<Vec<LayerSpec>>,
    /// `cap * tanh(logits / cap)` applied to the logits (`model-config`'s
    /// `options`, `1.6.0`).
    pub final_logit_softcapping: Option<f64>,
    /// Width of the per-layer input embeddings, if the checkpoint has them
    /// (`model-config`'s `options`, `1.6.0`).
    pub per_layer_input_size: Option<u32>,
    /// Multi-head latent attention, when every layer's attention is one
    /// (`model-config`'s `multi-head-latent-attention`, `1.7.0`). `head_dim`
    /// is then the query/key head width, `qk_nope_head_dim +
    /// qk_rope_head_dim`.
    pub latent_attention: Option<LatentAttentionConfig>,
    /// Which decoder layers' MLP is `mixture_of_experts`, one entry per layer
    /// (`model-config`'s `mixture-of-experts-layers`, `1.7.0`); the others
    /// are dense, `intermediate_size` wide. `None`: every layer, when the
    /// checkpoint declares a mixture of experts.
    pub moe_layers: Option<Vec<bool>>,
    /// How tokens are routed to `mixture_of_experts`' experts
    /// (`model-config`'s `expert-routing`, `1.7.0`). `None`: a softmax over
    /// every expert, no groups, weights unscaled, no selection bias, and a
    /// gated shared expert when the mixture declares one.
    pub expert_routing: Option<ExpertRoutingConfig>,
    /// Gated-delta linear attention layers of a hybrid decoder
    /// (`model-config`'s `linear-attention`, `1.13.0`,
    /// `support-qwen38-flash-next`). `None`: every layer is full attention.
    pub linear_attention: Option<LinearAttentionConfig>,
    /// The scale of every decoder RMSNorm is `norm_weight_offset + weight`
    /// (`model-config`'s `decoder-variants`, `1.13.0`): Qwen3.5's
    /// zero-centered norms use 1. `None` means 0.
    pub norm_weight_offset: Option<f64>,
    /// Each attention head's query projection is followed by a gate of the
    /// same width, and the attention output is multiplied by the gate's
    /// sigmoid (`decoder-variants`, `1.13.0`).
    pub attention_output_gate: bool,
    /// Residual streams, n-gram embeddings, token selection and the linear
    /// layers' gate activation (`model-config` `1.14.0`,
    /// `support-qwen38-flash-next`). Every form is absent by default.
    pub decoder_extensions: DecoderExtensions,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

/// Optional decoder forms exposed by separate `model-config` functions. A
/// Component that does not read a declared form is refused instead of running
/// without it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecoderExtensions {
    /// The decoder carries several residual streams mixed by learned gates
    /// (`hyper-connections`).
    pub hyper_connections: Option<HyperConnectionConfig>,
    /// Hashed n-gram embeddings added in some layers (`ngram-embeddings`).
    pub ngram_embeddings: Option<NgramEmbeddingConfig>,
    /// Full-attention layers read the keys a token indexer selects
    /// (`token-selection`).
    pub token_selection: Option<TokenSelectionConfig>,
    /// The linear-attention layers' output gate is `sigmoid` instead of
    /// `silu` (`linear-attention-gate`).
    pub sigmoid_linear_gate: bool,
    /// Ordered Mamba-2, attention and MLP blocks with explicit mixer geometry
    /// (`mamba2-hybrid`, model-config 1.15.0).
    pub mamba2_hybrid: Option<Mamba2HybridConfig>,
    /// Ordered Mamba-3/differential-attention layers with geodesic residuals
    /// (`geodesic-hybrid`, model-config 1.18.0).
    pub geodesic_hybrid: Option<GeodesicHybridConfig>,
    /// The linear-attention layers' value heads are stored in llama.cpp's
    /// tiled order (every per-head tensor, and the output matrix's columns):
    /// value head `v` reads key head `v % key_heads`. A property of the
    /// checkpoint, not of the model, so it is not in `model-config`: the
    /// Runtime puts `value_head_order = "tiled"` on the Component's
    /// `gated-delta-mixer` nodes itself, and it is not a declared form a
    /// Component must read ([`Self::is_declared`] leaves it out).
    pub tiled_value_heads: bool,
}

impl DecoderExtensions {
    /// Whether any form is declared.
    pub fn is_declared(&self) -> bool {
        self.hyper_connections.is_some()
            || self.ngram_embeddings.is_some()
            || self.token_selection.is_some()
            || self.sigmoid_linear_gate
            || self.mamba2_hybrid.is_some()
            || self.geodesic_hybrid.is_some()
    }
}

/// One block in an ordered hybrid decoder. A block has its own residual
/// update; these variants do not imply another attention or MLP sublayer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HybridDecoderBlock {
    Mamba2,
    Attention,
    DenseMlp,
    RoutedMoe,
}

/// Configuration for portable Mamba-2 mixer blocks in a hybrid decoder.
/// Attention position handling and expert routing remain explicit in the
/// architecture's `rope_layers`, `mixture_of_experts` and `expert_routing`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba2HybridConfig {
    pub layers: Vec<HybridDecoderBlock>,
    pub heads: u32,
    pub head_dim: u64,
    pub groups: u32,
    pub state_dim: u64,
    pub conv_kernel: u32,
    pub epsilon: f64,
    /// Inference-time lower limit, not the checkpoint's initializer bound.
    pub dt_min: f64,
    /// `None` means no inference-time upper clamp.
    pub dt_max: Option<f64>,
    pub conv_bias: bool,
    pub linear_bias: bool,
}

/// A layer's mixer in the geodesic hybrid decoder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeodesicHybridMixer {
    Mamba3,
    DifferentialTpa,
}

/// Geometry and numerics of the supported Mamba-3 mixer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mamba3MixerConfig {
    pub heads: u32,
    pub head_dim: u64,
    pub groups: u32,
    pub rank: u32,
    pub state_dim: u64,
    pub angles: u64,
    pub epsilon: f64,
    pub decay_floor: f64,
    pub zero_centered_norm: bool,
}

/// Geometry and numerics of finite-window differential TPA attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialTpaConfig {
    pub query_heads: u32,
    pub signal_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u64,
    pub rank: u32,
    pub epsilon: f64,
    pub zero_centered_norm: bool,
    pub score_scale: f64,
    pub softcap: f64,
    pub window_left: u64,
    pub round_bfloat16: bool,
}

/// Activation of a differential-attention output gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DifferentialGateActivation {
    Silu,
    Sigmoid,
}

/// Optional elementwise gate before the attention mixer projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialOutputGate {
    pub activation: DifferentialGateActivation,
    pub offset: f64,
}

/// Explicit model-config 1.18 geodesic hybrid decoder form.
#[derive(Clone, Debug, PartialEq)]
pub struct GeodesicHybridConfig {
    pub layers: Vec<GeodesicHybridMixer>,
    pub mamba3: Mamba3MixerConfig,
    pub attention: DifferentialTpaConfig,
    pub attention_gate: Option<DifferentialOutputGate>,
    pub routed_input_size: u64,
    pub embedding_l2_epsilon: f64,
    pub max_positions: u64,
}

/// `model-config`'s `hyper-connection-config` (`1.14.0`): the embedding is
/// repeated `streams` times along the feature axis and every block reads a
/// learned mix of the streams and writes back to each through a gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HyperConnectionConfig {
    /// Residual streams (`hc_count`).
    pub streams: u32,
    /// Rank of the low-rank input mixer.
    pub lowrank: u32,
}

/// `model-config`'s `ngram-embedding-config` (`1.14.0`): a per-layer
/// embedding of hashed token n-grams.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NgramEmbeddingConfig {
    /// One entry per decoder layer: `true` where the layer adds its
    /// embedding before its first block.
    pub layers: Vec<bool>,
    /// Width of the concatenated heads' embeddings.
    pub embedding_dim: u64,
    /// Kernel of the dilated depthwise convolution.
    pub conv_kernel: u32,
    /// The largest n-gram order.
    pub ngram_size: u32,
    /// Independently hashed heads per n-gram order.
    pub heads_per_ngram: u32,
    /// Lower bound of each head's prime vocabulary.
    pub vocabulary_base: u64,
    /// The combined vocabulary is padded to a multiple of this.
    pub vocabulary_multiple: u32,
    /// Seed of the hash multipliers.
    pub seed: u64,
    /// The token that delimits segments.
    pub eos_token: u32,
}

/// `model-config`'s `token-selection-config` (`1.14.0`): an indexer picks,
/// for each query, the blocks of keys a full-attention layer reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenSelectionConfig {
    /// Indexer query heads.
    pub heads: u32,
    /// Indexer key heads (1).
    pub key_heads: u32,
    /// Width of an indexer head.
    pub head_dim: u64,
    /// Tokens selected from complete blocks.
    pub budget: u32,
    /// Tokens averaged into one block.
    pub compress_ratio: u32,
}

/// The gated-delta linear attention layers of a hybrid decoder, mirroring
/// `model-config`'s `linear-attention-config` (`1.13.0`). A linear layer
/// mixes tokens with a `gated-delta-mixer` whose convolution and recurrent
/// state are fixed-size; it keeps no KV history.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAttentionConfig {
    /// One entry per decoder layer: `true` for a linear layer, `false` for
    /// a full-attention layer.
    pub layers: Vec<bool>,
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_head_dim: u64,
    pub value_head_dim: u64,
    pub conv_kernel: u32,
}

impl LinearAttentionConfig {
    /// Whether `layer` is a linear (gated-delta) layer.
    pub fn is_linear(&self, layer: usize) -> bool {
        self.layers.get(layer).copied().unwrap_or(false)
    }
}

/// One decoder layer's geometry, mirroring `model-config`'s `layer-spec`
/// record (`1.6.0`). Family-neutral: it describes what differs between
/// layers, derived by the Runtime from the checkpoint's configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSpec {
    /// Look-back window in tokens; `None` attends over the whole context.
    pub sliding_window: Option<u32>,
    /// Width of one attention head in this layer.
    pub head_dim: u64,
    /// Key/value heads in this layer.
    pub num_key_value_heads: u32,
    /// RoPE base of this layer.
    pub rope_theta: f64,
    /// Fraction of each head that is rotated; `None` rotates all of it.
    pub partial_rotary_factor: Option<f64>,
    /// The layer has no value projection: V is derived from the raw key
    /// projection.
    pub value_from_key: bool,
    /// The earlier layer whose K/V this layer attends over instead of
    /// computing its own.
    pub kv_source_layer: Option<u32>,
    /// Width of the layer's dense feed-forward.
    pub intermediate_size: u64,
}

/// A decoder MLP made of routed experts, mirroring `model-config`'s
/// `moe-config` record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MixtureOfExpertsConfig {
    /// Routed experts per layer.
    pub experts: u32,
    /// Experts each token is routed to.
    pub experts_per_token: u32,
    /// Each routed expert's intermediate size.
    pub expert_intermediate_size: u64,
    /// The always-active shared expert's intermediate size, if any.
    pub shared_expert_intermediate_size: Option<u64>,
    /// Whether the chosen experts' probabilities are renormalized to sum
    /// to one.
    pub normalize_top_k: bool,
}

/// A per-frequency RoPE scaling scheme, mirroring `model-config`'s
/// `rope-frequency-scaling` variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeFrequencyScaling {
    /// Wavelength-banded scaling (Hugging Face `rope_type = "llama3"`).
    Banded(crate::operator::RopeBandedFrequencyScaling),
    /// YaRN (`1.7.0`): the `rope` attributes, plus the `mscale_all_dim` a
    /// Model Component may fold into its attention scale.
    Yarn {
        scaling: crate::operator::RopeYarnFrequencyScaling,
        mscale_all_dim: Option<f64>,
    },
}

impl RopeFrequencyScaling {
    /// The `frequency_scaling` attribute value a `rope` node carries for
    /// this scheme.
    pub fn attribute_value(&self) -> &'static str {
        match self {
            Self::Banded(_) => crate::operator::RopeBandedFrequencyScaling::ATTRIBUTE_VALUE,
            Self::Yarn { .. } => crate::operator::RopeYarnFrequencyScaling::ATTRIBUTE_VALUE,
        }
    }
}

/// Multi-head latent attention's geometry, mirroring `model-config`'s
/// `mla-config` record (`1.7.0`). Queries come from a low-rank projection
/// when `q_lora_rank` is set; keys and values from a `kv_lora_rank`-wide
/// latent. Each query/key head is `qk_nope_head_dim` position-independent
/// values followed by `qk_rope_head_dim` rotated ones, the rotated key part
/// being one head shared by every head; each value head is `v_head_dim`
/// wide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentAttentionConfig {
    pub q_lora_rank: Option<u32>,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u64,
    pub qk_rope_head_dim: u64,
    pub v_head_dim: u64,
    /// Epsilon for the query/KV latent bottleneck norms when it differs
    /// from the decoder-wide norm. `None` retains the previous contract.
    pub norm_eps: Option<f64>,
}

/// How router logits become expert scores (`expert-scoring`, `1.7.0`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertScoring {
    Softmax,
    Sigmoid,
}

/// How a group of experts is scored for group-limited routing
/// (`expert-group-score`, `1.7.0`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertGroupScore {
    /// Its best expert's score.
    Max,
    /// The sum of its two best experts' scores.
    TopTwoSum,
}

/// Group-limited routing (`expert-groups`, `1.7.0`): the experts form
/// `count` equal groups, and a token's experts come from its `per_token`
/// best groups only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertGroups {
    pub count: u32,
    pub per_token: u32,
    pub score: ExpertGroupScore,
}

/// How tokens are routed to the experts, mirroring `model-config`'s
/// `expert-routing` record (`1.7.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertRoutingConfig {
    pub scoring: ExpertScoring,
    pub groups: Option<ExpertGroups>,
    /// The factor on the chosen experts' combination weights.
    pub routed_scaling_factor: f64,
    /// A per-expert bias added to the scores to choose the experts, not to
    /// weight them.
    pub selection_bias: bool,
    /// Explicit selected-score normalization, including top-1 behavior.
    /// `None` retains the older Component contract's behavior. A declared
    /// value must be read through `expert-normalization` (model-config 1.10).
    pub normalization: Option<ExpertNormalization>,
    /// Whether the shared expert's output passes through a sigmoid gate.
    pub shared_expert_gated: bool,
}

/// When the selected expert scores are renormalized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertNormalization {
    Never,
    MultipleExperts,
    Always,
}

impl ModelArchitectureConfig {
    /// The `1.14.0` forms' structural constraints.
    fn validate_decoder_extensions(&self) -> Result<(), ModelArtifactError> {
        let invalid = |message: String| ModelArtifactError::InvalidManifest { message };
        let extensions = &self.decoder_extensions;
        if extensions.tiled_value_heads && self.linear_attention.is_none() {
            return Err(invalid(
                "tiled value heads need linear-attention layers to apply to".into(),
            ));
        }
        if let Some(connections) = extensions.hyper_connections
            && (connections.streams < 2 || connections.lowrank == 0)
        {
            return Err(invalid(format!(
                "hyper-connections need at least two streams and a positive rank, got {} and {}",
                connections.streams, connections.lowrank
            )));
        }
        if let Some(ngram) = &extensions.ngram_embeddings {
            let heads =
                u64::from(ngram.ngram_size.saturating_sub(1)) * u64::from(ngram.heads_per_ngram);
            if ngram.layers.len() != self.num_hidden_layers as usize
                || heads == 0
                || ngram.embedding_dim == 0
                || ngram.embedding_dim % heads != 0
                || ngram.conv_kernel == 0
                || ngram.vocabulary_multiple == 0
            {
                return Err(invalid(format!(
                    "n-gram embeddings need one entry per layer and an embedding width \
                     divisible by their {heads} heads, got {} entries and width {}",
                    ngram.layers.len(),
                    ngram.embedding_dim
                )));
            }
        }
        if let Some(selection) = extensions.token_selection
            && (selection.heads == 0
                || selection.key_heads != 1
                || selection.head_dim == 0
                || selection.budget == 0
                || selection.compress_ratio == 0
                || selection.budget % selection.compress_ratio != 0)
        {
            return Err(invalid(format!(
                "token selection needs one key head and a budget divisible by the block \
                 size, got {} key head(s), budget {}, block {}",
                selection.key_heads, selection.budget, selection.compress_ratio
            )));
        }
        if let Some(hybrid) = &extensions.mamba2_hybrid {
            const MAX_ELEMENTS: u64 = 67_108_864;
            let finite_f32 = |value: f64| value.is_finite() && (value as f32).is_finite();
            let inner = u64::from(hybrid.heads).checked_mul(hybrid.head_dim);
            let grouped = u64::from(hybrid.groups).checked_mul(hybrid.state_dim);
            let channels = inner.and_then(|inner| {
                grouped.and_then(|grouped| grouped.checked_mul(2)?.checked_add(inner))
            });
            let projection = inner.and_then(|inner| {
                channels.and_then(|channels| {
                    inner
                        .checked_add(channels)?
                        .checked_add(u64::from(hybrid.heads))
                })
            });
            let bounded = |value: Option<u64>| value.is_some_and(|n| n > 0 && n <= MAX_ELEMENTS);
            let geometry_valid = hybrid.layers.len() == self.num_hidden_layers as usize
                && hybrid.layers.contains(&HybridDecoderBlock::Mamba2)
                && hybrid.heads > 0
                && hybrid.groups > 0
                && hybrid.heads.is_multiple_of(hybrid.groups)
                && hybrid.head_dim > 0
                && hybrid.state_dim > 0
                && hybrid.conv_kernel > 0
                && bounded(inner)
                && bounded(grouped)
                && bounded(channels)
                && bounded(projection)
                && bounded(projection.and_then(|n| n.checked_mul(self.hidden_size)))
                && bounded(inner.and_then(|n| n.checked_mul(hybrid.state_dim)))
                && bounded(channels.and_then(|n| n.checked_mul(u64::from(hybrid.conv_kernel))))
                && finite_f32(hybrid.epsilon)
                && (hybrid.epsilon as f32) > 0.0
                && finite_f32(hybrid.dt_min)
                && hybrid.dt_min >= 0.0
                && hybrid.dt_max.is_none_or(|max| {
                    finite_f32(max)
                        && max >= hybrid.dt_min
                        && (max as f32) >= (hybrid.dt_min as f32)
                });
            if !geometry_valid {
                return Err(invalid(
                    "invalid ordered Mamba-2 hybrid geometry or inference limits".into(),
                ));
            }
            let has_attention = hybrid.layers.contains(&HybridDecoderBlock::Attention);
            if (has_attention && self.rope_layers.is_none())
                || self.rope_layers.as_ref().is_some_and(|rope| {
                    rope.len() != hybrid.layers.len()
                        || rope.iter().zip(&hybrid.layers).any(|(&enabled, layer)| {
                            enabled && *layer != HybridDecoderBlock::Attention
                        })
                })
            {
                return Err(invalid(
                    "hybrid attention requires explicit, layer-compatible position encoding".into(),
                ));
            }
            let moe_layers: Vec<_> = hybrid
                .layers
                .iter()
                .map(|layer| *layer == HybridDecoderBlock::RoutedMoe)
                .collect();
            let has_moe = moe_layers.contains(&true);
            if (has_moe
                && (self.mixture_of_experts.is_none()
                    || self.expert_routing.is_none()
                    || self.moe_layers.as_ref() != Some(&moe_layers)))
                || (!has_moe && (self.mixture_of_experts.is_some() || self.moe_layers.is_some()))
            {
                return Err(invalid(
                    "hybrid expert blocks require matching explicit expert layers and routing"
                        .into(),
                ));
            }
            if hybrid.layers.iter().any(|layer| {
                matches!(
                    layer,
                    HybridDecoderBlock::DenseMlp | HybridDecoderBlock::RoutedMoe
                )
            }) && self.hidden_activation.is_none()
            {
                return Err(invalid(
                    "hybrid MLP blocks require an explicit activation".into(),
                ));
            }
            if self.linear_attention.is_some()
                || self.latent_attention.is_some()
                || self.layer_layout.is_some()
                || self.attention_output_gate
                || self.norm_weight_offset.is_some_and(|offset| offset != 0.0)
                || extensions.hyper_connections.is_some()
                || extensions.ngram_embeddings.is_some()
                || extensions.token_selection.is_some()
                || extensions.sigmoid_linear_gate
            {
                return Err(invalid(
                    "unsupported combination with an ordered Mamba-2 hybrid decoder".into(),
                ));
            }
        }
        if let Some(hybrid) = &extensions.geodesic_hybrid {
            self.validate_geodesic_hybrid(hybrid)?;
        }
        Ok(())
    }

    /// Validate the geometry and explicit semantics of model-config 1.18.
    fn validate_geodesic_hybrid(
        &self,
        hybrid: &GeodesicHybridConfig,
    ) -> Result<(), ModelArtifactError> {
        const MAX_ELEMENTS: u64 = 67_108_864;
        const MAX_POSITIONS: u64 = 1 << 24;
        let invalid = |message: &str| ModelArtifactError::InvalidManifest {
            message: message.into(),
        };
        let positive_f32 =
            |value: f64| value.is_finite() && (value as f32).is_finite() && (value as f32) > 0.0;
        let finite_f32 = |value: f64| value.is_finite() && (value as f32).is_finite();
        let product = |dimensions: &[u64]| {
            dimensions.iter().try_fold(1u64, |value, &dimension| {
                value
                    .checked_mul(dimension)
                    .filter(|&value| dimension > 0 && value <= MAX_ELEMENTS)
            })
        };
        let mamba = hybrid.mamba3;
        let attention = hybrid.attention;
        let inner = u64::from(mamba.heads).checked_mul(mamba.head_dim);
        let projection = mamba
            .head_dim
            .checked_mul(2)
            .and_then(|width| width.checked_add(3))
            .and_then(|width| width.checked_mul(u64::from(mamba.heads)));
        let dynamic = u64::from(mamba.groups)
            .checked_mul(u64::from(mamba.rank))
            .and_then(|width| width.checked_mul(mamba.state_dim))
            .and_then(|width| width.checked_mul(2))
            .and_then(|width| width.checked_add(mamba.angles));
        let valid_mamba = mamba.heads > 0
            && mamba.groups == 1
            && mamba.rank > 0
            && mamba.head_dim > 0
            && mamba.state_dim > 0
            && mamba.state_dim.is_multiple_of(2)
            && mamba.angles > 0
            && mamba.angles == mamba.state_dim / 4
            && self.hidden_size.checked_mul(2) == inner
            && projection
                .and_then(|width| product(&[self.hidden_size, width]))
                .is_some()
            && dynamic
                .and_then(|width| product(&[self.hidden_size, width]))
                .is_some()
            && product(&[u64::from(mamba.heads), mamba.head_dim, mamba.state_dim]).is_some()
            && product(&[
                u64::from(mamba.rank),
                u64::from(mamba.heads),
                mamba.state_dim,
            ])
            .is_some()
            && product(&[
                u64::from(mamba.rank),
                u64::from(mamba.heads),
                mamba.head_dim,
            ])
            .is_some()
            && inner
                .and_then(|width| product(&[self.hidden_size, width]))
                .is_some()
            && positive_f32(mamba.epsilon)
            && positive_f32(mamba.decay_floor);
        let query = u64::from(attention.query_heads).checked_mul(attention.head_dim);
        let signal = u64::from(attention.signal_heads).checked_mul(attention.head_dim);
        let a = u64::from(attention.kv_heads).checked_mul(u64::from(attention.rank));
        let b = u64::from(attention.rank).checked_mul(attention.head_dim);
        let valid_attention = attention.kv_heads > 0
            && attention.signal_heads > 0
            && attention.signal_heads.is_multiple_of(attention.kv_heads)
            && attention.signal_heads.checked_add(attention.kv_heads)
                == Some(attention.query_heads)
            && attention.query_heads == self.num_attention_heads
            && attention.kv_heads == self.num_key_value_heads
            && attention.head_dim == self.head_dim
            && attention.head_dim > 0
            && attention.rank > 0
            && [query, signal, a, b, Some(u64::from(attention.kv_heads))]
                .into_iter()
                .all(|width| {
                    width
                        .and_then(|width| product(&[self.hidden_size, width]))
                        .is_some()
                })
            && product(&[u64::from(attention.kv_heads), attention.head_dim]).is_some()
            && positive_f32(attention.epsilon)
            && positive_f32(attention.score_scale)
            && finite_f32(attention.softcap)
            && attention.softcap >= 0.0
            && (attention.softcap == 0.0 || (attention.softcap as f32) > 0.0)
            // ComponentValue carries WIT u64 values through a signed i64.
            && i64::try_from(attention.window_left).is_ok()
            && hybrid
                .attention_gate
                .is_none_or(|gate| finite_f32(gate.offset));
        if hybrid.layers.len() != self.num_hidden_layers as usize
            || hybrid.routed_input_size == 0
            || product(&[self.hidden_size, hybrid.routed_input_size]).is_none()
            || self.mixture_of_experts.is_none_or(|moe| {
                product(&[hybrid.routed_input_size, moe.expert_intermediate_size]).is_none()
            })
            || !positive_f32(hybrid.embedding_l2_epsilon)
            || hybrid.max_positions == 0
            || hybrid.max_positions > MAX_POSITIONS
            || !valid_mamba
            || !valid_attention
        {
            return Err(invalid(
                "invalid geodesic hybrid geometry or numerical limits",
            ));
        }
        if self
            .expert_routing
            .is_none_or(|routing| routing.normalization.is_none())
            || self.hidden_activation.is_none()
            || self.moe_layers.as_ref().is_some_and(|layers| {
                layers.len() != hybrid.layers.len() || layers.iter().any(|enabled| !enabled)
            })
        {
            return Err(invalid(
                "geodesic hybrid layers require explicit expert routing, normalization and activation",
            ));
        }
        let extensions = &self.decoder_extensions;
        if self.attention_bias
            || self.attention_output_gate
            || self.linear_attention.is_some()
            || self.latent_attention.is_some()
            || self.layer_layout.is_some()
            || self
                .rope_layers
                .as_ref()
                .is_some_and(|layers| layers.iter().any(|&v| v))
            || self.rope_frequency_scaling.is_some()
            || self.rope_scaling_factor.is_some()
            || self.final_logit_softcapping.is_some()
            || self.per_layer_input_size.is_some()
            || self.norm_weight_offset.is_some_and(|offset| offset != 0.0)
            || extensions.mamba2_hybrid.is_some()
            || extensions.hyper_connections.is_some()
            || extensions.ngram_embeddings.is_some()
            || extensions.token_selection.is_some()
            || extensions.sigmoid_linear_gate
        {
            return Err(invalid(
                "unsupported combination with a geodesic hybrid decoder",
            ));
        }
        Ok(())
    }

    /// Structural consistency checks independent of any concrete tensor
    /// inventory (Decision 5's "Runtime validates generic structural
    /// constraints"): every count must be non-zero, `num_attention_heads`
    /// must be an exact multiple of `num_key_value_heads` (GQA/MQA
    /// requires whole-group division), and `head_dim * num_attention_heads`
    /// must not overflow `u64`. Qwen-specific semantics are validated
    /// separately by the Qwen Component itself.
    pub fn validate(&self) -> Result<(), ModelArtifactError> {
        if let Some(layers) = &self.rope_layers
            && layers.len() != self.num_hidden_layers as usize
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!(
                    "RoPE layer selection has {} entries for {} layers",
                    layers.len(),
                    self.num_hidden_layers
                ),
            });
        }
        self.validate_decoder_extensions()?;
        if let Some(activation) = self.hidden_activation.as_deref()
            && !matches!(
                activation,
                "silu" | "gelu" | "gelu_pytorch_tanh" | "relu" | "relu_squared"
            )
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!("unsupported checkpoint activation '{activation}'"),
            });
        }
        let non_zero = [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers as u64),
            ("num_attention_heads", self.num_attention_heads as u64),
            ("num_key_value_heads", self.num_key_value_heads as u64),
            ("head_dim", self.head_dim),
            ("vocab_size", self.vocab_size),
        ];
        for (field, value) in non_zero {
            if value == 0 {
                return Err(ModelArtifactError::InvalidManifest {
                    message: format!("architecture config field '{field}' must not be zero"),
                });
            }
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: "num_attention_heads must be an exact multiple of num_key_value_heads"
                    .into(),
            });
        }
        self.head_dim
            .checked_mul(self.num_attention_heads as u64)
            .ok_or(ModelArtifactError::SizeOverflow)?;
        if let Some(moe) = &self.mixture_of_experts
            && (moe.experts == 0
                || moe.experts_per_token == 0
                || moe.experts_per_token > moe.experts
                || moe.expert_intermediate_size == 0
                || moe.shared_expert_intermediate_size == Some(0))
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!(
                    "mixture of experts routes {} of {} experts of intermediate size {} (shared {:?})",
                    moe.experts_per_token,
                    moe.experts,
                    moe.expert_intermediate_size,
                    moe.shared_expert_intermediate_size
                ),
            });
        }
        match &self.rope_frequency_scaling {
            Some(RopeFrequencyScaling::Banded(scaling)) => scaling
                .validate()
                .map_err(|message| ModelArtifactError::InvalidManifest { message })?,
            Some(RopeFrequencyScaling::Yarn {
                scaling,
                mscale_all_dim,
            }) => {
                scaling
                    .validate()
                    .map_err(|message| ModelArtifactError::InvalidManifest { message })?;
                if mscale_all_dim.is_some_and(|value| !value.is_finite()) {
                    return Err(ModelArtifactError::InvalidManifest {
                        message: "YaRN mscale_all_dim must be finite".into(),
                    });
                }
            }
            None => {}
        }
        self.validate_latent_attention_and_experts()
            .map_err(|message| ModelArtifactError::InvalidManifest { message })?;
        if let Some(layout) = &self.layer_layout {
            self.validate_layer_layout(layout)
                .map_err(|message| ModelArtifactError::InvalidManifest { message })?;
        }
        if let Some(cap) = self.final_logit_softcapping
            && !(cap.is_finite() && cap > 0.0)
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!("final logit softcapping {cap} must be finite and positive"),
            });
        }
        if self.per_layer_input_size == Some(0) {
            return Err(ModelArtifactError::InvalidManifest {
                message: "per-layer input size must not be zero".into(),
            });
        }
        if let Some(linear) = &self.linear_attention {
            let invalid = linear.layers.len() != self.num_hidden_layers as usize
                || linear.key_heads == 0
                || linear.value_heads == 0
                || !linear.value_heads.is_multiple_of(linear.key_heads)
                || linear.key_head_dim == 0
                || linear.value_head_dim == 0
                || linear.conv_kernel < 2;
            if invalid {
                return Err(ModelArtifactError::InvalidManifest {
                    message: "linear attention needs one entry per layer, positive head counts \
                              and widths with value heads a multiple of key heads, and a \
                              convolution kernel of at least 2"
                        .into(),
                });
            }
        }
        if let Some(offset) = self.norm_weight_offset
            && !offset.is_finite()
        {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!("norm weight offset {offset} must be finite"),
            });
        }
        Ok(())
    }

    /// Latent attention: non-zero widths whose query/key head is `head_dim`
    /// and one K/V head per attention head. Mixed MoE layers and routing:
    /// a declared mixture of experts, one entry per layer, groups that
    /// divide the experts and offer enough of them, and a finite positive
    /// scaling factor.
    fn validate_latent_attention_and_experts(&self) -> Result<(), String> {
        if let Some(mla) = &self.latent_attention {
            if mla
                .norm_eps
                .is_some_and(|epsilon| !epsilon.is_finite() || epsilon <= 0.0)
            {
                return Err("latent norm epsilon must be finite and positive".into());
            }
            if mla.kv_lora_rank == 0
                || mla.q_lora_rank == Some(0)
                || mla.qk_nope_head_dim == 0
                || mla.qk_rope_head_dim == 0
                || mla.v_head_dim == 0
            {
                return Err(format!("latent attention widths must not be zero: {mla:?}"));
            }
            if mla.qk_nope_head_dim + mla.qk_rope_head_dim != self.head_dim {
                return Err(format!(
                    "latent attention query/key heads are {} + {} wide, but head_dim is {}",
                    mla.qk_nope_head_dim, mla.qk_rope_head_dim, self.head_dim
                ));
            }
            if self.num_key_value_heads != self.num_attention_heads {
                return Err("latent attention expands one K/V head per attention head".into());
            }
        }
        if (self.moe_layers.is_some() || self.expert_routing.is_some())
            && self.mixture_of_experts.is_none()
        {
            return Err("expert layers or routing without a mixture of experts".into());
        }
        if let Some(layers) = &self.moe_layers
            && layers.len() != self.num_hidden_layers as usize
        {
            return Err(format!(
                "mixture-of-experts layers have {} entries for {} layers",
                layers.len(),
                self.num_hidden_layers
            ));
        }
        if let (Some(routing), Some(moe)) = (&self.expert_routing, &self.mixture_of_experts) {
            if !(routing.routed_scaling_factor.is_finite() && routing.routed_scaling_factor > 0.0) {
                return Err(format!(
                    "routed scaling factor {} must be finite and positive",
                    routing.routed_scaling_factor
                ));
            }
            if let Some(normalization) = routing.normalization
                && (normalization != ExpertNormalization::Never) != moe.normalize_top_k
            {
                return Err("expert normalization conflicts with normalize_top_k".into());
            }
            if let Some(groups) = &routing.groups {
                let groups_ok = groups.count > 0
                    && moe.experts.is_multiple_of(groups.count)
                    && groups.per_token > 0
                    && groups.per_token <= groups.count
                    && groups.per_token * (moe.experts / groups.count) >= moe.experts_per_token
                    && (groups.score != ExpertGroupScore::TopTwoSum
                        || moe.experts / groups.count >= 2);
                if !groups_ok {
                    return Err(format!(
                        "{} experts cannot route {} per token from {} of {} groups",
                        moe.experts, moe.experts_per_token, groups.per_token, groups.count
                    ));
                }
            }
        }
        Ok(())
    }

    /// A layout has one entry per decoder layer, each with non-zero
    /// widths, KV heads dividing the attention heads, a positive finite
    /// RoPE base, a rotary fraction in `(0, 1]`, and a KV source that is an
    /// earlier layer computing its own K/V of the same geometry.
    fn validate_layer_layout(&self, layout: &[LayerSpec]) -> Result<(), String> {
        if layout.len() != self.num_hidden_layers as usize {
            return Err(format!(
                "layer layout has {} entries for {} layers",
                layout.len(),
                self.num_hidden_layers
            ));
        }
        for (index, layer) in layout.iter().enumerate() {
            let invalid = |what: &str| format!("layer {index}: {what}");
            if layer.head_dim == 0 || layer.intermediate_size == 0 {
                return Err(invalid(
                    "head dimension and intermediate size must not be zero",
                ));
            }
            if layer.num_key_value_heads == 0
                || !self
                    .num_attention_heads
                    .is_multiple_of(layer.num_key_value_heads)
            {
                return Err(invalid(
                    "key/value heads must be non-zero and divide the attention heads",
                ));
            }
            if layer
                .head_dim
                .checked_mul(self.num_attention_heads as u64)
                .is_none()
            {
                return Err(invalid("head dimension overflows"));
            }
            if layer.sliding_window == Some(0) {
                return Err(invalid("sliding window must not be zero"));
            }
            if !(layer.rope_theta.is_finite() && layer.rope_theta > 0.0) {
                return Err(invalid("RoPE base must be finite and positive"));
            }
            if let Some(factor) = layer.partial_rotary_factor
                && !(factor > 0.0 && factor <= 1.0)
            {
                return Err(invalid("partial rotary factor must lie in (0, 1]"));
            }
            if let Some(source) = layer.kv_source_layer {
                let Some(source_layer) = layout[..index].get(source as usize) else {
                    return Err(invalid("KV source must be an earlier layer"));
                };
                if source_layer.kv_source_layer.is_some()
                    || source_layer.head_dim != layer.head_dim
                    || source_layer.num_key_value_heads != layer.num_key_value_heads
                {
                    return Err(invalid(
                        "KV source must compute its own K/V with the same head width and KV heads",
                    ));
                }
            }
        }
        Ok(())
    }
}

impl ModelManifest {
    pub fn load_yaml(path: impl AsRef<Path>) -> Result<Self, ModelArtifactError> {
        let path = path.as_ref();
        let text =
            fs::read_to_string(path).map_err(|source| ModelArtifactError::SourceUnavailable {
                path: path.into(),
                source,
            })?;
        Self::from_yaml_str(&text)
    }

    pub fn from_yaml_str(value: &str) -> Result<Self, ModelArtifactError> {
        RawModelManifest::from_yaml_str(value)?.try_into()
    }

    pub fn validate(&self) -> Result<ModelArtifactRecord, ModelArtifactError> {
        if self.schema_version != MODEL_ARTIFACT_SCHEMA_VERSION {
            return Err(ModelArtifactError::UnsupportedManifestVersion {
                found: self.schema_version,
            });
        }
        self.architecture.validate()?;
        if let Some(config) = &self.architecture_config {
            config.validate()?;
        }
        if self.parts.values().any(|part| part.name.trim().is_empty()) {
            return Err(ModelArtifactError::InvalidManifest {
                message: "artifact parts must have names".into(),
            });
        }
        if self
            .parts
            .values()
            .any(|part| part.required && part.kind == ModelArtifactKind::ModelWeights)
            || self.id.kind != ModelArtifactKind::ModelBundle
        {
            // valid
        } else {
            return Err(ModelArtifactError::MissingRequiredPart {
                part: "model-weights".into(),
            });
        }
        if self.id.kind == ModelArtifactKind::ModelBundle
            && !self
                .parts
                .values()
                .any(|part| part.required && part.kind == ModelArtifactKind::ModelConfig)
        {
            return Err(ModelArtifactError::MissingRequiredPart {
                part: "model-config".into(),
            });
        }
        validate_reference("tokenizer", self.tokenizer.as_deref(), &self.parts)?;
        validate_reference(
            "tokenizer-config",
            self.tokenizer_config.as_deref(),
            &self.parts,
        )?;
        validate_reference("chat-template", self.chat_template.as_deref(), &self.parts)?;
        validate_reference(
            "prompt-template",
            self.prompt_template.as_deref(),
            &self.parts,
        )?;
        let mut shard_ids = BTreeSet::new();
        for shard in &self.shards {
            if !shard_ids.insert(shard.id.clone()) {
                return Err(ModelArtifactError::InvalidShard {
                    shard: shard.id.0.clone(),
                    message: "duplicate shard id".into(),
                });
            }
        }
        for tensor in &self.tensors {
            if tensor.name.trim().is_empty() || tensor.shape.contains(&0) {
                return Err(ModelArtifactError::InvalidTensorMetadata {
                    tensor: tensor.name.clone(),
                });
            }
            if let Some(shard) = &tensor.shard
                && !shard_ids.contains(shard)
            {
                return Err(ModelArtifactError::MissingShard {
                    shard: shard.0.clone(),
                });
            }
        }
        Ok(ModelArtifactRecord {
            id: self.id.clone(),
            trust: ModelTrustDecision::new(ModelTrustStatus::Unknown, "trust not evaluated"),
            provenance: self.provenance.clone(),
            license: self.license.clone(),
        })
    }

    pub fn reject_provider_selector(field: &str) -> ModelArtifactError {
        ModelArtifactError::ProviderSelectionNotAllowed {
            field: field.into(),
        }
    }

    pub fn reject_device_selector(field: &str) -> ModelArtifactError {
        ModelArtifactError::DeviceSelectionNotAllowed {
            field: field.into(),
        }
    }

    pub fn residency_plan(&self) -> Result<ModelResidencyPlan, ModelArtifactError> {
        let artifact_bytes = self
            .parts
            .values()
            .filter_map(|part| part.size_bytes)
            .try_fold(0u64, |left, right| {
                left.checked_add(right)
                    .ok_or(ModelArtifactError::SizeOverflow)
            })?;
        let compute_ready_bytes = if let (Some(storage), Some(compute)) =
            (self.storage_dtype, self.compute_dtype)
        {
            self.tensors.iter().try_fold(0u64, |acc, tensor| {
                let elements = tensor.shape.iter().try_fold(1u64, |left, right| {
                    left.checked_mul(*right)
                        .ok_or(ModelArtifactError::SizeOverflow)
                })?;
                let dtype = MemoryDTypeRelation::new(storage.descriptor(), compute.descriptor());
                let storage_bytes = dtype.storage_size_bytes(elements)?;
                let workspace = dtype.compute_workspace_bytes(elements)?;
                acc.checked_add(storage_bytes)
                    .and_then(|value| value.checked_add(workspace))
                    .ok_or(ModelArtifactError::SizeOverflow)
            })?
        } else {
            artifact_bytes
        };
        let quantization_workspace_bytes = self
            .quantization
            .as_ref()
            .and_then(|quantization| quantization.workspace_bytes)
            .unwrap_or(0);
        Ok(ModelResidencyPlan {
            artifact: self.id.clone(),
            artifact_bytes,
            compute_ready_bytes,
            quantization_workspace_bytes,
            host_residency: true,
            device_residency: false,
            provider_owned: false,
        })
    }

    pub fn memory_request(
        &self,
        placement: MemoryPlacement,
    ) -> Result<MemoryAllocationRequest, ModelArtifactError> {
        let plan = self.residency_plan()?;
        let size_bytes = plan
            .compute_ready_bytes
            .checked_add(plan.quantization_workspace_bytes)
            .ok_or(ModelArtifactError::SizeOverflow)?;
        let mut request = MemoryAllocationRequest::new(
            MemoryAllocationClass::ModelArtifact,
            size_bytes,
            placement,
            MemoryAllocationOwner::InferenceArtifact(self.id.name.as_str().into()),
        )
        .with_alignment(64);
        if let (Some(storage), Some(compute)) = (self.storage_dtype, self.compute_dtype) {
            request = request.with_dtype_relation(MemoryDTypeRelation::new(
                storage.descriptor(),
                compute.descriptor(),
            ));
        }
        Ok(request)
    }

    pub fn memory_feasibility(
        &self,
        manager: &MemoryManager,
        placement: MemoryPlacement,
    ) -> Result<MemoryFeasibility, ModelArtifactError> {
        Ok(manager.feasibility(&self.memory_request(placement)?))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelResidencyPlan {
    pub artifact: ModelArtifactId,
    pub artifact_bytes: u64,
    pub compute_ready_bytes: u64,
    pub quantization_workspace_bytes: u64,
    pub host_residency: bool,
    pub device_residency: bool,
    pub provider_owned: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelTrustStatus {
    Unknown,
    Trusted,
    Rejected,
    Revoked,
    PolicyDenied,
}

/// `pub(crate)` fields and constructor, not `pub`: this is the authority
/// `ModelLoadingCoordinator::validate_preconditions` trusts outright
/// (`Trusted` skips straight past trust validation) -- an external caller
/// SHALL NOT be able to construct one claiming `Trusted` directly and pass
/// it to the public `load_model`/`load_model_observed` as if a
/// `ModelTrustStore` had actually evaluated it (a further audit of PR #36
/// found every field and the constructor here were previously `pub`, with
/// `ModelTrustStore::evaluate` -- the one fail-closed, Runtime-owned
/// mechanism that actually exists for this -- entirely optional to go
/// through). Public read-only accessors below; the one legitimate way to
/// obtain a `Trusted` decision is `ModelTrustStore::evaluate`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelTrustDecision {
    pub(crate) status: ModelTrustStatus,
    pub(crate) reason: String,
    /// The publisher identity the trust store operator bound to the key
    /// that produced a verifying signature on this artifact, present only
    /// when `status` was reached through the signature verification path.
    /// Never derived from the artifact's own self-declared provenance
    /// metadata.
    pub(crate) authenticated_publisher: Option<PublisherIdentity>,
}

impl ModelTrustDecision {
    pub(crate) fn new(status: ModelTrustStatus, reason: impl Into<String>) -> Self {
        Self {
            status,
            reason: reason.into(),
            authenticated_publisher: None,
        }
    }

    pub(crate) fn with_authenticated_publisher(
        status: ModelTrustStatus,
        reason: impl Into<String>,
        publisher: PublisherIdentity,
    ) -> Self {
        Self {
            status,
            reason: reason.into(),
            authenticated_publisher: Some(publisher),
        }
    }

    /// This decision's trust status. Read-only: see the struct-level doc
    /// comment for why `status` is not a public field.
    pub const fn status(&self) -> ModelTrustStatus {
        self.status
    }

    /// This decision's human-readable reason. Read-only: see the
    /// struct-level doc comment for why `reason` is not a public field.
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// The authenticated publisher identity, when `status` was reached
    /// through a verified signature. Read-only for the same reason
    /// `status`/`reason` are.
    pub fn authenticated_publisher(&self) -> Option<&PublisherIdentity> {
        self.authenticated_publisher.as_ref()
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModelTrustStore {
    pub trusted_digests: BTreeSet<String>,
    pub rejected_digests: BTreeSet<String>,
    pub revoked_digests: BTreeSet<String>,
    pub trusted_sources: BTreeSet<String>,
    pub trusted_publishers: BTreeSet<String>,
    /// Ed25519 keys the trust store operator trusts, keyed by
    /// [`key_id_for`], each bound to the publisher identity that key
    /// authenticates.
    pub trusted_publisher_keys: BTreeMap<String, (VerifyingKeyBytes, PublisherIdentity)>,
    /// Key ids whose signatures are rejected outright, checked before
    /// cryptographic verification.
    pub revoked_keys: BTreeSet<String>,
}

impl ModelTrustStore {
    pub fn trust_digest(mut self, digest: impl Into<String>) -> Self {
        self.trusted_digests
            .insert(digest.into().to_ascii_lowercase());
        self
    }

    pub fn reject_digest(mut self, digest: impl Into<String>) -> Self {
        self.rejected_digests
            .insert(digest.into().to_ascii_lowercase());
        self
    }

    pub fn revoke_digest(mut self, digest: impl Into<String>) -> Self {
        self.revoked_digests
            .insert(digest.into().to_ascii_lowercase());
        self
    }

    pub fn trust_publisher_key(
        mut self,
        public_key: VerifyingKeyBytes,
        publisher: PublisherIdentity,
    ) -> Self {
        self.trusted_publisher_keys
            .insert(key_id_for(&public_key), (public_key, publisher));
        self
    }

    pub fn revoke_key(mut self, key_id: impl Into<String>) -> Self {
        self.revoked_keys.insert(key_id.into().to_ascii_lowercase());
        self
    }

    pub fn evaluate(&self, manifest: &ModelManifest) -> ModelTrustDecision {
        let digest = &manifest.id.digest.value;
        if self.revoked_digests.contains(digest) {
            return ModelTrustDecision::new(ModelTrustStatus::Revoked, "digest revoked");
        }
        if self.rejected_digests.contains(digest) {
            return ModelTrustDecision::new(ModelTrustStatus::Rejected, "digest rejected");
        }
        if self.trusted_digests.contains(digest) {
            return ModelTrustDecision::new(ModelTrustStatus::Trusted, "digest trusted by policy");
        }
        // See `ComponentTrustStore::evaluate`'s identical structure for the
        // multi-signature rationale: any entry that verifies against a
        // trusted key grants Trusted outright; a revoked or broken entry
        // under a known key is remembered and only decides the outcome if
        // no other entry verifies.
        let mut signature_fallback: Option<ModelTrustDecision> = None;
        for signature in &manifest.signatures {
            let Some(record) = signature.as_signature_record() else {
                continue;
            };
            if self.revoked_keys.contains(&record.key_id) {
                signature_fallback.get_or_insert_with(|| {
                    ModelTrustDecision::new(ModelTrustStatus::Revoked, "signature key revoked")
                });
                continue;
            }
            let Some((public_key, publisher)) = self.trusted_publisher_keys.get(&record.key_id)
            else {
                continue;
            };
            match verify_signature(&record, public_key, digest) {
                SignatureVerification::Verified => {
                    return ModelTrustDecision::with_authenticated_publisher(
                        ModelTrustStatus::Trusted,
                        "signature verified against trusted publisher key",
                        publisher.clone(),
                    );
                }
                SignatureVerification::DigestMismatch => {
                    signature_fallback.get_or_insert_with(|| {
                        ModelTrustDecision::new(
                            ModelTrustStatus::Rejected,
                            "signed digest does not match the artifact's actual digest",
                        )
                    });
                }
                SignatureVerification::Invalid => {
                    signature_fallback.get_or_insert_with(|| {
                        ModelTrustDecision::new(
                            ModelTrustStatus::Rejected,
                            "signature does not verify under a known trusted key",
                        )
                    });
                }
            }
        }
        if let Some(decision) = signature_fallback {
            return decision;
        }
        if let Some(provenance) = &manifest.provenance
            && let Some(publisher) = &provenance.publisher
            && self.trusted_publishers.contains(publisher)
        {
            return ModelTrustDecision::new(
                ModelTrustStatus::Unknown,
                "publisher identity is metadata only; no authenticated trust mechanism matched",
            );
        }
        ModelTrustDecision::new(ModelTrustStatus::Unknown, "no model trust policy matched")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelArtifactRecord {
    pub id: ModelArtifactId,
    pub trust: ModelTrustDecision,
    pub provenance: Option<ModelProvenance>,
    pub license: Option<ModelLicenseMetadata>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelObservationKind {
    ArtifactDiscovered,
    ManifestLoaded,
    ManifestValidationFailed,
    DigestComputed,
    DigestMismatch,
    ShardValidated,
    ArtifactTrusted,
    ArtifactRejected,
    MemoryFeasibilityChecked,
    ResidencyPlanned,
    ArtifactCached,
    ArtifactEvicted,
    SourceFailure,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelObservation {
    pub kind: ModelObservationKind,
    pub artifact: Option<ModelArtifactId>,
    pub message: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModelArtifactObserver {
    observations: Vec<ModelObservation>,
}

impl ModelArtifactObserver {
    pub fn observations(&self) -> &[ModelObservation] {
        &self.observations
    }

    pub fn artifact_discovered(
        &mut self,
        artifact: Option<ModelArtifactId>,
        message: impl Into<String>,
    ) {
        self.emit(ModelObservationKind::ArtifactDiscovered, artifact, message);
    }

    pub fn manifest_loaded(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::ManifestLoaded,
            Some(artifact),
            "model artifact manifest loaded",
        );
    }

    pub fn manifest_validation_failed(
        &mut self,
        artifact: Option<ModelArtifactId>,
        message: impl Into<String>,
    ) {
        self.emit(
            ModelObservationKind::ManifestValidationFailed,
            artifact,
            message,
        );
    }

    pub fn digest_computed(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::DigestComputed,
            Some(artifact),
            "model artifact digest computed",
        );
    }

    pub fn digest_mismatch(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::DigestMismatch,
            Some(artifact),
            "model artifact digest mismatch",
        );
    }

    pub fn shard_validated(&mut self, artifact: ModelArtifactId, shard: &ModelShardId) {
        self.emit(
            ModelObservationKind::ShardValidated,
            Some(artifact),
            format!("model artifact shard '{}' validated", shard.as_str()),
        );
    }

    pub fn artifact_trusted(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::ArtifactTrusted,
            Some(artifact),
            "model artifact trusted by policy",
        );
    }

    pub fn artifact_rejected(
        &mut self,
        artifact: Option<ModelArtifactId>,
        message: impl Into<String>,
    ) {
        self.emit(ModelObservationKind::ArtifactRejected, artifact, message);
    }

    pub fn memory_feasibility_checked(&mut self, artifact: ModelArtifactId, feasible: bool) {
        self.emit(
            ModelObservationKind::MemoryFeasibilityChecked,
            Some(artifact),
            if feasible {
                "model artifact memory feasibility accepted"
            } else {
                "model artifact memory feasibility rejected"
            },
        );
    }

    pub fn residency_planned(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::ResidencyPlanned,
            Some(artifact),
            "model artifact residency planned",
        );
    }

    pub fn artifact_cached(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::ArtifactCached,
            Some(artifact),
            "model artifact cached",
        );
    }

    pub fn artifact_evicted(&mut self, artifact: ModelArtifactId) {
        self.emit(
            ModelObservationKind::ArtifactEvicted,
            Some(artifact),
            "model artifact evicted",
        );
    }

    pub fn source_failure(&mut self, message: impl Into<String>) {
        self.emit(ModelObservationKind::SourceFailure, None, message);
    }

    fn emit(
        &mut self,
        kind: ModelObservationKind,
        artifact: Option<ModelArtifactId>,
        message: impl Into<String>,
    ) {
        self.observations.push(ModelObservation {
            kind,
            artifact,
            message: message.into(),
        });
    }
}

#[derive(Debug)]
pub enum ModelArtifactError {
    ManifestMissing {
        path: PathBuf,
    },
    InvalidManifest {
        message: String,
    },
    UnsupportedManifestVersion {
        found: u64,
    },
    UnsupportedArtifactKind {
        kind: String,
    },
    UnsupportedArchitecture {
        architecture: String,
    },
    UnsupportedArtifactFormat {
        format: String,
    },
    UnsupportedDigestAlgorithm {
        algorithm: String,
    },
    InvalidDigest {
        digest: String,
    },
    DigestMismatch {
        declared: String,
        computed: String,
    },
    MissingRequiredPart {
        part: String,
    },
    MissingShard {
        shard: String,
    },
    ShardDigestMismatch {
        shard: String,
    },
    InvalidShard {
        shard: String,
        message: String,
    },
    UnsupportedStorageDType {
        dtype: String,
    },
    UnsupportedComputeDType {
        dtype: String,
    },
    UnsupportedQuantizationFormat {
        format: String,
    },
    InvalidTensorMetadata {
        tensor: String,
    },
    TokenizerReferenceMissing {
        reference: String,
    },
    TemplateReferenceMissing {
        reference: String,
    },
    ProviderSelectionNotAllowed {
        field: String,
    },
    DeviceSelectionNotAllowed {
        field: String,
    },
    TrustRejected {
        reason: String,
    },
    RevokedArtifact {
        reason: String,
    },
    LicensePolicyDenied {
        reason: String,
    },
    MemoryFeasibilityFailed {
        reason: String,
    },
    SourceUnavailable {
        path: PathBuf,
        source: std::io::Error,
    },
    SizeOverflow,
}

impl fmt::Display for ModelArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ManifestMissing { path } => {
                write!(f, "model artifact manifest '{}' is missing", path.display())
            }
            Self::InvalidManifest { message } => {
                write!(f, "model artifact manifest is invalid: {message}")
            }
            Self::UnsupportedManifestVersion { found } => {
                write!(f, "unsupported model artifact manifest version {found}")
            }
            Self::UnsupportedArtifactKind { kind } => {
                write!(f, "unsupported model artifact kind '{kind}'")
            }
            Self::UnsupportedArchitecture { architecture } => {
                write!(f, "unsupported model architecture '{architecture}'")
            }
            Self::UnsupportedArtifactFormat { format } => {
                write!(f, "unsupported model artifact format '{format}'")
            }
            Self::UnsupportedDigestAlgorithm { algorithm } => {
                write!(f, "unsupported model digest algorithm '{algorithm}'")
            }
            Self::InvalidDigest { digest } => write!(f, "invalid model digest '{digest}'"),
            Self::DigestMismatch { declared, computed } => write!(
                f,
                "model artifact digest mismatch: declared {declared}, computed {computed}"
            ),
            Self::MissingRequiredPart { part } => {
                write!(f, "model artifact is missing required part '{part}'")
            }
            Self::MissingShard { shard } => write!(f, "model artifact is missing shard '{shard}'"),
            Self::ShardDigestMismatch { shard } => {
                write!(f, "model artifact shard '{shard}' digest mismatch")
            }
            Self::InvalidShard { shard, message } => {
                write!(f, "model artifact shard '{shard}' is invalid: {message}")
            }
            Self::UnsupportedStorageDType { dtype } => {
                write!(f, "unsupported model storage dtype '{dtype}'")
            }
            Self::UnsupportedComputeDType { dtype } => {
                write!(f, "unsupported model compute dtype '{dtype}'")
            }
            Self::UnsupportedQuantizationFormat { format } => {
                write!(f, "unsupported quantization format '{format}'")
            }
            Self::InvalidTensorMetadata { tensor } => {
                write!(f, "invalid tensor metadata for '{tensor}'")
            }
            Self::TokenizerReferenceMissing { reference } => {
                write!(f, "tokenizer reference '{reference}' is missing")
            }
            Self::TemplateReferenceMissing { reference } => {
                write!(f, "template reference '{reference}' is missing")
            }
            Self::ProviderSelectionNotAllowed { field } => {
                write!(f, "model artifact field '{field}' may not select Provider")
            }
            Self::DeviceSelectionNotAllowed { field } => {
                write!(f, "model artifact field '{field}' may not select Device")
            }
            Self::TrustRejected { reason } => write!(f, "model artifact trust rejected: {reason}"),
            Self::RevokedArtifact { reason } => write!(f, "model artifact revoked: {reason}"),
            Self::LicensePolicyDenied { reason } => {
                write!(f, "model artifact license policy denied: {reason}")
            }
            Self::MemoryFeasibilityFailed { reason } => {
                write!(f, "model artifact memory feasibility failed: {reason}")
            }
            Self::SourceUnavailable { path, source } => {
                write!(
                    f,
                    "model artifact source '{}' unavailable: {source}",
                    path.display()
                )
            }
            Self::SizeOverflow => write!(f, "model artifact size overflows u64"),
        }
    }
}

impl Error for ModelArtifactError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::SourceUnavailable { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<crate::MemoryError> for ModelArtifactError {
    fn from(error: crate::MemoryError) -> Self {
        Self::MemoryFeasibilityFailed {
            reason: error.to_string(),
        }
    }
}

#[derive(Deserialize)]
struct RawModelManifest {
    schema: String,
    schema_version: u64,
    kind: String,
    digest: String,
    model: RawModelIdentity,
    architecture: RawModelArchitecture,
    #[serde(default)]
    artifacts: BTreeMap<String, RawModelPart>,
    #[serde(default)]
    storage_dtype: Option<String>,
    #[serde(default)]
    compute_dtype: Option<String>,
    #[serde(default)]
    supported_compute_dtypes: Vec<String>,
    #[serde(default)]
    tokenizer: Option<String>,
    #[serde(default)]
    tokenizer_config: Option<String>,
    #[serde(default)]
    chat_template: Option<String>,
    #[serde(default)]
    prompt_template: Option<String>,
    #[serde(default)]
    generation: Option<RawGenerationDefaults>,
    #[serde(default)]
    quantization: Option<RawQuantization>,
    #[serde(default)]
    shards: Vec<RawShard>,
    #[serde(default)]
    tensors: Vec<RawTensor>,
    #[serde(default)]
    runtime_features: BTreeSet<String>,
    #[serde(default)]
    memory_features: BTreeSet<String>,
    #[serde(default)]
    provider_capabilities: Vec<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    license: Option<RawLicense>,
    #[serde(default)]
    provenance: Option<ModelProvenance>,
    #[serde(default)]
    signatures: Vec<RawModelSignature>,
    /// astorise/Magnetar#75: optional in the YAML text format so existing
    /// fixture manifests don't all need editing -- defaults to
    /// [`ArtifactFormat::HuggingFace`] when absent. A production bundle
    /// never goes through this path; its format is always stamped by the
    /// concrete ingestor that produced it (see
    /// `crate::read_declared_artifact_format`).
    #[serde(default)]
    artifact_format: Option<String>,
}

impl RawModelManifest {
    fn from_yaml_str(value: &str) -> Result<Self, ModelArtifactError> {
        serde_norway::from_str(value).map_err(|source| ModelArtifactError::InvalidManifest {
            message: source.to_string(),
        })
    }
}

#[derive(Deserialize)]
struct RawModelSignature {
    kind: String,
    #[serde(default)]
    key_id: Option<String>,
    digest: String,
    /// Hex-encoded Ed25519 signature bytes (64 bytes -> 128 hex chars).
    #[serde(default)]
    signature: Option<String>,
}

impl TryFrom<RawModelSignature> for ModelSignature {
    type Error = ModelArtifactError;

    fn try_from(raw: RawModelSignature) -> Result<Self, Self::Error> {
        let signature = raw
            .signature
            .as_deref()
            .map(crate::artifact_signature::decode_hex::<64>)
            .map(|decoded| {
                decoded.ok_or_else(|| ModelArtifactError::InvalidManifest {
                    message: "signature field is not valid hex".into(),
                })
            })
            .transpose()?;
        Ok(Self {
            kind: raw.kind,
            key_id: raw.key_id,
            digest: ModelDigest::parse(raw.digest)?,
            signature,
        })
    }
}

impl TryFrom<RawModelManifest> for ModelManifest {
    type Error = ModelArtifactError;

    fn try_from(raw: RawModelManifest) -> Result<Self, Self::Error> {
        if raw.schema != MODEL_ARTIFACT_SCHEMA {
            return Err(ModelArtifactError::InvalidManifest {
                message: format!("schema must be {MODEL_ARTIFACT_SCHEMA}"),
            });
        }
        if raw.provider.is_some() {
            return Err(ModelManifest::reject_provider_selector("provider"));
        }
        if raw.device.is_some() {
            return Err(ModelManifest::reject_device_selector("device"));
        }
        let kind = ModelArtifactKind::parse(&raw.kind)
            .ok_or(ModelArtifactError::UnsupportedArtifactKind { kind: raw.kind })?;
        let name = ModelName::new(raw.model.name)?;
        let revision = ModelRevision::new(raw.model.revision)?;
        let digest = ModelDigest::parse(raw.digest)?;
        let mut id = ModelArtifactId::new(kind, name, revision, digest);
        if let Some(variant) = raw.model.variant {
            id = id.with_variant(ModelVariant::new(variant)?);
        }
        if let Some(source) = raw.model.source {
            id = id.with_source(ModelSourceIdentity::new(source)?);
        }
        let storage_dtype = parse_optional_dtype(raw.storage_dtype, true)?;
        let compute_dtype = parse_optional_dtype(raw.compute_dtype, false)?;
        let supported_compute_dtypes = raw
            .supported_compute_dtypes
            .into_iter()
            .map(|value| parse_dtype(value, false))
            .collect::<Result<BTreeSet<_>, _>>()?;
        let artifact_format = match raw.artifact_format {
            Some(value) => {
                ArtifactFormat::parse(&value).ok_or(ModelArtifactError::InvalidManifest {
                    message: format!("unrecognized artifact_format '{value}'"),
                })?
            }
            None => ArtifactFormat::HuggingFace,
        };
        Ok(Self {
            schema_version: raw.schema_version,
            id,
            architecture: raw.architecture.try_into()?,
            parts: raw
                .artifacts
                .into_iter()
                .map(|(name, part)| {
                    let part = part.try_into_part(name.clone())?;
                    Ok((name, part))
                })
                .collect::<Result<_, ModelArtifactError>>()?,
            storage_dtype,
            compute_dtype,
            supported_compute_dtypes,
            tensors: raw
                .tensors
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<_, _>>()?,
            tokenizer: raw.tokenizer,
            tokenizer_config: raw.tokenizer_config,
            chat_template: raw.chat_template,
            prompt_template: raw.prompt_template,
            generation: raw.generation.map(Into::into),
            quantization: raw.quantization.map(TryInto::try_into).transpose()?,
            shards: raw
                .shards
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<_, _>>()?,
            runtime_features: raw.runtime_features,
            memory_features: raw.memory_features,
            provider_capabilities: raw
                .provider_capabilities
                .into_iter()
                .map(parse_capability_binding)
                .collect::<Result<_, _>>()?,
            component: None,
            license: raw.license.map(Into::into),
            provenance: raw.provenance,
            signatures: raw
                .signatures
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<_, _>>()?,
            source: None,
            architecture_config: None,
            artifact_format,
        })
    }
}

#[derive(Deserialize)]
struct RawModelIdentity {
    name: String,
    revision: String,
    #[serde(default)]
    variant: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

#[derive(Deserialize)]
struct RawModelArchitecture {
    family: String,
    identifier: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    variant: Option<String>,
    #[serde(default)]
    required_component_role: Option<String>,
}

impl TryFrom<RawModelArchitecture> for ModelArchitecture {
    type Error = ModelArtifactError;

    fn try_from(raw: RawModelArchitecture) -> Result<Self, Self::Error> {
        let architecture = Self {
            family: raw.family,
            identifier: raw.identifier,
            version: raw.version,
            variant: raw.variant,
            required_component_role: raw.required_component_role,
        };
        architecture.validate()?;
        Ok(architecture)
    }
}

#[derive(Deserialize)]
struct RawModelPart {
    kind: String,
    digest: String,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    required: Option<bool>,
}

impl RawModelPart {
    fn try_into_part(self, name: String) -> Result<ModelArtifactPart, ModelArtifactError> {
        Ok(ModelArtifactPart {
            name,
            kind: ModelArtifactKind::parse(&self.kind)
                .ok_or(ModelArtifactError::UnsupportedArtifactKind { kind: self.kind })?,
            digest: ModelDigest::parse(self.digest)?,
            size_bytes: self.size_bytes,
            required: self.required.unwrap_or(true),
        })
    }
}

#[derive(Deserialize)]
struct RawShard {
    id: String,
    digest: String,
    size_bytes: u64,
    order: u32,
}

impl TryFrom<RawShard> for ModelShard {
    type Error = ModelArtifactError;

    fn try_from(raw: RawShard) -> Result<Self, Self::Error> {
        Ok(Self {
            id: ModelShardId::new(raw.id)?,
            digest: ModelDigest::parse(raw.digest)?,
            size_bytes: raw.size_bytes,
            order: raw.order,
        })
    }
}

#[derive(Deserialize)]
struct RawTensor {
    name: String,
    shape: Vec<u64>,
    storage_dtype: String,
    #[serde(default)]
    layout: Option<String>,
    #[serde(default)]
    shard: Option<String>,
    #[serde(default)]
    offset_bytes: Option<u64>,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    expected_compute_dtype: Option<String>,
    #[serde(default)]
    digest: Option<String>,
}

impl TryFrom<RawTensor> for ModelTensorMetadata {
    type Error = ModelArtifactError;

    fn try_from(raw: RawTensor) -> Result<Self, Self::Error> {
        Ok(Self {
            name: raw.name,
            shape: raw.shape,
            storage_dtype: parse_dtype(raw.storage_dtype, true)?,
            layout: raw.layout,
            shard: raw.shard.map(ModelShardId::new).transpose()?,
            offset_bytes: raw.offset_bytes,
            size_bytes: raw.size_bytes,
            quantization: None,
            expected_compute_dtype: raw
                .expected_compute_dtype
                .map(|value| parse_dtype(value, false))
                .transpose()?,
            digest: raw.digest.map(ModelDigest::parse).transpose()?,
        })
    }
}

#[derive(Deserialize)]
struct RawQuantization {
    format: String,
    #[serde(default)]
    group_size: Option<u32>,
    #[serde(default)]
    block_size: Option<u32>,
    #[serde(default)]
    scale_dtype: Option<String>,
    #[serde(default)]
    zero_point_dtype: Option<String>,
    #[serde(default)]
    per_channel: bool,
    #[serde(default)]
    workspace_bytes: Option<u64>,
    #[serde(default)]
    required_capabilities: Vec<String>,
}

impl TryFrom<RawQuantization> for ModelQuantization {
    type Error = ModelArtifactError;

    fn try_from(raw: RawQuantization) -> Result<Self, Self::Error> {
        Ok(Self {
            format: ModelQuantizationFormat::parse(&raw.format).ok_or({
                ModelArtifactError::UnsupportedQuantizationFormat { format: raw.format }
            })?,
            group_size: raw.group_size,
            block_size: raw.block_size,
            scale_dtype: raw
                .scale_dtype
                .map(|value| parse_dtype(value, false))
                .transpose()?,
            zero_point_dtype: raw
                .zero_point_dtype
                .map(|value| parse_dtype(value, false))
                .transpose()?,
            per_channel: raw.per_channel,
            workspace_bytes: raw.workspace_bytes,
            required_capabilities: raw
                .required_capabilities
                .into_iter()
                .map(parse_capability_binding)
                .collect::<Result<_, _>>()?,
        })
    }
}

#[derive(Deserialize)]
struct RawGenerationDefaults {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    stop_tokens: Vec<String>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
}

impl From<RawGenerationDefaults> for ModelGenerationDefaults {
    fn from(raw: RawGenerationDefaults) -> Self {
        Self {
            temperature: raw.temperature,
            top_p: raw.top_p,
            top_k: raw.top_k,
            max_tokens: raw.max_tokens,
            stop_tokens: raw.stop_tokens,
            repetition_penalty: raw.repetition_penalty,
        }
    }
}

#[derive(Deserialize)]
struct RawLicense {
    identifier: String,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    usage_restrictions: Vec<String>,
}

impl From<RawLicense> for ModelLicenseMetadata {
    fn from(raw: RawLicense) -> Self {
        Self {
            identifier: raw.identifier,
            url: raw.url,
            usage_restrictions: raw.usage_restrictions,
        }
    }
}

fn parse_optional_dtype(
    value: Option<String>,
    storage: bool,
) -> Result<Option<ModelDType>, ModelArtifactError> {
    value.map(|value| parse_dtype(value, storage)).transpose()
}

fn parse_dtype(value: String, storage: bool) -> Result<ModelDType, ModelArtifactError> {
    ModelDType::parse(&value).ok_or({
        if storage {
            ModelArtifactError::UnsupportedStorageDType { dtype: value }
        } else {
            ModelArtifactError::UnsupportedComputeDType { dtype: value }
        }
    })
}

fn parse_capability_binding(value: String) -> Result<CapabilityBinding, ModelArtifactError> {
    let Some((id, version)) = value.split_once('@') else {
        return Err(ModelArtifactError::InvalidManifest {
            message: format!("capability binding '{value}' must use id@major.minor.patch"),
        });
    };
    let mut parts = version.split('.');
    let parse_part = |part: Option<&str>| -> Result<u64, ModelArtifactError> {
        part.ok_or_else(|| ModelArtifactError::InvalidManifest {
            message: format!("capability binding '{value}' must use semantic version"),
        })?
        .parse()
        .map_err(|_| ModelArtifactError::InvalidManifest {
            message: format!("capability binding '{value}' has invalid semantic version"),
        })
    };
    let version = CapabilityVersion::new(
        parse_part(parts.next())?,
        parse_part(parts.next())?,
        parse_part(parts.next())?,
    );
    if parts.next().is_some() || id.trim().is_empty() {
        return Err(ModelArtifactError::InvalidManifest {
            message: format!("capability binding '{value}' must use id@major.minor.patch"),
        });
    }
    Ok(CapabilityBinding::new(CapabilityId::new(id), version))
}

fn validate_reference(
    kind: &str,
    reference: Option<&str>,
    parts: &BTreeMap<String, ModelArtifactPart>,
) -> Result<(), ModelArtifactError> {
    let Some(reference) = reference else {
        return Ok(());
    };
    if parts.contains_key(reference) {
        Ok(())
    } else if kind.contains("tokenizer") {
        Err(ModelArtifactError::TokenizerReferenceMissing {
            reference: reference.into(),
        })
    } else {
        Err(ModelArtifactError::TemplateReferenceMissing {
            reference: reference.into(),
        })
    }
}

fn validate_identity_segment(value: &str, label: &str) -> Result<(), ModelArtifactError> {
    if value.trim().is_empty() {
        return Err(ModelArtifactError::InvalidManifest {
            message: format!("{label} must not be empty"),
        });
    }
    if value.contains('/') || value.contains('\\') || value.contains(':') {
        return Err(ModelArtifactError::InvalidManifest {
            message: format!("{label} must not be a path, URI, Provider, or Device selector"),
        });
    }
    if !value
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(ModelArtifactError::InvalidManifest {
            message: format!("{label} must use portable ASCII characters"),
        });
    }
    Ok(())
}

fn lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(test)]
mod tests;
