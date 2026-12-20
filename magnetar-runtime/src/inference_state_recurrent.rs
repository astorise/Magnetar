//! Recurrent state section of the inference state envelope (format version 3).
//!
//! Recurrent state is the fixed-size state a linear-attention or gated-delta
//! layer carries from one token to the next. [`crate::inference_state`] refuses
//! it by default. This module gives it a versioned, self-describing section:
//!
//! - Format version [`RECURRENT_STATE_FORMAT_VERSION`] (3) is written only when
//!   an envelope carries a section. An envelope without one is still written as
//!   format version 2, byte for byte as before, so KV-only exports do not change.
//! - The section follows the version 2 body. It records the committed token
//!   count the state was produced at, then one entry per recurrent layer in
//!   strictly ascending layer order: the layer index, the dtype tag, the shape
//!   (rank and dimensions), a SHA-256 content digest and the little-endian
//!   Float32 payload.
//! - The digest covers the layer, dtype, shape and payload, so a payload that is
//!   altered and then re-sealed with a new envelope checksum is still refused.
//! - Readers that only know versions 1 and 2 refuse a version 3 envelope with
//!   [`InferenceStateError::UnsupportedFormatVersion`], which names the version.
//!
//! Admission ([`admit_recurrent`]) requires the destination to list exactly the
//! recurrent layers it expects, with the same dtype and shape. Capture
//! ([`capture_recurrent_section`]) reads the committed values of a cache's
//! recurrent slots through the Provider, and refuses uncommitted or unlisted
//! slots. Binding restored recurrent tensors into a destination cache is not
//! done here: the engine owns the slot-to-layer mapping and the compatibility
//! keys that such a binding needs.

use crate::inference_state::{InferenceStateError, Reader, StateCodecLimits, Writer};
use crate::tensor::HostTensor;
use crate::{ComputeDType, KvCache};
use magnetar_provider_api::provider_api::ProviderExecutionApi;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The format version that carries the recurrent section.
pub const RECURRENT_STATE_FORMAT_VERSION: u16 = 3;
/// Largest rank a recurrent state tensor may declare.
pub const MAX_RECURRENT_RANK: usize = 4;
/// Dtype tag of the only recurrent payload this format writes: Float32.
const RECURRENT_DTYPE_TAG_FLOAT32: u8 = 1;
/// Domain tag of the per-layer content digest.
const RECURRENT_DIGEST_DOMAIN: &[u8] = b"magnetar-recurrent-state-v1";
const DIGEST_BYTES: usize = 32;

/// The layer, dtype and shape a recurrent state tensor must have.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentLayerSpec {
    pub layer: u32,
    pub dtype: ComputeDType,
    pub shape: Vec<u64>,
}

/// One recurrent layer's state: its declared geometry, the SHA-256 digest of
/// its content, and the little-endian Float32 payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentLayerState {
    pub spec: RecurrentLayerSpec,
    pub digest: [u8; DIGEST_BYTES],
    pub bytes: Vec<u8>,
}

impl RecurrentLayerState {
    /// Builds an entry whose digest matches its contents.
    pub fn new(spec: RecurrentLayerSpec, bytes: Vec<u8>) -> Self {
        let digest = recurrent_digest(&spec, &bytes);
        Self {
            spec,
            digest,
            bytes,
        }
    }
}

/// The recurrent state an envelope carries, at one committed token boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentSection {
    /// The committed token count the state was produced at. It must equal the
    /// envelope's committed token count.
    pub committed_tokens: u32,
    /// Strictly ascending by layer index: a layer appears at most once.
    pub layers: Vec<RecurrentLayerState>,
}

impl RecurrentSection {
    /// The layer, dtype and shape of every entry, in order.
    pub fn specs(&self) -> Vec<RecurrentLayerSpec> {
        self.layers.iter().map(|state| state.spec.clone()).collect()
    }

    /// Total payload bytes of the section, saturating at `u64::MAX`.
    pub fn payload_bytes(&self) -> u64 {
        self.layers.iter().fold(0u64, |total, state| {
            total.saturating_add(state.bytes.len() as u64)
        })
    }

    /// Checks the section against the envelope's layer count, its committed
    /// token count and the codec limits. Shared by encode and decode.
    pub fn validate(
        &self,
        layer_count: u32,
        committed_tokens: u32,
        limits: &StateCodecLimits,
    ) -> Result<(), InferenceStateError> {
        if self.committed_tokens != committed_tokens {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_position",
            });
        }
        if self.layers.is_empty() {
            return Err(InferenceStateError::Malformed {
                field: "recurrent_layers",
            });
        }
        let mut previous: Option<u32> = None;
        for state in &self.layers {
            let layer = state.spec.layer;
            // Duplicated or out-of-order entries break the ascending order.
            if previous.is_some_and(|before| layer <= before) {
                return Err(InferenceStateError::Malformed {
                    field: "recurrent_layer",
                });
            }
            if layer >= layer_count {
                return Err(InferenceStateError::Malformed {
                    field: "recurrent_layer",
                });
            }
            previous = Some(layer);
            let expected_bytes = validate_spec(&state.spec, limits)?;
            if state.bytes.len() as u64 != expected_bytes {
                return Err(InferenceStateError::Malformed {
                    field: "recurrent_blob",
                });
            }
            if recurrent_digest(&state.spec, &state.bytes) != state.digest {
                return Err(InferenceStateError::RecurrentDigestMismatch { layer });
            }
        }
        Ok(())
    }
}

/// Checks one entry's geometry and returns its payload size in bytes.
fn validate_spec(
    spec: &RecurrentLayerSpec,
    limits: &StateCodecLimits,
) -> Result<u64, InferenceStateError> {
    if spec.dtype != ComputeDType::Float32 {
        return Err(InferenceStateError::IncompatibleState {
            field: "recurrent_dtype",
        });
    }
    if spec.shape.is_empty() {
        return Err(InferenceStateError::Malformed {
            field: "recurrent_shape",
        });
    }
    if spec.shape.len() > MAX_RECURRENT_RANK {
        return Err(InferenceStateError::LimitExceeded {
            field: "recurrent_rank",
        });
    }
    if spec.shape.contains(&0) {
        return Err(InferenceStateError::Malformed {
            field: "recurrent_shape",
        });
    }
    let elements = spec
        .shape
        .iter()
        .try_fold(1u64, |product, dim| product.checked_mul(*dim))
        .ok_or(InferenceStateError::LimitExceeded {
            field: "recurrent_shape",
        })?;
    let bytes = elements
        .checked_mul(ComputeDType::Float32.size_bytes())
        .ok_or(InferenceStateError::LimitExceeded {
            field: "recurrent_shape",
        })?;
    if bytes > limits.max_blob_bytes {
        return Err(InferenceStateError::LimitExceeded {
            field: "recurrent_blob",
        });
    }
    Ok(bytes)
}

/// The SHA-256 content digest of one recurrent layer: a domain tag, the layer
/// index, the dtype tag, the rank and dimensions, then the payload.
pub fn recurrent_digest(spec: &RecurrentLayerSpec, bytes: &[u8]) -> [u8; DIGEST_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(RECURRENT_DIGEST_DOMAIN);
    hasher.update(spec.layer.to_le_bytes());
    hasher.update([RECURRENT_DTYPE_TAG_FLOAT32]);
    hasher.update([spec.shape.len() as u8]);
    for dim in &spec.shape {
        hasher.update(dim.to_le_bytes());
    }
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Appends a section to an envelope body. The caller has validated it.
pub(crate) fn write_section(out: &mut Writer, section: &RecurrentSection) {
    out.u32(section.committed_tokens);
    out.u32(section.layers.len() as u32);
    for state in &section.layers {
        out.u32(state.spec.layer);
        out.u8(RECURRENT_DTYPE_TAG_FLOAT32);
        out.u8(state.spec.shape.len() as u8);
        for dim in &state.spec.shape {
            out.u64(*dim);
        }
        out.raw(&state.digest);
        out.blob(&state.bytes);
    }
}

/// Reads a section from an envelope body. No allocation is sized from a
/// declared count before that count is checked against the limits.
pub(crate) fn read_section(
    reader: &mut Reader<'_>,
    limits: &StateCodecLimits,
) -> Result<RecurrentSection, InferenceStateError> {
    let committed_tokens = reader.u32("recurrent_position")?;
    let count = reader.u32("recurrent_layers")?;
    if count > limits.max_layers {
        return Err(InferenceStateError::LimitExceeded {
            field: "recurrent_layers",
        });
    }
    let mut layers = Vec::new();
    for _ in 0..count {
        let layer = reader.u32("recurrent_layer")?;
        if reader.u8("recurrent_dtype")? != RECURRENT_DTYPE_TAG_FLOAT32 {
            return Err(InferenceStateError::Malformed {
                field: "recurrent_dtype",
            });
        }
        let rank = usize::from(reader.u8("recurrent_rank")?);
        if rank == 0 {
            return Err(InferenceStateError::Malformed {
                field: "recurrent_shape",
            });
        }
        if rank > MAX_RECURRENT_RANK {
            return Err(InferenceStateError::LimitExceeded {
                field: "recurrent_rank",
            });
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(reader.u64("recurrent_shape")?);
        }
        let digest: [u8; DIGEST_BYTES] = reader
            .take(DIGEST_BYTES, "recurrent_digest")?
            .try_into()
            .map_err(|_| InferenceStateError::Malformed {
                field: "recurrent_digest",
            })?;
        let bytes = reader.blob("recurrent_blob", limits.max_blob_bytes)?;
        layers.push(RecurrentLayerState {
            spec: RecurrentLayerSpec {
                layer,
                dtype: ComputeDType::Float32,
                shape,
            },
            digest,
            bytes,
        });
    }
    Ok(RecurrentSection {
        committed_tokens,
        layers,
    })
}

/// Checks an envelope's recurrent section against the layers a destination
/// expects. `expected` must be strictly ascending by layer. A destination
/// without recurrent layers passes an empty slice, so any section it receives
/// is refused as an unexpected layer set.
pub fn admit_recurrent(
    section: Option<&RecurrentSection>,
    expected: &[RecurrentLayerSpec],
) -> Result<(), InferenceStateError> {
    if expected
        .windows(2)
        .any(|pair| pair[0].layer >= pair[1].layer)
    {
        return Err(InferenceStateError::Malformed {
            field: "expected_recurrent_layers",
        });
    }
    let found: &[RecurrentLayerState] = section.map_or(&[], |section| section.layers.as_slice());
    if found.len() != expected.len() {
        return Err(InferenceStateError::IncompatibleState {
            field: "recurrent_layers",
        });
    }
    for (state, want) in found.iter().zip(expected) {
        if state.spec.layer != want.layer {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_layers",
            });
        }
        if state.spec.dtype != want.dtype {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_dtype",
            });
        }
        if state.spec.shape != want.shape {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_shape",
            });
        }
    }
    Ok(())
}

/// One recurrent slot of a cache and the layer whose state it holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecurrentSlotSource<'a> {
    pub layer: u32,
    pub slot: &'a str,
}

/// Reads the committed values of a cache's recurrent slots into a section.
///
/// Refused, and nothing is returned, unless the cache has no uncommitted
/// recurrent values, every committed slot is named exactly once, the layers
/// are unique and ascending, and each Provider tensor has the shape its binding
/// records and the element count that shape implies.
pub fn capture_recurrent_section(
    provider: &dyn ProviderExecutionApi,
    cache: &KvCache,
    sources: &[RecurrentSlotSource<'_>],
    committed_tokens: u32,
) -> Result<RecurrentSection, InferenceStateError> {
    if !cache.pending_recurrent_resources.is_empty() {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent state has uncommitted values",
        });
    }
    let named: BTreeSet<&str> = sources.iter().map(|source| source.slot).collect();
    if named.len() != sources.len()
        || named.len() != cache.recurrent_resources.len()
        || !named
            .iter()
            .all(|slot| cache.recurrent_resources.contains_key(*slot))
    {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots do not match the cache",
        });
    }
    if sources
        .windows(2)
        .any(|pair| pair[0].layer >= pair[1].layer)
    {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent layers must be unique and ascending",
        });
    }
    let mut layers = Vec::with_capacity(sources.len());
    for source in sources {
        let binding = &cache.recurrent_resources[source.slot];
        let layer = source.layer;
        let tensor: HostTensor = provider
            .read_tensor(&binding.resource)
            .ok_or(InferenceStateError::MissingTensor { layer })?;
        if tensor.shape != binding.shape {
            return Err(InferenceStateError::InvalidTensorShape { layer });
        }
        let spec = RecurrentLayerSpec {
            layer,
            dtype: ComputeDType::Float32,
            shape: binding.shape.clone(),
        };
        let elements = spec
            .shape
            .iter()
            .try_fold(1u64, |product, dim| product.checked_mul(*dim))
            .ok_or(InferenceStateError::InvalidTensorShape { layer })?;
        if tensor.data.len() as u64 != elements {
            return Err(InferenceStateError::InvalidTensorShape { layer });
        }
        let mut bytes = Vec::with_capacity(tensor.data.len() * 4);
        for value in &tensor.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        layers.push(RecurrentLayerState::new(spec, bytes));
    }
    Ok(RecurrentSection {
        committed_tokens,
        layers,
    })
}
