//! Recurrent state section of the inference state envelope (format version 4).
//!
//! Recurrent state is the fixed-size state a linear-attention or gated-delta
//! layer carries from one token to the next. [`crate::inference_state`] refuses
//! it by default. This module gives it a versioned, self-describing section:
//!
//! - Format version [`RECURRENT_STATE_FORMAT_VERSION`] (4) is written only when
//!   an envelope carries a section. An envelope without one is still written as
//!   format version 2, byte for byte as before, so KV-only exports do not change.
//!   Version 3 was never written by a session or a Runtime path and is retired:
//!   it is refused like any unknown version, so an old file is never misread.
//! - The section follows the version 2 body. It records the committed token
//!   count the state was produced at, the layers that keep no K/V, then one
//!   entry per recurrent slot in strictly ascending (layer, slot) order: the
//!   layer index, the slot name, the dtype tag, the shape (rank and
//!   dimensions), a SHA-256 content digest and the little-endian Float32
//!   payload. A layer may hold several slots (a convolution and a delta-rule
//!   state), and a layer may hold both K/V and slots.
//! - The K and V blobs of a layer listed as keeping no K/V stay in their place
//!   in the body and are empty; every other layer's blobs have the full size.
//! - The digest covers the layer, slot, dtype, shape and payload. It is an
//!   unkeyed SHA-256 stored in the envelope, so it detects corruption and a
//!   payload altered without recomputing it; it does not authenticate the
//!   envelope, and anyone who recomputes the digest and the envelope checksum
//!   makes a payload that is accepted. Nothing in this module authenticates a
//!   payload.
//! - Readers that only know versions 1 and 2 refuse a version 4 envelope with
//!   [`InferenceStateError::UnsupportedFormatVersion`], which names the version.
//!
//! The destination derives what it expects ([`RecurrentExpectation`]) from its
//! decode graph's recurrent bindings and its own configuration, never from the
//! envelope. Admission ([`admit_recurrent`]) requires exactly those slots, with
//! the same dtype and shape, and exactly those layers without K/V. Capture
//! ([`capture_recurrent_section`]) reads the committed values of a cache's
//! recurrent slots through the Provider, and refuses uncommitted, missing or
//! unexpected slots. Binding restored tensors into a destination cache is done
//! by `InferenceStateStore::import_bound_with_recurrent`.

use crate::execution_graph::{GraphRecurrentStateBinding, is_valid_recurrent_slot_name};
use crate::inference_state::{InferenceStateError, Reader, StateCodecLimits, Writer};
use crate::tensor::HostTensor;
use crate::{ComputeDType, KvCache};
use magnetar_provider_api::provider_api::ProviderExecutionApi;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The format version that carries the recurrent section.
pub const RECURRENT_STATE_FORMAT_VERSION: u16 = 4;
/// The format version an earlier draft of the section used. It is never read
/// or written: no session or Runtime path ever produced it.
pub(crate) const RETIRED_RECURRENT_FORMAT_VERSION: u16 = 3;
/// Largest rank a recurrent state tensor may declare.
pub const MAX_RECURRENT_RANK: usize = 4;
/// Dtype tag of the only recurrent payload this format writes: Float32.
const RECURRENT_DTYPE_TAG_FLOAT32: u8 = 1;
/// Domain tag of the per-slot content digest.
const RECURRENT_DIGEST_DOMAIN: &[u8] = b"magnetar-recurrent-state-v2";
const DIGEST_BYTES: usize = 32;

/// The layer, slot, dtype and shape a recurrent state tensor must have.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentLayerSpec {
    pub layer: u32,
    /// The graph's slot name within the layer.
    pub slot: String,
    pub dtype: ComputeDType,
    pub shape: Vec<u64>,
}

/// One recurrent slot's state: its declared geometry, the SHA-256 digest of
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
    /// The layers that keep no K/V, strictly ascending. Their K and V blobs
    /// are empty; every other layer's blobs are not.
    pub kv_less_layers: Vec<u32>,
    /// Strictly ascending by (layer, slot): a slot appears at most once.
    pub slots: Vec<RecurrentLayerState>,
}

impl RecurrentSection {
    /// The layer, slot, dtype and shape of every entry, in order.
    pub fn specs(&self) -> Vec<RecurrentLayerSpec> {
        self.slots.iter().map(|state| state.spec.clone()).collect()
    }

    /// Total payload bytes of the section, saturating at `u64::MAX`.
    pub fn payload_bytes(&self) -> u64 {
        self.slots.iter().fold(0u64, |total, state| {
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
        if self.slots.is_empty() {
            return Err(InferenceStateError::Malformed {
                field: "recurrent_layers",
            });
        }
        if self.slots.len() as u64 > u64::from(limits.max_blobs) {
            return Err(InferenceStateError::LimitExceeded {
                field: "recurrent_layers",
            });
        }
        if self
            .kv_less_layers
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
            || self
                .kv_less_layers
                .iter()
                .any(|layer| *layer >= layer_count)
        {
            return Err(InferenceStateError::Malformed {
                field: "kv_less_layers",
            });
        }
        let mut previous: Option<(u32, &str)> = None;
        for state in &self.slots {
            let layer = state.spec.layer;
            let key = (layer, state.spec.slot.as_str());
            // Duplicated or out-of-order entries break the ascending order.
            if previous.is_some_and(|before| key <= before) {
                return Err(InferenceStateError::Malformed {
                    field: "recurrent_layer",
                });
            }
            if layer >= layer_count {
                return Err(InferenceStateError::Malformed {
                    field: "recurrent_layer",
                });
            }
            previous = Some(key);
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
    if !is_valid_recurrent_slot_name(&spec.slot) {
        return Err(InferenceStateError::Malformed {
            field: "recurrent_slot",
        });
    }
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

/// The SHA-256 content digest of one recurrent slot: a domain tag, the layer
/// index, the slot name, the dtype tag, the rank and dimensions, then the
/// payload.
pub fn recurrent_digest(spec: &RecurrentLayerSpec, bytes: &[u8]) -> [u8; DIGEST_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(RECURRENT_DIGEST_DOMAIN);
    hasher.update(spec.layer.to_le_bytes());
    hasher.update((spec.slot.len() as u64).to_le_bytes());
    hasher.update(spec.slot.as_bytes());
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
    out.u32(section.kv_less_layers.len() as u32);
    for layer in &section.kv_less_layers {
        out.u32(*layer);
    }
    out.u32(section.slots.len() as u32);
    for state in &section.slots {
        out.u32(state.spec.layer);
        out.text(&state.spec.slot);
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
    let kv_less_count = reader.u32("kv_less_layers")?;
    if kv_less_count > limits.max_layers {
        return Err(InferenceStateError::LimitExceeded {
            field: "kv_less_layers",
        });
    }
    let mut kv_less_layers = Vec::new();
    for _ in 0..kv_less_count {
        kv_less_layers.push(reader.u32("kv_less_layers")?);
    }
    let count = reader.u32("recurrent_layers")?;
    if count > limits.max_blobs {
        return Err(InferenceStateError::LimitExceeded {
            field: "recurrent_layers",
        });
    }
    let mut slots = Vec::new();
    for _ in 0..count {
        let layer = reader.u32("recurrent_layer")?;
        let slot = reader.text("recurrent_slot", limits)?;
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
        slots.push(RecurrentLayerState {
            spec: RecurrentLayerSpec {
                layer,
                slot,
                dtype: ComputeDType::Float32,
                shape,
            },
            digest,
            bytes,
        });
    }
    Ok(RecurrentSection {
        committed_tokens,
        kv_less_layers,
        slots,
    })
}

/// One recurrent slot a destination expects: the geometry the envelope must
/// carry, and the cache key and layout key the restored tensor is bound under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentSlotTarget {
    pub spec: RecurrentLayerSpec,
    /// The graph's recurrent resource id: the key of the cache's slot.
    pub resource_id: String,
    pub compatibility_key: String,
}

/// What a destination requires of an envelope's recurrent state. The default
/// expects none: no slots, and no layer without K/V.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RecurrentExpectation {
    /// The layers the destination's configuration says keep no K/V, strictly
    /// ascending (`kv_less_layers_of`).
    pub kv_less_layers: Vec<u32>,
    /// Strictly ascending by (layer, slot).
    pub slots: Vec<RecurrentSlotTarget>,
}

impl RecurrentExpectation {
    /// The expectation of a model whose decode graph declares `bindings` and
    /// whose configuration keeps no K/V on `kv_less_layers`. The slots come
    /// from the graph's own metadata, never from a cache's contents.
    pub fn from_bindings(
        bindings: &[GraphRecurrentStateBinding],
        kv_less_layers: Vec<u32>,
    ) -> Result<Self, InferenceStateError> {
        let mut slots: Vec<RecurrentSlotTarget> = bindings
            .iter()
            .map(|binding| {
                let layout = &binding.layout;
                RecurrentSlotTarget {
                    spec: RecurrentLayerSpec {
                        layer: layout.layer,
                        slot: layout.slot.clone(),
                        dtype: ComputeDType::Float32,
                        shape: layout.descriptor.shape.dimensions.clone(),
                    },
                    resource_id: layout.resource_id.clone(),
                    compatibility_key: layout.compatibility_key.clone(),
                }
            })
            .collect();
        slots.sort_by(|a, b| (a.spec.layer, &a.spec.slot).cmp(&(b.spec.layer, &b.spec.slot)));
        let expectation = Self {
            kv_less_layers,
            slots,
        };
        expectation.check_order()?;
        Ok(expectation)
    }

    /// Whether the lists are strictly ascending and the slot names valid.
    fn check_order(&self) -> Result<(), InferenceStateError> {
        let ordered = self.kv_less_layers.windows(2).all(|pair| pair[0] < pair[1])
            && self.slots.windows(2).all(|pair| {
                (pair[0].spec.layer, &pair[0].spec.slot) < (pair[1].spec.layer, &pair[1].spec.slot)
            })
            && self
                .slots
                .iter()
                .all(|slot| is_valid_recurrent_slot_name(&slot.spec.slot));
        if ordered {
            Ok(())
        } else {
            Err(InferenceStateError::Malformed {
                field: "expected_recurrent_layers",
            })
        }
    }
}

/// Checks an envelope's recurrent section against what a destination
/// expects. A destination without recurrent state passes the default
/// expectation, so any section it receives is refused as an unexpected slot
/// set.
pub fn admit_recurrent(
    section: Option<&RecurrentSection>,
    expected: &RecurrentExpectation,
) -> Result<(), InferenceStateError> {
    expected.check_order()?;
    let found: &[RecurrentLayerState] = section.map_or(&[], |section| section.slots.as_slice());
    if found.len() != expected.slots.len() {
        return Err(InferenceStateError::IncompatibleState {
            field: "recurrent_layers",
        });
    }
    for (state, want) in found.iter().zip(&expected.slots) {
        if state.spec.layer != want.spec.layer || state.spec.slot != want.spec.slot {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_layers",
            });
        }
        if state.spec.dtype != want.spec.dtype {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_dtype",
            });
        }
        if state.spec.shape != want.spec.shape {
            return Err(InferenceStateError::IncompatibleState {
                field: "recurrent_shape",
            });
        }
    }
    let kv_less: &[u32] = section.map_or(&[], |section| section.kv_less_layers.as_slice());
    if kv_less != expected.kv_less_layers.as_slice() {
        return Err(InferenceStateError::IncompatibleState {
            field: "kv_less_layers",
        });
    }
    Ok(())
}

/// Reads the committed values of a cache's recurrent slots into a section.
///
/// Refused, and nothing is returned, unless the cache has no uncommitted
/// recurrent values, its slots are exactly the expected ones, each binding has
/// the expected shape and layout key, and each Provider tensor has the shape
/// its binding records and the element count that shape implies.
pub fn capture_recurrent_section(
    provider: &dyn ProviderExecutionApi,
    cache: &KvCache,
    expected: &RecurrentExpectation,
    committed_tokens: u32,
) -> Result<RecurrentSection, InferenceStateError> {
    if !cache.pending_recurrent_resources.is_empty() {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent state has uncommitted values",
        });
    }
    expected
        .check_order()
        .map_err(|_| InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots must be unique and ascending",
        })?;
    let named: BTreeSet<&str> = expected
        .slots
        .iter()
        .map(|target| target.resource_id.as_str())
        .collect();
    if named.len() != expected.slots.len()
        || named.len() != cache.recurrent_resources.len()
        || !named
            .iter()
            .all(|resource| cache.recurrent_resources.contains_key(*resource))
    {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots do not match the cache",
        });
    }
    let mut slots = Vec::with_capacity(expected.slots.len());
    for target in &expected.slots {
        let binding = &cache.recurrent_resources[target.resource_id.as_str()];
        let layer = target.spec.layer;
        if binding.compatibility_key != target.compatibility_key {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "recurrent state was written with another layout",
            });
        }
        if binding.shape != target.spec.shape {
            return Err(InferenceStateError::InvalidTensorShape { layer });
        }
        let tensor: HostTensor = provider
            .read_tensor(&binding.resource)
            .ok_or(InferenceStateError::MissingTensor { layer })?;
        if tensor.shape != binding.shape {
            return Err(InferenceStateError::InvalidTensorShape { layer });
        }
        let elements = target
            .spec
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
        slots.push(RecurrentLayerState::new(target.spec.clone(), bytes));
    }
    Ok(RecurrentSection {
        committed_tokens,
        kv_less_layers: expected.kv_less_layers.clone(),
        slots,
    })
}
