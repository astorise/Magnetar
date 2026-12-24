//! Runtime-owned versioned inference state snapshot and portable export/import.
//!
//! This is the Runtime local state codec and admission for `D10` (versioned
//! state snapshot) and `G07` (authorized portable state export/import) of
//! `openspec/specs/inference-state-transfer`.
//!
//! Supported profile (initial, explicit):
//!
//! - Envelope format version [`STATE_FORMAT_VERSION`] (2). Readers accept only
//!   the versions in [`SUPPORTED_STATE_FORMAT_VERSIONS`]; anything else is
//!   rejected with [`InferenceStateError::UnsupportedFormatVersion`]. Version 2
//!   appends an optional token digest ([`token_identity_digest`]) to the body.
//!   Version 1 envelopes have no such field and decode with no token identity,
//!   which a restore refuses unless its destination opts in.
//! - Format version [`RECURRENT_STATE_FORMAT_VERSION`] (4) is written only when
//!   an envelope carries a recurrent state section
//!   ([`crate::inference_state_recurrent`]). Envelopes without one are written
//!   as version 2, byte for byte as before. A reader that stops at version 2
//!   refuses a version 4 envelope with `UnsupportedFormatVersion`. Version 3
//!   is retired and refused the same way.
//!   Migration from the retired version 3: it was written only by
//!   `capture_kv_state_with_recurrent` and `encode_envelope` between the commit
//!   that added the recurrent section and its replacement, and no envelope of
//!   it is read any more; re-capture the session as version 4. The API moved
//!   with it: `RecurrentSlotSource` is gone, and `capture_kv_state_with_recurrent`,
//!   `admit_state_with_recurrent` and `import_with_recurrent` take the recurrent
//!   expectation and entries of this module instead.
//! - Schema [`KV_DENSE_F32_SCHEMA`]: dense, contiguous, Float32 K and V blobs
//!   for every layer of one KV cache that keeps K/V (a layer the section lists
//!   as keeping none has empty blobs), the committed token count and position
//!   range, and the sampling RNG state when the source exposes it.
//! - Capture ([`capture_kv_state`]) reads the live K/V tensors through
//!   `Provider::read_tensor`. Restore admits the payload host-side
//!   ([`InferenceStateStore::import`]) and binds it into fresh Provider
//!   resources and `MemoryManager` allocations ([`InferenceStateStore::import_bound`]).
//! - The Runtime entry points are `Runtime::export_session_state` and
//!   `Runtime::import_session_state`, which create the resumed session and
//!   attach the restored cache to it. Both are refused with
//!   [`InferenceStateError::TransferDisabled`] until
//!   `Runtime::enable_inference_state_transfer` is called.
//!
//! An envelope holds only plain data: no native handles, no Provider or Device
//! bindings, no credentials. The SHA-256 checksum proves integrity only; it
//! grants no trust. Trust comes from the explicit authorization context
//! (tenant, trusted sources, destination set, single-use nonce, expiry) and
//! from the identity and layout checks. Authentication and encryption in
//! transit belong to the transport adapter, outside this module.

use crate::inference_state_recurrent::{
    RECURRENT_STATE_FORMAT_VERSION, RETIRED_RECURRENT_FORMAT_VERSION, RecurrentExpectation,
    RecurrentSection, admit_recurrent, capture_recurrent_section, read_section, write_section,
};
use crate::tensor::HostTensor;
use crate::{
    AdapterSetId, ComputeDType, DTypeDescriptor, GenerationModelReference, InferenceSessionId,
    KvCache, KvCacheError, KvCacheId, KvCacheLayoutFormat, KvCacheLayoutMetadata,
    KvCacheLifecycleState, KvCacheManager, KvLayerResourceBinding, MemoryAllocationClass,
    MemoryAllocationId, MemoryAllocationOwner, MemoryManager, RecurrentStateResourceBinding,
    SamplingRngState, TensorResourceId, TokenId,
};
use magnetar_provider_api::provider_api::{ProviderExecutionApi, TensorValueAdmissionError};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    ops::RangeInclusive,
};

/// Eight-byte envelope magic: `MGSTATE` plus a format-family byte.
pub const STATE_ENVELOPE_MAGIC: [u8; 8] = *b"MGSTATE\x01";
/// The format version this build writes.
pub const STATE_FORMAT_VERSION: u16 = 2;
/// The format versions this build can read, except the retired version 3
/// that [`decode_envelope_within`] refuses inside this range. Widening this
/// range is a public compatibility change and needs its own migration note.
pub const SUPPORTED_STATE_FORMAT_VERSIONS: RangeInclusive<u16> = 1..=4;
/// The first format version that carries the optional token digest.
const TOKEN_DIGEST_FORMAT_VERSION: u16 = 2;
/// Domain tag of the token identity digest, so it cannot collide with another
/// SHA-256 over the same bytes.
const TOKEN_IDENTITY_DOMAIN: &[u8] = b"magnetar-token-identity-v1";
/// Schema identifier of the dense Float32 KV payload.
pub const KV_DENSE_F32_SCHEMA: &str = "kv-dense-f32/1";

pub(crate) const HEADER_BYTES: usize = 8 + 2 + 2 + 8;
pub(crate) const CHECKSUM_BYTES: usize = 32;
const DTYPE_TAG_FLOAT32: u8 = 1;
const MAX_DESTINATIONS: u32 = 1024;

/// Bounds applied while parsing and validating an envelope. Every declared
/// length is checked against these before any allocation is sized from it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateCodecLimits {
    pub max_envelope_bytes: u64,
    pub max_blob_bytes: u64,
    pub max_blobs: u32,
    pub max_layers: u32,
    pub max_committed_tokens: u32,
    pub max_rng_bytes: u32,
    pub max_text_bytes: u16,
}

impl Default for StateCodecLimits {
    fn default() -> Self {
        Self {
            max_envelope_bytes: 512 * 1024 * 1024,
            max_blob_bytes: 256 * 1024 * 1024,
            max_blobs: 4096,
            max_layers: 512,
            max_committed_tokens: 262_144,
            max_rng_bytes: 256,
            max_text_bytes: 256,
        }
    }
}

/// Model, tokenizer, component and adapter identities the state was produced
/// under. Digests use the `sha256:<64 lowercase hex>` form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateIdentity {
    pub model_digest: String,
    pub model_revision: String,
    pub tokenizer_id: String,
    pub component_id: String,
    pub adapter_digest: Option<String>,
}

/// Geometry of the payload. Version 1 requires uniform per-layer rows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateLayout {
    pub dtype: ComputeDType,
    pub layer_count: u32,
    /// Float32 elements per committed token, per layer, for K and for V.
    pub row_elements: u32,
}

/// The committed token boundary the payload represents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatePosition {
    pub committed_tokens: u32,
    pub position_start: u64,
    pub position_end_exclusive: u64,
}

/// Explicit authorization context. Carried in the envelope, so it is
/// tamper-evident, but it is only as trustworthy as the transport that
/// delivered it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateAuthorization {
    pub tenant: String,
    pub source_node: String,
    pub destination_nodes: BTreeSet<String>,
    /// Unique per export. Single-use envelopes are rejected once admitted.
    pub envelope_id: String,
    /// `true` for exports, `false` for local snapshots that may be restored
    /// more than once.
    pub single_use: bool,
    pub expires_at_millis: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateBlobKind {
    Key,
    Value,
}

/// One layer's K or V payload as little-endian Float32 bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateBlob {
    pub layer: u32,
    pub kind: StateBlobKind,
    pub bytes: Vec<u8>,
}

/// A decoded, structurally validated state envelope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceStateEnvelope {
    pub schema: String,
    pub identity: StateIdentity,
    pub layout: StateLayout,
    pub position: StatePosition,
    pub rng_state: Vec<u8>,
    pub authorization: StateAuthorization,
    pub blobs: Vec<StateBlob>,
    /// The `sha256:` digest of the prompt and committed token ids the state was
    /// produced under ([`token_identity_digest`]). `None` for an envelope with
    /// no token identity: every version 1 envelope, and any capture that was
    /// not given the tokens.
    pub token_digest: Option<String>,
    /// The recurrent state section, present only in a format version 3
    /// envelope. `None` for KV-only state, which is the existing shape.
    pub recurrent: Option<RecurrentSection>,
}

impl InferenceStateEnvelope {
    /// Total payload bytes: the K and V blobs, plus any recurrent state.
    pub fn payload_bytes(&self) -> u64 {
        let kv = self
            .blobs
            .iter()
            .map(|blob| blob.bytes.len() as u64)
            .sum::<u64>();
        kv.saturating_add(
            self.recurrent
                .as_ref()
                .map_or(0, RecurrentSection::payload_bytes),
        )
    }
}

/// Fail-closed errors. `Display` names categories, fields and numbers only; it
/// never prints identities, digests, nonces or payload bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InferenceStateError {
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedFormatVersion {
        found: u16,
    },
    NonZeroReserved,
    IntegrityMismatch,
    LimitExceeded {
        field: &'static str,
    },
    Malformed {
        field: &'static str,
    },
    IncompatibleState {
        field: &'static str,
    },
    Unauthorized {
        reason: &'static str,
    },
    Expired,
    Replayed,
    QuotaExceeded {
        field: &'static str,
    },
    SessionAlreadyPresent,
    CaptureUnsupported {
        reason: &'static str,
    },
    MissingTensor {
        layer: u32,
    },
    InvalidTensorShape {
        layer: u32,
    },
    /// The envelope was admitted, but a local resource could not be bound.
    Binding {
        field: &'static str,
    },
    /// Portable state transfer is off on this Runtime (the default). Nothing
    /// is captured, admitted or published.
    TransferDisabled,
    /// Portable state transfer was already enabled on this Runtime. The
    /// existing store, its replay ledger and its admitted state are kept.
    TransferAlreadyEnabled,
    /// The envelope's token digest does not match the prompt and committed
    /// tokens the restore was given. Nothing is admitted or published.
    TokenIdentityMismatch,
    /// The envelope carries no token identity (a version 1 envelope, or one
    /// captured without its tokens), and the restore did not opt in to such
    /// state. Nothing is admitted or published.
    TokenIdentityAbsent,
    /// A recurrent layer's payload does not match its content digest, so the
    /// payload was altered or corrupted. Nothing is admitted or published.
    RecurrentDigestMismatch {
        layer: u32,
    },
}

impl fmt::Display for InferenceStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("inference state envelope is truncated"),
            Self::TrailingBytes => f.write_str("inference state envelope has trailing bytes"),
            Self::BadMagic => f.write_str("inference state envelope magic mismatch"),
            Self::UnsupportedFormatVersion { found } => {
                write!(f, "inference state format version {found} is not supported")
            }
            Self::NonZeroReserved => f.write_str("inference state reserved header bits are set"),
            Self::IntegrityMismatch => f.write_str("inference state checksum mismatch"),
            Self::LimitExceeded { field } => {
                write!(f, "inference state field `{field}` exceeds its limit")
            }
            Self::Malformed { field } => write!(f, "inference state field `{field}` is malformed"),
            Self::IncompatibleState { field } => {
                write!(f, "inference state is incompatible at `{field}`")
            }
            Self::Unauthorized { reason } => {
                write!(f, "inference state is not authorized: {reason}")
            }
            Self::Expired => f.write_str("inference state authorization has expired"),
            Self::Replayed => f.write_str("inference state envelope was already consumed"),
            Self::QuotaExceeded { field } => {
                write!(f, "inference state exceeds destination quota `{field}`")
            }
            Self::SessionAlreadyPresent => {
                f.write_str("session already holds inference state; import refused")
            }
            Self::CaptureUnsupported { reason } => {
                write!(f, "inference state capture unsupported: {reason}")
            }
            Self::MissingTensor { layer } => {
                write!(
                    f,
                    "KV tensor for layer {layer} is not readable from the Provider"
                )
            }
            Self::InvalidTensorShape { layer } => {
                write!(
                    f,
                    "KV tensor for layer {layer} has an unexpected element count"
                )
            }
            Self::Binding { field } => {
                write!(f, "inference state could not be bound at `{field}`")
            }
            Self::TransferDisabled => {
                write!(f, "portable inference state transfer is not enabled")
            }
            Self::TransferAlreadyEnabled => {
                f.write_str("portable inference state transfer is already enabled")
            }
            Self::TokenIdentityMismatch => f.write_str(
                "inference state does not match the supplied prompt or committed tokens",
            ),
            Self::TokenIdentityAbsent => f.write_str(
                "inference state carries no token identity and the restore did not opt in",
            ),
            Self::RecurrentDigestMismatch { layer } => write!(
                f,
                "recurrent state for layer {layer} does not match its content digest"
            ),
        }
    }
}

impl Error for InferenceStateError {}

fn text_ok(
    value: &str,
    field: &'static str,
    limits: &StateCodecLimits,
) -> Result<(), InferenceStateError> {
    if value.is_empty() {
        return Err(InferenceStateError::Malformed { field });
    }
    if value.len() > usize::from(limits.max_text_bytes) {
        return Err(InferenceStateError::LimitExceeded { field });
    }
    if !value.bytes().all(|byte| {
        byte.is_ascii_alphanumeric()
            || matches!(byte, b'.' | b'_' | b'-' | b':' | b'/' | b'@' | b'+')
    }) {
        return Err(InferenceStateError::Malformed { field });
    }
    Ok(())
}

fn digest_ok(value: &str, field: &'static str) -> Result<(), InferenceStateError> {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return Err(InferenceStateError::Malformed { field });
    };
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(InferenceStateError::Malformed { field });
    }
    Ok(())
}

impl InferenceStateEnvelope {
    /// Structural and semantic validation shared by encode and decode.
    pub fn validate(&self, limits: &StateCodecLimits) -> Result<(), InferenceStateError> {
        if self.schema != KV_DENSE_F32_SCHEMA {
            return Err(InferenceStateError::IncompatibleState { field: "schema" });
        }
        digest_ok(&self.identity.model_digest, "model_digest")?;
        text_ok(&self.identity.model_revision, "model_revision", limits)?;
        text_ok(&self.identity.tokenizer_id, "tokenizer_id", limits)?;
        text_ok(&self.identity.component_id, "component_id", limits)?;
        if let Some(adapter) = &self.identity.adapter_digest {
            digest_ok(adapter, "adapter_digest")?;
        }
        if let Some(token_digest) = &self.token_digest {
            digest_ok(token_digest, "token_digest")?;
        }

        if self.layout.dtype != ComputeDType::Float32 {
            return Err(InferenceStateError::IncompatibleState { field: "dtype" });
        }
        if self.layout.layer_count == 0 {
            return Err(InferenceStateError::Malformed {
                field: "layer_count",
            });
        }
        if self.layout.layer_count > limits.max_layers {
            return Err(InferenceStateError::LimitExceeded {
                field: "layer_count",
            });
        }
        if self.layout.row_elements == 0 {
            return Err(InferenceStateError::Malformed {
                field: "row_elements",
            });
        }

        if self.position.committed_tokens > limits.max_committed_tokens {
            return Err(InferenceStateError::LimitExceeded {
                field: "committed_tokens",
            });
        }
        if self
            .position
            .position_end_exclusive
            .checked_sub(self.position.position_start)
            != Some(u64::from(self.position.committed_tokens))
        {
            return Err(InferenceStateError::Malformed { field: "position" });
        }

        if self.rng_state.len() > limits.max_rng_bytes as usize {
            return Err(InferenceStateError::LimitExceeded { field: "rng_state" });
        }

        text_ok(&self.authorization.tenant, "tenant", limits)?;
        text_ok(&self.authorization.source_node, "source_node", limits)?;
        text_ok(&self.authorization.envelope_id, "envelope_id", limits)?;
        if self.authorization.destination_nodes.is_empty() {
            return Err(InferenceStateError::Malformed {
                field: "destination_nodes",
            });
        }
        for destination in &self.authorization.destination_nodes {
            text_ok(destination, "destination_nodes", limits)?;
        }

        if let Some(section) = &self.recurrent {
            section.validate(
                self.layout.layer_count,
                self.position.committed_tokens,
                limits,
            )?;
        }

        let expected_blobs = u64::from(self.layout.layer_count) * 2;
        if expected_blobs > u64::from(limits.max_blobs) {
            return Err(InferenceStateError::LimitExceeded { field: "blobs" });
        }
        if self.blobs.len() as u64 != expected_blobs {
            return Err(InferenceStateError::Malformed { field: "blobs" });
        }
        let expected_bytes = u64::from(self.position.committed_tokens)
            .checked_mul(u64::from(self.layout.row_elements))
            .and_then(|elements| elements.checked_mul(ComputeDType::Float32.size_bytes()))
            .ok_or(InferenceStateError::LimitExceeded { field: "blob" })?;
        if expected_bytes > limits.max_blob_bytes {
            return Err(InferenceStateError::LimitExceeded { field: "blob" });
        }
        let kv_less: &[u32] = self
            .recurrent
            .as_ref()
            .map_or(&[], |section| section.kv_less_layers.as_slice());
        for (index, blob) in self.blobs.iter().enumerate() {
            let layer = (index / 2) as u32;
            let kind = if index % 2 == 0 {
                StateBlobKind::Key
            } else {
                StateBlobKind::Value
            };
            if blob.layer != layer || blob.kind != kind {
                return Err(InferenceStateError::Malformed {
                    field: "blob_order",
                });
            }
            // A blob is empty if and only if its layer is listed as keeping no
            // K/V: the list is the only way a layer's K/V is declared absent.
            let size = if kv_less.contains(&layer) {
                0
            } else {
                expected_bytes
            };
            if blob.bytes.len() as u64 != size {
                return Err(InferenceStateError::Malformed { field: "blob_size" });
            }
        }
        Ok(())
    }
}

pub(crate) struct Writer {
    pub(crate) bytes: Vec<u8>,
}

impl Writer {
    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }
    pub(crate) fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn text(&mut self, value: &str) {
        self.u16(value.len() as u16);
        self.bytes.extend_from_slice(value.as_bytes());
    }
    pub(crate) fn blob(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.bytes.extend_from_slice(value);
    }
    pub(crate) fn raw(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }
    fn optional_text(&mut self, value: Option<&str>) {
        match value {
            Some(text) => {
                self.u8(1);
                self.text(text);
            }
            None => self.u8(0),
        }
    }
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn take(
        &mut self,
        count: usize,
        field: &'static str,
    ) -> Result<&'a [u8], InferenceStateError> {
        let end = self
            .position
            .checked_add(count)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(InferenceStateError::Malformed { field })?;
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }
    pub(crate) fn u8(&mut self, field: &'static str) -> Result<u8, InferenceStateError> {
        Ok(self.take(1, field)?[0])
    }
    pub(crate) fn u16(&mut self, field: &'static str) -> Result<u16, InferenceStateError> {
        let raw = self.take(2, field)?;
        Ok(u16::from_le_bytes([raw[0], raw[1]]))
    }
    pub(crate) fn u32(&mut self, field: &'static str) -> Result<u32, InferenceStateError> {
        let raw = self.take(4, field)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }
    pub(crate) fn u64(&mut self, field: &'static str) -> Result<u64, InferenceStateError> {
        let raw = self.take(8, field)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(raw);
        Ok(u64::from_le_bytes(array))
    }
    pub(crate) fn flag(&mut self, field: &'static str) -> Result<bool, InferenceStateError> {
        match self.u8(field)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(InferenceStateError::Malformed { field }),
        }
    }
    pub(crate) fn text(
        &mut self,
        field: &'static str,
        limits: &StateCodecLimits,
    ) -> Result<String, InferenceStateError> {
        let length = usize::from(self.u16(field)?);
        if length > usize::from(limits.max_text_bytes) {
            return Err(InferenceStateError::LimitExceeded { field });
        }
        let raw = self.take(length, field)?;
        String::from_utf8(raw.to_vec()).map_err(|_| InferenceStateError::Malformed { field })
    }
    pub(crate) fn blob(
        &mut self,
        field: &'static str,
        max: u64,
    ) -> Result<Vec<u8>, InferenceStateError> {
        let length = self.u64(field)?;
        if length > max {
            return Err(InferenceStateError::LimitExceeded { field });
        }
        let length =
            usize::try_from(length).map_err(|_| InferenceStateError::LimitExceeded { field })?;
        Ok(self.take(length, field)?.to_vec())
    }
    pub(crate) fn optional_text(
        &mut self,
        field: &'static str,
        limits: &StateCodecLimits,
    ) -> Result<Option<String>, InferenceStateError> {
        if self.flag(field)? {
            Ok(Some(self.text(field, limits)?))
        } else {
            Ok(None)
        }
    }
}

pub(crate) fn checksum(bytes: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Serializes and validates an envelope. Refuses anything [`decode_envelope`]
/// would refuse.
pub fn encode_envelope(
    envelope: &InferenceStateEnvelope,
    limits: &StateCodecLimits,
) -> Result<Vec<u8>, InferenceStateError> {
    envelope.validate(limits)?;

    let mut body = Writer { bytes: Vec::new() };
    body.text(&envelope.schema);
    body.text(&envelope.identity.model_digest);
    body.text(&envelope.identity.model_revision);
    body.text(&envelope.identity.tokenizer_id);
    body.text(&envelope.identity.component_id);
    body.optional_text(envelope.identity.adapter_digest.as_deref());
    body.u8(DTYPE_TAG_FLOAT32);
    body.u32(envelope.layout.layer_count);
    body.u32(envelope.layout.row_elements);
    body.u32(envelope.position.committed_tokens);
    body.u64(envelope.position.position_start);
    body.u64(envelope.position.position_end_exclusive);
    body.blob(&envelope.rng_state);
    body.text(&envelope.authorization.tenant);
    body.text(&envelope.authorization.source_node);
    body.u32(envelope.authorization.destination_nodes.len() as u32);
    for destination in &envelope.authorization.destination_nodes {
        body.text(destination);
    }
    body.text(&envelope.authorization.envelope_id);
    body.u8(u8::from(envelope.authorization.single_use));
    match envelope.authorization.expires_at_millis {
        Some(expiry) => {
            body.u8(1);
            body.u64(expiry);
        }
        None => body.u8(0),
    }
    body.u32(envelope.blobs.len() as u32);
    for blob in &envelope.blobs {
        body.u32(blob.layer);
        body.u8(match blob.kind {
            StateBlobKind::Key => 0,
            StateBlobKind::Value => 1,
        });
        body.blob(&blob.bytes);
    }
    body.optional_text(envelope.token_digest.as_deref());
    // Only a recurrent section raises the version. Without one the bytes are
    // the version 2 layout they always were.
    let version = match &envelope.recurrent {
        Some(section) => {
            write_section(&mut body, section);
            RECURRENT_STATE_FORMAT_VERSION
        }
        None => STATE_FORMAT_VERSION,
    };

    let total = (HEADER_BYTES as u64)
        .checked_add(body.bytes.len() as u64)
        .and_then(|value| value.checked_add(CHECKSUM_BYTES as u64))
        .ok_or(InferenceStateError::LimitExceeded { field: "envelope" })?;
    if total > limits.max_envelope_bytes {
        return Err(InferenceStateError::LimitExceeded { field: "envelope" });
    }

    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&STATE_ENVELOPE_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(body.bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&body.bytes);
    let digest = checksum(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Parses untrusted bytes. Order: size bound, framing, magic, format version,
/// reserved bits, length consistency, checksum, then bounded field parsing and
/// semantic validation. No field is allocated from a declared length before
/// that length is checked against `limits` and the remaining input.
pub fn decode_envelope(
    bytes: &[u8],
    limits: &StateCodecLimits,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    decode_envelope_within(bytes, limits, SUPPORTED_STATE_FORMAT_VERSIONS)
}

/// [`decode_envelope`] for a reader that accepts only the format versions in
/// `supported`. A build that stops at version 2 passes `1..=2`, so a version 4
/// envelope is refused with `UnsupportedFormatVersion`. The retired version 3 is
/// refused whatever `supported` says.
pub fn decode_envelope_within(
    bytes: &[u8],
    limits: &StateCodecLimits,
    supported: RangeInclusive<u16>,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    if bytes.len() as u64 > limits.max_envelope_bytes {
        return Err(InferenceStateError::LimitExceeded { field: "envelope" });
    }
    if bytes.len() < HEADER_BYTES + CHECKSUM_BYTES {
        return Err(InferenceStateError::Truncated);
    }
    if bytes[..8] != STATE_ENVELOPE_MAGIC {
        return Err(InferenceStateError::BadMagic);
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if !supported.contains(&version) || version == RETIRED_RECURRENT_FORMAT_VERSION {
        return Err(InferenceStateError::UnsupportedFormatVersion { found: version });
    }
    if bytes[10] != 0 || bytes[11] != 0 {
        return Err(InferenceStateError::NonZeroReserved);
    }
    let mut length_raw = [0u8; 8];
    length_raw.copy_from_slice(&bytes[12..20]);
    let body_length = u64::from_le_bytes(length_raw);
    if body_length > limits.max_envelope_bytes {
        return Err(InferenceStateError::LimitExceeded { field: "body" });
    }
    let expected_total = (HEADER_BYTES as u64)
        .checked_add(body_length)
        .and_then(|value| value.checked_add(CHECKSUM_BYTES as u64))
        .ok_or(InferenceStateError::LimitExceeded { field: "body" })?;
    match (bytes.len() as u64).cmp(&expected_total) {
        std::cmp::Ordering::Less => return Err(InferenceStateError::Truncated),
        std::cmp::Ordering::Greater => return Err(InferenceStateError::TrailingBytes),
        std::cmp::Ordering::Equal => {}
    }

    let split = bytes.len() - CHECKSUM_BYTES;
    if checksum(&bytes[..split]) != bytes[split..] {
        return Err(InferenceStateError::IntegrityMismatch);
    }

    let mut reader = Reader {
        bytes: &bytes[HEADER_BYTES..split],
        position: 0,
    };
    let schema = reader.text("schema", limits)?;
    let model_digest = reader.text("model_digest", limits)?;
    let model_revision = reader.text("model_revision", limits)?;
    let tokenizer_id = reader.text("tokenizer_id", limits)?;
    let component_id = reader.text("component_id", limits)?;
    let adapter_digest = reader.optional_text("adapter_digest", limits)?;
    if reader.u8("dtype")? != DTYPE_TAG_FLOAT32 {
        return Err(InferenceStateError::Malformed { field: "dtype" });
    }
    let layer_count = reader.u32("layer_count")?;
    let row_elements = reader.u32("row_elements")?;
    let committed_tokens = reader.u32("committed_tokens")?;
    let position_start = reader.u64("position")?;
    let position_end_exclusive = reader.u64("position")?;
    let rng_state = reader.blob("rng_state", u64::from(limits.max_rng_bytes))?;
    let tenant = reader.text("tenant", limits)?;
    let source_node = reader.text("source_node", limits)?;
    let destination_count = reader.u32("destination_nodes")?;
    if destination_count > MAX_DESTINATIONS {
        return Err(InferenceStateError::LimitExceeded {
            field: "destination_nodes",
        });
    }
    let mut destination_nodes = BTreeSet::new();
    for _ in 0..destination_count {
        destination_nodes.insert(reader.text("destination_nodes", limits)?);
    }
    let envelope_id = reader.text("envelope_id", limits)?;
    let single_use = reader.flag("single_use")?;
    let expires_at_millis = if reader.flag("expires_at")? {
        Some(reader.u64("expires_at")?)
    } else {
        None
    };
    let blob_count = reader.u32("blobs")?;
    if blob_count > limits.max_blobs {
        return Err(InferenceStateError::LimitExceeded { field: "blobs" });
    }
    let mut blobs = Vec::new();
    for _ in 0..blob_count {
        let layer = reader.u32("blob_layer")?;
        let kind = match reader.u8("blob_kind")? {
            0 => StateBlobKind::Key,
            1 => StateBlobKind::Value,
            _ => return Err(InferenceStateError::Malformed { field: "blob_kind" }),
        };
        let bytes = reader.blob("blob", limits.max_blob_bytes)?;
        blobs.push(StateBlob { layer, kind, bytes });
    }
    let token_digest = if version >= TOKEN_DIGEST_FORMAT_VERSION {
        reader.optional_text("token_digest", limits)?
    } else {
        None
    };
    let recurrent = if version >= RECURRENT_STATE_FORMAT_VERSION {
        Some(read_section(&mut reader, limits)?)
    } else {
        None
    };
    if reader.position != reader.bytes.len() {
        return Err(InferenceStateError::Malformed { field: "body" });
    }

    let envelope = InferenceStateEnvelope {
        schema,
        identity: StateIdentity {
            model_digest,
            model_revision,
            tokenizer_id,
            component_id,
            adapter_digest,
        },
        layout: StateLayout {
            dtype: ComputeDType::Float32,
            layer_count,
            row_elements,
        },
        position: StatePosition {
            committed_tokens,
            position_start,
            position_end_exclusive,
        },
        rng_state,
        authorization: StateAuthorization {
            tenant,
            source_node,
            destination_nodes,
            envelope_id,
            single_use,
            expires_at_millis,
        },
        blobs,
        token_digest,
        recurrent,
    };
    envelope.validate(limits)?;
    Ok(envelope)
}

/// Identities the cache's compatibility record proves.
///
/// Captured and restored state must carry exactly these identities, so they
/// are read from the record and never supplied by the caller:
///
/// - `model_digest`: the Model Artifact digest (`sha256` only);
/// - `model_revision`: the artifact revision, which must agree with any
///   revision the record repeats;
/// - `tokenizer_id`: the record's tokenizer;
/// - `component_id`: the record's model architecture.
///
/// The adapter identity is the cache record's active adapter set. A cache
/// without one (or with the empty set) carries `adapter_digest` `None`, so an
/// envelope captured under an adapter set matches only a destination record
/// computed under that same set.
pub fn identity_from_cache(cache: &KvCache) -> Result<StateIdentity, InferenceStateError> {
    let compatibility = &cache.compatibility;
    let GenerationModelReference::ModelArtifact(artifact) = &compatibility.model else {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "the cache record does not name a Model Artifact",
        });
    };
    // `ModelDigest::value` already carries the `sha256:` prefix.
    if artifact.digest.algorithm != "sha256" || !artifact.digest.value.starts_with("sha256:") {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "the model digest is not sha256",
        });
    }
    let revision = artifact.revision.as_str();
    if compatibility
        .model_revision
        .as_deref()
        .is_some_and(|recorded| recorded != revision)
    {
        return Err(InferenceStateError::IncompatibleState {
            field: "model_revision",
        });
    }
    let component_id = compatibility.model_architecture.clone().ok_or(
        InferenceStateError::CaptureUnsupported {
            reason: "the cache record does not name a model architecture",
        },
    )?;
    Ok(StateIdentity {
        model_digest: artifact.digest.value.clone(),
        model_revision: revision.to_string(),
        tokenizer_id: compatibility.tokenizer.as_str().to_string(),
        component_id,
        adapter_digest: AdapterSetId::effective(compatibility.adapter.as_ref())
            .map(adapter_set_digest),
    })
}

/// The envelope's adapter identity: a `sha256:` digest of the adapter set, as
/// the codec requires of every digest field. Equal sets give equal digests.
fn adapter_set_digest(adapter: &AdapterSetId) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"magnetar-adapter-set-v1");
    hasher.update(adapter.as_str().as_bytes());
    let hex = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!("sha256:{hex}")
}

/// The layers a layout declares as keeping no K/V, strictly ascending. The
/// layout comes from the model's own configuration (`kv_row_widths`), so a
/// layer is listed because the configuration says it keeps none, never because
/// a binding is missing.
///
/// Per-layer geometry is otherwise outside the schema: every layer that does
/// keep K/V must have the uniform row width of the layout, and K and V must
/// agree on which layers keep none. This also refuses windows, latent
/// attention (whose V width is zero), index stores and heterogeneous layers.
pub fn kv_less_layers_of(layout: &KvCacheLayoutMetadata) -> Result<Vec<u32>, InferenceStateError> {
    let unsupported = InferenceStateError::CaptureUnsupported {
        reason: "per-layer geometry is outside schema v1",
    };
    let (keys, values) = match (&layout.layer_row_widths, &layout.layer_value_row_widths) {
        (None, None) => return Ok(Vec::new()),
        (Some(keys), Some(values)) => (keys, values),
        _ => return Err(unsupported),
    };
    let row = u64::from(layout.key_head_count) * u64::from(layout.head_dimension);
    if keys.len() != layout.layer_count as usize || values.len() != keys.len() {
        return Err(unsupported);
    }
    let mut kv_less = Vec::new();
    for (layer, (key, value)) in keys.iter().zip(values).enumerate() {
        match (key, value) {
            (None, None) => kv_less.push(layer as u32),
            (Some(key), Some(value)) if *key == row && *value == row => {}
            _ => return Err(unsupported),
        }
    }
    Ok(kv_less)
}

/// The payload geometry a KV layout produces, or the reason it cannot be
/// described faithfully. Shared by capture and restore, so both sides refuse
/// the same layouts.
pub fn state_layout_of(layout: &KvCacheLayoutMetadata) -> Result<StateLayout, InferenceStateError> {
    if layout.layout != KvCacheLayoutFormat::Contiguous {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "only contiguous layouts are captured",
        });
    }
    if layout.storage_dtype != DTypeDescriptor::Portable(ComputeDType::Float32) {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "only Float32 storage is captured",
        });
    }
    // Refuses any per-layer geometry other than "no K/V on this layer".
    kv_less_layers_of(layout)?;
    if layout.key_head_count != layout.value_head_count {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "asymmetric K and V head counts are outside schema v1",
        });
    }
    let row_elements = u64::from(layout.key_head_count)
        .checked_mul(u64::from(layout.head_dimension))
        .filter(|value| *value > 0)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(InferenceStateError::CaptureUnsupported {
            reason: "row geometry is empty or overflows",
        })?;
    Ok(StateLayout {
        dtype: ComputeDType::Float32,
        layer_count: layout.layer_count,
        row_elements,
    })
}

/// The identity of the tokens a state was produced under: a `sha256:` digest
/// over a domain tag, the prompt token ids and the committed token ids, each
/// sequence length-prefixed, so different splits of the same ids differ.
pub fn token_identity_digest(prompt: &[TokenId], committed: &[TokenId]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(TOKEN_IDENTITY_DOMAIN);
    for tokens in [prompt, committed] {
        hasher.update((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
    }
    let hex = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!("sha256:{hex}")
}

/// Checks an envelope's token identity against the prompt and committed tokens
/// a restore was given, before anything is admitted.
///
/// An envelope with a digest must match the digest recomputed from `prompt`
/// and `committed`. An envelope without one is refused unless
/// `accept_unidentified` is set, the explicit opt-in for state that predates
/// token identity.
pub fn check_token_identity(
    envelope: &InferenceStateEnvelope,
    prompt: &[TokenId],
    committed: &[TokenId],
    accept_unidentified: bool,
) -> Result<(), InferenceStateError> {
    match envelope.token_digest.as_deref() {
        Some(digest) if digest == token_identity_digest(prompt, committed) => Ok(()),
        Some(_) => Err(InferenceStateError::TokenIdentityMismatch),
        None if accept_unidentified => Ok(()),
        None => Err(InferenceStateError::TokenIdentityAbsent),
    }
}

/// The token identity a caller supplies to the Runtime-level export and import:
/// the prompt token ids and the committed token ids the state was produced
/// under. Its digest is [`token_identity_digest`], the same digest the step
/// session path writes and checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenIdentity<'a> {
    pub prompt: &'a [TokenId],
    pub committed: &'a [TokenId],
}

/// Verifies an envelope's token identity against the tokens a Runtime-level
/// caller supplied, before anything is admitted or any single-use envelope is
/// spent.
///
/// With `Some(tokens)` this is [`check_token_identity`]. With `None` the caller
/// supplies no tokens, so an envelope that carries a digest cannot be verified
/// and is refused as [`InferenceStateError::TokenIdentityMismatch`]; an
/// envelope without a digest is handled as in [`check_token_identity`], so it
/// is refused unless `accept_unidentified` is set.
pub fn verify_token_identity(
    envelope: &InferenceStateEnvelope,
    tokens: Option<TokenIdentity<'_>>,
    accept_unidentified: bool,
) -> Result<(), InferenceStateError> {
    match tokens {
        Some(tokens) => check_token_identity(
            envelope,
            tokens.prompt,
            tokens.committed,
            accept_unidentified,
        ),
        None if envelope.token_digest.is_some() => Err(InferenceStateError::TokenIdentityMismatch),
        None if accept_unidentified => Ok(()),
        None => Err(InferenceStateError::TokenIdentityAbsent),
    }
}

/// Captures a committed KV cache into an envelope.
///
/// The identities come from the cache's own compatibility record
/// ([`identity_from_cache`]); the caller supplies only the RNG state and the
/// authorization.
///
/// Refused (never partially captured) unless the cache is at a committed
/// boundary (`Ready`, `Active` or `Sealed`, with no uncommitted recurrent
/// state), uses contiguous Float32 storage with uniform per-layer geometry,
/// has a binding for every layer, the RNG state is exposed, and every K/V
/// store is readable as `[capacity, row_elements]` with capacity at or above
/// the committed rows. Only the committed-row prefix is exported.
pub fn capture_kv_state(
    provider: &dyn ProviderExecutionApi,
    cache: &KvCache,
    rng: &SamplingRngState,
    authorization: StateAuthorization,
    limits: &StateCodecLimits,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    capture_kv_state_with_recurrent(
        provider,
        cache,
        rng,
        authorization,
        limits,
        &RecurrentExpectation::default(),
    )
}

/// [`capture_kv_state`] that also captures the cache's recurrent state.
///
/// `recurrent` names every committed recurrent slot, from the model's decode
/// graph, and the layers its configuration says keep no K/V. With no slots, a
/// cache that holds recurrent state is refused, which is the behavior of
/// [`capture_kv_state`]: an envelope never silently drops state. With slots the
/// envelope carries a recurrent section and is written as format version 4.
/// A layer that keeps K/V must have its binding, and a layer listed as keeping
/// none must not: the list is checked against the cache's own layout, and a
/// missing binding is never read as "keeps no K/V".
pub fn capture_kv_state_with_recurrent(
    provider: &dyn ProviderExecutionApi,
    cache: &KvCache,
    rng: &SamplingRngState,
    authorization: StateAuthorization,
    limits: &StateCodecLimits,
    recurrent: &RecurrentExpectation,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    if !matches!(
        cache.lifecycle,
        KvCacheLifecycleState::Ready
            | KvCacheLifecycleState::Active
            | KvCacheLifecycleState::Sealed
    ) {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "cache is not at a committed boundary",
        });
    }
    if recurrent.kv_less_layers != kv_less_layers_of(&cache.layout)? {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "layers without K/V differ from the cache layout",
        });
    }
    let recurrent_section = if recurrent.slots.is_empty() {
        if !cache.pending_recurrent_resources.is_empty() || !cache.recurrent_resources.is_empty() {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "recurrent state is outside schema v1",
            });
        }
        if !recurrent.kv_less_layers.is_empty() {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "layers without K/V need recurrent state to declare them",
            });
        }
        None
    } else {
        Some(capture_recurrent_section(
            provider,
            cache,
            recurrent,
            cache.layout.current_token_length,
        )?)
    };
    let identity = identity_from_cache(cache)?;
    let layout = &cache.layout;
    let geometry = state_layout_of(layout)?;
    let row_elements = geometry.row_elements;
    let keeps_kv = |layer: &u32| !recurrent.kv_less_layers.contains(layer);
    if layout.layer_count == 0
        || cache.layer_resources.len() != (0..layout.layer_count).filter(keeps_kv).count()
        || !(0..layout.layer_count)
            .all(|layer| cache.layer_resources.contains_key(&layer) == keeps_kv(&layer))
    {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "layer bindings do not cover every layer",
        });
    }
    let Some(rng_bytes) = rng.expose() else {
        return Err(InferenceStateError::CaptureUnsupported {
            reason: "RNG state is opaque",
        });
    };
    let committed = layout.current_token_length;
    let committed_elements = u64::from(committed) * u64::from(row_elements);

    let mut blobs = Vec::with_capacity(layout.layer_count as usize * 2);
    for layer in 0..layout.layer_count {
        // The layer keeps no K/V: its blobs keep their place and are empty.
        let Some(binding) = cache.layer_resources.get(&layer) else {
            for kind in [StateBlobKind::Key, StateBlobKind::Value] {
                blobs.push(StateBlob {
                    layer,
                    kind,
                    bytes: Vec::new(),
                });
            }
            continue;
        };
        for (kind, resource) in [
            (StateBlobKind::Key, &binding.k),
            (StateBlobKind::Value, &binding.v),
        ] {
            let tensor = read_layer_tensor(provider, resource, layer)?;
            // A store is `[capacity, row_elements]` with capacity at or above
            // the committed rows: in-place KV keeps spare rows for drafts and
            // future appends. Only the committed prefix is part of the state.
            let capacity_ok = matches!(
                tensor.shape.as_slice(),
                [capacity, width]
                    if *width == u64::from(row_elements) && *capacity >= u64::from(committed)
            );
            if !capacity_ok || (tensor.data.len() as u64) < committed_elements {
                return Err(InferenceStateError::InvalidTensorShape { layer });
            }
            let committed_data = &tensor.data[..committed_elements as usize];
            let mut bytes = Vec::with_capacity(committed_data.len() * 4);
            for value in committed_data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            blobs.push(StateBlob { layer, kind, bytes });
        }
    }

    let envelope = InferenceStateEnvelope {
        schema: KV_DENSE_F32_SCHEMA.into(),
        identity,
        layout: geometry,
        position: StatePosition {
            committed_tokens: committed,
            position_start: layout.position_start,
            position_end_exclusive: layout.position_end_exclusive,
        },
        rng_state: rng_bytes.to_vec(),
        authorization,
        blobs,
        token_digest: None,
        recurrent: recurrent_section,
    };
    envelope.validate(limits)?;
    Ok(envelope)
}

fn read_layer_tensor(
    provider: &dyn ProviderExecutionApi,
    resource: &TensorResourceId,
    layer: u32,
) -> Result<HostTensor, InferenceStateError> {
    provider
        .read_tensor(resource)
        .ok_or(InferenceStateError::MissingTensor { layer })
}

/// What a destination requires of an incoming envelope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImportExpectation {
    pub identity: StateIdentity,
    pub layout: StateLayout,
    pub tenant: String,
    pub local_node: String,
    pub trusted_sources: BTreeSet<String>,
    pub now_millis: u64,
    pub max_committed_tokens: u32,
    pub max_state_bytes: u64,
}

/// Decodes and checks an envelope against a destination without publishing
/// anything. Checks run in this order: structure and checksum, then
/// authorization (tenant, source, destination, expiry, replay), then identity
/// and layout compatibility, then quotas.
pub fn admit_state(
    bytes: &[u8],
    limits: &StateCodecLimits,
    expectation: &ImportExpectation,
    consumed: &BTreeSet<String>,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    admit_state_with_recurrent(
        bytes,
        limits,
        expectation,
        consumed,
        &RecurrentExpectation::default(),
    )
}

/// [`admit_state`] for a destination that expects the recurrent slots in
/// `recurrent` (strictly ascending by layer and slot). An envelope whose
/// recurrent section does not list exactly those slots, with the same dtype and
/// shape, and exactly the layers `recurrent` says keep no K/V, is refused. An
/// envelope with a section is refused by [`admit_state`], which expects none.
pub fn admit_state_with_recurrent(
    bytes: &[u8],
    limits: &StateCodecLimits,
    expectation: &ImportExpectation,
    consumed: &BTreeSet<String>,
    recurrent: &RecurrentExpectation,
) -> Result<InferenceStateEnvelope, InferenceStateError> {
    let envelope = decode_envelope(bytes, limits)?;
    let auth = &envelope.authorization;

    if auth.tenant != expectation.tenant {
        return Err(InferenceStateError::Unauthorized {
            reason: "tenant mismatch",
        });
    }
    if !expectation.trusted_sources.contains(&auth.source_node) {
        return Err(InferenceStateError::Unauthorized {
            reason: "untrusted source",
        });
    }
    if !auth.destination_nodes.contains(&expectation.local_node) {
        return Err(InferenceStateError::Unauthorized {
            reason: "destination not authorized",
        });
    }
    if auth
        .expires_at_millis
        .is_some_and(|expiry| expectation.now_millis > expiry)
    {
        return Err(InferenceStateError::Expired);
    }
    if auth.single_use && consumed.contains(&auth.envelope_id) {
        return Err(InferenceStateError::Replayed);
    }

    let identity = &expectation.identity;
    let have = &envelope.identity;
    if have.model_digest != identity.model_digest {
        return Err(InferenceStateError::IncompatibleState {
            field: "model_digest",
        });
    }
    if have.model_revision != identity.model_revision {
        return Err(InferenceStateError::IncompatibleState {
            field: "model_revision",
        });
    }
    if have.tokenizer_id != identity.tokenizer_id {
        return Err(InferenceStateError::IncompatibleState {
            field: "tokenizer_id",
        });
    }
    if have.component_id != identity.component_id {
        return Err(InferenceStateError::IncompatibleState {
            field: "component_id",
        });
    }
    if have.adapter_digest != identity.adapter_digest {
        return Err(InferenceStateError::IncompatibleState {
            field: "adapter_digest",
        });
    }
    if envelope.layout != expectation.layout {
        return Err(InferenceStateError::IncompatibleState { field: "layout" });
    }
    admit_recurrent(envelope.recurrent.as_ref(), recurrent)?;

    if envelope.position.committed_tokens > expectation.max_committed_tokens {
        return Err(InferenceStateError::QuotaExceeded {
            field: "committed_tokens",
        });
    }
    if envelope.payload_bytes() > expectation.max_state_bytes {
        return Err(InferenceStateError::QuotaExceeded {
            field: "state_bytes",
        });
    }
    Ok(envelope)
}

/// Sessions that hold admitted state on this node, plus the replay ledger and
/// the byte budget. A session's state is published only after every check
/// has passed; a failed import leaves the store exactly as it was.
#[derive(Debug)]
pub struct InferenceStateStore {
    budget_bytes: u64,
    reserved_bytes: u64,
    consumed: BTreeSet<String>,
    sessions: BTreeMap<InferenceSessionId, InferenceStateEnvelope>,
}

impl InferenceStateStore {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            reserved_bytes: 0,
            consumed: BTreeSet::new(),
            sessions: BTreeMap::new(),
        }
    }

    /// Admits `bytes` and, only if admission succeeds, publishes the state for
    /// `session`.
    pub fn import(
        &mut self,
        session: InferenceSessionId,
        bytes: &[u8],
        limits: &StateCodecLimits,
        expectation: &ImportExpectation,
    ) -> Result<(), InferenceStateError> {
        self.import_with_recurrent(
            session,
            bytes,
            limits,
            expectation,
            &RecurrentExpectation::default(),
        )
    }

    /// [`InferenceStateStore::import`] for a destination that expects the
    /// recurrent state in `recurrent`. Refused, and nothing is published or
    /// consumed, unless the envelope's recurrent section matches it.
    pub fn import_with_recurrent(
        &mut self,
        session: InferenceSessionId,
        bytes: &[u8],
        limits: &StateCodecLimits,
        expectation: &ImportExpectation,
        recurrent: &RecurrentExpectation,
    ) -> Result<(), InferenceStateError> {
        if self.sessions.contains_key(&session) {
            return Err(InferenceStateError::SessionAlreadyPresent);
        }
        let envelope =
            admit_state_with_recurrent(bytes, limits, expectation, &self.consumed, recurrent)?;
        let size = envelope.payload_bytes();
        let reserved = self
            .reserved_bytes
            .checked_add(size)
            .filter(|total| *total <= self.budget_bytes)
            .ok_or(InferenceStateError::QuotaExceeded {
                field: "store_budget",
            })?;

        // Commit point: nothing below can fail.
        if envelope.authorization.single_use {
            self.consumed
                .insert(envelope.authorization.envelope_id.clone());
        }
        self.reserved_bytes = reserved;
        self.sessions.insert(session, envelope);
        Ok(())
    }

    /// The state published for `session`, if any.
    pub fn state(&self, session: &InferenceSessionId) -> Option<&InferenceStateEnvelope> {
        self.sessions.get(session)
    }

    /// Releases a session's state and returns its bytes to the budget.
    pub fn release(&mut self, session: &InferenceSessionId) -> bool {
        match self.sessions.remove(session) {
            Some(envelope) => {
                self.reserved_bytes -= envelope.payload_bytes();
                true
            }
            None => false,
        }
    }

    /// Releases a session that `import_with_recurrent` published in the same
    /// call and that was then refused before it was bound. Its single-use
    /// envelope is taken back out of the replay ledger, so the same bytes can
    /// be restored later. Use [`InferenceStateStore::release`] once a restore
    /// has completed: that keeps the envelope spent.
    pub fn release_unbound(&mut self, session: &InferenceSessionId) -> bool {
        match self.sessions.remove(session) {
            Some(envelope) => {
                self.reserved_bytes -= envelope.payload_bytes();
                if envelope.authorization.single_use {
                    self.consumed.remove(&envelope.authorization.envelope_id);
                }
                true
            }
            None => false,
        }
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    pub fn consumed_envelope_count(&self) -> usize {
        self.consumed.len()
    }
}

/// Where a restored snapshot is bound: the Runtime's KV cache manager (whose
/// page ledger is the unified `kv_page_pool` accounting), the MemoryManager
/// that admits every allocation, and the Provider that holds the tensors.
pub struct RestoreTarget<'a> {
    pub kv: &'a mut KvCacheManager,
    pub memory: &'a mut MemoryManager,
    pub provider: &'a dyn ProviderExecutionApi,
}

/// What the destination accepts from an incoming envelope. Identity and
/// layout are not here: they come from the fresh cache's own record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImportDestination {
    pub tenant: String,
    pub local_node: String,
    pub trusted_sources: BTreeSet<String>,
    pub now_millis: u64,
    pub max_committed_tokens: u32,
    pub max_state_bytes: u64,
    /// Explicit opt-in to restore an envelope that carries no token identity
    /// (see [`check_token_identity`]). `false` refuses such state.
    pub accept_unidentified_state: bool,
}

impl InferenceStateStore {
    /// Admits `bytes` against the fresh `template` cache's record, binds the
    /// state into a new KV cache through `target`, and publishes the session
    /// only after every step has succeeded. A refused import leaves the store,
    /// the replay ledger and `target` exactly as they were.
    ///
    /// The template supplies the destination's identities and geometry, so the
    /// caller cannot substitute them. Its `layout.token_capacity` must hold the
    /// committed rows. Binding goes through `KvCacheManager`: committed rows
    /// are admitted by the page ledger, the cache by `MemoryManager`, and each
    /// K and V store by an admitted Provider copy.
    ///
    /// Returns the restored cache, which the caller owns. Releasing the
    /// session's state here does not release that cache.
    pub fn import_bound(
        &mut self,
        session: InferenceSessionId,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        template: KvCache,
        target: RestoreTarget<'_>,
    ) -> Result<KvCacheId, InferenceStateError> {
        // A destination that declares no recurrent state: an envelope with a
        // section, or a template with layers that keep no K/V, is refused.
        let recurrent = RecurrentExpectation {
            kv_less_layers: kv_less_layers_of(&template.layout)?,
            slots: Vec::new(),
        };
        self.import_bound_with_recurrent(
            session,
            bytes,
            limits,
            destination,
            template,
            target,
            &recurrent,
        )
    }

    /// [`InferenceStateStore::import_bound`] for a destination whose model
    /// keeps the recurrent state in `recurrent`. The restored tensors are
    /// admitted under [`MemoryAllocationClass::Tensor`], owned by the new
    /// cache's session, and published with the K/V bindings in one step: a
    /// refusal at any point releases every resource admitted so far.
    ///
    /// `recurrent.kv_less_layers` must be the template's own list
    /// ([`kv_less_layers_of`]); a difference is refused before the envelope is
    /// read.
    #[allow(clippy::too_many_arguments)]
    pub fn import_bound_with_recurrent(
        &mut self,
        session: InferenceSessionId,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        template: KvCache,
        target: RestoreTarget<'_>,
        recurrent: &RecurrentExpectation,
    ) -> Result<KvCacheId, InferenceStateError> {
        if self.sessions.contains_key(&session) {
            return Err(InferenceStateError::SessionAlreadyPresent);
        }
        let expectation = ImportExpectation {
            identity: identity_from_cache(&template)?,
            layout: state_layout_of(&template.layout)?,
            tenant: destination.tenant.clone(),
            local_node: destination.local_node.clone(),
            trusted_sources: destination.trusted_sources.clone(),
            now_millis: destination.now_millis,
            max_committed_tokens: destination.max_committed_tokens,
            max_state_bytes: destination.max_state_bytes,
        };
        if recurrent.kv_less_layers != kv_less_layers_of(&template.layout)? {
            return Err(InferenceStateError::IncompatibleState {
                field: "kv_less_layers",
            });
        }
        let envelope =
            admit_state_with_recurrent(bytes, limits, &expectation, &self.consumed, recurrent)?;
        let size = envelope.payload_bytes();
        let reserved = self
            .reserved_bytes
            .checked_add(size)
            .filter(|total| *total <= self.budget_bytes)
            .ok_or(InferenceStateError::QuotaExceeded {
                field: "store_budget",
            })?;
        if template.layout.token_capacity < envelope.position.committed_tokens {
            return Err(InferenceStateError::QuotaExceeded {
                field: "kv_capacity",
            });
        }
        let cache = bind_restored_cache(template, &envelope, target, recurrent)?;
        // Commit point: nothing below can fail.
        if envelope.authorization.single_use {
            self.consumed
                .insert(envelope.authorization.envelope_id.clone());
        }
        self.reserved_bytes = reserved;
        self.sessions.insert(session, envelope);
        Ok(cache)
    }
}

/// Creates the fresh cache, admits its pages, memory and K/V stores, and
/// publishes its committed bindings in one step. Any failure releases every
/// resource admitted so far.
fn bind_restored_cache(
    mut cache: KvCache,
    envelope: &InferenceStateEnvelope,
    target: RestoreTarget<'_>,
    recurrent: &RecurrentExpectation,
) -> Result<KvCacheId, InferenceStateError> {
    let RestoreTarget {
        kv,
        memory,
        provider,
    } = target;
    // No tokens are committed at creation. The committed rows enter through
    // the page ledger's own commit in `bind_layers`, so pages are not
    // accounted twice.
    cache.layout.current_token_length = 0;
    cache.layout.position_start = envelope.position.position_start;
    cache.layout.position_end_exclusive = envelope.position.position_start;
    cache.layer_resources.clear();
    cache.recurrent_resources.clear();
    cache.pending_recurrent_resources.clear();
    let id = kv.create(cache).map_err(cache_admission_error)?;
    let mut admitted = Vec::new();
    let bound = bind_layers(
        kv,
        memory,
        provider,
        &id,
        envelope,
        recurrent,
        &mut admitted,
    )
    .and_then(|(bindings, slots)| {
        // Publish: the committed bindings appear together, or not at all.
        let cache = kv.cache_mut(&id).map_err(cache_admission_error)?;
        cache.layer_resources = bindings;
        cache.recurrent_resources = slots;
        Ok(())
    });
    match bound {
        Ok(()) => Ok(id),
        Err(error) => {
            for resource in &admitted {
                let _ = provider.release_admitted_tensor(memory, resource);
            }
            if let Ok(cache) = kv.cache(&id)
                && let Some(allocation) = cache.residency.memory_allocation
            {
                let _ = memory.release(allocation);
            }
            let _ = kv.release(&id);
            let _ = kv.forget_released(&id);
            Err(error)
        }
    }
}

/// The K/V stores and the recurrent slots a restore bound, published together.
pub(crate) type RestoredBindings = (
    BTreeMap<u32, KvLayerResourceBinding>,
    BTreeMap<String, RecurrentStateResourceBinding>,
);

fn bind_layers(
    kv: &mut KvCacheManager,
    memory: &mut MemoryManager,
    provider: &dyn ProviderExecutionApi,
    id: &KvCacheId,
    envelope: &InferenceStateEnvelope,
    recurrent: &RecurrentExpectation,
    admitted: &mut Vec<TensorResourceId>,
) -> Result<RestoredBindings, InferenceStateError> {
    kv.allocate_memory(id, memory)
        .map_err(cache_admission_error)?;
    kv.prefill_completed(id, envelope.position.committed_tokens)
        .map_err(cache_admission_error)?;
    // The cache-wide reservation covers the same K/V bytes that the per-layer
    // admissions below charge. Transfer the charge to those admissions by
    // releasing the aggregate first, so the bytes are counted once. A failure
    // past this point releases the per-layer admissions, and the cache itself
    // is discarded by the caller's rollback.
    let aggregate = kv
        .cache(id)
        .map_err(cache_admission_error)?
        .residency
        .memory_allocation;
    if let Some(aggregate) = aggregate {
        memory
            .release(aggregate)
            .map_err(|_| InferenceStateError::Binding { field: "kv_cache" })?;
        kv.cache_mut(id)
            .map_err(cache_admission_error)?
            .residency
            .memory_allocation = None;
    }
    let capacity = u64::from(
        kv.cache(id)
            .map_err(cache_admission_error)?
            .layout
            .token_capacity,
    );
    let row = u64::from(envelope.layout.row_elements);
    let mut bindings = BTreeMap::new();
    for layer in 0..envelope.layout.layer_count {
        // A layer the configuration says keeps no K/V has no store to bind.
        if recurrent.kv_less_layers.contains(&layer) {
            continue;
        }
        let key = restored_store(envelope, layer, StateBlobKind::Key, capacity, row)?;
        let (k, k_allocation) = admit_store(provider, memory, id, layer, "k", key, admitted)?;
        let value = restored_store(envelope, layer, StateBlobKind::Value, capacity, row)?;
        let (v, v_allocation) = admit_store(provider, memory, id, layer, "v", value, admitted)?;
        bindings.insert(
            layer,
            KvLayerResourceBinding {
                k,
                v,
                k_allocation,
                v_allocation,
            },
        );
    }
    let slots = bind_recurrent_slots(provider, memory, id, envelope, recurrent, admitted)?;
    Ok((bindings, slots))
}

/// Writes each recurrent slot the envelope carries through an admitted
/// Provider copy, under the destination's own resource id and layout key. The
/// envelope's slots were admitted against `recurrent`, so they correspond one
/// to one.
pub(crate) fn bind_recurrent_slots(
    provider: &dyn ProviderExecutionApi,
    memory: &mut MemoryManager,
    id: &KvCacheId,
    envelope: &InferenceStateEnvelope,
    recurrent: &RecurrentExpectation,
    admitted: &mut Vec<TensorResourceId>,
) -> Result<BTreeMap<String, RecurrentStateResourceBinding>, InferenceStateError> {
    let mut slots = BTreeMap::new();
    let Some(section) = &envelope.recurrent else {
        return Ok(slots);
    };
    if section.slots.len() != recurrent.slots.len() {
        return Err(InferenceStateError::Binding {
            field: "recurrent_state",
        });
    }
    for (state, target) in section.slots.iter().zip(&recurrent.slots) {
        let (chunks, remainder) = state.bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(InferenceStateError::Malformed {
                field: "recurrent_blob",
            });
        }
        let data: Vec<f32> = chunks
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let tensor = HostTensor {
            shape: target.spec.shape.clone(),
            data,
        };
        let staging = TensorResourceId::new(format!(
            "recurrent-restore.{id}.{}.staging",
            target.resource_id
        ));
        provider
            .write_tensor(staging.clone(), tensor)
            .map_err(|_| InferenceStateError::Binding {
                field: "recurrent_state",
            })?;
        let destination =
            TensorResourceId::new(format!("recurrent.{id}.{}.restored", target.resource_id));
        let copied = provider.copy_tensor_admitted(
            memory,
            &staging,
            destination.clone(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session(id.to_string()),
        );
        let _ = provider.release_admitted_tensor(memory, &staging);
        let allocation = copied.map_err(|error| match error {
            TensorValueAdmissionError::Memory(_) => {
                InferenceStateError::QuotaExceeded { field: "memory" }
            }
            TensorValueAdmissionError::Provider(_) => InferenceStateError::Binding {
                field: "recurrent_state",
            },
        })?;
        admitted.push(destination.clone());
        slots.insert(
            target.resource_id.clone(),
            RecurrentStateResourceBinding {
                resource: destination,
                allocation,
                shape: target.spec.shape.clone(),
                compatibility_key: target.compatibility_key.clone(),
            },
        );
    }
    Ok(slots)
}

/// One layer's K or V store, `[capacity, row]`: the committed rows from the
/// envelope, then zero rows up to the cache's token capacity.
fn restored_store(
    envelope: &InferenceStateEnvelope,
    layer: u32,
    kind: StateBlobKind,
    capacity: u64,
    row: u64,
) -> Result<HostTensor, InferenceStateError> {
    let index = layer as usize * 2 + usize::from(kind == StateBlobKind::Value);
    let blob = envelope
        .blobs
        .get(index)
        .ok_or(InferenceStateError::Malformed { field: "blobs" })?;
    let (chunks, remainder) = blob.bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(InferenceStateError::Malformed { field: "blob_size" });
    }
    let mut data: Vec<f32> = chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    data.resize((capacity * row) as usize, 0.0);
    Ok(HostTensor {
        shape: vec![capacity, row],
        data,
    })
}

/// Writes one store through an admitted Provider copy: the tensor is staged
/// unadmitted, copied under an admitted allocation, and the staging copy
/// dropped. Returns the new resource and its allocation.
fn admit_store(
    provider: &dyn ProviderExecutionApi,
    memory: &mut MemoryManager,
    id: &KvCacheId,
    layer: u32,
    role: &str,
    tensor: HostTensor,
    admitted: &mut Vec<TensorResourceId>,
) -> Result<(TensorResourceId, MemoryAllocationId), InferenceStateError> {
    let staging = TensorResourceId::new(format!("kv-restore.{id}.layer{layer}.{role}.staging"));
    provider
        .write_tensor(staging.clone(), tensor)
        .map_err(|_| InferenceStateError::Binding { field: "kv_store" })?;
    let destination = TensorResourceId::new(format!("kv.{id}.layer{layer}.{role}.restored"));
    let copied = provider.copy_tensor_admitted(
        memory,
        &staging,
        destination.clone(),
        MemoryAllocationClass::KvCache,
        MemoryAllocationOwner::Runtime,
    );
    let _ = provider.release_admitted_tensor(memory, &staging);
    let allocation = copied.map_err(|error| match error {
        TensorValueAdmissionError::Memory(_) => {
            InferenceStateError::QuotaExceeded { field: "memory" }
        }
        TensorValueAdmissionError::Provider(_) => {
            InferenceStateError::Binding { field: "kv_store" }
        }
    })?;
    admitted.push(destination.clone());
    Ok((destination, allocation))
}

fn cache_admission_error(error: KvCacheError) -> InferenceStateError {
    match error {
        KvCacheError::CacheAdmissionDenied
        | KvCacheError::CacheCapacityExceeded
        | KvCacheError::CacheMemoryPressure
        | KvCacheError::CacheAllocationFailed => {
            InferenceStateError::QuotaExceeded { field: "kv_cache" }
        }
        _ => InferenceStateError::Binding { field: "kv_cache" },
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
#[path = "tests/inference_state_roundtrip_tests.rs"]
mod roundtrip_tests;
