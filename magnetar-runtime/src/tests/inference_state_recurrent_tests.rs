//! Tests for the recurrent state section of the inference state envelope
//! (format version 3): the wire format, capture refusals, integrity checks,
//! admission against a destination and all-or-nothing import.
//!
//! Captures run on the Reference CPU Provider. Wire forgeries re-seal the
//! envelope with a fresh checksum, so each refusal comes from the field check
//! under test and not from the outer checksum.

use crate::inference_state::{
    HEADER_BYTES, ImportDestination, ImportExpectation, InferenceStateEnvelope,
    InferenceStateError, InferenceStateStore, KV_DENSE_F32_SCHEMA, RestoreTarget,
    STATE_ENVELOPE_MAGIC, STATE_FORMAT_VERSION, StateAuthorization, StateCodecLimits, Writer,
    capture_kv_state, capture_kv_state_with_recurrent, checksum, decode_envelope,
    decode_envelope_within, encode_envelope, identity_from_cache, state_layout_of,
};
use crate::inference_state_recurrent::{
    RECURRENT_STATE_FORMAT_VERSION, RecurrentLayerSpec, RecurrentLayerState, RecurrentSection,
    RecurrentSlotSource, write_section,
};
use crate::tensor::HostTensor;
use crate::{
    ComputeDType, DTypeDescriptor, GenerationModelReference, InferenceSessionId, KvCache,
    KvCacheCompatibility, KvCacheId, KvCacheLayoutMetadata, KvCacheLifecycleState, KvCacheManager,
    KvCacheScope, KvLayerResourceBinding, MemoryAllocationId, MemoryManager, MemoryManagerConfig,
    ModelArtifactId, ModelArtifactKind, ModelDigest, ModelName, ModelRevision,
    RecurrentStateResourceBinding, SamplingRngState, TensorResourceId, TokenizerId,
};
use magnetar_provider_api::provider_api::ProviderExecutionApi;
use std::collections::BTreeSet;

const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const OTHER_DIGEST: &str =
    "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn limits() -> StateCodecLimits {
    StateCodecLimits::default()
}

fn session(name: &str) -> InferenceSessionId {
    InferenceSessionId::new(name).unwrap()
}

fn rng() -> SamplingRngState {
    SamplingRngState::inspectable(vec![0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4])
}

fn record(id: &str) -> KvCache {
    let model = GenerationModelReference::ModelArtifact(ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("state-model").unwrap(),
        ModelRevision::new("rev-1").unwrap(),
        ModelDigest::parse(DIGEST).unwrap(),
    ));
    let mut compatibility = KvCacheCompatibility::new(model, TokenizerId::new("tok-1").unwrap());
    compatibility.model_architecture = Some("component-1".into());
    let mut layout = KvCacheLayoutMetadata::contiguous(2, 1, 2, 8, ComputeDType::Float32);
    layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    KvCache::new(
        KvCacheId::new(id).unwrap(),
        KvCacheScope::Session,
        compatibility,
        layout,
    )
}

fn spec(layer: u32, shape: Vec<u64>) -> RecurrentLayerSpec {
    RecurrentLayerSpec {
        layer,
        dtype: ComputeDType::Float32,
        shape,
    }
}

/// The two recurrent layers the fixture carries: layer 0 is `[4, 3]` (48
/// bytes), layer 1 is `[1, 4]` (16 bytes).
fn expected_specs() -> Vec<RecurrentLayerSpec> {
    vec![spec(0, vec![4, 3]), spec(1, vec![1, 4])]
}

fn sources() -> Vec<RecurrentSlotSource<'static>> {
    vec![
        RecurrentSlotSource {
            layer: 0,
            slot: "rec.layer0",
        },
        RecurrentSlotSource {
            layer: 1,
            slot: "rec.layer1",
        },
    ]
}

/// A committed source cache: three KV rows at positions 7..10 in two layers,
/// and one recurrent slot per layer, written to the Provider.
fn source_cache(provider: &dyn ProviderExecutionApi) -> KvCache {
    let mut cache = record("kv-source");
    cache.lifecycle = KvCacheLifecycleState::Ready;
    cache.layout.current_token_length = 3;
    cache.layout.position_start = 7;
    cache.layout.position_end_exclusive = 10;
    for layer in 0..2u32 {
        let k = TensorResourceId::new(format!("source-k-{layer}"));
        let v = TensorResourceId::new(format!("source-v-{layer}"));
        let mut k_store: Vec<f32> = (0..6)
            .map(|i| 1.5 + layer as f32 + i as f32 * 0.25)
            .collect();
        let mut v_store: Vec<f32> = (0..6).map(|i| -(2.5 + i as f32 * 0.5)).collect();
        k_store.extend(std::iter::repeat_n(999.0, 10));
        v_store.extend(std::iter::repeat_n(-999.0, 10));
        provider
            .write_tensor(k.clone(), HostTensor::new(vec![8, 2], k_store).unwrap())
            .unwrap();
        provider
            .write_tensor(v.clone(), HostTensor::new(vec![8, 2], v_store).unwrap())
            .unwrap();
        cache.layer_resources.insert(
            layer,
            KvLayerResourceBinding {
                k,
                v,
                k_allocation: MemoryAllocationId::new(u64::from(layer) * 2 + 1),
                v_allocation: MemoryAllocationId::new(u64::from(layer) * 2 + 2),
            },
        );
    }
    for (layer, shape) in [(0u32, vec![4u64, 3]), (1, vec![1, 4])] {
        let slot = format!("rec.layer{layer}");
        let count: u64 = shape.iter().product();
        let values: Vec<f32> = (0..count)
            .map(|i| layer as f32 * 10.0 + i as f32 * 0.5 - 3.0)
            .collect();
        let resource = TensorResourceId::new(format!("source-{slot}"));
        provider
            .write_tensor(
                resource.clone(),
                HostTensor::new(shape.clone(), values).unwrap(),
            )
            .unwrap();
        cache.recurrent_resources.insert(
            slot,
            RecurrentStateResourceBinding {
                resource,
                allocation: MemoryAllocationId::new(100 + u64::from(layer)),
                shape,
                compatibility_key: "recurrent-fixture".into(),
            },
        );
    }
    cache
}

fn authorization(envelope_id: &str, single_use: bool) -> StateAuthorization {
    StateAuthorization {
        tenant: "tenant-a".into(),
        source_node: "node-a".into(),
        destination_nodes: BTreeSet::from(["node-b".to_string()]),
        envelope_id: envelope_id.into(),
        single_use,
        expires_at_millis: None,
    }
}

fn expectation(template: &KvCache) -> ImportExpectation {
    ImportExpectation {
        identity: identity_from_cache(template).unwrap(),
        layout: state_layout_of(&template.layout).unwrap(),
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
    }
}

/// Captures the fixture with its recurrent slots and returns the envelope and
/// its encoding.
fn capture_recurrent(envelope_id: &str, single_use: bool) -> (InferenceStateEnvelope, Vec<u8>) {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let envelope = capture_kv_state_with_recurrent(
        &source,
        &cache,
        &rng(),
        authorization(envelope_id, single_use),
        &limits(),
        &sources(),
    )
    .expect("recurrent capture");
    let bytes = encode_envelope(&envelope, &limits()).expect("encode");
    (envelope, bytes)
}

/// The same cache captured as KV-only state: no recurrent slots.
fn capture_kv_only(envelope_id: &str) -> (InferenceStateEnvelope, Vec<u8>) {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut cache = source_cache(&source);
    cache.recurrent_resources.clear();
    let envelope = capture_kv_state(
        &source,
        &cache,
        &rng(),
        authorization(envelope_id, false),
        &limits(),
    )
    .expect("kv capture");
    let bytes = encode_envelope(&envelope, &limits()).expect("encode");
    (envelope, bytes)
}

fn refusal<T>(result: Result<T, InferenceStateError>) -> InferenceStateError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("the state was accepted but a refusal was expected"),
    }
}

fn body_of(bytes: &[u8]) -> Vec<u8> {
    bytes[HEADER_BYTES..bytes.len() - 32].to_vec()
}

/// Seals a body under a header of the given format version, with a fresh
/// checksum, so a forged body reaches the field parser.
fn seal(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&STATE_ENVELOPE_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
    let digest = checksum(&out);
    out.extend_from_slice(&digest);
    out
}

fn section_bytes(section: &RecurrentSection) -> Vec<u8> {
    let mut writer = Writer { bytes: Vec::new() };
    write_section(&mut writer, section);
    writer.bytes
}

/// Splits a version 3 body into the KV prefix and the recurrent section bytes.
fn split_body(bytes: &[u8], section: &RecurrentSection) -> (Vec<u8>, Vec<u8>) {
    let body = body_of(bytes);
    let tail = section_bytes(section);
    assert!(body.ends_with(&tail), "the section is the body's tail");
    (body[..body.len() - tail.len()].to_vec(), tail)
}

fn forged_section_envelope(prefix: &[u8], section: &[u8]) -> Vec<u8> {
    let mut body = prefix.to_vec();
    body.extend_from_slice(section);
    seal(RECURRENT_STATE_FORMAT_VERSION, &body)
}

#[test]
fn recurrent_envelope_round_trips_at_format_version_3_with_one_digest_per_layer() {
    let (envelope, bytes) = capture_recurrent("rec-wire", false);

    assert_eq!(
        u16::from_le_bytes([bytes[8], bytes[9]]),
        RECURRENT_STATE_FORMAT_VERSION
    );
    let section = envelope.recurrent.as_ref().expect("a recurrent section");
    assert_eq!(section.committed_tokens, 3);
    assert_eq!(section.layers.len(), 2);
    assert_eq!(section.layers[0].spec, spec(0, vec![4, 3]));
    assert_eq!(section.layers[1].spec, spec(1, vec![1, 4]));
    assert_eq!(section.layers[0].bytes.len(), 48);
    assert_eq!(section.layers[1].bytes.len(), 16);
    assert_eq!(envelope.payload_bytes(), 96 + 48 + 16);

    let decoded = decode_envelope(&bytes, &limits()).expect("decode");
    assert_eq!(decoded, envelope);
    assert_eq!(encode_envelope(&decoded, &limits()).unwrap(), bytes);
}

#[test]
fn kv_only_envelope_is_still_written_as_format_version_2_with_no_section() {
    let (envelope, bytes) = capture_kv_only("kv-only");

    assert_eq!(
        u16::from_le_bytes([bytes[8], bytes[9]]),
        STATE_FORMAT_VERSION
    );
    assert_eq!(envelope.schema, KV_DENSE_F32_SCHEMA);
    assert!(envelope.recurrent.is_none());
    assert_eq!(envelope.payload_bytes(), 96);
    assert_eq!(decode_envelope(&bytes, &limits()).unwrap(), envelope);
}

#[test]
fn kv_only_capture_still_refuses_a_cache_that_holds_recurrent_state() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let error = refusal(capture_kv_state(
        &source,
        &cache,
        &rng(),
        authorization("refused", false),
        &limits(),
    ));
    assert_eq!(
        error,
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent state is outside schema v1",
        }
    );
}

#[test]
fn version_1_and_version_2_envelopes_still_decode_with_no_recurrent_section() {
    let (envelope, bytes) = capture_kv_only("backward");
    assert_eq!(decode_envelope(&bytes, &limits()).unwrap(), envelope);

    // A version 1 envelope is the same body without the trailing token-digest
    // flag, under a version 1 header.
    let body = body_of(&bytes);
    let v1 = seal(1, &body[..body.len() - 1]);
    let decoded = decode_envelope(&v1, &limits()).expect("version 1 decodes");
    assert!(decoded.recurrent.is_none());
    assert!(decoded.token_digest.is_none());
    assert_eq!(decoded.blobs, envelope.blobs);
}

#[test]
fn a_reader_that_stops_at_version_2_refuses_a_version_3_envelope_by_name() {
    let (_, bytes) = capture_recurrent("old-reader", false);
    let old_reader = 1..=2;
    assert_eq!(
        decode_envelope_within(&bytes, &limits(), old_reader),
        Err(InferenceStateError::UnsupportedFormatVersion { found: 3 })
    );
    assert!(decode_envelope(&bytes, &limits()).is_ok());
}

#[test]
fn capture_refuses_unlisted_duplicated_or_unknown_slots_with_nothing_captured() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let refused_with = |named: &[RecurrentSlotSource<'_>]| {
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("slots", false),
            &limits(),
            named,
        ))
    };
    let mismatch = InferenceStateError::CaptureUnsupported {
        reason: "recurrent slots do not match the cache",
    };

    assert_eq!(
        refused_with(&sources()[..1]),
        mismatch,
        "a slot is unlisted"
    );
    assert_eq!(
        refused_with(&[
            RecurrentSlotSource {
                layer: 0,
                slot: "rec.layer0",
            },
            RecurrentSlotSource {
                layer: 1,
                slot: "rec.layer0",
            },
        ]),
        mismatch,
        "a slot is named twice"
    );
    assert_eq!(
        refused_with(&[
            RecurrentSlotSource {
                layer: 0,
                slot: "rec.layer0",
            },
            RecurrentSlotSource {
                layer: 1,
                slot: "no.such.slot",
            },
        ]),
        mismatch,
        "a named slot does not exist"
    );
    assert_eq!(
        refused_with(&[
            RecurrentSlotSource {
                layer: 0,
                slot: "rec.layer0",
            },
            RecurrentSlotSource {
                layer: 1,
                slot: "rec.layer1",
            },
            RecurrentSlotSource {
                layer: 2,
                slot: "rec.layer1",
            },
        ]),
        mismatch,
        "one slot is named on two layers"
    );
}

#[test]
fn capture_refuses_a_tensor_missing_from_the_provider_or_not_filling_its_shape() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut missing = source_cache(&source);
    missing
        .recurrent_resources
        .get_mut("rec.layer0")
        .unwrap()
        .resource = TensorResourceId::new("no-such-tensor");
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &missing,
            &rng(),
            authorization("missing", false),
            &limits(),
            &sources(),
        )),
        InferenceStateError::MissingTensor { layer: 0 }
    );

    // The shape matches the binding, but the data does not fill it.
    let cache = source_cache(&source);
    let resource = cache.recurrent_resources["rec.layer1"].resource.clone();
    source.write_tensor(
        resource,
        HostTensor {
            shape: vec![1, 4],
            data: vec![0.0; 3],
        },
    );
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("short-data", false),
            &limits(),
            &sources(),
        )),
        InferenceStateError::InvalidTensorShape { layer: 1 }
    );
}

#[test]
fn capture_refuses_unsorted_layers_and_uncommitted_recurrent_values() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let reversed = [sources()[1], sources()[0]];
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("order", false),
            &limits(),
            &reversed,
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent layers must be unique and ascending",
        }
    );

    let mut pending = source_cache(&source);
    let binding = pending.recurrent_resources["rec.layer0"].clone();
    pending
        .pending_recurrent_resources
        .insert("rec.layer0".into(), binding);
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &pending,
            &rng(),
            authorization("pending", false),
            &limits(),
            &sources(),
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent state has uncommitted values",
        }
    );
}

#[test]
fn capture_refuses_a_tensor_whose_shape_disagrees_with_its_binding() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    // Same element count as layer 0 (`[4, 3]`), different shape.
    let resource = cache.recurrent_resources["rec.layer0"].resource.clone();
    source.write_tensor(
        resource,
        HostTensor::new(vec![2, 6], vec![0.0; 12]).unwrap(),
    );
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("shape", false),
            &limits(),
            &sources(),
        )),
        InferenceStateError::InvalidTensorShape { layer: 0 }
    );
}

#[test]
fn a_truncated_recurrent_payload_is_refused_even_when_resealed() {
    let (envelope, bytes) = capture_recurrent("truncated", false);
    let section = envelope.recurrent.as_ref().unwrap();
    let (prefix, tail) = split_body(&bytes, section);
    let forged = forged_section_envelope(&prefix, &tail[..tail.len() - 4]);
    assert_eq!(
        decode_envelope(&forged, &limits()),
        Err(InferenceStateError::Malformed {
            field: "recurrent_blob"
        })
    );
}

#[test]
fn a_corrupted_recurrent_payload_is_refused_by_its_digest_even_when_resealed() {
    let (envelope, bytes) = capture_recurrent("corrupt", false);
    let section = envelope.recurrent.as_ref().unwrap();
    let (prefix, tail) = split_body(&bytes, section);
    // The last byte of the body is the last byte of layer 1's payload.
    let mut altered = tail.clone();
    *altered.last_mut().unwrap() ^= 0x01;
    let forged = forged_section_envelope(&prefix, &altered);
    assert_eq!(
        decode_envelope(&forged, &limits()),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 1 })
    );
}

#[test]
fn a_forged_digest_is_refused_at_encode_and_at_decode() {
    let (mut envelope, bytes) = capture_recurrent("forged-digest", false);
    envelope.recurrent.as_mut().unwrap().layers[0].digest[0] ^= 0x01;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::RecurrentDigestMismatch { layer: 0 }
    );

    let (_, good) = capture_recurrent("forged-digest-wire", false);
    let good_envelope = decode_envelope(&good, &limits()).unwrap();
    let section = good_envelope.recurrent.as_ref().unwrap();
    let (prefix, _) = split_body(&good, section);
    let mut wire = section.clone();
    wire.layers[0].digest[0] ^= 0x01;
    let forged = forged_section_envelope(&prefix, &section_bytes(&wire));
    assert_eq!(
        decode_envelope(&forged, &limits()),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 0 })
    );
    assert!(!bytes.is_empty());
}

#[test]
fn duplicated_and_out_of_order_layers_are_refused_on_the_wire() {
    let (envelope, bytes) = capture_recurrent("order-wire", false);
    let section = envelope.recurrent.as_ref().unwrap();
    let (prefix, _) = split_body(&bytes, section);
    let first = section.layers[0].clone();
    let second = section.layers[1].clone();

    let duplicated = RecurrentSection {
        committed_tokens: 3,
        layers: vec![first.clone(), first.clone()],
    };
    assert_eq!(
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&duplicated)),
            &limits()
        ),
        Err(InferenceStateError::Malformed {
            field: "recurrent_layer"
        })
    );

    let reversed = RecurrentSection {
        committed_tokens: 3,
        layers: vec![second, first],
    };
    assert_eq!(
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&reversed)),
            &limits()
        ),
        Err(InferenceStateError::Malformed {
            field: "recurrent_layer"
        })
    );
}

#[test]
fn a_layer_outside_the_model_is_refused_at_encode() {
    let (mut envelope, _) = capture_recurrent("outside", false);
    let section = envelope.recurrent.as_mut().unwrap();
    let outside = RecurrentLayerState::new(spec(2, vec![1, 4]), vec![0u8; 16]);
    section.layers[1] = outside;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed {
            field: "recurrent_layer"
        }
    );
}

#[test]
fn a_section_position_that_differs_from_the_envelope_position_is_refused() {
    let (mut envelope, bytes) = capture_recurrent("position", false);
    envelope.recurrent.as_mut().unwrap().committed_tokens = 2;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::IncompatibleState {
            field: "recurrent_position"
        }
    );

    let section = decode_envelope(&bytes, &limits())
        .unwrap()
        .recurrent
        .unwrap();
    let (prefix, _) = split_body(&bytes, &section);
    let mut wire = section.clone();
    wire.committed_tokens = 2;
    assert_eq!(
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&wire)),
            &limits()
        ),
        Err(InferenceStateError::IncompatibleState {
            field: "recurrent_position"
        })
    );
}

#[test]
fn wire_dtype_rank_and_layer_count_forgeries_are_refused_by_name() {
    let (envelope, bytes) = capture_recurrent("forge-fields", false);
    let section = envelope.recurrent.as_ref().unwrap();
    let (prefix, tail) = split_body(&bytes, section);
    // Section layout: committed (4), count (4), then per entry the layer (4),
    // the dtype tag (1) and the rank (1). The first entry starts at offset 8.
    let with_byte = |offset: usize, value: u8| {
        let mut altered = tail.clone();
        altered[offset] = value;
        forged_section_envelope(&prefix, &altered)
    };

    assert_eq!(
        decode_envelope(&with_byte(12, 2), &limits()),
        Err(InferenceStateError::Malformed {
            field: "recurrent_dtype"
        })
    );
    assert_eq!(
        decode_envelope(&with_byte(13, 0), &limits()),
        Err(InferenceStateError::Malformed {
            field: "recurrent_shape"
        })
    );
    assert_eq!(
        decode_envelope(&with_byte(13, 5), &limits()),
        Err(InferenceStateError::LimitExceeded {
            field: "recurrent_rank"
        })
    );

    let mut huge_count = tail.clone();
    huge_count[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        decode_envelope(&forged_section_envelope(&prefix, &huge_count), &limits()),
        Err(InferenceStateError::LimitExceeded {
            field: "recurrent_layers"
        })
    );
}

#[test]
fn encode_refuses_zero_oversized_and_overflowing_shapes_before_sizing_anything() {
    let (base, _) = capture_recurrent("shapes", false);
    let with_shape = |shape: Vec<u64>| {
        let mut envelope = base.clone();
        let layer = envelope.recurrent.as_mut().unwrap();
        layer.layers[0].spec.shape = shape;
        layer.layers[0].bytes = Vec::new();
        layer.layers[0].digest =
            crate::inference_state_recurrent::recurrent_digest(&layer.layers[0].spec, &[]);
        encode_envelope(&envelope, &limits()).map(|_| ())
    };

    assert_eq!(
        refusal(with_shape(vec![])),
        InferenceStateError::Malformed {
            field: "recurrent_shape"
        }
    );
    assert_eq!(
        refusal(with_shape(vec![0, 3])),
        InferenceStateError::Malformed {
            field: "recurrent_shape"
        }
    );
    assert_eq!(
        refusal(with_shape(vec![1, 1, 1, 1, 3])),
        InferenceStateError::LimitExceeded {
            field: "recurrent_rank"
        }
    );
    assert_eq!(
        refusal(with_shape(vec![u64::MAX, 2])),
        InferenceStateError::LimitExceeded {
            field: "recurrent_shape"
        }
    );
    // Products that wrap to zero if the multiplication is not checked.
    assert_eq!(
        refusal(with_shape(vec![1 << 62, 4])),
        InferenceStateError::LimitExceeded {
            field: "recurrent_shape"
        }
    );
    assert_eq!(
        refusal(with_shape(vec![1 << 62, 1])),
        InferenceStateError::LimitExceeded {
            field: "recurrent_shape"
        }
    );
}

#[test]
fn encode_refuses_a_non_float32_recurrent_dtype_and_an_empty_section() {
    let (mut envelope, _) = capture_recurrent("dtype-empty", false);
    envelope.recurrent.as_mut().unwrap().layers[0].spec.dtype = ComputeDType::Float16;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::IncompatibleState {
            field: "recurrent_dtype"
        }
    );

    let (mut empty, _) = capture_recurrent("empty", false);
    empty.recurrent = Some(RecurrentSection {
        committed_tokens: 3,
        layers: Vec::new(),
    });
    assert_eq!(
        refusal(encode_envelope(&empty, &limits()).map(|_| ())),
        InferenceStateError::Malformed {
            field: "recurrent_layers"
        }
    );
}

#[test]
fn a_recurrent_payload_over_the_blob_bound_is_refused() {
    let (envelope, _) = capture_recurrent("blob-bound", false);
    // Layer 0 is 48 bytes; the KV blobs are 24 bytes each and still fit.
    let tight = StateCodecLimits {
        max_blob_bytes: 32,
        ..StateCodecLimits::default()
    };
    assert_eq!(
        refusal(encode_envelope(&envelope, &tight).map(|_| ())),
        InferenceStateError::LimitExceeded {
            field: "recurrent_blob"
        }
    );
}

#[test]
fn a_recurrent_payload_whose_length_disagrees_with_its_shape_is_refused_at_encode() {
    let (mut envelope, _) = capture_recurrent("short", false);
    let layer = &mut envelope.recurrent.as_mut().unwrap().layers[1];
    layer.bytes.truncate(12);
    layer.digest = crate::inference_state_recurrent::recurrent_digest(&layer.spec, &layer.bytes);
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed {
            field: "recurrent_blob"
        }
    );
}

#[test]
fn matching_recurrent_expectation_admits_and_publishes_the_state() {
    let (envelope, bytes) = capture_recurrent("admit", false);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let restored = session("restored");

    store
        .import_with_recurrent(
            restored.clone(),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )
        .expect("the matching recurrent state is admitted");

    assert_eq!(store.state(&restored), Some(&envelope));
    assert_eq!(store.reserved_bytes(), 160);
}

#[test]
fn an_import_with_a_missing_or_extra_recurrent_layer_is_refused_and_publishes_nothing() {
    let (_, bytes) = capture_recurrent("layer-set", true);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let target = session("layer-set");
    let refused_with = |store: &mut InferenceStateStore, expected: &[RecurrentLayerSpec]| {
        refusal(store.import_with_recurrent(
            target.clone(),
            &bytes,
            &limits(),
            &expectation(&template),
            expected,
        ))
    };
    let layers = InferenceStateError::IncompatibleState {
        field: "recurrent_layers",
    };

    assert_eq!(
        refused_with(&mut store, &expected_specs()[..1]),
        layers,
        "missing"
    );
    assert_eq!(
        refused_with(&mut store, &[]),
        layers,
        "no recurrent layers expected"
    );
    let mut extra = expected_specs();
    extra.push(spec(2, vec![1, 1]));
    assert_eq!(refused_with(&mut store, &extra), layers, "an extra layer");
    assert_eq!(
        refusal(store.import(target.clone(), &bytes, &limits(), &expectation(&template),)),
        layers,
        "the host import without recurrent expectations"
    );

    assert_eq!(store.state(&target), None);
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0, "nothing is spent");
}

#[test]
fn an_import_with_a_different_layer_index_dtype_or_shape_is_refused() {
    let (_, bytes) = capture_recurrent("fields", false);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let target = session("fields");
    let refused_with = |store: &mut InferenceStateStore, expected: &[RecurrentLayerSpec]| {
        refusal(store.import_with_recurrent(
            target.clone(),
            &bytes,
            &limits(),
            &expectation(&template),
            expected,
        ))
    };

    let moved = vec![spec(0, vec![4, 3]), spec(2, vec![1, 4])];
    assert_eq!(
        refused_with(&mut store, &moved),
        InferenceStateError::IncompatibleState {
            field: "recurrent_layers"
        }
    );
    let half = vec![
        spec(0, vec![4, 3]),
        RecurrentLayerSpec {
            layer: 1,
            dtype: ComputeDType::Float16,
            shape: vec![1, 4],
        },
    ];
    assert_eq!(
        refused_with(&mut store, &half),
        InferenceStateError::IncompatibleState {
            field: "recurrent_dtype"
        }
    );
    let reshaped = vec![spec(0, vec![4, 1]), spec(1, vec![1, 4])];
    assert_eq!(
        refused_with(&mut store, &reshaped),
        InferenceStateError::IncompatibleState {
            field: "recurrent_shape"
        }
    );
    let unsorted = vec![spec(1, vec![1, 4]), spec(0, vec![4, 3])];
    assert_eq!(
        refused_with(&mut store, &unsorted),
        InferenceStateError::Malformed {
            field: "expected_recurrent_layers"
        }
    );
    assert_eq!(store.state(&target), None);
}

#[test]
fn a_mismatched_model_identity_is_still_refused_with_recurrent_state() {
    let (_, bytes) = capture_recurrent("identity", false);
    let template = record("restore-template");
    let mut other = expectation(&template);
    other.identity.model_digest = OTHER_DIGEST.into();
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("identity"),
            &bytes,
            &limits(),
            &other,
            &expected_specs(),
        )),
        InferenceStateError::IncompatibleState {
            field: "model_digest"
        }
    );
}

#[test]
fn the_state_quota_and_the_store_budget_both_count_recurrent_bytes() {
    let (_, bytes) = capture_recurrent("quota", false);
    let template = record("restore-template");

    let mut tight = expectation(&template);
    tight.max_state_bytes = 159;
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("quota"),
            &bytes,
            &limits(),
            &tight,
            &expected_specs(),
        )),
        InferenceStateError::QuotaExceeded {
            field: "state_bytes"
        }
    );

    let mut small_store = InferenceStateStore::new(159);
    assert_eq!(
        refusal(small_store.import_with_recurrent(
            session("budget"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )),
        InferenceStateError::QuotaExceeded {
            field: "store_budget"
        }
    );
}

#[test]
fn a_refused_single_use_recurrent_envelope_stays_unspent_and_admits_once_fixed() {
    let (_, bytes) = capture_recurrent("single-use", true);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let wrong = vec![spec(0, vec![4, 3])];
    assert!(
        store
            .import_with_recurrent(
                session("first"),
                &bytes,
                &limits(),
                &expectation(&template),
                &wrong,
            )
            .is_err()
    );
    assert_eq!(store.consumed_envelope_count(), 0);

    store
        .import_with_recurrent(
            session("first"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )
        .expect("the right expectation admits the still-unspent envelope");
    assert_eq!(store.consumed_envelope_count(), 1);

    assert_eq!(
        refusal(store.import_with_recurrent(
            session("replay"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )),
        InferenceStateError::Replayed
    );
}

#[test]
fn a_corrupted_recurrent_envelope_publishes_nothing_on_import() {
    let (envelope, bytes) = capture_recurrent("corrupt-import", false);
    let section = envelope.recurrent.as_ref().unwrap();
    let (prefix, tail) = split_body(&bytes, section);
    // Layer 0's payload starts after its entry header: the layer (4), dtype
    // (1), rank (1), two dimensions (16), digest (32) and blob length (8), so
    // at offset 8 + 62 = 70 of the section.
    let mut altered = tail.clone();
    altered[70] ^= 0x01;
    let forged = forged_section_envelope(&prefix, &altered);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("corrupt"),
            &forged,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )),
        InferenceStateError::RecurrentDigestMismatch { layer: 0 }
    );
    assert_eq!(store.state(&session("corrupt")), None);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn a_kv_only_envelope_imports_with_no_recurrent_expectation_and_refuses_one() {
    let (_, bytes) = capture_kv_only("kv-import");
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("kv-expects"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected_specs(),
        )),
        InferenceStateError::IncompatibleState {
            field: "recurrent_layers"
        }
    );
    store
        .import_with_recurrent(
            session("kv-plain"),
            &bytes,
            &limits(),
            &expectation(&template),
            &[],
        )
        .expect("KV-only state imports as before");
    assert_eq!(store.reserved_bytes(), 96);
}

#[test]
fn the_bound_import_refuses_recurrent_state_and_binds_nothing() {
    let (_, bytes) = capture_recurrent("bound", false);
    let template = record("restore-template");
    let destination = ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
        accept_unidentified_state: false,
    };
    let target = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let result: Result<KvCacheId, InferenceStateError> = store.import_bound(
        session("bound"),
        &bytes,
        &limits(),
        &destination,
        template,
        RestoreTarget {
            kv: &mut kv,
            memory: &mut memory,
            provider: &target,
        },
    );
    assert_eq!(
        refusal(result),
        InferenceStateError::IncompatibleState {
            field: "recurrent_layers"
        }
    );
    assert_eq!(store.state(&session("bound")), None);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn the_fixture_has_the_two_recurrent_slots_the_expected_specs_describe() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    assert_eq!(cache.recurrent_resources.len(), 2);
    assert_eq!(cache.recurrent_resources["rec.layer0"].shape, vec![4, 3]);
    assert_eq!(cache.recurrent_resources["rec.layer1"].shape, vec![1, 4]);
    assert_eq!(cache.layout.current_token_length, 3);
    assert_eq!(expected_specs()[0].shape, vec![4, 3]);
    assert_eq!(expected_specs()[1].shape, vec![1, 4]);
}
