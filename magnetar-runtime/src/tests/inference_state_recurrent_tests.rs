//! Tests for the recurrent state section of the inference state envelope
//! (format version 4): the wire format, capture refusals, integrity checks,
//! admission against a destination and all-or-nothing import.
//!
//! The fixture is a three-layer hybrid. Layer 0 keeps no K/V and holds two
//! slots (a convolution and a delta-rule state); layer 1 keeps K/V only;
//! layer 2 keeps K/V and one slot. Captures run on the Reference CPU Provider.
//! Wire forgeries re-seal the envelope with a fresh checksum, so each refusal
//! comes from the field check under test and not from the outer checksum.

use crate::inference_state::tests::CopyFailingProvider;
use crate::inference_state::{
    HEADER_BYTES, ImportDestination, ImportExpectation, InferenceStateEnvelope,
    InferenceStateError, InferenceStateStore, KV_DENSE_F32_SCHEMA, RestoreTarget,
    STATE_ENVELOPE_MAGIC, STATE_FORMAT_VERSION, StateAuthorization, StateBlobKind,
    StateCodecLimits, Writer, admit_state_with_recurrent, capture_kv_state,
    capture_kv_state_with_recurrent, checksum, decode_envelope, decode_envelope_within,
    encode_envelope, identity_from_cache, kv_less_layers_of, state_layout_of,
};
use crate::inference_state_recurrent::{
    RECURRENT_STATE_FORMAT_VERSION, RecurrentExpectation, RecurrentLayerSpec, RecurrentLayerState,
    RecurrentSection, RecurrentSlotTarget, admit_recurrent, capture_recurrent_section,
    recurrent_digest, write_section,
};
use crate::reference_cpu::ReferenceCpuExecutor;
use crate::tensor::HostTensor;
use crate::{
    ComputeDType, DTypeDescriptor, GenerationModelReference, InferenceSessionId, KvCache,
    KvCacheCompatibility, KvCacheId, KvCacheLayoutMetadata, KvCacheLifecycleState, KvCacheManager,
    KvCacheScope, KvLayerResourceBinding, MemoryAllocationId, MemoryAllocationState, MemoryManager,
    MemoryManagerConfig, ModelArtifactId, ModelArtifactKind, ModelDigest, ModelName, ModelRevision,
    RecurrentStateResourceBinding, SamplingRngState, TensorResourceId, TokenizerId,
};
use magnetar_provider_api::provider_api::ProviderExecutionApi;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
/// Bytes above the restored state the quota keeps free: the memory manager
/// refuses an allocation that would leave it saturated (95% used), so a quota
/// equal to the state would refuse the last slot.
const HEADROOM: u64 = 64;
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

fn compatibility() -> KvCacheCompatibility {
    let model = GenerationModelReference::ModelArtifact(ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("state-model").unwrap(),
        ModelRevision::new("rev-1").unwrap(),
        ModelDigest::parse(DIGEST).unwrap(),
    ));
    let mut compatibility = KvCacheCompatibility::new(model, TokenizerId::new("tok-1").unwrap());
    compatibility.model_architecture = Some("component-1".into());
    compatibility
}

/// The hybrid cache's layout: three layers, layer 0 declared as keeping no K/V
/// by the configuration's per-layer widths.
fn hybrid_layout() -> KvCacheLayoutMetadata {
    let mut layout = KvCacheLayoutMetadata::contiguous(3, 1, 2, 8, ComputeDType::Float32)
        .with_layer_row_widths(vec![None, Some(2), Some(2)])
        .with_layer_value_row_widths(vec![None, Some(2), Some(2)]);
    layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    layout
}

fn record(id: &str) -> KvCache {
    KvCache::new(
        KvCacheId::new(id).unwrap(),
        KvCacheScope::Session,
        compatibility(),
        hybrid_layout(),
    )
}

/// A cache of two layers that all keep K/V: what a K/V-only model has.
fn plain_record(id: &str) -> KvCache {
    let mut layout = KvCacheLayoutMetadata::contiguous(2, 1, 2, 8, ComputeDType::Float32);
    layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    KvCache::new(
        KvCacheId::new(id).unwrap(),
        KvCacheScope::Session,
        compatibility(),
        layout,
    )
}

fn spec(layer: u32, slot: &str, shape: Vec<u64>) -> RecurrentLayerSpec {
    RecurrentLayerSpec {
        layer,
        slot: slot.into(),
        dtype: ComputeDType::Float32,
        shape,
    }
}

fn target(layer: u32, slot: &str, shape: Vec<u64>) -> RecurrentSlotTarget {
    RecurrentSlotTarget {
        spec: spec(layer, slot, shape),
        resource_id: format!("rec.{layer}.{slot}"),
        compatibility_key: "recurrent-fixture".into(),
    }
}

/// What the destination derives from its graph and configuration: layer 0
/// keeps no K/V and holds `conv` (`[4, 3]`, 48 bytes) and `delta` (`[3, 4]`,
/// 48 bytes, the same size on purpose); layer 2 holds `raw` (`[2, 2]`, 16
/// bytes).
fn expected() -> RecurrentExpectation {
    RecurrentExpectation {
        kv_less_layers: vec![0],
        slots: vec![
            target(0, "conv", vec![4, 3]),
            target(0, "delta", vec![3, 4]),
            target(2, "raw", vec![2, 2]),
        ],
    }
}

fn write_kv(provider: &dyn ProviderExecutionApi, cache: &mut KvCache, layers: &[u32]) {
    for &layer in layers {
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
}

fn committed(cache: &mut KvCache) {
    cache.lifecycle = KvCacheLifecycleState::Ready;
    cache.layout.current_token_length = 3;
    cache.layout.position_start = 7;
    cache.layout.position_end_exclusive = 10;
}

/// The values the fixture gives slot `index` of the expectation.
fn slot_values(index: usize, count: u64) -> Vec<f32> {
    (0..count)
        .map(|i| index as f32 * 100.0 + i as f32 * 0.5 - 3.0)
        .collect()
}

/// A committed hybrid source cache: three rows at positions 7..10 on layers 1
/// and 2, and the three recurrent slots, written to the Provider.
fn source_cache(provider: &dyn ProviderExecutionApi) -> KvCache {
    let mut cache = record("kv-source");
    committed(&mut cache);
    write_kv(provider, &mut cache, &[1, 2]);
    for (index, slot) in expected().slots.iter().enumerate() {
        let count: u64 = slot.spec.shape.iter().product();
        let resource = TensorResourceId::new(format!("source-{}", slot.resource_id));
        provider
            .write_tensor(
                resource.clone(),
                HostTensor::new(slot.spec.shape.clone(), slot_values(index, count)).unwrap(),
            )
            .unwrap();
        cache.recurrent_resources.insert(
            slot.resource_id.clone(),
            RecurrentStateResourceBinding {
                resource,
                allocation: MemoryAllocationId::new(100 + index as u64),
                shape: slot.spec.shape.clone(),
                compatibility_key: slot.compatibility_key.clone(),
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

fn destination() -> ImportDestination {
    ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
        accept_unidentified_state: true,
    }
}

/// Captures the hybrid fixture with its recurrent slots and returns the
/// envelope and its encoding.
fn capture_recurrent(envelope_id: &str, single_use: bool) -> (InferenceStateEnvelope, Vec<u8>) {
    let source = ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let envelope = capture_kv_state_with_recurrent(
        &source,
        &cache,
        &rng(),
        authorization(envelope_id, single_use),
        &limits(),
        &expected(),
    )
    .expect("recurrent capture");
    let bytes = encode_envelope(&envelope, &limits()).expect("encode");
    (envelope, bytes)
}

/// A K/V-only model's committed cache, captured as K/V-only state.
fn capture_kv_only(envelope_id: &str) -> (InferenceStateEnvelope, Vec<u8>) {
    let source = ReferenceCpuExecutor::new();
    let mut cache = plain_record("kv-source");
    committed(&mut cache);
    write_kv(&source, &mut cache, &[0, 1]);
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

/// Splits a version 4 body into the K/V prefix and the recurrent section bytes.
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

/// A hybrid envelope's prefix and decoded section, for forging its tail.
fn forgeable(envelope_id: &str) -> (Vec<u8>, RecurrentSection, Vec<u8>) {
    let (envelope, bytes) = capture_recurrent(envelope_id, false);
    let section = envelope.recurrent.expect("a section");
    let (prefix, tail) = split_body(&bytes, &section);
    (prefix, section, tail)
}

/// The offset of the first slot entry in the section bytes: the position (4),
/// the layers without K/V (4 and 4 each) and the slot count (4).
fn first_entry(section: &RecurrentSection) -> usize {
    4 + 4 + 4 * section.kv_less_layers.len() + 4
}

fn totals(memory: &MemoryManager) -> u64 {
    memory
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .map(|allocation| allocation.request.size_bytes)
        .sum()
}

#[test]
fn recurrent_envelope_round_trips_at_format_version_4_with_two_slots_on_one_layer() {
    let (envelope, bytes) = capture_recurrent("rec-wire", false);

    assert_eq!(
        u16::from_le_bytes([bytes[8], bytes[9]]),
        RECURRENT_STATE_FORMAT_VERSION
    );
    assert_eq!(RECURRENT_STATE_FORMAT_VERSION, 4);
    let section = envelope.recurrent.as_ref().expect("a recurrent section");
    assert_eq!(section.committed_tokens, 3);
    assert_eq!(section.kv_less_layers, vec![0]);
    let found: Vec<_> = section
        .slots
        .iter()
        .map(|state| (state.spec.layer, state.spec.slot.as_str()))
        .collect();
    assert_eq!(found, [(0, "conv"), (0, "delta"), (2, "raw")]);
    assert_eq!(section.slots[0].spec, spec(0, "conv", vec![4, 3]));
    assert_eq!(section.slots[1].spec, spec(0, "delta", vec![3, 4]));
    assert_eq!(section.slots[2].bytes.len(), 16);
    // Layer 0 keeps its blobs' place and they are empty; the others hold
    // three rows of two floats.
    let sizes: Vec<_> = envelope.blobs.iter().map(|blob| blob.bytes.len()).collect();
    assert_eq!(sizes, [0, 0, 24, 24, 24, 24]);
    assert_eq!(envelope.payload_bytes(), 96 + 48 + 48 + 16);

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

/// SHA-256 of the K/V-only fixture's encoding, taken from the code before the
/// recurrent section was reworked. A change to it is a change to what every
/// K/V-only export writes.
const KV_ONLY_GOLDEN_SHA256: &str =
    "a18471430982adb67d6e4cb39879f4f5bce8b44226792ba8f356f6e69d76cc66";

#[test]
fn kv_only_envelope_bytes_are_pinned_to_the_version_2_encoding() {
    let (_, bytes) = capture_kv_only("kv-only-golden");
    assert_eq!(&bytes[..8], &STATE_ENVELOPE_MAGIC);
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(digest, KV_ONLY_GOLDEN_SHA256);
}

#[test]
fn kv_only_capture_still_refuses_a_cache_that_holds_recurrent_state() {
    let source = ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let error = refusal(capture_kv_state(
        &source,
        &cache,
        &rng(),
        authorization("refused", false),
        &limits(),
    ));
    // The hybrid layout's own list of layers without K/V is not declared, so
    // the capture stops before it reads anything.
    assert_eq!(
        error,
        InferenceStateError::CaptureUnsupported {
            reason: "layers without K/V differ from the cache layout",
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
fn a_reader_that_stops_at_version_2_refuses_a_version_4_envelope_by_name() {
    let (_, bytes) = capture_recurrent("old-reader", false);
    let old_reader = 1..=2;
    assert_eq!(
        decode_envelope_within(&bytes, &limits(), old_reader),
        Err(InferenceStateError::UnsupportedFormatVersion { found: 4 })
    );
    assert!(decode_envelope(&bytes, &limits()).is_ok());
}

#[test]
fn version_3_is_retired_and_refused_whatever_the_reader_accepts() {
    let (_, bytes) = capture_recurrent("retired", false);
    let body = body_of(&bytes);
    let as_v3 = seal(3, &body);
    assert_eq!(
        decode_envelope(&as_v3, &limits()),
        Err(InferenceStateError::UnsupportedFormatVersion { found: 3 })
    );
    assert_eq!(
        decode_envelope_within(&as_v3, &limits(), 1..=9),
        Err(InferenceStateError::UnsupportedFormatVersion { found: 3 })
    );
    // A version 3 header over a K/V-only body is refused the same way.
    let (_, kv_bytes) = capture_kv_only("retired-kv");
    assert_eq!(
        decode_envelope(&seal(3, &body_of(&kv_bytes)), &limits()),
        Err(InferenceStateError::UnsupportedFormatVersion { found: 3 })
    );
}

#[test]
fn the_layers_without_kv_come_from_the_layout_and_unsupported_geometry_is_refused() {
    assert_eq!(kv_less_layers_of(&hybrid_layout()).unwrap(), vec![0]);
    assert_eq!(
        kv_less_layers_of(&plain_record("plain").layout).unwrap(),
        Vec::<u32>::new()
    );
    let refused = |layout: KvCacheLayoutMetadata| {
        assert_eq!(
            refusal(kv_less_layers_of(&layout)),
            InferenceStateError::CaptureUnsupported {
                reason: "per-layer geometry is outside schema v1",
            }
        );
    };
    // Another width among the layers that keep K/V: a heterogeneous layout.
    refused(hybrid_layout().with_layer_row_widths(vec![None, Some(2), Some(4)]));
    // K and V disagree on which layers keep none.
    refused(hybrid_layout().with_layer_value_row_widths(vec![Some(2), Some(2), Some(2)]));
    // A zero V width (latent attention) and index stores past the decoder
    // layers (token selection) are not the dense row either.
    refused(hybrid_layout().with_layer_value_row_widths(vec![None, Some(0), Some(0)]));
    refused(
        hybrid_layout()
            .with_layer_row_widths(vec![None, Some(2), Some(2), Some(8)])
            .with_layer_value_row_widths(vec![None, Some(2), Some(2), Some(0)]),
    );
}

#[test]
fn capture_refuses_unlisted_duplicated_or_unknown_slots_with_nothing_captured() {
    let source = ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let refused_with = |named: RecurrentExpectation| {
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("slots", false),
            &limits(),
            &named,
        ))
    };
    let mismatch = InferenceStateError::CaptureUnsupported {
        reason: "recurrent slots do not match the cache",
    };

    let mut unlisted = expected();
    unlisted.slots.pop();
    assert_eq!(refused_with(unlisted), mismatch, "a slot is unlisted");

    let mut unknown = expected();
    unknown.slots[2].resource_id = "no.such.slot".into();
    assert_eq!(refused_with(unknown), mismatch, "a named slot is unknown");

    let mut shared = expected();
    shared.slots[1].resource_id = shared.slots[0].resource_id.clone();
    assert_eq!(
        refused_with(shared),
        mismatch,
        "one cache slot is named twice"
    );

    let mut duplicated = expected();
    duplicated.slots[1] = duplicated.slots[0].clone();
    assert_eq!(
        refused_with(duplicated),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots must be unique and ascending",
        },
        "a (layer, slot) pair is named twice"
    );

    let mut unordered = expected();
    unordered.slots.swap(0, 1);
    assert_eq!(
        refused_with(unordered),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots must be unique and ascending",
        }
    );

    let mut renamed = expected();
    renamed.slots[0].spec.slot = "bad slot!".into();
    assert_eq!(
        refused_with(renamed),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent slots must be unique and ascending",
        },
        "a slot name the graph would refuse"
    );
}

#[test]
fn capture_refuses_a_layer_that_should_keep_kv_without_its_binding_and_the_reverse() {
    let source = ReferenceCpuExecutor::new();
    let refused_with = |cache: &KvCache, kv_less: Vec<u32>| {
        let mut named = expected();
        named.kv_less_layers = kv_less;
        refusal(capture_kv_state_with_recurrent(
            &source,
            cache,
            &rng(),
            authorization("kv-less", false),
            &limits(),
            &named,
        ))
    };

    // The configuration says layer 1 keeps K/V and its binding is missing: that
    // is an error, not a layer without K/V.
    let mut missing = source_cache(&source);
    missing.layer_resources.remove(&1);
    assert_eq!(
        refused_with(&missing, vec![0]),
        InferenceStateError::CaptureUnsupported {
            reason: "layer bindings do not cover every layer",
        }
    );

    // Listing the layer as keeping none does not make a missing binding one:
    // the list must equal the cache layout's.
    assert_eq!(
        refused_with(&missing, vec![0, 1]),
        InferenceStateError::CaptureUnsupported {
            reason: "layers without K/V differ from the cache layout",
        }
    );
    let cache = source_cache(&source);
    assert_eq!(
        refused_with(&cache, Vec::new()),
        InferenceStateError::CaptureUnsupported {
            reason: "layers without K/V differ from the cache layout",
        }
    );

    // A layer the configuration says keeps no K/V that nevertheless has a
    // binding is as inconsistent.
    let mut extra = source_cache(&source);
    write_kv(&source, &mut extra, &[0]);
    assert_eq!(
        refused_with(&extra, vec![0]),
        InferenceStateError::CaptureUnsupported {
            reason: "layer bindings do not cover every layer",
        }
    );
}

#[test]
fn capture_refuses_layers_without_kv_when_no_recurrent_state_declares_them() {
    let source = ReferenceCpuExecutor::new();
    let mut cache = source_cache(&source);
    cache.recurrent_resources.clear();
    let named = RecurrentExpectation {
        kv_less_layers: vec![0],
        slots: Vec::new(),
    };
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &cache,
            &rng(),
            authorization("no-state", false),
            &limits(),
            &named,
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "layers without K/V need recurrent state to declare them",
        }
    );
}

#[test]
fn capture_refuses_a_tensor_missing_from_the_provider_or_not_filling_its_shape() {
    let source = ReferenceCpuExecutor::new();
    let mut missing = source_cache(&source);
    missing
        .recurrent_resources
        .get_mut("rec.0.conv")
        .unwrap()
        .resource = TensorResourceId::new("no-such-tensor");
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &missing,
            &rng(),
            authorization("missing", false),
            &limits(),
            &expected(),
        )),
        InferenceStateError::MissingTensor { layer: 0 }
    );

    // The shape matches the binding, but the data does not fill it.
    let cache = source_cache(&source);
    let resource = cache.recurrent_resources["rec.2.raw"].resource.clone();
    source.write_tensor(
        resource,
        HostTensor {
            shape: vec![2, 2],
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
            &expected(),
        )),
        InferenceStateError::InvalidTensorShape { layer: 2 }
    );
}

#[test]
fn capture_refuses_uncommitted_recurrent_values_and_a_cache_not_at_a_boundary() {
    let source = ReferenceCpuExecutor::new();
    let mut pending = source_cache(&source);
    let binding = pending.recurrent_resources["rec.0.conv"].clone();
    pending
        .pending_recurrent_resources
        .insert("rec.0.conv".into(), binding);
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &pending,
            &rng(),
            authorization("pending", false),
            &limits(),
            &expected(),
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent state has uncommitted values",
        }
    );

    let mut staged = source_cache(&source);
    staged.lifecycle = KvCacheLifecycleState::Prefilling;
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &staged,
            &rng(),
            authorization("staged", false),
            &limits(),
            &expected(),
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "cache is not at a committed boundary",
        }
    );
}

#[test]
fn capture_refuses_a_tensor_or_binding_whose_shape_or_layout_disagrees() {
    let source = ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    // Same element count as `conv` (`[4, 3]`), different shape.
    let resource = cache.recurrent_resources["rec.0.conv"].resource.clone();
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
            &expected(),
        )),
        InferenceStateError::InvalidTensorShape { layer: 0 }
    );

    // The binding records another shape than the graph declares.
    let mut reshaped = source_cache(&source);
    reshaped
        .recurrent_resources
        .get_mut("rec.0.delta")
        .unwrap()
        .shape = vec![4, 3];
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &reshaped,
            &rng(),
            authorization("binding-shape", false),
            &limits(),
            &expected(),
        )),
        InferenceStateError::InvalidTensorShape { layer: 0 }
    );

    // The state was written under another model identity's layout key.
    let mut other_key = source_cache(&source);
    other_key
        .recurrent_resources
        .get_mut("rec.2.raw")
        .unwrap()
        .compatibility_key = "another-layout".into();
    assert_eq!(
        refusal(capture_kv_state_with_recurrent(
            &source,
            &other_key,
            &rng(),
            authorization("layout-key", false),
            &limits(),
            &expected(),
        )),
        InferenceStateError::CaptureUnsupported {
            reason: "recurrent state was written with another layout",
        }
    );
}

#[test]
fn a_truncated_recurrent_payload_is_refused_even_when_resealed() {
    let (prefix, _, tail) = forgeable("truncated");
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
    let (prefix, _, tail) = forgeable("corrupt");
    // The last byte of the body is the last byte of layer 2's payload.
    let mut altered = tail.clone();
    *altered.last_mut().unwrap() ^= 0x01;
    let forged = forged_section_envelope(&prefix, &altered);
    assert_eq!(
        decode_envelope(&forged, &limits()),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 2 })
    );
}

#[test]
fn a_forged_digest_is_refused_at_encode_and_at_decode() {
    let (mut envelope, _) = capture_recurrent("forged-digest", false);
    envelope.recurrent.as_mut().unwrap().slots[0].digest[0] ^= 0x01;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::RecurrentDigestMismatch { layer: 0 }
    );

    let (prefix, section, _) = forgeable("forged-digest-wire");
    let mut wire = section.clone();
    wire.slots[0].digest[0] ^= 0x01;
    let forged = forged_section_envelope(&prefix, &section_bytes(&wire));
    assert_eq!(
        decode_envelope(&forged, &limits()),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 0 })
    );
}

#[test]
fn the_digest_covers_the_slot_name() {
    let (prefix, section, _) = forgeable("slot-digest");
    // `delta` renamed `deltb` with its payload and digest kept: still in
    // order, still the same shape, refused only because the digest names the
    // slot.
    let mut wire = section.clone();
    wire.slots[1].spec.slot = "deltb".into();
    assert_eq!(
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&wire)),
            &limits()
        ),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 0 })
    );
}

#[test]
fn duplicated_and_out_of_order_slots_are_refused_on_the_wire() {
    let (prefix, section, _) = forgeable("order-wire");
    let [conv, delta, raw] = [
        section.slots[0].clone(),
        section.slots[1].clone(),
        section.slots[2].clone(),
    ];
    let forge = |slots: Vec<RecurrentLayerState>| {
        let wire = RecurrentSection {
            slots,
            ..section.clone()
        };
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&wire)),
            &limits(),
        )
    };
    let unordered = Err(InferenceStateError::Malformed {
        field: "recurrent_layer",
    });

    assert_eq!(
        forge(vec![conv.clone(), conv.clone(), raw.clone()]),
        unordered,
        "a duplicate slot"
    );
    assert_eq!(
        forge(vec![delta.clone(), conv.clone(), raw.clone()]),
        unordered,
        "two slots of one layer out of order"
    );
    assert_eq!(
        forge(vec![conv, delta, raw.clone(), raw]),
        unordered,
        "a duplicate of the last slot"
    );
}

#[test]
fn swapped_slots_of_the_same_total_size_are_refused_at_admission() {
    // `conv` is `[4, 3]` and `delta` is `[3, 4]`: the same 48 bytes each, so
    // swapping their contents keeps every size, order and digest valid. Only
    // the shape each slot must have tells them apart.
    let (prefix, section, _) = forgeable("swap");
    let mut swapped = section.clone();
    let (conv, delta) = (swapped.slots[0].clone(), swapped.slots[1].clone());
    swapped.slots[0] = RecurrentLayerState::new(spec(0, "conv", vec![3, 4]), delta.bytes.clone());
    swapped.slots[1] = RecurrentLayerState::new(spec(0, "delta", vec![4, 3]), conv.bytes.clone());
    let forged = forged_section_envelope(&prefix, &section_bytes(&swapped));
    assert!(
        decode_envelope(&forged, &limits()).is_ok(),
        "the swapped envelope is well formed: sizes, order and digests hold"
    );
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("swap"),
            &forged,
            &limits(),
            &expectation(&template),
            &expected(),
        )),
        InferenceStateError::IncompatibleState {
            field: "recurrent_shape"
        }
    );
    assert_eq!(store.state(&session("swap")), None);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn a_layer_outside_the_model_and_an_invalid_slot_name_are_refused() {
    let (mut envelope, _) = capture_recurrent("outside", false);
    let section = envelope.recurrent.as_mut().unwrap();
    section.slots[2] = RecurrentLayerState::new(spec(3, "raw", vec![2, 2]), vec![0u8; 16]);
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed {
            field: "recurrent_layer"
        }
    );

    let (mut envelope, _) = capture_recurrent("slot-name", false);
    for name in ["", "has space", "dotted.name", &"x".repeat(65)] {
        envelope.recurrent.as_mut().unwrap().slots[2] =
            RecurrentLayerState::new(spec(2, name, vec![2, 2]), vec![0u8; 16]);
        assert_eq!(
            refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
            InferenceStateError::Malformed {
                field: "recurrent_slot"
            },
            "slot name {name:?}"
        );
    }
}

#[test]
fn a_blob_is_empty_if_and_only_if_its_layer_is_listed_as_keeping_no_kv() {
    let (prefix, section, _) = forgeable("kv-less-list");
    let forge = |kv_less_layers: Vec<u32>| {
        let wire = RecurrentSection {
            kv_less_layers,
            ..section.clone()
        };
        decode_envelope(
            &forged_section_envelope(&prefix, &section_bytes(&wire)),
            &limits(),
        )
    };
    let blob_size = Err(InferenceStateError::Malformed { field: "blob_size" });

    // Layer 1 holds K/V but is listed: its blobs are not empty.
    assert_eq!(forge(vec![0, 1]), blob_size);
    // Layer 0's blobs are empty but it is not listed.
    assert_eq!(forge(Vec::new()), blob_size);
    assert_eq!(forge(vec![1]), blob_size);
    // A list that is not strictly ascending, or names a layer outside the model.
    let bad_list = Err(InferenceStateError::Malformed {
        field: "kv_less_layers",
    });
    assert_eq!(forge(vec![0, 0]), bad_list);
    assert_eq!(forge(vec![2, 0]), bad_list);
    assert_eq!(forge(vec![0, 3]), bad_list);
    assert!(forge(vec![0]).is_ok());

    // The same rule at encode: a blob that is not empty for a listed layer.
    let (mut envelope, _) = capture_recurrent("kv-less-encode", false);
    envelope.blobs[0].bytes = vec![0u8; 24];
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed { field: "blob_size" }
    );
    let (mut envelope, _) = capture_recurrent("kv-less-encode-2", false);
    envelope.blobs[2].bytes = Vec::new();
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed { field: "blob_size" }
    );
}

#[test]
fn a_section_position_that_differs_from_the_envelope_position_is_refused() {
    let (mut envelope, _) = capture_recurrent("position", false);
    envelope.recurrent.as_mut().unwrap().committed_tokens = 2;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::IncompatibleState {
            field: "recurrent_position"
        }
    );

    let (prefix, section, _) = forgeable("position-wire");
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
fn wire_dtype_rank_and_count_forgeries_are_refused_by_name() {
    let (prefix, section, tail) = forgeable("forge-fields");
    // First entry: the layer (4), the slot text (2 + 4 for `conv`), then the
    // dtype tag and the rank.
    let entry = first_entry(&section);
    let dtype_at = entry + 4 + 2 + "conv".len();
    let with_byte = |offset: usize, value: u8| {
        let mut altered = tail.clone();
        altered[offset] = value;
        forged_section_envelope(&prefix, &altered)
    };

    assert_eq!(
        decode_envelope(&with_byte(dtype_at, 2), &limits()),
        Err(InferenceStateError::Malformed {
            field: "recurrent_dtype"
        })
    );
    assert_eq!(
        decode_envelope(&with_byte(dtype_at + 1, 0), &limits()),
        Err(InferenceStateError::Malformed {
            field: "recurrent_shape"
        })
    );
    assert_eq!(
        decode_envelope(&with_byte(dtype_at + 1, 5), &limits()),
        Err(InferenceStateError::LimitExceeded {
            field: "recurrent_rank"
        })
    );

    let mut huge_slots = tail.clone();
    huge_slots[entry - 4..entry].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        decode_envelope(&forged_section_envelope(&prefix, &huge_slots), &limits()),
        Err(InferenceStateError::LimitExceeded {
            field: "recurrent_layers"
        })
    );
    let mut huge_list = tail.clone();
    huge_list[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        decode_envelope(&forged_section_envelope(&prefix, &huge_list), &limits()),
        Err(InferenceStateError::LimitExceeded {
            field: "kv_less_layers"
        })
    );
}

#[test]
fn encode_refuses_zero_oversized_and_overflowing_shapes_before_sizing_anything() {
    let (base, _) = capture_recurrent("shapes", false);
    let with_shape = |shape: Vec<u64>| {
        let mut envelope = base.clone();
        let section = envelope.recurrent.as_mut().unwrap();
        section.slots[0].spec.shape = shape;
        section.slots[0].bytes = Vec::new();
        section.slots[0].digest = recurrent_digest(&section.slots[0].spec, &[]);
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
    envelope.recurrent.as_mut().unwrap().slots[0].spec.dtype = ComputeDType::Float16;
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::IncompatibleState {
            field: "recurrent_dtype"
        }
    );

    let (mut empty, _) = capture_recurrent("empty", false);
    empty.recurrent = Some(RecurrentSection {
        committed_tokens: 3,
        kv_less_layers: vec![0],
        slots: Vec::new(),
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
    // `conv` is 48 bytes; the K/V blobs are 24 bytes each and still fit.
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
    let slot = &mut envelope.recurrent.as_mut().unwrap().slots[2];
    slot.bytes.truncate(12);
    slot.digest = recurrent_digest(&slot.spec, &slot.bytes);
    assert_eq!(
        refusal(encode_envelope(&envelope, &limits()).map(|_| ())),
        InferenceStateError::Malformed {
            field: "recurrent_blob"
        }
    );
}

#[test]
fn every_one_bit_change_in_the_recurrent_section_is_refused() {
    let (prefix, section, tail) = forgeable("bit-sweep");
    let template = record("restore-template");
    let consumed = BTreeSet::new();
    let mut refused = 0;
    // The envelope is re-sealed after every flip, so the outer checksum cannot
    // refuse any of them. Which check does refuse one is the section's own:
    // a flip in a payload is caught by the slot's digest (the last 16 bytes are
    // layer 2's `raw` payload, pinned below); a flip in a length, count, tag,
    // name or shape is caught by the field parser or by admission, before or
    // instead of the digest. The payload case is also in
    // `a_corrupted_recurrent_payload_is_refused_by_its_digest_even_when_resealed`.
    let raw_payload = tail.len() - 16;
    for byte in 0..tail.len() {
        for bit in 0..8 {
            let mut altered = tail.clone();
            altered[byte] ^= 1 << bit;
            let forged = forged_section_envelope(&prefix, &altered);
            let admitted = admit_state_with_recurrent(
                &forged,
                &limits(),
                &expectation(&template),
                &consumed,
                &expected(),
            );
            assert!(
                admitted.is_err(),
                "flipping bit {bit} of section byte {byte} was accepted"
            );
            if byte >= raw_payload {
                assert_eq!(
                    admitted,
                    Err(InferenceStateError::RecurrentDigestMismatch { layer: 2 }),
                    "a payload flip (bit {bit} of byte {byte}) is caught by the digest"
                );
            }
            refused += 1;
        }
    }
    assert_eq!(refused, section_bytes(&section).len() * 8);
}

#[test]
fn every_one_bit_change_and_every_truncation_of_the_envelope_is_refused_without_a_panic() {
    let (_, bytes) = capture_recurrent("hostile", false);
    // Not re-sealed: a flip anywhere in the body (the K/V and the recurrent
    // section alike) is caught by the outer checksum, which runs before any
    // field is parsed. Header and trailer flips are refused by the framing and
    // the checksum before that.
    let checksum_at = bytes.len() - 32;
    for byte in 0..bytes.len() {
        let mut altered = bytes.clone();
        altered[byte] ^= 0x10;
        assert!(decode_envelope(&altered, &limits()).is_err(), "byte {byte}");
        if (HEADER_BYTES..checksum_at).contains(&byte) {
            assert_eq!(
                decode_envelope(&altered, &limits()),
                Err(InferenceStateError::IntegrityMismatch),
                "body byte {byte} is caught by the outer checksum"
            );
        }
    }
    for length in 0..bytes.len() {
        assert!(
            decode_envelope(&bytes[..length], &limits()).is_err(),
            "length {length}"
        );
    }
    let mut extended = bytes.clone();
    extended.push(0);
    assert_eq!(
        decode_envelope(&extended, &limits()),
        Err(InferenceStateError::TrailingBytes)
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
            &expected(),
        )
        .expect("the matching recurrent state is admitted");

    assert_eq!(store.state(&restored), Some(&envelope));
    assert_eq!(store.reserved_bytes(), 208);
}

#[test]
fn an_import_with_a_missing_or_extra_recurrent_slot_is_refused_and_publishes_nothing() {
    let (_, bytes) = capture_recurrent("slot-set", true);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let target = session("slot-set");
    let refused_with = |store: &mut InferenceStateStore, wanted: &RecurrentExpectation| {
        refusal(store.import_with_recurrent(
            target.clone(),
            &bytes,
            &limits(),
            &expectation(&template),
            wanted,
        ))
    };
    let slots = InferenceStateError::IncompatibleState {
        field: "recurrent_layers",
    };

    let mut missing = expected();
    missing.slots.pop();
    assert_eq!(refused_with(&mut store, &missing), slots, "missing");
    let mut one_of_two = expected();
    one_of_two.slots.remove(1);
    assert_eq!(
        refused_with(&mut store, &one_of_two),
        slots,
        "one slot of a layer's two"
    );
    assert_eq!(
        refused_with(
            &mut store,
            &RecurrentExpectation {
                kv_less_layers: vec![0],
                slots: Vec::new()
            }
        ),
        slots,
        "no recurrent slots expected"
    );
    let mut extra = expected();
    extra.slots.push(target_of(2, "zeta", vec![1, 1]));
    assert_eq!(refused_with(&mut store, &extra), slots, "an extra slot");
    assert_eq!(
        refusal(store.import(target.clone(), &bytes, &limits(), &expectation(&template))),
        slots,
        "the host import without recurrent expectations"
    );

    assert_eq!(store.state(&target), None);
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0, "nothing is spent");
}

fn target_of(layer: u32, slot: &str, shape: Vec<u64>) -> RecurrentSlotTarget {
    target(layer, slot, shape)
}

#[test]
fn an_import_with_a_different_layer_slot_dtype_shape_or_kv_less_list_is_refused() {
    let (_, bytes) = capture_recurrent("fields", false);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let target = session("fields");
    let refused_with = |store: &mut InferenceStateStore, wanted: &RecurrentExpectation| {
        refusal(store.import_with_recurrent(
            target.clone(),
            &bytes,
            &limits(),
            &expectation(&template),
            wanted,
        ))
    };
    let layers = InferenceStateError::IncompatibleState {
        field: "recurrent_layers",
    };

    let mut moved = expected();
    moved.slots[2] = target_of(1, "raw", vec![2, 2]);
    assert_eq!(refused_with(&mut store, &moved), layers);
    let mut renamed = expected();
    renamed.slots[1] = target_of(0, "gamma", vec![3, 4]);
    assert_eq!(refused_with(&mut store, &renamed), layers);
    let mut dtype = expected();
    dtype.slots[2].spec.dtype = ComputeDType::Float16;
    assert_eq!(
        refused_with(&mut store, &dtype),
        InferenceStateError::IncompatibleState {
            field: "recurrent_dtype"
        }
    );
    let mut reshaped = expected();
    reshaped.slots[0].spec.shape = vec![3, 4];
    assert_eq!(
        refused_with(&mut store, &reshaped),
        InferenceStateError::IncompatibleState {
            field: "recurrent_shape"
        }
    );
    // The destination's configuration lists other layers as keeping no K/V.
    for list in [vec![], vec![0, 1], vec![1]] {
        let mut kv_less = expected();
        kv_less.kv_less_layers = list;
        assert_eq!(
            refused_with(&mut store, &kv_less),
            InferenceStateError::IncompatibleState {
                field: "kv_less_layers"
            }
        );
    }
    let mut unsorted = expected();
    unsorted.slots.swap(0, 2);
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
            &expected(),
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

    // K/V alone is 96 bytes: a limit above it and below the total still refuses.
    let mut tight = expectation(&template);
    tight.max_state_bytes = 207;
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("quota"),
            &bytes,
            &limits(),
            &tight,
            &expected(),
        )),
        InferenceStateError::QuotaExceeded {
            field: "state_bytes"
        }
    );

    let mut small_store = InferenceStateStore::new(207);
    assert_eq!(
        refusal(small_store.import_with_recurrent(
            session("budget"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected(),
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
    let mut wrong = expected();
    wrong.slots.pop();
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
            &expected(),
        )
        .expect("the right expectation admits the still-unspent envelope");
    assert_eq!(store.consumed_envelope_count(), 1);

    assert_eq!(
        refusal(store.import_with_recurrent(
            session("replay"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected(),
        )),
        InferenceStateError::Replayed
    );
}

#[test]
fn a_corrupted_recurrent_envelope_publishes_nothing_on_import() {
    let (prefix, section, tail) = forgeable("corrupt-import");
    // The first slot's payload follows its entry header: the layer (4), the
    // slot text (2 + 4), dtype and rank (2), two dimensions (16), the digest
    // (32) and the blob length (8).
    let payload = first_entry(&section) + 4 + 2 + "conv".len() + 2 + 16 + 32 + 8;
    let mut altered = tail.clone();
    altered[payload] ^= 0x01;
    let forged = forged_section_envelope(&prefix, &altered);
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("corrupt"),
            &forged,
            &limits(),
            &expectation(&template),
            &expected(),
        )),
        InferenceStateError::RecurrentDigestMismatch { layer: 0 }
    );
    assert_eq!(store.state(&session("corrupt")), None);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn a_kv_only_envelope_imports_with_no_recurrent_expectation_and_refuses_one() {
    let (_, bytes) = capture_kv_only("kv-import");
    let template = plain_record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("kv-expects"),
            &bytes,
            &limits(),
            &expectation(&template),
            &expected(),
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
            &RecurrentExpectation::default(),
        )
        .expect("K/V-only state imports as before");
    assert_eq!(store.reserved_bytes(), 96);
}

#[test]
fn a_kv_only_envelope_is_refused_by_a_destination_whose_model_keeps_layers_without_kv() {
    // The K/V-only state has full-size blobs for layer 0, which the
    // destination does not keep; the layouts differ, so it is refused.
    let (_, bytes) = capture_kv_only("kv-into-hybrid");
    let template = record("restore-template");
    let mut store = InferenceStateStore::new(1 << 20);
    let mut wanted = expected();
    wanted.slots.clear();
    assert_eq!(
        refusal(store.import_with_recurrent(
            session("kv-into-hybrid"),
            &bytes,
            &limits(),
            &expectation(&template),
            &wanted,
        )),
        InferenceStateError::IncompatibleState { field: "layout" }
    );
}

/// Everything a bound import can leave behind, measured so a refusal can show
/// it left none.
struct Residue {
    live_bytes: u64,
    allocations: usize,
    caches: usize,
    provider_tensors: usize,
}

fn residue(
    memory: &MemoryManager,
    kv: &KvCacheManager,
    provider: &ReferenceCpuExecutor,
) -> Residue {
    Residue {
        live_bytes: totals(memory),
        allocations: memory
            .allocations()
            .filter(|allocation| allocation.state == MemoryAllocationState::Active)
            .count(),
        caches: kv.caches().count(),
        provider_tensors: provider.stored_tensor_count(),
    }
}

impl Residue {
    fn assert_same_as(&self, other: &Residue, what: &str) {
        assert_eq!(self.live_bytes, other.live_bytes, "{what}: live bytes");
        assert_eq!(self.allocations, other.allocations, "{what}: allocations");
        assert_eq!(self.caches, other.caches, "{what}: caches");
        assert_eq!(
            self.provider_tensors, other.provider_tensors,
            "{what}: Provider tensors"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn bound_import(
    store: &mut InferenceStateStore,
    name: &str,
    bytes: &[u8],
    template: KvCache,
    wanted: &RecurrentExpectation,
    kv: &mut KvCacheManager,
    memory: &mut MemoryManager,
    provider: &dyn ProviderExecutionApi,
) -> Result<KvCacheId, InferenceStateError> {
    store.import_bound_with_recurrent(
        session(name),
        bytes,
        &limits(),
        &destination(),
        template,
        RestoreTarget {
            kv,
            memory,
            provider,
        },
        wanted,
    )
}

#[test]
fn the_bound_import_restores_every_slot_and_charges_each_byte_once() {
    let (envelope, bytes) = capture_recurrent("bound-ok", false);
    let side = ReferenceCpuExecutor::new();
    // K/V of layers 1 and 2 as `[capacity, row]` stores, plus the slots.
    let kv_bytes = record("sizing").layout.estimated_storage_bytes().unwrap();
    let state_bytes = 48 + 48 + 16;
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(kv_bytes + state_bytes + HEADROOM),
        ..MemoryManagerConfig::default()
    });
    let mut store = InferenceStateStore::new(1 << 20);
    let id = bound_import(
        &mut store,
        "bound-ok",
        &bytes,
        record("restore-template"),
        &expected(),
        &mut kv,
        &mut memory,
        &side,
    )
    .expect("a budget that holds the K/V and the slots admits the restore");

    assert_eq!(totals(&memory), kv_bytes + state_bytes);
    let restored = kv.cache(&id).unwrap();
    assert_eq!(
        restored.layer_resources.keys().copied().collect::<Vec<_>>(),
        [1, 2],
        "the layer without K/V has no store"
    );
    assert!(restored.pending_recurrent_resources.is_empty());
    let section = envelope.recurrent.as_ref().unwrap();
    for (target, state) in expected().slots.iter().zip(&section.slots) {
        let binding = &restored.recurrent_resources[&target.resource_id];
        assert_eq!(binding.shape, target.spec.shape);
        assert_eq!(binding.compatibility_key, target.compatibility_key);
        assert!(memory.is_live_allocation(binding.allocation));
        let tensor = side.read_tensor(&binding.resource).expect("the slot");
        let bits: Vec<u8> = tensor
            .data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(bits, state.bytes, "{} is bit-exact", target.resource_id);
    }
    assert_eq!(store.state(&session("bound-ok")), Some(&envelope));

    // Releasing the cache's resources returns every byte.
    let held: Vec<_> = restored
        .recurrent_resources
        .values()
        .map(|binding| binding.allocation)
        .chain(
            restored
                .layer_resources
                .values()
                .flat_map(|binding| [binding.k_allocation, binding.v_allocation]),
        )
        .collect();
    kv.release(&id).unwrap();
    kv.forget_released(&id).unwrap();
    for allocation in held {
        memory.release(allocation).unwrap();
    }
    assert_eq!(totals(&memory), 0);
}

#[test]
fn every_refusal_before_binding_leaves_the_memory_manager_and_the_provider_untouched() {
    let (envelope, good) = capture_recurrent("bound-refusals", true);
    let side = ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let before = residue(&memory, &kv, &side);

    let mut attempts: Vec<(&str, Vec<u8>, RecurrentExpectation)> = Vec::new();
    let mut missing = expected();
    missing.slots.pop();
    attempts.push(("a missing slot", good.clone(), missing));
    let mut reshaped = expected();
    reshaped.slots[1].spec.shape = vec![4, 3];
    attempts.push(("a wrong shape", good.clone(), reshaped));
    let mut dtype = expected();
    dtype.slots[0].spec.dtype = ComputeDType::Float16;
    attempts.push(("a wrong dtype", good.clone(), dtype));
    let mut renamed = expected();
    renamed.slots[0] = target(1, "conv", vec![4, 3]);
    attempts.push(("a slot of another layer", good.clone(), renamed));
    let mut kv_less = expected();
    kv_less.kv_less_layers = vec![1];
    attempts.push(("a different kv-less list", good.clone(), kv_less));
    let mut corrupt = good.clone();
    let middle = corrupt.len() - 40;
    corrupt[middle] ^= 0x01;
    attempts.push(("a corrupted section", corrupt, expected()));
    let mut digest = envelope.clone();
    digest.recurrent.as_mut().unwrap().slots[1].digest[3] ^= 0x01;
    assert!(matches!(
        encode_envelope(&digest, &limits()),
        Err(InferenceStateError::RecurrentDigestMismatch { layer: 0 })
    ));
    let mut tenant = envelope.clone();
    tenant.authorization.tenant = "tenant-b".into();
    attempts.push((
        "another tenant",
        encode_envelope(&tenant, &limits()).unwrap(),
        expected(),
    ));
    let mut expired = envelope.clone();
    expired.authorization.expires_at_millis = Some(0);
    let mut late = destination();
    late.now_millis = 10;
    let expired_bytes = encode_envelope(&expired, &limits()).unwrap();

    for (what, bytes, wanted) in &attempts {
        let result = bound_import(
            &mut store,
            "refused",
            bytes,
            record("restore-template"),
            wanted,
            &mut kv,
            &mut memory,
            &side,
        );
        assert!(result.is_err(), "{what} was accepted");
        residue(&memory, &kv, &side).assert_same_as(&before, what);
        assert_eq!(store.reserved_bytes(), 0, "{what}");
        assert_eq!(store.consumed_envelope_count(), 0, "{what}: envelope spent");
    }
    assert_eq!(
        refusal(store.import_bound_with_recurrent(
            session("refused"),
            &expired_bytes,
            &limits(),
            &late,
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
            &expected(),
        )),
        InferenceStateError::Expired
    );
    residue(&memory, &kv, &side).assert_same_as(&before, "an expired envelope");

    // A template whose layers without K/V differ from the expectation.
    let plain_template = plain_record("restore-template");
    assert_eq!(
        refusal(bound_import(
            &mut store,
            "refused",
            &good,
            plain_template,
            &expected(),
            &mut kv,
            &mut memory,
            &side,
        )),
        InferenceStateError::IncompatibleState {
            field: "kv_less_layers"
        }
    );
    residue(&memory, &kv, &side).assert_same_as(&before, "a template of another model");

    // The envelope was never spent: the right expectation still restores it.
    bound_import(
        &mut store,
        "refused",
        &good,
        record("restore-template"),
        &expected(),
        &mut kv,
        &mut memory,
        &side,
    )
    .expect("the unspent envelope restores");
}

#[test]
fn a_failure_half_way_through_the_slots_releases_everything_and_binds_nothing() {
    let (_, bytes) = capture_recurrent("half-way", true);
    // Copies run K1, V1, K2, V2, then `conv`, `delta`, `raw`: the sixth fails,
    // after the K/V and the first slot were admitted.
    let failing = CopyFailingProvider::failing_on(6);
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let before = residue(&memory, &kv, &failing.inner);

    assert_eq!(
        refusal(bound_import(
            &mut store,
            "half-way",
            &bytes,
            record("restore-template"),
            &expected(),
            &mut kv,
            &mut memory,
            &failing,
        )),
        InferenceStateError::Binding {
            field: "recurrent_state"
        }
    );
    assert_eq!(failing.copies.load(Ordering::SeqCst), 6);
    residue(&memory, &kv, &failing.inner).assert_same_as(&before, "after the failed import");
    assert!(
        memory
            .allocations()
            .all(|allocation| allocation.state != MemoryAllocationState::Active)
    );
    assert!(store.state(&session("half-way")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);

    // The same envelope restores afterwards, on the same destination.
    let healthy = ReferenceCpuExecutor::new();
    bound_import(
        &mut store,
        "half-way",
        &bytes,
        record("restore-template"),
        &expected(),
        &mut kv,
        &mut memory,
        &healthy,
    )
    .expect("the envelope was not spent by the failed attempt");
    assert_eq!(store.consumed_envelope_count(), 1);
}

#[test]
fn a_memory_quota_that_holds_the_kv_but_not_the_slots_releases_everything() {
    let (_, bytes) = capture_recurrent("slot-quota", true);
    let side = ReferenceCpuExecutor::new();
    let kv_bytes = record("sizing").layout.estimated_storage_bytes().unwrap();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(kv_bytes + 47),
        ..MemoryManagerConfig::default()
    });
    let mut store = InferenceStateStore::new(1 << 20);
    let before = residue(&memory, &kv, &side);
    assert_eq!(
        refusal(bound_import(
            &mut store,
            "slot-quota",
            &bytes,
            record("restore-template"),
            &expected(),
            &mut kv,
            &mut memory,
            &side,
        )),
        InferenceStateError::QuotaExceeded { field: "memory" }
    );
    residue(&memory, &kv, &side).assert_same_as(&before, "after the quota refusal");
    assert_eq!(store.consumed_envelope_count(), 0);
}

#[test]
fn the_bound_import_refuses_recurrent_state_and_binds_nothing() {
    let (_, bytes) = capture_recurrent("bound", false);
    let target = ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let before = residue(&memory, &kv, &target);
    // A destination that declares no recurrent state, whether or not its
    // template has layers without K/V.
    for template in [record("restore-template"), plain_record("restore-template")] {
        let result: Result<KvCacheId, InferenceStateError> = store.import_bound(
            session("bound"),
            &bytes,
            &limits(),
            &destination(),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        );
        assert!(matches!(
            refusal(result),
            InferenceStateError::IncompatibleState { .. }
        ));
        residue(&memory, &kv, &target).assert_same_as(&before, "a destination with none");
    }
    assert_eq!(store.state(&session("bound")), None);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn the_fixture_has_the_slots_and_layers_the_expectation_describes() {
    let source = ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    assert_eq!(cache.recurrent_resources.len(), 3);
    assert_eq!(cache.recurrent_resources["rec.0.conv"].shape, vec![4, 3]);
    assert_eq!(cache.recurrent_resources["rec.0.delta"].shape, vec![3, 4]);
    assert_eq!(cache.recurrent_resources["rec.2.raw"].shape, vec![2, 2]);
    assert_eq!(cache.layout.current_token_length, 3);
    assert_eq!(
        cache.layer_resources.keys().copied().collect::<Vec<_>>(),
        [1, 2]
    );
    let blob_kinds: Vec<_> = capture_recurrent("kinds", false)
        .0
        .blobs
        .iter()
        .map(|blob| (blob.layer, blob.kind))
        .collect();
    assert_eq!(
        blob_kinds,
        [
            (0, StateBlobKind::Key),
            (0, StateBlobKind::Value),
            (1, StateBlobKind::Key),
            (1, StateBlobKind::Value),
            (2, StateBlobKind::Key),
            (2, StateBlobKind::Value)
        ]
    );
    // Admission compares what the envelope carries with what the destination
    // expects. Nothing carried and nothing expected is admitted; the fixture's
    // three expected slots are not satisfied by an envelope without a section;
    // and an expectation that is not strictly ascending is refused before any
    // comparison.
    let (envelope, _) = capture_recurrent("admission", false);
    assert_eq!(
        admit_recurrent(None, &RecurrentExpectation::default()),
        Ok(())
    );
    assert_eq!(
        admit_recurrent(None, &expected()),
        Err(InferenceStateError::IncompatibleState {
            field: "recurrent_layers"
        })
    );
    assert_eq!(
        admit_recurrent(envelope.recurrent.as_ref(), &expected()),
        Ok(())
    );
    let mut unordered = expected();
    unordered.slots.swap(0, 2);
    assert_eq!(
        admit_recurrent(envelope.recurrent.as_ref(), &unordered),
        Err(InferenceStateError::Malformed {
            field: "expected_recurrent_layers"
        })
    );
}

/// The restored slots of a bound import, captured again from the destination's
/// Provider. Compared with the envelope's section, this is the round trip: a
/// restore that changes any slot's bytes or order changes this capture.
fn recaptured_slots(
    side: &ReferenceCpuExecutor,
    kv: &KvCacheManager,
    id: &KvCacheId,
) -> RecurrentSection {
    let restored = kv.cache(id).expect("the restored cache");
    capture_recurrent_section(side, restored, &expected(), 3).expect("the restored state captures")
}

#[test]
fn a_restore_that_leaves_a_slot_zeroed_differs_from_the_captured_state() {
    let (envelope, bytes) = capture_recurrent("zeroed-restore", false);
    let captured = envelope.recurrent.as_ref().expect("a section");
    let side = ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let id = bound_import(
        &mut store,
        "zeroed-restore",
        &bytes,
        record("restore-template"),
        &expected(),
        &mut kv,
        &mut memory,
        &side,
    )
    .expect("the hybrid state restores");

    // The captured state is not zeros, so a restore that leaves zeros differs.
    for state in &captured.slots {
        assert!(
            state.bytes.iter().any(|byte| *byte != 0),
            "{} was captured as zeros",
            state.spec.slot
        );
    }
    let restored = recaptured_slots(&side, &kv, &id);
    for (want, got) in captured.slots.iter().zip(&restored.slots) {
        assert!(
            got.bytes.iter().any(|byte| *byte != 0),
            "{} was restored as zeros",
            want.spec.slot
        );
    }
    assert_eq!(
        restored.slots, captured.slots,
        "the restored state is the captured state"
    );
}

#[test]
fn slots_exchanged_on_restore_are_caught_by_the_per_slot_round_trip_comparison() {
    let (envelope, bytes) = capture_recurrent("exchanged-restore", false);
    let captured = envelope.recurrent.as_ref().expect("a section");
    // `conv` and `delta` are the same size, so an exchange of their payloads
    // restores without any size error. Their captured values differ, so the
    // comparison below can tell the exchange apart.
    assert_ne!(
        captured.slots[0].bytes, captured.slots[1].bytes,
        "conv and delta differ, so an exchange of them is visible"
    );
    let side = ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let id = bound_import(
        &mut store,
        "exchanged-restore",
        &bytes,
        record("restore-template"),
        &expected(),
        &mut kv,
        &mut memory,
        &side,
    )
    .expect("the hybrid state restores");

    let restored = recaptured_slots(&side, &kv, &id);
    assert_eq!(restored.slots.len(), captured.slots.len());
    for (index, (want, got)) in captured.slots.iter().zip(&restored.slots).enumerate() {
        assert_eq!(got.spec, want.spec, "slot {index} keeps its geometry");
        assert_eq!(
            got.bytes, want.bytes,
            "slot {index} ({}) holds its own captured state",
            want.spec.slot
        );
    }
}

fn hybrid_runtime() -> crate::Runtime {
    let mut runtime = crate::Runtime::builder()
        .register_provider(std::sync::Arc::new(
            crate::reference_cpu::ReferenceCpuProvider::new(),
        ))
        .build()
        .unwrap();
    runtime.enable_inference_state_transfer(1 << 20).unwrap();
    runtime
}

fn runtime_provider(runtime: &crate::Runtime) -> std::sync::Arc<dyn ProviderExecutionApi> {
    runtime
        .providers()
        .provider(crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME)
        .and_then(|provider| provider.execution_api())
        .unwrap()
}

/// A session of `runtime` holding the committed hybrid cache.
fn hybrid_session(runtime: &mut crate::Runtime) -> InferenceSessionId {
    let session = runtime
        .create_inference_session(crate::tests::session_creation_request())
        .unwrap();
    let provider = runtime_provider(runtime);
    let mut cache = source_cache(provider.as_ref());
    cache.session = Some(session.clone());
    cache.residency.provider = Some(crate::ProviderBinding::new(
        crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME,
    ));
    let id = runtime.kv_caches_mut().create(cache).unwrap();
    runtime.kv_caches_mut().cache_mut(&id).unwrap().lifecycle = KvCacheLifecycleState::Ready;
    runtime
        .inference_session_mut(&session)
        .unwrap()
        .resources
        .kv_cache = Some(id);
    session
}

#[test]
fn a_hybrid_session_is_exported_and_restored_through_the_runtime_with_nothing_left_on_refusal() {
    let mut source = hybrid_runtime();
    let session = hybrid_session(&mut source);
    let bytes = source
        .export_session_state_with_recurrent(
            &session,
            &rng(),
            authorization("runtime-hybrid", true),
            &limits(),
            None,
            &expected(),
        )
        .expect("the hybrid session exports");
    // The K/V-only export of the same session names no recurrent state.
    assert!(
        source
            .export_session_state(
                &session,
                &rng(),
                authorization("runtime-kv-only", false),
                &limits(),
                None,
            )
            .is_err()
    );

    let mut target = hybrid_runtime();
    let import = |target: &mut crate::Runtime, bytes: &[u8], wanted: &RecurrentExpectation| {
        target.import_session_state_with_recurrent(
            crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME,
            crate::tests::session_creation_request(),
            bytes,
            &limits(),
            &destination(),
            record("runtime-template"),
            None,
            wanted,
        )
    };
    let mut missing = expected();
    missing.slots.pop();
    assert!(import(&mut target, &bytes, &missing).is_err());
    // The plain import has no recurrent expectation: it refuses a hybrid state.
    assert!(
        target
            .import_session_state(
                crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME,
                crate::tests::session_creation_request(),
                &bytes,
                &limits(),
                &destination(),
                record("runtime-template"),
                None,
            )
            .is_err()
    );
    assert_eq!(target.sessions().count(), 0);
    assert_eq!(target.kv_caches().caches().count(), 0);
    assert_eq!(totals(target.memory()), 0);

    let (restored, cache) = import(&mut target, &bytes, &expected())
        .expect("the single-use envelope was not spent by the refusals");
    assert_eq!(target.sessions().count(), 1);
    let cache = target.kv_caches().cache(&cache).unwrap();
    assert_eq!(cache.recurrent_resources.len(), 3);
    assert!(target.inference_session(&restored).is_ok());
    assert_eq!(totals(target.memory()), 256 + 112);
}
