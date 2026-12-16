use super::*;
use crate::KvCacheLayoutMetadata;
use crate::tensor::HostTensor;
use crate::{
    GenerationModelReference, KvCacheCompatibility, KvCacheId, KvCacheScope,
    KvLayerResourceBinding, MemoryAllocationId, ModelArtifactId, ModelArtifactKind, ModelDigest,
    ModelName, ModelRevision, RecurrentStateResourceBinding, TokenizerId,
};
use magnetar_provider_api::provider_api::ProviderExecutionApi;

const DIGEST_A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const DIGEST_B: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn identity() -> StateIdentity {
    StateIdentity {
        model_digest: DIGEST_A.into(),
        model_revision: "rev-1".into(),
        tokenizer_id: "tok-1".into(),
        component_id: "component-1".into(),
        adapter_digest: None,
    }
}

fn layout() -> StateLayout {
    StateLayout {
        dtype: ComputeDType::Float32,
        layer_count: 2,
        row_elements: 2,
    }
}

fn position() -> StatePosition {
    StatePosition {
        committed_tokens: 3,
        position_start: 10,
        position_end_exclusive: 13,
    }
}

fn authorization(envelope_id: &str) -> StateAuthorization {
    StateAuthorization {
        tenant: "tenant-a".into(),
        source_node: "node-a".into(),
        destination_nodes: BTreeSet::from(["node-b".to_string()]),
        envelope_id: envelope_id.into(),
        single_use: true,
        expires_at_millis: None,
    }
}

/// Four blobs of 3 tokens x 2 elements x 4 bytes = 24 bytes each.
fn blobs() -> Vec<StateBlob> {
    let mut out = Vec::new();
    for layer in 0..2u32 {
        for kind in [StateBlobKind::Key, StateBlobKind::Value] {
            let fill = (layer * 2 + u32::from(kind == StateBlobKind::Value)) as u8 + 1;
            out.push(StateBlob {
                layer,
                kind,
                bytes: vec![fill; 24],
            });
        }
    }
    out
}

fn envelope_with(envelope_id: &str) -> InferenceStateEnvelope {
    InferenceStateEnvelope {
        schema: KV_DENSE_F32_SCHEMA.into(),
        identity: identity(),
        layout: layout(),
        position: position(),
        rng_state: vec![9, 8, 7, 6, 5, 4, 3, 2],
        authorization: authorization(envelope_id),
        blobs: blobs(),
    }
}

fn envelope() -> InferenceStateEnvelope {
    envelope_with("env-1")
}

fn limits() -> StateCodecLimits {
    StateCodecLimits::default()
}

fn expectation(now_millis: u64) -> ImportExpectation {
    ImportExpectation {
        identity: identity(),
        layout: layout(),
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
    }
}

fn session(name: &str) -> InferenceSessionId {
    InferenceSessionId::new(name).unwrap()
}

/// Wraps an arbitrary body in a valid header and checksum, so tests can reach
/// the field parser with crafted contents.
fn reseal(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&STATE_ENVELOPE_MAGIC);
    out.extend_from_slice(&STATE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
    let digest = checksum(&out);
    out.extend_from_slice(&digest);
    out
}

fn body_of(bytes: &[u8]) -> Vec<u8> {
    bytes[HEADER_BYTES..bytes.len() - CHECKSUM_BYTES].to_vec()
}

fn encoded() -> Vec<u8> {
    encode_envelope(&envelope(), &limits()).unwrap()
}

#[test]
fn round_trip_preserves_every_field() {
    let bytes = encoded();
    assert_eq!(decode_envelope(&bytes, &limits()).unwrap(), envelope());
}

#[test]
fn encoding_is_deterministic_and_pins_the_profile_header() {
    let first = encoded();
    assert_eq!(first, encoded());
    assert_eq!(&first[..8], &STATE_ENVELOPE_MAGIC);
    assert_eq!(
        u16::from_le_bytes([first[8], first[9]]),
        STATE_FORMAT_VERSION
    );
}

#[test]
fn every_proper_prefix_is_rejected() {
    let bytes = encoded();
    for cut in 0..bytes.len() {
        assert!(
            decode_envelope(&bytes[..cut], &limits()).is_err(),
            "prefix of {cut} bytes must not decode"
        );
    }
}

#[test]
fn trailing_bytes_are_rejected() {
    let mut bytes = encoded();
    bytes.push(0);
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::TrailingBytes)
    );
}

#[test]
fn bad_magic_is_rejected() {
    let mut bytes = encoded();
    bytes[0] ^= 0xff;
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::BadMagic)
    );
}

#[test]
fn unsupported_format_versions_are_rejected_even_with_a_valid_checksum() {
    for found in [0u16, 2, 0xffff] {
        let mut body_bytes = encoded();
        body_bytes[8..10].copy_from_slice(&found.to_le_bytes());
        let split = body_bytes.len() - CHECKSUM_BYTES;
        let digest = checksum(&body_bytes[..split]);
        body_bytes[split..].copy_from_slice(&digest);
        assert_eq!(
            decode_envelope(&body_bytes, &limits()),
            Err(InferenceStateError::UnsupportedFormatVersion { found }),
            "version {found}"
        );
    }
}

#[test]
fn nonzero_reserved_header_bits_are_rejected() {
    let mut bytes = encoded();
    bytes[10] = 1;
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::NonZeroReserved)
    );
}

#[test]
fn any_corrupted_body_byte_fails_the_checksum() {
    let bytes = encoded();
    for index in HEADER_BYTES..bytes.len() - CHECKSUM_BYTES {
        let mut corrupted = bytes.clone();
        corrupted[index] ^= 0x01;
        assert_eq!(
            decode_envelope(&corrupted, &limits()),
            Err(InferenceStateError::IntegrityMismatch),
            "flipped body byte {index}"
        );
    }
}

#[test]
fn corrupted_checksum_is_rejected() {
    let mut bytes = encoded();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x80;
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::IntegrityMismatch)
    );
}

#[test]
fn oversized_input_is_refused_before_parsing() {
    let bytes = encoded();
    let small = StateCodecLimits {
        max_envelope_bytes: (bytes.len() - 1) as u64,
        ..limits()
    };
    assert_eq!(
        decode_envelope(&bytes, &small),
        Err(InferenceStateError::LimitExceeded { field: "envelope" })
    );
}

#[test]
fn forged_body_length_beyond_the_input_is_truncation_not_allocation() {
    let mut bytes = encoded();
    bytes[12..20].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::LimitExceeded { field: "body" })
    );
    let mut bytes = encoded();
    bytes[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        decode_envelope(&bytes, &limits()),
        Err(InferenceStateError::LimitExceeded { field: "body" })
    );
}

#[test]
fn text_field_longer_than_its_limit_is_refused_with_a_valid_checksum() {
    let mut body = vec![0xff, 0xff];
    body.extend_from_slice(&[b'a'; 16]);
    assert_eq!(
        decode_envelope(&reseal(&body), &limits()),
        Err(InferenceStateError::LimitExceeded { field: "schema" })
    );
}

#[test]
fn text_field_shorter_than_its_declared_length_is_malformed() {
    let body = vec![10, 0, b'a', b'b'];
    assert_eq!(
        decode_envelope(&reseal(&body), &limits()),
        Err(InferenceStateError::Malformed { field: "schema" })
    );
}

#[test]
fn trailing_data_inside_a_valid_checksum_is_malformed() {
    let mut body = body_of(&encoded());
    body.push(0);
    assert_eq!(
        decode_envelope(&reseal(&body), &limits()),
        Err(InferenceStateError::Malformed { field: "body" })
    );
}

#[test]
fn encode_refuses_what_decode_would_refuse() {
    let mut bad = envelope();
    bad.position.position_end_exclusive = 99;
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed { field: "position" })
    );

    let mut bad = envelope();
    bad.blobs[1].bytes.pop();
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed { field: "blob_size" })
    );

    let mut bad = envelope();
    bad.blobs.pop();
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed { field: "blobs" })
    );

    let mut bad = envelope();
    bad.schema = "kv-dense-f32/2".into();
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::IncompatibleState { field: "schema" })
    );

    let mut bad = envelope();
    bad.identity.model_digest = "sha256:ABC".into();
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed {
            field: "model_digest"
        })
    );

    let mut bad = envelope();
    bad.authorization.destination_nodes.clear();
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed {
            field: "destination_nodes"
        })
    );
}

#[test]
fn blob_and_layer_limits_apply_on_encode() {
    let small_blobs = StateCodecLimits {
        max_blobs: 2,
        ..limits()
    };
    assert_eq!(
        encode_envelope(&envelope(), &small_blobs),
        Err(InferenceStateError::LimitExceeded { field: "blobs" })
    );
    let small_tokens = StateCodecLimits {
        max_committed_tokens: 2,
        ..limits()
    };
    assert_eq!(
        encode_envelope(&envelope(), &small_tokens),
        Err(InferenceStateError::LimitExceeded {
            field: "committed_tokens"
        })
    );
}

#[test]
fn empty_committed_state_round_trips() {
    let mut empty = envelope();
    empty.position = StatePosition {
        committed_tokens: 0,
        position_start: 0,
        position_end_exclusive: 0,
    };
    empty.blobs = blobs()
        .into_iter()
        .map(|blob| StateBlob {
            bytes: Vec::new(),
            ..blob
        })
        .collect();
    let bytes = encode_envelope(&empty, &limits()).unwrap();
    assert_eq!(decode_envelope(&bytes, &limits()).unwrap(), empty);
}

#[test]
fn compatible_envelope_is_admitted() {
    let admitted =
        admit_state(&encoded(), &limits(), &expectation(1000), &BTreeSet::new()).unwrap();
    assert_eq!(admitted, envelope());
}

#[test]
fn authorization_is_checked_for_tenant_source_destination_and_expiry() {
    let bytes = encoded();
    let consumed = BTreeSet::new();

    let mut wrong_tenant = expectation(1000);
    wrong_tenant.tenant = "tenant-b".into();
    assert_eq!(
        admit_state(&bytes, &limits(), &wrong_tenant, &consumed),
        Err(InferenceStateError::Unauthorized {
            reason: "tenant mismatch"
        })
    );

    let mut untrusted = expectation(1000);
    untrusted.trusted_sources = BTreeSet::from(["node-z".to_string()]);
    assert_eq!(
        admit_state(&bytes, &limits(), &untrusted, &consumed),
        Err(InferenceStateError::Unauthorized {
            reason: "untrusted source"
        })
    );

    let mut other_node = expectation(1000);
    other_node.local_node = "node-c".into();
    assert_eq!(
        admit_state(&bytes, &limits(), &other_node, &consumed),
        Err(InferenceStateError::Unauthorized {
            reason: "destination not authorized"
        })
    );

    let mut expiring = envelope();
    expiring.authorization.expires_at_millis = Some(500);
    let expired = encode_envelope(&expiring, &limits()).unwrap();
    assert_eq!(
        admit_state(&expired, &limits(), &expectation(1000), &consumed),
        Err(InferenceStateError::Expired)
    );
    assert!(admit_state(&expired, &limits(), &expectation(500), &consumed).is_ok());
}

#[test]
fn identity_and_layout_mismatches_name_the_field_only() {
    let bytes = encoded();
    let consumed = BTreeSet::new();

    let mut model = expectation(1000);
    model.identity.model_digest = DIGEST_B.into();
    let error = admit_state(&bytes, &limits(), &model, &consumed).unwrap_err();
    assert_eq!(
        error,
        InferenceStateError::IncompatibleState {
            field: "model_digest"
        }
    );
    assert!(!error.to_string().contains(DIGEST_B));
    assert!(!error.to_string().contains("sha256"));

    let mut adapter = expectation(1000);
    adapter.identity.adapter_digest = Some(DIGEST_B.into());
    assert_eq!(
        admit_state(&bytes, &limits(), &adapter, &consumed),
        Err(InferenceStateError::IncompatibleState {
            field: "adapter_digest"
        })
    );

    let mut tokenizer = expectation(1000);
    tokenizer.identity.tokenizer_id = "tok-2".into();
    assert_eq!(
        admit_state(&bytes, &limits(), &tokenizer, &consumed),
        Err(InferenceStateError::IncompatibleState {
            field: "tokenizer_id"
        })
    );

    let mut shape = expectation(1000);
    shape.layout.row_elements = 4;
    assert_eq!(
        admit_state(&bytes, &limits(), &shape, &consumed),
        Err(InferenceStateError::IncompatibleState { field: "layout" })
    );
}

#[test]
fn destination_quotas_are_enforced_before_admission() {
    let bytes = encoded();
    let consumed = BTreeSet::new();

    let mut tokens = expectation(1000);
    tokens.max_committed_tokens = 2;
    assert_eq!(
        admit_state(&bytes, &limits(), &tokens, &consumed),
        Err(InferenceStateError::QuotaExceeded {
            field: "committed_tokens"
        })
    );

    let mut bytes_quota = expectation(1000);
    bytes_quota.max_state_bytes = 95;
    assert_eq!(
        admit_state(&bytes, &limits(), &bytes_quota, &consumed),
        Err(InferenceStateError::QuotaExceeded {
            field: "state_bytes"
        })
    );
}

#[test]
fn store_publishes_only_after_every_check_passes() {
    let mut store = InferenceStateStore::new(1 << 20);
    let bytes = encoded();
    store
        .import(session("s-1"), &bytes, &limits(), &expectation(1000))
        .unwrap();
    assert_eq!(store.state(&session("s-1")), Some(&envelope()));
    assert_eq!(store.reserved_bytes(), 96);
    assert_eq!(store.consumed_envelope_count(), 1);
}

#[test]
fn failed_import_publishes_nothing_and_reserves_nothing() {
    let mut store = InferenceStateStore::new(1 << 20);
    let mut corrupted = encoded();
    corrupted[HEADER_BYTES + 3] ^= 0x10;
    assert_eq!(
        store.import(session("s-1"), &corrupted, &limits(), &expectation(1000)),
        Err(InferenceStateError::IntegrityMismatch)
    );
    assert!(store.state(&session("s-1")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);

    let mut wrong = expectation(1000);
    wrong.tenant = "tenant-b".into();
    assert!(
        store
            .import(session("s-1"), &encoded(), &limits(), &wrong)
            .is_err()
    );
    assert!(store.state(&session("s-1")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn replayed_single_use_envelope_is_rejected_without_publication() {
    let mut store = InferenceStateStore::new(1 << 20);
    let bytes = encoded();
    store
        .import(session("s-1"), &bytes, &limits(), &expectation(1000))
        .unwrap();
    assert_eq!(
        store.import(session("s-2"), &bytes, &limits(), &expectation(1000)),
        Err(InferenceStateError::Replayed)
    );
    assert!(store.state(&session("s-2")).is_none());
    assert_eq!(store.reserved_bytes(), 96);
}

#[test]
fn session_already_holding_state_is_not_overwritten() {
    let mut store = InferenceStateStore::new(1 << 20);
    store
        .import(session("s-1"), &encoded(), &limits(), &expectation(1000))
        .unwrap();
    let other = encode_envelope(&envelope_with("env-2"), &limits()).unwrap();
    assert_eq!(
        store.import(session("s-1"), &other, &limits(), &expectation(1000)),
        Err(InferenceStateError::SessionAlreadyPresent)
    );
    assert_eq!(store.consumed_envelope_count(), 1);
}

#[test]
fn store_budget_refuses_before_publication() {
    let mut store = InferenceStateStore::new(95);
    assert_eq!(
        store.import(session("s-1"), &encoded(), &limits(), &expectation(1000)),
        Err(InferenceStateError::QuotaExceeded {
            field: "store_budget"
        })
    );
    assert!(store.state(&session("s-1")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
}

#[test]
fn release_returns_bytes_to_the_budget() {
    let mut store = InferenceStateStore::new(1 << 20);
    store
        .import(session("s-1"), &encoded(), &limits(), &expectation(1000))
        .unwrap();
    assert!(store.release(&session("s-1")));
    assert_eq!(store.reserved_bytes(), 0);
    assert!(!store.release(&session("s-1")));
}

#[test]
fn local_snapshot_may_be_restored_more_than_once() {
    let mut local = envelope();
    local.authorization.single_use = false;
    let bytes = encode_envelope(&local, &limits()).unwrap();
    let mut store = InferenceStateStore::new(1 << 20);
    store
        .import(session("s-1"), &bytes, &limits(), &expectation(1000))
        .unwrap();
    store
        .import(session("s-2"), &bytes, &limits(), &expectation(1000))
        .unwrap();
    assert_eq!(store.consumed_envelope_count(), 0);
    assert_eq!(store.reserved_bytes(), 192);
}

fn kv_cache(provider: &dyn ProviderExecutionApi, fill: f32) -> KvCache {
    kv_cache_with_capacity(provider, fill, 3)
}

/// A cache whose stores are `[capacity, 2]` with 3 committed rows. Rows past
/// the committed count hold sentinel values that must never be exported.
fn kv_cache_with_capacity(
    provider: &dyn ProviderExecutionApi,
    fill: f32,
    capacity: u64,
) -> KvCache {
    let model = GenerationModelReference::ModelArtifact(ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("state-model").unwrap(),
        ModelRevision::new("rev-1").unwrap(),
        ModelDigest::parse(DIGEST_A).unwrap(),
    ));
    let mut compatibility = KvCacheCompatibility::new(model, TokenizerId::new("tok-1").unwrap());
    compatibility.model_architecture = Some("component-1".into());
    let mut layout = KvCacheLayoutMetadata::contiguous(2, 1, 2, 8, ComputeDType::Float32);
    layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    layout.current_token_length = 3;
    layout.position_start = 0;
    layout.position_end_exclusive = 3;
    let mut cache = KvCache::new(
        KvCacheId::new("kv-state-1").unwrap(),
        KvCacheScope::Session,
        compatibility,
        layout,
    );
    cache.lifecycle = KvCacheLifecycleState::Ready;
    for layer in 0..2u32 {
        let k = TensorResourceId::new(format!("k-{layer}"));
        let v = TensorResourceId::new(format!("v-{layer}"));
        let base = fill + layer as f32 * 100.0;
        let k_data: Vec<f32> = (0..6).map(|i| base + i as f32).collect();
        let v_data: Vec<f32> = (0..6).map(|i| -(base + i as f32)).collect();
        let spare = (capacity.saturating_sub(3) * 2) as usize;
        let kept = (capacity.min(3) * 2) as usize;
        let mut k_store = k_data[..kept].to_vec();
        k_store.extend(std::iter::repeat_n(999.0, spare));
        let mut v_store = v_data[..kept].to_vec();
        v_store.extend(std::iter::repeat_n(-999.0, spare));
        provider
            .write_tensor(
                k.clone(),
                HostTensor::new(vec![capacity, 2], k_store).unwrap(),
            )
            .unwrap();
        provider
            .write_tensor(
                v.clone(),
                HostTensor::new(vec![capacity, 2], v_store).unwrap(),
            )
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
    cache
}

fn capture_authorization() -> StateAuthorization {
    StateAuthorization {
        single_use: false,
        ..authorization("snap-1")
    }
}

#[test]
fn capture_from_reference_cpu_reads_committed_kv_into_a_portable_envelope() {
    let provider = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = kv_cache(&provider, 1.0);
    let rng = SamplingRngState::inspectable(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let captured =
        capture_kv_state(&provider, &cache, &rng, capture_authorization(), &limits()).unwrap();

    assert_eq!(
        captured.position,
        StatePosition {
            committed_tokens: 3,
            position_start: 0,
            position_end_exclusive: 3,
        }
    );
    assert_eq!(captured.layout, layout());
    assert_eq!(captured.rng_state, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(captured.blobs.len(), 4);
    let k0: Vec<u8> = (0..6)
        .flat_map(|i| (1.0f32 + i as f32).to_le_bytes())
        .collect();
    assert_eq!(captured.blobs[0].bytes, k0);
    let v1: Vec<u8> = (0..6)
        .flat_map(|i| (-(101.0f32 + i as f32)).to_le_bytes())
        .collect();
    assert_eq!(captured.blobs[3].bytes, v1);

    let bytes = encode_envelope(&captured, &limits()).unwrap();
    assert_eq!(decode_envelope(&bytes, &limits()).unwrap(), captured);
}

#[test]
fn capture_exports_only_the_committed_prefix_of_a_store_with_spare_capacity() {
    let provider = crate::reference_cpu::ReferenceCpuExecutor::new();
    // Capacity 5 with 3 committed rows: the first-native in-place layout.
    let cache = kv_cache_with_capacity(&provider, 1.0, 5);
    let rng = SamplingRngState::inspectable(vec![1; 8]);
    let captured = capture_kv_state(&provider, &cache, &rng, capture_authorization(), &limits())
        .expect("spare capacity beyond the committed rows is valid");

    assert_eq!(captured.position.committed_tokens, 3);
    assert_eq!(captured.blobs.len(), 4);
    let k0: Vec<u8> = (0..6)
        .flat_map(|i| (1.0f32 + i as f32).to_le_bytes())
        .collect();
    assert_eq!(captured.blobs[0].bytes, k0);
    let v1: Vec<u8> = (0..6)
        .flat_map(|i| (-(101.0f32 + i as f32)).to_le_bytes())
        .collect();
    assert_eq!(captured.blobs[3].bytes, v1);
    assert!(captured.blobs.iter().all(|blob| blob.bytes.len() == 6 * 4));

    // Capacity below the committed rows is still refused.
    let short = kv_cache_with_capacity(&provider, 1.0, 2);
    assert!(matches!(
        capture_kv_state(&provider, &short, &rng, capture_authorization(), &limits(),),
        Err(InferenceStateError::InvalidTensorShape { layer: 0 })
    ));
}

#[test]
fn capture_refuses_states_it_cannot_describe_faithfully() {
    let provider = crate::reference_cpu::ReferenceCpuExecutor::new();
    let rng = SamplingRngState::inspectable(vec![1; 8]);
    let capture = |cache: &KvCache, rng: &SamplingRngState| {
        capture_kv_state(&provider, cache, rng, capture_authorization(), &limits())
    };

    let cache = kv_cache(&provider, 1.0);
    assert_eq!(
        capture(&cache, &SamplingRngState::opaque(vec![1; 8])),
        Err(InferenceStateError::CaptureUnsupported {
            reason: "RNG state is opaque"
        })
    );

    let mut uncommitted = kv_cache(&provider, 1.0);
    uncommitted.lifecycle = KvCacheLifecycleState::Prefilling;
    assert!(matches!(
        capture(&uncommitted, &rng),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));

    let mut pending = kv_cache(&provider, 1.0);
    pending.pending_recurrent_resources.insert(
        "rec".into(),
        RecurrentStateResourceBinding {
            resource: TensorResourceId::new("r"),
            allocation: MemoryAllocationId::new(99),
            shape: vec![1],
            compatibility_key: "k".into(),
        },
    );
    assert!(matches!(
        capture(&pending, &rng),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));

    let mut missing_binding = kv_cache(&provider, 1.0);
    missing_binding.layer_resources.remove(&1);
    assert!(matches!(
        capture(&missing_binding, &rng),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));

    let mut wrong_dtype = kv_cache(&provider, 1.0);
    wrong_dtype.layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float16);
    assert!(matches!(
        capture(&wrong_dtype, &rng),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));

    let missing_tensor = kv_cache(&provider, 1.0);
    let resource = missing_tensor.layer_resources[&1].k.clone();
    assert!(provider.release_tensor(&resource));
    assert_eq!(
        capture(&missing_tensor, &rng),
        Err(InferenceStateError::MissingTensor { layer: 1 })
    );

    // Committed rows beyond the store's capacity cannot be exported.
    let mut overcommitted = kv_cache(&provider, 1.0);
    overcommitted.layout.current_token_length = 4;
    overcommitted.layout.position_end_exclusive = 4;
    assert_eq!(
        capture(&overcommitted, &rng),
        Err(InferenceStateError::InvalidTensorShape { layer: 0 })
    );
}

#[test]
fn captured_state_is_admitted_on_a_compatible_destination() {
    let provider = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = kv_cache(&provider, 2.0);
    let rng = SamplingRngState::inspectable(vec![4; 8]);
    let mut captured = capture_kv_state(
        &provider,
        &cache,
        &rng,
        authorization("export-9"),
        &limits(),
    )
    .unwrap();
    captured.authorization.single_use = true;
    let bytes = encode_envelope(&captured, &limits()).unwrap();

    let mut store = InferenceStateStore::new(1 << 20);
    store
        .import(session("resumed"), &bytes, &limits(), &expectation(1000))
        .unwrap();
    assert_eq!(store.state(&session("resumed")), Some(&captured));
}

#[test]
fn error_display_is_redacted() {
    let error = InferenceStateError::Unauthorized {
        reason: "untrusted source",
    };
    let text = error.to_string();
    assert!(text.contains("untrusted source"));
    assert!(!text.contains("node-a"));
    assert!(
        !InferenceStateError::IntegrityMismatch
            .to_string()
            .contains("sha256")
    );
}

/// A fresh destination cache: the same model, architecture and geometry as the
/// capture fixture, with nothing committed and no bindings.
fn fresh_template(tokenizer: &str) -> KvCache {
    let model = GenerationModelReference::ModelArtifact(ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new("state-model").unwrap(),
        ModelRevision::new("rev-1").unwrap(),
        ModelDigest::parse(DIGEST_A).unwrap(),
    ));
    let mut compatibility = KvCacheCompatibility::new(model, TokenizerId::new(tokenizer).unwrap());
    compatibility.model_architecture = Some("component-1".into());
    let mut layout = KvCacheLayoutMetadata::contiguous(2, 1, 2, 8, ComputeDType::Float32);
    layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    KvCache::new(
        KvCacheId::new("restore-template").unwrap(),
        KvCacheScope::Session,
        compatibility,
        layout,
    )
}

fn destination(now_millis: u64) -> ImportDestination {
    ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis,
        max_committed_tokens: 1024,
        max_state_bytes: 1 << 20,
    }
}

fn captured_from(source: &crate::reference_cpu::ReferenceCpuExecutor) -> InferenceStateEnvelope {
    let cache = kv_cache(source, 1.0);
    let rng = SamplingRngState::inspectable(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    capture_kv_state(source, &cache, &rng, capture_authorization(), &limits()).unwrap()
}

#[test]
fn captured_identity_is_read_from_the_cache_record_not_the_caller() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = kv_cache(&source, 1.0);
    assert_eq!(identity_from_cache(&cache).unwrap(), identity());

    let mut retokenized = kv_cache(&source, 1.0);
    retokenized.compatibility.tokenizer = TokenizerId::new("tok-9").unwrap();
    let rng = SamplingRngState::inspectable(vec![1; 8]);
    let captured = capture_kv_state(
        &source,
        &retokenized,
        &rng,
        capture_authorization(),
        &limits(),
    )
    .unwrap();
    assert_eq!(captured.identity.tokenizer_id, "tok-9");

    let mut unnamed = kv_cache(&source, 1.0);
    unnamed.compatibility.model_architecture = None;
    assert!(matches!(
        identity_from_cache(&unnamed),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));
}

#[test]
fn restore_binds_snapshot_into_a_fresh_cache_and_reads_back_bit_exact() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();

    let restored_side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let restored_session = session("restored");
    let id = store
        .import_bound(
            restored_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &restored_side,
            },
        )
        .unwrap();

    let restored = kv.cache(&id).unwrap();
    assert_eq!(restored.lifecycle, KvCacheLifecycleState::Ready);
    assert_eq!(restored.layout.current_token_length, 3);
    assert_eq!(restored.layout.position_start, 0);
    assert_eq!(restored.layout.position_end_exclusive, 3);
    assert_eq!(restored.layer_resources.len(), 2);
    // The cache-wide reservation was transferred to the per-layer admissions.
    assert!(restored.residency.memory_allocation.is_none());

    // Committed rows match the source byte for byte; rows past them are zero.
    let source_cache = kv_cache(&source, 1.0);
    for (layer, binding) in &restored.layer_resources {
        assert!(memory.is_live_allocation(binding.k_allocation));
        assert!(memory.is_live_allocation(binding.v_allocation));
        let source_binding = &source_cache.layer_resources[layer];
        for (bound, original) in [
            (&binding.k, &source_binding.k),
            (&binding.v, &source_binding.v),
        ] {
            let bound_tensor = restored_side.read_tensor(bound).unwrap();
            let original_tensor = source.read_tensor(original).unwrap();
            assert_eq!(bound_tensor.shape, vec![8, 2]);
            assert_eq!(&bound_tensor.data[..6], &original_tensor.data[..6]);
            assert!(bound_tensor.data[6..].iter().all(|value| *value == 0.0));
        }
    }

    // Capturing the restored cache reproduces the admitted state exactly.
    let rng = SamplingRngState::inspectable(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let recaptured = capture_kv_state(
        &restored_side,
        kv.cache(&id).unwrap(),
        &rng,
        capture_authorization(),
        &limits(),
    )
    .unwrap();
    assert_eq!(recaptured, captured);

    let state = store.state(&restored_session).unwrap();
    assert_eq!(state.identity, captured.identity);
    assert_eq!(store.reserved_bytes(), captured.payload_bytes());
}

#[test]
fn refused_restores_publish_no_cache_allocation_or_state() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();
    let side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let refused_session = session("refused");

    // Store budget: refused before any binding.
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut tiny_store = InferenceStateStore::new(1);
    assert_eq!(
        tiny_store.import_bound(
            refused_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        ),
        Err(InferenceStateError::QuotaExceeded {
            field: "store_budget"
        })
    );
    assert_eq!(kv.caches().count(), 0);

    let mut store = InferenceStateStore::new(1 << 20);

    // Identity: a destination record with another tokenizer is refused.
    assert_eq!(
        store.import_bound(
            refused_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-2"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        ),
        Err(InferenceStateError::IncompatibleState {
            field: "tokenizer_id"
        })
    );
    assert_eq!(kv.caches().count(), 0);

    // Capacity: a template too small for the committed rows.
    let mut small = fresh_template("tok-1");
    small.layout.token_capacity = 2;
    assert_eq!(
        store.import_bound(
            refused_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            small,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        ),
        Err(InferenceStateError::QuotaExceeded {
            field: "kv_capacity"
        })
    );
    assert_eq!(kv.caches().count(), 0);

    // MemoryManager: the cache's allocation is refused, so the cache created
    // for it is released again and nothing stays allocated.
    let mut tight = MemoryManager::new(crate::MemoryManagerConfig {
        max_runtime_bytes: Some(1),
        ..crate::MemoryManagerConfig::default()
    });
    assert_eq!(
        store.import_bound(
            refused_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut tight,
                provider: &side,
            },
        ),
        Err(InferenceStateError::QuotaExceeded { field: "kv_cache" })
    );
    assert_eq!(kv.caches().count(), 0);
    assert_eq!(tight.allocations().count(), 0);

    assert!(store.state(&refused_session).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);

    // The store is unaffected and the same envelope still restores afterward.
    store
        .import_bound(
            refused_session.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        )
        .unwrap();
    assert_eq!(kv.caches().count(), 1);
}

#[test]
fn single_use_snapshot_restores_once_and_replay_publishes_nothing() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = kv_cache(&source, 1.0);
    let rng = SamplingRngState::inspectable(vec![1; 8]);
    let captured =
        capture_kv_state(&source, &cache, &rng, authorization("export-1"), &limits()).unwrap();
    let bytes = encode_envelope(&captured, &limits()).unwrap();

    let side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    store
        .import_bound(
            session("first"),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        )
        .unwrap();
    assert_eq!(
        store.import_bound(
            session("second"),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        ),
        Err(InferenceStateError::Replayed)
    );
    assert_eq!(kv.caches().count(), 1);
    assert_eq!(store.consumed_envelope_count(), 1);
}

/// Sum of the bytes of every live (active) MemoryManager allocation.
fn live_bytes(memory: &MemoryManager) -> u64 {
    memory
        .allocations()
        .filter(|allocation| allocation.state == crate::memory::MemoryAllocationState::Active)
        .map(|allocation| allocation.request.size_bytes)
        .sum()
}

#[test]
fn restore_at_exact_budget_charges_the_kv_size_once() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();
    let side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let template = fresh_template("tok-1");
    let kv_bytes = template.layout.estimated_storage_bytes().unwrap();

    // The budget holds the restored KV exactly once, and not twice.
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig {
        max_runtime_bytes: Some(kv_bytes),
        ..crate::MemoryManagerConfig::default()
    });
    let mut store = InferenceStateStore::new(1 << 20);
    let id = store
        .import_bound(
            session("exact"),
            &bytes,
            &limits(),
            &destination(0),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        )
        .expect("a budget that holds the restored KV once must admit the restore");

    // Live usage after success is the KV size, charged once.
    assert_eq!(live_bytes(&memory), kv_bytes);
    let restored = kv.cache(&id).unwrap();
    assert_eq!(restored.layer_resources.len(), 2);
    for binding in restored.layer_resources.values() {
        assert!(memory.is_live_allocation(binding.k_allocation));
        assert!(memory.is_live_allocation(binding.v_allocation));
    }

    // Releasing the restored cache returns every byte it charged.
    let layer_allocations: Vec<_> = restored
        .layer_resources
        .values()
        .flat_map(|binding| [binding.k_allocation, binding.v_allocation])
        .collect();
    kv.release(&id).unwrap();
    kv.forget_released(&id).unwrap();
    for allocation in layer_allocations {
        memory.release(allocation).unwrap();
    }
    assert_eq!(live_bytes(&memory), 0);
}

#[test]
fn restore_below_kv_size_is_refused_with_nothing_reserved() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();
    let side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let template = fresh_template("tok-1");
    let kv_bytes = template.layout.estimated_storage_bytes().unwrap();

    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig {
        max_runtime_bytes: Some(kv_bytes - 1),
        ..crate::MemoryManagerConfig::default()
    });
    let mut store = InferenceStateStore::new(1 << 20);
    assert_eq!(
        store.import_bound(
            session("short"),
            &bytes,
            &limits(),
            &destination(0),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        ),
        Err(InferenceStateError::QuotaExceeded { field: "kv_cache" })
    );
    assert_eq!(kv.caches().count(), 0);
    assert_eq!(live_bytes(&memory), 0);
    assert_eq!(memory.allocations().count(), 0);
    assert!(store.state(&session("short")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
}
