use super::*;
use crate::KvCacheLayoutMetadata;
use crate::tensor::HostTensor;
use crate::{
    AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, AdapterSetId, ComputeDType,
    DTypeDescriptor, GenerationModelReference, KvCacheCompatibility, KvCacheId, KvCacheScope,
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
        token_digest: None,
        recurrent: None,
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
    for found in [0u16, 5, 0xffff] {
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
fn a_withdrawn_import_gives_back_its_bytes_and_its_single_use_envelope_only() {
    let mut other = envelope();
    other.authorization.envelope_id = "another-export".into();
    let other = encode_envelope(&other, &limits()).unwrap();
    let mut store = InferenceStateStore::new(1 << 20);
    for (name, bytes) in [("s-1", &encoded()), ("s-2", &other)] {
        store
            .import(session(name), bytes, &limits(), &expectation(1000))
            .unwrap();
    }
    let both = store.reserved_bytes();

    store.withdraw(&session("s-1"));
    assert_eq!(store.reserved_bytes(), both / 2);
    assert_eq!(store.consumed_envelope_count(), 1);
    store
        .import(session("s-3"), &encoded(), &limits(), &expectation(1000))
        .expect("the withdrawn envelope is usable again");
    assert_eq!(
        store.import(session("s-4"), &other, &limits(), &expectation(1000)),
        Err(InferenceStateError::Replayed)
    );

    // A session the store does not hold gives nothing back.
    store.withdraw(&session("s-1"));
    assert_eq!(store.reserved_bytes(), both);
    assert_eq!(store.consumed_envelope_count(), 2);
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
        accept_unidentified_state: false,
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

fn adapter_set_for(nibble: char) -> AdapterSetId {
    let digest = AdapterDigest::parse(format!("sha256:{}", nibble.to_string().repeat(64)))
        .expect("digest is valid");
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("name is valid"),
        AdapterRevision::new("r1").expect("revision is valid"),
        digest,
    )])
}

#[test]
fn restore_carries_the_adapter_set_and_refuses_any_other_scope() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut scoped = kv_cache(&source, 1.0);
    scoped.compatibility.adapter = Some(adapter_set_for('a'));
    let rng = SamplingRngState::inspectable(vec![1; 8]);
    let captured =
        capture_kv_state(&source, &scoped, &rng, capture_authorization(), &limits()).unwrap();
    let digest = captured.identity.adapter_digest.clone();
    assert!(
        digest
            .as_deref()
            .is_some_and(|value| value.starts_with("sha256:"))
    );
    assert_ne!(digest, captured_from(&source).identity.adapter_digest);
    let bytes = encode_envelope(&captured, &limits()).unwrap();

    let restore = |adapter: Option<AdapterSetId>| {
        let side = crate::reference_cpu::ReferenceCpuExecutor::new();
        let mut kv = KvCacheManager::new();
        let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
        let mut store = InferenceStateStore::new(1 << 20);
        let mut template = fresh_template("tok-1");
        template.compatibility.adapter = adapter;
        let result = store.import_bound(
            session("adapter-scope"),
            &bytes,
            &limits(),
            &destination(0),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &side,
            },
        );
        (
            result.map(|_| ()),
            kv.caches().count(),
            store.reserved_bytes(),
        )
    };

    // The same adapter set restores; anything else is refused with nothing
    // admitted or published.
    assert_eq!(
        restore(Some(adapter_set_for('a'))),
        (Ok(()), 1, captured.payload_bytes())
    );
    for other in [
        None,
        Some(AdapterSetId::empty()),
        Some(adapter_set_for('b')),
    ] {
        assert_eq!(
            restore(other),
            (
                Err(InferenceStateError::IncompatibleState {
                    field: "adapter_digest"
                }),
                0,
                0
            )
        );
    }

    // And the reverse: a snapshot taken under no adapter does not restore into
    // a destination computed under one.
    let plain = captured_from(&source);
    let plain_bytes = encode_envelope(&plain, &limits()).unwrap();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let mut template = fresh_template("tok-1");
    template.compatibility.adapter = Some(adapter_set_for('a'));
    assert_eq!(
        store.import_bound(
            session("plain"),
            &plain_bytes,
            &limits(),
            &destination(0),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &crate::reference_cpu::ReferenceCpuExecutor::new(),
            },
        ),
        Err(InferenceStateError::IncompatibleState {
            field: "adapter_digest"
        })
    );
    assert_eq!(kv.caches().count(), 0);
}

/// Restore admits f32 K/V only: the aggregate is sized from the destination
/// layout, and the per-layer copies charge f32 bytes. A destination with any
/// other storage dtype would be sized and charged inconsistently, so it is
/// refused before any admission.
#[test]
fn restore_refuses_a_non_f32_destination_before_admitting_anything() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();
    let side = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);

    let mut template = fresh_template("tok-1");
    template.layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float16);
    let refused = store.import_bound(
        session("f16"),
        &bytes,
        &limits(),
        &destination(0),
        template,
        RestoreTarget {
            kv: &mut kv,
            memory: &mut memory,
            provider: &side,
        },
    );
    assert!(matches!(
        refused,
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));
    assert_eq!(kv.caches().count(), 0);
    assert_eq!(memory.allocations().count(), 0);
    assert_eq!(live_bytes(&memory), 0);
    assert!(store.state(&session("f16")).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
}

/// A Reference CPU Provider whose `copy_tensor_admitted` fails for one chosen
/// call (1-based), and otherwise behaves exactly like the Reference CPU.
pub(crate) struct CopyFailingProvider {
    pub(crate) inner: crate::reference_cpu::ReferenceCpuExecutor,
    fail_on_copy: usize,
    pub(crate) copies: std::sync::atomic::AtomicUsize,
}

impl CopyFailingProvider {
    pub(crate) fn failing_on(fail_on_copy: usize) -> Self {
        Self {
            inner: crate::reference_cpu::ReferenceCpuExecutor::new(),
            fail_on_copy,
            copies: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl ProviderExecutionApi for CopyFailingProvider {
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        ProviderExecutionApi::stored_weight_bytes(&self.inner, id)
    }
    fn submit(
        &self,
        request: crate::scheduler::ProviderExecutionRequest,
    ) -> Result<crate::scheduler::ProviderExecutionHandle, crate::scheduler::ProviderExecutionError>
    {
        self.inner.submit(request)
    }
    fn status(
        &self,
        handle: &crate::scheduler::ProviderExecutionHandle,
    ) -> Result<crate::scheduler::ProviderExecutionStatus, crate::scheduler::ProviderExecutionError>
    {
        self.inner.status(handle)
    }
    fn cancel(
        &self,
        handle: &crate::scheduler::ProviderExecutionHandle,
    ) -> Result<
        crate::scheduler::ProviderCancellationOutcome,
        crate::scheduler::ProviderExecutionError,
    > {
        self.inner.cancel(handle)
    }
    fn complete(
        &self,
        handle: &crate::scheduler::ProviderExecutionHandle,
    ) -> Result<crate::scheduler::ProviderExecutionResult, crate::scheduler::ProviderExecutionError>
    {
        self.inner.complete(handle)
    }
    fn release(
        &self,
        handle: crate::scheduler::ProviderExecutionHandle,
    ) -> Result<(), crate::scheduler::ProviderExecutionError> {
        self.inner.release(handle)
    }
    fn submit_kernel(
        &self,
        advertisement: &crate::kernel::KernelAdvertisement,
        operator: &crate::operator::OperatorSpec,
        invocation: &crate::kernel::KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<crate::scheduler::ProviderExecutionHandle, crate::scheduler::ProviderExecutionError>
    {
        self.inner
            .submit_kernel(advertisement, operator, invocation, memory)
    }
    fn complete_kernel(
        &self,
        handle: &crate::scheduler::ProviderExecutionHandle,
    ) -> Result<crate::kernel::KernelResult, crate::scheduler::ProviderExecutionError> {
        self.inner.complete_kernel(handle)
    }
    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::write_tensor(&self.inner, id, tensor)
    }
    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        ProviderExecutionApi::read_tensor(&self.inner, id)
    }
    fn release_tensor(
        &self,
        id: &TensorResourceId,
    ) -> Result<bool, crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::release_tensor(&self.inner, id)
    }
    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::release_admitted_tensor(&self.inner, memory, id)
    }
    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<crate::TensorValue> {
        ProviderExecutionApi::read_tensor_value(&self.inner, id)
    }
    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        ProviderExecutionApi::resident_shape(&self.inner, id)
    }
    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: crate::TensorValue,
    ) -> Result<(), crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::write_tensor_value(&self.inner, id, value)
    }
    fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<bool, crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::write_zeroed_tensor(&self.inner, id, shape)
    }
    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: crate::KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::write_zeroed_kv_store(
            &self.inner,
            id,
            shape,
            precision,
            head_dimension,
        )
    }
    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: crate::KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, crate::scheduler::ProviderExecutionError> {
        ProviderExecutionApi::write_zeroed_kv_store_with_exact_head(
            &self.inner,
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        )
    }
    fn kv_store_stored_bytes(
        &self,
        precision: crate::KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        ProviderExecutionApi::kv_store_stored_bytes(
            &self.inner,
            precision,
            capacity,
            width,
            head_dimension,
            exact_rows,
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
        let call = self
            .copies
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        if call == self.fail_on_copy {
            return Err(TensorValueAdmissionError::Provider(
                crate::scheduler::ProviderExecutionError::new(
                    crate::scheduler::ProviderExecutionErrorCode::MaterializationFailed,
                    crate::scheduler::ProviderExecutionPhase::Prepare,
                    crate::ProviderBinding::new(crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME),
                    None,
                    "simulated copy failure injected by CopyFailingProvider",
                ),
            ));
        }
        self.inner
            .copy_tensor_admitted(memory, from, to, class, owner)
    }
}

/// A copy refused on the second layer's K store, after layer 0's K and V were
/// admitted, releases both and publishes nothing. The same envelope then
/// restores once the Provider works again: no residue from the failed attempt.
#[test]
fn partial_per_layer_admission_is_rolled_back_completely() {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let captured = captured_from(&source);
    let bytes = encode_envelope(&captured, &limits()).unwrap();
    let template = fresh_template("tok-1");
    let kv_bytes = template.layout.estimated_storage_bytes().unwrap();

    // Copies run K0, V0, K1, V1. The third one (layer 1's K) fails.
    let failing = CopyFailingProvider::failing_on(3);
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(crate::MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let partial = session("partial");
    assert_eq!(
        store.import_bound(
            partial.clone(),
            &bytes,
            &limits(),
            &destination(0),
            template,
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &failing,
            },
        ),
        Err(InferenceStateError::Binding { field: "kv_store" })
    );
    assert_eq!(failing.copies.load(std::sync::atomic::Ordering::SeqCst), 3);

    // Nothing is published or reserved.
    assert_eq!(kv.caches().count(), 0);
    assert!(store.state(&partial).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);

    // Every admitted byte is released, and no staged or restored store is
    // left in the Provider.
    assert_eq!(live_bytes(&memory), 0);
    assert!(
        memory
            .allocations()
            .all(|allocation| { allocation.state != crate::memory::MemoryAllocationState::Active })
    );
    let cache_id = "kv-cache-1";
    for layer in 0..2 {
        for role in ["k", "v"] {
            assert!(
                failing
                    .read_tensor(&TensorResourceId::new(format!(
                        "kv.{cache_id}.layer{layer}.{role}.restored"
                    )))
                    .is_none(),
                "layer {layer} {role} was left behind"
            );
        }
    }
    assert!(
        failing
            .read_tensor(&TensorResourceId::new(format!(
                "kv-restore.{cache_id}.layer0.k.staging"
            )))
            .is_none()
    );

    // The same envelope restores afterwards, charging the KV size once.
    let healthy = crate::reference_cpu::ReferenceCpuExecutor::new();
    store
        .import_bound(
            partial.clone(),
            &bytes,
            &limits(),
            &destination(0),
            fresh_template("tok-1"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &healthy,
            },
        )
        .expect("the envelope restores once the Provider copies");
    assert_eq!(live_bytes(&memory), kv_bytes);
    assert_eq!(kv.caches().count(), 1);
}

// ---------------------------------------------------------------------
// Runtime entry points: export of a session's committed state and restore
// into a fresh session.

fn reference_runtime() -> crate::Runtime {
    crate::Runtime::builder()
        .register_provider(std::sync::Arc::new(
            crate::reference_cpu::ReferenceCpuProvider::new(),
        ))
        .build()
        .unwrap()
}

fn provider_api(runtime: &crate::Runtime) -> std::sync::Arc<dyn ProviderExecutionApi> {
    runtime
        .providers()
        .provider(crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME)
        .and_then(|provider| provider.execution_api())
        .unwrap()
}

fn adapter_id() -> AdapterArtifactId {
    AdapterArtifactId::new(
        AdapterName::new("lora-a").unwrap(),
        AdapterRevision::new("r1").unwrap(),
        AdapterDigest::parse(format!("sha256:{}", "c".repeat(64))).unwrap(),
    )
}

/// The destination's expectation: the identities and geometry of the model it
/// runs. Carries no tensors, so nothing is written to the Provider.
fn template(id: &str) -> KvCache {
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
    KvCache::new(
        KvCacheId::new(id).unwrap(),
        KvCacheScope::Session,
        compatibility,
        layout,
    )
}

/// A session on `runtime` holding one committed cache of 3 rows, bound to the
/// reference CPU Provider.
fn committed_session(runtime: &mut crate::Runtime) -> (InferenceSessionId, KvCacheId) {
    let session = runtime
        .create_inference_session(crate::tests::session_creation_request())
        .unwrap();
    let provider = provider_api(runtime);
    let mut cache = kv_cache(provider.as_ref(), 1.0);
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
        .kv_cache = Some(id.clone());
    (session, id)
}

fn runtime_destination() -> ImportDestination {
    ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
        accept_unidentified_state: false,
    }
}

fn rng() -> SamplingRngState {
    SamplingRngState::inspectable(vec![1, 2, 3, 4, 5, 6, 7, 8])
}

/// Exports `session` with the token identity of `prompt_tokens` and
/// `committed_tokens`, the tokens every Runtime-level test restores against.
fn export_of(
    runtime: &crate::Runtime,
    session: &InferenceSessionId,
    envelope_id: &str,
) -> Result<Vec<u8>, InferenceStateError> {
    let (prompt, committed) = (prompt_tokens(), committed_tokens());
    runtime.export_session_state(
        session,
        &rng(),
        authorization(envelope_id),
        &limits(),
        Some(TokenIdentity {
            prompt: &prompt,
            committed: &committed,
        }),
    )
}

fn import_into(
    runtime: &mut crate::Runtime,
    bytes: &[u8],
    template: KvCache,
) -> Result<(InferenceSessionId, KvCacheId), InferenceStateError> {
    let (prompt, committed) = (prompt_tokens(), committed_tokens());
    runtime.import_session_state(
        crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME,
        crate::tests::session_creation_request(),
        bytes,
        &limits(),
        &runtime_destination(),
        template,
        Some(TokenIdentity {
            prompt: &prompt,
            committed: &committed,
        }),
    )
}

#[test]
fn runtime_transfer_is_off_by_default_and_refuses_export_and_import() {
    let mut source = reference_runtime();
    let (session, _) = committed_session(&mut source);
    assert_eq!(
        export_of(&source, &session, "export-off"),
        Err(InferenceStateError::TransferDisabled)
    );

    let mut target = reference_runtime();
    assert_eq!(
        import_into(&mut target, &encoded(), template("kv-restored-off")),
        Err(InferenceStateError::TransferDisabled)
    );
    assert_eq!(target.sessions().count(), 0);
}

#[test]
fn export_refuses_a_session_without_exactly_one_live_cache() {
    let mut runtime = reference_runtime();
    runtime.enable_inference_state_transfer(1 << 20).unwrap();
    let session = runtime
        .create_inference_session(crate::tests::session_creation_request())
        .unwrap();
    assert_eq!(
        export_of(&runtime, &session, "export-none"),
        Err(InferenceStateError::CaptureUnsupported {
            reason: "session does not hold exactly one live KV cache",
        })
    );
}

#[test]
fn runtime_round_trip_restores_committed_state_into_a_fresh_session() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-rt").unwrap();
    let original = decode_envelope(&bytes, &limits()).unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();
    let (restored_session, restored_cache) =
        import_into(&mut target, &bytes, template("kv-restored-rt")).unwrap();

    // The resumed session is published, owns the restored cache, and is the
    // only session the target holds.
    assert_eq!(target.sessions().count(), 1);
    assert_eq!(
        target
            .inference_session(&restored_session)
            .unwrap()
            .resources
            .kv_cache
            .as_ref(),
        Some(&restored_cache)
    );
    let cache = target.kv_cache(&restored_cache).unwrap();
    assert_eq!(cache.session.as_ref(), Some(&restored_session));
    assert_eq!(cache.layout.current_token_length, 3);

    // The restored K/V bytes, read back from the target's Provider, are the
    // bytes that were exported.
    let recaptured = capture_kv_state(
        provider_api(&target).as_ref(),
        cache,
        &rng(),
        capture_authorization(),
        &limits(),
    )
    .unwrap();
    assert_eq!(recaptured.blobs, original.blobs);
    assert_eq!(recaptured.identity, original.identity);
    assert_eq!(recaptured.position, original.position);
}

#[test]
fn runtime_import_refuses_incompatible_destinations_without_publishing() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-refuse").unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();

    let mut other_component = template("kv-restored-a");
    other_component.compatibility.model_architecture = Some("component-2".into());
    assert_eq!(
        import_into(&mut target, &bytes, other_component),
        Err(InferenceStateError::IncompatibleState {
            field: "component_id",
        })
    );

    let mut other_adapter = template("kv-restored-b");
    other_adapter.compatibility.adapter = Some(AdapterSetId::from_adapters([adapter_id()]));
    assert_eq!(
        import_into(&mut target, &bytes, other_adapter),
        Err(InferenceStateError::IncompatibleState {
            field: "adapter_digest",
        })
    );

    let mut other_geometry = template("kv-restored-c");
    other_geometry.layout = KvCacheLayoutMetadata::contiguous(2, 1, 4, 8, ComputeDType::Float32);
    other_geometry.layout.storage_dtype = DTypeDescriptor::portable(ComputeDType::Float32);
    assert_eq!(
        import_into(&mut target, &bytes, other_geometry),
        Err(InferenceStateError::IncompatibleState { field: "layout" })
    );

    // Every refusal left the target without a session, and the envelope was
    // not consumed by any of them.
    assert_eq!(target.sessions().count(), 0);
    let (resumed, _) = import_into(&mut target, &bytes, template("kv-restored-d")).unwrap();
    assert!(target.inference_session(&resumed).is_ok());
}

#[test]
fn runtime_import_refuses_tampered_foreign_and_replayed_envelopes() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-tamper").unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();

    let mut tampered = bytes.clone();
    let middle = tampered.len() / 2;
    tampered[middle] ^= 0x01;
    assert_eq!(
        import_into(&mut target, &tampered, template("kv-restored-t")),
        Err(InferenceStateError::IntegrityMismatch)
    );

    let mut other_tenant = runtime_destination();
    other_tenant.tenant = "tenant-b".into();
    assert_eq!(
        target.import_session_state(
            crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME,
            crate::tests::session_creation_request(),
            &bytes,
            &limits(),
            &other_tenant,
            template("kv-restored-u"),
            Some(TokenIdentity {
                prompt: &prompt_tokens(),
                committed: &committed_tokens(),
            }),
        ),
        Err(InferenceStateError::Unauthorized {
            reason: "tenant mismatch",
        })
    );
    assert_eq!(target.sessions().count(), 0);

    import_into(&mut target, &bytes, template("kv-restored-v")).unwrap();
    assert_eq!(
        import_into(&mut target, &bytes, template("kv-restored-w")),
        Err(InferenceStateError::Replayed)
    );
    assert_eq!(target.sessions().count(), 1);
}

// ---------------------------------------------------------------------
// Review fixes: lifetime of admitted state, Provider binding of a restored
// cache, and re-activation of the transfer store.

const REFERENCE_PROVIDER: &str = crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME;

/// A creation request whose session expires once it has been idle, so the
/// expiry path can be exercised.
fn idle_expiring_request() -> crate::SessionCreationRequest {
    let mut request = crate::tests::session_creation_request();
    request.policy.idle_ttl_millis = Some(1);
    request
}

fn import_with_request(
    runtime: &mut crate::Runtime,
    request: crate::SessionCreationRequest,
    bytes: &[u8],
    template: KvCache,
) -> Result<(InferenceSessionId, KvCacheId), InferenceStateError> {
    let (prompt, committed) = (prompt_tokens(), committed_tokens());
    runtime.import_session_state(
        REFERENCE_PROVIDER,
        request,
        bytes,
        &limits(),
        &runtime_destination(),
        template,
        Some(TokenIdentity {
            prompt: &prompt,
            committed: &committed,
        }),
    )
}

/// Ends a restored session the way the runtime's lifecycle paths do.
fn end_restored_session(runtime: &mut crate::Runtime, session: &InferenceSessionId, ending: &str) {
    match ending {
        "close" => runtime.close_inference_session(session).unwrap(),
        "cancel" => runtime.cancel_inference_session(session).unwrap(),
        "expire" => assert!(
            runtime
                .expire_inference_sessions(u64::MAX)
                .contains(session)
        ),
        "forget" => {
            runtime.close_inference_session(session).unwrap();
            runtime.forget_closed_inference_session(session).unwrap();
        }
        other => panic!("unknown ending `{other}`"),
    }
}

#[test]
fn ending_a_restored_session_releases_its_admitted_state_and_keeps_the_replay_ledger() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let first = export_of(&source, &session, "export-f1-first").unwrap();
    let second = export_of(&source, &session, "export-f1-second").unwrap();
    // The destination's budget holds exactly one admitted envelope.
    let payload = decode_envelope(&first, &limits()).unwrap().payload_bytes();

    for ending in ["close", "cancel", "expire", "forget"] {
        let mut target = reference_runtime();
        target.enable_inference_state_transfer(payload).unwrap();
        let (restored, _) = import_with_request(
            &mut target,
            idle_expiring_request(),
            &first,
            template(&format!("f1-{ending}-a")),
        )
        .unwrap();
        end_restored_session(&mut target, &restored, ending);

        import_with_request(
            &mut target,
            idle_expiring_request(),
            &second,
            template(&format!("f1-{ending}-b")),
        )
        .unwrap_or_else(|error| panic!("after `{ending}` the budget was not released: {error}"));
        assert_eq!(
            import_with_request(
                &mut target,
                idle_expiring_request(),
                &first,
                template(&format!("f1-{ending}-c")),
            ),
            Err(InferenceStateError::Replayed),
            "after `{ending}` the replay ledger was lost"
        );
    }
}

#[test]
fn restored_cache_is_bound_to_the_destination_provider_so_it_exports_again() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-f2").unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();
    let (restored, cache) = import_into(&mut target, &bytes, template("f2-a")).unwrap();
    assert_eq!(
        target.kv_cache(&cache).unwrap().residency.provider,
        Some(crate::ProviderBinding::new(REFERENCE_PROVIDER))
    );

    let again = export_of(&target, &restored, "export-f2-again").unwrap();
    assert_eq!(
        decode_envelope(&again, &limits()).unwrap().blobs,
        decode_envelope(&bytes, &limits()).unwrap().blobs
    );
}

#[test]
fn restore_refuses_a_template_bound_to_another_provider_without_publishing() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-f2-refuse").unwrap();
    let payload = decode_envelope(&bytes, &limits()).unwrap().payload_bytes();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(payload).unwrap();
    let mut foreign = template("f2-b");
    foreign.residency.provider = Some(crate::ProviderBinding::new("other-provider"));
    assert_eq!(
        import_into(&mut target, &bytes, foreign),
        Err(InferenceStateError::Binding { field: "provider" })
    );
    assert_eq!(target.sessions().count(), 0);

    // Nothing was reserved or consumed, so the exact budget still admits it.
    import_into(&mut target, &bytes, template("f2-c")).unwrap();
}

#[test]
fn re_enabling_transfer_keeps_the_replay_ledger_and_the_admitted_state() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let first = export_of(&source, &session, "export-f3-first").unwrap();
    let second = export_of(&source, &session, "export-f3-second").unwrap();
    let payload = decode_envelope(&first, &limits()).unwrap().payload_bytes();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(payload).unwrap();
    let (restored, _) = import_into(&mut target, &first, template("f3-a")).unwrap();

    assert_eq!(
        target.enable_inference_state_transfer(payload),
        Err(InferenceStateError::TransferAlreadyEnabled)
    );
    assert_eq!(
        import_into(&mut target, &first, template("f3-b")),
        Err(InferenceStateError::Replayed)
    );
    // The admitted bytes still count against the budget.
    assert_eq!(
        import_into(&mut target, &second, template("f3-c")),
        Err(InferenceStateError::QuotaExceeded {
            field: "store_budget",
        })
    );
    assert!(target.inference_session(&restored).is_ok());
}

// ---- token identity: digest, version gate and the restore check -------------

fn prompt_tokens() -> Vec<TokenId> {
    vec![11, 22, 33, 44]
}

fn committed_tokens() -> Vec<TokenId> {
    vec![7, 8, 9]
}

/// The envelope a restore of `prompt_tokens` and `committed_tokens` expects.
fn identified_envelope() -> InferenceStateEnvelope {
    InferenceStateEnvelope {
        token_digest: Some(token_identity_digest(&prompt_tokens(), &committed_tokens())),
        ..envelope()
    }
}

/// A version 1 body: the version 2 body without its trailing token digest field.
fn version_one_bytes(envelope: &InferenceStateEnvelope) -> Vec<u8> {
    let v2 = encode_envelope(envelope, &limits()).unwrap();
    let body = body_of(&v2);
    let mut out = Vec::new();
    out.extend_from_slice(&STATE_ENVELOPE_MAGIC);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&((body.len() - 1) as u64).to_le_bytes());
    out.extend_from_slice(&body[..body.len() - 1]);
    let digest = checksum(&out);
    out.extend_from_slice(&digest);
    out
}

#[test]
fn token_digest_round_trips_through_the_version_two_envelope() {
    let bytes = encode_envelope(&identified_envelope(), &limits()).unwrap();
    assert_eq!(
        u16::from_le_bytes([bytes[8], bytes[9]]),
        STATE_FORMAT_VERSION
    );
    let decoded = decode_envelope(&bytes, &limits()).unwrap();
    assert_eq!(decoded, identified_envelope());
    assert!(decoded.token_digest.is_some());
}

#[test]
fn version_one_envelope_decodes_with_no_token_identity() {
    let bytes = version_one_bytes(&envelope());
    let decoded = decode_envelope(&bytes, &limits()).expect("a version 1 envelope still decodes");
    assert_eq!(decoded.token_digest, None);
    assert_eq!(decoded, envelope());
}

#[test]
fn a_version_two_body_cut_before_its_token_field_is_refused() {
    // The version gate matters: a version 2 header over a version 1 body is not
    // a valid envelope, so the field cannot be silently absent.
    let bytes = version_one_bytes(&envelope());
    let mut relabelled = bytes.clone();
    relabelled[8..10].copy_from_slice(&2u16.to_le_bytes());
    let split = relabelled.len() - CHECKSUM_BYTES;
    let digest = checksum(&relabelled[..split]);
    relabelled[split..].copy_from_slice(&digest);
    assert!(decode_envelope(&relabelled, &limits()).is_err());
}

#[test]
fn token_identity_digest_separates_prompt_from_committed_tokens() {
    let digest = token_identity_digest(&[1, 2], &[3]);
    assert!(digest.starts_with("sha256:"));
    assert_eq!(digest.len(), "sha256:".len() + 64);
    assert_eq!(digest, token_identity_digest(&[1, 2], &[3]));
    assert_ne!(digest, token_identity_digest(&[1], &[2, 3]));
    assert_ne!(digest, token_identity_digest(&[1, 2, 3], &[]));
    assert_ne!(digest, token_identity_digest(&[2, 1], &[3]));
}

#[test]
fn matching_token_identity_is_accepted() {
    let envelope = identified_envelope();
    assert_eq!(
        check_token_identity(&envelope, &prompt_tokens(), &committed_tokens(), false),
        Ok(())
    );
}

#[test]
fn a_different_prompt_is_refused_as_a_token_identity_mismatch() {
    let mut other = prompt_tokens();
    other[0] += 1;
    assert_eq!(
        check_token_identity(&identified_envelope(), &other, &committed_tokens(), false),
        Err(InferenceStateError::TokenIdentityMismatch)
    );
}

#[test]
fn different_committed_tokens_are_refused_as_a_token_identity_mismatch() {
    let mut other = committed_tokens();
    other[1] += 1;
    assert_eq!(
        check_token_identity(&identified_envelope(), &prompt_tokens(), &other, false),
        Err(InferenceStateError::TokenIdentityMismatch)
    );
}

#[test]
fn truncated_or_extended_committed_tokens_are_refused_as_a_token_identity_mismatch() {
    let envelope = identified_envelope();
    let truncated = &committed_tokens()[..2];
    let mut extended = committed_tokens();
    extended.push(10);
    for tokens in [truncated, extended.as_slice()] {
        assert_eq!(
            check_token_identity(&envelope, &prompt_tokens(), tokens, false),
            Err(InferenceStateError::TokenIdentityMismatch)
        );
    }
}

#[test]
fn an_envelope_with_no_token_identity_is_refused_unless_the_destination_opts_in() {
    let envelope = envelope();
    assert_eq!(
        check_token_identity(&envelope, &prompt_tokens(), &committed_tokens(), false),
        Err(InferenceStateError::TokenIdentityAbsent)
    );
    assert_eq!(
        check_token_identity(&envelope, &prompt_tokens(), &committed_tokens(), true),
        Ok(())
    );
}

#[test]
fn a_malformed_token_digest_is_refused_at_validation() {
    let mut bad = identified_envelope();
    bad.token_digest = Some("sha256:not-hex".into());
    assert_eq!(
        encode_envelope(&bad, &limits()),
        Err(InferenceStateError::Malformed {
            field: "token_digest"
        })
    );
}

// ---- Runtime-level token identity: export writes it, import verifies it -----

/// The Runtime-level token identity of `prompt` and `committed`.
fn token_identity<'a>(
    prompt: &'a [TokenId],
    committed: &'a [TokenId],
) -> Option<TokenIdentity<'a>> {
    Some(TokenIdentity { prompt, committed })
}

/// Restores `bytes` into `runtime` with `destination` and the given tokens.
fn import_with(
    runtime: &mut crate::Runtime,
    bytes: &[u8],
    destination: &ImportDestination,
    template: KvCache,
    tokens: Option<TokenIdentity<'_>>,
) -> Result<(InferenceSessionId, KvCacheId), InferenceStateError> {
    runtime.import_session_state(
        REFERENCE_PROVIDER,
        crate::tests::session_creation_request(),
        bytes,
        &limits(),
        destination,
        template,
        tokens,
    )
}

#[test]
fn runtime_export_writes_the_digest_of_the_tokens_it_is_given() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let (prompt, committed) = (prompt_tokens(), committed_tokens());

    let identified = source
        .export_session_state(
            &session,
            &rng(),
            authorization("export-digest"),
            &limits(),
            token_identity(&prompt, &committed),
        )
        .unwrap();
    assert_eq!(
        decode_envelope(&identified, &limits())
            .unwrap()
            .token_digest,
        Some(token_identity_digest(&prompt, &committed))
    );

    let plain = source
        .export_session_state(
            &session,
            &rng(),
            authorization("export-digest-none"),
            &limits(),
            None,
        )
        .unwrap();
    assert_eq!(
        decode_envelope(&plain, &limits()).unwrap().token_digest,
        None
    );
}

#[test]
fn runtime_and_step_paths_agree_on_the_digest_for_the_same_tokens() {
    // Pinned: sha256 over the domain tag, then length-prefixed prompt and
    // committed ids (u64 length, u32 little-endian ids). The step path writes
    // `token_identity_digest(&session.request.input_token_ids, &session.committed)`
    // (state_transfer.rs, step_export_state) and checks it with
    // `check_token_identity`; the Runtime export and import use the same two
    // functions, so both paths must produce this value for these tokens.
    const REFERENCE: &str =
        "sha256:24dbf198ccb1d14afb244ac6fcd48d6a8de569f3a8d3101542ccee14b73b279e";
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let (prompt, committed) = (prompt_tokens(), committed_tokens());

    let bytes = source
        .export_session_state(
            &session,
            &rng(),
            authorization("export-agree"),
            &limits(),
            token_identity(&prompt, &committed),
        )
        .unwrap();
    let envelope = decode_envelope(&bytes, &limits()).unwrap();
    let runtime_digest = envelope.token_digest.clone().unwrap();

    assert_eq!(runtime_digest, token_identity_digest(&prompt, &committed));
    assert_eq!(runtime_digest, REFERENCE);
    assert_eq!(
        check_token_identity(&envelope, &prompt, &committed, false),
        Ok(())
    );
}

#[test]
fn runtime_import_refuses_other_tokens_without_publishing_or_spending_the_envelope() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = export_of(&source, &session, "export-tokens").unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();
    let destination = runtime_destination();
    let committed = committed_tokens();
    let other_prompt = vec![11, 22, 33, 45];
    let other_committed = vec![7, 8, 10];
    let refusals: [(&[TokenId], &[TokenId]); 4] = [
        // A different prompt, the same committed ids.
        (&other_prompt, &committed),
        // The same length of committed ids, different values.
        (&prompt_tokens(), &other_committed),
        // A truncated and an extended committed history.
        (&prompt_tokens(), &committed[..2]),
        (&prompt_tokens(), &[7, 8, 9, 10]),
    ];
    for (index, (prompt, committed)) in refusals.into_iter().enumerate() {
        let name = format!("kv-tokens-refused-{index}");
        assert_eq!(
            import_with(
                &mut target,
                &bytes,
                &destination,
                template(&name),
                token_identity(prompt, committed),
            ),
            Err(InferenceStateError::TokenIdentityMismatch)
        );
    }
    // A digested envelope restored with no tokens cannot be verified.
    assert_eq!(
        import_with(
            &mut target,
            &bytes,
            &destination,
            template("kv-tokens-none"),
            None
        ),
        Err(InferenceStateError::TokenIdentityMismatch)
    );
    assert_eq!(target.sessions().count(), 0);

    // None of those refusals spent the single-use envelope: the right tokens
    // restore it.
    import_with(
        &mut target,
        &bytes,
        &destination,
        template("kv-tokens-ok"),
        token_identity(&prompt_tokens(), &committed),
    )
    .unwrap();
    assert_eq!(target.sessions().count(), 1);
}

#[test]
fn runtime_import_refuses_identity_less_state_unless_the_destination_opts_in() {
    let mut source = reference_runtime();
    source.enable_inference_state_transfer(1 << 20).unwrap();
    let (session, _) = committed_session(&mut source);
    let bytes = source
        .export_session_state(
            &session,
            &rng(),
            authorization("export-plain"),
            &limits(),
            None,
        )
        .unwrap();

    let mut target = reference_runtime();
    target.enable_inference_state_transfer(1 << 20).unwrap();
    let destination = runtime_destination();
    let (prompt, committed) = (prompt_tokens(), committed_tokens());
    assert_eq!(
        import_with(
            &mut target,
            &bytes,
            &destination,
            template("kv-plain-a"),
            token_identity(&prompt, &committed),
        ),
        Err(InferenceStateError::TokenIdentityAbsent)
    );
    assert_eq!(
        import_with(
            &mut target,
            &bytes,
            &destination,
            template("kv-plain-b"),
            None
        ),
        Err(InferenceStateError::TokenIdentityAbsent)
    );
    assert_eq!(target.sessions().count(), 0);

    // The explicit opt-in restores it, and the refusals above left it unspent.
    let mut opted_in = runtime_destination();
    opted_in.accept_unidentified_state = true;
    import_with(&mut target, &bytes, &opted_in, template("kv-plain-c"), None).unwrap();
    assert_eq!(target.sessions().count(), 1);
}
