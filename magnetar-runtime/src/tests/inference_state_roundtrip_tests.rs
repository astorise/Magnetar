//! Round-trip and fail-closed tests for the inference state snapshot (D10) and
//! its portable envelope (G07), on the Reference CPU fixture.
//!
//! The tests drive the public capture, codec and restore APIs end to end: the
//! source Provider's committed KV rows are captured, encoded, decoded and bound
//! into fresh resources of a second Provider through
//! `InferenceStateStore::import_bound`.

use super::*;
use crate::{
    KvCacheCompatibility, KvCacheScope, MemoryManagerConfig, ModelArtifactId, ModelArtifactKind,
    ModelDigest, ModelName, ModelRevision, TokenizerId,
};

const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn limits() -> StateCodecLimits {
    StateCodecLimits::default()
}

/// Wraps an arbitrary body in a valid header and checksum, so a test can reach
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

fn session(name: &str) -> InferenceSessionId {
    InferenceSessionId::new(name).unwrap()
}

fn rng() -> SamplingRngState {
    SamplingRngState::inspectable(vec![0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4])
}

/// A cache record for two layers of one KV head with two values each.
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

/// A committed source cache: three rows at positions 7..10 in every K and V
/// store of capacity 8. Rows past the committed prefix hold sentinels that a
/// capture must never export.
fn source_cache(provider: &dyn ProviderExecutionApi) -> KvCache {
    let mut cache = record("kv-source");
    cache.lifecycle = KvCacheLifecycleState::Ready;
    cache.layout.current_token_length = 3;
    cache.layout.position_start = 7;
    cache.layout.position_end_exclusive = 10;
    for layer in 0..2u32 {
        let k = TensorResourceId::new(format!("source-k-{layer}"));
        let v = TensorResourceId::new(format!("source-v-{layer}"));
        let base = 1.5 + layer as f32 * 100.0;
        let mut k_store: Vec<f32> = (0..6).map(|i| base + i as f32 * 0.25).collect();
        let mut v_store: Vec<f32> = (0..6).map(|i| -(base + i as f32 * 0.5)).collect();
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

fn destination(tenant: &str) -> ImportDestination {
    ImportDestination {
        tenant: tenant.into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 8,
        max_state_bytes: 1 << 20,
        accept_unidentified_state: false,
    }
}

/// Captures the source cache and returns the envelope with its encoding.
fn capture_bytes(authorization: StateAuthorization) -> (InferenceStateEnvelope, Vec<u8>) {
    let source = crate::reference_cpu::ReferenceCpuExecutor::new();
    let cache = source_cache(&source);
    let envelope =
        capture_kv_state(&source, &cache, &rng(), authorization, &limits()).expect("capture");
    let bytes = encode_envelope(&envelope, &limits()).expect("encode");
    (envelope, bytes)
}

/// Bytes of the envelope's payload fields after the header, with the adapter
/// flag equal to `None`. The dtype tag sits right after the adapter flag.
fn dtype_body_offset(envelope: &InferenceStateEnvelope) -> usize {
    [
        &envelope.schema,
        &envelope.identity.model_digest,
        &envelope.identity.model_revision,
        &envelope.identity.tokenizer_id,
        &envelope.identity.component_id,
    ]
    .iter()
    .map(|text| 2 + text.len())
    .sum::<usize>()
        + 1
}

#[test]
fn captured_snapshot_carries_its_position_identities_and_rng_and_round_trips_the_wire() {
    let (envelope, bytes) = capture_bytes(authorization("snap-wire", false));

    assert_eq!(envelope.schema, KV_DENSE_F32_SCHEMA);
    assert_eq!(envelope.position.committed_tokens, 3);
    assert_eq!(envelope.position.position_start, 7);
    assert_eq!(envelope.position.position_end_exclusive, 10);
    assert_eq!(envelope.identity.component_id, "component-1");
    assert_eq!(envelope.identity.tokenizer_id, "tok-1");
    assert_eq!(envelope.identity.model_revision, "rev-1");
    assert_eq!(envelope.identity.adapter_digest, None);
    assert_eq!(envelope.layout.dtype, ComputeDType::Float32);
    assert_eq!(envelope.rng_state, rng().expose().unwrap().to_vec());
    // Two layers, K and V, three committed rows of two values each. The
    // sentinel rows past the committed prefix are not part of the payload.
    assert_eq!(envelope.blobs.len(), 4);
    assert_eq!(envelope.payload_bytes(), 4 * 3 * 2 * 4);
    for blob in &envelope.blobs {
        let (values, _) = blob.bytes.as_chunks::<4>();
        assert!(
            values
                .iter()
                .all(|raw| f32::from_le_bytes(*raw).abs() < 500.0),
            "a sentinel row was exported"
        );
    }

    let decoded = decode_envelope(&bytes, &limits()).expect("decode");
    assert_eq!(decoded, envelope);
    assert_eq!(encode_envelope(&decoded, &limits()).unwrap(), bytes);
}

#[test]
fn restored_snapshot_in_fresh_resources_recaptures_to_the_identical_bytes() {
    let auth = authorization("snap-restore", false);
    let (envelope, bytes) = capture_bytes(auth.clone());

    // A second Provider: the restore must bind fresh resources, not reuse the
    // source's tensors.
    let target = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let restored_session = session("restored");
    let id = store
        .import_bound(
            restored_session.clone(),
            &bytes,
            &limits(),
            &destination("tenant-a"),
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        )
        .expect("compatible snapshot restores");

    let restored = kv.cache(&id).unwrap();
    assert_eq!(restored.lifecycle, KvCacheLifecycleState::Ready);
    assert_eq!(restored.layout.current_token_length, 3);
    assert_eq!(restored.layout.position_start, 7);
    assert_eq!(restored.layout.position_end_exclusive, 10);
    assert_eq!(store.state(&restored_session), Some(&envelope));

    // Re-capturing from the restored resources reproduces the snapshot, so the
    // committed rows, positions, identities and RNG state all came through.
    let recaptured =
        capture_kv_state(&target, restored, &rng(), auth, &limits()).expect("re-capture");
    assert_eq!(encode_envelope(&recaptured, &limits()).unwrap(), bytes);
}

#[test]
fn snapshot_with_a_non_f32_dtype_tag_is_refused_on_the_wire_even_with_a_valid_checksum() {
    let (envelope, bytes) = capture_bytes(authorization("snap-dtype", false));
    let body = body_of(&bytes);
    let offset = dtype_body_offset(&envelope);
    assert_eq!(body[offset], DTYPE_TAG_FLOAT32, "fixture precondition");

    for tag in (0u8..=255).filter(|tag| *tag != DTYPE_TAG_FLOAT32) {
        let mut forged = body.clone();
        forged[offset] = tag;
        assert_eq!(
            decode_envelope(&reseal(&forged), &limits()),
            Err(InferenceStateError::Malformed { field: "dtype" }),
            "dtype tag {tag} was accepted"
        );
    }

    // The same forged envelope is refused by the restore path before any
    // admission: no cache, no allocation, no published or consumed state.
    let mut forged = body;
    forged[offset] = 2;
    let forged = reseal(&forged);
    let target = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);
    let refused = session("non-f32");
    assert_eq!(
        store.import_bound(
            refused.clone(),
            &forged,
            &limits(),
            &destination("tenant-a"),
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        ),
        Err(InferenceStateError::Malformed { field: "dtype" })
    );
    assert_eq!(kv.caches().count(), 0);
    assert_eq!(memory.allocations().count(), 0);
    assert!(store.state(&refused).is_none());
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
}

#[test]
fn every_single_bit_flip_of_a_real_snapshot_is_refused_without_publication() {
    let (_, bytes) = capture_bytes(authorization("snap-flip", true));

    for index in 0..bytes.len() {
        for mask in [0x01u8, 0x80] {
            let mut corrupted = bytes.clone();
            corrupted[index] ^= mask;
            assert!(
                decode_envelope(&corrupted, &limits()).is_err(),
                "flip of byte {index} with mask {mask:#x} decoded"
            );

            let target = crate::reference_cpu::ReferenceCpuExecutor::new();
            let mut kv = KvCacheManager::new();
            let mut memory = MemoryManager::new(MemoryManagerConfig::default());
            let mut store = InferenceStateStore::new(1 << 20);
            let attempt = session("corrupted");
            assert!(
                store
                    .import_bound(
                        attempt.clone(),
                        &corrupted,
                        &limits(),
                        &destination("tenant-a"),
                        record("restore-template"),
                        RestoreTarget {
                            kv: &mut kv,
                            memory: &mut memory,
                            provider: &target,
                        },
                    )
                    .is_err(),
                "flip of byte {index} with mask {mask:#x} restored"
            );
            assert_eq!(kv.caches().count(), 0, "byte {index}");
            assert_eq!(memory.allocations().count(), 0, "byte {index}");
            assert!(store.state(&attempt).is_none(), "byte {index}");
            assert_eq!(store.reserved_bytes(), 0, "byte {index}");
            assert_eq!(store.consumed_envelope_count(), 0, "byte {index}");
        }
    }
}

#[test]
fn snapshot_restores_only_for_its_tenant_and_is_consumed_once() {
    let (_, bytes) = capture_bytes(authorization("snap-tenant", true));
    let target = crate::reference_cpu::ReferenceCpuExecutor::new();
    let mut kv = KvCacheManager::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let mut store = InferenceStateStore::new(1 << 20);

    // A different tenant is refused before any binding, and the refusal does
    // not spend the single-use envelope.
    let other = session("other-tenant");
    assert_eq!(
        store.import_bound(
            other.clone(),
            &bytes,
            &limits(),
            &destination("tenant-b"),
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        ),
        Err(InferenceStateError::Unauthorized {
            reason: "tenant mismatch"
        })
    );
    assert_eq!(kv.caches().count(), 0);
    assert_eq!(memory.allocations().count(), 0);
    assert!(store.state(&other).is_none());
    assert_eq!(store.consumed_envelope_count(), 0);

    // The owning tenant restores it once.
    let owner = session("owner");
    store
        .import_bound(
            owner.clone(),
            &bytes,
            &limits(),
            &destination("tenant-a"),
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        )
        .expect("owning tenant restores the snapshot");
    assert_eq!(kv.caches().count(), 1);
    assert_eq!(store.consumed_envelope_count(), 1);

    // Reuse of the same envelope is a replay: nothing is bound or published.
    let replay = session("replay");
    assert_eq!(
        store.import_bound(
            replay.clone(),
            &bytes,
            &limits(),
            &destination("tenant-a"),
            record("restore-template"),
            RestoreTarget {
                kv: &mut kv,
                memory: &mut memory,
                provider: &target,
            },
        ),
        Err(InferenceStateError::Replayed)
    );
    assert_eq!(kv.caches().count(), 1);
    assert!(store.state(&replay).is_none());
    assert!(store.state(&owner).is_some());
}
