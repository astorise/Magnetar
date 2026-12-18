use magnetar_runtime::PrefixCachePrivacyPolicy;
use magnetar_runtime::{
    AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, AdapterSetId, ComputeDType,
    FallbackClass, GenerationModelReference, KvCache, KvCacheCompatibility, KvCacheId,
    KvCacheLayoutMetadata, KvCachePolicy, KvCacheResidency, KvCacheScope, KvCacheSharingPolicy,
    MemoryAllocationClass, MemoryAllocationState, MemoryManagerConfig, ModelArtifactId,
    ModelArtifactKind, ModelDigest, ModelName, ModelRevision, PrefixCacheBackingKvCache,
    PrefixCacheCompatibility, PrefixCacheEntry, PrefixCacheEntryId, PrefixCacheError,
    PrefixCacheFingerprint, PrefixCacheLifecycleState, PrefixCacheLookupRequest,
    PrefixCacheMatchKind, PrefixCacheObservationKind, PrefixCachePolicy, PrefixCacheSharingPolicy,
    PrefixFingerprint, ProviderBinding, ResourceAffinity, Runtime, RuntimeConfig, TokenizerId,
};

fn model_reference(name: &str) -> GenerationModelReference {
    GenerationModelReference::ModelArtifact(ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        ModelName::new(name).unwrap(),
        ModelRevision::new("r1").unwrap(),
        ModelDigest::parse(
            "sha256:0000000000000000000000000000000000000000000000000000000000000001",
        )
        .unwrap(),
    ))
}

fn compatibility() -> PrefixCacheCompatibility {
    let mut compatibility = PrefixCacheCompatibility::new(
        model_reference("prefix-model"),
        TokenizerId::new("prefix-tokenizer").unwrap(),
    );
    compatibility.model_revision = Some("r1".into());
    compatibility.tokenizer_revision = Some("tok-r1".into());
    compatibility.template = Some("chat-v1".into());
    compatibility.position_encoding = Some("rope-v1".into());
    compatibility
}

fn fingerprint(tokens: &[u32]) -> PrefixCacheFingerprint {
    PrefixCacheFingerprint::from_validated_tokens(
        tokens,
        "prefix-model-r1",
        &TokenizerId::new("prefix-tokenizer").unwrap(),
    )
}

fn kv_cache() -> KvCache {
    let tokenizer = TokenizerId::new("prefix-tokenizer").unwrap();
    let mut cache = KvCache::new(
        KvCacheId::new("temporary-cache-id").unwrap(),
        KvCacheScope::RuntimeCache,
        magnetar_runtime::KvCacheCompatibility::new(
            model_reference("prefix-model"),
            tokenizer.clone(),
        )
        .with_prefix_fingerprint(PrefixFingerprint::from_tokens(
            &[1, 2, 3],
            "prefix-model-r1",
            &tokenizer,
        )),
        KvCacheLayoutMetadata::contiguous(2, 4, 8, 16, ComputeDType::Float16),
    );
    cache.policy = KvCachePolicy {
        sharing: KvCacheSharingPolicy::AllowReadOnlySealed,
        ..KvCachePolicy::default()
    };
    cache
}

fn create_backing(runtime: &mut Runtime) -> KvCacheId {
    let kv = runtime.create_kv_cache(kv_cache()).unwrap();
    runtime.prefill_kv_cache_completed(&kv, 3).unwrap();
    runtime.seal_kv_cache(&kv).unwrap();
    kv
}

fn create_provider_backing(runtime: &mut Runtime) -> KvCacheId {
    let kv = runtime
        .create_kv_cache(kv_cache().with_residency(KvCacheResidency::provider_owned(
            ProviderBinding::new("provider-a"),
        )))
        .unwrap();
    runtime.prefill_kv_cache_completed(&kv, 3).unwrap();
    runtime.seal_kv_cache(&kv).unwrap();
    kv
}

fn prefix_entry(runtime: &Runtime, kv: &KvCacheId) -> PrefixCacheEntry {
    let backing = PrefixCacheBackingKvCache::from_kv_cache(runtime.kv_cache(kv).unwrap());
    let mut entry = PrefixCacheEntry::new(
        PrefixCacheEntryId::new("placeholder").unwrap(),
        fingerprint(&[1, 2, 3]),
        compatibility(),
        backing,
    );
    entry.owner = Some("owner-a".into());
    entry.sharing = PrefixCacheSharingPolicy::PrivateOnly;
    entry.position_end_exclusive = 3;
    entry
}

fn lookup_request(tokens: &[u32]) -> PrefixCacheLookupRequest {
    PrefixCacheLookupRequest {
        fingerprint: fingerprint(tokens),
        compatibility: compatibility(),
        requested_prefix_token_length: tokens.len() as u32,
        session: None,
        owner: Some("owner-a".into()),
        tenant: None,
        affinity: None,
        allow_partial: false,
    }
}

#[test]
fn prefix_cache_entry_id_is_runtime_issued_opaque_and_not_authority() {
    assert!(PrefixCacheEntryId::new("client-prefix").is_ok());
    assert!(PrefixCacheEntryId::new("provider:0x1234").is_err());
    assert!(PrefixCacheEntryId::new("device-prefix").is_err());

    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let id = runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();

    assert!(id.as_str().starts_with("prefix-cache-"));
    assert!(matches!(
        runtime.prefix_cache_entry(&PrefixCacheEntryId::new("prefix-cache-999").unwrap()),
        Err(PrefixCacheError::PrefixEntryNotFound)
    ));
}

#[test]
fn prefix_cache_exact_hit_miss_and_partial_hit_are_distinct() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();

    let exact = runtime.lookup_prefix_cache(&lookup_request(&[1, 2, 3]));
    assert_eq!(exact.kind, PrefixCacheMatchKind::ExactPrefixHit);
    assert_eq!(exact.reusable_prefix_token_length, 3);

    let miss = runtime.lookup_prefix_cache(&lookup_request(&[4, 5, 6]));
    assert_eq!(miss.kind, PrefixCacheMatchKind::Miss);

    let mut partial = lookup_request(&[4, 5, 6, 7]);
    partial.allow_partial = true;
    let partial = runtime.lookup_prefix_cache(&partial);
    assert_eq!(partial.kind, PrefixCacheMatchKind::PartialPrefixHit);
    assert_eq!(partial.reusable_prefix_token_length, 3);
}

#[test]
fn prefix_cache_validates_model_tokenizer_template_position_and_affinity() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let id = runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();

    runtime
        .validate_prefix_cache_reuse(&id, &lookup_request(&[1, 2, 3]))
        .unwrap();

    let mut wrong_model = lookup_request(&[1, 2, 3]);
    wrong_model.compatibility.model = model_reference("other-model");
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&id, &wrong_model),
        Err(PrefixCacheError::PrefixModelMismatch)
    ));

    let mut wrong_tokenizer = lookup_request(&[1, 2, 3]);
    wrong_tokenizer.compatibility.tokenizer = TokenizerId::new("other-tokenizer").unwrap();
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&id, &wrong_tokenizer),
        Err(PrefixCacheError::PrefixTokenizerMismatch)
    ));

    let mut wrong_template = lookup_request(&[1, 2, 3]);
    wrong_template.compatibility.template = Some("chat-v2".into());
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&id, &wrong_template),
        Err(PrefixCacheError::PrefixTemplateMismatch)
    ));

    let mut wrong_position = lookup_request(&[1, 2, 3]);
    wrong_position.compatibility.position_encoding = Some("rope-v2".into());
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&id, &wrong_position),
        Err(PrefixCacheError::PrefixPositionMismatch)
    ));

    let provider_kv = create_provider_backing(&mut runtime);
    let provider_entry = runtime
        .create_prefix_cache_entry(
            prefix_entry(&runtime, &provider_kv),
            &PrefixCachePolicy::default(),
        )
        .unwrap();
    let mut wrong_affinity = lookup_request(&[1, 2, 3]);
    wrong_affinity.affinity = Some(
        ResourceAffinity::new(FallbackClass::ProviderPinned)
            .with_provider(ProviderBinding::new("provider-b")),
    );
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&provider_entry, &wrong_affinity),
        Err(PrefixCacheError::PrefixResourceAffinityConflict)
    ));
}

#[test]
fn prefix_cache_denies_cross_owner_sharing_by_default_and_redacts_observations() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let id = runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();

    let mut other_owner = lookup_request(&[1, 2, 3]);
    other_owner.owner = Some("owner-b".into());
    assert!(matches!(
        runtime.validate_prefix_cache_reuse(&id, &other_owner),
        Err(PrefixCacheError::PrefixSharingDenied)
    ));

    assert!(
        runtime
            .prefix_caches()
            .observations()
            .iter()
            .all(|event| !event.raw_prompt_available
                && !event.raw_token_sequence_available
                && !event.raw_kv_cache_available)
    );
    assert!(
        runtime
            .prefix_caches()
            .observations()
            .iter()
            .any(|event| event.kind == PrefixCacheObservationKind::PolicyDeniedHit)
    );
}

#[test]
fn prefix_cache_tracks_memory_and_backing_kv_cache_lifecycle() {
    let mut runtime = Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(4096),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let kv = create_backing(&mut runtime);
    let id = runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();
    let allocation = runtime.allocate_prefix_cache_memory(&id).unwrap();
    let allocated = runtime
        .memory()
        .allocations()
        .find(|item| item.id == allocation)
        .unwrap();

    assert_eq!(allocated.request.class, MemoryAllocationClass::PrefixCache);
    runtime.release_kv_cache(&kv).unwrap();
    assert_eq!(
        runtime.prefix_cache_entry(&id).unwrap().lifecycle,
        PrefixCacheLifecycleState::Released
    );

    let released = runtime
        .memory()
        .allocations()
        .find(|item| item.id == allocation)
        .unwrap();
    assert_eq!(released.state, MemoryAllocationState::Active);
}

#[test]
fn inference_api_prefix_cache_policy_covers_scope_sharing_ttl_budget_privacy_reuse() {
    let policy = PrefixCachePolicy {
        enabled: true,
        allow_partial_reuse: true,
        require_sealed_kv_cache_for_sharing: true,
        sharing: PrefixCacheSharingPolicy::SessionLocal,
        privacy: PrefixCachePrivacyPolicy::default(),
        max_memory_bytes: Some(1 << 20),
        max_prefix_tokens: Some(1024),
        ttl_millis: Some(60_000),
        idle_ttl_millis: Some(5_000),
        persist_after_session_close: false,
    };
    assert!(policy.enabled);
    assert!(policy.allow_partial_reuse);
    assert_eq!(policy.sharing, PrefixCacheSharingPolicy::SessionLocal);
    assert_eq!(policy.ttl_millis, Some(60_000));
}

/// A prefix written in one KV precision is not reused by a request in
/// another (`quantize-kv-history` 1.3): the lookup is an incompatible hit
/// naming the precision and reuses nothing, while the same precision reuses
/// the entry.
#[test]
fn prefix_cache_does_not_reuse_a_prefix_across_kv_precisions() {
    let quantized = Some("turboquant-kv:k=tq4,v=tq4".to_string());
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let mut written = prefix_entry(&runtime, &kv);
    written.compatibility.quantization_mode = quantized.clone();
    runtime
        .create_prefix_cache_entry(written, &PrefixCachePolicy::default())
        .unwrap();

    let mut same = lookup_request(&[1, 2, 3]);
    same.compatibility.quantization_mode = quantized;
    let reused = runtime.lookup_prefix_cache(&same);
    assert_eq!(reused.kind, PrefixCacheMatchKind::ExactPrefixHit);
    assert_eq!(reused.reusable_prefix_token_length, 3);

    // The f32 request: the entry's history is quantized, so it is refused.
    let refused = runtime.lookup_prefix_cache(&lookup_request(&[1, 2, 3]));
    assert_eq!(refused.kind, PrefixCacheMatchKind::IncompatibleHit);
    assert_eq!(
        refused.error,
        Some(PrefixCacheError::PrefixKvPrecisionMismatch)
    );
    assert_eq!(refused.reusable_prefix_token_length, 0);
}

fn adapter_set(digest_nibble: char) -> AdapterSetId {
    let digest =
        AdapterDigest::parse(format!("sha256:{}", digest_nibble.to_string().repeat(64))).unwrap();
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").unwrap(),
        AdapterRevision::new("r1").unwrap(),
        digest,
    )])
}

/// Same tokens, model, tokenizer and template, but a different adapter set:
/// the lookup is a safe miss, and reuses nothing. An absent adapter set and
/// the empty adapter set are the same scope and do reuse.
#[test]
fn prefix_cache_adapter_mismatch_is_a_safe_miss() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let mut written = prefix_entry(&runtime, &kv);
    written.compatibility.adapter = Some(adapter_set('a'));
    runtime
        .create_prefix_cache_entry(written, &PrefixCachePolicy::default())
        .unwrap();

    let mut same_adapter = lookup_request(&[1, 2, 3]);
    same_adapter.compatibility.adapter = Some(adapter_set('a'));
    let reused = runtime.lookup_prefix_cache(&same_adapter);
    assert_eq!(reused.kind, PrefixCacheMatchKind::ExactPrefixHit);
    assert_eq!(reused.reusable_prefix_token_length, 3);

    let mut other_adapter = lookup_request(&[1, 2, 3]);
    other_adapter.compatibility.adapter = Some(adapter_set('b'));
    let refused = runtime.lookup_prefix_cache(&other_adapter);
    assert_eq!(refused.kind, PrefixCacheMatchKind::IncompatibleHit);
    assert_eq!(refused.error, Some(PrefixCacheError::PrefixAdapterMismatch));
    assert_eq!(refused.reusable_prefix_token_length, 0);

    // The base model (no adapter) must not reuse adapter-specific history.
    let refused_base = runtime.lookup_prefix_cache(&lookup_request(&[1, 2, 3]));
    assert_eq!(refused_base.kind, PrefixCacheMatchKind::IncompatibleHit);
    assert_eq!(
        refused_base.error,
        Some(PrefixCacheError::PrefixAdapterMismatch)
    );
    assert_eq!(refused_base.reusable_prefix_token_length, 0);

    let mut empty_set = lookup_request(&[1, 2, 3]);
    empty_set.compatibility.adapter = Some(AdapterSetId::empty());
    let mut empty_entry_runtime = Runtime::initialize(RuntimeConfig::default());
    let empty_kv = create_backing(&mut empty_entry_runtime);
    empty_entry_runtime
        .create_prefix_cache_entry(
            prefix_entry(&empty_entry_runtime, &empty_kv),
            &PrefixCachePolicy::default(),
        )
        .unwrap();
    assert_eq!(
        empty_entry_runtime.lookup_prefix_cache(&empty_set).kind,
        PrefixCacheMatchKind::ExactPrefixHit
    );
}

/// A tenant-scoped entry is refused for a request from another tenant with the
/// same tokens. The denial names no entry identity, so the other tenant
/// learns nothing about the cached scope.
#[test]
fn prefix_cache_tenant_scope_mismatch_is_a_safe_miss_without_entry_identity() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let kv = create_backing(&mut runtime);
    let mut written = prefix_entry(&runtime, &kv);
    written.sharing = PrefixCacheSharingPolicy::Tenant;
    written.tenant = Some("tenant-a".into());
    runtime
        .create_prefix_cache_entry(written, &PrefixCachePolicy::default())
        .unwrap();

    let mut same_tenant = lookup_request(&[1, 2, 3]);
    same_tenant.owner = Some("owner-b".into());
    same_tenant.tenant = Some("tenant-a".into());
    let reused = runtime.lookup_prefix_cache(&same_tenant);
    assert_eq!(reused.kind, PrefixCacheMatchKind::ExactPrefixHit);

    let mut other_tenant = lookup_request(&[1, 2, 3]);
    other_tenant.owner = Some("owner-b".into());
    other_tenant.tenant = Some("tenant-b".into());
    let refused = runtime.lookup_prefix_cache(&other_tenant);
    assert_eq!(refused.kind, PrefixCacheMatchKind::PolicyDeniedHit);
    assert_eq!(refused.error, Some(PrefixCacheError::PrefixSharingDenied));
    assert_eq!(refused.entry, None);
    assert_eq!(refused.reusable_prefix_token_length, 0);
}

/// The KV cache and the prefix cache decide adapter reuse by the same scope:
/// an absent adapter set and the empty set are one scope, and every other
/// distinct set is its own. For every written/requested pair, both
/// compatibility checks accept exactly when the scopes agree.
#[test]
fn kv_and_prefix_compatibility_share_one_adapter_scope() {
    let adapter = |nibble: char| {
        let digest =
            AdapterDigest::parse(format!("sha256:{}", nibble.to_string().repeat(64))).unwrap();
        Some(AdapterSetId::from_adapters([AdapterArtifactId::new(
            AdapterName::new("lora-a").unwrap(),
            AdapterRevision::new("r1").unwrap(),
            digest,
        )]))
    };
    let scopes = [
        None,
        Some(AdapterSetId::empty()),
        adapter('a'),
        adapter('b'),
    ];
    let scope =
        |set: &Option<AdapterSetId>| set.clone().filter(|set| *set != AdapterSetId::empty());
    let kv = |set: &Option<AdapterSetId>| {
        let mut compat = KvCacheCompatibility::new(
            model_reference("prefix-model"),
            TokenizerId::new("prefix-tokenizer").unwrap(),
        );
        compat.adapter = set.clone();
        compat
    };
    for written in &scopes {
        for requested in &scopes {
            let mut prefix_written = compatibility();
            prefix_written.adapter = written.clone();
            let mut prefix_requested = compatibility();
            prefix_requested.adapter = requested.clone();
            let prefix_ok = prefix_written.validate_reuse(&prefix_requested).is_ok();
            let kv_ok = kv(written).validate_reuse(&kv(requested)).is_ok();
            let expected = scope(written) == scope(requested);
            assert_eq!(
                prefix_ok, expected,
                "prefix: written {written:?}, requested {requested:?}"
            );
            assert_eq!(
                kv_ok, expected,
                "kv: written {written:?}, requested {requested:?}"
            );
        }
    }
}

#[test]
fn bounded_prefix_index_evicts_the_lru_entry_and_releases_its_memory() {
    let mut runtime = Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(4096),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    });
    runtime.set_prefix_cache_max_entries(Some(std::num::NonZeroUsize::new(1).unwrap()));
    let kv = create_backing(&mut runtime);
    let mut first = prefix_entry(&runtime, &kv);
    first.last_used_at_millis = 1;
    let first_id = runtime
        .create_prefix_cache_entry(first, &PrefixCachePolicy::default())
        .unwrap();
    let first_allocation = runtime.allocate_prefix_cache_memory(&first_id).unwrap();

    let mut second = prefix_entry(&runtime, &kv);
    second.fingerprint = fingerprint(&[1, 2]);
    second.prefix_token_length = 2;
    second.last_used_at_millis = 2;
    let second_id = runtime
        .create_prefix_cache_entry(second, &PrefixCachePolicy::default())
        .unwrap();

    assert_eq!(
        runtime.prefix_cache_entry(&first_id).unwrap().lifecycle,
        PrefixCacheLifecycleState::Evicted
    );
    assert_eq!(
        runtime.prefix_cache_entry(&second_id).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
    let released = runtime
        .memory()
        .allocations()
        .find(|item| item.id == first_allocation)
        .unwrap();
    assert_eq!(released.state, MemoryAllocationState::Released);
}

#[test]
fn refused_prefix_admission_keeps_the_victim_and_its_memory_reachable() {
    let mut runtime = Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(4096),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let kv = create_backing(&mut runtime);
    let ready_id = runtime
        .create_prefix_cache_entry(prefix_entry(&runtime, &kv), &PrefixCachePolicy::default())
        .unwrap();
    let ready_allocation = runtime.allocate_prefix_cache_memory(&ready_id).unwrap();
    let mut invalid = prefix_entry(&runtime, &kv);
    invalid.fingerprint = fingerprint(&[1, 2]);
    invalid.prefix_token_length = 2;
    let invalid_id = runtime
        .create_prefix_cache_entry(invalid, &PrefixCachePolicy::default())
        .unwrap();
    runtime.invalidate_prefix_cache_entry(&invalid_id).unwrap();

    runtime.set_prefix_cache_max_entries(Some(std::num::NonZeroUsize::new(1).unwrap()));
    let mut overflow = prefix_entry(&runtime, &kv);
    overflow.fingerprint = fingerprint(&[4, 5]);
    overflow.prefix_token_length = 2;
    assert_eq!(
        runtime.create_prefix_cache_entry(overflow, &PrefixCachePolicy::default()),
        Err(PrefixCacheError::PrefixMemoryPressure)
    );

    assert_eq!(
        runtime.prefix_cache_entry(&ready_id).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
    let allocation = runtime
        .memory()
        .allocations()
        .find(|item| item.id == ready_allocation)
        .unwrap();
    assert_eq!(allocation.state, MemoryAllocationState::Active);
    // The handle still works: releasing the entry frees its memory.
    runtime.set_prefix_cache_max_entries(None);
    runtime.evict_prefix_cache_entry(&ready_id).unwrap();
    let allocation = runtime
        .memory()
        .allocations()
        .find(|item| item.id == ready_allocation)
        .unwrap();
    assert_eq!(allocation.state, MemoryAllocationState::Released);
}

#[test]
fn a_failed_victim_release_admits_nothing_and_still_releases_the_other_victims() {
    let mut runtime = Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(4096),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let kv = create_backing(&mut runtime);
    // Three reusable entries, each with its memory; the first one used is the
    // first victim in eviction order.
    let token_sets: [&[u32]; 3] = [&[1], &[1, 2], &[1, 2, 3]];
    let mut allocations = Vec::new();
    for (index, tokens) in token_sets.iter().enumerate() {
        let mut entry = prefix_entry(&runtime, &kv);
        entry.fingerprint = fingerprint(tokens);
        entry.prefix_token_length = tokens.len() as u32;
        entry.last_used_at_millis = index as u64 + 1;
        let id = runtime
            .create_prefix_cache_entry(entry, &PrefixCachePolicy::default())
            .unwrap();
        allocations.push(runtime.allocate_prefix_cache_memory(&id).unwrap());
    }
    // Break the first victim's release: its allocation is released behind the
    // index's back, so the runtime's own release of it fails.
    runtime.memory_mut().release(allocations[0]).unwrap();

    runtime.set_prefix_cache_max_entries(Some(std::num::NonZeroUsize::new(1).unwrap()));
    let mut overflow = prefix_entry(&runtime, &kv);
    overflow.fingerprint = fingerprint(&[4, 5]);
    overflow.prefix_token_length = 2;
    assert_eq!(
        runtime.create_prefix_cache_entry(overflow, &PrefixCachePolicy::default()),
        Err(PrefixCacheError::PrefixAllocationFailed)
    );

    // Nothing is admitted: the refused entry is not in the index.
    let reusable = runtime
        .prefix_caches()
        .entries()
        .filter(|entry| {
            matches!(
                entry.lifecycle,
                PrefixCacheLifecycleState::Ready
                    | PrefixCacheLifecycleState::Sealed
                    | PrefixCacheLifecycleState::Active
                    | PrefixCacheLifecycleState::Stale
            )
        })
        .count();
    assert_eq!(reusable, 0, "a refused admission must insert no entry");

    // Every other victim still gives its memory back.
    for allocation in &allocations[1..] {
        let state = runtime
            .memory()
            .allocations()
            .find(|item| item.id == *allocation)
            .unwrap()
            .state;
        assert_eq!(state, MemoryAllocationState::Released);
    }
}
