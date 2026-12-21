use magnetar_runtime::{
    ComputeDType, DeviceBinding, DeviceId, FallbackClass, GenerationModelReference,
    GenerationParameters, GenerationTokenizerReference, KvCache, KvCacheCompatibility,
    KvCacheError, KvCacheId, KvCacheLayoutMetadata, KvCacheLifecycleState, KvCacheObservationKind,
    KvCachePageMetadata, KvCachePolicy, KvCacheResidency, KvCacheRetentionPolicy, KvCacheScope,
    KvCacheSharingPolicy, KvTenantId, MemoryAllocationClass, MemoryAllocationState,
    MemoryManagerConfig, MemoryPlacement, ModelArtifactId, ModelArtifactKind, ModelDigest,
    ModelInstanceId, ModelName, ModelRevision, PrefixCacheBackingKvCache, PrefixCacheCompatibility,
    PrefixCacheEntry, PrefixCacheEntryId, PrefixCacheFingerprint, PrefixCacheLifecycleState,
    PrefixCachePolicy, PrefixCacheSharingPolicy, PrefixFingerprint, ProviderBinding,
    ResourceAffinity, Runtime, RuntimeConfig, SessionCreationRequest, SessionMemoryBudget,
    SessionPolicy, SpecialToken, SpecialTokenKind, TokenIdRange, TokenizerArtifactId,
    TokenizerFamily, TokenizerId, TokenizerMetadata, TokenizerRevision,
};
use std::collections::BTreeSet;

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

fn compatibility() -> KvCacheCompatibility {
    let tokenizer = TokenizerId::new("kv-tokenizer").unwrap();
    KvCacheCompatibility::new(model_reference("kv-model"), tokenizer.clone())
        .with_prefix_fingerprint(PrefixFingerprint::from_tokens(
            &[1, 2, 3],
            "kv-model-r1",
            &tokenizer,
        ))
}

fn tokenizer_reference() -> GenerationTokenizerReference {
    GenerationTokenizerReference {
        tokenizer_id: TokenizerId::new("kv-tokenizer").unwrap(),
        metadata: TokenizerMetadata {
            id: TokenizerId::new("kv-tokenizer").unwrap(),
            artifact: TokenizerArtifactId::new("kv-tokenizer-artifact").unwrap(),
            digest: ModelDigest::parse(
                "sha256:0000000000000000000000000000000000000000000000000000000000000001",
            )
            .unwrap(),
            revision: TokenizerRevision::new("r1").unwrap(),
            family: TokenizerFamily::new("fixture").unwrap(),
            vocabulary_size: 512,
            added_token_count: 2,
            token_id_range: TokenIdRange::new(0, 1024),
            model_max_length: Some(256),
            special_tokens: vec![
                SpecialToken::new(SpecialTokenKind::Bos, "<s>", 0),
                SpecialToken::new(SpecialTokenKind::Eos, "</s>", 256),
            ],
            additional_special_tokens: Vec::new(),
            byte_fallback: true,
            normalization: Some("identity".into()),
            pre_tokenizer: Some("bytes".into()),
            supports_offsets: true,
            supports_token_type_ids: true,
            supports_browser: true,
        },
    }
}

fn session_creation_request() -> SessionCreationRequest {
    SessionCreationRequest {
        model: model_reference("kv-model"),
        tokenizer: tokenizer_reference(),
        generation_defaults: GenerationParameters::default(),
        policy: SessionPolicy::default(),
        memory: SessionMemoryBudget::default(),
        allowed_capabilities: BTreeSet::new(),
        correlation_id: None,
        created_at_millis: 0,
    }
}

fn cache(scope: KvCacheScope) -> KvCache {
    KvCache::new(
        KvCacheId::new("temporary-cache-id").unwrap(),
        scope,
        compatibility(),
        KvCacheLayoutMetadata::contiguous(2, 4, 8, 16, ComputeDType::Float16),
    )
}

fn prefix_cache_compatibility() -> PrefixCacheCompatibility {
    PrefixCacheCompatibility::new(
        model_reference("kv-model"),
        TokenizerId::new("kv-tokenizer").unwrap(),
    )
}

fn prefix_cache_fingerprint(tokens: &[u32]) -> PrefixCacheFingerprint {
    PrefixCacheFingerprint::from_validated_tokens(
        tokens,
        "kv-model-r1",
        &TokenizerId::new("kv-tokenizer").unwrap(),
    )
}

fn session_prefix_entry(
    runtime: &Runtime,
    cache: &KvCacheId,
    session: magnetar_runtime::InferenceSessionId,
) -> PrefixCacheEntry {
    let mut entry = PrefixCacheEntry::new(
        PrefixCacheEntryId::new("placeholder").unwrap(),
        prefix_cache_fingerprint(&[1, 2, 3]),
        prefix_cache_compatibility(),
        PrefixCacheBackingKvCache::from_kv_cache(runtime.kv_cache(cache).unwrap()),
    )
    .with_session(session);
    entry.owner = Some("owner-a".into());
    entry.sharing = PrefixCacheSharingPolicy::SessionLocal;
    entry.position_end_exclusive = 3;
    entry
}

#[test]
fn kv_cache_id_is_runtime_owned_opaque_and_not_authority() {
    assert!(KvCacheId::new("client-cache").is_ok());
    assert!(KvCacheId::new("provider:0x1234").is_err());
    assert!(KvCacheId::new("device-cache").is_err());

    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let id = runtime
        .create_kv_cache(cache(KvCacheScope::Operation))
        .unwrap();

    assert!(id.as_str().starts_with("kv-cache-"));
    assert!(matches!(
        runtime.kv_cache(&KvCacheId::new("kv-cache-999").unwrap()),
        Err(KvCacheError::CacheNotFound)
    ));
}

#[test]
fn kv_cache_lifecycle_prefill_decode_seal_and_eviction_are_enforced() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let id = runtime
        .create_kv_cache(cache(KvCacheScope::Session))
        .unwrap();

    runtime.prefill_kv_cache_completed(&id, 3).unwrap();
    assert_eq!(
        runtime.kv_cache(&id).unwrap().lifecycle,
        KvCacheLifecycleState::Ready
    );

    runtime.append_decode_kv_cache(&id, 1).unwrap();
    assert_eq!(
        runtime.kv_cache(&id).unwrap().layout.current_token_length,
        4
    );

    runtime.seal_kv_cache(&id).unwrap();
    assert!(matches!(
        runtime.append_decode_kv_cache(&id, 1),
        Err(KvCacheError::CacheSealed)
    ));

    runtime.evict_kv_cache(&id).unwrap();
    assert_eq!(
        runtime.kv_cache(&id).unwrap().lifecycle,
        KvCacheLifecycleState::Evicted
    );
}

#[test]
fn kv_cache_reuse_validates_model_tokenizer_prompt_and_affinity() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let mut created = cache(KvCacheScope::RuntimeCache);
    created.policy.sharing = KvCacheSharingPolicy::AllowReadOnlySealed;
    let id = runtime.create_kv_cache(created).unwrap();
    runtime.prefill_kv_cache_completed(&id, 3).unwrap();

    runtime
        .validate_kv_cache_reuse(&id, &compatibility(), None)
        .unwrap();

    let wrong_model = KvCacheCompatibility::new(
        model_reference("other-model"),
        TokenizerId::new("kv-tokenizer").unwrap(),
    );
    assert!(matches!(
        runtime.validate_kv_cache_reuse(&id, &wrong_model, None),
        Err(KvCacheError::CacheModelMismatch)
    ));

    let provider_affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new("provider-a"));
    let provider_cache = cache(KvCacheScope::ModelInstance).with_residency(
        KvCacheResidency::provider_owned(ProviderBinding::new("provider-a")),
    );
    let provider_cache_id = runtime.create_kv_cache(provider_cache).unwrap();
    runtime
        .prefill_kv_cache_completed(&provider_cache_id, 1)
        .unwrap();
    runtime
        .validate_kv_cache_reuse(
            &provider_cache_id,
            &compatibility(),
            Some(&provider_affinity),
        )
        .unwrap();

    let other_affinity = ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new("provider-b"));
    assert!(matches!(
        runtime.validate_kv_cache_reuse(
            &provider_cache_id,
            &compatibility(),
            Some(&other_affinity)
        ),
        Err(KvCacheError::CacheProviderMismatch)
    ));
}

#[test]
fn kv_cache_reuse_rejects_incompatible_declared_model_and_attention_metadata() {
    let mut declared = compatibility();
    declared.model_architecture = Some("component-v1".into());
    declared.model_revision = Some("revision-1".into());
    declared.tokenizer_vocabulary_size = 512;
    declared.attention_implementation = Some("attention-a".into());
    let mut created = cache(KvCacheScope::RuntimeCache);
    created.compatibility = declared.clone();
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let id = runtime.create_kv_cache(created).unwrap();
    runtime.prefill_kv_cache_completed(&id, 1).unwrap();
    runtime
        .validate_kv_cache_reuse(&id, &declared, None)
        .unwrap();

    for (name, requested, expected) in [
        (
            "architecture",
            {
                let mut value = declared.clone();
                value.model_architecture = Some("component-v2".into());
                value
            },
            KvCacheError::CacheModelMismatch,
        ),
        (
            "missing architecture",
            {
                let mut value = declared.clone();
                value.model_architecture = None;
                value
            },
            KvCacheError::CacheModelMismatch,
        ),
        (
            "revision",
            {
                let mut value = declared.clone();
                value.model_revision = Some("revision-2".into());
                value
            },
            KvCacheError::CacheModelMismatch,
        ),
        (
            "vocabulary",
            {
                let mut value = declared.clone();
                value.tokenizer_vocabulary_size = 513;
                value
            },
            KvCacheError::CacheTokenizerMismatch,
        ),
        (
            "unknown vocabulary",
            {
                let mut value = declared.clone();
                value.tokenizer_vocabulary_size = 0;
                value
            },
            KvCacheError::CacheTokenizerMismatch,
        ),
        (
            "attention",
            {
                let mut value = declared.clone();
                value.attention_implementation = Some("attention-b".into());
                value
            },
            KvCacheError::CacheLayoutMismatch,
        ),
    ] {
        assert_eq!(
            runtime.validate_kv_cache_reuse(&id, &requested, None),
            Err(expected),
            "accepted {name}"
        );
    }
}

#[test]
fn kv_cache_memory_uses_memory_manager_kv_class_and_tracks_allocation() {
    let mut runtime = Runtime::initialize(RuntimeConfig {
        memory: MemoryManagerConfig {
            max_runtime_bytes: Some(4096),
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let id = runtime
        .create_kv_cache(cache(KvCacheScope::Operation))
        .unwrap();
    let allocation = runtime.allocate_kv_cache_memory(&id).unwrap();
    let allocated = runtime
        .memory()
        .allocations()
        .find(|item| item.id == allocation)
        .unwrap();

    assert_eq!(allocated.request.class, MemoryAllocationClass::KvCache);
    assert_eq!(
        runtime.kv_cache(&id).unwrap().residency.memory_allocation,
        Some(allocation)
    );

    runtime.prefill_kv_cache_completed(&id, 1).unwrap();
    runtime.evict_kv_cache(&id).unwrap();
    let released = runtime
        .memory()
        .allocations()
        .find(|item| item.id == allocation)
        .unwrap();
    assert_eq!(released.state, MemoryAllocationState::Released);
}

#[test]
fn kv_cache_layout_supports_paged_and_quantized_metadata_without_requiring_pages() {
    let page = KvCachePageMetadata {
        page_size_tokens: 16,
        page_count: 4,
        occupied_pages: 1,
        reusable_free_pages: 3,
        prefix_shared_pages: 0,
    };
    let layout = KvCacheLayoutMetadata::contiguous(2, 4, 8, 64, ComputeDType::Float16)
        .with_paged_metadata(page.clone());

    assert_eq!(layout.page, Some(page));
    assert_eq!(layout.token_capacity, 64);
}

#[test]
fn kv_cache_policy_redacts_observability_and_denies_sharing_by_default() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let id = runtime
        .create_kv_cache(cache(KvCacheScope::RuntimeCache))
        .unwrap();
    runtime.prefill_kv_cache_completed(&id, 1).unwrap();
    runtime.seal_kv_cache(&id).unwrap();

    assert!(matches!(
        runtime.validate_kv_cache_reuse(&id, &compatibility(), None),
        Err(KvCacheError::CacheSharingDenied)
    ));
    assert!(
        runtime
            .kv_cache_observations()
            .iter()
            .all(|event| !event.raw_prompt_available
                && !event.raw_cache_available
                && !event.raw_provider_handle_available)
    );
    assert!(
        runtime
            .kv_cache_observations()
            .iter()
            .any(|event| event.kind == KvCacheObservationKind::SharingDenied)
    );
}

#[test]
fn kv_cache_session_policy_can_release_or_retain_on_close() {
    let mut cache = cache(KvCacheScope::Session);
    cache.policy = KvCachePolicy {
        retention: KvCacheRetentionPolicy::ReleaseOnSessionClose,
        ..KvCachePolicy::default()
    };
    assert_eq!(
        cache.policy.retention,
        KvCacheRetentionPolicy::ReleaseOnSessionClose
    );
}

/// A session-scoped source that releases with its session, forked for a
/// tenant. Returns the source and its fork.
fn session_source_with_fork(
    runtime: &mut Runtime,
    session: &magnetar_runtime::InferenceSessionId,
) -> (KvCacheId, KvCacheId) {
    let tenant = KvTenantId::new("tenant-a").unwrap();
    let mut source = cache(KvCacheScope::Session).with_session(session.clone());
    source.policy = KvCachePolicy {
        retention: KvCacheRetentionPolicy::ReleaseOnSessionClose,
        sharing: KvCacheSharingPolicy::AllowReadOnlySealed,
        ..KvCachePolicy::default()
    };
    let source_id = runtime.create_kv_cache_for_tenant(&tenant, source).unwrap();
    runtime.prefill_kv_cache_completed(&source_id, 3).unwrap();
    let fork_id = runtime
        .fork_kv_prefix_for_tenant(
            &tenant,
            &source_id,
            &compatibility(),
            magnetar_runtime::kv_page_pool::KvForkScope::SealedPrefix,
        )
        .unwrap();
    (source_id, fork_id)
}

/// A fork of a session-scoped cache belongs to that session, so closing the
/// session releases the fork and its shared pages with the source.
#[test]
fn closing_the_source_session_releases_its_prefix_fork() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let session = runtime
        .create_inference_session(session_creation_request())
        .unwrap();
    let (source, fork) = session_source_with_fork(&mut runtime, &session);
    assert_eq!(
        runtime.kv_cache(&fork).unwrap().session,
        Some(session.clone())
    );

    runtime.close_inference_session(&session).unwrap();

    assert_eq!(
        runtime.kv_cache(&source).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(
        runtime.kv_cache(&fork).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(runtime.kv_page_pool_stats().live_pages, 0);
}

/// Expiring the source session releases its fork too.
#[test]
fn expiring_the_source_session_releases_its_prefix_fork() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let mut request = session_creation_request();
    request.policy.total_ttl_millis = Some(100);
    request.created_at_millis = 1;
    let session = runtime.create_inference_session(request).unwrap();
    let (source, fork) = session_source_with_fork(&mut runtime, &session);

    assert_eq!(runtime.expire_inference_sessions(200), vec![session]);

    assert_eq!(
        runtime.kv_cache(&source).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(
        runtime.kv_cache(&fork).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(runtime.kv_page_pool_stats().live_pages, 0);
}

#[test]
fn kv_cache_releases_session_state_on_cancel() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let session = runtime
        .create_inference_session(session_creation_request())
        .unwrap();
    let cache_id = runtime
        .create_kv_cache(cache(KvCacheScope::Session).with_session(session.clone()))
        .unwrap();
    runtime.prefill_kv_cache_completed(&cache_id, 1).unwrap();

    runtime.cancel_inference_session(&session).unwrap();

    assert_eq!(
        runtime.kv_cache(&cache_id).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
}

#[test]
fn kv_cache_cancel_respects_retention_and_marks_released_prefix_backings() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let session = runtime
        .create_inference_session(session_creation_request())
        .unwrap();
    let mut releasable_cache = cache(KvCacheScope::Session).with_session(session.clone());
    releasable_cache.policy = KvCachePolicy {
        retention: KvCacheRetentionPolicy::ReleaseOnSessionClose,
        sharing: KvCacheSharingPolicy::AllowReadOnlySealed,
        ..KvCachePolicy::default()
    };
    let releasable = runtime.create_kv_cache(releasable_cache).unwrap();
    runtime.prefill_kv_cache_completed(&releasable, 3).unwrap();
    runtime.seal_kv_cache(&releasable).unwrap();
    let releasable_prefix = runtime
        .create_prefix_cache_entry(
            session_prefix_entry(&runtime, &releasable, session.clone()),
            &PrefixCachePolicy::default(),
        )
        .unwrap();
    let mut retained_cache = cache(KvCacheScope::Session).with_session(session.clone());
    retained_cache.policy = KvCachePolicy {
        retention: KvCacheRetentionPolicy::RetainForPrefixReuse,
        sharing: KvCacheSharingPolicy::AllowReadOnlySealed,
        ..KvCachePolicy::default()
    };
    let retained = runtime.create_kv_cache(retained_cache).unwrap();
    runtime.prefill_kv_cache_completed(&retained, 3).unwrap();
    runtime.seal_kv_cache(&retained).unwrap();
    let retained_prefix = runtime
        .create_prefix_cache_entry(
            session_prefix_entry(&runtime, &retained, session.clone()),
            &PrefixCachePolicy::default(),
        )
        .unwrap();

    runtime.cancel_inference_session(&session).unwrap();

    assert_eq!(
        runtime.kv_cache(&releasable).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(
        runtime
            .prefix_cache_entry(&releasable_prefix)
            .unwrap()
            .backing_kv_cache
            .lifecycle,
        KvCacheLifecycleState::Released
    );
    assert_eq!(
        runtime.kv_cache(&retained).unwrap().lifecycle,
        KvCacheLifecycleState::Sealed
    );
    assert_eq!(
        runtime
            .prefix_cache_entry(&retained_prefix)
            .unwrap()
            .lifecycle,
        PrefixCacheLifecycleState::Ready
    );
    assert_eq!(
        runtime
            .prefix_cache_entry(&retained_prefix)
            .unwrap()
            .backing_kv_cache
            .lifecycle,
        KvCacheLifecycleState::Sealed
    );
}

#[test]
fn kv_cache_releases_model_instance_state_on_unload() {
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let instance = ModelInstanceId::new("kv-model-instance").unwrap();
    let mut model_cache = cache(KvCacheScope::ModelInstance);
    model_cache.compatibility.model = GenerationModelReference::ModelInstance(instance.clone());
    let cache_id = runtime.create_kv_cache(model_cache).unwrap();
    runtime.prefill_kv_cache_completed(&cache_id, 1).unwrap();

    runtime.release_model_instance_kv_caches(&instance).unwrap();

    assert_eq!(
        runtime.kv_cache(&cache_id).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
}

#[test]
fn kv_cache_device_binding_requires_matching_affinity() {
    let device = DeviceBinding::new(DeviceId::new("gpu-0"));
    let residency =
        KvCacheResidency::provider_owned(ProviderBinding::new("provider-a")).with_device(device);
    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let id = runtime
        .create_kv_cache(cache(KvCacheScope::ModelInstance).with_residency(residency))
        .unwrap();
    runtime.prefill_kv_cache_completed(&id, 1).unwrap();

    let wrong_device = ResourceAffinity::new(FallbackClass::ProviderPinned)
        .with_provider(ProviderBinding::new("provider-a"))
        .with_device(DeviceBinding::new(DeviceId::new("gpu-1")));

    assert!(matches!(
        runtime.validate_kv_cache_reuse(&id, &compatibility(), Some(&wrong_device)),
        Err(KvCacheError::CacheDeviceMismatch)
    ));
}

#[test]
fn browser_compatible_cache_can_use_linear_memory_without_native_handles() {
    let cache = cache(KvCacheScope::Operation).with_residency(KvCacheResidency {
        placement: MemoryPlacement::BrowserLinearMemory,
        ..KvCacheResidency::host()
    });

    assert_eq!(
        cache.residency.placement,
        MemoryPlacement::BrowserLinearMemory
    );
    assert!(cache.residency.provider_resource.is_none());
}

#[test]
fn inference_api_kv_cache_policy_covers_enabled_scope_budget_reuse_eviction_privacy() {
    let policy = KvCachePolicy {
        enabled: true,
        max_cache_tokens: Some(2048),
        max_cache_memory_bytes: Some(1 << 20),
        sharing: KvCacheSharingPolicy::AllowWithinSession,
        retention: KvCacheRetentionPolicy::RetainForPrefixReuse,
        prefix_reuse_allowed: true,
        privacy_redaction_required: true,
    };
    assert!(policy.enabled);
    assert!(policy.prefix_reuse_allowed);
    assert!(policy.privacy_redaction_required);
    assert_eq!(policy.sharing, KvCacheSharingPolicy::AllowWithinSession);
}

/// `per-layer-kv-geometry`: with per-layer row widths, the estimate sums
/// the K and V rows of each layer that keeps its own, at its width.
#[test]
fn per_layer_row_widths_replace_the_uniform_kv_estimate() {
    let uniform = KvCacheLayoutMetadata::contiguous(3, 2, 4, 10, ComputeDType::Float32);
    assert_eq!(
        uniform.estimated_storage_bytes().unwrap(),
        3 * 2 * 2 * 4 * 10 * 4
    );
    let layered = uniform.with_layer_row_widths(vec![Some(4), Some(6), None]);
    assert_eq!(
        layered.estimated_storage_bytes().unwrap(),
        (4 + 6) * 2 * 10 * 4
    );
}

/// `express-latent-attention-forms`: V rows narrower than K rows (expanded
/// latent attention) are counted at their own width.
#[test]
fn per_layer_value_row_widths_size_v_apart_from_k() {
    let layered = KvCacheLayoutMetadata::contiguous(2, 2, 4, 10, ComputeDType::Float32)
        .with_layer_row_widths(vec![Some(12), Some(12)])
        .with_layer_value_row_widths(vec![Some(8), Some(8)]);
    assert_eq!(
        layered.estimated_storage_bytes().unwrap(),
        2 * (12 + 8) * 10 * 4
    );
}

/// A history is continued and reused only in the KV precisions it was
/// written in (`quantize-kv-history` 1.3): K and V precisions are both part
/// of the compatibility key, so `f32` never matches a quantized history, a
/// K-only quantization never matches a V-only one, and an identical pair
/// reuses.
#[test]
fn kv_cache_reuse_rejects_a_different_kv_precision() {
    let f32_history = compatibility();
    let mut k_tq4 = compatibility();
    k_tq4.quantization_mode = Some("turboquant-kv:k=tq4,v=f32".into());
    let mut v_tq4 = compatibility();
    v_tq4.quantization_mode = Some("turboquant-kv:k=f32,v=tq4".into());
    let mut both_tq4 = compatibility();
    both_tq4.quantization_mode = Some("turboquant-kv:k=tq4,v=tq4".into());

    assert_eq!(
        f32_history.validate_reuse(&both_tq4),
        Err(KvCacheError::CacheDTypeMismatch)
    );
    assert_eq!(
        both_tq4.validate_reuse(&f32_history),
        Err(KvCacheError::CacheDTypeMismatch)
    );
    assert_eq!(
        k_tq4.validate_reuse(&v_tq4),
        Err(KvCacheError::CacheDTypeMismatch)
    );
    assert_eq!(both_tq4.validate_reuse(&both_tq4.clone()), Ok(()));

    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let mut created = cache(KvCacheScope::RuntimeCache);
    created.policy.sharing = KvCacheSharingPolicy::AllowReadOnlySealed;
    created.compatibility = both_tq4.clone();
    let id = runtime.create_kv_cache(created).unwrap();
    runtime.prefill_kv_cache_completed(&id, 3).unwrap();
    runtime
        .validate_kv_cache_reuse(&id, &both_tq4, None)
        .unwrap();
    assert!(
        runtime
            .validate_kv_cache_reuse(&id, &f32_history, None)
            .is_err()
    );
}

/// Tenant A's cache is reachable only through the tenant-scoped Runtime
/// methods, and tenant B gets the same `CacheNotFound` an unknown id gets for
/// every one of them. B's refused calls change nothing, and A still works.
#[test]
fn runtime_tenant_methods_refuse_another_tenants_kv_cache() {
    use magnetar_runtime::kv_page_pool::KvForkScope;

    let mut runtime = Runtime::initialize(RuntimeConfig::default());
    let owner = KvTenantId::new("tenant-a").unwrap();
    let other = KvTenantId::new("tenant-b").unwrap();
    let mut source = cache(KvCacheScope::RuntimeCache);
    source.policy = KvCachePolicy {
        sharing: KvCacheSharingPolicy::AllowWithinSession,
        ..KvCachePolicy::default()
    };
    let id = runtime.create_kv_cache_for_tenant(&owner, source).unwrap();
    runtime.prefill_kv_cache_completed(&id, 3).unwrap();

    let refused = Err(KvCacheError::CacheNotFound);
    assert_eq!(
        runtime.kv_cache_for_tenant(&other, &id).map(|_| ()),
        refused
    );
    assert_eq!(
        runtime
            .kv_cache_page_metadata_for_tenant(&other, &id)
            .map(|_| ()),
        refused
    );
    assert_eq!(
        runtime.validate_kv_cache_reuse_for_tenant(&other, &id, &compatibility(), None),
        refused
    );
    assert_eq!(
        runtime
            .fork_kv_prefix_for_tenant(&other, &id, &compatibility(), KvForkScope::SealedPrefix)
            .map(|_| ()),
        refused
    );
    assert_eq!(
        runtime.truncate_kv_cache_for_tenant(&other, &id, 1),
        refused
    );
    assert_eq!(runtime.release_kv_cache_for_tenant(&other, &id), refused);
    assert_eq!(runtime.evict_kv_cache_for_tenant(&other, &id), refused);

    // Nothing B attempted changed A's cache or its pages.
    let kept = runtime.kv_cache_for_tenant(&owner, &id).unwrap();
    assert_eq!(kept.lifecycle, KvCacheLifecycleState::Ready);
    assert_eq!(kept.layout.current_token_length, 3);
    assert_eq!(runtime.kv_page_pool_stats().live_pages, 1);
    assert_eq!(runtime.kv_page_pool_stats().shared_pages, 0);

    // The owner's own operations still work.
    runtime
        .truncate_kv_cache_for_tenant(&owner, &id, 1)
        .unwrap();
    assert_eq!(
        runtime
            .kv_cache_page_metadata_for_tenant(&owner, &id)
            .unwrap()
            .page_count,
        1
    );
    runtime.release_kv_cache_for_tenant(&owner, &id).unwrap();
    assert_eq!(runtime.kv_page_pool_stats().live_pages, 0);
}
