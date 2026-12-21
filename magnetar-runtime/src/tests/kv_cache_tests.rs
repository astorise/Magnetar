use super::*;

/// The KV commit gate charges the owning Model Instance's quota. With the
/// quota holding only the instance's residency, one page of KV cannot be
/// admitted: `kv_cache_can_append` refuses with `CacheMemoryPressure` and
/// leaves the cache and the quota untouched. Reserving headroom admits it.
#[test]
fn kv_cache_can_append_is_refused_by_an_exhausted_model_quota_without_changing_state() {
    use crate::kv_cache::{
        KvCache, KvCacheCompatibility, KvCacheError, KvCacheId, KvCacheLayoutMetadata, KvCacheScope,
    };
    let manifest = sealed_creation_manifest();
    let affinity = || ResourceAffinity::new(FallbackClass::Transparent);

    let mut runtime = creation_runtime(None, &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    // A generous shared budget: the instance's own quota is what is tight.
    runtime.enable_model_memory_quota(1 << 30).unwrap();
    let instance = runtime
        .create_model_instance(&loaded, sealed_creation_implementation(), affinity())
        .unwrap();
    let cache = runtime
        .create_kv_cache(KvCache::new(
            KvCacheId::new("quota-gated-cache").unwrap(),
            KvCacheScope::Session,
            KvCacheCompatibility::new(
                GenerationModelReference::ModelInstance(instance.clone()),
                TokenizerId::new("tokenizer").unwrap(),
            ),
            KvCacheLayoutMetadata::contiguous(1, 1, 2, 8, ComputeDType::Float32),
        ))
        .unwrap();

    let cache_before = runtime.kv_cache(&cache).unwrap().clone();
    let quota_before = runtime
        .model_memory_quota()
        .unwrap()
        .charged_of(&instance)
        .unwrap();
    assert_eq!(
        runtime.kv_cache_can_append(&cache, 1),
        Err(KvCacheError::CacheMemoryPressure),
        "the instance quota holds only its residency, so a KV page does not fit"
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &cache_before);
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        quota_before
    );

    runtime
        .reserve_model_memory_quota(&instance, 1 << 20)
        .unwrap();
    assert_eq!(runtime.kv_cache_can_append(&cache, 1), Ok(()));
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &cache_before);
}

/// Creating a cache whose initial pages the owning Model Instance's quota
/// does not admit is refused with `CacheMemoryPressure`, through both entry
/// points, and leaves no cache, page or charge behind.
#[test]
fn kv_cache_creation_with_initial_tokens_is_refused_by_an_exhausted_model_quota() {
    use crate::kv_cache::{KvCacheError, KvTenantId};
    let tenant = KvTenantId::new("tenant-a").unwrap();
    for tenant in [None, Some(&tenant)] {
        let manifest = sealed_creation_manifest();
        let affinity = ResourceAffinity::new(FallbackClass::Transparent);
        let mut runtime = creation_runtime(None, &manifest);
        let loaded = load_creation_model(&mut runtime, &manifest);
        runtime.enable_model_memory_quota(1 << 30).unwrap();
        let instance = runtime
            .create_model_instance(&loaded, sealed_creation_implementation(), affinity)
            .unwrap();
        let quota = runtime.model_memory_quota().unwrap();
        assert_eq!(
            quota.quota_of(&instance).unwrap(),
            quota.charged_of(&instance).unwrap(),
            "precondition: the instance quota holds only its residency"
        );
        let charged_before = quota.charged_of(&instance).unwrap();
        let pool_before = runtime.kv_page_pool_stats();

        assert_eq!(
            create_quota_charged_cache(&mut runtime, tenant, &instance, 16),
            Err(KvCacheError::CacheMemoryPressure)
        );
        // `reclaimed_pages` is a running total, so only the occupancy is compared.
        let pool_after = runtime.kv_page_pool_stats();
        assert_eq!(
            pool_after.live_pages, pool_before.live_pages,
            "no page left behind"
        );
        assert_eq!(
            pool_after.pending_recycle_pages, pool_before.pending_recycle_pages,
            "no page left pending recycle"
        );
        assert_eq!(pool_after.free_pages, pool_before.free_pages);
        assert_eq!(
            runtime
                .model_memory_quota()
                .unwrap()
                .charged_of(&instance)
                .unwrap(),
            charged_before,
            "no charge left behind"
        );
        assert!(
            runtime
                .release_model_instance_kv_caches(&instance)
                .unwrap()
                .is_empty(),
            "the refused cache is removed, not kept"
        );
    }
}

/// With headroom reserved, the initial pages are admitted and charged at
/// exactly their size, through both entry points; releasing the cache credits
/// the charge back.
#[test]
fn kv_cache_creation_with_initial_tokens_is_charged_its_pages_when_admitted() {
    use crate::kv_cache::{KvCacheLayoutMetadata, KvTenantId};
    let tenant = KvTenantId::new("tenant-a").unwrap();
    // 33 tokens fill three 16-token pages.
    let page_bytes = KvCacheLayoutMetadata::contiguous(1, 1, 2, 64, ComputeDType::Float32)
        .page_storage_bytes(crate::kv_cache::DEFAULT_KV_PAGE_SIZE_TOKENS)
        .unwrap();
    for tenant in [None, Some(&tenant)] {
        let manifest = sealed_creation_manifest();
        let affinity = ResourceAffinity::new(FallbackClass::Transparent);
        let mut runtime = creation_runtime(None, &manifest);
        let loaded = load_creation_model(&mut runtime, &manifest);
        runtime.enable_model_memory_quota(1 << 30).unwrap();
        let instance = runtime
            .create_model_instance(&loaded, sealed_creation_implementation(), affinity)
            .unwrap();
        runtime
            .reserve_model_memory_quota(&instance, 1 << 20)
            .unwrap();
        let charged_before = runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap();
        let live_before = runtime.kv_page_pool_stats().live_pages;

        let cache = create_quota_charged_cache(&mut runtime, tenant, &instance, 33).unwrap();
        assert_eq!(runtime.kv_page_pool_stats().live_pages, live_before + 3);
        assert_eq!(
            runtime
                .model_memory_quota()
                .unwrap()
                .charged_of(&instance)
                .unwrap(),
            charged_before + 3 * page_bytes,
            "the charge is the cache's pages, not more and not less"
        );

        runtime.release_kv_cache(&cache).unwrap();
        assert_eq!(
            runtime
                .model_memory_quota()
                .unwrap()
                .charged_of(&instance)
                .unwrap(),
            charged_before,
            "releasing the cache credits its charge back"
        );
    }
}

/// Without a quota, or with an empty initial cache, creation is unchanged:
/// nothing is refused and nothing is charged.
#[test]
fn kv_cache_creation_without_quota_or_initial_tokens_is_not_gated() {
    let manifest = sealed_creation_manifest();
    let affinity = ResourceAffinity::new(FallbackClass::Transparent);
    let mut runtime = creation_runtime(None, &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    let instance = runtime
        .create_model_instance(&loaded, sealed_creation_implementation(), affinity)
        .unwrap();
    assert!(create_quota_charged_cache(&mut runtime, None, &instance, 33).is_ok());

    let mut runtime = creation_runtime(None, &manifest);
    let loaded = load_creation_model(&mut runtime, &manifest);
    runtime.enable_model_memory_quota(1 << 30).unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            sealed_creation_implementation(),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();
    let charged_before = runtime
        .model_memory_quota()
        .unwrap()
        .charged_of(&instance)
        .unwrap();
    assert!(create_quota_charged_cache(&mut runtime, None, &instance, 0).is_ok());
    assert_eq!(
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap(),
        charged_before
    );
}
