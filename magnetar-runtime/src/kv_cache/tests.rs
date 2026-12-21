use super::*;
use crate::kv_page_pool::{KvForkScope, KvPagePool, KvPoolPressure};
use crate::{AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, MemoryManagerConfig};

/// Creates a contiguous F32 cache of `capacity` tokens, optionally bound to
/// `session`, and returns its runtime-issued id.
fn create_cache(manager: &mut KvCacheManager, session: Option<&str>, capacity: u32) -> KvCacheId {
    let compatibility = KvCacheCompatibility::new(
        GenerationModelReference::LoadedModelContext("ledger-test".into()),
        TokenizerId::new("ledger-tokenizer").expect("tokenizer id is valid"),
    );
    let layout = KvCacheLayoutMetadata::contiguous(1, 1, 1, capacity, ComputeDType::Float32);
    let mut cache = KvCache::new(
        KvCacheId::new("unissued").expect("placeholder id is valid"),
        KvCacheScope::Session,
        compatibility,
        layout,
    );
    if let Some(session) = session {
        cache = cache.with_session(InferenceSessionId::new(session).expect("session id is valid"));
    }
    manager.create(cache).expect("cache is admitted")
}

fn bounded(page_size_tokens: u32, page_count: u32) -> KvCacheManager {
    KvCacheManager::with_page_pool(
        KvPagePool::new_ledger(page_size_tokens, page_count).expect("ledger config is valid"),
    )
}

#[test]
fn ledger_tracks_committed_tokens_and_pages_through_the_lifecycle() {
    let mut manager = KvCacheManager::new();
    let id = create_cache(&mut manager, Some("session-a"), 64);

    manager.prefill_completed(&id, 20).unwrap();
    let metadata = manager.page_metadata(&id).unwrap();
    assert_eq!(metadata.page_count, 2);
    assert_eq!(metadata.occupied_pages, 2);
    assert_eq!(manager.page_pool().token_count(&id), Ok(20));

    manager.decode_append(&id, 1).unwrap();
    assert_eq!(manager.page_pool().token_count(&id), Ok(21));
    assert_eq!(manager.page_metadata(&id).unwrap().page_count, 2);
    assert_eq!(manager.cache(&id).unwrap().layout.current_token_length, 21);

    // Capacity is enforced by the cache record and the ledger stays in step.
    manager.decode_append(&id, 43).unwrap();
    assert_eq!(
        manager.decode_append(&id, 1),
        Err(KvCacheError::CacheCapacityExceeded)
    );
    assert_eq!(manager.page_pool().token_count(&id), Ok(64));
    assert_eq!(manager.page_metadata(&id).unwrap().page_count, 4);
}

#[test]
fn bounded_ledger_refuses_a_commit_without_changing_cache_or_pages() {
    let mut manager = bounded(2, 2);
    let id = create_cache(&mut manager, None, 100);
    manager.prefill_completed(&id, 4).unwrap();
    assert_eq!(manager.page_pool().stats().free_pages, 0);

    assert_eq!(
        manager.decode_append(&id, 1),
        Err(KvCacheError::CacheMemoryPressure)
    );
    assert_eq!(manager.cache(&id).unwrap().layout.current_token_length, 4);
    assert_eq!(manager.page_pool().token_count(&id), Ok(4));
    let stats = manager.page_pool().stats();
    assert_eq!(stats.live_pages, 2);
    assert_eq!(stats.pressure, KvPoolPressure::Exhausted);
    assert_eq!(
        manager.can_append_tokens(&id, 1),
        Err(KvCacheError::CacheMemoryPressure)
    );
}

#[test]
fn memory_admission_refuses_allocation_while_the_ledger_is_exhausted() {
    let mut manager = bounded(2, 2);
    let mut memory = MemoryManager::default();
    let full = create_cache(&mut manager, None, 100);
    manager.prefill_completed(&full, 4).unwrap();

    let waiting = create_cache(&mut manager, None, 8);
    assert_eq!(
        manager.allocate_memory(&waiting, &mut memory),
        Err(KvCacheError::CacheMemoryPressure)
    );

    manager.release(&full).unwrap();
    assert!(manager.allocate_memory(&waiting, &mut memory).is_ok());
}

#[test]
fn releasing_one_session_retires_only_its_pages() {
    let mut manager = KvCacheManager::new();
    let first = create_cache(&mut manager, Some("session-a"), 64);
    let second = create_cache(&mut manager, Some("session-b"), 64);
    manager.prefill_completed(&first, 20).unwrap();
    manager.prefill_completed(&second, 5).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 3);

    let released = manager
        .release_session_caches(&InferenceSessionId::new("session-a").unwrap())
        .unwrap();
    assert_eq!(released, vec![first.clone()]);
    assert_eq!(
        manager.page_pool().sequence_state(&first),
        Ok(KvSequenceState::Cancelled)
    );
    assert_eq!(manager.page_pool().stats().live_pages, 1);
    assert_eq!(manager.page_pool().stats().free_pages, (1 << 20) - 1);

    // The other session's cache keeps its pages and keeps committing.
    manager.decode_append(&second, 1).unwrap();
    assert_eq!(manager.page_pool().token_count(&second), Ok(6));
    assert_eq!(manager.page_metadata(&second).unwrap().page_count, 1);

    // A released cache refuses further commits and leaves the ledger alone.
    assert!(manager.decode_append(&first, 1).is_err());
    assert_eq!(manager.page_pool().stats().live_pages, 1);

    manager.forget_released(&first).unwrap();
    assert_eq!(
        manager.page_metadata(&first),
        Err(KvCacheError::CacheNotFound)
    );
}

#[test]
fn eviction_returns_pages_and_a_later_release_is_harmless() {
    let mut manager = KvCacheManager::new();
    let id = create_cache(&mut manager, None, 64);
    manager.prefill_completed(&id, 3).unwrap();
    manager.evict(&id).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 0);
    manager.release(&id).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 0);
    // Eviction is an owner release, not a cancellation.
    assert_eq!(
        manager.page_pool().sequence_state(&id),
        Ok(KvSequenceState::Released)
    );
}

fn tenant(value: &str) -> KvTenantId {
    KvTenantId::new(value).expect("tenant id is valid")
}

fn compatibility(model: GenerationModelReference) -> KvCacheCompatibility {
    KvCacheCompatibility::new(
        model,
        TokenizerId::new("ledger-tokenizer").expect("tokenizer id is valid"),
    )
}

/// A policy that allows prefix sharing; the default refuses it.
fn sharing_policy() -> KvCachePolicy {
    KvCachePolicy {
        sharing: KvCacheSharingPolicy::AllowWithinSession,
        ..KvCachePolicy::default()
    }
}

fn tenant_cache(
    manager: &mut KvCacheManager,
    owner: &KvTenantId,
    model: GenerationModelReference,
    policy: KvCachePolicy,
) -> KvCacheId {
    let layout = KvCacheLayoutMetadata::contiguous(1, 1, 1, 64, ComputeDType::Float32);
    let cache = KvCache::new(
        KvCacheId::new("unissued").expect("placeholder id is valid"),
        KvCacheScope::Session,
        compatibility(model),
        layout,
    )
    .with_policy(policy);
    manager
        .create_for_tenant(owner, cache)
        .expect("tenant cache is admitted")
}

fn instance_model(name: &str) -> GenerationModelReference {
    GenerationModelReference::ModelInstance(ModelInstanceId::new(name).expect("instance id"))
}

#[test]
fn sealed_prefix_fork_shares_pages_and_release_of_the_source_keeps_them() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 5).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 3);

    let child = manager
        .fork_prefix(
            &owner,
            &source,
            &compatibility(model),
            KvForkScope::SealedPrefix,
        )
        .unwrap();
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        4
    );
    assert_eq!(
        manager.page_metadata(&child).unwrap().prefix_shared_pages,
        2
    );
    assert_eq!(manager.owner_of(&child), Some(&owner));

    // The source goes away; the child's shared prefix pages stay leased.
    manager.release_for_tenant(&owner, &source).unwrap();
    let stats = manager.page_pool().stats();
    assert_eq!(stats.live_pages, 2);
    assert_eq!(stats.free_pages, 6);

    // The child's next token is in a page of its own.
    manager.decode_append(&child, 1).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 3);
    assert_eq!(manager.page_pool().stats().free_pages, 5);

    manager.evict_for_tenant(&owner, &child).unwrap();
    assert_eq!(manager.page_pool().stats().free_pages, 8);
}

#[test]
fn full_fork_copies_the_shared_tail_on_truncate_and_rolls_back_the_fork_only() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 5).unwrap();
    let child = manager
        .fork_prefix(&owner, &source, &compatibility(model), KvForkScope::Full)
        .unwrap();
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        5
    );

    // Speculative rollback of the fork: 5 -> 3 tokens ends mid shared page.
    manager.truncate(&owner, &child, 2).unwrap();
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        3
    );
    assert_eq!(
        manager.cache(&child).unwrap().layout.position_end_exclusive,
        3
    );
    assert_eq!(manager.page_pool().token_count(&child), Ok(3));
    assert_eq!(manager.page_pool().stats().copy_on_write_copies, 1);
    // The source keeps its five committed tokens.
    assert_eq!(
        manager.cache(&source).unwrap().layout.current_token_length,
        5
    );
    assert_eq!(manager.page_pool().token_count(&source), Ok(5));

    // Rolling back more than the cache holds is refused and changes nothing.
    assert_eq!(
        manager.truncate(&owner, &child, 4),
        Err(KvCacheError::CacheCapacityExceeded)
    );
    assert_eq!(manager.page_pool().token_count(&child), Ok(3));
}

#[test]
fn sealed_cache_refuses_truncate_and_full_fork_but_sealed_prefix_fork_is_allowed() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 4).unwrap();
    manager.seal(&source).unwrap();

    assert_eq!(
        manager.truncate(&owner, &source, 1),
        Err(KvCacheError::CacheSealed)
    );
    assert_eq!(
        manager.fork_prefix(
            &owner,
            &source,
            &compatibility(model.clone()),
            KvForkScope::Full
        ),
        Err(KvCacheError::CacheSealed)
    );
    let child = manager
        .fork_prefix(
            &owner,
            &source,
            &compatibility(model),
            KvForkScope::SealedPrefix,
        )
        .unwrap();
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        4
    );
}

#[test]
fn fork_is_refused_without_a_sharing_policy_and_leaves_no_record() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(
        &mut manager,
        &owner,
        model.clone(),
        KvCachePolicy::default(),
    );
    manager.prefill_completed(&source, 4).unwrap();
    let caches_before = manager.caches().count();

    assert_eq!(
        manager.fork_prefix(
            &owner,
            &source,
            &compatibility(model),
            KvForkScope::SealedPrefix
        ),
        Err(KvCacheError::CacheSharingDenied)
    );
    assert_eq!(manager.caches().count(), caches_before);
    assert_eq!(manager.page_pool().stats().live_pages, 2);
}

#[test]
fn one_tenant_cannot_fork_read_release_or_evict_another_tenants_cache() {
    let mut manager = bounded(2, 16);
    let a = tenant("tenant-a");
    let b = tenant("tenant-b");
    let model = instance_model("kv-model-a");
    let shared = tenant_cache(&mut manager, &a, model.clone(), sharing_policy());
    manager.prefill_completed(&shared, 4).unwrap();
    let compat = compatibility(model);

    // Fork of a shared prefix by the other tenant is refused as unknown.
    assert_eq!(
        manager.fork_prefix(&b, &shared, &compat, KvForkScope::SealedPrefix),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(manager.owner_of(&shared), Some(&a));

    // Reads: the other tenant cannot pin the rows, and cannot complete a fence
    // the owner took.
    let fence = manager.begin_read(&a, &shared).unwrap();
    assert_eq!(
        manager.begin_read(&b, &shared).map(|_| ()),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(
        manager.complete_read(&b, fence.clone()),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(manager.page_pool().open_fences(), 1);

    // Release and eviction by the other tenant are refused and change nothing.
    assert_eq!(
        manager.release_for_tenant(&b, &shared),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(
        manager.evict_for_tenant(&b, &shared),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(
        manager.cache(&shared).unwrap().lifecycle,
        KvCacheLifecycleState::Ready
    );
    assert_eq!(manager.page_pool().stats().live_pages, 2);

    // The other tenant's own fork of its own prefix does not reach `shared`.
    let own = tenant_cache(
        &mut manager,
        &b,
        instance_model("kv-model-a"),
        sharing_policy(),
    );
    manager.prefill_completed(&own, 2).unwrap();
    assert_eq!(
        manager.fork_prefix(&b, &shared, &compat_for_b(), KvForkScope::SealedPrefix),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(
        manager.truncate(&b, &shared, 1),
        Err(KvCacheError::CacheNotFound)
    );

    // The owner completes its own read and may evict its cache.
    manager.complete_read(&a, fence).unwrap();
    assert_eq!(manager.page_pool().open_fences(), 0);
    manager.evict_for_tenant(&a, &shared).unwrap();
    assert_eq!(manager.page_pool().stats().live_pages, 1);
}

/// The compatibility of a tenant-b requester in the test above: same model
/// name, so only the tenant check is what refuses it.
fn compat_for_b() -> KvCacheCompatibility {
    compatibility(instance_model("kv-model-a"))
}

#[test]
fn a_fence_completes_for_its_tenant_after_the_cache_is_forgotten() {
    let mut manager = bounded(2, 4);
    let a = tenant("tenant-a");
    let b = tenant("tenant-b");
    let cache = tenant_cache(
        &mut manager,
        &a,
        instance_model("kv-model-a"),
        sharing_policy(),
    );
    manager.prefill_completed(&cache, 4).unwrap();
    let fence = manager.begin_read(&a, &cache).unwrap();

    manager.release_for_tenant(&a, &cache).unwrap();
    manager.forget_released(&cache).unwrap();
    assert_eq!(manager.owner_of(&cache), None);
    // Pages stay pending until the read completes, even though the record is gone.
    assert_eq!(manager.page_pool().stats().pending_recycle_pages, 2);

    assert_eq!(
        manager.complete_read(&b, fence.clone()),
        Err(KvCacheError::CacheNotFound)
    );
    manager.complete_read(&a, fence).unwrap();
    let stats = manager.page_pool().stats();
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.free_pages, 4);
}

#[test]
fn reuse_across_model_instances_is_refused_before_any_pages_are_shared() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let source = tenant_cache(
        &mut manager,
        &owner,
        instance_model("kv-model-a"),
        sharing_policy(),
    );
    manager.prefill_completed(&source, 4).unwrap();
    let caches_before = manager.caches().count();
    let live_before = manager.page_pool().stats().live_pages;

    let other_instance = compatibility(instance_model("kv-model-b"));
    assert_eq!(
        manager.fork_prefix(&owner, &source, &other_instance, KvForkScope::SealedPrefix),
        Err(KvCacheError::CacheModelMismatch)
    );
    assert_eq!(manager.caches().count(), caches_before);
    assert_eq!(manager.page_pool().stats().live_pages, live_before);
    assert_eq!(manager.page_pool().stats().shared_pages, 0);
}

#[test]
fn tenant_ids_are_validated() {
    assert!(KvTenantId::new("tenant-a.1_x").is_ok());
    assert_eq!(KvTenantId::new(""), Err(KvCacheError::CacheAdmissionDenied));
    assert_eq!(
        KvTenantId::new("tenant/a"),
        Err(KvCacheError::CacheAdmissionDenied)
    );
}

#[test]
fn page_budget_is_derived_from_the_memory_manager_byte_budget() {
    // 2 layers, 1 KV head each side, head dimension 4, F32: 64 bytes a token,
    // so a 16-token page is 1024 bytes.
    let layout = KvCacheLayoutMetadata::contiguous(2, 1, 4, 64, ComputeDType::Float32);
    let memory = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(10 * 1024 + 1000),
        ..MemoryManagerConfig::default()
    });
    let manager = KvCacheManager::with_memory_budget(&memory, &layout).unwrap();
    assert_eq!(manager.page_pool().config().page_count, 10);
    assert_eq!(manager.page_pool().config().page_size_tokens, 16);

    // No byte budget: nothing to derive from, so the fixed default remains.
    let unbounded = MemoryManager::new(MemoryManagerConfig::default());
    let manager = KvCacheManager::with_memory_budget(&unbounded, &layout).unwrap();
    assert_eq!(
        manager.page_pool().config().page_count,
        DEFAULT_KV_PAGE_COUNT
    );

    // A budget that cannot hold one page is refused.
    let tiny = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(1023),
        ..MemoryManagerConfig::default()
    });
    assert_eq!(
        KvCacheManager::with_memory_budget(&tiny, &layout).map(|_| ()),
        Err(KvCacheError::CacheAdmissionDenied)
    );
}

/// A cache owned by `owner` whose compatibility names `adapter`.
fn adapter_scoped_cache(
    manager: &mut KvCacheManager,
    owner: &KvTenantId,
    model: GenerationModelReference,
    adapter: Option<AdapterSetId>,
) -> KvCacheId {
    let mut compat = compatibility(model);
    compat.adapter = adapter;
    let layout = KvCacheLayoutMetadata::contiguous(1, 1, 1, 64, ComputeDType::Float32);
    let cache = KvCache::new(
        KvCacheId::new("unissued").expect("placeholder id is valid"),
        KvCacheScope::Session,
        compat,
        layout,
    )
    .with_policy(sharing_policy());
    manager
        .create_for_tenant(owner, cache)
        .expect("tenant cache is admitted")
}

fn adapter_set_for(digest_nibble: char) -> AdapterSetId {
    let digest = AdapterDigest::parse(format!("sha256:{}", digest_nibble.to_string().repeat(64)))
        .expect("digest is valid");
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("name is valid"),
        AdapterRevision::new("r1").expect("revision is valid"),
        digest,
    )])
}

#[test]
fn tenant_scoped_reads_refuse_another_tenants_cache_and_its_pages() {
    let mut manager = bounded(2, 16);
    let a = tenant("tenant-a");
    let b = tenant("tenant-b");
    let model = instance_model("kv-model-a");
    let shared = tenant_cache(&mut manager, &a, model.clone(), sharing_policy());
    manager.prefill_completed(&shared, 4).unwrap();
    let fork = manager
        .fork_prefix(
            &a,
            &shared,
            &compatibility(model.clone()),
            KvForkScope::SealedPrefix,
        )
        .unwrap();

    // Tenant B reads neither the source nor the shared prefix fork: record,
    // page table and reuse check all answer as an unknown id does.
    for id in [&shared, &fork] {
        assert_eq!(
            manager.cache_for_tenant(&b, id).map(|_| ()),
            Err(KvCacheError::CacheNotFound)
        );
        assert_eq!(
            manager.page_metadata_for_tenant(&b, id),
            Err(KvCacheError::CacheNotFound)
        );
        assert_eq!(
            manager.validate_reuse_for_tenant(&b, id, &compatibility(model.clone()), None),
            Err(KvCacheError::CacheNotFound)
        );
    }
    assert!(manager.caches_for_tenant(&b).next().is_none());

    // The owner reads both, and sees only its own caches.
    assert_eq!(manager.cache_for_tenant(&a, &fork).unwrap().id, fork);
    assert_eq!(
        manager
            .page_metadata_for_tenant(&a, &fork)
            .unwrap()
            .page_count,
        2
    );
    assert_eq!(manager.caches_for_tenant(&a).count(), 2);

    // Pool-wide counters carry no sequence data and remain available.
    assert_eq!(manager.page_pool_stats().live_pages, 2);
    assert_eq!(manager.page_pool_stats().shared_pages, 2);
}

#[test]
fn adapter_identity_scopes_kv_reuse_to_its_adapter_set() {
    let mut manager = bounded(2, 16);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let x = adapter_set_for('a');
    let y = adapter_set_for('b');
    let scoped = adapter_scoped_cache(&mut manager, &owner, model.clone(), Some(x.clone()));
    manager.prefill_completed(&scoped, 4).unwrap();
    let plain = adapter_scoped_cache(&mut manager, &owner, model.clone(), None);
    manager.prefill_completed(&plain, 4).unwrap();

    let requested = |adapter: Option<AdapterSetId>| {
        let mut compat = compatibility(model.clone());
        compat.adapter = adapter;
        compat
    };

    // Computed under X: reused under X only, never under Y or under none.
    assert_eq!(
        manager.validate_reuse(&scoped, &requested(Some(x.clone())), None),
        Ok(())
    );
    assert_eq!(
        manager.validate_reuse(&scoped, &requested(Some(y.clone())), None),
        Err(KvCacheError::CacheAdapterMismatch)
    );
    assert_eq!(
        manager.validate_reuse(&scoped, &requested(None), None),
        Err(KvCacheError::CacheAdapterMismatch)
    );
    assert_eq!(
        manager.validate_reuse(&scoped, &requested(Some(AdapterSetId::empty())), None),
        Err(KvCacheError::CacheAdapterMismatch)
    );

    // Computed under none: an adapter set is refused, the empty set is the same
    // scope as none.
    assert_eq!(
        manager.validate_reuse(&plain, &requested(Some(x.clone())), None),
        Err(KvCacheError::CacheAdapterMismatch)
    );
    assert_eq!(
        manager.validate_reuse(&plain, &requested(Some(AdapterSetId::empty())), None),
        Ok(())
    );
    assert_eq!(
        manager.validate_reuse(&plain, &requested(None), None),
        Ok(())
    );

    // A fork under another adapter set shares no pages.
    let live_before = manager.page_pool_stats().live_pages;
    let caches_before = manager.caches().count();
    assert_eq!(
        manager.fork_prefix(
            &owner,
            &scoped,
            &requested(Some(y)),
            KvForkScope::SealedPrefix
        ),
        Err(KvCacheError::CacheAdapterMismatch)
    );
    assert_eq!(manager.caches().count(), caches_before);
    assert_eq!(manager.page_pool_stats().live_pages, live_before);
    assert_eq!(manager.page_pool_stats().shared_pages, 0);
}

/// Creates a session-bound cache owned by `owner`, sharing allowed.
fn session_cache(manager: &mut KvCacheManager, owner: &KvTenantId, session: &str) -> KvCacheId {
    let layout = KvCacheLayoutMetadata::contiguous(1, 1, 1, 64, ComputeDType::Float32);
    let cache = KvCache::new(
        KvCacheId::new("unissued").expect("placeholder id is valid"),
        KvCacheScope::Session,
        compatibility(instance_model("kv-model-a")),
        layout,
    )
    .with_policy(sharing_policy())
    .with_session(InferenceSessionId::new(session).expect("session id is valid"));
    manager
        .create_for_tenant(owner, cache)
        .expect("session cache is admitted")
}

#[test]
fn refused_append_then_release_behind_an_open_read_leaks_no_page() {
    let mut manager = bounded(2, 4);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 3).unwrap();
    let child = manager
        .fork_prefix(&owner, &source, &compatibility(model), KvForkScope::Full)
        .unwrap();

    // Two pages are free. Four more tokens need a copy of the shared tail
    // and two new pages, so the commit is refused and changes nothing.
    let before = manager.page_pool_stats();
    let child_before = manager.cache(&child).unwrap().clone();
    assert_eq!(
        manager.decode_append(&child, 4),
        Err(KvCacheError::CacheMemoryPressure)
    );
    assert_eq!(manager.page_pool_stats(), before);
    assert_eq!(manager.cache(&child).unwrap(), &child_before);

    // An attention read pins both pages, then both caches are released.
    let fence = manager.begin_read(&owner, &source).unwrap();
    manager.release_for_tenant(&owner, &source).unwrap();
    manager.release_for_tenant(&owner, &child).unwrap();
    let stats = manager.page_pool_stats();
    assert_eq!(stats.live_pages, 0);
    assert_eq!(stats.pending_recycle_pages, 2);
    assert_eq!(stats.free_pages, 2);

    // A new cache needs three pages: two free, two pending recycle. It waits.
    let waiting = tenant_cache(
        &mut manager,
        &owner,
        instance_model("kv-model-b"),
        KvCachePolicy::default(),
    );
    assert_eq!(
        manager.prefill_completed(&waiting, 5),
        Err(KvCacheError::CacheMemoryPressure)
    );
    assert_eq!(
        manager.cache(&waiting).unwrap().lifecycle,
        KvCacheLifecycleState::Empty
    );
    assert_eq!(manager.page_metadata(&waiting).unwrap().page_count, 0);
    assert_eq!(manager.page_pool_stats().pending_recycle_pages, 2);

    // Completing the read returns both pinned pages; nothing is left behind.
    manager.complete_read(&owner, fence).unwrap();
    let stats = manager.page_pool_stats();
    assert_eq!(stats.free_pages, 4);
    assert_eq!(stats.pending_recycle_pages, 0);
    manager.prefill_completed(&waiting, 5).unwrap();
    manager.release_for_tenant(&owner, &waiting).unwrap();
    manager.forget_released(&source).unwrap();
    manager.forget_released(&child).unwrap();
    manager.forget_released(&waiting).unwrap();
    let stats = manager.page_pool_stats();
    assert_eq!(stats.free_pages, 4);
    assert_eq!(stats.live_pages, 0);
    assert_eq!(stats.pending_recycle_pages, 0);
}

#[test]
fn exhausted_ledger_still_forks_but_refuses_a_truncate_that_needs_a_copy() {
    let mut manager = bounded(2, 2);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 3).unwrap();
    assert_eq!(
        manager.page_pool_stats().pressure,
        KvPoolPressure::Exhausted
    );

    // A fork admits no page, so it succeeds on an exhausted ledger.
    let child = manager
        .fork_prefix(&owner, &source, &compatibility(model), KvForkScope::Full)
        .unwrap();
    let before = manager.page_pool_stats();
    // Keeping one token leaves a shared partial tail, which needs a copy page.
    assert_eq!(
        manager.truncate(&owner, &child, 2),
        Err(KvCacheError::CacheMemoryPressure)
    );
    assert_eq!(manager.page_pool_stats(), before);
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        3
    );
    assert_eq!(manager.page_metadata(&child).unwrap().page_count, 2);

    // Once the source is released the tail is no longer shared and the
    // truncate needs no copy.
    manager.release_for_tenant(&owner, &source).unwrap();
    manager.truncate(&owner, &child, 2).unwrap();
    assert_eq!(
        manager.cache(&child).unwrap().layout.current_token_length,
        1
    );
    assert_eq!(manager.page_metadata(&child).unwrap().page_count, 1);
}

#[test]
fn terminal_caches_refuse_fork_truncate_commit_and_reads_without_state_change() {
    let mut manager = bounded(2, 16);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let compat = compatibility(model.clone());
    let released = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&released, 4).unwrap();
    manager.release(&released).unwrap();
    let evicted = tenant_cache(&mut manager, &owner, model.clone(), sharing_policy());
    manager.prefill_completed(&evicted, 4).unwrap();
    manager.evict(&evicted).unwrap();
    let invalid = tenant_cache(&mut manager, &owner, model, sharing_policy());
    manager.prefill_completed(&invalid, 4).unwrap();
    manager.invalidate(&invalid).unwrap();

    let stats = manager.page_pool_stats();
    let records = manager.caches().count();
    for (id, error) in [
        (&released, KvCacheError::CacheReleased),
        (&evicted, KvCacheError::CacheEvicted),
        (&invalid, KvCacheError::CacheInvalid),
    ] {
        assert_eq!(
            manager.validate_reuse_for_tenant(&owner, id, &compat, None),
            Err(error.clone())
        );
        assert_eq!(
            manager.fork_prefix(&owner, id, &compat, KvForkScope::SealedPrefix),
            Err(error.clone())
        );
        assert_eq!(manager.truncate(&owner, id, 1), Err(error));
        assert!(manager.decode_append(id, 1).is_err());
        assert!(manager.begin_read(&owner, id).is_err());
    }
    assert_eq!(manager.page_pool_stats(), stats);
    assert_eq!(manager.caches().count(), records);
    assert_eq!(manager.page_pool().open_fences(), 0);
}

#[test]
fn invalidate_cannot_rewrite_a_released_cache_and_its_record_can_still_be_forgotten() {
    let mut manager = bounded(2, 8);
    let owner = tenant("tenant-a");
    let id = tenant_cache(
        &mut manager,
        &owner,
        instance_model("kv-model-a"),
        KvCachePolicy::default(),
    );
    manager.prefill_completed(&id, 2).unwrap();
    manager.release(&id).unwrap();

    assert_eq!(manager.invalidate(&id), Err(KvCacheError::CacheInvalid));
    assert_eq!(
        manager.cache(&id).unwrap().lifecycle,
        KvCacheLifecycleState::Released
    );
    manager.forget_released(&id).unwrap();
    assert_eq!(manager.caches().count(), 0);
}

#[test]
fn a_completed_or_foreign_read_fence_cannot_be_completed_again() {
    let mut first = bounded(2, 8);
    let owner = tenant("tenant-a");
    let model = instance_model("kv-model-a");
    let id = tenant_cache(&mut first, &owner, model.clone(), KvCachePolicy::default());
    first.prefill_completed(&id, 2).unwrap();
    let fence = first.begin_read(&owner, &id).unwrap();
    let stale = fence.clone();
    first.complete_read(&owner, fence).unwrap();
    let before = first.page_pool_stats();
    assert_eq!(
        first.complete_read(&owner, stale),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(first.page_pool_stats(), before);

    // A fence taken on another manager is refused here, even when its token
    // equals an open fence of this manager: both number their fences alike.
    let open = first.begin_read(&owner, &id).unwrap();
    let mut other = bounded(2, 8);
    let other_id = tenant_cache(&mut other, &owner, model, KvCachePolicy::default());
    other.prefill_completed(&other_id, 2).unwrap();
    // Warm up one fence on `other` so its next fence has the token `open` holds.
    let warm = other.begin_read(&owner, &other_id).unwrap();
    other.complete_read(&owner, warm).unwrap();
    let foreign = other.begin_read(&owner, &other_id).unwrap();
    assert_eq!(foreign.completion_token(), open.completion_token());
    let before = first.page_pool_stats();
    assert!(first.complete_read(&owner, foreign).is_err());
    assert_eq!(first.page_pool_stats(), before);
    assert_eq!(first.page_pool().open_fences(), 1);
    first.complete_read(&owner, open).unwrap();
    assert_eq!(first.page_pool().open_fences(), 0);
}

#[test]
fn another_tenants_fork_is_invisible_and_leaves_the_owners_pages_alone() {
    let mut manager = bounded(2, 16);
    let a = tenant("tenant-a");
    let b = tenant("tenant-b");
    let model = instance_model("kv-model-a");
    let source = tenant_cache(&mut manager, &a, model.clone(), sharing_policy());
    manager.prefill_completed(&source, 4).unwrap();
    let child = manager
        .fork_prefix(
            &a,
            &source,
            &compatibility(model.clone()),
            KvForkScope::Full,
        )
        .unwrap();
    let stats = manager.page_pool_stats();
    assert_eq!(stats.shared_pages, 2);

    assert_eq!(manager.caches_for_tenant(&b).count(), 0);
    assert_eq!(manager.caches_for_tenant(&a).count(), 2);
    assert_eq!(
        manager.page_metadata_for_tenant(&b, &child),
        Err(KvCacheError::CacheNotFound)
    );
    assert_eq!(
        manager.fork_prefix(&b, &source, &compatibility(model), KvForkScope::Full),
        Err(KvCacheError::CacheNotFound)
    );
    // The refused fork took no reference on the shared pages.
    assert_eq!(manager.page_pool_stats(), stats);

    // Tenant b's own cache starts with no pages and sees none of a's.
    let own = tenant_cache(
        &mut manager,
        &b,
        instance_model("kv-model-a"),
        KvCachePolicy::default(),
    );
    assert_eq!(
        manager
            .page_metadata_for_tenant(&b, &own)
            .unwrap()
            .page_count,
        0
    );
    assert_eq!(manager.caches_for_tenant(&b).count(), 1);
    assert_eq!(manager.page_pool_stats(), stats);
}

#[test]
fn releasing_a_session_releases_its_forks_and_nothing_of_another_session() {
    let mut manager = bounded(2, 16);
    let owner = tenant("tenant-a");
    let first = session_cache(&mut manager, &owner, "session-a");
    manager.prefill_completed(&first, 3).unwrap();
    let fork = manager
        .fork_prefix(
            &owner,
            &first,
            &compatibility(instance_model("kv-model-a")),
            KvForkScope::Full,
        )
        .unwrap();
    let other = session_cache(&mut manager, &owner, "session-b");
    manager.prefill_completed(&other, 2).unwrap();
    assert_eq!(manager.page_pool_stats().live_pages, 3);

    let mut released = manager
        .release_session_caches(&InferenceSessionId::new("session-a").unwrap())
        .unwrap();
    released.sort();
    let mut expected = vec![first.clone(), fork.clone()];
    expected.sort();
    assert_eq!(released, expected);
    assert_eq!(manager.page_pool_stats().live_pages, 1);
    assert_eq!(manager.page_metadata(&other).unwrap().page_count, 1);
    assert_eq!(
        manager.cache(&other).unwrap().lifecycle,
        KvCacheLifecycleState::Ready
    );
}
