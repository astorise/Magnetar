use super::*;
use crate::kv_page_pool::KvPagePool;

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
