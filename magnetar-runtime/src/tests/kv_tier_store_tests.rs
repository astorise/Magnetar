use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::{KvPagePool, KvPagePoolConfig, KvPagePoolError};
use crate::kv_tier_store::{
    KvTier, KvTierError, KvTierStore, ReprefillModel, RestoreFallback, RestoreOutcome, TierSpec,
};

const PAGE_TOKENS: u32 = 4;
const ROW_WIDTH: u32 = 3;
const SOURCE_TOKENS: u32 = 6;

fn id(value: &str) -> KvCacheId {
    KvCacheId::new(value).expect("test identity is valid")
}

fn spec(tier: KvTier, capacity_bytes: u64, fixed_units: u64, units_per_kib: u64) -> TierSpec {
    TierSpec {
        tier,
        capacity_bytes,
        fixed_units,
        units_per_kib,
    }
}

fn specs() -> Vec<TierSpec> {
    vec![
        spec(KvTier::Gpu, 64, 2, 10),
        spec(KvTier::Ram, 4096, 1, 4),
        spec(KvTier::Ssd, 1 << 20, 50, 20),
    ]
}

fn store(reprefill_units_per_token: u64) -> KvTierStore {
    KvTierStore::new(
        &specs(),
        256,
        ReprefillModel {
            units_per_token: reprefill_units_per_token,
        },
    )
    .expect("tier store configuration is valid")
}

fn pool(page_count: u32) -> KvPagePool {
    KvPagePool::new(KvPagePoolConfig {
        page_size_tokens: PAGE_TOKENS,
        page_count,
        row_width: ROW_WIDTH,
    })
    .expect("pool configuration is valid")
}

/// Deterministic, distinct rows: token `t`, value `k` is `t * 10 + k + 0.5`.
fn rows(tokens: u32) -> Vec<f32> {
    (0..tokens)
        .flat_map(|t| (0..ROW_WIDTH).map(move |k| (t * 10 + k) as f32 + 0.5))
        .collect()
}

/// A pool holding one committed session `s1` of `SOURCE_TOKENS` rows.
fn source_pool(page_count: u32) -> KvPagePool {
    let mut pool = pool(page_count);
    pool.create_sequence(id("s1")).expect("source created");
    pool.append(&id("s1"), &rows(SOURCE_TOKENS))
        .expect("source rows appended");
    pool
}

fn read_back(pool: &mut KvPagePool, session: &str, tokens: u32) -> Vec<f32> {
    let fence = pool.begin_read(&id(session)).expect("read fence");
    let mut out = Vec::new();
    for position in 0..tokens {
        out.extend_from_slice(pool.read_row(&fence, position).expect("row readable"));
    }
    pool.complete_read(fence).expect("read completes");
    out
}

fn offloaded(tier: KvTier) -> (KvPagePool, KvTierStore) {
    let mut pool = source_pool(16);
    let mut tiers = store(100);
    tiers
        .offload(&mut pool, &id("s1"), tier)
        .expect("offload admitted");
    (pool, tiers)
}

fn restore_refused(
    tiers: &mut KvTierStore,
    pool: &mut KvPagePool,
    target: &str,
) -> Result<RestoreOutcome, KvTierError> {
    tiers.restore(pool, &id("s1"), id(target), RestoreFallback::Refuse)
}

#[test]
fn offload_then_restore_binds_fresh_leases_and_reads_back_the_same_rows() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    assert_eq!(pool.stats().free_pages, 16, "source leases are returned");
    assert!(pool.token_count(&id("s1")).is_err());
    assert!(tiers.contains(&id("s1")));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 72);

    let outcome = tiers
        .restore(&mut pool, &id("s1"), id("s2"), RestoreFallback::Refuse)
        .expect("restore admitted");
    let RestoreOutcome::Restored(session) = outcome else {
        panic!("expected a restore, found {outcome:?}");
    };
    assert_eq!(session.id, id("s2"));
    assert_eq!(session.tokens, SOURCE_TOKENS);
    assert_eq!(session.pages, 2);
    assert_eq!(pool.token_count(&id("s2")), Ok(SOURCE_TOKENS));
    assert_eq!(pool.stats().free_pages, 16 - 2);
    assert_eq!(
        read_back(&mut pool, "s2", SOURCE_TOKENS),
        rows(SOURCE_TOKENS)
    );
    assert!(!tiers.contains(&id("s1")));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 0);
}

#[test]
fn transfer_cost_is_declared_units_and_is_compared_with_reprefill() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    let comparison = tiers.compare_cost(&id("s1")).expect("copy is stored");
    // 72 bytes is one KiB rounded up: fixed 1 + 4 per KiB.
    assert_eq!(comparison.restore_units, 5);
    // Six tokens at 100 units each.
    assert_eq!(comparison.reprefill_units, 600);
    assert!(comparison.restore_is_cheaper());

    let RestoreOutcome::Restored(session) = tiers
        .restore(&mut pool, &id("s1"), id("s2"), RestoreFallback::Refuse)
        .expect("restore admitted")
    else {
        panic!("expected a restore");
    };
    assert_eq!(session.transfer_units, 5);
    assert_eq!(session.cost, comparison);

    let mut cheap_reprefill = store(0);
    let mut pool = source_pool(16);
    cheap_reprefill
        .offload(&mut pool, &id("s1"), KvTier::Ram)
        .expect("offload admitted");
    let comparison = cheap_reprefill.compare_cost(&id("s1")).expect("stored");
    assert_eq!(comparison.reprefill_units, 0);
    assert!(
        !comparison.restore_is_cheaper(),
        "a restore that costs more than re-prefill is not preferred"
    );
}

#[test]
fn offload_refused_by_a_full_tier_changes_neither_the_pool_nor_the_tier() {
    let mut pool = source_pool(16);
    let mut tiers = store(100);
    // The Gpu tier holds 64 bytes; the copy needs 72.
    let error = tiers
        .offload(&mut pool, &id("s1"), KvTier::Gpu)
        .unwrap_err();
    assert_eq!(
        error,
        KvTierError::CapacityExceeded {
            tier: KvTier::Gpu,
            needed: 72,
            free: 64,
        }
    );
    assert_eq!(pool.token_count(&id("s1")), Ok(SOURCE_TOKENS));
    assert_eq!(pool.stats().free_pages, 16 - 2);
    assert!(!tiers.contains(&id("s1")));
    assert_eq!(tiers.used_bytes(KvTier::Gpu), 0);
}

#[test]
fn a_page_above_the_transfer_bound_fails_the_offload_and_keeps_the_source() {
    let mut pool = source_pool(16);
    // A page of four tokens is 48 bytes; a 16-byte bound refuses it.
    let mut tiers = KvTierStore::new(&specs(), 16, ReprefillModel { units_per_token: 1 })
        .expect("valid configuration");
    let error = tiers
        .offload(&mut pool, &id("s1"), KvTier::Ram)
        .unwrap_err();
    assert_eq!(
        error,
        KvTierError::TransferTooLarge {
            limit: 16,
            requested: 48,
        }
    );
    assert_eq!(pool.token_count(&id("s1")), Ok(SOURCE_TOKENS));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 0);
}

#[test]
fn a_corrupted_page_fails_the_whole_restore_and_reuses_nothing() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    let free_before = pool.stats().free_pages;
    // Flip a bit in page 1 (the second page), not in the first.
    tiers.tamper_for_test(&id("s1"), 1, 5);
    let error = restore_refused(&mut tiers, &mut pool, "s2").unwrap_err();
    assert_eq!(error, KvTierError::Corrupted { page: 1 });
    assert!(pool.token_count(&id("s2")).is_err());
    assert_eq!(pool.stats().free_pages, free_before);
    assert!(tiers.contains(&id("s1")), "the copy is kept for diagnosis");
    assert_eq!(tiers.used_bytes(KvTier::Ram), 72);
}

#[test]
fn a_corrupted_copy_re_prefills_only_when_the_caller_authorises_it() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    tiers.tamper_for_test(&id("s1"), 0, 0);
    let outcome = tiers
        .restore(
            &mut pool,
            &id("s1"),
            id("s2"),
            RestoreFallback::ReprefillAuthorized {
                tokens: SOURCE_TOKENS,
            },
        )
        .expect("the authorised fallback is reported, not an error");
    assert_eq!(
        outcome,
        RestoreOutcome::Reprefill {
            reason: KvTierError::Corrupted { page: 0 },
            tokens: SOURCE_TOKENS,
            reprefill_units: 600,
        }
    );
    // The pool holds nothing for the restore target: no stale KV was bound.
    assert!(pool.token_count(&id("s2")).is_err());
}

#[test]
fn a_copy_still_being_written_fails_the_restore_atomically() {
    let mut pool = source_pool(16);
    let mut tiers = store(100);
    // Begin a copy and write only its first page: the second is still in flight.
    tiers
        .begin_write(
            &id("s1"),
            KvTier::Ram,
            SOURCE_TOKENS,
            ROW_WIDTH,
            PAGE_TOKENS,
        )
        .expect("copy opened");
    let first_page: Vec<u8> = rows(PAGE_TOKENS)
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    tiers
        .write_page(&id("s1"), &first_page)
        .expect("first page written");
    let error = restore_refused(&mut tiers, &mut pool, "s2").unwrap_err();
    assert_eq!(error, KvTierError::StillBeingWritten { page: 1 });
    assert!(pool.token_count(&id("s2")).is_err());
    assert_eq!(pool.stats().free_pages, 16 - 2);

    // Sealing an incomplete copy is refused, so it stays unrestorable.
    assert_eq!(
        tiers.commit_write(&id("s1")),
        Err(KvTierError::PageCountMismatch {
            expected: 2,
            found: 1,
        })
    );
    let error = restore_refused(&mut tiers, &mut pool, "s2").unwrap_err();
    assert_eq!(error, KvTierError::StillBeingWritten { page: 1 });
}

#[test]
fn an_unavailable_tier_fails_the_restore_and_the_copy_survives_recovery() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    tiers
        .set_available(KvTier::Ram, false)
        .expect("tier is configured");
    assert_eq!(
        restore_refused(&mut tiers, &mut pool, "s2").unwrap_err(),
        KvTierError::TierUnavailable(KvTier::Ram)
    );
    assert!(pool.token_count(&id("s2")).is_err());

    tiers
        .set_available(KvTier::Ram, true)
        .expect("tier is configured");
    let outcome = restore_refused(&mut tiers, &mut pool, "s2").expect("restore after recovery");
    assert!(matches!(outcome, RestoreOutcome::Restored(_)));
    assert_eq!(
        read_back(&mut pool, "s2", SOURCE_TOKENS),
        rows(SOURCE_TOKENS)
    );
}

#[test]
fn a_restored_copy_cannot_be_restored_twice() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    restore_refused(&mut tiers, &mut pool, "s2").expect("first restore");
    assert_eq!(
        restore_refused(&mut tiers, &mut pool, "s3").unwrap_err(),
        KvTierError::NotStored(id("s1"))
    );
    assert!(pool.token_count(&id("s3")).is_err());
}

#[test]
fn a_restore_onto_an_existing_target_is_refused_and_keeps_the_copy() {
    let (mut pool, mut tiers) = offloaded(KvTier::Ram);
    pool.create_sequence(id("taken")).expect("target exists");
    assert_eq!(
        tiers
            .restore(&mut pool, &id("s1"), id("taken"), RestoreFallback::Refuse)
            .unwrap_err(),
        KvTierError::TargetExists(id("taken"))
    );
    assert!(tiers.contains(&id("s1")));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 72);
}

#[test]
fn a_restore_the_pool_cannot_admit_leaves_the_copy_and_the_pool_as_they_were() {
    // Two pages in total: the offloaded session needs both, so a second
    // session holding them leaves no room for the restore.
    let mut pool = source_pool(2);
    let mut tiers = store(100);
    tiers
        .offload(&mut pool, &id("s1"), KvTier::Ram)
        .expect("offload admitted");
    pool.create_sequence(id("other")).expect("other created");
    pool.append(&id("other"), &rows(8))
        .expect("other fills the pool");
    let free_before = pool.stats().free_pages;

    let error = restore_refused(&mut tiers, &mut pool, "s2").unwrap_err();
    assert!(matches!(
        error,
        KvTierError::Pool(KvPagePoolError::PoolExhausted { .. })
    ));
    assert!(pool.token_count(&id("s2")).is_err());
    assert_eq!(pool.stats().free_pages, free_before);
    assert!(tiers.contains(&id("s1")));

    let outcome = tiers
        .restore(
            &mut pool,
            &id("s1"),
            id("s2"),
            RestoreFallback::ReprefillAuthorized {
                tokens: SOURCE_TOKENS,
            },
        )
        .expect("authorised fallback");
    assert!(matches!(outcome, RestoreOutcome::Reprefill { .. }));
}

#[test]
fn offload_is_completion_aware_and_pinned_pages_wait_for_their_fence() {
    let mut pool = source_pool(16);
    let mut tiers = store(100);
    // A reader holds the source's pages while the offload runs.
    let reader = pool.begin_read(&id("s1")).expect("reader pins the pages");
    tiers
        .offload(&mut pool, &id("s1"), KvTier::Ram)
        .expect("offload admitted");
    let stats = pool.stats();
    assert_eq!(stats.pending_recycle_pages, 2, "pinned pages are not free");
    assert_eq!(stats.free_pages, 14);
    assert_eq!(pool.open_fences(), 1);

    pool.complete_read(reader).expect("reader completes");
    let stats = pool.stats();
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.free_pages, 16);
}

#[test]
fn offload_of_an_unknown_session_is_refused_without_touching_any_tier() {
    let mut pool = source_pool(16);
    let mut tiers = store(100);
    assert!(
        tiers
            .offload(&mut pool, &id("missing"), KvTier::Ram)
            .is_err()
    );
    assert_eq!(tiers.used_bytes(KvTier::Ram), 0);
    assert_eq!(pool.token_count(&id("s1")), Ok(SOURCE_TOKENS));
}

#[test]
fn an_empty_session_round_trips_through_a_tier() {
    let mut pool = pool(4);
    pool.create_sequence(id("s1")).expect("created");
    let mut tiers = store(100);
    tiers
        .offload(&mut pool, &id("s1"), KvTier::Ssd)
        .expect("offload admitted");
    let outcome = restore_refused(&mut tiers, &mut pool, "s2").expect("restore");
    assert!(matches!(outcome, RestoreOutcome::Restored(ref session) if session.tokens == 0));
    assert_eq!(pool.token_count(&id("s2")), Ok(0));
}

#[test]
fn a_page_of_the_wrong_shape_is_refused_when_written() {
    let mut tiers = store(100);
    tiers
        .begin_write(
            &id("s1"),
            KvTier::Ram,
            SOURCE_TOKENS,
            ROW_WIDTH,
            PAGE_TOKENS,
        )
        .expect("copy opened");
    // The first page must hold four tokens of three values: 48 bytes.
    assert_eq!(
        tiers.write_page(&id("s1"), &[0u8; 40]),
        Err(KvTierError::PageShapeMismatch { page: 0 })
    );
}

#[test]
fn invalid_tier_configurations_are_refused() {
    let duplicate = [spec(KvTier::Ram, 8, 0, 0), spec(KvTier::Ram, 8, 0, 0)];
    assert_eq!(
        KvTierStore::new(&duplicate, 8, ReprefillModel { units_per_token: 0 }),
        Err(KvTierError::InvalidSpec(KvTier::Ram))
    );
    assert!(KvTierStore::new(&specs(), 0, ReprefillModel { units_per_token: 0 }).is_err());
}

#[test]
fn a_restore_into_a_pool_of_another_row_width_is_refused_and_keeps_the_copy() {
    let (_, mut tiers) = offloaded(KvTier::Ram);
    let mut narrow = KvPagePool::new(KvPagePoolConfig {
        page_size_tokens: PAGE_TOKENS,
        page_count: 16,
        row_width: 2,
    })
    .expect("pool configuration is valid");
    let error = restore_refused(&mut tiers, &mut narrow, "t1").unwrap_err();
    assert_eq!(
        error,
        KvTierError::RowWidthMismatch {
            stored: ROW_WIDTH,
            pool: 2,
        }
    );
    assert!(narrow.token_count(&id("t1")).is_err());
    let mut right = pool(16);
    assert!(matches!(
        restore_refused(&mut tiers, &mut right, "t1"),
        Ok(RestoreOutcome::Restored(_))
    ));
}

#[test]
fn an_overflowing_transfer_cost_fails_the_offload_and_keeps_the_source() {
    let mut pool = source_pool(16);
    let mut tiers = KvTierStore::new(
        &[spec(KvTier::Ram, 4096, 1, u64::MAX)],
        256,
        ReprefillModel { units_per_token: 1 },
    )
    .expect("valid configuration");
    let error = tiers
        .offload(&mut pool, &id("s1"), KvTier::Ram)
        .unwrap_err();
    assert_eq!(error, KvTierError::Arithmetic);
    assert_eq!(pool.token_count(&id("s1")), Ok(SOURCE_TOKENS));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 0);
    assert!(pool.begin_read(&id("s1")).is_ok());
}

#[test]
fn a_paged_write_is_refused_for_an_id_already_stored_as_an_opaque_entry() {
    let mut tiers = store(100);
    tiers
        .put_entry(&id("s1"), KvTier::Ram, b"snapshot")
        .expect("opaque entry stored");
    let used = tiers.used_bytes(KvTier::Ram);

    let begin = tiers.begin_write(
        &id("s1"),
        KvTier::Ram,
        SOURCE_TOKENS,
        ROW_WIDTH,
        PAGE_TOKENS,
    );
    assert_eq!(begin, Err(KvTierError::AlreadyStored(id("s1"))));

    let mut pool = source_pool(16);
    let offload = tiers.offload(&mut pool, &id("s1"), KvTier::Ram);
    assert_eq!(offload.unwrap_err(), KvTierError::AlreadyStored(id("s1")));

    // Neither refusal reserved anything or touched the pool.
    assert_eq!(tiers.used_bytes(KvTier::Ram), used);
    assert_eq!(pool.token_count(&id("s1")), Ok(SOURCE_TOKENS));
    assert_eq!(
        tiers.read_entry(&id("s1")).as_deref().ok(),
        Some(&b"snapshot"[..])
    );
}
