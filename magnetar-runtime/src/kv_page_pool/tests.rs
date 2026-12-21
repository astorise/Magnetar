use super::*;

fn id(value: &str) -> KvCacheId {
    KvCacheId::new(value).expect("test identity is valid")
}

fn pool(page_count: u32, page_size_tokens: u32, row_width: u32) -> KvPagePool {
    KvPagePool::new(KvPagePoolConfig {
        page_size_tokens,
        page_count,
        row_width,
    })
    .expect("test pool configuration is valid")
}

/// `count` token rows of `width` elements, row `t` holding `start + t`.
fn rows(start: f32, count: usize, width: usize) -> Vec<f32> {
    (0..count)
        .flat_map(|token| std::iter::repeat_n(start + token as f32, width))
        .collect()
}

fn row(pool: &KvPagePool, fence: &KvReadFence, position: u32) -> Vec<f32> {
    pool.read_row(fence, position)
        .expect("row is readable under its fence")
        .to_vec()
}

#[test]
fn config_rejects_zero_dimensions_and_overflowing_storage() {
    for config in [
        KvPagePoolConfig {
            page_size_tokens: 0,
            page_count: 1,
            row_width: 1,
        },
        KvPagePoolConfig {
            page_size_tokens: 1,
            page_count: 0,
            row_width: 1,
        },
        KvPagePoolConfig {
            page_size_tokens: 1,
            page_count: 1,
            row_width: 0,
        },
        KvPagePoolConfig {
            page_size_tokens: u32::MAX,
            page_count: u32::MAX,
            row_width: u32::MAX,
        },
    ] {
        assert_eq!(
            KvPagePool::new(config).err(),
            Some(KvPagePoolError::InvalidConfig)
        );
    }
}

#[test]
fn append_fills_pages_seals_full_ones_and_reports_fragmentation_separately() {
    let mut pool = pool(4, 4, 2);
    pool.create_sequence(id("seq-a")).unwrap();

    let outcome = pool.append(&id("seq-a"), &rows(0.0, 6, 2)).unwrap();

    assert_eq!(outcome.tokens_appended, 6);
    assert_eq!(outcome.token_count, 6);
    assert_eq!(outcome.pages_allocated, 2);
    assert_eq!(outcome.copy_on_write_copies, 0);
    let stats = pool.stats();
    assert_eq!(stats.live_pages, 2);
    assert_eq!(stats.free_pages, 2);
    assert_eq!(stats.sealed_pages, 1);
    assert_eq!(stats.occupied_token_slots, 6);
    assert_eq!(stats.internal_fragmentation_slots, 2);
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.pressure, KvPoolPressure::Available);

    let metadata = pool.page_metadata(&id("seq-a")).unwrap();
    assert_eq!(
        metadata,
        KvCachePageMetadata {
            page_size_tokens: 4,
            page_count: 2,
            occupied_pages: 2,
            reusable_free_pages: 2,
            prefix_shared_pages: 0,
        }
    );
}

#[test]
fn reads_return_committed_rows_only_under_a_live_fence() {
    let mut pool = pool(4, 2, 2);
    pool.create_sequence(id("seq-a")).unwrap();
    pool.append(&id("seq-a"), &rows(0.0, 5, 2)).unwrap();

    let fence = pool.begin_read(&id("seq-a")).unwrap();
    assert_eq!(fence.token_count(), 5);
    assert_eq!(row(&pool, &fence, 4), vec![4.0, 4.0]);
    assert_eq!(
        pool.read_row(&fence, 5),
        Err(KvPagePoolError::PositionOutOfRange)
    );

    let stale = fence.clone();
    pool.complete_read(fence).unwrap();
    assert_eq!(
        pool.read_row(&stale, 0),
        Err(KvPagePoolError::FenceNotFound)
    );
    assert_eq!(
        pool.complete_read(stale),
        Err(KvPagePoolError::FenceNotFound)
    );
}

#[test]
fn malformed_rows_are_rejected_without_changing_the_sequence() {
    let mut pool = pool(2, 2, 2);
    pool.create_sequence(id("seq-a")).unwrap();

    assert_eq!(
        pool.append(&id("seq-a"), &[1.0, 2.0, 3.0]),
        Err(KvPagePoolError::InvalidRowShape {
            row_width: 2,
            elements: 3,
        })
    );
    assert_eq!(pool.token_count(&id("seq-a")), Ok(0));
    assert_eq!(pool.stats().free_pages, 2);
}

#[test]
fn sealed_prefix_fork_shares_pages_and_recycles_only_unreferenced_ones() {
    let mut pool = pool(8, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::SealedPrefix)
        .unwrap();
    assert_eq!(pool.token_count(&id("b")), Ok(4));
    assert_eq!(pool.pages_of(&id("b")), pool.pages_of(&id("a")));
    assert_eq!(pool.stats().shared_pages, 2);
    assert_eq!(pool.stats().free_pages, 6);

    // Each owner appends into its own fresh page: nothing shared is copied.
    let a_append = pool.append(&id("a"), &rows(10.0, 1, 1)).unwrap();
    let b_append = pool.append(&id("b"), &rows(100.0, 2, 1)).unwrap();
    assert_eq!(a_append.copy_on_write_copies, 0);
    assert_eq!(b_append.copy_on_write_copies, 0);
    assert_eq!(a_append.pages_allocated, 1);
    assert_eq!(b_append.pages_allocated, 1);

    let a_fence = pool.begin_read(&id("a")).unwrap();
    let b_fence = pool.begin_read(&id("b")).unwrap();
    assert_eq!(row(&pool, &a_fence, 0), vec![0.0]);
    assert_eq!(row(&pool, &a_fence, 4), vec![10.0]);
    assert_eq!(row(&pool, &b_fence, 0), vec![0.0]);
    assert_eq!(row(&pool, &b_fence, 4), vec![100.0]);
    assert_eq!(row(&pool, &b_fence, 5), vec![101.0]);
    pool.complete_read(a_fence).unwrap();
    pool.complete_read(b_fence).unwrap();

    // Releasing one owner keeps the shared pages for the other.
    pool.release(&id("a")).unwrap();
    assert_eq!(pool.stats().free_pages, 5);
    assert_eq!(pool.stats().shared_pages, 0);
    pool.release(&id("b")).unwrap();
    let stats = pool.stats();
    assert_eq!(stats.free_pages, 8);
    assert_eq!(stats.live_pages, 0);
    assert_eq!(stats.reclaimed_pages, 4);
}

#[test]
fn append_to_shared_partial_tail_copies_on_write_and_isolates_mutations() {
    let mut pool = pool(8, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 5, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::Full).unwrap();
    let shared_tail = pool.pages_of(&id("a")).unwrap()[2];
    assert_eq!(pool.stats().shared_pages, 3);
    assert_eq!(pool.page_metadata(&id("b")).unwrap().prefix_shared_pages, 3);

    let a_append = pool.append(&id("a"), &rows(50.0, 1, 1)).unwrap();
    assert_eq!(a_append.copy_on_write_copies, 1);
    assert_eq!(a_append.pages_allocated, 0);
    assert_ne!(pool.pages_of(&id("a")).unwrap()[2], shared_tail);
    assert_eq!(pool.pages_of(&id("b")).unwrap()[2], shared_tail);
    assert_eq!(pool.stats().copy_on_write_copies, 1);

    // B now holds the old tail alone, so its own append writes in place.
    let b_append = pool.append(&id("b"), &rows(99.0, 1, 1)).unwrap();
    assert_eq!(b_append.copy_on_write_copies, 0);
    assert_eq!(pool.stats().copy_on_write_copies, 1);

    let a_fence = pool.begin_read(&id("a")).unwrap();
    let b_fence = pool.begin_read(&id("b")).unwrap();
    assert_eq!(row(&pool, &a_fence, 4), vec![4.0]);
    assert_eq!(row(&pool, &a_fence, 5), vec![50.0]);
    assert_eq!(row(&pool, &b_fence, 4), vec![4.0]);
    assert_eq!(row(&pool, &b_fence, 5), vec![99.0]);
    pool.complete_read(a_fence).unwrap();
    pool.complete_read(b_fence).unwrap();
}

#[test]
fn sole_owner_partial_tail_is_written_in_place() {
    let mut pool = pool(2, 4, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 3, 1)).unwrap();

    let outcome = pool.append(&id("a"), &rows(3.0, 1, 1)).unwrap();

    assert_eq!(outcome.copy_on_write_copies, 0);
    assert_eq!(outcome.pages_allocated, 0);
    assert_eq!(pool.stats().copy_on_write_copies, 0);
}

#[test]
fn cancelled_read_keeps_pages_leased_until_completion() {
    let mut pool = pool(4, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();

    pool.cancel(&id("a")).unwrap();

    assert_eq!(
        pool.sequence_state(&id("a")),
        Ok(KvSequenceState::Cancelled)
    );
    assert_eq!(
        pool.append(&id("a"), &rows(4.0, 1, 1)),
        Err(KvPagePoolError::SequenceNotActive(
            KvSequenceState::Cancelled
        ))
    );
    assert_eq!(
        pool.begin_read(&id("a")),
        Err(KvPagePoolError::SequenceNotActive(
            KvSequenceState::Cancelled
        ))
    );
    // The in-flight read still sees its rows, and its pages are not free.
    assert_eq!(row(&pool, &fence, 3), vec![3.0]);
    let stats = pool.stats();
    assert_eq!(stats.free_pages, 2);
    assert_eq!(stats.pending_recycle_pages, 2);
    // Two pages are still free, so the pool is not under pressure yet.
    assert_eq!(stats.pressure, KvPoolPressure::Available);

    pool.complete_read(fence).unwrap();
    let stats = pool.stats();
    assert_eq!(stats.free_pages, 4);
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.pressure, KvPoolPressure::Available);
}

#[test]
fn pending_recycle_is_awaiting_recycle_not_true_exhaustion() {
    let mut pool = pool(2, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    pool.release(&id("a")).unwrap();
    pool.create_sequence(id("b")).unwrap();

    assert_eq!(pool.pressure(), KvPoolPressure::AwaitingRecycle);
    assert_eq!(
        pool.append(&id("b"), &rows(0.0, 1, 1)),
        Err(KvPagePoolError::AwaitingRecycle {
            needed: 1,
            free: 0,
            pending_recycle: 2,
        })
    );
    assert_eq!(pool.token_count(&id("b")), Ok(0));

    pool.complete_read(fence).unwrap();
    assert!(pool.append(&id("b"), &rows(0.0, 1, 1)).is_ok());
}

#[test]
fn true_exhaustion_returns_a_structured_result_and_changes_nothing() {
    let mut pool = pool(2, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    pool.create_sequence(id("b")).unwrap();
    let pages_before = pool.pages_of(&id("a")).unwrap().to_vec();

    assert_eq!(pool.pressure(), KvPoolPressure::Exhausted);
    assert_eq!(
        pool.append(&id("b"), &rows(0.0, 1, 1)),
        Err(KvPagePoolError::PoolExhausted {
            needed: 1,
            free: 0,
            pending_recycle: 0,
        })
    );
    assert_eq!(pool.token_count(&id("a")), Ok(4));
    assert_eq!(pool.pages_of(&id("a")).unwrap(), pages_before.as_slice());
    assert_eq!(pool.token_count(&id("b")), Ok(0));
    assert_eq!(pool.stats().free_pages, 0);
}

#[test]
fn failed_copy_on_write_append_is_transactional() {
    let mut pool = pool(3, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 3, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::Full).unwrap();
    let before = pool.stats();
    let pages_before = pool.pages_of(&id("a")).unwrap().to_vec();

    // Needs one copy of the shared tail plus one new page, with one free.
    assert_eq!(
        pool.append(&id("a"), &rows(3.0, 3, 1)),
        Err(KvPagePoolError::PoolExhausted {
            needed: 2,
            free: 1,
            pending_recycle: 0,
        })
    );
    assert_eq!(pool.stats(), before);
    assert_eq!(pool.pages_of(&id("a")).unwrap(), pages_before.as_slice());
    assert_eq!(pool.token_count(&id("a")), Ok(3));
    let fence = pool.begin_read(&id("a")).unwrap();
    assert_eq!(row(&pool, &fence, 2), vec![2.0]);
    pool.complete_read(fence).unwrap();
}

#[test]
fn forget_only_removes_inactive_sequences() {
    let mut pool = pool(2, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    assert_eq!(pool.forget(&id("a")), Err(KvPagePoolError::SequenceActive));
    pool.release(&id("a")).unwrap();
    pool.forget(&id("a")).unwrap();
    assert_eq!(
        pool.token_count(&id("a")),
        Err(KvPagePoolError::SequenceNotFound)
    );
    assert_eq!(pool.create_sequence(id("a")), Ok(()));
    assert_eq!(
        pool.create_sequence(id("a")),
        Err(KvPagePoolError::SequenceExists)
    );
}

/// Checks the bookkeeping that every operation must keep true.
fn assert_invariants(pool: &KvPagePool) {
    let page_size = pool.config.page_size_tokens;
    let page_count = pool.config.page_count as usize;
    let mut owners = vec![0u32; page_count];
    for sequence in pool.sequences.values() {
        if sequence.state != KvSequenceState::Active {
            assert!(sequence.pages.is_empty(), "retired sequence keeps pages");
        }
        for page in sequence.pages.iter() {
            owners[page.0 as usize] += 1;
        }
    }
    let mut fences = vec![0u32; page_count];
    for pages in pool.fences.values() {
        for page in pages.iter() {
            fences[page.0 as usize] += 1;
        }
    }
    let used = pool.alloc.slots.len();
    assert!(used <= page_count, "page table exceeds page count");
    let mut on_free_list = vec![false; page_count];
    for page in &pool.alloc.recycled {
        assert!(!on_free_list[page.0 as usize], "page listed free twice");
        on_free_list[page.0 as usize] = true;
    }
    let mut pending = 0u32;
    for index in 0..page_count {
        // Pages past the used table are fresh and free.
        let slot = pool.alloc.slots.get(index).copied().unwrap_or_default();
        assert_eq!(slot.owners, owners[index], "owner count of page {index}");
        assert_eq!(slot.fences, fences[index], "fence count of page {index}");
        let free = index >= used || on_free_list[index];
        assert_eq!(
            free,
            !slot.is_allocated(),
            "free list disagrees with refcounts for page {index}"
        );
        if slot.owners == 0 && slot.fences > 0 {
            pending += 1;
        }
        assert!(slot.occupied <= page_size);
        if slot.is_allocated() {
            assert!(slot.occupied > 0, "allocated page {index} holds no tokens");
        }
    }
    assert_eq!(
        pending, pool.alloc.pending_recycle,
        "pending-recycle counter drifted"
    );
    let stats = pool.stats();
    assert_eq!(
        stats.free_pages + stats.live_pages + stats.pending_recycle_pages,
        stats.page_count
    );
    assert_counters_match_scan(pool);
}

/// The incrementally kept counters must equal a full scan of the page table,
/// which is the definition they replace.
fn assert_counters_match_scan(pool: &KvPagePool) {
    let page_size = pool.config.page_size_tokens;
    let (mut live, mut shared, mut sealed, mut occupied, mut fragmented) =
        (0u32, 0u32, 0u32, 0u64, 0u64);
    for slot in pool.alloc.slots.iter().filter(|slot| slot.owners > 0) {
        live += 1;
        shared += u32::from(slot.owners > 1);
        sealed += u32::from(slot.occupied == page_size);
        occupied += u64::from(slot.occupied);
        fragmented += u64::from(page_size - slot.occupied);
    }
    let stats = pool.stats();
    assert_eq!(stats.live_pages, live, "live counter drifted");
    assert_eq!(stats.shared_pages, shared, "shared counter drifted");
    assert_eq!(stats.sealed_pages, sealed, "sealed counter drifted");
    assert_eq!(
        stats.occupied_token_slots, occupied,
        "occupied counter drifted"
    );
    assert_eq!(
        stats.internal_fragmentation_slots, fragmented,
        "fragmentation counter drifted"
    );
}

#[test]
fn truncate_releases_pages_that_lose_their_last_token() {
    let mut pool = pool(8, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 5, 1)).unwrap();
    assert_eq!(pool.stats().free_pages, 5);

    // 5 -> 4 keeps the partial tail's page and drops nothing.
    let outcome = pool.truncate(&id("a"), 1).unwrap();
    assert_eq!(outcome.token_count, 4);
    assert_eq!(outcome.pages_released, 1);
    assert_eq!(outcome.copy_on_write_copies, 0);
    assert_eq!(pool.stats().free_pages, 6);
    assert_eq!(pool.stats().occupied_token_slots, 4);
    assert_counters_match_scan(&pool);

    // Dropping to a partial page keeps it and shrinks its occupancy.
    let outcome = pool.truncate(&id("a"), 1).unwrap();
    assert_eq!(outcome.pages_released, 0);
    assert_eq!(pool.token_count(&id("a")), Ok(3));
    assert_eq!(pool.stats().occupied_token_slots, 3);
    assert_eq!(pool.stats().internal_fragmentation_slots, 1);

    // Appending after a rollback reuses the freed slots and rewrites the rows.
    pool.append(&id("a"), &rows(90.0, 1, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    assert_eq!(row(&pool, &fence, 2), vec![2.0]);
    assert_eq!(row(&pool, &fence, 3), vec![90.0]);
    pool.complete_read(fence).unwrap();
    assert_invariants(&pool);
}

#[test]
fn truncate_refuses_more_than_held_and_zero_is_a_no_op() {
    let mut pool = pool(4, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 3, 1)).unwrap();
    let before = pool.stats();
    assert_eq!(
        pool.truncate(&id("a"), 4),
        Err(KvPagePoolError::TruncateOutOfRange)
    );
    assert_eq!(pool.token_count(&id("a")), Ok(3));
    assert_eq!(pool.truncate(&id("a"), 0).unwrap().pages_released, 0);
    assert_eq!(pool.stats(), before);
    assert_invariants(&pool);
}

#[test]
fn truncate_of_a_shared_tail_copies_it_and_leaves_the_fork_intact() {
    let mut pool = pool(8, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 5, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::Full).unwrap();
    let shared_mid = pool.pages_of(&id("a")).unwrap()[1];

    // New length 3 ends mid-page in the shared page 1, so it is copied; page 2
    // loses its only token and is released by `a` alone.
    let outcome = pool.truncate(&id("a"), 2).unwrap();
    assert_eq!(outcome.token_count, 3);
    assert_eq!(outcome.copy_on_write_copies, 1);
    assert_eq!(outcome.pages_released, 1);
    assert_ne!(pool.pages_of(&id("a")).unwrap()[1], shared_mid);
    assert_eq!(pool.pages_of(&id("b")).unwrap()[1], shared_mid);
    assert_eq!(pool.token_count(&id("b")), Ok(5));
    assert_eq!(pool.stats().shared_pages, 1);

    // The fork still reads all five rows; the rolled-back owner has three.
    let b_fence = pool.begin_read(&id("b")).unwrap();
    assert_eq!(row(&pool, &b_fence, 4), vec![4.0]);
    pool.complete_read(b_fence).unwrap();
    assert_invariants(&pool);
}

#[test]
fn truncate_of_a_fenced_tail_keeps_pinned_rows_and_defers_recycle() {
    let mut pool = pool(4, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    let pinned_tail = pool.pages_of(&id("a")).unwrap()[1];

    // New length 3 ends mid-page in a page that a read pins: the tail is
    // copied, so the pinned page keeps its rows for the fence and the owner
    // drops it, which leaves it pending recycle.
    let outcome = pool.truncate(&id("a"), 1).unwrap();
    assert_eq!(outcome.copy_on_write_copies, 1);
    assert_eq!(outcome.pages_released, 0);
    assert_ne!(pool.pages_of(&id("a")).unwrap()[1], pinned_tail);
    assert_eq!(row(&pool, &fence, 2), vec![2.0]);
    assert_eq!(row(&pool, &fence, 3), vec![3.0]);
    assert_eq!(pool.stats().pending_recycle_pages, 1);
    assert_invariants(&pool);

    // Dropping to length 1 needs a copy of page 0, which the fence also pins,
    // and releases page 2 at once. Both pinned pages wait for the fence.
    let outcome = pool.truncate(&id("a"), 2).unwrap();
    assert_eq!(outcome.copy_on_write_copies, 1);
    assert_eq!(outcome.pages_released, 1);
    let stats = pool.stats();
    assert_eq!(stats.pending_recycle_pages, 2);
    assert_eq!(stats.free_pages, 1);
    assert_eq!(row(&pool, &fence, 0), vec![0.0]);
    assert_invariants(&pool);

    pool.complete_read(fence).unwrap();
    let stats = pool.stats();
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.live_pages, 1);
    assert_eq!(stats.free_pages, 3);
    assert_invariants(&pool);
}

#[test]
fn fence_snapshot_is_not_disturbed_by_later_appends_or_truncation() {
    let mut pool = pool(8, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    // Opening the read shares the page list; the owner's next page is not
    // visible through the fence and the fence's rows do not move.
    pool.append(&id("a"), &rows(40.0, 3, 1)).unwrap();
    pool.truncate(&id("a"), 5).unwrap();
    assert_eq!(fence.token_count(), 4);
    assert_eq!(row(&pool, &fence, 0), vec![0.0]);
    assert_eq!(row(&pool, &fence, 3), vec![3.0]);
    assert_invariants(&pool);
    pool.complete_read(fence).unwrap();
    assert_invariants(&pool);
}

#[test]
fn ledger_truncate_and_fork_track_tokens_without_rows() {
    let mut pool = KvPagePool::new_ledger(4, 4).unwrap();
    pool.create_sequence_with_tokens(id("a"), 10).unwrap();
    assert_eq!(pool.stats().free_pages, 1);
    pool.fork(&id("a"), id("b"), KvForkScope::SealedPrefix)
        .unwrap();
    assert_eq!(pool.token_count(&id("b")), Ok(8));
    // New length 7 ends mid-page in page 1, which `b` shares, so it is copied
    // using the one free page; page 2 is released.
    let outcome = pool.truncate(&id("a"), 3).unwrap();
    assert_eq!(pool.token_count(&id("a")), Ok(7));
    assert_eq!(outcome.copy_on_write_copies, 1);
    assert_eq!(pool.stats().free_pages, 1);
    pool.release(&id("a")).unwrap();
    assert_eq!(pool.stats().free_pages, 2);
    pool.release(&id("b")).unwrap();
    assert_eq!(pool.stats().free_pages, 4);
    assert_invariants(&pool);
}

#[test]
fn ledger_pool_accounts_pages_and_sharing_without_rows() {
    let mut pool = KvPagePool::new_ledger(2, 4).unwrap();
    assert!(!pool.stores_rows());
    pool.create_sequence(id("parent")).unwrap();
    let outcome = pool.append_tokens(&id("parent"), 3).unwrap();
    assert_eq!(outcome.token_count, 3);
    assert_eq!(outcome.pages_allocated, 2);
    assert_eq!(
        pool.append(&id("parent"), &[0.0]),
        Err(KvPagePoolError::NoRowStorage)
    );

    pool.fork(&id("parent"), id("child"), KvForkScope::Full)
        .unwrap();
    let child = pool.append_tokens(&id("child"), 1).unwrap();
    assert_eq!(child.copy_on_write_copies, 1);
    assert_eq!(child.token_count, 4);
    assert_eq!(pool.token_count(&id("parent")), Ok(3), "parent unaffected");
    assert_invariants(&pool);

    pool.release(&id("parent")).unwrap();
    pool.cancel(&id("child")).unwrap();
    assert_invariants(&pool);
    let stats = pool.stats();
    assert_eq!(stats.free_pages, 4, "all ledger pages return on retirement");
    assert_eq!(stats.pending_recycle_pages, 0);
}

#[test]
fn row_pool_refuses_token_only_appends() {
    let mut pool = pool(2, 2, 2);
    pool.create_sequence(id("seq-a")).unwrap();
    assert_eq!(
        pool.append_tokens(&id("seq-a"), 1),
        Err(KvPagePoolError::RowStorageRequired)
    );
}

#[test]
fn grow_adds_free_pages_and_keeps_existing_leases() {
    let mut pool = pool(1, 2, 1);
    pool.create_sequence(id("seq-a")).unwrap();
    pool.append(&id("seq-a"), &rows(7.0, 2, 1)).unwrap();
    pool.grow(2).unwrap();
    assert_eq!(pool.stats().page_count, 3);
    assert_eq!(pool.stats().free_pages, 2);
    pool.create_sequence(id("seq-b")).unwrap();
    pool.append(&id("seq-b"), &rows(1.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("seq-a")).unwrap();
    assert_eq!(row(&pool, &fence, 1), vec![8.0]);
    pool.complete_read(fence).unwrap();
    assert_invariants(&pool);
}

#[test]
fn large_budget_is_lazy_and_admission_is_incremental() {
    const PAGES: u32 = 1 << 20;
    let mut pool = KvPagePool::new_ledger(16, PAGES).unwrap();
    assert_eq!(pool.stats().free_pages, PAGES);
    pool.create_sequence(id("seq-a")).unwrap();
    // 33 tokens at 16 per page take three pages.
    pool.append_tokens(&id("seq-a"), 33).unwrap();
    assert_eq!(pool.alloc.slots.len(), 3, "only used pages have a slot");
    let stats = pool.stats();
    assert_eq!(stats.live_pages, 3);
    assert_eq!(stats.free_pages, PAGES - 3);
    assert_eq!(pool.check_append(&id("seq-a"), 1), Ok(()));
    assert_invariants(&pool);
}

#[test]
fn invariants_hold_under_a_deterministic_mixed_workload() {
    let width = 2usize;
    let mut pool = pool(16, 3, width as u32);
    let mut seed: u64 = 0x5eed_1234_abcd_0001;
    let mut next = move |bound: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % bound
    };
    let mut ids: Vec<KvCacheId> = Vec::new();
    let mut fences: Vec<KvReadFence> = Vec::new();
    let mut successful_appends = 0u32;
    let mut refused_appends = 0u32;

    for step in 0..600u32 {
        match next(6) {
            0 => {
                let name = id(&format!("s{step}"));
                pool.create_sequence(name.clone()).unwrap();
                ids.push(name);
            }
            1 | 2 if !ids.is_empty() => {
                let target = ids[next(ids.len() as u64) as usize].clone();
                let count = 1 + next(4) as usize;
                match pool.append(&target, &rows(step as f32, count, width)) {
                    Ok(_) => successful_appends += 1,
                    Err(KvPagePoolError::SequenceNotActive(_)) => {}
                    Err(_) => refused_appends += 1,
                }
            }
            3 if !ids.is_empty() => {
                let source = ids[next(ids.len() as u64) as usize].clone();
                let scope = if next(2) == 0 {
                    KvForkScope::Full
                } else {
                    KvForkScope::SealedPrefix
                };
                let child = id(&format!("f{step}"));
                if pool.fork(&source, child.clone(), scope).is_ok() {
                    ids.push(child);
                }
            }
            4 if !ids.is_empty() => {
                let index = next(ids.len() as u64) as usize;
                let target = ids[index].clone();
                if next(2) == 0 {
                    let _ = pool.cancel(&target);
                } else {
                    let _ = pool.release(&target);
                }
                if next(3) == 0 {
                    let _ = pool.forget(&target);
                }
            }
            _ if !ids.is_empty() => {
                if next(2) == 0 {
                    let target = ids[next(ids.len() as u64) as usize].clone();
                    if let Ok(fence) = pool.begin_read(&target) {
                        fences.push(fence);
                    }
                } else if !fences.is_empty() {
                    let index = next(fences.len() as u64) as usize;
                    let fence = fences.swap_remove(index);
                    pool.complete_read(fence).unwrap();
                }
            }
            _ => {}
        }
        assert_invariants(&pool);
    }

    assert!(successful_appends > 0, "workload never appended");
    assert!(
        refused_appends > 0,
        "workload never reached admission limits"
    );
    for fence in fences {
        pool.complete_read(fence).unwrap();
    }
    for name in &ids {
        let _ = pool.release(name);
    }
    assert_invariants(&pool);
    let stats = pool.stats();
    assert_eq!(stats.free_pages, stats.page_count);
    assert_eq!(stats.pressure, KvPoolPressure::Available);
}

/// Three four-token pages, all in use: a ten-token sequence whose sealed
/// prefix (pages 0 and 1) is forked. Truncating by three tokens keeps pages 0
/// and 1 and must copy page 1, which the fork shares, for the seven-token
/// tail. Page 2 is exclusively owned and loses its last owner, so it returns
/// to the free list at once and can supply that copy.
#[test]
fn truncate_admits_its_tail_copy_on_pages_it_drops() {
    let mut pool = pool(3, 4, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 10, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::SealedPrefix)
        .unwrap();
    assert_eq!(pool.stats().free_pages, 0);

    let outcome = pool.truncate(&id("a"), 3).unwrap();
    assert_eq!(outcome.token_count, 7);
    assert_eq!(outcome.pages_released, 1);
    assert_eq!(outcome.copy_on_write_copies, 1);
    assert_eq!(pool.stats().free_pages, 0);
    assert_eq!(pool.stats().pending_recycle_pages, 0);
    assert_eq!(pool.token_count(&id("b")), Ok(8));

    let a_fence = pool.begin_read(&id("a")).unwrap();
    assert_eq!(row(&pool, &a_fence, 6), vec![6.0]);
    pool.complete_read(a_fence).unwrap();
    let b_fence = pool.begin_read(&id("b")).unwrap();
    assert_eq!(row(&pool, &b_fence, 7), vec![7.0]);
    pool.complete_read(b_fence).unwrap();
    assert_invariants(&pool);
    assert_counters_match_scan(&pool);
}

/// The same pool, but the fork shares the whole sequence, so the dropped page
/// is still held by the fork and frees nothing. The tail copy has no page, so
/// the truncate is refused, and the refusal changes nothing.
#[test]
fn truncate_refuses_a_tail_copy_that_no_freed_page_can_supply() {
    let mut pool = pool(3, 4, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 10, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::Full).unwrap();
    let before = pool.stats();
    let pages_before = pool.pages_of(&id("a")).unwrap().to_vec();
    assert_eq!(
        pool.truncate(&id("a"), 3),
        Err(KvPagePoolError::PoolExhausted {
            needed: 1,
            free: 0,
            pending_recycle: 0,
        })
    );
    assert_eq!(pool.token_count(&id("a")), Ok(10));
    assert_eq!(pool.pages_of(&id("a")).unwrap(), pages_before.as_slice());
    assert_eq!(pool.stats(), before);
    assert_invariants(&pool);
}

/// A read fence pinning the dropped page does not make it free: the page only
/// goes pending recycle when `a` drops it, so the tail copy is still refused
/// until the fence completes.
#[test]
fn truncate_does_not_count_a_fenced_dropped_page_as_free() {
    let mut pool = pool(3, 4, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 10, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::SealedPrefix)
        .unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    let before = pool.stats();
    assert_eq!(
        pool.truncate(&id("a"), 3),
        Err(KvPagePoolError::PoolExhausted {
            needed: 1,
            free: 0,
            pending_recycle: 0,
        })
    );
    assert_eq!(pool.token_count(&id("a")), Ok(10));
    assert_eq!(pool.stats(), before);
    assert_invariants(&pool);
    pool.complete_read(fence).unwrap();
}

#[test]
fn cancel_around_a_refused_shared_tail_append_leaks_no_page() {
    let mut pool = pool(3, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 3, 1)).unwrap();
    pool.fork(&id("a"), id("b"), KvForkScope::Full).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();

    // The append needs a tail copy and a new page, and one page is free.
    assert!(pool.append(&id("a"), &rows(3.0, 3, 1)).is_err());
    pool.cancel(&id("a")).unwrap();
    pool.cancel(&id("b")).unwrap();

    // Both owners are gone, but the open read pins both pages.
    let stats = pool.stats();
    assert_eq!(stats.live_pages, 0);
    assert_eq!(stats.pending_recycle_pages, 2);
    assert_eq!(stats.free_pages, 1);
    assert_eq!(row(&pool, &fence, 2), vec![2.0]);

    pool.complete_read(fence).unwrap();
    let stats = pool.stats();
    assert_eq!(stats.live_pages, 0);
    assert_eq!(stats.pending_recycle_pages, 0);
    assert_eq!(stats.free_pages, 3, "every page is back in the free list");
    assert_invariants(&pool);
}

#[test]
fn awaiting_recycle_refuses_admission_without_state_change_and_recovers() {
    let mut pool = pool(2, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 4, 1)).unwrap();
    let fence = pool.begin_read(&id("a")).unwrap();
    pool.cancel(&id("a")).unwrap();
    pool.create_sequence(id("b")).unwrap();
    let before = pool.stats();
    let refusal = KvPagePoolError::AwaitingRecycle {
        needed: 1,
        free: 0,
        pending_recycle: 2,
    };

    assert_eq!(pool.pressure(), KvPoolPressure::AwaitingRecycle);
    assert_eq!(
        pool.append(&id("b"), &rows(0.0, 1, 1)),
        Err(refusal.clone())
    );
    assert_eq!(pool.check_append(&id("b"), 1), Err(refusal));
    assert_eq!(
        pool.create_sequence_with_tokens(id("c"), 1),
        Err(KvPagePoolError::AwaitingRecycle {
            needed: 1,
            free: 0,
            pending_recycle: 2,
        })
    );
    assert_eq!(pool.token_count(&id("b")), Ok(0));
    assert_eq!(
        pool.token_count(&id("c")),
        Err(KvPagePoolError::SequenceNotFound)
    );
    assert_eq!(pool.stats(), before);
    assert_eq!(row(&pool, &fence, 3), vec![3.0]);

    pool.complete_read(fence).unwrap();
    pool.append(&id("b"), &rows(0.0, 1, 1)).unwrap();
    assert_eq!(pool.token_count(&id("b")), Ok(1));
    assert_invariants(&pool);
}

#[test]
fn stale_and_foreign_fences_are_refused_without_state_change() {
    let mut pool = pool(4, 2, 1);
    pool.create_sequence(id("a")).unwrap();
    pool.append(&id("a"), &rows(0.0, 3, 1)).unwrap();
    let done = pool.begin_read(&id("a")).unwrap();
    let stale = done.clone();
    pool.complete_read(done).unwrap();
    let before = pool.stats();

    // A completed fence cannot be read or completed again.
    assert_eq!(
        pool.read_row(&stale, 0),
        Err(KvPagePoolError::FenceNotFound)
    );
    assert_eq!(
        pool.complete_read(stale),
        Err(KvPagePoolError::FenceNotFound)
    );
    assert_eq!(pool.stats(), before);

    // A fence from another pool is refused even when its token matches an
    // open fence of this pool: both pools number their fences from one.
    let mut other = KvPagePool::new(KvPagePoolConfig {
        page_size_tokens: 2,
        page_count: 4,
        row_width: 1,
    })
    .unwrap();
    other.create_sequence(id("a")).unwrap();
    other.append(&id("a"), &rows(0.0, 3, 1)).unwrap();
    let open = pool.begin_read(&id("a")).unwrap();
    let warm = other.begin_read(&id("a")).unwrap();
    other.complete_read(warm).unwrap();
    let foreign = other.begin_read(&id("a")).unwrap();
    assert_eq!(foreign.completion_token(), open.completion_token());
    let before = pool.stats();
    assert_eq!(
        pool.read_row(&foreign, 0),
        Err(KvPagePoolError::FenceNotFound)
    );
    assert_eq!(
        pool.complete_read(foreign),
        Err(KvPagePoolError::FenceNotFound)
    );
    assert_eq!(pool.stats(), before);
    assert_eq!(pool.open_fences(), 1);
    assert_eq!(row(&pool, &open, 2), vec![2.0]);
    pool.complete_read(open).unwrap();
    assert_invariants(&pool);
}
