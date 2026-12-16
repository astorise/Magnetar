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
    let mut owners = vec![0u32; pool.slots.len()];
    for sequence in pool.sequences.values() {
        if sequence.state != KvSequenceState::Active {
            assert!(sequence.pages.is_empty(), "retired sequence keeps pages");
        }
        for page in &sequence.pages {
            owners[page.0 as usize] += 1;
        }
    }
    let mut fences = vec![0u32; pool.slots.len()];
    for pages in pool.fences.values() {
        for page in pages {
            fences[page.0 as usize] += 1;
        }
    }
    let mut on_free_list = vec![false; pool.slots.len()];
    for page in &pool.free {
        assert!(!on_free_list[page.0 as usize], "page listed free twice");
        on_free_list[page.0 as usize] = true;
    }
    for (index, slot) in pool.slots.iter().enumerate() {
        assert_eq!(slot.owners, owners[index], "owner count of page {index}");
        assert_eq!(slot.fences, fences[index], "fence count of page {index}");
        assert_eq!(
            on_free_list[index],
            !slot.is_allocated(),
            "free list disagrees with refcounts for page {index}"
        );
        assert!(slot.occupied <= page_size);
        if slot.is_allocated() {
            assert!(slot.occupied > 0, "allocated page {index} holds no tokens");
        }
    }
    let stats = pool.stats();
    assert_eq!(
        stats.free_pages + stats.live_pages + stats.pending_recycle_pages,
        stats.page_count
    );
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
