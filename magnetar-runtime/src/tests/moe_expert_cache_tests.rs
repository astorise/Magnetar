use crate::moe_expert_cache::{
    CostUnits, EvictionPolicy, ExpertCache, ExpertCacheConfig, ExpertCacheError, ExpertKey,
    ExpertShape, baseline_config, run_trace, validate_trace,
};

const EXPERT: u64 = 10;

fn key(layer: u32, expert: u32) -> ExpertKey {
    ExpertKey::new(layer, expert)
}

/// One layer of `experts` experts, each `EXPERT` bytes, with the given budget.
fn config(experts: u32, budget_experts: u64) -> ExpertCacheConfig {
    ExpertCacheConfig {
        shape: ExpertShape {
            layers: 1,
            experts_per_layer: experts,
        },
        expert_bytes: vec![EXPERT; experts as usize],
        budget_bytes: EXPERT * budget_experts,
        pinned_layers: Vec::new(),
        pin_budget_bytes: 0,
        max_staged_bytes: 0,
        min_hold_steps: 0,
        max_transfers_per_step: 1,
        expert_slots_per_layer: 1,
        prefetch_top_k: 0,
        eviction: EvictionPolicy::Lru,
    }
}

fn cache(config: ExpertCacheConfig) -> ExpertCache {
    ExpertCache::new(config).expect("test configuration is valid")
}

#[test]
fn pinned_expert_is_never_evicted_and_pin_budget_is_respected() {
    let mut config = config(4, 3);
    config.shape.layers = 2;
    config.expert_bytes = vec![EXPERT; 8];
    config.pinned_layers = vec![0];
    config.pin_budget_bytes = EXPERT;
    let mut cache = cache(config);

    cache.step(&[key(0, 0)], &[]).expect("pinned load fits");
    for (step, expert) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3), (5, 0), (6, 1)] {
        let routed = [key(1, expert)];
        cache
            .step(&routed, &[])
            .expect("layer-one loads evict unpinned experts");
        assert!(
            cache.contains(key(0, 0)),
            "pinned expert evicted at step {step}"
        );
    }
    // A second layer-zero expert is over the pin budget and is not pinned.
    cache.step(&[key(0, 1)], &[]).expect("unpinned load fits");
    assert_eq!(cache.pinned_bytes(), EXPERT);
    assert!(cache.contains(key(0, 0)));
}

#[test]
fn in_flight_expert_is_never_evicted_by_the_step_that_routes_it() {
    let mut config = config(3, 2);
    config.max_transfers_per_step = 2;
    config.expert_slots_per_layer = 2;
    let mut cache = cache(config);

    // Both residents have the same last use, so key order makes (0,0) the first
    // victim: only the in-flight guard keeps it.
    cache
        .step(&[key(0, 0), key(0, 1)], &[])
        .expect("two loads fit");
    cache
        .step(&[key(0, 0), key(0, 2)], &[])
        .expect("the miss displaces the idle expert");
    assert!(cache.contains(key(0, 0)), "in-flight expert was evicted");
    assert!(cache.contains(key(0, 2)));
    assert!(!cache.contains(key(0, 1)));
}

#[test]
fn hold_window_blocks_eviction_until_it_elapses() {
    let mut config = config(2, 1);
    config.min_hold_steps = 2;
    let mut cache = cache(config);

    cache.step(&[key(0, 0)], &[]).expect("first load");
    let before = cache.clone();
    let refused = cache
        .step(&[key(0, 1)], &[])
        .expect_err("A is inside its hold window");
    assert!(matches!(refused, ExpertCacheError::NoRoom { step: 1, .. }));
    assert_eq!(cache, before, "a refused step changes nothing");

    // A refused step does not advance the step index, so the caller spends a
    // step that routes nothing, and retries at index 2.
    cache.step(&[], &[]).expect("an empty step");
    cache
        .step(&[key(0, 1)], &[])
        .expect("the hold window has elapsed at step 2");
    assert!(!cache.contains(key(0, 0)));
    assert_eq!(cache.stats().min_eviction_age, Some(2));
}

#[test]
fn alternating_prefetch_does_not_thrash_under_hold_window() {
    // One expert of staging room, prefetch alternating A and B every step.
    let run = |hold: u64| {
        let mut config = config(2, 1);
        config.min_hold_steps = hold;
        config.max_staged_bytes = EXPERT;
        let mut cache = cache(config);
        for step in 0..6u32 {
            let target = key(0, step % 2);
            cache
                .step(&[], &[target])
                .expect("empty routing never fails");
        }
        cache.stats().clone()
    };

    let without_hold = run(0);
    assert_eq!(without_hold.transfers, 6);
    assert_eq!(without_hold.misprefetches, 5);

    let with_hold = run(2);
    // A loads at step 0; B is refused at step 1 and 4 (A or B still inside the
    // window); A is displaced by B at step 3, the first step past the window.
    assert_eq!(with_hold.transfers, 2);
    assert_eq!(with_hold.misprefetches, 1);
    assert_eq!(with_hold.prefetch_refused, 2);
    assert_eq!(with_hold.min_eviction_age, Some(3));
}

#[test]
fn prefetch_accounting_separates_useful_and_misprefetched_loads() {
    let mut config = config(3, 1);
    config.max_staged_bytes = EXPERT;
    let mut cache = cache(config.clone());

    // Useful: staged at step 0, routed at step 1 with no stall.
    cache.step(&[], &[key(0, 0)]).expect("prefetch fits");
    let report = cache.step(&[key(0, 0)], &[]).expect("staged hit");
    assert_eq!((report.hits, report.staged_hits, report.stalls), (1, 1, 0));
    assert_eq!(cache.stats().useful_prefetches, 1);
    assert_eq!(cache.stats().misprefetches, 0);

    // Misprefetched: staged at step 0 of a fresh cache, displaced by a demand
    // miss at step 1 for an expert the prefetch did not name.
    let mut cache = self::cache(config);
    cache.step(&[], &[key(0, 0)]).expect("prefetch fits");
    let report = cache
        .step(&[key(0, 1)], &[])
        .expect("demand displaces the staged expert");
    assert_eq!((report.stalls, report.evicted), (1, 1));
    assert_eq!(cache.stats().misprefetches, 1);
    assert_eq!(cache.stats().useful_prefetches, 0);
    assert_eq!(cache.stats().stalls, 1);
}

#[test]
fn prefetch_never_displaces_a_resident_expert() {
    let mut config = config(2, 1);
    config.max_staged_bytes = EXPERT;
    let mut cache = cache(config);

    cache.step(&[key(0, 0)], &[]).expect("demand load");
    let report = cache
        .step(&[], &[key(0, 1)])
        .expect("refused prefetch is not an error");
    assert_eq!((report.prefetch_admitted, report.prefetch_refused), (0, 1));
    assert!(
        cache.contains(key(0, 0)),
        "a resident expert was displaced by a prefetch"
    );
}

#[test]
fn abrupt_routing_shift_stays_within_transfer_and_staged_bounds() {
    let mut config = config(8, 6);
    config.max_transfers_per_step = 3;
    config.expert_slots_per_layer = 3;
    config.max_staged_bytes = 2 * EXPERT;
    let mut cache = cache(config);

    let steady = [key(0, 0), key(0, 1), key(0, 2)];
    // A prefetch list that never matches the routing: every admitted load is
    // speculative, so the bounds are what keep it in check.
    let speculative = [key(0, 3), key(0, 4), key(0, 5), key(0, 6)];
    let check = |cache: &mut ExpertCache, routing: &[ExpertKey], prefetch: &[ExpertKey]| {
        let report = cache
            .step(routing, prefetch)
            .expect("bounded step is admitted");
        assert!(
            report.transfers <= 3,
            "step {} issued {} transfers",
            report.step,
            report.transfers
        );
        assert!(
            cache.staged_bytes() <= 2 * EXPERT,
            "staged bytes exceeded the bound"
        );
        assert!(cache.used_bytes() <= 6 * EXPERT, "budget exceeded");
        report
    };

    for _ in 0..5 {
        check(&mut cache, &steady, &speculative);
    }
    // The routing shifts abruptly to experts no prefetch named. Every routed
    // expert is either staged (a hit) or a demand miss; none is dropped.
    let shifted = [key(0, 5), key(0, 6), key(0, 7)];
    let report = check(&mut cache, &shifted, &[]);
    assert_eq!(report.hits + report.stalls, 3);

    assert!(
        cache.stats().misprefetches > 0,
        "speculative loads were never displaced"
    );
}

#[test]
fn lru_and_lfu_reproduce_hand_computed_hits_on_one_trace() {
    // Two slots; trace A A A B C A.
    let trace = vec![
        vec![key(0, 0)],
        vec![key(0, 0)],
        vec![key(0, 0)],
        vec![key(0, 1)],
        vec![key(0, 2)],
        vec![key(0, 0)],
    ];
    let mut base = config(4, 2);
    base.max_transfers_per_step = 1;

    let lru = run_trace(&baseline_config(&base, EvictionPolicy::Lru), &trace).expect("LRU trace");
    // LRU evicts A at C (last used at step 2), then B at A.
    assert_eq!((lru.hits, lru.stalls), (2, 4));
    assert_eq!(lru.hit_permille(), 333);
    assert_eq!(lru.transfers, 4);
    assert_eq!(lru.transfers_by_expert.get(&key(0, 0)), Some(&2));

    let lfu = run_trace(&baseline_config(&base, EvictionPolicy::Lfu), &trace).expect("LFU trace");
    // LFU keeps the three-times-used A and evicts B (one use) at C.
    assert_eq!((lfu.hits, lfu.stalls), (3, 3));
    assert_eq!(lfu.transfers, 3);
    assert_ne!(lru, lfu);
}

#[test]
fn load_imbalance_and_declared_costs_are_computed_from_counts() {
    let trace = vec![
        vec![key(0, 0)],
        vec![key(0, 0)],
        vec![key(0, 0)],
        vec![key(0, 1)],
        vec![key(0, 2)],
        vec![key(0, 0)],
    ];
    let mut base = config(4, 2);
    base.max_transfers_per_step = 1;
    let lru = run_trace(&baseline_config(&base, EvictionPolicy::Lru), &trace).expect("LRU trace");
    // Loads: A twice, B once, C once. Largest share 2 of 4 over 4 experts.
    assert_eq!(lru.load_imbalance_permille(4), 2000);

    let cost = lru
        .cost_units(CostUnits {
            per_transfer: 3,
            per_stall: 5,
        })
        .expect("declared costs fit");
    assert_eq!(cost, 4 * 3 + 4 * 5);
}

#[test]
fn invalid_expert_id_is_refused_before_any_state_change() {
    let mut config = config(4, 2);
    config.shape.layers = 2;
    config.expert_bytes = vec![EXPERT; 8];
    let mut cache = cache(config.clone());
    cache.step(&[key(0, 0)], &[]).expect("seed load");
    let before = cache.clone();

    let layer = cache
        .step(&[key(0, 1), key(2, 0)], &[])
        .expect_err("layer 2 does not exist");
    assert_eq!(
        layer,
        ExpertCacheError::LayerOutOfRange {
            layer: 2,
            layers: 2
        }
    );
    // Expert 4 of layer 0 is past its layer but inside the flat array: it
    // aliases expert 0 of layer 1 unless the range is checked first.
    let expert = cache
        .step(&[key(0, 4)], &[])
        .expect_err("expert 4 does not exist in layer 0");
    assert_eq!(
        expert,
        ExpertCacheError::ExpertOutOfRange {
            layer: 0,
            expert: 4,
            experts_per_layer: 4
        }
    );
    let prefetch = cache
        .step(&[], &[key(0, 4)])
        .expect_err("prefetch ids are checked too");
    assert!(matches!(
        prefetch,
        ExpertCacheError::ExpertOutOfRange { expert: 4, .. }
    ));

    assert_eq!(cache, before, "an invalid step changed the cache");
    assert_eq!(
        cache.stats().accesses,
        1,
        "an invalid step looked up an expert"
    );

    let trace = vec![vec![key(0, 0)], vec![key(3, 0)]];
    assert!(matches!(
        run_trace(&config, &trace),
        Err(ExpertCacheError::LayerOutOfRange { layer: 3, .. })
    ));
    assert!(validate_trace(&config, &trace).is_err());
}

#[test]
fn over_capacity_routing_is_refused_and_duplicates_do_not_count() {
    let mut config = config(4, 3);
    config.expert_slots_per_layer = 2;
    config.max_transfers_per_step = 4;
    let mut cache = cache(config);
    let before = cache.clone();

    let refused = cache
        .step(&[key(0, 0), key(0, 1), key(0, 2)], &[])
        .expect_err("three experts need three slots");
    assert_eq!(
        refused,
        ExpertCacheError::OverCapacity {
            layer: 0,
            required: 3,
            capacity: 2
        }
    );
    assert_eq!(cache, before);

    cache
        .step(&[key(0, 0), key(0, 0), key(0, 1)], &[])
        .expect("a repeated expert is one slot");
    assert_eq!(cache.stats().accesses, 2);
}

#[test]
fn demand_beyond_transfer_bound_is_refused_and_changes_nothing() {
    let mut config = config(4, 4);
    config.expert_slots_per_layer = 4;
    config.max_transfers_per_step = 2;
    let mut cache = cache(config);
    let before = cache.clone();

    let refused = cache
        .step(&[key(0, 0), key(0, 1), key(0, 2)], &[])
        .expect_err("three misses exceed two transfers");
    assert_eq!(
        refused,
        ExpertCacheError::TransferBudgetExceeded {
            step: 0,
            required: 3,
            limit: 2
        }
    );
    assert_eq!(cache, before);
}

#[test]
fn trace_runs_are_deterministic() {
    // A fixed linear congruential sequence: no clock, no randomness source.
    let mut seed = 7u32;
    let trace: Vec<Vec<ExpertKey>> = (0..64)
        .map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            vec![key(0, (seed >> 16) % 6)]
        })
        .collect();
    let mut base = config(6, 3);
    base.prefetch_top_k = 2;
    base.max_staged_bytes = 2 * EXPERT;
    base.eviction = EvictionPolicy::Lfu;
    base.min_hold_steps = 1;

    let first = run_trace(&base, &trace).expect("trace runs");
    let second = run_trace(&base, &trace).expect("trace runs");
    assert_eq!(first, second);
    assert_eq!(first.steps, 64);
}

#[test]
fn top_k_prefetch_ranks_only_past_steps() {
    let steps = vec![
        vec![key(0, 0)],
        vec![key(0, 1)],
        vec![key(0, 0)],
        vec![key(0, 0)],
    ];
    let validated = validate_trace(&config(4, 2), &steps).expect("trace is valid");
    assert_eq!(validated.top_k_before(0, 2), Vec::<ExpertKey>::new());
    // One use each before step 2; ties go to the lower identity.
    assert_eq!(validated.top_k_before(2, 2), vec![key(0, 0), key(0, 1)]);
    // Steps 0 to 2 contain A twice, so A leads and step 3 is not consulted.
    assert_eq!(validated.top_k_before(3, 1), vec![key(0, 0)]);
}

#[test]
fn a_transfer_accounting_overflow_leaves_the_cache_unchanged() {
    let huge = 1u64 << 63;
    let mut config = config(2, 1);
    config.expert_bytes = vec![huge, huge];
    config.budget_bytes = huge;
    let mut cache = cache(config);

    cache.step(&[key(0, 0)], &[]).expect("the first load fits");
    let before = cache.clone();

    // Loading the second expert evicts the first, inserts itself and only then
    // overflows the transferred-byte counter; the refused step must undo that.
    let error = cache
        .step(&[key(0, 1)], &[])
        .expect_err("the byte counter overflows");
    assert_eq!(error, ExpertCacheError::Arithmetic);
    assert_eq!(cache, before, "a refused step must change nothing");
    assert!(cache.contains(key(0, 0)));
    assert!(!cache.contains(key(0, 1)));
}

#[test]
fn a_prefetch_admitted_this_step_is_not_evicted_by_a_later_one() {
    let mut config = config(4, 4);
    config.max_staged_bytes = EXPERT;
    config.max_transfers_per_step = 3;
    config.expert_slots_per_layer = 2;
    let mut cache = cache(config);

    // Ranked most to least likely: the first prefetch must survive the rest.
    let report = cache
        .step(&[key(0, 0)], &[key(0, 1), key(0, 2), key(0, 3)])
        .expect("the step runs");
    assert_eq!(report.prefetch_admitted, 1);
    assert_eq!(report.prefetch_refused, 2);
    assert_eq!(cache.is_staged(key(0, 1)), Some(true));
    assert!(!cache.contains(key(0, 2)));
    assert!(!cache.contains(key(0, 3)));
    assert_eq!(cache.stats().misprefetches, 0);
}

#[test]
fn incremental_trace_replay_matches_a_per_step_recount() {
    let mut config = config(6, 3);
    config.prefetch_top_k = 2;
    config.max_staged_bytes = EXPERT * 2;
    config.max_transfers_per_step = 3;
    config.expert_slots_per_layer = 2;
    // A fixed pseudo-random trace, so ranking ties and shifts both occur.
    let mut state = 0x2545_f491_u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) % 6
    };
    let trace: Vec<Vec<ExpertKey>> = (0..200)
        .map(|_| {
            let first = next();
            let second = next();
            if first == second {
                vec![key(0, first)]
            } else {
                vec![key(0, first), key(0, second)]
            }
        })
        .collect();

    let replayed = run_trace(&config, &trace).expect("the replay runs");

    // Reference: rank from the steps before each one, recounting every time.
    let validated = validate_trace(&config, &trace).expect("valid trace");
    let mut cache = cache(config.clone());
    for (index, step) in trace.iter().enumerate() {
        let prefetch = validated.top_k_before(index, config.prefetch_top_k);
        cache.step(step, &prefetch).expect("the step runs");
    }
    assert_eq!(&replayed, cache.stats());
}
