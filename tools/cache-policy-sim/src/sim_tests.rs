use super::*;
use crate::trace::{RawAccess, RawAccessTrace, redact};

const UNIT: u64 = 10;

fn trace(accesses: &[(&str, u64)], complete_future: bool) -> RedactedTrace {
    redact(&RawAccessTrace {
        format_version: crate::trace::ACCESS_TRACE_FORMAT_VERSION,
        complete_future,
        accesses: accesses
            .iter()
            .map(|(identity, bytes)| RawAccess {
                identity: (*identity).into(),
                bytes: *bytes,
            })
            .collect(),
    })
    .unwrap()
}

fn uniform(names: &str, complete_future: bool) -> RedactedTrace {
    let accesses: Vec<(String, u64)> = names
        .split_whitespace()
        .map(|name| (name.to_string(), UNIT))
        .collect();
    let borrowed: Vec<(&str, u64)> = accesses.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    trace(&borrowed, complete_future)
}

fn config(budget_items: u64, lookahead: usize) -> SimConfig {
    SimConfig {
        budget_bytes: budget_items * UNIT,
        prefetch_lookahead: lookahead,
        cost: CostModel::default(),
    }
}

fn run(trace: &RedactedTrace, policy: Policy, budget_items: u64) -> SimReport {
    simulate(trace, policy, &config(budget_items, 0)).unwrap()
}

#[test]
fn lru_matches_a_hand_counted_sequence() {
    // Budget of two items. a b a c a b: a, b miss; a hits; c evicts b;
    // a hits; b misses and evicts c.
    let t = uniform("a b a c a b", true);
    let report = run(&t, Policy::Lru, 2);
    assert_eq!((report.hits, report.misses), (2, 4));
    assert_eq!(report.bytes_moved, 4 * UNIT);
    assert_eq!(
        report.stall_micros,
        4 * CostModel::default().miss_stall_micros(UNIT)
    );
}

#[test]
fn lfu_keeps_the_frequently_used_item() {
    // a a a builds frequency 3. b, then c evicts the less used b; b again
    // evicts c; the final a hits.
    let t = uniform("a a a b c b a", true);
    let report = run(&t, Policy::Lfu, 2);
    assert_eq!(report.hits, 3);
    assert_eq!(report.misses, 4);
}

#[test]
fn slru_keeps_a_re_referenced_item_through_a_scan() {
    // Budget of three items: the protected segment holds two. x is
    // re-referenced and promoted, so the scan of y z w v u evicts only
    // probation items and the final x hits. LRU loses x to the scan.
    let scan = "x x y z w v u x";
    let t = uniform(scan, true);
    assert_eq!(run(&t, Policy::Slru, 3).hits, 2);
    assert_eq!(run(&t, Policy::Lru, 3).hits, 1);
}

#[test]
fn weighted_cost_keeps_the_item_that_is_cheap_to_hold_per_byte() {
    // Mixed sizes in a 50-byte budget: a 40-byte item B and a 10-byte item
    // S. A miss costs the same fixed latency for both, so per byte B is the
    // cheaper one to give up. LRU evicts S here; weighted cost evicts B.
    let t = trace(
        &[("B", 40), ("S", 10), ("B", 40), ("S2", 10), ("S", 10)],
        true,
    );
    let config = SimConfig {
        budget_bytes: 50,
        prefetch_lookahead: 0,
        cost: CostModel::default(),
    };
    let weighted = simulate(&t, Policy::WeightedCost, &config).unwrap();
    let lru = simulate(&t, Policy::Lru, &config).unwrap();
    assert_eq!(weighted.hits, 2);
    assert_eq!(lru.hits, 1);
    assert!(!weighted.uniform_sizes);
}

#[test]
fn offline_optimum_bypasses_an_item_needed_later_than_its_victim() {
    // Budget of two items. a b c a b: the oracle bypasses c (needed after
    // b and a), keeping a and b for two hits. LRU hits nothing here.
    let t = uniform("a b c a b c", true);
    let oracle = run(&t, Policy::OfflineOptimum, 2);
    assert_eq!(oracle.hits, 2);
    assert!(oracle.bypassed >= 1);
    assert_eq!(run(&t, Policy::Lru, 2).hits, 0);
}

/// A small deterministic generator, so the bound test needs no dependency.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

#[test]
fn the_oracle_bounds_every_online_policy_under_identical_budgets() {
    let mut rng = Lcg(7);
    for _ in 0..200 {
        let len = 40 + (rng.next() % 200) as usize;
        let names: Vec<String> = (0..len).map(|_| format!("e{}", rng.next() % 12)).collect();
        let spelled: Vec<(&str, u64)> = names.iter().map(|n| (n.as_str(), UNIT)).collect();
        let t = trace(&spelled, true);
        for budget_items in 1..=6 {
            let oracle = run(&t, Policy::OfflineOptimum, budget_items);
            for policy in [Policy::Lru, Policy::Lfu, Policy::Slru, Policy::WeightedCost] {
                let online = run(&t, policy, budget_items);
                assert!(
                    oracle.hits >= online.hits,
                    "{policy:?} beat the oracle: {} > {} at {budget_items} items",
                    online.hits,
                    oracle.hits
                );
                assert_eq!(online.accesses, oracle.accesses);
            }
        }
    }
}

#[test]
fn an_oversized_item_is_bypassed_and_never_resident() {
    let t = trace(&[("big", 30), ("big", 30)], true);
    let report = simulate(&t, Policy::Lru, &config(2, 0)).unwrap();
    assert_eq!(report.bypassed, 2);
    assert_eq!(report.hits, 0);
    assert_eq!(report.misses, 2);
    assert_eq!(report.bytes_moved, 60);
}

#[test]
fn the_oracle_is_refused_on_an_unavailable_trace_and_online_policies_still_run() {
    let t = trace(&[("e0", 10), ("/private/x.bin", 10), ("e0", 10)], true);
    match simulate(&t, Policy::OfflineOptimum, &config(2, 0)) {
        Err(SimError::OracleUnavailable { reasons }) => {
            assert_eq!(reasons, vec![UnavailableReason::SensitiveIdentity]);
        }
        other => panic!("expected an unavailable oracle, got {other:?}"),
    }
    assert!(simulate(&t, Policy::Lru, &config(2, 0)).is_ok());

    let incomplete = uniform("a b a", false);
    assert!(matches!(
        simulate(&incomplete, Policy::OfflineOptimum, &config(2, 0)),
        Err(SimError::OracleUnavailable { .. })
    ));
}

#[test]
fn prefetch_needs_the_complete_future() {
    let incomplete = uniform("a b a b", false);
    assert_eq!(
        simulate(&incomplete, Policy::Lru, &config(2, 1)),
        Err(SimError::PrefetchNeedsCompleteFuture)
    );
}

#[test]
fn prefetch_loads_the_next_access_into_free_space_and_counts_its_bytes() {
    // Budget of two items, lookahead of one. The first access prefetches b
    // into the free slot, so the second access is a prefetch hit with no
    // stall. Bytes moved include the prefetch.
    let t = uniform("a b a b", true);
    let report = simulate(&t, Policy::Lru, &config(2, 1)).unwrap();
    assert_eq!(report.prefetched, 1);
    assert_eq!(report.prefetch_hits, 1);
    assert_eq!(report.prefetch_wasted, 0);
    assert_eq!(report.misses, 1);
    assert_eq!(report.hits, 3);
    assert_eq!(report.demand_bytes, UNIT);
    assert_eq!(report.prefetched_bytes, UNIT);
    assert_eq!(report.bytes_moved, 2 * UNIT);
    assert_eq!(
        report.stall_micros,
        CostModel::default().miss_stall_micros(UNIT)
    );
}

#[test]
fn a_prefetch_evicted_before_its_use_is_counted_as_wasted() {
    // Budget 30 bytes, lookahead 2. After a (10 bytes) is loaded, the 25-byte
    // access does not fit the free 20 bytes, so only the 10-byte item X is
    // prefetched. The 25-byte demand miss then evicts a and X; X was never
    // used, so it is wasted. X's later demand access misses.
    let t = trace(&[("a", 10), ("B", 25), ("X", 10)], true);
    let report = simulate(&t, Policy::Lru, &config(3, 2)).unwrap();
    assert_eq!(report.prefetched, 1);
    assert_eq!(report.prefetch_hits, 0);
    assert_eq!(report.prefetch_wasted, 1);
    assert_eq!(report.misses, 3);
}

#[test]
fn a_prefetch_that_is_used_is_not_wasted() {
    let t = uniform("a b", true);
    let report = simulate(&t, Policy::Lru, &config(3, 1)).unwrap();
    assert_eq!(report.prefetched, 1);
    assert_eq!(report.prefetch_hits, 1);
    assert_eq!(report.prefetch_wasted, 0);
}

#[test]
fn a_malformed_trace_is_refused_rather_than_panicking() {
    let mut t = uniform("a b", true);
    t.accesses[0].item = 9;
    assert!(matches!(
        simulate(&t, Policy::Lru, &config(2, 0)),
        Err(SimError::InvalidTrace { .. })
    ));
}

#[test]
fn a_ladder_runs_every_policy_at_every_budget_and_keeps_refusals() {
    let t = uniform("a b c a b c a b c", true);
    let rows = ladder(
        &t,
        &Policy::ALL,
        &[UNIT, 2 * UNIT, 3 * UNIT],
        CostModel::default(),
        0,
    );
    assert_eq!(rows.len(), 3);
    for row in &rows {
        assert_eq!(row.entries.len(), Policy::ALL.len());
        let oracle = row.oracle_hits().expect("oracle ran on a complete trace");
        for entry in &row.entries {
            if let Outcome::Report(report) = &entry.outcome {
                assert!(oracle >= report.hits);
            }
        }
    }
    let refused = ladder(
        &uniform("a b", false),
        &[Policy::OfflineOptimum],
        &[UNIT],
        CostModel::default(),
        0,
    );
    assert!(refused[0].oracle_hits().is_none());
    assert!(matches!(refused[0].entries[0].outcome, Outcome::Failed(_)));
}

#[test]
fn policy_names_round_trip_and_reject_unknown_names() {
    for policy in Policy::ALL {
        assert_eq!(policy.name().parse::<Policy>().unwrap(), policy);
    }
    assert_eq!(
        "weighted-cost".parse::<Policy>().unwrap(),
        Policy::WeightedCost
    );
    assert!("arc".parse::<Policy>().is_err());
}

#[test]
fn an_export_round_trips_and_simulates_the_same() {
    let t = trace(&[("e0", 8), ("e1", 8), ("e0", 8)], true);
    let json = t.to_json().unwrap();
    let back: RedactedTrace = serde_json::from_str(&json).unwrap();
    assert_eq!(back, t);
    assert_eq!(run(&back, Policy::Lru, 2), run(&t, Policy::Lru, 2));
}
