use std::time::Duration;

use crate::kv_cache::KvCacheId;
use crate::kv_offload_policy::{
    OffloadCandidate, OffloadPolicy, OffloadPolicyError, OffloadWatermarks, PlanStop,
    PressureState, RestoreDecision, RestoreMode, apply_offload_plan, decide_restore, plan_offload,
    prefetch_hint, restore_if_decided,
};
use crate::kv_page_pool::{KvPagePool, KvPagePoolConfig};
use crate::kv_tier_store::{KvTier, KvTierStore, ReprefillModel, RestoreOutcome, TierSpec};

const PAGE_TOKENS: u32 = 4;
const ROW_WIDTH: u32 = 3;
const PAGE_COUNT: u32 = 8;
/// Bytes of one 8-token session at `ROW_WIDTH` (8 * 3 * 4).
const SESSION_BYTES: u64 = 96;
const SESSION_TOKENS: u32 = 8;
const HIGH: u32 = 750;
const LOW: u32 = 250;

fn id(value: &str) -> KvCacheId {
    KvCacheId::new(value).expect("test identity is valid")
}

fn watermarks() -> OffloadWatermarks {
    OffloadWatermarks {
        high_used_permille: HIGH,
        low_used_permille: LOW,
    }
}

fn policy(max_bytes_per_step: u64) -> OffloadPolicy {
    OffloadPolicy::new(watermarks(), KvTier::Ram, max_bytes_per_step)
        .expect("policy configuration is valid")
}

fn tiers(reprefill_units_per_token: u64) -> KvTierStore {
    KvTierStore::new(
        &[
            TierSpec {
                tier: KvTier::Ram,
                capacity_bytes: 4096,
                fixed_units: 1,
                units_per_kib: 4,
            },
            TierSpec {
                tier: KvTier::Ssd,
                capacity_bytes: 1 << 20,
                fixed_units: 50,
                units_per_kib: 20,
            },
        ],
        256,
        ReprefillModel {
            units_per_token: reprefill_units_per_token,
        },
    )
    .expect("tier store configuration is valid")
}

fn pool() -> KvPagePool {
    KvPagePool::new(KvPagePoolConfig {
        page_size_tokens: PAGE_TOKENS,
        page_count: PAGE_COUNT,
        row_width: ROW_WIDTH,
    })
    .expect("pool configuration is valid")
}

/// Deterministic, distinct rows for a session.
fn rows(seed: u32, tokens: u32) -> Vec<f32> {
    (0..tokens)
        .flat_map(|t| (0..ROW_WIDTH).map(move |k| (seed * 1000 + t * 10 + k) as f32 + 0.5))
        .collect()
}

/// A pool holding `sessions` committed sessions of `SESSION_TOKENS` each.
/// Session `s{n}` takes two pages, so four sessions fill an eight-page pool.
fn filled_pool(sessions: u32) -> KvPagePool {
    let mut pool = pool();
    for n in 1..=sessions {
        let name = format!("s{n}");
        pool.create_sequence(id(&name)).expect("sequence created");
        pool.append(&id(&name), &rows(n, SESSION_TOKENS))
            .expect("rows appended");
    }
    pool
}

fn candidate(name: &str, idle_ticks: u64) -> OffloadCandidate {
    OffloadCandidate {
        id: id(name),
        idle_ticks,
        committed_tokens: SESSION_TOKENS,
        pinned: false,
        in_flight: false,
    }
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

#[test]
fn below_high_watermark_plans_nothing() {
    // Two of eight pages in use: 250 permille, below the 750 high mark.
    let pool = filled_pool(1);
    let tiers = tiers(100);
    let candidates = [candidate("s1", 9)];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert!(plan.entries.is_empty());
    assert_eq!(plan.state_after, PressureState::Idle);
    assert_eq!(plan.stop, PlanStop::NotPressured);
}

#[test]
fn above_high_watermark_plans_idle_longest_first_and_stops_at_low() {
    // Four sessions fill the pool: 1000 permille.
    let pool = filled_pool(4);
    let tiers = tiers(100);
    let candidates = [
        candidate("s1", 2),
        candidate("s2", 7),
        candidate("s3", 7),
        candidate("s4", 1),
    ];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(plan.state_after, PressureState::Draining);
    // Idle-longest first; the tie between s2 and s3 breaks by identity.
    let order: Vec<&str> = plan.entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(order, ["s2", "s3", "s1"]);
    // Each session frees two pages: 8 -> 6 -> 4 -> 2 used. Two used is 250
    // permille, the low mark, so the plan stops before s4 is considered.
    assert_eq!(plan.stop, PlanStop::LowWatermarkReached);
    assert!(plan.projected_occupancy_permille <= LOW);
    assert_eq!(plan.entries.len(), 3);
    assert_eq!(plan.entries[2].id.as_str(), "s1");
}

#[test]
fn pinned_and_in_flight_sessions_are_never_chosen() {
    let pool = filled_pool(4);
    let tiers = tiers(100);
    let mut pinned = candidate("s1", 100);
    pinned.pinned = true;
    let mut in_flight = candidate("s2", 100);
    in_flight.in_flight = true;
    let candidates = [pinned, in_flight, candidate("s3", 1), candidate("s4", 1)];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    let chosen: Vec<&str> = plan.entries.iter().map(|e| e.id.as_str()).collect();
    assert!(!chosen.contains(&"s1"), "pinned session chosen: {chosen:?}");
    assert!(
        !chosen.contains(&"s2"),
        "in-flight session chosen: {chosen:?}"
    );
    assert_eq!(chosen, ["s3", "s4"]);
    // Only two eligible sessions: projected 500 permille, above the low mark.
    assert_eq!(plan.stop, PlanStop::CandidatesExhausted);
}

#[test]
fn per_step_byte_budget_bounds_the_plan() {
    let pool = filled_pool(4);
    let tiers = tiers(100);
    let candidates = [
        candidate("s1", 4),
        candidate("s2", 3),
        candidate("s3", 2),
        candidate("s4", 1),
    ];
    // Room for two 96-byte copies, not three.
    let plan = plan_offload(
        &policy(2 * SESSION_BYTES),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(plan.entries.len(), 2);
    assert!(plan.total_bytes <= 2 * SESSION_BYTES);
    assert_eq!(plan.total_bytes, 2 * SESSION_BYTES);
    assert_eq!(plan.stop, PlanStop::CandidatesExhausted);
    assert_eq!(plan.projected_occupancy_permille, 500);
}

#[test]
fn hysteresis_does_not_start_or_stop_a_drain_between_the_watermarks() {
    // Five of eight pages in use: 625 permille, between 250 and 750.
    let pool = filled_pool(2);
    let mut pool = pool;
    pool.create_sequence(id("extra")).expect("sequence created");
    pool.append(&id("extra"), &rows(9, 4))
        .expect("rows appended");
    let tiers = tiers(100);
    let candidates = [candidate("s1", 5), candidate("s2", 4)];

    let idle = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert!(
        idle.entries.is_empty(),
        "an idle pool must not start a drain"
    );
    assert_eq!(idle.state_after, PressureState::Idle);

    let draining = plan_offload(
        &policy(u64::MAX),
        PressureState::Draining,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(draining.state_after, PressureState::Draining);
    assert!(!draining.entries.is_empty(), "a drain must continue to low");

    // At or below the low mark a drain ends, and nothing more is planned.
    let mut low_pool = filled_pool(1);
    low_pool.release(&id("s1")).expect("release");
    low_pool.forget(&id("s1")).expect("forget");
    let ended = plan_offload(
        &policy(u64::MAX),
        PressureState::Draining,
        &low_pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(ended.state_after, PressureState::Idle);
    assert!(ended.entries.is_empty());
}

#[test]
fn prefetch_never_fires_without_a_measured_latency() {
    let restore = RestoreDecision::Restore {
        cost: crate::kv_tier_store::CostComparison {
            restore_units: 10,
            reprefill_units: 100,
        },
    };
    assert_eq!(prefetch_hint(&id("s1"), &restore, None), None);
    let measured = Duration::from_micros(250);
    let hint = prefetch_hint(&id("s1"), &restore, Some(measured))
        .expect("a measured latency on a restore fires the hint");
    assert_eq!(hint.measured_restore_latency, measured);

    // A re-prefill decision never prefetches, measured or not.
    let reprefill = RestoreDecision::Reprefill {
        cost: crate::kv_tier_store::CostComparison {
            restore_units: 100,
            reprefill_units: 10,
        },
    };
    assert_eq!(prefetch_hint(&id("s1"), &reprefill, Some(measured)), None);
}

#[test]
fn applied_plan_frees_pool_pages() {
    let mut pool = filled_pool(4);
    let mut tiers = tiers(100);
    let candidates = [
        candidate("s1", 1),
        candidate("s2", 4),
        candidate("s3", 3),
        candidate("s4", 2),
    ];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    let free_before = pool.stats().free_pages;
    let outcomes = apply_offload_plan(&mut pool, &mut tiers, &plan);
    assert_eq!(outcomes.len(), plan.entries.len());
    assert!(outcomes.iter().all(|(_, outcome)| outcome.is_ok()));
    let freed: u32 = plan.entries.iter().map(|e| e.pages).sum();
    assert_eq!(pool.stats().free_pages, free_before + freed);
    let used = PAGE_COUNT - pool.stats().free_pages;
    assert!(
        used * 1000 / PAGE_COUNT <= LOW,
        "occupancy must reach the low watermark"
    );
}

#[test]
fn offloaded_session_restores_bit_identically() {
    let mut pool = filled_pool(4);
    let original = rows(2, SESSION_TOKENS);
    let mut tiers = tiers(100);
    let candidates = [candidate("s2", 9)];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &tiers,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(plan.entries.len(), 1);
    let outcomes = apply_offload_plan(&mut pool, &mut tiers, &plan);
    assert!(outcomes.iter().all(|(_, outcome)| outcome.is_ok()));
    assert_eq!(pool.stats().free_pages, 2, "s2's two pages are released");

    let decision = decide_restore(&tiers, &id("s2"), RestoreMode::AlwaysRestore);
    assert!(matches!(decision, RestoreDecision::Restore { .. }));
    let restored = restore_if_decided(&mut pool, &mut tiers, &id("s2"), id("s2r"), &decision)
        .expect("restore requested")
        .expect("restore succeeds");
    assert!(matches!(restored, RestoreOutcome::Restored(_)));
    assert_eq!(read_back(&mut pool, "s2r", SESSION_TOKENS), original);
}

#[test]
fn restore_decision_follows_the_store_cost_comparison() {
    let mut pool = filled_pool(4);
    // Re-prefill declares zero units, so a restore (transfer units > 0) is
    // never strictly cheaper and the gated mode must re-prefill.
    let mut free_reprefill = tiers(0);
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &free_reprefill,
        &[candidate("s1", 1)],
    )
    .expect("plan computed");
    let outcomes = apply_offload_plan(&mut pool, &mut free_reprefill, &plan);
    assert!(outcomes.iter().all(|(_, outcome)| outcome.is_ok()));
    let gated = decide_restore(
        &free_reprefill,
        &id("s1"),
        RestoreMode::CheaperOfRestoreAndReprefill,
    );
    assert!(matches!(gated, RestoreDecision::Reprefill { .. }));
    let always = decide_restore(&free_reprefill, &id("s1"), RestoreMode::AlwaysRestore);
    assert!(matches!(always, RestoreDecision::Restore { .. }));

    let missing = decide_restore(&free_reprefill, &id("nope"), RestoreMode::AlwaysRestore);
    assert!(matches!(missing, RestoreDecision::Unavailable(_)));
}

#[test]
fn unknown_tier_and_bad_watermarks_are_refused() {
    assert_eq!(
        OffloadPolicy::new(
            OffloadWatermarks {
                high_used_permille: 250,
                low_used_permille: 750,
            },
            KvTier::Ram,
            1,
        ),
        Err(OffloadPolicyError::InvalidWatermarks)
    );
    assert_eq!(
        OffloadPolicy::new(watermarks(), KvTier::Ram, 0),
        Err(OffloadPolicyError::ZeroBudget)
    );
    let pool = filled_pool(4);
    let store = KvTierStore::new(
        &[TierSpec {
            tier: KvTier::Ssd,
            capacity_bytes: 4096,
            fixed_units: 1,
            units_per_kib: 1,
        }],
        256,
        ReprefillModel { units_per_token: 1 },
    )
    .expect("store configuration is valid");
    assert_eq!(
        plan_offload(
            &policy(u64::MAX),
            PressureState::Idle,
            &pool,
            &store,
            &[candidate("s1", 1)],
        ),
        Err(OffloadPolicyError::UnknownTier(KvTier::Ram))
    );
}

#[test]
fn target_tier_capacity_bounds_the_plan() {
    let pool = filled_pool(4);
    // A RAM tier that holds one 96-byte copy and no second one.
    let small = KvTierStore::new(
        &[TierSpec {
            tier: KvTier::Ram,
            capacity_bytes: SESSION_BYTES + 10,
            fixed_units: 1,
            units_per_kib: 4,
        }],
        256,
        ReprefillModel {
            units_per_token: 100,
        },
    )
    .expect("store configuration is valid");
    let candidates = [candidate("s1", 4), candidate("s2", 3), candidate("s3", 2)];
    let plan = plan_offload(
        &policy(u64::MAX),
        PressureState::Idle,
        &pool,
        &small,
        &candidates,
    )
    .expect("plan computed");
    assert_eq!(plan.entries.len(), 1);
    assert_eq!(plan.entries[0].id.as_str(), "s1");
    assert!(plan.total_bytes <= SESSION_BYTES + 10);
}
