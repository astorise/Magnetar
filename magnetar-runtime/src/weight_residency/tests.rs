//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test source
//! rather than Runtime implementation source.

use super::*;
use sha2::{Digest, Sha256};
use std::cell::Cell;

fn tok(value: u64) -> CompletionTokenId {
    CompletionTokenId::new(value, 1)
}

fn done(values: &[u64]) -> BTreeSet<CompletionTokenId> {
    values.iter().map(|value| tok(*value)).collect()
}

fn shard(value: u64) -> WeightShardId {
    WeightShardId::new(value)
}

fn quotas() -> ClassQuotas {
    ClassQuotas::new(
        1000,
        [
            (ResidencyClass::Weights, 600),
            (ResidencyClass::Kv, 400),
            (ResidencyClass::Workspace, 100),
            (ResidencyClass::Prefetch, 100),
            (ResidencyClass::Capture, 100),
        ],
    )
    .unwrap()
}

fn enabled_planner() -> WeightResidencyPlanner {
    WeightResidencyPlanner::new(
        WeightResidencyOptions::enabled(10),
        quotas(),
        [
            (ResidencyTier::Ssd, 10_000),
            (ResidencyTier::Ram, 1_000),
            (ResidencyTier::Vram, 500),
        ],
    )
}

fn consumer(tiers: &[ResidencyTier]) -> ConsumerAffinity {
    ConsumerAffinity {
        reachable: tiers.iter().copied().collect(),
    }
}

fn cost_one_ns_per_byte() -> TransferCostModel {
    let mut cost = TransferCostModel::default();
    cost.record(1000, 1000);
    cost
}

fn candidate(
    id: u64,
    bytes: u64,
    uses: u32,
    next: Option<u64>,
    conversion: u64,
) -> ResidencyCandidate {
    ResidencyCandidate {
        shard: shard(id),
        bytes,
        uses_in_window: uses,
        predicted_next_use_ns: next,
        conversion_ns: conversion,
    }
}

// ---------------------------------------------------------------------------
// Options and disabled state
// ---------------------------------------------------------------------------

#[test]
fn disabled_planner_changes_no_state() {
    let mut planner = WeightResidencyPlanner::new(
        WeightResidencyOptions::disabled(),
        quotas(),
        [(ResidencyTier::Vram, 500)],
    );

    assert_eq!(
        planner.register_shard(shard(1), 100),
        Err(ResidencyError::Disabled)
    );
    assert_eq!(
        planner.admit(ResidencyClass::Kv, 10),
        Err(ResidencyError::Disabled)
    );
    assert_eq!(planner.budget().total_used(), 0);
    assert!(planner.resident_shards().is_empty());
    assert!(!WeightResidencyOptions::default().is_enabled());
}

// ---------------------------------------------------------------------------
// D11: class quotas, total quota, pressure (6.1, 6.2)
// ---------------------------------------------------------------------------

#[test]
fn class_quota_refuses_before_total_and_names_the_class() {
    let mut budget = ClassBudget::new(quotas());
    budget
        .admit(ResidencyClass::Prefetch, 100, PressureLevel::Normal)
        .unwrap();

    let refusal = budget
        .admit(ResidencyClass::Capture, 101, PressureLevel::Normal)
        .unwrap_err();

    assert_eq!(refusal.exhausted, Exhausted::Class(ResidencyClass::Capture));
    assert_eq!(refusal.class_remaining, 100);
    assert_eq!(budget.total_used(), 100);
    assert_eq!(budget.used(ResidencyClass::Capture), 0);
}

#[test]
fn total_quota_refuses_when_each_class_still_fits() {
    let mut budget = ClassBudget::new(quotas());
    budget
        .admit(ResidencyClass::Weights, 600, PressureLevel::Normal)
        .unwrap();
    budget
        .admit(ResidencyClass::Kv, 400, PressureLevel::Normal)
        .unwrap();

    let refusal = budget
        .admit(ResidencyClass::Workspace, 1, PressureLevel::Normal)
        .unwrap_err();

    assert_eq!(refusal.exhausted, Exhausted::Total);
    assert_eq!(refusal.total_remaining, 0);
    assert_eq!(budget.total_used(), 1000);
}

#[test]
fn pressure_refuses_speculative_classes_and_reports_the_level() {
    let mut budget = ClassBudget::new(quotas());

    let refusal = budget
        .admit(ResidencyClass::Prefetch, 10, PressureLevel::High)
        .unwrap_err();
    assert_eq!(refusal.exhausted, Exhausted::Pressure(PressureLevel::High));
    assert_eq!(budget.total_used(), 0);

    // Weights and KV keep their admission under High pressure.
    budget
        .admit(ResidencyClass::Weights, 10, PressureLevel::High)
        .unwrap();
    budget
        .admit(ResidencyClass::Kv, 10, PressureLevel::High)
        .unwrap();

    let critical = budget
        .admit(ResidencyClass::Workspace, 10, PressureLevel::Critical)
        .unwrap_err();
    assert_eq!(
        critical.exhausted,
        Exhausted::Pressure(PressureLevel::Critical)
    );
}

#[test]
fn class_accounting_is_separate_and_release_is_checked() {
    let mut budget = ClassBudget::new(quotas());
    budget
        .admit(ResidencyClass::Kv, 300, PressureLevel::Normal)
        .unwrap();
    budget
        .admit(ResidencyClass::Weights, 300, PressureLevel::Normal)
        .unwrap();

    assert_eq!(budget.used(ResidencyClass::Weights), 300);
    assert_eq!(budget.used(ResidencyClass::Kv), 300);
    assert_eq!(
        budget.release(ResidencyClass::Kv, 301),
        Err(ResidencyError::ReleaseExceedsUsage(ResidencyClass::Kv))
    );
    budget.release(ResidencyClass::Kv, 300).unwrap();
    assert_eq!(budget.total_used(), 300);
}

#[test]
fn quotas_reject_invalid_declarations() {
    assert!(ClassQuotas::new(0, []).is_err());
    assert!(ClassQuotas::new(10, [(ResidencyClass::Kv, 11)]).is_err());
    assert!(ClassQuotas::new(10, [(ResidencyClass::Kv, 0)]).is_err());
    assert!(ClassQuotas::new(10, [(ResidencyClass::Kv, 5), (ResidencyClass::Kv, 5)]).is_err());
}

#[test]
fn residency_total_must_fit_the_instance_quota_in_the_ledger() {
    let model = ModelInstanceId::new("model-a").unwrap();
    let mut ledger = ModelInstanceQuotaLedger::new(2_000).unwrap();
    ledger.register(model.clone(), 900).unwrap();

    assert!(quotas().check_fits_instance(&ledger, &model).is_err());

    ledger.reserve_more(&model, 100).unwrap();
    assert!(quotas().check_fits_instance(&ledger, &model).is_ok());
}

#[test]
fn make_room_refuses_without_touching_busy_shards() {
    let mut planner = enabled_planner();
    for id in 1..=3 {
        planner.register_shard(shard(id), 100).unwrap();
        planner.place(shard(id), ResidencyTier::Ram).unwrap();
    }
    planner.pin(shard(1)).unwrap();
    let lease = planner
        .lease_shard(shard(2), &consumer(&[ResidencyTier::Ram]))
        .unwrap();

    // Weights holds 300 of 600. Only shard 3 (100 bytes) is eligible, so a
    // 500-byte request (200 short) is refused and nothing is evicted.
    let refusal = planner
        .make_room(500, &[shard(1), shard(2), shard(3)])
        .unwrap_err();
    assert_eq!(
        refusal,
        ResidencyError::Budget(BudgetRefusal {
            class: ResidencyClass::Weights,
            requested: 500,
            class_remaining: 300,
            total_remaining: 700,
            exhausted: Exhausted::Class(ResidencyClass::Weights),
        })
    );
    assert_eq!(planner.resident_shards().len(), 3);

    // A leased shard is deferred, not dropped, and evicts on release.
    assert_eq!(planner.request_evict(shard(2)), Ok(EvictOutcome::Deferred));
    assert!(planner.resident_shards().contains(&shard(2)));
    assert_eq!(
        planner.release_shard(lease),
        Ok(Some(EvictOutcome::Evicted { freed_bytes: 100 }))
    );
}

#[test]
fn make_room_evicts_unpinned_idle_shards_in_preferred_order() {
    let mut planner = enabled_planner();
    for id in 1..=3 {
        planner.register_shard(shard(id), 100).unwrap();
        planner.place(shard(id), ResidencyTier::Ram).unwrap();
    }
    planner.register_shard(shard(9), 300).unwrap();
    planner.pin(shard(1)).unwrap();
    let lease = planner
        .lease_shard(shard(2), &consumer(&[ResidencyTier::Ram]))
        .unwrap();

    // Weights holds 300 of 600. Only shard 3 is eligible: 100 bytes cannot
    // cover the 200 missing for a 500-byte request.
    assert!(
        planner
            .make_room(500, &[shard(1), shard(2), shard(3)])
            .is_err()
    );
    assert_eq!(planner.resident_shards().len(), 3);

    planner.release_shard(lease).unwrap();
    planner.unpin(shard(1)).unwrap();
    // Preferred order 1, 2, 3: shard 1 then shard 2 free enough.
    let evicted = planner
        .make_room(500, &[shard(1), shard(2), shard(3)])
        .unwrap();
    assert_eq!(evicted, vec![shard(1), shard(2)]);
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 100);
    planner.place(shard(9), ResidencyTier::Ram).unwrap();
}

// ---------------------------------------------------------------------------
// D03: measured cost and the cost-aware policy (3.1, 3.2, 3.3)
// ---------------------------------------------------------------------------

#[test]
fn transfer_cost_is_predicted_only_from_measurements_and_stays_bounded() {
    let mut cost = TransferCostModel::default();
    assert_eq!(cost.predict_ns(500), None);

    cost.record(1000, 2000);
    assert_eq!(cost.predict_ns(500), Some(1000));

    for _ in 0..200 {
        cost.record(1000, 2000);
    }
    assert!(cost.samples < COST_WINDOW_SAMPLES);
    assert_eq!(cost.predict_ns(500), Some(1000));
}

#[test]
fn cost_aware_policy_beats_fixed_budget_and_streaming_on_stall() {
    // S1 is needed soonest but cheap to reload; S2 is reused often and cheap
    // per byte; S3 is large and reused. Budget fits 500 bytes.
    let candidates = [
        candidate(1, 300, 1, Some(0), 0),
        candidate(2, 100, 20, Some(50), 0),
        candidate(3, 400, 5, Some(1), 0),
    ];
    let decision = decide_residency(
        &candidates,
        500,
        PressureLevel::Normal,
        &cost_one_ns_per_byte(),
        &BTreeSet::new(),
        WeightResidencyOptions::enabled(10),
        &mut PolicyHistory::default(),
    );

    assert_eq!(decision.kind, PolicyKind::CostAware);
    assert_eq!(decision.reason, PolicyReason::Selected);
    assert_eq!(decision.keep, BTreeSet::from([shard(2), shard(3)]));
    assert_eq!(decision.predicted_stall_ns, 300);

    let stall_of = |kind| {
        decision
            .alternatives
            .iter()
            .find(|alt| alt.kind == kind)
            .map(|alt| alt.predicted_stall_ns)
    };
    assert_eq!(stall_of(PolicyKind::FixedBudgetSoonest), Some(2000));
    assert_eq!(stall_of(PolicyKind::StreamAll), Some(4300));
}

#[test]
fn pressure_scales_the_budget_the_policy_may_keep() {
    let candidates = [candidate(1, 400, 3, Some(1), 0)];
    let decision = decide_residency(
        &candidates,
        500,
        PressureLevel::High,
        &cost_one_ns_per_byte(),
        &BTreeSet::new(),
        WeightResidencyOptions::enabled(10),
        &mut PolicyHistory::default(),
    );

    assert_eq!(decision.effective_budget_bytes, 250);
    assert!(decision.keep.is_empty());
}

#[test]
fn missing_predictions_fall_back_to_a_conservative_policy() {
    let current = BTreeSet::from([shard(1)]);
    let candidates = [
        candidate(1, 100, 4, Some(1), 0),
        candidate(2, 100, 9, None, 0),
    ];
    let decision = decide_residency(
        &candidates,
        500,
        PressureLevel::Normal,
        &cost_one_ns_per_byte(),
        &current,
        WeightResidencyOptions::enabled(10),
        &mut PolicyHistory::default(),
    );
    assert_eq!(decision.kind, PolicyKind::Conservative);
    assert_eq!(decision.reason, PolicyReason::PredictionMissing);
    assert_eq!(decision.keep, BTreeSet::from([shard(1)]));

    // Without any measurement the same conservative path applies.
    let unmeasured = decide_residency(
        &candidates[..1],
        500,
        PressureLevel::Normal,
        &TransferCostModel::default(),
        &current,
        WeightResidencyOptions::enabled(10),
        &mut PolicyHistory::default(),
    );
    assert_eq!(unmeasured.reason, PolicyReason::PredictionMissing);
    assert_eq!(unmeasured.keep, BTreeSet::from([shard(1)]));
}

#[test]
fn hysteresis_keeps_the_current_plan_unless_the_gain_clears_the_margin() {
    // Keeping shard 1 saves 100 ns of stall out of 1600 (about 6%).
    let candidates = [
        candidate(1, 100, 10, Some(1), 60),
        candidate(2, 100, 10, Some(2), 50),
    ];
    let current = BTreeSet::from([shard(2)]);
    let cost = cost_one_ns_per_byte();

    let held = decide_residency(
        &candidates,
        100,
        PressureLevel::Normal,
        &cost,
        &current,
        WeightResidencyOptions::enabled(10),
        &mut PolicyHistory::default(),
    );
    assert_eq!(held.reason, PolicyReason::Hysteresis);
    assert_eq!(held.keep, current);

    let switched = decide_residency(
        &candidates,
        100,
        PressureLevel::Normal,
        &cost,
        &current,
        WeightResidencyOptions::enabled(0),
        &mut PolicyHistory::default(),
    );
    assert_eq!(switched.reason, PolicyReason::Selected);
    assert_eq!(switched.keep, BTreeSet::from([shard(1)]));
}

#[test]
fn oscillating_keep_sets_switch_to_conservative_and_stop_thrashing() {
    let mut history = PolicyHistory::default();
    let a = BTreeSet::from([shard(1)]);
    let b = BTreeSet::from([shard(2)]);
    for index in 0..6 {
        history.record(if index % 2 == 0 { &a } else { &b });
    }
    assert!(history.oscillating());

    let candidates = [
        candidate(1, 100, 4, Some(1), 0),
        candidate(2, 100, 4, Some(1), 0),
    ];
    let decision = decide_residency(
        &candidates,
        100,
        PressureLevel::Normal,
        &cost_one_ns_per_byte(),
        &a,
        WeightResidencyOptions::enabled(10),
        &mut history,
    );
    assert_eq!(decision.kind, PolicyKind::Conservative);
    assert_eq!(decision.reason, PolicyReason::Oscillation);
    assert!(decision.keep.len() <= 1);
}

#[test]
fn stable_keep_sets_do_not_count_as_oscillation() {
    let mut history = PolicyHistory::default();
    let a = BTreeSet::from([shard(1)]);
    for _ in 0..10 {
        history.record(&a);
    }
    assert!(!history.oscillating());
}

// ---------------------------------------------------------------------------
// D02: placements, pins, leases, plan validation (2.2, 2.3)
// ---------------------------------------------------------------------------

#[test]
fn each_tier_replica_has_an_accounted_lease_and_reachable_consumer() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    planner.register_shard(shard(2), 200).unwrap();
    planner.register_shard(shard(3), 300).unwrap();
    planner.place(shard(1), ResidencyTier::Vram).unwrap();
    planner.place(shard(2), ResidencyTier::Ram).unwrap();
    planner.place(shard(3), ResidencyTier::Ssd).unwrap();

    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 100);
    assert_eq!(planner.tier_reserved(ResidencyTier::Ram), 200);
    assert_eq!(planner.tier_reserved(ResidencyTier::Ssd), 300);
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 600);

    let plan = planner.plan().unwrap();
    assert_eq!(plan.generation, PlanGeneration(1));
    assert_eq!(plan.entries.len(), 3);
    assert!(plan.entries.iter().all(|entry| entry.replicas.len() == 1
        && entry.decision == ResidencyDecision::Resident));

    // A compute consumer on Vram and Ram cannot read the SSD-only replica.
    let compute = consumer(&[ResidencyTier::Ram, ResidencyTier::Vram]);
    assert_eq!(
        planner.validate_plan(&plan, &compute),
        Err(ResidencyError::NotReachable {
            shard: shard(3),
            tier: ResidencyTier::Ssd,
        })
    );
    // Every tier reachable: the plan validates.
    let all = consumer(&[ResidencyTier::Ssd, ResidencyTier::Ram, ResidencyTier::Vram]);
    planner.validate_plan(&plan, &all).unwrap();

    // Leases follow the same reachability rule.
    let lease = planner
        .lease_shard(shard(1), &consumer(&[ResidencyTier::Vram]))
        .unwrap();
    assert_eq!(
        planner.lease_shard(shard(1), &consumer(&[ResidencyTier::Ssd])),
        Err(ResidencyError::NotReachable {
            shard: shard(1),
            tier: ResidencyTier::Vram,
        })
    );
    planner.release_shard(lease).unwrap();
}

#[test]
fn a_plan_with_an_unaccounted_replica_is_refused() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    let mut plan = planner.plan().unwrap();
    plan.entries[0].replicas[0].lease = 9_999;

    assert_eq!(
        planner.validate_plan(&plan, &consumer(&[ResidencyTier::Ram])),
        Err(ResidencyError::UnknownLease)
    );
}

#[test]
fn placement_refused_by_a_tier_rolls_back_the_budget() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 600).unwrap();

    assert_eq!(
        planner.place(shard(1), ResidencyTier::Vram),
        Err(ResidencyError::Tier(TierRefusal {
            tier: ResidencyTier::Vram,
            requested: 600,
            remaining: 500,
        }))
    );
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 0);
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 0);
}

#[test]
fn evicting_a_pinned_shard_is_rejected_and_an_active_lease_survives() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    planner.place(shard(1), ResidencyTier::Vram).unwrap();
    planner.pin(shard(1)).unwrap();
    let lease = planner
        .lease_shard(shard(1), &consumer(&[ResidencyTier::Vram]))
        .unwrap();

    assert_eq!(
        planner.request_evict(shard(1)),
        Err(ResidencyError::ShardPinned(shard(1)))
    );

    planner.unpin(shard(1)).unwrap();
    assert_eq!(planner.request_evict(shard(1)), Ok(EvictOutcome::Deferred));
    // The lease still reads the replica: nothing was invalidated.
    assert!(planner.resident_shards().contains(&shard(1)));
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 100);

    assert_eq!(
        planner.release_shard(lease),
        Ok(Some(EvictOutcome::Evicted { freed_bytes: 100 }))
    );
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 0);
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 0);
}

// ---------------------------------------------------------------------------
// D05: completion-safe staged buffers (5.1, 5.2, 5.3)
// ---------------------------------------------------------------------------

#[test]
fn buffer_walks_empty_inflight_ready_leased_reclaim() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    assert_eq!(buffer.state(), BufferState::Empty);

    buffer.begin_load(1, tok(1)).unwrap();
    assert_eq!(buffer.state(), BufferState::Inflight);
    buffer
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    // The I/O finished, but the device fence has not completed yet.
    assert_eq!(buffer.settle(&done(&[])), BufferState::Inflight);
    assert_eq!(buffer.settle(&done(&[1])), BufferState::Ready);
    assert_eq!(buffer.generation(), Some(1));

    let lease = buffer.lease(1).unwrap();
    assert_eq!(buffer.state(), BufferState::Leased);
    assert_eq!(
        buffer.release(lease, Some(tok(2))).unwrap(),
        BufferState::Ready
    );

    // The consumer fence of the released lease still gates reclaim.
    assert_eq!(buffer.retire().unwrap(), BufferState::Reclaim);
    assert_eq!(
        buffer.try_reclaim(&done(&[])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(buffer.try_reclaim(&done(&[2])).unwrap(), BufferState::Empty);
}

#[test]
fn ready_is_never_reached_without_a_validated_load() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    buffer.begin_load(1, tok(1)).unwrap();
    buffer
        .complete_io(LoadOutcome::Finished { validated: false })
        .unwrap();

    assert_eq!(buffer.settle(&done(&[1])), BufferState::Empty);
    assert_ne!(buffer.state(), BufferState::Ready);
    assert_eq!(buffer.lease(1), Err(BufferError::NotReady));
}

#[test]
fn an_io_failure_is_quarantined_until_its_fence_completes() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    buffer.begin_load(1, tok(7)).unwrap();
    buffer.complete_io(LoadOutcome::Failed).unwrap();

    assert_eq!(buffer.settle(&done(&[])), BufferState::Reclaim);
    assert_eq!(
        buffer.try_reclaim(&done(&[])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(buffer.try_reclaim(&done(&[7])).unwrap(), BufferState::Empty);
}

#[test]
fn cancellation_racing_an_inflight_copy_never_publishes_ready() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    buffer.begin_load(1, tok(3)).unwrap();
    buffer
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    // The cancel lands after the I/O was validated but before its fence.
    buffer.cancel().unwrap();

    assert_eq!(buffer.settle(&done(&[])), BufferState::Reclaim);
    assert_eq!(buffer.settle(&done(&[3])), BufferState::Reclaim);
    assert_eq!(buffer.try_reclaim(&done(&[3])).unwrap(), BufferState::Empty);
    // A late completion cannot resurrect the cancelled load.
    assert!(
        buffer
            .complete_io(LoadOutcome::Finished { validated: true })
            .is_err()
    );
}

#[test]
fn reclaim_waits_for_the_consumer_fence_of_a_retiring_generation() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    buffer.begin_load(1, tok(1)).unwrap();
    buffer
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    buffer.settle(&done(&[1]));
    let lease = buffer.lease(1).unwrap();

    assert_eq!(buffer.retire().unwrap(), BufferState::Leased);
    assert_eq!(buffer.lease(1), Err(BufferError::Retiring));
    assert_eq!(
        buffer.release(lease, Some(tok(9))).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(
        buffer.try_reclaim(&done(&[])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(buffer.try_reclaim(&done(&[9])).unwrap(), BufferState::Empty);
}

#[test]
fn consumers_acquire_only_the_current_generation() {
    let mut first = StagedBuffer::new(1, 64).unwrap();
    first.begin_load(1, tok(1)).unwrap();
    first
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    first.settle(&done(&[1]));

    let mut second = StagedBuffer::new(2, 64).unwrap();
    second.begin_load(2, tok(2)).unwrap();

    let lease = first.lease(1).unwrap();
    assert_eq!(lease.generation(), 1);
    assert_eq!(
        first.lease(2),
        Err(BufferError::StaleGeneration {
            requested: 2,
            current: 1,
        })
    );
    assert_eq!(second.lease(2), Err(BufferError::NotReady));
    // A lease from one buffer cannot release another.
    assert_eq!(second.release(lease, None), Err(BufferError::UnknownLease));
    assert_eq!(first.release(lease, None).unwrap(), BufferState::Ready);
    assert_eq!(first.release(lease, None), Err(BufferError::UnknownLease));
}

#[test]
fn generations_must_increase_and_a_busy_buffer_cannot_restart() {
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    buffer.begin_load(2, tok(1)).unwrap();
    // A busy buffer refuses a second load outright.
    assert!(matches!(
        buffer.begin_load(3, tok(2)),
        Err(BufferError::InvalidTransition { .. })
    ));
    buffer
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    buffer.settle(&done(&[1]));
    let lease = buffer.lease(2).unwrap();
    buffer.retire().unwrap();
    assert_eq!(
        buffer.release(lease, Some(tok(8))).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(buffer.try_reclaim(&done(&[8])).unwrap(), BufferState::Empty);

    // Generation 2 is not newer than the last one begun.
    assert_eq!(
        buffer.begin_load(2, tok(9)),
        Err(BufferError::GenerationNotNewer {
            requested: 2,
            last: 2,
        })
    );
    buffer.begin_load(3, tok(9)).unwrap();
    assert!(StagedBuffer::new(3, 0).is_err());
}

// ---------------------------------------------------------------------------
// D04: authorized, bounded, verified streaming (4.3)
// ---------------------------------------------------------------------------

struct MemSource {
    id: String,
    data: Vec<u8>,
    reads: Cell<u32>,
    fail: bool,
}

impl MemSource {
    fn new(id: &str, data: Vec<u8>) -> Self {
        Self {
            id: id.to_owned(),
            data,
            reads: Cell::new(0),
            fail: false,
        }
    }
}

impl ArtifactRangeSource for MemSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn len_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        self.reads.set(self.reads.get() + 1);
        if self.fail {
            return Err("disk unplugged".to_owned());
        }
        let start = offset as usize;
        buf.copy_from_slice(&self.data[start..start + buf.len()]);
        Ok(())
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(bytes));
    out
}

fn authorization(id: &str) -> RangeAuthorization {
    RangeAuthorization {
        source_id: id.to_owned(),
        max_range_bytes: 4096,
        chunk_bytes: 64,
    }
}

fn artifact() -> Vec<u8> {
    (0..1000u32).map(|value| (value % 251) as u8).collect()
}

#[test]
fn verified_range_publishes_bytes_only_after_a_matching_digest() {
    let data = artifact();
    let expected = data[100..400].to_vec();
    let mut source = MemSource::new("weights.bin", data);
    let request = RangeRequest {
        offset: 100,
        len: 300,
        sha256: digest(&expected),
    };

    let bytes = read_verified_range(&mut source, &authorization("weights.bin"), &request).unwrap();
    assert_eq!(bytes, expected);
    assert!(source.reads.get() > 1, "reads are chunked");
}

#[test]
fn a_read_failure_or_changed_bytes_never_publish_a_generation() {
    let data = artifact();
    let good = digest(&data[100..400]);

    let mut failing = MemSource::new("weights.bin", artifact());
    failing.fail = true;
    let request = RangeRequest {
        offset: 100,
        len: 300,
        sha256: good,
    };
    assert_eq!(
        read_verified_range(&mut failing, &authorization("weights.bin"), &request),
        Err(StreamError::ReadFailed("disk unplugged".to_owned()))
    );

    let mut changed_bytes = artifact();
    changed_bytes[150] ^= 0xFF;
    let mut changed = MemSource::new("weights.bin", changed_bytes);
    assert_eq!(
        read_verified_range(&mut changed, &authorization("weights.bin"), &request),
        Err(StreamError::DigestMismatch)
    );
}

#[test]
fn unauthorized_out_of_bounds_and_oversized_requests_are_refused_before_reading() {
    let mut source = MemSource::new("weights.bin", artifact());
    let good = RangeRequest {
        offset: 0,
        len: 10,
        sha256: [0; 32],
    };
    assert_eq!(
        read_verified_range(&mut source, &authorization("other.bin"), &good),
        Err(StreamError::Unauthorized)
    );
    let past_end = RangeRequest {
        offset: 995,
        len: 10,
        sha256: [0; 32],
    };
    assert_eq!(
        read_verified_range(&mut source, &authorization("weights.bin"), &past_end),
        Err(StreamError::OutOfBounds)
    );
    let oversized = RangeRequest {
        offset: 0,
        len: 5000,
        sha256: [0; 32],
    };
    assert_eq!(
        read_verified_range(&mut source, &authorization("weights.bin"), &oversized),
        Err(StreamError::RangeTooLarge {
            len: 5000,
            max: 4096
        })
    );
    let mut huge_chunk = authorization("weights.bin");
    huge_chunk.chunk_bytes = MAX_RANGE_CHUNK_BYTES + 1;
    assert!(matches!(
        read_verified_range(&mut source, &huge_chunk, &good),
        Err(StreamError::InvalidChunk { .. })
    ));
    assert_eq!(source.reads.get(), 0);
}

#[test]
fn provider_without_host_to_device_refuses_before_any_read() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    let mut source = MemSource::new("weights.bin", artifact());
    let request = RangeRequest {
        offset: 0,
        len: 100,
        sha256: digest(&artifact()[..100]),
    };

    assert_eq!(
        planner.load_verified_range(
            shard(1),
            ResidencyTier::Vram,
            &mut buffer,
            &mut source,
            &authorization("weights.bin"),
            &request,
            1,
            tok(1),
            ProviderMovement {
                host_to_device: false,
            },
            &done(&[1]),
        ),
        Err(ResidencyError::Unsupported {
            operation: "host_to_device",
        })
    );
    assert_eq!(source.reads.get(), 0);
    assert_eq!(buffer.state(), BufferState::Empty);
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 0);
}

#[test]
fn failed_streams_leave_no_replica_and_no_inflight_block() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    let mut buffer = StagedBuffer::new(1, 64).unwrap();
    let mut source = MemSource::new("weights.bin", artifact());
    let request = RangeRequest {
        offset: 0,
        len: 100,
        sha256: digest(&[0u8; 100]),
    };

    let result = planner.load_verified_range(
        shard(1),
        ResidencyTier::Vram,
        &mut buffer,
        &mut source,
        &authorization("weights.bin"),
        &request,
        1,
        tok(1),
        ProviderMovement {
            host_to_device: true,
        },
        &done(&[1]),
    );
    assert_eq!(
        result,
        Err(ResidencyError::Stream(StreamError::DigestMismatch))
    );
    assert_eq!(buffer.state(), BufferState::Empty);
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 0);
    assert_eq!(
        planner.request_evict(shard(1)),
        Ok(EvictOutcome::Evicted { freed_bytes: 0 })
    );
}

#[test]
fn verified_stream_places_a_streamed_replica_only_once_ready() {
    let data = artifact();
    let expected = data[0..200].to_vec();
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 200).unwrap();
    let mut buffer = StagedBuffer::new(1, 256).unwrap();
    let mut source = MemSource::new("weights.bin", data);
    let request = RangeRequest {
        offset: 0,
        len: 200,
        sha256: digest(&expected),
    };

    let (state, bytes) = planner
        .load_verified_range(
            shard(1),
            ResidencyTier::Vram,
            &mut buffer,
            &mut source,
            &authorization("weights.bin"),
            &request,
            1,
            tok(4),
            ProviderMovement {
                host_to_device: true,
            },
            &done(&[4]),
        )
        .unwrap();

    assert_eq!(state, BufferState::Ready);
    assert_eq!(bytes, Some(expected));
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 200);
    let plan = planner.plan().unwrap();
    assert_eq!(plan.entries[0].decision, ResidencyDecision::Streamed);
}

#[test]
fn an_unfinished_fence_keeps_the_load_inflight_and_blocks_eviction() {
    let data = artifact();
    let expected = data[0..200].to_vec();
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 200).unwrap();
    let mut buffer = StagedBuffer::new(1, 256).unwrap();
    let mut source = MemSource::new("weights.bin", data);
    let request = RangeRequest {
        offset: 0,
        len: 200,
        sha256: digest(&expected),
    };

    let (state, bytes) = planner
        .load_verified_range(
            shard(1),
            ResidencyTier::Vram,
            &mut buffer,
            &mut source,
            &authorization("weights.bin"),
            &request,
            1,
            tok(5),
            ProviderMovement {
                host_to_device: true,
            },
            &done(&[]),
        )
        .unwrap();
    // Verified, but the device fence is still pending: not READY, no bytes out.
    assert_eq!(state, BufferState::Inflight);
    assert_eq!(bytes, None);
    assert_eq!(planner.request_evict(shard(1)), Ok(EvictOutcome::Deferred));

    assert_eq!(
        planner.settle_load(shard(1), &mut buffer, &done(&[5])),
        Ok(BufferState::Ready)
    );
    assert_eq!(planner.tier_reserved(ResidencyTier::Vram), 0);
}

#[test]
fn cancelling_an_inflight_load_quarantines_it_until_its_fence() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    let mut buffer = StagedBuffer::new(1, 128).unwrap();
    planner
        .begin_load(shard(1), &mut buffer, 1, tok(6))
        .unwrap();

    assert_eq!(
        planner.cancel_load(shard(1), &mut buffer, &done(&[])),
        Ok(BufferState::Reclaim)
    );
    assert_eq!(
        planner.request_evict(shard(1)),
        Ok(EvictOutcome::Evicted { freed_bytes: 0 })
    );
    assert_eq!(buffer.try_reclaim(&done(&[6])).unwrap(), BufferState::Empty);
}

// ---------------------------------------------------------------------------
// Pressure admission during concurrent work (6.2, 6.3)
// ---------------------------------------------------------------------------

#[test]
fn pressure_rising_during_generation_refuses_speculative_work_and_keeps_reservations() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 300).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    let lease = planner
        .lease_shard(shard(1), &consumer(&[ResidencyTier::Ram]))
        .unwrap();

    planner.admit(ResidencyClass::Kv, 200).unwrap();
    planner.set_pressure(PressureLevel::High).unwrap();

    let refusal = planner.admit(ResidencyClass::Prefetch, 10).unwrap_err();
    assert_eq!(
        refusal,
        ResidencyError::Budget(BudgetRefusal {
            class: ResidencyClass::Prefetch,
            requested: 10,
            class_remaining: 100,
            total_remaining: 500,
            exhausted: Exhausted::Pressure(PressureLevel::High),
        })
    );
    // Reserved weights and KV are untouched by the refusal.
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 300);
    assert_eq!(planner.budget().used(ResidencyClass::Kv), 200);
    assert_eq!(planner.budget().used(ResidencyClass::Prefetch), 0);
    assert_eq!(planner.tier_reserved(ResidencyTier::Ram), 300);

    planner.release_shard(lease).unwrap();
}

#[test]
fn no_compatible_eviction_rejects_new_work_without_stealing_leases() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 300).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    planner.register_shard(shard(2), 300).unwrap();
    planner.place(shard(2), ResidencyTier::Ram).unwrap();
    let lease_a = planner
        .lease_shard(shard(1), &consumer(&[ResidencyTier::Ram]))
        .unwrap();
    let lease_b = planner
        .lease_shard(shard(2), &consumer(&[ResidencyTier::Ram]))
        .unwrap();
    planner.register_shard(shard(3), 300).unwrap();

    let refusal = planner.make_room(300, &[shard(1), shard(2)]).unwrap_err();
    assert!(matches!(
        refusal,
        ResidencyError::Budget(BudgetRefusal {
            exhausted: Exhausted::Class(ResidencyClass::Weights),
            ..
        })
    ));
    assert_eq!(planner.resident_shards().len(), 2);
    // Both leases are still valid and release cleanly.
    planner.release_shard(lease_a).unwrap();
    planner.release_shard(lease_b).unwrap();
}

#[test]
fn plan_generations_advance_and_disabled_plans_are_not_produced() {
    let mut planner = enabled_planner();
    assert_eq!(planner.plan().unwrap().generation.value(), 1);
    assert_eq!(planner.plan().unwrap().generation.value(), 2);

    let mut disabled = WeightResidencyPlanner::new(
        WeightResidencyOptions::disabled(),
        quotas(),
        [(ResidencyTier::Ram, 1)],
    );
    assert_eq!(disabled.plan(), Err(ResidencyError::Disabled));
}

// ---------------------------------------------------------------------------
// D05: every consumer fence gates reclaim, not only the last release's
// ---------------------------------------------------------------------------

/// Brings a buffer to READY for generation 1 and returns it.
fn ready_buffer(id: u64) -> StagedBuffer {
    let mut buffer = StagedBuffer::new(id, 64).unwrap();
    buffer.begin_load(1, tok(1)).unwrap();
    buffer
        .complete_io(LoadOutcome::Finished { validated: true })
        .unwrap();
    buffer.settle(&done(&[1]));
    buffer
}

#[test]
fn reclaim_needs_every_consumer_fence_of_two_leases() {
    let mut buffer = ready_buffer(1);
    let first = buffer.lease(1).unwrap();
    let second = buffer.lease(1).unwrap();
    assert_eq!(buffer.retire().unwrap(), BufferState::Leased);
    assert_eq!(
        buffer.release(first, Some(tok(10))).unwrap(),
        BufferState::Leased
    );
    assert_eq!(
        buffer.release(second, Some(tok(11))).unwrap(),
        BufferState::Reclaim
    );

    // Only B completed: A still reads the buffer, so the slot stays quarantined.
    assert_eq!(
        buffer.try_reclaim(&done(&[11])).unwrap(),
        BufferState::Reclaim
    );
    assert!(buffer.begin_load(2, tok(50)).is_err());
    // A completing as well releases the slot for the next generation.
    assert_eq!(
        buffer.try_reclaim(&done(&[10, 11])).unwrap(),
        BufferState::Empty
    );
    assert_eq!(buffer.begin_load(2, tok(50)), Ok(()));
}

#[test]
fn a_fenceless_last_release_does_not_drop_an_earlier_consumer_fence() {
    let mut buffer = ready_buffer(1);
    let first = buffer.lease(1).unwrap();
    let second = buffer.lease(1).unwrap();
    buffer.retire().unwrap();
    buffer.release(first, Some(tok(20))).unwrap();
    assert_eq!(buffer.release(second, None).unwrap(), BufferState::Reclaim);

    assert_eq!(
        buffer.try_reclaim(&done(&[])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(
        buffer.try_reclaim(&done(&[20])).unwrap(),
        BufferState::Empty
    );
}

#[test]
fn release_to_ready_keeps_the_consumer_fence_through_retirement() {
    let mut buffer = ready_buffer(1);
    let lease = buffer.lease(1).unwrap();
    assert_eq!(
        buffer.release(lease, Some(tok(30))).unwrap(),
        BufferState::Ready
    );

    assert_eq!(buffer.retire().unwrap(), BufferState::Reclaim);
    assert_eq!(
        buffer.try_reclaim(&done(&[])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(
        buffer.try_reclaim(&done(&[30])).unwrap(),
        BufferState::Empty
    );
}

#[test]
fn fences_from_a_ready_round_trip_gate_the_retiring_lease_too() {
    let mut buffer = ready_buffer(1);
    let first = buffer.lease(1).unwrap();
    buffer.release(first, Some(tok(40))).unwrap();
    assert_eq!(buffer.state(), BufferState::Ready);

    let second = buffer.lease(1).unwrap();
    buffer.retire().unwrap();
    assert_eq!(
        buffer.release(second, Some(tok(41))).unwrap(),
        BufferState::Reclaim
    );

    assert_eq!(
        buffer.try_reclaim(&done(&[41])).unwrap(),
        BufferState::Reclaim
    );
    assert_eq!(
        buffer.try_reclaim(&done(&[40, 41])).unwrap(),
        BufferState::Empty
    );
}

#[test]
fn placement_outlook_awaits_recycling_only_when_deferred_bytes_cover_the_shortfall() {
    // Generous class quota, so only the RAM tier (1000 bytes) binds.
    let mut planner = WeightResidencyPlanner::new(
        WeightResidencyOptions::enabled(10),
        ClassQuotas::new(2_000, [(ResidencyClass::Weights, 2_000)]).unwrap(),
        [(ResidencyTier::Ram, 1_000)],
    );
    planner.register_shard(shard(1), 300).unwrap();
    planner.register_shard(shard(2), 800).unwrap();
    planner.register_shard(shard(3), 50).unwrap();
    planner.register_shard(shard(4), 900).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    planner.place(shard(3), ResidencyTier::Ram).unwrap();
    // Nothing is deferred: 650 bytes remain on RAM, so 800 is exhausted.
    assert_eq!(
        planner.placement_outlook(shard(2), ResidencyTier::Ram),
        Ok(PlacementOutlook::Exhausted(ResidencyError::Tier(
            TierRefusal {
                tier: ResidencyTier::Ram,
                requested: 800,
                remaining: 650,
            }
        )))
    );

    let lease = planner
        .lease_shard(shard(1), &consumer(&[ResidencyTier::Ram]))
        .unwrap();
    assert_eq!(planner.request_evict(shard(1)), Ok(EvictOutcome::Deferred));
    // The deferred 300 bytes cover the 250-byte shortfall of a 900-byte shard.
    assert_eq!(
        planner.placement_outlook(shard(4), ResidencyTier::Ram),
        Ok(PlacementOutlook::AwaitingRecycle {
            requested: 900,
            shortfall: 250,
            recyclable: 300,
        })
    );
    // The outlook changes nothing.
    assert_eq!(planner.tier_reserved(ResidencyTier::Ram), 350);
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 350);

    planner.release_shard(lease).unwrap();
    assert_eq!(
        planner.placement_outlook(shard(4), ResidencyTier::Ram),
        Ok(PlacementOutlook::Fits)
    );
}

#[test]
fn a_plan_is_stale_after_any_later_mutation() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    let plan = planner.plan().unwrap();
    planner
        .validate_plan(&plan, &consumer(&[ResidencyTier::Ram]))
        .unwrap();

    planner.pin(shard(1)).unwrap();
    assert_eq!(
        planner.validate_plan(&plan, &consumer(&[ResidencyTier::Ram])),
        Err(ResidencyError::StalePlan {
            plan_epoch: plan.epoch,
            current_epoch: plan.epoch + 1,
        })
    );
}

#[test]
fn a_deferred_eviction_runs_when_the_last_inflight_load_settles() {
    let mut planner = enabled_planner();
    planner.register_shard(shard(1), 100).unwrap();
    planner.place(shard(1), ResidencyTier::Ram).unwrap();
    let mut buffer = StagedBuffer::new(1, 100).unwrap();
    planner
        .begin_load(shard(1), &mut buffer, 1, tok(7))
        .unwrap();
    assert_eq!(planner.request_evict(shard(1)), Ok(EvictOutcome::Deferred));

    planner
        .finish_load(
            shard(1),
            &mut buffer,
            LoadOutcome::Finished { validated: true },
            &done(&[7]),
        )
        .unwrap();
    assert!(planner.resident_shards().is_empty());
    assert_eq!(planner.budget().used(ResidencyClass::Weights), 0);
    assert_eq!(planner.tier_reserved(ResidencyTier::Ram), 0);
}
