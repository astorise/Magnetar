use crate::binding::ProviderBinding;
use crate::capability::CapabilityVersion;
use crate::kernel::{KernelId, KernelImplementationFamily, KernelOperatorVersionRange};
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_generation_leases::{
    CaptureKey, CaptureOutcome, CaptureTable, GenerationLeaseError, GenerationLifecycle,
    GenerationRef, GenerationRegistry, GenerationStat, InFlightInterruption, LifecycleEvent,
};
use crate::kernel_registry::RevocationInFlightPolicy;
use crate::operator::{OperatorFamily, OperatorId};

/// Rollback window, in steps of the injected counter.
const WINDOW: u64 = 3;

fn kernel_id() -> KernelId {
    KernelId::new(
        ProviderBinding::new("lease-provider"),
        "matmul-lease",
        CapabilityVersion::new(1, 0, 0),
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        KernelOperatorVersionRange::exact(1),
        KernelImplementationFamily::TestFixture,
    )
}

fn g(generation: u64) -> GenerationRef {
    GenerationRef::new(kernel_id(), PreparedKernelGeneration::new(generation))
}

fn registry() -> GenerationRegistry {
    GenerationRegistry::new(WINDOW)
}

/// Prepares and promotes generations `1..=count` in order. Generation `k`
/// supersedes `k - 1`, which drains.
fn promoted(registry: &GenerationRegistry, count: u64) {
    for generation in 1..=count {
        registry.prepare(g(generation)).expect("prepare");
        registry.promote(&g(generation)).expect("promote");
    }
}

// Task 2.1: leases held by plans, captures and in-flight requests.

#[test]
fn lease_is_released_on_drop() {
    let reg = registry();
    reg.prepare(g(1)).expect("prepare");
    {
        let lease = reg.acquire([g(1)]).expect("acquire");
        assert_eq!(lease.generations().count(), 1);
        assert_eq!(reg.leases(&g(1)), Some(1));
    }
    assert_eq!(reg.leases(&g(1)), Some(0));
}

#[test]
fn explicit_release_is_idempotent_and_releases_one_lease() {
    let reg = registry();
    promoted(&reg, 2);
    let mut first = reg.acquire([g(1)]).expect("acquire");
    let _second = reg.acquire([g(1)]).expect("acquire");
    assert_eq!(reg.leases(&g(1)), Some(2));

    first.release().expect("release");
    first.release().expect("second release is a no-op");
    assert!(first.is_released());
    assert_eq!(reg.leases(&g(1)), Some(1));

    reg.advance(WINDOW).expect("advance");
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));
    assert!(reg.take_events().is_empty());
}

#[test]
fn completion_and_cancellation_release_leases() {
    let reg = registry();
    promoted(&reg, 2);
    let done = reg.acquire([g(1)]).expect("acquire");
    let cancelled = reg.acquire([g(1)]).expect("acquire");

    done.complete().expect("complete");
    assert_eq!(reg.leases(&g(1)), Some(1));
    reg.advance(WINDOW).expect("advance");
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));

    cancelled.cancel().expect("cancel");
    assert_eq!(reg.leases(&g(1)), None);
    assert_eq!(
        reg.take_events(),
        vec![LifecycleEvent::Destroyed(g(1))],
        "the last lease gone after the window destroys the generation"
    );
}

#[test]
fn acquire_is_all_or_nothing() {
    let reg = registry();
    reg.prepare(g(1)).expect("prepare");
    let error = reg.acquire([g(1), g(9)]).expect_err("g9 is unknown");
    assert_eq!(error, GenerationLeaseError::UnknownGeneration(g(9)));
    assert_eq!(reg.leases(&g(1)), Some(0));

    let lease = reg.acquire([g(1), g(1)]).expect("duplicates collapse");
    assert_eq!(lease.generations().count(), 1);
    assert_eq!(reg.leases(&g(1)), Some(1));
}

#[test]
fn revoked_generation_grants_no_new_lease() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::AllowToComplete)
        .expect("revoke");

    assert_eq!(
        reg.acquire([g(1)]).expect_err("revoked"),
        GenerationLeaseError::NotLeasable {
            generation: g(1),
            phase: GenerationLifecycle::Revoked(RevocationInFlightPolicy::AllowToComplete),
        }
    );
    assert_eq!(reg.leases(&g(1)), Some(1));
    drop(plan);
    assert_eq!(
        reg.take_events(),
        vec![LifecycleEvent::Destroyed(g(1))],
        "the in-flight holder's release frees the revoked generation"
    );
}

#[test]
fn capture_holds_a_lease_until_released() {
    let reg = registry();
    promoted(&reg, 1);
    let mut captures = CaptureTable::new();
    let key = CaptureKey::new("decode-graph", [g(1)]);

    assert_eq!(
        captures
            .replay_or_record(&reg, key.clone())
            .expect("record"),
        CaptureOutcome::Recorded
    );
    assert_eq!(reg.leases(&g(1)), Some(1));
    assert_eq!(
        captures
            .replay_or_record(&reg, key.clone())
            .expect("replay"),
        CaptureOutcome::Replayed
    );
    assert_eq!(reg.leases(&g(1)), Some(1), "a replay takes no new lease");

    assert!(captures.release(&key).expect("release"));
    assert!(!captures.release(&key).expect("second release"));
    assert_eq!(reg.leases(&g(1)), Some(0));
    assert!(captures.is_empty());
}

// Task 2.2: drain at zero leases and after the rollback window.

#[test]
fn retired_generation_is_destroyed_only_at_zero_leases() {
    let reg = registry();
    reg.prepare(g(1)).expect("prepare");
    let lease = reg.acquire([g(1)]).expect("acquire");
    reg.retire(&g(1)).expect("retire");
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));

    reg.advance(WINDOW).expect("advance");
    assert_eq!(
        reg.phase(&g(1)),
        Some(GenerationLifecycle::Draining),
        "the window has passed but a request still holds it"
    );
    assert!(reg.take_events().is_empty());

    drop(lease);
    assert_eq!(reg.phase(&g(1)), None);
    assert_eq!(reg.take_events(), vec![LifecycleEvent::Destroyed(g(1))]);
}

#[test]
fn retired_generation_is_held_until_its_window_closes() {
    let reg = registry();
    reg.prepare(g(1)).expect("prepare");
    reg.retire(&g(1)).expect("retire");

    reg.advance(WINDOW - 1).expect("advance");
    assert_eq!(
        reg.phase(&g(1)),
        Some(GenerationLifecycle::Draining),
        "zero leases, but the rollback window is still open"
    );
    assert!(reg.take_events().is_empty());

    reg.advance(1).expect("advance");
    assert_eq!(reg.phase(&g(1)), None);
    assert_eq!(reg.take_events(), vec![LifecycleEvent::Destroyed(g(1))]);
}

#[test]
fn superseded_generation_drains_after_promotion() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.prepare(g(2)).expect("prepare");
    reg.promote(&g(2)).expect("promote");

    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));
    reg.advance(WINDOW).expect("advance");
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));
    assert!(reg.take_events().is_empty());
    assert_eq!(reg.active(&kernel_id()), Some(g(2)));

    drop(plan);
    assert_eq!(reg.phase(&g(1)), None);
    assert_eq!(reg.phase(&g(2)), Some(GenerationLifecycle::Active));
    let events = reg.take_events();
    assert_eq!(events, vec![LifecycleEvent::Destroyed(g(1))]);
    assert!(reg.take_events().is_empty(), "events are taken once");
}

#[test]
fn step_counter_and_window_arithmetic_are_checked() {
    let reg = GenerationRegistry::new(5);
    reg.advance(u64::MAX - 2).expect("advance");
    reg.prepare(g(1)).expect("prepare");
    assert_eq!(
        reg.retire(&g(1)).expect_err("window end overflows"),
        GenerationLeaseError::CounterOverflow
    );
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Prepared));

    assert_eq!(
        reg.advance(3).expect_err("step overflows"),
        GenerationLeaseError::CounterOverflow
    );
    assert_eq!(reg.step(), u64::MAX - 2);
}

#[test]
fn promote_and_retire_reject_phases_they_cannot_take() {
    let reg = registry();
    promoted(&reg, 1);
    assert_eq!(
        reg.promote(&g(1)).expect_err("already active"),
        GenerationLeaseError::NotPromotable {
            generation: g(1),
            phase: GenerationLifecycle::Active,
        }
    );
    assert_eq!(
        reg.retire(&g(1))
            .expect_err("active is revoked, not retired"),
        GenerationLeaseError::NotRetirable {
            generation: g(1),
            phase: GenerationLifecycle::Active,
        }
    );
}

// Task 2.3: capture keys carry the generation set.

#[test]
fn capture_key_includes_the_generation_set() {
    let on_one = CaptureKey::new("decode", [g(1)]);
    let on_two = CaptureKey::new("decode", [g(2)]);
    assert_ne!(on_one, on_two);
    assert_ne!(on_one, CaptureKey::new("prefill", [g(1)]));
    assert_eq!(
        CaptureKey::new("decode", [g(2), g(1), g(1)]),
        CaptureKey::new("decode", [g(1), g(2)]),
        "order and duplicates do not change the key"
    );
    assert_eq!(on_one.base(), "decode");
    assert_eq!(on_one.generations().count(), 1);
}

#[test]
fn step_resolved_to_another_generation_records_a_new_capture() {
    let reg = registry();
    promoted(&reg, 1);
    let mut captures = CaptureTable::new();
    let on_one = CaptureKey::new("decode", [g(1)]);
    assert_eq!(
        captures
            .replay_or_record(&reg, on_one.clone())
            .expect("record"),
        CaptureOutcome::Recorded
    );

    reg.prepare(g(2)).expect("prepare");
    reg.promote(&g(2)).expect("promote");
    let on_two = CaptureKey::new("decode", [g(2)]);
    assert_eq!(
        captures
            .replay_or_record(&reg, on_two.clone())
            .expect("record"),
        CaptureOutcome::Recorded,
        "the step resolved to generation 2 must not replay the capture of generation 1"
    );
    assert_eq!(
        captures
            .replay_or_record(&reg, on_one.clone())
            .expect("replay"),
        CaptureOutcome::Replayed
    );
    assert_eq!(captures.len(), 2);
    assert_eq!(reg.leases(&g(1)), Some(1));
    assert_eq!(reg.leases(&g(2)), Some(1));

    assert!(captures.release(&on_one).expect("release"));
    assert_eq!(reg.leases(&g(1)), Some(0));
    reg.advance(WINDOW).expect("advance");
    assert_eq!(
        reg.take_events(),
        vec![LifecycleEvent::Destroyed(g(1))],
        "the superseded generation is freed once its capture is released"
    );
    assert_eq!(captures.len(), 1);
}

// Task 2.4: promotion, rollback and revocation.

#[test]
fn promotion_publishes_a_revision_without_mutating_plans() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    let plan_revision = plan.revision();

    reg.prepare(g(2)).expect("prepare");
    reg.promote(&g(2)).expect("promote");
    assert!(reg.revision() > plan_revision);

    assert_eq!(plan.generation(), &g(1));
    assert_eq!(plan.revision(), plan_revision);
    assert_eq!(plan.leases().generations().count(), 1);
    assert_eq!(
        reg.leases(&g(1)),
        Some(1),
        "the plan still holds generation 1"
    );

    let next = reg.resolve_plan(&kernel_id()).expect("next plan");
    assert_eq!(next.generation(), &g(2));
    assert_eq!(next.revision(), reg.revision());
}

#[test]
fn rollback_re_promotes_inside_the_window() {
    let reg = registry();
    promoted(&reg, 2);
    reg.advance(2).expect("advance");

    assert_eq!(reg.rollback(&kernel_id()).expect("rollback"), g(1));
    assert_eq!(reg.active(&kernel_id()), Some(g(1)));
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Active));
    assert_eq!(reg.phase(&g(2)), Some(GenerationLifecycle::Draining));
    assert_eq!(
        reg.resolve_plan(&kernel_id()).expect("plan").generation(),
        &g(1)
    );

    // The generation rolled back from gets its own window, then drains.
    reg.advance(WINDOW - 1).expect("advance");
    assert_eq!(reg.phase(&g(2)), Some(GenerationLifecycle::Draining));
    reg.advance(1).expect("advance");
    assert_eq!(reg.phase(&g(2)), None);
    assert_eq!(reg.active(&kernel_id()), Some(g(1)));
    assert_eq!(reg.metrics().expect("metrics").rollbacks, 1);
}

#[test]
fn rollback_outside_the_window_fails_with_a_structured_error() {
    let reg = registry();
    promoted(&reg, 2);
    // An in-flight request keeps generation 1 loaded past its window, so the
    // rollback must be refused on the window alone, not because it is gone.
    let in_flight = reg.acquire([g(1)]).expect("acquire");
    reg.advance(WINDOW).expect("advance");

    assert_eq!(
        reg.rollback(&kernel_id()).expect_err("window closed"),
        GenerationLeaseError::RollbackWindowClosed {
            generation: g(1),
            step: WINDOW,
        }
    );
    assert_eq!(reg.active(&kernel_id()), Some(g(2)));
    assert_eq!(reg.phase(&g(1)), Some(GenerationLifecycle::Draining));
    assert!(reg.take_events().is_empty());

    drop(in_flight);
    assert_eq!(reg.phase(&g(1)), None);
    assert_eq!(reg.take_events(), vec![LifecycleEvent::Destroyed(g(1))]);
}

#[test]
fn rollback_without_leases_fails_once_the_window_has_closed() {
    let reg = registry();
    promoted(&reg, 2);
    reg.advance(WINDOW).expect("advance");

    assert_eq!(
        reg.rollback(&kernel_id()).expect_err("window closed"),
        GenerationLeaseError::RollbackWindowClosed {
            generation: g(1),
            step: WINDOW,
        }
    );
    assert_eq!(reg.active(&kernel_id()), Some(g(2)));
    assert_eq!(
        reg.phase(&g(1)),
        None,
        "generation 1 had no leases and drained"
    );
    assert_eq!(reg.take_events(), vec![LifecycleEvent::Destroyed(g(1))]);
}

#[test]
fn rollback_without_a_previous_generation_fails() {
    let reg = registry();
    promoted(&reg, 1);
    assert_eq!(
        reg.rollback(&kernel_id()).expect_err("no previous"),
        GenerationLeaseError::NoRollbackTarget(kernel_id())
    );
    assert_eq!(reg.active(&kernel_id()), Some(g(1)));
}

#[test]
fn allow_to_complete_lets_in_flight_work_finish_on_the_revoked_generation() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::AllowToComplete)
        .expect("revoke");

    assert_eq!(
        reg.resolve_plan(&kernel_id())
            .expect_err("nothing selected"),
        GenerationLeaseError::NoActiveGeneration(kernel_id())
    );
    assert_eq!(reg.active(&kernel_id()), None);
    assert_eq!(plan.leases().check_step_boundary(), Ok(()));
    assert_eq!(
        reg.phase(&g(1)),
        Some(GenerationLifecycle::Revoked(
            RevocationInFlightPolicy::AllowToComplete
        ))
    );
    assert_eq!(reg.leases(&g(1)), Some(1));
}

#[test]
fn cancel_if_safe_interrupts_in_flight_work_at_the_step_boundary() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::CancelIfSafe)
        .expect("revoke");
    assert_eq!(
        plan.leases().check_step_boundary(),
        Err(InFlightInterruption::Cancelled(g(1)))
    );
}

#[test]
fn fail_closed_fails_in_flight_work_at_the_step_boundary() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::FailClosed)
        .expect("revoke");
    assert_eq!(
        plan.leases().check_step_boundary(),
        Err(InFlightInterruption::FailedClosed(g(1)))
    );
}

#[test]
fn provider_specific_policy_is_left_to_the_provider() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::ProviderSpecific)
        .expect("revoke");
    assert_eq!(
        plan.leases().check_step_boundary(),
        Err(InFlightInterruption::ProviderDecides(g(1)))
    );
}

#[test]
fn revocation_never_frees_a_leased_generation() {
    let reg = registry();
    promoted(&reg, 1);
    let plan = reg.resolve_plan(&kernel_id()).expect("plan");
    reg.revoke(&g(1), RevocationInFlightPolicy::FailClosed)
        .expect("revoke");

    reg.advance(100).expect("advance");
    assert_eq!(reg.leases(&g(1)), Some(1));
    assert!(reg.take_events().is_empty());

    drop(plan);
    assert_eq!(reg.phase(&g(1)), None);
    assert_eq!(reg.take_events(), vec![LifecycleEvent::Destroyed(g(1))]);
}

#[test]
fn revoking_twice_is_rejected() {
    let reg = registry();
    promoted(&reg, 1);
    // The lease keeps the revoked generation present, so the second revoke
    // reaches the phase check rather than an unknown generation.
    let in_flight = reg.acquire([g(1)]).expect("acquire");
    reg.revoke(&g(1), RevocationInFlightPolicy::AllowToComplete)
        .expect("revoke");
    assert_eq!(
        reg.revoke(&g(1), RevocationInFlightPolicy::CancelIfSafe)
            .expect_err("already revoked"),
        GenerationLeaseError::AlreadyRevoked(g(1))
    );
    drop(in_flight);
}

// Task 2.5: observability counters without payload.

#[test]
fn metrics_count_leases_drains_and_lifecycle_events() {
    let reg = registry();
    promoted(&reg, 2);
    reg.prepare(g(3)).expect("prepare");
    let plan = reg
        .resolve_plan(&kernel_id())
        .expect("plan on generation 2");
    let rolled_back = reg.rollback(&kernel_id()).expect("rollback");
    assert_eq!(rolled_back, g(1));
    let in_flight = reg
        .acquire([g(1)])
        .expect("in-flight request on generation 1");
    reg.revoke(&g(1), RevocationInFlightPolicy::CancelIfSafe)
        .expect("revoke");

    let metrics = reg.metrics().expect("metrics");
    assert_eq!(
        metrics.revision, 4,
        "two promotions, a rollback and a revocation"
    );
    assert_eq!(metrics.promotions, 2);
    assert_eq!(metrics.rollbacks, 1);
    assert_eq!(metrics.revocations, 1);
    assert_eq!(metrics.destroyed, 0);
    assert_eq!(metrics.total_leases, 2);
    assert_eq!(
        metrics.generations,
        vec![
            GenerationStat {
                generation: g(1),
                phase: GenerationLifecycle::Revoked(RevocationInFlightPolicy::CancelIfSafe),
                leases: 1,
            },
            GenerationStat {
                generation: g(2),
                phase: GenerationLifecycle::Draining,
                leases: 1,
            },
            GenerationStat {
                generation: g(3),
                phase: GenerationLifecycle::Prepared,
                leases: 0,
            },
        ]
    );
    assert_eq!(metrics.draining, vec![g(1), g(2)]);

    drop(plan);
    drop(in_flight);
    reg.advance(WINDOW).expect("advance");
    let metrics = reg.metrics().expect("metrics");
    assert_eq!(metrics.total_leases, 0);
    assert_eq!(metrics.destroyed, 2);
    assert!(metrics.draining.is_empty());
    assert_eq!(
        metrics.generations,
        vec![GenerationStat {
            generation: g(3),
            phase: GenerationLifecycle::Prepared,
            leases: 0,
        }]
    );
}

#[test]
fn hundred_promote_cycles_with_in_flight_holders_leave_nothing_behind() {
    let reg = registry();
    promoted(&reg, 1);
    for generation in 2..=101 {
        let in_flight = reg.acquire([g(generation - 1)]).expect("in-flight lease");
        reg.prepare(g(generation)).expect("prepare");
        reg.promote(&g(generation)).expect("promote");
        drop(in_flight);
        reg.advance(WINDOW).expect("advance");
    }

    let metrics = reg.metrics().expect("metrics");
    assert_eq!(metrics.promotions, 101);
    assert_eq!(metrics.destroyed, 100);
    assert_eq!(metrics.total_leases, 0);
    assert_eq!(
        metrics
            .generations
            .iter()
            .map(|stat| stat.generation.clone())
            .collect::<Vec<_>>(),
        vec![g(101)]
    );
    assert_eq!(reg.take_events().len(), 100);
}

#[test]
fn a_cached_capture_is_not_replayed_after_a_policy_that_interrupts() {
    for (policy, expected) in [
        (
            RevocationInFlightPolicy::CancelIfSafe,
            InFlightInterruption::Cancelled(g(1)),
        ),
        (
            RevocationInFlightPolicy::FailClosed,
            InFlightInterruption::FailedClosed(g(1)),
        ),
        (
            RevocationInFlightPolicy::ProviderSpecific,
            InFlightInterruption::ProviderDecides(g(1)),
        ),
    ] {
        let reg = registry();
        promoted(&reg, 1);
        let mut captures = CaptureTable::new();
        let key = CaptureKey::new("decode-graph", [g(1)]);
        captures
            .replay_or_record(&reg, key.clone())
            .expect("record");

        reg.revoke(&g(1), policy).expect("revoke");

        assert_eq!(
            captures.replay_or_record(&reg, key.clone()),
            Err(GenerationLeaseError::Interrupted(expected)),
            "policy {policy:?}"
        );
        // The capture still holds its lease: the holder decides when to drop it.
        assert_eq!(reg.leases(&g(1)), Some(1));
    }
}

#[test]
fn a_cached_capture_is_still_replayed_when_the_policy_lets_work_complete() {
    let reg = registry();
    promoted(&reg, 1);
    let mut captures = CaptureTable::new();
    let key = CaptureKey::new("decode-graph", [g(1)]);
    captures
        .replay_or_record(&reg, key.clone())
        .expect("record");

    reg.revoke(&g(1), RevocationInFlightPolicy::AllowToComplete)
        .expect("revoke");

    assert_eq!(
        captures.replay_or_record(&reg, key),
        Ok(CaptureOutcome::Replayed)
    );
}

#[test]
fn rollback_to_applies_only_to_the_expected_target() {
    let reg = GenerationRegistry::new(5);
    for value in 1..=2 {
        reg.prepare(g(value)).expect("prepare");
        reg.promote(&g(value)).expect("promote");
    }
    assert_eq!(
        reg.rollback_to(&kernel_id(), &g(2))
            .expect_err("generation 2 is not the target"),
        GenerationLeaseError::RollbackTargetChanged {
            expected: PreparedKernelGeneration::new(2),
            actual: Some(PreparedKernelGeneration::new(1)),
        }
    );
    assert_eq!(reg.active(&kernel_id()), Some(g(2)));
    assert_eq!(reg.rollback_to(&kernel_id(), &g(1)), Ok(g(1)));
    assert_eq!(reg.active(&kernel_id()), Some(g(1)));
}

#[test]
fn promote_over_applies_only_over_the_expected_incumbent() {
    let reg = GenerationRegistry::new(5);
    for value in 1..=3 {
        reg.prepare(g(value)).expect("prepare");
    }
    let p = PreparedKernelGeneration::new;
    // No active generation yet: only `None` matches.
    assert_eq!(
        reg.promote_over(&g(1), Some(p(9))),
        Err(GenerationLeaseError::IncumbentChanged {
            expected: Some(p(9)),
            actual: None,
        })
    );
    reg.promote_over(&g(1), None).expect("first promotion");
    reg.promote(&g(2)).expect("another holder promotes 2");
    assert_eq!(
        reg.promote_over(&g(3), Some(p(1))),
        Err(GenerationLeaseError::IncumbentChanged {
            expected: Some(p(1)),
            actual: Some(p(2)),
        })
    );
    assert_eq!(reg.active(&kernel_id()), Some(g(2)));
    reg.promote_over(&g(3), Some(p(2)))
        .expect("matching incumbent");
    assert_eq!(reg.active(&kernel_id()), Some(g(3)));
}
