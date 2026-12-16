//! Unit and contract tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use super::*;

const VALID: LeaseSnapshot = LeaseSnapshot {
    kv: LeaseState::Valid { generation: 1 },
    weights: LeaseState::Valid { generation: 1 },
};

fn registry(budget: u64, max_padding_permille: u32) -> ReplayRegistry {
    ReplayRegistry::new(ReplayPolicy::new(budget, max_padding_permille).expect("policy"))
}

fn class(id: &str, rows: u32, tokens_per_row: u32, capture_bytes: u64) -> BatchClass {
    BatchClass::new(id, rows, tokens_per_row, capture_bytes).expect("class")
}

fn shape(row_tokens: &[u32]) -> BatchShape {
    BatchShape::new(row_tokens.to_vec()).expect("shape")
}

#[test]
fn admitted_but_unbound_class_is_not_replayed() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b4", 4, 1, 256)).expect("admit");
    assert_eq!(
        registry.select(&shape(&[1, 1]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::ClassNotBound
        }
    );
}

#[test]
fn fitting_bound_class_replays_with_padding_and_useful_work_accounted() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b4", 4, 1, 256)).expect("admit");
    registry.bind("b4", VALID).expect("bind");

    let decision = registry.select(&shape(&[1, 1, 1]), VALID);
    assert_eq!(
        decision,
        ReplayDecision::Replay {
            class_id: "b4".into(),
            useful_tokens: 3,
            padded_tokens: 1,
        }
    );
    let stats = registry.stats();
    assert_eq!(stats.replays, 1);
    assert_eq!(stats.useful_tokens, 3);
    assert_eq!(stats.padded_tokens, 1);
    assert_eq!(stats.padding_permille(), 250);
    assert_eq!(registry.reserved_capture_bytes(), 256);
}

#[test]
fn smallest_fitting_bound_class_is_chosen() {
    let mut registry = registry(4096, 1000);
    registry.admit(class("large", 16, 1, 1024)).expect("admit");
    registry.admit(class("small", 4, 1, 256)).expect("admit");
    registry.bind("large", VALID).expect("bind");
    registry.bind("small", VALID).expect("bind");

    match registry.select(&shape(&[1, 1]), VALID) {
        ReplayDecision::Replay { class_id, .. } => assert_eq!(class_id, "small"),
        other => panic!("expected replay, got {other:?}"),
    }
}

#[test]
fn batch_larger_than_every_class_falls_back_uncaptured() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b4", 4, 4, 256)).expect("admit");
    registry.bind("b4", VALID).expect("bind");

    assert_eq!(
        registry.select(&shape(&[1, 1, 1, 1, 1]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::NoFittingClass
        }
    );
    assert_eq!(
        registry.select(&shape(&[5]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::NoFittingClass
        }
    );
    assert_eq!(registry.stats().uncaptured, 2);
    assert_eq!(registry.stats().replays, 0);
}

#[test]
fn padding_beyond_policy_bound_is_not_replayed() {
    // 1 useful token in a 4-token class is 750 permille padding.
    let mut registry = registry(1024, 500);
    registry.admit(class("b4", 4, 1, 256)).expect("admit");
    registry.bind("b4", VALID).expect("bind");

    assert_eq!(
        registry.select(&shape(&[1]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::PaddingBudgetExceeded
        }
    );
    // A full batch is within the bound.
    assert!(matches!(
        registry.select(&shape(&[1, 1, 1, 1]), VALID),
        ReplayDecision::Replay {
            padded_tokens: 0,
            ..
        }
    ));
}

#[test]
fn lost_lease_invalidates_class_and_no_stale_binding_is_reused() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b2", 2, 1, 128)).expect("admit");
    registry.bind("b2", VALID).expect("bind");

    let lost_kv = LeaseSnapshot {
        kv: LeaseState::Lost,
        weights: LeaseState::Valid { generation: 1 },
    };
    assert_eq!(
        registry.select(&shape(&[1]), lost_kv),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::ClassInvalidated(InvalidationReason::LeaseLost)
        }
    );
    assert_eq!(registry.stats().invalidations, 1);

    // Leases come back with the original generations: the invalidated binding
    // must still not be reused.
    assert_eq!(
        registry.select(&shape(&[1]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::ClassInvalidated(InvalidationReason::LeaseLost)
        }
    );
    assert_eq!(
        registry.stats().invalidations,
        1,
        "invalidation counted once"
    );

    // Explicit re-bind to the current generations makes it selectable again.
    registry.bind("b2", VALID).expect("rebind");
    assert!(matches!(
        registry.select(&shape(&[1]), VALID),
        ReplayDecision::Replay { .. }
    ));
}

#[test]
fn changed_lease_generation_invalidates_class() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b2", 2, 1, 128)).expect("admit");
    registry.bind("b2", VALID).expect("bind");

    let regenerated = LeaseSnapshot {
        kv: LeaseState::Valid { generation: 2 },
        weights: LeaseState::Valid { generation: 1 },
    };
    assert_eq!(
        registry.select(&shape(&[1]), regenerated),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::ClassInvalidated(InvalidationReason::LeaseGenerationChanged)
        }
    );
}

#[test]
fn explicit_shape_change_invalidation_is_not_reused() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b2", 2, 1, 128)).expect("admit");
    registry.bind("b2", VALID).expect("bind");
    registry
        .invalidate("b2", InvalidationReason::ShapeChanged)
        .expect("invalidate");
    assert_eq!(
        registry.select(&shape(&[1]), VALID),
        ReplayDecision::Uncaptured {
            reason: UncapturedReason::ClassInvalidated(InvalidationReason::ShapeChanged)
        }
    );
}

#[test]
fn bind_requires_both_leases_valid() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("b2", 2, 1, 128)).expect("admit");
    let weights_lost = LeaseSnapshot {
        kv: LeaseState::Valid { generation: 1 },
        weights: LeaseState::Lost,
    };
    assert_eq!(
        registry.bind("b2", weights_lost),
        Err(ReplayError::LeasesNotValid)
    );
}

#[test]
fn capture_memory_is_bounded_by_budget() {
    let mut registry = registry(300, 1000);
    registry.admit(class("a", 2, 1, 200)).expect("admit");
    assert_eq!(
        registry.admit(class("b", 4, 1, 200)),
        Err(ReplayError::CaptureBudgetExceeded {
            required: 200,
            remaining: 100,
        })
    );
    assert_eq!(registry.reserved_capture_bytes(), 200);

    registry.retire("a").expect("retire");
    assert_eq!(registry.reserved_capture_bytes(), 0);
    registry
        .admit(class("b", 4, 1, 200))
        .expect("admit after retire");
}

#[test]
fn duplicate_and_unknown_classes_are_rejected() {
    let mut registry = registry(1024, 1000);
    registry.admit(class("a", 2, 1, 8)).expect("admit");
    assert_eq!(
        registry.admit(class("a", 2, 1, 8)),
        Err(ReplayError::Duplicate("a".into()))
    );
    assert_eq!(
        registry.bind("missing", VALID),
        Err(ReplayError::UnknownClass("missing".into()))
    );
    assert_eq!(
        registry.retire("missing"),
        Err(ReplayError::UnknownClass("missing".into()))
    );
}

#[test]
fn invalid_construction_is_rejected() {
    assert!(BatchClass::new("", 1, 1, 0).is_err());
    assert!(BatchClass::new("x", 0, 1, 0).is_err());
    assert!(BatchClass::new("x", 1, 0, 0).is_err());
    assert!(ReplayPolicy::new(1, 1001).is_err());
    assert_eq!(BatchShape::new(Vec::new()), Err(ReplayError::EmptyShape));
}

#[test]
fn stats_padding_is_zero_without_replays() {
    assert_eq!(ReplayStats::default().padding_permille(), 0);
}
