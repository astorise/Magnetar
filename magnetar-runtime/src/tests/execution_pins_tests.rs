//! Unit tests for `execution_pins` (task 4.1, C09).
//!
//! Kept in its own file so coverage tooling classifies it as test source
//! rather than Runtime implementation source.

use std::cell::Cell;
use std::collections::BTreeMap;

use crate::Provider;
use crate::ReferenceCpuProvider;
use crate::device::DeviceId;
use crate::execution_pins::{
    ExecutionPinError, ExecutionPinEvent, ExecutionPinEventKind, ExecutionPins, Optimization,
    OptimizationPath, PinScope, StepPhase, select_path_under, validate_disabled_optimizations,
};
use crate::kernel::KernelId;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_generation_leases::{
    GenerationLeaseError, GenerationLifecycle, GenerationRef, GenerationRegistry,
};
use crate::kernel_measured_selection::OptimizationAxis;
use crate::kernel_registry::{KernelRegistry, RevocationInFlightPolicy};
use crate::model::ModelName;

/// Rollback window, in steps of the injected counter.
const WINDOW: u64 = 3;

fn matmul_kernel() -> KernelId {
    ReferenceCpuProvider::new()
        .kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .expect("reference matmul advertisement")
        .id
}

/// A Kernel Registry holding every reference CPU advertisement.
fn kernel_registry() -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    for advertisement in ReferenceCpuProvider::new().kernel_advertisements() {
        registry
            .register_provider_advertisement(advertisement)
            .expect("register reference advertisement");
    }
    registry
}

/// A kernel identity no advertisement carries.
fn unregistered_kernel() -> KernelId {
    let mut kernel = matmul_kernel();
    kernel.name = "unregistered-matmul".to_owned();
    kernel
}

fn g(generation: u64) -> GenerationRef {
    GenerationRef::new(matmul_kernel(), PreparedKernelGeneration::new(generation))
}

fn scope() -> PinScope {
    PinScope::new(
        ModelName::new("tiny-model").expect("model name"),
        DeviceId::new("cpu:0"),
    )
}

fn other_scope() -> PinScope {
    PinScope::new(
        ModelName::new("other-model").expect("model name"),
        DeviceId::new("cpu:0"),
    )
}

fn generations() -> GenerationRegistry {
    GenerationRegistry::new(WINDOW)
}

/// Prepares and promotes generation `generation` of the matmul kernel.
fn promote_generation(registry: &GenerationRegistry, generation: u64) {
    registry.prepare(g(generation)).expect("prepare");
    registry.promote(&g(generation)).expect("promote");
}

/// Prepares and promotes generations `1..=count` in order.
fn promoted(registry: &GenerationRegistry, count: u64) {
    for generation in 1..=count {
        promote_generation(registry, generation);
    }
}

fn pin_error(result: Result<(), ExecutionPinError>) -> ExecutionPinError {
    result.expect_err("pin must be refused")
}

// Pin validation: fails closed against both registries.

#[test]
fn pin_of_active_generation_is_recorded_and_logged() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();

    pins.pin(&gens, &kernels, scope(), g(1), "qualified profile")
        .expect("pin");

    assert_eq!(pins.pinned(&scope(), &matmul_kernel()), Some(&g(1)));
    assert_eq!(pins.events().len(), 1);
    assert_eq!(
        pins.events()[0].kind,
        ExecutionPinEventKind::Pinned {
            scope: scope(),
            generation: g(1),
            reason: "qualified profile".to_owned(),
        }
    );
}

#[test]
fn pin_requires_a_diagnostic_reason() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();

    let error = pin_error(pins.pin(&gens, &kernels, scope(), g(1), "   "));

    assert_eq!(error, ExecutionPinError::EmptyReason);
    assert_eq!(pins.pinned(&scope(), &matmul_kernel()), None);
    assert_eq!(
        pins.events()[0].kind,
        ExecutionPinEventKind::Refused {
            action: "pin",
            error: ExecutionPinError::EmptyReason,
        }
    );
}

#[test]
fn pin_rejects_kernel_unknown_to_the_kernel_registry() {
    let gens = generations();
    let kernels = kernel_registry();
    let unknown = unregistered_kernel();
    let generation = GenerationRef::new(unknown.clone(), PreparedKernelGeneration::new(1));
    gens.prepare(generation.clone()).expect("prepare");
    gens.promote(&generation).expect("promote");
    let mut pins = ExecutionPins::new();

    let error = pin_error(pins.pin(&gens, &kernels, scope(), generation, "reason"));

    assert_eq!(error, ExecutionPinError::UnknownKernel(unknown));
    assert!(
        pins.events()
            .iter()
            .all(|event| matches!(event.kind, ExecutionPinEventKind::Refused { .. }))
    );
}

#[test]
fn pin_rejects_kernel_revoked_in_the_kernel_registry() {
    let gens = generations();
    let mut kernels = kernel_registry();
    promoted(&gens, 1);
    kernels.revoke_kernel(&matmul_kernel(), "trust withdrawn");
    let mut pins = ExecutionPins::new();

    let error = pin_error(pins.pin(&gens, &kernels, scope(), g(1), "reason"));

    assert_eq!(error, ExecutionPinError::RevokedKernel(matmul_kernel()));
}

#[test]
fn pin_rejects_unknown_generation() {
    let gens = generations();
    let kernels = kernel_registry();
    let mut pins = ExecutionPins::new();

    let error = pin_error(pins.pin(&gens, &kernels, scope(), g(9), "reason"));

    assert_eq!(error, ExecutionPinError::UnknownGeneration(g(9)));
}

#[test]
fn pin_rejects_revoked_generation() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    // A held lease keeps the revoked generation present, so its phase is visible.
    let _held = gens.acquire([g(1)]).expect("acquire");
    gens.revoke(&g(1), RevocationInFlightPolicy::FailClosed)
        .expect("revoke");
    let mut pins = ExecutionPins::new();

    let error = pin_error(pins.pin(&gens, &kernels, scope(), g(1), "reason"));

    assert_eq!(error, ExecutionPinError::RevokedGeneration(g(1)));
}

#[test]
fn pin_rejects_prepared_and_superseded_generations() {
    let gens = generations();
    let kernels = kernel_registry();
    let mut pins = ExecutionPins::new();
    gens.prepare(g(1)).expect("prepare");

    let prepared = pin_error(pins.pin(&gens, &kernels, scope(), g(1), "reason"));
    assert_eq!(
        prepared,
        ExecutionPinError::NotActive {
            generation: g(1),
            phase: GenerationLifecycle::Prepared,
        }
    );

    gens.promote(&g(1)).expect("promote");
    promote_generation(&gens, 2);
    let superseded = pin_error(pins.pin(&gens, &kernels, scope(), g(1), "reason"));
    assert_eq!(
        superseded,
        ExecutionPinError::NotActive {
            generation: g(1),
            phase: GenerationLifecycle::Draining,
        }
    );
}

// Resolution: a pin keeps its generation and never falls back to the active one.

#[test]
fn resolve_pinned_keeps_pinned_generation_after_promotion() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");
    promote_generation(&gens, 2);

    let lease = pins
        .resolve_pinned(&gens, &kernels, &scope(), &matmul_kernel())
        .expect("resolve")
        .expect("pinned lease");

    assert_eq!(lease.generation(), &g(1));
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
    assert_eq!(gens.leases(&g(1)), Some(1));
    drop(lease);
    assert_eq!(gens.leases(&g(1)), Some(0));
}

#[test]
fn resolve_pinned_without_pin_defers_to_normal_resolution() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let pins = ExecutionPins::new();

    let resolved = pins
        .resolve_pinned(&gens, &kernels, &scope(), &matmul_kernel())
        .expect("resolve");

    assert!(resolved.is_none());
}

#[test]
fn resolve_pinned_fails_closed_when_pinned_generation_is_revoked() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");
    let _held = gens.acquire([g(1)]).expect("acquire");
    promote_generation(&gens, 2);
    gens.revoke(&g(1), RevocationInFlightPolicy::FailClosed)
        .expect("revoke");

    let error = pins
        .resolve_pinned(&gens, &kernels, &scope(), &matmul_kernel())
        .expect_err("revoked pin must fail closed");

    // No silent fallback to the active generation, which is g2.
    assert_eq!(error, ExecutionPinError::RevokedGeneration(g(1)));
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
}

#[test]
fn resolve_pinned_fails_closed_when_kernel_is_revoked() {
    let gens = generations();
    let mut kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");
    kernels.revoke_kernel(&matmul_kernel(), "trust withdrawn");

    let error = pins
        .resolve_pinned(&gens, &kernels, &scope(), &matmul_kernel())
        .expect_err("revoked kernel must fail closed");

    assert_eq!(error, ExecutionPinError::RevokedKernel(matmul_kernel()));
}

#[test]
fn resolve_pinned_fails_closed_when_pinned_generation_is_destroyed() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");
    promote_generation(&gens, 2);
    gens.advance(WINDOW).expect("advance");
    assert_eq!(
        gens.phase(&g(1)),
        None,
        "superseded generation is destroyed"
    );

    let error = pins
        .resolve_pinned(&gens, &kernels, &scope(), &matmul_kernel())
        .expect_err("destroyed pin must fail closed");

    assert_eq!(error, ExecutionPinError::UnknownGeneration(g(1)));
}

#[test]
fn pin_is_scoped_to_its_model_and_device() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");

    let other = pins
        .resolve_pinned(&gens, &kernels, &other_scope(), &matmul_kernel())
        .expect("resolve");

    assert!(other.is_none());
    assert_eq!(pins.pinned(&other_scope(), &matmul_kernel()), None);
}

#[test]
fn unpin_removes_the_pin_and_refuses_a_second_unpin() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");

    let empty = pins
        .unpin(&gens, &scope(), &matmul_kernel(), "")
        .expect_err("empty reason");
    assert_eq!(empty, ExecutionPinError::EmptyReason);

    pins.unpin(&gens, &scope(), &matmul_kernel(), "qualification done")
        .expect("unpin");
    assert_eq!(pins.pinned(&scope(), &matmul_kernel()), None);

    let again = pins
        .unpin(&gens, &scope(), &matmul_kernel(), "again")
        .expect_err("not pinned");
    assert_eq!(
        again,
        ExecutionPinError::NotPinned {
            scope: Box::new(scope()),
            kernel: matmul_kernel(),
        }
    );
}

// Targeted disables: a disabled optimization takes the reference path.

#[test]
fn disabled_optimization_takes_reference_path_with_reason() {
    let gens = generations();
    let mut pins = ExecutionPins::new();

    pins.disable(
        &gens,
        Optimization::Fusion,
        "numeric drift under investigation",
    )
    .expect("disable");

    assert_eq!(
        pins.select_path(Optimization::Fusion),
        OptimizationPath::Reference
    );
    assert_eq!(
        pins.disabled_reason(Optimization::Fusion),
        Some("numeric drift under investigation")
    );
    assert_eq!(
        pins.select_path(Optimization::OptimizedAttention),
        OptimizationPath::Optimized
    );
}

#[test]
fn disable_requires_reason_and_enable_restores_optimized_path() {
    let gens = generations();
    let mut pins = ExecutionPins::new();

    let refused = pins
        .disable(&gens, Optimization::OptimizedAttention, "  ")
        .expect_err("empty reason");
    assert_eq!(refused, ExecutionPinError::EmptyReason);
    assert!(pins.optimization_enabled(Optimization::OptimizedAttention));

    pins.disable(&gens, Optimization::OptimizedAttention, "suspect kernel")
        .expect("disable");
    pins.enable(&gens, Optimization::OptimizedAttention)
        .expect("enable");

    assert_eq!(
        pins.select_path(Optimization::OptimizedAttention),
        OptimizationPath::Optimized
    );
    assert_eq!(pins.disabled_reason(Optimization::OptimizedAttention), None);
}

#[test]
fn optimization_names_round_trip_and_unknown_name_fails_closed() {
    for optimization in Optimization::ALL {
        assert_eq!(Optimization::parse(optimization.name()), Ok(optimization));
    }
    assert_eq!(
        Optimization::parse("optimized_attention"),
        Ok(Optimization::OptimizedAttention)
    );
    assert_eq!(
        Optimization::parse("adaptive_retuning"),
        Ok(Optimization::Axis(OptimizationAxis::AdaptiveRetuning))
    );
    assert_eq!(
        Optimization::parse("bogus-fusion"),
        Err(ExecutionPinError::UnknownOptimization(
            "bogus-fusion".to_owned()
        ))
    );
}

#[test]
fn adaptive_retuning_is_off_for_pinned_scope_and_when_disabled() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    assert!(pins.adaptive_retuning_allowed(&scope()));

    pins.pin(&gens, &kernels, scope(), g(1), "reason")
        .expect("pin");
    assert!(!pins.adaptive_retuning_allowed(&scope()));
    assert!(pins.adaptive_retuning_allowed(&other_scope()));

    pins.disable(
        &gens,
        Optimization::Axis(OptimizationAxis::AdaptiveRetuning),
        "reproducibility",
    )
    .expect("disable");
    assert!(!pins.adaptive_retuning_allowed(&other_scope()));
}

// Rollback: applied only at a safe boundary, only after revalidation.

#[test]
fn rollback_is_refused_inside_a_step_and_applies_at_a_boundary() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "latency regression")
        .expect("request");

    let mid = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::InStep, |_| Ok(()))
        .expect_err("mid-step rollback must be refused");
    assert_eq!(mid, ExecutionPinError::NotAtSafeBoundary);
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
    assert_eq!(
        pins.pending_rollback(&matmul_kernel()),
        Some("latency regression")
    );

    let restored = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect("rollback at boundary");
    assert_eq!(restored, g(1));
    assert_eq!(gens.active(&matmul_kernel()), Some(g(1)));
    assert_eq!(pins.pending_rollback(&matmul_kernel()), None);
}

#[test]
fn rollback_revalidates_the_target_and_changes_nothing_on_refusal() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    let seen = Cell::new(None);

    let refused = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |target| {
            seen.set(Some(target.clone()));
            Err("trust revoked".to_owned())
        })
        .expect_err("revalidation refusal");

    assert_eq!(seen.take(), Some(g(1)));
    assert_eq!(
        refused,
        ExecutionPinError::RollbackRevalidationRefused {
            generation: g(1),
            reason: "trust revoked".to_owned(),
        }
    );
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
    assert_eq!(pins.pending_rollback(&matmul_kernel()), Some("regression"));
}

#[test]
fn rollback_logs_the_applied_generations() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");

    pins.apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect("rollback");

    let last = pins.events().last().expect("event");
    assert_eq!(
        last.kind,
        ExecutionPinEventKind::RollbackApplied {
            kernel: matmul_kernel(),
            from: Some(g(2)),
            to: g(1),
        }
    );
}

#[test]
fn rollback_without_request_or_target_changes_nothing() {
    let gens = generations();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();

    let no_request = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect_err("no request");
    assert_eq!(
        no_request,
        ExecutionPinError::NoRollbackRequest(matmul_kernel())
    );

    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    let no_target = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect_err("no superseded generation");
    assert_eq!(
        no_target,
        ExecutionPinError::NoRollbackTarget(matmul_kernel())
    );
    assert_eq!(gens.active(&matmul_kernel()), Some(g(1)));
}

#[test]
fn rollback_after_the_window_closes_fails_closed() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    gens.advance(WINDOW).expect("advance");

    let error = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect_err("window closed");

    assert_eq!(
        error,
        ExecutionPinError::Generations(GenerationLeaseError::RollbackWindowClosed {
            generation: g(1),
            step: WINDOW,
        })
    );
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
}

#[test]
fn rollback_never_restores_a_revoked_generation() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    gens.revoke(&g(1), RevocationInFlightPolicy::FailClosed)
        .expect("revoke");

    let error = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect_err("revoked target");

    assert_eq!(error, ExecutionPinError::NoRollbackTarget(matmul_kernel()));
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
}

#[test]
fn cancelled_rollback_is_not_applied() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();

    let none = pins
        .cancel_rollback(&gens, &matmul_kernel(), "nothing to cancel")
        .expect_err("no request");
    assert_eq!(none, ExecutionPinError::NoRollbackRequest(matmul_kernel()));

    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    pins.cancel_rollback(&gens, &matmul_kernel(), "false alarm")
        .expect("cancel");

    let error = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
        .expect_err("cancelled");
    assert_eq!(error, ExecutionPinError::NoRollbackRequest(matmul_kernel()));
    assert_eq!(gens.active(&matmul_kernel()), Some(g(2)));
}

// Event log: ordered, injected counters, reproducible.

#[test]
fn event_log_is_ordered_and_reproducible_across_identical_runs() {
    fn run() -> Vec<ExecutionPinEvent> {
        let gens = generations();
        let kernels = kernel_registry();
        promoted(&gens, 2);
        let mut pins = ExecutionPins::new();
        pins.pin(&gens, &kernels, scope(), g(2), "first")
            .expect("pin");
        gens.advance(2).expect("advance");
        pins.disable(&gens, Optimization::Fusion, "drift")
            .expect("disable");
        pins.request_rollback(&gens, &matmul_kernel(), "regressed")
            .expect("request");
        let _ = pins.apply_rollback(&gens, &matmul_kernel(), StepPhase::InStep, |_| Ok(()));
        pins.apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |_| Ok(()))
            .expect("rollback");
        pins.events().to_vec()
    }

    let first = run();
    let second = run();

    assert_eq!(first, second);
    let sequences: Vec<u64> = first.iter().map(|event| event.sequence).collect();
    assert_eq!(sequences, vec![0, 1, 2, 3, 4]);
    let steps: Vec<u64> = first.iter().map(|event| event.step).collect();
    assert_eq!(steps, vec![0, 2, 2, 2, 2]);
    assert!(matches!(
        first[3].kind,
        ExecutionPinEventKind::Refused {
            action: "apply_rollback",
            error: ExecutionPinError::NotAtSafeBoundary,
        }
    ));
    assert!(matches!(
        first[4].kind,
        ExecutionPinEventKind::RollbackApplied { .. }
    ));
}

#[test]
fn lifecycle_state_is_unchanged_by_refused_pins() {
    let gens = generations();
    let kernels = kernel_registry();
    promoted(&gens, 1);
    let mut pins = ExecutionPins::new();
    let before = gens.metrics().expect("metrics");

    let _ = pin_error(pins.pin(&gens, &kernels, scope(), g(7), "reason"));

    assert_eq!(gens.metrics().expect("metrics"), before);
    assert_eq!(pins.pinned(&scope(), &matmul_kernel()), None);
    assert_eq!(gens.phase(&g(1)), Some(GenerationLifecycle::Active));
}

#[test]
fn rollback_refuses_when_the_target_changes_during_revalidation() {
    let gens = generations();
    promoted(&gens, 2);
    let mut pins = ExecutionPins::new();
    pins.request_rollback(&gens, &matmul_kernel(), "regression")
        .expect("request");
    let other_holder = gens.clone();

    // Generation 1 passes revalidation, but another holder of the shared
    // registry promotes generation 3 meanwhile, so the rollback target is now
    // generation 2, which was never revalidated.
    let refused = pins
        .apply_rollback(&gens, &matmul_kernel(), StepPhase::Boundary, |target| {
            assert_eq!(target, &g(1));
            promote_generation(&other_holder, 3);
            Ok(())
        })
        .expect_err("the target changed");

    assert_eq!(
        refused,
        ExecutionPinError::Generations(GenerationLeaseError::RollbackTargetChanged {
            expected: PreparedKernelGeneration::new(1),
            actual: Some(PreparedKernelGeneration::new(2)),
        })
    );
    assert_eq!(gens.active(&matmul_kernel()), Some(g(3)));
    assert_eq!(pins.pending_rollback(&matmul_kernel()), Some("regression"));
}

// Policy-read disables: the same rule, read from a declared disable map
// (`TuningPolicy::disabled_optimizations`, task 4.1).

#[test]
fn default_policy_leaves_the_existing_path_selection_unchanged() {
    let disabled = BTreeMap::new();
    let pins = ExecutionPins::new();
    for optimization in Optimization::ALL {
        assert_eq!(
            select_path_under(optimization, &disabled),
            (pins.select_path(optimization), None),
            "{} takes the path it took before the policy existed",
            optimization.name()
        );
    }
}

#[test]
fn policy_disable_takes_the_reference_path_with_its_reason() {
    let disabled = BTreeMap::from([("fusion".to_owned(), "numeric drift".to_owned())]);
    assert_eq!(
        select_path_under(Optimization::Fusion, &disabled),
        (OptimizationPath::Reference, Some("numeric drift"))
    );
    assert_eq!(
        select_path_under(Optimization::OptimizedAttention, &disabled),
        (OptimizationPath::Optimized, None)
    );
}

#[test]
fn policy_validation_refuses_unknown_names_and_empty_reasons() {
    assert_eq!(
        validate_disabled_optimizations(&BTreeMap::from([(
            "fusian".to_owned(),
            "reason".to_owned()
        )])),
        Err(ExecutionPinError::UnknownOptimization("fusian".to_owned()))
    );
    assert_eq!(
        validate_disabled_optimizations(&BTreeMap::from([("fusion".to_owned(), "  ".to_owned())])),
        Err(ExecutionPinError::EmptyReason)
    );
    assert_eq!(
        validate_disabled_optimizations(&BTreeMap::from([(
            "fusion".to_owned(),
            "reason".to_owned()
        )])),
        Ok(())
    );
}
