//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;

fn model(name: &str) -> ModelInstanceId {
    ModelInstanceId::new(name).unwrap()
}

fn tracker() -> (ModelWarmupTracker<ManualWarmupClock>, ManualWarmupClock) {
    let clock = ManualWarmupClock::new(1_000);
    (ModelWarmupTracker::new(clock.clone()), clock)
}

#[test]
fn warmup_walks_cold_warming_ready_and_measures_clock_difference() {
    let (mut tracker, clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    assert_eq!(tracker.state(&qwen), Ok(&ModelWarmupState::Cold));
    assert_eq!(
        tracker.require_ready(&qwen),
        Err(ModelWarmupError::NotReady {
            model: qwen.clone(),
            state: "cold",
        })
    );

    let attempt_qwen = tracker.begin(&qwen).unwrap();
    clock.advance(250);
    assert_eq!(
        tracker.require_ready(&qwen),
        Err(ModelWarmupError::NotReady {
            model: qwen.clone(),
            state: "warming",
        }),
        "a model still warming must not serve"
    );

    // Simulated: the clock is advanced by the test, not by a real load.
    let warmup_millis = tracker.complete(&qwen, attempt_qwen).unwrap();
    assert_eq!(warmup_millis, 250);
    assert_eq!(
        tracker.state(&qwen),
        Ok(&ModelWarmupState::Ready {
            warmed_at_millis: 1_250,
            warmup_millis: 250,
        })
    );
    assert_eq!(tracker.require_ready(&qwen), Ok(()));
}

#[test]
fn transitions_out_of_order_are_refused_and_change_nothing() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let attempt_qwen = WarmupAttempt::default();

    assert_eq!(
        tracker.complete(&qwen, attempt_qwen),
        Err(ModelWarmupError::InvalidTransition {
            model: qwen.clone(),
            from: "cold",
            action: "complete warmup",
        })
    );
    assert_eq!(
        tracker.fail(&qwen, attempt_qwen, "no provider"),
        Err(ModelWarmupError::InvalidTransition {
            model: qwen.clone(),
            from: "cold",
            action: "fail warmup",
        })
    );
    assert_eq!(tracker.state(&qwen), Ok(&ModelWarmupState::Cold));

    let attempt_qwen = tracker.begin(&qwen).unwrap();
    assert!(matches!(
        tracker.begin(&qwen),
        Err(ModelWarmupError::InvalidTransition {
            from: "warming",
            ..
        })
    ));
    tracker.complete(&qwen, attempt_qwen).unwrap();
    assert!(matches!(
        tracker.begin(&qwen),
        Err(ModelWarmupError::InvalidTransition { from: "ready", .. })
    ));
}

#[test]
fn failed_warmup_is_not_ready_and_can_be_retried() {
    let (mut tracker, clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let attempt_qwen = tracker.begin(&qwen).unwrap();
    clock.advance(40);
    tracker
        .fail(&qwen, attempt_qwen, "kernel blob rejected")
        .unwrap();

    assert_eq!(
        tracker.state(&qwen),
        Ok(&ModelWarmupState::Failed {
            reason: "kernel blob rejected".into(),
            failed_at_millis: 1_040,
        })
    );
    assert_eq!(
        tracker.require_ready(&qwen),
        Err(ModelWarmupError::NotReady {
            model: qwen.clone(),
            state: "failed",
        })
    );

    let attempt_qwen = tracker.begin(&qwen).unwrap();
    tracker.complete(&qwen, attempt_qwen).unwrap();
    assert_eq!(tracker.require_ready(&qwen), Ok(()));
}

#[test]
fn warmup_state_is_per_model_and_one_model_never_changes_another() {
    let (mut tracker, clock) = tracker();
    let a = model("model-a");
    let b = model("model-b");
    tracker.register(&a).unwrap();
    tracker.register(&b).unwrap();
    let attempt_a = tracker.begin(&a).unwrap();
    clock.advance(10);
    tracker.complete(&a, attempt_a).unwrap();

    let attempt_b = tracker.begin(&b).unwrap();
    tracker.fail(&b, attempt_b, "out of memory").unwrap();
    assert_eq!(tracker.require_ready(&a), Ok(()));
    assert_eq!(tracker.state(&b).map(ModelWarmupState::kind), Ok("failed"));

    tracker.invalidate(&b).unwrap();
    assert_eq!(
        tracker.require_ready(&a),
        Ok(()),
        "b's reload leaves a ready"
    );
}

#[test]
fn reload_during_warmup_refuses_the_stale_completion() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let attempt_qwen = tracker.begin(&qwen).unwrap();
    let generation = tracker.invalidate(&qwen).unwrap();

    assert_eq!(generation, 1);
    assert!(matches!(
        tracker.complete(&qwen, attempt_qwen),
        Err(ModelWarmupError::InvalidTransition { from: "cold", .. })
    ));
    assert!(tracker.require_ready(&qwen).is_err());
}

#[test]
fn unknown_and_duplicate_models_are_refused() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    assert_eq!(
        tracker.begin(&qwen),
        Err(ModelWarmupError::UnknownModel(qwen.clone()))
    );
    assert_eq!(
        tracker.require_ready(&qwen),
        Err(ModelWarmupError::UnknownModel(qwen.clone()))
    );
    tracker.register(&qwen).unwrap();
    assert_eq!(
        tracker.register(&qwen),
        Err(ModelWarmupError::AlreadyRegistered(qwen.clone()))
    );
    tracker.unregister(&qwen).unwrap();
    assert_eq!(
        tracker.unregister(&qwen),
        Err(ModelWarmupError::UnknownModel(qwen))
    );
}

#[test]
fn two_models_with_the_same_artifact_and_kernel_never_share_a_cache_scope() {
    let (mut tracker, _clock) = tracker();
    let a = model("instance-a");
    let b = model("instance-b");
    tracker.register(&a).unwrap();
    tracker.register(&b).unwrap();

    let id_a = tracker
        .identity(&a, "sha256:aa", "reference-cpu-f32")
        .unwrap();
    let id_b = tracker
        .identity(&b, "sha256:aa", "reference-cpu-f32")
        .unwrap();
    assert_ne!(id_a, id_b);
    assert_ne!(id_a.cache_scope(), id_b.cache_scope());
}

#[test]
fn kernel_profile_and_artifact_each_change_the_cache_scope() {
    let a = model("instance-a");
    let base = ModelBoundIdentity::new(a.clone(), 0, "sha256:aa", "reference-cpu-f32").unwrap();
    let other_kernel =
        ModelBoundIdentity::new(a.clone(), 0, "sha256:aa", "reference-cpu-bf16").unwrap();
    let other_artifact = ModelBoundIdentity::new(a, 0, "sha256:bb", "reference-cpu-f32").unwrap();
    assert_ne!(base.cache_scope(), other_kernel.cache_scope());
    assert_ne!(base.cache_scope(), other_artifact.cache_scope());
}

#[test]
fn length_prefixes_keep_distinct_field_sets_apart() {
    let a = model("instance-a");
    let left = ModelBoundIdentity::new(a.clone(), 0, "ab", "c").unwrap();
    let right = ModelBoundIdentity::new(a, 0, "a", "bc").unwrap();
    assert_ne!(left.cache_scope(), right.cache_scope());
}

#[test]
fn reload_makes_identities_from_the_previous_generation_stale() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let before = tracker
        .identity(&qwen, "sha256:aa", "reference-cpu-f32")
        .unwrap();
    assert!(tracker.is_current(&before));

    tracker.invalidate(&qwen).unwrap();
    let after = tracker
        .identity(&qwen, "sha256:aa", "reference-cpu-f32")
        .unwrap();
    assert!(!tracker.is_current(&before));
    assert!(tracker.is_current(&after));
    assert_ne!(before.cache_scope(), after.cache_scope());
}

#[test]
fn identity_refuses_empty_artifact_or_kernel_fields() {
    let a = model("instance-a");
    assert_eq!(
        ModelBoundIdentity::new(a.clone(), 0, "", "reference-cpu-f32"),
        Err(ModelWarmupError::EmptyIdentityField("artifact_digest"))
    );
    assert_eq!(
        ModelBoundIdentity::new(a, 0, "sha256:aa", ""),
        Err(ModelWarmupError::EmptyIdentityField("kernel_profile"))
    );
}

#[test]
fn a_stale_attempt_cannot_complete_or_fail_the_replacement_warmup() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let old = tracker.begin(&qwen).unwrap();
    tracker.invalidate(&qwen).unwrap();
    let new = tracker.begin(&qwen).unwrap();

    assert!(matches!(
        tracker.complete(&qwen, old),
        Err(ModelWarmupError::InvalidTransition {
            from: "warming",
            ..
        })
    ));
    assert!(matches!(
        tracker.fail(&qwen, old, "late failure"),
        Err(ModelWarmupError::InvalidTransition {
            from: "warming",
            ..
        })
    ));
    assert!(tracker.require_ready(&qwen).is_err());
    assert!(matches!(
        tracker.state(&qwen),
        Ok(ModelWarmupState::Warming { .. })
    ));
    tracker.complete(&qwen, new).unwrap();
    assert!(tracker.require_ready(&qwen).is_ok());
}

#[test]
fn re_registering_a_model_never_repeats_an_earlier_generation() {
    let (mut tracker, _clock) = tracker();
    let qwen = model("qwen");
    tracker.register(&qwen).unwrap();
    let before = tracker.identity(&qwen, "digest", "profile").unwrap();
    tracker.unregister(&qwen).unwrap();
    tracker.register(&qwen).unwrap();
    let after = tracker.identity(&qwen, "digest", "profile").unwrap();

    assert!(!tracker.is_current(&before));
    assert!(tracker.is_current(&after));
    assert_ne!(before.cache_scope(), after.cache_scope());
}
