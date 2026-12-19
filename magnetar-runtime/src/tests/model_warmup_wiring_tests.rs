//! Warmup tracking wired into `ModelInstanceManager`
//! (`multiplex-models-and-lora-adapters`, F08, task 3.1).
//!
//! Real code under test: the manager's create, warmup, serving gate, unload,
//! reload and invalidation paths, and the tracker they drive. The warmup
//! itself is the existing instance warmup with the default readiness checks,
//! so no real model is loaded. Latency is the difference of two readings of
//! an injected [`ManualWarmupClock`]; nothing here measures wall-clock time.

use super::*;
use crate::tests::model_instance_definition;

fn tracked_manager() -> (ModelInstanceManager, ManualWarmupClock) {
    let clock = ManualWarmupClock::new(1_000);
    let mut manager = ModelInstanceManager::new();
    manager.enable_warmup_tracking(clock.clone()).unwrap();
    (manager, clock)
}

fn metadata_plan() -> ModelInstanceWarmupPlan {
    ModelInstanceWarmupPlan::for_policy(ModelInstanceWarmupPolicy::ValidateMetadataOnly)
}

fn warm(
    manager: &mut ModelInstanceManager,
    id: &ModelInstanceId,
) -> Result<(), ModelInstanceError> {
    manager.warmup(
        id,
        &metadata_plan(),
        &ModelInstanceReadinessChecks::default(),
    )
}

fn state_kind(manager: &ModelInstanceManager, id: &ModelInstanceId) -> &'static str {
    manager
        .warmup_tracker()
        .and_then(|tracker| tracker.state(id).ok())
        .map_or("untracked", |state| state.kind())
}

#[test]
fn warmup_tracking_is_off_by_default_and_refuses_enabling_after_an_instance_exists() {
    let mut manager = ModelInstanceManager::new();
    assert!(manager.warmup_tracker().is_none());
    assert_eq!(
        manager.serving_identity(&ModelInstanceId::runtime_issued(1)),
        Err(ModelWarmupError::TrackingDisabled)
    );

    manager.create(model_instance_definition()).unwrap();
    assert_eq!(
        manager.enable_warmup_tracking(ManualWarmupClock::new(0)),
        Err(ModelWarmupError::InstancesPresent { count: 1 })
    );
    assert!(manager.warmup_tracker().is_none());

    let mut fresh = ModelInstanceManager::new();
    fresh
        .enable_warmup_tracking(ManualWarmupClock::new(0))
        .unwrap();
    assert_eq!(
        fresh.enable_warmup_tracking(ManualWarmupClock::new(0)),
        Err(ModelWarmupError::TrackingAlreadyEnabled)
    );
}

#[test]
fn lifecycle_runs_through_the_manager_create_warm_serve_unload() {
    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    assert_eq!(state_kind(&manager, &id), "cold");
    assert!(
        manager.generation_reference(&id).is_err(),
        "a created but unwarmed model is not served"
    );

    warm(&mut manager, &id).unwrap();
    assert_eq!(state_kind(&manager, &id), "ready");
    assert!(manager.generation_reference(&id).is_ok());
    let identity = manager.serving_identity(&id).unwrap();
    assert_eq!(identity.model(), &id);
    assert!(manager.warmup_tracker().unwrap().is_current(&identity));

    // A second warmup of a model that is already serving is the instance's own
    // refusal, and it leaves the tracker and the identity untouched.
    assert!(warm(&mut manager, &id).is_err());
    assert_eq!(state_kind(&manager, &id), "ready");
    assert!(manager.warmup_tracker().unwrap().is_current(&identity));

    manager
        .unload(&id, ModelInstanceUnloadPolicy::DrainActiveUse)
        .unwrap();
    assert_eq!(state_kind(&manager, &id), "untracked");
    assert!(
        !manager.warmup_tracker().unwrap().is_current(&identity),
        "unload retires the model's generation"
    );
}

#[test]
fn a_failed_warmup_is_recorded_and_the_model_is_not_served() {
    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    let checks = ModelInstanceReadinessChecks {
        provider_ready: false,
        ..ModelInstanceReadinessChecks::default()
    };
    assert!(manager.warmup(&id, &metadata_plan(), &checks).is_err());
    assert_eq!(state_kind(&manager, &id), "failed");
    assert!(manager.generation_reference(&id).is_err());
    assert_eq!(
        manager.serving_identity(&id),
        Err(ModelWarmupError::NotReady {
            model: id.clone(),
            state: "not-serving",
        })
    );
}

#[test]
fn disabled_policy_under_tracking_is_not_served_when_the_instance_is_not_ready() {
    // The untracked manager reports Ok for this plan while the instance is
    // still Loading. With tracking on, the same call must not count as Ready.
    let mut plain = ModelInstanceManager::new();
    let plain_id = plain.create(model_instance_definition()).unwrap();
    let disabled = ModelInstanceWarmupPlan::for_policy(ModelInstanceWarmupPolicy::Disabled);
    let checks = ModelInstanceReadinessChecks::default();
    assert_eq!(plain.warmup(&plain_id, &disabled, &checks), Ok(()));

    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    assert_eq!(
        manager.warmup(&id, &disabled, &checks),
        Err(ModelInstanceError::ModelInstanceNotReady)
    );
    assert_eq!(state_kind(&manager, &id), "failed");
    assert!(manager.generation_reference(&id).is_err());
}

#[test]
fn a_stale_attempt_after_an_invalidation_cannot_ready_the_model() {
    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    let stale = manager.warmup_tracker_mut().unwrap().begin(&id).unwrap();

    manager
        .invalidate_instance(&id, ModelInstanceError::ModelInstanceInvalid)
        .unwrap();
    assert_eq!(state_kind(&manager, &id), "cold");
    let tracker = manager.warmup_tracker_mut().unwrap();
    assert!(
        tracker.complete(&id, stale).is_err(),
        "Cold refuses completion"
    );

    let fresh = tracker.begin(&id).unwrap();
    assert!(
        tracker.complete(&id, stale).is_err(),
        "the attempt from before the invalidation is stale while a new one runs"
    );
    assert_eq!(tracker.state(&id).unwrap().kind(), "warming");
    tracker.complete(&id, fresh).unwrap();
    assert_eq!(tracker.state(&id).unwrap().kind(), "ready");
}

#[test]
fn a_stale_attempt_after_reload_cannot_ready_the_replacement() {
    let (mut manager, _clock) = tracked_manager();
    let definition = model_instance_definition();
    let old = manager.create(definition.clone()).unwrap();
    // A warmup attempt is in flight on the old model when it is reloaded.
    let stale = manager.warmup_tracker_mut().unwrap().begin(&old).unwrap();
    let old_identity = manager
        .warmup_tracker()
        .unwrap()
        .identity(&old, "sha256:x", "kernel")
        .unwrap();
    // Reload unloads, which needs a Ready instance (as the quota tests set up).
    manager.instance_mut(&old).unwrap().lifecycle = ModelInstanceLifecycleState::Ready;
    let replacement = manager
        .reload(
            &old,
            ModelInstanceReloadRequest {
                replacement: definition.clone(),
                migrate_sessions: false,
                allow_active_semantic_mutation: false,
            },
        )
        .unwrap();
    assert_ne!(replacement, old);

    let tracker = manager.warmup_tracker_mut().unwrap();
    assert_eq!(
        tracker.complete(&old, stale),
        Err(ModelWarmupError::UnknownModel(old.clone())),
        "the reloaded model no longer has a record"
    );
    assert!(
        !tracker.is_current(&old_identity),
        "reload retires the old identity"
    );

    // The replacement starts Cold. Its own attempt is the first one issued
    // after the reload, so the pre-reload token must differ from it.
    let own = tracker.begin(&replacement).unwrap();
    assert!(
        tracker.complete(&replacement, stale).is_err(),
        "a token issued before the reload never readies the replacement"
    );
    assert_eq!(tracker.state(&replacement).unwrap().kind(), "warming");
    tracker.complete(&replacement, own).unwrap();
    assert_eq!(tracker.state(&replacement).unwrap().kind(), "ready");
}

#[test]
fn two_models_from_one_artifact_never_share_a_cache_scope() {
    let (mut manager, _clock) = tracked_manager();
    let definition = model_instance_definition();
    let first = manager.create(definition.clone()).unwrap();
    let second = manager.create(definition.clone()).unwrap();
    warm(&mut manager, &first).unwrap();
    warm(&mut manager, &second).unwrap();

    let first_identity = manager.serving_identity(&first).unwrap();
    let second_identity = manager.serving_identity(&second).unwrap();
    assert_ne!(first_identity.cache_scope(), second_identity.cache_scope());
    assert!(first_identity.cache_scope().contains(first.as_str()));
    assert!(second_identity.cache_scope().contains(second.as_str()));

    // Invalidating one model stales only its own identity.
    manager
        .invalidate_instance(&first, ModelInstanceError::ModelInstanceInvalid)
        .unwrap();
    let tracker = manager.warmup_tracker().unwrap();
    assert!(!tracker.is_current(&first_identity));
    assert!(tracker.is_current(&second_identity));
    assert!(manager.serving_identity(&first).is_err());
    assert_eq!(manager.serving_identity(&second).unwrap(), second_identity);
}

#[test]
fn a_tracked_mark_ready_is_a_warmup_attempt_that_serves_and_a_plain_one_does_not_track() {
    // Reaching Ready (as a materialization commit does) is served by the
    // untracked manager without a tracked identity. With tracking on the same
    // transition is a warmup attempt, so the model is served with an identity.
    let mut plain = ModelInstanceManager::new();
    let plain_id = plain.create(model_instance_definition()).unwrap();
    plain.mark_ready(&plain_id).unwrap();
    assert!(plain.generation_reference(&plain_id).is_ok());
    assert!(plain.serving_identity(&plain_id).is_err());

    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    manager.mark_ready(&id).unwrap();
    assert_eq!(state_kind(&manager, &id), "ready");
    assert!(manager.generation_reference(&id).is_ok());
    let identity = manager.serving_identity(&id).unwrap();
    assert!(!identity.cache_scope().is_empty());
    // Marking a serving model again keeps its identity.
    manager.mark_ready(&id).unwrap();
    assert_eq!(manager.serving_identity(&id).unwrap(), identity);
    // A serving model is not warmed in place: the instance refuses Ready ->
    // Ready and the model keeps serving under its identity.
    assert_eq!(
        warm(&mut manager, &id),
        Err(ModelInstanceError::InvalidLifecycleTransition {
            from: ModelInstanceLifecycleState::Ready,
            to: ModelInstanceLifecycleState::Ready,
        })
    );
    assert_eq!(state_kind(&manager, &id), "ready");
    assert!(manager.generation_reference(&id).is_ok());
    // Only a reload (invalidation) stales the identity from before it.
    manager
        .invalidate_instance(&id, ModelInstanceError::ModelInstanceInvalid)
        .unwrap();
    assert!(!manager.warmup_tracker().unwrap().is_current(&identity));
    assert!(manager.generation_reference(&id).is_err());
}

#[test]
fn warmup_outcome_matches_the_untracked_manager_except_for_the_tracker() {
    let good = ModelInstanceReadinessChecks::default();
    let bad = ModelInstanceReadinessChecks {
        provider_ready: false,
        ..ModelInstanceReadinessChecks::default()
    };
    for checks in [good, bad] {
        let mut plain = ModelInstanceManager::new();
        let plain_id = plain.create(model_instance_definition()).unwrap();
        let plain_result = plain.warmup(&plain_id, &metadata_plan(), &checks);
        let plain_lifecycle = plain.instance(&plain_id).unwrap().lifecycle();

        let (mut manager, _clock) = tracked_manager();
        let id = manager.create(model_instance_definition()).unwrap();
        let tracked_result = manager.warmup(&id, &metadata_plan(), &checks);
        let tracked_lifecycle = manager.instance(&id).unwrap().lifecycle();

        assert_eq!(plain_result, tracked_result);
        assert_eq!(plain_lifecycle, tracked_lifecycle);
        assert!(plain.warmup_tracker().is_none());
        assert_eq!(
            plain.generation_reference(&plain_id).is_ok(),
            manager.generation_reference(&id).is_ok(),
            "the serving decision agrees when both paths succeed or both fail"
        );
    }
}

#[test]
fn rewarming_after_a_suspension_advances_the_generation() {
    let (mut manager, _clock) = tracked_manager();
    let mut definition = model_instance_definition();
    definition.policy.suspension_allowed = true;
    let id = manager.create(definition).unwrap();
    warm(&mut manager, &id).unwrap();
    let before = manager.serving_identity(&id).unwrap();

    // Suspension refuses serving. Resume and the next warmup re-validate the
    // model, so identities issued before the suspension are stale.
    manager
        .instance_mut(&id)
        .unwrap()
        .suspend(ModelInstanceSuspensionReason::MemoryPressure)
        .unwrap();
    assert!(manager.generation_reference(&id).is_err());
    assert!(manager.serving_identity(&id).is_err());
    manager.instance_mut(&id).unwrap().resume().unwrap();
    warm(&mut manager, &id).unwrap();

    let after = manager.serving_identity(&id).unwrap();
    assert_ne!(before.cache_scope(), after.cache_scope());
    assert!(!manager.warmup_tracker().unwrap().is_current(&before));
    assert!(manager.warmup_tracker().unwrap().is_current(&after));
}

#[test]
fn an_in_place_semantic_mutation_retires_earlier_serving_identities_but_keeps_the_model_ready() {
    let (mut manager, _clock) = tracked_manager();
    let id = manager.create(model_instance_definition()).unwrap();
    warm(&mut manager, &id).unwrap();
    let before = manager.serving_identity(&id).unwrap();

    manager
        .invalidate_for_mutation(&id, ModelInstanceMutationKind::AdapterMerge)
        .unwrap();
    let after_mutation = manager.serving_identity(&id).unwrap();
    assert_eq!(state_kind(&manager, &id), "ready");
    assert!(!manager.warmup_tracker().unwrap().is_current(&before));
    assert!(
        manager
            .warmup_tracker()
            .unwrap()
            .is_current(&after_mutation)
    );
    assert_ne!(before.cache_scope(), after_mutation.cache_scope());

    manager
        .activate_adapters(&id, AdapterSetId::empty(), "session:opaque", true)
        .unwrap();
    let after_adapters = manager.serving_identity(&id).unwrap();
    assert!(
        !manager
            .warmup_tracker()
            .unwrap()
            .is_current(&after_mutation)
    );
    assert_ne!(after_mutation.cache_scope(), after_adapters.cache_scope());
    assert_eq!(state_kind(&manager, &id), "ready");
}
