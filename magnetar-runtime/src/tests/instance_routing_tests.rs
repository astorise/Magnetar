//! Contract tests for routing across live Model Instances (`instance_routing`).

use crate::AdapterSetId;
use crate::instance_routing::*;
use crate::model::{ModelArtifactId, ModelRevision};
use crate::model_instance::{
    ModelInstanceDefinition, ModelInstanceId, ModelInstanceLifecycleState, ModelInstanceManager,
    ModelInstanceReadiness,
};
use crate::serving_routing::RouteRequest;
use crate::tests::model_instance_definition;
use std::collections::BTreeMap;

/// Creates an instance from `definition` and forces it to `lifecycle` and
/// `readiness`. The fields are `pub(crate)`, so only crate tests can do this.
fn instance_in_state(
    manager: &mut ModelInstanceManager,
    definition: ModelInstanceDefinition,
    lifecycle: ModelInstanceLifecycleState,
    readiness: ModelInstanceReadiness,
) -> ModelInstanceId {
    let id = manager.create(definition).unwrap();
    let instance = manager.instance_mut(&id).unwrap();
    instance.lifecycle = lifecycle;
    instance.readiness = readiness;
    id
}

fn ready(
    manager: &mut ModelInstanceManager,
    definition: ModelInstanceDefinition,
) -> ModelInstanceId {
    instance_in_state(
        manager,
        definition,
        ModelInstanceLifecycleState::Ready,
        ModelInstanceReadiness::Ready,
    )
}

fn draining(
    manager: &mut ModelInstanceManager,
    definition: ModelInstanceDefinition,
) -> ModelInstanceId {
    instance_in_state(
        manager,
        definition,
        ModelInstanceLifecycleState::Draining,
        ModelInstanceReadiness::Draining,
    )
}

fn request_for(model: &ModelArtifactId) -> InstanceRouteRequest {
    InstanceRouteRequest {
        model: model.clone(),
        adapter_set: None,
        context_tokens: 16,
        flop_cost: 100,
        memory_bytes: 0,
        route: RouteRequest::default(),
    }
}

fn load(pressure_percent: u8) -> InstanceRouteLoad {
    InstanceRouteLoad {
        occupied_kv_tokens: 0,
        kv_capacity_tokens: 4096,
        flop_quota_remaining: u64::MAX,
        pressure_percent,
        estimated_ttft_steps: 2,
    }
}

/// A definition whose artifact differs from the default fixture only in revision.
fn other_model_definition() -> ModelInstanceDefinition {
    let mut definition = model_instance_definition();
    definition.artifact.revision = ModelRevision::new("2").unwrap();
    definition
}

fn decision_for(
    manager: &ModelInstanceManager,
    request: &InstanceRouteRequest,
    ids: &[(&ModelInstanceId, u8)],
) -> Result<InstanceRouteDecision, InstanceRoutingError> {
    let loads: BTreeMap<ModelInstanceId, InstanceRouteLoad> = ids
        .iter()
        .map(|(id, pressure)| ((*id).clone(), load(*pressure)))
        .collect();
    route_instance(manager, request, &loads)
}

/// Draining, suspended, failed and not-ready instances are never chosen, even
/// when they would be the cheapest. Each is reported as excluded.
#[test]
fn not_admitted_instances_are_never_chosen() {
    let mut manager = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    let eligible = ready(&mut manager, model_instance_definition());
    // Cheapest by pressure (0), so only the admission gate keeps it out.
    let drained = draining(&mut manager, model_instance_definition());
    let suspended = instance_in_state(
        &mut manager,
        model_instance_definition(),
        ModelInstanceLifecycleState::Suspended,
        ModelInstanceReadiness::Suspended,
    );

    let decision = decision_for(
        &manager,
        &request_for(&model),
        &[(&eligible, 100), (&drained, 0), (&suspended, 0)],
    )
    .unwrap();
    assert_eq!(decision.instance, eligible);
    for id in [&drained, &suspended] {
        assert!(
            decision.excluded.iter().any(|exclusion| matches!(
                exclusion,
                InstanceExclusion::NotAdmitted { instance, .. } if instance == id
            )),
            "{id} must be reported as not admitted"
        );
        assert!(
            !decision
                .considered
                .iter()
                .any(|c| c.instance == id.as_str())
        );
    }
}

/// An instance serving a different model artifact is refused by compatibility.
#[test]
fn wrong_model_instance_is_never_chosen() {
    let mut manager = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    let wrong = ready(&mut manager, other_model_definition());
    let right = ready(&mut manager, model_instance_definition());

    // The wrong model is cheaper, so only the compatibility check keeps it out.
    let decision = decision_for(
        &manager,
        &request_for(&model),
        &[(&wrong, 0), (&right, 100)],
    )
    .unwrap();
    assert_eq!(decision.instance, right);
    let wrong_cost = decision
        .considered
        .iter()
        .find(|c| c.instance == wrong.as_str())
        .unwrap();
    assert_eq!(
        wrong_cost.exclusion,
        Some(crate::serving_routing::CandidateExclusion::Incompatible)
    );
}

/// An instance whose active adapter set differs from the request is refused.
#[test]
fn adapter_set_mismatch_instance_is_never_chosen() {
    let mut manager = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    let mut adapted_definition = model_instance_definition();
    adapted_definition.adapter_state.active_adapter_set = Some(AdapterSetId::empty());
    let adapted = ready(&mut manager, adapted_definition);
    let plain = ready(&mut manager, model_instance_definition());

    // The adapter-less request matches `plain` only. `adapted` is cheaper.
    let decision = decision_for(
        &manager,
        &request_for(&model),
        &[(&adapted, 0), (&plain, 100)],
    )
    .unwrap();
    assert_eq!(decision.instance, plain);
}

/// An instance without quota headroom for the request's memory is excluded,
/// and an instance with headroom is still chosen.
#[test]
fn quota_exceeded_instance_is_never_chosen() {
    let mut manager = ModelInstanceManager::new();
    let mut sized = model_instance_definition();
    sized.usage.residency_bytes = 100;
    let model = sized.artifact.clone();
    manager.enable_memory_quota(10_000).unwrap();
    let full = ready(&mut manager, sized.clone());
    let roomy = ready(&mut manager, sized);
    manager.reserve_model_quota(&roomy, 50).unwrap();
    assert_eq!(
        manager.memory_quota().unwrap().charged_of(&full).unwrap(),
        100
    );

    // `full` has no headroom and is cheaper. The request needs 40 bytes.
    let mut request = request_for(&model);
    request.memory_bytes = 40;
    let decision = decision_for(&manager, &request, &[(&full, 0), (&roomy, 100)]).unwrap();
    assert_eq!(decision.instance, roomy);
    assert!(decision.excluded.iter().any(|exclusion| matches!(
        exclusion,
        InstanceExclusion::QuotaExceeded { instance, remaining: 0, .. } if instance == &full
    )));

    // Needing more than any instance has is a refusal.
    request.memory_bytes = 51;
    assert!(matches!(
        decision_for(&manager, &request, &[(&full, 0), (&roomy, 100)]),
        Err(InstanceRoutingError::NoEligibleInstance { .. })
    ));
}

/// With session affinity and no movement authorization, the affinity instance
/// wins even when it is the most expensive. If the affinity instance is not
/// admitted, routing refuses rather than moving the session.
#[test]
fn affinity_wins_before_cost() {
    let mut manager = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    let cheap = ready(&mut manager, model_instance_definition());
    let affine = ready(&mut manager, model_instance_definition());

    let mut request = request_for(&model);
    request.route = RouteRequest {
        affinity: Some(affine.as_str().to_owned()),
        movement_authorized: false,
        ttft_objective_steps: None,
    };
    let decision = decision_for(&manager, &request, &[(&cheap, 0), (&affine, 100)]).unwrap();
    assert_eq!(decision.instance, affine);

    // Movement authorized: cost decides again.
    request.route.movement_authorized = true;
    let decision = decision_for(&manager, &request, &[(&cheap, 0), (&affine, 100)]).unwrap();
    assert_eq!(decision.instance, cheap);

    // Affinity instance not admitted: refused, not moved to the cheap one.
    let mut manager = ModelInstanceManager::new();
    let cheap = ready(&mut manager, model_instance_definition());
    let affine = draining(&mut manager, model_instance_definition());
    request.route.movement_authorized = false;
    request.route.affinity = Some(affine.as_str().to_owned());
    assert!(matches!(
        decision_for(&manager, &request, &[(&cheap, 0), (&affine, 0)]),
        Err(InstanceRoutingError::NoEligibleInstance { .. })
    ));
}

/// Equal-cost eligible instances resolve to the smallest instance id, and the
/// result does not depend on the order the caller lists them in.
#[test]
fn equal_cost_ties_break_by_instance_id() {
    let mut manager = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    let first = ready(&mut manager, model_instance_definition());
    let second = ready(&mut manager, model_instance_definition());
    let third = ready(&mut manager, model_instance_definition());
    let smallest = [&first, &second, &third]
        .into_iter()
        .min_by(|a, b| a.as_str().cmp(b.as_str()))
        .unwrap()
        .clone();

    let forward = decision_for(
        &manager,
        &request_for(&model),
        &[(&first, 0), (&second, 0), (&third, 0)],
    )
    .unwrap();
    let reverse = decision_for(
        &manager,
        &request_for(&model),
        &[(&third, 0), (&second, 0), (&first, 0)],
    )
    .unwrap();
    assert_eq!(forward.instance, smallest);
    assert_eq!(forward, reverse);
}

/// When nothing is eligible, routing refuses and lists why each instance was
/// excluded. An empty manager is a separate refusal.
#[test]
fn no_eligible_instance_is_refused_with_reasons() {
    let empty = ModelInstanceManager::new();
    let model = model_instance_definition().artifact;
    assert_eq!(
        route_instance(&empty, &request_for(&model), &BTreeMap::new()),
        Err(InstanceRoutingError::NoInstances)
    );

    // A draining instance is refused by the admission gate.
    let mut manager = ModelInstanceManager::new();
    let drained = draining(&mut manager, model_instance_definition());
    match decision_for(&manager, &request_for(&model), &[(&drained, 0)]) {
        Err(InstanceRoutingError::NoEligibleInstance {
            excluded,
            considered,
        }) => {
            assert!(considered.is_empty());
            assert!(excluded.iter().any(|exclusion| matches!(
                exclusion,
                InstanceExclusion::NotAdmitted { instance, .. } if instance == &drained
            )));
        }
        other => panic!("expected a refusal, got {other:?}"),
    }

    // A ready instance with no load snapshot is refused as well.
    let mut manager = ModelInstanceManager::new();
    let ready_id = ready(&mut manager, model_instance_definition());
    match decision_for(&manager, &request_for(&model), &[]) {
        Err(InstanceRoutingError::NoEligibleInstance { excluded, .. }) => {
            assert!(excluded.iter().any(|exclusion| matches!(
                exclusion,
                InstanceExclusion::NoLoadSnapshot { instance } if instance == &ready_id
            )));
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
