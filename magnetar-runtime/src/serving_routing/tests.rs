//! Contract tests for local cost-aware routing.

use super::*;

fn candidate(instance: &str, flop_cost: u64) -> RouteCandidate {
    RouteCandidate {
        instance: instance.to_owned(),
        compatible: true,
        context_tokens: 512,
        occupied_kv_tokens: 0,
        kv_capacity_tokens: 4096,
        flop_cost,
        flop_quota_remaining: u64::MAX,
        pressure_percent: 0,
        estimated_ttft_steps: 2,
    }
}

#[test]
fn lowest_cost_eligible_candidate_is_chosen_and_every_cost_is_recorded() {
    let mut loaded = candidate("gpu-b", 800);
    loaded.pressure_percent = 50; // 800 * 1.5 = 1200
    let candidates = [loaded, candidate("cpu-a", 1000), candidate("gpu-c", 600)];

    let decision = route(&RouteRequest::default(), &candidates).unwrap();
    assert_eq!(decision.instance, "gpu-c");
    assert_eq!(decision.cost, 600);
    let costs: Vec<(&str, Option<u64>)> = decision
        .considered
        .iter()
        .map(|entry| (entry.instance.as_str(), entry.cost))
        .collect();
    assert_eq!(
        costs,
        vec![
            ("gpu-b", Some(1200)),
            ("cpu-a", Some(1000)),
            ("gpu-c", Some(600))
        ]
    );
    assert!(
        decision
            .considered
            .iter()
            .all(|entry| entry.exclusion.is_none())
    );
}

#[test]
fn lowest_cost_candidate_conflicting_with_kv_affinity_is_excluded_not_migrated() {
    let candidates = [candidate("cheap", 100), candidate("resident", 900)];
    let request = RouteRequest {
        affinity: Some("resident".into()),
        ..RouteRequest::default()
    };

    let decision = route(&request, &candidates).unwrap();
    assert_eq!(decision.instance, "resident");
    assert_eq!(
        decision.considered[0].exclusion,
        Some(CandidateExclusion::AffinityConflict {
            affinity: "resident".into()
        })
    );
    assert_eq!(decision.considered[1].exclusion, None);
}

#[test]
fn explicitly_authorized_movement_lifts_the_affinity_exclusion() {
    let candidates = [candidate("cheap", 100), candidate("resident", 900)];
    let request = RouteRequest {
        affinity: Some("resident".into()),
        movement_authorized: true,
        ..RouteRequest::default()
    };
    let decision = route(&request, &candidates).unwrap();
    assert_eq!(decision.instance, "cheap");
}

#[test]
fn affinity_to_an_unavailable_instance_fails_instead_of_routing_elsewhere() {
    let mut resident = candidate("resident", 900);
    resident.compatible = false;
    let candidates = [candidate("cheap", 100), resident];
    let request = RouteRequest {
        affinity: Some("resident".into()),
        ..RouteRequest::default()
    };
    match route(&request, &candidates) {
        Err(RoutingError::NoEligibleCandidate { considered }) => {
            assert_eq!(
                considered[0].exclusion,
                Some(CandidateExclusion::AffinityConflict {
                    affinity: "resident".into()
                })
            );
            assert_eq!(
                considered[1].exclusion,
                Some(CandidateExclusion::Incompatible)
            );
        }
        other => panic!("expected no eligible candidate, got {other:?}"),
    }
}

#[test]
fn capacity_quota_and_ttft_objective_exclude_candidates_before_ranking() {
    let mut full = candidate("full", 10);
    full.occupied_kv_tokens = 4000; // 4000 + 512 > 4096
    let mut quota = candidate("quota", 10);
    quota.flop_quota_remaining = 5;
    let mut slow = candidate("slow", 10);
    slow.estimated_ttft_steps = 9;
    let fits = candidate("fits", 500);
    let candidates = [full, quota, slow, fits];
    let request = RouteRequest {
        ttft_objective_steps: Some(4),
        ..RouteRequest::default()
    };

    let decision = route(&request, &candidates).unwrap();
    assert_eq!(decision.instance, "fits");
    let reasons: Vec<Option<CandidateExclusion>> = decision
        .considered
        .iter()
        .map(|entry| entry.exclusion.clone())
        .collect();
    assert_eq!(
        reasons,
        vec![
            Some(CandidateExclusion::KvCapacity),
            Some(CandidateExclusion::FlopQuota),
            Some(CandidateExclusion::TtftObjective),
            None,
        ]
    );
}

#[test]
fn routing_reports_structured_errors_for_empty_duplicate_and_ineligible_sets() {
    assert_eq!(
        route(&RouteRequest::default(), &[]),
        Err(RoutingError::NoCandidates)
    );
    assert_eq!(
        route(
            &RouteRequest::default(),
            &[candidate("a", 1), candidate("a", 2)]
        ),
        Err(RoutingError::DuplicateCandidate("a".into()))
    );
    let mut only = candidate("only", 1);
    only.compatible = false;
    assert!(matches!(
        route(&RouteRequest::default(), &[only]),
        Err(RoutingError::NoEligibleCandidate { .. })
    ));
}

#[test]
fn cost_clamps_instead_of_overflowing() {
    let mut huge = candidate("huge", u64::MAX);
    huge.pressure_percent = 100;
    assert_eq!(candidate_cost(&huge), u64::MAX);
}
