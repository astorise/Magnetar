//! Unit tests for `crate::tuning_campaign`.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use crate::binding::ProviderBinding;
use crate::capability::CapabilityVersion;
use crate::kernel::{KernelId, KernelImplementationFamily, KernelOperatorVersionRange};
use crate::kernel_artifact::{
    CompiledKernelArtifactId, KernelArtifactTrust, PreparedKernelGeneration,
};
use crate::kernel_autotuning::KernelAutotuningCandidate;
use crate::kernel_generation_leases::{
    GenerationLeaseError, GenerationLifecycle, GenerationRef, GenerationRegistry,
};
use crate::operator::{OperatorFamily, OperatorId};
use crate::tuning_campaign::*;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardSet, HardwareTarget, ObservationWindows, PromotionPolicy,
    TargetPromotionController, TuningPromotionError,
};

/// Rollback window of the registry, in steps. Not used by these tests.
const WINDOW: u64 = 3;

fn kernel_id() -> KernelId {
    KernelId::new(
        ProviderBinding::new("campaign-provider"),
        "matmul-campaign",
        CapabilityVersion::new(1, 0, 0),
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        KernelOperatorVersionRange::exact(1),
        KernelImplementationFamily::TestFixture,
    )
}

fn prepared(value: u64) -> PreparedKernelGeneration {
    PreparedKernelGeneration::new(value)
}

fn g(value: u64) -> GenerationRef {
    GenerationRef::new(kernel_id(), prepared(value))
}

fn target() -> HardwareTarget {
    HardwareTarget::new(
        "cuda",
        DeviceTarget::Accelerator {
            architecture: "sm_86".to_owned(),
        },
        12,
    )
    .expect("target")
}

fn windows() -> ObservationWindows {
    ObservationWindows::new(10, 20).expect("windows")
}

fn controller_pinned_at(pinned: u64) -> TargetPromotionController {
    TargetPromotionController::new(
        target(),
        prepared(pinned),
        PromotionPolicy::default(),
        windows(),
    )
}

fn controller() -> TargetPromotionController {
    controller_pinned_at(1)
}

/// A qualified assessment: trusted, covered, feasible, ready, compatible.
fn qualified() -> KernelAutotuningCandidate {
    KernelAutotuningCandidate {
        compiled_artifact: CompiledKernelArtifactId::from_digest("campaign-artifact"),
        operator_semantics: OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        artifact_trust: KernelArtifactTrust::Trusted,
        quarantined: false,
        specialization: None,
        qualification_covered: true,
        memory_feasible: true,
        provider_ready: true,
        device_compatible: true,
    }
}

fn candidate(value: u64) -> CampaignCandidate {
    CampaignCandidate::new(prepared(value), qualified())
}

fn budget() -> CampaignBudget {
    CampaignBudget::new(10, 100, 1 << 40, 100).expect("budget")
}

/// Hysteresis of one round, no cool-down, one canary window, no operator.
fn config() -> CampaignConfig {
    CampaignConfig::new(1, 0, 1, false).expect("config")
}

/// Registry with generation 1 active and every `candidates` prepared.
fn registry_with(candidates: &[u64]) -> GenerationRegistry {
    let registry = GenerationRegistry::new(WINDOW);
    registry.prepare(g(1)).expect("prepare incumbent");
    registry.promote(&g(1)).expect("promote incumbent");
    for &value in candidates {
        registry.prepare(g(value)).expect("prepare candidate");
    }
    registry
}

fn campaign_with(
    registry: &GenerationRegistry,
    controller: TargetPromotionController,
    candidates: Vec<CampaignCandidate>,
    budget: CampaignBudget,
    config: CampaignConfig,
) -> Result<TuningCampaign, TuningCampaignError> {
    TuningCampaign::new(
        registry,
        kernel_id(),
        controller,
        candidates,
        budget,
        config,
    )
}

/// A campaign over `candidates` on a registry prepared for them.
fn setup(
    candidates: &[u64],
    budget: CampaignBudget,
    config: CampaignConfig,
) -> (GenerationRegistry, TuningCampaign) {
    let registry = registry_with(candidates);
    let list = candidates.iter().map(|&value| candidate(value)).collect();
    let campaign = campaign_with(&registry, controller(), list, budget, config).expect("campaign");
    (registry, campaign)
}

/// Evidence for `candidate` against `incumbent`. A gain of 150 with a lower
/// bound of 50 auto-promotes; 60 with 10 is a manual offer; 40 is below the band.
fn evidence(id: &str, candidate: u64, incumbent: u64, gain: i32, lower: i32) -> AbEvidence {
    AbEvidence {
        evidence_id: id.to_owned(),
        target: target(),
        workload_id: "qwen-128-token".to_owned(),
        candidate: prepared(candidate),
        incumbent: prepared(incumbent),
        interleaved: true,
        candidate_runs: 10,
        incumbent_runs: 10,
        gain_permille: gain,
        gain_lower_bound_permille: lower,
        quality_canary_passed: true,
        guards: GuardSet::default(),
        candidate_peak_memory_bytes: 1 << 30,
        candidate_p95_latency_us: 100,
        free_device_memory_bytes: 10 << 30,
    }
}

fn auto(id: &str, candidate: u64, incumbent: u64) -> AbEvidence {
    evidence(id, candidate, incumbent, 150, 50)
}

fn steady(value: u64) -> CanarySample {
    CanarySample {
        candidate_p95_us: value,
        incumbent_p95_us: value,
    }
}

// ---------------------------------------------------------------------
// Construction: qualification, registry agreement, budgets and config
// ---------------------------------------------------------------------

#[test]
fn rejects_an_empty_candidate_list() {
    let registry = registry_with(&[]);
    let result = campaign_with(&registry, controller(), Vec::new(), budget(), config());
    assert_eq!(result.unwrap_err(), TuningCampaignError::EmptyCandidateList);
}

#[test]
fn rejects_every_unqualified_candidate_flag() {
    // One mutation per guard of `KernelAutotuningCandidate::is_eligible`.
    let mutations: [fn(&mut KernelAutotuningCandidate); 6] = [
        |a| a.artifact_trust = KernelArtifactTrust::Untrusted,
        |a| a.quarantined = true,
        |a| a.qualification_covered = false,
        |a| a.memory_feasible = false,
        |a| a.provider_ready = false,
        |a| a.device_compatible = false,
    ];
    for mutate in mutations {
        let registry = registry_with(&[2]);
        let mut assessment = qualified();
        mutate(&mut assessment);
        let list = vec![CampaignCandidate::new(prepared(2), assessment)];
        let result = campaign_with(&registry, controller(), list, budget(), config());
        assert_eq!(
            result.unwrap_err(),
            TuningCampaignError::UnqualifiedCandidate {
                generation: prepared(2)
            },
            "an unqualified candidate must be refused"
        );
    }
}

#[test]
fn rejects_a_candidate_that_is_not_prepared() {
    let registry = registry_with(&[]);
    let result = campaign_with(
        &registry,
        controller(),
        vec![candidate(2)],
        budget(),
        config(),
    );
    assert_eq!(
        result.unwrap_err(),
        TuningCampaignError::UnpreparedCandidate {
            generation: prepared(2)
        }
    );
}

#[test]
fn rejects_a_duplicate_candidate() {
    let registry = registry_with(&[2]);
    let result = campaign_with(
        &registry,
        controller(),
        vec![candidate(2), candidate(2)],
        budget(),
        config(),
    );
    assert_eq!(
        result.unwrap_err(),
        TuningCampaignError::DuplicateCandidate {
            generation: prepared(2)
        }
    );
}

#[test]
fn rejects_more_candidates_than_the_evaluation_budget() {
    let registry = registry_with(&[2, 3]);
    let tight = CampaignBudget::new(1, 100, 1 << 40, 100).expect("budget");
    let result = campaign_with(
        &registry,
        controller(),
        vec![candidate(2), candidate(3)],
        tight,
        config(),
    );
    assert_eq!(
        result.unwrap_err(),
        TuningCampaignError::TooManyCandidates { count: 2, max: 1 }
    );
}

#[test]
fn rejects_a_registry_that_disagrees_with_the_controller() {
    // The registry serves generation 1; the controller is pinned at 3.
    let registry = registry_with(&[2]);
    let result = campaign_with(
        &registry,
        controller_pinned_at(3),
        vec![candidate(2)],
        budget(),
        config(),
    );
    assert!(matches!(
        result.unwrap_err(),
        TuningCampaignError::RegistryMismatch { .. }
    ));
}

#[test]
fn rejects_every_zero_budget() {
    assert_eq!(
        CampaignBudget::new(0, 1, 1, 1).unwrap_err(),
        TuningCampaignError::InvalidBudget {
            field: "candidate evaluations"
        }
    );
    assert_eq!(
        CampaignBudget::new(1, 0, 1, 1).unwrap_err(),
        TuningCampaignError::InvalidBudget {
            field: "compute ticks"
        }
    );
    assert_eq!(
        CampaignBudget::new(1, 1, 0, 1).unwrap_err(),
        TuningCampaignError::InvalidBudget {
            field: "memory bytes"
        }
    );
    assert_eq!(
        CampaignBudget::new(1, 1, 1, 0).unwrap_err(),
        TuningCampaignError::InvalidBudget {
            field: "wall ticks"
        }
    );
}

#[test]
fn rejects_zero_hysteresis_and_zero_canary_windows() {
    assert!(matches!(
        CampaignConfig::new(0, 0, 1, false),
        Err(TuningCampaignError::InvalidConfig { .. })
    ));
    assert!(matches!(
        CampaignConfig::new(1, 0, 0, false),
        Err(TuningCampaignError::InvalidConfig { .. })
    ));
    // A zero cool-down is allowed.
    assert!(CampaignConfig::new(1, 0, 1, false).is_ok());
}

// ---------------------------------------------------------------------
// Positive path: qualified improvement promotes after canary checks
// ---------------------------------------------------------------------

#[test]
fn promotes_through_the_registry_after_hysteresis_and_canary() {
    let config = CampaignConfig::new(2, 0, 2, false).expect("config");
    let (registry, mut campaign) = setup(&[2], budget(), config);

    let phase = campaign
        .submit_evidence(auto("ev-1", 2, 1))
        .expect("round 1");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 0,
            qualifying: 1
        }
    );
    let phase = campaign
        .submit_evidence(auto("ev-2", 2, 1))
        .expect("round 2");
    assert_eq!(
        phase,
        CampaignPhase::Canary {
            index: 0,
            passed_windows: 0
        }
    );
    campaign
        .observe_canary(&registry, steady(100))
        .expect("window 1");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("window 2");

    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(campaign.controller().active(), prepared(2));
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));
    assert_eq!(campaign.usage().candidate_evaluations, 2);
}

#[test]
fn nothing_is_promoted_before_the_canary_completes() {
    let config = CampaignConfig::new(1, 0, 2, false).expect("config");
    let (registry, mut campaign) = setup(&[2], budget(), config);
    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    campaign
        .observe_canary(&registry, steady(100))
        .expect("window 1");

    assert_eq!(campaign.controller().active(), prepared(1));
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn in_flight_plan_keeps_its_original_generation_across_promotion() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    let in_flight = registry
        .resolve_plan(&kernel_id())
        .expect("plan before promotion");
    assert_eq!(in_flight.generation(), &g(1));

    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    campaign
        .observe_canary(&registry, steady(100))
        .expect("canary");

    assert_eq!(registry.active(&kernel_id()), Some(g(2)));
    assert_eq!(
        in_flight.generation(),
        &g(1),
        "the plan keeps its generation"
    );
    assert_eq!(
        registry.leases(&g(1)),
        Some(1),
        "the plan still holds its lease"
    );
    assert_eq!(registry.phase(&g(1)), Some(GenerationLifecycle::Draining));
    let fresh = registry
        .resolve_plan(&kernel_id())
        .expect("plan after promotion");
    assert_eq!(fresh.generation(), &g(2));
}

#[test]
fn consecutive_promotions_each_use_the_new_incumbent() {
    let (registry, mut campaign) = setup(&[2, 3], budget(), config());
    campaign
        .submit_evidence(auto("ev-a", 2, 1))
        .expect("round 2");
    campaign
        .observe_canary(&registry, steady(100))
        .expect("canary 2");
    assert_eq!(
        campaign.phase(),
        CampaignPhase::Evaluating {
            index: 1,
            qualifying: 0
        }
    );
    campaign
        .submit_evidence(auto("ev-b", 3, 2))
        .expect("round 3");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("canary 3");

    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(registry.active(&kernel_id()), Some(g(3)));
    assert_eq!(campaign.controller().decisions().len(), 2);
}

#[test]
fn manual_offer_waits_for_an_operator() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    campaign
        .submit_evidence(evidence("ev-1", 2, 1, 60, 10))
        .expect("round");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("canary");

    assert_eq!(
        phase,
        CampaignPhase::AwaitingOperator {
            generation: prepared(2)
        }
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn manual_offer_promotes_once_an_operator_approves() {
    let approved = CampaignConfig::new(1, 0, 1, true).expect("config");
    let (registry, mut campaign) = setup(&[2], budget(), approved);
    campaign
        .submit_evidence(evidence("ev-1", 2, 1, 60, 10))
        .expect("round");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("canary");

    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));
}

#[test]
fn gain_below_the_manual_offer_is_not_promoted() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    let phase = campaign
        .submit_evidence(evidence("ev-1", 2, 1, 40, 10))
        .expect("round");

    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

// ---------------------------------------------------------------------
// Hysteresis and cool-down
// ---------------------------------------------------------------------

#[test]
fn hysteresis_streak_is_consecutive_and_does_not_carry_over() {
    let config = CampaignConfig::new(2, 0, 1, false).expect("config");
    let (registry, mut campaign) = setup(&[2, 3], budget(), config);

    campaign
        .submit_evidence(auto("ev-a1", 2, 1))
        .expect("qualifying");
    let mut failing = auto("ev-a2", 2, 1);
    failing.quality_canary_passed = false;
    let phase = campaign.submit_evidence(failing).expect("failing");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 1,
            qualifying: 0
        },
        "a failing round drops the candidate and resets the streak"
    );

    // One qualifying round for candidate 3 is not two in a row.
    let phase = campaign
        .submit_evidence(auto("ev-b1", 3, 1))
        .expect("round 3");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 1,
            qualifying: 1
        }
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn cooldown_defers_canary_windows_until_the_gate_tick() {
    let config = CampaignConfig::new(1, 5, 1, false).expect("config");
    let (registry, mut campaign) = setup(&[2, 3], budget(), config);
    campaign
        .submit_evidence(auto("ev-a", 2, 1))
        .expect("round 2");
    campaign
        .observe_canary(&registry, steady(100))
        .expect("promote 2");
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));

    campaign
        .submit_evidence(auto("ev-b", 3, 2))
        .expect("round 3");
    assert_eq!(campaign.cooldown_gate_tick().expect("gate"), Some(5));

    // Inside the cool-down the window is not counted, so nothing promotes.
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("early window");
    assert_eq!(
        phase,
        CampaignPhase::Canary {
            index: 1,
            passed_windows: 0
        }
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));

    campaign.advance(4).expect("advance 4");
    campaign
        .observe_canary(&registry, steady(100))
        .expect("still cooling");
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));

    campaign.advance(1).expect("advance 1");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("after cool-down");
    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(registry.active(&kernel_id()), Some(g(3)));
}

// ---------------------------------------------------------------------
// Canary: tail latency against the incumbent
// ---------------------------------------------------------------------

#[test]
fn canary_regression_beyond_tolerance_stops_without_promotion() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    let phase = campaign
        .observe_canary(
            &registry,
            CanarySample {
                candidate_p95_us: 1021,
                incumbent_p95_us: 1000,
            },
        )
        .expect("canary");

    assert_eq!(
        phase,
        CampaignPhase::Stopped(StopReason::CanaryTailRegression {
            candidate_p95_us: 1021,
            incumbent_p95_us: 1000,
        })
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
    assert_eq!(campaign.controller().active(), prepared(1));
    let plan = registry
        .resolve_plan(&kernel_id())
        .expect("decode still resolves after a canary stop");
    assert_eq!(plan.generation(), &g(1));
    assert_eq!(
        campaign.observe_canary(&registry, steady(100)).unwrap_err(),
        TuningCampaignError::Finished { phase: "stopped" }
    );
}

#[test]
fn canary_at_the_tolerance_boundary_does_not_block() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    let phase = campaign
        .observe_canary(
            &registry,
            CanarySample {
                candidate_p95_us: 1020,
                incumbent_p95_us: 1000,
            },
        )
        .expect("canary");

    assert_eq!(phase, CampaignPhase::Completed);
    assert_eq!(registry.active(&kernel_id()), Some(g(2)));
}

#[test]
fn canary_fails_closed_when_the_comparison_overflows() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    let phase = campaign
        .observe_canary(
            &registry,
            CanarySample {
                candidate_p95_us: u64::MAX,
                incumbent_p95_us: u64::MAX,
            },
        )
        .expect("canary");

    assert!(matches!(
        phase,
        CampaignPhase::Stopped(StopReason::CanaryTailRegression { .. })
    ));
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

// ---------------------------------------------------------------------
// Budgets: exhaustion stops the campaign and never touches the registry
// ---------------------------------------------------------------------

#[test]
fn compute_exhaustion_stops_and_keeps_the_last_valid_generation_acquirable() {
    let tight = CampaignBudget::new(10, 10, 1 << 40, 100).expect("budget");
    let (registry, mut campaign) = setup(&[2], tight, config());
    campaign.charge(11, 0).expect("charge");
    let phase = campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");

    assert_eq!(
        phase,
        CampaignPhase::Exhausted(BudgetDimension::ComputeTicks)
    );
    assert_eq!(campaign.controller().active(), prepared(1));
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
    let plan = registry
        .resolve_plan(&kernel_id())
        .expect("decode still resolves");
    assert_eq!(plan.generation(), &g(1));
    assert_eq!(
        campaign.submit_evidence(auto("ev-2", 2, 1)).unwrap_err(),
        TuningCampaignError::Finished { phase: "exhausted" }
    );
}

#[test]
fn exhaustion_during_the_canary_blocks_the_promotion() {
    let tight = CampaignBudget::new(10, 10, 1 << 40, 100).expect("budget");
    let (registry, mut campaign) = setup(&[2], tight, config());
    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    campaign.charge(11, 0).expect("charge");
    let phase = campaign
        .observe_canary(&registry, steady(100))
        .expect("canary");

    assert_eq!(
        phase,
        CampaignPhase::Exhausted(BudgetDimension::ComputeTicks)
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
    assert_eq!(campaign.controller().active(), prepared(1));
}

#[test]
fn memory_exhaustion_stops_the_campaign() {
    let tight = CampaignBudget::new(10, 100, 100, 100).expect("budget");
    let (registry, mut campaign) = setup(&[2], tight, config());
    campaign.charge(0, 101).expect("charge");
    let phase = campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");

    assert_eq!(
        phase,
        CampaignPhase::Exhausted(BudgetDimension::MemoryBytes)
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn candidate_evaluation_budget_allows_exactly_its_maximum() {
    let limited = CampaignBudget::new(2, 100, 1 << 40, 100).expect("budget");
    let streak = CampaignConfig::new(3, 0, 1, false).expect("config");
    let (registry, mut campaign) = setup(&[2], limited, streak);

    let phase = campaign
        .submit_evidence(auto("ev-1", 2, 1))
        .expect("round 1");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 0,
            qualifying: 1
        }
    );
    let phase = campaign
        .submit_evidence(auto("ev-2", 2, 1))
        .expect("round 2");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 0,
            qualifying: 2
        }
    );
    let phase = campaign
        .submit_evidence(auto("ev-3", 2, 1))
        .expect("round 3");
    assert_eq!(
        phase,
        CampaignPhase::Exhausted(BudgetDimension::CandidateEvaluations)
    );
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn wall_budget_counts_injected_ticks_and_allows_its_maximum() {
    let limited = CampaignBudget::new(10, 100, 1 << 40, 10).expect("budget");
    let (registry, mut campaign) = setup(&[2], limited, config());

    let phase = campaign.advance(10).expect("advance to the limit");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 0,
            qualifying: 0
        }
    );
    let phase = campaign.advance(1).expect("advance past the limit");
    assert_eq!(phase, CampaignPhase::Exhausted(BudgetDimension::WallTicks));
    assert_eq!(campaign.usage().wall_ticks, 11);
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}

#[test]
fn wall_budget_starts_at_the_campaign_not_at_the_controller_origin() {
    let limited = CampaignBudget::new(10, 100, 1 << 40, 10).expect("budget");
    let registry = registry_with(&[2]);
    let mut earlier = controller();
    earlier.advance(50).expect("advance controller");
    let mut campaign =
        campaign_with(&registry, earlier, vec![candidate(2)], limited, config()).expect("campaign");

    let phase = campaign.advance(5).expect("advance");
    assert_eq!(
        phase,
        CampaignPhase::Evaluating {
            index: 0,
            qualifying: 0
        }
    );
    assert_eq!(campaign.usage().wall_ticks, 5);
}

#[test]
fn advancing_the_tick_counter_past_the_end_is_an_overflow_error() {
    let (_registry, mut campaign) = setup(&[2], budget(), config());
    campaign.advance(u64::MAX).expect("advance to the maximum");
    assert_eq!(
        campaign.advance(1).unwrap_err(),
        TuningCampaignError::Promotion(TuningPromotionError::ArithmeticOverflow)
    );
}

// ---------------------------------------------------------------------
// Step validation
// ---------------------------------------------------------------------

#[test]
fn evidence_for_another_candidate_or_a_stale_incumbent_is_refused() {
    let (_registry, mut campaign) = setup(&[2], budget(), config());
    assert_eq!(
        campaign.submit_evidence(auto("ev-1", 3, 1)).unwrap_err(),
        TuningCampaignError::CandidateMismatch {
            expected: prepared(2),
            found: prepared(3)
        }
    );
    assert_eq!(
        campaign.submit_evidence(auto("ev-2", 2, 5)).unwrap_err(),
        TuningCampaignError::IncumbentMismatch {
            active: prepared(1),
            measured_against: prepared(5)
        }
    );
    assert_eq!(campaign.usage().candidate_evaluations, 0);
}

#[test]
fn a_canary_window_before_any_qualifying_round_is_refused() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    assert_eq!(
        campaign.observe_canary(&registry, steady(100)).unwrap_err(),
        TuningCampaignError::InvalidPhase {
            phase: "evaluating",
            step: "observe_canary"
        }
    );
}

#[test]
fn a_promotion_refused_by_a_changed_registry_mutates_nothing() {
    let (registry, mut campaign) = setup(&[2], budget(), config());
    // Another holder of the registry promotes generation 4 behind the campaign.
    registry.prepare(g(4)).expect("prepare other");
    registry.promote(&g(4)).expect("promote other");

    campaign.submit_evidence(auto("ev-1", 2, 1)).expect("round");
    assert_eq!(
        campaign.observe_canary(&registry, steady(100)).unwrap_err(),
        TuningCampaignError::Registry(GenerationLeaseError::IncumbentChanged {
            expected: Some(prepared(1)),
            actual: Some(prepared(4)),
        })
    );
    assert_eq!(campaign.controller().active(), prepared(1));
    assert_eq!(registry.active(&kernel_id()), Some(g(4)));
}

#[test]
fn a_registry_refusal_leaves_the_controller_on_the_incumbent() {
    let config = CampaignConfig::new(1, 0, 1, false).expect("config");
    let (registry, mut campaign) = setup(&[2], budget(), config);
    campaign
        .submit_evidence(auto("ev-1", 2, 1))
        .expect("qualifying round");
    // The registry refuses the promotion after the prechecks passed: the
    // window end overflows, as it would if another holder changed the
    // registry in between.
    registry.advance(u64::MAX - 2).expect("advance");

    let refused = campaign
        .observe_canary(&registry, steady(100))
        .expect_err("registry refuses");

    assert_eq!(
        refused,
        TuningCampaignError::Registry(GenerationLeaseError::CounterOverflow)
    );
    assert_eq!(campaign.controller().active(), prepared(1));
    assert_eq!(registry.active(&kernel_id()), Some(g(1)));
}
