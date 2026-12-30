//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::kernel::{KernelId, KernelOperatorVersionRange};
use crate::kernel_artifact::KernelArtifactTrust;
use crate::kernel_benchmark::BenchmarkRecord;
use crate::kernel_selection_policy::CandidateEligibilityInput;
use crate::operator::{OperatorFamily, OperatorId};
use std::collections::BTreeMap;

const ARCH: &str = "arch-a";

fn identity(provider: &str, name: &str) -> CandidateIdentity {
    CandidateIdentity {
        kernel: KernelId::new(
            ProviderBinding::new(provider),
            name,
            crate::CapabilityVersion::new(1, 0, 0),
            OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
            KernelOperatorVersionRange::exact(1),
            crate::KernelImplementationFamily::CpuScalar,
        ),
        provider: ProviderBinding::new(provider),
        artifact_digest: None,
    }
}

fn provenance() -> MeasurementProvenance {
    MeasurementProvenance {
        benchmark_profile_version: 1,
        provider_version: "provider-1.0".to_string(),
        driver_runtime_version: "driver-1".to_string(),
    }
}

fn context(phase: GenerationPhase, batch: u32, tokens: u64) -> MeasuredContextKey {
    MeasuredContextKey::new(phase, batch, tokens, PressureLevel::Nominal, ARCH)
}

fn record(candidate: &CandidateIdentity, key: &MeasuredContextKey, mean: f64) -> MeasurementRecord {
    MeasurementRecord {
        candidate: candidate.clone(),
        context: key.clone(),
        provenance: provenance(),
        freshness: BenchmarkFreshness::Fresh,
        latency_ms_mean: mean,
        latency_ms_stddev: 0.1,
        sample_count: 5,
    }
}

fn store_with(records: &[MeasurementRecord]) -> MeasurementStore {
    let mut store = MeasurementStore::new();
    for record in records {
        store
            .record(record.clone(), DEFAULT_MIN_SAMPLES)
            .expect("fixture record is valid");
    }
    store
}

fn candidate(identity: &CandidateIdentity, conservative: bool) -> MeasuredCandidate {
    MeasuredCandidate {
        identity: identity.clone(),
        eligibility: CandidateEligibilityInput::all_satisfied(),
        conservative,
    }
}

fn ineligible(
    identity: &CandidateIdentity,
    conservative: bool,
    input: CandidateEligibilityInput,
) -> MeasuredCandidate {
    MeasuredCandidate {
        identity: identity.clone(),
        eligibility: input,
        conservative,
    }
}

fn enabled() -> MeasuredSelectionOptions {
    MeasuredSelectionOptions {
        enabled: true,
        ..MeasuredSelectionOptions::default()
    }
}

fn selected(
    outcome: Result<MeasuredSelectionOutcome, MeasuredSelectionRefusal>,
) -> MeasuredSelection {
    match outcome {
        Ok(MeasuredSelectionOutcome::Selected(selection)) => selection,
        other => panic!("expected a selection, got {other:?}"),
    }
}

fn verdict_of(selection: &MeasuredSelection, id: &CandidateIdentity) -> CandidateVerdict {
    selection
        .journal
        .iter()
        .find(|entry| &entry.candidate == id)
        .map(|entry| entry.verdict.clone())
        .expect("every offered candidate has a journal entry")
}

// ---------------------------------------------------------------------
// C05: context keys
// ---------------------------------------------------------------------

#[test]
fn batch_and_context_classes_follow_the_qualification_sizes() {
    assert_eq!(BatchClass::from_width(1), BatchClass::Single);
    assert_eq!(BatchClass::from_width(4), BatchClass::UpTo4);
    assert_eq!(BatchClass::from_width(5), BatchClass::UpTo16);
    assert_eq!(BatchClass::from_width(16), BatchClass::UpTo16);
    assert_eq!(BatchClass::from_width(32), BatchClass::UpTo32);
    assert_eq!(BatchClass::from_width(33), BatchClass::Beyond);
    assert_eq!(ContextClass::from_tokens(512), ContextClass::UpTo512);
    assert_eq!(ContextClass::from_tokens(513), ContextClass::UpTo4096);
    assert_eq!(ContextClass::from_tokens(4096), ContextClass::UpTo4096);
    assert_eq!(ContextClass::from_tokens(16384), ContextClass::UpTo16384);
    assert_eq!(ContextClass::from_tokens(16385), ContextClass::Beyond);
}

#[test]
fn pressure_levels_map_one_to_one_onto_context_pressure() {
    assert_eq!(
        ContextPressure::from(PressureLevel::Nominal),
        ContextPressure::Nominal
    );
    assert_eq!(
        ContextPressure::from(PressureLevel::Elevated),
        ContextPressure::Elevated
    );
    assert_eq!(
        ContextPressure::from(PressureLevel::Saturated),
        ContextPressure::Saturated
    );
}

// ---------------------------------------------------------------------
// C01: recording and validation
// ---------------------------------------------------------------------

#[test]
fn record_refuses_too_few_samples_and_invalid_latency() {
    let id = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let mut store = MeasurementStore::new();

    let few = MeasurementRecord {
        sample_count: 4,
        ..record(&id, &key, 2.0)
    };
    assert_eq!(
        store.record(few, DEFAULT_MIN_SAMPLES),
        Err(MeasuredSelectionRefusal::InsufficientSamples {
            observed: 4,
            required: DEFAULT_MIN_SAMPLES
        })
    );
    for bad_mean in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert_eq!(
            store.record(record(&id, &key, bad_mean), DEFAULT_MIN_SAMPLES),
            Err(MeasuredSelectionRefusal::InvalidLatency),
            "mean {bad_mean} must be refused"
        );
    }
    let negative_spread = MeasurementRecord {
        latency_ms_stddev: -0.5,
        ..record(&id, &key, 2.0)
    };
    assert_eq!(
        store.record(negative_spread, DEFAULT_MIN_SAMPLES),
        Err(MeasuredSelectionRefusal::InvalidLatency)
    );
    assert!(store.is_empty());
}

#[test]
fn record_refuses_incomplete_provenance() {
    let id = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let mut store = MeasurementStore::new();
    let no_driver = MeasurementRecord {
        provenance: MeasurementProvenance {
            driver_runtime_version: "  ".to_string(),
            ..provenance()
        },
        ..record(&id, &key, 2.0)
    };
    assert_eq!(
        store.record(no_driver, DEFAULT_MIN_SAMPLES),
        Err(MeasuredSelectionRefusal::MissingProvenance)
    );
}

#[test]
fn older_benchmark_profile_cannot_overwrite_newer_evidence() {
    let id = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let mut store = MeasurementStore::new();
    let newer = MeasurementRecord {
        provenance: MeasurementProvenance {
            benchmark_profile_version: 2,
            ..provenance()
        },
        ..record(&id, &key, 2.0)
    };
    store
        .record(newer, DEFAULT_MIN_SAMPLES)
        .expect("newer accepted");
    assert_eq!(
        store.record(record(&id, &key, 9.0), DEFAULT_MIN_SAMPLES),
        Err(MeasuredSelectionRefusal::OlderThanStored {
            stored: 2,
            offered: 1
        })
    );
    assert_eq!(store.get(&id, &key).expect("stored").latency_ms_mean, 2.0);
}

#[test]
fn standard_error_reports_sample_uncertainty() {
    let id = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let spread = MeasurementRecord {
        latency_ms_stddev: 2.0,
        sample_count: 16,
        ..record(&id, &key, 3.0)
    };
    assert!((spread.standard_error_ms() - 0.5).abs() < 1e-12);
}

#[test]
fn invalidation_is_targeted_by_candidate_provider_or_architecture() {
    let key_a = context(GenerationPhase::Decode, 1, 512);
    let key_other_arch = MeasuredContextKey::new(
        GenerationPhase::Decode,
        1,
        512,
        PressureLevel::Nominal,
        "arch-b",
    );
    let a = identity("provider-a", "k");
    let b = identity("provider-b", "k");
    let mut store = store_with(&[
        record(&a, &key_a, 2.0),
        record(&b, &key_a, 2.0),
        record(&a, &key_other_arch, 2.0),
    ]);

    assert_eq!(
        store.invalidate(&StoreInvalidation::Candidate(a.clone())),
        2,
        "both records of candidate a go"
    );
    assert!(store.get(&a, &key_a).is_none());
    assert!(store.get(&b, &key_a).is_some());

    assert_eq!(
        store.invalidate(&StoreInvalidation::Provider(ProviderBinding::new(
            "provider-b"
        ))),
        1
    );
    assert!(store.is_empty());

    let mut store = store_with(&[record(&a, &key_a, 2.0), record(&a, &key_other_arch, 2.0)]);
    assert_eq!(
        store.invalidate(&StoreInvalidation::Architecture("arch-b".to_string())),
        1
    );
    assert!(store.get(&a, &key_a).is_some());
}

// ---------------------------------------------------------------------
// C01: selection
// ---------------------------------------------------------------------

#[test]
fn default_options_disable_selection_and_leave_the_caller_path() {
    let fast = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&fast, &key, 1.0)]);
    let outcome = select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&fast, true)],
        &MeasuredSelectionOptions::default(),
    );
    assert_eq!(outcome, Ok(MeasuredSelectionOutcome::Disabled));
}

#[test]
fn faster_measured_eligible_candidate_wins_and_journal_records_evidence() {
    let fast = identity("provider-a", "fast");
    let slow = identity("provider-a", "slow");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&fast, &key, 2.0), record(&slow, &key, 3.0)]);
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&slow, false), candidate(&fast, false)],
        &enabled(),
    ));
    assert_eq!(selection.chosen, fast);
    assert_eq!(selection.basis, SelectionBasis::Measured);
    assert_eq!(selection.journal.len(), 2);
    assert!(matches!(
        verdict_of(&selection, &fast),
        CandidateVerdict::Ranked { position: 0, .. }
    ));
    assert!(matches!(
        verdict_of(&selection, &slow),
        CandidateVerdict::Ranked { position: 1, .. }
    ));
}

#[test]
fn faster_candidate_with_invalid_trust_affinity_or_workspace_is_excluded_before_ranking() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let safe = identity("provider-a", "safe");
    let untrusted_fast = identity("provider-a", "untrusted-fast");
    let affinity_fast = identity("provider-a", "affinity-fast");
    let workspace_fast = identity("provider-a", "workspace-fast");
    let store = store_with(&[
        record(&safe, &key, 5.0),
        record(&untrusted_fast, &key, 0.5),
        record(&affinity_fast, &key, 0.5),
        record(&workspace_fast, &key, 0.5),
    ]);
    let untrusted = CandidateEligibilityInput {
        trust: KernelArtifactTrust::Untrusted,
        ..CandidateEligibilityInput::all_satisfied()
    };
    let no_affinity = CandidateEligibilityInput {
        resource_affinity_compatible: false,
        ..CandidateEligibilityInput::all_satisfied()
    };
    let no_workspace = CandidateEligibilityInput {
        workspace_feasible: false,
        ..CandidateEligibilityInput::all_satisfied()
    };
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[
            candidate(&safe, true),
            ineligible(&untrusted_fast, false, untrusted),
            ineligible(&affinity_fast, false, no_affinity),
            ineligible(&workspace_fast, false, no_workspace),
        ],
        &enabled(),
    ));
    assert_eq!(selection.chosen, safe);
    assert_eq!(
        verdict_of(&selection, &untrusted_fast),
        CandidateVerdict::Excluded(KernelSelectionExclusionReason::TrustDenied)
    );
    assert_eq!(
        verdict_of(&selection, &affinity_fast),
        CandidateVerdict::Excluded(KernelSelectionExclusionReason::ResourceAffinityIncompatible)
    );
    assert_eq!(
        verdict_of(&selection, &workspace_fast),
        CandidateVerdict::Excluded(KernelSelectionExclusionReason::WorkspaceInfeasible)
    );
}

#[test]
fn equal_latency_breaks_ties_on_identity_regardless_of_input_order() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let a = identity("provider-a", "alpha");
    let b = identity("provider-a", "beta");
    let store = store_with(&[record(&a, &key, 2.0), record(&b, &key, 2.0)]);
    let forward = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&b, false), candidate(&a, false)],
        &enabled(),
    ));
    let backward = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&a, false), candidate(&b, false)],
        &enabled(),
    ));
    assert_eq!(forward.chosen, a.min(b.clone()));
    assert_eq!(
        forward, backward,
        "journal and choice must not depend on input order"
    );
}

#[test]
fn latency_budget_excludes_slow_candidates_and_falls_back_to_conservative() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let preferred = identity("provider-a", "preferred");
    let safe = identity("provider-a", "safe");
    let store = store_with(&[record(&preferred, &key, 4.0), record(&safe, &key, 6.0)]);
    let options = MeasuredSelectionOptions {
        latency_budget_ms: Some(5.0),
        ..enabled()
    };
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&preferred, false), candidate(&safe, true)],
        &options,
    ));
    assert_eq!(
        selection.chosen, preferred,
        "4.0 ms is within a 5.0 ms budget"
    );

    let tight = MeasuredSelectionOptions {
        latency_budget_ms: Some(3.0),
        ..enabled()
    };
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&preferred, false), candidate(&safe, true)],
        &tight,
    ));
    assert_eq!(selection.chosen, safe);
    assert_eq!(selection.basis, SelectionBasis::ConservativeFallback);
    assert!(matches!(
        verdict_of(&selection, &preferred),
        CandidateVerdict::OverBudget { .. }
    ));
}

#[test]
fn stale_and_mismatched_evidence_is_journaled_and_not_ranked() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let stale = identity("provider-a", "stale");
    let other_driver = identity("provider-a", "other-driver");
    let safe = identity("provider-a", "safe");
    let stale_record = MeasurementRecord {
        freshness: BenchmarkFreshness::Stale {
            reason: crate::kernel_benchmark::BenchmarkStalenessReason::DriverChanged,
        },
        ..record(&stale, &key, 0.5)
    };
    let mismatched = MeasurementRecord {
        provenance: MeasurementProvenance {
            driver_runtime_version: "driver-0".to_string(),
            ..provenance()
        },
        ..record(&other_driver, &key, 0.5)
    };
    let store = store_with(&[stale_record, mismatched, record(&safe, &key, 9.0)]);
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[
            candidate(&stale, false),
            candidate(&other_driver, false),
            candidate(&safe, false),
        ],
        &enabled(),
    ));
    assert_eq!(selection.chosen, safe);
    assert_eq!(
        verdict_of(&selection, &stale),
        CandidateVerdict::EvidenceRejected(MeasuredSelectionRefusal::StaleEvidence)
    );
    assert_eq!(
        verdict_of(&selection, &other_driver),
        CandidateVerdict::EvidenceRejected(MeasuredSelectionRefusal::ProvenanceMismatch)
    );
}

#[test]
fn provider_version_change_makes_evidence_unusable() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let upgraded = identity("provider-a", "upgraded");
    let safe = identity("provider-a", "safe");
    let store = store_with(&[
        MeasurementRecord {
            provenance: MeasurementProvenance {
                provider_version: "provider-0.9".to_string(),
                ..provenance()
            },
            ..record(&upgraded, &key, 0.5)
        },
        record(&safe, &key, 9.0),
    ]);
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&upgraded, false), candidate(&safe, false)],
        &enabled(),
    ));
    assert_eq!(selection.chosen, safe);
    assert_eq!(
        verdict_of(&selection, &upgraded),
        CandidateVerdict::EvidenceRejected(MeasuredSelectionRefusal::ProvenanceMismatch)
    );
}

#[test]
fn too_few_samples_at_selection_time_is_journaled() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let thin = identity("provider-a", "thin");
    let safe = identity("provider-a", "safe");
    let mut store = MeasurementStore::new();
    store
        .record(
            MeasurementRecord {
                sample_count: 2,
                ..record(&thin, &key, 0.5)
            },
            1,
        )
        .expect("accepted under a relaxed recording threshold");
    store
        .record(record(&safe, &key, 9.0), DEFAULT_MIN_SAMPLES)
        .expect("fixture");
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&thin, false), candidate(&safe, true)],
        &enabled(),
    ));
    assert_eq!(selection.chosen, safe);
    assert_eq!(
        verdict_of(&selection, &thin),
        CandidateVerdict::EvidenceRejected(MeasuredSelectionRefusal::InsufficientSamples {
            observed: 2,
            required: DEFAULT_MIN_SAMPLES
        })
    );
}

#[test]
fn duplicate_candidates_and_no_eligible_candidate_are_structured_refusals() {
    let key = context(GenerationPhase::Decode, 1, 512);
    let a = identity("provider-a", "a");
    let store = store_with(&[record(&a, &key, 1.0)]);
    assert_eq!(
        select_measured_kernel(
            &store,
            &key,
            &provenance(),
            &[candidate(&a, true), candidate(&a, false)],
            &enabled()
        ),
        Err(MeasuredSelectionRefusal::DuplicateCandidate)
    );
    let blocked = CandidateEligibilityInput {
        revoked: true,
        ..CandidateEligibilityInput::all_satisfied()
    };
    assert_eq!(
        select_measured_kernel(
            &store,
            &key,
            &provenance(),
            &[ineligible(&a, true, blocked)],
            &enabled()
        ),
        Err(MeasuredSelectionRefusal::NoEligibleCandidate)
    );
}

// ---------------------------------------------------------------------
// C05: context specialization
// ---------------------------------------------------------------------

#[test]
fn prefill_and_decode_use_their_own_evidence_for_the_same_candidates() {
    let prefill_winner = identity("provider-a", "prefill-winner");
    let decode_winner = identity("provider-a", "decode-winner");
    let prefill = context(GenerationPhase::Prefill, 1, 512);
    let decode = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[
        record(&prefill_winner, &prefill, 1.0),
        record(&decode_winner, &prefill, 2.0),
        record(&prefill_winner, &decode, 2.0),
        record(&decode_winner, &decode, 1.0),
    ]);
    let offered = [
        candidate(&prefill_winner, false),
        candidate(&decode_winner, false),
    ];
    let at_prefill = selected(select_measured_kernel(
        &store,
        &prefill,
        &provenance(),
        &offered,
        &enabled(),
    ));
    let at_decode = selected(select_measured_kernel(
        &store,
        &decode,
        &provenance(),
        &offered,
        &enabled(),
    ));
    assert_eq!(at_prefill.chosen, prefill_winner);
    assert_eq!(at_decode.chosen, decode_winner);
}

#[test]
fn context_outside_measured_support_uses_conservative_and_marks_extrapolation() {
    let fast = identity("provider-a", "fast");
    let safe = identity("provider-a", "safe");
    let measured = context(GenerationPhase::Decode, 1, 4096);
    let requested = context(GenerationPhase::Decode, 1, 16384);
    let store = store_with(&[record(&fast, &measured, 1.0), record(&safe, &measured, 3.0)]);
    let selection = selected(select_measured_kernel(
        &store,
        &requested,
        &provenance(),
        &[candidate(&fast, false), candidate(&safe, true)],
        &enabled(),
    ));
    assert_eq!(
        selection.chosen, safe,
        "extrapolated evidence is never ranked"
    );
    assert_eq!(selection.basis, SelectionBasis::ConservativeFallback);
    assert_eq!(
        verdict_of(&selection, &fast),
        CandidateVerdict::NoExactEvidence {
            extrapolated_from: Some(measured)
        }
    );
}

#[test]
fn batch_width_is_part_of_the_key() {
    let fast = identity("provider-a", "fast");
    let measured = context(GenerationPhase::Decode, 1, 512);
    let wide = context(GenerationPhase::Decode, 16, 512);
    let store = store_with(&[record(&fast, &measured, 1.0)]);
    let selection = selected(select_measured_kernel(
        &store,
        &wide,
        &provenance(),
        &[candidate(&fast, true)],
        &enabled(),
    ));
    assert_eq!(selection.basis, SelectionBasis::ConservativeFallback);
    assert_eq!(
        verdict_of(&selection, &fast),
        CandidateVerdict::NoExactEvidence {
            extrapolated_from: Some(measured)
        }
    );
}

#[test]
fn pressure_and_architecture_are_part_of_the_key() {
    let fast = identity("provider-a", "fast");
    let elevated = MeasuredContextKey::new(
        GenerationPhase::Decode,
        1,
        512,
        PressureLevel::Elevated,
        ARCH,
    );
    let other_arch = MeasuredContextKey::new(
        GenerationPhase::Decode,
        1,
        512,
        PressureLevel::Nominal,
        "arch-b",
    );
    let store = store_with(&[
        record(&fast, &elevated, 1.0),
        record(&fast, &other_arch, 1.0),
    ]);
    let nominal = context(GenerationPhase::Decode, 1, 512);
    assert_eq!(
        select_measured_kernel(
            &store,
            &nominal,
            &provenance(),
            &[candidate(&fast, false)],
            &enabled()
        ),
        Err(MeasuredSelectionRefusal::NoEligibleCandidate),
        "evidence from another pressure or architecture never applies"
    );
}

// ---------------------------------------------------------------------
// C09: pins, disable, failure, rollback
// ---------------------------------------------------------------------

#[test]
fn pin_overrides_measured_ranking_and_disables_adaptive_retuning() {
    let fast = identity("provider-a", "fast");
    let pinned = identity("provider-a", "pinned");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&fast, &key, 1.0), record(&pinned, &key, 4.0)]);
    let offered = [candidate(&fast, false), candidate(&pinned, false)];
    let mut controls = SelectionControls::new();
    assert!(controls.adaptive_retuning_active());

    controls.pin(pinned.clone());
    assert!(!controls.adaptive_retuning_active());
    let selection = selected(controls.select(&store, &key, &provenance(), &offered, &enabled()));
    assert_eq!(selection.chosen, pinned);
    assert_eq!(selection.basis, SelectionBasis::Pinned);
    assert_eq!(
        controls.active().map(|g| g.identity.clone()),
        Some(pinned.clone())
    );

    controls.unpin();
    assert!(controls.adaptive_retuning_active());
    controls.disable(OptimizationAxis::AdaptiveRetuning);
    assert!(!controls.adaptive_retuning_active());
    let selection = selected(controls.select(&store, &key, &provenance(), &offered, &enabled()));
    assert_eq!(selection.chosen, fast);
}

#[test]
fn pin_to_an_ineligible_or_absent_candidate_fails_explicitly() {
    let pinned = identity("provider-a", "pinned");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&pinned, &key, 1.0)]);
    let no_affinity = CandidateEligibilityInput {
        resource_affinity_compatible: false,
        ..CandidateEligibilityInput::all_satisfied()
    };
    let mut controls = SelectionControls::new();
    controls.pin(pinned.clone());
    assert_eq!(
        controls.select(
            &store,
            &key,
            &provenance(),
            &[ineligible(&pinned, false, no_affinity)],
            &enabled()
        ),
        Err(MeasuredSelectionRefusal::PinnedIneligible(
            KernelSelectionExclusionReason::ResourceAffinityIncompatible
        ))
    );
    assert_eq!(
        controls.select(&store, &key, &provenance(), &[], &enabled()),
        Err(MeasuredSelectionRefusal::PinnedUnavailable)
    );
    assert!(
        controls.active().is_none(),
        "a refused pin activates nothing"
    );
}

#[test]
fn disabled_measured_selection_axis_keeps_the_caller_path() {
    let fast = identity("provider-a", "fast");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&fast, &key, 1.0)]);
    let mut controls = SelectionControls::new();
    controls.disable(OptimizationAxis::MeasuredSelection);
    assert_eq!(
        controls.select(
            &store,
            &key,
            &provenance(),
            &[candidate(&fast, false)],
            &enabled()
        ),
        Ok(MeasuredSelectionOutcome::Disabled)
    );
    assert!(controls.active().is_none());
}

#[test]
fn runtime_failure_stops_new_work_on_the_failed_generation_at_once() {
    let a = identity("provider-a", "a");
    let b = identity("provider-a", "b");
    let key = context(GenerationPhase::Decode, 1, 512);
    let store = store_with(&[record(&a, &key, 1.0), record(&b, &key, 2.0)]);
    let offered = [candidate(&a, false), candidate(&b, false)];
    let mut controls = SelectionControls::new();
    let first = selected(controls.select(&store, &key, &provenance(), &offered, &enabled()));
    assert_eq!(first.chosen, a);
    assert_eq!(controls.active().map(|g| g.number), Some(1));

    assert!(controls.report_runtime_failure(&a));
    assert!(
        controls.active().is_none(),
        "the failed generation is no longer active"
    );

    let second = selected(controls.select(&store, &key, &provenance(), &offered, &enabled()));
    assert_eq!(second.chosen, b, "a revoked candidate is never reselected");
    assert_eq!(controls.active().map(|g| g.number), Some(2));
    assert_eq!(controls.history().len(), 0);
}

#[test]
fn rollback_restores_the_newest_generation_that_revalidates() {
    let a = identity("provider-a", "a");
    let b = identity("provider-a", "b");
    let key1 = context(GenerationPhase::Decode, 1, 512);
    let key2 = context(GenerationPhase::Decode, 1, 4096);
    let store = store_with(&[record(&a, &key1, 1.0), record(&b, &key2, 1.0)]);
    let mut controls = SelectionControls::new();
    selected(controls.select(
        &store,
        &key1,
        &provenance(),
        &[candidate(&a, false)],
        &enabled(),
    ));
    selected(controls.select(
        &store,
        &key2,
        &provenance(),
        &[candidate(&b, false)],
        &enabled(),
    ));
    assert_eq!(controls.history().len(), 1);

    controls.report_runtime_failure(&b);
    let report = controls
        .rollback(true, RollbackReason::RuntimeFailure, |_| {
            CandidateEligibilityInput::all_satisfied()
        })
        .expect("a revalidated earlier generation exists");
    assert_eq!(report.to.identity, a);
    assert!(report.from.is_none());
    assert!(report.skipped.is_empty());
    assert_eq!(controls.active().map(|g| g.identity.clone()), Some(a));
}

#[test]
fn rollback_never_revives_untrusted_generation_and_leaves_state_unchanged_on_refusal() {
    let a = identity("provider-a", "a");
    let b = identity("provider-a", "b");
    let key1 = context(GenerationPhase::Decode, 1, 512);
    let key2 = context(GenerationPhase::Decode, 1, 4096);
    let store = store_with(&[record(&a, &key1, 1.0), record(&b, &key2, 1.0)]);
    let mut controls = SelectionControls::new();
    selected(controls.select(
        &store,
        &key1,
        &provenance(),
        &[candidate(&a, false)],
        &enabled(),
    ));
    selected(controls.select(
        &store,
        &key2,
        &provenance(),
        &[candidate(&b, false)],
        &enabled(),
    ));
    let before = controls.clone();

    let untrusted = CandidateEligibilityInput {
        trust: KernelArtifactTrust::Untrusted,
        ..CandidateEligibilityInput::all_satisfied()
    };
    let refused = controls.rollback(true, RollbackReason::Requested, |_| untrusted.clone());
    assert_eq!(
        refused.unwrap_err(),
        MeasuredSelectionRefusal::NoRollbackTarget
    );
    assert_eq!(controls.active(), before.active());
    assert_eq!(controls.history(), before.history());
}

#[test]
fn rollback_reports_skipped_revoked_and_ineligible_generations() {
    let a = identity("provider-a", "a");
    let b = identity("provider-a", "b");
    let c = identity("provider-a", "c");
    let k1 = context(GenerationPhase::Decode, 1, 512);
    let k2 = context(GenerationPhase::Decode, 1, 4096);
    let k3 = context(GenerationPhase::Decode, 1, 16384);
    let store = store_with(&[
        record(&a, &k1, 1.0),
        record(&b, &k2, 1.0),
        record(&c, &k3, 1.0),
    ]);
    let mut controls = SelectionControls::new();
    selected(controls.select(
        &store,
        &k1,
        &provenance(),
        &[candidate(&a, false)],
        &enabled(),
    ));
    selected(controls.select(
        &store,
        &k2,
        &provenance(),
        &[candidate(&b, false)],
        &enabled(),
    ));
    selected(controls.select(
        &store,
        &k3,
        &provenance(),
        &[candidate(&c, false)],
        &enabled(),
    ));
    // History is [a, b]; b is revoked, a is no longer trusted.
    controls.report_runtime_failure(&b);
    let report = controls.rollback(true, RollbackReason::RuntimeFailure, |_| {
        CandidateEligibilityInput {
            trust: KernelArtifactTrust::Untrusted,
            ..CandidateEligibilityInput::all_satisfied()
        }
    });
    assert_eq!(
        report.unwrap_err(),
        MeasuredSelectionRefusal::NoRollbackTarget
    );

    // With a trusted a, the revoked b is skipped and a is restored.
    let report = controls
        .rollback(true, RollbackReason::RuntimeFailure, |_| {
            CandidateEligibilityInput::all_satisfied()
        })
        .expect("a is trusted");
    assert_eq!(report.to.identity, a);
    assert_eq!(
        report.skipped,
        vec![(b.clone(), RollbackSkipReason::Revoked)]
    );
    assert_eq!(
        report.from.map(|generation| generation.identity),
        Some(c),
        "the generation active when the rollback ran is reported"
    );
}

#[test]
fn rollback_is_refused_outside_a_safe_boundary_without_changing_state() {
    let a = identity("provider-a", "a");
    let b = identity("provider-a", "b");
    let k1 = context(GenerationPhase::Decode, 1, 512);
    let k2 = context(GenerationPhase::Decode, 1, 4096);
    let store = store_with(&[record(&a, &k1, 1.0), record(&b, &k2, 1.0)]);
    let mut controls = SelectionControls::new();
    selected(controls.select(
        &store,
        &k1,
        &provenance(),
        &[candidate(&a, false)],
        &enabled(),
    ));
    selected(controls.select(
        &store,
        &k2,
        &provenance(),
        &[candidate(&b, false)],
        &enabled(),
    ));
    let before = controls.clone();
    assert_eq!(
        controls
            .rollback(false, RollbackReason::Requested, |_| {
                CandidateEligibilityInput::all_satisfied()
            })
            .unwrap_err(),
        MeasuredSelectionRefusal::NotAtSafeBoundary
    );
    assert_eq!(controls.active(), before.active());
    assert_eq!(controls.history(), before.history());
}

// ---------------------------------------------------------------------
// C01: real benchmark evidence through the adapter
// ---------------------------------------------------------------------

fn benchmark(latency: Option<f64>, driver: Option<&str>, samples: u32) -> BenchmarkRecord {
    let mut extra = BTreeMap::new();
    extra.insert(BENCHMARK_LATENCY_STDDEV_METRIC.to_string(), 0.2);
    BenchmarkRecord {
        profile: crate::kernel_benchmark::BenchmarkProfile {
            target_device: "device-0".to_string(),
            hardware_architecture: ARCH.to_string(),
            provider_version: "provider-1.0".to_string(),
            driver_runtime_version: driver.map(str::to_string),
            input_shapes: "[1,512]".to_string(),
            dtype_layout: "f32/row".to_string(),
            batch_size: Some(1),
            sequence_length: Some(512),
            warmup_count: 3,
            measurement_count: samples,
            synchronization_policy: "stream-sync".to_string(),
            benchmark_version: "bench-1".to_string(),
        },
        metrics: crate::kernel_benchmark::BenchmarkMetrics {
            latency_millis: latency,
            extra,
            ..Default::default()
        },
        freshness: BenchmarkFreshness::Fresh,
    }
}

#[test]
fn real_benchmark_record_feeds_selection_through_the_adapter() {
    let fast = identity("provider-a", "fast");
    let slow = identity("provider-a", "slow");
    let key = context(GenerationPhase::Decode, 1, 512);
    let fast_record = MeasurementRecord::from_benchmark_record(
        fast.clone(),
        key.clone(),
        &benchmark(Some(1.5), Some("driver-1"), 5),
        1,
    )
    .expect("authoritative benchmark record converts");
    assert_eq!(fast_record.latency_ms_stddev, 0.2);
    assert_eq!(fast_record.sample_count, 5);
    let store = store_with(&[fast_record, record(&slow, &key, 3.0)]);
    let selection = selected(select_measured_kernel(
        &store,
        &key,
        &provenance(),
        &[candidate(&slow, false), candidate(&fast, false)],
        &enabled(),
    ));
    assert_eq!(selection.chosen, fast);
}

#[test]
fn benchmark_record_missing_driver_spread_latency_or_context_is_refused() {
    let id = identity("provider-a", "a");
    let key = context(GenerationPhase::Decode, 1, 512);
    let convert = |benchmark: &BenchmarkRecord, key: &MeasuredContextKey| {
        MeasurementRecord::from_benchmark_record(id.clone(), key.clone(), benchmark, 1)
    };
    assert_eq!(
        convert(&benchmark(Some(1.0), None, 5), &key),
        Err(MeasuredSelectionRefusal::MissingProvenance)
    );
    assert_eq!(
        convert(&benchmark(None, Some("driver-1"), 5), &key),
        Err(MeasuredSelectionRefusal::InvalidLatency)
    );
    let mut no_spread = benchmark(Some(1.0), Some("driver-1"), 5);
    no_spread.metrics.extra.clear();
    assert_eq!(
        convert(&no_spread, &key),
        Err(MeasuredSelectionRefusal::MissingSpread)
    );
    assert_eq!(
        convert(&benchmark(Some(1.0), Some("driver-1"), 0), &key),
        Err(MeasuredSelectionRefusal::NonAuthoritativeBenchmark)
    );
    let other_batch = context(GenerationPhase::Decode, 16, 512);
    assert_eq!(
        convert(&benchmark(Some(1.0), Some("driver-1"), 5), &other_batch),
        Err(MeasuredSelectionRefusal::ContextMismatch)
    );
}

// ---------------------------------------------------------------------
// Registry wiring
// ---------------------------------------------------------------------

use crate::kernel::{KernelAdvertisement, KernelMemoryClass, KernelObservationKind};
use crate::kernel_artifact::KernelArtifactTrust as Trust;
use crate::kernel_benchmark::BenchmarkStalenessReason;
use crate::kernel_registry::KernelSelectionResult;
use crate::kernel_registry::{
    KernelCandidateRejection, KernelRegistryError, KernelSelectionRequest,
};

fn matmul() -> OperatorId {
    OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra)
}

fn registry_kernel(name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new("cpu"),
        name,
        crate::CapabilityVersion::new(1, 0, 0),
        matmul(),
        KernelOperatorVersionRange::exact(1),
        crate::KernelImplementationFamily::CpuScalar,
    )
    .with_conformance_profile("qualified")
}

fn registry_identity(name: &str) -> CandidateIdentity {
    CandidateIdentity {
        kernel: registry_kernel(name),
        provider: ProviderBinding::new("cpu"),
        artifact_digest: None,
    }
}

/// `(name, fallback rank, prepared)`. The lower fallback rank is the existing
/// choice, so the first entry is the baseline when both are compatible.
fn registry_with(kernels: &[(&str, u32, bool)]) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    let mut allocator = crate::PreparedKernelIdAllocator::default();
    for (name, rank, prepared) in kernels {
        let kernel = registry_kernel(name);
        let mut advertisement = KernelAdvertisement::new(kernel.clone());
        advertisement
            .performance_hints
            .insert("fallback-rank".into(), rank.to_string());
        registry
            .register_fixture_advertisement(advertisement)
            .expect("fixture advertisement registers");
        if *prepared {
            let mut generation = crate::PreparedKernel::new(
                allocator.allocate(),
                kernel.clone(),
                crate::CompiledKernelArtifactId::from_digest(format!("digest-{name}")),
                ProviderBinding::new("cpu"),
                crate::DeviceBinding::new(crate::DeviceId::new("cpu-0")),
                crate::PreparedKernelGeneration::new(1),
            );
            generation
                .mark_ready()
                .expect("fixture generation is ready");
            let id = generation.id;
            registry.register_prepared_kernel(generation);
            registry
                .promote_generation(&kernel, id)
                .expect("fixture generation promotes");
        }
    }
    registry
}

fn registry_request() -> KernelSelectionRequest {
    KernelSelectionRequest::new(
        "request-1",
        matmul(),
        crate::ResourceAffinity::new(crate::FallbackClass::Transparent),
    )
}

fn trust_all(names: &[&str]) -> BTreeMap<CandidateIdentity, Trust> {
    names
        .iter()
        .map(|name| (registry_identity(name), Trust::Trusted))
        .collect()
}

fn decode_key() -> MeasuredContextKey {
    context(GenerationPhase::Decode, 1, 512)
}

fn measured_options() -> MeasuredSelectionOptions {
    enabled()
}

fn select_with(
    registry: &KernelRegistry,
    store: &MeasurementStore,
    trust: &BTreeMap<CandidateIdentity, Trust>,
    options: &MeasuredSelectionOptions,
) -> Result<MeasuredRegistrySelection, KernelRegistryError> {
    let key = decode_key();
    let current = provenance();
    let evidence = MeasuredRegistryEvidence {
        store,
        context: &key,
        current: &current,
        options,
        trust,
    };
    registry.select_with_measured_evidence(&registry_request(), &evidence)
}

fn selected_name(selection: &KernelSelectionResult) -> String {
    selection
        .selected
        .as_ref()
        .expect("a selection exists")
        .kernel
        .name
        .clone()
}

#[test]
fn disabled_options_return_the_existing_registry_selection_unchanged() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        record(&registry_identity("fast"), &decode_key(), 8.0),
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome = select_with(
        &registry,
        &store,
        &trust,
        &MeasuredSelectionOptions::default(),
    )
    .expect("selection succeeds");
    assert_eq!(outcome.basis, MeasuredRegistryBasis::Disabled);
    assert_eq!(
        outcome.selection,
        registry.select(&registry_request()).expect("existing path")
    );
    assert_eq!(selected_name(&outcome.selection), "slow");
}

#[test]
fn twenty_percent_faster_measured_candidate_replaces_the_existing_choice() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        record(&registry_identity("fast"), &decode_key(), 8.0),
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "fast");
    assert_eq!(outcome.selection.fallback_chain.len(), 1);
    assert_eq!(outcome.selection.fallback_chain[0].kernel.name, "slow");
    let selected_events = outcome
        .selection
        .observations
        .iter()
        .filter(|observation| observation.kind == KernelObservationKind::KernelSelected)
        .count();
    assert_eq!(selected_events, 1, "exactly one selection event");
    match outcome.basis {
        MeasuredRegistryBasis::Measured(selection) => {
            assert_eq!(selection.chosen, registry_identity("fast"));
            assert_eq!(selection.basis, SelectionBasis::Measured);
        }
        other => panic!("expected a measured choice, got {other:?}"),
    }
}

#[test]
fn gain_below_the_ten_percent_minimum_keeps_the_existing_choice() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        record(&registry_identity("fast"), &decode_key(), 9.5),
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    assert!(
        matches!(
            outcome.basis,
            MeasuredRegistryBasis::Kept(MeasuredFallbackReason::PromotionGate(
                PromotionGateRefusal::GainBelowMinimum { .. }
            ))
        ),
        "got {:?}",
        outcome.basis
    );
}

#[test]
fn promotion_gate_blocks_regressions_above_five_percent_and_needs_ten_percent_gain() {
    assert!(matches!(
        promotion_gate(10.0, 10.6),
        Err(PromotionGateRefusal::Regression { .. })
    ));
    assert!(matches!(
        promotion_gate(10.0, 10.4),
        Err(PromotionGateRefusal::GainBelowMinimum { .. })
    ));
    assert!(promotion_gate(10.0, 8.0).is_ok());
    assert!(matches!(
        promotion_gate(10.0, 9.05),
        Err(PromotionGateRefusal::GainBelowMinimum { .. })
    ));
    assert!(matches!(
        promotion_gate(0.0, 1.0),
        Err(PromotionGateRefusal::GainBelowMinimum { .. })
    ));
    assert!(matches!(
        promotion_gate(10.0, f64::NAN),
        Err(PromotionGateRefusal::GainBelowMinimum { .. })
    ));
}

#[test]
fn measurement_from_another_context_is_ignored_and_the_existing_choice_stands() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let prefill = context(GenerationPhase::Prefill, 1, 512);
    let store = store_with(&[
        record(&registry_identity("slow"), &prefill, 10.0),
        record(&registry_identity("fast"), &prefill, 1.0),
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    assert!(matches!(outcome.basis, MeasuredRegistryBasis::Kept(_)));
}

#[test]
fn stale_measurement_of_the_faster_candidate_is_not_used() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let mut stale = record(&registry_identity("fast"), &decode_key(), 8.0);
    stale.freshness = BenchmarkFreshness::Stale {
        reason: BenchmarkStalenessReason::DriverChanged,
    };
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        stale,
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    match outcome.basis {
        MeasuredRegistryBasis::Measured(selection) => {
            assert_eq!(selection.chosen, registry_identity("slow"));
        }
        other => panic!("expected the measured ranking to keep slow, got {other:?}"),
    }
}

#[test]
fn untrusted_faster_candidate_is_never_chosen() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        record(&registry_identity("fast"), &decode_key(), 8.0),
    ]);
    let trust = trust_all(&["slow"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    match outcome.basis {
        MeasuredRegistryBasis::Measured(selection) => assert_eq!(
            verdict_of(&selection, &registry_identity("fast")),
            CandidateVerdict::Excluded(KernelSelectionExclusionReason::TrustDenied)
        ),
        other => panic!("expected a measured ranking, got {other:?}"),
    }
}

#[test]
fn faster_candidate_without_an_active_prepared_generation_is_not_chosen() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, false)]);
    let store = store_with(&[
        record(&registry_identity("slow"), &decode_key(), 10.0),
        record(&registry_identity("fast"), &decode_key(), 8.0),
    ]);
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    match outcome.basis {
        MeasuredRegistryBasis::Measured(selection) => assert_eq!(
            verdict_of(&selection, &registry_identity("fast")),
            CandidateVerdict::Excluded(KernelSelectionExclusionReason::PreparedKernelUnavailable)
        ),
        other => panic!("expected a measured ranking, got {other:?}"),
    }
}

#[test]
fn without_any_exact_evidence_the_existing_choice_stands_with_its_reason() {
    let registry = registry_with(&[("slow", 1, true), ("fast", 2, true)]);
    let store = MeasurementStore::new();
    let trust = trust_all(&["slow", "fast"]);
    let outcome =
        select_with(&registry, &store, &trust, &measured_options()).expect("selection succeeds");
    assert_eq!(selected_name(&outcome.selection), "slow");
    assert_eq!(
        outcome.basis,
        MeasuredRegistryBasis::Kept(MeasuredFallbackReason::Refused(
            MeasuredSelectionRefusal::NoEligibleCandidate
        ))
    );
}

#[test]
fn enabled_selection_on_an_empty_registry_keeps_the_existing_error() {
    let registry = KernelRegistry::new();
    let store = MeasurementStore::new();
    let trust = BTreeMap::new();
    let existing = registry.select(&registry_request());
    let outcome = select_with(&registry, &store, &trust, &measured_options());
    assert_eq!(outcome.err(), existing.err());
}

/// An external kernel named to sort before the built-in, with the better
/// fallback rank: the hardest case for "preparing changes nothing".
fn registry_with_external(rank: u32) -> (KernelRegistry, KernelId) {
    let mut registry = registry_with(&[("builtin", 5, true)]);
    let external = registry_kernel("aaa-external");
    let mut advertisement = KernelAdvertisement::new(external.clone());
    advertisement
        .performance_hints
        .insert("fallback-rank".into(), rank.to_string());
    advertisement
        .devices
        .insert(crate::DeviceBinding::new(crate::DeviceId::new("cpu-0")));
    registry
        .register_external_advertisement(advertisement)
        .expect("external kernel registers");
    (registry, external)
}

fn bound_request(provider: &str) -> KernelSelectionRequest {
    let mut request = registry_request();
    request.affinity = request
        .affinity
        .with_provider(ProviderBinding::new(provider));
    request
}

fn served(registry: &KernelRegistry, request: &KernelSelectionRequest) -> String {
    let selection = registry.select(request).expect("a kernel serves");
    selection.selected.expect("selected").kernel.name
}

fn refused(
    registry: &KernelRegistry,
    request: &KernelSelectionRequest,
) -> KernelCandidateRejection {
    match registry.select(request) {
        Err(KernelRegistryError::CandidateIncompatible { reason }) => reason,
        other => panic!("not refused: {other:?}"),
    }
}

/// The Kernel "own" of the Provider "cpu", ranked 5, and "foreign" of the
/// Provider "other", ranked `foreign_rank`, each on one Device.
fn registry_of_two_providers(foreign_rank: &str) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    for (name, provider, rank) in [("own", "cpu", "5"), ("foreign", "other", foreign_rank)] {
        let mut kernel = registry_kernel(name);
        kernel.provider = ProviderBinding::new(provider);
        let mut advertisement = KernelAdvertisement::new(kernel);
        advertisement
            .performance_hints
            .insert("fallback-rank".into(), rank.into());
        advertisement
            .devices
            .insert(crate::DeviceBinding::new(crate::DeviceId::new(format!(
                "{provider}-0"
            ))));
        advertisement.supported_dtypes.insert(
            crate::TensorRole::Input,
            [crate::ComputeDType::Float32].into(),
        );
        registry
            .register_fixture_advertisement(advertisement)
            .expect("registers");
    }
    registry
}

/// The baseline: work that is bound nowhere takes the best rank.
#[test]
fn a_request_bound_to_no_provider_ranks_every_provider() {
    let registry = registry_of_two_providers("0");
    assert_eq!(served(&registry, &registry_request()), "foreign");
}

#[test]
fn a_better_ranked_kernel_of_another_provider_is_listed_and_not_selected() {
    let registry = registry_of_two_providers("0");
    let request = bound_request("cpu");
    let selection = registry.select(&request).expect("a kernel serves");
    assert_eq!(selection.selected.expect("selected").kernel.name, "own");
    // Nothing falls back to it either.
    assert!(selection.fallback_chain.is_empty());
    let listed: BTreeMap<_, _> = registry
        .candidates(&request)
        .into_iter()
        .map(|candidate| {
            let compatible = candidate.compatible;
            (
                candidate.kernel.name,
                (compatible, candidate.rejection_reason),
            )
        })
        .collect();
    assert_eq!(
        listed,
        BTreeMap::from([
            ("own".to_owned(), (true, None)),
            (
                "foreign".to_owned(),
                (
                    false,
                    Some(KernelCandidateRejection::ResourceAffinityConflict)
                )
            ),
        ])
    );
}

/// Being measured faster, which promotes it over a better rank for work that
/// is bound nowhere, does not bring it back.
#[test]
fn a_faster_measured_kernel_of_another_provider_is_not_promoted() {
    let mut registry = registry_of_two_providers("9");
    let mut allocator = crate::PreparedKernelIdAllocator::default();
    let kernels: Vec<KernelId> = registry
        .candidates(&registry_request())
        .into_iter()
        .map(|candidate| candidate.kernel)
        .collect();
    let mut records = Vec::new();
    let mut trust = BTreeMap::new();
    for kernel in &kernels {
        let mut prepared = crate::PreparedKernel::new(
            allocator.allocate(),
            kernel.clone(),
            crate::CompiledKernelArtifactId::from_digest(format!("digest-{}", kernel.name)),
            kernel.provider.clone(),
            crate::DeviceBinding::new(crate::DeviceId::new(format!(
                "{}-0",
                kernel.provider.as_str()
            ))),
            crate::PreparedKernelGeneration::new(1),
        );
        prepared.mark_ready().expect("ready");
        let id = prepared.id;
        registry.register_prepared_kernel(prepared);
        registry.promote_generation(kernel, id).expect("promotes");
        let identity = CandidateIdentity {
            kernel: kernel.clone(),
            provider: kernel.provider.clone(),
            ..registry_identity(&kernel.name)
        };
        let mean = if kernel.name == "foreign" { 1.0 } else { 9.0 };
        records.push(record(&identity, &decode_key(), mean));
        trust.insert(identity, Trust::Trusted);
    }
    let store = store_with(&records);
    let (key, current, options) = (decode_key(), provenance(), measured_options());
    let evidence = MeasuredRegistryEvidence {
        store: &store,
        context: &key,
        current: &current,
        options: &options,
        trust: &trust,
    };
    let chosen = |request: &KernelSelectionRequest| {
        let outcome = registry
            .select_with_measured_evidence(request, &evidence)
            .expect("a kernel serves");
        selected_name(&outcome.selection)
    };
    assert_eq!(chosen(&registry_request()), "foreign");
    assert_eq!(chosen(&bound_request("cpu")), "own");
}

/// The reason is what the bound Provider's own Kernel lacks.
#[test]
fn another_providers_kernel_never_names_why_a_selection_failed() {
    let registry = registry_of_two_providers("0");
    for provider in ["cpu", "other"] {
        let mut request = bound_request(provider);
        request
            .dtype_requirements
            .insert(crate::ComputeDType::SInt8);
        assert_eq!(
            refused(&registry, &request),
            KernelCandidateRejection::DTypeUnsupported
        );
    }
}

/// A memory class the Kernel does not take excludes it before ranks count.
#[test]
fn a_better_ranked_kernel_without_the_memory_class_is_not_selected() {
    let mut registry = KernelRegistry::new();
    for (name, class, rank) in [
        ("host", KernelMemoryClass::Host, "0"),
        ("device", KernelMemoryClass::Device, "5"),
    ] {
        let mut advertisement = KernelAdvertisement::new(registry_kernel(name));
        advertisement
            .performance_hints
            .insert("fallback-rank".into(), rank.into());
        advertisement.memory_classes.insert(class);
        registry
            .register_fixture_advertisement(advertisement)
            .expect("registers");
    }
    let asking = |class: KernelMemoryClass| {
        let mut request = registry_request();
        request.memory_class_requirements.insert(class);
        request
    };
    assert_eq!(served(&registry, &registry_request()), "host");
    assert_eq!(
        served(&registry, &asking(KernelMemoryClass::Device)),
        "device"
    );
    assert_eq!(
        refused(&registry, &asking(KernelMemoryClass::Unified)),
        KernelCandidateRejection::MemoryClassUnsupported
    );
}

#[test]
fn a_kernel_on_another_device_is_not_selected() {
    let registry = registry_of_two_providers("0");
    let on = |device: &str| {
        let mut request = bound_request("cpu");
        request.affinity = request
            .affinity
            .with_device(crate::DeviceBinding::new(crate::DeviceId::new(device)));
        request
    };
    assert_eq!(served(&registry, &on("cpu-0")), "own");
    assert_eq!(
        refused(&registry, &on("cpu-1")),
        KernelCandidateRejection::ResourceAffinityConflict
    );
}

/// Decision on issue #763 (recorded by the tech lead under the owner's
/// delegation, not ratified by the owner): a request bound to a Provider that
/// has no Kernel for the operator is refused with `ResourceAffinityConflict`.
/// It is never served by a Kernel of another Provider, even a better-ranked
/// one (fail closed, no fallback to another Provider's built-in kernels).
#[test]
fn a_request_bound_to_a_provider_without_a_kernel_is_refused_not_served_elsewhere() {
    let registry = registry_of_two_providers("0");
    assert_eq!(served(&registry, &bound_request("cpu")), "own");
    assert_eq!(served(&registry, &bound_request("other")), "foreign");
    assert_eq!(
        refused(&registry, &bound_request("third")),
        KernelCandidateRejection::ResourceAffinityConflict
    );
}

#[test]
fn an_external_kernel_is_not_selected_without_a_pin() {
    let (registry, external) = registry_with_external(0);
    assert_eq!(served(&registry, &bound_request("cpu")), "builtin");
    assert!(!registry.is_pinned(&external));
    assert!(
        registry
            .selectable_entries()
            .all(|entry| entry.advertisement.id != external)
    );
}

#[test]
fn a_pinned_kernel_leads_only_for_its_own_provider_and_device() {
    let (mut registry, external) = registry_with_external(0);
    let before = registry.revision();
    registry.pin_kernel(&external).expect("pins");
    assert_ne!(registry.revision(), before, "cached plans are redone");
    assert_eq!(served(&registry, &bound_request("cpu")), "aaa-external");
    assert_eq!(served(&registry, &registry_request()), "builtin");
    assert_eq!(
        refused(&registry, &bound_request("other")),
        KernelCandidateRejection::ResourceAffinityConflict
    );
    let mut elsewhere = bound_request("cpu");
    elsewhere.affinity = elsewhere
        .affinity
        .with_device(crate::DeviceBinding::new(crate::DeviceId::new("cpu-1")));
    assert_eq!(served(&registry, &elsewhere), "builtin");
}

#[test]
fn a_pin_outranks_a_better_ranked_built_in() {
    let (mut registry, external) = registry_with_external(9);
    registry.pin_kernel(&external).expect("pins");
    assert_eq!(served(&registry, &bound_request("cpu")), "aaa-external");
}

#[test]
fn a_revoked_pin_returns_selection_to_the_built_in() {
    let (mut registry, external) = registry_with_external(0);
    registry.pin_kernel(&external).expect("pins");
    registry.revoke_kernel(&external, "revoked by test");
    assert_eq!(served(&registry, &bound_request("cpu")), "builtin");
    assert!(registry.pin_kernel(&external).is_err());
}

#[test]
fn only_an_external_kernel_can_be_pinned_or_registered_once() {
    let (mut registry, external) = registry_with_external(0);
    assert!(registry.pin_kernel(&registry_kernel("builtin")).is_err());
    for known in ["builtin", "aaa-external"] {
        assert!(
            registry
                .register_external_advertisement(KernelAdvertisement::new(registry_kernel(known)))
                .is_err(),
            "{known}"
        );
    }
    // The refused registration did not hold the built-in back.
    assert_eq!(served(&registry, &bound_request("cpu")), "builtin");
    assert!(!registry.is_pinned(&external));
}

#[test]
fn measured_selection_keeps_a_pinned_kernel() {
    let (mut registry, external) = registry_with_external(0);
    registry.pin_kernel(&external).expect("pins");
    let key = decode_key();
    let (store, current) = (MeasurementStore::default(), provenance());
    let (options, trust) = (measured_options(), trust_all(&["builtin", "aaa-external"]));
    let evidence = MeasuredRegistryEvidence {
        store: &store,
        context: &key,
        current: &current,
        options: &options,
        trust: &trust,
    };
    let outcome = registry
        .select_with_measured_evidence(&bound_request("cpu"), &evidence)
        .expect("selects");
    assert!(
        format!("{:?}", outcome.basis).contains("Pinned"),
        "{:?}",
        outcome.basis
    );
}

fn served_under(registry: &KernelRegistry, pins: &crate::KernelPinSet) -> String {
    let selection = registry
        .select_under(&bound_request("cpu"), pins)
        .expect("a kernel serves");
    selection.selected.expect("selected").kernel.name
}

#[test]
fn the_same_pins_keep_one_identity() {
    let (mut registry, first) = registry_with_external(0);
    let second = registry_kernel("external-next");
    registry
        .register_external_advertisement(KernelAdvertisement::new(second.clone()))
        .expect("registers");
    let empty = registry.pins().clone();
    assert_eq!(empty.id(), crate::KernelPinSetId::default());
    let mut seen = Vec::new();
    for _ in 0..3 {
        registry.pin_kernel(&first).expect("pins");
        seen.push(registry.pins().id());
        registry
            .swap_pins(std::slice::from_ref(&first), std::slice::from_ref(&second))
            .expect("swaps");
        seen.push(registry.pins().id());
        registry
            .swap_pins(std::slice::from_ref(&second), &[])
            .expect("unpins");
        assert_eq!(registry.pins(), &empty);
    }
    assert_eq!(seen, seen[..2].repeat(3));
    assert_ne!(seen[0], seen[1]);
    assert!(!seen.contains(&empty.id()));
    // The empty set and the two others.
    assert_eq!(registry.pin_sets.len(), 3);
}

#[test]
fn a_pin_set_is_forgotten_only_once_nobody_holds_it() {
    let (mut registry, external) = registry_with_external(0);
    registry.pin_kernel(&external).expect("pins");
    let held = registry.pins().clone();
    // The empty set was replaced; this one is in force.
    let empty = crate::KernelPinSetId::default();
    assert_eq!(registry.drop_unheld_pin_sets(), [empty]);
    registry
        .swap_pins(std::slice::from_ref(&external), &[])
        .expect("unpins");
    assert!(registry.drop_unheld_pin_sets().is_empty(), "held");
    assert_eq!(registry.old_pin_set_holders(&external), Some(1));
    let id = held.id();
    drop(held);
    assert_eq!(registry.drop_unheld_pin_sets(), [id]);
    assert_eq!(registry.old_pin_set_holders(&external), None);
    // The same pins again are another set: nothing keyed on the old id applies.
    registry.pin_kernel(&external).expect("pins");
    assert_ne!(registry.pins().id(), id);
}

#[test]
fn the_empty_pin_set_is_forgotten_like_another() {
    let (mut registry, external) = registry_with_external(0);
    let empty = crate::KernelPinSetId::default();
    let held = registry.pins().clone();
    assert!(registry.drop_unheld_pin_sets().is_empty(), "in force");
    for held in [Some(held), None] {
        registry.pin_kernel(&external).expect("pins");
        assert_eq!(registry.old_pin_set_count(), 1);
        if let Some(held) = held {
            assert!(registry.drop_unheld_pin_sets().is_empty(), "held");
            drop(held);
        }
        assert_eq!(registry.drop_unheld_pin_sets(), [empty]);
        assert_eq!(registry.old_pin_set_count(), 0);
        registry
            .swap_pins(std::slice::from_ref(&external), &[])
            .expect("unpins");
        assert_eq!(registry.pins().id(), empty);
    }
}

#[test]
fn a_held_pin_set_selects_what_it_held_until_a_revocation() {
    let (mut registry, external) = registry_with_external(0);
    let bound = registry.bound_revision();
    let without = registry.pins().clone();
    registry.pin_kernel(&external).expect("pins");
    let with = registry.pins().clone();
    assert_eq!(served_under(&registry, &without), "builtin");
    registry
        .swap_pins(std::slice::from_ref(&external), &[])
        .expect("unpins");
    assert_eq!(served_under(&registry, &with), "aaa-external");
    // Neither a pin nor a kernel that serves only if pinned binds a value anew.
    assert_eq!(registry.bound_revision(), bound);
    assert_eq!(registry.revocation_epoch(), 0);

    registry.revoke_kernel(&external, "revoked by test");
    assert_eq!(served_under(&registry, &with), "builtin");
    assert_eq!(registry.revocation_epoch(), 1);
    assert_ne!(registry.bound_revision(), bound);
}
