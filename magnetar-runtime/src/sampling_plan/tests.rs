//! Tests for the sampling plan contract.
//!
//! Kept in its own file so coverage tooling classifies it as test source.
//! The conformance tests compare the Reference executor with the simulated
//! Device token by token, and the per-processor tests compare their processed
//! scores bit for bit, including inputs with exact ties.

use super::*;
use crate::sampling::{
    SamplingError, SamplingFinishHint, SamplingRequest, SamplingRequestId, select_next_token,
};
use crate::{
    ModelDigest, TokenIdRange, TokenizerArtifactId, TokenizerFamily, TokenizerId,
    TokenizerMetadata, TokenizerRevision,
};

const VOCAB: usize = 97;

fn all_processors() -> ProviderSamplingCapability {
    ProviderSamplingCapability::new(REFERENCE_PROCESSORS, true)
}

fn opted_in(request: SamplingPlanRequest) -> SamplingPlanRequest {
    SamplingPlanRequest {
        opt_in: DeviceSamplingOptIn::On,
        ..request
    }
}

fn parameters() -> GenerationParameters {
    GenerationParameters::default()
}

/// Deterministic logits in [-4, 4) for one step of a scripted stream.
fn logits_for(script_seed: u64, step_index: u64, vocab: usize) -> Vec<f32> {
    let mut state = script_seed ^ step_index.wrapping_mul(0x5170_c1b7_2722_0a95);
    (0..vocab)
        .map(|_| {
            let bits = splitmix64(&mut state);
            (bits >> 40) as f32 / (1_u64 << 24) as f32 * 8.0 - 4.0
        })
        .collect()
}

/// A step with no threaded RNG state, so its draw uses `seed` and `step_index`.
fn step<'a>(logits: &'a [f32], step_index: u64, history: &'a [TokenId]) -> SamplingStep<'a> {
    SamplingStep {
        logits,
        step_index,
        token_history: history,
        rng_state: None,
    }
}

fn reference(chain: SamplingChain) -> ReferencePlan {
    ReferencePlan {
        chain,
        reason: ReferenceReason::DeviceSamplingNotOptedIn,
    }
}

fn device(chain: SamplingChain) -> DevicePlan {
    DevicePlan { chain }
}

fn bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|score| score.to_bits()).collect()
}

fn finite_indices(scores: &[f32]) -> Vec<usize> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, _)| index)
        .collect()
}

fn chain_for(
    processors: Vec<LogitsProcessorKind>,
    parameters: GenerationParameters,
    seed: u64,
) -> SamplingChain {
    SamplingChain::new(processors, parameters, seed)
}

#[test]
fn default_request_is_opted_out_reference_plan() {
    let request = SamplingPlanRequest::new(
        vec![LogitsProcessorKind::Temperature, LogitsProcessorKind::TopK],
        parameters(),
        7,
    );
    let plan = plan_sampling(&request, &all_processors()).expect("opted-out plan");
    match plan {
        SamplingPlan::Reference(reference) => {
            assert_eq!(reference.reason, ReferenceReason::DeviceSamplingNotOptedIn);
            assert_eq!(reference.chain.processors, request.chain.processors);
        }
        SamplingPlan::Device(_) => panic!("device sampling must be off by default"),
    }
}

#[test]
fn opted_in_full_support_plans_device_and_preserves_request_order() {
    let processors = vec![
        LogitsProcessorKind::TopP,
        LogitsProcessorKind::BannedTokenMask,
        LogitsProcessorKind::Temperature,
        LogitsProcessorKind::TopK,
    ];
    let request = opted_in(SamplingPlanRequest::new(
        processors.clone(),
        parameters(),
        3,
    ));
    match plan_sampling(&request, &all_processors()).expect("device plan") {
        SamplingPlan::Device(plan) => {
            assert_eq!(plan.chain.processors, processors);
            assert_eq!(plan.chain.seed, 3);
        }
        SamplingPlan::Reference(_) => panic!("fully supported request must plan on Device"),
    }
}

#[test]
fn unsupported_processor_is_rejected_before_the_request_starts() {
    let capability = ProviderSamplingCapability::new(
        REFERENCE_PROCESSORS
            .into_iter()
            .filter(|kind| *kind != LogitsProcessorKind::TopP),
        true,
    );
    let request = opted_in(SamplingPlanRequest::new(
        vec![
            LogitsProcessorKind::Temperature,
            LogitsProcessorKind::TopK,
            LogitsProcessorKind::TopP,
        ],
        parameters(),
        1,
    ));
    assert_eq!(
        plan_sampling(&request, &capability).unwrap_err(),
        SamplingPlanError::UnsupportedOnDevice {
            processor: LogitsProcessorKind::TopP,
            position: 2,
        }
    );
}

#[test]
fn allowed_fallback_runs_reference_and_records_the_reason() {
    let capability = ProviderSamplingCapability::new([LogitsProcessorKind::Temperature], true);
    let request = SamplingPlanRequest {
        fallback: FallbackPolicy::AllowReference,
        ..opted_in(SamplingPlanRequest::new(
            vec![
                LogitsProcessorKind::Temperature,
                LogitsProcessorKind::RepetitionPenalty,
            ],
            parameters(),
            1,
        ))
    };
    match plan_sampling(&request, &capability).expect("allowed fallback") {
        SamplingPlan::Reference(plan) => assert_eq!(
            plan.reason,
            ReferenceReason::UnsupportedOnDevice {
                processor: LogitsProcessorKind::RepetitionPenalty,
                position: 1,
            }
        ),
        SamplingPlan::Device(_) => panic!("unsupported processor must not plan on Device"),
    }
}

#[test]
fn stochastic_selection_unsupported_rejects_or_falls_back_by_policy() {
    let greedy_only = ProviderSamplingCapability::new(REFERENCE_PROCESSORS, false);
    let stochastic = opted_in(SamplingPlanRequest::new(
        vec![LogitsProcessorKind::Temperature],
        parameters(),
        1,
    ));
    assert_eq!(
        plan_sampling(&stochastic, &greedy_only).unwrap_err(),
        SamplingPlanError::StochasticSelectionUnsupported
    );
    let allowed = SamplingPlanRequest {
        fallback: FallbackPolicy::AllowReference,
        ..stochastic.clone()
    };
    assert!(matches!(
        plan_sampling(&allowed, &greedy_only),
        Ok(SamplingPlan::Reference(ReferencePlan {
            reason: ReferenceReason::StochasticSelectionUnsupported,
            ..
        }))
    ));
    let greedy = opted_in(SamplingPlanRequest::new(
        vec![LogitsProcessorKind::Temperature],
        GenerationParameters {
            greedy: true,
            ..parameters()
        },
        1,
    ));
    assert!(matches!(
        plan_sampling(&greedy, &greedy_only),
        Ok(SamplingPlan::Device(_))
    ));
}

#[test]
fn processor_without_reference_implementation_is_rejected_even_when_opted_out() {
    let request = SamplingPlanRequest {
        fallback: FallbackPolicy::AllowReference,
        ..SamplingPlanRequest::new(vec![LogitsProcessorKind::TypicalP], parameters(), 1)
    };
    assert_eq!(
        plan_sampling(&request, &all_processors()).unwrap_err(),
        SamplingPlanError::NoReferenceImplementation {
            processor: LogitsProcessorKind::TypicalP,
            position: 0,
        }
    );
}

#[test]
fn invalid_parameters_are_rejected_by_the_planner() {
    let cases = [
        GenerationParameters {
            temperature: f32::NAN,
            ..parameters()
        },
        GenerationParameters {
            top_k: Some(0),
            ..parameters()
        },
        GenerationParameters {
            top_p: Some(0.0),
            ..parameters()
        },
        GenerationParameters {
            repetition_penalty: Some(0.0),
            ..parameters()
        },
        GenerationParameters {
            presence_penalty: Some(-1.0),
            ..parameters()
        },
    ];
    for parameters in cases {
        let request = opted_in(SamplingPlanRequest::new(Vec::new(), parameters, 1));
        assert!(
            matches!(
                plan_sampling(&request, &all_processors()),
                Err(SamplingPlanError::InvalidRequest { .. })
            ),
            "invalid parameters must be rejected"
        );
    }
}

#[test]
fn processor_order_changes_the_result_and_the_planner_keeps_it() {
    // Presence subtracts, temperature divides: the two orders are not equal.
    let history = [0_u32];
    let logits = [2.0_f32, 1.0];
    let parameters = GenerationParameters {
        temperature: 2.0,
        presence_penalty: Some(1.0),
        ..parameters()
    };
    let presence_first = chain_for(
        vec![
            LogitsProcessorKind::PresencePenalty,
            LogitsProcessorKind::Temperature,
        ],
        parameters.clone(),
        1,
    );
    let temperature_first = chain_for(
        vec![
            LogitsProcessorKind::Temperature,
            LogitsProcessorKind::PresencePenalty,
        ],
        parameters.clone(),
        1,
    );
    let probe = step(&logits, 0, &history);
    let a = reference_scores(&presence_first, &probe).expect("scores");
    let b = reference_scores(&temperature_first, &probe).expect("scores");
    assert_ne!(bits(&a), bits(&b), "non-commuting processors must differ");
    assert_eq!(a, vec![0.5, 0.5]);
    assert_eq!(b, vec![0.0, 0.5]);

    for processors in [
        vec![
            LogitsProcessorKind::PresencePenalty,
            LogitsProcessorKind::Temperature,
        ],
        vec![
            LogitsProcessorKind::Temperature,
            LogitsProcessorKind::PresencePenalty,
        ],
    ] {
        let request = opted_in(SamplingPlanRequest::new(
            processors.clone(),
            parameters.clone(),
            1,
        ));
        match plan_sampling(&request, &all_processors()).expect("plan") {
            SamplingPlan::Device(plan) => assert_eq!(plan.chain.processors, processors),
            SamplingPlan::Reference(_) => panic!("expected device plan"),
        }
    }
}

#[test]
fn seeded_draws_are_bit_reproducible_and_depend_on_seed() {
    let first: Vec<u64> = (0..64)
        .map(|step| sampling_draw(99, step).to_bits())
        .collect();
    let second: Vec<u64> = (0..64)
        .map(|step| sampling_draw(99, step).to_bits())
        .collect();
    assert_eq!(first, second);
    let other: Vec<u64> = (0..64)
        .map(|step| sampling_draw(100, step).to_bits())
        .collect();
    assert_ne!(first, other);
    for draw in (0..64).map(|step| sampling_draw(99, step)) {
        assert!((0.0..1.0).contains(&draw));
    }
}

#[test]
fn each_step_draws_from_its_own_position_in_the_stream() {
    let mut distinct: Vec<u64> = (0..64)
        .map(|step| sampling_draw(5, step).to_bits())
        .collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 64, "step index must select the draw");
}

fn run_reference(plan: &ReferencePlan, script_seed: u64, steps: u64) -> Vec<TokenId> {
    let mut history = Vec::new();
    for step_index in 0..steps {
        let logits = logits_for(script_seed, step_index, VOCAB);
        let decision = plan
            .decide(&step(&logits, step_index, &history))
            .expect("reference decision");
        history.push(decision.token_id);
    }
    history
}

#[test]
fn seeded_generation_is_bit_reproducible_and_seed_sensitive() {
    let chain = chain_for(
        vec![LogitsProcessorKind::Temperature, LogitsProcessorKind::TopK],
        GenerationParameters {
            temperature: 0.9,
            top_k: Some(12),
            ..parameters()
        },
        21,
    );
    let first = run_reference(&reference(chain.clone()), 8, 48);
    let second = run_reference(&reference(chain.clone()), 8, 48);
    assert_eq!(first, second);
    let mut other_seed = chain;
    other_seed.seed = 22;
    assert_ne!(first, run_reference(&reference(other_seed), 8, 48));
}

fn conformance_chains() -> Vec<SamplingChain> {
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![5],
        minimum_generated_tokens: Some(4),
        mask_stop_tokens_before_minimum: true,
    };
    let mut chains = vec![
        chain_for(
            vec![
                LogitsProcessorKind::BannedTokenMask,
                LogitsProcessorKind::RepetitionPenalty,
                LogitsProcessorKind::Temperature,
                LogitsProcessorKind::TopK,
                LogitsProcessorKind::TopP,
                LogitsProcessorKind::StopTokenMask,
            ],
            GenerationParameters {
                temperature: 0.8,
                top_k: Some(20),
                top_p: Some(0.9),
                repetition_penalty: Some(1.2),
                banned_token_ids: vec![3],
                ..parameters()
            },
            11,
        ),
        chain_for(
            vec![
                LogitsProcessorKind::Temperature,
                LogitsProcessorKind::TopP,
                LogitsProcessorKind::FrequencyPenalty,
                LogitsProcessorKind::PresencePenalty,
                LogitsProcessorKind::TopK,
            ],
            GenerationParameters {
                temperature: 1.3,
                top_p: Some(0.95),
                frequency_penalty: Some(0.3),
                presence_penalty: Some(0.2),
                top_k: Some(8),
                ..parameters()
            },
            12,
        ),
        chain_for(
            vec![
                LogitsProcessorKind::PresencePenalty,
                LogitsProcessorKind::Temperature,
                LogitsProcessorKind::TopP,
            ],
            GenerationParameters {
                temperature: 0.7,
                top_p: Some(0.6),
                presence_penalty: Some(0.5),
                ..parameters()
            },
            13,
        ),
        chain_for(
            vec![
                LogitsProcessorKind::RepetitionPenalty,
                LogitsProcessorKind::TopK,
            ],
            GenerationParameters {
                greedy: true,
                top_k: Some(5),
                repetition_penalty: Some(1.5),
                ..parameters()
            },
            14,
        ),
    ];
    for chain in &mut chains {
        chain.stop = stop.clone();
    }
    chains
}

#[test]
fn device_matches_reference_token_by_token_over_a_seeded_generation() {
    for chain in conformance_chains() {
        let request = opted_in(SamplingPlanRequest {
            chain: chain.clone(),
            opt_in: DeviceSamplingOptIn::Off,
            fallback: FallbackPolicy::Reject,
        });
        let SamplingPlan::Device(device_plan) =
            plan_sampling(&request, &all_processors()).expect("device plan")
        else {
            panic!("supported chain must plan on Device");
        };
        let reference_plan = reference(chain.clone());
        let mut history = Vec::new();
        for step_index in 0..48_u64 {
            let logits = logits_for(31, step_index, VOCAB);
            let probe = step(&logits, step_index, &history);
            let expected = reference_plan.decide(&probe).expect("reference");
            let observed = device_plan.decide(&probe).expect("device");
            assert_eq!(
                observed.decision, expected,
                "token diverged at step {step_index} for {:?}",
                chain.processors
            );
            // `values_transferred` is the simulated Device's declared
            // contract constant, not a measurement (issue #577): this
            // checks the declaration only, not a host round trip.
            assert_eq!(
                observed.values_transferred, 1,
                "the simulated Device declares the token record as its only output"
            );
            history.push(expected.token_id);
        }
    }
}

/// Task 2.2 positive conformance case (`keep-sampling-on-device`), on the
/// change's declared profile (`initial-reference-cpu`: Reference CPU, F32
/// logits, single simulated Device): a seeded multi-step generation whose
/// every step is drawn by the Device plan. At each step the token decision
/// and the draw quality must satisfy the reference profile: the Device plan
/// agrees with the Reference plan and with the production sampler bit for
/// bit -- token, stop kind, threaded RNG state, processed scores and the
/// selected token's probability. Token identity alone would not prove
/// quality: two samplers can pick the same token from different
/// distributions, so the probabilities are compared too, and each
/// probability compared here is the one the implementation's own selection
/// code computed (`StepDecision::selected_probability_bits`, produced by
/// `device_select`'s draw), not a test-side re-computation. The stop kind is
/// compared against production's `finish_hint`, and the loop breaks on a
/// stop decision exactly like the real generation loop terminates, so no
/// post-termination step is checked.
///
/// The task's trace clause -- traces show no full-logit host round trip in
/// decode -- is deliberately NOT asserted here: the host-side
/// [`SamplingStep`] already carries the full logits row and the simulated
/// Device consumes it wholesale (measured: every `device_scores` call reads
/// all row values), so this profile cannot measure a host round trip (issue
/// #577). Task 2.2 stays unticked on that clause.
#[test]
fn seeded_device_generation_satisfies_the_reference_profile_in_decisions_and_quality() {
    /// Seeds of the stochastic runs.
    const SEEDS: [u64; 3] = [7, 42, 0xdead_beef];
    /// Maximum steps per run; the loop breaks earlier on a stop decision.
    const MAX_STEPS: u64 = 48;
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![5],
        minimum_generated_tokens: Some(4),
        mask_stop_tokens_before_minimum: true,
    };
    // Drawn requests: the design's measured checkpoint-defaults shape, and a
    // penalized variant with banned tokens.
    let profiles = [
        GenerationParameters {
            temperature: 0.7,
            top_k: Some(20),
            top_p: Some(0.8),
            repetition_penalty: Some(1.1),
            ..parameters()
        },
        GenerationParameters {
            temperature: 0.9,
            top_k: Some(12),
            top_p: Some(0.95),
            repetition_penalty: Some(1.2),
            frequency_penalty: Some(0.1),
            presence_penalty: Some(0.2),
            banned_token_ids: vec![3, 7],
            ..parameters()
        },
    ];
    let mut steps_run = 0_u64;
    let mut stops = 0_u64;
    for parameters in &profiles {
        for seed in SEEDS {
            let mut request = opted_in(
                SamplingPlanRequest::from_generation_parameters(parameters.clone(), seed)
                    .expect("canonical request"),
            );
            request.chain.stop = stop.clone();
            let SamplingPlan::Device(device_plan) =
                plan_sampling(&request, &all_processors()).expect("device plan")
            else {
                panic!("supported canonical request must plan on Device");
            };
            let reference_plan = reference(request.chain.clone());
            let mut history = Vec::new();
            let mut production_state: Option<SamplingRngState> = None;
            let mut reference_state: Option<SamplingRngState> = None;
            let mut device_state: Option<SamplingRngState> = None;
            for step_index in 0..MAX_STEPS {
                let logits = logits_for(seed, step_index, VOCAB);
                let mut production_request = SamplingRequest::host_scores(
                    SamplingRequestId::new(format!("conformance-{seed}-{step_index}"))
                        .expect("request id"),
                    logits.clone(),
                    parity_tokenizer(),
                );
                production_request.parameters = parameters.clone();
                production_request.stop = stop.clone();
                production_request.rng_seed = Some(seed);
                production_request.rng_state = production_state.clone();
                production_request.step_index = step_index as usize;
                production_request.token_history = history.clone();
                production_request.policy.allow_probability_metadata = true;
                let production =
                    select_next_token(&production_request).expect("production decision");

                let reference_probe = SamplingStep {
                    rng_state: reference_state.as_ref(),
                    ..step(&logits, step_index, &history)
                };
                let reference_decision = reference_plan
                    .decide(&reference_probe)
                    .expect("reference decision");
                let device_probe = SamplingStep {
                    rng_state: device_state.as_ref(),
                    ..step(&logits, step_index, &history)
                };
                let device_report = device_plan.decide(&device_probe).expect("device decision");
                let where_ = format!("seed {seed}, step {step_index}");

                // Token decisions satisfy the reference profile, with the RNG
                // state threaded the way the generation loop threads it.
                assert_eq!(
                    device_report.decision, reference_decision,
                    "device diverged from the Reference plan: {where_}"
                );
                assert_eq!(
                    device_report.decision.token_id, production.selected_token_id,
                    "device diverged from production: {where_}"
                );
                assert_eq!(
                    device_report.decision.updated_rng_state, production.updated_rng_state,
                    "device RNG state diverged from production: {where_}"
                );
                assert!(
                    device_report.decision.updated_rng_state.is_some(),
                    "every step of this generation must be a drawn step: {where_}"
                );
                // Stop-kind parity with production: the planner's stop kind
                // must be exactly what production's finish hint reports.
                let expected_hint = match device_report.decision.stop {
                    None => None,
                    Some(StopKind::EndOfSequence) => Some(SamplingFinishHint::EosCandidate),
                    Some(StopKind::StopToken) => Some(SamplingFinishHint::StopTokenCandidate),
                };
                assert_eq!(
                    production.finish_hint, expected_hint,
                    "stop kind diverged from production's finish hint: {where_}"
                );

                // Quality: the Device kernels reproduce the Reference
                // distribution bit for bit at this step of the generation,
                // history included, so the draw is made from the same
                // probabilities, not merely the same token. The probability
                // compared here is the one each implementation's own
                // selection code computed.
                let device_processed =
                    device_scores(&device_plan.chain, &device_probe).expect("device scores");
                let reference_processed = reference_scores(&reference_plan.chain, &reference_probe)
                    .expect("reference scores");
                assert_eq!(
                    bits(&device_processed),
                    bits(&reference_processed),
                    "processed scores diverged: {where_}"
                );
                let device_probability = device_report
                    .decision
                    .selected_probability_bits
                    .expect("a drawn step reports its draw probability");
                assert_eq!(
                    device_probability,
                    reference_decision
                        .selected_probability_bits
                        .expect("a drawn step reports its draw probability"),
                    "draw probability diverged between Device and Reference: {where_}"
                );
                assert_eq!(
                    device_probability,
                    production
                        .token_probability
                        .expect("probability metadata allowed")
                        .to_bits(),
                    "draw probability diverged from production: {where_}"
                );

                production_state = production.updated_rng_state;
                reference_state = reference_decision.updated_rng_state;
                device_state = device_report.decision.updated_rng_state;
                history.push(device_report.decision.token_id);
                steps_run += 1;
                // The real generation loop terminates on a stop decision;
                // this loop breaks the same way, so no post-termination step
                // is checked.
                if device_report.decision.stop.is_some() {
                    stops += 1;
                    break;
                }
            }
        }
    }
    // Exact counts, so the evidence documented in tasks.md cannot go stale
    // silently: the loop breaks on stop decisions like the real generation
    // loop (fewer steps than the unbroken maximum, no post-termination step
    // checked) and the stop path is exercised.
    assert_eq!(
        steps_run, 160,
        "documented evidence: 160 steps run over the 6 seeded runs"
    );
    assert_eq!(stops, 6, "documented evidence: 6 stop decisions exercised");
    assert!(
        steps_run < profiles.len() as u64 * SEEDS.len() as u64 * MAX_STEPS,
        "the loop must break on stop decisions, not check post-termination steps"
    );
}

#[test]
fn every_processor_matches_reference_bit_for_bit_including_ties() {
    // Repeated values make ties at every cut, the case where an
    // implementation with a different tie rule would diverge.
    let tied = [3.0_f32, 3.0, 1.5, 3.0, 1.5, -2.0, 3.0, f32::NAN, 0.25, 1.5];
    let history = [2_u32, 2, 4, 9];
    for kind in REFERENCE_PROCESSORS {
        let parameters = GenerationParameters {
            temperature: 0.6,
            top_k: Some(3),
            top_p: Some(0.7),
            repetition_penalty: Some(1.4),
            frequency_penalty: Some(0.25),
            presence_penalty: Some(0.5),
            banned_token_ids: vec![6],
            ..parameters()
        };
        let chain = chain_for(vec![kind], parameters, 1);
        let probe = step(&tied, 0, &history);
        let reference_out = reference_scores(&chain, &probe).expect("reference");
        let device_out = device_scores(&chain, &probe).expect("device");
        assert_eq!(bits(&reference_out), bits(&device_out), "{kind:?} diverged");
    }
}

#[test]
fn top_k_keeps_the_lowest_indices_among_ties() {
    let logits = [5.0_f32, 5.0, 5.0, 5.0, 1.0];
    let chain = chain_for(
        vec![LogitsProcessorKind::TopK],
        GenerationParameters {
            top_k: Some(2),
            ..parameters()
        },
        1,
    );
    let probe = step(&logits, 0, &[]);
    assert_eq!(
        finite_indices(&reference_scores(&chain, &probe).unwrap()),
        vec![0, 1]
    );
    assert_eq!(
        finite_indices(&device_scores(&chain, &probe).unwrap()),
        vec![0, 1]
    );
}

#[test]
fn top_p_keeps_the_smallest_prefix_reaching_the_threshold() {
    let logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
    let chain = chain_for(
        vec![LogitsProcessorKind::TopP],
        GenerationParameters {
            top_p: Some(0.7),
            ..parameters()
        },
        1,
    );
    let probe = step(&logits, 0, &[]);
    assert_eq!(
        finite_indices(&reference_scores(&chain, &probe).unwrap()),
        vec![0, 1]
    );
    assert_eq!(
        finite_indices(&device_scores(&chain, &probe).unwrap()),
        vec![0, 1]
    );
}

/// Min-p is refused with production's error class whatever the Device
/// supports, opted in or not, and whether or not the fallback would allow a
/// Reference path. Production rejects it in `validate`, before any step.
#[test]
fn min_p_is_rejected_with_production_s_error_class() {
    let min_p = GenerationParameters {
        temperature: 0.8,
        min_p: Some(0.1),
        ..parameters()
    };
    assert!(matches!(
        SamplingPlanRequest::from_generation_parameters(min_p.clone(), 1),
        Err(SamplingPlanError::MinPUnsupported)
    ));
    let chain = SamplingPlanRequest::new(vec![LogitsProcessorKind::Temperature], min_p, 1);
    for opt_in in [DeviceSamplingOptIn::Off, DeviceSamplingOptIn::On] {
        for fallback in [FallbackPolicy::Reject, FallbackPolicy::AllowReference] {
            let request = SamplingPlanRequest {
                opt_in,
                fallback,
                ..chain.clone()
            };
            assert_eq!(
                plan_sampling(&request, &all_processors()).unwrap_err(),
                SamplingPlanError::MinPUnsupported,
                "opt_in {opt_in:?}, fallback {fallback:?}"
            );
        }
    }
    // A MinP entry in a chain with min-p unset is refused the same way.
    let listed = SamplingPlanRequest {
        chain: chain_for(vec![LogitsProcessorKind::MinP], parameters(), 1),
        ..SamplingPlanRequest::new(Vec::new(), parameters(), 1)
    };
    assert_eq!(
        plan_sampling(&opted_in(listed), &all_processors()).unwrap_err(),
        SamplingPlanError::MinPUnsupported
    );
}

#[test]
fn banned_tokens_are_never_selected() {
    let parameters = GenerationParameters {
        banned_token_ids: vec![2],
        ..parameters()
    };
    let chain = chain_for(vec![LogitsProcessorKind::BannedTokenMask], parameters, 0);
    let plan = reference(chain);
    for seed in 0..64_u64 {
        let logits = logits_for(seed, 0, 4);
        let mut plan = plan.clone();
        plan.chain.seed = seed;
        let decision = plan.decide(&step(&logits, 0, &[])).expect("decision");
        assert_ne!(decision.token_id, 2);
    }
}

/// Production masks stop tokens (only) while `step_index` is below the
/// minimum. EOS is never masked by this rule, so an EOS token stays selectable
/// before the minimum, and the mask follows the step index, not the count of
/// generated tokens.
#[test]
fn stop_tokens_are_masked_by_step_index_and_eos_is_not_masked() {
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![1],
        minimum_generated_tokens: Some(3),
        mask_stop_tokens_before_minimum: true,
    };
    let mut chain = chain_for(
        vec![LogitsProcessorKind::StopTokenMask],
        GenerationParameters {
            greedy: true,
            ..parameters()
        },
        0,
    );
    chain.stop = stop;
    let plan = reference(chain.clone());
    let device_plan = device(chain);

    // Stop token 1 is the best and is masked before the minimum; token 2 wins.
    let logits = [3.0_f32, 4.0, 2.0];
    let early = SamplingStep {
        logits: &logits,
        step_index: 0,
        token_history: &[],
        rng_state: None,
    };
    let decision = plan.decide(&early).expect("early");
    assert_eq!(
        decision.token_id, 0,
        "EOS stays selectable before the minimum"
    );
    assert_eq!(decision.stop, Some(StopKind::EndOfSequence));
    assert_eq!(
        device_plan.decide(&early).expect("device early").decision,
        decision
    );

    // The same logits at the minimum: nothing is masked, the stop token wins.
    let late = SamplingStep {
        step_index: 3,
        ..early
    };
    let decision = plan.decide(&late).expect("late");
    assert_eq!(decision.token_id, 1);
    assert_eq!(decision.stop, Some(StopKind::StopToken));
    assert_eq!(
        device_plan.decide(&late).expect("device late").decision,
        decision
    );

    // EOS is never masked: with EOS best and the stop token absent it is kept.
    let eos_best = [4.0_f32, 1.0, 2.0];
    let decision = plan
        .decide(&SamplingStep {
            logits: &eos_best,
            ..early
        })
        .expect("eos before minimum");
    assert_eq!(decision.token_id, 0);
}

/// Production applies the stop mask before top-k, so with `top_k = 1` the best
/// non-stop token is selected, not nothing. Checked against production itself,
/// on the Reference and the simulated Device, with stop metadata set.
#[test]
fn stop_mask_applies_before_top_k_like_production() {
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![1],
        minimum_generated_tokens: Some(2),
        mask_stop_tokens_before_minimum: true,
    };
    // Stop token 1 is the best; token 2 is the best eligible candidate. The
    // rest is far below both, so the top-k cut is decided by the first two.
    let mut logits = vec![-10.0_f32; VOCAB];
    logits[..4].copy_from_slice(&[0.5, 9.0, 3.0, 2.0]);
    let parameters = GenerationParameters {
        top_k: Some(1),
        ..GenerationParameters::greedy()
    };
    let mut production = SamplingRequest::host_scores(
        SamplingRequestId::new("stop-before-top-k").unwrap(),
        logits.to_vec(),
        parity_tokenizer(),
    );
    production.parameters = parameters.clone();
    production.stop = stop.clone();
    production.step_index = 0;
    let expected = select_next_token(&production)
        .expect("production")
        .selected_token_id;
    assert_eq!(expected, 2);

    let mut request =
        SamplingPlanRequest::from_generation_parameters(parameters, 1).expect("canonical request");
    request.chain.stop = stop;
    let request = opted_in(request);
    let SamplingPlan::Device(device_plan) =
        plan_sampling(&request, &all_processors()).expect("device plan")
    else {
        panic!("supported request must plan on Device");
    };
    let reference_plan = reference(request.chain.clone());
    let probe = step(&logits, 0, &[]);
    assert_eq!(reference_plan.decide(&probe).unwrap().token_id, expected);
    assert_eq!(
        device_plan.decide(&probe).unwrap().decision.token_id,
        expected
    );
}

#[test]
fn non_finite_scores_are_never_selected() {
    let logits = [f32::NAN, f32::INFINITY, 1.0, f32::NEG_INFINITY, 0.5];
    let greedy = chain_for(
        Vec::new(),
        GenerationParameters {
            greedy: true,
            ..parameters()
        },
        0,
    );
    let decision = reference(greedy.clone())
        .decide(&step(&logits, 0, &[]))
        .expect("greedy");
    assert_eq!(decision.token_id, 2);

    let stochastic = chain_for(Vec::new(), parameters(), 4);
    for step_index in 0..32 {
        let token = reference(stochastic.clone())
            .decide(&step(&logits, step_index, &[]))
            .expect("stochastic")
            .token_id;
        assert!(
            token == 2 || token == 4,
            "non-finite token {token} selected"
        );
    }
}

#[test]
fn all_masked_logits_report_no_eligible_token() {
    let logits = [f32::NAN, f32::NEG_INFINITY];
    let chain = chain_for(Vec::new(), parameters(), 1);
    assert_eq!(
        reference(chain.clone())
            .decide(&step(&logits, 0, &[]))
            .unwrap_err(),
        SamplingPlanError::NoEligibleToken
    );
    assert_eq!(
        device(chain).decide(&step(&logits, 0, &[])).unwrap_err(),
        SamplingPlanError::NoEligibleToken
    );
}

// Parity with the production sampler. The planner's canonical request must
// pick the same token, step by step, as `select_next_token` for the same seed,
// step index, logits and token history.

const PARITY_SEEDS: [u64; 8] = [
    1,
    42,
    0xdead_beef,
    7_777,
    0x5eed_0001,
    99,
    12_345,
    u64::MAX / 3,
];
const PARITY_STEPS: u64 = 24;

/// A tokenizer whose token ids are the logits positions, with no special
/// tokens, so the only candidate exclusions are the chain's own.
fn parity_tokenizer() -> TokenizerMetadata {
    TokenizerMetadata {
        id: TokenizerId::new("parity").unwrap(),
        artifact: TokenizerArtifactId::new("parity-tokenizer").unwrap(),
        digest: ModelDigest::sha256(b"parity"),
        family: TokenizerFamily::new("parity").unwrap(),
        revision: TokenizerRevision::new("1.0.0").unwrap(),
        vocabulary_size: VOCAB as u32,
        added_token_count: 0,
        token_id_range: TokenIdRange::new(0, (VOCAB - 1) as u32),
        model_max_length: None,
        special_tokens: Vec::new(),
        additional_special_tokens: Vec::new(),
        byte_fallback: false,
        normalization: None,
        pre_tokenizer: None,
        supports_offsets: false,
        supports_token_type_ids: false,
        supports_browser: false,
    }
}

/// One step of the production sampler, with its RNG state threaded the way the
/// generation loop threads it. `rng_state` is the state the previous step
/// returned (`None` on the first step, or when nothing is threaded, in which
/// case the draw comes from `rng_seed` and the step index). Returns the token
/// and the state to hand to the next step.
fn production_step(
    parameters: &GenerationParameters,
    stop: &SamplingStopMetadata,
    seed: u64,
    step_index: u64,
    logits: &[f32],
    history: &[TokenId],
    rng_state: Option<&SamplingRngState>,
) -> (TokenId, Option<SamplingRngState>) {
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new(format!("parity-{seed}-{step_index}")).unwrap(),
        logits.to_vec(),
        parity_tokenizer(),
    );
    request.parameters = parameters.clone();
    request.stop = stop.clone();
    request.rng_seed = Some(seed);
    request.rng_state = rng_state.cloned();
    request.step_index = step_index as usize;
    request.token_history = history.to_vec();
    let result = select_next_token(&request).expect("production decision");
    (result.selected_token_id, result.updated_rng_state)
}

/// Runs one seeded generation through production, the Reference plan and the
/// simulated Device, threading each one's RNG state into its own next step.
/// At every step the tokens and the threaded RNG states must agree exactly.
/// Returns the number of steps checked.
fn assert_threaded_parity(
    parameters: &GenerationParameters,
    seed: u64,
    steps: u64,
    logits_for_step: impl Fn(u64) -> Vec<f32>,
) -> u64 {
    assert_threaded_parity_with_stop(
        parameters,
        &SamplingStopMetadata::default(),
        seed,
        steps,
        logits_for_step,
    )
}

/// [`assert_threaded_parity`] with stop metadata on both sides.
fn assert_threaded_parity_with_stop(
    parameters: &GenerationParameters,
    stop: &SamplingStopMetadata,
    seed: u64,
    steps: u64,
    logits_for_step: impl Fn(u64) -> Vec<f32>,
) -> u64 {
    let mut request = opted_in(
        SamplingPlanRequest::from_generation_parameters(parameters.clone(), seed)
            .expect("canonical request"),
    );
    request.chain.stop = stop.clone();
    let SamplingPlan::Device(device_plan) =
        plan_sampling(&request, &all_processors()).expect("device plan")
    else {
        panic!("supported canonical request must plan on Device");
    };
    let reference_plan = reference(request.chain.clone());
    let mut history = Vec::new();
    let mut production_state: Option<SamplingRngState> = None;
    let mut reference_state: Option<SamplingRngState> = None;
    let mut device_state: Option<SamplingRngState> = None;
    for step_index in 0..steps {
        let logits = logits_for_step(step_index);
        let (expected, next_production) = production_step(
            parameters,
            stop,
            seed,
            step_index,
            &logits,
            &history,
            production_state.as_ref(),
        );
        let reference_probe = SamplingStep {
            rng_state: reference_state.as_ref(),
            ..step(&logits, step_index, &history)
        };
        let reference_decision = reference_plan
            .decide(&reference_probe)
            .expect("reference decision");
        let device_probe = SamplingStep {
            rng_state: device_state.as_ref(),
            ..step(&logits, step_index, &history)
        };
        let device_decision = device_plan
            .decide(&device_probe)
            .expect("device decision")
            .decision;
        assert_eq!(
            reference_decision.token_id, expected,
            "reference diverged from production: seed {seed}, step {step_index}, {parameters:?}"
        );
        assert_eq!(
            device_decision.token_id, expected,
            "device diverged from production: seed {seed}, step {step_index}, {parameters:?}"
        );
        assert_eq!(
            reference_decision.updated_rng_state, next_production,
            "reference RNG state diverged from production: seed {seed}, step {step_index}, {parameters:?}"
        );
        assert_eq!(
            device_decision.updated_rng_state, next_production,
            "device RNG state diverged from production: seed {seed}, step {step_index}, {parameters:?}"
        );
        production_state = next_production;
        reference_state = reference_decision.updated_rng_state;
        device_state = device_decision.updated_rng_state;
        history.push(expected);
    }
    steps
}

/// Two candidates with equal probability (tokens 5 and 9), every other token
/// masked. Production's cumulative order puts token 5 first.
fn two_equal_candidates() -> Vec<f32> {
    let mut logits = vec![f32::NEG_INFINITY; VOCAB];
    logits[5] = 0.0;
    logits[9] = 0.0;
    logits
}

/// One dominant candidate (token 2 at 6.0) over a tail that falls away.
fn skewed_distribution() -> Vec<f32> {
    (0..VOCAB)
        .map(|index| {
            if index == 2 {
                6.0
            } else {
                -(index as f32) * 0.25
            }
        })
        .collect()
}

/// Parameter sets the production sampler accepts. It rejects min-p and
/// typical-p, so neither can take part in a parity check.
fn parity_parameters() -> Vec<GenerationParameters> {
    let sampled = |temperature: f32| GenerationParameters {
        temperature,
        sampling_enabled: true,
        ..parameters()
    };
    vec![
        sampled(0.8),
        GenerationParameters {
            top_k: Some(8),
            ..sampled(0.7)
        },
        GenerationParameters {
            top_p: Some(0.9),
            ..sampled(1.0)
        },
        GenerationParameters {
            top_k: Some(16),
            top_p: Some(0.8),
            ..sampled(0.9)
        },
        GenerationParameters {
            top_k: Some(12),
            top_p: Some(0.95),
            repetition_penalty: Some(1.2),
            frequency_penalty: Some(0.1),
            presence_penalty: Some(0.2),
            banned_token_ids: vec![3, 7],
            ..sampled(0.8)
        },
        GenerationParameters {
            top_k: Some(5),
            ..sampled(0.0)
        },
    ]
}

#[test]
fn canonical_request_matches_the_production_sampler_over_seeded_runs() {
    // Multi-step stochastic runs with the RNG state threaded through all three
    // paths. Greedy parameter sets return no state, so they check that too.
    let mut decisions = 0;
    for seed in PARITY_SEEDS {
        for parameters in parity_parameters() {
            decisions += assert_threaded_parity(&parameters, seed, PARITY_STEPS, |step_index| {
                logits_for(seed, step_index, VOCAB)
            });
        }
    }
    assert_eq!(
        decisions,
        PARITY_SEEDS.len() as u64 * parity_parameters().len() as u64 * PARITY_STEPS
    );
}

/// The stop-token case of the threaded parity check: stop and EOS tokens are
/// boosted so they are often the best candidate, and the stop mask is active
/// for the first steps. Every seed and every chain must agree with production
/// token by token, with the RNG state threaded through both.
#[test]
fn threaded_parity_includes_stop_tokens_over_seeds_and_chains() {
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![5, 11],
        minimum_generated_tokens: Some(6),
        mask_stop_tokens_before_minimum: true,
    };
    let mut decisions = 0;
    for seed in PARITY_SEEDS {
        for parameters in parity_parameters() {
            decisions += assert_threaded_parity_with_stop(
                &parameters,
                &stop,
                seed,
                PARITY_STEPS,
                |step_index| {
                    let mut logits = logits_for(seed, step_index, VOCAB);
                    for boosted in [0_usize, 5, 11] {
                        logits[boosted] += 3.0;
                    }
                    logits
                },
            );
        }
    }
    assert_eq!(
        decisions,
        PARITY_SEEDS.len() as u64 * parity_parameters().len() as u64 * PARITY_STEPS
    );
}

#[test]
fn threaded_rng_matches_production_on_equal_and_skewed_distributions() {
    let stochastic = GenerationParameters {
        temperature: 1.0,
        sampling_enabled: true,
        ..parameters()
    };
    let truncated = GenerationParameters {
        top_k: Some(4),
        ..stochastic.clone()
    };
    for seed in [1_u64, 2, 3, 42, 0xdead_beef] {
        for parameters in [stochastic.clone(), truncated.clone()] {
            assert_threaded_parity(&parameters, seed, 16, |_| two_equal_candidates());
            assert_threaded_parity(&parameters, seed, 16, |_| skewed_distribution());
        }
    }
}

#[test]
fn two_equal_candidates_follow_the_threaded_stream_across_steps() {
    // Seed 1, two candidates at probability 0.5 each. Production's draw at
    // step 1, continuing the threaded stream, is 0.9710 and selects token 9.
    // Restarting from `seed` and the step index draws `sampling_draw(1, 1)`,
    // 0.2195, and selects token 5. The planner must match production, which
    // needs the threaded state.
    let parameters = GenerationParameters {
        temperature: 1.0,
        sampling_enabled: true,
        ..parameters()
    };
    let steps = 12;
    assert_eq!(
        assert_threaded_parity(&parameters, 1, steps, |_| two_equal_candidates()),
        steps
    );

    let mut production_state = None;
    let mut history = Vec::new();
    let mut production_tokens = Vec::new();
    for step_index in 0..steps {
        let (token, next) = production_step(
            &parameters,
            &SamplingStopMetadata::default(),
            1,
            step_index,
            &two_equal_candidates(),
            &history,
            production_state.as_ref(),
        );
        production_tokens.push(token);
        history.push(token);
        production_state = next;
    }
    assert!(
        (sampling_draw(1, 1) - 0.2195).abs() < 1e-4,
        "the unthreaded draw at step 1 must be 0.2195"
    );
    assert_eq!(
        production_tokens[1], 9,
        "production's threaded step-1 draw (0.9710) selects token 9"
    );

    // Without threading, the planner restarts at seed and step index.
    let plan = reference(SamplingChain::new(Vec::new(), parameters.clone(), 1));
    let mut unthreaded = Vec::new();
    let mut history = Vec::new();
    for step_index in 0..steps {
        let logits = two_equal_candidates();
        let token = plan
            .decide(&step(&logits, step_index, &history))
            .expect("unthreaded decision")
            .token_id;
        unthreaded.push(token);
        history.push(token);
    }
    assert_ne!(
        unthreaded, production_tokens,
        "without the threaded state the run must diverge from production"
    );
}

#[test]
fn unthreaded_steps_fall_back_to_seed_and_step_index_like_production() {
    // With no state threaded, both the production sampler and the planner draw
    // from `stream_position(seed, step_index)`. The tokens and the returned
    // states must agree at every step.
    for seed in PARITY_SEEDS {
        for parameters in parity_parameters() {
            let request = opted_in(
                SamplingPlanRequest::from_generation_parameters(parameters.clone(), seed)
                    .expect("canonical request"),
            );
            let SamplingPlan::Device(device_plan) =
                plan_sampling(&request, &all_processors()).expect("device plan")
            else {
                panic!("supported canonical request must plan on Device");
            };
            let reference_plan = reference(request.chain.clone());
            let mut history = Vec::new();
            for step_index in 0..PARITY_STEPS {
                let logits = logits_for(seed, step_index, VOCAB);
                let (expected, expected_state) = production_step(
                    &parameters,
                    &SamplingStopMetadata::default(),
                    seed,
                    step_index,
                    &logits,
                    &history,
                    None,
                );
                let probe = step(&logits, step_index, &history);
                let reference_decision = reference_plan.decide(&probe).expect("reference");
                let device_decision = device_plan.decide(&probe).expect("device").decision;
                assert_eq!(reference_decision.token_id, expected);
                assert_eq!(device_decision.token_id, expected);
                assert_eq!(reference_decision.updated_rng_state, expected_state);
                assert_eq!(device_decision.updated_rng_state, expected_state);
                history.push(expected);
            }
        }
    }
}

#[test]
fn request_order_that_differs_from_production_is_detected_by_the_parity_check() {
    // Applying the nucleus cut before temperature scaling is a different
    // chain from the production order. The parity check must see it, or it
    // proves nothing about order. Both sides thread their RNG state.
    let parameters = GenerationParameters {
        temperature: 0.7,
        top_p: Some(0.9),
        sampling_enabled: true,
        ..parameters()
    };
    let mut mismatches = 0;
    for seed in PARITY_SEEDS {
        let plan = reference(SamplingChain::new(
            vec![LogitsProcessorKind::TopP, LogitsProcessorKind::Temperature],
            parameters.clone(),
            seed,
        ));
        let mut history = Vec::new();
        let mut production_state = None;
        let mut reference_state = None;
        for step_index in 0..PARITY_STEPS {
            let logits = logits_for(seed, step_index, VOCAB);
            let (expected, next) = production_step(
                &parameters,
                &SamplingStopMetadata::default(),
                seed,
                step_index,
                &logits,
                &history,
                production_state.as_ref(),
            );
            let probe = SamplingStep {
                rng_state: reference_state.as_ref(),
                ..step(&logits, step_index, &history)
            };
            let decision = plan.decide(&probe).expect("reference");
            if decision.token_id != expected {
                mismatches += 1;
            }
            history.push(expected);
            production_state = next;
            reference_state = decision.updated_rng_state;
        }
    }
    assert!(
        mismatches > 0,
        "a non-production order must diverge from production on the seeded runs"
    );
}

#[test]
fn canonical_helper_follows_production_order_and_rejects_what_it_cannot_run() {
    let base = GenerationParameters {
        temperature: 0.8,
        top_k: Some(4),
        top_p: Some(0.9),
        repetition_penalty: Some(1.1),
        banned_token_ids: vec![2],
        ..parameters()
    };
    let request = SamplingPlanRequest::from_generation_parameters(base.clone(), 3)
        .expect("canonical request");
    assert_eq!(
        request.chain.processors,
        vec![
            LogitsProcessorKind::BannedTokenMask,
            LogitsProcessorKind::RepetitionPenalty,
            LogitsProcessorKind::Temperature,
            LogitsProcessorKind::TopK,
            LogitsProcessorKind::TopP,
            LogitsProcessorKind::StopTokenMask,
        ]
    );
    assert_eq!(request.chain.seed, 3);
    assert_eq!(request.opt_in, DeviceSamplingOptIn::Off);
    assert_eq!(request.fallback, FallbackPolicy::Reject);

    let typical = GenerationParameters {
        typical_p: Some(0.5),
        ..base.clone()
    };
    assert!(matches!(
        SamplingPlanRequest::from_generation_parameters(typical, 3),
        Err(SamplingPlanError::NoReferenceImplementation {
            processor: LogitsProcessorKind::TypicalP,
            ..
        })
    ));
    let allowed = GenerationParameters {
        allowed_token_ids: Some(vec![1, 2]),
        ..base
    };
    assert!(matches!(
        SamplingPlanRequest::from_generation_parameters(allowed, 3),
        Err(SamplingPlanError::NoReferenceImplementation {
            processor: LogitsProcessorKind::AllowedTokenMask,
            ..
        })
    ));
}

#[test]
fn production_and_planner_reject_min_p_with_the_same_class() {
    // The production sampler rejects min-p in `validate`. The planner refuses
    // it with the same class, so the gap recorded in tasks.md 1.1 is closed.
    let parameters = GenerationParameters {
        temperature: 0.8,
        min_p: Some(0.1),
        sampling_enabled: true,
        ..parameters()
    };
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("min-p").unwrap(),
        vec![0.0; VOCAB],
        parity_tokenizer(),
    );
    request.parameters = parameters.clone();
    request.rng_seed = Some(1);
    assert!(matches!(
        select_next_token(&request),
        Err(SamplingError::MinPUnsupported)
    ));
    assert!(matches!(
        SamplingPlanRequest::from_generation_parameters(parameters, 1),
        Err(SamplingPlanError::MinPUnsupported)
    ));
}

/// The stochastic draw written out from the production definition, without
/// calling any production or planner helper: the stream position is one
/// SplitMix64 step from `seed ^ step * golden`, the draw is the next step's
/// output, and its top 53 bits map to `[0, 1)`. Not yet rounded to `f32`.
fn oracle_exact_draw(seed: u64, step_index: u64) -> f64 {
    const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut state = seed ^ step_index.wrapping_mul(GOLDEN);
    state = state.wrapping_add(GOLDEN);
    state = state.wrapping_add(GOLDEN);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1_u64 << 53) as f64
}

/// The production draw: the exact draw rounded to `f32`.
fn oracle_draw(seed: u64, step_index: u64) -> f32 {
    oracle_exact_draw(seed, step_index) as f32
}

#[test]
fn sampling_draw_is_the_production_two_advance_f32_draw() {
    for seed in PARITY_SEEDS {
        for step_index in 0..64 {
            assert_eq!(
                sampling_draw(seed, step_index),
                f64::from(oracle_draw(seed, step_index)),
                "draw diverged for seed {seed}, step {step_index}"
            );
        }
    }
}

/// The gap `g` for which scores `[g, 0]` give the first token exactly
/// probability `target` in the production `f32` arithmetic, found by walking
/// `g` a few thousand ulps from the logit of `target`.
fn gap_with_probability(target: f32) -> Option<f32> {
    let centre = (target / (1.0 - target)).ln();
    let base = i64::from(centre.to_bits());
    for offset in 0..20_000_i64 {
        for signed in [offset, -offset] {
            let Ok(bits) = u32::try_from(base + signed) else {
                continue;
            };
            let gap = f32::from_bits(bits);
            let candidates = [
                Candidate {
                    token_id: 0,
                    score: gap,
                    eligible: true,
                },
                Candidate {
                    token_id: 1,
                    score: 0.0,
                    eligible: true,
                },
            ];
            let eligible: Vec<&Candidate> = candidates.iter().collect();
            if softmax(&eligible)[0].probability == target {
                return Some(gap);
            }
        }
    }
    None
}

#[test]
fn stochastic_choice_on_an_exact_boundary_uses_the_f32_draw() {
    // The production comparison is `draw_f32 < cumulative_f32`. Where the
    // exact draw sits below its f32 rounding and the first token's probability
    // equals that f32 draw, the production rule passes token 0 and selects
    // token 1, while an f64 comparison of the exact draw would select token 0.
    let seed = 42;
    let mut checked = 0;
    for step_index in 0..4096 {
        let exact = oracle_exact_draw(seed, step_index);
        let threshold = oracle_draw(seed, step_index);
        if f64::from(threshold) <= exact {
            continue;
        }
        let Some(gap) = gap_with_probability(threshold) else {
            continue;
        };
        assert_eq!(
            stochastic_select(&[gap, 0.0], seed, step_index, None)
                .expect("selection")
                .0,
            1,
            "boundary draw at step {step_index} must follow the f32 comparison"
        );
        checked += 1;
        if checked == 3 {
            break;
        }
    }
    assert!(
        checked > 0,
        "no exact-boundary case found for the seed; widen the search"
    );
}
