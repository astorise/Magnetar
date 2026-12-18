//! Tests for the sampling plan contract.
//!
//! Kept in its own file so coverage tooling classifies it as test source.
//! The conformance tests compare the Reference executor with the simulated
//! Device token by token, and the per-processor tests compare their processed
//! scores bit for bit, including inputs with exact ties.

use super::*;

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

fn step<'a>(logits: &'a [f32], step_index: u64, history: &'a [TokenId]) -> SamplingStep<'a> {
    SamplingStep {
        logits,
        step_index,
        token_history: history,
        generated_count: history.len(),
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
            vec![LogitsProcessorKind::Temperature, LogitsProcessorKind::MinP],
            parameters(),
            1,
        ))
    };
    match plan_sampling(&request, &capability).expect("allowed fallback") {
        SamplingPlan::Reference(plan) => assert_eq!(
            plan.reason,
            ReferenceReason::UnsupportedOnDevice {
                processor: LogitsProcessorKind::MinP,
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
            min_p: Some(1.5),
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
                LogitsProcessorKind::MinP,
                LogitsProcessorKind::FrequencyPenalty,
                LogitsProcessorKind::PresencePenalty,
                LogitsProcessorKind::TopK,
            ],
            GenerationParameters {
                temperature: 1.3,
                min_p: Some(0.05),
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
            assert_eq!(
                observed.values_transferred, 1,
                "decode must transfer the token record only, not {VOCAB} logits"
            );
            history.push(expected.token_id);
        }
    }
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
            min_p: Some(0.2),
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

#[test]
fn min_p_masks_tokens_below_the_fraction_of_the_best() {
    let logits = [0.5_f32.ln(), 0.2_f32.ln(), 0.05_f32.ln()];
    let chain = chain_for(
        vec![LogitsProcessorKind::MinP],
        GenerationParameters {
            min_p: Some(0.3),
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

#[test]
fn stop_tokens_are_masked_until_the_minimum_and_then_end_generation() {
    let stop = SamplingStopMetadata {
        eos_token_ids: vec![0],
        stop_token_ids: vec![1],
        minimum_generated_tokens: Some(3),
        mask_stop_tokens_before_minimum: true,
    };
    // Token 0 is the best, then token 1, then token 2.
    let logits = [4.0_f32, 3.0, 2.0];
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
    let early = SamplingStep {
        logits: &logits,
        step_index: 0,
        token_history: &[],
        generated_count: 0,
    };
    let decision = plan.decide(&early).expect("early");
    assert_eq!(decision.token_id, 2);
    assert_eq!(decision.stop, None);

    let late = SamplingStep {
        generated_count: 3,
        ..early
    };
    let decision = plan.decide(&late).expect("late");
    assert_eq!(decision.token_id, 0);
    assert_eq!(decision.stop, Some(StopKind::EndOfSequence));

    let device_decision = device(chain).decide(&late).expect("device late");
    assert_eq!(device_decision.decision, decision);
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
