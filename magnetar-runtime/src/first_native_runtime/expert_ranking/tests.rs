use super::*;

/// A configuration with `layers` layers of `experts` routed experts.
fn config(layers: u32, experts: u32) -> ModelArchitectureConfig {
    ModelArchitectureConfig {
        num_hidden_layers: layers,
        mixture_of_experts: Some(crate::MixtureOfExpertsConfig {
            experts,
            experts_per_token: 2,
            expert_intermediate_size: 8,
            shared_expert_intermediate_size: None,
            normalize_top_k: true,
        }),
        ..Default::default()
    }
}

fn pair(layer: u32, expert: u32) -> u32 {
    layer << 16 | expert
}

/// A ranking of every pair of a 3-layer, 4-expert model, layer by layer.
fn full_ranking() -> UncheckedExpertRanking {
    UncheckedExpertRanking {
        layers: 3,
        experts_per_layer: 4,
        pairs: (0..3)
            .flat_map(|layer| (0..4).map(move |expert| pair(layer, expert)))
            .collect(),
        source: "unit test".into(),
    }
}

#[test]
fn a_ranking_of_the_models_shape_is_kept_in_order() {
    let ranking = validate_expert_ranking(full_ranking(), &config(3, 4)).unwrap();
    assert_eq!((ranking.layers(), ranking.experts_per_layer()), (3, 4));
    assert_eq!(ranking.len(), 12);
    assert_eq!(
        ranking.pairs().take(5).collect::<Vec<_>>(),
        [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
    );
    assert_eq!(ranking.source(), "unit test");
}

#[test]
fn a_shorter_ranking_and_an_empty_one_are_still_advice() {
    let mut partial = full_ranking();
    partial.pairs.truncate(5);
    assert_eq!(
        validate_expert_ranking(partial, &config(3, 4))
            .unwrap()
            .len(),
        5
    );
    let mut empty = full_ranking();
    empty.pairs.clear();
    assert!(
        validate_expert_ranking(empty, &config(3, 4))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_ranking_for_another_shape_is_rejected() {
    for (layers, experts) in [(2, 4), (3, 5), (4, 3)] {
        assert_eq!(
            validate_expert_ranking(full_ranking(), &config(layers, experts)),
            Err(ExpertRankingRejection::ShapeMismatch {
                declared: (3, 4),
                expected: (layers, experts),
            })
        );
    }
}

#[test]
fn a_model_without_a_mixture_of_experts_takes_no_ranking() {
    let dense = ModelArchitectureConfig {
        num_hidden_layers: 3,
        ..Default::default()
    };
    assert_eq!(
        validate_expert_ranking(full_ranking(), &dense),
        Err(ExpertRankingRejection::NoMixtureOfExperts)
    );
}

#[test]
fn a_ranking_longer_than_the_model_is_rejected() {
    let mut long = full_ranking();
    long.pairs.push(pair(0, 0));
    assert_eq!(
        validate_expert_ranking(long, &config(3, 4)),
        Err(ExpertRankingRejection::TooLong {
            pairs: 13,
            limit: 12
        })
    );
}

#[test]
fn the_size_bound_holds_whatever_the_models_shape() {
    // 2,048 layers of 1,024 experts would allow 2,097,152 pairs; the bound is
    // the 24,576 of owner decision C8.
    assert_eq!(MAX_EXPERT_RANKING_PAIRS, 24_576);
    let model = config(2_048, 1_024);
    let pairs = (MAX_EXPERT_RANKING_PAIRS + 1) as usize;
    let long = UncheckedExpertRanking {
        layers: 2_048,
        experts_per_layer: 1_024,
        pairs: (0..pairs)
            .map(|rank| pair((rank / 1_024) as u32, (rank % 1_024) as u32))
            .collect(),
        source: String::new(),
    };
    assert_eq!(
        validate_expert_ranking(long, &model),
        Err(ExpertRankingRejection::TooLong {
            pairs: MAX_EXPERT_RANKING_PAIRS + 1,
            limit: MAX_EXPERT_RANKING_PAIRS
        })
    );
}

#[test]
fn a_pair_outside_the_model_is_rejected_at_its_rank() {
    for (layer, expert) in [(3, 0), (0, 4), (65_535, 65_535)] {
        let mut ranking = full_ranking();
        ranking.pairs[7] = pair(layer, expert);
        assert_eq!(
            validate_expert_ranking(ranking, &config(3, 4)),
            Err(ExpertRankingRejection::PairOutOfRange {
                rank: 7,
                layer,
                expert
            })
        );
    }
}

#[test]
fn a_repeated_pair_is_rejected_at_its_second_appearance() {
    let mut ranking = full_ranking();
    ranking.pairs[9] = ranking.pairs[2];
    assert_eq!(
        validate_expert_ranking(ranking, &config(3, 4)),
        Err(ExpertRankingRejection::RepeatedPair {
            rank: 9,
            layer: 0,
            expert: 2
        })
    );
}

#[test]
fn a_long_source_is_rejected_and_one_at_the_bound_is_not() {
    let mut ranking = full_ranking();
    ranking.source = "x".repeat(MAX_EXPERT_RANKING_SOURCE_BYTES);
    assert!(validate_expert_ranking(ranking.clone(), &config(3, 4)).is_ok());
    ranking.source.push('x');
    assert_eq!(
        validate_expert_ranking(ranking, &config(3, 4)),
        Err(ExpertRankingRejection::SourceTooLong {
            bytes: MAX_EXPERT_RANKING_SOURCE_BYTES + 1
        })
    );
}

fn record(layers: u32, experts: u32, pairs: &[u32], source: &str) -> Vec<ComponentValue> {
    vec![ComponentValue::Option(Some(Box::new(
        ComponentValue::Record(vec![
            ("layers".into(), ComponentValue::U32(layers)),
            ("experts-per-layer".into(), ComponentValue::U32(experts)),
            (
                "pairs".into(),
                ComponentValue::List(pairs.iter().map(|&p| ComponentValue::U32(p)).collect()),
            ),
            ("source".into(), ComponentValue::String(source.into())),
        ]),
    )))]
}

#[test]
fn no_ranking_from_the_component_is_not_an_error() {
    assert_eq!(
        decode_expert_priors_result(&[ComponentValue::Option(None)]),
        Ok(None)
    );
    assert_eq!(
        expert_ranking_outcome(Ok(vec![ComponentValue::Option(None)]), &config(3, 4)),
        ExpertRankingOutcome::NotServed
    );
    assert_eq!(ExpertRankingOutcome::default().ranking(), None);
}

#[test]
fn a_ranking_the_component_returns_is_decoded_and_checked() {
    let pairs = full_ranking().pairs;
    let outcome = expert_ranking_outcome(Ok(record(3, 4, &pairs, "unit test")), &config(3, 4));
    let ExpertRankingOutcome::Valid(ranking) = &outcome else {
        panic!("expected a valid ranking, got {outcome:?}");
    };
    assert_eq!(ranking.len(), 12);
    assert_eq!(outcome.ranking().map(ExpertRanking::len), Some(12));

    // The same bytes for another shape are dropped, not kept.
    let outcome = expert_ranking_outcome(Ok(record(3, 4, &pairs, "unit test")), &config(3, 5));
    assert!(matches!(
        outcome,
        ExpertRankingOutcome::Dropped(ExpertRankingRejection::ShapeMismatch { .. })
    ));
    assert_eq!(outcome.ranking(), None);
}

#[test]
fn a_failed_call_and_a_malformed_result_are_dropped_with_a_diagnostic() {
    let dropped = |result| match expert_ranking_outcome(result, &config(3, 4)) {
        ExpertRankingOutcome::Dropped(rejection) => rejection,
        other => panic!("expected a dropped ranking, got {other:?}"),
    };
    assert_eq!(
        dropped(Err("trap: unreachable".into())),
        ExpertRankingRejection::InvocationFailed("trap: unreachable".into())
    );
    for malformed in [
        vec![],
        vec![ComponentValue::U32(1)],
        vec![ComponentValue::Option(Some(Box::new(ComponentValue::U32(
            1,
        ))))],
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::Record(vec![("layers".into(), ComponentValue::U32(3))]),
        )))],
        // A `pairs` entry that is not a u32.
        vec![ComponentValue::Option(Some(Box::new(
            ComponentValue::Record(vec![
                ("layers".into(), ComponentValue::U32(3)),
                ("experts-per-layer".into(), ComponentValue::U32(4)),
                (
                    "pairs".into(),
                    ComponentValue::List(vec![ComponentValue::String("0".into())]),
                ),
                ("source".into(), ComponentValue::String(String::new())),
            ]),
        )))],
    ] {
        assert!(matches!(
            dropped(Ok(malformed)),
            ExpertRankingRejection::Malformed(_)
        ));
    }
    // Every diagnostic reads as a sentence.
    for rejection in [
        ExpertRankingRejection::NoMixtureOfExperts,
        ExpertRankingRejection::TooLong { pairs: 3, limit: 2 },
        ExpertRankingRejection::RepeatedPair {
            rank: 1,
            layer: 0,
            expert: 0,
        },
    ] {
        assert!(!rejection.to_string().is_empty());
    }
}

/// What a [`PopularityProvider`] does with a ranking.
#[derive(Clone, Copy)]
enum Answer {
    Take,
    Refuse,
    Panic,
}

/// A Provider that records the rankings it is offered, and nothing else.
struct PopularityProvider {
    offered: std::sync::Arc<Offered>,
}

struct Offered {
    answer: Answer,
    rankings: std::sync::Mutex<Vec<ExpertRanking>>,
}

impl ProviderExpertPopularityApi for Offered {
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError> {
        self.rankings.lock().unwrap().push(ranking.clone());
        match self.answer {
            Answer::Take => Ok(()),
            Answer::Refuse => Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::UnsupportedOperation,
                ProviderExecutionPhase::Submit,
                ProviderBinding::new("popularity"),
                None,
                "no cache to seed",
            )),
            Answer::Panic => panic!("the expert cache is gone"),
        }
    }
}

impl PopularityProvider {
    fn new(answer: Answer) -> Self {
        Self {
            offered: std::sync::Arc::new(Offered {
                answer,
                rankings: std::sync::Mutex::new(Vec::new()),
            }),
        }
    }

    fn rankings(&self) -> Vec<ExpertRanking> {
        self.offered.rankings.lock().unwrap().clone()
    }
}

impl Provider for PopularityProvider {
    fn metadata(&self) -> ProviderMetadata {
        ReferenceCpuProvider::new().metadata()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }

    fn expert_popularity_api(&self) -> Option<std::sync::Arc<dyn ProviderExpertPopularityApi>> {
        Some(self.offered.clone())
    }
}

#[test]
fn a_valid_ranking_is_offered_once_as_it_was_checked() {
    let ranking = validate_expert_ranking(full_ranking(), &config(3, 4)).unwrap();
    let outcome = ExpertRankingOutcome::Valid(ranking.clone());
    let provider = PopularityProvider::new(Answer::Take);
    assert_eq!(
        offer_expert_ranking(&outcome, &provider),
        ExpertRankingHandoff::Taken
    );
    assert_eq!(provider.rankings(), [ranking]);
}

#[test]
fn a_provider_that_refuses_a_ranking_costs_the_hint_alone() {
    let ranking = validate_expert_ranking(full_ranking(), &config(3, 4)).unwrap();
    let provider = PopularityProvider::new(Answer::Refuse);
    let handoff = offer_expert_ranking(&ExpertRankingOutcome::Valid(ranking), &provider);
    let ExpertRankingHandoff::Refused(reason) = handoff else {
        panic!("the Provider refused, got {handoff:?}");
    };
    assert!(reason.contains("no cache to seed"), "{reason}");
}

#[test]
fn a_provider_that_panics_on_a_ranking_costs_the_hint_alone() {
    let ranking = validate_expert_ranking(full_ranking(), &config(3, 4)).unwrap();
    let provider = PopularityProvider::new(Answer::Panic);
    let handoff = offer_expert_ranking(&ExpertRankingOutcome::Valid(ranking.clone()), &provider);
    let ExpertRankingHandoff::Refused(reason) = handoff else {
        panic!("the Provider panicked, got {handoff:?}");
    };
    assert!(reason.contains("the expert cache is gone"), "{reason}");
    // The offer was made, and it is recorded as refused: the load goes on.
    assert_eq!(provider.rankings(), [ranking]);
}

#[test]
fn a_provider_without_the_api_is_offered_nothing() {
    let ranking = validate_expert_ranking(full_ranking(), &config(3, 4)).unwrap();
    assert_eq!(
        offer_expert_ranking(
            &ExpertRankingOutcome::Valid(ranking),
            &ReferenceCpuProvider::new()
        ),
        ExpertRankingHandoff::NotAccepted
    );
}

#[test]
fn an_absent_or_dropped_ranking_reaches_no_provider() {
    let provider = PopularityProvider::new(Answer::Take);
    for outcome in [
        ExpertRankingOutcome::NotServed,
        ExpertRankingOutcome::Dropped(ExpertRankingRejection::NoMixtureOfExperts),
    ] {
        assert_eq!(
            offer_expert_ranking(&outcome, &provider),
            ExpertRankingHandoff::NoRanking
        );
    }
    assert!(provider.rankings().is_empty());
}
