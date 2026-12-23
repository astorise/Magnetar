use super::*;

fn pair(layer: u32, expert: u32) -> u32 {
    layer << 16 | expert
}

fn ranking(
    layers: u32,
    experts: u32,
    pairs: Vec<u32>,
) -> Result<ExpertRanking, ExpertRankingError> {
    ExpertRanking::new(layers, experts, pairs, "unit test".into())
}

#[test]
fn a_ranking_keeps_its_pairs_in_order() {
    let kept = ranking(2, 4, vec![pair(1, 3), pair(0, 0), pair(1, 0)]).unwrap();
    assert_eq!((kept.layers(), kept.experts_per_layer()), (2, 4));
    assert_eq!((kept.len(), kept.is_empty()), (3, false));
    assert_eq!(kept.pairs().collect::<Vec<_>>(), [(1, 3), (0, 0), (1, 0)]);
    assert_eq!(kept.source(), "unit test");
    assert!(ranking(2, 4, Vec::new()).unwrap().is_empty());
}

#[test]
fn a_pair_outside_the_shape_or_twice_is_refused_at_its_rank() {
    assert_eq!(
        ranking(2, 4, vec![pair(0, 0), pair(2, 0)]),
        Err(ExpertRankingError::PairOutOfRange {
            rank: 1,
            layer: 2,
            expert: 0
        })
    );
    assert_eq!(
        ranking(2, 4, vec![pair(0, 4)]),
        Err(ExpertRankingError::PairOutOfRange {
            rank: 0,
            layer: 0,
            expert: 4
        })
    );
    assert_eq!(
        ranking(2, 4, vec![pair(0, 1), pair(1, 1), pair(0, 1)]),
        Err(ExpertRankingError::RepeatedPair {
            rank: 2,
            layer: 0,
            expert: 1
        })
    );
}

#[test]
fn a_ranking_is_bounded_by_its_shape_and_by_the_runtimes_limit() {
    assert_eq!(
        ranking(1, 2, vec![pair(0, 0), pair(0, 1), pair(0, 0)]),
        Err(ExpertRankingError::TooLong { pairs: 3, limit: 2 })
    );
    // 64 layers of 512 experts have 32,768 pairs: the hottest 24,576 are a
    // ranking, one more is not.
    let hottest = |count: u32| {
        (0..count)
            .map(|rank| pair(rank / 512, rank % 512))
            .collect()
    };
    let limit = MAX_EXPERT_RANKING_PAIRS as u32;
    assert_eq!(
        ranking(64, 512, hottest(limit)).unwrap().len() as u64,
        MAX_EXPERT_RANKING_PAIRS
    );
    assert_eq!(
        ranking(64, 512, hottest(limit + 1)),
        Err(ExpertRankingError::TooLong {
            pairs: MAX_EXPERT_RANKING_PAIRS + 1,
            limit: MAX_EXPERT_RANKING_PAIRS
        })
    );
}
