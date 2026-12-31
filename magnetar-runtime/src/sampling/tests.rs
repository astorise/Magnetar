//! Unit tests for the sampling candidate cuts.
//!
//! Kept in its own file so coverage tooling classifies it as test source
//! rather than Runtime implementation source.
//!
//! The cuts were rewritten from full sorts to partial selection for the
//! per-token hot path, so these tests compare them against straightforward
//! sort-based references over randomized inputs. An optimization that changes
//! which tokens survive is a correctness bug, not a speedup.

use super::*;
use crate::{
    ModelDigest, SpecialToken, TokenIdRange, TokenizerArtifactId, TokenizerFamily, TokenizerId,
    TokenizerRevision,
};

/// Deterministic pseudorandom source, so a failure reproduces exactly.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.0)
    }

    /// Scores in roughly [-8, 8), including exact duplicates often enough to
    /// exercise tie-breaking.
    fn score(&mut self) -> f32 {
        (self.next_u64() % 320) as f32 / 20.0 - 8.0
    }
}

fn candidates(rng: &mut Rng, count: u32) -> Vec<Candidate> {
    (0..count)
        .map(|token_id| Candidate {
            token_id,
            score: rng.score(),
            eligible: true,
        })
        .collect()
}

fn eligible_ids(candidates: &[Candidate]) -> Vec<TokenId> {
    candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .map(|candidate| candidate.token_id)
        .collect()
}

/// Sort-based reference for top-k: rank everything, keep the first k.
fn reference_top_k(k: usize, candidates: &[Candidate]) -> Vec<TokenId> {
    let mut eligible = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .copied()
        .collect::<Vec<_>>();
    if k >= eligible.len() {
        return eligible_ids(candidates);
    }
    eligible.sort_by(|left, right| {
        candidate_order((left.score, left.token_id), (right.score, right.token_id))
    });
    let mut kept = eligible
        .into_iter()
        .take(k)
        .map(|candidate| candidate.token_id)
        .collect::<Vec<_>>();
    kept.sort_unstable();
    kept
}

/// Sort-based reference for top-p: rank everything, keep the prefix whose
/// cumulative probability first reaches `top_p`.
fn reference_top_p(top_p: f32, candidates: &[Candidate]) -> Vec<TokenId> {
    let mut eligible = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .copied()
        .collect::<Vec<_>>();
    eligible.sort_by(|left, right| {
        candidate_order((left.score, left.token_id), (right.score, right.token_id))
    });
    let probabilities = softmax(&eligible.iter().collect::<Vec<_>>());
    let mut cumulative = 0.0;
    let mut kept = Vec::new();
    for candidate in probabilities {
        cumulative += candidate.probability;
        kept.push(candidate.token_id);
        if cumulative >= top_p {
            break;
        }
    }
    kept.sort_unstable();
    kept
}

#[test]
fn top_k_matches_the_sort_based_reference() {
    let mut rng = Rng(0x5eed);
    for trial in 0..500 {
        let count = 1 + (trial % 40) as u32;
        let k = (trial % 45) as usize;
        let base = candidates(&mut rng, count);

        let expected = reference_top_k(k, &base);
        let mut actual = base.clone();
        apply_top_k(Some(k as u32), &mut actual);

        assert_eq!(
            eligible_ids(&actual),
            expected,
            "trial {trial}: count {count}, k {k}"
        );
    }
}

#[test]
fn top_k_keeps_exactly_k_candidates_when_it_cuts() {
    let mut rng = Rng(0xc0ffee);
    for k in 1..24_usize {
        let mut set = candidates(&mut rng, 24);
        apply_top_k(Some(k as u32), &mut set);
        assert_eq!(eligible_ids(&set).len(), k, "k {k}");
    }
}

#[test]
fn top_k_is_a_no_op_when_k_covers_every_candidate() {
    let mut rng = Rng(7);
    let base = candidates(&mut rng, 12);
    for k in [12_u32, 13, 100] {
        let mut set = base.clone();
        apply_top_k(Some(k), &mut set);
        assert_eq!(eligible_ids(&set), eligible_ids(&base), "k {k}");
    }
}

#[test]
fn top_k_respects_candidates_already_ruled_out() {
    let mut rng = Rng(99);
    let mut base = candidates(&mut rng, 20);
    for candidate in base.iter_mut().filter(|c| c.token_id % 3 == 0) {
        candidate.eligible = false;
    }

    let expected = reference_top_k(4, &base);
    let mut actual = base.clone();
    apply_top_k(Some(4), &mut actual);

    assert_eq!(eligible_ids(&actual), expected);
    assert!(
        eligible_ids(&actual).iter().all(|id| id % 3 != 0),
        "an already-ineligible candidate was revived"
    );
}

#[test]
fn top_p_matches_the_sort_based_reference() {
    let mut rng = Rng(0xbeef);
    for trial in 0..500 {
        let count = 1 + (trial % 30) as u32;
        let top_p = [0.05_f32, 0.3, 0.5, 0.9, 0.999, 1.0][trial % 6];
        let base = candidates(&mut rng, count);

        let expected = reference_top_p(top_p, &base);
        let mut actual = base.clone();
        apply_top_p(Some(top_p), &mut actual).unwrap();

        assert_eq!(
            eligible_ids(&actual),
            expected,
            "trial {trial}: count {count}, top_p {top_p}"
        );
    }
}

#[test]
fn top_k_then_top_p_matches_the_reference_composition() {
    let mut rng = Rng(0xd00d);
    for trial in 0..300 {
        let count = 2 + (trial % 25) as u32;
        let k = 1 + (trial % 12);
        let top_p = [0.2_f32, 0.6, 0.95][trial % 3];
        let base = candidates(&mut rng, count);

        let mut expected_stage = base.clone();
        let kept = reference_top_k(k, &expected_stage);
        for candidate in expected_stage.iter_mut() {
            if !kept.contains(&candidate.token_id) {
                candidate.eligible = false;
            }
        }
        let expected = reference_top_p(top_p, &expected_stage);

        let mut actual = base.clone();
        apply_top_k(Some(k as u32), &mut actual);
        apply_top_p(Some(top_p), &mut actual).unwrap();

        assert_eq!(
            eligible_ids(&actual),
            expected,
            "trial {trial}: count {count}, k {k}, top_p {top_p}"
        );
    }
}

#[test]
fn rank_matches_the_sort_based_reference() {
    let mut rng = Rng(0xfeed);
    for trial in 0..300 {
        let count = 1 + (trial % 30) as u32;
        let set = candidates(&mut rng, count);
        let probabilities = softmax(&set.iter().collect::<Vec<_>>());

        let mut ranked = probabilities.clone();
        ranked.sort_by(|left, right| {
            candidate_order((left.score, left.token_id), (right.score, right.token_id))
        });

        for (index, candidate) in ranked.iter().enumerate() {
            assert_eq!(
                rank_for(candidate.token_id, &probabilities),
                index + 1,
                "trial {trial}: token {}",
                candidate.token_id
            );
        }
    }
}

#[test]
fn rank_is_one_for_a_token_outside_the_candidate_set() {
    let mut rng = Rng(3);
    let set = candidates(&mut rng, 4);
    let probabilities = softmax(&set.iter().collect::<Vec<_>>());
    assert_eq!(rank_for(999, &probabilities), 1);
}

#[test]
fn greedy_selection_matches_softmax_and_rank_over_the_eligible_candidates() {
    // Ties (resolved to the lower token id), ineligible candidates, a
    // non-finite score and a pseudo-random spread of scores.
    let mut candidates: Vec<Candidate> = (0..2048u32)
        .map(|index| {
            let mixed = index.wrapping_mul(2_654_435_761) % 1000;
            Candidate {
                token_id: index + 7,
                score: mixed as f32 / 37.0 - 13.0,
                eligible: index % 11 != 3,
            }
        })
        .collect();
    candidates[5].score = f32::NEG_INFINITY;
    candidates[5].eligible = false;
    let top = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .map(|candidate| candidate.score)
        .fold(f32::NEG_INFINITY, f32::max);
    candidates[100].score = top;
    candidates[900].score = top;
    let eligible: Vec<&Candidate> = candidates.iter().filter(|c| c.eligible).collect();
    let probabilities = softmax(&eligible);
    let expected = probabilities
        .iter()
        .min_by(|left, right| {
            candidate_order((left.score, left.token_id), (right.score, right.token_id))
        })
        .unwrap();
    let selected = greedy_selection(&candidates, true).unwrap();
    assert_eq!(selected.token_id, expected.token_id);
    assert_eq!(
        selected.probability.to_bits(),
        expected.probability.to_bits()
    );
    assert_eq!(selected.rank, rank_for(expected.token_id, &probabilities));
    let without = greedy_selection(&candidates, false).unwrap();
    assert_eq!(
        (without.token_id, without.rank),
        (selected.token_id, selected.rank)
    );

    for candidate in &mut candidates {
        candidate.eligible = false;
    }
    assert!(matches!(
        greedy_selection(&candidates, true),
        Err(SamplingError::NoEligibleToken)
    ));
}

fn fast_path_tokenizer(vocabulary: u32) -> TokenizerMetadata {
    TokenizerMetadata {
        id: TokenizerId::new("fast-path").unwrap(),
        artifact: TokenizerArtifactId::new("fast-path-tokenizer").unwrap(),
        digest: ModelDigest::sha256(b"tokenizer"),
        family: TokenizerFamily::new("fast-path").unwrap(),
        revision: TokenizerRevision::new("1.0.0").unwrap(),
        vocabulary_size: vocabulary,
        added_token_count: 0,
        token_id_range: TokenIdRange::new(0, vocabulary),
        model_max_length: None,
        special_tokens: vec![
            SpecialToken::new(SpecialTokenKind::Eos, "<eos>", vocabulary - 1),
            SpecialToken::new(SpecialTokenKind::Pad, "<pad>", 3),
        ],
        additional_special_tokens: vec![SpecialToken::new(
            SpecialTokenKind::Additional,
            "<extra>",
            vocabulary - 2,
        )],
        byte_fallback: false,
        normalization: None,
        pre_tokenizer: None,
        supports_offsets: false,
        supports_token_type_ids: false,
        supports_browser: false,
    }
}

/// The greedy fast path selects the same token, with the same rank, as the
/// general candidate path, which an allowed list naming every token forces
/// without changing which tokens are eligible.
#[test]
fn fast_greedy_selection_matches_the_general_path() {
    let mut rng = Rng(0x5eed_fa57);
    let mut selected = 0;
    for round in 0..200u32 {
        let vocabulary = 64 + (rng.next_u64() % 64) as u32;
        let mut scores: Vec<f32> = (0..vocabulary).map(|_| rng.score()).collect();
        for _ in 0..3 {
            let index = (rng.next_u64() % u64::from(vocabulary)) as usize;
            scores[index] = match rng.next_u64() % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
        }
        let mut request = SamplingRequest::host_scores(
            SamplingRequestId::new(format!("fast-{round}")).unwrap(),
            scores,
            fast_path_tokenizer(vocabulary),
        );
        request.parameters.greedy = true;
        request.parameters.sampling_enabled = false;
        // Temperature rounding can tie scores; a tiny temperature overflows
        // finite scores to infinity.
        request.parameters.temperature = [1.0, 0.7, 0.0, 1.3, 1e-38][(round % 5) as usize];
        request.step_index = (rng.next_u64() % 3) as usize;
        request.policy.suppress_pad = rng.next_u64().is_multiple_of(2);
        request.policy.suppress_additional_special_tokens = rng.next_u64().is_multiple_of(2);
        request.stop.minimum_generated_tokens = Some(2);
        request.stop.mask_stop_tokens_before_minimum = rng.next_u64().is_multiple_of(2);
        request.stop.stop_token_ids = vec![(rng.next_u64() % u64::from(vocabulary)) as u32];
        request.banned_token_ids = (0..(rng.next_u64() % 4))
            .map(|_| (rng.next_u64() % u64::from(vocabulary)) as u32)
            .collect();
        if round.is_multiple_of(5) {
            // A banned run past the vocabulary's end.
            request.banned_token_ids.push(TokenId::MAX);
        }
        let fast = select_next_token(&request);
        let mut general = request.clone();
        general.parameters.allowed_token_ids = Some((0..vocabulary).collect());
        let general = select_next_token(&general);
        match (fast, general) {
            (Ok(fast), Ok(general)) => {
                selected += 1;
                assert_eq!(
                    fast.selected_token_id, general.selected_token_id,
                    "round {round}"
                );
                assert_eq!(fast.token_rank, general.token_rank, "round {round}");
                assert_eq!(fast.finish_hint, general.finish_hint, "round {round}");
            }
            (Err(fast), Err(general)) => {
                assert_eq!(format!("{fast:?}"), format!("{general:?}"), "round {round}");
            }
            (fast, general) => panic!("round {round}: {fast:?} vs {general:?}"),
        }
    }
    // Most rounds select a token rather than agree on an error.
    assert!(selected > 150, "only {selected} rounds selected a token");
}

#[test]
fn fast_greedy_selection_breaks_temperature_ties_like_the_general_path() {
    // Tokens 4 and 5 divide by 0.7 to the same f32; the lower id wins.
    let mut scores = vec![-1.0_f32; 16];
    scores[4] = 1.400_000_1;
    scores[5] = 1.400_000_2;
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("fast-tie").unwrap(),
        scores,
        fast_path_tokenizer(16),
    );
    request.parameters.greedy = true;
    request.parameters.sampling_enabled = false;
    request.parameters.temperature = 0.7;
    assert_ne!(1.400_000_1_f32, 1.400_000_2_f32);
    assert_eq!(1.400_000_1_f32 / 0.7, 1.400_000_2_f32 / 0.7);
    assert_eq!(select_next_token(&request).unwrap().selected_token_id, 4);
}

/// A Device selection is offered only for a plain greedy request whose
/// policy allows Provider assistance (on by default).
#[test]
fn device_greedy_plan_honours_the_provider_assisted_policy() {
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("device-plan").unwrap(),
        Vec::new(),
        fast_path_tokenizer(16),
    );
    request.parameters.greedy = true;
    request.parameters.sampling_enabled = false;
    assert!(request.policy.allow_provider_assisted);
    let (excluded, temperature) = crate::sampling::device_greedy_plan(&request, 16)
        .expect("a plain greedy request is offered to the Provider");
    assert_eq!(temperature, request.parameters.temperature);
    // The special tokens the host path excludes are excluded here too.
    assert!(!excluded.is_empty());
    request.policy.allow_provider_assisted = false;
    assert!(crate::sampling::device_greedy_plan(&request, 16).is_none());
    // Not plain greedy: probability metadata needs the host path.
    request.policy.allow_provider_assisted = true;
    request.policy.allow_probability_metadata = true;
    assert!(crate::sampling::device_greedy_plan(&request, 16).is_none());
}

// ---------------------------------------------------------------------------
// The vocabulary-sized passes were trimmed (penalties over the history's
// tokens, one `exp` per softmax term, a bounded top-p sort, only the eligible
// candidates after a cut). Every field of the result must stay what the
// untrimmed sampler in `oracle` returns, bit for bit.
// ---------------------------------------------------------------------------

use super::oracle::{
    oracle_apply_penalties, oracle_apply_top_p, oracle_rank_for, oracle_select_next_token,
    oracle_softmax,
};

fn bit_tokenizer(vocabulary: u32, start: TokenId, specials: bool) -> TokenizerMetadata {
    let mut metadata = fast_path_tokenizer(vocabulary.max(8));
    metadata.vocabulary_size = vocabulary;
    metadata.token_id_range = TokenIdRange::new(start, start.saturating_add(vocabulary - 1));
    if specials {
        let at = |offset: u32| start.saturating_add(offset);
        metadata.special_tokens = vec![
            SpecialToken::new(SpecialTokenKind::Eos, "<eos>", at(vocabulary - 1)),
            SpecialToken::new(SpecialTokenKind::Pad, "<pad>", at(3)),
        ];
        metadata.additional_special_tokens = vec![SpecialToken::new(
            SpecialTokenKind::Additional,
            "<extra>",
            at(vocabulary - 2),
        )];
    } else {
        metadata.special_tokens = Vec::new();
        metadata.additional_special_tokens = Vec::new();
    }
    metadata
}

fn bits(value: Option<f32>) -> Option<u32> {
    value.map(f32::to_bits)
}

/// Every field of the two outcomes, probabilities by their bits.
fn assert_same_outcome(
    actual: &Result<SamplingResult, SamplingError>,
    expected: &Result<SamplingResult, SamplingError>,
    context: &str,
) {
    match (actual, expected) {
        (Ok(actual), Ok(expected)) => {
            assert_eq!(
                actual.selected_token_id, expected.selected_token_id,
                "{context}"
            );
            assert_eq!(actual.selection_mode, expected.selection_mode, "{context}");
            assert_eq!(actual.token_rank, expected.token_rank, "{context}");
            assert_eq!(
                bits(actual.token_probability),
                bits(expected.token_probability),
                "{context}"
            );
            assert_eq!(
                bits(actual.token_log_probability),
                bits(expected.token_log_probability),
                "{context}"
            );
            assert_eq!(actual.finish_hint, expected.finish_hint, "{context}");
            assert_eq!(actual.diagnostics, expected.diagnostics, "{context}");
            assert_eq!(
                format!("{:?}", actual.updated_rng_state),
                format!("{:?}", expected.updated_rng_state),
                "{context}"
            );
        }
        (Err(actual), Err(expected)) => {
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{context}");
        }
        (actual, expected) => panic!("{context}: {actual:?} against {expected:?}"),
    }
}

fn pick<T: Copy>(rng: &mut Rng, choices: &[T]) -> T {
    choices[(rng.next_u64() % choices.len() as u64) as usize]
}

fn unit(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

fn normal(rng: &mut Rng) -> f64 {
    let (a, b) = (unit(rng), unit(rng));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn random_scores(rng: &mut Rng, count: usize) -> Vec<f32> {
    let mut scores: Vec<f32> = match rng.next_u64() % 6 {
        // Peaked: a spread plus a few clearly higher values.
        0 => {
            let mut scores: Vec<f32> = (0..count).map(|_| (3.0 * normal(rng)) as f32).collect();
            for _ in 0..1 + count / 200 {
                let at = (rng.next_u64() % count as u64) as usize;
                scores[at] = 20.0 + (rng.next_u64() % 40) as f32 / 10.0;
            }
            scores
        }
        // Flat.
        1 => (0..count).map(|_| (0.5 * normal(rng)) as f32).collect(),
        // All equal.
        2 => vec![pick(rng, &[0.0, 1.5, -3.0]); count],
        // Heavy ties on a coarse grid.
        3 => (0..count)
            .map(|_| (rng.next_u64() % 4) as f32 * 0.5)
            .collect(),
        // Wide: terms far below the maximum, past the head bound.
        4 => (0..count).map(|_| (12.0 * normal(rng)) as f32).collect(),
        _ => (0..count).map(|_| rng.score() * 4.0).collect(),
    };
    for _ in 0..rng.next_u64() % 4 {
        let at = (rng.next_u64() % count as u64) as usize;
        scores[at] = pick(rng, &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    }
    scores
}

fn random_request(rng: &mut Rng, round: usize) -> SamplingRequest {
    let count = match rng.next_u64() % 4 {
        0 => 1 + (rng.next_u64() % 12) as usize,
        1 => 1 + (rng.next_u64() % 200) as usize,
        2 => 1 + (rng.next_u64() % 1500) as usize,
        _ => 1 + (rng.next_u64() % 5000) as usize,
    };
    let start = pick(rng, &[0, 0, 0, 5, TokenId::MAX - 40]);
    let specials = count >= 8 && rng.next_u64().is_multiple_of(2);
    let scores = random_scores(rng, count);
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new(format!("bits-{round}")).unwrap(),
        scores,
        bit_tokenizer(count as u32, start, specials),
    );
    let at = |rng: &mut Rng| start.saturating_add((rng.next_u64() % count as u64) as u32);
    // One round in four draws from invalid parameters too, to compare the
    // errors; the others are valid requests, which reach the selection.
    let invalid = round.is_multiple_of(4);
    let parameters = &mut request.parameters;
    parameters.temperature = if invalid && rng.next_u64().is_multiple_of(4) {
        f32::NAN
    } else {
        pick(rng, &[1e-38, 1e-3, 0.3, 0.7, 1.0, 1.0, 2.0, 10.0, 0.0])
    };
    parameters.greedy = rng.next_u64().is_multiple_of(8);
    parameters.top_k = pick(
        rng,
        &[
            None,
            None,
            Some(1),
            Some(7),
            Some(50),
            Some(count as u32 + 3),
        ],
    );
    parameters.top_p = pick(
        rng,
        &[
            None,
            None,
            Some(1.0),
            Some(0.999_999_94),
            Some(0.99),
            Some(0.9),
            Some(0.5),
            Some(1e-6),
        ],
    );
    parameters.repetition_penalty = pick(rng, &[None, None, Some(1.1), Some(0.5)]);
    parameters.frequency_penalty = pick(rng, &[None, None, Some(0.3), Some(2.0)]);
    parameters.presence_penalty = pick(rng, &[None, None, Some(0.7), Some(0.0)]);
    if invalid {
        match rng.next_u64() % 6 {
            0 => parameters.top_k = Some(0),
            1 => parameters.top_p = pick(rng, &[Some(0.0), Some(1.5)]),
            2 => parameters.repetition_penalty = pick(rng, &[Some(-1.0), Some(f32::NAN)]),
            3 => parameters.frequency_penalty = Some(-0.5),
            4 => parameters.presence_penalty = pick(rng, &[Some(-0.5), Some(f32::INFINITY)]),
            _ => {}
        }
    }
    if rng.next_u64().is_multiple_of(5) {
        parameters.banned_token_ids = (0..1 + rng.next_u64() % 3).map(|_| at(rng)).collect();
    }
    if rng.next_u64().is_multiple_of(7) {
        let ids: Vec<TokenId> = (0..1 + count / 3).map(|_| at(rng)).collect();
        request.parameters.allowed_token_ids = Some(ids);
    }
    // History tokens inside the vocabulary and outside it, on both sides.
    let history_len = pick(rng, &[0, 0, 3, 40, 500]);
    request.token_history = (0..history_len)
        .map(|_| match rng.next_u64() % 8 {
            0 => TokenId::MAX,
            1 => start.saturating_add(count as u32 + (rng.next_u64() % 50) as u32),
            2 => start.wrapping_sub(1 + (rng.next_u64() % 4) as u32),
            _ => at(rng),
        })
        .collect();
    if rng.next_u64().is_multiple_of(6) {
        request.allowed_token_mask = Some(
            (0..count)
                .map(|_| !rng.next_u64().is_multiple_of(4))
                .collect(),
        );
    }
    if rng.next_u64().is_multiple_of(6) {
        request.banned_token_ids = vec![at(rng)];
    }
    request.rng_seed = pick(rng, &[None, Some(7), Some(u64::MAX)]);
    request.deterministic = rng.next_u64().is_multiple_of(2);
    request.step_index = (rng.next_u64() % 5) as usize;
    request.policy.allow_probability_metadata = !rng.next_u64().is_multiple_of(3);
    request.stop.eos_token_ids = vec![at(rng)];
    request
}

#[test]
fn select_next_token_matches_the_untrimmed_sampler_bit_for_bit() {
    let mut rng = Rng(0x0b17_1de7);
    let (mut stochastic, mut errors) = (0, 0);
    for round in 0..12000 {
        let request = random_request(&mut rng, round);
        let actual = select_next_token(&request);
        let expected = oracle_select_next_token(&request);
        match &actual {
            Ok(result) if result.selection_mode == SamplingSelectionMode::Stochastic => {
                stochastic += 1;
            }
            Err(_) => errors += 1,
            _ => {}
        }
        assert_same_outcome(&actual, &expected, &format!("round {round}"));
    }
    // The comparison reached the paths it exists for.
    assert!(stochastic > 3000, "{stochastic} stochastic rounds");
    assert!(errors > 300, "{errors} error rounds");
}

fn candidates_from(scores: &[f32]) -> Vec<Candidate> {
    scores
        .iter()
        .enumerate()
        .map(|(index, &score)| Candidate {
            token_id: index as TokenId,
            score,
            eligible: !score.is_nan(),
        })
        .collect()
}

fn same_eligibility(actual: &[Candidate], expected: &[Candidate]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(
            actual.eligible, expected.eligible,
            "token {}",
            actual.token_id
        );
        assert_eq!(actual.score.to_bits(), expected.score.to_bits());
    }
}

fn assert_top_p_matches_oracle(scores: &[f32], top_p: f32, context: &str) -> usize {
    let mut actual = candidates_from(scores);
    let mut expected = actual.clone();
    let actual_result = apply_top_p(Some(top_p), &mut actual);
    let expected_result = oracle_apply_top_p(Some(top_p), &mut expected);
    assert_eq!(
        format!("{actual_result:?}"),
        format!("{expected_result:?}"),
        "{context}"
    );
    same_eligibility(&actual, &expected);
    actual.iter().filter(|candidate| candidate.eligible).count()
}

#[test]
fn top_p_matches_the_untrimmed_cut_over_wide_and_tied_scores() {
    let mut rng = Rng(0x70f_c07);
    for trial in 0..3000 {
        let count = 1 + (rng.next_u64() % 600) as usize;
        let scores = random_scores(&mut rng, count);
        let top_p = pick(
            &mut rng,
            &[1.0, 0.999_999_94, 0.999_99, 0.99, 0.9, 0.5, 1e-6, 1.0],
        );
        assert_top_p_matches_oracle(&scores, top_p, &format!("trial {trial}: top_p {top_p}"));
    }
}

/// Top-p 1.0 reaches the cutoff only at the end of the ranking, or when the
/// rounded running total first reaches 1.0, so the cut can leave the head.
#[test]
fn top_p_continues_into_the_tail_when_the_head_does_not_reach_it() {
    let mut rng = Rng(0x7a11);
    let mut continued = 0;
    for trial in 0..4000 {
        let count = 3 + (rng.next_u64() % 400) as usize;
        let mut scores: Vec<f32> = (0..count)
            .map(|_| (10.0 * normal(&mut rng)) as f32)
            .collect();
        // A tail well past the bound.
        for _ in 0..1 + count / 4 {
            let at = (rng.next_u64() % count as u64) as usize;
            scores[at] -= 30.0;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut head: Vec<f32> = scores
            .iter()
            .copied()
            .filter(|score| score - max >= TOP_P_HEAD_BOUND)
            .collect();
        head.sort_by(|a, b| compare_f32(*b, *a));
        let denom = head.iter().map(|s| (s - max).exp()).sum::<f32>();
        let mut cumulative = 0.0;
        for score in &head {
            cumulative += (score - max).exp() / denom;
        }
        let has_tail = head.len() < scores.len();
        let top_p = 1.0;
        let kept = assert_top_p_matches_oracle(&scores, top_p, &format!("trial {trial}"));
        if has_tail && cumulative < top_p {
            continued += 1;
            assert!(
                kept > head.len(),
                "trial {trial}: the cut stayed in the head"
            );
        }
    }
    assert!(continued > 10, "{continued} trials continued into the tail");
}

/// Many terms between the bound of the head and the point where a term still
/// changes the sum (`exp(-12)` each): a bound that is too high changes the
/// denominator and so the cut.
#[test]
fn top_p_denominator_counts_every_term_down_to_the_bound() {
    let mut scores = vec![0.0_f32];
    scores.extend(std::iter::repeat_n(-12.0_f32, 1000));
    scores.extend(std::iter::repeat_n(-25.0_f32, 1000));
    let kept = assert_top_p_matches_oracle(&scores, 0.996, "band");
    assert!(
        kept > 100,
        "the cut keeps part of the band, not just the maximum: {kept}"
    );
    let kept = assert_top_p_matches_oracle(&scores, 0.999, "band, higher top-p");
    assert!(kept > 100);
}

#[test]
fn top_p_treats_a_term_exactly_at_the_bound_as_part_of_the_head() {
    let below = f32::from_bits((-17.0_f32).to_bits() + 1); // one ulp under -17.0, in magnitude above
    assert!(below < -17.0);
    for (extra, top_p) in [
        (-17.0_f32, 1.0),
        (below, 1.0),
        (-17.0, 0.9999999),
        (below, 0.9999999),
    ] {
        let scores = [0.0, -1.0, extra, extra, -40.0];
        assert_top_p_matches_oracle(&scores, top_p, &format!("{extra:?} {top_p}"));
    }
}

#[test]
fn top_p_falls_back_to_the_full_ranking_when_the_maximum_is_not_finite() {
    let cases: [&[f32]; 5] = [
        &[f32::INFINITY, 1.0, 2.0],
        &[f32::INFINITY, f32::INFINITY, 1.0],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY],
        &[f32::NEG_INFINITY, 3.0, -2.0],
        &[f32::NAN, 1.0, 0.5],
    ];
    for scores in cases {
        for top_p in [1.0, 0.9, 0.1] {
            let mut actual = candidates_from(scores);
            for candidate in &mut actual {
                candidate.eligible = true;
            }
            let mut expected = actual.clone();
            apply_top_p(Some(top_p), &mut actual).unwrap();
            oracle_apply_top_p(Some(top_p), &mut expected).unwrap();
            same_eligibility(&actual, &expected);
        }
    }
    // A tiny temperature overflows finite scores through the public entry.
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("overflow").unwrap(),
        vec![3.0e30, 2.0e30, -5.0e30, 0.0],
        bit_tokenizer(4, 0, false),
    );
    request.parameters.temperature = 1e-38;
    request.parameters.top_p = Some(0.9);
    request.parameters.seed = Some(5);
    request.policy.allow_probability_metadata = true;
    assert_same_outcome(
        &select_next_token(&request),
        &oracle_select_next_token(&request),
        "overflow",
    );
}

#[test]
fn softmax_matches_the_untrimmed_softmax_bit_for_bit() {
    let mut rng = Rng(0x50f7);
    for trial in 0..500 {
        let count = 1 + (rng.next_u64() % 700) as usize;
        let scores = random_scores(&mut rng, count);
        let set: Vec<Candidate> = candidates_from(&scores)
            .into_iter()
            .filter(|candidate| candidate.score.is_finite())
            .collect();
        let refs: Vec<&Candidate> = set.iter().collect();
        let actual = softmax(&refs);
        let expected = oracle_softmax(&refs);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual.token_id, expected.token_id, "trial {trial}");
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
            assert_eq!(
                actual.probability.to_bits(),
                expected.probability.to_bits(),
                "trial {trial}"
            );
        }
        for index in 0..actual.len().min(20) {
            assert_eq!(
                rank_at(index, &actual),
                oracle_rank_for(actual[index].token_id, &actual),
                "trial {trial}: index {index}"
            );
        }
    }
}

#[test]
fn rank_at_matches_the_search_by_token_id_when_a_token_id_saturates() {
    // Two candidates carrying `TokenId::MAX` with different scores: the
    // search by token id finds the first one for both.
    let set = [
        Candidate {
            token_id: TokenId::MAX - 1,
            score: 1.0,
            eligible: true,
        },
        Candidate {
            token_id: TokenId::MAX,
            score: 0.5,
            eligible: true,
        },
        Candidate {
            token_id: TokenId::MAX,
            score: 3.0,
            eligible: true,
        },
    ];
    let probabilities = softmax(&set.iter().collect::<Vec<_>>());
    for index in 0..3 {
        assert_eq!(
            rank_at(index, &probabilities),
            oracle_rank_for(probabilities[index].token_id, &probabilities),
            "index {index}"
        );
    }
}

fn penalty_request(history: Vec<TokenId>, start: TokenId, count: usize) -> SamplingRequest {
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("penalty").unwrap(),
        vec![1.0; count],
        bit_tokenizer(count as u32, start, false),
    );
    request.token_history = history;
    request
}

fn assert_penalties_match(request: &SamplingRequest, context: &str) {
    let start = request.tokenizer.as_ref().unwrap().token_id_range.start;
    let count = request.vocabulary_size as usize;
    let mut rng = Rng(11);
    let scores: Vec<Candidate> = (0..count)
        .map(|index| Candidate {
            token_id: start.saturating_add(index as u32),
            score: rng.score(),
            eligible: true,
        })
        .collect();
    let mut actual = scores.clone();
    let mut expected = scores;
    let actual_result = apply_penalties(request, &mut actual);
    let expected_result = oracle_apply_penalties(request, &mut expected);
    assert_eq!(
        format!("{actual_result:?}"),
        format!("{expected_result:?}"),
        "{context}"
    );
    if actual_result.is_ok() {
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(
                actual.score.to_bits(),
                expected.score.to_bits(),
                "{context}"
            );
        }
    }
}

#[test]
fn penalties_match_the_untrimmed_pass_including_errors_and_foreign_tokens() {
    let mut rng = Rng(0x9e7a);
    for trial in 0..1500 {
        let count = 1 + (rng.next_u64() % 300) as usize;
        let start = pick(&mut rng, &[0, 0, 9, TokenId::MAX - 20]);
        let history = (0..pick(&mut rng, &[0, 1, 30, 400]))
            .map(|_| match rng.next_u64() % 6 {
                0 => TokenId::MAX,
                1 => start.saturating_add(count as u32 + (rng.next_u64() % 30) as u32),
                2 => start.wrapping_sub(1),
                _ => start.saturating_add((rng.next_u64() % count as u64) as u32),
            })
            .collect();
        let mut request = penalty_request(history, start, count);
        request.parameters.repetition_penalty = pick(
            &mut rng,
            &[None, Some(1.1), Some(0.4), Some(0.0), Some(f32::INFINITY)],
        );
        request.parameters.frequency_penalty =
            pick(&mut rng, &[None, Some(0.25), Some(-1.0), Some(f32::NAN)]);
        request.parameters.presence_penalty = pick(&mut rng, &[None, Some(0.5), Some(-0.1)]);
        assert_penalties_match(&request, &format!("trial {trial}"));
    }
}

#[test]
fn an_invalid_penalty_is_reported_only_when_a_history_token_is_a_candidate() {
    let inside = penalty_request(vec![2, 2, 3], 0, 8);
    let outside = penalty_request(vec![100, 200], 0, 8);
    for (rep, freq, presence) in [
        (Some(-1.0), None, None),
        (None, Some(-1.0), None),
        (None, None, Some(-1.0)),
        (Some(-1.0), Some(-1.0), Some(-1.0)),
    ] {
        for (request, reports) in [(&inside, true), (&outside, false)] {
            let mut request = request.clone();
            request.parameters.repetition_penalty = rep;
            request.parameters.frequency_penalty = freq;
            request.parameters.presence_penalty = presence;
            let mut candidates = candidates_from(&[1.0; 8]);
            let result = apply_penalties(&request, &mut candidates);
            assert_eq!(result.is_err(), reports, "{rep:?} {freq:?} {presence:?}");
            assert_penalties_match(&request, &format!("{rep:?} {freq:?} {presence:?}"));
        }
    }
}

#[test]
fn penalties_apply_in_the_order_repetition_frequency_presence() {
    // Scores where the order changes the bits: dividing then subtracting is
    // not subtracting then dividing.
    let mut request = penalty_request(vec![0, 0, 0, 1], 0, 4);
    request.parameters.repetition_penalty = Some(1.3);
    request.parameters.frequency_penalty = Some(0.37);
    request.parameters.presence_penalty = Some(0.11);
    let mut candidates = candidates_from(&[2.5, 0.75, -1.25, 9.0]);
    apply_penalties(&request, &mut candidates).unwrap();
    let expected = {
        let rep = |score: f32| {
            if score > 0.0 {
                score / 1.3
            } else {
                score * 1.3
            }
        };
        [
            rep(2.5) - 0.37 * 3.0 - 0.11,
            rep(0.75) - 0.37 * 1.0 - 0.11,
            -1.25,
            9.0,
        ]
    };
    for (candidate, expected) in candidates.iter().zip(expected) {
        assert_eq!(candidate.score.to_bits(), expected.to_bits());
    }
}

// ---------------------------------------------------------------------------
// Candidates selected on the Device (`keep-sampling-on-device`): when the host
// accepts them, every field of the result is what the whole row gives.
// ---------------------------------------------------------------------------

use super::device::candidates_after_cuts;
use crate::TensorResourceId;
use magnetar_provider_api::provider_api::{
    RowSelection, RowSelectionRequest, SamplingCandidateRequest, SamplingCandidates,
};

/// What `ProviderExecutionApi::select_sampling_candidates` specifies, over
/// host scores.
fn provider_candidates(
    scores: &[f32],
    request: &SamplingCandidateRequest,
    allowed: Option<&AllowedTokens>,
) -> Option<SamplingCandidates> {
    let eligible = |column: usize| {
        scores[column].is_finite()
            && allowed.is_none_or(|allowed| allowed.contains(column))
            && !request
                .excluded
                .iter()
                .any(|range| range.contains(&(column as u64)))
    };
    let always = |column: usize| request.always.binary_search(&(column as u32)).is_ok();
    let maximum = (0..scores.len())
        .filter(|column| eligible(*column) && !always(*column))
        .map(|column| scores[column])
        .reduce(f32::max)?;
    let cut = maximum - request.margin;
    let kept = (0..scores.len())
        .filter(|column| eligible(*column) && (always(*column) || scores[*column] >= cut))
        .map(|column| (column as u32, scores[column]))
        .collect::<Vec<_>>();
    let counted = kept
        .iter()
        .filter(|(column, _)| !always(*column as usize))
        .count();
    (counted <= request.limit as usize).then_some(SamplingCandidates { cut, scores: kept })
}

/// What `ProviderExecutionApi::select_greedy_column` specifies, over host
/// scores.
fn provider_column(
    scores: &[f32],
    excluded: &[std::ops::Range<u64>],
    temperature: f32,
    allowed: Option<&AllowedTokens>,
) -> Option<u64> {
    let unit = if temperature == 0.0 { 1.0 } else { temperature };
    (0..scores.len() as u64)
        .filter(|column| !excluded.iter().any(|range| range.contains(column)))
        .filter(|column| allowed.is_none_or(|allowed| allowed.contains(*column as usize)))
        .filter(|column| scores[*column as usize].is_finite())
        .map(|column| (scores[column as usize] / unit, column))
        .reduce(|best, other| if other.0 > best.0 { other } else { best })
        .map(|(_, column)| column)
}

/// The result of `request` from what the Device answers; `None` where the row
/// is downloaded.
fn device_outcome(request: &SamplingRequest) -> Option<Result<SamplingResult, SamplingError>> {
    let Some(LogitsReference::HostScores(scores)) = &request.logits else {
        panic!("host scores");
    };
    let mut without_logits = request.clone();
    without_logits.logits = Some(LogitsReference::HostScores(Vec::new()));
    without_logits.vocabulary_size = 0;
    let plan = device_selection_plan(&without_logits, scores.len())?;
    let answer = match &plan {
        DeviceSelectionPlan::Greedy {
            excluded,
            temperature,
            allowed,
            ..
        } => RowSelection::Column(provider_column(
            scores,
            excluded,
            *temperature,
            allowed.as_ref(),
        )?),
        DeviceSelectionPlan::Candidates {
            request, allowed, ..
        } => RowSelection::Candidates(provider_candidates(scores, request, allowed.as_ref())?),
    };
    let selection = plan.settle(&answer)?;
    Some(device_selection_result(&without_logits, &selection))
}

#[test]
fn device_candidates_give_the_whole_rows_result_bit_for_bit() {
    let mut rng = Rng(0xd371_ce5e);
    let (mut drawn, mut greedy, mut penalized, mut masked) = (0, 0, 0, 0);
    for round in 0..24_000 {
        let request = random_request(&mut rng, round);
        let Some(actual) = device_outcome(&request) else {
            continue;
        };
        let expected = oracle_select_next_token(&request);
        assert_same_outcome(&actual, &expected, &format!("round {round}"));
        let mode = actual
            .expect("an accepted selection has a token")
            .selection_mode;
        match mode {
            SamplingSelectionMode::Stochastic => drawn += 1,
            _ => greedy += 1,
        }
        penalized += usize::from(penalties_enabled(&request.parameters));
        let ids = &request.parameters.allowed_token_ids;
        masked += usize::from(request.allowed_token_mask.is_some() || ids.is_some());
    }
    assert!(masked > 1_000, "{masked} that allow some tokens only");
    assert!(drawn > 1_500, "{drawn} drawn");
    assert!(greedy > 150, "{greedy} greedy with penalties or cuts");
    assert!(penalized > 1_500, "{penalized} penalized");
}

/// Scores as a model gives them: most columns far below the best ones. Every
/// usual request is settled by a few candidates.
#[test]
fn a_peaked_row_is_settled_by_few_device_candidates() {
    let mut rng = Rng(0x9e_a4ed);
    let columns = 20_000;
    let mut settled = 0;
    for round in 0..200 {
        let mut scores: Vec<f32> = (0..columns)
            .map(|_| (2.0 * normal(&mut rng)) as f32)
            .collect();
        for _ in 0..60 {
            let at = (rng.next_u64() % columns as u64) as usize;
            scores[at] = 16.0 + (normal(&mut rng) * 3.0) as f32;
        }
        let mut request = SamplingRequest::host_scores(
            SamplingRequestId::new(format!("peaked-{round}")).unwrap(),
            scores.clone(),
            bit_tokenizer(columns as u32, 0, true),
        );
        request.parameters.temperature = pick(&mut rng, &[0.6, 0.7, 0.8]);
        request.parameters.top_p = pick(&mut rng, &[Some(0.8), Some(0.95)]);
        request.parameters.top_k = pick(&mut rng, &[None, Some(20)]);
        request.parameters.repetition_penalty = pick(&mut rng, &[None, Some(1.1)]);
        request.token_history = (0..300)
            .map(|_| (rng.next_u64() % columns as u64) as u32)
            .collect();
        request.rng_seed = Some(round);
        let Some(DeviceSelectionPlan::Candidates { request: asked, .. }) =
            device_selection_plan(&request, columns)
        else {
            panic!("a request with cuts is offered to the Provider");
        };
        let returned = provider_candidates(&scores, &asked, None).expect("few candidates");
        assert!(returned.scores.len() < columns / 10, "round {round}");
        let actual = device_outcome(&request).expect("the candidates settle the step");
        assert_same_outcome(
            &actual,
            &oracle_select_next_token(&request),
            &format!("round {round}"),
        );
        settled += 1;
    }
    assert_eq!(settled, 200);
}

/// The temperature can make two scores equal: a column left out, just under
/// the cut, may then tie with the best one returned and come first.
#[test]
fn a_score_the_temperature_brings_down_to_the_cut_settles_nothing() {
    let cut = 1.99_f32;
    let next = f32::from_bits(cut.to_bits() + 1);
    let temperature = (0..1000)
        .map(|step| 1.5 + step as f32 * 0.001)
        .find(|temperature| next / temperature == cut / temperature)
        .expect("a division that rounds the two scores to one");
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("tie").unwrap(),
        Vec::new(),
        bit_tokenizer(16, 0, false),
    );
    request.parameters.temperature = temperature;
    request.parameters.top_k = Some(1);
    let returned = |score| SamplingCandidates {
        cut,
        scores: vec![(5, score)],
    };
    assert_eq!(
        candidates_after_cuts(&request, &returned(next), false),
        None
    );
    let kept =
        candidates_after_cuts(&request, &returned(cut + 1.0), false).expect("clear of the cut");
    assert_eq!(kept.len(), 1);
    // The same for a greedy step.
    request.parameters.top_k = None;
    request.parameters.greedy = true;
    assert_eq!(
        candidates_after_cuts(&request, &returned(next), false),
        None
    );
}

/// When a request allows few tokens, the Device returns all of them: that
/// settles any rule, also those over the whole row. When it allows more, they
/// follow the cuts as a row without a mask does.
#[test]
fn the_tokens_a_mask_leaves_settle_the_step() {
    let mut rng = Rng(0x3a5c_0f11);
    let columns = 2_000_usize;
    let mut settled = BTreeMap::new();
    for round in 0..900 {
        let scores: Vec<f32> = (0..columns)
            .map(|_| (4.0 * normal(&mut rng)) as f32)
            .collect();
        let mut request = SamplingRequest::host_scores(
            SamplingRequestId::new(format!("mask-{round}")).unwrap(),
            scores,
            bit_tokenizer(columns as u32, 0, false),
        );
        let allows = pick(&mut rng, &[1, 2, 9, 256, 257, 1_200, columns]);
        let mut allowed = vec![false; columns];
        while allowed.iter().filter(|allowed| **allowed).count() < allows {
            allowed[(rng.next_u64() % columns as u64) as usize] = true;
        }
        request.allowed_token_mask = Some(allowed.iter().copied().collect());
        let parameters = &mut request.parameters;
        parameters.temperature = pick(&mut rng, &[0.0, 0.3, 0.7, 1.0]);
        parameters.greedy = rng.next_u64().is_multiple_of(4);
        parameters.top_k = pick(&mut rng, &[None, Some(1), Some(20)]);
        parameters.top_p = pick(&mut rng, &[None, Some(0.8), Some(0.95)]);
        parameters.repetition_penalty = pick(&mut rng, &[None, Some(1.1)]);
        request.token_history = (0..200)
            .map(|_| (rng.next_u64() % columns as u64) as u32)
            .collect();
        request.rng_seed = Some(round);
        request.policy.allow_probability_metadata = rng.next_u64().is_multiple_of(2);
        let expected = oracle_select_next_token(&request);
        let (asked, given) = settled.entry(allows).or_insert((0, 0));
        *asked += usize::from(expected.is_ok());
        let Some(actual) = device_outcome(&request) else {
            continue;
        };
        *given += 1;
        assert_same_outcome(&actual, &expected, &format!("round {round}"));
        let token = actual.expect("an accepted selection has a token");
        assert!(allowed[token.selected_token_id as usize]);
    }
    for (allows, (asked, given)) in settled {
        if allows <= 256 {
            assert_eq!(given, asked, "{allows} allowed");
        } else {
            assert!(given > asked / 5, "{given} of {asked}, {allows} allowed");
        }
    }
}

/// A Provider that ignores the mask, or whose answer breaks it, decides
/// nothing.
#[test]
fn an_answer_outside_the_mask_is_not_used() {
    let (mut request, scores) = guarded_request();
    let mut greedy = guarded_greedy_request();
    let mask: AllowedTokens = (0..16).map(|column| column < 12).collect();
    greedy.allowed_token_mask = Some(mask.clone());
    let plan = device_selection_plan(&greedy, 16).expect("a greedy plan");
    assert_eq!(plan.settle(&RowSelection::Column(12)), None);
    let within = DeviceSelection::Column(11);
    assert_eq!(plan.settle(&RowSelection::Column(11)), Some(within));

    let ignoring = honest_answer(&request, &scores);
    request.allowed_token_mask = Some(mask);
    let plan = device_selection_plan(&request, 16).expect("a candidate plan");
    assert_eq!(plan.settle(&RowSelection::Candidates(ignoring)), None);
}

/// The bits of a mask are those of the tokens, and no others.
#[test]
fn a_mask_holds_one_bit_a_token() {
    let mask: AllowedTokens = (0..70).map(|token| token % 3 == 0).collect();
    assert_eq!((mask.len(), mask.words().len()), (70, 2));
    assert!((0..200).all(|token| mask.contains(token) == (token < 70 && token % 3 == 0)));
    assert_eq!(AllowedTokens::from_words(mask.words(), 70), Some(mask));
    for (words, len) in [
        (&[1][..], 65),
        (&[1, 1][..], 64),
        (&[0, 64][..], 70),
        (&[1][..], 0),
    ] {
        assert_eq!(AllowedTokens::from_words(words, len), None, "{len}");
    }
    assert!(AllowedTokens::from_words([], 0).is_some_and(|mask| mask.is_empty()));
    assert!(AllowedTokens::from_words([u64::MAX, 63], 70).is_some());
}

/// Requests a few candidates cannot settle keep the whole row.
#[test]
fn a_rule_over_the_whole_row_is_not_offered_to_the_device() {
    let base = || {
        let mut request = SamplingRequest::host_scores(
            SamplingRequestId::new("whole-row").unwrap(),
            Vec::new(),
            fast_path_tokenizer(16),
        );
        request.parameters.temperature = 0.8;
        request.parameters.top_p = Some(0.9);
        request
    };
    assert!(device_selection_plan(&base(), 16).is_some());
    let refused: [fn(&mut SamplingRequest); 5] = [
        |request| request.policy.allow_provider_assisted = false,
        |request| request.parameters.top_p = None,
        // A mask of another row.
        |request| request.allowed_token_mask = Some([true; 15].into_iter().collect()),
        |request| request.parameters.temperature = f32::NAN,
        |request| {
            request.parameters.greedy = true;
            request.policy.allow_probability_metadata = true;
        },
    ];
    for (index, change) in refused.into_iter().enumerate() {
        let mut request = base();
        change(&mut request);
        assert!(
            device_selection_plan(&request, 16).is_none(),
            "change {index}"
        );
    }
}

// ---------------------------------------------------------------------------
// A Provider's answer that breaks the candidate contract decides nothing: the
// step falls back to the host (`answer_conforms`, the first use of the answer).
// ---------------------------------------------------------------------------

/// A Provider whose only working method answers `select_sampling_candidates`
/// with a fixed answer.
struct FixedCandidates {
    candidates: Option<SamplingCandidates>,
    greedy: Option<u64>,
}

impl magnetar_provider_api::ProviderExecutionApi for FixedCandidates {
    fn submit(
        &self,
        _request: magnetar_provider_api::ProviderExecutionRequest,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionHandle,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn status(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionStatus,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn cancel(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderCancellationOutcome,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn complete(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionResult,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn release(
        &self,
        _handle: magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<(), magnetar_core::provider_status::ProviderExecutionError> {
        unreachable!("the sampler submits nothing")
    }
    fn select_sampling_candidates(
        &self,
        _logits: &TensorResourceId,
        _row: u64,
        _request: &SamplingCandidateRequest,
    ) -> Option<SamplingCandidates> {
        self.candidates.clone()
    }
    fn select_greedy_column(
        &self,
        _logits: &TensorResourceId,
        _row: u64,
        _excluded: &[std::ops::Range<u64>],
        _temperature: f32,
    ) -> Option<u64> {
        self.greedy
    }
}

/// A Provider that finds the selections of several rows in one go: it answers
/// `answers`, and counts how often it is asked and for which rows.
#[derive(Default)]
struct OneAsk {
    answers: Vec<RowSelection>,
    asked: std::sync::Mutex<Vec<Vec<u64>>>,
}

impl magnetar_provider_api::ProviderExecutionApi for OneAsk {
    fn submit(
        &self,
        _request: magnetar_provider_api::ProviderExecutionRequest,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionHandle,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn status(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionStatus,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn cancel(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderCancellationOutcome,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn complete(
        &self,
        _handle: &magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<
        magnetar_provider_api::ProviderExecutionResult,
        magnetar_core::provider_status::ProviderExecutionError,
    > {
        unreachable!("the sampler submits nothing")
    }
    fn release(
        &self,
        _handle: magnetar_provider_api::ProviderExecutionHandle,
    ) -> Result<(), magnetar_core::provider_status::ProviderExecutionError> {
        unreachable!("the sampler submits nothing")
    }
    fn select_rows(
        &self,
        _logits: &TensorResourceId,
        rows: &[(u64, RowSelectionRequest<'_>)],
    ) -> Vec<RowSelection> {
        let rows = rows.iter().map(|(row, _)| *row).collect();
        self.asked.lock().unwrap().push(rows);
        self.answers.clone()
    }
}

/// A drawn step over 16 columns whose best column, 5, is banned.
fn guarded_request() -> (SamplingRequest, Vec<f32>) {
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("guarded").unwrap(),
        Vec::new(),
        fast_path_tokenizer(16),
    );
    request.parameters.temperature = 0.8;
    request.parameters.top_p = Some(0.9);
    request.banned_token_ids = vec![5];
    let mut scores: Vec<f32> = (0..16).map(|column| column as f32 * 3.0).collect();
    scores[5] = 100.0;
    request.logits = Some(LogitsReference::HostScores(scores.clone()));
    (request, scores)
}

/// The answer the Provider gives for `request`, as the contract specifies it.
fn honest_answer(request: &SamplingRequest, scores: &[f32]) -> SamplingCandidates {
    let plan = device_selection_plan(request, scores.len()).expect("a candidate plan");
    let DeviceSelectionPlan::Candidates { request: asked, .. } = plan else {
        panic!("a drawn step with top-p is offered candidates");
    };
    provider_candidates(scores, &asked, None).expect("an honest answer")
}

/// Runs the plan of `request` against a Provider that answers `answer`.
fn selection_with(
    answer: Option<SamplingCandidates>,
    request: &SamplingRequest,
) -> Option<DeviceSelection> {
    let plan = device_selection_plan(request, 16).expect("a candidate plan");
    plan.select(
        &FixedCandidates {
            candidates: answer,
            greedy: None,
        },
        &TensorResourceId::new("guarded-logits"),
        0,
    )
}

#[test]
fn an_honest_candidate_answer_is_accepted() {
    let (request, scores) = guarded_request();
    let answer = honest_answer(&request, &scores);
    assert!(
        selection_with(Some(answer), &request).is_some(),
        "a conforming answer settles the step"
    );
}

#[test]
fn a_candidate_answer_naming_an_excluded_column_falls_back() {
    let (request, scores) = guarded_request();
    let mut answer = honest_answer(&request, &scores);
    // Column 5 is banned, so the Provider must not return it.
    answer.scores.push((5, 100.0));
    answer.scores.sort_by_key(|&(column, _)| column);
    assert_eq!(selection_with(Some(answer), &request), None);
}

#[test]
fn a_candidate_answer_out_of_ascending_order_falls_back() {
    let (request, scores) = guarded_request();
    let mut answer = honest_answer(&request, &scores);
    answer.scores.reverse();
    assert_eq!(selection_with(Some(answer), &request), None);
}

#[test]
fn a_candidate_answer_repeating_a_column_falls_back() {
    let (request, scores) = guarded_request();
    let mut answer = honest_answer(&request, &scores);
    let last = *answer.scores.last().expect("a returned column");
    answer.scores.push(last);
    assert_eq!(selection_with(Some(answer), &request), None);
}

#[test]
fn a_candidate_answer_past_the_row_falls_back() {
    let (request, scores) = guarded_request();
    let mut answer = honest_answer(&request, &scores);
    answer.scores.push((16, 100.0));
    assert_eq!(selection_with(Some(answer), &request), None);
}

#[test]
fn a_candidate_answer_with_a_nan_score_falls_back() {
    let (request, scores) = guarded_request();
    let mut answer = honest_answer(&request, &scores);
    let (_, score) = answer.scores.last_mut().expect("a returned column");
    *score = f32::NAN;
    assert_eq!(selection_with(Some(answer), &request), None);
}

// ---------------------------------------------------------------------------
// A greedy Provider's column is checked like a candidates answer: an excluded
// column or one past the row decides nothing, and the host downloads the row.
// ---------------------------------------------------------------------------

/// A plain greedy request over 16 columns whose column 5 is banned.
fn guarded_greedy_request() -> SamplingRequest {
    let mut request = SamplingRequest::host_scores(
        SamplingRequestId::new("guarded-greedy").unwrap(),
        Vec::new(),
        fast_path_tokenizer(16),
    );
    request.parameters.greedy = true;
    request.parameters.sampling_enabled = false;
    request.banned_token_ids = vec![5];
    request
}

/// The greedy column `column` of a Provider over the guarded greedy request.
fn greedy_selection_with(column: Option<u64>) -> Option<DeviceSelection> {
    let request = guarded_greedy_request();
    let plan = device_selection_plan(&request, 16).expect("a greedy plan");
    assert!(matches!(plan, DeviceSelectionPlan::Greedy { .. }));
    plan.select(
        &FixedCandidates {
            candidates: None,
            greedy: column,
        },
        &TensorResourceId::new("greedy-logits"),
        0,
    )
}

#[test]
fn a_conforming_greedy_column_is_accepted() {
    // Column 3 is the <pad> token and 14, 15 the <extra> and <eos> tokens.
    assert_eq!(
        greedy_selection_with(Some(7)),
        Some(DeviceSelection::Column(7))
    );
}

#[test]
fn a_greedy_column_excluded_from_the_row_falls_back() {
    // Column 5 is banned, so the Provider must not return it.
    assert_eq!(greedy_selection_with(Some(5)), None);
}

#[test]
fn a_greedy_column_past_the_row_falls_back() {
    // Column 16 is the first one past the 16 columns of the row.
    assert_eq!(greedy_selection_with(Some(16)), None);
}

/// The token a step emits for a plain greedy request whose Provider answered
/// `column`: the Device selection when the plan keeps one, otherwise the host
/// path over the row. Mirrors the branch in `inference_api`, where a `None`
/// selection leaves the row to be downloaded and sampled on the host.
fn greedy_step_token(column: Option<u64>) -> TokenId {
    let mut request = guarded_greedy_request();
    let scores: Vec<f32> = (0..16).map(|column| column as f32 * 3.0).collect();
    request.vocabulary_size = 16;
    request.logits = Some(LogitsReference::HostScores(
        scores
            .iter()
            .enumerate()
            .map(|(index, &score)| if index == 5 { 100.0 } else { score })
            .collect(),
    ));
    let plan = device_selection_plan(&request, 16).expect("a greedy plan");
    let selection = plan.select(
        &FixedCandidates {
            candidates: None,
            greedy: column,
        },
        &TensorResourceId::new("greedy-logits"),
        0,
    );
    match selection {
        Some(selection) => {
            device_selection_result(&request, &selection)
                .expect("a Device selection")
                .selected_token_id
        }
        None => {
            crate::select_next_token(&request)
                .expect("the host path over the row")
                .selected_token_id
        }
    }
}

#[test]
fn a_greedy_step_answered_with_an_excluded_column_emits_the_host_argmax() {
    // Column 5 is banned and holds 100.0 in the row, so the host argmax is the
    // largest remaining score: column 15 (45.0), not the Provider's column 5.
    assert_eq!(greedy_step_token(Some(5)), 15);
}

#[test]
fn a_greedy_step_answered_past_the_row_emits_the_host_argmax() {
    // Column 16 is past the 16 columns; the host argmax is still column 15.
    assert_eq!(greedy_step_token(Some(16)), 15);
}

// ---------------------------------------------------------------------------
// The read-back evidence (`keep-sampling-on-device`): a plan counts an
// attempt when it asks the Provider and a settled selection only when the
// answer settles the step; building the plan counts nothing.
// ---------------------------------------------------------------------------

/// The counters a counted plan shares, read out.
fn counted_stats(stats: &super::device::SharedDeviceSelectionStats) -> DeviceSelectionStats {
    stats.lock().unwrap().clone()
}

#[test]
fn a_counted_plan_counts_nothing_until_it_is_asked() {
    let (request, _) = guarded_request();
    let stats = super::device::SharedDeviceSelectionStats::default();
    let _plan =
        device_selection_plan_counted(&request, 16, stats.clone()).expect("a candidate plan");
    assert_eq!(counted_stats(&stats), DeviceSelectionStats::default());
}

#[test]
fn a_counted_candidate_plan_counts_the_attempt_and_the_settled_selection() {
    let (request, scores) = guarded_request();
    let stats = super::device::SharedDeviceSelectionStats::default();
    let plan =
        device_selection_plan_counted(&request, 16, stats.clone()).expect("a candidate plan");
    let answer = honest_answer(&request, &scores);
    let settled = plan.select(
        &FixedCandidates {
            candidates: Some(answer),
            greedy: None,
        },
        &TensorResourceId::new("guarded-logits"),
        0,
    );
    assert!(settled.is_some(), "a conforming answer settles the step");
    assert_eq!(
        counted_stats(&stats),
        DeviceSelectionStats {
            selection_attempts: 1,
            settled_candidate_selections: 1,
            ..DeviceSelectionStats::default()
        }
    );
}

#[test]
fn a_counted_plan_counts_an_attempt_that_does_not_settle() {
    let (request, scores) = guarded_request();
    let stats = super::device::SharedDeviceSelectionStats::default();
    let plan =
        device_selection_plan_counted(&request, 16, stats.clone()).expect("a candidate plan");
    // A Provider that answers nothing: the attempt is counted, no selection
    // settled, and the caller downloads the row.
    let declined = plan.select(
        &FixedCandidates {
            candidates: None,
            greedy: None,
        },
        &TensorResourceId::new("guarded-logits"),
        0,
    );
    assert_eq!(declined, None);
    // An answer that breaks the contract decides nothing either.
    let mut answer = honest_answer(&request, &scores);
    answer.scores.reverse();
    let broke = plan.select(
        &FixedCandidates {
            candidates: Some(answer),
            greedy: None,
        },
        &TensorResourceId::new("guarded-logits"),
        0,
    );
    assert_eq!(broke, None);
    assert_eq!(
        counted_stats(&stats),
        DeviceSelectionStats {
            selection_attempts: 2,
            ..DeviceSelectionStats::default()
        }
    );
}

#[test]
fn a_counted_greedy_plan_counts_the_settled_column() {
    let request = guarded_greedy_request();
    let stats = super::device::SharedDeviceSelectionStats::default();
    let plan = device_selection_plan_counted(&request, 16, stats.clone()).expect("a greedy plan");
    assert!(matches!(plan, DeviceSelectionPlan::Greedy { .. }));
    let settled = plan.select(
        &FixedCandidates {
            candidates: None,
            greedy: Some(7),
        },
        &TensorResourceId::new("greedy-logits"),
        0,
    );
    assert_eq!(settled, Some(DeviceSelection::Column(7)));
    // An excluded column decides nothing: one more attempt, still one settle.
    let excluded = plan.select(
        &FixedCandidates {
            candidates: None,
            greedy: Some(5),
        },
        &TensorResourceId::new("greedy-logits"),
        0,
    );
    assert_eq!(excluded, None);
    assert_eq!(
        counted_stats(&stats),
        DeviceSelectionStats {
            selection_attempts: 2,
            settled_greedy_columns: 1,
            ..DeviceSelectionStats::default()
        }
    );
}

#[test]
fn an_uncounted_plan_counts_nothing() {
    let (request, scores) = guarded_request();
    let plan = device_selection_plan(&request, 16).expect("a candidate plan");
    let answer = honest_answer(&request, &scores);
    assert!(
        plan.select(
            &FixedCandidates {
                candidates: Some(answer),
                greedy: None,
            },
            &TensorResourceId::new("guarded-logits"),
            0,
        )
        .is_some()
    );
}

/// The rows of a pass are asked for in one go, whatever each of them looks for,
/// and each selection is the one its row gets alone.
#[test]
fn the_rows_of_a_pass_are_selected_in_one_ask() {
    let (drawn, scores) = guarded_request();
    let greedy = guarded_greedy_request();
    let stats = super::device::SharedDeviceSelectionStats::default();
    let plan = |request| {
        device_selection_plan_counted(request, 16, stats.clone()).expect("a plan for the Device")
    };
    let (first, second) = (plan(&greedy), plan(&drawn));
    let plans = [(3, &first), (0, &second), (1, &first)];
    let logits = TensorResourceId::new("logits-of-a-pass");
    let candidates = RowSelection::Candidates(honest_answer(&drawn, &scores));
    let ask = |answers: Vec<RowSelection>| {
        let provider = OneAsk {
            answers,
            ..OneAsk::default()
        };
        let selected = select_rows_on_device(&plans, &provider, &logits);
        assert_eq!(*provider.asked.lock().unwrap(), [[3, 0, 1]]);
        selected
    };

    let settled = ask(vec![
        RowSelection::Column(7),
        candidates.clone(),
        RowSelection::Column(2),
    ]);
    let alone = selection_with(Some(honest_answer(&drawn, &scores)), &drawn);
    assert_eq!(
        settled,
        [
            DeviceSelection::Column(7),
            alone.expect("a conforming answer settles the step"),
            DeviceSelection::Column(2),
        ]
    );
    assert_eq!(
        counted_stats(&stats),
        DeviceSelectionStats {
            selection_attempts: 3,
            settled_greedy_columns: 2,
            settled_candidate_selections: 1,
            ..DeviceSelectionStats::default()
        }
    );

    // The first row without a usable answer ends the list: one that is
    // missing, that breaks the contract, or of the other kind.
    let of_one = [DeviceSelection::Column(7)];
    assert_eq!(ask(vec![RowSelection::Column(7)]), of_one);
    for answer in [RowSelection::Column(7), RowSelection::Column(99)] {
        let answers = vec![RowSelection::Column(7), answer, RowSelection::Column(2)];
        assert_eq!(ask(answers), of_one);
    }
    assert_eq!(ask(vec![RowSelection::Column(5), candidates]), []);
    // One answer too many is not read.
    assert_eq!(ask(vec![RowSelection::Column(7); 4]), of_one);
    assert_eq!(counted_stats(&stats).settled_greedy_columns, 2 + 4);

    // Nothing to select asks nothing.
    let provider = OneAsk::default();
    assert_eq!(select_rows_on_device(&[], &provider, &logits), []);
    assert!(provider.asked.lock().unwrap().is_empty());
}
