//! The sampler as it was before the vocabulary-sized passes were trimmed:
//! `select_next_token` and the functions it changed, kept verbatim (renamed)
//! as the reference the tests compare the current ones against, bit for bit.

use super::*;

pub(super) fn oracle_apply_penalties(
    request: &SamplingRequest,
    candidates: &mut [Candidate],
) -> Result<(), SamplingError> {
    if !penalties_enabled(&request.parameters) {
        return Ok(());
    }
    let counts = request.token_history.iter().fold(
        BTreeMap::<TokenId, u32>::new(),
        |mut counts, token_id| {
            *counts.entry(*token_id).or_default() += 1;
            counts
        },
    );
    for candidate in candidates {
        let count = counts.get(&candidate.token_id).copied().unwrap_or_default() as f32;
        if count == 0.0 {
            continue;
        }
        if let Some(penalty) = request.parameters.repetition_penalty {
            if penalty <= 0.0 || !penalty.is_finite() {
                return Err(SamplingError::RepetitionPenaltyInvalid);
            }
            // Multiplicative, matching Hugging Face's
            // `RepetitionPenaltyLogitsProcessor`: `1.0` is the no-op value
            // (dividing/multiplying by 1.0 leaves the score unchanged), a
            // value above `1.0` discourages the token, and a value below
            // `1.0` encourages it. A positive score is divided down toward
            // zero (never sign-flipped by the penalty); a non-positive
            // score is multiplied, which pushes it further negative --
            // both directions make a repeated token less attractive
            // without an additive constant that would need its own scale
            // relative to the model's logits (#52: the previous `score -=
            // penalty` had no no-op value other than `0.0`, so the
            // conventional "no penalty" value `1.0` silently degraded
            // every generation that passed it).
            candidate.score = if candidate.score > 0.0 {
                candidate.score / penalty
            } else {
                candidate.score * penalty
            };
        }
        if let Some(penalty) = request.parameters.frequency_penalty {
            if penalty < 0.0 || !penalty.is_finite() {
                return Err(SamplingError::FrequencyPenaltyInvalid);
            }
            candidate.score -= penalty * count;
        }
        if let Some(penalty) = request.parameters.presence_penalty {
            if penalty < 0.0 || !penalty.is_finite() {
                return Err(SamplingError::PresencePenaltyInvalid);
            }
            candidate.score -= penalty;
        }
    }
    Ok(())
}

pub(super) fn oracle_apply_top_p(
    top_p: Option<f32>,
    candidates: &mut [Candidate],
) -> Result<(), SamplingError> {
    let Some(top_p) = top_p else {
        return Ok(());
    };
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(SamplingError::TopPInvalid {
            message: "top-p must be within (0, 1]".into(),
        });
    }
    let mut eligible = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .copied()
        .collect::<Vec<_>>();
    // Nucleus selection is inherently ordered: the cut depends on where the
    // running total crosses top_p, so this sort cannot be reduced to a
    // partition. When top-k ran first it is a sort of k elements, not of the
    // whole vocabulary.
    eligible.sort_unstable_by(|left, right| {
        candidate_order((left.score, left.token_id), (right.score, right.token_id))
    });
    let probabilities = oracle_softmax(&eligible.iter().collect::<Vec<_>>());
    let mut cumulative = 0.0;
    let mut cutoff = None;
    for candidate in probabilities {
        cumulative += candidate.probability;
        cutoff = Some((candidate.score, candidate.token_id));
        if cumulative >= top_p {
            break;
        }
    }
    // The kept set is a prefix of the ranking, so everything worse than the
    // last kept candidate is dropped -- no per-candidate set lookup needed.
    let Some(cutoff) = cutoff else {
        return Ok(());
    };
    for candidate in candidates.iter_mut().filter(|candidate| candidate.eligible) {
        if candidate_order((candidate.score, candidate.token_id), cutoff).is_gt() {
            candidate.eligible = false;
        }
    }
    Ok(())
}

pub(super) fn oracle_softmax(candidates: &[&Candidate]) -> Vec<ProbabilityCandidate> {
    let max = candidates
        .iter()
        .map(|candidate| candidate.score)
        .fold(f32::NEG_INFINITY, f32::max);
    let denom = candidates
        .iter()
        .map(|candidate| (candidate.score - max).exp())
        .sum::<f32>();
    candidates
        .iter()
        .map(|candidate| ProbabilityCandidate {
            token_id: candidate.token_id,
            score: candidate.score,
            probability: (candidate.score - max).exp() / denom,
        })
        .collect()
}

/// Rank of `token_id` in the candidate ranking, 1 being the highest scoring.
///
/// Counting how many candidates outrank the selected one is O(n) and allocates
/// nothing, where cloning and sorting the whole set to read one position was
/// O(n log n) plus a full copy on every generated token.
pub(super) fn oracle_rank_for(token_id: TokenId, probabilities: &[ProbabilityCandidate]) -> usize {
    let Some(selected) = probabilities
        .iter()
        .find(|candidate| candidate.token_id == token_id)
    else {
        return 1;
    };
    let selected = (selected.score, selected.token_id);
    probabilities
        .iter()
        .filter(|candidate| {
            candidate_order((candidate.score, candidate.token_id), selected).is_lt()
        })
        .count()
        + 1
}

pub(super) fn oracle_select_next_token(
    request: &SamplingRequest,
) -> Result<SamplingResult, SamplingError> {
    request.validate()?;
    for processor in &request.processors {
        if processor.authority.has_external_authority() {
            return Err(SamplingError::ProcessorUnsupported {
                message: format!("processor '{}' requests external authority", processor.id),
            });
        }
    }

    let scores = request
        .logits
        .as_ref()
        .ok_or(SamplingError::LogitsUnavailable)?
        .host_scores(&request.policy)?;
    if let Some(selected) = fast_greedy_selection(request, scores)? {
        return Ok(SamplingResult {
            request_id: request.request_id.clone(),
            selected_token_id: selected.token_id,
            selection_mode: SamplingSelectionMode::Greedy,
            token_rank: Some(selected.rank),
            token_probability: None,
            token_log_probability: None,
            finish_hint: finish_hint_for(request, selected.token_id),
            diagnostics: diagnostics_for(request, SamplingSelectionMode::Greedy),
            updated_rng_state: None,
        });
    }
    let tokenizer =
        request
            .tokenizer
            .as_ref()
            .ok_or_else(|| SamplingError::TokenizerMetadataMissing {
                message: "sampling requires tokenizer metadata".into(),
            })?;
    let mut candidates = scores
        .iter()
        .enumerate()
        .map(|(index, score)| {
            let token_id = tokenizer.token_id_range.start.saturating_add(index as u32);
            Candidate {
                token_id,
                score: *score,
                eligible: score.is_finite(),
            }
        })
        .collect::<Vec<_>>();

    apply_token_constraints(request, &mut candidates)?;
    oracle_apply_penalties(request, &mut candidates)?;
    apply_temperature(request, &mut candidates)?;
    apply_top_k(request.parameters.top_k, &mut candidates);
    oracle_apply_top_p(request.parameters.top_p, &mut candidates)?;

    let selection_mode = if request.parameters.greedy
        || !request.parameters.sampling_enabled
        || request.parameters.temperature == 0.0
    {
        SamplingSelectionMode::Greedy
    } else {
        SamplingSelectionMode::Stochastic
    };
    let probability_allowed = request.policy.allow_probability_metadata;
    let mut stream_state = 0_u64;
    let selected = match selection_mode {
        // Greedy needs the best candidate, its rank and, only when the policy
        // reports it, its probability: computed straight from the eligible
        // candidates, with the same `max`, the same `exp` sum in the same
        // order and the same `candidate_order` as [`softmax`] and
        // [`rank_for`], so the result is bit-identical without building two
        // vocabulary-sized vectors and taking every `exp` twice.
        SamplingSelectionMode::Greedy | SamplingSelectionMode::ProviderAssisted => {
            greedy_selection(&candidates, probability_allowed)?
        }
        SamplingSelectionMode::Stochastic => {
            let eligible = candidates
                .iter()
                .filter(|candidate| candidate.eligible)
                .collect::<Vec<_>>();
            if eligible.is_empty() {
                return Err(SamplingError::NoEligibleToken);
            }
            let probabilities = oracle_softmax(&eligible);
            stream_state = resolve_stream_state(request, &probabilities);
            let selected = probabilities[sample_index(&probabilities, &mut stream_state)];
            SelectedCandidate {
                token_id: selected.token_id,
                probability: selected.probability,
                rank: oracle_rank_for(selected.token_id, &probabilities),
            }
        }
    };
    let updated_rng_state = matches!(selection_mode, SamplingSelectionMode::Stochastic)
        .then(|| SamplingRngState::from_stream(stream_state));

    Ok(SamplingResult {
        request_id: request.request_id.clone(),
        selected_token_id: selected.token_id,
        selection_mode,
        token_rank: Some(selected.rank),
        token_probability: probability_allowed.then_some(selected.probability),
        token_log_probability: probability_allowed.then_some(selected.probability.ln()),
        finish_hint: finish_hint_for(request, selected.token_id),
        diagnostics: diagnostics_for(request, selection_mode),
        updated_rng_state,
    })
}
