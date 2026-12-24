//! Sampling steps whose candidates a Provider selects where the logits are
//! (`keep-sampling-on-device`), so that the whole row need not reach the host.
//!
//! A plain greedy step needs one column. Any other step needs the few
//! candidates its rules can still choose: the Provider returns those near the
//! highest score, and the host applies the penalties, the temperature and the
//! cuts to them exactly as [`select_next_token`](super::select_next_token)
//! does to the whole vocabulary. It accepts them only when the columns left
//! out cannot have changed the result; otherwise the caller downloads the row.
//! The token, its rank, its probability and the random stream are therefore
//! the same bits either way.

use super::*;
use crate::TensorResourceId;
use magnetar_provider_api::provider_api::{
    ProviderExecutionApi, SamplingCandidateRequest, SamplingCandidates,
};

/// Past this many candidates, the row is downloaded.
const CANDIDATE_LIMIT: u32 = 16_384;

/// How far below the maximum the Provider looks, in units of the scaled
/// scores, for a request that draws: past [`TOP_P_HEAD_BOUND`], beyond which a
/// candidate no longer counts in top-p's denominator.
const STOCHASTIC_MARGIN: f32 = 18.0;

/// What to ask a Provider for a step, in place of its logits.
pub(crate) enum DeviceSelectionPlan<'a> {
    /// The one column of a plain greedy request, over a row of `columns`
    /// values.
    Greedy {
        excluded: Vec<std::ops::Range<u64>>,
        temperature: f32,
        columns: u64,
    },
    /// The candidates of `sampling`, over a row of `columns` values.
    Candidates {
        sampling: &'a SamplingRequest,
        request: SamplingCandidateRequest,
        columns: u64,
    },
}

impl DeviceSelectionPlan<'_> {
    /// Asks `executor` for the selection over row `row` of `logits`. `None`
    /// when it does not select on the Device or its answer does not settle
    /// the step: the caller then downloads the row.
    pub(crate) fn select(
        &self,
        executor: &dyn ProviderExecutionApi,
        logits: &TensorResourceId,
        row: u64,
    ) -> Option<DeviceSelection> {
        match self {
            Self::Greedy {
                excluded,
                temperature,
                columns,
            } => {
                let column = executor.select_greedy_column(logits, row, excluded, *temperature)?;
                // As for candidates, an answer that breaks the contract
                // decides nothing: the host downloads the row instead.
                column_conforms(column, excluded, *columns)
                    .then_some(DeviceSelection::Column(column))
            }
            Self::Candidates {
                sampling,
                request,
                columns,
            } => {
                let returned = executor.select_sampling_candidates(logits, row, request)?;
                // A Provider's answer that breaks the contract decides nothing:
                // the host downloads the row instead.
                if !answer_conforms(&returned, &request.excluded, *columns) {
                    return None;
                }
                candidates_after_cuts(sampling, &returned).map(DeviceSelection::Candidates)
            }
        }
    }
}

/// What a Provider's answer settles.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DeviceSelection {
    /// The column of a plain greedy request.
    Column(u64),
    /// The candidates left after the cuts, in vocabulary order: what remains
    /// is the draw.
    Candidates(Vec<Candidate>),
}

/// The plan of `request`, whose logits are a row of `columns` values. `None`
/// when a rule needs the whole row, or when the request is invalid: the host
/// path then runs and reports why.
pub(crate) fn device_selection_plan(
    request: &SamplingRequest,
    columns: usize,
) -> Option<DeviceSelectionPlan<'_>> {
    if let Some((excluded, temperature)) = device_greedy_plan(request, columns) {
        return Some(DeviceSelectionPlan::Greedy {
            excluded,
            temperature,
            columns: columns as u64,
        });
    }
    let parameters = &request.parameters;
    let greedy = is_greedy(parameters);
    if !request.policy.allow_provider_assisted
        || !request.processors.is_empty()
        || request.allowed_token_mask.is_some()
        || parameters.allowed_token_ids.is_some()
        // A probability over every candidate, or a draw no cut bounds.
        || (greedy && request.policy.allow_probability_metadata)
        || (!greedy && parameters.top_k.is_none() && parameters.top_p.is_none())
        || validate_temperature(request).is_err()
        || validate_as_sized(request, columns).is_err()
    {
        return None;
    }
    let start = request.tokenizer.as_ref()?.token_id_range.start;
    // A token id is then carried by one column.
    start.checked_add(u32::try_from(columns).ok()?)?;
    let excluded = excluded_candidate_positions(request, columns).ok()?;
    let always = if penalties_enabled(parameters) {
        request
            .token_history
            .iter()
            .filter_map(|token_id| token_id.checked_sub(start))
            .filter(|column| (*column as usize) < columns)
            .collect::<BTreeSet<u32>>()
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    let unit = if parameters.temperature == 0.0 {
        1.0
    } else {
        parameters.temperature
    };
    let margin = if greedy {
        unit
    } else {
        STOCHASTIC_MARGIN * unit
    };
    margin.is_finite().then(|| DeviceSelectionPlan::Candidates {
        sampling: request,
        request: SamplingCandidateRequest {
            excluded: excluded
                .into_iter()
                .map(|range| range.start as u64..range.end as u64)
                .collect(),
            always,
            margin,
            limit: CANDIDATE_LIMIT,
        },
        columns: columns as u64,
    })
}

/// Whether `column` is a column of a row of `columns` values that `excluded`
/// does not rule out.
fn column_conforms(column: u64, excluded: &[std::ops::Range<u64>], columns: u64) -> bool {
    column < columns && !excluded.iter().any(|range| range.contains(&column))
}

/// Whether a Provider's `returned` answer is well formed for a row of
/// `columns` values with the `excluded` columns ruled out: columns strictly
/// ascending (so distinct), each below `columns`, none excluded, and each
/// score finite. Anything else is declined, as every other unusable answer.
fn answer_conforms(
    returned: &SamplingCandidates,
    excluded: &[std::ops::Range<u64>],
    columns: u64,
) -> bool {
    let mut previous: Option<u64> = None;
    returned.scores.iter().all(|&(column, score)| {
        let column = u64::from(column);
        let ascending = previous.is_none_or(|before| column > before);
        previous = Some(column);
        ascending
            && column < columns
            && score.is_finite()
            && !excluded.iter().any(|range| range.contains(&column))
    })
}

/// Validates `request` as if it carried `columns` logits.
pub(super) fn validate_as_sized(
    request: &SamplingRequest,
    columns: usize,
) -> Result<(), SamplingError> {
    let mut sized = request.clone();
    sized.vocabulary_size = u32::try_from(columns).map_err(|_| SamplingError::LogitsInvalid {
        message: "more logits than token ids".into(),
    })?;
    sized.logits = Some(LogitsReference::RuntimeTensor {
        id: "device-logits".into(),
    });
    sized.validate()
}

/// Applies `sampling`'s penalties, temperature and cuts to the candidates a
/// Provider returned. `None` when they do not settle the result: a column left
/// out could be among the k best, or in the nucleus or its denominator.
pub(super) fn candidates_after_cuts(
    sampling: &SamplingRequest,
    returned: &SamplingCandidates,
) -> Option<Vec<Candidate>> {
    let parameters = &sampling.parameters;
    let start = sampling.tokenizer.as_ref()?.token_id_range.start;
    let mut candidates = returned
        .scores
        .iter()
        .map(|&(column, score)| Candidate {
            token_id: start + column,
            score,
            eligible: true,
        })
        .collect::<Vec<_>>();
    if penalties_enabled(parameters) {
        let counts = history_counts(sampling);
        for candidate in &mut candidates {
            if let Some(count) = counts.get(&candidate.token_id) {
                penalize(parameters, *count, candidate).ok()?;
            }
        }
    }
    apply_temperature(sampling, &mut candidates).ok()?;
    // Every column left out scores less than the Provider's cut, so at most
    // `cut` once scaled: rounding keeps the order but can make two equal.
    let cut = if parameters.temperature == 0.0 {
        returned.cut
    } else {
        returned.cut / parameters.temperature
    };
    if !cut.is_finite()
        || candidates
            .iter()
            .any(|candidate| !candidate.score.is_finite())
    {
        return None;
    }
    let above = candidates
        .iter()
        .filter(|candidate| candidate.score > cut)
        .count();
    if above == 0 {
        return None;
    }
    if is_greedy(parameters) {
        return Some(candidates);
    }
    if let Some(top_k) = parameters.top_k {
        if above < top_k as usize {
            return None;
        }
        apply_top_k(Some(top_k), &mut candidates);
        candidates.retain(|candidate| candidate.eligible);
        // The k best are all here: top-p reads nothing else.
        apply_top_p(parameters.top_p, &mut candidates).ok()?;
    } else {
        let max = candidates
            .iter()
            .map(|candidate| candidate.score)
            .fold(f32::NEG_INFINITY, f32::max);
        if cut - max >= TOP_P_HEAD_BOUND {
            return None;
        }
        let head = head_top_p_cut(parameters.top_p?, &candidates, max);
        if !head.reached {
            return None;
        }
        drop_after(head.cutoff, &mut candidates);
    }
    candidates.retain(|candidate| candidate.eligible);
    Some(candidates)
}

/// The result of `request`, whose candidates `selection` settled: what
/// [`select_next_token`](super::select_next_token) returns for the whole row.
pub(crate) fn device_selection_result(
    request: &SamplingRequest,
    selection: &DeviceSelection,
) -> Result<SamplingResult, SamplingError> {
    match selection {
        DeviceSelection::Column(column) => Ok(device_greedy_result(request, *column)),
        DeviceSelection::Candidates(candidates) => select_among(request, candidates),
    }
}
