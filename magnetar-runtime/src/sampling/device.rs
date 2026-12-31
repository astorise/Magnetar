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
    ProviderExecutionApi, RowSelection, RowSelectionRequest, SamplingCandidateRequest,
    SamplingCandidates,
};

/// Past this many candidates, the row is downloaded.
const CANDIDATE_LIMIT: u32 = 16_384;

/// What the Device selections and the full-logit host read-backs of one
/// model did (`keep-sampling-on-device`): counted where they happen, never
/// inferred from phase timings. Every step that reaches the engine's logits
/// decision either settles on the Device or reads its logits row back. When
/// each step materializes at most one row -- one-pass prefills and decode
/// steps -- `full_row_readbacks + settled_greedy_columns +
/// settled_candidate_selections == decode_steps` holds; a multi-pass
/// prefill (a history chunk or a chunked prefill) materializes one row per
/// pass, counted where each pass materializes it, so its read-backs exceed
/// its step count by one row per pass after the first. The sum also exceeds the
/// steps when several sessions share a pass and one of them is not settled: the
/// rows of all come to the host, so a settled step counts in both terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceSelectionStats {
    /// Steps that reached the logits decision since the counters were last
    /// reset: the prefill and every decode step of the requests run.
    pub decode_steps: u64,
    /// Times a step's plan actually asked the Provider for a selection
    /// (`select_rows_on_device` called). Building a plan counts
    /// nothing; an attempt whose answer does not settle the step still
    /// counts, and the step then reads its row back.
    pub selection_attempts: u64,
    /// Steps a Provider's greedy column answer settled.
    pub settled_greedy_columns: u64,
    /// Steps a Provider's candidate answer settled.
    pub settled_candidate_selections: u64,
    /// Logit rows read back to the host in full: one per step that no
    /// selection settled (whether none was attempted -- per-node and
    /// capture steps -- or the attempt did not settle), one per pass of a
    /// multi-pass prefill, whose every pass materializes its own row, and all
    /// the rows of a shared pass with a step that no selection settled.
    pub full_row_readbacks: u64,
    /// The logit values those read-backs brought to the host.
    pub logit_values_read: u64,
}

/// The per-model counters, shared between the engine's selection plans and
/// the loaded model that reports them.
pub(crate) type SharedDeviceSelectionStats = std::sync::Arc<std::sync::Mutex<DeviceSelectionStats>>;

/// Up to this many allowed columns, the Provider returns all of them: no cut
/// has to tell what was left out.
const FEW_COLUMNS: usize = 256;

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
        allowed: Option<AllowedTokens>,
        columns: u64,
        /// The model's counters, when the plan was built to count them.
        stats: Option<SharedDeviceSelectionStats>,
    },
    /// The candidates of `sampling`, over a row of `columns` values.
    Candidates {
        sampling: &'a SamplingRequest,
        request: SamplingCandidateRequest,
        allowed: Option<AllowedTokens>,
        /// How many columns are eligible, when the Provider is asked for all
        /// of them.
        every: Option<usize>,
        columns: u64,
        /// The model's counters, when the plan was built to count them.
        stats: Option<SharedDeviceSelectionStats>,
    },
}

impl DeviceSelectionPlan<'_> {
    /// [`select_rows_on_device`] for the only row `row` of this plan.
    pub(crate) fn select(
        &self,
        executor: &dyn ProviderExecutionApi,
        logits: &TensorResourceId,
        row: u64,
    ) -> Option<DeviceSelection> {
        select_rows_on_device(&[(row, self)], executor, logits).pop()
    }

    /// What the Provider is asked for in the row of this plan.
    fn request(&self) -> RowSelectionRequest<'_> {
        match self {
            Self::Greedy {
                excluded,
                temperature,
                allowed,
                ..
            } => RowSelectionRequest::Greedy {
                excluded,
                temperature: *temperature,
                allowed: allowed.as_ref().map(AllowedTokens::words),
            },
            Self::Candidates {
                request, allowed, ..
            } => RowSelectionRequest::Candidates {
                request,
                allowed: allowed.as_ref().map(AllowedTokens::words),
            },
        }
    }

    /// What `answer` settles. An answer that breaks the contract settles
    /// nothing: the host downloads the row instead.
    pub(super) fn settle(&self, answer: &RowSelection) -> Option<DeviceSelection> {
        match (self, answer) {
            (
                Self::Greedy {
                    excluded,
                    allowed,
                    columns,
                    ..
                },
                RowSelection::Column(column),
            ) => column_conforms(*column, excluded, allowed.as_ref(), *columns)
                .then_some(DeviceSelection::Column(*column)),
            (
                Self::Candidates {
                    sampling,
                    request,
                    allowed,
                    every,
                    columns,
                    ..
                },
                RowSelection::Candidates(returned),
            ) => answer_conforms(returned, &request.excluded, allowed.as_ref(), *columns)
                .then(|| {
                    // A column it did not return has no finite score, and the
                    // host says what that means.
                    let complete = match every {
                        Some(every) => (returned.scores.len() == *every).then_some(true),
                        None => Some(false),
                    };
                    candidates_after_cuts(sampling, returned, complete?)
                })?
                .map(DeviceSelection::Candidates),
            _ => None,
        }
    }

    /// Counts in the plan's stats, when it carries them. A poisoned lock
    /// counts nothing, as the engine's other stats code does.
    fn count(&self, count: impl FnOnce(&mut DeviceSelectionStats)) {
        let stats = match self {
            Self::Greedy { stats, .. } | Self::Candidates { stats, .. } => stats,
        };
        if let Some(stats) = stats
            && let Ok(mut stats) = stats.lock()
        {
            count(&mut stats);
        }
    }

    /// Attaches the model's counters, so the plan's attempts and settled
    /// selections are counted where they happen.
    fn counting(mut self, stats: SharedDeviceSelectionStats) -> Self {
        let slot = match &mut self {
            Self::Greedy { stats, .. } | Self::Candidates { stats, .. } => stats,
        };
        *slot = Some(stats);
        self
    }
}

/// Asks `executor` for the selections of `plans`, each over its row of
/// `logits`, all at once. Gives those of the first rows, up to the first that
/// is not settled: `executor` does not select on the Device, or its answer does
/// not settle the step. The caller then downloads the rows. Counts one attempt
/// for each plan in its stats, when it carries them, and each settled selection
/// that is given.
pub(crate) fn select_rows_on_device(
    plans: &[(u64, &DeviceSelectionPlan<'_>)],
    executor: &dyn ProviderExecutionApi,
    logits: &TensorResourceId,
) -> Vec<DeviceSelection> {
    if plans.is_empty() {
        return Vec::new();
    }
    // An attempt is counted when the Provider is actually asked, never for
    // building the plan.
    let asked: Vec<_> = (plans.iter())
        .map(|(row, plan)| {
            plan.count(|stats| stats.selection_attempts += 1);
            (*row, plan.request())
        })
        .collect();
    let answers = executor.select_rows(logits, &asked);
    (plans.iter().zip(&answers))
        .map_while(|((_, plan), answer)| {
            let selection = plan.settle(answer)?;
            plan.count(|stats| match selection {
                DeviceSelection::Column(_) => stats.settled_greedy_columns += 1,
                DeviceSelection::Candidates(_) => stats.settled_candidate_selections += 1,
            });
            Some(selection)
        })
        .collect()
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
            allowed: allowed_columns(request, columns)?,
            columns: columns as u64,
            stats: None,
        });
    }
    let parameters = &request.parameters;
    let greedy = is_greedy(parameters);
    if !request.policy.allow_provider_assisted
        || !request.processors.is_empty()
        || validate_temperature(request).is_err()
        || validate_as_sized(request, columns).is_err()
    {
        return None;
    }
    let start = request.tokenizer.as_ref()?.token_id_range.start;
    // A token id is then carried by one column.
    start.checked_add(u32::try_from(columns).ok()?)?;
    let excluded = excluded_candidate_positions(request, columns).ok()?;
    let allowed = allowed_columns(request, columns)?;
    let every = (allowed.as_ref()).and_then(|allowed| few_eligible(allowed, &excluded));
    // A probability over every candidate, or a draw no cut bounds.
    let whole = if greedy {
        request.policy.allow_probability_metadata
    } else {
        parameters.top_k.is_none() && parameters.top_p.is_none()
    };
    if every.map_or(whole, |every| every == 0) {
        return None;
    }
    let always = if penalties_enabled(parameters) && every.is_none() {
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
    let margin = match (every, greedy) {
        (Some(_), _) => f32::MAX,
        (None, true) => unit,
        (None, false) => STOCHASTIC_MARGIN * unit,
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
        allowed,
        every,
        columns: columns as u64,
        stats: None,
    })
}

/// The columns, of `columns`, that `request` may choose from by its mask and
/// its list of allowed tokens: `Some(None)` when it has neither. `None` when
/// they are not of this row.
fn allowed_columns(request: &SamplingRequest, columns: usize) -> Option<Option<AllowedTokens>> {
    let mask = request.allowed_token_mask.as_ref();
    if mask.is_some_and(|mask| mask.len() != columns) {
        return None;
    }
    let Some(tokens) = &request.parameters.allowed_token_ids else {
        return Some(mask.cloned());
    };
    let start = request.tokenizer.as_ref()?.token_id_range.start;
    let mut words = vec![0_u64; columns.div_ceil(64)];
    for token in tokens {
        let column = token.checked_sub(start)? as usize;
        if mask.is_none_or(|mask| mask.contains(column)) {
            *words.get_mut(column / 64)? |= 1 << (column % 64);
        }
    }
    AllowedTokens::from_words(words, columns).map(Some)
}

/// How many columns of `allowed` are not `excluded`, when it allows so few that
/// a Provider can return them all.
fn few_eligible(allowed: &AllowedTokens, excluded: &[std::ops::Range<usize>]) -> Option<usize> {
    let count: u32 = allowed.words().iter().map(|word| word.count_ones()).sum();
    (count as usize <= FEW_COLUMNS).then(|| {
        (allowed.words().iter().enumerate())
            .flat_map(|(at, word)| {
                (0..64)
                    .filter(move |bit| word & (1 << bit) != 0)
                    .map(move |bit| 64 * at + bit)
            })
            .filter(|column| !excluded.iter().any(|range| range.contains(column)))
            .count()
    })
}

/// The plan of `request`, counting its attempts and settled selections in
/// `stats`: the read-back evidence of `keep-sampling-on-device`. `None` on
/// the same conditions as `device_selection_plan`.
pub(crate) fn device_selection_plan_counted(
    request: &SamplingRequest,
    columns: usize,
    stats: SharedDeviceSelectionStats,
) -> Option<DeviceSelectionPlan<'_>> {
    device_selection_plan(request, columns).map(|plan| plan.counting(stats))
}

/// Whether `column` is a column of a row of `columns` values that `excluded`
/// does not rule out and `allowed` allows.
fn column_conforms(
    column: u64,
    excluded: &[std::ops::Range<u64>],
    allowed: Option<&AllowedTokens>,
    columns: u64,
) -> bool {
    column < columns
        && !excluded.iter().any(|range| range.contains(&column))
        && allowed.is_none_or(|allowed| allowed.contains(column as usize))
}

/// Whether a Provider's `returned` answer is well formed for a row of
/// `columns` values with the `excluded` columns ruled out: columns strictly
/// ascending (so distinct), each below `columns`, none excluded, all allowed,
/// and each score finite. Anything else is declined, as every other unusable answer.
fn answer_conforms(
    returned: &SamplingCandidates,
    excluded: &[std::ops::Range<u64>],
    allowed: Option<&AllowedTokens>,
    columns: u64,
) -> bool {
    let mut previous: Option<u64> = None;
    returned.scores.iter().all(|&(column, score)| {
        let column = u64::from(column);
        let ascending = previous.is_none_or(|before| column > before);
        previous = Some(column);
        ascending && score.is_finite() && column_conforms(column, excluded, allowed, columns)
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
/// out could be among the k best, or in the nucleus or its denominator. None is
/// left out when they are `complete`.
pub(super) fn candidates_after_cuts(
    sampling: &SamplingRequest,
    returned: &SamplingCandidates,
    complete: bool,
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
    if (!complete && !cut.is_finite())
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
    if !complete && above == 0 {
        return None;
    }
    // The cuts leave the best candidate: they only change its probability, which
    // is asked for when none is left out.
    if is_greedy(parameters) && !complete {
        return Some(candidates);
    }
    if complete || parameters.top_k.is_some() {
        if !complete && above < parameters.top_k? as usize {
            return None;
        }
        apply_top_k(parameters.top_k, &mut candidates);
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
