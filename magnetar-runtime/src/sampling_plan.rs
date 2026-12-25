//! Planning of where logits processing and token selection run.
//!
//! Standalone contract for `keep-sampling-on-device` (B10). Before a request
//! starts, [`plan_sampling`] decides whether its ordered processor chain and
//! token selection run on a Device, run on the Reference path as an explicitly
//! allowed fallback (the reason is recorded), or are rejected with the
//! unsupported processor named. The planner never chooses a Provider or a
//! Device: the caller passes an already resolved [`ProviderSamplingCapability`].
//!
//! [`ReferencePlan::decide`] is the deterministic CPU implementation of the
//! sampling contract. [`DevicePlan::decide`] is a second, independently
//! structured implementation that stands in for a Device: it returns only the
//! policy-required output (one token record) and never materialises a full
//! logits download. Conformance tests compare the two token by token.
//!
//! The generation loop calls this module when a request opts in
//! (`GenerationParameters::device_sampling`, see `generation.rs`). Without the
//! opt-in the loop keeps the production sampler's path unchanged.
//!
//! Parity with production (`sampling.rs`) is part of the contract: min-p is
//! rejected with production's `MinPUnsupported` class, stop tokens are masked
//! by the step index exactly as production masks them, and the eligibility
//! masks (banned and stop tokens) apply before the penalty, temperature and
//! cut processors, as they do in production.

use crate::sampling::{
    Candidate, SamplingRngState, processor_order, sample_index, softmax, splitmix64,
    stream_position, unit_interval,
};
use crate::{GenerationParameters, LogitsProcessorKind, SamplingStopMetadata, TokenId};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
};

/// Whether a request may run sampling on a Device. Off by default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DeviceSamplingOptIn {
    #[default]
    Off,
    On,
}

/// What the planner does when a requested Device plan is not possible.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FallbackPolicy {
    /// Reject before the request starts. The default.
    #[default]
    Reject,
    /// Run on the Reference path and record the reason in the plan.
    AllowReference,
}

/// Processors the Reference executor implements. A chain holding any other
/// kind is rejected whatever the Device supports. `MinP` is not here: the
/// production sampler rejects min-p (`SamplingError::MinPUnsupported`), so
/// the planner rejects it too.
pub const REFERENCE_PROCESSORS: [LogitsProcessorKind; 8] = [
    LogitsProcessorKind::BannedTokenMask,
    LogitsProcessorKind::RepetitionPenalty,
    LogitsProcessorKind::FrequencyPenalty,
    LogitsProcessorKind::PresencePenalty,
    LogitsProcessorKind::Temperature,
    LogitsProcessorKind::TopK,
    LogitsProcessorKind::TopP,
    LogitsProcessorKind::StopTokenMask,
];

/// Greedy or stochastic token selection, derived from [`GenerationParameters`]
/// the same way the existing sampler derives it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectionMode {
    Greedy,
    Stochastic,
}

/// The selection mode for `parameters`.
pub fn selection_mode(parameters: &GenerationParameters) -> SelectionMode {
    if parameters.greedy || !parameters.sampling_enabled || parameters.temperature == 0.0 {
        SelectionMode::Greedy
    } else {
        SelectionMode::Stochastic
    }
}

/// The part of a request that decides the token stream.
///
/// A processor applies only when it is listed in `processors`, and it reads
/// only its own field of `parameters`. A listed processor whose field is unset
/// is the identity.
#[derive(Clone, Debug)]
pub struct SamplingChain {
    /// Processors in application order. The planner never reorders them.
    pub processors: Vec<LogitsProcessorKind>,
    pub parameters: GenerationParameters,
    /// Seed of the RNG stream. Step `n` draws from `sampling_draw(seed, n)`.
    pub seed: u64,
    pub stop: SamplingStopMetadata,
}

impl SamplingChain {
    /// A chain with no stop metadata.
    pub fn new(
        processors: Vec<LogitsProcessorKind>,
        parameters: GenerationParameters,
        seed: u64,
    ) -> Self {
        Self {
            processors,
            parameters,
            seed,
            stop: SamplingStopMetadata::default(),
        }
    }
}

/// A request to plan. Opted out and fail-closed unless the caller changes
/// `opt_in` or `fallback`.
#[derive(Clone, Debug)]
pub struct SamplingPlanRequest {
    pub chain: SamplingChain,
    pub opt_in: DeviceSamplingOptIn,
    pub fallback: FallbackPolicy,
}

impl SamplingPlanRequest {
    /// An opted-out request with the default (rejecting) fallback.
    pub fn new(
        processors: Vec<LogitsProcessorKind>,
        parameters: GenerationParameters,
        seed: u64,
    ) -> Self {
        Self {
            chain: SamplingChain::new(processors, parameters, seed),
            opt_in: DeviceSamplingOptIn::Off,
            fallback: FallbackPolicy::Reject,
        }
    }
}

impl SamplingPlanRequest {
    /// A request whose processors are in the order the production sampler
    /// applies them, taken from [`processor_order`].
    ///
    /// The planner keeps request order, so a caller that wants the production
    /// result builds the request here. The processors listed there that the
    /// planner does not implement are dropped only when `GenerationParameters`
    /// does not ask for them. The token-table masks (invalid, vocabulary range,
    /// special, policy filter) are request-level inputs this contract does not
    /// model. A requested typical-p or allowed-token list is rejected, because
    /// dropping it would change the output silently.
    pub fn from_generation_parameters(
        parameters: GenerationParameters,
        seed: u64,
    ) -> Result<Self, SamplingPlanError> {
        if parameters.min_p.is_some() {
            return Err(SamplingPlanError::MinPUnsupported);
        }
        let mut processors = Vec::new();
        for (position, kind) in processor_order(&parameters).into_iter().enumerate() {
            if REFERENCE_PROCESSORS.contains(&kind) {
                processors.push(kind);
                continue;
            }
            let requested = match kind {
                LogitsProcessorKind::TypicalP => parameters.typical_p.is_some(),
                LogitsProcessorKind::AllowedTokenMask => parameters.allowed_token_ids.is_some(),
                _ => false,
            };
            if requested {
                return Err(SamplingPlanError::NoReferenceImplementation {
                    processor: kind,
                    position,
                });
            }
        }
        Ok(Self::new(processors, parameters, seed))
    }
}

/// The processors and selection modes a resolved Device supports.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProviderSamplingCapability {
    processors: BTreeSet<LogitsProcessorKind>,
    stochastic_selection: bool,
}

impl ProviderSamplingCapability {
    pub fn new(
        processors: impl IntoIterator<Item = LogitsProcessorKind>,
        stochastic_selection: bool,
    ) -> Self {
        Self {
            processors: processors.into_iter().collect(),
            stochastic_selection,
        }
    }

    pub fn supports(&self, processor: LogitsProcessorKind) -> bool {
        self.processors.contains(&processor)
    }

    pub fn supports_stochastic_selection(&self) -> bool {
        self.stochastic_selection
    }
}

/// Why a request runs on the Reference path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReferenceReason {
    /// The request did not opt in to Device sampling.
    DeviceSamplingNotOptedIn,
    /// A listed processor is not supported by the Device. Allowed by policy.
    UnsupportedOnDevice {
        processor: LogitsProcessorKind,
        position: usize,
    },
    /// The request selects stochastically and the Device cannot. Allowed by policy.
    StochasticSelectionUnsupported,
}

#[derive(Clone, Debug)]
pub struct DevicePlan {
    pub chain: SamplingChain,
}

#[derive(Clone, Debug)]
pub struct ReferencePlan {
    pub chain: SamplingChain,
    pub reason: ReferenceReason,
}

#[derive(Clone, Debug)]
pub enum SamplingPlan {
    Device(DevicePlan),
    Reference(ReferencePlan),
}

/// A request the planner refuses before any step runs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SamplingPlanError {
    /// A processor the Device does not support, with no allowed fallback.
    UnsupportedOnDevice {
        processor: LogitsProcessorKind,
        position: usize,
    },
    /// A processor no implementation in this contract can run.
    NoReferenceImplementation {
        processor: LogitsProcessorKind,
        position: usize,
    },
    /// Stochastic selection the Device cannot run, with no allowed fallback.
    StochasticSelectionUnsupported,
    /// Min-p was requested. Production rejects it too, so this is the same
    /// error class (`SamplingError::MinPUnsupported`) whatever the Device.
    MinPUnsupported,
    /// A parameter outside its valid range.
    InvalidRequest { message: String },
    /// Every candidate was masked or non-finite.
    NoEligibleToken,
}

impl fmt::Display for SamplingPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOnDevice {
                processor,
                position,
            } => write!(
                f,
                "processor {processor:?} at position {position} is not supported on Device and no fallback is allowed"
            ),
            Self::NoReferenceImplementation {
                processor,
                position,
            } => write!(
                f,
                "processor {processor:?} at position {position} has no implementation in this sampling contract"
            ),
            Self::StochasticSelectionUnsupported => f.write_str(
                "stochastic selection is not supported on Device and no fallback is allowed",
            ),
            Self::MinPUnsupported => f.write_str("min-p unsupported"),
            Self::InvalidRequest { message } => write!(f, "invalid sampling request: {message}"),
            Self::NoEligibleToken => f.write_str("no eligible token after processing"),
        }
    }
}

impl Error for SamplingPlanError {}

/// Plans one request against a resolved Device capability.
///
/// Order of checks: parameter validation, Reference availability of every
/// processor, opt-in, then Device support. Nothing is decided before the
/// request is complete, and the processor chain is returned in request order.
pub fn plan_sampling(
    request: &SamplingPlanRequest,
    device: &ProviderSamplingCapability,
) -> Result<SamplingPlan, SamplingPlanError> {
    validate(&request.chain.parameters)?;
    for (position, &processor) in request.chain.processors.iter().enumerate() {
        if processor == LogitsProcessorKind::MinP {
            return Err(SamplingPlanError::MinPUnsupported);
        }
        if !REFERENCE_PROCESSORS.contains(&processor) {
            return Err(SamplingPlanError::NoReferenceImplementation {
                processor,
                position,
            });
        }
    }
    if request.opt_in == DeviceSamplingOptIn::Off {
        return Ok(SamplingPlan::Reference(ReferencePlan {
            chain: request.chain.clone(),
            reason: ReferenceReason::DeviceSamplingNotOptedIn,
        }));
    }
    match device_blocker(request, device) {
        None => Ok(SamplingPlan::Device(DevicePlan {
            chain: request.chain.clone(),
        })),
        Some(Blocker::Processor {
            processor,
            position,
        }) => match request.fallback {
            FallbackPolicy::AllowReference => Ok(SamplingPlan::Reference(ReferencePlan {
                chain: request.chain.clone(),
                reason: ReferenceReason::UnsupportedOnDevice {
                    processor,
                    position,
                },
            })),
            FallbackPolicy::Reject => Err(SamplingPlanError::UnsupportedOnDevice {
                processor,
                position,
            }),
        },
        Some(Blocker::Stochastic) => match request.fallback {
            FallbackPolicy::AllowReference => Ok(SamplingPlan::Reference(ReferencePlan {
                chain: request.chain.clone(),
                reason: ReferenceReason::StochasticSelectionUnsupported,
            })),
            FallbackPolicy::Reject => Err(SamplingPlanError::StochasticSelectionUnsupported),
        },
    }
}

enum Blocker {
    Processor {
        processor: LogitsProcessorKind,
        position: usize,
    },
    Stochastic,
}

fn device_blocker(
    request: &SamplingPlanRequest,
    device: &ProviderSamplingCapability,
) -> Option<Blocker> {
    if let Some((position, &processor)) = request
        .chain
        .processors
        .iter()
        .enumerate()
        .find(|(_, processor)| !device.supports(**processor))
    {
        return Some(Blocker::Processor {
            processor,
            position,
        });
    }
    if selection_mode(&request.chain.parameters) == SelectionMode::Stochastic
        && !device.supports_stochastic_selection()
    {
        return Some(Blocker::Stochastic);
    }
    None
}

fn validate(parameters: &GenerationParameters) -> Result<(), SamplingPlanError> {
    if parameters.min_p.is_some() {
        return Err(SamplingPlanError::MinPUnsupported);
    }
    let invalid = |message: &str| SamplingPlanError::InvalidRequest {
        message: message.to_owned(),
    };
    if !parameters.temperature.is_finite() || parameters.temperature < 0.0 {
        return Err(invalid("temperature must be finite and non-negative"));
    }
    if parameters.top_k == Some(0) {
        return Err(invalid("top-k must be at least 1"));
    }
    if let Some(value) = parameters.top_p
        && !(value.is_finite() && value > 0.0 && value <= 1.0)
    {
        return Err(invalid("top-p must be within (0, 1]"));
    }
    if parameters
        .repetition_penalty
        .is_some_and(|value| !(value.is_finite() && value > 0.0))
    {
        return Err(invalid("repetition penalty must be finite and positive"));
    }
    for value in [parameters.frequency_penalty, parameters.presence_penalty]
        .into_iter()
        .flatten()
    {
        if !(value.is_finite() && value >= 0.0) {
            return Err(invalid(
                "frequency and presence penalties must be finite and non-negative",
            ));
        }
    }
    Ok(())
}

/// One decode step's inputs.
#[derive(Clone, Copy, Debug)]
pub struct SamplingStep<'a> {
    /// Logits of this step, indexed by token id.
    pub logits: &'a [f32],
    /// Position of this step in the stream, starting at 0. The stop-minimum
    /// rule reads it, as production does (`SamplingRequest::step_index`).
    pub step_index: u64,
    /// Tokens already committed, read by the penalty processors.
    pub token_history: &'a [TokenId],
    /// The RNG state the previous step returned in
    /// [`StepDecision::updated_rng_state`], threaded the way the generation
    /// loop threads `SamplingRequest::rng_state`. `None` on the first step,
    /// or when no state is threaded: the draw then comes from
    /// `stream_position(seed, step_index)`, as production does.
    pub rng_state: Option<&'a SamplingRngState>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopKind {
    EndOfSequence,
    StopToken,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepDecision {
    pub token_id: TokenId,
    /// Set when the selected token ends generation, per the stop metadata.
    pub stop: Option<StopKind>,
    /// The RNG state after this step, to thread into the next step's
    /// [`SamplingStep::rng_state`]. `Some` only for stochastic selection,
    /// matching `SamplingResult::updated_rng_state` from the production sampler.
    pub updated_rng_state: Option<SamplingRngState>,
    /// The selected token's probability under this plan's own selection
    /// code, as `f32` bits so the decision stays `Eq`. `Some` only for
    /// stochastic selection, whose draw computes the distribution; greedy
    /// selection computes no distribution and reports `None`. Conformance
    /// tests compare these bits against the other plan and against the
    /// production sampler's probability metadata, so the draw quality is
    /// measured from the implementation's own code, not re-computed by a
    /// test.
    pub selected_probability_bits: Option<u32>,
}

/// The result of a simulated Device step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceStepReport {
    pub decision: StepDecision,
    /// Host-visible values this step transferred. Full logits never leave
    /// the Device; the packed token record is the only output. This is the
    /// contract the simulated Device declares, not a measurement: the
    /// host-side [`SamplingStep`] already carries the full logits row, so
    /// no test in this module can measure a host round trip (issue #577).
    pub values_transferred: usize,
}

/// The sampling contract's Reference implementation.
impl ReferencePlan {
    pub fn decide(&self, step: &SamplingStep) -> Result<StepDecision, SamplingPlanError> {
        let scores = reference_scores(&self.chain, step)?;
        let (token_id, probability, updated_rng_state) =
            reference_select(&scores, &self.chain, step)?;
        Ok(StepDecision {
            token_id,
            stop: stop_kind(&self.chain.stop, token_id),
            updated_rng_state,
            selected_probability_bits: probability.map(f32::to_bits),
        })
    }
}

/// A simulated Device: the same contract as the Reference, implemented with
/// kernel-style passes (threshold cuts, bincounts, value-only sorts). It
/// declares that it transfers only the token record; the declaration is not
/// a measurement, because the host-side step already carries the full
/// logits row (issue #577).
impl DevicePlan {
    pub fn decide(&self, step: &SamplingStep) -> Result<DeviceStepReport, SamplingPlanError> {
        let scores = device_scores(&self.chain, step)?;
        let (token_id, probability, updated_rng_state) = device_select(&scores, &self.chain, step)?;
        Ok(DeviceStepReport {
            decision: StepDecision {
                token_id,
                stop: stop_kind(&self.chain.stop, token_id),
                updated_rng_state,
                selected_probability_bits: probability.map(f32::to_bits),
            },
            values_transferred: 1,
        })
    }
}

/// The uniform draw of step `step_index` in the stream seeded by `seed`, in
/// `[0, 1)`, exactly as the production sampler draws it: the stream position
/// is derived once (`stream_position`), then one SplitMix64 step is taken and
/// mapped to `[0, 1)` at `f32` precision. Stateless, so a step's draw never
/// depends on earlier draws. The value is widened to `f64` for the caller.
pub fn sampling_draw(seed: u64, step_index: u64) -> f64 {
    let mut state = stream_position(seed, step_index);
    f64::from(unit_interval(splitmix64(&mut state)))
}

/// Selects the stochastic token with the production sampler's probability
/// and index functions, and returns the token, its probability under the
/// draw and the advanced stream state.
///
/// The stream position comes from the threaded state when there is one, and
/// otherwise from `stream_position(seed, step_index)`, exactly as the
/// production `resolve_stream_state` chooses it. The draw then advances that
/// position once, as `sample_index` does in production. The probability is
/// the one the draw itself computed, so callers read the plan's own draw
/// quality rather than re-computing it.
fn stochastic_select(
    scores: &[f32],
    seed: u64,
    step_index: u64,
    threaded: Option<&SamplingRngState>,
) -> Result<(TokenId, f32, SamplingRngState), SamplingPlanError> {
    let candidates: Vec<Candidate> = scores
        .iter()
        .enumerate()
        .map(|(index, &score)| Candidate {
            token_id: index as TokenId,
            score,
            eligible: score.is_finite(),
        })
        .collect();
    let eligible: Vec<&Candidate> = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .collect();
    if eligible.is_empty() {
        return Err(SamplingPlanError::NoEligibleToken);
    }
    let probabilities = softmax(&eligible);
    let mut state = match threaded {
        Some(threaded) => threaded.stream_position(),
        None => stream_position(seed, step_index),
    };
    let selected = probabilities[sample_index(&probabilities, &mut state)];
    Ok((
        selected.token_id,
        selected.probability,
        SamplingRngState::from_stream(state),
    ))
}

fn stop_kind(stop: &SamplingStopMetadata, token_id: TokenId) -> Option<StopKind> {
    if stop.eos_token_ids.contains(&token_id) {
        Some(StopKind::EndOfSequence)
    } else if stop.stop_token_ids.contains(&token_id) {
        Some(StopKind::StopToken)
    } else {
        None
    }
}

/// Whether stop tokens are masked at this step. Production
/// (`excluded_candidate_positions`) masks stop tokens while the step index is
/// below the minimum, and masks nothing else: EOS is not a stop-mask token.
fn stop_tokens_masked(chain: &SamplingChain, step: &SamplingStep) -> bool {
    chain.stop.mask_stop_tokens_before_minimum
        && chain
            .stop
            .minimum_generated_tokens
            .is_some_and(|minimum| step.step_index < minimum as u64)
}

fn stop_mask_ids(stop: &SamplingStopMetadata) -> impl Iterator<Item = TokenId> + '_ {
    stop.stop_token_ids.iter().copied()
}

/// The eligibility masks. Production applies them before any penalty,
/// temperature or cut, so the planner applies them first too, whatever
/// position the chain lists them in.
fn is_eligibility_mask(kind: LogitsProcessorKind) -> bool {
    matches!(
        kind,
        LogitsProcessorKind::BannedTokenMask | LogitsProcessorKind::StopTokenMask
    )
}

/// Descending by score, ties to the lower index. Scores are finite here.
fn ranking(left: (f32, usize), right: (f32, usize)) -> Ordering {
    right
        .0
        .partial_cmp(&left.0)
        .unwrap_or(Ordering::Equal)
        .then(left.1.cmp(&right.1))
}

fn normalise_logits(logits: &[f32]) -> Vec<f32> {
    logits
        .iter()
        .map(|&score| {
            if score.is_finite() {
                score
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

fn token_counts(history: &[TokenId]) -> BTreeMap<TokenId, u32> {
    let mut counts = BTreeMap::new();
    for &token in history {
        *counts.entry(token).or_insert(0_u32) += 1;
    }
    counts
}

fn reference_scores(
    chain: &SamplingChain,
    step: &SamplingStep,
) -> Result<Vec<f32>, SamplingPlanError> {
    let mut scores = normalise_logits(step.logits);
    for masks in [true, false] {
        for (position, &kind) in chain.processors.iter().enumerate() {
            if is_eligibility_mask(kind) == masks {
                reference_processor(kind, position, chain, step, &mut scores)?;
            }
        }
    }
    Ok(scores)
}

fn reference_processor(
    kind: LogitsProcessorKind,
    position: usize,
    chain: &SamplingChain,
    step: &SamplingStep,
    scores: &mut [f32],
) -> Result<(), SamplingPlanError> {
    let parameters = &chain.parameters;
    match kind {
        LogitsProcessorKind::Temperature => {
            if parameters.temperature != 0.0 {
                for score in scores.iter_mut().filter(|score| score.is_finite()) {
                    *score /= parameters.temperature;
                }
            }
        }
        LogitsProcessorKind::TopK => {
            if let Some(k) = parameters.top_k {
                let mut ranked = finite_entries(scores);
                let keep = k as usize;
                if ranked.len() > keep {
                    ranked.sort_unstable_by(|left, right| ranking(*left, *right));
                    for &(_, index) in &ranked[keep..] {
                        scores[index] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        LogitsProcessorKind::TopP => {
            if let Some(top_p) = parameters.top_p {
                let mut ranked = finite_entries(scores);
                ranked.sort_unstable_by(|left, right| ranking(*left, *right));
                if let Some(&(best, _)) = ranked.first() {
                    let weights: Vec<f32> = ranked
                        .iter()
                        .map(|(score, _)| (*score - best).exp())
                        .collect();
                    let total = weights.iter().fold(0.0_f32, |sum, weight| sum + weight);
                    let mut cumulative = 0.0_f32;
                    let mut keep = ranked.len();
                    for (rank, weight) in weights.iter().enumerate() {
                        cumulative += weight / total;
                        if cumulative >= top_p {
                            keep = rank + 1;
                            break;
                        }
                    }
                    for &(_, index) in &ranked[keep..] {
                        scores[index] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        LogitsProcessorKind::RepetitionPenalty => {
            if let Some(penalty) = parameters.repetition_penalty {
                for token in token_counts(step.token_history).into_keys() {
                    if let Some(score) = scores.get_mut(token as usize).filter(|s| s.is_finite()) {
                        *score = if *score > 0.0 {
                            *score / penalty
                        } else {
                            *score * penalty
                        };
                    }
                }
            }
        }
        LogitsProcessorKind::FrequencyPenalty => {
            if let Some(penalty) = parameters.frequency_penalty {
                for (token, count) in token_counts(step.token_history) {
                    if let Some(score) = scores.get_mut(token as usize).filter(|s| s.is_finite()) {
                        *score -= penalty * count as f32;
                    }
                }
            }
        }
        LogitsProcessorKind::PresencePenalty => {
            if let Some(penalty) = parameters.presence_penalty {
                for token in token_counts(step.token_history).into_keys() {
                    if let Some(score) = scores.get_mut(token as usize).filter(|s| s.is_finite()) {
                        *score -= penalty;
                    }
                }
            }
        }
        LogitsProcessorKind::BannedTokenMask => {
            for &token in &parameters.banned_token_ids {
                if let Some(score) = scores.get_mut(token as usize) {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
        LogitsProcessorKind::StopTokenMask => {
            if stop_tokens_masked(chain, step) {
                for token in stop_mask_ids(&chain.stop) {
                    if let Some(score) = scores.get_mut(token as usize) {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }
        }
        _ => {
            return Err(SamplingPlanError::NoReferenceImplementation {
                processor: kind,
                position,
            });
        }
    }
    Ok(())
}

fn finite_entries(scores: &[f32]) -> Vec<(f32, usize)> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, &score)| (score, index))
        .collect()
}

fn reference_select(
    scores: &[f32],
    chain: &SamplingChain,
    step: &SamplingStep,
) -> Result<(TokenId, Option<f32>, Option<SamplingRngState>), SamplingPlanError> {
    let eligible = finite_entries(scores);
    match selection_mode(&chain.parameters) {
        SelectionMode::Greedy => {
            let mut best: Option<(f32, usize)> = None;
            for &(score, index) in &eligible {
                if best.is_none_or(|(best_score, _)| score > best_score) {
                    best = Some((score, index));
                }
            }
            best.map(|(_, index)| (index as TokenId, None, None))
                .ok_or(SamplingPlanError::NoEligibleToken)
        }
        SelectionMode::Stochastic => {
            stochastic_select(scores, chain.seed, step.step_index, step.rng_state)
                .map(|(token_id, probability, state)| (token_id, Some(probability), Some(state)))
        }
    }
}

fn device_scores(
    chain: &SamplingChain,
    step: &SamplingStep,
) -> Result<Vec<f32>, SamplingPlanError> {
    let mut buffer = normalise_logits(step.logits);
    for masks in [true, false] {
        for (position, &kind) in chain.processors.iter().enumerate() {
            if is_eligibility_mask(kind) == masks {
                device_kernel(kind, position, chain, step, &mut buffer)?;
            }
        }
    }
    Ok(buffer)
}

/// Masks every finite value that is not kept by a threshold cut: values above
/// `threshold` are kept, and `ties_to_keep` values equal to it are kept from
/// the lowest index up.
fn mask_by_threshold(buffer: &mut [f32], threshold: f32, mut ties_to_keep: usize) {
    for value in buffer.iter_mut() {
        if !value.is_finite() || *value > threshold {
            continue;
        }
        if *value == threshold && ties_to_keep > 0 {
            ties_to_keep -= 1;
            continue;
        }
        *value = f32::NEG_INFINITY;
    }
}

fn descending_values(buffer: &[f32]) -> Vec<f32> {
    let mut values: Vec<f32> = buffer.iter().copied().filter(|v| v.is_finite()).collect();
    values.sort_unstable_by(|left, right| right.partial_cmp(left).unwrap_or(Ordering::Equal));
    values
}

fn device_kernel(
    kind: LogitsProcessorKind,
    position: usize,
    chain: &SamplingChain,
    step: &SamplingStep,
    buffer: &mut [f32],
) -> Result<(), SamplingPlanError> {
    let parameters = &chain.parameters;
    match kind {
        LogitsProcessorKind::Temperature => {
            if parameters.temperature != 0.0 {
                let temperature = parameters.temperature;
                for value in buffer.iter_mut().filter(|v| v.is_finite()) {
                    *value /= temperature;
                }
            }
        }
        LogitsProcessorKind::TopK => {
            if let Some(k) = parameters.top_k {
                let keep = k as usize;
                let values = descending_values(buffer);
                if values.len() > keep {
                    if keep == 0 {
                        buffer.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
                    } else {
                        let threshold = values[keep - 1];
                        let above = values.iter().filter(|v| **v > threshold).count();
                        mask_by_threshold(buffer, threshold, keep - above);
                    }
                }
            }
        }
        LogitsProcessorKind::TopP => {
            if let Some(top_p) = parameters.top_p {
                let values = descending_values(buffer);
                if let Some(&best) = values.first() {
                    let total = values
                        .iter()
                        .fold(0.0_f32, |sum, value| sum + (*value - best).exp());
                    let mut cumulative = 0.0_f32;
                    let mut cut = values.len() - 1;
                    for (rank, value) in values.iter().enumerate() {
                        cumulative += (*value - best).exp() / total;
                        if cumulative >= top_p {
                            cut = rank;
                            break;
                        }
                    }
                    let cutoff = values[cut];
                    let above = values.iter().filter(|v| **v > cutoff).count();
                    mask_by_threshold(buffer, cutoff, cut + 1 - above);
                }
            }
        }
        LogitsProcessorKind::RepetitionPenalty
        | LogitsProcessorKind::FrequencyPenalty
        | LogitsProcessorKind::PresencePenalty => {
            let mut seen = vec![0_u32; buffer.len()];
            for &token in step.token_history {
                if let Some(slot) = seen.get_mut(token as usize) {
                    *slot += 1;
                }
            }
            for (index, value) in buffer.iter_mut().enumerate() {
                let count = seen[index];
                if count == 0 || !value.is_finite() {
                    continue;
                }
                match kind {
                    LogitsProcessorKind::RepetitionPenalty => {
                        if let Some(penalty) = parameters.repetition_penalty {
                            *value = if *value > 0.0 {
                                *value / penalty
                            } else {
                                *value * penalty
                            };
                        }
                    }
                    LogitsProcessorKind::FrequencyPenalty => {
                        if let Some(penalty) = parameters.frequency_penalty {
                            *value -= penalty * count as f32;
                        }
                    }
                    _ => {
                        if let Some(penalty) = parameters.presence_penalty {
                            *value -= penalty;
                        }
                    }
                }
            }
        }
        LogitsProcessorKind::BannedTokenMask => {
            for &token in &parameters.banned_token_ids {
                if let Some(value) = buffer.get_mut(token as usize) {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
        LogitsProcessorKind::StopTokenMask => {
            if stop_tokens_masked(chain, step) {
                for token in stop_mask_ids(&chain.stop) {
                    if let Some(value) = buffer.get_mut(token as usize) {
                        *value = f32::NEG_INFINITY;
                    }
                }
            }
        }
        _ => {
            return Err(SamplingPlanError::NoReferenceImplementation {
                processor: kind,
                position,
            });
        }
    }
    Ok(())
}

fn device_select(
    buffer: &[f32],
    chain: &SamplingChain,
    step: &SamplingStep,
) -> Result<(TokenId, Option<f32>, Option<SamplingRngState>), SamplingPlanError> {
    let best = buffer
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !best.is_finite() {
        return Err(SamplingPlanError::NoEligibleToken);
    }
    match selection_mode(&chain.parameters) {
        SelectionMode::Greedy => buffer
            .iter()
            .position(|v| *v == best)
            .map(|index| (index as TokenId, None, None))
            .ok_or(SamplingPlanError::NoEligibleToken),
        SelectionMode::Stochastic => {
            stochastic_select(buffer, chain.seed, step.step_index, step.rng_state)
                .map(|(token_id, probability, state)| (token_id, Some(probability), Some(state)))
        }
    }
}

#[cfg(test)]
mod tests;
