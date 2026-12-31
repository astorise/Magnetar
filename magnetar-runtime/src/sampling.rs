//! Sampling and logits processing contract.
//!
//! Sampling is the Runtime-owned boundary that consumes token logits or
//! equivalent next-token scores and returns a token ID. It is token based: it
//! does not decode text, advance KV cache, select Providers or Devices, or
//! grant processors filesystem, network, Git, secrets, workspace, or process
//! authority.

use crate::{
    CorrelationId, DeviceBinding, GenerationParameters, HostStagingPolicy,
    LogitsProcessorReference, MemoryAllocationClass, MemoryAllocationOwner,
    MemoryAllocationRequest, MemoryManager, MemoryPlacement, ProviderBinding, ResourceAffinity,
    SpecialTokenKind, TokenId, TokenizerMetadata,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    sync::Arc,
};

mod device;
pub use device::DeviceSelectionStats;
pub(crate) use device::{
    DeviceSelection, DeviceSelectionPlan, SharedDeviceSelectionStats,
    device_selection_plan_counted, device_selection_result, select_rows_on_device,
};
// Only tests still build a plan without the model's counters.
#[cfg(test)]
pub(crate) use device::device_selection_plan;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SamplingRequestId(String);

impl SamplingRequestId {
    pub fn new(value: impl Into<String>) -> Result<Self, SamplingError> {
        let value = value.into();
        validate_identity(&value, "sampling request id")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SamplingRequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The candidates that a step may choose from: one bit for each of them, in
/// their order. A clone shares the bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllowedTokens {
    words: Arc<[u64]>,
    len: usize,
}

impl AllowedTokens {
    /// The `len` first bits of `words`, from the lowest bit of the first word
    /// on. `None` when `words` does not have the length of `len` bits, or has
    /// a bit past them.
    pub fn from_words(words: impl Into<Arc<[u64]>>, len: usize) -> Option<Self> {
        let words = words.into();
        let past = match len % 64 {
            0 => 0,
            used => u64::MAX << used,
        };
        let fits =
            words.len() == len.div_ceil(64) && words.last().is_none_or(|last| last & past == 0);
        fits.then_some(Self { words, len })
    }

    /// How many candidates it says something of.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it says something of no candidate.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bits, from the lowest of the first word on.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Whether the candidate at `index` is allowed.
    pub fn contains(&self, index: usize) -> bool {
        (self.words.get(index / 64)).is_some_and(|word| word & (1 << (index % 64)) != 0)
    }
}

impl FromIterator<bool> for AllowedTokens {
    fn from_iter<I: IntoIterator<Item = bool>>(allowed: I) -> Self {
        let (mut words, mut len) = (Vec::new(), 0);
        for allowed in allowed {
            if len % 64 == 0 {
                words.push(0);
            }
            words[len / 64] |= u64::from(allowed) << (len % 64);
            len += 1;
        }
        Self {
            words: words.into(),
            len,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingRequest {
    pub request_id: SamplingRequestId,
    pub logits: Option<LogitsReference>,
    pub vocabulary_size: u32,
    pub step_index: usize,
    pub token_history: Vec<TokenId>,
    pub tokenizer: Option<TokenizerMetadata>,
    pub parameters: GenerationParameters,
    pub processors: Vec<LogitsProcessorConfig>,
    pub rng_seed: Option<u64>,
    pub rng_state: Option<SamplingRngState>,
    pub deterministic: bool,
    pub allowed_token_mask: Option<AllowedTokens>,
    pub banned_token_ids: Vec<TokenId>,
    pub stop: SamplingStopMetadata,
    pub policy: SamplingPolicy,
    pub correlation_id: Option<CorrelationId>,
}

impl SamplingRequest {
    pub fn host_scores(
        request_id: SamplingRequestId,
        scores: Vec<f32>,
        tokenizer: TokenizerMetadata,
    ) -> Self {
        // The real logits array's own length, not `tokenizer.vocabulary_
        // size`: a model's embedding table is commonly padded past the
        // tokenizer's real vocabulary (e.g. real Qwen2.5-0.5B-Instruct:
        // 151936 logits, 151665 real tokenizer vocabulary), so these two
        // counts are not always equal. `validate` separately checks that
        // `tokenizer.vocabulary_size` does not *exceed* this value (a
        // genuine incompatibility), and `validate_logits_shape` checks
        // this declared count against the real array length -- deriving
        // it from `scores` itself here keeps those two checks consistent
        // with what was actually supplied, for every caller, not only
        // ones whose tokenizer and logits width happen to already match.
        let vocabulary_size = scores.len() as u32;
        Self {
            request_id,
            vocabulary_size,
            logits: Some(LogitsReference::HostScores(scores)),
            step_index: 0,
            token_history: Vec::new(),
            tokenizer: Some(tokenizer),
            parameters: GenerationParameters::default(),
            processors: Vec::new(),
            rng_seed: None,
            rng_state: None,
            deterministic: false,
            allowed_token_mask: None,
            banned_token_ids: Vec::new(),
            stop: SamplingStopMetadata::default(),
            policy: SamplingPolicy::default(),
            correlation_id: None,
        }
    }

    pub fn validate(&self) -> Result<(), SamplingError> {
        if self.vocabulary_size == 0 {
            return Err(SamplingError::LogitsInvalid {
                message: "vocabulary size must be greater than zero".into(),
            });
        }
        if let Some(tokenizer) = &self.tokenizer {
            tokenizer
                .validate()
                .map_err(|error| SamplingError::TokenizerMetadataMissing {
                    message: error.to_string(),
                })?;
            // `self.vocabulary_size` is the real logits array's length --
            // a model's embedding table is commonly padded past the
            // tokenizer's real vocabulary to a hardware-friendly round
            // number (e.g. real Qwen2.5-0.5B-Instruct: tokenizer
            // vocabulary 151665, logits width 151936), so
            // `tokenizer.vocabulary_size < self.vocabulary_size` is real
            // and expected, not an error -- sampling scans every logit
            // position regardless, exactly like every production LLM
            // serving stack that uses a padded embedding table; a
            // trained model's padding channels are not competitive
            // logits in practice. Only `tokenizer.vocabulary_size >
            // self.vocabulary_size` is a genuine incompatibility: the
            // tokenizer could then produce a token id no logit exists
            // for.
            if tokenizer.vocabulary_size > self.vocabulary_size {
                return Err(SamplingError::VocabularyMismatch {
                    expected: tokenizer.vocabulary_size,
                    actual: self.vocabulary_size,
                });
            }
        } else {
            return Err(SamplingError::TokenizerMetadataMissing {
                message: "sampling requires tokenizer metadata".into(),
            });
        }
        validate_logits_shape(self.logits.as_ref(), self.vocabulary_size)?;
        self.parameters.validate().map_err(SamplingError::from)?;
        validate_optional_probability(
            "top-p",
            self.parameters.top_p,
            SamplingErrorKind::TopPInvalid,
        )?;
        validate_optional_probability(
            "min-p",
            self.parameters.min_p,
            SamplingErrorKind::MinPUnsupported,
        )?;
        validate_optional_probability(
            "typical-p",
            self.parameters.typical_p,
            SamplingErrorKind::TypicalPUnsupported,
        )?;
        if self.parameters.top_k == Some(0) {
            return Err(SamplingError::TopKInvalid {
                message: "top-k must be greater than zero".into(),
            });
        }
        if self.parameters.min_p.is_some() {
            return Err(SamplingError::MinPUnsupported);
        }
        if self.parameters.typical_p.is_some() {
            return Err(SamplingError::TypicalPUnsupported);
        }
        for token_id in self
            .banned_token_ids
            .iter()
            .chain(self.parameters.banned_token_ids.iter())
            .chain(self.parameters.allowed_token_ids.iter().flatten())
            .chain(self.stop.stop_token_ids.iter())
        {
            validate_token_id(*token_id, self)?;
        }
        if let Some(mask) = &self.allowed_token_mask
            && mask.len() != self.vocabulary_size as usize
        {
            return Err(SamplingError::AllowedTokenInvalid {
                token_id: self.vocabulary_size,
            });
        }
        if self.deterministic
            && self.rng_seed.is_none()
            && self.rng_state.is_none()
            && !self.parameters.greedy
            && self.parameters.sampling_enabled
        {
            return Err(SamplingError::DeterministicModeUnsupported {
                message: "deterministic stochastic sampling requires a seed or runtime RNG state"
                    .into(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LogitsReference {
    RuntimeTensor {
        id: String,
    },
    ProviderOwnedTensor {
        id: String,
        provider: ProviderBinding,
        affinity: Option<ResourceAffinity>,
    },
    DeviceResidentTensor {
        id: String,
        device: DeviceBinding,
        affinity: Option<ResourceAffinity>,
    },
    HostScores(Vec<f32>),
    TestFixture(Vec<f32>),
}

impl LogitsReference {
    pub fn host_scores(&self, policy: &SamplingPolicy) -> Result<&[f32], SamplingError> {
        match self {
            Self::HostScores(scores) | Self::TestFixture(scores) => Ok(scores),
            Self::RuntimeTensor { .. }
            | Self::ProviderOwnedTensor { .. }
            | Self::DeviceResidentTensor { .. } => {
                if policy.allow_logits_materialization {
                    Err(SamplingError::LogitsMaterializationFailed {
                        message: "no materializer is attached to this sampling contract fixture"
                            .into(),
                    })
                } else {
                    Err(SamplingError::LogitsMaterializationDenied)
                }
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogitsProcessorConfig {
    pub id: String,
    pub kind: LogitsProcessorKind,
    pub authority: LogitsProcessorAuthority,
}

impl LogitsProcessorConfig {
    pub fn runtime(kind: LogitsProcessorKind) -> Self {
        Self {
            id: format!("{kind:?}"),
            kind,
            authority: LogitsProcessorAuthority::inference_scoped(),
        }
    }

    pub fn from_generation(reference: &LogitsProcessorReference) -> Self {
        Self {
            id: reference.id.clone(),
            kind: LogitsProcessorKind::Custom,
            authority: LogitsProcessorAuthority::inference_scoped(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum LogitsProcessorKind {
    InvalidTokenMask,
    VocabularyRangeMask,
    SpecialTokenMask,
    BannedTokenMask,
    AllowedTokenMask,
    RepetitionPenalty,
    FrequencyPenalty,
    PresencePenalty,
    Temperature,
    TopK,
    TopP,
    MinP,
    TypicalP,
    StopTokenMask,
    PolicyFilter,
    Custom,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LogitsProcessorAuthority {
    pub filesystem: bool,
    pub network: bool,
    pub git: bool,
    pub secrets: bool,
    pub workspace: bool,
    pub process: bool,
}

impl LogitsProcessorAuthority {
    pub fn inference_scoped() -> Self {
        Self::default()
    }

    pub const fn has_external_authority(&self) -> bool {
        self.filesystem
            || self.network
            || self.git
            || self.secrets
            || self.workspace
            || self.process
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TemperatureZeroPolicy {
    Greedy,
    Invalid,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SamplingPolicy {
    pub allow_probability_metadata: bool,
    pub allow_logits_materialization: bool,
    pub host_staging: HostStagingPolicy,
    pub temperature_zero: TemperatureZeroPolicy,
    /// Whether a Provider may select the token where the logits are
    /// (`keep-sampling-on-device`). On by default: a Device selection
    /// returns exactly the host selection's token; `false` keeps every
    /// selection on the host.
    pub allow_provider_assisted: bool,
    pub allow_eos_before_min_length: bool,
    pub suppress_pad: bool,
    pub suppress_bos_after_beginning: bool,
    pub suppress_unknown: bool,
    pub suppress_additional_special_tokens: bool,
}

impl Default for SamplingPolicy {
    fn default() -> Self {
        Self {
            allow_probability_metadata: false,
            allow_logits_materialization: false,
            host_staging: HostStagingPolicy::Forbid,
            temperature_zero: TemperatureZeroPolicy::Greedy,
            allow_provider_assisted: true,
            allow_eos_before_min_length: false,
            suppress_pad: true,
            suppress_bos_after_beginning: true,
            suppress_unknown: true,
            suppress_additional_special_tokens: true,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SamplingStopMetadata {
    pub eos_token_ids: Vec<TokenId>,
    pub stop_token_ids: Vec<TokenId>,
    pub minimum_generated_tokens: Option<usize>,
    pub mask_stop_tokens_before_minimum: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SamplingRngState {
    bytes: Vec<u8>,
    inspectable: bool,
}

impl SamplingRngState {
    pub fn opaque(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            inspectable: false,
        }
    }

    pub fn inspectable(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            inspectable: true,
        }
    }

    pub fn expose(&self) -> Option<&[u8]> {
        self.inspectable.then_some(&self.bytes)
    }

    /// Encodes a stream position produced by this module.
    pub(crate) fn from_stream(state: u64) -> Self {
        Self::opaque(state.to_le_bytes().to_vec())
    }

    /// Recovers the stream position.
    ///
    /// States this module produced are exactly eight little-endian bytes and
    /// round-trip losslessly, which is what lets a caller resume a stream
    /// rather than restart it. A state of any other length came from
    /// somewhere else, so it is folded down to a starting position instead.
    pub(crate) fn stream_position(&self) -> u64 {
        match <[u8; 8]>::try_from(self.bytes.as_slice()) {
            Ok(bytes) => u64::from_le_bytes(bytes),
            Err(_) => self.bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingResult {
    pub request_id: SamplingRequestId,
    pub selected_token_id: TokenId,
    pub selection_mode: SamplingSelectionMode,
    pub token_rank: Option<usize>,
    pub token_probability: Option<f32>,
    pub token_log_probability: Option<f32>,
    pub finish_hint: Option<SamplingFinishHint>,
    pub diagnostics: Vec<SamplingDiagnostic>,
    pub updated_rng_state: Option<SamplingRngState>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SamplingSelectionMode {
    Greedy,
    Stochastic,
    ProviderAssisted,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SamplingFinishHint {
    EosCandidate,
    StopTokenCandidate,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SamplingDiagnostic {
    pub kind: SamplingDiagnosticKind,
    pub message: String,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SamplingDiagnosticKind {
    ProcessorApplied,
    DeterministicSeedUsed,
    ProbabilityMetadataRequested,
    LogitsMaterializationRequested,
    ProviderAssistedSamplingUsed,
    Nondeterminism,
    RedactedLogits,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SamplingObservation {
    pub request_id: SamplingRequestId,
    pub kind: SamplingObservationKind,
    pub step_index: usize,
    pub selected_token_id: Option<TokenId>,
    pub error: Option<SamplingErrorKind>,
    pub correlation_id: Option<CorrelationId>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SamplingObservationKind {
    SamplingRequested,
    ProcessorChainBuilt,
    ProcessorApplied,
    TokenSelected,
    SamplingFailed,
    NoEligibleToken,
    DeterministicSeedUsed,
    ProbabilityMetadataRequested,
    LogitsMaterializationRequested,
    LogitsMaterializationDenied,
    ProviderAssistedSamplingUsed,
    MemoryAllocationFailed,
    PolicyDenied,
}

pub fn sampling_observation(
    request: &SamplingRequest,
    kind: SamplingObservationKind,
) -> SamplingObservation {
    SamplingObservation {
        request_id: request.request_id.clone(),
        kind,
        step_index: request.step_index,
        selected_token_id: None,
        error: None,
        correlation_id: request.correlation_id.clone(),
    }
}

pub fn select_next_token(request: &SamplingRequest) -> Result<SamplingResult, SamplingError> {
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
    apply_penalties(request, &mut candidates)?;
    apply_temperature(request, &mut candidates)?;
    apply_top_k(request.parameters.top_k, &mut candidates);
    if request.parameters.top_k.is_some() {
        // Only the eligible candidates are read from here on, in vocabulary
        // order: drop the ones the cut ruled out, so the passes below see
        // the few that remain rather than the whole vocabulary.
        candidates.retain(|candidate| candidate.eligible);
    }
    apply_top_p(request.parameters.top_p, &mut candidates)?;
    select_among(request, &candidates)
}

pub(crate) fn is_greedy(parameters: &GenerationParameters) -> bool {
    parameters.greedy || !parameters.sampling_enabled || parameters.temperature == 0.0
}

/// Selects among the eligible `candidates`, in vocabulary order, once the
/// penalties, the temperature and the cuts are applied.
fn select_among(
    request: &SamplingRequest,
    candidates: &[Candidate],
) -> Result<SamplingResult, SamplingError> {
    let selection_mode = if is_greedy(&request.parameters) {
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
        // [`rank_at`], so the result is bit-identical without building two
        // vocabulary-sized vectors and taking every `exp` twice.
        SamplingSelectionMode::Greedy | SamplingSelectionMode::ProviderAssisted => {
            greedy_selection(candidates, probability_allowed)?
        }
        SamplingSelectionMode::Stochastic => {
            let probabilities =
                softmax_of(candidates.iter().filter(|candidate| candidate.eligible));
            if probabilities.is_empty() {
                return Err(SamplingError::NoEligibleToken);
            }
            stream_state = resolve_stream_state(request, &probabilities);
            let index = sample_index(&probabilities, &mut stream_state);
            let selected = probabilities[index];
            SelectedCandidate {
                token_id: selected.token_id,
                probability: selected.probability,
                rank: rank_at(index, &probabilities),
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

pub fn processor_order(parameters: &GenerationParameters) -> Vec<LogitsProcessorKind> {
    let mut order = vec![
        LogitsProcessorKind::InvalidTokenMask,
        LogitsProcessorKind::VocabularyRangeMask,
        LogitsProcessorKind::SpecialTokenMask,
        LogitsProcessorKind::BannedTokenMask,
        LogitsProcessorKind::AllowedTokenMask,
    ];
    if parameters.repetition_penalty.is_some() {
        order.push(LogitsProcessorKind::RepetitionPenalty);
    }
    if parameters.frequency_penalty.is_some() {
        order.push(LogitsProcessorKind::FrequencyPenalty);
    }
    if parameters.presence_penalty.is_some() {
        order.push(LogitsProcessorKind::PresencePenalty);
    }
    order.push(LogitsProcessorKind::Temperature);
    if parameters.top_k.is_some() {
        order.push(LogitsProcessorKind::TopK);
    }
    if parameters.top_p.is_some() {
        order.push(LogitsProcessorKind::TopP);
    }
    if parameters.min_p.is_some() {
        order.push(LogitsProcessorKind::MinP);
    }
    if parameters.typical_p.is_some() {
        order.push(LogitsProcessorKind::TypicalP);
    }
    order.push(LogitsProcessorKind::StopTokenMask);
    order.push(LogitsProcessorKind::PolicyFilter);
    order
}

pub fn sampling_workspace_requests(
    request: &SamplingRequest,
    manager: &MemoryManager,
) -> Result<Vec<MemoryAllocationRequest>, SamplingError> {
    let vocab = u64::from(request.vocabulary_size);
    let mut requests = Vec::new();
    for (label, bytes) in [
        ("logits", vocab.checked_mul(4)),
        ("probabilities", vocab.checked_mul(4)),
        ("mask", Some(vocab)),
        ("sorted-tokens", vocab.checked_mul(8)),
        ("top-k", request.parameters.top_k.map(|k| u64::from(k) * 8)),
        (
            "top-p",
            request.parameters.top_p.map(|_| vocab.saturating_mul(8)),
        ),
        (
            "rng-state",
            (request.rng_seed.is_some() || request.rng_state.is_some()).then_some(32),
        ),
        (
            "history",
            (!request.token_history.is_empty()).then_some(request.token_history.len() as u64 * 4),
        ),
        (
            "penalty",
            penalties_enabled(&request.parameters).then_some(vocab.saturating_mul(4)),
        ),
    ] {
        if let Some(bytes) = bytes {
            let allocation = MemoryAllocationRequest::new(
                MemoryAllocationClass::TemporaryWorkspace,
                bytes,
                MemoryPlacement::HostOrdinary,
                MemoryAllocationOwner::Runtime,
            );
            let feasibility = manager.feasibility(&allocation);
            if !feasibility.feasible {
                return Err(SamplingError::MemoryAllocationFailed {
                    message: format!("sampling {label} buffer was denied by memory policy"),
                });
            }
            requests.push(allocation);
        }
    }
    Ok(requests)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) token_id: TokenId,
    pub(crate) score: f32,
    pub(crate) eligible: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbabilityCandidate {
    pub(crate) token_id: TokenId,
    score: f32,
    pub(crate) probability: f32,
}

fn validate_logits_shape(
    logits: Option<&LogitsReference>,
    vocabulary_size: u32,
) -> Result<(), SamplingError> {
    let logits = logits.ok_or(SamplingError::LogitsUnavailable)?;
    match logits {
        LogitsReference::HostScores(scores) | LogitsReference::TestFixture(scores) => {
            if scores.len() != vocabulary_size as usize {
                return Err(SamplingError::VocabularyMismatch {
                    expected: vocabulary_size,
                    actual: scores.len() as u32,
                });
            }
            if scores.iter().all(|score| !score.is_finite()) {
                return Err(SamplingError::LogitsInvalid {
                    message: "at least one logit must be finite".into(),
                });
            }
        }
        LogitsReference::RuntimeTensor { id }
        | LogitsReference::ProviderOwnedTensor { id, .. }
        | LogitsReference::DeviceResidentTensor { id, .. } => {
            validate_identity(id, "logits reference")?;
        }
    }
    Ok(())
}

fn validate_optional_probability(
    name: &'static str,
    value: Option<f32>,
    unsupported_kind: SamplingErrorKind,
) -> Result<(), SamplingError> {
    if let Some(value) = value
        && (!value.is_finite() || value <= 0.0 || value > 1.0)
    {
        return match unsupported_kind {
            SamplingErrorKind::TopPInvalid => Err(SamplingError::TopPInvalid {
                message: format!("{name} must be within (0, 1]"),
            }),
            SamplingErrorKind::MinPUnsupported => Err(SamplingError::MinPUnsupported),
            SamplingErrorKind::TypicalPUnsupported => Err(SamplingError::TypicalPUnsupported),
            _ => Err(SamplingError::InvalidSamplingParameter {
                parameter: name,
                message: "probability parameter is invalid".into(),
            }),
        };
    }
    Ok(())
}

fn validate_token_id(token_id: TokenId, request: &SamplingRequest) -> Result<(), SamplingError> {
    let Some(tokenizer) = &request.tokenizer else {
        return Err(SamplingError::TokenizerMetadataMissing {
            message: "sampling requires tokenizer metadata".into(),
        });
    };
    let end = tokenizer
        .token_id_range
        .start
        .saturating_add(request.vocabulary_size.saturating_sub(1));
    if token_id < tokenizer.token_id_range.start || token_id > end {
        return Err(SamplingError::InvalidTokenId { token_id });
    }
    Ok(())
}

/// The positions (of `len`) whose candidate carries `token_id`.
///
/// Candidates are built as `start.saturating_add(position)`, so a token id is
/// carried by exactly its own position, except `TokenId::MAX`, which every
/// position past `TokenId::MAX - start` saturates to.
fn candidate_positions_of(start: TokenId, token_id: TokenId, len: usize) -> std::ops::Range<usize> {
    let Some(offset) = token_id.checked_sub(start) else {
        return 0..0;
    };
    let first = offset as usize;
    if first >= len {
        return 0..0;
    }
    if token_id == TokenId::MAX {
        first..len
    } else {
        first..first + 1
    }
}

fn apply_token_constraints(
    request: &SamplingRequest,
    candidates: &mut [Candidate],
) -> Result<(), SamplingError> {
    for range in excluded_candidate_positions(request, candidates.len())? {
        for candidate in &mut candidates[range] {
            candidate.eligible = false;
        }
    }
    let allowed = request
        .parameters
        .allowed_token_ids
        .as_ref()
        .map(|ids| ids.iter().copied().collect::<BTreeSet<_>>());
    if let Some(mask) = &request.allowed_token_mask {
        for (index, candidate) in candidates.iter_mut().enumerate() {
            if !mask.contains(index) {
                candidate.eligible = false;
            }
        }
    }
    if let Some(allowed) = &allowed {
        for candidate in candidates.iter_mut() {
            if !allowed.contains(&candidate.token_id) {
                candidate.eligible = false;
            }
        }
    }
    Ok(())
}

/// The candidate positions (of `len`) the special-token, stop-token and
/// banned-token rules make ineligible. Candidates are indexed by token id
/// (`token_id_range.start` plus position, see `select_next_token`), so a
/// rule naming token ids marks exactly those positions instead of every
/// candidate of the vocabulary looking itself up in every rule's set.
pub(crate) fn excluded_candidate_positions(
    request: &SamplingRequest,
    len: usize,
) -> Result<Vec<std::ops::Range<usize>>, SamplingError> {
    let tokenizer =
        request
            .tokenizer
            .as_ref()
            .ok_or_else(|| SamplingError::TokenizerMetadataMissing {
                message: "sampling requires tokenizer metadata".into(),
            })?;
    let special = tokenizer
        .special_tokens
        .iter()
        .chain(tokenizer.additional_special_tokens.iter())
        .map(|token| (token.id, token.kind))
        .collect::<BTreeMap<_, _>>();
    let banned = request
        .banned_token_ids
        .iter()
        .chain(request.parameters.banned_token_ids.iter())
        .copied()
        .collect::<BTreeSet<_>>();
    let minimum_active = request
        .stop
        .minimum_generated_tokens
        .is_some_and(|minimum| request.step_index < minimum);

    // Every rule only ever makes a candidate ineligible, so their order does
    // not matter. Candidates are indexed by token id (`token_id_range.start`
    // plus position, see `select_next_token`), so a rule naming token ids
    // marks exactly those candidates instead of every candidate of the
    // vocabulary looking itself up in every rule's set.
    let start = tokenizer.token_id_range.start;
    let positions_of = |token_id: TokenId, len: usize| candidate_positions_of(start, token_id, len);
    let mut excluded = Vec::new();
    let mut exclude = |token_id: TokenId| excluded.push(positions_of(token_id, len));
    for (token_id, kind) in special {
        let suppressed = match kind {
            SpecialTokenKind::Pad => request.policy.suppress_pad,
            SpecialTokenKind::Unknown => request.policy.suppress_unknown,
            SpecialTokenKind::Bos => {
                request.policy.suppress_bos_after_beginning && request.step_index > 0
            }
            SpecialTokenKind::Additional => request.policy.suppress_additional_special_tokens,
            SpecialTokenKind::Eos => minimum_active && !request.policy.allow_eos_before_min_length,
            _ => false,
        };
        if suppressed {
            exclude(token_id);
        }
    }
    if request.stop.mask_stop_tokens_before_minimum && minimum_active {
        for &token_id in &request.stop.stop_token_ids {
            exclude(token_id);
        }
    }
    for token_id in banned {
        exclude(token_id);
    }
    Ok(excluded)
}

/// The greedy selection without building a vocabulary-sized candidate
/// vector, for the requests whose eligible candidates the special-token,
/// stop-token and banned-token rules alone decide and that report no
/// probability: their best candidate is the [`candidate_order`] minimum of
/// the finite, non-excluded scores, ranked 1, exactly what the general path
/// selects (temperature scaling, top-k and top-p never remove or reorder the
/// best candidate, and none of those apply here). `None` for any other
/// request.
/// Whether `request` is a plain greedy selection: the highest eligible
/// score after the special/stop/banned exclusions, with no probability
/// metadata, masks, allowed list, penalties or top-k/top-p. Only such a
/// request takes the one-pass host path.
fn is_plain_greedy(request: &SamplingRequest) -> bool {
    takes_best_column(request)
        && request.allowed_token_mask.is_none()
        && request.parameters.allowed_token_ids.is_none()
}

/// Whether `request` takes the highest score of its eligible columns, whatever
/// makes them eligible, and reports no probability.
fn takes_best_column(request: &SamplingRequest) -> bool {
    let parameters = &request.parameters;
    is_greedy(parameters)
        && !request.policy.allow_probability_metadata
        && !penalties_enabled(parameters)
        && parameters.top_k.is_none()
        && parameters.top_p.is_none()
        && request.processors.is_empty()
}

/// What a Provider needs to select a greedy request's token on the Device
/// (`ProviderExecutionApi::select_greedy_column`) for logits of `columns`
/// values, beside the columns it allows: the excluded columns and the
/// temperature. `None` when the best column does not settle the request or it
/// is invalid; the host path then runs and reports why.
fn device_greedy_plan(
    request: &SamplingRequest,
    columns: usize,
) -> Option<(Vec<std::ops::Range<u64>>, f32)> {
    if !request.policy.allow_provider_assisted
        || !takes_best_column(request)
        || validate_temperature(request).is_err()
        || request.tokenizer.is_none()
    {
        return None;
    }
    device::validate_as_sized(request, columns).ok()?;
    let excluded = excluded_candidate_positions(request, columns).ok()?;
    Some((
        excluded
            .into_iter()
            .map(|range| range.start as u64..range.end as u64)
            .collect(),
        request.parameters.temperature,
    ))
}

/// The result of a plain greedy request whose token a Provider selected:
/// what [`select_next_token`]'s one-pass host path returns for `column`.
fn device_greedy_result(request: &SamplingRequest, column: u64) -> SamplingResult {
    let start = request
        .tokenizer
        .as_ref()
        .map_or(0, |tokenizer| tokenizer.token_id_range.start);
    let token_id = start.saturating_add(column as u32);
    SamplingResult {
        request_id: request.request_id.clone(),
        selected_token_id: token_id,
        selection_mode: SamplingSelectionMode::Greedy,
        token_rank: Some(1),
        token_probability: None,
        token_log_probability: None,
        finish_hint: finish_hint_for(request, token_id),
        diagnostics: diagnostics_for(request, SamplingSelectionMode::Greedy),
        updated_rng_state: None,
    }
}

fn fast_greedy_selection(
    request: &SamplingRequest,
    scores: &[f32],
) -> Result<Option<SelectedCandidate>, SamplingError> {
    let parameters = &request.parameters;
    if !is_plain_greedy(request) {
        return Ok(None);
    }
    validate_temperature(request)?;
    let tokenizer =
        request
            .tokenizer
            .as_ref()
            .ok_or_else(|| SamplingError::TokenizerMetadataMissing {
                message: "sampling requires tokenizer metadata".into(),
            })?;
    let mut excluded = excluded_candidate_positions(request, scores.len())?;
    excluded.sort_by_key(|range| range.start);
    let start = tokenizer.token_id_range.start;
    // Compare the scores `apply_temperature` would produce: its rounding
    // can tie two scores, and a tie selects the lower token id.
    let temperature = parameters.temperature;
    let mut best: Option<(f32, TokenId)> = None;
    let mut consider = |range: std::ops::Range<usize>| {
        for (index, &score) in scores[range.clone()].iter().enumerate() {
            if !score.is_finite() {
                continue;
            }
            let score = if temperature == 0.0 {
                score
            } else {
                score / temperature
            };
            let key = (score, start.saturating_add((range.start + index) as u32));
            if best.is_none_or(|current| candidate_order(key, current).is_lt()) {
                best = Some(key);
            }
        }
    };
    let mut next = 0;
    for range in excluded {
        if range.start > next {
            consider(next..range.start);
        }
        next = next.max(range.end);
    }
    if next < scores.len() {
        consider(next..scores.len());
    }
    let (_, token_id) = best.ok_or(SamplingError::NoEligibleToken)?;
    Ok(Some(SelectedCandidate {
        token_id,
        probability: f32::NAN,
        rank: 1,
    }))
}

fn apply_penalties(
    request: &SamplingRequest,
    candidates: &mut [Candidate],
) -> Result<(), SamplingError> {
    if !penalties_enabled(&request.parameters) {
        return Ok(());
    }
    let counts = history_counts(request);
    // Only the candidates of tokens in the history change, each on its own,
    // so the history's distinct tokens are visited rather than every
    // candidate of the vocabulary looking itself up in `counts`. A history
    // token outside the candidates has no position and is ignored.
    let start = request
        .tokenizer
        .as_ref()
        .map_or(0, |tokenizer| tokenizer.token_id_range.start);
    let len = candidates.len();
    for (token_id, count) in counts {
        for candidate in &mut candidates[candidate_positions_of(start, token_id, len)] {
            penalize(&request.parameters, count, candidate)?;
        }
    }
    Ok(())
}

/// How many times the history holds each of its tokens.
fn history_counts(request: &SamplingRequest) -> BTreeMap<TokenId, u32> {
    let mut counts = BTreeMap::new();
    for token_id in &request.token_history {
        *counts.entry(*token_id).or_default() += 1;
    }
    counts
}

/// Applies the penalties to the candidate of a token the history holds
/// `count` times.
fn penalize(
    parameters: &GenerationParameters,
    count: u32,
    candidate: &mut Candidate,
) -> Result<(), SamplingError> {
    if let Some(penalty) = parameters.repetition_penalty {
        if penalty <= 0.0 || !penalty.is_finite() {
            return Err(SamplingError::RepetitionPenaltyInvalid);
        }
        // Multiplicative, matching Hugging Face's
        // `RepetitionPenaltyLogitsProcessor`: `1.0` is the no-op
        // value, a value above `1.0` discourages the token, and a
        // value below `1.0` encourages it. A positive score is
        // divided down toward zero (never sign-flipped by the
        // penalty); a non-positive score is multiplied, which
        // pushes it further negative.
        candidate.score = if candidate.score > 0.0 {
            candidate.score / penalty
        } else {
            candidate.score * penalty
        };
    }
    if let Some(penalty) = parameters.frequency_penalty {
        if penalty < 0.0 || !penalty.is_finite() {
            return Err(SamplingError::FrequencyPenaltyInvalid);
        }
        candidate.score -= penalty * count as f32;
    }
    if let Some(penalty) = parameters.presence_penalty {
        if penalty < 0.0 || !penalty.is_finite() {
            return Err(SamplingError::PresencePenaltyInvalid);
        }
        candidate.score -= penalty;
    }
    Ok(())
}

/// The errors [`apply_temperature`] reports for `request`'s temperature.
fn validate_temperature(request: &SamplingRequest) -> Result<(), SamplingError> {
    let temperature = request.parameters.temperature;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(SamplingError::TemperatureInvalid {
            message: "temperature must be finite and non-negative".into(),
        });
    }
    if temperature == 0.0 && request.policy.temperature_zero == TemperatureZeroPolicy::Invalid {
        return Err(SamplingError::TemperatureInvalid {
            message: "temperature zero is invalid by policy".into(),
        });
    }
    Ok(())
}

fn apply_temperature(
    request: &SamplingRequest,
    candidates: &mut [Candidate],
) -> Result<(), SamplingError> {
    validate_temperature(request)?;
    let temperature = request.parameters.temperature;
    if temperature == 0.0 {
        return Ok(());
    }
    for candidate in candidates.iter_mut().filter(|candidate| candidate.eligible) {
        candidate.score /= temperature;
    }
    Ok(())
}

/// Ranking order for candidate selection: best first, ties broken by the lower
/// token id so selection is deterministic for identical scores.
///
/// Every candidate cut (top-k, top-p) and the reported rank use this one
/// ordering, so they cannot drift apart.
fn candidate_order(left: (f32, TokenId), right: (f32, TokenId)) -> std::cmp::Ordering {
    compare_f32(right.0, left.0).then(left.1.cmp(&right.1))
}

fn apply_top_k(top_k: Option<u32>, candidates: &mut [Candidate]) {
    let Some(k) = top_k else {
        return;
    };
    let k = k as usize;
    let mut eligible = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .copied()
        .collect::<Vec<_>>();
    if k >= eligible.len() {
        return;
    }
    let Some(nth) = k.checked_sub(1) else {
        // k == 0 keeps nothing. Rejected by SamplingRequest::validate, so this
        // is only reachable if apply_top_k is called on an unvalidated request.
        for candidate in candidates.iter_mut() {
            candidate.eligible = false;
        }
        return;
    };
    // Only the k-th best element's position matters, so partition in O(n)
    // rather than sorting the whole eligible set in O(n log n). Token ids are
    // unique, so the threshold comparison keeps exactly k candidates.
    let (_, threshold, _) = eligible.select_nth_unstable_by(nth, |left, right| {
        candidate_order((left.score, left.token_id), (right.score, right.token_id))
    });
    let threshold = (threshold.score, threshold.token_id);
    for candidate in candidates.iter_mut().filter(|candidate| candidate.eligible) {
        if candidate_order((candidate.score, candidate.token_id), threshold).is_gt() {
            candidate.eligible = false;
        }
    }
}

/// Where the nucleus cut stops looking at the sorted candidates one by one.
///
/// [`softmax`] sums `exp(score - max)` in ranking order, so the first term is
/// `exp(0) = 1` and every later term is smaller. A term below `2^-24` (half
/// an ulp of `1.0`) added to a running sum of at least `1.0` leaves that sum
/// unchanged under round-to-nearest, and so does every later term, which is
/// smaller still. `exp(-17)` is about `4.1e-8`, below `2^-24` (about
/// `5.96e-8`) by a margin far above the error of `exp`. So the candidates
/// whose `score - max` is below this bound (the tail, which ranks after every
/// other candidate, `score - max` being monotonic in `score`) add nothing to
/// the denominator: the sum over the sorted head equals the sum over the
/// whole sorted list, bit for bit, and only the head needs sorting. The tail
/// is sorted and scanned only when the running total does not reach top-p in
/// the head, from the same total and with the same denominator.
const TOP_P_HEAD_BOUND: f32 = -17.0;

fn apply_top_p(top_p: Option<f32>, candidates: &mut [Candidate]) -> Result<(), SamplingError> {
    let Some(top_p) = top_p else {
        return Ok(());
    };
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(SamplingError::TopPInvalid {
            message: "top-p must be within (0, 1]".into(),
        });
    }
    let eligible = || candidates.iter().filter(|candidate| candidate.eligible);
    let max = eligible()
        .map(|candidate| candidate.score)
        .fold(f32::NEG_INFINITY, f32::max);
    // A maximum that is not finite (a tiny temperature can overflow a finite
    // score) or a NaN score leaves no bound to cut at: rank everything.
    let cutoff = if max.is_finite() && !eligible().any(|candidate| candidate.score.is_nan()) {
        let HeadCut {
            mut cutoff,
            reached,
            denom,
            mut cumulative,
        } = head_top_p_cut(top_p, candidates, max);
        if !reached {
            let mut tail = eligible()
                .filter(|candidate| candidate.score - max < TOP_P_HEAD_BOUND)
                .copied()
                .collect::<Vec<_>>();
            tail.sort_unstable_by(ranking);
            for candidate in &tail {
                cumulative += (candidate.score - max).exp() / denom;
                cutoff = Some((candidate.score, candidate.token_id));
                if cumulative >= top_p {
                    break;
                }
            }
        }
        cutoff
    } else {
        full_top_p_cutoff(top_p, candidates)
    };
    drop_after(cutoff, candidates);
    Ok(())
}

fn ranking(left: &Candidate, right: &Candidate) -> std::cmp::Ordering {
    candidate_order((left.score, left.token_id), (right.score, right.token_id))
}

/// The nucleus scan over the candidates within [`TOP_P_HEAD_BOUND`] of the
/// maximum.
struct HeadCut {
    /// The last candidate scanned.
    cutoff: Option<(f32, TokenId)>,
    /// Whether the scan reached top-p: `cutoff` is then the cut.
    reached: bool,
    denom: f32,
    cumulative: f32,
}

/// `max` is the highest eligible score, finite; no score is NaN.
fn head_top_p_cut(top_p: f32, candidates: &[Candidate], max: f32) -> HeadCut {
    let mut head = candidates
        .iter()
        .filter(|candidate| candidate.eligible && candidate.score - max >= TOP_P_HEAD_BOUND)
        .copied()
        .collect::<Vec<_>>();
    head.sort_unstable_by(ranking);
    let mut cut = HeadCut {
        cutoff: None,
        reached: false,
        denom: head
            .iter()
            .map(|candidate| (candidate.score - max).exp())
            .sum::<f32>(),
        cumulative: 0.0,
    };
    for candidate in &head {
        cut.cumulative += (candidate.score - max).exp() / cut.denom;
        cut.cutoff = Some((candidate.score, candidate.token_id));
        if cut.cumulative >= top_p {
            cut.reached = true;
            break;
        }
    }
    cut
}

/// The kept set is a prefix of the ranking, so everything worse than the last
/// kept candidate is dropped -- no per-candidate set lookup needed.
fn drop_after(cutoff: Option<(f32, TokenId)>, candidates: &mut [Candidate]) {
    let Some(cutoff) = cutoff else {
        return;
    };
    for candidate in candidates.iter_mut().filter(|candidate| candidate.eligible) {
        if candidate_order((candidate.score, candidate.token_id), cutoff).is_gt() {
            candidate.eligible = false;
        }
    }
}

/// The last kept candidate of the nucleus over the whole ranking, sorted in
/// full: the cut for scores [`TOP_P_HEAD_BOUND`] cannot bound.
fn full_top_p_cutoff(top_p: f32, candidates: &[Candidate]) -> Option<(f32, TokenId)> {
    let mut eligible = candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .copied()
        .collect::<Vec<_>>();
    eligible.sort_unstable_by(|left, right| {
        candidate_order((left.score, left.token_id), (right.score, right.token_id))
    });
    let probabilities = softmax(&eligible.iter().collect::<Vec<_>>());
    let mut cumulative = 0.0;
    let mut cutoff = None;
    for candidate in probabilities {
        cumulative += candidate.probability;
        cutoff = Some((candidate.score, candidate.token_id));
        if cumulative >= top_p {
            break;
        }
    }
    cutoff
}

/// The token a sampling step selected, its rank among the eligible
/// candidates (1 being the best) and its probability.
struct SelectedCandidate {
    token_id: TokenId,
    probability: f32,
    rank: usize,
}

/// The best eligible candidate by [`candidate_order`]. Its probability is
/// what [`softmax`] over the eligible candidates gives it, computed only when
/// `with_probability` (otherwise reported as `NaN` and never read).
fn greedy_selection(
    candidates: &[Candidate],
    with_probability: bool,
) -> Result<SelectedCandidate, SamplingError> {
    let eligible = || candidates.iter().filter(|candidate| candidate.eligible);
    let best = eligible()
        .min_by(|left, right| {
            candidate_order((left.score, left.token_id), (right.score, right.token_id))
        })
        .ok_or(SamplingError::NoEligibleToken)?;
    let best_key = (best.score, best.token_id);
    let rank = eligible()
        .filter(|candidate| {
            candidate_order((candidate.score, candidate.token_id), best_key).is_lt()
        })
        .count()
        + 1;
    let probability = if with_probability {
        let max = eligible()
            .map(|candidate| candidate.score)
            .fold(f32::NEG_INFINITY, f32::max);
        let denom = eligible()
            .map(|candidate| (candidate.score - max).exp())
            .sum::<f32>();
        (best.score - max).exp() / denom
    } else {
        f32::NAN
    };
    Ok(SelectedCandidate {
        token_id: best.token_id,
        probability,
        rank,
    })
}

pub(crate) fn softmax(candidates: &[&Candidate]) -> Vec<ProbabilityCandidate> {
    softmax_of(candidates.iter().copied())
}

/// [`softmax`] over the candidates `candidates` yields, in order. Each
/// `exp` is taken once and kept in the probability field until the sum is
/// known, then divided in place: the same values summed in the same order.
fn softmax_of<'a>(
    candidates: impl Iterator<Item = &'a Candidate> + Clone,
) -> Vec<ProbabilityCandidate> {
    let max = candidates
        .clone()
        .map(|candidate| candidate.score)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = candidates
        .map(|candidate| ProbabilityCandidate {
            token_id: candidate.token_id,
            score: candidate.score,
            probability: (candidate.score - max).exp(),
        })
        .collect::<Vec<_>>();
    let denom = probabilities
        .iter()
        .map(|candidate| candidate.probability)
        .sum::<f32>();
    for candidate in &mut probabilities {
        candidate.probability /= denom;
    }
    probabilities
}

/// Rank of `token_id` in the candidate ranking, 1 being the highest scoring.
///
/// Counting how many candidates outrank the selected one is O(n) and allocates
/// nothing, where cloning and sorting the whole set to read one position was
/// O(n log n) plus a full copy on every generated token.
#[cfg(test)]
fn rank_for(token_id: TokenId, probabilities: &[ProbabilityCandidate]) -> usize {
    let Some(index) = probabilities
        .iter()
        .position(|candidate| candidate.token_id == token_id)
    else {
        return 1;
    };
    rank_at(index, probabilities)
}

/// Rank of the candidate at `index`, 1 being the highest scoring.
///
/// A token id is carried by one candidate, except `TokenId::MAX`, which every
/// position past the end of the id range saturates to: its rank is that of
/// the first candidate carrying it, as a search by token id finds it.
fn rank_at(index: usize, probabilities: &[ProbabilityCandidate]) -> usize {
    let token_id = probabilities[index].token_id;
    let index = if token_id == TokenId::MAX {
        probabilities
            .iter()
            .position(|candidate| candidate.token_id == token_id)
            .unwrap_or(index)
    } else {
        index
    };
    let selected = (probabilities[index].score, token_id);
    probabilities
        .iter()
        .filter(|candidate| {
            candidate_order((candidate.score, candidate.token_id), selected).is_lt()
        })
        .count()
        + 1
}

/// Chooses the stream position this step draws from.
///
/// A threaded [`SamplingRngState`] resumes exactly where the previous step
/// left off. Callers that only set a fixed `rng_seed` and never thread the
/// state back get a position derived from that seed *and* the step index, so
/// the stream still advances across a generation instead of redrawing the same
/// number every step.
fn resolve_stream_state(request: &SamplingRequest, probabilities: &[ProbabilityCandidate]) -> u64 {
    if let Some(state) = request.rng_state.as_ref() {
        return state.stream_position();
    }
    let origin = request
        .rng_seed
        .unwrap_or_else(|| deterministic_seed_from_scores(probabilities));
    stream_position(origin, request.step_index as u64)
}

/// The stream position of step `step_index` in the stream seeded by `origin`.
///
/// Distinct steps must start at distinct positions; mixing the counter
/// through the finalizer keeps consecutive steps uncorrelated. Shared with
/// `sampling_plan`, which must draw exactly the same numbers.
pub(crate) fn stream_position(origin: u64, step_index: u64) -> u64 {
    let mut state = origin ^ step_index.wrapping_mul(0x9e3779b97f4a7c15);
    splitmix64(&mut state);
    state
}

/// Selects the candidate whose cumulative probability first exceeds the
/// draw taken from `state`, advancing `state` by one SplitMix64 step.
pub(crate) fn sample_index(candidates: &[ProbabilityCandidate], state: &mut u64) -> usize {
    index_for_threshold(candidates, unit_interval(splitmix64(state)))
}

/// The first candidate whose running probability sum exceeds `threshold`,
/// or the last one when rounding leaves the sum just short of it.
pub(crate) fn index_for_threshold(candidates: &[ProbabilityCandidate], threshold: f32) -> usize {
    let mut cumulative = 0.0;
    for (index, candidate) in candidates.iter().enumerate() {
        cumulative += candidate.probability;
        if threshold < cumulative {
            return index;
        }
    }
    candidates.len().saturating_sub(1)
}

fn deterministic_seed_from_scores(candidates: &[ProbabilityCandidate]) -> u64 {
    candidates
        .iter()
        .fold(0x9e3779b97f4a7c15, |seed, candidate| {
            seed ^ (u64::from(candidate.token_id) << 32) ^ u64::from(candidate.score.to_bits())
        })
}

/// SplitMix64: advances `state` by the golden-gamma increment and returns the
/// finalized output. Chosen over the previous single-round xorshift because a
/// counter plus a strong finalizer decorrelates adjacent seeds, which is
/// exactly the property a per-step sampling stream needs.
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Maps a draw onto `[0, 1)` using the top 53 bits, the exactly
/// representable range of an `f64` mantissa.
pub(crate) fn unit_interval(draw: u64) -> f32 {
    ((draw >> 11) as f64 / (1_u64 << 53) as f64) as f32
}

fn finish_hint_for(request: &SamplingRequest, token_id: TokenId) -> Option<SamplingFinishHint> {
    if request.stop.eos_token_ids.contains(&token_id) {
        Some(SamplingFinishHint::EosCandidate)
    } else if request.stop.stop_token_ids.contains(&token_id) {
        Some(SamplingFinishHint::StopTokenCandidate)
    } else {
        None
    }
}

fn diagnostics_for(
    request: &SamplingRequest,
    selection_mode: SamplingSelectionMode,
) -> Vec<SamplingDiagnostic> {
    let mut diagnostics = vec![SamplingDiagnostic {
        kind: SamplingDiagnosticKind::RedactedLogits,
        message: "raw logits are not logged by default".into(),
    }];
    if request.policy.allow_probability_metadata {
        diagnostics.push(SamplingDiagnostic {
            kind: SamplingDiagnosticKind::ProbabilityMetadataRequested,
            message: "probability metadata requested and allowed by policy".into(),
        });
    }
    if request.rng_seed.is_some() {
        diagnostics.push(SamplingDiagnostic {
            kind: SamplingDiagnosticKind::DeterministicSeedUsed,
            message: "runtime-owned deterministic seed used".into(),
        });
    }
    if selection_mode == SamplingSelectionMode::Stochastic && request.rng_seed.is_none() {
        diagnostics.push(SamplingDiagnostic {
            kind: SamplingDiagnosticKind::Nondeterminism,
            message: "stochastic sampling used runtime-derived seed".into(),
        });
    }
    diagnostics
}

fn compare_f32(left: f32, right: f32) -> std::cmp::Ordering {
    left.partial_cmp(&right).unwrap_or(std::cmp::Ordering::Less)
}

fn penalties_enabled(parameters: &GenerationParameters) -> bool {
    parameters.repetition_penalty.is_some()
        || parameters.frequency_penalty.is_some()
        || parameters.presence_penalty.is_some()
}

fn validate_identity(value: &str, label: &'static str) -> Result<(), SamplingError> {
    if value.trim().is_empty()
        || value.contains('/')
        || value.contains('\\')
        || value.contains(':')
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(SamplingError::InvalidSamplingParameter {
            parameter: label,
            message: "value must use a portable identifier".into(),
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SamplingErrorKind {
    LogitsUnavailable,
    LogitsInvalid,
    VocabularyMismatch,
    InvalidTokenId,
    InvalidSamplingParameter,
    TemperatureInvalid,
    TopKInvalid,
    TopPInvalid,
    MinPUnsupported,
    TypicalPUnsupported,
    RepetitionPenaltyInvalid,
    FrequencyPenaltyInvalid,
    PresencePenaltyInvalid,
    BannedTokenInvalid,
    AllowedTokenInvalid,
    NoEligibleToken,
    DeterministicModeUnsupported,
    RngUnavailable,
    ProbabilityMetadataUnsupported,
    LogitsMaterializationDenied,
    LogitsMaterializationFailed,
    MemoryAllocationFailed,
    ProviderAssistedSamplingUnavailable,
    ProviderExecutionFailed,
    ResourceAffinityConflict,
    TokenizerMetadataMissing,
    ProcessorUnsupported,
    ProcessorFailed,
    PolicyDenied,
    BrowserFeatureUnsupported,
    InternalSampling,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SamplingError {
    LogitsUnavailable,
    LogitsInvalid {
        message: String,
    },
    VocabularyMismatch {
        expected: u32,
        actual: u32,
    },
    InvalidTokenId {
        token_id: TokenId,
    },
    InvalidSamplingParameter {
        parameter: &'static str,
        message: String,
    },
    TemperatureInvalid {
        message: String,
    },
    TopKInvalid {
        message: String,
    },
    TopPInvalid {
        message: String,
    },
    MinPUnsupported,
    TypicalPUnsupported,
    RepetitionPenaltyInvalid,
    FrequencyPenaltyInvalid,
    PresencePenaltyInvalid,
    BannedTokenInvalid {
        token_id: TokenId,
    },
    AllowedTokenInvalid {
        token_id: TokenId,
    },
    NoEligibleToken,
    DeterministicModeUnsupported {
        message: String,
    },
    RngUnavailable,
    ProbabilityMetadataUnsupported,
    LogitsMaterializationDenied,
    LogitsMaterializationFailed {
        message: String,
    },
    MemoryAllocationFailed {
        message: String,
    },
    ProviderAssistedSamplingUnavailable,
    ProviderExecutionFailed {
        message: String,
    },
    ResourceAffinityConflict {
        message: String,
    },
    TokenizerMetadataMissing {
        message: String,
    },
    ProcessorUnsupported {
        message: String,
    },
    ProcessorFailed {
        message: String,
    },
    PolicyDenied {
        message: String,
    },
    BrowserFeatureUnsupported {
        message: String,
    },
    InternalSampling {
        message: String,
    },
}

impl SamplingError {
    pub const fn kind(&self) -> SamplingErrorKind {
        match self {
            Self::LogitsUnavailable => SamplingErrorKind::LogitsUnavailable,
            Self::LogitsInvalid { .. } => SamplingErrorKind::LogitsInvalid,
            Self::VocabularyMismatch { .. } => SamplingErrorKind::VocabularyMismatch,
            Self::InvalidTokenId { .. } => SamplingErrorKind::InvalidTokenId,
            Self::InvalidSamplingParameter { .. } => SamplingErrorKind::InvalidSamplingParameter,
            Self::TemperatureInvalid { .. } => SamplingErrorKind::TemperatureInvalid,
            Self::TopKInvalid { .. } => SamplingErrorKind::TopKInvalid,
            Self::TopPInvalid { .. } => SamplingErrorKind::TopPInvalid,
            Self::MinPUnsupported => SamplingErrorKind::MinPUnsupported,
            Self::TypicalPUnsupported => SamplingErrorKind::TypicalPUnsupported,
            Self::RepetitionPenaltyInvalid => SamplingErrorKind::RepetitionPenaltyInvalid,
            Self::FrequencyPenaltyInvalid => SamplingErrorKind::FrequencyPenaltyInvalid,
            Self::PresencePenaltyInvalid => SamplingErrorKind::PresencePenaltyInvalid,
            Self::BannedTokenInvalid { .. } => SamplingErrorKind::BannedTokenInvalid,
            Self::AllowedTokenInvalid { .. } => SamplingErrorKind::AllowedTokenInvalid,
            Self::NoEligibleToken => SamplingErrorKind::NoEligibleToken,
            Self::DeterministicModeUnsupported { .. } => {
                SamplingErrorKind::DeterministicModeUnsupported
            }
            Self::RngUnavailable => SamplingErrorKind::RngUnavailable,
            Self::ProbabilityMetadataUnsupported => {
                SamplingErrorKind::ProbabilityMetadataUnsupported
            }
            Self::LogitsMaterializationDenied => SamplingErrorKind::LogitsMaterializationDenied,
            Self::LogitsMaterializationFailed { .. } => {
                SamplingErrorKind::LogitsMaterializationFailed
            }
            Self::MemoryAllocationFailed { .. } => SamplingErrorKind::MemoryAllocationFailed,
            Self::ProviderAssistedSamplingUnavailable => {
                SamplingErrorKind::ProviderAssistedSamplingUnavailable
            }
            Self::ProviderExecutionFailed { .. } => SamplingErrorKind::ProviderExecutionFailed,
            Self::ResourceAffinityConflict { .. } => SamplingErrorKind::ResourceAffinityConflict,
            Self::TokenizerMetadataMissing { .. } => SamplingErrorKind::TokenizerMetadataMissing,
            Self::ProcessorUnsupported { .. } => SamplingErrorKind::ProcessorUnsupported,
            Self::ProcessorFailed { .. } => SamplingErrorKind::ProcessorFailed,
            Self::PolicyDenied { .. } => SamplingErrorKind::PolicyDenied,
            Self::BrowserFeatureUnsupported { .. } => SamplingErrorKind::BrowserFeatureUnsupported,
            Self::InternalSampling { .. } => SamplingErrorKind::InternalSampling,
        }
    }
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LogitsUnavailable => f.write_str("logits unavailable"),
            Self::LogitsInvalid { message } => write!(f, "logits invalid: {message}"),
            Self::VocabularyMismatch { expected, actual } => {
                write!(
                    f,
                    "vocabulary mismatch: expected {expected}, actual {actual}"
                )
            }
            Self::InvalidTokenId { token_id } => write!(f, "invalid token id {token_id}"),
            Self::InvalidSamplingParameter { parameter, message } => {
                write!(f, "sampling parameter '{parameter}' invalid: {message}")
            }
            Self::TemperatureInvalid { message } => write!(f, "temperature invalid: {message}"),
            Self::TopKInvalid { message } => write!(f, "top-k invalid: {message}"),
            Self::TopPInvalid { message } => write!(f, "top-p invalid: {message}"),
            Self::MinPUnsupported => f.write_str("min-p unsupported"),
            Self::TypicalPUnsupported => f.write_str("typical-p unsupported"),
            Self::RepetitionPenaltyInvalid => f.write_str("repetition penalty invalid"),
            Self::FrequencyPenaltyInvalid => f.write_str("frequency penalty invalid"),
            Self::PresencePenaltyInvalid => f.write_str("presence penalty invalid"),
            Self::BannedTokenInvalid { token_id } => write!(f, "banned token invalid: {token_id}"),
            Self::AllowedTokenInvalid { token_id } => {
                write!(f, "allowed token invalid: {token_id}")
            }
            Self::NoEligibleToken => f.write_str("no eligible token"),
            Self::DeterministicModeUnsupported { message } => {
                write!(f, "deterministic mode unsupported: {message}")
            }
            Self::RngUnavailable => f.write_str("rng unavailable"),
            Self::ProbabilityMetadataUnsupported => f.write_str("probability metadata unsupported"),
            Self::LogitsMaterializationDenied => f.write_str("logits materialization denied"),
            Self::LogitsMaterializationFailed { message } => {
                write!(f, "logits materialization failed: {message}")
            }
            Self::MemoryAllocationFailed { message } => {
                write!(f, "memory allocation failed: {message}")
            }
            Self::ProviderAssistedSamplingUnavailable => {
                f.write_str("provider-assisted sampling unavailable")
            }
            Self::ProviderExecutionFailed { message } => {
                write!(f, "provider execution failed: {message}")
            }
            Self::ResourceAffinityConflict { message } => {
                write!(f, "resource affinity conflict: {message}")
            }
            Self::TokenizerMetadataMissing { message } => {
                write!(f, "tokenizer metadata missing: {message}")
            }
            Self::ProcessorUnsupported { message } => write!(f, "processor unsupported: {message}"),
            Self::ProcessorFailed { message } => write!(f, "processor failed: {message}"),
            Self::PolicyDenied { message } => write!(f, "policy denied: {message}"),
            Self::BrowserFeatureUnsupported { message } => {
                write!(f, "browser feature unsupported: {message}")
            }
            Self::InternalSampling { message } => write!(f, "internal sampling error: {message}"),
        }
    }
}

impl Error for SamplingError {}

impl From<crate::GenerationError> for SamplingError {
    fn from(error: crate::GenerationError) -> Self {
        use crate::GenerationError;
        match error {
            GenerationError::ParameterInvalid {
                parameter: "temperature",
                message,
            } => SamplingError::TemperatureInvalid { message },
            GenerationError::ParameterInvalid { parameter, message } => {
                SamplingError::InvalidSamplingParameter { parameter, message }
            }
            GenerationError::DeterministicModeUnsupported { message } => {
                SamplingError::DeterministicModeUnsupported { message }
            }
            GenerationError::SamplingModeUnsupported { message } => {
                SamplingError::ProcessorUnsupported { message }
            }
            other => SamplingError::InvalidSamplingParameter {
                parameter: "generation parameters",
                message: other.to_string(),
            },
        }
    }
}

#[cfg(test)]
mod oracle;
#[cfg(test)]
mod tests;
