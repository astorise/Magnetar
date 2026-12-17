//! Measured, context-specialized kernel selection (see
//! `openspec/changes/select-kernels-from-measured-context`, C01, C05, C09).
//!
//! This module is pure Rust. It consumes measurement records that a caller
//! already obtained, indexes them by workload context, and decides which
//! eligible candidate runs. It never runs a benchmark, touches a Device,
//! loads a checkpoint or changes a Provider. Real measurement campaigns are
//! outside this module (see the change's tasks 5.4 and 1.2).
//!
//! Core rules, enforced by code shape and covered by tests:
//!
//! - Eligibility is evaluated first, with
//!   [`crate::kernel_selection_policy::evaluate_candidate_eligibility`].
//!   Measured speed is only ever compared between candidates that passed it.
//! - Evidence is exact-match on [`MeasuredContextKey`] (phase, batch class,
//!   context class, pressure, hardware architecture). Nearby evidence is
//!   reported as *extrapolated* and never ranked.
//! - Ties break on [`CandidateIdentity`]'s derived `Ord`, never on input
//!   order.
//! - Everything is disabled by default: [`MeasuredSelectionOptions::default`]
//!   yields [`MeasuredSelectionOutcome::Disabled`], and the caller keeps its
//!   existing selection path.
//!
//! Contents:
//!
//! - C05: [`BatchClass`], [`ContextClass`], [`ContextPressure`],
//!   [`MeasuredContextKey`] (specialization by phase, batch, context length,
//!   pressure and architecture).
//! - C01: [`MeasurementRecord`] / [`MeasurementStore`] (recording with
//!   validation, provenance, sample uncertainty, targeted invalidation) and
//!   [`select_measured_kernel`] (eligibility, then budget, then measured
//!   ranking, then conservative fallback, with a per-candidate decision
//!   journal).
//! - C09: [`SelectionControls`] (pins, targeted disable of optimization
//!   axes, runtime failure reporting, rollback at a caller-declared safe
//!   boundary with revalidation of every generation).

use crate::ProviderBinding;
use crate::kernel_benchmark::{BenchmarkFreshness, BenchmarkRecord};
use crate::kernel_selection_policy::{
    CandidateEligibilityInput, CandidateIdentity, GenerationPhase, KernelSelectionExclusionReason,
    PressureLevel, evaluate_candidate_eligibility,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
};

pub const KERNEL_MEASURED_SELECTION_CONTRACT_VERSION: &str = "0.1.0";

/// Minimum number of warm samples a record must carry before it is accepted.
/// The design asks for at least five warm runs when affordable.
pub const DEFAULT_MIN_SAMPLES: u32 = 5;

// ---------------------------------------------------------------------
// C05: Context Keys
// ---------------------------------------------------------------------

/// Batch width class, matching the qualification matrix sizes 1/4/16/32.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BatchClass {
    Single,
    UpTo4,
    UpTo16,
    UpTo32,
    Beyond,
}

impl BatchClass {
    pub const fn from_width(width: u32) -> Self {
        match width {
            0 | 1 => Self::Single,
            2..=4 => Self::UpTo4,
            5..=16 => Self::UpTo16,
            17..=32 => Self::UpTo32,
            _ => Self::Beyond,
        }
    }
}

/// Context length class, matching the qualification matrix sizes
/// 512/4096/16384 tokens.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ContextClass {
    UpTo512,
    UpTo4096,
    UpTo16384,
    Beyond,
}

impl ContextClass {
    pub const fn from_tokens(tokens: u64) -> Self {
        match tokens {
            0..=512 => Self::UpTo512,
            513..=4096 => Self::UpTo4096,
            4097..=16384 => Self::UpTo16384,
            _ => Self::Beyond,
        }
    }
}

/// Memory pressure class of a context key. Mirrors [`PressureLevel`] with an
/// ordering so keys can index ordered maps.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ContextPressure {
    Nominal,
    Elevated,
    Saturated,
}

impl From<PressureLevel> for ContextPressure {
    fn from(level: PressureLevel) -> Self {
        match level {
            PressureLevel::Nominal => Self::Nominal,
            PressureLevel::Elevated => Self::Elevated,
            PressureLevel::Saturated => Self::Saturated,
        }
    }
}

/// The workload context a measurement was taken under and a selection is
/// requested for, implementing "Context Specialized Kernel Selection"
/// (C05). Two keys are equal only when every component matches.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MeasuredContextKey {
    pub phase: GenerationPhase,
    pub batch: BatchClass,
    pub context: ContextClass,
    pub pressure: ContextPressure,
    pub architecture: String,
}

impl MeasuredContextKey {
    pub fn new(
        phase: GenerationPhase,
        batch_width: u32,
        context_tokens: u64,
        pressure: PressureLevel,
        architecture: impl Into<String>,
    ) -> Self {
        Self {
            phase,
            batch: BatchClass::from_width(batch_width),
            context: ContextClass::from_tokens(context_tokens),
            pressure: pressure.into(),
            architecture: architecture.into(),
        }
    }

    /// Distance between two keys for extrapolation purposes. Returns `None`
    /// when phase or architecture differ: evidence from another phase or
    /// another hardware architecture never applies, not even approximately.
    fn distance(&self, other: &Self) -> Option<u32> {
        if self.phase != other.phase || self.architecture != other.architecture {
            return None;
        }
        Some(
            gap(self.batch as u32, other.batch as u32)
                + gap(self.context as u32, other.context as u32)
                + gap(self.pressure as u32, other.pressure as u32),
        )
    }
}

fn gap(a: u32, b: u32) -> u32 {
    a.abs_diff(b)
}

// ---------------------------------------------------------------------
// C01: Measurement Records
// ---------------------------------------------------------------------

/// Where a measurement came from. A record is only usable when it is
/// complete and matches the current provider and driver/runtime versions.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MeasurementProvenance {
    pub benchmark_profile_version: u32,
    pub provider_version: String,
    pub driver_runtime_version: String,
}

impl MeasurementProvenance {
    pub fn is_complete(&self) -> bool {
        self.benchmark_profile_version > 0
            && !self.provider_version.trim().is_empty()
            && !self.driver_runtime_version.trim().is_empty()
    }
}

/// One measured candidate in one context, with its summary statistics.
///
/// Latency is in milliseconds and lower is better. `latency_ms_stddev` is
/// the sample standard deviation over `sample_count` warm runs. Uncertainty
/// is reported as a standard error, `stddev / sqrt(n)`, in each journal
/// entry, so a reader can see how much a ranking rests on noise.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasurementRecord {
    pub candidate: CandidateIdentity,
    pub context: MeasuredContextKey,
    pub provenance: MeasurementProvenance,
    pub freshness: BenchmarkFreshness,
    pub latency_ms_mean: f64,
    pub latency_ms_stddev: f64,
    pub sample_count: u32,
}

/// Metric name under which a [`BenchmarkRecord`] carries the latency sample
/// standard deviation, in milliseconds, inside `BenchmarkMetrics::extra`.
pub const BENCHMARK_LATENCY_STDDEV_METRIC: &str = "latency_millis_stddev";

impl MeasurementRecord {
    pub fn standard_error_ms(&self) -> f64 {
        self.latency_ms_stddev / f64::from(self.sample_count.max(1)).sqrt()
    }

    /// Builds a measurement from a Kernel Benchmark record, so real benchmark
    /// output feeds selection through this module. The record must be
    /// authoritative (workload, architecture and provider metadata present,
    /// at least one measurement), must carry a driver/runtime version, a
    /// latency and a spread, and must match the context key it is filed
    /// under. Freshness is carried through and checked at selection time.
    pub fn from_benchmark_record(
        candidate: CandidateIdentity,
        context: MeasuredContextKey,
        benchmark: &BenchmarkRecord,
        benchmark_profile_version: u32,
    ) -> Result<Self, MeasuredSelectionRefusal> {
        let profile = &benchmark.profile;
        if !profile.is_authoritative() {
            return Err(MeasuredSelectionRefusal::NonAuthoritativeBenchmark);
        }
        let batch_matches = profile.batch_size.is_none_or(|batch| {
            BatchClass::from_width(u32::try_from(batch).unwrap_or(u32::MAX)) == context.batch
        });
        let context_matches = profile
            .sequence_length
            .is_none_or(|tokens| ContextClass::from_tokens(tokens) == context.context);
        if profile.hardware_architecture != context.architecture
            || !batch_matches
            || !context_matches
        {
            return Err(MeasuredSelectionRefusal::ContextMismatch);
        }
        let driver_runtime_version = profile
            .driver_runtime_version
            .clone()
            .ok_or(MeasuredSelectionRefusal::MissingProvenance)?;
        let latency_ms_mean = benchmark
            .metrics
            .latency_millis
            .ok_or(MeasuredSelectionRefusal::InvalidLatency)?;
        let latency_ms_stddev = benchmark
            .metrics
            .extra
            .get(BENCHMARK_LATENCY_STDDEV_METRIC)
            .copied()
            .ok_or(MeasuredSelectionRefusal::MissingSpread)?;
        Ok(Self {
            candidate,
            context,
            provenance: MeasurementProvenance {
                benchmark_profile_version,
                provider_version: profile.provider_version.clone(),
                driver_runtime_version,
            },
            freshness: benchmark.freshness,
            latency_ms_mean,
            latency_ms_stddev,
            sample_count: profile.measurement_count,
        })
    }
}

/// Structured refusals of this module, both for recording and for
/// selection/rollback.
#[derive(Clone, Debug, PartialEq)]
pub enum MeasuredSelectionRefusal {
    InvalidLatency,
    InsufficientSamples { observed: u32, required: u32 },
    MissingProvenance,
    OlderThanStored { stored: u32, offered: u32 },
    StaleEvidence,
    ProvenanceMismatch,
    DuplicateCandidate,
    NoEligibleCandidate,
    PinnedUnavailable,
    PinnedIneligible(KernelSelectionExclusionReason),
    NotAtSafeBoundary,
    NoRollbackTarget,
    NonAuthoritativeBenchmark,
    ContextMismatch,
    MissingSpread,
}

impl fmt::Display for MeasuredSelectionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLatency => write!(f, "measured latency or spread is not a finite value"),
            Self::InsufficientSamples { observed, required } => {
                write!(f, "measurement has {observed} samples, {required} required")
            }
            Self::MissingProvenance => write!(f, "measurement provenance is incomplete"),
            Self::OlderThanStored { stored, offered } => write!(
                f,
                "offered benchmark profile version {offered} is older than stored {stored}"
            ),
            Self::StaleEvidence => write!(f, "measurement evidence is stale"),
            Self::ProvenanceMismatch => {
                write!(
                    f,
                    "measurement provider or driver version differs from the current one"
                )
            }
            Self::DuplicateCandidate => write!(f, "the same candidate was offered twice"),
            Self::NoEligibleCandidate => write!(f, "no candidate is eligible"),
            Self::PinnedUnavailable => write!(f, "the pinned candidate was not offered"),
            Self::PinnedIneligible(reason) => {
                write!(f, "the pinned candidate is ineligible: {reason:?}")
            }
            Self::NotAtSafeBoundary => write!(f, "rollback requested outside a safe boundary"),
            Self::NoRollbackTarget => write!(f, "no earlier generation can be revalidated"),
            Self::NonAuthoritativeBenchmark => {
                write!(
                    f,
                    "benchmark record lacks authoritative workload or provider metadata"
                )
            }
            Self::ContextMismatch => write!(f, "benchmark record does not match its context key"),
            Self::MissingSpread => write!(f, "benchmark record carries no latency spread"),
        }
    }
}

impl Error for MeasuredSelectionRefusal {}

/// Options for measured selection. Disabled by default; with the default
/// options no selection is made and the caller's existing path stays in
/// effect.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredSelectionOptions {
    pub enabled: bool,
    pub min_samples: u32,
    /// A measured candidate whose mean exceeds this budget is not ranked.
    pub latency_budget_ms: Option<f64>,
}

impl Default for MeasuredSelectionOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            min_samples: DEFAULT_MIN_SAMPLES,
            latency_budget_ms: None,
        }
    }
}

/// Which records a [`MeasurementStore::invalidate`] call removes.
#[derive(Clone, Debug, PartialEq)]
pub enum StoreInvalidation {
    Candidate(CandidateIdentity),
    Provider(ProviderBinding),
    Architecture(String),
    Everything,
}

impl StoreInvalidation {
    fn matches(&self, candidate: &CandidateIdentity, context: &MeasuredContextKey) -> bool {
        match self {
            Self::Candidate(identity) => candidate == identity,
            Self::Provider(provider) => &candidate.provider == provider,
            Self::Architecture(architecture) => &context.architecture == architecture,
            Self::Everything => true,
        }
    }
}

/// Recorded measurements, keyed by candidate and context.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasurementStore {
    records: BTreeMap<(CandidateIdentity, MeasuredContextKey), MeasurementRecord>,
}

impl MeasurementStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Records a measurement after structural validation. A record with an
    /// older benchmark profile version than the stored one for the same key
    /// is refused, so a stale re-submission cannot overwrite newer evidence.
    pub fn record(
        &mut self,
        record: MeasurementRecord,
        min_samples: u32,
    ) -> Result<(), MeasuredSelectionRefusal> {
        if !record.latency_ms_mean.is_finite()
            || record.latency_ms_mean <= 0.0
            || !record.latency_ms_stddev.is_finite()
            || record.latency_ms_stddev < 0.0
        {
            return Err(MeasuredSelectionRefusal::InvalidLatency);
        }
        if record.sample_count < min_samples {
            return Err(MeasuredSelectionRefusal::InsufficientSamples {
                observed: record.sample_count,
                required: min_samples,
            });
        }
        if !record.provenance.is_complete() {
            return Err(MeasuredSelectionRefusal::MissingProvenance);
        }
        let key = (record.candidate.clone(), record.context.clone());
        if let Some(stored) = self.records.get(&key)
            && record.provenance.benchmark_profile_version
                < stored.provenance.benchmark_profile_version
        {
            return Err(MeasuredSelectionRefusal::OlderThanStored {
                stored: stored.provenance.benchmark_profile_version,
                offered: record.provenance.benchmark_profile_version,
            });
        }
        self.records.insert(key, record);
        Ok(())
    }

    pub fn get(
        &self,
        candidate: &CandidateIdentity,
        context: &MeasuredContextKey,
    ) -> Option<&MeasurementRecord> {
        self.records.get(&(candidate.clone(), context.clone()))
    }

    /// Removes records matched by `scope` and returns how many were removed.
    /// Invalidation is targeted: records outside the scope stay.
    pub fn invalidate(&mut self, scope: &StoreInvalidation) -> usize {
        let before = self.records.len();
        self.records
            .retain(|(candidate, context), _| !scope.matches(candidate, context));
        before - self.records.len()
    }

    /// The closest key with evidence for `candidate`, used only to mark
    /// extrapolation in the journal. Ties break on the key's `Ord`.
    fn nearest_extrapolation(
        &self,
        candidate: &CandidateIdentity,
        context: &MeasuredContextKey,
    ) -> Option<MeasuredContextKey> {
        self.records
            .keys()
            .filter(|(stored_candidate, stored_context)| {
                stored_candidate == candidate && stored_context != context
            })
            .filter_map(|(_, stored_context)| {
                context
                    .distance(stored_context)
                    .map(|distance| (distance, stored_context))
            })
            .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)))
            .map(|(_, stored_context)| stored_context.clone())
    }
}

// ---------------------------------------------------------------------
// C01: Selection With Decision Journal
// ---------------------------------------------------------------------

/// A candidate offered to selection, with its hard eligibility inputs and
/// whether it is the declared conservative fallback.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredCandidate {
    pub identity: CandidateIdentity,
    pub eligibility: CandidateEligibilityInput,
    pub conservative: bool,
}

/// Why a candidate ended where it did. One entry per offered candidate.
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateVerdict {
    Excluded(KernelSelectionExclusionReason),
    EvidenceRejected(MeasuredSelectionRefusal),
    /// No measurement in the exact context. `extrapolated_from` names the
    /// nearest measured context; that evidence is never ranked.
    NoExactEvidence {
        extrapolated_from: Option<MeasuredContextKey>,
    },
    OverBudget {
        latency_ms_mean: f64,
        budget_ms: f64,
    },
    Ranked {
        position: usize,
        latency_ms_mean: f64,
        standard_error_ms: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionEntry {
    pub candidate: CandidateIdentity,
    pub verdict: CandidateVerdict,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectionBasis {
    /// The best measured, eligible, in-budget candidate in the exact context.
    Measured,
    /// No ranked candidate existed, so the declared conservative candidate
    /// was chosen.
    ConservativeFallback,
    /// The caller pinned this candidate.
    Pinned,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredSelection {
    pub chosen: CandidateIdentity,
    pub basis: SelectionBasis,
    pub context: MeasuredContextKey,
    /// Sorted by candidate identity so identical inputs give identical
    /// journals regardless of input order.
    pub journal: Vec<DecisionEntry>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MeasuredSelectionOutcome {
    /// Options are disabled or the selection axis is disabled. The caller
    /// keeps its existing selection path.
    Disabled,
    Selected(MeasuredSelection),
}

fn check_record(
    record: &MeasurementRecord,
    current: &MeasurementProvenance,
    options: &MeasuredSelectionOptions,
) -> Result<(), MeasuredSelectionRefusal> {
    if record.sample_count < options.min_samples {
        return Err(MeasuredSelectionRefusal::InsufficientSamples {
            observed: record.sample_count,
            required: options.min_samples,
        });
    }
    if record.provenance.provider_version != current.provider_version
        || record.provenance.driver_runtime_version != current.driver_runtime_version
    {
        return Err(MeasuredSelectionRefusal::ProvenanceMismatch);
    }
    if !matches!(record.freshness, BenchmarkFreshness::Fresh) {
        return Err(MeasuredSelectionRefusal::StaleEvidence);
    }
    Ok(())
}

/// Selects one candidate for `context` from measured evidence.
///
/// Order of decisions:
/// 1. Disabled options return [`MeasuredSelectionOutcome::Disabled`] and
///    perform no lookup.
/// 2. Each candidate passes [`evaluate_candidate_eligibility`]. Failures
///    are journaled and never ranked, whatever their measured speed.
/// 3. Eligible candidates need an exact-context record that passes
///    sample, provenance and freshness checks, and is within budget.
/// 4. Those are ranked by mean latency, ties broken by candidate identity.
/// 5. If none is ranked, the lowest-identity eligible conservative candidate
///    is chosen. Nearby evidence is only reported as extrapolated.
pub fn select_measured_kernel(
    store: &MeasurementStore,
    context: &MeasuredContextKey,
    current: &MeasurementProvenance,
    candidates: &[MeasuredCandidate],
    options: &MeasuredSelectionOptions,
) -> Result<MeasuredSelectionOutcome, MeasuredSelectionRefusal> {
    if !options.enabled {
        return Ok(MeasuredSelectionOutcome::Disabled);
    }

    let mut ordered: Vec<&MeasuredCandidate> = candidates.iter().collect();
    ordered.sort_by(|a, b| a.identity.cmp(&b.identity));
    if ordered
        .windows(2)
        .any(|pair| pair[0].identity == pair[1].identity)
    {
        return Err(MeasuredSelectionRefusal::DuplicateCandidate);
    }

    let mut eligible = vec![false; ordered.len()];
    let mut verdicts: Vec<Option<CandidateVerdict>> = vec![None; ordered.len()];
    // (index into `ordered`, record) for candidates that can be ranked.
    let mut measured: Vec<(usize, &MeasurementRecord)> = Vec::new();

    for (index, candidate) in ordered.iter().enumerate() {
        if let Err(reason) = evaluate_candidate_eligibility(&candidate.eligibility) {
            verdicts[index] = Some(CandidateVerdict::Excluded(reason));
            continue;
        }
        eligible[index] = true;
        match store.get(&candidate.identity, context) {
            None => {
                verdicts[index] = Some(CandidateVerdict::NoExactEvidence {
                    extrapolated_from: store.nearest_extrapolation(&candidate.identity, context),
                });
            }
            Some(record) => {
                if let Err(refusal) = check_record(record, current, options) {
                    verdicts[index] = Some(CandidateVerdict::EvidenceRejected(refusal));
                    continue;
                }
                match options.latency_budget_ms {
                    Some(budget) if record.latency_ms_mean > budget => {
                        verdicts[index] = Some(CandidateVerdict::OverBudget {
                            latency_ms_mean: record.latency_ms_mean,
                            budget_ms: budget,
                        });
                    }
                    _ => measured.push((index, record)),
                }
            }
        }
    }

    measured.sort_by(|a, b| {
        a.1.latency_ms_mean
            .total_cmp(&b.1.latency_ms_mean)
            .then_with(|| ordered[a.0].identity.cmp(&ordered[b.0].identity))
    });
    for (position, (index, record)) in measured.iter().enumerate() {
        verdicts[*index] = Some(CandidateVerdict::Ranked {
            position,
            latency_ms_mean: record.latency_ms_mean,
            standard_error_ms: record.standard_error_ms(),
        });
    }

    let (chosen_index, basis) = match measured.first() {
        Some((index, _)) => (*index, SelectionBasis::Measured),
        None => {
            let index = ordered
                .iter()
                .enumerate()
                .position(|(index, candidate)| candidate.conservative && eligible[index])
                .ok_or(MeasuredSelectionRefusal::NoEligibleCandidate)?;
            (index, SelectionBasis::ConservativeFallback)
        }
    };

    let journal = ordered
        .iter()
        .zip(verdicts)
        .map(|(candidate, verdict)| DecisionEntry {
            candidate: candidate.identity.clone(),
            verdict: verdict.unwrap_or(CandidateVerdict::NoExactEvidence {
                extrapolated_from: None,
            }),
        })
        .collect();

    Ok(MeasuredSelectionOutcome::Selected(MeasuredSelection {
        chosen: ordered[chosen_index].identity.clone(),
        basis,
        context: context.clone(),
        journal,
    }))
}

// ---------------------------------------------------------------------
// C09: Pins, Targeted Disable, Rollback
// ---------------------------------------------------------------------

/// Optimization axes that can be disabled individually.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OptimizationAxis {
    /// Measured selection itself. Disabled means the caller's path is used.
    MeasuredSelection,
    /// Context specialization of the choice. Recorded for reporting.
    ContextSpecialization,
    /// Adaptive retuning. Turned off by a pin regardless of this setting.
    AdaptiveRetuning,
}

/// One active kernel generation: a candidate plus a monotonically increasing
/// number, so diagnostics can name exactly which generation ran.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub identity: CandidateIdentity,
    pub number: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RollbackReason {
    RuntimeFailure,
    Requested,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RollbackSkipReason {
    Revoked,
    Ineligible(KernelSelectionExclusionReason),
}

/// Diagnostic record of a rollback: what was active, what was restored and
/// which earlier generations were skipped and why.
#[derive(Clone, Debug, PartialEq)]
pub struct RollbackReport {
    pub from: Option<Generation>,
    pub to: Generation,
    pub reason: RollbackReason,
    pub skipped: Vec<(CandidateIdentity, RollbackSkipReason)>,
}

/// Per-model-instance controls for pins, targeted disables, runtime failures
/// and rollback history.
#[derive(Clone, Debug)]
pub struct SelectionControls {
    pinned: Option<CandidateIdentity>,
    disabled: BTreeSet<OptimizationAxis>,
    revoked: BTreeSet<CandidateIdentity>,
    active: Option<Generation>,
    history: Vec<Generation>,
    next_number: u64,
}

impl Default for SelectionControls {
    fn default() -> Self {
        Self {
            pinned: None,
            disabled: BTreeSet::new(),
            revoked: BTreeSet::new(),
            active: None,
            history: Vec::new(),
            next_number: 1,
        }
    }
}

impl SelectionControls {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pins one candidate. While pinned, selection returns that candidate or
    /// fails explicitly, and adaptive retuning is off.
    pub fn pin(&mut self, identity: CandidateIdentity) {
        self.pinned = Some(identity);
    }

    pub fn unpin(&mut self) {
        self.pinned = None;
    }

    pub fn pinned(&self) -> Option<&CandidateIdentity> {
        self.pinned.as_ref()
    }

    pub fn disable(&mut self, axis: OptimizationAxis) {
        self.disabled.insert(axis);
    }

    pub fn enable(&mut self, axis: OptimizationAxis) {
        self.disabled.remove(&axis);
    }

    pub fn axis_enabled(&self, axis: OptimizationAxis) -> bool {
        !self.disabled.contains(&axis)
    }

    /// Adaptive retuning runs only when no pin is set and its axis is
    /// enabled. A pin therefore keeps the selected identities reproducible.
    pub fn adaptive_retuning_active(&self) -> bool {
        self.pinned.is_none() && self.axis_enabled(OptimizationAxis::AdaptiveRetuning)
    }

    pub fn active(&self) -> Option<&Generation> {
        self.active.as_ref()
    }

    pub fn history(&self) -> &[Generation] {
        &self.history
    }

    /// Selects a candidate and makes it the active generation.
    ///
    /// Revoked candidates are excluded before any ranking. A pin takes
    /// precedence over measured ranking. A disabled measured-selection axis
    /// returns [`MeasuredSelectionOutcome::Disabled`].
    pub fn select(
        &mut self,
        store: &MeasurementStore,
        context: &MeasuredContextKey,
        current: &MeasurementProvenance,
        candidates: &[MeasuredCandidate],
        options: &MeasuredSelectionOptions,
    ) -> Result<MeasuredSelectionOutcome, MeasuredSelectionRefusal> {
        if !options.enabled {
            return Ok(MeasuredSelectionOutcome::Disabled);
        }
        let overlaid: Vec<MeasuredCandidate> = candidates
            .iter()
            .map(|candidate| {
                let mut candidate = candidate.clone();
                if self.revoked.contains(&candidate.identity) {
                    candidate.eligibility.revoked = true;
                }
                candidate
            })
            .collect();

        if let Some(pin) = self.pinned.clone() {
            let pinned = overlaid
                .iter()
                .find(|candidate| candidate.identity == pin)
                .ok_or(MeasuredSelectionRefusal::PinnedUnavailable)?;
            evaluate_candidate_eligibility(&pinned.eligibility)
                .map_err(MeasuredSelectionRefusal::PinnedIneligible)?;
            self.activate(pin.clone());
            return Ok(MeasuredSelectionOutcome::Selected(MeasuredSelection {
                chosen: pin,
                basis: SelectionBasis::Pinned,
                context: context.clone(),
                journal: Vec::new(),
            }));
        }

        if !self.axis_enabled(OptimizationAxis::MeasuredSelection) {
            return Ok(MeasuredSelectionOutcome::Disabled);
        }
        let outcome = select_measured_kernel(store, context, current, &overlaid, options)?;
        if let MeasuredSelectionOutcome::Selected(selection) = &outcome {
            self.activate(selection.chosen.clone());
        }
        Ok(outcome)
    }

    fn activate(&mut self, identity: CandidateIdentity) {
        if self
            .active
            .as_ref()
            .is_some_and(|generation| generation.identity == identity)
        {
            return;
        }
        if let Some(previous) = self.active.take() {
            self.history.push(previous);
        }
        self.active = Some(Generation {
            identity,
            number: self.next_number,
        });
        self.next_number += 1;
    }

    /// Records a runtime failure of `identity`. It is revoked for all future
    /// selection, and if it is the active generation, new work stops using it
    /// at once. Returns whether it was the active generation.
    pub fn report_runtime_failure(&mut self, identity: &CandidateIdentity) -> bool {
        self.revoked.insert(identity.clone());
        if self
            .active
            .as_ref()
            .is_some_and(|generation| &generation.identity == identity)
        {
            self.active = None;
            return true;
        }
        false
    }

    /// Rolls back to the newest earlier generation that revalidates.
    ///
    /// Only callable at a caller-declared safe boundary, such as a committed
    /// token boundary. Each candidate is revalidated through `revalidate`,
    /// which supplies its current eligibility inputs (trust, affinity,
    /// capacity). Revoked generations and ineligible ones are skipped and
    /// reported. No generation is restored blindly. On error the state is
    /// unchanged.
    pub fn rollback(
        &mut self,
        safe_boundary: bool,
        reason: RollbackReason,
        mut revalidate: impl FnMut(&CandidateIdentity) -> CandidateEligibilityInput,
    ) -> Result<RollbackReport, MeasuredSelectionRefusal> {
        if !safe_boundary {
            return Err(MeasuredSelectionRefusal::NotAtSafeBoundary);
        }
        let mut skipped = Vec::new();
        let mut target: Option<(usize, CandidateIdentity)> = None;
        for index in (0..self.history.len()).rev() {
            let identity = self.history[index].identity.clone();
            if self.revoked.contains(&identity) {
                skipped.push((identity, RollbackSkipReason::Revoked));
                continue;
            }
            match evaluate_candidate_eligibility(&revalidate(&identity)) {
                Ok(()) => {
                    target = Some((index, identity));
                    break;
                }
                Err(exclusion) => {
                    skipped.push((identity, RollbackSkipReason::Ineligible(exclusion)));
                }
            }
        }
        let (index, identity) = target.ok_or(MeasuredSelectionRefusal::NoRollbackTarget)?;

        let from = self.active.take();
        self.history.truncate(index);
        let to = Generation {
            identity,
            number: self.next_number,
        };
        self.next_number += 1;
        self.active = Some(to.clone());
        Ok(RollbackReport {
            from,
            to,
            reason,
            skipped,
        })
    }
}

#[cfg(test)]
mod tests;
