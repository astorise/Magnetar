//! Deterministic decisions on when and what to move between KV tiers
//! (`quantize-and-tier-kv-storage`, D09 task 3.1, planning half).
//!
//! The planner is side-effect free and never mutates the pool or the tier
//! store. Given pool pressure, candidate sessions and the store's declared
//! tier bounds and costs, it returns an ordered [`OffloadPlan`]:
//!
//! - nothing is planned below the high watermark;
//! - once occupancy reaches the high watermark the policy is "draining" and
//!   keeps planning until occupancy falls to the low watermark, so occupancy
//!   between the two watermarks neither starts nor stops a drain (hysteresis);
//! - candidates are taken idle-longest first (ties by identity), never when
//!   pinned or in flight, and never beyond the per-step transfer budget or the
//!   target tier's free capacity.
//!
//! [`decide_restore`] asks the store's own cost comparison whether a stored copy
//! should be restored or re-prefilled. [`prefetch_hint`] only ever forwards a
//! latency the caller measured; without one it returns nothing.
//!
//! [`apply_offload_plan`] is the thin executor: it applies a plan through
//! [`KvTierStore::offload`], one session at a time, and reports each outcome.
//! It is pool-level: it does not drive a model session.
//!
//! Limits: pages are counted as freed on the assumption that a candidate owns
//! its pages exclusively. Shared pages free nothing until their other owners
//! release them, so the executor's real result can differ from the plan's
//! projection. The tier's availability cannot be read from the store, so an
//! unavailable tier shows up as a per-session error from the executor.

use std::time::Duration;

use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::KvPagePool;
use crate::kv_tier_store::{
    CostComparison, KvTier, KvTierError, KvTierStore, OffloadReceipt, RestoreFallback,
};

/// The occupancy band that starts and ends a drain, in permille of the pool's
/// pages in use (`(page_count - free_pages) * 1000 / page_count`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OffloadWatermarks {
    /// A drain starts when occupancy is at or above this value.
    pub high_used_permille: u32,
    /// A drain ends when occupancy is at or below this value.
    pub low_used_permille: u32,
}

/// Why a policy or a plan request is refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OffloadPolicyError {
    /// The watermarks must satisfy `low < high <= 1000`.
    InvalidWatermarks,
    /// A zero transfer budget would never move anything.
    ZeroBudget,
    /// The target tier is not configured in the tier store.
    UnknownTier(KvTier),
    /// The pool has no pages to measure pressure against.
    EmptyPool,
    /// A byte or unit count overflowed.
    Arithmetic,
}

/// A candidate session for offload. Pinned or in-flight sessions are never
/// chosen, whatever their idle time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OffloadCandidate {
    pub id: KvCacheId,
    /// Ticks since the session last ran. Larger is idler.
    pub idle_ticks: u64,
    /// Committed tokens the session holds in the pool.
    pub committed_tokens: u32,
    pub pinned: bool,
    pub in_flight: bool,
}

/// The fixed configuration of a planner: where to offload, when, and how much
/// to move per step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OffloadPolicy {
    pub watermarks: OffloadWatermarks,
    pub tier: KvTier,
    /// Sum of the planned copies' bytes may not exceed this in one plan.
    pub max_bytes_per_step: u64,
}

impl OffloadPolicy {
    pub fn new(
        watermarks: OffloadWatermarks,
        tier: KvTier,
        max_bytes_per_step: u64,
    ) -> Result<Self, OffloadPolicyError> {
        let OffloadWatermarks {
            high_used_permille: high,
            low_used_permille: low,
        } = watermarks;
        if !(low < high && high <= 1000) {
            return Err(OffloadPolicyError::InvalidWatermarks);
        }
        if max_bytes_per_step == 0 {
            return Err(OffloadPolicyError::ZeroBudget);
        }
        Ok(Self {
            watermarks,
            tier,
            max_bytes_per_step,
        })
    }
}

/// The drain state carried between planning calls. Callers store it and pass
/// it back; the planner returns the state to keep next.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PressureState {
    #[default]
    Idle,
    Draining,
}

/// Why a plan stopped adding sessions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanStop {
    /// Pressure is below the high watermark, or the drain is finished.
    NotPressured,
    /// Projected occupancy reached the low watermark.
    LowWatermarkReached,
    /// Every eligible candidate was taken, skipped for budget or capacity, or
    /// ineligible. Occupancy may still be above the low watermark.
    CandidatesExhausted,
}

/// One planned copy, in the order it should be applied.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedOffload {
    pub id: KvCacheId,
    pub tier: KvTier,
    pub tokens: u32,
    /// Pages the session releases, counted from its committed tokens.
    pub pages: u32,
    /// Bytes copied, as the tier store counts them (`tokens * row_width * 4`).
    pub bytes: u64,
    /// The tier store's declared transfer cost for `bytes`, in units.
    pub transfer_units: u64,
}

/// An ordered plan. `state_after` is the state to carry into the next call;
/// occupancy is re-measured then, so a plan that fails to free pages keeps
/// draining.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OffloadPlan {
    pub state_before: PressureState,
    pub state_after: PressureState,
    pub occupancy_permille: u32,
    /// Occupancy the plan projects after all its copies are applied.
    pub projected_occupancy_permille: u32,
    pub entries: Vec<PlannedOffload>,
    pub total_bytes: u64,
    pub total_transfer_units: u64,
    pub stop: PlanStop,
}

fn occupancy_permille(page_count: u32, free_pages: u32) -> u32 {
    let used = u64::from(page_count.saturating_sub(free_pages));
    // `page_count > 0` is checked by the caller.
    (used * 1000 / u64::from(page_count)) as u32
}

fn pages_for(tokens: u32, page_size_tokens: u32) -> u32 {
    tokens.div_ceil(page_size_tokens)
}

fn copy_bytes(tokens: u32, row_width: u32) -> Option<u64> {
    u64::from(tokens)
        .checked_mul(u64::from(row_width))?
        .checked_mul(4)
}

/// Plans which sessions to offload now. Reads the pool's counters and the
/// store's tier bounds; changes neither.
pub fn plan_offload(
    policy: &OffloadPolicy,
    state: PressureState,
    pool: &KvPagePool,
    tiers: &KvTierStore,
    candidates: &[OffloadCandidate],
) -> Result<OffloadPlan, OffloadPolicyError> {
    let spec = tiers
        .spec(policy.tier)
        .ok_or(OffloadPolicyError::UnknownTier(policy.tier))?;
    let config = pool.config();
    if config.page_count == 0 || config.page_size_tokens == 0 {
        return Err(OffloadPolicyError::EmptyPool);
    }
    let stats = pool.stats();
    let occupancy = occupancy_permille(config.page_count, stats.free_pages);
    let OffloadWatermarks {
        high_used_permille: high,
        low_used_permille: low,
    } = policy.watermarks;

    let state_after = match state {
        PressureState::Idle if occupancy >= high => PressureState::Draining,
        PressureState::Idle => PressureState::Idle,
        PressureState::Draining if occupancy <= low => PressureState::Idle,
        PressureState::Draining => PressureState::Draining,
    };
    let mut plan = OffloadPlan {
        state_before: state,
        state_after,
        occupancy_permille: occupancy,
        projected_occupancy_permille: occupancy,
        entries: Vec::new(),
        total_bytes: 0,
        total_transfer_units: 0,
        stop: PlanStop::NotPressured,
    };
    if state_after == PressureState::Idle {
        return Ok(plan);
    }

    let mut eligible: Vec<&OffloadCandidate> = candidates
        .iter()
        .filter(|candidate| {
            !candidate.pinned && !candidate.in_flight && candidate.committed_tokens > 0
        })
        .collect();
    eligible.sort_by(|a, b| {
        b.idle_ticks
            .cmp(&a.idle_ticks)
            .then_with(|| a.id.cmp(&b.id))
    });

    let page_count = u64::from(config.page_count);
    let used_before = page_count - u64::from(stats.free_pages);
    let mut used = used_before;
    let free_capacity = spec
        .capacity_bytes
        .saturating_sub(tiers.used_bytes(policy.tier));
    plan.stop = PlanStop::CandidatesExhausted;

    for candidate in eligible {
        if projected_permille(page_count, used) <= low {
            plan.stop = PlanStop::LowWatermarkReached;
            break;
        }
        let bytes = copy_bytes(candidate.committed_tokens, config.row_width)
            .ok_or(OffloadPolicyError::Arithmetic)?;
        let fits_budget = plan
            .total_bytes
            .checked_add(bytes)
            .is_some_and(|total| total <= policy.max_bytes_per_step);
        let fits_tier = bytes <= free_capacity.saturating_sub(plan.total_bytes);
        if !(fits_budget && fits_tier) {
            // Too large for this step or the tier; a smaller candidate may
            // still fit, so keep scanning in the same order.
            continue;
        }
        let pages = pages_for(candidate.committed_tokens, config.page_size_tokens);
        let transfer_units = spec
            .transfer_units(bytes)
            .ok_or(OffloadPolicyError::Arithmetic)?;
        plan.total_bytes += bytes;
        plan.total_transfer_units = plan
            .total_transfer_units
            .checked_add(transfer_units)
            .ok_or(OffloadPolicyError::Arithmetic)?;
        used = used.saturating_sub(u64::from(pages));
        plan.entries.push(PlannedOffload {
            id: candidate.id.clone(),
            tier: policy.tier,
            tokens: candidate.committed_tokens,
            pages,
            bytes,
            transfer_units,
        });
    }
    if projected_permille(page_count, used) <= low {
        plan.stop = PlanStop::LowWatermarkReached;
    }
    plan.projected_occupancy_permille = projected_permille(page_count, used);
    Ok(plan)
}

fn projected_permille(page_count: u64, used: u64) -> u32 {
    (used * 1000 / page_count) as u32
}

/// Whether a stored copy is restored or re-prefilled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RestoreMode {
    /// Restore whenever the copy is intact.
    AlwaysRestore,
    /// Restore only when the store's declared restore cost is strictly below
    /// its re-prefill cost.
    CheaperOfRestoreAndReprefill,
}

/// The decision for one restore request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RestoreDecision {
    Restore {
        cost: CostComparison,
    },
    Reprefill {
        cost: CostComparison,
    },
    /// No copy is stored under the identity, so there is nothing to compare.
    Unavailable(KvTierError),
}

/// Decides restore or re-prefill for `id` from the store's own cost
/// comparison. Reads the store only.
pub fn decide_restore(tiers: &KvTierStore, id: &KvCacheId, mode: RestoreMode) -> RestoreDecision {
    match tiers.compare_cost(id) {
        Err(error) => RestoreDecision::Unavailable(error),
        Ok(cost) => match mode {
            RestoreMode::AlwaysRestore => RestoreDecision::Restore { cost },
            RestoreMode::CheaperOfRestoreAndReprefill if cost.restore_is_cheaper() => {
                RestoreDecision::Restore { cost }
            }
            RestoreMode::CheaperOfRestoreAndReprefill => RestoreDecision::Reprefill { cost },
        },
    }
}

/// A prefetch request for a restore the caller has measured.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefetchHint {
    pub id: KvCacheId,
    /// The caller's measured restore latency, passed through unchanged.
    pub measured_restore_latency: Duration,
}

/// Returns a prefetch hint only when the caller supplies a measured restore
/// latency and the decision is a restore. With no measurement, or a
/// re-prefill decision, nothing is hinted: no timing is ever invented.
pub fn prefetch_hint(
    id: &KvCacheId,
    decision: &RestoreDecision,
    measured_restore_latency: Option<Duration>,
) -> Option<PrefetchHint> {
    match (decision, measured_restore_latency) {
        (RestoreDecision::Restore { .. }, Some(latency)) => Some(PrefetchHint {
            id: id.clone(),
            measured_restore_latency: latency,
        }),
        _ => None,
    }
}

/// Applies `plan` in order through [`KvTierStore::offload`]. Each session is
/// offloaded atomically; a failure on one does not stop the others. Returns
/// one outcome per planned entry, in plan order.
pub fn apply_offload_plan(
    pool: &mut KvPagePool,
    tiers: &mut KvTierStore,
    plan: &OffloadPlan,
) -> Vec<(KvCacheId, Result<OffloadReceipt, KvTierError>)> {
    plan.entries
        .iter()
        .map(|entry| {
            let outcome = tiers.offload(pool, &entry.id, entry.tier);
            (entry.id.clone(), outcome)
        })
        .collect()
}

/// Restores `id` into `target` through the store, after the policy decision
/// allowed it. Re-prefill is never authorised here: the caller re-prefills on
/// a `Reprefill` decision.
pub fn restore_if_decided(
    pool: &mut KvPagePool,
    tiers: &mut KvTierStore,
    id: &KvCacheId,
    target: KvCacheId,
    decision: &RestoreDecision,
) -> Option<Result<crate::kv_tier_store::RestoreOutcome, KvTierError>> {
    match decision {
        RestoreDecision::Restore { .. } => {
            Some(tiers.restore(pool, id, target, RestoreFallback::Refuse))
        }
        RestoreDecision::Reprefill { .. } | RestoreDecision::Unavailable(_) => None,
    }
}
