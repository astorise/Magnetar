//! Local cost-aware request routing (E05).
//!
//! Chooses one eligible local Model Instance for a request. Eligibility is
//! checked before ranking: compatibility, session KV affinity (unless movement
//! is explicitly authorized), KV capacity, FLOP quota and the TTFT objective.
//! Only eligible candidates are ranked by cost. Every candidate's cost or
//! exclusion reason is returned, so the decision is auditable.
//!
//! The caller supplies the candidates from the Runtime's existing instance
//! and health state. This module does not discover Devices or Providers.

use std::error::Error;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RouteCandidate {
    pub instance: String,
    pub compatible: bool,
    /// Context length the request needs on this instance.
    pub context_tokens: usize,
    pub occupied_kv_tokens: usize,
    pub kv_capacity_tokens: usize,
    /// Estimated FLOPs for this request on this instance.
    pub flop_cost: u64,
    pub flop_quota_remaining: u64,
    /// Load pressure in percent; scales the FLOP cost up.
    pub pressure_percent: u8,
    pub estimated_ttft_steps: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RouteRequest {
    /// Instance that already holds this session's KV state, if any.
    pub affinity: Option<String>,
    /// Explicit permission to move the session off its affinity instance.
    pub movement_authorized: bool,
    pub ttft_objective_steps: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CandidateExclusion {
    Incompatible,
    AffinityConflict { affinity: String },
    KvCapacity,
    FlopQuota,
    TtftObjective,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateCost {
    pub instance: String,
    /// Cost of the candidate; present for every candidate with a computable cost.
    pub cost: Option<u64>,
    pub exclusion: Option<CandidateExclusion>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RouteDecision {
    pub instance: String,
    pub cost: u64,
    pub considered: Vec<CandidateCost>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RoutingError {
    NoCandidates,
    DuplicateCandidate(String),
    NoEligibleCandidate { considered: Vec<CandidateCost> },
}

impl fmt::Display for RoutingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidates => write!(formatter, "no local execution candidates"),
            Self::DuplicateCandidate(instance) => {
                write!(formatter, "candidate {instance} is listed twice")
            }
            Self::NoEligibleCandidate { considered } => write!(
                formatter,
                "none of {} local candidates is eligible",
                considered.len()
            ),
        }
    }
}

impl Error for RoutingError {}

/// Cost is the FLOP estimate scaled by `(100 + pressure) / 100`.
pub fn candidate_cost(candidate: &RouteCandidate) -> u64 {
    let scaled =
        u128::from(candidate.flop_cost) * (100 + u128::from(candidate.pressure_percent)) / 100;
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

pub fn route(
    request: &RouteRequest,
    candidates: &[RouteCandidate],
) -> Result<RouteDecision, RoutingError> {
    if candidates.is_empty() {
        return Err(RoutingError::NoCandidates);
    }
    let mut seen = std::collections::BTreeSet::new();
    for candidate in candidates {
        if !seen.insert(candidate.instance.as_str()) {
            return Err(RoutingError::DuplicateCandidate(candidate.instance.clone()));
        }
    }

    let mut considered = Vec::with_capacity(candidates.len());
    let mut eligible: Vec<(u64, &str)> = Vec::new();
    for candidate in candidates {
        let cost = candidate_cost(candidate);
        let exclusion = exclusion_for(request, candidate);
        if exclusion.is_none() {
            eligible.push((cost, candidate.instance.as_str()));
        }
        considered.push(CandidateCost {
            instance: candidate.instance.clone(),
            cost: Some(cost),
            exclusion,
        });
    }

    match eligible.iter().min() {
        Some(&(cost, instance)) => Ok(RouteDecision {
            instance: instance.to_owned(),
            cost,
            considered,
        }),
        None => Err(RoutingError::NoEligibleCandidate { considered }),
    }
}

fn exclusion_for(request: &RouteRequest, candidate: &RouteCandidate) -> Option<CandidateExclusion> {
    if !candidate.compatible {
        return Some(CandidateExclusion::Incompatible);
    }
    if let Some(affinity) = &request.affinity
        && !request.movement_authorized
        && affinity != &candidate.instance
    {
        return Some(CandidateExclusion::AffinityConflict {
            affinity: affinity.clone(),
        });
    }
    let needed_kv = candidate
        .occupied_kv_tokens
        .checked_add(candidate.context_tokens);
    if needed_kv.is_none_or(|needed| needed > candidate.kv_capacity_tokens) {
        return Some(CandidateExclusion::KvCapacity);
    }
    if candidate.flop_cost > candidate.flop_quota_remaining {
        return Some(CandidateExclusion::FlopQuota);
    }
    if request
        .ttft_objective_steps
        .is_some_and(|objective| candidate.estimated_ttft_steps > objective)
    {
        return Some(CandidateExclusion::TtftObjective);
    }
    None
}

#[cfg(test)]
mod tests;
