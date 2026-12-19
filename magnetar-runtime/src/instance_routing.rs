//! Local routing of a request across the live Model Instances of one Runtime
//! (E05, task 4.1).
//!
//! Builds [`RouteCandidate`]s from a [`ModelInstanceManager`] and ranks them
//! with the pure [`route`] in `serving_routing`. Before ranking, an instance is
//! excluded when the manager does not admit it for generation (the same
//! lifecycle, readiness and warmup gate as `generation_reference`), when it has
//! no caller-supplied load snapshot, or when its memory quota has no headroom
//! for the request. Every excluded instance is reported with its reason.
//!
//! Compatibility (artifact and active adapter set) is passed to the pure router
//! as `compatible = false`, so it is recorded in the considered list there.
//!
//! Routing only reads the manager. It is not called by the generation path.

use std::collections::BTreeMap;
use std::fmt;

use crate::model_instance::{ModelInstanceError, ModelInstanceId, ModelInstanceManager};
use crate::serving_routing::{
    CandidateCost, CandidateExclusion, RouteCandidate, RouteDecision, RouteRequest, RoutingError,
    route,
};
use crate::{AdapterSetId, ModelArtifactId};

/// What one request needs from a Model Instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceRouteRequest {
    /// The model artifact the instance must serve.
    pub model: ModelArtifactId,
    /// The active adapter set the instance must have; `None` means no adapters.
    pub adapter_set: Option<AdapterSetId>,
    /// Context length the request needs on the chosen instance.
    pub context_tokens: usize,
    /// Estimated FLOPs for this request.
    pub flop_cost: u64,
    /// Bytes the request charges to the instance's memory quota. Zero skips the
    /// quota check.
    pub memory_bytes: u64,
    /// Session affinity, movement authorization and TTFT objective. The
    /// affinity string is a [`ModelInstanceId`] string.
    pub route: RouteRequest,
}

/// Caller-supplied load figures for one instance. The manager does not track
/// KV tokens, FLOP quota, pressure or TTFT, so these come from the caller.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct InstanceRouteLoad {
    pub occupied_kv_tokens: usize,
    pub kv_capacity_tokens: usize,
    pub flop_quota_remaining: u64,
    pub pressure_percent: u8,
    pub estimated_ttft_steps: u64,
}

/// Why an instance was not offered to the ranking.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstanceExclusion {
    /// The manager refuses generation on this instance (not Ready, Draining,
    /// Suspended, Failed, or not warmed).
    NotAdmitted {
        instance: ModelInstanceId,
        error: ModelInstanceError,
    },
    /// No [`InstanceRouteLoad`] was supplied for this instance.
    NoLoadSnapshot { instance: ModelInstanceId },
    /// The request's memory bytes exceed the instance's quota headroom.
    QuotaExceeded {
        instance: ModelInstanceId,
        requested: u64,
        remaining: u64,
    },
}

/// A load figure an objective needs that the Runtime does not hold, so the
/// caller must supply it per instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteSignal {
    /// Remaining FLOP quota. The router always checks it against the request.
    FlopQuota,
    /// Estimated time to first token. Checked only when the request sets a
    /// TTFT objective.
    Ttft,
}

/// Caller-supplied figures the Runtime cannot derive. `None` means the caller
/// did not supply that figure.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct InstanceSignalOverride {
    pub flop_quota_remaining: Option<u64>,
    pub estimated_ttft_steps: Option<u64>,
}

/// Per-instance caller-supplied signals, keyed by Model Instance.
pub type InstanceSignalOverrides = BTreeMap<ModelInstanceId, InstanceSignalOverride>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceRouteDecision {
    pub instance: ModelInstanceId,
    pub cost: u64,
    /// Every instance that reached the ranking, with its cost or exclusion.
    pub considered: Vec<CandidateCost>,
    /// Instances removed before the ranking, with their reasons.
    pub excluded: Vec<InstanceExclusion>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstanceRoutingError {
    /// The manager holds no Model Instance at all.
    NoInstances,
    /// No instance was eligible. `excluded` lists the pre-ranking exclusions,
    /// `considered` the ranking's exclusions.
    NoEligibleInstance {
        excluded: Vec<InstanceExclusion>,
        considered: Vec<CandidateCost>,
    },
    /// The pure router refused for another reason.
    Route(RoutingError),
    /// An objective needs `signal` for `instance`, and no caller supplied it.
    /// The route is refused rather than ranked on a guessed figure.
    MissingSignal {
        instance: ModelInstanceId,
        signal: RouteSignal,
    },
    /// The KV page pool could not report the pages `instance` holds.
    KvAccounting {
        instance: ModelInstanceId,
        reason: String,
    },
}

impl fmt::Display for InstanceRoutingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoInstances => write!(formatter, "no Model Instance is loaded"),
            Self::NoEligibleInstance { .. } => {
                write!(formatter, "no Model Instance is eligible for the request")
            }
            Self::Route(error) => write!(formatter, "{error}"),
            Self::MissingSignal { instance, signal } => write!(
                formatter,
                "routing needs {signal:?} for {instance}, and the caller supplied none"
            ),
            Self::KvAccounting { instance, reason } => {
                write!(formatter, "KV pages of {instance} cannot be read: {reason}")
            }
        }
    }
}

/// One entry of the routing log: a pre-ranking exclusion, or a ranked
/// candidate with its cost or the reason it was excluded from ranking.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstanceRoutingLogEntry {
    Excluded(InstanceExclusion),
    Considered {
        instance: String,
        cost: Option<u64>,
        exclusion: Option<CandidateExclusion>,
    },
}

impl fmt::Display for InstanceRoutingLogEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Excluded(exclusion) => {
                write!(formatter, "excluded before ranking: {exclusion:?}")
            }
            Self::Considered {
                instance,
                cost,
                exclusion,
            } => match (cost, exclusion) {
                (_, Some(reason)) => write!(formatter, "{instance}: excluded ({reason:?})"),
                (Some(cost), None) => write!(formatter, "{instance}: eligible, cost {cost}"),
                (None, None) => write!(formatter, "{instance}: eligible, no cost"),
            },
        }
    }
}

/// The instance chosen from a decision, with the routing log for auditing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceSelection {
    pub instance: ModelInstanceId,
    pub cost: u64,
    /// Every pre-ranking exclusion first, then every ranked candidate, in the
    /// order the router reported them.
    pub log: Vec<InstanceRoutingLogEntry>,
}

/// Returns the chosen instance of `decision` with its routing log. The
/// decision is not changed.
pub fn select_instance(decision: &InstanceRouteDecision) -> InstanceSelection {
    let log =
        decision
            .excluded
            .iter()
            .cloned()
            .map(InstanceRoutingLogEntry::Excluded)
            .chain(decision.considered.iter().map(|candidate| {
                InstanceRoutingLogEntry::Considered {
                    instance: candidate.instance.clone(),
                    cost: candidate.cost,
                    exclusion: candidate.exclusion.clone(),
                }
            }))
            .collect();
    InstanceSelection {
        instance: decision.instance.clone(),
        cost: decision.cost,
        log,
    }
}

/// Routes `request` across the instances of `manager`. Read-only: neither the
/// manager nor any instance is changed.
pub fn route_instance(
    manager: &ModelInstanceManager,
    request: &InstanceRouteRequest,
    loads: &BTreeMap<ModelInstanceId, InstanceRouteLoad>,
) -> Result<InstanceRouteDecision, InstanceRoutingError> {
    if manager.instances().next().is_none() {
        return Err(InstanceRoutingError::NoInstances);
    }

    let mut excluded = Vec::new();
    let mut candidates = Vec::new();
    let mut ids: BTreeMap<String, ModelInstanceId> = BTreeMap::new();
    for instance in manager.instances() {
        let id = instance.id.clone();
        if let Err(error) = manager.generation_reference(&id) {
            excluded.push(InstanceExclusion::NotAdmitted {
                instance: id,
                error,
            });
            continue;
        }
        let Some(load) = loads.get(&id) else {
            excluded.push(InstanceExclusion::NoLoadSnapshot { instance: id });
            continue;
        };
        // Quota is enforced only when the manager has a ledger. An instance
        // with no account (zero residency) has no headroom at all.
        if let Some(ledger) = manager.memory_quota()
            && request.memory_bytes > 0
        {
            let remaining = match (ledger.quota_of(&id), ledger.charged_of(&id)) {
                (Ok(quota), Ok(charged)) => quota.saturating_sub(charged),
                _ => 0,
            };
            if request.memory_bytes > remaining {
                excluded.push(InstanceExclusion::QuotaExceeded {
                    instance: id,
                    requested: request.memory_bytes,
                    remaining,
                });
                continue;
            }
        }

        let status = instance.status();
        let definition = instance.definition();
        let compatible = status.artifact == request.model
            && definition.adapter_state.active_adapter_set == request.adapter_set;
        let name = id.as_str().to_owned();
        candidates.push(RouteCandidate {
            instance: name.clone(),
            compatible,
            context_tokens: request.context_tokens,
            occupied_kv_tokens: load.occupied_kv_tokens,
            kv_capacity_tokens: load.kv_capacity_tokens,
            flop_cost: request.flop_cost,
            flop_quota_remaining: load.flop_quota_remaining,
            pressure_percent: load.pressure_percent,
            estimated_ttft_steps: load.estimated_ttft_steps,
        });
        ids.insert(name, id);
    }

    if candidates.is_empty() {
        return Err(InstanceRoutingError::NoEligibleInstance {
            excluded,
            considered: Vec::new(),
        });
    }
    match route(&request.route, &candidates) {
        Ok(RouteDecision {
            instance,
            cost,
            considered,
        }) => {
            let id = ids
                .get(&instance)
                .cloned()
                .ok_or(InstanceRoutingError::Route(RoutingError::NoCandidates))?;
            Ok(InstanceRouteDecision {
                instance: id,
                cost,
                considered,
                excluded,
            })
        }
        Err(RoutingError::NoEligibleCandidate { considered }) => {
            Err(InstanceRoutingError::NoEligibleInstance {
                excluded,
                considered,
            })
        }
        Err(other) => Err(InstanceRoutingError::Route(other)),
    }
}
