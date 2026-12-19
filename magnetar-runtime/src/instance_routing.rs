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

use crate::model_instance::{ModelInstanceError, ModelInstanceId, ModelInstanceManager};
use crate::serving_routing::{
    CandidateCost, RouteCandidate, RouteDecision, RouteRequest, RoutingError, route,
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
