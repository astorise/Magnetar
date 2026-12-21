//! Expert placement, duplication and rebalancing for local multi-Device MoE
//! (`enforce-local-multigpu-and-expert-placement`, G06, tasks 3.1 and 3.3).
//!
//! Given per-Device memory budgets, per-expert bytes, caller-measured demand,
//! explicit pairwise link capacities, optional affinity pins and the current
//! placement with its generation, this module either returns the next
//! generation with a recorded cost, or a named rejection. Every entry point
//! takes the current placement by reference, so a rejection leaves it, and its
//! generation, untouched.
//!
//! Model:
//!
//! - A replicated expert's demand is split across its replicas in near-equal
//!   integer shares, the remainder going to the lowest Device ids. A Device's
//!   load is the sum of its shares.
//! - Bytes reach a new replica over a direct link from the lowest-id Device that
//!   holds the expert in the current placement and has a link to the
//!   destination. Link capacities are per-step budgets for this rebalance. A
//!   pair without a declared link is no path, never an implied one.
//! - Each token route is served by exactly one replica, chosen by rendezvous
//!   hashing over the replica set, so a route keeps its owner when a replica it
//!   does not use is removed.
//! - The balance objective is the maximum per-Device load. The search only
//!   takes a move that strictly lowers (maximum load, sum of squared loads), and
//!   the result is kept only when the maximum falls by at least the caller's
//!   minimum (anti-thrash).
//!
//! Nothing is invented: a missing budget, byte size, demand or link is a
//! refusal. The module performs no I/O, reads no clock and calls no Provider.

use crate::{DeviceBinding, multi_device_placement::MultiDevicePlacementGeneration};
use std::collections::{BTreeMap, BTreeSet};

/// One expert of one MoE layer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

/// Caller-supplied size and measured demand of one expert.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertSpec {
    /// Bytes one replica of the expert occupies on a Device. Must be non-zero.
    pub bytes: u64,
    /// Measured routed-token count for the window the caller balances over.
    pub demand: u64,
}

/// Why a placement input, proposal or rebalance was refused. A refusal never
/// changes the current placement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExpertPlacementRejection {
    /// A structural input is invalid (duplicate, zero size, self link, ...).
    InvalidInput(&'static str),
    /// A Device named by a budget, link, affinity or placement is not declared.
    UnknownDevice(DeviceBinding),
    /// An expert named by a placement has no declared size and demand.
    UnknownExpert(ExpertKey),
    /// An expert has no replica, so it is not on any Device.
    UncoveredExpert(ExpertKey),
    /// A replica is outside the expert's affinity Device set.
    AffinityViolated {
        expert: ExpertKey,
        device: DeviceBinding,
    },
    /// The replicas placed on a Device exceed its memory budget.
    MemoryBudgetExceeded {
        device: DeviceBinding,
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// The bytes that must cross a link in this rebalance exceed its capacity.
    LinkCapacityExceeded {
        from: DeviceBinding,
        to: DeviceBinding,
        required_bytes: u64,
        capacity_bytes: u64,
    },
    /// A new replica has no direct link from any Device that holds the expert.
    NoPath {
        expert: ExpertKey,
        to: DeviceBinding,
    },
    /// The maximum per-Device load does not fall by the required minimum.
    InsufficientImprovement {
        before_max_load: u64,
        after_max_load: u64,
        required: u64,
    },
    /// The next generation number does not fit.
    GenerationOverflow,
}

/// Per-Device memory budgets, expert sizes and demand, link capacities,
/// affinity pins and the anti-thrash minimum. Built only through the checked
/// constructors below.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertPlacementInputs {
    devices: BTreeMap<DeviceBinding, u64>,
    experts: BTreeMap<ExpertKey, ExpertSpec>,
    links: BTreeMap<(DeviceBinding, DeviceBinding), u64>,
    affinity: BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
    min_improvement: u64,
}

impl ExpertPlacementInputs {
    /// Empty inputs requiring the maximum per-Device load to fall by at least
    /// `min_improvement` (at least 1) for a rebalance to be accepted.
    pub fn new(min_improvement: u64) -> Result<Self, ExpertPlacementRejection> {
        if min_improvement == 0 {
            return Err(ExpertPlacementRejection::InvalidInput(
                "minimum improvement must be at least 1",
            ));
        }
        Ok(Self {
            devices: BTreeMap::new(),
            experts: BTreeMap::new(),
            links: BTreeMap::new(),
            affinity: BTreeMap::new(),
            min_improvement,
        })
    }

    /// Declares a Device with its memory budget in bytes.
    pub fn with_device(
        mut self,
        device: DeviceBinding,
        memory_budget_bytes: u64,
    ) -> Result<Self, ExpertPlacementRejection> {
        if self.devices.insert(device, memory_budget_bytes).is_some() {
            return Err(ExpertPlacementRejection::InvalidInput("duplicate device"));
        }
        Ok(self)
    }

    /// Declares an expert's size and measured demand.
    pub fn with_expert(
        mut self,
        key: ExpertKey,
        spec: ExpertSpec,
    ) -> Result<Self, ExpertPlacementRejection> {
        if spec.bytes == 0 {
            return Err(ExpertPlacementRejection::InvalidInput(
                "expert bytes must be non-zero",
            ));
        }
        if self.experts.insert(key, spec).is_some() {
            return Err(ExpertPlacementRejection::InvalidInput("duplicate expert"));
        }
        Ok(self)
    }

    /// Declares a direct link between two Devices, carrying `capacity_bytes`
    /// per rebalance step. The link is undirected. A pair without a declared
    /// link has no path.
    pub fn with_link(
        mut self,
        a: DeviceBinding,
        b: DeviceBinding,
        capacity_bytes: u64,
    ) -> Result<Self, ExpertPlacementRejection> {
        if a == b {
            return Err(ExpertPlacementRejection::InvalidInput(
                "link endpoints must differ",
            ));
        }
        if self
            .links
            .insert(pair_key(&a, &b), capacity_bytes)
            .is_some()
        {
            return Err(ExpertPlacementRejection::InvalidInput("duplicate link"));
        }
        Ok(self)
    }

    /// Pins an expert to a non-empty set of Devices. Its replicas stay inside
    /// that set.
    pub fn with_affinity(
        mut self,
        key: ExpertKey,
        devices: impl IntoIterator<Item = DeviceBinding>,
    ) -> Result<Self, ExpertPlacementRejection> {
        let set: BTreeSet<DeviceBinding> = devices.into_iter().collect();
        if set.is_empty() {
            return Err(ExpertPlacementRejection::InvalidInput(
                "affinity set must not be empty",
            ));
        }
        if self.affinity.insert(key, set).is_some() {
            return Err(ExpertPlacementRejection::InvalidInput("duplicate affinity"));
        }
        Ok(self)
    }

    /// Minimum strict reduction of the maximum per-Device load.
    pub const fn min_improvement(&self) -> u64 {
        self.min_improvement
    }

    fn validate_references(&self) -> Result<(), ExpertPlacementRejection> {
        for (key, set) in &self.affinity {
            if !self.experts.contains_key(key) {
                return Err(ExpertPlacementRejection::UnknownExpert(*key));
            }
            for device in set {
                if !self.devices.contains_key(device) {
                    return Err(ExpertPlacementRejection::UnknownDevice(device.clone()));
                }
            }
        }
        for (a, b) in self.links.keys() {
            for device in [a, b] {
                if !self.devices.contains_key(device) {
                    return Err(ExpertPlacementRejection::UnknownDevice(device.clone()));
                }
            }
        }
        Ok(())
    }
}

/// A placement generation: every expert's replica Devices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertPlacement {
    generation: MultiDevicePlacementGeneration,
    replicas: BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
}

impl ExpertPlacement {
    /// A placement at `generation` (non-zero). Every expert listed must have at
    /// least one replica.
    pub fn new(
        generation: MultiDevicePlacementGeneration,
        replicas: BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
    ) -> Result<Self, ExpertPlacementRejection> {
        if generation.value() == 0 {
            return Err(ExpertPlacementRejection::InvalidInput(
                "generation must be non-zero",
            ));
        }
        for (key, set) in &replicas {
            if set.is_empty() {
                return Err(ExpertPlacementRejection::UncoveredExpert(*key));
            }
        }
        Ok(Self {
            generation,
            replicas,
        })
    }

    pub const fn generation(&self) -> MultiDevicePlacementGeneration {
        self.generation
    }

    pub fn replicas(&self, key: ExpertKey) -> Option<&BTreeSet<DeviceBinding>> {
        self.replicas.get(&key)
    }

    pub const fn replica_map(&self) -> &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>> {
        &self.replicas
    }

    /// The single Device that serves token `route` for `key`: the replica with
    /// the highest rendezvous weight for that route, ties by Device id. Stable
    /// for a fixed replica set and unchanged by removing a replica that does
    /// not own the route. `None` when the expert is not placed.
    pub fn route_owner(&self, key: ExpertKey, route: u64) -> Option<&DeviceBinding> {
        let set = self.replicas.get(&key)?;
        set.iter().min_by(|a, b| {
            rendezvous_weight(key, route, b)
                .cmp(&rendezvous_weight(key, route, a))
                .then_with(|| a.cmp(b))
        })
    }
}

/// One expert copy moved over a link during a rebalance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertTransfer {
    pub expert: ExpertKey,
    pub from: DeviceBinding,
    pub to: DeviceBinding,
    pub bytes: u64,
}

/// What an accepted rebalance cost, recorded with the new generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertPlacementCost {
    /// Bytes copied to create replicas that did not exist before.
    pub bytes_moved: u64,
    /// Bytes held by replicas beyond the first of each expert, after the move.
    pub duplicated_bytes: u64,
    pub max_load_before: u64,
    pub max_load_after: u64,
    pub device_load_before: BTreeMap<DeviceBinding, u64>,
    pub device_load_after: BTreeMap<DeviceBinding, u64>,
    pub device_memory_after: BTreeMap<DeviceBinding, u64>,
    /// Bytes carried per link (keys ordered by Device id).
    pub link_usage: BTreeMap<(DeviceBinding, DeviceBinding), u64>,
    pub transfers: Vec<ExpertTransfer>,
}

/// An accepted rebalance: the next generation and its recorded cost.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RebalancePlan {
    pub placement: ExpertPlacement,
    pub cost: ExpertPlacementCost,
}

/// Validates a caller-proposed target placement against the current one.
///
/// Checks, in order: the proposal covers exactly the declared experts, every
/// replica is inside its affinity set and a declared Device, every Device's
/// memory budget holds, every new replica has a direct link from a current
/// holder, every link's bytes fit its capacity, and the maximum per-Device load
/// falls by at least the caller's minimum.
pub fn evaluate_proposal(
    inputs: &ExpertPlacementInputs,
    current: &ExpertPlacement,
    proposed: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
) -> Result<RebalancePlan, ExpertPlacementRejection> {
    inputs.validate_references()?;
    check_replicas(inputs, current.replica_map())?;
    check_replicas(inputs, proposed)?;
    let generation = next_generation(current)?;
    let (transfers, usage) = transfers_for(inputs, current.replica_map(), proposed)?;

    let loads_before = loads(inputs, current.replica_map())?;
    let loads_after = loads(inputs, proposed)?;
    let max_before = max_load(&loads_before);
    let max_after = max_load(&loads_after);
    let required = inputs.min_improvement;
    if max_after >= max_before || max_before - max_after < required {
        return Err(ExpertPlacementRejection::InsufficientImprovement {
            before_max_load: max_before,
            after_max_load: max_after,
            required,
        });
    }

    let duplicated_overflow =
        ExpertPlacementRejection::InvalidInput("placement duplicated byte cost overflow");
    let moved_overflow =
        ExpertPlacementRejection::InvalidInput("placement moved byte cost overflow");
    let mut duplicated_bytes = 0u64;
    for (key, set) in proposed {
        let extra = set.len().saturating_sub(1) as u64;
        let bytes = inputs.experts[key]
            .bytes
            .checked_mul(extra)
            .ok_or_else(|| duplicated_overflow.clone())?;
        duplicated_bytes = duplicated_bytes
            .checked_add(bytes)
            .ok_or_else(|| duplicated_overflow.clone())?;
    }
    let mut bytes_moved = 0u64;
    for transfer in &transfers {
        bytes_moved = bytes_moved
            .checked_add(transfer.bytes)
            .ok_or_else(|| moved_overflow.clone())?;
    }
    let placement = ExpertPlacement {
        generation,
        replicas: proposed.clone(),
    };
    Ok(RebalancePlan {
        placement,
        cost: ExpertPlacementCost {
            bytes_moved,
            duplicated_bytes,
            max_load_before: max_before,
            max_load_after: max_after,
            device_load_before: loads_before,
            device_load_after: loads_after,
            device_memory_after: memory_used(inputs, proposed)?,
            link_usage: usage,
            transfers,
        },
    })
}

/// Searches for a balanced placement from the current one.
///
/// Each step takes the single move (add a replica, or move a replica to
/// another Device) that gives the lowest (maximum load, sum of squared loads)
/// among moves that keep every budget and link, and that strictly improves on
/// the current state. The first such move in (expert, Device id) order wins a
/// tie. The final state is then checked by [`evaluate_proposal`], so the result
/// satisfies exactly the same gates as a caller-proposed target.
pub fn plan_rebalance(
    inputs: &ExpertPlacementInputs,
    current: &ExpertPlacement,
) -> Result<RebalancePlan, ExpertPlacementRejection> {
    inputs.validate_references()?;
    check_replicas(inputs, current.replica_map())?;

    let start = current.replica_map();
    let mut replicas = start.clone();
    let mut state_loads = loads(inputs, &replicas)?;
    let mut state_memory = memory_used(inputs, &replicas)?;
    let mut state_usage = BTreeMap::new();

    loop {
        let base = objective(&state_loads)?;
        let mut best: Option<((u64, u128), Candidate)> = None;
        for (key, set) in &replicas {
            let spec = inputs.experts[key];
            for add in inputs.devices.keys() {
                if set.contains(add) || !allowed(inputs, *key, add) {
                    continue;
                }
                let options = std::iter::once(None).chain(set.iter().map(Some));
                for remove in options {
                    let Some(candidate) = candidate_move(
                        inputs,
                        start,
                        &replicas,
                        &state_loads,
                        &state_memory,
                        &state_usage,
                        Move {
                            key: *key,
                            spec,
                            remove,
                            add,
                        },
                    ) else {
                        continue;
                    };
                    let value = objective(&candidate.loads)?;
                    if value < base
                        && best
                            .as_ref()
                            .is_none_or(|(incumbent, _)| value < *incumbent)
                    {
                        best = Some((value, candidate));
                    }
                }
            }
        }
        let Some((_, candidate)) = best else {
            break;
        };
        replicas.insert(candidate.key, candidate.set);
        state_loads = candidate.loads;
        state_memory = candidate.memory;
        for (pair, bytes) in candidate.usage {
            if bytes == 0 {
                state_usage.remove(&pair);
            } else {
                state_usage.insert(pair, bytes);
            }
        }
    }

    evaluate_proposal(inputs, current, &replicas)
}

struct Move<'a> {
    key: ExpertKey,
    spec: ExpertSpec,
    remove: Option<&'a DeviceBinding>,
    add: &'a DeviceBinding,
}

struct Candidate {
    key: ExpertKey,
    set: BTreeSet<DeviceBinding>,
    loads: BTreeMap<DeviceBinding, u64>,
    memory: BTreeMap<DeviceBinding, u64>,
    /// Post-move values of the link pairs this move touches.
    usage: Vec<((DeviceBinding, DeviceBinding), u64)>,
}

/// Applies one move to the search state and checks it against every budget.
/// `None` means the move is infeasible (budget, link, affinity or no path).
fn candidate_move(
    inputs: &ExpertPlacementInputs,
    start: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
    replicas: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
    state_loads: &BTreeMap<DeviceBinding, u64>,
    state_memory: &BTreeMap<DeviceBinding, u64>,
    state_usage: &BTreeMap<(DeviceBinding, DeviceBinding), u64>,
    step: Move<'_>,
) -> Option<Candidate> {
    let Move {
        key,
        spec,
        remove,
        add,
    } = step;
    let old_set = replicas.get(&key)?;
    let mut set = old_set.clone();
    if remove.is_some_and(|removed| !set.remove(removed)) {
        return None;
    }
    if !set.insert(add.clone()) {
        return None;
    }

    let mut memory = state_memory.clone();
    let added_memory = memory.get(add)?.checked_add(spec.bytes)?;
    if added_memory > *inputs.devices.get(add)? {
        return None;
    }
    memory.insert(add.clone(), added_memory);
    if let Some(removed) = remove {
        let slot = memory.get_mut(removed)?;
        *slot = slot.checked_sub(spec.bytes)?;
    }

    // Signed link deltas relative to the current placement: a replica that is
    // new relative to `start` costs its bytes on its link; removing one that is
    // new gives them back.
    let mut usage_delta: BTreeMap<(DeviceBinding, DeviceBinding), i128> = BTreeMap::new();
    let start_set = start.get(&key)?;
    let bytes = i128::from(spec.bytes);
    if let Some(removed) = remove.filter(|removed| !start_set.contains(*removed)) {
        let source = link_source(inputs, start_set, removed)?;
        *usage_delta.entry(pair_key(source, removed)).or_insert(0) -= bytes;
    }
    if !start_set.contains(add) {
        let source = link_source(inputs, start_set, add)?;
        *usage_delta.entry(pair_key(source, add)).or_insert(0) += bytes;
    }
    let mut usage = Vec::with_capacity(usage_delta.len());
    for (pair, delta) in usage_delta {
        let before = i128::from(state_usage.get(&pair).copied().unwrap_or(0));
        let after = u64::try_from(before + delta).ok()?;
        if after > *inputs.links.get(&pair)? {
            return None;
        }
        usage.push((pair, after));
    }

    let mut next_loads = state_loads.clone();
    add_shares(&mut next_loads, spec.demand, old_set, true)?;
    add_shares(&mut next_loads, spec.demand, &set, false)?;

    Some(Candidate {
        key,
        set,
        loads: next_loads,
        memory,
        usage,
    })
}

fn allowed(inputs: &ExpertPlacementInputs, key: ExpertKey, device: &DeviceBinding) -> bool {
    inputs
        .affinity
        .get(&key)
        .is_none_or(|set| set.contains(device))
}

/// Checks a full replica map (current or proposed) against declared experts,
/// Devices, affinity and memory budgets.
fn check_replicas(
    inputs: &ExpertPlacementInputs,
    replicas: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
) -> Result<(), ExpertPlacementRejection> {
    for (key, set) in replicas {
        if !inputs.experts.contains_key(key) {
            return Err(ExpertPlacementRejection::UnknownExpert(*key));
        }
        if set.is_empty() {
            return Err(ExpertPlacementRejection::UncoveredExpert(*key));
        }
        for device in set {
            if !inputs.devices.contains_key(device) {
                return Err(ExpertPlacementRejection::UnknownDevice(device.clone()));
            }
            if !allowed(inputs, *key, device) {
                return Err(ExpertPlacementRejection::AffinityViolated {
                    expert: *key,
                    device: device.clone(),
                });
            }
        }
    }
    for key in inputs.experts.keys() {
        if !replicas.contains_key(key) {
            return Err(ExpertPlacementRejection::UncoveredExpert(*key));
        }
    }
    let used = memory_used(inputs, replicas)?;
    for (device, budget) in &inputs.devices {
        let required = used.get(device).copied().unwrap_or(0);
        if required > *budget {
            return Err(ExpertPlacementRejection::MemoryBudgetExceeded {
                device: device.clone(),
                required_bytes: required,
                budget_bytes: *budget,
            });
        }
    }
    Ok(())
}

/// Bytes carried per link, keyed by the normalised Device pair.
type LinkUsage = BTreeMap<(DeviceBinding, DeviceBinding), u64>;

/// The transfers a target needs over its current placement, and the link usage.
type TransferPlan = (Vec<ExpertTransfer>, LinkUsage);

/// The transfers a target needs over its current placement, and the bytes each
/// link carries for them. Every new replica is sourced from the lowest-id
/// current holder with a direct link to its destination.
fn transfers_for(
    inputs: &ExpertPlacementInputs,
    current: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
    target: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
) -> Result<TransferPlan, ExpertPlacementRejection> {
    let mut transfers = Vec::new();
    let mut usage: LinkUsage = BTreeMap::new();
    for (key, set) in target {
        let bytes = inputs.experts[key].bytes;
        let holders = &current[key];
        for device in set {
            if holders.contains(device) {
                continue;
            }
            let source = link_source(inputs, holders, device).ok_or_else(|| {
                ExpertPlacementRejection::NoPath {
                    expert: *key,
                    to: device.clone(),
                }
            })?;
            let pair = pair_key(source, device);
            let slot = usage.entry(pair).or_insert(0);
            *slot = slot
                .checked_add(bytes)
                .ok_or(ExpertPlacementRejection::InvalidInput(
                    "link usage overflow",
                ))?;
            transfers.push(ExpertTransfer {
                expert: *key,
                from: source.clone(),
                to: device.clone(),
                bytes,
            });
        }
    }
    for (pair, required) in &usage {
        let capacity = inputs.links[pair];
        if *required > capacity {
            return Err(ExpertPlacementRejection::LinkCapacityExceeded {
                from: pair.0.clone(),
                to: pair.1.clone(),
                required_bytes: *required,
                capacity_bytes: capacity,
            });
        }
    }
    Ok((transfers, usage))
}

/// The lowest-id holder with a declared link to `to`.
fn link_source<'a>(
    inputs: &ExpertPlacementInputs,
    holders: &'a BTreeSet<DeviceBinding>,
    to: &DeviceBinding,
) -> Option<&'a DeviceBinding> {
    holders
        .iter()
        .find(|holder| inputs.links.contains_key(&pair_key(holder, to)))
}

fn pair_key(a: &DeviceBinding, b: &DeviceBinding) -> (DeviceBinding, DeviceBinding) {
    if a <= b {
        (a.clone(), b.clone())
    } else {
        (b.clone(), a.clone())
    }
}

/// Integer shares of `demand` across `replicas`, the remainder to the lowest ids.
fn add_shares(
    loads: &mut BTreeMap<DeviceBinding, u64>,
    demand: u64,
    replicas: &BTreeSet<DeviceBinding>,
    subtract: bool,
) -> Option<()> {
    let count = replicas.len() as u64;
    let base = demand / count;
    let remainder = demand % count;
    for (index, device) in replicas.iter().enumerate() {
        let share = base + u64::from((index as u64) < remainder);
        let slot = loads.get_mut(device)?;
        *slot = if subtract {
            slot.checked_sub(share)?
        } else {
            slot.checked_add(share)?
        };
    }
    Some(())
}

fn loads(
    inputs: &ExpertPlacementInputs,
    replicas: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
) -> Result<BTreeMap<DeviceBinding, u64>, ExpertPlacementRejection> {
    let mut result: BTreeMap<DeviceBinding, u64> =
        inputs.devices.keys().map(|d| (d.clone(), 0)).collect();
    for (key, set) in replicas {
        let spec = inputs.experts[key];
        add_shares(&mut result, spec.demand, set, false).ok_or(
            ExpertPlacementRejection::InvalidInput("device load overflow"),
        )?;
    }
    Ok(result)
}

fn memory_used(
    inputs: &ExpertPlacementInputs,
    replicas: &BTreeMap<ExpertKey, BTreeSet<DeviceBinding>>,
) -> Result<BTreeMap<DeviceBinding, u64>, ExpertPlacementRejection> {
    let mut result: BTreeMap<DeviceBinding, u64> =
        inputs.devices.keys().map(|d| (d.clone(), 0)).collect();
    for (key, set) in replicas {
        let bytes = inputs.experts[key].bytes;
        for device in set {
            let slot = result
                .get_mut(device)
                .ok_or_else(|| ExpertPlacementRejection::UnknownDevice(device.clone()))?;
            *slot = slot
                .checked_add(bytes)
                .ok_or(ExpertPlacementRejection::InvalidInput(
                    "memory usage overflow",
                ))?;
        }
    }
    Ok(result)
}

fn max_load(loads: &BTreeMap<DeviceBinding, u64>) -> u64 {
    loads.values().copied().max().unwrap_or(0)
}

fn objective(
    loads: &BTreeMap<DeviceBinding, u64>,
) -> Result<(u64, u128), ExpertPlacementRejection> {
    let mut squares = 0u128;
    for load in loads.values() {
        // A u64 squared always fits u128; only the running sum can overflow.
        let square = u128::from(*load) * u128::from(*load);
        squares = squares
            .checked_add(square)
            .ok_or(ExpertPlacementRejection::InvalidInput(
                "placement objective overflow",
            ))?;
    }
    Ok((max_load(loads), squares))
}

fn next_generation(
    current: &ExpertPlacement,
) -> Result<MultiDevicePlacementGeneration, ExpertPlacementRejection> {
    current
        .generation()
        .value()
        .checked_add(1)
        .map(MultiDevicePlacementGeneration::new)
        .ok_or(ExpertPlacementRejection::GenerationOverflow)
}

/// Deterministic weight of (expert, route, Device): FNV-1a over the identities,
/// then a 64-bit avalanche finaliser so that Devices with similar names do not
/// get correlated weights. Not a security primitive; it only has to be stable
/// and spread routes evenly.
fn rendezvous_weight(key: ExpertKey, route: u64, device: &DeviceBinding) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let bytes = key
        .layer
        .to_le_bytes()
        .into_iter()
        .chain(key.expert.to_le_bytes())
        .chain(route.to_le_bytes())
        .chain(device.id().as_str().bytes());
    let mut hash = OFFSET;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^ (hash >> 33)
}
