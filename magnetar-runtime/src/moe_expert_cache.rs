//! Deterministic residency policy for the experts of a mixture-of-experts
//! checkpoint (`execute-and-cache-moe-experts`, F05 tasks 3.1 and 3.3).
//!
//! The policy is a pure state machine over caller-declared expert sizes. It
//! performs no I/O, makes no Provider calls and reads no clock: a routing step
//! is the unit of time, and every transfer is a declared byte count. Costs are
//! caller-declared units ([`CostUnits`]); nothing here measures or invents a
//! latency.
//!
//! One call to [`ExpertCache::step`] is one routing step, applied atomically:
//!
//! 1. The routing and the prefetch list are validated completely (expert and
//!    layer ranges, per-layer expert slots) before any lookup, load or
//!    statistic changes. An invalid step is refused with a named error.
//! 2. Each distinct routed expert is a resident hit, a staged hit (a prefetch
//!    that was used), or a demand miss (a stall). A step whose demand misses
//!    exceed the per-step transfer bound, or cannot be admitted without
//!    displacing a protected expert, is refused and leaves the cache unchanged.
//! 3. Evictions and demand loads are committed; prefetches are then admitted in
//!    the given order while the per-step transfer bound and the staged-byte
//!    bound allow.
//!
//! Protection: an expert is never evicted while it is pinned (hot-layer pinning,
//! bounded by a pin byte budget), while it is in flight (routed by the current
//! step), or before its minimum hold window after load has elapsed
//! (hysteresis). A prefetch never displaces a resident expert: it may only
//! displace staged experts that are themselves evictable, so a speculative load
//! cannot push out an active one.
//!
//! [`run_trace`] replays a routing trace under one configuration. The top-k
//! prefetch it issues at each step is ranked from the steps before that step
//! only. [`baseline_config`] derives the LRU or LFU baseline of a configuration
//! on the same budget, bounds and hold window, with prefetch and pinning off,
//! so a campaign can compare policies on the same trace.
//!
//! Limits: transfers complete within the call, so "in flight" means "routed by
//! the current step". Demand misses beyond the per-step transfer bound are
//! refused rather than deferred; a caller that needs them must split the step or
//! use a qualified fallback. Expert sizes are declared, not measured.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// A `(layer, expert)` identity of one routed expert.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

impl ExpertKey {
    pub const fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }
}

/// The layers and experts per layer a checkpoint declares.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertShape {
    pub layers: u32,
    pub experts_per_layer: u32,
}

impl ExpertShape {
    fn expert_count(self) -> Option<u64> {
        u64::from(self.layers).checked_mul(u64::from(self.experts_per_layer))
    }

    fn index(self, key: ExpertKey) -> usize {
        (key.layer as usize) * (self.experts_per_layer as usize) + key.expert as usize
    }
}

/// The order in which unprotected experts are displaced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvictionPolicy {
    /// Least recently used first, ties by identity.
    Lru,
    /// Fewest uses since load first, ties by least recently used, then identity.
    Lfu,
}

/// The declared configuration of one expert cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertCacheConfig {
    pub shape: ExpertShape,
    /// The bytes of each expert, layer-major: index `layer * experts + expert`.
    pub expert_bytes: Vec<u64>,
    /// The total bytes resident and staged together.
    pub budget_bytes: u64,
    /// Layers whose experts are pinned when they fit the pin budget.
    pub pinned_layers: Vec<u32>,
    /// The bytes that pinned experts may hold together.
    pub pin_budget_bytes: u64,
    /// The bytes that prefetched, not yet used experts may hold together.
    pub max_staged_bytes: u64,
    /// Steps after a load during which the expert cannot be evicted.
    pub min_hold_steps: u64,
    /// The transfers (demand loads and prefetches) one step may issue.
    pub max_transfers_per_step: u32,
    /// The distinct experts one layer may activate in one step.
    pub expert_slots_per_layer: u32,
    /// How many experts the trace-driven prefetch requests each step.
    pub prefetch_top_k: u32,
    pub eviction: EvictionPolicy,
}

/// Caller-declared unit costs for the counted events. Nothing is timed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CostUnits {
    pub per_transfer: u64,
    pub per_stall: u64,
}

/// Why a configuration, a routing or a step is refused. Each refusal leaves the
/// cache unchanged.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExpertCacheError {
    /// The configuration cannot describe a usable cache; the reason is named.
    InvalidConfig(&'static str),
    /// A routed or prefetched layer is outside the declared shape.
    LayerOutOfRange { layer: u32, layers: u32 },
    /// A routed or prefetched expert is outside its layer's declared range.
    ExpertOutOfRange {
        layer: u32,
        expert: u32,
        experts_per_layer: u32,
    },
    /// A routing needs more distinct expert slots in one layer than admitted.
    OverCapacity {
        layer: u32,
        required: u32,
        capacity: u32,
    },
    /// The demand misses of a step exceed the per-step transfer bound.
    TransferBudgetExceeded {
        step: u64,
        required: u32,
        limit: u32,
    },
    /// The demand misses cannot be admitted without displacing a protected expert.
    NoRoom {
        step: u64,
        needed_bytes: u64,
        available_bytes: u64,
    },
    /// A count or byte total overflowed.
    Arithmetic,
}

impl fmt::Display for ExpertCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(formatter, "invalid expert cache: {reason}"),
            Self::LayerOutOfRange { layer, layers } => {
                write!(
                    formatter,
                    "layer {layer} is outside the {layers} declared layers"
                )
            }
            Self::ExpertOutOfRange {
                layer,
                expert,
                experts_per_layer,
            } => write!(
                formatter,
                "expert {expert} of layer {layer} is outside the {experts_per_layer} declared experts"
            ),
            Self::OverCapacity {
                layer,
                required,
                capacity,
            } => write!(
                formatter,
                "layer {layer} needs {required} expert slots, {capacity} are admitted"
            ),
            Self::TransferBudgetExceeded {
                step,
                required,
                limit,
            } => write!(
                formatter,
                "step {step} needs {required} demand transfers, at most {limit} per step"
            ),
            Self::NoRoom {
                step,
                needed_bytes,
                available_bytes,
            } => write!(
                formatter,
                "step {step} needs {needed_bytes} bytes, {available_bytes} are free or evictable"
            ),
            Self::Arithmetic => write!(formatter, "an expert cache count overflowed"),
        }
    }
}

impl std::error::Error for ExpertCacheError {}

/// Counted events over a run. Every count is a fact about the trace and the
/// policy; no field is a measured time.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub steps: u64,
    /// Distinct routed experts over all steps.
    pub accesses: u64,
    /// Routed experts found resident or staged.
    pub hits: u64,
    /// The subset of hits that a prefetch had staged.
    pub staged_hits: u64,
    /// Demand misses: each one is a stall the step waits for.
    pub stalls: u64,
    /// Every load, demand or prefetch.
    pub transfers: u64,
    pub bytes_transferred: u64,
    /// Prefetches that were admitted.
    pub prefetch_loads: u64,
    /// Prefetches that were not admitted.
    pub prefetch_refused: u64,
    /// Staged experts that a later step used.
    pub useful_prefetches: u64,
    /// Staged experts displaced before any use.
    pub misprefetches: u64,
    pub evictions: u64,
    /// The smallest age, in steps since load, at which an expert was evicted.
    pub min_eviction_age: Option<u64>,
    pub transfers_by_expert: BTreeMap<ExpertKey, u64>,
}

impl CacheStats {
    /// Hits per thousand accesses, rounded down; zero before any access.
    pub fn hit_permille(&self) -> u64 {
        if self.accesses == 0 {
            return 0;
        }
        self.hits.saturating_mul(1000) / self.accesses
    }

    /// The largest per-layer load imbalance: the most transfers one expert of a
    /// layer received, relative to a uniform spread over the layer's experts,
    /// in thousandths. 1000 is uniform; zero when nothing was transferred.
    pub fn load_imbalance_permille(&self, experts_per_layer: u32) -> u64 {
        let mut per_layer: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
        for (key, &count) in &self.transfers_by_expert {
            let slot = per_layer.entry(key.layer).or_insert((0, 0));
            slot.0 = slot.0.max(count);
            slot.1 = slot.1.saturating_add(count);
        }
        per_layer
            .values()
            .filter(|(_, total)| *total > 0)
            .map(|(largest, total)| {
                largest
                    .saturating_mul(u64::from(experts_per_layer))
                    .saturating_mul(1000)
                    / total
            })
            .max()
            .unwrap_or(0)
    }

    /// The declared-unit cost of the run: transfers and stalls, each at the
    /// caller's price.
    pub fn cost_units(&self, units: CostUnits) -> Result<u64, ExpertCacheError> {
        let transfers = self
            .transfers
            .checked_mul(units.per_transfer)
            .ok_or(ExpertCacheError::Arithmetic)?;
        let stalls = self
            .stalls
            .checked_mul(units.per_stall)
            .ok_or(ExpertCacheError::Arithmetic)?;
        transfers
            .checked_add(stalls)
            .ok_or(ExpertCacheError::Arithmetic)
    }
}

/// What one routing step did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepReport {
    pub step: u64,
    /// Distinct routed experts found resident or staged.
    pub hits: u32,
    /// The subset of hits that a prefetch had staged.
    pub staged_hits: u32,
    /// Demand misses of this step.
    pub stalls: u32,
    /// Demand loads plus admitted prefetches of this step.
    pub transfers: u32,
    pub prefetch_admitted: u32,
    pub prefetch_refused: u32,
    pub evicted: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Entry {
    bytes: u64,
    loaded_step: u64,
    last_used: u64,
    uses: u64,
    staged: bool,
    pinned: bool,
}

/// Validates a routing of one step against a shape and a per-layer slot
/// capacity. Returns its distinct experts in identity order.
///
/// Every key is range-checked before the capacity is counted, so an invalid
/// identity is reported as such even when the capacity is also exceeded.
pub fn validate_routing(
    shape: ExpertShape,
    slots_per_layer: u32,
    routing: &[ExpertKey],
) -> Result<BTreeSet<ExpertKey>, ExpertCacheError> {
    let mut distinct = BTreeSet::new();
    for &key in routing {
        check_key(shape, key)?;
        distinct.insert(key);
    }
    let mut per_layer: BTreeMap<u32, u32> = BTreeMap::new();
    for key in &distinct {
        let count = per_layer.entry(key.layer).or_insert(0);
        *count = count.checked_add(1).ok_or(ExpertCacheError::Arithmetic)?;
    }
    for (&layer, &required) in &per_layer {
        if required > slots_per_layer {
            return Err(ExpertCacheError::OverCapacity {
                layer,
                required,
                capacity: slots_per_layer,
            });
        }
    }
    Ok(distinct)
}

fn check_key(shape: ExpertShape, key: ExpertKey) -> Result<(), ExpertCacheError> {
    if key.layer >= shape.layers {
        return Err(ExpertCacheError::LayerOutOfRange {
            layer: key.layer,
            layers: shape.layers,
        });
    }
    if key.expert >= shape.experts_per_layer {
        return Err(ExpertCacheError::ExpertOutOfRange {
            layer: key.layer,
            expert: key.expert,
            experts_per_layer: shape.experts_per_layer,
        });
    }
    Ok(())
}

fn validate_config(config: &ExpertCacheConfig) -> Result<(), ExpertCacheError> {
    let shape = config.shape;
    if shape.layers == 0 || shape.experts_per_layer == 0 {
        return Err(ExpertCacheError::InvalidConfig(
            "the shape must declare at least one layer and one expert",
        ));
    }
    let count = shape.expert_count().ok_or(ExpertCacheError::Arithmetic)?;
    let declared =
        u64::try_from(config.expert_bytes.len()).map_err(|_| ExpertCacheError::Arithmetic)?;
    if declared != count {
        return Err(ExpertCacheError::InvalidConfig(
            "expert_bytes must declare one size per expert",
        ));
    }
    if config.budget_bytes == 0 {
        return Err(ExpertCacheError::InvalidConfig(
            "the budget must be positive",
        ));
    }
    for &bytes in &config.expert_bytes {
        if bytes == 0 {
            return Err(ExpertCacheError::InvalidConfig(
                "every expert must have a positive size",
            ));
        }
        if bytes > config.budget_bytes {
            return Err(ExpertCacheError::InvalidConfig(
                "an expert larger than the budget can never be admitted",
            ));
        }
    }
    if config.pin_budget_bytes > config.budget_bytes {
        return Err(ExpertCacheError::InvalidConfig(
            "the pin budget exceeds the cache budget",
        ));
    }
    if config.max_staged_bytes > config.budget_bytes {
        return Err(ExpertCacheError::InvalidConfig(
            "the staged-byte bound exceeds the cache budget",
        ));
    }
    if config.max_transfers_per_step == 0 {
        return Err(ExpertCacheError::InvalidConfig(
            "a zero transfer bound never moves anything",
        ));
    }
    if config.expert_slots_per_layer == 0 || config.expert_slots_per_layer > shape.experts_per_layer
    {
        return Err(ExpertCacheError::InvalidConfig(
            "expert slots per layer must be between one and the experts per layer",
        ));
    }
    let mut pinned = BTreeSet::new();
    for &layer in &config.pinned_layers {
        if layer >= shape.layers {
            return Err(ExpertCacheError::InvalidConfig(
                "a pinned layer is outside the shape",
            ));
        }
        if !pinned.insert(layer) {
            return Err(ExpertCacheError::InvalidConfig(
                "a pinned layer is listed twice",
            ));
        }
    }
    Ok(())
}

/// The state of one expert cache. Clone it to snapshot; two caches compare
/// equal exactly when their configuration, residency and statistics do.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertCache {
    config: ExpertCacheConfig,
    pinned_layer: Vec<bool>,
    entries: BTreeMap<ExpertKey, Entry>,
    /// The index of the next step to run.
    step: u64,
    used_bytes: u64,
    staged_bytes: u64,
    pinned_bytes: u64,
    stats: CacheStats,
}

impl ExpertCache {
    /// Builds an empty cache from a configuration that passes its checks.
    pub fn new(config: ExpertCacheConfig) -> Result<Self, ExpertCacheError> {
        validate_config(&config)?;
        let mut pinned_layer = vec![false; config.shape.layers as usize];
        for &layer in &config.pinned_layers {
            pinned_layer[layer as usize] = true;
        }
        Ok(Self {
            config,
            pinned_layer,
            entries: BTreeMap::new(),
            step: 0,
            used_bytes: 0,
            staged_bytes: 0,
            pinned_bytes: 0,
            stats: CacheStats::default(),
        })
    }

    pub fn config(&self) -> &ExpertCacheConfig {
        &self.config
    }

    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    /// The index of the next step.
    pub fn next_step(&self) -> u64 {
        self.step
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn staged_bytes(&self) -> u64 {
        self.staged_bytes
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Whether `key` is resident (`Some(false)`) or staged (`Some(true)`).
    pub fn is_staged(&self, key: ExpertKey) -> Option<bool> {
        self.entries.get(&key).map(|entry| entry.staged)
    }

    fn size(&self, key: ExpertKey) -> Result<u64, ExpertCacheError> {
        self.config
            .expert_bytes
            .get(self.config.shape.index(key))
            .copied()
            .ok_or(ExpertCacheError::ExpertOutOfRange {
                layer: key.layer,
                expert: key.expert,
                experts_per_layer: self.config.shape.experts_per_layer,
            })
    }

    /// Runs one routing step and admits the prefetches that fit the bounds.
    ///
    /// Returns an error, with the cache unchanged, when the routing or the
    /// prefetch list is invalid, when the demand misses exceed the per-step
    /// transfer bound, or when they cannot be admitted.
    pub fn step(
        &mut self,
        routing: &[ExpertKey],
        prefetch: &[ExpertKey],
    ) -> Result<StepReport, ExpertCacheError> {
        // Transactional: any error, including a counter overflow raised after
        // the commit began, restores the state the step started from.
        let snapshot = self.clone();
        let outcome = self.run_step(routing, prefetch);
        if outcome.is_err() {
            *self = snapshot;
        }
        outcome
    }

    fn run_step(
        &mut self,
        routing: &[ExpertKey],
        prefetch: &[ExpertKey],
    ) -> Result<StepReport, ExpertCacheError> {
        let now = self.step;
        let routed = validate_routing(
            self.config.shape,
            self.config.expert_slots_per_layer,
            routing,
        )?;
        for &key in prefetch {
            check_key(self.config.shape, key)?;
        }

        let mut misses = Vec::new();
        let mut hits = 0usize;
        let mut staged_hits = 0usize;
        for key in &routed {
            match self.entries.get(key) {
                Some(entry) => {
                    hits += 1;
                    if entry.staged {
                        staged_hits += 1;
                    }
                }
                None => misses.push(*key),
            }
        }
        let demand = to_u32(misses.len())?;
        let limit = self.config.max_transfers_per_step;
        if demand > limit {
            return Err(ExpertCacheError::TransferBudgetExceeded {
                step: now,
                required: demand,
                limit,
            });
        }

        let mut needed = 0u64;
        for &key in &misses {
            needed = needed
                .checked_add(self.size(key)?)
                .ok_or(ExpertCacheError::Arithmetic)?;
        }
        let free = self.free_bytes()?;
        let evictable = self.victims(now, &routed, false);
        let mut evictable_bytes = 0u64;
        for key in &evictable {
            evictable_bytes = evictable_bytes
                .checked_add(self.entries[key].bytes)
                .ok_or(ExpertCacheError::Arithmetic)?;
        }
        let available = free
            .checked_add(evictable_bytes)
            .ok_or(ExpertCacheError::Arithmetic)?;
        if needed > available {
            return Err(ExpertCacheError::NoRoom {
                step: now,
                needed_bytes: needed,
                available_bytes: available,
            });
        }

        // Commit: demand evictions, then hits, demand loads and prefetches.
        let mut evicted = 0u32;
        let mut deficit = needed.saturating_sub(free);
        for key in evictable {
            if deficit == 0 {
                break;
            }
            deficit = deficit.saturating_sub(self.evict(key, now));
            evicted += 1;
        }
        for key in &routed {
            self.touch(*key, now)?;
        }
        for &key in &misses {
            let bytes = self.size(key)?;
            let pinned = self.should_pin(key, bytes);
            self.insert(key, bytes, now, false, pinned)?;
            self.count_transfer(key, bytes)?;
        }
        let mut transfers = demand;
        let mut admitted = 0u32;
        let mut refused = 0u32;
        let mut considered = BTreeSet::new();
        for &key in prefetch {
            if routed.contains(&key) || self.entries.contains_key(&key) || !considered.insert(key) {
                continue;
            }
            if transfers >= limit {
                refused += 1;
                continue;
            }
            let bytes = self.size(key)?;
            match self.plan_prefetch_room(bytes, now, &routed)? {
                None => refused += 1,
                Some(victims) => {
                    for victim in victims {
                        evicted += 1;
                        self.evict(victim, now);
                    }
                    self.insert(key, bytes, now, true, false)?;
                    self.count_transfer(key, bytes)?;
                    transfers += 1;
                    admitted += 1;
                    self.stats.prefetch_loads += 1;
                }
            }
        }

        self.stats.steps += 1;
        self.stats.accesses = add(self.stats.accesses, routed.len() as u64)?;
        self.stats.hits = add(self.stats.hits, hits as u64)?;
        self.stats.staged_hits = add(self.stats.staged_hits, staged_hits as u64)?;
        self.stats.stalls = add(self.stats.stalls, u64::from(demand))?;
        self.stats.prefetch_refused = add(self.stats.prefetch_refused, u64::from(refused))?;
        self.step = add(now, 1)?;
        Ok(StepReport {
            step: now,
            hits: to_u32(hits)?,
            staged_hits: to_u32(staged_hits)?,
            stalls: demand,
            transfers,
            prefetch_admitted: admitted,
            prefetch_refused: refused,
            evicted,
        })
    }

    fn free_bytes(&self) -> Result<u64, ExpertCacheError> {
        self.config
            .budget_bytes
            .checked_sub(self.used_bytes)
            .ok_or(ExpertCacheError::Arithmetic)
    }

    /// Unprotected residents in displacement order. Pinned experts, experts
    /// routed by the current step, experts loaded during the current step and
    /// experts inside their hold window are never listed; `staged_only` restricts the list to prefetched experts.
    fn victims(&self, now: u64, routed: &BTreeSet<ExpertKey>, staged_only: bool) -> Vec<ExpertKey> {
        let hold = self.config.min_hold_steps;
        let mut candidates: Vec<(ExpertKey, Entry)> = self
            .entries
            .iter()
            .filter(|(key, entry)| {
                !entry.pinned
                    && !routed.contains(key)
                    && entry.loaded_step != now
                    && now.saturating_sub(entry.loaded_step) >= hold
                    && (!staged_only || entry.staged)
            })
            .map(|(key, entry)| (*key, *entry))
            .collect();
        match self.config.eviction {
            EvictionPolicy::Lru => {
                candidates.sort_by_key(|(key, entry)| (entry.last_used, *key));
            }
            EvictionPolicy::Lfu => {
                candidates.sort_by_key(|(key, entry)| (entry.uses, entry.last_used, *key));
            }
        }
        candidates.into_iter().map(|(key, _)| key).collect()
    }

    /// The staged experts a prefetch must displace to fit both the budget and
    /// the staged-byte bound, or `None` when they cannot be displaced.
    fn plan_prefetch_room(
        &self,
        bytes: u64,
        now: u64,
        routed: &BTreeSet<ExpertKey>,
    ) -> Result<Option<Vec<ExpertKey>>, ExpertCacheError> {
        let mut free = self.free_bytes()?;
        let mut staged = self.staged_bytes;
        let mut victims = Vec::new();
        let mut candidates = self.victims(now, routed, true).into_iter();
        while free < bytes || staged.saturating_add(bytes) > self.config.max_staged_bytes {
            let Some(victim) = candidates.next() else {
                return Ok(None);
            };
            let freed = self.entries[&victim].bytes;
            free = add(free, freed)?;
            staged = staged.saturating_sub(freed);
            victims.push(victim);
        }
        Ok(Some(victims))
    }

    /// Removes an unprotected expert and returns its bytes.
    fn evict(&mut self, key: ExpertKey, now: u64) -> u64 {
        let Some(entry) = self.entries.remove(&key) else {
            return 0;
        };
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        if entry.staged {
            self.staged_bytes = self.staged_bytes.saturating_sub(entry.bytes);
            self.stats.misprefetches += 1;
        }
        self.stats.evictions += 1;
        let age = now.saturating_sub(entry.loaded_step);
        self.stats.min_eviction_age = Some(match self.stats.min_eviction_age {
            Some(smallest) => smallest.min(age),
            None => age,
        });
        entry.bytes
    }

    /// Records a hit: a staged expert becomes resident and counts as useful.
    fn touch(&mut self, key: ExpertKey, now: u64) -> Result<(), ExpertCacheError> {
        let Some(entry) = self.entries.get(&key).copied() else {
            return Ok(());
        };
        let mut updated = Entry {
            last_used: now,
            uses: add(entry.uses, 1)?,
            ..entry
        };
        if entry.staged {
            updated.staged = false;
            self.staged_bytes = self.staged_bytes.saturating_sub(entry.bytes);
            self.stats.useful_prefetches += 1;
            if self.should_pin(key, entry.bytes) {
                updated.pinned = true;
                self.pinned_bytes = add(self.pinned_bytes, entry.bytes)?;
            }
        }
        self.entries.insert(key, updated);
        Ok(())
    }

    fn should_pin(&self, key: ExpertKey, bytes: u64) -> bool {
        self.pinned_layer[key.layer as usize]
            && self
                .pinned_bytes
                .checked_add(bytes)
                .is_some_and(|total| total <= self.config.pin_budget_bytes)
    }

    fn insert(
        &mut self,
        key: ExpertKey,
        bytes: u64,
        now: u64,
        staged: bool,
        pinned: bool,
    ) -> Result<(), ExpertCacheError> {
        self.used_bytes = add(self.used_bytes, bytes)?;
        if staged {
            self.staged_bytes = add(self.staged_bytes, bytes)?;
        }
        if pinned {
            self.pinned_bytes = add(self.pinned_bytes, bytes)?;
        }
        self.entries.insert(
            key,
            Entry {
                bytes,
                loaded_step: now,
                last_used: now,
                uses: u64::from(!staged),
                staged,
                pinned,
            },
        );
        Ok(())
    }

    fn count_transfer(&mut self, key: ExpertKey, bytes: u64) -> Result<(), ExpertCacheError> {
        self.stats.transfers = add(self.stats.transfers, 1)?;
        self.stats.bytes_transferred = add(self.stats.bytes_transferred, bytes)?;
        let count = self.stats.transfers_by_expert.entry(key).or_insert(0);
        *count = add(*count, 1)?;
        Ok(())
    }
}

fn add(left: u64, right: u64) -> Result<u64, ExpertCacheError> {
    left.checked_add(right).ok_or(ExpertCacheError::Arithmetic)
}

fn to_u32(value: usize) -> Result<u32, ExpertCacheError> {
    u32::try_from(value).map_err(|_| ExpertCacheError::Arithmetic)
}

/// A routing trace whose every step passed [`validate_routing`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidatedTrace {
    shape: ExpertShape,
    steps: Vec<BTreeSet<ExpertKey>>,
}

impl ValidatedTrace {
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The `count` experts routed most often in steps `0..index`, most routed
    /// first, ties by identity. Steps from `index` on are never consulted.
    pub fn top_k_before(&self, index: usize, count: u32) -> Vec<ExpertKey> {
        let mut counts: BTreeMap<ExpertKey, u64> = BTreeMap::new();
        for step in self.steps.iter().take(index) {
            count_routed(&mut counts, step);
        }
        rank_top_k(&counts, count)
    }

    pub fn shape(&self) -> ExpertShape {
        self.shape
    }
}

/// Adds one routed step to causal routing counts.
fn count_routed(counts: &mut BTreeMap<ExpertKey, u64>, step: &BTreeSet<ExpertKey>) {
    for &key in step {
        *counts.entry(key).or_insert(0) += 1;
    }
}

/// The `count` most routed experts, most routed first, ties by identity.
fn rank_top_k(counts: &BTreeMap<ExpertKey, u64>, count: u32) -> Vec<ExpertKey> {
    if count == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(ExpertKey, u64)> = counts.iter().map(|(key, n)| (*key, *n)).collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    ranked
        .into_iter()
        .take(count as usize)
        .map(|(key, _)| key)
        .collect()
}

/// Validates every step of a trace under the configuration's shape and slots.
/// The first invalid step refuses the whole trace; nothing is replayed.
pub fn validate_trace(
    config: &ExpertCacheConfig,
    trace: &[Vec<ExpertKey>],
) -> Result<ValidatedTrace, ExpertCacheError> {
    let steps = trace
        .iter()
        .map(|routing| validate_routing(config.shape, config.expert_slots_per_layer, routing))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ValidatedTrace {
        shape: config.shape,
        steps,
    })
}

/// Replays a trace under one configuration and returns its counted events.
///
/// The trace is validated in full first. At each step the policy prefetches
/// the `prefetch_top_k` experts ranked from the steps before it; a step the
/// cache refuses ends the run with that error.
pub fn run_trace(
    config: &ExpertCacheConfig,
    trace: &[Vec<ExpertKey>],
) -> Result<CacheStats, ExpertCacheError> {
    let validated = validate_trace(config, trace)?;
    let mut cache = ExpertCache::new(config.clone())?;
    // Causal counts grow by one step at a time, so a replay stays linear in
    // the trace instead of recounting the whole prefix at every step.
    let mut counts: BTreeMap<ExpertKey, u64> = BTreeMap::new();
    for routed in &validated.steps {
        let prefetch = rank_top_k(&counts, config.prefetch_top_k);
        let routing: Vec<ExpertKey> = routed.iter().copied().collect();
        cache.step(&routing, &prefetch)?;
        count_routed(&mut counts, routed);
    }
    Ok(cache.stats().clone())
}

/// The baseline of `config` for a comparison: the same shape, budget, staged
/// and pin bounds, transfer bound, slots and hold window, with `eviction`, and
/// with prefetch and hot-layer pinning switched off.
pub fn baseline_config(config: &ExpertCacheConfig, eviction: EvictionPolicy) -> ExpertCacheConfig {
    ExpertCacheConfig {
        pinned_layers: Vec::new(),
        pin_budget_bytes: 0,
        prefetch_top_k: 0,
        eviction,
        ..config.clone()
    }
}
