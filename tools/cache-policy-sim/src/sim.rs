//! Replay of a redacted access trace under one cache policy and budget.
//!
//! Every policy admits a demand miss into the cache, evicting residents
//! until the item fits, unless the item is larger than the whole budget
//! (then it is bypassed). The offline optimum decides with the future: it
//! evicts the resident whose next use is furthest away, and bypasses an
//! incoming item whose next use is later than that resident's. For items of
//! one size that is the miss-minimal choice; with mixed sizes it is a
//! heuristic and is reported as such ([`SimReport::uniform_sizes`]).
//!
//! Prefetch is modelled as an idealized lookahead: with a window of `L`
//! accesses, each upcoming item not yet resident is loaded into free space
//! (never by evicting), counted as moved bytes, and a later demand hit on it
//! costs no stall. It needs the complete future, so it is refused on a trace
//! that does not declare one. A prefetched item that is evicted or never
//! used is counted as wasted.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::trace::{OracleStatus, RedactedTrace, UnavailableReason};

/// Next-use marker for an item never accessed again.
const NEVER: usize = usize::MAX;

/// Share of the budget the SLRU protected segment may hold.
const SLRU_PROTECTED_PERCENT: u64 = 80;

/// A cache replacement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    /// Least recently used.
    Lru,
    /// Least frequently used among residents; ties go to the least recent.
    Lfu,
    /// Segmented LRU: a re-referenced item is promoted to a protected
    /// segment of 80% of the budget; the protected segment's LRU item is
    /// demoted when it overflows.
    Slru,
    /// GreedyDual-Size-Frequency: priority = floor + frequency x miss stall /
    /// size, the evicted priority becomes the floor. Weighs what a miss would
    /// cost against the space an item occupies.
    WeightedCost,
    /// Belady's furthest-next-use rule with bypass. An oracle bound only.
    OfflineOptimum,
}

impl Policy {
    /// Every policy, in report order.
    pub const ALL: [Policy; 5] = [
        Policy::Lru,
        Policy::Lfu,
        Policy::Slru,
        Policy::WeightedCost,
        Policy::OfflineOptimum,
    ];

    /// The policy's name on the command line and in reports.
    pub fn name(self) -> &'static str {
        match self {
            Policy::Lru => "lru",
            Policy::Lfu => "lfu",
            Policy::Slru => "slru",
            Policy::WeightedCost => "weighted_cost",
            Policy::OfflineOptimum => "offline_optimum",
        }
    }
}

impl FromStr for Policy {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.replace('-', "_").as_str() {
            "lru" => Ok(Policy::Lru),
            "lfu" => Ok(Policy::Lfu),
            "slru" => Ok(Policy::Slru),
            "weighted_cost" => Ok(Policy::WeightedCost),
            "offline_optimum" | "oracle" => Ok(Policy::OfflineOptimum),
            other => Err(format!("unknown cache policy `{other}`")),
        }
    }
}

/// The stall a demand miss costs: a fixed latency plus a per-byte transfer
/// time. Both are inputs of the analysis, not measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostModel {
    pub fixed_stall_micros: u64,
    pub nanos_per_byte: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            fixed_stall_micros: 50,
            nanos_per_byte: 1,
        }
    }
}

impl CostModel {
    /// Stall of one demand miss of `bytes`, in microseconds, rounded down.
    pub fn miss_stall_micros(&self, bytes: u64) -> u64 {
        let variable = u128::from(bytes) * u128::from(self.nanos_per_byte) / 1000;
        u64::try_from(u128::from(self.fixed_stall_micros) + variable).unwrap_or(u64::MAX)
    }
}

/// One simulation's budget, prefetch window and cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimConfig {
    pub budget_bytes: u64,
    /// Lookahead window in accesses; `0` disables prefetch.
    pub prefetch_lookahead: usize,
    pub cost: CostModel,
}

/// Why a simulation was refused. Every variant names a condition, not the
/// trace's content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "error", rename_all = "snake_case")]
pub enum SimError {
    /// The offline optimum was requested on a trace whose oracle is
    /// unavailable.
    OracleUnavailable { reasons: Vec<UnavailableReason> },
    /// Prefetch was requested on a trace without complete future accesses.
    PrefetchNeedsCompleteFuture,
    /// The trace is internally inconsistent (for example, an edited file).
    InvalidTrace { reason: String },
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::OracleUnavailable { reasons } => {
                write!(f, "offline oracle unavailable: {reasons:?}")
            }
            SimError::PrefetchNeedsCompleteFuture => {
                write!(f, "prefetch needs a trace with complete future access")
            }
            SimError::InvalidTrace { reason } => write!(f, "invalid trace: {reason}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Counters of one simulation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimReport {
    pub policy: Policy,
    pub budget_bytes: u64,
    pub prefetch_lookahead: usize,
    /// Whether every item has the same size. Only then is the offline
    /// optimum exact.
    pub uniform_sizes: bool,
    pub accesses: u64,
    /// Demand accesses served from the cache, including prefetched items.
    pub hits: u64,
    /// Demand accesses that were not resident and stalled.
    pub misses: u64,
    /// Demand misses that were not admitted (larger than the budget, or
    /// judged less useful than the victim by the oracle).
    pub bypassed: u64,
    pub prefetched: u64,
    /// Hits on items that prefetch had loaded.
    pub prefetch_hits: u64,
    /// Prefetched items evicted or left unused.
    pub prefetch_wasted: u64,
    pub demand_bytes: u64,
    pub prefetched_bytes: u64,
    /// Demand bytes plus prefetched bytes.
    pub bytes_moved: u64,
    /// Sum of the cost model's stall over demand misses.
    pub stall_micros: u64,
}

impl SimReport {
    /// Fraction of demand accesses served from the cache.
    pub fn hit_rate(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            self.hits as f64 / self.accesses as f64
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    size: u64,
    freq: u64,
    last_use: u64,
    next_use: usize,
    prefetched: bool,
    protected: bool,
    priority: f64,
}

type Key = ((u64, u64), usize);

struct Cache {
    policy: Policy,
    cost: CostModel,
    budget: u64,
    used: u64,
    protected_budget: u64,
    protected_used: u64,
    clock: u64,
    floor: f64,
    entries: HashMap<usize, Entry>,
    /// Eviction order of everything resident, except SLRU's protected items.
    order: BTreeSet<Key>,
    /// SLRU's protected segment, least recent first.
    protected: BTreeSet<Key>,
}

impl Cache {
    fn new(config: &SimConfig, policy: Policy) -> Self {
        Self {
            policy,
            cost: config.cost,
            budget: config.budget_bytes,
            used: 0,
            protected_budget: config.budget_bytes * SLRU_PROTECTED_PERCENT / 100,
            protected_used: 0,
            clock: 0,
            floor: 0.0,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            protected: BTreeSet::new(),
        }
    }

    fn contains(&self, item: usize) -> bool {
        self.entries.contains_key(&item)
    }

    fn free(&self) -> u64 {
        self.budget.saturating_sub(self.used)
    }

    fn priority_for(&self, freq: u64, size: u64) -> f64 {
        self.floor + freq as f64 * self.cost.miss_stall_micros(size) as f64 / size as f64
    }

    /// The eviction key of an entry: smaller keys are evicted first.
    fn key_of(&self, entry: &Entry) -> (u64, u64) {
        match self.policy {
            Policy::Lru | Policy::Slru => (entry.last_use, 0),
            Policy::Lfu => (entry.freq, entry.last_use),
            Policy::WeightedCost => (entry.priority.to_bits(), 0),
            Policy::OfflineOptimum => {
                let next = u64::try_from(entry.next_use).unwrap_or(u64::MAX);
                (u64::MAX - next, 0)
            }
        }
    }

    fn detach(&mut self, item: usize, entry: &Entry) {
        let key = (self.key_of(entry), item);
        if entry.protected {
            self.protected.remove(&key);
        } else {
            self.order.remove(&key);
        }
    }

    fn attach(&mut self, item: usize, entry: &Entry) {
        let key = (self.key_of(entry), item);
        if entry.protected {
            self.protected.insert(key);
        } else {
            self.order.insert(key);
        }
    }

    fn insert(&mut self, item: usize, size: u64, next_use: usize, prefetched: bool) {
        let entry = Entry {
            size,
            freq: 1,
            last_use: self.clock,
            next_use,
            prefetched,
            protected: false,
            priority: self.priority_for(1, size),
        };
        self.attach(item, &entry);
        self.used += size;
        self.entries.insert(item, entry);
    }

    /// Serves a demand hit on a resident item.
    fn hit(&mut self, item: usize, next_use: usize) {
        let Some(mut entry) = self.entries.get(&item).copied() else {
            return;
        };
        self.detach(item, &entry);
        entry.freq += 1;
        entry.last_use = self.clock;
        entry.next_use = next_use;
        entry.priority = self.priority_for(entry.freq, entry.size);
        if self.policy == Policy::Slru && !entry.protected && entry.size <= self.protected_budget {
            entry.protected = true;
            self.protected_used += entry.size;
        }
        self.attach(item, &entry);
        self.entries.insert(item, entry);
        if self.policy == Policy::Slru {
            self.demote_protected_overflow();
        }
    }

    fn demote_protected_overflow(&mut self) {
        while self.protected_used > self.protected_budget {
            let Some(&(key, item)) = self.protected.first() else {
                break;
            };
            self.protected.remove(&(key, item));
            let Some(entry) = self.entries.get_mut(&item) else {
                break;
            };
            entry.protected = false;
            self.protected_used -= entry.size;
            let entry = *entry;
            let key = self.key_of(&entry);
            self.order.insert((key, item));
        }
    }

    /// Clears a resident's prefetched mark, returning whether it had one.
    fn clear_prefetched(&mut self, item: usize) -> bool {
        match self.entries.get_mut(&item) {
            Some(entry) if entry.prefetched => {
                entry.prefetched = false;
                true
            }
            _ => false,
        }
    }

    /// Whether the offline optimum should bypass an incoming miss: it is
    /// needed later than the resident the cache would evict first.
    fn oracle_bypasses(&self, next_use: usize) -> bool {
        match self.order.first() {
            Some(&(_, victim)) => self
                .entries
                .get(&victim)
                .is_some_and(|entry| next_use >= entry.next_use),
            None => false,
        }
    }

    /// Evicts one resident. Returns `Some(true)` when the evicted item was a
    /// prefetch that was never used, `Some(false)` otherwise, `None` when
    /// nothing is resident.
    fn evict(&mut self) -> Option<bool> {
        let found = match self.order.first().copied() {
            Some(found) => {
                self.order.remove(&found);
                found
            }
            None => {
                let found = self.protected.first().copied()?;
                self.protected.remove(&found);
                found
            }
        };
        let (_, item) = found;
        let entry = self.entries.remove(&item)?;
        self.used -= entry.size;
        if entry.protected {
            self.protected_used -= entry.size;
        }
        if self.policy == Policy::WeightedCost {
            self.floor = entry.priority;
        }
        Some(entry.prefetched)
    }

    fn unused_prefetches(&self) -> u64 {
        self.entries
            .values()
            .filter(|entry| entry.prefetched)
            .count() as u64
    }
}

fn next_use_indices(trace: &RedactedTrace) -> Vec<usize> {
    let mut next = vec![NEVER; trace.accesses.len()];
    let mut upcoming = vec![NEVER; trace.items as usize];
    for (index, access) in trace.accesses.iter().enumerate().rev() {
        let item = access.item as usize;
        next[index] = upcoming[item];
        upcoming[item] = index;
    }
    next
}

fn validate(trace: &RedactedTrace) -> Result<(), SimError> {
    let items = trace.items as usize;
    let mut sizes: Vec<Option<u64>> = vec![None; items];
    for access in &trace.accesses {
        let item = access.item as usize;
        if item >= items {
            return Err(SimError::InvalidTrace {
                reason: "item index out of range".into(),
            });
        }
        if access.bytes == 0 {
            return Err(SimError::InvalidTrace {
                reason: "access with zero bytes".into(),
            });
        }
        match sizes[item] {
            None => sizes[item] = Some(access.bytes),
            Some(size) if size != access.bytes => {
                return Err(SimError::InvalidTrace {
                    reason: "item size disagrees with an earlier access".into(),
                });
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Replays `trace` under `policy` with the budget, prefetch and cost of
/// `config`.
pub fn simulate(
    trace: &RedactedTrace,
    policy: Policy,
    config: &SimConfig,
) -> Result<SimReport, SimError> {
    if policy == Policy::OfflineOptimum
        && let OracleStatus::Unavailable { reasons } = &trace.oracle
    {
        return Err(SimError::OracleUnavailable {
            reasons: reasons.clone(),
        });
    }
    if config.prefetch_lookahead > 0 && !trace.future_complete {
        return Err(SimError::PrefetchNeedsCompleteFuture);
    }
    validate(trace)?;

    let next_use = next_use_indices(trace);
    let mut cache = Cache::new(config, policy);
    let mut report = SimReport {
        policy,
        budget_bytes: config.budget_bytes,
        prefetch_lookahead: config.prefetch_lookahead,
        uniform_sizes: trace.uniform_sizes(),
        accesses: trace.accesses.len() as u64,
        hits: 0,
        misses: 0,
        bypassed: 0,
        prefetched: 0,
        prefetch_hits: 0,
        prefetch_wasted: 0,
        demand_bytes: 0,
        prefetched_bytes: 0,
        bytes_moved: 0,
        stall_micros: 0,
    };

    let accesses = &trace.accesses;
    for (index, access) in accesses.iter().enumerate() {
        cache.clock += 1;
        let item = access.item as usize;
        let size = access.bytes;
        let next = next_use[index];
        if cache.contains(item) {
            report.hits += 1;
            if cache.clear_prefetched(item) {
                report.prefetch_hits += 1;
            }
            cache.hit(item, next);
        } else {
            report.misses += 1;
            report.demand_bytes += size;
            report.stall_micros = report
                .stall_micros
                .saturating_add(config.cost.miss_stall_micros(size));
            let bypass = size > config.budget_bytes
                || (policy == Policy::OfflineOptimum
                    && cache.free() < size
                    && cache.oracle_bypasses(next));
            if bypass {
                report.bypassed += 1;
            } else {
                while cache.free() < size {
                    match cache.evict() {
                        Some(true) => report.prefetch_wasted += 1,
                        Some(false) => {}
                        None => break,
                    }
                }
                cache.insert(item, size, next, false);
            }
        }
        if config.prefetch_lookahead > 0 {
            let end = index
                .saturating_add(1)
                .saturating_add(config.prefetch_lookahead)
                .min(accesses.len());
            for (ahead, upcoming) in accesses.iter().enumerate().take(end).skip(index + 1) {
                let item = upcoming.item as usize;
                if cache.contains(item) || upcoming.bytes > cache.free() {
                    continue;
                }
                cache.insert(item, upcoming.bytes, ahead, true);
                report.prefetched += 1;
                report.prefetched_bytes += upcoming.bytes;
            }
        }
    }
    report.prefetch_wasted += cache.unused_prefetches();
    report.bytes_moved = report.demand_bytes + report.prefetched_bytes;
    Ok(report)
}

/// The result of one policy at one budget.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Report(SimReport),
    Failed(SimError),
}

/// One policy's outcome within a budget row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LadderEntry {
    pub policy: Policy,
    pub outcome: Outcome,
}

/// Every requested policy at one budget. All entries share the budget, so
/// their hit counts compare directly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LadderRow {
    pub budget_bytes: u64,
    pub entries: Vec<LadderEntry>,
}

impl LadderRow {
    /// Hits of the offline-optimum oracle at this budget, when it ran.
    pub fn oracle_hits(&self) -> Option<u64> {
        self.entries.iter().find_map(|entry| match &entry.outcome {
            Outcome::Report(report) if entry.policy == Policy::OfflineOptimum => Some(report.hits),
            _ => None,
        })
    }
}

/// Replays `trace` under every policy in `policies` at every budget in
/// `budgets`. A refused simulation is reported in its row, not dropped.
pub fn ladder(
    trace: &RedactedTrace,
    policies: &[Policy],
    budgets: &[u64],
    cost: CostModel,
    prefetch_lookahead: usize,
) -> Vec<LadderRow> {
    budgets
        .iter()
        .map(|&budget_bytes| {
            let config = SimConfig {
                budget_bytes,
                prefetch_lookahead,
                cost,
            };
            let entries = policies
                .iter()
                .map(|&policy| LadderEntry {
                    policy,
                    outcome: match simulate(trace, policy, &config) {
                        Ok(report) => Outcome::Report(report),
                        Err(error) => Outcome::Failed(error),
                    },
                })
                .collect();
            LadderRow {
                budget_bytes,
                entries,
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "sim_tests.rs"]
mod sim_tests;
