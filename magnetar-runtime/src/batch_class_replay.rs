//! Runtime-side batch class graph replay contract (E04,
//! `overlap-scheduling-and-batch-replay`).
//!
//! Serving binds replay to explicitly admitted batch classes. A class is a
//! fixed capture shape (`rows` x `tokens_per_row`) with a reserved capture
//! memory budget. A request batch is replayed only when it fits a bound class
//! whose padding stays within the policy bound and whose KV and weight leases
//! still match the generations the class was bound to. Otherwise the batch
//! runs uncaptured, and a class whose leases changed is invalidated so its
//! stale binding is never reused.
//!
//! This module holds accounting and selection only. It holds no Provider,
//! Device or native handle and does not capture or replay CUDA graphs; replay
//! benefit is not measured here.

use std::collections::BTreeMap;
use std::fmt;

const PERMILLE: u64 = 1000;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchClass {
    id: String,
    rows: u32,
    tokens_per_row: u32,
    capture_bytes: u64,
}

impl BatchClass {
    pub fn new(
        id: impl Into<String>,
        rows: u32,
        tokens_per_row: u32,
        capture_bytes: u64,
    ) -> Result<Self, ReplayError> {
        let id = id.into();
        if id.is_empty() {
            return Err(ReplayError::InvalidClass("class id is empty"));
        }
        if rows == 0 || tokens_per_row == 0 {
            return Err(ReplayError::InvalidClass(
                "rows and tokens_per_row must be non-zero",
            ));
        }
        Ok(Self {
            id,
            rows,
            tokens_per_row,
            capture_bytes,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn tokens_per_row(&self) -> u32 {
        self.tokens_per_row
    }

    pub fn capture_bytes(&self) -> u64 {
        self.capture_bytes
    }

    /// Token positions the captured shape occupies, padding included.
    pub fn capacity_tokens(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.tokens_per_row)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayPolicy {
    capture_budget_bytes: u64,
    max_padding_permille: u32,
}

impl ReplayPolicy {
    pub fn new(capture_budget_bytes: u64, max_padding_permille: u32) -> Result<Self, ReplayError> {
        if u64::from(max_padding_permille) > PERMILLE {
            return Err(ReplayError::InvalidPolicy(
                "max_padding_permille must not exceed 1000",
            ));
        }
        Ok(Self {
            capture_budget_bytes,
            max_padding_permille,
        })
    }

    pub fn capture_budget_bytes(&self) -> u64 {
        self.capture_budget_bytes
    }

    pub fn max_padding_permille(&self) -> u32 {
        self.max_padding_permille
    }
}

/// Per-request token counts of one batch step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchShape {
    row_tokens: Vec<u32>,
}

impl BatchShape {
    pub fn new(row_tokens: Vec<u32>) -> Result<Self, ReplayError> {
        if row_tokens.is_empty() {
            return Err(ReplayError::EmptyShape);
        }
        Ok(Self { row_tokens })
    }

    pub fn rows(&self) -> u32 {
        // Batches are bounded by the classes that admit them, far below u32::MAX.
        u32::try_from(self.row_tokens.len()).unwrap_or(u32::MAX)
    }

    pub fn max_row_tokens(&self) -> u32 {
        self.row_tokens.iter().copied().max().unwrap_or(0)
    }

    pub fn useful_tokens(&self) -> u64 {
        self.row_tokens
            .iter()
            .map(|tokens| u64::from(*tokens))
            .sum()
    }

    fn fits(&self, class: &BatchClass) -> bool {
        self.rows() <= class.rows && self.max_row_tokens() <= class.tokens_per_row
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaseState {
    Valid { generation: u64 },
    Lost,
}

/// State of the KV and weight leases a replayed graph depends on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LeaseSnapshot {
    pub kv: LeaseState,
    pub weights: LeaseState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvalidationReason {
    LeaseLost,
    LeaseGenerationChanged,
    ShapeChanged,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UncapturedReason {
    NoFittingClass,
    ClassNotBound,
    PaddingBudgetExceeded,
    ClassInvalidated(InvalidationReason),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplayDecision {
    Replay {
        class_id: String,
        useful_tokens: u64,
        padded_tokens: u64,
    },
    Uncaptured {
        reason: UncapturedReason,
    },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplayStats {
    pub replays: u64,
    pub uncaptured: u64,
    pub invalidations: u64,
    pub useful_tokens: u64,
    pub padded_tokens: u64,
}

impl ReplayStats {
    /// Padding as a share of replayed capacity, in permille.
    pub fn padding_permille(&self) -> u64 {
        let capacity = self.useful_tokens + self.padded_tokens;
        (self.padded_tokens * PERMILLE)
            .checked_div(capacity)
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ClassState {
    Admitted,
    Bound(LeaseSnapshot),
    Invalid(InvalidationReason),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Entry {
    class: BatchClass,
    state: ClassState,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplayError {
    InvalidClass(&'static str),
    InvalidPolicy(&'static str),
    EmptyShape,
    Duplicate(String),
    UnknownClass(String),
    CaptureBudgetExceeded { required: u64, remaining: u64 },
    LeasesNotValid,
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidClass(reason) | Self::InvalidPolicy(reason) => f.write_str(reason),
            Self::EmptyShape => f.write_str("batch shape has no rows"),
            Self::Duplicate(id) => write!(f, "batch class {id} is already admitted"),
            Self::UnknownClass(id) => write!(f, "batch class {id} is not admitted"),
            Self::CaptureBudgetExceeded {
                required,
                remaining,
            } => write!(
                f,
                "capture memory {required} bytes exceeds remaining budget {remaining} bytes"
            ),
            Self::LeasesNotValid => f.write_str("KV and weight leases must both be valid to bind"),
        }
    }
}

impl std::error::Error for ReplayError {}

/// Registry of admitted batch classes with capture-memory and padding bounds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplayRegistry {
    policy: ReplayPolicy,
    classes: BTreeMap<String, Entry>,
    reserved_capture_bytes: u64,
    stats: ReplayStats,
}

impl ReplayRegistry {
    pub fn new(policy: ReplayPolicy) -> Self {
        Self {
            policy,
            classes: BTreeMap::new(),
            reserved_capture_bytes: 0,
            stats: ReplayStats::default(),
        }
    }

    pub fn policy(&self) -> ReplayPolicy {
        self.policy
    }

    pub fn reserved_capture_bytes(&self) -> u64 {
        self.reserved_capture_bytes
    }

    pub fn stats(&self) -> ReplayStats {
        self.stats
    }

    /// Admits a class explicitly, reserving its capture memory. A class is
    /// not selectable until it is bound.
    pub fn admit(&mut self, class: BatchClass) -> Result<(), ReplayError> {
        if self.classes.contains_key(class.id()) {
            return Err(ReplayError::Duplicate(class.id().to_owned()));
        }
        let remaining = self
            .policy
            .capture_budget_bytes()
            .saturating_sub(self.reserved_capture_bytes);
        if class.capture_bytes() > remaining {
            return Err(ReplayError::CaptureBudgetExceeded {
                required: class.capture_bytes(),
                remaining,
            });
        }
        self.reserved_capture_bytes += class.capture_bytes();
        self.classes.insert(
            class.id().to_owned(),
            Entry {
                class,
                state: ClassState::Admitted,
            },
        );
        Ok(())
    }

    /// Removes a class and releases its capture memory.
    pub fn retire(&mut self, id: &str) -> Result<(), ReplayError> {
        let entry = self
            .classes
            .remove(id)
            .ok_or_else(|| ReplayError::UnknownClass(id.to_owned()))?;
        self.reserved_capture_bytes -= entry.class.capture_bytes();
        Ok(())
    }

    /// Binds a class to the current lease generations. Both leases must be
    /// valid. Re-binding an invalidated class is the only way it becomes
    /// selectable again.
    pub fn bind(&mut self, id: &str, leases: LeaseSnapshot) -> Result<(), ReplayError> {
        if !matches!(
            (leases.kv, leases.weights),
            (LeaseState::Valid { .. }, LeaseState::Valid { .. })
        ) {
            return Err(ReplayError::LeasesNotValid);
        }
        let entry = self
            .classes
            .get_mut(id)
            .ok_or_else(|| ReplayError::UnknownClass(id.to_owned()))?;
        entry.state = ClassState::Bound(leases);
        Ok(())
    }

    /// Invalidates a class explicitly, for example on a shape-change event.
    pub fn invalidate(&mut self, id: &str, reason: InvalidationReason) -> Result<(), ReplayError> {
        let entry = self
            .classes
            .get_mut(id)
            .ok_or_else(|| ReplayError::UnknownClass(id.to_owned()))?;
        if !matches!(entry.state, ClassState::Invalid(_)) {
            self.stats.invalidations += 1;
        }
        entry.state = ClassState::Invalid(reason);
        Ok(())
    }

    /// Chooses how to run a batch: the smallest bound class that fits the
    /// shape and stays within the padding bound, or an uncaptured fallback.
    /// A bound class whose leases were lost or re-generated is invalidated
    /// before the fallback is returned.
    pub fn select(&mut self, shape: &BatchShape, leases: LeaseSnapshot) -> ReplayDecision {
        let mut candidates: Vec<(u64, String)> = self
            .classes
            .values()
            .filter(|entry| shape.fits(&entry.class))
            .map(|entry| (entry.class.capacity_tokens(), entry.class.id().to_owned()))
            .collect();
        candidates.sort();

        let mut first_reason = UncapturedReason::NoFittingClass;
        for (_, id) in candidates {
            let state = self.classes[&id].state;
            let class_capacity = self.classes[&id].class.capacity_tokens();
            let padded = class_capacity - shape.useful_tokens().min(class_capacity);
            match state {
                ClassState::Admitted => {
                    first_reason = keep_first(first_reason, UncapturedReason::ClassNotBound);
                }
                ClassState::Invalid(reason) => {
                    first_reason =
                        keep_first(first_reason, UncapturedReason::ClassInvalidated(reason));
                }
                ClassState::Bound(bound) => {
                    if let Some(reason) = lease_invalidation(bound, leases) {
                        // Stale binding: invalidate and do not reuse it.
                        let _ = self.invalidate(&id, reason);
                        first_reason =
                            keep_first(first_reason, UncapturedReason::ClassInvalidated(reason));
                        continue;
                    }
                    if padded * PERMILLE
                        > class_capacity * u64::from(self.policy.max_padding_permille())
                    {
                        first_reason =
                            keep_first(first_reason, UncapturedReason::PaddingBudgetExceeded);
                        continue;
                    }
                    let useful = shape.useful_tokens();
                    self.stats.replays += 1;
                    self.stats.useful_tokens += useful;
                    self.stats.padded_tokens += padded;
                    return ReplayDecision::Replay {
                        class_id: id,
                        useful_tokens: useful,
                        padded_tokens: padded,
                    };
                }
            }
        }
        self.stats.uncaptured += 1;
        ReplayDecision::Uncaptured {
            reason: first_reason,
        }
    }
}

fn lease_invalidation(bound: LeaseSnapshot, current: LeaseSnapshot) -> Option<InvalidationReason> {
    if current.kv == LeaseState::Lost || current.weights == LeaseState::Lost {
        return Some(InvalidationReason::LeaseLost);
    }
    if bound != current {
        return Some(InvalidationReason::LeaseGenerationChanged);
    }
    None
}

/// Keeps the first meaningful reason seen; `NoFittingClass` is the default.
fn keep_first(current: UncapturedReason, next: UncapturedReason) -> UncapturedReason {
    match current {
        UncapturedReason::NoFittingClass => next,
        _ => current,
    }
}

#[cfg(test)]
mod tests;
