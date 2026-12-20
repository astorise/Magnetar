//! Counted leases on prepared kernel generations, drain, promotion, rollback
//! and revocation (`serve-kernel-bundles-and-swap-generations`, tasks 2.1 to
//! 2.5).
//!
//! A prepared kernel generation is the module a Provider launches for one
//! [`KernelId`]. Anything that can still launch it holds a counted lease:
//!
//! - a Ready Plan, through [`ReadyPlan`];
//! - a step capture, through [`CaptureTable`];
//! - an in-flight request, which runs on the plan it resolved.
//!
//! [`GenerationRegistry`] owns the lease counts and the lifecycle of every
//! generation:
//!
//! - **Promotion** publishes a new revision. It never mutates an existing
//!   [`ReadyPlan`], capture or lease: a plan keeps the generation it resolved.
//! - **Drain.** A superseded, retired or revoked generation is destroyed only
//!   at zero leases. A superseded or retired generation is also held until its
//!   rollback window has passed, measured in steps of an injected counter (see
//!   [`GenerationRegistry::advance`]), never wall-clock time. Destruction is
//!   reported as [`LifecycleEvent::Destroyed`]; the Provider releases the
//!   module then.
//! - **Rollback** re-promotes the superseded generation while its window is
//!   open. Outside the window it fails with a structured error.
//! - **Revocation** removes a generation from selection at once and never
//!   frees it while it has leases. In-flight holders follow their
//!   [`RevocationInFlightPolicy`] at their next step boundary, see
//!   [`LeaseSet::check_step_boundary`].
//!
//! Counters and the step counter use checked arithmetic. Observability
//! ([`GenerationRegistry::metrics`]) reports generation identities and counts
//! only: no bundle bytes and no payload are stored or reported here.
//!
//! This is a pure model. No Ready Plan, step capture or Provider calls it yet,
//! so no generation is leased by a real plan or capture.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::kernel::KernelId;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_registry::RevocationInFlightPolicy;

/// The identity of one prepared kernel generation: the bundle a holder
/// launches.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GenerationRef {
    kernel: KernelId,
    generation: PreparedKernelGeneration,
}

impl GenerationRef {
    pub fn new(kernel: KernelId, generation: PreparedKernelGeneration) -> Self {
        Self { kernel, generation }
    }

    pub fn kernel(&self) -> &KernelId {
        &self.kernel
    }

    pub fn generation(&self) -> PreparedKernelGeneration {
        self.generation
    }
}

/// The key of a step capture (CPU recorded invocations, CUDA graphs).
///
/// The key combines the caller's `base` fingerprint with the set of
/// generations the capture launches. A step resolved to another generation
/// therefore yields a different key and records a new capture. Order and
/// duplicates in the generation set do not change the key.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CaptureKey {
    base: String,
    generations: BTreeSet<GenerationRef>,
}

impl CaptureKey {
    pub fn new(
        base: impl Into<String>,
        generations: impl IntoIterator<Item = GenerationRef>,
    ) -> Self {
        Self {
            base: base.into(),
            generations: generations.into_iter().collect(),
        }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn generations(&self) -> impl Iterator<Item = &GenerationRef> {
        self.generations.iter()
    }
}

/// The lifecycle phase of a generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationLifecycle {
    /// Loaded and retained, not selected by new plans.
    Prepared,
    /// The generation new plans select.
    Active,
    /// Superseded or retired. Still leasable by holders that already resolved
    /// it, never selected. Destroyed at zero leases once its rollback window
    /// has passed.
    Draining,
    /// Removed from selection. Destroyed at zero leases; it has no rollback
    /// window. The policy governs in-flight holders.
    Revoked(RevocationInFlightPolicy),
}

/// A lifecycle event. Destruction is the hook on which a Provider releases
/// its native module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LifecycleEvent {
    /// Zero leases, and the window has passed (or the generation is revoked).
    Destroyed(GenerationRef),
}

/// What a holder must do at a step boundary because of a revocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InFlightInterruption {
    /// `CancelIfSafe`: cancel at this step boundary.
    Cancelled(GenerationRef),
    /// `FailClosed`: fail at this step boundary with a structured error.
    FailedClosed(GenerationRef),
    /// `ProviderSpecific`: the Provider decides. This registry does not.
    ProviderDecides(GenerationRef),
}

/// Errors of the generation registry. A failed call changes nothing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenerationLeaseError {
    AlreadyPrepared(GenerationRef),
    UnknownGeneration(GenerationRef),
    NotPromotable {
        generation: GenerationRef,
        phase: GenerationLifecycle,
    },
    NotRetirable {
        generation: GenerationRef,
        phase: GenerationLifecycle,
    },
    NotLeasable {
        generation: GenerationRef,
        phase: GenerationLifecycle,
    },
    NoActiveGeneration(KernelId),
    NoRollbackTarget(KernelId),
    /// The rollback target changed between the caller's check and the rollback.
    /// Both values are generation numbers of the same kernel.
    RollbackTargetChanged {
        expected: PreparedKernelGeneration,
        actual: Option<PreparedKernelGeneration>,
    },
    /// A conditional promotion found a different active generation than the
    /// one its caller measured against.
    IncumbentChanged {
        expected: Option<PreparedKernelGeneration>,
        actual: Option<PreparedKernelGeneration>,
    },
    RollbackWindowClosed {
        generation: GenerationRef,
        step: u64,
    },
    AlreadyRevoked(GenerationRef),
    CounterOverflow,
    /// A capture's generation was revoked under a policy that interrupts
    /// in-flight work, so the capture must not be replayed.
    Interrupted(InFlightInterruption),
}

/// The state of one generation, held under the registry lock.
#[derive(Clone, Debug)]
struct Entry {
    phase: GenerationLifecycle,
    /// The first step at which a draining generation may be destroyed and
    /// rolled back to no longer. Meaningful only in [`GenerationLifecycle::Draining`].
    window_until: u64,
    leases: u64,
}

/// The selection state of one kernel.
#[derive(Clone, Debug, Default)]
struct Slot {
    active: Option<PreparedKernelGeneration>,
    /// The generation a rollback re-promotes, while its window is open.
    previous: Option<PreparedKernelGeneration>,
}

#[derive(Clone, Debug, Default)]
struct Counters {
    promotions: u64,
    rollbacks: u64,
    revocations: u64,
    destroyed: u64,
}

#[derive(Debug)]
struct Table {
    rollback_window_steps: u64,
    step: u64,
    revision: u64,
    entries: BTreeMap<GenerationRef, Entry>,
    slots: BTreeMap<KernelId, Slot>,
    counters: Counters,
    events: Vec<LifecycleEvent>,
}

impl Table {
    fn window_until(&self) -> Result<u64, GenerationLeaseError> {
        self.step
            .checked_add(self.rollback_window_steps)
            .ok_or(GenerationLeaseError::CounterOverflow)
    }

    /// Destroys `generation` if it is drained: zero leases, and either revoked
    /// or draining past its window. Returns without effect otherwise.
    fn destroy_if_drained(
        &mut self,
        generation: &GenerationRef,
    ) -> Result<(), GenerationLeaseError> {
        let Some(entry) = self.entries.get(generation) else {
            return Ok(());
        };
        if entry.leases != 0 {
            return Ok(());
        }
        let drained = match entry.phase {
            GenerationLifecycle::Draining => self.step >= entry.window_until,
            GenerationLifecycle::Revoked(_) => true,
            GenerationLifecycle::Prepared | GenerationLifecycle::Active => false,
        };
        if !drained {
            return Ok(());
        }
        let destroyed = checked_next(self.counters.destroyed)?;
        self.entries.remove(generation);
        self.counters.destroyed = destroyed;
        self.events
            .push(LifecycleEvent::Destroyed(generation.clone()));
        Ok(())
    }

    /// Adds one lease per distinct generation, all or nothing.
    fn lease_locked(
        &mut self,
        generations: BTreeSet<GenerationRef>,
    ) -> Result<BTreeSet<GenerationRef>, GenerationLeaseError> {
        for generation in &generations {
            let entry = self
                .entries
                .get(generation)
                .ok_or_else(|| GenerationLeaseError::UnknownGeneration(generation.clone()))?;
            if let GenerationLifecycle::Revoked(_) = entry.phase {
                return Err(GenerationLeaseError::NotLeasable {
                    generation: generation.clone(),
                    phase: entry.phase,
                });
            }
            entry
                .leases
                .checked_add(1)
                .ok_or(GenerationLeaseError::CounterOverflow)?;
        }
        for generation in &generations {
            if let Some(entry) = self.entries.get_mut(generation) {
                entry.leases = checked_next(entry.leases)?;
            }
        }
        Ok(generations)
    }
}

/// `value + 1`, or [`GenerationLeaseError::CounterOverflow`].
fn checked_next(value: u64) -> Result<u64, GenerationLeaseError> {
    value
        .checked_add(1)
        .ok_or(GenerationLeaseError::CounterOverflow)
}

fn lock(shared: &Mutex<Table>) -> MutexGuard<'_, Table> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The generation registry. Clones share one state.
#[derive(Clone, Debug)]
pub struct GenerationRegistry {
    shared: Arc<Mutex<Table>>,
}

impl GenerationRegistry {
    /// A registry whose superseded and retired generations stay in their
    /// rollback window for `rollback_window_steps` steps.
    pub fn new(rollback_window_steps: u64) -> Self {
        Self {
            shared: Arc::new(Mutex::new(Table {
                rollback_window_steps,
                step: 0,
                revision: 0,
                entries: BTreeMap::new(),
                slots: BTreeMap::new(),
                counters: Counters::default(),
                events: Vec::new(),
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Table> {
        lock(&self.shared)
    }

    /// Registers a loaded generation. It is not selected until promoted.
    pub fn prepare(&self, generation: GenerationRef) -> Result<(), GenerationLeaseError> {
        let mut table = self.lock();
        if table.entries.contains_key(&generation) {
            return Err(GenerationLeaseError::AlreadyPrepared(generation));
        }
        table.entries.insert(
            generation,
            Entry {
                phase: GenerationLifecycle::Prepared,
                window_until: 0,
                leases: 0,
            },
        );
        Ok(())
    }

    /// Makes a prepared generation the active one for its kernel and publishes
    /// a new revision. The superseded generation drains, held for the rollback
    /// window. No existing plan, capture or lease changes.
    pub fn promote(&self, generation: &GenerationRef) -> Result<(), GenerationLeaseError> {
        self.promote_checked(generation, None)
    }

    /// Like [`Self::promote`], but refuses unless the kernel's active
    /// generation is still `incumbent` (`None` meaning no active generation)
    /// when the mutation applies. The check and the mutation share one lock, so
    /// evidence measured against `incumbent` cannot promote over a generation
    /// another holder promoted in between.
    pub fn promote_over(
        &self,
        generation: &GenerationRef,
        incumbent: Option<PreparedKernelGeneration>,
    ) -> Result<(), GenerationLeaseError> {
        self.promote_checked(generation, Some(incumbent))
    }

    fn promote_checked(
        &self,
        generation: &GenerationRef,
        incumbent: Option<Option<PreparedKernelGeneration>>,
    ) -> Result<(), GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        if let Some(expected) = incumbent {
            let actual = table
                .slots
                .get(generation.kernel())
                .and_then(|slot| slot.active);
            if actual != expected {
                return Err(GenerationLeaseError::IncumbentChanged { expected, actual });
            }
        }
        let phase = table
            .entries
            .get(generation)
            .map(|entry| entry.phase)
            .ok_or_else(|| GenerationLeaseError::UnknownGeneration(generation.clone()))?;
        if phase != GenerationLifecycle::Prepared {
            return Err(GenerationLeaseError::NotPromotable {
                generation: generation.clone(),
                phase,
            });
        }
        let window_until = table.window_until()?;
        let promotions = checked_next(table.counters.promotions)?;
        let revision = checked_next(table.revision)?;

        let slot = table.slots.entry(generation.kernel().clone()).or_default();
        if let Some(superseded) = slot.active.replace(generation.generation()) {
            let superseded_ref = GenerationRef::new(generation.kernel().clone(), superseded);
            if let Some(entry) = table.entries.get_mut(&superseded_ref) {
                entry.phase = GenerationLifecycle::Draining;
                entry.window_until = window_until;
            }
            slot.previous = Some(superseded);
        }
        if let Some(entry) = table.entries.get_mut(generation) {
            entry.phase = GenerationLifecycle::Active;
        }
        table.counters.promotions = promotions;
        table.revision = revision;
        Ok(())
    }

    /// The generation a [`GenerationRegistry::rollback`] of `kernel` would
    /// re-promote, if the last promotion superseded one. Read-only: the window
    /// and the target's state are checked by `rollback` itself.
    pub fn rollback_target(&self, kernel: &KernelId) -> Option<GenerationRef> {
        self.lock()
            .slots
            .get(kernel)
            .and_then(|slot| slot.previous)
            .map(|generation| GenerationRef::new(kernel.clone(), generation))
    }

    /// Re-promotes the generation that the last promotion superseded, while
    /// its rollback window is open. The generation it replaces drains. Returns
    /// the generation that is active again.
    pub fn rollback(&self, kernel: &KernelId) -> Result<GenerationRef, GenerationLeaseError> {
        self.rollback_checked(kernel, None)
    }

    /// Like [`Self::rollback`], but refuses unless the rollback target is still
    /// `expected` when the mutation applies. The check and the mutation share
    /// one lock, so a promotion by another holder cannot slip in between a
    /// caller's revalidation of `expected` and the rollback.
    pub fn rollback_to(
        &self,
        kernel: &KernelId,
        expected: &GenerationRef,
    ) -> Result<GenerationRef, GenerationLeaseError> {
        self.rollback_checked(kernel, Some(expected))
    }

    fn rollback_checked(
        &self,
        kernel: &KernelId,
        expected: Option<&GenerationRef>,
    ) -> Result<GenerationRef, GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        let previous = table.slots.get(kernel).and_then(|slot| slot.previous);
        if let Some(expected) = expected {
            let matches = expected.kernel() == kernel && previous == Some(expected.generation());
            if !matches {
                return Err(GenerationLeaseError::RollbackTargetChanged {
                    expected: expected.generation(),
                    actual: previous,
                });
            }
        }
        let target =
            previous.ok_or_else(|| GenerationLeaseError::NoRollbackTarget(kernel.clone()))?;
        let target_ref = GenerationRef::new(kernel.clone(), target);
        let step = table.step;
        let open = matches!(
            table.entries.get(&target_ref),
            Some(Entry {
                phase: GenerationLifecycle::Draining,
                window_until,
                ..
            }) if step < *window_until
        );
        if !open {
            return Err(GenerationLeaseError::RollbackWindowClosed {
                generation: target_ref,
                step,
            });
        }
        let window_until = table.window_until()?;
        let rollbacks = checked_next(table.counters.rollbacks)?;
        let revision = checked_next(table.revision)?;

        let slot = table.slots.entry(kernel.clone()).or_default();
        let retired = slot.active.replace(target);
        slot.previous = retired;
        if let Some(retired) = retired {
            let retired_ref = GenerationRef::new(kernel.clone(), retired);
            if let Some(entry) = table.entries.get_mut(&retired_ref) {
                entry.phase = GenerationLifecycle::Draining;
                entry.window_until = window_until;
            }
        }
        if let Some(entry) = table.entries.get_mut(&target_ref) {
            entry.phase = GenerationLifecycle::Active;
        }
        table.counters.rollbacks = rollbacks;
        table.revision = revision;
        Ok(target_ref)
    }

    /// Retires a prepared generation that was never promoted. It drains and is
    /// destroyed at zero leases once its window has passed.
    pub fn retire(&self, generation: &GenerationRef) -> Result<(), GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        let phase = table
            .entries
            .get(generation)
            .map(|entry| entry.phase)
            .ok_or_else(|| GenerationLeaseError::UnknownGeneration(generation.clone()))?;
        if phase != GenerationLifecycle::Prepared {
            return Err(GenerationLeaseError::NotRetirable {
                generation: generation.clone(),
                phase,
            });
        }
        let window_until = table.window_until()?;
        if let Some(entry) = table.entries.get_mut(generation) {
            entry.phase = GenerationLifecycle::Draining;
            entry.window_until = window_until;
        }
        table.destroy_if_drained(generation)
    }

    /// Removes a generation from selection at once, publishes a new revision,
    /// and records the policy for its in-flight holders. A generation with
    /// leases is kept until they are released.
    pub fn revoke(
        &self,
        generation: &GenerationRef,
        policy: RevocationInFlightPolicy,
    ) -> Result<(), GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        let phase = table
            .entries
            .get(generation)
            .map(|entry| entry.phase)
            .ok_or_else(|| GenerationLeaseError::UnknownGeneration(generation.clone()))?;
        if matches!(phase, GenerationLifecycle::Revoked(_)) {
            return Err(GenerationLeaseError::AlreadyRevoked(generation.clone()));
        }
        let revocations = checked_next(table.counters.revocations)?;
        let revision = checked_next(table.revision)?;

        if let Some(slot) = table.slots.get_mut(generation.kernel()) {
            if slot.active == Some(generation.generation()) {
                slot.active = None;
            }
            if slot.previous == Some(generation.generation()) {
                slot.previous = None;
            }
        }
        if let Some(entry) = table.entries.get_mut(generation) {
            entry.phase = GenerationLifecycle::Revoked(policy);
        }
        table.counters.revocations = revocations;
        table.revision = revision;
        table.destroy_if_drained(generation)
    }

    /// Advances the injected step counter by `steps` and destroys every
    /// generation that is now drained.
    pub fn advance(&self, steps: u64) -> Result<(), GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        table.step = table
            .step
            .checked_add(steps)
            .ok_or(GenerationLeaseError::CounterOverflow)?;
        let candidates: Vec<GenerationRef> = table.entries.keys().cloned().collect();
        for generation in &candidates {
            table.destroy_if_drained(generation)?;
        }
        Ok(())
    }

    /// Leases the given generations for one holder. All of them are leased, or
    /// none is. A revoked generation grants no new lease.
    pub fn acquire(
        &self,
        generations: impl IntoIterator<Item = GenerationRef>,
    ) -> Result<LeaseSet, GenerationLeaseError> {
        let unique: BTreeSet<GenerationRef> = generations.into_iter().collect();
        let mut table = self.lock();
        let leased = table.lease_locked(unique)?;
        Ok(LeaseSet {
            shared: Arc::clone(&self.shared),
            generations: leased,
            released: false,
        })
    }

    /// Resolves the active generation of `kernel` into a Ready Plan that holds
    /// a lease on it. The plan keeps that generation for its whole life, even
    /// after a later promotion.
    pub fn resolve_plan(&self, kernel: &KernelId) -> Result<ReadyPlan, GenerationLeaseError> {
        let mut guard = self.lock();
        let table = &mut *guard;
        let active = table
            .slots
            .get(kernel)
            .and_then(|slot| slot.active)
            .ok_or_else(|| GenerationLeaseError::NoActiveGeneration(kernel.clone()))?;
        let generation = GenerationRef::new(kernel.clone(), active);
        let revision = table.revision;
        let leased = table.lease_locked(BTreeSet::from([generation.clone()]))?;
        Ok(ReadyPlan {
            generation,
            revision,
            leases: LeaseSet {
                shared: Arc::clone(&self.shared),
                generations: leased,
                released: false,
            },
        })
    }

    /// The active generation of `kernel`, if any.
    pub fn active(&self, kernel: &KernelId) -> Option<GenerationRef> {
        self.lock()
            .slots
            .get(kernel)
            .and_then(|slot| slot.active)
            .map(|generation| GenerationRef::new(kernel.clone(), generation))
    }

    pub fn phase(&self, generation: &GenerationRef) -> Option<GenerationLifecycle> {
        self.lock().entries.get(generation).map(|entry| entry.phase)
    }

    pub fn leases(&self, generation: &GenerationRef) -> Option<u64> {
        self.lock()
            .entries
            .get(generation)
            .map(|entry| entry.leases)
    }

    pub fn revision(&self) -> u64 {
        self.lock().revision
    }

    pub fn step(&self) -> u64 {
        self.lock().step
    }

    /// Takes the lifecycle events recorded since the last call.
    pub fn take_events(&self) -> Vec<LifecycleEvent> {
        std::mem::take(&mut self.lock().events)
    }

    /// A snapshot for observability. It holds identities and counts only.
    pub fn metrics(&self) -> Result<GenerationMetrics, GenerationLeaseError> {
        let table = self.lock();
        let mut total_leases: u64 = 0;
        let mut generations = Vec::with_capacity(table.entries.len());
        let mut draining = Vec::new();
        for (generation, entry) in &table.entries {
            total_leases = total_leases
                .checked_add(entry.leases)
                .ok_or(GenerationLeaseError::CounterOverflow)?;
            generations.push(GenerationStat {
                generation: generation.clone(),
                phase: entry.phase,
                leases: entry.leases,
            });
            if matches!(
                entry.phase,
                GenerationLifecycle::Draining | GenerationLifecycle::Revoked(_)
            ) {
                draining.push(generation.clone());
            }
        }
        Ok(GenerationMetrics {
            revision: table.revision,
            step: table.step,
            generations,
            draining,
            total_leases,
            promotions: table.counters.promotions,
            rollbacks: table.counters.rollbacks,
            revocations: table.counters.revocations,
            destroyed: table.counters.destroyed,
        })
    }
}

/// One generation's state in a [`GenerationMetrics`] snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationStat {
    pub generation: GenerationRef,
    pub phase: GenerationLifecycle,
    pub leases: u64,
}

/// Counters and per-generation lease counts for observability.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationMetrics {
    pub revision: u64,
    pub step: u64,
    /// Every generation still present, in identity order.
    pub generations: Vec<GenerationStat>,
    /// The present generations that are draining or revoked.
    pub draining: Vec<GenerationRef>,
    pub total_leases: u64,
    pub promotions: u64,
    pub rollbacks: u64,
    pub revocations: u64,
    pub destroyed: u64,
}

/// A set of leases held by one holder. The leases are released when the set
/// is dropped, released explicitly, completed or cancelled. Release is
/// idempotent.
#[derive(Debug)]
pub struct LeaseSet {
    shared: Arc<Mutex<Table>>,
    generations: BTreeSet<GenerationRef>,
    released: bool,
}

impl LeaseSet {
    pub fn generations(&self) -> impl Iterator<Item = &GenerationRef> {
        self.generations.iter()
    }

    pub fn is_released(&self) -> bool {
        self.released
    }

    /// Releases the leases. A second call does nothing.
    pub fn release(&mut self) -> Result<(), GenerationLeaseError> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        let mut guard = lock(&self.shared);
        let table = &mut *guard;
        for generation in &self.generations {
            if let Some(entry) = table.entries.get_mut(generation) {
                // Every lease incremented this count, so it cannot underflow.
                if let Some(next) = entry.leases.checked_sub(1) {
                    entry.leases = next;
                }
            }
        }
        for generation in &self.generations {
            table.destroy_if_drained(generation)?;
        }
        Ok(())
    }

    /// The holder finished its work. Same as [`LeaseSet::release`].
    pub fn complete(mut self) -> Result<(), GenerationLeaseError> {
        self.release()
    }

    /// The holder was cancelled. Same as [`LeaseSet::release`].
    pub fn cancel(mut self) -> Result<(), GenerationLeaseError> {
        self.release()
    }

    /// Checks the revocation policy at a step boundary. `Ok` means the holder
    /// may run its next step. Enforcement (cancelling, failing) is the
    /// holder's job. A released set always returns `Ok`.
    pub fn check_step_boundary(&self) -> Result<(), InFlightInterruption> {
        if self.released {
            return Ok(());
        }
        let guard = lock(&self.shared);
        for generation in &self.generations {
            let Some(entry) = guard.entries.get(generation) else {
                continue;
            };
            if let GenerationLifecycle::Revoked(policy) = entry.phase {
                match policy {
                    RevocationInFlightPolicy::AllowToComplete => {}
                    RevocationInFlightPolicy::CancelIfSafe => {
                        return Err(InFlightInterruption::Cancelled(generation.clone()));
                    }
                    RevocationInFlightPolicy::FailClosed => {
                        return Err(InFlightInterruption::FailedClosed(generation.clone()));
                    }
                    RevocationInFlightPolicy::ProviderSpecific => {
                        return Err(InFlightInterruption::ProviderDecides(generation.clone()));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for LeaseSet {
    fn drop(&mut self) {
        // Errors cannot leave a destructor. A failed destruction leaves the
        // generation loaded, which is the safe side.
        let _ = self.release();
    }
}

/// A Ready Plan: the generation a kernel resolved to, at one revision, with a
/// lease on it. Promotion does not change it.
#[derive(Debug)]
pub struct ReadyPlan {
    generation: GenerationRef,
    revision: u64,
    leases: LeaseSet,
}

impl ReadyPlan {
    pub fn generation(&self) -> &GenerationRef {
        &self.generation
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn leases(&self) -> &LeaseSet {
        &self.leases
    }

    pub fn leases_mut(&mut self) -> &mut LeaseSet {
        &mut self.leases
    }
}

/// The step captures of one holder, each keeping its generations leased.
#[derive(Debug, Default)]
pub struct CaptureTable {
    captures: BTreeMap<CaptureKey, LeaseSet>,
}

/// Whether a step replayed an existing capture or recorded a new one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureOutcome {
    Replayed,
    Recorded,
}

impl CaptureTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replays the capture under `key`, or records one that leases every
    /// generation in the key. A replay is refused with
    /// [`GenerationLeaseError::Interrupted`] when a generation of the capture was
    /// revoked under a policy that interrupts in-flight work.
    pub fn replay_or_record(
        &mut self,
        registry: &GenerationRegistry,
        key: CaptureKey,
    ) -> Result<CaptureOutcome, GenerationLeaseError> {
        if let Some(leases) = self.captures.get(&key) {
            // A revocation that interrupts in-flight work applies to a cached
            // capture as it does to a plan: refuse the replay and let the holder
            // decide when to drop the capture. `AllowToComplete` still replays.
            leases
                .check_step_boundary()
                .map_err(GenerationLeaseError::Interrupted)?;
            return Ok(CaptureOutcome::Replayed);
        }
        let leases = registry.acquire(key.generations().cloned())?;
        self.captures.insert(key, leases);
        Ok(CaptureOutcome::Recorded)
    }

    /// Drops the capture under `key` and releases its leases. Returns whether a
    /// capture was present.
    pub fn release(&mut self, key: &CaptureKey) -> Result<bool, GenerationLeaseError> {
        match self.captures.remove(key) {
            Some(mut leases) => {
                leases.release()?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    pub fn len(&self) -> usize {
        self.captures.len()
    }

    pub fn is_empty(&self) -> bool {
        self.captures.is_empty()
    }
}
