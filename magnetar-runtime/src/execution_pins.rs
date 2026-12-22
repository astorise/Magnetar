//! Pinned execution and rollback controls (`select-kernels-from-measured-context`,
//! task 4.1, C09).
//!
//! Operators get three controls. Each takes a diagnostic reason and leaves an
//! entry in an ordered event log:
//!
//! - **Generation pins.** [`ExecutionPins::pin`] pins one prepared kernel
//!   generation for one `(model, device)` [`PinScope`]. The pin is validated
//!   against [`KernelRegistry`] (the kernel is known and not revoked) and
//!   against [`GenerationRegistry`] (the generation is the active one, so it is
//!   neither unknown, revoked, nor superseded). [`ExecutionPins::resolve_pinned`]
//!   leases the pinned generation. A pinned generation that is revoked or
//!   destroyed fails closed with a named error. Resolution never falls back to
//!   whatever is active now.
//! - **Targeted disables.** [`ExecutionPins::disable`] turns off one named
//!   [`Optimization`]. [`ExecutionPins::select_path`] then answers
//!   [`OptimizationPath::Reference`]. The module only chooses between the
//!   caller's two paths. It does not change what either path computes, so model
//!   semantics stay the same. Adaptive retuning is also off for every scope that
//!   has a pin, as in [`SelectionControls`].
//! - **Rollback at a safe boundary.** [`ExecutionPins::request_rollback`] records
//!   a request. [`ExecutionPins::apply_rollback`] applies it only when the caller
//!   reports [`StepPhase::Boundary`]. The restored generation is revalidated by a
//!   caller-supplied check (trust, resources) before any state changes. A refused
//!   rollback leaves the registry and the pending request as they were.
//!
//! Time is never read from the wall clock. Every logged event carries a sequence
//! number from this module's own counter, and the step of the injected
//! [`GenerationRegistry`] counter. Counters use checked arithmetic.
//!
//! This is a pure model. No scheduler, Plan or Provider calls [`ExecutionPins`]
//! itself, so no pin or disable changes a real execution. The policy-read
//! helpers [`select_path_under`] and [`validate_disabled_optimizations`] are
//! pure functions over a declared disable map; the production load path
//! consults them where the engine chooses between its two graph paths.
//!
//! [`SelectionControls`]: crate::kernel_measured_selection::SelectionControls

use std::collections::BTreeMap;

use crate::device::DeviceId;
use crate::kernel::KernelId;
use crate::kernel_generation_leases::{
    GenerationLeaseError, GenerationLifecycle, GenerationRef, GenerationRegistry, LeaseSet,
};
use crate::kernel_measured_selection::OptimizationAxis;
use crate::kernel_registry::KernelRegistry;
use crate::model::ModelName;

/// The `(model, device)` scope a generation pin applies to.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PinScope {
    model: ModelName,
    device: DeviceId,
}

impl PinScope {
    pub fn new(model: ModelName, device: DeviceId) -> Self {
        Self { model, device }
    }

    pub fn model(&self) -> &ModelName {
        &self.model
    }

    pub fn device(&self) -> &DeviceId {
        &self.device
    }
}

/// An optimization that an operator can disable by name.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Optimization {
    /// Graph fusion.
    Fusion,
    /// An optimized attention path, as opposed to the reference attention.
    OptimizedAttention,
    /// An axis of measured kernel selection. The axis names are the ones
    /// [`OptimizationAxis`] already defines.
    Axis(OptimizationAxis),
}

impl Optimization {
    /// Every optimization this module can disable.
    pub const ALL: [Optimization; 5] = [
        Optimization::Fusion,
        Optimization::OptimizedAttention,
        Optimization::Axis(OptimizationAxis::MeasuredSelection),
        Optimization::Axis(OptimizationAxis::ContextSpecialization),
        Optimization::Axis(OptimizationAxis::AdaptiveRetuning),
    ];

    /// The stable operator-facing name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fusion => "fusion",
            Self::OptimizedAttention => "optimized_attention",
            Self::Axis(OptimizationAxis::MeasuredSelection) => "measured_selection",
            Self::Axis(OptimizationAxis::ContextSpecialization) => "context_specialization",
            Self::Axis(OptimizationAxis::AdaptiveRetuning) => "adaptive_retuning",
        }
    }

    /// Resolves an operator-facing name. An unknown name fails closed.
    pub fn parse(name: &str) -> Result<Self, ExecutionPinError> {
        Self::ALL
            .into_iter()
            .find(|optimization| optimization.name() == name)
            .ok_or_else(|| ExecutionPinError::UnknownOptimization(name.to_owned()))
    }
}

/// Which of the caller's two paths runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizationPath {
    Optimized,
    /// The reference path. Used whenever the optimization is disabled.
    Reference,
}

/// Where the caller is in its execution. Rollback applies only at a boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepPhase {
    /// Between steps, for example after a committed token.
    Boundary,
    /// Inside a step. No rollback applies here.
    InStep,
}

/// Errors of the pin, disable and rollback controls. A failed call changes
/// nothing and is recorded in the event log as [`ExecutionPinEventKind::Refused`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExecutionPinError {
    /// A pin, disable or rollback request gave no diagnostic reason.
    EmptyReason,
    /// The kernel has no active advertisement in the Kernel Registry.
    UnknownKernel(KernelId),
    /// The Kernel Registry revoked the kernel.
    RevokedKernel(KernelId),
    /// The generation was never prepared, or it has been destroyed.
    UnknownGeneration(GenerationRef),
    /// The generation was revoked.
    RevokedGeneration(GenerationRef),
    /// The generation is not the active one, so it cannot be pinned.
    NotActive {
        generation: GenerationRef,
        phase: GenerationLifecycle,
    },
    /// No pin exists for this scope and kernel. The scope is boxed so the
    /// error stays under clippy's `large-error-threshold`.
    NotPinned {
        scope: Box<PinScope>,
        kernel: KernelId,
    },
    /// The name does not match any [`Optimization`].
    UnknownOptimization(String),
    /// A rollback was requested inside a step.
    NotAtSafeBoundary,
    /// No rollback request is pending for this kernel.
    NoRollbackRequest(KernelId),
    /// No superseded generation is available to restore.
    NoRollbackTarget(KernelId),
    /// The restored generation failed revalidation (trust or resources).
    RollbackRevalidationRefused {
        generation: GenerationRef,
        reason: String,
    },
    /// The Generation Registry refused the operation.
    Generations(GenerationLeaseError),
    CounterOverflow,
}

/// The generation a pinned resolution leases, and the lease itself.
#[derive(Debug)]
pub struct PinnedLease {
    generation: GenerationRef,
    leases: LeaseSet,
}

impl PinnedLease {
    pub fn generation(&self) -> &GenerationRef {
        &self.generation
    }

    pub fn leases(&self) -> &LeaseSet {
        &self.leases
    }

    pub fn into_leases(self) -> LeaseSet {
        self.leases
    }
}

/// One entry of the event log.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionPinEvent {
    /// Position in the log, starting at zero. Injected by this module.
    pub sequence: u64,
    /// The Generation Registry's injected step counter when the event occurred.
    pub step: u64,
    pub kind: ExecutionPinEventKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExecutionPinEventKind {
    Pinned {
        scope: PinScope,
        generation: GenerationRef,
        reason: String,
    },
    Unpinned {
        scope: PinScope,
        kernel: KernelId,
        reason: String,
    },
    OptimizationDisabled {
        optimization: Optimization,
        reason: String,
    },
    OptimizationEnabled {
        optimization: Optimization,
    },
    RollbackRequested {
        kernel: KernelId,
        reason: String,
    },
    RollbackCancelled {
        kernel: KernelId,
        reason: String,
    },
    RollbackApplied {
        kernel: KernelId,
        from: Option<GenerationRef>,
        to: GenerationRef,
    },
    /// A command was refused. `action` names the command.
    Refused {
        action: &'static str,
        error: ExecutionPinError,
    },
}

#[derive(Clone, Debug)]
struct PinRecord {
    generation: GenerationRef,
}

/// Pins, targeted disables and pending rollback requests, with their event log.
#[derive(Debug, Default)]
pub struct ExecutionPins {
    pins: BTreeMap<(PinScope, KernelId), PinRecord>,
    disabled: BTreeMap<Optimization, String>,
    rollbacks: BTreeMap<KernelId, String>,
    events: Vec<ExecutionPinEvent>,
    next_sequence: u64,
}

impl ExecutionPins {
    pub fn new() -> Self {
        Self::default()
    }

    /// The ordered event log. Every accepted and refused command appears once.
    pub fn events(&self) -> &[ExecutionPinEvent] {
        &self.events
    }

    fn record(&mut self, step: u64, kind: ExecutionPinEventKind) -> Result<(), ExecutionPinError> {
        let sequence = self.next_sequence;
        self.next_sequence = sequence
            .checked_add(1)
            .ok_or(ExecutionPinError::CounterOverflow)?;
        self.events.push(ExecutionPinEvent {
            sequence,
            step,
            kind,
        });
        Ok(())
    }

    /// Logs a refusal and returns its error. The state is not changed.
    fn refuse<T>(
        &mut self,
        step: u64,
        action: &'static str,
        error: ExecutionPinError,
    ) -> Result<T, ExecutionPinError> {
        self.record(
            step,
            ExecutionPinEventKind::Refused {
                action,
                error: error.clone(),
            },
        )?;
        Err(error)
    }

    /// Pins `generation` for `scope`. The generation must be the active one of
    /// a kernel the Kernel Registry knows and has not revoked.
    pub fn pin(
        &mut self,
        generations: &GenerationRegistry,
        kernels: &KernelRegistry,
        scope: PinScope,
        generation: GenerationRef,
        reason: &str,
    ) -> Result<(), ExecutionPinError> {
        let step = generations.step();
        if let Err(error) = validate_pin_target(generations, kernels, &generation, reason) {
            return self.refuse(step, "pin", error);
        }
        self.record(
            step,
            ExecutionPinEventKind::Pinned {
                scope: scope.clone(),
                generation: generation.clone(),
                reason: reason.to_owned(),
            },
        )?;
        let kernel = generation.kernel().clone();
        self.pins.insert((scope, kernel), PinRecord { generation });
        Ok(())
    }

    /// Removes the pin of `kernel` for `scope`.
    pub fn unpin(
        &mut self,
        generations: &GenerationRegistry,
        scope: &PinScope,
        kernel: &KernelId,
        reason: &str,
    ) -> Result<(), ExecutionPinError> {
        let step = generations.step();
        if reason.trim().is_empty() {
            return self.refuse(step, "unpin", ExecutionPinError::EmptyReason);
        }
        let key = (scope.clone(), kernel.clone());
        if !self.pins.contains_key(&key) {
            let error = ExecutionPinError::NotPinned {
                scope: Box::new(scope.clone()),
                kernel: kernel.clone(),
            };
            return self.refuse(step, "unpin", error);
        }
        self.record(
            step,
            ExecutionPinEventKind::Unpinned {
                scope: scope.clone(),
                kernel: kernel.clone(),
                reason: reason.to_owned(),
            },
        )?;
        self.pins.remove(&key);
        Ok(())
    }

    /// The pinned generation of `kernel` for `scope`, if any.
    pub fn pinned(&self, scope: &PinScope, kernel: &KernelId) -> Option<&GenerationRef> {
        self.pins
            .get(&(scope.clone(), kernel.clone()))
            .map(|record| &record.generation)
    }

    /// Leases the pinned generation of `kernel` for `scope`.
    ///
    /// `Ok(None)` means no pin applies, and the caller resolves the active
    /// generation as usual. A pin never falls back to the active generation:
    /// if the pinned generation is revoked or destroyed, or its kernel is
    /// revoked, this fails with a named error. A superseded (draining) pinned
    /// generation is still leased until it is destroyed.
    pub fn resolve_pinned(
        &self,
        generations: &GenerationRegistry,
        kernels: &KernelRegistry,
        scope: &PinScope,
        kernel: &KernelId,
    ) -> Result<Option<PinnedLease>, ExecutionPinError> {
        let Some(record) = self.pins.get(&(scope.clone(), kernel.clone())) else {
            return Ok(None);
        };
        let generation = record.generation.clone();
        check_kernel_known(kernels, kernel)?;
        match generations.phase(&generation) {
            None => return Err(ExecutionPinError::UnknownGeneration(generation)),
            Some(GenerationLifecycle::Revoked(_)) => {
                return Err(ExecutionPinError::RevokedGeneration(generation));
            }
            Some(_) => {}
        }
        let leases = generations
            .acquire([generation.clone()])
            .map_err(ExecutionPinError::Generations)?;
        Ok(Some(PinnedLease { generation, leases }))
    }

    /// Whether adaptive retuning may run for `scope`. It may not while the
    /// scope has a pin, so the selected identities stay reproducible. It also
    /// may not run when the operator disabled it.
    pub fn adaptive_retuning_allowed(&self, scope: &PinScope) -> bool {
        let pinned = self
            .pins
            .keys()
            .any(|(pinned_scope, _)| pinned_scope == scope);
        !pinned && self.optimization_enabled(Optimization::Axis(OptimizationAxis::AdaptiveRetuning))
    }

    /// Disables `optimization`. Its reason is kept for diagnostics.
    pub fn disable(
        &mut self,
        generations: &GenerationRegistry,
        optimization: Optimization,
        reason: &str,
    ) -> Result<(), ExecutionPinError> {
        let step = generations.step();
        if reason.trim().is_empty() {
            return self.refuse(step, "disable", ExecutionPinError::EmptyReason);
        }
        self.record(
            step,
            ExecutionPinEventKind::OptimizationDisabled {
                optimization,
                reason: reason.to_owned(),
            },
        )?;
        self.disabled.insert(optimization, reason.to_owned());
        Ok(())
    }

    /// Re-enables `optimization`. Enabling an enabled optimization does nothing
    /// and logs nothing.
    pub fn enable(
        &mut self,
        generations: &GenerationRegistry,
        optimization: Optimization,
    ) -> Result<(), ExecutionPinError> {
        if !self.disabled.contains_key(&optimization) {
            return Ok(());
        }
        self.record(
            generations.step(),
            ExecutionPinEventKind::OptimizationEnabled { optimization },
        )?;
        self.disabled.remove(&optimization);
        Ok(())
    }

    pub fn optimization_enabled(&self, optimization: Optimization) -> bool {
        !self.disabled.contains_key(&optimization)
    }

    /// The reason `optimization` was disabled, if it is disabled.
    pub fn disabled_reason(&self, optimization: Optimization) -> Option<&str> {
        self.disabled.get(&optimization).map(String::as_str)
    }

    /// Which path runs for `optimization`. A disabled optimization always takes
    /// the reference path.
    pub fn select_path(&self, optimization: Optimization) -> OptimizationPath {
        if self.optimization_enabled(optimization) {
            OptimizationPath::Optimized
        } else {
            OptimizationPath::Reference
        }
    }

    /// Asks for a rollback of `kernel` at the next safe boundary.
    pub fn request_rollback(
        &mut self,
        generations: &GenerationRegistry,
        kernel: &KernelId,
        reason: &str,
    ) -> Result<(), ExecutionPinError> {
        let step = generations.step();
        if reason.trim().is_empty() {
            return self.refuse(step, "request_rollback", ExecutionPinError::EmptyReason);
        }
        self.record(
            step,
            ExecutionPinEventKind::RollbackRequested {
                kernel: kernel.clone(),
                reason: reason.to_owned(),
            },
        )?;
        self.rollbacks.insert(kernel.clone(), reason.to_owned());
        Ok(())
    }

    /// Withdraws the pending rollback request of `kernel`.
    pub fn cancel_rollback(
        &mut self,
        generations: &GenerationRegistry,
        kernel: &KernelId,
        reason: &str,
    ) -> Result<(), ExecutionPinError> {
        let step = generations.step();
        if reason.trim().is_empty() {
            return self.refuse(step, "cancel_rollback", ExecutionPinError::EmptyReason);
        }
        if !self.rollbacks.contains_key(kernel) {
            let error = ExecutionPinError::NoRollbackRequest(kernel.clone());
            return self.refuse(step, "cancel_rollback", error);
        }
        self.record(
            step,
            ExecutionPinEventKind::RollbackCancelled {
                kernel: kernel.clone(),
                reason: reason.to_owned(),
            },
        )?;
        self.rollbacks.remove(kernel);
        Ok(())
    }

    /// The reason of the pending rollback request of `kernel`, if any.
    pub fn pending_rollback(&self, kernel: &KernelId) -> Option<&str> {
        self.rollbacks.get(kernel).map(String::as_str)
    }

    /// Applies the pending rollback of `kernel`, if `phase` is a boundary.
    ///
    /// The superseded generation is restored only after `revalidate` accepts it.
    /// `revalidate` is the caller's check of trust and resources. A refusal, a
    /// missing request, a missing target or a closed window changes no state.
    /// The request stays pending for a refusal inside a step, so it can apply at
    /// the next boundary.
    pub fn apply_rollback<F>(
        &mut self,
        generations: &GenerationRegistry,
        kernel: &KernelId,
        phase: StepPhase,
        revalidate: F,
    ) -> Result<GenerationRef, ExecutionPinError>
    where
        F: FnOnce(&GenerationRef) -> Result<(), String>,
    {
        let step = generations.step();
        if phase == StepPhase::InStep {
            return self.refuse(step, "apply_rollback", ExecutionPinError::NotAtSafeBoundary);
        }
        if !self.rollbacks.contains_key(kernel) {
            let error = ExecutionPinError::NoRollbackRequest(kernel.clone());
            return self.refuse(step, "apply_rollback", error);
        }
        let Some(target) = generations.rollback_target(kernel) else {
            let error = ExecutionPinError::NoRollbackTarget(kernel.clone());
            return self.refuse(step, "apply_rollback", error);
        };
        if let Err(reason) = revalidate(&target) {
            let error = ExecutionPinError::RollbackRevalidationRefused {
                generation: target,
                reason,
            };
            return self.refuse(step, "apply_rollback", error);
        }
        let from = generations.active(kernel);
        let to = match generations.rollback_to(kernel, &target) {
            Ok(to) => to,
            Err(error) => {
                return self.refuse(
                    step,
                    "apply_rollback",
                    ExecutionPinError::Generations(error),
                );
            }
        };
        self.record(
            step,
            ExecutionPinEventKind::RollbackApplied {
                kernel: kernel.clone(),
                from,
                to: to.clone(),
            },
        )?;
        self.rollbacks.remove(kernel);
        Ok(to)
    }
}

/// The path the targeted disables `disabled` make `optimization` take, with
/// the diagnostic reason when that path is the Reference one.
///
/// `disabled` maps operator-facing names ([`Optimization::name`]) to the
/// reasons operators declared, as
/// [`TuningPolicy::disabled_optimizations`](crate::tuning_policy::TuningPolicy::disabled_optimizations)
/// declares them (owner decision F9). The rule is
/// [`ExecutionPins::select_path`]'s, read from a policy instead of from this
/// log's own disables: a disabled optimization takes the Reference path,
/// every other the optimized path. A name that is not an [`Optimization`]
/// name disables nothing here; [`validate_disabled_optimizations`] refuses it
/// at load, so a typo fails closed instead of silently disabling nothing.
pub fn select_path_under(
    optimization: Optimization,
    disabled: &BTreeMap<String, String>,
) -> (OptimizationPath, Option<&str>) {
    match disabled.get(optimization.name()) {
        Some(reason) => (OptimizationPath::Reference, Some(reason.as_str())),
        None => (OptimizationPath::Optimized, None),
    }
}

/// Refuses a targeted disable whose name [`Optimization::parse`] does not
/// know (the error names it) or whose reason is empty. Load-time validation
/// of
/// [`TuningPolicy::disabled_optimizations`](crate::tuning_policy::TuningPolicy::disabled_optimizations),
/// so a mistyped name or a reasonless disable stops the load instead of
/// silently disabling nothing.
pub fn validate_disabled_optimizations(
    disabled: &BTreeMap<String, String>,
) -> Result<(), ExecutionPinError> {
    for (name, reason) in disabled {
        Optimization::parse(name)?;
        if reason.trim().is_empty() {
            return Err(ExecutionPinError::EmptyReason);
        }
    }
    Ok(())
}

/// Checks a pin target against both registries. The first failing check names
/// the error.
fn validate_pin_target(
    generations: &GenerationRegistry,
    kernels: &KernelRegistry,
    generation: &GenerationRef,
    reason: &str,
) -> Result<(), ExecutionPinError> {
    if reason.trim().is_empty() {
        return Err(ExecutionPinError::EmptyReason);
    }
    check_kernel_known(kernels, generation.kernel())?;
    match generations.phase(generation) {
        None => Err(ExecutionPinError::UnknownGeneration(generation.clone())),
        Some(GenerationLifecycle::Revoked(_)) => {
            Err(ExecutionPinError::RevokedGeneration(generation.clone()))
        }
        Some(GenerationLifecycle::Active) => Ok(()),
        Some(phase) => Err(ExecutionPinError::NotActive {
            generation: generation.clone(),
            phase,
        }),
    }
}

/// `kernel` must have an active advertisement in the Kernel Registry.
fn check_kernel_known(
    kernels: &KernelRegistry,
    kernel: &KernelId,
) -> Result<(), ExecutionPinError> {
    if kernels.active_advertisement(kernel).is_some() {
        return Ok(());
    }
    if kernels.is_kernel_revoked(kernel) {
        Err(ExecutionPinError::RevokedKernel(kernel.clone()))
    } else {
        Err(ExecutionPinError::UnknownKernel(kernel.clone()))
    }
}
