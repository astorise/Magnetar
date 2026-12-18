//! Runtime-side overlap scheduling contract (E03,
//! `overlap-scheduling-and-batch-replay`).
//!
//! A bounded two-stage pipeline: the metadata for step N+1 is prepared as an
//! immutable generation while step N is in flight. Step N+1 may only be
//! submitted after step N reaches its completion barrier. Cancellation and
//! failure withhold dependent submissions, and the in-flight step keeps its
//! resources (leases) retained until its completion or failure is resolved.
//!
//! The pipeline owns sequencing, dependencies, fences and trace evidence only.
//! It holds no Provider, Device or native handle, and it does not itself
//! execute device work: the caller reports completion or failure for the step
//! it submitted. The pipeline is therefore a Runtime-side contract that can be
//! exercised on the Reference CPU; it is not evidence of device overlap.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

/// Identifies one schedule step. Steps are issued in strictly increasing order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StepId(u64);

impl StepId {
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for StepId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "step-{}", self.0)
    }
}

/// Immutable metadata generation for one step. There is no mutator: once a
/// generation is installed, its contents cannot change while it is shared.
#[derive(Debug, Eq, PartialEq)]
pub struct MetadataGeneration<M> {
    step: StepId,
    metadata: M,
}

impl<M> MetadataGeneration<M> {
    pub fn step(&self) -> StepId {
        self.step
    }

    pub fn metadata(&self) -> &M {
        &self.metadata
    }
}

/// A step handed to the caller for execution. Outputs must be attributed to
/// `step`, and completion must be reported with the same identity.
#[derive(Debug)]
pub struct Submission<M> {
    step: StepId,
    generation: Arc<MetadataGeneration<M>>,
}

impl<M> Submission<M> {
    pub fn step(&self) -> StepId {
        self.step
    }

    pub fn metadata(&self) -> &M {
        self.generation.metadata()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlapEventKind {
    PrepareStarted,
    PrepareCompleted,
    Submitted,
    Completed,
    Failed,
    /// A prepared generation was discarded without being submitted.
    Withheld,
    Cancelled,
}

/// One trace record. `sequence` totally orders events within a pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverlapEvent {
    pub sequence: u64,
    pub step: Option<StepId>,
    pub kind: OverlapEventKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OverlapError {
    /// The pipeline was cancelled; no further submissions are accepted.
    Cancelled,
    /// A failed completion has not been resolved; submissions are withheld.
    FenceActive { failed_step: StepId },
    /// The previous step has not reached its completion barrier.
    InFlight { step: StepId },
    /// Preparation buffer bound reached: one prepared and one reserved
    /// generation at most.
    BufferFull,
    /// Submit was requested with no prepared generation.
    NotPrepared,
    /// Completion or failure was reported for a step that is not in flight.
    NotInFlight { step: StepId },
    /// `complete_prepare` was called for a step that was not reserved.
    PrepareNotReserved { step: StepId },
    /// `resolve_failure` was called with no failure to resolve.
    NoFailure,
}

impl fmt::Display for OverlapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("overlap pipeline is cancelled"),
            Self::FenceActive { failed_step } => {
                write!(
                    f,
                    "submissions are fenced by unresolved failure of {failed_step}"
                )
            }
            Self::InFlight { step } => write!(f, "{step} has not reached its completion barrier"),
            Self::BufferFull => f.write_str("preparation buffer is full"),
            Self::NotPrepared => f.write_str("no prepared metadata generation to submit"),
            Self::NotInFlight { step } => write!(f, "{step} is not in flight"),
            Self::PrepareNotReserved { step } => {
                write!(f, "{step} was not reserved for preparation")
            }
            Self::NoFailure => f.write_str("no failure to resolve"),
        }
    }
}

impl std::error::Error for OverlapError {}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Fence {
    failed_step: StepId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Prepared<M> {
    generation: Arc<MetadataGeneration<M>>,
}

/// Two-stage overlap pipeline over metadata type `M`.
///
/// Resident state is bounded: at most one step in flight, and at most one
/// step being prepared or prepared-and-waiting at a time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlapPipeline<M> {
    next_step: u64,
    preparing: Option<StepId>,
    prepared: Option<Prepared<M>>,
    in_flight: Option<StepId>,
    retained: BTreeSet<StepId>,
    fence: Option<Fence>,
    cancelled: bool,
    sequence: u64,
    events: Vec<OverlapEvent>,
}

impl<M> Default for OverlapPipeline<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> OverlapPipeline<M> {
    pub fn new() -> Self {
        Self {
            next_step: 0,
            preparing: None,
            prepared: None,
            in_flight: None,
            retained: BTreeSet::new(),
            fence: None,
            cancelled: false,
            sequence: 0,
            events: Vec::new(),
        }
    }

    pub fn in_flight(&self) -> Option<StepId> {
        self.in_flight
    }

    pub fn prepared_step(&self) -> Option<StepId> {
        self.prepared
            .as_ref()
            .map(|prepared| prepared.generation.step())
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn failure(&self) -> Option<StepId> {
        self.fence.as_ref().map(|fence| fence.failed_step)
    }

    /// Steps whose resources remain protected (in flight, or failed and not
    /// yet resolved).
    pub fn retained_steps(&self) -> impl Iterator<Item = StepId> + '_ {
        self.retained.iter().copied()
    }

    pub fn is_retained(&self, step: StepId) -> bool {
        self.retained.contains(&step)
    }

    pub fn events(&self) -> &[OverlapEvent] {
        &self.events
    }

    /// True when some step's successor was being prepared while that step was
    /// in flight: a `PrepareStarted` for step N+1 lies strictly between the
    /// `Submitted` and `Completed` events of step N.
    pub fn overlap_observed(&self) -> bool {
        self.events.iter().any(|submitted| {
            let (OverlapEventKind::Submitted, Some(step)) = (submitted.kind, submitted.step) else {
                return false;
            };
            let Some(completed) = self.events.iter().find(|event| {
                event.kind == OverlapEventKind::Completed
                    && event.step == Some(step)
                    && event.sequence > submitted.sequence
            }) else {
                return false;
            };
            self.events.iter().any(|event| {
                event.kind == OverlapEventKind::PrepareStarted
                    && event.step == Some(StepId(step.value() + 1))
                    && event.sequence > submitted.sequence
                    && event.sequence < completed.sequence
            })
        })
    }

    /// Reserves the next step for preparation. Allowed while a step is in
    /// flight: this is the overlap.
    pub fn begin_prepare(&mut self) -> Result<StepId, OverlapError> {
        self.ensure_not_cancelled()?;
        self.ensure_not_fenced()?;
        if self.preparing.is_some() || self.prepared.is_some() {
            return Err(OverlapError::BufferFull);
        }
        let step = StepId(self.next_step);
        self.next_step += 1;
        self.preparing = Some(step);
        self.record(Some(step), OverlapEventKind::PrepareStarted);
        Ok(step)
    }

    /// Installs the immutable metadata generation for a reserved step.
    /// If the pipeline was cancelled or fenced while preparing, the generation
    /// is withheld instead of becoming submittable.
    pub fn complete_prepare(&mut self, step: StepId, metadata: M) -> Result<(), OverlapError> {
        if self.preparing != Some(step) {
            return Err(OverlapError::PrepareNotReserved { step });
        }
        self.preparing = None;
        if self.cancelled {
            self.record(Some(step), OverlapEventKind::Withheld);
            return Err(OverlapError::Cancelled);
        }
        if let Some(fence) = &self.fence {
            let failed_step = fence.failed_step;
            self.record(Some(step), OverlapEventKind::Withheld);
            return Err(OverlapError::FenceActive { failed_step });
        }
        let generation = Arc::new(MetadataGeneration { step, metadata });
        self.prepared = Some(Prepared { generation });
        self.record(Some(step), OverlapEventKind::PrepareCompleted);
        Ok(())
    }

    /// Submits the prepared step. Requires the previous step to have reached
    /// its completion barrier, and withholds the step if the pipeline is
    /// cancelled or fenced.
    pub fn submit(&mut self) -> Result<Submission<M>, OverlapError> {
        if self.cancelled {
            self.withhold_prepared();
            return Err(OverlapError::Cancelled);
        }
        if let Some(fence) = &self.fence {
            let failed_step = fence.failed_step;
            self.withhold_prepared();
            return Err(OverlapError::FenceActive { failed_step });
        }
        if let Some(step) = self.in_flight {
            return Err(OverlapError::InFlight { step });
        }
        let Some(prepared) = self.prepared.take() else {
            return Err(OverlapError::NotPrepared);
        };
        let step = prepared.generation.step();
        self.in_flight = Some(step);
        self.retained.insert(step);
        self.record(Some(step), OverlapEventKind::Submitted);
        Ok(Submission {
            step,
            generation: prepared.generation,
        })
    }

    /// Completion barrier for the in-flight step. Releases its retained
    /// resources.
    pub fn complete(&mut self, step: StepId) -> Result<(), OverlapError> {
        if self.in_flight != Some(step) {
            return Err(OverlapError::NotInFlight { step });
        }
        self.in_flight = None;
        self.retained.remove(&step);
        self.record(Some(step), OverlapEventKind::Completed);
        Ok(())
    }

    /// Records a failed completion. Fences further submissions, discards any
    /// prepared successor, and keeps the failed step's resources retained
    /// until `resolve_failure`.
    pub fn fail(&mut self, step: StepId) -> Result<(), OverlapError> {
        if self.in_flight != Some(step) {
            return Err(OverlapError::NotInFlight { step });
        }
        self.in_flight = None;
        self.fence = Some(Fence { failed_step: step });
        self.withhold_prepared();
        self.record(Some(step), OverlapEventKind::Failed);
        Ok(())
    }

    /// Clears the failure fence and releases the failed step's retained
    /// resources. Returns the steps released.
    pub fn resolve_failure(&mut self) -> Result<Vec<StepId>, OverlapError> {
        let Some(fence) = self.fence.take() else {
            return Err(OverlapError::NoFailure);
        };
        self.retained.remove(&fence.failed_step);
        Ok(vec![fence.failed_step])
    }

    /// Stops future submissions. A step already in flight keeps its retained
    /// resources until its completion or failure is reported.
    pub fn cancel(&mut self) {
        if self.cancelled {
            return;
        }
        self.cancelled = true;
        self.withhold_prepared();
        self.record(self.in_flight, OverlapEventKind::Cancelled);
    }

    fn ensure_not_cancelled(&self) -> Result<(), OverlapError> {
        if self.cancelled {
            Err(OverlapError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn ensure_not_fenced(&self) -> Result<(), OverlapError> {
        match &self.fence {
            Some(fence) => Err(OverlapError::FenceActive {
                failed_step: fence.failed_step,
            }),
            None => Ok(()),
        }
    }

    /// Discards a prepared but not yet submitted successor, for example when
    /// its operation was cancelled before submission. Returns the discarded
    /// step, if one was prepared.
    pub fn discard_prepared(&mut self) -> Option<StepId> {
        let step = self.prepared_step();
        self.withhold_prepared();
        step
    }

    fn withhold_prepared(&mut self) {
        if let Some(prepared) = self.prepared.take() {
            let step = prepared.generation.step();
            self.record(Some(step), OverlapEventKind::Withheld);
        }
    }

    fn record(&mut self, step: Option<StepId>, kind: OverlapEventKind) {
        self.events.push(OverlapEvent {
            sequence: self.sequence,
            step,
            kind,
        });
        self.sequence += 1;
    }
}

pub mod serving_pipeline;

#[cfg(test)]
mod tests;
