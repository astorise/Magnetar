//! Explicit warmup state per Model Instance and model-bound cache identities
//! (`multiplex-models-and-lora-adapters`, F08, task 3.1).
//!
//! Two concerns, both standalone (not yet wired into `ModelInstanceManager`):
//!
//! - [`ModelWarmupTracker`] holds one explicit state machine per registered
//!   Model Instance: `Cold -> Warming -> Ready`, with `Warming -> Failed` and a
//!   retry from `Failed`. A model is served only in `Ready`. Each model has its
//!   own record, so warming, failing or invalidating one model never changes
//!   another model's state.
//! - [`ModelBoundIdentity`] names the kernel-compatibility and cache scope of
//!   one Model Instance at one generation. It always includes the Model
//!   Instance id, so two models that share an artifact digest and a kernel
//!   profile still get different cache scopes. Invalidating a model bumps its
//!   generation, which makes every identity issued before the reload stale.
//!
//! The clock is injected through [`WarmupClock`]. Warmup latency is therefore
//! the difference of two clock readings the caller controls. No real model is
//! loaded here, so no warmup latency is measured by this module; the timing
//! tests use [`ManualWarmupClock`] and prove only the arithmetic of the state
//! machine.

use crate::ModelInstanceId;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Source of millisecond timestamps for warmup bookkeeping.
pub trait WarmupClock {
    fn now_millis(&self) -> u64;
}

/// A clock that only moves when the test advances it. Clones share the same
/// time, so a test can keep one handle while the tracker owns another.
#[derive(Clone, Debug, Default)]
pub struct ManualWarmupClock {
    now: Arc<AtomicU64>,
}

impl ManualWarmupClock {
    pub fn new(start_millis: u64) -> Self {
        Self {
            now: Arc::new(AtomicU64::new(start_millis)),
        }
    }

    pub fn advance(&self, millis: u64) {
        self.now.fetch_add(millis, Ordering::SeqCst);
    }
}

impl WarmupClock for ManualWarmupClock {
    fn now_millis(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }
}

/// A type-erased, shared clock. `ModelInstanceManager` holds its tracker as
/// a plain field, so the clock must be `Clone`, `Debug`, `Eq`. Two handles
/// are equal only when they share one clock.
#[derive(Clone)]
pub struct SharedWarmupClock(Arc<dyn WarmupClock>);

impl SharedWarmupClock {
    pub fn new(clock: impl WarmupClock + 'static) -> Self {
        Self(Arc::new(clock))
    }
}

impl WarmupClock for SharedWarmupClock {
    fn now_millis(&self) -> u64 {
        self.0.now_millis()
    }
}

impl fmt::Debug for SharedWarmupClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedWarmupClock")
    }
}

impl PartialEq for SharedWarmupClock {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for SharedWarmupClock {}

/// Warmup state of one Model Instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelWarmupState {
    Cold,
    Warming {
        started_at_millis: u64,
    },
    Ready {
        warmed_at_millis: u64,
        warmup_millis: u64,
    },
    Failed {
        reason: String,
        failed_at_millis: u64,
    },
}

impl ModelWarmupState {
    /// Stable name of the state, for error messages and comparisons.
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warming { .. } => "warming",
            Self::Ready { .. } => "ready",
            Self::Failed { .. } => "failed",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelWarmupError {
    UnknownModel(ModelInstanceId),
    AlreadyRegistered(ModelInstanceId),
    /// The requested transition does not start from the model's current state.
    InvalidTransition {
        model: ModelInstanceId,
        from: &'static str,
        action: &'static str,
    },
    /// The model is not Ready, so it may not serve.
    NotReady {
        model: ModelInstanceId,
        state: &'static str,
    },
    EmptyIdentityField(&'static str),
    /// Warmup tracking is off, so there is no tracker to query.
    TrackingDisabled,
    /// Warmup tracking is already on.
    TrackingAlreadyEnabled,
    /// Warmup tracking can only be enabled before any Model Instance exists,
    /// so every live instance has a record from its creation.
    InstancesPresent {
        count: usize,
    },
}

impl fmt::Display for ModelWarmupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModel(model) => write!(f, "model {model} has no warmup record"),
            Self::AlreadyRegistered(model) => write!(f, "model {model} is already registered"),
            Self::TrackingDisabled => write!(f, "warmup tracking is not enabled"),
            Self::TrackingAlreadyEnabled => write!(f, "warmup tracking is already enabled"),
            Self::InstancesPresent { count } => {
                write!(
                    f,
                    "warmup tracking must be enabled before instances exist ({count} present)"
                )
            }
            Self::InvalidTransition {
                model,
                from,
                action,
            } => write!(f, "model {model} cannot {action} from state {from}"),
            Self::NotReady { model, state } => {
                write!(f, "model {model} is {state}, not ready to serve")
            }
            Self::EmptyIdentityField(field) => write!(f, "identity field {field} is empty"),
        }
    }
}

/// The token of one warmup attempt. `begin` issues it and `complete` and
/// `fail` must present it, so an operation that began before an
/// invalidation cannot finish a later attempt's warmup.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WarmupAttempt(u64);

#[derive(Clone, Debug, Eq, PartialEq)]
struct ModelWarmupRecord {
    state: ModelWarmupState,
    generation: u64,
    /// Token of the current attempt: the last one issued for this model.
    attempts: u64,
}

/// One warmup state machine per registered Model Instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelWarmupTracker<C: WarmupClock> {
    clock: C,
    records: BTreeMap<ModelInstanceId, ModelWarmupRecord>,
    /// The (next generation, attempts) of unregistered models, so a model
    /// registered again under the same id never repeats an identity or an
    /// attempt token issued before its removal.
    retired: BTreeMap<ModelInstanceId, (u64, u64)>,
    /// The last attempt token issued by this tracker, across all models. Tokens
    /// are drawn from this one counter, so a token issued for one model can
    /// never equal the current token of another model.
    last_attempt: u64,
}

impl<C: WarmupClock> ModelWarmupTracker<C> {
    pub fn new(clock: C) -> Self {
        Self {
            clock,
            records: BTreeMap::new(),
            retired: BTreeMap::new(),
            last_attempt: 0,
        }
    }

    /// Registers `model` in `Cold` at generation 0.
    pub fn register(&mut self, model: &ModelInstanceId) -> Result<(), ModelWarmupError> {
        if self.records.contains_key(model) {
            return Err(ModelWarmupError::AlreadyRegistered(model.clone()));
        }
        let (generation, attempts) = self.retired.remove(model).unwrap_or((0, 0));
        self.records.insert(
            model.clone(),
            ModelWarmupRecord {
                state: ModelWarmupState::Cold,
                generation,
                attempts,
            },
        );
        Ok(())
    }

    /// Removes `model`'s record. Its identities stop being current.
    pub fn unregister(&mut self, model: &ModelInstanceId) -> Result<(), ModelWarmupError> {
        let record = self
            .records
            .remove(model)
            .ok_or_else(|| ModelWarmupError::UnknownModel(model.clone()))?;
        self.retired
            .insert(model.clone(), (record.generation + 1, record.attempts));
        Ok(())
    }

    /// `Cold` or `Failed` -> `Warming`.
    pub fn begin(&mut self, model: &ModelInstanceId) -> Result<WarmupAttempt, ModelWarmupError> {
        let now = self.clock.now_millis();
        let token = self.last_attempt + 1;
        let record = self.record_mut(model)?;
        match record.state {
            ModelWarmupState::Cold | ModelWarmupState::Failed { .. } => {
                record.state = ModelWarmupState::Warming {
                    started_at_millis: now,
                };
                record.attempts = token;
            }
            ref other => return Err(invalid(model, other, "begin warmup")),
        }
        self.last_attempt = token;
        Ok(WarmupAttempt(token))
    }

    /// `Warming` -> `Ready`. The warmup duration is the clock difference since
    /// [`Self::begin`].
    pub fn complete(
        &mut self,
        model: &ModelInstanceId,
        attempt: WarmupAttempt,
    ) -> Result<u64, ModelWarmupError> {
        let now = self.clock.now_millis();
        let record = self.record_mut(model)?;
        match record.state {
            ModelWarmupState::Warming { .. } if attempt.0 != record.attempts => {
                Err(invalid(model, &record.state, "complete a stale warmup"))
            }
            ModelWarmupState::Warming { started_at_millis } => {
                let warmup_millis = now.saturating_sub(started_at_millis);
                record.state = ModelWarmupState::Ready {
                    warmed_at_millis: now,
                    warmup_millis,
                };
                Ok(warmup_millis)
            }
            ref other => Err(invalid(model, other, "complete warmup")),
        }
    }

    /// `Warming` -> `Failed`, with a reason kept for the caller to report.
    pub fn fail(
        &mut self,
        model: &ModelInstanceId,
        attempt: WarmupAttempt,
        reason: impl Into<String>,
    ) -> Result<(), ModelWarmupError> {
        let now = self.clock.now_millis();
        let record = self.record_mut(model)?;
        match record.state {
            ModelWarmupState::Warming { .. } if attempt.0 != record.attempts => {
                Err(invalid(model, &record.state, "fail a stale warmup"))
            }
            ModelWarmupState::Warming { .. } => {
                record.state = ModelWarmupState::Failed {
                    reason: reason.into(),
                    failed_at_millis: now,
                };
                Ok(())
            }
            ref other => Err(invalid(model, other, "fail warmup")),
        }
    }

    /// Any state -> `Cold`, and the generation advances. Called on unload or
    /// reload. A warmup still in flight then cannot complete: its `complete`
    /// is refused because the model is `Cold`.
    pub fn invalidate(&mut self, model: &ModelInstanceId) -> Result<u64, ModelWarmupError> {
        let record = self.record_mut(model)?;
        record.state = ModelWarmupState::Cold;
        record.generation += 1;
        Ok(record.generation)
    }

    /// Advances the generation without changing the warmup state. Called when
    /// the model's semantics change in place (adapter activation, a semantic
    /// mutation): identities issued before it stop being current and new ones
    /// scope fresh cache entries, while the loaded model stays `Ready`.
    pub fn advance_generation(&mut self, model: &ModelInstanceId) -> Result<u64, ModelWarmupError> {
        let record = self.record_mut(model)?;
        record.generation += 1;
        Ok(record.generation)
    }

    /// Accepts serving only in `Ready`.
    pub fn require_ready(&self, model: &ModelInstanceId) -> Result<(), ModelWarmupError> {
        match self.state(model)? {
            ModelWarmupState::Ready { .. } => Ok(()),
            other => Err(ModelWarmupError::NotReady {
                model: model.clone(),
                state: other.kind(),
            }),
        }
    }

    pub fn state(&self, model: &ModelInstanceId) -> Result<&ModelWarmupState, ModelWarmupError> {
        self.records
            .get(model)
            .map(|record| &record.state)
            .ok_or_else(|| ModelWarmupError::UnknownModel(model.clone()))
    }

    pub fn generation(&self, model: &ModelInstanceId) -> Result<u64, ModelWarmupError> {
        self.records
            .get(model)
            .map(|record| record.generation)
            .ok_or_else(|| ModelWarmupError::UnknownModel(model.clone()))
    }

    /// The identity of `model` at its current generation.
    pub fn identity(
        &self,
        model: &ModelInstanceId,
        artifact_digest: &str,
        kernel_profile: &str,
    ) -> Result<ModelBoundIdentity, ModelWarmupError> {
        let generation = self.generation(model)?;
        ModelBoundIdentity::new(model.clone(), generation, artifact_digest, kernel_profile)
    }

    pub fn is_current(&self, identity: &ModelBoundIdentity) -> bool {
        self.generation(&identity.model)
            .is_ok_and(|generation| generation == identity.generation)
    }

    fn record_mut(
        &mut self,
        model: &ModelInstanceId,
    ) -> Result<&mut ModelWarmupRecord, ModelWarmupError> {
        self.records
            .get_mut(model)
            .ok_or_else(|| ModelWarmupError::UnknownModel(model.clone()))
    }
}

fn invalid(
    model: &ModelInstanceId,
    from: &ModelWarmupState,
    action: &'static str,
) -> ModelWarmupError {
    ModelWarmupError::InvalidTransition {
        model: model.clone(),
        from: from.kind(),
        action,
    }
}

/// Kernel-compatibility and cache scope of one Model Instance at one
/// generation. Fields are private so that the scope string is always derived
/// from all of them.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelBoundIdentity {
    model: ModelInstanceId,
    generation: u64,
    artifact_digest: String,
    kernel_profile: String,
}

impl ModelBoundIdentity {
    pub fn new(
        model: ModelInstanceId,
        generation: u64,
        artifact_digest: impl Into<String>,
        kernel_profile: impl Into<String>,
    ) -> Result<Self, ModelWarmupError> {
        let artifact_digest = artifact_digest.into();
        let kernel_profile = kernel_profile.into();
        if artifact_digest.is_empty() {
            return Err(ModelWarmupError::EmptyIdentityField("artifact_digest"));
        }
        if kernel_profile.is_empty() {
            return Err(ModelWarmupError::EmptyIdentityField("kernel_profile"));
        }
        Ok(Self {
            model,
            generation,
            artifact_digest,
            kernel_profile,
        })
    }

    pub fn model(&self) -> &ModelInstanceId {
        &self.model
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The cache key for KV and prefix entries computed under this identity.
    /// Every field is length-prefixed so that distinct field sets never encode
    /// alike, and the model id comes first so two models never share a scope.
    pub fn cache_scope(&self) -> String {
        let model = self.model.as_str();
        format!(
            "model:{}:{model}|gen:{}|artifact:{}:{}|kernel:{}:{}",
            model.len(),
            self.generation,
            self.artifact_digest.len(),
            self.artifact_digest,
            self.kernel_profile.len(),
            self.kernel_profile,
        )
    }
}

#[cfg(test)]
mod tests;
