//! Runtime-owned bounded adapter slots for multiplexed LoRA inference
//! (`multiplex-models-and-lora-adapters`, F06).
//!
//! One immutable base model is shared by many sessions. Each distinct
//! adapter occupies one bounded slot; the pool stores adapter accounting
//! only and never a copy of the base model. Attaching validates
//! base-model, architecture and trust compatibility through
//! [`validate_adapter_compatibility`], deduplicates an adapter already
//! resident in a slot, and hands out an [`AdapterSlotLease`] whose
//! [`AdapterSetId`] is the cache identity for KV and prefix entries.
//!
//! Isolation rules:
//! - A slot with active leases is never evicted, replaced or retired.
//! - One session composes at most one adapter; a second, different adapter
//!   on the same session is rejected as an unsupported composition.
//! - An adapter change is accepted only at a safe boundary (no active
//!   leases) and reports the adapter set whose dependent caches must be
//!   invalidated. In-flight work keeps its lease until it releases it.
//!
//! This module does not apply adapter tensors to activations; it is the
//! bounded residency and lease authority that such execution would consult.

use crate::adapter::{
    AdapterArtifact, AdapterArtifactId, AdapterBaseModelCompatibility, AdapterCacheCompatibility,
    AdapterMergePolicy, validate_adapter_compatibility,
};
use crate::{
    AdapterError, AdapterSetId, GenerationModelReference, InferenceSessionId, ModelInstanceId,
};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AdapterLeaseId(u64);

impl fmt::Display for AdapterLeaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "adapter-lease-{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdapterSlotPoolConfig {
    /// Hard bound on the number of adapter slots (must be at least 1).
    pub max_slots: usize,
    /// Optional bound on the summed estimated bytes of resident adapters.
    pub adapter_byte_budget: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdapterSlotError {
    /// Adapter validation or composition failure from the shared contract.
    Adapter(AdapterError),
    InvalidConfig {
        reason: String,
    },
    /// Every slot holds an adapter with active leases.
    SlotsExhausted {
        max_slots: usize,
    },
    ByteBudgetExceeded {
        required: u64,
        budget: u64,
    },
    /// An adapter change was requested while work still holds its lease.
    SlotBusy {
        adapter: AdapterArtifactId,
        active_leases: usize,
    },
    UnknownLease(AdapterLeaseId),
    NotResident(AdapterArtifactId),
    /// No adapter slot pool is enabled for this Model Instance.
    UnknownModel(ModelInstanceId),
    /// The Model Instance is not Ready or Idle, so it cannot take adapters.
    ModelNotServing(ModelInstanceId),
    /// The adapters resident on the Model Instance would exceed its memory
    /// quota. Nothing was attached or evicted.
    ModelQuotaExceeded {
        model: ModelInstanceId,
        required: u64,
        remaining: u64,
    },
}

impl From<AdapterError> for AdapterSlotError {
    fn from(error: AdapterError) -> Self {
        Self::Adapter(error)
    }
}

impl fmt::Display for AdapterSlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(error) => write!(f, "adapter rejected: {error}"),
            Self::InvalidConfig { reason } => write!(f, "invalid adapter slot config: {reason}"),
            Self::SlotsExhausted { max_slots } => {
                write!(f, "all {max_slots} adapter slots have active leases")
            }
            Self::ByteBudgetExceeded { required, budget } => write!(
                f,
                "adapter needs {required} bytes but the adapter byte budget is {budget}"
            ),
            Self::SlotBusy {
                adapter,
                active_leases,
            } => write!(
                f,
                "adapter {} has {active_leases} active leases and cannot change",
                adapter.name.as_str()
            ),
            Self::UnknownLease(lease) => write!(f, "unknown or already released lease {lease}"),
            Self::NotResident(adapter) => {
                write!(f, "adapter {} is not resident", adapter.name.as_str())
            }
            Self::UnknownModel(model) => {
                write!(f, "no adapter slot pool is enabled for model {model:?}")
            }
            Self::ModelNotServing(model) => {
                write!(f, "model {model:?} is not ready to serve adapters")
            }
            Self::ModelQuotaExceeded {
                model,
                required,
                remaining,
            } => write!(
                f,
                "model {model:?} needs {required} adapter bytes but has {remaining} left in its quota"
            ),
        }
    }
}

/// A session's claim on a resident adapter. Keep it until the work using
/// the adapter has completed, then pass it to [`AdapterSlotPool::release`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterSlotLease {
    pub id: AdapterLeaseId,
    pub session: InferenceSessionId,
    pub adapter: AdapterArtifactId,
    /// Cache identity: KV and prefix entries for this lease are keyed by it.
    pub adapter_set: AdapterSetId,
}

/// Reported when an idle adapter is retired so that dependent caches keyed
/// by `adapter_set` must be invalidated by the caller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterSetInvalidation {
    pub adapter: AdapterArtifactId,
    pub adapter_set: AdapterSetId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ResidentAdapter {
    id: AdapterArtifactId,
    estimated_bytes: u64,
    active_leases: usize,
    last_used: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct LeaseRecord {
    session: InferenceSessionId,
    slot: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterSlotPool {
    base_model: GenerationModelReference,
    base: AdapterBaseModelCompatibility,
    config: AdapterSlotPoolConfig,
    slots: Vec<Option<ResidentAdapter>>,
    leases: BTreeMap<AdapterLeaseId, LeaseRecord>,
    clock: u64,
    next_lease: u64,
}

impl AdapterSlotPool {
    pub fn new(
        base_model: GenerationModelReference,
        base: AdapterBaseModelCompatibility,
        config: AdapterSlotPoolConfig,
    ) -> Result<Self, AdapterSlotError> {
        if config.max_slots == 0 {
            return Err(AdapterSlotError::InvalidConfig {
                reason: "max_slots must be at least 1".into(),
            });
        }
        if config.adapter_byte_budget == Some(0) {
            return Err(AdapterSlotError::InvalidConfig {
                reason: "adapter_byte_budget must be greater than zero when set".into(),
            });
        }
        Ok(Self {
            base_model,
            base,
            config,
            slots: vec![None; config.max_slots],
            leases: BTreeMap::new(),
            clock: 0,
            next_lease: 1,
        })
    }

    /// Attaches `artifact` for `session`, reusing its slot when already
    /// resident. `estimated_bytes` is the adapter's memory estimate, as
    /// produced by `AdapterMemoryEstimate::total_bytes`.
    pub fn attach(
        &mut self,
        artifact: &AdapterArtifact,
        estimated_bytes: u64,
        session: &InferenceSessionId,
    ) -> Result<AdapterSlotLease, AdapterSlotError> {
        validate_adapter_compatibility(artifact, &self.base, None)?;
        if self.session_holds_other_adapter(session, &artifact.id) {
            return Err(AdapterError::MultipleAdaptersUnsupported.into());
        }
        self.clock += 1;
        let slot = match self.resident_slot(&artifact.id) {
            Some(slot) => slot,
            None => self.place(artifact.id.clone(), estimated_bytes)?,
        };
        let resident = self.slots[slot]
            .as_mut()
            .expect("slot index returned by resident_slot or place is occupied");
        resident.active_leases += 1;
        resident.last_used = self.clock;

        let id = AdapterLeaseId(self.next_lease);
        self.next_lease += 1;
        self.leases.insert(
            id,
            LeaseRecord {
                session: session.clone(),
                slot,
            },
        );
        Ok(AdapterSlotLease {
            id,
            session: session.clone(),
            adapter: artifact.id.clone(),
            adapter_set: AdapterSetId::from_adapters([artifact.id.clone()]),
        })
    }

    /// Releases a lease. Call only once the work using it has completed.
    pub fn release(&mut self, lease: AdapterLeaseId) -> Result<(), AdapterSlotError> {
        let record = self
            .leases
            .remove(&lease)
            .ok_or(AdapterSlotError::UnknownLease(lease))?;
        let resident = self.slots[record.slot]
            .as_mut()
            .expect("a live lease always points at an occupied slot");
        resident.active_leases -= 1;
        Ok(())
    }

    /// Retires an idle resident adapter, freeing its slot. Rejected while any
    /// lease on it is active. On success the returned invalidation names the
    /// adapter set whose KV and prefix cache entries must be dropped.
    pub fn retire(
        &mut self,
        adapter: &AdapterArtifactId,
    ) -> Result<AdapterSetInvalidation, AdapterSlotError> {
        let slot = self
            .resident_slot(adapter)
            .ok_or_else(|| AdapterSlotError::NotResident(adapter.clone()))?;
        let active = self.slots[slot]
            .as_ref()
            .map(|resident| resident.active_leases)
            .unwrap_or_default();
        if active > 0 {
            return Err(AdapterSlotError::SlotBusy {
                adapter: adapter.clone(),
                active_leases: active,
            });
        }
        self.slots[slot] = None;
        Ok(AdapterSetInvalidation {
            adapter: adapter.clone(),
            adapter_set: AdapterSetId::from_adapters([adapter.clone()]),
        })
    }

    /// Cache compatibility identity for work running under `lease`.
    pub fn cache_compatibility(
        &self,
        lease: &AdapterSlotLease,
        merge_policy: AdapterMergePolicy,
    ) -> AdapterCacheCompatibility {
        AdapterCacheCompatibility {
            base_model: self.base_model.clone(),
            adapter_set: lease.adapter_set.clone(),
            merge_policy,
        }
    }

    pub fn is_resident(&self, adapter: &AdapterArtifactId) -> bool {
        self.resident_slot(adapter).is_some()
    }

    pub fn resident_count(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Summed estimated bytes of resident adapters. The base model is not
    /// counted: it is shared and owned by its Model Instance.
    pub fn resident_bytes(&self) -> u64 {
        self.slots
            .iter()
            .flatten()
            .map(|resident| resident.estimated_bytes)
            .sum()
    }

    pub fn active_lease_count(&self) -> usize {
        self.leases.len()
    }

    pub fn leases_on(&self, adapter: &AdapterArtifactId) -> usize {
        self.slots
            .iter()
            .flatten()
            .find(|resident| &resident.id == adapter)
            .map(|resident| resident.active_leases)
            .unwrap_or_default()
    }

    fn resident_slot(&self, adapter: &AdapterArtifactId) -> Option<usize> {
        self.slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|resident| &resident.id == adapter)
        })
    }

    fn session_holds_other_adapter(
        &self,
        session: &InferenceSessionId,
        adapter: &AdapterArtifactId,
    ) -> bool {
        self.leases.values().any(|record| {
            &record.session == session
                && self.slots[record.slot]
                    .as_ref()
                    .is_some_and(|resident| &resident.id != adapter)
        })
    }

    /// Places a new adapter, evicting least-recently-used idle adapters as
    /// needed to satisfy both the slot bound and the byte budget.
    fn place(
        &mut self,
        id: AdapterArtifactId,
        estimated_bytes: u64,
    ) -> Result<usize, AdapterSlotError> {
        if let Some(budget) = self.config.adapter_byte_budget
            && estimated_bytes > budget
        {
            return Err(AdapterSlotError::ByteBudgetExceeded {
                required: estimated_bytes,
                budget,
            });
        }
        loop {
            let free = self.slots.iter().position(Option::is_none);
            let within_budget = self.config.adapter_byte_budget.is_none_or(|budget| {
                self.resident_bytes().saturating_add(estimated_bytes) <= budget
            });
            if let (Some(slot), true) = (free, within_budget) {
                self.slots[slot] = Some(ResidentAdapter {
                    id,
                    estimated_bytes,
                    active_leases: 0,
                    last_used: self.clock,
                });
                return Ok(slot);
            }
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(index, slot)| {
                    slot.as_ref()
                        .filter(|resident| resident.active_leases == 0)
                        .map(|resident| (resident.last_used, index))
                })
                .min();
            match victim {
                Some((_, index)) => self.slots[index] = None,
                None if free.is_none() => {
                    return Err(AdapterSlotError::SlotsExhausted {
                        max_slots: self.config.max_slots,
                    });
                }
                None => {
                    return Err(AdapterSlotError::ByteBudgetExceeded {
                        required: estimated_bytes,
                        budget: self.config.adapter_byte_budget.unwrap_or_default(),
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
