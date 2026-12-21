//! Per-model memory quotas and reservations for concurrently managed Model
//! Instances (`multiplex-models-and-lora-adapters`, F08).
//!
//! The ledger tracks bytes per [`ModelInstanceId`] against one shared
//! budget. Each registered model reserves a guaranteed quota up front; the
//! sum of quotas never exceeds the budget, so a model that charges up to its
//! own quota can never consume bytes reserved for another model. Charges
//! beyond a model's quota are rejected, and the rejection leaves every other
//! model's charges untouched. The ledger holds accounting only; it does not
//! allocate memory (admission still goes through `MemoryManager`).

use crate::{KvCacheId, ModelInstanceId};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelInstanceQuotaError {
    ZeroBudget,
    ZeroQuota,
    AlreadyRegistered(ModelInstanceId),
    UnknownModel(ModelInstanceId),
    /// The requested quota does not fit in the budget left after existing
    /// reservations.
    ReservationExceedsBudget {
        requested: u64,
        unreserved: u64,
    },
    QuotaExceeded {
        model: ModelInstanceId,
        requested: u64,
        remaining: u64,
    },
    CreditExceedsCharge {
        model: ModelInstanceId,
        credit: u64,
        charged: u64,
    },
    /// A model with outstanding charges cannot be unregistered.
    ModelHasCharges {
        model: ModelInstanceId,
        charged: u64,
    },
    /// The model memory quota is not enabled, so there is no ledger to grow.
    QuotaDisabled,
    /// The quota ledger can only be enabled before any Model Instance exists,
    /// so every live instance is accounted for from its creation.
    InstancesPresent {
        count: usize,
    },
}

impl fmt::Display for ModelInstanceQuotaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBudget => write!(f, "model memory budget must be greater than zero"),
            Self::ZeroQuota => write!(f, "model quota must be greater than zero"),
            Self::AlreadyRegistered(model) => write!(f, "model {model:?} is already registered"),
            Self::UnknownModel(model) => write!(f, "model {model:?} is not registered"),
            Self::ReservationExceedsBudget {
                requested,
                unreserved,
            } => write!(
                f,
                "quota {requested} exceeds the {unreserved} bytes left unreserved"
            ),
            Self::QuotaExceeded {
                model,
                requested,
                remaining,
            } => write!(
                f,
                "model {model:?} requested {requested} bytes but has {remaining} left in its quota"
            ),
            Self::CreditExceedsCharge {
                model,
                credit,
                charged,
            } => write!(
                f,
                "model {model:?} credited {credit} bytes but has only {charged} charged"
            ),
            Self::ModelHasCharges { model, charged } => write!(
                f,
                "model {model:?} still has {charged} bytes charged and cannot be unregistered"
            ),
            Self::QuotaDisabled => write!(f, "the model memory quota is not enabled"),
            Self::InstancesPresent { count } => write!(
                f,
                "the model memory quota must be enabled before instances exist ({count} present)"
            ),
        }
    }
}

/// A keyed charge: bytes the ledger holds for one owned resource of a Model
/// Instance. A keyed charge is replaced, never added to, when its resource's
/// footprint changes, so the same resource cannot be charged twice.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ModelCharge {
    /// The page bytes one KV cache holds in the unified page pool.
    KvCache(KvCacheId),
    /// The summed estimated bytes of the instance's resident adapters.
    AdapterPool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct ModelAccount {
    quota_bytes: u64,
    /// Unkeyed bytes, moved by [`ModelInstanceQuotaLedger::charge`] and
    /// [`ModelInstanceQuotaLedger::credit`] (the residency charge).
    charged_bytes: u64,
    /// Keyed bytes, each set by [`ModelInstanceQuotaLedger::set_charge`].
    keyed: BTreeMap<ModelCharge, u64>,
}

impl ModelAccount {
    fn keyed_bytes(&self) -> u64 {
        self.keyed.values().sum()
    }

    fn total_bytes(&self) -> u64 {
        self.charged_bytes + self.keyed_bytes()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelInstanceQuotaLedger {
    budget_bytes: u64,
    accounts: BTreeMap<ModelInstanceId, ModelAccount>,
}

impl ModelInstanceQuotaLedger {
    pub fn new(budget_bytes: u64) -> Result<Self, ModelInstanceQuotaError> {
        if budget_bytes == 0 {
            return Err(ModelInstanceQuotaError::ZeroBudget);
        }
        Ok(Self {
            budget_bytes,
            accounts: BTreeMap::new(),
        })
    }

    /// Reserves `quota_bytes` for `model`. Fails when the quota does not fit
    /// in the budget that remains after the other models' reservations.
    pub fn register(
        &mut self,
        model: ModelInstanceId,
        quota_bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        if quota_bytes == 0 {
            return Err(ModelInstanceQuotaError::ZeroQuota);
        }
        if self.accounts.contains_key(&model) {
            return Err(ModelInstanceQuotaError::AlreadyRegistered(model));
        }
        self.can_reserve(quota_bytes)?;
        self.accounts.insert(
            model,
            ModelAccount {
                quota_bytes,
                ..ModelAccount::default()
            },
        );
        Ok(())
    }

    /// Grows `model`'s reservation by `extra_bytes` out of the unreserved
    /// budget. The headroom is what keyed charges (KV pages, adapters) draw on
    /// beyond the residency the instance was created with.
    pub fn reserve_more(
        &mut self,
        model: &ModelInstanceId,
        extra_bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        self.can_reserve(extra_bytes)?;
        let account = self.account_mut(model)?;
        account.quota_bytes += extra_bytes;
        Ok(())
    }

    /// Checks, without changing state, that a quota of `quota_bytes` fits in
    /// the budget left after the existing reservations. Zero is refused.
    pub fn can_reserve(&self, quota_bytes: u64) -> Result<(), ModelInstanceQuotaError> {
        if quota_bytes == 0 {
            return Err(ModelInstanceQuotaError::ZeroQuota);
        }
        let unreserved = self.budget_bytes - self.reserved_bytes();
        if quota_bytes > unreserved {
            return Err(ModelInstanceQuotaError::ReservationExceedsBudget {
                requested: quota_bytes,
                unreserved,
            });
        }
        Ok(())
    }

    /// Whether `model` holds a reservation in this ledger.
    pub fn is_registered(&self, model: &ModelInstanceId) -> bool {
        self.accounts.contains_key(model)
    }

    /// Charges `bytes` against `model`'s own quota. Other models' accounts
    /// are never consulted or changed.
    pub fn charge(
        &mut self,
        model: &ModelInstanceId,
        bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        let account = self.account_mut(model)?;
        let remaining = account.quota_bytes - account.total_bytes();
        if bytes > remaining {
            return Err(ModelInstanceQuotaError::QuotaExceeded {
                model: model.clone(),
                requested: bytes,
                remaining,
            });
        }
        account.charged_bytes += bytes;
        Ok(())
    }

    /// Credits back unkeyed bytes previously moved by [`Self::charge`].
    pub fn credit(
        &mut self,
        model: &ModelInstanceId,
        bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        let account = self.account_mut(model)?;
        if bytes > account.charged_bytes {
            return Err(ModelInstanceQuotaError::CreditExceedsCharge {
                model: model.clone(),
                credit: bytes,
                charged: account.charged_bytes,
            });
        }
        account.charged_bytes -= bytes;
        Ok(())
    }

    /// Sets the keyed charge `key` of `model` to `bytes`, replacing its
    /// previous value. A decrease always succeeds. An increase is refused,
    /// with nothing changed, when the instance's total would exceed its quota.
    pub fn set_charge(
        &mut self,
        model: &ModelInstanceId,
        key: ModelCharge,
        bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        self.can_set_charge(model, &key, bytes)?;
        let account = self.account_mut(model)?;
        if bytes == 0 {
            account.keyed.remove(&key);
        } else {
            account.keyed.insert(key, bytes);
        }
        Ok(())
    }

    /// Checks, without changing state, that [`Self::set_charge`] would accept
    /// `bytes` for `key`. Lets a caller refuse an admission before it commits
    /// the change the charge describes.
    pub fn can_set_charge(
        &self,
        model: &ModelInstanceId,
        key: &ModelCharge,
        bytes: u64,
    ) -> Result<(), ModelInstanceQuotaError> {
        let account = self.account(model)?;
        let previous = account.keyed.get(key).copied().unwrap_or(0);
        let others = account.total_bytes() - previous;
        let remaining = account.quota_bytes - others;
        if bytes > remaining {
            return Err(ModelInstanceQuotaError::QuotaExceeded {
                model: model.clone(),
                requested: bytes,
                remaining,
            });
        }
        Ok(())
    }

    /// Releases every byte `model` holds and its reservation, whatever it
    /// holds. Returns the bytes that were held. Used when an instance unloads:
    /// its owned resources are gone with it.
    pub fn unregister_releasing(
        &mut self,
        model: &ModelInstanceId,
    ) -> Result<u64, ModelInstanceQuotaError> {
        let held = self.account(model)?.total_bytes();
        self.accounts.remove(model);
        Ok(held)
    }

    /// Releases `model`'s reservation. Only allowed once its charges are zero,
    /// so an unload cannot leave bytes accounted to nothing.
    pub fn unregister(&mut self, model: &ModelInstanceId) -> Result<(), ModelInstanceQuotaError> {
        let charged = self.account(model)?.total_bytes();
        if charged > 0 {
            return Err(ModelInstanceQuotaError::ModelHasCharges {
                model: model.clone(),
                charged,
            });
        }
        self.accounts.remove(model);
        Ok(())
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.accounts
            .values()
            .map(|account| account.quota_bytes)
            .sum()
    }

    pub fn quota_of(&self, model: &ModelInstanceId) -> Result<u64, ModelInstanceQuotaError> {
        Ok(self.account(model)?.quota_bytes)
    }

    /// Every byte `model` holds: unkeyed charges plus all keyed charges.
    pub fn charged_of(&self, model: &ModelInstanceId) -> Result<u64, ModelInstanceQuotaError> {
        Ok(self.account(model)?.total_bytes())
    }

    /// The keyed charge `key` of `model`, zero when none is held.
    pub fn keyed_charge_of(
        &self,
        model: &ModelInstanceId,
        key: &ModelCharge,
    ) -> Result<u64, ModelInstanceQuotaError> {
        Ok(self.account(model)?.keyed.get(key).copied().unwrap_or(0))
    }

    fn account(&self, model: &ModelInstanceId) -> Result<&ModelAccount, ModelInstanceQuotaError> {
        self.accounts
            .get(model)
            .ok_or_else(|| ModelInstanceQuotaError::UnknownModel(model.clone()))
    }

    fn account_mut(
        &mut self,
        model: &ModelInstanceId,
    ) -> Result<&mut ModelAccount, ModelInstanceQuotaError> {
        self.accounts
            .get_mut(model)
            .ok_or_else(|| ModelInstanceQuotaError::UnknownModel(model.clone()))
    }
}

#[cfg(test)]
mod tests;
