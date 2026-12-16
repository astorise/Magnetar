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

use crate::ModelInstanceId;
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
            Self::InstancesPresent { count } => write!(
                f,
                "the model memory quota must be enabled before instances exist ({count} present)"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ModelAccount {
    quota_bytes: u64,
    charged_bytes: u64,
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
                charged_bytes: 0,
            },
        );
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
        let remaining = account.quota_bytes - account.charged_bytes;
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

    /// Releases `model`'s reservation. Only allowed once its charges are zero,
    /// so an unload cannot leave bytes accounted to nothing.
    pub fn unregister(&mut self, model: &ModelInstanceId) -> Result<(), ModelInstanceQuotaError> {
        let charged = self.account(model)?.charged_bytes;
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

    pub fn charged_of(&self, model: &ModelInstanceId) -> Result<u64, ModelInstanceQuotaError> {
        Ok(self.account(model)?.charged_bytes)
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
