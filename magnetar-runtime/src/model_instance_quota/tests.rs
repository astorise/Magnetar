//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::adapter::tests::artifact;
use crate::tests::sealed_creation_definition;
use crate::{
    AdapterSetId, KvCacheId, ModelInstanceError, ModelInstanceManager, ModelInstanceReloadRequest,
    PrefixCacheEntryId,
};
use std::collections::BTreeSet;

fn model(name: &str) -> ModelInstanceId {
    ModelInstanceId::new(name).unwrap()
}

#[test]
fn quotas_cannot_oversubscribe_the_budget() {
    let mut ledger = ModelInstanceQuotaLedger::new(100).unwrap();
    ledger.register(model("model-a"), 60).unwrap();

    assert_eq!(
        ledger.register(model("model-b"), 50),
        Err(ModelInstanceQuotaError::ReservationExceedsBudget {
            requested: 50,
            unreserved: 40,
        })
    );
    ledger.register(model("model-b"), 40).unwrap();
    assert_eq!(ledger.reserved_bytes(), 100);
}

#[test]
fn charge_is_bounded_by_the_model_own_quota() {
    let mut ledger = ModelInstanceQuotaLedger::new(100).unwrap();
    let a = model("model-a");
    let b = model("model-b");
    ledger.register(a.clone(), 50).unwrap();
    ledger.register(b.clone(), 50).unwrap();

    ledger.charge(&a, 50).unwrap();
    assert_eq!(
        ledger.charge(&a, 1),
        Err(ModelInstanceQuotaError::QuotaExceeded {
            model: a.clone(),
            requested: 1,
            remaining: 0,
        })
    );
    // A's overrun left B's reservation untouched and still fully available.
    assert_eq!(ledger.charged_of(&b), Ok(0));
    ledger.charge(&b, 50).unwrap();
    assert_eq!(ledger.charged_of(&a), Ok(50));
}

#[test]
fn credit_and_unregister_require_matching_charges() {
    let mut ledger = ModelInstanceQuotaLedger::new(100).unwrap();
    let a = model("model-a");
    ledger.register(a.clone(), 50).unwrap();
    ledger.charge(&a, 20).unwrap();

    assert_eq!(
        ledger.unregister(&a),
        Err(ModelInstanceQuotaError::ModelHasCharges {
            model: a.clone(),
            charged: 20,
        })
    );
    assert!(matches!(
        ledger.credit(&a, 21),
        Err(ModelInstanceQuotaError::CreditExceedsCharge { .. })
    ));
    ledger.credit(&a, 20).unwrap();
    ledger.unregister(&a).unwrap();
    assert_eq!(
        ledger.charge(&a, 1),
        Err(ModelInstanceQuotaError::UnknownModel(a))
    );
}

#[test]
fn invalid_budget_and_quota_are_rejected() {
    assert_eq!(
        ModelInstanceQuotaLedger::new(0),
        Err(ModelInstanceQuotaError::ZeroBudget)
    );
    let mut ledger = ModelInstanceQuotaLedger::new(10).unwrap();
    assert_eq!(
        ledger.register(model("model-a"), 0),
        Err(ModelInstanceQuotaError::ZeroQuota)
    );
    ledger.register(model("model-a"), 5).unwrap();
    assert_eq!(
        ledger.register(model("model-a"), 5),
        Err(ModelInstanceQuotaError::AlreadyRegistered(model("model-a")))
    );
}

/// Reloading one model, or changing its adapter generation, invalidates only
/// that model's dependent caches; a co-resident model keeps its definition,
/// readiness and lifecycle unchanged.
#[test]
fn reload_and_adapter_change_on_one_model_leave_other_models_intact() {
    let mut manager = ModelInstanceManager::new();
    let mut def_a = sealed_creation_definition();
    def_a
        .usage
        .kv_cache_dependencies
        .insert(KvCacheId::new("kv-a").unwrap());
    def_a
        .usage
        .prefix_cache_dependencies
        .insert(PrefixCacheEntryId::new("prefix-a").unwrap());
    let mut def_b = sealed_creation_definition();
    def_b
        .usage
        .kv_cache_dependencies
        .insert(KvCacheId::new("kv-b").unwrap());
    def_b
        .usage
        .prefix_cache_dependencies
        .insert(PrefixCacheEntryId::new("prefix-b").unwrap());
    let a = manager.create(def_a).unwrap();
    let b = manager.create(def_b).unwrap();
    let b_before = manager.instance(&b).unwrap().clone();
    // Reload is reached from a failed instance, the recovery path that
    // `unload` accepts without a live provider.
    manager
        .fail_instance(&a, ModelInstanceError::ModelInstanceFailed)
        .unwrap();

    let adapter = artifact();
    let report = manager
        .activate_adapters(
            &a,
            AdapterSetId::from_adapters([adapter.id.clone()]),
            "session:s1",
            false,
        )
        .unwrap();

    assert_eq!(
        report.kv_caches,
        BTreeSet::from([KvCacheId::new("kv-a").unwrap()])
    );
    assert_eq!(
        report.prefix_entries,
        BTreeSet::from([PrefixCacheEntryId::new("prefix-a").unwrap()])
    );
    assert_eq!(manager.instance(&b).unwrap(), &b_before);
    assert_eq!(
        manager.instance(&a).unwrap().definition().mutation_version,
        1
    );

    manager
        .reload(
            &a,
            ModelInstanceReloadRequest {
                replacement: sealed_creation_definition(),
                migrate_sessions: false,
                allow_active_semantic_mutation: false,
            },
        )
        .unwrap();

    assert_eq!(manager.instance(&b).unwrap(), &b_before);
}
