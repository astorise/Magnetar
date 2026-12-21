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

fn kv(name: &str) -> ModelCharge {
    ModelCharge::KvCache(KvCacheId::new(name).unwrap())
}

#[test]
fn a_keyed_charge_is_replaced_not_added_so_a_resource_is_charged_once() {
    let a = model("model-a");
    let mut ledger = ModelInstanceQuotaLedger::new(1000).unwrap();
    ledger.register(a.clone(), 100).unwrap();

    ledger.set_charge(&a, kv("cache-1"), 40).unwrap();
    ledger.set_charge(&a, kv("cache-1"), 40).unwrap();
    assert_eq!(
        ledger.charged_of(&a),
        Ok(40),
        "the same value twice is one charge"
    );

    ledger.set_charge(&a, kv("cache-1"), 60).unwrap();
    assert_eq!(
        ledger.charged_of(&a),
        Ok(60),
        "growth replaces the earlier value"
    );
    assert_eq!(ledger.keyed_charge_of(&a, &kv("cache-1")), Ok(60));

    ledger.set_charge(&a, kv("cache-1"), 0).unwrap();
    assert_eq!(ledger.charged_of(&a), Ok(0));
    assert_eq!(ledger.keyed_charge_of(&a, &kv("cache-1")), Ok(0));
    ledger.unregister(&a).unwrap();
}

#[test]
fn keyed_and_unkeyed_charges_share_the_one_quota() {
    let a = model("model-a");
    let mut ledger = ModelInstanceQuotaLedger::new(1000).unwrap();
    ledger.register(a.clone(), 100).unwrap();
    ledger.charge(&a, 50).unwrap();

    // The residency charge leaves 50; a keyed charge may take exactly that.
    ledger.set_charge(&a, kv("cache-1"), 30).unwrap();
    ledger.set_charge(&a, ModelCharge::AdapterPool, 20).unwrap();
    assert_eq!(ledger.charged_of(&a), Ok(100));

    // One more byte is refused for any new keyed charge, with nothing changed.
    assert_eq!(
        ledger.set_charge(&a, kv("cache-2"), 1),
        Err(ModelInstanceQuotaError::QuotaExceeded {
            model: a.clone(),
            requested: 1,
            remaining: 0,
        })
    );
    assert_eq!(ledger.charged_of(&a), Ok(100));
    assert_eq!(ledger.keyed_charge_of(&a, &kv("cache-2")), Ok(0));
}

#[test]
fn a_refused_keyed_charge_changes_nothing_and_growth_counts_only_the_increase() {
    let a = model("model-a");
    let b = model("model-b");
    let mut ledger = ModelInstanceQuotaLedger::new(1000).unwrap();
    ledger.register(a.clone(), 100).unwrap();
    ledger.register(b.clone(), 100).unwrap();
    ledger.set_charge(&a, kv("cache-1"), 60).unwrap();

    // Raising the same key by 40 fits exactly; by 41 does not.
    assert_eq!(ledger.can_set_charge(&a, &kv("cache-1"), 100), Ok(()));
    assert!(ledger.can_set_charge(&a, &kv("cache-1"), 101).is_err());
    assert!(ledger.set_charge(&a, kv("cache-1"), 101).is_err());
    assert_eq!(ledger.keyed_charge_of(&a, &kv("cache-1")), Ok(60));
    ledger.set_charge(&a, kv("cache-1"), 100).unwrap();
    assert_eq!(ledger.charged_of(&a), Ok(100));

    // Another model's account is untouched by a's refusals.
    assert_eq!(ledger.charged_of(&b), Ok(0));
    ledger.set_charge(&b, kv("cache-1"), 100).unwrap();
}

#[test]
fn a_keyed_charge_needs_a_registered_model() {
    let a = model("model-a");
    let mut ledger = ModelInstanceQuotaLedger::new(1000).unwrap();
    assert_eq!(
        ledger.can_set_charge(&a, &kv("cache-1"), 1),
        Err(ModelInstanceQuotaError::UnknownModel(a.clone()))
    );
    ledger.register(a.clone(), 10).unwrap();
    ledger.set_charge(&a, kv("cache-1"), 10).unwrap();
    assert_eq!(
        ledger.unregister(&a),
        Err(ModelInstanceQuotaError::ModelHasCharges {
            model: a.clone(),
            charged: 10,
        })
    );
}

#[test]
fn unregister_releasing_returns_everything_held_and_leaves_other_models_alone() {
    let a = model("model-a");
    let b = model("model-b");
    let mut ledger = ModelInstanceQuotaLedger::new(1000).unwrap();
    ledger.register(a.clone(), 100).unwrap();
    ledger.register(b.clone(), 100).unwrap();
    ledger.charge(&a, 30).unwrap();
    ledger.set_charge(&a, kv("cache-1"), 20).unwrap();
    ledger.set_charge(&a, ModelCharge::AdapterPool, 10).unwrap();
    ledger.set_charge(&b, kv("cache-9"), 5).unwrap();

    assert_eq!(ledger.unregister_releasing(&a), Ok(60));
    assert!(!ledger.is_registered(&a));
    assert_eq!(ledger.reserved_bytes(), 100, "only b's reservation remains");
    assert_eq!(ledger.charged_of(&b), Ok(5));
    assert_eq!(
        ledger.unregister_releasing(&a),
        Err(ModelInstanceQuotaError::UnknownModel(a))
    );
}

#[test]
fn reserve_more_grows_a_quota_only_out_of_the_unreserved_budget() {
    let a = model("model-a");
    let b = model("model-b");
    let mut ledger = ModelInstanceQuotaLedger::new(300).unwrap();
    ledger.register(a.clone(), 100).unwrap();
    ledger.register(b.clone(), 100).unwrap();

    ledger.reserve_more(&a, 100).unwrap();
    assert_eq!(ledger.quota_of(&a), Ok(200));
    assert_eq!(
        ledger.reserve_more(&b, 101),
        Err(ModelInstanceQuotaError::ReservationExceedsBudget {
            requested: 101,
            unreserved: 0,
        })
    );
    assert_eq!(ledger.quota_of(&b), Ok(100));
    assert_eq!(ledger.reserved_bytes(), 300);

    // The grown headroom admits keyed charges that the residency alone would not.
    ledger.set_charge(&a, kv("cache-1"), 150).unwrap();
    assert_eq!(ledger.charged_of(&a), Ok(150));
}
