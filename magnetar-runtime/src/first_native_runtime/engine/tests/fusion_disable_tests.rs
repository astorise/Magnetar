//! Targeted disable of graph fusion under the tuning policy
//! (`select-kernels-from-measured-context` task 4.1, C09): the policy chooses
//! between the engine's two graph paths at the one point that sets the fusion
//! Provider.

use super::*;
use crate::tuning_policy::TuningPolicy;
use std::collections::BTreeMap;

fn policy_disabling(name: &str, reason: &str) -> TuningPolicy {
    TuningPolicy {
        disabled_optimizations: BTreeMap::from([(name.to_owned(), reason.to_owned())]),
        ..TuningPolicy::default()
    }
}

#[test]
fn default_policy_leaves_the_fusion_path_unchanged() {
    let cache = ComponentGraphCache::default();
    let binding = ProviderBinding::new("test-provider");
    cache.set_fusion_provider_under_policy(&TuningPolicy::default(), Some(binding.clone()));
    // The same slot `set_fusion_provider` fills, and no retained reason.
    assert_eq!(*cache.fusion.lock().unwrap(), Some(binding));
    assert_eq!(cache.fusion_disabled_reason(), None);
}

#[test]
fn policy_disable_keeps_the_reference_path_with_its_reason() {
    let cache = ComponentGraphCache::default();
    let tuning = policy_disabling("fusion", "numeric drift under investigation");
    cache.set_fusion_provider_under_policy(&tuning, Some(ProviderBinding::new("test-provider")));
    // Every graph stays exactly as its Component built it.
    assert_eq!(*cache.fusion.lock().unwrap(), None);
    assert_eq!(
        cache.fusion_disabled_reason().as_deref(),
        Some("numeric drift under investigation")
    );
}

#[test]
fn disabling_another_optimization_leaves_fusion_unchanged() {
    // `optimized_attention` is a retired name: the load refuses it, and a
    // policy that carries it anyway must still leave fusion alone.
    let cache = ComponentGraphCache::default();
    let binding = ProviderBinding::new("test-provider");
    let tuning = policy_disabling("optimized_attention", "suspect kernel");
    cache.set_fusion_provider_under_policy(&tuning, Some(binding.clone()));
    assert_eq!(*cache.fusion.lock().unwrap(), Some(binding));
    assert_eq!(cache.fusion_disabled_reason(), None);
}

#[test]
fn disabling_adaptive_retuning_leaves_fusion_unchanged() {
    let cache = ComponentGraphCache::default();
    let binding = ProviderBinding::new("test-provider");
    let tuning = policy_disabling("adaptive_retuning", "suspect kernel");
    cache.set_fusion_provider_under_policy(&tuning, Some(binding.clone()));
    assert_eq!(*cache.fusion.lock().unwrap(), Some(binding));
    assert_eq!(cache.fusion_disabled_reason(), None);
}

#[test]
fn a_later_enable_ask_keeps_the_reference_path_under_a_disable() {
    // `set_graph_fusion` routes through the same method: re-asking for the
    // optimized path under a disabling policy changes nothing.
    let cache = ComponentGraphCache::default();
    let tuning = policy_disabling("fusion", "numeric drift under investigation");
    let binding = ProviderBinding::new("test-provider");
    cache.set_fusion_provider_under_policy(&tuning, Some(binding.clone()));
    cache.set_fusion_provider_under_policy(&tuning, Some(binding));
    assert_eq!(*cache.fusion.lock().unwrap(), None);
    assert_eq!(
        cache.fusion_disabled_reason().as_deref(),
        Some("numeric drift under investigation")
    );
}
