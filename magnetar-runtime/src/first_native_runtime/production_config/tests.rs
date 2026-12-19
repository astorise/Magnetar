use std::collections::BTreeMap;

use magnetar_provider_api::ProviderTuningValue;

use super::*;

fn configured() -> RuntimeConfig {
    let mut config = RuntimeConfig::default();
    config.tuning.provider_values.insert(
        "cuda".to_owned(),
        BTreeMap::from([("expert_ring".to_owned(), ProviderTuningValue::Integer(128))]),
    );
    config.tuning.host_memory.node_share_percent = Some(40);
    config
}

#[test]
fn a_slot_with_nothing_declared_gives_the_default_configuration() {
    let slot = ProductionConfigSlot::new();
    assert_eq!(slot.get(), RuntimeConfig::default());
}

#[test]
fn a_declared_configuration_is_what_every_later_load_gets_until_it_is_given_back() {
    let slot = ProductionConfigSlot::new();
    slot.set(Some(configured()));
    assert_eq!(slot.get(), configured());
    // Read twice: a load does not take it away from the next one.
    assert_eq!(slot.get(), configured());
    slot.set(None);
    assert_eq!(slot.get(), RuntimeConfig::default());
}
