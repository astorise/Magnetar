use super::*;

fn ring() -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name: "expert_ring",
        environment: Some("MAGNETAR_TEST_EXPERT_RING"),
        kind: ProviderTuningKind::Count {
            unit: "buffers",
            min: 1,
            max: 4096,
        },
        default: Some(ProviderTuningValue::Integer(64)),
    }
}

fn cache() -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name: "expert_cache_bytes",
        environment: Some("MAGNETAR_TEST_EXPERT_CACHE_BYTES"),
        kind: ProviderTuningKind::Size {
            unit: "bytes",
            min: 0,
            max: u64::MAX,
        },
        default: None,
    }
}

fn look_ahead() -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name: "expert_look_ahead",
        environment: Some("MAGNETAR_TEST_EXPERT_LOOKAHEAD"),
        kind: ProviderTuningKind::Mode {
            modes: &["always", "adaptive", "off"],
        },
        default: Some(ProviderTuningValue::Mode("adaptive".to_owned())),
    }
}

fn preload() -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name: "expert_preload",
        environment: Some("MAGNETAR_TEST_EXPERT_PRELOAD"),
        kind: ProviderTuningKind::Switch,
        default: Some(ProviderTuningValue::Switch(false)),
    }
}

fn declarations() -> Vec<ProviderTuningDeclaration> {
    vec![ring(), cache(), look_ahead(), preload()]
}

fn environment(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(variable, _)| *variable == name)
            .map(|(_, text)| (*text).to_owned())
    }
}

fn configured(pairs: &[(&str, ProviderTuningValue)]) -> BTreeMap<String, ProviderTuningValue> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), value.clone()))
        .collect()
}

#[test]
fn with_nothing_configured_or_set_every_value_is_its_default() {
    let tuning =
        ProviderTuning::resolve("cuda", &declarations(), &BTreeMap::new(), &environment(&[]))
            .unwrap();
    assert_eq!(tuning.integer("expert_ring"), Some(64));
    assert_eq!(
        tuning.source("expert_ring"),
        Some(ProviderTuningSource::Default)
    );
    // A default the Provider computes itself is resolved to none.
    assert_eq!(tuning.value("expert_cache_bytes"), None);
    assert_eq!(
        tuning.source("expert_cache_bytes"),
        Some(ProviderTuningSource::Default)
    );
    assert_eq!(tuning.switch("expert_preload"), Some(false));
    assert_eq!(tuning.entries().count(), 4);
}

#[test]
fn the_configuration_comes_before_the_environment_and_the_environment_before_the_default() {
    let env = environment(&[
        ("MAGNETAR_TEST_EXPERT_RING", "32"),
        ("MAGNETAR_TEST_EXPERT_CACHE_BYTES", " 6442450944 "),
        ("MAGNETAR_TEST_EXPERT_LOOKAHEAD", "Always"),
        ("MAGNETAR_TEST_EXPERT_PRELOAD", "1"),
    ]);
    let tuning = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &configured(&[("expert_ring", ProviderTuningValue::Integer(128))]),
        &env,
    )
    .unwrap();
    assert_eq!(tuning.integer("expert_ring"), Some(128));
    assert_eq!(
        tuning.source("expert_ring"),
        Some(ProviderTuningSource::Configuration)
    );
    assert_eq!(tuning.integer("expert_cache_bytes"), Some(6 << 30));
    assert_eq!(
        tuning.source("expert_cache_bytes"),
        Some(ProviderTuningSource::Environment(
            "MAGNETAR_TEST_EXPERT_CACHE_BYTES"
        ))
    );
    // A mode keeps its declared spelling, whatever the case of the text.
    assert_eq!(tuning.mode("expert_look_ahead"), Some("always"));
    assert_eq!(tuning.switch("expert_preload"), Some(true));
}

#[test]
fn a_blank_variable_counts_as_unset() {
    let tuning = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &BTreeMap::new(),
        &environment(&[("MAGNETAR_TEST_EXPERT_RING", "  ")]),
    )
    .unwrap();
    assert_eq!(
        tuning.source("expert_ring"),
        Some(ProviderTuningSource::Default)
    );
}

#[test]
fn a_value_outside_its_bounds_or_of_another_kind_is_refused_naming_the_value_and_its_source() {
    let out_of_bounds = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &configured(&[("expert_ring", ProviderTuningValue::Integer(0))]),
        &environment(&[]),
    )
    .unwrap_err();
    assert_eq!(out_of_bounds.name, "expert_ring");
    assert_eq!(out_of_bounds.source, "configuration");
    assert_eq!(
        out_of_bounds.to_string(),
        "tuning value 'expert_ring' of provider 'cuda' from configuration: '0' is outside 1 to \
         4096 buffers"
    );
    let unreadable = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &BTreeMap::new(),
        &environment(&[("MAGNETAR_TEST_EXPERT_RING", "sixty-four")]),
    )
    .unwrap_err();
    assert_eq!(unreadable.source, "MAGNETAR_TEST_EXPERT_RING");
    assert_eq!(unreadable.text, "sixty-four");
    assert!(
        unreadable.reason.contains("a count of buffers"),
        "{unreadable}"
    );
    let wrong_kind = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &configured(&[("expert_preload", ProviderTuningValue::Integer(1))]),
        &environment(&[]),
    )
    .unwrap_err();
    assert!(wrong_kind.reason.contains("a switch"), "{wrong_kind}");
    let unknown_mode = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &BTreeMap::new(),
        &environment(&[("MAGNETAR_TEST_EXPERT_LOOKAHEAD", "sometimes")]),
    )
    .unwrap_err();
    assert!(
        unknown_mode.reason.contains("always, adaptive, off"),
        "{unknown_mode}"
    );
    let not_a_switch = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &BTreeMap::new(),
        &environment(&[("MAGNETAR_TEST_EXPERT_PRELOAD", "true")]),
    )
    .unwrap_err();
    assert!(not_a_switch.reason.contains("1 is on"), "{not_a_switch}");
}

#[test]
fn a_configured_name_the_provider_does_not_declare_is_refused() {
    let error = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &configured(&[("expert_rings", ProviderTuningValue::Integer(64))]),
        &environment(&[]),
    )
    .unwrap_err();
    assert_eq!(error.name, "expert_rings");
    assert!(error.reason.contains("not a value this Provider declares"));
}

#[test]
fn a_provider_that_declares_nothing_resolves_to_nothing() {
    let tuning = ProviderTuning::resolve("cpu", &[], &BTreeMap::new(), &environment(&[])).unwrap();
    assert_eq!(tuning, ProviderTuning::default());
}

#[test]
fn a_declared_default_is_checked_like_any_value_and_a_mode_keeps_its_declared_spelling() {
    let out_of_bounds = ProviderTuningDeclaration {
        default: Some(ProviderTuningValue::Integer(0)),
        ..ring()
    };
    let error = ProviderTuning::resolve(
        "cuda",
        &[out_of_bounds],
        &BTreeMap::new(),
        &environment(&[]),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "tuning value 'expert_ring' of provider 'cuda' from default: '0' is outside 1 to 4096 \
         buffers"
    );
    let wrong_kind = ProviderTuningDeclaration {
        default: Some(ProviderTuningValue::Switch(true)),
        ..ring()
    };
    let error = ProviderTuning::resolve("cuda", &[wrong_kind], &BTreeMap::new(), &environment(&[]))
        .unwrap_err();
    assert_eq!(error.source, "default");
    assert!(error.reason.contains("a count of buffers"), "{error}");
    let spelt = ProviderTuningDeclaration {
        default: Some(ProviderTuningValue::Mode("ADAPTIVE".to_owned())),
        ..look_ahead()
    };
    let tuning =
        ProviderTuning::resolve("cuda", &[spelt], &BTreeMap::new(), &environment(&[])).unwrap();
    assert_eq!(tuning.mode("expert_look_ahead"), Some("adaptive"));
    // A default the Provider computes itself stays unset.
    let computed =
        ProviderTuning::resolve("cuda", &[cache()], &BTreeMap::new(), &environment(&[])).unwrap();
    assert_eq!(computed.value("expert_cache_bytes"), None);
    assert_eq!(
        computed.source("expert_cache_bytes"),
        Some(ProviderTuningSource::Default)
    );
}
