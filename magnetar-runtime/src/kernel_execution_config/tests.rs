use super::*;
use crate::RuntimeConfig;

fn permission(provider: &str, artifact_format: &str, publisher: &str) -> KernelExecutionPermission {
    KernelExecutionPermission {
        provider: provider.to_owned(),
        artifact_format: artifact_format.to_owned(),
        publisher: publisher.to_owned(),
    }
}

fn config_with(permissions: &[KernelExecutionPermission]) -> KernelExecutionConfig {
    KernelExecutionConfig {
        permissions: permissions.iter().cloned().collect(),
    }
}

#[test]
fn default_config_loads_a_policy_that_permits_nothing() {
    let policy = load_kernel_execution_policy(&KernelExecutionConfig::default()).unwrap();
    assert!(!policy.permits("cuda", "nvidia:cubin", "kernel-publisher"));
}

#[test]
fn default_runtime_config_declares_no_kernel_execution_permission() {
    // The typed field is additive with an empty default, so the loaded policy
    // is the deny-by-default one and no behavior changes.
    let config = RuntimeConfig::default();
    assert_eq!(config.kernel_execution, KernelExecutionConfig::default());
    let policy = load_kernel_execution_policy(&config.kernel_execution).unwrap();
    assert!(!policy.permits("cuda", "nvidia:cubin", "kernel-publisher"));
}

#[test]
fn a_declared_permission_is_granted_and_other_triples_stay_denied() {
    let config = config_with(&[permission("cuda", "nvidia:cubin", "kernel-publisher")]);
    let policy = load_kernel_execution_policy(&config).unwrap();
    assert!(policy.permits("cuda", "nvidia:cubin", "kernel-publisher"));
    assert!(!policy.permits("cuda", "nvidia:cubin", "another-publisher"));
    assert!(!policy.permits("cpu", "nvidia:cubin", "kernel-publisher"));
    assert!(!policy.permits("cuda", "ptx", "kernel-publisher"));
}

#[test]
fn an_empty_field_is_refused_at_load() {
    for (field, bad) in [
        (
            "provider",
            permission("", "nvidia:cubin", "kernel-publisher"),
        ),
        (
            "artifact_format",
            permission("cuda", "  ", "kernel-publisher"),
        ),
        ("publisher", permission("cuda", "nvidia:cubin", "")),
    ] {
        assert_eq!(
            load_kernel_execution_policy(&config_with(std::slice::from_ref(&bad))),
            Err(KernelExecutionConfigError::EmptyField {
                permission: bad,
                field
            })
        );
    }
}

#[test]
fn one_invalid_entry_refuses_the_whole_load() {
    // Fail closed: a valid grant next to an invalid one does not load
    // partially.
    let config = config_with(&[
        permission("cuda", "nvidia:cubin", "kernel-publisher"),
        permission("cpu", "", "kernel-publisher"),
    ]);
    assert!(matches!(
        load_kernel_execution_policy(&config),
        Err(KernelExecutionConfigError::EmptyField { .. })
    ));
}

#[test]
fn declared_values_are_trimmed_before_the_grant() {
    // Regression (audit finding #446 minor): the loader used to store the
    // declared values untrimmed while only the emptiness check trimmed, so
    // `" cuda"` was accepted and then never matched the exact triple a
    // preparation path asks about. Values are now trimmed before the grant.
    let config = config_with(&[permission(" cuda", "nvidia:cubin ", " kernel-publisher")]);
    let policy = load_kernel_execution_policy(&config).unwrap();
    assert!(policy.permits("cuda", "nvidia:cubin", "kernel-publisher"));
    // The stored grant is the trimmed triple, not the declared spelling.
    assert!(!policy.permits(" cuda", "nvidia:cubin ", " kernel-publisher"));
    // A whitespace-only value is still refused as empty.
    assert!(matches!(
        load_kernel_execution_policy(&config_with(&[permission(
            "cuda",
            "  ",
            "kernel-publisher"
        )])),
        Err(KernelExecutionConfigError::EmptyField {
            field: "artifact_format",
            ..
        })
    ));
}
