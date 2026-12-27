use super::*;
use crate::RuntimeConfigError;
use std::collections::BTreeMap as Map;
use std::sync::Arc;

const PAGE: u64 = MIN_DEVICE_SHARE_BYTES;
const GIB: u64 = 1 << 30;

fn gpus(count: usize) -> Vec<DeviceId> {
    (0..count)
        .map(|i| DeviceId::new(format!("gpu{i}")))
        .collect()
}

/// The files a test injects. A path left out is a missing file.
#[derive(Default)]
struct FakeFiles(Map<&'static str, String>);

impl FakeFiles {
    fn with(mut self, path: &'static str, text: &str) -> Self {
        self.0.insert(path, text.to_owned());
        self
    }
}

impl HostMemoryFiles for FakeFiles {
    fn read(&self, path: &str) -> Option<String> {
        self.0.get(path).cloned()
    }
}

fn meminfo_kib(kib: u64) -> String {
    format!("MemTotal:       {kib} kB\nMemFree:        1 kB\n")
}

#[test]
fn default_policy_is_unbounded_and_refuses_nothing_early() {
    let policy = TuningPolicy::default();
    assert!(!policy.early_prefill_refusal);
    assert!(policy.disabled_optimizations.is_empty());
    let quota = policy.host_memory_quota("cuda", 0, &gpus(2)).unwrap();
    assert_eq!(quota.bound(), None);
    assert_eq!(quota.share(&DeviceId::new("gpu0")), None);
}

#[test]
fn bounded_provider_splits_the_bound_equally_between_devices() {
    let policy = TuningPolicy::default();
    let quota = policy
        .host_memory_quota("cuda", 2 * PAGE, &gpus(2))
        .unwrap();
    assert_eq!(quota.bound(), Some(2 * PAGE));
    assert_eq!(quota.share(&DeviceId::new("gpu0")), Some(PAGE));
    assert_eq!(quota.share(&DeviceId::new("gpu1")), Some(PAGE));
}

#[test]
fn one_device_gets_the_whole_bound_as_before_the_policy() {
    // For one Device nothing changes: its share is the Provider's bound.
    let policy = TuningPolicy::default();
    let quota = policy
        .host_memory_quota("cuda", 8 * PAGE, &gpus(1))
        .unwrap();
    assert_eq!(quota.bound(), Some(8 * PAGE));
    assert_eq!(quota.share(&DeviceId::new("gpu0")), Some(8 * PAGE));
}

#[test]
fn a_declared_provider_bound_overrides_the_node_bound() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .provider_bounds
        .insert("cuda".into(), PAGE);
    let quota = policy
        .host_memory_quota("cuda", 2 * PAGE, &gpus(1))
        .unwrap();
    assert_eq!(quota.bound(), Some(PAGE));
    // Another Provider keeps the node bound.
    let other = policy
        .host_memory_quota("other", 2 * PAGE, &gpus(1))
        .unwrap();
    assert_eq!(other.bound(), Some(2 * PAGE));
}

#[test]
fn declared_shares_that_exceed_the_bound_are_rejected_before_any_allocation() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu0"), 2 * PAGE);
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu1"), 2 * PAGE);
    let error = policy
        .host_memory_quota("cuda", 3 * PAGE, &gpus(2))
        .unwrap_err();
    let TuningPolicyError::Quota(HostMemoryQuotaError::SharesExceedBound {
        sum_bytes,
        bound_bytes,
    }) = error
    else {
        panic!("expected a sum error, got {error:?}");
    };
    assert_eq!((sum_bytes, bound_bytes), (4 * PAGE, 3 * PAGE));
    // The refusal names the class that is exhausted: the Provider's bound.
    assert!(error.to_string().contains("provider bound"));
}

#[test]
fn a_share_for_an_unknown_device_is_rejected_naming_it() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu7"), PAGE);
    let error = policy
        .host_memory_quota("cuda", 2 * PAGE, &gpus(2))
        .unwrap_err();
    assert!(error.to_string().contains("gpu7"));
    assert!(matches!(error, TuningPolicyError::UnknownDevice { .. }));
}

#[test]
fn a_device_share_below_its_signal_floor_is_refused_naming_device_and_rule() {
    // An equal split of 24 bytes over two Devices leaves 12 bytes each, less than
    // the one page their signal words need: loading refuses it.
    let policy = TuningPolicy::default();
    let error = policy.host_memory_quota("cuda", 24, &gpus(2)).unwrap_err();
    let TuningPolicyError::ShareBelowMinimum {
        device,
        share_bytes,
        minimum_bytes,
        ..
    } = &error
    else {
        panic!("expected a minimum error, got {error:?}");
    };
    assert_eq!(device, &DeviceId::new("gpu0"));
    assert_eq!((*share_bytes, *minimum_bytes), (12, PAGE));
    let message = error.to_string();
    assert!(message.contains("gpu0") && message.contains("one page"));
}

#[test]
fn a_declared_share_below_its_signal_floor_is_refused() {
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu0"), 100);
    let error = policy.host_memory_quota("cuda", 0, &gpus(1)).unwrap_err();
    assert!(matches!(
        error,
        TuningPolicyError::ShareBelowMinimum {
            share_bytes: 100,
            ..
        }
    ));
}

#[test]
fn two_devices_asking_for_the_round_32_tiers_are_cut_to_shares_inside_the_bound() {
    // Round 32: two tiers of 12 GiB in a 24 GiB container. Shares of the
    // one bound sum to the bound, so the second tier cannot exceed it.
    let policy = TuningPolicy::default();
    let quota = policy
        .host_memory_quota("cuda", 24 * GIB, &gpus(2))
        .unwrap();
    let total: u64 = quota.shares().map(|(_, bytes)| bytes).sum();
    assert!(total <= 24 * GIB);
    assert_eq!(quota.share(&DeviceId::new("gpu0")), Some(12 * GIB));
}

#[test]
fn node_bound_is_sixty_percent_of_the_smaller_of_memory_max_and_mem_total() {
    let container_smaller = FakeFiles::default()
        .with(CGROUP_V2_MEMORY_MAX, "24000000000\n")
        .with(PROC_MEMINFO, &meminfo_kib(64 * GIB / 1024));
    assert_eq!(
        node_pinned_host_bound(&container_smaller, None).unwrap(),
        Some(24_000_000_000 * 60 / 100)
    );
    let host_smaller = FakeFiles::default()
        .with(CGROUP_V2_MEMORY_MAX, "max\n")
        .with(PROC_MEMINFO, &meminfo_kib(16 * GIB / 1024));
    // `max` is unlimited: the host's total alone applies.
    assert_eq!(
        node_pinned_host_bound(&host_smaller, None).unwrap(),
        Some(16 * GIB * 60 / 100)
    );
}

#[test]
fn the_declared_share_replaces_the_sixty_percent() {
    let files = FakeFiles::default()
        .with(CGROUP_V2_MEMORY_MAX, "1000")
        .with(PROC_MEMINFO, &meminfo_kib(10_000));
    assert_eq!(node_pinned_host_bound(&files, None).unwrap(), Some(600));
    assert_eq!(
        node_pinned_host_bound(&files, Some(100)).unwrap(),
        Some(1000)
    );
    assert_eq!(node_pinned_host_bound(&files, Some(25)).unwrap(), Some(250));
}

#[test]
fn missing_files_give_no_bound_so_nothing_is_limited() {
    let files = FakeFiles::default();
    assert_eq!(node_pinned_host_bound(&files, None).unwrap(), None);
    // A missing MemTotal leaves the container limit alone.
    let only_cgroup = FakeFiles::default().with(CGROUP_V2_MEMORY_MAX, "1000");
    assert_eq!(
        node_pinned_host_bound(&only_cgroup, None).unwrap(),
        Some(600)
    );
    // A missing cgroup limit leaves MemTotal alone: 60 % of 10 000 KiB.
    let only_meminfo = FakeFiles::default().with(PROC_MEMINFO, &meminfo_kib(10_000));
    assert_eq!(
        node_pinned_host_bound(&only_meminfo, None).unwrap(),
        Some(10_000 * 1024 * 60 / 100)
    );
}

#[test]
fn the_cgroup_v1_limit_is_read_when_v2_is_absent() {
    let files = FakeFiles::default()
        .with(CGROUP_V1_MEMORY_LIMIT, "1000")
        .with(PROC_MEMINFO, &meminfo_kib(10_000));
    assert_eq!(node_pinned_host_bound(&files, None).unwrap(), Some(600));
}

#[test]
fn a_share_outside_one_to_one_hundred_percent_is_rejected_even_without_files() {
    let files = FakeFiles::default();
    assert_eq!(
        node_pinned_host_bound(&files, Some(0)).unwrap_err(),
        HostMemoryBoundError::ShareOutOfRange { percent: 0 }
    );
    let error = node_pinned_host_bound(&files, Some(101)).unwrap_err();
    assert_eq!(
        error,
        HostMemoryBoundError::ShareOutOfRange { percent: 101 }
    );
    assert!(error.to_string().contains("101"));
}

#[test]
fn an_unreadable_memory_limit_is_named_by_its_source() {
    let files = FakeFiles::default().with(CGROUP_V2_MEMORY_MAX, "lots");
    let error = node_pinned_host_bound(&files, None).unwrap_err();
    let HostMemoryBoundError::Malformed { source, .. } = &error else {
        panic!("expected a malformed error, got {error:?}");
    };
    assert_eq!(*source, "cgroup v2 memory.max");
    let no_total = FakeFiles::default().with(PROC_MEMINFO, "MemFree: 1 kB\n");
    assert!(matches!(
        node_pinned_host_bound(&no_total, None),
        Err(HostMemoryBoundError::Malformed {
            source: PROC_MEMINFO,
            ..
        })
    ));
}

#[test]
fn the_policy_applies_its_declared_node_share() {
    let files = FakeFiles::default().with(CGROUP_V2_MEMORY_MAX, "1000");
    let mut policy = TuningPolicy::default();
    assert_eq!(policy.node_pinned_bound(&files).unwrap(), Some(600));
    policy.host_memory.node_share_percent = Some(50);
    assert_eq!(policy.node_pinned_bound(&files).unwrap(), Some(500));
}

#[test]
fn mirroring_a_provider_report_replaces_the_previous_figure() {
    use crate::tests::TestProviderExecutionApi;
    let execution = TestProviderExecutionApi::new();
    execution.set_reported_pinned_host_bytes(PAGE);
    let mut memory = MemoryManager::default();
    mirror_reported_pinned_bytes(&mut memory, &execution);
    mirror_reported_pinned_bytes(&mut memory, &execution);
    assert_eq!(memory.reported_pinned_bytes(), PAGE);
    execution.set_reported_pinned_host_bytes(0);
    mirror_reported_pinned_bytes(&mut memory, &execution);
    assert_eq!(memory.reported_pinned_bytes(), 0);
}

#[test]
fn a_provider_signalled_minimum_replaces_the_one_page_floor() {
    // govern-provider-tuning-and-host-memory, task 2.2: the floor is the
    // Provider's signal, one page only when it signals nothing. The one page is
    // written as a literal so that a change of the constant is caught here.
    const ONE_PAGE: u64 = 4096;
    assert_eq!(MIN_DEVICE_SHARE_BYTES, ONE_PAGE);
    let mut policy = TuningPolicy::default();
    policy
        .host_memory
        .device_shares
        .insert(DeviceId::new("gpu0"), ONE_PAGE / 2);
    let below = policy.host_memory_quota_with_minimum("cuda", 0, &gpus(1), ONE_PAGE / 4);
    assert!(below.is_ok(), "a share above the signalled minimum is kept");
    let refused = policy.host_memory_quota_with_minimum("cuda", 0, &gpus(1), ONE_PAGE);
    assert!(matches!(
        refused,
        Err(TuningPolicyError::ShareBelowMinimum {
            minimum_bytes: ONE_PAGE,
            ..
        })
    ));
    // The default entry point keeps the one-page floor.
    assert!(matches!(
        policy.host_memory_quota("cuda", 0, &gpus(1)),
        Err(TuningPolicyError::ShareBelowMinimum {
            minimum_bytes: ONE_PAGE,
            ..
        })
    ));
}

#[test]
fn a_reported_pinned_figure_counts_in_the_limit_and_refreshes_without_double_counting() {
    // govern-provider-tuning-and-host-memory, task 3: a fake Provider reports
    // a non-zero figure that enters the pinned-limit check, a repeated refresh
    // does not add it twice, and a report of zero clears it.
    use crate::tests::{TestProvider, TestProviderExecutionApi};
    use crate::{Runtime, RuntimeConfig};
    use magnetar_graph::memory::{
        MemoryAllocationClass, MemoryAllocationOwner, MemoryAllocationRequest, MemoryManagerConfig,
        MemoryPlacement,
    };

    let execution = Arc::new(TestProviderExecutionApi::new());
    let as_dyn: Arc<dyn ProviderExecutionApi> = execution.clone();
    let mut provider = TestProvider::new("cuda");
    provider.execution_api = Some(as_dyn);
    let config = RuntimeConfig {
        memory: MemoryManagerConfig {
            max_pinned_host_bytes: 2 * PAGE,
            ..MemoryManagerConfig::default()
        },
        ..RuntimeConfig::default()
    };
    let mut runtime = Runtime::builder()
        .config(config)
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let pinned = |bytes: u64| {
        MemoryAllocationRequest::new(
            MemoryAllocationClass::HostPinned,
            bytes,
            MemoryPlacement::HostPinned,
            MemoryAllocationOwner::Runtime,
        )
    };

    execution.set_reported_pinned_host_bytes(PAGE);
    runtime.refresh_reported_pinned_bytes();
    assert_eq!(runtime.memory().reported_pinned_bytes(), PAGE);
    // The report is inside the limit: two pages do not fit beside one.
    assert!(runtime.memory_mut().allocate(pinned(2 * PAGE)).is_err());

    // Refreshing again with the same report does not count it twice: one
    // more page still fits beside it.
    runtime.refresh_reported_pinned_bytes();
    assert_eq!(runtime.memory().reported_pinned_bytes(), PAGE);
    let kept = runtime
        .memory_mut()
        .allocate(pinned(PAGE))
        .expect("one page fits beside the reported page");

    // A report of zero clears the figure: only the manager's own page remains.
    execution.set_reported_pinned_host_bytes(0);
    runtime.refresh_reported_pinned_bytes();
    assert_eq!(runtime.memory().reported_pinned_bytes(), 0);
    assert_eq!(runtime.memory().pinned_host_bytes(), PAGE);
    let _ = kept;
}

#[test]
fn a_disable_takes_the_reference_path_with_its_reason_and_no_other() {
    let disabled = Map::from([("fusion".to_owned(), "numeric drift".to_owned())]);
    assert_eq!(
        select_path_under(Optimization::Fusion, &disabled),
        (OptimizationPath::Reference, Some("numeric drift"))
    );
    assert_eq!(
        select_path_under(Optimization::AdaptiveRetuning, &disabled),
        (OptimizationPath::Optimized, None)
    );
}

#[test]
fn validation_refuses_unknown_names_and_empty_reasons() {
    let validate = |name: &str, reason: &str| {
        validate_disabled_optimizations(&Map::from([(name.to_owned(), reason.to_owned())]))
    };
    for optimization in Optimization::ALL {
        assert_eq!(validate(optimization.name(), "reason"), Ok(()));
        assert_eq!(
            validate(optimization.name(), "  "),
            Err(DisabledOptimizationError::EmptyReason)
        );
    }
    // A typo, and names that would disable nothing in the engine.
    for name in [
        "fusian",
        "optimized_attention",
        "measured_selection",
        "context_specialization",
    ] {
        assert_eq!(
            validate(name, "reason"),
            Err(DisabledOptimizationError::UnknownOptimization(name.into()))
        );
    }
}

/// Builds a Runtime whose only declared tuning is a targeted disable of
/// `name` with `reason`, and returns the refusal, if any.
fn build_refusal(name: &str, reason: &str) -> Option<RuntimeConfigError> {
    let mut config = crate::RuntimeConfig::default();
    config.tuning.disabled_optimizations = Map::from([(name.to_owned(), reason.to_owned())]);
    crate::Runtime::builder().config(config).build().err()
}

#[test]
fn retired_optimized_attention_is_refused_when_the_runtime_is_built() {
    assert_eq!(
        build_refusal("optimized_attention", "suspect kernel"),
        Some(RuntimeConfigError::DisabledOptimization(
            DisabledOptimizationError::UnknownOptimization("optimized_attention".into())
        ))
    );
}

#[test]
fn retired_measured_selection_is_refused_when_the_runtime_is_built() {
    assert_eq!(
        build_refusal("measured_selection", "suspect kernel"),
        Some(RuntimeConfigError::DisabledOptimization(
            DisabledOptimizationError::UnknownOptimization("measured_selection".into())
        ))
    );
}

#[test]
fn retired_context_specialization_is_refused_when_the_runtime_is_built() {
    assert_eq!(
        build_refusal("context_specialization", "suspect kernel"),
        Some(RuntimeConfigError::DisabledOptimization(
            DisabledOptimizationError::UnknownOptimization("context_specialization".into())
        ))
    );
}

#[test]
fn a_blank_reason_is_refused_when_the_runtime_is_built() {
    assert_eq!(
        build_refusal("fusion", "  "),
        Some(RuntimeConfigError::DisabledOptimization(
            DisabledOptimizationError::EmptyReason
        ))
    );
}

#[test]
fn a_known_disable_builds_the_runtime() {
    assert_eq!(build_refusal("fusion", "numeric drift"), None);
    assert_eq!(build_refusal("adaptive_retuning", "suspect kernel"), None);
}

#[test]
fn an_unknown_disable_is_refused_by_initialize_too() {
    let mut config = crate::RuntimeConfig::default();
    config.tuning.disabled_optimizations = Map::from([(
        "optimized_attention".to_owned(),
        "suspect kernel".to_owned(),
    )]);
    let refused = std::panic::catch_unwind(|| {
        let _ = crate::Runtime::initialize(config);
    });
    assert!(refused.is_err());
}
