//! Kept in its own file so coverage tooling classifies it as test source.

use std::path::PathBuf;

use super::*;
use crate::{ComponentMetadata, ComponentTrustStatus};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../magnetar-runtime/fixtures/components/kernel-package.component.wasm"
);
const BUNDLE: &[u8] =
    include_bytes!("../../../../tools/component-fixtures/kernel-package/src/bundle.tar");

fn digest(mode: char) -> String {
    format!("sha256:{}", mode.to_string().repeat(64))
}

fn limits() -> ComponentResourceLimits {
    ComponentResourceLimits {
        max_memory_bytes: Some(16 * 1024 * 1024),
        engine_execution_budget: Some(100_000_000),
        execution_deadline_millis: Some(60_000),
        ..ComponentResourceLimits::default()
    }
}

fn trusting(artifact: &std::path::Path) -> ComponentTrustStore {
    let bytes = std::fs::read(artifact).unwrap();
    ComponentTrustStore::default().trust_digest(ComponentDigest::sha256(&bytes).value)
}

fn load(
    artifact: impl Into<PathBuf>,
    trust: &ComponentTrustStore,
    limits: &ComponentResourceLimits,
) -> Result<KernelPackage, ComponentError> {
    let descriptor = ComponentDescriptor::new(
        ComponentMetadata::new("magnetar.test.kernel-package", "0.1.0", ""),
        artifact,
    );
    WasmtimeComponentEngine::new()
        .unwrap()
        .load_kernel_package(descriptor, trust, limits)
}

/// The fixture, its engine already dropped: a package keeps its own deadline
/// ticker.
fn fixture(limits: &ComponentResourceLimits) -> KernelPackage {
    load(FIXTURE, &trusting(FIXTURE.as_ref()), limits).expect("the fixture loads")
}

/// A trusted artifact written from `wat`, with a manifest declaring `imports`.
fn wat(name: &str, wat: &str, imports: &str) -> Result<KernelPackage, ComponentError> {
    let dir = std::env::temp_dir().join(format!(
        "magnetar-kernel-package-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let artifact = dir.join("package.wat");
    std::fs::write(&artifact, wat).unwrap();
    let manifest = format!(
        r#"schema: magnetar-component-artifact
schema_version: 1
artifact:
  kind: component
  digest:
    algorithm: sha256
    value: "{}"
component:
  name: "magnetar.test.{name}"
  version: "0.1.0"
  role: "kernel-package"
runtime:
  magnetar:
    min_version: "0.1.0"
wit:
  imports: {imports}
  exports: []
capabilities:
  requires: []
authority:
  requires: []
source:
  kind: "local"
  uri: "package.wat"
"#,
        ComponentDigest::sha256(wat.as_bytes()).value
    );
    std::fs::write(dir.join("package.wat.magnetar-component.yaml"), manifest).unwrap();
    let result = load(&artifact, &trusting(&artifact), &limits());
    std::fs::remove_dir_all(dir).unwrap();
    result
}

/// The fuel left to the package's live instance after its last call.
fn remaining_fuel(package: &KernelPackage) -> u64 {
    package
        .live
        .as_ref()
        .expect("a live instance")
        .store
        .get_fuel()
        .unwrap()
}

/// Runs `call` on its own thread and returns what it returns. A call that does
/// not return within the bound fails the test instead of hanging it, so a
/// removed fuel or deadline bound is caught. A timed-out thread is leaked; it
/// ends with the test process.
fn returns_within<T: Send + 'static>(call: impl FnOnce() -> T + Send + 'static) -> T {
    const WITHIN: std::time::Duration = std::time::Duration::from_secs(10);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(call());
    });
    match receiver.recv_timeout(WITHIN) {
        Ok(value) => value,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("the call did not return within {WITHIN:?}")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("the call panicked"),
    }
}

#[test]
fn a_trusted_package_lists_and_serves_its_bytes() {
    let mut package = fixture(&limits());
    let artifact = std::fs::read(FIXTURE).unwrap();
    assert_eq!(*package.digest(), ComponentDigest::sha256(&artifact));

    let bundles = package.list_bundles().unwrap();
    assert_eq!(bundles.len(), 6);
    assert_eq!(bundles[0].size, BUNDLE.len() as u64);
    assert_eq!(bundles[0].availability, KernelPackageAvailability::Embedded);
    assert_eq!(
        bundles[5].availability,
        KernelPackageAvailability::Resolvable
    );

    let signed = bundles[0].manifest_digest.clone();
    let mut bytes = Vec::new();
    loop {
        let chunk = package
            .read_chunk(&signed, bytes.len() as u64, 1000)
            .unwrap()
            .unwrap();
        if chunk.is_empty() {
            break;
        }
        assert!(chunk.len() <= 1000);
        bytes.extend(chunk);
    }
    assert_eq!(bytes, BUNDLE);
    assert_eq!(
        package.read_chunk(&digest('9'), 0, 10).unwrap(),
        Err(KernelPackageReadError::UnknownBundle)
    );
}

#[test]
fn a_package_the_trust_store_does_not_trust_is_not_instantiated() {
    let revoked = trusting(FIXTURE.as_ref());
    let revoked = revoked.clone().revoke_digest(
        revoked
            .trusted_digests
            .first()
            .expect("the fixture digest")
            .clone(),
    );
    for (trust, expected) in [
        (
            ComponentTrustStore::default(),
            ComponentTrustStatus::Unknown,
        ),
        (revoked, ComponentTrustStatus::Revoked),
    ] {
        let Err(ComponentError::ArtifactRejected { status, .. }) = load(FIXTURE, &trust, &limits())
        else {
            panic!("expected a rejected artifact");
        };
        assert_eq!(status, expected);
    }
}

#[test]
fn every_limit_is_required() {
    for unbounded in [
        ComponentResourceLimits {
            max_memory_bytes: None,
            ..limits()
        },
        ComponentResourceLimits {
            engine_execution_budget: None,
            ..limits()
        },
        ComponentResourceLimits {
            execution_deadline_millis: None,
            ..limits()
        },
    ] {
        assert!(matches!(
            load(FIXTURE, &trusting(FIXTURE.as_ref()), &unbounded),
            Err(ComponentError::ResourceLimitUnsupported { .. })
        ));
    }
}

#[test]
fn a_package_that_imports_anything_does_not_link() {
    for (name, package, interface) in [
        (
            "graph-import",
            "magnetar:model-component-graph",
            "graph-builder",
        ),
        ("wasi-import", "wasi:cli", "environment"),
    ] {
        let version = "1.0.0";
        let component = format!(
            r#"(component (import "{package}/{interface}@{version}"
                (instance (export "run" (func)))))"#
        );
        let imports = format!(
            r#"[{{ package: "{package}", interface: "{interface}", version: "{version}" }}]"#
        );
        assert!(
            matches!(
                wat(name, &component, &imports),
                Err(ComponentError::InstantiationFailed { .. })
            ),
            "{name}"
        );
    }
}

#[test]
fn a_package_over_the_memory_limit_is_refused() {
    let component = r#"(component
        (core module $m (memory 1024))
        (core instance (instantiate $m)))"#;
    assert!(matches!(
        wat("huge-memory", component, "[]"),
        Err(ComponentError::InstantiationFailed { .. })
    ));
}

#[test]
fn a_package_cannot_allocate_around_the_memory_limit() {
    let load = |name: &str, module: &str, instances: usize| {
        let instance = "(core instance (instantiate $m))".repeat(instances);
        let component = format!("(component (core module $m {module}) {instance})");
        wat(name, &component, "[]")
    };
    load("one-of-each", "(memory 1) (table 1 funcref)", 1).expect("within the limits");
    for (name, module, instances) in [
        ("two-instances", "", 2),
        ("two-memories", "(memory 1) (memory 1)", 1),
        ("two-tables", "(table 1 funcref) (table 1 funcref)", 1),
        // 24 MB of table under a limit of 16 MiB.
        ("large-table", "(table 3000000 funcref)", 1),
    ] {
        assert!(
            matches!(
                load(name, module, instances),
                Err(ComponentError::InstantiationFailed { .. })
            ),
            "{name}"
        );
    }
}

/// Lists `$count` bundles whose labels are the same 64 KiB.
const REPEATED_LABEL: &str = r#"(component
    (core module $m
        (memory (export "memory") 3)
        (func (export "list") (result i32) (local $at i32)
            (local.set $at (i32.const 65552))
            (loop $next
                (i32.store offset=4 (local.get $at) (i32.const 65536))
                (local.set $at (i32.add (local.get $at) (i32.const 32)))
                (br_if $next (i32.lt_u (local.get $at)
                    (i32.const (; 65552 + 32 * 1000 ;) 97552))))
            (i32.store (i32.const 65536) (i32.const 65552))
            (i32.store (i32.const 65540) (i32.const $count))
            (i32.const 65536)))
    (core instance $i (instantiate $m))
    (type $availability (enum "embedded" "resolvable"))
    (type $bundle (record (field "label" string) (field "manifest-digest" string)
        (field "size" u64) (field "availability" $availability)))
    (func $list (result (list $bundle))
        (canon lift (core func $i "list") (memory (core memory $i "memory"))))
    (component $names
        (type $enum (enum "embedded" "resolvable"))
        (import "availability" (type $in-enum (eq $enum)))
        (type $record (record (field "label" string) (field "manifest-digest" string)
            (field "size" u64) (field "availability" $in-enum)))
        (import "bundle" (type $in-record (eq $record)))
        (import "list" (func $in-list (result (list $in-record))))
        (export $out-enum "availability" (type $enum))
        (type $out (record (field "label" string) (field "manifest-digest" string)
            (field "size" u64) (field "availability" $out-enum)))
        (export $out-record "bundle-descriptor" (type $out))
        (export "list-bundles" (func $in-list) (func (result (list $out-record)))))
    (instance $source (instantiate $names
        (with "availability" (type $availability))
        (with "bundle" (type $bundle))
        (with "list" (func $list))))
    (export "magnetar:kernel-source/source@0.1.0" (instance $source)))"#;

#[test]
fn a_listing_cannot_have_the_host_copy_more_than_the_memory_limit() {
    let listing = |count: u32| {
        let component = REPEATED_LABEL.replace("$count", &count.to_string());
        wat("repeated-label", &component, "[]")
            .expect("the Component loads")
            .list_bundles()
            .map(|bundles| {
                bundles
                    .iter()
                    .map(|bundle| bundle.label.len())
                    .sum::<usize>()
            })
    };
    assert_eq!(listing(10).expect("640 KiB of labels"), 10 * 65536);
    // 62.5 MiB from a memory of 192 KiB, under a limit of 16 MiB.
    let error = listing(1000).expect_err("the copy is refused");
    assert!(matches!(error, ComponentError::Trap { .. }), "{error}");
}

#[test]
fn instantiation_runs_under_the_fuel_budget() {
    let component = r#"(component
        (core module $m
            (func $spin (loop $forever br $forever))
            (start $spin))
        (core instance (instantiate $m)))"#;
    let outcome = returns_within(move || wat("looping-start", component, "[]").map(|_| ()));
    assert!(matches!(
        outcome,
        Err(ComponentError::InstantiationFailed { .. })
    ));
}

#[test]
fn a_call_that_loops_is_stopped_by_fuel_or_by_the_deadline() {
    for (limits, expected) in [
        (limits(), ComponentInterruptionReason::ResourcePolicy),
        (
            ComponentResourceLimits {
                engine_execution_budget: Some(u64::MAX),
                execution_deadline_millis: Some(50),
                ..limits()
            },
            ComponentInterruptionReason::Deadline,
        ),
    ] {
        let (read, listed) = returns_within(move || {
            let mut package = fixture(&limits);
            let read = package.read_chunk(&digest('1'), 0, 16);
            let listed = package.list_bundles().map(|bundles| bundles.len());
            (read, listed)
        });
        let Err(ComponentError::Interrupted { reason, .. }) = read else {
            panic!("expected an interruption");
        };
        assert_eq!(reason, expected);
        // The failure was of that call only.
        assert_eq!(listed.unwrap(), 6);
    }
}

#[test]
fn a_trap_fails_its_call_only() {
    let mut package = fixture(&limits());
    assert!(matches!(
        package.read_chunk(&digest('2'), 0, 16),
        Err(ComponentError::Trap { .. })
    ));
    assert_eq!(package.list_bundles().unwrap().len(), 6);
}

#[test]
fn each_call_has_its_own_fuel_and_deadline() {
    use std::time::{Duration, Instant};

    const DEADLINE: Duration = Duration::from_millis(100);
    // Waiting longer than the deadline must not count against the next call.
    // The wait is polled against the wall clock, with a bound, not slept.
    const WAIT: Duration = Duration::from_millis(150);
    const GIVE_UP: Duration = Duration::from_secs(10);

    let mut package = fixture(&ComponentResourceLimits {
        engine_execution_budget: Some(2_000_000),
        execution_deadline_millis: Some(DEADLINE.as_millis() as u64),
        ..limits()
    });
    for _ in 0..200 {
        package.list_bundles().unwrap();
    }
    let started = Instant::now();
    while started.elapsed() < WAIT {
        assert!(started.elapsed() < GIVE_UP, "the clock did not advance");
        std::thread::yield_now();
    }
    package.list_bundles().unwrap();
}

#[test]
fn a_call_is_granted_its_own_fuel_slice() {
    // What one listing costs, measured under a budget it cannot exhaust.
    let budget = limits().engine_execution_budget.expect("a budget");
    let mut probe = fixture(&limits());
    probe.list_bundles().unwrap();
    let cost = budget - remaining_fuel(&probe);
    assert!(cost > 0, "a listing costs fuel");
    // A slice of 3/2 of one listing fits one listing but not two.
    let slice = cost + cost / 2;
    let mut package = fixture(&ComponentResourceLimits {
        engine_execution_budget: Some(slice),
        ..limits()
    });
    for _ in 0..2 {
        assert_eq!(
            package
                .list_bundles()
                .expect("each call fits its own slice")
                .len(),
            6
        );
    }
}
