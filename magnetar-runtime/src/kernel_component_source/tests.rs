//! Kept in its own file so coverage tooling classifies it as test source. The
//! Provider is the scripted one of `kernel_delivery`: nothing here runs CUDA.

use std::{collections::BTreeSet, sync::Arc};

use super::*;
use crate::component_wasmtime::WasmtimeComponentEngine;
use crate::kernel_bundle_directory::tests::{Scratch, put};
use crate::kernel_bundle_layout::tests::Layout;
use crate::kernel_delivery::tests::{Delivery, Script, ScriptedProvider, config, delivery};
use crate::kernel_delivery::{
    DeliveredKernel, KernelDeliveryCause, KernelDeliveryError, KernelDeliveryRequest,
    KernelDeliveryStep,
};
use crate::kernel_delivery_lifecycle::KernelDeliveryStage;
use crate::runtime::{Runtime, RuntimeConfig};
use crate::{
    ComponentDescriptor, ComponentDigest, ComponentMetadata, ComponentResourceLimits,
    ComponentTrustStore,
};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/fixtures/components/kernel-package.component.wasm"
);

fn component_digest() -> String {
    ComponentDigest::sha256(&std::fs::read(FIXTURE).unwrap()).value
}

fn source(fuel: u64) -> ComponentServedSource {
    let package = WasmtimeComponentEngine::new()
        .unwrap()
        .load_kernel_package(
            ComponentDescriptor::new(
                ComponentMetadata::new("magnetar.test.kernel-package", "0.1.0", ""),
                FIXTURE,
            ),
            &ComponentTrustStore::default().trust_digest(component_digest()),
            &ComponentResourceLimits {
                max_memory_bytes: Some(16 * 1024 * 1024),
                engine_execution_budget: Some(fuel),
                execution_deadline_millis: Some(60_000),
                ..ComponentResourceLimits::default()
            },
        )
        .expect("the fixture loads");
    ComponentServedSource::new(package).expect("the listing is within bounds")
}

fn runtime(config: RuntimeConfig) -> (Runtime, Arc<Script>) {
    runtime_with(ScriptedProvider::new(), config)
}

fn runtime_with(provider: ScriptedProvider, config: RuntimeConfig) -> (Runtime, Arc<Script>) {
    let script = provider.script.clone();
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .config(config)
        .build()
        .expect("runtime builds");
    (runtime, script)
}

fn descriptor(source: &ComponentServedSource, mode: char) -> SourceBundleDescriptor {
    let digest = KernelBlobDigest::sha256(mode.to_string().repeat(64));
    source
        .descriptors()
        .unwrap()
        .into_iter()
        .find(|descriptor| descriptor.manifest_digest == digest)
        .expect("the fixture lists this mode")
}

/// Delivers `served`, a bundle of the fixture, with what `delivery` holds
/// about the signed one.
fn deliver(
    runtime: &mut Runtime,
    delivery: &Delivery,
    source: &ComponentServedSource,
    served: &SourceBundleDescriptor,
) -> Result<DeliveredKernel, KernelDeliveryError> {
    runtime.deliver_kernel(
        &KernelDeliveryRequest {
            source,
            descriptor: served,
            ..delivery.request()
        },
        &mut || 0,
    )
}

/// The descriptor of the signed bundle, which the fixture lists first.
fn signed(source: &ComponentServedSource) -> SourceBundleDescriptor {
    source.descriptors().unwrap().remove(0)
}

fn refused_before_the_provider(
    config: RuntimeConfig,
    delivery: &Delivery,
    source: &ComponentServedSource,
    served: &SourceBundleDescriptor,
) -> KernelDeliveryError {
    refused_by(ScriptedProvider::new(), config, delivery, source, served)
}

fn refused_by(
    provider: ScriptedProvider,
    config: RuntimeConfig,
    delivery: &Delivery,
    source: &ComponentServedSource,
    served: &SourceBundleDescriptor,
) -> KernelDeliveryError {
    let (mut runtime, script) = runtime_with(provider, config);
    let before = runtime.kernel_registry().entries().count();
    let error = deliver(&mut runtime, delivery, source, served).expect_err("refused");
    assert!(script.requests.lock().unwrap().is_empty(), "{error}");
    assert_eq!(runtime.kernel_registry().entries().count(), before);
    assert!(runtime.delivered_kernels().next().is_none());
    error
}

fn reason(error: &KernelDeliveryError) -> &str {
    match &error.cause {
        KernelDeliveryCause::Source(SourceError::Unavailable { reason }) => reason,
        cause => panic!("not a source failure: {cause:?}"),
    }
}

#[test]
fn a_bundle_a_component_serves_is_prepared_and_registered() {
    let source = source(1_000_000_000);
    let delivery = delivery("kernel-package");
    let served = signed(&source);
    assert_eq!(served.manifest_digest, *delivery.identity.manifest_digest());
    assert_eq!(source.kind(), KernelArtifactSourceKind::ComponentServed);
    assert_eq!(source.locator(), component_digest());

    let (mut runtime, script) = runtime(config());
    let delivered = deliver(&mut runtime, &delivery, &source, &served).expect("delivered");
    assert_eq!(delivered.record.stage(), KernelDeliveryStage::Prepared);
    assert_eq!(runtime.delivered_kernels().count(), 1);
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(&*requests[0].bytes, b"cubin kernel-package");
}

/// Delivers one bundle from the Component and from a configured source that
/// `fill` writes: one identity, seen from two sources.
fn one_identity_with(name: &str, kind: KernelArtifactSourceKind, fill: impl Fn(&str, &Delivery)) {
    let source = source(1_000_000_000);
    let delivery = delivery("kernel-package");
    let (mut from_component, _) = runtime(config());
    let component = deliver(&mut from_component, &delivery, &source, &signed(&source))
        .expect("delivered from the Component");

    let scratch = Scratch::new(name);
    let holding = scratch.dir("bundles");
    fill(&holding, &delivery);
    let (mut configured, _) = runtime(RuntimeConfig {
        kernel_sources: BTreeSet::from([holding.clone()]),
        ..config()
    });
    let (found, descriptor) = configured
        .resolve_kernel_bundle(delivery.identity.manifest_digest())
        .expect("resolved");
    assert_eq!(source.kind(), KernelArtifactSourceKind::ComponentServed);
    assert_eq!(found.kind(), kind);
    assert_eq!(found.locator(), holding);
    let resolved = configured
        .deliver_kernel(
            &KernelDeliveryRequest {
                source: &found,
                descriptor: &descriptor,
                ..delivery.request()
            },
            &mut || 0,
        )
        .expect("delivered from the configured source");
    assert_eq!(component.record.identity(), resolved.record.identity());
}

#[test]
fn the_same_bundle_embedded_and_from_a_directory_has_one_identity() {
    one_identity_with(
        "identity",
        KernelArtifactSourceKind::LocalPath,
        |holding, delivery| put(holding, delivery, delivery),
    );
}

#[test]
fn the_same_bundle_embedded_and_from_an_oci_layout_has_one_identity() {
    one_identity_with(
        "oci-identity",
        KernelArtifactSourceKind::OciLocator,
        |holding, delivery| drop(Layout::at(holding).publish(delivery)),
    );
}

#[test]
fn a_component_grants_neither_trust_nor_permission() {
    let source = source(1_000_000_000);
    let served = signed(&source);

    let mut unsigned = delivery("kernel-package");
    unsigned.signature = None;
    let error = refused_before_the_provider(config(), &unsigned, &source, &served);
    assert_eq!(error.step, KernelDeliveryStep::Trust, "{error}");

    let mut revoked = delivery("kernel-package");
    let key = revoked.signature.as_ref().unwrap().key_id.clone();
    revoked.trust = revoked.trust.revoke_key(key);
    let error = refused_before_the_provider(config(), &revoked, &source, &served);
    assert_eq!(error.step, KernelDeliveryStep::Trust, "{error}");

    let mut config = config();
    config.kernel_execution = Default::default();
    let error = refused_before_the_provider(config, &delivery("kernel-package"), &source, &served);
    assert_eq!(error.step, KernelDeliveryStep::Permission, "{error}");
}

/// The bundle is an `sm_90` one, trusted, permitted and qualified.
#[test]
fn a_component_cannot_serve_a_kernel_of_another_architecture() {
    let source = source(1_000_000_000);
    let mut provider = ScriptedProvider::new();
    provider.architecture = "sm_86";
    let error = refused_by(
        provider,
        config(),
        &delivery("kernel-package"),
        &source,
        &signed(&source),
    );
    assert_eq!(error.step, KernelDeliveryStep::Target, "{error}");
}

#[test]
fn a_corrupt_archive_never_reaches_a_provider() {
    let source = source(1_000_000_000);
    let served = descriptor(&source, 'c');
    let error =
        refused_before_the_provider(config(), &delivery("kernel-package"), &source, &served);
    assert_eq!(error.step, KernelDeliveryStep::Ingestion, "{error}");
    assert!(
        matches!(error.cause, KernelDeliveryCause::Manifest(_)),
        "{error}"
    );
}

#[test]
fn a_component_that_loops_or_traps_fails_its_delivery_only() {
    let source = source(10_000_000);
    let delivery = delivery("kernel-package");
    for (mode, failure) in [('1', "was interrupted"), ('2', "trapped")] {
        let served = descriptor(&source, mode);
        let error = refused_before_the_provider(config(), &delivery, &source, &served);
        assert_eq!(error.step, KernelDeliveryStep::Staging, "{error}");
        assert!(reason(&error).contains(failure), "{error}");
    }
    let (mut runtime, _) = runtime(config());
    deliver(&mut runtime, &delivery, &source, &signed(&source)).expect("delivered");
}

#[test]
fn the_gateway_refuses_an_oversized_chunk_and_a_size_lie() {
    let source = source(1_000_000_000);
    let delivery = delivery("kernel-package");
    let served = descriptor(&source, '3');
    let error = refused_before_the_provider(config(), &delivery, &source, &served);
    assert!(
        matches!(
            error.cause,
            KernelDeliveryCause::Source(SourceError::OversizedChunk { .. })
        ),
        "{error}"
    );

    let served = SourceBundleDescriptor {
        declared_size: u64::MAX,
        ..signed(&source)
    };
    let error = refused_before_the_provider(config(), &delivery, &source, &served);
    assert!(
        matches!(
            error.cause,
            KernelDeliveryCause::Source(SourceError::DeclaredSizeMismatch { .. })
        ),
        "{error}"
    );
}

#[test]
fn a_resolvable_bundle_is_listed_and_not_read() {
    let source = source(1_000_000_000);
    let resolvable = source.resolvable().to_vec();
    assert_eq!(resolvable.len(), 1);
    assert!(
        !source
            .descriptors()
            .unwrap()
            .iter()
            .any(|descriptor| descriptor.manifest_digest == resolvable[0].manifest_digest)
    );
    let error = refused_before_the_provider(
        config(),
        &delivery("kernel-package"),
        &source,
        &resolvable[0],
    );
    assert_eq!(error.step, KernelDeliveryStep::Staging, "{error}");
    assert!(reason(&error).contains("does not embed"), "{error}");
}

fn bundle(label: &str, manifest_digest: &str) -> KernelPackageBundle {
    KernelPackageBundle {
        label: label.to_owned(),
        manifest_digest: manifest_digest.to_owned(),
        size: u64::MAX,
        availability: KernelPackageAvailability::Embedded,
    }
}

fn digest(number: usize) -> String {
    format!("sha256:{number:064x}")
}

fn refusal(listing: Vec<KernelPackageBundle>) -> String {
    match bounded_listing(listing) {
        Err(SourceError::Unavailable { reason }) => reason,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn a_listing_out_of_bounds_is_refused_whole() {
    let full = |count| {
        (0..count)
            .map(|number| bundle(&"x".repeat(MAX_LABEL_BYTES), &digest(number)))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        bounded_listing(full(MAX_BUNDLES)).unwrap().0.len(),
        MAX_BUNDLES
    );
    assert!(refusal(full(MAX_BUNDLES + 1)).contains("too many"));
    let long = "x".repeat(MAX_LABEL_BYTES + 1);
    assert!(refusal(vec![bundle(&long, &digest(1))]).contains("label"));
    assert!(refusal(vec![bundle("a", &digest(1)), bundle("b", &digest(1))]).contains("twice"));
    for malformed in [
        "",
        "sha256:",
        "sha256:12",
        &"0".repeat(64),
        &format!("sha512:{}", "0".repeat(64)),
        &format!("sha256:{}", "A".repeat(64)),
        &format!("sha256:{}", "g".repeat(64)),
    ] {
        assert!(
            refusal(vec![bundle("a", malformed)]).contains("malformed"),
            "{malformed}"
        );
    }
}

// Kernel Package Component Role (kernel-artifact-source spec): what the
// `kernel-package` world exports, and where a served bundle is registered.

const WIT: &str = include_str!("../../wit/kernel-source.wit");

/// The statements of the `kernel-package` world body, and the names of the
/// functions the WIT declares.
fn wit_surface() -> (Vec<String>, BTreeSet<String>) {
    let world = WIT
        .split("world kernel-package {")
        .nth(1)
        .expect("the world is declared");
    let body = world.split('}').next().expect("the world body");
    let statements = body
        .split(';')
        .map(str::trim)
        .filter(|statement| !statement.is_empty())
        .map(str::to_owned)
        .collect();
    let functions = WIT
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .filter_map(|line| {
            let (name, rest) = line.split_once(':')?;
            rest.trim_start()
                .starts_with("func")
                .then(|| name.trim().to_owned())
        })
        .collect();
    (statements, functions)
}

#[test]
fn the_package_role_exports_only_the_listing_and_the_read() {
    let (statements, functions) = wit_surface();
    // No import: the Component cannot call the host, so it cannot select a
    // Provider or a Device, register, or run anything.
    assert_eq!(statements, ["export source"]);
    // Only the listing and the read: no select and no handle function.
    assert_eq!(
        functions,
        BTreeSet::from(["list-bundles".to_owned(), "read-chunk".to_owned()])
    );
    // A WIT resource or an owned or borrowed handle would let a handle cross.
    assert!(!WIT.contains("resource"));
    assert!(!WIT.contains("own<") && !WIT.contains("borrow<"));
}

#[test]
fn a_bundle_a_package_serves_is_registered_under_provider_authority() {
    use crate::kernel_registry::KernelRegistrationAuthority;

    let source = source(1_000_000_000);
    let delivery = delivery("kernel-package");
    let (mut runtime, _) = runtime(config());
    let delivered = deliver(&mut runtime, &delivery, &source, &signed(&source)).expect("delivered");
    let entry = runtime
        .kernel_registry()
        .entries()
        .find(|entry| entry.advertisement.id == delivered.kernel)
        .expect("the delivered kernel is registered");
    assert_eq!(entry.authority, KernelRegistrationAuthority::Provider);
    assert!(!KernelRegistrationAuthority::Component.may_register_kernel());
}
