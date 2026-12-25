//! Kept in its own file so coverage tooling classifies it as test source. The
//! Provider is the scripted one of `kernel_delivery`: nothing here runs CUDA.

use std::{collections::BTreeSet, sync::Arc};

use super::*;
use crate::kernel_delivery::tests::{Delivery, Script, ScriptedProvider, delivery, pinning};
use crate::kernel_delivery::{
    DeliveredKernel, KernelDeliveryError, KernelDeliveryRequest, KernelDeliveryStep,
};
use crate::kernel_delivery_lifecycle::KernelDeliveryStage;
use crate::runtime::RuntimeConfig;

/// A directory of its own, removed on drop.
pub(crate) struct Scratch(pub(crate) PathBuf);

impl Scratch {
    pub(crate) fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "magnetar-kernel-bundles-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    pub(crate) fn dir(&self, name: &str) -> String {
        let path = self.0.join(name);
        fs::create_dir_all(&path).unwrap();
        path.to_str().unwrap().to_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The bytes of the bundle `delivery` offers.
pub(crate) fn archive_of(delivery: &Delivery) -> Vec<u8> {
    let request = delivery.request();
    request
        .source
        .read_chunk(&request.descriptor.manifest_digest, 0, usize::MAX)
        .unwrap()
}

pub(crate) fn file_name(digest: &KernelBlobDigest) -> String {
    format!("{}.tar", digest.value)
}

/// Writes the bundle of `content` under the name of `name`.
pub(crate) fn put(directory: &str, name: &Delivery, content: &Delivery) {
    let digest = name.identity.manifest_digest();
    fs::write(
        Path::new(directory).join(file_name(digest)),
        archive_of(content),
    )
    .unwrap();
}

fn runtime(config: RuntimeConfig) -> (Runtime, Arc<Script>) {
    let provider = ScriptedProvider::new();
    let script = provider.script.clone();
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .config(config)
        .build()
        .expect("runtime builds");
    (runtime, script)
}

fn configured(delivery: &Delivery, sources: &[&str]) -> RuntimeConfig {
    RuntimeConfig {
        kernel_sources: sources.iter().map(|source| (*source).to_owned()).collect(),
        ..pinning(delivery)
    }
}

fn deliver(
    runtime: &mut Runtime,
    delivery: &Delivery,
    source: &KernelBundleDirectory,
    descriptor: &SourceBundleDescriptor,
) -> Result<DeliveredKernel, KernelDeliveryError> {
    runtime.deliver_kernel(
        &KernelDeliveryRequest {
            source,
            descriptor,
            ..delivery.request()
        },
        &mut || 0,
    )
}

fn directory(locator: &str) -> KernelBundleDirectory {
    KernelBundleDirectory {
        locator: locator.to_owned(),
    }
}

fn not_found(runtime: &Runtime, digest: &KernelBlobDigest) {
    match runtime.resolve_kernel_bundle(digest) {
        Err(SourceError::Unavailable { reason }) => {
            assert!(reason.contains("no configured"), "{reason}")
        }
        other => panic!("resolved: {other:?}"),
    }
}

#[test]
fn a_bundle_in_a_configured_directory_is_delivered_and_pinned() {
    let scratch = Scratch::new("delivered");
    let configured_as = format!("{}/", scratch.dir("bundles"));
    let delivery = delivery("directory");
    put(&configured_as, &delivery, &delivery);
    let (mut runtime, script) = runtime(configured(&delivery, &[&configured_as]));

    let digest = delivery.identity.manifest_digest();
    let (source, descriptor) = runtime.resolve_kernel_bundle(digest).expect("resolved");
    assert_eq!(source.kind(), KernelArtifactSourceKind::LocalPath);
    assert_eq!(source.locator(), configured_as);
    assert_eq!(descriptor.declared_size, archive_of(&delivery).len() as u64);
    assert_eq!(
        source.descriptors().unwrap(),
        std::slice::from_ref(&descriptor)
    );

    let delivered = deliver(&mut runtime, &delivery, &source, &descriptor).expect("delivered");
    assert_eq!(delivered.record.stage(), KernelDeliveryStage::Prepared);
    assert_eq!(delivered.record.identity(), &delivery.identity);
    assert_eq!(runtime.kernel_pin_refusals().count(), 0);
    assert_eq!(
        &*script.requests.lock().unwrap()[0].bytes,
        b"cubin directory"
    );
}

#[test]
fn without_a_configured_source_nothing_is_read() {
    let scratch = Scratch::new("unconfigured");
    let holding = scratch.dir("bundles");
    let delivery = delivery("unconfigured");
    put(&holding, &delivery, &delivery);
    let digest = delivery.identity.manifest_digest();
    for sources in [&[][..], &[""][..]] {
        let (runtime, _) = runtime(configured(&delivery, sources));
        not_found(&runtime, digest);
    }
    // A directory the caller opens by itself gains nothing.
    let (mut runtime, script) = runtime(configured(&delivery, &[]));
    let source = directory(&holding);
    let descriptor = source.descriptors().unwrap().remove(0);
    let error = deliver(&mut runtime, &delivery, &source, &descriptor).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Source, "{error}");
    assert!(script.requests.lock().unwrap().is_empty());
}

#[cfg(unix)]
#[test]
fn a_relative_entry_is_not_a_directory_to_read() {
    let scratch = Scratch::new("relative");
    let delivery = delivery("relative");
    let absolute = scratch.dir("bundles");
    put(&absolute, &delivery, &delivery);
    // The same directory, from wherever the tests run.
    let depth = std::env::current_dir().unwrap().components().count() - 1;
    let relative = format!("{}{}", "../".repeat(depth), &absolute[1..]);
    assert_eq!(directory(&relative).descriptors().unwrap().len(), 1);
    let (runtime, _) = runtime(configured(&delivery, &[&relative]));
    not_found(&runtime, delivery.identity.manifest_digest());
}

#[test]
fn a_file_that_holds_another_bundle_never_reaches_the_provider() {
    let scratch = Scratch::new("renamed");
    let holding = scratch.dir("bundles");
    let named = delivery("named");
    put(&holding, &named, &delivery("content"));
    let (mut runtime, script) = runtime(configured(&named, &[&holding]));
    let (source, descriptor) = runtime
        .resolve_kernel_bundle(named.identity.manifest_digest())
        .expect("resolved by name");
    let error = deliver(&mut runtime, &named, &source, &descriptor).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Ingestion, "{error}");
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn only_a_regular_file_named_by_its_digest_is_a_bundle() {
    let scratch = Scratch::new("ignored");
    let holding = scratch.dir("bundles");
    let listed = delivery("listed");
    put(&holding, &listed, &listed);

    let path = |name: &str| Path::new(&holding).join(name);
    let linked = KernelBlobDigest::of_bytes(b"linked");
    let nested = KernelBlobDigest::of_bytes(b"nested");
    let upper = KernelBlobDigest::of_bytes(b"upper");
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        path(&file_name(listed.identity.manifest_digest())),
        path(&file_name(&linked)),
    )
    .unwrap();
    fs::create_dir(path(&file_name(&nested))).unwrap();
    fs::write(path(&file_name(&nested)).join("inner"), b"x").unwrap();
    for name in [
        format!("{}.tar", upper.value.to_ascii_uppercase()),
        upper.value.clone(),
        format!("{}.tar.gz", upper.value),
        "bundle.tar".to_owned(),
    ] {
        fs::write(path(&name), b"x").unwrap();
    }

    let (runtime, _) = runtime(configured(&listed, &[&holding]));
    let source = directory(&holding);
    let digests: BTreeSet<_> = source
        .descriptors()
        .unwrap()
        .into_iter()
        .map(|descriptor| descriptor.manifest_digest)
        .collect();
    assert_eq!(
        digests,
        BTreeSet::from([listed.identity.manifest_digest().clone()])
    );
    for ignored in [linked, nested, upper] {
        not_found(&runtime, &ignored);
        assert!(source.read_chunk(&ignored, 0, 8).is_err(), "{ignored}");
    }
}

#[test]
fn a_malformed_digest_names_no_file() {
    let scratch = Scratch::new("malformed");
    let holding = scratch.dir("bundles");
    fs::write(scratch.0.join("outside.tar"), b"outside").unwrap();
    let digest = KernelBlobDigest::sha256("../outside");
    let source = directory(&holding);
    assert!(source.read_chunk(&digest, 0, 8).is_err());
    let delivery = delivery("malformed");
    let (runtime, _) = runtime(configured(&delivery, &[&holding]));
    not_found(&runtime, &digest);
}

#[test]
fn an_entry_that_cannot_be_read_does_not_hide_the_next() {
    let scratch = Scratch::new("next");
    let delivery = delivery("next");
    let digest = delivery.identity.manifest_digest();
    // Sorted before `second`: a missing directory, a file, and a directory
    // that holds the bundle but that no delivery would read.
    let missing = scratch.0.join("0-missing").to_str().unwrap().to_owned();
    let file = scratch.0.join("1-file").to_str().unwrap().to_owned();
    fs::write(&file, b"x").unwrap();
    scratch.dir("2-inner");
    put(&scratch.dir("first"), &delivery, &delivery);
    let climbing = format!("{}/2-inner/../first", scratch.0.to_str().unwrap());
    let second = scratch.dir("second");
    put(&second, &delivery, &delivery);
    let (runtime, _) = runtime(configured(
        &delivery,
        &[&missing, &file, &climbing, &second],
    ));
    let (source, _) = runtime.resolve_kernel_bundle(digest).expect("resolved");
    assert_eq!(source.locator(), second);
    assert!(directory(&missing).descriptors().is_err());
}

#[test]
fn a_read_returns_the_bytes_asked_for() {
    let scratch = Scratch::new("chunks");
    let holding = scratch.dir("bundles");
    let digest = KernelBlobDigest::of_bytes(b"chunks");
    fs::write(Path::new(&holding).join(file_name(&digest)), b"0123456789").unwrap();
    let source = directory(&holding);
    assert_eq!(source.read_chunk(&digest, 0, 4).unwrap(), b"0123");
    assert_eq!(source.read_chunk(&digest, 8, 4).unwrap(), b"89");
    assert_eq!(source.read_chunk(&digest, 10, 4).unwrap(), b"");
    assert_eq!(source.read_chunk(&digest, 100, 4).unwrap(), b"");
}

#[test]
fn a_directory_of_too_many_bundles_is_refused_whole() {
    let scratch = Scratch::new("many");
    let holding = scratch.dir("bundles");
    let add = |number: usize| {
        let name = format!("{number:064x}.tar");
        fs::write(Path::new(&holding).join(name), b"x").unwrap();
    };
    (0..MAX_BUNDLES).for_each(add);
    let source = directory(&holding);
    assert_eq!(source.descriptors().unwrap().len(), MAX_BUNDLES);
    add(MAX_BUNDLES);
    assert!(source.descriptors().is_err());
}
