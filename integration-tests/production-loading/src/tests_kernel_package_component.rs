//! The `kernel-package` Component `magnetar-kernel-bundle-fixture` writes,
//! through the Runtime's host. No Device.

use ed25519_dalek::SigningKey;
use magnetar_kernel_bundle_fixture::component::kernel_package;
use magnetar_kernel_bundle_fixture::{Fixture, KernelBundle};
use magnetar_runtime::component_wasmtime::{
    KernelPackage, KernelPackageAvailability, KernelPackageReadError, WasmtimeComponentEngine,
};
use magnetar_runtime::kernel_artifact_source::{
    KernelArtifactSource, SourceBundleDescriptor, signed_digest_string,
};
use magnetar_runtime::{
    ComponentDescriptor, ComponentDigest, ComponentMetadata, ComponentResourceLimits,
    ComponentServedSource, ComponentTrustStore,
};

/// Loads a Component trusted by the digest of its bytes and nothing else.
pub(crate) fn load(component: &[u8]) -> KernelPackage {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let artifact = directory.path().join("kernels.component.wasm");
    std::fs::write(&artifact, component).expect("writes the Component");
    let digest = ComponentDigest::sha256(component).value;
    let manifest = format!(
        r#"schema: magnetar-component-artifact
schema_version: 1
artifact:
  kind: component
  digest:
    algorithm: sha256
    value: "{digest}"
component:
  name: "magnetar.test.kernel-bundles"
  version: "0.1.0"
  role: "kernel-package"
runtime:
  magnetar:
    min_version: "0.1.0"
wit:
  imports: []
  exports: []
capabilities:
  requires: []
authority:
  requires: []
source:
  kind: "local"
  uri: "kernels.component.wasm"
"#
    );
    std::fs::write(
        directory
            .path()
            .join("kernels.component.wasm.magnetar-component.yaml"),
        manifest,
    )
    .expect("writes the manifest");
    WasmtimeComponentEngine::new()
        .expect("an engine")
        .load_kernel_package(
            ComponentDescriptor::new(
                ComponentMetadata::new("magnetar.test.kernel-bundles", "0.1.0", ""),
                artifact,
            ),
            &ComponentTrustStore::default().trust_digest(digest),
            &ComponentResourceLimits {
                max_memory_bytes: Some(64 * 1024 * 1024),
                engine_execution_budget: Some(1_000_000_000),
                execution_deadline_millis: Some(60_000),
                ..ComponentResourceLimits::default()
            },
        )
        .expect("the Component loads")
}

fn bundle(fixture: Fixture, image: &[u8]) -> KernelBundle {
    KernelBundle::sign(
        fixture,
        1,
        8,
        "sm_86",
        image,
        &SigningKey::from_bytes(&[3; 32]),
    )
    .expect("bundles")
}

fn read_whole(
    source: &ComponentServedSource,
    descriptor: &SourceBundleDescriptor,
    chunk: usize,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let read = source
            .read_chunk(&descriptor.manifest_digest, bytes.len() as u64, chunk)
            .expect("reads");
        assert!(read.len() <= chunk);
        if read.is_empty() {
            return bytes;
        }
        bytes.extend(read);
    }
}

#[test]
fn a_generated_component_serves_each_archive_it_embeds() {
    let image: Vec<u8> = (0..200_000u32).map(|index| index as u8).collect();
    let silu = bundle(Fixture::SiluMul, &image);
    let norm = bundle(Fixture::RmsNorm, b"another image");
    let named = SourceBundleDescriptor {
        declared_size: u64::MAX,
        ..bundle(Fixture::SiluMul, b"named").descriptor()
    };
    let component = kernel_package(&[&silu, &norm], std::slice::from_ref(&named))
        .expect("the Component is written");

    let mut package = load(&component);
    let listing = package.list_bundles().expect("lists");
    let listed: Vec<_> = listing
        .iter()
        .map(|bundle| (bundle.manifest_digest.clone(), bundle.availability))
        .collect();
    let digest =
        |descriptor: &SourceBundleDescriptor| signed_digest_string(&descriptor.manifest_digest);
    assert_eq!(
        listed,
        [
            (
                digest(&silu.descriptor()),
                KernelPackageAvailability::Embedded
            ),
            (
                digest(&norm.descriptor()),
                KernelPackageAvailability::Embedded
            ),
            (digest(&named), KernelPackageAvailability::Resolvable),
        ]
    );
    // The source refuses these before the Component: ask it directly.
    let mut altered = digest(&silu.descriptor());
    let last = if altered.pop() == Some('0') { '1' } else { '0' };
    altered.push(last);
    // Short of its last byte, right after the whole one was written.
    let whole = digest(&silu.descriptor());
    assert!(package.read_chunk(&whole, 0, 16).expect("answers").is_ok());
    let cut = whole[..whole.len() - 1].to_owned();
    for unknown in [cut, altered, digest(&named), "sha256:00".to_owned()] {
        assert_eq!(
            package.read_chunk(&unknown, 0, 16).expect("answers"),
            Err(KernelPackageReadError::UnknownBundle),
            "{unknown}"
        );
    }

    // A string beyond the scratch buffer traps; it overwrites nothing.
    assert!(package.read_chunk(&"x".repeat(129), 0, 16).is_err());
    assert_eq!(package.list_bundles().expect("lists again"), listing);

    let source = ComponentServedSource::new(package).expect("the listing is within bounds");
    assert_eq!(
        source.descriptors().expect("lists"),
        [silu.descriptor(), norm.descriptor()]
    );
    assert_eq!(source.resolvable(), [named]);
    for bundle in [&silu, &norm] {
        let descriptor = bundle.descriptor();
        let length = bundle.archive.len();
        assert_eq!(length % 512, 0, "a tar archive");
        for chunk in [512, 1000, length, length + 1] {
            assert_eq!(
                read_whole(&source, &descriptor, chunk),
                bundle.archive,
                "{chunk}"
            );
        }
        for offset in [length as u64, length as u64 + 1, u64::MAX] {
            let read = source
                .read_chunk(&descriptor.manifest_digest, offset, 16)
                .expect("reads");
            assert!(read.is_empty(), "{offset}");
        }
    }
}
