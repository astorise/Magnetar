//! A published kernel bundle, as `oci-manifest` lays it out, is a source the
//! Runtime reads: the writer here and the reader in `magnetar-runtime` agree.

use std::{collections::BTreeSet, fs, path::PathBuf};

use magnetar_runtime::{
    KernelExchangeArchiveLimits, KernelManifestLimits, Runtime, RuntimeConfig,
    kernel_artifact_source::{
        KernelArtifactSource, KernelArtifactSourceKind, SourceReadLimits, read_bounded_bundle,
    },
    validate_kernel_exchange_archive,
};
use release_publish::oci::{
    layout::write_oci_layout, manifest::build_artifact_manifest, media_types::ArtifactKind,
};

const BUNDLE: &[u8] = include_bytes!(
    "../../../magnetar-kernel/fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz"
);

/// A directory of its own, removed on drop.
struct Layout(PathBuf);

impl Drop for Layout {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_runtime_reads_a_published_bundle_from_its_layout() {
    let layout = Layout(
        std::env::temp_dir().join(format!("magnetar-published-bundle-{}", std::process::id())),
    );
    let _ = fs::remove_dir_all(&layout.0);
    let built = build_artifact_manifest(ArtifactKind::KernelExchangeBundle, BUNDLE, "matmul", None)
        .expect("the bundle is valid");
    write_oci_layout(&layout.0, &built, &[BUNDLE], "latest").expect("the layout is written");

    let runtime = Runtime::builder()
        .config(RuntimeConfig {
            kernel_sources: BTreeSet::from([layout.0.to_str().unwrap().to_owned()]),
            ..RuntimeConfig::default()
        })
        .build()
        .expect("the Runtime builds");
    let manifest_digest = validate_kernel_exchange_archive(
        BUNDLE,
        &KernelManifestLimits::default(),
        &KernelExchangeArchiveLimits::default(),
    )
    .expect("the bundle is valid")
    .validated
    .digest;
    let (source, descriptor) = runtime
        .resolve_kernel_bundle(&manifest_digest)
        .expect("the layout holds the bundle");
    assert_eq!(source.kind(), KernelArtifactSourceKind::OciLocator);
    let read = read_bounded_bundle(
        &source,
        &descriptor,
        &SourceReadLimits::default(),
        &mut || 0,
    )
    .expect("the bundle is read");
    assert_eq!(read.bytes, BUNDLE);
    assert_eq!(read.transport_digest.0.to_string(), built.layer_digest);
}
