//! Kept in its own file so coverage tooling classifies it as test source. The
//! Provider is the scripted one of `kernel_delivery`: nothing here runs CUDA.
//! `tools/release-publish/tests/kernel_source.rs` reads a layout the release
//! tool wrote.

use serde_json::json;

use super::*;
use crate::kernel_bundle_directory::tests::{
    Scratch, archive_of, configured, deliver, not_found, put, runtime,
};
use crate::kernel_delivery::tests::{Delivery, delivery};
use crate::kernel_delivery::{KernelDeliveryCause, KernelDeliveryStep};

/// An OCI image layout under construction. Its files are written at once.
pub(crate) struct Layout {
    root: String,
    entries: Vec<Value>,
}

impl Layout {
    pub(crate) fn at(root: &str) -> Self {
        let layout = Self {
            root: root.to_owned(),
            entries: Vec::new(),
        };
        fs::create_dir_all(Path::new(root).join("blobs/sha256")).unwrap();
        layout.write(LAYOUT_FILE, br#"{"imageLayoutVersion":"1.0.0"}"#);
        layout.index();
        layout
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(Path::new(&self.root).join(name), bytes).unwrap();
    }

    fn index(&self) {
        let index = json!({ "schemaVersion": 2, "manifests": self.entries });
        self.write(INDEX_FILE, &serde_json::to_vec(&index).unwrap());
    }

    /// Stores `bytes` and returns their descriptor.
    fn blob(&self, media_type: &str, bytes: &[u8]) -> Value {
        let digest = KernelBlobDigest::of_bytes(bytes);
        self.write(&digest.bundle_relative_path(), bytes);
        json!({ "mediaType": media_type, "digest": digest.to_string(), "size": bytes.len() })
    }

    /// Stores an image manifest and names it in the index.
    fn image(&mut self, manifest: &Value) {
        let bytes = serde_json::to_vec(manifest).unwrap();
        self.entries
            .push(self.blob(IMAGE_MANIFEST_MEDIA_TYPE, &bytes));
        self.index();
    }

    /// Publishes the bundle `delivery` offers.
    pub(crate) fn publish(mut self, delivery: &Delivery) -> Self {
        let manifest = self.manifest(delivery, delivery);
        self.image(&manifest);
        self
    }

    /// The image manifest of the bundle of `content`, under the name of
    /// `name`.
    fn manifest(&self, name: &Delivery, content: &Delivery) -> Value {
        json!({
            "schemaVersion": 2,
            "layers": [self.blob(KERNEL_BUNDLE_MEDIA_TYPE, &archive_of(content))],
            "annotations": {
                KERNEL_MANIFEST_DIGEST_ANNOTATION: name.identity.manifest_digest().to_string(),
            },
        })
    }

    fn layer_path(&self, delivery: &Delivery) -> PathBuf {
        blob_path(
            Path::new(&self.root),
            &KernelBlobDigest::of_bytes(&archive_of(delivery)),
        )
    }
}

fn held(root: &str) -> Vec<KernelBlobDigest> {
    KernelBundleLayout::open(root)
        .unwrap()
        .descriptors()
        .unwrap()
        .into_iter()
        .map(|descriptor| descriptor.manifest_digest)
        .collect()
}

fn digest_of(delivery: &Delivery) -> &KernelBlobDigest {
    delivery.identity.manifest_digest()
}

#[test]
fn a_bundle_in_a_configured_layout_is_delivered() {
    let scratch = Scratch::new("oci-delivered");
    let root = scratch.dir("layout");
    let delivery = delivery("oci");
    Layout::at(&root).publish(&delivery);
    let (mut runtime, script) = runtime(configured(&delivery, &[&root]));

    let (source, descriptor) = runtime
        .resolve_kernel_bundle(digest_of(&delivery))
        .expect("resolved");
    assert_eq!(source.kind(), KernelArtifactSourceKind::OciLocator);
    assert_eq!(source.locator(), root);
    let archive = archive_of(&delivery);
    assert_eq!(descriptor.declared_size, archive.len() as u64);
    assert_eq!(
        descriptor.transport_digest,
        Some(KernelTransportDigest(KernelBlobDigest::of_bytes(&archive)))
    );
    assert_eq!(
        source.descriptors().unwrap(),
        std::slice::from_ref(&descriptor)
    );

    let delivered = deliver(&mut runtime, &delivery, &source, &descriptor).expect("delivered");
    assert_eq!(delivered.record.identity(), &delivery.identity);
    assert_eq!(runtime.kernel_pin_refusals().count(), 0);
    assert_eq!(&*script.requests.lock().unwrap()[0].bytes, b"cubin oci");
}

#[test]
fn a_layout_no_configuration_names_is_not_read() {
    let scratch = Scratch::new("oci-unconfigured");
    let root = scratch.dir("layout");
    let delivery = delivery("oci-unconfigured");
    Layout::at(&root).publish(&delivery);
    let (mut runtime, script) = runtime(configured(&delivery, &[]));
    not_found(&runtime, digest_of(&delivery));

    // Opened by the caller itself, it is refused before any read.
    let source = KernelBundleLayout::open(&root).unwrap();
    let descriptor = source.descriptors().unwrap().remove(0);
    let error = deliver(&mut runtime, &delivery, &source, &descriptor).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Source, "{error}");
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn altered_bytes_of_the_same_length_never_reach_the_provider() {
    let scratch = Scratch::new("oci-altered");
    let root = scratch.dir("layout");
    let delivery = delivery("oci-altered");
    let layout = Layout::at(&root).publish(&delivery);
    let mut bytes = archive_of(&delivery);
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(layout.layer_path(&delivery), bytes).unwrap();

    let (mut runtime, script) = runtime(configured(&delivery, &[&root]));
    let (source, descriptor) = runtime
        .resolve_kernel_bundle(digest_of(&delivery))
        .expect("resolved by name");
    let error = deliver(&mut runtime, &delivery, &source, &descriptor).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Staging, "{error}");
    assert!(matches!(
        error.cause,
        KernelDeliveryCause::Source(SourceError::TransportDigestMismatch)
    ));
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn an_image_that_names_another_bundle_never_reaches_the_provider() {
    let scratch = Scratch::new("oci-renamed");
    let root = scratch.dir("layout");
    let named = delivery("oci-named");
    let mut layout = Layout::at(&root);
    let manifest = layout.manifest(&named, &delivery("oci-content"));
    layout.image(&manifest);

    let (mut runtime, script) = runtime(configured(&named, &[&root]));
    let (source, descriptor) = runtime
        .resolve_kernel_bundle(digest_of(&named))
        .expect("resolved by name");
    let error = deliver(&mut runtime, &named, &source, &descriptor).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Ingestion, "{error}");
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn only_an_intact_image_of_one_kernel_bundle_is_listed() {
    let scratch = Scratch::new("oci-ignored");
    let root = scratch.dir("layout");
    let listed = delivery("oci-listed");
    let other = delivery("oci-other");
    let mut layout = Layout::at(&root).publish(&listed);

    // Each manifest below differs from one that would be listed in one way.
    let valid = layout.manifest(&other, &other);
    let changed = |change: &dyn Fn(&mut Value)| {
        let mut manifest = valid.clone();
        change(&mut manifest);
        manifest
    };
    let digest = digest_of(&other).value.clone();
    for manifest in [
        changed(&|manifest| {
            manifest.as_object_mut().unwrap().remove("annotations");
        }),
        changed(&|manifest| {
            manifest["annotations"][KERNEL_MANIFEST_DIGEST_ANNOTATION] = json!(digest);
        }),
        changed(&|manifest| {
            manifest["annotations"][KERNEL_MANIFEST_DIGEST_ANNOTATION] =
                json!(format!("sha256:{}", digest.to_ascii_uppercase()));
        }),
        changed(&|manifest| {
            manifest["layers"][0]["mediaType"] =
                json!("application/vnd.magnetar.component.v1+wasm");
        }),
        changed(&|manifest| {
            let layer = manifest["layers"][0].clone();
            manifest["layers"].as_array_mut().unwrap().push(layer);
        }),
        changed(&|manifest| manifest["layers"][0]["digest"] = json!("sha256:../../outside")),
        changed(&|manifest| manifest["layers"][0]["size"] = json!(-1)),
        changed(&|manifest| manifest["pad"] = json!("x".repeat(MAX_MANIFEST_BYTES as usize))),
        json!([]),
    ] {
        layout.image(&manifest);
    }
    let entry = layout.blob(
        IMAGE_MANIFEST_MEDIA_TYPE,
        &serde_json::to_vec(&valid).unwrap(),
    );
    // The same bytes under the name of others.
    let misnamed = KernelBlobDigest::of_bytes(b"misnamed");
    layout.write(
        &misnamed.bundle_relative_path(),
        &serde_json::to_vec(&valid).unwrap(),
    );
    let altered = |key: &str, value: Value| {
        let mut entry = entry.clone();
        entry[key] = value;
        entry
    };
    layout.entries.extend([
        altered(
            "mediaType",
            json!("application/vnd.oci.image.index.v1+json"),
        ),
        // Another digest, another length, and no such blob.
        altered("digest", json!(misnamed.to_string())),
        altered("size", json!(entry["size"].as_u64().unwrap() - 1)),
        altered("size", json!(entry["size"].as_u64().unwrap() + 1)),
        altered("digest", json!(format!("sha256:{}", "0".repeat(64)))),
    ]);
    layout.index();
    assert_eq!(held(&root), [digest_of(&listed).clone()]);
    let (runtime, _) = runtime(configured(&other, &[&root]));
    not_found(&runtime, digest_of(&other));

    // The entry they were made from is one the layout lists.
    layout.entries.push(entry);
    layout.index();
    assert_eq!(held(&root).len(), 2);
    assert!(runtime.resolve_kernel_bundle(digest_of(&other)).is_ok());
}

#[test]
fn a_bundle_tagged_twice_is_listed_once() {
    let scratch = Scratch::new("oci-tagged");
    let root = scratch.dir("layout");
    let delivery = delivery("oci-tagged");
    let layout = Layout::at(&root).publish(&delivery).publish(&delivery);
    assert_eq!(layout.entries.len(), 2);
    assert_eq!(held(&root), [digest_of(&delivery).clone()]);
}

#[test]
fn a_layout_that_cannot_serve_a_bundle_does_not_hide_the_next_source() {
    let scratch = Scratch::new("oci-next");
    let delivery = delivery("oci-next");
    let published = |name: &str| {
        let root = scratch.dir(name);
        let layout = Layout::at(&root).publish(&delivery);
        (root, layout)
    };
    let (version, layout) = published("0-version");
    layout.write(LAYOUT_FILE, br#"{"imageLayoutVersion":"2.0.0"}"#);
    let (not_json, layout) = published("1-not-json");
    layout.write(INDEX_FILE, b"{");
    let (no_list, layout) = published("2-no-list");
    layout.write(INDEX_FILE, b"{}");
    let (missing, layout) = published("3-missing-blob");
    fs::remove_file(layout.layer_path(&delivery)).unwrap();
    let (short, layout) = published("4-short-blob");
    fs::write(layout.layer_path(&delivery), b"short").unwrap();
    // A layout is not a directory of archives, whatever else it holds.
    let (both, layout) = published("5-both");
    layout.write(INDEX_FILE, br#"{"manifests":[]}"#);
    put(&both, &delivery, &delivery);
    for refused in [&version, &not_json, &no_list] {
        assert!(KernelBundleLayout::open(refused).is_err(), "{refused}");
    }
    let refused = [&version, &not_json, &no_list, &missing, &short, &both];
    let mut sources: Vec<&str> = refused.iter().map(|root| root.as_str()).collect();
    let (before, _) = runtime(configured(&delivery, &sources));
    not_found(&before, digest_of(&delivery));

    let (last, _layout) = published("6-last");
    sources.push(&last);
    let (runtime, _) = runtime(configured(&delivery, &sources));
    let (source, _) = runtime
        .resolve_kernel_bundle(digest_of(&delivery))
        .expect("resolved");
    assert_eq!(source.locator(), last);
}

#[test]
fn the_index_is_bounded() {
    let scratch = Scratch::new("oci-bounds");
    let root = scratch.dir("layout");
    let mut layout = Layout::at(&root).publish(&delivery("oci-bounds"));
    layout.entries.resize(MAX_BUNDLES, json!({}));
    layout.index();
    assert_eq!(held(&root).len(), 1);
    layout.entries.push(json!({}));
    layout.index();
    assert!(KernelBundleLayout::open(&root).is_err());

    let index = |length: usize| {
        let mut index = br#"{"manifests":[]}"#.to_vec();
        index.resize(length, b' ');
        layout.write(INDEX_FILE, &index);
    };
    index(MAX_INDEX_BYTES as usize);
    assert!(held(&root).is_empty());
    index(MAX_INDEX_BYTES as usize + 1);
    assert!(KernelBundleLayout::open(&root).is_err());
}

#[test]
fn a_read_returns_the_bytes_asked_for() {
    let scratch = Scratch::new("oci-chunks");
    let root = scratch.dir("layout");
    let held = delivery("oci-chunks");
    Layout::at(&root).publish(&held);
    let archive = archive_of(&held);
    let source = KernelBundleLayout::open(&root).unwrap();
    let read = |offset| source.read_chunk(digest_of(&held), offset, 16).unwrap();
    assert_eq!(read(0), archive[..16]);
    assert_eq!(read(100), archive[100..116]);
    assert!(read(archive.len() as u64).is_empty());
    let other = delivery("oci-not-held");
    assert!(source.read_chunk(digest_of(&other), 0, 16).is_err());
}

#[cfg(unix)]
#[test]
fn a_link_is_not_followed() {
    let scratch = Scratch::new("oci-links");
    let delivery = delivery("oci-links");
    let digest = digest_of(&delivery);
    for name in ["layer", INDEX_FILE, LAYOUT_FILE] {
        let root = scratch.dir(name);
        let layout = Layout::at(&root).publish(&delivery);
        let (runtime, _) = runtime(configured(&delivery, &[&root]));
        assert!(runtime.resolve_kernel_bundle(digest).is_ok());
        let path = match name {
            "layer" => layout.layer_path(&delivery),
            file => Path::new(&root).join(file),
        };
        let outside = scratch.0.join(format!("{name}-outside"));
        fs::rename(&path, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &path).unwrap();
        not_found(&runtime, digest);
    }
}

#[cfg(unix)]
#[test]
fn a_layout_whose_blob_directories_are_links_is_refused() {
    let scratch = Scratch::new("oci-linked-dirs");
    let delivery = delivery("oci-linked-dirs");
    let digest = digest_of(&delivery);
    for directory in ["blobs", "blobs/sha256"] {
        let name = directory.replace('/', "-");
        let root = scratch.dir(&name);
        Layout::at(&root).publish(&delivery);
        let runtime = runtime(configured(&delivery, &[&root])).0;
        assert!(runtime.resolve_kernel_bundle(digest).is_ok());
        let path = Path::new(&root).join(directory);
        let outside = scratch.0.join(format!("{name}-outside"));
        fs::rename(&path, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &path).unwrap();
        assert!(KernelBundleLayout::open(&root).is_err());
        not_found(&runtime, digest);
    }
}
