//! An operator-configured OCI image layout as a Kernel Artifact Source
//! (`serve-kernel-bundles-and-swap-generations` 4.1): the directory a registry
//! client copies published kernel bundles into. It is read from disk only.

use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use serde_json::Value;

use crate::kernel_artifact_manifest::{
    KERNEL_BUNDLE_MEDIA_TYPE, KERNEL_MANIFEST_DIGEST_ANNOTATION, KernelBlobDigest,
};
use crate::kernel_artifact_source::{
    KernelArtifactSource, KernelArtifactSourceKind, KernelTransportDigest, SourceBundleDescriptor,
    SourceError,
};
use crate::kernel_bundle_directory::{
    KernelBundleDirectory, MAX_BUNDLES, io_error, open_without_following, read_at, unavailable,
};

const LAYOUT_FILE: &str = "oci-layout";
const LAYOUT_VERSION: &str = "1.0.0";
const INDEX_FILE: &str = "index.json";
const IMAGE_MANIFEST_MEDIA_TYPE: &str = "application/vnd.oci.image.manifest.v1+json";
const MAX_INDEX_BYTES: u64 = 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;

/// The kernel bundles of one layout, as its index named them when it was
/// opened. What the index and the manifests say is a claim: the gateway checks
/// the size and digest of the bytes, and the delivery the bundle's manifest.
#[derive(Clone, Debug)]
pub struct KernelBundleLayout {
    locator: String,
    bundles: BTreeMap<KernelBlobDigest, Layer>,
}

/// The blob that holds one bundle.
#[derive(Clone, Debug)]
struct Layer {
    digest: KernelBlobDigest,
    size: u64,
}

impl KernelBundleLayout {
    /// Whether `locator` is laid out as an OCI image layout.
    fn is_at(locator: &str) -> bool {
        fs::symlink_metadata(Path::new(locator).join(LAYOUT_FILE))
            .is_ok_and(|metadata| metadata.is_file())
    }

    /// Reads the index and the manifests it names. An entry that is not a
    /// kernel bundle, or whose manifest is not the content its digest names,
    /// is ignored. Of two entries that name one bundle, the first is kept.
    fn open(locator: &str) -> Result<Self, SourceError> {
        let root = Path::new(locator);
        refuse_linked_blob_dirs(root)?;
        let marker = read_json(&root.join(LAYOUT_FILE), MAX_MANIFEST_BYTES)?;
        if marker["imageLayoutVersion"] != LAYOUT_VERSION {
            return Err(unavailable("the OCI image layout has another version"));
        }
        let index = read_json(&root.join(INDEX_FILE), MAX_INDEX_BYTES)?;
        let entries = index["manifests"]
            .as_array()
            .ok_or_else(|| unavailable("the OCI index lists no manifests"))?;
        if entries.len() > MAX_BUNDLES {
            return Err(unavailable("the OCI index lists too many manifests"));
        }
        let mut bundles = BTreeMap::new();
        for (manifest_digest, layer) in entries.iter().filter_map(|entry| bundle(root, entry)) {
            bundles.entry(manifest_digest).or_insert(layer);
        }
        Ok(Self {
            locator: locator.to_owned(),
            bundles,
        })
    }

    fn descriptor(&self, manifest_digest: &KernelBlobDigest) -> Option<SourceBundleDescriptor> {
        let layer = self.bundles.get(manifest_digest)?;
        Some(SourceBundleDescriptor {
            manifest_digest: manifest_digest.clone(),
            declared_size: layer.size,
            transport_digest: Some(KernelTransportDigest(layer.digest.clone())),
        })
    }

    fn blob(&self, layer: &Layer) -> PathBuf {
        blob_path(Path::new(&self.locator), &layer.digest)
    }
}

impl KernelArtifactSource for KernelBundleLayout {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::OciLocator
    }

    /// The directory of the layout, as configured.
    fn locator(&self) -> &str {
        &self.locator
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(self
            .bundles
            .keys()
            .filter_map(|manifest_digest| self.descriptor(manifest_digest))
            .collect())
    }

    fn read_chunk(
        &self,
        manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        let layer = self
            .bundles
            .get(manifest_digest)
            .ok_or_else(|| unavailable("the OCI layout does not hold this bundle"))?;
        let file = open_without_following(&self.blob(layer)).map_err(io_error)?;
        read_at(file, offset, max_bytes)
    }
}

/// One entry of [`crate::RuntimeConfig::kernel_sources`], read as what it is.
#[derive(Clone, Debug)]
pub enum ConfiguredKernelSource {
    /// A directory of `<manifest digest>.tar` files.
    Directory(KernelBundleDirectory),
    /// An OCI image layout.
    OciLayout(KernelBundleLayout),
}

impl ConfiguredKernelSource {
    /// The source at `locator` and the bundle it holds under
    /// `manifest_digest`, if it does. A layout holds a bundle only if its blob
    /// is there with the size its manifest gives.
    pub(crate) fn holding(
        locator: &str,
        manifest_digest: &KernelBlobDigest,
    ) -> Option<(Self, SourceBundleDescriptor)> {
        if !KernelBundleLayout::is_at(locator) {
            let directory = KernelBundleDirectory::at(locator);
            let descriptor = directory.descriptor(manifest_digest)?;
            return Some((Self::Directory(directory), descriptor));
        }
        let layout = KernelBundleLayout::open(locator).ok()?;
        let layer = layout.bundles.get(manifest_digest)?;
        let blob = open_without_following(&layout.blob(layer)).ok()?;
        (blob.metadata().ok()?.len() == layer.size).then_some(())?;
        let descriptor = layout.descriptor(manifest_digest)?;
        Some((Self::OciLayout(layout), descriptor))
    }

    fn source(&self) -> &dyn KernelArtifactSource {
        match self {
            Self::Directory(directory) => directory,
            Self::OciLayout(layout) => layout,
        }
    }
}

impl KernelArtifactSource for ConfiguredKernelSource {
    fn kind(&self) -> KernelArtifactSourceKind {
        self.source().kind()
    }

    fn locator(&self) -> &str {
        self.source().locator()
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        self.source().descriptors()
    }

    fn read_chunk(
        &self,
        manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        self.source().read_chunk(manifest_digest, offset, max_bytes)
    }
}

/// The bundle an index entry names, and the blob that holds it.
fn bundle(root: &Path, entry: &Value) -> Option<(KernelBlobDigest, Layer)> {
    (entry["mediaType"] == IMAGE_MANIFEST_MEDIA_TYPE).then_some(())?;
    let described = layer(entry)?;
    (described.size <= MAX_MANIFEST_BYTES).then_some(())?;
    let bytes = read_bounded(&blob_path(root, &described.digest), described.size).ok()?;
    let intact = bytes.len() as u64 == described.size
        && KernelBlobDigest::of_bytes(&bytes) == described.digest;
    intact.then_some(())?;
    let manifest: Value = serde_json::from_slice(&bytes).ok()?;
    let [bundle] = manifest["layers"].as_array()?.as_slice() else {
        return None;
    };
    (bundle["mediaType"] == KERNEL_BUNDLE_MEDIA_TYPE).then_some(())?;
    let named = digest(&manifest["annotations"][KERNEL_MANIFEST_DIGEST_ANNOTATION])?;
    Some((named, layer(bundle)?))
}

/// The digest and size of an OCI content descriptor.
fn layer(descriptor: &Value) -> Option<Layer> {
    Some(Layer {
        digest: digest(&descriptor["digest"])?,
        size: descriptor["size"].as_u64()?,
    })
}

/// A `sha256:<64 lowercase hex>` string. Only such a digest names a file.
fn digest(value: &Value) -> Option<KernelBlobDigest> {
    let (algorithm, value) = value.as_str()?.split_once(':')?;
    let digest = KernelBlobDigest {
        algorithm: algorithm.to_owned(),
        value: value.to_owned(),
    };
    digest.is_well_formed().then_some(digest)
}

fn blob_path(root: &Path, digest: &KernelBlobDigest) -> PathBuf {
    root.join(digest.bundle_relative_path())
}

/// Refuses a layout whose `blobs/` or `blobs/sha256/` is a link. A blob is
/// read through these directories, and a link in one of them would lead the
/// read outside the layout, so each parent of the blob path is checked as
/// well as the blob itself.
fn refuse_linked_blob_dirs(root: &Path) -> Result<(), SourceError> {
    for directory in ["blobs", "blobs/sha256"] {
        let linked = fs::symlink_metadata(root.join(directory))
            .is_ok_and(|metadata| metadata.file_type().is_symlink());
        if linked {
            return Err(unavailable("the OCI layout links a blob directory"));
        }
    }
    Ok(())
}

fn read_json(path: &Path, limit: u64) -> Result<Value, SourceError> {
    serde_json::from_slice(&read_bounded(path, limit)?)
        .map_err(|_| unavailable("the OCI layout holds a file that is not JSON"))
}

/// The whole file, refused if it is longer than `limit`.
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, SourceError> {
    let mut bytes = Vec::new();
    open_without_following(path)
        .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
        .map_err(io_error)?;
    if bytes.len() as u64 > limit {
        return Err(unavailable("the OCI layout holds a file that is too long"));
    }
    Ok(bytes)
}

#[cfg(test)]
pub(crate) mod tests;
