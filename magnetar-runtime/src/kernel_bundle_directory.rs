//! An operator-configured directory of bundle archives as a Kernel Artifact
//! Source (`serve-kernel-bundles-and-swap-generations` 1.4). A bundle is the
//! regular file `<hex of its manifest digest>.tar` directly in it.

use std::{
    fs,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::kernel_artifact_source::{
    KernelArtifactSource, KernelArtifactSourceKind, SourceBundleDescriptor, SourceError,
    authorize_source_locator,
};
use crate::kernel_bundle_layout::ConfiguredKernelSource;
use crate::runtime::Runtime;

/// The most bundles one source may list.
pub(crate) const MAX_BUNDLES: usize = 256;

#[derive(Clone, Debug)]
pub struct KernelBundleDirectory {
    locator: String,
}

impl KernelBundleDirectory {
    pub(crate) fn at(locator: &str) -> Self {
        Self {
            locator: locator.to_owned(),
        }
    }

    /// The archive of `digest`, open, and its length as the open handle
    /// reports it. The digest names a file only if it is well formed. The
    /// path is opened once, without following a link, and only the handle is
    /// trusted after that: a regular file that is swapped for a link once it
    /// is open is still read as it was opened.
    fn archive(&self, digest: &KernelBlobDigest) -> Option<(fs::File, u64)> {
        if !digest.is_well_formed() {
            return None;
        }
        let path = Path::new(&self.locator).join(format!("{}.tar", digest.value));
        let file = open_without_following(&path).ok()?;
        let metadata = file.metadata().ok()?;
        metadata.is_file().then_some((file, metadata.len()))
    }

    pub(crate) fn descriptor(&self, digest: &KernelBlobDigest) -> Option<SourceBundleDescriptor> {
        let (_, declared_size) = self.archive(digest)?;
        Some(SourceBundleDescriptor {
            manifest_digest: digest.clone(),
            declared_size,
            transport_digest: None,
        })
    }
}

impl KernelArtifactSource for KernelBundleDirectory {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::LocalPath
    }

    /// The directory as configured.
    fn locator(&self) -> &str {
        &self.locator
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        let mut descriptors = Vec::new();
        for entry in fs::read_dir(&self.locator).map_err(io_error)? {
            let name = entry.map_err(io_error)?.file_name();
            let Some(descriptor) = name
                .to_str()
                .and_then(|name| name.strip_suffix(".tar"))
                .and_then(|hex| self.descriptor(&KernelBlobDigest::sha256(hex)))
            else {
                continue;
            };
            if descriptors.len() == MAX_BUNDLES {
                return Err(unavailable("the directory holds too many bundles"));
            }
            descriptors.push(descriptor);
        }
        descriptors.sort_by(|a, b| a.manifest_digest.cmp(&b.manifest_digest));
        Ok(descriptors)
    }

    fn read_chunk(
        &self,
        manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        let (file, _) = self
            .archive(manifest_digest)
            .ok_or_else(|| unavailable("the directory does not hold this bundle"))?;
        #[cfg(test)]
        run_after_check();
        read_at(file, offset, max_bytes)
    }
}

impl Runtime {
    /// The first directory of [`crate::RuntimeConfig::kernel_sources`], an
    /// absolute path, that holds the bundle, and its descriptor. A directory
    /// that is an OCI image layout is read as one. No network request is made.
    /// Delivering the bundle is up to [`Runtime::deliver_kernel`].
    pub fn resolve_kernel_bundle(
        &self,
        manifest_digest: &KernelBlobDigest,
    ) -> Result<(ConfiguredKernelSource, SourceBundleDescriptor), SourceError> {
        let authority = self.kernel_source_authority();
        self.runtime_config()
            .kernel_sources
            .iter()
            // A registry prefix, or a path that would depend on where the
            // process was started, names no directory.
            .filter(|locator| Path::new(locator).is_absolute())
            .find_map(|locator| {
                // An entry the delivery would refuse is not opened. The check
                // is the same one for both kinds of source.
                authorize_source_locator(KernelArtifactSourceKind::LocalPath, locator, &authority)
                    .ok()?;
                ConfiguredKernelSource::holding(locator, manifest_digest)
            })
            .ok_or_else(|| unavailable("no configured kernel source holds this bundle"))
    }
}

/// Opens `path` for reading, only if it is a regular file and not a link. A
/// link or a FIFO is refused before the open, so a FIFO is never waited on.
/// On Unix the opened handle must also be the file that was checked, by device
/// and inode: a path swapped for a link between the check and the open names
/// another file and is refused. No platform constant is used.
pub(crate) fn open_without_following(path: &Path) -> io::Result<fs::File> {
    let before = fs::symlink_metadata(path)?;
    if !before.file_type().is_file() {
        return Err(io::Error::from(io::ErrorKind::NotFound));
    }
    let file = fs::File::open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let after = file.metadata()?;
        if (before.dev(), before.ino()) != (after.dev(), after.ino()) {
            return Err(io::Error::from(io::ErrorKind::NotFound));
        }
    }
    Ok(file)
}

/// At most `max_bytes` bytes of `file` from `offset`.
pub(crate) fn read_at(
    mut file: fs::File,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, SourceError> {
    file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
    let mut chunk = Vec::new();
    file.take(max_bytes as u64)
        .read_to_end(&mut chunk)
        .map_err(io_error)?;
    Ok(chunk)
}

#[cfg(test)]
thread_local! {
    // Test seam: runs once, after a bundle is checked and before it is read.
    static AFTER_CHECK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn run_after_check() {
    let hook = AFTER_CHECK.with(|hook| hook.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

pub(crate) fn unavailable(reason: impl ToString) -> SourceError {
    SourceError::Unavailable {
        reason: reason.to_string(),
    }
}

pub(crate) fn io_error(error: io::Error) -> SourceError {
    unavailable(error.kind())
}

#[cfg(test)]
pub(crate) mod tests;
