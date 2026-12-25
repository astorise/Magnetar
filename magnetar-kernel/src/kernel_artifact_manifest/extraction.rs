//! The only code of this crate that writes a bundle's files. The delivery path
//! does not use it (`quality / wiring guards` checks both).

use std::{fs, path::Path};

use super::{
    KernelExchangeArchiveLimits, KernelExchangeBundle, KernelManifestError, extract_archive_entries,
};

/// Extracts a tar (optionally gzip-compressed) Kernel Exchange Bundle
/// archive into `destination`, implementing "Support archive
/// representation" and "Allow transport compression" (tasks). Every entry's
/// path is checked with `validate_bundle_relative_path` and every entry's
/// type is checked with `reject_unsafe_tar_entry_type` *before* any bytes
/// are written to disk. Returns a [`KernelExchangeBundle`]
/// rooted at `destination`; callers run it through
/// [`validate_kernel_exchange_bundle`](super::validate_kernel_exchange_bundle) exactly as they would a
/// directory-transport bundle -- "Digest logical uncompressed blob bytes"
/// (tasks) falls out naturally, since digest computation only ever sees the
/// fully-extracted plain bytes on disk, never archive/compression framing.
///
/// For tools that want the files. The Runtime does not use it: it validates a
/// delivered archive in memory with [`validate_kernel_exchange_archive`](super::validate_kernel_exchange_archive).
/// Entries are written as they are read, so after an error `destination` may
/// hold some of them: give it an empty directory, and delete it on error.
pub fn extract_kernel_exchange_archive(
    reader: impl std::io::Read,
    gzip_compressed: bool,
    destination: &Path,
    limits: &KernelExchangeArchiveLimits,
) -> Result<KernelExchangeBundle, KernelManifestError> {
    fn extract_entries(
        archive: tar::Archive<impl std::io::Read>,
        destination: &Path,
        limits: &KernelExchangeArchiveLimits,
    ) -> Result<(), KernelManifestError> {
        let io_error = |error: std::io::Error| KernelManifestError::InternalError {
            reason: error.to_string(),
        };
        extract_archive_entries(archive, limits, |path_text, bytes| {
            let target_path = destination.join(path_text);
            let Some(bytes) = bytes else {
                return fs::create_dir_all(target_path).map_err(io_error);
            };
            if let Some(parent) = target_path.parent() {
                fs::create_dir_all(parent).map_err(io_error)?;
            }
            fs::write(&target_path, &bytes).map_err(io_error)
        })
    }

    fs::create_dir_all(destination).map_err(|error| KernelManifestError::InternalError {
        reason: error.to_string(),
    })?;

    if gzip_compressed {
        let decoder = flate2::read::GzDecoder::new(reader);
        extract_entries(tar::Archive::new(decoder), destination, limits)?;
    } else {
        extract_entries(tar::Archive::new(reader), destination, limits)?;
    }

    Ok(KernelExchangeBundle::open(destination.to_path_buf()))
}
