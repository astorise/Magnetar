//! The only code of this crate that writes a bundle's files. The delivery path
//! does not use it (`quality / wiring guards` checks both).

use std::{
    collections::BTreeSet,
    fs,
    io::Read as _,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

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
///
/// Contract:
/// - `destination` must be absent, or an existing empty directory. A symlink
///   is refused (`BundleSymlinkDenied`), and any other existing path, or a
///   non-empty directory, is refused (`BundlePathInvalid`). Nothing is
///   written when the destination is refused.
/// - Entries are written into a staging directory created next to
///   `destination` (its parent is created when missing). A duplicate file
///   entry is refused as `validate_kernel_exchange_archive` refuses it.
/// - On success the staging directory is renamed to `destination`, so the
///   destination appears complete or not at all. On any error the staging
///   directory is removed here, so no partial bundle is left behind; the
///   destination itself is only created by the final rename.
///
/// The cleanup is done inside this function, not by the caller, so a caller
/// that ignores the error still leaves nothing on disk.
pub fn extract_kernel_exchange_archive(
    reader: impl std::io::Read,
    gzip_compressed: bool,
    destination: &Path,
    limits: &KernelExchangeArchiveLimits,
) -> Result<KernelExchangeBundle, KernelManifestError> {
    refuse_unusable_destination(destination)?;
    let parent = parent_of(destination);
    fs::create_dir_all(parent).map_err(io_error)?;
    let staging = create_staging_directory(parent, destination)?;

    let result = extract_into(reader, gzip_compressed, &staging, limits)
        .and_then(|()| publish(&staging, destination).map_err(io_error));
    if result.is_err() {
        // A failed publish leaves the staging directory in place; a successful
        // one has already renamed it away, so this only runs on error.
        let _ = fs::remove_dir_all(&staging);
    }
    result?;
    Ok(KernelExchangeBundle::open(destination.to_path_buf()))
}

fn io_error(error: std::io::Error) -> KernelManifestError {
    KernelManifestError::InternalError {
        reason: error.to_string(),
    }
}

fn parent_of(destination: &Path) -> &Path {
    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// Refuses a destination that would let the extraction write outside itself
/// or into content it did not create. A symlink is refused even when it
/// points at an empty directory: the caller named the link, and the bundle
/// must not land in whatever directory the link points to.
fn refuse_unusable_destination(destination: &Path) -> Result<(), KernelManifestError> {
    let path = destination.display().to_string();
    match fs::symlink_metadata(destination) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(KernelManifestError::BundleSymlinkDenied { path })
        }
        Ok(metadata) if !metadata.is_dir() => Err(KernelManifestError::BundlePathInvalid { path }),
        Ok(_) => {
            let mut entries = fs::read_dir(destination).map_err(io_error)?;
            if entries.next().is_some() {
                return Err(KernelManifestError::BundlePathInvalid { path });
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_error(error)),
    }
}

/// Creates a fresh, uniquely named directory beside `destination`. `create_dir`
/// fails when the name already exists, so a staging directory is never reused.
fn create_staging_directory(
    parent: &Path,
    destination: &Path,
) -> Result<PathBuf, KernelManifestError> {
    let name = destination.file_name().map_or_else(
        || "bundle".into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let staging: PathBuf =
        parent.join(format!(".{name}.extracting-{}-{nanos}", std::process::id()));
    fs::create_dir(&staging).map_err(io_error)?;
    Ok(staging)
}

/// Replaces an empty or absent destination with the staging directory. The
/// destination was checked to be empty before extraction started.
fn publish(staging: &Path, destination: &Path) -> std::io::Result<()> {
    match fs::remove_dir(destination) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    fs::rename(staging, destination)
}

fn extract_into(
    reader: impl std::io::Read,
    gzip_compressed: bool,
    staging: &Path,
    limits: &KernelExchangeArchiveLimits,
) -> Result<(), KernelManifestError> {
    // Same duplicate rule as `validate_kernel_exchange_archive`: a repeated
    // file entry is refused before its bytes are written, so the first copy
    // is never overwritten.
    let mut written_files = BTreeSet::new();
    let sink = |path_text: &str, bytes: Option<Vec<u8>>| {
        let target_path = staging.join(path_text);
        let Some(bytes) = bytes else {
            return fs::create_dir_all(target_path).map_err(io_error);
        };
        if !written_files.insert(path_text.to_owned()) {
            return Err(KernelManifestError::BundleDuplicateEntry {
                path: path_text.into(),
            });
        }
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent).map_err(io_error)?;
        }
        fs::write(&target_path, &bytes).map_err(io_error)
    };

    let decoded: Box<dyn std::io::Read + '_> = if gzip_compressed {
        Box::new(flate2::read::GzDecoder::new(reader))
    } else {
        Box::new(reader)
    };
    // The cap counts decompressed bytes, headers and padding included, so it
    // also bounds what the tar reader itself may buffer.
    let mut capped = decoded.take(limits.max_total_decompressed_bytes);
    let result = extract_archive_entries(tar::Archive::new(&mut capped), limits, sink);

    // The cap cuts the stream silently: a tar reader can stop at the cut
    // without an error. If the cap was reached and the source still has bytes,
    // the archive is over the total limit, whatever the reader reported.
    let mut probe = [0u8; 1];
    let over_total_cap =
        capped.limit() == 0 && capped.get_mut().read(&mut probe).is_ok_and(|read| read > 0);
    match result {
        Err(KernelManifestError::LimitExceeded { .. }) => result,
        _ if over_total_cap => Err(KernelManifestError::LimitExceeded {
            limit: "archive-total-decompressed-bytes".into(),
        }),
        other => other,
    }
}
