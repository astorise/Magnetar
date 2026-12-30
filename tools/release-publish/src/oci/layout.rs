//! Writes a real local OCI Image Layout directory (OCI Image Layout Spec)
//! from a built manifest, with no network or registry involved (tasks.md
//! section 3, item 3.3): [`write_oci_layout`] and [`verify_oci_layout`]
//! round-trip through actual files on disk, so a digest mismatch between
//! what was written and what a real registry push/pull would see is
//! caught locally instead of only in a much slower, credentialed
//! integration test.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::{
    ReleasePublishError,
    checksum::sha256_hex,
    oci::manifest::{BuiltArtifactManifest, digest_sha256},
};

fn blob_path(root: &Path, digest: &str) -> Result<std::path::PathBuf, ReleasePublishError> {
    let hex = digest.strip_prefix("sha256:").ok_or_else(|| {
        ReleasePublishError::Metadata(format!("unsupported digest algorithm in '{digest}'"))
    })?;
    Ok(root.join("blobs").join("sha256").join(hex))
}

/// Writes `built.manifest`, an empty OCI config blob, and `layer_blobs`
/// (the artifact's own layer bytes, one per entry of `built.manifest.
/// layers`, in the same order -- e.g. a Component's `[wasm bytes,
/// component manifest sidecar bytes]`, MAG-08) as content-addressed blobs
/// under `root`, plus `oci-layout` and `index.json`, per the OCI Image
/// Layout Spec. `tag` is recorded only as the
/// `org.opencontainers.image.ref.name` annotation on the index entry -- a
/// convenience pointer, never trust identity, per
/// `component-artifact-distribution`'s "OCI Digest Is The Only Trust
/// Identity" requirement.
pub fn write_oci_layout(
    root: &Path,
    built: &BuiltArtifactManifest,
    layer_blobs: &[&[u8]],
    tag: &str,
) -> Result<(), ReleasePublishError> {
    if layer_blobs.len() != built.manifest.layers.len() {
        return Err(ReleasePublishError::Metadata(format!(
            "expected {} layer blob(s) matching built.manifest.layers, got {}",
            built.manifest.layers.len(),
            layer_blobs.len()
        )));
    }
    fs::create_dir_all(root.join("blobs").join("sha256"))?;
    fs::write(
        root.join("oci-layout"),
        br#"{"imageLayoutVersion":"1.0.0"}"#,
    )?;
    fs::write(
        blob_path(root, &built.manifest_digest)?,
        &built.manifest_bytes,
    )?;
    for (layer, blob) in built.manifest.layers.iter().zip(layer_blobs) {
        let actual_digest = digest_sha256(blob);
        if actual_digest != layer.digest {
            return Err(ReleasePublishError::Metadata(format!(
                "layer blob for media type '{}' does not match its manifest digest (expected {}, got {actual_digest})",
                layer.media_type, layer.digest
            )));
        }
        fs::write(blob_path(root, &layer.digest)?, blob)?;
    }
    fs::write(blob_path(root, &built.manifest.config.digest)?, b"{}")?;

    let index = serde_json::json!({
        "schemaVersion": 2,
        "manifests": [{
            "mediaType": built.manifest.media_type,
            "digest": built.manifest_digest,
            "size": built.manifest_bytes.len(),
            "annotations": { "org.opencontainers.image.ref.name": tag },
        }],
    });
    fs::write(root.join("index.json"), serde_json::to_vec_pretty(&index)?)?;
    Ok(())
}

/// Whether `root` already holds an OCI Image Layout (an `index.json`, an
/// `oci-layout` marker, or any blob under `blobs/sha256`). An empty
/// pre-created directory does not count. The reservation lock file
/// ([`LAYOUT_LOCK_FILE_NAME`]) is deliberately not part of this check: it
/// is removed by [`LayoutReservation`]'s `Drop` guard before any later
/// caller inspects the destination.
fn layout_already_present(root: &Path) -> bool {
    if root.join("index.json").exists() || root.join("oci-layout").exists() {
        return true;
    }
    root.join("blobs")
        .join("sha256")
        .read_dir()
        .map(|mut entries| entries.next().is_some())
        .unwrap_or(false)
}

/// The lock file name through which [`write_oci_layout_no_overwrite`]
/// atomically reserves a destination directory.
const LAYOUT_LOCK_FILE_NAME: &str = ".magnetar-oci-layout.lock";

/// An atomic reservation of an OCI layout destination, held from before
/// the first check until the write finishes.
///
/// The lock file is created with `OpenOptions::create_new(true)`, which
/// the OS completes atomically: of two concurrent callers on an initially
/// empty directory, exactly one can create it and the other fails with
/// `AlreadyExists` -- so the check-then-act race on `index.json` cannot
/// let both writers proceed. The file is removed by this guard's `Drop`
/// implementation in every case (success, error, panic unwinding).
///
/// A lock file left behind after a crash (the process died before `Drop`
/// could run) **conservatively blocks reuse** of the destination: the next
/// caller fails closed with an explicit message instead of risking an
/// overwrite, and a human must inspect the directory and remove the stale
/// lock deliberately.
struct LayoutReservation {
    lock_path: PathBuf,
}

impl LayoutReservation {
    /// Atomically reserves `root`, creating the directory if needed (the
    /// legacy [`write_oci_layout`] creates it too). Fails closed if the
    /// lock file already exists -- another writer holds the reservation,
    /// or a previous run crashed while holding it.
    fn acquire(root: &Path) -> Result<Self, ReleasePublishError> {
        fs::create_dir_all(root)?;
        let lock_path = root.join(LAYOUT_LOCK_FILE_NAME);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(_) => Ok(Self { lock_path }),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                Err(ReleasePublishError::Metadata(format!(
                    "refusing to write an OCI layout into '{}': the destination is already reserved (lock file '{LAYOUT_LOCK_FILE_NAME}' exists) -- another write may be in progress, or a previous run crashed while holding the lock; a lock left behind after a crash conservatively blocks reuse until a human inspects the directory and removes it",
                    root.display()
                )))
            }
            Err(err) => Err(err.into()),
        }
    }
}

impl Drop for LayoutReservation {
    fn drop(&mut self) {
        // Best-effort removal in all cases; a removal failure must not
        // mask the write's own result, and a leftover lock fails closed
        // for the next caller rather than permitting an overwrite.
        let _ = fs::remove_file(&self.lock_path);
    }
}

/// Additive no-overwrite variant of [`write_oci_layout`] (added for
/// `publish-accelerator-packages` task 1.1's local slice): refuses to
/// write into a destination that already holds an OCI layout, so a
/// corrected artifact or evidence document can never silently replace
/// what a previous run wrote -- per the change's "new digest on
/// correction" rule, a correction goes to a fresh destination under its
/// own new digest.
///
/// The destination is reserved **atomically** (see the private `LayoutReservation` guard)
/// before the existing-layout check, and the reservation is held until
/// the write completes: two concurrent callers on an initially empty
/// directory cannot both succeed, and the loser fails closed.
///
/// [`write_oci_layout`] itself is deliberately **unchanged**: this guard
/// is opt-in, and no existing caller's behavior is altered.
pub fn write_oci_layout_no_overwrite(
    root: &Path,
    built: &BuiltArtifactManifest,
    layer_blobs: &[&[u8]],
    tag: &str,
) -> Result<(), ReleasePublishError> {
    // Acquire the atomic reservation BEFORE any check of the destination.
    let _reservation = LayoutReservation::acquire(root)?;
    if layout_already_present(root) {
        return Err(ReleasePublishError::Metadata(format!(
            "refusing to write an OCI layout into '{}': a layout already exists there -- per the no-overwrite rule, a correction must be written to a fresh destination under its own new digest",
            root.display()
        )));
    }
    write_oci_layout(root, built, layer_blobs, tag)
    // `_reservation` drops here, removing the lock file in all cases.
}

/// Reads every blob back from `root` and recomputes its digest, failing if
/// any recomputed digest disagrees with the filename it was stored under
/// -- the local equivalent of a registry push/pull round-trip, without a
/// registry.
pub fn verify_oci_layout(root: &Path) -> Result<(), ReleasePublishError> {
    let sha256_dir = root.join("blobs").join("sha256");
    for entry in fs::read_dir(&sha256_dir)? {
        let entry = entry?;
        let hex_name = entry.file_name().to_string_lossy().into_owned();
        let bytes = fs::read(entry.path())?;
        let recomputed = sha256_hex(&bytes);
        if recomputed != hex_name {
            return Err(ReleasePublishError::Metadata(format!(
                "OCI layout blob '{hex_name}' does not match its recomputed digest 'sha256:{recomputed}'"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        oci::manifest::build_artifact_manifest, oci::media_types::ArtifactKind,
        test_support::TempDir,
    };

    #[test]
    fn round_trips_a_component_artifact_through_a_local_layout() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-roundtrip");

        write_oci_layout(&root, &built, &[layer_bytes, manifest_bytes], "latest").unwrap();

        assert!(root.join("oci-layout").is_file());
        assert!(root.join("index.json").is_file());
        verify_oci_layout(&root).unwrap();
    }

    #[test]
    fn round_trips_a_kernel_bundle_through_a_local_layout() {
        let layer_bytes: &[u8] = include_bytes!(
            "../../../../magnetar-kernel/fixtures/kernels/cpu-reference-matmul.kernel-bundle.tar.gz"
        );
        let built = build_artifact_manifest(
            ArtifactKind::KernelExchangeBundle,
            layer_bytes,
            "demo-kernel",
            None,
        )
        .unwrap();
        let root = TempDir::new("oci-layout-kernel-roundtrip");

        write_oci_layout(&root, &built, &[layer_bytes], "latest").unwrap();

        verify_oci_layout(&root).unwrap();
    }

    #[test]
    fn tampered_blob_is_detected_by_verification() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-tamper");
        write_oci_layout(&root, &built, &[layer_bytes, manifest_bytes], "latest").unwrap();

        let layer_blob = root
            .join("blobs")
            .join("sha256")
            .join(built.layer_digest.strip_prefix("sha256:").unwrap());
        fs::write(&layer_blob, b"tampered bytes").unwrap();

        let result = verify_oci_layout(&root);
        assert!(matches!(result, Err(ReleasePublishError::Metadata(_))));
    }

    #[test]
    fn mismatched_layer_blob_count_is_rejected() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-blob-count-mismatch");

        // Only one blob given for a two-layer manifest.
        let result = write_oci_layout(&root, &built, &[layer_bytes], "latest");
        assert!(matches!(result, Err(ReleasePublishError::Metadata(_))));
    }

    #[test]
    fn a_blob_in_the_wrong_position_is_rejected_before_writing() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-blob-order-mismatch");

        // Swapped order: this must be caught by the digest check, not
        // silently written under the wrong layer's declared digest.
        let result = write_oci_layout(&root, &built, &[manifest_bytes, layer_bytes], "latest");
        assert!(matches!(result, Err(ReleasePublishError::Metadata(_))));
    }

    #[test]
    fn no_overwrite_guard_refuses_an_existing_destination_without_touching_it() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-no-overwrite-refused");
        write_oci_layout(&root, &built, &[layer_bytes, manifest_bytes], "latest").unwrap();
        let index_before = fs::read(root.join("index.json")).unwrap();

        // A second write through the guard must fail closed...
        let result =
            write_oci_layout_no_overwrite(&root, &built, &[layer_bytes, manifest_bytes], "v2");
        assert!(matches!(result, Err(ReleasePublishError::Metadata(_))));

        // ...and the existing layout must be byte-for-byte untouched.
        let index_after = fs::read(root.join("index.json")).unwrap();
        assert_eq!(index_before, index_after);
        verify_oci_layout(&root).unwrap();
    }

    #[test]
    fn no_overwrite_guard_accepts_a_fresh_destination() {
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        // TempDir pre-creates an empty directory: that must not count as
        // an existing layout.
        let root = TempDir::new("oci-layout-no-overwrite-fresh");

        write_oci_layout_no_overwrite(&root, &built, &[layer_bytes, manifest_bytes], "latest")
            .unwrap();

        verify_oci_layout(&root).unwrap();
        assert!(
            !root.join(LAYOUT_LOCK_FILE_NAME).exists(),
            "the reservation lock must be removed once the write finishes"
        );
    }

    #[test]
    fn plain_write_oci_layout_behavior_is_unchanged_by_the_additive_guard() {
        // Documents that the pre-existing function still behaves exactly as
        // before (it overwrites): the no-overwrite rule is opt-in through
        // write_oci_layout_no_overwrite, not a silent change to every
        // existing caller.
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-plain-unchanged");

        write_oci_layout(&root, &built, &[layer_bytes, manifest_bytes], "first").unwrap();
        write_oci_layout(&root, &built, &[layer_bytes, manifest_bytes], "second").unwrap();

        let index = fs::read_to_string(root.join("index.json")).unwrap();
        assert!(index.contains("second"));
        verify_oci_layout(&root).unwrap();
    }

    #[test]
    fn no_overwrite_guard_allows_exactly_one_of_two_concurrent_writers() {
        // Deterministic concurrency check (Codex review P2 on PR #449): two
        // threads released simultaneously by a Barrier race on an
        // initially empty destination. The atomic create_new lock makes
        // exactly one of them succeed; the other must fail closed, the
        // written layout must verify, and the temporary lock file must be
        // cleaned up.
        let layer_bytes: &[u8] = b"fake wasm component bytes";
        let manifest_bytes: &[u8] = b"component: {}\n";
        let built = build_artifact_manifest(
            ArtifactKind::ComponentArtifact,
            layer_bytes,
            "demo",
            Some(manifest_bytes),
        )
        .unwrap();
        let root = TempDir::new("oci-layout-no-overwrite-race");
        let barrier = std::sync::Barrier::new(2);

        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for tag in ["first", "second"] {
                let barrier = &barrier;
                let built = &built;
                let root = &root;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    write_oci_layout_no_overwrite(root, built, &[layer_bytes, manifest_bytes], tag)
                        .map_err(|err| err.to_string())
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("writer thread panicked"))
                .collect()
        });

        let successes = results.iter().filter(|result| result.is_ok()).count();
        let failures: Vec<&String> = results.iter().filter_map(|r| r.as_ref().err()).collect();
        assert_eq!(
            successes, 1,
            "exactly one concurrent writer must succeed, got {results:?}"
        );
        assert_eq!(failures.len(), 1, "the other writer must fail closed");
        assert!(
            failures[0].contains("refusing to write an OCI layout"),
            "the loser must fail closed with an explicit refusal, got: {}",
            failures[0]
        );

        // The winner's layout is complete and consistent...
        verify_oci_layout(&root).unwrap();
        assert!(root.join("index.json").is_file());

        // ...and the temporary lock file is cleaned up in all cases.
        assert!(
            !root.join(LAYOUT_LOCK_FILE_NAME).exists(),
            "the reservation lock must not outlive the guarded write"
        );
    }
}
