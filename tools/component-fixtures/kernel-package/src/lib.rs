//! Test-only `kernel-package` Component. It serves one signed bundle and lists
//! adversarial ones beside it, each selected by its manifest digest.
//!
//! `bundle.tar` is the archive `delivery("kernel-package")` builds in
//! `magnetar-runtime/src/kernel_delivery/tests.rs`.

wit_bindgen::generate!({
    path: "../../../magnetar-runtime/wit/kernel-source.wit",
    world: "kernel-package",
});

use exports::magnetar::kernel_source::source::{Availability, BundleDescriptor, Guest, ReadError};

const BUNDLE: &[u8] = include_bytes!("bundle.tar");
const BUNDLE_DIGEST: &str =
    "sha256:04de8d9e0faa55962df92540f66401b485856864a05c3eddc4f898367991cc6c";

/// The bundle with one byte of its blob changed.
const CORRUPT: u8 = b'c';
const LOOPS: u8 = b'1';
const TRAPS: u8 = b'2';
const OVERSIZED_CHUNK: u8 = b'3';
const RESOLVABLE: u8 = b'e';

fn digest(mode: u8) -> String {
    format!("sha256:{}", char::from(mode).to_string().repeat(64))
}

fn chunk(bytes: &[u8], offset: u64, max_bytes: u32) -> Vec<u8> {
    let start = usize::try_from(offset).map_or(bytes.len(), |offset| offset.min(bytes.len()));
    let end = start.saturating_add(max_bytes as usize).min(bytes.len());
    bytes[start..end].to_vec()
}

struct Fixture;

impl Guest for Fixture {
    fn list_bundles() -> Vec<BundleDescriptor> {
        [
            ("signed", BUNDLE_DIGEST.to_owned(), Availability::Embedded),
            ("corrupt", digest(CORRUPT), Availability::Embedded),
            ("loops", digest(LOOPS), Availability::Embedded),
            ("traps", digest(TRAPS), Availability::Embedded),
            (
                "oversized-chunk",
                digest(OVERSIZED_CHUNK),
                Availability::Embedded,
            ),
            ("resolvable", digest(RESOLVABLE), Availability::Resolvable),
        ]
        .into_iter()
        .map(|(label, manifest_digest, availability)| BundleDescriptor {
            label: label.to_owned(),
            manifest_digest,
            size: BUNDLE.len() as u64,
            availability,
        })
        .collect()
    }

    fn read_chunk(
        manifest_digest: String,
        offset: u64,
        max_bytes: u32,
    ) -> Result<Vec<u8>, ReadError> {
        if manifest_digest == BUNDLE_DIGEST {
            Ok(chunk(BUNDLE, offset, max_bytes))
        } else if manifest_digest == digest(CORRUPT) {
            let mut bytes = BUNDLE.to_vec();
            if let Some(start) = bytes.windows(6).position(|window| window == b"cubin ") {
                bytes[start] = b'C';
            }
            Ok(chunk(&bytes, offset, max_bytes))
        } else if manifest_digest == digest(LOOPS) {
            loop {
                std::hint::spin_loop();
            }
        } else if manifest_digest == digest(TRAPS) {
            unreachable!()
        } else if manifest_digest == digest(OVERSIZED_CHUNK) {
            Ok(vec![0; max_bytes as usize + 1])
        } else {
            Err(ReadError::UnknownBundle)
        }
    }
}

export!(Fixture);
