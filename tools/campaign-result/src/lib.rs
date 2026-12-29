//! Signs the result of a kernel campaign on the side that measured it, outside
//! the Runtime that will decide it (`sign-kernel-campaign-results`).
//!
//! `KernelTrial::campaign_result` makes the document, and
//! `Runtime::submit_campaign_result` decides it. The private key stays in this
//! process: the Runtime only ever sees public keys. The checks are the
//! Runtime's own, so a result refused here is one a Runtime refuses.

use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use ed25519_dalek::pkcs8::{self, DecodePrivateKey};
use ed25519_dalek::{Signer, SigningKey};
use magnetar_runtime::artifact_signature::{SignatureRecord, key_id_for};
use magnetar_runtime::kernel_artifact_manifest::{KernelBlobDigest, KernelManifestLimits};
use magnetar_runtime::kernel_artifact_source::signed_digest_string;
use magnetar_runtime::{KernelCampaignRefusal, KernelCampaignResult};

/// Why a file is not read.
#[derive(Debug)]
pub enum FileRefusal {
    Unreadable(io::Error),
    /// Over the size limit of a kernel manifest, which the Runtime also sets on
    /// a campaign result and on its signature.
    TooLong {
        limit: usize,
    },
    NotText,
}

impl fmt::Display for FileRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(error) => write!(f, "{error}"),
            Self::TooLong { limit } => write!(f, "longer than {limit} bytes"),
            Self::NotText => f.write_str("not UTF-8 text"),
        }
    }
}

impl Error for FileRefusal {}

/// The text of a file, which is not read past the size limit.
pub fn read_file(path: &Path) -> Result<String, FileRefusal> {
    let limit = KernelManifestLimits::default().max_manifest_bytes;
    let mut bytes = Vec::new();
    // One byte more tells a file over the limit from one that just fits.
    File::open(path)
        .and_then(|file| file.take(limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(FileRefusal::Unreadable)?;
    if bytes.len() > limit {
        return Err(FileRefusal::TooLong { limit });
    }
    String::from_utf8(bytes).map_err(|_| FileRefusal::NotText)
}

/// Reads an Ed25519 private key in PKCS#8 PEM, as
/// `openssl genpkey -algorithm ed25519` writes it.
pub fn read_key(pem: &str) -> Result<SigningKey, pkcs8::Error> {
    SigningKey::from_pkcs8_pem(pem)
}

/// Signs `document`, and returns what was signed. The key signs nothing but a
/// campaign result, and none that asks for a privilege: every Runtime refuses
/// those.
pub fn sign(
    document: &str,
    key: &SigningKey,
) -> Result<(KernelCampaignResult, SignatureRecord), KernelCampaignRefusal> {
    let result = KernelCampaignResult::parse(document)?;
    if let Some(privilege) = result.requested_privileges.first() {
        return Err(KernelCampaignRefusal::Privilege {
            privilege: privilege.clone(),
        });
    }
    let digest = signed_digest_string(&KernelBlobDigest::of_bytes(document.as_bytes()));
    let key_id = key_id_for(&key.verifying_key().to_bytes());
    let signature = key.sign(digest.as_bytes()).to_bytes();
    Ok((result, SignatureRecord::new(key_id, signature, digest)))
}

#[cfg(test)]
mod tests;
