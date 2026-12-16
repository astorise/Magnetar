//! Raw and redacted access traces.
//!
//! A raw trace is what an instrumented source writes: one access per
//! record, each with the source's own label for the item (a tensor or expert
//! name) and the item's size in bytes. [`redact`] is the only way to get a
//! trace out of this crate's export path. It replaces every label with an
//! opaque [`ItemId`] assigned by first appearance, so the export holds the
//! access sequence and sizes but no label, path, secret or content. A label
//! that looks sensitive is still mapped to an opaque id, but it marks the
//! oracle unavailable, as the change's failure case requires.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The only format version this crate reads or writes.
pub const ACCESS_TRACE_FORMAT_VERSION: u32 = 1;

/// Opaque index of one item (tensor or expert matrix) within a trace.
pub type ItemId = u32;

/// One access as the instrumented source recorded it. Not exported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawAccess {
    /// The source's label for the item. Never leaves [`redact`] as text.
    pub identity: String,
    /// Size of the item in bytes. Every access to one identity must agree.
    pub bytes: u64,
}

/// A complete access trace before redaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawAccessTrace {
    pub format_version: u32,
    /// Whether the trace holds every access of the run, so the future use
    /// of every item is known. A trace captured for a window only is not
    /// complete, and cannot drive the offline oracle.
    pub complete_future: bool,
    pub accesses: Vec<RawAccess>,
}

/// One access of a redacted trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedAccess {
    pub item: ItemId,
    pub bytes: u64,
}

/// Why the offline oracle cannot be used on a trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableReason {
    /// The trace does not hold every access, so future use is incomplete.
    IncompleteFutureAccess,
    /// The trace carries an identity that looks sensitive.
    SensitiveIdentity,
}

/// Whether the offline-optimum oracle may be reported for a trace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum OracleStatus {
    Available,
    Unavailable { reasons: Vec<UnavailableReason> },
}

/// A trace ready to export or simulate. Its fields are the whole export:
/// nothing here holds a label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedTrace {
    pub format_version: u32,
    /// Copied from the raw trace; governs prefetch, which needs the future.
    pub future_complete: bool,
    pub oracle: OracleStatus,
    /// How many distinct identities looked sensitive. A count only.
    pub sensitive_identities: u32,
    /// Number of distinct items, which are `0..items`.
    pub items: u32,
    pub accesses: Vec<RedactedAccess>,
}

/// Why a raw trace cannot be redacted. Messages name an access index, never
/// the label, so an error cannot leak one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RedactError {
    UnsupportedFormatVersion { found: u32 },
    ZeroBytes { access: usize },
    InconsistentSize { access: usize },
    TooManyItems,
}

impl fmt::Display for RedactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFormatVersion { found } => {
                write!(f, "unsupported access trace format version {found}")
            }
            Self::ZeroBytes { access } => write!(f, "access {access} has zero bytes"),
            Self::InconsistentSize { access } => {
                write!(f, "access {access} disagrees with the item's earlier size")
            }
            Self::TooManyItems => write!(f, "trace has more items than an ItemId can index"),
        }
    }
}

impl std::error::Error for RedactError {}

/// Heuristic test for an identity that must not be exported as a label.
///
/// An identity is sensitive unless it is short, made only of ASCII letters,
/// digits, `.`, `_` and `-`, and carries no marker of a secret or a weight
/// file. Paths (`/`, `\`, `:`), whitespace, `=` and `@` all fail the test. It
/// is a conservative filter: sources should already label items opaquely.
pub fn is_sensitive_identity(identity: &str) -> bool {
    const MARKERS: [&str; 12] = [
        "secret",
        "token",
        "password",
        "passwd",
        "credential",
        "api_key",
        "apikey",
        "private_key",
        ".safetensors",
        ".gguf",
        ".bin",
        ".onnx",
    ];
    if identity.is_empty() || identity.len() > 128 {
        return true;
    }
    if !identity
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return true;
    }
    let lower = identity.to_ascii_lowercase();
    MARKERS.iter().any(|marker| lower.contains(marker))
}

/// Redacts a raw trace for export or simulation.
///
/// Items are numbered by first appearance. The raw labels are used only to
/// build that numbering and are dropped on return. Each distinct sensitive
/// identity is counted once and marks the oracle unavailable.
pub fn redact(raw: &RawAccessTrace) -> Result<RedactedTrace, RedactError> {
    if raw.format_version != ACCESS_TRACE_FORMAT_VERSION {
        return Err(RedactError::UnsupportedFormatVersion {
            found: raw.format_version,
        });
    }
    let mut ids: HashMap<&str, ItemId> = HashMap::new();
    let mut sizes: Vec<u64> = Vec::new();
    let mut sensitive_identities = 0u32;
    let mut accesses = Vec::with_capacity(raw.accesses.len());

    for (access_index, access) in raw.accesses.iter().enumerate() {
        if access.bytes == 0 {
            return Err(RedactError::ZeroBytes {
                access: access_index,
            });
        }
        let item = match ids.get(access.identity.as_str()) {
            Some(&item) => {
                if sizes[item as usize] != access.bytes {
                    return Err(RedactError::InconsistentSize {
                        access: access_index,
                    });
                }
                item
            }
            None => {
                let item = ItemId::try_from(ids.len()).map_err(|_| RedactError::TooManyItems)?;
                if is_sensitive_identity(&access.identity) {
                    sensitive_identities += 1;
                }
                ids.insert(access.identity.as_str(), item);
                sizes.push(access.bytes);
                item
            }
        };
        accesses.push(RedactedAccess {
            item,
            bytes: access.bytes,
        });
    }

    let mut reasons = Vec::new();
    if !raw.complete_future {
        reasons.push(UnavailableReason::IncompleteFutureAccess);
    }
    if sensitive_identities > 0 {
        reasons.push(UnavailableReason::SensitiveIdentity);
    }
    let oracle = if reasons.is_empty() {
        OracleStatus::Available
    } else {
        OracleStatus::Unavailable { reasons }
    };
    Ok(RedactedTrace {
        format_version: ACCESS_TRACE_FORMAT_VERSION,
        future_complete: raw.complete_future,
        oracle,
        sensitive_identities,
        items: ItemId::try_from(ids.len()).map_err(|_| RedactError::TooManyItems)?,
        accesses,
    })
}

impl RedactedTrace {
    /// Serializes the redacted trace. The output is the export.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }

    /// Whether every item has the same size, so the oracle is exact.
    pub fn uniform_sizes(&self) -> bool {
        self.accesses.first().is_none_or(|first| {
            self.accesses
                .iter()
                .all(|access| access.bytes == first.bytes)
        })
    }
}

#[cfg(test)]
#[path = "trace_tests.rs"]
mod trace_tests;
