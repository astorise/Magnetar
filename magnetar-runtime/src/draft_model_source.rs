//! Admission of a draft-model source (`verify-speculative-and-mtp-generation`,
//! task 3.1).
//!
//! [`open_draft_model_source`] is the admission gate for a [`DraftModelSource`].
//! It refuses a draft Model Instance before the decoder is bound to the target.
//! It checks, in this order:
//!
//! 1. the draft instance passes the same [`ModelInstanceCreationChecks`] that
//!    creating an instance applies, so an untrusted artifact is refused;
//! 2. the decoder reports the tokenizer identity of the draft's tokenizer
//!    metadata, so the metadata the caller vouches for is the one in use;
//! 3. the special tokens agree: the same kinds, texts and ids on both sides.
//!
//! Only then does it call [`DraftModelSource::new`], which checks that the
//! target's and the draft's tokenizer identities (digest, vocabulary size and
//! family) agree and creates the request's KV ledger. The KV rows are advanced and trimmed by [`DraftModelSource`]; this
//! module keeps no bookkeeping of its own.
//!
//! Not done here: the trust signature of the draft artifact is checked by the
//! Model Instance loader that produces the checks passed in. This module loads
//! no Model Instance and has no production caller yet.

use crate::TokenId;
use crate::draft_source::{DraftDecoder, DraftModelSource, DraftSourceError, TokenizerIdentity};
use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::KvPagePool;
use crate::model_instance::ModelInstanceCreationChecks;
use crate::tokenizer::{SpecialTokenKind, TokenizerMetadata};
use std::collections::BTreeMap;
use std::{error::Error, fmt};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DraftModelAdmissionError {
    /// The draft instance fails its creation checks (untrusted or otherwise refused).
    InstanceRefused { message: String },
    /// The draft tokenizer is not the target's, or the decoder reports another one.
    TokenizerMismatch { message: String },
    /// The draft source refused for another reason (KV ledger or decoder).
    Source(DraftSourceError),
}

impl fmt::Display for DraftModelAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InstanceRefused { message } => {
                write!(f, "draft model admission refused: {message}")
            }
            Self::TokenizerMismatch { message } => {
                write!(f, "draft model tokenizer mismatch: {message}")
            }
            Self::Source(error) => write!(f, "draft model admission: {error}"),
        }
    }
}

impl Error for DraftModelAdmissionError {}

fn mismatch(message: String) -> DraftModelAdmissionError {
    DraftModelAdmissionError::TokenizerMismatch { message }
}

fn from_source(error: DraftSourceError) -> DraftModelAdmissionError {
    match error {
        DraftSourceError::TokenizerMismatch { message } => mismatch(message),
        other => DraftModelAdmissionError::Source(other),
    }
}

fn admit_instance(checks: &ModelInstanceCreationChecks) -> Result<(), DraftModelAdmissionError> {
    checks
        .validate()
        .map_err(|error| DraftModelAdmissionError::InstanceRefused {
            message: format!("{error:?}"),
        })
}

/// Special tokens keyed by kind and text. A kind may repeat (`Additional`), so
/// the text distinguishes the entries.
type SpecialTokenMap = BTreeMap<(SpecialTokenKind, String), TokenId>;

fn special_token_map(
    metadata: &TokenizerMetadata,
) -> Result<SpecialTokenMap, DraftModelAdmissionError> {
    let mut map = SpecialTokenMap::new();
    for token in metadata
        .special_tokens
        .iter()
        .chain(&metadata.additional_special_tokens)
    {
        if let Some(previous) = map.insert((token.kind, token.text.clone()), token.id)
            && previous != token.id
        {
            return Err(mismatch(format!(
                "special token {:?} {:?} is declared with two ids",
                token.kind, token.text
            )));
        }
    }
    Ok(map)
}

/// Refuses a draft tokenizer whose special tokens differ from the target's:
/// each kind and text must appear on both sides with the same id.
pub fn check_special_tokens(
    target: &TokenizerMetadata,
    draft: &TokenizerMetadata,
) -> Result<(), DraftModelAdmissionError> {
    let target_map = special_token_map(target)?;
    let draft_map = special_token_map(draft)?;
    for ((kind, text), id) in &target_map {
        match draft_map.get(&(*kind, text.clone())) {
            Some(draft_id) if draft_id == id => {}
            Some(draft_id) => {
                return Err(mismatch(format!(
                    "special token {kind:?} {text:?} is {draft_id} in the draft and {id} in the target"
                )));
            }
            None => {
                return Err(mismatch(format!(
                    "special token {kind:?} {text:?} is missing from the draft tokenizer"
                )));
            }
        }
    }
    for (kind, text) in draft_map.keys() {
        if !target_map.contains_key(&(*kind, text.clone())) {
            return Err(mismatch(format!(
                "special token {kind:?} {text:?} is declared by the draft tokenizer only"
            )));
        }
    }
    Ok(())
}

/// Builds a [`DraftModelSource`] for a request, after the admission checks
/// listed in the module documentation. `pool` must be a ledger pool, as
/// [`DraftModelSource::new`] requires.
pub fn open_draft_model_source<D: DraftDecoder>(
    decoder: D,
    target: &TokenizerMetadata,
    draft: &TokenizerMetadata,
    draft_checks: &ModelInstanceCreationChecks,
    pool: KvPagePool,
    sequence: KvCacheId,
) -> Result<DraftModelSource<D>, DraftModelAdmissionError> {
    admit_instance(draft_checks)?;
    let draft_identity = TokenizerIdentity::from_metadata(draft);
    if decoder.tokenizer_identity() != draft_identity {
        return Err(mismatch(
            "the draft decoder reports a tokenizer other than the draft tokenizer metadata".into(),
        ));
    }
    check_special_tokens(target, draft)?;
    let target_identity = TokenizerIdentity::from_metadata(target);
    DraftModelSource::new(decoder, &target_identity, pool, sequence).map_err(from_source)
}
