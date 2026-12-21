//! Draft sources behind one interface (`verify-speculative-and-mtp-generation`,
//! task 3.1).
//!
//! A [`DraftSource`] proposes up to `k` tokens from one request's own history
//! and, after each verification, learns how many of them were accepted. Two
//! sources exist here:
//!
//! - [`NgramDraftSource`] is stateless and implements the trait directly.
//! - [`DraftModelSource`] wraps a [`DraftDecoder`], the decode surface of a
//!   second Model Instance. It checks that the decoder's tokenizer is the
//!   target's tokenizer before it runs anything. Its own KV rows are counted in
//!   a request-owned [`KvPagePool`] ledger, advanced one row per decoded token
//!   and trimmed to the accepted prefix after each verification.
//!
//! Each source is owned by one request. Nothing here reads another request's
//! or session's tokens.
//!
//! This module does not load a Model Instance and does not check its trust
//! verification; the production decoder is expected to be built from an
//! instance that already passed loading.

use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::{KvPagePool, KvPagePoolError};
use crate::speculative_generation::NgramDraftSource;
use crate::{ModelDigest, TokenId, TokenizerFamily, TokenizerMetadata};
use std::fmt;

/// The part of a tokenizer that decides whether two models read the same
/// token ids. Two instances with equal identities can share drafts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenizerIdentity {
    pub digest: ModelDigest,
    pub vocabulary_size: u32,
    pub family: TokenizerFamily,
}

impl TokenizerIdentity {
    pub fn new(digest: ModelDigest, vocabulary_size: u32, family: TokenizerFamily) -> Self {
        Self {
            digest,
            vocabulary_size,
            family,
        }
    }

    pub fn from_metadata(metadata: &TokenizerMetadata) -> Self {
        Self {
            digest: metadata.digest.clone(),
            vocabulary_size: metadata.vocabulary_size,
            family: metadata.family.clone(),
        }
    }
}

/// Refuses a draft source whose tokenizer is not the target's. The digest is
/// compared first; vocabulary size and family are checked too, so a digest
/// the caller computed over a different artifact still fails closed.
pub fn check_tokenizer_identity(
    target: &TokenizerIdentity,
    draft: &TokenizerIdentity,
) -> Result<(), DraftSourceError> {
    if target.digest != draft.digest {
        return Err(DraftSourceError::TokenizerMismatch {
            message: "draft tokenizer digest differs from the target's".into(),
        });
    }
    if target.vocabulary_size != draft.vocabulary_size {
        return Err(DraftSourceError::TokenizerMismatch {
            message: format!(
                "draft vocabulary size {} differs from the target's {}",
                draft.vocabulary_size, target.vocabulary_size
            ),
        });
    }
    if target.family != draft.family {
        return Err(DraftSourceError::TokenizerMismatch {
            message: "draft tokenizer family differs from the target's".into(),
        });
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DraftSourceError {
    TokenizerMismatch { message: String },
    InvalidArgument { message: String },
    Decoder { message: String },
    Kv { message: String },
}

impl fmt::Display for DraftSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TokenizerMismatch { message } => {
                write!(f, "draft source refused: {message}")
            }
            Self::InvalidArgument { message } => write!(f, "draft source argument: {message}"),
            Self::Decoder { message } => write!(f, "draft decoder failed: {message}"),
            Self::Kv { message } => write!(f, "draft source KV: {message}"),
        }
    }
}

impl std::error::Error for DraftSourceError {}

impl From<KvPagePoolError> for DraftSourceError {
    fn from(error: KvPagePoolError) -> Self {
        Self::Kv {
            message: error.to_string(),
        }
    }
}

/// A proposer of draft tokens for one request.
pub trait DraftSource {
    /// Proposes up to `k` tokens after `history`, whose last token is the
    /// session's pending token. May return fewer than `k`, or none.
    fn propose(&mut self, history: &[TokenId], k: usize) -> Result<Vec<TokenId>, DraftSourceError>;

    /// Told how many of the last proposal's drafts the target accepted. The
    /// default does nothing, which suits a source with no state of its own.
    fn sync_after_verify(&mut self, accepted: usize) -> Result<(), DraftSourceError> {
        let _ = accepted;
        Ok(())
    }
}

impl DraftSource for NgramDraftSource {
    fn propose(&mut self, history: &[TokenId], k: usize) -> Result<Vec<TokenId>, DraftSourceError> {
        // The inherent method takes precedence over the trait method here.
        Ok(NgramDraftSource::propose(self, history, k))
    }
}

/// The decode surface of a second Model Instance that drafts for a target.
///
/// Rows are positional: a token fed at `position` writes that row, and the
/// caller feeds positions in order. [`DraftModelSource`] enforces that order
/// with the pool count, and calls [`DraftDecoder::truncate_rows`] whenever it
/// trims.
pub trait DraftDecoder {
    fn tokenizer_identity(&self) -> TokenizerIdentity;

    /// Feeds `token` at `position` and returns the greedy selection after it.
    fn decode_greedy(&mut self, position: usize, token: TokenId) -> Result<TokenId, String>;

    /// Drops every row at and beyond `rows`.
    fn truncate_rows(&mut self, rows: usize) -> Result<(), String>;
}

/// A draft source backed by a second Model Instance.
///
/// Invariant between calls: the pool's token count equals the decoder's row
/// count, and it is at most the history length given to the last `propose`
/// plus the drafts fed after it.
pub struct DraftModelSource<D: DraftDecoder> {
    decoder: D,
    pool: KvPagePool,
    sequence: KvCacheId,
    /// History length the last proposal was made for.
    anchor: usize,
    /// Drafts the last proposal returned.
    drafted: usize,
}

impl<D: DraftDecoder> DraftModelSource<D> {
    /// Binds a decoder to a target's tokenizer. `pool` must be a ledger pool
    /// (no row storage): the decoder keeps its own rows, and the pool counts
    /// them. Refused before any KV is created when the tokenizers differ.
    pub fn new(
        decoder: D,
        target: &TokenizerIdentity,
        mut pool: KvPagePool,
        sequence: KvCacheId,
    ) -> Result<Self, DraftSourceError> {
        check_tokenizer_identity(target, &decoder.tokenizer_identity())?;
        if pool.stores_rows() {
            return Err(DraftSourceError::InvalidArgument {
                message: "draft model KV is counted in a ledger pool; pass one without row storage"
                    .into(),
            });
        }
        pool.create_sequence(sequence.clone())?;
        Ok(Self {
            decoder,
            pool,
            sequence,
            anchor: 0,
            drafted: 0,
        })
    }

    /// Rows currently held for the draft model.
    pub fn rows(&self) -> Result<usize, DraftSourceError> {
        Ok(self.pool.token_count(&self.sequence)? as usize)
    }

    pub fn decoder(&self) -> &D {
        &self.decoder
    }

    fn feed(&mut self, position: usize, token: TokenId) -> Result<TokenId, DraftSourceError> {
        let rows = self.rows()?;
        if rows != position {
            return Err(DraftSourceError::InvalidArgument {
                message: format!("row {position} fed while the draft KV holds {rows} rows"),
            });
        }
        // Capacity is checked before the decoder writes its row, so a full
        // ledger leaves the decoder and the ledger in agreement.
        self.pool.check_append(&self.sequence, 1)?;
        let selection = self
            .decoder
            .decode_greedy(position, token)
            .map_err(|message| DraftSourceError::Decoder { message })?;
        self.pool.append_tokens(&self.sequence, 1)?;
        Ok(selection)
    }

    fn trim_to(&mut self, keep: usize) -> Result<(), DraftSourceError> {
        let rows = self.rows()?;
        if keep >= rows {
            return Ok(());
        }
        self.pool.truncate(&self.sequence, (rows - keep) as u32)?;
        self.decoder
            .truncate_rows(keep)
            .map_err(|message| DraftSourceError::Decoder { message })
    }
}

impl<D: DraftDecoder> DraftSource for DraftModelSource<D> {
    /// Feeds the history the draft KV does not hold yet, then `k - 1` drafts,
    /// so the `k` selections are the drafts. The rows written for drafts are
    /// provisional until [`DraftSource::sync_after_verify`] keeps them.
    fn propose(&mut self, history: &[TokenId], k: usize) -> Result<Vec<TokenId>, DraftSourceError> {
        let history_len = history.len();
        if history_len == 0 {
            return Err(DraftSourceError::InvalidArgument {
                message: "draft history must not be empty".into(),
            });
        }
        self.anchor = history_len;
        self.drafted = 0;
        if k == 0 {
            return Ok(Vec::new());
        }
        // The last history token must be fed to obtain the first selection.
        self.trim_to(history_len - 1)?;
        let start = self.rows()?;
        let mut first = None;
        for (position, &token) in history.iter().enumerate().skip(start) {
            first = Some(self.feed(position, token)?);
        }
        let Some(first) = first else {
            return Err(DraftSourceError::InvalidArgument {
                message: "draft KV already holds the history's last token".into(),
            });
        };
        let mut drafts = Vec::with_capacity(k);
        drafts.push(first);
        for step in 0..k - 1 {
            let position = history_len + step;
            let token = drafts[step];
            let selection = self.feed(position, token)?;
            drafts.push(selection);
        }
        self.drafted = drafts.len();
        Ok(drafts)
    }

    /// Keeps the rows of the history and of the accepted drafts; every row
    /// written past them is trimmed, and the next proposal feeds the target's
    /// correction and whatever follows it.
    fn sync_after_verify(&mut self, accepted: usize) -> Result<(), DraftSourceError> {
        if accepted > self.drafted {
            return Err(DraftSourceError::InvalidArgument {
                message: format!(
                    "{accepted} drafts accepted, but the last proposal had {}",
                    self.drafted
                ),
            });
        }
        self.trim_to(self.anchor + accepted)
    }
}
