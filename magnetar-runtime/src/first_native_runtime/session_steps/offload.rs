//! Opt-in offload and resume of a step session through a [`KvTierStore`]
//! (`quantize-and-tier-kv-storage`, D09 task 3.1).
//!
//! A step session's committed KV rows leave the engine as the envelope that
//! `step_export_state` writes, and the tier store holds those bytes as one
//! checksummed entry. Resume reads the entry back, checks its checksum, and
//! hands the bytes to `step_import_state`, so the envelope's integrity digest
//! and token-identity check apply as they do for any state transfer. Nothing
//! here changes the export or import themselves.
//!
//! Offload does not end the source session; the caller finishes or cancels it
//! to release its KV. A restore that succeeds consumes the tier entry, so the
//! same copy cannot be restored twice. A restore that fails leaves the entry
//! stored and publishes nothing.
//!
//! Restore is always taken by default. `RestoreChoice::CheaperOfRestoreAndReprefill`
//! compares the store's declared restore cost with its declared re-prefill cost
//! for the entry's rows, and asks the caller to re-prefill when that is the
//! cheaper path. The tier store's bounded transfer size applies to the entry,
//! so an entry larger than the declared bound is never stored.

use super::*;

use crate::inference_state::{
    ImportDestination, InferenceStateError, InferenceStateStore, StateAuthorization,
    StateCodecLimits, decode_envelope,
};
use crate::kv_cache::KvCacheId;
use crate::kv_tier_store::{CostComparison, KvTier, KvTierError, KvTierStore};

/// Which path a restore takes when both are available.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RestoreChoice {
    /// Restore whenever the entry is intact, whatever the declared costs say.
    #[default]
    AlwaysRestore,
    /// Restore only when its declared cost is strictly below re-prefill's.
    /// Otherwise nothing is restored and the caller re-prefills.
    CheaperOfRestoreAndReprefill,
}

/// The receipt of an offload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionOffloadReceipt {
    pub id: KvCacheId,
    pub tier: KvTier,
    /// Bytes of the stored envelope.
    pub bytes: u64,
    /// The declared transfer cost of the store, in units.
    pub transfer_units: u64,
}

/// The outcome of a restore.
pub enum SessionRestore {
    /// The entry was restored into a new step session at the committed
    /// boundary, and the entry was consumed.
    Restored {
        session: Box<FirstNativeStepSession>,
        rng: SamplingRngState,
        cost: CostComparison,
    },
    /// The caller asked for the cheaper path and re-prefill is cheaper. Nothing
    /// was restored; the entry stays stored and the caller re-prefills.
    Reprefill { cost: CostComparison },
}

/// Why an offload or restore was refused.
#[derive(Debug)]
pub enum SessionOffloadError {
    /// The session's state could not be exported.
    Export(InferenceStateError),
    /// The tier store refused the entry: a bound, a missing or corrupted
    /// entry, an unavailable tier, or a full tier.
    Tier(KvTierError),
    /// The envelope was refused on import, or could not be read for its cost.
    Restore(InferenceStateError),
}

impl ProductionLoadedModel {
    /// Exports the committed KV of `session` and stores it as entry `id` in
    /// `tier`. `rng` must be inspectable, as for `step_export_state`. The
    /// session is left as it was; the caller ends it.
    ///
    /// Refused, with nothing stored: an export the session cannot give, and an
    /// envelope larger than the tier store's declared transfer bound.
    #[allow(clippy::too_many_arguments)]
    pub fn offload_step_session(
        &mut self,
        tiers: &mut KvTierStore,
        id: &KvCacheId,
        tier: KvTier,
        session: &FirstNativeStepSession,
        rng: &SamplingRngState,
        authorization: StateAuthorization,
        limits: &StateCodecLimits,
    ) -> Result<SessionOffloadReceipt, SessionOffloadError> {
        let bytes = self
            .step_export_state(session, rng, authorization, limits)
            .map_err(SessionOffloadError::Export)?;
        let transfer_units = tiers
            .put_entry(id, tier, &bytes)
            .map_err(SessionOffloadError::Tier)?;
        Ok(SessionOffloadReceipt {
            id: id.clone(),
            tier,
            bytes: bytes.len() as u64,
            transfer_units,
        })
    }

    /// Restores entry `id` into a new step session at `committed_tokens`.
    ///
    /// The entry's checksum is verified before anything else, so a corrupted
    /// entry is refused with `Tier(Corrupted)` and `step_import_state` is never
    /// reached. The import then runs the envelope's own checks; a refusal there
    /// leaves the entry stored. A successful restore consumes the entry.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_step_session(
        &mut self,
        tiers: &mut KvTierStore,
        id: &KvCacheId,
        inference: &mut InferenceStateStore,
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        prompt: PromptInput,
        max_new_tokens: usize,
        committed_tokens: &[TokenId],
        choice: RestoreChoice,
    ) -> Result<SessionRestore, SessionOffloadError> {
        let bytes = tiers
            .read_entry(id)
            .map_err(SessionOffloadError::Tier)?
            .to_vec();
        let envelope = decode_envelope(&bytes, limits).map_err(SessionOffloadError::Restore)?;
        let cost = tiers
            .compare_entry_cost(id, envelope.position.committed_tokens)
            .map_err(SessionOffloadError::Tier)?;
        if choice == RestoreChoice::CheaperOfRestoreAndReprefill && !cost.restore_is_cheaper() {
            return Ok(SessionRestore::Reprefill { cost });
        }
        let (session, rng) = self
            .step_import_state(
                inference,
                &bytes,
                limits,
                destination,
                prompt,
                max_new_tokens,
                committed_tokens,
            )
            .map_err(SessionOffloadError::Restore)?;
        tiers.discard_entry(id).map_err(SessionOffloadError::Tier)?;
        Ok(SessionRestore::Restored {
            session: Box::new(session),
            rng,
            cost,
        })
    }
}
