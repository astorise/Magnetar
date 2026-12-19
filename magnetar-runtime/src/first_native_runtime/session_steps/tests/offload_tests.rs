//! Unit tests: offloading a step session into a tier store and restoring it.

use super::super::offload::*;
use super::*;
use crate::GenerationParameters;
use crate::inference_state::{
    ImportDestination, InferenceStateStore, StateAuthorization, StateCodecLimits,
};
use crate::kv_cache::KvCacheId;
use crate::kv_tier_store::{KvTier, KvTierError, KvTierStore, ReprefillModel, TierSpec};
use std::collections::BTreeSet;

const PROMPT: &str = "abcdefgh";
const RESTORE_BUDGET: u64 = 1 << 30;
const LARGE_BOUND: u64 = 1 << 30;

fn limits() -> StateCodecLimits {
    StateCodecLimits::default()
}

fn authorization(envelope_id: &str) -> StateAuthorization {
    StateAuthorization {
        tenant: "tenant-a".into(),
        source_node: "node-a".into(),
        destination_nodes: BTreeSet::from(["node-b".to_string()]),
        envelope_id: envelope_id.into(),
        single_use: false,
        expires_at_millis: None,
    }
}

fn destination() -> ImportDestination {
    ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 4096,
        max_state_bytes: 1 << 30,
        accept_unidentified_state: false,
    }
}

fn seeded_parameters() -> GenerationParameters {
    let mut parameters = GenerationParameters::greedy();
    parameters.greedy = false;
    parameters.sampling_enabled = true;
    parameters.temperature = 1.0;
    parameters.seed = Some(42);
    parameters
}

fn entry_id(name: &str) -> KvCacheId {
    KvCacheId::new(name).expect("a valid cache id")
}

/// A Ram-only tier store with the given transfer bound and re-prefill cost.
fn tiers(max_transfer_bytes: u64, units_per_token: u64) -> KvTierStore {
    KvTierStore::new(
        &[TierSpec {
            tier: KvTier::Ram,
            capacity_bytes: 1 << 30,
            fixed_units: 10,
            units_per_kib: 1,
        }],
        max_transfer_bytes,
        ReprefillModel { units_per_token },
    )
    .expect("a valid tier store")
}

fn begin(model: &mut ProductionLoadedModel, max_new: usize) -> FirstNativeStepSession {
    model
        .begin_step_session(PromptInput::PlainText(PROMPT.into()), max_new)
        .expect("session begins")
}

/// Prefills, then commits `count` greedy tokens, leaving the session at a
/// committed boundary.
fn commit_greedy(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    count: usize,
) -> Vec<TokenId> {
    let mut logits = model.step_prefill(session).expect("prefill");
    let mut tokens = Vec::new();
    loop {
        let token = greedy_token_from_logits(&logits).expect("non-empty logits");
        model.step_commit(session, token).expect("commit");
        tokens.push(token);
        if tokens.len() == count {
            return tokens;
        }
        logits = model.step_decode(session).expect("decode");
    }
}

fn continue_greedy(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    count: usize,
) -> Vec<TokenId> {
    (0..count)
        .map(|_| {
            let logits = model.step_decode(session).expect("decode");
            let token = greedy_token_from_logits(&logits).expect("non-empty logits");
            model.step_commit(session, token).expect("commit");
            token
        })
        .collect()
}

/// A seeded session's first `count` tokens, each selected with the threaded
/// sampling state, and the state after the last selection.
fn seeded_prefix(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    count: usize,
) -> (Vec<TokenId>, SamplingRngState) {
    session.set_selection(&seeded_parameters());
    let logits = model.step_prefill(session).expect("prefill");
    let (first, rng) = session.select_token_threaded(logits, None).expect("select");
    model.step_commit(session, first).expect("commit");
    let mut tokens = vec![first];
    let mut rng = rng.expect("a stochastic selection advances the stream");
    while tokens.len() < count {
        let logits = model.step_decode(session).expect("decode");
        let (token, advanced) = session
            .select_token_threaded(logits, Some(&rng))
            .expect("select");
        rng = advanced.expect("stream advances");
        model.step_commit(session, token).expect("commit");
        tokens.push(token);
    }
    (tokens, rng)
}

fn continue_threaded(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    mut rng: SamplingRngState,
    count: usize,
) -> Vec<TokenId> {
    (0..count)
        .map(|_| {
            let logits = model.step_decode(session).expect("decode");
            let (token, advanced) = session
                .select_token_threaded(logits, Some(&rng))
                .expect("select");
            rng = advanced.expect("stream advances");
            model.step_commit(session, token).expect("commit");
            token
        })
        .collect()
}

/// Offloads `source` into `tiers` as `id`, with an inspectable RNG state.
fn offload(
    model: &mut ProductionLoadedModel,
    tiers: &mut KvTierStore,
    id: &KvCacheId,
    source: &FirstNativeStepSession,
    rng: &SamplingRngState,
    envelope_id: &str,
) -> Result<SessionOffloadReceipt, SessionOffloadError> {
    model.offload_step_session(
        tiers,
        id,
        KvTier::Ram,
        source,
        rng,
        authorization(envelope_id),
        &limits(),
    )
}

fn restore(
    model: &mut ProductionLoadedModel,
    tiers: &mut KvTierStore,
    id: &KvCacheId,
    inference: &mut InferenceStateStore,
    committed: &[TokenId],
    choice: RestoreChoice,
) -> Result<SessionRestore, SessionOffloadError> {
    model.restore_step_session(
        tiers,
        id,
        inference,
        &limits(),
        &destination(),
        PromptInput::PlainText(PROMPT.into()),
        16,
        committed,
        choice,
    )
}

#[test]
fn greedy_offload_then_restore_continues_like_uninterrupted_generation() {
    let mut model = loaded_model();
    let mut reference = begin(&mut model, 16);
    let uninterrupted = commit_greedy(&mut model, &mut reference, 8);
    assert_ne!(
        uninterrupted.iter().collect::<BTreeSet<_>>().len(),
        1,
        "the reference must not be constant, or it proves nothing"
    );

    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("greedy-offload");
    let mut tiers = tiers(LARGE_BOUND, 0);
    offload(&mut model, &mut tiers, &id, &source, &rng, "greedy-offload")
        .expect("a committed session offloads");
    model.step_cancel(&mut source).expect("source ends");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    let restored = restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::default(),
    );
    let SessionRestore::Restored { mut session, .. } = restored.expect("the entry restores") else {
        panic!("the default choice restores");
    };
    assert_eq!(session.committed_tokens(), prefix.as_slice());
    let mut continued = prefix.clone();
    continued.extend(continue_greedy(&mut model, &mut session, 5));
    assert_eq!(continued, uninterrupted);
}

#[test]
fn seeded_stochastic_offload_then_restore_continues_like_uninterrupted_generation() {
    let mut model = loaded_model();
    let mut reference = begin(&mut model, 16);
    let (reference_prefix, reference_rng) = seeded_prefix(&mut model, &mut reference, 3);
    let uninterrupted = {
        let mut tokens = reference_prefix.clone();
        tokens.extend(continue_threaded(
            &mut model,
            &mut reference,
            reference_rng,
            5,
        ));
        tokens
    };

    let mut source = begin(&mut model, 16);
    let (prefix, rng) = seeded_prefix(&mut model, &mut source, 3);
    assert_eq!(prefix, reference_prefix);
    let id = entry_id("seeded-offload");
    let mut tiers = tiers(LARGE_BOUND, 0);
    offload(
        &mut model,
        &mut tiers,
        &id,
        &source,
        &inspectable_rng(&rng),
        "seeded-offload",
    )
    .expect("a committed session offloads");
    model.step_cancel(&mut source).expect("source ends");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    let SessionRestore::Restored {
        mut session,
        rng: restored_rng,
        ..
    } = restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::default(),
    )
    .expect("the entry restores")
    else {
        panic!("the default choice restores");
    };
    session.set_selection(&seeded_parameters());
    let mut continued = prefix.clone();
    continued.extend(continue_threaded(&mut model, &mut session, restored_rng, 5));
    assert_eq!(continued, uninterrupted);
}

#[test]
fn a_corrupted_entry_is_refused_by_the_integrity_check_and_publishes_nothing() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let id = entry_id("corrupted");
    let mut tiers = tiers(LARGE_BOUND, 0);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    offload(&mut model, &mut tiers, &id, &source, &rng, "corrupted")
        .expect("a committed session offloads");
    tiers.tamper_entry_for_test(&id, 17);

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::default(),
    );
    assert!(matches!(
        refused.err(),
        Some(SessionOffloadError::Tier(KvTierError::Corrupted { .. }))
    ));
    assert_eq!(inference.reserved_bytes(), 0, "nothing was admitted");
    assert_eq!(inference.consumed_envelope_count(), 0);
    assert!(
        tiers.contains(&id),
        "the corrupted entry is kept, not consumed"
    );
}

#[test]
fn an_offload_larger_than_the_declared_bound_is_refused_and_stores_nothing() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("bounded");

    // The envelope's size, learnt from an offload with no practical bound.
    let mut probe = tiers(LARGE_BOUND, 0);
    let size = offload(&mut model, &mut probe, &id, &source, &rng, "bounded-probe")
        .expect("probe offload")
        .bytes;

    let mut below = tiers(size - 1, 0);
    let refused = offload(&mut model, &mut below, &id, &source, &rng, "bounded-below");
    assert!(matches!(
        refused.err(),
        Some(SessionOffloadError::Tier(KvTierError::TransferTooLarge {
            limit,
            requested,
        })) if limit == size - 1 && requested == size
    ));
    assert!(!below.contains(&id));
    assert_eq!(below.used_bytes(KvTier::Ram), 0);

    let mut exact = tiers(size, 0);
    let receipt = offload(&mut model, &mut exact, &id, &source, &rng, "bounded-exact")
        .expect("an offload of exactly the bound is accepted");
    assert_eq!(receipt.bytes, size);
    assert!(exact.contains(&id));
}

#[test]
fn default_restore_always_restores_even_when_reprefill_is_cheaper() {
    assert_eq!(RestoreChoice::default(), RestoreChoice::AlwaysRestore);
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("always");
    // Re-prefill costs nothing, so it is the cheaper path by declared cost.
    let mut tiers = tiers(LARGE_BOUND, 0);
    offload(&mut model, &mut tiers, &id, &source, &rng, "always")
        .expect("a committed session offloads");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    match restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::AlwaysRestore,
    )
    .expect("the entry restores")
    {
        SessionRestore::Restored { cost, .. } => assert!(!cost.restore_is_cheaper()),
        SessionRestore::Reprefill { .. } => panic!("the default restores regardless of cost"),
    }
}

#[test]
fn cheaper_choice_reprefills_when_reprefill_is_cheaper_and_keeps_the_entry() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("cheaper-reprefill");
    let mut tiers = tiers(LARGE_BOUND, 0);
    offload(
        &mut model,
        &mut tiers,
        &id,
        &source,
        &rng,
        "cheaper-reprefill",
    )
    .expect("a committed session offloads");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    match restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::CheaperOfRestoreAndReprefill,
    )
    .expect("the cost comparison succeeds")
    {
        SessionRestore::Reprefill { cost } => {
            assert!(cost.restore_units >= cost.reprefill_units);
        }
        SessionRestore::Restored { .. } => panic!("re-prefill is cheaper, so no restore"),
    }
    assert!(tiers.contains(&id), "a declined restore keeps the entry");
    assert_eq!(inference.reserved_bytes(), 0, "nothing was admitted");
}

#[test]
fn cheaper_choice_restores_when_restore_is_cheaper() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("cheaper-restore");
    // Re-prefill is far dearer than a transfer of the entry.
    let mut tiers = tiers(LARGE_BOUND, 1_000_000);
    offload(
        &mut model,
        &mut tiers,
        &id,
        &source,
        &rng,
        "cheaper-restore",
    )
    .expect("a committed session offloads");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    match restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::CheaperOfRestoreAndReprefill,
    )
    .expect("the entry restores")
    {
        SessionRestore::Restored { cost, .. } => assert!(cost.restore_is_cheaper()),
        SessionRestore::Reprefill { .. } => panic!("restore is cheaper, so it restores"),
    }
}

#[test]
fn a_restored_entry_is_consumed_and_cannot_be_restored_twice() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = commit_greedy(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let id = entry_id("consumed");
    let mut tiers = tiers(LARGE_BOUND, 0);
    offload(&mut model, &mut tiers, &id, &source, &rng, "consumed")
        .expect("a committed session offloads");

    let mut inference = InferenceStateStore::new(RESTORE_BUDGET);
    restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::AlwaysRestore,
    )
    .expect("the first restore succeeds");
    assert!(!tiers.contains(&id));
    assert_eq!(tiers.used_bytes(KvTier::Ram), 0);
    let again = restore(
        &mut model,
        &mut tiers,
        &id,
        &mut inference,
        &prefix,
        RestoreChoice::AlwaysRestore,
    );
    assert!(matches!(
        again.err(),
        Some(SessionOffloadError::Tier(KvTierError::NotStored(_)))
    ));
}

/// The offload API's choice and outcome types are nameable through the public
/// `first_native_runtime` surface, next to `FirstNativeStepSession`.
#[test]
fn the_offload_types_are_nameable_through_the_public_surface() {
    use crate::first_native_runtime as public;
    let choice = public::RestoreChoice::AlwaysRestore;
    assert_eq!(choice, RestoreChoice::AlwaysRestore);
    fn outcome_is_matchable(outcome: public::SessionRestore) -> bool {
        matches!(outcome, public::SessionRestore::Restored { .. })
    }
    let _ = outcome_is_matchable;
    let _: Option<public::SessionOffloadError> = None;
    let _: Option<public::SessionOffloadReceipt> = None;
}
