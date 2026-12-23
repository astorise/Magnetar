//! Export and restore of a hybrid session on the tiny Qwen3.5 checkpoint
//! (`fixtures/qwen3_5/hybrid`): linear-attention layers keep a convolution
//! state and a delta-rule state and no K/V, the full-attention layers keep K/V.
//!
//! A session is exported at a committed token boundary and restored into a
//! session of a second loaded model on the same Reference CPU Provider. Every
//! later step of the restored session must give the logits, bit for bit, and
//! the tokens of the session that was never exported.

use crate::logit_comparison::{Format, cpu_providers, load_checkpoint};
use magnetar_runtime::inference_state::{
    ImportDestination, InferenceStateError, InferenceStateStore, StateAuthorization,
    StateCodecLimits, decode_envelope, encode_envelope,
};
use magnetar_runtime::{
    FirstNativeStepPhase, FirstNativeStepSession, ProductionLoadedModel, PromptInput,
    SamplingRngState, TokenId, inspectable_rng,
};
use std::collections::BTreeSet;

/// The reference prompt of the checkpoint (`fixtures/qwen3_5/README.md`).
const PROMPT: [TokenId; 18] = [
    5, 17, 33, 8, 41, 3, 60, 12, 9, 27, 44, 19, 7, 52, 30, 11, 38, 21,
];

/// Decode steps taken before the export, and the steps compared after it.
const BEFORE_EXPORT: usize = 3;
const AFTER_EXPORT: usize = 10;

const RESTORE_BUDGET: u64 = 1 << 30;

/// Loads the hybrid checkpoint on the shared Reference CPU Provider.
fn hybrid_model() -> ProductionLoadedModel {
    load_checkpoint(
        cpu_providers()[0].0.clone(),
        "qwen3_5",
        "hybrid",
        Format::HuggingFace,
        "qwen3_5_text",
        None,
    )
    .0
}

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

fn rng() -> SamplingRngState {
    inspectable_rng(&SamplingRngState::inspectable(vec![
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
    ]))
}

/// Lowest index of the largest logit, the greedy choice.
fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as TokenId
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

/// A session prefilled over the prompt with its first token committed and
/// `BEFORE_EXPORT` more decoded and committed, greedy.
fn committed_session(model: &mut ProductionLoadedModel) -> FirstNativeStepSession {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(PROMPT.to_vec()), 32)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    model
        .step_commit(&mut session, argmax(&logits))
        .expect("commit");
    for _ in 0..BEFORE_EXPORT {
        let logits = model.step_decode(&mut session).expect("decode");
        model
            .step_commit(&mut session, argmax(&logits))
            .expect("commit");
    }
    session
}

/// `count` greedy steps: each decodes, records the logits' bits and commits
/// the argmax. Returns the bits and the tokens.
fn continue_greedy(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    count: usize,
) -> (Vec<Vec<u32>>, Vec<TokenId>) {
    let mut rows = Vec::new();
    let mut tokens = Vec::new();
    for _ in 0..count {
        let logits = model.step_decode(session).expect("decode");
        let token = argmax(&logits);
        rows.push(bits(&logits));
        tokens.push(token);
        model.step_commit(session, token).expect("commit");
    }
    (rows, tokens)
}

fn restore(
    model: &mut ProductionLoadedModel,
    store: &mut InferenceStateStore,
    bytes: &[u8],
    committed: &[TokenId],
) -> Result<(FirstNativeStepSession, SamplingRngState), InferenceStateError> {
    model.step_import_state(
        store,
        bytes,
        &limits(),
        &destination(),
        PromptInput::TokenIds(PROMPT.to_vec()),
        32,
        committed,
    )
}

#[test]
fn a_restored_hybrid_session_continues_bit_for_bit_like_the_one_never_exported() {
    let mut source_model = hybrid_model();
    let mut destination_model = hybrid_model();
    let mut source = committed_session(&mut source_model);
    let committed = source.committed_tokens().to_vec();
    assert_eq!(committed.len(), BEFORE_EXPORT + 1);
    assert_eq!(source.phase(), FirstNativeStepPhase::Committed);

    let bytes = source_model
        .step_export_state(&source, &rng(), authorization("hybrid-greedy"), &limits())
        .expect("a hybrid session exports at a committed boundary");

    // The envelope declares the layers without K/V and carries both slots of
    // each linear-attention layer, at the position the K/V is at.
    let envelope = decode_envelope(&bytes, &limits()).expect("decodes");
    let section = envelope.recurrent.as_ref().expect("a recurrent section");
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 4);
    assert!(!section.kv_less_layers.is_empty());
    assert_eq!(section.committed_tokens, envelope.position.committed_tokens);
    let slots: BTreeSet<&str> = section
        .slots
        .iter()
        .map(|state| state.spec.slot.as_str())
        .collect();
    assert_eq!(slots, BTreeSet::from(["conv", "delta"]));
    for layer in &section.kv_less_layers {
        let slot_count = section
            .slots
            .iter()
            .filter(|state| state.spec.layer == *layer)
            .count();
        assert_eq!(
            slot_count, 2,
            "layer {layer} holds a conv and a delta state"
        );
    }
    // The state is not all zeros: restoring zeros would be a different state.
    assert!(
        section
            .slots
            .iter()
            .any(|state| state.bytes.iter().any(|byte| *byte != 0))
    );

    let (uninterrupted_rows, uninterrupted_tokens) =
        continue_greedy(&mut source_model, &mut source, AFTER_EXPORT);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (mut restored, restored_rng) =
        restore(&mut destination_model, &mut store, &bytes, &committed)
            .expect("a compatible hybrid snapshot restores");
    assert_eq!(restored.phase(), FirstNativeStepPhase::Committed);
    assert_eq!(restored.committed_tokens(), committed.as_slice());
    assert_eq!(restored_rng.expose(), rng().expose());
    let (rows, tokens) = continue_greedy(&mut destination_model, &mut restored, AFTER_EXPORT);

    assert_eq!(tokens, uninterrupted_tokens);
    for (step, (restored_row, expected_row)) in rows.iter().zip(&uninterrupted_rows).enumerate() {
        assert_eq!(restored_row, expected_row, "logits of step {step}");
    }
    assert!(
        uninterrupted_tokens.iter().collect::<BTreeSet<_>>().len() > 1,
        "a constant continuation would prove little"
    );
}

#[test]
fn a_hybrid_session_restores_into_a_session_of_the_same_model_too() {
    let mut model = hybrid_model();
    let mut source = committed_session(&mut model);
    let committed = source.committed_tokens().to_vec();
    let bytes = model
        .step_export_state(&source, &rng(), authorization("hybrid-same"), &limits())
        .expect("export");
    let (expected_rows, expected_tokens) = continue_greedy(&mut model, &mut source, AFTER_EXPORT);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (mut restored, _) = restore(&mut model, &mut store, &bytes, &committed).expect("restore");
    let (rows, tokens) = continue_greedy(&mut model, &mut restored, AFTER_EXPORT);
    assert_eq!(tokens, expected_tokens);
    assert_eq!(rows, expected_rows);
}

#[test]
fn a_hybrid_session_is_not_exported_while_a_step_is_pending() {
    let mut model = hybrid_model();
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(PROMPT.to_vec()), 32)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    // The prefill wrote its recurrent state as pending; it is not a boundary.
    assert_eq!(session.phase(), FirstNativeStepPhase::PrefillPending);
    let refused = |model: &mut ProductionLoadedModel, session: &FirstNativeStepSession| {
        model.step_export_state(session, &rng(), authorization("pending"), &limits())
    };
    assert!(matches!(
        refused(&mut model, &session),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));
    model
        .step_commit(&mut session, argmax(&logits))
        .expect("commit");
    model.step_decode(&mut session).expect("decode");
    assert_eq!(session.phase(), FirstNativeStepPhase::DecodePending);
    assert!(matches!(
        refused(&mut model, &session),
        Err(InferenceStateError::CaptureUnsupported { .. })
    ));
}

#[test]
fn a_refused_hybrid_restore_binds_nothing_and_leaves_the_destination_usable() {
    let mut source_model = hybrid_model();
    let mut destination_model = hybrid_model();
    let mut source = committed_session(&mut source_model);
    let committed = source.committed_tokens().to_vec();
    let bytes = source_model
        .step_export_state(&source, &rng(), authorization("hybrid-refusals"), &limits())
        .expect("export");
    let (expected_rows, expected_tokens) =
        continue_greedy(&mut source_model, &mut source, AFTER_EXPORT);

    let attempt = |model: &mut ProductionLoadedModel, bytes: &[u8], committed: &[TokenId]| {
        let mut store = InferenceStateStore::new(RESTORE_BUDGET);
        let refusal = restore(model, &mut store, bytes, committed).err();
        assert_eq!(store.reserved_bytes(), 0);
        refusal
    };

    // One bit anywhere in the recurrent section: the last bytes of the body
    // are the last slot's payload.
    for from_end in [40, 100, 400, 2000] {
        let mut corrupted = bytes.clone();
        let at = corrupted.len() - from_end;
        corrupted[at] ^= 0x01;
        assert!(
            attempt(&mut destination_model, &corrupted, &committed).is_some(),
            "a bit flipped {from_end} bytes from the end"
        );
    }
    // The same flip with a valid checksum: the section's own digest refuses it.
    let mut envelope = decode_envelope(&bytes, &limits()).expect("decodes");
    envelope.recurrent.as_mut().unwrap().slots[0].bytes[0] ^= 0x01;
    assert!(encode_envelope(&envelope, &limits()).is_err());
    // Other committed tokens than the ones the state was made from.
    let mut other = committed.clone();
    *other.last_mut().unwrap() ^= 1;
    assert_eq!(
        attempt(&mut destination_model, &bytes, &other),
        Some(InferenceStateError::TokenIdentityMismatch)
    );
    // A shorter committed history cannot cut the recurrent state back.
    assert!(attempt(&mut destination_model, &bytes, &committed[..2]).is_some());
    // An envelope stripped of its recurrent section cannot even be written: it
    // no longer says why some layers have no K/V.
    let mut stripped = decode_envelope(&bytes, &limits()).expect("decodes");
    stripped.recurrent = None;
    assert_eq!(
        encode_envelope(&stripped, &limits()),
        Err(InferenceStateError::Malformed { field: "blob_size" })
    );

    // After all of that the destination restores the real envelope and its
    // continuation is the one the source gave.
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (mut restored, _) =
        restore(&mut destination_model, &mut store, &bytes, &committed).expect("restore");
    let (rows, tokens) = continue_greedy(&mut destination_model, &mut restored, AFTER_EXPORT);
    assert_eq!(tokens, expected_tokens);
    assert_eq!(rows, expected_rows);
}
