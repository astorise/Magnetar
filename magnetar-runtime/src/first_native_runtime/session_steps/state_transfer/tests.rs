//! Unit tests for the state export of step sessions.

use super::super::super::production::*;
use super::super::super::tests::*;
use super::super::*;
use super::*;
use crate::GenerationParameters;
use crate::inference_state::decode_envelope;
use std::collections::BTreeSet;

const PROMPT: &str = "abcdefgh";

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

/// The production model the step API runs on, as the step-session tests load it.
fn loaded_model() -> ProductionLoadedModel {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("production loading succeeds")
}

fn begin(model: &mut ProductionLoadedModel, max_new: usize) -> FirstNativeStepSession {
    model
        .begin_step_session(PromptInput::PlainText(PROMPT.into()), max_new)
        .expect("session begins")
}

/// Prefills the prompt, then commits `count` greedy tokens. The session is
/// left at a committed token boundary.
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

#[test]
fn export_at_a_committed_boundary_carries_the_committed_rows_and_the_model_identity() {
    let mut model = loaded_model();
    let mut session = begin(&mut model, 8);
    let tokens = commit_greedy(&mut model, &mut session, 3);
    let prompt_len = session.prompt_token_count();
    let rng = SamplingRngState::inspectable(vec![7, 7, 7, 7, 1, 2, 3, 4]);

    let bytes = model
        .step_export_state(&session, &rng, authorization("export-boundary"), &limits())
        .expect("a committed session exports");
    let envelope = decode_envelope(&bytes, &limits()).expect("the export decodes");

    // The last committed token is not yet in the cache: the rows are the prompt
    // plus every committed token but the last.
    assert_eq!(tokens.len(), 3);
    assert_eq!(
        u64::from(envelope.position.committed_tokens),
        prompt_len + tokens.len() as u64 - 1
    );
    assert_eq!(envelope.position.position_start, 0);
    assert_eq!(
        envelope.identity.model_digest,
        model.fixture.manifest.id.digest.value
    );
    assert_eq!(envelope.rng_state, rng.expose().unwrap().to_vec());
    assert_eq!(
        envelope.blobs.len(),
        2 * envelope.layout.layer_count as usize
    );
    assert_eq!(encode_envelope(&envelope, &limits()).unwrap(), bytes);
}

#[test]
fn export_is_refused_until_the_session_is_at_a_committed_boundary() {
    let mut model = loaded_model();
    let rng = SamplingRngState::inspectable(vec![0; 8]);
    let mut session = begin(&mut model, 4);
    let refused = |model: &mut ProductionLoadedModel, session: &FirstNativeStepSession| {
        model
            .step_export_state(session, &rng, authorization("refused"), &limits())
            .unwrap_err()
    };

    // Open: nothing has been written yet.
    assert!(matches!(
        refused(&mut model, &session),
        InferenceStateError::CaptureUnsupported { .. }
    ));

    // Prefill ran but its token is not committed: a pending step's rows are not state.
    let logits = model.step_prefill(&mut session).expect("prefill");
    assert!(matches!(
        refused(&mut model, &session),
        InferenceStateError::CaptureUnsupported { .. }
    ));

    let token = greedy_token_from_logits(&logits).expect("non-empty logits");
    model.step_commit(&mut session, token).expect("commit");
    model.step_decode(&mut session).expect("decode");
    assert!(matches!(
        refused(&mut model, &session),
        InferenceStateError::CaptureUnsupported { .. }
    ));
}

#[test]
fn a_threaded_sampling_state_exports_as_its_stream_position() {
    let mut model = loaded_model();
    let mut session = begin(&mut model, 4);
    let mut parameters = GenerationParameters::greedy();
    parameters.greedy = false;
    parameters.sampling_enabled = true;
    parameters.temperature = 1.0;
    parameters.seed = Some(42);
    session.set_selection(&parameters);
    let logits = model.step_prefill(&mut session).expect("prefill");
    // Opaque states from the sampler are refused by the capture; the inspectable
    // form of the same position is accepted and carries the position exactly.
    let (token, advanced) = session
        .select_token_threaded(logits, None)
        .expect("selection");
    let advanced = advanced.expect("a stochastic selection advances the stream");
    assert!(advanced.expose().is_none());
    model.step_commit(&mut session, token).expect("commit");
    let rng = inspectable_rng(&advanced);
    assert_eq!(rng.stream_position(), advanced.stream_position());

    let bytes = model
        .step_export_state(&session, &rng, authorization("threaded"), &limits())
        .expect("export with the inspectable position");
    let envelope = decode_envelope(&bytes, &limits()).unwrap();
    assert_eq!(envelope.rng_state, advanced.stream_position().to_le_bytes());
}

// ---- restore: continuation equality and fail-closed refusals ----------------

const RESTORE_BUDGET: u64 = 1 << 30;

fn destination() -> ImportDestination {
    ImportDestination {
        tenant: "tenant-a".into(),
        local_node: "node-b".into(),
        trusted_sources: BTreeSet::from(["node-a".to_string()]),
        now_millis: 0,
        max_committed_tokens: 4096,
        max_state_bytes: 1 << 30,
    }
}

/// An export that is single-use, as a transfer is, to exercise the replay ledger.
fn single_use_authorization(envelope_id: &str) -> StateAuthorization {
    StateAuthorization {
        single_use: true,
        ..authorization(envelope_id)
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

/// Greedy tokens from `session`, `count` of them, each a decode and a commit.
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

/// Seeded stochastic tokens, threading the sampling state `rng` through each step.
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
                .expect("selection");
            rng = advanced.expect("a stochastic selection advances the stream");
            model.step_commit(session, token).expect("commit");
            token
        })
        .collect()
}

/// A session prefilled and committed to `count` tokens, greedy. Returns its
/// tokens; the session sits at a committed boundary.
fn committed_greedy_prefix(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    count: usize,
) -> Vec<TokenId> {
    commit_greedy(model, session, count)
}

#[test]
fn greedy_continuation_after_restore_equals_uninterrupted_generation() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("greedy"), &limits())
        .expect("export at the boundary");
    // Uninterrupted: the source keeps generating past the snapshot.
    let mut uninterrupted = prefix.clone();
    uninterrupted.extend(continue_greedy(&mut model, &mut source, 5));

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (mut restored, _) = model
        .step_import_state(
            &mut store,
            &bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            16,
            &prefix,
        )
        .expect("a compatible snapshot restores");
    assert_eq!(restored.phase(), FirstNativeStepPhase::Committed);
    assert_eq!(restored.committed_tokens(), prefix.as_slice());
    let continued = continue_greedy(&mut model, &mut restored, 5);

    assert_eq!(continued, uninterrupted[prefix.len()..]);
    assert_ne!(
        uninterrupted.iter().collect::<BTreeSet<_>>().len(),
        1,
        "the continuation must not be constant, or it proves nothing"
    );
}

#[test]
fn seeded_stochastic_continuation_after_restore_equals_uninterrupted_generation() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    source.set_selection(&seeded_parameters());
    let logits = model.step_prefill(&mut source).expect("prefill");
    let (first, mut rng) = source.select_token_threaded(logits, None).expect("select");
    model.step_commit(&mut source, first).expect("commit");
    let mut prefix = vec![first];
    let mut rng_now = rng.take().expect("stream advances");
    for _ in 0..2 {
        let logits = model.step_decode(&mut source).expect("decode");
        let (token, advanced) = source
            .select_token_threaded(logits, Some(&rng_now))
            .expect("select");
        rng_now = advanced.expect("stream advances");
        model.step_commit(&mut source, token).expect("commit");
        prefix.push(token);
    }
    // The snapshot carries the stream position the source had reached.
    let snapshot_rng = inspectable_rng(&rng_now);
    let bytes = model
        .step_export_state(
            &source,
            &snapshot_rng,
            authorization("stochastic"),
            &limits(),
        )
        .expect("export at the boundary");

    let uninterrupted = continue_threaded(&mut model, &mut source, rng_now.clone(), 5);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (mut restored, restored_rng) = model
        .step_import_state(
            &mut store,
            &bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            16,
            &prefix,
        )
        .expect("a compatible snapshot restores");
    restored.set_selection(&seeded_parameters());
    assert_eq!(
        restored_rng.stream_position(),
        rng_now.stream_position(),
        "the restored RNG resumes the same stream position"
    );
    let continued = continue_threaded(&mut model, &mut restored, restored_rng, 5);

    assert_eq!(continued, uninterrupted);
}

#[test]
fn a_restored_session_publishes_nothing_on_any_refusal() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("refusals"), &limits())
        .expect("export");
    let good = decode_envelope(&bytes, &limits()).expect("decodes");
    let cache_count = |model: &ProductionLoadedModel| model.runtime.kv_caches().caches().count();
    let caches_before = cache_count(&model);

    let attempt = |model: &mut ProductionLoadedModel,
                   bytes: &[u8],
                   destination: &ImportDestination,
                   tokens: &[TokenId]| {
        let mut store = InferenceStateStore::new(RESTORE_BUDGET);
        let result = model.step_import_state(
            &mut store,
            bytes,
            &limits(),
            destination,
            PromptInput::PlainText(PROMPT.into()),
            8,
            tokens,
        );
        (
            result.err(),
            store.reserved_bytes(),
            store.consumed_envelope_count(),
        )
    };

    // Identity mismatch: a different model digest, re-encoded so the checksum holds.
    let mut other_model = good.clone();
    other_model.identity.model_digest = format!("sha256:{}", "b".repeat(64));
    let other_model = encode_envelope(&other_model, &limits()).expect("re-encodes");
    let (error, reserved, _) = attempt(&mut model, &other_model, &destination(), &prefix);
    assert!(matches!(
        error,
        Some(InferenceStateError::IncompatibleState {
            field: "model_digest"
        })
    ));
    assert_eq!(reserved, 0);

    // Other tenant.
    let mut other_tenant = destination();
    other_tenant.tenant = "tenant-b".into();
    let (error, reserved, _) = attempt(&mut model, &bytes, &other_tenant, &prefix);
    assert!(matches!(
        error,
        Some(InferenceStateError::Unauthorized { .. })
    ));
    assert_eq!(reserved, 0);

    // Corruption: one flipped bit in a K/V payload fails the checksum.
    let mut corrupted = bytes.clone();
    let middle = corrupted.len() / 2;
    corrupted[middle] ^= 0x01;
    let (error, reserved, _) = attempt(&mut model, &corrupted, &destination(), &prefix);
    assert!(error.is_some());
    assert_eq!(reserved, 0);

    // Opaque RNG: a stream position that is not the 8-byte form.
    let mut opaque = good.clone();
    opaque.rng_state = vec![1, 2, 3];
    let opaque = encode_envelope(&opaque, &limits()).expect("re-encodes");
    let (error, reserved, _) = attempt(&mut model, &opaque, &destination(), &prefix);
    assert!(matches!(
        error,
        Some(InferenceStateError::CaptureUnsupported {
            reason: "RNG state is opaque"
        })
    ));
    assert_eq!(reserved, 0);

    // Non-f32 layout.
    let mut half = good.clone();
    half.layout.dtype = ComputeDType::Float16;
    if let Ok(half) = encode_envelope(&half, &limits()) {
        let (error, reserved, _) = attempt(&mut model, &half, &destination(), &prefix);
        assert!(error.is_some());
        assert_eq!(reserved, 0);
    }

    // A committed history that does not match the snapshot's rows.
    let (error, reserved, _) = attempt(&mut model, &bytes, &destination(), &prefix[..2]);
    assert!(matches!(
        error,
        Some(InferenceStateError::IncompatibleState {
            field: "committed_tokens"
        })
    ));
    assert_eq!(reserved, 0);

    // No refusal above left a cache or session behind.
    assert_eq!(cache_count(&model), caches_before);
}

#[test]
fn a_single_use_snapshot_restores_once_and_a_replay_is_refused() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, single_use_authorization("once"), &limits())
        .expect("export");
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let restore = |model: &mut ProductionLoadedModel, store: &mut InferenceStateStore| {
        model.step_import_state(
            store,
            &bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            8,
            &prefix,
        )
    };
    let (first, _) = restore(&mut model, &mut store).expect("first restore");
    drop(first);
    assert!(matches!(
        restore(&mut model, &mut store).err(),
        Some(InferenceStateError::Replayed)
    ));
}

#[test]
fn restore_is_refused_when_the_snapshot_would_overflow_the_session_capacity() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("capacity"), &limits())
        .expect("export");
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    // A destination too small for the snapshot's rows is refused before admission.
    let mut tight = destination();
    tight.max_committed_tokens = 1;
    let result = model.step_import_state(
        &mut store,
        &bytes,
        &limits(),
        &tight,
        PromptInput::PlainText(PROMPT.into()),
        16,
        &prefix,
    );
    assert!(matches!(
        result.err(),
        Some(InferenceStateError::QuotaExceeded { .. })
    ));
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn a_restored_snapshot_is_released_from_the_caller_store_by_the_session_id() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("release"), &limits())
        .expect("export");
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (restored, _) = model
        .step_import_state(
            &mut store,
            &bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            8,
            &prefix,
        )
        .expect("restore");

    // The caller, outside the module, finds the entry by the public id.
    assert!(store.release(restored.session_id()));
    assert!(
        !store.release(restored.session_id()),
        "the entry is released once"
    );
}

#[test]
fn a_restored_state_carries_the_provider_of_the_sessions_decode_plan() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("provider"), &limits())
        .expect("export");
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let (restored, _) = model
        .step_import_state(
            &mut store,
            &bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            8,
            &prefix,
        )
        .expect("restore");
    let state = model
        .execution_engine
        .decode_kv_state(&mut model.runtime, &restored.request)
        .expect("the restored state is published");
    assert_eq!(state.provider, restored.plans.decode.scope.provider);
    assert!(state.provider.is_some());
}
