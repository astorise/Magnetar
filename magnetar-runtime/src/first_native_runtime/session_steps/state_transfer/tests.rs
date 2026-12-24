//! Unit tests for the state export of step sessions.

use super::super::super::production::*;
use super::super::super::tests::*;
use super::super::*;
use super::*;
use crate::GenerationParameters;
use crate::inference_state::{STATE_ENVELOPE_MAGIC, decode_envelope, token_identity_digest};
use sha2::{Digest, Sha256};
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
    // The token identity is the exporting session's prompt and committed ids.
    assert_eq!(
        envelope.token_digest,
        Some(token_identity_digest(
            &session.request.input_token_ids,
            &tokens
        ))
    );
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
        accept_unidentified_state: false,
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

    // A committed history that does not match the snapshot's token identity.
    let (error, reserved, _) = attempt(&mut model, &bytes, &destination(), &prefix[..2]);
    assert!(matches!(
        error,
        Some(InferenceStateError::TokenIdentityMismatch)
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
fn a_quota_refusal_leaves_a_single_use_envelope_unspent() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 16);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(
            &source,
            &rng,
            single_use_authorization("quota-refusal"),
            &limits(),
        )
        .expect("export");
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    // The refused restore must not spend the envelope: the same bytes restore
    // afterwards at a destination that fits, instead of `Replayed`.
    let mut tight = destination();
    tight.max_committed_tokens = 1;
    assert!(matches!(
        model
            .step_import_state(
                &mut store,
                &bytes,
                &limits(),
                &tight,
                PromptInput::PlainText(PROMPT.into()),
                16,
                &prefix,
            )
            .err(),
        Some(InferenceStateError::QuotaExceeded { .. })
    ));
    let restored = model.step_import_state(
        &mut store,
        &bytes,
        &limits(),
        &destination(),
        PromptInput::PlainText(PROMPT.into()),
        16,
        &prefix,
    );
    assert!(
        restored.is_ok(),
        "a single-use envelope refused for quota is still unspent"
    );
}

#[test]
fn a_completed_single_use_restore_stays_spent_after_its_session_is_released() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, single_use_authorization("spent"), &limits())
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
    let (restored, _) = restore(&mut model, &mut store).expect("restore");
    assert!(store.release(restored.session_id()));
    assert_eq!(store.reserved_bytes(), 0);
    assert!(matches!(
        restore(&mut model, &mut store).err(),
        Some(InferenceStateError::Replayed)
    ));
}

#[test]
fn a_restore_refused_its_cache_leaves_the_envelope_unspent() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(
            &source,
            &rng,
            single_use_authorization("no-cache"),
            &limits(),
        )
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
    // A page ledger of one page of one token cannot hold the three rows.
    let pages = crate::kv_page_pool::KvPagePool::new_ledger(1, 1).expect("a page ledger");
    let roomy = std::mem::replace(
        model.runtime.kv_caches_mut(),
        crate::KvCacheManager::with_page_pool(pages),
    );
    assert_eq!(
        restore(&mut model, &mut store).err(),
        Some(InferenceStateError::QuotaExceeded { field: "kv_cache" })
    );
    assert_eq!(model.runtime.kv_caches().caches().count(), 0);
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
    *model.runtime.kv_caches_mut() = roomy;
    assert!(restore(&mut model, &mut store).is_ok());
}

/// Raises the memory limit from zero until `bytes` restores into `model`. Every
/// limit below refuses the restore at another point, and each refusal must
/// release what was admitted before it and leave the single-use envelope
/// usable, which the restore that fits then proves. Returns the most
/// allocations one refused restore had made.
fn raise_the_limit_until_it_restores(
    mut model: ProductionLoadedModel,
    tokens: &[TokenId],
    bytes: &[u8],
) -> usize {
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let restore = |model: &mut ProductionLoadedModel, store: &mut InferenceStateStore| {
        model.step_import_state(
            store,
            bytes,
            &limits(),
            &destination(),
            PromptInput::PlainText(PROMPT.into()),
            8,
            tokens,
        )
    };
    let mut made = 0;
    let mut limit = 0;
    let restored = loop {
        *model.runtime.memory_mut() =
            crate::memory::MemoryManager::new(crate::memory::MemoryManagerConfig {
                max_runtime_bytes: Some(limit),
                ..crate::memory::MemoryManagerConfig::default()
            });
        let caches = model.runtime.kv_caches().caches().count();
        match restore(&mut model, &mut store) {
            Ok((session, _)) => break session,
            Err(InferenceStateError::QuotaExceeded { field: "memory" }) => {}
            Err(other) => panic!("a limit of {limit} bytes gave {other}"),
        }
        let memory = model.runtime.memory();
        let live = memory
            .allocations()
            .filter(|allocation| memory.is_live_allocation(allocation.id))
            .count();
        assert_eq!(live, 0, "a limit of {limit} bytes");
        assert_eq!(model.runtime.kv_caches().caches().count(), caches);
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(store.consumed_envelope_count(), 0);
        made = made.max(memory.allocations().count());
        limit += 32;
        assert!(limit < 1 << 16, "the restore never fits");
    };
    assert_eq!(restored.committed_tokens(), tokens);
    assert_eq!(store.consumed_envelope_count(), 1);
    // Without a limit, so that only the ledger can refuse the second restore.
    *model.runtime.memory_mut() =
        crate::memory::MemoryManager::new(crate::memory::MemoryManagerConfig::default());
    assert_eq!(
        restore(&mut model, &mut store).err(),
        Some(InferenceStateError::Replayed)
    );
    made
}

#[test]
fn a_restore_refused_while_binding_releases_everything_and_leaves_the_envelope_unspent() {
    let mut model = loaded_model();
    let mut source = begin(&mut model, 8);
    let tokens = commit_greedy(&mut model, &mut source, 3);
    let bytes = export_hybrid(&mut model, &source).expect("a session exports");
    model.step_cancel(&mut source).expect("the source ends");
    let made = raise_the_limit_until_it_restores(model, &tokens, &bytes);
    assert_eq!(made, 1, "the K store is admitted, then the V store refused");

    // The hybrid fixture's one layer keeps two recurrent slots and no K/V.
    let mut model = hybrid_model();
    let (mut source, tokens, bytes) = hybrid_export(&mut model);
    model.step_cancel(&mut source).expect("the source ends");
    let made = raise_the_limit_until_it_restores(model, &tokens, &bytes);
    assert_eq!(made, 1, "one slot is admitted, then the other refused");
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

// ---- token identity on restore ------------------------------------------------

/// A version 1 envelope: the same state with no token identity, in the bytes the
/// previous codec wrote (no trailing token field, version 1 in the header).
fn as_version_one(bytes: &[u8]) -> Vec<u8> {
    const HEADER: usize = 20;
    const CHECKSUM: usize = 32;
    let mut envelope = decode_envelope(bytes, &limits()).expect("the export decodes");
    envelope.token_digest = None;
    let current = encode_envelope(&envelope, &limits()).expect("re-encodes");
    let body = &current[HEADER..current.len() - CHECKSUM];
    let body = &body[..body.len() - 1];
    let mut out = Vec::new();
    out.extend_from_slice(&STATE_ENVELOPE_MAGIC);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    out
}

/// A committed session's prompt and committed tokens, and its export.
fn export_with_tokens(
    model: &mut ProductionLoadedModel,
    authorization_for: StateAuthorization,
    count: usize,
) -> (Vec<TokenId>, Vec<TokenId>, Vec<u8>) {
    let mut source = begin(model, 16);
    let prefix = committed_greedy_prefix(model, &mut source, count);
    let prompt = source.request.input_token_ids.clone();
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization_for, &limits())
        .expect("export at the boundary");
    (prompt, prefix, bytes)
}

fn restore_with(
    model: &mut ProductionLoadedModel,
    store: &mut InferenceStateStore,
    bytes: &[u8],
    destination: &ImportDestination,
    prompt: &str,
    committed: &[TokenId],
) -> Result<FirstNativeStepSession, InferenceStateError> {
    model
        .step_import_state(
            store,
            bytes,
            &limits(),
            destination,
            PromptInput::PlainText(prompt.into()),
            16,
            committed,
        )
        .map(|(session, _)| session)
}

#[test]
fn restore_refuses_a_different_prompt_and_publishes_nothing_then_accepts_the_right_one() {
    let mut model = loaded_model();
    let (prompt, prefix, bytes) =
        export_with_tokens(&mut model, single_use_authorization("other-prompt"), 3);
    // Same length as PROMPT, different ids: the token digest alone tells them apart.
    let other = "hgfedcba";
    let other_tokens = model
        .begin_step_session(PromptInput::PlainText(other.into()), 16)
        .expect("begins")
        .request
        .input_token_ids
        .clone();
    assert_eq!(other_tokens.len(), prompt.len());
    assert_ne!(other_tokens, prompt);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = restore_with(
        &mut model,
        &mut store,
        &bytes,
        &destination(),
        other,
        &prefix,
    );
    assert!(matches!(
        refused.err(),
        Some(InferenceStateError::TokenIdentityMismatch)
    ));
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);

    // The refusal did not spend the single-use envelope: the right prompt restores.
    let restored = restore_with(
        &mut model,
        &mut store,
        &bytes,
        &destination(),
        PROMPT,
        &prefix,
    )
    .expect("the matching prompt restores");
    assert_eq!(restored.committed_tokens(), prefix.as_slice());
}

#[test]
fn restore_refuses_different_committed_tokens_of_the_same_length() {
    let mut model = loaded_model();
    let (_, prefix, bytes) = export_with_tokens(&mut model, authorization("other-commit"), 3);
    let mut other = prefix.clone();
    other[1] = other[1].wrapping_add(1);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = restore_with(
        &mut model,
        &mut store,
        &bytes,
        &destination(),
        PROMPT,
        &other,
    );
    assert!(matches!(
        refused.err(),
        Some(InferenceStateError::TokenIdentityMismatch)
    ));
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn restore_refuses_truncated_and_extended_committed_tokens() {
    let mut model = loaded_model();
    let (_, prefix, bytes) = export_with_tokens(&mut model, authorization("truncated"), 3);
    let mut extended = prefix.clone();
    extended.push(1);
    for committed in [&prefix[..2], extended.as_slice()] {
        let mut store = InferenceStateStore::new(RESTORE_BUDGET);
        let refused = restore_with(
            &mut model,
            &mut store,
            &bytes,
            &destination(),
            PROMPT,
            committed,
        );
        assert!(matches!(
            refused.err(),
            Some(InferenceStateError::TokenIdentityMismatch)
        ));
        assert_eq!(store.reserved_bytes(), 0);
    }
}

#[test]
fn an_old_format_envelope_is_refused_without_opt_in_and_restores_with_it() {
    let mut model = loaded_model();
    let (_, prefix, bytes) = export_with_tokens(&mut model, authorization("old-format"), 3);
    let old = as_version_one(&bytes);
    assert_eq!(decode_envelope(&old, &limits()).unwrap().token_digest, None);

    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = restore_with(
        &mut model,
        &mut store,
        &old,
        &destination(),
        PROMPT,
        &prefix,
    );
    assert!(matches!(
        refused.err(),
        Some(InferenceStateError::TokenIdentityAbsent)
    ));
    assert_eq!(store.reserved_bytes(), 0);

    let mut opted_in = destination();
    opted_in.accept_unidentified_state = true;
    let mut source = begin(&mut model, 16);
    let source_prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    assert_eq!(source_prefix, prefix);
    let uninterrupted = continue_greedy(&mut model, &mut source, 5);

    let (mut restored, _) = model
        .step_import_state(
            &mut store,
            &old,
            &limits(),
            &opted_in,
            PromptInput::PlainText(PROMPT.into()),
            16,
            &prefix,
        )
        .expect("the opted-in destination restores the old envelope");
    assert_eq!(continue_greedy(&mut model, &mut restored, 5), uninterrupted);
}

#[test]
fn a_restored_session_decodes_under_the_opted_in_model_scope() {
    let mut model = loaded_model();
    let instance = model.model_instance_id().clone();
    model.set_model_bound_prefix_cache(Some(instance));
    assert!(
        model
            .model_bound_prefix_scope()
            .is_some_and(|scope| !scope.is_empty()),
        "the opt-in must be live for this test to mean anything"
    );
    let mut source = begin(&mut model, 16);
    let prefix = committed_greedy_prefix(&mut model, &mut source, 3);
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    let bytes = model
        .step_export_state(&source, &rng, authorization("scoped"), &limits())
        .expect("export at the boundary");
    let mut uninterrupted = prefix.clone();
    uninterrupted.extend(continue_greedy(&mut model, &mut source, 4));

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

    // The restored KV carries the scope a fresh prefill would give it, so the
    // decode scope check accepts it and generation continues unchanged.
    let continued = continue_greedy(&mut model, &mut restored, 4);
    assert_eq!(continued, uninterrupted[prefix.len()..]);
}

// ---- recurrent state: what cannot be described, and another position --------

/// The canonical fixture with a gated-delta linear-attention first layer, which
/// keeps a convolution and a delta-rule state and no K/V, and synthetic weights
/// for that geometry.
fn hybrid_model() -> ProductionLoadedModel {
    let mut config = crate::e2e_fixture_config();
    let layer_count = config.architecture.layer_count as usize;
    config.linear_attention = Some(crate::LinearAttentionConfig {
        layers: (0..layer_count).map(|layer| layer == 0).collect(),
        key_heads: 1,
        value_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        conv_kernel: 3,
    });
    config.attention_output_gate = true;
    config.norm_weight_offset = Some(1.0);
    config.tied_embeddings = false;
    let architecture = architecture_config_from_first_native_model_config(&config);

    let (mut fixture, mut payload) = production_shaped_canonical_fixture();
    let template = fixture.manifest.tensors[0].clone();
    fixture.manifest.tensors.clear();
    payload.bytes_by_name.clear();
    let mut offset = 0;
    for (name, shape) in weight_shapes_for_architecture_config(&architecture) {
        let count = shape.iter().product::<u64>();
        let norm = name.contains("norm");
        let bytes: Vec<u8> = (0..count)
            .flat_map(|index| {
                let step = ((index * 7 + name.len() as u64) % 13) as f32 - 6.0;
                let value = if norm { 0.01 * step } else { 0.05 * step };
                value.to_le_bytes()
            })
            .collect();
        let mut tensor = template.clone();
        tensor.name = name.clone();
        tensor.shape = shape;
        tensor.offset_bytes = Some(offset);
        tensor.size_bytes = Some(bytes.len() as u64);
        offset += bytes.len() as u64;
        fixture.manifest.tensors.push(tensor);
        payload.bytes_by_name.insert(name, bytes);
    }
    fixture.manifest.architecture_config = Some(architecture);
    fixture.config = config;

    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    let trust = ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());
    ProductionLoadedModel::load_with_component(
        fixture,
        &payload,
        trust,
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("the hybrid model loads")
}

/// A committed hybrid session, its committed tokens and its single-use export,
/// checked to carry recurrent state.
fn hybrid_export(
    model: &mut ProductionLoadedModel,
) -> (FirstNativeStepSession, Vec<TokenId>, Vec<u8>) {
    let mut source = begin(model, 8);
    let tokens = commit_greedy(model, &mut source, 3);
    let bytes = export_hybrid(model, &source).expect("a hybrid session exports");
    let envelope = decode_envelope(&bytes, &limits()).expect("decodes");
    assert!(
        !envelope
            .recurrent
            .expect("recurrent state")
            .slots
            .is_empty()
    );
    (source, tokens, bytes)
}

fn export_hybrid(
    model: &mut ProductionLoadedModel,
    session: &FirstNativeStepSession,
) -> Result<Vec<u8>, InferenceStateError> {
    let rng = inspectable_rng(&SamplingRngState::inspectable(vec![0; 8]));
    model.step_export_state(session, &rng, single_use_authorization("hybrid"), &limits())
}

/// The KV cache records and MemoryManager allocations a refusal must leave as
/// they were.
fn held(model: &ProductionLoadedModel) -> (usize, usize) {
    (
        model.runtime.kv_caches().caches().count(),
        model.runtime.memory().allocations().count(),
    )
}

/// Restores `bytes` into `model` and requires `expected`, with nothing admitted,
/// consumed or bound.
fn assert_restore_refused(
    model: &mut ProductionLoadedModel,
    bytes: &[u8],
    tokens: &[TokenId],
    expected: InferenceStateError,
) {
    let before = held(model);
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = model.step_import_state(
        &mut store,
        bytes,
        &limits(),
        &destination(),
        PromptInput::PlainText(PROMPT.into()),
        8,
        tokens,
    );
    assert_eq!(refused.err(), Some(expected));
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
    assert_eq!(held(model), before);
}

#[test]
fn recurrent_state_with_copied_kv_history_is_neither_exported_nor_restored() {
    let mut model = hybrid_model();
    let (source, tokens, bytes) = hybrid_export(&mut model);

    model.execution_engine.copy_based_kv = true;
    let before = held(&model);
    assert_eq!(
        export_hybrid(&mut model, &source),
        Err(InferenceStateError::CaptureUnsupported {
            reason: "recurrent state with copied K/V history is not transferred"
        })
    );
    assert_eq!(held(&model), before);
    assert_restore_refused(
        &mut model,
        &bytes,
        &tokens,
        InferenceStateError::CaptureUnsupported {
            reason: "restore binds in-place KV history only",
        },
    );
}

#[test]
fn recurrent_state_with_quantized_kv_is_neither_exported_nor_restored() {
    let mut model = hybrid_model();
    let (mut source, tokens, bytes) = hybrid_export(&mut model);
    let quantized = KvPrecisions::uniform(KvStorePrecision::Tq4);
    let refusal = InferenceStateError::CaptureUnsupported {
        reason: "recurrent state with quantized K/V is not transferred",
    };

    source.request.parameters.kv_precisions = Some(quantized);
    let before = held(&model);
    assert_eq!(export_hybrid(&mut model, &source), Err(refusal.clone()));
    assert_eq!(held(&model), before);

    // The destination's own precisions decide a restore.
    model.request_kv_precisions(quantized);
    assert_restore_refused(&mut model, &bytes, &tokens, refusal);
}

#[test]
fn recurrent_state_on_several_devices_is_neither_exported_nor_restored() {
    let mut model = hybrid_model();
    let (mut source, tokens, bytes) = hybrid_export(&mut model);
    let refusal = InferenceStateError::CaptureUnsupported {
        reason: "recurrent state on several Devices is not transferred",
    };
    let split = |session: &mut FirstNativeStepSession| {
        let bindings = &mut session.plans.decode.node_bindings;
        assert!(bindings.len() > 1);
        for (index, binding) in bindings.iter_mut().enumerate() {
            let device = format!("device-{}", index.min(1));
            binding.device = Some(DeviceBinding::new(DeviceId::new(device)));
        }
    };

    split(&mut source);
    let before = held(&model);
    assert_eq!(export_hybrid(&mut model, &source), Err(refusal.clone()));
    assert_eq!(held(&model), before);

    // A restore plans its own session, and this host has one Device: the
    // binding step is run on a session whose plan spans two.
    let mut destination_session = begin(&mut model, 8);
    split(&mut destination_session);
    let envelope = decode_envelope(&bytes, &limits()).expect("decodes");
    let before = held(&model);
    let mut store = InferenceStateStore::new(RESTORE_BUDGET);
    let refused = model.bind_restored_session(
        &mut destination_session,
        &mut store,
        &bytes,
        &limits(),
        &destination(),
        &envelope,
        &tokens,
    );
    assert_eq!(refused, Err(refusal));
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.consumed_envelope_count(), 0);
    assert_eq!(held(&model), before);
}

#[test]
fn a_hybrid_snapshot_is_not_restored_at_another_position() {
    let mut model = hybrid_model();
    let (source, tokens, bytes) = hybrid_export(&mut model);
    let envelope = decode_envelope(&bytes, &limits()).expect("decodes");

    // The same rows claimed to start one position later.
    let mut shifted = envelope.clone();
    shifted.position.position_start += 1;
    shifted.position.position_end_exclusive += 1;
    let shifted = encode_envelope(&shifted, &limits()).expect("re-encodes");
    assert_restore_refused(
        &mut model,
        &shifted,
        &tokens,
        InferenceStateError::IncompatibleState {
            field: "position_start",
        },
    );

    // A shorter history whose token identity matches: the state is still the
    // one of the longer history.
    let shorter = &tokens[..tokens.len() - 1];
    let mut relabelled = envelope;
    relabelled.token_digest = Some(token_identity_digest(
        &source.request.input_token_ids,
        shorter,
    ));
    let relabelled = encode_envelope(&relabelled, &limits()).expect("re-encodes");
    assert_restore_refused(
        &mut model,
        &relabelled,
        shorter,
        InferenceStateError::IncompatibleState {
            field: "committed_tokens",
        },
    );
}
