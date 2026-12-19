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

#[test]
fn the_rng_conversion_is_reachable_through_the_public_first_native_runtime_path() {
    // The path an outside caller uses: re-exported from `first_native_runtime`,
    // not the private `state_transfer` module.
    let converter: fn(&crate::SamplingRngState) -> crate::SamplingRngState =
        crate::first_native_runtime::inspectable_rng;
    let _ = converter;
}
