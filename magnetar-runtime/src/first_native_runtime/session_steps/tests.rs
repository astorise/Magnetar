//! Unit tests for the parent module.
//!
//! Shared fixtures live in `first_native_runtime/tests.rs`.

use super::super::production::*;
use super::super::tests::*;
use super::serving::*;
use super::*;
use crate::generation::EosOutputPolicy;
use crate::speculative_generation::SpeculationSettings;
use crate::{AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, AdapterSetId};

mod ahead_tests;
mod arrivals_tests;
mod device_rows_tests;
mod held_pins_tests;
mod offload_tests;
mod pass_lengths_tests;
mod revocation_tests;
mod served_drafts_tests;
mod serving_tests;
mod shared_graph_tests;
mod shared_replay_tests;
mod steps_tests;
mod together_tests;
mod verify_replay_tests;
mod verify_tests;

/// The production model the step API is compared against, loaded through
/// the registered Qwen Component, as the production tests do.
fn loaded_model() -> ProductionLoadedModel {
    loaded_model_over(production_shaped_canonical_fixture())
}

/// [`loaded_model`] over `fixture` and its payloads.
fn loaded_model_over(
    parts: (E2eFixture, ProductionIntegrationPayloadSource),
) -> ProductionLoadedModel {
    loaded_model_on(parts, Arc::new(ReferenceCpuProvider::new()))
}

/// [`loaded_model_over`], executed by `provider`.
fn loaded_model_on(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
    provider: Arc<dyn Provider>,
) -> ProductionLoadedModel {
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
        provider,
        Some(digest),
    )
    .expect("production loading succeeds")
}

/// The generation loop's greedy tokens for `prompt`: the existing whole-prompt
/// path every step-API result is compared against.
fn loop_tokens(model: &mut ProductionLoadedModel, prompt: &str, max_new: usize) -> Vec<TokenId> {
    model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::PlainText(prompt.into()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(max_new),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids
}

/// Greedy decoding from a prefill's last-row logits: commit each chosen token
/// and decode from it, one row at a time, then finish the session.
fn decode_greedily(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    mut logits: Vec<f32>,
    max_new: usize,
) -> Vec<TokenId> {
    let mut tokens = Vec::new();
    loop {
        let token = greedy_token_from_logits(&logits).expect("non-empty logits row");
        model.step_commit(session, token).expect("commit");
        tokens.push(token);
        if tokens.len() == max_new {
            break;
        }
        logits = model.step_decode(session).expect("decode step");
    }
    assert_eq!(session.committed_tokens(), tokens.as_slice());
    model.step_finish(session).expect("finish");
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
    tokens
}

/// Greedy decoding through the step API, whole prompt in one prefill step.
fn step_tokens(model: &mut ProductionLoadedModel, prompt: &str, max_new: usize) -> Vec<TokenId> {
    let mut session = model
        .begin_step_session(PromptInput::PlainText(prompt.into()), max_new)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill step");
    decode_greedily(model, &mut session, logits, max_new)
}

/// Greedy decoding through the step API with the prompt prefilled in spans of
/// `chunk` rows, each at its absolute position.
fn span_tokens(
    model: &mut ProductionLoadedModel,
    prompt: PromptInput,
    chunk: u64,
    max_new: usize,
) -> Vec<TokenId> {
    let mut session = model
        .begin_step_session(prompt, max_new)
        .expect("session begins");
    let prompt_len = session.prompt_token_count();
    let mut logits = None;
    let mut start = 0;
    while start < prompt_len {
        let rows = chunk.min(prompt_len - start);
        logits = model.step_prefill_span(&mut session, rows).expect("span");
        start += rows;
        assert_eq!(logits.is_some(), start == prompt_len);
    }
    let logits = logits.expect("the last span returns the prompt's logits");
    decode_greedily(model, &mut session, logits, max_new)
}

fn prompt_tokens(model: &mut ProductionLoadedModel, prompt: &str) -> Vec<TokenId> {
    let session = model
        .begin_step_session(PromptInput::PlainText(prompt.into()), 1)
        .expect("session begins");
    let tokens = session.request.input_token_ids.clone();
    let mut session = session;
    model.step_cancel(&mut session).expect("cancel");
    tokens
}

/// Two layers of two KV heads, 32 wide: the head width every block KV
/// precision needs (`quantize-kv-history`).
fn wide_head_config() -> FirstNativeModelConfig {
    let architecture = first_native_architecture_metadata(64, 2, 2, 2, 32, 64, 258, 32);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    config
}

/// The model with `precision` requested for its KV stores. The 2-wide
/// canonical heads take bf16 but not a block precision; the 32-wide heads
/// take both.
fn kv_precision_model(precision: KvStorePrecision, wide_heads: bool) -> ProductionLoadedModel {
    let mut model = if wide_heads {
        loaded_model_over(production_shaped_fixture(wide_head_config()))
    } else {
        loaded_model()
    };
    model.request_kv_precisions(KvPrecisions::uniform(precision));
    model
}

/// The (precision, wide heads) cases the span tests cover: bf16 on the
/// canonical heads, and q8_0 (a block precision) on 32-wide heads.
const KV_PRECISION_CASES: [(KvStorePrecision, bool); 2] = [
    (KvStorePrecision::Bf16, false),
    (KvStorePrecision::Q8_0, true),
];

/// The sharing scope the prefix tests open their sessions under.
const SCOPE: &str = "tenant-a";

/// Greedy tokens of `tokens` decoded without any prefix: the uncached
/// reference a prefix-reuse session must equal.
fn uncached_token_ids(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    max_new: usize,
) -> Vec<TokenId> {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.to_vec()), max_new)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill");
    decode_greedily(model, &mut session, logits, max_new)
}

/// A prefix session over `tokens[..boundary]`, prefilled and with its first
/// token committed: the shape a prefix must have to serve a boundary.
fn committed_prefix(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    boundary: usize,
    max_new: usize,
) -> FirstNativeStepSession {
    let mut prefix = model
        .begin_step_session_in_scope(
            PromptInput::TokenIds(tokens[..boundary].to_vec()),
            max_new,
            Some(SCOPE),
        )
        .expect("prefix begins");
    let logits = model.step_prefill(&mut prefix).expect("prefix prefill");
    let first = greedy_token_from_logits(&logits).expect("a token");
    model
        .step_commit(&mut prefix, first)
        .expect("prefix commit");
    prefix
}

/// Decodes greedily from a committed session's last token until `max_new`
/// tokens are committed in total, then finishes it.
fn continue_greedily(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    max_new: usize,
) -> Vec<TokenId> {
    while session.committed_tokens().len() < max_new {
        let logits = model.step_decode(session).expect("decode step");
        let token = greedy_token_from_logits(&logits).expect("a token");
        model.step_commit(session, token).expect("commit");
    }
    let tokens = session.committed_tokens().to_vec();
    model.step_finish(session).expect("finish");
    tokens
}

/// Speculative greedy generation of `tokens` through the production verify
/// target, with n-gram drafts of up to `k` tokens.
fn speculative_tokens(
    model: &mut ProductionLoadedModel,
    tokens: &[TokenId],
    k: usize,
    max_new: usize,
) -> (
    Vec<TokenId>,
    crate::speculative_generation::SpeculationStats,
) {
    use crate::speculative_generation::{
        NgramDraftSource, SpeculationSettings, SpeculativeSession,
    };
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens.to_vec()), max_new)
        .expect("session begins");
    let settings = SpeculationSettings {
        enabled: true,
        max_draft_tokens: k,
        ..SpeculationSettings::default()
    };
    let mut selector = RequestSelector::new(&step, SamplingPolicy::default()).expect("selector");
    let session =
        SpeculativeSession::new(tokens, settings, max_new, Vec::new()).expect("speculation starts");
    // One token: the fixture's short answers repeat no longer run.
    let drafter = NgramDraftSource::new(1).expect("n-gram source");
    let output = {
        let mut target = ProductionVerifyTarget::new(&mut *model, &mut step, &mut selector);
        session
            .run(&mut target, &drafter)
            .expect("speculative generation")
    };
    model.step_finish(&mut step).expect("finish");
    (output.generated_token_ids, output.stats)
}

/// The generation loop's tokens for `prompt` under `parameters` and `stop`:
/// the reference the serving path must reproduce for the same request.
fn loop_tokens_under(
    model: &mut ProductionLoadedModel,
    prompt: &[TokenId],
    max_new: usize,
    parameters: GenerationParameters,
    stop: StopConditions,
) -> Vec<TokenId> {
    model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(prompt.to_vec()),
                parameters,
                stop_conditions: stop,
                max_new_tokens: Some(max_new),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids
}

/// The model under `precision` KV stores, with the wide-head fixture for
/// q8_0 as the reuse tests use it.
fn serving_kv_model(precision: KvStorePrecision, wide_heads: bool) -> ProductionLoadedModel {
    let mut model = if wide_heads {
        loaded_model_over(production_shaped_fixture(serving_wide_head_config()))
    } else {
        loaded_model()
    };
    model.request_kv_precisions(KvPrecisions::uniform(precision));
    model
}

/// The serving policy the prefix tests share: chunked prefill, so the suffix
/// really runs in several admitted chunks.
fn prefix_serving_policy() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 8,
        max_prefill_chunk_tokens: 2,
        max_active_sessions: 4,
        kv_capacity_tokens: 1024,
        stream_capacity: 8,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    }
}

/// A serving spec for a session with `id` over `prompt`, greedy under the
/// loop's default stop conditions, optionally under `scope`.
fn spec_for(
    id: u64,
    prompt: &[TokenId],
    max_new: usize,
    scope: Option<&str>,
) -> ServingSessionSpec {
    let mut parameters = GenerationParameters::greedy();
    if let Some(scope) = scope {
        parameters = parameters.with_prefix_scope(scope);
    }
    ServingSessionSpec {
        request: ServingRequest {
            id: ServingSessionId::new(id),
            prompt_tokens: prompt.len(),
            max_new_tokens: max_new,
            priority: 0,
            deadline_step: None,
            supports_chunked_prefill: true,
        },
        prompt: prompt.to_vec(),
        parameters,
        stop: StopConditions::default(),
        max_generation_millis: None,
        qos: None,
    }
}

/// The wide-head configuration the q8_0 serving test runs on, as the reuse
/// tests build it.
fn serving_wide_head_config() -> FirstNativeModelConfig {
    let architecture = first_native_architecture_metadata(64, 2, 2, 2, 32, 64, 258, 32);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    config
}

/// An adapter set no session of these tests is computed under except the
/// refused ones: the serving path must reject it, not share under it.
fn serving_adapter() -> AdapterSetId {
    let digest =
        AdapterDigest::parse(format!("sha256:{}", "a".repeat(64))).expect("digest is valid");
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("name is valid"),
        AdapterRevision::new("r1").expect("revision is valid"),
        digest,
    )])
}

#[test]
fn first_native_prefix_cache_compatibility_uses_component_identity_namespace() {
    let fixture = e2e_fixture().unwrap();
    let model = GenerationModelReference::ModelArtifact(fixture.manifest.id.clone());
    let tokenizer = fixture.tokenizer.metadata().id.clone();

    // Legacy single-family Qwen fixture preserves the exact legacy revision prefix.
    let qwen_compat = prefix::first_native_prefix_cache_compatibility(
        &fixture.identity,
        &fixture.config,
        model.clone(),
        tokenizer.clone(),
        Some("r1".into()),
        None,
    );
    assert!(
        qwen_compat
            .model_revision
            .as_deref()
            .unwrap()
            .starts_with("qwen.e2e-qwen-fixture.1.0.0|cfg=")
    );

    // Non-Qwen component gets its own architecture family namespace.
    let gemma_identity = ModelComponentIdentity::new(
        ModelComponentId::new("gemma-component").unwrap(),
        ModelComponentVersion::new(1, 2, 3),
        ModelComponentImplementationKind::WebAssemblyComponent,
    )
    .with_architecture_family("gemma");
    let gemma_compat = prefix::first_native_prefix_cache_compatibility(
        &gemma_identity,
        &fixture.config,
        model,
        tokenizer,
        Some("r1".into()),
        None,
    );
    let rev = gemma_compat.model_revision.as_deref().unwrap();
    assert!(rev.starts_with("gemma.gemma-component.1.2.3|cfg="), "{rev}");
    assert!(!rev.contains("qwen"), "{rev}");
}
