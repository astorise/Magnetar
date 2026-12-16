//! Unit tests for the parent module.
//!
//! Shared fixtures live in `first_native_runtime/tests.rs`.

use super::super::production::*;
use super::super::tests::*;
use super::*;

/// The production model the step API is compared against, loaded through
/// the registered Qwen Component, as the production tests do.
fn loaded_model() -> ProductionLoadedModel {
    loaded_model_over(production_shaped_canonical_fixture())
}

/// [`loaded_model`] over `fixture` and its payloads.
fn loaded_model_over(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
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
        Arc::new(ReferenceCpuProvider::new()),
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

#[test]
fn greedy_choice_is_the_lowest_index_of_the_maximum() {
    assert_eq!(greedy_token_from_logits(&[0.5, 2.0, 2.0, -1.0]), Some(1));
    assert_eq!(greedy_token_from_logits(&[-3.0]), Some(0));
    assert_eq!(greedy_token_from_logits(&[]), None);
}

/// Whole-prompt step decoding picks the same greedy tokens as the generation
/// loop for the same prompt, for several prompt lengths.
#[test]
fn whole_prompt_step_session_matches_the_generation_loop_tokens() {
    let mut model = loaded_model();
    for prompt in ["hi", "abcdefgh", "hey you"] {
        let expected = loop_tokens(&mut model, prompt, 4);
        assert_eq!(expected.len(), 4, "{prompt}: loop stopped early");
        let stepped = step_tokens(&mut model, prompt, 4);
        assert_eq!(stepped, expected, "{prompt}");
    }
}

/// Every step's logits, not only its greedy token, are bit-identical to the
/// generation loop's: the prefill's last row and each decode row, which
/// reads the KV rows the earlier steps committed.
#[test]
fn step_logits_are_bit_identical_to_the_generation_loop() {
    let mut model = loaded_model();
    let prompt = "abcdefgh";
    let mut loop_logits: Vec<Vec<f32>> = Vec::new();
    model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::PlainText(prompt.into()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(4),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |logits| loop_logits.push(logits.to_vec()),
        )
        .expect("generation loop succeeds");
    assert_eq!(loop_logits.len(), 4);

    let mut session = model
        .begin_step_session(PromptInput::PlainText(prompt.into()), 4)
        .expect("session begins");
    let mut step_logits = vec![model.step_prefill(&mut session).expect("prefill")];
    for index in 0..4 {
        let token = greedy_token_from_logits(&step_logits[index]).unwrap();
        model.step_commit(&mut session, token).expect("commit");
        if index + 1 < 4 {
            step_logits.push(model.step_decode(&mut session).expect("decode"));
        }
    }
    model.step_finish(&mut session).expect("finish");
    for (step, (stepped, looped)) in step_logits.iter().zip(&loop_logits).enumerate() {
        assert_eq!(stepped.len(), looped.len(), "step {step}");
        let identical = stepped
            .iter()
            .zip(looped)
            .all(|(left, right)| left.to_bits() == right.to_bits());
        assert!(
            identical,
            "step {step}: logits differ from the generation loop"
        );
    }
}

#[test]
fn step_calls_must_follow_the_lifecycle() {
    let mut model = loaded_model();
    let mut session = model
        .begin_step_session(PromptInput::PlainText("hi".into()), 3)
        .expect("session begins");
    assert_eq!(session.phase(), FirstNativeStepPhase::Open);
    assert!(
        model.step_decode(&mut session).is_err(),
        "decode before prefill"
    );
    assert!(
        model.step_commit(&mut session, 1).is_err(),
        "commit before prefill"
    );
    let logits = model.step_prefill(&mut session).expect("prefill");
    assert!(!logits.is_empty());
    assert_eq!(session.phase(), FirstNativeStepPhase::PrefillPending);
    assert!(model.step_prefill(&mut session).is_err(), "second prefill");
    assert!(
        model.step_finish(&mut session).is_err(),
        "finish before commit"
    );
    let token = greedy_token_from_logits(&logits).unwrap();
    model.step_commit(&mut session, token).expect("commit");
    assert_eq!(session.committed_tokens(), &[token]);
    assert!(
        model.step_commit(&mut session, token).is_err(),
        "commit twice"
    );
    model.step_cancel(&mut session).expect("cancel");
    assert_eq!(session.phase(), FirstNativeStepPhase::Closed);
    assert!(
        model.step_decode(&mut session).is_err(),
        "decode after cancel"
    );
    assert!(
        model.step_cancel(&mut session).is_err(),
        "cancel after cancel"
    );
}

/// A cancelled session leaves nothing behind that changes the tokens of the
/// next session for the same prompt.
#[test]
fn cancelled_step_session_leaves_no_state_for_the_next_one() {
    let mut model = loaded_model();
    let expected = loop_tokens(&mut model, "hey you", 3);
    let mut cancelled = model
        .begin_step_session(PromptInput::PlainText("hey you".into()), 3)
        .expect("session begins");
    let logits = model.step_prefill(&mut cancelled).expect("prefill");
    let token = greedy_token_from_logits(&logits).unwrap();
    model.step_commit(&mut cancelled, token).expect("commit");
    model.step_decode(&mut cancelled).expect("decode");
    model
        .step_cancel(&mut cancelled)
        .expect("cancel mid-generation");
    assert_eq!(step_tokens(&mut model, "hey you", 3), expected);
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

/// Chunked prefill at absolute position offsets commits the same KV the
/// whole-prompt prefill does, so greedy decoding picks the same tokens.
#[test]
fn span_prefill_matches_the_whole_prompt_tokens() {
    let mut model = loaded_model();
    for prompt in ["abcdefgh", "hey you"] {
        let expected = loop_tokens(&mut model, prompt, 4);
        let tokens = prompt_tokens(&mut model, prompt);
        let len = tokens.len() as u64;
        assert!(len >= 3, "{prompt}: prompt too short to split");
        for chunk in [len, 3, 2] {
            let spanned = span_tokens(&mut model, PromptInput::TokenIds(tokens.clone()), chunk, 4);
            assert_eq!(spanned, expected, "{prompt}, spans of {chunk} rows");
        }
    }
}

/// Spans shorter than the pass length are padded to it, so a short span late in
/// the prompt writes padded rows past the prompt rounded up to the pass length.
/// An 8-token prompt at pass length 4 in spans of 3, 3, 2 pads the last span to
/// rows 6..10, one past the 9 rows the stores held. A one-row last span reaches
/// furthest, so it is covered as well.
#[test]
fn short_spans_padded_past_the_rounded_prompt_match_whole_prompt_tokens() {
    let mut model = loaded_model();
    // "abcdef" tokenizes to the 8-token prompt of the example.
    let prompt = "abcdef";
    let tokens = prompt_tokens(&mut model, prompt);
    assert_eq!(tokens.len(), 8, "the fixture prompt is 8 tokens");
    let expected = step_tokens(&mut model, prompt, 1);
    assert_eq!(expected, loop_tokens(&mut model, prompt, 1));

    let span_sets: [&[u64]; 2] = [&[3, 3, 2], &[3, 3, 1, 1]];
    for spans in span_sets {
        let mut session = model
            .begin_step_session(PromptInput::TokenIds(tokens.clone()), 1)
            .expect("session begins");
        session.set_span_length(4).expect("pass length is fixed");
        let mut logits = None;
        for (index, &rows) in spans.iter().enumerate() {
            logits = model
                .step_prefill_span(&mut session, rows)
                .unwrap_or_else(|error| panic!("spans {spans:?}, span {index}: {error:?}"));
            assert_eq!(logits.is_some(), index + 1 == spans.len());
        }
        let logits = logits.expect("the last span returns the prompt's logits");
        let stepped = decode_greedily(&mut model, &mut session, logits, 1);
        assert_eq!(stepped, expected, "spans {spans:?}");
    }
}

/// A prefix whose tokens, scope or boundary do not match is a safe miss: the
/// session is untouched and still prefills normally.
#[test]
fn mismatched_prefixes_are_safe_misses() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let boundary = full.len() - 1;
    let mut prefix = model
        .begin_step_session(PromptInput::TokenIds(full[..boundary].to_vec()), 2)
        .expect("prefix begins");
    let logits = model
        .step_prefill_span(&mut prefix, boundary as u64)
        .expect("prefix span")
        .expect("complete");
    let first = greedy_token_from_logits(&logits).unwrap();
    model.step_commit(&mut prefix, first).expect("commit");

    let mut session = model
        .begin_step_session(PromptInput::TokenIds(other.clone()), 2)
        .expect("session begins");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary.min(other.len() - 1))
        .expect("miss is not an error");
    assert!(
        matches!(outcome, FirstNativePrefixPrefill::Miss { .. }),
        "{outcome:?}"
    );
    assert_eq!(session.phase(), FirstNativeStepPhase::Open);
    // Whole-prompt prefill still works after the miss.
    let logits = model
        .step_prefill(&mut session)
        .expect("prefill after miss");
    assert_eq!(
        decode_greedily(&mut model, &mut session, logits, 2).len(),
        2
    );

    let mut session = model
        .begin_step_session(PromptInput::TokenIds(full.clone()), 2)
        .expect("session begins");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary + 1)
        .expect("miss is not an error");
    assert!(
        matches!(outcome, FirstNativePrefixPrefill::Miss { .. }),
        "{outcome:?}"
    );
    model.step_cancel(&mut session).expect("cancel");
    model.step_cancel(&mut prefix).expect("cancel prefix");
}

/// A span prefill cancelled while its prompt is still arriving leaves no KV
/// behind that changes the next session's tokens.
#[test]
fn cancelled_span_prefill_leaves_no_state_for_the_next_session() {
    let mut model = loaded_model();
    let prompt = "abcdefgh";
    let expected = loop_tokens(&mut model, prompt, 3);
    let tokens = prompt_tokens(&mut model, prompt);
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 3)
        .expect("session begins");
    assert!(
        model
            .step_prefill_span(&mut session, 2)
            .expect("first span")
            .is_none()
    );
    assert_eq!(session.phase(), FirstNativeStepPhase::Prefilling);
    model
        .step_cancel(&mut session)
        .expect("cancel while prefilling");
    let spanned = span_tokens(&mut model, PromptInput::TokenIds(tokens), 2, 3);
    assert_eq!(spanned, expected);
}

/// The continuous serving loop, driving the step API with chunked prefills,
/// serves several sessions of different prompt lengths to the same tokens as
/// the generation loop does for each prompt on its own.
#[test]
fn serving_loop_over_step_sessions_matches_the_generation_loop() {
    let mut model = loaded_model();
    let max_new = 3;
    let prompts = ["abcdefgh", "hey you", "hi"];
    let mut sessions = Vec::new();
    let mut expected = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        expected.push(loop_tokens(&mut model, prompt, max_new));
        let tokens = prompt_tokens(&mut model, prompt);
        sessions.push((
            ServingRequest {
                id: ServingSessionId::new(index as u64),
                prompt_tokens: tokens.len(),
                max_new_tokens: max_new,
                priority: 0,
                deadline_step: None,
                supports_chunked_prefill: true,
            },
            tokens,
        ));
    }
    let policy = ServingPolicy {
        max_step_tokens: 8,
        max_prefill_chunk_tokens: 3,
        max_active_sessions: 4,
        kv_capacity_tokens: 1024,
        stream_capacity: 4,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    };
    let served =
        serve_on_production_model(&mut model, policy, &sessions).expect("serving succeeds");
    for (index, expected) in expected.iter().enumerate() {
        let id = ServingSessionId::new(index as u64);
        assert_eq!(served[&id], *expected, "{}", prompts[index]);
    }
}

/// Explicit KV-history inputs (the copy-history probe Component) advance the
/// decode plan at every step: a session generating four tokens, so reaching
/// several decode positions, picks the same tokens the generation loop picks
/// (`generate_streaming_with_logits` on the same request).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn history_input_step_session_matches_the_generation_loop_tokens() {
    let (mut model, _, _) = copy_history_probe_model(false);
    let prompt = || PromptInput::TokenIds(vec![1, 2, 3]);
    let stop_conditions = || StopConditions {
        eos: EosPolicy {
            mode: EosMode::Ignore,
            ..Default::default()
        },
        ..Default::default()
    };
    let expected = model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: prompt(),
                parameters: GenerationParameters::greedy(),
                stop_conditions: stop_conditions(),
                max_new_tokens: Some(4),
                max_generation_millis: None,
            },
            None,
            &mut |_| std::ops::ControlFlow::Continue(()),
            &mut |_| {},
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids;
    assert_eq!(expected.len(), 4, "loop stopped early");

    let mut session = model
        .begin_step_session(prompt(), 4)
        .expect("session begins");
    let logits = model.step_prefill(&mut session).expect("prefill step");
    let stepped = decode_greedily(&mut model, &mut session, logits, 4);
    assert_eq!(stepped, expected);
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

/// Under a non-F32 KV precision, span prefill records the precision its
/// stores are created in, so the decode steps after it continue that history
/// and pick the generation loop's tokens under the same precision.
#[test]
fn span_prefill_under_a_kv_precision_matches_the_generation_loop() {
    let prompt = "abcdefgh";
    for (precision, wide_heads) in KV_PRECISION_CASES {
        let mut model = kv_precision_model(precision, wide_heads);
        let expected = loop_tokens(&mut model, prompt, 4);
        assert_eq!(
            expected.len(),
            4,
            "{}: loop stopped early",
            precision.as_str()
        );
        let spanned = span_tokens(&mut model, PromptInput::PlainText(prompt.into()), 3, 4);
        assert_eq!(spanned, expected, "{}", precision.as_str());
        let resolution = model
            .kv_precision_resolution()
            .expect("the prefill resolved the precisions");
        assert_eq!(
            resolution.resolved,
            KvPrecisions::uniform(precision),
            "{}: {:?}",
            precision.as_str(),
            resolution.fallbacks
        );
    }
}

/// The continuous serving loop, chunking the prompt under a non-F32 KV
/// precision, serves the generation loop's tokens for that precision.
#[test]
fn serving_loop_under_a_kv_precision_matches_the_generation_loop() {
    let prompt = "abcdefgh";
    let max_new = 3;
    for (precision, wide_heads) in KV_PRECISION_CASES {
        let mut model = kv_precision_model(precision, wide_heads);
        let expected = loop_tokens(&mut model, prompt, max_new);
        let tokens = prompt_tokens(&mut model, prompt);
        let id = ServingSessionId::new(0);
        let sessions = [(
            ServingRequest {
                id,
                prompt_tokens: tokens.len(),
                max_new_tokens: max_new,
                priority: 0,
                deadline_step: None,
                supports_chunked_prefill: true,
            },
            tokens,
        )];
        let policy = ServingPolicy {
            max_step_tokens: 8,
            max_prefill_chunk_tokens: 3,
            max_active_sessions: 1,
            kv_capacity_tokens: 1024,
            stream_capacity: 4,
            stall_budget_steps: 2,
            aging_steps_per_level: 4,
            prefill_time_budget_micros: None,
            prefill_token_cost_micros: 0,
        };
        let served =
            serve_on_production_model(&mut model, policy, &sessions).expect("serving succeeds");
        assert_eq!(served[&id], expected, "{}", precision.as_str());
    }
}
