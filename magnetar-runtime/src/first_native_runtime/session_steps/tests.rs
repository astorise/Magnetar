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

/// A suffix prefilled over a validated prefix boundary, copy-bound from the
/// prefix's rows, decodes the uncached generation's tokens, for several
/// boundaries and suffix span lengths.
#[test]
fn prefix_reuse_matches_uncached_generation() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = uncached_token_ids(&mut model, &full, 4);
    for (boundary, span) in [
        (full.len() - 3, None),
        (full.len() - 3, Some(2)),
        (2, Some(1)),
    ] {
        let mut prefix = committed_prefix(&mut model, &full, boundary, 4);
        let mut session = model
            .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 4, Some(SCOPE))
            .expect("session begins");
        if let Some(span) = span {
            session.set_span_length(span).expect("span length");
        }
        let logits = match model
            .step_prefill_from_prefix(&mut session, &prefix, boundary)
            .expect("reuse does not fail")
        {
            FirstNativePrefixPrefill::Reused { logits } => logits,
            miss @ FirstNativePrefixPrefill::Miss { .. } => panic!("boundary {boundary}: {miss:?}"),
        };
        assert_eq!(session.phase(), FirstNativeStepPhase::PrefillPending);
        let reused = decode_greedily(&mut model, &mut session, logits, 4);
        assert_eq!(reused, expected, "boundary {boundary}, span {span:?}");

        // The prefix's own rows were not written by the reusing session: the
        // prefix still continues exactly as its uncached run does.
        let prefix_expected = uncached_token_ids(&mut model, &full[..boundary], 4);
        let prefix_tokens = continue_greedily(&mut model, &mut prefix, 4);
        assert_eq!(
            prefix_tokens, prefix_expected,
            "prefix after reuse, boundary {boundary}"
        );
    }
}

/// Under a bf16 KV precision the reuse is a safe miss: the copy covers f32
/// rows only, so nothing changes and the whole prompt still prefills to the
/// generation loop's tokens.
#[test]
fn prefix_reuse_under_bf16_kv_is_a_safe_miss() {
    let mut model = kv_precision_model(KvStorePrecision::Bf16, false);
    let full = prompt_tokens(&mut model, "abcdefgh");
    let expected = uncached_token_ids(&mut model, &full, 3);
    let boundary = full.len() - 2;
    let prefix = committed_prefix(&mut model, &full, boundary, 3);
    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 3, Some(SCOPE))
        .expect("session begins");
    let outcome = model
        .step_prefill_from_prefix(&mut session, &prefix, boundary)
        .expect("a miss is not an error");
    assert!(
        matches!(outcome, FirstNativePrefixPrefill::Miss { reason } if reason.contains("f32")),
        "{outcome:?}"
    );
    assert_eq!(session.phase(), FirstNativeStepPhase::Open);
    let logits = model
        .step_prefill(&mut session)
        .expect("whole prompt after miss");
    assert_eq!(
        decode_greedily(&mut model, &mut session, logits, 3),
        expected
    );
}

/// Prefix rows are shared only between sessions begun under the same scope
/// key: a different key, or no key on either side, is a safe miss, and the
/// refused session still prefills the whole prompt.
#[test]
fn prefix_reuse_is_refused_across_scopes() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let boundary = full.len() - 2;
    let mut prefix = committed_prefix(&mut model, &full, boundary, 2);
    for scope in [Some("tenant-b"), None] {
        let mut session = model
            .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 2, scope)
            .expect("session begins");
        let outcome = model
            .step_prefill_from_prefix(&mut session, &prefix, boundary)
            .expect("a miss is not an error");
        assert!(
            matches!(outcome, FirstNativePrefixPrefill::Miss { reason } if reason.contains("scope")),
            "{scope:?}: {outcome:?}"
        );
        model.step_cancel(&mut session).expect("cancel");
    }
    model.step_cancel(&mut prefix).expect("cancel prefix");
}

/// The bound prefix stores are admitted while the reusing session runs and
/// released when it finishes. Counted by their resource names, since other
/// per-step allocations are not released by the step close path.
#[test]
fn bound_prefix_stores_are_released_when_the_reusing_session_finishes() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let boundary = full.len() - 2;
    let mut prefix = committed_prefix(&mut model, &full, boundary, 2);
    let bound = |model: &ProductionLoadedModel| {
        model
            .runtime
            .memory()
            .tensor_residencies()
            .filter(|residency| residency.tensor.as_str().contains(".bound"))
            .count()
    };
    assert_eq!(bound(&model), 0);
    let mut session = model
        .begin_step_session_in_scope(PromptInput::TokenIds(full.clone()), 2, Some(SCOPE))
        .expect("session begins");
    let logits = match model
        .step_prefill_from_prefix(&mut session, &prefix, boundary)
        .expect("reuse")
    {
        FirstNativePrefixPrefill::Reused { logits } => logits,
        miss => panic!("{miss:?}"),
    };
    // One layer's K and V, each a bound store.
    assert_eq!(bound(&model), 2, "bound stores admitted");
    decode_greedily(&mut model, &mut session, logits, 2);
    assert_eq!(bound(&model), 0, "bound stores released on finish");
    model.step_cancel(&mut prefix).expect("cancel prefix");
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
    let session = SpeculativeSession::new(
        tokens,
        settings,
        &GenerationParameters::greedy(),
        max_new,
        Vec::new(),
    )
    .expect("speculation starts");
    let drafter = NgramDraftSource::new(3).expect("n-gram source");
    let output = {
        let mut target = ProductionVerifyTarget::new(&mut *model, &mut step);
        session
            .run(&mut target, &drafter)
            .expect("speculative generation")
    };
    model.step_finish(&mut step).expect("finish");
    (output.generated_token_ids, output.stats)
}

/// Greedy speculative generation over the Component's own verification
/// passes equals the non-speculative generation, for several draft lengths.
#[test]
fn speculative_greedy_matches_generation_for_k_1_2_4() {
    let mut model = loaded_model();
    for prompt in ["abcdefgh", "hey you", "abababab"] {
        let tokens = prompt_tokens(&mut model, prompt);
        let expected = uncached_token_ids(&mut model, &tokens, 6);
        assert_eq!(expected.len(), 6, "{prompt}: reference stopped early");
        for k in [1, 2, 4] {
            let (speculated, stats) = speculative_tokens(&mut model, &tokens, k, 6);
            assert_eq!(speculated, expected, "{prompt}: k={k}");
            assert_eq!(stats.generated_tokens, 6, "{prompt}: k={k}");
            // The repeating prompt gives the n-gram source drafts, so the
            // identity covers accepted and rejected rows, not only one-row passes.
            if prompt == "abababab" {
                assert!(stats.drafted_tokens > 0, "k={k}: no drafts were proposed");
            }
        }
    }
}

/// Verification steps whose drafts are all accepted, and steps whose drafts
/// are all rejected, each commit what the greedy generation would, for k in
/// {1, 2, 4}: accepted rows are adopted, rejected rows are overwritten.
#[test]
fn scripted_all_accepted_and_all_rejected_verify_steps_match_generation() {
    use crate::speculative_generation::{SpeculationSettings, SpeculativeSession};
    #[derive(Clone, Copy)]
    enum Drafts {
        AllAccepted,
        AllRejected,
    }
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let max_new = 6;
    let expected = uncached_token_ids(&mut model, &tokens, max_new);
    for drafts in [Drafts::AllAccepted, Drafts::AllRejected] {
        for k in [1, 2, 4] {
            let mut step = model
                .begin_step_session(PromptInput::TokenIds(tokens.clone()), max_new)
                .expect("session begins");
            let settings = SpeculationSettings {
                enabled: true,
                max_draft_tokens: k,
                ..SpeculationSettings::default()
            };
            let mut speculative = SpeculativeSession::new(
                &tokens,
                settings,
                &GenerationParameters::greedy(),
                max_new,
                Vec::new(),
            )
            .expect("speculation starts");
            {
                let mut target = ProductionVerifyTarget::new(&mut model, &mut step);
                speculative.prefill(&mut target).expect("prefill");
                while speculative.finish_reason().is_none() {
                    let generated = speculative.generated().len();
                    let want = k.min(max_new - generated - 1);
                    let wrong = |token: TokenId| if token == 0 { 1 } else { 0 };
                    let proposed: Vec<TokenId> = match drafts {
                        Drafts::AllAccepted => expected[generated..generated + want].to_vec(),
                        Drafts::AllRejected => vec![wrong(expected[generated]); want],
                    };
                    let report = speculative
                        .step_with_drafts(&mut target, proposed)
                        .expect("verification step");
                    assert_eq!(report.drafted, want, "k={k}");
                    match drafts {
                        Drafts::AllAccepted => assert_eq!(report.accepted, want, "k={k}"),
                        Drafts::AllRejected => assert_eq!(report.accepted, 0, "k={k}"),
                    }
                }
            }
            assert_eq!(speculative.generated(), expected.as_slice(), "k={k}");
            assert_eq!(
                step.committed_tokens(),
                expected.as_slice(),
                "the target's committed tokens, k={k}"
            );
            model.step_finish(&mut step).expect("finish");
        }
    }
}

/// A verification pass is only ever committed as a whole: the phases refuse
/// any other step until it is, an over-long acceptance is refused and keeps
/// the pass pending, and a valid commit continues the generation exactly.
#[test]
fn verify_pass_commits_as_a_whole_and_refuses_out_of_order_calls() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = uncached_token_ids(&mut model, &tokens, 4);
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 4)
        .expect("session begins");
    let logits = model.step_prefill(&mut step).expect("prefill");
    model
        .step_commit(&mut step, greedy_token_from_logits(&logits).unwrap())
        .expect("commit");
    let start = step.committed_rows();
    let rows = model.step_verify(&mut step, &[1, 2]).expect("verify");
    assert_eq!(rows.len(), 3, "one logits row per input");
    assert_eq!(step.phase(), FirstNativeStepPhase::VerifyPending);
    assert!(
        model.step_decode(&mut step).is_err(),
        "decode waits for the commit"
    );
    assert!(model.step_verify(&mut step, &[]).is_err(), "no second pass");
    assert!(
        model.step_commit_verified(&mut step, 3, 0).is_err(),
        "more drafts than the pass ran"
    );
    assert_eq!(step.phase(), FirstNativeStepPhase::VerifyPending);
    // Nothing is accepted: the target's choice after the pending token is
    // the next token, and only the pending row is adopted.
    let next = greedy_token_from_logits(&rows[0]).unwrap();
    model
        .step_commit_verified(&mut step, 0, next)
        .expect("commit with no accepted drafts");
    assert_eq!(step.phase(), FirstNativeStepPhase::Committed);
    assert_eq!(step.committed_rows(), start + 1, "the pending row only");
    assert_eq!(step.committed_tokens(), &expected[..2]);
    let rest = continue_greedily(&mut model, &mut step, 4);
    assert_eq!(rest, expected);
}

/// A cancelled verification pass leaves no state a later session can read:
/// the next session's tokens are the uncached generation's.
#[test]
fn cancelled_verify_pass_leaves_no_state_for_the_next_session() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = uncached_token_ids(&mut model, &tokens, 3);
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 3)
        .expect("session begins");
    let logits = model.step_prefill(&mut step).expect("prefill");
    model
        .step_commit(&mut step, greedy_token_from_logits(&logits).unwrap())
        .expect("commit");
    model.step_verify(&mut step, &[1, 2]).expect("verify");
    model
        .step_cancel(&mut step)
        .expect("cancel while verifying");
    let mut next = model
        .begin_step_session(PromptInput::TokenIds(tokens), 3)
        .expect("session begins");
    let logits = model.step_prefill(&mut next).expect("prefill");
    assert_eq!(decode_greedily(&mut model, &mut next, logits, 3), expected);
}

/// Verification over bf16 stores is Unsupported and changes nothing: the
/// session stays committed and its tokens are unaffected.
#[test]
fn verification_under_bf16_kv_is_unsupported_and_changes_nothing() {
    let mut model = kv_precision_model(KvStorePrecision::Bf16, false);
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens), 2)
        .expect("session begins");
    let logits = model.step_prefill(&mut step).expect("prefill");
    model
        .step_commit(&mut step, greedy_token_from_logits(&logits).unwrap())
        .expect("commit");
    let outcome = model.step_verify(&mut step, &[1]);
    assert!(
        matches!(outcome, Err(InferenceApiError::Unsupported { .. })),
        "{outcome:?}"
    );
    assert_eq!(step.phase(), FirstNativeStepPhase::Committed);
    model.step_cancel(&mut step).expect("cancel");
}

/// Recurrent graphs take no prefix reuse: the copy would leave the suffix's
/// recurrent state at zero, so the refusal names the reason and binds nothing.
#[test]
fn recurrent_graphs_refuse_prefix_reuse_before_binding() {
    let reason = recurrent_prefix_miss(true).expect("recurrent graphs are refused");
    assert!(reason.contains("recurrent state"), "{reason}");
    assert_eq!(recurrent_prefix_miss(false), None);
}

/// A recurrent pass commits only as a whole. A partial adoption is refused by
/// the engine before any promotion, and the pending pass stays committable:
/// the full acceptance then commits and the generation continues exactly.
#[test]
fn partial_commit_of_a_recurrent_verify_pass_is_refused_and_keeps_the_pass() {
    use super::super::engine::refuse_partial_recurrent_commit;
    assert!(refuse_partial_recurrent_commit(true, 3, 1).is_err());
    assert!(refuse_partial_recurrent_commit(true, 3, 2).is_err());
    assert!(refuse_partial_recurrent_commit(true, 3, 3).is_ok());
    assert!(refuse_partial_recurrent_commit(false, 3, 1).is_ok());

    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let expected = uncached_token_ids(&mut model, &tokens, 4);
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens.clone()), 4)
        .expect("session begins");
    let logits = model.step_prefill(&mut step).expect("prefill");
    model
        .step_commit(&mut step, greedy_token_from_logits(&logits).unwrap())
        .expect("commit");
    let start = step.committed_rows();
    let drafts = expected[1..3].to_vec();
    let rows = model.step_verify(&mut step, &drafts).expect("verify");
    let next = greedy_token_from_logits(&rows[2]).unwrap();

    // Adopting only the pending row of a recurrent pass of three rows.
    let refused = model.execution_engine.commit_verified_rows(
        &mut model.runtime,
        &step.request,
        &step.committed,
        &[drafts[0]],
        start,
        1,
        true,
        3,
    );
    assert!(
        matches!(&refused, Err(InferenceApiError::KvCacheUnavailable { reason }) if reason.contains("recurrent")),
        "{refused:?}"
    );
    assert_eq!(step.phase(), FirstNativeStepPhase::VerifyPending);
    assert_eq!(step.committed_rows(), start, "nothing was adopted");

    // The pass is still pending and commits as a whole.
    model
        .step_commit_verified(&mut step, 2, next)
        .expect("full commit after the refusal");
    assert_eq!(step.committed_tokens(), expected.as_slice());
    assert_eq!(continue_greedily(&mut model, &mut step, 4), expected);
}
