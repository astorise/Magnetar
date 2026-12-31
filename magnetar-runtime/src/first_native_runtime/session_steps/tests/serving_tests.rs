//! Unit tests: speculative verification and serving over step sessions.

use super::*;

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
            let mut selector =
                RequestSelector::new(&step, SamplingPolicy::default()).expect("selector");
            let mut speculative = SpeculativeSession::new(&tokens, settings, max_new, Vec::new())
                .expect("speculation starts");
            {
                let mut target = ProductionVerifyTarget::new(&mut model, &mut step, &mut selector);
                speculative.prefill(&mut target).expect("prefill");
            }
            let mut previous_extend = None;
            while speculative.finish_reason().is_none() {
                let generated = speculative.generated().len();
                let want = k.min(max_new - generated - 1);
                let wrong = |token: TokenId| if token == 0 { 1 } else { 0 };
                let proposed: Vec<TokenId> = match drafts {
                    Drafts::AllAccepted => expected[generated..generated + want].to_vec(),
                    Drafts::AllRejected => vec![wrong(expected[generated]); want],
                };
                let report = {
                    let mut target =
                        ProductionVerifyTarget::new(&mut model, &mut step, &mut selector);
                    speculative
                        .step_with_drafts(&mut target, proposed)
                        .expect("verification step")
                };
                assert_eq!(report.drafted, want, "k={k}");
                match drafts {
                    Drafts::AllAccepted => assert_eq!(report.accepted, want, "k={k}"),
                    Drafts::AllRejected => assert_eq!(report.accepted, 0, "k={k}"),
                }
                if matches!(drafts, Drafts::AllRejected) && k == 1 && want == 1 {
                    // Successive all-rejected passes advance the absolute
                    // start while retaining two rows. The identical Arc proves
                    // the graph entry was reused, not replaced at each start;
                    // token identity below proves execution at the new position.
                    let current = model
                        .graph_cache
                        .get_extend(2)
                        .expect("the two-row extend graph is cached");
                    if let Some(previous) = &previous_extend {
                        assert!(
                            Arc::ptr_eq(previous, &current),
                            "an advancing verify pass rebuilt the cached graph"
                        );
                    } else {
                        previous_extend = Some(current);
                    }
                }
            }
            if matches!(drafts, Drafts::AllRejected) && k == 1 {
                let cached = previous_extend.expect("repeated two-row verify passes ran");
                assert_eq!(
                    cached.preparations(),
                    1,
                    "the reused graph prepared its multi-row plan only once"
                );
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

/// A verification pass writes past the committed rows of the stores. Those
/// keep every bit, while the pass is pending and once it is cancelled.
#[test]
fn a_cancelled_verify_pass_leaves_the_committed_rows_as_they_were() {
    let mut model = loaded_model();
    let tokens = prompt_tokens(&mut model, "abcdefgh");
    let mut step = model
        .begin_step_session(PromptInput::TokenIds(tokens), 8)
        .expect("session begins");
    let logits = model.step_prefill(&mut step).expect("prefill");
    let first = greedy_token_from_logits(&logits).unwrap();
    model.step_commit(&mut step, first).expect("commit");

    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&step.request);
    let layers = model.execution_engine.kv_states.lock().unwrap()[&key]
        .layer_kv
        .clone();
    let rows = step.committed_rows() as usize;
    // Each store's committed rows, and those after them.
    let stores = |model: &ProductionLoadedModel| -> Vec<[Vec<u32>; 2]> {
        let provider = resolve_kernel_execution_provider(&model.runtime, &model.provider_binding)
            .expect("the model's Provider");
        (layers.values())
            .flat_map(|layer| [&layer.k, &layer.v])
            .map(|store| {
                let tensor = provider.read_tensor(store).expect("a resident store");
                let width = tensor.data.len() / tensor.shape[0] as usize;
                let (committed, after) = tensor.data.split_at(rows * width);
                [committed, after].map(|rows| rows.iter().map(|value| value.to_bits()).collect())
            })
            .collect()
    };
    let before = stores(&model);
    assert!(!before.is_empty());

    model.step_verify(&mut step, &[1, 2]).expect("verify");
    let pending = stores(&model);
    model.step_cancel(&mut step).expect("cancel");
    let cancelled = stores(&model);
    for (store, before) in before.iter().enumerate() {
        assert_ne!(pending[store][1], before[1], "the pass wrote its rows");
        assert_eq!(pending[store][0], before[0]);
        assert_eq!(cancelled[store][0], before[0]);
    }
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

/// Each served session stops where the loop stops under its own EOS policy:
/// the EOS token is excluded, the tokens before it are delivered, and a
/// session without EOS in its tokens runs its budget. Served next to a
/// session that has no EOS, the two do not interfere.
#[test]
fn serving_sessions_select_and_stop_like_the_loop_under_their_own_settings() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let max_new = 4;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    assert_eq!(full.len(), max_new, "reference stopped early");
    let eos = full[1];
    let mut stop = StopConditions::default();
    stop.eos.eos_token_ids = vec![eos];
    let stopped = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        stop.clone(),
    );
    assert!(stopped.len() < full.len(), "the loop must stop at EOS");

    let mut with_eos = spec_for(1, &prompt, max_new, None);
    with_eos.stop = stop.clone();
    let without = spec_for(2, &other, max_new, None);
    let other_expected = loop_tokens_under(
        &mut model,
        &other,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let served =
        serve_on_production_model_with(&mut model, prefix_serving_policy(), &[with_eos, without])
            .expect("serving succeeds");
    assert_eq!(served.tokens[&ServingSessionId::new(1)], stopped);
    assert_eq!(served.tokens[&ServingSessionId::new(2)], other_expected);
    assert_eq!(
        served.outcomes[&ServingSessionId::new(1)],
        SessionOutcome::Stopped
    );
    assert_eq!(
        served.outcomes[&ServingSessionId::new(2)],
        SessionOutcome::Completed
    );
    assert_eq!(served.prefix, ServingPrefixReport::default());
}

/// The EOS output policy does not change the loop's tokens (the loop delivers
/// its EOS token under either policy), so the served tokens do not change
/// either: an Include session stops with the loop's tokens, EOS included.
#[test]
fn serving_eos_output_policy_matches_the_loop_under_either_policy() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        4,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    for output in [EosOutputPolicy::Exclude, EosOutputPolicy::Include] {
        let mut stop = StopConditions::default();
        stop.eos.eos_token_ids = vec![full[1]];
        stop.eos.output = output;
        let expected = loop_tokens_under(
            &mut model,
            &prompt,
            4,
            GenerationParameters::greedy(),
            stop.clone(),
        );
        let mut spec = spec_for(1, &prompt, 4, None);
        spec.stop = stop;
        let served = serve_on_production_model_with(&mut model, prefix_serving_policy(), &[spec])
            .expect("serving succeeds");
        assert_eq!(
            served.tokens[&ServingSessionId::new(1)],
            expected,
            "{output:?}"
        );
        // The EOS token is index 1 of `full`: `Exclude` withholds it.
        let kept = match output {
            EosOutputPolicy::Exclude => 1,
            EosOutputPolicy::Include => 2,
        };
        assert_eq!(
            served.tokens[&ServingSessionId::new(1)],
            full[..kept],
            "{output:?}"
        );
        assert_eq!(
            served.outcomes[&ServingSessionId::new(1)],
            SessionOutcome::Stopped,
            "{output:?}"
        );
    }
}

/// A stop token ends a served session exactly where the loop ends it, with the
/// tokens the loop returns, and leaves a session without one to run its budget.
#[test]
fn serving_stop_tokens_match_the_loop_and_leave_other_sessions_alone() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let max_new = 4;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    assert_eq!(full.len(), max_new, "reference stopped early");
    let stop = StopConditions {
        stop_token_ids: vec![full[2]],
        ..StopConditions::default()
    };
    let expected = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        stop.clone(),
    );
    assert_eq!(
        expected.last(),
        Some(&full[2]),
        "the loop must end on the stop token"
    );

    let other_expected = loop_tokens_under(
        &mut model,
        &other,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let mut with_stop = spec_for(1, &prompt, max_new, None);
    with_stop.stop = stop;
    let without = spec_for(2, &other, max_new, None);
    let served =
        serve_on_production_model_with(&mut model, prefix_serving_policy(), &[with_stop, without])
            .expect("serving succeeds");
    assert_eq!(served.tokens[&ServingSessionId::new(1)], expected);
    assert_eq!(served.tokens[&ServingSessionId::new(2)], other_expected);
    assert_eq!(
        served.outcomes[&ServingSessionId::new(1)],
        SessionOutcome::Stopped
    );
    assert_eq!(
        served.outcomes[&ServingSessionId::new(2)],
        SessionOutcome::Completed
    );
}

/// A long prompt prefilled in chunks beside a decoding session: both serve the
/// loop's tokens, the long prompt takes its chunk count of steps to its first
/// token, and the short session is neither delayed by it nor starved: it
/// emits one token per step from its first token on. Measured in plan steps.
#[test]
fn chunked_prefill_beside_decode_keeps_reference_tokens_and_step_fairness() {
    let mut model = loaded_model();
    let short = prompt_tokens(&mut model, "hey you");
    let long = prompt_tokens(&mut model, "abcdefghabcdefgh");
    let policy = prefix_serving_policy();
    let chunk = policy.max_prefill_chunk_tokens;
    assert!(
        long.len() > 4 * chunk,
        "the long prompt must span several chunks"
    );
    let max_new = 6;
    let short_expected = loop_tokens_under(
        &mut model,
        &short,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let long_expected = loop_tokens_under(
        &mut model,
        &long,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let specs = [
        spec_for(1, &short, max_new, None),
        spec_for(2, &long, max_new, None),
    ];
    let served =
        serve_on_production_model_with(&mut model, policy, &specs).expect("serving succeeds");
    assert_eq!(served.tokens[&ServingSessionId::new(1)], short_expected);
    assert_eq!(served.tokens[&ServingSessionId::new(2)], long_expected);

    let short_metrics = served.metrics[&ServingSessionId::new(1)];
    let long_metrics = served.metrics[&ServingSessionId::new(2)];
    let prefill_steps = |metrics: SessionMetrics, prompt: &[TokenId]| {
        metrics.first_token_at.expect("a first token") - metrics.admitted_at.expect("admitted") + 1
            == prompt.len().div_ceil(chunk) as u64
    };
    assert!(
        prefill_steps(long_metrics, &long),
        "the long prompt must take ceil(len / chunk) steps to its first token: {long_metrics:?}"
    );
    assert!(
        prefill_steps(short_metrics, &short),
        "the short prompt must not wait for the long one: {short_metrics:?}"
    );
    assert_eq!(
        short_metrics.finished_at.expect("finished") - short_metrics.first_token_at.expect("first")
            + 1,
        max_new as u64,
        "the decoding session emits one token per step from its first token on"
    );
}

/// Settings the serving path does not carry are refused before any session
/// runs, each naming its setting.
#[test]
fn serving_refuses_the_settings_it_does_not_carry() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let policy = prefix_serving_policy();
    let mut refused = |spec: ServingSessionSpec| {
        serve_on_production_model_with(&mut model, policy, &[spec])
            .expect_err("the setting must be refused")
    };

    let mut adapter = spec_for(2, &prompt, 2, Some(SCOPE));
    adapter.parameters = adapter.parameters.with_adapter_set(serving_adapter());
    assert!(matches!(
        refused(adapter),
        ServingError::InvalidRequest { .. }
    ));

    let mut out_of_range = spec_for(4, &prompt, 2, None);
    out_of_range.stop.stop_token_ids = vec![TokenId::MAX];
    assert!(matches!(
        refused(out_of_range),
        ServingError::InvalidRequest { .. }
    ));

    let mut speculative = spec_for(5, &prompt, 2, None);
    speculative.parameters = speculative
        .parameters
        .with_speculation(SpeculationSettings {
            enabled: true,
            ..SpeculationSettings::default()
        });
    speculative.parameters.kv_precisions = Some(KvPrecisions::default());
    assert!(matches!(
        refused(speculative),
        ServingError::InvalidRequest { .. }
    ));
}

/// A registered prefix is bound into the batch's sessions, and the served tokens
/// equal the loop's, with and without reuse. Under f32 the two suffixes bind
/// the prefix rows and count as hits, with the prefix's rows avoided. Under
/// bf16 and q8_0 the same lookups are counted safe misses, and the prefix
/// rows are prefilled instead, with the same tokens.
#[test]
fn serving_prefix_reuse_matches_the_loop_and_counts_bound_rows() {
    for (precision, wide_heads, reuses) in [
        (KvStorePrecision::F32, false, true),
        (KvStorePrecision::Bf16, false, false),
        (KvStorePrecision::Q8_0, true, false),
    ] {
        let mut model = serving_kv_model(precision, wide_heads);
        let full_a = prompt_tokens(&mut model, "abcdefgh");
        let full_b = prompt_tokens(&mut model, "abcdefgz");
        let boundary = full_a.len() - 2;
        assert_eq!(
            full_a[..boundary],
            full_b[..boundary],
            "the prompts share the prefix"
        );
        let max_new = 3;
        let expected_a = uncached_token_ids(&mut model, &full_a, max_new);
        let expected_b = uncached_token_ids(&mut model, &full_b, max_new);
        model
            .register_prefix(SCOPE, None, &full_a[..boundary])
            .expect("prefix registers");

        let reused = serve_on_production_model_with(
            &mut model,
            prefix_serving_policy(),
            &[
                spec_for(1, &full_a, max_new, Some(SCOPE)),
                spec_for(2, &full_b, max_new, Some(SCOPE)),
            ],
        )
        .expect("serving succeeds");
        assert_eq!(
            reused.tokens[&ServingSessionId::new(1)],
            expected_a,
            "{precision:?}"
        );
        assert_eq!(
            reused.tokens[&ServingSessionId::new(2)],
            expected_b,
            "{precision:?}"
        );
        assert!(
            reused
                .outcomes
                .values()
                .all(|outcome| *outcome == SessionOutcome::Completed),
            "{precision:?}: {:?}",
            reused.outcomes
        );

        let plain = serve_on_production_model_with(
            &mut model,
            prefix_serving_policy(),
            &[
                spec_for(3, &full_a, max_new, None),
                spec_for(4, &full_b, max_new, None),
            ],
        )
        .expect("serving without scopes succeeds");
        assert_eq!(
            plain.tokens[&ServingSessionId::new(3)],
            expected_a,
            "{precision:?}"
        );
        assert_eq!(
            plain.prefix,
            ServingPrefixReport::default(),
            "{precision:?}"
        );

        if reuses {
            assert_eq!(
                reused.prefix,
                ServingPrefixReport {
                    hits: 2,
                    misses: 0,
                    prefill_rows_avoided: 2 * boundary as u64,
                },
                "f32 reuse binds both sessions"
            );
        } else {
            assert_eq!(
                reused.prefix,
                ServingPrefixReport {
                    hits: 0,
                    misses: 2,
                    prefill_rows_avoided: 0,
                },
                "{precision:?}: a safe miss binds nothing"
            );
        }
    }
}

/// Isolation: a session shares a prefix only under the same scope and an
/// unadapted base model. A different scope, a prompt that does not start with
/// the prefix, and an adapter set are each no credit and no bound rows, and
/// the tokens still equal the loop's.
#[test]
fn serving_prefix_is_never_shared_across_scopes_prompts_or_adapters() {
    let mut model = loaded_model();
    let full = prompt_tokens(&mut model, "abcdefgh");
    let unrelated = prompt_tokens(&mut model, "hey you");
    let boundary = full.len() - 2;
    let max_new = 2;
    let expected_full = uncached_token_ids(&mut model, &full, max_new);
    let expected_other = uncached_token_ids(&mut model, &unrelated, max_new);
    model
        .register_prefix(SCOPE, None, &full[..boundary])
        .expect("prefix registers");

    let other_scope = serve_on_production_model_with(
        &mut model,
        prefix_serving_policy(),
        &[spec_for(1, &full, max_new, Some("tenant-b"))],
    )
    .expect("serving succeeds");
    assert_eq!(other_scope.tokens[&ServingSessionId::new(1)], expected_full);
    assert_eq!(other_scope.prefix, ServingPrefixReport::default());

    let no_prefix = serve_on_production_model_with(
        &mut model,
        prefix_serving_policy(),
        &[spec_for(2, &unrelated, max_new, Some(SCOPE))],
    )
    .expect("serving succeeds");
    assert_eq!(no_prefix.tokens[&ServingSessionId::new(2)], expected_other);
    assert_eq!(no_prefix.prefix, ServingPrefixReport::default());

    let mut adapted = spec_for(3, &full, max_new, Some(SCOPE));
    adapted.parameters = adapted.parameters.with_adapter_set(serving_adapter());
    let error = serve_on_production_model_with(&mut model, prefix_serving_policy(), &[adapted])
        .expect_err("adapter sessions are refused on the serving path");
    assert!(matches!(error, ServingError::InvalidRequest { .. }));
}

/// The serving loop's admission credit and the executor's bound rows agree:
/// a session's first chunk starts at the prefix boundary, so a hit prefills
/// only the suffix. The loop reports the session's processed rows, and the
/// tokens are the same.
#[test]
fn a_bound_prefix_credits_the_loop_with_exactly_its_rows() {
    let mut loop_state = ContinuousServingLoop::new(prefix_serving_policy()).expect("policy");
    let request = spec_for(7, &[1, 2, 3, 4, 5], 2, None).request;
    loop_state
        .submit_with_prefilled_prefix(request, 3)
        .expect("a strict prefix is accepted");
    let step = loop_state
        .plan_step()
        .expect("plans")
        .expect("a prefill step");
    let chunk = step.prefill.first().expect("one chunk");
    assert_eq!(chunk.start_position, 3);
    assert_eq!(chunk.len, 2);
    assert!(chunk.completes_prefill);
    assert!(
        loop_state
            .submit_with_prefilled_prefix(spec_for(8, &[1, 2], 1, None).request, 2)
            .is_err(),
        "a prefix that is the whole prompt is refused"
    );
}

/// A stop-token pattern and a stop text sequence end a served session where
/// the loop ends it, with the loop's tokens: the sequence's own tokens are
/// kept, as the loop keeps them, and another session runs its budget.
#[test]
fn serving_stop_sequences_match_the_loop_and_keep_their_tokens() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let max_new = 6;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    assert_eq!(full.len(), max_new, "reference stopped early");
    let other_expected = loop_tokens_under(
        &mut model,
        &other,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    // The loop's tokens are [232, 6, 157, 6, 157, 6] on this fixture. The
    // pattern [157, 6] first ends the run after four tokens. Token 6 is the
    // control character U+0005, a clean text stop that first ends it after two.
    let cases = [
        (
            "stop token pattern",
            StopConditions {
                stop_token_patterns: vec![vec![full[2], full[3]]],
                ..StopConditions::default()
            },
            4,
        ),
        (
            "stop text sequence",
            StopConditions {
                stop_text_sequences: vec!["\u{5}".into()],
                ..StopConditions::default()
            },
            2,
        ),
    ];
    for (label, stop, kept) in cases {
        let expected = loop_tokens_under(
            &mut model,
            &prompt,
            max_new,
            GenerationParameters::greedy(),
            stop.clone(),
        );
        assert_eq!(
            expected,
            full[..kept],
            "{label}: the loop must end after {kept} tokens"
        );
        let mut with_stop = spec_for(1, &prompt, max_new, None);
        with_stop.stop = stop;
        let without = spec_for(2, &other, max_new, None);
        let served = serve_on_production_model_with(
            &mut model,
            prefix_serving_policy(),
            &[with_stop, without],
        )
        .expect("serving succeeds");
        assert_eq!(
            served.tokens[&ServingSessionId::new(1)],
            expected,
            "{label}"
        );
        assert_eq!(
            served.tokens[&ServingSessionId::new(2)],
            other_expected,
            "{label}"
        );
        assert_eq!(
            served.outcomes[&ServingSessionId::new(1)],
            SessionOutcome::Stopped,
            "{label}"
        );
        assert_eq!(
            served.outcomes[&ServingSessionId::new(2)],
            SessionOutcome::Completed,
            "{label}"
        );
    }
}

/// A wall-clock budget stops a served session before its next token, on the
/// injected clock: the clock reads once when the batch is served, and once
/// per token. A budget of 3 ms therefore delivers the loop's first two
/// tokens, and the session is `Cancelled` by its budget. A session without a
/// budget beside it runs to completion, and the clock is not read for it.
#[test]
fn serving_budget_stops_before_the_next_token_on_the_injected_clock() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let max_new = 4;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    assert_eq!(full.len(), max_new, "reference stopped early");
    let other_expected = loop_tokens_under(
        &mut model,
        &other,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let reads = std::cell::Cell::new(0u64);
    let clock = || {
        let now = reads.get() + 1;
        reads.set(now);
        now
    };
    let mut budgeted = spec_for(1, &prompt, max_new, None);
    budgeted.max_generation_millis = Some(3);
    let without = spec_for(2, &other, max_new, None);
    // The prompt runs in one chunk, so the clock advances once per token.
    let whole_prompts = ServingPolicy {
        max_prefill_chunk_tokens: 32,
        max_step_tokens: 64,
        ..prefix_serving_policy()
    };
    assert!(prompt.len() <= whole_prompts.max_prefill_chunk_tokens);
    let served = serve_on_production_model_with_clock(
        &mut model,
        whole_prompts,
        &[budgeted, without],
        &clock,
    )
    .expect("serving succeeds");
    assert_eq!(served.tokens[&ServingSessionId::new(1)], full[..2]);
    assert_eq!(
        served.outcomes[&ServingSessionId::new(1)],
        SessionOutcome::Cancelled {
            reason: crate::serving_loop::CancelReason::DeadlineExpired,
        }
    );
    assert_eq!(served.tokens[&ServingSessionId::new(2)], other_expected);
    assert_eq!(
        served.outcomes[&ServingSessionId::new(2)],
        SessionOutcome::Completed
    );
}

/// A prompt that runs in chunks stops between two of them once its budget has
/// run out: the clock reads 1 at the start, 2 before the first chunk and 3
/// before the second. The session beside it runs to completion.
#[test]
fn serving_budget_stops_between_two_chunks_of_a_prompt() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefghabcd");
    let other = prompt_tokens(&mut model, "hey you");
    let policy = prefix_serving_policy();
    assert!(prompt.len() > 2 * policy.max_prefill_chunk_tokens);
    let expected = loop_tokens_under(
        &mut model,
        &other,
        4,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let reads = std::cell::Cell::new(0u64);
    let clock = || {
        reads.set(reads.get() + 1);
        reads.get()
    };
    let mut budgeted = spec_for(1, &prompt, 4, None);
    budgeted.max_generation_millis = Some(2);
    let without = spec_for(2, &other, 4, None);
    let served =
        serve_on_production_model_with_clock(&mut model, policy, &[budgeted, without], &clock)
            .expect("serving succeeds");
    let [budgeted, without] = [1, 2].map(ServingSessionId::new);
    assert_eq!(served.tokens[&budgeted], Vec::<TokenId>::new());
    assert_eq!(
        served.outcomes[&budgeted],
        SessionOutcome::Cancelled {
            reason: crate::serving_loop::CancelReason::DeadlineExpired,
        }
    );
    assert_eq!(reads.get(), 3, "no chunk runs after the budget");
    assert_eq!(served.tokens[&without], expected);
}

/// A zero budget delivers no token: the loop's budget check runs before its
/// first token, so the session is cancelled before it starts. A generous
/// budget on the system clock changes nothing: the session runs to the loop's
/// tokens and completes.
#[test]
fn serving_budget_of_zero_delivers_nothing_and_a_generous_one_changes_nothing() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let max_new = 4;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let zero_clock = || 0u64;
    let mut zero = spec_for(1, &prompt, max_new, None);
    zero.max_generation_millis = Some(0);
    let served = serve_on_production_model_with_clock(
        &mut model,
        prefix_serving_policy(),
        &[zero],
        &zero_clock,
    )
    .expect("serving succeeds");
    assert!(
        served
            .tokens
            .get(&ServingSessionId::new(1))
            .is_none_or(Vec::is_empty),
        "a zero budget must deliver no token"
    );
    assert_eq!(
        served.outcomes[&ServingSessionId::new(1)],
        SessionOutcome::Cancelled {
            reason: crate::serving_loop::CancelReason::DeadlineExpired,
        }
    );

    let mut generous = spec_for(2, &prompt, max_new, None);
    generous.max_generation_millis = Some(u64::MAX);
    let served = serve_on_production_model_with(&mut model, prefix_serving_policy(), &[generous])
        .expect("serving succeeds");
    assert_eq!(served.tokens[&ServingSessionId::new(2)], full);
    assert_eq!(
        served.outcomes[&ServingSessionId::new(2)],
        SessionOutcome::Completed
    );
}

/// A roomy policy: a step holds two 1024-token chunks, so either QoS profile
/// validates, and the short fixture prompts never need a chunk.
fn roomy_serving_policy() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 2048,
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

/// A QoS profile is opt-in and changes no token: a batch that names a profile
/// serves each session the loop's tokens, as a batch that names none does.
#[test]
fn serving_qos_profile_keeps_the_loops_tokens() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let other = prompt_tokens(&mut model, "hey you");
    let max_new = 4;
    let full = loop_tokens_under(
        &mut model,
        &prompt,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let other_full = loop_tokens_under(
        &mut model,
        &other,
        max_new,
        GenerationParameters::greedy(),
        StopConditions::default(),
    );
    let plain = [
        spec_for(1, &prompt, max_new, None),
        spec_for(2, &other, max_new, None),
    ];
    let mut profiled = plain.clone();
    for spec in &mut profiled {
        spec.qos = Some(crate::serving_loop::QosProfile::Batch);
    }

    let none = serve_on_production_model_with(&mut model, roomy_serving_policy(), &plain)
        .expect("serving succeeds");
    let batch = serve_on_production_model_with(&mut model, roomy_serving_policy(), &profiled)
        .expect("serving succeeds");
    for served in [&none, &batch] {
        assert_eq!(served.tokens[&ServingSessionId::new(1)], full);
        assert_eq!(served.tokens[&ServingSessionId::new(2)], other_full);
        assert_eq!(
            served.outcomes[&ServingSessionId::new(1)],
            SessionOutcome::Completed
        );
    }
}

/// A profile is applied to the batch's policy: a policy whose step budget
/// cannot hold two of the profile's chunks is refused, not served unchanged.
#[test]
fn serving_qos_profile_is_applied_to_the_policy_and_refused_when_it_cannot_hold() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let mut batch = spec_for(1, &prompt, 4, None);
    batch.qos = Some(crate::serving_loop::QosProfile::Batch);
    // The prefix tests' step budget (8) holds neither profile's chunks.
    let error = serve_on_production_model_with(&mut model, prefix_serving_policy(), &[batch])
        .expect_err("the profile's policy is invalid for this step budget");
    assert!(
        matches!(error, ServingError::InvalidPolicy { .. }),
        "got {error:?}"
    );
}

/// Sessions of one batch must name the same QoS profile, or none: a mixed
/// batch is refused before any session runs.
#[test]
fn serving_refuses_a_batch_that_mixes_qos_profiles() {
    let mut model = loaded_model();
    let prompt = prompt_tokens(&mut model, "abcdefgh");
    let plain = spec_for(1, &prompt, 4, None);
    let mut interactive = spec_for(2, &prompt, 4, None);
    interactive.qos = Some(crate::serving_loop::QosProfile::Interactive);
    let error =
        serve_on_production_model_with(&mut model, roomy_serving_policy(), &[plain, interactive])
            .expect_err("mixed profiles are refused");
    assert_eq!(
        error,
        ServingError::InvalidRequest {
            reason: "sessions of one batch must name the same QoS profile, or none",
        }
    );
}

#[test]
fn verify_rejects_execution_reported_kv_row_count_mismatch() {
    let layer = |rows| FirstNativeLayerKvState {
        k: TensorResourceId::new("verify-test.k"),
        v: TensorResourceId::new("verify-test.v"),
        rows,
        history_schema: None,
        history_owner: None,
        history_position: None,
    };
    let mut committed = LayerKvMap::new();
    committed.insert(0, layer(Some(3)));
    let mut extended = LayerKvMap::new();
    extended.insert(0, layer(Some(6)));
    assert!(validate_extended_kv_rows(&committed, &extended, 3, 3).is_ok());

    extended.insert(0, layer(Some(5)));
    let error = validate_extended_kv_rows(&committed, &extended, 3, 3)
        .expect_err("a divergent execution-reported row count must fail closed");
    assert!(error.to_string().contains("expected 6"), "{error}");

    extended.insert(0, layer(None));
    assert!(
        validate_extended_kv_rows(&committed, &extended, 3, 3).is_err(),
        "copy-based history cannot prove an in-place extend"
    );
    assert!(
        validate_extended_kv_rows(&LayerKvMap::new(), &LayerKvMap::new(), 3, 3).is_err(),
        "an empty layer map cannot prove an in-place extend"
    );

    committed.insert(1, layer(Some(3)));
    extended.insert(0, layer(Some(6)));
    let error = validate_extended_kv_rows(&committed, &extended, 3, 3)
        .expect_err("an omitted layer must fail closed");
    assert!(error.to_string().contains("set of KV layers"), "{error}");
}

#[test]
fn a_revocation_cancels_or_fails_a_served_step() {
    use super::held_pins_tests::{model_with_generations, projection};
    use crate::kernel_delivery::tests::config;
    use crate::kernel_registry::RevocationInFlightPolicy;

    for policy in [
        RevocationInFlightPolicy::AllowToComplete,
        RevocationInFlightPolicy::CancelIfSafe,
        RevocationInFlightPolicy::FailClosed,
        RevocationInFlightPolicy::ProviderSpecific,
    ] {
        let shapes = loaded_model();
        let first = projection(&shapes, 1, "n");
        let second = projection(&shapes, 1, "n+1");
        let (mut model, n, _) = model_with_generations(&first, &second);
        let mut configuration = config();
        configuration.kernel_revocation_in_flight = policy;
        model.runtime.set_config_for_test(configuration);
        let prompt = prompt_tokens(&mut model, "abcdefgh");
        let id = ServingSessionId::new(1);
        let chunk = |start_position: usize, len: usize| PrefillChunk {
            session: id,
            start_position,
            len,
            completes_prefill: start_position + len == prompt.len(),
        };
        let spec = ServingSessionSpec {
            request: ServingRequest {
                id,
                prompt_tokens: prompt.len(),
                max_new_tokens: 8,
                priority: 0,
                deadline_step: None,
                supports_chunked_prefill: true,
            },
            prompt: prompt.clone(),
            parameters: GenerationParameters::greedy(),
            stop: StopConditions::default(),
            max_generation_millis: None,
            qos: None,
        };
        let clock = SystemServingClock::new();
        // The span length covers the whole prompt: the second chunk is longer than 4 rows.
        let span = prompt.len() as u64;
        let mut executor = StepServingExecutor::new(&mut model, span, [(spec, None)], &clock);
        // Revoked between two chunks of the prefill.
        assert_eq!(executor.prefill(&chunk(0, 4)), None);
        executor
            .model_for_tests()
            .runtime
            .kernel_registry_mut()
            .revoke_kernel(&n.kernel, "test");
        let outcome = executor.prefill(&chunk(4, prompt.len() - 4));
        match policy {
            // The prefill completes without the revoked kernel: the session stays open.
            RevocationInFlightPolicy::AllowToComplete => assert!(
                !matches!(
                    &outcome,
                    Some(StepOutcome::Failed(_)) | Some(StepOutcome::Cancel(_))
                ),
                "{outcome:?}"
            ),
            RevocationInFlightPolicy::CancelIfSafe => {
                assert_eq!(outcome, Some(StepOutcome::Cancel(CancelReason::Requested)));
            }
            RevocationInFlightPolicy::FailClosed | RevocationInFlightPolicy::ProviderSpecific => {
                assert!(
                    matches!(&outcome, Some(StepOutcome::Failed(reason))
                        if reason.starts_with("kernel revoked: ")),
                    "{policy:?}: {outcome:?}"
                );
            }
        }
        let after = executor.decode(id, false);
        if policy == RevocationInFlightPolicy::AllowToComplete {
            assert!(
                !matches!(&after, StepOutcome::Failed(reason)
                    if reason.contains("no open step session")),
                "{after:?}"
            );
            continue;
        }
        // The session is gone, not left until the executor closes.
        assert!(
            matches!(&after, StepOutcome::Failed(reason)
                if reason.contains("no open step session")),
            "{policy:?}: {after:?}"
        );
    }
}
