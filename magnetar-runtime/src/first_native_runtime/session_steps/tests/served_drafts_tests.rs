//! Served sessions whose requests speculate, against the generation loop's
//! answer to each request on its own.

use super::arrivals_tests::{Answer, Served, alone, live, policy, request, seeded};
use super::*;
use crate::generation::GenerationDiagnosticKind;
use crate::serving_loop::QosProfile;
use crate::speculative_generation::{DraftSourceKind, SpeculationStats};

/// `request`, which drafts after one repeated token: the fixture's short
/// answers repeat no longer run.
fn speculative(mut request: ProductionGenerationRequest) -> ProductionGenerationRequest {
    request.parameters.speculation = SpeculationSettings {
        enabled: true,
        max_draft_tokens: 4,
        source: DraftSourceKind::NGram { max_ngram: 1 },
        ..SpeculationSettings::default()
    };
    request
}

/// Serves `requests` together, and returns the answers in their order and how
/// many passes several sessions shared.
fn serve(
    model: &mut ProductionLoadedModel,
    requests: &[ProductionGenerationRequest],
) -> (Vec<GenerationResult>, u64) {
    let mut serving = model.serve(policy()).expect("a valid policy");
    let ids: Vec<_> = requests
        .iter()
        .map(|request| {
            serving
                .submit(request.clone(), None, QosProfile::Interactive)
                .expect("submitted")
        })
        .collect();
    let mut served = Served::default();
    served.finish(&mut serving);
    let answers = ids.iter().map(|id| served.answers[id].result().clone());
    (answers.collect(), serving.executor.shared_passes)
}

/// Steps until a pass has verified more tokens of session `id` than it gave.
fn run_until_ahead(serving: &mut ProductionServing<'_>, served: &mut Served, id: ServingSessionId) {
    while !serving.executor.has_tokens_ahead(id) {
        served.step(serving);
        let answer = served.answers.get(&id);
        assert!(
            answer.is_none_or(|answer| answer.ended.is_none()),
            "no pass verified several tokens: {answer:?}"
        );
    }
}

fn stats(result: &GenerationResult) -> SpeculationStats {
    (result.output.usage.speculation).expect("the drafts are counted")
}

/// The longest answer the fixture gives to this prompt: 232, 6, 157, then 6 and
/// 157 again and again, and 247. A pass verifies tokens that repeat.
fn repeating() -> ProductionGenerationRequest {
    request("abcdefgh", 22)
}

/// What `answer` says and what it counts, without the times and the names that
/// the loop leaves out when it speculates.
fn said(answer: &Answer) -> impl PartialEq + std::fmt::Debug + use<> {
    let stream: Vec<_> = answer
        .events
        .iter()
        .map(|event| match event {
            GenerationStreamEvent::Token {
                token_id,
                text_delta,
            } => (Some(*token_id), text_delta.clone()),
            GenerationStreamEvent::Finished { text_delta, .. } => (None, text_delta.clone()),
        })
        .collect();
    let result = answer.result();
    let output = &result.output;
    (
        stream,
        output.generated_token_ids.clone(),
        output.finish_reason,
        output.usage.speculation,
        output.usage.total_tokens,
        output.diagnostics.clone(),
        result.decoded_text.clone(),
    )
}

/// A session alone verifies the drafts the loop would, counts them alike, and
/// ends where it does: greedy and seeded, with penalties, at any length, on an
/// EOS token given or withheld in the middle of a pass.
#[test]
fn a_session_alone_speculates_as_the_loop_does() {
    let mut model = loaded_model();
    let mut penalized = seeded("abcdefgh", 12, 5);
    penalized.parameters.repetition_penalty = Some(1.3);
    let mut requests = vec![seeded("hey you", 16, 7), penalized];
    requests.extend((1..=16).map(|max_new| request("abcdefgh", max_new)));
    let greedy = alone(&mut model, repeating()).tokens();
    for token in &greedy {
        for output in [EosOutputPolicy::Include, EosOutputPolicy::Exclude] {
            let mut stopped = repeating();
            stopped.stop_conditions.eos.eos_token_ids = vec![*token];
            stopped.stop_conditions.eos.output = output;
            requests.push(stopped);
        }
    }
    let mut accepted = 0;
    for request in requests {
        let speculative = speculative(request);
        let expected = alone(&mut model, speculative.clone());
        let mut serving = model.serve(policy()).expect("a valid policy");
        let id = serving
            .submit(speculative, None, QosProfile::Interactive)
            .expect("submitted");
        let mut served = Served::default();
        served.finish(&mut serving);
        accepted += stats(expected.result()).accepted_tokens;
        assert_eq!(said(&served.answers[&id]), said(&expected));
    }
    assert!(accepted > 40, "only {accepted} drafts were accepted");
}

/// Every token is the first one's, a step's own or an accepted draft: none that
/// a pass verified past the end of the answer is counted.
fn assert_counts(result: &GenerationResult) {
    let stats = stats(result);
    let given = result.output.generated_token_ids.len() as u64;
    assert_eq!(1 + stats.steps + stats.accepted_tokens, given, "{stats:?}");
}

/// Stop tokens and sequences, which `generate` refuses beside speculation, end
/// a served answer wherever they fall in a pass.
#[test]
fn a_verified_token_ends_the_answer_as_any_other() {
    let mut model = loaded_model();
    let greedy = alone(&mut model, repeating()).tokens();
    let mut requests = Vec::new();
    // Each ends the answer at another token of a pass.
    for length in 1..=greedy.len() {
        let mut stopped = repeating();
        stopped.stop_conditions.stop_token_patterns = vec![greedy[..length].to_vec()];
        requests.push(stopped);
    }
    let mut stopped = repeating();
    stopped.stop_conditions.stop_token_ids = vec![greedy[1]];
    requests.push(stopped);
    let mut accepted = 0;
    for request in requests {
        let expected = alone(&mut model, request.clone()).result().output.clone();
        let (answers, _) = serve(&mut model, &[speculative(request)]);
        let output = &answers[0].output;
        assert_eq!(output.generated_token_ids, expected.generated_token_ids);
        assert_eq!(output.finish_reason, expected.finish_reason);
        assert_counts(&answers[0]);
        accepted += stats(&answers[0]).accepted_tokens;
    }
    assert!(accepted > 15, "only {accepted} drafts were accepted");
}

/// Sessions that can share a pass do it rather than verify drafts, and one
/// left alone goes back to its drafts. The tokens are the loop's.
#[test]
fn sessions_share_passes_before_they_speculate() {
    let mut model = together_tests::deep_model();
    let requests = [
        request("abcdefgh", 20),
        seeded("hey you", 6, 7),
        request("abcdefgh", 6),
    ];
    let expected = requests
        .each_ref()
        .map(|request| alone(&mut model, request.clone()).tokens());
    let (answers, shared) = serve(&mut model, &requests.map(speculative));
    for (answer, expected) in answers.iter().zip(&expected) {
        assert_eq!(&answer.output.generated_token_ids, expected);
    }
    assert!(shared >= 4, "{shared} passes were shared");
    let [long, short, other] = [0, 1, 2].map(|index| stats(&answers[index]));
    assert_eq!((short.drafted_tokens, other.drafted_tokens), (0, 0));
    assert!(long.drafted_tokens > 0, "{long:?}");
    assert!(long.target_only_steps >= shared, "{long:?}");
}

/// A session that arrives while another gives tokens it has ahead verifies no
/// drafts of its own, or the two would never meet. Its neighbour runs no step
/// before it has given what it holds.
#[test]
fn a_session_that_arrives_meets_the_one_that_was_ahead() {
    let mut model = loaded_model();
    // The second one repeats its prompt, and so has drafts from its first step.
    let mut second = request("", 9);
    second.prompt = PromptInput::TokenIds(vec![257, 98, 0, 232, 6, 157]);
    let requests = [repeating(), second];
    let expected = requests
        .each_ref()
        .map(|request| alone(&mut model, request.clone()).tokens());
    let [first, second] = requests.map(speculative);
    let whole_prompts = ServingPolicy {
        max_step_tokens: 16,
        max_prefill_chunk_tokens: 8,
        ..policy()
    };
    let mut serving = model.serve(whole_prompts).expect("a valid policy");
    let mut served = Served::default();
    let first = serving
        .submit(first, None, QosProfile::Interactive)
        .expect("submitted");
    run_until_ahead(&mut serving, &mut served, first);
    let second = serving
        .submit(second, None, QosProfile::Interactive)
        .expect("submitted");
    let mut met_ahead = false;
    while !served.answers.contains_key(&second) || served.answers[&second].ended.is_none() {
        served.step(&mut serving);
        let decodes = (served.answers.get(&second)).is_some_and(|answer| !answer.events.is_empty());
        met_ahead |= decodes && serving.executor.has_tokens_ahead(first);
    }
    assert!(met_ahead, "the first session gave its tokens too soon");
    assert!(serving.executor.shared_passes >= 6);
    served.finish(&mut serving);
    for (id, expected) in [first, second].iter().zip(&expected) {
        assert_eq!(&served.answers[id].tokens(), expected);
        assert_counts(served.answers[id].result());
    }
    assert_eq!(stats(served.answers[&second].result()).drafted_tokens, 0);
}

/// Sessions that cannot share a pass each verify their own drafts.
#[test]
fn sessions_of_a_model_that_shares_no_pass_all_speculate() {
    let executor = Arc::new(ReplayingExecutor::new());
    executor.one_session_a_step.store(true, Ordering::Relaxed);
    let mut model = loaded_model_on(
        production_shaped_canonical_fixture(),
        Arc::new(ReplayingProvider {
            inner: ReferenceCpuProvider::new(),
            executor,
        }),
    );
    let requests = [request("abcdefgh", 16), request("hey you", 16)].map(speculative);
    let expected = requests
        .each_ref()
        .map(|request| alone(&mut model, request.clone()).result().output.clone());
    let (answers, shared) = serve(&mut model, &requests);
    assert_eq!(shared, 0);
    for (answer, expected) in answers.iter().zip(&expected) {
        assert_eq!(
            answer.output.generated_token_ids,
            expected.generated_token_ids
        );
        assert_eq!(answer.output.usage.speculation, expected.usage.speculation);
        assert!(stats(answer).accepted_tokens > 0);
    }
}

/// A session that leaves with verified tokens still to give returns those it
/// gave, and nothing is left of it.
#[test]
fn a_session_cancelled_with_tokens_ahead_returns_what_it_gave() {
    let mut model = loaded_model();
    let whole = alone(&mut model, speculative(request("abcdefgh", 16))).tokens();
    let mut kept = None;
    for _ in 0..3 {
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        let id = serving
            .submit(
                speculative(request("abcdefgh", 16)),
                None,
                QosProfile::Interactive,
            )
            .expect("submitted");
        run_until_ahead(&mut serving, &mut served, id);
        let given = served.answers[&id].tokens();
        let result = serving.cancel(id).expect("it was running").expect("one");
        assert_eq!(result.output.finish_reason, FinishReason::Cancelled);
        assert_eq!(result.output.generated_token_ids, given);
        assert_eq!(given, whole[..given.len()]);
        let stats = stats(&result);
        assert_eq!(stats.generated_tokens, given.len() as u64);
        // The first token of its last pass, an accepted draft, was given.
        assert_eq!(
            1 + stats.steps + stats.accepted_tokens,
            given.len() as u64 + 1
        );
        drop(serving);
        // The first round fills what the model keeps for the next requests.
        assert_eq!(*kept.get_or_insert(live(&model)), live(&model));
    }
}

/// Verified tokens wait for their step, so a kernel revoked in between refuses
/// them as it refuses the step that would have computed them: the last token of
/// an answer as any other.
#[test]
fn a_revocation_refuses_the_tokens_ahead() {
    use super::held_pins_tests::{model_with_generations, projection};
    use crate::kernel_delivery::tests::config;
    use crate::kernel_registry::RevocationInFlightPolicy;

    let mut last_tokens_ahead = 0;
    for (policy_in_flight, max_new, at_the_last) in [
        (RevocationInFlightPolicy::AllowToComplete, 16, false),
        (RevocationInFlightPolicy::FailClosed, 16, false),
        (RevocationInFlightPolicy::CancelIfSafe, 16, false),
        (RevocationInFlightPolicy::AllowToComplete, 10, true),
        (RevocationInFlightPolicy::FailClosed, 10, true),
        (RevocationInFlightPolicy::CancelIfSafe, 10, true),
    ] {
        let shapes = loaded_model();
        let first = projection(&shapes, 1, "n");
        let second = projection(&shapes, 1, "n+1");
        let (mut model, n, _) = model_with_generations(&first, &second);
        let mut configuration = config();
        configuration.kernel_revocation_in_flight = policy_in_flight;
        model.runtime.set_config_for_test(configuration);
        let request = speculative(request("abcdefgh", max_new));
        let whole = alone(&mut model, request.clone()).tokens();
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        let id = serving
            .submit(request, None, QosProfile::Interactive)
            .expect("submitted");
        run_until_ahead(&mut serving, &mut served, id);
        while at_the_last && served.answers[&id].tokens().len() + 1 < max_new {
            served.step(&mut serving);
        }
        assert!(serving.executor.has_tokens_ahead(id));
        let given = served.answers[&id].tokens();
        last_tokens_ahead += usize::from(given.len() + 1 == max_new);
        (serving.executor.model_for_tests().runtime)
            .kernel_registry_mut()
            .revoke_kernel(&n.kernel, "test");
        served.finish(&mut serving);
        let answer = &served.answers[&id];
        if policy_in_flight == RevocationInFlightPolicy::AllowToComplete {
            assert_eq!(answer.tokens(), whole);
            continue;
        }
        assert_eq!(answer.tokens(), given);
        let refusal = answer.ended.as_ref().expect("it ended").as_ref();
        let refusal = refusal.expect_err("no result");
        if policy_in_flight == RevocationInFlightPolicy::CancelIfSafe {
            assert_eq!(*refusal, InferenceApiError::GenerationCancelled);
        } else {
            let revoked = matches!(refusal, InferenceApiError::KernelRevoked { .. });
            assert!(revoked, "{refusal:?}");
        }
    }
    assert_eq!(last_tokens_ahead, 3);
}

/// A pass over drafts that fails costs the session its drafts, not its answer.
#[test]
fn a_failed_verification_pass_costs_no_answer() {
    let mut model = loaded_model();
    let expected = alone(&mut model, request("abcdefgh", 16)).tokens();
    for rows in 2..=5 {
        let mut graph = model.component_extend_graph(4, rows).expect("it builds");
        for node in graph.nodes.values_mut() {
            if node.operator.name() == "attention" {
                node.attributes.insert(
                    "head_dimension".into(),
                    crate::operator::OperatorAttributeValue::Integer(3),
                );
            }
        }
        let broken = model.graph_cache.prepare_extend(&model.runtime, graph);
        model.graph_cache.insert_extend(rows, Arc::new(broken));
    }
    let (answers, _) = serve(&mut model, &[speculative(request("abcdefgh", 16))]);
    let output = &answers[0].output;
    assert_eq!(output.generated_token_ids, expected);
    let [diagnostic] = &output.diagnostics[..] else {
        panic!("one diagnostic: {:?}", output.diagnostics);
    };
    assert_eq!(
        diagnostic.kind,
        GenerationDiagnosticKind::SpeculationUnsupported
    );
    assert!(diagnostic.message.contains("a verification pass failed"));
    assert_eq!(output.usage.speculation, None, "no draft was verified");
}

/// A model that verifies no drafts answers without them, and says so, as the
/// loop does.
#[test]
fn a_model_that_verifies_no_drafts_answers_without_them() {
    let without_the_graph = loaded_model();
    without_the_graph.graph_cache.set_extend_graph_export(false);
    let quantized = kv_precision_model(KvStorePrecision::Bf16, false);
    for mut model in [without_the_graph, quantized] {
        let plain = alone(&mut model, request("abcdefgh", 8)).tokens();
        let request = speculative(request("abcdefgh", 8));
        let expected = alone(&mut model, request.clone()).result().output.clone();
        let (answers, _) = serve(&mut model, &[request]);
        let output = &answers[0].output;
        assert_eq!(output.generated_token_ids, plain);
        assert_eq!(output.usage.speculation, None);
        assert_eq!(output.diagnostics, expected.diagnostics);
        assert_eq!(output.diagnostics.len(), 1);
    }
}

/// A recurrent model verifies no drafts either. The loop refuses the request
/// for it; a served session, which learns it once its prompt ran, gives the
/// whole answer and says so. Its prompt runs in one pass, also when it is
/// longer than a chunk.
#[test]
fn a_recurrent_model_answers_without_drafts() {
    let mut model = loaded_model_over(hybrid_canonical_fixture(2));
    for (prompt, longer) in [("hi", false), ("abcdef", true)] {
        let plain = alone(&mut model, request(prompt, 8));
        let prompt_tokens = plain.result().output.usage.prompt_tokens as usize;
        assert_eq!(prompt_tokens > policy().max_prefill_chunk_tokens, longer);
        let plain = plain.tokens();
        let speculative = speculative(request(prompt, 8));
        let refused = model.generate(speculative.clone(), None);
        assert!(
            matches!(refused, Err(InferenceApiError::Unsupported { .. })),
            "{refused:?}"
        );
        let (answers, _) = serve(&mut model, &[speculative]);
        let output = &answers[0].output;
        assert_eq!(output.generated_token_ids, plain);
        assert_eq!(output.usage.speculation, None);
        let [diagnostic] = &output.diagnostics[..] else {
            panic!("{:?}", output.diagnostics);
        };
        assert!(
            diagnostic.message.contains("recurrent"),
            "{}",
            diagnostic.message
        );
    }
}

/// A Provider with the Kernels of a shared pass does not make a model share
/// one: its graph or its histories may refuse it. Each of its sessions then
/// goes to its drafts, and says why it verifies none.
#[test]
fn sessions_whose_shared_pass_is_refused_say_why_they_verify_no_drafts() {
    let recurrent = loaded_model_over(hybrid_canonical_fixture(2));
    let quantized = kv_precision_model(KvStorePrecision::Bf16, false);
    for mut model in [recurrent, quantized] {
        assert!(model.sessions_per_pass().is_ok(), "the Kernels are there");
        // The second one never decodes alone.
        let requests = [request("hi", 8), request("hey", 3), request("abc", 8)];
        let expected = requests
            .each_ref()
            .map(|request| alone(&mut model, request.clone()).tokens());
        let (answers, shared) = serve(&mut model, &requests.map(speculative));
        assert_eq!(shared, 0);
        for (answer, expected) in answers.iter().zip(&expected) {
            let output = &answer.output;
            assert_eq!(&output.generated_token_ids, expected);
            assert_eq!(output.usage.speculation, None);
            let kinds: Vec<_> = output.diagnostics.iter().map(|said| said.kind).collect();
            assert_eq!(kinds, [GenerationDiagnosticKind::SpeculationUnsupported]);
        }
    }
}
