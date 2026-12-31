//! Sessions served as they arrive, against the generation loop's answer to
//! each request on its own.

use super::super::arrivals::*;
use super::*;
use crate::output_constraints::OutputConstraint;
use crate::sampling_plan::{FallbackPolicy, ProviderSamplingCapability, REFERENCE_PROCESSORS};
use crate::serving_loop::QosProfile;

/// A step holds two chunks of four rows.
pub(super) fn policy() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 8,
        max_prefill_chunk_tokens: 4,
        max_active_sessions: 4,
        kv_capacity_tokens: 1024,
        stream_capacity: 4,
        stall_budget_steps: 2,
        aging_steps_per_level: 4,
        prefill_time_budget_micros: None,
        prefill_token_cost_micros: 0,
    }
}

pub(super) fn request(prompt: &str, max_new: usize) -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt.into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(max_new),
        max_generation_millis: None,
    }
}

pub(super) fn seeded(prompt: &str, max_new: usize, seed: u64) -> ProductionGenerationRequest {
    let mut request = request(prompt, max_new);
    request.parameters.greedy = false;
    request.parameters.sampling_enabled = true;
    request.parameters.temperature = 1.0;
    request.parameters.seed = Some(seed);
    request
}

/// All that a client sees of one answer.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Answer {
    pub(super) events: Vec<GenerationStreamEvent>,
    pub(super) ended: Option<Result<GenerationResult, InferenceApiError>>,
}

impl Answer {
    pub(super) fn tokens(&self) -> Vec<TokenId> {
        self.events
            .iter()
            .filter_map(|event| match event {
                GenerationStreamEvent::Token { token_id, .. } => Some(*token_id),
                GenerationStreamEvent::Finished { .. } => None,
            })
            .collect()
    }

    pub(super) fn result(&self) -> &GenerationResult {
        self.ended
            .as_ref()
            .expect("the session is over")
            .as_ref()
            .expect("the session has a result")
    }

    /// Without what differs between two runs of one request: names, and the
    /// times, of which only the presence stays.
    pub(super) fn comparable(mut self) -> Self {
        let untimed = |usage: &mut GenerationUsage| {
            usage.prefill_duration_millis = usage.prefill_duration_millis.map(|_| 0);
            usage.decode_duration_millis = usage.decode_duration_millis.map(|_| 0);
            usage.tokens_per_second = None;
        };
        for event in &mut self.events {
            if let GenerationStreamEvent::Finished { usage, .. } = event {
                untimed(usage);
            }
        }
        if let Some(Ok(result)) = &mut self.ended {
            untimed(&mut result.output.usage);
            result.output.request_id = GenerationRequestId::new("any").expect("a name");
            result.session = None;
        }
        self
    }
}

/// The generation loop's answer to `request` on its own.
pub(super) fn alone(
    model: &mut ProductionLoadedModel,
    request: ProductionGenerationRequest,
) -> Answer {
    let mut events = Vec::new();
    let ended = model
        .generate_streaming(request, None, &mut |event| {
            events.push(event);
            std::ops::ControlFlow::Continue(())
        })
        .map(|generation| generation.result);
    Answer {
        events,
        ended: Some(ended),
    }
}

/// Answers by session, and the sessions in the order of their events.
#[derive(Default)]
pub(super) struct Served {
    pub(super) answers: BTreeMap<ServingSessionId, Answer>,
    order: Vec<ServingSessionId>,
}

impl Served {
    pub(super) fn step(&mut self, serving: &mut ProductionServing<'_>) {
        for event in serving.step() {
            self.order.push(event.session);
            let answer = self.answers.entry(event.session).or_default();
            assert!(answer.ended.is_none(), "an event after the end");
            match event.update {
                ServedUpdate::Stream(event) => answer.events.push(event),
                ServedUpdate::Ended(ended) => answer.ended = Some(*ended),
            }
        }
    }

    pub(super) fn finish(&mut self, serving: &mut ProductionServing<'_>) {
        for _ in 0..200 {
            if serving.is_idle() {
                return;
            }
            self.step(serving);
        }
        panic!("sessions are left after 200 steps");
    }
}

/// Serves `requests`, each arriving after the steps it names, and checks each
/// answer against the generation loop's.
fn assert_served_like_the_loop(
    model: &mut ProductionLoadedModel,
    requests: &[(usize, ProductionGenerationRequest)],
) -> Served {
    let expected: Vec<Answer> = requests
        .iter()
        .map(|(_, request)| alone(model, request.clone()).comparable())
        .collect();
    for answer in &expected {
        assert!(matches!(answer.ended, Some(Ok(_))), "{:?}", answer.ended);
    }
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    let mut ids = Vec::new();
    for (arrives_after, request) in requests {
        for _ in 0..*arrives_after {
            served.step(&mut serving);
        }
        ids.push(
            serving
                .submit(request.clone(), None, QosProfile::Interactive)
                .expect("the request is served"),
        );
    }
    served.finish(&mut serving);
    for (index, (id, expected)) in ids.iter().zip(expected).enumerate() {
        let answer = served.answers[id].clone();
        assert_eq!(answer.comparable(), expected, "request {index}");
    }
    served
}

#[test]
fn sessions_that_arrive_and_leave_get_the_loops_answers() {
    let mut model = loaded_model();
    let served = assert_served_like_the_loop(
        &mut model,
        &[
            (0, request("abcdefghabcdefgh", 8)),
            (2, request("hi", 2)),
            (1, seeded("hey you", 6, 7)),
            (3, request("abcdefgh", 3)),
        ],
    );
    let alternate = |run: &[ServingSessionId]| run[0] == run[2] && run[0] != run[1];
    assert!(
        served.order.windows(3).any(alternate),
        "the sessions must run together: {:?}",
        served.order
    );
}

/// What the request asks for reaches the served session: seeded sampling,
/// penalties, banned tokens, planned sampling, an output constraint, a stop
/// token, the EOS output policy and the precision of its KV history.
#[test]
fn a_served_session_carries_the_requests_settings() {
    let mut model = loaded_model();
    let greedy = alone(&mut model, request("abcdefgh", 6)).tokens();
    assert_eq!(greedy.len(), 6, "the reference stopped early");

    let mut processed = seeded("abcdefgh", 6, 11);
    processed.parameters.repetition_penalty = Some(1.5);
    processed.parameters.banned_token_ids = vec![greedy[0]];
    let mut constrained = request("abcdefgh", 6);
    constrained.parameters.output_constraint = Some(OutputConstraint::regex("[a-c]{2,4}"));
    constrained.stop_conditions.eos.eos_token_ids = vec![fixture::E2E_FIXTURE_EOS_TOKEN];
    let mut stopped = request("abcdefgh", 6);
    stopped.stop_conditions.stop_token_ids = vec![greedy[2]];
    let mut withheld = request("abcdefgh", 6);
    withheld.stop_conditions.eos.eos_token_ids = vec![greedy[1]];
    withheld.stop_conditions.eos.output = EosOutputPolicy::Exclude;
    let mut planned = seeded("abcdefgh", 6, 3);
    planned.parameters.device_sampling = Some(crate::generation::DeviceSamplingSettings {
        capability: ProviderSamplingCapability::new(REFERENCE_PROCESSORS, true),
        fallback: FallbackPolicy::Reject,
    });
    let mut halved = request("abcdefgh", 6);
    halved.parameters.kv_precisions = Some(KvPrecisions::uniform(KvStorePrecision::Bf16));
    assert_served_like_the_loop(
        &mut model,
        &[
            (0, seeded("abcdefgh", 6, 5)),
            (0, processed),
            (1, constrained),
            (0, stopped),
            (2, withheld),
            (0, halved),
            (1, planned),
        ],
    );
}

/// The text a stream keeps back, a U+FFFD that more bytes could complete, comes
/// with the end of the answer.
#[test]
fn an_answer_gives_the_text_kept_back_at_its_end() {
    let mut model = loaded_model();
    let ends_with_text = |answer: &Answer| {
        let last = answer.events.last();
        matches!(last, Some(GenerationStreamEvent::Finished { text_delta, .. }) if text_delta.is_some())
    };
    // The three bytes of U+FFFD, drawn until they come in their order.
    let drawn = (0..500)
        .map(|seed| {
            let mut request = seeded("hi", 3, seed);
            request.parameters.allowed_token_ids = Some([0xEF, 0xBF, 0xBD].map(|b| b + 1).into());
            request
        })
        .find(|request| ends_with_text(&alone(&mut model, request.clone())))
        .expect("one seed in 27 draws them in order");
    let served = assert_served_like_the_loop(&mut model, &[(0, drawn)]);
    assert!(served.answers.values().all(ends_with_text));
}

/// A long prompt runs in chunks beside a session that decodes, which gets its
/// token at every step.
#[test]
fn a_long_prompt_does_not_hold_back_a_session_that_decodes() {
    let mut model = loaded_model();
    assert!(model.splits_prompts(4).expect("the graph builds"));
    let long = "abcdefghabcdefghabcdefgh";
    let expected = alone(&mut model, request(long, 2)).tokens();
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    let decoding = serving
        .submit(request("hi", 16), None, QosProfile::Interactive)
        .expect("submitted");
    served.step(&mut serving);
    let arrived = serving
        .submit(request(long, 2), None, QosProfile::Interactive)
        .expect("submitted");
    let mut steps = 0;
    while !served.answers.contains_key(&arrived) {
        let before = served.answers[&decoding].tokens().len();
        served.step(&mut serving);
        assert_eq!(served.answers[&decoding].tokens().len(), before + 1);
        steps += 1;
    }
    assert!(steps > 2, "the prompt ran in {steps} steps");
    served.finish(&mut serving);
    assert_eq!(served.answers[&arrived].tokens(), expected);
}

/// A model spread over several Devices runs each prompt in one step, however
/// long, with the loop's answers.
#[test]
fn a_model_that_cannot_split_prompts_runs_them_whole() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let trust = ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone());
    let mut model = ProductionLoadedModel::load(
        fixture,
        &payload_source,
        trust,
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("the model loads");
    model.graph_cache.set_tensor_parallel(true);
    assert!(!model.splits_prompts(4).expect("no graph is needed"));
    let short_steps = |model: &mut ProductionLoadedModel| {
        let mut serving = model.serve(policy()).expect("a valid policy");
        serving
            .submit(request("abcdefghabcdefgh", 2), None, QosProfile::Batch)
            .map(|_| ())
    };
    assert!(
        matches!(
            short_steps(&mut model),
            Err(InferenceApiError::GenerationRejected { .. })
        ),
        "a step of 8 rows never holds this prompt"
    );
    let expected = alone(&mut model, request("abcdefghabcdefgh", 3)).tokens();
    let roomy = ServingPolicy {
        max_step_tokens: 32,
        ..policy()
    };
    let mut serving = model.serve(roomy).expect("a valid policy");
    let mut served = Served::default();
    let id = serving
        .submit(request("abcdefghabcdefgh", 3), None, QosProfile::Batch)
        .expect("submitted");
    served.step(&mut serving);
    assert_eq!(served.answers[&id].tokens(), expected[..1], "in one step");
    served.finish(&mut serving);
    assert_eq!(served.answers[&id].tokens(), expected);
}

/// Recurrent state and copied history would take in the padding of a last
/// chunk, so such a model runs its prompts whole.
#[test]
fn only_a_graph_with_its_whole_history_in_place_splits_prompts() {
    let mut model = loaded_model();
    assert!(model.splits_prompts(4).expect("the graph builds"));
    for (recurrent, history_input) in [(true, false), (false, true)] {
        let graphs = model.component_prefill_graphs(4).expect("it builds");
        let mut graphs = model.graph_cache.prepare(&model.runtime, graphs, 4);
        (graphs.recurrent, graphs.history_input) = (recurrent, history_input);
        model.graph_cache.insert(4, Arc::new(graphs));
        assert!(!model.splits_prompts(4).expect("the graph is kept"));
    }

    let (mut model, _, _) = copy_history_probe_model(false);
    let mut request = request("", 4);
    request.prompt = PromptInput::TokenIds(vec![1, 2, 3, 4, 5]);
    assert_served_like_the_loop(&mut model, &[(0, request.clone()), (1, request)]);
}

/// Cancelling a session gives what it has so far and leaves the others alone.
#[test]
fn a_cancelled_session_keeps_its_tokens_and_leaves_the_others() {
    let mut model = loaded_model();
    let other = alone(&mut model, request("hey you", 6));
    let whole = alone(&mut model, request("abcdefgh", 6)).tokens();
    let one_at_a_time = ServingPolicy {
        max_active_sessions: 2,
        ..policy()
    };
    let mut serving = model.serve(one_at_a_time).expect("a valid policy");
    let mut served = Served::default();
    let mut submit = |prompt: &str| {
        serving
            .submit(request(prompt, 6), None, QosProfile::Interactive)
            .expect("submitted")
    };
    let (cancelled, kept, waiting) = (submit("abcdefgh"), submit("hey you"), submit("hi"));
    while served
        .answers
        .get(&cancelled)
        .is_none_or(|answer| answer.tokens().len() < 2)
    {
        served.step(&mut serving);
    }
    let result = serving
        .cancel(cancelled)
        .expect("it was running")
        .expect("a cancelled session has a result");
    assert_eq!(result.output.finish_reason, FinishReason::Cancelled);
    assert_eq!(result.output.generated_token_ids, whole[..2]);
    assert!(result.session.is_some());
    // The third one has not begun: only two run at once.
    assert_eq!(
        serving.cancel(waiting),
        Some(Err(InferenceApiError::GenerationCancelled))
    );
    assert_eq!(serving.cancel(waiting), None, "it is over already");
    served.finish(&mut serving);
    assert_eq!(served.answers[&cancelled].ended, None, "no event after it");
    assert!(!served.answers.contains_key(&waiting));
    assert_eq!(
        served.answers[&kept].clone().comparable(),
        other.comparable()
    );
}

/// One session that fails, or that the Runtime refuses when it begins, ends
/// with its own error. The others go on.
#[test]
fn a_session_that_fails_leaves_the_others() {
    let mut model = loaded_model();
    let other = alone(&mut model, request("hey you", 4));
    let mut impossible = request("abcdefgh", 4);
    impossible.parameters.output_constraint = Some(OutputConstraint::regex("(?=a)b"));
    let refused = alone(&mut model, impossible.clone());
    let error = refused.ended.expect("it ended").expect_err("it is refused");
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    let kept = serving
        .submit(request("hey you", 4), None, QosProfile::Interactive)
        .expect("submitted");
    let failing = serving
        .submit(impossible, None, QosProfile::Interactive)
        .expect("submitted");
    served.finish(&mut serving);
    assert_eq!(served.answers[&failing].ended, Some(Err(error)));
    assert_eq!(served.answers[&failing].events, []);
    assert_eq!(
        served.answers[&kept].clone().comparable(),
        other.comparable()
    );
}

/// A scheduler that cannot go on ends every session: none is left waiting for
/// an answer that never comes.
#[test]
fn a_scheduler_that_cannot_go_on_ends_every_session() {
    let mut model = loaded_model();
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    let ids = ["hi", "hey you"].map(|prompt| {
        serving
            .submit(request(prompt, 4), None, QosProfile::Interactive)
            .expect("submitted")
    });
    // A step nobody completes: no other can be planned.
    serving.scheduler.plan_step().expect("planned");
    served.step(&mut serving);
    assert!(serving.is_idle());
    for id in ids {
        let ended = &served.answers[&id].ended;
        assert!(
            matches!(ended, Some(Err(InferenceApiError::GenerationFailed { reason }))
                if reason.contains("the serving loop stopped")),
            "{ended:?}"
        );
    }
}

/// What no served session carries is refused at once, by name, and so is a
/// request the policy can never admit.
#[test]
fn a_request_that_cannot_be_served_is_refused_at_once() {
    let mut model = loaded_model();
    let mut speculative = request("hi", 2);
    speculative.parameters.speculation = SpeculationSettings {
        enabled: true,
        ..SpeculationSettings::default()
    };
    // `generate` refuses the two together as well.
    speculative.parameters.kv_precisions = Some(KvPrecisions::default());
    let mut adapted = request("hi", 2);
    adapted.parameters = adapted.parameters.with_adapter_set(serving_adapter());
    let mut serving = model.serve(policy()).expect("a valid policy");
    for request in [speculative, adapted] {
        let refused = serving.submit(request, None, QosProfile::Interactive);
        assert!(
            matches!(refused, Err(InferenceApiError::Unsupported { .. })),
            "{refused:?}"
        );
    }
    let refused = serving.submit(request("hi", 5000), None, QosProfile::Interactive);
    assert!(
        matches!(refused, Err(InferenceApiError::GenerationRejected { .. })),
        "{refused:?}"
    );
    assert!(serving.is_idle());
    assert!(serving.step().is_empty());
}

/// An interactive session begins before batch sessions that arrived first.
#[test]
fn an_interactive_session_begins_before_waiting_batch_sessions() {
    let mut model = loaded_model();
    let one_at_a_time = ServingPolicy {
        max_active_sessions: 1,
        ..policy()
    };
    let mut serving = model.serve(one_at_a_time).expect("a valid policy");
    let mut served = Served::default();
    let mut submit = |profile| {
        serving
            .submit(request("hi", 2), None, profile)
            .expect("submitted")
    };
    let batch = submit(QosProfile::Batch);
    let interactive = submit(QosProfile::Interactive);
    served.finish(&mut serving);
    assert_eq!(served.order.first(), Some(&interactive));
    assert_eq!(served.order.last(), Some(&batch));
}

/// Its wall-clock budget runs from the submission of a session: one that waits
/// too long for its turn ends before its first token.
#[test]
fn a_budget_spent_waiting_ends_the_session_before_its_first_token() {
    let mut model = loaded_model();
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    let mut hurried = request("hi", 4);
    hurried.max_generation_millis = Some(0);
    let hurried = serving
        .submit(hurried, None, QosProfile::Interactive)
        .expect("submitted");
    served.finish(&mut serving);
    let result = served.answers[&hurried].result();
    assert_eq!(result.output.finish_reason, FinishReason::Cancelled);
    assert!(served.answers[&hurried].tokens().is_empty());
}

/// The allocations that `model`'s Memory Manager counts.
pub(super) fn live(model: &ProductionLoadedModel) -> usize {
    model
        .runtime
        .memory()
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count()
}

/// No session leaves anything behind: neither in the serving nor in the model,
/// also when the serving is dropped with sessions in it.
#[test]
fn sessions_leave_nothing_behind() {
    let mut model = loaded_model();
    let round = |model: &mut ProductionLoadedModel, finish: bool| {
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        for prompt in ["abcdefgh", "hey you", "hi"] {
            serving
                .submit(request(prompt, 4), None, QosProfile::Interactive)
                .expect("submitted");
        }
        if finish {
            served.finish(&mut serving);
            assert_eq!(serving.sessions_known(), 0);
        } else {
            served.step(&mut serving);
            served.step(&mut serving);
            assert!(!serving.is_idle());
        }
    };
    // The first rounds fill what the model keeps for the next requests.
    for _ in 0..2 {
        round(&mut model, true);
    }
    let kept = live(&model);
    for finish in [false, true, false] {
        round(&mut model, finish);
        assert_eq!(live(&model), kept, "finish: {finish}");
    }
}

/// A panic while sessions are in flight ends the serving, and gives their
/// stores on the Device back: the test that panics does not leave them there.
#[test]
fn a_panic_with_sessions_in_flight_gives_their_stores_back() {
    let (mut model, executor) = model_on_a_device();
    let any = TensorResourceId::new("any");
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        serving
            .submit(request("abcdefgh", 20), None, QosProfile::Interactive)
            .expect("submitted");
        while served.order.is_empty() {
            served.step(&mut serving);
        }
        assert!(executor.zeroed_held(&any) > 0, "a session holds stores");
        panic!("the test fails here");
    }));
    assert!(outcome.is_err());
    assert_eq!(executor.zeroed_held(&any), 0);
}

/// A session whose prefill finds no memory beside another waits for it to end,
/// then gets the loop's answer. A session that fits nowhere fails.
#[test]
fn a_session_without_memory_waits_for_another_to_end() {
    // A short prompt, whose history is most of what it takes.
    let roomy = || request("hi", 24);
    let load = |limit: Option<u64>| {
        let mut config = RuntimeConfig::default();
        config.memory.max_runtime_bytes = limit;
        production_config::with_production_runtime_config(config, loaded_model)
    };
    let runs_alone = |limit: u64| {
        let answer = alone(&mut load(Some(limit)), roomy());
        answer.ended.is_some_and(|ended| ended.is_ok())
    };
    let mut free = load(None);
    let expected = alone(&mut free, roomy()).comparable();
    let weights: u64 = {
        let model = load(None);
        let memory = model.runtime.memory();
        memory
            .allocations()
            .filter(|allocation| allocation.state == MemoryAllocationState::Active)
            .map(|allocation| allocation.request.size_bytes)
            .sum()
    };
    // The least memory in which one session runs.
    let (mut short, mut enough) = (weights, weights * 2);
    while !runs_alone(enough) {
        (short, enough) = (enough, enough * 2);
    }
    while enough - short > 64 {
        let middle = short + (enough - short) / 2;
        if runs_alone(middle) {
            enough = middle;
        } else {
            short = middle;
        }
    }

    let serve = |limit: u64| {
        let mut model = load(Some(limit));
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        let ids = [(); 2].map(|()| {
            serving
                .submit(roomy(), None, QosProfile::Interactive)
                .expect("submitted")
        });
        served.finish(&mut serving);
        (served, ids)
    };
    let (served, [first, second]) = serve(enough);
    for id in [first, second] {
        assert_eq!(served.answers[&id].clone().comparable(), expected);
    }
    // Unwrapped: `None` orders before `Some`, so a missing event must fail here.
    let begins = served
        .order
        .iter()
        .position(|id| *id == second)
        .expect("the second session begins");
    let ends = served
        .order
        .iter()
        .rposition(|id| *id == first)
        .expect("the first session ends");
    assert!(ends < begins, "one after the other: {:?}", served.order);

    // Well below what a session needs: what others leave in passing counts for
    // a few bytes.
    let (served, ids) = serve(short - 1024);
    for id in ids {
        assert!(
            matches!(
                served.answers[&id].ended,
                Some(Err(InferenceApiError::MemoryAdmissionFailed { .. }))
            ),
            "{:?}",
            served.answers[&id].ended
        );
    }

    // Nor does a session that fails leave anything behind.
    let mut model = load(Some(short));
    let left = [(); 3].map(|()| {
        assert!(matches!(
            alone(&mut model, roomy()).ended,
            Some(Err(InferenceApiError::MemoryAdmissionFailed { .. }))
        ));
        live(&model)
    });
    assert_eq!(left[1], left[2]);
}

/// A model on a Provider that zeroes KV stores on its Device.
pub(super) fn model_on_a_device() -> (ProductionLoadedModel, Arc<ReplayingExecutor>) {
    let executor = Arc::new(ReplayingExecutor::new());
    (model_on_the_device_of(&executor), executor)
}

fn model_on_the_device_of(executor: &Arc<ReplayingExecutor>) -> ProductionLoadedModel {
    executor.zero_on_provider.store(true, Ordering::SeqCst);
    let provider = ReplayingProvider {
        inner: ReferenceCpuProvider::new(),
        executor: executor.clone(),
    };
    loaded_model_on(production_shaped_canonical_fixture(), Arc::new(provider))
}

/// [`policy`], with room for a whole prompt in one chunk.
pub(super) fn whole_prompts() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 64,
        max_prefill_chunk_tokens: 32,
        ..policy()
    }
}

/// The Memory Manager counts what the Runtime asks for; only the Device knows
/// what it holds. When it refuses the stores of a session beside another, the
/// session waits, whichever store it was refused.
#[test]
fn a_session_that_a_full_device_refuses_waits_for_another_to_end() {
    let requests = || [request("hi", 20), request("hi there", 8)];
    let (mut model, executor) = model_on_a_device();
    let expected = requests().map(|request| alone(&mut model, request).comparable());
    let any = TensorResourceId::new("any");
    let stores = executor.zeroed_held(&any);
    assert_eq!(stores, 2, "a key and a value store for the only layer");

    for room in stores..2 * stores {
        // A prompt read in chunks has stores of its own, which end with it. A
        // whole one takes the pool's, which keeps them.
        for (policy, left) in [(policy(), 0), (whole_prompts(), stores)] {
            let (mut model, executor) = model_on_a_device();
            executor.room_for_stores.store(room, Ordering::SeqCst);
            let mut serving = model.serve(policy).expect("a valid policy");
            let mut served = Served::default();
            let ids = requests().map(|request| {
                serving
                    .submit(request, None, QosProfile::Interactive)
                    .expect("submitted")
            });
            served.finish(&mut serving);
            for (id, expected) in ids.iter().zip(&expected) {
                let answer = served.answers[id].clone().comparable();
                assert_eq!(&answer, expected, "room for {room} stores");
            }
            let begins = served
                .order
                .iter()
                .position(|id| *id == ids[1])
                .expect("the second session begins");
            let ends = served
                .order
                .iter()
                .rposition(|id| *id == ids[0])
                .expect("the first session ends");
            assert!(ends < begins, "one after the other: {:?}", served.order);
            assert_eq!(executor.zeroed_held(&any), left);
        }
    }

    // Alone, there is nothing to wait for.
    for policy in [policy(), whole_prompts()] {
        let (mut model, executor) = model_on_a_device();
        executor.room_for_stores.store(stores - 1, Ordering::SeqCst);
        let mut serving = model.serve(policy).expect("a valid policy");
        let mut served = Served::default();
        let id = serving
            .submit(request("hi there", 8), None, QosProfile::Interactive)
            .expect("submitted");
        served.finish(&mut serving);
        assert!(matches!(
            served.answers[&id].ended,
            Some(Err(InferenceApiError::MemoryAdmissionFailed { .. }))
        ));
    }
}

/// So does a session whose prefill fills the Device from within a Kernel, in
/// whichever of its chunks, and however the Provider says it. With no other
/// session, what the pool keeps for later requests is given back first, and
/// that is enough here.
#[test]
fn a_prefill_that_fills_the_device_from_within_a_kernel_begins_again() {
    const FAR: u64 = 100_000;
    let (mut model, _) = model_on_a_device();
    let expected = alone(&mut model, request("hi there", 8)).comparable();
    // Serves the second session with the Device full at its `at`th Kernel.
    // Returns how many Kernels its first chunk and its whole prefill ran.
    let serve = |at: u64, beside_another: bool, says: &KernelFailure| {
        let (mut model, executor) = model_on_a_device();
        *executor.device_says.lock().unwrap() = says.clone();
        if !beside_another {
            let _ = alone(&mut model, request("hi", 2));
        }
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        if beside_another {
            let first = serving
                .submit(request("hi", 20), None, QosProfile::Interactive)
                .expect("submitted");
            while !served.order.contains(&first) {
                served.step(&mut serving);
            }
        }
        let second = serving
            .submit(request("hi there", 8), None, QosProfile::Interactive)
            .expect("submitted");
        executor.fill_device_in.store(at, Ordering::SeqCst);
        let ran = || at - executor.fill_device_in.load(Ordering::SeqCst);
        served.step(&mut serving);
        let first_chunk = ran();
        while !served.order.contains(&second) {
            served.step(&mut serving);
        }
        let prefill = ran();
        served.finish(&mut serving);
        for (id, answer) in &served.answers {
            assert!(
                matches!(answer.ended, Some(Ok(_))),
                "{id} of Kernel {at}: {:?}",
                answer.ended
            );
        }
        assert_eq!(served.answers[&second].clone().comparable(), expected);
        (first_chunk, prefill)
    };
    let ways = [
        KernelFailure::full_device(),
        KernelFailure::NoResult(ProviderExecutionErrorCode::OutOfMemory),
        KernelFailure::NoResult(ProviderExecutionErrorCode::ResourceExhausted),
    ];
    let (first_chunk, prefill) = serve(FAR, false, &ways[0]);
    assert!(0 < first_chunk && first_chunk < prefill, "several chunks");
    // Beside another, only the first chunk is known to run before its steps.
    for (beside_another, kernels) in [(true, first_chunk), (false, prefill)] {
        for says in &ways {
            for at in 1..=kernels {
                assert_eq!(serve(at, beside_another, says).1, at);
            }
        }
    }
}

/// Alone, a request that the Device has no room for ends with that error once
/// the pool gave back what it keeps: served or not, whole or in chunks, it
/// waits for nobody.
#[test]
fn a_lone_request_ends_on_a_device_that_stays_full() {
    let refused = |answer: &Answer| {
        assert!(
            matches!(
                answer.ended,
                Some(Err(InferenceApiError::MemoryAdmissionFailed { .. }))
            ),
            "{:?}",
            answer.ended
        );
    };
    let (mut model, _) = model_on_a_device();
    let expected = alone(&mut model, request("hi there", 8)).comparable();
    for (served_under, at) in [
        (None, 1),
        (Some(whole_prompts()), 1),
        (Some(policy()), 1),
        // In a later chunk.
        (Some(policy()), 8),
    ] {
        for pool_keeps_stores in [false, true] {
            let (mut model, executor) = model_on_a_device();
            if pool_keeps_stores {
                let _ = alone(&mut model, request("hi", 2));
            }
            executor.device_stays_full.store(true, Ordering::SeqCst);
            executor.fill_device_in.store(at, Ordering::SeqCst);
            match served_under {
                None => refused(&alone(&mut model, request("hi there", 8))),
                Some(policy) => {
                    let mut serving = model.serve(policy).expect("a valid policy");
                    let mut served = Served::default();
                    let id = serving
                        .submit(request("hi there", 8), None, QosProfile::Interactive)
                        .expect("submitted");
                    served.finish(&mut serving);
                    refused(&served.answers[&id]);
                    assert_eq!(served.answers[&id].events, [], "no token came");
                }
            }
            assert_eq!(executor.fill_device_in.load(Ordering::SeqCst), 1);
            // The model goes on once the Device has room.
            executor.fill_device_in.store(0, Ordering::SeqCst);
            let next = alone(&mut model, request("hi there", 8)).comparable();
            assert_eq!(next, expected);
        }
    }
}

/// Only a lack of memory ends when another session does: any other failure of
/// a prefill ends its session at once.
#[test]
fn a_prefill_that_fails_for_another_reason_does_not_wait() {
    for failure in [
        KernelFailure::Result(KernelError::KernelExecutionFailed {
            reason: "a test asked for it".into(),
        }),
        KernelFailure::NoResult(ProviderExecutionErrorCode::MemoryPlanRejected),
        KernelFailure::NoResult(ProviderExecutionErrorCode::ExecutionFailed),
    ] {
        let (mut model, executor) = model_on_a_device();
        *executor.device_says.lock().unwrap() = failure.clone();
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        let [first, second] = ["hi", "hi there"].map(|prompt| {
            let id = serving
                .submit(request(prompt, 20), None, QosProfile::Interactive)
                .expect("submitted");
            if prompt == "hi" {
                while !served.order.contains(&id) {
                    served.step(&mut serving);
                }
            }
            id
        });
        executor.fill_device_in.store(1, Ordering::SeqCst);
        served.step(&mut serving);
        assert!(
            matches!(
                served.answers[&second].ended,
                Some(Err(InferenceApiError::ProviderUnavailable { .. }))
            ),
            "{failure:?}: {:?}",
            served.answers[&second].ended
        );
        served.finish(&mut serving);
        assert!(matches!(served.answers[&first].ended, Some(Ok(_))));
    }
}

/// A session that already decodes does not begin again: a Device that fills up
/// in one of its steps ends it, and no other. In a pass of several sessions it
/// ends none, as each then runs the step alone.
#[test]
fn a_decode_step_that_fills_the_device_ends_its_session_only() {
    for in_one_pass in [false, true] {
        let executor = Arc::new(ReplayingExecutor::new());
        (executor.one_session_a_step).store(!in_one_pass, Ordering::Relaxed);
        let mut model = model_on_the_device_of(&executor);
        // Each step runs its Kernels one by one.
        model.set_step_replay(false);
        let expected =
            ["hi", "hi there"].map(|prompt| alone(&mut model, request(prompt, 12)).comparable());
        let mut serving = model.serve(policy()).expect("a valid policy");
        let mut served = Served::default();
        let [first, second] = ["hi", "hi there"].map(|prompt| {
            serving
                .submit(request(prompt, 12), None, QosProfile::Interactive)
                .expect("submitted")
        });
        while [first, second].iter().any(|id| !served.order.contains(id)) {
            served.step(&mut serving);
        }
        executor.fill_device_in.store(1, Ordering::SeqCst);
        served.finish(&mut serving);
        assert_eq!(executor.fill_device_in.load(Ordering::SeqCst), 0);
        if in_one_pass {
            assert_eq!(served.answers[&first].clone().comparable(), expected[0]);
        } else {
            assert!(
                matches!(
                    served.answers[&first].ended,
                    Some(Err(InferenceApiError::MemoryAdmissionFailed { .. }))
                ),
                "{:?}",
                served.answers[&first].ended
            );
        }
        assert_eq!(served.answers[&second].clone().comparable(), expected[1]);
    }
}

/// Sessions with KV stores of their own, as those whose prompt is read in
/// chunks have, keep their recorded steps while others run: each is recorded
/// once, then replayed. They also leave nothing behind.
#[test]
fn sessions_with_stores_of_their_own_keep_their_recorded_steps() {
    let executor = Arc::new(ReplayingExecutor::new());
    executor.follow_storage.store(true, Ordering::Relaxed);
    executor.one_session_a_step.store(true, Ordering::Relaxed);
    let mut model = loaded_model_on(
        production_shaped_canonical_fixture(),
        Arc::new(ReplayingProvider {
            inner: ReferenceCpuProvider::new(),
            executor: executor.clone(),
        }),
    );
    let requests = [
        (0, request("abcdefgh", 8)),
        (1, request("hey you", 8)),
        (1, request("abcdefghabcdefgh", 8)),
    ];
    assert_served_like_the_loop(&mut model, &requests);
    let kept = live(&model);

    let (recorded_before, replayed_before, left_before) = executor.counts();
    let mut serving = model.serve(policy()).expect("a valid policy");
    let mut served = Served::default();
    for (_, request) in &requests {
        serving
            .submit(request.clone(), None, QosProfile::Interactive)
            .expect("submitted");
    }
    let decodes = |served: &Served| {
        let answers = served.answers.values();
        answers.filter(|answer| answer.tokens().len() > 2).count() == requests.len()
    };
    while !decodes(&served) {
        served.step(&mut serving);
    }
    // No prefill's outputs either, once every session decodes.
    let shared = TensorResourceId::new("edge.logits");
    assert_eq!(executor.inner.resident_shape(&shared), None);
    served.finish(&mut serving);
    drop(serving);
    let (recorded, replayed, left) = executor.counts();
    let decoded = |answer: &Answer| answer.result().output.generated_token_ids.len() as u64 - 1;
    let steps: Vec<u64> = served.answers.values().map(decoded).collect();
    assert!(steps.iter().all(|steps| *steps > 3), "{steps:?}");
    // Of the decode steps of each: one per node, one recorded, the rest
    // replayed.
    let expected: u64 = steps.iter().map(|steps| steps - 2).sum();
    assert_eq!(replayed - replayed_before, expected);
    assert_eq!(recorded - recorded_before, requests.len() as u64);
    assert_eq!(left, left_before, "recordings left");
    assert_eq!(live(&model), kept);
}

/// The sessions that decode at the same time do it in one pass, and get the
/// loop's answers: greedy and seeded, short and long, one leaving while the
/// others go on.
#[test]
fn sessions_that_decode_together_share_their_passes() {
    let mut model = together_tests::deep_model();
    let requests = [
        request("abcdefgh", 9),
        seeded("hey you", 9, 7),
        request("hi", 4),
    ];
    let expected: Vec<Answer> = requests
        .iter()
        .map(|request| alone(&mut model, request.clone()).comparable())
        .collect();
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
    for (id, expected) in ids.iter().zip(&expected) {
        assert_eq!(&served.answers[id].clone().comparable(), expected);
    }
    // The first token of each comes from its prompt.
    let decoded: usize = served
        .answers
        .values()
        .map(|answer| answer.tokens().len() - 1)
        .sum();
    let passes = serving.executor.shared_passes as usize;
    assert!(
        (7..decoded / 2 + 2).contains(&passes),
        "{passes} passes for {decoded} tokens"
    );
}

/// More sessions than a pass takes run several of them, the sessions with the
/// largest stores in the first: its recording serves the next one too. In
/// their order of arrival, neither pass here would have stores that fit the
/// other's recording, and each would be captured at every step.
#[test]
fn two_full_passes_replay_one_recording() {
    let (mut model, executor) = model_on_a_device();
    executor.follow_storage.store(true, Ordering::Relaxed);
    let most = model.sessions_per_pass().expect("the model shares passes");
    let requests: Vec<_> = (0..2 * most)
        .map(|index| match index {
            0 => request("abcdefgh", 20),
            _ if index < most => request("abcdefgh", 6),
            _ => request("abcdefgh", 12),
        })
        .collect();
    let policy = ServingPolicy {
        max_step_tokens: 8 * most,
        max_active_sessions: 2 * most,
        kv_capacity_tokens: 32 * 2 * most,
        ..policy()
    };
    let mut serving = model.serve(policy).expect("a valid policy");
    for request in &requests {
        serving
            .submit(request.clone(), None, QosProfile::Interactive)
            .expect("submitted");
    }
    let mut served = Served::default();
    while serving.executor.shared_passes == 0 {
        served.step(&mut serving);
    }
    let (captured, replayed, _) = executor.counts();
    for _ in 0..3 {
        served.step(&mut serving);
    }
    assert!(served.answers.values().all(|answer| answer.ended.is_none()));
    assert_eq!(serving.executor.shared_passes, 8);
    // The first step ran one pass per node and captured the other, whose
    // stores are the smaller ones; the first pass is captured in turn.
    let after = executor.counts();
    assert_eq!((after.0 - captured, after.1 - replayed), (1, 5));
    served.finish(&mut serving);
}

/// A session alone, or a model that cannot share a pass, decodes as before.
#[test]
fn a_session_alone_shares_no_pass() {
    let mut model = loaded_model();
    let expected = alone(&mut model, request("abcdefgh", 5)).comparable();
    for exports in [true, false] {
        model.graph_cache.set_extend_graph_export(exports);
        let count = if exports { 1 } else { 2 };
        let mut serving = model.serve(policy()).expect("a valid policy");
        let ids: Vec<_> = (0..count)
            .map(|_| {
                serving
                    .submit(request("abcdefgh", 5), None, QosProfile::Interactive)
                    .expect("submitted")
            })
            .collect();
        let mut served = Served::default();
        served.finish(&mut serving);
        for id in ids {
            assert_eq!(served.answers[&id].clone().comparable(), expected);
        }
        assert_eq!(serving.executor.shared_passes, 0, "{count} sessions");
    }
}

/// A pass that fails costs no session its answer: each decodes alone, for a
/// while, before another pass is tried.
#[test]
fn a_failed_pass_costs_no_answer() {
    let mut model = together_tests::deep_model();
    let expected = alone(&mut model, request("abcdefgh", 6)).comparable();
    together_tests::break_shared_graph(&mut model, 2);
    let mut serving = model.serve(policy()).expect("a valid policy");
    let ids = [(); 2].map(|()| {
        serving
            .submit(request("abcdefgh", 6), None, QosProfile::Interactive)
            .expect("submitted")
    });
    let mut served = Served::default();
    served.finish(&mut serving);
    for id in ids {
        assert_eq!(served.answers[&id].clone().comparable(), expected);
    }
    assert_eq!(serving.executor.shared_passes, 0);
    let left = serving.executor.lone_steps;
    assert!(
        (50..super::super::serving::LONE_STEPS_AFTER_A_FAILED_PASS).contains(&left),
        "tried once: {left} lone steps left"
    );
}

/// The stores of as many sessions as a pass takes are kept for those that come
/// later, and so is each recording that names them: of the passes, and of the
/// prompts, whose captures leave one another's inputs alone.
#[test]
fn what_a_full_pass_recorded_outlives_its_sessions() {
    let (mut model, executor) = model_on_a_device();
    executor.follow_storage.store(true, Ordering::Relaxed);
    let most = model.sessions_per_pass().expect("the model shares passes");
    let policy = ServingPolicy {
        max_step_tokens: 32 * most,
        max_active_sessions: most,
        kv_capacity_tokens: 32 * most,
        ..whole_prompts()
    };
    let mut captured = Vec::new();
    for _ in 0..4 {
        let mut serving = model.serve(policy.clone()).expect("a valid policy");
        for _ in 0..most {
            (serving.submit(request("abcdefgh", 8), None, QosProfile::Interactive))
                .expect("submitted");
        }
        Served::default().finish(&mut serving);
        assert_eq!(serving.executor.shared_passes, 7);
        drop(serving);
        captured.push(executor.counts().0);
    }
    // The pass at once; the prompt of each store at its second session.
    let all = 1 + most as u64;
    assert_eq!(captured, [1, all, all, all]);

    // What names a set goes with it, the inputs of its recordings too.
    let of_a_set = |model: &ProductionLoadedModel| {
        let owner = |held: &MemoryAllocation| match &held.request.owner {
            MemoryAllocationOwner::Session(owner) if owner.starts_with("decode") => {
                Some(owner.clone())
            }
            _ => None,
        };
        (model.runtime.memory().allocations())
            .filter(|held| held.state == MemoryAllocationState::Active)
            .filter_map(owner)
            .collect::<BTreeSet<_>>()
    };
    drop(alone(&mut model, request("abcdefgh", 8)));
    assert_eq!(of_a_set(&model).len(), most + 1, "{:?}", of_a_set(&model));
    assert!(model.release_free_kv_sets());
    assert_eq!(of_a_set(&model), BTreeSet::new());
}
