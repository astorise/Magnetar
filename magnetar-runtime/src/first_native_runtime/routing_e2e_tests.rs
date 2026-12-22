//! Local Reference CPU end-to-end test for OpenSpec
//! `serve-continuous-batches-with-qos` task 4.1 (E05, local cost aware
//! request routing): route one request across the Model Instances of a
//! single shared Runtime through `Runtime::route_generation_instance` with
//! caller-injected FLOP/TTFT figures, then generate on the chosen instance
//! and compare against the reference greedy tokens.
//!
//! Scope honesty, recorded here and in the change's tasks.md:
//! - the injected FLOP quota and TTFT figures are test fixtures supplied
//!   through `InstanceSignalOverrides`, not measured telemetry;
//! - TTFT is counted in plan steps, not wall-clock time;
//! - the test drives the opt-in routing entry directly. The default
//!   generation path does not call it and no production caller supplies
//!   real figures, so task 4.1 stays unticked.

use super::*;
use crate::instance_routing::{
    InstanceRouteRequest, InstanceSignalOverride, InstanceSignalOverrides,
};
use crate::serving_routing::RouteRequest;

/// KV page pool of 64 pages at the default page size, filled only through
/// real caches, so one held page is visible pressure (1 percent).
const PAGE_COUNT: u32 = 64;

const PROMPT: &str = "abcdefgh";
const MAX_NEW: usize = 4;

/// Generates the test prompt's greedy tokens on `instance` of the shared
/// `runtime`, through the same session / request / plan-bound loop the
/// first-native success path uses (`run_success_path_with_prompt`).
/// Returns the tokens and the session id; the caller decides when to close
/// the session, because a session left open keeps its committed KV live in
/// the shared pool for the router to read.
fn generate_on(
    fixture: &E2eFixture,
    runtime: &mut Runtime,
    instance: &ModelInstanceId,
    request_name: &str,
) -> Result<(Vec<TokenId>, InferenceSessionId), String> {
    let session = create_inference_session(
        runtime,
        SessionCreationRequest {
            model: GenerationModelReference::ModelInstance(instance.clone()),
            tokenizer: generation_tokenizer_reference(fixture),
            generation_defaults: GenerationParameters::greedy(),
            policy: SessionPolicy::default(),
            memory: SessionMemoryBudget::default(),
            allowed_capabilities: BTreeSet::new(),
            correlation_id: None,
            created_at_millis: 0,
        },
    )
    .map_err(|error| format!("session creation: {error}"))?;
    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::PlainText(PROMPT.into())),
        None,
    )
    .map_err(|error| format!("tokenization: {error}"))?;
    let request = build_generation_request(
        GenerationRequestId::new(request_name).map_err(|error| format!("request id: {error}"))?,
        Some(session.clone()),
        GenerationModelReference::ModelInstance(instance.clone()),
        generation_tokenizer_reference(fixture),
        tokenized,
        MAX_NEW,
        GenerationParameters::greedy(),
        StopConditions {
            eos: EosPolicy {
                eos_token_ids: vec![E2E_FIXTURE_EOS_TOKEN],
                ..EosPolicy::default()
            },
            ..StopConditions::default()
        },
        StreamingMode::TokenIds,
    );
    let request =
        prepare_generation(runtime, request).map_err(|error| format!("prepare: {error}"))?;
    let mut observer = InferenceApiObserver::new();
    let result = run_first_native_generation_loop_with_plans(
        runtime,
        fixture,
        instance,
        &request,
        SamplingPolicy::default(),
        CacheUsageSummary::default(),
        |_generated_so_far| false,
        &mut observer,
    )
    .map_err(|error| format!("generation: {error}"))?;
    Ok((result.output.generated_token_ids, session))
}

/// One shared Runtime holds two instances of the fixture. A real generation
/// on `first`, with its session left open, commits real KV pages to the
/// shared pool, so the router reads real occupied-KV and pressure state.
/// The FLOP quota and TTFT figures are injected by the caller. The router
/// must choose the cheaper instance (`second`), and a generation driven on
/// that chosen instance must produce the reference greedy tokens.
#[test]
fn routed_request_generates_on_the_chosen_instance() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    // Replaced before any cache exists, as the helper requires.
    runtime.replace_kv_page_pool_for_tests(PAGE_COUNT);
    let (first, _) = load_fixture_instance(&fixture, &mut runtime).expect("first instance loads");
    let (second, _) = load_fixture_instance(&fixture, &mut runtime).expect("second instance loads");
    assert_ne!(first, second, "two distinct Model Instance ids");
    require_ready_first_native_instance(&runtime, &first).expect("first ready");
    require_ready_first_native_instance(&runtime, &second).expect("second ready");

    // Reference greedy tokens, generated on `first`. The session stays open
    // through the routing call so its committed KV keeps holding a real
    // page of the shared pool.
    let (reference, first_session) =
        generate_on(&fixture, &mut runtime, &first, "routing-e2e-reference")
            .expect("reference generation on the first instance");
    assert!(
        !reference.is_empty(),
        "the reference generation produced tokens"
    );

    // Caller-injected figures: the Runtime holds no FLOP quota and no TTFT
    // estimate, so the caller supplies them per instance. These are test
    // fixtures, not measured telemetry; TTFT is in plan steps.
    let signals: InstanceSignalOverrides = [&first, &second]
        .into_iter()
        .map(|id| {
            (
                id.clone(),
                InstanceSignalOverride {
                    flop_quota_remaining: Some(1_000_000),
                    estimated_ttft_steps: Some(2),
                },
            )
        })
        .collect();

    let request = InstanceRouteRequest {
        model: fixture.manifest.id.clone(),
        adapter_set: None,
        context_tokens: 16,
        flop_cost: 100,
        memory_bytes: 0,
        route: RouteRequest {
            ttft_objective_steps: Some(5),
            ..RouteRequest::default()
        },
    };

    let decision = runtime
        .route_generation_instance(&request, &signals)
        .expect("the route succeeds");

    // The choice and the considered costs: `first` holds 1 of the pool's 64
    // pages (pressure 1 percent, cost 100 * 101 / 100 = 101); `second`
    // holds none (cost 100). Both satisfy the injected FLOP quota and the
    // TTFT objective (2 <= 5 steps), so neither is excluded.
    assert_eq!(
        decision.instance, second,
        "the router chooses the unpressured instance"
    );
    assert!(
        decision.excluded.is_empty(),
        "no instance is excluded: {decision:?}"
    );
    let cost_of = |id: &ModelInstanceId| {
        decision
            .considered
            .iter()
            .find(|candidate| candidate.instance == id.as_str())
            .and_then(|candidate| candidate.cost)
    };
    assert_eq!(cost_of(&first), Some(101), "pressured cost: {decision:?}");
    assert_eq!(
        cost_of(&second),
        Some(100),
        "unpressured cost: {decision:?}"
    );

    // Generate on the chosen instance and compare against the reference
    // greedy tokens.
    let (chosen, chosen_session) = generate_on(
        &fixture,
        &mut runtime,
        &decision.instance,
        "routing-e2e-chosen",
    )
    .expect("generation on the routed instance");
    assert_eq!(
        chosen, reference,
        "the routed instance produces the reference greedy tokens"
    );

    close_inference_session(&mut runtime, &chosen_session).expect("chosen session closes");
    close_inference_session(&mut runtime, &first_session).expect("reference session closes");
}
