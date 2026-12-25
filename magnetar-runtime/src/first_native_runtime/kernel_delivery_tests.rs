//! A delivered kernel against the first-native dispatch path, with the
//! scripted Provider of `kernel_delivery::tests`: nothing here runs CUDA.

use super::tests::new_kv_lifecycle_engine;
use super::*;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{
    Delivery, ScriptedProvider, config, delivery, delivery_for, pinning,
};

/// [`FirstNativeChatSession::open`] over a Runtime with `configuration`.
fn open(configuration: RuntimeConfig) -> (FirstNativeChatSession, ScriptedProvider) {
    let provider = ScriptedProvider::new();
    let handle = provider.sharing();
    if !configuration.kernel_pins.is_empty() {
        provider.run_prepared_as_matmul();
    }
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .config(configuration)
        .model_execution_engine(Arc::new(E2eRuntimeModelExecutionEngine {
            fixture: fixture.clone(),
            kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            pending_kv_states: Arc::new(Mutex::new(BTreeMap::new())),
            model_bound_instance: Arc::new(Mutex::new(None)),
            component_digest: None,
            forced_token: None,
            graph_cache: None,
            copy_based_kv: false,
            step_replay: StepReplay::default(),
            kv_pool: KvStorePool::default(),
        }))
        .trust_store(
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        )
        .build()
        .expect("runtime builds");
    register_prepared_kernels_for_provider(&mut runtime, &handle).expect("built-ins prepare");
    let (instance, _memory) =
        load_fixture_instance(&fixture, &mut runtime).expect("instance loads");
    let session = create_inference_session(
        &mut runtime,
        SessionCreationRequest {
            model: GenerationModelReference::ModelInstance(instance.clone()),
            tokenizer: generation_tokenizer_reference(&fixture),
            generation_defaults: GenerationParameters::greedy(),
            policy: SessionPolicy::default(),
            memory: SessionMemoryBudget::default(),
            allowed_capabilities: BTreeSet::new(),
            correlation_id: None,
            created_at_millis: 0,
        },
    )
    .expect("session opens");
    let chat = FirstNativeChatSession {
        fixture,
        runtime,
        instance,
        session,
        next_request: 0,
    };
    (chat, handle)
}

/// The decoded text, and the pinned kernel of each node that ran one.
fn turn(chat: &mut FirstNativeChatSession) -> (String, Vec<String>) {
    let generation = chat.turn("hello", 4).expect("turn runs");
    let pinned = generation
        .observer
        .observations()
        .iter()
        .filter_map(|observation| {
            format!("{observation:?}")
                .split_once("pinned-kernel=")
                .map(|(_, rest)| rest.split('"').next().unwrap_or_default().to_owned())
        })
        .collect();
    (generation.text, pinned)
}

fn deliver(chat: &mut FirstNativeChatSession, delivery: &Delivery) -> DeliveredKernel {
    chat.runtime
        .deliver_kernel(&delivery.request(), &mut || 0)
        .expect("delivered")
}

#[test]
fn only_a_pin_changes_what_dispatches() {
    // The model's square projections of a decode step.
    let delivery = delivery_for("dispatch", 1, 4, 4);

    let (mut unpinned, _) = open(config());
    let (text, pinned) = turn(&mut unpinned);
    assert!(pinned.is_empty());
    deliver(&mut unpinned, &delivery);
    let (after, pinned) = turn(&mut unpinned);
    assert!(pinned.is_empty(), "{pinned:?}");
    assert_eq!(after, text);

    let (mut chat, script) = open(pinning(&delivery));
    let kernel = deliver(&mut chat, &delivery).kernel;
    let (after, pinned) = turn(&mut chat);
    assert!(!pinned.is_empty());
    assert!(pinned.iter().all(|name| *name == kernel.name));
    assert_eq!(after, text);

    // Revoked, it is no longer selected: the built-in serves.
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    assert_eq!(chat.runtime.revoke_delivered_kernels(&revoked).len(), 1);
    let (after, pinned) = turn(&mut chat);
    assert!(pinned.is_empty(), "{pinned:?}");
    assert_eq!(after, text);
    assert_eq!(script.script.released.lock().unwrap().len(), 1);
}

/// A pinned kernel serves the nodes with its own shapes. The built-in serves
/// the others: nothing is dispatched to a kernel that would refuse it.
#[test]
fn a_pinned_kernel_serves_only_its_own_shapes() {
    let (mut built_in, _) = open(config());
    let (text, _) = turn(&mut built_in);
    // The gate and up projections of the prompt's 5 rows, then no node.
    for (rows, served) in [(5, 2), (3, 0)] {
        let delivery = delivery_for("shapes", rows, 4, 8);
        let (mut chat, _) = open(pinning(&delivery));
        deliver(&mut chat, &delivery);
        let (after, pinned) = turn(&mut chat);
        assert_eq!(pinned.len(), served, "{rows} rows: {pinned:?}");
        assert_eq!(after, text);
    }
}

#[test]
fn a_turn_decodes_while_a_preparation_is_blocked() {
    let delivery = delivery("concurrent");
    let (mut chat, provider) = open(config());
    let (text, _) = turn(&mut chat);

    let (started, starting) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    *provider.script.gate.lock().unwrap() = Some((started, gate));
    let ticket = chat
        .runtime
        .begin_kernel_delivery(&delivery.request(), &mut || 0)
        .expect("admitted");
    let preparing = std::thread::spawn(move || ticket.prepare());
    // The timeouts only turn a hang into a failure.
    starting
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("preparation started");

    let (during, _) = turn(&mut chat);
    assert_eq!(during, text);
    assert!(!preparing.is_finished(), "the turn ran during preparation");

    release.send(()).expect("preparation is waiting");
    let prepared = preparing.join().expect("no panic").expect("prepared");
    chat.runtime
        .complete_kernel_delivery(prepared, &delivery.trust)
        .expect("registered");
}

/// A pin and a revocation reach a request already decoding: its plan is
/// selected again at its next step.
#[test]
fn a_running_request_follows_a_pin_and_a_revocation() {
    let delivery = delivery_for("running", 1, 4, 4);
    let provider = ScriptedProvider::new();
    let script = provider.sharing();
    provider.run_prepared_as_matmul();
    let fixture = e2e_fixture().expect("fixture builds");
    let engine = Arc::new(new_kv_lifecycle_engine(&fixture));
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .config(pinning(&delivery))
        .model_execution_engine(engine.clone())
        .trust_store(
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        )
        .build()
        .expect("runtime builds");
    register_prepared_kernels_for_provider(&mut runtime, &script).expect("built-ins prepare");
    let (instance, _memory) =
        load_fixture_instance(&fixture, &mut runtime).expect("instance loads");
    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::TokenIds(vec![1, 2])),
        None,
    )
    .expect("tokenizes");
    let request = prepare_generation(
        &runtime,
        build_generation_request(
            GenerationRequestId::new("running").expect("id"),
            None,
            GenerationModelReference::ModelInstance(instance.clone()),
            generation_tokenizer_reference(&fixture),
            tokenized,
            8,
            GenerationParameters::greedy(),
            StopConditions::default(),
            StreamingMode::Disabled,
        ),
    )
    .expect("request");
    let mut plans = first_native_plans_for_prompt(
        &runtime,
        &fixture,
        &instance,
        request.input_token_ids.len() as u64,
    )
    .expect("plans");
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .expect("prefill");
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .expect("commit");
    let mut generated = vec![1];
    let mut decode = |runtime: &mut Runtime| {
        let step = engine
            .execute_generation_step(runtime, &request, &generated, Some(&mut plans.decode))
            .expect("decode");
        engine
            .commit_generation_step(runtime, &request, &generated, 2, &step)
            .expect("commit");
        generated.push(2);
        step.node_events
            .iter()
            .filter_map(|event| event.pinned_kernel.clone())
            .collect::<Vec<_>>()
    };

    assert_eq!(decode(&mut runtime), Vec::<String>::new());
    let kernel = runtime
        .deliver_kernel(&delivery.request(), &mut || 0)
        .expect("delivered")
        .kernel;
    let pinned = decode(&mut runtime);
    assert!(!pinned.is_empty());
    assert!(pinned.iter().all(|name| *name == kernel.name));

    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    assert_eq!(runtime.revoke_delivered_kernels(&revoked).len(), 1);
    assert_eq!(decode(&mut runtime), Vec::<String>::new());
    assert_eq!(script.script.released.lock().unwrap().len(), 1);
}
