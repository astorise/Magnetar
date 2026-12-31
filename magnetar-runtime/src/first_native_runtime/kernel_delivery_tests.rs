//! A delivered kernel against the first-native dispatch path, with the
//! scripted Provider of `kernel_delivery::tests`: nothing here runs CUDA.

use super::tests::{
    ReplayingExecutor, new_copy_based_kv_lifecycle_engine, new_kv_lifecycle_engine,
};
use super::*;
use crate::device::Device;
use crate::inference_api::RuntimeModelExecutionEngine;
use crate::kernel_artifact::PreparedKernelId;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{
    Delivery, ScriptedProvider, config, delivery, delivery_for, pinning,
};
use crate::kernel_preparation::{
    KernelPreparationCapability, KernelPreparationError, KernelPreparationRequest,
    PreparedKernelHandle, ProviderKernelPreparationApi,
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
    // Pinned and not delivered: the pin is listed as refused, the built-in serves.
    let (after, pinned) = turn(&mut chat);
    assert!(pinned.is_empty(), "{pinned:?}");
    assert_eq!(after, text);
    assert_eq!(chat.runtime.kernel_pin_refusals().count(), 1);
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

/// Pins `to` in place of `from`.
pub(super) fn repin(runtime: &mut Runtime, from: &DeliveredKernel, to: &DeliveredKernel) {
    let previous = runtime
        .swap_kernel_pin(&to.operator, Some(to.record.identity()), "test")
        .expect("swaps");
    assert_eq!(previous.as_ref(), Some(from.record.identity()));
}

/// A revocation of a kernel nothing runs: every running request selects its
/// kernels again.
pub(super) fn revoke_another(runtime: &mut Runtime, delivered: &DeliveredKernel) {
    let mut unknown = delivered.kernel.clone();
    unknown.name = "unrelated".into();
    runtime
        .kernel_registry_mut()
        .revoke_kernel(&unknown, "test");
}

/// The delivered kernels `plan` is bound to.
pub(super) fn delivered_in(plan: &PreparedExecutionPlan) -> BTreeSet<String> {
    plan.node_bindings
        .iter()
        .filter(|binding| binding.kernel.name.starts_with("test.prepared/"))
        .map(|binding| binding.kernel.name.clone())
        .collect()
}

pub(super) fn names(kernels: &[&DeliveredKernel]) -> BTreeSet<String> {
    kernels
        .iter()
        .map(|delivered| delivered.kernel.name.clone())
        .collect()
}

/// An engine's Runtime over a scripted Provider.
struct Served {
    fixture: E2eFixture,
    runtime: Runtime,
    instance: ModelInstanceId,
    engine: E2eRuntimeModelExecutionEngine,
    script: ScriptedProvider,
}

/// A request between its steps.
struct Running {
    request: GenerationRequest,
    plans: FirstNativePreparedPlans,
    generated: Vec<TokenId>,
}

fn served(
    configuration: RuntimeConfig,
    engine: impl FnOnce(&E2eFixture) -> E2eRuntimeModelExecutionEngine,
) -> Served {
    let provider = ScriptedProvider::new();
    provider.run_prepared_as_matmul();
    let script = provider.sharing();
    serve(configuration, engine, Arc::new(provider), script)
}

fn serve(
    configuration: RuntimeConfig,
    engine: impl FnOnce(&E2eFixture) -> E2eRuntimeModelExecutionEngine,
    provider: Arc<dyn Provider>,
    script: ScriptedProvider,
) -> Served {
    let fixture = e2e_fixture().expect("fixture builds");
    let engine = engine(&fixture);
    let mut runtime = Runtime::builder()
        .register_provider(provider)
        .config(configuration)
        .model_execution_engine(Arc::new(engine.clone()))
        .trust_store(
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        )
        .build()
        .expect("runtime builds");
    register_prepared_kernels_for_provider(&mut runtime, &script).expect("built-ins prepare");
    let (instance, _memory) =
        load_fixture_instance(&fixture, &mut runtime).expect("instance loads");
    Served {
        fixture,
        runtime,
        instance,
        engine,
        script,
    }
}

impl Served {
    fn deliver(&mut self, delivery: &Delivery) -> DeliveredKernel {
        self.runtime
            .deliver_kernel(&delivery.request(), &mut || 0)
            .expect("delivered")
    }

    /// A request over `[1, 2]`, its plans prepared under the pins in force,
    /// prefilled and committed.
    fn start(&mut self, id: &str) -> Running {
        let tokenized = tokenize_prompt_input(
            &self.fixture.tokenizer,
            TokenizationRequest::new(PromptInput::TokenIds(vec![1, 2])),
            None,
        )
        .expect("tokenizes");
        let request = prepare_generation(
            &self.runtime,
            build_generation_request(
                GenerationRequestId::new(id).expect("id"),
                None,
                GenerationModelReference::ModelInstance(self.instance.clone()),
                generation_tokenizer_reference(&self.fixture),
                tokenized,
                8,
                GenerationParameters::greedy(),
                StopConditions::default(),
                StreamingMode::Disabled,
            ),
        )
        .expect("request");
        let mut plans = self.plans(request.input_token_ids.len() as u64);
        let prefill = self
            .engine
            .execute_generation_step(&mut self.runtime, &request, &[], Some(&mut plans.prefill))
            .expect("prefill");
        self.engine
            .commit_generation_step(&mut self.runtime, &request, &[], 1, &prefill)
            .expect("commit");
        Running {
            request,
            plans,
            generated: vec![1],
        }
    }

    fn plans(&mut self, prompt_tokens: u64) -> FirstNativePreparedPlans {
        let Some(cache) = &self.engine.graph_cache else {
            return first_native_plans_for_prompt(
                &self.runtime,
                &self.fixture,
                &self.instance,
                prompt_tokens,
            )
            .expect("plans");
        };
        let length = cache.prefill_graph_length(prompt_tokens);
        let graphs = cache.get(length).unwrap_or_else(|| {
            let graphs = first_native_component_graphs_for_prompt(&self.fixture, length)
                .expect("graphs build");
            let graphs = Arc::new(
                cache
                    .prepare(&self.runtime, graphs, length)
                    .expect("graphs"),
            );
            cache.insert(length, Arc::clone(&graphs));
            graphs
        });
        graphs
            .prepared_plans(
                &self.runtime,
                &self.instance,
                length,
                &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            )
            .expect("plans")
    }

    fn try_decode(&mut self, running: &mut Running) -> Result<Vec<String>, InferenceApiError> {
        let step = self.engine.execute_generation_step(
            &mut self.runtime,
            &running.request,
            &running.generated,
            Some(&mut running.plans.decode),
        )?;
        self.engine.commit_generation_step(
            &mut self.runtime,
            &running.request,
            &running.generated,
            2,
            &step,
        )?;
        running.generated.push(2);
        Ok(step
            .node_events
            .iter()
            .filter_map(|event| {
                event
                    .pinned_kernel
                    .as_ref()
                    .map(|kernel| kernel.name.clone())
            })
            .collect())
    }

    /// One decode step: the delivered kernels its per-node events name.
    fn decode(&mut self, running: &mut Running) -> BTreeSet<String> {
        self.try_decode(running)
            .expect("decode")
            .into_iter()
            .collect()
    }

    fn finish(&mut self, running: Running) {
        self.engine
            .release_request_state(&mut self.runtime, &running.request)
            .expect("released");
    }
}

/// Decode steps run per node, so that each names its kernels.
fn per_node(configuration: RuntimeConfig) -> Served {
    served(configuration, |fixture| {
        let engine = new_kv_lifecycle_engine(fixture);
        engine.step_replay.set_program_enabled(false);
        engine
    })
}

/// A pin leaves a running request on its kernels; a new request takes it. A
/// revocation reaches the running one.
#[test]
fn a_running_request_keeps_its_kernels_until_a_revocation() {
    let delivery = delivery_for("running", 1, 4, 4);
    let mut served = per_node(pinning(&delivery));
    let mut before = served.start("before");
    assert!(served.decode(&mut before).is_empty());
    let delivered = served.deliver(&delivery);
    assert!(served.decode(&mut before).is_empty());

    let mut after = served.start("after");
    assert_eq!(served.decode(&mut after), names(&[&delivered]));
    assert!(served.decode(&mut before).is_empty());

    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let revoked = delivery.trust.clone().revoke_key(key_id);
    assert_eq!(served.runtime.revoke_delivered_kernels(&revoked).len(), 1);
    assert!(served.decode(&mut after).is_empty());
    assert_eq!(served.script.script.released.lock().unwrap().len(), 1);
}

/// Two generations run side by side, each request on the one it started
/// with, step by step.
#[test]
fn a_swap_leaves_each_request_on_its_generation() {
    let first = delivery_for("n", 1, 4, 4);
    let second = delivery_for("n+1", 1, 4, 4);
    let mut served = per_node(pinning(&first));
    let n = served.deliver(&first);
    let next = served.deliver(&second);
    let (on_n, on_next) = (names(&[&n]), names(&[&next]));

    let mut a = served.start("a");
    assert_eq!(served.decode(&mut a), on_n);
    repin(&mut served.runtime, &n, &next);
    assert_eq!(served.decode(&mut a), on_n);
    let mut b = served.start("b");
    assert_eq!(served.decode(&mut b), on_next);
    assert_eq!(served.decode(&mut a), on_n);
    // A selects again, under the pins it holds.
    revoke_another(&mut served.runtime, &n);
    assert_eq!(served.decode(&mut a), on_n);
    assert_eq!(served.decode(&mut b), on_next);

    repin(&mut served.runtime, &next, &n);
    let mut c = served.start("c");
    assert_eq!(c.plans.decode.pin_set, a.plans.decode.pin_set);
    assert_eq!(served.decode(&mut c), on_n);
    assert_eq!(served.decode(&mut b), on_next);
}

/// The append of a copy-based history is no node of the plan: it selects its
/// kernel at dispatch, under the plan's pins. No bundle can deliver a
/// `concat`, so the registry is given one directly.
#[test]
fn a_kernel_selected_at_dispatch_follows_the_plans_pins() {
    let mut served = served(config(), new_copy_based_kv_lifecycle_engine);
    let mut before = served.start("before");
    served.decode(&mut before);

    let mut concat = crate::reference_cpu::reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.operator.name() == "concat")
        .expect("Reference CPU implements concat");
    // The scripted executor runs this name as a matmul, so it cannot append.
    concat.id.name = "test.prepared/concat".into();
    concat.id.conformance_profile = None;
    let kernel = concat.id.clone();
    let registry = served.runtime.kernel_registry_mut();
    registry
        .register_external_advertisement(concat)
        .expect("registers");
    registry.pin_kernel(&kernel).expect("pins");

    served.decode(&mut before);
    let mut after = served.start("after");
    assert!(served.try_decode(&mut after).is_err());
}

/// A node's optional form is checked against the pins its request holds.
#[test]
fn a_nodes_form_is_checked_under_the_plans_pins() {
    let mut served = served(config(), |fixture| {
        let mut engine = new_kv_lifecycle_engine(fixture);
        engine.step_replay.set_program_enabled(false);
        engine.graph_cache = Some(ComponentGraphCache::default());
        engine
    });
    let cache = served.engine.graph_cache.clone().expect("cached");
    let mut graphs = first_native_component_graphs_for_prompt(&served.fixture, 2).expect("graphs");
    for graph in [&mut graphs.prefill, &mut graphs.decode] {
        for node in graph.nodes.values_mut() {
            if node.operator.name() == "embedding" {
                let scale = OperatorAttributeValue::Float(1.0);
                node.attributes.insert("scale".into(), scale);
            }
        }
    }
    let graphs = Arc::new(cache.prepare(&served.runtime, graphs, 2).expect("graphs"));
    cache.insert(2, graphs);
    let mut before = served.start("before");

    // An `embedding` that declares no `scale`.
    let mut plain = crate::reference_cpu::reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.operator.name() == "embedding")
        .expect("Reference CPU implements embedding");
    plain.id.name = "test.prepared/embedding".into();
    plain.id.conformance_profile = None;
    plain.id.features.clear();
    let kernel = plain.id.clone();
    let registry = served.runtime.kernel_registry_mut();
    registry
        .register_external_advertisement(plain)
        .expect("registers");
    registry.pin_kernel(&kernel).expect("pins");

    served.decode(&mut before);
}

/// [`ScriptedProvider`] over a Provider execution that captures steps. It
/// refuses to release a kernel a live capture launches.
pub(super) struct CapturingScripted {
    pub(super) scripted: ScriptedProvider,
    pub(super) executor: Arc<ReplayingExecutor>,
    /// The kernel behind each prepared handle.
    pub(super) names: Mutex<BTreeMap<PreparedKernelId, String>>,
}

impl ProviderKernelPreparationApi for CapturingScripted {
    fn capability(&self) -> KernelPreparationCapability {
        self.scripted.capability()
    }
    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError> {
        let handle = self.scripted.prepare(request)?;
        let name = handle.advertisement.id.name.clone();
        self.names.lock().unwrap().insert(handle.id, name);
        Ok(handle)
    }
    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError> {
        let name = self.names.lock().unwrap()[id].clone();
        if captured(&self.executor)
            .values()
            .any(|of| of.contains(&name))
        {
            return Err(KernelPreparationError::InUse);
        }
        self.scripted.release(id)
    }
}

impl Provider for CapturingScripted {
    fn free_memory_bytes(&self, _device: &crate::device::DeviceId) -> Option<u64> {
        let mut readings = self.scripted.script.free_memory.lock().unwrap();
        if readings.len() > 1 {
            readings.pop_front()
        } else {
            readings.front().copied()
        }
    }
    fn metadata(&self) -> ProviderMetadata {
        self.scripted.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.scripted.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.scripted.health()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.scripted.devices()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.scripted.kernel_advertisements()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.executor.clone())
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        Some(self)
    }
}

/// A [`Served`] whose Provider captures steps; with `buckets`, its requests
/// use pooled stores and bucketed prefills.
fn capturing(configuration: RuntimeConfig, buckets: bool) -> (Served, Arc<ReplayingExecutor>) {
    let executor = Arc::new(ReplayingExecutor::new());
    executor
        .inner
        .prepared_as_matmul
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let scripted = ScriptedProvider::new();
    let script = scripted.sharing();
    let served = serve(
        configuration,
        |fixture| {
            let mut engine = new_kv_lifecycle_engine(fixture);
            engine.step_replay.set_enabled(true);
            if buckets {
                let cache = ComponentGraphCache::default();
                cache.set_prefill_buckets(vec![8]);
                engine.graph_cache = Some(cache);
            }
            engine
        },
        Arc::new(CapturingScripted {
            scripted,
            executor: executor.clone(),
            names: Mutex::default(),
        }),
        script,
    );
    (served, executor)
}

/// The delivered kernels each capture launches.
pub(super) fn captured(executor: &ReplayingExecutor) -> BTreeMap<StepCaptureId, BTreeSet<String>> {
    let state = executor.state.lock().unwrap();
    state
        .captures
        .iter()
        .map(|(id, capture)| {
            let kernels = capture
                .invocations
                .iter()
                .map(|(_, _, invocation)| invocation.kernel.name.clone())
                .filter(|name| name.starts_with("test.prepared/"))
                .collect();
            (id.clone(), kernels)
        })
        .collect()
}

/// The captures replayed since the last call.
fn replayed(executor: &ReplayingExecutor) -> Vec<StepCaptureId> {
    std::mem::take(&mut executor.state.lock().unwrap().replays)
}

/// The delivered kernels the decode captures among `ids` launch.
fn decode_kernels(executor: &ReplayingExecutor, ids: &[StepCaptureId]) -> BTreeSet<String> {
    let captures = captured(executor);
    ids.iter().flat_map(|id| captures[id].clone()).collect()
}

/// A prefill and four decode steps of one request, its plans taken now.
fn generate(served: &mut Served, id: &str) {
    let mut running = served.start(id);
    for _ in 0..4 {
        served.decode(&mut running);
    }
    served.finish(running);
}

/// Pooled decode and bucketed prefill recordings of one store set are kept
/// per pin set.
#[test]
fn a_pooled_recording_is_replayed_only_under_its_pins() {
    let first = delivery_for("n", 1, 4, 4);
    let second = delivery_for("n+1", 1, 4, 4);
    let (mut served, executor) = capturing(pinning(&first), true);
    let n = served.deliver(&first);
    let next = served.deliver(&second);
    let recordings = |served: &Served| {
        (
            served.engine.step_replay.prefill_recordings(),
            served.engine.step_replay.pooled_decode_recordings(),
        )
    };

    // A later request's first decode step is one position earlier than the
    // first recording, so the second request records again.
    for index in 0..2 {
        generate(&mut served, &format!("n-{index}"));
    }
    // Discards the replays of the warm-up requests, which are not checked.
    replayed(&executor);
    generate(&mut served, "n-2");
    assert_eq!(recordings(&served), (1, 1));
    let of_n: BTreeSet<_> = captured(&executor).into_keys().collect();
    let replays = replayed(&executor);
    assert!(replays.iter().all(|id| of_n.contains(id)));
    assert_eq!(decode_kernels(&executor, &replays), names(&[&n]));

    repin(&mut served.runtime, &n, &next);
    for index in 0..2 {
        generate(&mut served, &format!("next-{index}"));
    }
    // As above, for the warm-up requests of the second generation.
    replayed(&executor);
    generate(&mut served, "next-2");
    assert_eq!(recordings(&served), (2, 2));
    assert_eq!(captured(&executor).len(), 2 * of_n.len());
    let replays = replayed(&executor);
    assert!(!replays.is_empty());
    assert!(replays.iter().all(|id| !of_n.contains(id)));
    assert_eq!(decode_kernels(&executor, &replays), names(&[&next]));

    repin(&mut served.runtime, &next, &n);
    let before = executor.counts().0;
    generate(&mut served, "n-again");
    assert_eq!(executor.counts().0, before, "nothing is captured again");
    let replays = replayed(&executor);
    // The prefill and every decode step.
    assert_eq!(replays.len(), 5);
    assert!(replays.iter().all(|id| of_n.contains(id)));

    // A store set leaves the pool with every pin set's recordings.
    served.engine.step_replay.release_prefill_set(1);
    served.engine.step_replay.release_pooled_decode_set(1);
    assert_eq!(recordings(&served), (0, 0));
    assert!(captured(&executor).is_empty());
}

/// Two requests decode interleaved on one Runtime, each replaying its own
/// generation. The requests take turns: `Served` holds the Runtime by `&mut`,
/// so they cannot decode at the same time.
#[test]
fn interleaved_requests_replay_their_own_generation() {
    let first = delivery_for("n", 1, 4, 4);
    let second = delivery_for("n+1", 1, 4, 4);
    let (mut served, executor) = capturing(pinning(&first), true);
    let n = served.deliver(&first);
    let next = served.deliver(&second);
    let mut a = served.start("a");
    repin(&mut served.runtime, &n, &next);
    let mut b = served.start("b");
    for _ in 0..4 {
        served.decode(&mut a);
        served.decode(&mut b);
    }
    assert_eq!(served.engine.step_replay.pooled_decode_recordings(), 2);
    for (request, delivered) in [(&mut a, &n), (&mut b, &next)] {
        replayed(&executor);
        served.decode(request);
        let replays = replayed(&executor);
        assert_eq!(decode_kernels(&executor, &replays), names(&[delivered]));
    }
}

/// A request's own capture is not replayed for a plan of other pins.
#[test]
fn a_requests_capture_is_not_replayed_under_other_pins() {
    let first = delivery_for("n", 1, 4, 4);
    let second = delivery_for("n+1", 1, 4, 4);
    let (mut served, executor) = capturing(pinning(&first), false);
    let n = served.deliver(&first);
    let next = served.deliver(&second);
    let mut running = served.start("own");
    for _ in 0..3 {
        served.decode(&mut running);
    }
    let replays = replayed(&executor);
    assert_eq!(decode_kernels(&executor, &replays), names(&[&n]));
    repin(&mut served.runtime, &n, &next);
    running.plans = served.plans(2);
    served.decode(&mut running);
    assert!(replayed(&executor).is_empty());
    served.decode(&mut running);
    let replays = replayed(&executor);
    assert_eq!(decode_kernels(&executor, &replays), names(&[&next]));
}

/// A delivery and a pin keep a running request's program. A plan of other
/// pins does not replay it.
#[test]
fn a_program_lives_through_a_pin_change() {
    let delivery = delivery_for("program", 1, 4, 4);
    // No capture, over Provider-resident values: the steps are a program's.
    let (mut served, _executor) = capturing(pinning(&delivery), false);
    served.engine.step_replay.set_enabled(false);
    let replayed = |served: &Served| {
        let stats = served.engine.step_replay.program_stats();
        (stats.replayed, stats.invalidated)
    };
    let mut running = served.start("program");
    for _ in 0..3 {
        served.decode(&mut running);
    }
    served.deliver(&delivery);
    served.decode(&mut running);
    assert_eq!(replayed(&served), (2, 0));

    running.plans = served.plans(2);
    served.decode(&mut running);
    assert_eq!(replayed(&served), (2, 1));
}
