//! A real precompiled kernel on a real checkpoint
//! (`prepare-prebuilt-cuda-kernels` 4.2 and 5.3). The fixture compiles
//! `silu-mul` and `rmsnorm` for the Device, the bench qualifies them, and the
//! Runtime of one loaded Qwen2.5-0.5B serves them pinned, first the one, then
//! both, beside the built-in kernels.
//!
//! The Runtime gets `silu-mul` from a `kernel-package` Component that embeds
//! it, and `rmsnorm` from a configured directory, which the same Component
//! only names. The signature and the evidence of `rmsnorm` are read from files.
//!
//! Needs a CUDA Device, NVRTC and `MAGNETAR_QWEN_REAL_CHECKPOINT_DIR` (see
//! `tests_real_checkpoint_smoke.rs`):
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!    external_kernel_serves_a_real_checkpoint -- --include-ignored --test-threads=1 --nocapture`
//!
//! `swap` replaces generations of `silu-mul` under running requests.

use crate::test_support::{
    HIDDEN_SIZE, VOCAB_SIZE, register_real_qwen_component, write_tiny_production_bundle,
};
use crate::tests_kernel_package_component::load;
use crate::tests_real_checkpoint_qualification::{REAL_PROMPT, load_real_checkpoint};
use ed25519_dalek::SigningKey;
use magnetar_inference_qualification::statistics::summarize;
use magnetar_integration_resident_provider::prepared_kernels::RunsPreparedKernels;
use magnetar_kernel_bundle_fixture::bench::{
    SUITE_VERSION, compare, evidence, launch_once, qualify, shapes, tolerance,
};
use magnetar_kernel_bundle_fixture::component::kernel_package;
use magnetar_kernel_bundle_fixture::{Fixture, KernelBundle, compile_cubin};
use magnetar_loader_huggingface::{HuggingFaceIngestor, HuggingFaceTokenizer};
use magnetar_provider_cuda::CudaProvider;
use magnetar_runtime::OperatorAttributeValue;
use magnetar_runtime::affinity::{DeviceBinding, ProviderBinding};
use magnetar_runtime::artifact_signature::{PublisherIdentity, SignatureRecord};
use magnetar_runtime::device::{Device, DeviceId};
use magnetar_runtime::hardware::HardwareIdentity;
use magnetar_runtime::kernel::KernelAdvertisement;
use magnetar_runtime::kernel_artifact::{
    CompiledKernelArtifactId, KernelArtifactBinding, PreparedKernelId, PreparedKernelIdAllocator,
};
use magnetar_runtime::kernel_artifact_source::{
    KernelArtifactSource, KernelBundleIdentity, SourceBundleDescriptor, SourceReadLimits,
    read_bounded_bundle, signed_digest_string,
};
use magnetar_runtime::kernel_execution_trust::{KernelExecutionPermission, KernelTrustStore};
use magnetar_runtime::kernel_preparation::{
    KernelPreparationCapability, KernelPreparationError, KernelPreparationRequest,
    KernelPreparationTarget, PreparedKernelHandle, ProviderKernelPreparationApi,
};
use magnetar_runtime::kernel_qualification::{
    DifferentialOutcome, KernelQualificationEvidence, KernelQualificationRequirement,
    QualificationProfile, QualificationStatus, evaluate_differential,
};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::provider::ProviderExecutionApi;
use magnetar_runtime::tensor::HostTensor;
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{
    ComponentServedSource, GenerationParameters, GenerationStreamEvent, InferenceApiError,
    InferenceApiObservation, KernelDeliveryRequest, KernelSwapState, ModelArtifactSource,
    ProductionGenerationRequest, ProductionLoadedModel, PromptInput, Provider, ProviderError,
    ProviderHealth, ProviderMetadata, ProviderRegistry, ReferenceCpuProvider, Runtime,
    RuntimeConfig, StopConditions, kernel_signature_document, parse_kernel_signature,
    parse_qualification_evidence, production_model_fixture, qualification_evidence_document,
    set_production_runtime_config,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    ops::ControlFlow,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

mod swap;
mod trial;

const PUBLISHER: &str = "kernel-bundle-fixture";
/// Starts the names [`PreparesOnly`] gives its kernels.
const PREPARED_PREFIX: &str = "test.prepared/";
/// The free memory [`PreparesOnly`] reports: the Reference CPU reports none.
const STAND_IN_MEMORY: u64 = 1 << 30;
const NEW_TOKENS: usize = 32;
const MEASURED_RUNS: usize = 5;

fn ephemeral_key() -> SigningKey {
    let mut seed = [0; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut seed))
        .expect("the system gives random bytes");
    SigningKey::from_bytes(&seed)
}

/// Trusts the key `bundle` is signed with and nothing else.
fn trust(bundle: &KernelBundle) -> KernelTrustStore {
    KernelTrustStore::default()
        .trust_publisher_key(bundle.public_key, PublisherIdentity::new(PUBLISHER))
}

/// Allows exactly the fixture's publisher on `provider`, and pins `kernels`.
fn configuration(
    provider: &str,
    kernels: &[(Fixture, &KernelBundle)],
    directory: Option<&Path>,
) -> RuntimeConfig {
    let mut config = RuntimeConfig {
        kernel_sources: directory
            .map(|path| path.to_str().expect("a UTF-8 path").to_owned())
            .into_iter()
            .collect(),
        kernel_qualification: Some(KernelQualificationRequirement {
            suite_version: SUITE_VERSION.into(),
            profile: QualificationProfile::baseline_correctness(),
        }),
        kernel_pins: kernels
            .iter()
            .map(|(fixture, bundle)| (fixture.operator(), bundle.identity.clone()))
            .collect(),
        ..RuntimeConfig::default()
    };
    config
        .kernel_execution
        .permissions
        .insert(KernelExecutionPermission {
            provider: provider.into(),
            artifact_format: "nvidia:cubin".into(),
            publisher: PUBLISHER.into(),
        });
    config
}

/// Writes `bundle` where the Runtime looks a digest up.
fn publish(directory: &Path, bundle: &KernelBundle) {
    let name = format!("{}.tar", bundle.manifest.digest().value);
    std::fs::write(directory.join(name), &bundle.archive).expect("writes the bundle");
}

/// Writes what else a host needs to deliver `bundle`, and gives what it reads
/// back from the files.
fn through_files(
    directory: &Path,
    bundle: &KernelBundle,
    evidence: &KernelQualificationEvidence,
) -> (SignatureRecord, KernelQualificationEvidence) {
    let through = |name: &str, document: String| {
        let path = directory.join(name);
        std::fs::write(&path, document).expect("writes the document");
        std::fs::read_to_string(path).expect("reads the document")
    };
    let signature = through(
        "signature.json",
        kernel_signature_document(&bundle.signature).expect("written"),
    );
    let written = qualification_evidence_document(evidence).expect("the bench's evidence");
    let evidence = through("evidence.json", written);
    (
        parse_kernel_signature(&signature).expect("the signature"),
        parse_qualification_evidence(&evidence).expect("the evidence"),
    )
}

/// The CUDA Provider without the built-in `gated-matmul`, so that graph
/// fusion leaves a `silu-mul` node. No Runtime switch turns off that fusion
/// alone.
struct WithoutGatedMatmul<P>(Arc<P>);

impl<P: Provider> Provider for WithoutGatedMatmul<P> {
    fn metadata(&self) -> ProviderMetadata {
        self.0.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.0.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.0.health()
    }
    fn health_report(&self) -> magnetar_runtime::ProviderHealthReport {
        self.0.health_report()
    }
    fn status_snapshot(&self) -> magnetar_runtime::ProviderStatusSnapshot {
        self.0.status_snapshot()
    }
    fn capability_health(
        &self,
        capability: &magnetar_runtime::CapabilityBinding,
    ) -> Option<magnetar_runtime::CapabilityHealth> {
        self.0.capability_health(capability)
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.0.devices()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        let mut advertisements = self.0.kernel_advertisements();
        advertisements.retain(|advertisement| advertisement.id.operator.name() != "gated-matmul");
        advertisements
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        self.0.initialize()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.0.shutdown()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.0.execution_api()
    }
    fn kernel_compilation_capability(
        &self,
    ) -> Option<magnetar_runtime::kernel_compilation::KernelCompilationCapabilityDescriptor> {
        self.0.kernel_compilation_capability()
    }
    fn kernel_compilation_api(
        &self,
    ) -> Option<&dyn magnetar_runtime::kernel_compilation::ProviderKernelCompilationApi> {
        self.0.kernel_compilation_api()
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        self.0.kernel_preparation_api()
    }
    fn expert_popularity_api(
        &self,
    ) -> Option<Arc<dyn magnetar_provider_api::expert_popularity::ProviderExpertPopularityApi>>
    {
        self.0.expert_popularity_api()
    }
    fn supports_multi_step_decode(&self) -> bool {
        self.0.supports_multi_step_decode()
    }
    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        self.0.free_memory_bytes(device)
    }
    fn hardware_identity(&self, device: &DeviceId) -> Option<HardwareIdentity> {
        self.0.hardware_identity(device)
    }
}

/// The least free Device memory seen.
struct LowWater {
    provider: Arc<CudaProvider>,
    device: DeviceId,
    least: u64,
}

impl LowWater {
    fn free(&self) -> u64 {
        self.provider
            .free_memory_bytes(&self.device)
            .expect("CUDA reports free memory")
    }

    fn sample(&mut self) {
        self.least = self.least.min(self.free());
    }
}

struct Run {
    tokens: Vec<u32>,
    prompt_tokens: usize,
    ttft_ms: f64,
    tpot_ms: f64,
    end_to_end_ms: f64,
    gaps_ms: Vec<f64>,
    /// Dispatches observed of each pinned kernel, by name.
    pinned: BTreeMap<String, usize>,
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn request() -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::PlainText(REAL_PROMPT.into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(NEW_TOKENS),
        max_generation_millis: None,
    }
}

/// Dispatches observed of each pinned kernel, by name.
fn pinned_dispatches(observations: &[InferenceApiObservation]) -> BTreeMap<String, usize> {
    let mut pinned = BTreeMap::new();
    for observation in observations {
        if let Some((_, rest)) = observation.message.split_once("pinned-kernel=") {
            let name = rest.split_whitespace().next().unwrap_or_default();
            *pinned.entry(name.to_owned()).or_insert(0) += 1;
        }
    }
    pinned
}

fn run(model: &mut ProductionLoadedModel, memory: &mut LowWater) -> Run {
    let started = Instant::now();
    let mut tokens = Vec::new();
    let mut arrivals = Vec::new();
    let generation = model
        .generate_streaming(request(), None, &mut |event| {
            if let GenerationStreamEvent::Token { token_id, .. } = event {
                arrivals.push(Instant::now());
                tokens.push(token_id);
                memory.sample();
            }
            ControlFlow::Continue(())
        })
        .expect("the request generates");
    let end_to_end_ms = millis(started.elapsed());
    assert!(arrivals.len() > 1, "a run generates several tokens");
    let gaps_ms: Vec<f64> = arrivals
        .windows(2)
        .map(|pair| millis(pair[1] - pair[0]))
        .collect();
    let pinned = pinned_dispatches(generation.observer.observations());
    Run {
        prompt_tokens: generation.result.output.usage.prompt_tokens,
        ttft_ms: millis(arrivals[0] - started),
        tpot_ms: gaps_ms.iter().sum::<f64>() / gaps_ms.len() as f64,
        end_to_end_ms,
        gaps_ms,
        tokens,
        pinned,
    }
}

fn report(arm: &str, label: &str, run: &Run) {
    println!(
        "[cuda] {arm} {label}: {} tokens, TTFT {:.1} ms, TPOT {:.1} ms, end-to-end {:.0} ms",
        run.tokens.len(),
        run.ttft_ms,
        run.tpot_ms,
        run.end_to_end_ms,
    );
}

/// A cold, a warmup and the measured requests of one arm.
fn arm(name: &str, model: &mut ProductionLoadedModel, memory: &mut LowWater) -> Vec<Run> {
    memory.least = u64::MAX;
    memory.sample();
    let mut runs = Vec::new();
    for index in 0..2 + MEASURED_RUNS {
        let label = match index {
            0 => "cold".to_owned(),
            1 => "warmup".to_owned(),
            _ => format!("measured #{}", index - 2),
        };
        let run = run(model, memory);
        report(name, &label, &run);
        runs.push(run);
    }
    let summary = |values: Vec<f64>| summarize(&values).expect("finite samples");
    let measured = &runs[2..];
    let ttft = summary(measured.iter().map(|run| run.ttft_ms).collect());
    let tpot = summary(measured.iter().map(|run| run.tpot_ms).collect());
    let gaps = summary(
        measured
            .iter()
            .flat_map(|run| run.gaps_ms.clone())
            .collect(),
    );
    println!(
        "[cuda] {name}: TTFT p50 {:.1} p95 {:.1} ms, TPOT p50 {:.2} p95 {:.2} ms, \
         inter-token p50 {:.2} p95 {:.2} ms",
        ttft.median, ttft.p95, tpot.median, tpot.p95, gaps.median, gaps.p95,
    );
    println!(
        "[device] {} prompt tokens: generated token ids {:?}",
        runs[0].prompt_tokens, runs[0].tokens
    );
    runs
}

fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    u32::try_from(best).expect("a token id")
}

/// The state the Runtime reports for the delivered kernel `identity`.
fn state_of(model: &ProductionLoadedModel, identity: &KernelBundleIdentity) -> KernelSwapState {
    model
        .kernel_swap_report()
        .kernels
        .into_iter()
        .find(|kernel| &kernel.bundle == identity)
        .expect("the delivered kernel is reported")
        .state
}

/// One greedy request step by step, revoking the kernels `old`, all those
/// delivered, halfway. Returns the tokens, and how many of them a captured step
/// still held at the revocation. Asserts that one did, so that the
/// captured-step branch is the one exercised, and that the request in flight
/// kept the kernels it started with: each is pinned when the request starts,
/// and after the revocation a set of pins that holds it is still held by a plan
/// of the request in flight.
fn revoke_halfway(
    model: &mut ProductionLoadedModel,
    revoked: &KernelTrustStore,
    old: &[KernelBundleIdentity],
    steps: usize,
) -> (Vec<u32>, usize) {
    let mut session = model
        .begin_step_session(PromptInput::PlainText(REAL_PROMPT.into()), steps)
        .expect("a step session opens");
    let mut tokens = vec![greedy(&model.step_prefill(&mut session).expect("prefill"))];
    model
        .step_commit(&mut session, tokens[0])
        .expect("prefill commits");
    for old in old {
        assert_eq!(
            state_of(model, old),
            KernelSwapState::Pinned,
            "the request starts on the external kernels"
        );
    }
    let mut held = 0;
    for step in 1..steps {
        if step == steps / 2 {
            let revocations = model.revoke_delivered_kernels(revoked);
            assert_eq!(revocations.len(), old.len(), "every delivered kernel");
            for revocation in &revocations {
                match &revocation.release_error {
                    Some(KernelPreparationError::InUse) => held += 1,
                    None => {}
                    Some(error) => panic!("release failed: {error:?}"),
                }
            }
            // The request in flight keeps the plans it started with: their
            // pins still hold the revoked kernels' set, so it is an old set.
            assert_eq!(
                model.kernel_swap_report().old_pin_sets,
                1,
                "the request in flight keeps the old kernels"
            );
            // Identity, not a count: a revoked kernel is no longer pinned,
            // and it is draining because plans of the request in flight hold
            // the set that pins it.
            for old in old {
                assert!(
                    matches!(
                        state_of(model, old),
                        KernelSwapState::Draining { holders } if holders > 0
                    ),
                    "the request in flight does not hold the old kernel: {:?}",
                    state_of(model, old)
                );
            }
        }
        let token = greedy(&model.step_decode(&mut session).expect("decode"));
        model
            .step_commit(&mut session, token)
            .expect("decode commits");
        tokens.push(token);
        if held > 0 && step == steps / 2 {
            // The step after the revocation dropped the captured steps.
            let again = model.revoke_delivered_kernels(revoked);
            assert_eq!(again.len(), held);
            for revocation in &again {
                assert_eq!(revocation.release_error, None, "released once dropped");
            }
        }
    }
    assert!(
        held > 0,
        "no captured step held an external kernel at the revocation: the \
         captured-step revocation branch was not exercised"
    );
    model.step_finish(&mut session).expect("finishes");
    (tokens, held)
}

#[test]
#[ignore = "needs a CUDA Device, NVRTC and the real checkpoint"]
fn external_kernel_serves_a_real_checkpoint() {
    let cuda = Arc::new(CudaProvider::new());
    assert!(cuda.is_available(), "no CUDA Device");
    let device = cuda.devices()[0].id().clone();
    let provider_name = cuda.metadata().name;
    let target = cuda
        .kernel_preparation_api()
        .expect("the CUDA Provider prepares precompiled kernels")
        .capability()
        .targets
        .into_iter()
        .find(|target| target.device == DeviceBinding::new(device.clone()))
        .expect("the first Device takes precompiled kernels");
    let checkpoint = load_real_checkpoint(NEW_TOKENS);
    let fixture = production_model_fixture(
        checkpoint.ingested.manifest.clone(),
        checkpoint.tokenizer_metadata,
        checkpoint.tokenizer,
    )
    .expect("the checkpoint's fixture");
    let width = fixture.config.architecture.intermediate_size;
    let hidden = fixture.config.architecture.hidden_size;
    let key = ephemeral_key();

    let [(bundle, record), (named, named_record)] = [
        (Fixture::SiluMul, [1, width]),
        (Fixture::RmsNorm, [1, hidden]),
    ]
    .map(|(kernel, delivered)| {
        let image = compile_cubin(kernel.source(), &target.architecture)
            .unwrap_or_else(|error| panic!("{error}"));
        let measured = qualify(
            cuda.as_ref(),
            &ReferenceCpuProvider::new(),
            kernel,
            &image,
            &target,
            delivered,
            &key,
        );
        let bundle = KernelBundle::sign(
            kernel,
            delivered[0],
            delivered[1],
            &target.architecture,
            &image,
            &key,
        )
        .expect("bundles");
        let record = evidence(
            kernel,
            &bundle,
            &target.architecture,
            &cuda.metadata().version,
            &ReferenceCpuProvider::new(),
            &measured.outcome,
        );
        println!(
            "[qualification] {kernel:?} on {}: {:?} over {:?}, max absolute {:e}, \
             max relative {:e}, tolerance {:e}; preparation {:.2} ms, first launch {:.3} ms",
            target.architecture,
            record.record.status(),
            shapes(delivered),
            measured.outcome.max_absolute_error,
            measured.outcome.max_relative_error,
            tolerance(kernel).absolute.unwrap_or_default(),
            millis(measured.preparation),
            millis(measured.first_launch),
        );
        assert_eq!(record.record.status(), QualificationStatus::Qualified);
        (bundle, record)
    });
    let directory = tempfile::tempdir().expect("a temporary directory");
    publish(directory.path(), &named);
    let component = kernel_package(&[&bundle], &[named.descriptor()]).expect("the Component");
    let config = configuration(
        &provider_name,
        &[(Fixture::SiluMul, &bundle), (Fixture::RmsNorm, &named)],
        Some(directory.path()),
    );

    let started = Instant::now();
    let source = ComponentServedSource::new(load(&component)).expect("the listing");
    let loaded = millis(started.elapsed());
    let descriptor = source.descriptors().expect("lists").remove(0);
    let started = Instant::now();
    let read = read_bounded_bundle(
        &source,
        &descriptor,
        &SourceReadLimits::default(),
        &mut || 0,
    )
    .expect("the Component serves silu-mul");
    println!(
        "[cuda] kernel-package Component: {} bytes, silu-mul archive {} bytes; loaded in \
         {loaded:.2} ms, bundle read in {:.3} ms",
        component.len(),
        read.bytes.len(),
        millis(started.elapsed()),
    );
    assert_eq!(read.bytes, bundle.archive);

    let runtime = Runtime::builder()
        .config(config.clone())
        .build()
        .expect("the Runtime builds");
    let claimed = &source.resolvable()[0];
    let (found, resolved) = runtime
        .resolve_kernel_bundle(&claimed.manifest_digest)
        .expect("rmsnorm is in the configured directory");
    let read = read_bounded_bundle(&found, &resolved, &SourceReadLimits::default(), &mut || 0)
        .expect("the directory serves rmsnorm");
    assert_eq!(read.bytes, named.archive);
    println!(
        "[cuda] rmsnorm: named by the Component, {} bytes resolved from the configured \
         directory",
        read.bytes.len()
    );

    let mut memory = LowWater {
        provider: cuda.clone(),
        device: device.clone(),
        least: u64::MAX,
    };
    let free_before_load = memory.free();
    let mut model = load_configured(config, || {
        ProductionLoadedModel::load_with_component(
            fixture,
            checkpoint.ingested.payload_source.as_ref(),
            checkpoint.trust_store,
            Arc::new(WithoutGatedMatmul(cuda.clone())),
            Some(checkpoint.component),
        )
    });
    let peak = |memory: &LowWater| {
        free_before_load.saturating_sub(memory.least) as f64 / (1024.0 * 1024.0)
    };
    println!(
        "[cuda] gated-matmul fusion off in every arm; silu-mul [1, {width}] pinned in the \
         external arm, rmsnorm [1, {hidden}] beside it in the last one"
    );

    let built_in = arm("built-in", &mut model, &mut memory);
    println!(
        "[cuda] built-in: peak Device memory {:.1} MiB",
        peak(&memory)
    );
    let expected = built_in[0].tokens.clone();
    for run in &built_in {
        assert_eq!(run.tokens, expected, "greedy decoding repeats");
        assert!(run.pinned.is_empty(), "{:?}", run.pinned);
    }

    // Both are signed with the same key.
    let trusted = trust(&bundle);
    let (named_signature, named_record) = through_files(directory.path(), &named, &named_record);
    let deliveries: [(_, Fixture, &dyn KernelArtifactSource, _, _, _); 2] = [
        (
            "external silu-mul",
            Fixture::SiluMul,
            &source,
            &descriptor,
            &bundle.signature,
            [record],
        ),
        (
            "external silu-mul and rmsnorm",
            Fixture::RmsNorm,
            &found,
            &resolved,
            &named_signature,
            [named_record],
        ),
    ];
    let mut served = BTreeSet::new();
    for (name, kernel, source, descriptor, signature, evidence) in deliveries {
        let started = Instant::now();
        let delivered = model
            .deliver_kernel(
                &KernelDeliveryRequest {
                    source,
                    descriptor,
                    limits: SourceReadLimits::default(),
                    trust: &trusted,
                    signature: Some(signature),
                    evidence: &evidence,
                    operator: kernel.operator(),
                    provider: ProviderBinding::new(provider_name.clone()),
                    device: DeviceBinding::new(device.clone()),
                },
                &mut || 0,
            )
            .unwrap_or_else(|error| panic!("{kernel:?} is not delivered: {error}"));
        println!(
            "[cuda] {kernel:?} delivery, preparation included: {:.2} ms",
            millis(started.elapsed())
        );
        served.insert(delivered.kernel.name);

        let external = arm(name, &mut model, &mut memory);
        println!("[cuda] {name}: peak Device memory {:.1} MiB", peak(&memory));
        let mut dispatches = BTreeMap::new();
        for run in &external {
            assert_eq!(run.tokens, expected, "{name} changes no token");
            for (kernel, count) in &run.pinned {
                *dispatches.entry(kernel.clone()).or_insert(0) += count;
            }
        }
        println!("[cuda] {name}: dispatches observed (replayed steps add none): {dispatches:?}");
        assert_eq!(
            dispatches.into_keys().collect::<BTreeSet<_>>(),
            served,
            "{name}: every kernel delivered runs, and no other pinned one"
        );
    }

    let revoked = trusted.clone().revoke_key(bundle.signature.key_id.clone());
    let (tokens, held) = revoke_halfway(
        &mut model,
        &revoked,
        &[bundle.identity.clone(), named.identity.clone()],
        expected.len(),
    );
    assert_eq!(tokens, expected, "the built-in kernels take over unchanged");
    println!(
        "[cuda] revoked halfway: captured steps held {held} of {} external kernels: release \
         refused, then accepted once the built-in ones took over",
        served.len()
    );
    let after = run(&mut model, &mut memory);
    report("revoked", "request", &after);
    assert_eq!(after.tokens, expected);
    assert!(after.pinned.is_empty(), "{:?}", after.pinned);
    model.unload().expect("unloads");
}

// Without a Device: what the bench concludes, and what the Runtime accepts.

/// Builds a model under `config`. The configuration is the process's: one load
/// at a time.
fn load_configured(
    config: RuntimeConfig,
    load: impl FnOnce() -> Result<ProductionLoadedModel, InferenceApiError>,
) -> ProductionLoadedModel {
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = LOADING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    set_production_runtime_config(Some(config));
    let model = load();
    set_production_runtime_config(None);
    model.expect("the model loads")
}

/// Loads the tiny production bundle on `provider`, under the configuration each
/// load gives.
fn tiny_model(
    provider: Arc<impl Provider + 'static>,
) -> impl Fn(RuntimeConfig) -> ProductionLoadedModel {
    register_real_qwen_component();
    let directory = tempfile::tempdir().expect("a temporary directory");
    write_tiny_production_bundle(directory.path());
    let ingested = HuggingFaceIngestor::new()
        .ingest(&ProductionModelSource::authorized_local_bundle(
            ModelArtifactSource::LocalPath(directory.path().to_path_buf()),
            directory.path().to_path_buf(),
        ))
        .expect("the tiny bundle ingests");
    let tokenizer = HuggingFaceTokenizer::from_bytes(
        &std::fs::read(directory.path().join("tokenizer.json")).expect("the tokenizer file"),
        None,
        "external-kernel-test",
        Some(VOCAB_SIZE),
    )
    .expect("the tokenizer loads");
    let metadata = tokenizer.metadata().clone();
    let trust_store =
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone());
    let fixture =
        production_model_fixture(ingested.manifest.clone(), metadata, Arc::new(tokenizer))
            .expect("the fixture");
    move |config| {
        // The weights are read from it.
        let _ = &directory;
        load_configured(config, || {
            ProductionLoadedModel::load_with_component(
                fixture.clone(),
                ingested.payload_source.as_ref(),
                trust_store.clone(),
                Arc::new(WithoutGatedMatmul(provider.clone())),
                None,
            )
        })
    }
}

/// `cpu` with kernels that it prepares, and runs as its own.
fn prepares_kernels<P: Provider>(cpu: P) -> Arc<RunsPreparedKernels<P, PreparesOnly<P>>> {
    let cpu = Arc::new(cpu);
    let preparer = PreparesOnly::new(cpu.clone());
    Arc::new(RunsPreparedKernels::new(cpu, preparer, PREPARED_PREFIX))
}

/// Every norm of the model binds its weight. The kernel delivered for one row
/// runs them all in a decode step, and the built-in one keeps the prompt's.
#[test]
fn a_delivered_norm_serves_a_model_without_a_device() {
    for route in [Route::Embedded, Route::Named] {
        delivers_a_norm(route);
    }
}

/// By [`Route::Named`], the signature and the evidence come from files too.
fn delivers_a_norm(route: Route) {
    let tiny = tiny_model(prepares_kernels(ReferenceCpuProvider::new()));
    let reference = ReferenceCpuProvider::new();
    let provider = reference.metadata().name;
    let bundle = KernelBundle::sign(
        Fixture::RmsNorm,
        1,
        HIDDEN_SIZE,
        "sm_86",
        b"stands in for a CUBIN",
        &ephemeral_key(),
    )
    .expect("bundles");
    let mut record = evidence(
        Fixture::RmsNorm,
        &bundle,
        "sm_86",
        &reference.metadata().version,
        &reference,
        &DifferentialOutcome::matching(),
    );
    // The stand-in is the Reference CPU: evidence must name another oracle.
    record.record.oracle.provider = ProviderBinding::new("stand-in-oracle");
    let directory = tempfile::tempdir().expect("a temporary directory");
    let mut model = tiny(configuration(
        &provider,
        &[(Fixture::RmsNorm, &bundle)],
        matches!(route, Route::Named).then(|| directory.path()),
    ));
    let generate = |model: &mut ProductionLoadedModel| {
        let generation = model
            .generate_streaming(
                ProductionGenerationRequest {
                    prompt: PromptInput::TokenIds(vec![2, 9, 4, 7]),
                    max_new_tokens: Some(4),
                    ..request()
                },
                None,
                &mut |_| ControlFlow::Continue(()),
            )
            .expect("the request generates");
        (
            generation.result.output.generated_token_ids,
            pinned_dispatches(generation.observer.observations()),
        )
    };
    let (expected, pinned) = generate(&mut model);
    assert!(pinned.is_empty(), "{pinned:?}");
    let (served, found);
    let (source, descriptor, signature, record): (&dyn KernelArtifactSource, _, _, _) = match route
    {
        Route::Embedded => {
            let component = kernel_package(&[&bundle], &[]).expect("the Component");
            served = ComponentServedSource::new(load(&component)).expect("the listing");
            let descriptor = served.descriptors().expect("lists").remove(0);
            (&served, descriptor, bundle.signature.clone(), record)
        }
        Route::Named => {
            publish(directory.path(), &bundle);
            let resolved = model.resolve_kernel_bundle(&bundle.manifest.digest());
            let (source, descriptor) = resolved.expect("in the configured directory");
            found = source;
            let (signature, record) = through_files(directory.path(), &bundle, &record);
            (&found, descriptor, signature, record)
        }
    };
    let delivered = model
        .deliver_kernel(
            &KernelDeliveryRequest {
                source,
                descriptor: &descriptor,
                limits: SourceReadLimits::default(),
                trust: &trust(&bundle),
                signature: Some(&signature),
                evidence: &[record],
                operator: Fixture::RmsNorm.operator(),
                provider: ProviderBinding::new(provider.clone()),
                device: DeviceBinding::new(reference.devices()[0].id().clone()),
            },
            &mut || 0,
        )
        .expect("the bundle is delivered");
    let (tokens, pinned) = generate(&mut model);
    assert_eq!(tokens, expected);
    // The three norms of a one-layer model, in the three steps after the prompt.
    assert_eq!(pinned, BTreeMap::from([(delivered.kernel.name, 9)]));
    model.unload().expect("unloads");
}

#[test]
fn a_comparison_beyond_tolerance_gives_rejected_evidence() {
    let bundle = KernelBundle::sign(Fixture::SiluMul, 1, 4, "sm_86", b"cubin", &ephemeral_key())
        .expect("bundles");
    let status = |outcome: &DifferentialOutcome| {
        evidence(
            Fixture::SiluMul,
            &bundle,
            "sm_86",
            "1",
            &ReferenceCpuProvider::new(),
            outcome,
        )
        .record
        .status()
    };
    let expected = [1.0, -2.0, 0.0, 8.0];
    assert_eq!(
        status(&compare(&expected, &expected)),
        QualificationStatus::Qualified
    );
    for wrong in [
        vec![1.0, -2.0, 0.0, 8.01],
        vec![1.0, -2.0, f32::NAN, 8.0],
        vec![1.0, -2.0, 0.0],
    ] {
        assert_eq!(
            status(&compare(&wrong, &expected)),
            QualificationStatus::Rejected,
            "{wrong:?}"
        );
    }
}

/// A CPU Provider saying it prepares CUBINs. Nothing is launched.
struct PreparesOnly<P> {
    inner: Arc<P>,
    ids: Mutex<PreparedKernelIdAllocator>,
    prepared: Mutex<BTreeMap<PreparedKernelId, String>>,
}

impl<P> PreparesOnly<P> {
    fn new(inner: Arc<P>) -> Self {
        Self {
            inner,
            ids: Mutex::new(PreparedKernelIdAllocator::default()),
            prepared: Mutex::default(),
        }
    }
}

fn cpu_target(provider: &impl Provider) -> KernelPreparationTarget {
    KernelPreparationTarget {
        device: DeviceBinding::new(provider.devices()[0].id().clone()),
        format: magnetar_runtime::kernel_artifact_manifest::KernelArtifactFormat::new(
            "nvidia", "cubin",
        ),
        architecture: "sm_86".into(),
        limits: Default::default(),
    }
}

impl<P: Provider> Provider for PreparesOnly<P> {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.inner.devices()
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        Some(self)
    }
    fn free_memory_bytes(&self, _: &DeviceId) -> Option<u64> {
        Some(STAND_IN_MEMORY)
    }
}

impl<P: Provider> ProviderKernelPreparationApi for PreparesOnly<P> {
    fn capability(&self) -> KernelPreparationCapability {
        KernelPreparationCapability {
            targets: vec![cpu_target(self.inner.as_ref())],
        }
    }

    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError> {
        let operator = &request.semantic.operators[0];
        let mut advertisement = self
            .inner
            .kernel_advertisements()
            .into_iter()
            .find(|advertisement| &advertisement.id.operator == operator)
            .expect("the CPU Provider implements the operator");
        let blob = signed_digest_string(&request.blob);
        advertisement.id.name = format!("{PREPARED_PREFIX}{}", request.bundle.key());
        advertisement.id.build_fingerprint = Some(blob.clone());
        advertisement.id.conformance_profile = None;
        advertisement.fusion = None;
        advertisement.devices = BTreeSet::from([request.device.clone()]);
        advertisement.artifact = Some(KernelArtifactBinding {
            compiled_artifact: CompiledKernelArtifactId::from_digest(blob),
            source_artifact: None,
            build_fingerprint: Some(request.bundle.key()),
        });
        let id: PreparedKernelId = self.ids.lock().unwrap().allocate();
        // Like the CUDA Provider: one preparation of a bundle at a time.
        let mut prepared = self.prepared.lock().unwrap();
        if prepared.values().any(|name| *name == advertisement.id.name) {
            return Err(KernelPreparationError::ProviderFailure(
                "this bundle is already prepared".into(),
            ));
        }
        prepared.insert(id, advertisement.id.name.clone());
        Ok(PreparedKernelHandle { id, advertisement })
    }

    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError> {
        let released = self.prepared.lock().unwrap().remove(id);
        assert!(released.is_some(), "released once");
        Ok(())
    }
}

/// How the bundle reaches the Runtime.
#[derive(Clone, Copy, Debug)]
enum Route {
    Embedded,
    /// Named by a Component, resolved from a configured directory.
    Named,
}

#[test]
fn the_runtime_accepts_a_fixture_bundle_with_the_bench_evidence() {
    for (fixture, route) in Fixture::ALL
        .into_iter()
        .flat_map(|fixture| [(fixture, Route::Embedded), (fixture, Route::Named)])
    {
        let case = format!("{fixture:?} {route:?}");
        let bundle = KernelBundle::sign(fixture, 1, 8, "sm_86", b"cubin", &ephemeral_key())
            .expect("bundles");
        let provider = PreparesOnly::new(Arc::new(ReferenceCpuProvider::new()));
        let name = provider.metadata().name;
        let version = provider.metadata().version;
        let device = cpu_target(provider.inner.as_ref()).device;
        let directory = tempfile::tempdir().expect("a temporary directory");
        let component = match route {
            Route::Embedded => kernel_package(&[&bundle], &[]),
            Route::Named => {
                publish(directory.path(), &bundle);
                kernel_package(&[], &[bundle.descriptor()])
            }
        }
        .expect("the Component");
        let served = ComponentServedSource::new(load(&component)).expect("the listing");
        let mut runtime = Runtime::builder()
            .register_provider(Arc::new(provider))
            .config(configuration(
                &name,
                &[(fixture, &bundle)],
                matches!(route, Route::Named).then(|| directory.path()),
            ))
            .build()
            .expect("the Runtime builds");
        let found;
        let (source, descriptor): (&dyn KernelArtifactSource, SourceBundleDescriptor) = match route
        {
            Route::Embedded => (&served, served.descriptors().expect("lists").remove(0)),
            Route::Named => {
                assert!(served.descriptors().expect("lists").is_empty(), "{case}");
                let (directory, descriptor) = runtime
                    .resolve_kernel_bundle(&served.resolvable()[0].manifest_digest)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                found = directory;
                (&found, descriptor)
            }
        };
        let trusted = trust(&bundle);
        let mut deliver = |records: &[KernelQualificationEvidence]| {
            runtime.deliver_kernel(
                &KernelDeliveryRequest {
                    source,
                    descriptor: &descriptor,
                    limits: SourceReadLimits::default(),
                    trust: &trusted,
                    signature: Some(&bundle.signature),
                    evidence: records,
                    operator: fixture.operator(),
                    provider: ProviderBinding::new(name.clone()),
                    device: device.clone(),
                },
                &mut || 0,
            )
        };
        let rejected = DifferentialOutcome {
            error_behavior_match: false,
            ..DifferentialOutcome::matching()
        };
        // The stand-in is the Reference CPU: evidence must name another oracle.
        let record = |outcome| {
            let mut evidence = evidence(
                fixture,
                &bundle,
                "sm_86",
                &version,
                &ReferenceCpuProvider::new(),
                outcome,
            );
            evidence.record.oracle.provider = ProviderBinding::new("stand-in-oracle");
            [evidence]
        };
        assert!(deliver(&record(&rejected)).is_err(), "{case}");
        let delivered = deliver(&record(&DifferentialOutcome::matching()))
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(delivered.record.identity(), &bundle.identity, "{case}");
        assert_eq!(runtime.kernel_pin_refusals().count(), 0, "{case}");
    }
}

/// The bench's oracle side, on the invocations it also gives the Device.
#[test]
fn the_bench_launches_each_operator_on_the_reference_cpu() {
    let reference = ReferenceCpuProvider::new();
    for fixture in Fixture::ALL {
        let advertisement = reference
            .kernel_advertisements()
            .into_iter()
            .find(|advertisement| advertisement.id.operator == fixture.operator())
            .expect("the Reference CPU implements the operator");
        let filled = |value: f32, shape: &[u64]| {
            let count = shape.iter().product::<u64>() as usize;
            HostTensor::new(shape, vec![value; count]).expect("a tensor")
        };
        let (inputs, attributes) = match fixture {
            Fixture::SiluMul => (
                [filled(1.0, &[3, 7]), filled(1.0, &[3, 7])],
                BTreeMap::new(),
            ),
            Fixture::RmsNorm => (
                [filled(1.0, &[3, 7]), filled(3.0, &[7])],
                BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(1e-12))]),
            ),
        };
        let output = launch_once(&reference, &advertisement, &inputs, [3, 7], &attributes)
            .unwrap_or_else(|error| panic!("{fixture:?}: {error}"))
            .output;
        // silu(1) * 1, and a row of ones normalized, then scaled by its weight.
        let expected = match fixture {
            Fixture::SiluMul => 1.0 / (1.0 + (-1.0_f32).exp()),
            Fixture::RmsNorm => 3.0,
        };
        assert!(
            evaluate_differential(&compare(&output, &[expected; 21]), &tolerance(fixture)).is_ok(),
            "{fixture:?}: {output:?}"
        );
    }
}

/// A Provider that prepares and cannot launch: the bench goes through every
/// shape, releases each kernel and reports the failure as a mismatch.
#[test]
fn a_kernel_that_does_not_launch_is_not_qualified() {
    let provider = PreparesOnly::new(Arc::new(ReferenceCpuProvider::new()));
    let target = cpu_target(provider.inner.as_ref());
    for fixture in Fixture::ALL {
        let measured = qualify(
            &provider,
            &ReferenceCpuProvider::new(),
            fixture,
            b"cubin",
            &target,
            [1, 64],
            &ephemeral_key(),
        );
        assert!(!measured.outcome.error_behavior_match, "{fixture:?}");
    }
}
