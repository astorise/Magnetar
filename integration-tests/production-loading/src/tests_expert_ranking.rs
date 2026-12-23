//! The expert ranking on the production path
//! (`serve-expert-popularity-from-components`, tasks 3.2 to 3.5): a model of a
//! shape the real Qwen Component ranks (40 layers of 256 experts, tiny in every
//! other dimension) loaded and served through the entry points an embedder uses.
//!
//! Each case registers the checked-in Component under a digest of its own, so
//! that its count of `expert-priors` invocations is that case's alone: the bytes
//! with an unused custom section, or with the header of the bundled ranking
//! changed so that the Component serves a ranking the Runtime must drop, or none.
//! The graphs the Component builds are the same in every case, and no Provider here
//! acts on a ranking, so the tokens must be the same too.

use crate::tests_gguf_loading_e2e::{TinyExperts, write_tiny_gguf_bundle_shaped};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_provider_api::HostMemoryQuota;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionIngestionResult, ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{
    ComponentDigest, ExpertRanking, ExpertRankingHandoff, ExpertRankingOutcome,
    ExpertRankingRejection, HostTensor, ModelArtifactSource, ProductionLoadedModel, PromptInput,
    Provider, ProviderCancellationOutcome, ProviderExecutionApi, ProviderExecutionError,
    ProviderExecutionHandle, ProviderExecutionRequest, ProviderExecutionResult,
    ProviderExecutionStatus, ProviderExpertPopularityApi, ReferenceCpuProvider, TensorResourceId,
    TensorValue, production_model_fixture, registered_component_expert_priors_invocations,
};
use std::fs;
use std::sync::{Arc, Mutex};

/// The shape of one of the three rankings the Component bundles.
const LAYERS: u32 = 40;
const EXPERTS: u32 = 256;

/// A tiny model of that shape, written and ingested.
struct Model {
    ingested: ProductionIngestionResult,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    /// Outlives the ingestion that reads from it.
    _dir: tempfile::TempDir,
}

fn ranked_model() -> Model {
    tiny_model(
        "qwen2moe",
        u64::from(LAYERS),
        Some(TinyExperts {
            count: u64::from(EXPERTS),
            used: 2,
            copies_of_the_dense_mlp: false,
        }),
    )
}

fn tiny_model(architecture: &str, layers: u64, experts: Option<TinyExperts>) -> Model {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_gguf_bundle_shaped(dir.path(), architecture, layers, experts);
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.path().to_path_buf()),
        dir.path().to_path_buf(),
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("the tiny GGUF file ingests");
    let tokenizer = magnetar_loader_gguf::load_gguf_tokenizer(&source, "tiny", None)
        .expect("the tokenizer builds");
    Model {
        ingested,
        tokenizer: Arc::new(tokenizer),
        _dir: dir,
    }
}

/// What a case's Component serves for the model's shape.
#[derive(Clone, Copy)]
enum Served {
    /// The bundled ranking.
    Ranking,
    /// The bundled ranking, declared for 41 layers.
    AnotherShape,
    /// Nothing: the Component refuses its own file.
    Nothing,
}

/// Registers the checked-in Qwen Component, changed as `served` says, under a
/// digest that carries `case`'s name.
fn component(case: &str, served: Served) -> ComponentDigest {
    let path = format!(
        "{}/../../magnetar-runtime/fixtures/components/qwen-real.component.wasm",
        env!("CARGO_MANIFEST_DIR")
    );
    let original = fs::read(&path).expect("checked-in real Qwen Component is readable");
    let mut bytes = original.clone();
    // The bundled file's own header: the magic, version 1, 40 layers, 256
    // experts, 10,240 slots and pairs.
    let header: Vec<u8> = b"STRP"
        .iter()
        .copied()
        .chain(
            [1, LAYERS, EXPERTS, LAYERS * EXPERTS, LAYERS * EXPERTS]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        )
        .collect();
    let at = bytes
        .windows(header.len())
        .position(|window| window == header)
        .expect("the Component bundles the ranking of this shape");
    match served {
        Served::Ranking => {}
        Served::AnotherShape => {
            bytes[at + 8..at + 12].copy_from_slice(&(LAYERS + 1).to_le_bytes());
        }
        Served::Nothing => bytes[at..at + 4].copy_from_slice(b"none"),
    }
    // A custom section (id 0) is no part of what the Component does.
    let name = format!("expert-ranking-test {case}");
    assert!(
        name.len() < 127,
        "the section's lengths fit one LEB128 byte"
    );
    bytes.extend([0, name.len() as u8 + 1, name.len() as u8]);
    bytes.extend(name.as_bytes());

    let digest = ComponentDigest::sha256(&bytes);
    let manifest = fs::read_to_string(format!("{path}.magnetar-component.yaml"))
        .expect("checked-in real Qwen Component manifest is readable")
        .replace(&ComponentDigest::sha256(&original).value, &digest.value);
    let trust = magnetar_runtime::ComponentTrustStore::default().trust_digest(&digest.value);
    magnetar_runtime::register_inference_component_artifact(bytes, manifest.into_bytes(), &trust)
        .expect("the changed Component registers")
        .digest
}

/// The Reference CPU Provider with an expert popularity API that keeps what it
/// is offered and then answers as it was told to.
struct PopularityProvider {
    inner: ReferenceCpuProvider,
    offers: Arc<Offers>,
    /// Stands in for the inner execution API while a load is recorded.
    recorder: Option<Arc<LoadRecorder>>,
}

struct Offers {
    refuse: bool,
    rankings: Mutex<Vec<ExpertRanking>>,
    steps: LoadSteps,
}

/// What a load did with the Provider, in order; a step repeated at once counts
/// once.
#[derive(Clone, Default)]
struct LoadSteps(Arc<Mutex<Vec<LoadStep>>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadStep {
    Quota,
    Weights,
    Offer,
}

impl LoadSteps {
    fn record(&self, step: LoadStep) {
        let mut steps = self.0.lock().unwrap();
        if steps.last() != Some(&step) {
            steps.push(step);
        }
    }
}

impl ProviderExpertPopularityApi for Offers {
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Offer);
        self.rankings.lock().unwrap().push(ranking.clone());
        if self.refuse {
            return Err(ProviderExecutionError::new(
                magnetar_runtime::ProviderExecutionErrorCode::UnsupportedOperation,
                magnetar_runtime::ProviderExecutionPhase::Submit,
                magnetar_runtime::ProviderBinding::new("popularity"),
                None,
                "no cache to seed",
            ));
        }
        Ok(())
    }
}

impl PopularityProvider {
    fn new(refuse: bool) -> (Arc<Self>, Arc<Offers>) {
        let offers = Arc::new(Offers {
            refuse,
            rankings: Mutex::new(Vec::new()),
            steps: LoadSteps::default(),
        });
        let provider = Arc::new(Self {
            inner: ReferenceCpuProvider::new(),
            offers: offers.clone(),
            recorder: None,
        });
        (provider, offers)
    }

    /// A Provider that records its load and can serve no request.
    fn recording() -> (Arc<Self>, LoadSteps) {
        let inner = ReferenceCpuProvider::new();
        let steps = LoadSteps::default();
        let recorder = LoadRecorder {
            inner: inner.execution_api().expect("the Reference CPU executes"),
            steps: steps.clone(),
        };
        let provider = Arc::new(Self {
            inner,
            offers: Arc::new(Offers {
                refuse: false,
                rankings: Mutex::new(Vec::new()),
                steps: steps.clone(),
            }),
            recorder: Some(Arc::new(recorder)),
        });
        (provider, steps)
    }
}

/// The Reference CPU's execution API, recording the quota and the weight writes.
/// It passes on what a load calls and leaves the Kernels to the default, which
/// refuses them.
struct LoadRecorder {
    inner: Arc<dyn ProviderExecutionApi>,
    steps: LoadSteps,
}

impl ProviderExecutionApi for LoadRecorder {
    fn apply_host_memory_quota(
        &self,
        quota: &HostMemoryQuota,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Quota);
        self.inner.apply_host_memory_quota(quota)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Weights);
        self.inner.write_tensor(id, tensor)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Weights);
        self.inner.write_tensor_value(id, value)
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.inner.read_tensor(id)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.inner.read_tensor_value(id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.inner.resident_shape(id)
    }

    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.inner.submit(request)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        self.inner.status(handle)
    }

    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        self.inner.cancel(handle)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.inner.complete(handle)
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.inner.release(handle)
    }
}

impl Provider for PopularityProvider {
    fn metadata(&self) -> magnetar_runtime::ProviderMetadata {
        self.inner.metadata()
    }

    fn register(
        &self,
        registry: &mut magnetar_runtime::ProviderRegistry,
    ) -> Result<(), magnetar_runtime::ProviderError> {
        self.inner.register(registry)
    }

    fn devices(&self) -> Vec<Arc<dyn magnetar_runtime::Device>> {
        self.inner.devices()
    }

    fn kernel_advertisements(&self) -> Vec<magnetar_runtime::KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        match &self.recorder {
            Some(recorder) => Some(recorder.clone()),
            None => self.inner.execution_api(),
        }
    }

    fn expert_popularity_api(&self) -> Option<Arc<dyn ProviderExpertPopularityApi>> {
        Some(self.offers.clone())
    }
}

fn load(
    model: &Model,
    component: &ComponentDigest,
    provider: Arc<dyn Provider>,
) -> ProductionLoadedModel {
    let fixture = production_model_fixture(
        model.ingested.manifest.clone(),
        model.tokenizer.metadata().clone(),
        model.tokenizer.clone(),
    )
    .expect("the production fixture builds");
    ProductionLoadedModel::load_with_component(
        fixture,
        model.ingested.payload_source.as_ref(),
        ModelTrustStore::default().trust_digest(model.ingested.manifest.id.digest.value.clone()),
        provider,
        Some(component.clone()),
    )
    .expect("the model loads whatever its Component's ranking is")
}

/// The tokens of three requests with prompts of different lengths.
fn serve(model: &mut ProductionLoadedModel) -> Vec<Vec<u32>> {
    [vec![2, 3], vec![5, 7, 9], vec![4]]
        .into_iter()
        .map(|prompt| {
            model
                .generate(
                    magnetar_runtime::ProductionGenerationRequest {
                        prompt: PromptInput::TokenIds(prompt),
                        parameters: magnetar_runtime::GenerationParameters::greedy(),
                        stop_conditions: magnetar_runtime::StopConditions::default(),
                        max_new_tokens: Some(3),
                        max_generation_millis: None,
                    },
                    None,
                )
                .expect("generation succeeds")
                .result
                .output
                .generated_token_ids
        })
        .collect()
}

fn invocations(component: &ComponentDigest) -> u64 {
    registered_component_expert_priors_invocations(component).unwrap()
}

/// Task 3.5: one `expert-priors` invocation for a Model Instance, at load, not
/// one for each request, and the same validated ranking kept and offered to the
/// Provider once. Without the ask in `ProductionLoadedModel`'s load the count is
/// zero, and without the kept field or the offer the comparisons fail.
#[test]
fn a_model_instance_asks_for_its_ranking_once_and_keeps_it() {
    let model = ranked_model();
    let component = component("asked once", Served::Ranking);
    assert_eq!(invocations(&component), 0);

    let (provider, offers) = PopularityProvider::new(false);
    let mut loaded = load(&model, &component, provider);
    assert_eq!(invocations(&component), 1);
    let kept = loaded
        .expert_ranking()
        .ranking()
        .expect("the Component ranks a model of this shape")
        .clone();
    assert_eq!((kept.layers(), kept.experts_per_layer()), (LAYERS, EXPERTS));
    assert_eq!(kept.len(), (LAYERS * EXPERTS) as usize);
    assert_eq!(
        *loaded.expert_ranking_handoff(),
        ExpertRankingHandoff::Taken
    );

    serve(&mut loaded);
    assert_eq!(invocations(&component), 1, "a request asked again");
    assert_eq!(loaded.expert_ranking().ranking(), Some(&kept));
    assert_eq!(
        *offers.rankings.lock().unwrap(),
        std::slice::from_ref(&kept)
    );

    // Another instance of the same Component asks for itself.
    let second = load(&model, &component, Arc::new(ReferenceCpuProvider::new()));
    assert_eq!(invocations(&component), 2);
    assert_eq!(second.expert_ranking().ranking(), Some(&kept));
}

/// Task 3.3: the Provider has its host memory quota and holds the weights when it
/// is offered the ranking. The load returns after the offer, so no request can
/// have run.
#[test]
fn the_ranking_is_offered_after_the_quota_and_the_weights() {
    let model = ranked_model();
    let component = component("offered last", Served::Ranking);
    let (provider, steps) = PopularityProvider::recording();
    let loaded = load(&model, &component, provider);
    assert_eq!(
        *loaded.expert_ranking_handoff(),
        ExpertRankingHandoff::Taken
    );
    assert_eq!(
        *steps.0.lock().unwrap(),
        [LoadStep::Quota, LoadStep::Weights, LoadStep::Offer]
    );
}

/// Tasks 3.3 and 3.4: the Runtime serves the same tokens whatever became of the
/// ranking: ignored, taken or refused by the Provider, dropped by the Runtime, or
/// never served. No Provider here acts on a ranking, so this says nothing of one
/// that does: such a Provider shows it with its own tests. Only a valid ranking
/// reaches a Provider, and only one that declares it can use it.
#[test]
fn the_runtime_serves_the_same_tokens_whatever_became_of_the_ranking() {
    let model = ranked_model();
    let served = component("tokens, a ranking", Served::Ranking);

    let mut ignored = load(&model, &served, Arc::new(ReferenceCpuProvider::new()));
    assert!(ignored.expert_ranking().ranking().is_some());
    assert_eq!(
        *ignored.expert_ranking_handoff(),
        ExpertRankingHandoff::NotAccepted
    );
    let tokens = serve(&mut ignored);

    for refuse in [false, true] {
        let (provider, offers) = PopularityProvider::new(refuse);
        let mut offered = load(&model, &served, provider);
        assert_eq!(offers.rankings.lock().unwrap().len(), 1);
        assert_eq!(
            matches!(
                offered.expert_ranking_handoff(),
                ExpertRankingHandoff::Refused(_)
            ),
            refuse
        );
        assert_eq!(serve(&mut offered), tokens, "refused: {refuse}");
    }

    for (case, serves, outcome) in [
        (
            "tokens, another shape",
            Served::AnotherShape,
            ExpertRankingOutcome::Dropped(ExpertRankingRejection::ShapeMismatch {
                declared: (LAYERS + 1, EXPERTS),
                expected: (LAYERS, EXPERTS),
            }),
        ),
        (
            "tokens, none",
            Served::Nothing,
            ExpertRankingOutcome::NotServed,
        ),
    ] {
        let (provider, offers) = PopularityProvider::new(false);
        let mut without = load(&model, &component(case, serves), provider);
        assert_eq!(*without.expert_ranking(), outcome, "{case}");
        assert_eq!(
            *without.expert_ranking_handoff(),
            ExpertRankingHandoff::NoRanking,
            "{case}"
        );
        assert!(offers.rankings.lock().unwrap().is_empty(), "{case}");
        assert_eq!(serve(&mut without), tokens, "{case}");
    }
}

/// Task 3.2: a Component compiled against a contract without `expert-priors` is
/// not asked for one, at load or later. An outcome of `NotServed` alone would not
/// say so, a Component that has the export and returns none ends the same way;
/// the count does.
#[test]
fn a_component_of_an_earlier_contract_is_never_asked() {
    let model = tiny_model("llama", 1, None);
    let component = crate::test_support::real_component_for_architecture_family(
        &model.ingested.manifest.architecture.family,
    );
    let (provider, offers) = PopularityProvider::new(false);
    let mut loaded = load(&model, &component, provider);
    serve(&mut loaded);
    assert_eq!(*loaded.expert_ranking(), ExpertRankingOutcome::NotServed);
    assert_eq!(invocations(&component), 0);
    assert!(offers.rankings.lock().unwrap().is_empty());
}
