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
//! acts on a ranking, so the Runtime must not change any token by it.

use crate::tests_gguf_loading_e2e::{TinyExperts, write_tiny_gguf_bundle_shaped};
use magnetar_integration_resident_provider::expert_ranking::{LoadStep, PopularityProvider};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionIngestionResult, ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::{
    ComponentDigest, ExpertRankingHandoff, ExpertRankingOutcome, ExpertRankingRejection,
    ModelArtifactSource, ProductionLoadedModel, PromptInput, Provider, ReferenceCpuProvider,
    production_model_fixture, registered_component_expert_priors_invocations,
};
use std::fs;
use std::sync::Arc;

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
    assert_eq!(offers.rankings(), std::slice::from_ref(&kept));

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
        steps.recorded(),
        [LoadStep::Quota, LoadStep::Weights, LoadStep::Offer]
    );
}

/// Tasks 3.3 and 3.4: the Runtime does not change tokens whatever became of the
/// ranking: ignored, taken or refused by the Provider, dropped by the Runtime, or
/// never served. It is a claim about the Runtime alone: no Provider here acts on a
/// ranking, so it says nothing of a Provider that does, which shows its own tokens
/// with its own tests. Only a valid ranking reaches a Provider, and only one that
/// declares it can use it.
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
        assert_eq!(offers.rankings().len(), 1);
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
        assert!(offers.rankings().is_empty(), "{case}");
        assert_eq!(serve(&mut without), tokens, "{case}");
    }
}

/// Task 3.3: a Provider whose offer panics costs the hint and not the load. The
/// load goes on, the offer is kept as refused, and the tokens are the same.
#[test]
fn a_provider_that_panics_on_the_ranking_does_not_stop_the_load() {
    let model = ranked_model();
    let served = component("tokens, a panicking Provider", Served::Ranking);

    let mut ignored = load(&model, &served, Arc::new(ReferenceCpuProvider::new()));
    let tokens = serve(&mut ignored);

    let (provider, offers) = PopularityProvider::panicking();
    let mut panicked = load(&model, &served, provider);
    assert_eq!(offers.rankings().len(), 1);
    let ExpertRankingHandoff::Refused(reason) = panicked.expert_ranking_handoff() else {
        panic!(
            "the Provider panicked, got {:?}",
            panicked.expert_ranking_handoff()
        );
    };
    assert!(reason.contains("panicked"), "{reason}");
    assert_eq!(serve(&mut panicked), tokens);
}

/// Task 3.2: a Component compiled against a contract without `expert-priors` is
/// not asked for one, at load or later. An outcome of `NotServed` alone would not
/// say so, a Component that has the export and returns none ends the same way;
/// the count does. This uses the retained real Llama 1.8.0 binary explicitly:
/// the current `llama-real` fixture is 1.21.0 and does export `expert-priors`.
#[test]
fn a_component_of_an_earlier_contract_is_never_asked() {
    let model = tiny_model("llama", 1, None);
    let path = format!(
        "{}/../../magnetar-runtime/fixtures/components/llama-1.8.0.component.wasm",
        env!("CARGO_MANIFEST_DIR")
    );
    let bytes = fs::read(&path).expect("the retained Llama 1.8.0 Component is readable");
    let manifest = fs::read(format!("{path}.magnetar-component.yaml"))
        .expect("the retained Llama 1.8.0 manifest is readable");
    let component = ComponentDigest::sha256(&bytes);
    let trust = magnetar_runtime::ComponentTrustStore::default().trust_digest(&component.value);
    magnetar_runtime::register_inference_component_artifact(bytes, manifest, &trust)
        .expect("the retained Llama 1.8.0 Component registers");
    let (provider, offers) = PopularityProvider::new(false);
    let mut loaded = load(&model, &component, provider);
    serve(&mut loaded);
    assert_eq!(*loaded.expert_ranking(), ExpertRankingOutcome::NotServed);
    assert_eq!(invocations(&component), 0);
    assert!(offers.rankings().is_empty());
}
