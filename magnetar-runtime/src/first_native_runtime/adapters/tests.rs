//! Adapters over the real Qwen Component on the Reference CPU.

use super::super::production::*;
use super::super::session_steps::greedy_token_from_logits;
use super::super::tests::*;
use super::*;
use crate::adapter::{
    AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, AdapterTargetModule,
    AdapterTargetModuleRole, AdapterTrustStatus,
};
use std::collections::BTreeMap;

/// Two layers of eight query heads' worth of width, enough for an adapter to
/// change the answer.
fn parts() -> (E2eFixture, ProductionIntegrationPayloadSource) {
    let architecture = first_native_architecture_metadata(32, 2, 2, 1, 16, 48, 258, 64);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(16));
    config.hidden_activation = Some("silu".into());
    production_shaped_fixture(config)
}

fn load(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
) -> ProductionLoadedModel {
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &ComponentTrustStore::default()
            .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value),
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

fn slots(max_slots: usize) -> AdapterSlotPoolConfig {
    AdapterSlotPoolConfig {
        max_slots,
        adapter_byte_budget: None,
    }
}

fn adapted_model(max_slots: usize) -> ProductionLoadedModel {
    let mut model = load(parts());
    model.enable_adapters(slots(max_slots)).expect("slots");
    model
}

pub(in crate::first_native_runtime) fn adapter_id(nibble: char) -> AdapterArtifactId {
    AdapterArtifactId::new(
        AdapterName::new("lora-a").expect("name is valid"),
        AdapterRevision::new("r1").expect("revision is valid"),
        AdapterDigest::parse(format!("sha256:{}", nibble.to_string().repeat(64)))
            .expect("digest is valid"),
    )
}

const RANK: u32 = 2;
const ALPHA: u32 = 6;

/// A LoRA adapter over every projection of `model` that `targeted` keeps, its
/// values drawn from `nibble`.
pub(in crate::first_native_runtime) fn lora(
    model: &mut ProductionLoadedModel,
    nibble: char,
    targeted: impl Fn(&str) -> bool,
) -> LoraAdapter {
    let mut state = u64::from(nibble).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut matrix = |shape: [u64; 2]| {
        let values = (0..shape[0] * shape[1]).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1 << 24) as f32 - 0.5
        });
        HostTensor::new(shape, values.collect::<Vec<_>>()).expect("a matrix")
    };
    let rank = u64::from(RANK);
    let weights: BTreeMap<_, _> = model
        .adaptable_weights()
        .expect("projections")
        .into_iter()
        .filter(|(name, _)| targeted(name))
        .map(|(name, [inputs, outputs])| {
            let [a, b] = [[rank, inputs], [outputs, rank]].map(&mut matrix);
            (name, LoraWeights { a, b })
        })
        .collect();
    let modules: BTreeSet<_> = weights
        .keys()
        .filter_map(|name| name.rsplit('.').next())
        .collect();
    let targets = modules
        .into_iter()
        .map(|module| AdapterTargetModule {
            name: module.to_owned(),
            role: AdapterTargetModuleRole::Other,
            layer_selector: None,
            expected_shape: Vec::new(),
        })
        .collect();
    LoraAdapter {
        artifact: AdapterArtifact {
            id: adapter_id(nibble),
            method: AdapterMethod::Lora,
            base_model: model.adapter_base().expect("a base"),
            targets,
            storage_dtype: ModelDType::F32,
            compute_dtype: None,
            rank: Some(RANK),
            alpha: Some(ALPHA),
            tensors: Vec::new(),
            quantization: None,
            required_capabilities: Vec::new(),
            license: None,
            provenance: None,
            trust: AdapterTrustStatus::Trusted,
        },
        weights,
    }
}

/// Registers an adapter over every projection of `model`, in slots of its own
/// if it has none, and returns the set requests name it by.
pub(in crate::first_native_runtime) fn register(
    model: &mut ProductionLoadedModel,
    nibble: char,
) -> AdapterSetId {
    let instance = model.instance.clone();
    if model
        .runtime
        .model_instances()
        .adapter_slots(&instance)
        .is_none()
    {
        model.enable_adapters(slots(2)).expect("slots");
    }
    let adapter = lora(model, nibble, |_| true);
    model.register_adapter(adapter).expect("registers")
}

/// The model whose weights are the base's plus what `adapter` adds to them.
fn merged(adapter: &LoraAdapter) -> ProductionLoadedModel {
    let (fixture, mut payloads) = parts();
    let scale = ALPHA as f32 / RANK as f32;
    for (name, LoraWeights { a, b }) in &adapter.weights {
        let bytes = payloads.bytes_by_name.get_mut(name).expect("a weight");
        let [inputs, outputs] = [a.shape[1] as usize, b.shape[0] as usize];
        assert_eq!(bytes.len(), inputs * outputs * 4, "{name}");
        for (at, value) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (input, output) = (at / outputs, at % outputs);
            let added: f32 = (0..RANK as usize)
                .map(|k| a.data[k * inputs + input] * b.data[output * RANK as usize + k])
                .sum();
            *value = (f32::from_le_bytes(*value) + scale * added).to_le_bytes();
        }
    }
    load((fixture, payloads))
}

const PROMPT: &str = "The quick brown fox";

fn begin(
    model: &mut ProductionLoadedModel,
    set: Option<&AdapterSetId>,
) -> Result<FirstNativeStepSession, InferenceApiError> {
    model.begin_step_session_under(PromptInput::PlainText(PROMPT.into()), 6, None, set)
}

/// The logits of the prompt and of five decode steps, committing `tokens`
/// when given, else the greedy ones.
fn answer(model: &mut ProductionLoadedModel, set: Option<&AdapterSetId>) -> Vec<Vec<f32>> {
    let mut session = begin(model, set).expect("a session");
    let mut logits = vec![model.step_prefill(&mut session).expect("prefill")];
    for _ in 0..5 {
        let token = greedy_token_from_logits(logits.last().expect("logits")).expect("a token");
        model.step_commit(&mut session, token).expect("commit");
        logits.push(model.step_decode(&mut session).expect("decode"));
    }
    model.step_cancel(&mut session).expect("ends");
    logits
}

fn farthest(left: &[Vec<f32>], right: &[Vec<f32>]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .flatten()
        .zip(right.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn weights_on_device(model: &ProductionLoadedModel) -> usize {
    let instance = model
        .runtime
        .model_instance(&model.instance)
        .expect("an instance");
    let bindings = &instance.definition.resource_bindings;
    assert_eq!(bindings.weights.len(), bindings.memory_allocations.len());
    bindings.weights.len()
}

/// A projection computes `W x + (alpha / rank) B (A x)`: the adapted model
/// answers as one whose weights hold the sum, in the prompt and in every step.
#[test]
fn an_adapted_model_answers_as_one_with_the_adapter_merged_into_its_weights() {
    let mut model = adapted_model(1);
    let base = answer(&mut model, None);
    for (nibble, targeted) in [
        ('a', (|_| true) as fn(&str) -> bool),
        ('b', |name| {
            name.ends_with("q_proj") || name.ends_with("v_proj")
        }),
        ('c', |name| name == "layers.1.mlp.down_proj"),
    ] {
        let adapter = lora(&mut model, nibble, targeted);
        let expected = answer(&mut merged(&adapter), None);
        let set = model.register_adapter(adapter).expect("registers");
        let adapted = answer(&mut model, Some(&set));
        let error = farthest(&adapted, &expected);
        assert!(error < 1e-3, "{nibble}: {error}");
        assert!(
            farthest(&adapted, &base) > 100.0 * error.max(1e-4),
            "{nibble}"
        );
    }
    assert_eq!(
        answer(&mut model, None),
        base,
        "the base weights are as they were"
    );
}

/// Sessions of the base model and of two adapters, one step of each in turn,
/// answer bit for bit as each does alone.
#[test]
fn sessions_of_several_adapters_run_side_by_side() {
    let mut model = adapted_model(2);
    let [a, b] = ['a', 'b'].map(|nibble| register(&mut model, nibble));
    let sets = [None, Some(&a), Some(&b), Some(&a)];
    let alone = sets.map(|set| answer(&mut model, set));

    let mut sessions = sets.map(|set| begin(&mut model, set).expect("a session"));
    let mut logits = sessions
        .each_mut()
        .map(|session| vec![model.step_prefill(session).expect("prefill")]);
    for _ in 0..5 {
        for (session, logits) in sessions.iter_mut().zip(&mut logits) {
            let last = logits.last().expect("logits");
            let token = greedy_token_from_logits(last).expect("a token");
            model.step_commit(session, token).expect("commit");
            logits.push(model.step_decode(session).expect("decode"));
        }
    }
    assert_eq!(logits, alone);
    assert_ne!(alone[1], alone[2]);
    for session in &mut sessions {
        model.step_cancel(session).expect("ends");
    }
}

/// An idle adapter leaves its slot, and its weights the Device, when another
/// is asked for; asked for again, it answers as before.
#[test]
fn an_idle_adapter_gives_its_slot_up_and_comes_back() {
    let mut model = adapted_model(1);
    let base = weights_on_device(&model);
    let [a, b] = ['a', 'b'].map(|nibble| register(&mut model, nibble));
    assert_eq!(weights_on_device(&model), base, "nothing is placed yet");
    let first = answer(&mut model, Some(&a));
    let with_one = weights_on_device(&model);
    assert!(with_one > base);

    let other = answer(&mut model, Some(&b));
    assert_eq!(weights_on_device(&model), with_one);
    assert_eq!(answer(&mut model, Some(&a)), first);
    assert_eq!(answer(&mut model, Some(&b)), other);

    for set in [&a, &b] {
        model.unregister_adapter(set).expect("idle");
    }
    assert_eq!(weights_on_device(&model), base);
    assert_eq!(model.registered_adapters().count(), 0);
}

/// A slot is not taken from a running session: a request for another adapter
/// is refused, and leaves nothing behind.
#[test]
fn an_adapter_in_use_keeps_its_slot() {
    let mut model = adapted_model(1);
    let [a, b] = ['a', 'b'].map(|nibble| register(&mut model, nibble));
    let expected = answer(&mut model, Some(&a));
    let mut held = begin(&mut model, Some(&a)).expect("a session");
    let logits = model.step_prefill(&mut held).expect("prefill");
    let sessions = model.runtime.sessions().count();

    for _ in 0..3 {
        let refused = begin(&mut model, Some(&b)).map(|_| ());
        assert!(
            matches!(
                refused,
                Err(InferenceApiError::AdapterActivationFailed { .. })
            ),
            "{refused:?}"
        );
    }
    assert_eq!(model.runtime.sessions().count(), sessions);
    assert!(model.unregister_adapter(&a).is_err(), "a session holds it");

    let token = greedy_token_from_logits(&logits).expect("a token");
    model.step_commit(&mut held, token).expect("commit");
    let next = model.step_decode(&mut held).expect("decode");
    assert_eq!([logits, next], expected[..2]);
    model.step_cancel(&mut held).expect("cancel");
    begin(&mut model, Some(&b)).expect("the slot is free");
}

/// Every end of a request gives its lease back.
#[test]
fn a_finished_request_holds_no_adapter() {
    let mut model = adapted_model(1);
    let set = register(&mut model, 'a');
    let request = |scope: Option<&str>| {
        let mut parameters = GenerationParameters::greedy().with_adapter_set(set.clone());
        parameters.prefix_scope = scope.map(str::to_owned);
        ProductionGenerationRequest {
            prompt: PromptInput::PlainText(PROMPT.into()),
            parameters,
            stop_conditions: StopConditions::default(),
            max_new_tokens: Some(3),
            max_generation_millis: None,
        }
    };
    let expected: Vec<_> = answer(&mut model, Some(&set))[..3]
        .iter()
        .map(|logits| greedy_token_from_logits(logits).expect("a token"))
        .collect();
    for scope in [None, Some("tenant")] {
        let output = model
            .generate(request(scope), None)
            .expect("generates")
            .result
            .output;
        assert_eq!(output.generated_token_ids, expected);
        assert!(model.adapters.leases.is_empty());
    }
    let mut too_long = request(None);
    too_long.max_new_tokens = Some(10_000);
    assert!(model.generate(too_long, None).is_err());
    assert!(model.adapters.leases.is_empty());
    model.unregister_adapter(&set).expect("idle");
}

/// A request never runs on the base model in place of the adapter it names.
#[test]
fn a_request_for_an_unknown_adapter_is_refused() {
    let unknown = AdapterSetId::from_adapters([adapter_id('f')]);
    for mut model in [load(parts()), adapted_model(1)] {
        let refused = begin(&mut model, Some(&unknown)).map(|_| ());
        assert!(
            matches!(
                refused,
                Err(InferenceApiError::AdapterActivationFailed { .. })
            ),
            "{refused:?}"
        );
        let none = AdapterSetId::empty();
        begin(&mut model, Some(&none)).expect("no adapter is the base model");
    }
}

/// What the model cannot apply whole is refused when it is registered, before
/// anything reaches the Device.
#[test]
fn an_adapter_the_model_cannot_apply_is_not_registered() {
    let mut model = load(parts());
    let whole = lora(&mut model, 'a', |_| true);
    let refused = model.register_adapter(whole.clone());
    assert!(refused.is_err(), "no slots yet");
    model.enable_adapters(slots(1)).expect("slots");
    assert!(model.enable_adapters(slots(1)).is_err(), "once a model");
    let base = weights_on_device(&model);

    let name = "layers.0.self_attn.q_proj".to_owned();
    let changes: [(&str, Box<dyn Fn(&mut LoraAdapter)>); 9] = [
        (
            "another model",
            Box::new(|adapter| {
                adapter.artifact.base_model.model_name = ModelName::new("other").unwrap();
            }),
        ),
        (
            "another width",
            Box::new(|adapter| {
                adapter.artifact.base_model.architecture.hidden_size = Some(1);
            }),
        ),
        (
            "another method",
            Box::new(|adapter| adapter.artifact.method = AdapterMethod::Ia3),
        ),
        (
            "untrusted",
            Box::new(|adapter| {
                adapter.artifact.trust = AdapterTrustStatus::Untrusted;
            }),
        ),
        ("no weights", Box::new(|adapter| adapter.weights.clear())),
        (
            "a weight no target names",
            Box::new(|adapter| {
                adapter
                    .artifact
                    .targets
                    .retain(|target| target.name != "q_proj");
            }),
        ),
        (
            "a weight the model lacks",
            Box::new({
                let name = name.clone();
                move |adapter| {
                    let weights = adapter.weights.remove(&name).expect("a weight");
                    adapter
                        .weights
                        .insert("layers.9.self_attn.q_proj".into(), weights);
                }
            }),
        ),
        (
            "another rank",
            Box::new(|adapter| adapter.artifact.rank = Some(RANK + 1)),
        ),
        (
            "matrices the wrong way round",
            Box::new({
                let name = name.clone();
                move |adapter| {
                    let weights = adapter.weights.get_mut(&name).expect("a weight");
                    std::mem::swap(&mut weights.a, &mut weights.b);
                }
            }),
        ),
    ];
    for (what, change) in changes {
        let mut adapter = whole.clone();
        change(&mut adapter);
        assert!(model.register_adapter(adapter).is_err(), "{what}");
    }
    assert_eq!(model.registered_adapters().count(), 0);
    assert_eq!(weights_on_device(&model), base);

    model.register_adapter(whole.clone()).expect("registers");
    assert!(model.register_adapter(whole).is_err(), "once");
}

/// An adapter without `alpha` is applied as it is.
#[test]
fn no_alpha_is_a_scale_of_one() {
    let mut model = adapted_model(2);
    let mut plain = lora(&mut model, 'a', |_| true);
    let mut scaled = plain.clone();
    plain.artifact.alpha = None;
    scaled.artifact.id = adapter_id('b');
    scaled.artifact.alpha = Some(RANK);
    let [plain, scaled] = [plain, scaled].map(|adapter| {
        let set = model.register_adapter(adapter).expect("registers");
        answer(&mut model, Some(&set))
    });
    assert_eq!(plain, scaled);
}
