//! Unit tests for the parent module.
//!
//! Shared mock executors and fixtures live in `first_native_runtime/tests.rs`.

use super::super::tests::*;
use super::*;

#[test]
fn e2e_fixture_model_passes_validation() {
    let fixture = e2e_fixture().expect("fixture builds and validates");
    fixture.manifest.validate().expect("manifest re-validates");
    assert_eq!(
        fixture.identity.implementation,
        ModelComponentImplementationKind::WebAssemblyComponent
    );
    assert_eq!(
        fixture.config.architecture.vocabulary_size,
        E2E_FIXTURE_VOCAB
    );
    assert_eq!(fixture.config.architecture.hidden_size, E2E_FIXTURE_HIDDEN);
    assert_eq!(fixture.config.architecture.layer_count, E2E_FIXTURE_LAYERS);
}

#[test]
fn e2e_fixture_weight_digest_is_stable() {
    let fixture = e2e_fixture().expect("fixture builds");
    let digest = e2e_fixture_weight_digest(&fixture.weights);
    assert_eq!(digest, E2E_FIXTURE_WEIGHT_DIGEST);
    assert_eq!(digest, e2e_fixture_weight_digest(&fixture.weights));
}

#[test]
fn e2e_eos_token_stops_generation() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_eos_token_stops_generation(&fixture).expect("EOS stop is honored");
}

/// GitHub issue "A Model Instance stuck in Loading cannot currently be
/// unloaded or canceled": proves the existing `fail_instance` +
/// `unload_model_instance` combination already provides a real, working
/// cancellation path for an instance that was created but never (or only
/// partially) materialized -- `ModelInstance::fail`/`invalidate`
/// unconditionally set lifecycle to `Failed`/`Invalid` regardless of the
/// instance's current state (they do not go through
/// `allows_transition_to` at all), and `(Failed, Unloading)` is already a
/// valid transition `ModelInstanceManager::unload` already accepts. No new
/// lifecycle transition or unload entrypoint was needed.
#[test]
fn loading_instance_can_be_canceled_via_fail_then_unload() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_trusting_fixture(&fixture);
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(fixture.architecture_implementation.clone());
    let mut request = ModelLoadingRequest::new(
        ModelLoadingRequestId::new("e2e-fixture-load"),
        fixture.manifest.id.clone(),
    );
    request.quantization_policy = ModelQuantizationPolicy::RejectUnsupported;
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(request),
        &fixture.manifest,
    )
    .expect("loading succeeds");
    let instance = create_model_instance(
        &mut runtime,
        &loaded,
        fixture.architecture_implementation.clone(),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .expect("creation succeeds");
    // Never materialized: still Loading, exactly the stuck scenario this
    // issue describes.
    assert_eq!(
        runtime.model_instance(&instance).unwrap().lifecycle(),
        ModelInstanceLifecycleState::Loading
    );

    runtime
        .model_instances_mut()
        .fail_instance(
            &instance,
            ModelInstanceError::InternalModelInstance {
                reason: "abandoned before materialization".into(),
            },
        )
        .expect("fail_instance works from Loading");
    assert_eq!(
        runtime.model_instance(&instance).unwrap().lifecycle(),
        ModelInstanceLifecycleState::Failed
    );

    let report = runtime
        .unload_model_instance(&instance, ModelInstanceUnloadPolicy::DrainActiveUse)
        .expect("an instance that never materialized anything still unloads cleanly");
    assert!(report.released_weight_resources.is_empty());
    assert!(report.released_memory_allocations.is_empty());
    assert_eq!(
        runtime.model_instance(&instance).unwrap().lifecycle(),
        ModelInstanceLifecycleState::Unloaded
    );
}

/// `materialize-weights-from-real-model-artifact` task 3.1: proves the
/// real-artifact-bytes path (`e2e_fixture_weights_from_real_artifact`,
/// reading the checked-in `E2E_FIXTURE_SAFETENSORS_BYTES` at real offsets)
/// produces the exact same materialized tensors as the pre-existing
/// in-memory construction (`e2e_fixture_weights`) -- before
/// `bind_qwen_fixture_weights`'s production call site is allowed to switch
/// from one to the other. Equivalence proven, not assumed, matching this
/// session's own working pattern for prior real-Component/real-artifact
/// cutovers.
#[test]
fn e2e_fixture_real_artifact_weights_match_in_memory_weights() {
    let config = e2e_fixture_config();
    let in_memory = e2e_fixture_weights(&config).expect("in-memory fixture weights build");
    let from_real_artifact =
        e2e_fixture_weights_from_real_artifact(&config).expect("real-artifact weights materialize");

    assert_eq!(
        in_memory.keys().collect::<Vec<_>>(),
        from_real_artifact.keys().collect::<Vec<_>>(),
        "real-artifact and in-memory weight maps must cover the same tensor names"
    );
    for (name, expected_tensor) in &in_memory {
        let actual_tensor = &from_real_artifact[name];
        assert_eq!(
            actual_tensor.shape, expected_tensor.shape,
            "tensor '{name}' shape mismatch between real-artifact and in-memory paths"
        );
        assert_eq!(
            actual_tensor.data, expected_tensor.data,
            "tensor '{name}' data mismatch between real-artifact and in-memory paths"
        );
    }
}

#[test]
fn e2e_tensor_output_updates_readiness_without_raw_pointer() {
    let fixture = e2e_fixture().expect("fixture builds");
    let logits = e2e_forward(&fixture, &[1, 2]).expect("forward pass produces logits");
    assert_eq!(logits.len(), E2E_FIXTURE_VOCAB as usize);
    assert!(logits.iter().all(|value| value.is_finite()));
}

#[test]
fn e2e_resource_cleanup_after_generation_and_session_close() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_trusting_fixture(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).expect("loads");
    let report = unload_model_instance(
        &mut runtime,
        &instance,
        ModelInstanceUnloadPolicy::DrainActiveUse,
    )
    .expect("unload succeeds");
    assert!(!report.dangling_session_references);
}

#[test]
fn e2e_fixture_tokenizer_streams_decode_across_multiple_chunks() {
    let fixture = e2e_fixture().expect("fixture builds");
    let full = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::PlainText("hi!".into())),
        None,
    )
    .expect("tokenizes");
    assert!(full.token_ids.len() >= 2);

    let mut state = StreamingDecodeState::default();
    let mut decoded = String::new();
    for token_id in &full.token_ids {
        let output = fixture
            .tokenizer
            .streaming_decode(state, vec![*token_id], false)
            .expect("streaming decode step succeeds");
        decoded.push_str(&output.text);
        state = output.pending_partial_state.unwrap_or_default();
    }
    assert_eq!(decoded, "hi!");
}

#[test]
fn e2e_chat_message_prompt_without_formatter_is_policy_denied() {
    let fixture = e2e_fixture().expect("fixture builds");
    let messages = vec![ChatMessage::new("user", "hi")];
    let result = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::ChatMessages(messages)),
        None,
    );
    assert!(matches!(
        result,
        Err(InferenceApiError::PolicyDenied { .. })
    ));
}

/// Planned sampling (`keep-sampling-on-device`) on the E2E Qwen fixture: the
/// real component graph produces the logits, and the opt-in only changes who
/// decides each token.
mod planned_sampling {
    use super::super::super::chat_session::run_first_native_generation_loop_with_plans;
    use super::*;
    use crate::inference_api::{
        CacheUsageSummary, InferenceApiObservationKind, InferenceApiObserver,
        build_generation_request, prepare_generation, tokenize_prompt_input,
    };
    use crate::sampling_plan::{FallbackPolicy, ProviderSamplingCapability, REFERENCE_PROCESSORS};
    use crate::{
        DeviceSamplingSettings, EosPolicy, FinishReason, GenerationParameters, GenerationRequestId,
        GenerationResult, PromptInput, SamplingPolicy, StopConditions, StreamingMode, TokenId,
        TokenizationRequest,
    };

    /// Seeds of the stochastic runs.
    const SEEDS: [u64; 3] = [1, 42, 7777];
    /// Tokens per run. Long enough for the RNG state to be threaded many times.
    const TOKENS: usize = 12;

    /// The planner's processors and selection, all supported by the Device.
    fn full_device() -> ProviderSamplingCapability {
        ProviderSamplingCapability::new(REFERENCE_PROCESSORS, true)
    }

    /// A Device that cannot run the stochastic draw, so a stochastic request
    /// takes the Reference path with `StochasticSelectionUnsupported`.
    fn no_stochastic_device() -> ProviderSamplingCapability {
        ProviderSamplingCapability::new(REFERENCE_PROCESSORS, false)
    }

    fn opted_in(
        parameters: GenerationParameters,
        capability: ProviderSamplingCapability,
        fallback: FallbackPolicy,
    ) -> GenerationParameters {
        GenerationParameters {
            device_sampling: Some(DeviceSamplingSettings {
                capability,
                fallback,
            }),
            ..parameters
        }
    }

    #[test]
    fn device_sampling_is_accepted_at_validation_with_prefix_reuse_or_speculation() {
        let sampled = opted_in(
            GenerationParameters::default(),
            full_device(),
            FallbackPolicy::Reject,
        );
        assert!(sampled.validate().is_ok());
        let scoped = GenerationParameters {
            prefix_scope: Some("scope".into()),
            ..sampled.clone()
        };
        assert!(scoped.validate().is_ok());
        let speculating =
            sampled.with_speculation(crate::speculative_generation::SpeculationSettings {
                enabled: true,
                ..crate::speculative_generation::SpeculationSettings::default()
            });
        assert!(speculating.validate().is_ok());
    }

    fn stochastic(seed: u64) -> GenerationParameters {
        GenerationParameters {
            temperature: 0.9,
            top_k: Some(12),
            top_p: Some(0.95),
            repetition_penalty: Some(1.1),
            seed: Some(seed),
            ..GenerationParameters::default()
        }
    }

    /// One generation of `max_new_tokens` on the E2E fixture under
    /// `parameters`. Returns the loop's result and the observer.
    fn run(
        fixture: &E2eFixture,
        parameters: GenerationParameters,
        stop_conditions: StopConditions,
        max_new_tokens: usize,
    ) -> (
        Result<GenerationResult, InferenceApiError>,
        InferenceApiObserver,
    ) {
        let mut runtime = build_runtime_with_model_execution_engine(fixture);
        let (instance, _memory) =
            load_fixture_instance(fixture, &mut runtime).expect("fixture instance loads");
        let tokenized = tokenize_prompt_input(
            &fixture.tokenizer,
            TokenizationRequest::new(PromptInput::PlainText("a".into())),
            None,
        )
        .expect("prompt tokenizes");
        let request = build_generation_request(
            GenerationRequestId::new("planned-sampling").expect("request id"),
            None,
            GenerationModelReference::ModelInstance(instance.clone()),
            generation_tokenizer_reference(fixture),
            tokenized,
            max_new_tokens,
            parameters,
            stop_conditions,
            StreamingMode::Disabled,
        );
        let request = prepare_generation(&runtime, request).expect("request prepares");
        let mut observer = InferenceApiObserver::new();
        let result = run_first_native_generation_loop_with_plans(
            &mut runtime,
            fixture,
            &instance,
            &request,
            SamplingPolicy::default(),
            CacheUsageSummary::default(),
            |_generated_so_far| false,
            &mut observer,
        );
        (result, observer)
    }

    fn tokens(fixture: &E2eFixture, parameters: GenerationParameters) -> Vec<TokenId> {
        let (result, _) = run(fixture, parameters, StopConditions::default(), TOKENS);
        result
            .expect("generation succeeds")
            .output
            .generated_token_ids
    }

    /// The `SamplingPlanDecided` messages, oldest first.
    fn decided(observer: &InferenceApiObserver) -> Vec<&str> {
        observer
            .observations()
            .iter()
            .filter(|observation| {
                observation.kind == InferenceApiObservationKind::SamplingPlanDecided
            })
            .map(|observation| observation.message.as_str())
            .collect()
    }

    fn started_prefill(observer: &InferenceApiObserver) -> bool {
        observer
            .observations()
            .iter()
            .any(|observation| observation.kind == InferenceApiObservationKind::PrefillStarted)
    }

    #[test]
    fn planned_greedy_matches_the_option_off_on_the_qwen_fixture() {
        let fixture = e2e_fixture().expect("fixture builds");
        let off = tokens(&fixture, GenerationParameters::greedy());
        assert_eq!(off.len(), TOKENS);

        let reference = opted_in(
            GenerationParameters::greedy(),
            ProviderSamplingCapability::default(),
            FallbackPolicy::AllowReference,
        );
        let (result, observer) = run(&fixture, reference, StopConditions::default(), TOKENS);
        assert_eq!(
            result.expect("reference run").output.generated_token_ids,
            off
        );
        let last = decided(&observer)
            .last()
            .copied()
            .expect("decisions recorded");
        assert!(last.contains("token_index=11"), "{last}");
        assert!(last.contains("plan=reference"), "{last}");

        let device = opted_in(
            GenerationParameters::greedy(),
            full_device(),
            FallbackPolicy::Reject,
        );
        let (result, observer) = run(&fixture, device, StopConditions::default(), TOKENS);
        assert_eq!(result.expect("device run").output.generated_token_ids, off);
        let last = decided(&observer)
            .last()
            .copied()
            .expect("decisions recorded");
        assert!(last.contains("token_index=11"), "{last}");
        assert!(last.contains("plan=device"), "{last}");
    }

    #[test]
    fn planned_stochastic_matches_the_option_off_for_several_seeds() {
        let fixture = e2e_fixture().expect("fixture builds");
        for seed in SEEDS {
            let off = tokens(&fixture, stochastic(seed));
            let reference = opted_in(
                stochastic(seed),
                no_stochastic_device(),
                FallbackPolicy::AllowReference,
            );
            let (result, observer) = run(&fixture, reference, StopConditions::default(), TOKENS);
            assert_eq!(
                result.expect("reference run").output.generated_token_ids,
                off,
                "reference plan diverged from the option-off path for seed {seed}"
            );
            let last = decided(&observer)
                .last()
                .copied()
                .expect("decisions recorded");
            assert!(
                last.contains("reference: StochasticSelectionUnsupported"),
                "seed {seed}: {last}"
            );

            let device = opted_in(stochastic(seed), full_device(), FallbackPolicy::Reject);
            let (result, observer) = run(&fixture, device, StopConditions::default(), TOKENS);
            assert_eq!(
                result.expect("device run").output.generated_token_ids,
                off,
                "simulated Device plan diverged from the option-off path for seed {seed}"
            );
            let last = decided(&observer)
                .last()
                .copied()
                .expect("decisions recorded");
            assert!(last.contains("token_index=11"), "seed {seed}: {last}");
            assert!(last.contains("plan=device"), "seed {seed}: {last}");
        }
    }

    #[test]
    fn planned_generation_stops_on_a_stop_token_where_the_option_off_stops() {
        let fixture = e2e_fixture().expect("fixture builds");
        let off = tokens(&fixture, stochastic(42));
        let stop_token = off[3];
        let stop = StopConditions {
            stop_token_ids: vec![stop_token],
            ..StopConditions::default()
        };
        let (off_result, _) = run(&fixture, stochastic(42), stop.clone(), TOKENS);
        let off_output = off_result.expect("option-off stop run").output;
        for parameters in [
            opted_in(
                stochastic(42),
                no_stochastic_device(),
                FallbackPolicy::AllowReference,
            ),
            opted_in(stochastic(42), full_device(), FallbackPolicy::Reject),
        ] {
            let (result, _) = run(&fixture, parameters, stop.clone(), TOKENS);
            let output = result.expect("planned stop run").output;
            assert_eq!(output.generated_token_ids, off_output.generated_token_ids);
            assert_eq!(output.finish_reason, off_output.finish_reason);
        }
        assert_eq!(off_output.finish_reason, FinishReason::StopToken);
    }

    #[test]
    fn min_p_is_refused_before_the_request_starts_with_the_option_on() {
        let fixture = e2e_fixture().expect("fixture builds");
        let min_p = GenerationParameters {
            min_p: Some(0.05),
            ..stochastic(1)
        };
        // Production refuses min-p too, so the option-off run fails as well.
        let (off, _) = run(&fixture, min_p.clone(), StopConditions::default(), TOKENS);
        assert!(off.is_err(), "production must refuse min-p");

        for fallback in [FallbackPolicy::Reject, FallbackPolicy::AllowReference] {
            let planned = opted_in(min_p.clone(), full_device(), fallback);
            let (result, observer) = run(&fixture, planned, StopConditions::default(), TOKENS);
            let error = result.expect_err("planned min-p must be refused");
            assert!(error.to_string().contains("min-p"), "{error}");
            assert!(
                !started_prefill(&observer),
                "a refused request must not start prefill ({fallback:?})"
            );
        }
    }

    #[test]
    fn unsupported_processor_is_refused_before_start_unless_the_fallback_allows_it() {
        let fixture = e2e_fixture().expect("fixture builds");
        // The Device lacks TopK, so the request cannot run on it.
        let capability = ProviderSamplingCapability::new(
            REFERENCE_PROCESSORS
                .into_iter()
                .filter(|kind| *kind != crate::LogitsProcessorKind::TopK),
            true,
        );
        let reject = opted_in(stochastic(5), capability.clone(), FallbackPolicy::Reject);
        let (result, observer) = run(&fixture, reject, StopConditions::default(), TOKENS);
        assert!(result.is_err(), "the Reject policy must refuse the request");
        assert!(
            !started_prefill(&observer),
            "a refused request must not start prefill"
        );

        let allowed = opted_in(stochastic(5), capability, FallbackPolicy::AllowReference);
        let (result, observer) = run(&fixture, allowed, StopConditions::default(), TOKENS);
        assert_eq!(
            result
                .expect("allowed fallback run")
                .output
                .generated_token_ids,
            tokens(&fixture, stochastic(5)),
        );
        let first = decided(&observer)
            .first()
            .copied()
            .expect("decisions recorded");
        assert!(first.contains("UnsupportedOnDevice"), "{first}");
        assert!(first.contains("TopK"), "{first}");
    }

    #[test]
    fn option_off_records_no_plan_decisions() {
        let fixture = e2e_fixture().expect("fixture builds");
        let (result, observer) = run(
            &fixture,
            stochastic(9),
            StopConditions {
                eos: EosPolicy::default(),
                ..StopConditions::default()
            },
            TOKENS,
        );
        assert!(result.is_ok());
        assert!(decided(&observer).is_empty());
    }
}
