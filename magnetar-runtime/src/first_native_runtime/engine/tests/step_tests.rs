//! Unit tests: decode steps, replay, cached plans and KV history.

use super::*;
use crate::{Device, DeviceMetadata, DeviceType};

#[test]
fn kv_steps_require_the_committed_generated_token_history() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "kv-token-history",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let cache = prefill_cache_id_from_step(&prefill).unwrap();
    let committed = runtime.kv_cache(&cache).unwrap().clone();
    assert!(
        engine
            .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
            .is_err()
    );
    assert!(
        engine
            .execute_generation_step(&mut runtime, &request, &[2], Some(&mut plans.decode))
            .is_err()
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &committed);

    let decode = engine
        .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
        .unwrap();
    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&request);
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[2], 2, &decode)
            .is_err()
    );
    assert!(
        engine
            .execute_generation_step(&mut runtime, &request, &[2], Some(&mut plans.decode))
            .is_err()
    );
    assert!(engine.pending_kv_states.lock().unwrap().contains_key(&key));
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &committed);
    engine
        .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
        .unwrap();

    assert!(
        engine
            .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
            .is_err()
    );
    assert!(
        engine
            .execute_generation_step(&mut runtime, &request, &[3, 2], Some(&mut plans.decode))
            .is_err()
    );
    let next = engine
        .execute_generation_step(&mut runtime, &request, &[1, 2], Some(&mut plans.decode))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[1, 2], 3, &next)
        .unwrap();
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

#[test]
fn released_coarse_kv_allocation_does_not_skip_layer_cleanup() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "kv-coarse-already-released",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let cache = prefill_cache_id_from_step(&prefill).unwrap();
    let binding = runtime.kv_cache(&cache).unwrap().layer_resources[&0].clone();
    let coarse = runtime.allocate_kv_cache_memory(&cache).unwrap();
    runtime.memory_mut().release(coarse).unwrap();
    assert!(runtime.memory().is_live_allocation(binding.k_allocation));
    assert!(runtime.memory().is_live_allocation(binding.v_allocation));
    runtime.release_kv_cache(&cache).unwrap();
    assert!(!runtime.memory().is_live_allocation(binding.k_allocation));
    assert!(!runtime.memory().is_live_allocation(binding.v_allocation));
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

/// `turboquant-kv-history`: a prefill records its stores' precisions in
/// the history's compatibility and KV layout metadata (none for f32, as
/// before), and a history is not continued once this model's stores
/// resolve to other precisions.
#[test]
fn a_kv_history_is_only_continued_in_its_recorded_precisions() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).expect("loads");
    let engine = new_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "kv-precisions",
        None,
        &[1, 2],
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
    let cache = prefill_cache_id_from_step(&prefill).expect("cache");
    let recorded = runtime.kv_cache(&cache).expect("the history's cache");
    assert_eq!(recorded.compatibility.quantization_mode, None);
    assert_eq!(recorded.layout.quantization, None);

    // A history in another precision names it in both.
    let engine_bf16 = new_kv_lifecycle_engine(&fixture);
    engine_bf16
        .kv_pool
        .resolve_precisions_to(KvPrecisions::uniform(KvStorePrecision::Bf16));
    let request_bf16 =
        kv_lifecycle_test_request(&fixture, &runtime, &instance, "kv-bf16", None, &[1, 2])
            .expect("request");
    let prefill_bf16 = engine_bf16
        .execute_generation_step(&mut runtime, &request_bf16, &[], Some(&mut plans.prefill))
        .expect("bf16 prefill");
    let cache = prefill_cache_id_from_step(&prefill_bf16).expect("cache");
    let recorded = runtime.kv_cache(&cache).expect("the history's cache");
    let mode = Some("kv-precision:k=bf16,v=bf16");
    assert_eq!(recorded.compatibility.quantization_mode.as_deref(), mode);
    let layout = recorded.layout.quantization.as_ref();
    assert_eq!(layout.map(|layout| layout.mode.as_str()), mode);

    engine
        .kv_pool
        .resolve_precisions_to(KvPrecisions::uniform(KvStorePrecision::Tq4));
    match engine.execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode)) {
        Err(error) => assert!(format!("{error:?}").contains("dtype mismatch"), "{error:?}"),
        Ok(_) => panic!("an f32 history was continued with tq4 stores"),
    }
}

/// A KV precision asked where no Provider advertises stores in it falls
/// back to f32 and records why, for the block precisions as for TurboQuant
/// (`quantize-kv-history` 1.1): the advertisement gate comes before the
/// head-width check.
#[test]
fn kv_precisions_need_a_provider_that_advertises_them() {
    let fixture = e2e_fixture().expect("fixture builds");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let engine = new_kv_lifecycle_engine(&fixture);
    for precision in [
        KvStorePrecision::Bf16,
        KvStorePrecision::Q8_0,
        KvStorePrecision::Q4_0,
        KvStorePrecision::Q2_0,
        KvStorePrecision::Tq4,
    ] {
        let (resolved, fallbacks) = engine.resolve_requested_kv_precisions(
            &runtime,
            None,
            KvPrecisions::uniform(precision),
        );
        assert_eq!(resolved, KvPrecisions::default(), "{}", precision.as_str());
        assert_eq!(fallbacks.len(), 2, "{:?}", fallbacks);
        assert!(
            fallbacks.iter().all(|reason| reason.contains(&format!(
                "does not advertise {} KV stores",
                precision.as_str()
            ))),
            "{:?}",
            fallbacks
        );
    }
}

#[test]
fn e2e_generation_step_rechecks_model_instance_readiness() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_generation_step_rechecks_model_instance_readiness(&fixture)
        .expect("a generation step re-checks model instance readiness for itself");
}

/// `cache-and-optimize-prepared-graphs`: a loaded model builds its graphs
/// once per prompt length, plans and every step of the request use those
/// same graphs, and the cache keeps at most
/// `COMPONENT_GRAPH_CACHE_CAPACITY` prompt lengths, most recent last.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn resident_production_model_reuses_component_graphs_per_prompt_length() {
    use crate::phase_attribution::{StepKind, StepPhase};

    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let mut model = ProductionLoadedModel::load(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
    )
    .expect("production loading succeeds");
    // Exact-length prefills: one graph per prompt length.
    model.set_prefill_buckets(Vec::new());
    let request = |prompt: String| ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(3),
        max_generation_millis: None,
    };
    let first = model.generate(request("hi".into()), None).unwrap();
    let prompt_tokens = first.result.output.usage.prompt_tokens as u64;
    assert_eq!(model.graph_cache.prompt_lengths(), vec![prompt_tokens]);

    model.enable_phase_attribution();
    let again = model.generate(request("hi".into()), None).unwrap();
    assert_eq!(
        again.result.output.generated_token_ids, first.result.output.generated_token_ids,
        "cached graphs generate the same tokens"
    );
    assert_eq!(model.graph_cache.prompt_lengths(), vec![prompt_tokens]);
    let report = model.take_phase_attribution();
    for step in &report.steps {
        let graph_builds = step
            .phases
            .iter()
            .filter(|(key, _)| key.phase == StepPhase::GraphBuild)
            .count();
        assert_eq!(graph_builds, 1, "{step:?}");
    }
    assert_eq!(report.summary(StepKind::Decode).unwrap().steps, 2);

    let mut lengths = vec![prompt_tokens];
    for words in 2..=COMPONENT_GRAPH_CACHE_CAPACITY + 3 {
        let prompt = "h".repeat(words);
        let outcome = model.generate(request(prompt), None).unwrap();
        let length = outcome.result.output.usage.prompt_tokens as u64;
        lengths.retain(|known| *known != length);
        lengths.push(length);
    }
    let expected: Vec<u64> = lengths
        .iter()
        .copied()
        .skip(lengths.len().saturating_sub(COMPONENT_GRAPH_CACHE_CAPACITY))
        .collect();
    assert!(
        lengths.len() > COMPONENT_GRAPH_CACHE_CAPACITY,
        "{lengths:?}"
    );
    assert_eq!(model.graph_cache.prompt_lengths(), expected);
}

/// `append-kv-history-in-place`: in-place KV history (Reference CPU
/// advertises `kv-write` and `key-count` attention) produces the same logits
/// bit for bit as the copy-based history, a decode step executed and
/// discarded leaves the committed rows untouched (executing it again gives
/// the same logits), and the committed layer binding is the layer's store.
#[test]
fn in_place_kv_history_matches_copy_based_history_and_survives_a_discarded_step() {
    let fixture = e2e_fixture().expect("fixture builds");
    let run = |engine: E2eRuntimeModelExecutionEngine| -> (Vec<Vec<u32>>, Runtime, String) {
        let mut runtime = build_runtime_with_model_execution_engine(&fixture);
        let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
        let request =
            kv_lifecycle_test_request(&fixture, &runtime, &instance, "kv-in-place", None, &[1, 2])
                .unwrap();
        let mut plans = first_native_plans_for_prompt(
            &runtime,
            &fixture,
            &instance,
            request.input_token_ids.len() as u64,
        )
        .unwrap();
        let bits = |logits: &[f32]| logits.iter().map(|value| value.to_bits()).collect();
        let mut steps = Vec::new();
        let prefill = engine
            .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
            .unwrap();
        steps.push(bits(&prefill.logits));
        engine
            .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
            .unwrap();
        let cache = prefill_cache_id_from_step(&prefill).unwrap().to_string();
        let mut generated = vec![1];
        for token in [2, 1] {
            let step = engine
                .execute_generation_step(
                    &mut runtime,
                    &request,
                    &generated,
                    Some(&mut plans.decode),
                )
                .unwrap();
            // Discarded (never committed), then executed again.
            let again = engine
                .execute_generation_step(
                    &mut runtime,
                    &request,
                    &generated,
                    Some(&mut plans.decode),
                )
                .unwrap();
            assert_eq!(bits(&step.logits), bits(&again.logits));
            steps.push(bits(&again.logits));
            engine
                .commit_generation_step(&mut runtime, &request, &generated, token, &again)
                .unwrap();
            generated.push(token);
        }
        (steps, runtime, cache)
    };
    let (in_place, runtime, cache) = run(new_kv_lifecycle_engine(&fixture));
    let (copy_based, _, _) = run(new_copy_based_kv_lifecycle_engine(&fixture));
    assert_eq!(in_place, copy_based);
    let cache = runtime.kv_cache(&KvCacheId::new(cache).unwrap()).unwrap();
    for binding in cache.layer_resources.values() {
        assert!(binding.k.as_str().ends_with(".k.store"), "{}", binding.k);
        assert!(binding.v.as_str().ends_with(".v.store"), "{}", binding.v);
    }
}

/// A prefill materializes only its last logits row, so its LM head runs on
/// the last hidden row alone, and that row's logits are the full graph's
/// (Reference CPU computes each row independently, in the same order).
#[test]
fn prefill_lm_head_runs_on_the_last_row_only() {
    let (steps, executor, _) = run_replaying_decode(false, true, 1, |_, _| {});
    // One prefill of the 2-token prompt, then one decode step.
    assert_eq!(*executor.logits_rows.lock().unwrap(), vec![1, 1]);
    let fixture = e2e_fixture().expect("fixture builds");
    let expected = e2e_forward(&fixture, &[1, 2]).unwrap();
    let prefill: Vec<f32> = steps[0].iter().map(|bits| f32::from_bits(*bits)).collect();
    assert_eq!(prefill.len(), expected.len());
    for (actual, expected) in prefill.iter().zip(&expected) {
        assert!((actual - expected).abs() <= 1e-4, "{actual} vs {expected}");
    }
}

/// A Provider that zeroes the in-place KV stores itself
/// (`write_zeroed_tensor`) gets one call per layer and role at prefill, and
/// every step's logits are bit-identical to those of host-written zeros.
#[test]
fn provider_zeroed_kv_stores_match_host_written_zeros() {
    let decode_steps = 4;
    let (host, host_executor, _) = run_replaying_decode(true, true, decode_steps, |_, _| {});
    assert_eq!(host_executor.zeroed_tensors.load(Ordering::SeqCst), 0);
    let executor = Arc::new(ReplayingExecutor::new());
    executor.zero_on_provider.store(true, Ordering::SeqCst);
    let (zeroed, executor, _) =
        run_replaying_decode_on(executor, true, true, decode_steps, |_, _| {});
    assert_eq!(zeroed, host);
    assert_eq!(
        executor.zeroed_tensors.load(Ordering::SeqCst),
        2 * E2E_FIXTURE_LAYERS
    );
}

/// `keep-sampling-on-device`: a replayed plain greedy decode step can have
/// its token selected by the Provider instead of returning its logits, and
/// the selected token is the one host sampling picks from those logits.
#[test]
fn replayed_greedy_steps_select_their_token_on_the_provider() {
    let executor = replayed_steps_select_on_the_provider(GenerationParameters::greedy());
    assert!(executor.greedy_selections.load(Ordering::SeqCst) > 0);
    assert_eq!(executor.candidate_selections.load(Ordering::SeqCst), 0);
}

/// The same for steps that draw their token, or that penalize the history:
/// the Provider returns candidates, and the host finishes the step on them
/// with the result, and the random stream, the whole row gives.
#[test]
fn replayed_drawn_steps_select_their_candidates_on_the_provider() {
    let drawn = GenerationParameters {
        greedy: false,
        sampling_enabled: true,
        temperature: 0.8,
        top_p: Some(0.9),
        repetition_penalty: Some(1.1),
        seed: Some(11),
        ..GenerationParameters::greedy()
    };
    let penalized = GenerationParameters {
        repetition_penalty: Some(1.3),
        ..GenerationParameters::greedy()
    };
    for parameters in [drawn, penalized] {
        let executor = replayed_steps_select_on_the_provider(parameters);
        assert_eq!(executor.greedy_selections.load(Ordering::SeqCst), 0);
        assert!(executor.candidate_selections.load(Ordering::SeqCst) > 0);
    }
}

/// Checks each step a Provider selects on against host sampling of the same
/// logits; every replayed step must be one.
fn replayed_steps_select_on_the_provider(
    parameters: GenerationParameters,
) -> Arc<ReplayingExecutor> {
    let decode_steps = 6;
    // The logits each step produces, with host selection.
    let (logits, _, _) = run_replaying_decode(true, true, decode_steps, |_, _| {});
    let fixture = e2e_fixture().expect("fixture builds");
    let executor = Arc::new(ReplayingExecutor::new());
    executor.select_greedy.store(true, Ordering::SeqCst);
    let provider = Arc::new(ReplayingProvider {
        inner: ReferenceCpuProvider::new(),
        executor: executor.clone(),
    });
    let mut runtime =
        build_runtime_with_model_execution_engine_and_provider(&fixture, provider).unwrap();
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::TokenIds(vec![1, 2])),
        None,
    )
    .unwrap();
    let request = prepare_generation(
        &runtime,
        build_generation_request(
            GenerationRequestId::new("step-replay").unwrap(),
            None,
            GenerationModelReference::ModelInstance(instance.clone()),
            generation_tokenizer_reference(&fixture),
            tokenized,
            decode_steps + 1,
            parameters,
            StopConditions::default(),
            StreamingMode::Disabled,
        ),
    )
    .unwrap();
    let engine = new_kv_lifecycle_engine(&fixture);
    engine.step_replay.set_enabled(true);
    let mut plans = first_native_plans_for_prompt(
        &runtime,
        &fixture,
        &instance,
        request.input_token_ids.len() as u64,
    )
    .unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let mut generated = vec![1];
    let mut selected_steps = 0;
    for (index, step_logits) in logits.iter().enumerate().skip(1) {
        let sampling = crate::generation::sampling_request_for(
            &request,
            &generated,
            Vec::new(),
            SamplingPolicy::default(),
            None,
        )
        .unwrap();
        assert!(
            crate::sampling::device_selection_plan(&sampling, step_logits.len()).is_some(),
            "the request is a Device selection candidate"
        );
        let step = engine
            .execute_generation_step_selecting(
                &mut runtime,
                &request,
                &generated,
                Some(&mut plans.decode),
                &sampling,
            )
            .unwrap();
        // What host sampling picks from this step's logits.
        let host_logits: Vec<f32> = step_logits
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .collect();
        let (host, _) =
            decode_step_from_sampling(&request, &generated, host_logits, SamplingPolicy::default())
                .unwrap();
        match &step.device_selection {
            Some(selection) => {
                selected_steps += 1;
                assert!(step.logits.is_empty(), "step {index}");
                let (device, _) = crate::generation::decode_step_from_device_selection(
                    &request, &generated, &sampling, selection,
                )
                .unwrap();
                assert_eq!(device, host, "step {index}");
            }
            None => assert_eq!(step.logits.len(), step_logits.len(), "step {index}"),
        }
        let token = (index % 3 + 1) as TokenId;
        engine
            .commit_generation_step(&mut runtime, &request, &generated, token, &step)
            .unwrap();
        generated.push(token);
    }
    // Only replayed steps (after the capture at the second decode step)
    // select on the Provider.
    assert_eq!(selected_steps, decode_steps - 2);
    let asked = executor.greedy_selections.load(Ordering::SeqCst)
        + executor.candidate_selections.load(Ordering::SeqCst);
    assert_eq!(asked, selected_steps as u64);
    executor
}

/// `keep-sampling-on-device` read-back evidence on the engine path: every
/// step that reaches the logits decision either settles on the Provider or
/// reads its logits row back, counted where it happens -- the prefill and
/// the per-node and capture steps read their row back without asking, the
/// replayed steps ask and settle.
#[test]
fn device_selection_stats_count_settled_steps_and_full_row_readbacks() {
    let decode_steps = 6;
    let fixture = e2e_fixture().expect("fixture builds");
    let executor = Arc::new(ReplayingExecutor::new());
    executor.select_greedy.store(true, Ordering::SeqCst);
    let provider = Arc::new(ReplayingProvider {
        inner: ReferenceCpuProvider::new(),
        executor: executor.clone(),
    });
    let mut runtime =
        build_runtime_with_model_execution_engine_and_provider(&fixture, provider).unwrap();
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let tokenized = tokenize_prompt_input(
        &fixture.tokenizer,
        TokenizationRequest::new(PromptInput::TokenIds(vec![1, 2])),
        None,
    )
    .unwrap();
    let request = prepare_generation(
        &runtime,
        build_generation_request(
            GenerationRequestId::new("device-selection-stats").unwrap(),
            None,
            GenerationModelReference::ModelInstance(instance.clone()),
            generation_tokenizer_reference(&fixture),
            tokenized,
            decode_steps + 1,
            GenerationParameters::greedy(),
            StopConditions::default(),
            StreamingMode::Disabled,
        ),
    )
    .unwrap();
    let engine = new_kv_lifecycle_engine(&fixture);
    engine.step_replay.set_enabled(true);
    let mut plans = first_native_plans_for_prompt(
        &runtime,
        &fixture,
        &instance,
        request.input_token_ids.len() as u64,
    )
    .unwrap();
    // The prefill runs without a selection plan: it reads its row back.
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let vocab = prefill.logits.len();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let mut generated = vec![1];
    let mut settled_steps = 0;
    for index in 1..=decode_steps {
        let sampling = crate::generation::sampling_request_for(
            &request,
            &generated,
            Vec::new(),
            SamplingPolicy::default(),
            None,
        )
        .unwrap();
        let step = engine
            .execute_generation_step_selecting(
                &mut runtime,
                &request,
                &generated,
                Some(&mut plans.decode),
                &sampling,
            )
            .unwrap();
        if step.device_selection.is_some() {
            settled_steps += 1;
            assert!(step.logits.is_empty(), "step {index}");
        } else {
            assert_eq!(step.logits.len(), vocab, "step {index}");
        }
        let token = (index % 3 + 1) as TokenId;
        engine
            .commit_generation_step(&mut runtime, &request, &generated, token, &step)
            .unwrap();
        generated.push(token);
    }
    let stats = engine.step_replay.device_selection_stats();
    // The prefill and every decode step reached the logits decision.
    assert_eq!(stats.decode_steps, 1 + decode_steps as u64);
    // Only the replayed steps asked the Provider, and each settled its
    // greedy column; the per-node and capture steps never asked.
    assert_eq!(settled_steps, decode_steps - 2);
    assert_eq!(stats.selection_attempts, settled_steps as u64);
    assert_eq!(stats.settled_greedy_columns, settled_steps as u64);
    assert_eq!(stats.settled_candidate_selections, 0);
    // Every other step read its whole row back, one row of `vocab` values.
    assert_eq!(
        stats.full_row_readbacks,
        stats.decode_steps - settled_steps as u64
    );
    assert_eq!(
        stats.logit_values_read,
        stats.full_row_readbacks * vocab as u64
    );
    // The invariant the real-checkpoint qualification asserts.
    assert_eq!(
        stats.full_row_readbacks
            + stats.settled_greedy_columns
            + stats.settled_candidate_selections,
        stats.decode_steps
    );
    // The counters reset for the next measurement.
    engine.step_replay.reset_device_selection_stats();
    assert_eq!(
        engine.step_replay.device_selection_stats(),
        crate::sampling::DeviceSelectionStats::default()
    );
}

#[test]
fn replayed_decode_steps_match_per_node_steps_bit_for_bit() {
    let (per_node, executor, _) = run_replaying_decode(false, true, 6, |_, _| {});
    assert_eq!(executor.counts(), (0, 0, 0));
    let (replayed, executor, _) = run_replaying_decode(true, true, 6, |_, _| {});
    assert_eq!(per_node, replayed);
    // Captured at the second decode step, replayed at the four after it,
    // released with the request.
    assert_eq!(executor.counts(), (1, 4, 0));
}

#[test]
fn an_invalidated_replay_runs_per_node_and_captures_again() {
    let (per_node, _, _) = run_replaying_decode(false, true, 6, |_, _| {});
    let (replayed, executor, _) = run_replaying_decode(true, true, 6, |executor, index| {
        if index == 4 {
            executor
                .invalidate_next_replay
                .store(true, Ordering::SeqCst);
        }
    });
    assert_eq!(per_node, replayed);
    // Step 3 replays; step 4's replay is invalidated, so it runs per node
    // and step 5 captures again; step 6 replays.
    assert_eq!(executor.counts(), (2, 2, 0));
}

#[test]
fn a_failed_capture_runs_the_step_per_node_and_stops_capturing() {
    let (per_node, _, _) = run_replaying_decode(false, true, 5, |_, _| {});
    let (replayed, executor, _) = run_replaying_decode(true, true, 5, |executor, _| {
        executor.fail_capture.store(true, Ordering::SeqCst);
    });
    assert_eq!(per_node, replayed);
    assert_eq!(executor.counts(), (0, 0, 0));
}

#[test]
fn dropping_the_engine_releases_captures_its_requests_never_released() {
    let (_, executor, _) = run_replaying_decode(true, false, 4, |_, _| {});
    // Captured and replayed, then released when the engine dropped.
    assert_eq!(executor.counts(), (1, 2, 0));
}

/// A request abandoned between two replayed steps gives its capture back
/// with its state, and the next request captures its own: nothing of the
/// first one's capture is replayed for the second
/// (`capture-and-replay-cuda-graphs` 3.3: cancellation, invalid state reuse).
#[test]
fn a_request_released_between_replayed_steps_gives_its_capture_back() {
    let (per_node, _, _) = run_replaying_decode(false, true, 4, |_, _| {});
    let mut lifecycle = ReplayingLifecycle::new();
    let mut first = lifecycle.start("abandoned", None);
    lifecycle.decode(&mut first, 3);
    // Captured at the second decode step, replayed at the third.
    assert_eq!(lifecycle.executor.counts(), (1, 1, 1));
    lifecycle
        .engine
        .release_request_state(&mut lifecycle.runtime, &first.request)
        .unwrap();
    assert_eq!(lifecycle.executor.counts(), (1, 1, 0));
    let mut second = lifecycle.start("next", None);
    lifecycle.decode(&mut second, 4);
    // The second request captured and replayed its own.
    assert_eq!(lifecycle.executor.counts(), (2, 3, 1));
    assert_eq!(second.steps, per_node);
    assert_eq!(first.steps[..], per_node[..first.steps.len()]);
}

/// Two requests of two sessions replay their own captures, whatever the
/// order of their steps; another session's release of one's id is refused
/// and leaves its capture in place
/// (`capture-and-replay-cuda-graphs` 3.3: tenant and session isolation).
#[test]
fn requests_of_two_sessions_replay_their_own_captures() {
    let (per_node, _, _) = run_replaying_decode(false, true, 4, |_, _| {});
    let mut lifecycle = ReplayingLifecycle::new();
    let session_a = create_inference_session(
        &mut lifecycle.runtime,
        kv_lifecycle_session_request(&lifecycle.fixture, &lifecycle.instance),
    )
    .unwrap();
    let session_b = create_inference_session(
        &mut lifecycle.runtime,
        kv_lifecycle_session_request(&lifecycle.fixture, &lifecycle.instance),
    )
    .unwrap();
    let mut a = lifecycle.start("tenant-a", Some(session_a));
    let mut b = lifecycle.start("tenant-b", Some(session_b.clone()));
    for _ in 0..3 {
        lifecycle.decode(&mut a, 1);
        lifecycle.decode(&mut b, 1);
    }
    // Each captured at its second decode step and replayed at its third.
    assert_eq!(lifecycle.executor.counts(), (2, 2, 2));
    // Another session cannot release the capture of `tenant-a`.
    let mut foreign = a.request.clone();
    foreign.session = Some(session_b);
    assert!(
        lifecycle
            .engine
            .release_request_state(&mut lifecycle.runtime, &foreign)
            .is_err()
    );
    assert_eq!(lifecycle.executor.counts(), (2, 2, 2));
    lifecycle.decode(&mut a, 1);
    lifecycle.decode(&mut b, 1);
    assert_eq!(lifecycle.executor.counts(), (2, 4, 2));
    assert_eq!(a.steps, per_node);
    assert_eq!(b.steps, per_node);
}

/// A Provider that cannot reserve the memory a capture needs: every step
/// runs per node, with the same values, and the request does not try
/// again (`capture-and-replay-cuda-graphs` 3.3: memory pressure).
#[test]
fn a_capture_refused_for_memory_runs_every_step_per_node() {
    let (per_node, _, _) = run_replaying_decode(false, true, 5, |_, _| {});
    let (refused, executor, _) = run_replaying_decode(true, true, 5, |executor, _| {
        executor.refuse_capture_memory.store(true, Ordering::SeqCst);
    });
    assert_eq!(per_node, refused);
    assert_eq!(executor.counts(), (0, 0, 0));
    assert_eq!(executor.capture_attempts.load(Ordering::SeqCst), 1);
}

/// A request reuses the plans prepared for its graphs while the Model
/// Instance, the Provider and the Kernel Registry are unchanged, and
/// prepares them again when the registry changes.
#[test]
fn cached_graphs_reuse_prepared_plans_until_the_registry_changes() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let first = graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    let second = graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!(graphs.preparations(), 1);
    // The cached copy validates against the registry on every reuse.
    assert!(plan_bindings_current(runtime.kernel_registry(), &second));
    assert_eq!(first.prefill, second.prefill);
    assert_eq!(first.decode, second.decode);
    // The copy is what a fresh preparation returns.
    let fresh = prepare_first_native_execution_plans_for_provider(
        &runtime,
        &instance,
        FirstNativeComponentGraphs::clone(&graphs),
        2,
        &provider,
    )
    .unwrap();
    assert_eq!(fresh.prefill, second.prefill);
    assert_eq!(fresh.decode, second.decode);
    // Any registry change invalidates the cached plans.
    let before = runtime.kernel_registry().revision();
    runtime.kernel_registry_mut().set_provider_features(
        provider.clone(),
        std::collections::BTreeSet::<String>::new(),
    );
    assert_ne!(runtime.kernel_registry().revision(), before);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!(graphs.preparations(), 2);
    assert_eq!(graphs.invalidations(), 1);
    // Unchanged again: the new plans are reused.
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!(graphs.preparations(), 2);
    assert_eq!(graphs.invalidations(), 1);
}

/// C02: a Model Instance mutation changes the cache key, so the cached plan
/// is dropped and prepared again before anything runs with it.
#[test]
fn cached_plans_are_invalidated_by_a_model_instance_mutation() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (1, 0));
    runtime
        .model_instances_mut()
        .instance_mut(&instance)
        .unwrap()
        .record_mutation(crate::model_instance::ModelInstanceMutationKind::Reload);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

/// C02: a cached binding that names a Prepared Kernel the registry does not
/// have active is not reused, even though the key still matches. The plans
/// are prepared again, and the corrected copy is reused afterwards.
#[test]
fn a_cached_binding_to_a_kernel_that_is_not_active_is_prepared_again() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    {
        let mut slot = graphs.plans.lock().unwrap();
        let (_, plans) = slot.last_mut().expect("plans were cached");
        let binding = plans
            .decode
            .node_bindings
            .first_mut()
            .expect("the decode plan binds at least one node");
        binding.prepared_kernel =
            Some(crate::kernel_artifact::PreparedKernelIdAllocator::default().allocate());
        binding.prepared_kernel_generation =
            Some(crate::kernel_artifact::PreparedKernelGeneration::new(1));
    }
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

/// C02: the graph fingerprint separates graphs of different prompt lengths
/// and is the same for graphs built the same way.
#[test]
fn graph_fingerprints_separate_prompt_lengths() {
    let fixture = e2e_fixture().expect("fixture builds");
    let two = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let two_again = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let three = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 3).expect("component graphs build"),
    );
    assert_eq!(two.fingerprint, two_again.fingerprint);
    assert_ne!(two.fingerprint, three.fingerprint);
}

/// A decode commit that the instance quota refuses must not promote its
/// pending KV: the pending state stays reachable, the committed bindings and
/// their bytes are unchanged, and the retry succeeds once the quota grows.
#[test]
fn kv_commit_refused_by_model_quota_keeps_pending_state_and_retries_after_reserve() {
    let fixture = e2e_fixture().unwrap();
    let (residency, prefill_bytes, decode_bytes) = probe_kv_quota_charges(&fixture);
    assert!(
        decode_bytes > prefill_bytes,
        "the decode must open a second KV page for the quota to refuse it"
    );

    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    runtime.enable_model_memory_quota(1 << 30).unwrap();
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    // Headroom for the prefill's page only.
    runtime
        .reserve_model_memory_quota(&instance, prefill_bytes)
        .unwrap();
    let quota_charge = |runtime: &Runtime| {
        runtime
            .model_memory_quota()
            .unwrap()
            .charged_of(&instance)
            .unwrap()
    };
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let prompt = kv_quota_prompt();
    let request =
        kv_lifecycle_test_request(&fixture, &runtime, &instance, "quota-retry", None, &prompt)
            .unwrap();
    let mut plans =
        first_native_plans_for_prompt(&runtime, &fixture, &instance, prompt.len() as u64).unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let cache = prefill_cache_id_from_step(&prefill).unwrap();
    let committed = runtime.kv_cache(&cache).unwrap().layer_resources.clone();
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let committed_k = provider.read_tensor(&committed[&0].k).unwrap();
    assert_eq!(quota_charge(&runtime), residency + prefill_bytes);

    let decode = engine
        .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
        .unwrap();
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
            .is_err(),
        "the quota refuses the decode's second page"
    );
    assert!(
        engine
            .pending_kv_states
            .lock()
            .unwrap()
            .contains_key(&E2eRuntimeModelExecutionEngine::kv_state_key(&request)),
        "a refused commit keeps its pending state for retry"
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap().layer_resources, committed);
    assert_eq!(provider.read_tensor(&committed[&0].k).unwrap(), committed_k);
    assert_eq!(quota_charge(&runtime), residency + prefill_bytes);

    runtime
        .reserve_model_memory_quota(&instance, decode_bytes - prefill_bytes)
        .unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
        .expect("the retry fits once the quota holds the decode's page");
    assert_eq!(quota_charge(&runtime), residency + decode_bytes);
    assert_ne!(runtime.kv_cache(&cache).unwrap().layer_resources, committed);
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

/// C02: the Devices of the Provider are part of a plan's cache key. Plans
/// cached without them (a key that does not name the live Device states)
/// are not reused: they are prepared again before anything runs with them.
#[test]
fn cached_plans_are_keyed_by_the_device_states_they_were_prepared_for() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let live = provider_device_states(&runtime, &provider);
    assert!(
        !live.is_empty(),
        "the Reference CPU Provider exposes a Device"
    );
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    {
        let mut slot = graphs.plans.lock().unwrap();
        let (key, _) = slot.last_mut().expect("plans were cached");
        assert_eq!(key.devices, live);
        key.devices.clear();
    }
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

/// C02: a cached plan is reused only while its guards still pass against
/// the live Provider, Device and memory state. A plan whose guard no longer
/// holds is dropped and prepared again before anything is submitted.
#[test]
fn cached_plans_are_rechecked_against_their_guards_on_every_reuse() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (1, 0));
    {
        // The request's two tokens are a total no guard allows any more.
        let mut slot = graphs.plans.lock().unwrap();
        let (_, plans) = slot.last_mut().expect("plans were cached");
        plans.prefill.add_guard(PlanGuard::TotalTokens { max: 0 });
    }
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

/// The live guard context reads the Provider's Devices and the runtime's
/// memory instead of assuming them ready: a fresh runtime's Reference CPU
/// Device accepts new work and its memory is not saturated.
#[test]
fn the_live_plan_context_reads_the_device_and_memory_state() {
    let fixture = e2e_fixture().expect("fixture builds");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let devices: Vec<DeviceId> = provider_device_states(&runtime, &provider)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let context = live_first_native_plan_context(
        &runtime,
        &provider,
        &devices,
        PreparedExecutionPhase::Decode,
        1,
    );
    assert!(context.provider_ready && context.device_ready);
    assert!(context.memory_feasible);
}

/// C03 (3.1): the graph gate rejects a candidate that drops a node touching
/// KV state. The graph is kept as it was, the fusion counts as nothing, and
/// the rejection is counted.
#[test]
fn a_rejected_rewrite_keeps_its_graph_and_is_counted() {
    let fixture = e2e_fixture().expect("fixture builds");
    let graph = first_native_component_graphs_for_prompt(&fixture, 2)
        .expect("component graphs build")
        .prefill;
    let kv_edges: BTreeSet<_> = graph
        .edges
        .iter()
        .filter(|(_, edge)| edge.kv_cache.is_some())
        .map(|(id, _)| id.clone())
        .collect();
    let kv_write = graph
        .nodes
        .iter()
        .find(|(_, node)| {
            node.inputs
                .iter()
                .chain(&node.outputs)
                .any(|edge| kv_edges.contains(edge))
        })
        .map(|(id, _)| id.clone())
        .expect("the prefill graph reads or writes its KV cache");
    let mut dropped = graph.clone();
    dropped.nodes.remove(&kv_write);
    let catalog = crate::shared_initial_operator_catalog();
    let stats = std::sync::Mutex::new(GraphRewriteStats::default());
    let counted = || *stats.lock().unwrap();
    let (kept, fused) = publish_or_keep(&graph, dropped, 3, catalog, &stats);
    assert!(kept == graph && fused == 0);
    assert_eq!((counted().checked, counted().refused), (1, 1));
    let (published, fused) = publish_or_keep(&graph, graph.clone(), 3, catalog, &stats);
    assert!(published == graph && fused == 3);
    assert_eq!((counted().checked, counted().refused), (2, 1));
    // A pass that fused nothing rewrote nothing.
    publish_or_keep(&graph, graph.clone(), 0, catalog, &stats);
    assert_eq!((counted().checked, counted().refused), (2, 1));
}

/// C03 (3.1): the validated graph passes are off unless enabled. Enabled,
/// they publish the fixture's graphs unchanged: no rejection, no node
/// removed, so the graphs and their tokens are the ones of the disabled
/// path.
#[test]
fn the_graph_passes_publish_the_fixture_graphs_unchanged() {
    let fixture = e2e_fixture().expect("fixture builds");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let graphs =
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build");
    let cache = ComponentGraphCache::default();
    let disabled = cache.optimize(&runtime, FirstNativeComponentGraphs::clone(&graphs));
    cache.set_graph_passes(true);
    let enabled = cache.optimize(&runtime, FirstNativeComponentGraphs::clone(&graphs));
    assert!(disabled.prefill == enabled.prefill && disabled.decode == enabled.decode);
    assert_eq!(
        (enabled.prefill_node_count, enabled.decode_node_count),
        (graphs.prefill_node_count, graphs.decode_node_count)
    );
    assert_eq!(cache.rewrite_stats().refused, 0);
    // The other pinned Components whose checked-in Wasm fixtures build graphs
    // from this Qwen-shaped configuration (Gemma and OLMo need their own
    // architecture configuration, so they are not covered here): their graphs
    // must come out of the passes unchanged too.
    #[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
    {
        let pinned: [(&[u8], &[u8]); 4] = [
            (
                include_bytes!("../../../../fixtures/components/deepseek-real.component.wasm"),
                include_bytes!(
                    "../../../../fixtures/components/deepseek-real.component.wasm.magnetar-component.yaml"
                ),
            ),
            (
                include_bytes!("../../../../fixtures/components/llama-real.component.wasm"),
                include_bytes!(
                    "../../../../fixtures/components/llama-real.component.wasm.magnetar-component.yaml"
                ),
            ),
            (
                include_bytes!("../../../../fixtures/components/mistral-real.component.wasm"),
                include_bytes!(
                    "../../../../fixtures/components/mistral-real.component.wasm.magnetar-component.yaml"
                ),
            ),
            (
                include_bytes!("../../../../fixtures/components/smollm2-graph.component.wasm"),
                include_bytes!(
                    "../../../../fixtures/components/smollm2-graph.component.wasm.magnetar-component.yaml"
                ),
            ),
        ];
        for (bytes, manifest) in pinned {
            let digest = crate::ComponentDigest::sha256(bytes);
            let trust = crate::ComponentTrustStore::default().trust_digest(&digest.value);
            crate::first_native_runtime::component_graphs::register_inference_component_artifact(
                bytes.to_vec(),
                manifest.to_vec(),
                &trust,
            )
            .expect("the pinned Component registers");
            let mut config = crate::first_native_runtime::production::architecture_config_from_first_native_model_config(
                &fixture.config,
            );
            config.hidden_activation = Some("silu".into());
            let (built, _, _) = crate::first_native_runtime::component_graphs::build_first_native_graphs_from_named_component(
                &digest,
                &config,
                &fixture.identity,
                2,
            )
            .expect("the pinned Component builds its graphs");
            let cache = ComponentGraphCache::default();
            let disabled = cache.optimize(&runtime, FirstNativeComponentGraphs::clone(&built));
            cache.set_graph_passes(true);
            let enabled = cache.optimize(&runtime, FirstNativeComponentGraphs::clone(&built));
            assert!(
                disabled.prefill == enabled.prefill && disabled.decode == enabled.decode,
                "the passes changed the graphs of {digest:?}"
            );
            assert_eq!(
                (enabled.prefill_node_count, enabled.decode_node_count),
                (built.prefill_node_count, built.decode_node_count),
                "the passes removed nodes of {digest:?}"
            );
            assert_eq!(cache.rewrite_stats().refused, 0);
        }
    }
}

/// C03 (3.1): greedy generation on the production-shaped Qwen fixture
/// produces the same tokens with the validated graph passes on and off.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn greedy_tokens_are_the_same_with_the_graph_passes_on_and_off() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let load = || {
        let mut model = ProductionLoadedModel::load(
            fixture.clone(),
            &payload_source,
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
            Arc::new(ReferenceCpuProvider::new()),
        )
        .expect("production loading succeeds");
        model.set_prefill_buckets(Vec::new());
        model
    };
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi there".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(6),
        max_generation_millis: None,
    };
    let mut off = load();
    off.graph_cache.set_graph_passes(false);
    let off_tokens = off
        .generate(request(), None)
        .unwrap()
        .result
        .output
        .generated_token_ids;
    let mut on = load();
    on.graph_cache.set_graph_passes(true);
    let on_tokens = on
        .generate(request(), None)
        .unwrap()
        .result
        .output
        .generated_token_ids;
    assert!(!off_tokens.is_empty());
    assert_eq!(on_tokens, off_tokens);
    assert_eq!(on.graph_cache.rewrite_stats().refused, 0);
}

/// `graph` with a branch nothing reads: two `silu`s over the LM head's
/// input, under the names `dead.0` and `dead.1`.
fn with_unread_branch(graph: &ExecutionGraph) -> ExecutionGraph {
    let mut graph = graph.clone();
    let producer = |edge: &TensorEdgeId| {
        graph
            .nodes
            .values()
            .find(|node| node.outputs.contains(edge))
            .expect("the edge is produced")
    };
    let mut read = producer(&TensorEdgeId::new("logits")).inputs[0].clone();
    for name in ["dead.0", "dead.1"] {
        let (id, out) = (ExecutionNodeId::new(name), TensorEdgeId::new(name));
        let mut edge = graph.edges[&read].clone();
        edge.id = out.clone();
        edge.logical_tensor_id = name.into();
        edge.producer = Some(id.clone());
        edge.consumers.clear();
        let source = graph.edges.get_mut(&read).unwrap();
        if !source.consumers.is_empty() {
            source.consumers.insert(id.clone());
        }
        let node = ExecutionNode::new(
            id.clone(),
            OperatorId::magnetar("silu", 1, OperatorFamily::Activation),
        )
        .with_input(read)
        .with_output(out.clone());
        graph.edges.insert(out.clone(), edge);
        graph.nodes.insert(id, node);
        read = out;
    }
    graph
}

fn with_unread_branches(graphs: &FirstNativeComponentGraphs) -> FirstNativeComponentGraphs {
    FirstNativeComponentGraphs {
        prefill: with_unread_branch(&graphs.prefill),
        prefill_node_count: graphs.prefill_node_count + 2,
        decode: with_unread_branch(&graphs.decode),
        decode_node_count: graphs.decode_node_count + 2,
    }
}

/// C03 (3.1): the Runtime names what it reads, so an unread branch is
/// removed from cached graphs. The plan key tells the two graphs apart.
#[test]
fn the_graph_passes_remove_an_unread_branch_from_cached_graphs() {
    let fixture = e2e_fixture().expect("fixture builds");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let graphs =
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build");
    let branched = with_unread_branches(&graphs);
    let cache = ComponentGraphCache::default();
    let original = cache
        .prepare(&runtime, FirstNativeComponentGraphs::clone(&graphs), 2)
        .expect("graphs");
    cache.set_graph_passes(true);
    let pruned = cache
        .prepare(&runtime, FirstNativeComponentGraphs::clone(&branched), 2)
        .expect("graphs");
    assert_eq!(cache.rewrite_stats().refused, 0);
    // With the passes on, the cached graphs are the original graphs, so they
    // carry the original fingerprint. The branched content is fingerprinted
    // directly: with `MAGNETAR_GRAPH_PASSES=1` every prepare prunes, so no
    // prepared graph is a passes-off reference.
    assert_eq!(pruned.fingerprint, original.fingerprint);
    assert_ne!(pruned.fingerprint, graph_content_fingerprint(&branched));
    assert!(pruned.graphs.prefill == original.graphs.prefill);
    assert!(pruned.graphs.decode == original.graphs.decode);
    assert_eq!(
        (
            pruned.graphs.prefill_node_count,
            pruned.graphs.decode_node_count
        ),
        (
            original.graphs.prefill_node_count,
            original.graphs.decode_node_count
        )
    );
}

/// Adds to `graph` a node that appends to the KV cache and that nothing
/// reads: it copies a KV-appending node's operator and inputs, and writes a
/// fresh KV edge whose only effect is the cache.
fn with_unread_kv_append(graph: &ExecutionGraph) -> ExecutionGraph {
    let mut graph = graph.clone();
    let write = graph
        .nodes
        .values()
        .find(|node| {
            node.outputs
                .iter()
                .any(|edge| graph.edges[edge].kv_cache.is_some())
        })
        .expect("the graph appends to its KV cache")
        .clone();
    let (id, out) = (
        ExecutionNodeId::new("kv.append"),
        TensorEdgeId::new("kv.append.out"),
    );
    let mut edge = graph.edges[&write.outputs[0]].clone();
    edge.id = out.clone();
    edge.logical_tensor_id = "kv.append.out".into();
    edge.producer = Some(id.clone());
    edge.consumers.clear();
    edge.aliasing = TensorAliasing::None;
    let mut node = ExecutionNode::new(id.clone(), write.operator.clone());
    node.attributes = write.attributes.clone();
    for input in &write.inputs {
        let source = graph.edges.get_mut(input).unwrap();
        if !source.consumers.is_empty() {
            source.consumers.insert(id.clone());
        }
        node = node.with_input(input.clone());
    }
    graph.edges.insert(out.clone(), edge);
    graph.nodes.insert(id, node.with_output(out));
    graph
}

/// The Runtime roots a cached graph at `logits` alone. A KV
/// append whose only effect is the cache must survive the passes.
#[test]
fn the_graph_passes_keep_a_kv_append_nobody_reads() {
    let fixture = e2e_fixture().expect("fixture builds");
    let graph = first_native_component_graphs_for_prompt(&fixture, 2)
        .expect("component graphs build")
        .decode;
    let branched = with_unread_kv_append(&graph);
    let cache = ComponentGraphCache::default();
    let (published, removed) = cache.run_graph_passes(&branched);
    assert_eq!(cache.rewrite_stats().refused, 0);
    assert_eq!(removed, 0);
    assert!(published == branched);
    assert!(
        published
            .nodes
            .contains_key(&ExecutionNodeId::new("kv.append"))
    );
}

/// C03 (3.1): a graph with no `logits` edge has outputs the Runtime cannot
/// name, so every edge nobody reads stays a root and nothing is removed.
#[test]
fn a_graph_whose_outputs_cannot_be_named_keeps_every_unread_edge() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut graph = with_unread_branch(
        &first_native_component_graphs_for_prompt(&fixture, 2)
            .expect("component graphs build")
            .decode,
    );
    let logits = TensorEdgeId::new("logits");
    let renamed = TensorEdgeId::new("edge.other");
    let mut edge = graph.edges.remove(&logits).unwrap();
    edge.id = renamed.clone();
    graph.edges.insert(renamed.clone(), edge);
    for node in graph.nodes.values_mut() {
        for output in node.outputs.iter_mut().filter(|output| **output == logits) {
            *output = renamed.clone();
        }
    }
    let cache = ComponentGraphCache::default();
    let (published, removed) = cache.run_graph_passes(&graph);
    assert!(published == graph && removed == 0);
    assert_eq!(cache.rewrite_stats().refused, 0);
}

/// C03 (3.1): an extend graph keeps every row of its logits.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn the_graph_passes_remove_an_unread_branch_from_an_extend_graph() {
    let fixture = e2e_fixture().expect("fixture builds");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let graph =
        crate::first_native_runtime::component_graphs::build_first_native_extend_graph_for_config(
            &fixture.config,
            &fixture.identity,
            2,
            3,
        )
        .expect("a real three-row extend graph builds");
    let cache = ComponentGraphCache::default();
    cache.set_graph_passes(true);
    let pruned = cache
        .prepare_extend(&runtime, with_unread_branch(&graph))
        .expect("graphs");
    assert!(pruned.graph == graph);
    assert_eq!(
        pruned.graph.edges[&TensorEdgeId::new("logits")]
            .descriptor
            .shape
            .dimensions[0],
        3
    );
    assert_eq!(cache.rewrite_stats().refused, 0);
}

/// C03 (3.1): generation from pruned cached graphs, KV writes included,
/// gives the tokens of the graphs the Component built.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn generation_from_pruned_graphs_gives_the_same_tokens() {
    let (fixture, payload_source) = production_shaped_canonical_fixture();
    let load = || {
        let mut model = ProductionLoadedModel::load(
            fixture.clone(),
            &payload_source,
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
            Arc::new(ReferenceCpuProvider::new()),
        )
        .expect("production loading succeeds");
        model.set_prefill_buckets(Vec::new());
        model
    };
    let request = || ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi there".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(6),
        max_generation_millis: None,
    };
    let mut reference = load();
    let expected = reference
        .generate(request(), None)
        .unwrap()
        .result
        .output
        .generated_token_ids;
    let [length] = reference.graph_cache.prompt_lengths()[..] else {
        panic!("one prompt length is cached");
    };

    let mut pruned = load();
    pruned.graph_cache.set_graph_passes(true);
    let graphs =
        first_native_component_graphs_for_prompt(&fixture, length).expect("component graphs build");
    let runtime = build_runtime_with_model_execution_engine(&fixture);
    let cached = Arc::new(
        pruned
            .graph_cache
            .prepare(&runtime, with_unread_branches(&graphs), length)
            .expect("graphs"),
    );
    for graph in [&cached.graphs.prefill, &cached.graphs.decode] {
        assert!(!graph.nodes.contains_key(&ExecutionNodeId::new("dead.0")));
    }
    pruned.graph_cache.insert(length, Arc::clone(&cached));
    let tokens = pruned
        .generate(request(), None)
        .unwrap()
        .result
        .output
        .generated_token_ids;
    assert!(!expected.is_empty());
    assert_eq!(tokens, expected);
    assert!(cached.preparations() > 0, "the pruned graphs were run");
    assert_eq!(pruned.graph_cache.rewrite_stats().refused, 0);
}

/// C02 (2.2): a cached binding to a revoked Kernel is not reused. The
/// registry keeps the revoked Kernel's generation active, so only the
/// trust check (not the binding's generation check) tells the plan apart.
#[test]
fn a_cached_binding_to_a_revoked_kernel_is_not_reused() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    let plans = graphs
        .plans
        .lock()
        .unwrap()
        .last()
        .expect("plans were cached")
        .1
        .clone();
    assert!(plan_bindings_current(runtime.kernel_registry(), &plans));
    let kernel = plans
        .decode
        .node_bindings
        .first()
        .expect("the decode plan binds at least one node")
        .kernel
        .clone();
    runtime
        .kernel_registry_mut()
        .revoke_kernel(&kernel, "owner revoked the kernel");
    assert!(!plan_bindings_current(runtime.kernel_registry(), &plans));
}

/// C02 (2.2): a cached plan whose declared workspace the runtime's memory no
/// longer admits is not reused. The plans are prepared again, and the copy
/// that memory admits is reused afterwards.
#[test]
fn cached_plans_are_rechecked_against_the_memory_admission_on_reuse() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (1, 0));
    // A 1 KiB runtime, and a cached plan that declares a 2 KiB workspace.
    *runtime.memory_mut() = crate::memory::MemoryManager::new(crate::memory::MemoryManagerConfig {
        max_runtime_bytes: Some(1024),
        ..crate::memory::MemoryManagerConfig::default()
    });
    {
        let mut slot = graphs.plans.lock().unwrap();
        let (_, plans) = slot.last_mut().expect("plans were cached");
        plans
            .prefill
            .memory_requirements
            .workspace_upper_bound_bytes = Some(2048);
    }
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

/// A Device next to the Reference CPU one, whose availability the test sets.
struct SwitchableDevice {
    metadata: DeviceMetadata,
    availability: Mutex<DeviceAvailability>,
}

impl SwitchableDevice {
    fn set(&self, state: DeviceAvailability) {
        *self.availability.lock().unwrap() = state;
    }
}

impl Device for SwitchableDevice {
    fn metadata(&self) -> &DeviceMetadata {
        &self.metadata
    }
    fn availability(&self) -> DeviceAvailability {
        *self.availability.lock().unwrap()
    }
}

/// Reference CPU, exposing one more Device of its own that the plans do not
/// use unless the test binds them to it.
struct TwoDeviceProvider {
    inner: ReferenceCpuProvider,
    extra: Arc<SwitchableDevice>,
}

impl Provider for TwoDeviceProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        let mut devices = self.inner.devices();
        devices.push(self.extra.clone());
        devices
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.inner.execution_api()
    }
}

fn extra_device(state: DeviceAvailability) -> Arc<SwitchableDevice> {
    Arc::new(SwitchableDevice {
        metadata: DeviceMetadata::new(
            DeviceId::new("reference-cpu:extra"),
            "Extra device",
            DeviceType::Cpu,
            REFERENCE_CPU_PROVIDER_NAME,
        ),
        availability: Mutex::new(state),
    })
}

fn two_device_runtime(fixture: &E2eFixture, extra: Arc<SwitchableDevice>) -> Runtime {
    let provider = Arc::new(TwoDeviceProvider {
        inner: ReferenceCpuProvider::new(),
        extra,
    });
    build_runtime_with_model_execution_engine_and_provider(fixture, provider).unwrap()
}

/// A Device the plans do not use, unavailable or saturated, cannot refuse
/// plans that run entirely on the healthy Device of their Provider.
#[test]
fn a_device_the_plans_do_not_use_cannot_refuse_them() {
    for state in [
        DeviceAvailability::Unavailable,
        DeviceAvailability::Saturated,
    ] {
        let fixture = e2e_fixture().expect("fixture builds");
        let extra = extra_device(state);
        let extra_id = extra.metadata.id.clone();
        let mut runtime = two_device_runtime(&fixture, extra);
        let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
        let graphs = CachedGraphs::new(
            first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
        );
        let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
        assert_eq!(provider_device_states(&runtime, &provider).len(), 2);
        let plans = graphs
            .prepared_plans(&runtime, &instance, 2, &provider)
            .expect("plans bound to a healthy Device are prepared");
        for plan in [&plans.prefill, &plans.decode] {
            assert!(
                plan.node_bindings
                    .iter()
                    .any(|binding| binding.device.is_some())
            );
            assert!(!plan.node_bindings.iter().any(|binding| matches!(
                &binding.device,
                Some(device) if device.id() == &extra_id
            )));
        }
    }
}

/// A plan bound to a Device that stops accepting work is refused: the
/// Device-level guard reads the Devices the plan names.
#[test]
fn a_plan_bound_to_an_unavailable_device_is_refused() {
    let fixture = e2e_fixture().expect("fixture builds");
    let extra = extra_device(DeviceAvailability::Available);
    let mut runtime = two_device_runtime(&fixture, extra.clone());
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let plans = graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    let mut plan = plans.prefill.clone();
    for binding in &mut plan.node_bindings {
        binding.device = Some(DeviceBinding::new(extra.metadata.id.clone()));
    }
    let devices = plan_device_ids(&plan);
    assert_eq!(devices, vec![extra.metadata.id.clone()]);

    let healthy = live_first_native_plan_context(
        &runtime,
        &provider,
        &devices,
        PreparedExecutionPhase::Prefill,
        2,
    );
    assert!(healthy.device_ready && healthy.provider_ready);
    extra.set(DeviceAvailability::Unavailable);
    let context = live_first_native_plan_context(
        &runtime,
        &provider,
        &devices,
        PreparedExecutionPhase::Prefill,
        2,
    );
    assert!(!context.device_ready && !context.provider_ready);
    assert!(matches!(
        plan.execute_ready_path(&context),
        Err(PreparedExecutionPlanError::PlanNotReadyForExecution)
    ));
}

/// A plan that names no Device has nothing whose availability is known, so
/// no Device state refuses it.
#[test]
fn a_plan_naming_no_device_is_not_refused_by_device_states() {
    let fixture = e2e_fixture().expect("fixture builds");
    let extra = extra_device(DeviceAvailability::Unavailable);
    let mut runtime = two_device_runtime(&fixture, extra);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let plans = graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    let mut plan = plans.prefill.clone();
    for binding in &mut plan.node_bindings {
        binding.device = None;
    }
    let devices = plan_device_ids(&plan);
    assert!(devices.is_empty());
    let context = live_first_native_plan_context(
        &runtime,
        &provider,
        &devices,
        PreparedExecutionPhase::Prefill,
        2,
    );
    assert!(context.device_ready && context.provider_ready);
    plan.execute_ready_path(&context)
        .expect("no named Device leaves nothing to refuse the plan");
}

/// The plan cache key keeps every Device of the Provider: a state change of
/// an unused Device re-prepares the cached plans, which are then accepted.
#[test]
fn an_unused_device_change_re_prepares_the_cached_plans() {
    let fixture = e2e_fixture().expect("fixture builds");
    let extra = extra_device(DeviceAvailability::Available);
    let mut runtime = two_device_runtime(&fixture, extra.clone());
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graphs = CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 2).expect("component graphs build"),
    );
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .unwrap();
    extra.set(DeviceAvailability::Unavailable);
    graphs
        .prepared_plans(&runtime, &instance, 2, &provider)
        .expect("plans bound to the healthy Device are prepared again and accepted");
    assert_eq!((graphs.preparations(), graphs.invalidations()), (2, 1));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn extend_cache_keys_keep_length_and_prompt_families_separate() {
    let fixture = e2e_fixture().expect("fixture builds");
    let graph =
        crate::first_native_runtime::component_graphs::build_first_native_extend_graph_for_config(
            &fixture.config,
            &fixture.identity,
            2,
            3,
        )
        .expect("a real three-row extend graph builds");
    assert_eq!(
        graph
            .edges
            .get(&TensorEdgeId::new("input.token_ids"))
            .unwrap()
            .descriptor
            .shape
            .dimensions,
        [3],
        "the stored graph really has the row count its key claims"
    );
    let extend = Arc::new(CachedExtendGraph::new(graph));
    let cache = ComponentGraphCache::default();
    cache.insert_extend(3, Arc::clone(&extend));

    assert!(Arc::ptr_eq(&cache.get_extend(3).unwrap(), &extend));
    assert!(cache.get_extend(4).is_none());

    let pair = Arc::new(CachedGraphs::new(
        first_native_component_graphs_for_prompt(&fixture, 3).expect("component graphs build"),
    ));
    cache.insert(3, Arc::clone(&pair));
    assert!(Arc::ptr_eq(&cache.get(3).unwrap(), &pair));
    assert!(Arc::ptr_eq(&cache.get_extend(3).unwrap(), &extend));
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn extend_plan_cache_reuses_only_current_bindings() {
    let fixture = e2e_fixture().expect("fixture builds");
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let graph =
        crate::first_native_runtime::component_graphs::build_first_native_extend_graph_for_config(
            &fixture.config,
            &fixture.identity,
            2,
            3,
        )
        .expect("a real three-row extend graph builds");
    let cached = CachedExtendGraph::new(graph);
    let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);

    let first = cached
        .prepared_plan(
            &runtime,
            &instance,
            3,
            &provider,
            runtime.kernel_registry().pins(),
        )
        .unwrap();
    let second = cached
        .prepared_plan(
            &runtime,
            &instance,
            3,
            &provider,
            runtime.kernel_registry().pins(),
        )
        .unwrap();
    assert_eq!(first, second);
    assert_eq!((cached.preparations(), cached.invalidations()), (1, 0));

    runtime.kernel_registry_mut().set_provider_features(
        provider.clone(),
        std::collections::BTreeSet::<String>::new(),
    );
    let third = cached
        .prepared_plan(
            &runtime,
            &instance,
            3,
            &provider,
            runtime.kernel_registry().pins(),
        )
        .expect("changed bindings are prepared again");
    assert_eq!((cached.preparations(), cached.invalidations()), (2, 1));

    // Isolate the trust guard from the registry-revision key: revocation also
    // bumps that key, but this assertion fails if the guard itself is removed.
    let kernel = third
        .node_bindings
        .first()
        .expect("the extend plan binds at least one node")
        .kernel
        .clone();
    runtime
        .kernel_registry_mut()
        .revoke_kernel(&kernel, "owner revoked the kernel");
    assert!(!prepared_plan_bindings_current(
        runtime.kernel_registry(),
        &third
    ));
}

/// A replay reads no registry: a revocation drops what was captured.
#[test]
fn a_revocation_drops_every_captured_step() {
    let mut lifecycle = ReplayingLifecycle::new();
    let mut request = lifecycle.start("selection-change", None);
    lifecycle.decode(&mut request, 4);
    let held = |lifecycle: &ReplayingLifecycle| {
        let state = lifecycle.executor.state.lock().unwrap();
        state.captures.keys().cloned().collect::<BTreeSet<_>>()
    };
    let before = held(&lifecycle);
    assert!(!before.is_empty());

    lifecycle.decode(&mut request, 1);
    assert_eq!(held(&lifecycle), before);

    let mut unknown = request.plans.decode.node_bindings[0].kernel.clone();
    unknown.name = "unrelated".into();
    lifecycle
        .runtime
        .kernel_registry_mut()
        .revoke_kernel(&unknown, "test");
    lifecycle.decode(&mut request, 1);
    assert!(held(&lifecycle).is_disjoint(&before));
}

/// A pin swap bumps no revocation epoch: a plan still made under the old pins
/// replays its captured step. A plan made under the new pins captures again,
/// and the old capture is released.
#[test]
fn a_pin_swap_drops_the_captured_steps_of_the_old_pins() {
    let mut lifecycle = ReplayingLifecycle::new();
    let mut request = lifecycle.start("pin-swap", None);
    lifecycle.decode(&mut request, 4);
    let held = |lifecycle: &ReplayingLifecycle| {
        let state = lifecycle.executor.state.lock().unwrap();
        state.captures.keys().cloned().collect::<BTreeSet<_>>()
    };
    let before = held(&lifecycle);
    assert!(!before.is_empty());
    let old_pins = request.plans.decode.pin_set.id();

    // A kernel no decode node binds: the pin set changes, the bindings do not.
    let mut pinned = crate::reference_cpu::reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.operator.name() == "concat")
        .expect("Reference CPU implements concat");
    pinned.id.name = "test.pinned/concat".into();
    pinned.id.conformance_profile = None;
    let kernel = pinned.id.clone();
    let registry = lifecycle.runtime.kernel_registry_mut();
    registry
        .register_external_advertisement(pinned)
        .expect("registers");
    registry.pin_kernel(&kernel).expect("pins");

    lifecycle.decode(&mut request, 1);
    assert_eq!(held(&lifecycle), before);

    request.plans = first_native_plans_for_prompt(
        &lifecycle.runtime,
        &lifecycle.fixture,
        &lifecycle.instance,
        request.request.input_token_ids.len() as u64,
    )
    .unwrap();
    assert_ne!(request.plans.decode.pin_set.id(), old_pins);
    lifecycle.decode(&mut request, 1);
    assert!(held(&lifecycle).is_disjoint(&before));
}
