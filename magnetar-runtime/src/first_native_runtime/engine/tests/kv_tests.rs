//! Unit tests: KV pending writes, commit, rollback and cleanup.

use super::*;

#[test]
fn e2e_graph_executor_logits_provenance_requires_declared_output_edge() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_graph_executor_logits_provenance_requires_declared_output_edge(&fixture)
        .expect("graph executor never fabricates a 'logits' binding");
}

#[test]
fn e2e_generation_loop_executes_published_plan_bindings() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_generation_loop_executes_published_plan_bindings(&fixture)
        .expect("generation loop fails closed when a published plan binding is missing");
}

#[test]
fn e2e_kv_sampling_failure_leaves_cache_uncommitted() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_sampling_failure_leaves_cache_uncommitted(&fixture)
        .expect("a KV write with no commit call stays pending, never promoted");
}

#[test]
fn e2e_kv_cancelled_decode_does_not_corrupt_committed_cache() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_cancelled_decode_does_not_corrupt_committed_cache(&fixture)
        .expect("a cancelled decode's pending KV write does not alter the committed cache");
}

#[test]
fn e2e_kv_pending_write_is_memory_admitted_for_its_concatenated_size() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_pending_write_is_memory_admitted_for_its_concatenated_size(&fixture)
        .expect("decode's concatenated pending KV write is memory-admitted at its real size");
}

#[test]
fn e2e_kv_pending_write_allocation_is_released_on_discard() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_pending_write_allocation_is_released_on_discard(&fixture)
        .expect("discarding a pending KV state releases its admitted allocations");
}

#[test]
fn e2e_kv_partial_layer_failure_during_commit_rolls_back_cleanly() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_partial_layer_failure_during_commit_rolls_back_cleanly(&fixture).expect(
        "a partial-layer commit failure rolls back cleanly, without a mixed-generation cache",
    );
}

#[test]
fn failed_prefill_commit_releases_pending_kv_on_request_cleanup() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "prefill-commit-failure",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let step = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let pending = engine
        .pending_kv_states
        .lock()
        .unwrap()
        .get(&E2eRuntimeModelExecutionEngine::kv_state_key(&request))
        .unwrap()
        .layer_kv
        .get(&0)
        .unwrap()
        .clone();
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    assert!(provider.read_tensor(&pending.k).is_some());
    let _ = provider.release_tensor(&pending.v);
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[], 1, &step)
            .is_err()
    );
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
    assert!(
        provider.read_tensor(&pending.k).is_none(),
        "failed prefill leaked its pending key"
    );
}

#[test]
fn failed_prefill_graph_releases_partially_written_kv_on_request_cleanup() {
    let fixture = e2e_fixture().unwrap();
    for (copy_based, failed_weight) in [
        (true, "layers.0.self_attn.v_proj"),
        (true, "layers.0.mlp.down_proj"),
        (false, "layers.0.self_attn.v_proj"),
        (false, "layers.0.mlp.down_proj"),
    ] {
        let mut runtime = build_runtime_with_model_execution_engine(&fixture);
        let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
        let engine = if copy_based {
            new_copy_based_kv_lifecycle_engine(&fixture)
        } else {
            new_kv_lifecycle_engine(&fixture)
        };
        let request = kv_lifecycle_test_request(
            &fixture,
            &runtime,
            &instance,
            "partial-prefill-failure",
            None,
            &[1, 2],
        )
        .unwrap();
        let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
        let weight = runtime
            .model_instances()
            .instance(&instance)
            .unwrap()
            .definition()
            .resource_bindings
            .weights[failed_weight]
            .clone();
        let provider = resolve_kernel_execution_provider(
            &runtime,
            &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        )
        .unwrap();
        assert!(provider.release_tensor(&weight).unwrap());
        let error = engine
            .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
            .unwrap_err();
        assert!(error.to_string().contains(failed_weight), "{error}");
        let cache = runtime
            .kv_caches()
            .observations()
            .iter()
            .find_map(|observation| observation.cache.clone())
            .unwrap();
        let suffix = if copy_based { "pending" } else { "store" };
        let key = TensorResourceId::new(format!("kv.{cache}.layer0.k.{suffix}"));
        let value = TensorResourceId::new(format!("kv.{cache}.layer0.v.{suffix}"));
        engine
            .release_request_state(&mut runtime, &request)
            .unwrap();
        for id in [key, value] {
            assert!(provider.read_tensor(&id).is_none(), "leaked {id}");
            assert!(
                runtime.memory().tensor_residency(&id).is_none(),
                "leaked {id}"
            );
        }
        assert!(
            runtime.kv_cache(&cache).is_err(),
            "failed prefill left its cache"
        );
        let owned = runtime
            .memory()
            .allocations()
            .filter(|allocation| {
                allocation.state == MemoryAllocationState::Active
                    && allocation.request.owner == MemoryAllocationOwner::Session(cache.to_string())
            })
            .count();
        assert_eq!(owned, 0, "failed prefill left cache-owned allocations");
    }
}

#[test]
fn abandoned_prefill_cleanup_accepts_an_already_forgotten_cache() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "forgotten-prefill",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let step = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let cache = prefill_cache_id_from_step(&step).unwrap();
    let key = TensorResourceId::new(format!("kv.{cache}.layer0.k.pending"));
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    assert!(provider.read_tensor(&key).is_some());
    runtime.release_kv_cache(&cache).unwrap();
    runtime.kv_caches_mut().forget_released(&cache).unwrap();
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
    assert!(provider.read_tensor(&key).is_none());
}

#[test]
fn failed_decode_graph_preserves_committed_kv_and_can_retry() {
    let fixture = e2e_fixture().unwrap();
    for copy_based in [true, false] {
        let mut runtime = build_runtime_with_model_execution_engine(&fixture);
        let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
        let engine = if copy_based {
            new_copy_based_kv_lifecycle_engine(&fixture)
        } else {
            new_kv_lifecycle_engine(&fixture)
        };
        let request = kv_lifecycle_test_request(
            &fixture,
            &runtime,
            &instance,
            "partial-decode-failure",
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
        let before = runtime.kv_cache(&cache).unwrap().clone();
        let provider = resolve_kernel_execution_provider(
            &runtime,
            &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        )
        .unwrap();
        let binding = &before.layer_resources[&0];
        let committed_k = provider.read_tensor_rows(&binding.k, 0, 2).unwrap();
        let committed_v = provider.read_tensor_rows(&binding.v, 0, 2).unwrap();
        let expected = engine
            .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
            .unwrap()
            .logits;
        engine
            .discard_pending_kv_state(&mut runtime, &request)
            .unwrap();
        let weight = runtime
            .model_instances()
            .instance(&instance)
            .unwrap()
            .definition()
            .resource_bindings
            .weights["layers.0.mlp.down_proj"]
            .clone();
        let saved = provider.read_tensor(&weight).unwrap();
        assert!(provider.release_tensor(&weight).unwrap());
        let error = engine
            .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
            .unwrap_err();
        assert!(error.to_string().contains("down_proj"), "{error}");
        assert_eq!(runtime.kv_cache(&cache).unwrap(), &before);
        assert_eq!(
            provider.read_tensor_rows(&binding.k, 0, 2).unwrap(),
            committed_k
        );
        assert_eq!(
            provider.read_tensor_rows(&binding.v, 0, 2).unwrap(),
            committed_v
        );
        for role in ["k", "v"] {
            let id = TensorResourceId::new(format!("kv.{cache}.layer0.{role}.pending"));
            assert!(provider.read_tensor(&id).is_none(), "leaked {id}");
            assert!(
                runtime.memory().tensor_residency(&id).is_none(),
                "leaked {id}"
            );
        }
        provider.write_tensor(weight, saved).unwrap();
        let retried = engine
            .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
            .unwrap();
        assert_eq!(retried.logits, expected);
        engine
            .commit_generation_step(&mut runtime, &request, &[1], 2, &retried)
            .unwrap();
        engine
            .release_request_state(&mut runtime, &request)
            .unwrap();
    }
}

#[test]
fn failed_prefill_commit_can_retry_the_same_pending_state() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "prefill-retry",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let step = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let pending = engine
        .pending_kv_states
        .lock()
        .unwrap()
        .get(&E2eRuntimeModelExecutionEngine::kv_state_key(&request))
        .unwrap()
        .layer_kv
        .get(&0)
        .unwrap()
        .clone();
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let value = provider.read_tensor(&pending.v).unwrap();
    let _ = provider.release_tensor(&pending.v);
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[], 1, &step)
            .is_err()
    );
    provider.write_tensor(pending.v.clone(), value).unwrap();
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &step)
        .unwrap();
    let cache = prefill_cache_id_from_step(&step).unwrap();
    assert!(
        runtime
            .kv_cache(&cache)
            .unwrap()
            .layer_resources
            .contains_key(&0)
    );
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

#[test]
fn sealed_cache_rejects_decode_without_replacing_committed_kv() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "sealed-commit",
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
    let previous = runtime.kv_cache(&cache).unwrap().layer_resources.clone();
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let before = provider.read_tensor(&previous[&0].k).unwrap();
    let decode = engine
        .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
        .unwrap();
    runtime.seal_kv_cache(&cache).unwrap();
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
            .is_err()
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap().layer_resources, previous);
    assert_eq!(provider.read_tensor(&previous[&0].k).unwrap(), before);
    assert!(
        engine
            .pending_kv_states
            .lock()
            .unwrap()
            .contains_key(&E2eRuntimeModelExecutionEngine::kv_state_key(&request))
    );
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

#[test]
fn over_capacity_prefill_keeps_cache_empty_and_pending_state_reachable() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "capacity-commit",
        None,
        &[1, 2],
    )
    .unwrap();
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let step = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let cache = prefill_cache_id_from_step(&step).unwrap();
    runtime
        .kv_caches_mut()
        .cache_mut(&cache)
        .unwrap()
        .layout
        .token_capacity = 1;
    let before = runtime.kv_cache(&cache).unwrap().clone();
    let mut candidate = before.clone();
    assert!(candidate.complete_prefill(2).is_err());
    assert_eq!(candidate, before);
    assert!(
        engine
            .commit_generation_step(&mut runtime, &request, &[], 1, &step)
            .is_err()
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &before);
    assert!(
        engine
            .pending_kv_states
            .lock()
            .unwrap()
            .contains_key(&E2eRuntimeModelExecutionEngine::kv_state_key(&request))
    );
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}

#[test]
fn e2e_kv_double_commit_second_call_is_rejected() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_double_commit_second_call_is_rejected(&fixture)
        .expect("a second commit for an already-committed generation step is rejected");
}

#[test]
fn e2e_kv_double_abort_is_idempotent() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_double_abort_is_idempotent(&fixture)
        .expect("discarding a pending KV state twice in a row is idempotent");
}

#[test]
fn e2e_kv_stale_pending_state_does_not_survive_a_failed_retry() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_stale_pending_state_does_not_survive_a_failed_retry(&fixture)
        .expect("a stale pending KV write is discarded before a failed retry, not left to be wrongly committed");
}

#[test]
fn e2e_kv_wrong_session_reuse_is_rejected_by_compatibility() {
    let fixture = e2e_fixture().expect("fixture builds");
    check_kv_wrong_session_reuse_is_rejected_by_compatibility(&fixture)
        .expect("reusing one session's committed KV cache under another session's compatibility is rejected");
}

#[test]
fn same_request_id_cannot_reuse_or_discard_another_sessions_kv() {
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_with_model_execution_engine(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let engine = new_copy_based_kv_lifecycle_engine(&fixture);
    let session_a = create_inference_session(
        &mut runtime,
        kv_lifecycle_session_request(&fixture, &instance),
    )
    .unwrap();
    let session_b = create_inference_session(
        &mut runtime,
        kv_lifecycle_session_request(&fixture, &instance),
    )
    .unwrap();
    let request = kv_lifecycle_test_request(
        &fixture,
        &runtime,
        &instance,
        "same-request-id",
        Some(session_a),
        &[1, 2],
    )
    .unwrap();
    let mut other_session = request.clone();
    other_session.session = Some(session_b);
    let mut plans = first_native_plans_for_prompt(&runtime, &fixture, &instance, 2).unwrap();
    let prefill = engine
        .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
        .unwrap();
    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&request);
    assert!(
        engine
            .discard_pending_kv_state(&mut runtime, &other_session)
            .is_err()
    );
    assert!(
        engine
            .commit_generation_step(&mut runtime, &other_session, &[], 1, &prefill)
            .is_err()
    );
    assert!(
        engine
            .execute_generation_step(&mut runtime, &other_session, &[], Some(&mut plans.prefill))
            .is_err()
    );
    assert!(
        engine
            .release_request_state(&mut runtime, &other_session)
            .is_err()
    );
    assert!(engine.pending_kv_states.lock().unwrap().contains_key(&key));
    engine
        .commit_generation_step(&mut runtime, &request, &[], 1, &prefill)
        .unwrap();
    let cache = prefill_cache_id_from_step(&prefill).unwrap();
    let committed = runtime.kv_cache(&cache).unwrap().clone();
    assert_eq!(
        committed.compatibility.tokenizer_vocabulary_size,
        request.tokenizer.metadata.vocabulary_size
    );
    assert!(committed.compatibility.model_architecture.is_some());

    let mut other_component = engine.clone();
    other_component.component_digest = Some(ComponentDigest::sha256(b"different component"));
    assert!(
        other_component
            .decode_kv_state(&mut runtime, &request)
            .is_err()
    );
    assert!(
        other_component
            .release_request_state(&mut runtime, &request)
            .is_err()
    );
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &committed);

    let mut no_session = request.clone();
    no_session.session = None;
    let mut other_model = request.clone();
    other_model.model = GenerationModelReference::LoadedModelContext("other-model".into());
    let mut other_tokenizer = request.clone();
    other_tokenizer.tokenizer.tokenizer_id = TokenizerId::new("other-tokenizer").unwrap();
    let mut other_tokenizer_revision = request.clone();
    other_tokenizer_revision.tokenizer.metadata.revision = TokenizerRevision::new("r2").unwrap();
    let mut other_prompt = request.clone();
    other_prompt.input_token_ids[0] = 3;
    for (label, foreign) in [
        ("session", &other_session),
        ("missing session", &no_session),
        ("model", &other_model),
        ("tokenizer", &other_tokenizer),
        ("tokenizer revision", &other_tokenizer_revision),
        ("prompt", &other_prompt),
    ] {
        assert!(
            engine.decode_kv_state(&mut runtime, foreign).is_err(),
            "accepted {label}"
        );
        assert!(
            engine.release_request_state(&mut runtime, foreign).is_err(),
            "released {label}"
        );
        assert_eq!(runtime.kv_cache(&cache).unwrap(), &committed);
    }

    let decode = engine
        .execute_generation_step(&mut runtime, &request, &[1], Some(&mut plans.decode))
        .unwrap();
    let key = E2eRuntimeModelExecutionEngine::kv_state_key(&request);
    let pending = engine.pending_kv_states.lock().unwrap()[&key].clone();
    let provider = resolve_kernel_execution_provider(
        &runtime,
        &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let pending_key = pending.layer_kv[&0].k.clone();
    assert!(provider.read_tensor(&pending_key).is_some());
    assert!(
        engine
            .discard_pending_kv_state(&mut runtime, &other_session)
            .is_err()
    );
    assert!(
        engine
            .commit_generation_step(&mut runtime, &other_session, &[1], 2, &decode)
            .is_err()
    );
    assert!(
        engine
            .execute_generation_step(&mut runtime, &other_session, &[1], Some(&mut plans.decode))
            .is_err()
    );
    assert!(
        engine
            .release_request_state(&mut runtime, &other_session)
            .is_err()
    );
    assert!(engine.pending_kv_states.lock().unwrap().contains_key(&key));
    assert!(provider.read_tensor(&pending_key).is_some());
    assert_eq!(runtime.kv_cache(&cache).unwrap(), &committed);

    engine
        .commit_generation_step(&mut runtime, &request, &[1], 2, &decode)
        .unwrap();
    engine
        .release_request_state(&mut runtime, &request)
        .unwrap();
}
