use super::*;

/// `implement-production-qwen-model-loading` task group 6: production
/// weight materialization can proceed one tensor at a time from a bounded
/// payload source instead of requiring a whole-model `BTreeMap<String,
/// HostTensor>` upfront -- and every tensor is read from the payload
/// source exactly once, in the order given.
#[test]
fn stream_materialize_model_instance_weights_succeeds_and_reads_each_tensor_once() {
    let (mut runtime, instance, manifest, _executor) = streaming_materialization_fixture();
    let payload_source = RecordingPayloadSource::new(streaming_fixture_payload_bytes());

    stream_materialize_model_instance_weights(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &payload_source,
    )
    .expect("streaming materialization succeeds");

    assert_eq!(
        runtime.model_instance(&instance).unwrap().lifecycle(),
        ModelInstanceLifecycleState::Ready
    );
    assert_eq!(
        payload_source.call_log(),
        vec!["weight.a", "weight.b", "weight.c"],
        "each tensor must be read exactly once, in the manifest's own order"
    );
}

/// `support-qwen38-flash-next`, design D8: a table named as row-addressed is
/// mapped, not read and not staged: it becomes a row table on the instance,
/// holds no weight resource and no Memory Manager allocation, and reads its
/// rows from the mapping.
#[test]
fn a_row_addressed_table_is_mapped_and_never_staged() {
    let (mut runtime, instance, manifest, _executor) = streaming_materialization_fixture();
    let source = mapping_source(&["weight.b"], false);
    let allocated_before = active_allocation_bytes(&runtime);

    stream_materialize_model_instance_weights_with_row_tables(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &source,
        &std::collections::BTreeSet::from(["weight.b".to_string()]),
    )
    .expect("the table is mapped");

    let model_instance = runtime.model_instance(&instance).unwrap();
    assert_eq!(
        model_instance.lifecycle(),
        ModelInstanceLifecycleState::Ready
    );
    let bindings = &model_instance.definition().resource_bindings;
    assert!(
        !bindings.weights.contains_key("weight.b"),
        "no weight resource"
    );
    assert!(bindings.weights.contains_key("weight.a"));
    assert!(bindings.weights.contains_key("weight.c"));
    let table = model_instance.row_table("weight.b").expect("a row table");
    assert_eq!((table.rows(), table.columns()), (2, 2));
    assert_eq!(table.read_rows(&[1, 0]).unwrap(), [7.0, 8.0, 5.0, 6.0]);
    assert_eq!(
        source.inner.call_log(),
        vec!["weight.a", "weight.c"],
        "the table's bytes are never read whole"
    );
    // Two f32 weights of four values are all that was admitted.
    assert_eq!(active_allocation_bytes(&runtime) - allocated_before, 2 * 16);
}

#[test]
fn a_transposed_weight_maps_its_stored_rows_without_staging() {
    let mut manifest = manifest_with_tensors(vec![("weight.head", vec![2, 3])]);
    manifest.tensors[0].layout = Some(crate::packed_weight::TRANSPOSED_STORAGE_LAYOUT.into());
    let (mut runtime, instance, manifest, _) = streaming_materialization_fixture_for(manifest);
    let bytes = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let source = MappingPayloadSource {
        inner: RecordingPayloadSource::new(BTreeMap::from([("weight.head".into(), bytes)])),
        mapped: std::collections::BTreeSet::from(["weight.head".into()]),
        mapped_calls: std::sync::Mutex::new(Vec::new()),
        fail_mapping: false,
    };
    stream_materialize_model_instance_weights_with_row_tables(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &source,
        &std::collections::BTreeSet::from(["weight.head".into()]),
    )
    .unwrap();
    let model = runtime.model_instance(&instance).unwrap();
    let table = model.row_table("weight.head").unwrap().clone();
    assert!(table.has_transposed_storage());
    assert_eq!((table.rows(), table.columns()), (3, 2));
    assert_eq!(table.read_rows(&[2, 0]).unwrap(), [5.0, 6.0, 1.0, 2.0]);
    assert!(source.inner.call_log().is_empty());
    assert!(
        !model
            .definition()
            .resource_bindings
            .weights
            .contains_key("weight.head")
    );
    let hidden = HostTensor::new([1, 2], vec![1.0, 2.0]).unwrap();
    let projection = crate::project_row_table_reference_cpu(&mut runtime, &hidden, &table).unwrap();
    assert_eq!(projection.logits.shape, [1, 3]);
    assert_eq!(projection.logits.data, [5.0, 11.0, 17.0]);
}

#[test]
fn an_unmapped_transposed_weight_still_stages_its_logical_matrix() {
    let mut manifest = manifest_with_tensors(vec![("weight.head", vec![2, 3])]);
    manifest.tensors[0].layout = Some(crate::packed_weight::TRANSPOSED_STORAGE_LAYOUT.into());
    let (mut runtime, instance, manifest, executor) =
        streaming_materialization_fixture_for(manifest);
    let bytes = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let source = MappingPayloadSource {
        inner: RecordingPayloadSource::new(BTreeMap::from([("weight.head".into(), bytes)])),
        mapped: std::collections::BTreeSet::new(),
        mapped_calls: std::sync::Mutex::new(Vec::new()),
        fail_mapping: false,
    };
    stream_materialize_model_instance_weights_with_row_tables(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &source,
        &std::collections::BTreeSet::from(["weight.head".into()]),
    )
    .unwrap();
    let model = runtime.model_instance(&instance).unwrap();
    assert!(model.row_table("weight.head").is_none());
    let resource = &model.definition().resource_bindings.weights["weight.head"];
    let weight = executor.read_tensor(resource).unwrap();
    assert_eq!(weight.shape, [2, 3]);
    assert_eq!(weight.data, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    assert_eq!(source.inner.call_log(), ["weight.head"]);
}

#[test]
fn an_unknown_row_table_layout_is_rejected_before_mapping() {
    let mut manifest = manifest_with_tensors(vec![("weight.head", vec![2, 3])]);
    manifest.tensors[0].layout = Some("unknown-layout".into());
    let (mut runtime, instance, manifest, _) = streaming_materialization_fixture_for(manifest);
    let source = mapping_source(&["weight.head"], false);
    assert!(
        stream_materialize_model_instance_weights_with_row_tables(
            &mut runtime,
            &instance,
            "test",
            &manifest.tensors,
            &source,
            &std::collections::BTreeSet::from(["weight.head".into()]),
        )
        .is_err()
    );
    assert!(source.mapped_calls.lock().unwrap().is_empty());
    assert!(source.inner.call_log().is_empty());
    assert!(
        runtime
            .model_instance(&instance)
            .unwrap()
            .row_table("weight.head")
            .is_none()
    );
}

/// A source that cannot map a row-addressed table stages it as usual, so the
/// bundle still loads.
#[test]
fn a_row_addressed_table_a_source_cannot_map_is_staged_densely() {
    let (mut runtime, instance, manifest, _executor) = streaming_materialization_fixture();
    let source = mapping_source(&[], false);

    stream_materialize_model_instance_weights_with_row_tables(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &source,
        &std::collections::BTreeSet::from(["weight.b".to_string()]),
    )
    .expect("the table is staged");

    let model_instance = runtime.model_instance(&instance).unwrap();
    assert!(
        model_instance
            .definition()
            .resource_bindings
            .weights
            .contains_key("weight.b")
    );
    assert!(model_instance.row_table("weight.b").is_none());
    assert_eq!(
        source.inner.call_log(),
        vec!["weight.a", "weight.b", "weight.c"]
    );
}

/// A mapping that fails fails the load, and nothing it staged stays bound.
#[test]
fn a_failed_mapping_fails_the_load_and_binds_nothing() {
    let (mut runtime, instance, manifest, _executor) = streaming_materialization_fixture();
    let source = mapping_source(&["weight.b"], true);

    let error = stream_materialize_model_instance_weights_with_row_tables(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &source,
        &std::collections::BTreeSet::from(["weight.b".to_string()]),
    )
    .unwrap_err();
    assert!(
        matches!(error, InferenceApiError::ModelLoadingFailed { .. }),
        "{error:?}"
    );

    let model_instance = runtime.model_instance(&instance).unwrap();
    assert_eq!(
        model_instance.lifecycle(),
        ModelInstanceLifecycleState::Failed
    );
    let bindings = &model_instance.definition().resource_bindings;
    assert!(bindings.weights.is_empty() && bindings.row_tables.is_empty());
}

/// `execute-direct-quantized-weights`: a block-quantized, transposed-storage
/// weight is first offered packed; a Provider that declines it (Reference
/// CPU computes only from f32) receives the dequantized weight in its
/// declared, untransposed shape, admitted at its f32 size.
#[test]
fn stream_materialization_dequantizes_a_declined_packed_weight_into_its_declared_shape() {
    let mut manifest = manifest_with_tensors(vec![("weight.q", vec![32, 2])]);
    manifest.tensors[0].storage_dtype = ModelDType::Q8;
    manifest.tensors[0].layout = Some(crate::packed_weight::TRANSPOSED_STORAGE_LAYOUT.into());
    manifest.tensors[0].size_bytes = Some(68);
    let (mut runtime, instance, manifest, executor) =
        streaming_materialization_fixture_for(manifest);
    // Two stored rows of 32 quants: d = 0.5 then d = 2.0.
    let mut bytes = 0x3800_u16.to_le_bytes().to_vec();
    bytes.extend((0..32).map(|i| (i as i8 - 16) as u8));
    bytes.extend(0x4000_u16.to_le_bytes());
    bytes.extend((0..32).map(|i| (100 - i as i8) as u8));
    let payload_source =
        RecordingPayloadSource::new(BTreeMap::from([("weight.q".to_string(), bytes)]));

    stream_materialize_model_instance_weights(
        &mut runtime,
        &instance,
        "test",
        &manifest.tensors,
        &payload_source,
    )
    .expect("the declined packed weight materializes dequantized");

    assert_eq!(payload_source.call_log(), vec!["weight.q"], "read once");
    let resource = runtime
        .model_instance(&instance)
        .unwrap()
        .definition()
        .resource_bindings
        .weights["weight.q"]
        .clone();
    let stored = executor.read_tensor(&resource).expect("stored as f32");
    assert_eq!(stored.shape, vec![32, 2]);
    for k in 0..32 {
        assert_eq!(stored.data[k * 2], 0.5 * (k as f32 - 16.0));
        assert_eq!(stored.data[k * 2 + 1], 2.0 * (100.0 - k as f32));
    }
    assert_eq!(active_allocation_bytes(&runtime), 64 * 4);
    let report = runtime.model_instance(&instance).unwrap().weight_storage();
    assert_eq!(
        report.to_string(),
        "1 weights: 1 dequantized from q8_0 (declined by the Provider) 0.0 MiB"
    );
}

/// A transposed-storage layout on anything but a matrix, or an unknown
/// layout, is refused rather than read as untransposed bytes.
#[test]
fn materialization_rejects_unusable_storage_layouts() {
    for (shape, layout) in [
        (vec![64], crate::packed_weight::TRANSPOSED_STORAGE_LAYOUT),
        (vec![2, 2], "column-major-ish"),
    ] {
        let mut manifest = manifest_with_tensors(vec![("weight.a", shape)]);
        manifest.tensors[0].layout = Some(layout.into());
        let element_count: u64 = manifest.tensors[0].shape.iter().product();
        let payload_source = RecordingPayloadSource::new(BTreeMap::from([(
            "weight.a".to_string(),
            f32_tensor_bytes(&vec![1.0; element_count as usize]),
        )]));
        let error = crate::model_loading::host_tensor_from_payload_source(
            &manifest.tensors[0],
            &payload_source,
        )
        .expect_err("the layout is refused");
        assert!(
            error.to_string().contains("layout") || error.to_string().contains("transposed"),
            "{error}"
        );
    }
}

/// P0-C: `materialize_model_instance_weights` rejects content whose shape
/// disagrees with the manifest's declared shape for that tensor name, even
/// though this tensor has no content digest (permissive elsewhere, but not
/// for shape/dtype agreement).
#[test]
fn materialize_model_instance_weights_rejects_shape_mismatch() {
    let manifest = manifest_with_one_tensor(vec![2, 2], ModelDType::F32);
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    });
    let mut runtime = Runtime::builder()
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    let core = ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(core),
        &manifest,
    )
    .unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            ModelArchitectureImplementation {
                architecture: manifest.architecture.clone(),
                kind: ModelArchitectureImplementationKind::TestFixture,
                required_capabilities: Vec::new(),
            },
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();

    let wrong_shape_weights = BTreeMap::from([(
        "the-only-tensor".to_string(),
        HostTensor::new([3], vec![0.0, 0.0, 0.0]).unwrap(),
    )]);
    let error =
        materialize_model_instance_weights(&mut runtime, &instance, "test", &wrong_shape_weights)
            .unwrap_err();
    assert!(matches!(
        error,
        InferenceApiError::WeightShapeOrDtypeMismatch { .. }
    ));
}

/// P0-C: a tensor the manifest declares with a quantized (unsupported)
/// storage dtype is rejected even when the caller supplies well-formed,
/// correctly-shaped content -- this Runtime cannot legitimately
/// materialize that tensor as F32 at all, regardless of digest presence.
/// `F16`/`Bf16` are *not* rejected here since
/// `implement-production-qwen-model-loading` task group 5 made them
/// legitimate declared storage dtypes (explicit conversion to F32) -- see
/// `materialize_model_instance_weights_accepts_f16_and_bf16_declared_dtype`.
#[test]
fn materialize_model_instance_weights_rejects_quantized_declared_dtype() {
    // I8 (not F32/F16/BF16/Q8_0/Q4_K/Q5_K) stays genuinely unsupported --
    // Q8_0/Q4_K/Q5_K moved to their own dedicated dequantization coverage
    // once `support-gguf-quantized-tensor-dequantization` added real support for
    // them (a declared Q8_0/Q4_K/Q5_K tensor backed by already-dequantized
    // F32 content, exactly like F16/BF16 already worked, is now valid,
    // not a mismatch).
    let manifest = manifest_with_one_tensor(vec![2, 2], ModelDType::I8);
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    });
    let mut runtime = Runtime::builder()
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    let core = ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(core),
        &manifest,
    )
    .unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            ModelArchitectureImplementation {
                architecture: manifest.architecture.clone(),
                kind: ModelArchitectureImplementationKind::TestFixture,
                required_capabilities: Vec::new(),
            },
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();

    let well_formed_f32_weights = BTreeMap::from([(
        "the-only-tensor".to_string(),
        HostTensor::new([2, 2], vec![0.0, 0.0, 0.0, 0.0]).unwrap(),
    )]);
    let error = materialize_model_instance_weights(
        &mut runtime,
        &instance,
        "test",
        &well_formed_f32_weights,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        InferenceApiError::WeightShapeOrDtypeMismatch { .. }
    ));
}

/// `implement-production-qwen-model-loading` task 5.4: an F16/BF16 storage
/// dtype's explicit-conversion-to-F32 is recorded as a residency plan
/// diagnostic, never silent; an F32-storage manifest carries no such note.
#[test]
fn residency_plan_records_f16_bf16_conversion_diagnostic() {
    for (storage_dtype, expect_diagnostic) in [
        (ModelDType::F32, false),
        (ModelDType::F16, true),
        (ModelDType::Bf16, true),
    ] {
        let mut manifest = manifest_with_one_tensor(vec![2, 2], storage_dtype);
        manifest.storage_dtype = Some(storage_dtype);
        let mut coordinator = ModelLoadingCoordinator::new();
        coordinator.register_architecture(ModelArchitectureImplementation {
            architecture: manifest.architecture.clone(),
            kind: ModelArchitectureImplementationKind::TestFixture,
            required_capabilities: Vec::new(),
        });
        let request =
            ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
        let artifact_plan = manifest.residency_plan().unwrap();
        let plan = coordinator
            .plan(&request, &manifest, artifact_plan)
            .unwrap();
        let has_conversion_note = plan
            .diagnostics()
            .iter()
            .any(|note| note.contains("explicitly converted to F32"));
        assert_eq!(
            has_conversion_note, expect_diagnostic,
            "{storage_dtype:?}: unexpected diagnostic presence"
        );
    }
}

/// `implement-production-qwen-model-loading` task group 5: a tensor the
/// manifest declares with `F16`/`Bf16` storage materializes normally when
/// the caller supplies its already-converted `F32` content (the shape/
/// dtype gate `materialize_model_instance_weights_rejects_quantized_
/// declared_dtype` proves rejects `Q8` accepts `F16`/`Bf16` instead).
#[test]
fn materialize_model_instance_weights_accepts_f16_and_bf16_declared_dtype() {
    for storage_dtype in [ModelDType::F16, ModelDType::Bf16] {
        let manifest = manifest_with_one_tensor(vec![2, 2], storage_dtype);
        let mut coordinator = ModelLoadingCoordinator::new();
        coordinator.register_architecture(ModelArchitectureImplementation {
            architecture: manifest.architecture.clone(),
            kind: ModelArchitectureImplementationKind::TestFixture,
            required_capabilities: Vec::new(),
        });
        let mut runtime = Runtime::builder()
            .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
            .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
            .build()
            .unwrap();
        let core =
            ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
        let loaded = load_model(
            &mut coordinator,
            &mut runtime,
            ModelLoadingApiRequest::new(core),
            &manifest,
        )
        .unwrap();
        let instance = runtime
            .create_model_instance(
                &loaded,
                ModelArchitectureImplementation {
                    architecture: manifest.architecture.clone(),
                    kind: ModelArchitectureImplementationKind::TestFixture,
                    required_capabilities: Vec::new(),
                },
                ResourceAffinity::new(FallbackClass::Transparent),
            )
            .unwrap();

        let converted_weights = BTreeMap::from([(
            "the-only-tensor".to_string(),
            HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
        )]);
        materialize_model_instance_weights(&mut runtime, &instance, "test", &converted_weights)
            .unwrap_or_else(|error| {
                panic!("{storage_dtype:?}-declared tensor with converted F32 content must materialize: {error:?}")
            });
        assert_eq!(
            runtime.model_instance(&instance).unwrap().lifecycle(),
            ModelInstanceLifecycleState::Ready
        );
    }
}
