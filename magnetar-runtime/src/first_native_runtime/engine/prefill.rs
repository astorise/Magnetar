//! Prefill graph execution: runs a prompt's graph and binds its intermediates.

use super::*;

impl E2eRuntimeModelExecutionEngine {
    /// Runs a prefill: per node, or for a bucketed prefill whose stores
    /// are pooled, along its recording's sequence (`replay-bucketed-prefill`):
    /// the first prefill of a key runs per node keeping its intermediates,
    /// the second runs inside a step capture, later ones replay it. A
    /// replay may select a greedy token on the Device, returned with the
    /// output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_prefill_graph(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        graph_length: u64,
        padded: bool,
        bucketed: bool,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        selecting: Option<&DeviceSelectionPlan<'_>>,
    ) -> Result<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>), InferenceApiError> {
        let prompt_tokens = request.input_token_ids.len() as u64;
        let sampled_row = prompt_tokens.saturating_sub(1);
        // Right padding: the bucket's last rows repeat the last prompt
        // token; no real row reads them.
        let ids_tensor = HostTensor::new(
            [graph_length],
            super::super::prefill_buckets::pad_prompt_ids(
                &request.input_token_ids,
                graph_length as usize,
            ),
        )
        .map_err(runtime_generation_failed)?;
        let row_tensor =
            HostTensor::new([1], vec![sampled_row as f32]).map_err(runtime_generation_failed)?;
        let ids_edge = TensorEdgeId::new("input.token_ids");
        let row_edge = TensorEdgeId::new(super::super::prefill_buckets::LOGITS_ROW_INPUT);
        let recording = self.prefill_recording_key(
            runtime,
            execution_plan,
            graphs,
            graph_length,
            bucketed,
            kv_stores,
        )?;
        let namespace = super::super::prefill_buckets::bucket_namespace(graph_length);
        let stage = recording
            .as_ref()
            .map(|key| self.step_replay.prefill_stage(key));
        let mut keeps_intermediates =
            matches!(stage, Some(RecordingStage::Warm | RecordingStage::Capture));
        match (&recording, stage) {
            (Some(key), Some(RecordingStage::Replay(recorded))) => {
                // The padding rows' outputs are never read: the packed
                // matmuls skip them (`PADDING_ROWS_ATTRIBUTE`).
                if let Some(output) = replay_recorded_step(
                    runtime,
                    &recorded.0,
                    vec![ids_tensor.clone(), row_tensor.clone()],
                    graph_length - prompt_tokens,
                    false,
                    selecting,
                )? {
                    self.step_replay.touch_prefill_namespace(graph_length);
                    return Ok(output);
                }
                // Invalidated: run per node, and capture again later.
                self.step_replay.invalidate_prefill(key);
                keeps_intermediates = true;
            }
            (Some(key), Some(RecordingStage::Capture)) => {
                let captured = self.capture_step(
                    runtime,
                    StepToCapture {
                        cache: &kv_state.cache,
                        graph: &graphs.prefill,
                        memo: &graphs.prefill_memo,
                        inputs: vec![
                            (
                                ids_edge.clone(),
                                TensorResourceId::new(format!("{namespace}.{ids_edge}")),
                                ids_tensor.clone(),
                            ),
                            (
                                row_edge.clone(),
                                TensorResourceId::new(format!("{namespace}.{row_edge}")),
                                row_tensor.clone(),
                            ),
                        ],
                        input_owner: MemoryAllocationOwner::Session(namespace.clone()),
                        resident: BTreeMap::new(),
                        kv_history: None,
                        position: 0,
                        resource_namespace: Some(&namespace),
                        advancing_attributes: &[
                            super::super::prefill_buckets::PADDING_ROWS_ATTRIBUTE,
                        ],
                    },
                    execution_plan,
                    model_instance,
                    node_events,
                    kv_stores,
                )?;
                match captured {
                    Some((recorded, output)) => {
                        trace_step_capture("captured", format!("prefill of {graph_length} rows"));
                        self.step_replay.record_prefill(key.clone(), recorded);
                        self.step_replay.touch_prefill_namespace(graph_length);
                        return Ok((output, None));
                    }
                    None => {
                        self.step_replay.decline_prefill(key.clone());
                        keeps_intermediates = false;
                    }
                }
            }
            _ => {}
        }
        let mut inputs = BTreeMap::from([(ids_edge, ids_tensor)]);
        if graphs.logits_row {
            inputs.insert(row_edge, row_tensor);
        }
        let output = execute_first_native_graph_namespaced(
            runtime,
            &self.fixture,
            model_instance,
            &kv_state.cache,
            &graphs.prefill,
            execution_plan,
            inputs,
            None,
            Some(0),
            node_events,
            // Only the last prompt row's logits are sampled (the graph's
            // one row with a logits row gather).
            if padded && !graphs.logits_row {
                MaterializedEdges::Row(&["logits"], sampled_row)
            } else {
                MaterializedEdges::LastRow(&["logits"])
            },
            Some(&graphs.prefill_memo),
            kv_stores,
            keeps_intermediates.then_some(namespace.as_str()),
            true,
        )?;
        if let Some(key) = recording.filter(|_| keeps_intermediates) {
            self.step_replay.prefill_warmed(key);
            self.step_replay.touch_prefill_namespace(graph_length);
            self.bound_prefill_intermediates(runtime, &output.3, graph_length);
        }
        Ok((output, None))
    }

    /// Keeps the bucket namespaces' intermediates within their budget
    /// (`MAGNETAR_PREFILL_REPLAY_BYTES`): releases the least recently used
    /// buckets' recordings and intermediates, never `current`'s.
    pub(super) fn bound_prefill_intermediates(
        &self,
        runtime: &mut Runtime,
        provider: &ProviderBinding,
        current: u64,
    ) {
        let budget = self
            .step_replay
            .0
            .prefill_intermediate_bytes
            .load(Ordering::Relaxed);
        let held = |runtime: &Runtime, bucket: u64| -> u64 {
            let owner = MemoryAllocationOwner::Session(
                super::super::prefill_buckets::bucket_namespace(bucket),
            );
            runtime
                .memory()
                .allocations()
                .filter(|allocation| {
                    allocation.state == MemoryAllocationState::Active
                        && allocation.request.owner == owner
                })
                .map(|allocation| allocation.request.size_bytes)
                .sum()
        };
        let buckets = self.step_replay.prefill_namespaces();
        let mut total: u64 = buckets.iter().map(|bucket| held(runtime, *bucket)).sum();
        let Ok(executor) = resolve_kernel_execution_provider(runtime, provider) else {
            return;
        };
        for bucket in buckets {
            if total <= budget {
                break;
            }
            if bucket == current {
                continue;
            }
            total = total.saturating_sub(held(runtime, bucket));
            self.step_replay.release_prefill_bucket(bucket);
            let prefix = format!(
                "{}.",
                super::super::prefill_buckets::bucket_namespace(bucket)
            );
            let resources: Vec<TensorResourceId> = runtime
                .memory()
                .tensor_residencies()
                .filter(|residency| residency.tensor.as_str().starts_with(&prefix))
                .map(|residency| residency.tensor.clone())
                .collect();
            for resource in &resources {
                release_pending_kv_resource(runtime, &executor, resource);
            }
            trace_step_capture(
                "released",
                format!("prefill intermediates of {bucket} rows"),
            );
        }
    }

    /// The recording key of a prefill that can be recorded: bucketed, with
    /// the logits row gather, pooled stores, prefill replay on, and a
    /// Provider that captures steps.
    pub(super) fn prefill_recording_key(
        &self,
        runtime: &Runtime,
        execution_plan: &PreparedExecutionPlan,
        graphs: &CachedGraphs,
        graph_length: u64,
        bucketed: bool,
        kv_stores: Option<KvStoreSpec>,
    ) -> Result<Option<PrefillRecordingKey>, InferenceApiError> {
        let Some(set) = kv_stores.and_then(|spec| spec.pool_set) else {
            return Ok(None);
        };
        if !bucketed || !graphs.logits_row || !self.step_replay.prefill_enabled() {
            return Ok(None);
        }
        // A replay would bypass the executor that binds and stages the
        // recurrent state.
        if graphs.recurrent || graphs.history_input {
            trace_step_capture("not captured", "prefill with Runtime-owned state");
            return Ok(None);
        }
        let Some(provider) = execution_plan
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone())
        else {
            return Ok(None);
        };
        if !resolve_kernel_execution_provider(runtime, &provider)?.supports_step_capture() {
            return Ok(None);
        }
        Ok(Some((
            graphs.prefill_memo.fingerprint(&graphs.prefill).clone(),
            graph_length,
            set,
            execution_plan.pin_set.id(),
        )))
    }

    /// The rows of the pooled store set a request of `rows_needed` rows
    /// takes: its capacity bucket, never past the model's context when that
    /// holds the request.
    pub(super) fn pooled_kv_capacity(&self, rows_needed: u64) -> u64 {
        let context = self.fixture.config.architecture.context_length;
        match kv_capacity_bucket(rows_needed) {
            bucket if context >= rows_needed => bucket.min(context),
            bucket => bucket,
        }
    }

    /// A prefill's in-place KV stores: a pooled store set of the request's
    /// capacity bucket for a bucketed prefill (`replay-bucketed-prefill`),
    /// stores of exactly `rows_needed` rows owned by the request otherwise,
    /// or when the pool cannot hold the set.
    pub(in crate::first_native_runtime) fn prefill_kv_stores(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        bucketed: bool,
        rows_needed: u64,
        execution_plan: &PreparedExecutionPlan,
    ) -> Result<KvStoreSpec, InferenceApiError> {
        let key = Self::kv_state_key(request);
        let provider = execution_plan
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone());
        let (precisions, fallbacks) =
            self.request_kv_precisions(runtime, request, provider.as_ref());
        for fallback in &fallbacks {
            eprintln!("[kv precision] request {}: {fallback}", request.request_id);
        }
        let (set, capacity, dropped) = match (bucketed, provider) {
            (true, Some(provider)) => {
                let capacity = self.pooled_kv_capacity(rows_needed);
                // The pool-set bytes are accounted at the same Provider
                // report the dispatch admits each store at
                // (`quantize-kv-history` 1.6). The dispatch resolves the
                // same execution API and fails without it, so a resolution
                // failure propagates here rather than silently falling
                // back to the formula accounting. This resolution runs for
                // f32 stores too (where no report is asked): the dispatch
                // resolves the same binding from the same registration
                // right after (`graph_execution.rs`, `provider_binding`), so
                // a request that resolves here fails no earlier than it
                // would have, and one that would fail there fails here
                // with the same error.
                //
                // One Provider per plan (`node_bindings.first()` is the
                // Provider of every store): the dispatch admits every node
                // through the single executor resolved from that same first
                // binding (`graph_execution.rs`, "Every node in this graph
                // binds to the same Provider"), so accounting each store at
                // this Provider is accounting it at the Provider it is
                // admitted at. A store the report refuses is an error, not
                // a formula fallback (`kv_set_bytes`).
                let execution_api = resolve_kernel_execution_provider(runtime, &provider)?;
                let (set, dropped) = self.kv_pool.acquire(
                    &key,
                    capacity,
                    precisions,
                    self.kv_set_bytes(capacity, precisions, Some(execution_api.as_ref()))?,
                    provider,
                );
                (set, capacity, dropped)
            }
            // Not pooled: a set the key still holds goes back to the pool.
            _ => (None, rows_needed, self.kv_pool.release(&key)),
        };
        self.release_pooled_kv_sets(runtime, &dropped);
        Ok(match set {
            Some(set) => KvStoreSpec {
                capacity,
                pool_set: Some(set),
                precisions,
            },
            None => KvStoreSpec {
                precisions,
                ..KvStoreSpec::owned(rows_needed)
            },
        })
    }
}
