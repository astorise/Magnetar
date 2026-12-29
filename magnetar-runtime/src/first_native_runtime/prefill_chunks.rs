//! Chunked prefill (`chunk-long-prefills`): a prompt longer than the chunk
//! length runs as consecutive passes of one prefill graph of the chunk
//! length. Each pass continues the KV history the passes before it wrote in
//! place, at its own start position, so the activations a pass holds are
//! bounded by the chunk length instead of the prompt's. The last pass is
//! right-padded to the chunk length like a bucketed prefill
//! (`replay-bucketed-prefill`), so every pass shares one graph and one plan.
//! Graphs with recurrent state only use this path when every chunk is full:
//! padding would otherwise advance that state beyond the prompt.
//! A 1.19 Component on the Reference CPU can instead build unpadded graphs
//! for each copy-history boundary and stage their state until final commit.

use super::*;

/// The chunk length used when `MAGNETAR_PREFILL_CHUNK` is unset.
pub(crate) const DEFAULT_PREFILL_CHUNK: u64 = 2048;

/// The chunk length this process uses: `MAGNETAR_PREFILL_CHUNK` (`0` turns
/// chunking off), else [`DEFAULT_PREFILL_CHUNK`].
pub(crate) fn prefill_chunk_from_env() -> u64 {
    parse_prefill_chunk(std::env::var("MAGNETAR_PREFILL_CHUNK").ok().as_deref())
}

/// Parses a chunk length; a missing or malformed value gives the default.
pub(crate) fn parse_prefill_chunk(configured: Option<&str>) -> u64 {
    configured
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PREFILL_CHUNK)
}

/// The passes of a chunked prefill of `prompt_tokens` tokens: each pass's
/// first prompt row and its real (unpadded) row count. Empty when the
/// prompt or the chunk is empty.
pub(crate) fn chunk_spans(prompt_tokens: u64, chunk: u64) -> Vec<(u64, u64)> {
    if chunk == 0 {
        return Vec::new();
    }
    (0..prompt_tokens.div_ceil(chunk))
        .map(|pass| {
            let start = pass * chunk;
            (start, chunk.min(prompt_tokens - start))
        })
        .collect()
}

/// The rows a chunked prefill of `prompt_tokens` tokens writes to each KV
/// store: every pass's rows, the last pass's padding included.
pub(crate) fn chunked_rows(prompt_tokens: u64, chunk: u64) -> u64 {
    prompt_tokens.div_ceil(chunk.max(1)) * chunk
}

/// Whether a prefill graph can continue a history its earlier passes wrote:
/// every `attention` node reads its K and V from KV-history edges, and
/// those edges feed nothing but attention. An attention reading K or V
/// computed from the pass's own rows only (an expanded latent attention,
/// whose history holds the latent rows) would not see the earlier passes.
pub(crate) fn prefill_continues_history(graph: &ExecutionGraph) -> bool {
    let is_kv_edge = |edge: &TensorEdgeId| {
        graph
            .edges
            .get(edge)
            .is_some_and(|edge| edge.kv_cache.is_some())
    };
    let attentions: Vec<&ExecutionNode> = graph
        .nodes
        .values()
        .filter(|node| node.operator.name() == "attention")
        .collect();
    !attentions.is_empty()
        && attentions.iter().all(|node| {
            node.inputs.len() >= 3 && is_kv_edge(&node.inputs[1]) && is_kv_edge(&node.inputs[2])
        })
        && super::engine::kv_edges_feed_only_attention(graph)
}

/// Conservative continuation profile for recurrent prefills. A recurrent
/// slot alone does not promise that running a graph in chunks is equivalent:
/// unknown operators, noncausal attention, or state transformed elsewhere
/// must keep the existing single-pass behavior. This profile covers the
/// token-wise composition and direct Mamba-2 state bindings qualified by the
/// mixed-model continuation test.
pub(crate) fn recurrent_prefill_continues_history(graph: &ExecutionGraph) -> bool {
    if !prefill_continues_history(graph) {
        return false;
    }
    let Ok(bindings) = graph.recurrent_state_bindings() else {
        return false;
    };
    let mut mixers = 0;
    for node in graph.nodes.values() {
        if node.operator.namespace() != "magnetar:operator" || node.operator.version() != 1 {
            return false;
        }
        match node.operator.name() {
            "mamba2-mixer" => {
                mixers += 1;
                for index in [1, 2] {
                    let Some((input, output)) = node.inputs.get(index).zip(node.outputs.get(index))
                    else {
                        return false;
                    };
                    if !bindings.iter().any(|binding| {
                        binding.input_edge == *input && binding.output_edge == *output
                    }) || graph.edges.get(input).is_none_or(|edge| {
                        edge.consumers.len() != 1 || !edge.consumers.contains(&node.id)
                    }) || graph
                        .edges
                        .get(output)
                        .is_none_or(|edge| !edge.consumers.is_empty())
                    {
                        return false;
                    }
                }
            }
            "attention" => {
                if node.attributes.get("causal") != Some(&OperatorAttributeValue::Boolean(true))
                    || node.attributes.get("attention_mask_kind")
                        != Some(&OperatorAttributeValue::String("causal".into()))
                {
                    return false;
                }
            }
            "matmul" | "matmul-residual" => {
                let expected_inputs = if node.operator.name() == "matmul" {
                    2
                } else {
                    3
                };
                if node.inputs.len() != expected_inputs
                    || !node.inputs[1].as_str().starts_with("weight.")
                {
                    return false;
                }
            }
            "embedding" => {
                if node.inputs.len() != 2
                    || match node.inputs[0].as_str() {
                        "input.token_ids" => node.inputs[1].as_str() != "weight.token_embedding",
                        super::prefill_buckets::LOGITS_ROW_INPUT => false,
                        _ => true,
                    }
                {
                    return false;
                }
            }
            "rmsnorm" => {
                if node.inputs.len() != 2 || !node.inputs[1].as_str().starts_with("weight.") {
                    return false;
                }
            }
            "moe-experts" => {
                if node.inputs.len() < 4
                    || node
                        .inputs
                        .iter()
                        .skip(2)
                        .any(|edge| !edge.as_str().starts_with("weight."))
                {
                    return false;
                }
            }
            "residual-add" | "add" | "activation" => {}
            _ => return false,
        }
    }
    mixers > 0 && bindings.len() == mixers * 2
}

/// Inputs shared by every graph in one copy-history prefill attempt.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct HistoryPrefillAttempt<'a> {
    pub(super) fixture: &'a E2eFixture,
    pub(super) instance: &'a ModelInstanceId,
    pub(super) cache: &'a KvCacheId,
    pub(super) baseline: &'a ExecutionGraph,
    pub(super) tokens: u64,
    pub(super) chunk: u64,
}

/// Execute unpadded copy-history chunks as one uncommitted attempt. Every
/// transition is validated and the caller's plan is replaced only on success.
/// On failure all staged state owned by this attempt is discarded. The final
/// KV and recurrent state remain pending for the normal generation commit.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn execute_history_prefill_attempt<Build, Inputs>(
    runtime: &mut Runtime,
    attempt: &HistoryPrefillAttempt<'_>,
    plan: &mut PreparedExecutionPlan,
    events: &mut Vec<PerNodeCausalEvent>,
    stats: crate::sampling::SharedDeviceSelectionStats,
    mut build_graph: Build,
    mut inputs_for: Inputs,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError>
where
    Build: FnMut(u64, u64) -> Result<ExecutionGraph, InferenceApiError>,
    Inputs: FnMut(u64, u64) -> Result<BTreeMap<TensorEdgeId, HostTensor>, InferenceApiError>,
{
    let fail = |reason: &str| InferenceApiError::GraphPlanningFailed {
        reason: reason.into(),
    };
    if attempt.tokens == 0 || attempt.chunk == 0 {
        return Err(fail("history prefill requires nonempty chunks"));
    }
    let provider = plan
        .scope
        .provider
        .clone()
        .ok_or_else(|| fail("prefill plan has no Provider"))?;
    if provider.as_str() != REFERENCE_CPU_PROVIDER_NAME {
        return Err(fail(
            "history-aware chunking is qualified only for the Reference CPU Provider",
        ));
    }
    let executor = resolve_kernel_execution_provider(runtime, &provider)?;
    let cache = runtime.kv_cache(attempt.cache)?;
    if !cache.layer_resources.is_empty()
        || !cache.recurrent_resources.is_empty()
        || !cache.pending_recurrent_resources.is_empty()
    {
        return Err(InferenceApiError::KvCacheUnavailable {
            reason: "history prefill requires a fresh session cache".into(),
        });
    }
    let mut candidate = plan.clone();
    let mut history: Option<LayerKvMap> = None;
    let mut previous: Option<(ExecutionGraph, u64, u64)> = None;
    let result = (|| {
        let mut last = None;
        for (start, rows) in chunk_spans(attempt.tokens, attempt.chunk) {
            let graph = build_graph(rows, start)?;
            if let Some((old, position, count)) = &previous {
                super::history_decode_planning::advance_first_native_history_prefill_plan(
                    runtime,
                    attempt.instance,
                    old,
                    *position,
                    *count,
                    &graph,
                    start,
                    rows,
                    &mut candidate,
                )?;
            } else {
                super::history_decode_planning::start_first_native_history_prefill_plan(
                    runtime,
                    attempt.instance,
                    attempt.baseline,
                    attempt.tokens,
                    &graph,
                    rows,
                    &mut candidate,
                )?;
            }
            let pass = execute_first_native_graph_namespaced(
                runtime,
                attempt.fixture,
                attempt.instance,
                attempt.cache,
                &graph,
                &mut candidate,
                inputs_for(start, rows)?,
                history.as_ref(),
                Some(start),
                events,
                MaterializedEdges::Row(&["logits"], rows - 1),
                None,
                None,
                None,
                true,
            )?;
            // Every pass materializes its own logits row (`Row` above) on
            // the host; count the row where this pass materializes it. The
            // step accounting in engine.rs counts no read-back for a
            // multi-pass prefill, so each pass -- the last included -- is
            // counted here, exactly once.
            if let Some(logits) = pass.1.get(&TensorEdgeId::new("logits")) {
                let values = logits.data.len() as u64;
                if let Ok(mut stats) = stats.lock() {
                    stats.full_row_readbacks += 1;
                    stats.logit_values_read += values;
                }
            }
            if pass.3 != provider {
                if let Ok(actual) = resolve_kernel_execution_provider(runtime, &pass.3) {
                    release_staged_history(runtime, &actual, &pass.2, None);
                }
                return Err(fail("history prefill changed Provider"));
            }
            if pass.2.is_empty() || pass.2.values().any(|state| state.rows.is_some()) {
                release_staged_history(runtime, &executor, &pass.2, history.as_ref());
                return Err(fail(
                    "history prefill produced incompatible pending resources",
                ));
            }
            if let Some(old) = history.replace(pass.2.clone()) {
                release_staged_history(runtime, &executor, &old, history.as_ref());
            }
            previous = Some((graph, start, rows));
            last = Some(pass);
        }
        last.ok_or_else(|| fail("history prefill produced no chunks"))
    })();
    match result {
        Ok(output) => {
            *plan = candidate;
            Ok(output)
        }
        Err(error) => {
            if let Some(history) = &history {
                release_staged_history(runtime, &executor, history, None);
            }
            super::recurrent_state::discard_recurrent_state(runtime, &executor, attempt.cache);
            Err(error)
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn release_staged_history(
    runtime: &mut Runtime,
    executor: &Arc<dyn ProviderExecutionApi>,
    history: &LayerKvMap,
    keep: Option<&LayerKvMap>,
) {
    let retained: BTreeSet<_> = keep
        .into_iter()
        .flat_map(|layers| layers.values())
        .flat_map(|state| [state.k.clone(), state.v.clone()])
        .collect();
    let released: BTreeSet<_> = history
        .values()
        .flat_map(|state| [state.k.clone(), state.v.clone()])
        .filter(|id| !retained.contains(id))
        .collect();
    for id in released {
        release_pending_kv_resource(runtime, executor, &id);
    }
}

impl E2eRuntimeModelExecutionEngine {
    /// A chunked prefill: the passes of [`chunk_spans`], each running the
    /// `chunk`-row prefill graph over its prompt rows, right-padded, with
    /// the KV history of the passes before it and its first row's position.
    /// Every pass selects its last real row's logits; the last pass's are
    /// the prefill's. The history ends at the prompt's last row: the last
    /// pass's padding rows lie beyond it, and decode writes over them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_chunked_prefill(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        chunk: u64,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: KvStoreSpec,
    ) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
        let prompt_tokens = request.input_token_ids.len() as u64;
        let ids_edge = TensorEdgeId::new("input.token_ids");
        let row_edge = TensorEdgeId::new(super::prefill_buckets::LOGITS_ROW_INPUT);
        let mut history: Option<LayerKvMap> = None;
        let mut output = None;
        for (start, rows) in chunk_spans(prompt_tokens, chunk) {
            let ids = &request.input_token_ids[start as usize..(start + rows) as usize];
            let ids_tensor = HostTensor::new(
                [chunk],
                super::prefill_buckets::pad_prompt_ids(ids, chunk as usize),
            )
            .map_err(runtime_generation_failed)?;
            let mut inputs = BTreeMap::from([(ids_edge.clone(), ids_tensor)]);
            if graphs.logits_row {
                inputs.insert(
                    row_edge.clone(),
                    HostTensor::new([1], vec![(rows - 1) as f32])
                        .map_err(runtime_generation_failed)?,
                );
            }
            let mut pass = execute_first_native_graph_namespaced(
                runtime,
                &self.fixture,
                model_instance,
                &kv_state.cache,
                &graphs.prefill,
                execution_plan,
                inputs,
                history.as_ref(),
                Some(start),
                node_events,
                if graphs.logits_row {
                    MaterializedEdges::LastRow(&["logits"])
                } else {
                    MaterializedEdges::Row(&["logits"], rows - 1)
                },
                Some(&graphs.prefill_memo),
                Some(kv_stores),
                None,
                true,
            )?;
            // Every pass materializes its own logits row (`LastRow`/`Row`
            // above) on the host; count the row where this pass
            // materializes it. The step accounting in engine.rs counts no
            // read-back for a multi-pass prefill, so each pass -- the last
            // included -- is counted here, exactly once.
            if let Some(logits) = pass.1.get(&TensorEdgeId::new("logits")) {
                let values = logits.data.len() as u64;
                self.step_replay.count_device_selection(|stats| {
                    stats.full_row_readbacks += 1;
                    stats.logit_values_read += values;
                });
            }
            // The history ends at this pass's last real row.
            for layer in pass.2.values_mut() {
                if layer.rows.is_some() {
                    layer.rows = Some(start + rows);
                }
            }
            history = Some(pass.2.clone());
            output = Some(pass);
        }
        output.ok_or_else(|| InferenceApiError::GenerationFailed {
            reason: "a chunked prefill needs at least one prompt token".into(),
        })
    }
}

#[cfg(test)]
mod tests;
