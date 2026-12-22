//! Last-row selection of graph bindings, and the commit of verified rows.

use super::*;

/// [`materialize_first_native_graph_bindings`] for only the last row of
/// each rank-2 binding.
/// The nodes that may run on one row of their first input only: the LM
/// head behind each edge of which only one row is materialized (a
/// prefill's logits), when the head is a row-wise matmul reached directly
/// or through row-wise unary nodes ([`super::super::prefill_buckets::logits_head`]).
/// Each output row of those nodes depends on the same input row alone, so
/// the selected row is unchanged, and the nodes after the head then
/// process one row too.
pub(in crate::first_native_runtime) fn last_row_heads(
    graph: &ExecutionGraph,
    materialized_rows: &[&str],
) -> BTreeSet<ExecutionNodeId> {
    materialized_rows
        .iter()
        .filter_map(|edge| {
            super::super::prefill_buckets::logits_head(graph, &TensorEdgeId::new(*edge))
                .map(|(head, _)| head)
        })
        .collect()
}

/// Replaces a rank-2 `value` of more than one row by its last row. A
/// resident value's row is read back (one row, a few KB) and goes to the
/// Kernel as a fresh input.
pub(in crate::first_native_runtime) fn last_row_only(
    provider: &dyn ProviderExecutionApi,
    value: &mut NodeValue,
    row: Option<u64>,
) -> Result<(), InferenceApiError> {
    let (rows, cols) = value.rows_cols()?;
    if rows <= 1 {
        return Ok(());
    }
    let row = row.unwrap_or(rows - 1);
    let row = match value {
        NodeValue::Host(tensor) => {
            let start = usize::try_from(row * cols).ok();
            let end = usize::try_from((row + 1) * cols).ok();
            start
                .zip(end)
                .and_then(|(start, end)| tensor.data.get(start..end))
                .and_then(|row| HostTensor::new([1, cols], row.to_vec()).ok())
        }
        NodeValue::Resident { id, .. } => (row < rows)
            .then(|| provider.read_tensor_rows(id, row, 1))
            .flatten(),
    }
    .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
        reason: "the last row of a matmul input could not be read".into(),
    })?;
    *value = NodeValue::Host(row);
    Ok(())
}

pub(in crate::first_native_runtime) fn materialize_last_rows(
    provider: &dyn ProviderExecutionApi,
    bindings: &BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    row: Option<u64>,
) -> Result<BTreeMap<TensorEdgeId, HostTensor>, InferenceApiError> {
    let mut materialized = BTreeMap::new();
    for (edge_id, (resource_id, shape)) in bindings {
        let rows = shape.first().copied().unwrap_or(0);
        // A single row is the selected one (the LM head already read it).
        let row = if rows == 1 {
            0
        } else {
            row.unwrap_or(rows.saturating_sub(1))
        };
        let tensor = (shape.len() == 2 && row < rows)
            .then(|| provider.read_tensor_rows(resource_id, row, 1))
            .flatten()
            .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "no last row materialized for graph edge '{edge_id}' (resource '{resource_id}', shape {shape:?})"
                ),
            })?;
        materialized.insert(edge_id.clone(), tensor);
    }
    Ok(materialized)
}

/// Refuses a verified commit that adopts `rows` of the `processed` rows its
/// pass ran, when the graphs carry recurrent state. The pass publishes one
/// final recurrent state for all its rows, rejected ones included, so a
/// partial adoption would keep a state no accepted sequence reached. Only a
/// commit of the whole pass is supported for such graphs.
pub(in crate::first_native_runtime) fn refuse_partial_recurrent_commit(
    recurrent: bool,
    processed: u32,
    rows: u32,
) -> Result<(), InferenceApiError> {
    if recurrent && rows < processed {
        return Err(InferenceApiError::KvCacheUnavailable {
            reason: format!(
                "partial verified commit of recurrent state ({rows} of {processed} rows) is not supported"
            ),
        });
    }
    Ok(())
}

impl E2eRuntimeModelExecutionEngine {
    /// Commits the first `rows` rows of a verification pass's pending state
    /// and the tokens they accept (`accepted`, ending with the correction).
    /// The pass wrote `start + k + 1` rows in place; only the pending token's
    /// row and the accepted drafts' rows are adopted, so the valid row count
    /// becomes `start + rows` and the cache count advances by `rows`. Rows
    /// the pass wrote beyond that are never adopted and never counted.
    ///
    /// `generated_before` must equal the committed tokens before the pass,
    /// as for [`RuntimeModelExecutionEngine::commit_generation_step`]. On
    /// failure the pending state is kept for retry or discard.
    ///
    /// `recurrent` and `processed` (the pass's row count) guard a partial
    /// adoption: see [`refuse_partial_recurrent_commit`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::first_native_runtime) fn commit_verified_rows(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_before: &[TokenId],
        accepted: &[TokenId],
        start: u64,
        rows: u32,
        recurrent: bool,
        processed: u32,
    ) -> Result<(), InferenceApiError> {
        self.validate_kv_request_owner(request)?;
        let mut state = self.take_pending_kv_state(runtime, request)?;
        if state.generated.0.as_slice() != generated_before {
            self.store_pending_kv_state(request, state)?;
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "verified commit history does not match the pending generation".into(),
            });
        }
        let validation = (|| -> Result<(), InferenceApiError> {
            // Refused before any promotion, with the pending state kept.
            refuse_partial_recurrent_commit(recurrent, processed, rows)?;
            if state.layer_kv.is_empty()
                || state.layer_kv.values().any(|layer| layer.rows.is_none())
            {
                return Err(InferenceApiError::KvCacheUnavailable {
                    reason: "a verification pass commits only in-place KV rows".into(),
                });
            }
            runtime.kv_cache_can_append(&state.cache, rows)?;
            Ok(())
        })();
        if let Err(error) = validation {
            self.store_pending_kv_state(request, state)?;
            return Err(error);
        }
        for layer in state.layer_kv.values_mut() {
            layer.rows = Some(start + u64::from(rows));
        }
        state.layer_kv = match self.promote_pending_kv_resources(runtime, &state) {
            Ok(layers) => layers,
            Err(error) => {
                self.store_pending_kv_state(request, state)?;
                return Err(error);
            }
        };
        runtime.append_decode_kv_cache(&state.cache, rows)?;
        let mut next_generated = state.generated.clone();
        Arc::make_mut(&mut next_generated.0).extend_from_slice(accepted);
        state.generated = next_generated;
        self.store_kv_state(request, state)
    }
}
