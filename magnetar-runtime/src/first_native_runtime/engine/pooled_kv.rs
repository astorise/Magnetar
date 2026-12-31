//! Pooled KV store sets: release of the sets the pool dropped, and reclaiming a step.

use super::*;

impl E2eRuntimeModelExecutionEngine {
    /// Releases the stores of sets the pool dropped.
    pub(in crate::first_native_runtime) fn release_pooled_kv_sets(
        &self,
        runtime: &mut Runtime,
        sets: &[PooledKvSet],
    ) {
        if sets.is_empty() {
            return;
        }
        let Some(provider) = self
            .kv_pool
            .provider()
            .and_then(|binding| resolve_kernel_execution_provider(runtime, &binding).ok())
        else {
            return;
        };
        for set in sets {
            self.step_replay.release_prefill_set(set.id);
            // The set's decode recordings, then the intermediates they
            // replay against (`reuse-decode-captures-across-requests`).
            self.step_replay.release_pooled_decode_set(set.id);
            let prefix = pooled_decode_set_prefix(set.id);
            let namespaced: Vec<TensorResourceId> = runtime
                .memory()
                .tensor_residencies()
                .filter(|residency| residency.tensor.as_str().starts_with(&prefix))
                .map(|residency| residency.tensor.clone())
                .collect();
            let inputs = self.step_replay.take_set_inputs(set.id);
            for resource in namespaced.iter().chain(&inputs) {
                release_pending_kv_resource(runtime, &provider, resource);
            }
            // A layer that reuses an earlier layer's K/V has no store.
            for (layer, width) in self.fixture.config.kv_row_widths().iter().enumerate() {
                if width.is_none() {
                    continue;
                }
                for role in ["k", "v"] {
                    release_pending_kv_resource(
                        runtime,
                        &provider,
                        &pooled_kv_store_id(set.id, layer, role),
                    );
                }
            }
        }
    }

    /// Releases the store sets the pool keeps for later requests, and the
    /// recorded passes of several sessions, which any later one makes again.
    /// Says whether there was anything.
    pub(in crate::first_native_runtime) fn release_free_kv_sets(
        &self,
        runtime: &mut Runtime,
    ) -> bool {
        let freed = self.kv_pool.drain_free();
        self.release_pooled_kv_sets(runtime, &freed);
        self.step_replay.release_passes_of_several_sessions();
        let provider = (self.step_replay.shared_passes_provider())
            .and_then(|binding| resolve_kernel_execution_provider(runtime, &binding).ok());
        let left = provider.is_some_and(|it| self.release_ended_shared_passes(runtime, &it));
        left || !freed.is_empty()
    }

    /// [`Self::execute_step`]; a step that lacks memory is retried once after
    /// the pool's free store sets are released.
    pub(in crate::first_native_runtime) fn execute_step_reclaiming(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        mut execution_plan: Option<&mut PreparedExecutionPlan>,
        selecting: Option<&crate::SamplingRequest>,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        match self.execute_step(
            runtime,
            request,
            generated_tokens,
            execution_plan.as_deref_mut(),
            selecting,
        ) {
            Err(InferenceApiError::MemoryAdmissionFailed { reason }) => {
                if !self.release_free_kv_sets(runtime) {
                    return Err(InferenceApiError::MemoryAdmissionFailed { reason });
                }
                self.execute_step(
                    runtime,
                    request,
                    generated_tokens,
                    execution_plan,
                    selecting,
                )
            }
            result => result,
        }
    }
}
