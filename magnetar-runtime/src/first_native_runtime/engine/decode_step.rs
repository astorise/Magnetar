//! Decode step preparation: prefill graph lengths and history-decode step inputs.

use super::*;

impl E2eRuntimeModelExecutionEngine {
    /// The prefill graph length for a prompt of `prompt_tokens` tokens
    /// ([`ComponentGraphCache::prefill_graph_length`]). Copy-based KV
    /// history keeps every row it computes, so it never pads.
    pub(in crate::first_native_runtime) fn prefill_graph_length(&self, prompt_tokens: u64) -> u64 {
        match &self.graph_cache {
            Some(cache) if !self.copy_based_kv => cache.prefill_graph_length(prompt_tokens),
            _ => prompt_tokens,
        }
    }

    /// The cache of the graphs `request` runs: its adapter's, or the base
    /// model's. A request whose adapter is not there is refused, never run
    /// without it.
    fn graphs_under(
        &self,
        request: &GenerationRequest,
    ) -> Result<Option<std::borrow::Cow<'_, ComponentGraphCache>>, InferenceApiError> {
        let adapter_set = request.parameters.adapter_set.as_ref();
        match &self.graph_cache {
            Some(cache) => cache.under(adapter_set).map(Some),
            None => match AdapterSetId::effective(adapter_set) {
                None => Ok(None),
                Some(set) => Err(adapter_not_ready(set)),
            },
        }
    }

    pub(super) fn component_graphs_for_length(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
        graph_length: u64,
    ) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        let cache = self.graphs_under(request)?;
        if let Some(graphs) = cache.as_ref().and_then(|cache| cache.get(graph_length)) {
            return Ok(graphs);
        }
        let graphs = match &self.component_digest {
            Some(digest) => build_first_native_graphs_from_named_component_for_artifact(
                digest,
                &architecture_config_from_first_native_model_config(&self.fixture.config),
                &self.fixture.manifest.tensors,
                &self.fixture.identity,
                graph_length,
            )
            .map(|(graphs, _, _)| graphs),
            None => first_native_component_graphs_for_prompt(&self.fixture, graph_length),
        }
        .map_err(|error| InferenceApiError::GraphPlanningFailed {
            reason: error.to_string(),
        })?;
        Ok(Arc::new(match &cache {
            Some(cache) => cache.prepare(runtime, graphs, graph_length)?,
            None => CachedGraphs::new(graphs),
        }))
    }

    pub(super) fn component_graphs_for_history_position(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
        baseline: &Arc<CachedGraphs>,
        prompt_tokens: u64,
        position: u64,
    ) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        if position == prompt_tokens {
            return Ok(Arc::clone(baseline));
        }
        let digest = self.component_digest.as_ref().ok_or_else(|| {
            InferenceApiError::GraphPlanningFailed {
                reason: "variable history requires a registered model Component".into(),
            }
        })?;
        let (graphs, _, _) =
            build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
                digest,
                &architecture_config_from_first_native_model_config(&self.fixture.config),
                &self.fixture.manifest.tensors,
                &self.fixture.identity,
                prompt_tokens,
                position,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?;
        let graphs = Arc::new(match &self.graphs_under(request)? {
            Some(cache) => cache.prepare(runtime, graphs, prompt_tokens)?,
            None => CachedGraphs::new(graphs),
        });
        if semantic_graph_fingerprint(&graphs.prefill)
            != semantic_graph_fingerprint(&baseline.prefill)
            || !super::super::kv_history_inputs::has_history_inputs(&graphs.decode)
        {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: "the Component changed the prefill graph or removed decode history".into(),
            });
        }
        Ok(graphs)
    }

    pub(super) fn prepare_history_decode_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        plan: &mut PreparedExecutionPlan,
    ) -> Result<(), InferenceApiError> {
        if generated_tokens.is_empty() || self.component_digest.is_none() {
            return Ok(());
        }
        self.validate_kv_request_owner(request)?;
        let prompt_tokens = request.input_token_ids.len() as u64;
        let graph_length = self.prefill_graph_length(prompt_tokens);
        let baseline = self.component_graphs_for_length(runtime, request, graph_length)?;
        if !super::super::kv_history_inputs::has_history_inputs(&baseline.decode) {
            return Ok(());
        }
        if graph_length != prompt_tokens {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: "copy-based history requires an unpadded, unchunked prefill".into(),
            });
        }
        let state = self.decode_kv_state(runtime, request)?;
        if state.generated.0.as_slice() != generated_tokens {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "decode token history does not match the committed generation".into(),
            });
        }
        let GenerationModelReference::ModelInstance(instance) = &request.model else {
            return Err(InferenceApiError::ModelLoadingFailed {
                reason: "history decoding requires an active Model Instance".into(),
            });
        };
        let revision = require_ready_first_native_instance(runtime, instance)?
            .status()
            .mutation_version;
        if plan.scope.model_instance.as_ref() != Some(instance)
            || plan.scope.model_instance_revision != Some(revision)
            || plan.scope.provider.as_ref() != state.provider.as_ref()
            || state.provider.is_none()
        {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: "decode plan does not match the session's Model Instance and Provider"
                    .into(),
            });
        }
        let position = generation_decode_absolute_position(
            request.input_token_ids.len(),
            generated_tokens.len(),
        )
        .ok_or_else(|| InferenceApiError::GenerationFailed {
            reason: "decode requires a newly admitted token position".into(),
        })? as u64;
        let cache = runtime.kv_cache(&state.cache)?;
        if cache.layout.position_start != 0
            || u64::from(cache.layout.current_token_length) != position
            || cache.layout.position_end_exclusive != position
        {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "the committed KV cache length does not match the decode position".into(),
            });
        }
        let next = self.component_graphs_for_history_position(
            runtime,
            request,
            &baseline,
            prompt_tokens,
            position,
        )?;
        next.follow_revocations(runtime, instance, graph_length, plan)?;
        if plan.graph_fingerprint == semantic_graph_fingerprint(&next.decode) {
            return Ok(());
        }
        let previous_position = position
            .checked_sub(1)
            .filter(|&n| n >= prompt_tokens)
            .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                reason: "decode plan does not match the first history position".into(),
            })?;
        let previous = self.component_graphs_for_history_position(
            runtime,
            request,
            &baseline,
            prompt_tokens,
            previous_position,
        )?;
        advance_first_native_history_decode_plan(
            runtime,
            instance,
            &previous.decode,
            &next.decode,
            position,
            plan,
        )
    }

    /// One generation step; with `greedy` (a plain greedy sampling
    /// request), a replayed decode step's token may be selected on the
    /// Device instead of returning its logits.
    pub(in crate::first_native_runtime) fn execute_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        execution_plan: Option<&mut PreparedExecutionPlan>,
        selecting: Option<&crate::SamplingRequest>,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        let kv_clock = runtime.phase_ledger().clock();
        self.validate_kv_request_owner(request)?;
        let prefill = generated_tokens.is_empty();
        let existing = if prefill {
            if self
                .kv_states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native KV state lock poisoned".into(),
                })?
                .contains_key(&Self::kv_state_key(request))
            {
                return Err(InferenceApiError::KvCacheUnavailable {
                    reason: "prefill cannot replace a committed generation".into(),
                });
            }
            None
        } else {
            let state = self.decode_kv_state(runtime, request)?;
            if state.generated.0.as_slice() != generated_tokens {
                return Err(InferenceApiError::KvCacheUnavailable {
                    reason: "decode token history does not match the committed generation".into(),
                });
            }
            Some(state)
        };
        // A bad or stale history must not discard a valid pending step.
        self.discard_pending_kv_state(runtime, request)?;
        let mut kv_state = match existing {
            Some(state) => state,
            None => self.create_prefill_kv_state(runtime, request)?,
        };
        // Graph execution uses the first binding's Provider for the whole
        // graph. Keep it even if execution fails before returning its output.
        if let Some(binding) = execution_plan
            .as_ref()
            .and_then(|plan| plan.node_bindings.first())
        {
            kv_state.provider = Some(binding.provider.clone());
        }
        let failure_state = kv_state.clone();
        runtime
            .phase_ledger_mut()
            .record(kv_clock, StepPhase::KvStatePrepare);
        let result = self.execute_step_with_kv_state(
            runtime,
            request,
            generated_tokens,
            execution_plan,
            selecting,
            kv_state,
        );
        if result.is_err() {
            // The graph can fail after writing one or more K/V tensors but
            // before returning its layer map. Their names are cache-scoped;
            // committed histories and pooled stores have different names.
            let binding = failure_state
                .provider
                .unwrap_or_else(|| default_host_provider_binding(runtime));
            if let Ok(provider) = resolve_kernel_execution_provider(runtime, &binding) {
                for layer in 0..self.fixture.config.kv_layer_count() as u64 {
                    for role in ["k", "v"] {
                        for suffix in if prefill {
                            &["pending", "store"][..]
                        } else {
                            &["pending"][..]
                        } {
                            let id = TensorResourceId::new(format!(
                                "kv.{}.layer{layer}.{role}.{suffix}",
                                failure_state.cache
                            ));
                            release_pending_kv_resource(runtime, &provider, &id);
                        }
                    }
                }
            }
            if prefill {
                // This fresh cache never reached a commit and cannot be
                // reused. Pooled stores remain owned by their pool.
                if runtime.release_kv_cache(&failure_state.cache).is_ok() {
                    let _ = runtime
                        .kv_caches_mut()
                        .forget_released(&failure_state.cache);
                }
            }
        }
        result
    }
}
