//! Span prefill: the prompt runs in spans at absolute position offsets.

use super::*;

// Span prefill: the prompt runs in spans at absolute position offsets, each
// span one pass of the chunk-length graph over the rows before it. This is
// the in-place chunked prefill the generation loop already runs for long
// prompts (`execute_chunked_prefill`), so the committed KV is the KV a
// whole-prompt prefill commits, and decode reads it unchanged. Every span
// runs the first span's length; a shorter span is padded like a bucket.

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
    /// Releases the KV stores the engine keeps for later requests. Says whether
    /// there were any.
    pub(super) fn release_free_kv_sets(&mut self) -> bool {
        self.execution_engine
            .release_free_kv_sets(&mut self.runtime)
    }

    /// Prefills the next `rows` prompt rows of a session as one pass at their
    /// absolute position. The first span fixes the pass length for the whole
    /// prompt. Returns `None` while the prompt is still arriving, and the last
    /// row's logits once the whole prompt is staged; that prefill then waits
    /// for its token commit like a whole-prompt one.
    pub fn step_prefill_span(
        &mut self,
        session: &mut FirstNativeStepSession,
        rows: u64,
    ) -> Result<Option<Vec<f32>>, InferenceApiError> {
        require_phase(
            session,
            &[FirstNativeStepPhase::Open, FirstNativeStepPhase::Prefilling],
            "prefill span",
        )?;
        self.refuse_revoked(session)?;
        let prompt = session.prompt_token_count();
        let start = session.staged.as_ref().map_or(0, |staged| staged.rows);
        if rows == 0 || start + rows > prompt {
            return Err(InferenceApiError::GenerationFailed {
                reason: format!(
                    "prefill span of {rows} rows at {start} does not fit a {prompt}-token prompt"
                ),
            });
        }
        if session.staged.is_none() {
            let span_len = session.span_length.unwrap_or(rows);
            self.begin_span_prefill(session, span_len)?;
        }
        let staged = session.staged.as_ref().expect("staged prefill exists");
        let (span_len, kv_stores) = (staged.span_len, staged.kv_stores);
        if rows > span_len {
            return Err(InferenceApiError::GenerationFailed {
                reason: format!(
                    "a span of {rows} rows exceeds the prompt's span length {span_len}"
                ),
            });
        }
        let graphs = self.prompt_graphs(&session.request, span_len)?;
        graphs.follow_revocations(
            &self.runtime,
            &self.instance,
            span_len,
            &mut session.plans.prefill,
        )?;
        let mut kv = if start == 0 {
            let mut kv = self
                .execution_engine
                .create_prefill_kv_state(&mut self.runtime, &session.request)?;
            // Record the precisions the stores were created in, as the
            // whole-prompt prefill does, so decode continues this history.
            self.execution_engine.check_kv_history_precisions(
                &mut self.runtime,
                &session.request,
                &mut kv,
                true,
                &session.plans.prefill,
            )?;
            kv
        } else {
            self.execution_engine
                .take_pending_kv_state(&self.runtime, &session.request)?
        };
        let ids = &session.request.input_token_ids[start as usize..(start + rows) as usize];
        let mut inputs = BTreeMap::from([(
            TensorEdgeId::new("input.token_ids"),
            HostTensor::new([span_len], pad_prompt_ids(ids, span_len as usize))
                .map_err(runtime_generation_failed)?,
        )]);
        let materialized = if graphs.logits_row {
            inputs.insert(
                TensorEdgeId::new(LOGITS_ROW_INPUT),
                HostTensor::new([1], vec![(rows - 1) as f32]).map_err(runtime_generation_failed)?,
            );
            MaterializedEdges::LastRow(&["logits"])
        } else {
            MaterializedEdges::Row(&["logits"], rows - 1)
        };
        let history = (!kv.layer_kv.is_empty()).then(|| kv.layer_kv.clone());
        let mut events = Vec::new();
        let executed = execute_first_native_graph_namespaced(
            &mut self.runtime,
            &self.fixture,
            &self.instance,
            &kv.cache,
            &graphs.prefill,
            &mut session.plans.prefill,
            inputs,
            history.as_ref(),
            Some(start),
            &mut events,
            materialized,
            Some(&graphs.prefill_memo),
            Some(kv_stores),
            None,
            true,
        );
        let (dispatch, mut bindings, mut layer_kv, provider) = match executed {
            Ok(output) => output,
            Err(error) => {
                // Keep the staged KV reachable, so cancelling the session
                // releases it, as the engine keeps a failed step's state.
                self.execution_engine
                    .store_pending_kv_state(&session.request, kv)?;
                return Err(error);
            }
        };
        count_pinned_dispatches(session, &events);
        for layer in layer_kv.values_mut() {
            if layer.rows.is_some() {
                layer.rows = Some(start + rows);
            }
        }
        if layer_kv.is_empty() || layer_kv.values().any(|layer| layer.rows.is_none()) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: "span prefill produced no in-place KV rows".into(),
            });
        }
        kv.layer_kv = layer_kv;
        kv.provider = Some(provider);
        let end = start + rows;
        if end < prompt {
            self.execution_engine
                .store_pending_kv_state(&session.request, kv)?;
            session.staged.as_mut().expect("staged prefill exists").rows = end;
            session.phase = FirstNativeStepPhase::Prefilling;
            return Ok(None);
        }
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let logits_tensor = bindings
            .remove(&TensorEdgeId::new("logits"))
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "first-native graph produced no logits output".into(),
            })?;
        let logits = last_logits_row(&logits_tensor.data, vocab)?;
        let cache = kv.cache.clone();
        self.execution_engine
            .store_pending_kv_state(&session.request, kv)?;
        let evidence =
            RuntimeGenerationExecutionEvidence::from_dispatch_result(&dispatch, true, true)
                .with_context(format!("request={}", session.request.request_id));
        session.pending = Some(
            RuntimeModelExecutionStep::new(logits.clone(), evidence).with_kv_commit(
                RuntimeKvCacheCommit::PrefillCompleted {
                    cache,
                    tokens: session.request.prompt_token_count as u32,
                },
            ),
        );
        session.staged = None;
        session.phase = FirstNativeStepPhase::PrefillPending;
        Ok(Some(logits))
    }

    /// Whether a prompt may run in spans, on the conditions of the generation
    /// loop's own chunks: a history kept in place, and no tensor parallelism.
    pub(super) fn runs_spans(&self) -> bool {
        !self.graph_cache.tensor_parallel()
            && in_place_kv_supported(&self.runtime, &self.provider_binding)
    }

    /// Fixes the span length from the first span and allocates the stores
    /// every span of this prompt writes, sized for the prompt and its
    /// generation, as the chunked prefill sizes them.
    pub(super) fn begin_span_prefill(
        &mut self,
        session: &mut FirstNativeStepSession,
        span_len: u64,
    ) -> Result<(), InferenceApiError> {
        if !self.runs_spans() {
            return Err(InferenceApiError::Unsupported {
                reason: "span prefill needs a KV history kept in place, on one Device".into(),
            });
        }
        let prompt = session.prompt_token_count();
        let graphs = self.prompt_graphs(&session.request, span_len)?;
        // Only the prefill plan follows the pass length; the decode plan the
        // request was prepared with serves every decode step, as it does for
        // the generation loop.
        session.plans.prefill = graphs
            .prepared_plans_under(
                &self.runtime,
                &self.instance,
                span_len,
                &self.provider_binding,
                &session.plans.prefill.pin_set,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?
            .prefill;
        // A span at absolute row `start` writes `span_len` padded rows, and
        // `start` can be any row up to the last prompt row: a one-row span is
        // accepted and a shorter span is padded, so the furthest write ends at
        // `prompt - 1 + span_len`. Rounding the prompt up to a multiple of the
        // pass length does not cover it.
        let furthest_padded_row = prompt.saturating_add(span_len).saturating_sub(1);
        let rows_needed = (session.request.input_token_ids.len() as u64)
            .saturating_add(session.request.max_new_tokens as u64)
            .max(furthest_padded_row);
        let kv_stores = self.execution_engine.prefill_kv_stores(
            &mut self.runtime,
            &session.request,
            false,
            rows_needed,
            &session.plans.prefill,
        )?;
        session.staged = Some(StagedPrefill {
            rows: 0,
            span_len,
            kv_stores,
        });
        session.phase = FirstNativeStepPhase::Prefilling;
        Ok(())
    }

    /// The prefill graphs of `request` at `length`, shared through the model's
    /// graph cache exactly as the whole-prompt path shares them.
    pub(super) fn prompt_graphs(
        &mut self,
        request: &GenerationRequest,
        length: u64,
    ) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        let cache = self.graphs_under(request.parameters.adapter_set.as_ref())?;
        self.graphs_from(&cache, length)
    }

    /// The model's graph cache for the requests that name `adapter_set`.
    pub(in crate::first_native_runtime) fn graphs_under(
        &self,
        adapter_set: Option<&AdapterSetId>,
    ) -> Result<ComponentGraphCache, InferenceApiError> {
        self.graph_cache
            .under(adapter_set)
            .map(std::borrow::Cow::into_owned)
    }

    /// The prefill graphs at `length` that `cache` keeps, built if missing.
    pub(in crate::first_native_runtime) fn graphs_from(
        &mut self,
        cache: &ComponentGraphCache,
        length: u64,
    ) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        if let Some(graphs) = cache.get(length) {
            return Ok(graphs);
        }
        let graphs = self.component_prefill_graphs(length)?;
        let graphs = Arc::new(cache.prepare(&self.runtime, graphs, length)?);
        cache.insert(length, Arc::clone(&graphs));
        Ok(graphs)
    }

    /// The prefill graphs at `length` as the Component builds them, before
    /// preparation.
    pub(in crate::first_native_runtime) fn component_prefill_graphs(
        &mut self,
        length: u64,
    ) -> Result<FirstNativeComponentGraphs, InferenceApiError> {
        match &self.component_digest {
            Some(digest) => build_first_native_graphs_from_named_component_for_artifact(
                digest,
                &architecture_config_from_first_native_model_config(&self.fixture.config),
                &self.fixture.manifest.tensors,
                &self.fixture.identity,
                length,
            )
            .map(|(graphs, _definition, _instance)| graphs),
            None => build_first_native_graphs_from_real_qwen_component(&self.fixture, length)
                .map(|(graphs, _definition, _instance)| graphs),
        }
        .map_err(|error| InferenceApiError::GraphPlanningFailed {
            reason: error.to_string(),
        })
    }
}
