//! Prefix reuse: binding a prefix session's committed KV rows into a new session.

use super::*;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use super::super::component_graphs::{
    first_native_component_compatibility_key, first_native_component_kv_namespace,
};
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use super::super::engine::model_instance_cache_scope;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use crate::{AdapterSetId, PrefixCacheCompatibility, PrefixCacheError, PrefixCacheFingerprint};

/// Generic prefix-cache compatibility derived from a loaded Component's own
/// identity and architecture configuration (replacing the hardcoded Qwen
/// compatibility prefix for non-Qwen decoder families while keeping legacy
/// single-family Qwen fixtures on `"qwen.{id}.{version}"`).
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn first_native_prefix_cache_compatibility(
    identity: &ModelComponentIdentity,
    config: &FirstNativeModelConfig,
    model: crate::GenerationModelReference,
    tokenizer: crate::TokenizerId,
    tokenizer_revision: Option<String>,
    adapter_set: Option<&AdapterSetId>,
) -> PrefixCacheCompatibility {
    let mut compatibility = PrefixCacheCompatibility::new(model, tokenizer);
    let adapter_tag = adapter_set
        .map(|set| set.as_str().to_string())
        .unwrap_or_else(|| "none".into());
    let namespace = first_native_component_kv_namespace(identity);
    let a = &config.architecture;
    let config_fingerprint = format!(
        "h{}-l{}-a{}-kv{}-d{}-i{}-v{}-c{}-rope{}",
        a.hidden_size,
        a.layer_count,
        a.attention_head_count,
        a.kv_head_count,
        a.head_dimension,
        a.intermediate_size,
        a.vocabulary_size,
        a.context_length,
        config.rope.dimension
    );
    compatibility.model_revision = Some(format!(
        "{}|cfg={config_fingerprint}|adapter={adapter_tag}",
        first_native_component_compatibility_key(identity, &namespace),
    ));
    compatibility.tokenizer_revision = tokenizer_revision;
    compatibility.position_encoding = Some(match config.architecture.position_encoding {
        PositionEncodingKind::None => "none".into(),
        kind => format!(
            "{kind:?}:base={}:dim={}:scale={:?}:frequency={:?}:layers={:?}",
            config.rope.base,
            config.rope.dimension,
            config.rope.scale,
            config.rope.frequency_scaling,
            config.rope_layers
        ),
    });
    compatibility.attention_implementation = Some(match config.architecture.attention {
        crate::AttentionVariant::MultiHead => "multi-head".into(),
        crate::AttentionVariant::MultiQuery => "multi-query".into(),
        crate::AttentionVariant::GroupedQuery => "grouped-query".into(),
    });
    compatibility
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
    /// Prefills the prompt's suffix after `boundary` over a prefix session's
    /// committed KV rows (copy-on-bind, see the verify-speculative design).
    ///
    /// The prefix's first `boundary` rows are copied per layer and role into
    /// stores this session admits, so the suffix's in-place writes never touch
    /// rows the prefix session still owns. The suffix then runs as ordinary
    /// span prefill from `boundary`. Invalid boundaries, a prefix that is not
    /// a committed prefill of exactly the boundary, a different scope or model,
    /// non-f32 stores and history not kept in place are safe misses. So are
    /// recurrent graphs whose prefix has no committed state at the boundary, or
    /// whose spans do not divide the suffix (`recurrent_frontier_miss`).
    /// Otherwise the prefix's committed recurrent state is forked into the
    /// session. A miss changes nothing, and the caller prefills the whole prompt.
    pub fn step_prefill_from_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        prefix: &FirstNativeStepSession,
        boundary: usize,
    ) -> Result<FirstNativePrefixPrefill, InferenceApiError> {
        if let Some(reason) = self.bind_shared_prefix(session, prefix, boundary)? {
            return Ok(FirstNativePrefixPrefill::Miss { reason });
        }
        let prompt = session.prompt_token_count();
        let span_len = session.staged.as_ref().map_or(0, |staged| staged.span_len);
        let mut done = boundary as u64;
        loop {
            let rows = span_len.min(prompt - done);
            match self.step_prefill_span(session, rows)? {
                Some(logits) => return Ok(FirstNativePrefixPrefill::Reused { logits }),
                None => done += rows,
            }
        }
    }

    /// Binds the prefix's first `boundary` committed rows into `session`, as
    /// the first half of [`Self::step_prefill_from_prefix`]. On success the
    /// session is prefilling with its staged row count at `boundary`, so the
    /// suffix runs through [`Self::step_prefill_span`] from there, in any span
    /// split the caller plans. Returns the reason on a safe miss, which changes
    /// nothing; the caller then prefills the prefix rows itself.
    pub(crate) fn bind_shared_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        prefix: &FirstNativeStepSession,
        boundary: usize,
    ) -> Result<Option<&'static str>, InferenceApiError> {
        require_phase(
            session,
            &[FirstNativeStepPhase::Open],
            "prefill from prefix",
        )?;
        self.refuse_revoked(session)?;
        if let Some(reason) = prefix_miss_reason(session, prefix, boundary) {
            return Ok(Some(reason));
        }
        let prefix_kv = match self
            .execution_engine
            .decode_kv_state(&mut self.runtime, &prefix.request)
        {
            Ok(state) => state,
            Err(_) => return Ok(Some("prefix has no committed KV state")),
        };
        if prefix_kv
            .layer_kv
            .values()
            .any(|layer| layer.rows.is_none() || layer.history_schema.is_some())
        {
            return Ok(Some(
                "prefix reuse copies in-place KV rows only; this history is not in place",
            ));
        }
        // Resolved against the Provider the prefill plan runs on, as the
        // stores themselves are: an unresolved Provider would fall back to f32.
        let provider = session
            .plans
            .prefill
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone());
        let (precisions, _) = self.execution_engine.request_kv_precisions(
            &self.runtime,
            &session.request,
            provider.as_ref(),
        );
        if kv_quantization_mode(precisions).is_some()
            || prefix_kv.compatibility.quantization_mode.is_some()
        {
            return Ok(Some(
                "prefix reuse copies f32 KV rows only; this store is not f32",
            ));
        }
        let prompt = session.prompt_token_count();
        let span_len = session.span_length.unwrap_or(prompt - boundary as u64);
        // Checked before anything is bound. Recurrent state is forked from the
        // prefix's committed frontier state, which is exact only when every
        // span is full: a padded row would advance the state past the suffix.
        let graphs = self.prompt_graphs(span_len)?;
        let bindings = if graphs.recurrent {
            if !(prompt - boundary as u64).is_multiple_of(span_len) {
                return Ok(Some(
                    "recurrent prefix reuse needs spans that divide the suffix",
                ));
            }
            let bindings = recurrent_bindings(&graphs.prefill)?;
            if let Some(reason) =
                recurrent_frontier_miss(&self.runtime, &prefix_kv.cache, &bindings)
            {
                return Ok(Some(reason));
            }
            bindings
        } else {
            Vec::new()
        };
        // Its row copies are qualified on the Reference CPU only.
        if !self.graph_cache.supports_history_prefill() {
            return Err(InferenceApiError::Unsupported {
                reason: "prefix reuse needs a Component with the history-prefill contract".into(),
            });
        }
        self.begin_span_prefill(session, span_len)?;
        let capacity = session
            .staged
            .as_ref()
            .map_or(0, |staged| staged.kv_stores.capacity);
        let kv = match self.bind_prefix_rows(
            session,
            &prefix_kv,
            boundary as u64,
            capacity,
            &bindings,
        ) {
            Ok(kv) => kv,
            Err(error) => {
                // Nothing was published: the session is back to Open.
                session.staged = None;
                session.phase = FirstNativeStepPhase::Open;
                return Err(error);
            }
        };
        self.execution_engine
            .store_pending_kv_state(&session.request, kv)?;
        session
            .staged
            .as_mut()
            .expect("span prefill was begun")
            .rows = boundary as u64;
        Ok(None)
    }

    /// Admits this session's KV state with the prefix's first `boundary` rows
    /// copied into stores of `capacity` rows, and the rest zero.
    pub(super) fn bind_prefix_rows(
        &mut self,
        session: &FirstNativeStepSession,
        prefix_kv: &FirstNativeExecutionKvState,
        boundary: u64,
        capacity: u64,
        recurrent: &[GraphRecurrentStateBinding],
    ) -> Result<FirstNativeExecutionKvState, InferenceApiError> {
        let mut kv = self
            .execution_engine
            .create_prefill_kv_state(&mut self.runtime, &session.request)?;
        self.execution_engine.check_kv_history_precisions(
            &mut self.runtime,
            &session.request,
            &mut kv,
            true,
            &session.plans.prefill,
        )?;
        let provider_binding = prefix_kv
            .provider
            .clone()
            .unwrap_or_else(|| default_host_provider_binding(&self.runtime));
        let executor = resolve_kernel_execution_provider(&self.runtime, &provider_binding)?;
        let owner = MemoryAllocationOwner::Session(kv.cache.to_string());
        let mut admitted: Vec<TensorResourceId> = Vec::new();
        let mut layers = LayerKvMap::new();
        let copied = (|| -> Result<(), InferenceApiError> {
            for (&layer, source) in &prefix_kv.layer_kv {
                let (Some(source_rows), true) = (source.rows, source.history_schema.is_none())
                else {
                    return Err(InferenceApiError::KvCacheUnavailable {
                        reason: format!("prefix layer {layer} is not an in-place KV store"),
                    });
                };
                if source_rows < boundary {
                    return Err(InferenceApiError::KvCacheUnavailable {
                        reason: format!(
                            "prefix layer {layer} holds {source_rows} rows, short of the boundary {boundary}"
                        ),
                    });
                }
                let mut copy_role =
                    |source: &TensorResourceId,
                     role: &str|
                     -> Result<TensorResourceId, InferenceApiError> {
                        let target = TensorResourceId::new(format!(
                            "kv.{}.layer{layer}.{role}.bound{}",
                            kv.cache,
                            next_kv_commit_generation()
                        ));
                        copy_prefix_store(
                            &mut self.runtime,
                            &executor,
                            source,
                            &target,
                            capacity,
                            boundary,
                            &owner,
                        )?;
                        admitted.push(target.clone());
                        Ok(target)
                    };
                let k = copy_role(&source.k, "k")?;
                let v = copy_role(&source.v, "v")?;
                layers.insert(
                    layer,
                    FirstNativeLayerKvState {
                        k,
                        v,
                        rows: Some(boundary),
                        history_schema: None,
                        history_owner: None,
                        history_position: None,
                    },
                );
            }
            Ok(())
        })();
        let forked = copied.and_then(|()| {
            super::super::recurrent_state::fork_recurrent_state(
                &mut self.runtime,
                &executor,
                &prefix_kv.cache,
                &kv.cache,
                recurrent,
            )
        });
        if let Err(error) = forked {
            for id in &admitted {
                release_pending_kv_resource(&mut self.runtime, &executor, id);
            }
            release_bound_cache(&mut self.runtime, &kv.cache);
            return Err(error);
        }
        kv.layer_kv = layers;
        kv.provider = Some(provider_binding);
        Ok(kv)
    }

    /// The v2 compatibility of a production prefix computed under `session`:
    /// the loaded Component identity and configuration, the Component digest,
    /// the request's model, its tokenizer's revision and content digest, the KV
    /// layout and precision of the session's stores, and the adapter set. Two
    /// prefixes match only when every one of these agrees.
    pub(crate) fn prefix_compatibility(
        &self,
        session: &FirstNativeStepSession,
        adapter_set: Option<&AdapterSetId>,
    ) -> PrefixCacheCompatibility {
        let request = &session.request;
        let mut compatibility = first_native_prefix_cache_compatibility(
            &self.fixture.identity,
            &self.fixture.config,
            request.model.clone(),
            request.tokenizer.tokenizer_id.clone(),
            Some(production_tokenizer_revision(&request.tokenizer.metadata)),
            adapter_set,
        );
        let component = self
            .component_digest
            .as_ref()
            .map(|digest| digest.value.as_str())
            .unwrap_or("runtime-default");
        compatibility.model_revision = compatibility
            .model_revision
            .map(|revision| format!("{revision}|component={component}"));
        compatibility.template = Some(PRODUCTION_PREFIX_TEMPLATE.into());
        compatibility.adapter = adapter_set.cloned();
        // Resolved against the same Provider the prefill plan runs on, as
        // `bind_shared_prefix` resolves it.
        let provider = session
            .plans
            .prefill
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone());
        let (precisions, _) = self.execution_engine.request_kv_precisions(
            &self.runtime,
            &session.request,
            provider.as_ref(),
        );
        compatibility.quantization_mode = kv_quantization_mode(precisions);
        compatibility.model_scope = self.model_bound_prefix_scope();
        compatibility.kv_layout = self.prefix_kv_layout();
        compatibility
    }

    /// The layout of the KV history this model's sessions write: `None` for
    /// in-place contiguous rows. A copy-based engine, and a Component that
    /// takes its history as graph inputs, keep it by copy instead.
    ///
    /// The layout is read when the key is built, and the Component's way is
    /// known only once a graph has been built and cached (the flag is set when
    /// a graph is inserted and never cleared, so the key does not depend on
    /// which graphs are still cached). `register_prefix` opens its session
    /// before it takes the fingerprint, and opening it prepares the graphs
    /// (`prepare_generation`), so a registration carries the layout from the
    /// first one (read from the code and observed on a fresh model with the
    /// history-inputs probe Component, astorise/Magnetar#541). A lookup that
    /// is built before any graph exists would carry `None` and miss, which is
    /// a safe miss: `bind_shared_prefix` checks the stores themselves. A
    /// prefix whose history is bound as graph inputs never binds in any case:
    /// `bind_shared_prefix` refuses it ("this history is not in place"). The
    /// key carries no tenant field; that is left open.
    fn prefix_kv_layout(&self) -> Option<String> {
        if self.execution_engine.copy_based_kv {
            return Some("copied".into());
        }
        self.graph_cache
            .takes_history_inputs()
            .then(|| "history-inputs".into())
    }

    /// The model-bound scope of this model's prefix keys: `None` while the
    /// caller has not opted in (`set_model_bound_prefix_cache`), so the keys
    /// are the unscoped ones as before.
    pub(crate) fn model_bound_prefix_scope(&self) -> Option<String> {
        self.model_bound_prefix_instance()
            .map(|instance| model_instance_cache_scope(&self.runtime, instance))
    }

    /// The v2 fingerprint of `tokens` as a prefix under `scope` and
    /// `adapter_set`, for `session`'s compatibility. Fails closed: an error
    /// means no prefix can be matched.
    pub(crate) fn prefix_fingerprint(
        &self,
        session: &FirstNativeStepSession,
        tokens: &[TokenId],
        scope: &str,
        adapter_set: Option<&AdapterSetId>,
    ) -> Result<PrefixCacheFingerprint, PrefixCacheError> {
        let compatibility = self.prefix_compatibility(session, adapter_set);
        PrefixCacheFingerprint::from_compatibility(tokens, &compatibility, scope)
    }
}

/// The tokenizer's identity beyond its id: the loaders give every tokenizer the
/// same revision, so the content digest is what tells two of them apart. Each
/// part is length-prefixed so that no two pairs read alike.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn production_tokenizer_revision(metadata: &crate::TokenizerMetadata) -> String {
    let revision = metadata.revision.as_str();
    let digest = &metadata.digest;
    format!(
        "{}:{revision}{}:{}{}:{}",
        revision.len(),
        digest.algorithm.len(),
        digest.algorithm,
        digest.value.len(),
        digest.value
    )
}

/// The template a production prefix is registered under. A prefix is given as
/// token ids the caller already rendered, so the template is carried by the
/// tokens themselves, and two requests with the same prefix tokens compute the
/// same rows under it.
pub(crate) const PRODUCTION_PREFIX_TEMPLATE: &str = "token-ids";

/// Retires a cache created for a prefix binding that did not complete.
pub(super) fn release_bound_cache(runtime: &mut Runtime, cache: &KvCacheId) {
    if runtime.kv_cache(cache).is_ok() {
        let _ = runtime.release_kv_cache(cache);
        let _ = runtime.kv_caches_mut().forget_released(cache);
    }
}

/// Copies the first `rows` rows of a two-dimensional f32 store into a new
/// store of `capacity` rows admitted to `owner`; rows past `rows` are zero.
pub(super) fn copy_prefix_store(
    runtime: &mut Runtime,
    executor: &Arc<dyn ProviderExecutionApi>,
    source: &TensorResourceId,
    target: &TensorResourceId,
    capacity: u64,
    rows: u64,
    owner: &MemoryAllocationOwner,
) -> Result<(), InferenceApiError> {
    let shape = executor
        .resident_shape(source)
        .filter(|shape| shape.len() == 2)
        .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
            reason: format!("KV store '{source}' is not a two-dimensional store"),
        })?;
    let (source_capacity, width) = (shape[0], shape[1]);
    if rows > source_capacity || rows > capacity {
        return Err(InferenceApiError::KvCacheUnavailable {
            reason: format!("KV store '{source}' cannot hold {rows} copied rows"),
        });
    }
    let value = executor
        .read_tensor_value(source)
        .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
            reason: format!("KV store '{source}' has no value to copy"),
        })?
        .into_host(source)
        .map_err(runtime_generation_failed)?;
    let copied_len = (rows * width) as usize;
    let mut data = vec![0.0_f32; (capacity * width) as usize];
    data[..copied_len].copy_from_slice(&value.data[..copied_len]);
    let bound = HostTensor::new([capacity, width], data).map_err(runtime_generation_failed)?;
    executor
        .write_tensor_value_admitted(
            runtime.memory_mut(),
            target.clone(),
            TensorValue::Host(bound),
            MemoryAllocationClass::Tensor,
            owner.clone(),
        )
        .map_err(|error| match error {
            TensorValueAdmissionError::Memory(error) => InferenceApiError::MemoryAdmissionFailed {
                reason: format!("failed to admit a bound KV store: {error:?}"),
            },
            TensorValueAdmissionError::Provider(error) => {
                InferenceApiError::ProviderTensorWriteFailed {
                    reason: error.to_string(),
                }
            }
        })
}

/// Why `prefix` cannot serve `session` up to `boundary`, if it cannot.
pub(super) fn prefix_miss_reason(
    session: &FirstNativeStepSession,
    prefix: &FirstNativeStepSession,
    boundary: usize,
) -> Option<&'static str> {
    if boundary == 0 || boundary >= session.request.input_token_ids.len() {
        return Some("boundary is not inside the prompt");
    }
    if prefix.phase != FirstNativeStepPhase::Committed
        || prefix.committed.len() != 1
        || prefix.request.input_token_ids.len() != boundary
    {
        return Some("prefix is not a session prefilled over exactly the boundary");
    }
    if prefix.request.input_token_ids[..] != session.request.input_token_ids[..boundary] {
        return Some("prefix tokens differ from the prompt's first tokens");
    }
    // Each step session is its own inference session, so the sharing scope is
    // the caller's explicit key: no key on either side means no sharing.
    if session.scope.is_none() || session.scope != prefix.scope {
        return Some("prefix belongs to a different scope");
    }
    if prefix.request.model != session.request.model
        || prefix.request.tokenizer != session.request.tokenizer
    {
        return Some("prefix belongs to a different model");
    }
    None
}
