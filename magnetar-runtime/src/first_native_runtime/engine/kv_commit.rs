//! KV state of a generation request: pending writes, their commit and rollback.

use super::*;

#[derive(Clone, Debug)]
pub(in crate::first_native_runtime) struct FirstNativeExecutionKvState {
    pub(in crate::first_native_runtime) cache: KvCacheId,
    pub(in crate::first_native_runtime) compatibility: KvCacheCompatibility,
    /// The owner is retained even if an abandoned cache has already been
    /// forgotten, so cleanup cannot cross a session or tokenizer boundary.
    pub(in crate::first_native_runtime) session: Option<InferenceSessionId>,
    pub(in crate::first_native_runtime) tokenizer: GenerationTokenizerReference,
    /// Tokens accepted with the committed state, never raw text.
    pub(in crate::first_native_runtime) generated: FirstNativeCommittedTokens,
    pub(in crate::first_native_runtime) layer_kv: LayerKvMap,
    /// The Provider `execute_first_native_graph` actually resolved and wrote this
    /// step's pending K/V resources under. `None` before the first graph
    /// execution for this state (freshly created by
    /// `create_prefill_kv_state`); `KvUpdateTransaction::begin`/
    /// `discard_pending_kv_state` fall back to Reference CPU only in that
    /// case (`generalize-first-native-provider-dispatch`).
    pub(in crate::first_native_runtime) provider: Option<ProviderBinding>,
}

/// Persistent token history; clones share it until the next successful step.
/// Debug output deliberately contains no generated token IDs.
#[derive(Clone, Default)]
pub(in crate::first_native_runtime) struct FirstNativeCommittedTokens(pub(super) Arc<Vec<TokenId>>);

impl FirstNativeCommittedTokens {
    /// The committed history a restored step state starts from. Callers outside
    /// this module (the state restore in `session_steps`) build it from the
    /// tokens the snapshot was taken at.
    #[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
    pub(in crate::first_native_runtime) fn from_tokens(tokens: Vec<TokenId>) -> Self {
        Self(Arc::new(tokens))
    }
}

impl fmt::Debug for FirstNativeCommittedTokens {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FirstNativeCommittedTokens")
            .field("len", &self.0.len())
            .finish()
    }
}

/// One layer's K/V tensor resource identities. Before commit, these name
/// *pending* resources this generation step wrote but sampling/token commit
/// has not yet accepted; after commit, they match the
/// `KvCache.layer_resources` bindings Runtime now owns (task 7.1/7.3).
///
/// `pub` (`add-real-multi-device-model-instance-placement`): reachable
/// through [`FirstNativeProviderRunOutcome::layer_kv`]
/// (`LayerKvMap`), which an external multi-step segment decode loop
/// must be able to hold onto and thread from one step's outcome into the
/// next step's `kv_history` argument.
#[derive(Clone, Debug)]
pub struct FirstNativeLayerKvState {
    pub(in crate::first_native_runtime) k: TensorResourceId,
    pub(in crate::first_native_runtime) v: TensorResourceId,
    /// In-place KV history (`append-kv-history-in-place`): `k` and `v` are
    /// the layer's stores and this many leading rows are valid. `None` for
    /// copy-based history, whose tensors are exactly the history.
    pub(in crate::first_native_runtime) rows: Option<u64>,
    /// Schemas for explicitly bound history tensors, when used. The two
    /// entries are the K/V identities, compatibility keys and window limits.
    pub(in crate::first_native_runtime) history_schema:
        Option<super::super::kv_history_inputs::HistorySchema>,
    /// Cache owning this explicitly bound history, including pending values.
    pub(in crate::first_native_runtime) history_owner: Option<KvCacheId>,
    /// Absolute next token position for a bounded copy-based history.
    pub(in crate::first_native_runtime) history_position: Option<u64>,
}

impl FirstNativeLayerKvState {
    /// Valid leading rows in this layer's in-place store, or `None` for
    /// copy-based history. Read-only so external qualification callers can
    /// prove which path ran without gaining mutation access to KV state.
    pub fn rows(&self) -> Option<u64> {
        self.rows
    }
}

/// The cache scope of Model Instance `instance` in `runtime`. An instance that
/// is not serving yields the empty scope, which fails the fingerprint closed.
/// With warmup tracking on, the scope is its serving identity, which carries
/// the generation (`ModelBoundIdentity::cache_scope`). Without tracking, it is
/// the instance id with its artifact digest: ids are issued once per manager,
/// so two instances never share a scope. Shared by the prefix keys and the KV
/// compatibility, so both derive the same scope for one instance.
pub(in crate::first_native_runtime) fn model_instance_cache_scope(
    runtime: &Runtime,
    instance: &ModelInstanceId,
) -> String {
    let manager = runtime.model_instances();
    if manager.generation_reference(instance).is_err() {
        return String::new();
    }
    if manager.warmup_tracker().is_some() {
        return manager
            .serving_identity(instance)
            .map_or_else(|_| String::new(), |identity| identity.cache_scope());
    }
    let Ok(record) = manager.instance(instance) else {
        return String::new();
    };
    let id = instance.as_str();
    let artifact = &record.definition.artifact.digest;
    let digest = format!("{}:{}", artifact.algorithm, artifact.value);
    format!(
        "model-instance:{}:{id}|artifact:{}:{digest}",
        id.len(),
        digest.len()
    )
}

impl E2eRuntimeModelExecutionEngine {
    /// The model-bound scope of the KV this engine computes now: `None` while
    /// the opt-in is off, else the opted-in instance's scope in `runtime`. A
    /// poisoned opt-in lock yields the empty scope, which fails closed.
    pub(in crate::first_native_runtime) fn model_bound_kv_scope(
        &self,
        runtime: &Runtime,
    ) -> Option<String> {
        let Ok(bound) = self.model_bound_instance.lock() else {
            return Some(String::new());
        };
        let instance = bound.clone()?;
        drop(bound);
        Some(model_instance_cache_scope(runtime, &instance))
    }

    /// The KV compatibility of `request` under the scope this engine computes
    /// KV with now. Restored state is built with it, so it compares equal to
    /// the state a fresh prefill creates (`create_prefill_kv_state`) and the
    /// decode scope check accepts it.
    pub(in crate::first_native_runtime) fn scoped_kv_compatibility(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
    ) -> KvCacheCompatibility {
        let mut compatibility = self.kv_compatibility(request);
        compatibility.model_scope = self.model_bound_kv_scope(runtime);
        compatibility
    }

    pub(in crate::first_native_runtime) fn create_prefill_kv_state(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
    ) -> Result<FirstNativeExecutionKvState, InferenceApiError> {
        let mut compatibility = self.kv_compatibility(request);
        compatibility.model_scope = self.model_bound_kv_scope(runtime);
        let mut cache = KvCache::new(
            KvCacheId::new("first-native-temporary-kv").map_err(InferenceApiError::from)?,
            if request.session.is_some() {
                KvCacheScope::Session
            } else {
                KvCacheScope::Operation
            },
            compatibility.clone(),
            KvCacheLayoutMetadata::contiguous(
                self.fixture.config.kv_layer_count() as u32,
                self.fixture.config.architecture.kv_head_count as u32,
                self.fixture.config.architecture.head_dimension as u32,
                request
                    .prompt_token_count
                    .saturating_add(request.max_new_tokens)
                    .max(self.prefill_graph_length(request.input_token_ids.len() as u64) as usize)
                    .max(1) as u32,
                ComputeDType::Float32,
            )
            .with_layer_row_widths(self.fixture.config.kv_row_widths())
            .with_layer_value_row_widths(self.fixture.config.kv_value_row_widths()),
        );
        if let Some(session) = &request.session {
            cache = cache.with_session(session.clone());
        }
        let cache_id = runtime.create_kv_cache(cache)?;
        Ok(FirstNativeExecutionKvState {
            cache: cache_id,
            compatibility,
            session: request.session.clone(),
            tokenizer: request.tokenizer.clone(),
            generated: FirstNativeCommittedTokens::default(),
            layer_kv: LayerKvMap::new(),
            provider: None,
        })
    }

    pub(in crate::first_native_runtime) fn kv_state_key(request: &GenerationRequest) -> String {
        request.request_id.as_str().to_string()
    }

    /// Request IDs alone are not an authority to read or destroy state. A
    /// caller reusing an ID must also match the original owner and prompt.
    pub(super) fn validate_kv_state_owner(
        &self,
        state: &FirstNativeExecutionKvState,
        request: &GenerationRequest,
    ) -> Result<(), InferenceApiError> {
        let requested = self.kv_compatibility(request);
        if state.session != request.session
            || state.tokenizer != request.tokenizer
            || state.compatibility.model != requested.model
            || state.compatibility.model_architecture != requested.model_architecture
            || state.compatibility.tokenizer != requested.tokenizer
            || state.compatibility.tokenizer_vocabulary_size != requested.tokenizer_vocabulary_size
            || state.compatibility.prefix_fingerprint != requested.prefix_fingerprint
        {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV state belongs to a different request owner or prompt"
                    .into(),
            });
        }
        Ok(())
    }

    /// Check ownership before touching replay, pools or pending writes.
    pub(super) fn validate_kv_request_owner(
        &self,
        request: &GenerationRequest,
    ) -> Result<(), InferenceApiError> {
        let key = Self::kv_state_key(request);
        for states in [&self.kv_states, &self.pending_kv_states] {
            let states = states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native KV state lock poisoned".into(),
                })?;
            if let Some(state) = states.get(&key) {
                self.validate_kv_state_owner(state, request)?;
            }
        }
        Ok(())
    }

    pub(in crate::first_native_runtime) fn store_kv_state(
        &self,
        request: &GenerationRequest,
        state: FirstNativeExecutionKvState,
    ) -> Result<(), InferenceApiError> {
        self.validate_kv_state_owner(&state, request)?;
        let key = Self::kv_state_key(request);
        let mut states =
            self.kv_states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native KV state lock poisoned".into(),
                })?;
        if let Some(existing) = states.get(&key) {
            self.validate_kv_state_owner(existing, request)?;
        }
        states.insert(key, state);
        Ok(())
    }

    pub(in crate::first_native_runtime) fn store_pending_kv_state(
        &self,
        request: &GenerationRequest,
        state: FirstNativeExecutionKvState,
    ) -> Result<(), InferenceApiError> {
        self.validate_kv_state_owner(&state, request)?;
        let key = Self::kv_state_key(request);
        let mut states =
            self.pending_kv_states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native pending KV state lock poisoned".into(),
                })?;
        if let Some(existing) = states.get(&key) {
            self.validate_kv_state_owner(existing, request)?;
        }
        states.insert(key, state);
        Ok(())
    }

    /// Takes a generation step's pending (not yet committed) KV state, after
    /// re-verifying it still belongs to this request and was computed under
    /// the model scope this engine computes KV with now. The scope re-check
    /// mirrors `decode_kv_state`: a pending state taken after the scope
    /// advanced (the opt-in changed, or the instance's generation advanced,
    /// as an adapter activation between prefill chunks does) is a stale
    /// reuse, refused here. A refused state stays pending, so retry and
    /// discard still reach it.
    pub(in crate::first_native_runtime) fn take_pending_kv_state(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
    ) -> Result<FirstNativeExecutionKvState, InferenceApiError> {
        let key = Self::kv_state_key(request);
        let mut states =
            self.pending_kv_states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native pending KV state lock poisoned".into(),
                })?;
        if let Some(state) = states.get(&key) {
            self.validate_kv_state_owner(state, request)?;
            if state.compatibility.model_scope != self.model_bound_kv_scope(runtime) {
                return Err(InferenceApiError::KvCacheUnavailable {
                    reason: "first-native KV state was computed under another model scope".into(),
                });
            }
        }
        states
            .remove(&key)
            .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                reason: "generation step has no pending first-native KV state to commit".into(),
            })
    }

    /// Discards a generation step's pending (not yet committed) KV state,
    /// abandoning it (task group 9 / Correctif 11): releases each layer's
    /// pending K/V resource from the registered Provider's storage, not
    /// just this engine's own bookkeeping map, so an abandoned pending
    /// write does not linger as an orphaned Provider-owned resource
    /// forever. Idempotent -- discarding an already-discarded or
    /// never-pending request is not an error.
    pub(in crate::first_native_runtime) fn discard_pending_kv_state(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
    ) -> Result<(), InferenceApiError> {
        let key = Self::kv_state_key(request);
        let mut pending =
            self.pending_kv_states
                .lock()
                .map_err(|_| InferenceApiError::KvCacheUnavailable {
                    reason: "first-native pending KV state lock poisoned".into(),
                })?;
        if let Some(state) = pending.get(&key) {
            self.validate_kv_state_owner(state, request)?;
        }
        let discarded = pending.remove(&key);
        drop(pending);
        let Some(discarded) = discarded else {
            return Ok(());
        };
        let committed = self
            .kv_states
            .lock()
            .map_err(|_| InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV state lock poisoned".into(),
            })?
            .get(&Self::kv_state_key(request))
            .is_some_and(|state| state.cache == discarded.cache);
        // `generalize-first-native-provider-dispatch`: resolve the Provider
        // this step's graph execution actually wrote the pending resources
        // under, not Reference CPU unconditionally -- discarding a non-CPU
        // step's pending state used to look for it in the wrong Provider's
        // storage.
        let provider_binding = discarded
            .provider
            .clone()
            .unwrap_or_else(|| default_host_provider_binding(runtime));
        if let Ok(provider) = resolve_kernel_execution_provider(runtime, &provider_binding) {
            // `release_admitted_tensor`, not `release_tensor`: the pending
            // write these resources came from was itself admitted through
            // `write_tensor_admitted` (Correctif 1), so discarding it must
            // release that allocation too, not just drop the Provider
            // storage entry.
            // In-place KV stores (`append-kv-history-in-place`) also hold
            // the committed history: they are released with it, unless no
            // step of this request ever committed (a failed prefill).
            // A pooled store set's stores stay with the pool.
            let pooled = self.kv_pool.current(&Self::kv_state_key(request)).is_some();
            for layer in discarded.layer_kv.values() {
                if layer.rows.is_some() && (committed || pooled) {
                    continue;
                }
                // Best-effort: this pending state is being discarded
                // regardless of whether Provider-side release succeeds.
                release_pending_kv_resource(runtime, &provider, &layer.k);
                release_pending_kv_resource(runtime, &provider, &layer.v);
            }
            // The attempt's recurrent state goes with its KV; the committed
            // state stays (`support-qwen38-flash-next`).
            super::super::recurrent_state::discard_recurrent_state(
                runtime,
                &provider,
                &discarded.cache,
            );
        }
        // A discarded prefill never made its cache visible as committed
        // state. Retire that empty cache too; a decode must keep its cache.
        if !committed && runtime.kv_cache(&discarded.cache).is_ok() {
            runtime.release_kv_cache(&discarded.cache)?;
            runtime.kv_caches_mut().forget_released(&discarded.cache)?;
        }
        Ok(())
    }

    pub(in crate::first_native_runtime) fn decode_kv_state(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
    ) -> Result<FirstNativeExecutionKvState, InferenceApiError> {
        let state = self
            .kv_states
            .lock()
            .map_err(|_| InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV state lock poisoned".into(),
            })?
            .get(&Self::kv_state_key(request))
            .cloned()
            .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                reason: "decode requires existing first-native KV state".into(),
            })?;
        self.validate_kv_state_owner(&state, request)?;
        // The state was computed under the scope of its creation. A later
        // scope (the opt-in changed, or the instance's generation advanced, as
        // an adapter activation does) makes it a stale reuse, refused here.
        if state.compatibility.model_scope != self.model_bound_kv_scope(runtime) {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV state was computed under another model scope".into(),
            });
        }
        if runtime.kv_cache(&state.cache)?.session != state.session {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV cache session does not match its owner".into(),
            });
        }
        runtime.validate_kv_cache_reuse(&state.cache, &state.compatibility, None)?;
        Ok(state)
    }

    pub(in crate::first_native_runtime) fn kv_compatibility(
        &self,
        request: &GenerationRequest,
    ) -> KvCacheCompatibility {
        let mut compatibility = KvCacheCompatibility::new(
            request.model.clone(),
            request.tokenizer.tokenizer_id.clone(),
        )
        .with_prefix_fingerprint(PrefixFingerprint::from_tokens(
            &request.input_token_ids,
            request.request_id.as_str(),
            &request.tokenizer.tokenizer_id,
        ));
        let digest = self
            .component_digest
            .as_ref()
            .map(|digest| digest.value.as_str())
            .unwrap_or("runtime-default");
        compatibility.model_architecture = Some(format!(
            "{}@{}|{}",
            self.fixture.identity.id, self.fixture.identity.version.0, digest
        ));
        compatibility.tokenizer_vocabulary_size = request.tokenizer.metadata.vocabulary_size;
        // The adapter set the request's K/V are computed under. An absent set is
        // the base model, the same scope as the empty set (`KvCacheCompatibility::adapter`).
        if let Some(adapter) = request.parameters.adapter_set.clone() {
            compatibility = compatibility.with_adapter_set(adapter);
        }
        compatibility
    }
}
