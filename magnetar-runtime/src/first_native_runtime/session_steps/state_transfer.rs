//! Portable state transfer of a step session (`D10`, task 2.2 of
//! `export-and-import-versioned-inference-state`).
//!
//! A step session keeps its committed K/V in the engine's per-request state,
//! which names a Runtime KV cache record. This module exports that committed
//! state into the existing `inference_state` capture path, so the envelope is
//! the same one `Runtime::export_session_state` writes. Both entry points are
//! new and opt-in: a session that never calls them behaves exactly as before.
//!
//! Export is refused unless the session is at a committed token boundary
//! (`Committed`), so no pending step's rows are ever captured.
//!
//! A hybrid model keeps fixed-size recurrent state beside, or instead of, the
//! K/V of some layers. Its slots come from the decode graph's own recurrent
//! bindings, and the layers that keep no K/V from the model configuration's
//! row widths ([`ProductionLoadedModel::recurrent_transfer`]); neither is read
//! from what a cache happens to hold. The state is exact only at the committed
//! position it was taken, so a pending value, or a cache whose committed rows
//! differ from the session's, is refused. A model whose history is copied,
//! whose K/V is quantized, or whose plans span several Devices keeps refusing.
//!
//! The envelope's model identity is the loaded model's Model Artifact
//! digest. A step session's cache record names the Model Instance it runs on,
//! so the capture reads a copy of the record whose model reference is the
//! artifact. The record itself is not changed.
//!
//! Randomness: a sampling step returns its advanced stream state as an opaque
//! [`SamplingRngState`], which the capture refuses. [`inspectable_rng`]
//! converts it to the same stream position in an inspectable form that the
//! envelope carries.

use super::*;

use crate::generation::sampling_request_for_parameters;
use crate::inference_state::{
    ImportDestination, ImportExpectation, InferenceStateEnvelope, InferenceStateError,
    InferenceStateStore, RestoredBindings, StateAuthorization, StateBlobKind, StateCodecLimits,
    bind_recurrent_slots, capture_kv_state_with_recurrent, check_token_identity, decode_envelope,
    encode_envelope, identity_from_cache, kv_less_layers_of, state_layout_of,
    token_identity_digest,
};
use crate::inference_state_recurrent::RecurrentExpectation;
use crate::sampling::SamplingPolicy;
use crate::tensor::HostTensor;
use crate::{
    GenerationModelReference, KvLayerResourceBinding, MemoryAllocationClass, MemoryAllocationOwner,
    ModelArtifactId, RecurrentStateResourceBinding, SamplingRngState,
};
use magnetar_provider_api::provider_api::ProviderExecutionApi;

#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod tests;

/// The sampling stream position of a threaded state, as an inspectable state
/// the envelope can carry. The position round-trips exactly: a state built
/// here selects the same tokens as the state it was made from.
pub fn inspectable_rng(state: &SamplingRngState) -> SamplingRngState {
    SamplingRngState::inspectable(state.stream_position().to_le_bytes().to_vec())
}

/// The cache record as the state capture reads it: a copy whose model
/// reference is the loaded Model Artifact, so its identity is the artifact's
/// digest. Its component identity is the record's architecture string with
/// `|` written as `+`, the one separator the envelope's identifier grammar
/// does not admit; the mapping is fixed, so both sides of a transfer compute
/// the same value. Per-layer row widths are dropped when every layer has the
/// uniform row width the envelope describes. A layer width that differs, or is
/// absent (a recurrent layer), is kept, so the capture refuses it. The stored
/// record is left untouched.
fn artifact_view(cache: &KvCache, artifact: &ModelArtifactId) -> KvCache {
    let mut view = cache.clone();
    view.compatibility.model = GenerationModelReference::ModelArtifact(artifact.clone());
    view.compatibility.model_architecture = view
        .compatibility
        .model_architecture
        .map(|architecture| architecture.replace('|', "+"));
    let row = u64::from(view.layout.key_head_count) * u64::from(view.layout.head_dimension);
    let uniform = |widths: &Option<Vec<Option<u64>>>| {
        widths
            .as_ref()
            .is_none_or(|widths| widths.iter().all(|width| *width == Some(row)))
    };
    if uniform(&view.layout.layer_row_widths) && uniform(&view.layout.layer_value_row_widths) {
        view.layout.layer_row_widths = None;
        view.layout.layer_value_row_widths = None;
    }
    view
}

impl FirstNativeStepSession {
    /// Selects the token `logits` chooses after the committed tokens, under
    /// this session's parameters, threading `rng` the way the sampling plan
    /// does. Returns the token and the advanced stream state (`None` for
    /// greedy selection). With `rng` `None` the stream starts from the seed and
    /// step index, as `select_token` does.
    pub fn select_token_threaded(
        &self,
        logits: Vec<f32>,
        rng: Option<&SamplingRngState>,
    ) -> Result<(TokenId, Option<SamplingRngState>), InferenceApiError> {
        if self.selection.output_constraint.is_some() {
            return Err(InferenceApiError::GenerationFailed {
                reason: "output constraints are applied by the generation loop only".into(),
            });
        }
        let sampling_request = sampling_request_for_parameters(
            &self.request,
            &self.selection,
            &self.committed,
            logits,
            SamplingPolicy::default(),
            rng.cloned(),
        )
        .map_err(InferenceApiError::from)?;
        let selected = crate::select_next_token(&sampling_request).map_err(|error| {
            InferenceApiError::GenerationFailed {
                reason: error.to_string(),
            }
        })?;
        Ok((selected.selected_token_id, selected.updated_rng_state))
    }
}

impl ProductionLoadedModel {
    /// The recurrent state `session`'s model transfers: the slots its decode
    /// graph declares, and the layers `layout` (the model configuration's
    /// geometry) says keep no K/V. A model with neither returns the empty
    /// expectation, which is the K/V-only transfer.
    ///
    /// Refused, with the reason, for a model that carries recurrent state and
    /// also copies its K/V history, quantizes its K/V, or runs on several
    /// Devices: the state would not be the dense, single-Device, in-place store
    /// the envelope describes.
    fn recurrent_transfer(
        &mut self,
        session: &FirstNativeStepSession,
        layout: &KvCacheLayoutMetadata,
    ) -> Result<RecurrentExpectation, InferenceStateError> {
        let kv_less_layers = kv_less_layers_of(layout)?;
        let length = self
            .execution_engine
            .prefill_graph_length(session.prompt_token_count());
        let graphs = self
            .prompt_graphs(length)
            .map_err(|_| InferenceStateError::Binding { field: "graphs" })?;
        if !graphs.recurrent {
            return Ok(RecurrentExpectation {
                kv_less_layers,
                slots: Vec::new(),
            });
        }
        if graphs.history_input || self.execution_engine.copy_based_kv {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "recurrent state with copied K/V history is not transferred",
            });
        }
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
        if kv_quantization_mode(precisions).is_some() {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "recurrent state with quantized K/V is not transferred",
            });
        }
        if plan_device_ids(&session.plans.prefill).len() > 1
            || plan_device_ids(&session.plans.decode).len() > 1
        {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "recurrent state on several Devices is not transferred",
            });
        }
        let bindings = recurrent_bindings(&graphs.decode)
            .map_err(|_| InferenceStateError::Binding { field: "graphs" })?;
        RecurrentExpectation::from_bindings(&bindings, kv_less_layers)
    }

    /// Encodes the committed K/V of `session` at its committed token boundary
    /// into a state envelope.
    ///
    /// `rng` must be inspectable (see `inspectable_rng`). `authorization`
    /// and `limits` are those of the existing state codec. Nothing is changed.
    /// Refused with `CaptureUnsupported` unless the session is `Committed`.
    pub fn step_export_state(
        &mut self,
        session: &FirstNativeStepSession,
        rng: &SamplingRngState,
        authorization: StateAuthorization,
        limits: &StateCodecLimits,
    ) -> Result<Vec<u8>, InferenceStateError> {
        if session.phase != FirstNativeStepPhase::Committed {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "the step session is not at a committed token boundary",
            });
        }
        let state = self
            .execution_engine
            .decode_kv_state(&mut self.runtime, &session.request)
            .map_err(|_| InferenceStateError::CaptureUnsupported {
                reason: "the step session has no committed KV state",
            })?;
        let binding = state
            .provider
            .clone()
            .unwrap_or_else(|| default_host_provider_binding(&self.runtime));
        let provider =
            resolve_kernel_execution_provider(&self.runtime, &binding).map_err(|_| {
                InferenceStateError::CaptureUnsupported {
                    reason: "the KV cache's Provider exposes no execution API",
                }
            })?;
        let cache = self.runtime.kv_cache(&state.cache).map_err(|_| {
            InferenceStateError::CaptureUnsupported {
                reason: "the step session's KV cache is unknown",
            }
        })?;
        let view = artifact_view(cache, &self.fixture.manifest.id);
        let recurrent = self.recurrent_transfer(session, &view.layout)?;
        // The recurrent state is the state after exactly the committed rows: the
        // prompt plus every committed token but the last. A cache at another
        // length holds state of another position.
        if !recurrent.slots.is_empty()
            && u64::from(view.layout.current_token_length)
                != (session.prompt_token_count() + session.committed.len() as u64).saturating_sub(1)
        {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "the cache's committed rows differ from the session's",
            });
        }
        let mut envelope = capture_kv_state_with_recurrent(
            provider.as_ref(),
            &view,
            rng,
            authorization,
            limits,
            &recurrent,
        )?;
        // The token identity: the prompt this session was begun with and every
        // token committed since, so a restore must supply exactly these.
        envelope.token_digest = Some(token_identity_digest(
            &session.request.input_token_ids,
            &session.committed,
        ));
        encode_envelope(&envelope, limits)
    }
}

/// The KV cache record a restored step session binds into. It is the same record
/// the engine creates for a fresh prefill of `request` (`create_prefill_kv_state`),
/// without registering it, so the restored state compares equal to a live one.
fn restore_template(
    engine: &E2eRuntimeModelExecutionEngine,
    runtime: &Runtime,
    request: &GenerationRequest,
) -> Result<KvCache, InferenceStateError> {
    let compatibility = engine.scoped_kv_compatibility(runtime, request);
    let id = KvCacheId::new("first-native-temporary-kv")
        .map_err(|_| InferenceStateError::Binding { field: "kv_cache" })?;
    let mut cache = KvCache::new(
        id,
        if request.session.is_some() {
            KvCacheScope::Session
        } else {
            KvCacheScope::Operation
        },
        compatibility,
        KvCacheLayoutMetadata::contiguous(
            engine.fixture.config.kv_layer_count() as u32,
            engine.fixture.config.architecture.kv_head_count as u32,
            engine.fixture.config.architecture.head_dimension as u32,
            request
                .prompt_token_count
                .saturating_add(request.max_new_tokens)
                .max(engine.prefill_graph_length(request.input_token_ids.len() as u64) as usize)
                .max(1) as u32,
            ComputeDType::Float32,
        )
        .with_layer_row_widths(engine.fixture.config.kv_row_widths())
        .with_layer_value_row_widths(engine.fixture.config.kv_value_row_widths()),
    );
    if let Some(session) = &request.session {
        cache = cache.with_session(session.clone());
    }
    Ok(cache)
}

/// One restored K or V store, `[capacity, row]`: the snapshot's committed rows,
/// then zero rows up to the cache's token capacity, as the in-place store expects.
fn restored_store(
    envelope: &InferenceStateEnvelope,
    layer: u32,
    kind: StateBlobKind,
    capacity: u64,
    row: u64,
) -> Result<HostTensor, InferenceStateError> {
    let blob = envelope
        .blobs
        .iter()
        .find(|blob| blob.layer == layer && blob.kind == kind)
        .ok_or(InferenceStateError::MissingTensor { layer })?;
    let (chunks, remainder) = blob.bytes.as_chunks::<4>();
    if !remainder.is_empty() || chunks.len() as u64 > capacity * row {
        return Err(InferenceStateError::InvalidTensorShape { layer });
    }
    let mut data: Vec<f32> = chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    data.resize((capacity * row) as usize, 0.0);
    Ok(HostTensor {
        shape: vec![capacity, row],
        data,
    })
}

impl ProductionLoadedModel {
    /// Restores a snapshot written by [`Self::step_export_state`] into a new step
    /// session, positioned at the snapshot's committed token boundary.
    ///
    /// `committed_tokens` are the tokens the snapshot was taken at, in generation
    /// order, and `prompt` the prompt of the exporting session. The envelope
    /// carries only a digest of those ids (its token identity), so the restore
    /// recomputes the digest from the caller's tokens and refuses a mismatch
    /// before anything is admitted. An envelope without a token identity (a
    /// version 1 envelope) is refused unless `destination.accept_unidentified_state`
    /// is set. `max_new_tokens` must be that of the exporting session.
    ///
    /// The envelope is admitted through `store`, which owns the single-use
    /// replay ledger; the caller keeps that store and releases a restored session
    /// with `store.release` once it is done. The returned RNG state is the
    /// inspectable stream position the snapshot carried.
    ///
    /// Fail closed. Refused, with nothing left published: a stream position that
    /// is not 8 bytes (an opaque RNG state), a snapshot that does not start at
    /// position zero, a token identity mismatch or absence, an empty or
    /// mismatched committed history, a copy-based engine, a store too small for
    /// the snapshot, and any admission refusal (identity, tenant, source,
    /// destination, expiry, replay, quota, corruption). The token identity is
    /// checked before admission, so that refusal leaves a single-use envelope
    /// unconsumed. A refusal after admission consumes a single-use envelope.
    #[allow(clippy::too_many_arguments)]
    pub fn step_import_state(
        &mut self,
        store: &mut InferenceStateStore,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        prompt: PromptInput,
        max_new_tokens: usize,
        committed_tokens: &[TokenId],
    ) -> Result<(FirstNativeStepSession, SamplingRngState), InferenceStateError> {
        if self.execution_engine.copy_based_kv {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "restore binds in-place KV history only",
            });
        }
        if committed_tokens.is_empty() {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "a restored session resumes at a committed token boundary",
            });
        }
        let envelope = decode_envelope(bytes, limits)?;
        if <[u8; 8]>::try_from(envelope.rng_state.as_slice()).is_err() {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "RNG state is opaque",
            });
        }
        if envelope.position.position_start != 0 {
            return Err(InferenceStateError::IncompatibleState {
                field: "position_start",
            });
        }
        let mut session = self
            .begin_step_session(prompt, max_new_tokens)
            .map_err(|_| InferenceStateError::Binding { field: "session" })?;
        match self.bind_restored_session(
            &mut session,
            store,
            bytes,
            limits,
            destination,
            &envelope,
            committed_tokens,
        ) {
            Ok(()) => Ok((
                session,
                SamplingRngState::inspectable(envelope.rng_state.clone()),
            )),
            Err(error) => {
                let _ = self.step_cancel(&mut session);
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_restored_session(
        &mut self,
        session: &mut FirstNativeStepSession,
        store: &mut InferenceStateStore,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        envelope: &InferenceStateEnvelope,
        committed_tokens: &[TokenId],
    ) -> Result<(), InferenceStateError> {
        // Before anything else: the snapshot must have been taken under exactly
        // these prompt and committed tokens. Checked before admission, so a
        // refusal publishes nothing and does not consume a single-use envelope.
        check_token_identity(
            envelope,
            &session.request.input_token_ids,
            committed_tokens,
            destination.accept_unidentified_state,
        )?;
        // The KV rows after `n` committed tokens are the prompt plus `n - 1`: the
        // last committed token's row is written by the decode step that feeds it.
        let rows = session.prompt_token_count() + committed_tokens.len() as u64 - 1;
        if u64::from(envelope.position.committed_tokens) != rows {
            return Err(InferenceStateError::IncompatibleState {
                field: "committed_tokens",
            });
        }
        let request = session.request.clone();
        let template = restore_template(&self.execution_engine, &self.runtime, &request)?;
        if u64::from(template.layout.token_capacity) < rows {
            return Err(InferenceStateError::QuotaExceeded {
                field: "kv_capacity",
            });
        }
        // Identity is read from the same view the capture used (`artifact_view`),
        // so both sides compute the same model and component identities.
        let view = artifact_view(&template, &self.fixture.manifest.id);
        let recurrent = self.recurrent_transfer(session, &view.layout)?;
        let expectation = ImportExpectation {
            identity: identity_from_cache(&view)?,
            layout: state_layout_of(&view.layout)?,
            tenant: destination.tenant.clone(),
            local_node: destination.local_node.clone(),
            trusted_sources: destination.trusted_sources.clone(),
            now_millis: destination.now_millis,
            max_committed_tokens: destination.max_committed_tokens,
            max_state_bytes: destination.max_state_bytes,
        };
        // Admission publishes the envelope to the caller's store only when every
        // check has passed. Binding below can still fail; then the session is
        // released unbound, which also returns its single-use envelope unspent.
        store.import_with_recurrent(
            session.session.clone(),
            bytes,
            limits,
            &expectation,
            &recurrent,
        )?;
        // The restored state must carry the Provider the session's decode plan
        // was prepared for: `prepare_history_decode_step` refuses a state whose
        // Provider differs from the plan's.
        let Some(binding) = session.plans.decode.scope.provider.clone() else {
            store.release_unbound(&session.session);
            return Err(InferenceStateError::Binding { field: "provider" });
        };
        match self.bind_restored_cache(
            &template,
            envelope,
            &request,
            committed_tokens,
            rows,
            binding,
            &recurrent,
        ) {
            Ok(()) => {
                session.committed = committed_tokens.to_vec();
                session.phase = FirstNativeStepPhase::Committed;
                Ok(())
            }
            Err(error) => {
                store.release_unbound(&session.session);
                Err(error)
            }
        }
    }

    /// Creates the restored cache, admits its K and V stores through the
    /// Provider, and publishes the engine's committed state for `request`. Any
    /// failure releases every resource admitted so far.
    #[allow(clippy::too_many_arguments)]
    fn bind_restored_cache(
        &mut self,
        template: &KvCache,
        envelope: &InferenceStateEnvelope,
        request: &GenerationRequest,
        committed_tokens: &[TokenId],
        rows: u64,
        binding: ProviderBinding,
        recurrent: &RecurrentExpectation,
    ) -> Result<(), InferenceStateError> {
        let provider = resolve_kernel_execution_provider(&self.runtime, &binding)
            .map_err(|_| InferenceStateError::Binding { field: "provider" })?;
        let cache = self
            .runtime
            .create_kv_cache(template.clone())
            .map_err(|_| InferenceStateError::QuotaExceeded { field: "kv_cache" })?;
        let mut admitted = Vec::new();
        let bound = self.bind_restored_layers(
            &cache,
            envelope,
            recurrent,
            provider.as_ref(),
            &mut admitted,
        );
        let (layers, slots) = match bound {
            Ok(bound) => bound,
            Err(error) => {
                self.discard_restored_cache(&cache, provider.as_ref(), &admitted);
                return Err(error);
            }
        };
        // Publish the committed bindings and the committed row count together.
        if let Err(error) = self.publish_restored_cache(&cache, &layers, slots, rows) {
            self.discard_restored_cache(&cache, provider.as_ref(), &admitted);
            return Err(error);
        }
        let layer_kv = layers
            .iter()
            .map(|(&layer, binding)| {
                (
                    layer as usize,
                    FirstNativeLayerKvState {
                        k: binding.k.clone(),
                        v: binding.v.clone(),
                        rows: Some(rows),
                        history_schema: None,
                        history_owner: None,
                        history_position: None,
                    },
                )
            })
            .collect();
        let state = FirstNativeExecutionKvState {
            cache: cache.clone(),
            compatibility: self
                .execution_engine
                .scoped_kv_compatibility(&self.runtime, request),
            session: request.session.clone(),
            tokenizer: request.tokenizer.clone(),
            generated: FirstNativeCommittedTokens::from_tokens(committed_tokens.to_vec()),
            layer_kv,
            provider: Some(binding),
        };
        if self
            .execution_engine
            .store_kv_state(request, state)
            .is_err()
        {
            self.discard_restored_cache(&cache, provider.as_ref(), &admitted);
            return Err(InferenceStateError::Binding { field: "kv_state" });
        }
        Ok(())
    }

    /// Admits each layer's K and V stores through the Provider, recording every
    /// admitted resource so a failure can release it.
    fn bind_restored_layers(
        &mut self,
        cache: &KvCacheId,
        envelope: &InferenceStateEnvelope,
        recurrent: &RecurrentExpectation,
        provider: &dyn ProviderExecutionApi,
        admitted: &mut Vec<TensorResourceId>,
    ) -> Result<RestoredBindings, InferenceStateError> {
        let capacity = u64::from(
            self.runtime
                .kv_cache(cache)
                .map_err(|_| InferenceStateError::Binding { field: "kv_cache" })?
                .layout
                .token_capacity,
        );
        let row = u64::from(envelope.layout.row_elements);
        let mut layers = BTreeMap::new();
        for layer in 0..envelope.layout.layer_count {
            // A layer the configuration says keeps no K/V has no store.
            if recurrent.kv_less_layers.contains(&layer) {
                continue;
            }
            let mut stores = Vec::with_capacity(2);
            for (kind, role) in [(StateBlobKind::Key, "k"), (StateBlobKind::Value, "v")] {
                let tensor = restored_store(envelope, layer, kind, capacity, row)?;
                let staging = TensorResourceId::new(format!(
                    "kv-restore.{cache}.layer{layer}.{role}.staging"
                ));
                provider
                    .write_tensor(staging.clone(), tensor)
                    .map_err(|_| InferenceStateError::Binding { field: "kv_store" })?;
                let destination =
                    TensorResourceId::new(format!("kv.{cache}.layer{layer}.{role}.restored"));
                let copied = provider.copy_tensor_admitted(
                    self.runtime.memory_mut(),
                    &staging,
                    destination.clone(),
                    MemoryAllocationClass::KvCache,
                    MemoryAllocationOwner::Runtime,
                );
                let _ = provider.release_admitted_tensor(self.runtime.memory_mut(), &staging);
                let allocation =
                    copied.map_err(|_| InferenceStateError::QuotaExceeded { field: "memory" })?;
                admitted.push(destination.clone());
                stores.push((destination, allocation));
            }
            let [(k, k_allocation), (v, v_allocation)] = <[_; 2]>::try_from(stores)
                .map_err(|_| InferenceStateError::Binding { field: "kv_store" })?;
            layers.insert(
                layer,
                KvLayerResourceBinding {
                    k,
                    v,
                    k_allocation,
                    v_allocation,
                },
            );
        }
        let slots = bind_recurrent_slots(
            provider,
            self.runtime.memory_mut(),
            cache,
            envelope,
            recurrent,
            admitted,
        )?;
        Ok((layers, slots))
    }

    /// Publishes the bindings and the committed row count, through the Runtime's
    /// own commit path (the one a prefill commit takes).
    fn publish_restored_cache(
        &mut self,
        cache: &KvCacheId,
        layers: &BTreeMap<u32, KvLayerResourceBinding>,
        slots: BTreeMap<String, RecurrentStateResourceBinding>,
        rows: u64,
    ) -> Result<(), InferenceStateError> {
        self.runtime
            .prefill_kv_cache_completed(cache, rows as u32)
            .map_err(|_| InferenceStateError::QuotaExceeded { field: "kv_cache" })?;
        let record = self
            .runtime
            .kv_caches_mut()
            .cache_mut(cache)
            .map_err(|_| InferenceStateError::Binding { field: "kv_cache" })?;
        record.layer_resources.extend(
            layers
                .iter()
                .map(|(&layer, binding)| (layer, binding.clone())),
        );
        record.recurrent_resources = slots;
        Ok(())
    }

    /// Releases a restored cache and every store admitted for it.
    fn discard_restored_cache(
        &mut self,
        cache: &KvCacheId,
        provider: &dyn ProviderExecutionApi,
        admitted: &[TensorResourceId],
    ) {
        for resource in admitted {
            let _ = provider.release_admitted_tensor(self.runtime.memory_mut(), resource);
        }
        let _ = self.runtime.release_kv_cache(cache);
        let _ = self.runtime.kv_caches_mut().forget_released(cache);
    }
}
