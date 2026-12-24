//! Inference session lifecycle and session observations on the Runtime.

use super::*;
use crate::SamplingRngState;
use crate::inference_state::{
    ImportDestination, InferenceStateError, InferenceStateStore, RestoreTarget, StateAuthorization,
    StateCodecLimits, TokenIdentity, capture_kv_state_with_recurrent, decode_envelope,
    encode_envelope, token_identity_digest, verify_token_identity,
};
use crate::inference_state_recurrent::RecurrentExpectation;

impl Runtime {
    pub fn create_inference_session(
        &mut self,
        request: SessionCreationRequest,
    ) -> Result<InferenceSessionId, SessionError> {
        if !self.initialized {
            return Err(SessionError::RuntimeShutdown);
        }
        self.observe_session(
            SessionObservationKind::CreateRequested,
            None,
            "session create requested",
            request.correlation_id.clone(),
        );
        let id = next_inference_session_id();
        let affinity = runtime_session_affinity(self.context.id);
        match InferenceSession::create(id.clone(), request, affinity) {
            Ok(session) => {
                self.observe_session(
                    SessionObservationKind::Created,
                    Some(id.clone()),
                    "session created",
                    session.correlation_id.clone(),
                );
                self.observe_session(
                    SessionObservationKind::Ready,
                    Some(id.clone()),
                    "session ready",
                    session.correlation_id.clone(),
                );
                self.sessions.insert(id.clone(), session);
                Ok(id)
            }
            Err(error) => {
                self.observe_session(
                    SessionObservationKind::CreationFailed,
                    Some(id),
                    error.to_string(),
                    None,
                );
                Err(error)
            }
        }
    }

    pub fn create_one_shot_session(
        &mut self,
        request: SessionCreationRequest,
    ) -> Result<InferenceSessionId, SessionError> {
        self.create_inference_session(request)
    }

    pub fn inference_session(
        &self,
        session: &InferenceSessionId,
    ) -> Result<&InferenceSession, SessionError> {
        self.sessions
            .get(session)
            .ok_or(SessionError::SessionNotFound)
    }

    pub fn inference_session_mut(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<&mut InferenceSession, SessionError> {
        self.sessions
            .get_mut(session)
            .ok_or(SessionError::SessionNotFound)
    }

    pub fn session_status(
        &self,
        session: &InferenceSessionId,
        access: &SessionAccessPolicy,
    ) -> Result<SessionStatus, SessionError> {
        if !access.permits(session) {
            return Err(SessionError::Unauthorized);
        }
        Ok(self.inference_session(session)?.status())
    }

    pub fn start_session_operation(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<SessionOperationAdmission, SessionError> {
        let admission = self.inference_session_mut(session)?.start_operation()?;
        self.observe_session(
            match admission {
                SessionOperationAdmission::Started => SessionObservationKind::OperationStarted,
                SessionOperationAdmission::Queued => SessionObservationKind::PolicyRejection,
            },
            Some(session.clone()),
            match admission {
                SessionOperationAdmission::Started => "session operation started",
                SessionOperationAdmission::Queued => "session operation queued",
            },
            None,
        );
        Ok(admission)
    }

    pub fn finish_session_operation(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<(), SessionError> {
        self.inference_session_mut(session)?.finish_operation()?;
        self.observe_session(
            SessionObservationKind::OperationCompleted,
            Some(session.clone()),
            "session operation completed",
            None,
        );
        Ok(())
    }

    pub fn cancel_inference_session(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<(), SessionError> {
        self.inference_session_mut(session)?.cancel()?;
        self.release_inference_state(session);
        let cache_ids = self.releasable_session_kv_cache_ids(session);
        for cache in &cache_ids {
            self.release_kv_cache(cache)
                .map_err(|error| SessionError::ResourceCleanupFailed {
                    reason: error.to_string(),
                })?;
        }
        self.observe_session(
            SessionObservationKind::Cancelled,
            Some(session.clone()),
            "session cancelled",
            None,
        );
        Ok(())
    }

    pub fn drain_inference_session(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<(), SessionError> {
        self.inference_session_mut(session)?.drain()?;
        self.observe_session(
            SessionObservationKind::Draining,
            Some(session.clone()),
            "session draining",
            None,
        );
        Ok(())
    }

    pub fn close_inference_session(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<(), SessionError> {
        self.inference_session_mut(session)?.close()?;
        self.release_inference_state(session);
        let cache_ids = self.releasable_session_kv_cache_ids(session);
        for cache in &cache_ids {
            self.release_kv_cache(cache)
                .map_err(|error| SessionError::ResourceCleanupFailed {
                    reason: error.to_string(),
                })?;
        }
        let persist_prefix_entries = self.inference_session(session)?.policy.prefix_cache_allowed;
        self.prefix_caches
            .release_session_entries(session, persist_prefix_entries);
        self.observe_session(
            SessionObservationKind::Closed,
            Some(session.clone()),
            "session closed",
            None,
        );
        Ok(())
    }

    /// Forgets a closed or expired session: removes its record and the
    /// records of its released KV caches that no prefix cache entry still
    /// names as backing. A resident Model Instance serving many one-shot
    /// requests calls this after each close so session and cache tables
    /// stay proportional to live sessions rather than to every request
    /// ever served (`bound-memory-manager-bookkeeping`). An open session is
    /// left untouched and reported as still active.
    pub fn forget_closed_inference_session(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<(), SessionError> {
        if !matches!(
            self.inference_session(session)?.lifecycle,
            SessionLifecycleState::Closed | SessionLifecycleState::Expired
        ) {
            return Err(SessionError::SessionActive);
        }
        let forgettable: Vec<KvCacheId> = self
            .kv_caches
            .caches()
            .filter(|cache| cache.session.as_ref() == Some(session))
            .filter(|cache| cache.lifecycle == KvCacheLifecycleState::Released)
            .filter(|cache| {
                !self
                    .prefix_caches
                    .entries()
                    .any(|entry| entry.backing_kv_cache.cache == cache.id)
            })
            .map(|cache| cache.id.clone())
            .collect();
        for cache in &forgettable {
            let _ = self.kv_caches.forget_released(cache);
        }
        self.release_inference_state(session);
        self.sessions.remove(session);
        Ok(())
    }

    pub fn expire_inference_sessions(&mut self, now_millis: u64) -> Vec<InferenceSessionId> {
        let expired = self
            .sessions
            .iter_mut()
            .filter_map(|(id, session)| session.expire_if_needed(now_millis).then_some(id.clone()))
            .collect::<Vec<_>>();
        for session in &expired {
            self.release_inference_state(session);
            for cache in self.releasable_session_kv_cache_ids(session) {
                let _ = self.release_kv_cache(&cache);
            }
            self.prefix_caches.release_session_entries(session, false);
            self.observe_session(
                SessionObservationKind::Expired,
                Some(session.clone()),
                "session expired",
                None,
            );
        }
        expired
    }

    pub fn apply_session_to_generation(
        &self,
        request: &mut GenerationRequest,
    ) -> Result<(), SessionError> {
        let Some(session_id) = request.session.as_ref() else {
            return Ok(());
        };
        let session = self.inference_session(session_id)?;
        session
            .policy
            .validate_generation(request.prompt_token_count, request.max_new_tokens)?;
        request.model = session.model.clone();
        request.tokenizer = session.tokenizer.clone();
        request.max_total_tokens = session.policy.max_total_tokens;
        request.cancellation.requested |= session.operation.cancellation_requested;
        request.correlation_id = session
            .correlation_id
            .clone()
            .or_else(|| request.correlation_id.clone());
        Ok(())
    }

    pub fn session_memory_admission(
        &self,
        session: &InferenceSessionId,
    ) -> Result<MemoryAdmissionDecision, SessionError> {
        self.inference_session(session)?
            .memory_admission(&self.memory)
    }

    /// Turns on portable inference state transfer for this Runtime, with
    /// `budget_bytes` bounding the admitted state its imports may hold. Off by
    /// default: while off, [`Self::export_session_state`] and
    /// [`Self::import_session_state`] are refused and nothing is captured or
    /// published.
    ///
    /// Enabling is once per Runtime. A second call is refused with
    /// [`InferenceStateError::TransferAlreadyEnabled`] and changes nothing, so
    /// the replay ledger and the admitted state survive it.
    pub fn enable_inference_state_transfer(
        &mut self,
        budget_bytes: u64,
    ) -> Result<(), InferenceStateError> {
        if self.inference_states.is_some() {
            return Err(InferenceStateError::TransferAlreadyEnabled);
        }
        self.inference_states = Some(InferenceStateStore::new(budget_bytes));
        Ok(())
    }

    /// Releases the state admitted for `session`, if any. The replay ledger is
    /// kept, so a single-use envelope stays consumed after its session ends.
    fn release_inference_state(&mut self, session: &InferenceSessionId) {
        if let Some(store) = self.inference_states.as_mut() {
            store.release(session);
        }
    }

    /// Encodes the committed state of `session` into a portable envelope.
    ///
    /// The session must hold exactly one live KV cache. Its identities come
    /// from that cache's own record, and its K/V bytes are read through the
    /// Provider the cache is bound to. Nothing is published or mutated.
    ///
    /// `tokens` is the prompt and committed token ids the state was produced
    /// under. When given, the envelope carries their token identity digest
    /// (the same digest the step session export writes), and a restore must
    /// supply the same tokens. `None` writes an envelope without a token
    /// identity, which a restore refuses unless its destination opts in.
    pub fn export_session_state(
        &self,
        session: &InferenceSessionId,
        rng: &SamplingRngState,
        authorization: StateAuthorization,
        limits: &StateCodecLimits,
        tokens: Option<TokenIdentity<'_>>,
    ) -> Result<Vec<u8>, InferenceStateError> {
        self.export_session_state_with_recurrent(
            session,
            rng,
            authorization,
            limits,
            tokens,
            &RecurrentExpectation::default(),
        )
    }

    /// [`Self::export_session_state`] for a model that keeps recurrent state.
    /// `recurrent` names the slots (from the model's decode graph) and the
    /// layers its configuration says keep no K/V; the session's cache must hold
    /// exactly that state, committed at its committed length. The envelope is
    /// then format version 4.
    pub fn export_session_state_with_recurrent(
        &self,
        session: &InferenceSessionId,
        rng: &SamplingRngState,
        authorization: StateAuthorization,
        limits: &StateCodecLimits,
        tokens: Option<TokenIdentity<'_>>,
        recurrent: &RecurrentExpectation,
    ) -> Result<Vec<u8>, InferenceStateError> {
        if self.inference_states.is_none() {
            return Err(InferenceStateError::TransferDisabled);
        }
        self.inference_session(session)
            .map_err(|_| InferenceStateError::CaptureUnsupported {
                reason: "session is not known to this runtime",
            })?;
        let caches: Vec<&KvCache> = self
            .kv_caches
            .caches()
            .filter(|cache| cache.session.as_ref() == Some(session))
            .filter(|cache| cache.lifecycle != KvCacheLifecycleState::Released)
            .collect();
        let [cache] = caches.as_slice() else {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "session does not hold exactly one live KV cache",
            });
        };
        let binding =
            cache
                .residency
                .provider
                .as_ref()
                .ok_or(InferenceStateError::CaptureUnsupported {
                    reason: "the KV cache is not bound to a Provider",
                })?;
        let provider = self
            .providers
            .provider(binding.as_str())
            .and_then(|provider| provider.execution_api())
            .ok_or(InferenceStateError::CaptureUnsupported {
                reason: "the KV cache's Provider exposes no execution API",
            })?;
        let mut envelope = capture_kv_state_with_recurrent(
            provider.as_ref(),
            cache,
            rng,
            authorization,
            limits,
            recurrent,
        )?;
        envelope.token_digest =
            tokens.map(|tokens| token_identity_digest(tokens.prompt, tokens.committed));
        encode_envelope(&envelope, limits)
    }

    /// Restores an exported envelope into a new inference session.
    ///
    /// The session is created first. The envelope is admitted against
    /// `template` (the destination's model, tokenizer, adapter, layout and
    /// geometry) and bound into fresh KV resources through the Provider named
    /// `provider_name`. The restored cache is then attached to the new session.
    /// Any refusal removes the new session and releases what was admitted.
    ///
    /// `tokens` is the prompt and committed token ids the restore expects. The
    /// envelope's token identity is verified against them before the session
    /// is created, so a refusal publishes nothing and leaves a single-use
    /// envelope unconsumed. An envelope without a token identity is refused
    /// unless `destination.accept_unidentified_state` is set.
    ///
    /// A single-use envelope is consumed only when the restored session is
    /// returned: every refusal leaves it usable.
    #[allow(clippy::too_many_arguments)]
    pub fn import_session_state(
        &mut self,
        provider_name: &str,
        request: SessionCreationRequest,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        template: KvCache,
        tokens: Option<TokenIdentity<'_>>,
    ) -> Result<(InferenceSessionId, KvCacheId), InferenceStateError> {
        let recurrent = RecurrentExpectation {
            kv_less_layers: crate::inference_state::kv_less_layers_of(&template.layout)?,
            slots: Vec::new(),
        };
        self.import_session_state_with_recurrent(
            provider_name,
            request,
            bytes,
            limits,
            destination,
            template,
            tokens,
            &recurrent,
        )
    }

    /// [`Self::import_session_state`] for a destination whose model keeps the
    /// recurrent state in `recurrent`. The restored slots are bound with the
    /// K/V, or nothing is: a refusal at any point removes the new session and
    /// releases every Provider resource and MemoryManager allocation made.
    #[allow(clippy::too_many_arguments)]
    pub fn import_session_state_with_recurrent(
        &mut self,
        provider_name: &str,
        request: SessionCreationRequest,
        bytes: &[u8],
        limits: &StateCodecLimits,
        destination: &ImportDestination,
        mut template: KvCache,
        tokens: Option<TokenIdentity<'_>>,
        recurrent: &RecurrentExpectation,
    ) -> Result<(InferenceSessionId, KvCacheId), InferenceStateError> {
        if self.inference_states.is_none() {
            return Err(InferenceStateError::TransferDisabled);
        }
        // Before the session is created and before admission: a token identity
        // refusal leaves no session and no replay-ledger entry behind.
        let decoded = decode_envelope(bytes, limits)?;
        verify_token_identity(&decoded, tokens, destination.accept_unidentified_state)?;
        let provider = self
            .providers
            .provider(provider_name)
            .and_then(|provider| provider.execution_api())
            .ok_or(InferenceStateError::Binding { field: "provider" })?;
        bind_template_residency(&mut template, provider_name)?;
        let session = self
            .create_inference_session(request)
            .map_err(|_| InferenceStateError::Binding { field: "session" })?;
        let restored = match self.inference_states.as_mut() {
            Some(store) => store.import_bound_with_recurrent(
                session.clone(),
                bytes,
                limits,
                destination,
                template,
                RestoreTarget {
                    kv: &mut self.kv_caches,
                    memory: &mut self.memory,
                    provider: provider.as_ref(),
                },
                recurrent,
            ),
            None => Err(InferenceStateError::TransferDisabled),
        };
        let cache = match restored {
            Ok(cache) => cache,
            Err(error) => {
                self.sessions.remove(&session);
                return Err(error);
            }
        };
        if let Err(error) = self.attach_restored_cache(&session, &cache) {
            let _ = self.release_kv_cache(&cache);
            let _ = self.kv_caches.forget_released(&cache);
            // Unreachable today: `attach_restored_cache` cannot fail, so this
            // withdraw has no input to run on. Its three failure points:
            // - `cache_mut(cache)`: `cache` was issued by `kv.create` in
            //   `bind_restored_cache` and returned as Ok; nothing between there
            //   and here removes it from the K/V caches.
            // - `sync_kv_quota`: it refuses only a cache whose owner is a Model
            //   Instance and is registered. `identity_from_cache` refuses every
            //   import template that does not name a Model Artifact, and
            //   `kv.create` does not change the model, so the restored cache has
            //   no quota owner and `sync_kv_quota` returns Ok.
            // - `inference_session_mut(session)`: `session` was inserted by
            //   `create_inference_session` just above, and the restore path
            //   does not remove it from `self.sessions`.
            if let Some(store) = self.inference_states.as_mut() {
                store.withdraw(&session);
            }
            self.sessions.remove(&session);
            return Err(error);
        }
        Ok((session, cache))
    }

    /// Makes a freshly restored cache the KV cache of `session`, and charges
    /// its pages to the owning Model Instance's quota.
    fn attach_restored_cache(
        &mut self,
        session: &InferenceSessionId,
        cache: &KvCacheId,
    ) -> Result<(), InferenceStateError> {
        self.kv_caches
            .cache_mut(cache)
            .map_err(|_| InferenceStateError::Binding { field: "kv_cache" })?
            .session = Some(session.clone());
        self.sync_kv_quota(cache)
            .map_err(|_| InferenceStateError::QuotaExceeded {
                field: "model_quota",
            })?;
        self.inference_session_mut(session)
            .map_err(|_| InferenceStateError::Binding { field: "session" })?
            .resources
            .kv_cache = Some(cache.clone());
        Ok(())
    }

    fn observe_session(
        &mut self,
        kind: SessionObservationKind,
        session: Option<InferenceSessionId>,
        message: impl Into<String>,
        correlation_id: Option<CorrelationId>,
    ) {
        let capacity = self.context.config.session_observation_capacity;
        if capacity == 0 {
            self.dropped_session_observations += 1;
            return;
        }
        if self.session_observations.len() >= capacity {
            self.session_observations.pop_front();
            self.dropped_session_observations += 1;
        }
        self.session_observations.push_back(SessionObservation {
            kind,
            session,
            message: message.into(),
            correlation_id,
        });
    }
}

/// Binds the template's residency to the Provider that will hold the restored
/// tensors. A template already bound to another Provider, or one whose
/// residency is not the plain host residency, is refused: the tensors would
/// otherwise be written to one Provider and exported through another.
fn bind_template_residency(
    template: &mut KvCache,
    provider_name: &str,
) -> Result<(), InferenceStateError> {
    match template.residency.provider.as_ref() {
        Some(bound) if bound.as_str() == provider_name => Ok(()),
        Some(_) => Err(InferenceStateError::Binding { field: "provider" }),
        None if template.residency == crate::KvCacheResidency::host() => {
            template.residency =
                crate::KvCacheResidency::provider_owned(crate::ProviderBinding::new(provider_name));
            Ok(())
        }
        None => Err(InferenceStateError::Binding { field: "provider" }),
    }
}
