//! Inference session lifecycle and session observations on the Runtime.

use super::*;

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
