//! One decode step of several sessions in one pass
//! (`decode-sessions-in-one-pass`): each session is a row of the pass, at its
//! own position over its own KV stores.

use super::*;
use crate::AdapterSetId;
use crate::first_native_runtime::dispatch::AttentionGeometry;
use crate::first_native_runtime::engine::{
    RecordingStage, STEP_ADVANCING_ATTRIBUTES, SharedPassKey, StoreHolder, TOKENS_INPUT,
    shared_pass_input, step_evidence,
};
use crate::first_native_runtime::graph_execution::KvRole;
use crate::first_native_runtime::shared_decode::{
    provider_runs_shared_graph, share_decode_graph, store_edge,
};
use crate::operator::ATTENTION_BY_ROW_MAX_ROWS;

/// Why sessions did not decode in one pass. Each of them still awaits its
/// decode step, whose rows were not written or are written again.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum NotShared {
    /// The model, its Provider or these sessions cannot share a pass. Nothing
    /// ran.
    Unsupported(String),
    /// The pass was tried and failed.
    Failed(InferenceApiError),
}

impl From<InferenceApiError> for NotShared {
    fn from(error: InferenceApiError) -> Self {
        Self::Failed(error)
    }
}

/// A pass over the next step of several sessions.
struct SharedPass<'a> {
    key: SharedPassKey,
    graphs: &'a CachedExtendGraph,
    /// The first session's.
    cache: &'a KvCacheId,
    /// The rows' tokens and positions.
    inputs: [HostTensor; 2],
    /// Every row's stores, by graph input.
    stores: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    /// How many rows the first session's stores hold.
    position: u64,
}

impl FirstNativeStepSession {
    /// Whether one pass may run the next step of both sessions: they await a
    /// decode, under the same pinned Kernels and the same adapters.
    pub(super) fn decodes_beside(&self, other: &Self) -> bool {
        self.phase == FirstNativeStepPhase::Committed
            && other.phase == FirstNativeStepPhase::Committed
            && self.plans.decode.pin_set.id() == other.plans.decode.pin_set.id()
            && self.adapters() == other.adapters()
    }

    fn adapters(&self) -> Option<&AdapterSetId> {
        AdapterSetId::effective(self.request.parameters.adapter_set.as_ref())
    }
}

impl ProductionLoadedModel {
    /// The most sessions that one decode pass serves on this model, or why
    /// each session decodes in a pass of its own. It is what an operator who
    /// serves several clients is told: sharing passes changes how many tokens
    /// come out per second, never which ones. The precision of its KV history
    /// is known once a prompt has run. Runs nothing on the Device.
    pub fn sessions_per_decode_pass(&self) -> Result<usize, String> {
        let most = self.sessions_per_pass()?;
        let precisions = self.kv_pool.precision_resolution();
        if precisions.is_some_and(|kv| kv_quantization_mode(kv.resolved).is_some()) {
            return Err("its KV history is not kept in f32".into());
        }
        // What a graph is refused for does not depend on its rows.
        self.shared_graph(0, 2)
            .map_err(|refusal| match refusal {
                NotShared::Unsupported(reason) => reason,
                NotShared::Failed(error) => error.to_string(),
            })
            .map(|_| most)
    }

    /// [`Self::sessions_per_decode_pass`] without a look at the model's graph,
    /// which the first pass has.
    pub(super) fn sessions_per_pass(&self) -> Result<usize, String> {
        // Measurement branch: every session decodes alone.
        if std::env::var("MEASURED_PASS").as_deref() == Ok("alone") {
            return Err("this measurement asked for it".into());
        }
        if self.graph_cache.tensor_parallel() || self.graph_cache.layer_placement().is_some() {
            return Err("it is split over several Devices".into());
        }
        if !self.graph_cache.supports_extend_graph() {
            return Err("its Component exports no graph over several tokens".into());
        }
        for operator in ["rope-by-row", "attention-by-row"] {
            if !provider_advertises_operator(&self.runtime, &self.provider_binding, operator) {
                return Err(format!("its Provider has no Kernel for `{operator}`"));
            }
        }
        Ok(ATTENTION_BY_ROW_MAX_ROWS)
    }

    /// The graph of a pass over `rows` sessions. It is the same at every
    /// position (`verify_graphs`): `start` only says where to build it.
    fn shared_graph(&self, start: u64, rows: u64) -> Result<Arc<CachedExtendGraph>, NotShared> {
        let extend = self.verify_graphs_with(start, rows, |position, rows| {
            self.component_extend_graph(position, rows)
        })?;
        let geometry = AttentionGeometry::from(&self.fixture.config.architecture);
        extend
            .shared(|graph| {
                let shared = share_decode_graph(graph, rows, geometry)?;
                if provider_runs_shared_graph(&self.runtime, &self.provider_binding, &shared) {
                    Ok(shared)
                } else {
                    Err("the Provider's Kernels do not honour every attribute".into())
                }
            })
            .map_err(NotShared::Unsupported)
    }

    /// Runs the next decode step of `sessions` in one pass. Each session's
    /// step then awaits its token, as after [`Self::step_decode`], with the
    /// logits of its own row. Their KV history must be kept in place.
    pub(super) fn step_decode_together(
        &mut self,
        sessions: &mut [&mut FirstNativeStepSession],
    ) -> Result<(), NotShared> {
        // A group replays its last pass in whatever order it comes.
        sessions.sort_by_cached_key(|session| self.store_holder(session));
        let unsupported = |reason: &str| NotShared::Unsupported(reason.into());
        // What stops one session is its own step's to report.
        let refused = |error: InferenceApiError| NotShared::Unsupported(error.to_string());
        let rows = sessions.len();
        let Some((first, others)) = sessions.split_first() else {
            return Err(unsupported("no session"));
        };
        let most = self.sessions_per_pass().map_err(NotShared::Unsupported)?;
        if !(2..=most).contains(&rows) {
            return Err(NotShared::Unsupported(format!(
                "a pass takes 2 to {most} sessions, not {rows}"
            )));
        }
        if !others.iter().all(|other| first.decodes_beside(other)) {
            return Err(unsupported(
                "the sessions differ in phase, pins or adapters",
            ));
        }
        // A session older than a revocation follows it in its own step, which
        // may close it.
        let epoch = self.runtime.kernel_registry().revocation_epoch();
        if sessions.iter().any(|session| {
            session.plans.prefill.revocation_epoch != epoch
                || session.plans.decode.revocation_epoch != epoch
        }) {
            return Err(unsupported("a Kernel was revoked since a session began"));
        }
        let mut states = Vec::with_capacity(rows);
        for session in sessions.iter() {
            let state = self
                .execution_engine
                .decode_kv_state(&mut self.runtime, &session.request)
                .map_err(refused)?;
            let held = session.committed_rows();
            if state.compatibility.quantization_mode.is_some()
                || state.layer_kv.is_empty()
                || state
                    .layer_kv
                    .values()
                    .any(|layer| layer.rows != Some(held))
            {
                return Err(unsupported("a history is not kept in f32 stores in place"));
            }
            if state.provider.as_ref() != Some(&self.provider_binding) {
                return Err(unsupported("a history is on another Provider"));
            }
            self.runtime
                .kv_cache_can_append(&state.cache, 1)
                .map_err(|error| refused(error.into()))?;
            if committed_store_capacity(&self.runtime, &state).map_err(refused)? <= held {
                return Err(unsupported("a session's stores are full"));
            }
            states.push(state);
        }

        for session in sessions.iter() {
            self.check_extend_position_limit(session.committed_rows(), 1)
                .map_err(refused)?;
        }
        let graphs = self.shared_graph(sessions[0].committed_rows(), rows as u64)?;
        let resident_bindings = self.row_stores(&graphs.graph, &states)?;
        require_ready_first_native_instance(&self.runtime, &self.instance)?;

        // A row without its token would be padded with another session's, so
        // a session of the pass without one refuses the pass.
        let pending_tokens: Vec<TokenId> = sessions
            .iter()
            .map(|session| {
                session.committed.last().copied().ok_or_else(|| {
                    InferenceApiError::GenerationFailed {
                        reason: "a session of the pass has no committed token to decode".into(),
                    }
                })
            })
            .collect::<Result<_, _>>()?;
        let positions: Vec<f32> = sessions
            .iter()
            .map(|session| session.committed_rows() as f32)
            .collect();
        let inputs = [
            HostTensor::new([rows as u64], pad_prompt_ids(&pending_tokens, rows))
                .map_err(runtime_generation_failed)?,
            HostTensor::new([rows as u64], positions).map_err(runtime_generation_failed)?,
        ];
        let first_rows = sessions[0].committed_rows();
        let key = SharedPassKey {
            graph: graphs.memo.fingerprint(&graphs.graph).clone(),
            pin_set: sessions[0].plans.decode.pin_set.id(),
            adapters: sessions[0].adapters().cloned(),
            rows: sessions
                .iter()
                .map(|session| {
                    let ahead = session.committed_rows().wrapping_sub(first_rows);
                    (self.store_holder(session), ahead)
                })
                .collect(),
        };
        let mut plan = graphs
            .prepared_plan(
                &self.runtime,
                &self.instance,
                rows as u64,
                &self.provider_binding,
                &sessions[0].plans.decode.pin_set,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?;
        let mut events = Vec::new();
        self.runtime.phase_ledger_mut().begin_step(StepKind::Decode);
        // The stores are the sessions': the pass only fills their next row,
        // which counts once its token commits.
        let ran = self.run_shared_pass(
            SharedPass {
                key,
                graphs: &graphs,
                cache: &states[0].cache,
                inputs,
                stores: resident_bindings,
                position: first_rows,
            },
            &mut plan,
            &mut events,
        );
        self.runtime.phase_ledger_mut().end_step();
        let (dispatch, mut bindings, _, provider) = ran?;
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let logits = bindings
            .remove(&TensorEdgeId::new("logits"))
            .filter(|logits| vocab > 0 && logits.data.len() == vocab * rows)
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "the pass did not produce one logits row per session".into(),
            })?;
        self.step_replay.count_device_selection(|stats| {
            stats.decode_steps += rows as u64;
            stats.full_row_readbacks += rows as u64;
            stats.logit_values_read += logits.data.len() as u64;
        });

        for ((session, mut state), row) in sessions
            .iter_mut()
            .zip(states)
            .zip(logits.data.chunks_exact(vocab))
        {
            let held = session.committed_rows();
            for layer in state.layer_kv.values_mut() {
                layer.rows = Some(held + 1);
            }
            state.provider = Some(provider.clone());
            let evidence = step_evidence(
                &dispatch,
                // Both were checked above and by the pass itself.
                [true, true],
                &session.request,
                session.committed.len(),
                1,
                held as usize,
                &state.cache,
            )
            .with_context(format!("sessions_in_pass={rows}"));
            let cache = state.cache.clone();
            // An earlier session of the pass keeps its pending step: it is
            // committed or decoded again like any other.
            self.execution_engine
                .store_pending_kv_state(&session.request, state)?;
            count_pinned_dispatches(session, &events);
            session.pending = Some(
                RuntimeModelExecutionStep::new(row.to_vec(), evidence)
                    .with_kv_commit(RuntimeKvCacheCommit::DecodeAppended { cache, tokens: 1 }),
            );
            session.phase = FirstNativeStepPhase::DecodePending;
        }
        Ok(())
    }

    /// Whose stores the steps of `session` fill.
    fn store_holder(&self, session: &FirstNativeStepSession) -> StoreHolder {
        let key = E2eRuntimeModelExecutionEngine::kv_state_key(&session.request);
        match self.execution_engine.kv_pool.current(&key) {
            Some(KvStoreSpec {
                pool_set: Some(set),
                ..
            }) => StoreHolder::Set(set),
            _ => StoreHolder::Request(key),
        }
    }

    /// Runs a pass: per node the first time a group of sessions shares one,
    /// then captured, then replayed. A Provider that captures nothing runs
    /// every pass per node.
    fn run_shared_pass(
        &mut self,
        pass: SharedPass<'_>,
        plan: &mut PreparedExecutionPlan,
        events: &mut Vec<PerNodeCausalEvent>,
    ) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
        let SharedPass {
            key,
            graphs,
            cache,
            inputs,
            stores,
            position,
        } = pass;
        let replay = self.step_replay.clone();
        replay.drop_on_revocation(self.runtime.kernel_registry().revocation_epoch());
        let executor = resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)?;
        // Measurement branch: every pass runs node by node.
        let nodes = std::env::var("MEASURED_PASS").as_deref() == Ok("nodes");
        let stage = if !nodes && replay.is_enabled() && executor.supports_step_capture() {
            replay.shared_pass_stage(&key)
        } else {
            RecordingStage::Declined
        };
        let namespace = key.namespace();
        let edges = [TOKENS_INPUT, ROW_POSITIONS_INPUT];
        let mut warms = stage != RecordingStage::Declined;
        let captures = match stage {
            RecordingStage::Replay(recorded) if position >= recorded.0.position => {
                let step = &recorded.0;
                let replayed =
                    replay_decode_step(&mut self.runtime, step, inputs.to_vec(), position, None)?;
                if let Some((output, _)) = replayed {
                    return Ok(output);
                }
                false
            }
            // The same stores, from an earlier position.
            RecordingStage::Replay(_) | RecordingStage::Capture => true,
            RecordingStage::Warm | RecordingStage::Declined => false,
        };
        if captures {
            let captured = self.execution_engine.capture_step(
                &mut self.runtime,
                StepToCapture {
                    cache,
                    graph: &graphs.graph,
                    memo: &graphs.memo,
                    inputs: edges
                        .iter()
                        .zip(&inputs)
                        .map(|(edge, tensor)| {
                            let resource = shared_pass_input(&namespace, edge);
                            (TensorEdgeId::new(*edge), resource, tensor.clone())
                        })
                        .collect(),
                    input_owner: MemoryAllocationOwner::Session(namespace.clone()),
                    resident: stores.clone(),
                    kv_history: None,
                    position,
                    resource_namespace: Some(&namespace),
                    advancing_attributes: &STEP_ADVANCING_ATTRIBUTES,
                },
                plan,
                &self.instance,
                events,
                None,
            );
            let captured = match captured {
                Ok(captured) => captured,
                Err(error) => {
                    // The next pass may be long in coming.
                    replay.forget_shared_pass(&key);
                    self.execution_engine
                        .release_ended_shared_passes(&mut self.runtime, &executor);
                    return Err(error);
                }
            };
            if let Some((recorded, output)) = captured {
                replay.record_shared_pass(key, recorded);
                return Ok(output);
            }
            replay.decline_shared_pass(key.clone());
            warms = false;
        }
        // Outside a namespace, the pass's own resources belong to the first
        // session's cache, and go with it.
        let output = execute_first_native_graph_with_resident_input(
            &mut self.runtime,
            &self.fixture,
            &self.instance,
            cache,
            &graphs.graph,
            plan,
            edges
                .map(TensorEdgeId::new)
                .into_iter()
                .zip(inputs)
                .collect(),
            stores,
            None,
            None,
            events,
            MaterializedEdges::Only(&["logits"]),
            Some(&graphs.memo),
            None,
            warms.then_some(namespace.as_str()),
            true,
            None,
        );
        if warms && output.is_ok() {
            replay.shared_pass_warmed(key);
        }
        // This pass failed, or its capture did, or its group may have taken
        // the place of an older one.
        if warms || captures || output.is_err() {
            self.execution_engine
                .release_ended_shared_passes(&mut self.runtime, &executor);
        }
        output
    }

    /// The store each input of `graph` names: row `i`'s are those of
    /// `states[i]`.
    fn row_stores(
        &self,
        graph: &ExecutionGraph,
        states: &[FirstNativeExecutionKvState],
    ) -> Result<BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>, InferenceApiError> {
        let executor = resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)?;
        let unavailable = |reason: String| InferenceApiError::KvCacheUnavailable { reason };
        let mut stores = BTreeMap::new();
        for (row, state) in states.iter().enumerate() {
            for (&layer, held) in &state.layer_kv {
                for (role, store) in [(KvRole::K, &held.k), (KvRole::V, &held.v)] {
                    let edge = store_edge(row, layer, role);
                    if !graph.edges.contains_key(&edge) {
                        return Err(unavailable(format!(
                            "layer {layer} keeps a history the graph does not read"
                        )));
                    }
                    let shape = executor.resident_shape(store).ok_or_else(|| {
                        unavailable(format!("KV store '{store}' has no resident shape"))
                    })?;
                    stores.insert(edge, (store.clone(), shape));
                }
            }
        }
        Ok(stores)
    }
}
