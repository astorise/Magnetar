//! One decode step of several sessions in one pass
//! (`decode-sessions-in-one-pass`): each session is a row of the pass, at its
//! own position over its own KV stores.

use super::recorded_pass::{PassStores, RecordedPass};
use super::*;
use crate::AdapterSetId;
use crate::first_native_runtime::dispatch::AttentionGeometry;
use crate::first_native_runtime::engine::{
    ROW_POSITIONS_INPUT, SharedPassKey, StoreHolder, TOKENS_INPUT, step_evidence,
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

impl FirstNativeStepSession {
    /// Whether one pass may run the next step of both sessions: they await a
    /// decode, under the same pinned Kernels and the same adapters.
    pub(super) fn decodes_beside(&self, other: &Self) -> bool {
        self.phase == FirstNativeStepPhase::Committed
            && other.phase == FirstNativeStepPhase::Committed
            && self.plans.decode.pin_set.id() == other.plans.decode.pin_set.id()
            && self.adapters() == other.adapters()
    }

    pub(super) fn adapters(&self) -> Option<&AdapterSetId> {
        AdapterSetId::effective(self.request.parameters.adapter_set.as_ref())
    }
}

/// One row of a shared pass.
pub(super) struct PassRow<'a> {
    pub(super) session: &'a mut FirstNativeStepSession,
    /// What the session's token may be selected with where the logits are
    /// ([`StepSelector::for_device`]). `None` when it needs its logits.
    pub(super) selecting: Option<&'a SamplingRequest>,
}

/// Measurement branch: prints how long the part that ends here took.
fn part(name: &str, started: &mut std::time::Instant) {
    eprintln!("[span] part-{name} {}", started.elapsed().as_micros());
    *started = std::time::Instant::now();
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
    /// logits of its own row, or with the Device's selection from them. Their
    /// KV history must be kept in place.
    pub(super) fn step_decode_together(
        &mut self,
        mut pass: Vec<PassRow<'_>>,
    ) -> Result<(), NotShared> {
        let mut part_started = std::time::Instant::now();
        // A recording serves stores no larger than its own, row by row: the
        // largest first lets it serve the most groups, in whatever order they
        // come.
        pass.sort_by_cached_key(|row| self.store_order(row.session));
        let (mut sessions, selecting): (Vec<_>, Vec<_>) = (pass.into_iter())
            .map(|row| (row.session, row.selecting))
            .unzip();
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
        part("order", &mut part_started);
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
        part("states", &mut part_started);
        let graphs = self.shared_graph(sessions[0].committed_rows(), rows as u64)?;
        part("graph", &mut part_started);
        let resident_bindings = self.row_stores(&graphs.graph, &states)?;

        part("stores", &mut part_started);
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
        let inputs = vec![
            (
                TOKENS_INPUT,
                HostTensor::new([rows as u64], pad_prompt_ids(&pending_tokens, rows))
                    .map_err(runtime_generation_failed)?,
            ),
            (
                ROW_POSITIONS_INPUT,
                HostTensor::new([rows as u64], positions).map_err(runtime_generation_failed)?,
            ),
        ];
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        // One row that needs its logits brings those of all rows to the host.
        let selecting: Option<Vec<_>> = (selecting.into_iter())
            .map(|sampling| {
                let stats = self.step_replay.device_selection_stats_handle();
                crate::sampling::device_selection_plan_counted(sampling?, vocab, stats)
            })
            .collect();
        part("inputs", &mut part_started);
        let first_rows = sessions[0].committed_rows();
        let key = SharedPassKey {
            graph: graphs.memo.fingerprint(&graphs.graph).clone(),
            pin_set: sessions[0].plans.decode.pin_set.id(),
            adapters: sessions[0].adapters().cloned(),
            session: None,
        };
        part("key", &mut part_started);
        let mut events = Vec::new();
        self.runtime.phase_ledger_mut().begin_step(StepKind::Decode);
        // The stores are the sessions': the pass only fills their next row,
        // which counts once its token commits.
        let ran = self.run_recorded_pass(
            RecordedPass {
                key: Some(key),
                graphs: &graphs,
                pins: &sessions[0].plans.decode.pin_set,
                cache: &states[0].cache,
                inputs,
                stores: PassStores::Rows(resident_bindings),
                position: first_rows,
                selecting: selecting.unwrap_or_default(),
            },
            &mut events,
        );
        self.runtime.phase_ledger_mut().end_step();
        part("pass", &mut part_started);
        let ((dispatch, mut bindings, _, provider), selected) = ran?;
        // The Device settled the first rows, and the host reads the others.
        let read = rows - selected.len();
        let logits = if read == 0 {
            Vec::new()
        } else {
            (bindings.remove(&TensorEdgeId::new("logits")))
                .map(|logits| logits.data)
                .filter(|logits| vocab > 0 && logits.len() == vocab * rows)
                .ok_or_else(|| InferenceApiError::GenerationFailed {
                    reason: "the pass did not produce one logits row per session".into(),
                })?
        };
        self.step_replay.count_device_selection(|stats| {
            stats.decode_steps += rows as u64;
            stats.full_row_readbacks += read as u64;
            stats.logit_values_read += logits.len() as u64;
        });

        let mut selected = selected.into_iter();
        for (row, (session, mut state)) in sessions.iter_mut().zip(states).enumerate() {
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
            let device_selection = selected.next();
            let logits = match device_selection {
                Some(_) => Vec::new(),
                None => logits[row * vocab..][..vocab].to_vec(),
            };
            let mut step = RuntimeModelExecutionStep::new(logits, evidence)
                .with_kv_commit(RuntimeKvCacheCommit::DecodeAppended { cache, tokens: 1 });
            step.device_selection = device_selection;
            session.pending = Some(step);
            session.phase = FirstNativeStepPhase::DecodePending;
        }
        part("pending", &mut part_started);
        Ok(())
    }

    /// Whose stores the steps of `session` fill.
    pub(super) fn store_holder(&self, session: &FirstNativeStepSession) -> StoreHolder {
        let key = E2eRuntimeModelExecutionEngine::kv_state_key(&session.request);
        match self.execution_engine.kv_pool.current(&key) {
            Some(KvStoreSpec {
                pool_set: Some(set),
                ..
            }) => StoreHolder::Set(set),
            _ => StoreHolder::Request(key),
        }
    }

    /// Orders sessions by their stores, the largest first.
    pub(super) fn store_order(
        &self,
        session: &FirstNativeStepSession,
    ) -> (std::cmp::Reverse<u64>, StoreHolder) {
        let engine = &self.execution_engine;
        let key = E2eRuntimeModelExecutionEngine::kv_state_key(&session.request);
        let pooled = engine.kv_pool.current(&key).map(|stores| stores.capacity);
        let capacity = pooled.or_else(|| {
            let states = engine.kv_states.lock().ok()?;
            committed_store_capacity(&self.runtime, states.get(&key)?).ok()
        });
        // A session without stores is the pass's to refuse.
        let capacity = std::cmp::Reverse(capacity.unwrap_or_default());
        (capacity, self.store_holder(session))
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
