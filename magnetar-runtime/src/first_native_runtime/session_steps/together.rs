//! One decode step of several sessions in one pass
//! (`decode-sessions-in-one-pass`): each session is a row of the pass, at its
//! own position over its own KV stores.

use super::pass_ahead::PassAhead;
use super::recorded_pass::{PassStores, RanPass, RecordedPass, ReplayedRows};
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
    /// What the session selects its token with. `None` leaves it the logits of
    /// its row.
    pub(super) selector: Option<&'a mut StepSelector>,
}

/// What a shared pass left, beside each session's pending step.
#[derive(Default)]
pub(super) struct SharedPass {
    /// The token of each row that selects one, in the order the rows were given.
    pub(super) tokens: Vec<Option<Result<SelectedToken, InferenceApiError>>>,
    /// The pass that follows it, when the Device was given it already.
    pub(super) next: Option<PassAhead>,
    /// Whether the Device was given this one before its turn.
    pub(super) begun: bool,
}

/// Which pass the Device has, and whether it may be given another.
#[derive(Default)]
pub(super) struct Ahead {
    /// The pass it was given last.
    pub(super) running: Option<PassAhead>,
    /// Whether the next step is one more pass of the same sessions, as far as
    /// the caller knows: it then begins as soon as their tokens are known.
    pub(super) goes_on: bool,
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

    /// Whether the Device may begin a pass while the host deals with the one
    /// before it. A session alone then gains from such a pass too.
    pub(super) fn begins_passes_early(&self) -> bool {
        self.launches_ahead
            && resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)
                .is_ok_and(|executor| executor.replays_in_background())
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
    /// step then awaits its token, as after [`Self::step_decode`]: the one
    /// selected here, or one from the logits of its own row. Their KV history
    /// must be kept in place.
    pub(super) fn step_decode_together(
        &mut self,
        pass: Vec<PassRow<'_>>,
        ahead: Ahead,
    ) -> Result<SharedPass, NotShared> {
        // A recording serves stores no larger than its own, row by row: the
        // largest first lets it serve the most groups, in whatever order they
        // come.
        let mut pass: Vec<_> = pass.into_iter().enumerate().collect();
        pass.sort_by_cached_key(|(_, row)| self.store_order(row.session));
        let (order, pass): (Vec<_>, Vec<_>) = pass.into_iter().unzip();
        let (mut sessions, mut selectors): (Vec<_>, Vec<_>) = (pass.into_iter())
            .map(|row| (row.session, row.selector))
            .unzip();
        let unsupported = |reason: &str| NotShared::Unsupported(reason.into());
        // What stops one session is its own step's to report.
        let refused = |error: InferenceApiError| NotShared::Unsupported(error.to_string());
        let rows = sessions.len();
        let Some((first, others)) = sessions.split_first() else {
            return Err(unsupported("no session"));
        };
        let most = self.sessions_per_pass().map_err(NotShared::Unsupported)?;
        if rows > most {
            return Err(NotShared::Unsupported(format!(
                "a pass takes {most} sessions at most, not {rows}"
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
        let positions: Vec<u64> = (sessions.iter())
            .map(|session| session.committed_rows())
            .collect();
        let inputs = pass_inputs(&pending_tokens, &positions)?;
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let samplings: Vec<Option<SamplingRequest>> = (sessions.iter().zip(&mut selectors))
            .map(|(session, selector)| {
                (selector.as_mut()?).for_device(&session.request, &session.committed)
            })
            .collect();
        // One row that needs its logits brings those of all rows to the host.
        let selecting: Option<Vec<_>> = (samplings.iter())
            .map(|sampling| {
                let stats = self.step_replay.device_selection_stats_handle();
                crate::sampling::device_selection_plan_counted(sampling.as_ref()?, vocab, stats)
            })
            .collect();
        let first_rows = positions[0];
        let key = SharedPassKey {
            graph: graphs.memo.fingerprint(&graphs.graph).clone(),
            pin_set: sessions[0].plans.decode.pin_set.id(),
            adapters: sessions[0].adapters().cloned(),
            session: None,
        };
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
                ahead: ahead.running,
            },
            &mut events,
        );
        self.runtime.phase_ledger_mut().end_step();
        let RanPass {
            begun,
            output: (dispatch, mut bindings, _, provider),
            selected,
            replayed,
        } = ran?;
        // The Device settled the first rows. The host selects the others, from
        // logits that come to it for all rows at once.
        let read = if selected.len() == rows { 0 } else { rows };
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

        // A token is selected only from what a Provider computed. Both checks
        // were made above and by the pass itself.
        RuntimeGenerationExecutionEvidence::from_dispatch_result(&dispatch, true, true)
            .validate()?;
        let mut selected = selected.into_iter();
        let mut steps: Vec<(Vec<f32>, Option<DeviceSelection>)> = (0..rows)
            .map(|row| match selected.next() {
                Some(settled) => (Vec::new(), Some(settled)),
                None => (logits[row * vocab..][..vocab].to_vec(), None),
            })
            .collect();
        let mut tokens: Vec<Option<Result<SelectedToken, InferenceApiError>>> = (sessions.iter())
            .zip(&mut selectors)
            .zip(steps.iter_mut().zip(samplings))
            .map(|((session, selector), ((logits, settled), sampling))| {
                let (request, committed) = (&session.request, &session.committed);
                (selector.as_mut())
                    .map(|it| it.decide(request, committed, logits, settled.as_ref(), sampling))
            })
            .collect();
        let goes_on = |token: &Option<Result<SelectedToken, _>>| {
            let token = token.as_ref()?.as_ref().ok()?;
            token.finish_reason.is_none().then_some(token.token_id)
        };
        let next = (ahead.goes_on)
            .then(|| tokens.iter().map(goes_on).collect())
            .flatten()
            .and_then(|tokens: Vec<TokenId>| self.begin_next(replayed?, &tokens, &positions));

        for (row, (session, mut state)) in sessions.iter_mut().zip(states).enumerate() {
            let held = positions[row];
            for layer in state.layer_kv.values_mut() {
                layer.rows = Some(held + 1);
            }
            state.provider = Some(provider.clone());
            let evidence = step_evidence(
                &dispatch,
                [true, true],
                &session.request,
                session.committed.len(),
                1,
                held as usize,
                &state.cache,
            )
            .with_context(format!("sessions_in_pass={rows}"));
            let cache = state.cache.clone();
            if let Err(error) =
                (self.execution_engine).store_pending_kv_state(&session.request, state)
            {
                // Its selector may have drawn: it cannot run this step again.
                tokens[row] = Some(Err(error));
                continue;
            }
            count_pinned_dispatches(session, &events);
            let (logits, device_selection) = std::mem::take(&mut steps[row]);
            let mut step = RuntimeModelExecutionStep::new(logits, evidence)
                .with_kv_commit(RuntimeKvCacheCommit::DecodeAppended { cache, tokens: 1 });
            step.device_selection = device_selection;
            session.pending = Some(step);
            session.phase = FirstNativeStepPhase::DecodePending;
        }
        let mut given: Vec<_> = order.into_iter().zip(tokens).collect();
        given.sort_by_key(|(at, _)| *at);
        Ok(SharedPass {
            tokens: given.into_iter().map(|(_, token)| token).collect(),
            next,
            begun,
        })
    }

    /// Gives the Device the pass that follows one of sessions at `positions`,
    /// each with its next token of `tokens`: the same recording over the same
    /// stores, one row further. The sessions have not committed yet, and what
    /// they cannot commit is found out when the pass comes. `None` leaves the
    /// pass to its turn, on a Provider that would run it here and now or that
    /// refuses it.
    fn begin_next(
        &self,
        replayed: ReplayedRows,
        tokens: &[TokenId],
        positions: &[u64],
    ) -> Option<PassAhead> {
        let recorded = &replayed.recorded.0;
        if !self.begins_passes_early() {
            return None;
        }
        let next: Vec<u64> = positions.iter().map(|position| position + 1).collect();
        let inputs = pass_inputs(tokens, &next).ok()?;
        let inputs = inputs.into_iter().map(|(_, tensor)| tensor).collect();
        PassAhead::begin(recorded, inputs, replayed.stores)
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

/// What a pass writes into its graph's inputs: each row's token, and where it
/// goes in the row's history.
fn pass_inputs(
    tokens: &[TokenId],
    positions: &[u64],
) -> Result<Vec<(&'static str, HostTensor)>, InferenceApiError> {
    let rows = tokens.len();
    let positions = positions.iter().map(|&position| position as f32).collect();
    let tensor = |values| HostTensor::new([rows as u64], values).map_err(runtime_generation_failed);
    Ok(vec![
        (TOKENS_INPUT, tensor(pad_prompt_ids(tokens, rows))?),
        (ROW_POSITIONS_INPUT, tensor(positions)?),
    ])
}
