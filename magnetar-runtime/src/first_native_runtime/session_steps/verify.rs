//! Verification passes of a speculative step session, and their verify target.

use super::recorded_pass::{PassStores, RecordedPass};
use super::*;
use crate::first_native_runtime::engine::{RecordingStage, SharedPassKey, TOKENS_INPUT};
use crate::speculative_generation::MAX_SPECULATIVE_DRAFT_TOKENS;

/// Whether two extend graphs have identical position-independent semantics.
/// Graph identity deliberately differs: begin-graph records the requested
/// bounds in it, while execution receives the absolute position separately.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(in crate::first_native_runtime) fn extend_graph_nodes_and_edges_match(
    graph: &ExecutionGraph,
    adjacent: &ExecutionGraph,
) -> bool {
    graph.nodes == adjacent.nodes && graph.edges == adjacent.edges
}

/// Execution must return the committed layer set and exactly the rows this
/// pass appended in every layer. Never overwrite a divergent count or drop a
/// layer: later attention would otherwise trust a valid prefix the Provider
/// did not actually write.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(in crate::first_native_runtime) fn validate_extended_kv_rows(
    committed_layers: &LayerKvMap,
    layer_kv: &LayerKvMap,
    start: u64,
    length: u64,
) -> Result<(), InferenceApiError> {
    let expected =
        start
            .checked_add(length)
            .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                reason: "the verification KV row count overflows".into(),
            })?;
    if layer_kv.is_empty() {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: "verification pass produced no in-place KV rows".into(),
        });
    }
    if layer_kv.len() != committed_layers.len()
        || layer_kv
            .keys()
            .any(|key| !committed_layers.contains_key(key))
    {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: "verification pass changed the committed set of KV layers".into(),
        });
    }
    if let Some(layer) = layer_kv.values().find(|layer| layer.rows != Some(expected)) {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: format!(
                "verification pass at row {start} produced {:?} in-place KV rows in a layer, expected {expected}",
                layer.rows
            ),
        });
    }
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
    /// Old Components refuse verification before any KV-state access, so the
    /// caller receives the capability error rather than an unrelated KV error.
    fn require_extend_graph_support(&self) -> Result<(), InferenceApiError> {
        if self.graph_cache.supports_extend_graph() {
            Ok(())
        } else {
            Err(InferenceApiError::Unsupported {
                reason: "speculation is Unsupported for this Model Instance: its Component lacks build-extend-graph".into(),
            })
        }
    }

    /// The Component's extend graph for `length`, with every row's logits.
    /// A miss builds at `cached_token_count` and qualifies length-only reuse
    /// against an adjacent position. Old Components are Unsupported; an
    /// invocation or validation failure is never a silent fallback.
    pub(super) fn verify_graphs(
        &self,
        cached_token_count: u64,
        length: u64,
    ) -> Result<Arc<CachedExtendGraph>, InferenceApiError> {
        self.require_extend_graph_support()?;
        // A cache hit reuses a graph built at an earlier start, so the
        // context bound is checked for this pass on every call, not only
        // when the graph is built. Refusal happens before any cache change.
        self.check_extend_position_limit(cached_token_count, length)?;
        self.verify_graphs_with(cached_token_count, length, |position, rows| {
            self.component_extend_graph(position, rows)
        })
    }

    /// Refuses a verification pass whose rows would end past the model's
    /// position limit: the context length, or the geodesic hybrid limit when
    /// the architecture declares one.
    pub(super) fn check_extend_position_limit(
        &self,
        cached_token_count: u64,
        length: u64,
    ) -> Result<(), InferenceApiError> {
        let context_length = self.fixture.config.architecture.context_length;
        let architecture = architecture_config_from_first_native_model_config(&self.fixture.config);
        let limit = architecture
            .decoder_extensions
            .geodesic_hybrid
            .as_ref()
            .map_or(context_length, |hybrid| {
                hybrid.max_positions.min(context_length)
            });
        let end = cached_token_count.checked_add(length).ok_or_else(|| {
            InferenceApiError::GraphPlanningFailed {
                reason: "the verification position overflows".into(),
            }
        })?;
        if end > limit {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "verification at position {cached_token_count} with {length} rows ends at {end}, past the model's position limit {limit}"
                ),
            });
        }
        Ok(())
    }

    /// [`Self::verify_graphs`] with the graph source given: the cache hit,
    /// the adjacent-position qualification and the cache insert all run here,
    /// so a Component's graph can be substituted without a real Component.
    pub(super) fn verify_graphs_with(
        &self,
        cached_token_count: u64,
        length: u64,
        build: impl Fn(u64, u64) -> Result<ExecutionGraph, InferenceApiError>,
    ) -> Result<Arc<CachedExtendGraph>, InferenceApiError> {
        if let Some(graphs) = self.graph_cache.get_extend(length) {
            return Ok(graphs);
        }
        let graph = build(cached_token_count, length)?;
        // The cache is shared by every absolute position. Qualify that reuse
        // once per length and Component: adjacent positions must produce the
        // same operator nodes and tensor/KV edges (graph identity excepted).
        // A Component that bakes position into graph semantics fails closed
        // instead of silently generating wrong tokens at a later start.
        let adjacent_position = if cached_token_count > 0 {
            cached_token_count - 1
        } else {
            1
        };
        let adjacent = build(adjacent_position, length)?;
        if !extend_graph_nodes_and_edges_match(&graph, &adjacent) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "the Component's extend graph changes nodes or edges between cached positions {adjacent_position} and {cached_token_count} at length {length}; length-only reuse is unsafe"
                ),
            });
        }
        let graphs = Arc::new(self.graph_cache.prepare_extend(&self.runtime, graph));
        self.graph_cache.insert_extend(length, Arc::clone(&graphs));
        Ok(graphs)
    }

    /// Builds the extend graph through the same registered Component (or the
    /// digest-locked singleton) that produced this instance's other graphs.
    pub(super) fn component_extend_graph(
        &self,
        cached_token_count: u64,
        length: u64,
    ) -> Result<ExecutionGraph, InferenceApiError> {
        let result = match &self.component_digest {
            Some(digest) => {
                let architecture =
                    architecture_config_from_first_native_model_config(&self.fixture.config);
                let weight_shapes =
                    weight_shapes_for_artifact(&architecture, &self.fixture.manifest.tensors);
                build_first_native_extend_graph_from_named_component(
                    digest,
                    &FirstNativeExtendGraphRequest {
                        architecture: &architecture,
                        weight_shapes: &weight_shapes,
                        identity: &self.fixture.identity,
                        cached_token_count,
                        sequence_length: length,
                        max_positions: self.fixture.config.architecture.context_length,
                    },
                )
            }
            None => build_first_native_extend_graph_for_config(
                &self.fixture.config,
                &self.fixture.identity,
                cached_token_count,
                length,
            ),
        };
        result.map_err(|error| InferenceApiError::GraphPlanningFailed {
            reason: error.to_string(),
        })
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
    /// Runs one verification pass for `session`: its pending token followed by
    /// `drafts`, as one multi-row pass over the committed rows. Returns the
    /// logits of every row, row `i` being the choice after input `i`.
    ///
    /// Nothing is committed. The pass writes its rows in place beyond the
    /// committed count, and `step_commit_verified` adopts the accepted ones.
    /// Non-f32 KV stores are Unsupported.
    pub fn step_verify(
        &mut self,
        session: &mut FirstNativeStepSession,
        drafts: &[TokenId],
    ) -> Result<Vec<Vec<f32>>, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "verify")?;
        self.refuse_revoked(session)?;
        self.require_extend_graph_support()?;
        let pending =
            *session
                .committed
                .last()
                .ok_or_else(|| InferenceApiError::GenerationFailed {
                    reason: "a verification pass needs a pending token".into(),
                })?;
        let start = session.committed_rows();
        let committed = self
            .execution_engine
            .decode_kv_state(&mut self.runtime, &session.request)?;
        let mut tokens = Vec::with_capacity(drafts.len() + 1);
        tokens.push(pending);
        tokens.extend_from_slice(drafts);
        let (pending_state, rows, recurrent) = self.run_verify_pass(session, committed, &tokens)?;
        self.execution_engine
            .store_pending_kv_state(&session.request, pending_state)?;
        session.verify = Some(VerifyPass {
            start,
            drafts: drafts.to_vec(),
            recurrent,
        });
        session.phase = FirstNativeStepPhase::VerifyPending;
        Ok(rows)
    }

    /// Runs one pass over `tokens` (the pending token and drafts, one row
    /// each) at the committed rows of `committed`, writing its rows in place
    /// beyond them. Returns the pass's pending KV state, every row's logits
    /// and whether the graphs carry recurrent state. Nothing is committed and
    /// no session phase changes.
    pub(super) fn run_verify_pass(
        &mut self,
        session: &mut FirstNativeStepSession,
        committed: FirstNativeExecutionKvState,
        tokens: &[TokenId],
    ) -> Result<(FirstNativeExecutionKvState, Vec<Vec<f32>>, bool), InferenceApiError> {
        self.require_extend_graph_support()?;
        let length = tokens.len() as u64;
        let start = session.committed_rows();
        if committed.compatibility.quantization_mode.is_some() {
            return Err(InferenceApiError::Unsupported {
                reason: "verification over non-f32 KV stores is not implemented".into(),
            });
        }
        if committed.layer_kv.is_empty()
            || committed
                .layer_kv
                .values()
                .any(|layer| layer.rows != Some(start))
        {
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: format!(
                    "verification at row {start} does not match the committed in-place KV rows"
                ),
            });
        }
        // The committed rows bound what the pass may write: admission is
        // checked once for the most it can commit, its drafted rows.
        self.runtime
            .kv_cache_can_append(&committed.cache, length as u32)?;
        let capacity = committed_store_capacity(&self.runtime, &committed)?;
        let (rows, key) = self.verify_pass_rows(session, start, length, capacity)?;
        let graphs = self.verify_graphs(start, rows)?;
        // The model cache revalidates this plan's bindings and live guards on
        // every pass. The absolute position is supplied at execution below,
        // so equal-length passes share both graph and prepared plan safely.
        let mut plan = graphs
            .prepared_plan(
                &self.runtime,
                &self.instance,
                rows,
                &self.provider_binding,
                &session.plans.decode.pin_set,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?;
        let inputs = vec![(
            TOKENS_INPUT,
            HostTensor::new([rows], pad_prompt_ids(tokens, rows as usize))
                .map_err(runtime_generation_failed)?,
        )];
        let kv_stores = KvStoreSpec {
            capacity,
            pool_set: None,
            precisions: KvPrecisions::default(),
        };
        let mut events = Vec::new();
        let (_dispatch, mut bindings, mut layer_kv, provider) = self.run_recorded_pass(
            RecordedPass {
                key,
                graphs: &graphs,
                cache: &committed.cache,
                inputs,
                stores: PassStores::Session(&committed.layer_kv, kv_stores),
                position: start,
            },
            &mut plan,
            &mut events,
        )?;
        count_pinned_dispatches(session, &events);
        validate_extended_kv_rows(&committed.layer_kv, &layer_kv, start, rows)?;
        // The padding rows are nobody's.
        for layer in layer_kv.values_mut() {
            layer.rows = Some(start + length);
        }
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let logits_tensor = bindings
            .remove(&TensorEdgeId::new("logits"))
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "first-native graph produced no logits output".into(),
            })?;
        if vocab == 0 || logits_tensor.data.len() != vocab * rows as usize {
            return Err(InferenceApiError::GenerationFailed {
                reason: "verification pass did not produce one logits row per input".into(),
            });
        }
        let rows = logits_tensor
            .data
            .chunks_exact(vocab)
            .take(length as usize)
            .map(<[f32]>::to_vec)
            .collect();
        let mut pending_state = committed;
        pending_state.layer_kv = layer_kv;
        pending_state.provider = Some(provider);
        Ok((pending_state, rows, graphs.recurrent))
    }

    /// How many rows the pass over `length` tokens runs, and under which key
    /// it is recorded. A recording serves one number of rows: the pass takes
    /// the next of a few ([`RECORDED_DRAFTS`]) and repeats its last token in
    /// the rows it has no token for, which nothing reads. A pass that is not
    /// recorded runs its own rows.
    fn verify_pass_rows(
        &self,
        session: &FirstNativeStepSession,
        start: u64,
        length: u64,
        capacity: u64,
    ) -> Result<(u64, Option<SharedPassKey>), InferenceApiError> {
        let unrecorded = (length, None);
        let Some(rows) = recorded_verify_rows(length) else {
            return Ok(unrecorded);
        };
        if start.saturating_add(rows) > capacity
            || self.check_extend_position_limit(start, rows).is_err()
        {
            return Ok(unrecorded);
        }
        let graphs = self.verify_graphs(start, rows)?;
        // Its state is another tensor after each step.
        if graphs.recurrent {
            return Ok(unrecorded);
        }
        let key = SharedPassKey {
            graph: graphs.memo.fingerprint(&graphs.graph).clone(),
            pin_set: session.plans.decode.pin_set.id(),
            rows: vec![(self.store_holder(session), 0)],
        };
        Ok(match self.recorded_pass_stage(&key)? {
            RecordingStage::Declined => unrecorded,
            _ => (rows, Some(key)),
        })
    }

    /// Replays the verification pass over the pending token and the first
    /// `accepted` drafts, so its recurrent state is the state at the accepted
    /// frontier. The pass publishes only its final recurrent state, so a
    /// partial acceptance cannot adopt the state of its last row. The replay
    /// discards the pass's pending KV and recurrent state and runs the shorter
    /// pass over the committed state. On failure the session returns to
    /// Committed at its committed rows, whose state is the pre-pass state.
    pub(super) fn replay_verify_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        tokens: &[TokenId],
    ) -> Result<(), InferenceApiError> {
        self.require_extend_graph_support()?;
        let committed = self
            .execution_engine
            .decode_kv_state(&mut self.runtime, &session.request)?;
        // Discarding the pending state also releases the pass's pending
        // recurrent state, so the replay reads the committed state.
        let replayed = match self
            .execution_engine
            .discard_pending_kv_state(&mut self.runtime, &session.request)
        {
            Ok(()) => self.run_verify_pass(session, committed, tokens),
            Err(error) => Err(error),
        };
        match replayed {
            Ok((pending_state, _rows, _recurrent)) => self
                .execution_engine
                .store_pending_kv_state(&session.request, pending_state),
            Err(error) => {
                session.verify = None;
                session.phase = FirstNativeStepPhase::Committed;
                Err(error)
            }
        }
    }

    /// Commits the verification pass that ran: the pending token's row and the
    /// first `accepted` drafts' rows are adopted, and `next` (the target's
    /// correction) becomes the new pending token, whose row the next pass
    /// writes. Rejected rows are dropped, never adopted or counted.
    pub fn step_commit_verified(
        &mut self,
        session: &mut FirstNativeStepSession,
        accepted: usize,
        next: TokenId,
    ) -> Result<(), InferenceApiError> {
        require_phase(
            session,
            &[FirstNativeStepPhase::VerifyPending],
            "commit verified",
        )?;
        let pass = session
            .verify
            .as_ref()
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "commit has no verification pass".into(),
            })?;
        if accepted > pass.drafts.len() {
            return Err(InferenceApiError::GenerationFailed {
                reason: format!(
                    "{accepted} drafts accepted of {} drafted",
                    pass.drafts.len()
                ),
            });
        }
        let start = pass.start;
        let recurrent = pass.recurrent;
        let mut processed = pass.drafts.len() as u32 + 1;
        let mut new_tokens = pass.drafts[..accepted].to_vec();
        if recurrent && (accepted as u32 + 1) < processed {
            let mut replay = Vec::with_capacity(accepted + 1);
            replay.push(
                *session
                    .committed
                    .last()
                    .expect("a verify pass has a pending token"),
            );
            replay.extend_from_slice(&new_tokens);
            self.refuse_revoked(session)?;
            self.replay_verify_prefix(session, &replay)?;
            processed = accepted as u32 + 1;
        }
        new_tokens.push(next);
        self.execution_engine.commit_verified_rows(
            &mut self.runtime,
            &session.request,
            &session.committed,
            &new_tokens,
            start,
            accepted as u32 + 1,
            recurrent,
            processed,
        )?;
        session.committed.extend_from_slice(&new_tokens);
        session.verify = None;
        session.phase = FirstNativeStepPhase::Committed;
        Ok(())
    }
}

/// The numbers of drafts whose passes are recorded: those the draft length
/// moves among, up to the most a request may ask for.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
const RECORDED_DRAFTS: [usize; 4] = [1, 2, 4, MAX_SPECULATIVE_DRAFT_TOKENS];

/// The rows of the smallest recorded pass that holds `length` tokens, the
/// first of which is no draft. `None` for a lone token, which is a decode
/// step, and for more drafts than a request may ask for.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn recorded_verify_rows(length: u64) -> Option<u64> {
    (RECORDED_DRAFTS.into_iter())
        .map(|drafts| drafts as u64 + 1)
        .find(|rows| length > 1 && *rows >= length)
}

/// The rows of the smallest in-place store of `committed`: the one capacity
/// every verification pass checks its writes against.
pub(super) fn committed_store_capacity(
    runtime: &Runtime,
    committed: &FirstNativeExecutionKvState,
) -> Result<u64, InferenceApiError> {
    let binding = committed
        .provider
        .clone()
        .unwrap_or_else(|| default_host_provider_binding(runtime));
    let executor = resolve_kernel_execution_provider(runtime, &binding)?;
    committed
        .layer_kv
        .values()
        .map(|layer| {
            executor
                .resident_shape(&layer.k)
                .and_then(|shape| shape.first().copied())
                .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                    reason: format!("KV store '{}' has no resident shape", layer.k),
                })
        })
        .try_fold(u64::MAX, |smallest, rows| {
            rows.map(|rows| smallest.min(rows))
        })
}

impl FirstNativeStepSession {
    /// The rows committed so far: the prompt's, and each committed token's
    /// row but the last one's (the pending token has no row yet).
    pub fn committed_rows(&self) -> u64 {
        self.prompt_token_count() + self.committed.len().saturating_sub(1) as u64
    }
}

/// What one step-path request selects its tokens with: the session's request
/// under its selection parameters, and the one [`StepSelector`] that all the
/// request's tokens go through, so its random stream advances once per token.
pub(in crate::first_native_runtime) struct RequestSelector {
    request: GenerationRequest,
    selector: StepSelector,
}

impl RequestSelector {
    /// Built once per request, before its first token.
    pub(in crate::first_native_runtime) fn new(
        session: &FirstNativeStepSession,
        policy: SamplingPolicy,
    ) -> Result<Self, InferenceApiError> {
        let mut request = session.request.clone();
        request.parameters = session.selection.clone();
        let selector = StepSelector::new(&request, policy)?;
        Ok(Self { request, selector })
    }

    /// The next token of the request: `logits` is the row computed after the
    /// generated tokens `history`.
    pub(in crate::first_native_runtime) fn select(
        &mut self,
        history: &[TokenId],
        logits: Vec<f32>,
    ) -> Result<TokenId, InferenceApiError> {
        self.selector
            .select_row(&self.request, history, logits)
            .map(|selected| selected.token_id)
    }

    /// Runs the next decode step of `session` and selects its token, as the
    /// generation loop does: on the Device when the request allows it. The
    /// token then waits for its commit.
    pub(in crate::first_native_runtime) fn decode(
        &mut self,
        model: &mut ProductionLoadedModel,
        session: &mut FirstNativeStepSession,
    ) -> Result<TokenId, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "decode")?;
        let for_device = self.selector.for_device(&self.request, &session.committed);
        model.run_whole_step(session, for_device.as_ref())?;
        let (request, committed) = (&self.request, &session.committed);
        let (pending, selector) = (&mut session.pending, &mut self.selector);
        select_step(pending, request, committed, selector, for_device)
            .map(|selected| selected.token_id)
    }
}

/// The production model's verification target over one step session. The
/// speculative loop runs its prefill, verification and commits through the
/// Component's own passes, and selects with the request's [`RequestSelector`].
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct ProductionVerifyTarget<'a> {
    model: &'a mut ProductionLoadedModel,
    session: &'a mut FirstNativeStepSession,
    selector: &'a mut RequestSelector,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<'a> ProductionVerifyTarget<'a> {
    pub(in crate::first_native_runtime) fn new(
        model: &'a mut ProductionLoadedModel,
        session: &'a mut FirstNativeStepSession,
        selector: &'a mut RequestSelector,
    ) -> Self {
        Self {
            model,
            session,
            selector,
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl VerifyTarget for ProductionVerifyTarget<'_> {
    fn prefill(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        if self.session.request.input_token_ids.as_slice() != prompt {
            return Err("the prompt differs from the step session's prompt".into());
        }
        let logits = self
            .model
            .step_prefill(self.session)
            .map_err(|error| error.to_string())?;
        let token = self
            .selector
            .select(&self.session.committed, logits)
            .map_err(|error| error.to_string())?;
        self.model
            .step_commit(self.session, token)
            .map_err(|error| error.to_string())?;
        Ok(token)
    }

    fn verify(
        &mut self,
        committed_rows: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<TokenId>, String> {
        if committed_rows as u64 != self.session.committed_rows() {
            return Err(format!(
                "verification starts at row {committed_rows}, the session's committed rows are {}",
                self.session.committed_rows()
            ));
        }
        if tokens.first() != self.session.committed.last() {
            return Err("verification must start at the session's pending token".into());
        }
        if tokens.len() == 1 {
            // Nothing to verify: the pass would be a decode step without its
            // recording or its program, so the decode step runs instead.
            return self
                .selector
                .decode(self.model, self.session)
                .map(|token| vec![token])
                .map_err(|error| error.to_string());
        }
        let rows = self
            .model
            .step_verify(self.session, &tokens[1..])
            .map_err(|error| error.to_string())?;
        // Row `i` is the choice after input `i`: after the committed tokens
        // and the first `i` drafts. Nothing was committed by the pass. The
        // rows after a rejected draft are dropped without selecting from them.
        let mut history = self.session.committed.clone();
        let mut selections = Vec::with_capacity(rows.len());
        for (index, row) in rows.into_iter().enumerate() {
            let token = self
                .selector
                .select(&history, row)
                .map_err(|error| error.to_string())?;
            selections.push(token);
            if tokens.get(index + 1) != Some(&token) {
                break;
            }
            history.push(token);
        }
        Ok(selections)
    }

    fn commit_verified(&mut self, accepted: &[TokenId], next: TokenId) -> Result<(), String> {
        if accepted.is_empty() && self.session.phase == FirstNativeStepPhase::DecodePending {
            return self
                .model
                .step_commit(self.session, next)
                .map_err(|error| error.to_string());
        }
        self.model
            .step_commit_verified(self.session, accepted.len(), next)
            .map_err(|error| error.to_string())
    }
}
