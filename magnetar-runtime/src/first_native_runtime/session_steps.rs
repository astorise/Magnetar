//! Per-session step API of the first-native engine.
//!
//! A step session is the generation loop taken apart. The caller begins a
//! session, runs a prefill, runs decode steps that return the last row's
//! logits, and commits the token it chose after each step. A prefill either
//! covers the whole prompt in one step, or runs in spans at absolute position
//! offsets over copy-based history (`step_prefill_span`). A span prefill can
//! also start at a validated prefix boundary, reading the prefix session's
//! sealed KV rows (`step_prefill_from_prefix`).
//!
//! Whole-prompt steps go through the same engine entry points the generation
//! loop uses (`execute_generation_step`, `commit_generation_step`), so they
//! write the same KV rows. Span steps run the history prefill graphs that
//! chunked prefill already uses, and their KV is promoted by the same commit.
//! Every call checks the session's phase first, so an out-of-order call fails
//! before any engine state changes. Cancelling or finishing releases what the
//! session holds.

use super::prefill_buckets::{LOGITS_ROW_INPUT, pad_prompt_ids};
use super::recurrent_state::{recurrent_bindings, recurrent_frontier_miss};
use super::reuse::sharing_key;
use super::*;
use crate::FinishReason;
use crate::generation::{
    GenerationParameters, StopConditions, loop_selected_token, stop_reason_for,
};
use crate::serving_loop::{
    ContinuousServingLoop, PrefillChunk, ServingError, ServingPolicy, ServingRequest,
    ServingSessionId, ServingStep, ServingStepExecutor, SessionOutcome, StepOutcome,
    drive_to_completion,
};
use crate::speculative_generation::VerifyTarget;

#[cfg(test)]
mod tests;

/// Source of unique request ids for step sessions. The generation loop's
/// request id is fixed, so two live step sessions need their own.
static STEP_SESSION_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Where a step session is in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstNativeStepPhase {
    /// Begun; no KV has been written.
    Open,
    /// Span prefill in progress: the prompt's first rows are staged and the
    /// rest of the prompt is still to come.
    Prefilling,
    /// A prefill step ran; its token commit is pending.
    PrefillPending,
    /// At least one token is committed, so a decode step may run.
    Committed,
    /// A decode step ran; its token commit is pending.
    DecodePending,
    /// A verification pass ran over the pending token and drafts; its
    /// accepted rows and correction are committed by `step_commit_verified`.
    VerifyPending,
    /// Finished or cancelled; no further step is accepted.
    Closed,
}

/// How a prefix-boundary prefill ended.
#[derive(Debug)]
pub enum FirstNativePrefixPrefill {
    /// The prompt's suffix ran over the prefix's KV; the logits are the last
    /// prompt row's, as for a whole-prompt prefill.
    Reused { logits: Vec<f32> },
    /// The prefix cannot be reused for this session. Nothing changed; the
    /// caller prefills the whole prompt instead.
    Miss { reason: &'static str },
}

/// One step session of a production model: its request, its prepared plans,
/// and the tokens committed so far. Its KV lives in the engine, keyed by the
/// request id, as it does for the generation loop.
pub struct FirstNativeStepSession {
    session: InferenceSessionId,
    request: GenerationRequest,
    plans: FirstNativePreparedPlans,
    phase: FirstNativeStepPhase,
    committed: Vec<TokenId>,
    /// The span prefill's state while the prompt is still arriving.
    staged: Option<StagedPrefill>,
    /// The pass length the span prefill uses, when the caller fixes it;
    /// otherwise the first span's length.
    span_length: Option<u64>,
    /// The step that ran and awaits its token commit.
    pending: Option<RuntimeModelExecutionStep>,
    /// The verification pass that ran and awaits its commit.
    verify: Option<VerifyPass>,
    /// Prepared prefill plans of the verification passes, by pass length:
    /// a plan is only ever run at the length it was prepared for.
    verify_plans: BTreeMap<u64, PreparedExecutionPlan>,
    /// The caller's sharing scope. Only sessions begun under the same scope
    /// key may reuse each other's prefix rows; `None` never shares.
    scope: Option<String>,
    /// The parameters the session's tokens are selected under: the serving
    /// request's, so every selection is the generation loop's for that
    /// request (`GenerationParameters::greedy` until the caller sets them).
    selection: GenerationParameters,
}

/// A verification pass between its run and its commit.
struct VerifyPass {
    /// The row the pass started at: the pending token's row.
    start: u64,
    /// The drafts the pass ran over, after the pending token.
    drafts: Vec<TokenId>,
    /// Whether the pass's graphs carry recurrent state: a partial commit then
    /// replays the pass to the accepted frontier first (`replay_verify_prefix`).
    recurrent: bool,
}

/// A span-prefilled session's state between spans. The staged KV itself is
/// the engine's pending state until the prompt completes.
struct StagedPrefill {
    /// Prompt rows staged so far, `0..rows`.
    rows: u64,
    /// The pass length: every span runs the graph of this many rows.
    span_len: u64,
    /// The in-place stores every span of this prompt writes.
    kv_stores: KvStoreSpec,
}

impl FirstNativeStepSession {
    pub fn phase(&self) -> FirstNativeStepPhase {
        self.phase
    }

    /// The tokens this session committed, in generation order.
    pub fn committed_tokens(&self) -> &[TokenId] {
        &self.committed
    }

    /// Sets the parameters this session's tokens are selected under: those of
    /// the request it serves.
    pub(crate) fn set_selection(&mut self, parameters: &GenerationParameters) {
        self.selection = parameters.clone();
    }

    /// Sets the stop conditions the session's tokens are checked against. The
    /// generation loop's own `stop_reason_for` reads them, so the serving path
    /// stops exactly where the loop stops. Set before the first step.
    pub(crate) fn set_stop_conditions(&mut self, stop: &StopConditions) {
        self.request.stop_conditions = stop.clone();
    }

    /// The request the session runs, with its prompt, budgets and stop
    /// conditions as the generation loop reads them.
    pub(crate) fn generation_request(&self) -> &GenerationRequest {
        &self.request
    }

    /// The token the generation loop selects for `logits` after the committed
    /// tokens: the loop's own selection under this session's parameters.
    pub(crate) fn select_token(&self, logits: Vec<f32>) -> Result<TokenId, InferenceApiError> {
        self.select_token_after(&[], logits)
    }

    /// The token the generation loop selects for `logits` after the committed
    /// tokens followed by `drafts`. Verification uses it for each row, so a
    /// row's choice is the loop's choice at that position.
    pub(crate) fn select_token_after(
        &self,
        drafts: &[TokenId],
        logits: Vec<f32>,
    ) -> Result<TokenId, InferenceApiError> {
        let history: Vec<TokenId> = self.committed.iter().chain(drafts).copied().collect();
        loop_selected_token(&self.request, &self.selection, &history, logits)
            .map_err(InferenceApiError::from)
    }

    pub fn prompt_token_count(&self) -> u64 {
        self.request.input_token_ids.len() as u64
    }

    /// Fixes the pass length of a span prefill before its first span. Spans
    /// may then be any length up to it; shorter ones are padded to it.
    pub fn set_span_length(&mut self, span_length: u64) -> Result<(), InferenceApiError> {
        require_phase(self, &[FirstNativeStepPhase::Open], "set span length")?;
        if span_length == 0 {
            return Err(InferenceApiError::GenerationFailed {
                reason: "a span length must be at least one row".into(),
            });
        }
        self.span_length = Some(span_length);
        Ok(())
    }
}

/// The host-side greedy choice over one logits row: the lowest index that
/// holds the maximum. `None` for an empty row.
pub fn greedy_token_from_logits(logits: &[f32]) -> Option<TokenId> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in logits.iter().enumerate() {
        match best {
            Some((_, current)) if value <= current => {}
            _ => best = Some((index, value)),
        }
    }
    best.map(|(index, _)| index as TokenId)
}

/// Keeps a step until its token commits; returns the step's logits.
fn park_step(
    session: &mut FirstNativeStepSession,
    step: RuntimeModelExecutionStep,
    next: FirstNativeStepPhase,
) -> Vec<f32> {
    let logits = step.logits.clone();
    session.pending = Some(step);
    session.phase = next;
    logits
}

fn require_phase(
    session: &FirstNativeStepSession,
    allowed: &[FirstNativeStepPhase],
    step: &str,
) -> Result<(), InferenceApiError> {
    if allowed.contains(&session.phase) {
        return Ok(());
    }
    Err(InferenceApiError::GenerationFailed {
        reason: format!(
            "step '{step}' is not allowed in session phase {:?}",
            session.phase
        ),
    })
}

/// The last row of a logits tensor, as the generation loop selects it.
fn last_logits_row(data: &[f32], vocab: usize) -> Result<Vec<f32>, InferenceApiError> {
    if vocab == 0 || data.len() < vocab {
        return Err(InferenceApiError::GenerationFailed {
            reason: "first-native graph produced no logits row".into(),
        });
    }
    Ok(data[data.len() - vocab..].to_vec())
}

impl ProductionLoadedModel {
    /// Begins a step session: validates and tokenizes the prompt, opens an
    /// inference session and prepares the plans its steps run against. No KV
    /// is written until the first prefill step.
    pub fn begin_step_session(
        &mut self,
        prompt: PromptInput,
        max_new_tokens: usize,
    ) -> Result<FirstNativeStepSession, InferenceApiError> {
        self.begin_step_session_in_scope(prompt, max_new_tokens, None)
    }

    /// [`Self::begin_step_session`] under a sharing scope: sessions begun with
    /// the same `scope` key may reuse each other's prefix rows
    /// (`step_prefill_from_prefix`); any other pairing is a safe miss.
    pub fn begin_step_session_in_scope(
        &mut self,
        prompt: PromptInput,
        max_new_tokens: usize,
        scope: Option<&str>,
    ) -> Result<FirstNativeStepSession, InferenceApiError> {
        let prepared = self.prepare_generation(
            ProductionGenerationRequest {
                prompt,
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(max_new_tokens),
                max_generation_millis: None,
            },
            None,
        )?;
        let sequence = STEP_SESSION_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut request = prepared.generation_request;
        request.request_id = GenerationRequestId::new(format!("step-session-{sequence}"))?;
        let selection = request.parameters.clone();
        Ok(FirstNativeStepSession {
            session: prepared.session,
            request,
            plans: prepared.prepared_plans,
            phase: FirstNativeStepPhase::Open,
            committed: Vec::new(),
            staged: None,
            span_length: None,
            pending: None,
            verify: None,
            verify_plans: BTreeMap::new(),
            scope: scope.map(str::to_owned),
            selection,
        })
    }

    /// Prefill step over the whole prompt. Returns the logits of the last
    /// prompt row; the caller picks a token and commits it.
    pub fn step_prefill(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<Vec<f32>, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Open], "prefill")?;
        let step = self.run_step(session, StepKind::Prefill, false)?;
        Ok(park_step(
            session,
            step,
            FirstNativeStepPhase::PrefillPending,
        ))
    }

    /// Decode step: feeds the last committed token and returns the logits of
    /// the next position. The step writes one KV row once its token commits.
    pub fn step_decode(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<Vec<f32>, InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "decode")?;
        let step = self.run_step(session, StepKind::Decode, true)?;
        Ok(park_step(
            session,
            step,
            FirstNativeStepPhase::DecodePending,
        ))
    }

    /// Commits `token` as the outcome of the pending prefill or decode step.
    /// A prefill commits the prompt's KV rows; a decode commits one row.
    pub fn step_commit(
        &mut self,
        session: &mut FirstNativeStepSession,
        token: TokenId,
    ) -> Result<(), InferenceApiError> {
        require_phase(
            session,
            &[
                FirstNativeStepPhase::PrefillPending,
                FirstNativeStepPhase::DecodePending,
            ],
            "commit",
        )?;
        let step = session
            .pending
            .take()
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "commit has no pending step".into(),
            })?;
        let engine = self.step_engine()?;
        if let Err(error) = engine.commit_generation_step(
            &mut self.runtime,
            &session.request,
            &session.committed,
            token,
            &step,
        ) {
            // The engine keeps the pending KV for a retry or for cleanup.
            session.pending = Some(step);
            return Err(error);
        }
        session.committed.push(token);
        session.phase = FirstNativeStepPhase::Committed;
        Ok(())
    }

    /// Finishes a session whose tokens are all committed, releasing its KV.
    pub fn step_finish(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        require_phase(session, &[FirstNativeStepPhase::Committed], "finish")?;
        self.close_step_session(session)
    }

    /// Cancels a session at any point before it is closed, discarding its
    /// pending step and releasing its staged, committed and pending KV.
    pub fn step_cancel(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        require_phase(
            session,
            &[
                FirstNativeStepPhase::Open,
                FirstNativeStepPhase::Prefilling,
                FirstNativeStepPhase::PrefillPending,
                FirstNativeStepPhase::Committed,
                FirstNativeStepPhase::DecodePending,
                FirstNativeStepPhase::VerifyPending,
            ],
            "cancel",
        )?;
        session.pending = None;
        session.verify = None;
        session.staged = None;
        self.close_step_session(session)
    }

    fn step_engine(&self) -> Result<SharedRuntimeModelExecutionEngine, InferenceApiError> {
        self.runtime
            .model_execution_engine()
            .cloned()
            .ok_or_else(|| InferenceApiError::ProviderUnavailable {
                reason: "no Runtime generation executor is registered".into(),
            })
    }

    /// Runs one prefill or decode step against the session's plan for it,
    /// bracketed in the phase ledger like the generation loop's steps.
    fn run_step(
        &mut self,
        session: &mut FirstNativeStepSession,
        kind: StepKind,
        decode: bool,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        let engine = self.step_engine()?;
        if decode {
            // As the generation loop does before each decode, let the engine
            // advance the decode plan to this step's history position.
            engine.prepare_decode_step(
                &mut self.runtime,
                &session.request,
                &session.committed,
                &mut session.plans.decode,
            )?;
        }
        self.runtime.phase_ledger_mut().begin_step(kind);
        let result = if decode {
            engine.execute_generation_step(
                &mut self.runtime,
                &session.request,
                &session.committed,
                Some(&mut session.plans.decode),
            )
        } else {
            engine.execute_generation_step(
                &mut self.runtime,
                &session.request,
                &[],
                Some(&mut session.plans.prefill),
            )
        };
        self.runtime.phase_ledger_mut().end_step();
        result
    }

    fn close_step_session(
        &mut self,
        session: &mut FirstNativeStepSession,
    ) -> Result<(), InferenceApiError> {
        let engine = self.step_engine()?;
        let released = engine.release_request_state(&mut self.runtime, &session.request);
        session.phase = FirstNativeStepPhase::Closed;
        session.committed.clear();
        let closed = close_inference_session(&mut self.runtime, &session.session);
        let forgotten = if closed.is_ok() {
            self.runtime
                .forget_closed_inference_session(&session.session)
                .map_err(InferenceApiError::from)
        } else {
            Ok(())
        };
        released.and(closed).and(forgotten)
    }
}

// Span prefill: the prompt runs in spans at absolute position offsets, each
// span one pass of the chunk-length graph over the rows before it. This is
// the in-place chunked prefill the generation loop already runs for long
// prompts (`execute_chunked_prefill`), so the committed KV is the KV a
// whole-prompt prefill commits, and decode reads it unchanged. Every span
// runs the first span's length; a shorter span is padded like a bucket.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ProductionLoadedModel {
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
                .take_pending_kv_state(&session.request)?
        };
        let graphs = self.prompt_graphs(span_len)?;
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

    /// Fixes the span length from the first span and allocates the stores
    /// every span of this prompt writes, sized for the prompt and its
    /// generation, as the chunked prefill sizes them.
    fn begin_span_prefill(
        &mut self,
        session: &mut FirstNativeStepSession,
        span_len: u64,
    ) -> Result<(), InferenceApiError> {
        if !self.graph_cache.supports_history_prefill() {
            return Err(InferenceApiError::Unsupported {
                reason: "span prefill needs a Component with the history-prefill contract".into(),
            });
        }
        let prompt = session.prompt_token_count();
        let graphs = self.prompt_graphs(span_len)?;
        // Only the prefill plan follows the pass length; the decode plan the
        // request was prepared with serves every decode step, as it does for
        // the generation loop.
        session.plans.prefill = graphs
            .prepared_plans(
                &self.runtime,
                &self.instance,
                span_len,
                &self.provider_binding,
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

    /// The prompt's prefill graphs at `length`, shared through the model's
    /// graph cache exactly as the whole-prompt path shares them.
    fn prompt_graphs(&mut self, length: u64) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        if let Some(graphs) = self.graph_cache.get(length) {
            return Ok(graphs);
        }
        let graphs = self.component_prefill_graphs(length)?;
        let graphs = Arc::new(self.graph_cache.prepare(&self.runtime, graphs, length));
        self.graph_cache.insert(length, Arc::clone(&graphs));
        Ok(graphs)
    }

    /// The prefill graphs at `length` as the Component builds them, before
    /// preparation.
    fn component_prefill_graphs(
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

    /// The prefill graphs at `length` with every row's logits, for a
    /// verification pass; cached apart from the prompt graphs.
    fn verify_graphs(&mut self, length: u64) -> Result<Arc<CachedGraphs>, InferenceApiError> {
        if let Some(graphs) = self.graph_cache.get_all_rows(length) {
            return Ok(graphs);
        }
        let graphs = self.component_prefill_graphs(length)?;
        let graphs = Arc::new(
            self.graph_cache
                .prepare_all_rows(&self.runtime, graphs, length),
        );
        self.graph_cache
            .insert_all_rows(length, Arc::clone(&graphs));
        Ok(graphs)
    }

    /// Prefills the prompt's suffix after `boundary` over a prefix session's
    /// committed KV rows (copy-on-bind, see the verify-speculative design).
    ///
    /// The prefix's first `boundary` rows are copied per layer and role into
    /// stores this session admits, so the suffix's in-place writes never touch
    /// rows the prefix session still owns. The suffix then runs as ordinary
    /// span prefill from `boundary`. Invalid boundaries, a prefix that is not
    /// a committed prefill of exactly the boundary, a different scope or model,
    /// and non-f32 stores are safe misses. So are recurrent graphs whose prefix
    /// has no committed state at the boundary, or whose spans do not divide the
    /// suffix (`recurrent_frontier_miss`). Otherwise the prefix's committed
    /// recurrent state is forked into the session. A miss changes nothing, and
    /// the caller prefills the whole prompt.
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
    fn bind_prefix_rows(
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
            .unwrap_or_else(|| ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME));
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
            super::recurrent_state::fork_recurrent_state(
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
}

/// Retires a cache created for a prefix binding that did not complete.
fn release_bound_cache(runtime: &mut Runtime, cache: &KvCacheId) {
    if runtime.kv_cache(cache).is_ok() {
        let _ = runtime.release_kv_cache(cache);
        let _ = runtime.kv_caches_mut().forget_released(cache);
    }
}

/// Copies the first `rows` rows of a two-dimensional f32 store into a new
/// store of `capacity` rows admitted to `owner`; rows past `rows` are zero.
fn copy_prefix_store(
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
    fn run_verify_pass(
        &mut self,
        session: &mut FirstNativeStepSession,
        committed: FirstNativeExecutionKvState,
        tokens: &[TokenId],
    ) -> Result<(FirstNativeExecutionKvState, Vec<Vec<f32>>, bool), InferenceApiError> {
        let length = tokens.len() as u64;
        let start = session.committed_rows();
        if committed.compatibility.quantization_mode.is_some() {
            return Err(InferenceApiError::Unsupported {
                reason: "verification over non-f32 KV stores is not implemented".into(),
            });
        }
        // The committed rows bound what the pass may write: admission is
        // checked once for the most it can commit, its drafted rows.
        self.runtime
            .kv_cache_can_append(&committed.cache, length as u32)?;
        let capacity = committed_store_capacity(&self.runtime, &committed)?;
        let graphs = self.verify_graphs(length)?;
        if let std::collections::btree_map::Entry::Vacant(entry) =
            session.verify_plans.entry(length)
        {
            let plan = graphs
                .prepared_plans(
                    &self.runtime,
                    &self.instance,
                    length,
                    &self.provider_binding,
                )
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?
                .prefill;
            entry.insert(plan);
        }
        let inputs = BTreeMap::from([(
            TensorEdgeId::new("input.token_ids"),
            HostTensor::new([length], pad_prompt_ids(tokens, length as usize))
                .map_err(runtime_generation_failed)?,
        )]);
        let history = Some(committed.layer_kv.clone());
        let kv_stores = KvStoreSpec {
            capacity,
            pool_set: None,
            precisions: KvPrecisions::default(),
        };
        let plan = session
            .verify_plans
            .get_mut(&length)
            .expect("the plan for this pass length was prepared above");
        let mut events = Vec::new();
        let (_dispatch, mut bindings, mut layer_kv, provider) =
            execute_first_native_graph_namespaced(
                &mut self.runtime,
                &self.fixture,
                &self.instance,
                &committed.cache,
                &graphs.prefill,
                plan,
                inputs,
                history.as_ref(),
                Some(start),
                &mut events,
                MaterializedEdges::Only(&["logits"]),
                Some(&graphs.prefill_memo),
                Some(kv_stores),
                None,
                true,
            )?;
        for layer in layer_kv.values_mut() {
            if layer.rows.is_some() {
                layer.rows = Some(start + length);
            }
        }
        if layer_kv.is_empty() || layer_kv.values().any(|layer| layer.rows.is_none()) {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: "verification pass produced no in-place KV rows".into(),
            });
        }
        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let logits_tensor = bindings
            .remove(&TensorEdgeId::new("logits"))
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "first-native graph produced no logits output".into(),
            })?;
        if vocab == 0 || logits_tensor.data.len() != vocab * length as usize {
            return Err(InferenceApiError::GenerationFailed {
                reason: "verification pass did not produce one logits row per input".into(),
            });
        }
        let rows = logits_tensor
            .data
            .chunks_exact(vocab)
            .map(<[f32]>::to_vec)
            .collect();
        let mut pending_state = committed;
        pending_state.layer_kv = layer_kv;
        pending_state.provider = Some(provider);
        Ok((pending_state, rows, graphs.recurrent))
    }

    /// Replays the verification pass over the pending token and the first
    /// `accepted` drafts, so its recurrent state is the state at the accepted
    /// frontier. The pass publishes only its final recurrent state, so a
    /// partial acceptance cannot adopt the state of its last row. The replay
    /// discards the pass's pending KV and recurrent state and runs the shorter
    /// pass over the committed state. On failure the session returns to
    /// Committed at its committed rows, whose state is the pre-pass state.
    fn replay_verify_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        tokens: &[TokenId],
    ) -> Result<(), InferenceApiError> {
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

/// The rows of the smallest in-place store of `committed`: the one capacity
/// every verification pass checks its writes against.
fn committed_store_capacity(
    runtime: &Runtime,
    committed: &FirstNativeExecutionKvState,
) -> Result<u64, InferenceApiError> {
    let binding = committed
        .provider
        .clone()
        .unwrap_or_else(|| ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME));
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

/// The production model's verification target over one step session. The
/// speculative loop runs its prefill, verification and commits through the
/// Component's own passes, with the greedy choice on each row's logits.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct ProductionVerifyTarget<'a> {
    model: &'a mut ProductionLoadedModel,
    session: &'a mut FirstNativeStepSession,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<'a> ProductionVerifyTarget<'a> {
    pub fn new(
        model: &'a mut ProductionLoadedModel,
        session: &'a mut FirstNativeStepSession,
    ) -> Self {
        Self { model, session }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl VerifyTarget for ProductionVerifyTarget<'_> {
    fn prefill_greedy(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        if self.session.request.input_token_ids.as_slice() != prompt {
            return Err("the prompt differs from the step session's prompt".into());
        }
        let logits = self
            .model
            .step_prefill(self.session)
            .map_err(|error| error.to_string())?;
        let token = self
            .session
            .select_token(logits)
            .map_err(|error| error.to_string())?;
        self.model
            .step_commit(self.session, token)
            .map_err(|error| error.to_string())?;
        Ok(token)
    }

    fn verify_greedy(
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
        let rows = self
            .model
            .step_verify(self.session, &tokens[1..])
            .map_err(|error| error.to_string())?;
        // Row `i` is the choice after input `i`: after the committed tokens
        // and the first `i` drafts. Nothing was committed by the pass.
        rows.into_iter()
            .enumerate()
            .map(|(index, row)| {
                self.session
                    .select_token_after(&tokens[1..index + 1], row)
                    .map_err(|error| error.to_string())
            })
            .collect()
    }

    fn commit_verified(&mut self, accepted: &[TokenId], next: TokenId) -> Result<(), String> {
        self.model
            .step_commit_verified(self.session, accepted.len(), next)
            .map_err(|error| error.to_string())
    }
}

/// Why `prefix` cannot serve `session` up to `boundary`, if it cannot.
fn prefix_miss_reason(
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

/// Runs the continuous serving loop's steps on a production model through the
/// step API: the loop plans each step (chunked prefill budgets, admission,
/// cancellation, deadlines), and this executor runs it. Each token is the
/// greedy choice of its step's logits, so a session's tokens equal the
/// generation loop's tokens for the same prompt.
/// One session served on a production model: its loop request, its prompt, and
/// the settings its tokens are selected and stopped under. Selection is the
/// generation loop's (`loop_selected_token` under `parameters`), and stopping
/// is the loop's `stop_reason_for` under `stop`, so the served tokens are the
/// tokens the loop returns for the same request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ServingSessionSpec {
    pub request: ServingRequest,
    pub prompt: Vec<TokenId>,
    pub parameters: GenerationParameters,
    pub stop: StopConditions,
}

/// What a served batch did with shared prefixes
/// (`reuse-compatible-prefixes-in-batches`). A hit bound a registered
/// prefix's rows; a miss was a safe miss, and the prefix rows were prefilled
/// instead. Only `prefill_rows_avoided` is saved work; lookups are not.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ServingPrefixReport {
    pub hits: u64,
    pub misses: u64,
    pub prefill_rows_avoided: u64,
}

/// A served batch: the tokens each session delivered, in order, and the
/// shared-prefix report.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Clone, Debug)]
pub struct ServedOnModel {
    pub tokens: BTreeMap<ServingSessionId, Vec<u32>>,
    /// How each session ended: completed its budget, stopped at EOS, or failed.
    pub outcomes: BTreeMap<ServingSessionId, SessionOutcome>,
    pub prefix: ServingPrefixReport,
}

/// A session not yet begun: its spec, its sharing key, and the boundary the
/// loop was credited with when it was submitted.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
struct WaitingSession {
    spec: ServingSessionSpec,
    key: Option<String>,
    boundary: Option<usize>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct StepServingExecutor<'a> {
    model: &'a mut ProductionLoadedModel,
    span_length: u64,
    /// Sessions not yet begun.
    waiting: BTreeMap<ServingSessionId, WaitingSession>,
    active: BTreeMap<ServingSessionId, ServingStepSession>,
    report: ServingPrefixReport,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
struct ServingStepSession {
    step: FirstNativeStepSession,
    max_new_tokens: usize,
    /// The tokens selected so far, the history the loop's stop check reads.
    generated: Vec<TokenId>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<'a> StepServingExecutor<'a> {
    /// `span_length` is the pass length every chunked prefill runs; a serving
    /// policy's largest prefill chunk is the natural choice. `boundary` is the
    /// prefix the loop was credited with for a session, if any.
    pub fn new(
        model: &'a mut ProductionLoadedModel,
        span_length: u64,
        sessions: impl IntoIterator<Item = (ServingSessionSpec, Option<usize>)>,
    ) -> Self {
        Self {
            model,
            span_length,
            waiting: sessions
                .into_iter()
                .map(|(spec, boundary)| {
                    let key = spec
                        .parameters
                        .prefix_scope
                        .as_deref()
                        .map(|scope| sharing_key(scope, None));
                    (
                        spec.request.id,
                        WaitingSession {
                            spec,
                            key,
                            boundary,
                        },
                    )
                })
                .collect(),
            active: BTreeMap::new(),
            report: ServingPrefixReport::default(),
        }
    }

    /// The shared-prefix report so far.
    pub fn prefix_report(&self) -> ServingPrefixReport {
        self.report.clone()
    }

    /// Prefills the first `boundary` prompt rows of `step` in spans, for a
    /// session whose prefix could not be bound: the same rows a whole-prompt
    /// chunked prefill commits, so the decode that follows is unchanged.
    fn prefill_prefix_rows(
        &mut self,
        step: &mut FirstNativeStepSession,
        boundary: usize,
    ) -> Result<(), String> {
        let mut done = 0u64;
        while done < boundary as u64 {
            let rows = self.span_length.min(boundary as u64 - done);
            match self
                .model
                .step_prefill_span(step, rows)
                .map_err(|error| error.to_string())?
            {
                None => done += rows,
                Some(_) => {
                    return Err("the prefix rows completed the prompt before its suffix".into());
                }
            }
        }
        Ok(())
    }

    /// Begins a waiting session, at its first chunk. A session credited with a
    /// registered prefix binds that prefix's rows here, when the loop admits
    /// it; a safe miss prefills them instead, so the credit never changes the
    /// session's rows.
    fn begin(&mut self, id: ServingSessionId) -> Result<(), String> {
        let waiting = self
            .waiting
            .remove(&id)
            .ok_or_else(|| format!("session {id} has no prompt"))?;
        let spec = &waiting.spec;
        let max_new_tokens = spec.request.max_new_tokens;
        let mut step = self
            .model
            .begin_step_session_in_scope(
                PromptInput::TokenIds(spec.prompt.clone()),
                max_new_tokens,
                waiting.key.as_deref(),
            )
            .map_err(|error| error.to_string())?;
        let configured = (|| -> Result<(), String> {
            step.set_span_length(self.span_length)
                .map_err(|error| error.to_string())?;
            step.set_selection(&spec.parameters);
            step.set_stop_conditions(&spec.stop);
            if let (Some(key), Some(boundary)) = (waiting.key.as_deref(), waiting.boundary) {
                let bound = self
                    .model
                    .bind_serving_prefix(&mut step, &spec.prompt, key, boundary)
                    .map_err(|error| error.to_string())?;
                if bound {
                    self.report.hits += 1;
                    self.report.prefill_rows_avoided += boundary as u64;
                } else {
                    self.report.misses += 1;
                    self.prefill_prefix_rows(&mut step, boundary)?;
                }
            }
            Ok(())
        })();
        if let Err(reason) = configured {
            let _ = self.model.step_cancel(&mut step);
            return Err(reason);
        }
        self.active.insert(
            id,
            ServingStepSession {
                step,
                max_new_tokens,
                generated: Vec::new(),
            },
        );
        Ok(())
    }

    /// Commits the greedy token of `logits` for `id` and reports it.
    fn emit(&mut self, id: ServingSessionId, logits: &[f32]) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} is not open"));
        };
        let token = match session.step.select_token(logits.to_vec()) {
            Ok(token) => token,
            Err(error) => return StepOutcome::Failed(error.to_string()),
        };
        session.generated.push(token);
        // The loop's own stop check, over the history including this token.
        let reason = stop_reason_for(session.step.generation_request(), &session.generated);
        match reason {
            // The loop delivers its EOS token and then stops, whatever the
            // output policy (its tokens include EOS). The session's KV is
            // released now: nothing more runs for it.
            Some(FinishReason::EosToken) => {
                if let Some(mut ended) = self.active.remove(&id) {
                    let _ = self.model.step_cancel(&mut ended.step);
                }
                StepOutcome::StopAfter(token)
            }
            None | Some(FinishReason::MaxNewTokens | FinishReason::MaxTotalTokens) => {
                if let Err(error) = self.model.step_commit(&mut session.step, token) {
                    return StepOutcome::Failed(error.to_string());
                }
                if reason.is_some()
                    && let Err(error) = self.model.step_finish(&mut session.step)
                {
                    return StepOutcome::Failed(error.to_string());
                }
                StepOutcome::Token(token)
            }
            // Validation refuses stop tokens, stop sequences and cancellation
            // for serving, so the loop cannot stop here for another reason.
            Some(other) => {
                StepOutcome::Failed(format!("the serving path does not stop on {other:?}"))
            }
        }
    }

    fn prefill(&mut self, chunk: &PrefillChunk) -> Option<StepOutcome> {
        if !self.active.contains_key(&chunk.session)
            && let Err(reason) = self.begin(chunk.session)
        {
            return Some(StepOutcome::Failed(reason));
        }
        let session = self.active.get_mut(&chunk.session)?;
        match self
            .model
            .step_prefill_span(&mut session.step, chunk.len as u64)
        {
            Ok(None) if chunk.completes_prefill => Some(StepOutcome::Failed(
                "the prefill chunk did not complete the prompt".into(),
            )),
            Ok(None) => None,
            Ok(Some(logits)) if chunk.completes_prefill => Some(self.emit(chunk.session, &logits)),
            Ok(Some(_)) => Some(StepOutcome::Failed(
                "the prefill completed before its planned last chunk".into(),
            )),
            Err(error) => Some(StepOutcome::Failed(error.to_string())),
        }
    }

    fn decode(&mut self, id: ServingSessionId) -> StepOutcome {
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} has no open step session"));
        };
        match self.model.step_decode(&mut session.step) {
            Ok(logits) => self.emit(id, &logits),
            Err(error) => StepOutcome::Failed(error.to_string()),
        }
    }

    /// Cancels every session the loop did not finish, releasing its KV.
    pub fn close(&mut self) {
        for session in self.active.values_mut() {
            let _ = self.model.step_cancel(&mut session.step);
        }
        self.active.clear();
        self.waiting.clear();
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl ServingStepExecutor for StepServingExecutor<'_> {
    fn execute(&mut self, step: &ServingStep) -> BTreeMap<ServingSessionId, StepOutcome> {
        let mut outcomes = BTreeMap::new();
        for chunk in &step.prefill {
            if let Some(outcome) = self.prefill(chunk) {
                outcomes.insert(chunk.session, outcome);
            }
        }
        for id in &step.decode {
            outcomes.insert(*id, self.decode(*id));
        }
        outcomes
    }
}

/// Serves `sessions` (each request with its prompt token ids) through the
/// continuous serving loop on `model`. Returns the tokens each session
/// delivered, in order.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[(ServingRequest, Vec<TokenId>)],
) -> Result<BTreeMap<ServingSessionId, Vec<u32>>, ServingError> {
    let specs: Vec<ServingSessionSpec> = sessions
        .iter()
        .map(|(request, prompt)| ServingSessionSpec {
            request: *request,
            prompt: prompt.clone(),
            parameters: GenerationParameters::greedy(),
            stop: StopConditions::default(),
        })
        .collect();
    serve_on_production_model_with(model, policy, &specs).map(|served| served.tokens)
}

/// Refuses a session setting the serving path does not carry. Every refusal
/// names the setting, so no session runs with tokens the loop would not
/// produce for its request.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn validate_serving_spec(spec: &ServingSessionSpec) -> Result<(), ServingError> {
    let refuse = |reason: &'static str| Err(ServingError::InvalidRequest { reason });
    if spec.request.prompt_tokens != spec.prompt.len() {
        return refuse("a request's prompt_tokens must equal its prompt length");
    }
    if spec.parameters.validate().is_err() {
        return refuse("a session's generation parameters are invalid");
    }
    if !(spec.parameters.greedy || !spec.parameters.sampling_enabled) {
        return refuse("serving selects greedily only");
    }
    if spec.parameters.speculation.enabled {
        return refuse("serving does not run speculative decoding");
    }
    if spec.parameters.adapter_set.is_some() {
        return refuse("serving sessions do not carry an adapter set");
    }
    if spec.parameters.kv_precisions.is_some() {
        return refuse("serving sessions do not carry a request-level KV precision");
    }
    if !spec.parameters.logits_processors.is_empty() {
        return refuse("serving sessions do not run logits processors");
    }
    if !spec.stop.stop_token_ids.is_empty()
        || !spec.stop.stop_token_patterns.is_empty()
        || !spec.stop.stop_text_sequences.is_empty()
        || !spec.stop.prepared_stop_sequences.is_empty()
    {
        return refuse("serving honors the EOS stop condition only");
    }
    Ok(())
}

/// Serves `sessions` through the continuous serving loop on `model`, each
/// under its own generation parameters and stop conditions. Shared prefixes
/// are used where a session's scope has a registered prefix of its prompt:
/// the loop is credited with the prefix, and the executor binds its rows when
/// the loop admits the session.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn serve_on_production_model_with(
    model: &mut ProductionLoadedModel,
    policy: ServingPolicy,
    sessions: &[ServingSessionSpec],
) -> Result<ServedOnModel, ServingError> {
    let mut loop_state = ContinuousServingLoop::new(policy)?;
    let mut credited = Vec::with_capacity(sessions.len());
    for spec in sessions {
        validate_serving_spec(spec)?;
        // Only the request's own scope is looked up: adapters are refused above.
        let boundary = spec
            .parameters
            .prefix_scope
            .as_deref()
            .map(|scope| sharing_key(scope, None))
            .and_then(|key| model.serving_prefix_boundary(&key, &spec.prompt));
        match boundary {
            Some(boundary) => loop_state.submit_with_prefilled_prefix(spec.request, boundary)?,
            None => loop_state.submit(spec.request)?,
        }
        credited.push((spec.clone(), boundary));
    }
    let ids: Vec<ServingSessionId> = sessions.iter().map(|spec| spec.request.id).collect();
    let mut executor =
        StepServingExecutor::new(model, policy.max_prefill_chunk_tokens as u64, credited);
    let served = drive_to_completion(&mut loop_state, &mut executor, &ids);
    let prefix = executor.prefix_report();
    executor.close();
    let outcomes: BTreeMap<ServingSessionId, SessionOutcome> = ids
        .iter()
        .filter_map(|id| {
            loop_state
                .outcome(*id)
                .map(|outcome| (*id, outcome.clone()))
        })
        .collect();
    served.map(|tokens| ServedOnModel {
        tokens,
        outcomes,
        prefix,
    })
}
