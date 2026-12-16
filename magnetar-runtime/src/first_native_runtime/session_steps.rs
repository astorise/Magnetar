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
use super::*;
use crate::serving_loop::{
    ContinuousServingLoop, PrefillChunk, ServingError, ServingPolicy, ServingRequest,
    ServingSessionId, ServingStep, ServingStepExecutor, StepOutcome, drive_to_completion,
};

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
        Ok(FirstNativeStepSession {
            session: prepared.session,
            request,
            plans: prepared.prepared_plans,
            phase: FirstNativeStepPhase::Open,
            committed: Vec::new(),
            staged: None,
            span_length: None,
            pending: None,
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
            ],
            "cancel",
        )?;
        session.pending = None;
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
        let graphs = match &self.component_digest {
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
        })?;
        let graphs = Arc::new(self.graph_cache.prepare(&self.runtime, graphs, length));
        self.graph_cache.insert(length, Arc::clone(&graphs));
        Ok(graphs)
    }

    /// Validates a prefix boundary, then reports Unsupported: the prefix's
    /// in-place rows cannot be bound without copying them into this session's
    /// stores, which is not built yet. Invalid boundaries are safe misses.
    pub fn step_prefill_from_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        prefix: &FirstNativeStepSession,
        boundary: usize,
    ) -> Result<FirstNativePrefixPrefill, InferenceApiError> {
        require_phase(
            session,
            &[FirstNativeStepPhase::Open],
            "prefill from prefix",
        )?;
        if let Some(reason) = prefix_miss_reason(session, prefix, boundary) {
            return Ok(FirstNativePrefixPrefill::Miss { reason });
        }
        Err(InferenceApiError::Unsupported {
            reason: "prefix reuse over in-place KV is not implemented".into(),
        })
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
    if prefix.request.session != session.request.session
        || prefix.request.model != session.request.model
        || prefix.request.tokenizer != session.request.tokenizer
    {
        return Some("prefix belongs to a different scope or model");
    }
    None
}

/// Runs the continuous serving loop's steps on a production model through the
/// step API: the loop plans each step (chunked prefill budgets, admission,
/// cancellation, deadlines), and this executor runs it. Each token is the
/// greedy choice of its step's logits, so a session's tokens equal the
/// generation loop's tokens for the same prompt.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub struct StepServingExecutor<'a> {
    model: &'a mut ProductionLoadedModel,
    span_length: u64,
    /// Sessions not yet begun, by prompt and generation budget.
    waiting: BTreeMap<ServingSessionId, (Vec<TokenId>, usize)>,
    active: BTreeMap<ServingSessionId, ServingStepSession>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
struct ServingStepSession {
    step: FirstNativeStepSession,
    max_new_tokens: usize,
    emitted: usize,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
impl<'a> StepServingExecutor<'a> {
    /// `span_length` is the pass length every chunked prefill runs; a serving
    /// policy's largest prefill chunk is the natural choice.
    pub fn new(
        model: &'a mut ProductionLoadedModel,
        span_length: u64,
        sessions: impl IntoIterator<Item = (ServingSessionId, Vec<TokenId>, usize)>,
    ) -> Self {
        Self {
            model,
            span_length,
            waiting: sessions
                .into_iter()
                .map(|(id, prompt, max_new)| (id, (prompt, max_new)))
                .collect(),
            active: BTreeMap::new(),
        }
    }

    /// Begins a waiting session, at its first chunk.
    fn begin(&mut self, id: ServingSessionId) -> Result<(), String> {
        let (prompt, max_new_tokens) = self
            .waiting
            .remove(&id)
            .ok_or_else(|| format!("session {id} has no prompt"))?;
        let mut step = self
            .model
            .begin_step_session(PromptInput::TokenIds(prompt), max_new_tokens)
            .map_err(|error| error.to_string())?;
        step.set_span_length(self.span_length)
            .map_err(|error| error.to_string())?;
        self.active.insert(
            id,
            ServingStepSession {
                step,
                max_new_tokens,
                emitted: 0,
            },
        );
        Ok(())
    }

    /// Commits the greedy token of `logits` for `id` and reports it.
    fn emit(&mut self, id: ServingSessionId, logits: &[f32]) -> StepOutcome {
        let Some(token) = greedy_token_from_logits(logits) else {
            return StepOutcome::Failed("step produced no logits".into());
        };
        let Some(session) = self.active.get_mut(&id) else {
            return StepOutcome::Failed(format!("session {id} is not open"));
        };
        if let Err(error) = self.model.step_commit(&mut session.step, token) {
            return StepOutcome::Failed(error.to_string());
        }
        session.emitted += 1;
        if session.emitted == session.max_new_tokens
            && let Err(error) = self.model.step_finish(&mut session.step)
        {
            return StepOutcome::Failed(error.to_string());
        }
        StepOutcome::Token(token)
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
    let mut loop_state = ContinuousServingLoop::new(policy)?;
    for (request, prompt) in sessions {
        if request.prompt_tokens != prompt.len() {
            return Err(ServingError::InvalidRequest {
                reason: "a request's prompt_tokens must equal its prompt length",
            });
        }
        loop_state.submit(*request)?;
    }
    let ids: Vec<ServingSessionId> = sessions.iter().map(|(request, _)| request.id).collect();
    let mut executor = StepServingExecutor::new(
        model,
        policy.max_prefill_chunk_tokens as u64,
        sessions
            .iter()
            .map(|(request, prompt)| (request.id, prompt.clone(), request.max_new_tokens)),
    );
    let served = drive_to_completion(&mut loop_state, &mut executor, &ids);
    executor.close();
    served
}
