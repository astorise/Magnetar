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
use super::prefill_chunks::prefill_continues_history;
use super::recurrent_state::{recurrent_bindings, recurrent_frontier_miss};
use super::reuse::sharing_key;
use super::*;
use crate::FinishReason;
use crate::generation::{GenerationParameters, StopConditions, loop_selected_token};
use crate::serving_loop::{
    CancelReason, ContinuousServingLoop, PrefillChunk, QosProfile, ServingError, ServingPolicy,
    ServingRequest, ServingSessionId, ServingStep, ServingStepExecutor, SessionMetrics,
    SessionOutcome, StepOutcome, drive_to_completion,
};
use crate::speculative_generation::VerifyTarget;

#[cfg(test)]
mod tests;

mod arrivals;
mod lifecycle;
mod offload;
mod pass_ahead;
mod prefill;
mod prefix;
mod recorded_pass;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod served_drafts;
mod serving;
mod state_transfer;
mod together;
pub use arrivals::{ProductionServing, ServedEvent, ServedUpdate};
pub use offload::{RestoreChoice, SessionOffloadError, SessionOffloadReceipt, SessionRestore};
pub use state_transfer::inspectable_rng;
mod verify;

pub(super) use self::verify::*;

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
    /// The caller's sharing scope. Only sessions begun under the same scope
    /// key may reuse each other's prefix rows; `None` never shares.
    scope: Option<String>,
    /// The parameters the session's tokens are selected under: the serving
    /// request's, so every selection is the generation loop's for that
    /// request (`GenerationParameters::greedy` until the caller sets them).
    selection: GenerationParameters,
    /// How many pinned dispatches each pinned Kernel served in this session's
    /// steps, under the pin sets of its plans. A plan keeps the pins it was
    /// prepared under, so a swap of the pins later leaves them as they were.
    pinned_dispatched: BTreeMap<KernelId, usize>,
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
    /// The longest a pass of this prompt may be, and what its stores leave
    /// room for.
    span_len: u64,
    /// The rows of the graph the prefill plan was prepared for.
    graph_length: u64,
    /// The in-place stores every span of this prompt writes.
    kv_stores: KvStoreSpec,
}

impl FirstNativeStepSession {
    /// The session's identity. A restored session's snapshot is held in the
    /// caller's `InferenceStateStore` under this id; release it with
    /// `store.release(session.session_id())` once the session has finished.
    pub fn session_id(&self) -> &InferenceSessionId {
        &self.session
    }

    pub fn phase(&self) -> FirstNativeStepPhase {
        self.phase
    }

    /// The pinned dispatches this session's steps have made so far, by
    /// Kernel. A step counts each dispatch of a Kernel its plan pins; a step
    /// replayed from a recording dispatches none, so counts none.
    pub fn pinned_kernel_dispatches(&self) -> &BTreeMap<KernelId, usize> {
        &self.pinned_dispatched
    }

    /// The tokens this session committed, in generation order.
    pub fn committed_tokens(&self) -> &[TokenId] {
        &self.committed
    }

    /// Sets the parameters this session's tokens are selected under: those of
    /// the request it serves.
    pub(crate) fn set_selection(&mut self, parameters: &GenerationParameters) {
        self.selection = parameters.clone();
        // The session's own request decides which adapter its committed K/V is
        // labelled with, so it must name the adapter set the tokens run under.
        self.request.parameters.adapter_set = parameters.adapter_set.clone();
    }

    /// The request the session commits its K/V under (tests read its adapter).
    #[cfg(test)]
    pub(crate) fn request_for_tests(&self) -> &GenerationRequest {
        &self.request
    }

    /// The request the session runs, with its prompt, budgets and stop
    /// conditions as the generation loop reads them.
    pub(crate) fn generation_request(&self) -> &GenerationRequest {
        &self.request
    }

    /// The token the generation loop selects for `logits` after the committed
    /// tokens under this session's parameters, drawn from the start of the
    /// stream. A request that selects several tokens uses `RequestSelector`.
    pub(crate) fn select_token(&self, logits: Vec<f32>) -> Result<TokenId, InferenceApiError> {
        loop_selected_token(&self.request, &self.selection, &self.committed, logits)
            .map_err(InferenceApiError::from)
    }

    /// Selects the token of the pending step with `selector`, once the step's
    /// evidence shows that a Provider ran it, as the generation loop does.
    /// `for_device` is what the step was executed with.
    fn select_pending(
        &mut self,
        selector: &mut StepSelector,
        for_device: Option<SamplingRequest>,
    ) -> Result<SelectedToken, InferenceApiError> {
        let (request, committed) = (&self.request, &self.committed);
        select_step(&mut self.pending, request, committed, selector, for_device)
    }

    /// For a session that runs no further step, closed or only lending its
    /// rows as a registered prefix: it holds no kernel any more.
    pub(super) fn release_pins(&mut self) {
        self.plans.prefill.pin_set = KernelPinSet::default();
        self.plans.decode.pin_set = KernelPinSet::default();
    }

    pub fn prompt_token_count(&self) -> u64 {
        self.request.input_token_ids.len() as u64
    }

    /// Fixes the longest pass of a span prefill before its first span. Spans
    /// may then be any length up to it; one is padded to the shortest length
    /// that requests share and that holds it.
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

/// Selects the token of the pending step `pending`, which ran after
/// `committed`, under the parameters of `request`.
fn select_step(
    pending: &mut Option<RuntimeModelExecutionStep>,
    request: &GenerationRequest,
    committed: &[TokenId],
    selector: &mut StepSelector,
    for_device: Option<SamplingRequest>,
) -> Result<SelectedToken, InferenceApiError> {
    let step = pending
        .as_mut()
        .ok_or_else(|| InferenceApiError::GenerationFailed {
            reason: "no step awaits its token".into(),
        })?;
    step.evidence.clone().validate()?;
    selector.select(request, committed, step, for_device)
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

/// Adds the pinned dispatches among `events` to the session's counts. Every
/// path that executes a graph for the session calls it: a step, a span of
/// the prompt, a verification pass.
pub(super) fn count_pinned_dispatches(
    session: &mut FirstNativeStepSession,
    events: &[PerNodeCausalEvent],
) {
    for kernel in events
        .iter()
        .filter_map(|event| event.pinned_kernel.as_ref())
    {
        match session.pinned_dispatched.get_mut(kernel) {
            Some(count) => *count += 1,
            None => {
                session.pinned_dispatched.insert(kernel.clone(), 1);
            }
        }
    }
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
