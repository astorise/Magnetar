//! Prefix reuse and speculative decoding on the production generation path
//! (`reuse-compatible-prefixes-in-batches`, `verify-speculative-and-mtp-generation`).
//!
//! A request whose parameters enable a prefix sharing scope or speculation runs
//! through the per-session step API (`session_steps`) instead of the plain
//! generation loop. The step path implements plain greedy selection only. Its
//! tokens equal the loop's tokens for the same request: the step API and
//! speculative verification are exact under greedy selection, and their
//! identity is covered by `session_steps/tests.rs` and `reuse/tests.rs`.
//!
//! Prefix reuse is explicit. A caller registers a prefix (`register_prefix`),
//! which keeps a committed step session over those tokens alive. Each
//! registration records the versioned compatibility fingerprint of its tokens
//! (`PrefixCacheFingerprint::from_compatibility`: model, tokenizer, template,
//! position, attention, KV precision, adapter set and sharing scope). A later
//! request reuses it only when its prompt starts with those tokens and the
//! fingerprint, taken under the request's own compatibility, is equal. Any other
//! pairing is a safe miss and prefills the whole prompt. Speculation verifies
//! n-gram drafts with the target's own greedy choices, so it never changes the
//! tokens.

use super::session_steps::{
    FirstNativePrefixPrefill, FirstNativeStepPhase, FirstNativeStepSession, ProductionVerifyTarget,
};
use super::text_deltas::TextDeltas;
use super::*;
use crate::speculation_control::{SpeculationControlError, SpeculationController};
use crate::speculative_generation::{
    DraftSourceKind, NgramDraftSource, SPECULATION_DISABLE_ENV, SpeculationError,
    SpeculationSettings, SpeculationStats, SpeculativeSession, VerifyTarget,
};
use crate::{
    AdapterSetId, FinishReason, GenerationDiagnostic, GenerationDiagnosticKind,
    PrefixCacheFingerprint,
};
use std::ops::ControlFlow;

#[cfg(test)]
mod model_scope_tests;
#[cfg(test)]
mod speculation_controller_tests;
#[cfg(test)]
mod tests;

/// Most prefixes a model keeps registered at once. The least recently used
/// registration is cancelled to make room.
pub const MAX_REGISTERED_PREFIXES: usize = 8;

/// A registered prefix: its sharing key, the scope it was registered under,
/// its v2 compatibility fingerprint (`prefix_cache`), its tokens and the
/// committed step session holding its KV rows.
struct RegisteredPrefix {
    key: String,
    scope: String,
    fingerprint: PrefixCacheFingerprint,
    tokens: Vec<TokenId>,
    session: FirstNativeStepSession,
}

/// The model's registered prefixes, least recently used first, and the reuse
/// counters. A hit is a lookup whose suffix prefill really ran over a
/// registered prefix's rows; a miss is any other lookup.
#[derive(Default)]
pub(crate) struct PrefixStore {
    entries: Vec<RegisteredPrefix>,
    hits: u64,
    misses: u64,
    false_matches: u64,
    /// The Model Instance whose identity scopes this model's prefix keys, when
    /// the caller opted in (`set_model_bound_prefix_cache`). `None`, the
    /// default, keeps the unscoped keys that predate model scopes.
    model_bound_instance: Option<ModelInstanceId>,
}

/// The sharing scope and adapter set a step-path request may reuse a
/// registered prefix under.
#[derive(Clone, Copy)]
pub(crate) struct PrefixSharing<'a> {
    pub(crate) scope: &'a str,
    pub(crate) adapter_set: Option<&'a AdapterSetId>,
}

/// The sharing key of a scope under an adapter set. The adapter identity is
/// part of the key, so a prefix computed under one set is never shared with
/// another, even within one scope. The scope is length-prefixed so that no two
/// (scope, adapter) pairs produce the same key.
pub(crate) fn sharing_key(scope: &str, adapter_set: Option<&AdapterSetId>) -> String {
    let empty = AdapterSetId::empty();
    let adapter = adapter_set.unwrap_or(&empty);
    format!("{}:{scope}|{}", scope.len(), adapter.as_str())
}

/// Why the step path cannot serve `parameters` exactly, if it cannot. Each
/// reason names a setting the step path does not implement; the request is
/// refused rather than run with different tokens.
fn step_path_refusal(parameters: &GenerationParameters) -> Option<&'static str> {
    if !(parameters.greedy || !parameters.sampling_enabled) {
        return Some("prefix reuse and speculation require greedy selection");
    }
    if !parameters.logits_processors.is_empty()
        || !parameters.banned_token_ids.is_empty()
        || parameters.allowed_token_ids.is_some()
        || parameters.repetition_penalty.is_some()
        || parameters.frequency_penalty.is_some()
        || parameters.presence_penalty.is_some()
    {
        return Some(
            "the step path implements plain greedy selection only; logits processors, \
             token filters and penalties are not supported with prefix reuse or speculation",
        );
    }
    if parameters.kv_precisions.is_some() {
        return Some(
            "a request-level KV precision is not carried by step sessions; \
             use the model's KV precision with prefix reuse or speculation",
        );
    }
    None
}

/// Stop conditions the step path does not evaluate. The EOS policy is
/// honored; anything else is refused.
fn stop_condition_refusal(stop: &StopConditions) -> Option<&'static str> {
    if !stop.stop_token_ids.is_empty()
        || !stop.stop_token_patterns.is_empty()
        || !stop.stop_text_sequences.is_empty()
        || !stop.prepared_stop_sequences.is_empty()
    {
        return Some("stop sequences are not supported with prefix reuse or speculation");
    }
    None
}

/// The outcome of one step-path generation.
pub(super) struct StepGeneration {
    pub(super) tokens: Vec<TokenId>,
    pub(super) finish_reason: FinishReason,
    pub(super) speculation: Option<SpeculationStats>,
    /// Why requested speculation ran target-only, when the instance cannot
    /// support it. Ordinary generation and its tokens are unaffected.
    pub(super) speculation_unsupported: Option<GenerationDiagnostic>,
}

/// Proposes up to `k` draft tokens that may continue `history`.
pub(super) type DraftProposer<'a> = dyn FnMut(&[TokenId], usize) -> Vec<TokenId> + 'a;

/// The target of a speculative session whose prompt was already prefilled by
/// the step path (possibly over a reused prefix). Its prefill hands back the
/// first token that prefill chose; verification and commits are the production
/// target's own.
struct PrefilledTarget<'a> {
    inner: ProductionVerifyTarget<'a>,
    prompt: Vec<TokenId>,
    first: TokenId,
}

impl VerifyTarget for PrefilledTarget<'_> {
    fn prefill_greedy(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        if prompt != self.prompt.as_slice() {
            return Err("the speculative prefill differs from the step session's prompt".into());
        }
        Ok(self.first)
    }

    fn verify_greedy(
        &mut self,
        committed_rows: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<TokenId>, String> {
        self.inner.verify_greedy(committed_rows, tokens)
    }

    fn commit_verified(&mut self, accepted: &[TokenId], next: TokenId) -> Result<(), String> {
        self.inner.commit_verified(accepted, next)
    }
}

fn speculation_failed(error: SpeculationError) -> InferenceApiError {
    InferenceApiError::GenerationFailed {
        reason: error.to_string(),
    }
}

fn control_failed(error: SpeculationControlError) -> InferenceApiError {
    InferenceApiError::GenerationFailed {
        reason: error.to_string(),
    }
}

/// The speculation settings a request runs with: the requested ones, with the
/// process-wide kill switch (`MAGNETAR_DISABLE_SPECULATION`, passed in as
/// `disable_env`) applied. A disabled result takes the target-only path.
fn speculation_for_request(
    requested: &SpeculationSettings,
    disable_env: Option<&str>,
) -> SpeculationSettings {
    requested.clone().with_disable_override(disable_env)
}

/// The EOS stop of a step-path run: the ids that stop it (none when EOS is
/// ignored) and the output policy for the token that stops it.
#[derive(Clone, Copy)]
pub(super) struct EosStop<'a> {
    pub(super) ids: &'a [TokenId],
    pub(super) output: EosOutputPolicy,
}

/// Hands `token` to the consumer and records it in `delivered`, the tokens the
/// run returns. Returns the finish reason when delivery ends the run, checked
/// in the generation loop's order: the consumer breaks, then the budget is
/// spent, then `token` is a stop token. An EOS token that ends the run is
/// withheld under `EosOutputPolicy::Exclude`: it is neither delivered nor
/// streamed, and the run still finishes on it. The step committed it to the KV
/// before delivery.
fn deliver_token(
    token: TokenId,
    delivered: &mut Vec<TokenId>,
    max_new_tokens: usize,
    eos: EosStop<'_>,
    on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
) -> Option<FinishReason> {
    // The budget is checked before EOS: a token that spends the budget ends
    // the run as `MaxNewTokens`, so it is not withheld.
    let eos_stop = eos.ids.contains(&token) && delivered.len() + 1 < max_new_tokens;
    if eos
        .output
        .withholds(eos_stop.then_some(FinishReason::EosToken))
    {
        return Some(FinishReason::EosToken);
    }
    delivered.push(token);
    if on_token(token).is_break() {
        return Some(FinishReason::Cancelled);
    }
    if delivered.len() >= max_new_tokens {
        return Some(FinishReason::MaxNewTokens);
    }
    if eos_stop {
        return Some(FinishReason::EosToken);
    }
    None
}

impl ProductionLoadedModel {
    /// Registers `tokens` as a shareable prefix under `scope` and `adapter_set`
    /// (`reuse-compatible-prefixes-in-batches`). The prefix is prefilled and its
    /// first token committed, and its KV rows stay owned by the model until the
    /// registration is evicted, cleared or the model unloads. Requests reuse it
    /// through `GenerationParameters::prefix_scope` with the same scope and
    /// adapter set.
    pub fn register_prefix(
        &mut self,
        scope: &str,
        adapter_set: Option<&AdapterSetId>,
        tokens: &[TokenId],
    ) -> Result<(), InferenceApiError> {
        if scope.is_empty() || scope.len() > MAX_PREFIX_SCOPE_BYTES {
            return Err(InferenceApiError::GenerationFailed {
                reason: format!(
                    "prefix scope must be between 1 and {MAX_PREFIX_SCOPE_BYTES} bytes"
                ),
            });
        }
        let key = sharing_key(scope, adapter_set);
        let mut session = self.begin_step_session_under(
            PromptInput::TokenIds(tokens.to_vec()),
            1,
            Some(key.as_str()),
            adapter_set,
        )?;
        // The v2 fingerprint is taken under the session's own compatibility, so
        // a lookup matches only a registration built under the same one.
        let fingerprint = match self.prefix_fingerprint(&session, tokens, scope, adapter_set) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                let _ = self.step_cancel(&mut session);
                return Err(InferenceApiError::GenerationFailed {
                    reason: format!("prefix fingerprint: {error}"),
                });
            }
        };
        // Prefilled and its first token committed: the shape a prefix must
        // have to serve a boundary (`prefix_miss_reason`).
        let prefilled = self.step_prefill(&mut session).and_then(|logits| {
            let token = session.select_token(logits)?;
            self.step_commit(&mut session, token)
        });
        if let Err(error) = prefilled {
            let _ = self.step_cancel(&mut session);
            return Err(error);
        }
        // Replacing an identical registration; then keep the store bounded.
        if let Some(index) = self.prefix_store.entries.iter().position(|entry| {
            entry.key == key && entry.fingerprint == fingerprint && entry.tokens == tokens
        }) {
            let mut replaced = self.prefix_store.entries.remove(index);
            self.step_cancel(&mut replaced.session)?;
        }
        while self.prefix_store.entries.len() >= MAX_REGISTERED_PREFIXES {
            let mut evicted = self.prefix_store.entries.remove(0);
            self.step_cancel(&mut evicted.session)?;
        }
        session.release_pins();
        // Its rows are computed: no step of it needs the adapter's weights.
        self.release_adapter(session.session_id());
        self.prefix_store.entries.push(RegisteredPrefix {
            key,
            scope: scope.to_owned(),
            fingerprint,
            tokens: tokens.to_vec(),
            session,
        });
        self.release_unused_kernels();
        Ok(())
    }

    /// Opts this model's prefix keys into model-bound scoping. With `Some`, a
    /// prefix is reused only under the same Model Instance identity, so two
    /// instances never share prefix rows even for identical tokens, adapter
    /// set and dtype. The scope is the instance's serving identity: its
    /// generation is part of it when warmup tracking is on, so a reload or
    /// invalidation makes older prefixes miss. An instance that is not serving
    /// yields an empty scope, which fails closed. `None` (the default) restores
    /// the unscoped keys. Registrations made under another setting never match,
    /// so changing the setting is a safe miss.
    /// The same opt-in is shared with the execution engine, which scopes the
    /// KV compatibility of this model's sessions the same way.
    pub fn set_model_bound_prefix_cache(&mut self, instance: Option<ModelInstanceId>) {
        // A poisoned lock still takes the new opt-in, so the engine never keeps
        // a stale scope.
        let mut bound = self
            .execution_engine
            .model_bound_instance
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        bound.clone_from(&instance);
        drop(bound);
        self.prefix_store.model_bound_instance = instance;
    }

    /// The Model Instance the prefix keys are bound to, when opted in.
    pub(crate) fn model_bound_prefix_instance(&self) -> Option<&ModelInstanceId> {
        self.prefix_store.model_bound_instance.as_ref()
    }

    /// Cancels every registered prefix, releasing its KV rows.
    pub fn clear_registered_prefixes(&mut self) -> Result<(), InferenceApiError> {
        let entries = std::mem::take(&mut self.prefix_store.entries);
        for mut entry in entries {
            self.step_cancel(&mut entry.session)?;
        }
        Ok(())
    }

    /// Cancels the prefixes registered under `adapter_set`.
    pub(super) fn clear_registered_prefixes_under(
        &mut self,
        adapter_set: &AdapterSetId,
    ) -> Result<(), InferenceApiError> {
        let (cleared, kept) = std::mem::take(&mut self.prefix_store.entries)
            .into_iter()
            .partition(|entry| {
                let parameters = &entry.session.generation_request().parameters;
                parameters.adapter_set.as_ref() == Some(adapter_set)
            });
        self.prefix_store.entries = kept;
        for mut entry in cleared as Vec<RegisteredPrefix> {
            self.step_cancel(&mut entry.session)?;
        }
        Ok(())
    }

    /// How many prefixes are registered.
    pub fn registered_prefix_count(&self) -> usize {
        self.prefix_store.entries.len()
    }

    /// Lookups that reused a registered prefix's KV rows.
    pub fn prefix_reuse_hits(&self) -> u64 {
        self.prefix_store.hits
    }

    /// Lookups that prefilled the whole prompt (no match, or a safe miss).
    pub fn prefix_reuse_misses(&self) -> u64 {
        self.prefix_store.misses
    }

    /// Lookups that prefilled the whole prompt although a registration under
    /// the same scope holds the prompt's prefix tokens: the fingerprint refused
    /// it, because its adapter set or another compatibility field differs. A
    /// subset of [`Self::prefix_reuse_misses`].
    pub fn prefix_reuse_false_matches(&self) -> u64 {
        self.prefix_store.false_matches
    }

    /// The boundary of the longest registered prefix of `prompt` under `key`,
    /// when one is a strict prefix of it. A pure lookup: no KV is touched and no
    /// counter moves. Serving admission reads it to credit the loop before the
    /// session is bound (`bind_serving_prefix`).
    pub(crate) fn serving_prefix_boundary(&self, key: &str, prompt: &[TokenId]) -> Option<usize> {
        self.prefix_store
            .entries
            .iter()
            .filter(|entry| {
                entry.key == key
                    && entry.tokens.len() < prompt.len()
                    && prompt.starts_with(&entry.tokens)
            })
            .map(|entry| entry.tokens.len())
            .max()
    }

    /// Binds the registered prefix of `prompt` under `key` that ends at
    /// `boundary` into `session`, for serving admission. `Ok(true)` is a hit:
    /// the prefix's rows are bound and the session's staged row count is at
    /// `boundary`. `Ok(false)` is a safe miss, counted, and nothing changed.
    pub(crate) fn bind_serving_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        prompt: &[TokenId],
        key: &str,
        boundary: usize,
    ) -> Result<bool, InferenceApiError> {
        // Serving admission refuses adapter sets, so the lookup is for the base model.
        let Some(index) = self.reusable_prefix_index(session, prompt, key, None, Some(boundary))
        else {
            self.prefix_store.misses += 1;
            return Ok(false);
        };
        // Taken out for the call, as `reuse_registered_prefix` does, and
        // reinserted at the most recent end whatever the outcome.
        let entry = self.prefix_store.entries.remove(index);
        let outcome = self.bind_shared_prefix(session, &entry.session, boundary);
        self.prefix_store.entries.push(entry);
        match outcome? {
            None => {
                self.prefix_store.hits += 1;
                Ok(true)
            }
            Some(_) => {
                self.prefix_store.misses += 1;
                Ok(false)
            }
        }
    }

    /// Whether the whole-prompt prefill graphs of a `prompt_len` prompt carry
    /// recurrent state. The whole-prompt prefill caches them under the
    /// bucketed graph length (`prefill_graph_length`), so that is the key read.
    /// Called after the prefill ran, when the entry is present.
    fn prompt_graphs_recurrent(&self, prompt_len: usize) -> bool {
        let graph_length = self.graph_cache.prefill_graph_length(prompt_len as u64);
        self.graph_cache
            .get(graph_length)
            .is_some_and(|graphs| graphs.recurrent)
    }

    /// Whether the model's KV stores are quantized, as resolved by the last
    /// prefill.
    fn kv_stores_quantized(&self) -> bool {
        self.kv_precision_resolution()
            .is_some_and(|resolution| kv_quantization_mode(resolution.resolved).is_some())
    }

    /// Whether the registration `entry` may serve `prompt` under `session` for a
    /// request with `adapter_set`: its tokens are a strict prefix of the prompt,
    /// and the v2 fingerprint of those tokens under the session's compatibility
    /// and the request's own adapter set equals the fingerprint recorded at
    /// registration. The fingerprint is recomputed from the request, not taken
    /// from the entry, so a registration under another adapter set is refused.
    /// Fails closed: a fingerprint that cannot be built matches nothing.
    fn registered_prefix_serves(
        &self,
        session: &FirstNativeStepSession,
        entry: &RegisteredPrefix,
        prompt: &[TokenId],
        adapter_set: Option<&AdapterSetId>,
    ) -> bool {
        entry.tokens.len() < prompt.len()
            && prompt.starts_with(&entry.tokens)
            && self
                .prefix_fingerprint(session, &entry.tokens, &entry.scope, adapter_set)
                .is_ok_and(|fingerprint| fingerprint == entry.fingerprint)
    }

    /// The index of the longest registered prefix that `session` may reuse for
    /// `prompt` under `key` and the request's `adapter_set`. With `exact_len`,
    /// only a prefix of exactly that length qualifies.
    fn reusable_prefix_index(
        &self,
        session: &FirstNativeStepSession,
        prompt: &[TokenId],
        key: &str,
        adapter_set: Option<&AdapterSetId>,
        exact_len: Option<usize>,
    ) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (index, entry) in self.prefix_store.entries.iter().enumerate() {
            if entry.key != key || exact_len.is_some_and(|len| len != entry.tokens.len()) {
                continue;
            }
            if best.is_some_and(|best| {
                self.prefix_store.entries[best].tokens.len() >= entry.tokens.len()
            }) {
                continue;
            }
            if self.registered_prefix_serves(session, entry, prompt, adapter_set) {
                best = Some(index);
            }
        }
        best
    }

    /// Whether a registration under `scope` holds a prefix of `prompt`. Asked
    /// only when no registration serves the lookup, such a registration is a
    /// false match: its tokens agree, but its adapter set or another
    /// compatibility field differs from the request's.
    fn refused_same_scope_prefix(&self, scope: &str, prompt: &[TokenId]) -> bool {
        self.prefix_store.entries.iter().any(|entry| {
            entry.scope == scope
                && entry.tokens.len() < prompt.len()
                && prompt.starts_with(&entry.tokens)
        })
    }

    /// Reuses the longest registered prefix of `prompt` under `sharing`, when
    /// one applies. Returns the suffix prefill's logits on a hit, `None`
    /// otherwise.
    fn reuse_registered_prefix(
        &mut self,
        session: &mut FirstNativeStepSession,
        prompt: &[TokenId],
        sharing: Option<PrefixSharing<'_>>,
    ) -> Result<Option<Vec<f32>>, InferenceApiError> {
        let Some(sharing) = sharing else {
            return Ok(None);
        };
        let key = sharing_key(sharing.scope, sharing.adapter_set);
        let Some(index) =
            self.reusable_prefix_index(session, prompt, &key, sharing.adapter_set, None)
        else {
            self.prefix_store.misses += 1;
            if self.refused_same_scope_prefix(sharing.scope, prompt) {
                self.prefix_store.false_matches += 1;
            }
            return Ok(None);
        };
        // Taken out for the call, since the step API borrows the prefix
        // session and the model mutably at once. Reinserted at the most recent
        // end whatever the outcome.
        let entry = self.prefix_store.entries.remove(index);
        let boundary = entry.tokens.len();
        let outcome = self.step_prefill_from_prefix(session, &entry.session, boundary);
        self.prefix_store.entries.push(entry);
        match outcome? {
            FirstNativePrefixPrefill::Reused { logits } => {
                self.prefix_store.hits += 1;
                Ok(Some(logits))
            }
            FirstNativePrefixPrefill::Miss { .. } => {
                self.prefix_store.misses += 1;
                Ok(None)
            }
        }
    }

    /// Generates through one step session under `parameters`: prefix reuse
    /// when `sharing` names a scope and adapter set with a matching
    /// registration, then either speculative verification or plain decode.
    /// Each token is the generation loop's selection for the request. `on_token`
    /// sees each token as it is emitted; breaking stops the run as a
    /// cancellation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_tokens_by_steps(
        &mut self,
        prompt: &[TokenId],
        parameters: &GenerationParameters,
        max_new_tokens: usize,
        sharing: Option<PrefixSharing<'_>>,
        speculation: &SpeculationSettings,
        eos: EosStop<'_>,
        propose: &mut DraftProposer<'_>,
        should_cancel: &mut dyn FnMut(usize) -> bool,
        on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
    ) -> Result<StepGeneration, InferenceApiError> {
        // The loop checks cancellation before its first step, so an expired
        // deadline ends the run before any model work and delivers nothing.
        if should_cancel(0) {
            return Ok(StepGeneration {
                tokens: Vec::new(),
                finish_reason: FinishReason::Cancelled,
                speculation: None,
                speculation_unsupported: None,
            });
        }
        let key = sharing.map(|sharing| sharing_key(sharing.scope, sharing.adapter_set));
        let mut session = self.begin_step_session_under(
            PromptInput::TokenIds(prompt.to_vec()),
            max_new_tokens,
            key.as_deref(),
            parameters.adapter_set.as_ref(),
        )?;
        session.set_selection(parameters);
        let outcome = self.run_session_steps(
            &mut session,
            prompt,
            max_new_tokens,
            speculation,
            eos,
            propose,
            should_cancel,
            on_token,
            sharing,
        );
        match outcome {
            Ok(generation) => {
                if session.phase() == FirstNativeStepPhase::Committed {
                    self.step_finish(&mut session)?;
                } else {
                    self.step_cancel(&mut session)?;
                }
                Ok(generation)
            }
            Err(error) => {
                let _ = self.step_cancel(&mut session);
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_session_steps(
        &mut self,
        session: &mut FirstNativeStepSession,
        prompt: &[TokenId],
        max_new_tokens: usize,
        speculation: &SpeculationSettings,
        eos: EosStop<'_>,
        propose: &mut DraftProposer<'_>,
        should_cancel: &mut dyn FnMut(usize) -> bool,
        on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
        sharing: Option<PrefixSharing<'_>>,
    ) -> Result<StepGeneration, InferenceApiError> {
        let prefilled = self.reuse_registered_prefix(session, prompt, sharing)?;
        let logits = match prefilled {
            Some(logits) => logits,
            None => self.step_prefill(session)?,
        };
        let first = session.select_token(logits)?;
        self.step_commit(session, first)?;

        let speculate = speculation.enabled;
        if speculate && !self.graph_cache.supports_extend_graph() {
            let mut generation =
                self.run_plain(session, max_new_tokens, eos, first, should_cancel, on_token)?;
            generation.speculation_unsupported = Some(GenerationDiagnostic {
                kind: GenerationDiagnosticKind::SpeculationUnsupported,
                message: "the Model Instance's Component lacks build-extend-graph; generation continued target-only".into(),
            });
            return Ok(generation);
        }
        if speculate && self.prompt_graphs_recurrent(prompt.len()) {
            return Err(InferenceApiError::Unsupported {
                reason: "speculative decoding is not supported on recurrent models".into(),
            });
        }
        // Verification writes drafted rows in place, which only f32 stores
        // support. A quantized model keeps the target-only path: same tokens,
        // no drafts, and an explicit diagnostic rather than silently ignoring
        // the request's speculation opt-in.
        if speculate && self.kv_stores_quantized() {
            let mut generation =
                self.run_plain(session, max_new_tokens, eos, first, should_cancel, on_token)?;
            generation.speculation_unsupported = Some(GenerationDiagnostic {
                kind: GenerationDiagnosticKind::SpeculationUnsupported,
                message: "speculative verification requires f32 KV stores; generation continued target-only".into(),
            });
            return Ok(generation);
        }
        if speculate {
            return self.run_speculative(
                session,
                prompt,
                max_new_tokens,
                speculation,
                eos,
                first,
                propose,
                should_cancel,
                on_token,
            );
        }
        self.run_plain(session, max_new_tokens, eos, first, should_cancel, on_token)
    }

    /// Target-only decode: one step per token.
    fn run_plain(
        &mut self,
        session: &mut FirstNativeStepSession,
        max_new_tokens: usize,
        eos: EosStop<'_>,
        first: TokenId,
        should_cancel: &mut dyn FnMut(usize) -> bool,
        on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
    ) -> Result<StepGeneration, InferenceApiError> {
        let mut generated = Vec::new();
        let mut token = first;
        let finish_reason = loop {
            if let Some(reason) =
                deliver_token(token, &mut generated, max_new_tokens, eos, on_token)
            {
                break reason;
            }
            if should_cancel(generated.len()) {
                break FinishReason::Cancelled;
            }
            let logits = self.step_decode(session)?;
            token = session.select_token(logits)?;
            self.step_commit(session, token)?;
        };
        Ok(StepGeneration {
            tokens: generated,
            finish_reason,
            speculation: None,
            speculation_unsupported: None,
        })
    }

    /// Speculative decode: each verification pass checks up to `k` drafts
    /// against the target's greedy choices, and emits the accepted prefix plus
    /// the target's correction. `k` comes from a [`SpeculationController`]: it
    /// adapts within the bound and falls back to target-only steps for the rest
    /// of the request when acceptance is low.
    #[allow(clippy::too_many_arguments)]
    fn run_speculative(
        &mut self,
        session: &mut FirstNativeStepSession,
        prompt: &[TokenId],
        max_new_tokens: usize,
        speculation: &SpeculationSettings,
        eos: EosStop<'_>,
        first: TokenId,
        propose: &mut DraftProposer<'_>,
        should_cancel: &mut dyn FnMut(usize) -> bool,
        on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
    ) -> Result<StepGeneration, InferenceApiError> {
        let greedy = GenerationParameters::greedy();
        // The session applies no stop condition of its own: it emits every
        // verified token, and the stop tokens are applied below to the tokens
        // actually delivered. A verified batch can run past an EOS or a
        // cancellation, and those tokens are then neither returned nor counted.
        let mut spec = SpeculativeSession::new(
            prompt,
            speculation.clone(),
            &greedy,
            max_new_tokens,
            Vec::new(),
        )
        .map_err(speculation_failed)?;
        let mut target = PrefilledTarget {
            inner: ProductionVerifyTarget::new(self, session),
            prompt: prompt.to_vec(),
            first,
        };
        spec.prefill(&mut target).map_err(speculation_failed)?;
        let mut controller =
            SpeculationController::for_request(speculation, &greedy).map_err(control_failed)?;
        let mut history = prompt.to_vec();
        let mut delivered: Vec<TokenId> = Vec::new();
        let mut stopped: Option<FinishReason> = None;
        for &token in spec.generated() {
            history.push(token);
            stopped = deliver_token(token, &mut delivered, max_new_tokens, eos, on_token);
            if stopped.is_some() {
                break;
            }
        }
        while stopped.is_none() && spec.finish_reason().is_none() {
            if should_cancel(delivered.len()) {
                stopped = Some(FinishReason::Cancelled);
                break;
            }
            let drafts = propose(&history, controller.draft_length());
            let report = spec
                .step_with_drafts(&mut target, drafts)
                .map_err(speculation_failed)?;
            controller
                .observe_step(report.drafted, report.accepted)
                .map_err(control_failed)?;
            for token in report.emitted {
                history.push(token);
                stopped = deliver_token(token, &mut delivered, max_new_tokens, eos, on_token);
                if stopped.is_some() {
                    break;
                }
            }
        }
        let finish_reason = stopped
            .or(spec.finish_reason())
            .unwrap_or(FinishReason::MaxNewTokens);
        // Verification counters stay as the session kept them; the generated
        // count is the delivered one, so usage matches the returned tokens.
        let mut stats = spec.stats();
        stats.generated_tokens = delivered.len() as u64;
        Ok(StepGeneration {
            tokens: delivered,
            finish_reason,
            speculation: Some(stats),
            speculation_unsupported: None,
        })
    }

    /// Runs `request` through the step path and returns the same result shape
    /// as [`Self::generate`].
    pub(super) fn generate_by_steps(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_token: &mut dyn FnMut(TokenId) -> ControlFlow<()>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        if let Some(reason) = step_path_refusal(&request.parameters) {
            return Err(InferenceApiError::Unsupported {
                reason: reason.into(),
            });
        }
        if let Some(reason) = stop_condition_refusal(&request.stop_conditions) {
            return Err(InferenceApiError::Unsupported {
                reason: reason.into(),
            });
        }
        let speculation = speculation_for_request(
            &request.parameters.speculation,
            std::env::var(SPECULATION_DISABLE_ENV).ok().as_deref(),
        );
        let drafter = match speculation.source {
            DraftSourceKind::NGram { max_ngram } if speculation.enabled => {
                Some(NgramDraftSource::new(max_ngram).map_err(speculation_failed)?)
            }
            _ => None,
        };
        let prepared = self.prepare_generation(request, chat_formatter)?;
        // Borrowed from the prepared request: nothing is copied per request.
        let prompt = &prepared.generation_request.input_token_ids;
        // The generation loop stops on an EOS token only under `EosMode::Stop`;
        // under `Ignore` the EOS ids are ordinary tokens.
        let eos_policy = &prepared.generation_request.stop_conditions.eos;
        let eos = EosStop {
            ids: match eos_policy.mode {
                EosMode::Stop => &eos_policy.eos_token_ids,
                EosMode::Ignore => &[],
            },
            output: eos_policy.output,
        };
        let max_new_tokens = prepared.generation_request.max_new_tokens;
        let deadline = prepared
            .max_generation_millis
            .map(std::time::Duration::from_millis);
        let started_at = std::time::Instant::now();
        let mut should_cancel =
            |_generated: usize| deadline.is_some_and(|deadline| started_at.elapsed() >= deadline);
        let mut propose = |history: &[TokenId], k: usize| match &drafter {
            Some(drafter) => drafter.propose(history, k),
            None => Vec::new(),
        };
        let parameters = &prepared.generation_request.parameters;
        let sharing = parameters
            .prefix_scope
            .as_deref()
            .map(|scope| PrefixSharing {
                scope,
                adapter_set: parameters.adapter_set.as_ref(),
            });
        let outcome = self.generate_tokens_by_steps(
            prompt,
            parameters,
            max_new_tokens,
            sharing,
            &speculation,
            eos,
            &mut propose,
            &mut should_cancel,
            on_token,
        );
        let generation = match outcome {
            Ok(generation) => generation,
            Err(error) => {
                return Err(self.cleanup_failed_request(
                    &prepared.session,
                    Some(&prepared.generation_request),
                    error,
                ));
            }
        };
        let mut output = GenerationOutput::new(
            &prepared.generation_request,
            generation.tokens,
            generation.finish_reason,
        );
        output.usage.speculation = generation.speculation;
        output
            .diagnostics
            .extend(generation.speculation_unsupported);
        let result = GenerationResult {
            output,
            decoded_text: None,
            model_instance: Some(self.instance.clone()),
            session: Some(prepared.session.clone()),
            cache_usage: CacheUsageSummary::default(),
            redacted: false,
            error: None,
        };
        self.finish_generation(
            prepared.session,
            &prepared.generation_request,
            result,
            prepared.observer,
        )
    }

    /// [`Self::generate_by_steps`] delivering each token as a stream event,
    /// then the finish event, as [`Self::generate_streaming`] does.
    pub(super) fn generate_streaming_by_steps(
        &mut self,
        request: ProductionGenerationRequest,
        chat_formatter: Option<&dyn ChatTemplateFormatter>,
        on_event: &mut dyn FnMut(GenerationStreamEvent) -> ControlFlow<()>,
    ) -> Result<FirstNativeFixtureGeneration, InferenceApiError> {
        let mut deltas = TextDeltas::new(self.fixture.tokenizer.clone());
        let mut on_token = |token_id: TokenId| on_event(deltas.event(token_id));
        let generation = self.generate_by_steps(request, chat_formatter, &mut on_token)?;
        let _ = on_event(GenerationStreamEvent::Finished {
            text_delta: deltas.rest(),
            finish_reason: generation.result.output.finish_reason,
            usage: generation.result.output.usage.clone(),
        });
        Ok(generation)
    }
}
