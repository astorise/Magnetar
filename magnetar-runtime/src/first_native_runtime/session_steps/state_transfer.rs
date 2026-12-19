//! Portable state transfer of a step session (`D10`, task 2.2 of
//! `export-and-import-versioned-inference-state`).
//!
//! A step session keeps its committed K/V in the engine's per-request state,
//! which names a Runtime KV cache record. This module exports that committed
//! state into the existing `inference_state` capture path, so the envelope is
//! the same one `Runtime::export_session_state` writes. Both entry points are
//! new and opt-in: a session that never calls them behaves exactly as before.
//!
//! Export is refused unless the session is at a committed token boundary
//! (`Committed`), so no pending step's rows are ever captured.
//!
//! The envelope's model identity is the loaded model's Model Artifact
//! digest. A step session's cache record names the Model Instance it runs on,
//! so the capture reads a copy of the record whose model reference is the
//! artifact. The record itself is not changed.
//!
//! Randomness: a sampling step returns its advanced stream state as an opaque
//! [`SamplingRngState`], which the capture refuses. [`inspectable_rng`]
//! converts it to the same stream position in an inspectable form that the
//! envelope carries.

use super::*;

use crate::generation::sampling_request_for_parameters;
use crate::inference_state::{
    InferenceStateError, StateAuthorization, StateCodecLimits, capture_kv_state, encode_envelope,
};
use crate::sampling::SamplingPolicy;
use crate::{GenerationModelReference, ModelArtifactId, SamplingRngState};

#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod tests;

/// The sampling stream position of a threaded state, as an inspectable state
/// the envelope can carry. The position round-trips exactly: a state built
/// here selects the same tokens as the state it was made from.
pub fn inspectable_rng(state: &SamplingRngState) -> SamplingRngState {
    SamplingRngState::inspectable(state.stream_position().to_le_bytes().to_vec())
}

/// The cache record as the state capture reads it: a copy whose model
/// reference is the loaded Model Artifact, so its identity is the artifact's
/// digest. Its component identity is the record's architecture string with
/// `|` written as `+`, the one separator the envelope's identifier grammar
/// does not admit; the mapping is fixed, so both sides of a transfer compute
/// the same value. Per-layer row widths are dropped when every layer has the
/// uniform row width the envelope describes. A layer width that differs, or is
/// absent (a recurrent layer), is kept, so the capture refuses it. The stored
/// record is left untouched.
fn artifact_view(cache: &KvCache, artifact: &ModelArtifactId) -> KvCache {
    let mut view = cache.clone();
    view.compatibility.model = GenerationModelReference::ModelArtifact(artifact.clone());
    view.compatibility.model_architecture = view
        .compatibility
        .model_architecture
        .map(|architecture| architecture.replace('|', "+"));
    let row = u64::from(view.layout.key_head_count) * u64::from(view.layout.head_dimension);
    let uniform = |widths: &Option<Vec<Option<u64>>>| {
        widths
            .as_ref()
            .is_none_or(|widths| widths.iter().all(|width| *width == Some(row)))
    };
    if uniform(&view.layout.layer_row_widths) && uniform(&view.layout.layer_value_row_widths) {
        view.layout.layer_row_widths = None;
        view.layout.layer_value_row_widths = None;
    }
    view
}

impl FirstNativeStepSession {
    /// Selects the token `logits` chooses after the committed tokens, under
    /// this session's parameters, threading `rng` the way the sampling plan
    /// does. Returns the token and the advanced stream state (`None` for
    /// greedy selection). With `rng` `None` the stream starts from the seed and
    /// step index, as [`Self::select_token`] does.
    pub fn select_token_threaded(
        &self,
        logits: Vec<f32>,
        rng: Option<&SamplingRngState>,
    ) -> Result<(TokenId, Option<SamplingRngState>), InferenceApiError> {
        if self.selection.output_constraint.is_some() {
            return Err(InferenceApiError::GenerationFailed {
                reason: "output constraints are applied by the generation loop only".into(),
            });
        }
        let sampling_request = sampling_request_for_parameters(
            &self.request,
            &self.selection,
            &self.committed,
            logits,
            SamplingPolicy::default(),
            rng.cloned(),
        )
        .map_err(InferenceApiError::from)?;
        let selected = crate::select_next_token(&sampling_request).map_err(|error| {
            InferenceApiError::GenerationFailed {
                reason: error.to_string(),
            }
        })?;
        Ok((selected.selected_token_id, selected.updated_rng_state))
    }
}

impl ProductionLoadedModel {
    /// Encodes the committed K/V of `session` at its committed token boundary
    /// into a state envelope.
    ///
    /// `rng` must be inspectable (see [`inspectable_rng`]). `authorization`
    /// and `limits` are those of the existing state codec. Nothing is changed.
    /// Refused with `CaptureUnsupported` unless the session is `Committed`.
    pub fn step_export_state(
        &mut self,
        session: &FirstNativeStepSession,
        rng: &SamplingRngState,
        authorization: StateAuthorization,
        limits: &StateCodecLimits,
    ) -> Result<Vec<u8>, InferenceStateError> {
        if session.phase != FirstNativeStepPhase::Committed {
            return Err(InferenceStateError::CaptureUnsupported {
                reason: "the step session is not at a committed token boundary",
            });
        }
        let state = self
            .execution_engine
            .decode_kv_state(&mut self.runtime, &session.request)
            .map_err(|_| InferenceStateError::CaptureUnsupported {
                reason: "the step session has no committed KV state",
            })?;
        let binding = state
            .provider
            .clone()
            .unwrap_or_else(|| ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME));
        let provider =
            resolve_kernel_execution_provider(&self.runtime, &binding).map_err(|_| {
                InferenceStateError::CaptureUnsupported {
                    reason: "the KV cache's Provider exposes no execution API",
                }
            })?;
        let cache = self.runtime.kv_cache(&state.cache).map_err(|_| {
            InferenceStateError::CaptureUnsupported {
                reason: "the step session's KV cache is unknown",
            }
        })?;
        let view = artifact_view(cache, &self.fixture.manifest.id);
        let envelope = capture_kv_state(provider.as_ref(), &view, rng, authorization, limits)?;
        encode_envelope(&envelope, limits)
    }
}
