//! Pipelined driver for the continuous serving loop (E03, Runtime contract).
//!
//! The loop plans step N+1 while step N is still in flight, as long as the
//! loop's pipeline depth allows it (see
//! [`ContinuousServingLoop::with_pipeline_depth`]). The driver hands each
//! planned step to a [`DeferredServingExecutor`] without waiting for its
//! outcomes, and collects outcomes in planning order, which is the completion
//! barrier. With depth one this is the same sequence as
//! `drive_to_completion`, with the executor split into submit and collect.
//!
//! The executor is the caller's. This driver starts no thread and holds no
//! device queue, so "submitted before collected" describes the contract's
//! ordering, not measured device overlap.

use std::collections::BTreeMap;

use crate::serving_loop::{
    ContinuousServingLoop, ServingError, ServingSessionId, ServingStep, StepOutcome,
};

/// An executor whose submission returns before the step's outcomes exist.
/// Outcomes are collected later, oldest submitted step first.
pub trait DeferredServingExecutor {
    /// Hands a planned step to the executor. Must not require its outcomes.
    fn submit(&mut self, step: &ServingStep);

    /// Returns the outcomes of the oldest submitted step, which must be
    /// `step_id`. Called once per step, after its submission.
    fn collect(&mut self, step_id: u64) -> BTreeMap<ServingSessionId, StepOutcome>;
}

/// Drives the loop until every submitted session is finished, keeping up to
/// `pipeline_depth` steps submitted before each collection. Stream tokens are
/// drained after each completion. Returns the tokens per session.
pub fn drive_pipelined(
    loop_state: &mut ContinuousServingLoop,
    executor: &mut dyn DeferredServingExecutor,
    sessions: &[ServingSessionId],
) -> Result<BTreeMap<ServingSessionId, Vec<u32>>, ServingError> {
    let mut delivered: BTreeMap<ServingSessionId, Vec<u32>> =
        sessions.iter().map(|id| (*id, Vec::new())).collect();
    // Keep driving until the sessions are finished AND the window is empty:
    // a deadline can make every session terminal while submitted steps still
    // wait for collection, and those steps hold executor work and KV commitments.
    while loop_state.has_unfinished_sessions() || loop_state.in_flight().is_some() {
        // Fill the window. Planning step N+1 here happens while N is in flight.
        while loop_state.in_flight_steps().count() < loop_state.pipeline_depth() {
            let Some(step) = loop_state.plan_step()? else {
                break;
            };
            executor.submit(&step);
        }
        let Some(oldest) = loop_state.in_flight().map(|step| step.id) else {
            // Planning may have expired the last unfinished session with
            // nothing left in flight.
            if !loop_state.has_unfinished_sessions() {
                break;
            }
            return Err(ServingError::InvalidRequest {
                reason: "serving loop made no progress with unfinished sessions",
            });
        };
        let outcomes = executor.collect(oldest);
        loop_state.complete_step(oldest, &outcomes)?;
        for id in sessions {
            let tokens = loop_state.drain_stream(*id, usize::MAX)?;
            delivered
                .entry(*id)
                .or_default()
                .extend(tokens.into_iter().map(|token| token.value));
        }
    }
    Ok(delivered)
}
