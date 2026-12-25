//! Safe plan replacement for one-token, copy-based history graphs.

use super::*;
use crate::kernel_execution_plan::{
    PreparedExecutionPlanObservation, PreparedExecutionPlanObservationKind,
    PreparedExecutionPlanState,
};

type HistorySchema = BTreeMap<String, (String, Vec<u64>, Option<u64>)>;

fn history_schema(
    graph: &ExecutionGraph,
    phase: ExecutionGraphPhase,
    position: u64,
    tokens: u64,
) -> Result<HistorySchema, InferenceApiError> {
    let failure = |reason: &str| InferenceApiError::GraphPlanningFailed {
        reason: format!("invalid history graph: {reason}"),
    };
    if graph.phase != phase || tokens == 0 {
        return Err(failure("wrong phase or empty step"));
    }
    graph
        .validate(&initial_operator_catalog())
        .map_err(|_| failure("graph validation failed"))?;
    let bindings = graph
        .kv_history_bindings()
        .map_err(|_| failure("history bindings are invalid"))?;
    if bindings.is_empty() {
        return Err(failure("no copy-based history inputs"));
    }
    let output_rows = position
        .checked_add(tokens)
        .ok_or_else(|| failure("position overflow"))?;
    let mut schema = BTreeMap::new();
    for binding in bindings {
        let input = &graph.edges[&binding.input_edge].descriptor.shape.dimensions;
        let output = &graph.edges[&binding.output_edge]
            .descriptor
            .shape
            .dimensions;
        let expected_input = binding
            .max_history_rows
            .map_or(position, |limit| position.min(limit))
            .max(1);
        let expected_output = binding
            .max_history_rows
            .map_or(output_rows, |limit| output_rows.min(limit))
            .max(1);
        if input.first() != Some(&expected_input)
            || output.first() != Some(&expected_output)
            || input.get(1..) != output.get(1..)
            || schema
                .insert(
                    binding.cache_id,
                    (
                        binding.compatibility_key,
                        input[1..].to_vec(),
                        binding.max_history_rows,
                    ),
                )
                .is_some()
        {
            return Err(failure("history length or identity does not match"));
        }
    }
    Ok(schema)
}

/// Validate a copy-based prefill's history lengths against its absolute
/// boundary. Graphs without copy-based histories have no such schema.
pub(super) fn validate_history_prefill_graph(
    graph: &ExecutionGraph,
    position: u64,
    tokens: u64,
) -> Result<(), InferenceApiError> {
    if !super::kv_history_inputs::has_history_inputs(graph) {
        return Ok(());
    }
    history_schema(graph, ExecutionGraphPhase::Prefill, position, tokens).map(|_| ())
}

/// Check that two copy-history prefill graphs form consecutive, unpadded
/// passes of one attempt, with identical history and recurrent-state schemas.
/// This validates graph metadata only: execution must still bind the actual
/// state owned by the session and commit or discard its updates atomically.
pub fn validate_first_native_history_prefill_successor(
    previous: &ExecutionGraph,
    previous_position: u64,
    previous_tokens: u64,
    next: &ExecutionGraph,
    next_position: u64,
    next_tokens: u64,
) -> Result<(), InferenceApiError> {
    let fail = |reason: &str| InferenceApiError::GraphPlanningFailed {
        reason: format!("invalid history prefill continuation: {reason}"),
    };
    if previous_position.checked_add(previous_tokens) != Some(next_position) {
        return Err(fail("chunk boundaries are not consecutive"));
    }
    validate_history_prefill_compatibility(
        previous,
        previous_position,
        previous_tokens,
        next,
        next_position,
        next_tokens,
    )
}

fn validate_history_prefill_compatibility(
    previous: &ExecutionGraph,
    previous_position: u64,
    previous_tokens: u64,
    next: &ExecutionGraph,
    next_position: u64,
    next_tokens: u64,
) -> Result<(), InferenceApiError> {
    let fail = |reason: &str| InferenceApiError::GraphPlanningFailed {
        reason: format!("invalid history prefill compatibility: {reason}"),
    };
    if previous.producer != next.producer
        || previous.model != next.model
        || previous.adapter != next.adapter
        || previous.fingerprint != next.fingerprint
    {
        return Err(fail("graph producer or model compatibility changed"));
    }
    if history_schema(
        previous,
        ExecutionGraphPhase::Prefill,
        previous_position,
        previous_tokens,
    )? != history_schema(
        next,
        ExecutionGraphPhase::Prefill,
        next_position,
        next_tokens,
    )? {
        return Err(fail("copy-history schemas differ"));
    }
    let previous_states = previous
        .recurrent_state_bindings()
        .map_err(|error| fail(&error.to_string()))?;
    let next_states = next
        .recurrent_state_bindings()
        .map_err(|error| fail(&error.to_string()))?;
    if !previous_states
        .iter()
        .map(|binding| &binding.layout)
        .eq(next_states.iter().map(|binding| &binding.layout))
    {
        return Err(fail("recurrent-state schemas differ"));
    }
    Ok(())
}

/// A production prefill and its first decode must carry the same complete
/// copy-based histories, with no padding or implicit missing history.
pub(super) fn validate_history_graph_pair(
    prefill: &ExecutionGraph,
    decode: &ExecutionGraph,
    prompt_tokens: u64,
) -> Result<(), InferenceApiError> {
    if !super::kv_history_inputs::has_history_inputs(prefill)
        && !super::kv_history_inputs::has_history_inputs(decode)
    {
        return Ok(());
    }
    if history_schema(prefill, ExecutionGraphPhase::Prefill, 0, prompt_tokens)?
        != history_schema(decode, ExecutionGraphPhase::Decode, prompt_tokens, 1)?
    {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: "prefill and decode history schemas differ".into(),
        });
    }
    Ok(())
}

/// Replaces a ready decode plan with one prepared for the next history length.
///
/// Both graphs must be validated one-token decode graphs with identical
/// copy-based history and recurrent-state schemas. `next_position` is the
/// number of committed tokens for the new graph, exactly one more than for
/// the old graph. Existing plan guards, instance revision, Kernel bindings,
/// Provider and active leases are checked before a replacement is published.
/// Only canonical first-native plans are accepted; custom plan policies are
/// rejected rather than discarded. A failure leaves the caller's plan
/// untouched. The caller must separately validate request ownership and the
/// actual committed session history.
pub fn advance_first_native_history_decode_plan(
    runtime: &Runtime,
    instance: &ModelInstanceId,
    previous_graph: &ExecutionGraph,
    next_graph: &ExecutionGraph,
    next_position: u64,
    plan: &mut PreparedExecutionPlan,
) -> Result<(), InferenceApiError> {
    let fail = |reason: String| InferenceApiError::GraphPlanningFailed { reason };
    let previous_position = next_position
        .checked_sub(1)
        .ok_or_else(|| fail("the next history position must be positive".into()))?;
    if history_schema(
        previous_graph,
        ExecutionGraphPhase::Decode,
        previous_position,
        1,
    )? != history_schema(next_graph, ExecutionGraphPhase::Decode, next_position, 1)?
    {
        return Err(fail("decode history schema changed between steps".into()));
    }
    let previous_states = previous_graph
        .recurrent_state_bindings()
        .map_err(|error| fail(error.to_string()))?;
    let next_states = next_graph
        .recurrent_state_bindings()
        .map_err(|error| fail(error.to_string()))?;
    if !previous_states
        .iter()
        .map(|binding| &binding.layout)
        .eq(next_states.iter().map(|binding| &binding.layout))
    {
        return Err(fail(
            "decode recurrent state schema changed between steps".into(),
        ));
    }
    replace_canonical_history_plan(
        runtime,
        instance,
        previous_graph,
        next_graph,
        PreparedExecutionPhase::Decode,
        1,
        1,
        plan,
    )
}

/// Replace a canonical full-prompt prefill plan with the first unpadded
/// history-aware chunk. The graphs must describe the same producer, model and
/// state schemas. A failure leaves the supplied plan untouched; this does not
/// execute the chunk or publish session state.
#[allow(clippy::too_many_arguments)]
pub fn start_first_native_history_prefill_plan(
    runtime: &Runtime,
    instance: &ModelInstanceId,
    full_graph: &ExecutionGraph,
    prompt_tokens: u64,
    first_graph: &ExecutionGraph,
    first_tokens: u64,
    plan: &mut PreparedExecutionPlan,
) -> Result<(), InferenceApiError> {
    if first_tokens == 0 || first_tokens > prompt_tokens {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: "invalid first history prefill chunk length".into(),
        });
    }
    validate_history_prefill_compatibility(
        full_graph,
        0,
        prompt_tokens,
        first_graph,
        0,
        first_tokens,
    )?;
    replace_canonical_history_plan(
        runtime,
        instance,
        full_graph,
        first_graph,
        PreparedExecutionPhase::Prefill,
        prompt_tokens,
        first_tokens,
        plan,
    )
}

/// Advance a canonical prefill plan between consecutive history-aware chunks.
/// Both graphs and their state schemas are checked before the replacement is
/// prepared. An invalid graph, stale binding, active lease or failed plan leaves
/// the supplied plan untouched. The caller still owns the state transaction.
#[allow(clippy::too_many_arguments)]
pub fn advance_first_native_history_prefill_plan(
    runtime: &Runtime,
    instance: &ModelInstanceId,
    previous_graph: &ExecutionGraph,
    previous_position: u64,
    previous_tokens: u64,
    next_graph: &ExecutionGraph,
    next_position: u64,
    next_tokens: u64,
    plan: &mut PreparedExecutionPlan,
) -> Result<(), InferenceApiError> {
    validate_first_native_history_prefill_successor(
        previous_graph,
        previous_position,
        previous_tokens,
        next_graph,
        next_position,
        next_tokens,
    )?;
    replace_canonical_history_plan(
        runtime,
        instance,
        previous_graph,
        next_graph,
        PreparedExecutionPhase::Prefill,
        previous_tokens,
        next_tokens,
        plan,
    )
}

#[allow(clippy::too_many_arguments)]
fn replace_canonical_history_plan(
    runtime: &Runtime,
    instance: &ModelInstanceId,
    previous_graph: &ExecutionGraph,
    next_graph: &ExecutionGraph,
    phase: PreparedExecutionPhase,
    previous_tokens: u64,
    next_tokens: u64,
    plan: &mut PreparedExecutionPlan,
) -> Result<(), InferenceApiError> {
    let fail = |reason: String| InferenceApiError::GraphPlanningFailed { reason };
    let kind = match phase {
        PreparedExecutionPhase::Decode => "decode",
        PreparedExecutionPhase::Prefill => "prefill",
        _ => "history",
    };
    if plan.state != PreparedExecutionPlanState::Ready || plan.active_leases() != 0 {
        return Err(fail(format!(
            "the previous {kind} plan is not ready or still leased"
        )));
    }
    let status = require_ready_first_native_instance(runtime, instance)?;
    let revision = status.status().mutation_version;
    let provider = plan
        .scope
        .provider
        .as_ref()
        .ok_or_else(|| fail("the previous plan has no Provider".into()))?;
    let canonical = prepare_first_native_plan_serving(
        runtime,
        previous_graph,
        instance,
        revision,
        previous_tokens,
        previous_tokens,
        plan.generation,
        provider,
        &plan.pin_set,
    )
    .map_err(|error| fail(error.to_string()))?;
    if plan.id != canonical.id
        || plan.graph_fingerprint != canonical.graph_fingerprint
        || plan.scope != canonical.scope
        || plan.fingerprint != canonical.fingerprint
        || plan.node_bindings != canonical.node_bindings
        || plan.segments != canonical.segments
        || plan.resource_plan != canonical.resource_plan
        || plan.memory_requirements != canonical.memory_requirements
        || plan.kv_requirements != canonical.kv_requirements
        || plan.guards != canonical.guards
    {
        return Err(fail(format!(
            "the previous {kind} plan is incompatible with its graph or current bindings"
        )));
    }
    let previous_context = first_native_plan_context(phase, previous_tokens);
    let mut verified = plan.clone();
    verified
        .execute_ready_path(&previous_context)
        .map_err(|error| fail(error.to_string()))?;
    let executor = PreparedExecutionPlanExecutor::new();
    for node in previous_graph.nodes.keys() {
        executor
            .prepare_node_execution(
                previous_graph,
                &mut verified,
                runtime.kernel_registry(),
                &previous_context,
                node,
            )
            .map_err(|error| fail(error.to_string()))?;
    }
    let generation = plan
        .generation
        .value()
        .checked_add(1)
        .ok_or_else(|| fail(format!("{kind} plan generation overflow")))?;
    let mut replacement = prepare_first_native_plan_serving(
        runtime,
        next_graph,
        instance,
        revision,
        next_tokens,
        next_tokens,
        PreparedExecutionPlanGeneration::new(generation),
        provider,
        &plan.pin_set,
    )
    .map_err(|error| fail(error.to_string()))?;
    let next_context = first_native_plan_context(phase, next_tokens);
    replacement
        .execute_ready_path(&next_context)
        .map_err(|error| fail(error.to_string()))?;
    verified
        .transition_to(PreparedExecutionPlanState::Retiring)
        .and_then(|_| verified.transition_to(PreparedExecutionPlanState::Retired))
        .map_err(|error| fail(error.to_string()))?;
    for kind in [
        PreparedExecutionPlanObservationKind::PlanReplacementReady,
        PreparedExecutionPlanObservationKind::PlanGenerationPromoted,
    ] {
        replacement
            .observations
            .push(PreparedExecutionPlanObservation::new(
                kind,
                replacement.id.clone(),
                replacement.generation,
            ));
    }
    *plan = replacement;
    Ok(())
}

#[cfg(test)]
mod tests;
