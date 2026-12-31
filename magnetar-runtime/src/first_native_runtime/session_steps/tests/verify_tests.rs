//! Unit tests: the position bounds and the position-independence qualification
//! of verification graphs, driven through `verify_graphs`.

use super::*;
use magnetar_core::OperatorAttributeValue;

/// `graph` with its first node tagged by `position`, as a Component that
/// bakes the absolute position into its operator semantics would produce.
fn position_baked(mut graph: ExecutionGraph, position: u64) -> ExecutionGraph {
    graph
        .nodes
        .values_mut()
        .next()
        .expect("the extend graph has nodes")
        .attributes
        .insert(
            "position_offset".into(),
            OperatorAttributeValue::Integer(position as i64),
        );
    graph
}

/// A cache hit at a start whose rows overrun the context is refused with a
/// named error, and the cached graph stays the one built at the earlier start.
/// The last start that still fits is accepted from the same cache entry.
#[test]
fn verify_cache_hit_past_the_context_is_refused_and_changes_nothing() {
    let model = loaded_model();
    let context = model.fixture.config.architecture.context_length;
    let length = 3;
    let built = model
        .verify_graphs(None, 0, length)
        .expect("the first pass builds the graph");

    let refused = model.verify_graphs(None, context - length + 1, length);
    assert!(
        matches!(
            &refused,
            Err(InferenceApiError::GraphPlanningFailed { reason })
                if reason.contains("past the model's position limit")
        ),
        "{:?}",
        refused.as_ref().map(|_| ())
    );
    let cached = model
        .graph_cache
        .get_extend(length)
        .expect("the graph stays cached");
    assert!(
        Arc::ptr_eq(&built, &cached),
        "the refused hit replaced nothing"
    );

    let fitting = model
        .verify_graphs(None, context - length, length)
        .expect("a pass ending exactly at the context is reused");
    assert!(
        Arc::ptr_eq(&built, &fitting),
        "the fitting hit reuses the graph"
    );
}

/// A Component whose graph changes between cached positions is refused by
/// `verify_graphs` with `GraphPlanningFailed`, and nothing is cached for the
/// length. A graph that does not depend on the position is accepted.
#[test]
fn verify_graphs_fails_closed_on_a_position_baked_graph() {
    let model = loaded_model();
    let length = 3;
    let base = model
        .component_extend_graph(0, length)
        .expect("the real extend graph builds");

    let baked = model.verify_graphs_with(None, 4, length, |position, _| {
        Ok(position_baked(base.clone(), position))
    });
    assert!(
        matches!(
            &baked,
            Err(InferenceApiError::GraphPlanningFailed { reason })
                if reason.contains("length-only reuse is unsafe")
        ),
        "{:?}",
        baked.as_ref().map(|_| ())
    );
    assert!(
        model.graph_cache.get_extend(length).is_none(),
        "a refused graph is not cached"
    );

    model
        .verify_graphs_with(None, 4, length, |_, _| Ok(base.clone()))
        .expect("a position-independent graph is accepted");
}
