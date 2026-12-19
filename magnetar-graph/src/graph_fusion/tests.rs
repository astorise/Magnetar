//! Unit tests for the parent module: every fusion precondition (aliasing,
//! dtype, layout, shape) refuses the fusion and leaves the graph untouched,
//! and an accepted fusion passes the publication gate.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use super::*;
use crate::execution_graph::{
    ExecutionNode, ExecutionNodeId, TensorAliasing, TensorEdge, TensorEdgeId,
};
use crate::graph_passes::publish_rewrite;
use crate::{
    ComputeDType, DTypeDescriptor, ExecutionGraphId, ExecutionGraphPhase, LayoutDescriptor,
    OperatorFamily, OperatorId, ShapeDescriptor, TensorDescriptor, initial_operator_catalog,
};

fn edge(id: &str, shape: &[u64], dtype: ComputeDType) -> TensorEdge {
    TensorEdge::new(
        TensorEdgeId::new(id),
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(dtype),
        ),
    )
}

fn node(id: &str, operator: &str, inputs: &[&str], outputs: &[&str]) -> ExecutionNode {
    let family = match operator {
        "silu" | SILU_MUL_OPERATOR => OperatorFamily::Activation,
        "matmul" | MATMUL_BIAS_OPERATOR | MATMUL_RESIDUAL_OPERATOR | GATED_MATMUL_OPERATOR => {
            OperatorFamily::LinearAlgebra
        }
        _ => OperatorFamily::Tensor,
    };
    let mut node = ExecutionNode::new(
        ExecutionNodeId::new(id),
        OperatorId::magnetar(operator, 1, family),
    );
    for input in inputs {
        node = node.with_input(TensorEdgeId::new(*input));
    }
    for output in outputs {
        node = node.with_output(TensorEdgeId::new(*output));
    }
    node
}

fn graph(nodes: Vec<ExecutionNode>, edges: Vec<TensorEdge>) -> ExecutionGraph {
    let mut graph = ExecutionGraph::new(ExecutionGraphId::new("test"), ExecutionGraphPhase::Decode);
    for node in nodes {
        graph = graph.with_node(node);
    }
    for edge in edges {
        graph = graph.with_edge(edge);
    }
    graph
}

/// `add(matmul(x, w), bias)` with `bias` a rank-1 weight.
fn matmul_bias_graph(dtype: ComputeDType) -> ExecutionGraph {
    graph(
        vec![
            node("proj", "matmul", &["x", "w"], &["p"]),
            node("bias_add", "add", &["p", "bias"], &["y"]),
        ],
        vec![
            edge("x", &[2, 3], dtype),
            edge("w", &[3, 4], dtype),
            edge("p", &[2, 4], dtype),
            edge("bias", &[4], dtype),
            edge("y", &[2, 4], dtype),
        ],
    )
}

/// `residual-add(residual, matmul(x, w))`.
fn matmul_residual_graph(dtype: ComputeDType) -> ExecutionGraph {
    graph(
        vec![
            node("proj", "matmul", &["x", "w"], &["p"]),
            node("res_add", "residual-add", &["res", "p"], &["y"]),
        ],
        vec![
            edge("x", &[2, 3], dtype),
            edge("w", &[3, 4], dtype),
            edge("p", &[2, 4], dtype),
            edge("res", &[2, 4], dtype),
            edge("y", &[2, 4], dtype),
        ],
    )
}

/// `mul(silu(gate), up)`.
fn silu_mul_graph(dtype: ComputeDType) -> ExecutionGraph {
    graph(
        vec![
            node("act", "silu", &["gate"], &["sg"]),
            node("mul", "mul", &["sg", "up"], &["y"]),
        ],
        vec![
            edge("gate", &[2, 4], dtype),
            edge("sg", &[2, 4], dtype),
            edge("up", &[2, 4], dtype),
            edge("y", &[2, 4], dtype),
        ],
    )
}

/// `silu-mul(matmul(a, wg), matmul(a, wu))`, the `silu-mul` already folded.
fn gated_graph(dtype: ComputeDType) -> ExecutionGraph {
    graph(
        vec![
            node("gate_mm", "matmul", &["a", "wg"], &["g"]),
            node("up_mm", "matmul", &["a", "wu"], &["u"]),
            node("swiglu", SILU_MUL_OPERATOR, &["g", "u"], &["y"]),
        ],
        vec![
            edge("a", &[2, 3], dtype),
            edge("wg", &[3, 4], dtype),
            edge("wu", &[3, 4], dtype),
            edge("g", &[2, 4], dtype),
            edge("u", &[2, 4], dtype),
            edge("y", &[2, 4], dtype),
        ],
    )
}

fn is_weight(edge: &TensorEdgeId) -> bool {
    matches!(edge.as_str(), "w" | "bias" | "wg" | "wu")
}

fn edit(graph: &mut ExecutionGraph, id: &str, change: impl FnOnce(&mut TensorEdge)) {
    change(
        graph
            .edges
            .get_mut(&TensorEdgeId::new(id))
            .expect("the edited edge exists"),
    );
}

/// Aliases `edge` to itself: an existing target, so the graph stays valid.
fn alias(edge: &mut TensorEdge) {
    edge.aliasing = TensorAliasing::MayAlias(edge.id.clone());
}

fn float16(edge: &mut TensorEdge) {
    edge.descriptor.dtype = DTypeDescriptor::portable(ComputeDType::Float16);
}

fn strided(edge: &mut TensorEdge) {
    edge.descriptor.layout = LayoutDescriptor::Strided {
        strides_elements: vec![1, 2],
        offset_elements: 0,
    };
}

fn transposed_shape(edge: &mut TensorEdge) {
    edge.descriptor.shape = ShapeDescriptor::new(vec![4, 2]);
}

/// Asserts the pass refused: nothing fused, and the graph is the one it was
/// given, byte for byte.
fn assert_refused(original: &ExecutionGraph, result: (ExecutionGraph, usize), case: &str) {
    let (fused, count) = result;
    assert_eq!(count, 0, "{case}: the fusion must be refused");
    assert_eq!(&fused, original, "{case}: the graph must be unchanged");
    assert_eq!(
        format!("{fused:?}"),
        format!("{original:?}"),
        "{case}: the unfused graph must be byte-identical"
    );
}

/// Asserts the pass fused once and the candidate passes the publication gate.
fn assert_fused(original: &ExecutionGraph, result: (ExecutionGraph, usize), operator: &str) {
    let (fused, count) = result;
    assert_eq!(count, 1, "the matching fusion must be applied");
    assert!(
        fused
            .nodes
            .values()
            .any(|node| node.operator.name() == operator),
        "the fused node {operator} must be present"
    );
    publish_rewrite(original, fused, &initial_operator_catalog())
        .expect("an accepted fusion passes the gate");
}

type Mutation = fn(&mut ExecutionGraph);

fn matmul_bias_mutations() -> Vec<(&'static str, Mutation)> {
    vec![
        ("alias on x", |g| edit(g, "x", alias)),
        ("alias on w", |g| edit(g, "w", alias)),
        ("alias on p", |g| edit(g, "p", alias)),
        ("alias on bias", |g| edit(g, "bias", alias)),
        ("alias on y", |g| edit(g, "y", alias)),
        ("bias dtype", |g| edit(g, "bias", float16)),
        ("output dtype", |g| edit(g, "y", float16)),
        ("bias layout", |g| edit(g, "bias", strided)),
        ("output layout", |g| edit(g, "y", strided)),
        ("bias shape", |g| {
            edit(g, "bias", |e| {
                e.descriptor.shape = ShapeDescriptor::new(vec![3])
            })
        }),
        ("output shape", |g| edit(g, "y", transposed_shape)),
    ]
}

fn matmul_residual_mutations() -> Vec<(&'static str, Mutation)> {
    vec![
        ("alias on x", |g| edit(g, "x", alias)),
        ("alias on p", |g| edit(g, "p", alias)),
        ("alias on res", |g| edit(g, "res", alias)),
        ("alias on y", |g| edit(g, "y", alias)),
        ("residual dtype", |g| edit(g, "res", float16)),
        ("output dtype", |g| edit(g, "y", float16)),
        ("residual layout", |g| edit(g, "res", strided)),
        ("residual shape", |g| edit(g, "res", transposed_shape)),
    ]
}

fn silu_mul_mutations() -> Vec<(&'static str, Mutation)> {
    vec![
        ("alias on gate", |g| edit(g, "gate", alias)),
        ("alias on sg", |g| edit(g, "sg", alias)),
        ("alias on up", |g| edit(g, "up", alias)),
        ("alias on y", |g| edit(g, "y", alias)),
        ("up dtype", |g| edit(g, "up", float16)),
        ("output dtype", |g| edit(g, "y", float16)),
        ("up layout", |g| edit(g, "up", strided)),
        ("up shape", |g| edit(g, "up", transposed_shape)),
        ("gate shape", |g| {
            edit(g, "gate", |e| {
                e.descriptor.shape = ShapeDescriptor::new(vec![8])
            })
        }),
    ]
}

fn gated_mutations() -> Vec<(&'static str, Mutation)> {
    vec![
        ("alias on a", |g| edit(g, "a", alias)),
        ("alias on wg", |g| edit(g, "wg", alias)),
        ("alias on wu", |g| edit(g, "wu", alias)),
        ("alias on g", |g| edit(g, "g", alias)),
        ("alias on u", |g| edit(g, "u", alias)),
        ("alias on y", |g| edit(g, "y", alias)),
        ("up dtype", |g| edit(g, "u", float16)),
        ("output dtype", |g| edit(g, "y", float16)),
        ("up weight dtype", |g| edit(g, "wu", float16)),
        ("up layout", |g| edit(g, "u", strided)),
        ("up weight shape", |g| edit(g, "wu", transposed_shape)),
    ]
}

#[test]
fn matmul_bias_fuses_matching_tensors_for_every_dtype() {
    for dtype in [ComputeDType::Float32, ComputeDType::Float16] {
        let original = matmul_bias_graph(dtype);
        let result = fuse_matmul_bias(&original, is_weight);
        assert_fused(&original, result, MATMUL_BIAS_OPERATOR);
    }
}

#[test]
fn matmul_bias_refuses_each_precondition_and_keeps_the_graph() {
    for (case, mutate) in matmul_bias_mutations() {
        let mut original = matmul_bias_graph(ComputeDType::Float32);
        mutate(&mut original);
        let result = fuse_matmul_bias(&original, is_weight);
        assert_refused(&original, result, case);
    }
}

#[test]
fn matmul_residual_fuses_matching_tensors_for_every_dtype() {
    for dtype in [ComputeDType::Float32, ComputeDType::Float16] {
        let original = matmul_residual_graph(dtype);
        let result = fuse_matmul_residual(&original);
        assert_fused(&original, result, MATMUL_RESIDUAL_OPERATOR);
    }
}

#[test]
fn matmul_residual_refuses_each_precondition_and_keeps_the_graph() {
    for (case, mutate) in matmul_residual_mutations() {
        let mut original = matmul_residual_graph(ComputeDType::Float32);
        mutate(&mut original);
        let result = fuse_matmul_residual(&original);
        assert_refused(&original, result, case);
    }
}

#[test]
fn silu_mul_fuses_matching_tensors_for_every_dtype() {
    for dtype in [ComputeDType::Float32, ComputeDType::Float16] {
        let original = silu_mul_graph(dtype);
        let result = fuse_silu_mul(&original);
        assert_fused(&original, result, SILU_MUL_OPERATOR);
    }
}

#[test]
fn silu_mul_refuses_each_precondition_and_keeps_the_graph() {
    for (case, mutate) in silu_mul_mutations() {
        let mut original = silu_mul_graph(ComputeDType::Float32);
        mutate(&mut original);
        let result = fuse_silu_mul(&original);
        assert_refused(&original, result, case);
    }
}

#[test]
fn gated_matmul_fuses_matching_tensors_for_every_dtype() {
    for dtype in [ComputeDType::Float32, ComputeDType::Float16] {
        let original = gated_graph(dtype);
        let result = fuse_gated_matmul(&original);
        assert_eq!(result.1, 2, "the gated fusion removes two nodes");
        assert!(
            result
                .0
                .nodes
                .values()
                .any(|node| node.operator.name() == GATED_MATMUL_OPERATOR)
        );
        publish_rewrite(&original, result.0, &initial_operator_catalog())
            .expect("an accepted fusion passes the gate");
    }
}

#[test]
fn gated_matmul_refuses_each_precondition_and_keeps_the_graph() {
    for (case, mutate) in gated_mutations() {
        let mut original = gated_graph(ComputeDType::Float32);
        mutate(&mut original);
        let result = fuse_gated_matmul(&original);
        assert_refused(&original, result, case);
    }
}

#[test]
fn a_refused_fusion_leaves_its_neighbour_fused_and_the_result_valid() {
    // Two independent `add(matmul, bias)` pairs; the second carries an
    // aliased tensor. Only the first fuses, and the result is a valid
    // graph: the refused pair keeps its unfused nodes.
    let mut original = graph(
        vec![
            node("proj_a", "matmul", &["x", "w"], &["pa"]),
            node("bias_a", "add", &["pa", "bias"], &["ya"]),
            node("proj_b", "matmul", &["x", "w"], &["pb"]),
            node("bias_b", "add", &["pb", "bias"], &["yb"]),
        ],
        vec![
            edge("x", &[2, 3], ComputeDType::Float32),
            edge("w", &[3, 4], ComputeDType::Float32),
            edge("pa", &[2, 4], ComputeDType::Float32),
            edge("pb", &[2, 4], ComputeDType::Float32),
            edge("bias", &[4], ComputeDType::Float32),
            edge("ya", &[2, 4], ComputeDType::Float32),
            edge("yb", &[2, 4], ComputeDType::Float32),
        ],
    );
    edit(&mut original, "yb", alias);
    let (fused, count) = fuse_matmul_bias(&original, is_weight);
    assert_eq!(count, 1, "only the unaliased pair fuses");
    assert!(fused.nodes.contains_key(&ExecutionNodeId::new("bias_b")));
    assert!(!fused.nodes.contains_key(&ExecutionNodeId::new("bias_a")));
    publish_rewrite(&original, fused, &initial_operator_catalog())
        .expect("the partial rewrite is a valid graph");
}

#[test]
fn the_gate_refuses_a_fusion_whose_aliasing_was_not_visible_to_the_pass() {
    // A candidate fused from the unaliased graph must not be published over
    // the same graph once its output becomes aliased: the gate rejects it,
    // so the caller keeps the original graph and nothing partial is observed.
    let unaliased = matmul_bias_graph(ComputeDType::Float32);
    let (candidate, count) = fuse_matmul_bias(&unaliased, is_weight);
    assert_eq!(count, 1);
    let mut aliased = unaliased.clone();
    edit(&mut aliased, "y", alias);
    assert!(
        publish_rewrite(&aliased, candidate, &initial_operator_catalog()).is_err(),
        "the gate must reject a candidate that rewrites an aliased output"
    );
}
