//! Unit tests for the parent module: where the branch goes, what it leaves
//! alone, and what refuses it.

use std::collections::BTreeMap;

use super::*;
use crate::execution_graph::{GraphKvCacheBehavior, GraphKvCacheMetadata};
use crate::graph_fusion::{MATMUL_RESIDUAL_OPERATOR, fuse_matmul_bias, fuse_matmul_residual};
use crate::graph_passes::publish_rewrite;
use crate::{
    ComputeDType, DTypeDescriptor, ExecutionGraphId, ExecutionGraphPhase, TensorDescriptor,
    initial_operator_catalog,
};

fn edge(id: &str, shape: &[u64]) -> TensorEdge {
    TensorEdge::new(
        TensorEdgeId::new(id),
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        ),
    )
}

fn node(id: &str, operator: &str, inputs: &[&str], output: &str) -> ExecutionNode {
    let family = match operator {
        "matmul" => OperatorFamily::LinearAlgebra,
        _ => OperatorFamily::Tensor,
    };
    let mut node = ExecutionNode::new(
        ExecutionNodeId::new(id),
        OperatorId::magnetar(operator, 1, family),
    );
    for input in inputs {
        node = node.with_input(TensorEdgeId::new(*input));
    }
    node.with_output(TensorEdgeId::new(output))
}

/// Two projections of `x`, the first with a bias, and their sum.
fn graph() -> ExecutionGraph {
    let mut graph = ExecutionGraph::new(ExecutionGraphId::new("test"), ExecutionGraphPhase::Decode);
    for node in [
        node("q", "matmul", &["x", "weight.q"], "q.out"),
        node("q_bias", "add", &["q.out", "weight.q.bias"], "q.biased"),
        node("k", "matmul", &["x", "weight.k"], "k.out"),
        node("end", "residual-add", &["q.biased", "k.out"], "y"),
    ] {
        graph = graph.with_node(node);
    }
    for edge in [
        edge("x", &[2, 3]),
        edge("weight.q", &[3, 4]),
        edge("weight.q.bias", &[4]),
        edge("weight.k", &[3, 4]),
        edge("q.out", &[2, 4]),
        edge("q.biased", &[2, 4]),
        edge("k.out", &[2, 4]),
        edge("y", &[2, 4]),
    ] {
        graph = graph.with_edge(edge);
    }
    graph
}

fn targets(names: &[&str]) -> BTreeMap<TensorEdgeId, LowRankWeights> {
    names
        .iter()
        .map(|name| {
            (
                TensorEdgeId::new(format!("weight.{name}")),
                LowRankWeights {
                    down: TensorEdgeId::new(format!("weight.a.{name}.down")),
                    up: TensorEdgeId::new(format!("weight.a.{name}.up")),
                    rank: 2,
                },
            )
        })
        .collect()
}

fn inputs(graph: &ExecutionGraph, node: &str) -> Vec<String> {
    graph.nodes[&ExecutionNodeId::new(node)]
        .inputs
        .iter()
        .map(ToString::to_string)
        .collect()
}

#[test]
fn the_branch_goes_between_the_projection_and_what_reads_it() {
    let base = graph();
    let (adapted, added) = apply_low_rank(&base, "a", &targets(&["q"])).unwrap();
    assert_eq!(added, 3);
    assert_eq!(inputs(&adapted, "q"), ["x", "weight.q"]);
    assert_eq!(inputs(&adapted, "q.adapter-down"), ["x", "weight.a.q.down"]);
    assert_eq!(
        inputs(&adapted, "q.adapter-up"),
        ["q.out.adapter-down", "weight.a.q.up"]
    );
    assert_eq!(
        inputs(&adapted, "q.adapter-sum"),
        ["q.out.base", "q.out.adapter-up"]
    );
    // The bias comes after the sum, as in the model without the adapter.
    assert_eq!(inputs(&adapted, "q_bias"), ["q.out", "weight.q.bias"]);
    assert_eq!(
        adapted.nodes[&ExecutionNodeId::new("q.adapter-sum")].outputs,
        [TensorEdgeId::new("q.out")]
    );
    let shape = |id: &str| {
        adapted.edges[&TensorEdgeId::new(id)]
            .descriptor
            .shape
            .dimensions
            .clone()
    };
    assert_eq!(shape("weight.a.q.down"), [3, 2]);
    assert_eq!(shape("weight.a.q.up"), [2, 4]);
    assert_eq!(shape("q.out.adapter-down"), [2, 2]);
    assert_eq!(shape("q.out.base"), [2, 4]);
    // The other projection is the base graph's.
    assert_eq!(
        adapted.nodes[&ExecutionNodeId::new("k")],
        base.nodes[&ExecutionNodeId::new("k")]
    );
}

#[test]
fn the_graph_gate_accepts_the_branch_and_its_fusion() {
    let base = graph();
    let catalog = initial_operator_catalog();
    let (adapted, _) = apply_low_rank(&base, "a", &targets(&["q", "k"])).unwrap();
    let adapted = publish_rewrite(&base, adapted, &catalog).unwrap();
    let (fused, pairs) = fuse_matmul_residual(&adapted);
    // One per branch. `k`'s base product no longer feeds the last sum.
    assert_eq!(pairs, 2);
    let fused = publish_rewrite(&adapted, fused, &catalog).unwrap();
    let up = &fused.nodes[&ExecutionNodeId::new("q.adapter-up")];
    assert_eq!(up.operator.name(), MATMUL_RESIDUAL_OPERATOR);
    assert_eq!(
        inputs(&fused, "q.adapter-up"),
        ["q.out.adapter-down", "weight.a.q.up", "q.out.base"]
    );
    assert_eq!(up.outputs, [TensorEdgeId::new("q.out")]);
    // The bias is not folded into the base product: the sum is in between.
    let is_weight = |edge: &TensorEdgeId| edge.as_str().starts_with("weight.");
    assert_eq!(fuse_matmul_bias(&fused, is_weight).1, 0);
}

#[test]
fn each_adapter_has_its_own_graph() {
    let base = graph();
    let adapt = |set: &str| apply_low_rank(&base, set, &targets(&["q"])).unwrap().0;
    assert_eq!(adapt("a").adapter.active_adapter_set.as_deref(), Some("a"));
    assert_ne!(adapt("a"), adapt("b"));
    assert_ne!(adapt("a"), base);
}

#[test]
fn a_weight_that_two_projections_read_is_adapted_at_both() {
    let mut base = graph();
    base.nodes
        .get_mut(&ExecutionNodeId::new("k"))
        .unwrap()
        .inputs[1] = TensorEdgeId::new("weight.q");
    let (adapted, added) = apply_low_rank(&base, "a", &targets(&["q"])).unwrap();
    assert_eq!(added, 6);
    let down = &adapted.edges[&TensorEdgeId::new("weight.a.q.down")];
    assert_eq!(
        down.consumers,
        BTreeSet::from([
            ExecutionNodeId::new("k.adapter-down"),
            ExecutionNodeId::new("q.adapter-down")
        ])
    );
}

/// Values a session keeps are the adapted ones.
#[test]
fn the_history_mark_stays_on_the_sum() {
    let mut base = graph();
    let out = TensorEdgeId::new("q.out");
    let history = GraphKvCacheMetadata {
        cache_id: "layer0.values".into(),
        behavior: GraphKvCacheBehavior::Output,
        compatibility_key: "kv".into(),
        paged: false,
    };
    base.edges.get_mut(&out).unwrap().kv_cache = Some(history.clone());
    let (adapted, _) = apply_low_rank(&base, "a", &targets(&["q"])).unwrap();
    let kept: Vec<_> = adapted
        .edges
        .values()
        .filter(|edge| edge.kv_cache.is_some())
        .collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].id, out);
    assert_eq!(kept[0].kv_cache, Some(history));
    let sum = &adapted.nodes[&ExecutionNodeId::new("q.adapter-sum")];
    assert_eq!(sum.outputs, [out]);
}

#[test]
fn an_adapter_that_the_graph_cannot_take_whole_is_refused() {
    let refusal = |graph: &ExecutionGraph, names: &[&str]| {
        apply_low_rank(graph, "a", &targets(names)).unwrap_err()
    };
    assert_eq!(
        refusal(&graph(), &["q", "absent"]),
        LowRankRefusal::TargetNotRead {
            weight: TensorEdgeId::new("weight.absent")
        }
    );
    // A bias is read by an addition.
    assert_eq!(
        refusal(&graph(), &["q.bias"]),
        LowRankRefusal::TargetReadOtherwise {
            weight: TensorEdgeId::new("weight.q.bias"),
            node: ExecutionNodeId::new("q_bias"),
        }
    );
    let unsupported = LowRankRefusal::ProjectionUnsupported {
        node: ExecutionNodeId::new("q"),
    };
    for attribute in ["transpose_a", "transpose_b"] {
        let mut transposed = graph();
        transposed
            .nodes
            .get_mut(&ExecutionNodeId::new("q"))
            .unwrap()
            .attributes
            .insert(attribute.into(), OperatorAttributeValue::Boolean(true));
        assert_eq!(refusal(&transposed, &["q"]), unsupported);
    }
    let mut aliased = graph();
    aliased
        .edges
        .get_mut(&TensorEdgeId::new("q.out"))
        .unwrap()
        .aliasing = TensorAliasing::MayAlias(TensorEdgeId::new("x"));
    assert_eq!(refusal(&aliased, &["q"]), unsupported);
    let (adapted, _) = apply_low_rank(&graph(), "a", &targets(&["q"])).unwrap();
    assert_eq!(
        refusal(&adapted, &["q"]),
        LowRankRefusal::IdentityTaken {
            id: "q.adapter-down".into()
        }
    );
}
