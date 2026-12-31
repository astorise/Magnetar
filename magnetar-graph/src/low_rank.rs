//! Low-rank adapters over Component-built execution graphs
//! (`multiplex-models-and-lora-adapters` F06).
//!
//! An adapted projection computes `x W + (x D) U`: `W` is the base weight,
//! `D` (`[inputs, rank]`) and `U` (`[rank, outputs]`) are the adapter's, `U`
//! already multiplied by the adapter's scale. The base weight is read as it
//! is, so any number of adapters share it.
//!
//! The rewrite uses only Operators a Provider already runs for the base
//! model: two `matmul`s and one `residual-add`. The base projection writes a
//! new edge and the sum takes over its former output edge, so every node after
//! it, and every resource identity, is unchanged. `matmul-residual`
//! (`graph_fusion`) then folds the second product and the sum.

use std::collections::{BTreeMap, BTreeSet};

use crate::execution_graph::{
    ExecutionGraph, ExecutionNode, ExecutionNodeId, TensorAliasing, TensorEdge, TensorEdgeId,
};
use crate::graph_passes::sync_topology;
use crate::operator::{OperatorAttributeValue, OperatorFamily, OperatorId};
use crate::{ShapeDescriptor, TENSOR_PARALLEL_ATTRIBUTE};

/// The two adapter weights that go beside one base weight.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LowRankWeights {
    /// `[inputs, rank]`.
    pub down: TensorEdgeId,
    /// `[rank, outputs]`, scaled.
    pub up: TensorEdgeId,
    pub rank: u64,
}

/// Why a graph cannot take an adapter. Nothing of it is applied then: an
/// adapter whose targets are only partly rewritten is another model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LowRankRefusal {
    /// No plain `matmul` of the graph reads this base weight on its right.
    TargetNotRead { weight: TensorEdgeId },
    /// The base weight is also read by a node that cannot take the adapter.
    TargetReadOtherwise {
        weight: TensorEdgeId,
        node: ExecutionNodeId,
    },
    /// The projection transposes an operand, is split across Devices, or
    /// writes a tensor that is aliased or not a matrix.
    ProjectionUnsupported { node: ExecutionNodeId },
    /// The rewrite would reuse an identity that the graph already has.
    IdentityTaken { id: String },
}

impl std::fmt::Display for LowRankRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TargetNotRead { weight } => {
                write!(f, "no projection of the graph reads the weight '{weight}'")
            }
            Self::TargetReadOtherwise { weight, node } => write!(
                f,
                "the node '{node}' reads the weight '{weight}' and cannot take an adapter"
            ),
            Self::ProjectionUnsupported { node } => {
                write!(f, "the projection '{node}' cannot take an adapter")
            }
            Self::IdentityTaken { id } => write!(f, "the graph already has '{id}'"),
        }
    }
}

impl std::error::Error for LowRankRefusal {}

/// `graph` with the adapter's branch beside every `matmul` that reads one of
/// the base weights of `targets`, and the number of nodes added. The graph
/// records `adapter_set`, so its fingerprint differs from the base graph's
/// and from any other adapter's.
pub fn apply_low_rank(
    graph: &ExecutionGraph,
    adapter_set: &str,
    targets: &BTreeMap<TensorEdgeId, LowRankWeights>,
) -> Result<(ExecutionGraph, usize), LowRankRefusal> {
    let mut unread: BTreeSet<&TensorEdgeId> = targets.keys().collect();
    let mut adapted = graph.clone();
    adapted.adapter.active_adapter_set = Some(adapter_set.to_owned());
    let mut added = 0;
    for (node_id, node) in &graph.nodes {
        for (position, input) in node.inputs.iter().enumerate() {
            let Some(weights) = targets.get(input) else {
                continue;
            };
            if node.operator.name() != "matmul" || position != 1 || node.inputs.len() != 2 {
                return Err(LowRankRefusal::TargetReadOtherwise {
                    weight: input.clone(),
                    node: node_id.clone(),
                });
            }
            unread.remove(input);
            add_branch(graph, &mut adapted, node, weights)?;
            added += 3;
        }
    }
    match unread.first() {
        Some(weight) => Err(LowRankRefusal::TargetNotRead {
            weight: (*weight).clone(),
        }),
        None => {
            sync_topology(&mut adapted);
            Ok((adapted, added))
        }
    }
}

/// Adds the branch of `projection`: `x D`, then `(x D) U`, then the sum.
fn add_branch(
    graph: &ExecutionGraph,
    adapted: &mut ExecutionGraph,
    projection: &ExecutionNode,
    weights: &LowRankWeights,
) -> Result<(), LowRankRefusal> {
    let unsupported = || LowRankRefusal::ProjectionUnsupported {
        node: projection.id.clone(),
    };
    let [input_id, weight_id] = projection.inputs.as_slice() else {
        return Err(unsupported());
    };
    let [output_id] = projection.outputs.as_slice() else {
        return Err(unsupported());
    };
    let (Some(input), Some(weight), Some(output)) = (
        graph.edges.get(input_id),
        graph.edges.get(weight_id),
        graph.edges.get(output_id),
    ) else {
        return Err(unsupported());
    };
    let transposed = |name: &str| {
        matches!(
            projection.attributes.get(name),
            Some(OperatorAttributeValue::Boolean(true))
        )
    };
    let split = matches!(
        projection.attributes.get(TENSOR_PARALLEL_ATTRIBUTE),
        Some(OperatorAttributeValue::String(kind)) if kind == "row"
    );
    let ([rows, _], [inputs, outputs]) = (
        input.descriptor.shape.dimensions.as_slice(),
        weight.descriptor.shape.dimensions.as_slice(),
    ) else {
        return Err(unsupported());
    };
    if transposed("transpose_a")
        || transposed("transpose_b")
        || split
        || output.aliasing != TensorAliasing::None
        || output.kv_cache.is_some()
        || output.prefix_cache.is_some()
        || output.recurrent_state.is_some()
    {
        return Err(unsupported());
    }

    let node_id = |suffix: &str| ExecutionNodeId::new(format!("{}.{suffix}", projection.id));
    let edge_id = |suffix: &str| TensorEdgeId::new(format!("{output_id}.{suffix}"));
    let (down_node, up_node, sum_node) = (
        node_id("adapter-down"),
        node_id("adapter-up"),
        node_id("adapter-sum"),
    );
    let (base_edge, down_edge, up_edge) = (
        edge_id("base"),
        edge_id("adapter-down"),
        edge_id("adapter-up"),
    );

    let product = |id: &ExecutionNodeId, left: &TensorEdgeId, right, result: &TensorEdgeId| {
        let mut node = ExecutionNode::new(id.clone(), projection.operator.clone())
            .with_input(left.clone())
            .with_input(right)
            .with_output(result.clone());
        node.attributes = projection.attributes.clone();
        node.attributes.remove(TENSOR_PARALLEL_ATTRIBUTE);
        node.resource_affinity = projection.resource_affinity.clone();
        node
    };
    let mut sum = ExecutionNode::new(
        sum_node.clone(),
        OperatorId::magnetar("residual-add", 1, OperatorFamily::Tensor),
    )
    .with_input(base_edge.clone())
    .with_input(up_edge.clone())
    .with_output(output_id.clone());
    sum.resource_affinity = projection.resource_affinity.clone();

    let computed = |id: &TensorEdgeId, columns: Option<u64>, producer, consumer| {
        let mut edge = output.clone();
        edge.id = id.clone();
        edge.logical_tensor_id = id.as_str().into();
        if let Some(columns) = columns {
            edge.descriptor.shape = ShapeDescriptor::new([*rows, columns]);
        }
        edge.producer = Some(producer);
        edge.consumers = BTreeSet::from([consumer]);
        edge
    };
    let stored = |id: &TensorEdgeId, shape: [u64; 2], consumer: &ExecutionNodeId| {
        let mut edge = TensorEdge::new(id.clone(), input.descriptor.clone());
        edge.descriptor.shape = ShapeDescriptor::new(shape);
        edge.memory_class = weight.memory_class.clone();
        edge.residency = weight.residency.clone();
        edge.affinity = weight.affinity.clone();
        edge.mutability = weight.mutability.clone();
        edge.lifetime = weight.lifetime.clone();
        edge.consumers = BTreeSet::from([consumer.clone()]);
        edge
    };
    let edges = [
        computed(&base_edge, None, projection.id.clone(), sum_node.clone()),
        computed(
            &down_edge,
            Some(weights.rank),
            down_node.clone(),
            up_node.clone(),
        ),
        computed(&up_edge, None, up_node.clone(), sum_node.clone()),
    ];
    let nodes = [
        product(&down_node, input_id, weights.down.clone(), &down_edge),
        product(&up_node, &down_edge, weights.up.clone(), &up_edge),
        sum,
    ];
    for edge in edges {
        if adapted.edges.contains_key(&edge.id) {
            return Err(LowRankRefusal::IdentityTaken {
                id: edge.id.to_string(),
            });
        }
        adapted.edges.insert(edge.id.clone(), edge);
    }
    for (id, shape, consumer) in [
        (&weights.down, [*inputs, weights.rank], &down_node),
        (&weights.up, [weights.rank, *outputs], &up_node),
    ] {
        // A weight that several projections read has one pair for them all.
        adapted
            .edges
            .entry(id.clone())
            .or_insert_with(|| stored(id, shape, consumer));
    }
    for node in nodes {
        if adapted.nodes.contains_key(&node.id) {
            return Err(LowRankRefusal::IdentityTaken {
                id: node.id.to_string(),
            });
        }
        adapted.nodes.insert(node.id.clone(), node);
    }
    if let Some(base) = adapted.nodes.get_mut(&projection.id) {
        base.outputs = vec![base_edge];
    }
    Ok(())
}

#[cfg(test)]
mod tests;
