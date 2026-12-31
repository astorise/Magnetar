//! Validated graph optimization passes (`cache-and-optimize-prepared-graphs`
//! C03): constant folding and dead computation removal over Runtime
//! Execution Graphs, published only through a validation gate.
//!
//! A pass never edits the graph it was given. It builds a candidate, and
//! [`validate_candidate`] compares that candidate with the original before
//! anything is published:
//!
//! - the candidate is a valid Execution Graph under the Operator catalog;
//! - every in-place write (a `kv-write`, or a node reading or writing an
//!   aliased tensor) survives with the same operator, inputs, outputs and
//!   attributes;
//! - every edge carrying KV, prefix, recurrent or aliasing metadata survives
//!   with that metadata unchanged and is still produced by some node, so a
//!   fusion may move a KV-writing edge to a different producer;
//! - every graph output and every caller-named root survives with the same
//!   descriptor, produced either by a node or as a folded constant;
//! - every surviving edge keeps its descriptor, and every constant value
//!   matches the shape of its edge;
//! - no node's declared output dtype, layout or shape disagrees with its
//!   inputs ([`check_propagation`]), unless the node computes what the
//!   original chain computes for that output.
//!
//! Only a candidate that passes all of these is returned, so no partial or
//! unvalidated optimized graph is ever published. A fusion pass that keeps
//! its output edges and KV nodes passes the same gate; see
//! [`validate_candidate`] for the full rule set.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

mod propagation;

use propagation::{Described, computed_outputs};

pub use propagation::{Propagation, check_propagation};

use crate::OperatorCatalog;
use crate::execution_graph::{
    ExecutionGraph, ExecutionNode, ExecutionNodeId, GraphError, TensorAliasing, TensorEdge,
    TensorEdgeId, topological_order,
};

/// The Operator that writes rows into a KV history store in place.
pub const KV_WRITE_OPERATOR: &str = "kv-write";

/// A value known at optimization time: a bound weight or a folded result.
/// Its element count always equals the product of its shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstantValue {
    shape: Vec<u64>,
    values: Vec<f32>,
}

impl ConstantValue {
    /// A constant of `shape` holding `values` in row-major order, or `None`
    /// when the element count does not match the shape.
    pub fn new(shape: Vec<u64>, values: Vec<f32>) -> Option<Self> {
        (element_count(&shape) == Some(values.len() as u64)).then_some(Self { shape, values })
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

fn element_count(shape: &[u64]) -> Option<u64> {
    shape
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
}

/// Computes a node's output from its constant inputs, or `None` when the
/// node has no constant evaluation. The result must match the output
/// edge's shape, or the fold is skipped.
pub type ConstantEvaluator<'a> =
    dyn Fn(&ExecutionNode, &[&ConstantValue]) -> Option<ConstantValue> + 'a;

/// A graph after the pipeline, with the constants its folding established.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizedGraph {
    pub graph: ExecutionGraph,
    pub constants: BTreeMap<TensorEdgeId, ConstantValue>,
    /// Nodes replaced by a folded constant.
    pub folded_nodes: usize,
    /// Nodes that no root, side effect or live node needed.
    pub removed_nodes: usize,
    /// Nodes of `graph` whose Operator has no propagation rule.
    pub unchecked_nodes: usize,
}

/// Why a candidate graph was not published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphPassRejection {
    /// The candidate is not a valid Execution Graph under the catalog.
    Invalid(String),
    /// An in-place write of the original graph is absent from the
    /// candidate.
    SideEffectDropped { node: ExecutionNodeId },
    /// An in-place write of the original graph changed its operator,
    /// inputs, outputs or attributes.
    SideEffectChanged { node: ExecutionNodeId },
    /// An edge carrying KV, prefix or recurrent metadata was removed,
    /// changed or re-produced.
    KvStateChanged { edge: TensorEdgeId },
    /// An edge carrying aliasing metadata was removed or its aliasing or
    /// other ownership metadata changed.
    AliasingChanged { edge: TensorEdgeId },
    /// A graph output or root was removed, or is no longer produced.
    OutputChanged { edge: TensorEdgeId },
    /// A surviving edge changed its tensor descriptor.
    DescriptorChanged { edge: TensorEdgeId },
    /// A constant is not on a produced-free edge of its declared shape.
    ConstantInvalid { edge: TensorEdgeId },
    /// A node's declared outputs no longer agree with its inputs.
    PropagationMismatch {
        node: ExecutionNodeId,
        reason: String,
    },
}

impl fmt::Display for GraphPassRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "candidate graph is invalid: {reason}"),
            Self::SideEffectDropped { node } => {
                write!(f, "candidate drops side-effecting node '{node}'")
            }
            Self::SideEffectChanged { node } => {
                write!(f, "candidate changes side-effecting node '{node}'")
            }
            Self::KvStateChanged { edge } => {
                write!(f, "candidate changes KV or recurrent state edge '{edge}'")
            }
            Self::AliasingChanged { edge } => write!(f, "candidate changes aliasing of '{edge}'"),
            Self::OutputChanged { edge } => write!(f, "candidate no longer produces '{edge}'"),
            Self::DescriptorChanged { edge } => {
                write!(f, "candidate changes the descriptor of '{edge}'")
            }
            Self::ConstantInvalid { edge } => {
                write!(f, "constant for '{edge}' does not match its edge")
            }
            Self::PropagationMismatch { node, reason } => {
                write!(f, "candidate node '{node}' does not propagate: {reason}")
            }
        }
    }
}

impl Error for GraphPassRejection {}

/// Whether `node` must survive optimization unchanged: it writes KV or
/// recurrent state, prefix-cache metadata or an aliased tensor.
fn is_side_effecting(node: &ExecutionNode, graph: &ExecutionGraph) -> bool {
    node.operator.name() == KV_WRITE_OPERATOR
        || node
            .inputs
            .iter()
            .chain(&node.outputs)
            .any(|edge| graph.edges.get(edge).is_some_and(carries_side_effects))
}

/// Whether `node` writes in place: a `kv-write`, or a node reading or
/// writing an aliased tensor. Such a node keeps its exact identity under
/// optimization. A node that only produces or consumes KV, prefix or
/// recurrent metadata may be fused, as long as those edges stay produced.
fn is_in_place_write(node: &ExecutionNode, graph: &ExecutionGraph) -> bool {
    node.operator.name() == KV_WRITE_OPERATOR
        || node.inputs.iter().chain(&node.outputs).any(|edge| {
            graph
                .edges
                .get(edge)
                .is_some_and(|edge| edge.aliasing != TensorAliasing::None)
        })
}

fn carries_side_effects(edge: &TensorEdge) -> bool {
    edge.kv_cache.is_some()
        || edge.prefix_cache.is_some()
        || edge.recurrent_state.is_some()
        || edge.aliasing != TensorAliasing::None
}

/// Each edge's producing node, from the nodes' outputs (the authoritative
/// topology).
fn producers_by_edge(graph: &ExecutionGraph) -> BTreeMap<&TensorEdgeId, &ExecutionNodeId> {
    let mut producers = BTreeMap::new();
    for (node_id, node) in &graph.nodes {
        for output in &node.outputs {
            producers.insert(output, node_id);
        }
    }
    producers
}

/// Rewrites every edge's producer and consumer metadata from the nodes'
/// inputs and outputs, so the topology stays consistent after a pass.
pub(crate) fn sync_topology(graph: &mut ExecutionGraph) {
    let mut producers: BTreeMap<TensorEdgeId, ExecutionNodeId> = BTreeMap::new();
    let mut consumers: BTreeMap<TensorEdgeId, BTreeSet<ExecutionNodeId>> = BTreeMap::new();
    for (node_id, node) in &graph.nodes {
        for output in &node.outputs {
            producers.insert(output.clone(), node_id.clone());
        }
        for input in &node.inputs {
            consumers
                .entry(input.clone())
                .or_default()
                .insert(node_id.clone());
        }
    }
    for (edge_id, edge) in &mut graph.edges {
        if edge.producer.is_some() {
            edge.producer = producers.get(edge_id).cloned();
        }
        if !edge.consumers.is_empty() {
            edge.consumers = consumers.get(edge_id).cloned().unwrap_or_default();
        }
    }
}

/// Replaces every node whose inputs are all constants, has one output, is
/// not side-effecting and whose evaluation matches its output edge's shape
/// with that output as a constant. Returns the rewritten graph, the
/// constants (the given ones plus the folded results) and how many nodes
/// were folded.
pub fn fold_constants(
    graph: &ExecutionGraph,
    constants: &BTreeMap<TensorEdgeId, ConstantValue>,
    evaluate: &ConstantEvaluator<'_>,
) -> Result<(ExecutionGraph, BTreeMap<TensorEdgeId, ConstantValue>, usize), GraphError> {
    let order = topological_order(graph)?;
    let mut folded = graph.clone();
    let mut values = constants.clone();
    let mut count = 0;
    for node_id in order {
        let node = folded.nodes[&node_id].clone();
        if node.outputs.len() != 1 || is_side_effecting(&node, &folded) {
            continue;
        }
        let output = &node.outputs[0];
        let Some(output_edge) = folded.edges.get(output) else {
            continue;
        };
        let expected_shape = &output_edge.descriptor.shape.dimensions;
        let inputs: Option<Vec<&ConstantValue>> =
            node.inputs.iter().map(|input| values.get(input)).collect();
        let Some(inputs) = inputs else {
            continue;
        };
        let Some(value) = evaluate(&node, &inputs) else {
            continue;
        };
        if value.shape() != expected_shape.as_slice() {
            continue;
        }
        folded.nodes.remove(&node_id);
        for input in &node.inputs {
            if let Some(edge) = folded.edges.get_mut(input) {
                edge.consumers.remove(&node_id);
            }
        }
        values.insert(output.clone(), value);
        count += 1;
    }
    sync_topology(&mut folded);
    Ok((folded, values, count))
}

/// Removes every node that no root, side-effecting node or live node
/// needs, together with the edges it alone produced. Edges that are only
/// read (graph inputs and weights) are kept. Returns the rewritten graph
/// and how many nodes were removed.
///
/// Assumption: a node is live only as a root's producer or as side-effecting
/// (`kv-write`, or touching KV, prefix, recurrent or aliased metadata). A node
/// with no outputs is never a producer, so it is removed unless it is one of
/// those. The Operator catalog has no Operator without outputs
/// (`the_catalog_has_no_operator_without_outputs` in `graph_passes/tests.rs`).
/// Adding one needs a side-effect flag in the catalog before this pass runs.
pub fn remove_dead_computation(
    graph: &ExecutionGraph,
    roots: &BTreeSet<TensorEdgeId>,
) -> (ExecutionGraph, usize) {
    let producers = producers_by_edge(graph);
    let mut live: BTreeSet<ExecutionNodeId> = BTreeSet::new();
    let mut pending: Vec<TensorEdgeId> = roots.iter().cloned().collect();
    for (node_id, node) in &graph.nodes {
        if is_side_effecting(node, graph) {
            live.insert(node_id.clone());
            pending.extend(node.inputs.iter().chain(&node.outputs).cloned());
        }
    }
    while let Some(edge) = pending.pop() {
        let Some(producer) = producers.get(&edge) else {
            continue;
        };
        if live.insert((*producer).clone()) {
            pending.extend(graph.nodes[*producer].inputs.iter().cloned());
        }
    }
    let dead: Vec<ExecutionNodeId> = graph
        .nodes
        .keys()
        .filter(|node_id| !live.contains(*node_id))
        .cloned()
        .collect();
    let removed = dead.len();
    let mut pruned = graph.clone();
    for node_id in dead {
        let node = pruned
            .nodes
            .remove(&node_id)
            .expect("each dead node is a graph node");
        for output in &node.outputs {
            pruned.edges.remove(output);
        }
        for input in &node.inputs {
            if let Some(edge) = pruned.edges.get_mut(input) {
                edge.consumers.remove(&node_id);
            }
        }
    }
    sync_topology(&mut pruned);
    (pruned, removed)
}

/// Checks a candidate against the original graph; see the module
/// documentation for the rules. `roots` are the edges the caller needs in
/// the result: each must still exist with its descriptor and be produced
/// (or be a constant). Dead computation removal keeps exactly these.
pub fn validate_candidate(
    original: &ExecutionGraph,
    candidate: &ExecutionGraph,
    candidate_constants: &BTreeMap<TensorEdgeId, ConstantValue>,
    roots: &BTreeSet<TensorEdgeId>,
    catalog: &OperatorCatalog,
) -> Result<(), GraphPassRejection> {
    candidate
        .validate(catalog)
        .map_err(|error| GraphPassRejection::Invalid(error.to_string()))?;

    let candidate_producers = producers_by_edge(candidate);
    for (edge_id, value) in candidate_constants {
        let Some(edge) = candidate.edges.get(edge_id) else {
            return Err(GraphPassRejection::ConstantInvalid {
                edge: edge_id.clone(),
            });
        };
        let matches = !candidate_producers.contains_key(edge_id)
            && value.shape() == edge.descriptor.shape.dimensions.as_slice()
            && element_count(value.shape()) == Some(value.values().len() as u64);
        if !matches {
            return Err(GraphPassRejection::ConstantInvalid {
                edge: edge_id.clone(),
            });
        }
    }

    for (node_id, node) in &original.nodes {
        if !is_in_place_write(node, original) {
            continue;
        }
        match candidate.nodes.get(node_id) {
            None => {
                return Err(GraphPassRejection::SideEffectDropped {
                    node: node_id.clone(),
                });
            }
            Some(kept)
                if kept.operator != node.operator
                    || kept.inputs != node.inputs
                    || kept.outputs != node.outputs
                    || kept.attributes != node.attributes =>
            {
                return Err(GraphPassRejection::SideEffectChanged {
                    node: node_id.clone(),
                });
            }
            Some(_) => {}
        }
    }

    let original_producers = producers_by_edge(original);
    for (edge_id, edge) in &original.edges {
        let kept = candidate.edges.get(edge_id);
        if carries_side_effects(edge) {
            let Some(kept) = kept else {
                return Err(if edge.aliasing != TensorAliasing::None {
                    GraphPassRejection::AliasingChanged {
                        edge: edge_id.clone(),
                    }
                } else {
                    GraphPassRejection::KvStateChanged {
                        edge: edge_id.clone(),
                    }
                });
            };
            if kept.kv_cache != edge.kv_cache
                || kept.prefix_cache != edge.prefix_cache
                || kept.recurrent_state != edge.recurrent_state
            {
                return Err(GraphPassRejection::KvStateChanged {
                    edge: edge_id.clone(),
                });
            }
            if kept.aliasing != edge.aliasing
                || kept.mutability != edge.mutability
                || kept.memory_class != edge.memory_class
                || kept.residency != edge.residency
            {
                return Err(GraphPassRejection::AliasingChanged {
                    edge: edge_id.clone(),
                });
            }
            // The state is still written, by whichever node now produces it.
            if original_producers.contains_key(edge_id)
                && !candidate_producers.contains_key(edge_id)
            {
                return Err(GraphPassRejection::KvStateChanged {
                    edge: edge_id.clone(),
                });
            }
        }
        if roots.contains(edge_id) {
            let Some(kept) = kept else {
                return Err(GraphPassRejection::OutputChanged {
                    edge: edge_id.clone(),
                });
            };
            if !candidate_producers.contains_key(edge_id)
                && !candidate_constants.contains_key(edge_id)
            {
                return Err(GraphPassRejection::OutputChanged {
                    edge: edge_id.clone(),
                });
            }
            if kept.descriptor != edge.descriptor {
                return Err(GraphPassRejection::DescriptorChanged {
                    edge: edge_id.clone(),
                });
            }
        }
        if let Some(kept) = kept
            && kept.descriptor != edge.descriptor
        {
            return Err(GraphPassRejection::DescriptorChanged {
                edge: edge_id.clone(),
            });
        }
    }

    for (node_id, node) in &candidate.nodes {
        if let Propagation::Disagrees(reason) = check_propagation(candidate, node)
            && !computes_what_original_does(original, candidate, node)
        {
            return Err(GraphPassRejection::PropagationMismatch {
                node: node_id.clone(),
                reason,
            });
        }
    }
    Ok(())
}

/// What the chain of `original` computes for each edge it produces, over the
/// edges `candidate` keeps: a node reads the declared descriptor of a kept or
/// unproduced edge, and the computed one of an intermediate that `candidate`
/// removed. Empty when `original` has no execution order.
fn computed_in_original(
    original: &ExecutionGraph,
    candidate: &ExecutionGraph,
) -> BTreeMap<TensorEdgeId, Described> {
    let mut computed: BTreeMap<TensorEdgeId, Described> = BTreeMap::new();
    let declared = |edge: &TensorEdgeId| {
        original
            .edges
            .get(edge)
            .map(|edge| Described::from(&edge.descriptor))
    };
    // A topological order, so a cycle ends here instead of being followed.
    for node_id in topological_order(original).unwrap_or_default() {
        let node = &original.nodes[&node_id];
        let inputs: Option<Vec<Described>> = node
            .inputs
            .iter()
            .map(|input| match computed.get(input) {
                Some(value) if !candidate.edges.contains_key(input) => Some(value.clone()),
                _ => declared(input),
            })
            .collect();
        let outputs: Option<Vec<Described>> = node.outputs.iter().map(declared).collect();
        let (Some(inputs), Some(outputs)) = (inputs, outputs) else {
            continue;
        };
        let values = computed_outputs(node, &inputs, outputs);
        computed.extend(node.outputs.iter().cloned().zip(values));
    }
    computed
}

/// Whether `node` of `candidate` computes, for each of its outputs, what
/// `original` computes there. A disagreement with the declared descriptor is
/// then the original's own, not one the pass introduced.
fn computes_what_original_does(
    original: &ExecutionGraph,
    candidate: &ExecutionGraph,
    node: &ExecutionNode,
) -> bool {
    let described = |edges: &[TensorEdgeId]| {
        edges
            .iter()
            .map(|edge| {
                candidate
                    .edges
                    .get(edge)
                    .map(|edge| Described::from(&edge.descriptor))
            })
            .collect::<Option<Vec<_>>>()
    };
    let (Some(inputs), Some(outputs)) = (described(&node.inputs), described(&node.outputs)) else {
        return false;
    };
    let expected = computed_in_original(original, candidate);
    node.outputs
        .iter()
        .zip(computed_outputs(node, &inputs, outputs))
        .all(|(edge, value)| expected.get(edge) == Some(&value))
}

/// The edges no node reads and some node produces: the outputs of a graph.
fn terminal_edges(graph: &ExecutionGraph) -> BTreeSet<TensorEdgeId> {
    let read: BTreeSet<&TensorEdgeId> =
        graph.nodes.values().flat_map(|node| &node.inputs).collect();
    producers_by_edge(graph)
        .keys()
        .filter(|edge| !read.contains(*edge))
        .map(|edge| (*edge).clone())
        .collect()
}

/// Runs constant folding, then dead computation removal, and publishes the
/// result only if [`validate_candidate`] accepts it. On rejection the caller
/// keeps its original graph; nothing partial is returned.
pub fn optimize_graph(
    graph: &ExecutionGraph,
    constants: &BTreeMap<TensorEdgeId, ConstantValue>,
    roots: &BTreeSet<TensorEdgeId>,
    evaluate: &ConstantEvaluator<'_>,
    catalog: &OperatorCatalog,
) -> Result<OptimizedGraph, GraphPassRejection> {
    let (folded, folded_constants, folded_nodes) = fold_constants(graph, constants, evaluate)
        .map_err(|error| GraphPassRejection::Invalid(error.to_string()))?;
    let (mut pruned, removed_nodes) = remove_dead_computation(&folded, roots);
    let mut values = folded_constants;
    values.retain(|edge, _| pruned.edges.contains_key(edge));
    sync_topology(&mut pruned);
    validate_candidate(graph, &pruned, &values, roots, catalog)?;
    let unchecked_nodes = pruned
        .nodes
        .values()
        .filter(|node| check_propagation(&pruned, node) == Propagation::Unchecked)
        .count();
    Ok(OptimizedGraph {
        unchecked_nodes,
        graph: pruned,
        constants: values,
        folded_nodes,
        removed_nodes,
    })
}

/// Gates a graph rewritten by a pass that folds no constants (such as the
/// fusion passes of `graph_fusion`): the candidate is returned only if it
/// passes [`validate_candidate`]. Every output of `original` is protected,
/// since a rewrite has no roots of its own.
pub fn publish_rewrite(
    original: &ExecutionGraph,
    candidate: ExecutionGraph,
    catalog: &OperatorCatalog,
) -> Result<ExecutionGraph, GraphPassRejection> {
    validate_candidate(
        original,
        &candidate,
        &BTreeMap::new(),
        &terminal_edges(original),
        catalog,
    )?;
    Ok(candidate)
}

#[cfg(test)]
mod tests;
