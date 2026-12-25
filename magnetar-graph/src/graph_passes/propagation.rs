//! Type, layout and shape propagation (`cache-and-optimize-prepared-graphs`
//! C03): whether a node's declared outputs agree with what its Operator
//! implies from its inputs.
//!
//! Graph validation already checks, per tensor, the Operator's dtype and
//! layout contracts, and the shapes its `ShapeRule` states. It relates no
//! output dtype or layout to an input, and gives `ShapeRule::Any` Operators
//! and matmul no output shape. Only that missing part is here. An Operator
//! without a rule is unchecked, never refused.

use crate::execution_graph::{ExecutionGraph, ExecutionNode};
use crate::operator::{OperatorAttributeValue, layout_kind};
use crate::{DTypeDescriptor, TensorDescriptor};

/// What the propagation rule of one node says about its declared outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Propagation {
    Agrees,
    Disagrees(String),
    /// No rule for the Operator.
    Unchecked,
}

/// Checks `node`'s declared outputs against its inputs in `graph`.
pub fn check_propagation(graph: &ExecutionGraph, node: &ExecutionNode) -> Propagation {
    let descriptors = |edges: &[crate::execution_graph::TensorEdgeId]| {
        edges
            .iter()
            .map(|edge| graph.edges.get(edge).map(|edge| &edge.descriptor))
            .collect::<Option<Vec<_>>>()
    };
    let (Some(inputs), Some(outputs)) = (descriptors(&node.inputs), descriptors(&node.outputs))
    else {
        return Propagation::Unchecked;
    };
    // The input whose dtype and layout the outputs take.
    let source = match node.operator.name() {
        // The gathered rows come from the table, not from the indices.
        "embedding" => 1,
        "matmul" | "matmul-bias" | "matmul-residual" | "gated-matmul" | "silu-mul" | "add"
        | "residual-add" | "mul" | "row-scale" | "rmsnorm" | "layernorm" | "affine-layernorm"
        | "rope" | "softmax" | "activation" | "gelu" | "gelu-exact" | "silu" | "l2-normalize"
        | "add-scalar" | "remainder-scalar" | "geodesic-residual" | "concat" | "split"
        | "moe-experts" | "dtype-conversion" | "layout-conversion" => 0,
        _ => return Propagation::Unchecked,
    };
    let Some(&source) = inputs.get(source) else {
        return Propagation::Unchecked;
    };

    // The two conversions state their result in an attribute.
    let dtype = match (node.operator.name(), node.attributes.get("dtype")) {
        ("dtype-conversion", Some(OperatorAttributeValue::DType(dtype))) => {
            DTypeDescriptor::portable(*dtype)
        }
        _ => source.dtype.clone(),
    };
    let layout = match (node.operator.name(), node.attributes.get("layout")) {
        ("layout-conversion", Some(OperatorAttributeValue::Layout(layout))) => *layout,
        _ => layout_kind(&source.layout),
    };
    for output in &outputs {
        if output.dtype != dtype {
            return Propagation::Disagrees(format!(
                "output dtype is {:?}, the inputs imply {dtype:?}",
                output.dtype
            ));
        }
        if layout_kind(&output.layout) != layout {
            return Propagation::Disagrees(format!(
                "output layout is {:?}, the inputs imply {layout:?}",
                layout_kind(&output.layout)
            ));
        }
    }

    match (expected_shape(node, &inputs), outputs.first()) {
        (Some(expected), Some(output)) if output.shape.dimensions != expected => {
            Propagation::Disagrees(format!(
                "output shape is {:?}, the inputs imply {expected:?}",
                output.shape.dimensions
            ))
        }
        _ => Propagation::Agrees,
    }
}

/// The output shape of the Operators whose `ShapeRule` does not state it.
/// `None` where graph validation already states it, or where the inputs are
/// not of the ranks the rule covers.
fn expected_shape(node: &ExecutionNode, inputs: &[&TensorDescriptor]) -> Option<Vec<u64>> {
    let shape = |index: usize| {
        inputs
            .get(index)
            .map(|input| input.shape.dimensions.as_slice())
    };
    // A rank-2 matmul operand as `(rows, columns)`, transposed on request.
    let matrix = |index: usize, transpose: &str| {
        let &[rows, columns] = shape(index)? else {
            return None;
        };
        Some(match node.attributes.get(transpose) {
            Some(OperatorAttributeValue::Boolean(true)) => (columns, rows),
            _ => (rows, columns),
        })
    };
    let product = |right: usize| {
        let (rows, _) = matrix(0, "transpose_a")?;
        let (_, columns) = matrix(right, "transpose_b")?;
        Some(vec![rows, columns])
    };
    match node.operator.name() {
        "matmul" | "matmul-bias" | "matmul-residual" => product(1),
        // `silu(matmul(a, gate)) * matmul(a, up)`.
        "gated-matmul" => product(2),
        "embedding" => match (shape(0)?, shape(1)?) {
            (&[ids], &[_, width]) => Some(vec![ids, width]),
            _ => None,
        },
        "silu-mul" | "row-scale" | "affine-layernorm" | "moe-experts" | "dtype-conversion"
        | "layout-conversion" => shape(0).map(<[u64]>::to_vec),
        _ => None,
    }
}
