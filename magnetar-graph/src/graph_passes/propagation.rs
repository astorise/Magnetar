//! Type, layout and shape propagation (`cache-and-optimize-prepared-graphs`
//! C03): whether a node's declared outputs agree with what its Operator
//! implies from its inputs.
//!
//! Graph validation already checks, per tensor, the Operator's dtype and
//! layout contracts, and the shapes its `ShapeRule` states. It relates no
//! output dtype or layout to an input, and gives `ShapeRule::Any` Operators
//! and matmul no output shape. Only that missing part is here. An Operator
//! without a rule is unchecked, never refused.

use crate::execution_graph::{ExecutionGraph, ExecutionNode, TensorEdgeId};
use crate::operator::{ConcatAxis, OperatorAttributeValue, concat_axis, layout_kind};
use crate::{DTypeDescriptor, TensorDescriptor, TensorLayoutKind};

/// What the propagation rule of one node says about its declared outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Propagation {
    Agrees,
    Disagrees(String),
    /// No rule for the Operator.
    Unchecked,
}

/// What the rules read and state about one tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Described {
    dtype: DTypeDescriptor,
    layout: TensorLayoutKind,
    shape: Vec<u64>,
}

impl From<&TensorDescriptor> for Described {
    fn from(descriptor: &TensorDescriptor) -> Self {
        Self {
            dtype: descriptor.dtype.clone(),
            layout: layout_kind(&descriptor.layout),
            shape: descriptor.shape.dimensions.clone(),
        }
    }
}

/// What the rule of one node states about its outputs.
struct Implied {
    dtype: DTypeDescriptor,
    layout: TensorLayoutKind,
    /// `None` where [`expected_shape`] states none.
    shape: Option<Vec<u64>>,
}

/// The rule of `node` applied to `inputs`, or `None` when its Operator has no
/// rule.
fn implied(node: &ExecutionNode, inputs: &[Described]) -> Option<Implied> {
    // The input whose dtype and layout the outputs take.
    //
    // Assumption: the matmul family (`matmul`, `matmul-bias`,
    // `matmul-residual`, `gated-matmul`) and `moe-experts` take input 0's dtype
    // and layout. The catalog declares no output dtype or layout for an
    // Operator (its Output dtype contract lists the supported dtypes only), so
    // this is the only source of truth here. A mixed-precision or quantized
    // output therefore disagrees with the rule and is refused by the gate
    // unless the original graph already had it. The graph tests
    // `the_matmul_family_and_moe_outputs_take_the_dtype_of_input_zero` pin this.
    let source = match node.operator.name() {
        // The gathered rows come from the table, not from the indices.
        "embedding" => 1,
        "matmul" | "matmul-bias" | "matmul-residual" | "gated-matmul" | "silu-mul" | "add"
        | "residual-add" | "mul" | "row-scale" | "rmsnorm" | "layernorm" | "affine-layernorm"
        | "rope" | "softmax" | "activation" | "gelu" | "gelu-exact" | "silu" | "l2-normalize"
        | "add-scalar" | "remainder-scalar" | "geodesic-residual" | "concat" | "split"
        | "moe-experts" | "dtype-conversion" | "layout-conversion" => 0,
        _ => return None,
    };
    let source = inputs.get(source)?;

    // The two conversions state their result in an attribute.
    let dtype = match (node.operator.name(), node.attributes.get("dtype")) {
        ("dtype-conversion", Some(OperatorAttributeValue::DType(dtype))) => {
            DTypeDescriptor::portable(*dtype)
        }
        _ => source.dtype.clone(),
    };
    let layout = match (node.operator.name(), node.attributes.get("layout")) {
        ("layout-conversion", Some(OperatorAttributeValue::Layout(layout))) => *layout,
        _ => source.layout,
    };
    Some(Implied {
        dtype,
        layout,
        shape: expected_shape(node, inputs),
    })
}

/// Checks `node`'s declared outputs against its inputs in `graph`.
pub fn check_propagation(graph: &ExecutionGraph, node: &ExecutionNode) -> Propagation {
    let descriptors = |edges: &[TensorEdgeId]| {
        edges
            .iter()
            .map(|edge| {
                graph
                    .edges
                    .get(edge)
                    .map(|edge| Described::from(&edge.descriptor))
            })
            .collect::<Option<Vec<_>>>()
    };
    let (Some(inputs), Some(outputs)) = (descriptors(&node.inputs), descriptors(&node.outputs))
    else {
        return Propagation::Unchecked;
    };
    let Some(Implied {
        dtype,
        layout,
        shape,
    }) = implied(node, &inputs)
    else {
        return Propagation::Unchecked;
    };
    for output in &outputs {
        if output.dtype != dtype {
            return Propagation::Disagrees(format!(
                "output dtype is {:?}, the inputs imply {dtype:?}",
                output.dtype
            ));
        }
        if output.layout != layout {
            return Propagation::Disagrees(format!(
                "output layout is {:?}, the inputs imply {layout:?}",
                output.layout
            ));
        }
    }

    match (shape, outputs.first()) {
        (Some(expected), Some(output)) if output.shape != expected => {
            Propagation::Disagrees(format!(
                "output shape is {:?}, the inputs imply {expected:?}",
                output.shape
            ))
        }
        _ => Propagation::Agrees,
    }
}

/// What `node` computes from `inputs`: its `declared` outputs with the dtype,
/// layout and shape its rule and its `ShapeRule` give them. Whatever neither
/// states stays as declared.
pub(super) fn computed_outputs(
    node: &ExecutionNode,
    inputs: &[Described],
    declared: Vec<Described>,
) -> Vec<Described> {
    let Some(implied) = implied(node, inputs) else {
        return declared;
    };
    let shape = implied.shape.or_else(|| catalog_shape(node, inputs));
    declared
        .into_iter()
        .map(|output| Described {
            dtype: implied.dtype.clone(),
            layout: implied.layout,
            shape: shape.clone().unwrap_or(output.shape),
        })
        .collect()
}

/// The output shape the `ShapeRule` of `node`'s Operator states. Graph
/// validation checks it on declared descriptors; this gives it for computed
/// ones.
fn catalog_shape(node: &ExecutionNode, inputs: &[Described]) -> Option<Vec<u64>> {
    let first = &inputs.first()?.shape;
    match node.operator.name() {
        "add" | "residual-add" | "mul" | "rmsnorm" | "layernorm" | "rope" | "softmax"
        | "activation" | "gelu" | "gelu-exact" | "silu" | "l2-normalize" | "add-scalar"
        | "remainder-scalar" | "geodesic-residual" => Some(first.clone()),
        "split" => {
            let (width, outer) = first.split_last()?;
            let mut half = outer.to_vec();
            half.push(width / 2);
            Some(half)
        }
        // Rows only: a head concatenation keeps its declared shape.
        "concat" => {
            let rows_axis = concat_axis(&node.attributes) == Some(ConcatAxis::Rows);
            let (rows, rest) = first.split_first()?;
            let (more, other) = inputs.get(1)?.shape.split_first()?;
            (rows_axis && rest == other)
                .then(|| rows.checked_add(*more))
                .flatten()
                .map(|rows| std::iter::once(rows).chain(rest.iter().copied()).collect())
        }
        _ => None,
    }
}

/// The output shape of the Operators whose `ShapeRule` does not state it.
/// `None` where graph validation already states it, or where the inputs are
/// not of the ranks the rule covers.
fn expected_shape(node: &ExecutionNode, inputs: &[Described]) -> Option<Vec<u64>> {
    let shape = |index: usize| inputs.get(index).map(|input| input.shape.as_slice());
    // Assumption: the matmul output shape is stated for rank 2 operands only.
    // The catalog's `ShapeRule::Matmul` accepts batched operands (rank 2 and
    // up) and checks only the inner dimensions, so for a higher rank this rule
    // states no shape and the declared one is not checked here
    // (`a_rank_three_matmul_states_no_output_shape` pins it).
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
