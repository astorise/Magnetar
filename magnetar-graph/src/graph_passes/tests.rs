//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::graph_fusion::fuse_matmul_bias;
use crate::{
    ComputeDType, DTypeDescriptor, ExecutionGraphId, ExecutionGraphPhase, GraphKvCacheBehavior,
    GraphKvCacheMetadata, GraphRecurrentStateBehavior, GraphRecurrentStateMetadata,
    LayoutDescriptor, OperatorAttributeValue, OperatorFamily, OperatorId, ShapeDescriptor,
    TensorDescriptor, initial_operator_catalog,
};

fn tensor(shape: &[u64]) -> TensorDescriptor {
    TensorDescriptor::materialized(
        ShapeDescriptor::new(shape.to_vec()),
        DTypeDescriptor::portable(ComputeDType::Float32),
    )
}

fn edge(id: &str, shape: &[u64]) -> TensorEdge {
    TensorEdge::new(TensorEdgeId::new(id), tensor(shape))
}

fn node(id: &str, operator: &str, inputs: &[&str], outputs: &[&str]) -> ExecutionNode {
    let family = match operator {
        "silu" => OperatorFamily::Activation,
        "matmul" => OperatorFamily::LinearAlgebra,
        _ => OperatorFamily::Tensor,
    };
    let mut node = ExecutionNode::new(
        ExecutionNodeId::new(id),
        OperatorId::magnetar(operator, 1, family),
    );
    if operator == KV_WRITE_OPERATOR {
        node = node.with_attribute("row_offset", OperatorAttributeValue::Integer(0));
    }
    if operator == "position-range" {
        node = node.with_attribute("position_offset", OperatorAttributeValue::Integer(0));
    }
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

fn roots(ids: &[&str]) -> BTreeSet<TensorEdgeId> {
    ids.iter().map(|id| TensorEdgeId::new(*id)).collect()
}

fn constant(shape: &[u64], values: &[f32]) -> ConstantValue {
    ConstantValue::new(shape.to_vec(), values.to_vec()).expect("constant matches its shape")
}

fn constants(entries: &[(&str, ConstantValue)]) -> BTreeMap<TensorEdgeId, ConstantValue> {
    entries
        .iter()
        .map(|(id, value)| (TensorEdgeId::new(*id), value.clone()))
        .collect()
}

/// Elementwise `add` and `mul` over constants of equal shape.
fn elementwise(node: &ExecutionNode, inputs: &[&ConstantValue]) -> Option<ConstantValue> {
    let [left, right] = inputs else {
        return None;
    };
    if left.shape() != right.shape() {
        return None;
    }
    let values: Vec<f32> = left
        .values()
        .iter()
        .zip(right.values())
        .map(|(a, b)| match node.operator.name() {
            "add" => a + b,
            "mul" => a * b,
            _ => f32::NAN,
        })
        .collect();
    match node.operator.name() {
        "add" | "mul" => ConstantValue::new(left.shape().to_vec(), values),
        _ => None,
    }
}

/// `sum = add(a, b)` over constants, `out = mul(sum, d)` over a runtime
/// input `d`, with `out` the graph's output.
fn foldable_graph() -> ExecutionGraph {
    graph(
        vec![
            node("sum", "add", &["a", "b"], &["sum"]),
            node("out", "mul", &["sum", "d"], &["out"]),
        ],
        vec![
            edge("a", &[1, 2]),
            edge("b", &[1, 2]),
            edge("sum", &[1, 2]),
            edge("d", &[1, 2]),
            edge("out", &[1, 2]),
        ],
    )
}

/// A decode-like step: `write` appends `rows` to `store` in place and its
/// output aliases the store; `out` is the logits-like result.
fn kv_graph() -> ExecutionGraph {
    let mut store = edge("store", &[4, 2]);
    store.kv_cache = Some(GraphKvCacheMetadata {
        cache_id: "decoder.layer0.k".into(),
        behavior: GraphKvCacheBehavior::Input,
        paged: false,
        compatibility_key: "model".into(),
    });
    let mut store_out = edge("store_out", &[4, 2]);
    store_out.aliasing = TensorAliasing::MustAlias(TensorEdgeId::new("store"));
    store_out.kv_cache = Some(GraphKvCacheMetadata {
        cache_id: "decoder.layer0.k".into(),
        behavior: GraphKvCacheBehavior::Append,
        paged: false,
        compatibility_key: "model".into(),
    });
    graph(
        vec![
            node("write", "kv-write", &["rows", "store"], &["store_out"]),
            node("out", "silu", &["rows"], &["out"]),
        ],
        vec![
            edge("rows", &[1, 2]),
            store,
            store_out,
            edge("out", &[1, 2]),
        ],
    )
}

fn validate_gate(
    original: &ExecutionGraph,
    candidate: &ExecutionGraph,
    keep: &[&str],
) -> Result<(), GraphPassRejection> {
    validate_candidate(
        original,
        candidate,
        &BTreeMap::new(),
        &roots(keep),
        &initial_operator_catalog(),
    )
}

#[test]
fn constant_folding_replaces_a_constant_node_with_its_value() {
    let source = foldable_graph();
    let values = constants(&[
        ("a", constant(&[1, 2], &[1.0, 2.0])),
        ("b", constant(&[1, 2], &[10.0, 20.0])),
    ]);
    let (folded, folded_values, count) =
        fold_constants(&source, &values, &elementwise).expect("graph is acyclic");
    assert_eq!(count, 1);
    assert!(!folded.nodes.contains_key(&ExecutionNodeId::new("sum")));
    assert!(folded.nodes.contains_key(&ExecutionNodeId::new("out")));
    assert_eq!(
        folded_values[&TensorEdgeId::new("sum")].values(),
        &[11.0, 22.0]
    );
    assert_eq!(folded.edges[&TensorEdgeId::new("sum")].producer, None);
}

#[test]
fn constant_folding_skips_a_result_whose_shape_does_not_match_its_edge() {
    let mut source = foldable_graph();
    source
        .edges
        .get_mut(&TensorEdgeId::new("sum"))
        .unwrap()
        .descriptor = tensor(&[2, 1]);
    let values = constants(&[
        ("a", constant(&[1, 2], &[1.0, 2.0])),
        ("b", constant(&[1, 2], &[10.0, 20.0])),
    ]);
    let (folded, _, count) =
        fold_constants(&source, &values, &elementwise).expect("graph is acyclic");
    assert_eq!(count, 0);
    assert!(folded.nodes.contains_key(&ExecutionNodeId::new("sum")));
}

#[test]
fn constant_folding_never_folds_a_side_effecting_node() {
    let source = kv_graph();
    let values = constants(&[
        ("rows", constant(&[1, 2], &[1.0, 2.0])),
        ("store", constant(&[4, 2], &[0.0; 8])),
    ]);
    let rewrite = |node: &ExecutionNode, _: &[&ConstantValue]| {
        (node.operator.name() == KV_WRITE_OPERATOR).then(|| constant(&[4, 2], &[7.0; 8]))
    };
    let (folded, _, count) = fold_constants(&source, &values, &rewrite).expect("acyclic");
    assert_eq!(count, 0);
    assert!(folded.nodes.contains_key(&ExecutionNodeId::new("write")));
}

#[test]
fn dead_computation_removal_keeps_roots_and_drops_unused_nodes() {
    let source = graph(
        vec![
            node("live", "silu", &["x"], &["y"]),
            node("dead", "silu", &["x"], &["z"]),
            node("dead_chain", "silu", &["z"], &["w"]),
        ],
        vec![
            edge("x", &[1, 2]),
            edge("y", &[1, 2]),
            edge("z", &[1, 2]),
            edge("w", &[1, 2]),
        ],
    );
    let (pruned, removed) = remove_dead_computation(&source, &roots(&["y"]));
    assert_eq!(removed, 2);
    assert!(pruned.nodes.contains_key(&ExecutionNodeId::new("live")));
    assert!(!pruned.nodes.contains_key(&ExecutionNodeId::new("dead")));
    assert!(
        !pruned
            .nodes
            .contains_key(&ExecutionNodeId::new("dead_chain"))
    );
    assert!(pruned.edges.contains_key(&TensorEdgeId::new("x")));
    assert!(!pruned.edges.contains_key(&TensorEdgeId::new("z")));
    assert!(!pruned.edges.contains_key(&TensorEdgeId::new("w")));
}

#[test]
fn dead_computation_removal_keeps_a_kv_write_whose_output_nobody_reads() {
    let source = kv_graph();
    // `store_out` is not a root and nothing reads it, yet the write must stay.
    let (pruned, removed) = remove_dead_computation(&source, &roots(&["out"]));
    assert_eq!(removed, 0);
    assert!(pruned.nodes.contains_key(&ExecutionNodeId::new("write")));
    assert!(pruned.edges.contains_key(&TensorEdgeId::new("store_out")));
}

/// The Runtime names only `logits` as a root: recurrent state survives as a
/// side effect.
#[test]
fn dead_computation_removal_keeps_a_recurrent_state_output_nobody_reads() {
    let mut next = edge("next", &[2]);
    next.recurrent_state = Some(GraphRecurrentStateMetadata {
        resource_id: "state".into(),
        layer: 0,
        slot: "conv".into(),
        behavior: GraphRecurrentStateBehavior::Output,
        compatibility_key: "model".into(),
    });
    let source = graph(
        vec![
            node("update", "silu", &["x"], &["next"]),
            node("out", "silu", &["x"], &["out"]),
        ],
        vec![edge("x", &[2]), next, edge("out", &[2])],
    );
    let (pruned, removed) = remove_dead_computation(&source, &roots(&["out"]));
    assert_eq!(removed, 0);
    assert_eq!(pruned, source);
}

#[test]
fn optimize_graph_folds_then_prunes_and_publishes_a_valid_graph() {
    let mut source = foldable_graph();
    source.nodes.insert(
        ExecutionNodeId::new("unused"),
        node("unused", "silu", &["d"], &["unused_out"]),
    );
    source
        .edges
        .insert(TensorEdgeId::new("unused_out"), edge("unused_out", &[1, 2]));
    let values = constants(&[
        ("a", constant(&[1, 2], &[1.0, 2.0])),
        ("b", constant(&[1, 2], &[10.0, 20.0])),
    ]);
    let optimized = optimize_graph(
        &source,
        &values,
        &roots(&["out"]),
        &elementwise,
        &initial_operator_catalog(),
    )
    .expect("candidate passes the gate");
    assert_eq!(optimized.folded_nodes, 1);
    assert_eq!(optimized.removed_nodes, 1);
    assert!(
        !optimized
            .graph
            .nodes
            .contains_key(&ExecutionNodeId::new("unused"))
    );
    assert!(optimized.constants.contains_key(&TensorEdgeId::new("sum")));
    assert!(
        !optimized
            .constants
            .contains_key(&TensorEdgeId::new("unused_out"))
    );
    optimized
        .graph
        .validate(&initial_operator_catalog())
        .expect("published graph is valid");
}

#[test]
fn the_gate_accepts_an_unchanged_graph_and_a_kv_preserving_candidate() {
    let source = kv_graph();
    assert_eq!(validate_gate(&source, &source, &["out"]), Ok(()));
}

#[test]
fn the_gate_rejects_a_candidate_that_drops_a_kv_write() {
    let source = kv_graph();
    let mut candidate = source.clone();
    candidate.nodes.remove(&ExecutionNodeId::new("write"));
    candidate.edges.remove(&TensorEdgeId::new("store_out"));
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::SideEffectDropped {
            node: ExecutionNodeId::new("write"),
        })
    );
}

#[test]
fn the_gate_rejects_a_candidate_that_rewires_a_kv_write() {
    let source = kv_graph();
    let mut candidate = source.clone();
    candidate
        .nodes
        .get_mut(&ExecutionNodeId::new("write"))
        .unwrap()
        .inputs
        .reverse();
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::SideEffectChanged {
            node: ExecutionNodeId::new("write"),
        })
    );
}

#[test]
fn the_gate_rejects_a_candidate_that_changes_aliasing() {
    let source = kv_graph();
    let mut candidate = source.clone();
    candidate
        .edges
        .get_mut(&TensorEdgeId::new("store_out"))
        .unwrap()
        .aliasing = TensorAliasing::None;
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::AliasingChanged {
            edge: TensorEdgeId::new("store_out"),
        })
    );
}

#[test]
fn the_gate_rejects_a_candidate_that_drops_the_kv_metadata_of_a_store() {
    let source = kv_graph();
    let mut candidate = source.clone();
    candidate
        .edges
        .get_mut(&TensorEdgeId::new("store"))
        .unwrap()
        .kv_cache = None;
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::KvStateChanged {
            edge: TensorEdgeId::new("store"),
        })
    );
}

#[test]
fn the_gate_rejects_a_candidate_that_no_longer_produces_a_root() {
    let source = kv_graph();
    let mut candidate = source.clone();
    candidate.nodes.remove(&ExecutionNodeId::new("out"));
    candidate.edges.remove(&TensorEdgeId::new("out"));
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::OutputChanged {
            edge: TensorEdgeId::new("out"),
        })
    );
}

#[test]
fn the_gate_rejects_a_candidate_that_changes_an_output_descriptor() {
    let source = kv_graph();
    let mut candidate = source.clone();
    // Reshaping input and output together keeps the candidate valid, so the
    // descriptor rule (not shape validation) is what rejects it.
    for id in ["rows", "out"] {
        candidate
            .edges
            .get_mut(&TensorEdgeId::new(id))
            .unwrap()
            .descriptor = tensor(&[2, 1]);
    }
    assert_eq!(
        validate_gate(&source, &candidate, &["out"]),
        Err(GraphPassRejection::DescriptorChanged {
            edge: TensorEdgeId::new("out"),
        })
    );
}

#[test]
fn the_gate_rejects_an_invalid_candidate_without_publishing_it() {
    let source = foldable_graph();
    let mut candidate = source.clone();
    candidate.edges.remove(&TensorEdgeId::new("d"));
    let result = publish_rewrite(&source, candidate, &initial_operator_catalog());
    assert!(matches!(result, Err(GraphPassRejection::Invalid(_))));
}

#[test]
fn the_gate_rejects_a_constant_that_does_not_match_its_edge() {
    let source = foldable_graph();
    let mut candidate = source.clone();
    candidate.nodes.remove(&ExecutionNodeId::new("sum"));
    candidate
        .edges
        .get_mut(&TensorEdgeId::new("sum"))
        .unwrap()
        .producer = None;
    let values = constants(&[("sum", constant(&[1, 3], &[1.0, 2.0, 3.0]))]);
    assert_eq!(
        validate_candidate(
            &source,
            &candidate,
            &values,
            &roots(&["out"]),
            &initial_operator_catalog(),
        ),
        Err(GraphPassRejection::ConstantInvalid {
            edge: TensorEdgeId::new("sum"),
        })
    );
}

#[test]
fn a_fusion_pass_passes_the_gate_and_keeps_the_kv_write() {
    // `add(matmul(x, w), bias)` with a rank-1 bias, plus a KV write of the
    // fused output: the fusion must be published and the write kept.
    let mut source = graph(
        vec![
            node("proj", "matmul", &["x", "w"], &["p"]),
            node("bias_add", "add", &["p", "bias"], &["y"]),
            node("write", "kv-write", &["y", "store"], &["store_out"]),
        ],
        vec![
            edge("x", &[2, 3]),
            edge("w", &[3, 4]),
            edge("p", &[2, 4]),
            edge("bias", &[4]),
            edge("y", &[2, 4]),
            edge("store", &[8, 4]),
            edge("store_out", &[8, 4]),
        ],
    );
    let store_out = source
        .edges
        .get_mut(&TensorEdgeId::new("store_out"))
        .unwrap();
    store_out.aliasing = TensorAliasing::MustAlias(TensorEdgeId::new("store"));
    let (fused, count) = fuse_matmul_bias(&source, |edge| {
        edge.as_str() == "bias" || edge.as_str() == "w"
    });
    assert_eq!(count, 1);
    let published = publish_rewrite(&source, fused, &initial_operator_catalog())
        .expect("fused candidate passes the gate");
    assert!(published.nodes.contains_key(&ExecutionNodeId::new("write")));
}

/// `out = matmul(x, w)`, then `silu(out)`, with spare weights of other types.
fn matmul_graph() -> ExecutionGraph {
    let mut half = edge("half", &[3, 4]);
    half.descriptor.dtype = DTypeDescriptor::portable(ComputeDType::Float16);
    graph(
        vec![
            node("product", "matmul", &["x", "w"], &["hidden"]),
            node("out", "silu", &["hidden"], &["out"]),
        ],
        vec![
            edge("x", &[2, 3]),
            edge("w", &[3, 4]),
            edge("wide", &[3, 5]),
            half,
            edge("hidden", &[2, 4]),
            edge("out", &[2, 4]),
        ],
    )
}

fn rewired(node: &str, index: usize, input: &str) -> ExecutionGraph {
    let mut graph = matmul_graph();
    graph
        .nodes
        .get_mut(&ExecutionNodeId::new(node))
        .unwrap()
        .inputs[index] = TensorEdgeId::new(input);
    graph
}

fn mismatch(result: Result<(), GraphPassRejection>) -> String {
    match result {
        Err(GraphPassRejection::PropagationMismatch { node, reason }) => {
            format!("{node}: {reason}")
        }
        other => panic!("expected a propagation mismatch, got {other:?}"),
    }
}

/// The catalog accepts both rewirings (matmul only checks the inner
/// dimensions, and each dtype alone): only propagation refuses them.
#[test]
fn the_gate_rejects_a_candidate_whose_output_shape_or_dtype_no_longer_follows() {
    let original = matmul_graph();
    let wide = rewired("product", 1, "wide");
    wide.validate(&initial_operator_catalog()).unwrap();
    assert!(
        mismatch(validate_gate(&original, &wide, &["out"])).starts_with("product: output shape")
    );

    let mut half = rewired("out", 0, "half");
    half.edges
        .get_mut(&TensorEdgeId::new("half"))
        .unwrap()
        .descriptor
        .shape = ShapeDescriptor::new([2, 4]);
    let mut original = matmul_graph();
    original.edges = half.edges.clone();
    half.validate(&initial_operator_catalog()).unwrap();
    assert!(mismatch(validate_gate(&original, &half, &["out"])).starts_with("out: output dtype"));
}

/// [`matmul_graph`] reading `wide`: it computes [2, 5] where [2, 4] is
/// declared, on `hidden` and so on `out`.
fn disagreeing_graph() -> ExecutionGraph {
    rewired("product", 1, "wide")
}

/// `graph` with `product` and `silu(hidden)` replaced by one node `out`
/// running `operator` over `inputs`.
fn folded(
    graph: &ExecutionGraph,
    operator: &str,
    family: OperatorFamily,
    inputs: [&str; 2],
) -> ExecutionGraph {
    let mut fused = graph.clone();
    fused.nodes.remove(&ExecutionNodeId::new("product"));
    fused.edges.remove(&TensorEdgeId::new("hidden"));
    let out = fused.nodes.get_mut(&ExecutionNodeId::new("out")).unwrap();
    out.operator = OperatorId::magnetar(operator, 1, family);
    out.inputs = inputs.map(TensorEdgeId::new).to_vec();
    fused
}

/// A graph that already disagreed is not refused for it, fused or not.
#[test]
fn the_gate_keeps_a_disagreement_the_original_graph_already_had() {
    let wrong = disagreeing_graph();
    validate_gate(&wrong, &wrong, &["out"]).unwrap();

    // The disagreeing node is folded into its consumer, which computes the
    // same [2, 5].
    let fused = folded(
        &wrong,
        "matmul",
        OperatorFamily::LinearAlgebra,
        ["x", "wide"],
    );
    validate_gate(&wrong, &fused, &["out"]).unwrap();
    assert!(
        mismatch(validate_gate(&matmul_graph(), &fused, &["out"])).starts_with("out: output shape")
    );
}

/// The original computes [2, 5] for `out`; this fusion computes [2, 3].
#[test]
fn the_gate_rejects_a_fusion_that_computes_another_shape_than_a_disagreeing_original() {
    let wrong = disagreeing_graph();
    let fused = folded(&wrong, "silu-mul", OperatorFamily::Activation, ["x", "x"]);
    assert!(mismatch(validate_gate(&wrong, &fused, &["out"])).starts_with("out: output shape"));
}

/// The fusion computes the original's [2, 5], in another dtype.
#[test]
fn the_gate_rejects_a_fusion_that_adds_a_dtype_disagreement_to_a_shape_disagreement() {
    let mut wrong = disagreeing_graph();
    let mut half = edge("half_x", &[2, 3]);
    half.descriptor.dtype = DTypeDescriptor::portable(ComputeDType::Float16);
    wrong.edges.insert(TensorEdgeId::new("half_x"), half);
    let fused = folded(
        &wrong,
        "matmul",
        OperatorFamily::LinearAlgebra,
        ["half_x", "wide"],
    );
    assert!(mismatch(validate_gate(&wrong, &fused, &["out"])).starts_with("out: output dtype"));
}

#[test]
fn an_operator_without_a_propagation_rule_is_counted_as_unchecked() {
    let graph = graph(
        vec![
            node("positions", "position-range", &["ids"], &["positions"]),
            node("out", "silu", &["positions"], &["out"]),
        ],
        vec![
            edge("ids", &[2]),
            edge("positions", &[2]),
            edge("out", &[2]),
        ],
    );
    assert_eq!(
        check_propagation(&graph, &graph.nodes[&ExecutionNodeId::new("positions")]),
        Propagation::Unchecked
    );
    let optimized = optimize_graph(
        &graph,
        &BTreeMap::new(),
        &roots(&["out"]),
        &elementwise,
        &initial_operator_catalog(),
    )
    .unwrap();
    assert_eq!(optimized.unchecked_nodes, 1);
}

fn typed_edge(id: &str, shape: &[u64], dtype: ComputeDType) -> TensorEdge {
    let mut edge = edge(id, shape);
    edge.descriptor.dtype = DTypeDescriptor::portable(dtype);
    edge
}

/// `operator` over `input_count` inputs, the first `[2, 3]` in float16 and
/// the others `[3, 4]` in float32, producing `out` of `output_shape` and
/// `output_dtype`.
fn family_graph(
    operator: &str,
    input_count: usize,
    output_shape: &[u64],
    output_dtype: ComputeDType,
) -> ExecutionGraph {
    let names: Vec<String> = (0..input_count).map(|index| format!("i{index}")).collect();
    let inputs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut edges = vec![typed_edge("i0", &[2, 3], ComputeDType::Float16)];
    edges.extend(
        names[1..]
            .iter()
            .map(|name| typed_edge(name, &[3, 4], ComputeDType::Float32)),
    );
    edges.push(typed_edge("out", output_shape, output_dtype));
    graph(vec![node("op", operator, &inputs, &["out"])], edges)
}

fn propagation_of(graph: &ExecutionGraph) -> Propagation {
    check_propagation(graph, &graph.nodes[&ExecutionNodeId::new("op")])
}

/// The matmul family and `moe-experts` take the dtype of input 0, whatever
/// the other inputs are: the catalog declares no output dtype, so a
/// mixed-precision output (float32 here, float16 input 0) disagrees.
#[test]
fn the_matmul_family_and_moe_outputs_take_the_dtype_of_input_zero() {
    for (operator, inputs, shape) in [
        ("matmul", 2, [2, 4]),
        ("matmul-bias", 3, [2, 4]),
        ("matmul-residual", 3, [2, 4]),
        ("gated-matmul", 3, [2, 4]),
        ("moe-experts", 7, [2, 3]),
    ] {
        let same = family_graph(operator, inputs, &shape, ComputeDType::Float16);
        assert_eq!(propagation_of(&same), Propagation::Agrees, "{operator}");
        let mixed = family_graph(operator, inputs, &shape, ComputeDType::Float32);
        assert!(
            matches!(
                propagation_of(&mixed),
                Propagation::Disagrees(ref reason) if reason.starts_with("output dtype")
            ),
            "{operator} with a float32 output of a float16 input 0 must disagree: {:?}",
            propagation_of(&mixed)
        );
    }
}

/// The layout follows input 0 as well: a strided output of a contiguous
/// input 0 disagrees.
#[test]
fn the_matmul_output_layout_follows_input_zero() {
    let mut strided = family_graph("matmul", 2, &[2, 4], ComputeDType::Float16);
    strided
        .edges
        .get_mut(&TensorEdgeId::new("out"))
        .unwrap()
        .descriptor
        .layout = LayoutDescriptor::Strided {
        strides_elements: vec![4, 1],
        offset_elements: 0,
    };
    assert!(
        matches!(
            propagation_of(&strided),
            Propagation::Disagrees(ref reason) if reason.starts_with("output layout")
        ),
        "{:?}",
        propagation_of(&strided)
    );
}

/// Outside the rank-2 assumption: a rank-3 matmul states no output shape, so
/// a declared shape is not checked (catalog validation accepts the operands
/// and checks only the inner dimensions). Its dtype rule still applies.
#[test]
fn a_rank_three_matmul_states_no_output_shape() {
    let batched = |shape: &[u64], dtype: ComputeDType| {
        graph(
            vec![node("op", "matmul", &["a", "b"], &["out"])],
            vec![
                typed_edge("a", &[2, 3, 4], ComputeDType::Float16),
                typed_edge("b", &[2, 4, 5], ComputeDType::Float16),
                typed_edge("out", shape, dtype),
            ],
        )
    };
    let graph = batched(&[2, 3, 5], ComputeDType::Float16);
    graph.validate(&initial_operator_catalog()).unwrap();
    assert_eq!(propagation_of(&graph), Propagation::Agrees);
    assert_eq!(
        propagation_of(&batched(&[9, 9], ComputeDType::Float16)),
        Propagation::Agrees,
        "no shape is stated for rank 3, so the declared one is not checked"
    );
    assert!(matches!(
        propagation_of(&batched(&[2, 3, 5], ComputeDType::Float32)),
        Propagation::Disagrees(ref reason) if reason.starts_with("output dtype")
    ));
}

/// Graph validation accepts only the catalog's Operators, and every one of
/// them has at least one output. Dead computation removal relies on that
/// (see `remove_dead_computation`): an Operator with no outputs is removed
/// unless it writes KV state, so a new one must come with a side-effect flag
/// before it reaches the pass. This list is the reviewed set of such
/// Operators; it is empty.
#[test]
fn the_catalog_has_no_operator_without_outputs() {
    let known_without_outputs: &[&str] = &[];
    let catalog = initial_operator_catalog();
    let without_outputs: Vec<&str> = catalog
        .operators
        .values()
        .filter(|spec| spec.outputs == 0)
        .map(|spec| spec.id.name())
        .collect();
    assert_eq!(without_outputs, known_without_outputs);
}
