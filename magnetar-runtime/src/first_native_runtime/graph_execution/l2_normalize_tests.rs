//! L2-normalized embeddings and projected logits against PyTorch.

use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    epsilon: f64,
    input: Vec<f32>,
    head: Vec<f32>,
    normalized: Vec<f32>,
    logits: Vec<f32>,
    wide_norm: f32,
    wide_indices: Vec<usize>,
    wide_normalized: Vec<f32>,
}

#[test]
fn l2_normalize_matches_pytorch_at_the_checkpoint_embedding_width() {
    let expected: Fixture = serde_json::from_str(include_str!(
        "../../../fixtures/l2-normalize-reference.json"
    ))
    .unwrap();
    let values: Vec<f32> = (0..1536)
        .map(|index| ((index * 37 % 509) as f32 - 254.0) / 113.0)
        .collect();
    let input = HostTensor::new([1, 1536], values).unwrap();
    let actual = crate::operator_semantics::l2_normalize(&input, expected.epsilon as f32).unwrap();
    for (&actual, &input) in actual.data.iter().zip(&input.data) {
        assert!((actual - input / expected.wide_norm).abs() <= 2e-6);
    }
    for (&index, &reference) in expected.wide_indices.iter().zip(&expected.wide_normalized) {
        assert!((actual.data[index] - reference).abs() <= 2e-6);
    }
}

#[test]
fn l2_normalize_graph_matches_pytorch_embeddings_and_logits() {
    let expected: Fixture = serde_json::from_str(include_str!(
        "../../../fixtures/l2-normalize-reference.json"
    ))
    .unwrap();
    let input = TensorEdgeId::new("input.embeddings");
    let head = TensorEdgeId::new("input.head");
    let normalized = TensorEdgeId::new("normalized");
    let logits = TensorEdgeId::new("logits");
    let graph = ExecutionGraph::new(
        ExecutionGraphId::new("l2-normalized-logits"),
        ExecutionGraphPhase::Prefill,
    )
    .with_edge(TensorEdge::new(
        input.clone(),
        f32_tensor_descriptor_from_shape(&[4, 4]),
    ))
    .with_edge(TensorEdge::new(
        head.clone(),
        f32_tensor_descriptor_from_shape(&[4, 3]),
    ))
    .with_edge(TensorEdge::new(
        normalized.clone(),
        f32_tensor_descriptor_from_shape(&[4, 4]),
    ))
    .with_edge(TensorEdge::new(
        logits.clone(),
        f32_tensor_descriptor_from_shape(&[4, 3]),
    ))
    .with_node(
        ExecutionNode::new(
            ExecutionNodeId::new("normalize"),
            OperatorId::magnetar("l2-normalize", 1, OperatorFamily::Normalization),
        )
        .with_input(input.clone())
        .with_output(normalized.clone())
        .with_attribute("epsilon", OperatorAttributeValue::Float(expected.epsilon)),
    )
    .with_node(
        ExecutionNode::new(
            ExecutionNodeId::new("head"),
            OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        )
        .with_input(normalized.clone())
        .with_input(head.clone())
        .with_output(logits.clone()),
    );
    graph.validate(&initial_operator_catalog()).unwrap();
    let fixture = e2e_fixture().unwrap();
    let mut runtime = build_runtime_trusting_fixture(&fixture);
    let (instance, _) = load_fixture_instance(&fixture, &mut runtime).unwrap();
    let revision = require_ready_first_native_instance(&runtime, &instance)
        .unwrap()
        .status()
        .mutation_version;
    let mut plan = prepare_first_native_plan_for_graph(
        &runtime,
        &graph,
        &instance,
        revision,
        4,
        PreparedExecutionPlanGeneration::new(1),
        &ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let bindings = BTreeMap::from([
        (input, HostTensor::new([4, 4], expected.input).unwrap()),
        (head, HostTensor::new([4, 3], expected.head).unwrap()),
    ]);
    let (_, outputs, _, _) = execute_first_native_graph_materializing(
        &mut runtime,
        &fixture,
        &instance,
        &KvCacheId::new("l2-normalized-logits").unwrap(),
        &graph,
        &mut plan,
        bindings,
        None,
        Some(0),
        &mut Vec::new(),
        MaterializedEdges::All,
        None,
        None,
    )
    .unwrap();
    for (edge, reference) in [(normalized, expected.normalized), (logits, expected.logits)] {
        let actual = &outputs[&edge].data;
        assert_eq!(actual.len(), reference.len());
        for (index, (&actual, &reference)) in actual.iter().zip(&reference).enumerate() {
            assert!(
                (actual - reference).abs() <= 2e-6,
                "{edge}[{index}]: {actual} != {reference}"
            );
        }
    }
}
