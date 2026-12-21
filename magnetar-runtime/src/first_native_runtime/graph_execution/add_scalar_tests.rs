//! Execute the offset gate as a graph on the Reference CPU Provider.

use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    offset: f64,
    gate: Vec<f32>,
    branch: Vec<f32>,
    shifted: Vec<f32>,
    activated: Vec<f32>,
    output: Vec<f32>,
}

#[test]
fn add_scalar_graph_matches_pytorch_offset_attention_gate() {
    let expected: Fixture = serde_json::from_str(include_str!(
        "../../../fixtures/olala-attention-gate-reference.json"
    ))
    .unwrap();
    let gate = TensorEdgeId::new("input.gate");
    let branch = TensorEdgeId::new("input.branch");
    let shifted = TensorEdgeId::new("gate.shifted");
    let activated = TensorEdgeId::new("gate.activated");
    let output = TensorEdgeId::new("logits");
    let mut graph = ExecutionGraph::new(
        ExecutionGraphId::new("offset-attention-gate"),
        ExecutionGraphPhase::Prefill,
    );
    for edge in [&gate, &branch, &shifted, &activated, &output] {
        graph = graph.with_edge(TensorEdge::new(
            edge.clone(),
            f32_tensor_descriptor_from_shape(&[2, 3]),
        ));
    }
    graph = graph
        .with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("offset"),
                OperatorId::magnetar("add-scalar", 1, OperatorFamily::Tensor),
            )
            .with_input(gate.clone())
            .with_output(shifted.clone())
            .with_attribute("value", OperatorAttributeValue::Float(expected.offset)),
        )
        .with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("silu"),
                OperatorId::magnetar("silu", 1, OperatorFamily::Activation),
            )
            .with_input(shifted.clone())
            .with_output(activated.clone()),
        )
        .with_node(
            ExecutionNode::new(
                ExecutionNodeId::new("gate"),
                OperatorId::magnetar("mul", 1, OperatorFamily::Tensor),
            )
            .with_input(branch.clone())
            .with_input(activated.clone())
            .with_output(output.clone()),
        );
    graph.validate(&initial_operator_catalog()).unwrap();
    validate_first_scope_graph(&graph).unwrap();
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
        2,
        PreparedExecutionPlanGeneration::new(1),
        &ProviderBinding::new(crate::REFERENCE_CPU_PROVIDER_NAME),
    )
    .unwrap();
    let bindings = BTreeMap::from([
        (gate, HostTensor::new([2, 3], expected.gate).unwrap()),
        (branch, HostTensor::new([2, 3], expected.branch).unwrap()),
    ]);
    let (_, outputs, _, _) = execute_first_native_graph_materializing(
        &mut runtime,
        &fixture,
        &instance,
        &KvCacheId::new("offset-attention-gate").unwrap(),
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
    for (edge, reference) in [
        (shifted, expected.shifted),
        (activated, expected.activated),
        (output, expected.output),
    ] {
        let actual = &outputs[&edge].data;
        assert_eq!(actual.len(), reference.len(), "{edge}");
        for (index, (&actual, &reference)) in actual.iter().zip(&reference).enumerate() {
            assert!(
                (actual - reference).abs() <= 2e-6,
                "{edge}[{index}]: {actual} != {reference}"
            );
        }
    }
}
