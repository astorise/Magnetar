use std::collections::BTreeMap;

use super::*;
use crate::compute_types::{DTypeDescriptor, ShapeDescriptor, TensorDescriptor};
use crate::execution_graph::{
    ExecutionGraph, ExecutionGraphId, ExecutionGraphPhase, ExecutionNode, ExecutionNodeId,
    TensorEdge, TensorEdgeId,
};
use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::memory::{MemoryManager, MemoryManagerConfig};
use crate::operator::{OperatorFamily, OperatorId};

fn digest(seed: &str) -> KernelBlobDigest {
    KernelBlobDigest::of_bytes(seed.as_bytes())
}

fn tensor(shape: &[u64]) -> TensorDescriptor {
    TensorDescriptor::materialized(
        ShapeDescriptor::new(shape.to_vec()),
        DTypeDescriptor::portable(ComputeDType::Float32),
    )
}

fn boundary(shape: &[u64]) -> BoundaryTensor {
    BoundaryTensor {
        shape: shape.to_vec(),
        dtype: ComputeDType::Float32,
    }
}

fn operator(name: &str, fused: bool) -> SegmentOperator {
    SegmentOperator {
        namespace: "magnetar:operator".into(),
        name: name.into(),
        version: 1,
        fused,
        attributes: BTreeMap::new(),
        inputs: Vec::new(),
    }
}

fn node_port(node: usize, port: usize) -> NodePort {
    NodePort { node, port }
}

/// The graph a fixture Provider compiles: `silu(matmul(x))` over `[1, 4]`.
/// `x` has no producer, `y` has no consumer.
fn matmul_silu_graph() -> ExecutionGraph {
    let matmul = ExecutionNode::new(
        ExecutionNodeId::new("mm"),
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
    )
    .with_input(TensorEdgeId::new("x"))
    .with_output(TensorEdgeId::new("h"));
    let silu = ExecutionNode::new(
        ExecutionNodeId::new("act"),
        OperatorId::magnetar("silu", 1, OperatorFamily::Activation),
    )
    .with_input(TensorEdgeId::new("h"))
    .with_output(TensorEdgeId::new("y"));
    ExecutionGraph::new(ExecutionGraphId::new("decode"), ExecutionGraphPhase::Decode)
        .with_node(matmul)
        .with_node(silu)
        .with_edge(TensorEdge::new(TensorEdgeId::new("x"), tensor(&[1, 4])))
        .with_edge(
            TensorEdge::new(TensorEdgeId::new("h"), tensor(&[1, 4]))
                .with_producer(ExecutionNodeId::new("mm"))
                .with_consumer(ExecutionNodeId::new("act")),
        )
        .with_edge(
            TensorEdge::new(TensorEdgeId::new("y"), tensor(&[1, 4]))
                .with_producer(ExecutionNodeId::new("act")),
        )
}

fn toolchain() -> ToolchainIdentity {
    ToolchainIdentity {
        sdk: "openvino-2026.1".into(),
        compiler: "npu-compiler-7".into(),
        driver: "driver-550.90".into(),
        runtime: "runtime-3".into(),
    }
}

fn accelerator() -> AcceleratorIdentity {
    AcceleratorIdentity {
        vendor: "intel".into(),
        generation: "npu4".into(),
    }
}

fn report() -> CompilationProviderReport {
    CompilationProviderReport {
        toolchain: toolchain(),
        accelerator: accelerator(),
    }
}

fn segment_binding() -> CompiledGraphBinding {
    CompiledGraphBinding {
        granularity: CompiledGraphGranularity::Segment,
        segment: Some(SegmentSignature {
            format_version: SEGMENT_SIGNATURE_FORMAT_VERSION,
            fusion_passes_version: FUSION_PASSES_VERSION,
            operators: vec![
                SegmentOperator {
                    inputs: vec![SegmentSource::Input(0)],
                    ..operator("matmul", false)
                },
                SegmentOperator {
                    inputs: vec![SegmentSource::Node(node_port(0, 0))],
                    ..operator("silu", false)
                },
            ],
            inputs: vec![boundary(&[1, 4])],
            outputs: vec![boundary(&[1, 4])],
            output_ports: vec![node_port(1, 0)],
        }),
        model: CompiledGraphModelBinding::Weights(BTreeMap::from([(
            "w.gate".to_string(),
            digest("gate-weights"),
        )])),
        toolchain: toolchain(),
        accelerator: accelerator(),
        memory: DeclaredMemory {
            device_bytes: 512,
            host_bytes: 64,
        },
    }
}

fn instance_for(binding: &CompiledGraphBinding) -> ModelInstanceIdentity {
    match &binding.model {
        CompiledGraphModelBinding::Weights(weights) => ModelInstanceIdentity {
            artifact: None,
            weights: weights.clone(),
        },
        CompiledGraphModelBinding::Artifact(artifact) => ModelInstanceIdentity {
            artifact: Some(artifact.clone()),
            weights: BTreeMap::new(),
        },
    }
}

#[test]
fn exact_segment_matches_the_region_in_graph_order() {
    let binding = segment_binding();
    let matched = match_segment(
        &binding,
        &matmul_silu_graph(),
        &instance_for(&binding),
        &report(),
    )
    .expect("the composition matches its own signature");
    assert_eq!(
        matched.nodes,
        vec![ExecutionNodeId::new("mm"), ExecutionNodeId::new("act")]
    );
}

#[test]
fn weight_digest_mismatch_keeps_the_plan_on_operator_kernels() {
    let binding = segment_binding();
    let mut instance = instance_for(&binding);
    instance
        .weights
        .insert("w.gate".into(), digest("other-weights"));
    let outcome = match_segment(&binding, &matmul_silu_graph(), &instance, &report());
    assert_eq!(
        outcome,
        Err(CompiledGraphIncompatibility::WeightDigestMismatch {
            tensor: "w.gate".into()
        })
    );
}

#[test]
fn driver_mismatch_makes_the_variant_ineligible_on_that_device() {
    let binding = segment_binding();
    let mut newer = report();
    newer.toolchain.driver = "driver-560.01".into();
    assert_eq!(
        check_provider_report(&binding, &newer),
        Err(CompiledGraphIncompatibility::ToolchainMismatch {
            field: "toolchain.driver"
        })
    );
    let mut other_accelerator = report();
    other_accelerator.accelerator.generation = "npu5".into();
    assert_eq!(
        match_segment(
            &binding,
            &matmul_silu_graph(),
            &instance_for(&binding),
            &other_accelerator
        ),
        Err(CompiledGraphIncompatibility::AcceleratorMismatch {
            field: "generation"
        })
    );
}

#[test]
fn under_declared_memory_fails_preparation() {
    let declared = segment_binding().memory;
    let reported = DeclaredMemory {
        device_bytes: 1024,
        host_bytes: 64,
    };
    assert_eq!(
        reconcile_reported_memory(declared, reported),
        Err(CompiledGraphIncompatibility::UnderDeclaredMemory {
            field: "device_bytes",
            declared: 512,
            reported: 1024,
        })
    );
    assert_eq!(reconcile_reported_memory(declared, declared), Ok(()));
}

#[test]
fn declared_memory_is_admitted_only_when_it_fits() {
    let provider = ProviderBinding::new("npu");
    let binding = segment_binding();
    let manager = MemoryManager::new(MemoryManagerConfig {
        max_runtime_bytes: Some(4096),
        ..MemoryManagerConfig::default()
    });
    assert_eq!(admit_declared_memory(&manager, &binding, &provider), Ok(()));

    let mut too_large = binding;
    too_large.memory.device_bytes = 8192;
    assert_eq!(
        admit_declared_memory(&manager, &too_large, &provider),
        Err(CompiledGraphIncompatibility::AdmissionRefused {
            placement: "device",
            bytes: 8192,
        })
    );
}

#[test]
fn fusion_pass_change_invalidates_compiled_graphs() {
    let mut binding = segment_binding();
    if let Some(segment) = binding.segment.as_mut() {
        segment.fusion_passes_version = FUSION_PASSES_VERSION + 1;
    }
    assert_eq!(
        match_segment(
            &binding,
            &matmul_silu_graph(),
            &instance_for(&binding),
            &report()
        ),
        Err(CompiledGraphIncompatibility::FusionPassesVersion {
            declared: FUSION_PASSES_VERSION + 1,
            runtime: FUSION_PASSES_VERSION,
        })
    );
}

#[test]
fn changed_boundary_tensor_is_not_an_approximate_match() {
    let mut binding = segment_binding();
    if let Some(segment) = binding.segment.as_mut() {
        segment.outputs = vec![boundary(&[1, 8])];
    }
    let outcome = match_segment(
        &binding,
        &matmul_silu_graph(),
        &instance_for(&binding),
        &report(),
    );
    assert!(
        matches!(
            outcome,
            Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
        ),
        "{outcome:?}"
    );
}

#[test]
fn missing_model_binding_is_ineligible() {
    let mut binding = segment_binding();
    binding.model = CompiledGraphModelBinding::Weights(BTreeMap::new());
    assert_eq!(
        binding.validate(),
        Err(CompiledGraphError::ModelBindingMissing)
    );
}

#[test]
fn instance_binding_matches_only_its_model_artifact() {
    let artifact = digest("model-artifact");
    let binding = CompiledGraphBinding {
        granularity: CompiledGraphGranularity::Instance,
        segment: None,
        model: CompiledGraphModelBinding::Artifact(artifact.clone()),
        toolchain: toolchain(),
        accelerator: accelerator(),
        memory: DeclaredMemory::default(),
    };
    let same = ModelInstanceIdentity {
        artifact: Some(artifact),
        weights: BTreeMap::new(),
    };
    assert_eq!(match_instance(&binding, &same, &report()), Ok(()));
    let other = ModelInstanceIdentity {
        artifact: Some(digest("another-model")),
        weights: BTreeMap::new(),
    };
    assert_eq!(
        match_instance(&binding, &other, &report()),
        Err(CompiledGraphIncompatibility::ModelArtifactMismatch)
    );
    assert_eq!(
        match_segment(&binding, &matmul_silu_graph(), &same, &report()),
        Err(CompiledGraphIncompatibility::NotASegmentBinding)
    );
}

#[test]
fn fused_names_must_be_on_the_closed_list() {
    let mut binding = segment_binding();
    if let Some(segment) = binding.segment.as_mut() {
        segment.operators = vec![operator("kernel-of-my-own", true), operator("silu", false)];
    }
    assert_eq!(
        binding.validate(),
        Err(CompiledGraphError::UnknownFusedNode {
            name: "kernel-of-my-own".into()
        })
    );
    if let Some(segment) = binding.segment.as_mut() {
        segment.operators = vec![operator("silu-mul", false)];
    }
    assert!(matches!(
        binding.validate(),
        Err(CompiledGraphError::Malformed { .. })
    ));
}

#[test]
fn incomplete_toolchain_is_ineligible() {
    let mut binding = segment_binding();
    binding.toolchain.driver = "  ".into();
    assert_eq!(
        binding.validate(),
        Err(CompiledGraphError::IncompleteIdentity {
            field: "toolchain.driver"
        })
    );
}

#[test]
fn binding_round_trips_through_its_canonical_json() {
    let binding = segment_binding();
    let value = binding.to_canonical_value().expect("canonical value");
    let parsed = CompiledGraphBinding::from_json(&value).expect("parses its own form");
    assert_eq!(parsed, binding);
}

#[test]
fn binding_json_refuses_unknown_and_missing_fields() {
    let mut value = segment_binding()
        .to_canonical_value()
        .expect("canonical value");
    value
        .as_object_mut()
        .expect("object")
        .insert("trusted".into(), serde_json::Value::Bool(true));
    assert_eq!(
        CompiledGraphBinding::from_json(&value),
        Err(CompiledGraphError::UnknownField {
            field: "binding.trusted".into()
        })
    );
    let mut without_model = segment_binding()
        .to_canonical_value()
        .expect("canonical value");
    without_model
        .as_object_mut()
        .expect("object")
        .remove("model");
    assert!(matches!(
        CompiledGraphBinding::from_json(&without_model),
        Err(CompiledGraphError::Malformed { .. })
    ));
}

#[test]
fn fixture_provider_composition_is_a_match_not_an_operator() {
    // A fixture Provider that "prepares" a compiled graph as the known
    // composition of two Reference CPU operators. The graph is the composition;
    // the binding is what the Provider declares for it.
    let binding = segment_binding();
    let matched = match_segment(
        &binding,
        &matmul_silu_graph(),
        &instance_for(&binding),
        &report(),
    );
    assert!(matched.is_ok());
    assert_eq!(binding.granularity, CompiledGraphGranularity::Segment);
}

#[test]
fn segment_operator_attributes_must_equal_the_node_attributes() {
    let mut binding = segment_binding();
    if let Some(segment) = binding.segment.as_mut() {
        segment.operators[1]
            .attributes
            .insert("alpha".into(), OperatorAttributeValue::Float(0.5));
    }
    let outcome = match_segment(
        &binding,
        &matmul_silu_graph(),
        &instance_for(&binding),
        &report(),
    );
    assert!(
        matches!(
            outcome,
            Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
        ),
        "{outcome:?}"
    );
}

/// A test graph. Each node is `(id, operator, inputs, outputs)`; every edge is
/// a `[1, 4]` float32 tensor, produced by the node listing it as an output and
/// consumed by each node listing it as an input.
fn graph_of(nodes: &[(&str, &str, &[&str], &[&str])]) -> ExecutionGraph {
    let mut graph = ExecutionGraph::new(
        ExecutionGraphId::new("segment"),
        ExecutionGraphPhase::Decode,
    );
    let mut edges: BTreeMap<String, TensorEdge> = BTreeMap::new();
    for &(id, operator, inputs, outputs) in nodes {
        let node_id = ExecutionNodeId::new(id);
        let mut node = ExecutionNode::new(
            node_id.clone(),
            OperatorId::magnetar(operator, 1, OperatorFamily::Tensor),
        );
        for &edge in inputs {
            node = node.with_input(TensorEdgeId::new(edge));
            edge_entry(&mut edges, edge)
                .consumers
                .insert(node_id.clone());
        }
        for &edge in outputs {
            node = node.with_output(TensorEdgeId::new(edge));
            edge_entry(&mut edges, edge).producer = Some(node_id.clone());
        }
        graph = graph.with_node(node);
    }
    edges
        .into_values()
        .fold(graph, |graph, edge| graph.with_edge(edge))
}

fn edge_entry<'a>(edges: &'a mut BTreeMap<String, TensorEdge>, id: &str) -> &'a mut TensorEdge {
    edges
        .entry(id.to_string())
        .or_insert_with(|| TensorEdge::new(TensorEdgeId::new(id), tensor(&[1, 4])))
}

fn input(index: usize) -> SegmentSource {
    SegmentSource::Input(index)
}

fn from_node(node: usize, port: usize) -> SegmentSource {
    SegmentSource::Node(node_port(node, port))
}

fn sub(inputs: Vec<SegmentSource>) -> SegmentOperator {
    SegmentOperator {
        inputs,
        ..operator("sub", false)
    }
}

fn signature(
    operators: Vec<SegmentOperator>,
    inputs: usize,
    output_ports: Vec<NodePort>,
) -> SegmentSignature {
    SegmentSignature {
        format_version: SEGMENT_SIGNATURE_FORMAT_VERSION,
        fusion_passes_version: FUSION_PASSES_VERSION,
        operators,
        inputs: vec![boundary(&[1, 4]); inputs],
        outputs: vec![boundary(&[1, 4]); output_ports.len()],
        output_ports,
    }
}

fn binding_with(segment: SegmentSignature) -> CompiledGraphBinding {
    CompiledGraphBinding {
        segment: Some(segment),
        ..segment_binding()
    }
}

fn match_graph(
    binding: &CompiledGraphBinding,
    graph: &ExecutionGraph,
) -> Result<SegmentMatch, CompiledGraphIncompatibility> {
    match_segment(binding, graph, &instance_for(binding), &report())
}

/// `h = sub(x, y); out = sub(<second operands>)`.
fn sub_chain(second: &[&str]) -> ExecutionGraph {
    graph_of(&[
        ("s1", "sub", &["x", "y"], &["h"]),
        ("s2", "sub", second, &["out"]),
    ])
}

#[test]
fn operand_order_of_an_internal_edge_is_part_of_the_signature() {
    // Same operators, attributes and boundary tensors; only the operand order
    // of the second node differs: `sub(h, x)` against `sub(x, h)`.
    let first = binding_with(signature(
        vec![
            sub(vec![input(0), input(1)]),
            sub(vec![from_node(0, 0), input(0)]),
        ],
        2,
        vec![node_port(1, 0)],
    ));
    let second = binding_with(signature(
        vec![
            sub(vec![input(0), input(1)]),
            sub(vec![input(0), from_node(0, 0)]),
        ],
        2,
        vec![node_port(1, 0)],
    ));
    let h_then_x = sub_chain(&["h", "x"]);
    let x_then_h = sub_chain(&["x", "h"]);
    assert!(match_graph(&first, &h_then_x).is_ok());
    assert!(matches!(
        match_graph(&first, &x_then_h),
        Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
    ));
    assert!(match_graph(&second, &x_then_h).is_ok());
    assert!(matches!(
        match_graph(&second, &h_then_x),
        Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
    ));
    assert_ne!(
        first.to_canonical_value().expect("canonical value"),
        second.to_canonical_value().expect("canonical value")
    );
}

#[test]
fn node_declaration_order_does_not_change_the_match() {
    // `z` produces `h` and `a` consumes it, so the topological order is z, a
    // whatever the order the nodes were declared in.
    let signature_binding = binding_with(signature(
        vec![
            sub(vec![input(0), input(1)]),
            sub(vec![from_node(0, 0), input(0)]),
        ],
        2,
        vec![node_port(1, 0)],
    ));
    let declared = graph_of(&[
        ("z", "sub", &["x", "y"], &["h"]),
        ("a", "sub", &["h", "x"], &["out"]),
    ]);
    let reversed = graph_of(&[
        ("a", "sub", &["h", "x"], &["out"]),
        ("z", "sub", &["x", "y"], &["h"]),
    ]);
    for graph in [&declared, &reversed] {
        let matched = match_graph(&signature_binding, graph).expect("same topology matches");
        assert_eq!(
            matched.nodes,
            vec![ExecutionNodeId::new("z"), ExecutionNodeId::new("a")]
        );
    }
}

#[test]
fn permuted_input_operands_are_refused() {
    let graph = graph_of(&[("s", "sub", &["x", "y"], &["out"])]);
    let straight = binding_with(signature(
        vec![sub(vec![input(0), input(1)])],
        2,
        vec![node_port(0, 0)],
    ));
    let permuted = binding_with(signature(
        vec![sub(vec![input(1), input(0)])],
        2,
        vec![node_port(0, 0)],
    ));
    assert!(match_graph(&straight, &graph).is_ok());
    assert!(matches!(
        match_graph(&permuted, &graph),
        Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
    ));
}

#[test]
fn permuted_output_ports_are_refused() {
    let graph = graph_of(&[("p", "pair", &["x", "y"], &["u", "v"])]);
    let pair = |ports: Vec<NodePort>| {
        binding_with(signature(
            vec![SegmentOperator {
                inputs: vec![input(0), input(1)],
                ..operator("pair", false)
            }],
            2,
            ports,
        ))
    };
    let in_order = pair(vec![node_port(0, 0), node_port(0, 1)]);
    let swapped = pair(vec![node_port(0, 1), node_port(0, 0)]);
    assert!(match_graph(&in_order, &graph).is_ok());
    assert!(matches!(
        match_graph(&swapped, &graph),
        Err(CompiledGraphIncompatibility::NoMatchingSegment { .. })
    ));
}

#[test]
fn signature_of_another_format_version_is_refused_whole() {
    let mut binding = segment_binding();
    if let Some(segment) = binding.segment.as_mut() {
        segment.format_version = SEGMENT_SIGNATURE_FORMAT_VERSION + 1;
    }
    assert_eq!(
        match_graph(&binding, &matmul_silu_graph()),
        Err(CompiledGraphIncompatibility::Invalid(
            CompiledGraphError::SignatureFormat {
                declared: SEGMENT_SIGNATURE_FORMAT_VERSION + 1,
                runtime: SEGMENT_SIGNATURE_FORMAT_VERSION,
            }
        ))
    );
}

#[test]
fn signature_json_carries_the_internal_wiring() {
    let binding = binding_with(signature(
        vec![
            sub(vec![input(0), input(1)]),
            sub(vec![from_node(0, 0), input(0)]),
        ],
        2,
        vec![node_port(1, 0)],
    ));
    let value = binding.to_canonical_value().expect("canonical value");
    assert_eq!(
        CompiledGraphBinding::from_json(&value).expect("parses its own form"),
        binding
    );
    let mut without_operands = value.clone();
    without_operands["segment"]["operators"][1]
        .as_object_mut()
        .expect("object")
        .remove("inputs");
    assert!(matches!(
        CompiledGraphBinding::from_json(&without_operands),
        Err(CompiledGraphError::Malformed { .. })
    ));
    let mut without_format = value;
    without_format["segment"]
        .as_object_mut()
        .expect("object")
        .remove("format_version");
    assert!(matches!(
        CompiledGraphBinding::from_json(&without_format),
        Err(CompiledGraphError::Malformed { .. })
    ));
}
