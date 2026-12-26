//! Refused fusions on the Runtime's graph path
//! (`qualify-fusion-and-optimized-attention` task 2.3): the graph cache fuses
//! for the Reference CPU Provider, a violated precondition leaves both graphs
//! as the Component built them, and the nodes left are planned with their own
//! unfused Operators' Kernels and, where the violated graph can run, run.

use super::*;
use crate::compute_types::{LayoutDescriptor, ViewDescriptor};
use crate::fusion_qualification::seeded_values;
use crate::operator_semantics::mul_broadcast;
use crate::reference_cpu::{add, matmul, mul, residual_add, silu};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Pattern {
    MatmulBias,
    MatmulResidual,
    SiluMul,
    GatedMatmul,
}

use Pattern::{GatedMatmul, MatmulBias, MatmulResidual, SiluMul};

const PATTERNS: [Pattern; 4] = [MatmulBias, MatmulResidual, SiluMul, GatedMatmul];

impl Pattern {
    fn fused_operator(self) -> &'static str {
        match self {
            MatmulBias => "matmul-bias",
            MatmulResidual => "matmul-residual",
            SiluMul => "silu-mul",
            GatedMatmul => "gated-matmul",
        }
    }

    /// Nodes of [`Self::parts`], and how many one fusion removes.
    fn node_counts(self) -> (usize, usize) {
        match self {
            GatedMatmul => (3, 2),
            _ => (2, 1),
        }
    }

    /// One candidate fusion, every node and edge id ending in `suffix`. The
    /// gated one starts from `silu-mul`, so that its refusal has no legal
    /// `silu`/`mul` fold to apply first.
    fn parts(self, suffix: &str) -> (Vec<ExecutionNode>, Vec<TensorEdge>) {
        let id = |name: &str| format!("{name}{suffix}");
        let node = |name: &str, operator: &str, inputs: &[&str], output: &str| {
            let family = match operator {
                "silu" | "silu-mul" => OperatorFamily::Activation,
                "matmul" => OperatorFamily::LinearAlgebra,
                _ => OperatorFamily::Tensor,
            };
            let mut node = ExecutionNode::new(
                ExecutionNodeId::new(id(name)),
                OperatorId::magnetar(operator, 1, family),
            )
            .with_output(TensorEdgeId::new(id(output)));
            for input in inputs {
                node = node.with_input(TensorEdgeId::new(id(input)));
            }
            node
        };
        let edge = |name: &str, shape: &[u64]| {
            TensorEdge::new(
                TensorEdgeId::new(id(name)),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(shape.to_vec()),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
            )
        };
        match self {
            MatmulBias => (
                vec![
                    node("proj", "matmul", &["x", "weight.w"], "p"),
                    node("bias_add", "add", &["p", "weight.bias"], "y"),
                ],
                vec![
                    edge("x", &[2, 3]),
                    edge("weight.w", &[3, 4]),
                    edge("p", &[2, 4]),
                    edge("weight.bias", &[4]),
                    edge("y", &[2, 4]),
                ],
            ),
            MatmulResidual => (
                vec![
                    node("proj", "matmul", &["x", "weight.w"], "p"),
                    node("res_add", "residual-add", &["res", "p"], "y"),
                ],
                vec![
                    edge("x", &[2, 3]),
                    edge("weight.w", &[3, 4]),
                    edge("p", &[2, 4]),
                    edge("res", &[2, 4]),
                    edge("y", &[2, 4]),
                ],
            ),
            SiluMul => (
                vec![
                    node("act", "silu", &["gate"], "sg"),
                    node("mul", "mul", &["sg", "up"], "y"),
                ],
                vec![
                    edge("gate", &[2, 4]),
                    edge("sg", &[2, 4]),
                    edge("up", &[2, 4]),
                    edge("y", &[2, 4]),
                ],
            ),
            GatedMatmul => (
                vec![
                    node("gate_mm", "matmul", &["a", "weight.wg"], "g"),
                    node("up_mm", "matmul", &["a", "weight.wu"], "u"),
                    node("swiglu", "silu-mul", &["g", "u"], "y"),
                ],
                vec![
                    edge("a", &[2, 3]),
                    edge("weight.wg", &[3, 4]),
                    edge("weight.wu", &[3, 4]),
                    edge("g", &[2, 4]),
                    edge("u", &[2, 4]),
                    edge("y", &[2, 4]),
                ],
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Violation {
    Alias,
    DType,
    StorageDType,
    View,
    Layout,
    Shape(&'static [u64]),
}

use Violation::{Alias, DType, Layout, Shape, StorageDType, View};

impl Violation {
    fn apply(self, graph: &mut ExecutionGraph, edge: &str) {
        let edge = graph
            .edges
            .get_mut(&TensorEdgeId::new(edge))
            .expect("the violated edge exists");
        let float16 = DTypeDescriptor::portable(ComputeDType::Float16);
        match self {
            Alias => edge.aliasing = TensorAliasing::MayAlias(edge.id.clone()),
            DType => edge.descriptor.dtype = float16,
            StorageDType => edge.descriptor.storage_dtype = Some(float16),
            View => {
                edge.descriptor.view = Some(ViewDescriptor::from_resource(
                    TensorResourceId::new("elsewhere"),
                    0,
                    [4, 1],
                ));
            }
            Layout => {
                edge.descriptor.layout = LayoutDescriptor::Strided {
                    strides_elements: vec![1, 2],
                    offset_elements: 0,
                };
            }
            Shape(dimensions) => {
                edge.descriptor.shape = ShapeDescriptor::new(dimensions.to_vec());
            }
        }
    }
}

/// What becomes of a refused graph on the Reference CPU Provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Unfused {
    /// A valid graph, planned and run.
    Runs,
    /// A valid graph the Provider cannot run: its Kernels take contiguous
    /// `f32` only, so the nodes touching the violated edge get none.
    NoKernel,
    /// The catalog's shape rules reject the graph itself, and it fails when
    /// run.
    Invalid,
    /// The catalog rejects the declared output shape, which the executor does
    /// not read: it takes output shapes from the inputs, so the graph runs.
    Misdeclared,
}

use Unfused::{Invalid, Misdeclared, NoKernel, Runs};

#[rustfmt::skip]
const CASES: &[(Pattern, &str, Violation, Unfused)] = &[
    (MatmulBias, "x", Alias, Runs),
    (MatmulBias, "weight.w", Alias, Runs),
    (MatmulBias, "p", Alias, Runs),
    (MatmulBias, "weight.bias", Alias, Runs),
    (MatmulBias, "y", Alias, Runs),
    (MatmulBias, "weight.bias", DType, NoKernel),
    (MatmulBias, "weight.bias", StorageDType, Runs),
    (MatmulBias, "weight.bias", View, Runs),
    (MatmulBias, "weight.bias", Layout, NoKernel),
    (MatmulBias, "y", Layout, NoKernel),
    (MatmulBias, "weight.bias", Shape(&[1, 4]), Runs),
    (MatmulBias, "weight.bias", Shape(&[3]), Invalid),
    (MatmulBias, "y", Shape(&[4, 2]), Misdeclared),
    (MatmulResidual, "x", Alias, Runs),
    (MatmulResidual, "p", Alias, Runs),
    (MatmulResidual, "res", Alias, Runs),
    (MatmulResidual, "y", Alias, Runs),
    (MatmulResidual, "res", DType, NoKernel),
    (MatmulResidual, "res", StorageDType, Runs),
    (MatmulResidual, "res", View, Runs),
    (MatmulResidual, "res", Layout, NoKernel),
    (MatmulResidual, "res", Shape(&[4, 2]), Invalid),
    (SiluMul, "gate", Alias, Runs),
    (SiluMul, "sg", Alias, Runs),
    (SiluMul, "up", Alias, Runs),
    (SiluMul, "y", Alias, Runs),
    (SiluMul, "up", DType, NoKernel),
    (SiluMul, "up", StorageDType, Runs),
    (SiluMul, "up", View, Runs),
    (SiluMul, "up", Layout, NoKernel),
    (SiluMul, "up", Shape(&[1]), Runs),
    (SiluMul, "up", Shape(&[4, 2]), Invalid),
    (SiluMul, "gate", Shape(&[8]), Invalid),
    (GatedMatmul, "a", Alias, Runs),
    (GatedMatmul, "weight.wg", Alias, Runs),
    (GatedMatmul, "weight.wu", Alias, Runs),
    (GatedMatmul, "g", Alias, Runs),
    (GatedMatmul, "u", Alias, Runs),
    (GatedMatmul, "y", Alias, Runs),
    (GatedMatmul, "u", DType, NoKernel),
    (GatedMatmul, "weight.wu", DType, NoKernel),
    (GatedMatmul, "u", StorageDType, Runs),
    (GatedMatmul, "u", View, Runs),
    (GatedMatmul, "u", Layout, NoKernel),
    (GatedMatmul, "weight.wu", Shape(&[4, 2]), Invalid),
];

fn graph(
    phase: ExecutionGraphPhase,
    parts: impl IntoIterator<Item = (Vec<ExecutionNode>, Vec<TensorEdge>)>,
) -> ExecutionGraph {
    let mut graph = ExecutionGraph::new(ExecutionGraphId::new("refusal"), phase);
    for (nodes, edges) in parts {
        for node in nodes {
            graph = graph.with_node(node);
        }
        for edge in edges {
            graph = graph.with_edge(edge);
        }
    }
    graph
}

/// The same candidate as a prefill and as a decode graph.
fn graphs(build: impl Fn(ExecutionGraphPhase) -> ExecutionGraph) -> FirstNativeComponentGraphs {
    let prefill = build(ExecutionGraphPhase::Prefill);
    let decode = build(ExecutionGraphPhase::Decode);
    FirstNativeComponentGraphs {
        prefill_node_count: prefill.nodes.len(),
        prefill,
        decode_node_count: decode.nodes.len(),
        decode,
    }
}

struct Harness {
    fixture: E2eFixture,
    runtime: Runtime,
    instance: ModelInstanceId,
    cache: ComponentGraphCache,
}

impl Harness {
    fn new() -> Self {
        let fixture = e2e_fixture().expect("fixture builds");
        let mut runtime = build_runtime_with_model_execution_engine(&fixture);
        let (instance, _) = load_fixture_instance(&fixture, &mut runtime).expect("loads");
        let cache = ComponentGraphCache::default();
        cache.set_fusion_provider(Some(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)));
        Self {
            fixture,
            runtime,
            instance,
            cache,
        }
    }

    fn fuse(&self, graphs: &FirstNativeComponentGraphs) -> FirstNativeComponentGraphs {
        self.cache.optimize(&self.runtime, graphs.clone())
    }

    fn plan(&self, graph: &ExecutionGraph) -> Result<PreparedExecutionPlan, E2eConformanceError> {
        let revision = require_ready_first_native_instance(&self.runtime, &self.instance)?
            .status()
            .mutation_version;
        prepare_first_native_plan_for_graph(
            &self.runtime,
            graph,
            &self.instance,
            revision,
            2,
            PreparedExecutionPlanGeneration::new(1),
            &ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        )
    }

    /// The Kernel the Runtime's planning selects for each node alone, `None`
    /// when it selects none. Each must be the node's own Operator's.
    fn kernels(&self, graph: &ExecutionGraph, case: &str) -> BTreeMap<String, Option<String>> {
        graph
            .nodes
            .iter()
            .map(|(node_id, node)| {
                let mut alone = graph.clone();
                alone.nodes.retain(|id, _| id == node_id);
                alone
                    .edges
                    .retain(|edge, _| node.inputs.contains(edge) || node.outputs.contains(edge));
                let kernel = match self.plan(&alone) {
                    Ok(plan) => {
                        let binding = &plan.node_bindings[0];
                        assert_eq!(binding.kernel.operator, node.operator, "{case}: {node_id}");
                        Some(binding.kernel.name.clone())
                    }
                    Err(
                        E2eConformanceError::KernelCoverageMissing { .. }
                        | E2eConformanceError::Unsupported { .. },
                    ) => None,
                    Err(error) => panic!("{case}: {node_id}: {error:?}"),
                };
                (node_id.as_str().to_owned(), kernel)
            })
            .collect()
    }

    /// Runs `graph` through the Runtime's executor under the plan it prepares.
    fn run(
        &mut self,
        graph: &ExecutionGraph,
        inputs: &BTreeMap<TensorEdgeId, HostTensor>,
    ) -> Result<BTreeMap<TensorEdgeId, HostTensor>, InferenceApiError> {
        let mut plan = self.plan(graph).expect("every node has a Kernel");
        let (_, values, _, _) = execute_first_native_graph(
            &mut self.runtime,
            &self.fixture,
            &self.instance,
            &KvCacheId::new("fusion-refusal").unwrap(),
            graph,
            &mut plan,
            inputs.clone(),
            None,
            None,
            &mut Vec::new(),
        )?;
        Ok(values)
    }
}

/// Seeded values for every edge no node produces, in its declared shape.
fn inputs(graph: &ExecutionGraph) -> BTreeMap<TensorEdgeId, HostTensor> {
    graph
        .edges
        .iter()
        .filter(|(id, _)| !graph.nodes.values().any(|node| node.outputs.contains(id)))
        .map(|(id, edge)| {
            let shape = edge.descriptor.shape.dimensions.clone();
            let count = shape.iter().product::<u64>() as usize;
            let values = seeded_values(7, id.as_str(), count, 1.0);
            (id.clone(), HostTensor::new(shape, values).unwrap())
        })
        .collect()
}

/// The unfused Operators' reference functions applied node by node, without
/// any graph machinery. `None` when the shapes do not compose.
fn reference(
    graph: &ExecutionGraph,
    mut values: BTreeMap<TensorEdgeId, HostTensor>,
) -> Option<BTreeMap<TensorEdgeId, HostTensor>> {
    for node_id in first_native_graph_execution_order(graph).unwrap() {
        let node = &graph.nodes[&node_id];
        let input = |index: usize| &values[&node.inputs[index]];
        let output = match node.operator.name() {
            "matmul" => matmul(input(0), input(1), false, false),
            "add" => add(input(0), input(1)),
            "residual-add" => residual_add(input(0), input(1)),
            "silu" => Ok(silu(input(0))),
            "mul" => mul_broadcast(input(0), input(1)),
            "silu-mul" => mul(&silu(input(0)), input(1)),
            other => panic!("no reference for {other}"),
        }
        .ok()?;
        values.insert(node.outputs[0].clone(), output);
    }
    Some(values)
}

fn bits(tensor: &HostTensor) -> (&[u64], Vec<u32>) {
    let data = tensor.data.iter().map(|value| value.to_bits()).collect();
    (&tensor.shape, data)
}

fn assert_matches_reference(
    harness: &mut Harness,
    original: &ExecutionGraph,
    run: &ExecutionGraph,
    outputs: &[&str],
    case: &str,
) {
    let inputs = inputs(original);
    let expected = reference(original, inputs.clone()).expect("the reference computes");
    let actual = harness
        .run(run, &inputs)
        .unwrap_or_else(|error| panic!("{case}: {error:?}"));
    for output in outputs {
        let edge = TensorEdgeId::new(*output);
        assert_eq!(
            bits(&actual[&edge]),
            bits(&expected[&edge]),
            "{case}: {output}"
        );
    }
}

fn operators(graph: &ExecutionGraph) -> Vec<&str> {
    graph
        .nodes
        .values()
        .map(|node| node.operator.name())
        .collect()
}

/// The control for every refusal below: untouched, each candidate is fused on
/// this path, planned with the fused Kernel and bit-identical.
#[test]
fn each_untouched_candidate_is_fused_on_the_runtime_path() {
    for pattern in PATTERNS {
        let case = format!("{pattern:?}");
        let mut harness = Harness::new();
        let original = graphs(|phase| graph(phase, [pattern.parts("")]));
        let fused = harness.fuse(&original);
        let (nodes, removed) = pattern.node_counts();
        for (graph, count) in [
            (&fused.prefill, fused.prefill_node_count),
            (&fused.decode, fused.decode_node_count),
        ] {
            assert_eq!(operators(graph), [pattern.fused_operator()], "{case}");
            assert_eq!(
                (graph.nodes.len(), count),
                (nodes - removed, nodes - removed)
            );
            assert_eq!(
                harness
                    .kernels(graph, &case)
                    .into_values()
                    .collect::<Vec<_>>(),
                [Some(pattern.fused_operator().to_owned())],
            );
        }
        // No rewrite is refused here, so each unfused node's Kernel must carry
        // its own Operator's name. The refusal cases below assert the same
        // equality per node; a rename of either side fails here first.
        for graph in [&original.prefill, &original.decode] {
            let kernels = harness.kernels(graph, &case);
            for (node_id, node) in &graph.nodes {
                assert_eq!(
                    kernels[node_id.as_str()],
                    Some(node.operator.name().to_owned()),
                    "{case}: {node_id}"
                );
            }
        }
        let stats = harness.cache.rewrite_stats();
        // Every candidate here is legal, so no rewrite is refused: the
        // refused count is pinned at exactly zero. The one fusion per graph
        // this test performs raises `checked` to two, and a fixture that
        // gains accepted rewrites only raises it further, so `checked` keeps
        // its floor (#596 box 3) while `refused` stays exact.
        assert_eq!(stats.refused, 0, "{case}");
        assert!(stats.checked >= 2, "{case}");
        assert_matches_reference(&mut harness, &original.decode, &fused.decode, &["y"], &case);
    }
}

#[test]
fn a_violated_precondition_keeps_both_graphs_and_their_unfused_kernels() {
    for &(pattern, edge, violation, unfused) in CASES {
        let case = format!("{pattern:?}, {violation:?} on {edge}");
        let mut harness = Harness::new();
        let original = graphs(|phase| {
            let mut graph = graph(phase, [pattern.parts("")]);
            violation.apply(&mut graph, edge);
            graph
        });
        let kept = harness.fuse(&original);
        assert!(
            kept.prefill == original.prefill,
            "{case}: prefill rewritten"
        );
        assert!(kept.decode == original.decode, "{case}: decode rewritten");
        let (nodes, _) = pattern.node_counts();
        assert_eq!(
            (kept.prefill_node_count, kept.decode_node_count),
            (nodes, nodes),
            "{case}"
        );
        let valid = matches!(unfused, Runs | NoKernel);
        let validation = original.decode.validate(shared_initial_operator_catalog());
        assert_eq!(validation.is_ok(), valid, "{case}: {validation:?}");
        // Refused by the pass itself, so there was no rewrite to check.
        let stats = harness.cache.rewrite_stats();
        assert_eq!(stats, GraphRewriteStats::default(), "{case}");

        for graph in [&kept.prefill, &kept.decode] {
            let kernels = harness.kernels(graph, &case);
            for (node_id, node) in &graph.nodes {
                let touched = node
                    .inputs
                    .iter()
                    .chain(&node.outputs)
                    .any(|id| id.as_str() == edge);
                let expected =
                    (!(unfused == NoKernel && touched)).then(|| node.operator.name().to_owned());
                assert_eq!(kernels[node_id.as_str()], expected, "{case}: {node_id}");
            }
        }

        match unfused {
            Runs | Misdeclared => {
                assert_matches_reference(
                    &mut harness,
                    &original.decode,
                    &kept.decode,
                    &["y"],
                    &case,
                );
            }
            NoKernel => assert!(
                matches!(
                    harness.plan(&kept.decode),
                    Err(E2eConformanceError::KernelCoverageMissing { .. }
                        | E2eConformanceError::Unsupported { .. })
                ),
                "{case}"
            ),
            Invalid => {
                let inputs = inputs(&kept.decode);
                assert!(reference(&kept.decode, inputs.clone()).is_none(), "{case}");
                assert!(harness.run(&kept.decode, &inputs).is_err(), "{case}");
            }
        }
    }
}

/// Two candidates in one graph, one legal and one violating, whichever of the
/// two the pass visits first. When the graph stays valid only the legal one is
/// rewritten; a violation that makes the graph invalid gets the legal rewrite
/// refused by the graph gate too, and the whole graph stays as it was.
#[test]
fn a_refused_candidate_is_left_as_it_was_beside_a_legal_one() {
    for pattern in PATTERNS {
        // The violated edge, a shape it may validly take but not be fused
        // with (where the Operator broadcasts), and an invalid one.
        let (edge, broadcast, invalid): (&str, Option<&[u64]>, &[u64]) = match pattern {
            MatmulBias => ("weight.bias", Some(&[1, 4]), &[3]),
            MatmulResidual => ("res", None, &[4, 2]),
            SiluMul => ("up", Some(&[1]), &[4, 2]),
            GatedMatmul => ("weight.wu", None, &[4, 2]),
        };
        let violations = [(Alias, true), (Layout, true), (Shape(invalid), false)]
            .into_iter()
            .chain(broadcast.map(|shape| (Shape(shape), true)));
        for (violation, valid) in violations {
            for (violating, legal) in [(".a", ".b"), (".b", ".a")] {
                let case = format!("{pattern:?}, {violation:?} on {edge}{violating}");
                let mut harness = Harness::new();
                let original = graphs(|phase| {
                    let mut graph = graph(phase, [pattern.parts(violating), pattern.parts(legal)]);
                    violation.apply(&mut graph, &format!("{edge}{violating}"));
                    graph
                });
                let result = harness.fuse(&original);
                let (nodes, removed) = pattern.node_counts();
                let left = 2 * nodes - if valid { removed } else { 0 };
                assert_eq!(
                    (result.prefill_node_count, result.decode_node_count),
                    (left, left),
                    "{case}"
                );
                if !valid {
                    assert!(result.prefill == original.prefill, "{case}: prefill");
                    assert!(result.decode == original.decode, "{case}: decode");
                    let stats = harness.cache.rewrite_stats();
                    // The legal candidate's rewrite is offered once per graph
                    // and the gate refuses it, the graph being invalid: exactly
                    // two refusals, one per graph. The violating candidate never
                    // reaches the gate (the pass refuses it on its own
                    // precondition), so it is not counted. A fixture that gains
                    // accepted rewrites only raises `checked`, which keeps its
                    // floor; `refused` stays pinned at the derived exact count.
                    assert!(stats.checked >= 2, "{case}");
                    assert_eq!(stats.refused, 2, "{case}");
                    continue;
                }
                for (graph, before) in [
                    (&result.prefill, &original.prefill),
                    (&result.decode, &original.decode),
                ] {
                    assert_eq!(graph.nodes.len(), left, "{case}");
                    let (refused_nodes, refused_edges) = pattern.parts(violating);
                    for node in &refused_nodes {
                        assert_eq!(
                            graph.nodes.get(&node.id),
                            before.nodes.get(&node.id),
                            "{case}"
                        );
                    }
                    for refused in &refused_edges {
                        let id = &refused.id;
                        assert_eq!(graph.edges.get(id), before.edges.get(id), "{case}: {id}");
                    }
                    let fused: Vec<_> = graph
                        .nodes
                        .values()
                        .filter(|node| node.operator.name() == pattern.fused_operator())
                        .filter(|node| node.id.as_str().ends_with(legal))
                        .collect();
                    assert_eq!(fused.len(), 1, "{case}: the legal candidate is fused");
                }
                if matches!(violation, Layout) {
                    // Prove the claim this branch relies on: the strided edge
                    // admits no contiguous-`f32` Kernel on the Reference CPU
                    // Provider. Every node that reads or writes it gets no
                    // Kernel, so the refused candidate cannot run and the kept
                    // graph admits no plan; the fused legal candidate beside it
                    // can, and matches the reference.
                    let strided = format!("{edge}{violating}");
                    for graph in [&result.prefill, &result.decode] {
                        let kernels = harness.kernels(graph, &case);
                        for (node_id, node) in &graph.nodes {
                            let touched = node
                                .inputs
                                .iter()
                                .chain(&node.outputs)
                                .any(|id| id.as_str() == strided);
                            let expected = (!touched).then(|| node.operator.name().to_owned());
                            assert_eq!(kernels[node_id.as_str()], expected, "{case}: {node_id}");
                        }
                        // No node touching the strided edge has a Kernel, so
                        // the missing coverage is the reason, not a dtype
                        // rejection (`Unsupported`).
                        assert!(
                            matches!(
                                harness.plan(graph),
                                Err(E2eConformanceError::KernelCoverageMissing { .. })
                            ),
                            "{case}: the kept graph admits no plan"
                        );
                    }
                    let fused = result
                        .decode
                        .nodes
                        .values()
                        .find(|node| {
                            node.operator.name() == pattern.fused_operator()
                                && node.id.as_str().ends_with(legal)
                        })
                        .expect("the legal candidate is fused")
                        .clone();
                    let mut runnable =
                        ExecutionGraph::new(result.decode.id.clone(), result.decode.phase);
                    for id in fused.inputs.iter().chain(&fused.outputs) {
                        let mut edge = result.decode.edges[id].clone();
                        edge.producer = None;
                        edge.consumers.clear();
                        runnable = runnable.with_edge(edge);
                    }
                    runnable = runnable.with_node(fused);
                    let output = format!("y{legal}");
                    assert_matches_reference(
                        &mut harness,
                        &original.decode,
                        &runnable,
                        &[output.as_str()],
                        &case,
                    );
                } else {
                    let outputs = [format!("y{violating}"), format!("y{legal}")];
                    let outputs = [outputs[0].as_str(), outputs[1].as_str()];
                    assert_matches_reference(
                        &mut harness,
                        &original.decode,
                        &result.decode,
                        &outputs,
                        &case,
                    );
                }
            }
        }
    }
}

/// A refused rewrite is reported outside tests: on the production path
/// (`ComponentGraphCache::optimize` with fusion on), the graph gate refuses
/// the legal candidate's rewrite because the graph is invalid, and the
/// refusal is counted in the production `GraphRewriteStats` (read back through
/// `rewrite_stats`, which is not `#[cfg(test)]`) and traced on stderr by
/// `count_rewrite`, which [`a_refusal_prints_its_trace`] checks.
///
/// Where #596 box 3's "every rewrite refused" relation (`refused == checked`)
/// lives now: an accepted rewrite raises `checked` alone, so the relation is
/// not an invariant of the fixture. It is pinned as exact counts instead:
/// `refused` is exactly two here (one per graph), in
/// `a_refused_candidate_is_left_as_it_was_beside_a_legal_one` and in
/// `refusal_trace_trigger`, and exactly zero in
/// `each_untouched_candidate_is_fused_on_the_runtime_path`.
#[test]
fn a_production_run_reports_a_refused_rewrite() {
    let harness = Harness::new();
    let original = graphs(|phase| {
        let mut graph = graph(phase, [MatmulBias.parts(".a"), MatmulBias.parts(".b")]);
        Shape(&[3]).apply(&mut graph, "weight.bias.a");
        graph
    });
    let kept = harness.fuse(&original);
    // The gate refused the legal rewrite, so both graphs are kept whole.
    assert!(kept.prefill == original.prefill, "prefill rewritten");
    assert!(kept.decode == original.decode, "decode rewritten");
    let stats = harness.cache.rewrite_stats();
    // The legal rewrite, once in each graph, was checked and refused; the
    // refused count is exact, and `checked` keeps its floor.
    assert!(stats.checked >= 2);
    assert_eq!(stats.refused, 2);
}

/// Triggers one graph-gate refusal per graph on the production path
/// (`ComponentGraphCache::optimize` with fusion on): the legal candidate's
/// rewrite is refused because the graph is invalid. [`a_refusal_prints_its_trace`]
/// runs this test as a subprocess to capture the trace the gate prints; run
/// directly, the trace goes to the test harness's own capture.
#[test]
fn refusal_trace_trigger() {
    let harness = Harness::new();
    let original = graphs(|phase| {
        let mut graph = graph(phase, [MatmulBias.parts(".a"), MatmulBias.parts(".b")]);
        Shape(&[3]).apply(&mut graph, "weight.bias.a");
        graph
    });
    let kept = harness.fuse(&original);
    assert!(kept.prefill == original.prefill, "prefill rewritten");
    assert!(kept.decode == original.decode, "decode rewritten");
    let stats = harness.cache.rewrite_stats();
    // The legal candidate's rewrite, offered once per graph and refused by
    // the gate: exactly two refusals, so exactly two traces are printed.
    assert!(stats.checked >= 2);
    assert_eq!(stats.refused, 2);
}

/// The gate prints a trace on every refusal (`count_rewrite`: `[graph gate]
/// warning: rewrite refused, graph kept: {refusal}`), which the counters alone
/// do not show. The harness captures a test's own output, so this runs
/// [`refusal_trace_trigger`] as a subprocess with `--nocapture` and asserts the
/// trace on its stderr, with no production change and no new dependency.
#[test]
fn a_refusal_prints_its_trace() {
    let exe = std::env::current_exe().expect("the test binary path");
    let output = std::process::Command::new(exe)
        .args(["refusal_trace_trigger", "--nocapture", "--test-threads=1"])
        .output()
        .expect("the test binary runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "refusal_trace_trigger failed: {stderr}"
    );
    let trace = "[graph gate] warning: rewrite refused, graph kept: ";
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|line| line.contains("[graph gate]"))
        .collect();
    // One trace per refused rewrite: the legal candidate's, in each graph.
    assert_eq!(lines.len(), 2, "expected one trace per graph: {stderr}");
    for line in lines {
        assert!(line.contains(trace), "unexpected trace line: {line}");
        // The gate refused the candidate because the graph is invalid.
        assert!(
            line.contains("candidate graph is invalid"),
            "unexpected refusal reason: {line}"
        );
    }
}

/// On the graph a Component builds (`silu` then `mul`), a violation of the
/// gated fusion alone leaves the legal `silu-mul` fold and both `matmul`s.
#[test]
fn a_refused_gated_fusion_keeps_the_legal_silu_mul_fold() {
    let build = |phase| {
        let (mut nodes, mut edges) = GatedMatmul.parts("");
        nodes.retain(|node| node.operator.name() != "silu-mul");
        for (node, operator, family, inputs, output) in [
            ("act", "silu", OperatorFamily::Activation, &["g"][..], "sg"),
            ("mul", "mul", OperatorFamily::Tensor, &["sg", "u"][..], "y"),
        ] {
            let mut node = ExecutionNode::new(
                ExecutionNodeId::new(node),
                OperatorId::magnetar(operator, 1, family),
            )
            .with_output(TensorEdgeId::new(output));
            for input in inputs {
                node = node.with_input(TensorEdgeId::new(*input));
            }
            nodes.push(node);
        }
        edges.push(TensorEdge::new(
            TensorEdgeId::new("sg"),
            TensorDescriptor::materialized(
                ShapeDescriptor::new(vec![2, 4]),
                DTypeDescriptor::portable(ComputeDType::Float32),
            ),
        ));
        graph(phase, [(nodes, edges)])
    };

    let harness = Harness::new();
    let fused = harness.fuse(&graphs(build));
    assert_eq!(operators(&fused.decode), ["gated-matmul"], "control");
    assert_eq!((fused.prefill_node_count, fused.decode_node_count), (1, 1));

    for (edge, violation) in [
        ("a", Alias),
        ("weight.wg", Alias),
        ("weight.wu", Alias),
        ("weight.wu", DType),
    ] {
        let case = format!("{violation:?} on {edge}");
        let mut harness = Harness::new();
        let original = graphs(|phase| {
            let mut graph = build(phase);
            violation.apply(&mut graph, edge);
            graph
        });
        let result = harness.fuse(&original);
        assert_eq!(
            (result.prefill_node_count, result.decode_node_count),
            (3, 3),
            "{case}"
        );
        for (graph, before) in [
            (&result.prefill, &original.prefill),
            (&result.decode, &original.decode),
        ] {
            assert_eq!(operators(graph), ["silu-mul", "matmul", "matmul"], "{case}");
            for matmul in ["gate_mm", "up_mm"] {
                let id = ExecutionNodeId::new(matmul);
                assert_eq!(graph.nodes.get(&id), before.nodes.get(&id), "{case}");
            }
        }
        if matches!(violation, Alias) {
            assert_matches_reference(
                &mut harness,
                &original.decode,
                &result.decode,
                &["y"],
                &case,
            );
        }
    }
}
