//! Fusion qualification harness (`qualify-fusion-and-optimized-attention`,
//! B06, tasks 2.1 and 2.2).
//!
//! A fusion pass in [`crate::graph_fusion`] replaces two or more graph nodes
//! with one fused node. [`qualify_pattern`] qualifies such a pass: it builds
//! the unfused graph of a pattern, applies the existing pass to obtain the
//! fused graph, runs both graphs on the Reference CPU Provider over seeded
//! inputs, and compares their outputs under a declared tolerance. It also
//! compares the cost each path declares (kernel launches, synchronization
//! points and intermediate workspace bytes), and records the outcome in a
//! [`QualificationReport`].
//!
//! The harness is pure and deterministic: the same inputs always produce the
//! same report. No Runtime path calls it. It is a qualification gate, not a
//! dispatch path.
//!
//! # Scope and limits
//!
//! - Covered patterns are the four passes that exist in `magnetar-graph`:
//!   `matmul-bias`, `matmul-residual`, `silu-mul` and `gated-matmul`
//!   ([`FusionPattern`]). RMSNorm plus residual and RoPE plus QKV have no
//!   fusion pass and are not covered.
//! - The Reference CPU fused Operators are defined as the unfused pair they
//!   replace (`run_invocation` in [`crate::reference_cpu`]). Their outputs are
//!   therefore bit-identical by construction. The harness checks the rewrite
//!   and the kernel wiring, not a numerically independent fused kernel.
//! - Costs are derived from the plans, not measured. Launches are graph nodes,
//!   synchronization points are dependency levels (see [`path_cost`]), and
//!   workspace is the byte size of the intermediate edges.
//! - Only `f32` tensors are supported, the only dtype the Reference CPU
//!   stores.

use std::collections::{BTreeMap, BTreeSet};

use crate::affinity::{FallbackClass, ProviderBinding, ResourceAffinity};
use crate::execution_graph::{
    ExecutionGraph, ExecutionGraphId, ExecutionGraphPhase, ExecutionNode, ExecutionNodeId,
    TensorEdge, TensorEdgeId,
};
use crate::graph_fusion::{
    GATED_MATMUL_OPERATOR, MATMUL_BIAS_OPERATOR, MATMUL_RESIDUAL_OPERATOR, SILU_MUL_OPERATOR,
    fuse_gated_matmul, fuse_matmul_bias, fuse_matmul_residual, fuse_silu_mul,
};
use crate::kernel::{KernelInvocation, KernelInvocationId, KernelResource, KernelResultStatus};
use crate::provider::Provider;
use crate::reference_cpu::{REFERENCE_CPU_PROVIDER_NAME, ReferenceCpuProvider};
use crate::tensor::HostTensor;
use crate::{
    ComputeDType, DTypeDescriptor, OperatorFamily, OperatorId, ShapeDescriptor, TensorDescriptor,
    TensorResourceDescriptor, TensorResourceId, initial_operator_catalog,
};

/// Prefix of the graph edges that hold weights. [`FusionPattern::fuse`] uses
/// it to recognise the bias of `matmul-bias`.
const WEIGHT_PREFIX: &str = "weight.";

/// Dimensions of a matmul pattern: `a` is `m x k`, weights are `k x n` and
/// the output is `m x n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulShape {
    /// Rows of `a` and of the output.
    pub m: u64,
    /// Columns of `a`, rows of the weights.
    pub k: u64,
    /// Columns of the weights and of the output.
    pub n: u64,
}

/// A fusion pattern covered by the harness. Each variant names the existing
/// pass in [`crate::graph_fusion`] that fuses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionPattern {
    /// `add(matmul(a, w), bias)`, fused by [`crate::graph_fusion::fuse_matmul_bias`].
    MatmulBias,
    /// `residual-add(residual, matmul(a, w))`, fused by
    /// [`crate::graph_fusion::fuse_matmul_residual`].
    MatmulResidual,
    /// `mul(silu(gate), up)`, fused by [`crate::graph_fusion::fuse_silu_mul`].
    SiluMul,
    /// `silu-mul(matmul(a, gate), matmul(a, up))`, fused by
    /// [`crate::graph_fusion::fuse_silu_mul`] then
    /// [`crate::graph_fusion::fuse_gated_matmul`].
    GatedMatmul,
}

impl FusionPattern {
    /// Every pattern the harness covers.
    pub const ALL: [FusionPattern; 4] = [
        FusionPattern::MatmulBias,
        FusionPattern::MatmulResidual,
        FusionPattern::SiluMul,
        FusionPattern::GatedMatmul,
    ];

    /// The pattern id, the name of the fused Operator it produces.
    pub const fn id(self) -> &'static str {
        match self {
            FusionPattern::MatmulBias => MATMUL_BIAS_OPERATOR,
            FusionPattern::MatmulResidual => MATMUL_RESIDUAL_OPERATOR,
            FusionPattern::SiluMul => SILU_MUL_OPERATOR,
            FusionPattern::GatedMatmul => GATED_MATMUL_OPERATOR,
        }
    }

    /// The unfused graph of this pattern for `shape`.
    pub fn unfused_graph(self, shape: MatmulShape) -> ExecutionGraph {
        match self {
            FusionPattern::MatmulBias => matmul_bias_graph(shape),
            FusionPattern::MatmulResidual => matmul_residual_graph(shape),
            FusionPattern::SiluMul => silu_mul_graph(shape),
            FusionPattern::GatedMatmul => gated_matmul_graph(shape),
        }
    }

    /// Applies the existing fusion pass(es) of this pattern to `unfused`.
    /// Returns the rewritten graph and the number of fusions applied. The
    /// passes return the graph unchanged when they refuse every candidate,
    /// and a pattern whose second pass refuses returns `unfused` with a
    /// count of zero.
    pub fn fuse(self, unfused: &ExecutionGraph) -> (ExecutionGraph, usize) {
        let (fused, count) = match self {
            FusionPattern::MatmulBias => {
                fuse_matmul_bias(unfused, |edge| edge.as_str().starts_with(WEIGHT_PREFIX))
            }
            FusionPattern::MatmulResidual => fuse_matmul_residual(unfused),
            FusionPattern::SiluMul => fuse_silu_mul(unfused),
            FusionPattern::GatedMatmul => {
                let (swiglu, silu) = fuse_silu_mul(unfused);
                let (gated, nodes) = fuse_gated_matmul(&swiglu);
                if nodes == 0 {
                    // The gate was refused: the graph is not the pattern's.
                    (unfused.clone(), 0)
                } else {
                    (gated, silu + nodes)
                }
            }
        };
        (fused, count)
    }
}

/// Declared tolerance of a comparison. An element passes when
/// `|fused - unfused| <= absolute + relative * |unfused|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    /// Absolute bound, in the tensor's units.
    pub absolute: f64,
    /// Relative bound against the unfused value.
    pub relative: f64,
}

/// Tolerance used by [`QualificationPolicy::default`].
pub const DEFAULT_TOLERANCE: Tolerance = Tolerance {
    absolute: 1e-5,
    relative: 1e-5,
};

/// What a qualification requires and allows.
#[derive(Debug, Clone, PartialEq)]
pub struct QualificationPolicy {
    /// Tolerance applied to every output element.
    pub tolerance: Tolerance,
    /// Reason the fused path may launch more kernels than the unfused path.
    /// A blank reason is no justification.
    pub launch_justification: Option<String>,
    /// Reason the fused path may hold more workspace bytes than the unfused
    /// path. A blank reason is no justification.
    pub workspace_justification: Option<String>,
}

impl Default for QualificationPolicy {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_TOLERANCE,
            launch_justification: None,
            workspace_justification: None,
        }
    }
}

/// One seeded input set: the shape comes from the pattern, the values from
/// `seed` and `magnitude`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualificationCase {
    /// Matmul dimensions of the pattern.
    pub shape: MatmulShape,
    /// Seed of the input generator.
    pub seed: u64,
    /// Largest absolute input value. A large magnitude makes sums and
    /// products large, and can overflow `f32`.
    pub magnitude: f32,
}

/// The inputs every pattern is qualified on: tail shapes that are not
/// multiples of any vector width, plus large-magnitude and overflowing cases.
pub fn default_cases() -> Vec<QualificationCase> {
    let tail = [
        MatmulShape { m: 1, k: 1, n: 1 },
        MatmulShape { m: 3, k: 37, n: 21 },
        MatmulShape {
            m: 2,
            k: 129,
            n: 33,
        },
    ];
    let mut cases: Vec<QualificationCase> = tail
        .iter()
        .flat_map(|&shape| {
            [1, 2].map(|seed| QualificationCase {
                shape,
                seed,
                magnitude: 1.0,
            })
        })
        .collect();
    let adversarial = MatmulShape { m: 3, k: 37, n: 21 };
    cases.push(QualificationCase {
        shape: adversarial,
        seed: 3,
        magnitude: 1e6,
    });
    cases.push(QualificationCase {
        shape: adversarial,
        seed: 4,
        magnitude: 1e30,
    });
    cases
}

/// The cost one path declares, derived from its graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PathCost {
    /// Kernel launches: one per graph node.
    pub launches: u64,
    /// Dependency barriers on the longest chain of nodes: the depth of the
    /// graph minus one.
    pub synchronization_points: u64,
    /// Bytes of the intermediate edges, produced by one node and read by
    /// another. A graph output is not counted.
    pub workspace_bytes: u64,
}

/// Classes of an `f32` value, so non-finite values compare explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueClass {
    /// A finite value.
    Finite,
    /// Not a number.
    Nan,
    /// Positive infinity.
    PositiveInfinity,
    /// Negative infinity.
    NegativeInfinity,
}

/// Classifies an `f32` value.
pub fn classify(value: f32) -> ValueClass {
    if value.is_nan() {
        ValueClass::Nan
    } else if value == f32::INFINITY {
        ValueClass::PositiveInfinity
    } else if value == f32::NEG_INFINITY {
        ValueClass::NegativeInfinity
    } else {
        ValueClass::Finite
    }
}

/// Error statistics of one output tensor pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    /// Largest `|fused - unfused|` over the finite pairs.
    pub max_abs_error: f64,
    /// Largest `|fused - unfused| / |unfused|`. A non-zero difference against
    /// an unfused zero is infinite.
    pub max_rel_error: f64,
    /// Whether every finite pair is within the tolerance.
    pub within_tolerance: bool,
}

impl ErrorStats {
    /// Statistics of no comparison: zero errors, within tolerance.
    pub const EMPTY: ErrorStats = ErrorStats {
        max_abs_error: 0.0,
        max_rel_error: 0.0,
        within_tolerance: true,
    };

    fn merge(self, other: ErrorStats) -> ErrorStats {
        ErrorStats {
            max_abs_error: self.max_abs_error.max(other.max_abs_error),
            max_rel_error: self.max_rel_error.max(other.max_rel_error),
            within_tolerance: self.within_tolerance && other.within_tolerance,
        }
    }
}

/// A pair of values whose classes differ, so one path is non-finite where
/// the other is not, or they are NaN and infinite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonFiniteMismatch {
    /// Flat index of the element in its tensor.
    pub index: usize,
    /// Class of the fused value.
    pub fused: ValueClass,
    /// Class of the unfused value.
    pub unfused: ValueClass,
}

/// Compares two flat `f32` tensors under `tolerance`.
///
/// Values of the same non-finite class (NaN with NaN, the same infinity) are
/// equal and are not compared. A pair with different classes fails with a
/// [`NonFiniteMismatch`]. Every other pair is compared against the tolerance.
///
/// # Errors
///
/// Returns [`NonFiniteMismatch`] at the first pair whose classes differ.
pub fn compare_values(
    fused: &[f32],
    unfused: &[f32],
    tolerance: Tolerance,
) -> Result<ErrorStats, NonFiniteMismatch> {
    let mut stats = ErrorStats::EMPTY;
    for (index, (&fused_value, &unfused_value)) in fused.iter().zip(unfused).enumerate() {
        let (fused_class, unfused_class) = (classify(fused_value), classify(unfused_value));
        if fused_class != unfused_class {
            return Err(NonFiniteMismatch {
                index,
                fused: fused_class,
                unfused: unfused_class,
            });
        }
        if fused_class != ValueClass::Finite {
            continue;
        }
        let (fused_value, unfused_value) = (f64::from(fused_value), f64::from(unfused_value));
        let difference = (fused_value - unfused_value).abs();
        let allowed = tolerance.absolute + tolerance.relative * unfused_value.abs();
        let relative = if unfused_value == 0.0 {
            if difference == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            difference / unfused_value.abs()
        };
        stats = stats.merge(ErrorStats {
            max_abs_error: difference,
            max_rel_error: relative,
            within_tolerance: difference <= allowed,
        });
    }
    Ok(stats)
}

/// Why two output tensors cannot be compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorMismatch {
    /// The shapes, or the element counts, differ.
    Shape,
    /// The values disagree on finiteness.
    NonFinite(NonFiniteMismatch),
}

/// Compares two output tensors: same shape first, then their values under
/// `tolerance` (see [`compare_values`]).
///
/// # Errors
///
/// Returns [`TensorMismatch::Shape`] when the shapes or element counts differ,
/// and [`TensorMismatch::NonFinite`] at the first non-finite disagreement.
pub fn compare_tensors(
    fused: &HostTensor,
    unfused: &HostTensor,
    tolerance: Tolerance,
) -> Result<ErrorStats, TensorMismatch> {
    if fused.shape != unfused.shape || fused.data.len() != unfused.data.len() {
        return Err(TensorMismatch::Shape);
    }
    compare_values(&fused.data, &unfused.data, tolerance).map_err(TensorMismatch::NonFinite)
}

/// Why a pattern is rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum RejectionReason {
    /// The pass applied no fusion, so there is nothing to qualify.
    NoFusionApplied,
    /// The fused and unfused graphs have different outputs, or an output
    /// with a different shape.
    OutputMismatch {
        /// The output edge that differs.
        edge: String,
    },
    /// The fused path is non-finite where the unfused path is not, or the
    /// reverse.
    NonFiniteMismatch {
        /// The output edge that differs.
        edge: String,
        /// The mismatch found.
        mismatch: NonFiniteMismatch,
    },
    /// A finite output element exceeds the tolerance.
    ToleranceExceeded {
        /// Largest absolute error observed.
        max_abs_error: f64,
        /// Largest relative error observed.
        max_rel_error: f64,
    },
    /// The fused path launches more kernels, with no justification.
    MoreLaunches {
        /// Launches of the fused path.
        fused: u64,
        /// Launches of the unfused path.
        unfused: u64,
    },
    /// The fused path holds more workspace, with no justification.
    MoreWorkspace {
        /// Workspace bytes of the fused path.
        fused: u64,
        /// Workspace bytes of the unfused path.
        unfused: u64,
    },
}

/// The verdict of a qualification.
#[derive(Debug, Clone, PartialEq)]
pub enum QualificationVerdict {
    /// The pattern meets the tolerance and the cost rules on every case.
    Qualified,
    /// The pattern fails on some case.
    Rejected {
        /// Why it fails.
        reason: RejectionReason,
    },
}

/// The record of one pattern's qualification.
#[derive(Debug, Clone, PartialEq)]
pub struct QualificationReport {
    /// The pattern id, see [`FusionPattern::id`].
    pub pattern: &'static str,
    /// The tolerance used.
    pub tolerance: Tolerance,
    /// Cases compared, up to and including the first rejected one.
    pub cases_checked: usize,
    /// Largest absolute error over the cases compared.
    pub max_abs_error: f64,
    /// Largest relative error over the cases compared.
    pub max_rel_error: f64,
    /// Largest cost of the fused path over the cases compared.
    pub fused: PathCost,
    /// Largest cost of the unfused path over the cases compared.
    pub unfused: PathCost,
    /// The verdict.
    pub verdict: QualificationVerdict,
}

/// Why the harness cannot produce a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HarnessError {
    /// The tolerance is negative or not finite.
    InvalidTolerance,
    /// A graph is malformed: it has a cycle, a dangling input or an edge
    /// without a shape.
    InvalidGraph {
        /// What is wrong.
        reason: String,
    },
    /// An edge is not `f32`.
    UnsupportedDType {
        /// The edge.
        edge: String,
    },
    /// A node's Operator has no Reference CPU advertisement.
    NoAdvertisement {
        /// The Operator name.
        operator: String,
    },
    /// A node's Reference CPU kernel did not succeed.
    KernelFailed {
        /// The node.
        node: String,
        /// The status the kernel reported.
        status: String,
    },
}

/// SplitMix64 step, a small deterministic generator.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a hash of an edge name, so each input gets its own stream.
fn fnv1a(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// `count` values in `[-magnitude, magnitude]`, determined by `seed` and the
/// edge `name`.
pub fn seeded_values(seed: u64, name: &str, count: usize, magnitude: f32) -> Vec<f32> {
    let mut state = seed ^ fnv1a(name);
    (0..count)
        .map(|_| {
            let unit = (splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
            ((unit * 2.0 - 1.0) * f64::from(magnitude)) as f32
        })
        .collect()
}

fn invalid(reason: impl Into<String>) -> HarnessError {
    HarnessError::InvalidGraph {
        reason: reason.into(),
    }
}

/// Cost of one path, derived from its graph.
///
/// # Errors
///
/// Returns [`HarnessError::InvalidGraph`] if the graph has a cycle or an
/// edge whose byte size cannot be computed.
pub fn path_cost(graph: &ExecutionGraph) -> Result<PathCost, HarnessError> {
    let producers = producers_of(graph);
    let consumed: BTreeSet<&TensorEdgeId> =
        graph.nodes.values().flat_map(|node| &node.inputs).collect();

    // Dependency level of each node: the longest chain of producers before
    // it. A DAG settles within as many passes as it has nodes.
    let mut level: BTreeMap<&ExecutionNodeId, u64> = graph.nodes.keys().map(|id| (id, 0)).collect();
    let mut settled = false;
    for _ in 0..=graph.nodes.len() {
        let mut changed = false;
        for (id, node) in &graph.nodes {
            let wanted = node
                .inputs
                .iter()
                .filter_map(|input| producers.get(input))
                .map(|producer| level[producer] + 1)
                .max()
                .unwrap_or(0);
            if wanted != level[id] {
                level.insert(id, wanted);
                changed = true;
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err(invalid("the graph has a cycle"));
    }

    let mut workspace_bytes = 0_u64;
    for (id, edge) in &graph.edges {
        if producers.contains_key(id) && consumed.contains(id) {
            let bytes = edge
                .descriptor
                .byte_size()
                .map_err(|error| invalid(format!("edge {id}: {error:?}")))?;
            workspace_bytes = workspace_bytes.saturating_add(bytes);
        }
    }

    Ok(PathCost {
        launches: graph.nodes.len() as u64,
        synchronization_points: level.values().copied().max().unwrap_or(0),
        workspace_bytes,
    })
}

/// The node producing each edge, from the nodes' outputs.
fn producers_of(graph: &ExecutionGraph) -> BTreeMap<&TensorEdgeId, &ExecutionNodeId> {
    graph
        .nodes
        .iter()
        .flat_map(|(id, node)| node.outputs.iter().map(move |output| (output, id)))
        .collect()
}

/// The edges a graph returns: produced by a node and read by none.
fn output_edges(graph: &ExecutionGraph) -> Vec<&TensorEdgeId> {
    let consumed: BTreeSet<&TensorEdgeId> =
        graph.nodes.values().flat_map(|node| &node.inputs).collect();
    producers_of(graph)
        .into_keys()
        .filter(|edge| !consumed.contains(edge))
        .collect()
}

/// Whether a justification is present and not blank.
fn justified(reason: Option<&str>) -> bool {
    reason.is_some_and(|reason| !reason.trim().is_empty())
}

/// The cost rule: the fused path may not launch more kernels or hold more
/// workspace than the unfused path, unless the policy justifies it.
pub fn cost_rejection(
    fused: PathCost,
    unfused: PathCost,
    policy: &QualificationPolicy,
) -> Option<RejectionReason> {
    if fused.launches > unfused.launches && !justified(policy.launch_justification.as_deref()) {
        return Some(RejectionReason::MoreLaunches {
            fused: fused.launches,
            unfused: unfused.launches,
        });
    }
    if fused.workspace_bytes > unfused.workspace_bytes
        && !justified(policy.workspace_justification.as_deref())
    {
        return Some(RejectionReason::MoreWorkspace {
            fused: fused.workspace_bytes,
            unfused: unfused.workspace_bytes,
        });
    }
    None
}

fn kernel_resource(edge: &TensorEdge) -> KernelResource {
    let descriptor = TensorResourceDescriptor::new(
        TensorResourceId::new(edge.id.as_str()),
        edge.descriptor.clone(),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    KernelResource::new(descriptor, crate::KernelMemoryClass::Host)
}

/// Runs `graph` on a fresh Reference CPU Provider. `inputs` holds the value
/// of every graph input. Returns the value of every graph output.
///
/// Nodes run in dependency order, lowest id first among ready nodes, so the
/// result does not depend on map iteration.
fn evaluate(
    graph: &ExecutionGraph,
    inputs: &BTreeMap<TensorEdgeId, HostTensor>,
) -> Result<BTreeMap<TensorEdgeId, HostTensor>, HarnessError> {
    for (id, edge) in &graph.edges {
        if edge.descriptor.dtype != DTypeDescriptor::portable(ComputeDType::Float32) {
            return Err(HarnessError::UnsupportedDType {
                edge: id.to_string(),
            });
        }
    }
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let catalog = initial_operator_catalog();
    let mut available: BTreeSet<TensorEdgeId> = BTreeSet::new();
    for (id, tensor) in inputs {
        executor.write_tensor(TensorResourceId::new(id.as_str()), tensor.clone());
        available.insert(id.clone());
    }

    let mut pending: Vec<&ExecutionNode> = graph.nodes.values().collect();
    while !pending.is_empty() {
        let Some(position) = pending
            .iter()
            .position(|node| node.inputs.iter().all(|input| available.contains(input)))
        else {
            return Err(invalid(
                "a node reads an edge that no input or node provides",
            ));
        };
        let node = pending.remove(position);
        // The graph's own operator identity (namespace, name, version and
        // family) selects the advertisement and the catalog entry. A name-only
        // match would run the built-in Reference CPU implementation for a
        // custom-namespace or unsupported-version operator and report
        // `Qualified` without executing what the graph declares.
        let name = node.operator.to_string();
        let advertisement = advertisements
            .iter()
            .find(|advertisement| advertisement.implemented_operator == node.operator)
            .ok_or_else(|| HarnessError::NoAdvertisement {
                operator: name.clone(),
            })?;
        let operator = catalog
            .get(&node.operator)
            .map_err(|_| HarnessError::NoAdvertisement {
                operator: name.clone(),
            })?;
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(node.id.as_str()),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .with_attributes(node.attributes.clone());
        for input in &node.inputs {
            let edge = graph
                .edges
                .get(input)
                .ok_or_else(|| invalid(format!("missing edge {input}")))?;
            invocation = invocation.with_input(kernel_resource(edge));
        }
        for output in &node.outputs {
            let edge = graph
                .edges
                .get(output)
                .ok_or_else(|| invalid(format!("missing edge {output}")))?;
            invocation = invocation.with_output(kernel_resource(edge));
        }
        let result = executor.execute_invocation(advertisement, operator, &invocation);
        if result.status != KernelResultStatus::Succeeded {
            return Err(HarnessError::KernelFailed {
                node: node.id.to_string(),
                status: format!("{:?}", result.status),
            });
        }
        available.extend(node.outputs.iter().cloned());
    }

    let mut outputs = BTreeMap::new();
    for edge in output_edges(graph) {
        let tensor = executor
            .read_tensor(&TensorResourceId::new(edge.as_str()))
            .ok_or_else(|| invalid(format!("output {edge} was not produced")))?;
        outputs.insert(edge.clone(), tensor);
    }
    Ok(outputs)
}

/// Values of the graph inputs for `case`: every edge that no node produces.
fn case_inputs(
    graph: &ExecutionGraph,
    case: &QualificationCase,
) -> Result<BTreeMap<TensorEdgeId, HostTensor>, HarnessError> {
    let produced = producers_of(graph);
    let mut inputs = BTreeMap::new();
    for (id, edge) in &graph.edges {
        if produced.contains_key(id) {
            continue;
        }
        let shape = &edge.descriptor.shape.dimensions;
        let count = shape
            .iter()
            .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim));
        let count = count
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| invalid(format!("input {id} has an unrepresentable shape")))?;
        let values = seeded_values(case.seed, id.as_str(), count, case.magnitude);
        let tensor = HostTensor::new(shape.clone(), values)
            .map_err(|error| invalid(format!("input {id}: {error:?}")))?;
        inputs.insert(id.clone(), tensor);
    }
    Ok(inputs)
}

/// The outcome of one case.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseOutcome {
    /// Error statistics over every output.
    pub stats: ErrorStats,
    /// Cost of the fused path.
    pub fused: PathCost,
    /// Cost of the unfused path.
    pub unfused: PathCost,
    /// The verdict on this case.
    pub verdict: QualificationVerdict,
}

/// Qualifies one fused graph against its unfused graph on one set of inputs.
///
/// `fusions` is the count the pass returned. Zero is a rejection: a pass that
/// applied nothing has not been qualified. The check order is fixed: no
/// fusion, output set, non-finite values, tolerance, then costs.
///
/// # Errors
///
/// Returns a [`HarnessError`] when a graph cannot be evaluated or the
/// tolerance is invalid. A rejected pattern is an `Ok` with
/// [`QualificationVerdict::Rejected`].
pub fn qualify_case(
    unfused: &ExecutionGraph,
    fused: &ExecutionGraph,
    fusions: usize,
    inputs: &BTreeMap<TensorEdgeId, HostTensor>,
    policy: &QualificationPolicy,
) -> Result<CaseOutcome, HarnessError> {
    check_tolerance(policy.tolerance)?;
    let unfused_cost = path_cost(unfused)?;
    let fused_cost = path_cost(fused)?;
    let reject = |stats: ErrorStats, reason: RejectionReason| CaseOutcome {
        stats,
        fused: fused_cost,
        unfused: unfused_cost,
        verdict: QualificationVerdict::Rejected { reason },
    };
    if fusions == 0 {
        return Ok(reject(ErrorStats::EMPTY, RejectionReason::NoFusionApplied));
    }

    let unfused_outputs = evaluate(unfused, inputs)?;
    let fused_outputs = evaluate(fused, inputs)?;
    if unfused_outputs.keys().ne(fused_outputs.keys()) {
        let edge = unfused_outputs
            .keys()
            .find(|edge| !fused_outputs.contains_key(*edge))
            .or_else(|| {
                fused_outputs
                    .keys()
                    .find(|edge| !unfused_outputs.contains_key(*edge))
            })
            .map_or_else(String::new, ToString::to_string);
        return Ok(reject(
            ErrorStats::EMPTY,
            RejectionReason::OutputMismatch { edge },
        ));
    }

    let mut stats = ErrorStats::EMPTY;
    for (edge, unfused_tensor) in &unfused_outputs {
        let fused_tensor = &fused_outputs[edge];
        match compare_tensors(fused_tensor, unfused_tensor, policy.tolerance) {
            Ok(edge_stats) => stats = stats.merge(edge_stats),
            Err(TensorMismatch::Shape) => {
                return Ok(reject(
                    stats,
                    RejectionReason::OutputMismatch {
                        edge: edge.to_string(),
                    },
                ));
            }
            Err(TensorMismatch::NonFinite(mismatch)) => {
                return Ok(reject(
                    stats,
                    RejectionReason::NonFiniteMismatch {
                        edge: edge.to_string(),
                        mismatch,
                    },
                ));
            }
        }
    }
    if !stats.within_tolerance {
        return Ok(reject(
            stats,
            RejectionReason::ToleranceExceeded {
                max_abs_error: stats.max_abs_error,
                max_rel_error: stats.max_rel_error,
            },
        ));
    }
    if let Some(reason) = cost_rejection(fused_cost, unfused_cost, policy) {
        return Ok(reject(stats, reason));
    }
    Ok(CaseOutcome {
        stats,
        fused: fused_cost,
        unfused: unfused_cost,
        verdict: QualificationVerdict::Qualified,
    })
}

fn check_tolerance(tolerance: Tolerance) -> Result<(), HarnessError> {
    let valid = |bound: f64| bound.is_finite() && bound >= 0.0;
    if valid(tolerance.absolute) && valid(tolerance.relative) {
        Ok(())
    } else {
        Err(HarnessError::InvalidTolerance)
    }
}

/// Qualifies `pattern` over `cases`. Each case builds the unfused graph,
/// applies the pattern's pass, and compares the two. The report stops at the
/// first rejected case.
///
/// # Errors
///
/// Returns a [`HarnessError`] when a graph cannot be built or evaluated, or
/// the tolerance is invalid.
pub fn qualify_pattern(
    pattern: FusionPattern,
    cases: &[QualificationCase],
    policy: &QualificationPolicy,
) -> Result<QualificationReport, HarnessError> {
    qualify_with(pattern.id(), cases, policy, |case| {
        let unfused = pattern.unfused_graph(case.shape);
        let (fused, fusions) = pattern.fuse(&unfused);
        Ok((unfused, fused, fusions))
    })
}

/// [`qualify_pattern`] for graphs supplied by `graphs`: for each case it
/// returns the unfused graph, the fused graph and the fusion count. The
/// report is built the same way; the report stops at the first rejected
/// case and takes the largest error and cost over the cases it compared.
///
/// # Errors
///
/// Returns a [`HarnessError`] when the tolerance is invalid, a graph cannot
/// be built or evaluated, or `graphs` fails.
pub fn qualify_with(
    pattern: &'static str,
    cases: &[QualificationCase],
    policy: &QualificationPolicy,
    mut graphs: impl FnMut(
        &QualificationCase,
    ) -> Result<(ExecutionGraph, ExecutionGraph, usize), HarnessError>,
) -> Result<QualificationReport, HarnessError> {
    check_tolerance(policy.tolerance)?;
    let mut report = QualificationReport {
        pattern,
        tolerance: policy.tolerance,
        cases_checked: 0,
        max_abs_error: 0.0,
        max_rel_error: 0.0,
        fused: PathCost::default(),
        unfused: PathCost::default(),
        verdict: QualificationVerdict::Qualified,
    };
    for case in cases {
        let (unfused, fused, fusions) = graphs(case)?;
        let inputs = case_inputs(&unfused, case)?;
        let outcome = qualify_case(&unfused, &fused, fusions, &inputs, policy)?;
        report.cases_checked += 1;
        report.max_abs_error = report.max_abs_error.max(outcome.stats.max_abs_error);
        report.max_rel_error = report.max_rel_error.max(outcome.stats.max_rel_error);
        report.fused = max_cost(report.fused, outcome.fused);
        report.unfused = max_cost(report.unfused, outcome.unfused);
        if let QualificationVerdict::Rejected { reason } = outcome.verdict {
            report.verdict = QualificationVerdict::Rejected { reason };
            break;
        }
    }
    Ok(report)
}

fn max_cost(a: PathCost, b: PathCost) -> PathCost {
    PathCost {
        launches: a.launches.max(b.launches),
        synchronization_points: a.synchronization_points.max(b.synchronization_points),
        workspace_bytes: a.workspace_bytes.max(b.workspace_bytes),
    }
}

fn matmul_bias_graph(shape: MatmulShape) -> ExecutionGraph {
    let (m, k, n) = (shape.m, shape.k, shape.n);
    graph(
        vec![
            node("proj", "matmul", &["a", "weight.w"], &["p"]),
            node("bias_add", "add", &["p", "weight.bias"], &["y"]),
        ],
        vec![
            edge("a", &[m, k]),
            edge("weight.w", &[k, n]),
            edge("p", &[m, n]),
            edge("weight.bias", &[n]),
            edge("y", &[m, n]),
        ],
    )
}

fn matmul_residual_graph(shape: MatmulShape) -> ExecutionGraph {
    let (m, k, n) = (shape.m, shape.k, shape.n);
    graph(
        vec![
            node("proj", "matmul", &["a", "weight.w"], &["p"]),
            node("res_add", "residual-add", &["res", "p"], &["y"]),
        ],
        vec![
            edge("a", &[m, k]),
            edge("weight.w", &[k, n]),
            edge("p", &[m, n]),
            edge("res", &[m, n]),
            edge("y", &[m, n]),
        ],
    )
}

fn silu_mul_graph(shape: MatmulShape) -> ExecutionGraph {
    let (m, n) = (shape.m, shape.n);
    graph(
        vec![
            node("act", "silu", &["gate"], &["sg"]),
            node("mul", "mul", &["sg", "up"], &["y"]),
        ],
        vec![
            edge("gate", &[m, n]),
            edge("sg", &[m, n]),
            edge("up", &[m, n]),
            edge("y", &[m, n]),
        ],
    )
}

fn gated_matmul_graph(shape: MatmulShape) -> ExecutionGraph {
    let (m, k, n) = (shape.m, shape.k, shape.n);
    graph(
        vec![
            node("gate_mm", "matmul", &["a", "weight.gate"], &["g"]),
            node("up_mm", "matmul", &["a", "weight.up"], &["u"]),
            node("act", "silu", &["g"], &["sg"]),
            node("mul", "mul", &["sg", "u"], &["y"]),
        ],
        vec![
            edge("a", &[m, k]),
            edge("weight.gate", &[k, n]),
            edge("weight.up", &[k, n]),
            edge("g", &[m, n]),
            edge("u", &[m, n]),
            edge("sg", &[m, n]),
            edge("y", &[m, n]),
        ],
    )
}

fn operator_family(operator: &str) -> OperatorFamily {
    match operator {
        "silu" | SILU_MUL_OPERATOR => OperatorFamily::Activation,
        "matmul" | MATMUL_BIAS_OPERATOR | MATMUL_RESIDUAL_OPERATOR | GATED_MATMUL_OPERATOR => {
            OperatorFamily::LinearAlgebra
        }
        _ => OperatorFamily::Tensor,
    }
}

fn node(id: &str, operator: &str, inputs: &[&str], outputs: &[&str]) -> ExecutionNode {
    let mut node = ExecutionNode::new(
        ExecutionNodeId::new(id),
        OperatorId::magnetar(operator, 1, operator_family(operator)),
    );
    for input in inputs {
        node = node.with_input(TensorEdgeId::new(*input));
    }
    for output in outputs {
        node = node.with_output(TensorEdgeId::new(*output));
    }
    node
}

fn edge(id: &str, shape: &[u64]) -> TensorEdge {
    TensorEdge::new(
        TensorEdgeId::new(id),
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.to_vec()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        ),
    )
}

fn graph(nodes: Vec<ExecutionNode>, edges: Vec<TensorEdge>) -> ExecutionGraph {
    let mut graph = ExecutionGraph::new(
        ExecutionGraphId::new("fusion-qualification"),
        ExecutionGraphPhase::Decode,
    );
    for node in nodes {
        graph = graph.with_node(node);
    }
    for edge in edges {
        graph = graph.with_edge(edge);
    }
    graph
}
