//! Compiled graph bindings, exact segment matching and memory admission
//! (`prepare-compiled-graph-artifacts` tasks 2.1 to 2.3; design D2 and D3;
//! spec `compiled-graph-artifact`).
//!
//! A compiled graph variant is a vendor-compiled program (an OpenVINO model, a
//! QNN context, ...) that may replace a contiguous segment of a prepared
//! execution graph, or a whole Model Instance. It is used only under an exact
//! condition, checked here:
//!
//! - its [`SegmentSignature`] equals a region of a prepared
//!   [`ExecutionGraph`] (operators, attributes, internal wiring and boundary
//!   tensors, operands and output ports in order), or its
//!   [`CompiledGraphModelBinding`] equals the Model Instance's identity;
//! - its fusion-pass version equals the Runtime's
//!   [`FUSION_PASSES_VERSION`] (C6, `docs/owner-decisions.md`), so a change of
//!   fusion pass fails closed;
//! - its toolchain and accelerator equal what the Provider reports;
//! - its declared memory is admitted before preparation and reconciled with
//!   the Provider's report after it.
//!
//! Every failure is a structured [`CompiledGraphIncompatibility`]: there is no
//! partial or approximate substitution. This module decides eligibility only.
//! It prepares, loads and dispatches nothing.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Number, Value};

use crate::ProviderBinding;
use crate::compute_types::{ComputeDType, DTypeDescriptor, LayoutDescriptor, TensorDescriptor};
use crate::execution_graph::{ExecutionGraph, ExecutionNodeId, TensorEdgeId, topological_order};
use crate::graph_fusion::{FUSED_NODE_NAMES, FUSION_PASSES_VERSION};
use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationOwner, MemoryAllocationRequest, MemoryManager,
    MemoryPlacement,
};
use crate::operator::{OperatorAttributeValue, OperatorId};

/// Whether a compiled graph replaces a segment of one prepared graph or a
/// whole Model Instance of the bound Model Artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompiledGraphGranularity {
    Segment,
    Instance,
}

/// Version of the segment signature's own format: which fields it carries and
/// what they mean. A signature declaring another version is refused whole, so
/// a change of format never matches a signature written under the old one.
pub const SEGMENT_SIGNATURE_FORMAT_VERSION: u32 = 2;

/// Output port `port` of the segment node at position `node` in
/// [`SegmentSignature::operators`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodePort {
    pub node: usize,
    pub port: usize,
}

/// Where one ordered operand of a segment node comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentSource {
    /// Input port `index` of the segment, that is `inputs[index]`.
    Input(usize),
    /// An output port of a node earlier in the segment: an internal edge.
    Node(NodePort),
}

/// One operator of a segment signature, in graph order. `fused` marks a node
/// the Runtime fuses (C10); a fused name must be on the closed list. `inputs`
/// are the node's operands, in operand order.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentOperator {
    pub namespace: String,
    pub name: String,
    pub version: u32,
    pub fused: bool,
    pub attributes: BTreeMap<String, OperatorAttributeValue>,
    pub inputs: Vec<SegmentSource>,
}

impl SegmentOperator {
    fn same_operator(&self, operator: &OperatorId) -> bool {
        self.namespace == operator.namespace()
            && self.name == operator.name()
            && self.version == operator.version()
    }
}

/// A boundary tensor of a segment: its shape and portable dtype, contiguous.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundaryTensor {
    pub shape: Vec<u64>,
    pub dtype: ComputeDType,
}

impl BoundaryTensor {
    fn matches(&self, descriptor: &TensorDescriptor) -> bool {
        descriptor.shape.dimensions == self.shape
            && descriptor.dtype == DTypeDescriptor::portable(self.dtype)
            && descriptor.layout == LayoutDescriptor::Contiguous
    }
}

/// The exact shape of a contiguous region of a prepared execution graph
/// (`prepare-compiled-graph-artifacts` D2). `fusion_passes_version` is the
/// version of the Runtime's fusion passes the region was built under (C6).
///
/// The internal wiring is part of the shape: each operator lists its operands
/// in order, and `output_ports` lists, in the order of `outputs`, the node port
/// each boundary output comes from. Input and output indices are numbered by
/// first occurrence when the region is read in topological order.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentSignature {
    pub format_version: u32,
    pub fusion_passes_version: u32,
    pub operators: Vec<SegmentOperator>,
    pub inputs: Vec<BoundaryTensor>,
    pub outputs: Vec<BoundaryTensor>,
    pub output_ports: Vec<NodePort>,
}

/// What the compiled graph was built for: a Model Artifact, or the exact
/// weights it embeds, by tensor name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledGraphModelBinding {
    Artifact(KernelBlobDigest),
    Weights(BTreeMap<String, KernelBlobDigest>),
}

/// Exact toolchain versions (SDK, compiler, driver, runtime).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolchainIdentity {
    pub sdk: String,
    pub compiler: String,
    pub driver: String,
    pub runtime: String,
}

impl ToolchainIdentity {
    fn fields(&self) -> [(&'static str, &str); 4] {
        [
            ("sdk", self.sdk.as_str()),
            ("compiler", self.compiler.as_str()),
            ("driver", self.driver.as_str()),
            ("runtime", self.runtime.as_str()),
        ]
    }
}

/// The accelerator a compiled graph targets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AcceleratorIdentity {
    pub vendor: String,
    pub generation: String,
}

/// Memory a compiled graph declares it needs, admitted before preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeclaredMemory {
    pub device_bytes: u64,
    pub host_bytes: u64,
}

/// The binding of one compiled graph variant (`prepare-compiled-graph-artifacts`
/// D2). A variant missing any part of it is ineligible: [`Self::validate`]
/// refuses it.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledGraphBinding {
    pub granularity: CompiledGraphGranularity,
    pub segment: Option<SegmentSignature>,
    pub model: CompiledGraphModelBinding,
    pub toolchain: ToolchainIdentity,
    pub accelerator: AcceleratorIdentity,
    pub memory: DeclaredMemory,
}

/// A malformed or incomplete binding. Its variant is never eligible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledGraphError {
    Malformed { field: String, reason: String },
    UnknownField { field: String },
    ModelBindingMissing,
    IncompleteIdentity { field: &'static str },
    GranularityMismatch { reason: &'static str },
    EmptySignature { field: &'static str },
    UnknownFusedNode { name: String },
    SignatureFormat { declared: u32, runtime: u32 },
}

/// Why a compiled graph may not be used on a plan, Model Instance or Device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledGraphIncompatibility {
    Invalid(CompiledGraphError),
    NotASegmentBinding,
    NotAnInstanceBinding,
    FusionPassesVersion {
        declared: u32,
        runtime: u32,
    },
    ModelArtifactMismatch,
    WeightDigestMismatch {
        tensor: String,
    },
    ToolchainMismatch {
        field: &'static str,
    },
    AcceleratorMismatch {
        field: &'static str,
    },
    GraphInvalid {
        reason: String,
    },
    NoMatchingSegment {
        reason: String,
    },
    AdmissionRefused {
        placement: &'static str,
        bytes: u64,
    },
    UnderDeclaredMemory {
        field: &'static str,
        declared: u64,
        reported: u64,
    },
}

impl From<CompiledGraphError> for CompiledGraphIncompatibility {
    fn from(error: CompiledGraphError) -> Self {
        Self::Invalid(error)
    }
}

/// What a Provider reports for a prepared compiled graph: the toolchain and
/// accelerator it actually runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilationProviderReport {
    pub toolchain: ToolchainIdentity,
    pub accelerator: AcceleratorIdentity,
}

/// The identity of a Model Instance: its Model Artifact digest, if known, and
/// the digests of its resident weights by tensor name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelInstanceIdentity {
    pub artifact: Option<KernelBlobDigest>,
    pub weights: BTreeMap<String, KernelBlobDigest>,
}

/// The nodes of a prepared execution graph a segment matched, in graph order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentMatch {
    pub nodes: Vec<ExecutionNodeId>,
}

impl CompiledGraphBinding {
    /// Checks the binding is complete and internally consistent. A variant
    /// that fails here is ineligible for every Model Instance.
    pub fn validate(&self) -> Result<(), CompiledGraphError> {
        match (self.granularity, &self.segment) {
            (CompiledGraphGranularity::Segment, Some(segment)) => segment.validate()?,
            (CompiledGraphGranularity::Segment, None) => {
                return Err(CompiledGraphError::GranularityMismatch {
                    reason: "a segment binding needs a segment signature",
                });
            }
            (CompiledGraphGranularity::Instance, Some(_)) => {
                return Err(CompiledGraphError::GranularityMismatch {
                    reason: "an instance binding takes no segment signature",
                });
            }
            (CompiledGraphGranularity::Instance, None) => {}
        }
        match &self.model {
            CompiledGraphModelBinding::Artifact(digest) if digest.is_well_formed() => {}
            CompiledGraphModelBinding::Artifact(_) => {
                return Err(CompiledGraphError::Malformed {
                    field: "model.artifact".into(),
                    reason: "digest is not well formed".into(),
                });
            }
            CompiledGraphModelBinding::Weights(weights) => {
                if weights.is_empty() {
                    return Err(CompiledGraphError::ModelBindingMissing);
                }
                for (tensor, digest) in weights {
                    if !digest.is_well_formed() {
                        return Err(CompiledGraphError::Malformed {
                            field: format!("model.weights.{tensor}"),
                            reason: "digest is not well formed".into(),
                        });
                    }
                }
            }
        }
        for (field, value) in self.toolchain.fields() {
            if value.trim().is_empty() {
                return Err(CompiledGraphError::IncompleteIdentity {
                    field: toolchain_field(field),
                });
            }
        }
        if self.accelerator.vendor.trim().is_empty() {
            return Err(CompiledGraphError::IncompleteIdentity {
                field: "accelerator.vendor",
            });
        }
        if self.accelerator.generation.trim().is_empty() {
            return Err(CompiledGraphError::IncompleteIdentity {
                field: "accelerator.generation",
            });
        }
        Ok(())
    }

    /// The canonical JSON form of the binding. Keys are sorted (the maps are
    /// `BTreeMap`s), so the bytes of an envelope that embeds it are stable.
    pub fn to_canonical_value(&self) -> Result<Value, CompiledGraphError> {
        let mut root = Map::new();
        root.insert(
            "granularity".into(),
            Value::String(
                match self.granularity {
                    CompiledGraphGranularity::Segment => "segment",
                    CompiledGraphGranularity::Instance => "instance",
                }
                .into(),
            ),
        );
        if let Some(segment) = &self.segment {
            root.insert("segment".into(), segment.to_canonical_value()?);
        }
        let mut model = Map::new();
        match &self.model {
            CompiledGraphModelBinding::Artifact(digest) => {
                model.insert("artifact".into(), digest_value(digest));
            }
            CompiledGraphModelBinding::Weights(weights) => {
                let weights: Map<String, Value> = weights
                    .iter()
                    .map(|(tensor, digest)| (tensor.clone(), digest_value(digest)))
                    .collect();
                model.insert("weights".into(), Value::Object(weights));
            }
        }
        root.insert("model".into(), Value::Object(model));
        root.insert(
            "toolchain".into(),
            string_object(self.toolchain.fields().map(|(k, v)| (k, v.to_string()))),
        );
        root.insert(
            "accelerator".into(),
            string_object([
                ("vendor", self.accelerator.vendor.clone()),
                ("generation", self.accelerator.generation.clone()),
            ]),
        );
        let mut memory = Map::new();
        memory.insert("device_bytes".into(), Value::from(self.memory.device_bytes));
        memory.insert("host_bytes".into(), Value::from(self.memory.host_bytes));
        root.insert("memory".into(), Value::Object(memory));
        Ok(Value::Object(root))
    }

    /// Parses a binding from the JSON object an envelope holds. Unknown keys
    /// are refused: a binding never carries a field the Runtime does not check.
    pub fn from_json(value: &Value) -> Result<Self, CompiledGraphError> {
        let object = object_of(value, "binding")?;
        known_fields(
            object,
            "binding",
            &[
                "granularity",
                "segment",
                "model",
                "toolchain",
                "accelerator",
                "memory",
            ],
        )?;
        let granularity = match string_of(object, "granularity", "binding")? {
            "segment" => CompiledGraphGranularity::Segment,
            "instance" => CompiledGraphGranularity::Instance,
            other => {
                return Err(malformed(
                    "binding.granularity",
                    format!("unknown granularity '{other}'"),
                ));
            }
        };
        let segment = object
            .get("segment")
            .map(SegmentSignature::from_json)
            .transpose()?;

        let model_object = object_of(required(object, "model", "binding")?, "binding.model")?;
        let model = match (model_object.get("artifact"), model_object.get("weights")) {
            (Some(artifact), None) => {
                known_fields(model_object, "binding.model", &["artifact"])?;
                CompiledGraphModelBinding::Artifact(digest_of(artifact, "binding.model.artifact")?)
            }
            (None, Some(weights)) => {
                known_fields(model_object, "binding.model", &["weights"])?;
                let weights = object_of(weights, "binding.model.weights")?;
                let mut parsed = BTreeMap::new();
                for (tensor, digest) in weights {
                    parsed.insert(
                        tensor.clone(),
                        digest_of(digest, &format!("binding.model.weights.{tensor}"))?,
                    );
                }
                CompiledGraphModelBinding::Weights(parsed)
            }
            _ => return Err(CompiledGraphError::ModelBindingMissing),
        };

        let toolchain_object = object_of(
            required(object, "toolchain", "binding")?,
            "binding.toolchain",
        )?;
        known_fields(
            toolchain_object,
            "binding.toolchain",
            &["sdk", "compiler", "driver", "runtime"],
        )?;
        let toolchain = ToolchainIdentity {
            sdk: string_of(toolchain_object, "sdk", "binding.toolchain")?.into(),
            compiler: string_of(toolchain_object, "compiler", "binding.toolchain")?.into(),
            driver: string_of(toolchain_object, "driver", "binding.toolchain")?.into(),
            runtime: string_of(toolchain_object, "runtime", "binding.toolchain")?.into(),
        };

        let accelerator_object = object_of(
            required(object, "accelerator", "binding")?,
            "binding.accelerator",
        )?;
        known_fields(
            accelerator_object,
            "binding.accelerator",
            &["vendor", "generation"],
        )?;
        let accelerator = AcceleratorIdentity {
            vendor: string_of(accelerator_object, "vendor", "binding.accelerator")?.into(),
            generation: string_of(accelerator_object, "generation", "binding.accelerator")?.into(),
        };

        let memory_object = object_of(required(object, "memory", "binding")?, "binding.memory")?;
        known_fields(
            memory_object,
            "binding.memory",
            &["device_bytes", "host_bytes"],
        )?;
        let memory = DeclaredMemory {
            device_bytes: u64_of(memory_object, "device_bytes", "binding.memory")?,
            host_bytes: u64_of(memory_object, "host_bytes", "binding.memory")?,
        };

        let binding = Self {
            granularity,
            segment,
            model,
            toolchain,
            accelerator,
            memory,
        };
        binding.validate()?;
        Ok(binding)
    }
}

impl SegmentSignature {
    /// Checks the signature names a non-empty region and that every fused
    /// node is on the closed list (C10). A node on the list must be marked
    /// fused, and a fused node must be on the list.
    pub fn validate(&self) -> Result<(), CompiledGraphError> {
        if self.format_version != SEGMENT_SIGNATURE_FORMAT_VERSION {
            return Err(CompiledGraphError::SignatureFormat {
                declared: self.format_version,
                runtime: SEGMENT_SIGNATURE_FORMAT_VERSION,
            });
        }
        if self.operators.is_empty() {
            return Err(CompiledGraphError::EmptySignature {
                field: "segment.operators",
            });
        }
        if self.outputs.is_empty() {
            return Err(CompiledGraphError::EmptySignature {
                field: "segment.outputs",
            });
        }
        if self.output_ports.len() != self.outputs.len() {
            return Err(malformed(
                "segment.output_ports",
                "one port is needed per output tensor",
            ));
        }
        for (index, operator) in self.operators.iter().enumerate() {
            for source in &operator.inputs {
                match *source {
                    SegmentSource::Input(input) if input < self.inputs.len() => {}
                    SegmentSource::Input(_) => {
                        return Err(malformed(
                            "segment.operators[].inputs",
                            "input index is out of range",
                        ));
                    }
                    SegmentSource::Node(port) if port.node < index => {}
                    SegmentSource::Node(_) => {
                        return Err(malformed(
                            "segment.operators[].inputs",
                            "an operand must come from an earlier node",
                        ));
                    }
                }
            }
        }
        if self
            .output_ports
            .iter()
            .any(|port| port.node >= self.operators.len())
        {
            return Err(malformed(
                "segment.output_ports",
                "node index is out of range",
            ));
        }
        for operator in &self.operators {
            let listed = FUSED_NODE_NAMES.contains(&operator.name.as_str());
            if operator.fused && !listed {
                return Err(CompiledGraphError::UnknownFusedNode {
                    name: operator.name.clone(),
                });
            }
            if listed && !operator.fused {
                return Err(CompiledGraphError::Malformed {
                    field: "segment.operators".into(),
                    reason: format!(
                        "'{}' is a fused node name and must be marked fused",
                        operator.name
                    ),
                });
            }
        }
        Ok(())
    }

    fn to_canonical_value(&self) -> Result<Value, CompiledGraphError> {
        let mut object = Map::new();
        object.insert("format_version".into(), Value::from(self.format_version));
        object.insert(
            "fusion_passes_version".into(),
            Value::from(self.fusion_passes_version),
        );
        let mut operators = Vec::with_capacity(self.operators.len());
        for operator in &self.operators {
            let mut attributes = Map::new();
            for (key, value) in &operator.attributes {
                attributes.insert(key.clone(), attribute_value(value)?);
            }
            let mut entry = Map::new();
            entry.insert(
                "namespace".into(),
                Value::String(operator.namespace.clone()),
            );
            entry.insert("name".into(), Value::String(operator.name.clone()));
            entry.insert("version".into(), Value::from(operator.version));
            entry.insert("fused".into(), Value::Bool(operator.fused));
            entry.insert("attributes".into(), Value::Object(attributes));
            entry.insert(
                "inputs".into(),
                Value::Array(operator.inputs.iter().map(source_value).collect()),
            );
            operators.push(Value::Object(entry));
        }
        object.insert("operators".into(), Value::Array(operators));
        object.insert("inputs".into(), boundary_values(&self.inputs));
        object.insert("outputs".into(), boundary_values(&self.outputs));
        object.insert(
            "output_ports".into(),
            Value::Array(self.output_ports.iter().map(port_value).collect()),
        );
        Ok(Value::Object(object))
    }

    fn from_json(value: &Value) -> Result<Self, CompiledGraphError> {
        let object = object_of(value, "binding.segment")?;
        known_fields(
            object,
            "binding.segment",
            &[
                "format_version",
                "fusion_passes_version",
                "operators",
                "inputs",
                "outputs",
                "output_ports",
            ],
        )?;
        let format_version = u32_of(object, "format_version", "binding.segment")?;
        let fusion_passes_version = u32_of(object, "fusion_passes_version", "binding.segment")?;
        let operators = array_of(
            required(object, "operators", "binding.segment")?,
            "segment.operators",
        )?
        .iter()
        .map(segment_operator_from_json)
        .collect::<Result<Vec<_>, _>>()?;
        let inputs = boundary_list(object, "inputs")?;
        let outputs = boundary_list(object, "outputs")?;
        let output_ports = array_of(
            required(object, "output_ports", "binding.segment")?,
            "segment.output_ports",
        )?
        .iter()
        .map(|value| port_from_json(value, "segment.output_ports[]"))
        .collect::<Result<Vec<_>, _>>()?;
        let signature = Self {
            format_version,
            fusion_passes_version,
            operators,
            inputs,
            outputs,
            output_ports,
        };
        signature.validate()?;
        Ok(signature)
    }
}

/// Eligibility of a binding on a Provider: the toolchain and accelerator the
/// Provider reports must equal the declared ones, field by field.
pub fn check_provider_report(
    binding: &CompiledGraphBinding,
    report: &CompilationProviderReport,
) -> Result<(), CompiledGraphIncompatibility> {
    for ((field, declared), (_, reported)) in binding
        .toolchain
        .fields()
        .into_iter()
        .zip(report.toolchain.fields())
    {
        if declared != reported {
            return Err(CompiledGraphIncompatibility::ToolchainMismatch {
                field: toolchain_field(field),
            });
        }
    }
    if binding.accelerator.vendor != report.accelerator.vendor {
        return Err(CompiledGraphIncompatibility::AcceleratorMismatch { field: "vendor" });
    }
    if binding.accelerator.generation != report.accelerator.generation {
        return Err(CompiledGraphIncompatibility::AcceleratorMismatch {
            field: "generation",
        });
    }
    Ok(())
}

/// Checks the model binding against a Model Instance: the Model Artifact
/// digest, or every bound weight digest by tensor name.
fn check_model(
    binding: &CompiledGraphBinding,
    instance: &ModelInstanceIdentity,
) -> Result<(), CompiledGraphIncompatibility> {
    match &binding.model {
        CompiledGraphModelBinding::Artifact(digest) => {
            if instance.artifact.as_ref() != Some(digest) {
                return Err(CompiledGraphIncompatibility::ModelArtifactMismatch);
            }
        }
        CompiledGraphModelBinding::Weights(weights) => {
            for (tensor, digest) in weights {
                if instance.weights.get(tensor) != Some(digest) {
                    return Err(CompiledGraphIncompatibility::WeightDigestMismatch {
                        tensor: tensor.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Whether a whole-instance compiled graph may replace every graph of
/// `instance`: the binding is an instance binding, its model matches and its
/// toolchain and accelerator match the Provider's report.
pub fn match_instance(
    binding: &CompiledGraphBinding,
    instance: &ModelInstanceIdentity,
    report: &CompilationProviderReport,
) -> Result<(), CompiledGraphIncompatibility> {
    binding.validate()?;
    if binding.granularity != CompiledGraphGranularity::Instance {
        return Err(CompiledGraphIncompatibility::NotAnInstanceBinding);
    }
    check_model(binding, instance)?;
    check_provider_report(binding, report)
}

/// Whether a segment compiled graph may replace a contiguous region of a
/// prepared `graph`. Checks, in order: the binding, its granularity, the
/// fusion-pass version (C6), the model, the Provider's toolchain and
/// accelerator, and then the region itself. The region is searched in the
/// graph's topological order: its operators and attributes must equal the
/// signature's in sequence, its internal wiring (each node's operands in
/// order, and the output ports) must equal the signature's, and its boundary
/// tensors must equal the signature's inputs and outputs in order.
pub fn match_segment(
    binding: &CompiledGraphBinding,
    graph: &ExecutionGraph,
    instance: &ModelInstanceIdentity,
    report: &CompilationProviderReport,
) -> Result<SegmentMatch, CompiledGraphIncompatibility> {
    binding.validate()?;
    if binding.granularity != CompiledGraphGranularity::Segment {
        return Err(CompiledGraphIncompatibility::NotASegmentBinding);
    }
    let Some(signature) = binding.segment.as_ref() else {
        return Err(CompiledGraphError::GranularityMismatch {
            reason: "a segment binding needs a segment signature",
        }
        .into());
    };
    if signature.fusion_passes_version != FUSION_PASSES_VERSION {
        return Err(CompiledGraphIncompatibility::FusionPassesVersion {
            declared: signature.fusion_passes_version,
            runtime: FUSION_PASSES_VERSION,
        });
    }
    check_model(binding, instance)?;
    check_provider_report(binding, report)?;
    find_segment(signature, graph)
}

fn find_segment(
    signature: &SegmentSignature,
    graph: &ExecutionGraph,
) -> Result<SegmentMatch, CompiledGraphIncompatibility> {
    let order =
        topological_order(graph).map_err(|error| CompiledGraphIncompatibility::GraphInvalid {
            reason: format!("{error:?}"),
        })?;
    let length = signature.operators.len();
    let mut reason = String::from("the graph has fewer nodes than the signature");
    if order.len() >= length {
        reason = String::from("no node sequence has the signature's operators and attributes");
        for start in 0..=order.len() - length {
            let window = &order[start..start + length];
            let operators_match = window
                .iter()
                .zip(&signature.operators)
                .all(|(id, expected)| {
                    let node = &graph.nodes[id];
                    expected.same_operator(&node.operator) && expected.attributes == node.attributes
                });
            if !operators_match {
                continue;
            }
            match topology_mismatch(signature, graph, window) {
                None => {
                    return Ok(SegmentMatch {
                        nodes: window.to_vec(),
                    });
                }
                Some(why) => reason = why,
            }
        }
    }
    Err(CompiledGraphIncompatibility::NoMatchingSegment { reason })
}

/// The wiring of a window of a graph, numbered the way a signature numbers it:
/// the operands of each node in order, the segment inputs and the output
/// ports, with their boundary tensors, in order of first occurrence.
struct WindowWiring<'a> {
    operands: Vec<Vec<SegmentSource>>,
    inputs: Vec<&'a TensorEdgeId>,
    output_ports: Vec<NodePort>,
    outputs: Vec<&'a TensorEdgeId>,
}

fn window_wiring<'a>(graph: &'a ExecutionGraph, window: &[ExecutionNodeId]) -> WindowWiring<'a> {
    // An edge produced by a window node is internal, read from that node's port.
    let mut internal: BTreeMap<&TensorEdgeId, NodePort> = BTreeMap::new();
    for (node, id) in window.iter().enumerate() {
        for (port, edge_id) in graph.nodes[id].outputs.iter().enumerate() {
            internal.insert(edge_id, NodePort { node, port });
        }
    }
    let inside: BTreeSet<&ExecutionNodeId> = window.iter().collect();
    let mut wiring = WindowWiring {
        operands: Vec::with_capacity(window.len()),
        inputs: Vec::new(),
        output_ports: Vec::new(),
        outputs: Vec::new(),
    };
    for id in window {
        let mut operands = Vec::with_capacity(graph.nodes[id].inputs.len());
        for edge_id in &graph.nodes[id].inputs {
            let source = match internal.get(edge_id) {
                Some(port) => SegmentSource::Node(*port),
                None => {
                    let index = match wiring.inputs.iter().position(|known| *known == edge_id) {
                        Some(index) => index,
                        None => {
                            wiring.inputs.push(edge_id);
                            wiring.inputs.len() - 1
                        }
                    };
                    SegmentSource::Input(index)
                }
            };
            operands.push(source);
        }
        wiring.operands.push(operands);
    }
    for (node, id) in window.iter().enumerate() {
        for (port, edge_id) in graph.nodes[id].outputs.iter().enumerate() {
            let leaves = graph.edges.get(edge_id).is_none_or(|edge| {
                edge.consumers.is_empty()
                    || edge
                        .consumers
                        .iter()
                        .any(|consumer| !inside.contains(consumer))
            });
            if leaves && !wiring.outputs.contains(&edge_id) {
                wiring.output_ports.push(NodePort { node, port });
                wiring.outputs.push(edge_id);
            }
        }
    }
    wiring
}

/// `None` when the region's internal wiring and boundary tensors equal the
/// signature's, in order; otherwise the first mismatch. Operands are compared
/// per node and in operand order, so `sub(h, x)` and `sub(x, h)` differ.
fn topology_mismatch(
    signature: &SegmentSignature,
    graph: &ExecutionGraph,
    window: &[ExecutionNodeId],
) -> Option<String> {
    let wiring = window_wiring(graph, window);
    for (index, (expected, found)) in signature.operators.iter().zip(&wiring.operands).enumerate() {
        if expected.inputs != *found {
            return Some(format!(
                "node {index} reads different operands, in order, than the signature"
            ));
        }
    }
    boundary_side_mismatch("input", &signature.inputs, &wiring.inputs, graph)
        .or_else(|| {
            (signature.output_ports != wiring.output_ports)
                .then(|| "the region's output ports differ from the signature's".to_string())
        })
        .or_else(|| boundary_side_mismatch("output", &signature.outputs, &wiring.outputs, graph))
}

fn boundary_side_mismatch(
    side: &str,
    expected: &[BoundaryTensor],
    found: &[&TensorEdgeId],
    graph: &ExecutionGraph,
) -> Option<String> {
    if expected.len() != found.len() {
        return Some(format!(
            "the region has {} {side} tensors, the signature {}",
            found.len(),
            expected.len()
        ));
    }
    for (index, (tensor, edge_id)) in expected.iter().zip(found).enumerate() {
        let Some(edge) = graph.edges.get(*edge_id) else {
            return Some(format!("{side} tensor {index} is missing from the graph"));
        };
        if !tensor.matches(&edge.descriptor) {
            return Some(format!(
                "{side} tensor {index} differs in shape, dtype or layout"
            ));
        }
    }
    None
}

/// Admits a binding's declared memory before the Provider prepares it. The
/// device part is requested as Provider-owned memory, the host part as
/// ordinary Runtime host memory. Refused when either does not fit.
pub fn admit_declared_memory(
    manager: &MemoryManager,
    binding: &CompiledGraphBinding,
    provider: &ProviderBinding,
) -> Result<(), CompiledGraphIncompatibility> {
    let device = MemoryAllocationRequest::new(
        MemoryAllocationClass::Tensor,
        binding.memory.device_bytes,
        MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
        MemoryAllocationOwner::Provider(provider.clone()),
    );
    if !manager.feasibility(&device).feasible {
        return Err(CompiledGraphIncompatibility::AdmissionRefused {
            placement: "device",
            bytes: binding.memory.device_bytes,
        });
    }
    let host = MemoryAllocationRequest::new(
        MemoryAllocationClass::Tensor,
        binding.memory.host_bytes,
        MemoryPlacement::HostOrdinary,
        MemoryAllocationOwner::Runtime,
    );
    if !manager.feasibility(&host).feasible {
        return Err(CompiledGraphIncompatibility::AdmissionRefused {
            placement: "host",
            bytes: binding.memory.host_bytes,
        });
    }
    Ok(())
}

/// Reconciles the declared memory with what the Provider reports after
/// preparation. Reporting more than was declared fails the preparation, so
/// its instance is released and the plan keeps its operator kernels.
pub fn reconcile_reported_memory(
    declared: DeclaredMemory,
    reported: DeclaredMemory,
) -> Result<(), CompiledGraphIncompatibility> {
    if reported.device_bytes > declared.device_bytes {
        return Err(CompiledGraphIncompatibility::UnderDeclaredMemory {
            field: "device_bytes",
            declared: declared.device_bytes,
            reported: reported.device_bytes,
        });
    }
    if reported.host_bytes > declared.host_bytes {
        return Err(CompiledGraphIncompatibility::UnderDeclaredMemory {
            field: "host_bytes",
            declared: declared.host_bytes,
            reported: reported.host_bytes,
        });
    }
    Ok(())
}

fn toolchain_field(field: &str) -> &'static str {
    match field {
        "sdk" => "toolchain.sdk",
        "compiler" => "toolchain.compiler",
        "driver" => "toolchain.driver",
        _ => "toolchain.runtime",
    }
}

pub(crate) fn malformed(field: impl Into<String>, reason: impl Into<String>) -> CompiledGraphError {
    CompiledGraphError::Malformed {
        field: field.into(),
        reason: reason.into(),
    }
}

pub(crate) fn object_of<'a>(
    value: &'a Value,
    field: &str,
) -> Result<&'a Map<String, Value>, CompiledGraphError> {
    value
        .as_object()
        .ok_or_else(|| malformed(field, "expected a JSON object"))
}

pub(crate) fn array_of<'a>(
    value: &'a Value,
    field: &str,
) -> Result<&'a Vec<Value>, CompiledGraphError> {
    value
        .as_array()
        .ok_or_else(|| malformed(field, "expected a JSON array"))
}

pub(crate) fn required<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<&'a Value, CompiledGraphError> {
    object
        .get(key)
        .ok_or_else(|| malformed(format!("{parent}.{key}"), "missing"))
}

pub(crate) fn known_fields(
    object: &Map<String, Value>,
    parent: &str,
    allowed: &[&str],
) -> Result<(), CompiledGraphError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(CompiledGraphError::UnknownField {
                field: format!("{parent}.{key}"),
            });
        }
    }
    Ok(())
}

pub(crate) fn string_of<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<&'a str, CompiledGraphError> {
    required(object, key, parent)?
        .as_str()
        .ok_or_else(|| malformed(format!("{parent}.{key}"), "expected a string"))
}

pub(crate) fn u64_of(
    object: &Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<u64, CompiledGraphError> {
    required(object, key, parent)?
        .as_u64()
        .ok_or_else(|| malformed(format!("{parent}.{key}"), "expected an unsigned integer"))
}

pub(crate) fn u32_of(
    object: &Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<u32, CompiledGraphError> {
    u32::try_from(u64_of(object, key, parent)?)
        .map_err(|_| malformed(format!("{parent}.{key}"), "integer out of range"))
}

pub(crate) fn digest_value(digest: &KernelBlobDigest) -> Value {
    Value::String(digest.to_string())
}

pub(crate) fn digest_of(
    value: &Value,
    field: &str,
) -> Result<KernelBlobDigest, CompiledGraphError> {
    let text = value
        .as_str()
        .ok_or_else(|| malformed(field, "expected a digest string"))?;
    let (algorithm, digest) = text
        .split_once(':')
        .ok_or_else(|| malformed(field, "expected 'sha256:<hex>'"))?;
    if algorithm != "sha256" {
        return Err(malformed(field, "only sha256 digests are supported"));
    }
    let digest = KernelBlobDigest::sha256(digest);
    if !digest.is_well_formed() {
        return Err(malformed(field, "digest is not well formed"));
    }
    Ok(digest)
}

fn string_object(entries: impl IntoIterator<Item = (&'static str, String)>) -> Value {
    Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_string(), Value::String(value)))
            .collect(),
    )
}

fn dtype_id(dtype: ComputeDType) -> &'static str {
    match dtype {
        ComputeDType::Boolean => "boolean",
        ComputeDType::UInt8 => "uint8",
        ComputeDType::SInt8 => "sint8",
        ComputeDType::UInt16 => "uint16",
        ComputeDType::SInt16 => "sint16",
        ComputeDType::UInt32 => "uint32",
        ComputeDType::SInt32 => "sint32",
        ComputeDType::UInt64 => "uint64",
        ComputeDType::SInt64 => "sint64",
        ComputeDType::Float16 => "float16",
        ComputeDType::BrainFloat16 => "bfloat16",
        ComputeDType::Float32 => "float32",
        ComputeDType::Float64 => "float64",
    }
}

fn dtype_from_id(id: &str) -> Option<ComputeDType> {
    Some(match id {
        "boolean" => ComputeDType::Boolean,
        "uint8" => ComputeDType::UInt8,
        "sint8" => ComputeDType::SInt8,
        "uint16" => ComputeDType::UInt16,
        "sint16" => ComputeDType::SInt16,
        "uint32" => ComputeDType::UInt32,
        "sint32" => ComputeDType::SInt32,
        "uint64" => ComputeDType::UInt64,
        "sint64" => ComputeDType::SInt64,
        "float16" => ComputeDType::Float16,
        "bfloat16" => ComputeDType::BrainFloat16,
        "float32" => ComputeDType::Float32,
        "float64" => ComputeDType::Float64,
        _ => return None,
    })
}

fn boundary_values(tensors: &[BoundaryTensor]) -> Value {
    Value::Array(
        tensors
            .iter()
            .map(|tensor| {
                let mut object = Map::new();
                object.insert(
                    "shape".into(),
                    Value::Array(tensor.shape.iter().map(|dim| Value::from(*dim)).collect()),
                );
                object.insert("dtype".into(), Value::String(dtype_id(tensor.dtype).into()));
                Value::Object(object)
            })
            .collect(),
    )
}

fn boundary_list(
    object: &Map<String, Value>,
    key: &str,
) -> Result<Vec<BoundaryTensor>, CompiledGraphError> {
    let field = format!("segment.{key}");
    array_of(required(object, key, "binding.segment")?, &field)?
        .iter()
        .map(|value| {
            let tensor = object_of(value, &field)?;
            known_fields(tensor, &field, &["shape", "dtype"])?;
            let shape = array_of(required(tensor, "shape", &field)?, &field)?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .ok_or_else(|| malformed(&field, "shape dimensions are unsigned integers"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let dtype_name = string_of(tensor, "dtype", &field)?;
            let dtype = dtype_from_id(dtype_name)
                .ok_or_else(|| malformed(&field, format!("unknown dtype '{dtype_name}'")))?;
            Ok(BoundaryTensor { shape, dtype })
        })
        .collect()
}

fn segment_operator_from_json(value: &Value) -> Result<SegmentOperator, CompiledGraphError> {
    let object = object_of(value, "segment.operators[]")?;
    known_fields(
        object,
        "segment.operators[]",
        &[
            "namespace",
            "name",
            "version",
            "fused",
            "attributes",
            "inputs",
        ],
    )?;
    let inputs = array_of(
        required(object, "inputs", "segment.operators[]")?,
        "segment.operators[].inputs",
    )?
    .iter()
    .map(source_from_json)
    .collect::<Result<Vec<_>, _>>()?;
    let attributes_object = object_of(
        required(object, "attributes", "segment.operators[]")?,
        "segment.operators[].attributes",
    )?;
    let mut attributes = BTreeMap::new();
    for (key, value) in attributes_object {
        attributes.insert(key.clone(), attribute_from_json(value)?);
    }
    let fused = required(object, "fused", "segment.operators[]")?
        .as_bool()
        .ok_or_else(|| malformed("segment.operators[].fused", "expected a boolean"))?;
    Ok(SegmentOperator {
        namespace: string_of(object, "namespace", "segment.operators[]")?.into(),
        name: string_of(object, "name", "segment.operators[]")?.into(),
        version: u32_of(object, "version", "segment.operators[]")?,
        fused,
        attributes,
        inputs,
    })
}

/// `{"input": index}` for a segment input, `{"node": n, "port": p}` for an
/// output port of an earlier node. The two keys are disjoint.
fn source_value(source: &SegmentSource) -> Value {
    match *source {
        SegmentSource::Input(index) => {
            let mut object = Map::new();
            object.insert("input".into(), Value::from(index));
            Value::Object(object)
        }
        SegmentSource::Node(port) => port_value(&port),
    }
}

fn source_from_json(value: &Value) -> Result<SegmentSource, CompiledGraphError> {
    let field = "segment.operators[].inputs[]";
    let object = object_of(value, field)?;
    if object.contains_key("input") {
        known_fields(object, field, &["input"])?;
        let index = usize::try_from(u64_of(object, "input", field)?)
            .map_err(|_| malformed(field, "input index out of range"))?;
        Ok(SegmentSource::Input(index))
    } else {
        Ok(SegmentSource::Node(port_from_json(value, field)?))
    }
}

fn port_value(port: &NodePort) -> Value {
    let mut object = Map::new();
    object.insert("node".into(), Value::from(port.node));
    object.insert("port".into(), Value::from(port.port));
    Value::Object(object)
}

fn port_from_json(value: &Value, field: &str) -> Result<NodePort, CompiledGraphError> {
    let object = object_of(value, field)?;
    known_fields(object, field, &["node", "port"])?;
    let index = |key: &str| {
        usize::try_from(u64_of(object, key, field)?)
            .map_err(|_| malformed(field, format!("{key} out of range")))
    };
    Ok(NodePort {
        node: index("node")?,
        port: index("port")?,
    })
}

fn attribute_value(value: &OperatorAttributeValue) -> Result<Value, CompiledGraphError> {
    match value {
        OperatorAttributeValue::Boolean(value) => Ok(Value::Bool(*value)),
        OperatorAttributeValue::Integer(value) => Ok(Value::from(*value)),
        OperatorAttributeValue::Float(value) => Number::from_f64(*value)
            .map(Value::Number)
            .ok_or_else(|| malformed("segment.attributes", "float attribute is not finite")),
        OperatorAttributeValue::String(value) => Ok(Value::String(value.clone())),
        OperatorAttributeValue::DType(_) | OperatorAttributeValue::Layout(_) => Err(malformed(
            "segment.attributes",
            "dtype and layout attributes are not part of the v1 binding",
        )),
    }
}

fn attribute_from_json(value: &Value) -> Result<OperatorAttributeValue, CompiledGraphError> {
    if let Some(value) = value.as_bool() {
        return Ok(OperatorAttributeValue::Boolean(value));
    }
    if let Some(value) = value.as_i64() {
        return Ok(OperatorAttributeValue::Integer(value));
    }
    if let Some(value) = value.as_str() {
        return Ok(OperatorAttributeValue::String(value.into()));
    }
    if let Some(value) = value.as_f64() {
        return Ok(OperatorAttributeValue::Float(value));
    }
    Err(malformed(
        "segment.attributes",
        "unsupported attribute value",
    ))
}

#[cfg(test)]
mod tests;
