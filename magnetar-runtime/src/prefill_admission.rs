//! Early refusal of a prefill that cannot fit (`govern-provider-tuning-and-host-memory`
//! task group B, owner decision H1, and the 90 % rule of A3).
//!
//! Before the first prefill, the Runtime asks each Device for its free memory
//! ([`magnetar_provider_api::Provider::free_memory_bytes`]) and bounds the peak
//! of the prefill's working set on that Device from below. A request is refused
//! only when that lower bound is already above 90 % of the free memory, so a
//! refusal never rests on an estimate that could be too high. A Device whose
//! free memory is unknown is never refused.
//!
//! Two lower bounds are taken, per Device, and the larger one counts. The first
//! has two parts, resident together.
//!
//! The residual stream: one `rows x hidden_size` f32 block must be resident
//! for the first layer to run, whatever the attention or the expert routing
//! needs on top. It holds for a Provider that keeps two bytes a value too: a
//! layer reads the stream and writes a new one, two blocks of half the size.
//!
//! The KV history: a request whose history is kept in place creates every
//! layer's K and V store in its first pass, each whole, for every row the
//! request can reach. When the last layer of a Device writes its stream, all
//! the stores of that Device are resident beside it. They are counted only when
//! the request certainly creates them (`new_kv_history_bytes`): not when the
//! pool of stores may already hold them.
//!
//! The largest set of activations one node needs at once ([`activation_peaks`]):
//! while a Kernel runs, its distinct input and output activations are all
//! resident. The bound is that sum for the node that needs most, on the Device
//! the plan binds the node to. It leaves out whatever may not be resident or
//! may not be new: weights and tables, graph inputs, KV and recurrent state,
//! final outputs, views, aliases, edges a fused Kernel could keep inside, and
//! the LM head rows that are never computed. Where the element width is not
//! certain it takes the narrowest. It does not add the KV history: the busiest
//! node may run before the stores of the layers after it exist.
//!
//! On a Provider with several Devices the plan names one Device for every
//! node, and the Provider runs a Kernel where its weights are. With a layer
//! placement, a node therefore counts on the Device of its weights, a node
//! that reads none counts nowhere, and every Device that holds a layer is
//! checked. Its KV stores are those of the layers it holds. Under tensor
//! parallelism each Device holds a share of an activation and of a store, so
//! only the residual stream, which stays whole, is counted.
//!
//! The check is pure. The caller supplies the free-memory answers, so the same
//! code runs on the Reference CPU, on a test Provider and on a Device.

use crate::compute_types::{ComputeDType, DTypeDescriptor, LayoutDescriptor, TensorDescriptor};
use crate::execution_graph::{
    ExecutionGraph, ExecutionNode, ExecutionNodeId, TensorAliasing, TensorEdge, TensorEdgeId,
};
use crate::first_native_runtime::prefill_buckets::logits_head;
use crate::kernel_execution_plan::PreparedExecutionPlan;
use crate::layer_placement::LayerPlacement;
use crate::memory::MemoryAllocationClass;
use crate::runtime::Runtime;
use crate::tuning_policy::PREFILL_FREE_MEMORY_BUDGET_PERCENT;
use magnetar_core::DeviceId;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// What the id of a weight's edge starts with, before the weight's name.
const WEIGHT_EDGE_PREFIX: &str = "weight.";

/// The graph output whose rows beyond the last are never computed.
const LOGITS_EDGE: &str = "logits";

/// The narrowest a floating-point activation is kept resident (bf16 or f16),
/// whatever its descriptor declares: a Provider may hold it compact.
pub const NARROWEST_FLOAT_ACTIVATION_BYTES: u64 = 2;

/// Bytes of one f32 activation element, the dtype of the residual stream
/// in the Runtime's host tensors.
pub const RESIDUAL_ELEMENT_BYTES: u64 = 4;

/// A lower bound on what one prefill pass needs on one Device.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefillDeviceDemand {
    pub device: DeviceId,
    pub lower_bound_bytes: u64,
}

/// The lower bound of a pass of `rows` rows of width `hidden_size`. Saturates
/// rather than wrapping, so an absurd shape is refused, not admitted.
pub fn residual_stream_lower_bound(rows: u64, hidden_size: u64) -> u64 {
    rows.saturating_mul(hidden_size)
        .saturating_mul(RESIDUAL_ELEMENT_BYTES)
}

/// The most activation bytes one node of a graph holds on one Device.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivationPeak {
    pub bytes: u64,
    pub node: ExecutionNodeId,
    pub operator: String,
}

/// The bytes an activation edge is resident for, as low as any Provider may
/// keep it. A packed layout counts its bits; a floating-point element counts
/// at most [`NARROWEST_FLOAT_ACTIVATION_BYTES`] and a declared storage dtype
/// narrower than the compute dtype wins; an integer (token ids, positions)
/// counts at its own width. An overflowing shape counts nothing.
fn resident_floor_bytes(descriptor: &TensorDescriptor) -> u64 {
    let Ok(elements) = descriptor.shape.element_count() else {
        return 0;
    };
    if let LayoutDescriptor::PackedQuantized { bits_per_value, .. } = &descriptor.layout {
        return elements
            .saturating_mul(u64::from(*bits_per_value))
            .div_ceil(8);
    }
    let mut width = descriptor.dtype.size_bytes();
    if let Some(storage) = &descriptor.storage_dtype {
        width = width.min(storage.size_bytes());
    }
    let is_float = matches!(
        &descriptor.dtype,
        DTypeDescriptor::Portable(
            ComputeDType::Float16
                | ComputeDType::BrainFloat16
                | ComputeDType::Float32
                | ComputeDType::Float64
        )
    );
    if is_float {
        width = width.min(NARROWEST_FLOAT_ACTIVATION_BYTES);
    }
    elements.saturating_mul(width)
}

/// Whether `edge` is an activation that is certainly resident, as a new
/// allocation, while a Kernel that touches it runs: a node output with a
/// reader, in ordinary tensor memory, that is not a view, an alias, KV or
/// recurrent state. Weights, tables and graph inputs have no producer here;
/// final outputs have no reader.
fn is_new_activation(edge: &TensorEdge) -> bool {
    edge.memory_class == MemoryAllocationClass::Tensor
        && edge.aliasing == TensorAliasing::None
        && edge.descriptor.view.is_none()
        && edge.kv_cache.is_none()
        && edge.recurrent_state.is_none()
        && edge.prefix_cache.is_none()
}

/// The Device a Provider that follows `placement` certainly runs `node` on: the
/// one holding its weights. `None` for a node without a weight, whose Device
/// depends on what ran before it, or with weights on several Devices.
fn weights_device<'a>(node: &ExecutionNode, placement: &'a LayerPlacement) -> Option<&'a DeviceId> {
    let mut devices = node
        .inputs
        .iter()
        .filter_map(|edge| edge.as_str().strip_prefix(WEIGHT_EDGE_PREFIX))
        .map(|weight| placement.device_for_weight(weight));
    let first = devices.next()?;
    devices.all(|device| device == first).then_some(first)
}

/// For each Device the nodes of `graph` run on, the largest set of
/// activations one such node needs at the same time: the sum of the bytes of
/// its distinct activation inputs and outputs, all resident while the Kernel
/// runs (inputs are released only after their last reader finished).
///
/// `graph` must be the graph the plan was prepared for, after fusion: an edge
/// a fusion removed is not in it. A node runs on the Device the plan binds it
/// to or, with a `placement` over several Devices, on the one that holds its
/// weights; a node whose Device is not known is skipped. Edges are counted on
/// the Device of the node that holds them: an output where its producer runs,
/// an input only when its producer runs on that same Device, since a transfer
/// may not have copied it. An edge whose producer and readers all sit in one
/// multi-node binding is left out, a fused Kernel may keep it inside. The LM
/// head and the row-wise nodes after it are left out: only the last row of
/// their input is read.
pub fn activation_peaks(
    graph: &ExecutionGraph,
    plan: &PreparedExecutionPlan,
    placement: Option<&LayerPlacement>,
) -> BTreeMap<DeviceId, ActivationPeak> {
    // Where each node runs: the position of its binding and its Device.
    let mut placed: BTreeMap<&ExecutionNodeId, (usize, &DeviceId)> = BTreeMap::new();
    for (position, binding) in plan.node_bindings.iter().enumerate() {
        let Some(device) = binding.device.as_ref() else {
            continue;
        };
        for id in &binding.graph_nodes {
            let runs_on = match placement {
                None => Some(device.id()),
                Some(placement) => graph
                    .nodes
                    .get(id)
                    .and_then(|node| weights_device(node, placement)),
            };
            if let Some(runs_on) = runs_on {
                placed.entry(id).or_insert((position, runs_on));
            }
        }
    }
    let mut producers: BTreeMap<&TensorEdgeId, Vec<&ExecutionNodeId>> = BTreeMap::new();
    let mut readers: BTreeMap<&TensorEdgeId, Vec<&ExecutionNodeId>> = BTreeMap::new();
    for (id, node) in &graph.nodes {
        for output in &node.outputs {
            producers.entry(output).or_default().push(id);
        }
        for input in &node.inputs {
            readers.entry(input).or_default().push(id);
        }
    }
    let skipped: BTreeSet<ExecutionNodeId> = logits_head(graph, &TensorEdgeId::new(LOGITS_EDGE))
        .map(|(head, after)| std::iter::once(head).chain(after).collect())
        .unwrap_or_default();
    let mut peaks: BTreeMap<DeviceId, ActivationPeak> = BTreeMap::new();
    for (id, node) in &graph.nodes {
        let Some(&(_, device)) = placed.get(id) else {
            continue;
        };
        if skipped.contains(id) {
            continue;
        }
        let edges: BTreeSet<&TensorEdgeId> = node.inputs.iter().chain(&node.outputs).collect();
        let bytes = edges
            .into_iter()
            .filter(|edge_id| {
                let (Some(edge), Some([producer]), Some(reading)) = (
                    graph.edges.get(*edge_id),
                    producers.get(*edge_id).map(Vec::as_slice),
                    readers.get(*edge_id),
                ) else {
                    return false;
                };
                let Some(&(binding, producer_device)) = placed.get(*producer) else {
                    return false;
                };
                let kept_inside = plan.node_bindings[binding].graph_nodes.len() > 1
                    && reading
                        .iter()
                        .all(|reader| placed.get(*reader).is_some_and(|(b, _)| *b == binding));
                producer_device == device && !kept_inside && is_new_activation(edge)
            })
            .map(|edge_id| resident_floor_bytes(&graph.edges[edge_id].descriptor))
            .fold(0_u64, u64::saturating_add);
        if peaks.get(device).is_none_or(|peak| bytes > peak.bytes) {
            peaks.insert(
                device.clone(),
                ActivationPeak {
                    bytes,
                    node: id.clone(),
                    operator: node.operator.name().to_string(),
                },
            );
        }
    }
    peaks
}

/// A prefill the free memory of a Device cannot hold. Its message names the
/// Device and the shortfall.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefillRefusal {
    pub device: DeviceId,
    pub required_lower_bound_bytes: u64,
    pub free_bytes: u64,
    /// What the bound is made of, when the caller knows it.
    pub dominant: Option<PrefillDominantPart>,
}

/// The part of a Device's bound that is largest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefillDominantPart {
    /// The residual stream block of the pass.
    ResidualStream,
    /// The KV history the request creates on the Device.
    KvHistory { bytes: u64 },
    /// The activations one node holds while its Kernel runs.
    Node {
        node: ExecutionNodeId,
        operator: String,
    },
}

impl fmt::Display for PrefillDominantPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResidualStream => f.write_str("the residual stream"),
            Self::KvHistory { bytes } => write!(f, "the KV history of {bytes} bytes"),
            Self::Node { node, operator } => write!(f, "node '{node}' ({operator})"),
        }
    }
}

impl PrefillRefusal {
    /// The budget the lower bound was compared with: 90 % of the free memory,
    /// rounded down (the bound is compared exactly, see [`admit_prefill`]).
    pub fn budget_bytes(&self) -> u64 {
        budget_of(self.free_bytes)
    }

    /// Bytes by which the lower bound exceeds the budget.
    pub fn shortfall_bytes(&self) -> u64 {
        self.required_lower_bound_bytes
            .saturating_sub(self.budget_bytes())
    }
}

impl fmt::Display for PrefillRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "prefill refused before its first layer: device {} needs at least {} bytes, \
             its budget is {} bytes ({}% of {} free), shortfall {} bytes",
            self.device,
            self.required_lower_bound_bytes,
            self.budget_bytes(),
            PREFILL_FREE_MEMORY_BUDGET_PERCENT,
            self.free_bytes,
            self.shortfall_bytes(),
        )?;
        if let Some(part) = &self.dominant {
            write!(f, ", dominated by {part}")?;
        }
        Ok(())
    }
}

impl std::error::Error for PrefillRefusal {}

fn budget_of(free_bytes: u64) -> u64 {
    // u128 keeps the product exact; the result is at most `free_bytes`.
    ((free_bytes as u128 * PREFILL_FREE_MEMORY_BUDGET_PERCENT as u128) / 100) as u64
}

/// Decides whether the demands fit the free memory of their Devices.
///
/// With `enabled == false` nothing is queried and nothing is refused. Otherwise
/// a demand is refused when `lower_bound * 100 > free * 90`, compared exactly.
/// A Device for which `free_bytes` returns `None` is skipped, never refused.
/// The first refusal in `demands` order is returned.
pub fn admit_prefill(
    enabled: bool,
    free_bytes: impl Fn(&DeviceId) -> Option<u64>,
    demands: &[PrefillDeviceDemand],
) -> Result<(), PrefillRefusal> {
    if !enabled {
        return Ok(());
    }
    for demand in demands {
        let Some(free) = free_bytes(&demand.device) else {
            continue;
        };
        let lower = demand.lower_bound_bytes as u128 * 100;
        let budget = free as u128 * PREFILL_FREE_MEMORY_BUDGET_PERCENT as u128;
        if lower > budget {
            return Err(PrefillRefusal {
                device: demand.device.clone(),
                required_lower_bound_bytes: demand.lower_bound_bytes,
                free_bytes: free,
                dominant: None,
            });
        }
    }
    Ok(())
}

/// What the engine knows of a pass beyond its rows.
#[derive(Default)]
pub(crate) struct PrefillParts {
    /// The activations of each Device's busiest node; `None` when the pass
    /// does not run a graph the plan was prepared for.
    pub(crate) peaks: Option<Arc<BTreeMap<DeviceId, ActivationPeak>>>,
    /// The bytes of the KV stores the request certainly creates on each Device.
    pub(crate) kv_history: BTreeMap<DeviceId, u64>,
}

/// The check the prefill path runs before its first layer: it bounds a pass of
/// `rows` rows of `hidden_size` from below, asks the Provider that executes
/// `plan` for the free memory of the Devices the plan's nodes name, and admits
/// or refuses.
///
/// The bound of a Device is the larger of the residual stream with the KV
/// history, and the activations of its busiest node, as far as `parts` gives
/// them. `parts` is only called once the policy is known to be on.
///
/// With the policy off (the default) it returns at once and queries nothing.
/// The executing Provider is the one the plan binds, as the execution path
/// resolves it (its first node binding). Only the Devices the pass uses are
/// consulted, so another one cannot refuse it: those of `placement`, each of
/// which holds a layer, or without one those the plan names. A Device
/// that reports no free memory, or a plan that names no Device, is skipped: a
/// refusal never rests on an unknown answer.
pub(crate) fn admit_runtime_prefill(
    runtime: &Runtime,
    plan: &PreparedExecutionPlan,
    rows: u64,
    hidden_size: u64,
    placement: Option<&LayerPlacement>,
    parts: impl FnOnce() -> PrefillParts,
) -> Result<(), PrefillRefusal> {
    if !runtime.runtime_config().tuning.early_prefill_refusal {
        return Ok(());
    }
    let Some(executing) = plan.node_bindings.first() else {
        return Ok(());
    };
    let Some(provider) = runtime.providers().provider(executing.provider.as_str()) else {
        return Ok(());
    };
    let devices: BTreeSet<&DeviceId> = match placement {
        Some(placement) => placement
            .segments()
            .iter()
            .map(|segment| &segment.device)
            .collect(),
        None => plan
            .node_bindings
            .iter()
            .filter_map(|binding| binding.device.as_ref())
            .map(|device| device.id())
            .collect(),
    };
    let free: BTreeMap<DeviceId, u64> = devices
        .into_iter()
        .filter_map(|device| {
            provider
                .free_memory_bytes(device)
                .map(|bytes| (device.clone(), bytes))
        })
        .collect();
    let residual = residual_stream_lower_bound(rows, hidden_size);
    let PrefillParts { peaks, kv_history } = parts();
    let mut dominant: BTreeMap<&DeviceId, PrefillDominantPart> = BTreeMap::new();
    let demands: Vec<PrefillDeviceDemand> = free
        .keys()
        .map(|device| {
            let history = kv_history.get(device).copied().unwrap_or(0);
            let mut lower_bound_bytes = residual.saturating_add(history);
            let mut part = if history > residual {
                PrefillDominantPart::KvHistory { bytes: history }
            } else {
                PrefillDominantPart::ResidualStream
            };
            if let Some(peak) = peaks.as_ref().and_then(|peaks| peaks.get(device))
                && peak.bytes > lower_bound_bytes
            {
                lower_bound_bytes = peak.bytes;
                part = PrefillDominantPart::Node {
                    node: peak.node.clone(),
                    operator: peak.operator.clone(),
                };
            }
            dominant.insert(device, part);
            PrefillDeviceDemand {
                device: device.clone(),
                lower_bound_bytes,
            }
        })
        .collect();
    admit_prefill(true, |device| free.get(device).copied(), &demands).map_err(|mut refusal| {
        refusal.dominant = dominant.remove(&refusal.device);
        refusal
    })
}

#[cfg(test)]
mod tests;
