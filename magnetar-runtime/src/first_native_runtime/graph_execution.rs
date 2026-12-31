//! Execution of first-native prefill and decode graphs, node by node.

use super::*;
use crate::RowTableHandle;

// ---------------------------------------------------------------------
// Generic graph executor
//
// Walks an `ExecutionGraph`'s dependency order and dispatches each node's
// Operator through the published `PreparedExecutionPlan`, binding graph
// inputs, intermediates, outputs, and (for KV-cache-tagged edges) historical
// Runtime KV state -- so the graph, not a hand-written Rust sequence, is the
// authoritative recipe for which Operators run, in what order, over which
// tensors. This replaces the previous Qwen-specific hard-coded prefill/
// decode call sequences (still available under `#[cfg(test)]` as an
// independent oracle for the tests that compare against them).
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KvRole {
    K,
    V,
}

/// Parses a KV cache identity (`{namespace}.layer{N}.{k|v}`, produced by
/// `GraphBuilderCapability::kv_resource` -- see that method's documentation)
/// back into a layer index and K/V role. Generic over `namespace` rather
/// than hardcoding one: the Runtime-side `graph-builder` Capability accepts
/// whatever `kv_namespace` the caller supplies in `SessionContext` (today
/// always `"qwen"`, since that is the only Model Component that exists),
/// and this parser only needs to know that a namespace precedes `.layer`,
/// not which model family chose it.
pub(super) fn parse_kv_cache_id(cache_id: &str) -> Result<(usize, KvRole), InferenceApiError> {
    let malformed = || InferenceApiError::GraphPlanningFailed {
        reason: format!("malformed graph KV cache id '{cache_id}'"),
    };
    let (_namespace, rest) = cache_id.split_once(".layer").ok_or_else(malformed)?;
    let (layer, role) = rest.split_once('.').ok_or_else(malformed)?;
    let layer = layer.parse::<usize>().map_err(|_| malformed())?;
    let role = match role {
        "k" => KvRole::K,
        "v" => KvRole::V,
        _ => return Err(malformed()),
    };
    Ok((layer, role))
}

/// Maps an execution-graph weight edge id to the canonical Model Loading
/// tensor name `fixture.weights` is keyed by (see `first_native_expected_tensor_names`).
/// A weight edge id is always `weight.{logical_name}` (see
/// `GraphBuilderCapability::weight_edge`), and the Model Component -- not
/// the Runtime -- is the one that chooses `logical_name`; the Qwen
/// Component supplies it already equal to the canonical Model Artifact
/// tensor name (e.g. `layers.0.self_attn.q_proj`, `token_embedding`), so
/// this is a plain prefix strip, not a per-model suffix-mapping table.
/// Returns `None` for a non-weight edge id.
pub(super) fn weight_tensor_name_from_edge(edge_id: &str) -> Option<String> {
    edge_id.strip_prefix("weight.").map(str::to_string)
}

/// A small transposed mapped matrix can be materialized within this bound and
/// dispatched using the graph's unchanged matrix shape and prepared kernel.
/// Larger matrices need a separately authorized tiled execution plan.
const MAX_MAPPED_PROJECTION_ELEMENTS: u64 = 1_048_576;

fn plan_mapped_projections(
    order: &[ExecutionNodeId],
    graph: &ExecutionGraph,
    weights: &BTreeMap<String, TensorResourceId>,
    row_tables: &BTreeMap<String, RowTableHandle>,
    initial: &BTreeMap<TensorEdgeId, HostTensor>,
    resident: &BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    plan: &PreparedExecutionPlan,
) -> Result<BTreeMap<ExecutionNodeId, Arc<crate::RowTable>>, InferenceApiError> {
    let mut projections = BTreeMap::new();
    for node in order.iter().filter_map(|id| graph.nodes.get(id)) {
        if node.operator.name() != "matmul" {
            continue;
        }
        let Some(edge) = node.inputs.get(1) else {
            continue;
        };
        let Some(name) = weight_tensor_name_from_edge(edge.as_str()) else {
            continue;
        };
        if let Some(table) = row_tables.get(&name)
            && !weights.contains_key(&name)
            && !initial.contains_key(edge)
            && !resident.contains_key(edge)
            && !graph
                .nodes
                .values()
                .any(|producer| producer.outputs.contains(edge))
        {
            let descriptor = graph.edges.get(edge).map(|edge| &edge.descriptor);
            let cpu = plan.node_binding(&node.id).is_some_and(|binding| {
                binding.provider == ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)
            });
            let bounded = table
                .0
                .rows()
                .checked_mul(table.0.columns())
                .is_some_and(|elements| elements <= MAX_MAPPED_PROJECTION_ELEMENTS);
            let matching = descriptor.is_some_and(|descriptor| {
                descriptor.shape.dimensions.as_slice() == [table.0.columns(), table.0.rows()]
                    && descriptor.dtype == DTypeDescriptor::portable(ComputeDType::Float32)
                    && descriptor.layout == LayoutDescriptor::Contiguous
                    && descriptor.view.is_none()
            });
            if !cpu || !bounded || !matching || !table.0.has_transposed_storage() {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{}' cannot execute mapped row-table projection '{name}' through its prepared plan",
                        node.id
                    ),
                });
            }
            projections.insert(node.id.clone(), table.0.clone());
        }
    }
    Ok(projections)
}

/// Resolves a graph weight edge to its tensor value by looking up its
/// canonical name in `weight_bindings` (the active Model Instance's
/// Runtime-owned weight resource bindings -- see `bind_qwen_fixture_weights`)
/// and reading the bound resource from the registered Provider's storage,
/// rather than a private Rust-side copy of the fixture's tensor bytes (task
/// 6.4). Applies the tied-embeddings `weight.lm_head` -> transposed
/// `token_embedding` substitution `qwen_lm_head_weight_edge` declares via
/// `TensorAliasing::MayAlias` (see that function's doc comment).
///
/// Returns a `NodeValue`, `Opaque` mapping to `Resident` instead of forcing
/// `.into_host()` unconditionally (`make-first-native-cuda-hot-path-device-
/// resident`'s Decision 3/audit P0-1) -- a Device-resident weight now flows
/// to its consuming Kernel without a forced Host download. `descriptor` is
/// the graph's own canonical shape source for this edge (`TensorEdge.
/// descriptor`, never downloaded from the Provider and never recomputed
/// from Qwen config) -- the source `NodeValue::Resident`'s shape needs,
/// since `TensorValue::Opaque` itself carries none.
pub(super) fn resolve_first_native_weight_edge(
    provider: &Arc<dyn ProviderExecutionApi>,
    weight_bindings: &BTreeMap<String, TensorResourceId>,
    edge_id: &str,
    descriptor: &TensorDescriptor,
) -> Result<NodeValue, InferenceApiError> {
    let name = weight_tensor_name_from_edge(edge_id).ok_or_else(|| {
        InferenceApiError::GraphPlanningFailed {
            reason: format!("graph edge '{edge_id}' is neither a bound input nor a known weight"),
        }
    })?;
    // Tied embeddings no longer need special-casing here (design.md's
    // Decision 5): `bind_qwen_fixture_weights` stages the transposed
    // `token_embedding` once, at Model Load, under the name `lm_head`
    // itself -- this function resolves it exactly like any other weight,
    // with no per-dispatch Rust-side transform and no redirect.
    let resource_id =
        weight_bindings
            .get(&name)
            .ok_or_else(|| InferenceApiError::ModelLoadingFailed {
                reason: format!("active Model Instance has no weight resource bound for '{name}'"),
            })?;
    let value = provider.read_tensor_value(resource_id).ok_or_else(|| {
        InferenceApiError::ModelLoadingFailed {
            reason: format!(
                "weight resource '{resource_id}' bound for '{name}' has no materialized data"
            ),
        }
    })?;
    match value {
        TensorValue::Host(tensor) => Ok(NodeValue::Host(tensor)),
        TensorValue::Opaque => Ok(NodeValue::Resident {
            id: resource_id.clone(),
            shape: descriptor.shape.dimensions.clone(),
        }),
    }
}

/// Derives a Kahn's-algorithm topological order for `graph` from
/// `node.inputs`/`node.outputs` directly, rather than relying on
/// `TensorEdge::producer`/`::consumers` (which Qwen's own graph builder does
/// not populate).
/// [`first_native_graph_execution_order`] for sibling modules' tests.
#[cfg(test)]
pub(crate) fn first_native_graph_execution_order_for_tests(
    graph: &ExecutionGraph,
) -> Result<Vec<ExecutionNodeId>, InferenceApiError> {
    first_native_graph_execution_order(graph)
}

pub(super) fn first_native_graph_execution_order(
    graph: &ExecutionGraph,
) -> Result<Vec<ExecutionNodeId>, InferenceApiError> {
    let mut edge_producer: BTreeMap<&TensorEdgeId, &ExecutionNodeId> = BTreeMap::new();
    for (node_id, node) in &graph.nodes {
        for output in &node.outputs {
            edge_producer.insert(output, node_id);
        }
    }
    // Kahn's algorithm, always taking the smallest ready node id: the same
    // order as repeatedly picking the first remaining node whose producers
    // have all run, in O(edges log nodes) instead of O(nodes^2).
    let mut pending_inputs: BTreeMap<&ExecutionNodeId, usize> = BTreeMap::new();
    let mut consumers: BTreeMap<&ExecutionNodeId, Vec<&ExecutionNodeId>> = BTreeMap::new();
    for (node_id, node) in &graph.nodes {
        let mut pending = 0;
        for edge_id in &node.inputs {
            if let Some(producer) = edge_producer.get(edge_id) {
                pending += 1;
                consumers.entry(*producer).or_default().push(node_id);
            }
        }
        pending_inputs.insert(node_id, pending);
    }
    let mut ready: BTreeSet<&ExecutionNodeId> = pending_inputs
        .iter()
        .filter(|(_, pending)| **pending == 0)
        .map(|(node_id, _)| *node_id)
        .collect();
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some(node_id) = ready.pop_first() {
        order.push(node_id.clone());
        for consumer in consumers.get(node_id).into_iter().flatten() {
            let pending = pending_inputs
                .get_mut(consumer)
                .expect("every consumer is a graph node");
            *pending -= 1;
            if *pending == 0 {
                ready.insert(consumer);
            }
        }
    }
    if order.len() != graph.nodes.len() {
        return Err(InferenceApiError::GraphPlanningFailed {
            reason: "first-native graph contains a cycle or unresolved producer".into(),
        });
    }
    Ok(order)
}

pub(super) fn node_attribute<'a>(
    node: &'a ExecutionNode,
    name: &str,
) -> Result<&'a OperatorAttributeValue, InferenceApiError> {
    node.attributes
        .get(name)
        .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
            reason: format!("graph node '{}' is missing attribute '{name}'", node.id),
        })
}

pub(super) fn node_attribute_f64(
    node: &ExecutionNode,
    name: &str,
) -> Result<f64, InferenceApiError> {
    match node_attribute(node, name)? {
        OperatorAttributeValue::Float(value) => Ok(*value),
        _ => Err(InferenceApiError::GraphPlanningFailed {
            reason: format!("graph node '{}' attribute '{name}' is not a float", node.id),
        }),
    }
}

pub(super) fn node_attribute_u64(
    node: &ExecutionNode,
    name: &str,
) -> Result<u64, InferenceApiError> {
    match node_attribute(node, name)? {
        OperatorAttributeValue::Integer(value) if *value >= 0 => Ok(*value as u64),
        _ => Err(InferenceApiError::GraphPlanningFailed {
            reason: format!(
                "graph node '{}' attribute '{name}' is not a non-negative integer",
                node.id
            ),
        }),
    }
}

// Task 11.5/12.6: this whole checksum-hash family (through
// `qwen_component_graph_semantics_for_prompt`/`QwenComponentGraphSemantics`/
// `build_first_native_graphs_from_component_output`) is test-oracle only --
// the strict, default production path gets its graph directly from the
// real Component instead of cross-checking a Rust-synthesized one against a
// declared checksum, and no production build has a second, unattested
// graph source to fall back to.

/// Only the execution geometry needed by the generic graph dispatcher.
/// Encoder graphs can provide this without pretending to be decoder models.
#[derive(Clone)]
pub(super) struct NativeGraphExecutionProfile {
    pub(super) hidden_size: u64,
    pub(super) attention: super::dispatch::AttentionGeometry,
    pub(super) rope: FirstNativeRopeConfig,
    pub(super) kv_layer_count: usize,
    pub(super) decoder_layer_count: usize,
    pub(super) kv_head_dimensions: Vec<Option<(u64, u64)>>,
    pub(super) has_latent_attention: bool,
}

impl From<&E2eFixture> for NativeGraphExecutionProfile {
    fn from(fixture: &E2eFixture) -> Self {
        Self {
            hidden_size: fixture.config.architecture.hidden_size,
            attention: super::dispatch::AttentionGeometry::from(&fixture.config.architecture),
            rope: fixture.config.rope.clone(),
            kv_layer_count: fixture.config.kv_layer_count(),
            decoder_layer_count: fixture.config.architecture.layer_count as usize,
            kv_head_dimensions: fixture.config.kv_head_dimensions(),
            has_latent_attention: fixture.config.latent_attention.is_some(),
        }
    }
}

/// Dispatches one graph node's Operator through the published prepared plan.
/// The graph declares the operator's structural attributes; the caller
/// supplies an absolute position when a decode graph is reused.
pub(super) fn dispatch_first_native_graph_node(
    ctx: &mut FirstNativeDispatchContext<'_>,
    profile: &NativeGraphExecutionProfile,
    node: &ExecutionNode,
    mut inputs: Vec<NodeValue>,
    absolute_position_override: Option<u64>,
    kv_cache_id: &KvCacheId,
) -> Result<(KernelDispatchResult, Vec<NodeValue>), InferenceApiError> {
    let node_id = node.id.as_str();
    // Resolved once, before dispatch: this node's output edge's own final
    // resource identity, and the placement/owner it should be pre-admitted
    // under (`unify-provider-output-admission-and-residency`'s Decision 3).
    // Every operator below except a "rope" whose output carries KV-cache
    // semantics (see that arm) targets this directly instead of
    // letting its own dispatch function synthesize a Kernel-internal id
    // that would later need a separate download-then-reupload to reach the
    // edge.
    let output_target = {
        let output_edge =
            node.outputs
                .first()
                .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has no output edge"),
                })?;
        let output_resource_id = ctx.edge_resource(output_edge.as_str());
        let placement =
            resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id);
        let owner = ctx.output_owner(kv_cache_id);
        (output_resource_id, placement, owner)
    };
    // Optional operator forms a Kernel could ignore reach only Providers
    // whose every Kernel for the operator declares them
    // (`dispatch-layered-model-forms`).
    if let Some((provider, pins)) = ctx.prepared_plan.as_ref().and_then(|plan| {
        let binding = plan.node_bindings.first()?;
        Some((binding.provider.clone(), plan.pin_set.clone()))
    }) {
        for feature in crate::operator::required_kernel_features(
            node.operator.name(),
            &node.attributes,
            node.inputs.len(),
        ) {
            let operator = node.operator.name();
            if !provider_kernels_declare_under(ctx.runtime, &pins, &provider, operator, feature) {
                return Err(InferenceApiError::KernelUnavailable {
                    reason: format!(
                        "graph node '{node_id}' needs the '{feature}' form of operator '{}', \
                         which Provider {provider:?} does not advertise",
                        node.operator.name()
                    ),
                });
            }
        }
    }
    match node.operator.name() {
        "embedding" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 embedding inputs"),
                });
            }
            // The graph declares [ids, table]; the embedding kernel's
            // invocation convention (matching every other production
            // dispatch of this operator) is (table, ids).
            let ids = inputs.remove(0);
            let table = inputs.remove(0);
            let sequence_length = ids.shape().first().copied().unwrap_or(0);
            // The table's own row width: the hidden size for token
            // embeddings, another width for e.g. per-layer input tables.
            let width = table.shape().get(1).copied().unwrap_or(profile.hidden_size);
            let output_descriptor = TensorDescriptor::new(
                ShapeDescriptor::new([sequence_length, width]),
                DTypeDescriptor::portable(ComputeDType::Float32),
                LayoutDescriptor::Contiguous,
            );
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                node.operator.clone(),
                vec![
                    node_input_resource(node_id, "table", table),
                    node_input_resource(node_id, "ids", ids),
                ],
                output_descriptor,
                Some(output_target),
                // `scale` (`dispatch-layered-model-forms`).
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "rmsnorm" => {
            // One input for a scale-less RMSNorm (`dispatch-layered-model-forms`).
            if !(1..=2).contains(&inputs.len()) {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 1 or 2 rmsnorm inputs"),
                });
            }
            // Both inputs are eligible for Resident passthrough now
            // (`make-first-native-cuda-hot-path-device-resident` reverses
            // `enable-device-resident-kernel-chaining` design.md's earlier
            // Non-Goal here, once verified unnecessary: both real Kernels
            // already accept a `[cols]` weight and broadcast internally,
            // so there is no Rust-side transform left that would force
            // materialization). Its output still targets the edge's final
            // identity directly, same as every other operator here.
            let input = inputs.remove(0);
            let weight = inputs.pop();
            let epsilon = node_attribute_f64(node, "epsilon")? as f32;
            dispatch_rmsnorm_node(
                ctx,
                node_id,
                input,
                weight,
                epsilon,
                &node.attributes,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "matmul" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 matmul inputs"),
                });
            }
            let a = inputs.remove(0);
            let b = inputs.remove(0);
            dispatch_qwen_matmul(ctx, node_id, a, b, Some(output_target))
                .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "matmul-bias" | "matmul-residual" | "gated-matmul" => {
            if inputs.len() != 3 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' expects 3 {} inputs",
                        node.operator.name()
                    ),
                });
            }
            let a = inputs.remove(0);
            let b = inputs.remove(0);
            let extra = inputs.remove(0);
            dispatch_qwen_matmul_fused(
                ctx,
                node_id,
                node.operator.clone(),
                a,
                b,
                extra,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "silu-mul" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 silu-mul inputs"),
                });
            }
            let gate = inputs.remove(0);
            let up = inputs.remove(0);
            dispatch_qwen_binary_same_shape(
                ctx,
                node_id,
                "silu-mul",
                OperatorFamily::Activation,
                gate,
                up,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "rope" | "rope-by-row" => {
            let by_row = node.operator.name() == "rope-by-row";
            let expected = 1 + usize::from(by_row);
            if inputs.len() != expected {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects {expected} rope input(s)"),
                });
            }
            // A single Kernel invocation now rotates every head block at
            // once (`make-first-native-cuda-hot-path-device-resident`),
            // so this input is `NodeValue`-eligible for Resident
            // passthrough like every other operator here -- no more
            // forced materialization, no more per-head Rust slicing.
            let input = inputs.remove(0);
            let head_dimension = node_attribute_u64(node, "dimension")?;
            // `head_count` is explicit graph data set by the Qwen Model
            // Component (Q = attention_head_count, K = kv_head_count --
            // correct for GQA/MQA); absent reproduces the portable `rope`
            // Operator's own single-block default (`1`), exactly like
            // every other Provider's "rope" dispatch arm
            // (`reference_cpu.rs`, `providers/cpu`, `providers/cuda`).
            // Runtime never infers it from a node identifier or naming
            // convention (`operator` spec's RoPE Operator requirement).
            //
            // audit-complet-cuda-hot-path-2026-09-08 P1-2 / Correctif D:
            // the id-suffix fallback this used to have
            // (`qwen_rope_head_count`) was removed only after fixing its
            // real prerequisite, not by assuming the audit's premise held
            // -- `components/qwen`'s checked-in, precompiled
            // `qwen-real.component.wasm` test fixture (the real Component
            // `build_first_native_graphs_from_real_qwen_component` invokes
            // for every default `cargo test` run) did not emit
            // `head_count` on its `rope_q`/`rope_k` nodes even though the
            // Rust-side `qwen_model_component.rs` did, so a first attempt
            // at removing this fallback (proven, not assumed) broke
            // `e2e_graph_executor_matches_full_sequence_oracle` with a
            // wrong-but-plausible decode-logits divergence -- exactly the
            // silent-wrong-answer failure mode this design exists to
            // prevent. Fixed at the source instead: `components/qwen`'s
            // `rope_attrs` now sets `head_count` (Q = `ATTENTION_HEAD_COUNT`,
            // K = `KV_HEAD_COUNT`) and the fixture `.wasm` was regenerated
            // from that fix, confirmed green against the full suite before
            // this fallback was removed.
            let head_count = match node.attributes.get("head_count") {
                Some(OperatorAttributeValue::Integer(value)) if *value >= 0 => *value as u64,
                Some(_) => {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' attribute 'head_count' is not a non-negative integer"
                        ),
                    });
                }
                None => 1,
            };
            let base = node_attribute_f64(node, "base")?;
            // `fix-rope-rotation-pairing`: the Model Component declares the
            // pairing on the node; absent keeps the interleaved default.
            // Forwarded to the Kernel as-is, never inferred.
            let pairing = match node.attributes.get("rotation_pairing") {
                None => RopePairing::Interleaved,
                Some(OperatorAttributeValue::String(value)) => RopePairing::from_attribute(value)
                    .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' attribute 'rotation_pairing' value '{value}' is not supported"
                        ),
                    })?,
                Some(_) => {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' attribute 'rotation_pairing' is not a string"
                        ),
                    });
                }
            };
            let positions = if by_row {
                super::dispatch::RopePositions::ByRow(inputs.remove(0))
            } else {
                super::dispatch::RopePositions::From(
                    absolute_position_override
                        .map(Ok)
                        .unwrap_or_else(|| node_attribute_u64(node, "position_offset"))?,
                )
            };
            // Per-frequency scaling is model-family
            // semantics: the Model Component declares it on the node and the
            // Runtime forwards it unchanged, never deriving it itself.
            let planning = |reason: String| InferenceApiError::GraphPlanningFailed {
                reason: format!("graph node '{node_id}': {reason}"),
            };
            let yarn = crate::operator::RopeYarnFrequencyScaling::from_attributes(&node.attributes)
                .map_err(planning)?;
            let frequency_scaling = match yarn {
                Some(_) => None,
                None => {
                    crate::operator::RopeBandedFrequencyScaling::from_attributes(&node.attributes)
                        .map_err(planning)?
                }
            };
            let rope_config = FirstNativeRopeConfig {
                base,
                scale: profile.rope.scale,
                dimension: head_dimension,
                position_mode: profile.rope.position_mode,
                dynamic_scaling_supported: profile.rope.dynamic_scaling_supported,
                frequency_scaling: profile.rope.frequency_scaling,
            };
            // `output_target` is not passed when RoPE's output edge carries
            // KV-cache semantics (`rope_k`): `execute_first_native_graph_nodes`
            // appends that output to the history itself, and pre-admitting
            // it here too caused a genuine regression (double-admission
            // racing the KV-cache pending-write path) caught by the full
            // oracle comparison suite. Every other RoPE output (`rope_q`)
            // is written straight into its edge like any other operator's,
            // instead of being downloaded to the host and uploaded back
            // after the dispatch (`attribute-redacted-inference-costs`: 24
            // synchronizing round trips per CUDA decode step).
            let output_has_kv_semantics = node.outputs.first().is_none_or(|edge_id| {
                ctx.graph.as_ref().is_none_or(|graph| {
                    graph
                        .graph()
                        .edges
                        .get(edge_id)
                        .is_none_or(|edge| edge.kv_cache.is_some())
                })
            });
            let partial_rotary_factor = match node.attributes.get("partial_rotary_factor") {
                None => None,
                Some(OperatorAttributeValue::Float(factor)) => Some(*factor),
                Some(_) => {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' attribute 'partial_rotary_factor' is not a float"
                        ),
                    });
                }
            };
            dispatch_rope_node(
                ctx,
                node_id,
                input,
                head_count,
                &rope_config,
                pairing,
                frequency_scaling.as_ref(),
                yarn.as_ref(),
                partial_rotary_factor,
                positions,
                (!output_has_kv_semantics).then_some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        // `express-latent-attention-forms`: the only `concat` a graph
        // declares joins heads; KV-history concatenation is the Runtime's own.
        "concat" => {
            if inputs.len() != 2
                || crate::operator::concat_axis(&node.attributes)
                    != Some(crate::operator::ConcatAxis::Heads)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' must be a two-input concat with axis 'heads'"
                    ),
                });
            }
            let head_count = node_attribute_u64(node, "head_count")?;
            let second_head_count = match node.attributes.get("second_head_count") {
                None => head_count,
                Some(_) => node_attribute_u64(node, "second_head_count")?,
            };
            let first = inputs.remove(0);
            let second = inputs.remove(0);
            dispatch_concat_heads(
                ctx,
                node_id,
                first,
                second,
                head_count,
                second_head_count,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        // Qwen4-Exp's blocks (`support-qwen38-flash-next` lot 3). Their output
        // shapes follow from their inputs and attributes.
        name @ ("gated-residual"
        | "gated-residual-final"
        | "gated-residual-inject"
        | "repeat-features"
        | "qsa-select"
        | "ngram-embedding"
        | "ngram-ple") => {
            let input_shapes: Vec<Vec<u64>> =
                inputs.iter().map(|value| value.shape().to_vec()).collect();
            let shapes = crate::operator_semantics::hyper_stream_output_shapes(
                name,
                &input_shapes,
                &node.attributes,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: format!("graph node '{node_id}' ({name}): {error}"),
            })?;
            if node.outputs.len() != shapes.len() {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' ({name}) declares {} output edge(s), not {}",
                        node.outputs.len(),
                        shapes.len()
                    ),
                });
            }
            if let Some(graph) = ctx.graph.as_ref() {
                for (index, (edge_id, shape)) in node.outputs.iter().zip(&shapes).enumerate() {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if &edge.descriptor.shape.dimensions != shape {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' output {index} has the wrong shape"
                            ),
                        });
                    }
                }
            }
            let mut targets = vec![output_target];
            for edge_id in &node.outputs[1..] {
                targets.push((
                    ctx.edge_resource(edge_id.as_str()),
                    resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                    ctx.output_owner(kv_cache_id),
                ));
            }
            let family = if matches!(
                name,
                "gated-residual" | "gated-residual-final" | "ngram-ple"
            ) {
                OperatorFamily::LinearAlgebra
            } else {
                OperatorFamily::Tensor
            };
            dispatch_pure_operator_outputs(
                ctx,
                node_id,
                dispatch_operator_id(name, family),
                inputs,
                targets,
                &shapes,
                node.attributes.clone(),
            )
        }
        name @ ("mamba2-mixer" | "gated-delta-mixer") => {
            let valid_inputs = if name == "mamba2-mixer" {
                (10..=13).contains(&inputs.len())
            } else {
                // The token mask is optional.
                (12..=13).contains(&inputs.len())
            };
            if !valid_inputs || node.outputs.len() != 3 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has invalid {name} arity"),
                });
            }
            if let Some(graph) = ctx.graph.as_ref() {
                for (index, edge_id) in node.outputs.iter().enumerate() {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if edge.descriptor.shape.dimensions != inputs[index].shape() {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' output {index} has the wrong shape"
                            ),
                        });
                    }
                }
            }
            let second: OutputTarget = (
                ctx.edge_resource(node.outputs[1].as_str()),
                resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                ctx.output_owner(kv_cache_id),
            );
            let third: OutputTarget = (
                ctx.edge_resource(node.outputs[2].as_str()),
                resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                ctx.output_owner(kv_cache_id),
            );
            dispatch_three_output_mixer(
                ctx,
                node_id,
                dispatch_operator_id(name, OperatorFamily::LinearAlgebra),
                inputs,
                [output_target, second, third],
                node.attributes.clone(),
            )
        }
        "mamba3-mimo" => {
            if inputs.len() != 18 || node.outputs.len() != 5 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 18 inputs and 5 outputs"),
                });
            }
            if let Some(graph) = ctx.graph.as_ref() {
                for (edge_id, input_index) in node.outputs.iter().zip([2, 8, 9, 10, 11]) {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if edge.descriptor.shape.dimensions != inputs[input_index].shape() {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' has an output with the wrong shape"
                            ),
                        });
                    }
                }
            }
            let target = |index: usize| -> OutputTarget {
                (
                    ctx.edge_resource(node.outputs[index].as_str()),
                    resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                    ctx.output_owner(kv_cache_id),
                )
            };
            let targets = [output_target, target(1), target(2), target(3), target(4)];
            dispatch_mamba3_mimo(ctx, node_id, inputs, targets, node.attributes.clone())
        }
        "mamba3-mixer" => {
            if inputs.len() != 16 || node.outputs.len() != 5 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 16 inputs and 5 outputs"),
                });
            }
            let config = crate::operator_semantics::mamba3_mixer_from_attributes(&node.attributes)
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?;
            let [tokens, hidden] = inputs[0].shape() else {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects rank-two hidden states"),
                });
            };
            let width = config
                .geometry
                .heads
                .checked_mul(config.geometry.head_dim)
                .and_then(|width| u64::try_from(width).ok())
                .filter(|&width| hidden.checked_mul(2) == Some(width) && *tokens > 0 && *hidden > 0)
                .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has invalid hidden geometry"),
                })?;
            let output_shape = [*tokens, width];
            if let Some(graph) = ctx.graph.as_ref() {
                let expected: [&[u64]; 5] = [
                    &output_shape,
                    inputs[1].shape(),
                    inputs[2].shape(),
                    inputs[3].shape(),
                    inputs[4].shape(),
                ];
                for (edge_id, shape) in node.outputs.iter().zip(expected) {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if edge.descriptor.shape.dimensions != shape {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' has an output with the wrong shape"
                            ),
                        });
                    }
                }
            }
            let target = |index: usize| -> OutputTarget {
                (
                    ctx.edge_resource(node.outputs[index].as_str()),
                    resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                    ctx.output_owner(kv_cache_id),
                )
            };
            let targets = [output_target, target(1), target(2), target(3), target(4)];
            dispatch_mamba3_mixer(
                ctx,
                node_id,
                inputs,
                targets,
                node.attributes.clone(),
                output_shape,
            )
        }
        name @ ("projected-differential-attention"
        | "windowed-projected-differential-attention") => {
            if inputs.len() != 17 || node.outputs.len() != 5 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 17 inputs and 5 outputs"),
                });
            }
            let config =
                crate::operator_semantics::projected_differential_attention_from_attributes(
                    &node.attributes,
                )
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?;
            let [tokens, _hidden] = inputs[0].shape() else {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects rank-two hidden states"),
                });
            };
            let total = u64::try_from(config.past_length)
                .ok()
                .and_then(|n| n.checked_add(*tokens))
                .filter(|&n| n > 0 && *tokens > 0)
                .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid sequence length"),
                })?;
            let output_shape = [
                *tokens,
                (config.query_heads - config.kv_heads) as u64,
                config.head_dim as u64,
            ];
            let retained = if name == "windowed-projected-differential-attention" {
                let window = config.attention.window_left.ok_or_else(|| {
                    InferenceApiError::GraphPlanningFailed {
                        reason: format!("graph node '{node_id}' requires a finite window"),
                    }
                })?;
                total
                    .min(u64::try_from(window).map_err(|_| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a window too large"),
                        }
                    })?)
                    .max(1)
            } else {
                total
            };
            let history_shape = [retained, config.kv_heads as u64, config.head_dim as u64];
            if let Some(graph) = ctx.graph.as_ref() {
                let shapes: [&[u64]; 5] = [
                    &output_shape,
                    inputs[1].shape(),
                    inputs[2].shape(),
                    &history_shape,
                    &history_shape,
                ];
                for (edge_id, shape) in node.outputs.iter().zip(shapes) {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if edge.descriptor.shape.dimensions != shape {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' has an output with the wrong shape"
                            ),
                        });
                    }
                }
            }
            let target = |index: usize| -> OutputTarget {
                (
                    ctx.edge_resource(node.outputs[index].as_str()),
                    resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                    ctx.output_owner(kv_cache_id),
                )
            };
            let targets = [output_target, target(1), target(2), target(3), target(4)];
            dispatch_projected_differential_attention(
                ctx,
                node_id,
                name,
                inputs,
                targets,
                node.attributes.clone(),
                (output_shape, history_shape),
            )
        }
        "token-shift" => {
            if inputs.len() != 4 || node.outputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 4 inputs and 2 outputs"),
                });
            }
            if let Some(graph) = ctx.graph.as_ref() {
                for (edge_id, input_index) in node.outputs.iter().zip([0, 3]) {
                    let edge = graph.graph().edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("graph node '{node_id}' has a missing output edge"),
                        }
                    })?;
                    if edge.descriptor.shape.dimensions != inputs[input_index].shape() {
                        return Err(InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "graph node '{node_id}' has an output with the wrong shape"
                            ),
                        });
                    }
                }
            }
            let state_target = (
                ctx.edge_resource(node.outputs[1].as_str()),
                resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                ctx.output_owner(kv_cache_id),
            );
            dispatch_token_shift(
                ctx,
                node_id,
                inputs,
                [output_target, state_target],
                node.attributes.clone(),
            )
        }
        "affine-layernorm" => {
            if !(2..=3).contains(&inputs.len()) {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' expects input, scale and optional bias"
                    ),
                });
            }
            let shape = inputs[0].shape().to_vec();
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' has an invalid affine-layernorm output shape"
                    ),
                });
            }
            let resources = inputs
                .into_iter()
                .enumerate()
                .map(|(index, value)| node_input_resource(node_id, &format!("input{index}"), value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("affine-layernorm", OperatorFamily::Normalization),
                resources,
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "flatten-heads" => {
            if inputs.len() != 1 || node.outputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' expects one attention tensor and output"
                    ),
                });
            }
            let input = inputs.remove(0);
            let shape =
                crate::operator_semantics::flatten_heads_shape(input.shape()).map_err(|error| {
                    InferenceApiError::GraphPlanningFailed {
                        reason: error.to_string(),
                    }
                })?;
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid flattened output shape"),
                });
            }
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                node.operator.clone(),
                vec![node_input_resource(node_id, "input", input)],
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "l2-normalize" => {
            if inputs.len() != 1 || node.outputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects one input and output"),
                });
            }
            crate::operator_semantics::l2_normalize_epsilon(&node.attributes).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })?;
            let input = inputs.remove(0);
            crate::operator_semantics::l2_normalize_validate(input.shape()).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })?;
            let shape = input.shape().to_vec();
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid normalized output"),
                });
            }
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                node.operator.clone(),
                vec![node_input_resource(node_id, "input", input)],
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "position-range" => {
            if inputs.len() != 1 || node.outputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' expects one position anchor and output"
                    ),
                });
            }
            let declared_offset = crate::operator_semantics::position_range_offset(
                &node.attributes,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?;
            let offset = absolute_position_override.unwrap_or(declared_offset);
            let input = inputs.remove(0);
            let tokens = crate::operator_semantics::position_range_validate(input.shape(), offset)
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?;
            let shape = [tokens];
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid position output shape"),
                });
            }
            let mut attributes = node.attributes.clone();
            attributes.insert(
                "position_offset".into(),
                OperatorAttributeValue::Integer(offset as i64),
            );
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                node.operator.clone(),
                vec![node_input_resource(node_id, "anchor", input)],
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                attributes,
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "slice-last" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects one slice input"),
                });
            }
            let input = inputs.remove(0);
            let (rows, columns) = input.rows_cols()?;
            let (start, width) = crate::operator_semantics::slice_last_attributes(&node.attributes)
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?;
            if rows == 0 || start.checked_add(width).is_none_or(|end| end > columns) {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid slice range"),
                });
            }
            let shape = [rows, width];
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' has an invalid slice output shape"),
                });
            }
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("slice-last", OperatorFamily::Tensor),
                vec![node_input_resource(node_id, "input", input)],
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "differential-attention" => {
            if inputs.len() != 4 || node.outputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects q, k, v and lambda logits"),
                });
            }
            crate::operator_semantics::differential_attention_from_attributes(&node.attributes)
                .map_err(|error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                })?;
            let ([tokens, query_heads, width], [keys, kv_heads, key_width]) =
                (inputs[0].shape(), inputs[1].shape())
            else {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects rank-three q and k"),
                });
            };
            if *tokens == 0
                || *keys < *tokens
                || *kv_heads == 0
                || *width == 0
                || *key_width != *width
                || query_heads / kv_heads < 2
                || !query_heads.is_multiple_of(*kv_heads)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' has invalid differential attention geometry"
                    ),
                });
            }
            let shape = [*tokens, query_heads - kv_heads, *width];
            if let Some(graph) = ctx.graph.as_ref()
                && graph
                    .graph()
                    .edges
                    .get(&node.outputs[0])
                    .is_none_or(|edge| edge.descriptor.shape.dimensions != shape)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' has an invalid differential attention output shape"
                    ),
                });
            }
            let resources = inputs
                .into_iter()
                .enumerate()
                .map(|(index, value)| node_input_resource(node_id, &format!("input{index}"), value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("differential-attention", OperatorFamily::Attention),
                resources,
                f32_tensor_descriptor_from_shape(&shape),
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "encoder-attention" => {
            if inputs.len() != 4 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects q, k, v and a key mask"),
                });
            }
            let output_descriptor = f32_tensor_descriptor_from_shape(inputs[0].shape());
            let resources = ["q", "k", "v", "key_mask"]
                .into_iter()
                .zip(inputs)
                .map(|(role, value)| node_input_resource(node_id, role, value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("encoder-attention", OperatorFamily::Attention),
                resources,
                output_descriptor,
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "attention" => {
            // Five inputs: latent K and V and their key and value
            // projections (`latent_kv_width`, `chunk-latent-prefills`); four
            // with `token_selection`: the key positions each query reads
            // (`support-qwen38-flash-next`).
            let selection_form = matches!(
                node.attributes.get("token_selection"),
                Some(OperatorAttributeValue::Boolean(true))
            );
            let expected: &[usize] = if selection_form { &[4] } else { &[3, 5] };
            if !expected.contains(&inputs.len()) {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' expects {} attention inputs",
                        if selection_form {
                            "4 (with token_selection)"
                        } else {
                            "3 or 5"
                        }
                    ),
                });
            }
            let q = inputs.remove(0);
            let k = inputs.remove(0);
            let v = inputs.remove(0);
            let extra = if selection_form {
                super::dispatch::AttentionExtraInputs::Selection(inputs.remove(0))
            } else if inputs.len() == 2 {
                let w_k = inputs.remove(0);
                let w_v = inputs.remove(0);
                super::dispatch::AttentionExtraInputs::LatentWeights([w_k, w_v])
            } else {
                super::dispatch::AttentionExtraInputs::None
            };
            let key_count = node
                .inputs
                .get(1)
                .and_then(|edge| ctx.bounded_kv_edges.get(edge))
                .copied();
            super::dispatch::dispatch_attention_with_latent_weights(
                ctx,
                node_id,
                [q, k, v],
                extra,
                &profile.attention,
                &node.attributes,
                Some(output_target),
                key_count,
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        // The graph rewrite set every attribute, so the node's are the
        // Kernel's (`share_decode_graph`).
        "attention-by-row" => {
            let output_descriptor = match inputs.first() {
                Some(q) => f32_tensor_descriptor_from_shape(q.shape()),
                None => {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!("graph node '{node_id}' has no attention inputs"),
                    });
                }
            };
            let resources = ["q", "k", "v", "rows"]
                .into_iter()
                .chain(std::iter::repeat("store"))
                .zip(inputs)
                .map(|(role, value)| node_input_resource(node_id, role, value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("attention-by-row", OperatorFamily::Attention),
                resources,
                output_descriptor,
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "geodesic-residual" => {
            if inputs.len() != 4 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 4 geodesic-residual inputs"),
                });
            }
            let output_descriptor = f32_tensor_descriptor_from_shape(inputs[0].shape());
            let resources = ["residual", "branch", "scale", "bias"]
                .into_iter()
                .zip(inputs)
                .map(|(role, value)| node_input_resource(node_id, role, value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("geodesic-residual", OperatorFamily::Tensor),
                resources,
                output_descriptor,
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "moe-experts" => {
            // The sigmoid form adds a selection bias before the optional
            // per-expert scale. The baseline sixth input remains the scale.
            let sigmoid_form = matches!(
                node.attributes.get("routing_scoring"),
                Some(OperatorAttributeValue::String(scoring)) if scoring == "sigmoid"
            );
            let ungated = matches!(
                node.attributes.get("activation"),
                Some(OperatorAttributeValue::String(name)) if name == "relu_squared"
            );
            if ungated && !sigmoid_form {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' requires sigmoid routing for ungated relu_squared experts"
                    ),
                });
            }
            let valid_inputs = if ungated {
                5..=6
            } else if sigmoid_form {
                6..=7
            } else {
                5..=6
            };
            if !valid_inputs.contains(&inputs.len()) {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{node_id}' has the wrong number of moe-experts inputs"
                    ),
                });
            }
            let (rows, cols) = inputs[0].rows_cols()?;
            let output_descriptor = f32_tensor_descriptor_from_shape(&[rows, cols]);
            let mut roles = vec!["h", "logits", "gate"];
            if !ungated {
                roles.push("up");
            }
            roles.push("down");
            if sigmoid_form {
                roles.push("selection_bias");
            }
            roles.push("per_expert_scale");
            let resources = roles
                .into_iter()
                .zip(inputs)
                .map(|(role, value)| node_input_resource(node_id, role, value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("moe-experts", OperatorFamily::LinearAlgebra),
                resources,
                output_descriptor,
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        // `cache-latent-attention-history`: per-group products, the
        // weight's row groups matching the input's column groups.
        "batched-matmul" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 batched-matmul inputs"),
                });
            }
            let groups = match node.attributes.get("group_count") {
                Some(OperatorAttributeValue::Integer(groups)) if *groups > 0 => *groups as u64,
                _ => {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' needs a positive batched-matmul group_count"
                        ),
                    });
                }
            };
            let (rows, _) = inputs[0].rows_cols()?;
            let (b_rows, b_cols) = inputs[1].rows_cols()?;
            // Each group's block is `[K, N]`, or `[N, K]` with `transpose_b`.
            let n = match node.attributes.get("transpose_b") {
                Some(OperatorAttributeValue::Boolean(true)) => b_rows / groups,
                _ => b_cols,
            };
            let output_descriptor = f32_tensor_descriptor_from_shape(&[rows, groups * n]);
            let resources = ["a", "b"]
                .into_iter()
                .zip(inputs)
                .map(|(role, value)| node_input_resource(node_id, role, value))
                .collect();
            dispatch_reference_cpu_operator_pre_admitted(
                ctx,
                node_id,
                dispatch_operator_id("batched-matmul", OperatorFamily::LinearAlgebra),
                resources,
                output_descriptor,
                Some(output_target),
                node.attributes.clone(),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "row-scale" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 row-scale inputs"),
                });
            }
            let x = inputs.remove(0);
            let scale = inputs.remove(0);
            dispatch_qwen_binary_same_shape(
                ctx,
                node_id,
                "row-scale",
                OperatorFamily::Tensor,
                x,
                scale,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "activation" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 1 activation input"),
                });
            }
            let input = inputs.remove(0);
            dispatch_qwen_unary(
                ctx,
                node_id,
                "activation",
                OperatorFamily::Activation,
                input,
                node.attributes.clone(),
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "remainder-scalar" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects one remainder input"),
                });
            }
            crate::operator_semantics::remainder_scalar_divisor(&node.attributes).map_err(
                |error| InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                },
            )?;
            dispatch_qwen_unary(
                ctx,
                node_id,
                "remainder-scalar",
                OperatorFamily::Tensor,
                inputs.remove(0),
                node.attributes.clone(),
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "add-scalar" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects one add-scalar input"),
                });
            }
            crate::operator_semantics::add_scalar_value(&node.attributes).map_err(|error| {
                InferenceApiError::GraphPlanningFailed {
                    reason: error.to_string(),
                }
            })?;
            dispatch_qwen_unary(
                ctx,
                node_id,
                "add-scalar",
                OperatorFamily::Tensor,
                inputs.remove(0),
                node.attributes.clone(),
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "gelu" | "gelu-exact" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 1 gelu input"),
                });
            }
            let input = inputs.remove(0);
            // `approximate` (`dispatch-layered-model-forms`).
            dispatch_qwen_unary(
                ctx,
                node_id,
                node.operator.name(),
                OperatorFamily::Activation,
                input,
                node.attributes.clone(),
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "silu" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 1 silu input"),
                });
            }
            let input = inputs.remove(0);
            dispatch_qwen_unary(
                ctx,
                node_id,
                "silu",
                OperatorFamily::Activation,
                input,
                BTreeMap::new(),
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "add" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 add inputs"),
                });
            }
            let a = inputs.remove(0);
            let b = inputs.remove(0);
            // `dispatch_qwen_binary_same_shape` derives each input's
            // resource descriptor from its own real shape (`node_input_
            // resource`) and the output descriptor from `a`'s shape alone
            // -- exactly `ShapeRule::RowBroadcastAdd`'s contract (task
            // 10.5's sibling QKV bias support: `b` is a real `[dim]`
            // bias, broadcast by the Kernel itself, e.g. `providers/cpu::
            // add`). Its name predates this second use; nothing in it
            // assumes `a` and `b` share a shape.
            dispatch_qwen_binary_same_shape(
                ctx,
                node_id,
                "add",
                OperatorFamily::Tensor,
                a,
                b,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "mul" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 mul inputs"),
                });
            }
            let a = inputs.remove(0);
            let b = inputs.remove(0);
            dispatch_qwen_binary_same_shape(
                ctx,
                node_id,
                "mul",
                OperatorFamily::Tensor,
                a,
                b,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "residual-add" => {
            if inputs.len() != 2 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 2 residual-add inputs"),
                });
            }
            let a = inputs.remove(0);
            let b = inputs.remove(0);
            dispatch_qwen_binary_same_shape(
                ctx,
                node_id,
                "residual-add",
                OperatorFamily::Tensor,
                a,
                b,
                Some(output_target),
            )
            .map(|(dispatch, value)| (dispatch, vec![value]))
        }
        "split" => {
            if inputs.len() != 1 {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!("graph node '{node_id}' expects 1 split input"),
                });
            }
            let input = inputs.remove(0);
            let second_output_edge =
                node.outputs
                    .get(1)
                    .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' (operator 'split') expects 2 output edges"
                        ),
                    })?;
            let second_output_target: OutputTarget = (
                ctx.edge_resource(second_output_edge.as_str()),
                resolved_output_placement(ctx.runtime, ctx.prepared_plan.as_deref(), &node.id),
                ctx.output_owner(kv_cache_id),
            );
            dispatch_qwen_split(
                ctx,
                node_id,
                input,
                [Some(output_target), Some(second_output_target)],
                node.attributes.clone(),
            )
        }
        other => Err(InferenceApiError::OperatorUnsupported {
            reason: format!(
                "first-native graph executor has no dispatch for operator '{other}' at node '{node_id}'"
            ),
        }),
    }
}

/// Generic first-native graph executor: walks `graph`'s dependency order
/// (`first_native_graph_execution_order`), resolving each node's inputs from
/// pre-bound graph inputs (`initial_bindings`), previously computed
/// intermediates, or Model Artifact weights (`resolve_first_native_weight_edge`),
/// concatenating historical Runtime KV state for any edge whose
/// `GraphKvCacheBehavior::Append` metadata says so, dispatching every node
/// through the published `PreparedExecutionPlan`
/// (`dispatch_first_native_graph_node`), and returning every edge's bound value plus
/// the updated per-layer KV state.
/// Resolves the executing Provider's [`ProviderExecutionApi`] from Runtime's
/// own provider registration (see [`ProviderLoader::provider`]) rather than
/// constructing an unregistered throwaway. Unlike the downcast this replaced
/// (Correctif 3), this performs no concrete-type recovery: it only requires
/// that the registered Provider advertises `ProviderExecutionApi`, and
/// dispatch reaches it purely through that trait object. Fails closed with a
/// structured error if the named provider was never registered, or does not
/// implement `ProviderExecutionApi` at all.
pub(super) fn resolve_kernel_execution_provider(
    runtime: &Runtime,
    provider_binding: &ProviderBinding,
) -> Result<Arc<dyn ProviderExecutionApi>, InferenceApiError> {
    let provider = runtime
        .providers()
        .provider(provider_binding.as_str())
        .ok_or_else(|| InferenceApiError::ProviderUnavailable {
            reason: format!("provider '{provider_binding}' is not registered with Runtime"),
        })?;
    provider
        .execution_api()
        .ok_or_else(|| InferenceApiError::ProviderUnavailable {
            reason: format!(
                "registered provider '{provider_binding}' does not implement ProviderExecutionApi"
            ),
        })
}

/// A completed graph execution's dispatch evidence, every edge's bound
/// value (graph inputs, intermediates, and outputs, keyed by
/// [`TensorEdgeId`]), and the updated per-layer KV state.
pub(super) type FirstNativeGraphExecutionOutput = (
    KernelDispatchResult,
    BTreeMap<TensorEdgeId, HostTensor>,
    LayerKvMap,
    ProviderBinding,
);

/// Per-layer KV state, keyed by the *real, global* decoder layer number
/// (parsed from a graph edge's own `kv_cache.cache_id`, never a positional
/// index into whatever subset of layers one particular call happened to
/// touch). A full graph touches every layer `0..layer_count`, so this map
/// is dense for one; a *segment* graph
/// (`add-real-multi-device-model-instance-placement`) touches only its own
/// `[start_layer, end_layer)` range, so this map is correctly sparse (and
/// correctly keyed) for one -- a plain `Vec<FirstNativeLayerKvState>`
/// cannot represent that without silently misaligning "Vec index" against
/// "real layer number" the moment a graph does not touch layer 0..N
/// contiguously from zero.
pub type LayerKvMap = BTreeMap<usize, FirstNativeLayerKvState>;

/// [`execute_first_native_graph_nodes`]'s own return shape -- the same as
/// [`FirstNativeGraphExecutionOutput`] minus the resolved [`ProviderBinding`],
/// which only [`execute_first_native_graph`] (its caller) has resolved.
pub(super) type FirstNativeGraphNodesOutput = (
    KernelDispatchResult,
    BTreeMap<TensorEdgeId, HostTensor>,
    LayerKvMap,
);

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph(
    runtime: &mut Runtime,
    fixture: &E2eFixture,
    model_instance: &ModelInstanceId,
    kv_cache_id: &KvCacheId,
    graph: &ExecutionGraph,
    prepared_plan: &mut PreparedExecutionPlan,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
    execute_first_native_graph_materializing(
        runtime,
        fixture,
        model_instance,
        kv_cache_id,
        graph,
        prepared_plan,
        initial_bindings,
        kv_history,
        absolute_position_override,
        node_events,
        MaterializedEdges::All,
        None,
        None,
    )
}

/// [`execute_first_native_graph`], downloading only the `materialized`
/// edges once every node has run. `memo`, when given, belongs to `graph`.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph_materializing(
    runtime: &mut Runtime,
    fixture: &E2eFixture,
    model_instance: &ModelInstanceId,
    kv_cache_id: &KvCacheId,
    graph: &ExecutionGraph,
    prepared_plan: &mut PreparedExecutionPlan,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
    materialized: MaterializedEdges<'_>,
    memo: Option<&GraphExecutionMemo>,
    kv_stores: Option<KvStoreSpec>,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
    execute_first_native_graph_namespaced(
        runtime,
        fixture,
        model_instance,
        kv_cache_id,
        graph,
        prepared_plan,
        initial_bindings,
        kv_history,
        absolute_position_override,
        node_events,
        materialized,
        memo,
        kv_stores,
        None,
        false,
    )
}

/// [`execute_first_native_graph_materializing`] with node outputs under
/// `resource_namespace` (see `FirstNativeDispatchContext::resource_namespace`),
/// which also keeps every intermediate after its last reader.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph_namespaced(
    runtime: &mut Runtime,
    fixture: &E2eFixture,
    model_instance: &ModelInstanceId,
    kv_cache_id: &KvCacheId,
    graph: &ExecutionGraph,
    prepared_plan: &mut PreparedExecutionPlan,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
    materialized: MaterializedEdges<'_>,
    memo: Option<&GraphExecutionMemo>,
    kv_stores: Option<KvStoreSpec>,
    resource_namespace: Option<&str>,
    cleanup_on_failure: bool,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
    execute_first_native_graph_with_resident_input(
        runtime,
        fixture,
        model_instance,
        kv_cache_id,
        graph,
        prepared_plan,
        initial_bindings,
        BTreeMap::new(),
        kv_history,
        absolute_position_override,
        node_events,
        materialized,
        memo,
        kv_stores,
        resource_namespace,
        cleanup_on_failure,
        None,
    )
}

/// Which graph edges a graph execution downloads to the host once every
/// node has run. Every download waits for the Device, and a decode step's
/// graph has hundreds of edges, the KV history among them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MaterializedEdges<'a> {
    /// Every live edge (conformance and test entry points that inspect
    /// intermediate values).
    All,
    /// Only these edges, when the graph produced them.
    Only(&'a [&'a str]),
    /// Only the last row of each of these rank-2 edges (a prefill's
    /// logits: only the last prompt row's distribution is sampled), read
    /// through `read_tensor_rows` so the other rows stay on the Device.
    LastRow(&'a [&'a str]),
    /// [`Self::LastRow`] for the given row instead of the last one (a
    /// bucketed prefill's last prompt row, followed by padding rows).
    Row(&'a [&'a str], u64),
}

impl MaterializedEdges<'_> {
    /// The edges of which one row is materialized, and that row (`None`:
    /// the last).
    pub(super) fn single_row(&self) -> Option<(&[&str], Option<u64>)> {
        match *self {
            MaterializedEdges::LastRow(edges) => Some((edges, None)),
            MaterializedEdges::Row(edges, row) => Some((edges, Some(row))),
            MaterializedEdges::All | MaterializedEdges::Only(_) => None,
        }
    }
}

/// [`execute_first_native_graph`], generalized to additionally accept graph inputs
/// that are ALREADY resident in the executing Provider's own storage
/// (`resident_bindings`) rather than requiring every input to arrive as a
/// fresh `HostTensor` (`add-real-multi-device-model-instance-placement`):
/// the real, zero-Host-round-trip counterpart of a segment's own
/// `input.hidden_states_in` boundary, written directly by a real cross-
/// Device move (`CudaExecutor::copy_tensor_from_peer_admitted`,
/// `add-real-peer-to-peer-gpu-movement`) before this call, instead of a
/// `HostTensor` staged through `initial_bindings`. `execute_first_native_graph`
/// itself is a thin wrapper over this function passing an empty
/// `resident_bindings` map, unchanged in behavior for every one of its
/// existing callers.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph_with_resident_input(
    runtime: &mut Runtime,
    fixture: &E2eFixture,
    model_instance: &ModelInstanceId,
    kv_cache_id: &KvCacheId,
    graph: &ExecutionGraph,
    prepared_plan: &mut PreparedExecutionPlan,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    resident_bindings: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
    materialized: MaterializedEdges<'_>,
    memo: Option<&GraphExecutionMemo>,
    kv_stores: Option<KvStoreSpec>,
    resource_namespace: Option<&str>,
    cleanup_on_failure: bool,
    private_kv_namespace: Option<&str>,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
    execute_first_native_graph_with_profile(
        runtime,
        &NativeGraphExecutionProfile::from(fixture),
        model_instance,
        kv_cache_id,
        graph,
        prepared_plan,
        initial_bindings,
        resident_bindings,
        kv_history,
        absolute_position_override,
        node_events,
        materialized,
        memo,
        kv_stores,
        resource_namespace,
        cleanup_on_failure,
        private_kv_namespace,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph_with_profile(
    runtime: &mut Runtime,
    profile: &NativeGraphExecutionProfile,
    model_instance: &ModelInstanceId,
    kv_cache_id: &KvCacheId,
    graph: &ExecutionGraph,
    prepared_plan: &mut PreparedExecutionPlan,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    resident_bindings: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
    materialized: MaterializedEdges<'_>,
    memo: Option<&GraphExecutionMemo>,
    kv_stores: Option<KvStoreSpec>,
    resource_namespace: Option<&str>,
    cleanup_on_failure: bool,
    private_kv_namespace: Option<&str>,
) -> Result<FirstNativeGraphExecutionOutput, InferenceApiError> {
    let prepare_clock = runtime.phase_ledger().clock();
    let computed_order;
    let order = match memo {
        Some(memo) => memo.order(graph)?,
        None => {
            computed_order = first_native_graph_execution_order(graph)?;
            &computed_order[..]
        }
    };
    let fingerprinted = match memo {
        Some(memo) => FingerprintedGraph::with_known_fingerprint(graph, memo.fingerprint(graph)),
        None => FingerprintedGraph::new(graph),
    };
    // Every node in this graph binds to the same Provider; any binding names
    // it (task 5.2: resolve the executing Provider from Runtime provider
    // registration for each prepared binding).
    let provider_binding = prepared_plan
        .node_bindings
        .first()
        .map(|binding| binding.provider.clone())
        .ok_or_else(|| InferenceApiError::KernelUnavailable {
            reason: "prepared execution plan has no node bindings".into(),
        })?;
    let executor = resolve_kernel_execution_provider(runtime, &provider_binding)?;
    // In-place KV history (`append-kv-history-in-place`) only when the
    // Provider supports it and attention is the only reader of KV edges.
    let kv_stores = kv_stores.filter(|_| {
        in_place_kv_supported(runtime, &provider_binding)
            && match memo {
                Some(memo) => memo.kv_edges_feed_only_attention(graph),
                None => kv_edges_feed_only_attention(graph),
            }
    });
    // Cloning this instance's weight bindings (a small `String ->
    // TensorResourceId` map, not tensor bytes) sidesteps holding both this
    // immutable borrow and the mutable `memory_mut()` borrow below at once;
    // the actual weight tensors are read from Provider storage through
    // `resolve_first_native_weight_edge`, by resource id, per node (task 6.3/6.4).
    let (weight_bindings, row_tables) = {
        let bindings = &runtime
            .model_instance(model_instance)
            .map_err(InferenceApiError::from)?
            .definition
            .resource_bindings;
        (bindings.weights.clone(), bindings.row_tables.clone())
    };
    runtime
        .phase_ledger_mut()
        .record(prepare_clock, StepPhase::GraphPrepare);
    // Runtime's own MemoryManager is used directly (via `FirstNativeDispatchContext`
    // holding `&mut Runtime`, task group 7 / Correctif 13) rather than
    // temporarily taken out with `std::mem::take` and restored afterward --
    // that left any other code path holding `runtime` mid-call seeing a
    // default, empty `MemoryManager`, unsafe under continuous batching /
    // concurrent execution. Walking the graph is delegated to a helper
    // (rather than continuing inline) purely for readability now, not to
    // manage a restore point.
    let event_start = node_events.len();
    let cleanup_failed_resources = cleanup_on_failure && resource_namespace.is_none();
    let mut written_resources = Vec::new();
    let mut private_inputs = Vec::new();
    let result = execute_first_native_graph_nodes(
        order,
        runtime,
        profile,
        &weight_bindings,
        &row_tables,
        kv_cache_id,
        fingerprinted,
        prepared_plan,
        &executor,
        initial_bindings,
        resident_bindings,
        kv_history,
        absolute_position_override,
        node_events,
        materialized,
        kv_stores,
        resource_namespace,
        private_kv_namespace,
        private_kv_namespace.map(|_| &mut private_inputs),
        cleanup_failed_resources.then_some(&mut written_resources),
    );
    if result.is_err() && cleanup_failed_resources {
        // Only resources actually uploaded or produced by this invocation
        // are eligible: resident inputs and weights belong to the caller.
        // Namespaced replay buffers have a separate lifecycle and may be
        // shared with a recording, so they stay with that namespace.
        let produced = node_events[event_start..]
            .iter()
            .filter(|event| event.kind == InferenceApiObservationKind::TensorResourceProduced)
            .filter_map(|event| event.resource.clone());
        let resources: BTreeSet<_> = written_resources.into_iter().chain(produced).collect();
        for resource in resources {
            release_pending_kv_resource(runtime, &executor, &resource);
        }
    }
    let (dispatch, bindings, layer_kv) = result?;
    Ok((dispatch, bindings, layer_kv, provider_binding))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_first_native_graph_nodes(
    order: &[ExecutionNodeId],
    runtime: &mut Runtime,
    profile: &NativeGraphExecutionProfile,
    weight_bindings: &BTreeMap<String, TensorResourceId>,
    row_tables: &BTreeMap<String, RowTableHandle>,
    kv_cache_id: &KvCacheId,
    fingerprinted: FingerprintedGraph<'_>,
    prepared_plan: &mut PreparedExecutionPlan,
    executor: &Arc<dyn ProviderExecutionApi>,
    initial_bindings: BTreeMap<TensorEdgeId, HostTensor>,
    resident_bindings: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    kv_history: Option<&LayerKvMap>,
    absolute_position_override: Option<u64>,
    node_events: &mut Vec<PerNodeCausalEvent>,
    materialized: MaterializedEdges<'_>,
    kv_stores: Option<KvStoreSpec>,
    resource_namespace: Option<&str>,
    private_kv_namespace: Option<&str>,
    private_input_resources: Option<&mut Vec<TensorResourceId>>,
    mut written_resources: Option<&mut Vec<TensorResourceId>>,
) -> Result<FirstNativeGraphNodesOutput, InferenceApiError> {
    let graph = fingerprinted.graph();
    let mapped_projections = plan_mapped_projections(
        order,
        graph,
        weight_bindings,
        row_tables,
        &initial_bindings,
        &resident_bindings,
        prepared_plan,
    )?;
    // Recurrent state inputs read the KV cache's state: pending in this
    // attempt, else committed, else zeros (`support-qwen38-flash-next`).
    let recurrent = super::recurrent_state::recurrent_bindings(graph)?;
    let mut initial_bindings = initial_bindings;
    let mut resident_bindings = resident_bindings;
    super::recurrent_state::bind_recurrent_inputs(
        runtime,
        kv_cache_id,
        &recurrent,
        &mut initial_bindings,
        &mut resident_bindings,
    )?;
    let history_schemas = super::kv_history_inputs::bind_history_inputs(
        runtime,
        executor,
        kv_cache_id,
        graph,
        profile.kv_layer_count,
        kv_history,
        absolute_position_override,
        &mut initial_bindings,
        &mut resident_bindings,
    )?;
    // Tables read by row (`support-qwen38-flash-next` task 4.4): each
    // reading node's rows, named by this step's tokens, are hinted to their
    // mappings now, every layer's at once, and read when the node runs.
    let row_gather = super::row_gather::RowGather::plan(graph, row_tables, |node, hash| {
        super::row_gather::step_tokens(node, hash, &initial_bindings, &resident_bindings, executor)
    })?;
    if let Some(gather) = &row_gather {
        for node in graph
            .nodes
            .values()
            .filter(|node| node.operator.name() == "embedding" && gather.reads(&node.id))
        {
            let table_edge = &node.inputs[1];
            if initial_bindings.contains_key(table_edge)
                || resident_bindings.contains_key(table_edge)
            {
                return Err(InferenceApiError::GraphPlanningFailed {
                    reason: format!(
                        "graph node '{}' has both a row table and an explicit table input",
                        node.id
                    ),
                });
            }
        }
        gather.prefetch();
    }
    // This step's token count, for `PlanGuardContext::sequence_length`
    // (Correctif 4): the same value every dispatched node's Plan guards
    // were built against (`PlanGuard::SequenceRange`), read from the graph
    // input rather than recomputed per node.
    // A noninitial layer segment receives [tokens, hidden] instead of token
    // IDs. Resolve its declared boundary even when the caller supplied other
    // bindings, including token IDs that do not belong to this graph.
    let boundary = TensorEdgeId::new("input.hidden_states_in");
    let sequence_input = if graph.edges.contains_key(&boundary) {
        boundary
    } else {
        TensorEdgeId::new("input.token_ids")
    };
    let sequence_length = initial_bindings
        .get(&sequence_input)
        .map(|tensor| &tensor.shape)
        .or_else(|| {
            resident_bindings
                .get(&sequence_input)
                .map(|(_, shape)| shape)
        })
        .and_then(|shape| shape.first().copied());
    let mut dispatch_ctx = FirstNativeDispatchContext {
        runtime,
        resource_namespace: resource_namespace.map(str::to_string),
        private_input_resources,
        provider: executor.clone(),
        prepared_plan: Some(prepared_plan),
        graph: Some(fingerprinted),
        sequence_length,
        last_provider_execution: None,
        internal_selection: None,
        bounded_kv_edges: BTreeMap::new(),
        node_events,
    };
    // KV stores: the decoder layers, then one index store per indexed layer.
    let layer_count = profile.kv_layer_count;
    let decoder_layer_count = profile.decoder_layer_count;
    // Resource-based intermediates (Correctif 5): `bindings` never itself
    // holds tensor bytes. Every graph edge's live value lives exclusively in
    // the registered Provider's storage, keyed by `TensorResourceId`; this
    // map only records which resource each edge currently resolves to.
    // Graph inputs (`initial_bindings`) are the one seam where a caller
    // hands over raw values rather than an existing resource reference, so
    // they are written into Provider storage once, up front, under a
    // resource id derived from the edge id itself.
    //
    // Correctif 1: this write (and every node's `edge.*` output write
    // below) goes through `write_tensor_admitted`, not plain `write_tensor`
    // -- both are under a resource id *stable* across every call this KV
    // cache's session makes (one call per generation step), so a plain
    // `memory.allocate` here without replacement tracking would mint a new,
    // never-released allocation every step even though Provider storage
    // itself does not grow (each write overwrites the same entry) --
    // unbounded ledger growth over a long session. `write_tensor_admitted`
    // tracks and releases the allocation each resource id previously held,
    // Provider-side, so accounting stays bounded to this graph's edge count
    // no matter how many steps a session runs.
    let mut bindings: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)> = BTreeMap::new();
    let upload_clock = dispatch_ctx.runtime.phase_ledger().clock();
    for (edge_id, tensor) in initial_bindings {
        // A private observation also initializes recurrent inputs here. Keep
        // them separate from another request using the same Component graph.
        let resource_id = TensorResourceId::new(match private_kv_namespace {
            Some(namespace) => format!("{namespace}.input.{}", edge_id.as_str()),
            None => edge_id.as_str().to_string(),
        });
        let shape = tensor.shape.clone();
        dispatch_ctx
            .provider
            .write_tensor_value_admitted(
                dispatch_ctx.runtime.memory_mut(),
                resource_id.clone(),
                TensorValue::Host(tensor),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session(kv_cache_id.to_string()),
            )
            .map_err(|error| match error {
                TensorValueAdmissionError::Memory(error) => {
                    InferenceApiError::MemoryAdmissionFailed {
                        reason: format!(
                            "failed to account graph input resource '{resource_id}': {error}"
                        ),
                    }
                }
                TensorValueAdmissionError::Provider(error) => {
                    let reason =
                        format!("failed to write graph input resource '{resource_id}': {error}");
                    provider_write_failed(&error, reason)
                }
            })?;
        if let Some(written) = written_resources.as_mut() {
            written.push(resource_id.clone());
        }
        bindings.insert(edge_id, (resource_id, shape));
    }
    dispatch_ctx
        .runtime
        .phase_ledger_mut()
        .record(upload_clock, StepPhase::InputUpload);
    // Graph inputs ALREADY resident in this executing Provider's own
    // storage (`add-real-multi-device-model-instance-placement`'s real
    // peer-to-peer segment boundary, `CudaExecutor::copy_tensor_from_
    // peer_admitted` having already written the caller-chosen resource id
    // directly -- no Host round trip, no write here at all): just record
    // which resource each such edge resolves to, exactly like a freshly-
    // written `initial_bindings` entry above once it has been written.
    bindings.extend(resident_bindings);
    let mut layer_k: Vec<Option<TensorResourceId>> = vec![None; layer_count];
    let mut layer_v: Vec<Option<TensorResourceId>> = vec![None; layer_count];
    // Valid rows of each layer's in-place KV stores this step, when the
    // history is kept in place (`append-kv-history-in-place`).
    let mut layer_rows: Vec<Option<u64>> = vec![None; layer_count];
    let mut last_dispatch: Option<KernelDispatchResult> = None;
    // A prefill (several rows) keeps no intermediate past its last reader:
    // every edge's own resource stays Provider-resident until the step
    // ends otherwise, which for a long prompt is the whole graph's
    // activations at once (Qwen2.5-1.5B at 4096 tokens: about 9 GB, past a
    // 12 GB Device next to its weights). Decode steps keep theirs: a
    // captured step replays against the same resources.
    let release_intermediates = sequence_length.is_some_and(|rows| rows > 1)
        && resource_namespace.is_none()
        && matches!(
            materialized,
            MaterializedEdges::Only(_) | MaterializedEdges::LastRow(_) | MaterializedEdges::Row(..)
        );
    let kept_edges: &[&str] = match materialized {
        MaterializedEdges::Only(edges)
        | MaterializedEdges::LastRow(edges)
        | MaterializedEdges::Row(edges, _) => edges,
        MaterializedEdges::All => &[],
    };
    let mut last_reader: BTreeMap<&TensorEdgeId, usize> = BTreeMap::new();
    if release_intermediates {
        for (index, node_id) in order.iter().enumerate() {
            if let Some(node) = graph.nodes.get(node_id) {
                for edge_id in &node.inputs {
                    last_reader.insert(edge_id, index);
                }
            }
        }
    }

    let last_row_heads = materialized
        .single_row()
        .map(|(edges, _)| last_row_heads(graph, edges))
        .unwrap_or_default();
    for (node_index, node_id) in order.iter().enumerate() {
        let node =
            graph
                .nodes
                .get(node_id)
                .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                    reason: format!("first-native graph is missing node '{node_id}'"),
                })?;
        // Nodes whose own Rust code never dereferences input bytes directly
        // (they only forward the value to a Kernel dispatch) can accept an
        // already device-resident input by reference. `rmsnorm` and `rope`
        // joined this list in `make-first-native-cuda-hot-path-device-
        // resident` (task groups 2-3): `rmsnorm`'s Rust-side weight
        // broadcast and `rope`'s per-head Rust slicing were both removed --
        // neither operator's own dispatch function dereferences raw floats
        // anymore, both take `NodeValue` straight through to their Kernel
        // dispatch like every operator here. So does the head-wise
        // `concat` (`express-latent-attention-forms`): it reads only its
        // inputs' shapes. So does `batched-matmul`
        // (`cache-latent-attention-history`).
        let passthrough_eligible = matches!(
            node.operator.name(),
            "matmul"
                | "batched-matmul"
                | "matmul-bias"
                | "matmul-residual"
                | "gated-matmul"
                | "silu-mul"
                | "moe-experts"
                | "mamba2-mixer"
                | "gated-delta-mixer"
                | "gated-residual"
                | "gated-residual-final"
                | "gated-residual-inject"
                | "repeat-features"
                | "qsa-select"
                | "ngram-embedding"
                | "ngram-ple"
                | "mamba3-mimo"
                | "mamba3-mixer"
                | "token-shift"
                | "differential-attention"
                | "projected-differential-attention"
                | "windowed-projected-differential-attention"
                | "affine-layernorm"
                | "slice-last"
                | "position-range"
                | "flatten-heads"
                | "l2-normalize"
                | "remainder-scalar"
                | "add-scalar"
                | "row-scale"
                | "activation"
                | "attention"
                | "attention-by-row"
                | "encoder-attention"
                | "gelu"
                | "gelu-exact"
                | "silu"
                | "add"
                | "mul"
                | "residual-add"
                | "geodesic-residual"
                | "embedding"
                | "rmsnorm"
                | "rope"
                | "rope-by-row"
                | "concat"
                // Reads only its input's shape (`support-qwen38-flash-next`).
                | "split"
        );
        let inputs_clock = dispatch_ctx.runtime.phase_ledger().clock();
        let mut inputs = Vec::with_capacity(node.inputs.len());
        // A node reading a row table takes its rows as the table input,
        // and runs in its gathered form.
        let gathered_node;
        let (node, gathers_rows) = match &row_gather {
            Some(gather) if gather.reads(node_id) => {
                gathered_node = super::row_gather::gathered_form(node);
                (&gathered_node, true)
            }
            _ => (node, false),
        };
        for (input_index, edge_id) in node.inputs.iter().enumerate() {
            if input_index == 1
                && let Some(table) = mapped_projections.get(node_id)
            {
                let rows: Vec<_> = (0..table.rows()).collect();
                table.prefetch(&rows);
                let data = table.read_rows(&rows).map_err(|error| {
                    InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' cannot read mapped projection: {error}"
                        ),
                    }
                })?;
                let stored = HostTensor::new([table.rows(), table.columns()], data)
                    .map_err(runtime_generation_failed)?;
                let matrix = transpose_rows_cols(&stored).map_err(runtime_generation_failed)?;
                inputs.push(NodeValue::Host(matrix));
                continue;
            }
            if gathers_rows && let Some(gather) = &row_gather {
                match (node.operator.name(), input_index) {
                    // The ordinary embedding kernel reads a small table using
                    // positional ids; scale and the kernel contract stay intact.
                    ("embedding", 0) => {
                        inputs.push(NodeValue::Host(gather.gathered_ids(node_id)?));
                        continue;
                    }
                    ("embedding", 1) | ("ngram-embedding", 2) => {
                        // The read is part of resolving the node's inputs.
                        inputs.push(NodeValue::Host(gather.gather(node_id)?));
                        continue;
                    }
                    _ => {}
                }
            }
            let value = match bindings.get(edge_id) {
                // The Kernel writes the stores of `attention-by-row` in
                // place: it gets the sessions' own, never a copy read here.
                Some((resource_id, shape))
                    if node.operator.name() == "attention-by-row"
                        && input_index >= crate::operator::ATTENTION_BY_ROW_LEADING_INPUTS =>
                {
                    NodeValue::Resident {
                        id: resource_id.clone(),
                        shape: shape.clone(),
                    }
                }
                Some((resource_id, shape)) => {
                    let value = dispatch_ctx
                        .provider
                        .read_tensor_value(resource_id)
                        .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                            reason: format!(
                                "no materialized data for graph edge '{edge_id}' (resource '{resource_id}')"
                            ),
                        })?;
                    match value {
                        // Same Provider already holds this edge device-
                        // (or otherwise Provider-)resident: reuse it in
                        // place instead of downloading and immediately
                        // re-uploading a copy under a fresh id.
                        TensorValue::Opaque if passthrough_eligible => NodeValue::Resident {
                            id: resource_id.clone(),
                            shape: shape.clone(),
                        },
                        other => {
                            NodeValue::Host(other.into_host(resource_id).map_err(|error| {
                                InferenceApiError::GraphPlanningFailed {
                                    reason: format!(
                                        "graph edge '{edge_id}' (resource '{resource_id}'): {error}"
                                    ),
                                }
                            })?)
                        }
                    }
                }
                None => {
                    let edge = graph.edges.get(edge_id).ok_or_else(|| {
                        InferenceApiError::GraphPlanningFailed {
                            reason: format!("first-native graph is missing edge '{edge_id}'"),
                        }
                    })?;
                    resolve_first_native_weight_edge(
                        executor,
                        weight_bindings,
                        edge_id.as_str(),
                        &edge.descriptor,
                    )?
                }
            };
            inputs.push(value);
        }
        if let Some((_, row)) = materialized.single_row()
            && last_row_heads.contains(node_id)
        {
            last_row_only(&*dispatch_ctx.provider, &mut inputs[0], row)?;
        }
        // Host-visible inputs lose their source resource IDs when converted
        // to NodeValue::Host. Check the original graph bindings before
        // admitting these pure operators' outputs, so an edge-derived ID
        // cannot overwrite a live graph input, intermediate or model weight.
        if matches!(
            node.operator.name(),
            "mamba2-mixer"
                | "gated-delta-mixer"
                | "gated-residual"
                | "gated-residual-final"
                | "gated-residual-inject"
                | "repeat-features"
                | "qsa-select"
                | "ngram-embedding"
                | "ngram-ple"
                | "mamba3-mimo"
                | "mamba3-mixer"
                | "token-shift"
                | "differential-attention"
                | "projected-differential-attention"
                | "windowed-projected-differential-attention"
                | "affine-layernorm"
                | "gelu-exact"
                | "slice-last"
                | "position-range"
                | "flatten-heads"
                | "l2-normalize"
                | "remainder-scalar"
                | "add-scalar"
        ) {
            for edge_id in &node.outputs {
                let output_id = dispatch_ctx.edge_resource(edge_id.as_str());
                if bindings.values().any(|(id, _)| id == &output_id)
                    || weight_bindings.values().any(|id| id == &output_id)
                {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph node '{node_id}' output aliases a live tensor resource"
                        ),
                    });
                }
            }
        }
        dispatch_ctx
            .runtime
            .phase_ledger_mut()
            .record(inputs_clock, StepPhase::NodeInputResolve);
        let dispatch_clock = dispatch_ctx.runtime.phase_ledger().clock();
        let (dispatch_result, output_values) = dispatch_first_native_graph_node(
            &mut dispatch_ctx,
            profile,
            node,
            inputs,
            absolute_position_override,
            kv_cache_id,
        )?;
        dispatch_ctx.runtime.phase_ledger_mut().record_operator(
            dispatch_clock,
            StepPhase::NodeDispatch,
            node.operator.name(),
        );
        let bind_clock = dispatch_ctx.runtime.phase_ledger().clock();
        if node.outputs.is_empty() {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!("graph node '{node_id}' has no output edge"),
            });
        }
        if output_values.len() != node.outputs.len() {
            return Err(InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "graph node '{node_id}' dispatch produced {} output value(s) for {} declared output edge(s)",
                    output_values.len(),
                    node.outputs.len()
                ),
            });
        }
        for (output_edge_id, mut output_tensor) in node.outputs.iter().zip(output_values) {
            let output_edge = graph.edges.get(output_edge_id).ok_or_else(|| {
                InferenceApiError::GraphPlanningFailed {
                    reason: format!("first-native graph is missing edge '{output_edge_id}'"),
                }
            })?;
            let output_resource_id = dispatch_ctx.edge_resource(output_edge_id.as_str());
            // Whether the Kernel already wrote directly into `output_resource_id`
            // (Decision 3's pre-admission, `dispatch_first_native_graph_node`) or this
            // loop must still explicitly (re-)write it: KV-history
            // concatenation below produces genuinely new, host-computed data,
            // and "rope" nodes have no Kernel-level output identity to begin
            // with (always `NodeValue::Host`, never `Resident` under this id).
            // The resource the edge resolves to for later nodes: its own
            // identity, or the pending KV resource a KV append wrote.
            let mut bound_resource_id = output_resource_id.clone();
            let mut needs_explicit_edge_write = !matches!(
                &output_tensor,
                NodeValue::Resident { id, .. } if *id == output_resource_id
            );
            if let Some(kv_meta) = &output_edge.kv_cache {
                let (layer, role) = parse_kv_cache_id(&kv_meta.cache_id)?;
                if layer >= layer_count {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: format!(
                            "graph KV cache id '{}' has an out-of-range layer",
                            kv_meta.cache_id
                        ),
                    });
                }
                let role_str = match role {
                    KvRole::K => "k",
                    KvRole::V => "v",
                };
                let pending = format!("kv.{kv_cache_id}.layer{layer}.{role_str}.pending");
                let pending_resource = TensorResourceId::new(match private_kv_namespace {
                    Some(namespace) => format!("{namespace}.{pending}"),
                    None => pending,
                });
                // In-place history (`append-kv-history-in-place`): a decode
                // step continues the stores its history lives in; a prefill
                // starts new stores when this execution keeps KV in place.
                // A prefill's stores are named after the request's KV cache,
                // or after the pooled store set it was given
                // (`replay-bucketed-prefill`); a decode step continues the
                // stores its history names.
                let in_place = match kv_history.and_then(|history| history.get(&layer)) {
                    Some(FirstNativeLayerKvState {
                        rows: Some(rows),
                        k,
                        v,
                        ..
                    }) => Some((
                        kv_stores.ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                            reason: format!(
                                "layer {layer} keeps its KV history in place, but this \
                                     execution cannot continue it"
                            ),
                        })?,
                        *rows,
                        match role {
                            KvRole::K => k.clone(),
                            KvRole::V => v.clone(),
                        },
                    )),
                    Some(_) => None,
                    None => kv_stores.map(|spec| {
                        let store = match spec.pool_set {
                            Some(set) => pooled_kv_store_id(set, layer, role_str),
                            None => TensorResourceId::new(format!(
                                "kv.{kv_cache_id}.layer{layer}.{role_str}.store"
                            )),
                        };
                        (spec, 0, store)
                    }),
                };
                if let Some((spec, row_offset, store)) = in_place {
                    let capacity = spec.capacity;
                    let (rows, width) = output_tensor.rows_cols()?;
                    let valid_rows = row_offset
                        .checked_add(rows)
                        .filter(|valid| *valid <= capacity)
                        .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                            reason: format!(
                                "layer {layer}: {rows} new KV rows at {row_offset} exceed the \
                                 store's capacity of {capacity}"
                            ),
                        })?;
                    let store_descriptor = f32_tensor_descriptor_from_shape(&[capacity, width]);
                    let append_clock = dispatch_ctx.runtime.phase_ledger().clock();
                    // A pooled store already admitted keeps its storage: no
                    // row is read before this request writes it.
                    // ...and only while its admission is live: an
                    // admission released behind the pool's back is redone.
                    let pooled_store_held = spec.pool_set.is_some()
                        && dispatch_ctx
                            .runtime
                            .memory()
                            .tensor_residency(&store)
                            .and_then(|residency| residency.allocation)
                            .is_some_and(|allocation| {
                                dispatch_ctx.runtime.memory().is_live_allocation(allocation)
                            });
                    if row_offset == 0 && !pooled_store_held {
                        // A new store, admitted once for the whole request
                        // (for a pooled one, for as long as the pool keeps it).
                        let owner = match spec.pool_set {
                            Some(_) => MemoryAllocationOwner::Session(KV_STORE_POOL_OWNER.into()),
                            None => MemoryAllocationOwner::Session(kv_cache_id.to_string()),
                        };
                        let placement = resolved_output_placement(
                            dispatch_ctx.runtime,
                            dispatch_ctx.prepared_plan.as_deref(),
                            node_id,
                        );
                        // A store in a TurboQuant precision is admitted at
                        // the stored size its Provider reports for it, and
                        // created by the Provider in that precision
                        // (`turboquant-kv-history`, `quantize-kv-history` 1.2).
                        let precision = spec.precisions.for_role(role);
                        let head_dimension = profile
                            .kv_head_dimensions
                            .get(layer)
                            .copied()
                            .flatten()
                            .map(|(key, value)| match role {
                                KvRole::K => key,
                                KvRole::V => value,
                            });
                        // Its first rows kept exact
                        // (`keep-turboquant-kv-head-exact`).
                        let exact_rows = spec.precisions.exact_rows;
                        let compact = match head_dimension {
                            Some(head) if precision != KvStorePrecision::F32 => Some((
                                head,
                                dispatch_ctx.provider.kv_store_stored_bytes(
                                    precision, capacity, width, head, exact_rows,
                                ),
                            )),
                            _ => None,
                        };
                        let created = (|| {
                            let zeroed = if let Some((head, stored_bytes)) = compact {
                                let stored_bytes = stored_bytes.ok_or_else(|| {
                                    InferenceApiError::KvCacheUnavailable {
                                        reason: format!(
                                            "layer {layer}: a {} store of {width}-wide rows cannot \
                                         hold {head}-wide heads",
                                            precision.as_str()
                                        ),
                                    }
                                })?;
                                dispatch_ctx
                                    .runtime
                                    .memory_mut()
                                    .admit_kernel_output_bytes(
                                        store.clone(),
                                        stored_bytes,
                                        placement,
                                        owner,
                                        ResourceAffinity::new(FallbackClass::Transparent),
                                    )
                                    .map_err(|error| InferenceApiError::MemoryAdmissionFailed {
                                        reason: format!(
                                            "cannot admit the {} KV store {store}: {error:?}",
                                            precision.as_str()
                                        ),
                                    })?;
                                let created = dispatch_ctx
                                    .provider
                                    .write_zeroed_kv_store_with_exact_head(
                                        &store,
                                        &[capacity, width],
                                        precision,
                                        head,
                                        exact_rows,
                                    )
                                    .map_err(|error| {
                                        provider_write_failed(&error, error.to_string())
                                    })?;
                                if !created {
                                    return Err(InferenceApiError::KvCacheUnavailable {
                                        reason: format!(
                                            "layer {layer}: the Provider advertises TurboQuant KV \
                                         stores but declined a {} store",
                                            precision.as_str()
                                        ),
                                    });
                                }
                                true
                            } else {
                                let target: OutputTarget = (store.clone(), placement, owner);
                                let (store_id, _) = resolve_output_target(
                                    &mut dispatch_ctx,
                                    &format!("{node_id}.kv-store"),
                                    store_descriptor.clone(),
                                    Some(target),
                                )?;
                                // Zeroed where the store lives when the Provider
                                // can, instead of building and uploading host
                                // zeros: at prefill, one store per layer and role.
                                dispatch_ctx
                                    .provider
                                    .write_zeroed_tensor(&store_id, &[capacity, width])
                                    .map_err(|error| {
                                        provider_write_failed(&error, error.to_string())
                                    })?
                            };
                            let store_id = store.clone();
                            if !zeroed {
                                let zeros = HostTensor::new(
                                    [capacity, width],
                                    vec![0.0; (capacity * width) as usize],
                                )
                                .map_err(runtime_generation_failed)?;
                                dispatch_ctx
                                    .provider
                                    .write_tensor_value(store_id, TensorValue::Host(zeros))
                                    .map_err(|error| {
                                        provider_write_failed(&error, error.to_string())
                                    })?;
                            }
                            Ok(())
                        })();
                        if let Err(error) = created {
                            // Its admission would tell the next request of a
                            // pooled set that the store is there.
                            rollback_pre_admitted_output(
                                dispatch_ctx.provider.as_ref(),
                                dispatch_ctx.runtime.memory_mut(),
                                &store,
                            );
                            return Err(error);
                        }
                        // A store of the request's own goes with a pass that
                        // fails: no later step knows of it.
                        if spec.pool_set.is_none()
                            && let Some(written) = written_resources.as_mut()
                        {
                            written.push(store.clone());
                        }
                    }
                    let mut attributes = BTreeMap::new();
                    attributes.insert(
                        "row_offset".into(),
                        OperatorAttributeValue::Integer(row_offset as i64),
                    );
                    dispatch_runtime_internal_operator(
                        &mut dispatch_ctx,
                        &format!("{node_id}.kv-write"),
                        node_id,
                        dispatch_operator_id("kv-write", OperatorFamily::Tensor),
                        [
                            (
                                "store",
                                NodeValue::Resident {
                                    id: store.clone(),
                                    shape: vec![capacity, width],
                                },
                            ),
                            ("rows", output_tensor),
                        ],
                        (store.clone(), store_descriptor),
                        attributes,
                    )?;
                    dispatch_ctx
                        .runtime
                        .phase_ledger_mut()
                        .record(append_clock, StepPhase::KvAppend);
                    output_tensor = NodeValue::Resident {
                        id: store.clone(),
                        shape: vec![capacity, width],
                    };
                    needs_explicit_edge_write = false;
                    bound_resource_id = store.clone();
                    dispatch_ctx
                        .bounded_kv_edges
                        .insert(output_edge_id.clone(), valid_rows);
                    dispatch_ctx.node_events.push(
                        PerNodeCausalEvent::new(
                            InferenceApiObservationKind::KvUpdatePrepared,
                            node_id.clone(),
                        )
                        .with_resource(store.clone()),
                    );
                    match role {
                        KvRole::K => layer_k[layer] = Some(store),
                        KvRole::V => layer_v[layer] = Some(store),
                    }
                    if layer_rows[layer].is_some_and(|rows| rows != valid_rows) {
                        return Err(InferenceApiError::KvCacheUnavailable {
                            reason: format!(
                                "layer {layer}: K and V in-place stores disagree on their rows"
                            ),
                        });
                    }
                    layer_rows[layer] = Some(valid_rows);
                } else {
                    if kv_meta.behavior == GraphKvCacheBehavior::Append {
                        let history =
                            kv_history.ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                                reason: "decode graph execution requires historical KV state"
                                    .into(),
                            })?;
                        let historical = history.get(&layer).ok_or_else(|| {
                            InferenceApiError::KvCacheUnavailable {
                                reason: format!(
                                    "decode requires historical KV state for layer {layer}"
                                ),
                            }
                        })?;
                        let historical_resource = match role {
                            KvRole::K => &historical.k,
                            KvRole::V => &historical.v,
                        };
                        // Historical KV data stays wherever the registered
                        // Provider already holds it (task 7.2/7.3): a device-
                        // resident Provider (CUDA) is never asked to produce
                        // host-visible bytes for it -- `resident_shape` reads
                        // only structural metadata, and the "concat" Operator
                        // dispatch below runs through the exact same generic
                        // Kernel Registry path every other graph node uses,
                        // targeting this edge's own stable identity directly
                        // (`implement-device-resident-multi-step-cuda-decode`,
                        // replacing this block's former `read_tensor_value(..)
                        // .into_host(..)` + Rust-computed `concat_rows`).
                        let historical_shape = dispatch_ctx
                            .provider
                            .resident_shape(historical_resource)
                            .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                                reason: format!(
                                    "no materialized historical KV data for layer {layer}"
                                ),
                            })?;
                        let historical_value = NodeValue::Resident {
                            id: historical_resource.clone(),
                            shape: historical_shape,
                        };
                        // The concatenated history is this step's pending KV
                        // write: the concat writes it straight under the
                        // pending identity, and the edge is bound to that
                        // resource, instead of writing the edge and copying it
                        // to the pending identity afterwards.
                        let concat_output_target: OutputTarget = (
                            pending_resource.clone(),
                            resolved_output_placement(
                                dispatch_ctx.runtime,
                                dispatch_ctx.prepared_plan.as_deref(),
                                node_id,
                            ),
                            MemoryAllocationOwner::Session(kv_cache_id.to_string()),
                        );
                        let append_clock = dispatch_ctx.runtime.phase_ledger().clock();
                        let concatenated = dispatch_qwen_concat(
                            &mut dispatch_ctx,
                            &format!("{node_id}.kv-append"),
                            node_id,
                            historical_value,
                            output_tensor.clone(),
                            Some(concat_output_target),
                        )?;
                        dispatch_ctx
                            .runtime
                            .phase_ledger_mut()
                            .record(append_clock, StepPhase::KvAppend);
                        // The concat dispatch pre-admitted its output directly
                        // under `output_resource_id` (mirroring Decision 3's
                        // existing optimization for every other node kind), so
                        // the edge is already correctly written -- no explicit
                        // (re-)write, and critically no `into_host` round trip,
                        // needed below.
                        output_tensor = concatenated;
                        needs_explicit_edge_write = false;
                        bound_resource_id = pending_resource.clone();
                    }
                    // Written under a *pending* resource id (task 7.4 prepare):
                    // this generation step's KV update becomes Runtime-owned only
                    // once `commit_generation_step` promotes it after sampling and
                    // token commit succeed; a failure or cancellation before then
                    // simply leaves this pending write unpromoted. When
                    // `output_tensor` is already `Resident` (decode's KV-append
                    // case always is, after the concat dispatch above; prefill's
                    // "Output" case is whenever the producing Kernel itself wrote
                    // directly into `output_resource_id`), this is a real
                    // Provider-side copy (`copy_tensor_admitted`) to the pending
                    // resource's own, separate, stable identity -- never a host
                    // round trip (`implement-device-resident-multi-step-cuda-
                    // decode`). Only a genuinely `Host`-typed value (e.g. "rope",
                    // which has no Kernel-level output identity to begin with)
                    // still needs an explicit host-typed admitted write here.
                    let pending_clock = dispatch_ctx.runtime.phase_ledger().clock();
                    let pending_write_result: Result<(), TensorValueAdmissionError> =
                        match &output_tensor {
                            // Already written under the pending identity (the
                            // KV append above).
                            NodeValue::Resident { id, .. } if *id == pending_resource => Ok(()),
                            NodeValue::Resident { id, .. } => {
                                let owner = MemoryAllocationOwner::Session(kv_cache_id.to_string());
                                super::decode_program::note_copy(id, &pending_resource, &owner);
                                dispatch_ctx
                                    .provider
                                    .copy_tensor_admitted(
                                        dispatch_ctx.runtime.memory_mut(),
                                        id,
                                        pending_resource.clone(),
                                        MemoryAllocationClass::Tensor,
                                        owner,
                                    )
                                    .map(|_allocation_id| ())
                            }
                            NodeValue::Host(_) => {
                                super::decode_program::note_unsupported(format!(
                                    "'{pending_resource}' is written from the host"
                                ));
                                let pending_tensor =
                                    output_tensor.clone().into_host(&dispatch_ctx.provider)?;
                                dispatch_ctx.provider.write_tensor_value_admitted(
                                    dispatch_ctx.runtime.memory_mut(),
                                    pending_resource.clone(),
                                    TensorValue::Host(pending_tensor),
                                    MemoryAllocationClass::Tensor,
                                    MemoryAllocationOwner::Session(kv_cache_id.to_string()),
                                )
                            }
                        };
                    // Correctif 1: admitted (via `write_tensor_admitted`/
                    // `copy_tensor_admitted`), not a bare `write_tensor` -- this
                    // id is stable across every decode step for this layer/role,
                    // so admission replaces (and releases) whatever allocation
                    // the previous step's pending write held for it, the same
                    // reasoning as the graph-edge writes above.
                    // `discard_pending_kv_state` releases this through
                    // `release_admitted_tensor` when a step is cancelled or fails
                    // before commit.
                    pending_write_result.map_err(|error| match error {
                        TensorValueAdmissionError::Memory(error) => {
                            InferenceApiError::MemoryAdmissionFailed {
                                reason: format!(
                                    "failed to account pending KV resource '{pending_resource}': {error}"
                                ),
                            }
                        }
                        TensorValueAdmissionError::Provider(error) => {
                            let reason = format!(
                                    "failed to write pending KV resource '{pending_resource}': {error}"
                                );
                                provider_write_failed(&error, reason)
                        }
                    })?;
                    dispatch_ctx
                        .runtime
                        .phase_ledger_mut()
                        .record(pending_clock, StepPhase::KvPendingWrite);
                    dispatch_ctx.node_events.push(
                        PerNodeCausalEvent::new(
                            InferenceApiObservationKind::KvUpdatePrepared,
                            node_id.clone(),
                        )
                        .with_resource(pending_resource.clone()),
                    );
                    match role {
                        KvRole::K => layer_k[layer] = Some(pending_resource),
                        KvRole::V => layer_v[layer] = Some(pending_resource),
                    }
                }
            }
            // `output_resource_id` (computed above, before the KV block) is
            // this edge's own stable identity. When `needs_explicit_edge_write`
            // is false, the Kernel already wrote directly into it via
            // pre-admission (`dispatch_first_native_graph_node`'s `output_target`) --
            // this loop only needs to record the binding, not re-download and
            // re-upload a copy (`unify-provider-output-admission-and-
            // residency`'s Decision 3: this is what actually eliminates the
            // output-side round-trip `enable-device-resident-kernel-chaining`
            // deferred). When true (KV-history concatenation produced new data,
            // or the node -- "rope" -- has no Kernel-level output identity),
            // the value is explicitly (re-)written exactly as before.
            let output_shape = output_tensor.shape().to_vec();
            if needs_explicit_edge_write {
                super::decode_program::note_unsupported(format!(
                    "'{output_resource_id}' is written from the host"
                ));
                let edge_clock = dispatch_ctx.runtime.phase_ledger().clock();
                let output_tensor = output_tensor.into_host(&dispatch_ctx.provider)?;
                dispatch_ctx
                .provider
                .write_tensor_value_admitted(
                    dispatch_ctx.runtime.memory_mut(),
                    output_resource_id.clone(),
                    TensorValue::Host(output_tensor),
                    MemoryAllocationClass::Tensor,
                    MemoryAllocationOwner::Session(kv_cache_id.to_string()),
                )
                .map_err(|error| match error {
                    TensorValueAdmissionError::Memory(error) => {
                        InferenceApiError::MemoryAdmissionFailed {
                            reason: format!(
                                "failed to account graph edge resource '{output_resource_id}': {error}"
                            ),
                        }
                    }
                    TensorValueAdmissionError::Provider(error) => {
                        let reason = format!(
                                "failed to write graph edge resource '{output_resource_id}': {error}"
                            );
                            provider_write_failed(&error, reason)
                    }
                })?;
                if let Some(written) = written_resources.as_mut() {
                    written.push(output_resource_id.clone());
                }
                dispatch_ctx.runtime.phase_ledger_mut().record_operator(
                    edge_clock,
                    StepPhase::EdgeWrite,
                    node.operator.name(),
                );
            }
            bindings.insert(output_edge_id.clone(), (bound_resource_id, output_shape));
        }
        dispatch_ctx
            .runtime
            .phase_ledger_mut()
            .record(bind_clock, StepPhase::NodeOutputBind);
        if release_intermediates {
            for edge_id in &node.inputs {
                if last_reader.get(edge_id) != Some(&node_index)
                    || kept_edges.contains(&edge_id.as_str())
                    || graph.edges.get(edge_id).is_none_or(|edge| {
                        edge.kv_cache.is_some() || edge.recurrent_state.is_some()
                    })
                {
                    continue;
                }
                // Only a node output's own resource: never a graph input,
                // a weight or a KV store an edge resolves to.
                let own = dispatch_ctx.edge_resource(edge_id.as_str());
                if bindings.get(edge_id).is_some_and(|(id, _)| *id == own) {
                    bindings.remove(edge_id);
                    let _ = dispatch_ctx
                        .provider
                        .release_admitted_tensor(dispatch_ctx.runtime.memory_mut(), &own);
                }
            }
        }
        last_dispatch = Some(dispatch_result);
        // An isolated observation needs only the requested intermediate, not
        // later nodes such as the full-vocabulary generation head. It does
        // not commit KV or recurrent state, so it can stop as soon as the
        // requested producer has finished all its outputs.
        if private_kv_namespace.is_some()
            && let MaterializedEdges::Only([target]) = materialized
            && node.outputs.iter().any(|edge| edge.as_str() == *target)
        {
            break;
        }
    }

    // `0..layer_count` (the *full architecture's* layer count, `fixture`'s
    // only use in this function), not merely "however many layers this
    // particular graph touched" -- true for every graph before segment
    // graphs existed, since a full graph always has nodes for every layer.
    // A prefill-*segment* graph (`add-real-multi-device-model-instance-
    // placement`) only touches its own `[start_layer, end_layer)` range, so
    // layers outside it never populate `layer_k`/`layer_v` at all; skipping
    // those (rather than hard-failing on them) generalizes this loop to
    // segment graphs with zero behavior change for a full graph, which
    // still populates every index here exactly as before. Keyed by real
    // layer number (`LayerKvMap`), not Vec position, so a segment's
    // necessarily sparse result stays correctly addressable by whichever
    // real layer a later decode step actually asks for.
    let mut updated_layer_kv = LayerKvMap::new();
    let kv_layers_to_collect = if private_kv_namespace.is_some() {
        0
    } else {
        layer_count
    };
    for layer in 0..kv_layers_to_collect {
        let touched = layer_k[layer].is_some() || layer_v[layer].is_some();
        if !touched {
            continue;
        }
        let k = layer_k[layer]
            .take()
            .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                reason: format!("first-native graph produced no K state for layer {layer}"),
            })?;
        // A latent history's rows hold the values too: its layer writes K
        // only (`cache-latent-attention-history`); so does an index store,
        // which keeps keys alone.
        let v = match layer_v[layer].take() {
            Some(v) => v,
            None if profile.has_latent_attention || layer >= decoder_layer_count => k.clone(),
            None => {
                return Err(InferenceApiError::KvCacheUnavailable {
                    reason: format!("first-native graph produced no V state for layer {layer}"),
                });
            }
        };
        updated_layer_kv.insert(
            layer,
            FirstNativeLayerKvState {
                k,
                v,
                rows: layer_rows[layer],
                history_schema: history_schemas
                    .get(&layer)
                    .map(|history| history.schema.clone()),
                history_owner: history_schemas
                    .contains_key(&layer)
                    .then(|| kv_cache_id.clone()),
                history_position: history_schemas
                    .get(&layer)
                    .and_then(|history| history.next_position),
            },
        );
    }
    let dispatch_result = last_dispatch.ok_or_else(|| InferenceApiError::GenerationFailed {
        reason: "first-native graph executed no nodes".into(),
    })?;
    let recurrent_outputs: BTreeMap<_, _> = recurrent
        .iter()
        .filter_map(|binding| {
            bindings
                .get_key_value(&binding.output_edge)
                .map(|(edge, value)| (edge.clone(), value.clone()))
        })
        .collect();
    let materialize_clock = dispatch_ctx.runtime.phase_ledger().clock();
    if let MaterializedEdges::Only(edges)
    | MaterializedEdges::LastRow(edges)
    | MaterializedEdges::Row(edges, _) = materialized
    {
        bindings.retain(|edge_id, _| edges.contains(&edge_id.as_str()));
    }
    let materialized_bindings = if let Some((_, row)) = materialized.single_row() {
        materialize_last_rows(&*dispatch_ctx.provider, &bindings, row)?
    } else {
        materialize_first_native_graph_bindings(&*dispatch_ctx.provider, &bindings)?
    };
    dispatch_ctx
        .runtime
        .phase_ledger_mut()
        .record(materialize_clock, StepPhase::OutputMaterialize);
    // Each recurrent output becomes the cache's pending state, kept under
    // its own resource: the edge's is overwritten by the next step. Last:
    // it releases the pending value this step read.
    if private_kv_namespace.is_none() {
        super::recurrent_state::stage_recurrent_outputs(
            dispatch_ctx.runtime,
            executor,
            kv_cache_id,
            &recurrent,
            &recurrent_outputs,
        )?;
    }
    Ok((dispatch_result, materialized_bindings, updated_layer_kv))
}

/// Reports why a decode step was not captured or not replayed, when
/// `MAGNETAR_STEP_CAPTURE_TRACE=1`: either silently falls back to running
/// the step per node, so a Provider's capture support is otherwise only
/// visible in step times.
/// Measurement branch: how the pass in progress ran. 0 per node, 1 replayed, 2 captured.
pub(super) static PASS_STAGE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

thread_local! {
    static SPANS: std::cell::RefCell<Vec<u128>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Measurement branch: runs `work` and prints how long it took, what it holds of
/// other spans left out.
pub fn span<T>(name: &str, work: impl FnOnce() -> T) -> T {
    SPANS.with_borrow_mut(|spans| spans.push(0));
    let started = std::time::Instant::now();
    let done = work();
    let took = started.elapsed().as_nanos();
    let inside = SPANS.with_borrow_mut(|spans| {
        let inside = spans.pop().unwrap_or(0);
        if let Some(outer) = spans.last_mut() {
            *outer += took;
        }
        inside
    });
    eprintln!("[span] {name} {}", took.saturating_sub(inside) / 1000);
    done
}

/// Measurement branch: runs `pass` and prints how it ran and for how long.
pub(super) fn timed_pass<T>(kind: &str, rows: usize, pass: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    PASS_STAGE.store(0, Relaxed);
    let started = std::time::Instant::now();
    let done = span("pass", pass);
    let stage = ["node", "replay", "capture"][PASS_STAGE.load(Relaxed) as usize];
    eprintln!(
        "[pass] {kind} {rows} {stage} {}",
        started.elapsed().as_micros()
    );
    done
}

pub(super) fn trace_step_capture(what: &str, reason: impl std::fmt::Display) {
    if std::env::var("MAGNETAR_STEP_CAPTURE_TRACE").as_deref() == Ok("1") {
        eprintln!("[step capture] {what}: {reason}");
    }
}

/// Replays a request's captured decode step at `absolute_position`
/// (`capture-and-replay-cuda-graphs`). `None` when the capture can no longer
/// be replayed: the step must run per node. With `selecting`, the Provider
/// selects the step's token, or its candidates, on the Device when it can: the
/// output then holds no logits and the selection comes back instead.
pub(super) fn replay_decode_step(
    runtime: &mut Runtime,
    recorded: &RecordedDecodeStep,
    inputs: Vec<HostTensor>,
    absolute_position: u64,
    selecting: Option<&DeviceSelectionPlan<'_>>,
) -> Result<Option<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>)>, InferenceApiError> {
    let Some(offset) = absolute_position.checked_sub(recorded.position) else {
        return Ok(None);
    };
    replay_recorded_step(runtime, recorded, inputs, offset, true, selecting)
}

/// Replays a recorded step with `offset`: a decode step's position
/// advance, whose KV rows advance with it (`advance_kv_rows`), or a
/// bucketed prefill's padding rows, which its KV rows ignore.
pub(super) fn replay_recorded_step(
    runtime: &mut Runtime,
    recorded: &RecordedDecodeStep,
    inputs: Vec<HostTensor>,
    offset: u64,
    advance_kv_rows: bool,
    selecting: Option<&DeviceSelectionPlan<'_>>,
) -> Result<Option<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>)>, InferenceApiError> {
    let last_row = (recorded.logits.1.first()).map_or(0, |rows| rows.saturating_sub(1));
    let plans = selecting.map(|plan| (last_row, plan));
    let to = ReplayTo::Offset {
        offset,
        advance_kv_rows,
    };
    let replayed = replay_recorded_rows(runtime, recorded, inputs, to, plans.as_slice())?;
    Ok(replayed.map(|(output, mut selected)| (output, selected.pop())))
}

/// Where a replay of a recorded step reads and writes.
pub(super) enum ReplayTo<'a> {
    /// The captured stores, every advancing attribute increased by `offset`
    /// and the KV rows with it, unless they ignore it (`advance_kv_rows`).
    Offset { offset: u64, advance_kv_rows: bool },
    /// For each captured store, the one in its place, each row at the position
    /// its input gives (`replay-passes-over-any-stores`).
    Stores(&'a [(TensorResourceId, TensorResourceId)]),
    /// The Device was given this replay before: its results are left to read.
    Begun,
}

/// [`replay_recorded_step`] for a pass whose rows each have a token to select:
/// `selecting` names a row of the logits and its plan. Gives the selections of
/// the first of them, up to the first that the Provider does not settle. The
/// output holds no logits when it settles them all.
pub(super) fn replay_recorded_rows(
    runtime: &mut Runtime,
    recorded: &RecordedDecodeStep,
    inputs: Vec<HostTensor>,
    to: ReplayTo<'_>,
    selecting: &[(u64, &DeviceSelectionPlan<'_>)],
) -> Result<Option<(FirstNativeGraphExecutionOutput, Vec<DeviceSelection>)>, InferenceApiError> {
    let mut layer_kv = recorded.layer_kv.clone();
    if let ReplayTo::Offset {
        offset,
        advance_kv_rows: true,
    } = to
    {
        for layer in layer_kv.values_mut() {
            let Some(rows) = layer.rows.and_then(|rows| rows.checked_add(offset)) else {
                return Ok(None);
            };
            layer.rows = Some(rows);
        }
    }
    let executor = recorded.executor.clone();
    let inputs = recorded.inputs.iter().cloned().zip(inputs).collect();
    let replay_clock = runtime.phase_ledger().clock();
    let replayed = match to {
        ReplayTo::Offset { offset, .. } => executor.replay_step(&recorded.capture, offset, inputs),
        ReplayTo::Stores(stores) => executor.replay_step_on(&recorded.capture, inputs, stores),
        ReplayTo::Begun => Ok(()),
    };
    runtime
        .phase_ledger_mut()
        .record(replay_clock, StepPhase::StepReplay);
    if let Err(error) = replayed {
        trace_step_capture("replay invalidated", format!("{error:?}"));
        return Ok(None);
    }
    PASS_STAGE.store(1, std::sync::atomic::Ordering::Relaxed);
    let materialize_clock = runtime.phase_ledger().clock();
    let selected: Vec<DeviceSelection> = span("ask", || {
        (selecting.iter())
            .map_while(|(row, plan)| plan.select(&*executor, &recorded.logits.0, *row))
            .collect()
    });
    let bindings = if !selecting.is_empty() && selected.len() == selecting.len() {
        BTreeMap::new()
    } else {
        materialize_first_native_graph_bindings(
            &*executor,
            &BTreeMap::from([(TensorEdgeId::new("logits"), recorded.logits.clone())]),
        )?
    };
    runtime
        .phase_ledger_mut()
        .record(materialize_clock, StepPhase::OutputMaterialize);
    Ok(Some((
        (
            recorded.dispatch.clone(),
            bindings,
            layer_kv,
            recorded.provider.clone(),
        ),
        selected,
    )))
}

/// The resource a node output edge is written under, unless it is a KV
/// edge.
pub(super) fn graph_edge_resource_id(edge: &str) -> TensorResourceId {
    TensorResourceId::new(format!("edge.{edge}"))
}

/// The one designated Device-to-Host materialization boundary for a first-
/// native graph dispatch: every remaining live edge (including
/// `"output.logits"`) crosses back into the caller-facing `HostTensor`
/// contract here, once, not per-node -- everywhere inside
/// [`execute_first_native_graph_nodes`]'s own per-node transport loop carries
/// `TensorValue` instead (that function's static guard,
/// `check_execute_qwen_graph_nodes_transport_has_no_host_tensor_typed_calls`,
/// enforces zero raw `HostTensor`-typed `ProviderExecutionApi` calls there
/// specifically -- this function is deliberately a separate one, outside
/// that guard's scan, precisely because this boundary's whole job is the
/// opposite of that loop's: to genuinely materialize, not to defer it).
///
/// Genuinely downloads through `read_tensor` (the `HostTensor`-typed
/// method), not `read_tensor_value(...).into_host(...)` --
/// `audit-complet-cuda-hot-path-2026-09-08` P1-1, found only once a real
/// CUDA Provider actually reached this boundary (`run_first_native_graph_
/// with_provider`'s new generalized entrypoint; every prior call site only
/// ever ran against Reference CPU, which never produces `TensorValue::
/// Opaque` in the first place). `read_tensor_value` is *never* required to
/// answer `Host` for a genuinely Device-resident Provider (`define-
/// provider-prepared-kernel-execution-contract`'s own documented contract:
/// CUDA's `read_tensor_value` always answers `Opaque`, by design), so
/// `.into_host()` on its result is structurally incapable of ever
/// downloading real Device-resident data -- every intermediate edge this
/// dispatch deliberately kept Resident (Decision 3's whole point) would
/// fail exactly this way at this final boundary, Reference CPU's own
/// always-`Host` behavior being the only reason this was never observed
/// before.
pub(super) fn materialize_first_native_graph_bindings(
    provider: &dyn ProviderExecutionApi,
    bindings: &BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
) -> Result<BTreeMap<TensorEdgeId, HostTensor>, InferenceApiError> {
    let mut materialized_bindings = BTreeMap::new();
    for (edge_id, (resource_id, _shape)) in bindings {
        let tensor = provider.read_tensor(resource_id).ok_or_else(|| {
            InferenceApiError::GraphPlanningFailed {
                reason: format!(
                    "no materialized data for graph edge '{edge_id}' (resource '{resource_id}')"
                ),
            }
        })?;
        materialized_bindings.insert(edge_id.clone(), tensor);
    }
    Ok(materialized_bindings)
}

#[cfg(test)]
mod add_scalar_tests;
#[cfg(test)]
mod differential_attention_tests;
#[cfg(test)]
mod encoder_ops_tests;
#[cfg(test)]
mod gated_delta_mixer_tests;
#[cfg(test)]
mod l2_normalize_tests;
#[cfg(test)]
mod mamba2_tests;
#[cfg(test)]
mod mamba3_mixer_tests;
#[cfg(test)]
mod mamba3_tests;
#[cfg(test)]
pub(super) mod modernbert_graph_tests;
#[cfg(test)]
mod projected_differential_attention_tests;
#[cfg(test)]
mod qwen4_exp_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod token_shift_tests;
