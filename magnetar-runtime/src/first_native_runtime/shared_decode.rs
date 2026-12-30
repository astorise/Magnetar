//! The graph of one decode step for several sessions
//! (`decode-sessions-in-one-pass`): a Component's extend graph of as many
//! rows, whose rows are no longer consecutive tokens of one sequence but the
//! next token of as many sessions.
//!
//! Only `rope` and `attention` relate a row to the others or to a position.
//! `rope` becomes `rope-by-row`, which reads each row's position, and
//! `attention` becomes `attention-by-row`, which writes each row of K and V
//! into its session's stores and attends to that session's rows alone. A graph
//! holding any operator not known to compute each row by itself is left out:
//! its sessions decode one after the other.
//!
//! Tested over a real Component's graph in `session_steps/tests`.

use super::dispatch::AttentionGeometry;
use super::graph_execution::{KvRole, parse_kv_cache_id};
use super::*;
use crate::operator::{ATTENTION_BY_ROW_LEADING_INPUTS, ATTENTION_BY_ROW_MAX_ROWS};

/// The graph input holding each row's position, which is also how many rows
/// its session holds.
pub(super) const ROW_POSITIONS_INPUT: &str = "input.row_positions";

/// The operators whose output row `i` reads row `i` of their activations and
/// nothing else but weights. The matrix products are here because their
/// matrices are weights, which [`share_decode_graph`] checks.
const ROW_BY_ROW: [&str; 16] = [
    "matmul",
    "matmul-bias",
    "matmul-residual",
    "gated-matmul",
    "silu-mul",
    "moe-experts",
    "embedding",
    "rmsnorm",
    "layernorm",
    "add",
    "mul",
    "residual-add",
    "silu",
    "gelu",
    "gelu-exact",
    "activation",
];

/// The graph input naming one store of one row.
pub(super) fn store_edge(row: usize, layer: usize, role: KvRole) -> TensorEdgeId {
    let role = match role {
        KvRole::K => "k",
        KvRole::V => "v",
    };
    TensorEdgeId::new(format!("input.kv.row{row}.layer{layer}.{role}"))
}

/// `graph`, a Component's extend graph of `rows` rows, for `rows` sessions, or
/// why it cannot serve them.
pub(super) fn share_decode_graph(
    graph: &ExecutionGraph,
    rows: u64,
    geometry: AttentionGeometry,
) -> Result<ExecutionGraph, String> {
    if rows == 0 || rows > ATTENTION_BY_ROW_MAX_ROWS as u64 {
        return Err(format!("{rows} rows in one pass"));
    }
    if super::recurrent_state::has_recurrent_state(graph) {
        return Err("the graph carries recurrent state".into());
    }
    if !kv_edges_feed_only_attention(graph) {
        return Err("a KV history is read by another operator than attention".into());
    }
    let token_ids = TensorEdgeId::new("input.token_ids");
    let positions = TensorEdgeId::new(ROW_POSITIONS_INPUT);
    let mut shared = graph.clone();
    let mut position_readers = BTreeSet::new();
    let mut attended_layers = BTreeSet::new();
    for (id, node) in &graph.nodes {
        for (index, input) in node.inputs.iter().enumerate() {
            let edge = graph
                .edges
                .get(input)
                .ok_or_else(|| format!("edge '{input}' is missing"))?;
            let weight = weight_tensor_name_from_edge(input.as_str()).is_some();
            if edge.producer.is_none() && !weight && *input != token_ids {
                return Err(format!("node '{id}' reads the input '{input}'"));
            }
            if index == 1 && node.operator.name().contains("matmul") && !weight {
                return Err(format!("node '{id}' multiplies two activations"));
            }
        }
        let rewritten = shared
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("node '{id}' is missing"))?;
        match node.operator.name() {
            "rope" => {
                rewritten.operator =
                    dispatch_operator_id("rope-by-row", OperatorFamily::PositionEncoding);
                rewritten.attributes.remove("position_mode");
                rewritten.attributes.remove("position_offset");
                rewritten.inputs.push(positions.clone());
                position_readers.insert(id.clone());
            }
            "attention" => {
                let layer = share_attention(graph, node, rewritten, rows, geometry)
                    .map_err(|reason| format!("attention '{id}': {reason}"))?;
                if !attended_layers.insert(layer) {
                    return Err(format!("layer {layer} is attended to twice"));
                }
                position_readers.insert(id.clone());
            }
            name if ROW_BY_ROW.contains(&name) => {}
            name => return Err(format!("'{name}' is not known to run row by row")),
        }
    }
    // Attention writes the history itself: its K and V are plain rows now.
    let mut width_of = BTreeMap::new();
    for (id, edge) in &graph.edges {
        let Some(metadata) = &edge.kv_cache else {
            continue;
        };
        let (layer, role) = parse_kv_cache_id(&metadata.cache_id)
            .map_err(|error| format!("edge '{id}': {error:?}"))?;
        if !attended_layers.contains(&layer) {
            return Err(format!("layer {layer} keeps a history nothing attends to"));
        }
        width_of.insert((layer, role == KvRole::V), edge.descriptor.clone());
        if let Some(edge) = shared.edges.get_mut(id) {
            edge.kv_cache = None;
        }
    }
    let mut row_positions = graph
        .edges
        .get(&token_ids)
        .ok_or("the graph has no token input")?
        .clone();
    row_positions.id = positions.clone();
    row_positions.logical_tensor_id = ROW_POSITIONS_INPUT.into();
    row_positions.consumers = position_readers;
    shared.edges.insert(positions, row_positions);
    for ((layer, is_value), descriptor) in width_of {
        let role = if is_value { KvRole::V } else { KvRole::K };
        for row in 0..rows as usize {
            let id = store_edge(row, layer, role);
            // The rows a store has room for are its session's own: the graph
            // states one, and the Kernel reads the store's shape.
            let mut store = TensorEdge::new(id.clone(), descriptor.clone());
            if let Some(first) = store.descriptor.shape.dimensions.first_mut() {
                *first = 1;
            }
            store.consumers = shared
                .nodes
                .values()
                .filter(|node| node.inputs.contains(&id))
                .map(|node| node.id.clone())
                .collect();
            shared.edges.insert(id, store);
        }
    }
    shared
        .validate(shared_initial_operator_catalog())
        .map_err(|error| format!("the shared graph is invalid: {error:?}"))?;
    Ok(shared)
}

/// Turns `rewritten`, a copy of the `attention` node `node`, into the
/// `attention-by-row` of `rows` sessions. Returns the layer it attends to.
fn share_attention(
    graph: &ExecutionGraph,
    node: &ExecutionNode,
    rewritten: &mut ExecutionNode,
    rows: u64,
    geometry: AttentionGeometry,
) -> Result<usize, String> {
    let [q, k, v] = node.inputs.as_slice() else {
        return Err(format!("{} inputs", node.inputs.len()));
    };
    let mut attributes = BTreeMap::from([
        (
            "head_count".to_string(),
            OperatorAttributeValue::Integer(geometry.heads as i64),
        ),
        (
            "kv_head_count".to_string(),
            OperatorAttributeValue::Integer(geometry.kv_heads as i64),
        ),
        (
            "head_dimension".to_string(),
            OperatorAttributeValue::Integer(geometry.head_dimension as i64),
        ),
    ]);
    for (name, value) in &node.attributes {
        match name.as_str() {
            "head_count" | "kv_head_count" | "head_dimension" | "window_size" | "scale" => {
                attributes.insert(name.clone(), value.clone());
            }
            // What the operator always does.
            "causal" if *value == OperatorAttributeValue::Boolean(true) => {}
            "attention_mask_kind" if *value == OperatorAttributeValue::String("causal".into()) => {}
            _ => return Err(format!("attribute '{name}' = {value:?}")),
        }
    }
    let layer_of = |edge: &TensorEdgeId, expected: KvRole| {
        let metadata = graph
            .edges
            .get(edge)
            .and_then(|edge| edge.kv_cache.as_ref())
            .ok_or_else(|| format!("'{edge}' carries no KV history"))?;
        match parse_kv_cache_id(&metadata.cache_id) {
            Ok((layer, role)) if role == expected => Ok(layer),
            _ => Err(format!("'{edge}' is not the {expected:?} history")),
        }
    };
    let layer = layer_of(k, KvRole::K)?;
    if layer_of(v, KvRole::V)? != layer {
        return Err("K and V are of two layers".into());
    }
    rewritten.operator = dispatch_operator_id("attention-by-row", OperatorFamily::Attention);
    rewritten.attributes = attributes;
    rewritten.inputs = [q, k, v].map(Clone::clone).to_vec();
    rewritten
        .inputs
        .push(TensorEdgeId::new(ROW_POSITIONS_INPUT));
    debug_assert_eq!(rewritten.inputs.len(), ATTENTION_BY_ROW_LEADING_INPUTS);
    for row in 0..rows as usize {
        rewritten.inputs.push(store_edge(row, layer, KvRole::K));
        rewritten.inputs.push(store_edge(row, layer, KvRole::V));
    }
    Ok(layer)
}

/// Whether every by-row Kernel of `provider` honours what the nodes of
/// `shared` ask of it: a node's attributes must not reach one that ignores
/// them.
pub(super) fn provider_runs_shared_graph(
    runtime: &Runtime,
    provider: &ProviderBinding,
    shared: &ExecutionGraph,
) -> bool {
    let needed: BTreeSet<(&str, &str)> = shared
        .nodes
        .values()
        .filter(|node| node.operator.name().ends_with("-by-row"))
        .flat_map(|node| {
            let name = node.operator.name();
            crate::operator::required_kernel_features(name, &node.attributes, node.inputs.len())
                .into_iter()
                .map(move |feature| (name, feature))
        })
        .collect();
    needed
        .into_iter()
        .all(|(name, feature)| provider_kernels_declare(runtime, provider, name, feature))
}
