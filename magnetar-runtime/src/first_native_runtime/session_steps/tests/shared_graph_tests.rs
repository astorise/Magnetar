//! Unit tests: which extend graphs become a pass of several sessions, and
//! how.

use super::*;
use crate::FirstScopeErrorCode;
use crate::first_native_runtime::dispatch::AttentionGeometry;
use crate::first_native_runtime::graph_execution::KvRole;
use crate::first_native_runtime::shared_decode::*;
use crate::operator::{
    ATTENTION_BY_ROW_MAX_ROWS, OperatorAttributeValue, ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
    RopeBandedFrequencyScaling,
};

const ROWS: u64 = 3;

fn geometry(fixture: &E2eFixture) -> AttentionGeometry {
    AttentionGeometry::from(&fixture.config.architecture)
}

/// The real Component's extend graph of [`ROWS`] rows.
fn extend_graph() -> (ExecutionGraph, AttentionGeometry, usize) {
    let model = together_tests::deep_model();
    let graphs = model
        .verify_graphs(None, 4, ROWS)
        .expect("the Component builds an extend graph");
    let layers = model.fixture.config.architecture.layer_count as usize;
    (graphs.graph.clone(), geometry(&model.fixture), layers)
}

fn named<'a>(graph: &'a ExecutionGraph, name: &str) -> Vec<&'a ExecutionNode> {
    graph
        .nodes
        .values()
        .filter(|node| node.operator.name() == name)
        .collect()
}

#[test]
fn rope_and_attention_take_each_row_at_its_own_position() {
    let (graph, geometry, layers) = extend_graph();
    let shared = share_decode_graph(&graph, ROWS, geometry).expect("the graph is shared");
    assert!(named(&shared, "rope").is_empty());
    assert!(named(&shared, "attention").is_empty());
    assert_eq!(named(&shared, "rope-by-row").len(), 2 * layers);
    assert_eq!(named(&shared, "attention-by-row").len(), layers);
    assert_eq!(shared.nodes.len(), graph.nodes.len());
    assert!(shared.edges.values().all(|edge| edge.kv_cache.is_none()));
    let positions = TensorEdgeId::new(ROW_POSITIONS_INPUT);
    assert_eq!(shared.edges[&positions].consumers.len(), 3 * layers);
    assert_eq!(
        shared.edges[&positions].descriptor.shape.dimensions,
        vec![ROWS]
    );
    let mut stores = BTreeSet::new();
    for node in named(&shared, "attention-by-row") {
        assert_eq!(node.inputs[3], positions);
        assert_eq!(node.inputs.len(), 4 + 2 * ROWS as usize);
        for input in &node.inputs[4..] {
            assert_eq!(
                shared.edges[input].consumers,
                BTreeSet::from([node.id.clone()])
            );
            assert!(stores.insert(input.clone()), "'{input}' is read twice");
        }
    }
    for row in 0..ROWS as usize {
        for layer in 0..layers {
            assert!(stores.contains(&store_edge(row, layer, KvRole::K)));
            assert!(stores.contains(&store_edge(row, layer, KvRole::V)));
        }
    }
    let rope = named(&shared, "rope-by-row")[0];
    assert!(!rope.attributes.contains_key("position_offset"));
    assert!(rope.attributes.contains_key("base"));
}

#[test]
fn a_graph_with_anything_else_between_rows_is_not_shared() {
    let (graph, geometry, _) = extend_graph();
    let first = |graph: &ExecutionGraph, name: &str| named(graph, name)[0].id.clone();
    let refused = |graph: &ExecutionGraph, rows: u64, reason: &str| {
        let refusal = share_decode_graph(graph, rows, geometry).expect_err(reason);
        assert!(refusal.contains(reason), "{refusal}");
    };
    refused(&graph, 0, "0 rows");
    refused(&graph, ATTENTION_BY_ROW_MAX_ROWS as u64 + 1, "17 rows");

    // An operator that is not known to run row by row.
    let mut other = graph.clone();
    let rope = first(&other, "rope");
    other.nodes.get_mut(&rope).unwrap().operator =
        dispatch_operator_id("position-range", OperatorFamily::Tensor);
    refused(&other, ROWS, "'position-range' is not known");

    // An attention that does more than the by-row one.
    for (name, value) in [
        ("latent_kv_width", OperatorAttributeValue::Integer(8)),
        ("causal", OperatorAttributeValue::Boolean(false)),
    ] {
        let mut other = graph.clone();
        let attention = first(&other, "attention");
        let node = other.nodes.get_mut(&attention).unwrap();
        node.attributes.insert(name.into(), value);
        refused(&other, ROWS, name);
    }

    // A product of two activations mixes the rows.
    let mut other = graph.clone();
    let matmul = first(&other, "matmul");
    let node = other.nodes.get_mut(&matmul).unwrap();
    node.inputs[1] = node.inputs[0].clone();
    refused(&other, ROWS, "two activations");

    // An input the pass would not know how to fill.
    let mut other = graph.clone();
    let tokens = other.edges[&TensorEdgeId::new("input.token_ids")].clone();
    let extra = TensorEdgeId::new("input.other");
    let rope = first(&other, "rope");
    other.edges.insert(
        extra.clone(),
        TensorEdge {
            id: extra.clone(),
            ..tokens
        },
    );
    other.nodes.get_mut(&rope).unwrap().inputs[0] = extra;
    refused(&other, ROWS, "reads the input 'input.other'");

    // Two layers over one history.
    let mut other = graph.clone();
    let attentions: Vec<_> = named(&graph, "attention")
        .iter()
        .map(|node| (node.id.clone(), node.inputs.clone()))
        .collect();
    let node = other.nodes.get_mut(&attentions[1].0).unwrap();
    node.inputs[1..].clone_from_slice(&attentions[0].1[1..]);
    refused(&other, ROWS, "attended to twice");
}

/// Attributes only some Kernels honour never reach one that ignores them.
#[test]
fn a_provider_must_honour_what_the_graph_asks() {
    let model = together_tests::deep_model();
    let graphs = model.verify_graphs(None, 4, ROWS).expect("an extend graph");
    let shared = share_decode_graph(&graphs.graph, ROWS, geometry(&model.fixture)).unwrap();
    let runs = |graph: &ExecutionGraph| {
        provider_runs_shared_graph(&model.runtime, &model.provider_binding, graph)
    };
    assert!(runs(&shared));
    let mut scaled = shared.clone();
    for node in scaled.nodes.values_mut() {
        if node.operator.name() == "rope-by-row" {
            RopeBandedFrequencyScaling {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_context_length: 64,
            }
            .insert_attributes(&mut node.attributes);
        }
    }
    let rope = named(&scaled, "rope-by-row")[0];
    assert_eq!(
        crate::operator::required_kernel_features("rope-by-row", &rope.attributes, 2),
        vec![ROPE_BANDED_FREQUENCY_SCALING_FEATURE]
    );
    assert!(runs(&scaled), "the Reference CPU honours the scaling");
    let elsewhere = ProviderBinding::new("elsewhere");
    assert!(!provider_runs_shared_graph(
        &model.runtime,
        &elsewhere,
        &scaled
    ));
}

/// `attention-by-row` writes into its inputs. Only the Runtime may emit it,
/// over the stores it holds: in a Component's graph both operators are
/// refused.
#[test]
fn a_component_cannot_emit_the_operators_of_a_shared_pass() {
    let (graph, geometry, _) = extend_graph();
    let shared = share_decode_graph(&graph, ROWS, geometry).expect("the graph is shared");
    for name in ["rope-by-row", "attention-by-row"] {
        let mut emitted = graph.clone();
        let node = named(&shared, name)[0];
        emitted.nodes = BTreeMap::from([(node.id.clone(), node.clone())]);
        let refused = crate::validate_first_scope_graph(&emitted).expect_err(name);
        assert_eq!(refused.code, FirstScopeErrorCode::OperatorOutOfFirstScope);
        assert_eq!(refused.operator.as_ref(), Some(&node.operator));
    }
}
