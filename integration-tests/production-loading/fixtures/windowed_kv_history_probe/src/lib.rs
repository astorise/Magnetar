//! Synthetic Component for testing finite-window KV histories.

use magnetar_component_api::v1_17::{
    Guest, export, magnetar::model_component_graph::graph_builder::GraphPhase,
};

mod generation;

struct Component;

impl Guest for Component {
    fn build_prefill_graph(sequence_length: u64) -> String {
        generation::graph(GraphPhase::Prefill, sequence_length, 0)
    }

    fn build_decode_graph(cached_token_count: u64) -> String {
        generation::graph(GraphPhase::Decode, 1, cached_token_count)
    }

    fn build_prefill_graph_segment(sequence_length: u64, _: u32, _: u32) -> String {
        generation::graph(GraphPhase::Prefill, sequence_length, 0)
    }

    fn build_decode_graph_segment(cached_token_count: u64, _: u32, _: u32) -> String {
        generation::graph(GraphPhase::Decode, 1, cached_token_count)
    }
}

export!(Component);
