//! Unit tests: which graph a prompt runs, and which graphs the cache keeps.

use super::*;

/// The buckets of a loaded model and its chunk, as `load` sets them.
fn cache_of_a_loaded_model() -> ComponentGraphCache {
    let cache = ComponentGraphCache::default();
    cache.set_prefill_buckets(
        crate::first_native_runtime::prefill_buckets::DEFAULT_PREFILL_BUCKETS.to_vec(),
    );
    cache.set_prefill_chunk(2048);
    cache
}

#[test]
fn a_served_prompt_takes_the_length_of_a_shared_graph() {
    let cache = cache_of_a_loaded_model();
    let lengths = |prompts: [u64; 9]| prompts.map(|prompt| cache.prefill_graph_length(prompt));
    let prompts = [1, 100, 128, 129, 160, 225, 256, 257, 5000];
    let of_the_loop = [8, 128, 128, 129, 160, 225, 256, 257, 2048];
    assert_eq!(lengths(prompts), of_the_loop);

    cache.set_served_chunk(256);
    let served = [8, 128, 128, 160, 160, 256, 256, 257, 2048];
    assert_eq!(lengths(prompts), served, "a long prompt may not split");
    cache.set_served_splits(true);
    let served = [8, 128, 128, 160, 160, 256, 256, 256, 256];
    assert_eq!(lengths(prompts), served);

    cache.set_served_chunk(0);
    assert_eq!(lengths(prompts), of_the_loop, "no session is served now");
    cache.set_served_chunk(256);
    assert_eq!(
        cache.prefill_graph_length(257),
        257,
        "asked again each time"
    );
}

#[test]
fn a_served_prompt_is_padded_to_a_whole_pass_at_most() {
    let cache = cache_of_a_loaded_model();
    cache.set_served_chunk(150);
    cache.set_served_splits(true);
    assert_eq!(cache.prefill_graph_length(129), 150);
    assert_eq!(cache.prefill_graph_length(150), 150);
    assert_eq!(cache.prefill_graph_length(151), 150);
    // A bucket keeps its prompts, whatever the passes: its prefills are
    // recorded.
    cache.set_served_chunk(100);
    assert_eq!(cache.prefill_graph_length(98), 128);
}

#[test]
fn a_prompt_that_may_not_be_padded_keeps_its_length_when_served() {
    let served = |stop: fn(&ComponentGraphCache)| {
        let cache = cache_of_a_loaded_model();
        cache.set_served_chunk(256);
        cache.set_served_splits(true);
        stop(&cache);
        [3, 130, 300].map(|prompt| cache.prefill_graph_length(prompt))
    };
    assert_eq!(served(|_| ()), [8, 160, 256]);
    assert_eq!(served(ComponentGraphCache::stop_chunking), [8, 160, 300]);
    assert_eq!(served(ComponentGraphCache::stop_padding), [3, 130, 300]);
    assert_eq!(
        served(|cache| cache.set_tensor_parallel(true)),
        [3, 130, 300]
    );
    let unpadded = served(|cache| cache.set_prefill_buckets(Vec::new()));
    assert_eq!(
        unpadded,
        [3, 130, 256],
        "only a prompt that splits is padded"
    );
}

#[test]
fn a_pass_runs_the_shortest_shared_graph_that_holds_it() {
    let cache = cache_of_a_loaded_model();
    let passes = [1, 8, 9, 128, 129, 200, 240, 256];
    assert_eq!(
        passes.map(|rows| cache.pass_length(rows, 256)),
        [8, 8, 16, 128, 160, 224, 256, 256]
    );
    assert_eq!(cache.pass_length(3, 4), 4, "no longer than its prompt's");
    assert_eq!(cache.pass_length(97, 100), 100);
    cache.set_prefill_buckets(Vec::new());
    assert_eq!(passes.map(|rows| cache.pass_length(rows, 256)), [256; 8]);
}

fn pair() -> Arc<CachedGraphs> {
    let fixture = e2e_fixture().expect("fixture builds");
    let graphs = first_native_component_graphs_for_prompt(&fixture, 3).expect("graphs build");
    Arc::new(CachedGraphs::new(graphs))
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[test]
fn prompts_of_unusual_lengths_evict_no_shared_graph() {
    let cache = cache_of_a_loaded_model();
    cache.set_served_chunk(256);
    let pair = pair();
    let shared = [8, 128, 160, 256, 2048];
    for length in shared {
        cache.insert(length, Arc::clone(&pair));
    }
    let extend = Arc::new(CachedExtendGraph::new(pair.graphs.decode.clone()));
    cache.insert_extend(4, extend);
    for length in 1001..1021 {
        cache.insert(length, Arc::clone(&pair));
    }
    let kept: Vec<u64> = shared.into_iter().chain(1013..1021).collect();
    assert_eq!(cache.prompt_lengths(), kept);
    assert!(cache.get_extend(4).is_some());

    // The shared graphs are bounded as well, and evict no other.
    assert!(cache.get(8).is_some(), "the last one used");
    for rows in 0..SHARED_GRAPH_CACHE_CAPACITY as u64 - 1 {
        let extend = CachedExtendGraph::new(pair.graphs.decode.clone());
        cache.insert_extend(100 + rows, Arc::new(extend));
    }
    let kept: Vec<u64> = (1013..1021).chain([8]).collect();
    assert_eq!(cache.prompt_lengths(), kept);
    assert!(cache.get_extend(4).is_none());
    assert!(cache.get_extend(100).is_some());
}

/// A length stops being shared when no session is served any more. Its graph
/// then counts among the exact lengths, and leaves as they do.
#[test]
fn a_served_length_leaves_with_the_exact_ones_afterwards() {
    let cache = cache_of_a_loaded_model();
    cache.set_served_chunk(256);
    let pair = pair();
    for length in [160, 192, 256] {
        cache.insert(length, Arc::clone(&pair));
    }
    for length in 1001..1009 {
        cache.insert(length, Arc::clone(&pair));
    }
    assert_eq!(cache.prompt_lengths().len(), 11);
    cache.set_served_chunk(0);
    cache.insert(1009, Arc::clone(&pair));
    assert_eq!(cache.prompt_lengths(), (1002..1010).collect::<Vec<u64>>());
}
