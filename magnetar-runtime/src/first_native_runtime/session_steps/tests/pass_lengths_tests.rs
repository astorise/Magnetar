//! The graphs that served prompts run: those of a few shared lengths, with the
//! generation loop's answers.

use super::super::arrivals::*;
use super::arrivals_tests::{Served, alone, policy, request};
use super::*;
use crate::serving_loop::QosProfile;

/// Buckets of 2 and 4 rows, and passes of 8 at most.
const BUCKETS: [u64; 2] = [2, 4];

fn eight_rows() -> ServingPolicy {
    ServingPolicy {
        max_step_tokens: 16,
        max_prefill_chunk_tokens: 8,
        ..policy()
    }
}

fn prompt(tokens: usize) -> ProductionGenerationRequest {
    let mut request = request("", 5);
    let ids = (0..tokens).map(|index| 5 + index as TokenId);
    request.prompt = PromptInput::TokenIds(ids.collect());
    request
}

/// Serves prompts of `lengths` tokens and gives the lengths of the graphs the
/// model kept. Each answer is the generation loop's, which runs each prompt at
/// its exact length.
fn graphs_after_serving(model: &mut ProductionLoadedModel, lengths: &[usize]) -> Vec<u64> {
    let mut exact = loaded_model();
    exact.set_prefill_buckets(Vec::new());
    let mut serving = model.serve(eight_rows()).expect("a valid policy");
    let ids: Vec<ServingSessionId> = lengths
        .iter()
        .map(|length| {
            serving
                .submit(prompt(*length), None, QosProfile::Interactive)
                .expect("submitted")
        })
        .collect();
    let mut served = Served::default();
    served.finish(&mut serving);
    drop(serving);
    for (id, length) in ids.iter().zip(lengths) {
        let answer = served.answers[id].clone().comparable();
        let expected = alone(&mut exact, prompt(*length)).comparable();
        assert_eq!(answer, expected, "{length} tokens");
    }
    let mut kept = model.graph_cache.prompt_lengths();
    kept.sort_unstable();
    kept
}

#[test]
fn served_prompts_of_any_length_share_a_few_graphs() {
    let mut model = loaded_model();
    model.set_prefill_buckets(BUCKETS.to_vec());
    let every_length: Vec<usize> = (1..=20).collect();
    let kept = graphs_after_serving(&mut model, &every_length);
    assert_eq!(kept, [2, 4, 8]);

    // The loop goes on as before: only its short prompts are padded.
    let mut exact = loaded_model();
    exact.set_prefill_buckets(Vec::new());
    for length in [7, 13] {
        let answer = alone(&mut model, prompt(length)).comparable();
        assert_eq!(answer, alone(&mut exact, prompt(length)).comparable());
    }
    assert_eq!(model.graph_cache.prompt_lengths()[3..], [7, 13]);
}

/// The last rows of a prompt of two passes run a graph of their own size, and
/// not one of eight rows.
#[test]
fn the_last_pass_of_a_prompt_is_as_short_as_its_rows() {
    for (tokens, kept) in [
        (9, [2, 8].as_slice()),
        (12, &[4, 8]),
        (13, &[8]),
        (16, &[8]),
    ] {
        let mut model = loaded_model();
        model.set_prefill_buckets(BUCKETS.to_vec());
        assert_eq!(
            graphs_after_serving(&mut model, &[tokens]),
            kept,
            "{tokens}"
        );
    }
}

/// With `MAGNETAR_PREFILL_REPLAY=0` no prompt is padded that runs in one pass.
#[test]
fn a_served_prompt_is_not_padded_without_buckets() {
    let mut model = loaded_model();
    model.set_prefill_replay(false);
    let kept = graphs_after_serving(&mut model, &[3, 5, 7]);
    assert_eq!(kept, [3, 5, 7]);
    let kept = graphs_after_serving(&mut model, &[10]);
    assert_eq!(kept, [3, 5, 7, 8], "it runs in two passes of eight");
}

/// Only a bucket's prompt takes pooled stores, which its recording needs: a
/// longer one has stores of its own, as in the loop, though it is padded too.
#[test]
fn a_prompt_longer_than_the_buckets_leaves_nothing_in_the_pool() {
    for (tokens, pooled) in [(3, true), (6, false), (8, false), (11, false)] {
        let mut model = loaded_model();
        model.set_prefill_buckets(BUCKETS.to_vec());
        graphs_after_serving(&mut model, &[tokens]);
        assert_eq!(model.kv_pool_bytes() > 0, pooled, "{tokens} tokens");
    }
}

/// A request whose graph left the cache builds it once more, not at each step.
#[test]
fn a_graph_that_left_the_cache_is_built_once_more() {
    let mut model = loaded_model();
    model.set_prefill_buckets(Vec::new());
    let ids = PromptInput::TokenIds(vec![5, 6, 7]);
    let expected = step_answer(&mut model, ids.clone(), |_| ());
    let kept = std::cell::RefCell::new(Vec::new());
    let answer = step_answer(&mut model, ids, |model| {
        kept.borrow_mut().push(model.graph_cache.get(3));
        if kept.borrow().len() == 1 {
            model.graph_cache.entries.lock().unwrap().clear();
        }
    });
    assert_eq!(answer, expected);
    let kept = kept.into_inner();
    let kept: Vec<_> = kept.iter().map(|graphs| graphs.as_ref().unwrap()).collect();
    assert!(!Arc::ptr_eq(kept[0], kept[1]), "it was built again");
    assert!(Arc::ptr_eq(kept[1], kept[2]), "once");
}

/// Three steps of a session, with `between` before each one after the first.
fn step_answer(
    model: &mut ProductionLoadedModel,
    prompt: PromptInput,
    between: impl Fn(&ProductionLoadedModel),
) -> Vec<Vec<f32>> {
    let mut session = model.begin_step_session(prompt, 5).expect("it begins");
    let mut steps = vec![model.step_prefill(&mut session).expect("prefill")];
    for token in [1, 2, 3] {
        model.step_commit(&mut session, token).expect("commit");
        between(model);
        steps.push(model.step_decode(&mut session).expect("decode"));
    }
    model.step_cancel(&mut session).expect("it ends");
    steps
}
