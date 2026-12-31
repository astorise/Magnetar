//! Unit tests: passes of several sessions whose tokens are selected where the
//! logits are.

use super::arrivals_tests::{Served, alone, policy, request, seeded};
use super::*;
use crate::output_constraints::OutputConstraint;
use crate::sampling::DeviceSelectionStats;
use crate::serving_loop::QosProfile;

/// A Device that selects tokens over the first `rows` rows of a pass.
fn device_selecting(rows: u64) -> (ProductionLoadedModel, Arc<ReplayingExecutor>) {
    let (model, executor) = super::arrivals_tests::model_on_a_device();
    executor.follow_storage.store(true, Ordering::Relaxed);
    executor.select_greedy.store(true, Ordering::SeqCst);
    executor.selects_below_row.store(rows, Ordering::SeqCst);
    (model, executor)
}

/// Serves `requests` at once and checks each answer against the generation
/// loop's on the Reference CPU. Gives what the Device selected.
fn served_at_once(
    model: &mut ProductionLoadedModel,
    requests: &[ProductionGenerationRequest],
) -> DeviceSelectionStats {
    model.reset_device_selection_stats();
    let mut serving = model.serve(policy()).expect("a valid policy");
    let ids: Vec<ServingSessionId> = (requests.iter())
        .map(|request| {
            (serving.submit(request.clone(), None, QosProfile::Interactive)).expect("submitted")
        })
        .collect();
    let mut served = Served::default();
    served.finish(&mut serving);
    drop(serving);
    let mut reference = loaded_model();
    for (id, request) in ids.iter().zip(requests) {
        let expected = alone(&mut reference, request.clone()).comparable();
        let answer = served.answers[id].clone().comparable();
        assert_eq!(answer, expected, "{:?}", request.prompt);
    }
    model.device_selection_stats()
}

/// A drawn request whose cut lets the Device settle its candidates.
fn drawn(prompt: &str, seed: u64) -> ProductionGenerationRequest {
    let mut request = seeded(prompt, 12, seed);
    request.parameters.top_k = Some(4);
    request.parameters.repetition_penalty = Some(1.2);
    request
}

/// One that top-p alone bounds, at another temperature than the others'.
fn drawn_from_a_nucleus(prompt: &str, seed: u64) -> ProductionGenerationRequest {
    let mut request = seeded(prompt, 12, seed);
    request.parameters.temperature = 0.4;
    request.parameters.top_p = Some(0.6);
    request
}

fn columns(model: &ProductionLoadedModel) -> u64 {
    model.fixture.config.architecture.vocabulary_size
}

/// Requests that select under their own rules share their passes, and each gets
/// the tokens it gets alone. A replayed pass brings no logits to the host.
#[test]
fn a_replayed_pass_selects_each_sessions_token_on_the_device() {
    let (mut model, executor) = device_selecting(u64::MAX);
    let requests = [
        request("abcdefgh", 12),
        drawn("hi", 5),
        drawn_from_a_nucleus("hey you", 9),
        request("hey", 12),
    ];
    let stats = served_at_once(&mut model, &requests);
    let replayed = executor.state.lock().unwrap().replayed;
    assert!(replayed >= 4, "{replayed} passes replayed");
    assert!(stats.settled_greedy_columns >= 8, "{stats:?}");
    assert!(stats.settled_candidate_selections >= 8, "{stats:?}");
    assert_every_row_is_accounted_for(&stats);
    assert_eq!(executor.replayed_reads.load(Ordering::SeqCst), 0);
    // One ask for all rows of a pass.
    assert_eq!(executor.selection_asks.load(Ordering::SeqCst), replayed);
    // Prefills, first passes and captures read their rows, and nothing else.
    assert_eq!(
        stats.selection_attempts,
        stats.decode_steps - stats.full_row_readbacks
    );
    assert_eq!(
        stats.logit_values_read,
        stats.full_row_readbacks * columns(&model)
    );
}

/// Each step is settled on the Device or has its row read, and none is both,
/// where no pass mixes the two.
fn assert_every_row_is_accounted_for(stats: &DeviceSelectionStats) {
    assert_eq!(
        settled(stats) + stats.full_row_readbacks,
        stats.decode_steps,
        "{stats:?}"
    );
}

fn settled(stats: &DeviceSelectionStats) -> u64 {
    stats.settled_greedy_columns + stats.settled_candidate_selections
}

/// The rows before the first one that the Device does not settle keep its
/// selection. The others are selected from the logits, which the host then
/// reads for all rows.
#[test]
fn a_row_the_device_does_not_settle_is_selected_from_its_logits() {
    let requests = [request("abcdefgh", 12), drawn("hi", 5), drawn("hey you", 9)];
    let served = |rows| {
        let (mut model, _) = device_selecting(rows);
        let stats = served_at_once(&mut model, &requests);
        let values = stats.full_row_readbacks * columns(&model);
        assert_eq!(stats.logit_values_read, values, "{stats:?}");
        stats
    };
    let none = served(0);
    assert_eq!(settled(&none), 0);
    assert_every_row_is_accounted_for(&none);
    // The Device is asked about all rows of a pass at once.
    let first = served(1);
    // The row it settled came to the host with the others: as many did as when
    // none is settled.
    assert!(settled(&first) >= 4, "{first:?}");
    assert_eq!(first.selection_attempts, none.selection_attempts);
    assert_eq!(first.full_row_readbacks, none.full_row_readbacks);
    let all = served(3);
    assert!(settled(&all) > 2 * settled(&first), "{all:?}, {first:?}");
    assert_eq!(all.selection_attempts, none.selection_attempts);
    assert_eq!(all.selection_attempts, settled(&all));
    assert_every_row_is_accounted_for(&all);
}

/// A session that needs its whole row brings all of them to the host: the
/// Device is not asked about the others, whichever comes first.
#[test]
fn a_session_that_needs_its_logits_keeps_the_pass_on_the_host() {
    // A draw over the whole vocabulary, which no cut bounds.
    let needy = seeded("hi", 12, 5);
    for requests in [
        [request("abcdefgh", 12), needy.clone()],
        [needy.clone(), request("abcdefgh", 12)],
    ] {
        let (mut model, executor) = device_selecting(u64::MAX);
        let stats = served_at_once(&mut model, &requests);
        let replayed = executor.state.lock().unwrap().replayed;
        assert!(replayed >= 4, "{replayed} passes replayed");
        assert_eq!(executor.replayed_reads.load(Ordering::SeqCst), replayed);
        assert_eq!(stats.selection_attempts, 0, "{stats:?}");
        assert_eq!(stats.full_row_readbacks, stats.decode_steps);
    }
}

/// A session whose output is constrained selects on the Device among the
/// tokens that its constraint allows, whatever its rules, and lets the others
/// of its pass do so too.
#[test]
fn a_constrained_session_selects_on_the_device() {
    let constrained = |mut request: ProductionGenerationRequest, pattern: &str| {
        request.parameters.output_constraint = Some(OutputConstraint::regex(pattern));
        request
    };
    let (mut model, executor) = device_selecting(u64::MAX);
    let requests = [
        constrained(request("hi", 12), "[a-c]{40}"),
        request("abcdefgh", 12),
        constrained(drawn("hey you", 9), "([a-m]|[n-z ])*"),
        // No cut bounds this draw, but the constraint does.
        constrained(seeded("hey", 12, 5), "[a-z]{3}[0-9]{30}"),
    ];
    let stats = served_at_once(&mut model, &requests);
    let replayed = executor.state.lock().unwrap().replayed;
    assert!(replayed >= 4, "{replayed} passes replayed");
    assert_eq!(executor.replayed_reads.load(Ordering::SeqCst), 0);
    assert_every_row_is_accounted_for(&stats);
    assert_eq!(
        stats.selection_attempts,
        stats.decode_steps - stats.full_row_readbacks
    );

    // So does the generation loop.
    let mut reference = loaded_model();
    for request in &requests {
        model.reset_device_selection_stats();
        let answer = alone(&mut model, request.clone()).comparable();
        let expected = alone(&mut reference, request.clone()).comparable();
        assert_eq!(answer, expected, "{:?}", request.prompt);
        let stats = model.device_selection_stats();
        assert_every_row_is_accounted_for(&stats);
        assert!(stats.full_row_readbacks <= 3, "{stats:?}");
    }
}

/// `MAGNETAR_DEVICE_SELECTION=0` holds for shared passes too.
#[test]
fn a_shared_pass_asks_nothing_when_selection_on_the_device_is_off() {
    let (mut model, _) = device_selecting(u64::MAX);
    model.set_device_selection(false);
    let stats = served_at_once(&mut model, &[request("abcdefgh", 12), drawn("hi", 5)]);
    assert_eq!(stats.selection_attempts, 0, "{stats:?}");
}
