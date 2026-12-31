//! Unit tests: the next pass of served sessions, begun while the host deals
//! with the last one (`launch-the-next-pass-early`).

use super::arrivals_tests::{
    Answer, Served, alone, model_on_a_device, policy, request, seeded, whole_prompts,
};
use super::*;
use crate::serving_loop::QosProfile;
use crate::speculative_generation::SpeculationSettings;

/// A Device that runs a pass while the host does something else. The test
/// fails when the host touches the Device before it waited for that pass.
pub(super) fn background_device() -> (ProductionLoadedModel, Arc<ReplayingExecutor>) {
    let (model, executor) = model_on_a_device();
    executor.follow_storage.store(true, Ordering::Relaxed);
    executor.select_greedy.store(true, Ordering::SeqCst);
    executor.in_background.store(true, Ordering::SeqCst);
    (model, executor)
}

/// What serving `requests` at once took.
#[derive(Debug, PartialEq)]
struct Counts {
    passes: u64,
    begun: u64,
    /// The passes that the Device was given, waited for in vain or not.
    given: u64,
}

/// Serves `requests` at once, their prompts all in the first step, and checks
/// each answer against the generation loop's on the Reference CPU.
fn serve(
    model: &mut ProductionLoadedModel,
    executor: &ReplayingExecutor,
    requests: &[ProductionGenerationRequest],
) -> Counts {
    let before = executor.given_in_background.load(Ordering::SeqCst);
    let mut serving = model.serve(whole_prompts()).expect("a valid policy");
    let ids: Vec<ServingSessionId> = (requests.iter())
        .map(|request| {
            (serving.submit(request.clone(), None, QosProfile::Interactive)).expect("submitted")
        })
        .collect();
    let mut served = Served::default();
    served.finish(&mut serving);
    let (passes, begun) = (
        serving.executor.shared_passes,
        serving.executor.passes_begun,
    );
    drop(serving);
    assert!(executor.running.lock().unwrap().is_none(), "a pass is left");
    let mut reference = loaded_model();
    for (id, request) in ids.iter().zip(requests) {
        let answer = served.answers[id].clone().comparable();
        assert_eq!(answer, expected(&mut reference, request));
    }
    Counts {
        passes,
        begun,
        given: executor.given_in_background.load(Ordering::SeqCst) - before,
    }
}

fn expected(
    reference: &mut ProductionLoadedModel,
    request: &ProductionGenerationRequest,
) -> Answer {
    alone(reference, request.clone()).comparable()
}

/// [`serve`] once every pass of `requests` has a recording.
fn serve_recorded(
    model: &mut ProductionLoadedModel,
    executor: &ReplayingExecutor,
    requests: &[ProductionGenerationRequest],
) -> Counts {
    for _ in 0..2 {
        serve(model, executor, requests);
    }
    serve(model, executor, requests)
}

/// The Device begins the next pass of the same sessions as soon as it has
/// their tokens, and each session gets the answer it gets alone. The pass
/// after the last token of a session never begins.
#[test]
fn the_next_pass_begins_before_the_host_has_dealt_with_the_last() {
    let (mut model, executor) = background_device();
    let requests = [request("abcdefgh", 12), request("hey you", 12)];
    let counts = serve_recorded(&mut model, &executor, &requests);
    // None began for nothing.
    assert_eq!(counts.given, counts.passes, "{counts:?}");
    // Only the first came after a prompt.
    assert_eq!(counts.begun, counts.passes - 1, "{counts:?}");
    assert!(counts.passes >= 10, "{counts:?}");
}

/// A session's last token is known before the next pass begins: that pass is
/// one of the others only, and none is waited for in vain.
#[test]
fn a_session_that_ends_leaves_no_pass_behind() {
    let (mut model, executor) = background_device();
    let requests = [
        request("abcdefgh", 12),
        request("hi", 5),
        request("hey you", 12),
    ];
    let counts = serve_recorded(&mut model, &executor, &requests);
    assert_eq!(counts.given, counts.passes, "{counts:?}");
    // Two passes came in their turn: the first, and the first of the two
    // sessions that are left.
    assert_eq!(counts.begun, counts.passes - 2, "{counts:?}");
}

/// A token drawn on the host, from logits the Device gave, begins the next
/// pass as well.
#[test]
fn tokens_drawn_on_the_host_begin_the_next_pass_too() {
    let (mut model, executor) = background_device();
    let requests = [request("abcdefgh", 12), seeded("hi", 12, 5)];
    let counts = serve_recorded(&mut model, &executor, &requests);
    assert_eq!(counts.given, counts.passes, "{counts:?}");
    assert_eq!(counts.begun, counts.passes - 1, "{counts:?}");
}

/// A prompt that comes while the Device runs a pass begins after it, and a
/// session cancelled then leaves once it ended. Neither changes an answer.
#[test]
fn a_prompt_and_a_cancellation_wait_for_the_pass_that_runs() {
    let (mut model, executor) = background_device();
    let requests = [
        request("abcdefgh", 14),
        request("hey you", 14),
        request("hi", 8),
    ];
    serve(&mut model, &executor, &requests);
    let mut serving = model.serve(policy()).expect("a valid policy");
    let submit = |serving: &mut ProductionServing<'_>, request: &ProductionGenerationRequest| {
        (serving.submit(request.clone(), None, QosProfile::Interactive)).expect("submitted")
    };
    let runs = || executor.running.lock().unwrap().is_some();
    let mut served = Served::default();
    let first = submit(&mut serving, &requests[0]);
    let cancelled = submit(&mut serving, &requests[1]);
    while !runs() {
        served.step(&mut serving);
    }
    let last = submit(&mut serving, &requests[2]);
    assert!(runs(), "it still runs");
    let begun = serving.executor.passes_begun;
    served.step(&mut serving);
    assert_eq!(serving.executor.passes_begun, begun + 1, "it was used");
    while !runs() {
        served.step(&mut serving);
    }
    let result = serving.cancel(cancelled).expect("it was running");
    assert_eq!(
        result.expect("a result").output.finish_reason,
        FinishReason::Cancelled
    );
    assert!(!runs(), "it was waited for");
    served.finish(&mut serving);
    drop(serving);
    let mut reference = loaded_model();
    for (id, request) in [(first, &requests[0]), (last, &requests[2])] {
        let answer = served.answers[&id].clone().comparable();
        assert_eq!(answer, expected(&mut reference, request));
    }
    let answer = served.answers[&cancelled].tokens();
    let whole = expected(&mut reference, &requests[1]).tokens();
    assert_eq!(answer, whole[..answer.len()]);
}

/// Serving that stops with a pass on the Device waits for it.
#[test]
fn serving_that_stops_waits_for_the_pass_that_runs() {
    let (mut model, executor) = background_device();
    let requests = [request("abcdefgh", 12), request("hey you", 12)];
    serve(&mut model, &executor, &requests);
    let mut serving = model.serve(policy()).expect("a valid policy");
    for request in &requests {
        serving
            .submit(request.clone(), None, QosProfile::Interactive)
            .expect("submitted");
    }
    let mut served = Served::default();
    while executor.running.lock().unwrap().is_none() {
        served.step(&mut serving);
    }
    drop(serving);
    assert!(executor.running.lock().unwrap().is_none());
    serve(&mut model, &executor, &requests);
}

/// Nothing begins early where a replay runs while it is asked for, nor when
/// the caller turned it off.
#[test]
fn a_pass_begins_in_its_turn_where_nothing_runs_in_the_background() {
    let requests = [request("abcdefgh", 12), request("hey you", 12)];
    for (in_background, launches) in [(false, true), (true, false)] {
        let (mut model, executor) = background_device();
        (executor.in_background).store(in_background, Ordering::SeqCst);
        model.set_launch_ahead(launches);
        for _ in 0..2 {
            let counts = serve(&mut model, &executor, &requests);
            assert_eq!(counts.begun, 0, "{counts:?}");
        }
    }
}

/// A pass that the Provider refuses early is asked for again in its turn,
/// which deals with the refusal.
#[test]
fn a_pass_refused_early_is_asked_for_in_its_turn() {
    let (mut model, executor) = background_device();
    let requests = [request("abcdefgh", 12), request("hey you", 12)];
    let recorded = serve_recorded(&mut model, &executor, &requests);
    executor.refuse_in_background.store(3, Ordering::SeqCst);
    let counts = serve(&mut model, &executor, &requests);
    assert_eq!(counts.passes, recorded.passes);
    assert!(counts.begun < recorded.begun, "{counts:?}");
}

/// A session alone decodes in passes too, each begun early after the first:
/// one recording serves it and every session that comes alone later.
#[test]
fn a_session_alone_has_its_next_pass_begun_too() {
    let (mut model, executor) = background_device();
    // It has the largest stores: its recording serves the others.
    serve_recorded(&mut model, &executor, &[request("abcdefgh", 20)]);
    let captured = executor.counts().0;
    for request in [request("hey you", 14), seeded("hi", 9, 3)] {
        let tokens = expected(&mut loaded_model(), &request).tokens().len() as u64;
        let counts = serve(&mut model, &executor, &[request]);
        // The first token comes from the prompt.
        let passes = tokens - 1;
        assert_eq!(
            counts,
            Counts {
                passes,
                begun: passes - 1,
                given: passes
            }
        );
    }
    assert_eq!(executor.counts().0, captured, "nothing new to capture");
}

/// A session that guesses its next tokens runs its own passes while it is
/// alone, over several of them.
#[test]
fn a_session_that_guesses_alone_shares_no_pass() {
    let (mut model, executor) = background_device();
    let mut guessing = request("abcdefgh", 12);
    guessing.parameters.speculation = SpeculationSettings {
        enabled: true,
        ..SpeculationSettings::default()
    };
    let whole = expected(&mut loaded_model(), &guessing).tokens();
    let mut serving = model.serve(whole_prompts()).expect("a valid policy");
    let id = (serving.submit(guessing, None, QosProfile::Interactive)).expect("submitted");
    let mut served = Served::default();
    served.finish(&mut serving);
    assert_eq!(serving.executor.shared_passes, 0);
    assert_eq!(served.answers[&id].tokens(), whole);
    drop(serving);
    assert_eq!(executor.given_in_background.load(Ordering::SeqCst), 0);
}

/// The stores of as many sessions as a pass takes are kept for those that come
/// later: the recordings that name them go on serving.
#[test]
fn the_stores_of_a_full_pass_outlive_its_sessions() {
    let (mut model, executor) = background_device();
    let most = model.sessions_per_pass().expect("the model shares passes");
    let policy = ServingPolicy {
        max_step_tokens: 32 * most,
        max_active_sessions: most,
        kv_capacity_tokens: 32 * most,
        ..whole_prompts()
    };
    // The recordings of shared passes that are held.
    let recordings = || -> BTreeSet<StepCaptureId> {
        let state = executor.state.lock().unwrap();
        let shared = |capture: &RecordingCapture| {
            (capture.invocations.iter()).any(|(kernel, ..)| kernel.id.name.ends_with("-by-row"))
        };
        (state.captures.iter())
            .filter(|(_, capture)| shared(capture))
            .map(|(id, _)| id.clone())
            .collect()
    };
    let mut held = Vec::new();
    for _ in 0..3 {
        let mut serving = model.serve(policy.clone()).expect("a valid policy");
        for _ in 0..most {
            (serving.submit(request("abcdefgh", 8), None, QosProfile::Interactive))
                .expect("submitted");
        }
        Served::default().finish(&mut serving);
        assert_eq!(serving.executor.shared_passes, 7);
        drop(serving);
        held.push(recordings());
    }
    assert_eq!(held[0].len(), 1);
    assert_eq!(held, vec![held[0].clone(); 3]);
}
