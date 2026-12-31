//! Unit tests: the passes of a group of sessions, recorded and replayed.

use super::super::together::NotShared;
use super::arrivals_tests::model_on_a_device;
use super::together_tests::{PROMPTS, bits, prefilled, rows};
use super::*;

/// What a pass did: ran per node, was captured, or was replayed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Ran {
    PerNode,
    Captured,
    Replayed,
}
use Ran::*;

/// Sessions on a Provider that captures steps, each beside the same session
/// alone on the Reference CPU.
struct Groups {
    model: ProductionLoadedModel,
    executor: Arc<ReplayingExecutor>,
    sessions: Vec<FirstNativeStepSession>,
    reference: ProductionLoadedModel,
    alone: Vec<FirstNativeStepSession>,
}

impl Groups {
    fn of(prompts: &[&str]) -> Self {
        let (mut model, executor) = model_on_a_device();
        executor.follow_storage.store(true, Ordering::Relaxed);
        let mut reference = loaded_model();
        Self {
            sessions: prefilled(&mut model, prompts, 16),
            alone: prefilled(&mut reference, prompts, 16),
            model,
            executor,
            reference,
        }
    }

    /// Runs the next step of the sessions `members`, in one pass when they are
    /// several, and checks each one's logits.
    fn step(&mut self, members: &[usize]) -> Ran {
        let counts = |executor: &ReplayingExecutor| {
            let state = executor.state.lock().unwrap();
            (state.captured, state.replayed)
        };
        let before = counts(&self.executor);
        let mut held: Vec<_> = self.sessions.iter_mut().enumerate().collect();
        held.retain(|(index, _)| members.contains(index));
        // In the order asked for.
        held.sort_by_key(|(index, _)| members.iter().position(|member| member == index));
        let mut steps: Vec<_> = held.into_iter().map(|(_, session)| session).collect();
        match &mut steps[..] {
            [session] => drop(self.model.step_decode(session).expect("a lone step")),
            _ => self
                .model
                .step_decode_together(rows(steps))
                .expect("a pass"),
        }
        let after = counts(&self.executor);
        for &member in members {
            let expected = (self.reference)
                .step_decode(&mut self.alone[member])
                .expect("a step alone");
            let session = &mut self.sessions[member];
            let row = session.pending.as_ref().expect("a step").logits.clone();
            assert_eq!(bits(&row), bits(&expected), "session {member}");
            let token = greedy_token_from_logits(&row).expect("a token");
            self.model.step_commit(session, token).expect("commit");
            self.reference
                .step_commit(&mut self.alone[member], token)
                .expect("commit");
        }
        match (after.0 - before.0, after.1 - before.1) {
            (0, 0) => PerNode,
            (1, 0) => Captured,
            (0, 1) => Replayed,
            other => panic!("{other:?} captures and replays in one step"),
        }
    }

    fn recordings(&self) -> usize {
        self.model.step_replay.shared_pass_recordings()
    }

    /// The captures the Provider holds.
    fn captures(&self) -> usize {
        self.executor.state.lock().unwrap().captures.len()
    }

    /// The groups whose passes hold tensors.
    fn groups_with_tensors(&self) -> usize {
        let residencies = self.model.runtime.memory().tensor_residencies();
        residencies
            .filter_map(|held| held.tensor.as_str().split_once('.'))
            .map(|(group, _)| group)
            .filter(|group| group.starts_with("shared-pass-"))
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// The memory the passes hold.
    fn bytes_of_passes(&self) -> u64 {
        (self.model.runtime.memory().allocations())
            .filter(|held| {
                held.state == MemoryAllocationState::Active
                    && matches!(&held.request.owner, MemoryAllocationOwner::Session(owner)
                        if owner.starts_with("shared-pass-"))
            })
            .map(|held| held.request.size_bytes)
            .sum()
    }

    /// Whether the passes left something in the Memory Manager or in the
    /// Provider.
    fn left(&self) -> bool {
        let memory = self.model.runtime.memory();
        let of_a_pass = |name: &str| name.starts_with("shared-pass-");
        memory.tensor_residencies().any(|held| of_a_pass(held.tensor.as_str()))
            || memory.allocations().any(|held| {
                held.state == MemoryAllocationState::Active
                    && matches!(&held.request.owner, MemoryAllocationOwner::Session(owner) if of_a_pass(owner))
            })
    }

    fn finish_all(&mut self) {
        (0..self.sessions.len()).for_each(|member| self.finish(member));
    }

    fn finish(&mut self, member: usize) {
        self.model
            .step_finish(&mut self.sessions[member])
            .expect("finish");
    }
}

/// The first pass of a group allocates what the second one captures and the
/// others replay, in whatever order the sessions come.
#[test]
fn a_group_of_sessions_replays_its_pass() {
    let mut groups = Groups::of(&PROMPTS);
    let ran = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 2, 1], [0, 1, 2]].map(|it| groups.step(&it));
    assert_eq!(ran, [PerNode, Captured, Replayed, Replayed, Replayed]);
    assert_eq!(groups.recordings(), 1);
}

/// A recording serves its own sessions, each as far ahead of the others as it
/// was: a session that ran a step more or less is not where a replay puts it.
#[test]
fn a_recording_serves_only_the_group_it_was_made_for() {
    let mut groups = Groups::of(&PROMPTS);
    let ran = [&[0, 1, 2][..]; 3].map(|it| groups.step(it));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    assert_eq!(groups.step(&[0, 1]), PerNode, "a session left");
    groups.step(&[2]);
    assert_eq!(groups.step(&[0, 1, 2]), Replayed, "it caught up");
    assert_eq!(groups.step(&[0, 1]), Captured);
    assert_eq!(groups.step(&[0, 1]), Replayed);
    assert_eq!(groups.step(&[0, 1, 2]), PerNode, "it is two steps behind");
}

/// Two groups that take turns each keep their recording.
#[test]
fn groups_that_take_turns_keep_their_recordings() {
    let mut groups = Groups::of(&["abcdefgh", "hi", "hey you", "hi there"]);
    let ran = [[0, 1], [2, 3]].repeat(3);
    let ran: Vec<Ran> = ran.iter().map(|it| groups.step(it)).collect();
    assert_eq!(
        ran,
        [PerNode, PerNode, Captured, Captured, Replayed, Replayed]
    );
}

/// Only the latest groups keep one. A dropped capture is released, and the
/// tensors of its group with it, while the sessions run on.
#[test]
fn a_bounded_number_of_groups_keep_a_recording() {
    let mut groups = Groups::of(&["abcdefgh", "hi", "hey you", "hi there"]);
    for (count, pair) in [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
        .iter()
        .enumerate()
    {
        assert_eq!(groups.step(pair), PerNode);
        assert_eq!(groups.step(pair), Captured);
        assert_eq!(groups.recordings(), (count + 1).min(4));
        assert_eq!(groups.captures(), groups.recordings());
        assert_eq!(groups.groups_with_tensors(), groups.recordings());
    }
}

/// A capture that fails costs no answer, and is not tried again by the same
/// group.
#[test]
fn a_group_whose_capture_fails_runs_per_node() {
    let mut groups = Groups::of(&PROMPTS);
    groups.executor.fail_capture.store(true, Ordering::Relaxed);
    let attempts = |groups: &Groups| groups.executor.capture_attempts.load(Ordering::Relaxed);
    let before = attempts(&groups);
    for _ in 0..4 {
        assert_eq!(groups.step(&[0, 1, 2]), PerNode);
    }
    assert_eq!(attempts(&groups), before + 1);
    assert_eq!(groups.groups_with_tensors(), 0);
    groups.executor.fail_capture.store(false, Ordering::Relaxed);
    assert_eq!(groups.step(&[0, 1, 2]), PerNode);
    assert_eq!(groups.step(&[0, 1]), PerNode);
    assert_eq!(groups.step(&[0, 1]), Captured, "another group tries");
}

/// The same stores under other adapters are another group.
#[test]
fn a_recording_serves_only_the_adapters_it_was_made_with() {
    let mut groups = Groups::of(&PROMPTS);
    let first = [[0, 1, 2]; 3].map(|it| groups.step(&it));
    for session in groups.sessions.iter_mut() {
        session.request.parameters.adapter_set = Some(serving_adapter());
    }
    let adapted = [[0, 1, 2]; 3].map(|it| groups.step(&it));
    assert_eq!([first, adapted], [[PerNode, Captured, Replayed]; 2]);
}

/// A pass that fails before its capture begins keeps nothing on the Device and
/// leaves its sessions as they were. The group then starts again.
#[test]
fn a_capture_that_cannot_take_its_inputs_leaves_nothing() {
    let mut groups = Groups::of(&PROMPTS);
    assert_eq!(groups.step(&[0, 1, 2]), PerNode);
    assert_eq!(groups.groups_with_tensors(), 1);

    let refuse = |groups: &Groups, it| {
        groups
            .executor
            .refuse_host_values
            .store(it, Ordering::SeqCst)
    };
    refuse(&groups, true);
    let failed = (groups.model).step_decode_together(rows(groups.sessions.iter_mut()));
    assert!(matches!(failed, Err(NotShared::Failed(_))), "{failed:?}");
    assert!(!groups.left());
    refuse(&groups, false);

    let ran = [[0, 1, 2]; 3].map(|it| groups.step(&it));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
}

/// A pass that fails or panics half way, whether it runs per node or is being
/// captured, leaves its sessions as they were and no capture open. The group
/// goes on, and nothing of it is left once its requests end.
#[test]
fn a_pass_that_stops_half_way_costs_no_session() {
    for panics in [false, true] {
        for before in [0, 1] {
            let context = format!("panics: {panics}, passes before: {before}");
            let mut groups = Groups::of(&PROMPTS);
            for _ in 0..before {
                assert_eq!(groups.step(&[0, 1, 2]), PerNode);
            }
            let executor = groups.executor.clone();
            executor.panic_instead.store(panics, Ordering::SeqCst);
            executor.fail_submission_in.store(9, Ordering::SeqCst);
            // A failed capture alone costs its pass nothing: it runs per node.
            let expected = if before == 1 && !panics {
                assert_eq!(groups.step(&[0, 1, 2]), PerNode, "{context}");
                [PerNode; 3]
            } else {
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut sessions: Vec<_> = groups.sessions.iter_mut().collect();
                    groups.model.step_decode_together(&mut sessions)
                }));
                match ran {
                    Ok(ran) => assert!(
                        !panics && matches!(ran, Err(NotShared::Failed(_))),
                        "{context}: {ran:?}"
                    ),
                    Err(_) => assert!(panics, "{context}"),
                }
                let again = [PerNode, Captured, Replayed, Replayed];
                [again[before], again[before + 1], again[before + 2]]
            };
            assert_eq!(executor.fail_submission_in.load(Ordering::SeqCst), 0);
            let capturing = executor.state.lock().unwrap().recording.is_some();
            assert!(!capturing, "{context}");
            let ran = [[0, 1, 2]; 3].map(|it| groups.step(&it));
            assert_eq!(ran, expected, "{context}");
            groups.finish_all();
            groups.model.release_free_kv_sets();
            assert_eq!((groups.recordings(), groups.captures()), (0, 0));
            assert!(!groups.left(), "{context}");
        }
    }
}

/// The groups' passes hold no more memory together than they may, whatever
/// their number: the oldest group gives its recording up.
#[test]
fn the_recordings_of_groups_stay_within_their_memory() {
    let mut groups = Groups::of(&PROMPTS);
    let one = [[0, 1]; 3].map(|it| groups.step(&it));
    assert_eq!(one, [PerNode, Captured, Replayed]);
    let of_one_group = groups.bytes_of_passes();
    assert!(of_one_group > 0);
    // Three such groups, in turns: two fit.
    let replay = groups.model.step_replay.clone();
    replay.set_prefill_intermediate_bytes(2 * of_one_group);
    for (group, recordings) in [([0, 2], 2), ([1, 2], 2)] {
        let ran = [group; 3].map(|it| groups.step(&it));
        assert_eq!(ran, [PerNode, Captured, Replayed]);
        assert_eq!(groups.recordings(), recordings);
        assert!(groups.bytes_of_passes() <= 2 * of_one_group);
    }
    assert_eq!(groups.step(&[0, 1]), PerNode, "the oldest group left");
    // A pass that needs more than that alone keeps its own recording.
    replay.set_prefill_intermediate_bytes(1);
    let ran = [[0, 1, 2]; 3].map(|it| groups.step(&it));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    assert_eq!(groups.recordings(), 1);
}

/// A recording the Provider no longer replays is made again.
#[test]
fn a_group_captures_again_once_its_recording_is_invalid() {
    let mut groups = Groups::of(&PROMPTS);
    let mut ran = vec![];
    for step in 0..6 {
        let invalid = &groups.executor.invalidate_next_replay;
        invalid.store(step == 3, Ordering::Relaxed);
        ran.push(groups.step(&[0, 1, 2]));
    }
    let again = [PerNode, Captured, Replayed].repeat(2);
    assert_eq!(ran, again);
    assert_eq!((groups.recordings(), groups.captures()), (1, 1));
}

/// Replays are the model's to turn off, for the passes too.
#[test]
fn a_model_that_does_not_replay_records_no_pass() {
    let mut groups = Groups::of(&PROMPTS);
    groups.model.set_step_replay(false);
    for _ in 0..3 {
        assert_eq!(groups.step(&[0, 1, 2]), PerNode);
    }
    assert!(!groups.left());
}

/// A store set outlives its request, and so do the recordings over it: the
/// next requests replay them. They go with the set.
#[test]
fn the_next_requests_of_the_same_store_sets_replay_their_pass() {
    // Of one length, whichever takes which set.
    let prompts = ["abcdefgh", "hi there"];
    let mut groups = Groups::of(&prompts);
    let ran = [[0, 1]; 3].map(|it| groups.step(&it));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    // The next requests start before the recorded position, and the ones after
    // them where these captured it.
    for first in [Captured, Replayed] {
        groups.finish_all();
        assert_eq!((groups.recordings(), groups.left()), (1, true));
        groups.sessions = prefilled(&mut groups.model, &prompts, 16);
        groups.alone = prefilled(&mut groups.reference, &prompts, 16);
        assert_eq!(groups.step(&[0, 1]), first);
        assert_eq!(groups.step(&[0, 1]), Replayed);
    }
    groups.finish_all();
    assert!(groups.model.release_free_kv_sets());
    assert_eq!((groups.recordings(), groups.captures()), (0, 0));
    assert!(!groups.left());
    let input = "input.token_ids";
    let held = groups.executor.state.lock().unwrap();
    let written = (held.replaced.keys())
        .find(|id| id.as_str().starts_with("shared-pass-") && id.as_str().ends_with(input))
        .expect("the pass's tokens");
    assert!(groups.executor.resident_shape(written).is_none());
}

/// A prompt read in parts has stores of its own: the recordings over them go
/// with the request, however it ends.
#[test]
fn the_recordings_of_a_request_with_its_own_stores_end_with_it() {
    recordings_end_with(|groups| groups.finish(1));
    recordings_end_with(|groups| {
        let session = &mut groups.sessions[1];
        groups.model.step_cancel(session).expect("cancelled");
    });
}

fn recordings_end_with(end: impl FnOnce(&mut Groups)) {
    let mut groups = Groups::of(&PROMPTS[..1]);
    let prompt = "hey you";
    let mut session = groups
        .model
        .begin_step_session(PromptInput::PlainText(prompt.into()), 16)
        .expect("session begins");
    let length = session.request.prompt_token_count as u64;
    let mut logits = None;
    for start in (0..length).step_by(4) {
        logits = groups
            .model
            .step_prefill_span(&mut session, 4.min(length - start))
            .expect("a part of the prompt");
    }
    let logits = logits.expect("the last part");
    let token = greedy_token_from_logits(&logits).expect("a token");
    groups
        .model
        .step_commit(&mut session, token)
        .expect("commit");
    groups.sessions.push(session);
    let alone = prefilled(&mut groups.reference, &[prompt], 16);
    groups.alone.extend(alone);

    let ran = [[0, 1]; 3].map(|it| groups.step(&it));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    assert_eq!((groups.recordings(), groups.captures()), (1, 1));
    end(&mut groups);
    assert_eq!((groups.recordings(), groups.captures()), (0, 0));
    assert!(!groups.left());
}

/// A model that is no longer there refuses the pass, though it is recorded.
#[test]
fn a_replayed_pass_needs_a_ready_model() {
    let mut groups = Groups::of(&PROMPTS);
    for ran in [PerNode, Captured, Replayed] {
        assert_eq!(groups.step(&[0, 1, 2]), ran);
    }
    let gone = ModelInstanceId::new("gone").expect("an identifier");
    let instance = std::mem::replace(&mut groups.model.instance, gone);
    let replayed = groups.executor.state.lock().unwrap().replayed;
    let refused = (groups.model).step_decode_together(rows(groups.sessions.iter_mut()));
    assert!(refused.is_err());
    assert_eq!(groups.executor.state.lock().unwrap().replayed, replayed);
    groups.model.instance = instance;
    assert_eq!(groups.step(&[0, 1, 2]), Replayed);
}

/// A recording made under Kernels that are dropped or revoked is dropped too.
#[test]
fn a_pass_under_dropped_pins_is_not_replayed() {
    let mut groups = Groups::of(&PROMPTS);
    let pins = groups.sessions[0].plans.decode.pin_set.id();
    let drops: [&dyn Fn(&ProductionLoadedModel); 2] = [
        &|model| model.step_replay.drop_pin_sets(std::slice::from_ref(&pins)),
        &|model| {
            let epoch = model.runtime.kernel_registry().revocation_epoch();
            model.step_replay.drop_on_revocation(epoch + 1);
        },
    ];
    for dropped in drops {
        for ran in [PerNode, Captured, Replayed] {
            assert_eq!(groups.step(&[0, 1, 2]), ran);
        }
        dropped(&groups.model);
        assert_eq!((groups.recordings(), groups.captures()), (0, 0));
    }
}
