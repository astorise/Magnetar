//! Unit tests: the verification passes of a session, recorded and replayed.

use super::shared_replay_tests::Ran::{self, *};
use super::together_tests::{bits, prefilled, rows};
use super::*;

const PROMPT: &str = "hi";
/// What the model's context leaves beside [`PROMPT`].
const MAX_NEW: usize = 28;

/// A session on a Provider that captures steps, beside the same session on the
/// Reference CPU, which captures none.
struct Verified {
    model: ProductionLoadedModel,
    executor: Arc<ReplayingExecutor>,
    session: FirstNativeStepSession,
    reference: ProductionLoadedModel,
    alone: FirstNativeStepSession,
}

impl Verified {
    fn of(max_new: usize) -> Self {
        Self::set_up(max_new, |_| ())
    }

    /// [`Self::of`], the model changed by `set_up` before its first request.
    fn set_up(max_new: usize, set_up: impl Fn(&mut ProductionLoadedModel)) -> Self {
        Self::over(production_shaped_canonical_fixture, max_new, set_up)
    }

    /// [`Self::set_up`], for the model of `parts`.
    fn over(
        parts: fn() -> (E2eFixture, ProductionIntegrationPayloadSource),
        max_new: usize,
        set_up: impl Fn(&mut ProductionLoadedModel),
    ) -> Self {
        let executor = Arc::new(ReplayingExecutor::new());
        executor.follow_storage.store(true, Ordering::Relaxed);
        let provider = ReplayingProvider {
            inner: ReferenceCpuProvider::new(),
            executor: executor.clone(),
        };
        let mut model = loaded_model_on(parts(), Arc::new(provider));
        let mut reference = loaded_model_over(parts());
        set_up(&mut model);
        set_up(&mut reference);
        Self {
            session: prefilled(&mut model, &[PROMPT], max_new).remove(0),
            alone: prefilled(&mut reference, &[PROMPT], max_new).remove(0),
            model,
            executor,
            reference,
        }
    }

    /// The next request of the same models.
    fn next_request(&mut self, max_new: usize) {
        self.model.step_finish(&mut self.session).expect("finish");
        self.reference.step_finish(&mut self.alone).expect("finish");
        self.session = prefilled(&mut self.model, &[PROMPT], max_new).remove(0);
        self.alone = prefilled(&mut self.reference, &[PROMPT], max_new).remove(0);
    }

    /// What `step` did on the Provider that captures.
    fn ran<T>(&mut self, step: impl FnOnce(&mut Self) -> T) -> (Ran, T) {
        let counts = |it: &Self| {
            let state = it.executor.state.lock().unwrap();
            (state.captured, state.replayed)
        };
        let before = counts(self);
        let output = step(self);
        let after = counts(self);
        let ran = match (after.0 - before.0, after.1 - before.1) {
            (0, 0) => PerNode,
            (1, 0) => Captured,
            (0, 1) => Replayed,
            other => panic!("{other:?} captures and replays in one step"),
        };
        (ran, output)
    }

    /// Verifies `drafts` drafts of which the first `accepted` are kept, and
    /// checks every row of the pass.
    fn verify(&mut self, drafts: usize, accepted: usize) -> Ran {
        let start = self.session.committed_rows();
        // Any tokens do: what a row says depends on the ones before it alone.
        let drafts: Vec<TokenId> = (0..drafts)
            .map(|index| (start as usize + 3 * index) as TokenId % 7 + 1)
            .collect();
        let (ran, rows) = self.ran(|it| {
            (it.model.step_verify(&mut it.session, &drafts)).expect("a verification pass")
        });
        let expected = (self.reference)
            .step_verify(&mut self.alone, &drafts)
            .expect("a pass on the reference");
        assert_eq!(rows.len(), drafts.len() + 1);
        assert_eq!(rows.len(), expected.len());
        for (index, (row, expected)) in rows.iter().zip(&expected).enumerate() {
            assert_eq!(bits(row), bits(expected), "row {index} from {start}");
        }
        let next = greedy_token_from_logits(&rows[accepted]).expect("a token");
        for (model, session) in [
            (&mut self.model, &mut self.session),
            (&mut self.reference, &mut self.alone),
        ] {
            model
                .step_commit_verified(session, accepted, next)
                .expect("commit");
            assert_eq!(session.committed_rows(), start + accepted as u64 + 1);
        }
        ran
    }

    /// An ordinary step.
    fn decode(&mut self) -> Ran {
        let (ran, row) = self.ran(|it| it.model.step_decode(&mut it.session).expect("a step"));
        let expected = (self.reference)
            .step_decode(&mut self.alone)
            .expect("a step on the reference");
        assert_eq!(bits(&row), bits(&expected));
        let token = greedy_token_from_logits(&row).expect("a token");
        self.model
            .step_commit(&mut self.session, token)
            .expect("commit");
        self.reference
            .step_commit(&mut self.alone, token)
            .expect("commit");
        ran
    }

    fn recordings(&self) -> usize {
        self.model.step_replay.shared_pass_recordings()
    }

    /// Whether the passes left a tensor in the Memory Manager.
    fn left(&self) -> bool {
        let mut held = self.model.runtime.memory().tensor_residencies();
        held.any(|held| held.tensor.as_str().starts_with("shared-pass-"))
    }
}

/// The first pass allocates what the second one captures and the others
/// replay, however many drafts each keeps: a replay starts where the session
/// is, over the rows that the pass before it wrote and that were refused.
#[test]
fn the_passes_of_a_session_replay_whatever_they_accept() {
    let mut verified = Verified::of(MAX_NEW);
    let ran = [2, 0, 1, 2, 0, 1].map(|accepted| verified.verify(2, accepted));
    assert_eq!(
        ran,
        [PerNode, Captured, Replayed, Replayed, Replayed, Replayed]
    );
    assert_eq!(verified.recordings(), 1);
}

/// A model that is no longer there refuses a pass, recorded or not, and the
/// session goes on once it is back.
#[test]
fn a_replayed_pass_needs_a_ready_model() {
    let mut verified = Verified::of(MAX_NEW);
    let ran = [0, 0].map(|accepted| verified.verify(2, accepted));
    assert_eq!(ran, [PerNode, Captured]);
    let gone = ModelInstanceId::new("gone").expect("an identifier");
    let instance = std::mem::replace(&mut verified.model.instance, gone);
    let (ran, refused) = verified.ran(|it| it.model.step_verify(&mut it.session, &[1, 2]));
    assert_eq!(ran, PerNode, "nothing ran");
    assert!(refused.is_err());
    verified.model.instance = instance;
    assert_eq!(verified.verify(2, 1), Replayed);
}

/// They fill the same stores each time, which any Provider that captures
/// steps replays them over.
#[test]
fn passes_replay_on_a_provider_that_keeps_to_the_captured_stores() {
    let mut verified = Verified::of(MAX_NEW);
    let only = &verified.executor.captured_stores_only;
    only.store(true, Ordering::Relaxed);
    let ran = [0, 1, 2].map(|accepted| verified.verify(2, accepted));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
}

/// Ordinary steps between the passes keep their own recording.
#[test]
fn passes_and_ordinary_steps_each_replay_their_own_recording() {
    let mut verified = Verified::of(MAX_NEW);
    let mut passes = vec![];
    let mut steps = vec![];
    for accepted in [1, 0, 2, 1] {
        passes.push(verified.verify(2, accepted));
        steps.push(verified.decode());
        steps.push(verified.decode());
    }
    assert_eq!(passes, [PerNode, Captured, Replayed, Replayed]);
    assert_eq!(steps[..2], [PerNode, Captured]);
    assert!(steps[2..].iter().all(|ran| *ran == Replayed), "{steps:?}");
}

/// Each recorded number of drafts has its own recording, and all are kept. A
/// pass with another number runs as the next one that is recorded: the rows it
/// has no draft for are not returned, and change nothing.
#[test]
fn a_pass_runs_as_the_next_recorded_number_of_drafts() {
    let mut verified = Verified::of(MAX_NEW);
    for expected in [PerNode, Captured, Replayed] {
        for drafts in [1, 2, 4, 7] {
            assert_eq!(verified.verify(drafts, 0), expected, "{drafts} drafts");
        }
    }
    assert_eq!(verified.recordings(), 4);
    for (drafts, accepted) in [(5, 0), (6, 1), (3, 2), (3, 0), (1, 1)] {
        let ran = verified.verify(drafts, accepted);
        assert_eq!(ran, Replayed, "{drafts} drafts, {accepted} accepted");
    }
    assert_eq!(verified.recordings(), 4);
}

/// A pass whose recorded number of rows is more than the stores have left runs
/// its own rows.
#[test]
fn a_pass_at_the_end_of_the_stores_runs_its_own_rows() {
    const TOKENS: usize = 19;
    // Stores of the request's own size.
    let mut verified = Verified::set_up(TOKENS, |model| model.kv_pool.set_max_bytes(0));
    let ran = [4, 4, 4].map(|accepted| verified.verify(4, accepted));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    let session = &verified.session;
    let rows = session.prompt_token_count() + TOKENS as u64;
    assert_eq!(rows - session.committed_rows(), 4, "one less than recorded");
    assert_eq!(verified.verify(3, 0), PerNode);
}

/// The recordings of a session hold no more memory together than they may: the
/// oldest is given up for the latest, whatever each session has.
#[test]
fn the_recordings_of_a_session_stay_within_their_memory() {
    let mut verified = Verified::of(MAX_NEW);
    let replay = verified.model.step_replay.clone();
    replay.set_prefill_intermediate_bytes(1);
    for drafts in [1, 2] {
        let ran = [0; 3].map(|accepted| verified.verify(drafts, accepted));
        assert_eq!(ran, [PerNode, Captured, Replayed], "{drafts} drafts");
        assert_eq!(verified.recordings(), 1);
    }
    assert_eq!(verified.verify(1, 0), PerNode, "the oldest was given up");
}

/// So does one whose recorded number of rows goes past the positions of the
/// model, in stores with room for more.
#[test]
fn a_pass_at_the_end_of_the_context_runs_its_own_rows() {
    const CONTEXT: u64 = 32;
    let mut verified = Verified::set_up(MAX_NEW, |model| {
        model.fixture.config.architecture.context_length = CONTEXT;
    });
    while CONTEXT - verified.session.committed_rows() > 4 + 5 {
        verified.verify(4, 0);
    }
    assert_eq!(verified.verify(4, 4), Replayed);
    assert_eq!(CONTEXT - verified.session.committed_rows(), 4);
    assert_eq!(verified.verify(3, 0), PerNode);
}

/// A capture that fails costs no answer, is not tried again for the same
/// passes, and leaves them their own number of rows.
#[test]
fn passes_whose_capture_fails_run_per_node() {
    let mut verified = Verified::of(MAX_NEW);
    verified
        .executor
        .fail_capture
        .store(true, Ordering::Relaxed);
    let attempts = |it: &Verified| it.executor.capture_attempts.load(Ordering::Relaxed);
    let before = attempts(&verified);
    for accepted in [0, 2, 1, 3] {
        assert_eq!(verified.verify(3, accepted), PerNode);
    }
    assert_eq!(attempts(&verified), before + 1);
    assert!(!verified.left());
    verified
        .executor
        .fail_capture
        .store(false, Ordering::Relaxed);
    let others = [1, 0].map(|accepted| verified.verify(1, accepted));
    assert_eq!(others, [PerNode, Captured], "another number is tried");
}

/// A recording the Provider no longer replays is made again.
#[test]
fn a_pass_is_captured_again_once_its_recording_is_invalid() {
    let mut verified = Verified::of(MAX_NEW);
    let mut ran = vec![];
    for step in 0..6 {
        let invalid = &verified.executor.invalidate_next_replay;
        invalid.store(step == 3, Ordering::Relaxed);
        ran.push(verified.verify(2, 1));
    }
    assert_eq!(ran, [PerNode, Captured, Replayed].repeat(2));
    assert_eq!(verified.recordings(), 1);
}

/// Nothing is captured over and over for a Provider that replays none of it.
#[test]
fn a_recording_that_never_replays_is_not_made_again() {
    let mut verified = Verified::of(MAX_NEW);
    let mut ran = vec![];
    for _ in 0..6 {
        let invalid = &verified.executor.invalidate_next_replay;
        invalid.store(true, Ordering::Relaxed);
        ran.push(verified.verify(2, 1));
    }
    assert_eq!(ran, [PerNode, Captured, PerNode, PerNode, PerNode, PerNode]);
    assert_eq!((verified.recordings(), verified.left()), (0, false));
}

/// Replays are the model's to turn off, for these passes too.
#[test]
fn a_model_that_does_not_replay_records_no_verification_pass() {
    let mut verified = Verified::set_up(MAX_NEW, |model| model.set_step_replay(false));
    for accepted in [0, 1, 2] {
        assert_eq!(verified.verify(2, accepted), PerNode);
    }
    assert!(!verified.left());
}

/// A recurrent state is another tensor after each step, which a replay would
/// not read: such a model runs its passes per node, each with its own rows.
#[test]
fn the_passes_of_a_recurrent_model_are_not_recorded() {
    let mut verified = Verified::over(|| hybrid_canonical_fixture(2), MAX_NEW, |_| ());
    for accepted in [3, 0, 2, 3] {
        assert_eq!(verified.verify(3, accepted), PerNode);
    }
    assert!(!verified.left());
}

/// The recordings are over a store set: the next request that takes it replays
/// them, and they go with it. Those over a request's own stores go with the
/// request.
#[test]
fn recordings_live_as_long_as_the_stores_they_are_over() {
    let mut verified = Verified::of(MAX_NEW);
    let ran = [2, 1, 0].map(|accepted| verified.verify(2, accepted));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    // From before the recorded position, then from it.
    for first in [Captured, Replayed] {
        verified.next_request(MAX_NEW);
        assert_eq!((verified.recordings(), verified.left()), (1, true));
        assert_eq!(verified.verify(2, 1), first);
        assert_eq!(verified.verify(2, 2), Replayed);
    }
    let session = &mut verified.session;
    verified.model.step_finish(session).expect("finish");
    assert!(verified.model.release_free_kv_sets());
    assert_eq!((verified.recordings(), verified.left()), (0, false));

    let mut own = Verified::set_up(MAX_NEW, |model| model.kv_pool.set_max_bytes(0));
    let ran = [2, 1, 0].map(|accepted| own.verify(2, accepted));
    assert_eq!(ran, [PerNode, Captured, Replayed]);
    own.model.step_finish(&mut own.session).expect("finish");
    assert_eq!((own.recordings(), own.left()), (0, false));
}

/// No recording outlives the kernels it launches: neither those of pins the
/// model dropped, nor any after a revocation.
#[test]
fn a_verification_pass_under_dropped_pins_is_not_replayed() {
    let mut verified = Verified::of(MAX_NEW);
    let pins = verified.session.plans.decode.pin_set.id();
    let mut revoked = concat_kernel().id;
    revoked.name = "test.revoked/concat".into();
    let drops: [&dyn Fn(&mut ProductionLoadedModel); 2] = [
        &|model| model.step_replay.drop_pin_sets(std::slice::from_ref(&pins)),
        &|model| {
            let registry = model.runtime.kernel_registry_mut();
            registry.revoke_kernel(&revoked, "not one of the session's");
        },
    ];
    for dropped in drops {
        for ran in [PerNode, Captured, Replayed] {
            assert_eq!(verified.verify(2, 1), ran);
        }
        dropped(&mut verified.model);
    }
    assert_eq!(verified.verify(2, 1), PerNode);
    assert_eq!(verified.recordings(), 0);
}

/// A request under other pins, on the stores of an earlier one, does not
/// replay what the earlier one's kernels recorded.
#[test]
fn a_verification_pass_under_other_pins_has_its_own_recording() {
    let mut verified = Verified::of(MAX_NEW);
    for ran in [PerNode, Captured, Replayed] {
        assert_eq!(verified.verify(2, 1), ran);
    }
    // A kernel that no decode node binds: only the pin set changes.
    let mut pinned = concat_kernel();
    pinned.id.name = "test.pinned/concat".into();
    pinned.id.conformance_profile = None;
    let kernel = pinned.id.clone();
    let registry = verified.model.runtime.kernel_registry_mut();
    (registry.register_external_advertisement(pinned)).expect("registers");
    registry.pin_kernel(&kernel).expect("pins");
    let stores = verified.model.store_holder(&verified.session);
    verified.next_request(MAX_NEW);
    let lent = verified.model.store_holder(&verified.session);
    assert!(lent == stores, "the pool lends the same stores again");
    for ran in [PerNode, Captured, Replayed] {
        assert_eq!(verified.verify(2, 1), ran);
    }
}

fn concat_kernel() -> KernelAdvertisement {
    crate::reference_cpu::reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.operator.name() == "concat")
        .expect("Reference CPU implements concat")
}

/// The passes of lone sessions and those of groups do not take each other's
/// place.
#[test]
fn passes_of_one_session_and_of_groups_are_kept_beside_each_other() {
    let mut verified = Verified::of(MAX_NEW);
    let mut others = prefilled(&mut verified.model, &["hi", "hey you"], 16);
    let mut together = |verified: &mut Verified| {
        let (ran, ()) = verified.ran(|it| {
            let pass = rows(&mut others);
            it.model.step_decode_together(pass).expect("a pass");
        });
        for session in &mut others {
            let row = session.pending.as_ref().expect("a step").logits.clone();
            let token = greedy_token_from_logits(&row).expect("a token");
            verified.model.step_commit(session, token).expect("commit");
        }
        ran
    };
    assert_eq!(together(&mut verified), PerNode);
    assert_eq!(together(&mut verified), Captured);
    for _ in 0..2 {
        for drafts in [1, 2, 4, 7] {
            verified.verify(drafts, 0);
        }
    }
    assert_eq!(verified.recordings(), 1 + 4);
    assert_eq!(together(&mut verified), Replayed);
    for drafts in [1, 2, 4, 7] {
        assert_eq!(verified.verify(drafts, 0), Replayed, "{drafts} drafts");
    }
}
