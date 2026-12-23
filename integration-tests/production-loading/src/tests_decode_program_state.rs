//! Decode programs (`compile-decode-programs-at-load`) on models with
//! recurrent state: the tiny `qwen4_exp` checkpoints on a Provider that holds
//! every value, as a Device does.
//!
//! Each test drives the same step session twice, with programs and with every
//! step run per node, and compares bit for bit the logits of each step and the
//! recurrent state it stages, which the accepted token commits as it is. The
//! same Kernels run in the same order, so there is no tolerance to grant.

use crate::logit_comparison::{Format, load_checkpoint};
use magnetar_integration_resident_provider::{ResidentProbe, ResidentReferenceCpuProvider};
use magnetar_runtime::{FirstNativeStepSession, ProductionLoadedModel, PromptInput, TokenId};
use std::{collections::BTreeMap, sync::Arc};

/// A tiny checkpoint: its family's directory, its own, its format and the
/// family its loader declares.
type Checkpoint = (&'static str, &'static str, Format, &'static str);

const DENSE: Checkpoint = ("qwen4_exp", "dense", Format::HuggingFace, "qwen4_exp_text");
const SIGMOID: Checkpoint = (
    "qwen4_exp",
    "sigmoid",
    Format::HuggingFace,
    "qwen4_exp_text",
);
/// With an n-gram table, whose context and history are recurrent states too.
const GGUF: Checkpoint = ("qwen4_exp", "gguf", Format::Gguf, "qwen4exp");
/// Recurrent state beside KV stores written in place, which a verification
/// pass needs.
const QWEN3_5: Checkpoint = ("qwen3_5", "hybrid", Format::HuggingFace, "qwen3_5_text");

/// What a step gave: its logits' bits, and the bits of each recurrent state it
/// staged, by the state's name in the graph.
#[derive(Debug, PartialEq)]
struct Step {
    logits: Vec<u32>,
    states: BTreeMap<String, Vec<u32>>,
}

struct Harness {
    model: ProductionLoadedModel,
    provider: Arc<ResidentReferenceCpuProvider>,
    probe: Arc<ResidentProbe>,
    prompt: Vec<TokenId>,
}

/// One session and the token each of its steps ends with.
struct Session {
    session: FirstNativeStepSession,
    next: TokenId,
    steps: Vec<Step>,
}

impl Harness {
    fn new((directory, variant, format, family): Checkpoint, programs: bool) -> Self {
        let provider = Arc::new(ResidentReferenceCpuProvider::new());
        let probe = provider.probe();
        let (mut model, reference) =
            load_checkpoint(provider.clone(), directory, variant, format, family, None);
        model.set_decode_program(programs);
        probe.record_states();
        Self {
            model,
            provider,
            probe,
            prompt: reference.prompt_token_ids,
        }
    }

    /// The programs built, the steps they replayed and the programs
    /// invalidated so far.
    fn programs(&self) -> (u64, u64, u64) {
        let stats = self.model.decode_program_stats();
        assert_eq!(stats.declined, 0, "{stats:?}");
        (stats.built, stats.replayed, stats.invalidated)
    }

    fn step(&self, logits: &[f32]) -> Step {
        let states = self
            .probe
            .take_staged_states()
            .into_iter()
            .map(|(resource, bits)| (state_name(&resource), bits))
            .collect();
        Step {
            logits: logits.iter().map(|value| value.to_bits()).collect(),
            states,
        }
    }

    /// A session over the first `rows` tokens of the checkpoint's prompt.
    fn start(&mut self, rows: usize) -> Session {
        let prompt = PromptInput::TokenIds(self.prompt[..rows].to_vec());
        let mut session = self
            .model
            .begin_step_session(prompt, 16)
            .expect("session begins");
        let logits = self.model.step_prefill(&mut session).expect("prefill");
        let step = self.step(&logits);
        Session {
            session,
            next: argmax(&logits),
            steps: vec![step],
        }
    }

    /// `count` more greedy steps.
    fn decode(&mut self, session: &mut Session, count: usize) {
        for _ in 0..count {
            self.model
                .step_commit(&mut session.session, session.next)
                .expect("commit");
            self.retry(session);
        }
    }

    /// The step after the last committed token.
    fn retry(&mut self, session: &mut Session) {
        let logits = self
            .model
            .step_decode(&mut session.session)
            .expect("decode step");
        session.next = argmax(&logits);
        let step = self.step(&logits);
        session.steps.push(step);
    }
}

/// `recurrent.{cache}.{state}.gen{n}` without what differs from one session
/// and one step to the next.
fn state_name(resource: &str) -> String {
    let mut parts = resource.splitn(3, '.');
    let name = parts.nth(2).expect("recurrent.{cache}.{state}");
    name.rsplit_once('.').expect("a generation").0.to_string()
}

fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as TokenId
}

#[test]
fn replayed_steps_give_the_per_node_logits_and_state_bit_for_bit() {
    for checkpoint in [DENSE, SIGMOID, GGUF, QWEN3_5] {
        let run = |programs| {
            let mut harness = Harness::new(checkpoint, programs);
            let rows = harness.prompt.len();
            let mut session = harness.start(rows);
            harness.decode(&mut session, 8);
            (session.steps, harness.programs())
        };
        let (per_node, off) = run(false);
        let (replayed, on) = run(true);
        assert_eq!(off, (0, 0, 0), "{checkpoint:?}");
        assert_eq!(on, (1, 6, 0), "{checkpoint:?}");
        // Each state changes from one step to the next: equal states are not
        // equal for having stayed as they were.
        for steps in per_node.windows(2) {
            assert!(!steps[0].states.is_empty(), "{checkpoint:?}");
            assert!(steps[0].states.keys().eq(steps[1].states.keys()));
            for (name, state) in &steps[0].states {
                assert_ne!(state, &steps[1].states[name], "{checkpoint:?}: {name}");
            }
        }
        assert_eq!(replayed, per_node, "{checkpoint:?}");
    }
}

/// Where a step is made to fail.
#[derive(Clone, Copy, Debug)]
enum Failure {
    /// At its nth Kernel submission.
    Submission(u64),
    /// At the nth of its recurrent states to be staged, after every Kernel.
    StateCopy(u64),
}

/// Five steps, a sixth that fails, its retry and three more.
fn steps_around_a_failure(
    checkpoint: Checkpoint,
    programs: bool,
    failure: Option<Failure>,
) -> Vec<Step> {
    let mut harness = Harness::new(checkpoint, programs);
    let rows = harness.prompt.len();
    let mut session = harness.start(rows);
    harness.decode(&mut session, 5);
    harness
        .model
        .step_commit(&mut session.session, session.next)
        .expect("commit");
    if let Some(failure) = failure {
        match failure {
            Failure::Submission(count) => harness.probe.fail_submission_in(count),
            Failure::StateCopy(count) => harness.probe.fail_state_copy_in(count),
        }
        harness
            .model
            .step_decode(&mut session.session)
            .expect_err("the step fails");
        assert!(!harness.probe.failure_is_pending(), "{failure:?}");
        // What the failed attempt copied is not a step's: none of it is kept.
        for (resource, _) in harness.probe.take_staged_states() {
            assert!(!harness.provider.holds(&resource), "{resource} is kept");
        }
    }
    harness.retry(&mut session);
    harness.decode(&mut session, 3);
    session.steps
}

/// An attempt that fails, early, late, or once part of its recurrent state is
/// staged, leaves the committed state as it was: its retry and the steps after
/// it are those of a session where nothing failed.
#[test]
fn a_failed_attempt_leaves_the_committed_recurrent_state_untouched() {
    for checkpoint in [DENSE, QWEN3_5] {
        let reference = steps_around_a_failure(checkpoint, false, None);
        let states = reference[1].states.len() as u64;
        assert!(states > 1, "a step stages several states: {states}");
        for programs in [true, false] {
            for failure in [
                Failure::Submission(1),
                Failure::Submission(20),
                Failure::StateCopy(1),
                Failure::StateCopy(2),
                Failure::StateCopy(states),
            ] {
                assert!(
                    steps_around_a_failure(checkpoint, programs, Some(failure)) == reference,
                    "{checkpoint:?}, programs {programs}, {failure:?}: \
                     a step after the failure differs"
                );
            }
        }
    }
}

/// A verification pass that rejects drafts, between replayed steps: the
/// program goes on from the accepted frontier, not from the rejected rows.
#[test]
fn rejected_drafts_between_replayed_steps_leave_the_accepted_state() {
    for accepted in [0, 1] {
        let run = |programs| {
            let mut harness = Harness::new(QWEN3_5, programs);
            let rows = harness.prompt.len();
            let mut session = harness.start(rows);
            harness.decode(&mut session, 5);
            harness
                .model
                .step_commit(&mut session.session, session.next)
                .expect("commit");
            let drafts = [3, 5];
            let rows = harness
                .model
                .step_verify(&mut session.session, &drafts)
                .expect("verify");
            let next = argmax(&rows[accepted]);
            harness
                .model
                .step_commit_verified(&mut session.session, accepted, next)
                .expect("commit verified");
            harness.probe.take_staged_states();
            harness.retry(&mut session);
            harness.decode(&mut session, 3);
            (session.steps, harness.programs())
        };
        let (per_node, _) = run(false);
        let (replayed, programs) = run(true);
        assert_eq!(programs, (1, 7, 0), "accepted {accepted}");
        assert_eq!(replayed, per_node, "accepted {accepted}");
    }
}

/// Two sessions of one model whose steps alternate: each replays its own
/// program on its own state. Cancelling the first with a step pending changes
/// nothing for the second, nor for a session begun afterwards.
#[test]
fn sessions_that_alternate_or_follow_a_cancelled_one_keep_their_own_state() {
    let alone = |rows: usize, count| {
        let mut harness = Harness::new(DENSE, false);
        let mut session = harness.start(rows);
        harness.decode(&mut session, count);
        session.steps
    };
    let mut harness = Harness::new(DENSE, true);
    let rows = harness.prompt.len();
    let mut first = harness.start(rows);
    let mut second = harness.start(rows - 3);
    for _ in 0..6 {
        harness.decode(&mut first, 1);
        harness.decode(&mut second, 1);
    }
    assert_eq!(harness.programs(), (2, 8, 0));
    assert_eq!(first.steps, alone(rows, 6));

    harness
        .model
        .step_cancel(&mut first.session)
        .expect("cancel with a step pending");
    harness.decode(&mut second, 2);
    assert_eq!(second.steps, alone(rows - 3, 8));
    let mut third = harness.start(rows);
    harness.decode(&mut third, 6);
    assert_eq!(harness.programs(), (3, 14, 0));
    assert_eq!(third.steps, first.steps);
}
