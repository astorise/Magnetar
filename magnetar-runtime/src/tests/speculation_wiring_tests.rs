//! Tests for the wiring of `SpeculativeSession` to a [`SpeculationController`]
//! and to any [`DraftSource`] (`verify-speculative-and-mtp-generation`, tasks
//! 2.4 and 3.1). The target and the draft decoder are toy greedy models with
//! explicit KV rows; they check the verification protocol, the KV bookkeeping
//! and the greedy identity with target-only decoding, not a real Component.

use crate::GenerationParameters;
use crate::draft_source::{
    DraftDecoder, DraftModelSource, DraftSource, DraftSourceError, TokenizerIdentity,
};
use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::KvPagePool;
use crate::speculation_control::{FallbackReason, SpeculationController, SpeculationPhase};
use crate::speculative_generation::{
    NgramDraftSource, SpeculationError, SpeculationSettings, SpeculativeSession,
    SpeculativeStepReport, VerifyTarget,
};
use crate::{ModelDigest, TokenId, TokenizerFamily};

const VOCAB: u32 = 32;

fn identity(tag: &[u8]) -> TokenizerIdentity {
    TokenizerIdentity::new(
        ModelDigest::sha256(tag),
        VOCAB,
        TokenizerFamily::new("bpe").unwrap(),
    )
}

/// The target's greedy rule over the whole prefix.
fn target_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in prefix {
        hash ^= u64::from(*token);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

/// A draft model that agrees with the target everywhere.
fn agreeing_next(prefix: &[TokenId]) -> TokenId {
    target_next(prefix)
}

/// A draft model whose first selection is always wrong: the target's choice
/// after the pending token is `target_next(history)`, and this returns one
/// more than that, so the first draft of every step is rejected.
fn shifted_next(prefix: &[TokenId]) -> TokenId {
    (target_next(prefix) + 1) % VOCAB as TokenId
}

/// Target-only greedy generation: the reference output.
fn reference(prompt: &[TokenId], max_new: usize) -> Vec<TokenId> {
    let mut sequence = prompt.to_vec();
    let mut generated = Vec::new();
    while generated.len() < max_new {
        let token = target_next(&sequence);
        generated.push(token);
        sequence.push(token);
    }
    generated
}

/// Draft decoder with in-order rows, so the tests can read what it holds.
struct ToyDecoder {
    identity: TokenizerIdentity,
    next: fn(&[TokenId]) -> TokenId,
    /// The token fed at each position: `rows[p]` is the row written at `p`.
    rows: Vec<TokenId>,
}

impl DraftDecoder for ToyDecoder {
    fn tokenizer_identity(&self) -> TokenizerIdentity {
        self.identity.clone()
    }

    fn decode_greedy(&mut self, position: usize, token: TokenId) -> Result<TokenId, String> {
        if position != self.rows.len() {
            return Err(format!(
                "row {position} fed while the decoder holds {}",
                self.rows.len()
            ));
        }
        self.rows.push(token);
        Ok((self.next)(&self.rows))
    }

    fn truncate_rows(&mut self, rows: usize) -> Result<(), String> {
        self.rows.truncate(rows);
        Ok(())
    }
}

/// Toy target with the verification protocol. `committed` holds the prompt and
/// every committed input row, so its length must equal the session's
/// committed row count after every step.
struct ToyTarget {
    committed: Vec<TokenId>,
    last_input: Vec<TokenId>,
}

impl ToyTarget {
    fn new() -> Self {
        Self {
            committed: Vec::new(),
            last_input: Vec::new(),
        }
    }
}

impl VerifyTarget for ToyTarget {
    fn prefill_greedy(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        self.committed = prompt.to_vec();
        Ok(target_next(&self.committed))
    }

    fn verify_greedy(
        &mut self,
        committed_rows: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<TokenId>, String> {
        if committed_rows != self.committed.len() {
            return Err("verification starts at a row that is not committed".into());
        }
        let mut sequence = self.committed.clone();
        let mut selections = Vec::with_capacity(tokens.len());
        for token in tokens {
            sequence.push(*token);
            selections.push(target_next(&sequence));
        }
        self.last_input = tokens.to_vec();
        Ok(selections)
    }

    fn commit_verified(&mut self, accepted: &[TokenId], _next: TokenId) -> Result<(), String> {
        if self.last_input.len() < accepted.len() + 1 {
            return Err("commit without a matching verification".into());
        }
        self.committed
            .extend_from_slice(&self.last_input[..accepted.len() + 1]);
        self.last_input.clear();
        Ok(())
    }
}

fn greedy() -> GenerationParameters {
    GenerationParameters {
        greedy: true,
        sampling_enabled: false,
        ..GenerationParameters::default()
    }
}

fn settings() -> SpeculationSettings {
    SpeculationSettings {
        enabled: true,
        max_draft_tokens: 4,
        ..SpeculationSettings::default()
    }
}

fn start(prompt: &[TokenId], max_new: usize) -> SpeculativeSession {
    SpeculativeSession::new(prompt, settings(), &greedy(), max_new, vec![]).unwrap()
}

fn draft_model(
    next: fn(&[TokenId]) -> TokenId,
    target: &TokenizerIdentity,
) -> DraftModelSource<ToyDecoder> {
    DraftModelSource::new(
        ToyDecoder {
            identity: target.clone(),
            next,
            rows: Vec::new(),
        },
        target,
        KvPagePool::new_ledger(4, 256).unwrap(),
        KvCacheId::new("draft-request").unwrap(),
    )
    .unwrap()
}

/// Checks the KV bookkeeping after one step. The target holds exactly the
/// committed rows. The draft ledger and decoder agree and never run ahead of
/// the target. After a step that drafted, the draft KV holds the accepted
/// prefix, and exactly so whenever a draft was rejected.
fn check_kv(
    source: &DraftModelSource<ToyDecoder>,
    target: &ToyTarget,
    session: &SpeculativeSession,
    report: &SpeculativeStepReport,
) {
    assert_eq!(
        target.committed.len(),
        session.committed_rows(),
        "target commits exactly the session's rows"
    );
    let rows = source.rows().unwrap();
    assert_eq!(
        rows,
        source.decoder().rows.len(),
        "ledger and decoder agree"
    );
    assert!(
        rows <= session.committed_rows(),
        "draft KV never runs ahead of the committed prefix"
    );
    if report.drafted > 0 {
        // The proposal feeds the history and k - 1 drafts, so after a full
        // accept the row of the last accepted draft is still unfed. The next
        // proposal feeds it, so the draft KV is at most one row short.
        assert!(
            rows + 1 >= session.committed_rows(),
            "the draft KV holds the accepted prefix, at most one row short"
        );
        if report.accepted < report.drafted {
            assert_eq!(
                rows,
                session.committed_rows(),
                "a rejected draft leaves the draft KV exactly on the accepted prefix"
            );
        }
    }
}

/// Drives one request step by step, checking KV after every step, and returns
/// the output with the per-step reports.
fn drive_checked(
    prompt: &[TokenId],
    max_new: usize,
    source: &mut DraftModelSource<ToyDecoder>,
    session: &mut SpeculativeSession,
    target: &mut ToyTarget,
) -> Vec<SpeculativeStepReport> {
    session.prefill(target).unwrap();
    let mut reports = Vec::new();
    while session.finish_reason().is_none() {
        let report = session.step_with_source(target, source).unwrap();
        check_kv(source, target, session, &report);
        reports.push(report);
    }
    assert_eq!(session.generated(), reference(prompt, max_new).as_slice());
    reports
}

#[test]
fn ngram_source_through_step_with_source_matches_the_step_path() {
    let prompt = [3u32, 7, 3, 7, 3, 7, 1];
    let drafter = NgramDraftSource::new(3).unwrap();

    let mut by_step = ToyTarget::new();
    let mut session_a = start(&prompt, 24);
    session_a.prefill(&mut by_step).unwrap();
    while session_a.finish_reason().is_none() {
        session_a.step(&mut by_step, &drafter).unwrap();
    }

    let mut by_source = ToyTarget::new();
    let mut session_b = start(&prompt, 24);
    session_b.prefill(&mut by_source).unwrap();
    let mut source = drafter;
    while session_b.finish_reason().is_none() {
        session_b
            .step_with_source(&mut by_source, &mut source)
            .unwrap();
    }

    assert_eq!(session_a.generated(), session_b.generated());
    assert_eq!(session_a.stats(), session_b.stats());
    assert_eq!(session_b.generated(), reference(&prompt, 24).as_slice());
}

#[test]
fn all_accepted_draft_model_steps_commit_the_whole_draft_and_stay_greedy() {
    let target_id = identity(b"tok-a");
    let prompt = [1u32, 2, 3];
    let mut source = draft_model(agreeing_next, &target_id);
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 30);
    let reports = drive_checked(&prompt, 30, &mut source, &mut session, &mut target);

    let drafting: Vec<_> = reports.iter().filter(|report| report.drafted > 0).collect();
    assert!(!drafting.is_empty(), "the draft model proposed drafts");
    for report in &drafting {
        assert_eq!(report.accepted, report.drafted, "every draft accepted");
        assert_eq!(report.emitted.len(), report.accepted + 1);
    }
}

#[test]
fn all_rejected_draft_model_steps_commit_only_the_pending_row_and_stay_greedy() {
    let target_id = identity(b"tok-a");
    let prompt = [5u32, 5, 2];
    let mut source = draft_model(shifted_next, &target_id);
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 30);
    let reports = drive_checked(&prompt, 30, &mut source, &mut session, &mut target);

    let drafting: Vec<_> = reports.iter().filter(|report| report.drafted > 0).collect();
    assert!(!drafting.is_empty(), "the draft model proposed drafts");
    for report in &drafting {
        assert_eq!(report.accepted, 0, "every draft rejected");
        assert_eq!(
            report.emitted.len(),
            1,
            "only the target's correction is emitted"
        );
    }
}

#[test]
fn mixed_acceptance_keeps_kv_on_the_accepted_prefix_and_output_greedy() {
    // The draft model disagrees on some positions, so steps accept a prefix
    // of the draft and then take the target's correction.
    fn sometimes_next(prefix: &[TokenId]) -> TokenId {
        if prefix.len().is_multiple_of(3) {
            shifted_next(prefix)
        } else {
            target_next(prefix)
        }
    }
    let target_id = identity(b"tok-a");
    let prompt = [9u32, 0, 13, 2, 9];
    let mut source = draft_model(sometimes_next, &target_id);
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 40);
    let reports = drive_checked(&prompt, 40, &mut source, &mut session, &mut target);
    assert!(reports.iter().any(|report| report.drafted > 0));
    assert!(
        reports
            .iter()
            .any(|report| report.accepted > 0 && report.accepted < report.drafted),
        "some step accepted a strict prefix of its draft"
    );
    // Without an end-of-sequence token, every step emits its accepted drafts
    // and the target's correction, and the drafts never run past the budget.
    for report in &reports {
        assert!(report.accepted <= report.drafted);
        assert_eq!(report.emitted.len(), report.accepted + 1);
    }
}

#[test]
fn usage_reports_the_drafted_and_accepted_counts_of_the_steps() {
    let target_id = identity(b"tok-a");
    let prompt = [1u32, 2, 3, 4];
    let mut source = draft_model(sometimes_disagrees, &target_id);
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 26);
    let reports = drive_checked(&prompt, 26, &mut source, &mut session, &mut target);

    let stats = session.stats();
    let drafted: u64 = reports.iter().map(|r| r.drafted as u64).sum();
    let accepted: u64 = reports.iter().map(|r| r.accepted as u64).sum();
    assert_eq!(stats.steps, reports.len() as u64);
    assert_eq!(stats.drafted_tokens, drafted);
    assert_eq!(stats.accepted_tokens, accepted);
    assert_eq!(stats.generated_tokens, 26);
    assert_eq!(
        stats.target_only_steps,
        reports.iter().filter(|r| r.drafted == 0).count() as u64
    );

    // The same counts reach usage through the run-to-completion path.
    let mut run_source = draft_model(sometimes_disagrees, &target_id);
    let output = start(&prompt, 26)
        .run_with_source(&mut ToyTarget::new(), &mut run_source)
        .unwrap();
    let usage = output.usage(prompt.len());
    assert_eq!(usage.generated_tokens, 26);
    assert_eq!(usage.speculation, Some(output.stats));
    assert!(output.stats.accepted_tokens <= output.stats.drafted_tokens);
    assert_eq!(output.generated_token_ids, reference(&prompt, 26));
}

fn sometimes_disagrees(prefix: &[TokenId]) -> TokenId {
    if prefix.len() % 4 == 1 {
        shifted_next(prefix)
    } else {
        target_next(prefix)
    }
}

#[test]
fn controller_replaces_the_inline_rule_and_moves_by_rungs() {
    let target_id = identity(b"tok-a");
    let prompt = [1u32, 2, 3];
    let mut source = draft_model(shifted_next, &target_id);
    let mut target = ToyTarget::new();
    // A zero minimum never falls back, so only the ladder acts. From the top
    // rung (4), one fully rejected step moves to rung 2. The inline rule would
    // have moved to 3.
    let controller = SpeculationController::new(4, 0.0, 8).unwrap();
    let mut session = start(&prompt, 30).with_controller(controller).unwrap();
    session.prefill(&mut target).unwrap();
    assert_eq!(session.draft_length(), 4);
    let report = session.step_with_source(&mut target, &mut source).unwrap();
    assert_eq!(report.drafted, 4);
    assert_eq!(report.accepted, 0);
    assert_eq!(session.draft_length(), 2);
    assert_eq!(
        session.controller().unwrap().draft_length(),
        session.draft_length(),
        "the session draft length is the controller's"
    );
    assert_eq!(
        session.controller().unwrap().phase(),
        SpeculationPhase::Speculating
    );
}

#[test]
fn controller_falls_back_to_target_only_mid_request_and_output_stays_greedy() {
    let target_id = identity(b"tok-a");
    let prompt = [8u32, 1, 8];
    let mut source = draft_model(shifted_next, &target_id);
    let mut target = ToyTarget::new();
    // Window of two steps with a high minimum: two rejected steps fall back.
    let controller = SpeculationController::new(4, 0.9, 2).unwrap();
    let mut session = start(&prompt, 30).with_controller(controller).unwrap();
    session.prefill(&mut target).unwrap();

    let mut drafted_per_step = Vec::new();
    while session.finish_reason().is_none() {
        let report = session.step_with_source(&mut target, &mut source).unwrap();
        check_kv(&source, &target, &session, &report);
        drafted_per_step.push(report.drafted);
    }

    assert_eq!(session.generated(), reference(&prompt, 30).as_slice());
    let first_target_only = drafted_per_step
        .iter()
        .position(|&drafted| drafted == 0)
        .expect("the request fell back to target-only");
    assert!(first_target_only >= 2, "fallback waits for a full window");
    assert!(
        drafted_per_step[..first_target_only].iter().all(|&d| d > 0),
        "speculation ran before the fallback"
    );
    assert!(
        drafted_per_step[first_target_only..]
            .iter()
            .all(|&d| d == 0),
        "no draft is proposed after the fallback"
    );
    assert_eq!(
        session.controller().unwrap().phase(),
        SpeculationPhase::TargetOnly(FallbackReason::LowAcceptance)
    );
    assert!(session.stats().target_only_steps > 0);
}

#[test]
fn finished_session_does_not_feed_the_draft_source() {
    let target_id = identity(b"tok-a");
    let prompt = [4u32, 4];
    let mut source = draft_model(agreeing_next, &target_id);
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 10);
    session.prefill(&mut target).unwrap();
    while session.finish_reason().is_none() {
        session.step_with_source(&mut target, &mut source).unwrap();
    }
    let rows_before = source.rows().unwrap();
    let decoder_rows_before = source.decoder().rows.len();
    let report = session.step_with_source(&mut target, &mut source).unwrap();
    assert_eq!(report.drafted, 0);
    assert_eq!(source.rows().unwrap(), rows_before);
    assert_eq!(source.decoder().rows.len(), decoder_rows_before);
}

/// A draft source that always fails, to check that its error surfaces and
/// leaves the session's state as it was.
struct FailingSource;

impl DraftSource for FailingSource {
    fn propose(
        &mut self,
        _history: &[TokenId],
        _k: usize,
    ) -> Result<Vec<TokenId>, DraftSourceError> {
        Err(DraftSourceError::Decoder {
            message: "boom".into(),
        })
    }
}

#[test]
fn failing_draft_source_surfaces_as_a_draft_error_and_leaves_the_session_unchanged() {
    let prompt = [2u32, 6, 2];
    let mut target = ToyTarget::new();
    let mut session = start(&prompt, 12);
    session.prefill(&mut target).unwrap();
    let generated_before = session.generated().to_vec();
    let pending_before = session.pending();
    let rows_before = session.committed_rows();

    let error = session
        .step_with_source(&mut target, &mut FailingSource)
        .unwrap_err();
    assert!(matches!(error, SpeculationError::Draft { ref message } if message.contains("boom")));
    assert_eq!(session.generated(), generated_before.as_slice());
    assert_eq!(session.pending(), pending_before);
    assert_eq!(session.committed_rows(), rows_before);
    assert_eq!(
        target.committed.len(),
        rows_before,
        "target committed nothing"
    );
}

#[test]
fn boxed_draft_model_runs_end_to_end_and_a_mismatched_tokenizer_never_binds() {
    let target_id = identity(b"tok-a");
    // A decoder with another tokenizer is refused before any session sees it.
    let mismatched = DraftModelSource::new(
        ToyDecoder {
            identity: identity(b"tok-b"),
            next: agreeing_next,
            rows: Vec::new(),
        },
        &target_id,
        KvPagePool::new_ledger(4, 256).unwrap(),
        KvCacheId::new("draft-request").unwrap(),
    );
    assert!(matches!(
        mismatched,
        Err(DraftSourceError::TokenizerMismatch { .. })
    ));

    let prompt = [1u32, 9, 1, 9];
    let mut boxed: Box<dyn DraftSource> = Box::new(draft_model(agreeing_next, &target_id));
    let mut target = ToyTarget::new();
    let output = start(&prompt, 20)
        .run_with_source(&mut target, &mut *boxed)
        .unwrap();
    assert_eq!(output.generated_token_ids, reference(&prompt, 20));
    assert!(output.stats.accepted_tokens > 0);
}

#[test]
fn controller_bound_above_the_session_bound_is_refused() {
    let controller = SpeculationController::new(7, 0.25, 8).unwrap();
    let result = start(&[1u32, 2], 8).with_controller(controller);
    assert!(matches!(
        result,
        Err(SpeculationError::SettingsInvalid { .. })
    ));
}

#[test]
fn a_disabled_session_stays_target_only_after_every_controller_update() {
    let target_id = identity(b"tok-a");
    let prompt = [8u32, 1, 8];
    let mut source = draft_model(agreeing_next, &target_id);
    let mut target = ToyTarget::new();
    let disabled = SpeculationSettings {
        enabled: false,
        max_draft_tokens: 4,
        ..SpeculationSettings::default()
    };
    let controller = SpeculationController::new(4, 0.0, 2).unwrap();
    let mut session = SpeculativeSession::new(&prompt, disabled, &greedy(), 12, vec![])
        .unwrap()
        .with_controller(controller)
        .unwrap();
    session.prefill(&mut target).unwrap();

    while session.finish_reason().is_none() {
        let report = session.step_with_source(&mut target, &mut source).unwrap();
        assert_eq!(report.drafted, 0, "a disabled session never drafts");
    }
    assert_eq!(session.generated(), reference(&prompt, 12).as_slice());
}
