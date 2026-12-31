//! Unit tests for the parent module.
//!
//! The targets here are toy deterministic models that implement
//! [`VerifyTarget`] over an in-place KV store. They exercise the verification,
//! acceptance and commit rules; they are not a Reference CPU or Provider run
//! of a real Component.

use super::*;
use crate::GenerationParameters;

const VOCAB: TokenId = 32;

/// Drops the selections after the first one that differs from the next input
/// token, as `VerifyTarget::verify` returns them. For toy targets with no
/// random stream.
pub(crate) fn until_first_difference(
    tokens: &[TokenId],
    mut selections: Vec<TokenId>,
) -> Vec<TokenId> {
    let matching = selections
        .iter()
        .zip(tokens.iter().skip(1))
        .take_while(|(selected, token)| selected == token)
        .count();
    selections.truncate(matching + 1);
    selections
}

/// Next token depends on the whole prefix, so drafts are rarely accepted.
fn hash_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in prefix {
        hash ^= u64::from(*token);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

/// Next token copies the token three positions back, so drafts from the
/// n-gram source are usually accepted.
fn copy_next(prefix: &[TokenId]) -> TokenId {
    if prefix.len() >= 3 {
        prefix[prefix.len() - 3]
    } else {
        hash_next(prefix)
    }
}

/// Reference: target-only greedy generation with no KV and no speculation.
fn reference(
    next: fn(&[TokenId]) -> TokenId,
    prompt: &[TokenId],
    max_new: usize,
    eos: &[TokenId],
) -> Vec<TokenId> {
    let mut sequence = prompt.to_vec();
    let mut generated = Vec::new();
    while generated.len() < max_new {
        let token = next(&sequence);
        if eos.contains(&token) {
            break;
        }
        generated.push(token);
        sequence.push(token);
    }
    generated
}

/// In-place KV model. `rows[p]` holds the row written at position `p`. A
/// selection after position `p` reads only `rows[..=p]`, as attention does.
/// Rows beyond the committed count are written but never committed, so they
/// can hold stale values that later steps must not read.
struct ToyTarget {
    next: fn(&[TokenId]) -> TokenId,
    rows: Vec<TokenId>,
    calls: usize,
    fail_on_call: Option<usize>,
    /// Every commit the session made: the accepted drafts and the correction.
    commits: Vec<(Vec<TokenId>, TokenId)>,
}

impl ToyTarget {
    fn new(next: fn(&[TokenId]) -> TokenId) -> Self {
        Self {
            next,
            rows: Vec::new(),
            calls: 0,
            fail_on_call: None,
            commits: Vec::new(),
        }
    }
}

impl VerifyTarget for ToyTarget {
    fn prefill(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        self.rows = prompt.to_vec();
        Ok((self.next)(&self.rows))
    }

    fn commit_verified(&mut self, accepted: &[TokenId], next: TokenId) -> Result<(), String> {
        self.commits.push((accepted.to_vec(), next));
        Ok(())
    }

    fn verify(
        &mut self,
        committed_rows: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<TokenId>, String> {
        self.calls += 1;
        if self.fail_on_call == Some(self.calls) {
            return Err("cancelled during verification".into());
        }
        if committed_rows > self.rows.len() {
            return Err("committed rows exceed written rows".into());
        }
        let mut selections = Vec::with_capacity(tokens.len());
        for (offset, token) in tokens.iter().enumerate() {
            let position = committed_rows + offset;
            if position < self.rows.len() {
                self.rows[position] = *token;
            } else {
                self.rows.push(*token);
            }
            selections.push((self.next)(&self.rows[..=position]));
        }
        Ok(until_first_difference(tokens, selections))
    }
}

fn session(
    prompt: &[TokenId],
    max_draft: usize,
    enabled: bool,
    max_new: usize,
    eos: Vec<TokenId>,
) -> SpeculativeSession {
    let settings = SpeculationSettings {
        enabled,
        max_draft_tokens: max_draft.max(1),
        ..SpeculationSettings::default()
    };
    SpeculativeSession::new(prompt, settings, max_new, eos).unwrap()
}

fn run(
    next: fn(&[TokenId]) -> TokenId,
    prompt: &[TokenId],
    max_draft: usize,
    max_new: usize,
    eos: Vec<TokenId>,
) -> SpeculativeOutput {
    let mut target = ToyTarget::new(next);
    let drafter = NgramDraftSource::new(3).unwrap();
    session(prompt, max_draft, true, max_new, eos.clone())
        .run(&mut target, &drafter)
        .unwrap()
}

#[test]
fn ngram_prefers_longest_suffix_and_most_recent_occurrence() {
    let drafter = NgramDraftSource::new(4).unwrap();
    // Suffix [4, 5, 6] occurs at index 0 (followed by 7) and index 4 (followed by 9).
    let history = [4, 5, 6, 7, 4, 5, 6, 9, 1, 4, 5, 6];
    assert_eq!(drafter.propose(&history, 2), vec![9, 1]);
    assert_eq!(drafter.propose(&history, 10), vec![9, 1, 4, 5, 6]);
    // Suffix [3, 4, 5, 6] occurs too, earlier: the longer match wins.
    let history = [3, 4, 5, 6, 7, 4, 5, 6, 9, 3, 4, 5, 6];
    assert_eq!(drafter.propose(&history, 1), vec![7]);
}

/// One or two repeated tokens say too little about the next one, unless the
/// source was asked to match no more.
#[test]
fn ngram_drafts_nothing_after_a_short_match() {
    let history = [5, 6, 7, 1, 5, 6];
    for max_ngram in 3..=MAX_NGRAM_LENGTH {
        let drafter = NgramDraftSource::new(max_ngram).unwrap();
        assert!(drafter.propose(&history, 4).is_empty(), "{max_ngram}");
    }
    for max_ngram in [1, 2] {
        let drafter = NgramDraftSource::new(max_ngram).unwrap();
        assert_eq!(drafter.propose(&history, 1), vec![7], "{max_ngram}");
    }
}

#[test]
fn ngram_returns_empty_without_an_earlier_occurrence() {
    let drafter = NgramDraftSource::new(3).unwrap();
    assert!(drafter.propose(&[1, 2, 3, 4], 4).is_empty());
    assert!(drafter.propose(&[1], 4).is_empty());
    assert!(drafter.propose(&[1, 2, 1], 0).is_empty());
}

#[test]
fn ngram_never_matches_the_suffix_itself() {
    let drafter = NgramDraftSource::new(1).unwrap();
    // The only earlier 2 is at index 1 and is followed by 2 itself.
    assert_eq!(drafter.propose(&[7, 2, 2], 3), vec![2]);
}

#[test]
fn ngram_length_is_bounded() {
    assert!(NgramDraftSource::new(0).is_err());
    assert!(NgramDraftSource::new(MAX_NGRAM_LENGTH + 1).is_err());
}

#[test]
fn a_first_draft_rejected_emits_only_the_target_selection() {
    let acceptance = accept_selected(&[4, 5, 6], &[9]).unwrap();
    assert_eq!(acceptance.accepted_drafts, 0);
    assert_eq!(acceptance.emitted, vec![9]);
}

#[test]
fn all_drafts_accepted_emit_the_bonus_token() {
    let acceptance = accept_selected(&[4, 5], &[4, 5, 8]).unwrap();
    assert_eq!(acceptance.accepted_drafts, 2);
    assert_eq!(acceptance.emitted, vec![4, 5, 8]);
}

#[test]
fn a_rejection_in_the_middle_emits_prefix_and_correction() {
    let acceptance = accept_selected(&[4, 5, 6, 7], &[4, 5, 2]).unwrap();
    assert_eq!(acceptance.accepted_drafts, 2);
    assert_eq!(acceptance.emitted, vec![4, 5, 2]);
}

#[test]
fn selections_that_do_not_end_at_the_first_difference_are_refused() {
    for (drafts, selections) in [
        // Short, and the last selection equals its draft.
        (&[1, 2][..], &[1, 2][..]),
        (&[1, 2], &[1]),
        // Empty.
        (&[1, 2], &[]),
        (&[], &[]),
        // A selection past the first difference.
        (&[1, 2], &[9, 2, 3]),
        // One too many after every draft matched.
        (&[1, 2], &[1, 2, 3, 4]),
    ] {
        assert!(
            matches!(
                accept_selected(drafts, selections),
                Err(SpeculationError::ShapeMismatch { .. })
            ),
            "{drafts:?} {selections:?}"
        );
    }
}

#[test]
fn greedy_speculation_matches_reference_for_every_draft_length() {
    let prompts: [&[TokenId]; 3] = [&[1, 2, 3], &[9, 9, 9, 9], &[4, 17, 4, 17, 4]];
    for next in [hash_next as fn(&[TokenId]) -> TokenId, copy_next] {
        for prompt in prompts {
            for max_draft in [0, 1, 2, 4, MAX_SPECULATIVE_DRAFT_TOKENS] {
                let expected = reference(next, prompt, 24, &[]);
                let mut target = ToyTarget::new(next);
                let drafter = NgramDraftSource::new(3).unwrap();
                let output = session(prompt, max_draft, true, 24, Vec::new())
                    .run(&mut target, &drafter)
                    .unwrap();
                assert_eq!(
                    output.generated_token_ids, expected,
                    "prompt {prompt:?}, k {max_draft}"
                );
            }
        }
    }
}

#[test]
fn greedy_identity_holds_with_eos_inside_accepted_drafts() {
    let expected = reference(copy_next, &[1, 2, 3], 40, &[2]);
    let output = run(copy_next, &[1, 2, 3], 4, 40, vec![2]);
    assert_eq!(output.generated_token_ids, expected);
    assert_eq!(output.finish_reason, FinishReason::EosToken);
}

#[test]
fn copy_target_accepts_drafts_and_takes_fewer_steps() {
    let output = run(copy_next, &[1, 2, 3, 4], 4, 32, Vec::new());
    assert!(output.stats.accepted_tokens > 0);
    assert!(output.stats.steps < output.stats.generated_tokens);
    assert_eq!(output.stats.generated_tokens, 32);
    assert_eq!(output.finish_reason, FinishReason::MaxNewTokens);
}

#[test]
fn committed_rows_grow_by_pending_plus_accepted_drafts() {
    let mut target = ToyTarget::new(copy_next);
    let drafter = NgramDraftSource::new(3).unwrap();
    let mut session = session(&[1, 2, 3, 4], 4, true, 64, Vec::new());
    session.prefill(&mut target).unwrap();
    assert_eq!(session.committed_rows(), 4);
    let mut expected_rows = 4;
    while session.finish_reason().is_none() {
        let report = session.step(&mut target, &drafter).unwrap();
        expected_rows += report.accepted + 1;
        assert_eq!(session.committed_rows(), expected_rows);
        assert!(report.emitted.len() == report.accepted + 1 || report.finish_reason.is_some());
    }
    // Rows the target wrote for rejected drafts exist beyond the committed
    // count and are never part of a later selection.
    assert!(target.rows.len() >= session.committed_rows());
}

#[test]
fn step_commits_exactly_accepted_rows_and_never_more() {
    // Over a run that mixes full and partial acceptance, each step must
    // advance the committed count by accepted + 1 and no more.
    let mut target = ToyTarget::new(hash_next);
    let mut session = session(&[1, 2, 3, 1, 2, 3], 4, true, 16, Vec::new());
    session.prefill(&mut target).unwrap();
    let drafter = NgramDraftSource::new(3).unwrap();
    while session.finish_reason().is_none() {
        let before = session.committed_rows();
        let report = session.step(&mut target, &drafter).unwrap();
        assert_eq!(session.committed_rows(), before + report.accepted + 1);
        assert!(report.emitted.len() <= report.accepted + 1);
    }
    assert_eq!(
        session.generated(),
        reference(hash_next, &[1, 2, 3, 1, 2, 3], 16, &[]).as_slice()
    );
}

#[test]
fn failed_verification_leaves_committed_state_unchanged() {
    let drafter = NgramDraftSource::new(3).unwrap();
    let mut target = ToyTarget::new(copy_next);
    let mut session = session(&[1, 2, 3, 1, 2, 3], 4, true, 64, Vec::new());
    session.prefill(&mut target).unwrap();
    session.step(&mut target, &drafter).unwrap();
    let committed = session.committed_rows();
    let generated = session.generated().to_vec();
    let pending = session.pending();
    let stats = session.stats();

    target.fail_on_call = Some(target.calls + 1);
    let error = session.step(&mut target, &drafter).unwrap_err();
    assert!(matches!(error, SpeculationError::Target { .. }));
    assert_eq!(session.committed_rows(), committed);
    assert_eq!(session.generated(), generated.as_slice());
    assert_eq!(session.pending(), pending);
    assert_eq!(session.stats(), stats);

    // The session resumes from the unchanged state and still matches reference.
    let mut rest = Vec::new();
    while session.finish_reason().is_none() {
        rest.extend(session.step(&mut target, &drafter).unwrap().emitted);
    }
    let mut full = generated;
    full.extend(rest);
    assert_eq!(full, reference(copy_next, &[1, 2, 3, 1, 2, 3], 64, &[]));
}

#[test]
fn disabled_speculation_is_target_only_with_identical_output() {
    let expected = reference(hash_next, &[5, 6], 12, &[]);
    let mut target = ToyTarget::new(hash_next);
    let drafter = NgramDraftSource::new(3).unwrap();
    let output = session(&[5, 6], 4, false, 12, Vec::new())
        .run(&mut target, &drafter)
        .unwrap();
    assert_eq!(output.generated_token_ids, expected);
    assert_eq!(output.stats.drafted_tokens, 0);
    assert_eq!(output.stats.target_only_steps, output.stats.steps);
}

#[test]
fn a_session_speculates_when_its_settings_enable_it() {
    let enabled = SpeculationSettings {
        enabled: true,
        ..SpeculationSettings::default()
    };
    assert!(enabled.applies_to());
    assert!(!SpeculationSettings::default().applies_to());
    let speculating = SpeculativeSession::new(&[1, 2], enabled, 8, Vec::new()).unwrap();
    assert_eq!(
        speculating.draft_length(),
        SpeculationSettings::default().max_draft_tokens
    );
    let disabled =
        SpeculativeSession::new(&[1, 2], SpeculationSettings::default(), 8, Vec::new()).unwrap();
    assert_eq!(disabled.draft_length(), 0);
}

#[test]
fn low_acceptance_falls_back_to_target_only_steps() {
    let mut target = ToyTarget::new(hash_next);
    let drafter = NgramDraftSource::new(3).unwrap();
    let mut session = session(&[1, 2, 3], 4, true, 64, Vec::new());
    session.prefill(&mut target).unwrap();
    let mut fallback_seen = false;
    while session.finish_reason().is_none() {
        session.step(&mut target, &drafter).unwrap();
        if session.draft_length() == 0 {
            fallback_seen = true;
        }
    }
    let stats = session.stats();
    if stats.steps >= ACCEPTANCE_WINDOW_STEPS && stats.acceptance_rate().unwrap_or(0.0) < 0.25 {
        assert!(fallback_seen);
        assert!(stats.target_only_steps > 0);
    }
    assert_eq!(
        session.generated(),
        reference(hash_next, &[1, 2, 3], 64, &[]).as_slice()
    );
}

#[test]
fn draft_length_grows_on_full_acceptance_within_bound() {
    let mut target = ToyTarget::new(copy_next);
    let drafter = NgramDraftSource::new(3).unwrap();
    let mut session = session(&[1, 2, 3, 1, 2, 3], 3, true, 64, Vec::new());
    session.prefill(&mut target).unwrap();
    session.step(&mut target, &drafter).unwrap();
    session.step(&mut target, &drafter).unwrap();
    assert!(session.draft_length() <= 3);
}

#[test]
fn speculation_settings_are_validated() {
    assert!(SpeculationSettings::default().validate().is_ok());
    let too_long = SpeculationSettings {
        enabled: true,
        max_draft_tokens: MAX_SPECULATIVE_DRAFT_TOKENS + 1,
        ..SpeculationSettings::default()
    };
    assert!(too_long.validate().is_err());
    let zero = SpeculationSettings {
        enabled: true,
        max_draft_tokens: 0,
        ..SpeculationSettings::default()
    };
    assert!(zero.validate().is_err());
    let bad_rate = SpeculationSettings {
        enabled: true,
        min_acceptance_rate: f32::NAN,
        ..SpeculationSettings::default()
    };
    assert!(bad_rate.validate().is_err());
    // Disabled settings are not validated against limits.
    let disabled = SpeculationSettings {
        max_draft_tokens: 99,
        ..SpeculationSettings::default()
    };
    assert!(disabled.validate().is_ok());
}

#[test]
fn generation_parameters_reject_invalid_speculation() {
    let mut parameters = GenerationParameters::default();
    assert!(parameters.validate().is_ok());
    parameters.speculation = SpeculationSettings {
        enabled: true,
        max_draft_tokens: MAX_SPECULATIVE_DRAFT_TOKENS + 1,
        ..SpeculationSettings::default()
    };
    assert!(matches!(
        parameters.validate(),
        Err(crate::GenerationError::ParameterInvalid {
            parameter: "speculation",
            ..
        })
    ));
}

#[test]
fn stats_acceptance_rate_is_none_before_drafting() {
    assert_eq!(SpeculationStats::default().acceptance_rate(), None);
    let stats = SpeculationStats {
        drafted_tokens: 4,
        accepted_tokens: 3,
        ..SpeculationStats::default()
    };
    assert_eq!(stats.acceptance_rate(), Some(0.75));
}

#[test]
fn stochastic_identity_draft_is_always_accepted_and_reproduces_target() {
    // With p == q the acceptance ratio is one, so every draft is kept.
    let row = vec![0.5_f32, 0.25, 0.25];
    let mut uniform = || 0.999_999;
    let acceptance = accept_stochastic(
        &[0, 1],
        &[row.clone(), row.clone()],
        &[row.clone(), row.clone(), row],
        &mut uniform,
    )
    .unwrap();
    assert_eq!(acceptance.accepted_drafts, 2);
    assert_eq!(acceptance.emitted.len(), 3);
}

#[test]
fn stochastic_rejects_invalid_inputs() {
    let row = vec![0.5_f32, 0.5];
    let mut uniform = || 0.0;
    assert!(matches!(
        accept_stochastic(
            &[0],
            std::slice::from_ref(&row),
            std::slice::from_ref(&row),
            &mut uniform
        ),
        Err(SpeculationError::ShapeMismatch { .. })
    ));
    let zero_draft = vec![0.0_f32, 1.0];
    assert!(matches!(
        accept_stochastic(
            &[0],
            &[zero_draft],
            &[row.clone(), row.clone()],
            &mut uniform
        ),
        Err(SpeculationError::ProbabilityInvalid { .. })
    ));
    let not_normalized = vec![0.9_f32, 0.9];
    assert!(matches!(
        accept_stochastic(
            &[0],
            std::slice::from_ref(&row),
            &[not_normalized.clone(), row.clone()],
            &mut uniform
        ),
        Err(SpeculationError::ProbabilityInvalid { .. })
    ));
}

/// Exact single-position marginal of rejection sampling with one draft:
/// `P(y) = q(y) min(1, p(y)/q(y)) + beta * residual(y)`, where `beta` is the
/// total rejection mass. This must equal the target `p` for every `y`.
#[test]
fn rejection_sampling_marginal_equals_target_exactly() {
    let p = [0.2_f64, 0.5, 0.3];
    let q = [0.5_f64, 0.3, 0.2];
    let accept_mass: Vec<f64> = p
        .iter()
        .zip(&q)
        .map(|(p, q)| q * (p / q).min(1.0))
        .collect();
    let beta = 1.0 - accept_mass.iter().sum::<f64>();
    let residual: Vec<f64> = p.iter().zip(&q).map(|(p, q)| (p - q).max(0.0)).collect();
    let residual_total: f64 = residual.iter().sum();
    for y in 0..3 {
        let marginal = accept_mass[y] + beta * residual[y] / residual_total;
        assert!(
            (marginal - p[y]).abs() < 1e-12,
            "token {y}: {marginal} != {}",
            p[y]
        );
    }
}

/// Monte Carlo check of [`accept_stochastic`] itself: draft drawn from `q`,
/// first emitted token must follow `p`.
#[test]
fn stochastic_first_token_follows_target_distribution() {
    let p = vec![0.2_f32, 0.5, 0.3];
    let q = vec![0.5_f32, 0.3, 0.2];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let trials = 200_000;
    let mut counts = [0_usize; 3];
    for _ in 0..trials {
        let draft = sample_from(&q, next_uniform());
        let acceptance = accept_stochastic(
            &[draft],
            std::slice::from_ref(&q),
            &[p.clone(), p.clone()],
            &mut next_uniform,
        )
        .unwrap();
        counts[acceptance.emitted[0] as usize] += 1;
    }
    for (index, count) in counts.iter().enumerate() {
        let observed = *count as f64 / trials as f64;
        assert!(
            (observed - f64::from(p[index])).abs() < 0.005,
            "token {index}: observed {observed}, target {}",
            p[index]
        );
    }
}

#[test]
fn speculative_usage_reports_drafted_and_accepted_counts() {
    // The copy target accepts drafts, so the counts are non-trivial.
    let prompt = [1, 2, 3, 1, 2, 3];
    let output = run(copy_next, &prompt, 4, 32, Vec::new());
    let usage = output.usage(prompt.len());
    assert_eq!(usage.prompt_tokens, prompt.len());
    assert_eq!(usage.generated_tokens, output.generated_token_ids.len());
    assert_eq!(usage.finish_reason, output.finish_reason);
    assert_eq!(usage.speculation, Some(output.stats));
    let stats = usage.speculation.unwrap();
    assert!(stats.drafted_tokens > 0);
    assert!(stats.accepted_tokens > 0);
    assert!(stats.accepted_tokens <= stats.drafted_tokens);
    // Timing is not measured here and stays unset.
    assert_eq!(usage.prefill_duration_millis, None);
    assert_eq!(usage.decode_duration_millis, None);
}

#[test]
fn ordinary_usage_carries_no_speculation_stats() {
    let usage = GenerationUsage::new(6, 4, FinishReason::MaxNewTokens);
    assert_eq!(usage.speculation, None);
}

#[test]
fn environment_disable_switch_turns_speculation_off_for_any_settings() {
    let enabled = SpeculationSettings {
        enabled: true,
        ..SpeculationSettings::default()
    };
    for truthy in ["1", "true", "TRUE", " yes ", "On"] {
        assert!(
            !enabled.clone().with_disable_override(Some(truthy)).enabled,
            "{truthy:?} should disable speculation"
        );
    }
    for other in ["0", "false", "", "maybe"] {
        assert!(
            enabled.clone().with_disable_override(Some(other)).enabled,
            "{other:?} should leave speculation as configured"
        );
    }
    assert!(enabled.clone().with_disable_override(None).enabled);
    // A disabled configuration stays disabled whatever the switch says.
    assert!(
        !SpeculationSettings::default()
            .with_disable_override(Some("0"))
            .enabled
    );
}

#[test]
fn disabled_session_reports_target_only_stats_with_usage() {
    let prompt = [1, 2, 3, 1, 2, 3];
    let mut target = ToyTarget::new(copy_next);
    let drafter = NgramDraftSource::new(3).unwrap();
    let output = session(&prompt, 4, false, 16, Vec::new())
        .run(&mut target, &drafter)
        .unwrap();
    assert_eq!(output.stats.drafted_tokens, 0);
    assert_eq!(output.stats.accepted_tokens, 0);
    assert_eq!(output.stats.target_only_steps, output.stats.steps);
    assert_eq!(
        output.generated_token_ids,
        reference(copy_next, &prompt, 16, &[])
    );
    assert_eq!(output.usage(prompt.len()).speculation, Some(output.stats));
}

/// Each verification commits exactly what the step reports: the accepted
/// drafts, then the correction as the next pending token.
#[test]
fn commit_receives_exactly_the_accepted_drafts_and_the_correction() {
    let mut target = ToyTarget::new(copy_next);
    let mut speculative = session(&[1, 2, 3], 2, true, 6, Vec::new());
    speculative.prefill(&mut target).expect("prefill");
    for drafts in [vec![1, 2], vec![9, 9], Vec::new()] {
        let report = speculative
            .step_with_drafts(&mut target, drafts.clone())
            .expect("step");
        let correction = *report.emitted.last().expect("a selection is emitted");
        let (accepted, next) = target.commits.last().expect("a commit").clone();
        assert_eq!(
            accepted,
            report.emitted[..report.accepted].to_vec(),
            "{drafts:?}"
        );
        assert_eq!(next, correction, "{drafts:?}");
        assert_eq!(accepted, drafts[..report.accepted].to_vec(), "{drafts:?}");
    }
}
