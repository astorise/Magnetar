//! Deterministic tests for `draft_source`. The draft decoder and the target are
//! toy models with a fixed greedy rule; they check the KV bookkeeping and the
//! greedy identity of verified output, not a real Component.

use crate::draft_source::{
    DraftDecoder, DraftModelSource, DraftSource, DraftSourceError, TokenizerIdentity,
    check_tokenizer_identity,
};
use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::{KvPagePool, KvPagePoolConfig};
use crate::speculation_control::SpeculationController;
use crate::speculative_generation::{
    NgramDraftSource, SpeculationSettings, SpeculationStats, SpeculativeSession, VerifyTarget,
};
use crate::{GenerationParameters, ModelDigest, TokenId, TokenizerFamily};
use crate::{TokenIdRange, TokenizerArtifactId, TokenizerId, TokenizerMetadata, TokenizerRevision};

const VOCAB: u32 = 32;

fn identity(tag: &[u8]) -> TokenizerIdentity {
    TokenizerIdentity::new(
        ModelDigest::sha256(tag),
        VOCAB,
        TokenizerFamily::new("bpe").unwrap(),
    )
}

/// Greedy rule over the whole prefix.
fn hash_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in prefix {
        hash ^= u64::from(*token);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

/// Same shape as `hash_next` with a different salt: a draft model that
/// disagrees with the target on most positions.
fn other_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0x9e37_79b9_7f4a_7c15;
    for token in prefix {
        hash ^= u64::from(*token).wrapping_add(1);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

/// Target-only greedy generation: the reference output.
fn reference(next: fn(&[TokenId]) -> TokenId, prompt: &[TokenId], max_new: usize) -> Vec<TokenId> {
    let mut sequence = prompt.to_vec();
    let mut generated = Vec::new();
    while generated.len() < max_new {
        let token = next(&sequence);
        generated.push(token);
        sequence.push(token);
    }
    generated
}

/// A draft decoder that enforces in-order rows and records what it holds.
struct ToyDecoder {
    identity: TokenizerIdentity,
    next: fn(&[TokenId]) -> TokenId,
    rows: Vec<TokenId>,
}

impl ToyDecoder {
    fn new(identity: TokenizerIdentity, next: fn(&[TokenId]) -> TokenId) -> Self {
        Self {
            identity,
            next,
            rows: Vec::new(),
        }
    }
}

impl DraftDecoder for ToyDecoder {
    fn tokenizer_identity(&self) -> TokenizerIdentity {
        self.identity.clone()
    }

    fn decode_greedy(&mut self, position: usize, token: TokenId) -> Result<TokenId, String> {
        if position != self.rows.len() {
            return Err(format!(
                "row {position} written while the decoder holds {}",
                self.rows.len()
            ));
        }
        self.rows.push(token);
        Ok((self.next)(&self.rows))
    }

    fn truncate_rows(&mut self, rows: usize) -> Result<(), String> {
        if rows > self.rows.len() {
            return Err("truncate beyond the decoder's rows".into());
        }
        self.rows.truncate(rows);
        Ok(())
    }
}

/// Toy target with the verification protocol of `VerifyTarget`. Its
/// committed sequence holds the prompt and every committed input row.
struct ToyTarget {
    next: fn(&[TokenId]) -> TokenId,
    committed: Vec<TokenId>,
    last_input: Vec<TokenId>,
}

impl ToyTarget {
    fn new(next: fn(&[TokenId]) -> TokenId) -> Self {
        Self {
            next,
            committed: Vec::new(),
            last_input: Vec::new(),
        }
    }
}

impl VerifyTarget for ToyTarget {
    fn prefill_greedy(&mut self, prompt: &[TokenId]) -> Result<TokenId, String> {
        self.committed = prompt.to_vec();
        Ok((self.next)(&self.committed))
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
            selections.push((self.next)(&sequence));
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

fn ledger() -> KvPagePool {
    KvPagePool::new_ledger(4, 256).unwrap()
}

fn draft_source(
    next: fn(&[TokenId]) -> TokenId,
    target: &TokenizerIdentity,
) -> DraftModelSource<ToyDecoder> {
    DraftModelSource::new(
        ToyDecoder::new(target.clone(), next),
        target,
        ledger(),
        KvCacheId::new("draft-request").unwrap(),
    )
    .unwrap()
}

fn greedy() -> GenerationParameters {
    GenerationParameters {
        greedy: true,
        sampling_enabled: false,
        ..GenerationParameters::default()
    }
}

/// Runs one greedy request through `SpeculativeSession`, with drafts from
/// `source` sized by `controller`.
fn speculative_run<S: DraftSource>(
    next: fn(&[TokenId]) -> TokenId,
    prompt: &[TokenId],
    max_new: usize,
    source: &mut S,
    controller: &mut SpeculationController,
) -> (Vec<TokenId>, SpeculationStats) {
    let mut target = ToyTarget::new(next);
    let settings = SpeculationSettings {
        enabled: true,
        max_draft_tokens: 4,
        ..SpeculationSettings::default()
    };
    let mut session =
        SpeculativeSession::new(prompt, settings, &greedy(), max_new, vec![]).unwrap();
    session.prefill(&mut target).unwrap();
    let mut history = prompt.to_vec();
    history.extend_from_slice(session.generated());
    while session.finish_reason().is_none() {
        let k = controller.draft_length();
        let drafts = source.propose(&history, k).unwrap();
        let report = session.step_with_drafts(&mut target, drafts).unwrap();
        source.sync_after_verify(report.accepted).unwrap();
        controller
            .observe_step(report.drafted, report.accepted)
            .unwrap();
        history.extend_from_slice(&report.emitted);
    }
    (session.generated().to_vec(), session.stats())
}

#[test]
fn identical_tokenizers_pass_and_each_mismatch_is_refused() {
    let base = identity(b"tok-a");
    assert!(check_tokenizer_identity(&base, &base.clone()).is_ok());

    let other_digest = identity(b"tok-b");
    assert!(matches!(
        check_tokenizer_identity(&base, &other_digest),
        Err(DraftSourceError::TokenizerMismatch { .. })
    ));

    let other_vocab = TokenizerIdentity::new(base.digest.clone(), VOCAB + 1, base.family.clone());
    assert!(matches!(
        check_tokenizer_identity(&base, &other_vocab),
        Err(DraftSourceError::TokenizerMismatch { .. })
    ));

    let other_family = TokenizerIdentity::new(
        base.digest.clone(),
        VOCAB,
        TokenizerFamily::new("sentencepiece").unwrap(),
    );
    assert!(matches!(
        check_tokenizer_identity(&base, &other_family),
        Err(DraftSourceError::TokenizerMismatch { .. })
    ));
}

#[test]
fn identity_is_read_from_tokenizer_metadata() {
    let metadata = TokenizerMetadata {
        id: TokenizerId::new("tok").unwrap(),
        artifact: TokenizerArtifactId::new("tok-artifact").unwrap(),
        digest: ModelDigest::sha256(b"tok-a"),
        family: TokenizerFamily::new("bpe").unwrap(),
        revision: TokenizerRevision::new("r1").unwrap(),
        vocabulary_size: VOCAB,
        added_token_count: 0,
        token_id_range: TokenIdRange::new(0, VOCAB - 1),
        model_max_length: None,
        special_tokens: Vec::new(),
        additional_special_tokens: Vec::new(),
        byte_fallback: false,
        normalization: None,
        pre_tokenizer: None,
        supports_offsets: false,
        supports_token_type_ids: false,
        supports_browser: false,
    };
    assert_eq!(
        TokenizerIdentity::from_metadata(&metadata),
        identity(b"tok-a")
    );
}

#[test]
fn draft_model_source_refuses_a_mismatched_tokenizer_at_construction() {
    let target = identity(b"tok-a");
    let decoder = ToyDecoder::new(identity(b"tok-b"), hash_next);
    let result = DraftModelSource::new(
        decoder,
        &target,
        ledger(),
        KvCacheId::new("draft-request").unwrap(),
    );
    assert!(matches!(
        result,
        Err(DraftSourceError::TokenizerMismatch { .. })
    ));
}

#[test]
fn draft_model_source_requires_a_ledger_pool() {
    let target = identity(b"tok-a");
    let rows_pool = KvPagePool::new(KvPagePoolConfig {
        page_size_tokens: 4,
        page_count: 8,
        row_width: 2,
    })
    .unwrap();
    let result = DraftModelSource::new(
        ToyDecoder::new(target.clone(), hash_next),
        &target,
        rows_pool,
        KvCacheId::new("draft-request").unwrap(),
    );
    assert!(matches!(
        result,
        Err(DraftSourceError::InvalidArgument { .. })
    ));
}

#[test]
fn proposal_matches_the_target_when_both_models_agree() {
    let target = identity(b"tok-a");
    let mut source = draft_source(hash_next, &target);
    let history = [3, 9, 1, 4, 1, 5];
    let drafts = source.propose(&history, 4).unwrap();
    let mut expected_sequence = history.to_vec();
    let mut expected = Vec::new();
    for _ in 0..4 {
        let token = hash_next(&expected_sequence);
        expected.push(token);
        expected_sequence.push(token);
    }
    assert_eq!(drafts, expected);
}

#[test]
fn proposal_holds_history_plus_k_minus_one_rows() {
    let target = identity(b"tok-a");
    let mut source = draft_source(hash_next, &target);
    let history = [3, 9, 1, 4];
    source.propose(&history, 4).unwrap();
    // History rows plus k - 1 fed drafts: the last draft is not fed.
    assert_eq!(source.rows().unwrap(), history.len() + 3);
    assert_eq!(source.decoder().rows.len(), history.len() + 3);
}

#[test]
fn sync_trims_to_the_history_and_the_accepted_drafts_for_every_count() {
    let target = identity(b"tok-a");
    let history = [3, 9, 1, 4, 1];
    let k = 4;
    for accepted in 0..=k {
        let mut source = draft_source(hash_next, &target);
        source.propose(&history, k).unwrap();
        source.sync_after_verify(accepted).unwrap();
        // Rows for the history and the accepted drafts stay; rows beyond are gone.
        let expected = (history.len() + accepted).min(history.len() + k - 1);
        assert_eq!(source.rows().unwrap(), expected, "accepted {accepted}");
        assert_eq!(
            source.decoder().rows.len(),
            expected,
            "decoder, accepted {accepted}"
        );
    }
}

#[test]
fn sync_refuses_more_accepted_drafts_than_were_proposed() {
    let target = identity(b"tok-a");
    let mut source = draft_source(hash_next, &target);
    source.propose(&[1, 2, 3], 2).unwrap();
    assert!(matches!(
        source.sync_after_verify(3),
        Err(DraftSourceError::InvalidArgument { .. })
    ));
}

#[test]
fn next_proposal_after_a_partial_accept_continues_from_the_target_correction() {
    let target = identity(b"tok-a");
    let mut source = draft_source(hash_next, &target);
    let mut history = vec![2, 7, 7, 3];
    let drafts = source.propose(&history, 4).unwrap();
    // Accept two drafts; the target's correction is its own selection there.
    history.extend_from_slice(&drafts[..2]);
    history.push(hash_next(&history));
    source.sync_after_verify(2).unwrap();
    let next_drafts = source.propose(&history, 4).unwrap();
    assert_eq!(next_drafts, reference(hash_next, &history, 4));
}

#[test]
fn disagreeing_draft_model_is_rejected_yet_output_stays_target_greedy() {
    let target = identity(b"tok-a");
    let prompt = [5, 5, 2];
    let mut source = draft_source(other_next, &target);
    let mut controller = SpeculationController::new(4, 0.25, 8).unwrap();
    let (output, stats) = speculative_run(hash_next, &prompt, 24, &mut source, &mut controller);
    assert_eq!(output, reference(hash_next, &prompt, 24));
    assert!(stats.drafted_tokens > 0, "drafts were proposed");
}

#[test]
fn agreeing_draft_model_is_accepted_and_output_stays_target_greedy() {
    let target = identity(b"tok-a");
    let prompt = [1, 2, 3];
    let mut source = draft_source(hash_next, &target);
    let mut controller = SpeculationController::new(4, 0.25, 8).unwrap();
    let (output, stats) = speculative_run(hash_next, &prompt, 32, &mut source, &mut controller);
    assert_eq!(output, reference(hash_next, &prompt, 32));
    assert!(stats.accepted_tokens > 0);
    assert!(stats.accepted_tokens <= stats.drafted_tokens);
}

#[test]
fn greedy_identity_holds_across_prompts_and_draft_models() {
    let target = identity(b"tok-a");
    for prompt in [vec![1u32], vec![4, 4, 4, 4], vec![9, 0, 13, 2, 9]] {
        for draft in [hash_next as fn(&[TokenId]) -> TokenId, other_next] {
            let mut source = draft_source(draft, &target);
            let mut controller = SpeculationController::new(4, 0.25, 8).unwrap();
            let (output, _) = speculative_run(hash_next, &prompt, 20, &mut source, &mut controller);
            assert_eq!(
                output,
                reference(hash_next, &prompt, 20),
                "prompt {prompt:?}"
            );
        }
    }
}

#[test]
fn fallback_to_target_only_still_yields_the_reference_output() {
    let target = identity(b"tok-a");
    let prompt = [8, 1, 8];
    let mut source = draft_source(other_next, &target);
    // A short window with a high minimum: the disagreeing draft falls back fast.
    let mut controller = SpeculationController::new(4, 0.9, 2).unwrap();
    let (output, stats) = speculative_run(hash_next, &prompt, 30, &mut source, &mut controller);
    assert_eq!(output, reference(hash_next, &prompt, 30));
    assert!(matches!(
        controller.phase(),
        crate::speculation_control::SpeculationPhase::TargetOnly(_)
    ));
    assert!(
        stats.target_only_steps > 0,
        "target-only steps ran after the fallback"
    );
}

#[test]
fn ngram_source_through_the_trait_matches_the_inherent_method() {
    let mut drafter = NgramDraftSource::new(3).unwrap();
    let history = [1, 2, 3, 9, 1, 2, 3];
    let through_trait =
        <NgramDraftSource as DraftSource>::propose(&mut drafter, &history, 4).unwrap();
    assert_eq!(through_trait, drafter.propose(&history, 4));
    assert!(!through_trait.is_empty());
}

#[test]
fn draft_pool_exhaustion_is_a_kv_error_not_a_panic() {
    let target = identity(b"tok-a");
    let tiny = KvPagePool::new_ledger(2, 1).unwrap();
    let mut source = DraftModelSource::new(
        ToyDecoder::new(target.clone(), hash_next),
        &target,
        tiny,
        KvCacheId::new("draft-request").unwrap(),
    )
    .unwrap();
    // Four history rows need two pages of two tokens; only one page exists.
    assert!(matches!(
        source.propose(&[1, 2, 3, 4], 2),
        Err(DraftSourceError::Kv { .. })
    ));
    // A full ledger is detected before the decoder writes its row, so the
    // decoder and the ledger still agree on the rows held.
    assert_eq!(source.decoder().rows.len(), source.rows().unwrap());
}
