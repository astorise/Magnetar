//! Deterministic tests for `draft_model_source` admission. The draft decoder and
//! the target are toy models with a fixed greedy rule; the tokenizer metadata is
//! built in place. No Model Instance is loaded.

use crate::draft_model_source::{
    DraftModelAdmissionError, check_special_tokens, open_draft_model_source,
};
use crate::draft_source::{DraftDecoder, DraftModelSource, TokenizerIdentity};
use crate::kv_cache::KvCacheId;
use crate::kv_page_pool::KvPagePool;
use crate::model_instance::ModelInstanceCreationChecks;
use crate::speculative_generation::{
    SpeculationSettings, SpeculationStats, SpeculativeSession, VerifyTarget, accept_stochastic,
};
use crate::tokenizer::{SpecialToken, SpecialTokenKind, TokenizerMetadata};
use crate::{
    GenerationParameters, ModelDigest, TokenId, TokenIdRange, TokenizerArtifactId, TokenizerFamily,
    TokenizerId, TokenizerRevision,
};

const VOCAB: u32 = 32;

fn hash_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in prefix {
        hash ^= u64::from(*token);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

fn other_next(prefix: &[TokenId]) -> TokenId {
    let mut hash: u64 = 0x9e37_79b9_7f4a_7c15;
    for token in prefix {
        hash ^= u64::from(*token).wrapping_add(1);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash % u64::from(VOCAB)) as TokenId
}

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

fn special(kind: SpecialTokenKind, text: &str, id: TokenId) -> SpecialToken {
    SpecialToken {
        kind,
        text: text.into(),
        id,
        added_during_encode: false,
        skipped_during_decode: true,
    }
}

fn metadata(digest: &[u8], special_tokens: Vec<SpecialToken>) -> TokenizerMetadata {
    TokenizerMetadata {
        id: TokenizerId::new("tok").unwrap(),
        artifact: TokenizerArtifactId::new("tok-artifact").unwrap(),
        digest: ModelDigest::sha256(digest),
        family: TokenizerFamily::new("bpe").unwrap(),
        revision: TokenizerRevision::new("r1").unwrap(),
        vocabulary_size: VOCAB,
        added_token_count: 0,
        token_id_range: TokenIdRange::new(0, VOCAB - 1),
        model_max_length: None,
        special_tokens,
        additional_special_tokens: Vec::new(),
        byte_fallback: false,
        normalization: None,
        pre_tokenizer: None,
        supports_offsets: false,
        supports_token_type_ids: false,
        supports_browser: false,
    }
}

fn base_specials() -> Vec<SpecialToken> {
    vec![
        special(SpecialTokenKind::Bos, "<s>", 1),
        special(SpecialTokenKind::Eos, "</s>", 2),
    ]
}

fn target_metadata() -> TokenizerMetadata {
    metadata(b"tok-a", base_specials())
}

/// A draft decoder that enforces in-order rows and reports a tokenizer identity.
struct ToyDecoder {
    identity: TokenizerIdentity,
    next: fn(&[TokenId]) -> TokenId,
    rows: Vec<TokenId>,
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

fn decoder_for(draft: &TokenizerMetadata, next: fn(&[TokenId]) -> TokenId) -> ToyDecoder {
    ToyDecoder {
        identity: TokenizerIdentity::from_metadata(draft),
        next,
        rows: Vec::new(),
    }
}

/// Toy target with the verification protocol of `VerifyTarget`.
struct ToyTarget {
    next: fn(&[TokenId]) -> TokenId,
    committed: Vec<TokenId>,
    last_input: Vec<TokenId>,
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

fn sequence() -> KvCacheId {
    KvCacheId::new("draft-request").unwrap()
}

fn open_with(
    target: &TokenizerMetadata,
    draft: &TokenizerMetadata,
    checks: &ModelInstanceCreationChecks,
    next: fn(&[TokenId]) -> TokenId,
) -> Result<DraftModelSource<ToyDecoder>, DraftModelAdmissionError> {
    open_draft_model_source(
        decoder_for(draft, next),
        target,
        draft,
        checks,
        ledger(),
        sequence(),
    )
}

fn expect_mismatch<T>(result: Result<T, DraftModelAdmissionError>) -> String {
    match result.err().expect("admission must be refused") {
        DraftModelAdmissionError::TokenizerMismatch { message } => message,
        other => panic!("expected a tokenizer mismatch, got {other:?}"),
    }
}

fn greedy() -> GenerationParameters {
    GenerationParameters {
        greedy: true,
        sampling_enabled: false,
        ..GenerationParameters::default()
    }
}

/// Runs one greedy request with an admitted draft source, checking after every
/// step that the draft's KV agrees with the target's committed rows.
fn run_admitted(
    draft_next: fn(&[TokenId]) -> TokenId,
    prompt: &[TokenId],
    max_new: usize,
) -> (Vec<TokenId>, SpeculationStats) {
    let target_meta = target_metadata();
    let mut source = open_with(
        &target_meta,
        &target_meta,
        &ModelInstanceCreationChecks::default(),
        draft_next,
    )
    .expect("an identical tokenizer is admitted");
    let mut target = ToyTarget {
        next: hash_next,
        committed: Vec::new(),
        last_input: Vec::new(),
    };
    let settings = SpeculationSettings {
        enabled: true,
        max_draft_tokens: 4,
        ..SpeculationSettings::default()
    };
    let mut session =
        SpeculativeSession::new(prompt, settings, &greedy(), max_new, vec![]).unwrap();
    session.prefill(&mut target).unwrap();
    while session.finish_reason().is_none() {
        let committed_before = session.committed_rows();
        let report = session.step_with_source(&mut target, &mut source).unwrap();
        let committed_after = session.committed_rows();
        assert_eq!(committed_after, committed_before + report.accepted + 1);
        // The draft fed the history (committed_before + 1 rows) and k - 1 drafts,
        // so it holds committed_before + k rows at most. After the trim to the
        // accepted prefix it holds the rows of the history and the accepted
        // drafts: committed_before + accepted + 1. The last draft is only fed
        // at the next proposal, so a full accept leaves one row out.
        if report.drafted > 0 {
            assert_eq!(
                source.rows().unwrap(),
                committed_after.min(committed_before + report.drafted),
                "draft KV after {} drafts with {} accepted",
                report.drafted,
                report.accepted
            );
        } else {
            // A step that proposed nothing does not feed the draft: it never
            // runs past the target's committed rows.
            assert!(source.rows().unwrap() <= committed_after);
        }
    }
    (session.generated().to_vec(), session.stats())
}

#[test]
fn identical_tokenizer_metadata_is_admitted() {
    let target = target_metadata();
    let source = open_with(
        &target,
        &target,
        &ModelInstanceCreationChecks::default(),
        hash_next,
    )
    .expect("identical metadata is admitted");
    assert_eq!(source.rows().unwrap(), 0);
}

#[test]
fn digest_mismatch_is_refused_at_admission() {
    let target = target_metadata();
    let draft = metadata(b"tok-b", base_specials());
    let message = expect_mismatch(open_with(
        &target,
        &draft,
        &ModelInstanceCreationChecks::default(),
        hash_next,
    ));
    assert!(message.contains("digest"), "{message}");
}

#[test]
fn eos_id_mismatch_is_refused_even_with_the_same_digest() {
    let target = target_metadata();
    let draft = metadata(
        b"tok-a",
        vec![
            special(SpecialTokenKind::Bos, "<s>", 1),
            special(SpecialTokenKind::Eos, "</s>", 3),
        ],
    );
    let message = expect_mismatch(open_with(
        &target,
        &draft,
        &ModelInstanceCreationChecks::default(),
        hash_next,
    ));
    assert!(message.contains("Eos"), "{message}");
}

#[test]
fn special_token_missing_from_the_draft_is_refused() {
    let target = target_metadata();
    let draft = metadata(b"tok-a", vec![special(SpecialTokenKind::Eos, "</s>", 2)]);
    let error = check_special_tokens(&target, &draft).unwrap_err();
    assert!(
        matches!(&error, DraftModelAdmissionError::TokenizerMismatch { message } if message.contains("Bos")),
        "{error:?}"
    );
}

#[test]
fn special_token_declared_only_by_the_draft_is_refused() {
    let target = target_metadata();
    let mut specials = base_specials();
    specials.push(special(SpecialTokenKind::Pad, "<pad>", 0));
    let draft = metadata(b"tok-a", specials);
    let error = check_special_tokens(&target, &draft).unwrap_err();
    assert!(
        matches!(&error, DraftModelAdmissionError::TokenizerMismatch { message } if message.contains("Pad")),
        "{error:?}"
    );
}

#[test]
fn special_token_with_the_same_kind_and_different_text_is_refused() {
    let target = target_metadata();
    let draft = metadata(
        b"tok-a",
        vec![
            special(SpecialTokenKind::Bos, "<bos>", 1),
            special(SpecialTokenKind::Eos, "</s>", 2),
        ],
    );
    assert!(check_special_tokens(&target, &draft).is_err());
}

#[test]
fn special_token_order_does_not_matter() {
    let target = target_metadata();
    let mut reversed = base_specials();
    reversed.reverse();
    let draft = metadata(b"tok-a", reversed);
    assert!(check_special_tokens(&target, &draft).is_ok());
}

#[test]
fn repeated_special_token_with_two_ids_is_refused() {
    let target = target_metadata();
    let draft = metadata(
        b"tok-a",
        vec![
            special(SpecialTokenKind::Bos, "<s>", 5),
            special(SpecialTokenKind::Bos, "<s>", 1),
            special(SpecialTokenKind::Eos, "</s>", 2),
        ],
    );
    assert!(check_special_tokens(&target, &draft).is_err());
}

#[test]
fn decoder_must_report_the_draft_metadata_identity() {
    let target = target_metadata();
    let draft = target_metadata();
    // The decoder claims another tokenizer than the metadata the caller vouches for.
    let mut decoder = decoder_for(&draft, hash_next);
    decoder.identity = TokenizerIdentity::from_metadata(&metadata(b"tok-b", base_specials()));
    let message = expect_mismatch(open_draft_model_source(
        decoder,
        &target,
        &draft,
        &ModelInstanceCreationChecks::default(),
        ledger(),
        sequence(),
    ));
    assert!(message.contains("decoder"), "{message}");
}

#[test]
fn untrusted_draft_instance_is_refused_before_any_tokenizer_check() {
    let target = target_metadata();
    let checks = ModelInstanceCreationChecks {
        artifact_trusted: false,
        ..ModelInstanceCreationChecks::default()
    };
    let result = open_with(&target, &target, &checks, hash_next);
    assert!(matches!(
        result,
        Err(DraftModelAdmissionError::InstanceRefused { .. })
    ));
}

#[test]
fn draft_instance_with_an_incompatible_tokenizer_flag_is_refused() {
    let target = target_metadata();
    let checks = ModelInstanceCreationChecks {
        tokenizer_compatible: false,
        ..ModelInstanceCreationChecks::default()
    };
    let result = open_with(&target, &target, &checks, hash_next);
    assert!(matches!(
        result,
        Err(DraftModelAdmissionError::InstanceRefused { .. })
    ));
}

#[test]
fn draft_instance_that_cannot_be_admitted_to_memory_is_refused() {
    let target = target_metadata();
    let checks = ModelInstanceCreationChecks {
        memory_admitted: false,
        ..ModelInstanceCreationChecks::default()
    };
    let result = open_with(&target, &target, &checks, hash_next);
    assert!(matches!(
        result,
        Err(DraftModelAdmissionError::InstanceRefused { .. })
    ));
}

#[test]
fn admitted_draft_keeps_greedy_identity_with_an_agreeing_draft() {
    let prompt = [1, 2, 3];
    let (output, stats) = run_admitted(hash_next, &prompt, 32);
    assert_eq!(output, reference(hash_next, &prompt, 32));
    assert!(stats.accepted_tokens > 0);
}

#[test]
fn admitted_draft_keeps_greedy_identity_with_a_disagreeing_draft() {
    let prompt = [5, 5, 2];
    let (output, stats) = run_admitted(other_next, &prompt, 24);
    assert_eq!(output, reference(hash_next, &prompt, 24));
    assert!(stats.drafted_tokens > 0, "drafts were proposed");
}

/// A fixed-seed uniform generator (SplitMix64 output mapped to `[0, 1)`).
struct UnitRng(u64);

impl UnitRng {
    fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Inverse-CDF draw from a distribution whose entries sum to one.
fn draw(weights: &[f32], unit: f64) -> TokenId {
    let mut cumulative = 0.0_f64;
    for (index, weight) in weights.iter().enumerate() {
        cumulative += f64::from(*weight);
        if unit < cumulative {
            return index as TokenId;
        }
    }
    (weights.len() - 1) as TokenId
}

/// One draft drawn from the draft distribution `q`, then rejection sampling
/// against the target `p`: the first emitted token is distributed as `p`.
///
/// The tolerance is five standard errors of each token's observed frequency,
/// `5 * sqrt(p (1 - p) / trials)`, computed from the target probability and the
/// sample size. Under a correct acceptance rule a token misses it with
/// probability about 6e-7, and the seed is fixed. Four thousand trials detect a
/// bias of about 0.04 in a single token's probability.
#[test]
fn stochastic_acceptance_first_token_matches_target_within_sampling_error() {
    let p = [0.2_f32, 0.5, 0.3];
    let q = [0.5_f32, 0.3, 0.2];
    let trials = 4_000_usize;
    let mut rng = UnitRng(0x005e_ed31);
    let mut counts = [0_usize; 3];
    for _ in 0..trials {
        let draft = draw(&q, rng.next_unit());
        let acceptance = accept_stochastic(
            &[draft],
            &[q.to_vec()],
            &[p.to_vec(), p.to_vec()],
            &mut || rng.next_unit(),
        )
        .unwrap();
        counts[acceptance.emitted[0] as usize] += 1;
    }
    for (token, count) in counts.iter().enumerate() {
        let target = f64::from(p[token]);
        let observed = *count as f64 / trials as f64;
        let tolerance = 5.0 * (target * (1.0 - target) / trials as f64).sqrt();
        assert!(
            (observed - target).abs() <= tolerance,
            "token {token}: observed {observed}, target {target}, tolerance {tolerance}"
        );
    }
}
