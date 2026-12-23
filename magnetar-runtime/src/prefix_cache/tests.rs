//! Unit tests for the versioned prefix fingerprint (D07), fail-closed
//! sharing, lookup counters and the bounded index.

use super::lookup_model::{IndexedPrefix, LookupCost, ScanIndex, TrieIndex};
use super::*;
use crate::{
    AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision, FallbackClass, KvCacheId,
    KvCacheLifecycleState, ModelArtifactKind,
};

const TOKENS: &[TokenId] = &[11, 22, 33];

fn model_reference(name: &str) -> GenerationModelReference {
    GenerationModelReference::ModelArtifact(crate::ModelArtifactId::new(
        ModelArtifactKind::ModelBundle,
        crate::ModelName::new(name).unwrap(),
        crate::ModelRevision::new("r1").unwrap(),
        crate::ModelDigest::parse(
            "sha256:0000000000000000000000000000000000000000000000000000000000000002",
        )
        .unwrap(),
    ))
}

/// A compatibility with every field declared.
fn declared() -> PrefixCacheCompatibility {
    let mut compatibility = PrefixCacheCompatibility::new(
        model_reference("fp-model"),
        TokenizerId::new("fp-tokenizer").unwrap(),
    );
    compatibility.model_revision = Some("m-r1".into());
    compatibility.tokenizer_revision = Some("t-r1".into());
    compatibility.template = Some("chat-v1".into());
    compatibility.position_encoding = Some("rope-v1".into());
    compatibility.attention_implementation = Some("attn-v1".into());
    compatibility
}

/// A non-empty adapter set; `nibble` varies its digest.
fn adapter_set(nibble: char) -> AdapterSetId {
    let digest = AdapterDigest::parse(format!("sha256:{}", nibble.to_string().repeat(64))).unwrap();
    AdapterSetId::from_adapters([AdapterArtifactId::new(
        AdapterName::new("lora-a").unwrap(),
        AdapterRevision::new("r1").unwrap(),
        digest,
    )])
}

fn v2(compatibility: &PrefixCacheCompatibility, scope: &str) -> PrefixCacheFingerprint {
    PrefixCacheFingerprint::from_compatibility(TOKENS, compatibility, scope).unwrap()
}

fn backing() -> PrefixCacheBackingKvCache {
    PrefixCacheBackingKvCache {
        cache: KvCacheId::new("fp-backing").unwrap(),
        lifecycle: KvCacheLifecycleState::Sealed,
        affinity: ResourceAffinity::new(FallbackClass::Transparent),
        provider: None,
        device: None,
        memory_allocation: None,
    }
}

fn entry_with(fingerprint: PrefixCacheFingerprint, owner: Option<&str>) -> PrefixCacheEntry {
    let mut entry = PrefixCacheEntry::new(
        PrefixCacheEntryId::new("placeholder").unwrap(),
        fingerprint,
        declared(),
        backing(),
    );
    entry.owner = owner.map(str::to_string);
    entry.sharing = PrefixCacheSharingPolicy::PrivateOnly;
    entry
}

fn request_with(
    fingerprint: PrefixCacheFingerprint,
    compatibility: PrefixCacheCompatibility,
    owner: Option<&str>,
) -> PrefixCacheLookupRequest {
    PrefixCacheLookupRequest {
        requested_prefix_token_length: fingerprint.token_length(),
        fingerprint,
        compatibility,
        session: None,
        owner: owner.map(str::to_string),
        tenant: None,
        affinity: None,
        allow_partial: false,
    }
}

fn create(manager: &mut PrefixCacheManager, entry: PrefixCacheEntry) -> PrefixCacheEntryId {
    manager
        .create(entry, &PrefixCachePolicy::default())
        .unwrap()
}

#[test]
fn version_two_fingerprint_binds_every_declared_field() {
    let base = declared();
    let base_fingerprint = v2(&base, "scope-a");
    assert_eq!(base_fingerprint.version(), PREFIX_FINGERPRINT_VERSION);
    assert_ne!(
        base_fingerprint.version(),
        LEGACY_PREFIX_FINGERPRINT_VERSION
    );

    // Each mutation changes the fingerprint, so a lookup over it is a miss.
    type Mutate = fn(&mut PrefixCacheCompatibility);
    let mutations: &[(&str, Mutate)] = &[
        ("model", |c| c.model = model_reference("other-model")),
        ("model revision", |c| c.model_revision = Some("m-r2".into())),
        ("tokenizer", |c| {
            c.tokenizer = TokenizerId::new("other-tokenizer").unwrap()
        }),
        ("tokenizer revision", |c| {
            c.tokenizer_revision = Some("t-r2".into())
        }),
        ("template", |c| c.template = Some("chat-v2".into())),
        ("position", |c| c.position_encoding = Some("rope-v2".into())),
        ("attention", |c| {
            c.attention_implementation = Some("attn-v2".into())
        }),
        ("dtype", |c| c.quantization_mode = Some("bf16".into())),
        ("kv layout", |c| c.kv_layout = Some("copied".into())),
        ("adapter", |c| c.adapter = Some(adapter_set('a'))),
    ];
    for (field, mutate) in mutations {
        let mut changed = declared();
        mutate(&mut changed);
        assert_ne!(
            v2(&changed, "scope-a"),
            base_fingerprint,
            "{field} must be bound by the fingerprint"
        );
    }
    assert_ne!(
        v2(&base, "scope-b"),
        base_fingerprint,
        "the sharing scope must be bound by the fingerprint"
    );
    let other_tokens =
        PrefixCacheFingerprint::from_compatibility(&[11, 22, 34], &base, "scope-a").unwrap();
    assert_ne!(other_tokens, base_fingerprint);
}

#[test]
fn an_undeclared_kv_layout_leaves_the_version_two_fingerprint_unchanged() {
    // Both values were computed before the KV layout field existed.
    assert_eq!(
        declared().canonical_header("scope-a").unwrap(),
        concat!(
            "fingerprint=1:2;model=281:ModelArtifact(ModelArtifactId { kind: ModelBundle, ",
            "name: ModelName(\"fp-model\"), revision: ModelRevision(\"r1\"), variant: None, ",
            "digest: ModelDigest { algorithm: \"sha256\", value: \"sha256:",
            "0000000000000000000000000000000000000000000000000000000000000002\" }, ",
            "source: None, shard: None });model-revision=4:m-r1;tokenizer=12:fp-tokenizer;",
            "tokenizer-revision=4:t-r1;template=7:chat-v1;position=7:rope-v1;",
            "attention=7:attn-v1;dtype=3:f32;adapter=4:none;scope=7:scope-a;"
        )
    );
    assert_eq!(
        v2(&declared(), "scope-a").value().as_str(),
        "sha256:88ff7b7aaccedd2107ebad1ef6ff5adb921ddda79fa731db964ec92bbcf01d83"
    );
}

#[test]
fn a_prefix_in_another_kv_layout_is_refused() {
    let mut copied = declared();
    copied.kv_layout = Some("copied".into());
    assert_eq!(
        declared().validate_reuse(&copied),
        Err(PrefixCacheError::PrefixEntryIncompatible)
    );
    assert_eq!(
        copied.validate_reuse(&declared()),
        Err(PrefixCacheError::PrefixEntryIncompatible)
    );
    assert_eq!(copied.validate_reuse(&copied.clone()), Ok(()));
}

#[test]
fn version_two_fingerprint_treats_absent_adapter_and_f32_as_declared_defaults() {
    let absent = v2(&declared(), "scope-a");

    let mut empty_adapter = declared();
    empty_adapter.adapter = Some(AdapterSetId::empty());
    assert_eq!(v2(&empty_adapter, "scope-a"), absent);

    let mut explicit_f32 = declared();
    explicit_f32.quantization_mode = Some("f32".into());
    assert_eq!(v2(&explicit_f32, "scope-a"), absent);
}

#[test]
fn version_two_fingerprint_refuses_an_incomplete_declaration() {
    type Blank = fn(&mut PrefixCacheCompatibility);
    let blanks: &[(&str, Blank)] = &[
        ("model revision", |c| c.model_revision = None),
        ("tokenizer revision", |c| c.tokenizer_revision = None),
        ("template", |c| c.template = None),
        ("position encoding", |c| c.position_encoding = None),
        ("attention implementation", |c| {
            c.attention_implementation = None
        }),
        ("empty template", |c| c.template = Some(String::new())),
        ("empty KV layout", |c| c.kv_layout = Some(String::new())),
    ];
    for (field, blank) in blanks {
        let mut incomplete = declared();
        blank(&mut incomplete);
        assert_eq!(
            PrefixCacheFingerprint::from_compatibility(TOKENS, &incomplete, "scope-a"),
            Err(PrefixCacheError::PrefixFingerprintIncomplete),
            "an undeclared {field} must refuse the fingerprint"
        );
    }
    assert_eq!(
        PrefixCacheFingerprint::from_compatibility(TOKENS, &declared(), ""),
        Err(PrefixCacheError::PrefixFingerprintIncomplete),
        "an empty sharing scope must refuse the fingerprint"
    );
}

#[test]
fn fingerprint_of_another_version_is_never_reused() {
    let legacy = PrefixCacheFingerprint::from_validated_tokens(
        TOKENS,
        "fp-model-r1",
        &TokenizerId::new("fp-tokenizer").unwrap(),
    );
    assert_eq!(legacy.version(), LEGACY_PREFIX_FINGERPRINT_VERSION);
    let current = v2(&declared(), "scope-a");

    // A version-1 entry is not found by a version-2 request.
    let mut stored_legacy_index = PrefixCacheManager::new();
    let stored_legacy = create(
        &mut stored_legacy_index,
        entry_with(legacy.clone(), Some("owner-a")),
    );
    let lookup =
        stored_legacy_index.lookup(&request_with(current.clone(), declared(), Some("owner-a")));
    assert_eq!(lookup.kind, PrefixCacheMatchKind::Miss);
    let explicit = request_with(current.clone(), declared(), Some("owner-a"));
    assert_eq!(
        stored_legacy_index.validate_reuse(&stored_legacy, &explicit),
        Err(PrefixCacheError::PrefixFingerprintMismatch)
    );

    // A version-2 entry is not found by a version-1 request.
    let mut stored_current_index = PrefixCacheManager::new();
    create(
        &mut stored_current_index,
        entry_with(current.clone(), Some("owner-a")),
    );
    let lookup = stored_current_index.lookup(&request_with(legacy, declared(), Some("owner-a")));
    assert_eq!(lookup.kind, PrefixCacheMatchKind::Miss);
    assert_eq!(
        stored_current_index.lookup(&explicit).kind,
        PrefixCacheMatchKind::ExactPrefixHit,
        "the same version reuses"
    );
}

#[test]
fn explicit_reuse_refuses_a_fingerprint_of_other_tokens() {
    let mut manager = PrefixCacheManager::new();
    let stored = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    let other =
        PrefixCacheFingerprint::from_compatibility(&[11, 22], &declared(), "scope-a").unwrap();
    let request = request_with(other, declared(), Some("owner-a"));
    assert_eq!(
        manager.validate_reuse(&stored, &request),
        Err(PrefixCacheError::PrefixFingerprintMismatch)
    );
}

#[test]
fn other_scope_adapter_or_owner_with_the_same_tokens_is_a_safe_miss() {
    let mut manager = PrefixCacheManager::new();
    create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );

    // Another sharing scope: the fingerprint differs, so nothing is found.
    let scope = manager.lookup(&request_with(
        v2(&declared(), "scope-b"),
        declared(),
        Some("owner-a"),
    ));
    assert_eq!(scope.kind, PrefixCacheMatchKind::Miss);

    // Another adapter set: the fingerprint differs, so nothing is found.
    let mut adapted = declared();
    adapted.adapter = Some(adapter_set('b'));
    let adapter_miss = manager.lookup(&request_with(
        v2(&adapted, "scope-a"),
        adapted,
        Some("owner-a"),
    ));
    assert_eq!(adapter_miss.kind, PrefixCacheMatchKind::Miss);

    // Another owner with the same fingerprint: a refusal that names no entry.
    let other_owner = manager.lookup(&request_with(
        v2(&declared(), "scope-a"),
        declared(),
        Some("owner-b"),
    ));
    assert_eq!(other_owner.kind, PrefixCacheMatchKind::PolicyDeniedHit);
    assert_eq!(other_owner.entry, None);
    assert_eq!(other_owner.reusable_prefix_token_length, 0);
}

#[test]
fn anonymous_requests_never_share_a_private_entry() {
    let mut manager = PrefixCacheManager::new();
    // Neither the entry nor the request names an owner.
    create(&mut manager, entry_with(v2(&declared(), "scope-a"), None));
    let anonymous = manager.lookup(&request_with(v2(&declared(), "scope-a"), declared(), None));
    assert_eq!(anonymous.kind, PrefixCacheMatchKind::PolicyDeniedHit);
    assert_eq!(anonymous.entry, None);
}

#[test]
fn lookup_counts_hits_misses_and_safe_misses_and_validation_does_not_count() {
    let mut manager = PrefixCacheManager::new();
    let stored = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    let exact = request_with(v2(&declared(), "scope-a"), declared(), Some("owner-a"));
    assert_eq!(
        manager.lookup(&exact).kind,
        PrefixCacheMatchKind::ExactPrefixHit
    );
    assert_eq!(
        manager
            .lookup(&request_with(
                v2(&declared(), "scope-z"),
                declared(),
                Some("owner-a")
            ))
            .kind,
        PrefixCacheMatchKind::Miss
    );
    assert_eq!(
        manager
            .lookup(&request_with(
                v2(&declared(), "scope-a"),
                declared(),
                Some("owner-b")
            ))
            .kind,
        PrefixCacheMatchKind::PolicyDeniedHit
    );
    manager.validate_reuse(&stored, &exact).unwrap();

    assert_eq!(
        manager.stats(),
        PrefixCacheStats {
            lookups: 3,
            exact_hits: 1,
            partial_hits: 0,
            misses: 1,
            safe_misses: 1,
            capacity_evictions: 0,
        }
    );
}

#[test]
fn bounded_index_evicts_the_least_recently_used_entry_and_reports_it() {
    let mut manager = PrefixCacheManager::new().with_max_entries(NonZeroUsize::new(2).unwrap());
    let policy = PrefixCachePolicy::default();
    let mut older = entry_with(v2(&declared(), "scope-a"), Some("owner-a"));
    older.last_used_at_millis = 1;
    let mut newer = entry_with(
        PrefixCacheFingerprint::from_compatibility(&[1], &declared(), "scope-a").unwrap(),
        Some("owner-a"),
    );
    newer.last_used_at_millis = 5;
    let (first, evicted) = manager.create_with_evictions(older, &policy).unwrap();
    assert!(evicted.is_empty());
    let (second, evicted) = manager.create_with_evictions(newer, &policy).unwrap();
    assert!(evicted.is_empty());

    let mut third_entry = entry_with(
        PrefixCacheFingerprint::from_compatibility(&[2], &declared(), "scope-a").unwrap(),
        Some("owner-a"),
    );
    third_entry.last_used_at_millis = 9;
    let (third, evicted) = manager.create_with_evictions(third_entry, &policy).unwrap();
    assert_eq!(evicted, vec![first.clone()]);
    assert_eq!(
        manager.entry(&first).unwrap().lifecycle,
        PrefixCacheLifecycleState::Evicted
    );
    assert_eq!(
        manager.entry(&second).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
    assert_eq!(
        manager.entry(&third).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
    assert_eq!(manager.stats().capacity_evictions, 1);
    assert_eq!(manager.live_entry_count(), 2);
}

#[test]
fn bounded_index_refuses_when_no_entry_can_be_evicted() {
    let mut manager = PrefixCacheManager::new().with_max_entries(NonZeroUsize::new(1).unwrap());
    let policy = PrefixCachePolicy::default();
    let held = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    manager
        .entry_mut(&held)
        .unwrap()
        .transition_to(PrefixCacheLifecycleState::Active)
        .unwrap();
    let overflow = manager.create(
        entry_with(
            PrefixCacheFingerprint::from_compatibility(&[9], &declared(), "scope-a").unwrap(),
            Some("owner-a"),
        ),
        &policy,
    );
    assert_eq!(overflow, Err(PrefixCacheError::PrefixMemoryPressure));
    assert_eq!(
        manager.entry(&held).unwrap().lifecycle,
        PrefixCacheLifecycleState::Active,
        "an active entry is never evicted to make room"
    );
    assert_eq!(manager.stats().capacity_evictions, 0);
}

#[test]
fn unbounded_index_never_evicts() {
    let mut manager = PrefixCacheManager::new();
    let policy = PrefixCachePolicy::default();
    for token in 0..16 {
        let fingerprint =
            PrefixCacheFingerprint::from_compatibility(&[token], &declared(), "scope-a").unwrap();
        let (_id, evicted) = manager
            .create_with_evictions(entry_with(fingerprint, Some("owner-a")), &policy)
            .unwrap();
        assert!(evicted.is_empty());
    }
    assert_eq!(manager.stats().capacity_evictions, 0);
    assert_eq!(manager.live_entry_count(), 16);
}

#[test]
fn lookup_prefers_a_usable_entry_over_a_refused_one_with_the_same_fingerprint() {
    let mut manager = PrefixCacheManager::new();
    // Stored first, owned by someone else: refused for owner-b.
    create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    let usable = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-b")),
    );
    let result = manager.lookup(&request_with(
        v2(&declared(), "scope-a"),
        declared(),
        Some("owner-b"),
    ));
    assert_eq!(result.kind, PrefixCacheMatchKind::ExactPrefixHit);
    assert_eq!(result.entry, Some(usable));
}

#[test]
fn bounded_index_keeps_reused_entries_warm() {
    let mut manager = PrefixCacheManager::new().with_max_entries(NonZeroUsize::new(2).unwrap());
    let policy = PrefixCachePolicy::default();
    // The hot entry is created first, so the identity order alone would evict it.
    let hot = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    let cold = create(
        &mut manager,
        entry_with(
            PrefixCacheFingerprint::from_compatibility(&[1], &declared(), "scope-a").unwrap(),
            Some("owner-a"),
        ),
    );
    // A refused lookup touches nothing.
    assert_eq!(
        manager
            .lookup(&request_with(
                v2(&declared(), "scope-a"),
                declared(),
                Some("owner-b")
            ))
            .kind,
        PrefixCacheMatchKind::PolicyDeniedHit
    );
    assert_eq!(manager.entry(&hot).unwrap().hit_count, 0);
    assert_eq!(manager.entry(&hot).unwrap().last_used_at_millis, 0);

    // Two successful lookups and one explicit reuse keep the hot entry warm.
    let hot_request = request_with(v2(&declared(), "scope-a"), declared(), Some("owner-a"));
    assert_eq!(manager.lookup(&hot_request).entry, Some(hot.clone()));
    assert_eq!(manager.lookup(&hot_request).entry, Some(hot.clone()));
    manager.validate_reuse(&hot, &hot_request).unwrap();
    let hot_entry = manager.entry(&hot).unwrap();
    assert_eq!(hot_entry.hit_count, 3);
    assert!(hot_entry.last_used_at_millis > manager.entry(&cold).unwrap().last_used_at_millis);

    let (_third, evicted) = manager
        .create_with_evictions(
            entry_with(
                PrefixCacheFingerprint::from_compatibility(&[2], &declared(), "scope-a").unwrap(),
                Some("owner-a"),
            ),
            &policy,
        )
        .unwrap();
    assert_eq!(evicted, vec![cold]);
    assert_eq!(
        manager.entry(&hot).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
}

#[test]
fn refused_admission_changes_no_observable_state() {
    let mut manager = PrefixCacheManager::new();
    let policy = PrefixCachePolicy::default();
    let ready = create(
        &mut manager,
        entry_with(v2(&declared(), "scope-a"), Some("owner-a")),
    );
    let invalid = create(
        &mut manager,
        entry_with(
            PrefixCacheFingerprint::from_compatibility(&[1], &declared(), "scope-a").unwrap(),
            Some("owner-a"),
        ),
    );
    manager.invalidate(&invalid).unwrap();
    manager.set_max_entries(Some(NonZeroUsize::new(1).unwrap()));
    let before = manager.clone();

    // The only reusable entry would be evicted, but the Invalid one stays live
    // and blocks admission: the whole create is refused before any eviction.
    let overflow = manager.create(
        entry_with(
            PrefixCacheFingerprint::from_compatibility(&[2], &declared(), "scope-a").unwrap(),
            Some("owner-a"),
        ),
        &policy,
    );
    assert_eq!(overflow, Err(PrefixCacheError::PrefixMemoryPressure));
    assert_eq!(manager, before);
    assert_eq!(
        manager.entry(&ready).unwrap().lifecycle,
        PrefixCacheLifecycleState::Ready
    );
}

#[test]
fn bounded_index_evicts_every_victim_an_admission_needs_in_lru_order() {
    let mut manager = PrefixCacheManager::new();
    let policy = PrefixCachePolicy::default();
    let mut recent = entry_with(v2(&declared(), "scope-a"), Some("owner-a"));
    recent.last_used_at_millis = 5;
    let recent = create(&mut manager, recent);
    let mut older = entry_with(
        PrefixCacheFingerprint::from_compatibility(&[1], &declared(), "scope-a").unwrap(),
        Some("owner-a"),
    );
    older.last_used_at_millis = 3;
    let older = create(&mut manager, older);
    manager.set_max_entries(Some(NonZeroUsize::new(1).unwrap()));

    let (_id, evicted) = manager
        .create_with_evictions(
            entry_with(
                PrefixCacheFingerprint::from_compatibility(&[2], &declared(), "scope-a").unwrap(),
                Some("owner-a"),
            ),
            &policy,
        )
        .unwrap();
    assert_eq!(evicted, vec![older, recent]);
    assert_eq!(manager.stats().capacity_evictions, 2);
}

// -- Lookup strategy comparison (task 2.1) ------------------------------------

/// A deterministic 64-bit linear congruential generator (Knuth's MMIX constants).
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % bound
    }

    fn tokens(&mut self, length: usize) -> Vec<TokenId> {
        (0..length).map(|_| self.below(512) as TokenId).collect()
    }
}

/// The declared compatibility of variant `variant` (four variants, by revision).
fn variant(variant: u64) -> PrefixCacheCompatibility {
    let mut compatibility = declared();
    compatibility.model_revision = Some(format!("m-r{variant}"));
    compatibility
}

fn indexed(tokens: Vec<TokenId>, variant_of: u64) -> IndexedPrefix {
    let fingerprint =
        PrefixCacheFingerprint::from_compatibility(&tokens, &variant(variant_of), "scope-a")
            .unwrap();
    IndexedPrefix {
        tokens,
        fingerprint,
    }
}

/// A synthetic prefix set. Entries form families that share a 48-token
/// prefix, each extended by its own tail of 4 to 31 tokens; entry `i` has
/// compatibility variant `i % 4`. Also returns the family prefixes.
fn synthetic_set(count: usize) -> (Vec<IndexedPrefix>, Vec<Vec<TokenId>>) {
    let mut rng = Lcg(0x5eed_0001);
    let families: Vec<Vec<TokenId>> = (0..(count / 8).max(1)).map(|_| rng.tokens(48)).collect();
    let entries = (0..count)
        .map(|index| {
            let mut tokens = families[index % families.len()].clone();
            let tail = 4 + rng.below(28) as usize;
            tokens.extend(rng.tokens(tail));
            indexed(tokens, (index % 4) as u64)
        })
        .collect();
    (entries, families)
}

/// One exact-identity query: the tokens and the fingerprint of the lookup.
struct ExactQuery {
    tokens: Vec<TokenId>,
    fingerprint: PrefixCacheFingerprint,
}

/// Queries over `entries`, a third each: an identical prefix (hit), the same
/// tokens under another compatibility (miss), and unseen tokens (miss).
fn exact_queries(entries: &[IndexedPrefix], count: usize) -> Vec<ExactQuery> {
    let mut rng = Lcg(0x5eed_0002);
    (0..count)
        .map(|query| {
            let entry = &entries[rng.below(entries.len() as u64) as usize];
            match query % 3 {
                0 => ExactQuery {
                    tokens: entry.tokens.clone(),
                    fingerprint: entry.fingerprint.clone(),
                },
                1 => ExactQuery {
                    tokens: entry.tokens.clone(),
                    fingerprint: PrefixCacheFingerprint::from_compatibility(
                        &entry.tokens,
                        &variant(9),
                        "scope-a",
                    )
                    .unwrap(),
                },
                _ => {
                    let tokens = rng.tokens(40);
                    let fingerprint =
                        PrefixCacheFingerprint::from_compatibility(&tokens, &variant(0), "scope-a")
                            .unwrap();
                    ExactQuery {
                        tokens,
                        fingerprint,
                    }
                }
            }
        })
        .collect()
}

/// Prompts over `entries` and `families`: an entry's tokens plus a tail (its
/// strict prefix is in the set), or a family prefix plus a tail (usually no
/// entry is a prefix of it).
fn prefix_prompts(
    entries: &[IndexedPrefix],
    families: &[Vec<TokenId>],
    count: usize,
) -> Vec<Vec<TokenId>> {
    let mut rng = Lcg(0x5eed_0003);
    (0..count)
        .map(|query| {
            let tail = 1 + rng.below(24) as usize;
            if query % 4 == 3 {
                let mut prompt = families[rng.below(families.len() as u64) as usize].clone();
                prompt.extend(rng.tokens(tail));
                prompt
            } else {
                let mut prompt = entries[rng.below(entries.len() as u64) as usize]
                    .tokens
                    .clone();
                prompt.extend(rng.tokens(tail));
                prompt
            }
        })
        .collect()
}

/// The brute-force answers both models must reproduce.
fn oracle_exact(entries: &[IndexedPrefix], query: &ExactQuery) -> Option<usize> {
    entries
        .iter()
        .position(|entry| entry.fingerprint == query.fingerprint)
}

fn oracle_longest(entries: &[IndexedPrefix], prompt: &[TokenId]) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (index, entry) in entries.iter().enumerate() {
        let strict = entry.tokens.len() < prompt.len();
        if strict
            && prompt.starts_with(&entry.tokens)
            && best.is_none_or(|(length, _)| entry.tokens.len() > length)
        {
            best = Some((entry.tokens.len(), index));
        }
    }
    best.map(|(_, index)| index)
}

/// The counted cost of both strategies over one prefix set and its queries.
#[derive(Debug)]
struct Comparison {
    entries: usize,
    scan_exact: LookupCost,
    trie_exact: LookupCost,
    scan_longest: LookupCost,
    trie_longest: LookupCost,
}

/// Runs both strategies on every query, checks each answer against the
/// oracle, and returns the counted costs.
fn compare_strategies(count: usize) -> Comparison {
    let (entries, families) = synthetic_set(count);
    let scan = ScanIndex::new(entries.clone());
    let trie = TrieIndex::new(entries.clone());
    let mut comparison = Comparison {
        entries: count,
        scan_exact: LookupCost::default(),
        trie_exact: LookupCost::default(),
        scan_longest: LookupCost::default(),
        trie_longest: LookupCost::default(),
    };
    for query in exact_queries(&entries, 200) {
        let expected = oracle_exact(&entries, &query);
        let by_scan = scan.exact(&query.fingerprint, &mut comparison.scan_exact);
        let by_trie = trie.exact(
            &query.tokens,
            &query.fingerprint,
            &mut comparison.trie_exact,
        );
        assert_eq!(by_scan, expected, "scan exact answer at {count} entries");
        assert_eq!(by_trie, expected, "trie exact answer at {count} entries");
    }
    for prompt in prefix_prompts(&entries, &families, 200) {
        let expected = oracle_longest(&entries, &prompt);
        let by_scan = scan.longest_prefix(&prompt, &mut comparison.scan_longest);
        let by_trie = trie.longest_prefix(&prompt, &mut comparison.trie_longest);
        assert_eq!(by_scan, expected, "scan longest answer at {count} entries");
        assert_eq!(by_trie, expected, "trie longest answer at {count} entries");
    }
    comparison
}

#[test]
fn lookup_strategies_return_the_oracle_answer_on_a_synthetic_prefix_set() {
    // Both strategies agree with a brute-force answer on every query, for
    // sets of 8 (the production step path's bound), 64 and 256 entries.
    for count in [8, 64, 256] {
        let comparison = compare_strategies(count);
        assert_eq!(comparison.scan_exact.lookups, 200);
        assert_eq!(comparison.trie_exact.lookups, 200);
    }
}

#[test]
fn lookup_strategies_break_ties_to_the_first_entry() {
    // Two entries with the same tokens under two compatibilities, and a
    // longer and a shorter prefix of the same prompt.
    let tokens: Vec<TokenId> = (0..12).collect();
    let entries = vec![
        indexed(tokens.clone(), 1),
        indexed(tokens[..6].to_vec(), 0),
        indexed(tokens.clone(), 2),
        indexed(tokens[..6].to_vec(), 0),
    ];
    let scan = ScanIndex::new(entries.clone());
    let trie = TrieIndex::new(entries.clone());
    let mut cost = LookupCost::default();
    let mut prompt = tokens.clone();
    prompt.push(99);
    assert_eq!(scan.longest_prefix(&prompt, &mut cost), Some(0));
    assert_eq!(trie.longest_prefix(&prompt, &mut cost), Some(0));
    // The same tokens under the second compatibility are the entry at 2.
    let query = &entries[2].fingerprint;
    assert_eq!(scan.exact(query, &mut cost), Some(2));
    assert_eq!(trie.exact(&tokens, query, &mut cost), Some(2));
    // A prompt equal to an entry is not a strict extension of it.
    assert_eq!(scan.longest_prefix(&tokens, &mut cost), Some(1));
    assert_eq!(trie.longest_prefix(&tokens, &mut cost), Some(1));
}

#[test]
fn counted_lookup_costs_on_a_synthetic_prefix_set() {
    // The benchmark: counted comparisons per lookup, not time. Printed with
    // `--nocapture`, and pinned here so a change to either strategy's counting
    // or work shows up.
    let mut rows = Vec::new();
    for count in [8, 64, 256] {
        let c = compare_strategies(count);
        rows.push(c);
    }
    for c in &rows {
        eprintln!(
            "entries={:>3} exact: scan {:>7} comparisons ({:.1}/lookup), trie {:>6} ({:.1}/lookup) | longest: scan {:>7} ({:.1}/lookup), trie {:>6} ({:.1}/lookup)",
            c.entries,
            c.scan_exact.comparisons(),
            c.scan_exact.comparisons() as f64 / c.scan_exact.lookups as f64,
            c.trie_exact.comparisons(),
            c.trie_exact.comparisons() as f64 / c.trie_exact.lookups as f64,
            c.scan_longest.comparisons(),
            c.scan_longest.comparisons() as f64 / c.scan_longest.lookups as f64,
            c.trie_longest.comparisons(),
            c.trie_longest.comparisons() as f64 / c.trie_longest.lookups as f64,
        );
    }
    let pinned: Vec<(u64, u64, u64, u64)> = rows
        .iter()
        .map(|c| {
            (
                c.scan_exact.comparisons(),
                c.trie_exact.comparisons(),
                c.scan_longest.comparisons(),
                c.trie_longest.comparisons(),
            )
        })
        .collect();
    assert_eq!(pinned, PINNED_LOOKUP_COSTS, "counted costs changed");
}

/// Counted costs (scan exact, trie exact, scan longest, trie longest) for the
/// set sizes of `counted_lookup_costs_on_a_synthetic_prefix_set`.
const PINNED_LOOKUP_COSTS: [(u64, u64, u64, u64); 3] = [
    (1375, 9217, 81255, 13029),
    (10535, 9492, 92108, 12972),
    (42343, 9679, 130436, 13255),
];
