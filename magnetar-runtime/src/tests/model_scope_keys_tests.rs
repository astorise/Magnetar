//! Model-scope keys for prefix and KV reuse (`multiplex-models-and-lora-adapters`,
//! task 3.1, cache identity half).
//!
//! Real code under test: `PrefixCacheFingerprint::from_compatibility` and
//! `PrefixCacheCompatibility::validate_reuse`, `PrefixCacheManager::lookup`,
//! `KvCacheCompatibility::validate_reuse` and `KvCacheManager::validate_reuse`,
//! fed with the scope string of `ModelBoundIdentity::cache_scope` from a real
//! `ModelWarmupTracker`.
//!
//! Not covered here: no production prefix or KV path sets `model_scope` yet,
//! so this proves the keys, not a Runtime reuse path.

use crate::*;

const TOKENS: &[TokenId] = &[11, 22, 33];

/// Fingerprint of the unscoped key (`model_scope: None`) computed by this
/// code. The `None` branch writes exactly the header that predates model
/// scopes, so this value is the pre-scope key.
const UNSCOPED_PREFIX_FINGERPRINT: &str =
    "sha256:ca7c8ec437334fe5b1c3b74dea8916ab9d79199706033b39cd229d42076cb3c5";

fn model_scope(model: &str, generation_bumps: u64) -> String {
    let mut tracker = ModelWarmupTracker::new(ManualWarmupClock::new(0));
    let id = ModelInstanceId::new(model).unwrap();
    tracker.register(&id).unwrap();
    for _ in 0..generation_bumps {
        tracker.invalidate(&id).unwrap();
    }
    tracker
        .identity(&id, "sha256:artifact-digest", "reference-cpu")
        .unwrap()
        .cache_scope()
}

fn prefix_compatibility(model: &str, scope: Option<String>) -> PrefixCacheCompatibility {
    let mut compatibility = PrefixCacheCompatibility::new(
        GenerationModelReference::LoadedModelContext(model.into()),
        TokenizerId::new("scope-tokenizer").unwrap(),
    );
    compatibility.model_revision = Some("r1".into());
    compatibility.tokenizer_revision = Some("t1".into());
    compatibility.template = Some("plain".into());
    compatibility.position_encoding = Some("rope".into());
    compatibility.attention_implementation = Some("reference".into());
    compatibility.model_scope = scope;
    compatibility
}

fn fingerprint(compatibility: &PrefixCacheCompatibility) -> PrefixCacheFingerprint {
    PrefixCacheFingerprint::from_compatibility(TOKENS, compatibility, "scope-a").unwrap()
}

fn entry_for(compatibility: &PrefixCacheCompatibility) -> PrefixCacheEntry {
    let mut entry = PrefixCacheEntry::new(
        PrefixCacheEntryId::new("placeholder").unwrap(),
        fingerprint(compatibility),
        compatibility.clone(),
        PrefixCacheBackingKvCache {
            cache: KvCacheId::new("scope-backing").unwrap(),
            lifecycle: KvCacheLifecycleState::Sealed,
            affinity: ResourceAffinity::new(FallbackClass::Transparent),
            provider: None,
            device: None,
            memory_allocation: None,
        },
    );
    entry.owner = Some("owner-a".into());
    entry.sharing = PrefixCacheSharingPolicy::PrivateOnly;
    entry
}

fn lookup(
    manager: &mut PrefixCacheManager,
    compatibility: &PrefixCacheCompatibility,
) -> PrefixCacheLookupResult {
    let fingerprint = fingerprint(compatibility);
    manager.lookup(&PrefixCacheLookupRequest {
        requested_prefix_token_length: fingerprint.token_length(),
        fingerprint,
        compatibility: compatibility.clone(),
        session: None,
        owner: Some("owner-a".into()),
        tenant: None,
        affinity: None,
        allow_partial: false,
    })
}

fn stored(manager: &mut PrefixCacheManager, compatibility: &PrefixCacheCompatibility) {
    manager
        .create(entry_for(compatibility), &PrefixCachePolicy::default())
        .unwrap();
}

fn kv_compatibility(model: &str, scope: Option<String>) -> KvCacheCompatibility {
    let mut compatibility = KvCacheCompatibility::new(
        GenerationModelReference::LoadedModelContext(model.into()),
        TokenizerId::new("scope-tokenizer").unwrap(),
    );
    compatibility.model_scope = scope;
    compatibility
}

fn kv_cache(compatibility: KvCacheCompatibility) -> KvCache {
    let layout = KvCacheLayoutMetadata::contiguous(1, 1, 1, 64, ComputeDType::Float32);
    KvCache::new(
        KvCacheId::new("unissued").unwrap(),
        KvCacheScope::Session,
        compatibility,
        layout,
    )
}

#[test]
fn same_prompt_under_two_model_scopes_does_not_hit() {
    let qwen = model_scope("qwen", 0);
    let llama = model_scope("llama", 0);
    assert_ne!(qwen, llama, "two models must have distinct cache scopes");

    let mut manager = PrefixCacheManager::new();
    stored(&mut manager, &prefix_compatibility("qwen", Some(qwen)));

    let other = prefix_compatibility("llama", Some(llama));
    assert_ne!(
        fingerprint(&other),
        fingerprint(&prefix_compatibility("qwen", Some(model_scope("qwen", 0)))),
        "the same tokens under another scope must fingerprint differently"
    );
    let result = lookup(&mut manager, &other);
    assert_eq!(result.kind, PrefixCacheMatchKind::Miss);
    assert_eq!(result.entry, None);
    assert_eq!(result.reusable_prefix_token_length, 0);
}

#[test]
fn same_model_scope_hits_the_entry() {
    let scope = model_scope("qwen", 0);
    let compatibility = prefix_compatibility("qwen", Some(scope));

    let mut manager = PrefixCacheManager::new();
    stored(&mut manager, &compatibility);
    let result = lookup(&mut manager, &compatibility);
    assert_eq!(result.kind, PrefixCacheMatchKind::ExactPrefixHit);
    assert_eq!(result.error, None);
    assert!(result.entry.is_some());
}

#[test]
fn unscoped_key_is_the_pre_scope_key_and_never_mixes_with_a_scoped_one() {
    let unscoped = prefix_compatibility("qwen", None);
    assert_eq!(
        fingerprint(&unscoped).value().as_str(),
        UNSCOPED_PREFIX_FINGERPRINT,
        "model_scope: None must keep the pre-scope key byte for byte"
    );
    assert_eq!(fingerprint(&unscoped).version(), PREFIX_FINGERPRINT_VERSION);

    let scoped = prefix_compatibility("qwen", Some(model_scope("qwen", 0)));
    assert_ne!(fingerprint(&unscoped), fingerprint(&scoped));

    let mut manager = PrefixCacheManager::new();
    stored(&mut manager, &unscoped);
    assert_eq!(
        lookup(&mut manager, &unscoped).kind,
        PrefixCacheMatchKind::ExactPrefixHit
    );
    assert_eq!(
        lookup(&mut manager, &scoped).kind,
        PrefixCacheMatchKind::Miss,
        "a scoped request never reuses an unscoped entry"
    );
}

#[test]
fn empty_declared_model_scope_fails_closed() {
    let empty = prefix_compatibility("qwen", Some(String::new()));
    assert_eq!(
        PrefixCacheFingerprint::from_compatibility(TOKENS, &empty, "scope-a"),
        Err(PrefixCacheError::PrefixFingerprintIncomplete)
    );
}

#[test]
fn stale_model_scope_after_a_reload_is_refused() {
    // Generation 0 is the scope the prefix was written under.
    let before_reload = model_scope("qwen", 0);
    // A reload is an invalidation, which bumps the generation.
    let after_reload = model_scope("qwen", 1);
    assert_ne!(before_reload, after_reload);

    let written = prefix_compatibility("qwen", Some(before_reload));
    let current = prefix_compatibility("qwen", Some(after_reload));

    let mut manager = PrefixCacheManager::new();
    stored(&mut manager, &written);
    let result = lookup(&mut manager, &current);
    assert_eq!(result.kind, PrefixCacheMatchKind::Miss);
    assert_eq!(result.entry, None);

    // Even if the fingerprint matched, the compatibility check refuses it.
    assert_eq!(
        written.validate_reuse(&current),
        Err(PrefixCacheError::PrefixModelMismatch)
    );
}

#[test]
fn kv_reuse_requires_the_same_model_scope() {
    let scope_a = model_scope("qwen", 0);
    let scope_b = model_scope("llama", 0);
    let stale = model_scope("qwen", 1);

    let mut manager = KvCacheManager::new();
    let id = manager
        .create(kv_cache(kv_compatibility("qwen", Some(scope_a.clone()))))
        .unwrap();
    manager.prefill_completed(&id, 4).unwrap();

    assert_eq!(
        manager.validate_reuse(&id, &kv_compatibility("qwen", Some(scope_a)), None),
        Ok(())
    );
    assert_eq!(
        manager.validate_reuse(&id, &kv_compatibility("llama", Some(scope_b)), None),
        Err(KvCacheError::CacheModelMismatch)
    );
    assert_eq!(
        manager.validate_reuse(&id, &kv_compatibility("qwen", Some(stale)), None),
        Err(KvCacheError::CacheModelMismatch),
        "a stale scope after a reload is refused"
    );
    assert_eq!(
        manager.validate_reuse(&id, &kv_compatibility("qwen", None), None),
        Err(KvCacheError::CacheModelMismatch),
        "a scoped cache is never reused unscoped"
    );
}

#[test]
fn unscoped_kv_cache_is_refused_under_a_declared_scope() {
    let mut manager = KvCacheManager::new();
    let id = manager
        .create(kv_cache(kv_compatibility("qwen", None)))
        .unwrap();
    manager.prefill_completed(&id, 4).unwrap();

    assert_eq!(
        manager.validate_reuse(&id, &kv_compatibility("qwen", None), None),
        Ok(())
    );
    assert_eq!(
        manager.validate_reuse(
            &id,
            &kv_compatibility("qwen", Some(model_scope("qwen", 0))),
            None
        ),
        Err(KvCacheError::CacheModelMismatch)
    );
}
