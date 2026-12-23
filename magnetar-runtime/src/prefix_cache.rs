//! Runtime-owned Prefix Cache contracts.
//!
//! Prefix Cache is the index and policy layer above sealed KV cache state. It
//! owns opaque entry identity, token-derived fingerprints, compatibility
//! checks, sharing/privacy policy, lifecycle, memory accounting, resource
//! affinity, eviction, invalidation, and redacted observations. It never stores
//! raw prompt text or exposes raw token sequences or raw KV cache contents by
//! default.

use crate::{
    AdapterSetId, DeviceBinding, FallbackClass, GenerationModelReference, InferenceSessionId,
    KvCache, KvCacheId, KvCacheLifecycleState, MemoryAllocationClass, MemoryAllocationId,
    MemoryAllocationLifetime, MemoryAllocationOwner, MemoryAllocationRequest, MemoryDTypeRelation,
    MemoryManager, MemoryPlacement, PrefixFingerprint, ProviderBinding, ResourceAffinity, TokenId,
    TokenizerId,
};
use std::{collections::BTreeMap, error::Error, fmt, num::NonZeroUsize};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PrefixCacheEntryId(String);

impl PrefixCacheEntryId {
    pub fn new(value: impl Into<String>) -> Result<Self, PrefixCacheError> {
        let value = value.into();
        validate_prefix_cache_identity(&value)?;
        Ok(Self(value))
    }

    pub(crate) fn runtime_issued(sequence: u64) -> Self {
        Self(format!("prefix-cache-{sequence}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PrefixCacheEntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Version of the compatibility fingerprint built by
/// [`PrefixCacheFingerprint::from_compatibility`] (D07). The version is hashed
/// into the fingerprint and compared on lookup, so a fingerprint of another
/// version never matches: a different version means no reuse.
pub const PREFIX_FINGERPRINT_VERSION: u32 = 2;

/// Version of the token-only fingerprint built by
/// [`PrefixCacheFingerprint::from_validated_tokens`]. It binds tokens, model key
/// and tokenizer only, so it never matches a version-2 fingerprint.
pub const LEGACY_PREFIX_FINGERPRINT_VERSION: u32 = 1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheFingerprint {
    value: PrefixFingerprint,
    token_length: u32,
    version: u32,
}

impl PrefixCacheFingerprint {
    /// The legacy token-only fingerprint (version 1). Kept for callers that
    /// bind only tokens, model key and tokenizer.
    pub fn from_validated_tokens(
        token_ids: &[TokenId],
        model_key: &str,
        tokenizer: &TokenizerId,
    ) -> Self {
        Self {
            value: PrefixFingerprint::from_tokens(token_ids, model_key, tokenizer),
            token_length: token_ids.len() as u32,
            version: LEGACY_PREFIX_FINGERPRINT_VERSION,
        }
    }

    /// The versioned compatibility fingerprint (D07, version
    /// [`PREFIX_FINGERPRINT_VERSION`]). It binds the tokens to every field of
    /// `compatibility` (model and revision, tokenizer and revision, template,
    /// position encoding, attention implementation, KV dtype/layout, adapter
    /// set) and to `sharing_scope`, each length-prefixed so that no two
    /// different field sets encode alike.
    ///
    /// Fails closed: the fingerprint is refused when a field that must be
    /// declared is absent, or the scope is empty, since an absent field could
    /// otherwise match a prefix computed under a different one.
    pub fn from_compatibility(
        token_ids: &[TokenId],
        compatibility: &PrefixCacheCompatibility,
        sharing_scope: &str,
    ) -> Result<Self, PrefixCacheError> {
        let header = compatibility.canonical_header(sharing_scope)?;
        Ok(Self {
            value: PrefixFingerprint::from_tokens(token_ids, &header, &compatibility.tokenizer),
            token_length: token_ids.len() as u32,
            version: PREFIX_FINGERPRINT_VERSION,
        })
    }

    pub fn value(&self) -> &PrefixFingerprint {
        &self.value
    }

    pub const fn token_length(&self) -> u32 {
        self.token_length
    }

    pub const fn version(&self) -> u32 {
        self.version
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PrefixCacheLifecycleState {
    Creating,
    Ready,
    Sealed,
    Active,
    Stale,
    Invalid,
    Evicting,
    Evicted,
    Released,
    Failed,
}

impl PrefixCacheLifecycleState {
    pub const fn reusable(self) -> bool {
        matches!(self, Self::Ready | Self::Sealed | Self::Active)
    }

    pub const fn allows_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Creating, Self::Ready)
                | (Self::Creating, Self::Failed)
                | (Self::Ready, Self::Sealed)
                | (Self::Ready, Self::Active)
                | (Self::Ready, Self::Stale)
                | (Self::Ready, Self::Invalid)
                | (Self::Ready, Self::Evicting)
                | (Self::Ready, Self::Released)
                | (Self::Sealed, Self::Active)
                | (Self::Sealed, Self::Stale)
                | (Self::Sealed, Self::Invalid)
                | (Self::Sealed, Self::Evicting)
                | (Self::Sealed, Self::Released)
                | (Self::Active, Self::Sealed)
                | (Self::Active, Self::Stale)
                | (Self::Active, Self::Invalid)
                | (Self::Active, Self::Released)
                | (Self::Stale, Self::Ready)
                | (Self::Stale, Self::Invalid)
                | (Self::Stale, Self::Evicting)
                | (Self::Invalid, Self::Released)
                | (Self::Evicting, Self::Evicted)
                | (Self::Evicting, Self::Released)
                | (Self::Evicted, Self::Released)
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PrefixCacheScope {
    Operation,
    Session,
    ModelInstance,
    Runtime,
    Tenant,
    Private,
    Shared,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixCacheSharingPolicy {
    PrivateOnly,
    SessionLocal,
    Tenant,
    Runtime,
    SharedAuthorized,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCachePrivacyPolicy {
    pub raw_prompt_storage_allowed: bool,
    pub raw_prompt_logging_allowed: bool,
    pub raw_token_export_allowed: bool,
    pub raw_kv_cache_export_allowed: bool,
    pub redacted_diagnostics: bool,
}

impl Default for PrefixCachePrivacyPolicy {
    fn default() -> Self {
        Self {
            raw_prompt_storage_allowed: false,
            raw_prompt_logging_allowed: false,
            raw_token_export_allowed: false,
            raw_kv_cache_export_allowed: false,
            redacted_diagnostics: true,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCachePolicy {
    pub enabled: bool,
    pub allow_partial_reuse: bool,
    pub require_sealed_kv_cache_for_sharing: bool,
    pub sharing: PrefixCacheSharingPolicy,
    pub privacy: PrefixCachePrivacyPolicy,
    pub max_memory_bytes: Option<u64>,
    pub max_prefix_tokens: Option<u32>,
    pub ttl_millis: Option<u64>,
    pub idle_ttl_millis: Option<u64>,
    pub persist_after_session_close: bool,
}

impl Default for PrefixCachePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            allow_partial_reuse: false,
            require_sealed_kv_cache_for_sharing: true,
            sharing: PrefixCacheSharingPolicy::PrivateOnly,
            privacy: PrefixCachePrivacyPolicy::default(),
            max_memory_bytes: None,
            max_prefix_tokens: None,
            ttl_millis: None,
            idle_ttl_millis: None,
            persist_after_session_close: false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheCompatibility {
    pub model: GenerationModelReference,
    pub model_revision: Option<String>,
    pub tokenizer: TokenizerId,
    pub tokenizer_revision: Option<String>,
    pub template: Option<String>,
    pub position_encoding: Option<String>,
    pub attention_implementation: Option<String>,
    /// The KV precision of the history the prefix was written in, named as
    /// `KvCacheCompatibility::quantization_mode` names it
    /// (`quantize-kv-history` 1.3); `None` for f32 history.
    pub quantization_mode: Option<String>,
    /// The active adapter set the prefix history was computed under. An
    /// absent set and the empty set are the same: no adapter contributes.
    pub adapter: Option<AdapterSetId>,
    /// The model-instance identity scope the prefix history was computed under
    /// (`ModelBoundIdentity::cache_scope`). It changes on reload, invalidation,
    /// adapter activation or semantic mutation, so a prefix written under one
    /// scope is never reused under another. `None` is the unscoped key that
    /// predates model scopes: its fingerprint bytes are unchanged.
    pub model_scope: Option<String>,
    /// How the KV history the prefix was written in is laid out, when it is not
    /// in-place contiguous rows. `None` is that layout: its fingerprint bytes
    /// are unchanged.
    pub kv_layout: Option<String>,
}

impl PrefixCacheCompatibility {
    pub fn new(model: GenerationModelReference, tokenizer: TokenizerId) -> Self {
        Self {
            model,
            model_revision: None,
            tokenizer,
            tokenizer_revision: None,
            template: None,
            position_encoding: None,
            attention_implementation: None,
            quantization_mode: None,
            adapter: None,
            model_scope: None,
            kv_layout: None,
        }
    }

    pub fn validate_reuse(&self, requested: &Self) -> Result<(), PrefixCacheError> {
        if self.model != requested.model || self.model_revision != requested.model_revision {
            return Err(PrefixCacheError::PrefixModelMismatch);
        }
        if self.model_scope != requested.model_scope {
            return Err(PrefixCacheError::PrefixModelMismatch);
        }
        if self.tokenizer != requested.tokenizer
            || self.tokenizer_revision != requested.tokenizer_revision
        {
            return Err(PrefixCacheError::PrefixTokenizerMismatch);
        }
        if self.template != requested.template {
            return Err(PrefixCacheError::PrefixTemplateMismatch);
        }
        if self.position_encoding != requested.position_encoding {
            return Err(PrefixCacheError::PrefixPositionMismatch);
        }
        if self.attention_implementation != requested.attention_implementation {
            return Err(PrefixCacheError::PrefixEntryIncompatible);
        }
        if self.kv_layout != requested.kv_layout {
            return Err(PrefixCacheError::PrefixEntryIncompatible);
        }
        if self.quantization_mode != requested.quantization_mode {
            return Err(PrefixCacheError::PrefixKvPrecisionMismatch);
        }
        if AdapterSetId::effective(self.adapter.as_ref())
            != AdapterSetId::effective(requested.adapter.as_ref())
        {
            return Err(PrefixCacheError::PrefixAdapterMismatch);
        }
        Ok(())
    }

    /// The canonical field encoding hashed into a version-2 fingerprint. Every
    /// field is written as `name=len:value;`, so values cannot run into one
    /// another. An absent adapter set and the empty set encode alike, as they
    /// do in [`Self::validate_reuse`]. An absent KV quantization mode encodes as
    /// `f32`, the history it stands for.
    ///
    /// Fails closed with [`PrefixCacheError::PrefixFingerprintIncomplete`] when
    /// a field that must be declared is absent, or the sharing scope is empty.
    fn canonical_header(&self, sharing_scope: &str) -> Result<String, PrefixCacheError> {
        let (Some(model_revision), Some(tokenizer_revision), Some(template)) = (
            declared_field(&self.model_revision),
            declared_field(&self.tokenizer_revision),
            declared_field(&self.template),
        ) else {
            return Err(PrefixCacheError::PrefixFingerprintIncomplete);
        };
        let (Some(position), Some(attention)) = (
            declared_field(&self.position_encoding),
            declared_field(&self.attention_implementation),
        ) else {
            return Err(PrefixCacheError::PrefixFingerprintIncomplete);
        };
        if sharing_scope.is_empty() {
            return Err(PrefixCacheError::PrefixFingerprintIncomplete);
        }
        let dtype = self.quantization_mode.as_deref().unwrap_or("f32");
        let adapter = AdapterSetId::effective(self.adapter.as_ref())
            .map_or("none", |set| set.as_str())
            .to_owned();
        let mut header = String::new();
        push_canonical_field(
            &mut header,
            "fingerprint",
            &PREFIX_FINGERPRINT_VERSION.to_string(),
        );
        push_canonical_field(&mut header, "model", &format!("{:?}", self.model));
        push_canonical_field(&mut header, "model-revision", model_revision);
        push_canonical_field(&mut header, "tokenizer", self.tokenizer.as_str());
        push_canonical_field(&mut header, "tokenizer-revision", tokenizer_revision);
        push_canonical_field(&mut header, "template", template);
        push_canonical_field(&mut header, "position", position);
        push_canonical_field(&mut header, "attention", attention);
        push_canonical_field(&mut header, "dtype", dtype);
        push_canonical_field(&mut header, "adapter", &adapter);
        // Written only when a model scope is declared, so an unscoped header
        // (`None`) is byte-identical to the header before model scopes existed.
        // A declared but empty scope fails closed, like any other empty field.
        if let Some(model_scope) = &self.model_scope {
            if model_scope.is_empty() {
                return Err(PrefixCacheError::PrefixFingerprintIncomplete);
            }
            push_canonical_field(&mut header, "model-scope", model_scope);
        }
        // Likewise written only when declared: `None` is in-place rows.
        if let Some(kv_layout) = &self.kv_layout {
            if kv_layout.is_empty() {
                return Err(PrefixCacheError::PrefixFingerprintIncomplete);
            }
            push_canonical_field(&mut header, "kv-layout", kv_layout);
        }
        push_canonical_field(&mut header, "scope", sharing_scope);
        Ok(header)
    }
}

/// A field that is declared: present and not empty.
fn declared_field(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|value| !value.is_empty())
}

fn push_canonical_field(header: &mut String, name: &str, value: &str) {
    header.push_str(&format!("{name}={}:{value};", value.len()));
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheBackingKvCache {
    pub cache: KvCacheId,
    pub lifecycle: KvCacheLifecycleState,
    pub affinity: ResourceAffinity,
    pub provider: Option<ProviderBinding>,
    pub device: Option<DeviceBinding>,
    pub memory_allocation: Option<MemoryAllocationId>,
}

impl PrefixCacheBackingKvCache {
    pub fn from_kv_cache(cache: &KvCache) -> Self {
        Self {
            cache: cache.id.clone(),
            lifecycle: cache.lifecycle,
            affinity: cache.residency.affinity.clone(),
            provider: cache.residency.provider.clone(),
            device: cache.residency.device.clone(),
            memory_allocation: cache.residency.memory_allocation,
        }
    }

    pub fn validate_reusable(&self) -> Result<(), PrefixCacheError> {
        match self.lifecycle {
            KvCacheLifecycleState::Sealed => Ok(()),
            KvCacheLifecycleState::Evicted => Err(PrefixCacheError::PrefixEvicted),
            KvCacheLifecycleState::Invalid => Err(PrefixCacheError::PrefixBackingCacheInvalid),
            KvCacheLifecycleState::Released => Err(PrefixCacheError::PrefixBackingCacheMissing),
            _ => Err(PrefixCacheError::PrefixEntryIncompatible),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheEntry {
    pub id: PrefixCacheEntryId,
    pub lifecycle: PrefixCacheLifecycleState,
    pub fingerprint: PrefixCacheFingerprint,
    pub prefix_token_length: u32,
    pub compatibility: PrefixCacheCompatibility,
    pub session: Option<InferenceSessionId>,
    pub owner: Option<String>,
    pub tenant: Option<String>,
    pub scope: PrefixCacheScope,
    pub sharing: PrefixCacheSharingPolicy,
    pub privacy: PrefixCachePrivacyPolicy,
    pub backing_kv_cache: PrefixCacheBackingKvCache,
    pub memory_estimate_bytes: u64,
    pub memory_allocation: Option<MemoryAllocationId>,
    pub position_start: u64,
    pub position_end_exclusive: u64,
    pub created_at_millis: u64,
    pub last_used_at_millis: u64,
    pub hit_count: u64,
    pub eviction_priority: u8,
}

impl PrefixCacheEntry {
    pub fn new(
        id: PrefixCacheEntryId,
        fingerprint: PrefixCacheFingerprint,
        compatibility: PrefixCacheCompatibility,
        backing_kv_cache: PrefixCacheBackingKvCache,
    ) -> Self {
        Self {
            id,
            lifecycle: PrefixCacheLifecycleState::Creating,
            prefix_token_length: fingerprint.token_length(),
            fingerprint,
            compatibility,
            session: None,
            owner: None,
            tenant: None,
            scope: PrefixCacheScope::Private,
            sharing: PrefixCacheSharingPolicy::PrivateOnly,
            privacy: PrefixCachePrivacyPolicy::default(),
            backing_kv_cache,
            memory_estimate_bytes: 256,
            memory_allocation: None,
            position_start: 0,
            position_end_exclusive: 0,
            created_at_millis: 0,
            last_used_at_millis: 0,
            hit_count: 0,
            eviction_priority: 0,
        }
    }

    pub fn with_session(mut self, session: InferenceSessionId) -> Self {
        self.session = Some(session);
        self.scope = PrefixCacheScope::Session;
        self.sharing = PrefixCacheSharingPolicy::SessionLocal;
        self
    }

    pub fn with_policy(mut self, policy: &PrefixCachePolicy) -> Self {
        self.sharing = policy.sharing;
        self.privacy = policy.privacy.clone();
        self
    }

    pub fn transition_to(
        &mut self,
        next: PrefixCacheLifecycleState,
    ) -> Result<(), PrefixCacheError> {
        if self.lifecycle.allows_transition_to(next) {
            self.lifecycle = next;
            Ok(())
        } else {
            Err(PrefixCacheError::PrefixInvalid)
        }
    }

    pub fn allocation_request(&self) -> MemoryAllocationRequest {
        let mut request = MemoryAllocationRequest::new(
            MemoryAllocationClass::PrefixCache,
            self.memory_estimate_bytes,
            MemoryPlacement::HostOrdinary,
            self.session
                .as_ref()
                .map(|session| MemoryAllocationOwner::Session(session.as_str().into()))
                .unwrap_or(MemoryAllocationOwner::Runtime),
        )
        .with_affinity(ResourceAffinity::new(FallbackClass::Transparent))
        .with_dtype_relation(MemoryDTypeRelation::new(
            crate::DTypeDescriptor::portable(crate::ComputeDType::UInt8),
            crate::DTypeDescriptor::portable(crate::ComputeDType::UInt8),
        ));
        request.lifetime = match self.scope {
            PrefixCacheScope::Operation => MemoryAllocationLifetime::Operation,
            PrefixCacheScope::Session => MemoryAllocationLifetime::Session,
            PrefixCacheScope::ModelInstance
            | PrefixCacheScope::Runtime
            | PrefixCacheScope::Tenant
            | PrefixCacheScope::Private
            | PrefixCacheScope::Shared => MemoryAllocationLifetime::Runtime,
        };
        request
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheLookupRequest {
    pub fingerprint: PrefixCacheFingerprint,
    pub compatibility: PrefixCacheCompatibility,
    pub requested_prefix_token_length: u32,
    pub session: Option<InferenceSessionId>,
    pub owner: Option<String>,
    pub tenant: Option<String>,
    pub affinity: Option<ResourceAffinity>,
    pub allow_partial: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixCacheMatchKind {
    Miss,
    ExactPrefixHit,
    PartialPrefixHit,
    IncompatibleHit,
    PolicyDeniedHit,
    StaleHit,
    EvictedHit,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheLookupResult {
    pub kind: PrefixCacheMatchKind,
    pub entry: Option<PrefixCacheEntryId>,
    pub reusable_prefix_token_length: u32,
    pub error: Option<PrefixCacheError>,
}

impl PrefixCacheLookupResult {
    pub fn miss() -> Self {
        Self {
            kind: PrefixCacheMatchKind::Miss,
            entry: None,
            reusable_prefix_token_length: 0,
            error: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixCacheObservationKind {
    Lookup,
    Hit,
    Miss,
    PartialHit,
    PolicyDeniedHit,
    IncompatibleHit,
    EntryCreated,
    EntrySealed,
    EntryReused,
    EntryInvalidated,
    EntryEvicted,
    BackingKvCacheMissing,
    SharingDenied,
    PrivacyRedaction,
    MemoryPressureEviction,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheObservation {
    pub kind: PrefixCacheObservationKind,
    pub entry: Option<PrefixCacheEntryId>,
    pub message: String,
    pub prefix_token_length: Option<u32>,
    pub raw_prompt_available: bool,
    pub raw_token_sequence_available: bool,
    pub raw_kv_cache_available: bool,
}

impl PrefixCacheObservation {
    pub fn redacted(
        kind: PrefixCacheObservationKind,
        entry: Option<PrefixCacheEntryId>,
        message: impl Into<String>,
        prefix_token_length: Option<u32>,
    ) -> Self {
        Self {
            kind,
            entry,
            message: message.into(),
            prefix_token_length,
            raw_prompt_available: false,
            raw_token_sequence_available: false,
            raw_kv_cache_available: false,
        }
    }
}

/// Lookup counters of a [`PrefixCacheManager`]. These count lookups, not
/// prefill work: a hit means the index named a reusable entry, and nothing here
/// measures tokens or time actually saved (that is reported by the batch path).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixCacheStats {
    /// Every call to [`PrefixCacheManager::lookup`].
    pub lookups: u64,
    /// Lookups that returned a reusable exact-length entry.
    pub exact_hits: u64,
    /// Lookups that returned a reusable shorter prefix (only when partial reuse
    /// was requested).
    pub partial_hits: u64,
    /// Lookups that found no candidate entry.
    pub misses: u64,
    /// Lookups that found a candidate but refused it (incompatible, denied by
    /// policy, stale, evicted or invalid). Each is a safe miss.
    pub safe_misses: u64,
    /// Entries evicted to keep the index within its bound.
    pub capacity_evictions: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCacheManager {
    next_id: u64,
    entries: BTreeMap<PrefixCacheEntryId, PrefixCacheEntry>,
    observations: Vec<PrefixCacheObservation>,
    max_entries: Option<NonZeroUsize>,
    stats: PrefixCacheStats,
    /// Logical use clock: the manager has no time source, so a successful reuse
    /// stamps the entry with a value past every stamp seen so far.
    access_clock: u64,
}

impl Default for PrefixCacheManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixCacheManager {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            entries: BTreeMap::new(),
            observations: Vec::new(),
            max_entries: None,
            stats: PrefixCacheStats::default(),
            access_clock: 0,
        }
    }

    /// Bounds the index to `max_entries` live entries. Creating an entry past
    /// the bound evicts the least recently used reusable entry (`Ready`,
    /// `Sealed` or `Stale`; an `Active` entry is never evicted). When none can
    /// be evicted, creation fails with [`PrefixCacheError::PrefixMemoryPressure`].
    pub fn with_max_entries(mut self, max_entries: NonZeroUsize) -> Self {
        self.max_entries = Some(max_entries);
        self
    }

    /// Sets or clears the index bound (see [`Self::with_max_entries`]). Clearing
    /// it does not evict anything; a later create past a bound does.
    pub fn set_max_entries(&mut self, max_entries: Option<NonZeroUsize>) {
        self.max_entries = max_entries;
    }

    pub fn max_entries(&self) -> Option<NonZeroUsize> {
        self.max_entries
    }

    /// The lookup counters since the manager was created.
    pub fn stats(&self) -> PrefixCacheStats {
        self.stats
    }

    /// Entries that are not terminal (`Evicted`, `Released`): the ones that
    /// occupy the index bound.
    fn live_entry_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| {
                !matches!(
                    entry.lifecycle,
                    PrefixCacheLifecycleState::Evicted | PrefixCacheLifecycleState::Released
                )
            })
            .count()
    }

    pub fn entries(&self) -> impl Iterator<Item = &PrefixCacheEntry> {
        self.entries.values()
    }

    pub fn observations(&self) -> &[PrefixCacheObservation] {
        &self.observations
    }

    pub fn entry(&self, id: &PrefixCacheEntryId) -> Result<&PrefixCacheEntry, PrefixCacheError> {
        self.entries
            .get(id)
            .ok_or(PrefixCacheError::PrefixEntryNotFound)
    }

    pub fn entry_mut(
        &mut self,
        id: &PrefixCacheEntryId,
    ) -> Result<&mut PrefixCacheEntry, PrefixCacheError> {
        self.entries
            .get_mut(id)
            .ok_or(PrefixCacheError::PrefixEntryNotFound)
    }

    pub fn create(
        &mut self,
        entry: PrefixCacheEntry,
        policy: &PrefixCachePolicy,
    ) -> Result<PrefixCacheEntryId, PrefixCacheError> {
        self.create_with_evictions(entry, policy)
            .map(|(id, _evicted)| id)
    }

    /// Creates an entry as [`Self::create`] does, and also returns the entries
    /// evicted to keep the index within its bound. A caller that holds memory
    /// for those entries releases it.
    pub fn create_with_evictions(
        &mut self,
        mut entry: PrefixCacheEntry,
        policy: &PrefixCachePolicy,
    ) -> Result<(PrefixCacheEntryId, Vec<PrefixCacheEntryId>), PrefixCacheError> {
        if !policy.enabled {
            return Err(PrefixCacheError::PrefixCacheDisabled);
        }
        if let Some(max_tokens) = policy.max_prefix_tokens
            && entry.prefix_token_length > max_tokens
        {
            return Err(PrefixCacheError::PrefixPolicyDenied);
        }
        if let Some(max_bytes) = policy.max_memory_bytes
            && entry.memory_estimate_bytes > max_bytes
        {
            return Err(PrefixCacheError::PrefixMemoryPressure);
        }
        if policy.require_sealed_kv_cache_for_sharing
            && !matches!(
                entry.backing_kv_cache.lifecycle,
                KvCacheLifecycleState::Sealed
            )
            && !matches!(entry.sharing, PrefixCacheSharingPolicy::PrivateOnly)
        {
            return Err(PrefixCacheError::PrefixEntryIncompatible);
        }
        let evicted = self.make_room()?;
        let id = PrefixCacheEntryId::runtime_issued(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        entry.id = id.clone();
        entry.lifecycle = PrefixCacheLifecycleState::Ready;
        self.entries.insert(id.clone(), entry);
        self.observe(
            PrefixCacheObservationKind::EntryCreated,
            Some(id.clone()),
            "prefix cache entry created",
            None,
        );
        Ok((id, evicted))
    }

    /// Makes room for one entry under the bound. Terminal entries (`Evicted`,
    /// `Released`) are dropped first, since they can never be reused; then the
    /// least recently used reusable entries are evicted until the live count
    /// is below the bound. Returns the evicted identities.
    fn make_room(&mut self) -> Result<Vec<PrefixCacheEntryId>, PrefixCacheError> {
        let Some(max_entries) = self.max_entries else {
            return Ok(Vec::new());
        };
        // Choose every victim before mutating anything: when the bound cannot be
        // met, the refusal leaves the index exactly as it was.
        let needed = (self.live_entry_count() + 1).saturating_sub(max_entries.get());
        let mut candidates = self
            .entries
            .values()
            .filter(|entry| {
                matches!(
                    entry.lifecycle,
                    PrefixCacheLifecycleState::Ready
                        | PrefixCacheLifecycleState::Sealed
                        | PrefixCacheLifecycleState::Stale
                )
            })
            .collect::<Vec<_>>();
        if candidates.len() < needed {
            return Err(PrefixCacheError::PrefixMemoryPressure);
        }
        // A stable sort keeps identity order among equal stamps.
        candidates.sort_by_key(|entry| (entry.last_used_at_millis, entry.hit_count));
        let victims = candidates
            .into_iter()
            .take(needed)
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>();
        self.entries.retain(|_, entry| {
            !matches!(
                entry.lifecycle,
                PrefixCacheLifecycleState::Evicted | PrefixCacheLifecycleState::Released
            )
        });
        // Every victim was chosen in a reusable state, which may move to Evicting.
        for victim in &victims {
            self.evict(victim)?;
            self.stats.capacity_evictions += 1;
        }
        Ok(victims)
    }

    /// Records a successful reuse of `id`: its stamp moves past every stamp so
    /// far and its hit count grows, so the LRU policy keeps hot prefixes.
    fn touch(&mut self, id: &PrefixCacheEntryId) {
        if let Some(entry) = self.entries.get_mut(id) {
            self.access_clock = self
                .access_clock
                .max(entry.last_used_at_millis)
                .saturating_add(1);
            entry.last_used_at_millis = self.access_clock;
            entry.hit_count = entry.hit_count.saturating_add(1);
        }
    }

    pub fn allocate_memory(
        &mut self,
        id: &PrefixCacheEntryId,
        memory: &mut MemoryManager,
    ) -> Result<MemoryAllocationId, PrefixCacheError> {
        let request = self.entry(id)?.allocation_request();
        let allocation = memory
            .allocate(request)
            .map_err(|_| PrefixCacheError::PrefixAllocationFailed)?;
        self.entry_mut(id)?.memory_allocation = Some(allocation.id);
        Ok(allocation.id)
    }

    pub fn lookup(&mut self, request: &PrefixCacheLookupRequest) -> PrefixCacheLookupResult {
        self.observe(
            PrefixCacheObservationKind::Lookup,
            None,
            "prefix cache lookup",
            Some(request.requested_prefix_token_length),
        );
        self.stats.lookups += 1;
        // Among entries with the same fingerprint, the first one the request may
        // reuse wins. Refusals carry no entry identity, so a refused candidate
        // is reported only when no entry is usable.
        let mut refused = None;
        let mut partial_candidate = None;
        for (id, entry) in &self.entries {
            if entry.fingerprint != request.fingerprint {
                if request.allow_partial
                    && entry.fingerprint.version() == request.fingerprint.version()
                    && entry.prefix_token_length < request.requested_prefix_token_length
                    && entry.compatibility == request.compatibility
                {
                    partial_candidate = Some(id.clone());
                }
                continue;
            }
            let result = self.validate_entry_for_request(id, request);
            if result.error.is_none() {
                return self.finish_lookup(result);
            }
            refused.get_or_insert(result);
        }
        if let Some(result) = refused {
            return self.finish_lookup(result);
        }
        if let Some(id) = partial_candidate {
            let result = self.validate_entry_for_request(&id, request);
            let result = if result.kind == PrefixCacheMatchKind::ExactPrefixHit {
                PrefixCacheLookupResult {
                    kind: PrefixCacheMatchKind::PartialPrefixHit,
                    ..result
                }
            } else {
                result
            };
            return self.finish_lookup(result);
        }
        self.finish_lookup(PrefixCacheLookupResult::miss())
    }

    /// Counts a lookup outcome, records its observation and returns it.
    fn finish_lookup(&mut self, result: PrefixCacheLookupResult) -> PrefixCacheLookupResult {
        match (result.kind, result.error.is_none()) {
            (PrefixCacheMatchKind::ExactPrefixHit, true) => self.stats.exact_hits += 1,
            (PrefixCacheMatchKind::PartialPrefixHit, true) => self.stats.partial_hits += 1,
            (PrefixCacheMatchKind::Miss, _) => self.stats.misses += 1,
            _ => self.stats.safe_misses += 1,
        }
        if result.error.is_none()
            && matches!(
                result.kind,
                PrefixCacheMatchKind::ExactPrefixHit | PrefixCacheMatchKind::PartialPrefixHit
            )
            && let Some(id) = result.entry.clone()
        {
            self.touch(&id);
        }
        self.observe_lookup_result(&result);
        result
    }

    pub fn validate_reuse(
        &mut self,
        id: &PrefixCacheEntryId,
        request: &PrefixCacheLookupRequest,
    ) -> Result<(), PrefixCacheError> {
        let result = self.validate_entry_for_request(id, request);
        self.observe_lookup_result(&result);
        match result.error {
            Some(error) => Err(error),
            None => {
                self.touch(id);
                Ok(())
            }
        }
    }

    pub fn mark_backing_kv_cache_state(
        &mut self,
        cache: &KvCacheId,
        lifecycle: KvCacheLifecycleState,
    ) -> Vec<PrefixCacheEntryId> {
        let ids = self
            .entries
            .values()
            .filter(|entry| &entry.backing_kv_cache.cache == cache)
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>();
        for id in &ids {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.backing_kv_cache.lifecycle = lifecycle;
                entry.lifecycle = match lifecycle {
                    KvCacheLifecycleState::Evicted => PrefixCacheLifecycleState::Evicted,
                    KvCacheLifecycleState::Invalid => PrefixCacheLifecycleState::Invalid,
                    KvCacheLifecycleState::Released => PrefixCacheLifecycleState::Released,
                    _ => PrefixCacheLifecycleState::Stale,
                };
            }
            self.observe(
                match lifecycle {
                    KvCacheLifecycleState::Evicted => PrefixCacheObservationKind::EntryEvicted,
                    KvCacheLifecycleState::Released => {
                        PrefixCacheObservationKind::BackingKvCacheMissing
                    }
                    _ => PrefixCacheObservationKind::EntryInvalidated,
                },
                Some(id.clone()),
                "prefix cache backing kv cache changed",
                None,
            );
        }
        ids
    }

    pub fn release_session_entries(
        &mut self,
        session: &InferenceSessionId,
        persist_after_session_close: bool,
    ) -> Vec<PrefixCacheEntryId> {
        let ids = self
            .entries
            .values()
            .filter(|entry| entry.session.as_ref() == Some(session))
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>();
        for id in &ids {
            if let Some(entry) = self.entries.get_mut(id)
                && !persist_after_session_close
            {
                entry.lifecycle = PrefixCacheLifecycleState::Released;
            }
        }
        ids
    }

    pub fn evict(&mut self, id: &PrefixCacheEntryId) -> Result<(), PrefixCacheError> {
        self.entry_mut(id)?
            .transition_to(PrefixCacheLifecycleState::Evicting)?;
        self.observe(
            PrefixCacheObservationKind::EntryEvicted,
            Some(id.clone()),
            "prefix cache entry evicting",
            None,
        );
        self.entry_mut(id)?
            .transition_to(PrefixCacheLifecycleState::Evicted)?;
        Ok(())
    }

    pub fn invalidate(&mut self, id: &PrefixCacheEntryId) -> Result<(), PrefixCacheError> {
        self.entry_mut(id)?.lifecycle = PrefixCacheLifecycleState::Invalid;
        self.observe(
            PrefixCacheObservationKind::EntryInvalidated,
            Some(id.clone()),
            "prefix cache entry invalidated",
            None,
        );
        Ok(())
    }

    pub fn release(&mut self, id: &PrefixCacheEntryId) -> Result<(), PrefixCacheError> {
        self.entry_mut(id)?.lifecycle = PrefixCacheLifecycleState::Released;
        Ok(())
    }

    /// Removes an entry that a create call admitted but whose admission failed
    /// afterwards (its victims' memory could not be released). Only a `Ready`
    /// entry is withdrawn: one that was already used, sealed or shared is
    /// never taken back out from under its holders.
    pub fn withdraw(&mut self, id: &PrefixCacheEntryId) -> Result<(), PrefixCacheError> {
        if self.entry(id)?.lifecycle != PrefixCacheLifecycleState::Ready {
            return Err(PrefixCacheError::PrefixInvalid);
        }
        self.entries.remove(id);
        self.observe(
            PrefixCacheObservationKind::EntryInvalidated,
            Some(id.clone()),
            "prefix cache entry withdrawn after a failed admission",
            None,
        );
        Ok(())
    }

    fn validate_entry_for_request(
        &self,
        id: &PrefixCacheEntryId,
        request: &PrefixCacheLookupRequest,
    ) -> PrefixCacheLookupResult {
        let Ok(entry) = self.entry(id) else {
            return PrefixCacheLookupResult {
                kind: PrefixCacheMatchKind::Miss,
                entry: Some(id.clone()),
                reusable_prefix_token_length: 0,
                error: Some(PrefixCacheError::PrefixEntryNotFound),
            };
        };
        // A fingerprint of another version, or of other tokens, is never reused.
        // An explicit-entry check compares the whole fingerprint, unless partial
        // reuse was requested and the caller is accepting a shorter prefix.
        if entry.fingerprint.version() != request.fingerprint.version()
            || (!request.allow_partial && entry.fingerprint != request.fingerprint)
        {
            return non_reusable(
                id,
                PrefixCacheMatchKind::IncompatibleHit,
                PrefixCacheError::PrefixFingerprintMismatch,
            );
        }
        if entry.lifecycle == PrefixCacheLifecycleState::Evicted {
            return non_reusable(
                id,
                PrefixCacheMatchKind::EvictedHit,
                PrefixCacheError::PrefixEvicted,
            );
        }
        if entry.lifecycle == PrefixCacheLifecycleState::Stale {
            return non_reusable(
                id,
                PrefixCacheMatchKind::StaleHit,
                PrefixCacheError::PrefixStale,
            );
        }
        if !entry.lifecycle.reusable() {
            return non_reusable(
                id,
                PrefixCacheMatchKind::IncompatibleHit,
                PrefixCacheError::PrefixInvalid,
            );
        }
        if let Err(error) = entry.compatibility.validate_reuse(&request.compatibility) {
            return non_reusable(id, PrefixCacheMatchKind::IncompatibleHit, error);
        }
        if let Err(error) = entry.backing_kv_cache.validate_reusable() {
            return non_reusable(id, PrefixCacheMatchKind::IncompatibleHit, error);
        }
        if let Some(affinity) = &request.affinity
            && entry
                .backing_kv_cache
                .affinity
                .validate_with(affinity)
                .is_err()
        {
            return non_reusable(
                id,
                PrefixCacheMatchKind::IncompatibleHit,
                PrefixCacheError::PrefixResourceAffinityConflict,
            );
        }
        if !sharing_allowed(entry, request) {
            // A denied entry is not named back to the requester: the result
            // carries no entry identity, so a foreign tenant or owner learns
            // nothing about another scope's cache contents.
            return PrefixCacheLookupResult {
                kind: PrefixCacheMatchKind::PolicyDeniedHit,
                entry: None,
                reusable_prefix_token_length: 0,
                error: Some(PrefixCacheError::PrefixSharingDenied),
            };
        }
        let kind = if entry.prefix_token_length == request.requested_prefix_token_length {
            PrefixCacheMatchKind::ExactPrefixHit
        } else if request.allow_partial
            && entry.prefix_token_length < request.requested_prefix_token_length
        {
            PrefixCacheMatchKind::PartialPrefixHit
        } else {
            PrefixCacheMatchKind::IncompatibleHit
        };
        let error = (kind == PrefixCacheMatchKind::IncompatibleHit)
            .then_some(PrefixCacheError::PrefixPositionMismatch);
        PrefixCacheLookupResult {
            kind,
            entry: Some(id.clone()),
            reusable_prefix_token_length: if error.is_none() {
                entry.prefix_token_length
            } else {
                0
            },
            error,
        }
    }

    fn observe_lookup_result(&mut self, result: &PrefixCacheLookupResult) {
        let kind = match result.kind {
            PrefixCacheMatchKind::Miss => PrefixCacheObservationKind::Miss,
            PrefixCacheMatchKind::ExactPrefixHit => PrefixCacheObservationKind::Hit,
            PrefixCacheMatchKind::PartialPrefixHit => PrefixCacheObservationKind::PartialHit,
            PrefixCacheMatchKind::IncompatibleHit => PrefixCacheObservationKind::IncompatibleHit,
            PrefixCacheMatchKind::PolicyDeniedHit => PrefixCacheObservationKind::PolicyDeniedHit,
            PrefixCacheMatchKind::StaleHit => PrefixCacheObservationKind::IncompatibleHit,
            PrefixCacheMatchKind::EvictedHit => PrefixCacheObservationKind::EntryEvicted,
        };
        self.observe(
            kind,
            result.entry.clone(),
            "prefix cache lookup result",
            Some(result.reusable_prefix_token_length),
        );
    }

    fn observe(
        &mut self,
        kind: PrefixCacheObservationKind,
        entry: Option<PrefixCacheEntryId>,
        message: impl Into<String>,
        prefix_token_length: Option<u32>,
    ) {
        self.observations.push(PrefixCacheObservation::redacted(
            kind,
            entry,
            message,
            prefix_token_length,
        ));
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefixCacheError {
    PrefixCacheDisabled,
    PrefixCacheUnavailable,
    PrefixEntryNotFound,
    PrefixEntryIncompatible,
    PrefixFingerprintMismatch,
    PrefixFingerprintIncomplete,
    PrefixModelMismatch,
    PrefixTokenizerMismatch,
    PrefixTemplateMismatch,
    PrefixPositionMismatch,
    PrefixKvPrecisionMismatch,
    PrefixAdapterMismatch,
    PrefixPolicyDenied,
    PrefixSharingDenied,
    PrefixPrivacyDenied,
    PrefixStale,
    PrefixInvalid,
    PrefixEvicted,
    PrefixBackingCacheMissing,
    PrefixBackingCacheInvalid,
    PrefixResourceAffinityConflict,
    PrefixMovementRequired,
    PrefixMovementUnsupported,
    PrefixMemoryPressure,
    PrefixAllocationFailed,
    PrefixBrowserFeatureUnsupported,
    PrefixInternal,
}

impl fmt::Display for PrefixCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PrefixCacheDisabled => "prefix cache disabled",
            Self::PrefixCacheUnavailable => "prefix cache unavailable",
            Self::PrefixEntryNotFound => "prefix entry not found",
            Self::PrefixEntryIncompatible => "prefix entry incompatible",
            Self::PrefixFingerprintMismatch => "prefix fingerprint mismatch",
            Self::PrefixFingerprintIncomplete => "prefix fingerprint incomplete",
            Self::PrefixModelMismatch => "prefix model mismatch",
            Self::PrefixTokenizerMismatch => "prefix tokenizer mismatch",
            Self::PrefixTemplateMismatch => "prefix template mismatch",
            Self::PrefixPositionMismatch => "prefix position mismatch",
            Self::PrefixKvPrecisionMismatch => "prefix KV precision mismatch",
            Self::PrefixAdapterMismatch => "prefix adapter mismatch",
            Self::PrefixPolicyDenied => "prefix policy denied",
            Self::PrefixSharingDenied => "prefix sharing denied",
            Self::PrefixPrivacyDenied => "prefix privacy denied",
            Self::PrefixStale => "prefix stale",
            Self::PrefixInvalid => "prefix invalid",
            Self::PrefixEvicted => "prefix evicted",
            Self::PrefixBackingCacheMissing => "prefix backing cache missing",
            Self::PrefixBackingCacheInvalid => "prefix backing cache invalid",
            Self::PrefixResourceAffinityConflict => "prefix resource affinity conflict",
            Self::PrefixMovementRequired => "prefix movement required",
            Self::PrefixMovementUnsupported => "prefix movement unsupported",
            Self::PrefixMemoryPressure => "prefix memory pressure",
            Self::PrefixAllocationFailed => "prefix allocation failed",
            Self::PrefixBrowserFeatureUnsupported => "prefix browser feature unsupported",
            Self::PrefixInternal => "prefix internal error",
        })
    }
}

impl Error for PrefixCacheError {}

fn non_reusable(
    id: &PrefixCacheEntryId,
    kind: PrefixCacheMatchKind,
    error: PrefixCacheError,
) -> PrefixCacheLookupResult {
    PrefixCacheLookupResult {
        kind,
        entry: Some(id.clone()),
        reusable_prefix_token_length: 0,
        error: Some(error),
    }
}

/// Whether `entry` may be shared with `request`. An identity absent on either
/// side never matches: two anonymous requests are not one owner or tenant.
fn sharing_allowed(entry: &PrefixCacheEntry, request: &PrefixCacheLookupRequest) -> bool {
    let same_owner = entry.owner.is_some() && entry.owner == request.owner;
    let same_tenant = entry.tenant.is_some() && entry.tenant == request.tenant;
    let same_session = entry.session.is_some() && entry.session == request.session;
    match entry.sharing {
        PrefixCacheSharingPolicy::PrivateOnly => same_owner,
        PrefixCacheSharingPolicy::SessionLocal => same_session,
        PrefixCacheSharingPolicy::Tenant => same_tenant,
        PrefixCacheSharingPolicy::Runtime => true,
        PrefixCacheSharingPolicy::SharedAuthorized => same_owner || same_tenant,
    }
}

fn validate_prefix_cache_identity(value: &str) -> Result<(), PrefixCacheError> {
    if value.trim().is_empty()
        || value.contains('/')
        || value.contains('\\')
        || value.contains(':')
        || value.contains("provider")
        || value.contains("device")
        || value.contains("0x")
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(PrefixCacheError::PrefixPolicyDenied);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod lookup_model;
#[cfg(test)]
mod tests;
