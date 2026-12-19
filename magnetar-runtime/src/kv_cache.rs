//! Runtime-owned KV cache contracts.
//!
//! A KV cache is mutable inference state produced during prefill and decode.
//! It is distinct from sessions, model artifacts, provider handles, scheduler
//! state, and prefix-cache indexes. Runtime owns identity, lifecycle,
//! compatibility, memory accounting, policy, affinity, and redacted
//! observability for this state.

use crate::kv_page_pool::{
    KvForkScope, KvPagePool, KvPagePoolError, KvPoolPressure, KvPoolStats, KvReadFence,
    KvSequenceState,
};
use crate::model_instance::ModelInstanceId;
use crate::{
    AdapterSetId, ComputeDType, DTypeDescriptor, DeviceBinding, FallbackClass,
    GenerationModelReference, InferenceSessionId, MemoryAllocationClass, MemoryAllocationId,
    MemoryAllocationLifetime, MemoryAllocationOwner, MemoryAllocationRequest, MemoryDTypeRelation,
    MemoryManager, MemoryPlacement, ProviderBinding, ResourceAffinity, TensorResourceId, TokenId,
    TokenizerId,
};
use magnetar_core::CompletionTokenId;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, error::Error, fmt};

/// The tenant that owns caches in a [`KvCacheManager`]. Caches created with
/// [`KvCacheManager::create_for_tenant`] belong to one tenant, and the
/// tenant-scoped operations reach them through that tenant only. A foreign
/// tenant gets the same `CacheNotFound` an unknown id gets, so the existence of
/// another tenant's cache is not disclosed.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct KvTenantId(String);

impl KvTenantId {
    pub fn new(value: impl Into<String>) -> Result<Self, KvCacheError> {
        let value = value.into();
        if value.is_empty()
            || value.len() > 128
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
        {
            return Err(KvCacheError::CacheAdmissionDenied);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct KvCacheId(String);

impl KvCacheId {
    pub fn new(value: impl Into<String>) -> Result<Self, KvCacheError> {
        let value = value.into();
        validate_kv_cache_identity(&value)?;
        Ok(Self(value))
    }

    pub(crate) fn runtime_issued(sequence: u64) -> Self {
        Self(format!("kv-cache-{sequence}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for KvCacheId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KvCacheScope {
    Operation,
    Session,
    ModelInstance,
    PrefixCache,
    BatchSlot,
    RuntimeCache,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KvCacheLifecycleState {
    Allocating,
    Empty,
    Prefilling,
    Ready,
    Active,
    Sealed,
    Evicting,
    Evicted,
    Invalid,
    Released,
    Failed,
}

impl KvCacheLifecycleState {
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Evicted | Self::Invalid | Self::Released | Self::Failed
        )
    }

    pub const fn allows_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Allocating, Self::Empty)
                | (Self::Allocating, Self::Prefilling)
                | (Self::Allocating, Self::Failed)
                | (Self::Empty, Self::Prefilling)
                | (Self::Empty, Self::Evicting)
                | (Self::Empty, Self::Released)
                | (Self::Prefilling, Self::Ready)
                | (Self::Prefilling, Self::Invalid)
                | (Self::Prefilling, Self::Released)
                | (Self::Prefilling, Self::Failed)
                | (Self::Ready, Self::Active)
                | (Self::Ready, Self::Sealed)
                | (Self::Ready, Self::Evicting)
                | (Self::Ready, Self::Invalid)
                | (Self::Ready, Self::Released)
                | (Self::Active, Self::Ready)
                | (Self::Active, Self::Sealed)
                | (Self::Active, Self::Invalid)
                | (Self::Active, Self::Released)
                | (Self::Sealed, Self::Evicting)
                | (Self::Sealed, Self::Invalid)
                | (Self::Sealed, Self::Released)
                | (Self::Evicting, Self::Evicted)
                | (Self::Evicting, Self::Released)
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KvCacheLayoutFormat {
    Contiguous,
    Paged,
    BlockBased,
    ProviderOpaque,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCachePageMetadata {
    pub page_size_tokens: u32,
    pub page_count: u32,
    pub occupied_pages: u32,
    pub reusable_free_pages: u32,
    pub prefix_shared_pages: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheQuantization {
    pub mode: String,
    pub group_size: Option<u32>,
    pub scale_dtype: Option<DTypeDescriptor>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheLayoutMetadata {
    pub layer_count: u32,
    pub head_count: u32,
    pub key_head_count: u32,
    pub value_head_count: u32,
    pub head_dimension: u32,
    pub token_capacity: u32,
    pub current_token_length: u32,
    pub batch_dimension: u32,
    pub sequence_dimension: u32,
    pub block_size_tokens: Option<u32>,
    pub page: Option<KvCachePageMetadata>,
    pub storage_dtype: DTypeDescriptor,
    pub compute_dtype: DTypeDescriptor,
    pub layout: KvCacheLayoutFormat,
    pub position_start: u64,
    pub position_end_exclusive: u64,
    pub quantization: Option<KvCacheQuantization>,
    /// Each layer's K (and V) row width when the layers differ, `None` for
    /// a layer that keeps no K/V of its own (`per-layer-kv-geometry`).
    /// When set, it replaces `layer_count * head_count * head_dimension`
    /// in [`Self::estimated_storage_bytes`].
    pub layer_row_widths: Option<Vec<Option<u64>>>,
    /// Each layer's V row width when it differs from its K row width
    /// (multi-head latent attention, `express-latent-attention-forms`);
    /// `None` means V rows are as wide as `layer_row_widths`' K rows.
    pub layer_value_row_widths: Option<Vec<Option<u64>>>,
}

impl KvCacheLayoutMetadata {
    pub fn contiguous(
        layer_count: u32,
        head_count: u32,
        head_dimension: u32,
        token_capacity: u32,
        dtype: ComputeDType,
    ) -> Self {
        Self {
            layer_count,
            head_count,
            key_head_count: head_count,
            value_head_count: head_count,
            head_dimension,
            token_capacity,
            current_token_length: 0,
            batch_dimension: 1,
            sequence_dimension: token_capacity,
            block_size_tokens: None,
            page: None,
            storage_dtype: DTypeDescriptor::portable(dtype),
            compute_dtype: DTypeDescriptor::portable(dtype),
            layout: KvCacheLayoutFormat::Contiguous,
            position_start: 0,
            position_end_exclusive: 0,
            quantization: None,
            layer_row_widths: None,
            layer_value_row_widths: None,
        }
    }

    /// Per-layer K/V row widths (see [`Self::layer_row_widths`]).
    pub fn with_layer_row_widths(mut self, widths: Vec<Option<u64>>) -> Self {
        self.layer_row_widths = Some(widths);
        self
    }

    /// Per-layer V row widths, when they differ from the K row widths (see
    /// [`Self::layer_value_row_widths`]).
    pub fn with_layer_value_row_widths(mut self, widths: Vec<Option<u64>>) -> Self {
        self.layer_value_row_widths = Some(widths);
        self
    }

    pub fn with_paged_metadata(mut self, page: KvCachePageMetadata) -> Self {
        self.layout = KvCacheLayoutFormat::Paged;
        self.page = Some(page);
        self
    }

    pub fn with_storage_dtype(mut self, storage_dtype: DTypeDescriptor) -> Self {
        self.storage_dtype = storage_dtype;
        self
    }

    pub fn with_compute_dtype(mut self, compute_dtype: DTypeDescriptor) -> Self {
        self.compute_dtype = compute_dtype;
        self
    }

    pub fn with_quantization(mut self, quantization: KvCacheQuantization) -> Self {
        self.quantization = Some(quantization);
        self
    }

    pub fn append_tokens(&mut self, count: u32) -> Result<(), KvCacheError> {
        let next = self
            .current_token_length
            .checked_add(count)
            .ok_or(KvCacheError::CacheCapacityExceeded)?;
        if next > self.token_capacity {
            return Err(KvCacheError::CacheCapacityExceeded);
        }
        self.current_token_length = next;
        self.position_end_exclusive = self.position_start.saturating_add(next as u64);
        Ok(())
    }

    /// Bytes one page of `page_size_tokens` tokens occupies in the unified
    /// page pool: the per-token storage this layout costs, times the page
    /// size. Pool pages are fixed-size, so a partly filled page is charged in
    /// full. Quota accounting charges a cache `pages * page_storage_bytes`.
    pub fn page_storage_bytes(&self, page_size_tokens: u32) -> Result<u64, KvCacheError> {
        let mut per_token = self.clone();
        per_token.token_capacity = 1;
        per_token.current_token_length = 0;
        per_token
            .estimated_storage_bytes()?
            .checked_mul(u64::from(page_size_tokens))
            .ok_or(KvCacheError::CacheInternal)
    }

    pub fn estimated_storage_bytes(&self) -> Result<u64, KvCacheError> {
        if let Some(widths) = &self.layer_row_widths {
            // K and V of each layer that keeps its own; V as wide as K unless
            // its own width is given.
            let value_widths = self.layer_value_row_widths.as_ref();
            let row_elements = widths
                .iter()
                .enumerate()
                .filter_map(|(layer, width)| width.map(|width| (layer, width)))
                .try_fold(0u64, |total, (layer, width)| {
                    let value = value_widths
                        .and_then(|values| values.get(layer).copied().flatten())
                        .unwrap_or(width);
                    width
                        .checked_add(value)
                        .and_then(|both| total.checked_add(both))
                })
                .ok_or(KvCacheError::CacheInternal)?;
            return [
                self.token_capacity as u64,
                self.batch_dimension as u64,
                self.storage_dtype.size_bytes(),
            ]
            .into_iter()
            .try_fold(row_elements, |total, value| total.checked_mul(value))
            .ok_or(KvCacheError::CacheInternal);
        }
        let elements = [
            self.layer_count as u64,
            self.key_head_count.saturating_add(self.value_head_count) as u64,
            self.head_dimension as u64,
            self.token_capacity as u64,
            self.batch_dimension as u64,
        ]
        .into_iter()
        .try_fold(1u64, |total, value| {
            total.checked_mul(value).ok_or(KvCacheError::CacheInternal)
        })?;
        elements
            .checked_mul(self.storage_dtype.size_bytes())
            .ok_or(KvCacheError::CacheInternal)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixFingerprint(String);

impl PrefixFingerprint {
    pub fn from_tokens(token_ids: &[TokenId], model_key: &str, tokenizer: &TokenizerId) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"magnetar-kv-prefix-v1");
        hasher.update(model_key.as_bytes());
        hasher.update(tokenizer.as_str().as_bytes());
        for token_id in token_ids {
            hasher.update(token_id.to_le_bytes());
        }
        let digest = hasher.finalize();
        let hex = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Self(format!("sha256:{hex}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PrefixFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheCompatibility {
    pub model: GenerationModelReference,
    pub model_architecture: Option<String>,
    pub model_revision: Option<String>,
    pub tokenizer: TokenizerId,
    pub tokenizer_vocabulary_size: u32,
    pub prefix_fingerprint: Option<PrefixFingerprint>,
    pub position_encoding: Option<String>,
    pub attention_implementation: Option<String>,
    pub quantization_mode: Option<String>,
    /// The active adapter set the cached K/V were computed under. A cache
    /// computed under one set is never reused under another set or under
    /// none; an absent set and the empty set are the same scope (see
    /// [`AdapterSetId::effective`]). Mirrors `PrefixCacheCompatibility::adapter`.
    pub adapter: Option<AdapterSetId>,
    /// The model-instance identity scope the cached K/V were computed under
    /// (`ModelBoundIdentity::cache_scope`). A cache computed under one scope is
    /// never reused under another, nor under none. `None` is the unscoped
    /// default. Mirrors `PrefixCacheCompatibility::model_scope`.
    pub model_scope: Option<String>,
}

impl KvCacheCompatibility {
    pub fn new(model: GenerationModelReference, tokenizer: TokenizerId) -> Self {
        Self {
            model,
            model_architecture: None,
            model_revision: None,
            tokenizer,
            tokenizer_vocabulary_size: 0,
            prefix_fingerprint: None,
            position_encoding: None,
            attention_implementation: None,
            quantization_mode: None,
            adapter: None,
            model_scope: None,
        }
    }

    /// Scopes the cache to the model-instance identity it was computed under.
    pub fn with_model_scope(mut self, model_scope: impl Into<String>) -> Self {
        self.model_scope = Some(model_scope.into());
        self
    }

    pub fn with_prefix_fingerprint(mut self, fingerprint: PrefixFingerprint) -> Self {
        self.prefix_fingerprint = Some(fingerprint);
        self
    }

    /// Scopes the cache to the adapter set it was computed under.
    pub fn with_adapter_set(mut self, adapter: AdapterSetId) -> Self {
        self.adapter = Some(adapter);
        self
    }

    pub fn validate_reuse(&self, requested: &Self) -> Result<(), KvCacheError> {
        if self.model != requested.model
            || self.model_architecture != requested.model_architecture
            || self.model_revision != requested.model_revision
        {
            return Err(KvCacheError::CacheModelMismatch);
        }
        if self.tokenizer != requested.tokenizer
            || self.tokenizer_vocabulary_size != requested.tokenizer_vocabulary_size
        {
            return Err(KvCacheError::CacheTokenizerMismatch);
        }
        // An empty scope is what a non-serving instance yields: it never
        // matches, on either side, so the refusal is closed.
        if self.model_scope != requested.model_scope || self.model_scope.as_deref() == Some("") {
            return Err(KvCacheError::CacheModelMismatch);
        }
        if self.prefix_fingerprint != requested.prefix_fingerprint {
            return Err(KvCacheError::CachePromptMismatch);
        }
        if self.position_encoding != requested.position_encoding {
            return Err(KvCacheError::CachePositionMismatch);
        }
        if self.attention_implementation != requested.attention_implementation {
            return Err(KvCacheError::CacheLayoutMismatch);
        }
        if self.quantization_mode != requested.quantization_mode {
            return Err(KvCacheError::CacheDTypeMismatch);
        }
        if AdapterSetId::effective(self.adapter.as_ref())
            != AdapterSetId::effective(requested.adapter.as_ref())
        {
            return Err(KvCacheError::CacheAdapterMismatch);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheSharingPolicy {
    Deny,
    AllowReadOnlySealed,
    AllowWithinSession,
    PolicyControlled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheRetentionPolicy {
    ReleaseOnOperationEnd,
    ReleaseOnSessionClose,
    RetainWhileRuntimeAllows,
    RetainForPrefixReuse,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCachePolicy {
    pub enabled: bool,
    pub max_cache_tokens: Option<u32>,
    pub max_cache_memory_bytes: Option<u64>,
    pub sharing: KvCacheSharingPolicy,
    pub retention: KvCacheRetentionPolicy,
    pub prefix_reuse_allowed: bool,
    pub privacy_redaction_required: bool,
}

impl Default for KvCachePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_cache_tokens: None,
            max_cache_memory_bytes: None,
            sharing: KvCacheSharingPolicy::Deny,
            retention: KvCacheRetentionPolicy::ReleaseOnSessionClose,
            prefix_reuse_allowed: false,
            privacy_redaction_required: true,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderKvCacheResource {
    pub provider: ProviderBinding,
    pub handle_kind: String,
    pub release_required: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheResidency {
    pub placement: MemoryPlacement,
    pub affinity: ResourceAffinity,
    pub provider: Option<ProviderBinding>,
    pub device: Option<DeviceBinding>,
    pub memory_allocation: Option<MemoryAllocationId>,
    pub provider_resource: Option<ProviderKvCacheResource>,
    pub memory_pressure: Option<crate::MemoryPressureLevel>,
}

impl KvCacheResidency {
    pub fn host() -> Self {
        Self {
            placement: MemoryPlacement::HostOrdinary,
            affinity: ResourceAffinity::new(FallbackClass::Transparent),
            provider: None,
            device: None,
            memory_allocation: None,
            provider_resource: None,
            memory_pressure: None,
        }
    }

    pub fn provider_owned(provider: ProviderBinding) -> Self {
        let affinity =
            ResourceAffinity::new(FallbackClass::ProviderPinned).with_provider(provider.clone());
        Self {
            placement: MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
            affinity,
            provider: Some(provider),
            device: None,
            memory_allocation: None,
            provider_resource: None,
            memory_pressure: None,
        }
    }

    pub fn with_device(mut self, device: DeviceBinding) -> Self {
        self.affinity = self.affinity.with_device(device.clone());
        self.device = Some(device);
        self
    }

    pub fn with_allocation(mut self, allocation: MemoryAllocationId) -> Self {
        self.memory_allocation = Some(allocation);
        self
    }

    pub fn validate_placement(&self, requested: &ResourceAffinity) -> Result<(), KvCacheError> {
        self.affinity.validate_with(requested).map_err(|_| {
            if self.affinity.provider() != requested.provider() {
                KvCacheError::CacheProviderMismatch
            } else if self.affinity.device() != requested.device() {
                KvCacheError::CacheDeviceMismatch
            } else {
                KvCacheError::CacheIncompatible
            }
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCache {
    pub id: KvCacheId,
    pub scope: KvCacheScope,
    pub lifecycle: KvCacheLifecycleState,
    pub session: Option<InferenceSessionId>,
    pub compatibility: KvCacheCompatibility,
    pub layout: KvCacheLayoutMetadata,
    pub residency: KvCacheResidency,
    pub policy: KvCachePolicy,
    pub created_at_millis: u64,
    pub last_access_millis: u64,
    pub idle_ttl_millis: Option<u64>,
    pub total_ttl_millis: Option<u64>,
    /// Per-layer K/V tensor resource bindings for this cache's *committed*
    /// data (see `KvLayerResourceBinding`), keyed by layer index. Runtime-
    /// owned: the actual bytes live in the bound Provider's storage,
    /// addressed by `TensorResourceId`, not in any executor-private map.
    /// Empty until the first successful prefill commit.
    pub layer_resources: BTreeMap<u32, KvLayerResourceBinding>,
    /// Each recurrent state slot's committed value, keyed by the graph's
    /// recurrent resource id (`support-qwen38-flash-next`). Empty until the
    /// first commit: the slot then reads zeros.
    pub recurrent_resources: BTreeMap<String, RecurrentStateResourceBinding>,
    /// Each slot's value written by the steps of the current attempt and
    /// not yet committed. A later step of the same attempt (a chunked
    /// prefill's next pass) reads it; a commit adopts it, a discard
    /// releases it.
    pub pending_recurrent_resources: BTreeMap<String, RecurrentStateResourceBinding>,
}

/// One recurrent state slot's value: the Provider resource holding it, the
/// `MemoryManager` allocation accounting for it, and the layout it was
/// written with.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentStateResourceBinding {
    pub resource: TensorResourceId,
    pub allocation: MemoryAllocationId,
    pub shape: Vec<u64>,
    pub compatibility_key: String,
}

/// One layer's committed K/V tensor resource identities plus the
/// `MemoryManager` allocations accounting for their current byte size, so a
/// later commit (decode append) or cache release can find and release the
/// allocation it is about to replace or free.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvLayerResourceBinding {
    pub k: TensorResourceId,
    pub v: TensorResourceId,
    pub k_allocation: MemoryAllocationId,
    pub v_allocation: MemoryAllocationId,
}

impl KvCache {
    pub fn new(
        id: KvCacheId,
        scope: KvCacheScope,
        compatibility: KvCacheCompatibility,
        layout: KvCacheLayoutMetadata,
    ) -> Self {
        Self {
            id,
            scope,
            lifecycle: KvCacheLifecycleState::Allocating,
            session: None,
            compatibility,
            layout,
            residency: KvCacheResidency::host(),
            policy: KvCachePolicy::default(),
            created_at_millis: 0,
            last_access_millis: 0,
            idle_ttl_millis: None,
            total_ttl_millis: None,
            layer_resources: BTreeMap::new(),
            recurrent_resources: BTreeMap::new(),
            pending_recurrent_resources: BTreeMap::new(),
        }
    }

    pub fn with_session(mut self, session: InferenceSessionId) -> Self {
        self.session = Some(session);
        self
    }

    pub fn with_residency(mut self, residency: KvCacheResidency) -> Self {
        self.residency = residency;
        self
    }

    pub fn with_policy(mut self, policy: KvCachePolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn transition_to(&mut self, next: KvCacheLifecycleState) -> Result<(), KvCacheError> {
        if self.lifecycle.allows_transition_to(next) {
            self.lifecycle = next;
            Ok(())
        } else {
            Err(KvCacheError::CacheInvalid)
        }
    }

    pub fn validate_reuse(
        &self,
        requested: &KvCacheCompatibility,
        affinity: Option<&ResourceAffinity>,
    ) -> Result<(), KvCacheError> {
        match self.lifecycle {
            KvCacheLifecycleState::Ready | KvCacheLifecycleState::Active => {}
            KvCacheLifecycleState::Sealed => {
                if self.policy.sharing == KvCacheSharingPolicy::Deny {
                    return Err(KvCacheError::CacheSharingDenied);
                }
            }
            KvCacheLifecycleState::Evicted => return Err(KvCacheError::CacheEvicted),
            KvCacheLifecycleState::Released => return Err(KvCacheError::CacheReleased),
            KvCacheLifecycleState::Invalid => return Err(KvCacheError::CacheInvalid),
            _ => return Err(KvCacheError::CacheIncompatible),
        }
        self.compatibility.validate_reuse(requested)?;
        if let Some(affinity) = affinity {
            self.residency.validate_placement(affinity)?;
        }
        Ok(())
    }

    pub fn append_tokens(&mut self, count: u32) -> Result<(), KvCacheError> {
        if self.lifecycle == KvCacheLifecycleState::Sealed {
            return Err(KvCacheError::CacheSealed);
        }
        if self.lifecycle.is_terminal() {
            return Err(KvCacheError::CacheInvalid);
        }
        self.layout.append_tokens(count)
    }

    /// Complete prefill atomically: a capacity or lifecycle failure must not
    /// leave an empty cache stuck in the intermediate Prefilling state.
    pub(crate) fn complete_prefill(&mut self, tokens: u32) -> Result<(), KvCacheError> {
        let mut next = self.clone();
        if next.lifecycle == KvCacheLifecycleState::Empty {
            next.transition_to(KvCacheLifecycleState::Prefilling)?;
        }
        next.append_tokens(tokens)?;
        next.transition_to(KvCacheLifecycleState::Ready)?;
        *self = next;
        Ok(())
    }

    pub fn seal(&mut self) -> Result<(), KvCacheError> {
        self.transition_to(KvCacheLifecycleState::Sealed)
    }

    pub fn allocation_request(&self) -> Result<MemoryAllocationRequest, KvCacheError> {
        let mut request = MemoryAllocationRequest::new(
            MemoryAllocationClass::KvCache,
            self.layout.estimated_storage_bytes()?,
            self.residency.placement.clone(),
            self.session
                .as_ref()
                .map(|session| MemoryAllocationOwner::Session(session.as_str().into()))
                .unwrap_or(MemoryAllocationOwner::Runtime),
        )
        .with_affinity(self.residency.affinity.clone())
        .with_dtype_relation(MemoryDTypeRelation::new(
            self.layout.storage_dtype.clone(),
            self.layout.compute_dtype.clone(),
        ));
        request.lifetime = match self.scope {
            KvCacheScope::Operation | KvCacheScope::BatchSlot => {
                MemoryAllocationLifetime::Operation
            }
            KvCacheScope::Session => MemoryAllocationLifetime::Session,
            KvCacheScope::ModelInstance
            | KvCacheScope::PrefixCache
            | KvCacheScope::RuntimeCache => MemoryAllocationLifetime::Runtime,
        };
        Ok(request)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheObservationKind {
    AllocationRequested,
    AllocationCompleted,
    AllocationFailed,
    PrefillStarted,
    PrefillCompleted,
    DecodeAppend,
    Hit,
    Miss,
    CompatibilityFailed,
    Sealed,
    Evicting,
    Evicted,
    Invalidated,
    Released,
    MemoryPressure,
    MovementRequired,
    SharingDenied,
    Forked,
    Truncated,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheObservation {
    pub kind: KvCacheObservationKind,
    pub cache: Option<KvCacheId>,
    pub message: String,
    pub raw_prompt_available: bool,
    pub raw_cache_available: bool,
    pub raw_provider_handle_available: bool,
}

impl KvCacheObservation {
    pub fn redacted(
        kind: KvCacheObservationKind,
        cache: Option<KvCacheId>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            cache,
            message: message.into(),
            raw_prompt_available: false,
            raw_cache_available: false,
            raw_provider_handle_available: false,
        }
    }
}

/// Tokens per page of the page ledger that a [`KvCacheManager`] keeps.
pub const DEFAULT_KV_PAGE_SIZE_TOKENS: u32 = 16;

/// Pages in the default page ledger: 16,777,216 tokens across live caches.
/// Pages are materialized only as they are used, so the budget costs memory
/// in proportion to live tokens.
pub const DEFAULT_KV_PAGE_COUNT: u32 = 1 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct KvCacheManager {
    next_id: u64,
    caches: BTreeMap<KvCacheId, KvCache>,
    observations: Vec<KvCacheObservation>,
    /// Page authority for every cache's lifecycle: a cache's sequence in this
    /// ledger holds the pages its committed tokens occupy. The Provider-owned
    /// K/V tensors are not moved; see [`KvPagePool::new_ledger`].
    pages: KvPagePool,
    /// Tenant owning each cache created by [`Self::create_for_tenant`] or
    /// forked by [`Self::fork_prefix`]. A cache without an entry belongs to
    /// the Runtime, and no tenant-scoped operation reaches it.
    owners: BTreeMap<KvCacheId, KvTenantId>,
    /// Tenant that began each open read fence, so a fence is completed only by
    /// the tenant that took it, even after its cache is forgotten.
    fence_owners: BTreeMap<CompletionTokenId, KvTenantId>,
}

impl Default for KvCacheManager {
    fn default() -> Self {
        Self::new()
    }
}

impl KvCacheManager {
    /// A manager with the fixed default page budget. Use
    /// [`Self::with_memory_budget`] when a `MemoryManager` budget is known.
    pub fn new() -> Self {
        let pages = KvPagePool::new_ledger(DEFAULT_KV_PAGE_SIZE_TOKENS, DEFAULT_KV_PAGE_COUNT)
            .expect("default KV page budget is non-zero");
        Self::with_page_pool(pages)
    }

    /// A manager whose page budget is derived from the `MemoryManager`'s
    /// runtime byte budget (`max_runtime_bytes`): as many
    /// [`DEFAULT_KV_PAGE_SIZE_TOKENS`]-token pages as fit, where a token costs
    /// what `layout` stores per token. The runtime budget is shared by every
    /// allocation class, so this is an upper bound on KV pages: `allocate_memory`
    /// still asks the `MemoryManager` for each allocation. Without a byte
    /// budget there is nothing to derive from, and the fixed default is used.
    /// Fails if one page does not fit the budget.
    pub fn with_memory_budget(
        memory: &MemoryManager,
        layout: &KvCacheLayoutMetadata,
    ) -> Result<Self, KvCacheError> {
        let Some(budget) = memory.config().max_runtime_bytes else {
            return Ok(Self::new());
        };
        let mut per_token = layout.clone();
        per_token.token_capacity = 1;
        per_token.current_token_length = 0;
        let page_bytes = per_token
            .estimated_storage_bytes()?
            .checked_mul(u64::from(DEFAULT_KV_PAGE_SIZE_TOKENS))
            .filter(|bytes| *bytes > 0)
            .ok_or(KvCacheError::CacheAdmissionDenied)?;
        let pages = u32::try_from(budget / page_bytes).unwrap_or(u32::MAX);
        if pages == 0 {
            return Err(KvCacheError::CacheAdmissionDenied);
        }
        let pool =
            KvPagePool::new_ledger(DEFAULT_KV_PAGE_SIZE_TOKENS, pages).map_err(pool_error)?;
        Ok(Self::with_page_pool(pool))
    }

    /// A manager whose page ledger is `pages`, for a bounded page budget.
    pub fn with_page_pool(pages: KvPagePool) -> Self {
        Self {
            next_id: 1,
            caches: BTreeMap::new(),
            observations: Vec::new(),
            pages,
            owners: BTreeMap::new(),
            fence_owners: BTreeMap::new(),
        }
    }

    /// The page ledger that backs this manager's cache lifecycle. Test-only and
    /// crate-private: the pool reports every sequence's page table and token
    /// count regardless of tenant, so production code reads aggregates through
    /// [`Self::page_pool_stats`] and one tenant's pages through
    /// [`Self::page_metadata_for_tenant`].
    #[cfg(test)]
    pub(crate) fn page_pool(&self) -> &KvPagePool {
        &self.pages
    }

    /// Pool-wide page counters across every tenant. Carries no sequence data.
    pub fn page_pool_stats(&self) -> KvPoolStats {
        self.pages.stats()
    }

    /// The bytes `id` holds in the unified page pool: its page table length
    /// times the page size in bytes. Zero once the cache is released or
    /// evicted, because its pages are then retired. This is the figure the
    /// owning Model Instance's quota is charged for the cache.
    pub(crate) fn pool_charge_bytes(&self, id: &KvCacheId) -> Result<u64, KvCacheError> {
        let cache = self.cache(id)?;
        if matches!(
            cache.lifecycle,
            KvCacheLifecycleState::Released | KvCacheLifecycleState::Evicted
        ) {
            return Ok(0);
        }
        let pages = self.page_metadata(id)?.page_count;
        let page_bytes = cache
            .layout
            .page_storage_bytes(self.pages.config().page_size_tokens)?;
        u64::from(pages)
            .checked_mul(page_bytes)
            .ok_or(KvCacheError::CacheInternal)
    }

    /// The pool charge `id` will hold once `tokens` more are committed: the
    /// page table holds `ceil(tokens / page_size)` pages, so the charge is
    /// known before the commit and can refuse it.
    pub(crate) fn pool_charge_after_commit(
        &self,
        id: &KvCacheId,
        tokens: u32,
    ) -> Result<u64, KvCacheError> {
        let cache = self.cache(id)?;
        let committed = self.pages.token_count(id).map_err(pool_error)?;
        let total = u64::from(committed)
            .checked_add(u64::from(tokens))
            .ok_or(KvCacheError::CacheCapacityExceeded)?;
        let page_size = u64::from(self.pages.config().page_size_tokens);
        let pages = total.div_ceil(page_size);
        let page_bytes = cache
            .layout
            .page_storage_bytes(self.pages.config().page_size_tokens)?;
        pages
            .checked_mul(page_bytes)
            .ok_or(KvCacheError::CacheInternal)
    }

    /// The physical page indices cache `id` holds, for Runtime-internal
    /// accounting that must not double count pages shared by forks. Indices
    /// only: no rows, tokens or tenant data leave the pool, and the accessor
    /// is crate-private for the same reason as `page_pool`.
    pub(crate) fn physical_page_indices(&self, id: &KvCacheId) -> Result<Vec<u32>, KvCacheError> {
        self.pages
            .pages_of(id)
            .map(|pages| pages.iter().map(|page| page.index()).collect())
            .map_err(pool_error)
    }

    /// Page accounting of one cache, in the [`KvCachePageMetadata`] shape.
    pub fn page_metadata(&self, id: &KvCacheId) -> Result<KvCachePageMetadata, KvCacheError> {
        self.pages.page_metadata(id).map_err(pool_error)
    }

    /// The cache `id`, if `tenant` owns it. Any other tenant, and an id that
    /// does not exist, get the same `CacheNotFound`.
    pub fn cache_for_tenant(
        &self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<&KvCache, KvCacheError> {
        self.authorize(tenant, id)?;
        self.cache(id)
    }

    /// The caches `tenant` owns, and no other tenant's.
    pub fn caches_for_tenant<'a>(
        &'a self,
        tenant: &'a KvTenantId,
    ) -> impl Iterator<Item = &'a KvCache> + 'a {
        self.caches
            .values()
            .filter(move |cache| self.owners.get(&cache.id) == Some(tenant))
    }

    /// Page accounting of a cache `tenant` owns.
    pub fn page_metadata_for_tenant(
        &self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<KvCachePageMetadata, KvCacheError> {
        self.authorize(tenant, id)?;
        self.page_metadata(id)
    }

    /// Reuse check for a cache `tenant` owns; see [`Self::validate_reuse`].
    pub fn validate_reuse_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        id: &KvCacheId,
        requested: &KvCacheCompatibility,
        affinity: Option<&ResourceAffinity>,
    ) -> Result<(), KvCacheError> {
        self.authorize(tenant, id)?;
        self.validate_reuse(id, requested, affinity)
    }

    /// Whether `tokens` more committed tokens fit the page ledger now. Pages
    /// pending recycle do not count.
    pub fn can_append_tokens(&self, id: &KvCacheId, tokens: u32) -> Result<(), KvCacheError> {
        self.pages.check_append(id, tokens).map_err(pool_error)
    }

    pub fn caches(&self) -> impl Iterator<Item = &KvCache> {
        self.caches.values()
    }

    pub fn observations(&self) -> &[KvCacheObservation] {
        &self.observations
    }

    pub fn cache(&self, id: &KvCacheId) -> Result<&KvCache, KvCacheError> {
        self.caches.get(id).ok_or(KvCacheError::CacheNotFound)
    }

    pub fn cache_mut(&mut self, id: &KvCacheId) -> Result<&mut KvCache, KvCacheError> {
        self.caches.get_mut(id).ok_or(KvCacheError::CacheNotFound)
    }

    pub fn create(&mut self, mut cache: KvCache) -> Result<KvCacheId, KvCacheError> {
        if !cache.policy.enabled {
            return Err(KvCacheError::CacheAdmissionDenied);
        }
        if let Some(max_tokens) = cache.policy.max_cache_tokens
            && cache.layout.token_capacity > max_tokens
        {
            return Err(KvCacheError::CacheCapacityExceeded);
        }
        let estimated = cache.layout.estimated_storage_bytes()?;
        if let Some(max_bytes) = cache.policy.max_cache_memory_bytes
            && estimated > max_bytes
        {
            return Err(KvCacheError::CacheAdmissionDenied);
        }
        let id = KvCacheId::runtime_issued(self.next_id);
        let tokens = cache.layout.current_token_length;
        if tokens == 0 {
            self.pages.create_sequence(id.clone()).map_err(pool_error)?;
        } else {
            self.pages
                .create_sequence_with_tokens(id.clone(), tokens)
                .map_err(pool_error)?;
        }
        self.next_id = self.next_id.saturating_add(1);
        cache.id = id.clone();
        cache.lifecycle = KvCacheLifecycleState::Empty;
        self.caches.insert(id.clone(), cache);
        self.observe(
            KvCacheObservationKind::AllocationRequested,
            Some(id.clone()),
            "kv cache allocation requested",
        );
        Ok(id)
    }

    pub fn allocate_memory(
        &mut self,
        id: &KvCacheId,
        memory: &mut MemoryManager,
    ) -> Result<MemoryAllocationId, KvCacheError> {
        let request = self.cache(id)?.allocation_request()?;
        // MemoryManager admission for K/V pages: refuse before allocating
        // when the page ledger has no page free or pending recycle.
        if self.pages.pressure() == KvPoolPressure::Exhausted {
            self.observe(
                KvCacheObservationKind::MemoryPressure,
                Some(id.clone()),
                "kv page ledger exhausted",
            );
            return Err(KvCacheError::CacheMemoryPressure);
        }
        let allocation = memory
            .allocate(request)
            .map_err(|_| KvCacheError::CacheAllocationFailed)?;
        self.cache_mut(id)?.residency.memory_allocation = Some(allocation.id);
        self.observe(
            KvCacheObservationKind::AllocationCompleted,
            Some(id.clone()),
            "kv cache allocation completed",
        );
        Ok(allocation.id)
    }

    pub fn validate_reuse(
        &mut self,
        id: &KvCacheId,
        requested: &KvCacheCompatibility,
        affinity: Option<&ResourceAffinity>,
    ) -> Result<(), KvCacheError> {
        let result = self.cache(id)?.validate_reuse(requested, affinity);
        self.observe(
            match result {
                Ok(()) => KvCacheObservationKind::Hit,
                Err(KvCacheError::CacheSharingDenied) => KvCacheObservationKind::SharingDenied,
                Err(KvCacheError::CacheProviderMismatch | KvCacheError::CacheDeviceMismatch) => {
                    KvCacheObservationKind::MovementRequired
                }
                Err(_) => KvCacheObservationKind::CompatibilityFailed,
            },
            Some(id.clone()),
            if result.is_ok() {
                "kv cache reuse accepted"
            } else {
                "kv cache reuse rejected"
            },
        );
        result
    }

    pub fn prefill_completed(&mut self, id: &KvCacheId, tokens: u32) -> Result<(), KvCacheError> {
        self.commit_tokens(id, tokens, KvCache::complete_prefill)?;
        self.observe(
            KvCacheObservationKind::PrefillCompleted,
            Some(id.clone()),
            "kv cache prefill completed",
        );
        Ok(())
    }

    pub fn decode_append(&mut self, id: &KvCacheId, tokens: u32) -> Result<(), KvCacheError> {
        self.commit_tokens(id, tokens, |cache, tokens| cache.append_tokens(tokens))?;
        self.observe(
            KvCacheObservationKind::DecodeAppend,
            Some(id.clone()),
            "kv cache decode append",
        );
        Ok(())
    }

    pub fn seal(&mut self, id: &KvCacheId) -> Result<(), KvCacheError> {
        self.cache_mut(id)?.seal()?;
        self.observe(
            KvCacheObservationKind::Sealed,
            Some(id.clone()),
            "kv cache sealed",
        );
        Ok(())
    }

    pub fn evict(&mut self, id: &KvCacheId) -> Result<(), KvCacheError> {
        self.cache_mut(id)?
            .transition_to(KvCacheLifecycleState::Evicting)?;
        self.observe(
            KvCacheObservationKind::Evicting,
            Some(id.clone()),
            "kv cache evicting",
        );
        self.cache_mut(id)?
            .transition_to(KvCacheLifecycleState::Evicted)?;
        self.retire_pages(id, KvPagePool::release)?;
        self.observe(
            KvCacheObservationKind::Evicted,
            Some(id.clone()),
            "kv cache evicted",
        );
        Ok(())
    }

    pub fn invalidate(&mut self, id: &KvCacheId) -> Result<(), KvCacheError> {
        self.cache_mut(id)?
            .transition_to(KvCacheLifecycleState::Invalid)?;
        self.observe(
            KvCacheObservationKind::Invalidated,
            Some(id.clone()),
            "kv cache invalidated",
        );
        Ok(())
    }

    pub fn release(&mut self, id: &KvCacheId) -> Result<(), KvCacheError> {
        self.cache_mut(id)?.lifecycle = KvCacheLifecycleState::Released;
        // A released cache stops future work; pages a read still pins stay
        // leased until that read completes.
        self.retire_pages(id, KvPagePool::cancel)?;
        self.observe(
            KvCacheObservationKind::Released,
            Some(id.clone()),
            "kv cache released",
        );
        Ok(())
    }

    /// Drops the record of a released cache. A cache in any other
    /// lifecycle state is kept and reported as a denied mutation.
    pub fn forget_released(&mut self, id: &KvCacheId) -> Result<KvCache, KvCacheError> {
        if self.cache_mut(id)?.lifecycle != KvCacheLifecycleState::Released {
            return Err(KvCacheError::CacheMutationDenied);
        }
        // The page record of a released cache is already retired by
        // `release`; dropping it here only frees the bookkeeping.
        let _ = self.pages.forget(id);
        self.owners.remove(id);
        self.caches.remove(id).ok_or(KvCacheError::CacheNotFound)
    }

    pub fn release_session_caches(
        &mut self,
        session: &InferenceSessionId,
    ) -> Result<Vec<KvCacheId>, KvCacheError> {
        let ids = self
            .caches
            .values()
            .filter(|cache| cache.session.as_ref() == Some(session))
            .map(|cache| cache.id.clone())
            .collect::<Vec<_>>();
        for id in &ids {
            self.release(id)?;
        }
        Ok(ids)
    }

    pub fn release_model_instance_caches(
        &mut self,
        instance: &ModelInstanceId,
    ) -> Result<Vec<KvCacheId>, KvCacheError> {
        let model = GenerationModelReference::ModelInstance(instance.clone());
        let ids = self
            .caches
            .values()
            .filter(|cache| cache.compatibility.model == model)
            .map(|cache| cache.id.clone())
            .collect::<Vec<_>>();
        for id in &ids {
            self.release(id)?;
        }
        Ok(ids)
    }

    /// Creates a cache owned by `tenant`. Its tenant-scoped operations are
    /// reachable through `tenant` only.
    pub fn create_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        cache: KvCache,
    ) -> Result<KvCacheId, KvCacheError> {
        let id = self.create(cache)?;
        self.owners.insert(id.clone(), tenant.clone());
        Ok(id)
    }

    /// The tenant that owns `id`, if it was created or forked for a tenant.
    /// Test-only: production code authorizes through the tenant-scoped methods.
    #[cfg(test)]
    pub(crate) fn owner_of(&self, id: &KvCacheId) -> Option<&KvTenantId> {
        self.owners.get(id)
    }

    /// Releases a cache owned by `tenant`; see [`Self::release`].
    pub fn release_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<(), KvCacheError> {
        self.authorize(tenant, id)?;
        self.release(id)
    }

    /// Evicts a cache owned by `tenant`; see [`Self::evict`].
    pub fn evict_for_tenant(
        &mut self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<(), KvCacheError> {
        self.authorize(tenant, id)?;
        self.evict(id)
    }

    /// Forks `source` into a new cache owned by `tenant`, sharing its pages
    /// copy-on-write (prefix sharing). `SealedPrefix` shares the full pages
    /// only; `Full` also shares a partial tail, which the first owner to
    /// append copies. No page is admitted, so a fork never fails for memory.
    /// `source` must be owned by `tenant`, must allow sharing, and must be
    /// compatible with `requested` (same model instance, tokenizer and prompt
    /// fingerprint). A `Full` fork of a sealed cache is refused. The fork holds
    /// its own page references, so `source` may be released or evicted while
    /// the fork lives, and the shared pages are retired only after both.
    ///
    /// Ledger accounting only: Provider-owned K/V tensors are not copied, and
    /// the fork carries no `MemoryManager` allocation of its own.
    pub fn fork_prefix(
        &mut self,
        tenant: &KvTenantId,
        source: &KvCacheId,
        requested: &KvCacheCompatibility,
        scope: KvForkScope,
    ) -> Result<KvCacheId, KvCacheError> {
        self.authorize(tenant, source)?;
        let parent = self.cache(source)?;
        if parent.policy.sharing == KvCacheSharingPolicy::Deny {
            return Err(KvCacheError::CacheSharingDenied);
        }
        if scope == KvForkScope::Full && parent.lifecycle == KvCacheLifecycleState::Sealed {
            return Err(KvCacheError::CacheSealed);
        }
        self.validate_reuse(source, requested, None)?;

        let parent = self.cache(source)?;
        let (scope_kind, compatibility, policy, residency, session) = (
            parent.scope,
            parent.compatibility.clone(),
            parent.policy.clone(),
            parent.residency.clone(),
            parent.session.clone(),
        );
        let mut layout = parent.layout.clone();
        let id = KvCacheId::runtime_issued(self.next_id);
        self.pages
            .fork(source, id.clone(), scope)
            .map_err(pool_error)?;
        let tokens = self.pages.token_count(&id).map_err(pool_error)?;

        layout.current_token_length = tokens;
        layout.position_end_exclusive = layout.position_start.saturating_add(u64::from(tokens));
        // The fork keeps its source's session: session close and expiry find
        // caches by `session`, so a fork without it would keep the shared
        // pages leased after its session has ended.
        let mut cache = KvCache::new(id.clone(), scope_kind, compatibility, layout)
            .with_policy(policy)
            .with_residency(residency);
        cache.session = session;
        cache.residency.memory_allocation = None;
        cache.lifecycle = if tokens == 0 {
            KvCacheLifecycleState::Empty
        } else {
            KvCacheLifecycleState::Ready
        };
        self.next_id = self.next_id.saturating_add(1);
        self.caches.insert(id.clone(), cache);
        self.owners.insert(id.clone(), tenant.clone());
        self.observe(
            KvCacheObservationKind::Forked,
            Some(id.clone()),
            "kv cache prefix forked",
        );
        Ok(id)
    }

    /// Drops the last `rows` committed tokens of a cache owned by `tenant`, for
    /// speculative-decoding rollback. Pages left without a token are released
    /// at once, or wait for a read fence that still pins them. A partial tail
    /// shared with a fork or pinned by a read is copied first, so other holders
    /// keep their rows. A sealed cache is refused.
    pub fn truncate(
        &mut self,
        tenant: &KvTenantId,
        id: &KvCacheId,
        rows: u32,
    ) -> Result<(), KvCacheError> {
        self.authorize(tenant, id)?;
        let cache = self.cache(id)?;
        match cache.lifecycle {
            KvCacheLifecycleState::Ready | KvCacheLifecycleState::Active => {}
            KvCacheLifecycleState::Sealed => return Err(KvCacheError::CacheSealed),
            KvCacheLifecycleState::Evicted => return Err(KvCacheError::CacheEvicted),
            KvCacheLifecycleState::Released => return Err(KvCacheError::CacheReleased),
            KvCacheLifecycleState::Invalid | KvCacheLifecycleState::Failed => {
                return Err(KvCacheError::CacheInvalid);
            }
            _ => return Err(KvCacheError::CacheIncompatible),
        }
        let next_length = cache
            .layout
            .current_token_length
            .checked_sub(rows)
            .ok_or(KvCacheError::CacheCapacityExceeded)?;
        self.pages.truncate(id, rows).map_err(pool_error)?;
        let cache = self.cache_mut(id)?;
        cache.layout.current_token_length = next_length;
        cache.layout.position_end_exclusive = cache
            .layout
            .position_start
            .saturating_add(u64::from(next_length));
        self.observe(
            KvCacheObservationKind::Truncated,
            Some(id.clone()),
            "kv cache truncated",
        );
        Ok(())
    }

    /// Pins the committed rows of a cache owned by `tenant` for an in-flight
    /// read. Complete it with [`Self::complete_read`] by the same tenant.
    pub fn begin_read(
        &mut self,
        tenant: &KvTenantId,
        id: &KvCacheId,
    ) -> Result<KvReadFence, KvCacheError> {
        self.authorize(tenant, id)?;
        // An invalidated or failed cache hands out no new reads.
        if matches!(
            self.cache(id)?.lifecycle,
            KvCacheLifecycleState::Invalid | KvCacheLifecycleState::Failed
        ) {
            return Err(KvCacheError::CacheInvalid);
        }
        let fence = self.pages.begin_read(id).map_err(pool_error)?;
        self.fence_owners
            .insert(fence.completion_token(), tenant.clone());
        Ok(fence)
    }

    /// Ends a read taken by `tenant`. Pages it was the last holder of return
    /// to the free list, unless a release is still waiting on them.
    pub fn complete_read(
        &mut self,
        tenant: &KvTenantId,
        fence: KvReadFence,
    ) -> Result<(), KvCacheError> {
        self.authorize_fence(tenant, &fence)?;
        let token = fence.completion_token();
        self.pages.complete_read(fence).map_err(pool_error)?;
        self.fence_owners.remove(&token);
        Ok(())
    }

    fn authorize(&self, tenant: &KvTenantId, id: &KvCacheId) -> Result<(), KvCacheError> {
        match self.owners.get(id) {
            Some(owner) if owner == tenant => Ok(()),
            _ => Err(KvCacheError::CacheNotFound),
        }
    }

    /// A fence is checked against the tenant that began it, not against its
    /// cache, so the fence still completes after its cache is forgotten.
    fn authorize_fence(
        &self,
        tenant: &KvTenantId,
        fence: &KvReadFence,
    ) -> Result<(), KvCacheError> {
        match self.fence_owners.get(&fence.completion_token()) {
            Some(owner) if owner == tenant => Ok(()),
            _ => Err(KvCacheError::CacheNotFound),
        }
    }

    /// Validates the cache transition on a copy, then commits `tokens` to the
    /// page ledger and the cache together, so a refused commit changes neither.
    fn commit_tokens(
        &mut self,
        id: &KvCacheId,
        tokens: u32,
        transition: impl FnOnce(&mut KvCache, u32) -> Result<(), KvCacheError>,
    ) -> Result<(), KvCacheError> {
        let mut next = self.cache(id)?.clone();
        transition(&mut next, tokens)?;
        self.pages.check_append(id, tokens).map_err(pool_error)?;
        self.pages.append_tokens(id, tokens).map_err(pool_error)?;
        *self.cache_mut(id)? = next;
        Ok(())
    }

    /// Retires the page record of `id` if it is still active. A cache whose
    /// record is already retired, or that has none, is left alone.
    fn retire_pages(
        &mut self,
        id: &KvCacheId,
        retire: fn(&mut KvPagePool, &KvCacheId) -> Result<(), KvPagePoolError>,
    ) -> Result<(), KvCacheError> {
        if self.pages.sequence_state(id) == Ok(KvSequenceState::Active) {
            retire(&mut self.pages, id).map_err(pool_error)?;
        }
        Ok(())
    }

    fn observe(
        &mut self,
        kind: KvCacheObservationKind,
        cache: Option<KvCacheId>,
        message: impl Into<String>,
    ) {
        self.observations
            .push(KvCacheObservation::redacted(kind, cache, message));
    }
}

/// Maps a page ledger refusal onto the cache error that callers already
/// handle: exhaustion and pending recycle are memory pressure.
fn pool_error(error: KvPagePoolError) -> KvCacheError {
    match error {
        KvPagePoolError::PoolExhausted { .. } | KvPagePoolError::AwaitingRecycle { .. } => {
            KvCacheError::CacheMemoryPressure
        }
        KvPagePoolError::SequenceNotFound => KvCacheError::CacheNotFound,
        KvPagePoolError::SequenceNotActive(_) => KvCacheError::CacheReleased,
        KvPagePoolError::TokenCountOverflow => KvCacheError::CacheCapacityExceeded,
        _ => KvCacheError::CacheInternal,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvCacheError {
    CacheAllocationFailed,
    CacheAdmissionDenied,
    CacheNotFound,
    CacheIncompatible,
    CacheInvalid,
    CacheEvicted,
    CacheReleased,
    CacheCapacityExceeded,
    CachePositionMismatch,
    CachePromptMismatch,
    CacheModelMismatch,
    CacheTokenizerMismatch,
    CacheDTypeMismatch,
    CacheLayoutMismatch,
    CacheAdapterMismatch,
    CacheProviderMismatch,
    CacheDeviceMismatch,
    CacheMovementRequired,
    CacheMovementUnsupported,
    CacheSharingDenied,
    CacheSealed,
    CacheMutationDenied,
    CacheMemoryPressure,
    CacheProviderFailure,
    CacheDeviceUnavailable,
    CacheCancelled,
    CacheInternal,
}

impl fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CacheAllocationFailed => "kv cache allocation failed",
            Self::CacheAdmissionDenied => "kv cache admission denied",
            Self::CacheNotFound => "kv cache not found",
            Self::CacheIncompatible => "kv cache incompatible",
            Self::CacheInvalid => "kv cache invalid",
            Self::CacheEvicted => "kv cache evicted",
            Self::CacheReleased => "kv cache released",
            Self::CacheCapacityExceeded => "kv cache capacity exceeded",
            Self::CachePositionMismatch => "kv cache position mismatch",
            Self::CachePromptMismatch => "kv cache prompt mismatch",
            Self::CacheModelMismatch => "kv cache model mismatch",
            Self::CacheTokenizerMismatch => "kv cache tokenizer mismatch",
            Self::CacheDTypeMismatch => "kv cache dtype mismatch",
            Self::CacheLayoutMismatch => "kv cache layout mismatch",
            Self::CacheAdapterMismatch => "kv cache adapter mismatch",
            Self::CacheProviderMismatch => "kv cache provider mismatch",
            Self::CacheDeviceMismatch => "kv cache device mismatch",
            Self::CacheMovementRequired => "kv cache movement required",
            Self::CacheMovementUnsupported => "kv cache movement unsupported",
            Self::CacheSharingDenied => "kv cache sharing denied",
            Self::CacheSealed => "kv cache sealed",
            Self::CacheMutationDenied => "kv cache mutation denied",
            Self::CacheMemoryPressure => "kv cache memory pressure",
            Self::CacheProviderFailure => "kv cache provider failure",
            Self::CacheDeviceUnavailable => "kv cache device unavailable",
            Self::CacheCancelled => "kv cache cancelled",
            Self::CacheInternal => "kv cache internal error",
        })
    }
}

impl Error for KvCacheError {}

fn validate_kv_cache_identity(value: &str) -> Result<(), KvCacheError> {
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
        return Err(KvCacheError::CacheAdmissionDenied);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
