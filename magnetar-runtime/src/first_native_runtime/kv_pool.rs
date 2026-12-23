//! Pooled in-place KV stores (`replay-bucketed-prefill`): a bucketed
//! request's stores outlive it, so the next request of the same capacity
//! bucket writes into the same Device buffers, which is what lets a
//! recording that references them replay.

use super::*;

/// The smallest capacity bucket, in rows.
pub(crate) const KV_POOL_MIN_CAPACITY: u64 = 256;

/// At most this many store sets are kept per capacity bucket.
pub(crate) const KV_POOL_SETS_PER_BUCKET: usize = 4;

/// The bytes the pool may hold when `MAGNETAR_KV_POOL_BYTES` is unset.
pub(crate) const DEFAULT_KV_POOL_BYTES: u64 = 1 << 30;

/// The Memory Manager owner of pooled stores: they belong to no request.
pub(crate) const KV_STORE_POOL_OWNER: &str = "kv-store-pool";

/// The variable naming the KV storage precision of K and V
/// (`turboquant-kv-history`, `quantize-kv-history`): `f32` (the default),
/// `bf16`, `q8_0`, `q4_0`, `q2_0`, `tq4` or `tq3`.
pub(crate) const KV_PRECISION_ENV: &str = "MAGNETAR_KV_PRECISION";
/// Overrides [`KV_PRECISION_ENV`] for K.
pub(crate) const KV_PRECISION_K_ENV: &str = "MAGNETAR_KV_PRECISION_K";
/// Overrides [`KV_PRECISION_ENV`] for V.
pub(crate) const KV_PRECISION_V_ENV: &str = "MAGNETAR_KV_PRECISION_V";

/// Reads the rows a TurboQuant store keeps exact
/// (`keep-turboquant-kv-head-exact`); [`DEFAULT_KV_EXACT_ROWS`] when unset.
pub(crate) const KV_EXACT_ROWS_ENV: &str = "MAGNETAR_KV_EXACT_ROWS";

/// The rows a TurboQuant store keeps exact when nothing else is asked
/// (`keep-turboquant-kv-head-exact`).
pub const DEFAULT_KV_EXACT_ROWS: u64 = 1024;

/// The storage precision of the K and of the V stores
/// (`turboquant-kv-history`), and how many first rows a TurboQuant store
/// keeps exact (`keep-turboquant-kv-head-exact`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvPrecisions {
    pub k: KvStorePrecision,
    pub v: KvStorePrecision,
    /// The first rows a TurboQuant store keeps exact; 0 for none, and
    /// always 0 when both roles are f32.
    pub exact_rows: u64,
}

impl KvPrecisions {
    /// Both roles in `precision`, a TurboQuant one with the default exact
    /// head (`DEFAULT_KV_EXACT_ROWS`, 1,024 rows).
    pub fn uniform(precision: KvStorePrecision) -> Self {
        Self {
            k: precision,
            v: precision,
            exact_rows: 0,
        }
        .with_exact_rows(DEFAULT_KV_EXACT_ROWS)
    }

    /// These precisions with `exact_rows` first rows kept exact in
    /// TurboQuant stores; none when no role is TurboQuant.
    pub fn with_exact_rows(mut self, exact_rows: u64) -> Self {
        self.exact_rows = if self.turboquant() { exact_rows } else { 0 };
        self
    }

    /// Whether a role is stored in a precision other than `f32`.
    pub fn quantized(&self) -> bool {
        self.k != KvStorePrecision::F32 || self.v != KvStorePrecision::F32
    }

    /// Whether a role is stored in a TurboQuant precision (the only ones
    /// with an exact head).
    pub fn turboquant(&self) -> bool {
        self.k.is_turboquant() || self.v.is_turboquant()
    }

    pub(super) fn for_role(&self, role: KvRole) -> KvStorePrecision {
        match role {
            KvRole::K => self.k,
            KvRole::V => self.v,
        }
    }

    /// From [`KV_PRECISION_ENV`], [`KV_PRECISION_K_ENV`] and
    /// [`KV_PRECISION_V_ENV`]; an unknown value is an error.
    pub(crate) fn from_env() -> Result<Self, String> {
        let read = |name: &str| -> Result<Option<KvStorePrecision>, String> {
            match std::env::var(name) {
                Err(_) => Ok(None),
                Ok(value) => KvStorePrecision::parse(&value).map(Some).ok_or_else(|| {
                    let names: Vec<&str> =
                        KvStorePrecision::ALL.iter().map(|p| p.as_str()).collect();
                    format!(
                        "{name}='{value}' is not a KV precision ({})",
                        names.join(", ")
                    )
                }),
            }
        };
        let both = read(KV_PRECISION_ENV)?.unwrap_or_default();
        let exact_rows = match std::env::var(KV_EXACT_ROWS_ENV) {
            Err(_) => DEFAULT_KV_EXACT_ROWS,
            Ok(value) => value
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{KV_EXACT_ROWS_ENV}='{value}' is not a row count"))?,
        };
        Ok(Self {
            k: read(KV_PRECISION_K_ENV)?.unwrap_or(both),
            v: read(KV_PRECISION_V_ENV)?.unwrap_or(both),
            exact_rows: 0,
        }
        .with_exact_rows(exact_rows))
    }
}

/// The bytes one token of KV history takes in `precisions`: the K and V
/// rows of every layer that keeps its own, at the stored size of each
/// layer's widths and head widths (`turboquant-kv-history`).
pub(crate) fn kv_bytes_per_token(config: &FirstNativeModelConfig, precisions: KvPrecisions) -> u64 {
    let stored = |precision: KvStorePrecision, width: u64, head: u64| {
        precision
            .stored_bytes(1, width, head)
            .unwrap_or_else(|| width.saturating_mul(4))
    };
    config
        .kv_row_widths()
        .into_iter()
        .zip(config.kv_value_row_widths())
        .zip(config.kv_head_dimensions())
        .filter_map(|((key, value), heads)| key.zip(value).zip(heads))
        .fold(0u64, |bytes, ((key, value), (key_head, value_head))| {
            bytes
                .saturating_add(stored(precisions.k, key, key_head))
                .saturating_add(stored(precisions.v, value, value_head))
        })
}

/// The precisions a loaded model's stores use, and why a requested one was
/// not used.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvPrecisionResolution {
    pub requested: KvPrecisions,
    pub resolved: KvPrecisions,
    pub fallbacks: Vec<String>,
}

/// How a graph execution keeps its KV history in place
/// (`append-kv-history-in-place`): each store's rows, the pooled store
/// set its stores belong to, if any, and the precision new stores are
/// created in (`turboquant-kv-history`).
/// How a history's KV layout metadata and compatibility name its
/// precisions (`turboquant-kv-history`): `None` for f32 stores, so f32
/// histories keep the compatibility they always had.
pub(crate) fn kv_quantization_mode(precisions: KvPrecisions) -> Option<String> {
    precisions.quantized().then(|| {
        // Histories in f32 and TurboQuant keep the name they always had;
        // the other precisions name theirs apart.
        let turboquant_only = [precisions.k, precisions.v]
            .into_iter()
            .all(|precision| precision == KvStorePrecision::F32 || precision.is_turboquant());
        let family = if turboquant_only {
            "turboquant-kv"
        } else {
            "kv-precision"
        };
        let mode = format!(
            "{family}:k={},v={}",
            precisions.k.as_str(),
            precisions.v.as_str()
        );
        // A history without an exact head keeps the mode it always had.
        match precisions.exact_rows {
            0 => mode,
            rows => format!("{mode},exact={rows}"),
        }
    })
}

/// The bytes the exact heads of one store set of `capacity` rows take
/// (`keep-turboquant-kv-head-exact`): the first `exact_rows` rows of every
/// TurboQuant store, as `f32`.
pub(crate) fn kv_exact_head_bytes(
    config: &FirstNativeModelConfig,
    precisions: KvPrecisions,
    capacity: u64,
) -> u64 {
    let rows = precisions.exact_rows.min(capacity);
    let head = |precision: KvStorePrecision, width: u64| {
        if precision.is_turboquant() {
            rows.saturating_mul(width).saturating_mul(4)
        } else {
            0
        }
    };
    config
        .kv_row_widths()
        .into_iter()
        .zip(config.kv_value_row_widths())
        .filter_map(|(key, value)| key.zip(value))
        .fold(0u64, |bytes, (key, value)| {
            bytes
                .saturating_add(head(precisions.k, key))
                .saturating_add(head(precisions.v, value))
        })
}

/// The bytes of one store set of `capacity` rows: the K and V of every
/// layer that keeps its own, at that layer's widths and head widths
/// (`per-layer-kv-geometry`; V's own width under latent attention,
/// `express-latent-attention-forms`), in `precisions`
/// (`turboquant-kv-history`).
///
/// Reconciled with the dispatch's per-store admission
/// (`quantize-kv-history` 1.6): a compact non-f32 store with a head --
/// exactly the stores the dispatch admits through the Provider -- is
/// accounted at the same `ProviderExecutionApi::kv_store_stored_bytes`
/// report the dispatch admits it at, which already includes the store's
/// exact head (never added twice). A report of `None` for such a store is
/// an error, `KvCacheUnavailable` with the reason the dispatch refuses the
/// store with (`graph_execution.rs`, the compact admission): the pool must
/// not account a store the dispatch would refuse, so there is no formula
/// fallback for it. Every other store keeps the Runtime formula accounting
/// of [`kv_bytes_per_token`] and [`kv_exact_head_bytes`]. With no execution
/// API passed (`None`, direct callers and tests only -- the prefill
/// propagates resolution failure), every store keeps the formula. The
/// default report is that formula, so a Provider that does not override it
/// leaves the bytes unchanged.
pub(crate) fn try_kv_set_bytes_with_provider_report(
    config: &FirstNativeModelConfig,
    capacity: u64,
    precisions: KvPrecisions,
    provider: Option<&dyn ProviderExecutionApi>,
) -> Result<u64, InferenceApiError> {
    // Without a Provider report, use the original aggregate formula directly.
    if provider.is_none() {
        return Ok(kv_bytes_per_token(config, precisions)
            .saturating_mul(capacity)
            .saturating_add(kv_exact_head_bytes(config, precisions, capacity)));
    }
    let head_dimensions = config.kv_head_dimensions();
    let mut bytes = 0u64;
    // Iterated over the two width vectors, like `kv_exact_head_bytes`: a
    // layer counts when it keeps both its K and V rows. The head
    // dimensions are looked up positionally, like `kv_bytes_per_token`'s
    // three-way zip: a layer beyond their length, or whose entry is
    // `None`, has no head -- it counts no rows and keeps only its
    // exact-head bytes, exactly as the two helpers account it.
    for (layer, (key, value)) in config
        .kv_row_widths()
        .into_iter()
        .zip(config.kv_value_row_widths())
        .enumerate()
    {
        let (Some(key), Some(value)) = (key, value) else {
            continue;
        };
        let heads = head_dimensions.get(layer).copied().flatten();
        for (precision, width, head) in [
            (precisions.k, key, heads.map(|heads| heads.0)),
            (precisions.v, value, heads.map(|heads| heads.1)),
        ] {
            // Mirror the dispatch's admission condition: a compact non-f32
            // store with a head takes the Provider's report, which already
            // includes its exact head (never added twice). Anything else
            // keeps the formula accounting -- its rows at the stored size
            // of its geometry (none without a head dimension; the f32
            // descriptor's bytes when the precision cannot store the
            // geometry), plus its exact head kept as f32.
            let reported = match (head, provider) {
                (Some(head), Some(provider)) if precision != KvStorePrecision::F32 => {
                    let stored = provider.kv_store_stored_bytes(
                        precision,
                        capacity,
                        width,
                        head,
                        precisions.exact_rows,
                    );
                    // The dispatch refuses this store when the report is
                    // None (graph_execution.rs, the compact admission):
                    // same kind, same reason, so the pool never accounts it.
                    Some(stored.ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                        reason: format!(
                            "layer {layer}: a {} store of {width}-wide rows cannot hold \
                             {head}-wide heads",
                            precision.as_str()
                        ),
                    })?)
                }
                _ => None,
            };
            let formula = || -> u64 {
                let rows = head
                    .map(|head| {
                        precision
                            .stored_bytes(1, width, head)
                            .unwrap_or_else(|| width.saturating_mul(4))
                    })
                    .unwrap_or(0)
                    .saturating_mul(capacity);
                let exact = if precision.is_turboquant() {
                    precisions
                        .exact_rows
                        .min(capacity)
                        .saturating_mul(width)
                        .saturating_mul(4)
                } else {
                    0
                };
                rows.saturating_add(exact)
            };
            bytes = bytes.saturating_add(reported.unwrap_or_else(formula));
        }
    }
    Ok(bytes)
}

/// [`try_kv_set_bytes_with_provider_report`] for tests, whose fixtures
/// never reach a refused store: a refusal panics instead of silently
/// falling back to the formula. Production goes through the fallible form.
#[cfg(test)]
pub(crate) fn kv_set_bytes_with_provider_report(
    config: &FirstNativeModelConfig,
    capacity: u64,
    precisions: KvPrecisions,
    provider: Option<&dyn ProviderExecutionApi>,
) -> u64 {
    try_kv_set_bytes_with_provider_report(config, capacity, precisions, provider)
        .expect("a compact store the Provider refuses is an error, not a formula accounting")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvStoreSpec {
    pub(crate) capacity: u64,
    pub(crate) pool_set: Option<u64>,
    pub(crate) precisions: KvPrecisions,
}

impl KvStoreSpec {
    /// f32 stores of `capacity` rows owned by the request.
    pub(crate) fn owned(capacity: u64) -> Self {
        Self {
            capacity,
            pool_set: None,
            precisions: KvPrecisions::default(),
        }
    }
}

/// The capacity bucket for a request needing `rows` rows: the next power
/// of two, at least [`KV_POOL_MIN_CAPACITY`].
pub(crate) fn kv_capacity_bucket(rows: u64) -> u64 {
    rows.max(KV_POOL_MIN_CAPACITY).next_power_of_two()
}

/// A pooled store's resource id.
pub(crate) fn pooled_kv_store_id(set: u64, layer: usize, role: &str) -> TensorResourceId {
    TensorResourceId::new(format!("kv.pool{set}.layer{layer}.{role}.store"))
}

/// Whether `id` names a pooled store.
pub(crate) fn is_pooled_kv_store(id: &TensorResourceId) -> bool {
    id.as_str().starts_with("kv.pool")
}

/// One set of stores (every layer's K and V) of one capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PooledKvSet {
    pub(crate) id: u64,
    pub(crate) capacity: u64,
    /// The precisions its stores were created in (`turboquant-kv-history`);
    /// a set only serves requests whose stores use the same.
    pub(crate) precisions: KvPrecisions,
    pub(crate) bytes: u64,
    last_used: u64,
}

#[derive(Debug)]
pub(crate) struct KvStorePoolState {
    max_bytes: u64,
    next_set: u64,
    tick: u64,
    /// Sets no live request uses, least recently used first out.
    free: Vec<PooledKvSet>,
    /// Each live request's set, by KV state key.
    in_use: BTreeMap<String, PooledKvSet>,
    /// The Provider every set's stores live in.
    provider: Option<ProviderBinding>,
    /// The precisions asked for (`turboquant-kv-history`), or why the
    /// request could not be read.
    requested_precisions: Result<KvPrecisions, String>,
    /// The precisions in use once resolved against the Provider.
    resolution: Option<KvPrecisionResolution>,
}

/// The pool of one loaded model's stores, shared by its engine and its
/// `ProductionLoadedModel`. Bounded by bytes and by sets per capacity
/// bucket. Methods that drop sets return them: the caller releases their
/// stores, which this type cannot reach.
#[derive(Clone, Debug)]
pub(crate) struct KvStorePool(pub(super) Arc<Mutex<KvStorePoolState>>);

impl Default for KvStorePool {
    fn default() -> Self {
        let max_bytes = std::env::var("MAGNETAR_KV_POOL_BYTES")
            .ok()
            .and_then(|bytes| bytes.trim().parse().ok())
            .unwrap_or(DEFAULT_KV_POOL_BYTES);
        let pool = Self::with_max_bytes(max_bytes);
        pool.0.lock().unwrap().requested_precisions = KvPrecisions::from_env();
        pool
    }
}

impl KvStorePool {
    /// A pool of at most `max_bytes`, whose stores are f32.
    pub(crate) fn with_max_bytes(max_bytes: u64) -> Self {
        Self(Arc::new(Mutex::new(KvStorePoolState {
            max_bytes,
            next_set: 0,
            tick: 0,
            free: Vec::new(),
            in_use: BTreeMap::new(),
            provider: None,
            requested_precisions: Ok(KvPrecisions::default()),
            resolution: None,
        })))
    }

    /// Asks for `precisions` (`turboquant-kv-history`) instead of what the
    /// environment names. Takes effect before the first resolution.
    pub(crate) fn request_precisions(&self, precisions: KvPrecisions) {
        let mut state = self.0.lock().unwrap();
        state.requested_precisions = Ok(precisions);
        state.resolution = None;
    }

    /// The precisions in use, resolved once by `resolve` from the
    /// requested ones; an unreadable request resolves to f32 with its
    /// reason. One loaded model keeps one resolution, so its pooled sets
    /// all share their precisions.
    pub(crate) fn resolve_precisions(
        &self,
        resolve: impl FnOnce(KvPrecisions) -> (KvPrecisions, Vec<String>),
    ) -> KvPrecisions {
        let mut state = self.0.lock().unwrap();
        if let Some(resolution) = &state.resolution {
            return resolution.resolved;
        }
        let resolution = match state.requested_precisions.clone() {
            Ok(requested) => {
                let (resolved, fallbacks) = resolve(requested);
                KvPrecisionResolution {
                    requested,
                    resolved,
                    fallbacks,
                }
            }
            Err(reason) => KvPrecisionResolution {
                fallbacks: vec![reason],
                ..KvPrecisionResolution::default()
            },
        };
        for fallback in &resolution.fallbacks {
            eprintln!("[kv precision] {fallback}");
        }
        let resolved = resolution.resolved;
        state.resolution = Some(resolution);
        resolved
    }

    /// The resolution, once a prefill made one.
    pub(crate) fn precision_resolution(&self) -> Option<KvPrecisionResolution> {
        self.0.lock().unwrap().resolution.clone()
    }

    /// A store set of `capacity` rows (`bytes` in all) for the request
    /// keyed `key`: its current one when it has one of that capacity, else
    /// the most recently used free one, else a new one. `None` when the
    /// pool cannot hold a set that large; the request then owns its stores.
    /// Also returns the sets dropped to make room.
    pub(crate) fn acquire(
        &self,
        key: &str,
        capacity: u64,
        precisions: KvPrecisions,
        bytes: u64,
        provider: ProviderBinding,
    ) -> (Option<u64>, Vec<PooledKvSet>) {
        let mut state = self.0.lock().unwrap();
        // One loaded model executes on one Provider; a set never moves.
        if state
            .provider
            .as_ref()
            .is_some_and(|held| *held != provider)
        {
            return (None, Vec::new());
        }
        state.provider = Some(provider);
        state.tick += 1;
        let tick = state.tick;
        let mut dropped = Vec::new();
        if let Some(current) = state.in_use.remove(key) {
            if current.capacity == capacity && current.precisions == precisions {
                let id = current.id;
                state.in_use.insert(
                    key.into(),
                    PooledKvSet {
                        last_used: tick,
                        ..current
                    },
                );
                return (Some(id), dropped);
            }
            // The key's earlier request is over: its set is free again.
            state.free.push(current);
        }
        let reused = state
            .free
            .iter()
            .enumerate()
            .filter(|(_, set)| set.capacity == capacity && set.precisions == precisions)
            .max_by_key(|(_, set)| set.last_used)
            .map(|(index, _)| index);
        let set = match reused {
            Some(index) => state.free.remove(index),
            None => {
                if bytes > state.max_bytes {
                    dropped.extend(state.enforce_bounds());
                    return (None, dropped);
                }
                while state.held_bytes() + bytes > state.max_bytes {
                    let Some(set) = state.pop_least_recently_used(|_| true) else {
                        return (None, dropped);
                    };
                    dropped.push(set);
                }
                state.next_set += 1;
                PooledKvSet {
                    id: state.next_set,
                    capacity,
                    precisions,
                    bytes,
                    last_used: tick,
                }
            }
        };
        let id = set.id;
        state.in_use.insert(
            key.into(),
            PooledKvSet {
                last_used: tick,
                ..set
            },
        );
        dropped.extend(state.enforce_bounds());
        (Some(id), dropped)
    }

    /// The set the request keyed `key` uses: its id, capacity and
    /// precisions.
    pub(crate) fn current(&self, key: &str) -> Option<KvStoreSpec> {
        let state = self.0.lock().unwrap();
        state.in_use.get(key).map(|set| KvStoreSpec {
            capacity: set.capacity,
            pool_set: Some(set.id),
            precisions: set.precisions,
        })
    }

    /// Returns the request's set to the pool, then drops sets beyond the
    /// bounds, least recently used first.
    pub(crate) fn release(&self, key: &str) -> Vec<PooledKvSet> {
        let mut state = self.0.lock().unwrap();
        if let Some(set) = state.in_use.remove(key) {
            state.free.push(set);
        }
        state.enforce_bounds()
    }

    /// The Provider the sets' stores live in.
    pub(crate) fn provider(&self) -> Option<ProviderBinding> {
        self.0.lock().unwrap().provider.clone()
    }

    /// Drops every free set (admission pressure).
    pub(crate) fn drain_free(&self) -> Vec<PooledKvSet> {
        std::mem::take(&mut self.0.lock().unwrap().free)
    }

    /// Bytes held by every set, free or in use.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.0.lock().unwrap().held_bytes()
    }

    /// Resolves the precisions to `resolved`, as a prefill whose stores
    /// support them would (tests).
    #[cfg(test)]
    pub(crate) fn resolve_precisions_to(&self, resolved: KvPrecisions) {
        self.0.lock().unwrap().resolution = Some(KvPrecisionResolution {
            requested: resolved,
            resolved,
            fallbacks: Vec::new(),
        });
    }

    /// How many sets are free (tests).
    #[cfg(test)]
    pub(crate) fn free_sets(&self) -> usize {
        self.0.lock().unwrap().free.len()
    }
}

impl KvStorePoolState {
    fn held_bytes(&self) -> u64 {
        self.free
            .iter()
            .chain(self.in_use.values())
            .map(|set| set.bytes)
            .sum()
    }

    fn pop_least_recently_used(
        &mut self,
        mut eligible: impl FnMut(&PooledKvSet) -> bool,
    ) -> Option<PooledKvSet> {
        let index = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, set)| eligible(set))
            .min_by_key(|(_, set)| set.last_used)
            .map(|(index, _)| index)?;
        Some(self.free.remove(index))
    }

    /// Drops free sets until each capacity bucket holds at most
    /// [`KV_POOL_SETS_PER_BUCKET`] sets and the pool at most its bytes.
    fn enforce_bounds(&mut self) -> Vec<PooledKvSet> {
        let mut dropped = Vec::new();
        loop {
            let crowded = self.free.iter().map(|set| set.capacity).find(|capacity| {
                self.free
                    .iter()
                    .chain(self.in_use.values())
                    .filter(|set| set.capacity == *capacity)
                    .count()
                    > KV_POOL_SETS_PER_BUCKET
            });
            let next = match crowded {
                Some(capacity) => self.pop_least_recently_used(|set| set.capacity == capacity),
                None if self.held_bytes() > self.max_bytes => {
                    self.pop_least_recently_used(|_| true)
                }
                None => None,
            };
            match next {
                Some(set) => dropped.push(set),
                None => return dropped,
            }
        }
    }
}

#[cfg(test)]
mod tests;

/// `quantize-kv-history` 1.6 audit item 1: the pool accounts a compact
/// non-f32 store with a head at the Provider's report, and a refused report
/// is the error the dispatch refuses the store with -- not the Runtime
/// formula. Pinned on a geometry whose 2-wide heads TurboQuant cannot store,
/// so the default report (the formula's own stored-bytes) is `None`.
#[cfg(test)]
mod report_refusal_tests {
    use super::*;

    #[test]
    fn a_compact_store_the_report_refuses_is_an_error_not_a_formula_fallback() {
        // Two layers of 128-wide K and V rows with 2-wide heads.
        let config = FirstNativeModelConfig::new(
            first_native_architecture_metadata(64, 2, 2, 2, 2, 128, 32, 512),
            FirstNativeRopeConfig::standard(64),
        );
        assert_eq!(
            config.kv_head_dimensions(),
            vec![Some((2, 2)), Some((2, 2))]
        );
        let capacity = 256;
        let precisions = KvPrecisions::uniform(KvStorePrecision::Tq4);
        assert_eq!(
            KvStorePrecision::Tq4.stored_bytes_with_head(capacity, 128, 2, precisions.exact_rows),
            None,
            "the precondition: TurboQuant cannot store 2-wide heads"
        );
        let executor = ReferenceCpuExecutor::new();
        let refused = try_kv_set_bytes_with_provider_report(
            &config,
            capacity,
            precisions,
            Some(&executor as &dyn ProviderExecutionApi),
        );
        match refused {
            Err(InferenceApiError::KvCacheUnavailable { reason }) => assert!(
                reason.contains("cannot hold 2-wide heads"),
                "the reason names the refused store: {reason}"
            ),
            other => panic!("a refused compact store must be KvCacheUnavailable, got {other:?}"),
        }
        // Without an execution API nothing is asked, so the formula stands.
        assert!(
            try_kv_set_bytes_with_provider_report(&config, capacity, precisions, None).is_ok(),
            "no execution API keeps the formula accounting"
        );
    }
}
