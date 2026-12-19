//! Opt-in local routing of a generation request across the Model Instances of
//! this Runtime (E05, task 4.1).
//!
//! The Runtime builds the per-instance load snapshots that
//! [`crate::instance_routing::route_instance`] needs from state it holds: the
//! KV pages and tokens each instance's caches occupy in the shared KV page
//! pool, and the pool's free pages. Memory-quota headroom is read by the
//! router itself from the manager's ledger. FLOP quota and TTFT are not held
//! by the Runtime, so the caller supplies them; an objective that needs a
//! figure nobody supplied refuses the route.
//!
//! Nothing here changes Runtime state, and the default generation path does
//! not call it.

use std::collections::BTreeMap;

use crate::generation::GenerationModelReference;
use crate::instance_routing::{
    InstanceRouteDecision, InstanceRouteLoad, InstanceRouteRequest, InstanceRoutingError,
    InstanceSignalOverrides, RouteSignal, route_instance,
};
use crate::kv_cache::{DEFAULT_KV_PAGE_SIZE_TOKENS, KvCacheLifecycleState};
use crate::model_instance::ModelInstanceId;

use super::Runtime;

impl Runtime {
    /// Routes `request` across this Runtime's Model Instances. `signals` gives
    /// the FLOP quota of every admitted instance (always required) and, when
    /// the request sets a TTFT objective, its estimated TTFT. Read-only.
    pub fn route_generation_instance(
        &self,
        request: &InstanceRouteRequest,
        signals: &InstanceSignalOverrides,
    ) -> Result<InstanceRouteDecision, InstanceRoutingError> {
        let loads = self.instance_route_loads(request, signals)?;
        route_instance(self.model_instances(), request, &loads)
    }

    fn instance_route_loads(
        &self,
        request: &InstanceRouteRequest,
        signals: &InstanceSignalOverrides,
    ) -> Result<BTreeMap<ModelInstanceId, InstanceRouteLoad>, InstanceRoutingError> {
        let pool = self.kv_page_pool_stats();
        let page_size = u64::from(DEFAULT_KV_PAGE_SIZE_TOKENS);
        let free_tokens = u64::from(pool.free_pages).saturating_mul(page_size);
        let page_count = u64::from(pool.page_count);

        let mut loads = BTreeMap::new();
        for instance in self.model_instances().instances() {
            let id = instance.id.clone();
            // A refused instance gets no snapshot, so `route_instance` reports
            // it as not admitted instead of as missing a load.
            if self.model_instances().generation_reference(&id).is_err() {
                continue;
            }
            let (occupied_tokens, held_pages) = self.kv_footprint(&id)?;
            let supplied = signals.get(&id);
            let flop_quota_remaining = supplied
                .and_then(|signal| signal.flop_quota_remaining)
                .ok_or_else(|| InstanceRoutingError::MissingSignal {
                    instance: id.clone(),
                    signal: RouteSignal::FlopQuota,
                })?;
            let estimated_ttft_steps = match (
                request.route.ttft_objective_steps,
                supplied.and_then(|signal| signal.estimated_ttft_steps),
            ) {
                (Some(_), None) => {
                    return Err(InstanceRoutingError::MissingSignal {
                        instance: id,
                        signal: RouteSignal::Ttft,
                    });
                }
                // No TTFT objective: the router never reads this figure.
                (None, supplied) => supplied.unwrap_or(0),
                (Some(_), Some(steps)) => steps,
            };
            // Pressure is the share of the shared pool's pages this instance
            // holds, as a percentage. An empty pool has no pressure.
            let pressure = held_pages
                .saturating_mul(100)
                .checked_div(page_count)
                .unwrap_or(0)
                .min(100);
            loads.insert(
                id,
                InstanceRouteLoad {
                    occupied_kv_tokens: to_usize(occupied_tokens),
                    // The instance can grow into its own tokens plus the
                    // pool's free pages. A partly filled page's slack is not
                    // counted, so the bound is conservative.
                    kv_capacity_tokens: to_usize(occupied_tokens.saturating_add(free_tokens)),
                    flop_quota_remaining,
                    pressure_percent: u8::try_from(pressure).unwrap_or(u8::MAX),
                    estimated_ttft_steps,
                },
            );
        }
        Ok(loads)
    }

    /// Tokens and pages the live caches of `instance` hold in the KV pool.
    fn kv_footprint(&self, instance: &ModelInstanceId) -> Result<(u64, u64), InstanceRoutingError> {
        let model = GenerationModelReference::ModelInstance(instance.clone());
        let mut tokens = 0u64;
        let mut physical_pages = std::collections::BTreeSet::new();
        for cache in self.kv_caches.caches().filter(|cache| {
            cache.compatibility.model == model
                && !matches!(
                    cache.lifecycle,
                    KvCacheLifecycleState::Released | KvCacheLifecycleState::Evicted
                )
        }) {
            let metadata = self.kv_caches.page_metadata(&cache.id).map_err(|error| {
                InstanceRoutingError::KvAccounting {
                    instance: instance.clone(),
                    reason: error.to_string(),
                }
            })?;
            debug_assert_eq!(
                metadata.page_size_tokens, DEFAULT_KV_PAGE_SIZE_TOKENS,
                "every Runtime KV pool is built with the default page size"
            );
            // Forks share physical pages copy-on-write, so the page table's
            // length would count one physical page once per fork. The union of
            // physical page indices is the instance's real footprint.
            let held = self
                .kv_caches
                .physical_page_indices(&cache.id)
                .map_err(|error| InstanceRoutingError::KvAccounting {
                    instance: instance.clone(),
                    reason: error.to_string(),
                })?;
            physical_pages.extend(held);
            tokens = tokens.saturating_add(u64::from(cache.layout.current_token_length));
        }
        let pages = physical_pages.len() as u64;
        Ok((tokens, pages))
    }
}

fn to_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
impl Runtime {
    /// Replaces the KV page pool with one of `page_count` pages at the default
    /// page size, so a test can fill a small pool through real caches. Only
    /// valid before any cache exists.
    pub(crate) fn replace_kv_page_pool_for_tests(&mut self, page_count: u32) {
        assert!(
            self.kv_caches.caches().next().is_none(),
            "the KV page pool can only be replaced before any cache exists"
        );
        let pool =
            crate::kv_page_pool::KvPagePool::new_ledger(DEFAULT_KV_PAGE_SIZE_TOKENS, page_count)
                .unwrap();
        self.kv_caches = crate::kv_cache::KvCacheManager::with_page_pool(pool);
    }
}
