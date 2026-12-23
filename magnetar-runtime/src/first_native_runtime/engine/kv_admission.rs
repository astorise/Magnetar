//! The KV history a request certainly allocates, for the early prefill
//! refusal (`prefill_admission`).

use super::*;
use crate::layer_placement::LayerPlacement;
use magnetar_core::DeviceId;

impl E2eRuntimeModelExecutionEngine {
    /// The bytes of the KV stores the first pass of `request` creates on
    /// each Device. Every layer's K and V store is created whole, for every
    /// row the request can reach (`rows_needed`), when the pass reaches the
    /// layer, and lives as long as the request.
    ///
    /// Only what is certain is counted, at the size the dispatch admits it.
    /// Nothing is when the history is not kept in place, or when the pool can
    /// hold the request's set, which may then be one it already holds. A
    /// store whose layer no segment of `placement` names is left out.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::first_native_runtime) fn new_kv_history_bytes(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
        plan: &PreparedExecutionPlan,
        graphs: &CachedGraphs,
        placement: Option<&LayerPlacement>,
        bucketed: bool,
        rows_needed: u64,
    ) -> BTreeMap<DeviceId, u64> {
        let mut bytes = BTreeMap::new();
        let Some(executing) = plan.node_bindings.first() else {
            return bytes;
        };
        let binding = &executing.provider;
        if self.copy_based_kv
            || !in_place_kv_supported(runtime, binding)
            || !graphs
                .prefill_memo
                .kv_edges_feed_only_attention(&graphs.prefill)
        {
            return bytes;
        }
        let Ok(provider) = resolve_kernel_execution_provider(runtime, binding) else {
            return bytes;
        };
        let (precisions, _) = self.request_kv_precisions(runtime, request, Some(binding));
        if bucketed
            && self
                .kv_set_bytes(
                    self.pooled_kv_capacity(rows_needed),
                    precisions,
                    Some(provider.as_ref()),
                )
                .is_ok_and(|set| self.kv_pool.can_hold(set))
        {
            return bytes;
        }
        // Without a placement, the plan names the Device of every node.
        let planned = executing.device.as_ref().map(|device| device.id());
        let head_dimensions = self.fixture.config.kv_head_dimensions();
        let outputs = graphs.prefill.nodes.values().flat_map(|node| &node.outputs);
        for edge in outputs.filter_map(|id| graphs.prefill.edges.get(id)) {
            let Some((layer, role)) = edge
                .kv_cache
                .as_ref()
                .and_then(|kv| parse_kv_cache_id(&kv.cache_id).ok())
            else {
                continue;
            };
            let [_, width] = edge.descriptor.shape.dimensions[..] else {
                continue;
            };
            let device = match placement {
                None => planned,
                Some(placement) => placement
                    .segments()
                    .iter()
                    .find(|segment| {
                        (segment.first_layer as usize..segment.end_layer as usize).contains(&layer)
                    })
                    .map(|segment| &segment.device),
            };
            let Some(device) = device else {
                continue;
            };
            let precision = precisions.for_role(role);
            let head =
                head_dimensions
                    .get(layer)
                    .copied()
                    .flatten()
                    .map(|(key, value)| match role {
                        KvRole::K => key,
                        KvRole::V => value,
                    });
            // As the dispatch admits it: a compact store at the size its
            // Provider reports, any other as f32 rows.
            let store = match head {
                Some(head) if precision != KvStorePrecision::F32 => provider
                    .kv_store_stored_bytes(
                        precision,
                        rows_needed,
                        width,
                        head,
                        precisions.exact_rows,
                    )
                    .unwrap_or(0),
                _ => rows_needed.saturating_mul(width).saturating_mul(4),
            };
            let total: &mut u64 = bytes.entry(device.clone()).or_default();
            *total = total.saturating_add(store);
        }
        bytes
    }
}
