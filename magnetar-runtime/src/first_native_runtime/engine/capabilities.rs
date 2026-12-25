//! Provider and Kernel capability checks the first-native engine makes before it plans a step.

use super::*;

/// Whether every node reading a KV-cache edge is an `attention` node: an
/// in-place KV store holds more rows than the history, and only attention
/// (through `key_count`) knows to read just the history
/// (`append-kv-history-in-place`).
pub(in crate::first_native_runtime) fn kv_edges_feed_only_attention(
    graph: &ExecutionGraph,
) -> bool {
    if graph.edges.values().any(|edge| {
        edge.kv_cache.as_ref().is_some_and(|metadata| {
            matches!(
                metadata.behavior,
                GraphKvCacheBehavior::HistoryInput
                    | GraphKvCacheBehavior::WindowHistoryInput { .. }
            )
        })
    }) {
        return false;
    }
    let kv_edges: BTreeSet<&TensorEdgeId> = graph
        .edges
        .iter()
        .filter(|(_, edge)| edge.kv_cache.is_some())
        .map(|(id, _)| id)
        .collect();
    graph.nodes.values().all(|node| {
        node.operator.name() == "attention"
            || !node.inputs.iter().any(|input| kv_edges.contains(input))
    })
}

/// Whether `provider` can keep KV history in place: an active prepared
/// `kv-write` Kernel, and every active `attention` Kernel of it honouring
/// `key_count` (`append-kv-history-in-place`).
pub(in crate::first_native_runtime) fn in_place_kv_supported(
    runtime: &Runtime,
    provider: &ProviderBinding,
) -> bool {
    let mut attention = false;
    for entry in runtime.kernel_registry().selectable_entries() {
        if &entry.advertisement.id.provider != provider
            || entry.advertisement.implemented_operator.name() != "attention"
        {
            continue;
        }
        if !entry
            .advertisement
            .id
            .features
            .contains(crate::reference_cpu::KEY_COUNT_FEATURE)
        {
            return false;
        }
        attention = true;
    }
    attention && provider_advertises_operator(runtime, provider, "kv-write")
}

/// Every `rope` node of a Component-built graph must declare exactly the
/// per-frequency scaling the bound configuration carries. A Component that
/// predates `model-config` 1.4.0, or does not understand the scheme, would
/// otherwise build an unscaled graph for a scaled checkpoint and degrade
/// every token silently; one that declares a scaling the checkpoint does
/// not have is just as wrong.
pub(in crate::first_native_runtime) fn validate_rope_frequency_scaling(
    graph: &ExecutionGraph,
    config: &ModelArchitectureConfig,
) -> Result<(), E2eConformanceError> {
    // `express-latent-attention-forms`: YaRN is checked the same way.
    #[derive(Debug, PartialEq)]
    pub(super) enum Declared {
        Banded(crate::operator::RopeBandedFrequencyScaling),
        Yarn(crate::operator::RopeYarnFrequencyScaling),
    }
    let expected = config.rope_frequency_scaling.map(|scaling| match scaling {
        crate::RopeFrequencyScaling::Banded(banded) => Declared::Banded(banded),
        crate::RopeFrequencyScaling::Yarn { scaling, .. } => Declared::Yarn(scaling),
    });
    for (node_id, node) in &graph.nodes {
        if node.operator.name() != "rope" {
            continue;
        }
        let failed = |reason: String| E2eConformanceError::ModelComponentFailed {
            reason: format!("rope node '{node_id:?}': {reason}"),
        };
        let declared =
            match crate::operator::RopeYarnFrequencyScaling::from_attributes(&node.attributes)
                .map_err(failed)?
            {
                Some(yarn) => Some(Declared::Yarn(yarn)),
                None => {
                    crate::operator::RopeBandedFrequencyScaling::from_attributes(&node.attributes)
                        .map_err(failed)?
                        .map(Declared::Banded)
                }
            };
        if declared != expected {
            return Err(E2eConformanceError::ModelComponentFailed {
                reason: format!(
                    "rope node '{node_id:?}' declares frequency scaling {declared:?}, but the \
                     checkpoint's configuration requires {expected:?}; the Model Component \
                     does not implement this model's RoPE"
                ),
            });
        }
    }
    Ok(())
}

/// Whether every active `rope` Kernel of `provider` honours the banded
/// frequency-scaling attributes (and there is at least one).
pub(in crate::first_native_runtime) fn rope_banded_scaling_supported(
    runtime: &Runtime,
    provider: &ProviderBinding,
) -> bool {
    provider_kernels_declare(
        runtime,
        provider,
        "rope",
        crate::operator::ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
    )
}

/// The `(kv-write, attention)` features a Provider advertises to create
/// and read stores in `precision`; `None` for `f32`, which every Provider
/// stores.
pub(in crate::first_native_runtime) fn kv_precision_features(
    precision: KvStorePrecision,
) -> Option<(&'static str, &'static str)> {
    use crate::operator::*;
    match precision {
        KvStorePrecision::F32 => None,
        KvStorePrecision::Bf16 => Some((KV_WRITE_BF16_FEATURE, ATTENTION_BF16_KV_FEATURE)),
        KvStorePrecision::Q8_0 => Some((KV_WRITE_Q8_0_FEATURE, ATTENTION_Q8_0_KV_FEATURE)),
        KvStorePrecision::Q4_0 => Some((KV_WRITE_Q4_0_FEATURE, ATTENTION_Q4_0_KV_FEATURE)),
        KvStorePrecision::Q2_0 => Some((KV_WRITE_Q2_0_FEATURE, ATTENTION_Q2_0_KV_FEATURE)),
        KvStorePrecision::Tq4 | KvStorePrecision::Tq3 => {
            Some((KV_WRITE_TURBOQUANT_FEATURE, ATTENTION_TURBOQUANT_KV_FEATURE))
        }
    }
}

/// Whether `provider` has an active `operator` Kernel and every one of them
/// advertises `feature`: an attribute only some Kernels honour must not
/// reach the others.
pub(in crate::first_native_runtime) fn provider_kernels_declare(
    runtime: &Runtime,
    provider: &ProviderBinding,
    operator: &str,
    feature: &str,
) -> bool {
    let pins = runtime.kernel_registry().pins();
    provider_kernels_declare_under(runtime, pins, provider, operator, feature)
}

/// [`provider_kernels_declare`] for a request holding `pins`.
pub(in crate::first_native_runtime) fn provider_kernels_declare_under(
    runtime: &Runtime,
    pins: &KernelPinSet,
    provider: &ProviderBinding,
    operator: &str,
    feature: &str,
) -> bool {
    let mut found = false;
    for entry in runtime.kernel_registry().selectable_entries_under(pins) {
        if &entry.advertisement.id.provider != provider
            || entry.advertisement.implemented_operator.name() != operator
        {
            continue;
        }
        if !entry.advertisement.id.features.contains(feature) {
            return false;
        }
        found = true;
    }
    found
}
