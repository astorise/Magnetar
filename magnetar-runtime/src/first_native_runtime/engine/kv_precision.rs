//! Resolution of the KV store precisions a request asks for, against its Provider.

use super::*;

impl E2eRuntimeModelExecutionEngine {
    /// The precisions this loaded model's KV stores are created in
    /// (`turboquant-kv-history`), resolved once: a requested TurboQuant
    /// precision is kept for a role only when `provider` advertises
    /// TurboQuant stores on `kv-write` and on every attention Kernel and
    /// every layer's head width for that role allows it; otherwise the role
    /// is f32 and the reason is recorded.
    pub(in crate::first_native_runtime) fn resolve_kv_precisions(
        &self,
        runtime: &Runtime,
        provider: Option<&ProviderBinding>,
    ) -> KvPrecisions {
        self.kv_pool.resolve_precisions(|requested| {
            self.resolve_requested_kv_precisions(runtime, provider, requested)
        })
    }

    /// The precisions a request's stores use: its own override
    /// (`quantize-kv-history` 1.1) resolved against `provider`, or the
    /// model's. An override is not cached on the model, so it can differ
    /// from the model's own resolution; its fallbacks are reported.
    pub(in crate::first_native_runtime) fn request_kv_precisions(
        &self,
        runtime: &Runtime,
        request: &GenerationRequest,
        provider: Option<&ProviderBinding>,
    ) -> (KvPrecisions, Vec<String>) {
        match request.parameters.kv_precisions {
            None => (self.resolve_kv_precisions(runtime, provider), Vec::new()),
            Some(requested) => self.resolve_requested_kv_precisions(runtime, provider, requested),
        }
    }

    /// `requested` resolved against `provider`, with the reasons for each
    /// role that falls back to f32. Not cached.
    pub(super) fn resolve_requested_kv_precisions(
        &self,
        runtime: &Runtime,
        provider: Option<&ProviderBinding>,
        requested: KvPrecisions,
    ) -> (KvPrecisions, Vec<String>) {
        let head_dimensions = self.fixture.config.kv_head_dimensions();
        let mut fallbacks = Vec::new();
        let mut resolve_role =
            |role: &str, precision: KvStorePrecision, pick: fn(&(u64, u64)) -> u64| {
                if precision == KvStorePrecision::F32 {
                    return KvStorePrecision::F32;
                }
                let advertised = provider.is_some_and(|provider| {
                    kv_precision_features(precision).is_some_and(|(write, read)| {
                        provider_kernels_declare(runtime, provider, "kv-write", write)
                            && provider_kernels_declare(runtime, provider, "attention", read)
                    })
                });
                if !advertised {
                    fallbacks.push(format!(
                        "{role}: {} requested, but the Provider does not advertise {} KV \
                     stores on kv-write and every attention Kernel; f32 stores",
                        precision.as_str(),
                        precision.as_str()
                    ));
                    return KvStorePrecision::F32;
                }
                if let Some(width) = head_dimensions
                    .iter()
                    .flatten()
                    .map(pick)
                    .find(|width| !precision.supports_head_dimension(*width))
                {
                    fallbacks.push(format!(
                        "{role}: {} requested, but a layer's {role} heads are {width} wide, \
                     which {} cannot store; f32 stores",
                        precision.as_str(),
                        precision.as_str()
                    ));
                    return KvStorePrecision::F32;
                }
                precision
            };
        let mut resolved = KvPrecisions {
            k: resolve_role("K", requested.k, |(key, _)| *key),
            v: resolve_role("V", requested.v, |(_, value)| *value),
            exact_rows: 0,
        };
        // An exact head (`keep-turboquant-kv-head-exact`) only where a
        // TurboQuant store is, and the Provider keeps one.
        if requested.exact_rows > 0 && resolved.turboquant() {
            let advertised = provider.is_some_and(|provider| {
                provider_kernels_declare(
                    runtime,
                    provider,
                    "kv-write",
                    crate::operator::KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE,
                )
            });
            if advertised {
                resolved.exact_rows = requested.exact_rows;
            } else {
                fallbacks.push(format!(
                    "exact head of {} rows requested, but the Provider does not advertise \
                     exact heads on kv-write; every row quantized",
                    requested.exact_rows
                ));
            }
        }
        (resolved, fallbacks)
    }

    /// A KV history's precisions (`turboquant-kv-history`): a prefill
    /// records the precisions its stores are created in, in the history's
    /// compatibility and KV layout metadata; a later step only continues a
    /// history whose recorded precisions are those this model's stores now
    /// resolve to, and refuses any other as incompatible.
    pub(in crate::first_native_runtime) fn check_kv_history_precisions(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &mut FirstNativeExecutionKvState,
        prefill: bool,
        execution_plan: &PreparedExecutionPlan,
    ) -> Result<(), InferenceApiError> {
        let provider = execution_plan
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone());
        // A step's precisions were reported at its prefill.
        let (precisions, _) = self.request_kv_precisions(runtime, request, provider.as_ref());
        let mode = kv_quantization_mode(precisions);
        if !prefill {
            let mut requested = kv_state.compatibility.clone();
            requested.quantization_mode = mode;
            runtime.validate_kv_cache_reuse(&kv_state.cache, &requested, None)?;
            return Ok(());
        }
        kv_state.compatibility.quantization_mode = mode.clone();
        let cache = runtime
            .kv_caches_mut()
            .cache_mut(&kv_state.cache)
            .map_err(InferenceApiError::from)?;
        cache.compatibility.quantization_mode = mode.clone();
        cache.layout.quantization = mode.map(|mode| KvCacheQuantization {
            mode,
            // One f32 norm per head row.
            group_size: None,
            scale_dtype: Some(DTypeDescriptor::portable(ComputeDType::Float32)),
        });
        Ok(())
    }

    /// The bytes of one store set of `capacity` rows, reconciled with the
    /// Provider reports the dispatch admits each store at
    /// (`quantize-kv-history` 1.6): a compact non-f32 store with a head is
    /// accounted at the same `kv_store_stored_bytes` report, every other
    /// store at the Runtime formula accounting. A compact store the report
    /// refuses is `KvCacheUnavailable`, the error the dispatch refuses it
    /// with. The prefill passes the resolved execution API, propagating
    /// resolution failure; `None` -- direct callers and tests only --
    /// keeps the formula accounting.
    pub(super) fn kv_set_bytes(
        &self,
        capacity: u64,
        precisions: KvPrecisions,
        provider: Option<&dyn ProviderExecutionApi>,
    ) -> Result<u64, InferenceApiError> {
        super::super::kv_pool::try_kv_set_bytes_with_provider_report(
            &self.fixture.config,
            capacity,
            precisions,
            provider,
        )
    }
}
