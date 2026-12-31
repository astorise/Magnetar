//! KV state of a first-native request: pending layers, commit, discard and release.

use super::*;

/// One promoted layer's committed binding, and the binding it replaces (if
/// any), pending this transaction's `commit`.
pub(super) struct PromotedKvLayer {
    pub(super) layer: u32,
    pub(super) binding: KvLayerResourceBinding,
    pub(super) previous: Option<KvLayerResourceBinding>,
    /// Valid rows of an in-place KV store (`append-kv-history-in-place`);
    /// `None` for a copy-based generation.
    pub(super) rows: Option<u64>,
    pub(super) history_schema: Option<super::kv_history_inputs::HistorySchema>,
    pub(super) history_owner: Option<KvCacheId>,
    pub(super) history_position: Option<u64>,
}

/// The KV commit lifecycle, named and typed explicitly (Correctif 11 / task
/// group 9): admission, pending-Resource-ID lookup, Provider materialization
/// under an attempt-unique resource id, then either `commit` (publish every
/// layer's binding to the cache and release the resources each one
/// replaces) or `abort` (release everything this attempt admitted, leaving
/// the cache's prior committed state completely untouched). A transaction
/// promotes every layer under a *new* resource id first, without touching
/// the cache's existing committed bindings at all -- only a fully successful
/// `commit` publishes anything, so a decode step's failed commit cannot
/// leave some layers pointing at this step's data and others at the
/// previous step's.
pub(super) struct KvUpdateTransaction {
    pub(super) provider_binding: ProviderBinding,
    pub(super) executor: Arc<dyn ProviderExecutionApi>,
    pub(super) promoted: Vec<PromotedKvLayer>,
}

impl KvUpdateTransaction {
    /// Resolves the Provider `execute_first_native_graph` actually wrote this step's
    /// pending K/V resources under (carried on `state.provider`), falling
    /// back to Reference CPU only when unset -- `generalize-first-native-
    /// provider-dispatch`'s fix: this used to hardcode Reference CPU
    /// unconditionally, so a non-CPU step's pending writes would be looked
    /// for under the wrong Provider binding at commit time.
    pub(super) fn begin(
        runtime: &Runtime,
        state: &FirstNativeExecutionKvState,
    ) -> Result<Self, InferenceApiError> {
        let provider_binding = state
            .provider
            .clone()
            .unwrap_or_else(|| default_host_provider_binding(runtime));
        let executor = resolve_kernel_execution_provider(runtime, &provider_binding)?;
        Ok(Self {
            provider_binding,
            executor,
            promoted: Vec::new(),
        })
    }

    /// Admits and writes one layer's pending K/V under attempt-unique
    /// resource ids. Does not touch the cache's existing committed
    /// bindings; on failure, the caller should call `abort` to release
    /// everything already promoted earlier this attempt.
    pub(super) fn promote_layer(
        &mut self,
        runtime: &mut Runtime,
        cache: &KvCacheId,
        layer: usize,
        pending: &FirstNativeLayerKvState,
    ) -> Result<(), InferenceApiError> {
        let previous = runtime
            .kv_cache(cache)?
            .layer_resources
            .get(&(layer as u32))
            .cloned();
        // In-place KV (`append-kv-history-in-place`): the step wrote its
        // rows into the layer's stores beyond the committed rows, so
        // committing only adopts the new row count; nothing is copied.
        if let Some(rows) = pending.rows {
            let allocation = |id: &TensorResourceId| {
                runtime
                    .memory()
                    .tensor_residency(id)
                    .and_then(|residency| residency.allocation)
                    .ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                        reason: format!("in-place KV store '{id}' has no admitted allocation"),
                    })
            };
            let binding = KvLayerResourceBinding {
                k: pending.k.clone(),
                v: pending.v.clone(),
                k_allocation: allocation(&pending.k)?,
                v_allocation: allocation(&pending.v)?,
            };
            self.promoted.push(PromotedKvLayer {
                layer: layer as u32,
                binding,
                previous,
                rows: Some(rows),
                history_schema: pending.history_schema.clone(),
                history_owner: pending.history_owner.clone(),
                history_position: pending.history_position,
            });
            return Ok(());
        }
        let binding = promote_pending_kv_layer(
            runtime,
            &self.executor,
            &self.provider_binding,
            cache,
            layer,
            pending,
        )?;
        self.promoted.push(PromotedKvLayer {
            layer: layer as u32,
            binding,
            previous,
            rows: None,
            history_schema: pending.history_schema.clone(),
            history_owner: pending.history_owner.clone(),
            history_position: pending.history_position,
        });
        Ok(())
    }

    /// Releases every resource admitted so far this attempt, leaving the
    /// cache's prior committed state completely untouched.
    pub(super) fn abort(self, runtime: &mut Runtime) {
        // In-place stores are shared with the committed history and were
        // not created by this transaction: nothing of theirs to release.
        for already in self.promoted.iter().filter(|layer| layer.rows.is_none()) {
            let _ = runtime.memory_mut().release(already.binding.k_allocation);
            let _ = runtime.memory_mut().release(already.binding.v_allocation);
            // Best-effort, like the memory releases above: this is already
            // an unwind over a different failure, with nothing further to
            // roll back to if the Provider release itself fails.
            let _ = self
                .executor
                .release_admitted_tensor(runtime.memory_mut(), &already.binding.k);
            let _ = self
                .executor
                .release_admitted_tensor(runtime.memory_mut(), &already.binding.v);
        }
    }

    /// Publishes every promoted layer's binding to the cache and releases
    /// the resources each one replaces, reached only once every layer in
    /// this transaction has been successfully promoted.
    pub(super) fn commit(
        self,
        runtime: &mut Runtime,
        cache: &KvCacheId,
    ) -> Result<LayerKvMap, InferenceApiError> {
        let mut committed = LayerKvMap::new();
        for promoted_layer in self.promoted {
            if let Some(previous) = promoted_layer.previous
                // The same in-place store, still in use.
                && previous.k != promoted_layer.binding.k
            {
                let _ = runtime.memory_mut().release(previous.k_allocation);
                let _ = runtime.memory_mut().release(previous.v_allocation);
                // Best-effort: the new binding above already promoted
                // successfully, so a failure releasing the superseded one
                // is a leak to surface separately, not a reason to fail
                // this otherwise-successful commit.
                // `release_admitted_tensor`, not `release_tensor`: the
                // superseded generation was admitted (and is tracked) by
                // the Provider, so dropping only its storage would leave a
                // stale tracking entry per layer and role per decode step
                // (`bound-memory-manager-bookkeeping`).
                let _ = self
                    .executor
                    .release_admitted_tensor(runtime.memory_mut(), &previous.k);
                let _ = self
                    .executor
                    .release_admitted_tensor(runtime.memory_mut(), &previous.v);
            }
            runtime
                .kv_caches_mut()
                .cache_mut(cache)?
                .layer_resources
                .insert(promoted_layer.layer, promoted_layer.binding.clone());
            committed.insert(
                promoted_layer.layer as usize,
                FirstNativeLayerKvState {
                    k: promoted_layer.binding.k,
                    v: promoted_layer.binding.v,
                    rows: promoted_layer.rows,
                    history_schema: promoted_layer.history_schema,
                    history_owner: promoted_layer.history_owner,
                    history_position: promoted_layer.history_position,
                },
            );
        }
        // The step's recurrent state is accepted with its KV rows.
        super::recurrent_state::commit_recurrent_state(runtime, &self.executor, cache)?;
        Ok(committed)
    }
}

/// Promotes one layer's pending K and V together, admitting and writing
/// both under attempt-unique resource ids. Neither publishes anything to
/// the cache nor releases any prior allocation -- both are
/// [`KvUpdateTransaction::commit`]'s responsibility once it knows the
/// *entire* multi-layer commit succeeded.
pub(super) fn promote_pending_kv_layer(
    runtime: &mut Runtime,
    executor: &Arc<dyn ProviderExecutionApi>,
    provider_binding: &ProviderBinding,
    cache: &KvCacheId,
    layer: usize,
    pending: &FirstNativeLayerKvState,
) -> Result<KvLayerResourceBinding, InferenceApiError> {
    let k = promote_pending_kv_layer_role(
        runtime,
        executor,
        provider_binding,
        cache,
        layer,
        "k",
        &pending.k,
    )?;
    let v = match promote_pending_kv_layer_role(
        runtime,
        executor,
        provider_binding,
        cache,
        layer,
        "v",
        &pending.v,
    ) {
        Ok(value) => value,
        Err(error) => {
            // K was copied under a new identity, but the pair is not yet in
            // the transaction's promoted list. Release it here so aborting a
            // later V failure cannot leak that uncommitted allocation.
            release_pending_kv_resource(runtime, executor, &k.0);
            return Err(error);
        }
    };
    Ok(KvLayerResourceBinding {
        k: k.0,
        v: v.0,
        k_allocation: k.1,
        v_allocation: v.1,
    })
}

/// Monotonic source of attempt-unique KV commit resource-id suffixes
/// (`implement-device-resident-multi-step-cuda-decode`): previously this
/// promotion used the freshly-created `MemoryAllocationId` for uniqueness,
/// but `copy_tensor_admitted` (used below to avoid a host round trip)
/// must be told the destination resource id *before* it admits anything,
/// so no allocation id exists yet to derive a name from. Global and
/// process-wide rather than per-cache/per-layer is deliberate: the only
/// property this needs is "never repeats," which a single counter
/// trivially guarantees, and every real caller commits layers one at a
/// time anyway (no cross-layer parallelism to race).
pub(super) static KV_COMMIT_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_kv_commit_generation() -> u64 {
    KV_COMMIT_GENERATION.fetch_add(1, Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
/// Releases a step's pending KV resource: the Provider's storage and the
/// allocation it tracks for it (a pending write admitted by the Provider,
/// `copy_tensor_admitted`), and a Runtime pre-admission recorded for it (a
/// KV append writes its pending resource through `admit_kernel_output`,
/// which the Provider does not track).
pub(super) fn release_pending_kv_resource(
    runtime: &mut Runtime,
    provider: &Arc<dyn ProviderExecutionApi>,
    id: &TensorResourceId,
) {
    let _ = provider.release_admitted_tensor(runtime.memory_mut(), id);
    if let Some(allocation) = runtime
        .memory_mut()
        .remove_tensor_residency(id)
        .and_then(|residency| residency.allocation)
    {
        let _ = runtime.memory_mut().release(allocation);
    }
}

/// The namespace of the resources that only the decode steps of `cache` use.
fn own_decode_namespace(cache: &KvCacheId) -> String {
    cache.to_string()
}

/// The token of the recorded decode steps of `namespace`.
fn decode_input_resource(namespace: &str) -> TensorResourceId {
    TensorResourceId::new(format!("{namespace}.input.token_ids"))
}

/// Releases what the steps of a cache admitted: the outputs of
/// [`release_shared_edges`], and everything its decode steps have of their
/// own. Every step overwrites them and nothing else frees the last step's, so
/// they outlive the request unless released here.
pub(super) fn release_step_edge_resources(
    runtime: &mut Runtime,
    provider: &Arc<dyn ProviderExecutionApi>,
    cache: &KvCacheId,
) {
    release_shared_edges(runtime, provider, cache);
    let namespace = own_decode_namespace(cache);
    let own = format!("{namespace}.");
    let owned: Vec<TensorResourceId> = runtime
        .memory()
        .tensor_residencies()
        .map(|residency| &residency.tensor)
        .filter(|tensor| tensor.as_str().starts_with(&own))
        .cloned()
        // A graph input has no residency.
        .chain([decode_input_resource(&namespace)])
        .collect();
    for resource in &owned {
        release_pending_kv_resource(runtime, provider, resource);
    }
}

/// Releases the graph node outputs (`edge.*`) that a cache's steps admitted
/// under its session owner: names the steps of every request share.
///
/// Only this cache's own admissions are released: an edge another cache last
/// wrote carries that cache's owner and is left alone, and KV stores, pending
/// resources and captures are never named `edge.*`.
fn release_shared_edges(
    runtime: &mut Runtime,
    provider: &Arc<dyn ProviderExecutionApi>,
    cache: &KvCacheId,
) {
    let owner = MemoryAllocationOwner::Session(cache.to_string());
    let owned: BTreeSet<MemoryAllocationId> = runtime
        .memory()
        .allocations()
        .filter(|allocation| {
            allocation.state == MemoryAllocationState::Active && allocation.request.owner == owner
        })
        .map(|allocation| allocation.id)
        .collect();
    let edges: Vec<TensorResourceId> = runtime
        .memory()
        .tensor_residencies()
        .filter(|residency| {
            residency.tensor.as_str().starts_with("edge.")
                && residency
                    .allocation
                    .is_some_and(|allocation| owned.contains(&allocation))
        })
        .map(|residency| residency.tensor.clone())
        .collect();
    for edge in &edges {
        release_pending_kv_resource(runtime, provider, edge);
    }
}

pub(super) fn promote_pending_kv_layer_role(
    runtime: &mut Runtime,
    executor: &Arc<dyn ProviderExecutionApi>,
    provider_binding: &ProviderBinding,
    cache: &KvCacheId,
    layer: usize,
    role: &str,
    pending_resource: &TensorResourceId,
) -> Result<(TensorResourceId, MemoryAllocationId), InferenceApiError> {
    // The resource id is unique to this promotion attempt (keyed by a
    // monotonic generation counter), not the stable
    // `kv.{cache}.layer{N}.{role}` name a naive implementation might reuse
    // across decode steps -- reusing a stable id would mean this write
    // destructively overwrites the previous step's still-valid committed
    // bytes before the caller knows whether the *whole* multi-layer commit
    // succeeds, making rollback impossible to do correctly (Correctif 11).
    let committed_resource = TensorResourceId::new(format!(
        "kv.{cache}.layer{layer}.{role}.gen{}",
        next_kv_commit_generation()
    ));
    // Checked explicitly, before attempting the copy: a missing pending
    // resource (already committed, aborted, or sabotaged mid-commit by a
    // partial-layer-failure test) is a `KvCacheUnavailable` case this
    // caller already has a specific, tested contract for -- not a
    // `copy_tensor_admitted` failure, whose own error shape does not
    // reliably distinguish "missing" from a genuine device-copy failure
    // across every Provider. Metadata first: `resident_shape` answers from
    // the Provider's own allocation record without materializing any bytes
    // (on the Reference CPU a compact store's `read_tensor_value` would
    // fully dequantize it merely to prove presence). Compatibility
    // fallback: a Provider that implements only the older read path
    // answers `None` from `resident_shape`'s default, so
    // `read_tensor_value` is consulted when -- and only when --
    // `resident_shape` returns `None`.
    if executor.resident_shape(pending_resource).is_none()
        && executor.read_tensor_value(pending_resource).is_none()
    {
        return Err(InferenceApiError::KvCacheUnavailable {
            reason: format!(
                "no pending KV data to commit for layer {layer} ({role}); already committed or aborted?"
            ),
        });
    }
    // Real Provider-side copy: admits and copies in one call (mirroring
    // `write_tensor_admitted`'s own admit-then-write shape), never
    // downloading the pending resource to host merely to change its
    // identity (`implement-device-resident-multi-step-cuda-decode`).
    // `provider_binding` is threaded through purely for its own error-
    // reason formatting below; `copy_tensor_admitted` derives the real
    // Memory Placement (Device or ProviderOwnedOpaque) from the resolved
    // Provider itself, exactly like `write_tensor_admitted` already does.
    let allocation_id = executor
        .copy_tensor_admitted(
            runtime.memory_mut(),
            pending_resource,
            committed_resource.clone(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session(cache.to_string()),
        )
        .map_err(|error| match error {
            TensorValueAdmissionError::Memory(error) => InferenceApiError::MemoryAdmissionFailed {
                reason: format!(
                    "failed to account committed KV resource for layer {layer} ({role}) on \
                     provider '{provider_binding}': {error}"
                ),
            },
            TensorValueAdmissionError::Provider(error) => {
                let reason = format!(
                    "failed to commit KV resource for layer {layer} ({role}) on provider \
                         '{provider_binding}': {error}"
                );
                provider_write_failed(&error, reason)
            }
        })?;
    Ok((committed_resource, allocation_id))
}

impl E2eRuntimeModelExecutionEngine {
    /// One decode step's graph execution: a replay of the request's
    /// captured step when it has one, a captured per-node execution once one
    /// step ran per node, and a per-node execution otherwise or whenever
    /// capture or replay cannot be used (`capture-and-replay-cuda-graphs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_decode_graph(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        token: TokenId,
        absolute_position: u64,
        decode_index: usize,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        selecting: Option<&DeviceSelectionPlan<'_>>,
    ) -> Result<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>), InferenceApiError> {
        timed_pass("step", 1, || {
            self.execute_decode_graph_inner(
                runtime,
                request,
                kv_state,
                execution_plan,
                graphs,
                model_instance,
                token,
                absolute_position,
                decode_index,
                node_events,
                kv_stores,
                selecting,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_decode_graph_inner(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        token: TokenId,
        absolute_position: u64,
        decode_index: usize,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        selecting: Option<&DeviceSelectionPlan<'_>>,
    ) -> Result<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>), InferenceApiError> {
        let ids_tensor =
            HostTensor::new([1], vec![token as f32]).map_err(runtime_generation_failed)?;
        let key = Self::kv_state_key(request);
        // Only steps whose KV history is kept in place: their shapes and
        // resources are the same from one step to the next.
        // A replay would bypass the executor that binds and stages the
        // recurrent state (`support-qwen38-flash-next`).
        if (graphs.recurrent || graphs.history_input) && decode_index == 1 {
            trace_step_capture("not captured", "decode step with Runtime-owned state");
        }
        let replayable = !graphs.recurrent
            && !graphs.history_input
            && self.step_replay.is_enabled()
            && kv_stores.is_some()
            && !kv_state.layer_kv.is_empty()
            && kv_state.layer_kv.values().all(|layer| layer.rows.is_some());
        // A pooled store set outlives its request: its decode step is
        // recorded once for every request the set serves
        // (`reuse-decode-captures-across-requests`).
        if replayable && let Some(set) = kv_stores.and_then(|spec| spec.pool_set) {
            let pooled = (
                graphs.decode_memo.fingerprint(&graphs.decode).clone(),
                set,
                execution_plan.pin_set.id(),
            );
            if let Some(output) = self.execute_pooled_decode_step(
                runtime,
                kv_state,
                execution_plan,
                graphs,
                model_instance,
                &ids_tensor,
                absolute_position,
                node_events,
                kv_stores,
                selecting,
                pooled,
            )? {
                return Ok(output);
            }
        }
        // The request's decode steps have resources of their own: a recording
        // no longer replays once the storage it uses is replaced, and the
        // steps of another request would replace storage they shared.
        let namespace = replayable.then(|| own_decode_namespace(&kv_state.cache));
        if let Some(namespace) = &namespace {
            // A request whose plan was replaced by one of other pins captures
            // again.
            // The stale test reads only; the recording of other pins is
            // released outside any closure, then the filter drops it.
            let recorded = self.step_replay.recorded(&key);
            let stale = recorded
                .as_ref()
                .is_some_and(|recorded| recorded.pin_set != execution_plan.pin_set.id());
            if stale {
                self.step_replay.release(&key);
            }
            if let Some(recorded) = recorded.filter(|_| !stale) {
                if let Some(output) = replay_decode_step(
                    runtime,
                    &recorded,
                    vec![ids_tensor.clone()],
                    absolute_position,
                    selecting,
                )? {
                    return Ok(output);
                }
                // Invalidated: this step runs per node, a later one may
                // capture again.
                self.step_replay.release(&key);
            } else if self.step_replay.is_warm(&key) && !self.step_replay.is_declined(&key) {
                match self.capture_decode_step(
                    runtime,
                    kv_state,
                    execution_plan,
                    graphs,
                    model_instance,
                    ids_tensor.clone(),
                    absolute_position,
                    node_events,
                    kv_stores,
                    namespace,
                )? {
                    Some((recorded, output)) => {
                        trace_step_capture("captured", format!("decode step {decode_index}"));
                        self.step_replay.record(key, recorded);
                        return Ok((output, None));
                    }
                    None => self.step_replay.decline(key.clone()),
                }
            }
        }
        // A step the capture does not replay (its history is kept by copy,
        // or its Provider cannot capture) is a program's after two per-node
        // steps (`compile-decode-programs-at-load`).
        if self.step_replay.program_enabled()
            && !graphs.history_input
            && kv_stores.is_none_or(|spec| spec.pool_set.is_none())
            && (!replayable || self.step_replay.is_declined(&key))
        {
            return self.execute_programmed_decode_step(
                runtime,
                request,
                kv_state,
                execution_plan,
                graphs,
                model_instance,
                ids_tensor,
                absolute_position,
                node_events,
                kv_stores,
                selecting,
            );
        }
        if namespace.is_some() {
            // The outputs of its prefill: no step reads them any more, and
            // none overwrites them either.
            let provider = kv_state
                .provider
                .clone()
                .unwrap_or_else(|| default_host_provider_binding(runtime));
            let provider = resolve_kernel_execution_provider(runtime, &provider)?;
            release_shared_edges(runtime, &provider, &kv_state.cache);
        }
        let output = execute_first_native_graph_namespaced(
            runtime,
            &self.fixture,
            model_instance,
            &kv_state.cache,
            &graphs.decode,
            execution_plan,
            BTreeMap::from([(TensorEdgeId::new("input.token_ids"), ids_tensor)]),
            Some(&kv_state.layer_kv),
            Some(absolute_position),
            node_events,
            MaterializedEdges::Only(&["logits"]),
            Some(&graphs.decode_memo),
            kv_stores,
            namespace.as_deref(),
            true,
        )?;
        if namespace.is_some() {
            self.step_replay.warm(key);
        }
        Ok((output, None))
    }

    /// One decode step of a request whose KV stores are a pooled store set
    /// (`reuse-decode-captures-across-requests`), keyed by the decode graph
    /// and the set rather than by the request: run per node in the set's
    /// decode namespace (whose intermediates outlive the request), then
    /// captured, then replayed by every later step and request of the set.
    /// A step earlier than the recorded one (a shorter prompt) captures
    /// again: a replay only advances positions. `None` when the key is
    /// declined: the caller runs the step as an unpooled request's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_pooled_decode_step(
        &self,
        runtime: &mut Runtime,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        ids_tensor: &HostTensor,
        absolute_position: u64,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        selecting: Option<&DeviceSelectionPlan<'_>>,
        key: PooledDecodeKey,
    ) -> Result<Option<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>)>, InferenceApiError>
    {
        let namespace = pooled_decode_namespace(key.1, &key.0);
        let capture = match self.step_replay.pooled_decode_stage(&key) {
            RecordingStage::Declined => return Ok(None),
            RecordingStage::Replay(recorded) if absolute_position >= recorded.0.position => {
                if let Some(output) = replay_decode_step(
                    runtime,
                    &recorded.0,
                    vec![ids_tensor.clone()],
                    absolute_position,
                    selecting,
                )? {
                    return Ok(Some(output));
                }
                // Invalidated: this step runs per node, the next captures.
                self.step_replay.invalidate_pooled_decode(&key);
                false
            }
            // Before the recorded position: the namespace's intermediates
            // are in place, so this step captures at once.
            RecordingStage::Replay(_) | RecordingStage::Capture => true,
            RecordingStage::Warm => {
                // Keep no namespace for a Provider that cannot capture.
                let captures = match execution_plan.node_bindings.first() {
                    Some(binding) => resolve_kernel_execution_provider(runtime, &binding.provider)?
                        .supports_step_capture(),
                    None => false,
                };
                if !captures {
                    self.step_replay.decline_pooled_decode(key);
                    return Ok(None);
                }
                false
            }
        };
        let input = decode_input_resource(&namespace);
        (self.step_replay).keep_input_with_set(key.1, input.clone());
        if capture {
            let captured = self.capture_step(
                runtime,
                StepToCapture {
                    cache: &kv_state.cache,
                    graph: &graphs.decode,
                    memo: &graphs.decode_memo,
                    inputs: vec![(
                        TensorEdgeId::new("input.token_ids"),
                        input,
                        ids_tensor.clone(),
                    )],
                    input_owner: MemoryAllocationOwner::Session(namespace.clone()),
                    resident: BTreeMap::new(),
                    kv_history: Some(&kv_state.layer_kv),
                    position: absolute_position,
                    resource_namespace: Some(&namespace),
                    advancing_attributes: &STEP_ADVANCING_ATTRIBUTES,
                },
                execution_plan,
                model_instance,
                node_events,
                kv_stores,
            )?;
            return match captured {
                Some((recorded, output)) => {
                    trace_step_capture(
                        "captured",
                        format!("decode step at {absolute_position} for store set {}", key.1),
                    );
                    self.step_replay.record_pooled_decode(key, recorded);
                    Ok(Some((output, None)))
                }
                None => {
                    // The request captures its own step instead.
                    self.step_replay.decline_pooled_decode(key);
                    Ok(None)
                }
            };
        }
        let output = execute_first_native_graph_namespaced(
            runtime,
            &self.fixture,
            model_instance,
            &kv_state.cache,
            &graphs.decode,
            execution_plan,
            BTreeMap::from([(TensorEdgeId::new("input.token_ids"), ids_tensor.clone())]),
            Some(&kv_state.layer_kv),
            Some(absolute_position),
            node_events,
            MaterializedEdges::Only(&["logits"]),
            Some(&graphs.decode_memo),
            kv_stores,
            Some(&namespace),
            // A namespace keeps its resources whatever happens.
            false,
        )?;
        self.step_replay.pooled_decode_warmed(key);
        Ok(Some((output, None)))
    }

    /// Runs one decode step per node inside a step capture. `None` when the
    /// Provider cannot capture it: nothing is recorded, and the caller runs
    /// the step again per node (a step is idempotent: its KV rows land
    /// beyond the committed rows and every output is replaced).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_decode_step(
        &self,
        runtime: &mut Runtime,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        ids_tensor: HostTensor,
        absolute_position: u64,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        namespace: &str,
    ) -> Result<Option<(RecordedDecodeStep, FirstNativeGraphExecutionOutput)>, InferenceApiError>
    {
        self.capture_step(
            runtime,
            StepToCapture {
                cache: &kv_state.cache,
                graph: &graphs.decode,
                memo: &graphs.decode_memo,
                inputs: vec![(
                    TensorEdgeId::new("input.token_ids"),
                    decode_input_resource(namespace),
                    ids_tensor,
                )],
                input_owner: MemoryAllocationOwner::Session(namespace.to_string()),
                resident: BTreeMap::new(),
                kv_history: Some(&kv_state.layer_kv),
                position: absolute_position,
                resource_namespace: Some(namespace),
                advancing_attributes: &STEP_ADVANCING_ATTRIBUTES,
            },
            execution_plan,
            model_instance,
            node_events,
            kv_stores,
        )
    }

    /// Runs one step per node inside a step capture
    /// (`capture-and-replay-cuda-graphs`): a decode step, or a bucketed
    /// prefill (`replay-bucketed-prefill`). `None` when the Provider cannot
    /// capture it: nothing is recorded, and the caller runs the step again
    /// per node.
    pub(super) fn capture_step(
        &self,
        runtime: &mut Runtime,
        step: StepToCapture<'_>,
        execution_plan: &mut PreparedExecutionPlan,
        model_instance: &ModelInstanceId,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
    ) -> Result<Option<(RecordedDecodeStep, FirstNativeGraphExecutionOutput)>, InferenceApiError>
    {
        let Some(provider_binding) = execution_plan
            .node_bindings
            .first()
            .map(|binding| binding.provider.clone())
        else {
            return Ok(None);
        };
        let executor = resolve_kernel_execution_provider(runtime, &provider_binding)?;
        if !executor.supports_step_capture() {
            trace_step_capture("capture skipped", "the Provider does not support it");
            return Ok(None);
        }
        // The inputs are written before the capture starts, as the per-node
        // path writes them: a replay writes each step's values into them.
        let upload_clock = runtime.phase_ledger().clock();
        let mut resident_inputs = step.resident.clone();
        let mut input_resources = Vec::new();
        for (edge, resource, tensor) in step.inputs {
            resident_inputs.insert(edge, (resource.clone(), tensor.shape.clone()));
            executor
                .write_tensor_value_admitted(
                    runtime.memory_mut(),
                    resource.clone(),
                    TensorValue::Host(tensor),
                    MemoryAllocationClass::Tensor,
                    step.input_owner.clone(),
                )
                .map_err(|error| InferenceApiError::ProviderTensorWriteFailed {
                    reason: format!("failed to write graph input resource '{resource}': {error}"),
                })?;
            input_resources.push(resource);
        }
        runtime
            .phase_ledger_mut()
            .record(upload_clock, StepPhase::InputUpload);
        let capture_clock = runtime.phase_ledger().clock();
        let request = StepCaptureRequest {
            advancing_attributes: step
                .advancing_attributes
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
        };
        let begun = executor.begin_step_capture(&request);
        runtime
            .phase_ledger_mut()
            .record(capture_clock, StepPhase::StepCapture);
        if let Err(error) = begun {
            trace_step_capture("capture not begun", error);
            return Ok(None);
        }
        let events_before = node_events.len();
        // Nothing is downloaded while capturing.
        let executed = execute_first_native_graph_with_resident_input(
            runtime,
            &self.fixture,
            model_instance,
            step.cache,
            step.graph,
            execution_plan,
            BTreeMap::new(),
            resident_inputs,
            step.kv_history,
            Some(step.position),
            node_events,
            MaterializedEdges::Only(&[]),
            Some(step.memo),
            kv_stores,
            step.resource_namespace,
            false,
            None,
        );
        let end_clock = runtime.phase_ledger().clock();
        let captured = match executed {
            Ok(output) => match executor.end_step_capture() {
                Ok(capture) => Some((capture, output)),
                Err(error) => {
                    trace_step_capture("capture not ended", error);
                    None
                }
            },
            Err(error) => {
                trace_step_capture("captured step failed", format!("{error:?}"));
                executor.abort_step_capture();
                None
            }
        };
        runtime
            .phase_ledger_mut()
            .record(end_clock, StepPhase::StepCapture);
        let Some((capture, (dispatch, _, layer_kv, provider))) = captured else {
            node_events.truncate(events_before);
            return Ok(None);
        };
        let logits = match step.resource_namespace {
            Some(namespace) => TensorResourceId::new(format!("{namespace}.edge.logits")),
            None => graph_edge_resource_id("logits"),
        };
        let Some(logits_shape) = executor.resident_shape(&logits) else {
            trace_step_capture("capture dropped", "the logits are not resident");
            executor.release_step_capture(&capture);
            node_events.truncate(events_before);
            return Ok(None);
        };
        let materialize_clock = runtime.phase_ledger().clock();
        let bindings = materialize_first_native_graph_bindings(
            &*executor,
            &BTreeMap::from([(
                TensorEdgeId::new("logits"),
                (logits.clone(), logits_shape.clone()),
            )]),
        )
        .inspect_err(|_| executor.release_step_capture(&capture))?;
        runtime
            .phase_ledger_mut()
            .record(materialize_clock, StepPhase::OutputMaterialize);
        PASS_STAGE.store(2, std::sync::atomic::Ordering::Relaxed);
        let recorded = RecordedDecodeStep {
            capture,
            executor: executor.clone(),
            provider: provider.clone(),
            pin_set: execution_plan.pin_set.id(),
            position: step.position,
            inputs: input_resources,
            resident: step.resident,
            logits: (logits, logits_shape),
            layer_kv: layer_kv.clone(),
            dispatch: dispatch.clone(),
        };
        Ok(Some((recorded, (dispatch, bindings, layer_kv, provider))))
    }

    /// Promotes each layer's *pending* K/V resource (written by
    /// `execute_first_native_graph_nodes` during this step) to the cache's
    /// *committed* resource, atomically across every layer, via
    /// [`KvUpdateTransaction`].
    pub(super) fn promote_pending_kv_resources(
        &self,
        runtime: &mut Runtime,
        state: &FirstNativeExecutionKvState,
    ) -> Result<LayerKvMap, InferenceApiError> {
        let mut transaction = KvUpdateTransaction::begin(runtime, state)?;
        for (&layer, pending) in state.layer_kv.iter() {
            if let Err(error) = transaction.promote_layer(runtime, &state.cache, layer, pending) {
                transaction.abort(runtime);
                return Err(error);
            }
        }
        transaction.commit(runtime, &state.cache)
    }
}

/// A step [`E2eRuntimeModelExecutionEngine::capture_step`] runs inside a
/// capture.
pub(super) struct StepToCapture<'a> {
    pub(super) cache: &'a KvCacheId,
    pub(super) graph: &'a ExecutionGraph,
    pub(super) memo: &'a GraphExecutionMemo,
    /// Each graph input: its edge, the resource a replay writes it into,
    /// and this step's value.
    pub(super) inputs: Vec<(TensorEdgeId, TensorResourceId, HostTensor)>,
    pub(super) input_owner: MemoryAllocationOwner,
    /// The graph inputs that the Provider holds and every replay reads there.
    pub(super) resident: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    pub(super) kv_history: Option<&'a LayerKvMap>,
    pub(super) position: u64,
    pub(super) resource_namespace: Option<&'a str>,
    /// The attributes a replay's offset advances
    /// (`StepCaptureRequest::advancing_attributes`).
    pub(super) advancing_attributes: &'a [&'a str],
}

#[cfg(test)]
mod tests;
