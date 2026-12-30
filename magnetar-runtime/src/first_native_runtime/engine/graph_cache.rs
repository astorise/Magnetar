//! Per-model cache of Component graphs, prepared plans and what each cached graph is known to be.

use super::*;

/// How many graphs of a prompt's exact length one loaded model keeps.
pub(crate) const COMPONENT_GRAPH_CACHE_CAPACITY: usize = 8;

/// How many graphs of the lengths every request shares one loaded model
/// keeps: the prompt buckets, the chunks, and the passes over several rows.
/// By default there are 22 of them. The graphs of `Qwen2.5-0.5B-Instruct` take
/// 3 MiB for each length.
pub(crate) const SHARED_GRAPH_CACHE_CAPACITY: usize = 32;

/// A served prompt longer than every bucket runs in passes of a multiple of
/// this many rows.
const SERVED_LENGTH_STEP: u64 = 32;

/// The length that runs `rows` prompt rows no bucket holds, in a pass of at
/// most `longest`.
fn shared_length(rows: u64, longest: u64) -> u64 {
    rows.next_multiple_of(SERVED_LENGTH_STEP).min(longest)
}

/// The execution graphs one loaded model's Component built. Ordinary graphs
/// are keyed by prompt length and extend graphs by row count. As for ordinary
/// in-place decode, the absolute position is an execution input: RoPE and
/// position-range receive the Runtime's advancing override, and causal
/// attention derives query alignment from the KV and query shapes. Plans are
/// prepared against these exact graphs and every step dispatches them, so a
/// step can never execute a graph other than the one its plan was
/// fingerprinted against. Bounded, least recently used first out, with a
/// bound for the lengths requests share and one for exact prompt lengths: a
/// run of prompts of unusual lengths evicts none of the shared graphs.
#[derive(Clone, Default)]
pub(crate) struct ComponentGraphCache {
    pub(in crate::first_native_runtime) entries: Arc<Mutex<VecDeque<CachedComponentGraphs>>>,
    /// The Provider graphs are fused for (`graph_fusion`), or `None` to
    /// keep every graph exactly as its Component built it.
    pub(in crate::first_native_runtime) fusion: Arc<Mutex<Option<ProviderBinding>>>,
    /// Whether the Provider splits the model by tensor parallelism, so
    /// row-parallel matmuls must keep their addends unfused.
    pub(in crate::first_native_runtime) tensor_parallel: Arc<std::sync::atomic::AtomicBool>,
    /// Where the Runtime placed the model's layers, on a Provider with
    /// several Devices; `None` when one Device runs every Kernel.
    pub(in crate::first_native_runtime) layer_placement:
        Arc<Mutex<Option<Arc<crate::layer_placement::LayerPlacement>>>>,
    /// The prompt buckets of a bucketed prefill (`replay-bucketed-prefill`),
    /// ascending; empty when prefills run at the prompt's exact length.
    pub(in crate::first_native_runtime) prefill_buckets: Arc<Mutex<Vec<u64>>>,
    /// The chunk length of a chunked prefill (`chunk-long-prefills`): a
    /// longer prompt runs in passes of this many rows. `0` runs every
    /// prompt in one pass.
    pub(in crate::first_native_runtime) prefill_chunk: Arc<std::sync::atomic::AtomicU64>,
    /// The longest pass of the prompts being served (`serve`), or `0` while
    /// no session is served.
    served_chunk: Arc<std::sync::atomic::AtomicU64>,
    /// Whether the served prompts longer than that run in several passes.
    served_splits: Arc<std::sync::atomic::AtomicBool>,
    /// A validated 1.19 Component on the qualified Reference CPU path.
    pub(in crate::first_native_runtime) history_prefill_contract:
        Arc<std::sync::atomic::AtomicBool>,
    /// Whether the prepared executable Component contract exports
    /// `build-extend-graph`. Export presence does not bypass invocation or
    /// execution validation.
    pub(in crate::first_native_runtime) extend_graph_export: Arc<std::sync::atomic::AtomicBool>,
    /// Whether a graph the Component built took its history as inputs. It
    /// holds for the Component, whatever the length, so it outlives the entry
    /// that showed it.
    history_inputs: Arc<std::sync::atomic::AtomicBool>,
    /// Whether the validated graph passes (`graph_passes::optimize_graph`)
    /// run on every built graph. Off by default; `MAGNETAR_GRAPH_PASSES=1`
    /// turns them on as well.
    pub(in crate::first_native_runtime) graph_passes: Arc<std::sync::atomic::AtomicBool>,
    /// What the graph gate did with the rewrites of this model's graphs.
    pub(in crate::first_native_runtime) rewrite_stats: Arc<Mutex<GraphRewriteStats>>,
    /// The reason the tuning policy disabled graph fusion for this cache,
    /// when it did (`select-kernels-from-measured-context` task 4.1): the
    /// operator's diagnostic reason, retained beside the fusion slot it
    /// emptied. `None` under the default policy, which disables nothing.
    pub(in crate::first_native_runtime) fusion_disabled_reason: Arc<Mutex<Option<String>>>,
}

/// The graph rewrites (fusions and graph passes) the graph gate checked. A
/// pass that leaves a graph as it was is not a rewrite.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GraphRewriteStats {
    /// Rewrites submitted to the gate, accepted or not.
    pub checked: u64,
    /// Rewrites it refused; each kept its graph as it was.
    pub refused: u64,
}

/// Counts one gate verdict and reports a refusal, which is otherwise only a
/// graph left unoptimized.
fn count_rewrite(
    stats: &Mutex<GraphRewriteStats>,
    refusal: Option<&crate::graph_passes::GraphPassRejection>,
) {
    if let Some(refusal) = refusal {
        eprintln!("[graph gate] warning: rewrite refused, graph kept: {refusal}");
    }
    let mut stats = stats.lock().unwrap();
    stats.checked += 1;
    stats.refused += u64::from(refusal.is_some());
}

/// Publishes `candidate`, the output of one rewrite of `graph` that fused
/// `fused` nodes, only if the graph gate accepts it. A rejected candidate
/// keeps `graph` (and counts as no fusion). The verdict is counted in
/// `stats`, unless the pass changed nothing.
pub(crate) fn publish_or_keep(
    graph: &ExecutionGraph,
    candidate: ExecutionGraph,
    fused: usize,
    catalog: &OperatorCatalog,
    stats: &Mutex<GraphRewriteStats>,
) -> (ExecutionGraph, usize) {
    match crate::graph_passes::publish_rewrite(graph, candidate, catalog) {
        Ok(published) => {
            if fused > 0 {
                count_rewrite(stats, None);
            }
            (published, fused)
        }
        Err(refusal) => {
            // Without a fusion, what the gate refuses is `graph` itself.
            if fused > 0 {
                count_rewrite(stats, Some(&refusal));
            }
            (graph.clone(), 0)
        }
    }
}

/// What the Runtime reads from a cached graph (prefill, decode, history
/// decode or extend): the `logits` edge, which `finish-graph` renames the
/// Component's output to. What the session keeps (KV history, recurrent
/// state) is a side effect of the passes and survives without being named. A
/// graph where no node produces `logits` has outputs that cannot be named:
/// every edge no node reads is kept.
fn runtime_roots(graph: &ExecutionGraph) -> std::collections::BTreeSet<TensorEdgeId> {
    let produced = || graph.nodes.values().flat_map(|node| &node.outputs);
    let logits = TensorEdgeId::new("logits");
    if produced().any(|edge| *edge == logits) {
        return [logits].into();
    }
    let read: std::collections::BTreeSet<&TensorEdgeId> =
        graph.nodes.values().flat_map(|node| &node.inputs).collect();
    produced()
        .filter(|edge| !read.contains(edge))
        .cloned()
        .collect()
}

/// A graph-cache key. Extend lengths are a separate key family rather than
/// being packed into the prompt length, so a verify graph is never mistaken
/// for a prefill/decode pair of the same length.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::first_native_runtime) enum ComponentGraphCacheKey {
    Prompt(u64),
    Extend(u64),
}

/// The graph family stored under one key.
#[derive(Clone)]
pub(in crate::first_native_runtime) enum CachedComponentGraph {
    Pair(Arc<CachedGraphs>),
    Extend(Arc<CachedExtendGraph>),
}

pub(in crate::first_native_runtime) type CachedComponentGraphs =
    (ComponentGraphCacheKey, CachedComponentGraph);

/// What every step derives from a graph alone: its plan fingerprint and
/// its execution order. A cached graph never changes, so each is computed
/// at most once instead of on every step.
#[derive(Default)]
pub(crate) struct GraphExecutionMemo {
    pub(in crate::first_native_runtime) fingerprint:
        std::sync::OnceLock<ExecutionGraphSemanticFingerprint>,
    pub(in crate::first_native_runtime) order: std::sync::OnceLock<Vec<ExecutionNodeId>>,
    pub(in crate::first_native_runtime) kv_edges_feed_only_attention: std::sync::OnceLock<bool>,
}

impl GraphExecutionMemo {
    pub(in crate::first_native_runtime) fn fingerprint(
        &self,
        graph: &ExecutionGraph,
    ) -> &ExecutionGraphSemanticFingerprint {
        self.fingerprint
            .get_or_init(|| semantic_graph_fingerprint(graph))
    }

    pub(in crate::first_native_runtime) fn kv_edges_feed_only_attention(
        &self,
        graph: &ExecutionGraph,
    ) -> bool {
        *self
            .kv_edges_feed_only_attention
            .get_or_init(|| kv_edges_feed_only_attention(graph))
    }

    pub(in crate::first_native_runtime) fn order(
        &self,
        graph: &ExecutionGraph,
    ) -> Result<&[ExecutionNodeId], InferenceApiError> {
        if let Some(order) = self.order.get() {
            return Ok(order);
        }
        let order = first_native_graph_execution_order(graph)?;
        Ok(self.order.get_or_init(|| order))
    }
}

/// Activation peaks per Device, see `prefill_admission::activation_peaks`.
pub(crate) type PrefillActivationPeaks =
    BTreeMap<DeviceId, crate::prefill_admission::ActivationPeak>;

/// A loaded model's graphs for one prompt length, with each graph's
/// [`GraphExecutionMemo`]. Only ever shared behind an `Arc`, so the graphs
/// cannot change after a memo was filled.
pub(crate) struct CachedGraphs {
    pub(in crate::first_native_runtime) graphs: FirstNativeComponentGraphs,
    /// Whether the prefill graph takes `input.logits_row` and produces the
    /// logits of that one row (`prefill_buckets::insert_logits_row_gather`).
    pub(crate) logits_row: bool,
    /// Whether the prefill graph is the chunk's (`chunk-long-prefills`): its
    /// plan serves every longer prompt, which runs in passes of it.
    pub(crate) serves_longer_prompts: bool,
    /// Whether the graphs carry recurrent state (`support-qwen38-flash-next`):
    /// their steps are neither captured nor replayed, and their prefills
    /// are never padded.
    pub(crate) recurrent: bool,
    /// A copy-based history needs the normal executor on every step, too.
    pub(crate) history_input: bool,
    pub(crate) prefill_memo: GraphExecutionMemo,
    pub(crate) decode_memo: GraphExecutionMemo,
    /// Digest of the graphs' content (`graph_content_fingerprint`), taken
    /// once when they were built. Part of every plan's cache key.
    pub(in crate::first_native_runtime) fingerprint: u64,
    /// The Prepared Execution Plans last prepared for these graphs under
    /// each pin set, with what they were prepared against, replaced as soon
    /// as its key or its bindings stop matching. A request whose key matches
    /// and whose bindings still validate starts from a copy instead of
    /// selecting a Kernel for every node again.
    pub(in crate::first_native_runtime) plans: PlanCache<FirstNativePreparedPlans>,
    /// The activation peaks of the prefill graph against the plan with this
    /// fingerprint (`prefill_admission::activation_peaks`), walked once per
    /// plan. The fingerprint covers the plan's bindings, so a rebind misses;
    /// the layer placement is the model's, set before any graph is cached.
    prefill_peaks: std::sync::Mutex<Option<(String, Arc<PrefillActivationPeaks>)>>,
    /// How many times `prepared_plans` had to prepare (tests).
    pub(in crate::first_native_runtime) preparations: std::sync::atomic::AtomicU64,
    /// How many cached plan generations were dropped as stale (tests).
    pub(in crate::first_native_runtime) invalidations: std::sync::atomic::AtomicU64,
}

/// One `build-extend-graph` row count and its single Decode plan. This is
/// deliberately not a `CachedGraphs` pair: an extend graph is not a prefill,
/// and its plan must be prepared for `sequence_length` rows, not for the
/// ordinary decode plan's hard-coded one row. The graph built on a cache miss
/// uses that pass's position; later positions execute the same in-place graph
/// with their own absolute-position override, exactly like ordinary decode.
pub(crate) struct CachedExtendGraph {
    pub(in crate::first_native_runtime) graph: ExecutionGraph,
    pub(in crate::first_native_runtime) memo: GraphExecutionMemo,
    pub(in crate::first_native_runtime) recurrent: bool,
    pub(in crate::first_native_runtime) fingerprint: u64,
    plans: PlanCache<PreparedExecutionPlan>,
    preparations: std::sync::atomic::AtomicU64,
    invalidations: std::sync::atomic::AtomicU64,
    /// This graph for as many sessions as it has rows, or why they cannot
    /// share it (`decode-sessions-in-one-pass`). Made at the first step that
    /// asks, and kept with the graph it comes from.
    shared: std::sync::OnceLock<Result<Arc<CachedExtendGraph>, String>>,
}

/// A stable digest of a graph's content: operators, attributes, edges with
/// their descriptors and cache metadata. Two graphs with the same digest
/// are prepared identically. Computed once per graph build, not per request.
pub(crate) fn graph_content_fingerprint(graphs: &FirstNativeComponentGraphs) -> u64 {
    use std::hash::Hasher;
    pub(super) struct Digest(std::collections::hash_map::DefaultHasher);
    impl std::fmt::Write for Digest {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0.write(text.as_bytes());
            Ok(())
        }
    }
    let mut digest = Digest(std::collections::hash_map::DefaultHasher::new());
    std::fmt::Write::write_fmt(
        &mut digest,
        format_args!("{:?}|{:?}", graphs.prefill, graphs.decode),
    )
    .expect("hashing never fails");
    digest.0.finish()
}

/// The single-graph counterpart of [`graph_content_fingerprint`].
fn extend_graph_content_fingerprint(graph: &ExecutionGraph) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    format!("{graph:?}").hash(&mut digest);
    digest.finish()
}

/// Whether every node binding of `plans` still names the Prepared Kernel
/// the registry has active for it, at the same generation and Device, and
/// whose Kernel is not revoked (trust). A binding without a Prepared Kernel
/// has nothing else to check.
pub(crate) fn plan_bindings_current(
    registry: &KernelRegistry,
    plans: &FirstNativePreparedPlans,
) -> bool {
    [&plans.prefill, &plans.decode]
        .into_iter()
        .all(|plan| prepared_plan_bindings_current(registry, plan))
}

/// The single-plan form used by both ordinary pairs and extend graphs.
pub(crate) fn prepared_plan_bindings_current(
    registry: &KernelRegistry,
    plan: &PreparedExecutionPlan,
) -> bool {
    plan.node_bindings.iter().all(|binding| {
        if registry.is_kernel_revoked(&binding.kernel) {
            return false;
        }
        match (
            &binding.prepared_kernel,
            &binding.prepared_kernel_generation,
        ) {
            (None, None) => true,
            (Some(id), Some(generation)) => registry
                .active_prepared_kernel(&binding.kernel)
                .is_some_and(|active| {
                    &active.id == id
                        && &active.generation == generation
                        && active.provider == binding.provider
                        && binding
                            .device
                            .as_ref()
                            .is_none_or(|device| *device == active.device)
                }),
            _ => false,
        }
    })
}

/// Everything a first-native plan preparation depends on besides its
/// graphs: the Model Instance and its revision, the Provider and the
/// Kernel Registry's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FirstNativePlanCacheKey {
    pub(in crate::first_native_runtime) instance: ModelInstanceId,
    pub(in crate::first_native_runtime) mutation_version: u64,
    pub(in crate::first_native_runtime) provider: ProviderBinding,
    /// The Devices of `provider` and their availability when the plans were
    /// prepared (`provider_device_states`): a plan bound to a Device is not
    /// reused once that Device's state changed. Every Device of the Provider
    /// is keyed, not only the ones a plan uses: a change of an unused Device
    /// prepares the plans again (they are then accepted), which keeps the key
    /// simple and conservative.
    pub(in crate::first_native_runtime) devices: Vec<(DeviceId, DeviceAvailability)>,
    pub(in crate::first_native_runtime) registry_revision: u64,
    /// The pins the plans' Kernels were selected under.
    pub(in crate::first_native_runtime) pin_set: KernelPinSetId,
    /// `CachedGraphs::fingerprint`: the graphs the plans were prepared for.
    pub(in crate::first_native_runtime) graph_fingerprint: u64,
    /// The prompt length the plans were prepared for.
    pub(in crate::first_native_runtime) prompt_token_count: u64,
}

/// How many pin sets one cached graph keeps plans for: the pins in force and
/// those requests still running hold.
const PLAN_CACHE_PIN_SETS: usize = 4;

/// One entry per pin set, so that requests holding different sets do not
/// replace each other's plans.
pub(in crate::first_native_runtime) type PlanCache<T> =
    std::sync::Mutex<Vec<(FirstNativePlanCacheKey, T)>>;

/// A copy of the plans cached for `key`, if `current` still accepts them. An
/// entry of its pin set that no longer serves is dropped and counted.
fn cached_plans<T: Clone>(
    cache: &PlanCache<T>,
    key: &FirstNativePlanCacheKey,
    current: impl FnOnce(&T) -> bool,
    invalidations: &std::sync::atomic::AtomicU64,
) -> Option<T> {
    let mut entries = cache.lock().unwrap();
    let index = entries
        .iter()
        .position(|(cached, _)| cached.pin_set == key.pin_set)?;
    let (cached, plans) = &entries[index];
    if cached == key && current(plans) {
        return Some(plans.clone());
    }
    entries.remove(index);
    invalidations.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    None
}

fn cache_plans<T>(cache: &PlanCache<T>, key: FirstNativePlanCacheKey, plans: T) {
    let mut entries = cache.lock().unwrap();
    entries.retain(|(cached, _)| cached.pin_set != key.pin_set);
    if entries.len() == PLAN_CACHE_PIN_SETS {
        entries.remove(0);
    }
    entries.push((key, plans));
}

/// The Devices `provider` exposes and their availability now, in Device ID
/// order.
pub(crate) fn provider_device_states(
    runtime: &Runtime,
    provider: &ProviderBinding,
) -> Vec<(DeviceId, DeviceAvailability)> {
    let mut states: Vec<_> = runtime
        .devices()
        .filter(|device| device.metadata().provider == provider.as_str())
        .map(|device| (device.id().clone(), device.availability()))
        .collect();
    states.sort();
    states
}

/// Whether the runtime's memory admits the workspace `plan` declares on
/// `provider`, now (`MemoryManager::admit`, no queueing). A plan declaring
/// no workspace is admitted unless the runtime's memory is saturated.
pub(crate) fn plan_workspace_admitted(
    runtime: &Runtime,
    provider: &ProviderBinding,
    plan: &PreparedExecutionPlan,
) -> bool {
    let bytes = plan
        .memory_requirements
        .workspace_upper_bound_bytes
        .unwrap_or(0);
    let allocation = MemoryAllocationRequest::new(
        MemoryAllocationClass::TemporaryWorkspace,
        bytes,
        MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
        MemoryAllocationOwner::Provider(provider.clone()),
    );
    matches!(
        runtime.memory().admit(MemoryAdmissionRequest {
            allocation,
            pressure: runtime.memory().pressure_snapshot(),
            queue_allowed: false,
        }),
        MemoryAdmissionDecision::Admit { .. }
    )
}

/// Whether every plan of `plans` still passes its guards against the live
/// state of the runtime (`live_first_native_plan_context`): readiness of the
/// Devices each plan is bound to, and memory feasibility, and whether the
/// memory admits each plan's declared workspace (`plan_workspace_admitted`).
/// Checked on a copy, so the cached plans record nothing.
fn plans_pass_live_guards(
    runtime: &Runtime,
    provider: &ProviderBinding,
    plans: &FirstNativePreparedPlans,
    prompt_token_count: u64,
) -> bool {
    prepared_plan_passes_live_guards(
        runtime,
        provider,
        &plans.prefill,
        PreparedExecutionPhase::Prefill,
        prompt_token_count,
    ) && prepared_plan_passes_live_guards(
        runtime,
        provider,
        &plans.decode,
        PreparedExecutionPhase::Decode,
        1,
    )
}

/// Live guard check for one plan, on a copy so the cached plan records
/// nothing. Extend graphs use their real multi-row Decode length here.
fn prepared_plan_passes_live_guards(
    runtime: &Runtime,
    provider: &ProviderBinding,
    plan: &PreparedExecutionPlan,
    phase: PreparedExecutionPhase,
    token_count: u64,
) -> bool {
    let devices = plan_device_ids(plan);
    let mut candidate = plan.clone();
    candidate
        .execute_ready_path(&live_first_native_plan_context(
            runtime,
            provider,
            &devices,
            phase,
            token_count,
        ))
        .is_ok()
        && plan_workspace_admitted(runtime, provider, plan)
}

impl CachedGraphs {
    pub(crate) fn new(graphs: FirstNativeComponentGraphs) -> Self {
        let recurrent = super::super::recurrent_state::has_recurrent_state(&graphs.prefill)
            || super::super::recurrent_state::has_recurrent_state(&graphs.decode);
        let history_input = super::super::kv_history_inputs::has_history_inputs(&graphs.prefill)
            || super::super::kv_history_inputs::has_history_inputs(&graphs.decode);
        let fingerprint = graph_content_fingerprint(&graphs);
        Self {
            graphs,
            logits_row: false,
            serves_longer_prompts: false,
            recurrent,
            history_input,
            prefill_memo: GraphExecutionMemo::default(),
            decode_memo: GraphExecutionMemo::default(),
            fingerprint,
            plans: PlanCache::default(),
            prefill_peaks: std::sync::Mutex::new(None),
            preparations: std::sync::atomic::AtomicU64::new(0),
            invalidations: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The activation peaks per Device of the prefill graph under `plan` and
    /// `placement`, for the early prefill refusal. Only called with the policy
    /// on.
    pub(crate) fn prefill_activation_peaks(
        &self,
        plan: &PreparedExecutionPlan,
        placement: Option<&crate::layer_placement::LayerPlacement>,
    ) -> Arc<PrefillActivationPeaks> {
        let key = plan.fingerprint.as_str();
        let mut cached = self.prefill_peaks.lock().unwrap();
        if let Some((fingerprint, peaks)) = cached.as_ref()
            && fingerprint == key
        {
            return Arc::clone(peaks);
        }
        let peaks = Arc::new(crate::prefill_admission::activation_peaks(
            &self.graphs.prefill,
            plan,
            placement,
        ));
        *cached = Some((key.to_string(), Arc::clone(&peaks)));
        peaks
    }

    /// Prepared plans for these graphs: a copy of the cached ones when
    /// they were prepared against exactly `runtime`'s current instance
    /// revision, `provider`, registry revision and pins, freshly prepared
    /// (and cached) otherwise. A plan is never shared: every request mutates
    /// its own copy.
    pub(crate) fn prepared_plans(
        &self,
        runtime: &Runtime,
        instance: &ModelInstanceId,
        prompt_token_count: u64,
        provider: &ProviderBinding,
    ) -> Result<FirstNativePreparedPlans, E2eConformanceError> {
        self.prepared_plans_under(
            runtime,
            instance,
            prompt_token_count,
            provider,
            runtime.kernel_registry().pins(),
        )
    }

    /// [`Self::prepared_plans`] for a request holding `pins`.
    pub(crate) fn prepared_plans_under(
        &self,
        runtime: &Runtime,
        instance: &ModelInstanceId,
        prompt_token_count: u64,
        provider: &ProviderBinding,
        pins: &KernelPinSet,
    ) -> Result<FirstNativePreparedPlans, E2eConformanceError> {
        let status = require_ready_first_native_instance(runtime, instance)?;
        let key = FirstNativePlanCacheKey {
            instance: instance.clone(),
            mutation_version: status.status().mutation_version,
            provider: provider.clone(),
            devices: provider_device_states(runtime, provider),
            registry_revision: runtime.kernel_registry().revision(),
            pin_set: pins.id(),
            graph_fingerprint: self.fingerprint,
            prompt_token_count,
        };
        // Validated on every reuse: the key must match, each cached binding
        // must still name the active Prepared Kernel at its generation and
        // Device, and the plans' guards must still pass against the live
        // Provider, Device and memory state. A generation that fails a check
        // is dropped before anything is submitted, and the plans are prepared
        // again below, where a state that is still not ready or feasible
        // fails the request instead of being cached.
        let current = |plans: &FirstNativePreparedPlans| {
            plan_bindings_current(runtime.kernel_registry(), plans)
                && plans_pass_live_guards(runtime, provider, plans, prompt_token_count)
        };
        if let Some(plans) = cached_plans(&self.plans, &key, current, &self.invalidations) {
            return Ok(plans);
        }
        let plans = prepare_first_native_execution_plans_serving(
            runtime,
            instance,
            FirstNativeComponentGraphs::clone(&self.graphs),
            prompt_token_count,
            if self.serves_longer_prompts {
                u64::MAX
            } else {
                prompt_token_count
            },
            provider,
            pins,
        )?;
        self.preparations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cache_plans(&self.plans, key, plans.clone());
        Ok(plans)
    }

    /// Selects `plan`'s Kernels again, under the pins it holds, if a
    /// revocation came after it was prepared: a request already running
    /// follows it at its next step.
    pub(crate) fn follow_revocations(
        &self,
        runtime: &Runtime,
        instance: &ModelInstanceId,
        prompt_token_count: u64,
        plan: &mut PreparedExecutionPlan,
    ) -> Result<(), InferenceApiError> {
        if plan.revocation_epoch == runtime.kernel_registry().revocation_epoch() {
            return Ok(());
        }
        let failed = |reason: String| InferenceApiError::GraphPlanningFailed { reason };
        let provider = plan
            .scope
            .provider
            .clone()
            .ok_or_else(|| failed("the prepared plan names no Provider".into()))?;
        let plans = self
            .prepared_plans_under(
                runtime,
                instance,
                prompt_token_count,
                &provider,
                &plan.pin_set,
            )
            .map_err(crate::first_native_runtime::prepared_plans::plan_preparation_error)?;
        *plan = if plan.scope.phase == PreparedExecutionPhase::Prefill {
            plans.prefill
        } else {
            plans.decode
        };
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn preparations(&self) -> u64 {
        self.preparations.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn invalidations(&self) -> u64 {
        self.invalidations
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl CachedExtendGraph {
    pub(crate) fn new(graph: ExecutionGraph) -> Self {
        let recurrent = super::super::recurrent_state::has_recurrent_state(&graph);
        let fingerprint = extend_graph_content_fingerprint(&graph);
        Self {
            graph,
            memo: GraphExecutionMemo::default(),
            recurrent,
            fingerprint,
            plans: PlanCache::default(),
            preparations: std::sync::atomic::AtomicU64::new(0),
            invalidations: std::sync::atomic::AtomicU64::new(0),
            shared: std::sync::OnceLock::new(),
        }
    }

    /// This graph for one step of as many sessions as it has rows.
    pub(in crate::first_native_runtime) fn shared(
        &self,
        make: impl FnOnce(&ExecutionGraph) -> Result<ExecutionGraph, String>,
    ) -> Result<Arc<CachedExtendGraph>, String> {
        self.shared
            .get_or_init(|| make(&self.graph).map(|graph| Arc::new(Self::new(graph))))
            .clone()
    }

    /// A copy of the cached multi-row Decode plan when every live binding
    /// and guard still matches; otherwise a freshly prepared plan. Every call
    /// revalidates the binding and live guards; callers need no unbounded
    /// per-position plan map of their own.
    pub(crate) fn prepared_plan(
        &self,
        runtime: &Runtime,
        instance: &ModelInstanceId,
        sequence_length: u64,
        provider: &ProviderBinding,
        pins: &KernelPinSet,
    ) -> Result<PreparedExecutionPlan, E2eConformanceError> {
        let status = require_ready_first_native_instance(runtime, instance)?;
        let mutation_version = status.status().mutation_version;
        let key = FirstNativePlanCacheKey {
            instance: instance.clone(),
            mutation_version,
            provider: provider.clone(),
            devices: provider_device_states(runtime, provider),
            registry_revision: runtime.kernel_registry().revision(),
            pin_set: pins.id(),
            graph_fingerprint: self.fingerprint,
            prompt_token_count: sequence_length,
        };
        let current = |plan: &PreparedExecutionPlan| {
            prepared_plan_bindings_current(runtime.kernel_registry(), plan)
                && prepared_plan_passes_live_guards(
                    runtime,
                    provider,
                    plan,
                    PreparedExecutionPhase::Decode,
                    sequence_length,
                )
        };
        if let Some(plan) = cached_plans(&self.plans, &key, current, &self.invalidations) {
            return Ok(plan);
        }
        let plan = prepare_first_native_plan_serving(
            runtime,
            &self.graph,
            instance,
            mutation_version,
            sequence_length,
            sequence_length,
            PreparedExecutionPlanGeneration::new(1),
            provider,
            pins,
        )?;
        self.preparations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cache_plans(&self.plans, key, plan.clone());
        Ok(plan)
    }

    #[cfg(test)]
    pub(crate) fn preparations(&self) -> u64 {
        self.preparations.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn invalidations(&self) -> u64 {
        self.invalidations
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn cached_plans(&self) -> Vec<PreparedExecutionPlan> {
        let entries = self.plans.lock().unwrap();
        entries.iter().map(|(_, plan)| plan.clone()).collect()
    }
}

impl std::ops::Deref for CachedGraphs {
    type Target = FirstNativeComponentGraphs;

    fn deref(&self) -> &FirstNativeComponentGraphs {
        &self.graphs
    }
}

/// Whether `provider` has an active, prepared Kernel for `operator`.
pub(in crate::first_native_runtime) fn provider_advertises_operator(
    runtime: &Runtime,
    provider: &ProviderBinding,
    operator: &str,
) -> bool {
    let registry = runtime.kernel_registry();
    registry.selectable_entries().any(|entry| {
        &entry.advertisement.id.provider == provider
            && entry.advertisement.implemented_operator.name() == operator
            && registry
                .active_prepared_kernel(&entry.advertisement.id)
                .is_some()
    })
}

impl ComponentGraphCache {
    fn get_entry(&self, key: &ComponentGraphCacheKey) -> Option<CachedComponentGraph> {
        let mut entries = self.entries.lock().unwrap();
        let index = entries.iter().position(|(candidate, _)| candidate == key)?;
        let entry = entries.remove(index)?;
        let graphs = entry.1.clone();
        entries.push_back(entry);
        Some(graphs)
    }

    fn insert_entry(&self, key: ComponentGraphCacheKey, graphs: CachedComponentGraph) {
        let mut entries = self.entries.lock().unwrap();
        entries.retain(|(candidate, _)| *candidate != key);
        let shared = self.is_shared(&key);
        let capacity = if shared {
            SHARED_GRAPH_CACHE_CAPACITY
        } else {
            COMPONENT_GRAPH_CACHE_CAPACITY
        };
        let alike = |entries: &VecDeque<CachedComponentGraphs>| {
            let mut alike = (0..entries.len()).filter(|i| self.is_shared(&entries[*i].0) == shared);
            (alike.next(), 1 + alike.count())
        };
        while let (Some(oldest), count) = alike(&entries)
            && count >= capacity
        {
            entries.remove(oldest);
        }
        entries.push_back((key, graphs));
    }

    /// Whether requests of different lengths run the graphs of `key`.
    fn is_shared(&self, key: &ComponentGraphCacheKey) -> bool {
        let ComponentGraphCacheKey::Prompt(length) = *key else {
            return true;
        };
        let served = self.served_chunk();
        self.prefill_buckets.lock().unwrap().contains(&length)
            || length == self.prefill_chunk()
            || length == served
            || length < served && length.is_multiple_of(SERVED_LENGTH_STEP)
    }

    /// Forgets the plans cached under any other set of pins than `in_force`.
    pub(crate) fn retain_plans(&self, in_force: KernelPinSetId) {
        fn keep<T>(cache: &PlanCache<T>, in_force: KernelPinSetId) {
            let mut entries = cache.lock().unwrap();
            entries.retain(|(key, _)| key.pin_set == in_force);
        }
        for (_, graphs) in self.entries.lock().unwrap().iter() {
            match graphs {
                CachedComponentGraph::Pair(graphs) => keep(&graphs.plans, in_force),
                CachedComponentGraph::Extend(graphs) => {
                    keep(&graphs.plans, in_force);
                    if let Some(Ok(shared)) = graphs.shared.get() {
                        keep(&shared.plans, in_force);
                    }
                }
            }
        }
    }

    pub(crate) fn get(&self, prompt_token_count: u64) -> Option<Arc<CachedGraphs>> {
        match self.get_entry(&ComponentGraphCacheKey::Prompt(prompt_token_count))? {
            CachedComponentGraph::Pair(graphs) => Some(graphs),
            CachedComponentGraph::Extend(_) => None,
        }
    }

    /// The extend graph for this row count, reused at every absolute position.
    pub(crate) fn get_extend(&self, sequence_length: u64) -> Option<Arc<CachedExtendGraph>> {
        match self.get_entry(&ComponentGraphCacheKey::Extend(sequence_length))? {
            CachedComponentGraph::Extend(graphs) => Some(graphs),
            CachedComponentGraph::Pair(_) => None,
        }
    }

    /// Whether the Component takes its KV history as graph inputs, known from
    /// the first graph it built.
    pub(crate) fn takes_history_inputs(&self) -> bool {
        self.history_inputs
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn insert(&self, prompt_token_count: u64, graphs: Arc<CachedGraphs>) {
        if graphs.history_input {
            self.history_inputs
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.insert_entry(
            ComponentGraphCacheKey::Prompt(prompt_token_count),
            CachedComponentGraph::Pair(graphs),
        );
    }

    pub(crate) fn insert_extend(&self, sequence_length: u64, graphs: Arc<CachedExtendGraph>) {
        self.insert_entry(
            ComponentGraphCacheKey::Extend(sequence_length),
            CachedComponentGraph::Extend(graphs),
        );
    }

    /// Fuses graphs for `provider` from now on, or stops fusing with
    /// `None`. Forgets every cached graph so plans and steps never mix
    /// fused and unfused graphs.
    pub(crate) fn set_fusion_provider(&self, provider: Option<ProviderBinding>) {
        *self.fusion.lock().unwrap() = provider;
        self.entries.lock().unwrap().clear();
    }

    /// Sets the fusion Provider under `tuning`'s targeted disables
    /// (`select-kernels-from-measured-context` task 4.1, C09): `provider` on
    /// the optimized path, `None` — every graph stays exactly as its
    /// Component built it, the Reference path — when the policy disables
    /// `fusion`, retaining the operator's reason in
    /// [`Self::fusion_disabled_reason`]. The policy's entries are validated
    /// at load ([`crate::tuning_policy::validate_disabled_optimizations`]);
    /// this method only reads them. Under the default policy, which disables
    /// nothing, this is [`Self::set_fusion_provider`] exactly.
    pub(crate) fn set_fusion_provider_under_policy(
        &self,
        tuning: &crate::tuning_policy::TuningPolicy,
        provider: Option<ProviderBinding>,
    ) {
        let (path, reason) = crate::tuning_policy::select_path_under(
            crate::tuning_policy::Optimization::Fusion,
            &tuning.disabled_optimizations,
        );
        *self.fusion_disabled_reason.lock().unwrap() = reason.map(str::to_owned);
        self.set_fusion_provider(match path {
            crate::tuning_policy::OptimizationPath::Optimized => provider,
            crate::tuning_policy::OptimizationPath::Reference => None,
        });
    }

    pub(crate) fn tensor_parallel(&self) -> bool {
        self.tensor_parallel
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Records whether the Provider splits the model by tensor parallelism.
    /// Forgets every cached graph, like [`Self::set_fusion_provider`].
    pub(crate) fn set_tensor_parallel(&self, enabled: bool) {
        self.tensor_parallel
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
        self.entries.lock().unwrap().clear();
    }

    pub(crate) fn layer_placement(&self) -> Option<Arc<crate::layer_placement::LayerPlacement>> {
        self.layer_placement.lock().unwrap().clone()
    }

    /// Records where the model's layers are. Forgets every cached graph, with
    /// the activation peaks computed for another placement.
    pub(crate) fn set_layer_placement(
        &self,
        placement: Option<crate::layer_placement::LayerPlacement>,
    ) {
        *self.layer_placement.lock().unwrap() = placement.map(Arc::new);
        self.entries.lock().unwrap().clear();
    }

    pub(crate) fn set_history_prefill_contract(&self, enabled: bool) {
        self.history_prefill_contract
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
        self.entries.lock().unwrap().clear();
    }

    pub(crate) fn set_extend_graph_export(&self, present: bool) {
        self.extend_graph_export
            .store(present, std::sync::atomic::Ordering::Relaxed);
        self.entries.lock().unwrap().clear();
    }

    pub(crate) fn supports_extend_graph(&self) -> bool {
        self.extend_graph_export
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn supports_history_prefill(&self) -> bool {
        self.history_prefill_contract
            .load(std::sync::atomic::Ordering::Relaxed)
            && !self.tensor_parallel()
    }

    pub(crate) fn history_prefill_enabled(&self) -> bool {
        self.supports_history_prefill() && self.prefill_chunk() > 0
    }

    /// The prefill graph length for a prompt of `prompt_tokens` tokens:
    /// its bucket when bucketing applies, the prompt's own length
    /// otherwise. A bucket length is never the exact length of an
    /// unbucketed prompt (those are longer than every bucket), so graphs
    /// stay keyed by this length alone. While sessions are served, no prompt
    /// has a graph of its own length: it takes that of its longest pass.
    pub(crate) fn prefill_graph_length(&self, prompt_tokens: u64) -> u64 {
        if self.tensor_parallel() || self.history_prefill_enabled() {
            return prompt_tokens;
        }
        let served = self.served_chunk();
        if served > 0 && prompt_tokens > served && self.served_splits() {
            return served;
        }
        // A prompt longer than the chunk runs in passes of the chunk's
        // graph (`chunk-long-prefills`).
        let chunk = self.prefill_chunk();
        if chunk > 0 && prompt_tokens > chunk {
            return chunk;
        }
        let buckets = self.prefill_buckets.lock().unwrap();
        let bucket =
            crate::first_native_runtime::prefill_buckets::prefill_bucket(&buckets, prompt_tokens);
        bucket.unwrap_or(if prompt_tokens <= served && !buckets.is_empty() {
            shared_length(prompt_tokens, served)
        } else {
            prompt_tokens
        })
    }

    /// The rows of the graph that runs a pass of `rows` prompt rows, of a
    /// prompt whose passes have at most `longest`: the shortest length that
    /// requests share and that holds them. Without buckets no prompt is
    /// padded to a shared length, and every pass has `longest` rows.
    pub(crate) fn pass_length(&self, rows: u64, longest: u64) -> u64 {
        let buckets = self.prefill_buckets.lock().unwrap();
        if buckets.is_empty() {
            return longest;
        }
        crate::first_native_runtime::prefill_buckets::prefill_bucket(&buckets, rows).map_or_else(
            || shared_length(rows, longest),
            |bucket| bucket.min(longest),
        )
    }

    /// The longest pass of the prompts being served, or `0`.
    fn served_chunk(&self) -> u64 {
        self.served_chunk.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn served_splits(&self) -> bool {
        self.served_splits
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// From now on prompts are served in passes of at most `longest` rows; `0`
    /// when the last session is over. Graphs keep: they depend on their own
    /// length alone.
    pub(crate) fn set_served_chunk(&self, longest: u64) {
        self.served_chunk
            .store(longest, std::sync::atomic::Ordering::Relaxed);
        self.set_served_splits(false);
    }

    /// Whether the prompts longer than a served pass run in several.
    pub(crate) fn set_served_splits(&self, splits: bool) {
        self.served_splits
            .store(splits, std::sync::atomic::Ordering::Relaxed);
    }

    /// Runs every later prompt in one pass.
    pub(crate) fn stop_chunking(&self) {
        self.set_prefill_chunk(0);
        self.set_served_splits(false);
    }

    /// Runs every later prompt in one pass of its exact length.
    pub(crate) fn stop_padding(&self) {
        self.set_prefill_buckets(Vec::new());
        self.stop_chunking();
    }

    /// Whether a prefill graph of `graph_length` rows is a bucket's or the
    /// chunk's: one whose last rows may be padding.
    pub(crate) fn is_prefill_bucket(&self, graph_length: u64) -> bool {
        !self.tensor_parallel()
            && !self.history_prefill_enabled()
            && (self.prefill_buckets.lock().unwrap().contains(&graph_length)
                || self.prefill_chunk() == graph_length)
    }

    /// Whether `graph_length` is one of the prompt buckets
    /// (`replay-bucketed-prefill`), the chunk's length aside: only a
    /// bucket's prefills are pooled and recorded.
    pub(crate) fn is_bucket_length(&self, graph_length: u64) -> bool {
        !self.tensor_parallel()
            && !self.history_prefill_enabled()
            && self.prefill_buckets.lock().unwrap().contains(&graph_length)
    }

    /// The chunk length of a chunked prefill (`chunk-long-prefills`), `0`
    /// when every prompt runs in one pass.
    pub(crate) fn prefill_chunk(&self) -> u64 {
        self.prefill_chunk
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sets the chunk length of later prefills; `0` turns chunking off.
    /// Forgets every cached graph, like [`Self::set_prefill_buckets`].
    pub(crate) fn set_prefill_chunk(&self, chunk: u64) {
        self.prefill_chunk
            .store(chunk, std::sync::atomic::Ordering::Relaxed);
        self.entries.lock().unwrap().clear();
    }

    /// Sets the prompt buckets; empty turns bucketing off. Forgets every
    /// cached graph, like [`Self::set_fusion_provider`].
    pub(crate) fn set_prefill_buckets(&self, buckets: Vec<u64>) {
        *self.prefill_buckets.lock().unwrap() = buckets;
        self.entries.lock().unwrap().clear();
    }

    /// Freshly built graphs of `graph_length` prefill rows, ready to cache:
    /// fused ([`Self::optimize`]) and with the logits row gather, outside
    /// tensor parallelism. Every prefill samples one row (a bucket's, a
    /// chunked prefill's passes, a prompt run in one pass at its own
    /// length), so the LM head runs on that row only: a long prompt's
    /// prefill never holds every row's logits. A graph whose LM head cannot
    /// take the gather keeps every row's logits; the engine then reads row
    /// `n - 1`.
    pub(crate) fn prepare(
        &self,
        runtime: &Runtime,
        graphs: FirstNativeComponentGraphs,
        graph_length: u64,
    ) -> CachedGraphs {
        self.prepare_with_gather(runtime, graphs, graph_length, true)
    }

    /// Optimizes one extend graph without adding a prefill logits gather.
    /// Every logits row is needed to accept or reject its corresponding draft.
    pub(crate) fn prepare_extend(
        &self,
        runtime: &Runtime,
        graph: ExecutionGraph,
    ) -> CachedExtendGraph {
        let graph = self.optimize_extend(runtime, graph);
        CachedExtendGraph::new(graph)
    }

    pub(super) fn prepare_with_gather(
        &self,
        runtime: &Runtime,
        graphs: FirstNativeComponentGraphs,
        graph_length: u64,
        gather_logits_row: bool,
    ) -> CachedGraphs {
        let mut graphs =
            crate::first_native_runtime::span("graph-fuse", || self.optimize(runtime, graphs));
        let gathered = (gather_logits_row && !self.tensor_parallel())
            .then(|| {
                crate::first_native_runtime::prefill_buckets::insert_logits_row_gather(
                    &graphs.prefill,
                )
            })
            .flatten();
        let logits_row = gathered.is_some();
        if let Some(prefill) = gathered {
            graphs.prefill = prefill;
            graphs.prefill_node_count += 1;
        }
        let mut cached =
            crate::first_native_runtime::span("graph-digest", || CachedGraphs::new(graphs));
        cached.logits_row = logits_row;
        cached.serves_longer_prompts = !self.tensor_parallel()
            && !self.history_prefill_enabled()
            && self.prefill_chunk() == graph_length;
        cached
    }

    /// Applies every fusion the fusion Provider currently advertises to
    /// freshly built graphs; graphs are returned unchanged otherwise.
    pub(crate) fn optimize(
        &self,
        runtime: &Runtime,
        mut graphs: FirstNativeComponentGraphs,
    ) -> FirstNativeComponentGraphs {
        if let Some(provider) = self.fusion.lock().unwrap().clone() {
            graphs = self.fuse(runtime, &provider, graphs);
        }
        if self.graph_passes_enabled() {
            let (prefill, removed) = self.run_graph_passes(&graphs.prefill);
            graphs.prefill = prefill;
            graphs.prefill_node_count -= removed;
            let (decode, removed) = self.run_graph_passes(&graphs.decode);
            graphs.decode = decode;
            graphs.decode_node_count -= removed;
        }
        graphs
    }

    /// Single-graph counterpart of [`Self::optimize`], with the same fusion
    /// gate and validated graph passes.
    fn optimize_extend(&self, runtime: &Runtime, mut graph: ExecutionGraph) -> ExecutionGraph {
        if let Some(provider) = self.fusion.lock().unwrap().clone() {
            graph = self.fuse_graph(runtime, &provider, graph).0;
        }
        if self.graph_passes_enabled() {
            graph = self.run_graph_passes(&graph).0;
        }
        graph
    }

    /// Whether the validated graph passes run on built graphs.
    pub(crate) fn graph_passes_enabled(&self) -> bool {
        self.graph_passes.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::var("MAGNETAR_GRAPH_PASSES").as_deref() == Ok("1")
    }

    /// Turns the validated graph passes on or off for graphs built from now
    /// on. Forgets every cached graph, like [`Self::set_fusion_provider`].
    #[cfg(test)]
    pub(crate) fn set_graph_passes(&self, enabled: bool) {
        self.graph_passes
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
        self.entries.lock().unwrap().clear();
    }

    /// What the graph gate did with the rewrites of the graphs built so far.
    pub(crate) fn rewrite_stats(&self) -> GraphRewriteStats {
        *self.rewrite_stats.lock().unwrap()
    }

    /// The reason the tuning policy disabled graph fusion, when it did.
    #[cfg(test)]
    pub(crate) fn fusion_disabled_reason(&self) -> Option<String> {
        self.fusion_disabled_reason.lock().unwrap().clone()
    }

    /// Runs constant folding and dead computation removal on `graph`
    /// (`graph_passes::optimize_graph`), rooted at [`runtime_roots`]. A
    /// rejected result keeps `graph` whole: nothing partial is published.
    /// Returns the graph and how many nodes it removed or folded.
    pub(crate) fn run_graph_passes(&self, graph: &ExecutionGraph) -> (ExecutionGraph, usize) {
        let roots = runtime_roots(graph);
        let no_evaluator = |_: &ExecutionNode, _: &[&crate::graph_passes::ConstantValue]| None;
        let evaluate: &crate::graph_passes::ConstantEvaluator<'_> = &no_evaluator;
        match crate::graph_passes::optimize_graph(
            graph,
            &std::collections::BTreeMap::new(),
            &roots,
            evaluate,
            shared_initial_operator_catalog(),
        ) {
            Ok(optimized) => {
                let changed = optimized.folded_nodes + optimized.removed_nodes;
                if changed > 0 {
                    count_rewrite(&self.rewrite_stats, None);
                }
                (optimized.graph, changed)
            }
            Err(refusal) => {
                count_rewrite(&self.rewrite_stats, Some(&refusal));
                (graph.clone(), 0)
            }
        }
    }

    /// Applies the fusions `provider` advertises to `graphs`.
    fn fuse(
        &self,
        runtime: &Runtime,
        provider: &ProviderBinding,
        graphs: FirstNativeComponentGraphs,
    ) -> FirstNativeComponentGraphs {
        let (prefill, prefill_fused) = self.fuse_graph(runtime, provider, graphs.prefill);
        let (decode, decode_fused) = self.fuse_graph(runtime, provider, graphs.decode);
        FirstNativeComponentGraphs {
            prefill,
            prefill_node_count: graphs.prefill_node_count - prefill_fused,
            decode,
            decode_node_count: graphs.decode_node_count - decode_fused,
        }
    }

    /// Applies the same ordered, gated fusions to one graph.
    fn fuse_graph(
        &self,
        runtime: &Runtime,
        provider: &ProviderBinding,
        mut graph: ExecutionGraph,
    ) -> (ExecutionGraph, usize) {
        let is_weight = |edge: &TensorEdgeId| weight_tensor_name_from_edge(edge.as_str()).is_some();
        let tensor_parallel = self
            .tensor_parallel
            .load(std::sync::atomic::Ordering::Relaxed);
        type Pass<'a> = Box<dyn Fn(&ExecutionGraph) -> (ExecutionGraph, usize) + 'a>;
        let passes: [(&str, Pass<'_>); 4] = [
            (
                crate::graph_fusion::MATMUL_BIAS_OPERATOR,
                Box::new(move |graph| {
                    if tensor_parallel {
                        crate::graph_fusion::fuse_matmul_bias_tensor_parallel(graph, is_weight)
                    } else {
                        crate::graph_fusion::fuse_matmul_bias(graph, is_weight)
                    }
                }),
            ),
            (
                crate::graph_fusion::MATMUL_RESIDUAL_OPERATOR,
                Box::new(move |graph| {
                    if tensor_parallel {
                        crate::graph_fusion::fuse_matmul_residual_tensor_parallel(graph)
                    } else {
                        crate::graph_fusion::fuse_matmul_residual(graph)
                    }
                }),
            ),
            (
                crate::graph_fusion::SILU_MUL_OPERATOR,
                Box::new(crate::graph_fusion::fuse_silu_mul),
            ),
            // After `silu-mul`, whose nodes it folds with both matmuls.
            (
                crate::graph_fusion::GATED_MATMUL_OPERATOR,
                Box::new(crate::graph_fusion::fuse_gated_matmul),
            ),
        ];
        // Each rewrite is published only if the graph gate accepts it
        // (`graph_passes::publish_rewrite`: valid, KV writes and aliasing
        // unchanged, outputs kept). A rejected rewrite leaves the graph and
        // its node count as they were.
        let catalog = shared_initial_operator_catalog();
        let gated = |graph: &ExecutionGraph, pass: &Pass<'_>| {
            let (candidate, fused) = pass(graph);
            publish_or_keep(graph, candidate, fused, catalog, &self.rewrite_stats)
        };
        let mut total_fused = 0usize;
        for (operator, pass) in passes {
            if !provider_advertises_operator(runtime, provider, operator) {
                continue;
            }
            let (next, fused) = gated(&graph, &pass);
            graph = next;
            total_fused += fused;
        }
        (graph, total_fused)
    }

    /// How many times plans were prepared for the graphs cached now (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn plan_preparations(&self) -> u64 {
        let entries = self.entries.lock().unwrap();
        entries
            .iter()
            .map(|(_, graphs)| match graphs {
                CachedComponentGraph::Pair(graphs) => graphs.preparations(),
                CachedComponentGraph::Extend(graphs) => graphs.preparations(),
            })
            .sum()
    }

    /// How many prepared plans, or plan pairs, are cached (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn cached_plan_count(&self) -> usize {
        let entries = self.entries.lock().unwrap();
        entries
            .iter()
            .map(|(_, graphs)| match graphs {
                CachedComponentGraph::Pair(graphs) => graphs.plans.lock().unwrap().len(),
                CachedComponentGraph::Extend(graphs) => graphs.plans.lock().unwrap().len(),
            })
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn prompt_lengths(&self) -> Vec<u64> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(key, _)| match key {
                ComponentGraphCacheKey::Prompt(count) => Some(*count),
                ComponentGraphCacheKey::Extend(_) => None,
            })
            .collect()
    }
}
