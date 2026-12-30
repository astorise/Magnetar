//! The first-native model execution engine: Component graph cache, decode step replay and the `RuntimeModelExecutionEngine` implementation.

use super::*;

mod capabilities;
mod decode_step;
mod graph_cache;
mod kv_admission;
mod kv_commit;
mod kv_precision;
mod pooled_kv;
mod prefill;
mod rows;
mod shared_passes;
mod step_replay;

pub(super) use self::capabilities::*;
pub use self::graph_cache::GraphRewriteStats;
pub(crate) use self::graph_cache::*;
pub use self::kv_commit::*;
pub(super) use self::rows::*;
pub(super) use self::shared_passes::*;
pub use self::step_replay::*;

#[derive(Clone)]
pub(super) struct E2eRuntimeModelExecutionEngine {
    pub(super) fixture: E2eFixture,
    pub(super) kv_states: Arc<Mutex<BTreeMap<String, FirstNativeExecutionKvState>>>,
    pub(super) pending_kv_states: Arc<Mutex<BTreeMap<String, FirstNativeExecutionKvState>>>,
    /// The Model Instance whose serving identity scopes this model's KV
    /// states, when the caller opted in (`set_model_bound_prefix_cache`). Shared
    /// with the `ProductionLoadedModel` that owns this engine and with every
    /// clone of it, so the opt-in set there reaches the Runtime's engine. `None`
    /// (the default) leaves KV compatibility unscoped, as before.
    pub(super) model_bound_instance: Arc<Mutex<Option<ModelInstanceId>>>,
    /// See [`ProductionLoadedModel::component_digest`]'s doc comment --
    /// must stay in lockstep with the same instance's `prepare_generation`
    /// digest so a published plan's fingerprint matches what dispatch here
    /// actually builds. `None` (every construction site but
    /// `ProductionLoadedModel::load`) preserves the pre-existing
    /// hardcoded-singleton behavior exactly.
    pub(super) component_digest: Option<ComponentDigest>,
    /// Test-only deterministic-token override, read by
    /// `execute_generation_step`'s forced-shortcut branch. Always `None` at
    /// every production construction site in this file; only
    /// `first_native_runtime::tests` ever constructs an instance with
    /// `Some(..)` (`build_runtime_with_model_execution_engine_and_forced_token`).
    /// Deliberately not `#[cfg(test)]`-gated: a conditionally-compiled field
    /// can't be relocated into a sibling `tests.rs` (Rust has no partial /
    /// extension structs), so the only extraction available for a
    /// struct-embedded test-only field is dropping the `cfg` and keeping the
    /// field, and its value, identical in every build.
    pub(super) forced_token: Option<TokenId>,
    /// Graphs already built for this model, shared with the
    /// `ProductionLoadedModel` that prepared their plans. `None` builds the
    /// graphs again for every step.
    pub(super) graph_cache: Option<ComponentGraphCache>,
    /// Keep KV history with the copy-based append even where the Provider
    /// supports in-place history (`append-kv-history-in-place`): for tests
    /// of the copy-based path.
    pub(super) copy_based_kv: bool,
    /// Decode-step capture and replay (`capture-and-replay-cuda-graphs`).
    pub(super) step_replay: StepReplay,
    /// Pooled in-place KV stores of bucketed requests
    /// (`replay-bucketed-prefill`).
    pub(super) kv_pool: KvStorePool,
}

/// What a step of `request` ran, after `decode_step` generated tokens, for
/// the check made before its token is selected. `checked`: whether the Model
/// Instance was found ready and the graph valid for this very step.
pub(super) fn step_evidence(
    dispatch: &KernelDispatchResult,
    checked: [bool; 2],
    request: &GenerationRequest,
    decode_step: usize,
    model_input_token_count: usize,
    absolute_position: usize,
    cache: &KvCacheId,
) -> RuntimeGenerationExecutionEvidence {
    let [model_instance_ready, graph_validated] = checked;
    let mut evidence = RuntimeGenerationExecutionEvidence::from_dispatch_result(
        dispatch,
        model_instance_ready,
        graph_validated,
    )
    .with_context(format!("request={}", request.request_id))
    .with_context(format!("decode_step={decode_step}"))
    .with_context(format!("model_input_tokens={model_input_token_count}"))
    .with_context(format!("kv_cache={cache}"))
    .with_context(format!("absolute_position={absolute_position}"));
    if let GenerationModelReference::ModelInstance(instance) = &request.model {
        evidence = evidence.with_context(format!("model_instance={instance}"));
    }
    if let Some(session) = &request.session {
        evidence = evidence.with_context(format!("session={session}"));
    }
    evidence
}

impl E2eRuntimeModelExecutionEngine {
    #[allow(clippy::too_many_arguments)]
    fn execute_step_with_kv_state(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        execution_plan: Option<&mut PreparedExecutionPlan>,
        selecting: Option<&crate::SamplingRequest>,
        mut kv_state: FirstNativeExecutionKvState,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        let forced_token = self.forced_token;

        let vocab = self.fixture.config.architecture.vocabulary_size as usize;
        let selection_plan = selecting
            .filter(|_| forced_token.is_none())
            .and_then(|sampling| {
                crate::sampling::device_selection_plan_counted(
                    sampling,
                    vocab,
                    self.step_replay.device_selection_stats_handle(),
                )
            });
        let mut device_selection = None;
        let model_input_token_count = if generated_tokens.is_empty() {
            request.input_token_ids.len()
        } else {
            1
        };
        let absolute_position = if generated_tokens.is_empty() {
            request.input_token_ids.len()
        } else {
            generation_decode_absolute_position(
                request.input_token_ids.len(),
                generated_tokens.len(),
            )
            .ok_or_else(|| InferenceApiError::GenerationFailed {
                reason: "decode requires a newly admitted token position".into(),
            })?
        };
        // Both flags below (task 8.1) are only ever assigned immediately
        // after the check they attest to actually ran and passed for *this*
        // step -- never assumed from an earlier, one-time check (Model
        // Instance readiness is otherwise confirmed once, at plan
        // preparation time, before the generation loop starts) or from a
        // bare literal disconnected from any check.
        let model_instance_ready;
        let graph_validated;
        let mut node_events: Vec<PerNodeCausalEvent> = Vec::new();
        let (dispatch_result, logits) = if let Some(token) = forced_token {
            // Test-only deterministic shortcut, never exercised by
            // `validate_e2e_no_shortcuts` (the success path this gate
            // checks is always built without a forced token -- see
            // `build_runtime_with_model_execution_engine`). The returned
            // logits are synthetic by construction; a trivial matmul is
            // still dispatched so the Provider/observability path is
            // exercised, but its output is deliberately not what is
            // returned.
            let one = HostTensor::new([1, 1], vec![1.0]).map_err(|error| {
                InferenceApiError::GenerationFailed {
                    reason: error.to_string(),
                }
            })?;
            let (dispatch_result, _proof_output) = dispatch_matmul(runtime, &one, &one)?;
            let mut logits = vec![0.0_f32; vocab];
            logits[token as usize] = 10.0;
            model_instance_ready = true;
            graph_validated = true;
            (dispatch_result, logits)
        } else {
            // The first-native hot path must always execute a published,
            // ready `PreparedExecutionPlan` -- never fall back to ad hoc
            // Kernel Registry selection here. A missing plan is a structured
            // failure, not a silent per-node reselection.
            let execution_plan = execution_plan.ok_or_else(|| InferenceApiError::GraphPlanningFailed {
                reason: "first-native execution requires a published prepared execution plan; none was bound for this generation step".into(),
            })?;
            // Task 11.5: must be the exact same graph-production recipe
            // `prepare_first_native_execution_plans` used to compute
            // `execution_plan`'s `graph_fingerprint` -- a graph built any
            // other way (even one that is logically equivalent to a human
            // reader) fails `PreparedExecutionPlanExecutor::
            // prepare_node_execution`'s fingerprint check below with
            // `PlanValidationFailed`, since that check is deliberately
            // exact-match, not semantic.
            // `first_native_component_graphs_for_prompt` (or, when this
            // instance carries a caller-registered Component digest,
            // `build_first_native_graphs_from_named_component`) is that
            // same recipe (real Qwen Component under the strict, default
            // build; a structured fail-closed error in production
            // otherwise; the Rust-synthesized recipe only in a test build
            // without a strict engine) -- deterministic for a given
            // `(fixture, prompt_token_count)` whenever it succeeds at all,
            // so calling it again here reproduces the identical graph the
            // plan was prepared against. Must match `prepare_generation`'s
            // own choice of digest exactly -- see
            // `ProductionLoadedModel::component_digest`'s doc comment.
            let prompt_token_count = request.input_token_ids.len() as u64;
            // A bucketed prefill (`replay-bucketed-prefill`) runs its
            // bucket's graph, which the plan was prepared against.
            let graph_length = self.prefill_graph_length(prompt_token_count);
            let graph_build_clock = runtime.phase_ledger().clock();
            let baseline = self.component_graphs_for_length(runtime, graph_length)?;
            if baseline.history_input {
                if graph_length != prompt_token_count {
                    return Err(InferenceApiError::GraphPlanningFailed {
                        reason: "copy-based history requires an unpadded, unchunked prefill".into(),
                    });
                }
                super::history_decode_planning::validate_history_graph_pair(
                    &baseline.prefill,
                    &baseline.decode,
                    prompt_token_count,
                )?;
            }
            let component_graphs = if !generated_tokens.is_empty()
                && super::kv_history_inputs::has_history_inputs(&baseline.decode)
            {
                self.component_graphs_for_history_position(
                    runtime,
                    &baseline,
                    prompt_token_count,
                    absolute_position as u64,
                )?
            } else {
                baseline
            };
            runtime
                .phase_ledger_mut()
                .record(graph_build_clock, StepPhase::GraphBuild);
            // Weight resources are bound to an active Model Instance (task
            // 6.3), so graph execution needs its id to look them up.
            let GenerationModelReference::ModelInstance(model_instance) = &request.model else {
                return Err(InferenceApiError::ModelLoadingFailed {
                    reason: "first-native execution requires an active Model Instance to resolve weight resources".into(),
                });
            };
            // Confirm this Model Instance is genuinely ready to generate
            // *right now* -- not merely inferred from the one-time check
            // `prepare_first_native_execution_plans` performed before the
            // generation loop started, which cannot see an instance
            // unloaded or invalidated between steps.
            let instance_clock = runtime.phase_ledger().clock();
            require_ready_first_native_instance(&*runtime, model_instance)?;
            runtime
                .phase_ledger_mut()
                .record(instance_clock, StepPhase::InstanceCheck);
            model_instance_ready = true;
            self.step_replay
                .drop_on_revocation(runtime.kernel_registry().revocation_epoch());
            component_graphs.follow_revocations(
                runtime,
                model_instance,
                graph_length,
                execution_plan,
            )?;
            // The graph, not a hand-written Rust sequence, is the
            // authoritative recipe for prefill/decode execution (see
            // `execute_first_native_graph`'s doc comment). Its output edge
            // `"logits"` carries logits for every model-input row; only the
            // last row is a newly admitted token's distribution.
            // Every row this request's KV history can reach: its prompt and
            // every token it may generate (`append-kv-history-in-place`).
            // A bucketed prefill also writes its padding rows, and so does
            // the last pass of a chunked one (`chunk-long-prefills`).
            let chunked = generated_tokens.is_empty() && graph_length < prompt_token_count;
            let history_chunk = self.graph_cache.as_ref().and_then(|cache| {
                let size = cache.prefill_chunk();
                (generated_tokens.is_empty()
                    && component_graphs.history_input
                    && cache.history_prefill_enabled()
                    && size > 0
                    && size < prompt_token_count)
                    .then_some(size)
            });
            // The graph has more rows than the prompt.
            let padded = !chunked && history_chunk.is_none() && graph_length != prompt_token_count;
            // A bucket's prefill: padded, or of a bucket's length exactly.
            // A prompt of the length of a chunk or of a served pass, or padded
            // to it, runs that graph in one pass, unpooled and unrecorded.
            let bucketed = !chunked
                && history_chunk.is_none()
                && (padded || component_graphs.logits_row)
                && self
                    .graph_cache
                    .as_ref()
                    .is_some_and(|cache| cache.is_bucket_length(graph_length));
            let rows_needed = (request.input_token_ids.len() as u64)
                .saturating_add(request.max_new_tokens as u64)
                .max(if chunked {
                    super::prefill_chunks::chunked_rows(prompt_token_count, graph_length)
                } else {
                    graph_length
                })
                .max(1);
            // H1 (`govern-provider-tuning-and-host-memory`): a request that
            // starts a generation is refused here, before its first layer, if
            // its first pass cannot fit the free memory of a Device. The pass
            // is one history chunk when there is one, else the graph's rows.
            // With the policy off this queries nothing. A refusal releases
            // the pool's free store sets and is decided once more
            // (`execute_step_reclaiming`).
            if generated_tokens.is_empty() {
                let pass_rows = history_chunk.unwrap_or(graph_length);
                let graph_cache = self.graph_cache.as_ref();
                let tensor_parallel = graph_cache.is_some_and(|cache| cache.tensor_parallel());
                let placement = graph_cache.and_then(|cache| cache.layer_placement());
                super::super::prefill_admission::admit_runtime_prefill(
                    runtime,
                    execution_plan,
                    pass_rows,
                    self.fixture.config.architecture.hidden_size,
                    placement.as_deref(),
                    // The graph is the pass's own only when it is neither
                    // padded (its rows would not be the pass's) nor a bucket's
                    // (a recorded one is already resident) nor a history
                    // chunk (built per chunk, not this one), and its shapes
                    // are a Device's own only without tensor parallelism.
                    || {
                        let own_shapes = history_chunk.is_none() && !tensor_parallel;
                        super::super::prefill_admission::PrefillParts {
                            peaks: (own_shapes && !padded && !bucketed).then(|| {
                                component_graphs
                                    .prefill_activation_peaks(execution_plan, placement.as_deref())
                            }),
                            // The stores hold the request's rows, whatever
                            // the pass's: a bucket's prefill counts too.
                            kv_history: if own_shapes {
                                self.new_kv_history_bytes(
                                    runtime,
                                    request,
                                    execution_plan,
                                    &component_graphs,
                                    placement.as_deref(),
                                    bucketed,
                                    rows_needed,
                                )
                            } else {
                                BTreeMap::new()
                            },
                        }
                    },
                )
                .map_err(|refusal| InferenceApiError::MemoryAdmissionFailed {
                    reason: refusal.to_string(),
                })?;
            }
            let kv_stores = if self.copy_based_kv || history_chunk.is_some() {
                None
            } else if generated_tokens.is_empty() {
                Some(self.prefill_kv_stores(
                    runtime,
                    request,
                    bucketed,
                    rows_needed,
                    execution_plan,
                )?)
            } else {
                // The stores its prefill wrote.
                Some(
                    self.kv_pool
                        .current(&Self::kv_state_key(request))
                        .unwrap_or(KvStoreSpec::owned(rows_needed)),
                )
            };
            if kv_stores.is_some() || history_chunk.is_some() {
                self.check_kv_history_precisions(
                    runtime,
                    request,
                    &mut kv_state,
                    generated_tokens.is_empty(),
                    execution_plan,
                )?;
            }
            let (dispatch, mut bindings, layer_kv, resolved_provider) = if let Some(chunk) =
                history_chunk
            {
                #[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
                {
                    let digest = self.component_digest.as_ref().ok_or_else(|| {
                        InferenceApiError::ModelComponentUnavailable {
                            reason: "history-aware prefill requires a registered Component".into(),
                        }
                    })?;
                    let architecture =
                        architecture_config_from_first_native_model_config(&self.fixture.config);
                    let shapes =
                        weight_shapes_for_artifact(&architecture, &self.fixture.manifest.tensors);
                    let attempt = super::prefill_chunks::HistoryPrefillAttempt {
                        fixture: &self.fixture,
                        instance: model_instance,
                        cache: &kv_state.cache,
                        baseline: &component_graphs.prefill,
                        tokens: prompt_token_count,
                        chunk,
                    };
                    super::prefill_chunks::execute_history_prefill_attempt(
                        runtime,
                        &attempt,
                        execution_plan,
                        &mut node_events,
                        self.step_replay.device_selection_stats_handle(),
                        |rows, position| {
                            build_first_native_history_prefill_graph_from_named_component(
                                digest,
                                &FirstNativeHistoryPrefillGraphRequest {
                                    architecture: &architecture,
                                    weight_shapes: &shapes,
                                    identity: &self.fixture.identity,
                                    sequence_length: rows,
                                    cached_token_count: position,
                                    max_positions: self.fixture.config.architecture.context_length,
                                    segment: None,
                                },
                            )
                            .map_err(|error| {
                                InferenceApiError::GraphPlanningFailed {
                                    reason: error.to_string(),
                                }
                            })
                        },
                        |start, rows| {
                            let ids =
                                &request.input_token_ids[start as usize..(start + rows) as usize];
                            let tensor = HostTensor::new(
                                [rows],
                                ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
                            )
                            .map_err(runtime_generation_failed)?;
                            Ok(BTreeMap::from([(
                                TensorEdgeId::new("input.token_ids"),
                                tensor,
                            )]))
                        },
                    )?
                }
                #[cfg(not(all(
                    not(target_arch = "wasm32"),
                    feature = "wasmtime-component-engine"
                )))]
                {
                    let _ = chunk;
                    return Err(InferenceApiError::ModelComponentUnavailable {
                        reason: "history-aware prefill requires the Component engine".into(),
                    });
                }
            } else if chunked {
                let kv_stores = kv_stores.ok_or_else(|| InferenceApiError::KvCacheUnavailable {
                    reason: "a chunked prefill continues KV history kept in place".into(),
                })?;
                self.execute_chunked_prefill(
                    runtime,
                    request,
                    &kv_state,
                    execution_plan,
                    &component_graphs,
                    model_instance,
                    graph_length,
                    &mut node_events,
                    kv_stores,
                )?
            } else if generated_tokens.is_empty() {
                let (mut output, selected) = self.execute_prefill_graph(
                    runtime,
                    request,
                    &kv_state,
                    execution_plan,
                    &component_graphs,
                    model_instance,
                    graph_length,
                    padded,
                    bucketed,
                    &mut node_events,
                    kv_stores,
                    selection_plan.as_ref(),
                )?;
                device_selection = selected;
                if padded {
                    // The padding rows lie beyond the committed length:
                    // the first decode step writes row `n` over them.
                    for layer in output.2.values_mut() {
                        if layer.rows.is_some() {
                            layer.rows = Some(prompt_token_count);
                        }
                    }
                }
                output
            } else {
                let token = *generated_tokens.last().ok_or_else(|| {
                    InferenceApiError::GenerationFailed {
                        reason: "decode requires a newly admitted token".into(),
                    }
                })?;
                let (output, selected) = self.execute_decode_graph(
                    runtime,
                    request,
                    &kv_state,
                    execution_plan,
                    &component_graphs,
                    model_instance,
                    token,
                    absolute_position as u64,
                    generated_tokens.len(),
                    &mut node_events,
                    kv_stores,
                    selection_plan.as_ref(),
                )?;
                device_selection = selected;
                output
            };
            // `execute_first_native_graph` topologically validates the graph (via
            // `first_native_graph_execution_order`) as its first action -- reaching
            // this point with an `Ok` result means that validation
            // genuinely ran and passed for this step's graph, not that it
            // is merely assumed.
            graph_validated = true;
            kv_state.layer_kv = layer_kv;
            // Carries the Provider this step's graph execution actually
            // resolved through to KV commit/discard
            // (`generalize-first-native-provider-dispatch`): those used to
            // hardcode Reference CPU unconditionally regardless of which
            // Provider the pending K/V resources were actually written
            // under.
            kv_state.provider = Some(resolved_provider);
            let logits_clock = runtime.phase_ledger().clock();
            // A token selected on the Device leaves its logits there; every
            // other step reads its logits row back to the host. Steps are
            // counted here, at the one point every execution path (per
            // node, capture, replay) crosses -- never inferred from phase
            // timings. Read-backs are counted here only for steps that
            // materialize a single row: a multi-pass prefill (a history
            // chunk or a chunked prefill) counts every pass's row where the
            // pass materializes it, in prefill_chunks.rs, and counting the
            // returned bindings here would count the last pass twice.
            self.step_replay
                .count_device_selection(|stats| stats.decode_steps += 1);
            let logits = if device_selection.is_some() {
                Vec::new()
            } else {
                let logits_tensor =
                    bindings
                        .remove(&TensorEdgeId::new("logits"))
                        .ok_or_else(|| InferenceApiError::GenerationFailed {
                            reason: "first-native graph produced no logits output".into(),
                        })?;
                if history_chunk.is_none() && !chunked {
                    self.step_replay.count_device_selection(|stats| {
                        stats.full_row_readbacks += 1;
                        stats.logit_values_read += logits_tensor.data.len() as u64;
                    });
                }
                let output_rows = logits_tensor.data.len() / vocab.max(1);
                let last_row_start = output_rows.saturating_sub(1) * vocab;
                logits_tensor.data[last_row_start..last_row_start + vocab].to_vec()
            };
            runtime
                .phase_ledger_mut()
                .record(logits_clock, StepPhase::LogitsExtract);
            (dispatch, logits)
        };
        let kv_commit = if generated_tokens.is_empty() {
            RuntimeKvCacheCommit::PrefillCompleted {
                cache: kv_state.cache.clone(),
                tokens: request.prompt_token_count as u32,
            }
        } else {
            RuntimeKvCacheCommit::DecodeAppended {
                cache: kv_state.cache.clone(),
                tokens: 1,
            }
        };
        let store_clock = runtime.phase_ledger().clock();
        self.store_pending_kv_state(request, kv_state.clone())?;
        runtime
            .phase_ledger_mut()
            .record(store_clock, StepPhase::KvStateStore);
        let evidence_clock = runtime.phase_ledger().clock();
        let evidence = step_evidence(
            &dispatch_result,
            [model_instance_ready, graph_validated],
            request,
            generated_tokens.len(),
            model_input_token_count,
            absolute_position,
            &kv_state.cache,
        );
        runtime
            .phase_ledger_mut()
            .record(evidence_clock, StepPhase::EvidenceBuild);
        let mut step = RuntimeModelExecutionStep::new(logits, evidence)
            .with_kv_commit(kv_commit)
            .with_node_events(node_events);
        step.device_selection = device_selection;
        Ok(step)
    }
}

impl RuntimeModelExecutionEngine for E2eRuntimeModelExecutionEngine {
    fn prepare_decode_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        execution_plan: &mut PreparedExecutionPlan,
    ) -> Result<(), InferenceApiError> {
        self.prepare_history_decode_step(runtime, request, generated_tokens, execution_plan)
    }

    fn execute_generation_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        execution_plan: Option<&mut PreparedExecutionPlan>,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        self.execute_step_reclaiming(runtime, request, generated_tokens, execution_plan, None)
    }

    fn execute_generation_step_selecting(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens: &[TokenId],
        execution_plan: Option<&mut PreparedExecutionPlan>,
        sampling: &crate::SamplingRequest,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        self.execute_step_reclaiming(
            runtime,
            request,
            generated_tokens,
            execution_plan,
            Some(sampling),
        )
    }

    fn commit_generation_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        generated_tokens_before_step: &[TokenId],
        accepted_token: TokenId,
        _step: &RuntimeModelExecutionStep,
    ) -> Result<(), InferenceApiError> {
        self.validate_kv_request_owner(request)?;
        let mut state = self.take_pending_kv_state(runtime, request)?;
        if state.generated.0.as_slice() != generated_tokens_before_step {
            self.store_pending_kv_state(request, state)?;
            return Err(InferenceApiError::KvCacheUnavailable {
                reason: "commit token history does not match the pending generation".into(),
            });
        }
        // Prepare this allocation before publishing any KV resources.
        let mut next_generated = state.generated.clone();
        Arc::make_mut(&mut next_generated.0).push(accepted_token);
        // Validate the cache transition before promoting resources. A sealed
        // or full cache must not replace the preceding committed generation.
        // The same cache methods are used here and by the actual commit.
        let validation = (|| -> Result<(), InferenceApiError> {
            let mut candidate = runtime.kv_cache(&state.cache)?.clone();
            if generated_tokens_before_step.is_empty() {
                let prompt_tokens = request.prompt_token_count as u32;
                candidate.complete_prefill(prompt_tokens)?;
                runtime.kv_cache_can_append(&state.cache, prompt_tokens)?;
            } else {
                candidate.append_tokens(1)?;
                runtime.kv_cache_can_append(&state.cache, 1)?;
            }
            Ok(())
        })();
        if let Err(error) = validation {
            self.store_pending_kv_state(request, state)?;
            return Err(error);
        }
        // Promote this step's pending KV resources to Runtime-owned,
        // committed bindings on the KvCache itself (task 7.1/7.3/7.4
        // commit) only now that sampling and token commit have succeeded --
        // never before. A failure anywhere before this point leaves the
        // pending writes unpromoted and the cache's committed bindings
        // untouched (task 7.4 abort/7.5 rollback).
        state.layer_kv = match self.promote_pending_kv_resources(runtime, &state) {
            Ok(layers) => layers,
            Err(error) => {
                // Promotion did not publish a new generation. Keep the
                // original pending resources reachable for retry or request
                // cleanup, including when the first prefill never committed.
                self.store_pending_kv_state(request, state)?;
                return Err(error);
            }
        };
        if generated_tokens_before_step.is_empty() {
            runtime.prefill_kv_cache_completed(&state.cache, request.prompt_token_count as u32)?;
        } else {
            runtime.append_decode_kv_cache(&state.cache, 1)?;
        }
        state.generated = next_generated;
        self.store_kv_state(request, state)
    }

    fn release_request_state(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
    ) -> Result<(), InferenceApiError> {
        self.validate_kv_request_owner(request)?;
        self.step_replay.end(&Self::kv_state_key(request));
        // The uncommitted step's cache and Provider, read before its discard
        // retires the cache: its node outputs are released below.
        let pending_step = self.pending_kv_states.lock().ok().and_then(|pending| {
            pending
                .get(&Self::kv_state_key(request))
                .map(|state| (state.cache.clone(), state.provider.clone()))
        });
        self.discard_pending_kv_state(runtime, request)?;
        // A pooled store set outlives its request (`replay-bucketed-prefill`).
        let pooled = self.kv_pool.current(&Self::kv_state_key(request)).is_some();
        let dropped = self.kv_pool.release(&Self::kv_state_key(request));
        self.release_pooled_kv_sets(runtime, &dropped);
        let committed = self
            .kv_states
            .lock()
            .map_err(|_| InferenceApiError::KvCacheUnavailable {
                reason: "first-native KV state lock poisoned".into(),
            })?
            .remove(&Self::kv_state_key(request));
        // Every step of this request, committed or not, leaves its node
        // outputs admitted under its cache (`kv_state::release_step_edge_resources`).
        let step_caches = pending_step
            .into_iter()
            .chain(
                committed
                    .as_ref()
                    .map(|state| (state.cache.clone(), state.provider.clone())),
            )
            .collect::<Vec<_>>();
        for (cache, provider_binding) in step_caches {
            let provider_binding =
                provider_binding.unwrap_or_else(|| default_host_provider_binding(runtime));
            if let Ok(provider) = resolve_kernel_execution_provider(runtime, &provider_binding) {
                release_step_edge_resources(runtime, &provider, &cache);
                self.release_ended_shared_passes(runtime, &provider);
            }
        }
        let Some(committed) = committed else {
            return Ok(());
        };
        // The pooled stores' admissions belong to the pool: detach them
        // from the request's KV cache, whose release (when its session
        // closes) frees every allocation its layers name.
        if pooled && let Ok(cache) = runtime.kv_caches_mut().cache_mut(&committed.cache) {
            cache
                .layer_resources
                .retain(|_, binding| !is_pooled_kv_store(&binding.k));
        }
        let provider_binding = committed
            .provider
            .clone()
            .unwrap_or_else(|| default_host_provider_binding(runtime));
        let Ok(provider) = resolve_kernel_execution_provider(runtime, &provider_binding) else {
            return Ok(());
        };
        super::recurrent_state::release_recurrent_state(runtime, &provider, &committed.cache);
        // The committed bindings, plus each layer's `.pending` staging
        // resource that every commit copies from and leaves behind
        // (`execute_first_native_graph_nodes`'s KV pending writes).
        for (layer, binding) in &committed.layer_kv {
            // Copy-based generations are Provider-admitted; in-place stores
            // are Runtime pre-admissions: release either, unless pooled.
            if !(pooled && binding.rows.is_some()) {
                release_pending_kv_resource(runtime, &provider, &binding.k);
                release_pending_kv_resource(runtime, &provider, &binding.v);
            }
            for role in ["k", "v"] {
                release_pending_kv_resource(
                    runtime,
                    &provider,
                    &TensorResourceId::new(format!(
                        "kv.{}.layer{layer}.{role}.pending",
                        committed.cache
                    )),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
