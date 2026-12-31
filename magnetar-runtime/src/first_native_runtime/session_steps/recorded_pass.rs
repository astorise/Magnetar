//! Decode passes that record themselves: a pass over several rows runs per node
//! the first time, is captured the second and replayed from then on.

use super::pass_ahead::PassAhead;
use super::*;
use crate::first_native_runtime::engine::{
    RecordedDecodeStep, RecordedDecodeStepHandle, RecordingStage, STEP_ADVANCING_ATTRIBUTES,
    SharedPassKey, shared_pass_input,
};
use crate::first_native_runtime::graph_execution::ReplayTo;

/// The stores a pass reads its history from and fills.
pub(super) enum PassStores<'a> {
    /// Every row's own, by graph input.
    Rows(BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>),
    /// One session's, for all rows.
    Session(&'a LayerKvMap, KvStoreSpec),
}

/// A pass over one or more tokens of each of its sessions.
pub(super) struct RecordedPass<'a> {
    /// `None` runs the pass per node and records nothing.
    pub(super) key: Option<SharedPassKey>,
    pub(super) graphs: &'a CachedExtendGraph,
    /// The Kernels its sessions are pinned to.
    pub(super) pins: &'a KernelPinSet,
    /// The first session's.
    pub(super) cache: &'a KvCacheId,
    /// Each graph input that this pass writes.
    pub(super) inputs: Vec<(&'static str, HostTensor)>,
    pub(super) stores: PassStores<'a>,
    /// How many rows the first session's stores hold.
    pub(super) position: u64,
    /// How to select the token of each row where the logits are, when the pass
    /// is replayed. Empty when a row's token needs its logits.
    pub(super) selecting: Vec<DeviceSelectionPlan<'a>>,
    /// The pass the Device was given last. When it is this one, only its results
    /// are left to read; any other is waited for first.
    pub(super) ahead: Option<PassAhead>,
}

/// What a pass gave.
pub(super) struct RanPass {
    /// Whether the Device was given it before ([`RecordedPass::ahead`]).
    pub(super) begun: bool,
    /// It holds the logits of all rows unless each of them is settled.
    pub(super) output: FirstNativeGraphExecutionOutput,
    /// The selections that the Provider settled, for the first rows.
    pub(super) selected: Vec<DeviceSelection>,
    /// The recording that was replayed over the stores of each row, and which
    /// ones: the pass that follows it replays the same.
    pub(super) replayed: Option<ReplayedRows>,
}

pub(super) struct ReplayedRows {
    pub(super) recorded: Box<RecordedDecodeStepHandle>,
    pub(super) stores: Vec<(TensorResourceId, TensorResourceId)>,
}

impl RanPass {
    fn unrecorded(output: FirstNativeGraphExecutionOutput) -> Self {
        Self {
            begun: false,
            output,
            selected: Vec::new(),
            replayed: None,
        }
    }
}

/// How a recording serves this pass.
enum Serves {
    Offset(u64),
    /// For each captured store, the one in its place.
    Stores(Vec<(TensorResourceId, TensorResourceId)>),
}

impl RecordedPass<'_> {
    /// How `recorded` serves this pass, if it does: over the same stores, from
    /// its position on; over the stores of other rows, when none is larger
    /// than the one it was captured with. One graph has one width.
    fn served_by(&self, recorded: &RecordedDecodeStep) -> Option<Serves> {
        let PassStores::Rows(stores) = &self.stores else {
            return (self.position.checked_sub(recorded.position)).map(Serves::Offset);
        };
        (recorded.resident.iter())
            .map(|(edge, (captured, room))| {
                let (store, shape) = stores.get(edge)?;
                (shape.first() <= room.first()).then(|| (captured.clone(), store.clone()))
            })
            .collect::<Option<_>>()
            .map(Serves::Stores)
    }
}

impl ProductionLoadedModel {
    /// Where the pass of `key` is in its sequence. A model that does not
    /// replay, or whose Provider captures nothing, runs every pass per node.
    /// So does a pass of several sessions, which come and go, on a Provider
    /// that replays over the captured stores only.
    pub(super) fn recorded_pass_stage(
        &self,
        key: &SharedPassKey,
    ) -> Result<RecordingStage, InferenceApiError> {
        let replay = &self.step_replay;
        replay.drop_on_revocation(self.runtime.kernel_registry().revocation_epoch());
        let executor = resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)?;
        let captures = executor.supports_step_capture()
            && (key.session.is_some() || executor.replays_on_other_stores());
        Ok(if replay.is_enabled() && captures {
            replay.shared_pass_stage(key)
        } else {
            RecordingStage::Declined
        })
    }

    /// Runs a pass: per node the first time its key comes, then captured, then
    /// replayed.
    pub(super) fn run_recorded_pass(
        &mut self,
        pass: RecordedPass<'_>,
        events: &mut Vec<PerNodeCausalEvent>,
    ) -> Result<RanPass, InferenceApiError> {
        let kind = match &pass.stores {
            PassStores::Rows(_) => "shared",
            PassStores::Session(..) => "guesses",
        };
        let rows = pass.inputs[0].1.data.len();
        crate::first_native_runtime::graph_execution::timed_pass(kind, rows, || {
            self.run_recorded_pass_inner(pass, events)
        })
    }

    fn run_recorded_pass_inner(
        &mut self,
        pass: RecordedPass<'_>,
        events: &mut Vec<PerNodeCausalEvent>,
    ) -> Result<RanPass, InferenceApiError> {
        // A replay reads nothing that would tell: it is asked at every step.
        require_ready_first_native_instance(&self.runtime, &self.instance)?;
        let stage = match &pass.key {
            Some(key) => self.recorded_pass_stage(key)?,
            None => RecordingStage::Declined,
        };
        let serves = match &stage {
            RecordingStage::Replay(recorded) => pass.served_by(&recorded.0),
            _ => None,
        };
        let RecordedPass {
            key,
            graphs,
            pins,
            cache,
            inputs,
            stores,
            position,
            selecting,
            ahead,
        } = pass;
        let (resident, kv_history, kv_stores) = match stores {
            PassStores::Rows(resident) => (resident, None, None),
            PassStores::Session(history, stores) => (BTreeMap::new(), Some(history), Some(stores)),
        };
        // Nothing begins before it ended, unless it is what was to begin.
        let begun = match (&stage, &serves, ahead) {
            (RecordingStage::Replay(recorded), Some(Serves::Stores(stores)), Some(ahead)) => {
                ahead.is(&recorded.0, inputs.iter().map(|(_, tensor)| tensor), stores)
            }
            _ => false,
        };
        if begun {
            eprintln!("[span] begun-before-its-turn 0");
        }
        let replay = self.step_replay.clone();
        let recording = key
            .filter(|_| stage != RecordingStage::Declined)
            .map(|key| (key.namespace(), key));
        let mut warms = recording.is_some();
        // A recording that does not serve this pass is replaced by one that
        // does: the intermediates are in place.
        let replaces = matches!(stage, RecordingStage::Replay(_)) && serves.is_none();
        let captures = match (stage, serves) {
            (RecordingStage::Replay(recorded), Some(serves)) => {
                let values = inputs.iter().map(|(_, tensor)| tensor.clone()).collect();
                let selecting: Vec<_> = (0..).zip(&selecting).collect();
                let to = match &serves {
                    Serves::Offset(offset) => ReplayTo::Offset {
                        offset: *offset,
                        advance_kv_rows: true,
                    },
                    Serves::Stores(_) if begun => ReplayTo::Begun,
                    Serves::Stores(stores) => ReplayTo::Stores(stores),
                };
                let replayed =
                    replay_recorded_rows(&mut self.runtime, &recorded.0, values, to, &selecting)?;
                if let Some((_, key)) = &recording {
                    if let Some((output, selected)) = replayed {
                        replay.shared_pass_replayed(key);
                        let replayed = match serves {
                            Serves::Stores(stores) => Some(ReplayedRows { recorded, stores }),
                            Serves::Offset(_) => None,
                        };
                        return Ok(RanPass {
                            begun,
                            output,
                            selected,
                            replayed,
                        });
                    }
                    if !replay.shared_pass_was_replayed(key) {
                        replay.decline_shared_pass(key.clone());
                        warms = false;
                    }
                }
                false
            }
            (RecordingStage::Replay(_) | RecordingStage::Capture, _) => true,
            (RecordingStage::Warm | RecordingStage::Declined, _) => false,
        };
        // Only a replay runs without a plan.
        let rows = inputs[0].1.data.len() as u64;
        let mut plan = graphs
            .prepared_plan(
                &self.runtime,
                &self.instance,
                rows,
                &self.provider_binding,
                pins,
            )
            .map_err(|error| InferenceApiError::GraphPlanningFailed {
                reason: error.to_string(),
            })?;
        if captures && let Some((namespace, key)) = &recording {
            let captured = self.execution_engine.capture_step(
                &mut self.runtime,
                StepToCapture {
                    cache,
                    graph: &graphs.graph,
                    memo: &graphs.memo,
                    inputs: inputs
                        .iter()
                        .map(|(edge, tensor)| {
                            let resource = shared_pass_input(namespace, edge);
                            (TensorEdgeId::new(*edge), resource, tensor.clone())
                        })
                        .collect(),
                    input_owner: MemoryAllocationOwner::Session(namespace.clone()),
                    resident: resident.clone(),
                    kv_history,
                    position,
                    resource_namespace: Some(namespace),
                    advancing_attributes: &STEP_ADVANCING_ATTRIBUTES,
                },
                &mut plan,
                &self.instance,
                events,
                kv_stores,
            );
            let captured = match captured {
                Ok(captured) => captured,
                Err(error) => {
                    // The next pass may be long in coming.
                    replay.forget_shared_pass(key);
                    self.release_ended_passes()?;
                    return Err(error);
                }
            };
            if let Some((recorded, output)) = captured {
                trace_step_capture("captured", format!("pass {namespace}"));
                replay.record_shared_pass(key.clone(), recorded);
                return Ok(RanPass::unrecorded(output));
            }
            // Larger stores than the ones it recorded may need more of the
            // Device than a capture can take: run per node, this pass takes
            // it, and the next one captures.
            if !replaces {
                replay.decline_shared_pass(key.clone());
                warms = false;
            }
        }
        // Outside a namespace, the pass's own resources belong to the first
        // session's cache, and go with it.
        let namespace = recording.as_ref().filter(|_| warms);
        let output = execute_first_native_graph_with_resident_input(
            &mut self.runtime,
            &self.fixture,
            &self.instance,
            cache,
            &graphs.graph,
            &mut plan,
            (inputs.into_iter())
                .map(|(edge, tensor)| (TensorEdgeId::new(edge), tensor))
                .collect(),
            resident,
            kv_history,
            Some(position),
            events,
            MaterializedEdges::Only(&["logits"]),
            Some(&graphs.memo),
            kv_stores,
            namespace.map(|(namespace, _)| namespace.as_str()),
            true,
            None,
        );
        if let Some((_, key)) = namespace
            && output.is_ok()
        {
            replay.shared_pass_warmed(key.clone(), &self.provider_binding);
        }
        // This pass failed, or its capture did, or it may have taken the place
        // of an older one.
        if recording.is_some() || output.is_err() {
            self.release_ended_passes()?;
        }
        output.map(RanPass::unrecorded)
    }

    fn release_ended_passes(&mut self) -> Result<(), InferenceApiError> {
        let executor = resolve_kernel_execution_provider(&self.runtime, &self.provider_binding)?;
        self.execution_engine
            .release_ended_shared_passes(&mut self.runtime, &executor);
        Ok(())
    }
}
