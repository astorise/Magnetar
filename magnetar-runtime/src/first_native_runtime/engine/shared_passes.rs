//! Recorded decode passes over several rows: one of several sessions
//! (`decode-sessions-in-one-pass`), or several tokens of one session, which
//! verifies its drafts (`verify-speculative-and-mtp-generation`). A group of
//! sessions runs its first pass per node, captures the second one and replays
//! it for the next.

use super::*;
use crate::AdapterSetId;

/// The groups of several sessions that keep a recording, and beside them the
/// passes of a lone one. Groups take turns when their adapters differ, or when
/// they are more sessions than a pass takes, and a group that a session joins
/// or leaves is another one. A lone session has a pass for each number of
/// drafts that is recorded, which are as many.
const HELD_GROUPS: usize = 4;

/// What every resource of a recorded pass starts with.
const NAMESPACE_PREFIX: &str = "shared-pass-";

pub(in crate::first_native_runtime) const TOKENS_INPUT: &str = "input.token_ids";
/// The graph input holding each row's position, which is also how many rows
/// its session holds.
pub(in crate::first_native_runtime) const ROW_POSITIONS_INPUT: &str = "input.row_positions";

/// Whose stores a row of a pass fills.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::first_native_runtime) enum StoreHolder {
    /// A pooled store set, which later requests fill too.
    Set(u64),
    /// The request itself, by KV state key.
    Request(String),
}

/// What a pass and its replay have in common.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::first_native_runtime) struct SharedPassKey {
    pub(in crate::first_native_runtime) graph: ExecutionGraphSemanticFingerprint,
    pub(in crate::first_native_runtime) pin_set: KernelPinSetId,
    /// The rows' adapters: the later requests of a store set may use others.
    pub(in crate::first_native_runtime) adapters: Option<AdapterSetId>,
    /// Each row's stores, and how many more rows they hold than the first
    /// row's (modulo 2^64): a replay advances every row alike.
    pub(in crate::first_native_runtime) rows: Vec<(StoreHolder, u64)>,
}

/// The resource a pass of `namespace` reads its input `edge` from.
pub(in crate::first_native_runtime) fn shared_pass_input(
    namespace: &str,
    edge: &str,
) -> TensorResourceId {
    TensorResourceId::new(format!("{namespace}.{edge}"))
}

impl SharedPassKey {
    /// The namespace of the pass's inputs, intermediates and logits. A
    /// recording no longer replays once their storage is replaced, so no two
    /// groups share one.
    pub(in crate::first_native_runtime) fn namespace(&self) -> String {
        let group = stable_digest(&format!("{self:?}"));
        format!("{NAMESPACE_PREFIX}{group:016x}")
    }

    fn fills(&self, holder: &StoreHolder) -> bool {
        self.rows.iter().any(|(row, _)| row == holder)
    }
}

enum GroupStage {
    /// Its last pass ran per node in its namespace: the next one captures.
    Warmed,
    Recorded {
        step: Box<RecordedDecodeStep>,
        /// Whether the Provider replayed it at least once.
        replayed: bool,
    },
    /// Its capture failed, or the Provider never replayed it: its passes run
    /// per node, in no namespace.
    Declined,
}

/// The latest groups, the oldest first.
#[derive(Default)]
pub(in crate::first_native_runtime) struct SharedPasses(VecDeque<(SharedPassKey, GroupStage)>);

impl SharedPasses {
    pub(super) fn stage(&self, key: &SharedPassKey) -> RecordingStage {
        match self.0.iter().find(|(held, _)| held == key) {
            None => RecordingStage::Warm,
            Some((_, GroupStage::Warmed)) => RecordingStage::Capture,
            Some((_, GroupStage::Declined)) => RecordingStage::Declined,
            Some((_, GroupStage::Recorded { step, .. })) => {
                RecordingStage::Replay(Box::new(RecordedDecodeStepHandle((**step).clone())))
            }
        }
    }

    fn put(&mut self, key: SharedPassKey, stage: GroupStage) {
        let of_a_kind = |held: &SharedPassKey| (held.rows.len() == 1) == (key.rows.len() == 1);
        let oldest = (self.0.iter().map(|(held, _)| held))
            .filter(|held| **held != key && of_a_kind(held))
            .nth_back(HELD_GROUPS - 1)
            .cloned();
        self.forget(|held| *held == key || Some(held) == oldest.as_ref());
        self.0.push_back((key, stage));
    }

    /// Forgets the groups that `ended` names, and releases their captures.
    pub(super) fn forget(&mut self, ended: impl Fn(&SharedPassKey) -> bool) {
        self.0.retain(|(key, stage)| {
            let keep = !ended(key);
            if !keep && let GroupStage::Recorded { step, .. } = stage {
                step.executor.release_step_capture(&step.capture);
            }
            keep
        });
    }
}

impl StepReplay {
    fn with_shared_passes<T: Default>(&self, act: impl FnOnce(&mut SharedPasses) -> T) -> T {
        self.0
            .shared_passes
            .lock()
            .map(|mut passes| act(&mut passes))
            .unwrap_or_default()
    }

    /// Where the group of `key` is in its sequence.
    pub(in crate::first_native_runtime) fn shared_pass_stage(
        &self,
        key: &SharedPassKey,
    ) -> RecordingStage {
        self.0
            .shared_passes
            .lock()
            .map_or(RecordingStage::Declined, |passes| passes.stage(key))
    }

    pub(in crate::first_native_runtime) fn shared_pass_warmed(&self, key: SharedPassKey) {
        self.with_shared_passes(|passes| passes.put(key, GroupStage::Warmed));
    }

    pub(in crate::first_native_runtime) fn record_shared_pass(
        &self,
        key: SharedPassKey,
        step: RecordedDecodeStep,
    ) {
        let recorded = GroupStage::Recorded {
            step: Box::new(step),
            replayed: false,
        };
        self.with_shared_passes(|passes| passes.put(key, recorded));
    }

    /// The Provider replayed the recording of `key`.
    pub(in crate::first_native_runtime) fn shared_pass_replayed(&self, key: &SharedPassKey) {
        self.with_shared_passes(|passes| {
            for (held, stage) in &mut passes.0 {
                if held == key
                    && let GroupStage::Recorded { replayed, .. } = stage
                {
                    *replayed = true;
                }
            }
        });
    }

    /// Whether the recording of `key` was ever replayed. One that was not
    /// costs its capture each time and gains nothing.
    pub(in crate::first_native_runtime) fn shared_pass_was_replayed(
        &self,
        key: &SharedPassKey,
    ) -> bool {
        self.with_shared_passes(|passes| {
            (passes.0.iter()).any(|(held, stage)| {
                held == key && matches!(stage, GroupStage::Recorded { replayed: true, .. })
            })
        })
    }

    /// Has the next pass of `key` start its sequence again.
    pub(in crate::first_native_runtime) fn forget_shared_pass(&self, key: &SharedPassKey) {
        self.with_shared_passes(|passes| passes.forget(|held| held == key));
    }

    pub(in crate::first_native_runtime) fn decline_shared_pass(&self, key: SharedPassKey) {
        self.with_shared_passes(|passes| passes.put(key, GroupStage::Declined));
    }

    /// Forgets the groups with a row in the stores of `holder`, which are
    /// about to be released.
    pub(in crate::first_native_runtime) fn release_shared_passes_of(&self, holder: &StoreHolder) {
        self.with_shared_passes(|passes| passes.forget(|key| key.fills(holder)));
    }

    /// How many passes are recorded (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn shared_pass_recordings(&self) -> usize {
        self.with_shared_passes(|passes| {
            let recorded =
                |(_, stage): &&(_, GroupStage)| matches!(stage, GroupStage::Recorded { .. });
            passes.0.iter().filter(recorded).count()
        })
    }
}

impl E2eRuntimeModelExecutionEngine {
    /// Ends the oldest groups, never the latest, while the passes hold more
    /// than recorded prompts may (`MAGNETAR_PREFILL_REPLAY_BYTES`). The two
    /// kinds are counted apart.
    pub(in crate::first_native_runtime) fn bound_shared_passes(&self, runtime: &Runtime) {
        let mut held: BTreeMap<&str, u64> = BTreeMap::new();
        for allocation in runtime.memory().allocations() {
            if allocation.state == MemoryAllocationState::Active
                && let MemoryAllocationOwner::Session(owner) = &allocation.request.owner
                && owner.starts_with(NAMESPACE_PREFIX)
            {
                *held.entry(owner).or_default() += allocation.request.size_bytes;
            }
        }
        let budget = (self.step_replay.0.prefill_intermediate_bytes).load(Ordering::Relaxed);
        let mut total: u64 = held.values().sum();
        self.step_replay.with_shared_passes(|passes| {
            let older = passes.0.len().saturating_sub(1);
            let older: Vec<SharedPassKey> = (passes.0.iter().take(older))
                .map(|(key, _)| key.clone())
                .collect();
            for key in older {
                if total <= budget {
                    break;
                }
                total -= held.remove(key.namespace().as_str()).unwrap_or_default();
                passes.forget(|it| *it == key);
            }
        });
    }

    /// Releases what the passes of groups that ended left in their namespaces.
    /// Says whether there was anything.
    pub(in crate::first_native_runtime) fn release_ended_shared_passes(
        &self,
        runtime: &mut Runtime,
        provider: &Arc<dyn ProviderExecutionApi>,
    ) -> bool {
        let held: BTreeSet<String> = self.step_replay.with_shared_passes(|passes| {
            (passes.0.iter())
                .filter(|(_, stage)| !matches!(stage, GroupStage::Declined))
                .map(|(key, _)| key.namespace())
                .collect()
        });
        let mut ended = BTreeSet::new();
        let mut left = Vec::new();
        for residency in runtime.memory().tensor_residencies() {
            let resource = residency.tensor.as_str();
            let namespace = resource.split('.').next().unwrap_or_default();
            if namespace.starts_with(NAMESPACE_PREFIX) && !held.contains(namespace) {
                ended.insert(namespace.to_string());
                left.push(residency.tensor.clone());
            }
        }
        // A graph input has no residency.
        left.extend(ended.iter().flat_map(|namespace| {
            [TOKENS_INPUT, ROW_POSITIONS_INPUT].map(|edge| shared_pass_input(namespace, edge))
        }));
        for resource in &left {
            release_pending_kv_resource(runtime, provider, resource);
        }
        !left.is_empty()
    }
}
