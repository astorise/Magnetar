//! Recorded decode passes over several rows: one of several sessions
//! (`decode-sessions-in-one-pass`), or several tokens of one session, which
//! verifies its drafts (`verify-speculative-and-mtp-generation`). A pass runs
//! per node the first time, is captured the second and replayed for the next.
//! The recording of a pass of several sessions serves any of them
//! (`replay-passes-over-any-stores`).

use super::*;
use crate::AdapterSetId;

/// The passes of several sessions that keep a recording. Each number of
/// sessions is a pass, under each adapter set: sessions come and go one at a
/// time, so the numbers that come back are the latest ones.
const HELD_SHARED: usize = 8;

/// The passes of a lone session that keep one, beside them: one for each
/// number of drafts that is recorded.
const HELD_LONE: usize = 4;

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
    /// The one session whose stores the recording fills. `None` for a pass of
    /// several sessions: its replay names each row's stores and position.
    pub(in crate::first_native_runtime) session: Option<StoreHolder>,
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
    /// passes share one.
    pub(in crate::first_native_runtime) fn namespace(&self) -> String {
        let pass = stable_digest(&format!("{self:?}"));
        format!("{NAMESPACE_PREFIX}{pass:016x}")
    }
}

enum PassStage {
    /// It last ran per node in its namespace: the next time captures.
    Warmed,
    Recorded {
        step: Box<RecordedDecodeStep>,
        /// Whether the Provider replayed it at least once.
        replayed: bool,
    },
    /// Its capture failed, or the Provider never replayed it: it runs per
    /// node, in no namespace.
    Declined,
}

#[derive(Default)]
pub(in crate::first_native_runtime) struct SharedPasses {
    /// The latest passes, the one that last changed or was replayed at the back.
    held: VecDeque<(SharedPassKey, PassStage)>,
    /// The Provider that holds what they left. The pool knows none when every
    /// session has stores of its own.
    provider: Option<ProviderBinding>,
}

impl SharedPasses {
    pub(super) fn stage(&self, key: &SharedPassKey) -> RecordingStage {
        match self.held.iter().find(|(held, _)| held == key) {
            None => RecordingStage::Warm,
            Some((_, PassStage::Warmed)) => RecordingStage::Capture,
            Some((_, PassStage::Declined)) => RecordingStage::Declined,
            Some((_, PassStage::Recorded { step, .. })) => {
                RecordingStage::Replay(Box::new(RecordedDecodeStepHandle((**step).clone())))
            }
        }
    }

    fn put(&mut self, key: SharedPassKey, stage: PassStage) {
        let of_a_kind = |held: &SharedPassKey| held.session.is_none() == key.session.is_none();
        let held_of_a_kind = if key.session.is_none() {
            HELD_SHARED
        } else {
            HELD_LONE
        };
        let oldest = (self.held.iter().map(|(held, _)| held))
            .filter(|held| **held != key && of_a_kind(held))
            .nth_back(held_of_a_kind - 1)
            .cloned();
        self.forget(|held| *held == key || Some(held) == oldest.as_ref());
        self.held.push_back((key, stage));
    }

    /// Forgets the passes that `ended` names, and releases their captures.
    pub(super) fn forget(&mut self, ended: impl Fn(&SharedPassKey) -> bool) {
        self.held.retain(|(key, stage)| {
            let keep = !ended(key);
            if !keep && let PassStage::Recorded { step, .. } = stage {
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

    /// Where the pass of `key` is in its sequence.
    pub(in crate::first_native_runtime) fn shared_pass_stage(
        &self,
        key: &SharedPassKey,
    ) -> RecordingStage {
        self.0
            .shared_passes
            .lock()
            .map_or(RecordingStage::Declined, |passes| passes.stage(key))
    }

    /// The pass of `key`, the first of its sequence, left its resources in
    /// `provider`.
    pub(in crate::first_native_runtime) fn shared_pass_warmed(
        &self,
        key: SharedPassKey,
        provider: &ProviderBinding,
    ) {
        self.with_shared_passes(|passes| {
            passes.provider = Some(provider.clone());
            passes.put(key, PassStage::Warmed);
        });
    }

    /// The Provider that holds what the passes left, once one ran.
    pub(in crate::first_native_runtime) fn shared_passes_provider(
        &self,
    ) -> Option<ProviderBinding> {
        self.with_shared_passes(|passes| passes.provider.clone())
    }

    pub(in crate::first_native_runtime) fn record_shared_pass(
        &self,
        key: SharedPassKey,
        step: RecordedDecodeStep,
    ) {
        let recorded = PassStage::Recorded {
            step: Box::new(step),
            replayed: false,
        };
        self.with_shared_passes(|passes| passes.put(key, recorded));
    }

    /// The Provider replayed the recording of `key`.
    pub(in crate::first_native_runtime) fn shared_pass_replayed(&self, key: &SharedPassKey) {
        self.with_shared_passes(|passes| {
            let Some(at) = passes.held.iter().position(|(held, _)| held == key) else {
                return;
            };
            if let PassStage::Recorded { replayed, .. } = &mut passes.held[at].1 {
                *replayed = true;
            }
            if at + 1 < passes.held.len()
                && let Some(latest) = passes.held.remove(at)
            {
                passes.held.push_back(latest);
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
            (passes.held.iter()).any(|(held, stage)| {
                held == key && matches!(stage, PassStage::Recorded { replayed: true, .. })
            })
        })
    }

    /// Has the next pass of `key` start its sequence again.
    pub(in crate::first_native_runtime) fn forget_shared_pass(&self, key: &SharedPassKey) {
        self.with_shared_passes(|passes| passes.forget(|held| held == key));
    }

    pub(in crate::first_native_runtime) fn decline_shared_pass(&self, key: SharedPassKey) {
        self.with_shared_passes(|passes| passes.put(key, PassStage::Declined));
    }

    /// Forgets the passes over the stores of `holder` alone, which are about
    /// to be released. A pass of several sessions whose capture failed is
    /// tried again by the ones left: what it lacked may be there now.
    pub(in crate::first_native_runtime) fn release_shared_passes_of(&self, holder: &StoreHolder) {
        self.with_shared_passes(|passes| {
            let declined: Vec<SharedPassKey> = (passes.held.iter())
                .filter(|(_, stage)| matches!(stage, PassStage::Declined))
                .map(|(key, _)| key.clone())
                .collect();
            passes.forget(|key| match &key.session {
                Some(session) => session == holder,
                None => declined.contains(key),
            });
        });
    }

    /// Forgets the passes of several sessions: the memory they hold is needed
    /// for something else.
    pub(in crate::first_native_runtime) fn release_passes_of_several_sessions(&self) {
        self.with_shared_passes(|passes| passes.forget(|key| key.session.is_none()));
    }

    /// How many passes are recorded (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn shared_pass_recordings(&self) -> usize {
        self.with_shared_passes(|passes| {
            let recorded =
                |(_, stage): &&(_, PassStage)| matches!(stage, PassStage::Recorded { .. });
            passes.held.iter().filter(recorded).count()
        })
    }
}

impl E2eRuntimeModelExecutionEngine {
    /// Ends the passes that served last, never the latest, while they hold more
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
            let older = passes.held.len().saturating_sub(1);
            let older: Vec<SharedPassKey> = (passes.held.iter().take(older))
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

    /// Releases what the passes that are no longer held left in their
    /// namespaces. Says whether there was anything.
    pub(in crate::first_native_runtime) fn release_ended_shared_passes(
        &self,
        runtime: &mut Runtime,
        provider: &Arc<dyn ProviderExecutionApi>,
    ) -> bool {
        let held: BTreeSet<String> = self.step_replay.with_shared_passes(|passes| {
            (passes.held.iter())
                .filter(|(_, stage)| !matches!(stage, PassStage::Declined))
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
