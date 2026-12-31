//! Decode step replay: captured step graphs, per-request replay state and recordings.

use super::*;
use crate::sampling::DeviceSelectionStats;

/// Integer attributes that advance by one from one decode step to the next
/// (`capture-and-replay-cuda-graphs`): the RoPE position, the attention key
/// count and the in-place KV write offset.
pub(in crate::first_native_runtime) const STEP_ADVANCING_ATTRIBUTES: [&str; 3] =
    ["position_offset", "key_count", "row_offset"];

/// Decode-step capture and replay (`capture-and-replay-cuda-graphs`), shared
/// by an engine and the `ProductionLoadedModel` that owns it.
#[derive(Clone, Default)]
pub(crate) struct StepReplay(pub(in crate::first_native_runtime) Arc<StepReplayState>);

pub(in crate::first_native_runtime) struct StepReplayState {
    pub(in crate::first_native_runtime) enabled: std::sync::atomic::AtomicBool,
    /// Each request's captured decode step, by KV state key.
    pub(in crate::first_native_runtime) recorded: Mutex<BTreeMap<String, RecordedDecodeStep>>,
    /// Requests whose capture failed: they run every step per node.
    pub(in crate::first_native_runtime) declined: Mutex<BTreeSet<String>>,
    /// Requests that ran a decode step per node in their own namespace. That
    /// step allocates every decode-shaped output, so the next one allocates
    /// nothing, is the same as every later one, and can be captured.
    pub(in crate::first_native_runtime) warmed: Mutex<BTreeSet<String>>,
    /// Bucketed prefill capture and replay (`replay-bucketed-prefill`).
    pub(in crate::first_native_runtime) prefill_enabled: std::sync::atomic::AtomicBool,
    pub(in crate::first_native_runtime) prefills: Mutex<PrefillRecordings>,
    /// The bytes every bucket namespace's intermediates may hold together.
    pub(in crate::first_native_runtime) prefill_intermediate_bytes: std::sync::atomic::AtomicU64,
    /// Decode steps recorded for pooled store sets, which outlive their
    /// requests (`reuse-decode-captures-across-requests`).
    pub(in crate::first_native_runtime) pooled_decodes: Mutex<PooledDecodeRecordings>,
    /// The inputs that the recordings over each pooled store set read, to be
    /// released with it: the Memory Manager lists no tensor for them.
    set_inputs: Mutex<BTreeMap<u64, BTreeSet<TensorResourceId>>>,
    /// Decode passes of several sessions (`decode-sessions-in-one-pass`).
    pub(super) shared_passes: Mutex<SharedPasses>,
    /// Decode programs (`compile-decode-programs-at-load`), by KV state key.
    pub(in crate::first_native_runtime) program_enabled: std::sync::atomic::AtomicBool,
    pub(in crate::first_native_runtime) programs:
        Mutex<BTreeMap<String, super::super::decode_program::ProgramSlot>>,
    pub(in crate::first_native_runtime) program_stats: Mutex<DecodeProgramStats>,
    /// The Device-selection and full-logit read-back counters
    /// (`keep-sampling-on-device`), shared with the selection plans the
    /// engine builds for its steps.
    pub(in crate::first_native_runtime) device_selection_stats: Arc<Mutex<DeviceSelectionStats>>,
    /// The registry revocation epoch the recordings were made at.
    revocation_epoch: std::sync::atomic::AtomicU64,
}

/// What the decode programs did (`compile-decode-programs-at-load`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodeProgramStats {
    /// Programs built from two consecutive per-node steps.
    pub built: u64,
    /// Steps a program replayed.
    pub replayed: u64,
    /// Requests whose steps did not make a program, each once.
    pub declined: u64,
    /// Programs a step could no longer replay.
    pub invalidated: u64,
    /// Why the latest request was declined.
    pub last_decline: Option<String>,
}

/// A prefill recording's key: the prefill graph, its bucket length, the
/// pooled store set its KV stores belong to and the plan's pin set.
pub(in crate::first_native_runtime) type PrefillRecordingKey =
    (ExecutionGraphSemanticFingerprint, u64, u64, KernelPinSetId);

/// Recorded bucketed prefills, and where each key is in its
/// per-node / capture / replay sequence.
#[derive(Default)]
pub(in crate::first_native_runtime) struct PrefillRecordings {
    pub(in crate::first_native_runtime) recorded: BTreeMap<PrefillRecordingKey, RecordedDecodeStep>,
    /// Keys that ran per node, ready to capture.
    pub(in crate::first_native_runtime) warmed: BTreeSet<PrefillRecordingKey>,
    /// Keys whose capture failed: they run per node.
    pub(in crate::first_native_runtime) declined: BTreeSet<PrefillRecordingKey>,
    /// Each bucket namespace holding intermediates, with when it was last
    /// used.
    pub(in crate::first_native_runtime) namespaces: BTreeMap<u64, u64>,
    pub(in crate::first_native_runtime) tick: u64,
}

/// A pooled decode recording's key (`reuse-decode-captures-across-requests`):
/// the decode graph, the pooled store set its KV stores belong to and the
/// plan's pin set.
pub(in crate::first_native_runtime) type PooledDecodeKey =
    (ExecutionGraphSemanticFingerprint, u64, KernelPinSetId);

/// Decode steps recorded for pooled store sets, and where each key is in
/// its per-node / capture / replay sequence.
#[derive(Default)]
pub(in crate::first_native_runtime) struct PooledDecodeRecordings {
    pub(in crate::first_native_runtime) recorded: BTreeMap<PooledDecodeKey, RecordedDecodeStep>,
    /// Keys that ran per node in their namespace, ready to capture.
    pub(in crate::first_native_runtime) warmed: BTreeSet<PooledDecodeKey>,
    /// Keys whose capture failed: their requests capture their own steps.
    pub(in crate::first_native_runtime) declined: BTreeSet<PooledDecodeKey>,
}

/// The resource namespace of a pooled store set's decode steps of one
/// decode graph (`reuse-decode-captures-across-requests`): their
/// intermediates, token input and logits, which outlive each request so
/// that its set's next request replays the same recording.
pub(in crate::first_native_runtime) fn pooled_decode_namespace(
    set: u64,
    graph: &ExecutionGraphSemanticFingerprint,
) -> String {
    format!(
        "{}{:016x}",
        pooled_decode_set_prefix(set),
        stable_digest(graph.as_str())
    )
}

/// FNV-1a: a short, stable name for what `text` describes.
pub(super) fn stable_digest(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What every namespace of pooled store set `set` starts with.
pub(in crate::first_native_runtime) fn pooled_decode_set_prefix(set: u64) -> String {
    format!("decode{set}-")
}

/// The namespace of the inputs of the prefill of `bucket` rows recorded over
/// pooled store set `set`. Each recording has its own: writing an input anew
/// replaces its buffer, and the capture of one set would undo those of the
/// others.
pub(in crate::first_native_runtime) fn recorded_prefill_namespace(set: u64, bucket: u64) -> String {
    format!("{}prefill{bucket}", pooled_decode_set_prefix(set))
}

/// Where a recorded step (a bucketed prefill, or a pooled set's decode
/// step) is in its key's sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::first_native_runtime) enum RecordingStage {
    /// Run per node, keeping its intermediates for a later capture.
    Warm,
    Capture,
    Replay(Box<RecordedDecodeStepHandle>),
    /// Run per node, as an unrecorded step.
    Declined,
}

/// A recorded step, compared by its capture.
#[derive(Clone)]
pub(in crate::first_native_runtime) struct RecordedDecodeStepHandle(
    pub(in crate::first_native_runtime) RecordedDecodeStep,
);

impl PartialEq for RecordedDecodeStepHandle {
    fn eq(&self, other: &Self) -> bool {
        self.0.capture == other.0.capture
    }
}

impl Eq for RecordedDecodeStepHandle {}

impl std::fmt::Debug for RecordedDecodeStepHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "RecordedDecodeStep({:?})", self.0.capture)
    }
}

impl Default for StepReplayState {
    fn default() -> Self {
        Self {
            enabled: std::sync::atomic::AtomicBool::new(true),
            recorded: Mutex::default(),
            declined: Mutex::default(),
            warmed: Mutex::default(),
            prefill_enabled: std::sync::atomic::AtomicBool::new(true),
            prefills: Mutex::default(),
            prefill_intermediate_bytes: std::sync::atomic::AtomicU64::new(
                std::env::var("MAGNETAR_PREFILL_REPLAY_BYTES")
                    .ok()
                    .and_then(|bytes| bytes.trim().parse().ok())
                    .unwrap_or(super::super::prefill_buckets::DEFAULT_PREFILL_INTERMEDIATE_BYTES),
            ),
            pooled_decodes: Mutex::default(),
            set_inputs: Mutex::default(),
            shared_passes: Mutex::default(),
            program_enabled: std::sync::atomic::AtomicBool::new(
                std::env::var("MAGNETAR_DECODE_PROGRAM").as_deref() != Ok("0"),
            ),
            programs: Mutex::default(),
            program_stats: Mutex::default(),
            device_selection_stats: Arc::new(Mutex::new(DeviceSelectionStats::default())),
            revocation_epoch: std::sync::atomic::AtomicU64::default(),
        }
    }
}

/// Releases every capture still held, however the requests that made them
/// ended: a capture holds Provider resources (a CUDA graph executable).
impl Drop for StepReplayState {
    fn drop(&mut self) {
        if let Ok(recorded) = self.recorded.get_mut() {
            for step in recorded.values() {
                step.executor.release_step_capture(&step.capture);
            }
        }
        if let Ok(prefills) = self.prefills.get_mut() {
            for step in prefills.recorded.values() {
                step.executor.release_step_capture(&step.capture);
            }
        }
        if let Ok(decodes) = self.pooled_decodes.get_mut() {
            for step in decodes.recorded.values() {
                step.executor.release_step_capture(&step.capture);
            }
        }
        if let Ok(passes) = self.shared_passes.get_mut() {
            passes.forget(|_| true);
        }
    }
}

impl StepReplay {
    pub(crate) fn set_enabled(&self, enabled: bool) {
        self.0.enabled.store(enabled, Ordering::Relaxed);
    }

    pub(in crate::first_native_runtime) fn is_enabled(&self) -> bool {
        self.0.enabled.load(Ordering::Relaxed)
    }

    pub(in crate::first_native_runtime) fn recorded(
        &self,
        key: &str,
    ) -> Option<RecordedDecodeStep> {
        self.0.recorded.lock().ok()?.get(key).cloned()
    }

    pub(in crate::first_native_runtime) fn record(&self, key: String, step: RecordedDecodeStep) {
        if let Ok(mut recorded) = self.0.recorded.lock()
            && let Some(replaced) = recorded.insert(key, step)
        {
            replaced.executor.release_step_capture(&replaced.capture);
        }
    }

    pub(in crate::first_native_runtime) fn decline(&self, key: String) {
        if let Ok(mut declined) = self.0.declined.lock() {
            declined.insert(key);
        }
    }

    pub(in crate::first_native_runtime) fn is_declined(&self, key: &str) -> bool {
        self.0
            .declined
            .lock()
            .map(|declined| declined.contains(key))
            .unwrap_or(true)
    }

    /// The request's own namespace holds the outputs of a decode step.
    pub(in crate::first_native_runtime) fn warm(&self, key: String) {
        if let Ok(mut warmed) = self.0.warmed.lock() {
            warmed.insert(key);
        }
    }

    pub(in crate::first_native_runtime) fn is_warm(&self, key: &str) -> bool {
        self.0
            .warmed
            .lock()
            .is_ok_and(|warmed| warmed.contains(key))
    }

    /// Forgets a request that ends, with the state of its namespace.
    pub(in crate::first_native_runtime) fn end(&self, key: &str) {
        self.release(key);
        if let Ok(mut warmed) = self.0.warmed.lock() {
            warmed.remove(key);
        }
    }

    pub(crate) fn set_prefill_enabled(&self, enabled: bool) {
        self.0.prefill_enabled.store(enabled, Ordering::Relaxed);
    }

    pub(in crate::first_native_runtime) fn prefill_enabled(&self) -> bool {
        self.0.prefill_enabled.load(Ordering::Relaxed)
    }

    /// Where a bucketed prefill of `key` is in its sequence.
    pub(in crate::first_native_runtime) fn prefill_stage(
        &self,
        key: &PrefillRecordingKey,
    ) -> RecordingStage {
        let Ok(prefills) = self.0.prefills.lock() else {
            return RecordingStage::Declined;
        };
        if let Some(recorded) = prefills.recorded.get(key) {
            RecordingStage::Replay(Box::new(RecordedDecodeStepHandle(recorded.clone())))
        } else if prefills.declined.contains(key) {
            RecordingStage::Declined
        } else if prefills.warmed.contains(key) {
            RecordingStage::Capture
        } else {
            RecordingStage::Warm
        }
    }

    pub(in crate::first_native_runtime) fn prefill_warmed(&self, key: PrefillRecordingKey) {
        if let Ok(mut prefills) = self.0.prefills.lock() {
            prefills.warmed.insert(key);
        }
    }

    pub(in crate::first_native_runtime) fn record_prefill(
        &self,
        key: PrefillRecordingKey,
        step: RecordedDecodeStep,
    ) {
        if let Ok(mut prefills) = self.0.prefills.lock()
            && let Some(replaced) = prefills.recorded.insert(key, step)
        {
            replaced.executor.release_step_capture(&replaced.capture);
        }
    }

    pub(in crate::first_native_runtime) fn decline_prefill(&self, key: PrefillRecordingKey) {
        if let Ok(mut prefills) = self.0.prefills.lock() {
            prefills.warmed.remove(&key);
            prefills.declined.insert(key);
        }
    }

    /// Drops a recording that no longer replays: the key captures again
    /// after one per-node run.
    pub(in crate::first_native_runtime) fn invalidate_prefill(&self, key: &PrefillRecordingKey) {
        let step = self.0.prefills.lock().ok().and_then(|mut prefills| {
            prefills.warmed.remove(key);
            prefills.recorded.remove(key)
        });
        if let Some(step) = step {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Forgets every prefill of a pooled store set, releasing its
    /// recordings: the set's stores are about to be released.
    pub(in crate::first_native_runtime) fn release_prefill_set(&self, set: u64) {
        let released: Vec<RecordedDecodeStep> = match self.0.prefills.lock() {
            Ok(mut prefills) => {
                prefills.warmed.retain(|key| key.2 != set);
                prefills.declined.retain(|key| key.2 != set);
                let keys: Vec<_> = prefills
                    .recorded
                    .keys()
                    .filter(|key| key.2 == set)
                    .cloned()
                    .collect();
                keys.iter()
                    .filter_map(|key| prefills.recorded.remove(key))
                    .collect()
            }
            Err(_) => Vec::new(),
        };
        for step in released {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Releases `input` with pooled store set `set`.
    pub(in crate::first_native_runtime) fn keep_input_with_set(
        &self,
        set: u64,
        input: TensorResourceId,
    ) {
        if let Ok(mut inputs) = self.0.set_inputs.lock() {
            inputs.entry(set).or_default().insert(input);
        }
    }

    /// The inputs to release with pooled store set `set`, forgotten here.
    pub(super) fn take_set_inputs(&self, set: u64) -> BTreeSet<TensorResourceId> {
        (self.0.set_inputs.lock().ok())
            .and_then(|mut inputs| inputs.remove(&set))
            .unwrap_or_default()
    }

    /// Bounds what every bucket namespace's intermediates hold together.
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn set_prefill_intermediate_bytes(&self, bytes: u64) {
        self.0
            .prefill_intermediate_bytes
            .store(bytes, Ordering::Relaxed);
    }

    /// Marks `bucket`'s namespace as just used.
    pub(in crate::first_native_runtime) fn touch_prefill_namespace(&self, bucket: u64) {
        if let Ok(mut prefills) = self.0.prefills.lock() {
            prefills.tick += 1;
            let tick = prefills.tick;
            prefills.namespaces.insert(bucket, tick);
        }
    }

    /// The buckets whose namespaces hold intermediates, least recently
    /// used first.
    pub(in crate::first_native_runtime) fn prefill_namespaces(&self) -> Vec<u64> {
        let Ok(prefills) = self.0.prefills.lock() else {
            return Vec::new();
        };
        let mut buckets: Vec<(u64, u64)> = prefills
            .namespaces
            .iter()
            .map(|(bucket, tick)| (*tick, *bucket))
            .collect();
        buckets.sort_unstable();
        buckets.into_iter().map(|(_, bucket)| bucket).collect()
    }

    /// Forgets every prefill of `bucket`, releasing its recordings: its
    /// namespace's intermediates are about to be released.
    pub(in crate::first_native_runtime) fn release_prefill_bucket(&self, bucket: u64) {
        let released: Vec<RecordedDecodeStep> = match self.0.prefills.lock() {
            Ok(mut prefills) => {
                prefills.namespaces.remove(&bucket);
                prefills.warmed.retain(|key| key.1 != bucket);
                prefills.declined.retain(|key| key.1 != bucket);
                let keys: Vec<_> = prefills
                    .recorded
                    .keys()
                    .filter(|key| key.1 == bucket)
                    .cloned()
                    .collect();
                keys.iter()
                    .filter_map(|key| prefills.recorded.remove(key))
                    .collect()
            }
            Err(_) => Vec::new(),
        };
        for step in released {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// How many prefills are recorded (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn prefill_recordings(&self) -> usize {
        self.0
            .prefills
            .lock()
            .map_or(0, |prefills| prefills.recorded.len())
    }

    /// Where a pooled set's decode step of `key` is in its sequence.
    pub(in crate::first_native_runtime) fn pooled_decode_stage(
        &self,
        key: &PooledDecodeKey,
    ) -> RecordingStage {
        let Ok(decodes) = self.0.pooled_decodes.lock() else {
            return RecordingStage::Declined;
        };
        if let Some(recorded) = decodes.recorded.get(key) {
            RecordingStage::Replay(Box::new(RecordedDecodeStepHandle(recorded.clone())))
        } else if decodes.declined.contains(key) {
            RecordingStage::Declined
        } else if decodes.warmed.contains(key) {
            RecordingStage::Capture
        } else {
            RecordingStage::Warm
        }
    }

    pub(in crate::first_native_runtime) fn pooled_decode_warmed(&self, key: PooledDecodeKey) {
        if let Ok(mut decodes) = self.0.pooled_decodes.lock() {
            decodes.warmed.insert(key);
        }
    }

    /// Records `key`'s step, releasing the recording it replaces.
    pub(in crate::first_native_runtime) fn record_pooled_decode(
        &self,
        key: PooledDecodeKey,
        step: RecordedDecodeStep,
    ) {
        if let Ok(mut decodes) = self.0.pooled_decodes.lock()
            && let Some(replaced) = decodes.recorded.insert(key, step)
        {
            replaced.executor.release_step_capture(&replaced.capture);
        }
    }

    pub(in crate::first_native_runtime) fn decline_pooled_decode(&self, key: PooledDecodeKey) {
        let step = self.0.pooled_decodes.lock().ok().and_then(|mut decodes| {
            decodes.warmed.remove(&key);
            let step = decodes.recorded.remove(&key);
            decodes.declined.insert(key);
            step
        });
        if let Some(step) = step {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Drops a recording that no longer replays: the key captures again
    /// at its next step (its intermediates stay in place).
    pub(in crate::first_native_runtime) fn invalidate_pooled_decode(&self, key: &PooledDecodeKey) {
        let step = self
            .0
            .pooled_decodes
            .lock()
            .ok()
            .and_then(|mut decodes| decodes.recorded.remove(key));
        if let Some(step) = step {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Forgets every decode step of a pooled store set, releasing its
    /// recordings: the set's stores and decode namespaces are about to be
    /// released.
    pub(in crate::first_native_runtime) fn release_pooled_decode_set(&self, set: u64) {
        self.release_shared_passes_of(&StoreHolder::Set(set));
        let released: Vec<RecordedDecodeStep> = match self.0.pooled_decodes.lock() {
            Ok(mut decodes) => {
                decodes.warmed.retain(|key| key.1 != set);
                decodes.declined.retain(|key| key.1 != set);
                let keys: Vec<_> = decodes
                    .recorded
                    .keys()
                    .filter(|key| key.1 == set)
                    .cloned()
                    .collect();
                keys.iter()
                    .filter_map(|key| decodes.recorded.remove(key))
                    .collect()
            }
            Err(_) => Vec::new(),
        };
        for step in released {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// How many pooled sets' decode steps are recorded (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn pooled_decode_recordings(&self) -> usize {
        self.0
            .pooled_decodes
            .lock()
            .map_or(0, |decodes| decodes.recorded.len())
    }

    /// The keys ready to capture or refused a capture (tests).
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn marked_keys(&self) -> usize {
        let prefills = self.0.prefills.lock().unwrap();
        let decodes = self.0.pooled_decodes.lock().unwrap();
        prefills.warmed.len()
            + prefills.declined.len()
            + decodes.warmed.len()
            + decodes.declined.len()
    }

    /// Turning programs off drops the ones held.
    pub(crate) fn set_program_enabled(&self, enabled: bool) {
        self.0.program_enabled.store(enabled, Ordering::Relaxed);
        if !enabled && let Ok(mut programs) = self.0.programs.lock() {
            programs.clear();
        }
    }

    /// The requests holding a program or the step that will build one.
    #[cfg(test)]
    pub(in crate::first_native_runtime) fn held_programs(&self) -> usize {
        self.0.programs.lock().map_or(0, |programs| programs.len())
    }

    pub(in crate::first_native_runtime) fn program_enabled(&self) -> bool {
        self.0.program_enabled.load(Ordering::Relaxed)
    }

    /// Takes a request's decode program slot, to put it back once the step
    /// is done: a request that ends meanwhile leaves none behind.
    pub(in crate::first_native_runtime) fn take_program(
        &self,
        key: &str,
    ) -> super::super::decode_program::ProgramSlot {
        self.0
            .programs
            .lock()
            .ok()
            .and_then(|mut programs| programs.remove(key))
            .unwrap_or_default()
    }

    pub(in crate::first_native_runtime) fn put_program(
        &self,
        key: String,
        slot: super::super::decode_program::ProgramSlot,
    ) {
        if let Ok(mut programs) = self.0.programs.lock() {
            programs.insert(key, slot);
        }
    }

    pub(crate) fn program_stats(&self) -> DecodeProgramStats {
        self.0
            .program_stats
            .lock()
            .map(|stats| stats.clone())
            .unwrap_or_default()
    }

    pub(in crate::first_native_runtime) fn count_program(
        &self,
        count: impl FnOnce(&mut DecodeProgramStats),
    ) {
        if let Ok(mut stats) = self.0.program_stats.lock() {
            count(&mut stats);
        }
    }

    /// The Device-selection and full-logit read-back counters of this model
    /// since it was loaded or they were last reset.
    pub(crate) fn device_selection_stats(&self) -> DeviceSelectionStats {
        self.0
            .device_selection_stats
            .lock()
            .map(|stats| stats.clone())
            .unwrap_or_default()
    }

    /// The shared counters, to attach to a step's selection plan so its
    /// attempts and settled selections are counted where they happen.
    pub(in crate::first_native_runtime) fn device_selection_stats_handle(
        &self,
    ) -> Arc<Mutex<DeviceSelectionStats>> {
        Arc::clone(&self.0.device_selection_stats)
    }

    pub(in crate::first_native_runtime) fn count_device_selection(
        &self,
        count: impl FnOnce(&mut DeviceSelectionStats),
    ) {
        if let Ok(mut stats) = self.0.device_selection_stats.lock() {
            count(&mut stats);
        }
    }

    /// Zeroes the Device-selection and read-back counters, so a measurement
    /// started now reports only what it does.
    pub(crate) fn reset_device_selection_stats(&self) {
        if let Ok(mut stats) = self.0.device_selection_stats.lock() {
            *stats = DeviceSelectionStats::default();
        }
    }

    /// Drops every captured step and program when a revocation came since
    /// they were made: a replay reads no registry.
    pub(in crate::first_native_runtime) fn drop_on_revocation(&self, epoch: u64) {
        if self.0.revocation_epoch.swap(epoch, Ordering::Relaxed) != epoch {
            self.drop_all();
        }
    }

    /// Drops every captured step and program.
    pub(in crate::first_native_runtime) fn drop_all(&self) {
        let mut released: Vec<RecordedDecodeStep> = Vec::new();
        if let Ok(mut recorded) = self.0.recorded.lock() {
            released.extend(std::mem::take(&mut *recorded).into_values());
        }
        if let Ok(mut prefills) = self.0.prefills.lock() {
            released.extend(std::mem::take(&mut prefills.recorded).into_values());
            prefills.warmed.clear();
            prefills.declined.clear();
        }
        if let Ok(mut decodes) = self.0.pooled_decodes.lock() {
            released.extend(std::mem::take(&mut decodes.recorded).into_values());
            decodes.warmed.clear();
            decodes.declined.clear();
        }
        if let Ok(mut passes) = self.0.shared_passes.lock() {
            passes.forget(|_| true);
        }
        if let Ok(mut declined) = self.0.declined.lock() {
            declined.clear();
        }
        let mut ended = 0;
        if let Ok(mut programs) = self.0.programs.lock() {
            ended = programs
                .values()
                .filter(|slot| matches!(slot, super::decode_program::ProgramSlot::Ready(_)))
                .count() as u64;
            programs.clear();
        }
        self.count_program(|stats| stats.invalidated += ended);
        for step in released {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Drops every recording and program made under one of `sets`.
    pub(in crate::first_native_runtime) fn drop_pin_sets(&self, sets: &[KernelPinSetId]) {
        if sets.is_empty() {
            return;
        }
        let dropped = |set: &KernelPinSetId| sets.contains(set);
        let mut released: Vec<RecordedDecodeStep> = Vec::new();
        if let Ok(mut recorded) = self.0.recorded.lock() {
            drop_recordings(&mut recorded, &dropped, &mut released);
        }
        if let Ok(mut prefills) = self.0.prefills.lock() {
            prefills.warmed.retain(|key| !dropped(&key.3));
            prefills.declined.retain(|key| !dropped(&key.3));
            drop_recordings(&mut prefills.recorded, &dropped, &mut released);
        }
        if let Ok(mut decodes) = self.0.pooled_decodes.lock() {
            decodes.warmed.retain(|key| !dropped(&key.2));
            decodes.declined.retain(|key| !dropped(&key.2));
            drop_recordings(&mut decodes.recorded, &dropped, &mut released);
        }
        if let Ok(mut passes) = self.0.shared_passes.lock() {
            passes.forget(|key| dropped(&key.pin_set));
        }
        if let Ok(mut programs) = self.0.programs.lock() {
            programs.retain(|_, slot| !slot.pin_set().is_some_and(|set| dropped(&set)));
        }
        for step in released {
            step.executor.release_step_capture(&step.capture);
        }
    }

    /// Forgets what a request recorded, releasing its capture and those of its
    /// groups. Its namespace stays warm: a later step may capture again.
    pub(in crate::first_native_runtime) fn release(&self, key: &str) {
        self.release_shared_passes_of(&StoreHolder::Request(key.to_string()));
        if let Ok(mut programs) = self.0.programs.lock() {
            programs.remove(key);
        }
        if let Ok(mut declined) = self.0.declined.lock() {
            declined.remove(key);
        }
        let step = self
            .0
            .recorded
            .lock()
            .ok()
            .and_then(|mut recorded| recorded.remove(key));
        if let Some(step) = step {
            step.executor.release_step_capture(&step.capture);
        }
    }
}

/// Moves the recordings made under a dropped pin set into `released`.
fn drop_recordings<K: Ord>(
    recorded: &mut BTreeMap<K, RecordedDecodeStep>,
    dropped: &impl Fn(&KernelPinSetId) -> bool,
    released: &mut Vec<RecordedDecodeStep>,
) {
    recorded.retain(|_, step| {
        let keep = !dropped(&step.pin_set);
        if !keep {
            released.push(step.clone());
        }
        keep
    });
}

/// What replaying a request's captured decode step needs.
#[derive(Clone)]
pub(in crate::first_native_runtime) struct RecordedDecodeStep {
    pub(in crate::first_native_runtime) capture: StepCaptureId,
    /// The Provider holding the capture.
    pub(in crate::first_native_runtime) executor: Arc<dyn ProviderExecutionApi>,
    pub(in crate::first_native_runtime) provider: ProviderBinding,
    /// The pins of the plan the step was captured under.
    pub(in crate::first_native_runtime) pin_set: KernelPinSetId,
    /// The absolute position of the captured step.
    pub(in crate::first_native_runtime) position: u64,
    /// The inputs the captured step read, in the order a replay writes
    /// them: its token ids, then (a prefill) its logits row.
    pub(in crate::first_native_runtime) inputs: Vec<TensorResourceId>,
    /// The graph inputs the captured step read where the Provider holds them:
    /// each row's stores, in a pass of several sessions.
    pub(in crate::first_native_runtime) resident:
        BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    /// The logits the captured step wrote, and their shape.
    pub(in crate::first_native_runtime) logits: (TensorResourceId, Vec<u64>),
    /// The KV state the captured step left, its row counts at `position`.
    pub(in crate::first_native_runtime) layer_kv: LayerKvMap,
    pub(in crate::first_native_runtime) dispatch: KernelDispatchResult,
}
