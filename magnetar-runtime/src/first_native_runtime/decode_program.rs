//! Decode programs (`compile-decode-programs-at-load`): the Kernel
//! submissions of a decode step, recorded from two consecutive per-node steps
//! and replayed by the Runtime without building, selecting, validating and
//! dropping a dispatch plan for every node of every later step.
//!
//! Between two consecutive decode steps of a request, only a few things of a
//! submission change (measured on the tiny `qwen4_exp` checkpoints, which has
//! every kind of them):
//! - the integer attributes that advance with the position
//!   ([`STEP_ADVANCING_ATTRIBUTES`]: a RoPE's `position_offset`, an
//!   attention's `key_count`, a KV write's `row_offset`), by one;
//! - the resource a recurrent state input reads: the previous step's staged
//!   output, under a new generation;
//! - the resource a copy-based KV history reads (the cache's committed
//!   generation), and the row count of every KV resource, by one;
//! - the host rows a node reads from a row table, for the step's tokens.
//!
//! A [`DecodeProgram`] is built only when the two steps' submissions are the
//! same except for exactly these: the second step's, with a patch for each
//! difference, then replayed with the attributes, resources and shapes the
//! step at hand needs. Any other difference (another Kernel, an attribute
//! that is not a position, a shape that changed some other way, a host input
//! that no table explains) declines the program, and the request keeps
//! running per node: the per-node step stays the reference, and a program
//! only ever repeats what it did.

use super::*;
use std::cell::RefCell;

/// A resource a dispatch pre-admitted for an output, so that a replay can
/// admit it again when its size changes.
#[derive(Clone, Debug)]
pub(super) struct RecordedAdmission {
    pub(super) id: TensorResourceId,
    pub(super) placement: MemoryPlacement,
    pub(super) owner: MemoryAllocationOwner,
}

/// One Kernel submission of a step, as the Runtime made it.
#[derive(Clone)]
pub(super) struct RecordedSubmission {
    pub(super) operation_id: String,
    /// The implemented Operator's name, the ledger's label.
    pub(super) operator: String,
    /// The invocation, without its workspace.
    pub(super) invocation: KernelInvocation,
    /// The workspace the Kernel needs, allocated for each submission.
    pub(super) workspace_bytes: Option<u64>,
    /// The host values the dispatch wrote before submitting, by input index.
    pub(super) fresh: Vec<(usize, TensorResourceId, HostTensor)>,
    /// The outputs the dispatch pre-admitted.
    pub(super) admissions: Vec<RecordedAdmission>,
}

/// What a step did to the Provider's resources, in order.
#[derive(Clone)]
pub(super) enum RecordedEvent {
    Submission(Box<RecordedSubmission>),
    /// A Provider-side copy, the pending write of a KV history output.
    Copy {
        from: TensorResourceId,
        to: TensorResourceId,
        owner: MemoryAllocationOwner,
    },
}

#[derive(Default)]
struct Recorder {
    events: Vec<RecordedEvent>,
    admissions: Vec<RecordedAdmission>,
    unsupported: Option<String>,
}

thread_local! {
    // The step being recorded, on the thread that runs it: a step runs on
    // one thread from its first node to its last.
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Records every submission the thread makes while it lives.
pub(super) struct RecordingGuard {
    finished: bool,
}

impl RecordingGuard {
    pub(super) fn begin() -> Self {
        RECORDER.with(|recorder| *recorder.borrow_mut() = Some(Recorder::default()));
        Self { finished: false }
    }

    /// The events of the step, or why it cannot be a program's.
    pub(super) fn finish(mut self) -> Result<Vec<RecordedEvent>, String> {
        self.finished = true;
        let recorder = RECORDER.with(|recorder| recorder.borrow_mut().take());
        match recorder {
            Some(Recorder {
                unsupported: Some(reason),
                ..
            }) => Err(reason),
            Some(recorder) => Ok(recorder.events),
            None => Err("the recording was lost".into()),
        }
    }
}

impl Drop for RecordingGuard {
    fn drop(&mut self) {
        if !self.finished {
            RECORDER.with(|recorder| recorder.borrow_mut().take());
        }
    }
}

/// Whether this thread is recording a step.
pub(super) fn is_recording() -> bool {
    RECORDER.with(|recorder| recorder.borrow().is_some())
}

/// Notes the admission of an output a dispatch is about to write.
pub(super) fn note_admission(
    id: &TensorResourceId,
    placement: &MemoryPlacement,
    owner: &MemoryAllocationOwner,
) {
    RECORDER.with(|recorder| {
        if let Some(recorder) = recorder.borrow_mut().as_mut() {
            recorder.admissions.push(RecordedAdmission {
                id: id.clone(),
                placement: placement.clone(),
                owner: owner.clone(),
            });
        }
    });
}

/// Notes a step the program cannot repeat.
pub(super) fn note_unsupported(reason: impl Into<String>) {
    RECORDER.with(|recorder| {
        if let Some(recorder) = recorder.borrow_mut().as_mut() {
            recorder.unsupported.get_or_insert_with(|| reason.into());
        }
    });
}

/// Notes a completed submission.
pub(super) fn note_submission(
    operation_id: &str,
    operator: &str,
    invocation: &KernelInvocation,
    workspace_bytes: Option<u64>,
    fresh: Vec<(usize, TensorResourceId, HostTensor)>,
) {
    RECORDER.with(|recorder| {
        let mut recorder = recorder.borrow_mut();
        let Some(recorder) = recorder.as_mut() else {
            return;
        };
        let mut invocation = invocation.clone();
        invocation.workspace = None;
        let pending = std::mem::take(&mut recorder.admissions);
        let admissions = pending
            .into_iter()
            .filter(|admission| {
                invocation
                    .outputs
                    .iter()
                    .any(|output| output.resource.id == admission.id)
            })
            .collect();
        recorder
            .events
            .push(RecordedEvent::Submission(Box::new(RecordedSubmission {
                operation_id: operation_id.to_string(),
                operator: operator.to_string(),
                invocation,
                workspace_bytes,
                fresh,
                admissions,
            })));
    });
}

/// Notes a Provider-side copy a step made.
pub(super) fn note_copy(
    from: &TensorResourceId,
    to: &TensorResourceId,
    owner: &MemoryAllocationOwner,
) {
    RECORDER.with(|recorder| {
        if let Some(recorder) = recorder.borrow_mut().as_mut() {
            recorder.events.push(RecordedEvent::Copy {
                from: from.clone(),
                to: to.clone(),
                owner: owner.clone(),
            });
        }
    });
}

/// What a recorded step read from the Runtime's state, which a program's
/// patches name.
#[derive(Clone)]
pub(super) struct StepInputs {
    /// Each recurrent binding's input resource, in binding order.
    pub(super) state: Vec<TensorResourceId>,
    /// Each copy-based KV history's resource, by layer and role.
    pub(super) history: BTreeMap<(usize, u8), TensorResourceId>,
}

impl StepInputs {
    pub(super) fn of(
        runtime: &Runtime,
        cache: &KvCacheId,
        recurrent: &[GraphRecurrentStateBinding],
        layer_kv: &LayerKvMap,
    ) -> Option<Self> {
        let kv_cache = runtime.kv_cache(cache).ok()?;
        let state = recurrent
            .iter()
            .map(|binding| {
                kv_cache
                    .pending_recurrent_resources
                    .get(&binding.layout.resource_id)
                    .or_else(|| {
                        kv_cache
                            .recurrent_resources
                            .get(&binding.layout.resource_id)
                    })
                    .map(|stored| stored.resource.clone())
            })
            .collect::<Option<Vec<_>>>()?;
        let mut history = BTreeMap::new();
        for (layer, state) in layer_kv {
            history.insert((*layer, 0), state.k.clone());
            history.insert((*layer, 1), state.v.clone());
        }
        Some(Self { state, history })
    }
}

/// What a step's submissions were resolved against besides its request: a
/// program built under one basis is not replayed under another, since the
/// weights or the Kernels it names may no longer be the ones a per-node step
/// would use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProgramBasis {
    /// The Model Instance's mutation version.
    instance_revision: u64,
    /// The Kernel Registry's bound revision: a pin change keeps a program.
    registry_revision: u64,
    /// The pins of the step's plan.
    pin_set: KernelPinSetId,
}

impl ProgramBasis {
    fn of(
        runtime: &Runtime,
        instance: &ModelInstanceId,
        plan: &PreparedExecutionPlan,
    ) -> Result<Self, InferenceApiError> {
        Ok(Self {
            instance_revision: runtime
                .model_instance(instance)
                .map_err(InferenceApiError::from)?
                .definition
                .mutation_version,
            registry_revision: runtime.kernel_registry().bound_revision(),
            pin_set: plan.pin_set.id(),
        })
    }
}

/// A step run per node while its submissions were recorded.
pub(super) struct ObservedStep {
    pub(super) position: u64,
    pub(super) basis: ProgramBasis,
    pub(super) events: Vec<RecordedEvent>,
    pub(super) inputs: StepInputs,
    pub(super) layer_kv: LayerKvMap,
    pub(super) dispatch: KernelDispatchResult,
    pub(super) provider: ProviderBinding,
}

/// Which side of an invocation a patch changes.
#[derive(Clone, Copy, Debug)]
enum Side {
    Input,
    Output,
}

#[derive(Clone, Debug)]
enum Patch {
    /// An integer attribute that advances with the position: `base` at the
    /// program's position.
    Attribute { name: String, base: i64 },
    /// An input that reads a recurrent state: the binding's resource.
    State { input: usize, binding: usize },
    /// An input that reads a copy-based KV history: the layer's resource.
    History { input: usize, key: (usize, u8) },
    /// A KV resource's row count: `base` at the program's position.
    Rows { side: Side, index: usize, base: u64 },
}

struct ProgramSubmission {
    recorded: RecordedSubmission,
    patches: Vec<Patch>,
    /// Whether a node reads a row table: its host inputs come from the
    /// step's tokens.
    gathers: bool,
}

enum ProgramEvent {
    Submission(Box<ProgramSubmission>),
    Copy {
        from: TensorResourceId,
        to: TensorResourceId,
        owner: MemoryAllocationOwner,
    },
}

/// How a step's submissions are replayed.
pub(super) struct DecodeProgram {
    /// The position of the step the submissions come from.
    position: u64,
    basis: ProgramBasis,
    events: Vec<ProgramEvent>,
    recurrent: Vec<GraphRecurrentStateBinding>,
    recurrent_outputs: BTreeMap<TensorEdgeId, (TensorResourceId, Vec<u64>)>,
    layer_kv: LayerKvMap,
    dispatch: KernelDispatchResult,
    provider: ProviderBinding,
    logits: (TensorResourceId, Vec<u64>),
    executor: Arc<dyn ProviderExecutionApi>,
}

/// The host inputs a row table feeds, by operator and input index.
fn row_table_input(operator: &str, input: usize) -> bool {
    matches!(
        (operator, input),
        ("embedding", 0) | ("embedding", 1) | ("ngram-embedding", 2)
    )
}

fn dimension_zero(descriptor: &TensorDescriptor) -> Option<u64> {
    descriptor.shape.dimensions.first().copied()
}

impl DecodeProgram {
    /// The program of two consecutive steps `earlier` and `later`, or why
    /// there is none.
    pub(super) fn build(
        earlier: &ObservedStep,
        later: &ObservedStep,
        recurrent: &[GraphRecurrentStateBinding],
        executor: &Arc<dyn ProviderExecutionApi>,
    ) -> Result<Self, String> {
        if later.position != earlier.position + 1 {
            return Err("the steps are not consecutive".into());
        }
        if earlier.events.len() != later.events.len() {
            return Err(format!(
                "the steps do {} and {} things to the Provider",
                earlier.events.len(),
                later.events.len()
            ));
        }
        // A bounded history stops growing: its shapes would not follow the
        // position.
        if later.layer_kv.values().any(|layer| {
            layer.history_position.is_some()
                || layer
                    .history_schema
                    .as_ref()
                    .is_some_and(|schema| schema.iter().any(|entry| entry.2.is_some()))
        }) {
            return Err("the history is bounded".into());
        }
        let mut events = Vec::with_capacity(later.events.len());
        for (a, b) in earlier.events.iter().zip(&later.events) {
            events.push(match (a, b) {
                (RecordedEvent::Submission(a), RecordedEvent::Submission(b)) => {
                    ProgramEvent::Submission(Box::new(Self::build_submission(
                        a, b, earlier, later,
                    )?))
                }
                (
                    RecordedEvent::Copy { from, to, owner },
                    RecordedEvent::Copy {
                        from: later_from,
                        to: later_to,
                        owner: later_owner,
                    },
                ) if from == later_from && to == later_to && owner == later_owner => {
                    ProgramEvent::Copy {
                        from: from.clone(),
                        to: to.clone(),
                        owner: owner.clone(),
                    }
                }
                _ => return Err("a copy differs between the steps".into()),
            });
        }
        // What the program reads back is what its Kernels write.
        let produces = |resource: &TensorResourceId| {
            later.events.iter().any(|event| match event {
                RecordedEvent::Submission(submission) => submission
                    .invocation
                    .outputs
                    .iter()
                    .any(|output| output.resource.id == *resource),
                RecordedEvent::Copy { to, .. } => to == resource,
            })
        };
        let logits = graph_edge_resource_id("logits");
        if !produces(&logits) {
            return Err("no Kernel writes the logits".into());
        }
        let logits_shape = executor
            .resident_shape(&logits)
            .ok_or("the logits are not resident")?;
        let mut recurrent_outputs = BTreeMap::new();
        for binding in recurrent {
            let resource = graph_edge_resource_id(binding.output_edge.as_str());
            if !produces(&resource) {
                return Err(format!(
                    "no Kernel writes the recurrent output '{}'",
                    binding.output_edge
                ));
            }
            let shape = executor.resident_shape(&resource).ok_or_else(|| {
                format!(
                    "the recurrent output '{}' is not resident",
                    binding.output_edge
                )
            })?;
            recurrent_outputs.insert(binding.output_edge.clone(), (resource, shape));
        }
        Ok(Self {
            position: later.position,
            basis: later.basis,
            events,
            recurrent: recurrent.to_vec(),
            recurrent_outputs,
            layer_kv: later.layer_kv.clone(),
            dispatch: later.dispatch.clone(),
            provider: later.provider.clone(),
            logits: (logits, logits_shape),
            executor: executor.clone(),
        })
    }

    fn build_submission(
        a: &RecordedSubmission,
        b: &RecordedSubmission,
        earlier: &ObservedStep,
        later: &ObservedStep,
    ) -> Result<ProgramSubmission, String> {
        let label = &b.operation_id;
        let differ = |what: &str| format!("{label}: {what} differs between the steps");
        if a.operation_id != b.operation_id
            || a.operator != b.operator
            || a.workspace_bytes != b.workspace_bytes
            || a.invocation.inputs.len() != b.invocation.inputs.len()
            || a.invocation.outputs.len() != b.invocation.outputs.len()
            || a.invocation.attributes.len() != b.invocation.attributes.len()
        {
            return Err(differ("the node"));
        }
        let mut patches = Vec::new();
        // The later invocation with each patched difference undone: it must
        // then be the earlier one, so nothing else changed.
        let mut undone = b.invocation.clone();
        for (name, value) in &b.invocation.attributes {
            let Some(before) = a.invocation.attributes.get(name) else {
                return Err(differ(&format!("the attributes ({name})")));
            };
            if before == value {
                continue;
            }
            match (before, value) {
                (OperatorAttributeValue::Integer(x), OperatorAttributeValue::Integer(y))
                    if *y == x + 1 && STEP_ADVANCING_ATTRIBUTES.contains(&name.as_str()) =>
                {
                    patches.push(Patch::Attribute {
                        name: name.clone(),
                        base: *y,
                    });
                    undone.attributes.insert(name.clone(), before.clone());
                }
                _ => return Err(differ(&format!("the attribute '{name}'"))),
            }
        }
        for side in [Side::Input, Side::Output] {
            let (before, after, restored) = match side {
                Side::Input => (
                    &a.invocation.inputs,
                    &b.invocation.inputs,
                    &mut undone.inputs,
                ),
                Side::Output => (
                    &a.invocation.outputs,
                    &b.invocation.outputs,
                    &mut undone.outputs,
                ),
            };
            for (index, (x, y)) in before.iter().zip(after).enumerate() {
                let (x, y) = (&x.resource, &y.resource);
                if x.id != y.id {
                    let patch = match side {
                        Side::Input => Self::input_source(index, x, y, earlier, later),
                        Side::Output => None,
                    };
                    let Some(patch) = patch else {
                        return Err(differ(&format!("the resource '{}'", y.id)));
                    };
                    patches.push(patch);
                    restored[index].resource.id = x.id.clone();
                }
                if x.descriptor != y.descriptor {
                    let grows = matches!(
                        (dimension_zero(&x.descriptor), dimension_zero(&y.descriptor)),
                        (Some(before), Some(after)) if after == before + 1
                    ) && {
                        let mut grown = y.descriptor.clone();
                        grown.shape.dimensions[0] -= 1;
                        grown == x.descriptor
                    };
                    if !grows {
                        return Err(differ(&format!("the shape of '{}'", y.id)));
                    }
                    let base = dimension_zero(&y.descriptor).unwrap_or_default();
                    patches.push(Patch::Rows { side, index, base });
                    restored[index].resource.descriptor = x.descriptor.clone();
                }
            }
        }
        if undone != a.invocation {
            return Err(differ("the invocation"));
        }
        // Host inputs: the same values again, or rows of a row table.
        if a.fresh.len() != b.fresh.len() {
            return Err(differ("the host inputs"));
        }
        let mut gathers = false;
        for ((index_a, id_a, tensor_a), (index_b, id_b, tensor_b)) in a.fresh.iter().zip(&b.fresh) {
            if index_a != index_b || id_a != id_b || tensor_a.shape != tensor_b.shape {
                return Err(differ("the host inputs"));
            }
            if tensor_a != tensor_b {
                if !row_table_input(&b.operator, *index_b) {
                    return Err(differ(&format!("the host input '{id_b}'")));
                }
                gathers = true;
            }
        }
        // A host input a row table feeds may also repeat its values for a
        // step: it is a gathered input all the same.
        gathers |= b
            .fresh
            .iter()
            .any(|(index, _, _)| row_table_input(&b.operator, *index));
        Ok(ProgramSubmission {
            recorded: b.clone(),
            patches,
            gathers,
        })
    }

    /// What an input whose resource changed reads: a recurrent state or a
    /// KV history.
    fn input_source(
        index: usize,
        before: &TensorResourceDescriptor,
        after: &TensorResourceDescriptor,
        earlier: &ObservedStep,
        later: &ObservedStep,
    ) -> Option<Patch> {
        if let Some(binding) = later
            .inputs
            .state
            .iter()
            .position(|state| *state == after.id)
            && earlier.inputs.state.get(binding) == Some(&before.id)
        {
            return Some(Patch::State {
                input: index,
                binding,
            });
        }
        let key = later
            .inputs
            .history
            .iter()
            .find(|(_, id)| **id == after.id)
            .map(|(key, _)| *key)?;
        (earlier.inputs.history.get(&key) == Some(&before.id))
            .then_some(Patch::History { input: index, key })
    }

    /// The position of the step the program was built from.
    pub(super) fn position(&self) -> u64 {
        self.position
    }

    /// Whether any node reads a row table.
    fn gathers(&self) -> bool {
        self.events.iter().any(|event| match event {
            ProgramEvent::Submission(submission) => submission.gathers,
            ProgramEvent::Copy { .. } => false,
        })
    }
}

/// What a replay needs of the step at hand.
pub(super) struct ReplayStep<'a> {
    pub(super) cache: &'a KvCacheId,
    pub(super) model_instance: &'a ModelInstanceId,
    pub(super) graph: &'a ExecutionGraph,
    pub(super) kv_history: &'a LayerKvMap,
    pub(super) position: u64,
    pub(super) ids: HostTensor,
    pub(super) selecting: Option<&'a DeviceSelectionPlan<'a>>,
}

/// Replays `program` at `step.position`. `Ok(None)` when it cannot be
/// replayed any more: the step runs per node.
pub(super) fn replay(
    runtime: &mut Runtime,
    program: &mut DecodeProgram,
    step: ReplayStep<'_>,
) -> Result<Option<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>)>, InferenceApiError> {
    let Some(offset) = step.position.checked_sub(program.position) else {
        return Ok(None);
    };
    let executor = program.executor.clone();
    let replay_clock = runtime.phase_ledger().clock();
    // The step's inputs: its token, and the state it continues.
    let input_edge = TensorEdgeId::new("input.token_ids");
    let input_resource = TensorResourceId::new(input_edge.as_str());
    let mut initial = BTreeMap::from([(input_edge.clone(), step.ids.clone())]);
    let mut resident = BTreeMap::new();
    super::recurrent_state::bind_recurrent_inputs(
        runtime,
        step.cache,
        &program.recurrent,
        &mut initial,
        &mut resident,
    )?;
    // A state the cache does not hold is bound as zeros, written by the
    // per-node step.
    if initial.len() != 1 {
        trace_step_capture("decode program", "a recurrent state is not stored yet");
        return Ok(None);
    }
    let states: Vec<TensorResourceId> = program
        .recurrent
        .iter()
        .map(|binding| {
            resident
                .get(&binding.input_edge)
                .map(|(resource, _)| resource.clone())
        })
        .collect::<Option<_>>()
        .ok_or_else(|| InferenceApiError::GraphPlanningFailed {
            reason: "a recurrent state input is not bound".into(),
        })?;
    let row_gather = if program.gathers() {
        let row_tables = runtime
            .model_instance(step.model_instance)
            .map_err(InferenceApiError::from)?
            .definition
            .resource_bindings
            .row_tables
            .clone();
        let gather = super::row_gather::RowGather::plan(step.graph, &row_tables, |node, hash| {
            super::row_gather::step_tokens(node, hash, &initial, &resident, &executor)
        })?;
        if let Some(gather) = &gather {
            gather.prefetch();
        }
        gather
    } else {
        None
    };
    // Everything the replay needs is checked before the first Kernel runs: a
    // step that stops half way would have to run again per node. That its
    // Kernels are still active is the basis' check: a Kernel stops being
    // active only under a new bound revision of the registry.
    for event in &program.events {
        let ProgramEvent::Submission(submission) = event else {
            continue;
        };
        if submission.gathers
            && !row_gather.as_ref().is_some_and(|gather| {
                gather.reads(&ExecutionNodeId::new(
                    submission.recorded.operation_id.as_str(),
                ))
            })
        {
            trace_step_capture(
                "decode program",
                format!(
                    "'{}' reads no row table now",
                    submission.recorded.operation_id
                ),
            );
            return Ok(None);
        }
        for patch in &submission.patches {
            if let Patch::History { key, .. } = patch
                && !step.kv_history.contains_key(&key.0)
            {
                trace_step_capture("decode program", "a layer has no history");
                return Ok(None);
            }
        }
    }
    executor
        .write_tensor_value_admitted(
            runtime.memory_mut(),
            input_resource,
            TensorValue::Host(step.ids),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session(step.cache.to_string()),
        )
        .map_err(|error| InferenceApiError::ProviderTensorWriteFailed {
            reason: format!("failed to write the decode program's token ids: {error:?}"),
        })?;
    for event in &mut program.events {
        let submission = match event {
            ProgramEvent::Submission(submission) => submission,
            ProgramEvent::Copy { from, to, owner } => {
                let clock = runtime.phase_ledger().clock();
                executor
                    .copy_tensor_admitted(
                        runtime.memory_mut(),
                        from,
                        to.clone(),
                        MemoryAllocationClass::Tensor,
                        owner.clone(),
                    )
                    .map_err(|error| InferenceApiError::ProviderTensorWriteFailed {
                        reason: format!(
                            "decode program: cannot copy '{from}' to '{to}': {error:?}"
                        ),
                    })?;
                runtime
                    .phase_ledger_mut()
                    .record(clock, StepPhase::KvPendingWrite);
                continue;
            }
        };
        // Patch the invocation in place.
        for patch in &submission.patches {
            match patch {
                Patch::Attribute { name, base } => {
                    if let Some(value) = submission.recorded.invocation.attributes.get_mut(name) {
                        *value = OperatorAttributeValue::Integer(base + offset as i64);
                    }
                }
                Patch::State { input, binding } => {
                    submission.recorded.invocation.inputs[*input].resource.id =
                        states[*binding].clone();
                }
                Patch::History { input, key } => {
                    let Some(layer) = step.kv_history.get(&key.0) else {
                        continue;
                    };
                    submission.recorded.invocation.inputs[*input].resource.id = if key.1 == 0 {
                        layer.k.clone()
                    } else {
                        layer.v.clone()
                    };
                }
                Patch::Rows { side, index, base } => {
                    let resources = match side {
                        Side::Input => &mut submission.recorded.invocation.inputs,
                        Side::Output => &mut submission.recorded.invocation.outputs,
                    };
                    if let Some(rows) = resources[*index]
                        .resource
                        .descriptor
                        .shape
                        .dimensions
                        .first_mut()
                    {
                        *rows = base + offset;
                    }
                }
            }
        }
        // Outputs whose size changed are admitted again, at their new size.
        for patch in &submission.patches {
            if let Patch::Rows {
                side: Side::Output,
                index,
                ..
            } = patch
            {
                let resource = &submission.recorded.invocation.outputs[*index].resource;
                if let Some(admission) = submission
                    .recorded
                    .admissions
                    .iter()
                    .find(|admission| admission.id == resource.id)
                {
                    runtime
                        .memory_mut()
                        .admit_kernel_output(
                            admission.id.clone(),
                            &resource.descriptor,
                            admission.placement.clone(),
                            admission.owner.clone(),
                            ResourceAffinity::new(FallbackClass::Transparent),
                        )
                        .map_err(|error| InferenceApiError::MemoryAdmissionFailed {
                            reason: format!(
                                "cannot admit '{}' for the decode program: {error:?}",
                                admission.id
                            ),
                        })?;
                }
            }
        }
        let operation = ExecutionNodeId::new(submission.recorded.operation_id.as_str());
        for (input, id, tensor) in &submission.recorded.fresh {
            let tensor = match (
                &row_gather,
                row_table_input(&submission.recorded.operator, *input),
            ) {
                (Some(gather), true) => match (submission.recorded.operator.as_str(), *input) {
                    ("embedding", 0) => gather.gathered_ids(&operation)?,
                    _ => gather.gather(&operation)?,
                },
                _ => tensor.clone(),
            };
            executor.write_tensor(id.clone(), tensor).map_err(|error| {
                InferenceApiError::ProviderTensorWriteFailed {
                    reason: error.to_string(),
                }
            })?;
        }
        let execute_clock = runtime.phase_ledger().clock();
        let (registry, memory, phases) = runtime.kernel_registry_memory_and_phases_mut();
        let Some(advertisement) =
            registry.active_advertisement(&submission.recorded.invocation.kernel)
        else {
            return Err(InferenceApiError::KernelUnavailable {
                reason: format!(
                    "decode program: the Kernel of '{}' is no longer active",
                    submission.recorded.operation_id
                ),
            });
        };
        let operator_spec = shared_initial_operator_catalog()
            .get(&advertisement.implemented_operator)
            .map_err(|error| InferenceApiError::KernelUnavailable {
                reason: error.to_string(),
            })?;
        let workspace =
            match submission.recorded.workspace_bytes {
                Some(bytes) => Some(executor.allocate_workspace(memory, bytes).map_err(
                    |error| InferenceApiError::MemoryAdmissionFailed {
                        reason: error.to_string(),
                    },
                )?),
                None => None,
            };
        submission.recorded.invocation.workspace = workspace;
        let submitted = executor.submit_kernel(
            advertisement,
            operator_spec,
            &submission.recorded.invocation,
            memory,
        );
        if let Some(workspace) = workspace {
            let _ = memory.release(workspace);
        }
        submission.recorded.invocation.workspace = None;
        let handle = submitted.map_err(|error| InferenceApiError::ProviderUnavailable {
            reason: format!(
                "decode program: {} could not be submitted: {error}",
                submission.recorded.operation_id
            ),
        })?;
        let result = executor.complete_kernel(&handle).map_err(|error| {
            InferenceApiError::ProviderUnavailable {
                reason: format!(
                    "decode program: {} could not be completed: {error}",
                    submission.recorded.operation_id
                ),
            }
        })?;
        phases.record_operator(
            execute_clock,
            StepPhase::KernelExecute,
            &submission.recorded.operator,
        );
        if result.status != KernelResultStatus::Succeeded {
            return Err(InferenceApiError::ProviderUnavailable {
                reason: format!(
                    "decode program: {} failed: {:?}",
                    submission.recorded.operation_id, result.error
                ),
            });
        }
    }
    runtime
        .phase_ledger_mut()
        .record(replay_clock, StepPhase::StepReplay);
    let mut layer_kv = program.layer_kv.clone();
    for layer in layer_kv.values_mut() {
        if let Some(rows) = layer.rows {
            layer.rows = Some(rows + offset);
        }
    }
    let materialize_clock = runtime.phase_ledger().clock();
    let (logits_resource, logits_shape) = &program.logits;
    let last_row = logits_shape
        .first()
        .map_or(0, |rows| rows.saturating_sub(1));
    let selected = step
        .selecting
        .and_then(|plan| plan.select(&*executor, logits_resource, last_row));
    let bindings = match selected {
        Some(_) => BTreeMap::new(),
        None => materialize_first_native_graph_bindings(
            &*executor,
            &BTreeMap::from([(TensorEdgeId::new("logits"), program.logits.clone())]),
        )?,
    };
    runtime
        .phase_ledger_mut()
        .record(materialize_clock, StepPhase::OutputMaterialize);
    // The state the step produced becomes the cache's pending state, last, as
    // on the per-node path: a step that failed before this left nothing a
    // retry would read as its input.
    super::recurrent_state::stage_recurrent_outputs(
        runtime,
        &executor,
        step.cache,
        &program.recurrent,
        &program.recurrent_outputs,
    )?;
    Ok(Some((
        (
            program.dispatch.clone(),
            bindings,
            layer_kv,
            program.provider.clone(),
        ),
        selected,
    )))
}

/// Where a request is on its way to a decode program.
pub(super) enum ProgramSlot {
    /// Running per node, recording the steps: the previous one, once there
    /// is one, to build a program from the next.
    Observing(Option<Box<ObservedStep>>),
    Ready(Box<DecodeProgram>),
    /// No program for this request: it runs per node.
    Declined,
}

impl ProgramSlot {
    /// The pin set the slot's steps were made under.
    pub(super) fn pin_set(&self) -> Option<KernelPinSetId> {
        match self {
            Self::Ready(program) => Some(program.basis.pin_set),
            Self::Observing(observed) => observed.as_ref().map(|step| step.basis.pin_set),
            Self::Declined => None,
        }
    }
}

impl Default for ProgramSlot {
    fn default() -> Self {
        Self::Observing(None)
    }
}

impl E2eRuntimeModelExecutionEngine {
    /// One decode step of a request that keeps its KV history by copy: its
    /// program's replay, or the per-node step that records it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_programmed_decode_step(
        &self,
        runtime: &mut Runtime,
        request: &GenerationRequest,
        kv_state: &FirstNativeExecutionKvState,
        execution_plan: &mut PreparedExecutionPlan,
        graphs: &CachedGraphs,
        model_instance: &ModelInstanceId,
        ids_tensor: HostTensor,
        absolute_position: u64,
        node_events: &mut Vec<PerNodeCausalEvent>,
        kv_stores: Option<KvStoreSpec>,
        selecting: Option<&DeviceSelectionPlan<'_>>,
    ) -> Result<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>), InferenceApiError> {
        let key = Self::kv_state_key(request);
        let basis = ProgramBasis::of(runtime, model_instance, execution_plan)?;
        let mut observed = match self.step_replay.take_program(&key) {
            // This step runs per node and observes again.
            ProgramSlot::Ready(program) if program.basis != basis => {
                trace_step_capture(
                    "decode program",
                    "the Model Instance or the Kernel Registry changed",
                );
                self.step_replay
                    .count_program(|stats| stats.invalidated += 1);
                None
            }
            ProgramSlot::Ready(mut program) => {
                let replayed = replay(
                    runtime,
                    &mut program,
                    ReplayStep {
                        cache: &kv_state.cache,
                        model_instance,
                        graph: &graphs.decode,
                        kv_history: &kv_state.layer_kv,
                        position: absolute_position,
                        ids: ids_tensor.clone(),
                        selecting,
                    },
                );
                match replayed {
                    Ok(Some(output)) => {
                        self.step_replay.count_program(|stats| stats.replayed += 1);
                        self.step_replay
                            .put_program(key, ProgramSlot::Ready(program));
                        return Ok(output);
                    }
                    // This step runs per node and observes again.
                    Ok(None) => {
                        self.step_replay
                            .count_program(|stats| stats.invalidated += 1);
                        None
                    }
                    // A Provider or memory error is the step's error, as when
                    // the per-node step meets it: the program submits the same
                    // Kernels with the same admissions, and running the step
                    // again here would repeat a cancelled or failing one. The
                    // program is dropped; a retry of the step observes again.
                    Err(error) => return Err(error),
                }
            }
            ProgramSlot::Declined => {
                self.step_replay.put_program(key, ProgramSlot::Declined);
                return self.run_decode_step_per_node(
                    runtime,
                    kv_state,
                    execution_plan,
                    graphs,
                    model_instance,
                    ids_tensor,
                    absolute_position,
                    node_events,
                    kv_stores,
                );
            }
            ProgramSlot::Observing(previous) => previous,
        };
        let recurrent = super::recurrent_state::recurrent_bindings(&graphs.decode)?;
        let inputs = StepInputs::of(runtime, &kv_state.cache, &recurrent, &kv_state.layer_kv);
        let recording = RecordingGuard::begin();
        let output = self.run_decode_step_per_node(
            runtime,
            kv_state,
            execution_plan,
            graphs,
            model_instance,
            ids_tensor,
            absolute_position,
            node_events,
            kv_stores,
        )?;
        let events = recording.finish();
        let (dispatch, _, layer_kv, provider) = &output.0;
        let current = match (events, inputs) {
            (Ok(events), Some(inputs)) => Ok(Box::new(ObservedStep {
                position: absolute_position,
                basis,
                events,
                inputs,
                layer_kv: layer_kv.clone(),
                dispatch: dispatch.clone(),
                provider: provider.clone(),
            })),
            (Err(reason), _) => Err(reason),
            (Ok(_), None) => Err("the state a step reads is not stored".to_string()),
        };
        let slot = match (current, observed.take()) {
            (Ok(current), Some(previous))
                if current.position == previous.position + 1 && current.basis == previous.basis =>
            {
                match resolve_kernel_execution_provider(runtime, &current.provider).and_then(
                    |executor| {
                        DecodeProgram::build(&previous, &current, &recurrent, &executor)
                            .map_err(|reason| InferenceApiError::GraphPlanningFailed { reason })
                    },
                ) {
                    Ok(program) => {
                        self.step_replay.count_program(|stats| stats.built += 1);
                        trace_step_capture(
                            "decode program",
                            format!("built at position {}", program.position()),
                        );
                        ProgramSlot::Ready(Box::new(program))
                    }
                    Err(error) => {
                        let reason = match error {
                            InferenceApiError::GraphPlanningFailed { reason } => reason,
                            other => format!("{other:?}"),
                        };
                        self.decline_program(reason)
                    }
                }
            }
            (Ok(current), _) => ProgramSlot::Observing(Some(current)),
            (Err(reason), _) => self.decline_program(reason),
        };
        self.step_replay.put_program(key, slot);
        Ok(output)
    }

    fn decline_program(&self, reason: String) -> ProgramSlot {
        trace_step_capture("decode program declined", &reason);
        self.step_replay.count_program(|stats| {
            stats.declined += 1;
            stats.last_decline = Some(reason);
        });
        ProgramSlot::Declined
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_step_per_node(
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
    ) -> Result<(FirstNativeGraphExecutionOutput, Option<DeviceSelection>), InferenceApiError> {
        execute_first_native_graph_namespaced(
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
            None,
            true,
        )
        .map(|output| (output, None))
    }
}

#[cfg(test)]
mod tests;
