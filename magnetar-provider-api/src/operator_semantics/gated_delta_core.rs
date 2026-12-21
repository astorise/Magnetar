//! Single-sequence f32 reference for Qwen3.5's gated-delta rule.
//!
//! This is only the recurrent attention core. The input projections, causal
//! convolution, gate projection, output normalization, model graph, and Runtime
//! management of recurrent state are separate and are not implemented here.

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::{error::Error, fmt};

const NORMALIZATION_EPSILON: f32 = 1e-6;
const MAX_ELEMENTS: usize = 67_108_864;

/// Which key head a value head reads, when there are more value heads than
/// key heads (`value_heads = key_heads * group`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ValueHeadOrder {
    /// Consecutive value heads share a key head: value head `v` reads key
    /// head `v / group`. The Hugging Face checkpoints' order, matching the
    /// repeat-interleave mapping in the upstream implementation.
    #[default]
    Grouped,
    /// The value heads repeat the key heads in turn: value head `v` reads
    /// key head `v % key_heads`. The order llama.cpp's converter writes (it
    /// reorders the value heads of every per-head tensor this way) and
    /// Strata reads.
    Tiled,
}

impl ValueHeadOrder {
    /// The value heads reading key head `key_head`, in increasing order.
    pub fn value_heads(
        self,
        key_head: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> impl Iterator<Item = usize> {
        let group = value_heads / key_heads;
        (0..group).map(move |copy| match self {
            Self::Grouped => key_head * group + copy,
            Self::Tiled => copy * key_heads + key_head,
        })
    }
}

/// Dimensions for a single sequence. Value heads share the key heads in the
/// given [`ValueHeadOrder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaDimensions {
    pub tokens: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub value_head_order: ValueHeadOrder,
}

/// All values use contiguous, row-major f32 storage.
pub struct DeltaInputs<'a> {
    /// Query/key shapes: [tokens, key_heads, key_dim].
    pub query: &'a [f32],
    pub key: &'a [f32],
    /// Value shape: [tokens, value_heads, value_dim].
    pub value: &'a [f32],
    /// Log decay and beta shapes: [tokens, value_heads].
    pub log_decay: &'a [f32],
    pub beta: &'a [f32],
    /// Optional initial state: [value_heads, key_dim, value_dim].
    pub initial_state: Option<&'a [f32]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaOutput {
    /// [tokens, value_heads, value_dim].
    pub values: Vec<f32>,
    /// [value_heads, key_dim, value_dim], suitable for a later chunk.
    pub state: Vec<f32>,
}

/// Runs `tasks` independent tasks, calling the closure once with each index
/// below `tasks`, and returns when every call has finished: a loop, or a
/// Provider's worker pool. The recurrence's value heads never read one
/// another, so any order and any overlap give the same values.
pub type TaskRunner<'a> = &'a (dyn Fn(usize, &(dyn Fn(usize) + Sync)) + Sync);

/// A [`TaskRunner`] that runs the tasks one after the other.
pub fn run_in_sequence(tasks: usize, task: &(dyn Fn(usize) + Sync)) {
    for index in 0..tasks {
        task(index);
    }
}

/// One value head's update for one token, in place on its `state`
/// (`[key_dim, value_dim]`, row-major) and writing the head's `value_dim`
/// outputs: the state decays, the key reads its memory, the delta rule
/// writes back the difference, and the query reads the new state. Every
/// column accumulates over the key rows in increasing order, as a column
/// by column scan does, so the values are the same bit for bit; the loops
/// run over contiguous rows, which the compiler turns into vector code.
/// `memory` and `result` are `value_dim` long scratch.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_head_step(
    state: &mut [f32],
    key: &[f32],
    query: &[f32],
    key_norm: f32,
    query_norm: f32,
    decay: f32,
    beta: f32,
    value: &[f32],
    out: &mut [f32],
    memory: &mut [f32],
    result: &mut [f32],
) {
    let value_dim = value.len();
    memory.fill(0.0);
    for (row, &key) in state.chunks_exact_mut(value_dim).zip(key) {
        let scaled = key * key_norm;
        for (cell, memory) in row.iter_mut().zip(memory.iter_mut()) {
            *cell *= decay;
            *memory += *cell * scaled;
        }
    }
    // The delta, kept in `memory`.
    for (memory, &value) in memory.iter_mut().zip(value) {
        *memory = (value - *memory) * beta;
    }
    result.fill(0.0);
    for ((row, &key), &query) in state.chunks_exact_mut(value_dim).zip(key).zip(query) {
        let (scaled_key, scaled_query) = (key * key_norm, query * query_norm);
        for ((cell, &delta), result) in row.iter_mut().zip(memory.iter()).zip(result.iter_mut()) {
            *cell += scaled_key * delta;
            *result += *cell * scaled_query;
        }
    }
    out.copy_from_slice(result);
}

/// Execute one nonempty chunk without mutating the caller's initial state,
/// its value heads run by `run`, which may spread them over threads: the
/// heads share no state, and each takes the tokens in order, so the values
/// equal a sequential run's bit for bit. Beta must be in [0, 1] and log
/// decay must be nonpositive.
pub fn gated_delta_f32_across(
    dims: DeltaDimensions,
    inputs: DeltaInputs<'_>,
    run: TaskRunner<'_>,
) -> Result<DeltaOutput, DeltaError> {
    fn count(parts: &[usize]) -> Option<usize> {
        parts.iter().try_fold(1usize, |total, &part| {
            total
                .checked_mul(part)
                .filter(|&size| part > 0 && size <= MAX_ELEMENTS)
        })
    }
    let qk_len = count(&[dims.tokens, dims.key_heads, dims.key_dim]);
    let value_len = count(&[dims.tokens, dims.value_heads, dims.value_dim]);
    let scalar_len = count(&[dims.tokens, dims.value_heads]);
    let state_len = count(&[dims.value_heads, dims.key_dim, dims.value_dim]);
    if dims.key_heads == 0
        || !dims.value_heads.is_multiple_of(dims.key_heads)
        || qk_len != Some(inputs.query.len())
        || qk_len != Some(inputs.key.len())
        || value_len != Some(inputs.value.len())
        || scalar_len != Some(inputs.log_decay.len())
        || scalar_len != Some(inputs.beta.len())
        || state_len.is_none()
        || inputs
            .initial_state
            .is_some_and(|state| state_len != Some(state.len()))
    {
        return Err(DeltaError::InvalidDimensions);
    }
    if inputs
        .query
        .iter()
        .chain(inputs.key)
        .chain(inputs.value)
        .chain(inputs.log_decay)
        .chain(inputs.beta)
        .any(|value| !value.is_finite())
    {
        return Err(DeltaError::NonFiniteValue);
    }
    if inputs.log_decay.iter().any(|&value| value > 0.0)
        || inputs
            .beta
            .iter()
            .any(|&value| !(0.0..=1.0).contains(&value))
    {
        return Err(DeltaError::InvalidGate);
    }
    // Zero: each head copies its own slice of the initial state, on its own
    // thread, and checks it is finite there (a scan of the whole state on
    // one thread was most of the recurrence's time at one token).
    let mut state = vec![0.0; state_len.expect("checked above")];
    let mut output = vec![0.0; value_len.expect("checked above")];
    let q_scale = (dims.key_dim as f32).sqrt().recip();
    let (key_dim, value_dim) = (dims.key_dim, dims.value_dim);
    let group = dims.value_heads / dims.key_heads;
    // Each value head owns its state and gathers its outputs; the locks are
    // never contended (a head is one task).
    let head_states: Vec<Mutex<&mut [f32]>> = state
        .chunks_mut(key_dim * value_dim)
        .map(Mutex::new)
        .collect();
    let head_outputs: Vec<Mutex<Vec<f32>>> = (0..dims.value_heads)
        .map(|_| Mutex::new(Vec::new()))
        .collect();
    let degenerate = AtomicBool::new(false);
    run(dims.value_heads, &|value_head| {
        let key_head = match dims.value_head_order {
            ValueHeadOrder::Grouped => value_head / group,
            ValueHeadOrder::Tiled => value_head % dims.key_heads,
        };
        let mut head_state = head_states[value_head].lock().unwrap();
        if let Some(initial) = inputs.initial_state {
            let source = &initial[value_head * key_dim * value_dim..][..key_dim * value_dim];
            if source.iter().any(|value| !value.is_finite()) {
                degenerate.store(true, Ordering::Relaxed);
                return;
            }
            head_state.copy_from_slice(source);
        }
        let mut head_output = vec![0.0; dims.tokens * value_dim];
        let (mut memory, mut result) = (vec![0.0; value_dim], vec![0.0; value_dim]);
        for token in 0..dims.tokens {
            let qk_start = (token * dims.key_heads + key_head) * key_dim;
            let query = &inputs.query[qk_start..qk_start + key_dim];
            let key = &inputs.key[qk_start..qk_start + key_dim];
            let norm = |row: &[f32]| {
                let sum: f32 = row.iter().map(|value| value * value).sum();
                (sum + NORMALIZATION_EPSILON).sqrt().recip()
            };
            let query_norm = norm(query) * q_scale;
            let key_norm = norm(key);
            if !query_norm.is_finite()
                || !key_norm.is_finite()
                || query_norm == 0.0
                || key_norm == 0.0
            {
                degenerate.store(true, Ordering::Relaxed);
                return;
            }
            let gate_index = token * dims.value_heads + value_head;
            let value_start = gate_index * value_dim;
            gated_delta_head_step(
                &mut head_state,
                key,
                query,
                key_norm,
                query_norm,
                inputs.log_decay[gate_index].exp(),
                inputs.beta[gate_index],
                &inputs.value[value_start..value_start + value_dim],
                &mut head_output[token * value_dim..(token + 1) * value_dim],
                &mut memory,
                &mut result,
            );
        }
        // The head's results are finite, checked where they are in cache.
        if head_output
            .iter()
            .chain(head_state.iter())
            .any(|value| !value.is_finite())
        {
            degenerate.store(true, Ordering::Relaxed);
            return;
        }
        *head_outputs[value_head].lock().unwrap() = head_output;
    });
    if degenerate.load(Ordering::Relaxed) {
        return Err(DeltaError::NonFiniteValue);
    }
    drop(head_states);
    for (value_head, head_output) in head_outputs.into_iter().enumerate() {
        let head_output = head_output.into_inner().unwrap();
        for (token, row) in head_output.chunks_exact(value_dim).enumerate() {
            let start = (token * dims.value_heads + value_head) * value_dim;
            output[start..start + value_dim].copy_from_slice(row);
        }
    }
    Ok(DeltaOutput {
        values: output,
        state,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaError {
    InvalidDimensions,
    InvalidGate,
    NonFiniteValue,
}

impl fmt::Display for DeltaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidDimensions => "invalid gated-delta dimensions",
            Self::InvalidGate => "invalid gated-delta beta or log decay",
            Self::NonFiniteValue => "non-finite gated-delta input or result",
        })
    }
}

impl Error for DeltaError {}
