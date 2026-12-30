//! Unit tests for the Reference CPU numeric kernels.
//!
//! Kept in its own file so coverage tooling classifies it as test source
//! rather than Runtime implementation source.
//!
//! `matmul` and `attention` were restructured for the sake of allocation and
//! cache behaviour. This Provider is the oracle other Providers are validated
//! against, so "faster" is only acceptable if it is also *bit-identical*.
//! These tests compare each kernel against the straightforward form it
//! replaced and require exact equality, not approximate.

use super::*;
use crate::e2e_conformance::*;
use crate::inference_api::*;
use crate::memory::*;
use crate::model_instance::*;
use crate::runtime::*;
use crate::tests::*;
use std::sync::Arc;

use crate::affinity::ProviderPressureLevel;
use crate::affinity::{CapabilityBinding, ExecutionContextId, ProviderBinding};
use crate::capability::CapabilityId;
use crate::compute::{
    COMPUTE_CAPABILITY_ID, COMPUTE_CAPABILITY_VERSION, ComputeGraphId, DTypeDescriptor,
    ShapeDescriptor, TensorDescriptor, TensorResourceDescriptor, TensorResourceId,
};
use crate::kernel::KernelCancellationSupport;
use crate::kernel::{
    KernelAdvertisement, KernelError, KernelInvocation, KernelInvocationId, KernelMemoryClass,
    KernelResource, KernelResultStatus,
};
use crate::kernel_registry::validate_kernel_advertisement;
use crate::memory::{MemoryManager, MemoryManagerConfig};
use crate::operator::TensorLayoutKind;
use crate::operator::{OperatorAttributeValue, TensorRole, initial_operator_catalog};
use crate::planning::{
    ComputeExecutionClassification, ComputeExecutionPlan, ExecutionPlanId, MemoryPlan,
};
use crate::provider::Provider;
use crate::provider::ProviderExecutionApi;
use crate::resolution::ResolutionPolicyId;
use crate::scheduler::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionRequest,
    ScheduledOperationId, SchedulingState,
};
use crate::tensor::ReferenceCpuErrorCode;
use crate::trace_id::TraceId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn value(&mut self) -> f32 {
        (self.next_u64() % 2001) as f32 / 100.0 - 10.0
    }

    fn tensor(&mut self, rows: u64, cols: u64) -> HostTensor {
        let data = (0..rows * cols).map(|_| self.value()).collect::<Vec<_>>();
        HostTensor::new([rows, cols], data).unwrap()
    }
}

/// The triple loop `matmul` replaced: per-element indexing with the transpose
/// branch inside the innermost loop.
fn reference_matmul(
    a: &HostTensor,
    b: &HostTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> Vec<f32> {
    let (a_rows, a_cols) = a.rows_cols().unwrap();
    let (b_rows, b_cols) = b.rows_cols().unwrap();
    let (m, k) = if transpose_a {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let (_, n) = if transpose_b {
        (b_cols, b_rows)
    } else {
        (b_rows, b_cols)
    };
    let (m, k, n) = (m as usize, k as usize, n as usize);
    let a_at = |row: usize, col: usize| -> f32 {
        if transpose_a {
            a.data[col * (a_cols as usize) + row]
        } else {
            a.data[row * (a_cols as usize) + col]
        }
    };
    let b_at = |row: usize, col: usize| -> f32 {
        if transpose_b {
            b.data[col * (b_cols as usize) + row]
        } else {
            b.data[row * (b_cols as usize) + col]
        }
    };
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut accumulator = 0.0_f32;
            for inner in 0..k {
                accumulator += a_at(row, inner) * b_at(inner, col);
            }
            out[row * n + col] = accumulator;
        }
    }
    out
}

#[test]
fn matmul_is_bit_identical_to_the_straightforward_form() {
    let mut rng = Rng(0x513d);
    for transpose_a in [false, true] {
        for transpose_b in [false, true] {
            for trial in 0..40_u64 {
                let m = 1 + trial % 7;
                let k = 1 + (trial / 2) % 6;
                let n = 1 + (trial / 3) % 5;
                let a = if transpose_a {
                    rng.tensor(k, m)
                } else {
                    rng.tensor(m, k)
                };
                let b = if transpose_b {
                    rng.tensor(n, k)
                } else {
                    rng.tensor(k, n)
                };

                let expected = reference_matmul(&a, &b, transpose_a, transpose_b);
                let actual = matmul(&a, &b, transpose_a, transpose_b).unwrap();

                assert_eq!(
                    actual.data, expected,
                    "m {m} k {k} n {n} ta {transpose_a} tb {transpose_b}"
                );
            }
        }
    }
}

#[test]
fn matmul_propagates_non_finite_values_rather_than_skipping_zeros() {
    // 0.0 * NaN is NaN. A zero-skip optimization would silently drop it, so a
    // zero row in `a` against a NaN column in `b` must still yield NaN.
    let a = HostTensor::new([1, 2], [0.0, 0.0]).unwrap();
    let b = HostTensor::new([2, 1], [f32::NAN, 1.0]).unwrap();
    assert!(matmul(&a, &b, false, false).unwrap().data[0].is_nan());

    let b_infinite = HostTensor::new([2, 1], [f32::INFINITY, 1.0]).unwrap();
    assert!(
        matmul(&a, &b_infinite, false, false).unwrap().data[0].is_nan(),
        "0.0 * inf must be NaN"
    );
}

/// The `attention` body before the scratch buffers were hoisted.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: u64,
    window_size: Option<u64>,
    causal: bool,
) -> Vec<f32> {
    let (seq_len, q_model_dim) = q.rows_cols().unwrap();
    let (_, kv_model_dim) = k.rows_cols().unwrap();
    let group_size = (head_count / kv_head_count) as usize;
    let seq_len = seq_len as usize;
    let q_model_dim = q_model_dim as usize;
    let kv_model_dim = kv_model_dim as usize;
    let head_dimension = head_dimension as usize;
    let scale = 1.0 / (head_dimension as f32).sqrt();
    let mut out = vec![0.0_f32; seq_len * q_model_dim];
    for head in 0..head_count as usize {
        let kv_head = head / group_size;
        let q_offset = head * head_dimension;
        let kv_offset = kv_head * head_dimension;
        for query_index in 0..seq_len {
            let key_upper = if causal { query_index + 1 } else { seq_len };
            let key_lower = window_size
                .map(|window| query_index.saturating_sub((window as usize).saturating_sub(1)))
                .unwrap_or(0)
                .min(key_upper);
            let mut scores = vec![f32::NEG_INFINITY; seq_len];
            for (key_index, score) in scores
                .iter_mut()
                .enumerate()
                .take(key_upper)
                .skip(key_lower)
            {
                let mut dot = 0.0_f32;
                for dim in 0..head_dimension {
                    dot += q.data[query_index * q_model_dim + q_offset + dim]
                        * k.data[key_index * kv_model_dim + kv_offset + dim];
                }
                *score = dot * scale;
            }
            let max = scores[key_lower..key_upper]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let exponentials = scores[key_lower..key_upper]
                .iter()
                .map(|value| (value - max).exp())
                .collect::<Vec<_>>();
            let sum: f32 = exponentials.iter().sum();
            for dim in 0..head_dimension {
                let mut accumulator = 0.0_f32;
                for (offset, weight) in exponentials.iter().enumerate() {
                    let key_index = key_lower + offset;
                    accumulator +=
                        (weight / sum) * v.data[key_index * kv_model_dim + kv_offset + dim];
                }
                out[query_index * q_model_dim + q_offset + dim] = accumulator;
            }
        }
    }
    out
}

#[test]
fn attention_is_bit_identical_to_the_straightforward_form() {
    let mut rng = Rng(0xa77e);
    let shapes = [
        // (head_count, kv_head_count, head_dimension)
        (1_u64, 1_u64, 1_u64),
        (1, 1, 4),
        (2, 1, 3),
        (4, 2, 2),
        (3, 3, 5),
    ];
    for (head_count, kv_head_count, head_dimension) in shapes {
        for seq_len in 1..=6_u64 {
            for causal in [false, true] {
                // A window is only defined for causal attention.
                let windows: &[Option<u64>] = if causal {
                    &[None, Some(1), Some(2), Some(4)]
                } else {
                    &[None]
                };
                for window_size in windows {
                    let q = rng.tensor(seq_len, head_count * head_dimension);
                    let k = rng.tensor(seq_len, kv_head_count * head_dimension);
                    let v = rng.tensor(seq_len, kv_head_count * head_dimension);

                    let expected = reference_attention(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        kv_head_count,
                        *window_size,
                        causal,
                    );
                    let actual = attention(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        Some(kv_head_count),
                        *window_size,
                        causal,
                    )
                    .unwrap();

                    assert_eq!(
                        actual.data, expected,
                        "heads {head_count}/{kv_head_count} dim {head_dimension} seq {seq_len} causal {causal} window {window_size:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn attention_scratch_reuse_does_not_leak_between_queries() {
    // The scratch buffers are shared across every (head, query) pair now. A
    // stale tail from a wider earlier window would corrupt a later, narrower
    // one, so walk windows from wide to narrow within one call.
    let mut rng = Rng(0x5c47);
    let q = rng.tensor(6, 4);
    let k = rng.tensor(6, 4);
    let v = rng.tensor(6, 4);

    let expected = reference_attention(&q, &k, &v, 2, 2, 2, Some(3), true);
    let actual = attention(&q, &k, &v, 2, 2, Some(2), Some(3), true).unwrap();

    assert_eq!(actual.data, expected);
}

// ---------------------------------------------------------------------------
// Incremental decode
// ---------------------------------------------------------------------------

/// A decode step against a populated cache must produce exactly what the full
/// prefill produces for that position.
///
/// This is the property incremental decoding rests on, and the one the kernels
/// could not express before: `attention` required the query and key sequences
/// to be the same length, so a single new token against N cached keys was
/// rejected outright.
#[test]
fn attention_decode_step_matches_the_corresponding_prefill_row() {
    let mut rng = Rng(0xdec0);
    for (head_count, kv_head_count, head_dimension) in [(1_u64, 1_u64, 2_u64), (4, 2, 3)] {
        for total_len in 1..=6_u64 {
            let k = rng.tensor(total_len, kv_head_count * head_dimension);
            let v = rng.tensor(total_len, kv_head_count * head_dimension);
            let q_full = rng.tensor(total_len, head_count * head_dimension);

            let prefill = attention(
                &q_full,
                &k,
                &v,
                head_count,
                head_dimension,
                Some(kv_head_count),
                None,
                true,
            )
            .unwrap();

            // The last row of the prefill is the same computation a decode
            // step performs for that token.
            let width = (head_count * head_dimension) as usize;
            let last = (total_len as usize - 1) * width;
            let expected = &prefill.data[last..last + width];

            let q_step = HostTensor::new(
                [1, head_count * head_dimension],
                &q_full.data[last..last + width],
            )
            .unwrap();
            let decode = attention(
                &q_step,
                &k,
                &v,
                head_count,
                head_dimension,
                Some(kv_head_count),
                None,
                true,
            )
            .unwrap();

            assert_eq!(
                decode.data, expected,
                "heads {head_count}/{kv_head_count} dim {head_dimension} len {total_len}"
            );
        }
    }
}

/// The sliding window must be measured from the query's absolute position, not
/// from its index within the (length-1) decode query.
#[test]
fn attention_decode_step_windows_from_the_absolute_position() {
    let mut rng = Rng(0x1d05);
    let total_len = 6_u64;
    let k = rng.tensor(total_len, 2);
    let v = rng.tensor(total_len, 2);
    let q_full = rng.tensor(total_len, 2);

    for window in [1_u64, 2, 3] {
        let prefill = attention(&q_full, &k, &v, 1, 2, Some(1), Some(window), true).unwrap();
        let last = (total_len as usize - 1) * 2;
        let expected = &prefill.data[last..last + 2];

        let q_step = HostTensor::new([1, 2], &q_full.data[last..last + 2]).unwrap();
        let decode = attention(&q_step, &k, &v, 1, 2, Some(1), Some(window), true).unwrap();

        assert_eq!(decode.data, expected, "window {window}");
    }
}

#[test]
fn attention_rejects_more_queries_than_cached_keys() {
    let mut rng = Rng(11);
    let q = rng.tensor(3, 2);
    let k = rng.tensor(2, 2);
    let v = rng.tensor(2, 2);
    let error = attention(&q, &k, &v, 1, 2, Some(1), None, true)
        .expect_err("more queries than keys must be rejected");
    assert_eq!(error.code, ReferenceCpuErrorCode::ShapeUnsupported);
}

/// RoPE for a decode step must rotate by the token's absolute position, which
/// is what the offset carries. Without it, every generated token would be
/// rotated as if it were the first.
#[test]
fn rope_offset_matches_the_corresponding_prefill_row() {
    let mut rng = Rng(0x0ffe);
    let rows = 5_u64;
    let cols = 4_u64;
    let full = rng.tensor(rows, cols);

    let prefill = rope(&full, 10000.0, 1.0, cols, 0, 1).unwrap();

    for row in 0..rows as usize {
        let start = row * cols as usize;
        let single = HostTensor::new([1, cols], &full.data[start..start + cols as usize]).unwrap();
        let stepped = rope(&single, 10000.0, 1.0, cols, row as u64, 1).unwrap();

        assert_eq!(
            stepped.data,
            &prefill.data[start..start + cols as usize],
            "row {row}"
        );
    }
}

#[test]
fn rope_offset_zero_is_the_previous_behaviour() {
    let mut rng = Rng(0x0ff0);
    let input = rng.tensor(4, 4);
    let rotated = rope(&input, 10000.0, 1.0, 4, 0, 1).unwrap();
    // Position 0 leaves the first row untouched, as before the offset existed.
    assert_eq!(rotated.data[..4], input.data[..4]);
}

/// `make-first-native-cuda-hot-path-device-resident` task 3.5 (in-crate
/// mirror of `providers/cpu`'s own test): a multi-head call (`head_count >
/// 1`, `dimension == head_width`) must rotate each head's column block
/// exactly as if that block had been sliced out and rotated on its own
/// with `head_count = 1`. This is the in-crate `reference_cpu.rs` copy of
/// `rope` -- the one `first_native_runtime.rs`'s own dispatch actually
/// runs through -- independently verified from `providers/cpu`'s copy.
#[test]
fn rope_multi_head_matches_independent_single_head_slices() {
    let mut rng = Rng(0x0fe1);
    let rows = 3_u64;
    let head_count = 4_u64;
    let head_width = 2_u64;
    let cols = head_count * head_width;
    let input = rng.tensor(rows, cols);

    let multi_head = rope(&input, 10000.0, 1.0, head_width, 5, head_count).unwrap();

    for head in 0..head_count as usize {
        let mut slice_data = Vec::with_capacity((rows * head_width) as usize);
        for row in 0..rows as usize {
            let start = row * cols as usize + head * head_width as usize;
            slice_data.extend_from_slice(&input.data[start..start + head_width as usize]);
        }
        let slice = HostTensor::new([rows, head_width], slice_data).unwrap();
        let single_head = rope(&slice, 10000.0, 1.0, head_width, 5, 1).unwrap();

        for row in 0..rows as usize {
            let multi_start = row * cols as usize + head * head_width as usize;
            let single_start = row * head_width as usize;
            assert_eq!(
                multi_head.data[multi_start..multi_start + head_width as usize],
                single_head.data[single_start..single_start + head_width as usize],
                "head {head}, row {row}"
            );
        }
    }
}

/// Partial RoPE (`dimension < head_width`): only the first `dimension`
/// columns of each head's block rotate; the remainder is preserved
/// unchanged, not zeroed.
#[test]
fn rope_partial_rotation_preserves_the_untouched_tail() {
    let mut rng = Rng(0x0fe2);
    let rows = 2_u64;
    let head_count = 2_u64;
    let head_width = 4_u64;
    let dimension = 2_u64;
    let cols = head_count * head_width;
    let input = rng.tensor(rows, cols);

    let rotated = rope(&input, 10000.0, 1.0, dimension, 0, head_count).unwrap();

    for row in 0..rows as usize {
        for head in 0..head_count as usize {
            let block_start = row * cols as usize + head * head_width as usize;
            let tail_start = block_start + dimension as usize;
            let tail_end = block_start + head_width as usize;
            assert_eq!(
                rotated.data[tail_start..tail_end],
                input.data[tail_start..tail_end],
                "head {head}, row {row}: untouched tail must be preserved, not zeroed"
            );
        }
    }
}

/// GQA-shaped independence: two RoPE calls with different `head_count`
/// (as Q and K would have under grouped-query attention) each derive
/// their own `head_width` from their own `cols`/`head_count`.
#[test]
fn rope_head_count_is_independent_per_call_matching_gqa_shapes() {
    let mut rng = Rng(0x0fe3);
    let rows = 2_u64;
    let head_width = 2_u64;
    let q_head_count = 4_u64;
    let kv_head_count = 2_u64;

    for head_count in [q_head_count, kv_head_count] {
        let cols = head_count * head_width;
        let input = rng.tensor(rows, cols);
        let multi_head = rope(&input, 10000.0, 1.0, head_width, 3, head_count).unwrap();
        for head in 0..head_count as usize {
            let mut slice_data = Vec::with_capacity((rows * head_width) as usize);
            for row in 0..rows as usize {
                let start = row * cols as usize + head * head_width as usize;
                slice_data.extend_from_slice(&input.data[start..start + head_width as usize]);
            }
            let slice = HostTensor::new([rows, head_width], slice_data).unwrap();
            let single_head = rope(&slice, 10000.0, 1.0, head_width, 3, 1).unwrap();
            for row in 0..rows as usize {
                let multi_start = row * cols as usize + head * head_width as usize;
                let single_start = row * head_width as usize;
                assert_eq!(
                    multi_head.data[multi_start..multi_start + head_width as usize],
                    single_head.data[single_start..single_start + head_width as usize],
                    "head_count {head_count}, head {head}, row {row}"
                );
            }
        }
    }
}

#[test]
fn rope_rejects_head_count_that_does_not_evenly_divide_cols() {
    let mut rng = Rng(0x0fe4);
    let input = rng.tensor(2, 6);
    let result = rope(&input, 10000.0, 1.0, 2, 0, 4);
    assert!(
        result.is_err(),
        "6 columns does not divide evenly into 4 heads"
    );
}

#[test]
fn rope_rejects_dimension_larger_than_head_width() {
    let mut rng = Rng(0x0fe5);
    let input = rng.tensor(2, 8);
    let result = rope(&input, 10000.0, 1.0, 6, 0, 2);
    assert!(result.is_err(), "dimension must not exceed head_width");
}

#[test]
fn split_last_dim_in_half_splits_each_row_correctly() {
    let input = HostTensor::new([2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let (left, right) = split_last_dim_in_half(&input).unwrap();
    assert_eq!(left.shape, vec![2, 2]);
    assert_eq!(right.shape, vec![2, 2]);
    assert_eq!(left.data, vec![1.0, 2.0, 5.0, 6.0]);
    assert_eq!(right.data, vec![3.0, 4.0, 7.0, 8.0]);
}

#[test]
fn split_last_dim_in_half_handles_rank_one_input() {
    let input = HostTensor::new([4], [10.0, 20.0, 30.0, 40.0]).unwrap();
    let (left, right) = split_last_dim_in_half(&input).unwrap();
    assert_eq!(left.shape, vec![2]);
    assert_eq!(right.shape, vec![2]);
    assert_eq!(left.data, vec![10.0, 20.0]);
    assert_eq!(right.data, vec![30.0, 40.0]);
}

#[test]
fn split_heads_in_half_splits_each_head_block() {
    // Two rows of two heads, each [query 2 | gate 2].
    let input = HostTensor::new(
        [2, 8],
        [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, //
            11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
        ],
    )
    .unwrap();
    let (query, gate) = split_heads_in_half(&input, 2).unwrap();
    assert_eq!(query.shape, vec![2, 4]);
    assert_eq!(query.data, vec![1.0, 2.0, 5.0, 6.0, 11.0, 12.0, 15.0, 16.0]);
    assert_eq!(gate.data, vec![3.0, 4.0, 7.0, 8.0, 13.0, 14.0, 17.0, 18.0]);
    // One head is the plain split.
    assert_eq!(
        split_heads_in_half(&input, 1).unwrap(),
        split_last_dim_in_half(&input).unwrap()
    );
    assert!(split_heads_in_half(&input, 3).is_err());
}

#[test]
fn offset_weight_adds_the_offset_to_every_value() {
    let weight = HostTensor::new([3], [0.0, -0.5, 2.0]).unwrap();
    assert_eq!(
        offset_weight(&weight, 1.0).unwrap().data,
        vec![1.0, 0.5, 3.0]
    );
}

#[test]
fn split_last_dim_in_half_rejects_odd_last_dimension() {
    let input = HostTensor::new([3], [1.0, 2.0, 3.0]).unwrap();
    assert_eq!(
        split_last_dim_in_half(&input).unwrap_err().code,
        ReferenceCpuErrorCode::ShapeUnsupported
    );
}

#[test]
fn split_last_dim_in_half_rejects_zero_rank() {
    // An empty shape is a scalar (rank 0, exactly one element) -- there is
    // no "last dimension" at all to split.
    let input = HostTensor::new(Vec::<u64>::new(), vec![42.0]).unwrap();
    assert_eq!(
        split_last_dim_in_half(&input).unwrap_err().code,
        ReferenceCpuErrorCode::ShapeUnsupported
    );
}

/// `implement-device-resident-multi-step-cuda-decode` task 2.3: KV-history
/// concatenation's exact contract -- `a`'s rows stacked above `b`'s rows,
/// trailing dimensions preserved.
#[test]
fn concat_stacks_a_rows_above_b_rows() {
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([1, 3], [7.0, 8.0, 9.0]).unwrap();
    let result = concat(&a, &b).unwrap();
    assert_eq!(result.shape, vec![3, 3]);
    assert_eq!(
        result.data,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
}

#[test]
fn concat_rejects_a_trailing_dimension_mismatch() {
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([1, 4], [7.0, 8.0, 9.0, 10.0]).unwrap();
    assert_eq!(
        concat(&a, &b).unwrap_err().code,
        ReferenceCpuErrorCode::ShapeUnsupported
    );
}

#[test]
fn concat_handles_rank_one_input() {
    let a = HostTensor::new([2], [1.0, 2.0]).unwrap();
    let b = HostTensor::new([3], [3.0, 4.0, 5.0]).unwrap();
    let result = concat(&a, &b).unwrap();
    assert_eq!(result.shape, vec![5]);
    assert_eq!(result.data, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
}

use crate::affinity::{FallbackClass, ResourceAffinity};
use crate::compute_types::ComputeDType;
use crate::device::DeviceType;
use crate::kernel::{KernelImplementationFamily, KernelObservationKind};
use crate::tensor::HostTensor;

fn reference_cpu_host_tensor(shape: impl Into<Vec<u64>>, data: impl Into<Vec<f32>>) -> HostTensor {
    HostTensor::new(shape, data).unwrap()
}

#[test]
fn reference_cpu_provider_identity_and_device_are_stable() {
    let provider = ReferenceCpuProvider::new();
    let metadata = provider.metadata();
    assert_eq!(metadata.name, REFERENCE_CPU_PROVIDER_NAME);
    assert_eq!(metadata.vendor, REFERENCE_CPU_PROVIDER_VENDOR);

    let devices = provider.devices();
    assert_eq!(devices.len(), 1);
    assert_eq!(devices[0].id().as_str(), REFERENCE_CPU_DEVICE_ID);
    assert_eq!(devices[0].device_type(), DeviceType::Cpu);

    let (min, max) = REFERENCE_CPU_SUPPORTED_RUNTIME_VERSION_RANGE;
    assert!(min <= max);
    assert_eq!(
        REFERENCE_CPU_KERNEL_FAMILY,
        KernelImplementationFamily::CpuScalar
    );
}

#[test]
fn reference_cpu_conformance_report_passes_and_is_observed() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let report = executor.run_conformance_checks();
    assert!(
        report.is_conformant(),
        "Reference CPU conformance checks failed: {:?}",
        report.checks
    );
    assert_eq!(report.profile, REFERENCE_CPU_CONFORMANCE_PROFILE);
    assert!(
        executor
            .observations()
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelConformanceResult)
    );
}

#[test]
fn reference_cpu_dtype_conversion_rejects_non_f32() {
    let input = reference_cpu_host_tensor([1], [1.0]);
    assert!(dtype_conversion(&input, ComputeDType::Float32, ComputeDType::Float32).is_ok());
    assert!(dtype_conversion(&input, ComputeDType::Float16, ComputeDType::Float32).is_err());
}

#[test]
fn reference_cpu_fallback_denied_when_dtype_or_layout_conversion_forbidden() {
    let transparent = ResourceAffinity::new(FallbackClass::Transparent);
    let dtype_denied = FallbackPolicyContext::new(true).with_dtype_conversion(true, false);
    assert!(evaluate_fallback(&transparent, &dtype_denied).is_err());

    let layout_denied = FallbackPolicyContext::new(true).with_layout_conversion(true, false);
    assert!(evaluate_fallback(&transparent, &layout_denied).is_err());

    let both_allowed = FallbackPolicyContext::new(true)
        .with_dtype_conversion(true, true)
        .with_layout_conversion(true, true);
    assert!(evaluate_fallback(&transparent, &both_allowed).is_ok());
}

#[test]
fn reference_cpu_provider_pressure_is_explicitly_reportable() {
    let provider = ReferenceCpuProvider::new();
    assert_eq!(
        provider.status_snapshot().pressure,
        ProviderPressureLevel::Low
    );
    provider.report_pressure(ProviderPressureLevel::Saturated);
    assert_eq!(
        provider.status_snapshot().pressure,
        ProviderPressureLevel::Saturated
    );
}

#[test]
fn reference_cpu_advertises_only_implemented_kernels() {
    let provider = ReferenceCpuProvider::new();
    let advertisements = provider.kernel_advertisements();
    let names = advertisements
        .iter()
        .map(|advertisement| advertisement.id.name.as_str())
        .collect::<BTreeSet<_>>();
    for expected in [
        "matmul",
        "embedding",
        "rmsnorm",
        "rope",
        "attention",
        "softmax",
        "silu",
        "gelu",
        "activation",
        "add",
        "mul",
        "residual-add",
        "dtype-conversion",
        "layout-conversion",
    ] {
        assert!(names.contains(expected), "missing kernel: {expected}");
    }
    assert!(!names.contains("quantize"));
    assert!(!names.contains("dequantize"));
    for advertisement in &advertisements {
        validate_kernel_advertisement(advertisement).unwrap();
    }
}

#[test]
fn reference_cpu_attention_rejects_window_without_causal_mask() {
    let q = reference_cpu_host_tensor([2, 1], [0.0, 0.0]);
    let k = q.clone();
    let v = reference_cpu_host_tensor([2, 1], [1.0, 2.0]);
    // The window is anchored at the query position, which only fully describes
    // the mask under causal attention.
    let error = attention(&q, &k, &v, 1, 1, None, Some(1), false)
        .expect_err("bidirectional sliding window must be rejected");
    assert_eq!(error.code, ReferenceCpuErrorCode::ShapeUnsupported);
}

#[test]
fn reference_cpu_fallback_denied_by_default_allowed_by_policy() {
    let pinned = ResourceAffinity::new(FallbackClass::ProviderPinned);
    assert!(evaluate_fallback(&pinned, &FallbackPolicyContext::new(true)).is_err());

    let transparent = ResourceAffinity::new(FallbackClass::Transparent);
    assert!(evaluate_fallback(&transparent, &FallbackPolicyContext::new(false)).is_err());
    assert!(evaluate_fallback(&transparent, &FallbackPolicyContext::new(true)).is_ok());
}

#[test]
fn reference_cpu_fallback_is_observable() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let kernel = provider
        .kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap()
        .id;
    let transparent = ResourceAffinity::new(FallbackClass::Transparent);

    executor
        .evaluate_fallback_observed(&kernel, &transparent, &FallbackPolicyContext::new(true))
        .unwrap();
    let observations = executor.observations();
    assert!(
        observations
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelFallbackConsidered)
    );
    assert!(
        observations
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelFallbackUsed)
    );

    executor
        .evaluate_fallback_observed(&kernel, &transparent, &FallbackPolicyContext::new(false))
        .unwrap_err();
    assert!(
        executor
            .observations()
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelFallbackFailed)
    );
}

#[test]
fn reference_cpu_quantize_and_dequantize_placeholders_reject_explicitly() {
    for error in [dequantize_placeholder(), quantize_placeholder()] {
        assert_eq!(error.code, ReferenceCpuErrorCode::DTypeUnsupported);
    }
}

#[test]
fn reference_cpu_matmul_known_output() {
    let a = reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]);
    let b = reference_cpu_host_tensor([2, 2], [5.0, 6.0, 7.0, 8.0]);
    let result = matmul(&a, &b, false, false).unwrap();
    assert_eq!(result.shape, vec![2, 2]);
    assert_eq!(result.data, vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn reference_cpu_matmul_rejects_inner_dimension_mismatch() {
    let a = reference_cpu_host_tensor([2, 3], vec![0.0; 6]);
    let b = reference_cpu_host_tensor([2, 2], vec![0.0; 4]);
    assert!(matmul(&a, &b, false, false).is_err());
}

#[test]
fn reference_cpu_embedding_known_output_and_out_of_range() {
    let table = reference_cpu_host_tensor([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let ids = reference_cpu_host_tensor([2], [0.0, 2.0]);
    let result = embedding_lookup(&table, &ids).unwrap();
    assert_eq!(result.shape, vec![2, 2]);
    assert_eq!(result.data, vec![1.0, 2.0, 5.0, 6.0]);

    let out_of_range = reference_cpu_host_tensor([1], [3.0]);
    assert!(embedding_lookup(&table, &out_of_range).is_err());
}

#[test]
fn reference_cpu_rmsnorm_known_output() {
    let input = reference_cpu_host_tensor([1, 4], [1.0, 2.0, 3.0, 4.0]);
    let weight = reference_cpu_host_tensor([4], [1.0, 1.0, 1.0, 1.0]);
    let result = rmsnorm(&input, &weight, 1e-6).unwrap();
    let mean_square = (1.0_f32 + 4.0 + 9.0 + 16.0) / 4.0;
    let scale = 1.0 / (mean_square + 1e-6).sqrt();
    for (actual, expected) in result.data.iter().zip([1.0, 2.0, 3.0, 4.0]) {
        assert!((actual - expected * scale).abs() < 1e-5);
    }
}

#[test]
fn reference_cpu_rmsnorm_full_shape_weights_apply_per_row() {
    let input = reference_cpu_host_tensor([2, 2], [3.0, 4.0, 3.0, 4.0]);
    let weight = reference_cpu_host_tensor([2, 2], [1.0, 1.0, 2.0, 3.0]);
    let result = rmsnorm(&input, &weight, 1e-6).unwrap();
    let scale = 1.0 / (((9.0_f32 + 16.0) / 2.0) + 1e-6).sqrt();

    assert!((result.data[0] - 3.0 * scale).abs() < 1e-5);
    assert!((result.data[1] - 4.0 * scale).abs() < 1e-5);
    assert!((result.data[2] - 3.0 * scale * 2.0).abs() < 1e-5);
    assert!((result.data[3] - 4.0 * scale * 3.0).abs() < 1e-5);
}

#[test]
fn reference_cpu_rmsnorm_flattens_leading_dimensions() {
    let input = reference_cpu_host_tensor([1, 2, 2], [3.0, 4.0, 5.0, 12.0]);
    let weight = reference_cpu_host_tensor([1, 2, 2], [1.0, 2.0, 3.0, 4.0]);
    let result = rmsnorm(&input, &weight, 1e-6).unwrap();
    let row0_scale = 1.0 / (((9.0_f32 + 16.0) / 2.0) + 1e-6).sqrt();
    let row1_scale = 1.0 / (((25.0_f32 + 144.0) / 2.0) + 1e-6).sqrt();

    assert_eq!(result.shape, vec![1, 2, 2]);
    assert!((result.data[0] - 3.0 * row0_scale).abs() < 1e-5);
    assert!((result.data[1] - 4.0 * row0_scale * 2.0).abs() < 1e-5);
    assert!((result.data[2] - 5.0 * row1_scale * 3.0).abs() < 1e-5);
    assert!((result.data[3] - 12.0 * row1_scale * 4.0).abs() < 1e-5);
}

#[test]
fn reference_cpu_rmsnorm_rejects_dtype_shape_mismatch() {
    let input = reference_cpu_host_tensor([1, 4], vec![1.0; 4]);
    let weight = reference_cpu_host_tensor([3], vec![1.0; 3]);
    assert!(rmsnorm(&input, &weight, 1e-6).is_err());
}

#[test]
fn reference_cpu_rope_identity_at_position_zero() {
    let input = reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]);
    let result = rope(&input, 10000.0, 1.0, 2, 0, 1).unwrap();
    assert!((result.data[0] - 1.0).abs() < 1e-5);
    assert!((result.data[1] - 2.0).abs() < 1e-5);
}

#[test]
fn reference_cpu_softmax_known_output() {
    let input = reference_cpu_host_tensor([1, 3], [1.0, 1.0, 1.0]);
    let result = softmax_rows(&input).unwrap();
    for value in result.data {
        assert!((value - (1.0 / 3.0)).abs() < 1e-5);
    }
}

#[test]
fn reference_cpu_softmax_allows_partially_masked_row() {
    let input = reference_cpu_host_tensor([1, 3], [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY]);
    let result = softmax_rows(&input).unwrap();
    assert!(result.data.iter().all(|value| value.is_finite()));
    assert!((result.data[1] - 1.0).abs() < 1e-5);
}

#[test]
fn reference_cpu_silu_known_output() {
    let input = reference_cpu_host_tensor([1], [0.0]);
    let result = silu(&input);
    assert!((result.data[0] - 0.0).abs() < 1e-6);
}

#[test]
fn reference_cpu_elementwise_known_outputs() {
    let a = reference_cpu_host_tensor([2], [1.0, 2.0]);
    let b = reference_cpu_host_tensor([2], [3.0, 4.0]);
    assert_eq!(add(&a, &b).unwrap().data, vec![4.0, 6.0]);
    assert_eq!(mul(&a, &b).unwrap().data, vec![3.0, 8.0]);
    assert_eq!(residual_add(&a, &b).unwrap().data, vec![4.0, 6.0]);

    let mismatched = reference_cpu_host_tensor([3], vec![0.0; 3]);
    assert!(add(&a, &mismatched).is_err());
}

#[test]
fn reference_cpu_attention_causal_masks_future_tokens() {
    let q = reference_cpu_host_tensor([2, 2], [1.0, 0.0, 0.0, 1.0]);
    let k = q.clone();
    let v = reference_cpu_host_tensor([2, 2], [10.0, 10.0, 20.0, 20.0]);
    let result = attention(&q, &k, &v, 1, 2, None, None, true).unwrap();
    // Position 0 can only attend to itself, so its output must equal v[0].
    assert!((result.data[0] - 10.0).abs() < 1e-4);
    assert!((result.data[1] - 10.0).abs() < 1e-4);
}

#[test]
fn reference_cpu_attention_grouped_query_shares_kv_heads() {
    // 2 query heads sharing 1 kv head (head_dimension = 2).
    let q = reference_cpu_host_tensor([1, 4], [1.0, 0.0, 0.0, 1.0]);
    let k = reference_cpu_host_tensor([1, 2], [5.0, 6.0]);
    let v = reference_cpu_host_tensor([1, 2], [7.0, 8.0]);
    let result = attention(&q, &k, &v, 2, 2, Some(1), None, false).unwrap();
    // Single key position: every query head's output must equal v.
    assert_eq!(result.data, vec![7.0, 8.0, 7.0, 8.0]);
}

#[test]
fn reference_cpu_attention_rejects_incompatible_head_grouping() {
    let q = reference_cpu_host_tensor([1, 4], [1.0, 0.0, 0.0, 1.0]);
    let k = reference_cpu_host_tensor([1, 4], [5.0, 6.0, 7.0, 8.0]);
    let v = k.clone();
    // head_count 2 is not a multiple of kv_head_count 3.
    assert!(attention(&q, &k, &v, 2, 2, Some(3), None, false).is_err());
}

#[test]
fn reference_cpu_attention_window_size_restricts_context() {
    let q = reference_cpu_host_tensor([3, 1], [0.0, 0.0, 0.0]);
    let k = q.clone();
    let v = reference_cpu_host_tensor([3, 1], [1.0, 2.0, 3.0]);
    // window_size = 1: each position can only see itself.
    let result = attention(&q, &k, &v, 1, 1, None, Some(1), true).unwrap();
    assert_eq!(result.data, vec![1.0, 2.0, 3.0]);
}

#[test]
fn reference_cpu_layout_conversion_rejects_non_contiguous() {
    let input = reference_cpu_host_tensor([1], [1.0]);
    assert!(
        layout_conversion(
            &input,
            TensorLayoutKind::Contiguous,
            TensorLayoutKind::Contiguous
        )
        .is_ok()
    );
    assert!(
        layout_conversion(
            &input,
            TensorLayoutKind::Contiguous,
            TensorLayoutKind::Strided
        )
        .is_err()
    );
}

#[test]
fn reference_cpu_quantization_is_explicitly_unsupported() {
    let error = dequantize_placeholder();
    assert_eq!(error.id(), "reference-cpu-dtype-unsupported");
}

fn reference_cpu_resource(
    id: &str,
    shape: impl Into<Vec<u64>>,
) -> (TensorResourceId, KernelResource) {
    let resource_id = TensorResourceId::new(id);
    let descriptor = TensorResourceDescriptor::new(
        resource_id.clone(),
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.into()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        ),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    (
        resource_id,
        KernelResource::new(descriptor, KernelMemoryClass::Host),
    )
}

fn reference_cpu_attention_invocation(
    advertisement: &KernelAdvertisement,
    causal: bool,
    mask_kind: Option<&str>,
    q: KernelResource,
    k: KernelResource,
    v: KernelResource,
    out: KernelResource,
) -> KernelInvocation {
    let mut attributes = BTreeMap::new();
    attributes.insert("head_count".to_string(), OperatorAttributeValue::Integer(1));
    attributes.insert(
        "head_dimension".to_string(),
        OperatorAttributeValue::Integer(2),
    );
    attributes.insert(
        "causal".to_string(),
        OperatorAttributeValue::Boolean(causal),
    );
    if let Some(mask_kind) = mask_kind {
        attributes.insert(
            "attention_mask_kind".to_string(),
            OperatorAttributeValue::String(mask_kind.into()),
        );
    }
    KernelInvocation::new(
        KernelInvocationId::new("invocation-attention"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(q)
    .with_input(k)
    .with_input(v)
    .with_output(out)
    .with_attributes(attributes)
}

fn reference_cpu_kernel_by_name<'a>(
    advertisements: &'a [KernelAdvertisement],
    name: &str,
) -> &'a KernelAdvertisement {
    advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == name)
        .unwrap_or_else(|| panic!("no advertisement named {name}"))
}

#[test]
fn reference_cpu_device_advertises_dtype_layout_memory_class_and_limits() {
    let device = reference_cpu_device();
    let metadata = device.metadata();
    assert!(metadata.dtype_support.contains(&ComputeDType::Float32));
    assert!(
        metadata
            .layout_support
            .contains(&TensorLayoutKind::Contiguous)
    );
    assert!(
        metadata
            .memory_class_support
            .contains(&KernelMemoryClass::Host)
    );
    assert!(
        metadata
            .execution_limits
            .max_concurrent_operations
            .is_some()
    );
    assert_eq!(metadata.pressure, ProviderPressureLevel::Low);
}

#[test]
fn reference_cpu_initialize_emits_provider_registered_and_device_detected() {
    let provider = ReferenceCpuProvider::new();
    provider.initialize().unwrap();
    let observations = provider.executor().observations();
    assert!(
        observations
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::ProviderRegistered)
    );
    assert!(
        observations
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::DeviceDetected)
    );
}

#[test]
fn reference_cpu_softmax_rejects_invalid_shape() {
    let input = HostTensor {
        shape: vec![3],
        data: vec![1.0, 2.0, 3.0],
    };
    assert!(softmax_rows(&input).is_err());
}

#[test]
fn reference_cpu_softmax_rejects_fully_masked_row() {
    // Every entry masked out: subtracting the row max would yield NaN for the
    // whole row, so the kernel must reject it rather than return Ok(NaN).
    let input = reference_cpu_host_tensor([1, 3], [f32::NEG_INFINITY; 3]);
    let error = softmax_rows(&input).expect_err("fully masked row must be rejected");
    assert_eq!(error.code, ReferenceCpuErrorCode::ExecutionFailed);
}

#[test]
fn reference_cpu_attention_rejects_zero_window() {
    let q = reference_cpu_host_tensor([2, 1], [0.0, 0.0]);
    let k = q.clone();
    let v = reference_cpu_host_tensor([2, 1], [1.0, 2.0]);
    // A zero window admits no keys at all; it must not be silently widened to 1.
    let error =
        attention(&q, &k, &v, 1, 1, None, Some(0), true).expect_err("zero window must be rejected");
    assert_eq!(error.code, ReferenceCpuErrorCode::ShapeUnsupported);
}

#[test]
fn reference_cpu_advertisements_match_numeric_storage_constraints() {
    let advertisements = reference_cpu_kernel_advertisements();
    let rmsnorm = reference_cpu_kernel_by_name(&advertisements, "rmsnorm");
    assert_eq!(rmsnorm.shape.rank, None);

    let embedding = reference_cpu_kernel_by_name(&advertisements, "embedding");
    let input_dtypes = embedding
        .supported_dtypes
        .get(&TensorRole::Input)
        .expect("embedding advertises input dtypes");
    assert!(!input_dtypes.contains(&ComputeDType::SInt32));
    assert!(input_dtypes.contains(&ComputeDType::Float32));
}

#[test]
fn reference_cpu_attention_requires_workspace_from_memory_manager() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "attention");
    assert!(advertisement.workspace.required);
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (q_id, q_resource) = reference_cpu_resource("attn-q", [1, 2]);
    let (k_id, k_resource) = reference_cpu_resource("attn-k", [1, 2]);
    let (v_id, v_resource) = reference_cpu_resource("attn-v", [1, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("attn-out", [1, 2]);
    executor.write_tensor(q_id, reference_cpu_host_tensor([1, 2], [1.0, 0.0]));
    executor.write_tensor(k_id, reference_cpu_host_tensor([1, 2], [1.0, 0.0]));
    executor.write_tensor(v_id, reference_cpu_host_tensor([1, 2], [5.0, 6.0]));

    // Without a workspace attached, the shared Kernel Contract validation
    // rejects the invocation before Reference CPU ever runs it.
    let invocation_without_workspace = reference_cpu_attention_invocation(
        advertisement,
        true,
        Some("causal"),
        q_resource.clone(),
        k_resource.clone(),
        v_resource.clone(),
        out_resource.clone(),
    );
    let rejected =
        executor.execute_invocation(advertisement, operator, &invocation_without_workspace);
    assert_eq!(rejected.status, KernelResultStatus::Failed);
    assert_eq!(
        rejected.error,
        Some(KernelError::KernelWorkspaceUnavailable)
    );

    // With a workspace requested through the Memory Manager, execution
    // succeeds.
    let workspace = executor.allocate_workspace(&mut memory, 4096).unwrap();
    let invocation = reference_cpu_attention_invocation(
        advertisement,
        true,
        Some("causal"),
        q_resource,
        k_resource,
        v_resource,
        out_resource.clone(),
    )
    .with_workspace(workspace);
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let output = executor.read_tensor(&out_resource.resource.id).unwrap();
    assert_eq!(output.data, vec![5.0, 6.0]);
}

#[test]
fn reference_cpu_kernel_submission_is_causal_and_single_consumption() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (a_id, a_resource) = reference_cpu_resource("submit-a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("submit-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("submit-out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 0.0, 0.0, 1.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-submit"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);

    assert!(
        executor.observations().is_empty(),
        "no dispatch should have happened before submission"
    );

    // submit_kernel_invocation is what causally triggers the numerical
    // work; Reference CPU is synchronous, so it has already run by the time
    // this call returns.
    let handle =
        executor.submit_kernel_invocation(advertisement, operator, &invocation, &mut memory);
    assert!(
        executor
            .observations()
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelDispatchStarted)
    );

    let result = executor
        .complete_kernel_invocation(&handle)
        .expect("work submitted above is completable exactly once");
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 1);

    // Single consumption: completing the same handle a second time fails
    // rather than silently re-reporting the same result.
    assert!(executor.complete_kernel_invocation(&handle).is_err());
}

#[test]
fn reference_cpu_kernel_completion_reports_real_failure_not_false_success() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (_a_id, a_resource) = reference_cpu_resource("submit-fail-a", [2, 2]);
    let (_b_id, b_resource) = reference_cpu_resource("submit-fail-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("submit-fail-out", [2, 2]);
    // Inputs are intentionally left unwritten so the Kernel itself fails.

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-submit-fail"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);

    let handle =
        executor.submit_kernel_invocation(advertisement, operator, &invocation, &mut memory);
    let result = executor
        .complete_kernel_invocation(&handle)
        .expect("a submitted invocation is completable even when the Kernel itself failed");
    assert_eq!(
        result.status,
        KernelResultStatus::Failed,
        "completion must report the real Kernel failure, not fabricate a success"
    );
    assert!(result.error.is_some());
}

#[test]
fn reference_cpu_rejects_completion_of_a_handle_that_was_never_submitted() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let fabricated_handle = ProviderExecutionHandle::new(
        ScheduledOperationId::new(0xDEAD_BEEF),
        ExecutionPlanId::new("never-submitted-plan"),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        None,
    );
    assert!(
        executor
            .complete_kernel_invocation(&fabricated_handle)
            .is_err()
    );
    // The generic ProviderExecutionApi surface rejects the same fabricated
    // handle for the same reason: no submission is associated with it.
    assert!(ProviderExecutionApi::complete(executor.as_ref(), &fabricated_handle).is_err());
    assert!(ProviderExecutionApi::status(executor.as_ref(), &fabricated_handle).is_err());
}

#[test]
fn reference_cpu_cancellation_is_explicitly_unsupported_not_silently_ignored() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let handle = ProviderExecutionHandle::new(
        ScheduledOperationId::new(1),
        ExecutionPlanId::new("cancel-probe-plan"),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        None,
    );
    let outcome = ProviderExecutionApi::cancel(executor.as_ref(), &handle).unwrap();
    assert_eq!(outcome, ProviderCancellationOutcome::Unsupported);
}

#[test]
fn reference_cpu_generic_provider_execution_api_completes_exactly_once() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let provider_binding = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
    let plan = ComputeExecutionPlan {
        id: ExecutionPlanId::new("generic-submit-plan"),
        trace_id: TraceId::new("trace-generic-submit"),
        graph: ComputeGraphId::new("generic-submit-graph"),
        provider: provider_binding.clone(),
        device: None,
        capability: CapabilityBinding::new(
            CapabilityId::new(COMPUTE_CAPABILITY_ID),
            COMPUTE_CAPABILITY_VERSION,
        ),
        policy: ResolutionPolicyId::new("generic-submit-policy"),
        classification: ComputeExecutionClassification::Transparent,
        inputs: Vec::new(),
        outputs: Vec::new(),
        constraints: Vec::new(),
        steps: Vec::new(),
        memory_plan: MemoryPlan::new(provider_binding.clone(), None, ExecutionContextId::new(0)),
        diagnostics: Vec::new(),
        validated: true,
    };
    let request = ProviderExecutionRequest {
        operation: ScheduledOperationId::new(1),
        plan,
        provider: provider_binding.clone(),
        device: None,
        affinity: ResourceAffinity::new(FallbackClass::Transparent),
        memory_plan: MemoryPlan::new(provider_binding, None, ExecutionContextId::new(0)),
        steps: Vec::new(),
        constraints: Vec::new(),
    };

    let handle = ProviderExecutionApi::submit(executor.as_ref(), request).unwrap();
    let status = ProviderExecutionApi::status(executor.as_ref(), &handle).unwrap();
    assert_eq!(status.state, SchedulingState::Completed);
    let result = ProviderExecutionApi::complete(executor.as_ref(), &handle).unwrap();
    assert_eq!(result.state, SchedulingState::Completed);
    ProviderExecutionApi::release(executor.as_ref(), handle.clone()).unwrap();

    // submit -> status -> complete -> release is now exhausted: neither
    // status nor a second complete succeeds against the same handle.
    assert!(ProviderExecutionApi::status(executor.as_ref(), &handle).is_err());
    assert!(ProviderExecutionApi::complete(executor.as_ref(), &handle).is_err());
}

#[test]
fn reference_cpu_generic_activation_kernel_dispatches_on_kind() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "activation");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (input_id, input_resource) = reference_cpu_resource("activation-in", [1]);
    let (_out_id, out_resource) = reference_cpu_resource("activation-out", [1]);
    executor.write_tensor(input_id, reference_cpu_host_tensor([1], [0.0]));

    let mut attributes = BTreeMap::new();
    attributes.insert(
        "kind".to_string(),
        OperatorAttributeValue::String("silu".into()),
    );
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-activation"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(input_resource)
    .with_output(out_resource.clone())
    .with_attributes(attributes);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let output = executor.read_tensor(&out_resource.resource.id).unwrap();
    assert!((output.data[0] - 0.0).abs() < 1e-6);
}

#[test]
fn reference_cpu_generic_activation_kernel_rejects_unknown_kind() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "activation");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (input_id, input_resource) = reference_cpu_resource("activation-bad-in", [1]);
    let (_out_id, out_resource) = reference_cpu_resource("activation-bad-out", [1]);
    executor.write_tensor(input_id, reference_cpu_host_tensor([1], [0.0]));

    let mut attributes = BTreeMap::new();
    attributes.insert(
        "kind".to_string(),
        OperatorAttributeValue::String("relu".into()),
    );
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-activation-bad"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(input_resource)
    .with_output(out_resource)
    .with_attributes(attributes);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
}

#[test]
fn reference_cpu_rope_rejects_unimplemented_position_mode() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "rope");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (input_id, input_resource) = reference_cpu_resource("rope-mode-in", [1, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("rope-mode-out", [1, 2]);
    executor.write_tensor(input_id, reference_cpu_host_tensor([1, 2], [1.0, 2.0]));

    let mut attributes = BTreeMap::new();
    attributes.insert("base".to_string(), OperatorAttributeValue::Float(10000.0));
    attributes.insert("dimension".to_string(), OperatorAttributeValue::Integer(2));
    attributes.insert(
        "position_mode".to_string(),
        OperatorAttributeValue::String("absolute".into()),
    );
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-rope-mode"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(input_resource)
    .with_output(out_resource)
    .with_attributes(attributes);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
}

#[test]
fn reference_cpu_attention_mask_kind_must_be_consistent_with_causal_flag() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "attention");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let workspace = executor.allocate_workspace(&mut memory, 4096).unwrap();

    let (q_id, q_resource) = reference_cpu_resource("attn-mismatch-q", [1, 2]);
    let (k_id, k_resource) = reference_cpu_resource("attn-mismatch-k", [1, 2]);
    let (v_id, v_resource) = reference_cpu_resource("attn-mismatch-v", [1, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("attn-mismatch-out", [1, 2]);
    executor.write_tensor(q_id, reference_cpu_host_tensor([1, 2], [1.0, 0.0]));
    executor.write_tensor(k_id, reference_cpu_host_tensor([1, 2], [1.0, 0.0]));
    executor.write_tensor(v_id, reference_cpu_host_tensor([1, 2], [5.0, 6.0]));

    // causal=false but attention_mask_kind says "causal": inconsistent.
    let invocation = reference_cpu_attention_invocation(
        advertisement,
        false,
        Some("causal"),
        q_resource,
        k_resource,
        v_resource,
        out_resource,
    )
    .with_workspace(workspace);
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
}

#[test]
fn reference_cpu_executes_matmul_invocation_end_to_end() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (a_id, a_resource) = reference_cpu_resource("a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [5.0, 6.0, 7.0, 8.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-1"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource.clone());

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let output = executor.read_tensor(&out_resource.resource.id).unwrap();
    assert_eq!(output.data, vec![19.0, 22.0, 43.0, 50.0]);
}

/// One `attention-by-row` or `rope-by-row` invocation over `inputs`, each a
/// tensor written under its name.
fn run_by_row(
    executor: &ReferenceCpuExecutor,
    name: &str,
    inputs: &[(&str, &HostTensor)],
    output: &[u64],
    attributes: &[(&str, OperatorAttributeValue)],
) -> Result<HostTensor, KernelError> {
    let advertisements = ReferenceCpuProvider::new().kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, name);
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let (output_id, output) = reference_cpu_resource("by-row-output", output);
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("by-row"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_output(output)
    .with_attributes(
        attributes
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect(),
    );
    for (id, tensor) in inputs {
        let (id, resource) = reference_cpu_resource(id, tensor.shape.clone());
        if executor.read_tensor(&id).is_none() {
            executor.write_tensor(id, (*tensor).clone());
        }
        invocation = invocation.with_input(resource);
    }
    if advertisement.workspace.required {
        let mut memory = MemoryManager::default();
        let workspace = executor.allocate_workspace(&mut memory, 4096).unwrap();
        invocation = invocation.with_workspace(workspace);
    }
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    match result.error {
        Some(error) => Err(error),
        None => Ok(executor.read_tensor(&output_id).unwrap()),
    }
}

fn varied(shape: [u64; 2], seed: u64) -> HostTensor {
    let data: Vec<f32> = (0..shape[0] * shape[1])
        .map(|index| ((index * 37 + seed * 101) % 89) as f32 / 23.0 - 1.7)
        .collect();
    HostTensor::new(shape, data).unwrap()
}

/// Each row turns exactly as the one row of its own session does.
#[test]
fn rope_by_row_turns_each_row_at_its_position() {
    let executor = ReferenceCpuProvider::new().executor();
    let input = varied([3, 8], 1);
    let positions = HostTensor::new([3], vec![5.0, 0.0, 1023.0]).unwrap();
    let attributes = [
        ("dimension", OperatorAttributeValue::Integer(4)),
        ("base", OperatorAttributeValue::Float(10_000.0)),
        ("scale", OperatorAttributeValue::Float(1.0)),
        ("head_count", OperatorAttributeValue::Integer(2)),
    ];
    let turned = run_by_row(
        &executor,
        "rope-by-row",
        &[("rope-rows", &input), ("rope-at", &positions)],
        &[3, 8],
        &attributes,
    )
    .unwrap();
    for (row, position) in [5, 0, 1023].into_iter().enumerate() {
        let alone = HostTensor::new([1, 8], input.data[row * 8..][..8].to_vec()).unwrap();
        let expected = rope(&alone, 10_000.0, 1.0, 4, position, 2).unwrap();
        assert_eq!(turned.data[row * 8..][..8], expected.data, "row {row}");
    }
    let short = HostTensor::new([2], vec![5.0, 0.0]).unwrap();
    assert!(
        run_by_row(
            &executor,
            "rope-by-row",
            &[("rope-rows", &input), ("rope-short", &short)],
            &[3, 8],
            &attributes,
        )
        .is_err()
    );
}

/// Each row is written after those its session holds, in place, and attends
/// to them alone: the answer is that session's own attention.
#[test]
fn attention_by_row_writes_and_reads_each_sessions_own_stores() {
    let executor = ReferenceCpuProvider::new().executor();
    let (q, k, v) = (varied([2, 8], 1), varied([2, 4], 2), varied([2, 4], 3));
    let held = [3_u64, 1];
    let rows = HostTensor::new([2], held.map(|held| held as f32).to_vec()).unwrap();
    let stores = [
        ("k0", varied([5, 4], 4)),
        ("v0", varied([5, 4], 5)),
        ("k1", varied([2, 4], 6)),
        ("v1", varied([2, 4], 7)),
    ];
    let inputs: Vec<(&str, &HostTensor)> = [("q", &q), ("k", &k), ("v", &v), ("rows", &rows)]
        .into_iter()
        .chain(stores.iter().map(|(id, store)| (*id, store)))
        .collect();
    for (window, scale) in [(None, None), (Some(2), Some(0.25))] {
        for (id, store) in &stores {
            executor.write_tensor(TensorResourceId::new(*id), store.clone());
        }
        let mut attributes = vec![
            ("head_count", OperatorAttributeValue::Integer(2)),
            ("kv_head_count", OperatorAttributeValue::Integer(1)),
            ("head_dimension", OperatorAttributeValue::Integer(4)),
        ];
        if let Some(window) = window {
            attributes.push((
                "window_size",
                OperatorAttributeValue::Integer(window as i64),
            ));
        }
        if let Some(scale) = scale {
            attributes.push(("scale", OperatorAttributeValue::Float(scale)));
        }
        let attended =
            run_by_row(&executor, "attention-by-row", &inputs, &[2, 8], &attributes).unwrap();
        for row in 0..2 {
            let mut history = Vec::new();
            for (store, rows) in stores[2 * row..][..2].iter().zip([&k, &v]) {
                let mut expected = store.1.clone();
                let at = held[row] as usize * 4;
                expected.data[at..at + 4].copy_from_slice(&rows.data[row * 4..][..4]);
                let written = executor
                    .read_tensor(&TensorResourceId::new(store.0))
                    .unwrap();
                assert_eq!(written, expected, "'{}'", store.0);
                let end = at + 4;
                history.push(
                    HostTensor::new([held[row] + 1, 4], expected.data[..end].to_vec()).unwrap(),
                );
            }
            let query = HostTensor::new([1, 8], q.data[row * 8..][..8].to_vec()).unwrap();
            let expected = attention_scaled(
                &query,
                &history[0],
                &history[1],
                2,
                4,
                Some(1),
                window,
                true,
                scale.map(|scale| scale as f32),
            )
            .unwrap();
            assert_eq!(attended.data[row * 8..][..8], expected.data, "row {row}");
        }
    }
}

/// A row that cannot be written stops the invocation before any store
/// changes.
#[test]
fn attention_by_row_refuses_before_it_writes() {
    let (q, k, v) = (varied([2, 8], 1), varied([2, 4], 2), varied([2, 4], 3));
    let attributes = [
        ("head_count", OperatorAttributeValue::Integer(2)),
        ("kv_head_count", OperatorAttributeValue::Integer(1)),
        ("head_dimension", OperatorAttributeValue::Integer(4)),
    ];
    let store = |seed: u64| varied([3, 4], seed);
    let stores = [store(4), store(5), store(6), store(7)];
    let refused = |rows: [f32; 2], names: [&str; 4], reason: &str| {
        let executor = ReferenceCpuProvider::new().executor();
        let rows = HostTensor::new([2], rows.to_vec()).unwrap();
        let inputs: Vec<(&str, &HostTensor)> = [("q", &q), ("k", &k), ("v", &v), ("rows", &rows)]
            .into_iter()
            .chain(names.into_iter().zip(&stores))
            .collect();
        let result = run_by_row(&executor, "attention-by-row", &inputs, &[2, 8], &attributes);
        let error = format!("{:?}", result.expect_err(reason));
        assert!(error.contains(reason), "{error}");
        for (name, store) in names.into_iter().zip(&stores).take(2) {
            let left = executor.read_tensor(&TensorResourceId::new(name)).unwrap();
            assert_eq!(&left, store, "'{name}' changed: {reason}");
        }
    };
    let names = ["k0", "v0", "k1", "v1"];
    refused([1.0, 3.0], names, "hold 3 rows of 3");
    refused([1.0, 0.5], names, "not a row position");
    refused([1.0, 1.0], ["k0", "v0", "k0", "v1"], "share a store");
}

#[test]
fn reference_cpu_honors_already_elapsed_deadline_as_timeout() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    assert_eq!(
        advertisement.cancellation,
        KernelCancellationSupport::TimeoutOnly
    );
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (a_id, a_resource) = reference_cpu_resource("deadline-a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("deadline-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("deadline-out", [2, 2]);
    executor.write_tensor(a_id, reference_cpu_host_tensor([2, 2], vec![0.0; 4]));
    executor.write_tensor(b_id, reference_cpu_host_tensor([2, 2], vec![0.0; 4]));

    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-deadline"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);
    invocation.deadline_millis = Some(0);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
    assert_eq!(result.error, Some(KernelError::KernelTimeout));
    assert!(
        executor
            .observations()
            .iter()
            .any(|observation| observation.kind == KernelObservationKind::KernelTimeout)
    );
}

#[test]
fn reference_cpu_execution_only_accepts_runtime_created_invocation_shapes() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    // Only one input bound where the Operator requires two: Runtime-level
    // validation must reject it rather than the Provider guessing.
    let (a_id, a_resource) = reference_cpu_resource("a", [2, 2]);
    let (out_id, out_resource) = reference_cpu_resource("out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );
    let _ = out_id;

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-2"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_output(out_resource);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
    assert!(result.error.is_some());
}

#[test]
fn reference_cpu_no_raw_handles_exposed_in_invocation_or_result() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (a_id, a_resource) = reference_cpu_resource("a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("b", [2, 2]);
    let (_, out_resource) = reference_cpu_resource("out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [5.0, 6.0, 7.0, 8.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-3"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    let text = format!("{invocation:?} {result:?}");
    assert!(!text.contains("0x"));
    assert!(!text.contains("raw handle"));
}

/// `fix-rope-rotation-pairing`: Hugging Face's `q * cos + rotate_half(q) *
/// sin`, written independently of [`rope_with_pairing`], for one row and
/// one head block. `rotate_half(x) = concat(-x[half..], x[..half])`.
fn hugging_face_rotate_half_rope(
    row: &[f32],
    base: f32,
    dimension: usize,
    position: f32,
) -> Vec<f32> {
    let half = dimension / 2;
    let mut out = row.to_vec();
    for column in 0..dimension {
        let pair = column % half;
        let angle = position * base.powf(-2.0 * pair as f32 / dimension as f32);
        let rotated = if column < half {
            -row[column + half]
        } else {
            row[column - half]
        };
        out[column] = row[column] * angle.cos() + rotated * angle.sin();
    }
    out
}

#[test]
fn rope_half_split_matches_hugging_face_rotate_half() {
    let mut rng = Rng(0x7a1f);
    let (rows, head_count, head_width) = (3_usize, 2_usize, 8_usize);
    let cols = head_count * head_width;
    let input = rng.tensor(rows as u64, cols as u64);
    let offset = 4_u64;
    let rotated = rope_with_pairing(
        &input,
        10000.0,
        1.0,
        head_width as u64,
        offset,
        head_count as u64,
        RopePairing::HalfSplit,
    )
    .unwrap();
    for row in 0..rows {
        for head in 0..head_count {
            let start = row * cols + head * head_width;
            let expected = hugging_face_rotate_half_rope(
                &input.data[start..start + head_width],
                10000.0,
                head_width,
                (offset as usize + row) as f32,
            );
            for (actual, expected) in rotated.data[start..start + head_width]
                .iter()
                .zip(&expected)
            {
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        }
    }
}

#[test]
fn rope_half_split_and_interleaved_differ_but_agree_at_position_zero() {
    let mut rng = Rng(0x7a20);
    let input = rng.tensor(2, 8);
    let interleaved =
        rope_with_pairing(&input, 10000.0, 1.0, 8, 0, 1, RopePairing::Interleaved).unwrap();
    let half_split =
        rope_with_pairing(&input, 10000.0, 1.0, 8, 0, 1, RopePairing::HalfSplit).unwrap();
    assert_eq!(
        interleaved.data[..8],
        input.data[..8],
        "position 0 is the identity"
    );
    assert_eq!(
        half_split.data[..8],
        input.data[..8],
        "position 0 is the identity"
    );
    assert_ne!(interleaved.data[8..], half_split.data[8..]);
    assert_eq!(
        rope(&input, 10000.0, 1.0, 8, 0, 1).unwrap(),
        interleaved,
        "`rope` keeps the interleaved default"
    );
}

#[test]
fn rope_half_split_partial_rotation_preserves_the_untouched_tail() {
    let mut rng = Rng(0x7a21);
    let input = rng.tensor(2, 12);
    let rotated = rope_with_pairing(&input, 10000.0, 1.0, 4, 3, 2, RopePairing::HalfSplit).unwrap();
    for row in 0..2 {
        for head in 0..2 {
            let start = row * 12 + head * 6;
            assert_eq!(
                rotated.data[start + 4..start + 6],
                input.data[start + 4..start + 6]
            );
            let expected = hugging_face_rotate_half_rope(
                &input.data[start..start + 4],
                10000.0,
                4,
                (3 + row) as f32,
            );
            for (actual, expected) in rotated.data[start..start + 4].iter().zip(&expected) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn rope_pairing_attribute_values_round_trip_and_reject_unknown() {
    for pairing in [RopePairing::Interleaved, RopePairing::HalfSplit] {
        assert_eq!(
            RopePairing::from_attribute(pairing.as_attribute()),
            Some(pairing)
        );
    }
    assert_eq!(RopePairing::from_attribute("neox"), None);
}

fn reference_cpu_rope_invocation_result(
    pairing: Option<OperatorAttributeValue>,
) -> (KernelResultStatus, Option<HostTensor>) {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "rope");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (input_id, input_resource) = reference_cpu_resource("rope-pairing-in", [2, 4]);
    let (out_id, out_resource) = reference_cpu_resource("rope-pairing-out", [2, 4]);
    executor.write_tensor(
        input_id,
        reference_cpu_host_tensor([2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    );
    let mut attributes = BTreeMap::new();
    attributes.insert("base".to_string(), OperatorAttributeValue::Float(10000.0));
    attributes.insert("dimension".to_string(), OperatorAttributeValue::Integer(4));
    if let Some(pairing) = pairing {
        attributes.insert("rotation_pairing".to_string(), pairing);
    }
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-rope-pairing"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(input_resource)
    .with_output(out_resource)
    .with_attributes(attributes);
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    (result.status, executor.read_tensor(&out_id))
}

#[test]
fn reference_cpu_rope_invocation_honors_and_validates_rotation_pairing() {
    let input = reference_cpu_host_tensor([2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let (status, output) = reference_cpu_rope_invocation_result(Some(
        OperatorAttributeValue::String("half_split".into()),
    ));
    assert_eq!(status, KernelResultStatus::Succeeded);
    assert_eq!(
        output.unwrap(),
        rope_with_pairing(&input, 10000.0, 1.0, 4, 0, 1, RopePairing::HalfSplit).unwrap()
    );

    let (status, output) = reference_cpu_rope_invocation_result(None);
    assert_eq!(status, KernelResultStatus::Succeeded);
    assert_eq!(
        output.unwrap(),
        rope(&input, 10000.0, 1.0, 4, 0, 1).unwrap()
    );

    let (status, _) =
        reference_cpu_rope_invocation_result(Some(OperatorAttributeValue::String("neox".into())));
    assert_eq!(status, KernelResultStatus::Failed);
    let (status, _) =
        reference_cpu_rope_invocation_result(Some(OperatorAttributeValue::Integer(1)));
    assert_eq!(status, KernelResultStatus::Failed);
}

#[test]
fn kernel_observation_log_keeps_only_the_most_recent_observations() {
    let executor = ReferenceCpuExecutor::new();
    let total = 2 * KERNEL_OBSERVATION_LOG_CAPACITY + 7;
    for index in 0..total {
        let kind = if index + 1 == total {
            KernelObservationKind::KernelDispatchCompleted
        } else {
            KernelObservationKind::KernelDispatchStarted
        };
        executor.observe(KernelObservation::new(kind));
    }
    let observations = executor.observations();
    assert_eq!(observations.len(), KERNEL_OBSERVATION_LOG_CAPACITY);
    assert!(executor.observations.lock().unwrap().len() <= 2 * KERNEL_OBSERVATION_LOG_CAPACITY);
    assert_eq!(
        observations.last().map(|observation| observation.kind),
        Some(KernelObservationKind::KernelDispatchCompleted)
    );
}

/// `matmul-bias` (`graph_fusion::fuse_matmul_bias`) must be bit-identical to
/// the `matmul` + row-broadcast `add` pair it replaces.
#[test]
fn reference_cpu_matmul_bias_is_bit_identical_to_matmul_then_add() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "matmul-bias");
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (m, k, n) = (3u64, 37u64, 21u64);
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1.3e-3)
            .collect()
    };
    let a = reference_cpu_host_tensor([m, k], values(m * k, 1));
    let b = reference_cpu_host_tensor([k, n], values(k * n, 2));
    let bias = reference_cpu_host_tensor([n], values(n, 3));
    let (a_id, a_resource) = reference_cpu_resource("matmul-bias-a", [m, k]);
    let (b_id, b_resource) = reference_cpu_resource("matmul-bias-b", [k, n]);
    let (bias_id, bias_resource) = reference_cpu_resource("matmul-bias-bias", [n]);
    let (_out_id, out_resource) = reference_cpu_resource("matmul-bias-out", [m, n]);
    executor.write_tensor(a_id, a.clone());
    executor.write_tensor(b_id, b.clone());
    executor.write_tensor(bias_id, bias.clone());
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-matmul-bias"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_input(bias_resource)
    .with_output(out_resource.clone());

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let fused = executor.read_tensor(&out_resource.resource.id).unwrap();
    let unfused = add(&matmul(&a, &b, false, false).unwrap(), &bias).unwrap();
    assert_eq!(fused.shape, unfused.shape);
    assert_eq!(
        fused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        unfused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let half_accumulation = invocation.clone().with_attributes(BTreeMap::from([(
        "accumulation_dtype".to_string(),
        OperatorAttributeValue::DType(ComputeDType::Float16),
    )]));
    let rejected = executor.execute_invocation(advertisement, operator, &half_accumulation);
    assert_ne!(
        rejected.status,
        KernelResultStatus::Succeeded,
        "like matmul, matmul-bias only accumulates in f32"
    );
}

/// `matmul-residual` and `silu-mul` (`graph_fusion`) must be bit-identical
/// to the `matmul` + `residual-add` and `silu` + `mul` pairs they replace.
#[test]
fn reference_cpu_matmul_residual_and_silu_mul_are_bit_identical_to_their_pairs() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let catalog = initial_operator_catalog();
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1.3e-3)
            .collect()
    };
    let bits = |tensor: &HostTensor| tensor.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let run = |name: &str, inputs: Vec<(&str, HostTensor)>, out_shape: Vec<u64>| {
        let advertisement = reference_cpu_kernel_by_name(&advertisements, name);
        let operator = catalog.get(&advertisement.implemented_operator).unwrap();
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(format!("invocation-{name}")),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        );
        for (id, tensor) in inputs {
            let (resource_id, resource) =
                reference_cpu_resource(&format!("{name}-{id}"), tensor.shape.clone());
            executor.write_tensor(resource_id, tensor);
            invocation = invocation.with_input(resource);
        }
        let (_out_id, out_resource) = reference_cpu_resource(&format!("{name}-out"), out_shape);
        invocation = invocation.with_output(out_resource.clone());
        let result = executor.execute_invocation(advertisement, operator, &invocation);
        assert_eq!(result.status, KernelResultStatus::Succeeded, "{name}");
        executor.read_tensor(&out_resource.resource.id).unwrap()
    };

    let (m, k, n) = (3u64, 37u64, 21u64);
    let a = reference_cpu_host_tensor([m, k], values(m * k, 1));
    let b = reference_cpu_host_tensor([k, n], values(k * n, 2));
    let residual = reference_cpu_host_tensor([m, n], values(m * n, 3));
    let fused = run(
        "matmul-residual",
        vec![
            ("a", a.clone()),
            ("b", b.clone()),
            ("residual", residual.clone()),
        ],
        vec![m, n],
    );
    let unfused = residual_add(&residual, &matmul(&a, &b, false, false).unwrap()).unwrap();
    assert_eq!(bits(&fused), bits(&unfused));

    let gate = reference_cpu_host_tensor([m, n], values(m * n, 4));
    let up = reference_cpu_host_tensor([m, n], values(m * n, 5));
    let fused = run(
        "silu-mul",
        vec![("gate", gate.clone()), ("up", up.clone())],
        vec![m, n],
    );
    let unfused = mul(&silu(&gate), &up).unwrap();
    assert_eq!(bits(&fused), bits(&unfused));

    // `gated-matmul`: both matmuls of `a`, then their `silu-mul`.
    let gate_weight = reference_cpu_host_tensor([k, n], values(k * n, 6));
    let up_weight = reference_cpu_host_tensor([k, n], values(k * n, 7));
    let fused = run(
        "gated-matmul",
        vec![
            ("a", a.clone()),
            ("gate", gate_weight.clone()),
            ("up", up_weight.clone()),
        ],
        vec![m, n],
    );
    let unfused = mul(
        &silu(&matmul(&a, &gate_weight, false, false).unwrap()),
        &matmul(&a, &up_weight, false, false).unwrap(),
    )
    .unwrap();
    assert_eq!(bits(&fused), bits(&unfused));
}

/// `append-kv-history-in-place`: attention over the first `key_count` rows
/// of a store whose tail is NaN equals attention over exactly those rows,
/// and `kv-write` writes rows in place without touching the rest.
#[test]
fn key_count_attention_ignores_the_store_tail_and_kv_write_writes_in_place() {
    let width = 4u64;
    let values = |rows: u64, seed: u64| {
        (0..rows * width)
            .map(|i| (((i * 37 + seed * 11) % 17) as f32) / 17.0 - 0.5)
            .collect::<Vec<_>>()
    };
    let q = HostTensor::new([2, width], values(2, 1)).unwrap();
    let k = HostTensor::new([5, width], values(5, 2)).unwrap();
    let v = HostTensor::new([5, width], values(5, 3)).unwrap();
    let expected = attention(&q, &k, &v, 2, 2, Some(2), None, true).unwrap();

    let mut store_k = vec![f32::NAN; (8 * width) as usize];
    let mut store_v = vec![f32::NAN; (8 * width) as usize];
    store_k[..k.data.len()].copy_from_slice(&k.data);
    store_v[..v.data.len()].copy_from_slice(&v.data);
    let store_k = HostTensor::new([8, width], store_k).unwrap();
    let store_v = HostTensor::new([8, width], store_v).unwrap();
    let bounded = attention(
        &q,
        &leading_rows(&store_k, 5).unwrap(),
        &leading_rows(&store_v, 5).unwrap(),
        2,
        2,
        Some(2),
        None,
        true,
    )
    .unwrap();
    assert_eq!(bounded.data, expected.data);
    assert!(leading_rows(&store_k, 9).is_err());

    let store = HostTensor::new([4, 2], vec![0.0; 8]).unwrap();
    let rows = HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let written = kv_write(&store, &rows, 1).unwrap();
    assert_eq!(written.data, vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    assert!(kv_write(&store, &rows, 3).is_err(), "past the capacity");
    assert!(
        kv_write(&store, &HostTensor::new([1, 3], vec![0.0; 3]).unwrap(), 0).is_err(),
        "width mismatch"
    );
    let attention_advertisement = reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.implemented_operator.name() == "attention")
        .unwrap();
    assert!(
        attention_advertisement
            .id
            .features
            .contains(KEY_COUNT_FEATURE)
    );
}

/// `read_tensor_rows`' default: the requested rows of a rank-2 tensor,
/// nothing for a range past its end or a tensor of another rank.
#[test]
fn read_tensor_rows_returns_the_requested_rows_only() {
    let executor = ReferenceCpuExecutor::new();
    let id = TensorResourceId::new("rows");
    executor.write_tensor(
        id.clone(),
        HostTensor::new([3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    );
    let last = executor.read_tensor_rows(&id, 2, 1).unwrap();
    assert_eq!(last.shape, vec![1, 2]);
    assert_eq!(last.data, vec![5.0, 6.0]);
    let middle = executor.read_tensor_rows(&id, 0, 2).unwrap();
    assert_eq!(middle.data, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(executor.read_tensor_rows(&id, 2, 2).is_none());
    let flat = TensorResourceId::new("flat");
    executor.write_tensor(flat.clone(), HostTensor::new([4], vec![1.0; 4]).unwrap());
    assert!(executor.read_tensor_rows(&flat, 0, 1).is_none());
}

/// Llama 3.2 1B's `rope_scaling` (`config.json`).
const LLAMA_3_2_SCALING: RopeBandedFrequencyScaling = RopeBandedFrequencyScaling {
    factor: 32.0,
    low_freq_factor: 1.0,
    high_freq_factor: 4.0,
    original_context_length: 8192,
};

/// Hugging Face `_compute_llama3_parameters`, in `f64`.
fn hugging_face_llama3_inverse_frequency(
    scaling: &RopeBandedFrequencyScaling,
    inverse_frequency: f64,
) -> f64 {
    let original = scaling.original_context_length as f64;
    let low_wavelength = original / scaling.low_freq_factor;
    let high_wavelength = original / scaling.high_freq_factor;
    let wavelength = 2.0 * std::f64::consts::PI / inverse_frequency;
    let scaled = if wavelength > low_wavelength {
        inverse_frequency / scaling.factor
    } else {
        inverse_frequency
    };
    if wavelength < high_wavelength || wavelength > low_wavelength {
        return scaled;
    }
    let smooth = (original / wavelength - scaling.low_freq_factor)
        / (scaling.high_freq_factor - scaling.low_freq_factor);
    (1.0 - smooth) * scaled / scaling.factor + smooth * scaled
}

#[test]
fn llama3_frequency_scaling_matches_hugging_face() {
    let (base, dimension) = (500_000.0_f64, 64_usize);
    let mut regimes = [false; 3];
    for pair in 0..dimension / 2 {
        let inverse = base.powf(-2.0 * pair as f64 / dimension as f64);
        let expected = hugging_face_llama3_inverse_frequency(&LLAMA_3_2_SCALING, inverse);
        let actual = LLAMA_3_2_SCALING.scale_frequency(inverse as f32) as f64;
        assert!(
            (actual - expected).abs() <= expected * 1e-5,
            "pair {pair}: {actual} vs {expected}"
        );
        let ratio = expected / inverse;
        regimes[if ratio > 0.999 {
            0
        } else if ratio < 1.0 / 31.99 {
            2
        } else {
            1
        }] = true;
    }
    assert_eq!(regimes, [true; 3], "kept, smoothed and divided bands");
}

#[test]
fn rope_applies_llama3_frequency_scaling_per_pair() {
    let mut rng = Rng(0x11a3);
    let (rows, head_count, head_width) = (2_usize, 2_usize, 16_usize);
    let cols = head_count * head_width;
    let input = rng.tensor(rows as u64, cols as u64);
    let (base, offset) = (500_000.0_f32, 9_000_u64);
    let scaling = RopeBandedFrequencyScaling {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context_length: 64,
    };
    let rotated = rope_with_frequency_scaling(
        &input,
        base,
        1.0,
        head_width as u64,
        offset,
        head_count as u64,
        RopePairing::HalfSplit,
        Some(&scaling),
    )
    .unwrap();
    let half = head_width / 2;
    for row in 0..rows {
        let position = (offset as usize + row) as f32;
        for head in 0..head_count {
            let start = row * cols + head * head_width;
            for pair in 0..half {
                let frequency =
                    scaling.scale_frequency(base.powf(-2.0 * pair as f32 / head_width as f32));
                let (sin, cos) = (position * frequency).sin_cos();
                let (a, b) = (input.data[start + pair], input.data[start + pair + half]);
                assert_eq!(rotated.data[start + pair], a * cos - b * sin);
                assert_eq!(rotated.data[start + pair + half], a * sin + b * cos);
            }
        }
    }
    let unscaled = rope_with_pairing(
        &input,
        base,
        1.0,
        head_width as u64,
        offset,
        head_count as u64,
        RopePairing::HalfSplit,
    )
    .unwrap();
    assert_ne!(
        rotated.data, unscaled.data,
        "the scaling changes the rotation"
    );
}

#[test]
fn llama3_frequency_scaling_attributes_round_trip_and_reject_unknown_schemes() {
    let mut attributes = BTreeMap::new();
    assert_eq!(
        RopeBandedFrequencyScaling::from_attributes(&attributes),
        Ok(None)
    );
    LLAMA_3_2_SCALING.insert_attributes(&mut attributes);
    assert_eq!(
        RopeBandedFrequencyScaling::from_attributes(&attributes),
        Ok(Some(LLAMA_3_2_SCALING))
    );
    let mut yarn = attributes.clone();
    yarn.insert(
        "frequency_scaling".into(),
        OperatorAttributeValue::String("yarn".into()),
    );
    assert!(RopeBandedFrequencyScaling::from_attributes(&yarn).is_err());
    let mut missing = attributes.clone();
    missing.remove("low_frequency_factor");
    assert!(RopeBandedFrequencyScaling::from_attributes(&missing).is_err());
    let mut inverted = attributes;
    inverted.insert(
        "high_frequency_factor".into(),
        OperatorAttributeValue::Float(0.5),
    );
    assert!(RopeBandedFrequencyScaling::from_attributes(&inverted).is_err());
}

fn moe_fixture_value(seed: u64, index: usize) -> f32 {
    let x = (seed * 1_000_003 + index as u64 * 7919) % 2003;
    x as f32 / 2003.0 - 0.5
}

fn moe_fixture(shape: &[u64], seed: u64) -> HostTensor {
    let len = shape.iter().product::<u64>() as usize;
    HostTensor::new(
        shape.to_vec(),
        (0..len)
            .map(|i| moe_fixture_value(seed, i))
            .collect::<Vec<f32>>(),
    )
    .unwrap()
}

/// The columns `[first, first + count)` of a row-major `[rows, cols]` matrix.
fn columns(tensor: &HostTensor, first: u64, count: u64) -> HostTensor {
    let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
    let mut data = Vec::new();
    for row in 0..rows {
        let start = (row * cols + first) as usize;
        data.extend_from_slice(&tensor.data[start..start + count as usize]);
    }
    HostTensor::new([rows, count], data).unwrap()
}

#[test]
fn moe_route_picks_the_top_k_probabilities_with_ties_to_the_lower_expert() {
    let routed = moe_route(&[0.0, 2.0, 1.0, 2.0], 2, false);
    assert_eq!(routed.iter().map(|(e, _)| *e).collect::<Vec<_>>(), [1, 3]);
    let total: f32 = [0.0_f32, 2.0, 1.0, 2.0].iter().map(|x| x.exp()).sum();
    assert!((routed[0].1 - 2.0_f32.exp() / total).abs() < 1e-6);
    let normalized = moe_route(&[0.0, 2.0, 1.0, 2.0], 2, true);
    assert!((normalized[0].1 - 0.5).abs() < 1e-6);
    assert!((normalized[1].1 - 0.5).abs() < 1e-6);
}

/// `moe-experts` against an independent per-expert evaluation with the
/// plain matmul/silu/mul Kernels.
#[test]
fn moe_experts_matches_per_expert_dense_evaluation() {
    let (tokens, hidden, intermediate, experts, top_k) = (3_u64, 8_u64, 6_u64, 5_u64, 2_u64);
    let h = moe_fixture(&[tokens, hidden], 1);
    let logits = moe_fixture(&[tokens, experts], 2);
    let gate = moe_fixture(&[hidden, experts * intermediate], 3);
    let up = moe_fixture(&[hidden, experts * intermediate], 4);
    let down = moe_fixture(&[intermediate, experts * hidden], 5);
    for normalize in [false, true] {
        let routing = MoeRouting {
            experts,
            top_k,
            normalize,
        };
        let actual = moe_experts(&h, &logits, [&gate, &up, &down], routing).unwrap();
        assert_eq!(actual.shape, vec![tokens, hidden]);
        for token in 0..tokens {
            let x = HostTensor::new(
                [1, hidden],
                h.data[(token * hidden) as usize..((token + 1) * hidden) as usize].to_vec(),
            )
            .unwrap();
            let row_logits =
                &logits.data[(token * experts) as usize..((token + 1) * experts) as usize];
            let mut expected = vec![0.0_f32; hidden as usize];
            for (expert, weight) in moe_route(row_logits, top_k as usize, normalize) {
                let e = expert as u64;
                let g = matmul(
                    &x,
                    &columns(&gate, e * intermediate, intermediate),
                    false,
                    false,
                )
                .unwrap();
                let u = matmul(
                    &x,
                    &columns(&up, e * intermediate, intermediate),
                    false,
                    false,
                )
                .unwrap();
                let activated = mul(&silu(&g), &u).unwrap();
                let y = matmul(
                    &activated,
                    &columns(&down, e * hidden, hidden),
                    false,
                    false,
                )
                .unwrap();
                for (slot, value) in expected.iter_mut().zip(&y.data) {
                    *slot += weight * value;
                }
            }
            let row = &actual.data[(token * hidden) as usize..((token + 1) * hidden) as usize];
            for (a, e) in row.iter().zip(&expected) {
                assert!((a - e).abs() < 1e-5, "token {token}: {a} vs {e}");
            }
        }
    }
    assert!(
        moe_experts(
            &h,
            &logits,
            [&gate, &up, &down],
            MoeRouting {
                experts,
                top_k: experts + 1,
                normalize: false
            }
        )
        .is_err()
    );
}

#[test]
fn row_scale_scales_each_row_and_sigmoid_is_logistic() {
    let x = HostTensor::new([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let scale = HostTensor::new([2, 1], vec![2.0, -1.0]).unwrap();
    assert_eq!(
        row_scale(&x, &scale).unwrap().data,
        vec![2.0, 4.0, 6.0, -4.0, -5.0, -6.0]
    );
    assert!(row_scale(&x, &HostTensor::new([3, 1], vec![1.0; 3]).unwrap()).is_err());
    let s = sigmoid(&HostTensor::new([2], vec![0.0, 2.0]).unwrap());
    assert_eq!(s.data[0], 0.5);
    assert!((s.data[1] - 1.0 / (1.0 + (-2.0_f32).exp())).abs() < 1e-7);
}

/// Splitting a `moe-experts` layer's experts across Devices: each share
/// routes over every expert but sums only the experts it holds, and the
/// shares add up to the whole layer.
#[test]
fn moe_expert_shares_add_up_to_the_whole_layer() {
    let (tokens, hidden, intermediate, experts, top_k) = (4_u64, 8_u64, 6_u64, 5_u64, 3_u64);
    let h = moe_fixture(&[tokens, hidden], 11);
    let logits = moe_fixture(&[tokens, experts], 12);
    let gate = moe_fixture(&[hidden, experts * intermediate], 13);
    let up = moe_fixture(&[hidden, experts * intermediate], 14);
    let down = moe_fixture(&[intermediate, experts * hidden], 15);
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let whole = moe_experts(&h, &logits, [&gate, &up, &down], routing).unwrap();
    let mut summed = vec![0.0_f32; whole.data.len()];
    for (first, count) in [(0_u64, 2_u64), (2, 3)] {
        let share = moe_experts_local(
            &h,
            &logits,
            [
                &columns(&gate, first * intermediate, count * intermediate),
                &columns(&up, first * intermediate, count * intermediate),
                &columns(&down, first * hidden, count * hidden),
            ],
            routing,
            first,
            count,
        )
        .unwrap();
        for (slot, value) in summed.iter_mut().zip(&share.data) {
            *slot += value;
        }
    }
    for (a, e) in summed.iter().zip(&whole.data) {
        assert!((a - e).abs() < 1e-5, "{a} vs {e}");
    }
    // A share reaching past the last expert is refused.
    assert!(moe_experts_local(&h, &logits, [&gate, &up, &down], routing, 1, experts).is_err());
}

#[test]
fn first_native_native_execution_evidence_requires_registry_kernel_and_reference_cpu_path() {
    let report = first_native_report_fixture(REFERENCE_CPU_PROVIDER_NAME);
    assert!(validate_first_native_native_execution_evidence(&report).is_ok());

    let mut missing_kernel_evidence = report.clone();
    missing_kernel_evidence.kernel_coverage.clear();
    assert!(matches!(
        validate_first_native_native_execution_evidence(&missing_kernel_evidence),
        Err(E2eConformanceError::KernelCoverageMissing { .. })
    ));

    let non_reference_provider = first_native_report_fixture("candle-provider");
    assert!(matches!(
        validate_first_native_native_execution_evidence(&non_reference_provider),
        Err(E2eConformanceError::BoundaryViolation { .. })
    ));
}

#[test]
fn first_native_native_execution_evidence_rejects_shortcut_reports() {
    let mut report = first_native_report_fixture(REFERENCE_CPU_PROVIDER_NAME);
    report
        .test_cases
        .retain(|test| test.name != "success-path-no-shortcut-validated");

    assert!(matches!(
        validate_first_native_native_execution_evidence(&report),
        Err(E2eConformanceError::BoundaryViolation { .. })
    ));
}

/// `reach-architecture-freeze-1` task 5.4/5.5: a real Operator with more
/// than one declared output ("split") dispatched through the same generic
/// `KernelInvocation`/`execute_invocation` path every other Kernel uses,
/// proving `KernelInvocation.outputs: Vec<..>` and
/// `store_output(invocation, index, ..)` actually produce a distinct,
/// independently-readable resource per declared output -- not just that
/// the types allow more than one.
#[test]
fn reference_cpu_split_kernel_produces_a_dedicated_resource_per_output() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "split")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();

    let (input_id, input_resource) = reference_cpu_resource("split-in", [2, 4]);
    let (_left_id, left_resource) = reference_cpu_resource("split-left", [2, 2]);
    let (_right_id, right_resource) = reference_cpu_resource("split-right", [2, 2]);
    executor.write_tensor(
        input_id,
        reference_cpu_host_tensor([2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-split"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(input_resource)
    .with_output(left_resource.clone())
    .with_output(right_resource.clone());

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(
        result.updated_resources.len(),
        2,
        "split must report both output resources as updated, not just one"
    );

    let left = executor.read_tensor(&left_resource.resource.id).unwrap();
    let right = executor.read_tensor(&right_resource.resource.id).unwrap();
    assert_eq!(left.shape, vec![2, 2]);
    assert_eq!(right.shape, vec![2, 2]);
    // Each row of the [2, 4] input splits into its first-half/second-half
    // elements, landing in two independently-readable resources.
    assert_eq!(left.data, vec![1.0, 2.0, 5.0, 6.0]);
    assert_eq!(right.data, vec![3.0, 4.0, 7.0, 8.0]);
}

#[test]
fn reference_cpu_execution_tracks_output_through_memory_manager() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (a_id, a_resource) = reference_cpu_resource("mm-a", [2, 2]);
    let (b_id, b_resource) = reference_cpu_resource("mm-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("mm-out", [2, 2]);
    executor.write_tensor(
        a_id,
        reference_cpu_host_tensor([2, 2], [1.0, 0.0, 0.0, 1.0]),
    );
    executor.write_tensor(
        b_id,
        reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
    );

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-memory"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource.clone());

    let result = executor.execute_invocation_with_memory_manager(
        advertisement,
        operator,
        &invocation,
        &mut memory,
    );
    assert_eq!(result.status, KernelResultStatus::Succeeded);

    let residency = memory
        .tensor_residency(&out_resource.resource.id)
        .expect("Memory Manager should record residency for the output tensor");
    assert!(residency.provider_owned);
    assert!(residency.allocation.is_some());
    assert!(memory.allocations().next().is_some());
}

/// `implement-device-resident-multi-step-cuda-decode` task 4.4:
/// `copy_tensor_admitted` duplicates a resource's bytes to a fresh
/// identity, admitted the same way `write_tensor_admitted` already is.
#[test]
fn reference_cpu_copy_tensor_admitted_duplicates_bytes_to_a_fresh_identity() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::default();
    let source_id = TensorResourceId::new("copy-source");
    executor
        .write_tensor_admitted(
            &mut memory,
            source_id.clone(),
            reference_cpu_host_tensor([2, 2], [1.0, 2.0, 3.0, 4.0]),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("source write succeeds");

    let dest_id = TensorResourceId::new("copy-destination");
    executor
        .copy_tensor_admitted(
            &mut memory,
            &source_id,
            dest_id.clone(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("copy succeeds");

    assert_eq!(
        executor
            .read_tensor(&dest_id)
            .expect("destination resource is present")
            .data,
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn reference_cpu_releases_admitted_output_reservation_when_kernel_execution_fails() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul")
        .unwrap();
    let catalog = initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());

    let (_a_id, a_resource) = reference_cpu_resource("mem-release-a", [2, 2]);
    let (_b_id, b_resource) = reference_cpu_resource("mem-release-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("mem-release-out", [2, 2]);
    // Inputs are intentionally left unwritten so the Kernel itself fails
    // (`input_tensor` finds no materialized data) after admission already
    // succeeded, exercising the rollback path rather than the admission
    // rejection path.

    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-memory-release"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(a_resource)
    .with_input(b_resource)
    .with_output(out_resource);

    let result = executor.execute_invocation_with_memory_manager(
        advertisement,
        operator,
        &invocation,
        &mut memory,
    );
    assert_eq!(result.status, KernelResultStatus::Failed);
    assert!(
        !memory
            .allocations()
            .any(|allocation| allocation.state == MemoryAllocationState::Active),
        "the output reservation admitted before dispatch must be released when the Kernel itself fails"
    );
}

/// `bind-model-loading-evidence-to-validated-artifact`: closes the
/// companion P1 the same audit round identified -- a Provider that never
/// implements host-memory tensor readback (`read_tensor` always returning
/// `None`, its documented default) must still be able to reach
/// `weights_materialized: true` through the authorized transaction, since
/// readiness derivation no longer calls `read_tensor` at all.
/// `TestProviderExecutionApi` does not override `write_tensor`/
/// `read_tensor`, so it inherits the trait's real default bodies -- a
/// faithful stand-in for a device-only Provider, not a mock that merely
/// asserts it was never called.
#[test]
fn inference_api_warm_model_instance_reaches_ready_without_provider_read_tensor_support() {
    let mut provider = TestProvider::new(REFERENCE_CPU_PROVIDER_NAME);
    provider.execution_api = Some(Arc::new(TestProviderExecutionApi::new()));
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .unwrap();
    let mut definition = model_instance_definition();
    definition.placement = ModelInstancePlacement::new(
        ResourceAffinity::new(FallbackClass::Transparent)
            .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)),
    );
    let instance = runtime.model_instances_mut().create(definition).unwrap();

    // Confirm this Provider genuinely does not support host readback,
    // rather than assuming the trait default -- if a future change to
    // `TestProviderExecutionApi` overrides `read_tensor`, this assertion
    // (not just the one below) would catch that this test no longer tests
    // what it claims to.
    let probe_resource = TensorResourceId::new("probe");
    let executor = runtime
        .providers()
        .provider(REFERENCE_CPU_PROVIDER_NAME)
        .and_then(|provider| provider.execution_api())
        .unwrap();
    executor
        .write_tensor(probe_resource.clone(), HostTensor::new([1], [0.0]).unwrap())
        .unwrap();
    assert!(executor.read_tensor(&probe_resource).is_none());

    let weights = BTreeMap::from([("weight".to_string(), HostTensor::new([1], [0.0]).unwrap())]);
    materialize_model_instance_weights(&mut runtime, &instance, "test", &weights).unwrap();

    let status = model_instance_status(&runtime, &instance).unwrap();
    assert_eq!(status.lifecycle, ModelInstanceLifecycleState::Ready);
    assert!(status.readiness.accepts_generation());
}

/// Task 6.6: a payload-read failure partway through a streaming attempt
/// rolls back every tensor staged so far in that attempt -- no orphan
/// Provider tensor, no leaked Memory Manager allocation -- exercised at
/// the first, middle, and last tensor in a three-tensor manifest.
#[test]
fn stream_materialize_model_instance_weights_rolls_back_on_failure_at_any_position() {
    for failing_tensor in ["weight.a", "weight.b", "weight.c"] {
        let (mut runtime, instance, manifest, executor) = streaming_materialization_fixture();
        let payload_source = RecordingPayloadSource::new(streaming_fixture_payload_bytes())
            .failing_for(failing_tensor);
        let active_allocations_before = active_allocation_bytes(&runtime);

        let error = stream_materialize_model_instance_weights(
            &mut runtime,
            &instance,
            "test",
            &manifest.tensors,
            &payload_source,
        )
        .expect_err(&format!(
            "a payload failure for '{failing_tensor}' must propagate"
        ));
        assert!(matches!(
            error,
            InferenceApiError::ModelLoadingFailed { .. }
        ));

        assert_ne!(
            runtime.model_instance(&instance).unwrap().lifecycle(),
            ModelInstanceLifecycleState::Ready,
            "failing on '{failing_tensor}' must not leave the instance Ready"
        );
        assert_eq!(
            active_allocation_bytes(&runtime),
            active_allocations_before,
            "failing on '{failing_tensor}' must leave no leaked Memory Manager allocation"
        );
        for tensor in &manifest.tensors {
            let resource_id =
                TensorResourceId::new(format!("model.{instance}.weight.{}", tensor.name));
            assert!(
                executor.read_tensor(&resource_id).is_none(),
                "failing on '{failing_tensor}' must leave no orphan Provider tensor for '{}'",
                tensor.name
            );
        }
    }
}

// `extend-portable-operator-attributes`: every new attribute and operand
// form, run as a Kernel invocation (so the catalog validates it too) and
// compared with an independent computation.

/// Runs the Reference CPU Kernel for `operator` on `inputs`, returning its
/// output, or `None` when the invocation fails.
fn invoke_extended(
    operator: &str,
    inputs: &[HostTensor],
    output_shape: &[u64],
    attributes: &[(&str, OperatorAttributeValue)],
) -> Option<HostTensor> {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, operator);
    let catalog = initial_operator_catalog();
    let spec = catalog.get(&advertisement.implemented_operator).unwrap();
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new(format!("extended-{operator}")),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (index, tensor) in inputs.iter().enumerate() {
        let (id, resource) = reference_cpu_resource(
            &format!("extended-{operator}-in{index}"),
            tensor.shape.clone(),
        );
        executor.write_tensor(id, tensor.clone());
        invocation = invocation.with_input(resource);
    }
    let (out_id, out_resource) =
        reference_cpu_resource(&format!("extended-{operator}-out"), output_shape.to_vec());
    invocation = invocation.with_output(out_resource).with_attributes(
        attributes
            .iter()
            .map(|(name, value)| ((*name).to_string(), value.clone()))
            .collect(),
    );
    if advertisement.workspace.required {
        let mut memory = MemoryManager::new(MemoryManagerConfig::default());
        invocation =
            invocation.with_workspace(executor.allocate_workspace(&mut memory, 4096).unwrap());
    }
    let result = executor.execute_invocation(advertisement, spec, &invocation);
    (result.status == KernelResultStatus::Succeeded)
        .then(|| executor.read_tensor(&out_id))
        .flatten()
}

fn assert_all_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= 1e-5, "value {index}: {a} vs {e}");
    }
}

fn float(value: f64) -> OperatorAttributeValue {
    OperatorAttributeValue::Float(value)
}

fn text(value: &str) -> OperatorAttributeValue {
    OperatorAttributeValue::String(value.into())
}

#[test]
fn l2_normalize_kernel_checks_values_and_output_descriptor() {
    let input = reference_cpu_host_tensor([2, 3], [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    let attrs = [("epsilon", OperatorAttributeValue::Float(1e-12))];
    let output = invoke_extended(
        "l2-normalize",
        std::slice::from_ref(&input),
        &[2, 3],
        &attrs,
    )
    .unwrap();
    assert_all_close(&output.data, &[0.6, 0.8, 0.0, 0.0, 0.0, 0.0]);
    assert!(invoke_extended("l2-normalize", &[input], &[3, 2], &attrs).is_none());
}

#[test]
fn l2_normalize_rejects_an_aliased_output_without_changing_the_input() {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let advertisements = provider.kernel_advertisements();
    let advertisement = reference_cpu_kernel_by_name(&advertisements, "l2-normalize");
    let catalog = initial_operator_catalog();
    let spec = catalog.get(&advertisement.implemented_operator).unwrap();
    let input = reference_cpu_host_tensor([1, 2], [3.0, 4.0]);
    let (id, resource) = reference_cpu_resource("l2-alias", vec![1, 2]);
    executor.write_tensor(id.clone(), input.clone());
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("l2-alias"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource.clone())
    .with_output(resource)
    .with_attributes(BTreeMap::from([(
        "epsilon".into(),
        OperatorAttributeValue::Float(1e-12),
    )]));
    let result = executor.execute_invocation(advertisement, spec, &invocation);
    assert_eq!(result.status, KernelResultStatus::Failed);
    assert_eq!(executor.read_tensor(&id), Some(input));
}

#[test]
fn flatten_heads_kernel_checks_the_output_descriptor() {
    let input = reference_cpu_host_tensor([2, 2, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let output =
        invoke_extended("flatten-heads", std::slice::from_ref(&input), &[2, 4], &[]).unwrap();
    assert_eq!(output.data, input.data);
    assert!(invoke_extended("flatten-heads", &[input], &[2, 3], &[]).is_none());
}

#[test]
fn position_range_kernel_checks_offset_and_output_shape() {
    let input = reference_cpu_host_tensor([2, 2], [9.0, -3.0, 2.0, 1.0]);
    let offset = [("position_offset", OperatorAttributeValue::Integer(12))];
    assert_eq!(
        invoke_extended(
            "position-range",
            std::slice::from_ref(&input),
            &[2],
            &offset
        )
        .unwrap()
        .data,
        [12.0, 13.0]
    );
    assert!(
        invoke_extended(
            "position-range",
            std::slice::from_ref(&input),
            &[1],
            &offset
        )
        .is_none()
    );
    assert!(invoke_extended("position-range", std::slice::from_ref(&input), &[2], &[]).is_none());
    assert!(
        invoke_extended(
            "position-range",
            &[input],
            &[2],
            &[(
                "position_offset",
                OperatorAttributeValue::Integer(16_777_215)
            )],
        )
        .is_none()
    );
}

#[test]
fn attention_scale_replaces_the_inverse_square_root() {
    // One head of width 2, three keys, the last query row, causal.
    let q = reference_cpu_host_tensor([1, 2], [0.5, -1.0]);
    let k = reference_cpu_host_tensor([3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let v = reference_cpu_host_tensor([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let attributes = [
        ("head_count", OperatorAttributeValue::Integer(1)),
        ("head_dimension", OperatorAttributeValue::Integer(2)),
        ("causal", OperatorAttributeValue::Boolean(true)),
        ("scale", float(1.0)),
    ];
    let actual = invoke_extended(
        "attention",
        &[q.clone(), k.clone(), v.clone()],
        &[1, 2],
        &attributes,
    )
    .expect("attention with a scale runs");
    // Scores q . k_j, unscaled; softmax; weighted V.
    let scores: Vec<f32> = (0..3)
        .map(|j| q.data[0] * k.data[2 * j] + q.data[1] * k.data[2 * j + 1])
        .collect();
    let max = scores.iter().cloned().fold(f32::MIN, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f32 = weights.iter().sum();
    let expected: Vec<f32> = (0..2)
        .map(|c| (0..3).map(|j| weights[j] / total * v.data[2 * j + c]).sum())
        .collect();
    assert_all_close(&actual.data, &expected);
    // Absent, the default `1/sqrt(2)` gives a different result.
    let unscaled = invoke_extended("attention", &[q, k, v], &[1, 2], &attributes[..3]).unwrap();
    assert!(unscaled.data != actual.data);
}

#[test]
fn partial_rope_rotates_only_its_share_of_pairs() {
    // One head of width 8, `half_split` pairs (i, i + 4), position 3: with
    // a factor of 0.25 only pair 0 rotates, with frequency base^0 = 1.
    let input = reference_cpu_host_tensor([1, 8], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let attributes = [
        ("base", float(10000.0)),
        ("dimension", OperatorAttributeValue::Integer(8)),
        ("rotation_pairing", text("half_split")),
        ("position_offset", OperatorAttributeValue::Integer(3)),
        ("partial_rotary_factor", float(0.25)),
    ];
    let actual =
        invoke_extended("rope", std::slice::from_ref(&input), &[1, 8], &attributes).unwrap();
    let (sin, cos) = 3.0_f32.sin_cos();
    let mut expected = input.data.clone();
    expected[0] = input.data[0] * cos - input.data[4] * sin;
    expected[4] = input.data[0] * sin + input.data[4] * cos;
    assert_all_close(&actual.data, &expected);
    // A factor of 1 is ordinary RoPE; one outside (0, 1] is refused.
    let mut full = attributes.clone();
    full[4].1 = float(1.0);
    assert_eq!(
        invoke_extended("rope", std::slice::from_ref(&input), &[1, 8], &full).unwrap(),
        invoke_extended(
            "rope",
            std::slice::from_ref(&input),
            &[1, 8],
            &attributes[..4]
        )
        .unwrap()
    );
    full[4].1 = float(1.5);
    assert!(invoke_extended("rope", &[input], &[1, 8], &full).is_none());
}

#[test]
fn gelu_accepts_only_its_tanh_approximation() {
    let input = reference_cpu_host_tensor([1, 3], [-1.0, 0.5, 2.0]);
    let tanh = invoke_extended(
        "gelu",
        std::slice::from_ref(&input),
        &[1, 3],
        &[("approximate", text("tanh"))],
    )
    .unwrap();
    let expected: Vec<f32> = input
        .data
        .iter()
        .map(|&x| crate::operator_semantics::gelu_tanh(x))
        .collect();
    assert_all_close(&tanh.data, &expected);
    assert!(invoke_extended("gelu", &[input], &[1, 3], &[("approximate", text("none"))]).is_none());
}

#[test]
fn per_head_and_scale_less_rmsnorm_normalize_each_block() {
    let input = reference_cpu_host_tensor([1, 4], [1.0, 3.0, -2.0, 2.0]);
    let weight = reference_cpu_host_tensor([2], [0.5, 2.0]);
    let epsilon = 1e-6_f64;
    let heads = [
        ("epsilon", float(epsilon)),
        ("head_count", OperatorAttributeValue::Integer(2)),
        ("head_dimension", OperatorAttributeValue::Integer(2)),
    ];
    let normalize = |block: &[f32], weight: &[f32]| -> Vec<f32> {
        let mean = block.iter().map(|x| x * x).sum::<f32>() / block.len() as f32;
        let factor = 1.0 / (mean + epsilon as f32).sqrt();
        block
            .iter()
            .zip(weight)
            .map(|(x, w)| x * factor * w)
            .collect()
    };
    let per_head =
        invoke_extended("rmsnorm", &[input.clone(), weight.clone()], &[1, 4], &heads).unwrap();
    let expected = [
        normalize(&input.data[..2], &weight.data),
        normalize(&input.data[2..], &weight.data),
    ]
    .concat();
    assert_all_close(&per_head.data, &expected);

    let scale_less = invoke_extended(
        "rmsnorm",
        std::slice::from_ref(&input),
        &[1, 4],
        &heads[..1],
    )
    .unwrap();
    assert_all_close(&scale_less.data, &normalize(&input.data, &[1.0; 4]));
    let both = invoke_extended("rmsnorm", std::slice::from_ref(&input), &[1, 4], &heads).unwrap();
    assert_all_close(
        &both.data,
        &[
            normalize(&input.data[..2], &[1.0; 2]),
            normalize(&input.data[2..], &[1.0; 2]),
        ]
        .concat(),
    );
    // Heads that do not tile the row are refused, and so is a non-positive
    // head attribute, with or without its partner.
    let mut wrong = heads.clone();
    wrong[2].1 = OperatorAttributeValue::Integer(3);
    assert!(invoke_extended("rmsnorm", std::slice::from_ref(&input), &[1, 4], &wrong).is_none());
    for attributes in [
        vec![
            ("epsilon", float(epsilon)),
            ("head_count", OperatorAttributeValue::Integer(-2)),
            ("head_dimension", OperatorAttributeValue::Integer(-2)),
        ],
        vec![
            ("epsilon", float(epsilon)),
            ("head_count", OperatorAttributeValue::Integer(-1)),
        ],
        vec![
            ("epsilon", float(epsilon)),
            ("head_dimension", OperatorAttributeValue::Integer(0)),
        ],
    ] {
        assert!(
            invoke_extended(
                "rmsnorm",
                std::slice::from_ref(&input),
                &[1, 4],
                &attributes
            )
            .is_none(),
            "{attributes:?}"
        );
    }
}

#[test]
fn softcap_and_scale_activations() {
    let input = reference_cpu_host_tensor([1, 3], [-10.0, 0.5, 40.0]);
    let softcap = invoke_extended(
        "activation",
        std::slice::from_ref(&input),
        &[1, 3],
        &[("kind", text("softcap")), ("cap", float(30.0))],
    )
    .unwrap();
    let expected: Vec<f32> = input
        .data
        .iter()
        .map(|x| 30.0 * (x / 30.0).tanh())
        .collect();
    assert_all_close(&softcap.data, &expected);
    let scaled = invoke_extended(
        "activation",
        std::slice::from_ref(&input),
        &[1, 3],
        &[("kind", text("scale")), ("factor", float(0.25))],
    )
    .unwrap();
    assert_all_close(&scaled.data, &[-2.5, 0.125, 10.0]);
    // A non-positive cap, or a kind without its value, is refused.
    for attributes in [
        vec![("kind", text("softcap")), ("cap", float(0.0))],
        vec![("kind", text("softcap"))],
        vec![("kind", text("scale"))],
    ] {
        assert!(
            invoke_extended(
                "activation",
                std::slice::from_ref(&input),
                &[1, 3],
                &attributes
            )
            .is_none()
        );
    }
}

#[test]
fn embedding_scale_multiplies_the_gathered_rows() {
    let table = reference_cpu_host_tensor([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let ids = reference_cpu_host_tensor([2], [2.0, 0.0]);
    let rows = invoke_extended(
        "embedding",
        &[table, ids],
        &[2, 2],
        &[("scale", float(1.5))],
    )
    .unwrap();
    assert_all_close(&rows.data, &[7.5, 9.0, 1.5, 3.0]);
}

#[test]
fn mul_broadcasts_a_one_value_second_operand() {
    let a = reference_cpu_host_tensor([2, 2], [1.0, -2.0, 3.0, 4.0]);
    let product = invoke_extended(
        "mul",
        &[a.clone(), reference_cpu_host_tensor([1], [0.5])],
        &[2, 2],
        &[],
    )
    .unwrap();
    assert_all_close(&product.data, &[0.5, -1.0, 1.5, 2.0]);
    // Any other mismatched shape is refused.
    assert!(
        invoke_extended(
            "mul",
            &[a, reference_cpu_host_tensor([2], [1.0, 2.0])],
            &[2, 2],
            &[]
        )
        .is_none()
    );
}

#[test]
fn moe_experts_gelu_activation_and_per_expert_scale() {
    // Two experts of intermediate size 1 over a hidden size of 2, top 1.
    let h = reference_cpu_host_tensor([1, 2], [1.0, -0.5]);
    let logits = reference_cpu_host_tensor([1, 2], [0.1, 2.0]);
    let gate = reference_cpu_host_tensor([2, 2], [0.5, 1.0, -1.0, 2.0]);
    let up = reference_cpu_host_tensor([2, 2], [1.0, 0.5, 0.25, -1.0]);
    let down = reference_cpu_host_tensor([1, 4], [1.0, 2.0, -1.0, 3.0]);
    let per_expert_scale = reference_cpu_host_tensor([2], [10.0, 0.5]);
    let attributes = [
        ("experts", OperatorAttributeValue::Integer(2)),
        ("top_k", OperatorAttributeValue::Integer(1)),
        ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
        ("activation", text("gelu_tanh")),
    ];
    let actual = invoke_extended(
        "moe-experts",
        &[h.clone(), logits, gate, up, down, per_expert_scale],
        &[1, 2],
        &attributes,
    )
    .unwrap();
    // Expert 1 wins (renormalized weight 1): gate column 1 and up column 1.
    let g = h.data[0] * 1.0 + h.data[1] * 2.0;
    let u = h.data[0] * 0.5 + -h.data[1];
    let activated = crate::operator_semantics::gelu_tanh(g) * u;
    // down's expert-1 columns are [2, 3] of row 0; scaled by 0.5.
    let expected = [-activated * 0.5, activated * 3.0 * 0.5];
    assert_all_close(&actual.data, &expected);
    let mut unknown = attributes.clone();
    unknown[3].1 = text("relu");
    assert!(
        invoke_extended(
            "moe-experts",
            &[h, reference_cpu_host_tensor([1, 2], [0.1, 2.0])],
            &[1, 2],
            &unknown,
        )
        .is_none()
    );
}

#[test]
fn sigmoid_moe_kernel_uses_biased_group_selection_and_unbiased_weights() {
    // The selected experts and weights below come from the independent
    // Transformers GLM router fixture. Every expert applies silu(1) and
    // produces its one-based index, making incorrect selection observable.
    let inputs = vec![
        reference_cpu_host_tensor([1, 1], [1.0]),
        reference_cpu_host_tensor([1, 8], [2.0, -1.0, 0.2, -2.0, 1.0, 0.1, -1.0, 0.4]),
        reference_cpu_host_tensor([1, 8], [1.0; 8]),
        reference_cpu_host_tensor([1, 8], [1.0; 8]),
        reference_cpu_host_tensor([1, 8], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        reference_cpu_host_tensor([8], [-0.9, 0.4, 0.0, 0.0, 0.0, 0.3, 0.1, 0.2]),
    ];
    let attributes = vec![
        ("experts", OperatorAttributeValue::Integer(8)),
        ("top_k", OperatorAttributeValue::Integer(2)),
        ("routing_scoring", text("sigmoid")),
        ("routing_normalization", text("always")),
        ("routing_scale", float(2.45)),
        ("routing_group_count", OperatorAttributeValue::Integer(2)),
        ("routing_group_selected", OperatorAttributeValue::Integer(1)),
    ];
    let actual = invoke_extended("moe-experts", &inputs, &[1, 1], &attributes).unwrap();
    let silu_one = 1.0 / (1.0 + (-1.0_f32).exp());
    let expected = silu_one * (6.0 * 1.144_644_5 + 8.0 * 1.305_355_7);
    assert_all_close(&actual.data, &[expected]);

    // The seventh input is a distinct per-expert output scale.
    let mut scaled_inputs = inputs.clone();
    scaled_inputs.push(reference_cpu_host_tensor(
        [8],
        [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.5],
    ));
    let scaled = invoke_extended("moe-experts", &scaled_inputs, &[1, 1], &attributes).unwrap();
    let expected_scaled = silu_one * (6.0 * 2.0 * 1.144_644_5 + 8.0 * 0.5 * 1.305_355_7);
    assert_all_close(&scaled.data, &[expected_scaled]);

    let mut wrong_bias = inputs.clone();
    wrong_bias[5] = reference_cpu_host_tensor([1, 8], [0.0; 8]);
    assert!(invoke_extended("moe-experts", &wrong_bias, &[1, 1], &attributes).is_none());
    assert!(invoke_extended("moe-experts", &inputs[..5], &[1, 1], &attributes).is_none());
    let mut invalid = attributes.clone();
    invalid[6].1 = OperatorAttributeValue::Integer(3);
    assert!(invoke_extended("moe-experts", &inputs, &[1, 1], &invalid).is_none());
    invalid = attributes.clone();
    invalid[3].1 = text("unknown");
    assert!(invoke_extended("moe-experts", &inputs, &[1, 1], &invalid).is_none());
}

#[test]
fn sigmoid_moe_kernel_distinguishes_glm_and_olala_top_one() {
    let inputs = vec![
        reference_cpu_host_tensor([1, 1], [1.0]),
        reference_cpu_host_tensor([1, 4], [0.3, -0.5, 2.0, -0.2]),
        reference_cpu_host_tensor([1, 4], [1.0; 4]),
        reference_cpu_host_tensor([1, 4], [1.0; 4]),
        reference_cpu_host_tensor([1, 4], [1.0, 2.0, 3.0, 4.0]),
        reference_cpu_host_tensor([4], [0.0, 1.0, -1.0, 0.1]),
    ];
    let mut attributes = vec![
        ("experts", OperatorAttributeValue::Integer(4)),
        ("top_k", OperatorAttributeValue::Integer(1)),
        ("routing_scoring", text("sigmoid")),
        ("routing_normalization", text("always")),
        ("routing_scale", float(2.45)),
        ("routing_group_count", OperatorAttributeValue::Integer(2)),
        ("routing_group_selected", OperatorAttributeValue::Integer(2)),
    ];
    let glm = invoke_extended("moe-experts", &inputs, &[1, 1], &attributes).unwrap();
    let silu_one = 1.0 / (1.0 + (-1.0_f32).exp());
    assert_all_close(&glm.data, &[silu_one * 2.0 * 2.45]);
    attributes[3].1 = text("multiple");
    attributes.truncate(5);
    let olala = invoke_extended("moe-experts", &inputs, &[1, 1], &attributes).unwrap();
    assert_all_close(&olala.data, &[silu_one * 2.0 * 0.924_974_7]);
}

// `cache-latent-attention-history`: absorbed decode attention over a
// latent history equals the expanded form's attention.

/// One query row of expanded multi-head latent attention (each head's key
/// `[c_kv W_UK_h | k_pe]`, value `c_kv W_UV_h`) equals the absorbed form:
/// queries `[q_nope_h W_UK_h^T | q_pe_h]` (`batched-matmul`), one shared key
/// head `[c_kv | k_pe]` read as V too (`value_head_stride`), and each head's
/// latent output times `W_UV_h` (`batched-matmul`).
#[test]
fn absorbed_latent_attention_matches_the_expanded_form() {
    let (heads, nope, rope, latent, value, keys) = (3usize, 4usize, 2usize, 5usize, 3usize, 4usize);
    let values = |count: usize, seed: f32| -> Vec<f32> {
        (0..count).map(|i| (i as f32 * 0.37 + seed).sin()).collect()
    };
    let tensor = |rows: usize, cols: usize, seed: f32| {
        reference_cpu_host_tensor([rows as u64, cols as u64], values(rows * cols, seed))
    };
    let c_kv = tensor(keys, latent, 0.2);
    let k_pe = tensor(keys, rope, 0.9);
    let q_nope = tensor(1, heads * nope, 1.4);
    let q_pe = tensor(1, heads * rope, 2.1);
    // `[in, out]` up-projections: `k_nope_proj [L, H*n]`, `v_proj [L, H*v]`.
    let k_nope_proj = tensor(latent, heads * nope, 2.6);
    let v_proj = tensor(latent, heads * value, 3.3);
    let scale = 0.35_f32;
    let integer = |value: usize| OperatorAttributeValue::Integer(value as i64);
    let concat = |first: &HostTensor,
                  second: &HostTensor,
                  head_count: usize,
                  second_heads: usize,
                  width: usize| {
        invoke_extended(
            "concat",
            &[first.clone(), second.clone()],
            &[first.shape[0], (head_count * width) as u64],
            &[
                ("axis", OperatorAttributeValue::String("heads".into())),
                ("head_count", integer(head_count)),
                ("second_head_count", integer(second_heads)),
            ],
        )
    };

    // Expanded: every head's key and value from the latent.
    let k_nope = matmul(&c_kv, &k_nope_proj, false, false).unwrap();
    let v = matmul(&c_kv, &v_proj, false, false).unwrap();
    let k = concat(&k_nope, &k_pe, heads, 1, nope + rope).expect("expanded keys");
    let q = concat(&q_nope, &q_pe, heads, heads, nope + rope).expect("expanded queries");
    let expanded = invoke_extended(
        "attention",
        &[q, k, v],
        &[1, (heads * value) as u64],
        &[
            ("head_count", integer(heads)),
            ("head_dimension", integer(nope + rope)),
            ("value_head_dimension", integer(value)),
            ("causal", OperatorAttributeValue::Boolean(true)),
            ("scale", float(scale as f64)),
        ],
    )
    .expect("expanded attention");

    // Absorbed: the up-projection's key and value rows as a checkpoint
    // stores them (`[out, in]`): `k_absorb [H*n, L]`, group h being
    // `W_UK_h^T`, and `v_absorb [H*v, L]`, group h being `W_UV_h^T`, read
    // transposed.
    let mut k_absorb = Vec::with_capacity(heads * nope * latent);
    let mut v_absorb = Vec::with_capacity(heads * value * latent);
    for head in 0..heads {
        for i in 0..nope {
            for l in 0..latent {
                k_absorb.push(k_nope_proj.data[l * heads * nope + head * nope + i]);
            }
        }
        for j in 0..value {
            for l in 0..latent {
                v_absorb.push(v_proj.data[l * heads * value + head * value + j]);
            }
        }
    }
    let k_absorb = reference_cpu_host_tensor([(heads * nope) as u64, latent as u64], k_absorb);
    let v_absorb = reference_cpu_host_tensor([(heads * value) as u64, latent as u64], v_absorb);
    let group_count = [("group_count", integer(heads))];
    let q_latent = invoke_extended(
        "batched-matmul",
        &[q_nope.clone(), k_absorb],
        &[1, (heads * latent) as u64],
        &group_count,
    )
    .expect("absorbed queries");
    let q = concat(&q_latent, &q_pe, heads, heads, latent + rope).expect("absorbed query heads");
    let history = concat(&c_kv, &k_pe, 1, 1, latent + rope).expect("latent rows");
    assert_eq!(history.shape, vec![keys as u64, (latent + rope) as u64]);
    let latent_out = invoke_extended(
        "attention",
        &[q, history.clone(), history],
        &[1, (heads * latent) as u64],
        &[
            ("head_count", integer(heads)),
            ("kv_head_count", integer(1)),
            ("head_dimension", integer(latent + rope)),
            ("value_head_dimension", integer(latent)),
            ("value_head_stride", integer(latent + rope)),
            ("causal", OperatorAttributeValue::Boolean(true)),
            ("scale", float(scale as f64)),
        ],
    )
    .expect("attention over the latent history");
    let absorbed = invoke_extended(
        "batched-matmul",
        &[latent_out, v_absorb],
        &[1, (heads * value) as u64],
        &[
            ("group_count", integer(heads)),
            ("transpose_b", OperatorAttributeValue::Boolean(true)),
        ],
    )
    .expect("absorbed outputs");
    assert_all_close(&absorbed.data, &expanded.data);
}

// `express-latent-attention-forms`: the forms multi-head latent attention
// needs, run as Kernel invocations and compared with independent
// computations or with transformers' own values.

/// Attention whose V rows are narrower than Q/K rows (two heads, Q/K width
/// 3, V width 2, causal), against a direct computation.
#[test]
fn attention_value_head_dimension_narrows_v_and_the_output() {
    let (heads, qk, dv, rows) = (2usize, 3usize, 2usize, 3usize);
    let values = |count: usize, seed: f32| -> Vec<f32> {
        (0..count)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 1.5)
            .collect()
    };
    let q = reference_cpu_host_tensor(
        [rows as u64, (heads * qk) as u64],
        values(rows * heads * qk, 0.1),
    );
    let k = reference_cpu_host_tensor(
        [rows as u64, (heads * qk) as u64],
        values(rows * heads * qk, 0.7),
    );
    let v = reference_cpu_host_tensor(
        [rows as u64, (heads * dv) as u64],
        values(rows * heads * dv, 1.3),
    );
    let scale = 0.4_f32;
    let attributes = [
        ("head_count", OperatorAttributeValue::Integer(heads as i64)),
        ("head_dimension", OperatorAttributeValue::Integer(qk as i64)),
        (
            "value_head_dimension",
            OperatorAttributeValue::Integer(dv as i64),
        ),
        ("causal", OperatorAttributeValue::Boolean(true)),
        ("scale", float(scale as f64)),
    ];
    let actual = invoke_extended(
        "attention",
        &[q.clone(), k.clone(), v.clone()],
        &[rows as u64, (heads * dv) as u64],
        &attributes,
    )
    .expect("attention with a value head dimension runs");
    assert_eq!(actual.shape, vec![rows as u64, (heads * dv) as u64]);
    let mut expected = vec![0.0_f32; rows * heads * dv];
    for head in 0..heads {
        for t in 0..rows {
            let scores: Vec<f32> = (0..=t)
                .map(|j| {
                    (0..qk)
                        .map(|d| {
                            q.data[t * heads * qk + head * qk + d]
                                * k.data[j * heads * qk + head * qk + d]
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..dv {
                expected[t * heads * dv + head * dv + d] = weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w / total * v.data[j * heads * dv + head * dv + d])
                    .sum();
            }
        }
    }
    assert_all_close(&actual.data, &expected);

    // V of the Q/K width is refused when the attribute says otherwise.
    assert!(
        invoke_extended(
            "attention",
            &[q.clone(), k.clone(), k.clone()],
            &[rows as u64, (heads * dv) as u64],
            &attributes,
        )
        .is_none()
    );
}

#[test]
fn concat_across_heads_interleaves_heads_and_broadcasts_a_single_one() {
    // Two rows, three heads of width 2, then a second input of width 1 per
    // head, then one shared head of width 2.
    let a = reference_cpu_host_tensor([2, 6], (0..12).map(|i| i as f32).collect::<Vec<_>>());
    let per_head = reference_cpu_host_tensor([2, 3], [100.0, 101.0, 102.0, 200.0, 201.0, 202.0]);
    let shared = reference_cpu_host_tensor([2, 2], [-1.0, -2.0, -3.0, -4.0]);
    let heads = |second: i64| {
        [
            ("axis", text("heads")),
            ("head_count", OperatorAttributeValue::Integer(3)),
            ("second_head_count", OperatorAttributeValue::Integer(second)),
        ]
    };
    let joined = invoke_extended("concat", &[a.clone(), per_head], &[2, 9], &heads(3))
        .expect("concat across heads runs");
    assert_eq!(
        joined.data,
        vec![
            0.0, 1.0, 100.0, 2.0, 3.0, 101.0, 4.0, 5.0, 102.0, //
            6.0, 7.0, 200.0, 8.0, 9.0, 201.0, 10.0, 11.0, 202.0,
        ]
    );
    let broadcast = invoke_extended("concat", &[a.clone(), shared.clone()], &[2, 12], &heads(1))
        .expect("concat across heads with a broadcast head runs");
    assert_eq!(
        broadcast.data,
        vec![
            0.0, 1.0, -1.0, -2.0, 2.0, 3.0, -1.0, -2.0, 4.0, 5.0, -1.0, -2.0, //
            6.0, 7.0, -3.0, -4.0, 8.0, 9.0, -3.0, -4.0, 10.0, 11.0, -3.0, -4.0,
        ]
    );
    // A second input holding neither one nor every head is refused, and so
    // is an unknown axis.
    assert!(invoke_extended("concat", &[a.clone(), shared.clone()], &[2, 8], &heads(2)).is_none());
    assert!(
        invoke_extended(
            "concat",
            &[a.clone(), a.clone()],
            &[4, 6],
            &[("axis", text("columns"))],
        )
        .is_none()
    );
    // Without `axis`, rows are still concatenated.
    let rows = invoke_extended("concat", &[a.clone(), a.clone()], &[4, 6], &[])
        .expect("row concat still runs");
    assert_eq!(rows.shape, vec![4, 6]);
}

#[test]
fn add_scalar_cpu_rejects_bad_attributes_and_output_shape() {
    let input = reference_cpu_host_tensor([2, 2], [-2.0, -1.0, 0.0, 3.0]);
    let attributes = [("value", float(1.15))];
    let result = invoke_extended(
        "add-scalar",
        std::slice::from_ref(&input),
        &[2, 2],
        &attributes,
    )
    .expect("a finite scalar runs");
    assert_all_close(&result.data, &[-0.85, 0.15, 1.15, 4.15]);
    assert!(invoke_extended("add-scalar", std::slice::from_ref(&input), &[2, 2], &[]).is_none());
    assert!(
        invoke_extended(
            "add-scalar",
            std::slice::from_ref(&input),
            &[2, 2],
            &[("value", float(f64::INFINITY))]
        )
        .is_none()
    );
    assert!(invoke_extended("add-scalar", &[input], &[4], &attributes).is_none());
}

/// transformers 5.23's `_compute_yarn_parameters` inverse frequencies, as
/// f32 bits: DeepSeek-V2-Lite's YaRN (64 rotated dimensions, base 1e4,
/// factor 40, 4096 original positions, beta 32/1, truncated range), then a
/// factor-4 scaling over 32768 positions without truncation.
const YARN_DEEPSEEK_V2_LITE_BITS: [u32; 32] = [
    0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
    0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d1fc5ba, 0x3cdc321b, 0x3c968dc3, 0x3c4bf283, 0x3c088d77,
    0x3bb43959, 0x3b697066, 0x3b136a16, 0x3ab3a2cd, 0x3a4f3e37, 0x39d99312, 0x393a7753, 0x380bd471,
    0x37d1b717, 0x379d43a3, 0x376bdcf0, 0x3730df51, 0x3704a2b3, 0x36c6ecdd, 0x36952c42, 0x365fba4f,
];
const YARN_UNTRUNCATED_BITS: [u32; 32] = [
    0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
    0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2,
    0x3c23d70a, 0x3bf5b9b0, 0x3bb4ca38, 0x3b7deedb, 0x3b3183ba, 0x3af6dfdb, 0x3aaa9ca4, 0x3a6a1bab,
    0x3a1f3a76, 0x39d65203, 0x398e5a95, 0x3939f57b, 0x38ed979e, 0x3893317f, 0x383a7753, 0x380bd472,
];

fn yarn(
    factor: f64,
    original: u64,
    attention_factor: f64,
    truncate: bool,
) -> RopeYarnFrequencyScaling {
    RopeYarnFrequencyScaling {
        factor,
        original_context_length: original,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor,
        truncate,
    }
}

/// Each pair's rotation angle at position 1 is its frequency: rotating
/// `(1, 0)` gives `(af cos f, af sin f)`.
fn yarn_frequencies(scaling: &RopeYarnFrequencyScaling) -> Vec<f32> {
    let input = reference_cpu_host_tensor(
        [1, 64],
        (0..64)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>(),
    );
    let mut attributes = BTreeMap::new();
    scaling.insert_attributes(&mut attributes);
    attributes.insert("base".into(), float(10_000.0));
    attributes.insert("dimension".into(), OperatorAttributeValue::Integer(64));
    attributes.insert("position_offset".into(), OperatorAttributeValue::Integer(1));
    let attributes: Vec<(&str, OperatorAttributeValue)> = attributes
        .iter()
        .map(|(name, value)| (name.as_str(), value.clone()))
        .collect();
    let out = invoke_extended("rope", &[input], &[1, 64], &attributes).expect("YaRN rope runs");
    out.data
        .chunks(2)
        .map(|pair| {
            let af = scaling.attention_factor as f32;
            (pair[1] / af).atan2(pair[0] / af)
        })
        .collect()
}

#[test]
fn yarn_rope_frequencies_match_transformers() {
    for (scaling, bits) in [
        (yarn(40.0, 4096, 1.0, true), &YARN_DEEPSEEK_V2_LITE_BITS),
        (
            yarn(4.0, 32768, 1.138_629_436_111_989, false),
            &YARN_UNTRUNCATED_BITS,
        ),
    ] {
        let actual = yarn_frequencies(&scaling);
        for (pair, (&got, &want)) in actual.iter().zip(bits.iter()).enumerate() {
            let want = f32::from_bits(want);
            assert!(
                (got - want).abs() <= want * 2e-6,
                "pair {pair}: {got} vs transformers {want} ({scaling:?})"
            );
        }
    }
    // DeepSeek-V2-Lite's correction range covers pairs 10 to 23.
    assert_eq!(
        yarn(40.0, 4096, 1.0, true).correction_range(64, 10_000.0),
        (10.0, 23.0)
    );
}

#[test]
fn yarn_rope_multiplies_cos_and_sin_by_its_attention_factor() {
    let scaling = yarn(4.0, 32768, 1.25, true);
    let input = reference_cpu_host_tensor([1, 4], [1.0, 2.0, 3.0, 4.0]);
    let mut attributes = BTreeMap::new();
    scaling.insert_attributes(&mut attributes);
    attributes.insert("base".into(), float(10_000.0));
    attributes.insert("dimension".into(), OperatorAttributeValue::Integer(4));
    let attributes: Vec<(&str, OperatorAttributeValue)> = attributes
        .iter()
        .map(|(name, value)| (name.as_str(), value.clone()))
        .collect();
    // Position 0: no rotation, every value scaled.
    let out = invoke_extended("rope", &[input], &[1, 4], &attributes).expect("YaRN rope runs");
    assert_all_close(&out.data, &[1.25, 2.5, 3.75, 5.0]);
    // A missing parameter is refused, never defaulted.
    let without_beta: Vec<(&str, OperatorAttributeValue)> = attributes
        .iter()
        .filter(|(name, _)| *name != "beta_fast")
        .cloned()
        .collect();
    assert!(
        invoke_extended(
            "rope",
            &[reference_cpu_host_tensor([1, 4], [1.0, 2.0, 3.0, 4.0])],
            &[1, 4],
            &without_beta,
        )
        .is_none()
    );
}
