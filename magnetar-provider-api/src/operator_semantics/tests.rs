//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::operator::OperatorAttributeValue;
use std::collections::BTreeMap;

#[test]
fn relu_squared_rejects_nonfinite_values_and_overflow() {
    let input = HostTensor::new([4], vec![-2.0, -0.0, 0.5, 3.0]).unwrap();
    assert_eq!(
        relu_squared(&input).unwrap().data,
        vec![0.0, 0.0, 0.25, 9.0]
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        assert!(relu_squared(&HostTensor::new([1], vec![value]).unwrap()).is_err());
    }
}

#[test]
fn encoder_attention_rejects_bad_masks_empty_windows_and_invalid_configuration() {
    let q = HostTensor::new([3, 2], vec![0.0; 6]).unwrap();
    let v = HostTensor::new([3, 2], vec![1.0, 2.0, 3.0, 4.0, 90.0, 90.0]).unwrap();
    let config = EncoderAttention {
        heads: 1,
        head_dim: 2,
        local_radius: Some(1),
        scale: None,
    };
    let valid = HostTensor::new([3], vec![1.0, 1.0, 0.0]).unwrap();
    assert_eq!(
        encoder_attention(&q, &q, &v, &valid, config).unwrap().data,
        vec![2.0, 3.0, 2.0, 3.0, 3.0, 4.0]
    );
    for mask in [
        vec![0.0, 0.0, 0.0],
        vec![1.0, 0.5, 0.0],
        vec![1.0, f32::NAN, 0.0],
        vec![1.0, 0.0, 0.0],
    ] {
        assert!(
            encoder_attention(&q, &q, &v, &HostTensor::new([3], mask).unwrap(), config).is_err()
        );
    }
    assert!(
        encoder_attention(&q, &q, &v, &valid, EncoderAttention { heads: 2, ..config }).is_err()
    );
    assert!(
        encoder_attention(
            &q,
            &q,
            &v,
            &valid,
            EncoderAttention {
                scale: Some(f32::NAN),
                ..config
            }
        )
        .is_err()
    );
    let bad = HostTensor::new([3, 2], vec![f32::INFINITY; 6]).unwrap();
    assert!(encoder_attention(&bad, &q, &v, &valid, config).is_err());
    let mut attributes = BTreeMap::from([
        ("head_count".into(), OperatorAttributeValue::Integer(1)),
        ("head_dimension".into(), OperatorAttributeValue::Integer(2)),
        ("local_radius".into(), OperatorAttributeValue::Integer(-1)),
    ]);
    assert!(encoder_attention_from_attributes(&attributes).is_err());
    attributes.insert("local_radius".into(), OperatorAttributeValue::Integer(0));
    assert_eq!(
        encoder_attention_from_attributes(&attributes)
            .unwrap()
            .local_radius,
        Some(0)
    );
}

fn tensor(rows: u64, cols: u64, seed: u64) -> HostTensor {
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 37 + seed * 101) % 23) as f32 / 23.0 - 0.5)
        .collect();
    HostTensor::new([rows, cols], data).unwrap()
}

/// Each output group is its input group times its weight group.
#[test]
fn batched_matmul_multiplies_group_by_group() {
    let (rows, groups, k, n) = (3u64, 4u64, 5u64, 6u64);
    let a = tensor(rows, groups * k, 1);
    let b = tensor(groups * k, n, 2);
    let out = batched_matmul(&a, &b, groups, false).unwrap();
    assert_eq!(out.shape, vec![rows, groups * n]);
    for group in 0..groups as usize {
        for row in 0..rows as usize {
            for column in 0..n as usize {
                let expected: f32 = (0..k as usize)
                    .map(|i| {
                        a.data[row * (groups * k) as usize + group * k as usize + i]
                            * b.data[(group * k as usize + i) * n as usize + column]
                    })
                    .sum();
                let actual = out.data[row * (groups * n) as usize + group * n as usize + column];
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }
    // `transpose_b`: each group's block stored `[N, K]`.
    let mut transposed = vec![0.0f32; b.data.len()];
    for group in 0..groups as usize {
        for i in 0..k as usize {
            for column in 0..n as usize {
                transposed[(group * n as usize + column) * k as usize + i] =
                    b.data[(group * k as usize + i) * n as usize + column];
            }
        }
    }
    let b_t = HostTensor::new([groups * n, k], transposed).unwrap();
    assert_eq!(batched_matmul(&a, &b_t, groups, true).unwrap(), out);
    assert!(batched_matmul(&a, &tensor(groups * k + 1, n, 2), groups, false).is_err());
    assert!(batched_matmul(&a, &b, 3, false).is_err());
    assert!(batched_matmul(&a, &b, groups, true).is_err());
}

/// The values under a stride are each head's leading values.
#[test]
fn value_heads_take_each_heads_leading_values() {
    let v = tensor(2, 2 * 5, 3);
    let values = value_heads(&v, 2, 5, 3).unwrap();
    assert_eq!(values.shape, vec![2, 6]);
    assert_eq!(&values.data[..3], &v.data[..3]);
    assert_eq!(&values.data[3..6], &v.data[5..8]);
    assert_eq!(&values.data[6..9], &v.data[10..13]);
    assert!(value_heads(&v, 2, 4, 3).is_err());
    assert!(value_heads(&v, 2, 5, 6).is_err());
}

/// Reference values generated by the pinned upstream OlalaGeodesicNorm
/// in PyTorch; see components/olala/tests/fixtures/README.md for provenance.
#[test]
#[allow(clippy::excessive_precision)] // Preserve the upstream JSON verbatim.
fn geodesic_residual_matches_independent_pytorch_cases() {
    type Case<'a> = (&'a [f32], &'a [f32], f32, f32, u32, &'a [f32]);
    let cases: &[Case<'_>] = &[
        (
            &[1.0, -2.0, 0.5, 4.0],
            &[0.7, 1.2, -1.0, 0.3],
            1.2,
            0.04,
            0,
            &[
                1.8208141326904297,
                -0.3773099184036255,
                -0.7845274209976196,
                4.144489288330078,
            ],
        ),
        (
            &[0.0, 0.0, 0.0],
            &[1.0, -2.0, 3.0],
            1.0,
            0.0,
            0,
            &[
                1.8898222720054036e-07,
                -3.7796445440108073e-07,
                5.669466531799117e-07,
            ],
        ),
        (
            &[1e-09, -2e-09, 3e-09],
            &[-0.2, 0.4, 0.1],
            1.0,
            0.0,
            3,
            &[
                -8.416350993911692e-08,
                1.6832701987823384e-07,
                4.551554866338847e-08,
            ],
        ),
        (
            &[1.0, -2.0, 3.0],
            &[2.0, -4.0, 6.0],
            1.0,
            0.0,
            2,
            &[1.0, -2.0, 3.0],
        ),
        (
            &[1.0, 2.0, -3.0],
            &[0.0, 0.0, 0.0],
            1.0,
            -0.3,
            0,
            &[0.9553365111351013, 1.9106730222702026, -2.866009473800659],
        ),
        (
            &[1.0, 0.0, 0.0],
            &[0.0, 100.0, 0.0],
            4.0,
            3.0,
            0,
            &[0.7071067690849304, 0.7071067690849304, 0.0],
        ),
        (
            &[1.0, -0.5, 0.25],
            &[0.1, 0.7, 0.2],
            0.1,
            -2.0,
            1,
            &[0.23238295316696167, -1.1083447933197021, -0.173406720161438],
        ),
        (
            &[1.0, -2.0, 0.5, 4.0],
            &[0.7, 1.2, -1.0, 0.3],
            1.2,
            0.04,
            11,
            &[
                1.0805113315582275,
                -1.8779304027557373,
                0.39326542615890503,
                4.049841403961182,
            ],
        ),
        // The two distinct scalar pairs stored in the pinned Olala layer 0.
        // Expected values come from its upstream OlalaGeodesicNorm.forward.
        (
            &[1.0, -2.0, 0.5, 4.0],
            &[0.7, 1.2, -1.0, 0.3],
            1.546875,
            0.80078125,
            0,
            &[
                2.119403839111328,
                0.6764312982559204,
                -1.4924414157867432,
                3.751424551010132,
            ],
        ),
        (
            &[1.0, -2.0, 0.5, 4.0],
            &[0.7, 1.2, -1.0, 0.3],
            0.3672143518924713,
            0.31252673268318176,
            0,
            &[
                1.7690331935882568,
                -0.5152972936630249,
                -0.6849981546401978,
                4.169624328613281,
            ],
        ),
    ];
    for (x, branch, scale, bias, index, expected) in cases {
        let x = HostTensor::new([1, x.len() as u64], x.to_vec()).unwrap();
        let branch = HostTensor::new([1, branch.len() as u64], branch.to_vec()).unwrap();
        let scale = HostTensor::new(Vec::<u64>::new(), vec![*scale]).unwrap();
        let bias = HostTensor::new([1], vec![*bias]).unwrap();
        let output = geodesic_residual(&x, &branch, &scale, &bias, *index).unwrap();
        for (actual, expected) in output.data.iter().zip(*expected) {
            assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
        }
    }
}

#[test]
fn geodesic_residual_validates_shapes_values_and_layer_identity() {
    let x = HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let g = HostTensor::new([2, 2], vec![2.0, -1.0, 4.0, -3.0]).unwrap();
    let scale = HostTensor::new([1], vec![1.0]).unwrap();
    let bias = HostTensor::new([], vec![0.0]).unwrap();
    let early = geodesic_residual(&x, &g, &scale, &bias, 0).unwrap();
    let late = geodesic_residual(&x, &g, &scale, &bias, 7).unwrap();
    assert_ne!(early.data, late.data);
    for row in 0..2 {
        let xr = HostTensor::new([1, 2], x.data[row * 2..row * 2 + 2].to_vec()).unwrap();
        let gr = HostTensor::new([1, 2], g.data[row * 2..row * 2 + 2].to_vec()).unwrap();
        assert_eq!(
            early.data[row * 2..row * 2 + 2],
            geodesic_residual(&xr, &gr, &scale, &bias, 0).unwrap().data
        );
    }
    let bad = HostTensor::new([2], vec![1.0, 2.0]).unwrap();
    let nan = HostTensor::new([1], vec![f32::NAN]).unwrap();
    assert!(geodesic_residual(&x, &g, &bad, &bias, 0).is_err());
    assert!(geodesic_residual(&x, &bad, &scale, &bias, 0).is_err());
    assert!(geodesic_residual(&x, &g, &nan, &bias, 0).is_err());
    assert!(geodesic_residual(&x, &g, &scale, &bias, u32::MAX).is_err());
}

/// The delta rule as it was first written, one column at a time: what the
/// per-head step must still equal bit for bit.
fn column_by_column_gated_delta(
    dims: gated_delta_core::DeltaDimensions,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    log_decay: &[f32],
    beta: &[f32],
    initial: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut state = initial.to_vec();
    let mut output = vec![0.0; dims.tokens * dims.value_heads * dims.value_dim];
    let q_scale = (dims.key_dim as f32).sqrt().recip();
    for token in 0..dims.tokens {
        for key_head in 0..dims.key_heads {
            let qk_start = (token * dims.key_heads + key_head) * dims.key_dim;
            let (query, key) = (
                &query[qk_start..qk_start + dims.key_dim],
                &key[qk_start..qk_start + dims.key_dim],
            );
            let norm = |row: &[f32]| {
                let sum: f32 = row.iter().map(|value| value * value).sum();
                (sum + 1e-6_f32).sqrt().recip()
            };
            let (query_norm, key_norm) = (norm(query) * q_scale, norm(key));
            for value_head in
                dims.value_head_order
                    .value_heads(key_head, dims.key_heads, dims.value_heads)
            {
                let gate_index = token * dims.value_heads + value_head;
                let decay = log_decay[gate_index].exp();
                let value_start = gate_index * dims.value_dim;
                let state_start = value_head * dims.key_dim * dims.value_dim;
                let head_state =
                    &mut state[state_start..state_start + dims.key_dim * dims.value_dim];
                for cell in head_state.iter_mut() {
                    *cell *= decay;
                }
                for column in 0..dims.value_dim {
                    let mut memory = 0.0;
                    for row in 0..dims.key_dim {
                        memory += head_state[row * dims.value_dim + column] * (key[row] * key_norm);
                    }
                    let delta = (value[value_start + column] - memory) * beta[gate_index];
                    let mut result = 0.0;
                    for row in 0..dims.key_dim {
                        let cell = &mut head_state[row * dims.value_dim + column];
                        *cell += (key[row] * key_norm) * delta;
                        result += *cell * (query[row] * query_norm);
                    }
                    output[value_start + column] = result;
                }
            }
        }
    }
    (output, state)
}

/// Inputs of a gated-delta chunk: query, key, value, log decay, beta, state.
type GatedDeltaCase = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn gated_delta_case(dims: gated_delta_core::DeltaDimensions, seed: u64) -> GatedDeltaCase {
    let values = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
        tensor(1, len as u64, seed)
            .data
            .iter()
            .map(|value| value * scale)
            .collect()
    };
    let qk = dims.tokens * dims.key_heads * dims.key_dim;
    let scalars = dims.tokens * dims.value_heads;
    (
        values(qk, seed, 1.0),
        values(qk, seed + 1, 1.0),
        values(
            dims.tokens * dims.value_heads * dims.value_dim,
            seed + 2,
            1.0,
        ),
        // Decay in (0, 1] and beta in [0, 1] as the gates make them.
        values(scalars, seed + 3, 1.0)
            .iter()
            .map(|value| -value.abs())
            .collect(),
        values(scalars, seed + 4, 1.0)
            .iter()
            .map(|value| value.abs().min(1.0))
            .collect(),
        values(
            dims.value_heads * dims.key_dim * dims.value_dim,
            seed + 5,
            0.5,
        ),
    )
}

/// The gated-delta recurrence, now one step per value head over contiguous
/// rows and runnable across threads, gives the column-by-column scan's values
/// bit for bit, in both value head orders, for one token and several, from a
/// zero state and a given one, whatever the number of threads running the
/// heads.
#[test]
fn the_gated_delta_recurrence_is_bit_identical_across_a_scan_and_threads() {
    use gated_delta_core::{DeltaDimensions, DeltaInputs, gated_delta_f32_across, run_in_sequence};
    let threaded = |tasks: usize, task: &(dyn Fn(usize) + Sync)| {
        std::thread::scope(|scope| {
            for index in 0..tasks {
                scope.spawn(move || task(index));
            }
        });
    };
    for order in [ValueHeadOrder::Grouped, ValueHeadOrder::Tiled] {
        for tokens in [1_usize, 5] {
            let dims = DeltaDimensions {
                tokens,
                key_heads: 2,
                value_heads: 6,
                key_dim: 16,
                value_dim: 24,
                value_head_order: order,
            };
            let (query, key, value, log_decay, beta, state) =
                gated_delta_case(dims, 40 + tokens as u64);
            for initial in [None, Some(state.as_slice())] {
                let zero = vec![0.0; state.len()];
                let (expected_values, expected_state) = column_by_column_gated_delta(
                    dims,
                    &query,
                    &key,
                    &value,
                    &log_decay,
                    &beta,
                    initial.unwrap_or(&zero),
                );
                let inputs = || DeltaInputs {
                    query: &query,
                    key: &key,
                    value: &value,
                    log_decay: &log_decay,
                    beta: &beta,
                    initial_state: initial,
                };
                let bits =
                    |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
                for (name, output) in [
                    (
                        "in sequence",
                        gated_delta_f32_across(dims, inputs(), &run_in_sequence).unwrap(),
                    ),
                    (
                        "across threads",
                        gated_delta_f32_across(dims, inputs(), &threaded).unwrap(),
                    ),
                ] {
                    assert_eq!(
                        bits(&output.values),
                        bits(&expected_values),
                        "{order:?}, {tokens} token(s), {name}: values"
                    );
                    assert_eq!(
                        bits(&output.state),
                        bits(&expected_state),
                        "{order:?}, {tokens} token(s), {name}: state"
                    );
                }
            }
        }
    }
}

/// How much faster the contiguous per-head step is than the column-by-column
/// scan at the real Qwen3.8-Flash-Next export's mixer (16 key heads, 48 value
/// heads of 128 by 128): a timing diagnostic, `--release -- --ignored --nocapture`.
#[test]
#[ignore = "timing diagnostic"]
fn the_gated_delta_recurrence_timing_at_the_real_exports_dimensions() {
    use gated_delta_core::{DeltaDimensions, DeltaInputs, gated_delta_f32_across, run_in_sequence};
    for tokens in [1_usize, 6] {
        let dims = DeltaDimensions {
            tokens,
            key_heads: 16,
            value_heads: 48,
            key_dim: 128,
            value_dim: 128,
            value_head_order: ValueHeadOrder::Tiled,
        };
        let (query, key, value, log_decay, beta, state) = gated_delta_case(dims, 70);
        let repeats = 20;
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(column_by_column_gated_delta(
                dims, &query, &key, &value, &log_decay, &beta, &state,
            ));
        }
        let scan = started.elapsed() / repeats;
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(
                gated_delta_f32_across(
                    dims,
                    DeltaInputs {
                        query: &query,
                        key: &key,
                        value: &value,
                        log_decay: &log_decay,
                        beta: &beta,
                        initial_state: Some(&state),
                    },
                    &run_in_sequence,
                )
                .unwrap(),
            );
        }
        let step = started.elapsed() / repeats;
        eprintln!(
            "{tokens} token(s): column by column {scan:?}, per head step {step:?} ({:.1}x)",
            scan.as_secs_f64() / step.as_secs_f64()
        );
    }
}

/// A non-finite value in the initial state of any one value head is refused,
/// as the scan of the whole state refused it, whichever runner runs the heads.
#[test]
fn the_gated_delta_recurrence_refuses_a_non_finite_initial_state() {
    use gated_delta_core::{
        DeltaDimensions, DeltaError, DeltaInputs, gated_delta_f32_across, run_in_sequence,
    };
    let dims = DeltaDimensions {
        tokens: 2,
        key_heads: 2,
        value_heads: 4,
        key_dim: 8,
        value_dim: 8,
        value_head_order: ValueHeadOrder::Grouped,
    };
    let (query, key, value, log_decay, beta, state) = gated_delta_case(dims, 90);
    let threaded = |tasks: usize, task: &(dyn Fn(usize) + Sync)| {
        std::thread::scope(|scope| {
            for index in 0..tasks {
                scope.spawn(move || task(index));
            }
        });
    };
    for head in 0..dims.value_heads {
        let mut poisoned = state.clone();
        poisoned[head * dims.key_dim * dims.value_dim + 3] = f32::NAN;
        for runner in [
            &run_in_sequence as gated_delta_core::TaskRunner<'_>,
            &threaded,
        ] {
            let result = gated_delta_f32_across(
                dims,
                DeltaInputs {
                    query: &query,
                    key: &key,
                    value: &value,
                    log_decay: &log_decay,
                    beta: &beta,
                    initial_state: Some(&poisoned),
                },
                runner,
            );
            assert_eq!(
                result.err(),
                Some(DeltaError::NonFiniteValue),
                "head {head}"
            );
        }
    }
}

/// `moe_route` picks the `top_k` experts without sorting them all; the choice and
/// its order are the full sort's, ties (equal logits) to the lower expert index.
#[test]
fn moe_route_selects_what_a_full_sort_would() {
    fn by_full_sort(logits: &[f32], top_k: usize, normalize: bool) -> Vec<(usize, f32)> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]).then(a.cmp(&b)));
        let mut chosen: Vec<(usize, f32)> = order
            .into_iter()
            .take(top_k)
            .map(|expert| (expert, exps[expert] / sum))
            .collect();
        if normalize {
            let total: f32 = chosen.iter().map(|(_, weight)| weight).sum();
            for (_, weight) in &mut chosen {
                *weight /= total;
            }
        }
        chosen
    }
    let mut state = 0x9e37_79b9_u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    for experts in [1_usize, 2, 7, 64, 512] {
        for trial in 0..40 {
            // A few distinct values so that ties are everywhere, then all distinct.
            let distinct = if trial % 2 == 0 { 5 } else { 1 << 20 };
            let logits: Vec<f32> = (0..experts)
                .map(|_| (next() % distinct) as f32 / 7.0 - 3.0)
                .collect();
            for top_k in [0_usize, 1, 6, 8, experts, experts + 3] {
                for normalize in [false, true] {
                    assert_eq!(
                        moe_route(&logits, top_k, normalize),
                        by_full_sort(&logits, top_k, normalize),
                        "{experts} experts, top {top_k}, trial {trial}"
                    );
                }
            }
        }
    }
}
