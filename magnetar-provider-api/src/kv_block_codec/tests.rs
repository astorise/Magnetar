//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::quantization::{dequantize_q4_0, dequantize_q8_0};

const BLOCK_PRECISIONS: [KvStorePrecision; 3] = [
    KvStorePrecision::Q8_0,
    KvStorePrecision::Q4_0,
    KvStorePrecision::Q2_0,
];

/// Deterministic values roughly Gaussian (a sum of uniforms), with an
/// outlier every 16 values as keys have.
fn sample_row(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|index| {
            let mut uniform = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0
            };
            let value = uniform() + uniform() + uniform();
            if index % 16 == 3 { value * 12.0 } else { value }
        })
        .collect()
}

fn block_amax(block: &[f32]) -> f32 {
    block.iter().fold(0.0f32, |max, value| max.max(value.abs()))
}

#[test]
fn stored_bytes_are_the_bytes_the_codec_writes() {
    for precision in [KvStorePrecision::Bf16].into_iter().chain(BLOCK_PRECISIONS) {
        for head in [32_u64, 64, 96, 128] {
            let row = sample_row(head as usize * 3, head);
            let bytes = encode_kv_row(&row, precision).unwrap();
            assert_eq!(
                kv_row_bytes(precision, head).unwrap() * 3,
                bytes.len() as u64,
                "{} at head width {head}",
                precision.as_str()
            );
            assert_eq!(
                precision.stored_bytes(1, row.len() as u64, head),
                Some(bytes.len() as u64),
                "{} stored_bytes at head width {head}",
                precision.as_str()
            );
        }
    }
}

#[test]
fn only_whole_blocks_are_stored() {
    for precision in BLOCK_PRECISIONS {
        assert!(kv_row_bytes(precision, 40).is_none());
        assert!(kv_row_bytes(precision, 0).is_none());
        assert!(encode_kv_row(&[0.0; 33], precision).is_none());
        assert!(decode_kv_row(&[0u8; 7], precision).is_none());
    }
    // bf16 stores any width; its bytes are whole values.
    assert_eq!(kv_row_bytes(KvStorePrecision::Bf16, 40), Some(80));
    assert!(decode_kv_row(&[0u8; 3], KvStorePrecision::Bf16).is_none());
    assert!(kv_row_bytes(KvStorePrecision::F32, 64).is_none());
    assert!(encode_kv_row(&[0.0; 32], KvStorePrecision::Tq4).is_none());
}

#[test]
fn bf16_is_the_rounded_half_and_has_eight_bits_of_relative_precision() {
    let row = sample_row(4096, 7);
    let bytes = encode_kv_row(&row, KvStorePrecision::Bf16).unwrap();
    assert_eq!(bytes.len(), 2 * row.len());
    let back = decode_kv_row(&bytes, KvStorePrecision::Bf16).unwrap();
    for (value, read) in row.iter().zip(&back) {
        // Round to nearest of an 8-bit significand: relative error ≤ 2^-9.
        assert!(
            (value - read).abs() <= value.abs() * 2f32.powi(-8),
            "{value} read back as {read}"
        );
    }
    // Values bfloat16 holds exactly round-trip exactly.
    let exact = [0.0_f32, -0.0, 1.0, -2.5, 0.15625, 3.0 * 2f32.powi(100)];
    let bytes = encode_kv_row(&exact, KvStorePrecision::Bf16).unwrap();
    assert_eq!(
        decode_kv_row(&bytes, KvStorePrecision::Bf16).unwrap(),
        exact
    );
}

#[test]
fn q8_0_is_the_gguf_block_and_reads_back_within_half_a_step() {
    let row = sample_row(32 * 64, 11);
    let bytes = encode_kv_row(&row, KvStorePrecision::Q8_0).unwrap();
    let back = decode_kv_row(&bytes, KvStorePrecision::Q8_0).unwrap();
    // The GGUF dequantizer reads the same bytes the same way.
    assert_eq!(dequantize_q8_0(&bytes), back);
    for (block, read) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(back.as_chunks::<32>().0.iter())
    {
        // Half a step of amax / 127, and the f16 scale's own rounding.
        let bound = block_amax(block) / 200.0;
        for (value, read) in block.iter().zip(read) {
            assert!((value - read).abs() <= bound, "{value} read back as {read}");
        }
    }
}

#[test]
fn q4_0_is_the_gguf_block_and_reads_back_within_one_step() {
    let row = sample_row(32 * 64, 13);
    let bytes = encode_kv_row(&row, KvStorePrecision::Q4_0).unwrap();
    let back = decode_kv_row(&bytes, KvStorePrecision::Q4_0).unwrap();
    assert_eq!(dequantize_q4_0(&bytes), back);
    for (block, read) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(back.as_chunks::<32>().0.iter())
    {
        // Half a step of |d| = amax / 8 inside the range; the code of the
        // largest value clips at +7 d, a full step short of 8 d.
        let bound = block_amax(block) / 8.0 * 1.001;
        for (value, read) in block.iter().zip(read) {
            assert!((value - read).abs() <= bound, "{value} read back as {read}");
        }
    }
}

#[test]
fn q8_0_rounds_a_code_tie_half_away_from_zero() {
    // amax 127 stores d = 1 exactly, so each code is the value itself and
    // 0.5, -0.5 and 2.5 land exactly on a half.
    let mut block = [0.0f32; 32];
    block[0] = 127.0;
    block[1] = 0.5;
    block[2] = -0.5;
    block[3] = 2.5;
    let mut bytes = Vec::new();
    encode_q8_0_block(&block, &mut bytes);
    assert_eq!(bytes[..2], [0x00, 0x3C], "d is binary16 1.0");
    let codes: Vec<i8> = bytes[2..].iter().map(|byte| *byte as i8).collect();
    assert_eq!(codes[0], 127);
    assert_eq!(codes[1], 1, "0.5 rounds to 1, away from zero");
    assert_eq!(codes[2], -1, "-0.5 rounds to -1, away from zero");
    assert_eq!(codes[3], 3, "2.5 rounds to 3, away from zero");
}

#[test]
fn q4_0_rounds_a_code_tie_half_away_from_zero() {
    // The largest magnitude -8 stores d = 1, so each code is round(v + 8):
    // 0.5 is the tie 8.5 (code 9, not 8) and 2.5 the tie 10.5 (code 11).
    let mut block = [0.0f32; 32];
    block[0] = -8.0;
    block[1] = 0.5;
    block[2] = 2.5;
    let mut bytes = Vec::new();
    encode_q4_0_block(&block, &mut bytes);
    assert_eq!(bytes[..2], [0x00, 0x3C], "d is binary16 1.0");
    assert_eq!(bytes[2] & 0x0F, 0, "-8 is code 0");
    assert_eq!(
        bytes[2 + 1] & 0x0F,
        9,
        "0.5 rounds to code 9, away from zero"
    );
    assert_eq!(
        bytes[2 + 2] & 0x0F,
        11,
        "2.5 rounds to code 11, away from zero"
    );
}

#[test]
fn q2_0_reads_back_within_half_the_block_maximum() {
    let row = sample_row(32 * 64, 17);
    let bytes = encode_kv_row(&row, KvStorePrecision::Q2_0).unwrap();
    assert_eq!(bytes.len(), 10 * 64);
    let back = decode_kv_row(&bytes, KvStorePrecision::Q2_0).unwrap();
    for (block, read) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(back.as_chunks::<32>().0.iter())
    {
        // The scale is searched within [amax / 2, amax]: every value is
        // within amax / 2 of a level of {-d, 0, d, 2d}.
        let bound = block_amax(block) / 2.0 * 1.001;
        for (value, read) in block.iter().zip(read) {
            assert!((value - read).abs() <= bound, "{value} read back as {read}");
        }
    }
}

#[test]
fn values_on_a_block_grid_read_back_exactly() {
    // Each block's reference magnitude makes its scale exactly 1.0, which
    // binary16 holds, so every level of the block is representable.
    // q8_0: amax 127 gives d = 1, every integer code is its own value.
    let mut q8: Vec<f32> = (0..32).map(|j| j as f32 - 16.0).collect();
    q8[0] = 127.0;
    // q4_0: the largest magnitude is -8, so d = -8 / -8 = 1, and every
    // value in -8..=7 is a code.
    let q4: Vec<f32> = (0..32).map(|j| (j % 16) as f32 - 8.0).collect();
    // q2_0: the levels -1, 0, 1, 2 with amax 2 give d = 1 (a candidate).
    let q2: Vec<f32> = (0..32).map(|j| [-1.0_f32, 0.0, 1.0, 2.0][j % 4]).collect();
    for (precision, row) in [
        (KvStorePrecision::Q8_0, q8),
        (KvStorePrecision::Q4_0, q4),
        (KvStorePrecision::Q2_0, q2),
    ] {
        let bytes = encode_kv_row(&row, precision).unwrap();
        let back = decode_kv_row(&bytes, precision).unwrap();
        assert_eq!(back, row, "{}", precision.as_str());
    }
}

#[test]
fn an_all_zero_block_reads_back_as_zeros() {
    for precision in BLOCK_PRECISIONS {
        let bytes = encode_kv_row(&[0.0; 64], precision).unwrap();
        let back = decode_kv_row(&bytes, precision).unwrap();
        assert!(
            back.iter().all(|value| *value == 0.0),
            "{}",
            precision.as_str()
        );
    }
}

#[test]
fn a_non_finite_value_reads_back_non_finite_in_its_block_only() {
    for precision in BLOCK_PRECISIONS {
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = sample_row(64, 19);
            row[5] = poison;
            let bytes = encode_kv_row(&row, precision).unwrap();
            let back = decode_kv_row(&bytes, precision).unwrap();
            assert!(
                back[..32].iter().all(|value| value.is_nan()),
                "{} with {poison}",
                precision.as_str()
            );
            assert!(back[32..].iter().all(|value| value.is_finite()));
        }
    }
}

#[test]
fn a_scale_beyond_binary16_reads_back_non_finite() {
    // amax / 127 exceeds binary16's 65504: the scale does not fit.
    let mut row = vec![0.0_f32; 32];
    row[0] = 1.0e7;
    let bytes = encode_kv_row(&row, KvStorePrecision::Q8_0).unwrap();
    let back = decode_kv_row(&bytes, KvStorePrecision::Q8_0).unwrap();
    assert!(back.iter().all(|value| value.is_nan()));
}

#[test]
fn errors_order_by_precision_and_q2_0_is_lossy() {
    let row = sample_row(32 * 256, 23);
    let relative_rms = |precision: KvStorePrecision| {
        let back = decode_kv_row(&encode_kv_row(&row, precision).unwrap(), precision).unwrap();
        let error: f64 = row
            .iter()
            .zip(&back)
            .map(|(value, read)| f64::from(value - read).powi(2))
            .sum();
        let energy: f64 = row.iter().map(|value| f64::from(*value).powi(2)).sum();
        (error / energy).sqrt()
    };
    let bf16 = relative_rms(KvStorePrecision::Bf16);
    let q8 = relative_rms(KvStorePrecision::Q8_0);
    let q4 = relative_rms(KvStorePrecision::Q4_0);
    let q2 = relative_rms(KvStorePrecision::Q2_0);
    assert!(bf16 < q8 && q8 < q4 && q4 < q2, "{bf16} {q8} {q4} {q2}");
    // q2_0 keeps only a few levels of each value: on this data it loses
    // a large share of the signal, so it stays opt-in.
    assert!(q2 > 0.2, "q2_0 relative RMS error {q2}");
}

#[test]
fn every_precision_parses_back_from_its_name() {
    for precision in KvStorePrecision::ALL {
        assert_eq!(KvStorePrecision::parse(precision.as_str()), Some(precision));
    }
    assert_eq!(
        KvStorePrecision::parse(" q8_0 "),
        Some(KvStorePrecision::Q8_0)
    );
    assert_eq!(KvStorePrecision::parse("q8"), None);
    assert_eq!(KvStorePrecision::parse("fp8"), None);
    assert_eq!(KvStorePrecision::default(), KvStorePrecision::F32);
}

#[test]
fn block_precisions_need_whole_32_value_heads() {
    for precision in [
        KvStorePrecision::Q8_0,
        KvStorePrecision::Q4_0,
        KvStorePrecision::Q2_0,
    ] {
        assert!(precision.supports_head_dimension(32));
        assert!(precision.supports_head_dimension(96));
        assert!(!precision.supports_head_dimension(2));
        assert!(!precision.supports_head_dimension(40));
    }
    assert!(KvStorePrecision::Bf16.supports_head_dimension(2));
    assert!(!KvStorePrecision::Q8_0.is_turboquant());
    assert!(KvStorePrecision::Tq4.is_turboquant());
    // Block sizes: 34, 18 and 10 bytes per 32 values, 2 per value in bf16.
    assert_eq!(KvStorePrecision::Q8_0.head_row_bytes(32), 34);
    assert_eq!(KvStorePrecision::Q4_0.head_row_bytes(64), 36);
    assert_eq!(KvStorePrecision::Q2_0.head_row_bytes(128), 40);
    assert_eq!(KvStorePrecision::Bf16.head_row_bytes(64), 128);
}
