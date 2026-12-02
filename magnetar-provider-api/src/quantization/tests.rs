//! Tests of the quantization helpers.

use super::*;

/// `Q2_0` blocks of every code in every position, with several scales.
fn blocks() -> Vec<u8> {
    let mut raw = Vec::new();
    for (block, d) in [0.0_f32, 1.0, 0.0625, -3.5, 12.25].into_iter().enumerate() {
        raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for byte in 0..16_usize {
            // Four different codes in a byte, rotating with the block.
            let codes = [
                (byte + block) % 4,
                (byte / 2 + 2 * block + 1) % 4,
                (3 * byte + block) % 4,
                (byte * byte + block) % 4,
            ];
            raw.push(
                codes
                    .iter()
                    .enumerate()
                    .map(|(i, code)| (*code as u8) << (2 * i))
                    .sum(),
            );
        }
    }
    raw
}

#[test]
fn a_q2_0_block_expands_to_two_q4_0_blocks_with_the_same_values() {
    let raw = blocks();
    let expanded = expand_q2_0_to_q4_0(&raw);
    assert_eq!(expanded.len(), raw.len() * 2);
    assert_eq!(dequantize_q4_0(&expanded), dequantize_q2_0(&raw));
}
