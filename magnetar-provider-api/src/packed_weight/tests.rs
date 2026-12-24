//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;

/// One `block_q8_0`: scale `d` (as f16 bits) then 32 quants.
fn q8_0_block(d_bits: u16, quants: [i8; 32]) -> Vec<u8> {
    let mut block = d_bits.to_le_bytes().to_vec();
    block.extend(quants.iter().map(|&q| q as u8));
    block
}

#[test]
fn rejects_rows_that_are_not_whole_blocks_and_wrong_byte_counts() {
    assert!(PackedWeight::new(PackedWeightFormat::Q8_0, 2, 48, false, vec![0; 68]).is_err());
    assert!(PackedWeight::new(PackedWeightFormat::Q8_0, 2, 32, false, vec![0; 67]).is_err());
    assert!(PackedWeight::new(PackedWeightFormat::Q8_0, 0, 32, false, vec![]).is_err());
    assert!(PackedWeight::new(PackedWeightFormat::Q8_0, 2, 32, false, vec![0; 68]).is_ok());
}

#[test]
fn dequantizes_q8_0_and_applies_the_transposed_storage() {
    // d = 0.5 (f16 0x3800) and d = 2.0 (f16 0x4000).
    let mut first = [0_i8; 32];
    let mut second = [0_i8; 32];
    for i in 0..32 {
        first[i] = i as i8 - 16;
        second[i] = 100 - i as i8;
    }
    let mut bytes = q8_0_block(0x3800, first);
    bytes.extend(q8_0_block(0x4000, second));

    // Stored as 2 rows of 32 values, the graph sees [32, 2].
    let packed = PackedWeight::new(PackedWeightFormat::Q8_0, 2, 32, true, bytes.clone()).unwrap();
    assert_eq!(packed.logical_shape(), [32, 2]);
    let logical = packed.dequantize();
    assert_eq!(logical.shape, vec![32, 2]);
    for k in 0..32 {
        assert_eq!(logical.data[k * 2], 0.5 * f32::from(first[k]));
        assert_eq!(logical.data[k * 2 + 1], 2.0 * f32::from(second[k]));
    }

    let untransposed = PackedWeight::new(PackedWeightFormat::Q8_0, 2, 32, false, bytes).unwrap();
    assert_eq!(untransposed.logical_shape(), [2, 32]);
    assert_eq!(
        untransposed.dequantize().data,
        untransposed.dequantize_stored()
    );
}

/// A `Q4_K` packed weight dequantizes through `ggml-quants.c`'s
/// `dequantize_row_q4_K` arithmetic, and its transposed storage applies
/// like `Q8_0`'s.
#[test]
fn dequantizes_q4_k_and_applies_the_transposed_storage() {
    // Two stored rows of one 256-value super-block each.
    let mut bytes = Vec::new();
    for row in 0..2u8 {
        bytes.extend(0x3c00_u16.to_le_bytes()); // d = 1.0
        bytes.extend(0x3800_u16.to_le_bytes()); // dmin = 0.5
        // Sub-blocks 0..3: scale 2 + row, min 1; 4..7 from the high bits.
        bytes.extend([
            2 + row,
            2 + row,
            2 + row,
            2 + row,
            1,
            1,
            1,
            1,
            0x13,
            0x13,
            0x13,
            0x13,
        ]);
        bytes.extend((0..128u32).map(|i| (i * 7 + u32::from(row)) as u8));
    }
    let weight = PackedWeight::new(PackedWeightFormat::Q4K, 2, 256, true, bytes.clone())
        .expect("two rows of one super-block");
    assert_eq!(weight.logical_shape(), [256, 2]);
    let stored = weight.dequantize_stored();
    assert_eq!(stored, crate::quantization::dequantize_q4_k(&bytes));
    // Element 0 of row 0: low nibble of qs[0] = 0, so -dmin * min = -0.5.
    assert_eq!(stored[0], -0.5);
    // Element 32 of row 0: high nibble of qs[0] = 0 -> -0.5 too; element 1:
    // low nibble of qs[1] = 7 -> 1.0 * 2 * 7 - 0.5.
    assert_eq!(stored[1], 13.5);
    let logical = weight.dequantize();
    assert_eq!(logical.shape, vec![256, 2]);
    for row in 0..2 {
        for col in 0..256 {
            assert_eq!(logical.data[col * 2 + row], stored[row * 256 + col]);
        }
    }
    assert!(PackedWeight::new(PackedWeightFormat::Q4K, 1, 128, true, vec![0; 72]).is_err());
}

/// One `Q4Zp` block: scale `d` (as f16 bits), its zero point, and the code of value `j`.
fn q4_zp_block(d_bits: u16, zero: u8, code: impl Fn(usize) -> u8) -> Vec<u8> {
    let mut block = d_bits.to_le_bytes().to_vec();
    block.extend([zero, 0]);
    block.extend((0..16).map(|j| code(j) | code(j + 16) << 4));
    block
}

/// Each block's values are its own scale times its codes less its own zero point: the two ends of
/// the range a zero point may take, in one row, and the transposed storage a projection has.
#[test]
fn dequantizes_q4_zp_with_the_zero_point_of_each_block() {
    let code = |j: usize| (j * 7 % 16) as u8;
    let mut bytes = q4_zp_block(0x3800, 0, code);
    bytes.extend(q4_zp_block(0x4000, 16, code));
    let packed = PackedWeight::new(PackedWeightFormat::Q4Zp, 1, 64, true, bytes).unwrap();
    assert_eq!(packed.logical_shape(), [64, 1]);
    let values = packed.dequantize().data;
    for j in 0..32 {
        let q = f32::from(code(j));
        assert_eq!(values[j], 0.5 * q, "value {j}");
        assert_eq!(values[j + 32], 2.0 * (q - 16.0), "value {}", j + 32);
    }
}

/// With a zero point of 8 a block holds what the `Q4_0` block of the same scale and codes does.
#[test]
fn a_q4_zp_block_of_zero_point_8_is_a_q4_0_block() {
    let block = q4_zp_block(0xb1c3, 8, |j| (j * 5 % 16) as u8);
    let q4_0 = [&block[..2], &block[4..]].concat();
    assert_eq!(
        crate::quantization::dequantize_q4_zp(&block),
        crate::quantization::dequantize_q4_0(&q4_0)
    );
}

/// A Kernel subtracts the zero point in eight bits: one it could not is refused with the block that
/// holds it, as is a reserved byte some other layout would have written.
#[test]
fn refuses_a_q4_zp_block_with_a_zero_point_out_of_range() {
    let good = q4_zp_block(0x3800, 16, |_| 3);
    let new = |second: Vec<u8>| {
        let bytes = [good.clone(), second].concat();
        PackedWeight::new(PackedWeightFormat::Q4Zp, 2, 32, false, bytes)
    };
    assert!(new(good.clone()).is_ok());
    let mut reserved = good.clone();
    reserved[3] = 1;
    for bad in [q4_zp_block(0x3800, 17, |_| 3), reserved] {
        let error = new(bad).expect_err("a block no Kernel reads");
        assert!(error.contains("block 1 of a q4_zp weight"), "{error}");
    }
}
