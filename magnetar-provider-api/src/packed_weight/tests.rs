//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use crate::quantization::iq1_m_scale_bits;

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
    bytes.extend(q4_zp_block(0x4000, 15, code));
    let packed = PackedWeight::new(PackedWeightFormat::Q4Zp, 1, 64, true, bytes).unwrap();
    assert_eq!(packed.logical_shape(), [64, 1]);
    let values = packed.dequantize().data;
    for j in 0..32 {
        let q = f32::from(code(j));
        assert_eq!(values[j], 0.5 * q, "value {j}");
        assert_eq!(values[j + 32], 2.0 * (q - 15.0), "value {}", j + 32);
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
    let good = q4_zp_block(0x3800, 15, |_| 3);
    let new = |second: Vec<u8>| {
        let bytes = [good.clone(), second].concat();
        PackedWeight::new(PackedWeightFormat::Q4Zp, 2, 32, false, bytes)
    };
    assert!(new(good.clone()).is_ok());
    let mut reserved = good.clone();
    reserved[3] = 1;
    for bad in [q4_zp_block(0x3800, 16, |_| 3), reserved] {
        let error = new(bad).expect_err("a block no Kernel reads");
        assert!(error.contains("block 1 of a q4_zp weight"), "{error}");
    }
}

/// f16 bit patterns of a quiet NaN, of +infinity and of -infinity.
const NAN_F16: u16 = 0x7e00;
const INFINITY_F16: u16 = 0x7c00;
const NEG_INFINITY_F16: u16 = 0xfc00;

/// Every format with a scale at a plain `f16` offset, with the offsets its scales sit at, written
/// out here rather than read from `f16_scale_offsets()`: a wrong offset in that function would
/// otherwise pass. `Iq1M` has no plain offset (see its own test).
const SCALE_OFFSETS: [(PackedWeightFormat, &[usize]); 16] = [
    (PackedWeightFormat::Q8_0, &[0]),
    (PackedWeightFormat::Q4_0, &[0]),
    (PackedWeightFormat::Iq4Nl, &[0]),
    (PackedWeightFormat::Q2_0, &[0]),
    (PackedWeightFormat::Q4Zp, &[0]),
    (PackedWeightFormat::Iq4Xs, &[0]),
    (PackedWeightFormat::Iq2Xxs, &[0]),
    (PackedWeightFormat::Iq2Xs, &[0]),
    (PackedWeightFormat::Iq2S, &[0]),
    (PackedWeightFormat::Iq3Xxs, &[0]),
    (PackedWeightFormat::Iq3S, &[0]),
    (PackedWeightFormat::Q4K, &[0, 2]),
    (PackedWeightFormat::Q5K, &[0, 2]),
    (PackedWeightFormat::Q2K, &[80, 82]),
    (PackedWeightFormat::Q3K, &[108]),
    (PackedWeightFormat::Q6K, &[208]),
];

/// A block whose scale is NaN or infinite is refused, naming block 0 and its format, wherever the
/// scale sits: every format and every offset of [`SCALE_OFFSETS`] is checked and every failing case
/// is reported together, not only the first.
#[test]
fn refuses_a_non_finite_scale_naming_its_block() {
    let mut failures = Vec::new();
    for (format, offsets) in SCALE_OFFSETS {
        if format.f16_scale_offsets() != offsets {
            failures.push(format!(
                "{}: f16_scale_offsets() is {:?}, expected {offsets:?}",
                format.as_str(),
                format.f16_scale_offsets()
            ));
        }
        for &offset in offsets {
            for (pattern, bad) in [
                ("NaN", NAN_F16),
                ("+inf", INFINITY_F16),
                ("-inf", NEG_INFINITY_F16),
            ] {
                let case = format!(
                    "{} scale at offset {offset} holding {pattern}",
                    format.as_str()
                );
                let mut block = vec![0_u8; format.block_bytes() as usize];
                block[offset..offset + 2].copy_from_slice(&bad.to_le_bytes());
                match PackedWeight::new(format, 1, format.block_elements(), false, block) {
                    Ok(_) => failures.push(format!("{case}: accepted")),
                    Err(error) => {
                        let named = format!("block 0 of a {} weight", format.as_str());
                        if !error.contains(&named) {
                            failures.push(format!("{case}: refused with '{error}'"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} case(s) not refused naming block 0:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A negative finite scale is valid: it multiplies its block's values as it is.
#[test]
fn accepts_a_negative_finite_scale() {
    let code = |j: usize| (j * 7 % 16) as u8;
    let mut bytes = q4_zp_block(0xb800, 0, code); // -0.5
    bytes.extend(q4_zp_block(0x3800, 0, code)); // 0.5
    let packed = PackedWeight::new(PackedWeightFormat::Q4Zp, 1, 64, false, bytes)
        .expect("a negative finite scale is valid");
    let values = packed.dequantize_stored();
    for j in 0..32 {
        assert_eq!(values[j], -0.5 * f32::from(code(j)), "value {j}");
        assert_eq!(values[j + 32], 0.5 * f32::from(code(j)), "value {}", j + 32);
    }
}

/// One `block_iq1_m` block (56 bytes) whose assembled scale `d` is `d_bits`: the inverse of
/// `iq1_m_scale_bits`, writing bits `4k..4k+4` of `d` into the top nibble of scale word `k`. The
/// grid bytes are zero and the low twelve bits of each scale word are zero.
fn iq1_m_block(d_bits: u16) -> Vec<u8> {
    let mut block = vec![0_u8; 48];
    for k in 0..4 {
        let word = ((d_bits >> (4 * k)) & 0xf) << 12;
        block.extend(word.to_le_bytes());
    }
    assert_eq!(block.len(), 56);
    assert_eq!(
        iq1_m_scale_bits(&block),
        d_bits,
        "the test block must assemble to its intended scale bits"
    );
    block
}

/// An `Iq1M` block whose assembled scale is NaN or infinite is refused with the index of that
/// block. The grid bytes are zero, so the `f16` at offset 0 of the block is finite: a check that
/// read the scale there instead of assembling it would accept these blocks.
#[test]
fn refuses_an_iq1_m_block_with_a_non_finite_assembled_scale_naming_its_block() {
    for bad in [INFINITY_F16, NAN_F16] {
        let bytes = [iq1_m_block(0x3c00), iq1_m_block(bad)].concat();
        let error = PackedWeight::new(PackedWeightFormat::Iq1M, 1, 512, false, bytes)
            .expect_err("an Iq1M block with a non-finite assembled scale");
        assert!(error.contains("block 1 of a iq1_m weight"), "{error}");
    }
}

/// An `Iq1M` block whose assembled scale is finite (1.0) is accepted.
#[test]
fn accepts_an_iq1_m_block_with_a_finite_assembled_scale() {
    let bytes = [iq1_m_block(0x3c00), iq1_m_block(0xbc00)].concat();
    PackedWeight::new(PackedWeightFormat::Iq1M, 1, 512, false, bytes)
        .expect("a finite Iq1M scale is valid");
}
