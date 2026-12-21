//! Reference codecs of the KV history precisions that are not TurboQuant
//! (`quantize-kv-history`): `bf16`, and the 32-value block forms `q8_0`,
//! `q4_0` and `q2_0`.
//!
//! A store holds each head's row as its stored bytes ([`encode_kv_row`]);
//! reading it back ([`decode_kv_row`]) gives the values attention computes
//! with, so a Provider that stores a precision in a compact layout and a
//! Provider that keeps the round trip in `f32` agree on every value.
//!
//! Layouts (all little-endian, scales are IEEE binary16 unless noted):
//!
//! - `bf16`: each value as its `bfloat16` (round to nearest, ties to even),
//!   2 bytes.
//! - `q8_0`: GGUF `block_q8_0`, 34 bytes per 32 values: `d` then 32 `i8`
//!   codes `q`, value `d * q`, `d = max|x| / 127`. Byte-compatible with
//!   [`crate::quantization::dequantize_q8_0`].
//! - `q4_0`: GGUF `block_q4_0`, 18 bytes per 32 values: `d` then 16 bytes;
//!   value `j` and `j + 16` are the low and high nibble `q` of byte `j`,
//!   value `d * (q - 8)`, `d = mx / -8` with `mx` the value of largest
//!   magnitude. Byte-compatible with [`crate::quantization::dequantize_q4_0`].
//! - `q2_0`: this change's 2-bit KV form, 10 bytes per 32 values: `d` then
//!   8 bytes of 2-bit codes `c` (value `j` in byte `j / 4` at bit
//!   `2 * (j % 4)`), value `d * (c - 1)`: the level set of the weight
//!   format `Q2_0` ([`crate::quantization::dequantize_q2_0`]), with 32
//!   values per block instead of 64, so a KV block never crosses a head
//!   (every supported head width is a multiple of 32). The encoder picks
//!   `d` from `max|x| * {0.5, 0.625, ..., 1.0}` by least squared error over
//!   the block; any such `d` keeps every value within `max|x| / 2` of its
//!   own. Zero is a level, so the bulk of a block with a few large values
//!   reads back near zero.
//!
//! A block whose values are not all finite, or whose scale does not fit
//! binary16, stores a NaN scale and reads back NaN: a non-finite value is
//! never read as a plausible one (as with TurboQuant's norm).

use crate::quantization::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::turboquant::KvStorePrecision;

/// Values per block of the block precisions. A head never crosses a block:
/// `head_dimension` is a multiple of this for every block precision.
pub const KV_BLOCK_ELEMENTS: usize = 32;

/// Bytes per `q8_0` block (`d` and 32 codes).
pub const Q8_0_KV_BLOCK_BYTES: usize = 34;
/// Bytes per `q4_0` block (`d` and 16 bytes of nibbles).
pub const Q4_0_KV_BLOCK_BYTES: usize = 18;
/// Bytes per `q2_0` block (`d` and 8 bytes of 2-bit codes).
pub const Q2_0_KV_BLOCK_BYTES: usize = 10;

/// The binary16 NaN a block with a non-finite value stores as its scale.
const NAN_SCALE: u16 = 0x7E00;

/// The bytes one head row of `head_dimension` values takes in `precision`
/// under this module's layouts; `None` for precisions this module does not
/// encode (`f32` and TurboQuant), or a width that is not whole blocks.
pub fn kv_row_bytes(precision: KvStorePrecision, head_dimension: u64) -> Option<u64> {
    match precision {
        KvStorePrecision::Bf16 => Some(2 * head_dimension),
        KvStorePrecision::Q8_0 | KvStorePrecision::Q4_0 | KvStorePrecision::Q2_0 => {
            if head_dimension == 0 || !head_dimension.is_multiple_of(KV_BLOCK_ELEMENTS as u64) {
                return None;
            }
            let block = block_bytes(precision)? as u64;
            Some(head_dimension / KV_BLOCK_ELEMENTS as u64 * block)
        }
        KvStorePrecision::F32 | KvStorePrecision::Tq4 | KvStorePrecision::Tq3 => None,
    }
}

fn block_bytes(precision: KvStorePrecision) -> Option<usize> {
    match precision {
        KvStorePrecision::Q8_0 => Some(Q8_0_KV_BLOCK_BYTES),
        KvStorePrecision::Q4_0 => Some(Q4_0_KV_BLOCK_BYTES),
        KvStorePrecision::Q2_0 => Some(Q2_0_KV_BLOCK_BYTES),
        _ => None,
    }
}

/// `row` (a whole number of heads, each a multiple of the block width for
/// the block precisions) as its stored bytes in `precision`. `None` for a
/// precision this module does not encode or a row that is not whole
/// blocks.
pub fn encode_kv_row(row: &[f32], precision: KvStorePrecision) -> Option<Vec<u8>> {
    match precision {
        KvStorePrecision::Bf16 => Some(
            row.iter()
                .flat_map(|value| f32_to_bf16(*value).to_le_bytes())
                .collect(),
        ),
        KvStorePrecision::Q8_0 | KvStorePrecision::Q4_0 | KvStorePrecision::Q2_0 => {
            if !row.len().is_multiple_of(KV_BLOCK_ELEMENTS) {
                return None;
            }
            let mut out =
                Vec::with_capacity(row.len() / KV_BLOCK_ELEMENTS * block_bytes(precision)?);
            let (blocks, _) = row.as_chunks::<KV_BLOCK_ELEMENTS>();
            for block in blocks {
                match precision {
                    KvStorePrecision::Q8_0 => encode_q8_0_block(block, &mut out),
                    KvStorePrecision::Q4_0 => encode_q4_0_block(block, &mut out),
                    _ => encode_q2_0_block(block, &mut out),
                }
            }
            Some(out)
        }
        KvStorePrecision::F32 | KvStorePrecision::Tq4 | KvStorePrecision::Tq3 => None,
    }
}

/// The values `bytes` (as [`encode_kv_row`] wrote them) read back as, in
/// `f32`. `None` for a precision this module does not decode or bytes that
/// are not whole records of it.
pub fn decode_kv_row(bytes: &[u8], precision: KvStorePrecision) -> Option<Vec<f32>> {
    match precision {
        KvStorePrecision::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return None;
            }
            Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
                    .collect(),
            )
        }
        KvStorePrecision::Q8_0 | KvStorePrecision::Q4_0 | KvStorePrecision::Q2_0 => {
            let block = block_bytes(precision)?;
            if !bytes.len().is_multiple_of(block) {
                return None;
            }
            let mut out = Vec::with_capacity(bytes.len() / block * KV_BLOCK_ELEMENTS);
            for record in bytes.chunks_exact(block) {
                let scale = f16_to_f32(u16::from_le_bytes([record[0], record[1]]));
                let codes = &record[2..];
                match precision {
                    KvStorePrecision::Q8_0 => {
                        out.extend(codes.iter().map(|&code| scale * f32::from(code as i8)))
                    }
                    KvStorePrecision::Q4_0 => {
                        let mut values = [0.0f32; KV_BLOCK_ELEMENTS];
                        for (j, &byte) in codes.iter().enumerate() {
                            values[j] = scale * (f32::from(byte & 0x0F) - 8.0);
                            values[j + 16] = scale * (f32::from(byte >> 4) - 8.0);
                        }
                        out.extend(values);
                    }
                    _ => out.extend((0..KV_BLOCK_ELEMENTS).map(|j| {
                        let code = (codes[j / 4] >> (2 * (j % 4))) & 3;
                        scale * (f32::from(code) - 1.0)
                    })),
                }
            }
            Some(out)
        }
        KvStorePrecision::F32 | KvStorePrecision::Tq4 | KvStorePrecision::Tq3 => None,
    }
}

/// The scale a block of reference magnitude `reference` (signed for `q4_0`)
/// stores for `divisor`, as binary16 bits, and the reciprocal the codes are
/// taken with (the reciprocal of the stored scale, so the codes and the
/// scale agree). A scale that does not fit binary16 is the NaN scale.
fn block_scale(reference: f32, divisor: f32) -> (u16, f32) {
    let bits = f32_to_f16(reference / divisor);
    let stored = f16_to_f32(bits);
    if !stored.is_finite() {
        return (NAN_SCALE, 0.0);
    }
    let inverse = if stored == 0.0 { 0.0 } else { 1.0 / stored };
    (bits, inverse)
}

fn encode_q8_0_block(block: &[f32], out: &mut Vec<u8>) {
    if block.iter().any(|value| !value.is_finite()) {
        out.extend(NAN_SCALE.to_le_bytes());
        out.extend(std::iter::repeat_n(0u8, KV_BLOCK_ELEMENTS));
        return;
    }
    let amax = block.iter().fold(0.0f32, |max, value| max.max(value.abs()));
    let (scale, inverse) = block_scale(amax, 127.0);
    out.extend(scale.to_le_bytes());
    out.extend(
        block
            .iter()
            .map(|value| (value * inverse).round().clamp(-127.0, 127.0) as i8 as u8),
    );
}

fn encode_q4_0_block(block: &[f32], out: &mut Vec<u8>) {
    if block.iter().any(|value| !value.is_finite()) {
        out.extend(NAN_SCALE.to_le_bytes());
        out.extend(std::iter::repeat_n(0u8, Q4_0_KV_BLOCK_BYTES - 2));
        return;
    }
    // The value of largest magnitude, with its sign: it maps to code 0.
    let largest = block.iter().fold(0.0f32, |largest, value| {
        if value.abs() > largest.abs() {
            *value
        } else {
            largest
        }
    });
    let (scale, inverse) = block_scale(largest, -8.0);
    out.extend(scale.to_le_bytes());
    let codes: Vec<u8> = block
        .iter()
        .map(|value| (value * inverse + 8.0).round().clamp(0.0, 15.0) as u8)
        .collect();
    out.extend((0..16).map(|j| codes[j] | (codes[j + 16] << 4)));
}

fn encode_q2_0_block(block: &[f32], out: &mut Vec<u8>) {
    if block.iter().any(|value| !value.is_finite()) {
        out.extend(NAN_SCALE.to_le_bytes());
        out.extend(std::iter::repeat_n(0u8, Q2_0_KV_BLOCK_BYTES - 2));
        return;
    }
    let amax = block.iter().fold(0.0f32, |max, value| max.max(value.abs()));
    // Candidate scales `amax * k / 8`, k = 4..=8: with levels `-d, 0, d, 2d`
    // each value is within `amax / 2` of a level. The least-error one wins;
    // the first wins a tie, so the choice is deterministic.
    let mut best: Option<(f64, u16, [u8; 8])> = None;
    for k in 4..=8 {
        let (scale, inverse) = block_scale(amax * k as f32 / 8.0, 1.0);
        let stored = f16_to_f32(scale);
        let mut packed = [0u8; 8];
        let mut error = 0.0f64;
        for (j, value) in block.iter().enumerate() {
            // Nearest level `c - 1` of `value * inverse`, ties up.
            let code = (value * inverse + 1.5).floor().clamp(0.0, 3.0) as u8;
            packed[j / 4] |= code << (2 * (j % 4));
            let read = stored * (f32::from(code) - 1.0);
            error += f64::from(value - read).powi(2);
        }
        if best.is_none_or(|(least, _, _)| error < least) {
            best = Some((error, scale, packed));
        }
    }
    let (_, scale, packed) = best.unwrap_or((0.0, NAN_SCALE, [0; 8]));
    out.extend(scale.to_le_bytes());
    out.extend(packed);
}

#[cfg(test)]
mod tests;
