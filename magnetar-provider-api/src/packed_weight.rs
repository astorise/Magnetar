//! Packed (block-quantized) Model Instance weights
//! (`execute-direct-quantized-weights`, B03).
//!
//! A packed weight keeps a checkpoint's validated quantized bytes as they
//! were stored instead of expanding them to `f32` at load. Model Loading
//! offers one to the Instance's Provider through
//! [`crate::ProviderExecutionApi::write_packed_weight_tensor`]; a
//! Provider that computes directly from the format stores it, any other
//! declines, and Model Loading then dequantizes it to `f32` exactly as
//! before. Which of the two happened is never hidden: the Provider's answer
//! is the only thing that decides it.
//!
//! The packed bytes describe a 2D matrix *as stored*: `stored_rows` rows of
//! `stored_cols` values, each row a run of consecutive blocks. The matrix
//! the graph sees is either that matrix or, when `transposed`, its
//! transpose (a checkpoint stores a projection as `[out, in]` with its
//! blocks along `in`; the graph multiplies by `[in, out]`).

use crate::quantization::{f16_to_f32, iq1_m_scale_bits};
use crate::tensor::HostTensor;

/// `magnetar_runtime::model::ModelTensorMetadata::layout` value declaring that a
/// tensor's bytes store the transpose of its declared (logical) shape:
/// a 2D tensor declared `[rows, cols]` is stored as `[cols, rows]`.
pub const TRANSPOSED_STORAGE_LAYOUT: &str = "transposed";

/// A block quantization format a packed weight may use.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PackedWeightFormat {
    /// GGUF `block_q8_0`: 32 values per block, an `f16` scale `d` followed
    /// by 32 signed 8-bit quants; `value[i] = d * q[i]`.
    Q8_0,
    /// GGUF `block_q4_K`: 256 values per super-block, 144 bytes -- `f16`
    /// `d` and `dmin`, twelve bytes packing eight 6-bit sub-block scales and
    /// mins, then 128 bytes of 4-bit quants; `value = d * scale * q - dmin
    /// * min` per 32-value sub-block.
    Q4K,
    /// GGUF `block_q5_K`: 256 values per super-block, 176 bytes -- `f16`
    /// `d` and `dmin`, the twelve `Q4_K` scale and min bytes, a 32-byte
    /// high-bit plane, then 128 bytes of low 4-bit quants; `value = d *
    /// scale * q - dmin * min` per 32-value sub-block, `q` 5 bits.
    Q5K,
    /// GGUF `block_q6_K`: 256 values per super-block, 210 bytes -- 128
    /// bytes of low 4-bit quants, 64 bytes of high 2-bit quants, sixteen
    /// signed 8-bit sub-block scales, then an `f16` `d`; `value = d *
    /// scale * (q - 32)` per 16-value sub-block.
    Q6K,
    /// GGUF `block_q2_K`: 256 values per super-block, 84 bytes -- sixteen
    /// sub-block bytes (4-bit scale low, 4-bit min high), 64 bytes of
    /// 2-bit quants, then `f16` `d` and `dmin`; `value = d * scale * q -
    /// dmin * min` per 16-value sub-block.
    Q2K,
    /// GGUF `block_q3_K`: 256 values per super-block, 110 bytes -- a
    /// 32-byte high-bit mask, 64 bytes of low 2-bit quants, twelve bytes
    /// packing sixteen 6-bit scales, then an `f16` `d`; `value = d *
    /// (scale - 32) * (q - 4)` per 16-value sub-block.
    Q3K,
    /// GGUF `block_q4_0`: 32 values per block, 18 bytes -- an `f16` `d`,
    /// then 16 bytes of 4-bit quants laid out like `IQ4_NL`'s indices;
    /// `value = d * (q - 8)` ([`crate::quantization::Q4_0_VALUES`]).
    Q4_0,
    /// GGUF `block_iq4_nl`: 32 values per block, 18 bytes -- an `f16`
    /// `d`, then 16 bytes of 4-bit indices into [`crate::quantization::
    /// IQ4_NL_VALUES`]; `value = d * table[index]`.
    Iq4Nl,
    /// GGUF `block_iq4_xs`: 256 values per super-block, 136 bytes -- an
    /// `f16` `d`, eight 6-bit sub-block scales in six bytes, then 128
    /// bytes of `IQ4_NL` indices; `value = d * (scale - 32) * table[index]`.
    Iq4Xs,
    /// GGUF `block_iq2_xxs`: 256 values per super-block, 66 bytes of grid
    /// indices, signs and scales (`crate::quantization::dequantize_iq2_xxs`).
    Iq2Xxs,
    /// GGUF `block_iq2_xs`: 256 values per super-block, 74 bytes of grid
    /// indices, signs and scales (`crate::quantization::dequantize_iq2_xs`).
    Iq2Xs,
    /// GGUF `block_iq2_s`: 256 values per super-block, 82 bytes of grid
    /// indices, signs and scales (`crate::quantization::dequantize_iq2_s`).
    Iq2S,
    /// GGUF `block_iq3_xxs`: 256 values per super-block, 98 bytes of grid
    /// indices, signs and scales (`crate::quantization::dequantize_iq3_xxs`).
    Iq3Xxs,
    /// GGUF `block_iq3_s`: 256 values per super-block, 110 bytes of grid
    /// indices, signs and scales (`crate::quantization::dequantize_iq3_s`).
    Iq3S,
    /// GGUF `block_iq1_m`: 256 values per super-block, 56 bytes of 11-bit
    /// grid indices, sign bits and scales (`crate::quantization::dequantize_iq1_m`).
    Iq1M,
    /// Strata `block_q2_0` (GGML type 42): 64 values per block, 18 bytes --
    /// an `f16` `d`, then 16 bytes of 2-bit codes; `value = d * (code - 1)`
    /// (`crate::quantization::dequantize_q2_0`).
    Q2_0,
    /// 32 values per block, 20 bytes -- an `f16` `d`, a zero point `z` in a
    /// byte, a byte of zero, then 16 bytes of 4-bit codes laid out like
    /// `Q4_0`'s; `value = d * (q - z)`
    /// ([`crate::quantization::dequantize_q4_zp`]). Not a GGUF format: it is
    /// what an AWQ or an asymmetric GPTQ group holds, whose zero point is its
    /// own, repeated for each block of 32 of its values.
    Q4Zp,
}

impl PackedWeightFormat {
    pub const fn block_elements(self) -> u64 {
        match self {
            Self::Q8_0 | Self::Q4_0 | Self::Iq4Nl | Self::Q4Zp => 32,
            Self::Q2_0 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq4Xs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq1M => 256,
        }
    }

    pub const fn block_bytes(self) -> u64 {
        match self {
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4_0 | Self::Iq4Nl | Self::Q2_0 => 18,
            Self::Iq4Xs => 136,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq1M => 56,
            Self::Q4Zp => 20,
        }
    }

    /// Byte offsets, within a block, of the `f16` scales its values are
    /// multiplied by: the block's `d`, and a super-block's `dmin` where the
    /// format has one. Empty for `Iq1M`, whose `d` is not a plain `f16`: it
    /// is spread over the top nibbles of its scale words, and
    /// [`crate::quantization::iq1_m_scale_bits`] assembles it for the
    /// finiteness check.
    pub const fn f16_scale_offsets(self) -> &'static [usize] {
        match self {
            Self::Q8_0
            | Self::Q4_0
            | Self::Iq4Nl
            | Self::Q2_0
            | Self::Q4Zp
            | Self::Iq4Xs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S => &[0],
            Self::Q4K | Self::Q5K => &[0, 2],
            Self::Q2K => &[80, 82],
            Self::Q3K => &[108],
            Self::Q6K => &[208],
            Self::Iq1M => &[],
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4_0 => "q4_0",
            Self::Iq4Nl => "iq4_nl",
            Self::Iq4Xs => "iq4_xs",
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq2Xs => "iq2_xs",
            Self::Iq2S => "iq2_s",
            Self::Iq3Xxs => "iq3_xxs",
            Self::Iq3S => "iq3_s",
            Self::Iq1M => "iq1_m",
            Self::Q2_0 => "q2_0",
            Self::Q4Zp => "q4_zp",
        }
    }
}

/// A validated packed matrix; see the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedWeight {
    format: PackedWeightFormat,
    stored_rows: u64,
    stored_cols: u64,
    transposed: bool,
    bytes: Vec<u8>,
}

impl PackedWeight {
    /// Validates that `bytes` holds exactly `stored_rows` rows of
    /// `stored_cols` values in `format`, each row a whole number of blocks;
    /// that every scale of every block (see
    /// [`PackedWeightFormat::f16_scale_offsets`] and
    /// [`crate::quantization::iq1_m_scale_bits`]) is finite, so a NaN or
    /// infinite scale is refused with the index of its block; and that a
    /// `Q4Zp` block holds a zero point Kernels can subtract in eight bits.
    /// A negative finite scale is valid.
    pub fn new(
        format: PackedWeightFormat,
        stored_rows: u64,
        stored_cols: u64,
        transposed: bool,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        if stored_rows == 0 || stored_cols == 0 {
            return Err("a packed weight needs at least one row and one column".into());
        }
        if !stored_cols.is_multiple_of(format.block_elements()) {
            return Err(format!(
                "a {} row of {stored_cols} values is not a whole number of {}-value blocks",
                format.as_str(),
                format.block_elements()
            ));
        }
        let expected = (stored_cols / format.block_elements())
            .checked_mul(format.block_bytes())
            .and_then(|row_bytes| row_bytes.checked_mul(stored_rows))
            .ok_or_else(|| "packed weight byte size overflowed".to_string())?;
        if bytes.len() as u64 != expected {
            return Err(format!(
                "a {stored_rows}x{stored_cols} {} weight needs {expected} bytes, got {}",
                format.as_str(),
                bytes.len()
            ));
        }
        check_finite_scales(format, &bytes)?;
        if format == PackedWeightFormat::Q4Zp {
            crate::quantization::check_q4_zp_blocks(&bytes)?;
        }
        Ok(Self {
            format,
            stored_rows,
            stored_cols,
            transposed,
            bytes,
        })
    }

    pub fn format(&self) -> PackedWeightFormat {
        self.format
    }

    pub fn stored_rows(&self) -> u64 {
        self.stored_rows
    }

    pub fn stored_cols(&self) -> u64 {
        self.stored_cols
    }

    pub fn transposed(&self) -> bool {
        self.transposed
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The shape the graph sees: `[stored_cols, stored_rows]` when
    /// transposed, `[stored_rows, stored_cols]` otherwise.
    pub fn logical_shape(&self) -> [u64; 2] {
        if self.transposed {
            [self.stored_cols, self.stored_rows]
        } else {
            [self.stored_rows, self.stored_cols]
        }
    }

    /// The stored values in row-major stored order, dequantized exactly as
    /// `ggml-quants.c`'s `dequantize_row_q{4,8}_0`, `dequantize_row_q{2,3,4,5,6}_K` and
    /// `dequantize_row_iq4_{nl,xs}`
    /// do.
    pub fn dequantize_stored(&self) -> Vec<f32> {
        match self.format {
            PackedWeightFormat::Q4K => crate::quantization::dequantize_q4_k(&self.bytes),
            PackedWeightFormat::Q5K => crate::quantization::dequantize_q5_k(&self.bytes),
            PackedWeightFormat::Q6K => crate::quantization::dequantize_q6_k(&self.bytes),
            PackedWeightFormat::Q2K => crate::quantization::dequantize_q2_k(&self.bytes),
            PackedWeightFormat::Q3K => crate::quantization::dequantize_q3_k(&self.bytes),
            PackedWeightFormat::Q4_0 => crate::quantization::dequantize_q4_0(&self.bytes),
            PackedWeightFormat::Iq4Nl => crate::quantization::dequantize_iq4_nl(&self.bytes),
            PackedWeightFormat::Iq4Xs => crate::quantization::dequantize_iq4_xs(&self.bytes),
            PackedWeightFormat::Iq2Xxs => crate::quantization::dequantize_iq2_xxs(&self.bytes),
            PackedWeightFormat::Iq2Xs => crate::quantization::dequantize_iq2_xs(&self.bytes),
            PackedWeightFormat::Iq2S => crate::quantization::dequantize_iq2_s(&self.bytes),
            PackedWeightFormat::Iq3Xxs => crate::quantization::dequantize_iq3_xxs(&self.bytes),
            PackedWeightFormat::Iq3S => crate::quantization::dequantize_iq3_s(&self.bytes),
            PackedWeightFormat::Iq1M => crate::quantization::dequantize_iq1_m(&self.bytes),
            PackedWeightFormat::Q2_0 => crate::quantization::dequantize_q2_0(&self.bytes),
            PackedWeightFormat::Q4Zp => crate::quantization::dequantize_q4_zp(&self.bytes),
            PackedWeightFormat::Q8_0 => self
                .bytes
                .as_chunks::<34>()
                .0
                .iter()
                .flat_map(|block| {
                    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    block[2..].iter().map(move |&q| d * f32::from(q as i8))
                })
                .collect(),
        }
    }

    /// The logical matrix as `f32`: what a Provider that declines the packed
    /// weight receives instead.
    pub fn dequantize(&self) -> HostTensor {
        let stored = self.dequantize_stored();
        let shape = self.logical_shape();
        let data = if self.transposed {
            transpose(
                &stored,
                self.stored_rows as usize,
                self.stored_cols as usize,
            )
        } else {
            stored
        };
        HostTensor::new(shape.to_vec(), data)
            .expect("a validated packed weight dequantizes to its own element count")
    }
}

/// Refuses `bytes` when a block of `format` holds an `f16` scale that is NaN
/// or infinite: every value of such a block would be NaN or infinite, and a
/// Provider would return that silently. The error names the first such block.
/// `bytes` must be a whole number of blocks: a trailing partial block is not
/// checked, so callers check the length first.
pub fn check_finite_scales(format: PackedWeightFormat, bytes: &[u8]) -> Result<(), String> {
    let offsets = format.f16_scale_offsets();
    for (block, bytes) in bytes
        .chunks_exact(format.block_bytes() as usize)
        .enumerate()
    {
        let finite = if format == PackedWeightFormat::Iq1M {
            f16_to_f32(iq1_m_scale_bits(bytes)).is_finite()
        } else {
            offsets.iter().all(|&offset| {
                f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).is_finite()
            })
        };
        if !finite {
            return Err(format!(
                "block {block} of a {} weight holds a NaN or infinite scale",
                format.as_str()
            ));
        }
    }
    Ok(())
}

/// The row-major transpose of a `rows x cols` matrix.
#[doc(hidden)]
pub fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = values[row * cols + col];
        }
    }
    out
}

/// A Provider's answer to [`crate::ProviderExecutionApi::write_packed_weight_tensor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PackedWeightWrite {
    /// The Provider stored the packed bytes and computes from them.
    Stored,
    /// The Provider does not compute from this format; nothing was stored.
    Declined,
}

#[cfg(test)]
mod tests;
