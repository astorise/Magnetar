//! Admission of quantized weight tensors before any dispatch
//! (`execute-direct-quantized-weights` tasks 2.3 and 3.3).
//!
//! [`admit_quantized_weight`] is a pure rule over a [`QuantizedWeightDescriptor`]
//! that an ingestion or preparation step fills from the artifact's metadata.
//! It either admits the tensor with an [`AdmittedQuantizedWeight`] or returns
//! one named [`QuantizedWeightRefusal`]. It never converts a refusal into a
//! weaker outcome:
//!
//! - Block formats (GGUF `Q8_0` and the k-, i- and q2_0 quants) are checked
//!   against the block size of [`PackedWeightFormat`]. A byte length that is
//!   not a whole number of blocks, or is shorter than the shape needs, is a
//!   [`QuantizedWeightRefusal::TruncatedBlock`]. A longer, whole-block length,
//!   a block size, group size or zero-point declaration that does not match the
//!   format, or a missing scale declaration, is
//!   [`QuantizedWeightRefusal::IncompatibleMetadata`].
//! - GPTQ and AWQ matrices need a scale declaration, a group size, and a
//!   non-blank calibration provenance. A group size that does not divide the
//!   grouped axis is [`QuantizedWeightRefusal::UnsupportedGroupLayout`]. A
//!   well-formed group size outside [`DIRECT_GROUP_SIZES`] has no direct kernel,
//!   and is admitted as a dequantized fallback only when the caller passes
//!   `authorize_dequantized_fallback`. Otherwise it is
//!   [`QuantizedWeightRefusal::DequantizedFallbackNotAuthorized`].
//! - Zero dimensions and any overflowing shape product or byte count are
//!   [`QuantizedWeightRefusal::InvalidShape`].
//!
//! A dequantized fallback is never reported as direct execution: its
//! [`AdmittedQuantizedWeight`] carries [`QuantizedWeightFallback::Dequantized`]
//! and `relabelled() == false`. The fallback authorization covers only the
//! unsupported-group case. Truncation, metadata and missing provenance are
//! refused even when it is passed.
//!
//! This module is not wired into ingestion, preparation or any Provider. The
//! existing `PackedWeight::new` check on the loader path is separate and
//! unchanged.

use crate::model::ModelQuantizationFormat;
use crate::packed_weight::PackedWeightFormat;

/// Group sizes a direct GPTQ or AWQ matrix kernel may read without a
/// dequantized fallback.
///
/// This is a candidate set, not a qualification claim: the initial supported
/// profile is still open (`execute-direct-quantized-weights` task 1.1).
pub const DIRECT_GROUP_SIZES: &[u32] = &[128];

/// The facts about one quantized weight tensor that admission needs.
///
/// `shape` is `[rows, cols]`. For GPTQ and AWQ, `cols` is the grouped
/// (input) axis that `group_size` must divide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedWeightDescriptor {
    /// The declared quantization format.
    pub format: ModelQuantizationFormat,
    /// The logical `[rows, cols]` shape of the weight.
    pub shape: [u64; 2],
    /// The byte length of the stored weight payload.
    pub byte_len: u64,
    /// The declared block size in values. Required for block formats and
    /// refused for GPTQ and AWQ.
    pub block_elements: Option<u32>,
    /// Whether a scale is declared.
    pub scale_present: bool,
    /// Whether an external zero point is declared. Block formats carry their
    /// zeros in-block, so an external zero point is refused for them.
    pub zero_point_present: bool,
    /// The declared group size. Required for GPTQ and AWQ and refused for block
    /// formats.
    pub group_size: Option<u32>,
    /// The calibration that produced the weight, as a non-blank identifier.
    /// Required for GPTQ and AWQ. It is ignored for block formats.
    pub calibration_provenance: Option<String>,
}

/// The named reason a quantized weight is not admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantizedWeightRefusal {
    /// A zero dimension, or a shape product or byte count that overflows.
    InvalidShape { reason: String },
    /// The byte length is not a whole number of blocks, or is shorter than
    /// the shape needs.
    TruncatedBlock { reason: String },
    /// A block size, group size, scale or zero-point declaration does not
    /// match the format, or the byte length is longer than the shape allows.
    IncompatibleMetadata { reason: String },
    /// The group size does not divide the grouped axis, or is zero, so no
    /// path, direct or dequantized, can admit the layout.
    UnsupportedGroupLayout { reason: String },
    /// A GPTQ or AWQ weight has no calibration provenance.
    MissingCalibrationProvenance,
    /// A well-formed group layout has no direct kernel, and the caller did not
    /// authorize a dequantized fallback.
    DequantizedFallbackNotAuthorized { reason: String },
}

/// How an admitted weight is executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizedWeightFallback {
    /// Computed directly from the packed weight.
    Native,
    /// Dequantized to `f32` by an explicitly authorized fallback. This is never
    /// direct execution.
    Dequantized,
}

/// A quantized weight that passed admission.
///
/// The fields are private so that a caller cannot construct an admission. The
/// result is only produced by [`admit_quantized_weight`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedQuantizedWeight {
    format: ModelQuantizationFormat,
    shape: [u64; 2],
    fallback: QuantizedWeightFallback,
    relabelled: bool,
}

impl AdmittedQuantizedWeight {
    /// The admitted format.
    pub const fn format(&self) -> ModelQuantizationFormat {
        self.format
    }

    /// The admitted `[rows, cols]` shape.
    pub const fn shape(&self) -> [u64; 2] {
        self.shape
    }

    /// Whether execution is native or a dequantized fallback.
    pub const fn fallback(&self) -> QuantizedWeightFallback {
        self.fallback
    }

    /// Whether dequantized execution has been relabelled as direct. Admission
    /// always sets this to `false`.
    pub const fn relabelled(&self) -> bool {
        self.relabelled
    }
}

/// The block layout of a format with in-block scales, when it has one.
const fn block_format(format: ModelQuantizationFormat) -> Option<PackedWeightFormat> {
    use ModelQuantizationFormat as F;
    Some(match format {
        F::GgufQ8 => PackedWeightFormat::Q8_0,
        F::GgufQ4K => PackedWeightFormat::Q4K,
        F::GgufQ5K => PackedWeightFormat::Q5K,
        F::GgufQ6K => PackedWeightFormat::Q6K,
        F::GgufQ2K => PackedWeightFormat::Q2K,
        F::GgufQ3K => PackedWeightFormat::Q3K,
        F::GgufQ4 => PackedWeightFormat::Q4_0,
        F::GgufQ2 => PackedWeightFormat::Q2_0,
        F::GgufIq4Nl => PackedWeightFormat::Iq4Nl,
        F::GgufIq4Xs => PackedWeightFormat::Iq4Xs,
        F::GgufIq2Xxs => PackedWeightFormat::Iq2Xxs,
        F::GgufIq2Xs => PackedWeightFormat::Iq2Xs,
        F::GgufIq2S => PackedWeightFormat::Iq2S,
        F::GgufIq3Xxs => PackedWeightFormat::Iq3Xxs,
        F::GgufIq3S => PackedWeightFormat::Iq3S,
        F::GgufIq1M => PackedWeightFormat::Iq1M,
        F::Gptq | F::Awq | F::BitsAndBytes => return None,
    })
}

/// Admits `descriptor`, or returns its named refusal.
///
/// `authorize_dequantized_fallback` lets a well-formed GPTQ or AWQ layout that
/// has no direct kernel be admitted as a dequantized fallback. It does not
/// cover any other refusal.
pub fn admit_quantized_weight(
    descriptor: &QuantizedWeightDescriptor,
    authorize_dequantized_fallback: bool,
) -> Result<AdmittedQuantizedWeight, QuantizedWeightRefusal> {
    let [rows, cols] = descriptor.shape;
    if rows == 0 || cols == 0 {
        return Err(QuantizedWeightRefusal::InvalidShape {
            reason: format!("shape {rows}x{cols} has a zero dimension"),
        });
    }
    let elements = rows
        .checked_mul(cols)
        .ok_or_else(|| QuantizedWeightRefusal::InvalidShape {
            reason: format!("shape {rows}x{cols} overflows the element count"),
        })?;
    let fallback = match block_format(descriptor.format) {
        Some(block) => {
            admit_block(descriptor, block, elements)?;
            QuantizedWeightFallback::Native
        }
        None => match descriptor.format {
            ModelQuantizationFormat::Gptq | ModelQuantizationFormat::Awq => {
                admit_group(descriptor, elements, authorize_dequantized_fallback)?
            }
            other => {
                return Err(QuantizedWeightRefusal::IncompatibleMetadata {
                    reason: format!("{other:?} has no admission rule"),
                });
            }
        },
    };
    Ok(AdmittedQuantizedWeight {
        format: descriptor.format,
        shape: descriptor.shape,
        fallback,
        relabelled: false,
    })
}

fn admit_block(
    descriptor: &QuantizedWeightDescriptor,
    block: PackedWeightFormat,
    elements: u64,
) -> Result<(), QuantizedWeightRefusal> {
    let [rows, cols] = descriptor.shape;
    let block_elements = block.block_elements();
    let block_bytes = block.block_bytes();
    if descriptor.block_elements.map(u64::from) != Some(block_elements) {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: format!(
                "{} blocks hold {block_elements} values, declared {:?}",
                block.as_str(),
                descriptor.block_elements
            ),
        });
    }
    if descriptor.group_size.is_some() {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: format!("{} blocks take no group size", block.as_str()),
        });
    }
    if !descriptor.scale_present {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: format!("{} declares no scale", block.as_str()),
        });
    }
    if descriptor.zero_point_present {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: format!(
                "{} carries its zeros in-block, an external zero point is declared",
                block.as_str()
            ),
        });
    }
    if !cols.is_multiple_of(block_elements) {
        return Err(QuantizedWeightRefusal::TruncatedBlock {
            reason: format!(
                "a row of {cols} values is not a whole number of {block_elements}-value blocks"
            ),
        });
    }
    // Whole blocks only, so this is exact and cannot exceed `elements`.
    let blocks = elements / block_elements;
    let expected =
        blocks
            .checked_mul(block_bytes)
            .ok_or_else(|| QuantizedWeightRefusal::InvalidShape {
                reason: format!("{rows}x{cols} byte size overflows"),
            })?;
    if !descriptor.byte_len.is_multiple_of(block_bytes) {
        return Err(QuantizedWeightRefusal::TruncatedBlock {
            reason: format!(
                "{} bytes is not a whole number of {block_bytes}-byte {} blocks",
                descriptor.byte_len,
                block.as_str()
            ),
        });
    }
    if descriptor.byte_len < expected {
        return Err(QuantizedWeightRefusal::TruncatedBlock {
            reason: format!(
                "{rows}x{cols} {} needs {expected} bytes, got {}",
                block.as_str(),
                descriptor.byte_len
            ),
        });
    }
    if descriptor.byte_len > expected {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: format!(
                "{rows}x{cols} {} needs {expected} bytes, got {}",
                block.as_str(),
                descriptor.byte_len
            ),
        });
    }
    Ok(())
}

fn admit_group(
    descriptor: &QuantizedWeightDescriptor,
    elements: u64,
    authorize_dequantized_fallback: bool,
) -> Result<QuantizedWeightFallback, QuantizedWeightRefusal> {
    let [rows, cols] = descriptor.shape;
    if descriptor.block_elements.is_some() {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: "group formats take no block size".into(),
        });
    }
    if !descriptor.scale_present {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: "group formats declare no scale".into(),
        });
    }
    let Some(group) = descriptor.group_size else {
        return Err(QuantizedWeightRefusal::IncompatibleMetadata {
            reason: "group formats must declare a group size".into(),
        });
    };
    if descriptor
        .calibration_provenance
        .as_deref()
        .is_none_or(|provenance| provenance.trim().is_empty())
    {
        return Err(QuantizedWeightRefusal::MissingCalibrationProvenance);
    }
    // Four bits per value, rounded up to a whole byte.
    let minimum = elements.div_ceil(2);
    if descriptor.byte_len < minimum {
        return Err(QuantizedWeightRefusal::TruncatedBlock {
            reason: format!(
                "{rows}x{cols} 4-bit payload needs at least {minimum} bytes, got {}",
                descriptor.byte_len
            ),
        });
    }
    // A zero group divides nothing: `is_multiple_of(0)` is false for a non-zero axis.
    if !cols.is_multiple_of(u64::from(group)) {
        return Err(QuantizedWeightRefusal::UnsupportedGroupLayout {
            reason: format!("group size {group} does not divide the {cols}-wide grouped axis"),
        });
    }
    if DIRECT_GROUP_SIZES.contains(&group) {
        Ok(QuantizedWeightFallback::Native)
    } else if authorize_dequantized_fallback {
        Ok(QuantizedWeightFallback::Dequantized)
    } else {
        Err(QuantizedWeightRefusal::DequantizedFallbackNotAuthorized {
            reason: format!(
                "group size {group} has no direct kernel and no dequantized fallback is authorized"
            ),
        })
    }
}
