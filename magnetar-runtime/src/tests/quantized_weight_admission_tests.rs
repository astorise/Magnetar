use crate::model::ModelQuantizationFormat;
use crate::quantized_weight_admission::*;

/// A block-format descriptor with consistent metadata for `format`.
fn block(
    format: ModelQuantizationFormat,
    block_elements: u32,
    shape: [u64; 2],
    byte_len: u64,
) -> QuantizedWeightDescriptor {
    QuantizedWeightDescriptor {
        format,
        shape,
        byte_len,
        block_elements: Some(block_elements),
        scale_present: true,
        zero_point_present: false,
        group_size: None,
        calibration_provenance: None,
    }
}

/// A GPTQ or AWQ descriptor with consistent metadata.
fn group(
    format: ModelQuantizationFormat,
    shape: [u64; 2],
    byte_len: u64,
    group_size: u32,
) -> QuantizedWeightDescriptor {
    QuantizedWeightDescriptor {
        format,
        shape,
        byte_len,
        block_elements: None,
        scale_present: true,
        zero_point_present: true,
        group_size: Some(group_size),
        calibration_provenance: Some("wikitext2-seed0".into()),
    }
}

fn q8(shape: [u64; 2], byte_len: u64) -> QuantizedWeightDescriptor {
    block(ModelQuantizationFormat::GgufQ8, 32, shape, byte_len)
}

fn is_truncated(result: &Result<AdmittedQuantizedWeight, QuantizedWeightRefusal>) -> bool {
    matches!(result, Err(QuantizedWeightRefusal::TruncatedBlock { .. }))
}

fn is_incompatible(result: &Result<AdmittedQuantizedWeight, QuantizedWeightRefusal>) -> bool {
    matches!(
        result,
        Err(QuantizedWeightRefusal::IncompatibleMetadata { .. })
    )
}

#[test]
fn every_block_format_admits_its_exact_byte_length_natively() {
    let cases = [
        (ModelQuantizationFormat::GgufQ8, 32_u32, 34_u64),
        (ModelQuantizationFormat::GgufQ4K, 256, 144),
        (ModelQuantizationFormat::GgufQ5K, 256, 176),
        (ModelQuantizationFormat::GgufQ6K, 256, 210),
    ];
    for (format, block_elements, block_bytes) in cases {
        let shape = [3, 2 * u64::from(block_elements)];
        let descriptor = block(format, block_elements, shape, 3 * 2 * block_bytes);
        let admitted = admit_quantized_weight(&descriptor, false)
            .unwrap_or_else(|refusal| panic!("{format:?} refused: {refusal:?}"));
        assert_eq!(admitted.format(), format);
        assert_eq!(admitted.shape(), shape);
        assert_eq!(admitted.fallback(), QuantizedWeightFallback::Native);
        assert!(!admitted.relabelled());
    }
}

#[test]
fn block_byte_length_that_is_not_whole_blocks_is_truncated() {
    assert!(is_truncated(&admit_quantized_weight(
        &q8([2, 64], 135),
        false
    )));
    assert!(is_truncated(&admit_quantized_weight(
        &q8([2, 64], 135),
        true
    )));
}

#[test]
fn block_length_longer_than_the_shape_by_a_partial_block_is_truncated() {
    // The four blocks the shape needs, plus three stray bytes.
    assert!(is_truncated(&admit_quantized_weight(
        &q8([2, 64], 139),
        false
    )));
}

#[test]
fn whole_blocks_shorter_than_the_shape_needs_are_truncated() {
    // Two blocks of 34 bytes for a [2, 64] Q8_0 tensor that needs four.
    assert!(is_truncated(&admit_quantized_weight(
        &q8([2, 64], 68),
        false
    )));
}

#[test]
fn whole_blocks_longer_than_the_shape_allows_are_incompatible() {
    // Five blocks for a [2, 64] Q8_0 tensor that needs four.
    assert!(is_incompatible(&admit_quantized_weight(
        &q8([2, 64], 170),
        false
    )));
}

#[test]
fn row_that_is_not_whole_blocks_is_truncated() {
    // 48 values per row is not a whole number of 32-value blocks.
    assert!(is_truncated(&admit_quantized_weight(
        &q8([1, 48], 34),
        false
    )));
}

#[test]
fn block_size_must_match_the_format() {
    let wrong = block(ModelQuantizationFormat::GgufQ4K, 32, [1, 256], 144);
    assert!(is_incompatible(&admit_quantized_weight(&wrong, false)));
    let missing = QuantizedWeightDescriptor {
        block_elements: None,
        ..block(ModelQuantizationFormat::GgufQ4K, 256, [1, 256], 144)
    };
    assert!(is_incompatible(&admit_quantized_weight(&missing, false)));
}

#[test]
fn block_format_refuses_a_group_size() {
    let descriptor = QuantizedWeightDescriptor {
        group_size: Some(32),
        ..q8([2, 64], 136)
    };
    assert!(is_incompatible(&admit_quantized_weight(&descriptor, false)));
}

#[test]
fn block_format_requires_a_scale() {
    let descriptor = QuantizedWeightDescriptor {
        scale_present: false,
        ..q8([2, 64], 136)
    };
    assert!(is_incompatible(&admit_quantized_weight(&descriptor, false)));
}

#[test]
fn block_format_refuses_an_external_zero_point() {
    let descriptor = QuantizedWeightDescriptor {
        zero_point_present: true,
        ..q8([2, 64], 136)
    };
    assert!(is_incompatible(&admit_quantized_weight(&descriptor, false)));
}

#[test]
fn formats_without_an_admission_rule_are_incompatible() {
    let descriptor = QuantizedWeightDescriptor {
        block_elements: Some(32),
        ..group(ModelQuantizationFormat::BitsAndBytes, [4, 128], 256, 128)
    };
    assert!(is_incompatible(&admit_quantized_weight(&descriptor, true)));
}

#[test]
fn zero_dimensions_are_invalid_shapes() {
    for shape in [[0, 32], [32, 0]] {
        assert!(matches!(
            admit_quantized_weight(&q8(shape, 0), false),
            Err(QuantizedWeightRefusal::InvalidShape { .. })
        ));
    }
}

#[test]
fn element_count_overflow_is_an_invalid_shape() {
    assert!(matches!(
        admit_quantized_weight(&q8([u64::MAX, 2], 0), false),
        Err(QuantizedWeightRefusal::InvalidShape { .. })
    ));
}

#[test]
fn byte_size_overflow_is_an_invalid_shape() {
    // 2^59 - 1 blocks of 34 bytes overflow u64 even though the element count fits.
    let shape = [u64::MAX / 32, 32];
    assert!(matches!(
        admit_quantized_weight(&q8(shape, 0), false),
        Err(QuantizedWeightRefusal::InvalidShape { .. })
    ));
}

#[test]
fn gptq_direct_group_is_admitted_natively() {
    let descriptor = group(ModelQuantizationFormat::Gptq, [4, 128], 256, 128);
    let admitted = admit_quantized_weight(&descriptor, false).expect("direct GPTQ admits");
    assert_eq!(admitted.format(), ModelQuantizationFormat::Gptq);
    assert_eq!(admitted.fallback(), QuantizedWeightFallback::Native);
    assert!(!admitted.relabelled());
}

#[test]
fn awq_direct_group_is_admitted_natively() {
    let descriptor = group(ModelQuantizationFormat::Awq, [4, 128], 256, 128);
    let admitted = admit_quantized_weight(&descriptor, false).expect("direct AWQ admits");
    assert_eq!(admitted.format(), ModelQuantizationFormat::Awq);
    assert_eq!(admitted.fallback(), QuantizedWeightFallback::Native);
}

#[test]
fn missing_or_blank_calibration_provenance_is_refused_even_when_fallback_is_authorized() {
    for provenance in [None, Some("   ".to_string()), Some(String::new())] {
        for format in [ModelQuantizationFormat::Gptq, ModelQuantizationFormat::Awq] {
            let descriptor = QuantizedWeightDescriptor {
                calibration_provenance: provenance.clone(),
                ..group(format, [4, 128], 256, 128)
            };
            for authorize in [false, true] {
                assert_eq!(
                    admit_quantized_weight(&descriptor, authorize),
                    Err(QuantizedWeightRefusal::MissingCalibrationProvenance),
                    "{format:?} with provenance {provenance:?}, authorize {authorize}"
                );
            }
        }
    }
}

#[test]
fn group_formats_require_a_scale_and_a_group_size_and_refuse_a_block_size() {
    let no_scale = QuantizedWeightDescriptor {
        scale_present: false,
        ..group(ModelQuantizationFormat::Gptq, [4, 128], 256, 128)
    };
    assert!(is_incompatible(&admit_quantized_weight(&no_scale, false)));

    let no_group = QuantizedWeightDescriptor {
        group_size: None,
        ..group(ModelQuantizationFormat::Awq, [4, 128], 256, 128)
    };
    assert!(is_incompatible(&admit_quantized_weight(&no_group, false)));

    let with_block = QuantizedWeightDescriptor {
        block_elements: Some(32),
        ..group(ModelQuantizationFormat::Gptq, [4, 128], 256, 128)
    };
    assert!(is_incompatible(&admit_quantized_weight(&with_block, false)));
}

#[test]
fn group_size_that_does_not_divide_the_axis_is_unsupported_even_when_fallback_is_authorized() {
    // 100 is not a multiple of 128. Enough bytes are given for the payload.
    let descriptor = group(ModelQuantizationFormat::Gptq, [4, 100], 200, 128);
    for authorize in [false, true] {
        assert!(matches!(
            admit_quantized_weight(&descriptor, authorize),
            Err(QuantizedWeightRefusal::UnsupportedGroupLayout { .. })
        ));
    }
}

#[test]
fn zero_group_size_is_an_unsupported_layout() {
    let descriptor = group(ModelQuantizationFormat::Awq, [4, 128], 256, 0);
    assert!(matches!(
        admit_quantized_weight(&descriptor, true),
        Err(QuantizedWeightRefusal::UnsupportedGroupLayout { .. })
    ));
}

#[test]
fn well_formed_group_without_a_direct_kernel_needs_authorization() {
    let descriptor = group(ModelQuantizationFormat::Gptq, [4, 128], 256, 64);
    assert!(matches!(
        admit_quantized_weight(&descriptor, false),
        Err(QuantizedWeightRefusal::DequantizedFallbackNotAuthorized { .. })
    ));
    let admitted = admit_quantized_weight(&descriptor, true).expect("authorized fallback");
    assert_eq!(admitted.fallback(), QuantizedWeightFallback::Dequantized);
    assert!(!admitted.relabelled());
    assert_eq!(admitted.format(), ModelQuantizationFormat::Gptq);
}

#[test]
fn group_payload_shorter_than_four_bits_per_value_is_truncated() {
    // 4 x 128 values need 256 bytes of 4-bit codes; 255 is short.
    let descriptor = group(ModelQuantizationFormat::Gptq, [4, 128], 255, 128);
    assert!(is_truncated(&admit_quantized_weight(&descriptor, true)));
}

#[test]
fn odd_element_count_rounds_the_group_payload_up() {
    // 127 values need 64 bytes. 63 is short, even with fallback authorized.
    let short = group(ModelQuantizationFormat::Awq, [1, 127], 63, 127);
    assert!(is_truncated(&admit_quantized_weight(&short, true)));
    // 64 bytes is enough, so the only remaining refusal is the missing fallback.
    let enough = group(ModelQuantizationFormat::Awq, [1, 127], 64, 127);
    assert!(matches!(
        admit_quantized_weight(&enough, false),
        Err(QuantizedWeightRefusal::DequantizedFallbackNotAuthorized { .. })
    ));
}

#[test]
fn fallback_authorization_never_covers_truncation_or_metadata() {
    // Authorizing a fallback must not admit bytes that are short, or metadata
    // that is incompatible.
    let short = group(ModelQuantizationFormat::Gptq, [4, 128], 255, 64);
    assert!(is_truncated(&admit_quantized_weight(&short, true)));

    let no_scale = QuantizedWeightDescriptor {
        scale_present: false,
        ..group(ModelQuantizationFormat::Gptq, [4, 128], 256, 64)
    };
    assert!(is_incompatible(&admit_quantized_weight(&no_scale, true)));

    let block_size = QuantizedWeightDescriptor {
        block_elements: Some(32),
        ..group(ModelQuantizationFormat::Awq, [4, 128], 256, 64)
    };
    assert!(is_incompatible(&admit_quantized_weight(&block_size, true)));
}

#[test]
fn group_shape_overflow_and_zero_dimensions_are_invalid_shapes() {
    assert!(matches!(
        admit_quantized_weight(
            &group(ModelQuantizationFormat::Awq, [u64::MAX, 2], 0, 128),
            true
        ),
        Err(QuantizedWeightRefusal::InvalidShape { .. })
    ));
    assert!(matches!(
        admit_quantized_weight(
            &group(ModelQuantizationFormat::Gptq, [0, 128], 0, 128),
            true
        ),
        Err(QuantizedWeightRefusal::InvalidShape { .. })
    ));
}
