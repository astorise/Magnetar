use super::*;

/// Regression guard for a real bug found while implementing
/// `materialize-weights-from-real-model-artifact`: `offset_bytes` is
/// relative to the tensor-data section's start, not the whole file, and an
/// earlier version of this function ignored `data_section_start` entirely
/// (silently reading the wrong bytes for any nonzero data-section start,
/// exactly the shape a real Safetensors/GGUF file always has once a header
/// precedes the data). This test's `metadata.offset_bytes` deliberately
/// stays relative to the data section (`0`), and a nonzero
/// `data_section_start` is what must be added to land on the tensor's real
/// bytes.
#[test]
fn host_tensors_from_artifact_bytes_honors_nonzero_data_section_start() {
    let (metadata, tensor_bytes) =
        artifact_bytes_test_tensor("weight.a", vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    // A "header" occupies the first 20 bytes; the tensor's own
    // `offset_bytes` (0) is relative to where the data section begins
    // (byte 20), not to the start of `file` itself.
    let mut file = vec![0xAAu8; 20];
    file.extend_from_slice(&tensor_bytes);

    let weights = host_tensors_from_artifact_bytes(std::slice::from_ref(&metadata), &file, 20)
        .expect("well-formed tensor materializes with a nonzero data section start");
    let tensor = weights.get("weight.a").expect("tensor present");
    assert_eq!(tensor.data, vec![1.0, 2.0, 3.0, 4.0]);
}

/// Same edge-case coverage for BF16 -> F32 (task 5.6), which -- because
/// bf16 is a pure truncation of f32 -- also proves the shift-based
/// conversion round-trips every class correctly, not only normal numbers.
#[test]
fn bf16_to_f32_handles_every_numeric_class_exactly() {
    assert_eq!(bf16_to_f32(0x0000).to_bits(), 0f32.to_bits());
    assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0f32).to_bits());
    assert_eq!(bf16_to_f32(0x0001), f32::from_bits(1u32 << 16));
    assert_eq!(bf16_to_f32(0x7F7F), f32::from_bits(0x7F7F_0000));
    assert!(bf16_to_f32(0x7F80).is_infinite() && bf16_to_f32(0x7F80) > 0.0);
    assert!(bf16_to_f32(0xFF80).is_infinite() && bf16_to_f32(0xFF80) < 0.0);
    assert!(bf16_to_f32(0x7FC0).is_nan());
}

/// `add-native-cuda-half-precision-compute` task 2.3: a handful of named
/// values for readability. Not load-bearing on its own -- the exhaustive
/// round-trip tests below already cover every possible bit pattern -- but
/// documents intent for a reader who does not want to reason through that
/// exhaustive coverage.
#[test]
fn f32_to_f16_handles_named_numeric_classes() {
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(2f32.powi(-24)), 0x0001); // smallest subnormal
    assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400); // smallest normal
    assert_eq!(f32_to_f16(65504.0), 0x7BFF); // largest finite
    assert_eq!(f32_to_f16(-65504.0), 0xFBFF);
    assert_eq!(f32_to_f16(70000.0), 0x7C00); // overflow -> +Inf
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

/// The load-bearing verification: every one of the 65,536 possible `u16`
/// bit patterns is, by construction, an exactly representable `f16` value.
/// Decoding it via the already-trusted `f16_to_f32`
/// (`f16_to_f32_handles_every_numeric_class_exactly`) and re-encoding via
/// `f32_to_f16` must reproduce the original bit pattern exactly -- a round
/// trip starting from an exact value should never observe any rounding.
/// `NaN` is the sole exception (IEEE 754 does not mandate any specific
/// payload survive a round trip): only "still NaN" is checked for those.
#[test]
fn f32_to_f16_round_trips_every_possible_f16_bit_pattern_exactly() {
    for bits in 0u32..=0xFFFF {
        let bits = bits as u16;
        let decoded = f16_to_f32(bits);
        let reencoded = f32_to_f16(decoded);
        if decoded.is_nan() {
            assert!(
                f16_to_f32(reencoded).is_nan(),
                "f16 bit pattern {bits:#06x} decoded to NaN {decoded:?} must re-encode to a NaN, got {reencoded:#06x}"
            );
        } else {
            assert_eq!(
                reencoded, bits,
                "f16 bit pattern {bits:#06x} (decoded {decoded:?}) did not round-trip: got {reencoded:#06x}"
            );
        }
    }
}

/// GGUF `block_q8_0` (`ggml-quants.c`'s `dequantize_row_q8_0`, verified
/// against real upstream source, not recalled from memory --
/// `support-gguf-quantized-tensor-dequantization` design.md): `value[i] = d * qs[i]`,
/// `d` the block's `f16` scale, `qs[i]` a signed `int8` taken as-is.
#[test]
fn host_tensors_from_artifact_bytes_dequantizes_q8_0() {
    let mut block = Vec::with_capacity(34);
    block.extend_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0 (f16)
    let qs: Vec<i8> = (-16..16).collect(); // 32 values, -16..=15
    block.extend(qs.iter().map(|&value| value as u8));
    assert_eq!(block.len(), 34);

    let metadata = quantized_tensor_metadata("weight.a", ModelDType::Q8, 32, block.len());
    let weights = host_tensors_from_artifact_bytes(std::slice::from_ref(&metadata), &block, 0)
        .expect("Q8_0 tensor materializes");
    let expected: Vec<f32> = qs.iter().map(|&value| 2.0 * f32::from(value)).collect();
    assert_eq!(weights.get("weight.a").unwrap().data, expected);
}

/// GGUF `block_q4_K` (`ggml-quants.c`'s `dequantize_row_q4_K`, verified
/// against real upstream source): exercises both branches of the shared
/// 12-byte 6-bit scale/min packing (`get_scale_min_k4`, sub-blocks 0-3
/// read directly, sub-blocks 4-7 split across two bytes -- the detail
/// most reimplementations get wrong) and the low/high-nibble-across-two-
/// sub-blocks-per-64-chunk interleaving.
#[test]
fn host_tensors_from_artifact_bytes_dequantizes_q4_k() {
    let mut block = Vec::with_capacity(144);
    block.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    block.extend_from_slice(&0x3C00u16.to_le_bytes()); // dmin = 1.0
    // scales[12]: sub-block 0 -> (d=1, m=0); sub-block 1 -> (d=2, m=3);
    // sub-block 4 -> (d=5, m=2) via the split-byte branch; sub-block 5 ->
    // (d=7, m=3) likewise; sub-blocks 2/3/6/7 left at (0, 0).
    let scales: [u8; 12] = [1, 2, 0, 0, 0, 3, 0, 0, 0x25, 0x37, 0, 0];
    block.extend_from_slice(&scales);
    // qs[128]: bytes 0..32 -> sub-blocks 0/1 (elements 0..64); bytes
    // 32..64 -> sub-blocks 2/3 (elements 64..128, scale 0 either way);
    // bytes 64..96 -> sub-blocks 4/5 (elements 128..192); bytes 96..128
    // -> sub-blocks 6/7 (elements 192..256, scale 0 either way).
    block.extend(std::iter::repeat_n(0x21u8, 32)); // low nibble 1, high nibble 2
    block.extend(std::iter::repeat_n(0x00u8, 32));
    block.extend(std::iter::repeat_n(0x21u8, 32));
    block.extend(std::iter::repeat_n(0x00u8, 32));
    assert_eq!(block.len(), 144);

    let metadata = quantized_tensor_metadata("weight.a", ModelDType::Q4K, 256, block.len());
    let weights = host_tensors_from_artifact_bytes(std::slice::from_ref(&metadata), &block, 0)
        .expect("Q4_K tensor materializes");
    let mut expected = Vec::with_capacity(256);
    // Each element's value is d_sb * nibble_value - m_sb, where d_sb =
    // block_d * sub_scale and m_sb = block_dmin * sub_min (block_d =
    // block_dmin = 1.0 here) -- not d_sb - m_sb alone; the nibble value
    // (1 for a 0x21 byte's low nibble, 2 for its high nibble) is a real
    // factor, easy to drop by mistake when hand-computing this.
    expected.extend(std::iter::repeat_n(1.0f32 * 1.0 - 0.0, 32)); // sub-block 0: d_sb=1*1=1, nibble=1, m_sb=1*0=0 -> 1*1-0
    expected.extend(std::iter::repeat_n(2.0f32 * 2.0 - 3.0, 32)); // sub-block 1: d_sb=1*2=2, nibble=2, m_sb=1*3=3 -> 2*2-3
    expected.extend(std::iter::repeat_n(0.0f32, 64)); // sub-blocks 2/3: scale/min 0
    expected.extend(std::iter::repeat_n(5.0f32 * 1.0 - 2.0, 32)); // sub-block 4: d_sb=1*5=5, nibble=1, m_sb=1*2=2 -> 5*1-2
    expected.extend(std::iter::repeat_n(7.0f32 * 2.0 - 3.0, 32)); // sub-block 5: d_sb=1*7=7, nibble=2, m_sb=1*3=3 -> 7*2-3
    expected.extend(std::iter::repeat_n(0.0f32, 64)); // sub-blocks 6/7: scale/min 0
    assert_eq!(weights.get("weight.a").unwrap().data, expected);
}

/// GGUF `block_q5_K` (`ggml-quants.c`'s `dequantize_row_q5_K`): shares
/// `block_q4_K`'s scale/min packing (already exercised above) -- this
/// test isolates the one thing unique to Q5_K, the `qh` high-bit plane
/// reconstructing a 5-bit value (`q5 = (ql & 0xF) | (qh & bit ? 16 : 0)`).
#[test]
fn host_tensors_from_artifact_bytes_dequantizes_q5_k() {
    let mut block = Vec::with_capacity(176);
    block.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    block.extend_from_slice(&0x3C00u16.to_le_bytes()); // dmin = 1.0
    // Only sub-block 0 carries a nonzero scale (d=1, m=0); every other
    // sub-block's scale/min stays 0, so its elements are 0 regardless of
    // ql/qh content.
    let scales: [u8; 12] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    block.extend_from_slice(&scales);
    // qh[32]: only element 0's high bit is set (bit 0, matching u1=1 for
    // the first 64-chunk's first sub-block).
    let mut qh = [0u8; 32];
    qh[0] = 0x01;
    block.extend_from_slice(&qh);
    // qs[128]: only element 0's low nibble is 1; every other low nibble
    // (and every high nibble, which belongs to sub-block 1, scale 0) is 0.
    let mut qs = [0u8; 128];
    qs[0] = 0x01;
    block.extend_from_slice(&qs);
    assert_eq!(block.len(), 176);

    let metadata = quantized_tensor_metadata("weight.a", ModelDType::Q5K, 256, block.len());
    let weights = host_tensors_from_artifact_bytes(std::slice::from_ref(&metadata), &block, 0)
        .expect("Q5_K tensor materializes");
    let mut expected = vec![0.0f32; 256];
    // element 0: q5 = (1 & 0xF) | 16 = 17 -> 1.0 * 17 - 0.0 = 17.0
    expected[0] = 17.0;
    assert_eq!(weights.get("weight.a").unwrap().data, expected);
}

/// Decision 8: a declared tensor digest is verified against the *original*
/// F16 storage bytes, not the converted F32 representation.
#[test]
fn host_tensors_from_artifact_bytes_verifies_f16_digest_against_original_bytes() {
    let bytes = f16_bytes(&[0x3C00]);
    let mut metadata = f16_tensor_metadata("weight.a", vec![1], bytes.len());
    metadata.digest = Some(ModelDigest::sha256(&bytes));

    let weights = host_tensors_from_artifact_bytes(std::slice::from_ref(&metadata), &bytes, 0)
        .expect("F16 tensor with a matching digest materializes");
    assert_eq!(weights.get("weight.a").unwrap().data, vec![1.0]);
}
