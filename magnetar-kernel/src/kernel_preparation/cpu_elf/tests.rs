use super::*;

#[test]
fn feature_subset_is_architecture_specific_and_closed() {
    assert_eq!(format().stable_key(), "magnetar:cpu-elf@1");
    let x86 = "x86_64";
    let arm = "aarch64";
    let avx = CpuFeatures(CpuFeatures::AVX2 | CpuFeatures::FMA);
    assert!(avx.supports(avx, x86, x86));
    assert!(!CpuFeatures(CpuFeatures::AVX2).supports(avx, x86, x86));
    assert!(!avx.supports(CpuFeatures(0), x86, arm));
    let all = CpuFeatures(u64::MAX);
    assert!(!all.supports(CpuFeatures(1 << 63), x86, x86));
    assert!(!all.supports(CpuFeatures(CpuFeatures::NEON), x86, x86));
    assert!(all.supports(CpuFeatures(CpuFeatures::NEON), arm, arm));
    assert!(!all.supports(CpuFeatures(0), "other", "other"));
}
