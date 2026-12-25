//! Decision tests for the no-CUDA gate of `tests_real_checkpoint_smoke`.
//! They need no GPU: they pin `without_cuda`, the function the real
//! checkpoint CUDA test calls when no CUDA-capable Device is available.

use crate::tests_real_checkpoint_smoke::{WithoutCuda, without_cuda};

#[test]
fn unset_require_cuda_skips_quietly_when_no_cuda_device_is_available() {
    assert_eq!(without_cuda(None), WithoutCuda::Skip);
}

#[test]
fn require_cuda_one_fails_when_no_cuda_device_is_available() {
    assert_eq!(without_cuda(Some("1")), WithoutCuda::Fail);
}

#[test]
fn only_the_exact_value_one_requires_cuda() {
    assert_eq!(without_cuda(Some("0")), WithoutCuda::Skip);
    assert_eq!(without_cuda(Some("")), WithoutCuda::Skip);
    assert_eq!(without_cuda(Some("true")), WithoutCuda::Skip);
}
