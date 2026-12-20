//! Metadata for the v1 CPU table ABI. This module never opens an image.

use crate::KernelArtifactFormat;

pub fn format() -> KernelArtifactFormat {
    KernelArtifactFormat::new("magnetar", "cpu-elf").with_version("1")
}

/// Feature positions shared with magnetar_cpu_kernel.h. The caller supplies
/// features usable by this process after OS restrictions and the SIMD cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures(pub u64);

impl CpuFeatures {
    pub const SSE42: u64 = 1 << 0;
    pub const AVX2: u64 = 1 << 1;
    pub const FMA: u64 = 1 << 2;
    pub const AVX512F: u64 = 1 << 3;
    pub const AVX512BW: u64 = 1 << 4;
    pub const AVX512BF16: u64 = 1 << 5;
    pub const AMX_BF16: u64 = 1 << 6;
    pub const NEON: u64 = 1 << 7;
    pub const SVE: u64 = 1 << 8;

    pub fn supports(self, required: Self, target: &str, host: &str) -> bool {
        let allowed = match target {
            "x86_64" => {
                Self::SSE42
                    | Self::AVX2
                    | Self::FMA
                    | Self::AVX512F
                    | Self::AVX512BW
                    | Self::AVX512BF16
                    | Self::AMX_BF16
            }
            "aarch64" => Self::NEON | Self::SVE,
            _ => return false,
        };
        target == host && (self.0 & allowed & required.0) == required.0
    }
}

#[cfg(test)]
mod tests;
