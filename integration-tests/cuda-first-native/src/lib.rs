//! Real first-native CUDA end-to-end proof
//! (`audit-complet-cuda-hot-path-2026-09-08` P1-1).
//!
//! Neither `magnetar-runtime` nor the external Provider crates can prove this
//! on its own: `magnetar-runtime` never depends on `magnetar-provider-cpu` or
//! `magnetar-provider-cuda` (and must not -- Providers are external, optional
//! extensions, `externalize-runtime-extension-modules`), and the Providers'
//! own tests (`tests_hardware_hot_path.rs`)
//! deliberately reimplement the generic Kernel dispatch contract rather
//! than reach `magnetar-runtime`'s private, Qwen-specific dispatch
//! functions (`execute_first_native_graph`, `resolve_first_native_weight_edge`,
//! `resident_resource_affinity`, ...) at all -- those are exactly the
//! functions this crate's own previous audit findings lived in.
//!
//! This crate is the third party that can hold all three: it depends on
//! `magnetar-runtime`'s public, Provider-generic first-native entrypoints
//! (`run_first_native_graph_with_provider`,
//! `run_first_native_graph_with_provider_and_weights` and
//! `run_first_native_extend_graph_with_provider`) and the real external CPU
//! and CUDA Providers, with zero Provider-specific code inside
//! `magnetar-runtime` itself. No library code of its own; see the test module.

#[cfg(test)]
mod tests_cuda_first_native_e2e;
