//! Real Qualcomm QNN (`magnetar-provider-qnn`) integration tests through
//! `magnetar-runtime` and against `magnetar-provider-cpu` (`ReferenceCpu`).
//!
//! Why this lives in `Magnetar/integration-tests/qnn-hardware` instead of inside
//! `providers/qnn`:
//! - `magnetar-provider-qnn` stays a clean standalone Provider crate with no
//!   dependency on `magnetar-runtime` or sibling `providers/cpu`.
//! - `magnetar-runtime` never depends on any externalized Provider crate.
//! - This integration crate connects all three: registering `QnnProvider`
//!   alongside `ReferenceCpuProvider` inside one `Runtime`, dispatching via
//!   `KernelRegistry` and `KernelDispatcher`, verifying every QNN operator
//!   against `magnetar-provider-cpu`, running heterogeneous CPU -> HTP -> GPU
//!   stages, and exercising HTP context binary serialization on live Android
//!   Qualcomm hardware (`android-qualcomm-smoke.yml`).

#[cfg(test)]
mod tests_qnn_integration;
