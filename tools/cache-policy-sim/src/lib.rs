//! Offline cache-policy simulation for
//! `openspec/changes/archive/2026-12-20-attribute-redacted-inference-costs/` (D01).
//!
//! The crate has three parts. [`trace`] turns an instrumented access trace
//! into a redacted one: identities become opaque item indices assigned by
//! first appearance, and the raw labels never reach the export. [`sim`]
//! replays a redacted trace under one [`sim::Policy`] and one budget,
//! counting hits, prefetches, bytes moved and stall time. The offline
//! optimum in [`sim::Policy::OfflineOptimum`] is an oracle bound for analysis
//! only; it needs the complete future that [`trace::OracleStatus`] reports
//! and is never an online policy.
//!
//! The crate measures and reports. It loads no model, selects no Provider and
//! reads only the trace files it is given.

pub mod sim;
pub mod trace;

pub use sim::{CostModel, LadderEntry, LadderRow, Outcome, Policy, SimConfig, SimError, SimReport};
pub use trace::{
    OracleStatus, RawAccess, RawAccessTrace, RedactError, RedactedAccess, RedactedTrace,
    UnavailableReason, redact,
};
