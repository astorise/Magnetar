//! First-native runtime execution and conformance support.
//!
//! Assembles a minimal, deterministic Qwen-like fixture model and drives it
//! through the real Runtime Inference API surface -- model resolution,
//! Model Loading, Model Instance creation, session creation, tokenization,
//! generation, streaming, and cleanup -- using genuine Reference CPU numeric
//! kernels for the forward pass (not canned output), so the success path is
//! a real, if tiny, end-to-end inference run. The `e2e_conformance` module is
//! now a compatibility wrapper around this runtime-owned implementation.

use crate::ProductionArtifactPayloadSource;
use crate::ProviderExecutionResult;
use crate::adapter::AdapterSetId;
use crate::affinity::*;
use crate::batching::*;
use crate::cli_boundary::*;
use crate::component::*;
use crate::compute;
use crate::compute::*;
use crate::conformance::first_native_model_execution_profile;
use crate::device::DeviceId;
use crate::execution_graph::*;
use crate::generation::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use crate::graph_builder_capability::*;
use crate::inference_api::*;
use crate::kernel::*;
use crate::kernel_artifact::{
    CompiledKernelArtifactId, PreparedKernel, PreparedKernelGeneration, PreparedKernelIdAllocator,
};
use crate::kernel_dispatch::*;
use crate::kernel_execution_plan::{
    ExecutionGraphSemanticFingerprint, FingerprintedGraph, PlanGuard, PlanGuardContext,
    PlanMemoryRequirements, PlanNodeBinding, PreparedExecutionPhase, PreparedExecutionPlan,
    PreparedExecutionPlanError, PreparedExecutionPlanExecutor, PreparedExecutionPlanGeneration,
    PreparedExecutionPlanId, PreparedExecutionPlanScope, PreparedPlanNodeExecution,
    ResourceBindingPlan, semantic_graph_fingerprint,
};
use crate::kernel_optimization_orchestration::run_kernel_optimization_orchestration_conformance;
use crate::kernel_registry::*;
use crate::kv_cache::*;
use crate::memory::*;
use crate::model::*;
use crate::model_component::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use crate::model_config_capability::*;
use crate::model_instance::*;
use crate::model_loading::*;
use crate::operator::*;
use crate::operator_scope::*;
use crate::phase_attribution::StepPhase;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use crate::phase_attribution::{PhaseAttributionReport, StepKind};
use crate::prefix_cache::*;
use crate::provider::*;
use crate::qwen_model_component;
use crate::qwen_model_component::*;
use crate::reference_cpu::*;
use crate::runtime::*;
use crate::sampling::*;
use crate::session::*;
use crate::tensor::*;
use crate::tokenizer::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest as ShaDigest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_campaign_tests;
#[cfg(test)]
mod kernel_delivery_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_promotion_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_release_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_trial_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_tuner_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod kernel_tuning_tests;
#[cfg(test)]
mod kv_store_allocation_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod neighbour_provider_tests;
#[cfg(test)]
mod prefill_admission_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod routing_e2e_tests;
#[cfg(test)]
mod tests;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod adapters;
mod chat_session;
mod component_graphs;
mod conformance_report;
mod decode_program;
mod dispatch;
use dispatch::default_host_provider_binding;
pub use dispatch::{
    ReferenceRowProjection, project_row_table_range_reference_cpu, project_row_table_reference_cpu,
    project_row_table_tiles_reference_cpu,
};
mod engine;
mod executor;
mod expert_ranking;
mod fixture;
mod graph_execution;
mod history_decode_planning;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod kernel_promotion;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod kernel_release;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod kernel_trial;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod kernel_tuner;
mod kv_history_inputs;
mod kv_pool;
// The KV qualification bench (`quantize-kv-history` task group 4) drives the
// step API, so it has the same cfg as the step-path users.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub mod kv_qualification;
mod kv_state;
pub(crate) mod prefill_buckets;
mod prefill_chunks;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod prefill_observation;
mod prepared_plans;
mod production;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod production_config;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod production_encoder;
mod recurrent_state;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod reuse;
mod row_gather;
mod segments;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
// Parts of the step API and the batch entry of the serving executor are
// reached from the unit tests only, so the non-test build allows dead code
// here. `ProductionLoadedModel::serve` is the production entry.
#[allow(dead_code)]
mod session_steps;
// The step API's types, nameable by callers that match its outcomes.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use session_steps::{
    FirstNativePrefixPrefill, FirstNativeStepPhase, FirstNativeStepSession, ProductionServing,
    RestoreChoice, ServedEvent, ServedUpdate, SessionOffloadError, SessionOffloadReceipt,
    SessionRestore, inspectable_rng,
};
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod shared_decode;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
mod text_deltas;
mod weights;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use adapters::{LoraAdapter, LoraWeights};
pub use chat_session::*;
pub use component_graphs::*;
pub use conformance_report::*;
pub(crate) use dispatch::*;
pub use engine::*;
pub use executor::*;
pub use expert_ranking::*;
pub use fixture::*;
pub use graph_execution::*;
pub use history_decode_planning::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use kernel_trial::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use kernel_tuner::*;
use kv_pool::*;
pub use kv_pool::{KvPrecisionResolution, KvPrecisions};
use kv_state::*;
use magnetar_provider_api::KvStorePrecision;
pub use prepared_plans::*;
pub use production::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use production_config::production_runtime_config;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use production_config::set_production_runtime_config;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use production_encoder::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use reuse::MAX_REGISTERED_PREFIXES;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
use reuse::PrefixStore;
pub use segments::*;
pub use weights::*;

// `e2e_conformance_report_json` (an always-on, production `pub fn`) splices
// in two extra checks only under `#[cfg(test)]` -- both check_* functions
// now live in `tests` (#54/#63's test-code-out-of-production-files move),
// so this re-export is what lets that still-production call site reach
// them.
#[cfg(test)]
pub(crate) use tests::{check_eos_token_stops_generation, check_graph_production_and_execution};

// Without a Component engine (`wasmtime-component-engine` off, or `wasm32`)
// the test build of this module falls back to the Rust-synthesized graph
// oracle, which lives in `tests`.
#[cfg(all(
    test,
    not(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))
))]
use tests::{
    build_first_native_graphs_from_component_output, qwen_component_graph_semantics_for_prompt,
};
