//! Hardware-agnostic runtime contracts and provider support for Magnetar.
//!
//! The crate root is intentionally a facade. Runtime responsibilities live in
//! architectural modules so the future Component engine and AI domains can be
//! added through dedicated contracts instead of expanding this file again.

pub mod ab_comparison;
pub mod adapter;
pub mod adapter_slots;
pub mod affinity;
pub mod attention_profile;
pub use magnetar_core::artifact_signature;
pub mod batch_class_replay;
pub mod batching;
pub use magnetar_core::binding;
pub use magnetar_core::capability;
pub mod cli_boundary;
pub use magnetar_engine::component;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use magnetar_engine::component_wasmtime;
#[cfg(all(target_arch = "wasm32", feature = "web-component-engine"))]
pub use magnetar_engine::component_web;
pub mod compute;
pub use magnetar_core::compute_types;
pub use magnetar_provider_api::compute_support;
pub mod conformance;
pub mod decision;
pub mod draft_model_source;
pub mod draft_source;
pub mod dtype_planning;
pub use magnetar_core::device;
#[allow(dead_code)]
mod e2e_conformance;
pub use magnetar_graph::execution_graph;
pub use magnetar_kernel::accelerator_package;
pub use magnetar_kernel::compiled_graph;
pub use magnetar_kernel::cuda_launch;
pub use magnetar_kernel::execution_stream;
pub use magnetar_provider_api::execution;
pub mod first_native_implementation_cut;
pub mod first_native_runtime;
pub mod fusion_qualification;
pub mod generation;
pub use magnetar_engine::graph_builder_capability;
pub use magnetar_graph::graph_fusion;
pub use magnetar_graph::graph_passes;
pub use magnetar_graph::low_rank;
pub mod inference_api;
pub mod inference_state;
pub mod inference_state_recurrent;
pub mod instance_routing;
pub use magnetar_kernel::kernel;
pub use magnetar_kernel::kernel_artifact;
pub use magnetar_kernel::kernel_artifact_ingestion;
pub use magnetar_kernel::kernel_artifact_manifest;
pub use magnetar_kernel::kernel_artifact_source;
pub use magnetar_kernel::kernel_autotuning;
pub use magnetar_kernel::kernel_benchmark;
pub use magnetar_kernel::kernel_cache;
pub use magnetar_kernel::kernel_compilation;
#[cfg(not(target_arch = "wasm32"))]
pub mod kernel_bundle_directory;
#[cfg(not(target_arch = "wasm32"))]
pub use kernel_bundle_directory::KernelBundleDirectory;
#[cfg(not(target_arch = "wasm32"))]
pub mod kernel_bundle_layout;
#[cfg(not(target_arch = "wasm32"))]
pub use kernel_bundle_layout::{ConfiguredKernelSource, KernelBundleLayout};
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub mod kernel_component_source;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use kernel_component_source::ComponentServedSource;
pub use magnetar_kernel::kernel_delivery_lifecycle;
pub use magnetar_kernel::kernel_dispatch;
pub use magnetar_kernel::kernel_execution_plan;
pub use magnetar_kernel::kernel_execution_trust;
pub mod kernel_delivery;
pub use kernel_delivery::{
    DeliveredKernel, KERNEL_CAMPAIGN_RESULT_SCHEMA, KERNEL_QUALIFICATION_EVIDENCE_SCHEMA,
    KernelCampaignRefusal, KernelCampaignResult, KernelDeliveryCause, KernelDeliveryError,
    KernelDeliveryRequest, KernelDeliveryStep, KernelDocumentError, KernelPinCause,
    KernelPinChange, KernelPinRefusal, KernelPinRefusalReason, KernelPreparationTicket,
    KernelPromotionError, KernelPromotionHold, KernelPromotionReport, KernelPromotionResume,
    KernelRevocation, KernelSwapError, KernelSwapReport, KernelSwapState, KernelSwapStatus,
    PreparedKernelDelivery, kernel_signature_document, parse_kernel_signature,
    parse_qualification_evidence, qualification_evidence_document,
};
pub mod kernel_execution_config;
pub use magnetar_kernel::kernel_measured_selection;
pub use magnetar_kernel::kernel_preparation;
pub mod kernel_optimization_orchestration;
pub use magnetar_kernel::kernel_performance_model;
pub use magnetar_kernel::kernel_qualification;
pub use magnetar_kernel::kernel_registry;
pub use magnetar_kernel::kernel_selection_policy;
pub mod kv_cache;
pub mod kv_format_planning;
pub mod kv_offload_policy;
pub mod kv_page_pool;
pub mod kv_tier_store;
pub use magnetar_engine::model_component;
pub use magnetar_engine::model_config_capability;
pub use magnetar_graph::memory;
pub use magnetar_model::model;
pub use magnetar_provider_api::hardware;
pub use magnetar_provider_api::layer_placement;
pub mod model_format_roadmap;
pub use magnetar_model::model_identity;
pub mod model_instance;
pub mod model_instance_quota;
pub mod model_loading;
pub mod model_warmup;
pub mod moe_expert_cache;
pub mod moe_expert_placement;
pub mod multi_device_placement;
pub mod observability;
pub mod output_constraints;
pub mod output_grammar;
pub mod overlap_scheduling;
pub mod prefill_admission;
pub use magnetar_core::operator;
pub mod operator_scope;
pub use magnetar_provider_api::operator_semantics;
pub use magnetar_provider_api::packed_weight;
pub mod phase_attribution;
pub mod planning;
pub mod prefix_cache;
pub mod production_model_ingestion;
pub mod provider;
pub use magnetar_core::provider_abi;
pub mod provider_loading;
pub mod provider_roadmap;
pub use magnetar_core::provider_status;
pub use magnetar_provider_api::quantization;
pub mod quantized_weight_admission;
pub mod qwen_model_component;
pub mod reference_cpu;
pub use magnetar_core::resolution;
pub mod row_table;
pub mod runtime;
pub use magnetar_provider_api::runtime_event;
pub mod sampling;
pub mod sampling_plan;
pub mod scheduler;
pub mod serving_loop;
pub mod serving_routing;
pub mod session;
pub mod speculation_control;
pub mod speculative_generation;
pub use magnetar_provider_api::tensor;
pub use magnetar_provider_api::tensor_parallel;
pub use magnetar_provider_api::turboquant;
pub use magnetar_provider_api::{KvStorePrecision, kv_store_round_trip};
pub mod tokenizer;
pub mod tuning_campaign;
pub mod tuning_policy;
pub mod tuning_promotion;
pub use magnetar_core::trace_id;

pub use adapter::*;
pub use adapter_slots::*;
pub use affinity::*;
pub use batching::*;
pub use capability::*;
pub use cli_boundary::*;
pub use component::*;
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub use component_wasmtime::*;
#[cfg(all(target_arch = "wasm32", feature = "web-component-engine"))]
pub use component_web::*;
pub use compute::*;
pub use conformance::*;
pub use cuda_launch::*;
pub use decision::*;
pub use device::*;
pub use e2e_conformance::{
    E2E_EXERCISED_OPERATORS, E2E_FIXTURE_VERSION, E2E_FIXTURE_WEIGHT_DIGEST,
    E2E_FIXTURE_WEIGHT_DIGEST_VERSION, E2E_SUITE_VERSION,
};
pub use execution_graph::*;
pub use execution_stream::*;
pub use first_native_implementation_cut::*;
pub use first_native_runtime::*;
pub use generation::*;
pub use graph_builder_capability::*;
pub use inference_api::*;
pub use kernel::*;
pub use kernel_artifact::*;
pub use kernel_artifact_ingestion::*;
pub use kernel_artifact_manifest::*;
pub use kernel_autotuning::*;
pub use kernel_benchmark::*;
pub use kernel_cache::*;
pub use kernel_compilation::*;
pub use kernel_dispatch::*;
pub use kernel_execution_plan::*;
pub use kernel_performance_model::*;
pub use kernel_preparation::*;
pub use kernel_qualification::*;
pub use kernel_registry::*;
pub use kernel_selection_policy::*;
pub use kv_cache::*;
pub use memory::*;
pub use model::*;
pub use model_component::*;
pub use model_config_capability::*;
pub use model_identity::*;
pub use model_instance::*;
pub use model_instance_quota::*;
pub use model_loading::*;
pub use model_warmup::*;
pub use multi_device_placement::*;
pub use observability::*;
pub use operator::*;
pub use operator_scope::*;
pub use planning::*;
pub use prefix_cache::*;
pub use production_model_ingestion::*;
pub use provider::*;
pub use qwen_model_component::*;
pub use reference_cpu::*;
pub use resolution::*;
pub use row_table::*;
pub use runtime::*;
pub use sampling::*;
pub use scheduler::*;
pub use session::*;
pub use tensor::*;
pub use tokenizer::*;
#[cfg(test)]
mod attention_profile_tests;
#[cfg(test)]
mod draft_source_tests;
#[cfg(test)]
mod graph_fusion_runtime_tests;
#[cfg(test)]
mod kernel_registry_runtime_tests;
#[cfg(test)]
#[path = "tests/model_warmup_wiring_tests.rs"]
mod model_warmup_wiring_tests;
#[cfg(test)]
mod qwen4_exp_semantics_tests;
#[cfg(test)]
mod speculation_control_tests;
#[cfg(test)]
mod tests;
pub mod weight_residency;
pub mod weight_storage;
pub mod weight_streaming;
pub mod weight_streaming_async;
