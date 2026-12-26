use crate::affinity::*;

use crate::capability::*;

use crate::component::*;

use crate::compute::*;

use crate::device::*;

use crate::e2e_conformance::*;

use crate::execution_graph::*;

use crate::generation::*;

use crate::inference_api::*;

use crate::kernel::*;

use crate::kernel_artifact::*;

use crate::kernel_artifact_ingestion::*;

use crate::kernel_artifact_manifest::*;

use crate::kernel_cache::*;

use crate::kernel_compilation::*;

use crate::kernel_dispatch::*;

use crate::kernel_execution_plan::*;

use crate::kernel_registry::*;

use crate::kernel_selection_policy::*;

use crate::memory::*;

use crate::model::*;

use crate::model_instance::*;

use crate::model_loading::*;

use crate::observability::*;

use crate::operator::*;

use crate::planning::*;

use crate::production_model_ingestion::*;

use crate::provider::*;

use crate::reference_cpu::*;

use crate::resolution::*;

use crate::runtime::*;

use crate::scheduler::*;

use crate::session::*;

use crate::tensor::*;

use crate::tokenizer::*;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

mod ab_comparison_tests;
mod artifacts_tests;
mod draft_model_source_tests;
mod dtype_planning_tests;
mod execution_pins_tests;
mod fusion_qualification_tests;
mod generation_routing_tests;
mod inference_api_tests;
mod inference_state_recurrent_tests;
mod instance_routing_tests;
mod kernel_generation_leases_tests;
mod kernels_tests;
mod kv_cache_tests;
mod kv_format_planning_tests;
mod kv_offload_policy_tests;
mod kv_tier_store_tests;
mod memory_quota_tests;
mod model_loading_tests;
mod model_scope_keys_tests;
mod moe_expert_cache_tests;
mod moe_expert_placement_tests;
mod multiplex_conformance_tests;
mod output_grammar_tests;
mod providers_tests;
mod quantized_weight_admission_tests;
mod scheduling_tests;
mod speculation_wiring_tests;
mod tensors_tests;
mod tuning_campaign_tests;
mod tuning_promotion_tests;
mod weight_streaming_async_tests;
mod weight_streaming_tests;

pub(crate) struct TestProvider {
    pub(crate) metadata: ProviderMetadata,
    pub(crate) initialized: AtomicBool,
    pub(crate) shut_down: AtomicBool,
    pub(crate) fail_initialization: bool,
    pub(crate) health: ProviderHealth,
    pub(crate) status_snapshot: Option<ProviderStatusSnapshot>,
    pub(crate) capability_health: BTreeMap<CapabilityId, HealthState>,
    pub(crate) devices: Vec<Arc<dyn Device>>,
    pub(crate) execution_api: Option<Arc<dyn ProviderExecutionApi>>,
    pub(crate) kernel_advertisements: Vec<KernelAdvertisement>,
}

impl TestProvider {
    pub(crate) fn new(name: &str) -> Self {
        Self {
            metadata: ProviderMetadata::new(name, "1", "test", "test"),
            initialized: AtomicBool::new(false),
            shut_down: AtomicBool::new(false),
            fail_initialization: false,
            health: ProviderHealth::Available,
            status_snapshot: None,
            capability_health: BTreeMap::new(),
            devices: Vec::new(),
            execution_api: None,
            kernel_advertisements: Vec::new(),
        }
    }
}

pub(crate) fn capability(name: &str, version: CapabilityVersion) -> Capability {
    Capability::new(
        CapabilityId::new(name),
        version,
        CapabilityDescriptor::new("test capability")
            .with_contract(WitInterface::new(name, version.to_string())),
    )
}

pub(crate) fn provider_with_capabilities(
    name: &str,
    capabilities: impl IntoIterator<Item = Capability>,
) -> TestProvider {
    let mut provider = TestProvider::new(name);
    provider.metadata.capabilities.extend(capabilities);
    provider
}

pub(crate) fn simple_elementwise_compute_graph(name: &str) -> ComputeGraph {
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    ComputeGraph::new(ComputeGraphId::new(name)).with_node(
        ComputeNode::new(
            ComputeNodeId::new("node"),
            ComputeOperationDescriptor::new(ComputeOperationFamily::Elementwise)
                .with_dtype(ComputeDType::Float32)
                .with_layout(ComputeLayout::Dense),
        )
        .with_output(ComputeNodeOutput::new(
            ComputeOutputId::new("out"),
            descriptor,
        )),
    )
}

impl Provider for TestProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.kernel_advertisements.clone()
    }
    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }
    fn health(&self) -> ProviderHealth {
        self.health
    }
    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.status_snapshot
            .clone()
            .unwrap_or_else(|| ProviderStatusSnapshot::from_health_report(self.health_report()))
    }
    fn capability_health(&self, capability: &CapabilityBinding) -> Option<CapabilityHealth> {
        Some(CapabilityHealth::new(
            ProviderBinding::new(&self.metadata.name),
            capability.clone(),
            self.capability_health
                .get(capability.id())
                .copied()
                .unwrap_or(self.health),
        ))
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        if self.fail_initialization {
            return Err(ProviderError::Lifecycle("unavailable".into()));
        }
        self.initialized.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.devices.clone()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.shut_down.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.execution_api.clone()
    }
}

pub(crate) struct TestProviderExecutionApi {
    pub(crate) submitted: Mutex<Vec<ProviderExecutionRequest>>,
    pub(crate) released: AtomicBool,
    pub(crate) cancel_outcome: Mutex<ProviderCancellationOutcome>,
    pub(crate) outputs: Mutex<Vec<TensorResourceDescriptor>>,
    /// The pinned host memory quota the Runtime handed over, if any.
    pub(crate) host_quota: Mutex<Option<magnetar_provider_api::HostMemoryQuota>>,
    /// Pinned host bytes this fake reports (task 2.4).
    pub(crate) reported_pinned_host_bytes: AtomicU64,
    /// The minimum Device share this fake signals; `None` keeps the default.
    pub(crate) min_device_share: Option<u64>,
    /// The tuning values this fake declares, and what the Runtime resolved for it.
    pub(crate) tuning_declarations: Vec<magnetar_provider_api::ProviderTuningDeclaration>,
    pub(crate) tuning: Mutex<Option<magnetar_provider_api::ProviderTuning>>,
}

impl TestProviderExecutionApi {
    pub(crate) fn new() -> Self {
        Self {
            submitted: Mutex::new(Vec::new()),
            released: AtomicBool::new(false),
            cancel_outcome: Mutex::new(ProviderCancellationOutcome::Unsupported),
            outputs: Mutex::new(Vec::new()),
            host_quota: Mutex::new(None),
            reported_pinned_host_bytes: AtomicU64::new(0),
            min_device_share: None,
            tuning_declarations: Vec::new(),
            tuning: Mutex::new(None),
        }
    }

    pub(crate) fn set_reported_pinned_host_bytes(&self, bytes: u64) {
        self.reported_pinned_host_bytes
            .store(bytes, Ordering::SeqCst);
    }
}

impl ProviderExecutionApi for TestProviderExecutionApi {
    fn apply_host_memory_quota(
        &self,
        quota: &magnetar_provider_api::HostMemoryQuota,
    ) -> Result<(), ProviderExecutionError> {
        *self.host_quota.lock().unwrap() = Some(quota.clone());
        Ok(())
    }
    fn reported_pinned_host_bytes(&self) -> u64 {
        self.reported_pinned_host_bytes.load(Ordering::SeqCst)
    }
    fn min_device_host_memory_share_bytes(&self) -> u64 {
        self.min_device_share
            .unwrap_or(magnetar_provider_api::DEFAULT_MIN_DEVICE_SHARE_BYTES)
    }
    fn tuning_declarations(&self) -> Vec<magnetar_provider_api::ProviderTuningDeclaration> {
        self.tuning_declarations.clone()
    }
    fn apply_tuning(
        &self,
        tuning: &magnetar_provider_api::ProviderTuning,
    ) -> Result<(), ProviderExecutionError> {
        *self.tuning.lock().unwrap() = Some(tuning.clone());
        Ok(())
    }
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = ProviderExecutionHandle::new(
            request.operation,
            request.plan.id.clone(),
            request.provider.clone(),
            request.device.clone(),
        );
        self.submitted.lock().unwrap().push(request);
        Ok(handle)
    }
    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        let mut status = ProviderExecutionStatus::new(handle.clone(), SchedulingState::Running);
        status.progress = Some(
            ProviderExecutionProgress::new(1, 3).with_message("provider execution is running"),
        );
        Ok(status)
    }
    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        Ok(*self.cancel_outcome.lock().unwrap())
    }
    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        Ok(ProviderExecutionResult::completed(
            handle.clone(),
            self.outputs.lock().unwrap().clone(),
        ))
    }
    fn release(&self, _handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.released.store(true, Ordering::SeqCst);
        Ok(())
    }
}

pub(crate) fn first_native_report_fixture(provider_summary: &str) -> E2eConformanceReport {
    E2eConformanceReport {
        suite_version: E2E_SUITE_VERSION.into(),
        fixture_version: E2E_FIXTURE_VERSION.into(),
        runtime_version: MAGNETAR_RUNTIME_VERSION.into(),
        provider_summary: provider_summary.into(),
        device_summary: REFERENCE_CPU_DEVICE_ID.into(),
        model_component_summary: "e2e-qwen-fixture@1.0.0".into(),
        operator_coverage: ["matmul".into(), "rmsnorm".into()].into_iter().collect(),
        kernel_coverage: [
            "reference-cpu/matmul".into(),
            "reference-cpu/rmsnorm".into(),
        ]
        .into_iter()
        .collect(),
        test_cases: [
            "success-path-no-shortcut-validated",
            "operator-coverage",
            "kernel-coverage",
            "reference-cpu-selected-through-kernel-registry",
            "no-shortcut-direct-provider-rejected",
            "no-shortcut-direct-kernel-invocation-rejected",
        ]
        .into_iter()
        .map(E2eTestResult::passed)
        .collect(),
        redacted: true,
        duration_millis: 1,
        timestamp_unix_seconds: 0,
    }
}

#[test]
fn compute_wit_defines_the_stabilized_run_surface() {
    let wit = include_str!("../wit/compute.wit");
    assert!(wit.contains("package magnetar:compute@2.0.0;"));
    assert!(wit.contains("resource tensor"));
    assert!(wit.contains("resource graph"));
    assert!(wit.contains("resource operation"));
    assert!(wit.contains("enum operation-family"));
    assert!(wit.contains("type operation-id = string"));
    assert!(wit.contains("record operation-schema"));
    assert!(wit.contains("record operation-schema-support"));
    assert!(wit.contains("variant operation-attribute"));
    assert!(wit.contains("record operation-input-rule"));
    assert!(wit.contains("record operation-output-rule"));
    assert!(wit.contains("record operation-descriptor"));
    assert!(wit.contains("schema-id: option<operation-id>"));
    assert!(wit.contains("attributes: list<tuple<string, operation-attribute>>"));
    assert!(wit.contains("record graph-descriptor"));
    assert!(wit.contains("record graph-node"));
    assert!(wit.contains("variant graph-value-ref"));
    assert!(wit.contains("record shape-descriptor"));
    assert!(wit.contains("variant dtype-descriptor"));
    assert!(wit.contains("variant layout-descriptor"));
    assert!(wit.contains("record view-descriptor"));
    assert!(wit.contains("record tensor-resource-descriptor"));
    assert!(wit.contains("enum data-movement-kind"));
    assert!(wit.contains("record host-buffer-descriptor"));
    assert!(wit.contains("record data-movement-support"));
    assert!(wit.contains("record data-movement-descriptor"));
    assert!(wit.contains("enum placement-intent"));
    assert!(wit.contains("preserve-source-affinity"));
    assert!(wit.contains("runtime-selected"));
    assert!(wit.contains("host-accessible"));
    assert!(wit.contains("enum host-staging-policy"));
    assert!(wit.contains("forbid"));
    assert!(wit.contains("permit"));
    assert!(wit.contains("placement: placement-intent"));
    assert!(wit.contains("host-staging: host-staging-policy"));
    assert!(wit.contains("world compute-consumer"));
    assert!(wit.contains("import run"));
    assert!(!wit.contains("target-provider"));
    assert!(!wit.contains("target-device"));
    assert!(!wit.contains("target-affinity-group"));
    assert!(wit.contains("invalid-shape"));
    assert!(wit.contains("size-overflow"));
    assert!(wit.contains("unsupported-operation-family"));
    assert!(wit.contains("invalid-tensor-descriptor"));
    assert!(wit.contains("invalid-dtype"));
    assert!(wit.contains("invalid-operation-attribute"));
    assert!(wit.contains("invalid-operation-arity"));
    assert!(wit.contains("invalid-output-descriptor"));
    assert!(wit.contains("unsupported-dtype"));
    assert!(wit.contains("unsupported-layout"));
    assert!(wit.contains("unsupported-data-movement"));
    assert!(wit.contains("no-compatible-provider"));
    assert!(wit.contains("policy-rejected-provider"));
    assert!(wit.contains("provider-unavailable"));
    assert!(wit.contains("device-unavailable"));
    assert!(wit.contains("provider-pinned-resource"));
    assert!(wit.contains("device-bound-resource"));
    assert!(wit.contains("artifact-fingerprint-mismatch"));
    assert!(wit.contains("affinity-group-mismatch"));
    assert!(wit.contains("execution-interrupted"));
    assert!(wit.contains("execution-cancelled"));
    assert!(wit.contains("invalid-host-buffer"));
    assert!(wit.contains("invalid-transfer"));
    assert!(wit.contains("unsupported-conversion"));
    assert!(wit.contains("materialization-required"));
    assert!(wit.contains("enum compute-error-phase"));
    assert!(wit.contains("enum compute-error-severity"));
    assert!(wit.contains("record compute-diagnostic"));
    assert!(wit.contains("enum recovery-hint"));
    assert!(wit.contains("diagnostics: list<compute-diagnostic>"));
    assert!(wit.contains("recovery-hints: list<recovery-hint>"));
    assert!(wit.contains("submit: func("));
    assert!(wit.contains("result<operation, compute-error>"));
    assert!(!wit.contains("BackendStorage"));
    assert!(!wit.contains("Tensor`"));
    assert!(!wit.contains("autograd"));
    assert!(!wit.contains("training"));
    assert!(!wit.contains("kernel-name"));
    assert!(!wit.contains("queue"));
    assert!(!wit.contains("custom-operation"));
}

#[test]
fn runtime_source_does_not_restore_legacy_backend_or_plugin_surface() {
    let source = include_str!("lib.rs");
    let forbidden = [
        concat!("trait ", "Backend"),
        concat!("register_", "backend"),
        concat!("preferred_", "backend"),
        concat!("backend_", "names"),
        concat!("trait ", "Plugin"),
        concat!("Plugin", "Registry"),
    ];

    for term in forbidden {
        assert!(
            !source.contains(term),
            "legacy architecture surface remains in runtime source: {term}"
        );
    }
}

#[test]
fn public_component_api_does_not_expose_wasmtime_native_types() {
    let public_sources = [
        include_str!("lib.rs"),
        include_str!("../../magnetar-engine/src/lib.rs"),
        include_str!("../../magnetar-engine/src/component.rs"),
    ];
    let forbidden = [
        "wasmtime::Engine",
        "wasmtime::Config",
        "wasmtime::Store",
        "wasmtime::component::Component",
        "wasmtime::component::Linker",
        "wasmtime::component::Instance",
        "wasmtime::Trap",
        "wasmtime::Error",
    ];

    for source in public_sources {
        for term in forbidden {
            assert!(
                !source.contains(term),
                "public Component API exposes concrete engine type: {term}"
            );
        }
    }
}

pub(crate) fn temp_component_artifact_dir(label: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "magnetar-component-artifact-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

pub(crate) fn trust_store_yaml(digest: &str) -> String {
    format!(
        r#"schema: magnetar-component-trust
schema_version: 1
trusted_digests:
  - "{digest}"
rejected_digests: []
revoked_digests: []
trusted_publishers: []
trusted_sources: []
development:
  allow_unsigned_local: false
"#
    )
}

pub(crate) fn generation_tokenizer_metadata() -> TokenizerMetadata {
    TokenizerMetadata {
        id: TokenizerId::new("fixture").unwrap(),
        artifact: TokenizerArtifactId::new("fixture-tokenizer").unwrap(),
        digest: ModelDigest::sha256(b"tokenizer"),
        family: TokenizerFamily::new("fixture").unwrap(),
        revision: TokenizerRevision::new("1.0.0").unwrap(),
        vocabulary_size: 256,
        added_token_count: 2,
        token_id_range: TokenIdRange::new(1, 300),
        model_max_length: Some(16),
        special_tokens: vec![SpecialToken::new(SpecialTokenKind::Eos, "<eos>", 299)],
        additional_special_tokens: vec![SpecialToken::new(SpecialTokenKind::Stop, "<stop>", 298)],
        byte_fallback: false,
        normalization: None,
        pre_tokenizer: None,
        supports_offsets: true,
        supports_token_type_ids: false,
        supports_browser: true,
    }
}

#[derive(Clone)]
pub(crate) struct FailingGenerationExecutor;

impl RuntimeModelExecutionEngine for FailingGenerationExecutor {
    fn execute_generation_step(
        &self,
        _runtime: &mut Runtime,
        _request: &GenerationRequest,
        _generated_tokens: &[TokenId],
        _execution_plan: Option<&mut PreparedExecutionPlan>,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        Err(InferenceApiError::ProviderUnavailable {
            reason: "provider failed during decode".into(),
        })
    }
}

#[derive(Clone)]
pub(crate) struct FailingKernelGenerationExecutor;

impl RuntimeModelExecutionEngine for FailingKernelGenerationExecutor {
    fn execute_generation_step(
        &self,
        _runtime: &mut Runtime,
        _request: &GenerationRequest,
        _generated_tokens: &[TokenId],
        _execution_plan: Option<&mut PreparedExecutionPlan>,
    ) -> Result<RuntimeModelExecutionStep, InferenceApiError> {
        Err(InferenceApiError::KernelUnavailable {
            reason: "kernel failed during decode".into(),
        })
    }
}

pub(crate) fn reference_cpu_host_tensor(
    shape: impl Into<Vec<u64>>,
    data: impl Into<Vec<f32>>,
) -> HostTensor {
    HostTensor::new(shape, data).unwrap()
}

pub(crate) fn reference_cpu_resource(
    id: &str,
    shape: impl Into<Vec<u64>>,
) -> (TensorResourceId, KernelResource) {
    let resource_id = TensorResourceId::new(id);
    let descriptor = TensorResourceDescriptor::new(
        resource_id.clone(),
        TensorDescriptor::materialized(
            ShapeDescriptor::new(shape.into()),
            DTypeDescriptor::portable(ComputeDType::Float32),
        ),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    (
        resource_id,
        KernelResource::new(descriptor, KernelMemoryClass::Host),
    )
}

/// Builds a real, fully consistent `matmul` `KernelDispatchPlan` against
/// Reference CPU -- Provider affinity set, two inputs, one output, all
/// agreeing -- for `kernel_dispatcher_revalidate_*` below to mutate one
/// specific field of at a time. Registered through
/// `register_provider_advertisement` (not the `PreparedKernel` machinery),
/// matching `reference_cpu_kernel_registry_selects_registered_candidate`
/// above, since these tests exercise `KernelDispatcher::revalidate`'s own
/// Provider/Device/ResourceAffinity consistency check
/// (audit-complet-cuda-hot-path-2026-09-08's Correctif A), not Kernel
/// Registry selection itself.
pub(crate) fn matmul_dispatch_plan_for_revalidation_tests() -> (KernelRegistry, KernelDispatchPlan)
{
    let mut registry = KernelRegistry::new();
    for advertisement in ReferenceCpuProvider::new().kernel_advertisements() {
        registry
            .register_provider_advertisement(advertisement)
            .unwrap();
    }
    registry.set_provider_status(ProviderStatusSnapshot::from_health_report(
        ProviderHealthReport::new(
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            HealthState::Available,
        ),
    ));
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME));
    let (_a_id, a_resource) = reference_cpu_resource("revalidate-a", [2, 2]);
    let (_b_id, b_resource) = reference_cpu_resource("revalidate-b", [2, 2]);
    let (_out_id, out_resource) = reference_cpu_resource("revalidate-out", [2, 2]);
    let matmul_operator = OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra);
    let request = KernelSelectionRequest::new("revalidate-matmul", matmul_operator, affinity)
        .with_input(a_resource)
        .with_input(b_resource)
        .with_output(out_resource);
    let selection = registry.select(&request).unwrap();
    let candidate = selection
        .selected
        .expect("a compatible Reference CPU candidate should be selected");
    let advertisement = registry
        .active_advertisement(&candidate.kernel)
        .expect("just-selected candidate's advertisement must still be active")
        .clone();
    let plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new("revalidate-matmul-dispatch"),
        &request,
        &candidate,
        &advertisement,
        KernelInvocationId::new("revalidate-matmul-invocation"),
    )
    .expect("a compatible candidate builds a valid dispatch plan");
    (registry, plan)
}

pub(crate) fn tensor_resource_for_test(id: &str) -> TensorResource {
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let residency = TensorResidency::new(
        TensorResourceId::new(id),
        MemoryPlacement::HostOrdinary,
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    TensorResource::new(TensorResourceId::new(id), descriptor, residency)
}

pub(crate) fn permissive_operator_spec(memory: OperatorMemoryBehavior) -> OperatorSpec {
    OperatorSpec::new(
        OperatorId::new(
            OPERATOR_NAMESPACE,
            "conformance-op",
            1,
            OperatorFamily::Tensor,
        ),
        1,
        1,
    )
    .with_dtype_contract(OperatorDTypeContract::new(TensorRole::Input, []))
    .with_memory(memory)
}

pub(crate) fn contiguous_f32_tensor() -> TensorDescriptor {
    TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    )
}

// ---------------------------------------------------------------------
// Runtime Inference API
// ---------------------------------------------------------------------

pub(crate) fn model_instance_definition() -> ModelInstanceDefinition {
    ModelInstanceDefinition {
        artifact: ModelArtifactId::new(
            ModelArtifactKind::ModelWeights,
            ModelName::new("qwen").unwrap(),
            ModelRevision::new("1").unwrap(),
            ModelDigest::sha256(b"weights"),
        ),
        architecture: ModelArchitectureImplementation {
            architecture: ModelArchitecture::new("qwen", "qwen2"),
            kind: ModelArchitectureImplementationKind::TestFixture,
            required_capabilities: Vec::new(),
        },
        residencies: BTreeSet::from([ModelResidencyId::new(1)]),
        tokenizer: None,
        placement: ModelInstancePlacement::new(ResourceAffinity::new(FallbackClass::Transparent)),
        policy: ModelInstancePolicy::default(),
        adapter_state: ModelInstanceAdapterState::default(),
        associated_sessions: BTreeSet::new(),
        usage: ModelInstanceUsage::default(),
        compute_dtype: None,
        mutation_version: 0,
        tenant: None,
        owner: None,
        resource_bindings: ModelInstanceResourceBindings::default(),
        kernel_selection_policy: None,
        required_weight_names: BTreeSet::new(),
        required_weight_digests: BTreeMap::new(),
        required_weight_shapes: BTreeMap::new(),
        ingested_dequantized: BTreeMap::new(),
    }
}

/// Materializes one real, Runtime-issued-evidence-backed weight for
/// `instance` through `materialize_model_instance_weights` -- the one
/// legitimate way any caller (production or an external embedder) can turn
/// weight bytes into bound, Ready-eligible resources
/// (`bind-model-loading-evidence-to-validated-artifact`). This alone
/// reaches `Ready`: the underlying transaction commits bindings, mints
/// materialization evidence, and marks the instance Ready in one step, the
/// same as the real production path -- a separate follow-up
/// `warm_model_instance` call is not just redundant but would fail (no
/// `Ready -> Ready` lifecycle transition exists). Requires a
/// `ReferenceCpuProvider` already registered on `runtime` and `instance`'s
/// placement pinned to it.
pub(crate) fn reach_ready_with_real_weight(runtime: &mut Runtime, instance: &ModelInstanceId) {
    let weights = BTreeMap::from([("weight".to_string(), HostTensor::new([1], [0.0]).unwrap())]);
    materialize_model_instance_weights(runtime, instance, "test", &weights).unwrap();
}

pub(crate) fn minimal_model_manifest() -> ModelManifest {
    ModelManifest {
        schema_version: MODEL_ARTIFACT_SCHEMA_VERSION,
        id: ModelArtifactId::new(
            ModelArtifactKind::ModelWeights,
            ModelName::new("qwen").unwrap(),
            ModelRevision::new("1").unwrap(),
            ModelDigest::sha256(b"weights"),
        ),
        architecture: ModelArchitecture::new("qwen", "qwen2"),
        parts: BTreeMap::new(),
        storage_dtype: None,
        compute_dtype: None,
        supported_compute_dtypes: BTreeSet::new(),
        tensors: Vec::new(),
        tokenizer: None,
        tokenizer_config: None,
        chat_template: None,
        prompt_template: None,
        generation: None,
        quantization: None,
        shards: Vec::new(),
        runtime_features: BTreeSet::new(),
        memory_features: BTreeSet::new(),
        provider_capabilities: Vec::new(),
        component: None,
        license: None,
        provenance: None,
        signatures: Vec::new(),
        source: None,
        architecture_config: None,
        artifact_format: ArtifactFormat::HuggingFace,
    }
}

pub(crate) fn manifest_with_one_tensor(
    shape: Vec<u64>,
    storage_dtype: ModelDType,
) -> ModelManifest {
    ModelManifest {
        tensors: vec![ModelTensorMetadata {
            name: "the-only-tensor".into(),
            shape,
            storage_dtype,
            layout: None,
            shard: None,
            offset_bytes: None,
            size_bytes: None,
            quantization: None,
            expected_compute_dtype: None,
            digest: None,
        }],
        ..minimal_model_manifest()
    }
}

pub(crate) fn manifest_with_tensors(tensors: Vec<(&str, Vec<u64>)>) -> ModelManifest {
    let tensors = tensors
        .into_iter()
        .map(|(name, shape)| {
            let element_count: u64 = shape.iter().product();
            ModelTensorMetadata {
                name: name.to_string(),
                shape,
                storage_dtype: ModelDType::F32,
                layout: None,
                shard: None,
                offset_bytes: Some(0),
                size_bytes: Some(element_count * 4),
                quantization: None,
                expected_compute_dtype: None,
                digest: None,
            }
        })
        .collect();
    ModelManifest {
        tensors,
        ..minimal_model_manifest()
    }
}

/// Test-only [`ProductionArtifactPayloadSource`]
/// (`implement-production-qwen-model-loading` task group 6): serves each
/// tensor's bytes from an in-memory map by logical name (ignoring
/// `offset`/`length`, which a real ingestor would use to locate bytes
/// within its own authorized source), and records every `read_payload`
/// call's identity in order -- so a test can assert both *what* was read
/// and *when*, proving no tensor is read more than once and no tensor is
/// read out of the order [`stream_materialize_model_instance_weights`]
/// was given.
pub(crate) struct RecordingPayloadSource {
    pub(crate) bytes_by_name: BTreeMap<String, Vec<u8>>,
    pub(crate) calls: std::sync::Mutex<Vec<String>>,
    pub(crate) fail_for: Option<String>,
}

impl RecordingPayloadSource {
    pub(crate) fn new(bytes_by_name: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            bytes_by_name,
            calls: std::sync::Mutex::new(Vec::new()),
            fail_for: None,
        }
    }

    pub(crate) fn failing_for(mut self, name: &str) -> Self {
        self.fail_for = Some(name.to_string());
        self
    }

    pub(crate) fn call_log(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

impl ProductionArtifactPayloadSource for RecordingPayloadSource {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        self.calls.lock().unwrap().push(range.identity.clone());
        if self.fail_for.as_deref() == Some(range.identity.as_str()) {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        }
        self.bytes_by_name
            .get(&range.identity)
            .cloned()
            .ok_or_else(|| ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            })
    }
}

pub(crate) fn active_allocation_bytes(runtime: &Runtime) -> u64 {
    runtime
        .memory()
        .allocations()
        .filter(|allocation| !allocation_released(allocation))
        .map(|allocation| allocation.request.size_bytes)
        .sum()
}

pub(crate) fn f32_tensor_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Shared setup for the `stream_materialize_model_instance_weights` tests
/// below: a three-tensor manifest, a loaded (not yet materialized) Model
/// Instance, and the `ReferenceCpuExecutor` handle backing the Provider
/// that instance is bound to (obtained before the `ReferenceCpuProvider`
/// itself is moved into the Runtime, since it shares state with whatever
/// gets registered).
pub(crate) fn streaming_materialization_fixture() -> (
    Runtime,
    ModelInstanceId,
    ModelManifest,
    Arc<ReferenceCpuExecutor>,
) {
    streaming_materialization_fixture_for(manifest_with_tensors(vec![
        ("weight.a", vec![2, 2]),
        ("weight.b", vec![2, 2]),
        ("weight.c", vec![2, 2]),
    ]))
}

/// [`streaming_materialization_fixture`] for an arbitrary manifest.
pub(crate) fn streaming_materialization_fixture_for(
    manifest: ModelManifest,
) -> (
    Runtime,
    ModelInstanceId,
    ModelManifest,
    Arc<ReferenceCpuExecutor>,
) {
    let provider = ReferenceCpuProvider::new();
    let executor = provider.executor();
    let (runtime, instance) = instance_to_materialize_on(&manifest, Arc::new(provider));
    (runtime, instance, manifest, executor)
}

/// An instance of `manifest` with no weight yet, on a Runtime whose only
/// Provider is `provider`, loaded with dequantized weights allowed.
pub(crate) fn instance_to_materialize_on(
    manifest: &ModelManifest,
    provider: Arc<dyn Provider>,
) -> (Runtime, ModelInstanceId) {
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    });
    let mut runtime = Runtime::builder()
        .register_provider(provider)
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    let mut core =
        ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    // Its manifests may hold weights a loader dequantized.
    core.quantization_policy = ModelQuantizationPolicy::DequantizeAtLoad;
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(core),
        manifest,
    )
    .unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            ModelArchitectureImplementation {
                architecture: manifest.architecture.clone(),
                kind: ModelArchitectureImplementationKind::TestFixture,
                required_capabilities: Vec::new(),
            },
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();
    (runtime, instance)
}

pub(crate) fn streaming_fixture_payload_bytes() -> BTreeMap<String, Vec<u8>> {
    BTreeMap::from([
        (
            "weight.a".to_string(),
            f32_tensor_bytes(&[1.0, 2.0, 3.0, 4.0]),
        ),
        (
            "weight.b".to_string(),
            f32_tensor_bytes(&[5.0, 6.0, 7.0, 8.0]),
        ),
        (
            "weight.c".to_string(),
            f32_tensor_bytes(&[9.0, 10.0, 11.0, 12.0]),
        ),
    ])
}

/// A [`RecordingPayloadSource`] that can also map tensors, from the same
/// bytes: `mapped` names the tensors it maps (others return `Ok(None)`), and
/// `mapped_calls` records each mapping request.
pub(crate) struct MappingPayloadSource {
    inner: RecordingPayloadSource,
    mapped: std::collections::BTreeSet<String>,
    mapped_calls: std::sync::Mutex<Vec<String>>,
    fail_mapping: bool,
}

/// A source of `payloads` that maps the tensors in `mapped`.
pub(crate) fn memory_mapping_source(
    payloads: BTreeMap<String, Vec<u8>>,
    mapped: &[&str],
) -> MappingPayloadSource {
    MappingPayloadSource {
        inner: RecordingPayloadSource::new(payloads),
        mapped: mapped.iter().map(|name| name.to_string()).collect(),
        mapped_calls: std::sync::Mutex::new(Vec::new()),
        fail_mapping: false,
    }
}

#[derive(Debug)]
struct MemoryMapping(Vec<u8>);

impl MappedPayload for MemoryMapping {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        let start = offset as usize;
        out.copy_from_slice(self.0.get(start..start + out.len()).ok_or_else(|| {
            ProductionIngestionError::PayloadOutOfBounds {
                identity: "memory".into(),
            }
        })?);
        Ok(())
    }

    fn prefetch(&self, _spans: &[(u64, u64)]) {}
}

impl ProductionArtifactPayloadSource for MappingPayloadSource {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        self.inner.read_payload(range)
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        self.mapped_calls
            .lock()
            .unwrap()
            .push(range.identity.clone());
        if self.fail_mapping {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        }
        if !self.mapped.contains(&range.identity) {
            return Ok(None);
        }
        let bytes = self.inner.bytes_by_name[&range.identity].clone();
        Ok(Some(Arc::new(MemoryMapping(bytes))))
    }
}

fn mapping_source(mapped: &[&str], fail_mapping: bool) -> MappingPayloadSource {
    MappingPayloadSource {
        inner: RecordingPayloadSource::new(streaming_fixture_payload_bytes()),
        mapped: mapped.iter().map(|name| name.to_string()).collect(),
        mapped_calls: std::sync::Mutex::new(Vec::new()),
        fail_mapping,
    }
}

// The following helpers and tests were relocated from
// `magnetar-runtime/tests/contract_tests/model_instance.rs` by
// `seal-model-loading-and-instance-creation-primitives`:
// `ModelLoadingCoordinator::load`, `ModelInstanceDefinition::
// from_loaded_context`, and `ModelInstanceManager::create`/
// `create_checked` all became `pub(crate)`, so they are no longer
// reachable from that external test crate. Each test below genuinely
// exercises one of those primitives' own contract (definition
// cloning/reset-on-create, checked-creation validation, or pre-create
// field injection `Runtime::create_model_instance` has no way to
// express) rather than merely using it as a shortcut to reach some
// other state -- see this Change's design.md ("D2: Relocate tests by
// what they actually test, not wholesale") for the full reasoning.

pub(crate) fn sealed_creation_manifest() -> ModelManifest {
    ModelManifest::from_yaml_str(&format!(
        r#"
schema: magnetar-model-artifact
schema_version: 1
kind: model-bundle
digest: {}
model:
  name: instance-model
  revision: r1
architecture:
  family: qwen
  identifier: qwen2
storage_dtype: bf16
compute_dtype: bf16
supported_compute_dtypes: [bf16]
artifacts:
  weights:
    kind: model-weights
    digest: {}
    size_bytes: 128
  config:
    kind: model-config
    digest: {}
    size_bytes: 16
tensors:
  - name: transformer.wte.weight
    shape: [4, 8]
    storage_dtype: f32
"#,
        "sha256:0000000000000000000000000000000000000000000000000000000000000001",
        "sha256:0000000000000000000000000000000000000000000000000000000000000001",
        "sha256:0000000000000000000000000000000000000000000000000000000000000001",
    ))
    .unwrap()
}

pub(crate) fn sealed_creation_implementation() -> ModelArchitectureImplementation {
    ModelArchitectureImplementation {
        architecture: ModelArchitecture::new("qwen", "qwen2"),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    }
}

pub(crate) fn sealed_creation_definition() -> ModelInstanceDefinition {
    let manifest = sealed_creation_manifest();
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(sealed_creation_implementation());
    let mut memory = MemoryManager::default();
    let mut request =
        ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    request.quantization_policy = ModelQuantizationPolicy::RejectUnsupported;
    let loaded = coordinator
        .load(
            request,
            &manifest,
            &ModelTrustStore::default()
                .trust_digest(manifest.id.digest.value.clone())
                .evaluate(&manifest),
            &mut memory,
        )
        .unwrap();

    ModelInstanceDefinition::from_loaded_context(
        &loaded,
        sealed_creation_implementation(),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
}

pub(crate) fn sealed_creation_bind_fake_weight(runtime: &mut Runtime, id: &ModelInstanceId) {
    if runtime
        .providers()
        .provider(REFERENCE_CPU_PROVIDER_NAME)
        .is_none()
    {
        runtime
            .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
            .unwrap();
    }
    let weights = BTreeMap::from([(
        "transformer.wte.weight".to_string(),
        HostTensor::new([4, 8], vec![0.0; 32]).unwrap(),
    )]);
    materialize_model_instance_weights(runtime, id, "test", &weights).unwrap();
}

pub(crate) fn sealed_creation_reach_ready(runtime: &mut Runtime, id: &ModelInstanceId) {
    sealed_creation_bind_fake_weight(runtime, id);
}

// The following helpers and tests were relocated from
// `magnetar-runtime/tests/contract_tests/model_loading.rs` for the same
// reason as the `sealed_creation_*` block above: they call
// `ModelLoadingCoordinator::load` directly to inspect
// `ModelLoadingCoordinator`'s/`LoadedModelContext`'s own contract
// (untrusted-artifact rejection before allocation, memory-budget/
// quantization/allocation failure mapping, exact resolved plan shape) --
// concerns `inference_api::load_model`'s `Runtime`-sealed wrapper does not
// re-expose 1:1.

pub(crate) fn session_creation_request() -> SessionCreationRequest {
    let metadata = generation_tokenizer_metadata();
    SessionCreationRequest {
        model: GenerationModelReference::LoadedModelContext("model-context".into()),
        tokenizer: GenerationTokenizerReference {
            tokenizer_id: metadata.id.clone(),
            metadata,
        },
        generation_defaults: GenerationParameters::default(),
        policy: SessionPolicy::default(),
        memory: SessionMemoryBudget::default(),
        allowed_capabilities: BTreeSet::new(),
        correlation_id: Some(CorrelationId::new("corr-1")),
        created_at_millis: 0,
    }
}

// ---------------------------------------------------------------------
// cli_boundary
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_artifact
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_artifact_manifest
// ---------------------------------------------------------------------

pub(crate) fn temp_kernel_bundle_dir(label: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "magnetar-kernel-bundle-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(directory.join("blobs").join("sha256")).unwrap();
    directory
}

pub(crate) fn write_kernel_bundle(directory: &std::path::Path, blob_bytes: &[u8]) -> String {
    let digest = KernelBlobDigest::of_bytes(blob_bytes);
    fs::write(
        directory.join("blobs").join("sha256").join(&digest.value),
        blob_bytes,
    )
    .unwrap();
    let manifest = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "nvidia:cubin",
      "digest": "sha256:{}",
      "size": {},
      "storage_mode": "embedded",
      "required": true,
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ]
    }}
  ]
}}"#,
        digest.value,
        blob_bytes.len()
    );
    fs::write(directory.join(KERNEL_MANIFEST_FILE_NAME), manifest).unwrap();
    digest.value
}

// ---------------------------------------------------------------------
// kernel_artifact_ingestion
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_compilation
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_qualification
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_benchmark
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_autotuning
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_cache
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_registry generated-kernel lifecycle
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// kernel_selection_policy
// ---------------------------------------------------------------------

pub(crate) fn selection_policy_kernel_id(name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new("selection-policy-provider"),
        name,
        crate::CapabilityVersion::new(1, 0, 0),
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        KernelOperatorVersionRange::exact(1),
        crate::KernelImplementationFamily::CpuScalar,
    )
}

pub(crate) fn selection_policy_identity(name: &str) -> CandidateIdentity {
    CandidateIdentity {
        kernel: selection_policy_kernel_id(name),
        provider: ProviderBinding::new("selection-policy-provider"),
        artifact_digest: None,
    }
}

// ---------------------------------------------------------------------
// `host_tensors_from_artifact_bytes` (materialize-weights-from-real-model-
// artifact task group 1): the generic bytes-to-HostTensor bridge a format
// parser's own tensor inventory (`ModelTensorMetadata`) feeds into, without
// `magnetar-runtime` ever depending on a concrete format-parser crate.
// ---------------------------------------------------------------------

pub(crate) fn artifact_bytes_test_tensor(
    name: &str,
    shape: Vec<u64>,
    data: &[f32],
) -> (ModelTensorMetadata, Vec<u8>) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let metadata = ModelTensorMetadata {
        name: name.to_string(),
        shape,
        storage_dtype: ModelDType::F32,
        layout: None,
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(bytes.len() as u64),
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    };
    (metadata, bytes)
}

pub(crate) fn f16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn f16_tensor_metadata(
    name: &str,
    shape: Vec<u64>,
    byte_len: usize,
) -> ModelTensorMetadata {
    ModelTensorMetadata {
        name: name.to_string(),
        shape,
        storage_dtype: ModelDType::F16,
        layout: None,
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(byte_len as u64),
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    }
}

pub(crate) fn quantized_tensor_metadata(
    name: &str,
    dtype: ModelDType,
    element_count: u64,
    byte_len: usize,
) -> ModelTensorMetadata {
    ModelTensorMetadata {
        name: name.to_string(),
        shape: vec![element_count],
        storage_dtype: dtype,
        layout: None,
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(byte_len as u64),
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    }
}

// ---------------------------------------------------------------------
// provider_roadmap
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// model_format_roadmap
// ---------------------------------------------------------------------

pub(crate) fn tensor(name: &str, shape: Vec<u64>) -> ModelTensorMetadata {
    ModelTensorMetadata {
        name: name.into(),
        shape,
        storage_dtype: ModelDType::F32,
        layout: None,
        shard: None,
        offset_bytes: None,
        size_bytes: None,
        quantization: None,
        expected_compute_dtype: None,
        digest: None,
    }
}

/// A runtime whose MemoryManager holds at most `max_runtime_bytes`, with the
/// creation fixture's trust registered.
fn creation_runtime(max_runtime_bytes: Option<u64>, manifest: &ModelManifest) -> Runtime {
    Runtime::builder()
        .config(RuntimeConfig {
            memory: MemoryManagerConfig {
                max_runtime_bytes,
                ..MemoryManagerConfig::default()
            },
            ..RuntimeConfig::default()
        })
        .register_provider(std::sync::Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap()
}

fn load_creation_model(runtime: &mut Runtime, manifest: &ModelManifest) -> LoadedModelContext {
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(sealed_creation_implementation());
    let core = ModelLoadingRequest::new(ModelLoadingRequestId::new("load-1"), manifest.id.clone());
    load_model(
        &mut coordinator,
        runtime,
        ModelLoadingApiRequest::new(core),
        manifest,
    )
    .unwrap()
}

/// A cache of `tokens` committed tokens bound to `instance`, created through
/// the tenant entry point when `tenant` is given and the plain one otherwise.
fn create_quota_charged_cache(
    runtime: &mut Runtime,
    tenant: Option<&crate::kv_cache::KvTenantId>,
    instance: &ModelInstanceId,
    tokens: u32,
) -> Result<crate::kv_cache::KvCacheId, crate::kv_cache::KvCacheError> {
    use crate::kv_cache::{
        KvCache, KvCacheCompatibility, KvCacheId, KvCacheLayoutMetadata, KvCacheScope,
    };
    let mut layout = KvCacheLayoutMetadata::contiguous(1, 1, 2, 64, ComputeDType::Float32);
    layout.current_token_length = tokens;
    let cache = KvCache::new(
        KvCacheId::new("quota-created-cache").unwrap(),
        KvCacheScope::Session,
        KvCacheCompatibility::new(
            GenerationModelReference::ModelInstance(instance.clone()),
            TokenizerId::new("tokenizer").unwrap(),
        ),
        layout,
    );
    match tenant {
        Some(tenant) => runtime.create_kv_cache_for_tenant(tenant, cache),
        None => runtime.create_kv_cache(cache),
    }
}
