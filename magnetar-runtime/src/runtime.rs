use crate::affinity::{
    AffinityConstraints, AffinityError, AffinityGroupId, AffinityResolution, CapabilityBinding,
    DeviceAvailability, DeviceBinding, ExecutionContextId, ExecutionPhase, FallbackClass,
    HealthState, ProviderBinding, ProviderHealth, ProviderStatusReason, ResourceAffinity,
};
use crate::batching::{
    BatchAdmission, BatchExecutionStep, BatchId, BatchMemoryEstimate, BatchSlotId, BatchingError,
    BatchingPolicy, ContinuousBatchingManager,
};
use crate::capability::{Capability, CapabilityId};
use crate::component::WitInterface;
use crate::compute::{
    COMPUTE_CAPABILITY_ID, COMPUTE_CAPABILITY_VERSION, ComputeDataMovementDescriptor,
    ComputeDataMovementKind, ComputeGraph, ComputeGraphValidationReport, ComputeInputValue,
    ComputeLayout, ComputeOperationDescriptor, ComputeOperationFamily, ComputeOperationRequest,
    ComputePlacementIntent, ComputeSubmission, ComputeValidationError, ComputeValueRef,
    DataMovementSupport, HostStagingPolicy, OperationFamilySupport, OperationSchemaSupport,
    TensorDescriptor, TensorDescriptorLimits, TensorResourceDescriptor, TensorResourceId,
    compute_capability,
};
use crate::compute::{
    effective_compute_advertisement, ensure_non_empty_id, insert_unique,
    resolve_compute_value_descriptor, validate_compute_operation_schema,
};
use crate::device::{Device, DeviceId};
use crate::generation::{GenerationModelReference, GenerationRequest};
use crate::inference_api::{RuntimeModelExecutionEngine, SharedRuntimeModelExecutionEngine};
use crate::kernel_registry::KernelRegistry;
use crate::kv_cache::{
    KvCache, KvCacheCompatibility, KvCacheError, KvCacheId, KvCacheLifecycleState, KvCacheManager,
    KvCacheObservation, KvCachePageMetadata, KvCacheRetentionPolicy, KvTenantId,
};
use crate::kv_page_pool::{KvForkScope, KvPoolStats};
use crate::memory::{
    MemoryAdmissionDecision, MemoryAdmissionRequest, MemoryAllocationClass, MemoryAllocationId,
    MemoryAllocationOwner, MemoryAllocationRequest, MemoryManager, MemoryManagerConfig,
    MemoryPlacement,
};
use crate::model::ModelTrustStore;
use crate::model_instance::{
    ModelInstance, ModelInstanceDefinition, ModelInstanceError, ModelInstanceId,
    ModelInstanceManager, ModelInstanceStatus, ModelInstanceUnloadPolicy,
    ModelInstanceUnloadReport,
};
use crate::model_instance_quota::ModelCharge;
use crate::model_loading::{LoadedModelContext, ModelArchitectureImplementation};
use crate::observability::{CorrelationId, RuntimeDiagnostic, RuntimeDiagnosticCode, TraceId};
use crate::phase_attribution::PhaseLedger;
use crate::planning::{
    BufferLifetime, ComputeExecutionPhase, ComputeExecutionPlan, ComputePlanningError,
    ExecutionConstraint, ExecutionDiagnostic, ExecutionInput, ExecutionOutput, ExecutionStep,
    ExecutionStepKind, MemoryPlan, MemoryPlanningDecision, MemoryPlanningDiagnostic,
    MemoryPlanningError, MemoryPressureReport, MemoryRegionKind, MemoryRequirement, TensorLifetime,
};
use crate::planning::{
    classify_execution_plan, execution_phase_from_step_kind, execution_plan_id,
    execution_step_kind_from_memory_decision, graph_output_uses, last_use_for_input,
    last_use_for_node_output, memory_bytes, memory_error_from_compute_validation,
    planning_error_from_affinity, planning_error_from_validation, provider_memory_limit,
};
use crate::prefix_cache::{
    PrefixCacheEntry, PrefixCacheEntryId, PrefixCacheError, PrefixCacheLookupRequest,
    PrefixCacheLookupResult, PrefixCacheManager, PrefixCachePolicy,
};
use crate::provider::{
    Provider, ProviderError, ProviderExecutionApi, ProviderLoader, ProviderMetadata,
};
use crate::resolution::BuiltInResolutionPolicy;
use crate::scheduler::{
    ProviderCancellationOutcome, ProviderExecutionError, ProviderExecutionErrorCode,
    ProviderExecutionHandle, ProviderExecutionPhase, ProviderExecutionRequest,
    ProviderExecutionResult, ProviderExecutionStatus, ScheduledOperation, ScheduledOperationId,
    Scheduler, SchedulerError, SchedulingPolicy,
};
use crate::session::{
    InferenceSession, InferenceSessionId, SessionAccessPolicy, SessionCreationRequest,
    SessionError, SessionLifecycleState, SessionObservation, SessionObservationKind,
    SessionOperationAdmission, SessionStatus, runtime_session_affinity,
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};

mod batching;
mod builder;
pub use builder::RuntimeConfigError;
mod compute_graph;
mod compute_validation;
mod execution_planning;
mod generation_routing;
mod ids;
mod kv;
mod memory_planning;
mod model_instances;
mod prefix;
mod provider_execution;
mod providers;
mod scheduling;
mod sessions;
pub(crate) use ids::{
    next_affinity_group_id, next_execution_context_id, next_inference_session_id,
    next_scheduled_operation_id,
};

/// Default bound on retained session observations.
///
/// Matches `ObservabilityPolicy::internal_buffer_capacity`, so the two
/// observation buffers in the Runtime hold the same amount of history by
/// default.
pub const DEFAULT_SESSION_OBSERVATION_CAPACITY: usize = 1024;

/// Upper bound on how much of the configured capacity is preallocated, so a
/// very large configured bound does not turn into a very large allocation at
/// startup.
const SESSION_OBSERVATION_PREALLOCATION_LIMIT: usize = 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeConfig {
    pub resolution_policy: BuiltInResolutionPolicy,
    pub memory: MemoryManagerConfig,
    /// Typed tuning policy: per-Provider pinned host memory budgets and the
    /// early prefill refusal (`govern-provider-tuning-and-host-memory`).
    /// The default changes no value.
    pub tuning: crate::tuning_policy::TuningPolicy,
    /// Kernel execution permissions (`define-kernel-artifact-sources`, task
    /// 2.2, owner decision F9): the (Provider, artifact format, publisher)
    /// triples the deployment grants, loaded into the deny-by-default
    /// `KernelExecutionPolicy` by
    /// [`crate::kernel_execution_config::load_kernel_execution_policy`].
    /// Empty by default: the loaded policy permits nothing, so no behavior
    /// changes.
    pub kernel_execution: crate::kernel_execution_config::KernelExecutionConfig,
    /// Locator prefixes a local or OCI Kernel Artifact Source may be read
    /// from, matched on whole path segments. Empty by default: none is read.
    pub kernel_sources: BTreeSet<String>,
    /// What qualification evidence must show before an external kernel is
    /// prepared. `None` by default: no kernel is qualified.
    pub kernel_qualification: Option<crate::kernel_qualification::KernelQualificationRequirement>,
    /// The external kernel, by bundle identity, that serves an operator where
    /// it is compatible, until [`crate::Runtime::swap_kernel_pin`] changes it.
    /// A prepared kernel without a pin is never selected.
    pub kernel_pins: BTreeMap<
        crate::operator::OperatorId,
        magnetar_kernel::kernel_artifact_source::KernelBundleIdentity,
    >,
    /// What a step session does when a kernel of the pins it holds is
    /// revoked. By default it completes, without that kernel.
    pub kernel_revocation_in_flight: crate::kernel_registry::RevocationInFlightPolicy,
    /// Maximum session observations retained before the oldest are evicted.
    ///
    /// Zero retains nothing. Every eviction is counted by
    /// [`Runtime::dropped_session_observations`], so loss is observable rather
    /// than silent.
    pub session_observation_capacity: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            resolution_policy: BuiltInResolutionPolicy::default(),
            memory: MemoryManagerConfig::default(),
            tuning: crate::tuning_policy::TuningPolicy::default(),
            kernel_execution: crate::kernel_execution_config::KernelExecutionConfig::default(),
            kernel_sources: BTreeSet::new(),
            kernel_qualification: None,
            kernel_pins: BTreeMap::new(),
            kernel_revocation_in_flight: Default::default(),
            session_observation_capacity: DEFAULT_SESSION_OBSERVATION_CAPACITY,
        }
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionContext {
    id: ExecutionContextId,
    config: RuntimeConfig,
}
impl Default for ExecutionContext {
    fn default() -> Self {
        Self {
            id: next_execution_context_id(),
            config: RuntimeConfig::default(),
        }
    }
}
impl ExecutionContext {
    pub const fn id(&self) -> ExecutionContextId {
        self.id
    }
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }
}
#[derive(Default)]
pub struct RuntimeBuilder {
    config: RuntimeConfig,
    providers: Vec<Arc<dyn Provider>>,
    model_execution_engine: Option<SharedRuntimeModelExecutionEngine>,
    trust: ModelTrustStore,
}
pub struct Runtime {
    context: ExecutionContext,
    memory: MemoryManager,
    /// Opt-in weight residency bound to `memory`; `None` unless enabled.
    weight_residency: Option<memory_planning::WeightResidencyBinding>,
    batching: ContinuousBatchingManager,
    model_instances: ModelInstanceManager,
    kv_caches: KvCacheManager,
    prefix_caches: PrefixCacheManager,
    kernel_registry: KernelRegistry,
    /// What external kernels were delivered to the registry.
    pub(crate) kernel_delivery: crate::kernel_delivery::KernelDeliveryState,
    providers: ProviderLoader,
    model_execution_engine: Option<SharedRuntimeModelExecutionEngine>,
    sessions: BTreeMap<InferenceSessionId, InferenceSession>,
    session_observations: VecDeque<SessionObservation>,
    dropped_session_observations: u64,
    startup_diagnostics: Vec<RuntimeDiagnostic>,
    initialized: bool,
    /// Sealed at build time by [`RuntimeBuilder::trust_store`]; no public
    /// accessor returns an owned or mutable copy, so nothing downstream of
    /// construction can substitute a different trust policy for a load.
    trust: ModelTrustStore,
    /// Per-step phase attribution (A06); disabled unless a caller enables it.
    phases: PhaseLedger,
    /// Portable inference state transfer (D10/G07). `None` unless a caller
    /// enables it with `enable_inference_state_transfer`.
    inference_states: Option<crate::inference_state::InferenceStateStore>,
}
impl Runtime {
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::new()
    }

    /// Builds a Runtime from `config`.
    ///
    /// # Panics
    ///
    /// When `config` is refused by [`RuntimeBuilder::build`], such as a
    /// targeted disable of an unknown optimization. Use the builder to get the
    /// refusal as a value.
    pub fn initialize(config: RuntimeConfig) -> Self {
        Self::builder()
            .config(config)
            .build()
            .expect("runtime configuration refused")
    }

    /// Diagnostics recorded while the Runtime was built.
    ///
    /// Currently this is where Providers rejected during registration are
    /// reported. An empty slice means every registered Provider came up.
    pub fn startup_diagnostics(&self) -> &[RuntimeDiagnostic] {
        &self.startup_diagnostics
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn context(&self) -> &ExecutionContext {
        &self.context
    }

    pub fn memory(&self) -> &MemoryManager {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut MemoryManager {
        &mut self.memory
    }

    pub fn phase_ledger(&self) -> &PhaseLedger {
        &self.phases
    }

    pub fn phase_ledger_mut(&mut self) -> &mut PhaseLedger {
        &mut self.phases
    }

    pub fn batching(&self) -> &ContinuousBatchingManager {
        &self.batching
    }

    pub fn batching_mut(&mut self) -> &mut ContinuousBatchingManager {
        &mut self.batching
    }

    pub fn model_instances(&self) -> &ModelInstanceManager {
        &self.model_instances
    }

    pub fn model_instances_mut(&mut self) -> &mut ModelInstanceManager {
        &mut self.model_instances
    }

    /// The KV cache manager. Crate-private: handing it out would expose every
    /// tenant's caches and the page pool to any caller. Outside the crate, KV
    /// caches are reached through the Runtime methods below.
    pub(crate) fn kv_caches(&self) -> &KvCacheManager {
        &self.kv_caches
    }

    pub(crate) fn kv_caches_mut(&mut self) -> &mut KvCacheManager {
        &mut self.kv_caches
    }

    pub fn prefix_caches(&self) -> &PrefixCacheManager {
        &self.prefix_caches
    }

    pub fn prefix_caches_mut(&mut self) -> &mut PrefixCacheManager {
        &mut self.prefix_caches
    }

    pub fn kernel_registry(&self) -> &KernelRegistry {
        &self.kernel_registry
    }

    /// The Kernel Registry together with the Memory Manager and the phase
    /// ledger, borrowed at once: a Kernel dispatch reads its advertisement
    /// from the registry while it admits memory and records phases, without
    /// copying the advertisement out first.
    pub fn kernel_registry_memory_and_phases_mut(
        &mut self,
    ) -> (&KernelRegistry, &mut MemoryManager, &mut PhaseLedger) {
        (&self.kernel_registry, &mut self.memory, &mut self.phases)
    }

    /// Refreshes the Memory Manager's count of the pinned host bytes the
    /// Providers report (`govern-provider-tuning-and-host-memory`, task 3.x).
    /// The admission points that read the ledger call it first, so the
    /// pinned-limit check sees each Provider's current ledger. The figure
    /// replaces the previous one; it is never added to a second count.
    pub(crate) fn refresh_reported_pinned_bytes(&mut self) {
        let providers = &self.providers;
        let reported = providers
            .provider_names()
            .filter_map(|name| providers.provider(name))
            .filter_map(|provider| provider.execution_api())
            .map(|execution| execution.reported_pinned_host_bytes());
        crate::tuning_policy::mirror_reported_pinned_bytes_total(&mut self.memory, reported);
    }

    pub fn kernel_registry_mut(&mut self) -> &mut KernelRegistry {
        &mut self.kernel_registry
    }

    /// For a test of a Runtime that a loader built.
    #[cfg(test)]
    pub(crate) fn set_config_for_test(&mut self, config: RuntimeConfig) {
        self.context.config = config;
    }

    /// The configuration this Runtime was built with.
    pub fn runtime_config(&self) -> &RuntimeConfig {
        self.context.config()
    }

    pub fn providers(&self) -> &ProviderLoader {
        &self.providers
    }

    /// Replaces the engine of a built Runtime, for tests of a path no
    /// production load configures.
    #[cfg(test)]
    pub(crate) fn replace_model_execution_engine(
        &mut self,
        engine: std::sync::Arc<dyn RuntimeModelExecutionEngine>,
    ) {
        self.model_execution_engine = Some(SharedRuntimeModelExecutionEngine::new(engine));
    }

    pub(crate) fn model_execution_engine(&self) -> Option<&SharedRuntimeModelExecutionEngine> {
        self.model_execution_engine.as_ref()
    }

    /// The Model Artifact trust policy this Runtime was built with. Crate
    /// internal: `load_model`/`load_model_observed` use this to evaluate
    /// trust themselves rather than accepting a caller-supplied decision.
    pub(crate) fn trust_store(&self) -> &ModelTrustStore {
        &self.trust
    }

    pub fn sessions(&self) -> impl Iterator<Item = &InferenceSession> {
        self.sessions.values()
    }

    /// Session observations retained so far, oldest first.
    ///
    /// This is a bounded ring: once
    /// [`RuntimeConfig::session_observation_capacity`] is reached, each new
    /// observation evicts the oldest. Use
    /// [`Self::dropped_session_observations`] to tell a full history from a
    /// truncated one.
    pub fn session_observations(&self) -> &VecDeque<SessionObservation> {
        &self.session_observations
    }

    /// Number of session observations evicted or refused because the retention
    /// bound was reached.
    pub fn dropped_session_observations(&self) -> u64 {
        self.dropped_session_observations
    }

    pub fn shutdown(&mut self) {
        let _ = self.providers.shutdown();
        let providers = self
            .kernel_registry
            .entries()
            .map(|entry| entry.advertisement.id.provider.clone())
            .collect::<Vec<_>>();
        for provider in providers {
            self.kernel_registry
                .invalidate_provider(&provider, "runtime shutdown");
        }
        for session in self.sessions.values_mut() {
            let _ = session.drain();
        }
        // Drained sessions and their observation history are dead weight once
        // the Runtime is down; keeping them would retain every session ever
        // created for as long as the Runtime value itself lives.
        self.sessions.clear();
        self.session_observations.clear();
        self.initialized = false;
    }
}

#[cfg(test)]
mod tests;
