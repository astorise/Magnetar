//! `RuntimeBuilder`: assembles a Runtime from config, providers, trust and engine.

use super::*;
use crate::tuning_policy::{DisabledOptimizationError, validate_disabled_optimizations};
use std::fmt;

/// A Runtime configuration refused when the Runtime is built.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RuntimeConfigError {
    /// A targeted disable names no known optimization or declares no reason.
    DisabledOptimization(DisabledOptimizationError),
}

impl fmt::Display for RuntimeConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DisabledOptimization(error) => write!(f, "{error}"),
        }
    }
}

impl RuntimeBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn config(mut self, x: RuntimeConfig) -> Self {
        self.config = x;
        self
    }
    pub fn register_provider(mut self, x: Arc<dyn Provider>) -> Self {
        self.providers.push(x);
        self
    }
    /// The Model Artifact trust policy this Runtime evaluates every
    /// `load_model` call against. Set once, here, before the Runtime a
    /// caller receives exists -- there is no way to replace it afterward
    /// (`seal-runtime-model-trust-and-provenance-authority`'s "Runtime-Sealed
    /// Trust Configuration" requirement). Unset defaults to
    /// [`ModelTrustStore::default`], which trusts nothing.
    pub fn trust_store(mut self, x: ModelTrustStore) -> Self {
        self.trust = x;
        self
    }
    pub(crate) fn model_execution_engine(
        mut self,
        x: Arc<dyn RuntimeModelExecutionEngine>,
    ) -> Self {
        self.model_execution_engine = Some(SharedRuntimeModelExecutionEngine::new(x));
        self
    }
    /// Builds the Runtime.
    ///
    /// The configuration is validated first, in every build: a targeted
    /// disable of an unknown optimization (including a retired name such as
    /// `optimized_attention`) or with a blank reason refuses the build with a
    /// [`RuntimeConfigError`], before any Provider is registered.
    ///
    /// A Provider that fails to register does not abort startup, but the
    /// failure is not lost either: it is recorded as a
    /// [`RuntimeDiagnosticCode::ProviderRejected`] diagnostic readable through
    /// [`Runtime::startup_diagnostics`]. Without that, a Runtime could come up
    /// silently missing a Provider the caller explicitly registered, and the
    /// first symptom would be an unrelated `NoCompatibleProvider` at
    /// resolution time.
    pub fn build(self) -> Result<Runtime, RuntimeConfigError> {
        validate_disabled_optimizations(&self.config.tuning.disabled_optimizations)
            .map_err(RuntimeConfigError::DisabledOptimization)?;
        Ok(self.build_runtime())
    }

    /// The build itself, which cannot currently fail.
    ///
    /// [`Self::build`] keeps a `Result` so a future failure path does not
    /// break the signature, while [`Runtime::initialize`] goes through here so
    /// it never has to unwrap a `Result` that has no error case.
    pub(super) fn build_runtime(self) -> Runtime {
        let mut providers = ProviderLoader::new();
        let mut kernel_registry = KernelRegistry::new();
        let mut startup_diagnostics = Vec::new();
        for provider in self.providers {
            let advertisements = provider.kernel_advertisements();
            let provider_name = provider.metadata().name;
            let provider_binding = ProviderBinding::new(provider_name.clone());
            if let Err(error) = providers.register_provider(provider) {
                startup_diagnostics.push(
                    RuntimeDiagnostic::new(
                        RuntimeDiagnosticCode::ProviderRejected,
                        format!("provider '{provider_name}' was not registered: {error}"),
                    )
                    .with_provider(provider_binding),
                );
                // The Provider is absent from the loader, so registering its
                // kernels would leave the registry holding candidates that can
                // never resolve to anything.
                continue;
            }
            for advertisement in advertisements {
                if let Err(error) = kernel_registry.register_provider_advertisement(advertisement) {
                    kernel_registry.invalidate_provider(&provider_binding, error.code());
                }
            }
        }
        Runtime {
            context: ExecutionContext {
                id: next_execution_context_id(),
                config: self.config.clone(),
            },
            memory: MemoryManager::new(self.config.memory),
            weight_residency: None,
            batching: ContinuousBatchingManager::new(),
            model_instances: ModelInstanceManager::new(),
            kv_caches: KvCacheManager::new(),
            prefix_caches: PrefixCacheManager::new(),
            kernel_registry,
            kernel_delivery: crate::kernel_delivery::KernelDeliveryState::new(
                &self.config.kernel_pins,
            ),
            providers,
            model_execution_engine: self.model_execution_engine,
            sessions: BTreeMap::new(),
            session_observations: VecDeque::with_capacity(
                self.config
                    .session_observation_capacity
                    .min(SESSION_OBSERVATION_PREALLOCATION_LIMIT),
            ),
            dropped_session_observations: 0,
            startup_diagnostics,
            initialized: true,
            trust: self.trust,
            phases: PhaseLedger::default(),
            inference_states: None,
        }
    }
}
