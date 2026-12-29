//! A model stays on the Provider it is bound to when another Provider that
//! ranks first for the same operators is registered in the same Runtime.

use super::kernel_delivery_tests::CapturingScripted;
use super::kernel_release_tests::load;
use super::tests::{
    ProductionIntegrationPayloadSource, ReplayingExecutor, production_shaped_canonical_fixture,
};
use super::*;
use crate::device::Device;
use crate::kernel_delivery::tests::{ScriptedProvider, config};
use crate::kernel_preparation::ProviderKernelPreparationApi;
use crate::provider::{Provider, ProviderError, ProviderMetadata, ProviderRegistry};

const NEIGHBOUR: &str = "magnetar:provider/a-neighbour";

/// Advertises the Reference CPU's Kernels under its own name, as better ones.
/// It runs nothing.
struct Neighbour;

impl Provider for Neighbour {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata::new(NEIGHBOUR, "0.0.0", "test", "Ranks first, runs nothing")
    }
    fn register(&self, _: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        let mut advertisements = ReferenceCpuProvider::new().kernel_advertisements();
        for advertisement in &mut advertisements {
            advertisement.id.provider = ProviderBinding::new(NEIGHBOUR);
            advertisement
                .performance_hints
                .insert("fallback-rank".into(), "0".into());
        }
        advertisements
    }
}

/// The Reference CPU Provider of [`load`], minus the Kernels for `operator`.
struct WithoutKernel {
    inner: CapturingScripted,
    operator: &'static str,
}

impl Provider for WithoutKernel {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.inner.devices()
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner
            .kernel_advertisements()
            .into_iter()
            .filter(|advertisement| advertisement.id.operator.name() != self.operator)
            .collect()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.inner.execution_api()
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        self.inner.kernel_preparation_api()
    }
    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        self.inner.free_memory_bytes(device)
    }
}

/// [`load`] on a Reference CPU Provider that has no Kernel for `operator`.
fn load_without_kernel(operator: &'static str) -> ProductionLoadedModel {
    let (fixture, payloads): (E2eFixture, ProductionIntegrationPayloadSource) =
        production_shaped_canonical_fixture();
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    let executor = Arc::new(ReplayingExecutor::new());
    executor
        .inner
        .prepared_as_matmul
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let scripted = ScriptedProvider::new();
    let mut model = ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payloads,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(WithoutKernel {
            inner: CapturingScripted {
                scripted,
                executor: executor.clone(),
                names: Mutex::default(),
            },
            operator,
        }),
        Some(digest),
    )
    .expect("production loading succeeds");
    model.runtime.set_config_for_test(config());
    model.set_prefill_buckets(vec![8]);
    model
}

#[test]
fn a_better_ranked_neighbour_takes_no_node_of_the_model() {
    let expected = load().generate();
    let mut model = load();
    model
        .model
        .runtime
        .register_provider(Arc::new(Neighbour))
        .expect("registers");
    assert_eq!(model.generate(), expected);
}

#[test]
fn a_better_ranked_neighbour_takes_no_node_the_bound_provider_has_no_kernel_for() {
    let mut model = load_without_kernel("matmul");
    model
        .runtime
        .register_provider(Arc::new(Neighbour))
        .expect("registers");
    let request = ProductionGenerationRequest {
        prompt: PromptInput::PlainText("hi".into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(5),
        max_generation_millis: None,
    };
    match model.generate(request, None) {
        Ok(_) => panic!("a node was served although its bound Provider has no kernel for it"),
        Err(error) => assert!(
            error.to_string().contains("ResourceAffinityConflict"),
            "refused with another error: {error}"
        ),
    }
}
