//! The Reference CPU Provider with an expert popularity API, for the tests of
//! the expert ranking (`serve-expert-popularity-from-components`). It never acts
//! on a ranking.

use magnetar_provider_api::HostMemoryQuota;
use magnetar_runtime::{
    Device, ExpertRanking, HostTensor, KernelAdvertisement, Provider, ProviderBinding,
    ProviderCancellationOutcome, ProviderError, ProviderExecutionApi, ProviderExecutionError,
    ProviderExecutionErrorCode, ProviderExecutionHandle, ProviderExecutionPhase,
    ProviderExecutionRequest, ProviderExecutionResult, ProviderExecutionStatus,
    ProviderExpertPopularityApi, ProviderMetadata, ProviderRegistry, ReferenceCpuProvider,
    TensorResourceId, TensorValue,
};
use std::sync::{Arc, Mutex};

/// The Reference CPU Provider with an expert popularity API that keeps what it
/// is offered and then answers as it was told to.
pub struct PopularityProvider {
    inner: ReferenceCpuProvider,
    offers: Arc<Offers>,
    /// Stands in for the inner execution API while a load is recorded.
    recorder: Option<Arc<LoadRecorder>>,
}

/// The rankings a [`PopularityProvider`] was offered.
pub struct Offers {
    refuse: bool,
    /// Panics instead of answering, after keeping the ranking.
    panic: bool,
    rankings: Mutex<Vec<ExpertRanking>>,
    steps: LoadSteps,
}

/// What a load did with the Provider, in order; a step repeated at once counts
/// once.
#[derive(Clone, Default)]
pub struct LoadSteps(Arc<Mutex<Vec<LoadStep>>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStep {
    Quota,
    Weights,
    Offer,
}

impl LoadSteps {
    /// The steps of the load so far.
    pub fn recorded(&self) -> Vec<LoadStep> {
        self.0.lock().unwrap().clone()
    }

    fn record(&self, step: LoadStep) {
        let mut steps = self.0.lock().unwrap();
        if steps.last() != Some(&step) {
            steps.push(step);
        }
    }
}

impl Offers {
    /// Every ranking offered so far, in order.
    pub fn rankings(&self) -> Vec<ExpertRanking> {
        self.rankings.lock().unwrap().clone()
    }
}

impl ProviderExpertPopularityApi for Offers {
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Offer);
        self.rankings.lock().unwrap().push(ranking.clone());
        if self.panic {
            panic!("the expert cache is gone");
        }
        if self.refuse {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::UnsupportedOperation,
                ProviderExecutionPhase::Submit,
                ProviderBinding::new("popularity"),
                None,
                "no cache to seed",
            ));
        }
        Ok(())
    }
}

impl PopularityProvider {
    /// A Provider that refuses a ranking or takes it, and what it is offered.
    pub fn new(refuse: bool) -> (Arc<Self>, Arc<Offers>) {
        Self::with_answer(refuse, false)
    }

    /// A Provider whose offer panics, after it keeps the ranking.
    pub fn panicking() -> (Arc<Self>, Arc<Offers>) {
        Self::with_answer(false, true)
    }

    fn with_answer(refuse: bool, panic: bool) -> (Arc<Self>, Arc<Offers>) {
        let offers = Arc::new(Offers {
            refuse,
            panic,
            rankings: Mutex::new(Vec::new()),
            steps: LoadSteps::default(),
        });
        let provider = Arc::new(Self {
            inner: ReferenceCpuProvider::new(),
            offers: offers.clone(),
            recorder: None,
        });
        (provider, offers)
    }

    /// A Provider that records its load and can serve no request.
    pub fn recording() -> (Arc<Self>, LoadSteps) {
        let inner = ReferenceCpuProvider::new();
        let steps = LoadSteps::default();
        let recorder = LoadRecorder {
            inner: inner.execution_api().expect("the Reference CPU executes"),
            steps: steps.clone(),
        };
        let provider = Arc::new(Self {
            inner,
            offers: Arc::new(Offers {
                refuse: false,
                panic: false,
                rankings: Mutex::new(Vec::new()),
                steps: steps.clone(),
            }),
            recorder: Some(Arc::new(recorder)),
        });
        (provider, steps)
    }
}

/// The Reference CPU's execution API, recording the quota and the weight writes.
/// It passes on what a load calls and leaves the Kernels to the default, which
/// refuses them.
struct LoadRecorder {
    inner: Arc<dyn ProviderExecutionApi>,
    steps: LoadSteps,
}

impl ProviderExecutionApi for LoadRecorder {
    fn apply_host_memory_quota(
        &self,
        quota: &HostMemoryQuota,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Quota);
        self.inner.apply_host_memory_quota(quota)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Weights);
        self.inner.write_tensor(id, tensor)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        self.steps.record(LoadStep::Weights);
        self.inner.write_tensor_value(id, value)
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        self.inner.read_tensor(id)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.inner.read_tensor_value(id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.inner.resident_shape(id)
    }

    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        self.inner.stored_weight_bytes(id)
    }
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.inner.submit(request)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        self.inner.status(handle)
    }

    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        self.inner.cancel(handle)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.inner.complete(handle)
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.inner.release(handle)
    }
}

impl Provider for PopularityProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }

    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.inner.devices()
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        match &self.recorder {
            Some(recorder) => Some(recorder.clone()),
            None => self.inner.execution_api(),
        }
    }

    fn expert_popularity_api(&self) -> Option<Arc<dyn ProviderExpertPopularityApi>> {
        Some(self.offers.clone())
    }
}
