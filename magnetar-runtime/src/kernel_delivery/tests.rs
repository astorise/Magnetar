//! Delivery tests. The Provider is scripted: it prepares nothing real and
//! says what each test tells it to, so these tests decide nothing about CUDA.

use crate::tuning_campaign::{CampaignBudget, CampaignConfig, TuningCampaignError};
use std::sync::{
    Arc, Mutex,
    mpsc::{Receiver, Sender},
};
use std::time::Duration;

use ed25519_dalek::{Signer, SigningKey};
use magnetar_core::artifact_signature::{PublisherIdentity, SignatureRecord, key_id_for};

use super::*;
use crate::cuda_launch::{CUDA_LAUNCH_NAMESPACE, CudaLaunchLimits};
use crate::device::{Device, DeviceDescriptor, DeviceId, DeviceMetadata, DeviceType};
use crate::hardware::HardwareIdentity;
use crate::kernel_artifact::KernelArtifactBinding;
use crate::kernel_artifact_manifest::{
    KernelArtifactFormat, KernelBlobDescriptor, KernelBlobRole, KernelManifestExtension,
    KernelManifestV1, KernelSemanticBinding,
};
use crate::kernel_execution_trust::KernelExecutionPermission;
use crate::kernel_preparation::{
    KernelPreparationCapability, PreparedKernelHandle, ProviderKernelPreparationApi,
};
use crate::kernel_qualification::{
    CorrectnessOracleIdentity, KernelQualificationRequirement, QualificationIdentity,
    QualificationProfile, QualificationRecord,
};
use crate::provider::{ProviderError, ProviderExecutionApi, ProviderMetadata, ProviderRegistry};
use crate::provider_status::{ProviderHealth, ProviderStatusSnapshot};
use crate::reference_cpu::{
    REFERENCE_CPU_DEVICE_ID, REFERENCE_CPU_PROVIDER_NAME, ReferenceCpuProvider,
    reference_cpu_kernel_advertisements,
};
use crate::runtime::RuntimeConfig;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardSet, HardwareTarget, ObservationWindows, PromotionPolicy,
    TuningPromotionError,
};

pub(crate) const ARCHITECTURE: &str = "sm_90";
const PUBLISHER: &str = "kernel-publisher";
const SUITE: &str = "suite-1";
const SECOND_DEVICE: &str = "cpu:1";

type Mutation = Box<dyn Fn(&mut KernelAdvertisement) + Send>;

/// What the scripted Provider does, and what it saw.
#[derive(Default)]
pub(crate) struct Script {
    ids: Mutex<PreparedKernelIdAllocator>,
    mutation: Mutex<Option<Mutation>>,
    /// Signals that preparation started, then waits to be let through.
    pub(crate) gate: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    pub(crate) failure: Mutex<Option<KernelPreparationError>>,
    pub(crate) handle: Mutex<Option<PreparedKernelId>>,
    pub(crate) requests: Mutex<Vec<KernelPreparationRequest>>,
    pub(crate) released: Mutex<Vec<PreparedKernelId>>,
    pub(crate) in_use: Mutex<bool>,
    /// The free Device memory reported, one reading at a time; the last one
    /// stays. Empty reports none.
    pub(crate) free_memory: Mutex<std::collections::VecDeque<u64>>,
}

/// Reference CPU that also says it prepares `nvidia:cubin` kernels.
pub(crate) struct ScriptedProvider {
    inner: ReferenceCpuProvider,
    /// The architecture of a second Device.
    second_device: Option<&'static str>,
    /// The one it prepares kernels for.
    pub(crate) architecture: &'static str,
    pub(crate) script: Arc<Script>,
    /// The total memory its first Device declares; 0 declares none.
    device_memory: u64,
    /// What it reports of its first Device.
    hardware: Option<HardwareIdentity>,
}

impl ScriptedProvider {
    pub(crate) fn new() -> Self {
        Self {
            inner: ReferenceCpuProvider::new(),
            second_device: None,
            architecture: ARCHITECTURE,
            script: Arc::default(),
            device_memory: 0,
            hardware: None,
        }
    }

    /// The same Provider, whose first Device declares `bytes` of memory.
    #[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
    pub(crate) fn with_device_memory(mut self, bytes: u64) -> Self {
        self.device_memory = bytes;
        self
    }

    /// Makes a prepared kernel executable, which only a pin should reach.
    pub(crate) fn run_prepared_as_matmul(&self) {
        self.inner
            .executor()
            .prepared_as_matmul
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The same Provider again, for a caller that handed this one away.
    pub(crate) fn sharing(&self) -> Self {
        Self {
            inner: ReferenceCpuProvider::new(),
            second_device: None,
            architecture: ARCHITECTURE,
            script: self.script.clone(),
            device_memory: self.device_memory,
            hardware: self.hardware.clone(),
        }
    }
}

impl Provider for ScriptedProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }
    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.inner.status_snapshot()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        let mut devices = self.inner.devices();
        if self.device_memory > 0 {
            devices = devices
                .iter()
                .map(|device| {
                    let mut metadata = device.metadata().clone();
                    metadata.memory_capacity = self.device_memory;
                    Arc::new(DeviceDescriptor::new(metadata)) as Arc<dyn Device>
                })
                .collect();
        }
        if self.second_device.is_some() {
            devices.push(Arc::new(DeviceDescriptor::new(DeviceMetadata::new(
                crate::device::DeviceId::new(SECOND_DEVICE),
                "second",
                DeviceType::Cpu,
                REFERENCE_CPU_PROVIDER_NAME,
            ))));
        }
        devices
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        self.inner.initialize()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.inner.shutdown()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.inner.execution_api()
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        Some(self)
    }
    fn hardware_identity(&self, device: &DeviceId) -> Option<HardwareIdentity> {
        (device.as_str() == REFERENCE_CPU_DEVICE_ID)
            .then(|| self.hardware.clone())
            .flatten()
    }
}

pub(crate) fn matmul() -> KernelAdvertisement {
    reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.operator.name() == "matmul")
        .expect("Reference CPU implements matmul")
}

pub(crate) fn device() -> DeviceBinding {
    DeviceBinding::new(crate::device::DeviceId::new(REFERENCE_CPU_DEVICE_ID))
}

impl ProviderKernelPreparationApi for ScriptedProvider {
    fn capability(&self) -> KernelPreparationCapability {
        KernelPreparationCapability {
            targets: self
                .devices()
                .iter()
                .map(|device| KernelPreparationTarget {
                    device: DeviceBinding::new(device.id().clone()),
                    format: KernelArtifactFormat::new("nvidia", "cubin"),
                    architecture: self
                        .second_device
                        .filter(|_| device.id().as_str() == SECOND_DEVICE)
                        .unwrap_or(self.architecture)
                        .to_owned(),
                    limits: CudaLaunchLimits::default(),
                })
                .collect(),
        }
    }

    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError> {
        if let Some((started, release)) = self.script.gate.lock().unwrap().take() {
            started.send(()).expect("the test waits for preparation");
            release
                .recv_timeout(Duration::from_secs(120))
                .expect("the test lets preparation finish");
        }
        if let Some(failure) = self.script.failure.lock().unwrap().clone() {
            return Err(failure);
        }
        let blob = signed_digest_string(&request.blob);
        let mut advertisement = matmul();
        advertisement.id.name = format!("test.prepared/{blob}");
        advertisement.id.build_fingerprint = Some(blob.clone());
        advertisement.id.conformance_profile = None;
        advertisement.fusion = None;
        advertisement.devices = BTreeSet::from([request.device.clone()]);
        advertisement.artifact = Some(KernelArtifactBinding {
            compiled_artifact: CompiledKernelArtifactId::from_digest(blob),
            source_artifact: None,
            build_fingerprint: Some(request.bundle.key()),
        });
        if let Some(mutation) = &*self.script.mutation.lock().unwrap() {
            mutation(&mut advertisement);
        }
        self.script.requests.lock().unwrap().push(request);
        let id = self
            .script
            .handle
            .lock()
            .unwrap()
            .unwrap_or_else(|| self.script.ids.lock().unwrap().allocate());
        Ok(PreparedKernelHandle { id, advertisement })
    }

    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError> {
        if *self.script.in_use.lock().unwrap() {
            return Err(KernelPreparationError::InUse);
        }
        self.script.released.lock().unwrap().push(*id);
        Ok(())
    }
}

struct MemorySource {
    bytes: Vec<u8>,
    digest: KernelBlobDigest,
}

impl KernelArtifactSource for MemorySource {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::LocalPath
    }
    fn locator(&self) -> &str {
        "/kernels/test.tar"
    }
    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(Vec::new())
    }
    fn read_chunk(
        &self,
        _manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        let start = (offset as usize).min(self.bytes.len());
        let end = start.saturating_add(max_bytes).min(self.bytes.len());
        Ok(self.bytes[start..end].to_vec())
    }
}

/// One signed, qualified matmul bundle. A test spoils the part it is about.
pub(crate) struct Delivery {
    source: MemorySource,
    descriptor: SourceBundleDescriptor,
    pub(crate) trust: KernelTrustStore,
    pub(crate) signature: Option<SignatureRecord>,
    pub(crate) evidence: Vec<KernelQualificationEvidence>,
    pub(crate) operator: OperatorId,
    pub(crate) identity: KernelBundleIdentity,
    pub(crate) provider: ProviderBinding,
    pub(crate) device: DeviceBinding,
}

fn signing_key() -> SigningKey {
    SigningKey::from_bytes(&[7; 32])
}

fn archive(manifest: &[u8], blob: &KernelBlobDigest, bytes: &[u8]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    let blob_path = format!("blobs/sha256/{}", blob.value);
    for (path, data) in [("kernel.manifest.json", manifest), (&blob_path, bytes)] {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder
            .append_data(&mut header, path, data)
            .expect("archive entry");
    }
    builder.into_inner().expect("archive")
}

pub(crate) fn delivery(seed: &str) -> Delivery {
    delivery_with(seed, |_| {})
}

/// A kernel for the product `[m, k] x [k, n]` and no other.
pub(crate) fn delivery_for(seed: &str, m: u64, k: u64, n: u64) -> Delivery {
    delivery_with(seed, |manifest| {
        manifest.artifacts[0].specialization.exact_dimensions = [("m", m), ("k", k), ("n", n)]
            .map(|(name, value)| (name.to_owned(), value))
            .into();
    })
}

pub(crate) fn delivery_with(seed: &str, spoil: impl FnOnce(&mut KernelManifestV1)) -> Delivery {
    let operator = matmul().id.operator;
    let bytes = format!("cubin {seed}").into_bytes();
    let blob = KernelBlobDigest::of_bytes(&bytes);
    let mut artifact = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        KernelArtifactFormat::new("nvidia", "cubin"),
        blob.clone(),
        bytes.len() as u64,
    ));
    artifact.semantic_binding = Some(KernelSemanticBinding::single(operator.clone()));
    artifact.specialization.dtype = Some("f32".into());
    artifact.specialization.layout = Some("contiguous".into());
    artifact.specialization.exact_dimensions =
        ["m", "k", "n"].map(|name| (name.to_owned(), 4)).into();
    artifact.target.architecture = Some(ARCHITECTURE.into());
    let mut manifest = KernelManifestV1 {
        artifacts: vec![artifact],
        extensions: vec![KernelManifestExtension {
            namespace: CUDA_LAUNCH_NAMESPACE.into(),
            required: true,
            data: serde_json::json!({
                "entry": "kernel_main",
                "parameters": [{"input": 0}, {"input": 1}, {"output": 0}],
                "block": [1, 1, 1],
                "grid": 1,
                "dynamic_shared_bytes": 0,
            }),
        }],
        ..KernelManifestV1::new()
    };
    spoil(&mut manifest);
    let digest = manifest.digest();
    let identity = KernelBundleIdentity::from_manifest(&manifest);
    let key = signing_key();
    let signed = signed_digest_string(&digest);
    let signature = SignatureRecord::new(
        key_id_for(&key.verifying_key().to_bytes()),
        key.sign(signed.as_bytes()).to_bytes(),
        signed,
    );
    let source = MemorySource {
        bytes: archive(&manifest.canonical_bytes(), &blob, &bytes),
        digest: digest.clone(),
    };
    Delivery {
        descriptor: SourceBundleDescriptor {
            manifest_digest: source.digest.clone(),
            declared_size: source.bytes.len() as u64,
            transport_digest: None,
        },
        source,
        trust: KernelTrustStore::default().trust_publisher_key(
            key.verifying_key().to_bytes(),
            PublisherIdentity::new(PUBLISHER),
        ),
        signature: Some(signature),
        evidence: vec![evidence(&identity, &blob, &operator, |_| {})],
        operator,
        identity,
        provider: ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        device: device(),
    }
}

fn evidence(
    bundle: &KernelBundleIdentity,
    blob: &KernelBlobDigest,
    operator: &OperatorId,
    spoil: impl FnOnce(&mut QualificationIdentity),
) -> KernelQualificationEvidence {
    let mut identity = QualificationIdentity::new(
        CompiledKernelArtifactId::from_digest(signed_digest_string(blob)),
        operator.version(),
        SUITE,
        ARCHITECTURE,
        ReferenceCpuProvider::new().metadata().version,
    );
    identity.dtype.insert(ComputeDType::Float32);
    identity.layout.insert(TensorLayoutKind::Contiguous);
    spoil(&mut identity);
    let mut record = QualificationRecord::new(
        identity,
        QualificationProfile::baseline_correctness(),
        CorrectnessOracleIdentity {
            provider: ProviderBinding::new("oracle"),
            version: "1".into(),
        },
    );
    record.start_qualifying().expect("starts");
    record.mark_qualified(None).expect("qualifies");
    KernelQualificationEvidence {
        bundle: bundle.clone(),
        operator: operator.clone(),
        record,
    }
}

/// A deployment that allows exactly what `delivery` offers.
pub(crate) fn config() -> RuntimeConfig {
    let mut config = RuntimeConfig {
        kernel_sources: BTreeSet::from(["/kernels/".to_owned()]),
        kernel_qualification: Some(KernelQualificationRequirement {
            suite_version: SUITE.into(),
            profile: QualificationProfile::baseline_correctness(),
        }),
        ..RuntimeConfig::default()
    };
    config
        .kernel_execution
        .permissions
        .insert(KernelExecutionPermission {
            provider: REFERENCE_CPU_PROVIDER_NAME.into(),
            artifact_format: "nvidia:cubin".into(),
            publisher: PUBLISHER.into(),
        });
    config
}

pub(crate) fn pinning(delivery: &Delivery) -> RuntimeConfig {
    RuntimeConfig {
        kernel_pins: BTreeMap::from([(delivery.operator.clone(), delivery.identity.clone())]),
        ..config()
    }
}

fn runtime(config: RuntimeConfig) -> (Runtime, Arc<Script>) {
    runtime_with(ScriptedProvider::new(), config)
}

fn runtime_with(provider: ScriptedProvider, config: RuntimeConfig) -> (Runtime, Arc<Script>) {
    let script = provider.script.clone();
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .config(config)
        .build()
        .expect("runtime builds");
    (runtime, script)
}

impl Delivery {
    pub(crate) fn request(&self) -> KernelDeliveryRequest<'_> {
        KernelDeliveryRequest {
            source: &self.source,
            descriptor: &self.descriptor,
            limits: SourceReadLimits::default(),
            trust: &self.trust,
            signature: self.signature.as_ref(),
            evidence: &self.evidence,
            operator: self.operator.clone(),
            provider: self.provider.clone(),
            device: self.device.clone(),
        }
    }

    fn deliver(&self, runtime: &mut Runtime) -> Result<DeliveredKernel, KernelDeliveryError> {
        runtime.deliver_kernel(&self.request(), &mut || 0)
    }

    fn blob(&self) -> KernelBlobDigest {
        self.identity
            .blob_digests()
            .next()
            .expect("one blob")
            .clone()
    }
}

fn registered(runtime: &Runtime) -> usize {
    runtime.kernel_registry().entries().count()
}

/// The delivery is refused at `step`, and nothing was prepared or registered.
fn refused_before_the_provider(
    config: RuntimeConfig,
    delivery: &Delivery,
    step: KernelDeliveryStep,
) -> KernelDeliveryError {
    let (mut runtime, script) = runtime(config);
    let before = registered(&runtime);
    let error = delivery.deliver(&mut runtime).expect_err("refused");
    assert_eq!(error.step, step, "{error}");
    assert!(script.requests.lock().unwrap().is_empty(), "{error}");
    assert_eq!(registered(&runtime), before);
    assert!(runtime.delivered_kernels().next().is_none());
    error
}

#[test]
fn an_eligible_bundle_is_prepared_and_registered_beside_the_built_in() {
    let delivery = delivery("eligible");
    let (mut runtime, script) = runtime(config());
    let before = registered(&runtime);
    let delivered = delivery.deliver(&mut runtime).expect("delivered");
    assert_eq!(delivered.record.stage(), KernelDeliveryStage::Prepared);
    assert_eq!(registered(&runtime), before + 1);
    assert!(script.released.lock().unwrap().is_empty());
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].blob, delivery.blob());
    assert_eq!(&*requests[0].bytes, b"cubin eligible");
    assert_eq!(requests[0].architecture, ARCHITECTURE);
}

#[test]
fn the_device_the_request_names_is_the_one_served() {
    let second = DeviceBinding::new(crate::device::DeviceId::new(SECOND_DEVICE));
    for named in [device(), second] {
        let provider = ScriptedProvider {
            second_device: Some(ARCHITECTURE),
            ..ScriptedProvider::new()
        };
        let (mut runtime, script) = runtime_with(provider, config());
        let mut delivery = delivery("named-device");
        delivery.device = named.clone();
        let delivered = delivery.deliver(&mut runtime).expect("delivered");
        assert_eq!(delivered.device, named);
        assert_eq!(script.requests.lock().unwrap()[0].device, named);
        let advertised = runtime
            .kernel_registry()
            .advertisement(&delivered.kernel)
            .expect("registered");
        assert_eq!(advertised.devices, BTreeSet::from([named]));
    }
}

#[test]
fn the_default_configuration_prepares_nothing() {
    let delivery = delivery("default");
    refused_before_the_provider(
        RuntimeConfig::default(),
        &delivery,
        KernelDeliveryStep::Source,
    );
    // Even with a readable source, a signature and evidence.
    let config = RuntimeConfig {
        kernel_execution: Default::default(),
        ..config()
    };
    refused_before_the_provider(config, &delivery, KernelDeliveryStep::Permission);
}

#[test]
fn an_untrusted_bundle_is_refused() {
    let mut unsigned = delivery("unsigned");
    unsigned.signature = None;
    refused_before_the_provider(config(), &unsigned, KernelDeliveryStep::Trust);
    let mut stranger = delivery("stranger");
    stranger.trust = KernelTrustStore::default();
    refused_before_the_provider(config(), &stranger, KernelDeliveryStep::Trust);
}

#[test]
fn a_pinned_manifest_digest_is_trusted_and_permits_nothing() {
    // The deployment permits the publisher, whose signature is missing.
    let mut pinned = delivery("pinned-digest");
    pinned.trust =
        KernelTrustStore::default().pin_manifest_digest(&pinned.descriptor.manifest_digest);
    pinned.signature = None;
    refused_before_the_provider(config(), &pinned, KernelDeliveryStep::Permission);
    // A signature does not help: the pin answers first, and names nobody.
    let mut signed = delivery("pinned-and-signed");
    signed.trust = signed
        .trust
        .pin_manifest_digest(&signed.descriptor.manifest_digest);
    refused_before_the_provider(config(), &signed, KernelDeliveryStep::Permission);
}

#[test]
fn a_revoked_manifest_key_or_blob_is_refused() {
    let mut manifest = delivery("revoked-manifest");
    let digest = manifest.descriptor.manifest_digest.clone();
    manifest.trust = manifest.trust.revoke_manifest_digest(&digest);
    refused_before_the_provider(config(), &manifest, KernelDeliveryStep::Trust);

    let mut key = delivery("revoked-key");
    let key_id = key.signature.as_ref().unwrap().key_id.clone();
    key.trust = key.trust.revoke_key(key_id);
    refused_before_the_provider(config(), &key, KernelDeliveryStep::Trust);

    let mut blob = delivery("revoked-blob");
    let digest = blob.blob();
    blob.trust = blob.trust.revoke_manifest_digest(&digest);
    refused_before_the_provider(config(), &blob, KernelDeliveryStep::Trust);
}

#[test]
fn a_publisher_without_permission_is_refused() {
    let mut config = config();
    config.kernel_execution.permissions = BTreeSet::from([KernelExecutionPermission {
        provider: REFERENCE_CPU_PROVIDER_NAME.into(),
        artifact_format: "nvidia:cubin".into(),
        publisher: "someone-else".into(),
    }]);
    refused_before_the_provider(
        config,
        &delivery("publisher"),
        KernelDeliveryStep::Permission,
    );
}

#[test]
fn a_permission_for_another_provider_is_refused() {
    let mut config = config();
    config.kernel_execution.permissions = BTreeSet::from([KernelExecutionPermission {
        provider: "nvidia".into(),
        artifact_format: "nvidia:cubin".into(),
        publisher: PUBLISHER.into(),
    }]);
    refused_before_the_provider(
        config,
        &delivery("provider"),
        KernelDeliveryStep::Permission,
    );
}

#[test]
fn an_unknown_provider_or_device_is_refused() {
    let mut other = delivery("unknown-provider");
    other.provider = ProviderBinding::new("nvidia");
    let (mut runtime, script) = runtime(config());
    other.deliver(&mut runtime).expect_err("refused");
    assert!(script.requests.lock().unwrap().is_empty());

    let mut elsewhere = delivery("unknown-device");
    elsewhere.device = DeviceBinding::new(crate::device::DeviceId::new("cpu:9"));
    elsewhere.deliver(&mut runtime).expect_err("refused");
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn missing_and_stale_evidence_are_refused() {
    let mut missing = delivery("missing-evidence");
    missing.evidence.clear();
    let error = refused_before_the_provider(config(), &missing, KernelDeliveryStep::Qualification);
    assert_eq!(
        error.cause,
        KernelDeliveryCause::Qualification(KernelQualificationRefusal::Missing)
    );

    let stale = delivery("stale-evidence");
    let mut config = config();
    config.kernel_qualification.as_mut().unwrap().suite_version = "suite-2".into();
    let error = refused_before_the_provider(config, &stale, KernelDeliveryStep::Qualification);
    assert_eq!(
        error.cause,
        KernelDeliveryCause::Qualification(KernelQualificationRefusal::Stale)
    );
}

#[test]
fn another_blobs_evidence_does_not_qualify() {
    let mut delivery = delivery("evidence-blob");
    delivery.evidence = vec![evidence(
        &delivery.identity,
        &KernelBlobDigest::of_bytes(b"another"),
        &delivery.operator,
        |_| {},
    )];
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Qualification);
}

#[test]
fn a_bundle_for_another_architecture_is_refused() {
    let mut delivery = delivery_with("architecture", |manifest| {
        manifest.artifacts[0].target.architecture = Some("sm_80".into());
    });
    // Qualified for that architecture, so only the target refuses it.
    delivery.evidence = vec![evidence(
        &delivery.identity,
        &delivery.blob(),
        &delivery.operator,
        |identity| identity.target_architecture = "sm_80".into(),
    )];
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Target);
}

#[test]
fn artifacts_that_differ_cannot_share_one_launch_descriptor() {
    let delivery = delivery_with("differing", |manifest| {
        let mut other = manifest.artifacts[0].clone();
        other.target.architecture = Some("sm_80".into());
        other.specialization.exact_dimensions.insert("m".into(), 8);
        manifest.artifacts.push(other);
    });
    let error = refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Target);
    assert!(error.to_string().contains("launch descriptor"), "{error}");
}

#[test]
fn a_target_constraint_the_runtime_cannot_verify_is_refused() {
    type Spoil = fn(&mut KernelManifestArtifact);
    let cases: [(&str, Spoil); 5] = [
        ("device-features", |a| {
            a.target.device_features.insert("tensor-cores".into());
        }),
        ("memory-classes", |a| {
            a.target.memory_classes.insert("unified".into());
        }),
        ("driver", |a| {
            a.target.runtime_driver_compatibility.insert("550".into());
        }),
        ("environment", |a| {
            a.target.execution_environment = Some("container".into());
        }),
        ("quantization", |a| {
            a.specialization.quantization_profile = Some("tq4".into());
        }),
    ];
    for (case, spoil) in cases {
        let delivery = delivery_with(case, |manifest| spoil(&mut manifest.artifacts[0]));
        refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Target);
    }
}

#[test]
fn an_artifact_declared_for_another_provider_is_refused() {
    let delivery = delivery_with("compatibility", |manifest| {
        manifest.artifacts[0]
            .target
            .provider_compatibility
            .insert("nvidia".into());
    });
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Target);
}

#[test]
fn a_launch_descriptor_that_does_not_fit_is_refused() {
    type Spoil = fn(&mut serde_json::Value);
    let cases: [(&str, Spoil); 3] = [
        ("unknown-parameter", |data| {
            data["parameters"] = serde_json::json!([{"pointer": 0}]);
        }),
        ("index", |data| {
            data["parameters"] = serde_json::json!([{"input": 2}]);
        }),
        ("block", |data| {
            data["block"] = serde_json::json!([2048, 1, 1]);
        }),
    ];
    for (case, spoil) in cases {
        let delivery = delivery_with(case, |manifest| spoil(&mut manifest.extensions[0].data));
        refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Target);
    }
}

#[test]
fn a_provider_without_the_capability_prepares_nothing() {
    let delivery = delivery("no-capability");
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(ReferenceCpuProvider::new()))
        .config(config())
        .build()
        .expect("runtime builds");
    let error = delivery.deliver(&mut runtime).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Target, "{error}");
}

#[test]
fn a_refused_release_is_reported_and_tried_again() {
    let mut delivery = delivery("in-use");
    let (mut runtime, script) = runtime(config());
    delivery.deliver(&mut runtime).expect("delivered");
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    delivery.trust = delivery.trust.revoke_key(key_id);
    *script.in_use.lock().unwrap() = true;
    let first = runtime.revoke_delivered_kernels(&delivery.trust);
    assert_eq!(first[0].release_error, Some(KernelPreparationError::InUse));
    *script.in_use.lock().unwrap() = false;
    let second = runtime.revoke_delivered_kernels(&delivery.trust);
    assert_eq!(second[0].release_error, None);
    assert!(runtime.revoke_delivered_kernels(&delivery.trust).is_empty());
}

/// A release that cannot reach the Provider is a refusal, not a release: the
/// kernel stays held until a drain can ask the Provider again.
#[test]
fn a_missing_provider_or_api_is_a_refused_release() {
    let id = PreparedKernelIdAllocator::default().allocate();
    let without_api: Arc<dyn Provider> = Arc::new(ReferenceCpuProvider::new());
    let with_api: Arc<dyn Provider> = Arc::new(ScriptedProvider::new());
    assert!(release_handle(None, &id).is_some(), "no Provider");
    assert!(release_handle(Some(&without_api), &id).is_some(), "no API");
    assert_eq!(release_handle(Some(&with_api), &id), None);
}

#[test]
fn a_tampered_blob_is_refused() {
    let mut delivery = delivery("tampered");
    let start = delivery
        .source
        .bytes
        .windows(6)
        .position(|window| window == b"cubin ")
        .expect("the blob is stored plainly");
    delivery.source.bytes[start] = b'C';
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Ingestion);
}

#[test]
fn an_archive_cut_in_its_blob_is_refused() {
    let mut delivery = delivery("cut");
    let blob = delivery
        .source
        .bytes
        .windows(6)
        .position(|window| window == b"cubin ")
        .expect("the blob is stored plainly");
    delivery.source.bytes.truncate(blob + 3);
    delivery.descriptor.declared_size = delivery.source.bytes.len() as u64;
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Ingestion);
}

#[test]
fn a_manifest_other_than_the_one_described_is_refused() {
    let mut described = delivery("described");
    let other = delivery("another");
    described.source.bytes = other.source.bytes.clone();
    described.descriptor.declared_size = other.descriptor.declared_size;
    refused_before_the_provider(config(), &described, KernelDeliveryStep::Ingestion);
}

#[test]
fn a_provider_failure_leaves_nothing_registered() {
    let delivery = delivery("failure");
    let (mut runtime, script) = runtime(config());
    *script.failure.lock().unwrap() = Some(KernelPreparationError::MissingSymbol("x".into()));
    let before = registered(&runtime);
    let error = delivery.deliver(&mut runtime).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Preparation);
    assert_eq!(registered(&runtime), before);
}

/// The scripted Provider advertises the built-in matmul's whole range; the
/// Runtime registers what the artifact was admitted for.
#[test]
fn a_kernel_is_held_to_its_specialization() {
    let delivery = delivery_for("narrow", 1, 4, 8);
    let (mut runtime, _) = runtime(config());
    let kernel = delivery.deliver(&mut runtime).expect("delivered").kernel;
    let advertisement = runtime
        .kernel_registry()
        .entries()
        .map(|entry| &entry.advertisement)
        .find(|advertisement| advertisement.id == kernel)
        .expect("registered");
    let only = |role| (role, BTreeSet::from([ComputeDType::Float32]));
    assert_eq!(
        advertisement.supported_dtypes,
        BTreeMap::from([only(TensorRole::Input), only(TensorRole::Output)])
    );
    assert_eq!(
        advertisement.supported_layouts,
        BTreeSet::from([TensorLayoutKind::Contiguous])
    );
    assert_eq!(
        advertisement.shape.operands,
        Some(KernelOperandShapes {
            inputs: vec![vec![1, 4], vec![4, 8]],
            outputs: vec![vec![1, 8]],
        })
    );
}

#[test]
fn an_advertisement_claiming_something_else_is_released() {
    let bf16 = || BTreeSet::from([ComputeDType::BrainFloat16]);
    let cases: [(&str, Mutation); 11] = [
        (
            "dtype",
            Box::new(move |a| {
                a.supported_dtypes.insert(TensorRole::Output, bf16());
            }),
        ),
        (
            "layout",
            Box::new(|a| a.supported_layouts = BTreeSet::from([TensorLayoutKind::Strided])),
        ),
        ("name", Box::new(|a| a.id.name = matmul().id.name)),
        ("empty", Box::new(|a| a.id.name = " ".into())),
        (
            "provider",
            Box::new(|a| a.id.provider = ProviderBinding::new("nvidia")),
        ),
        (
            "operator",
            Box::new(|a| {
                a.implemented_operator = reference_cpu_kernel_advertisements()
                    .into_iter()
                    .map(|other| other.id.operator)
                    .find(|operator| operator.name() != "matmul")
                    .unwrap();
            }),
        ),
        (
            "device",
            Box::new(|a| {
                a.devices
                    .insert(DeviceBinding::new(crate::device::DeviceId::new("cpu:9")));
            }),
        ),
        ("unbound", Box::new(|a| a.artifact = None)),
        (
            "blob",
            Box::new(|a| {
                a.artifact.as_mut().unwrap().compiled_artifact =
                    CompiledKernelArtifactId::from_digest("sha256:other");
            }),
        ),
        (
            "bundle",
            Box::new(|a| a.artifact.as_mut().unwrap().build_fingerprint = None),
        ),
        (
            "profile",
            Box::new(|a| a.id.conformance_profile = Some("strict".into())),
        ),
    ];
    for (case, mutation) in cases {
        let delivery = delivery(case);
        let (mut runtime, script) = runtime(config());
        *script.mutation.lock().unwrap() = Some(mutation);
        let before = registered(&runtime);
        let error = delivery.deliver(&mut runtime).expect_err(case);
        assert_eq!(error.step, KernelDeliveryStep::Registration, "{case}");
        assert_eq!(registered(&runtime), before, "{case}");
        assert_eq!(script.released.lock().unwrap().len(), 1, "{case}");
    }
}

#[test]
fn a_handle_already_in_use_is_refused_and_not_released() {
    let first = delivery("first-handle");
    let second = delivery("second-handle");
    let (mut runtime, script) = runtime(config());
    let kept = script.ids.lock().unwrap().allocate();
    *script.handle.lock().unwrap() = Some(kept);
    first.deliver(&mut runtime).expect("delivered");
    let error = second.deliver(&mut runtime).expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Registration);
    assert!(script.released.lock().unwrap().is_empty());
}

#[test]
fn a_revocation_during_preparation_releases_the_kernel() {
    let mut delivery = delivery("during");
    let (mut runtime, script) = runtime(config());
    let prepared = runtime
        .begin_kernel_delivery(&delivery.request(), &mut || 0)
        .expect("admitted")
        .prepare()
        .expect("prepared");
    let digest = delivery.descriptor.manifest_digest.clone();
    delivery.trust = delivery.trust.revoke_manifest_digest(&digest);
    let error = runtime
        .complete_kernel_delivery(prepared, &delivery.trust)
        .expect_err("refused");
    assert_eq!(error.step, KernelDeliveryStep::Trust);
    assert_eq!(script.released.lock().unwrap().len(), 1);
    assert!(runtime.delivered_kernels().next().is_none());
}

#[test]
fn a_dropped_preparation_is_released() {
    let delivery = delivery("dropped");
    let (mut runtime, script) = runtime(config());
    let prepared = runtime
        .begin_kernel_delivery(&delivery.request(), &mut || 0)
        .expect("admitted")
        .prepare()
        .expect("prepared");
    drop(prepared);
    assert_eq!(script.released.lock().unwrap().len(), 1);
}

#[test]
fn another_runtime_cannot_complete_a_delivery() {
    let delivery = delivery("runtime");
    let (mut first, script) = runtime(config());
    let (mut second, _) = runtime(config());
    let prepared = first
        .begin_kernel_delivery(&delivery.request(), &mut || 0)
        .expect("admitted")
        .prepare()
        .expect("prepared");
    second
        .complete_kernel_delivery(prepared, &delivery.trust)
        .expect_err("refused");
    assert_eq!(script.released.lock().unwrap().len(), 1);
    assert!(second.delivered_kernels().next().is_none());
}

#[test]
fn a_pin_is_refused_until_its_kernel_is_prepared() {
    let delivery = delivery("pin");
    let (mut runtime, _) = runtime(pinning(&delivery));
    let refusals: Vec<_> = runtime.kernel_pin_refusals().collect();
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0].reason, KernelPinRefusalReason::Absent);
    let delivered = delivery.deliver(&mut runtime).expect("delivered");
    assert!(runtime.kernel_pin_refusals().next().is_none());
    assert!(runtime.kernel_registry().is_pinned(&delivered.kernel));
}

#[test]
fn a_pin_to_a_refused_bundle_records_why() {
    let mut delivery = delivery("pin-refused");
    delivery.evidence.clear();
    let (mut runtime, _) = runtime(pinning(&delivery));
    let error = delivery.deliver(&mut runtime).expect_err("refused");
    let refusal = runtime.kernel_pin_refusals().next().expect("recorded");
    assert_eq!(refusal.reason, KernelPinRefusalReason::NotPrepared(error));
}

#[test]
fn re_evaluation_revokes_a_kernel_the_store_no_longer_trusts() {
    let mut delivery = delivery("later");
    let (mut runtime, script) = runtime(pinning(&delivery));
    let delivered = delivery.deliver(&mut runtime).expect("delivered");
    assert!(
        runtime.revoke_delivered_kernels(&delivery.trust).is_empty(),
        "still trusted"
    );
    let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
    let trusting = delivery.trust.clone();
    delivery.trust = delivery.trust.revoke_key(key_id);
    let revocations = runtime.revoke_delivered_kernels(&delivery.trust);
    assert_eq!(revocations.len(), 1);
    assert_eq!(revocations[0].kernel, delivered.kernel);
    assert_eq!(script.released.lock().unwrap().len(), 1);
    assert!(!runtime.kernel_registry().is_pinned(&delivered.kernel));
    assert_eq!(
        runtime.kernel_pin_refusals().next().unwrap().reason,
        KernelPinRefusalReason::Revoked
    );
    // A store that forgot the revocation does not bring it back.
    delivery.trust = trusting;
    assert_eq!(
        delivery.deliver(&mut runtime).expect_err("refused").step,
        KernelDeliveryStep::Trust
    );
}

#[test]
fn a_refused_revoked_delivery_revokes_what_its_key_signed() {
    let first = delivery("same-key-first");
    let mut second = delivery("same-key-second");
    let (mut runtime, _) = runtime(config());
    first.deliver(&mut runtime).expect("delivered");
    let key_id = second.signature.as_ref().unwrap().key_id.clone();
    second.trust = second.trust.revoke_key(key_id);
    second.deliver(&mut runtime).expect_err("refused");
    assert!(runtime.delivered_kernels().all(|kernel| kernel.revoked));
}

/// Why the pin asked for was refused.
pub(crate) fn pin_refusal<T: fmt::Debug>(result: Result<T, KernelSwapError>) -> KernelPinRefusal {
    match result {
        Err(KernelSwapError::Refused(refusal)) => refusal,
        other => panic!("not refused: {other:?}"),
    }
}

/// A swap is its own rollback, and outlasts a later delivery of the bundle
/// the configuration pins.
#[test]
fn a_swap_replaces_the_pin_and_returns_the_one_before() {
    let first = delivery("swap-first");
    let second = delivery("swap-second");
    let (mut runtime, _) = runtime(pinning(&first));
    let m = second.deliver(&mut runtime).expect("delivered");
    let (operator, identity) = (&m.operator, m.record.identity());
    let pinned = |runtime: &Runtime, kernel: &DeliveredKernel| {
        runtime.kernel_registry().is_pinned(&kernel.kernel)
    };

    let before = runtime.swap_kernel_pin(operator, Some(identity), "test");
    assert_eq!(before, Ok(None));
    assert!(pinned(&runtime, &m));
    assert!(runtime.kernel_pin_refusals().next().is_none());
    let n = first.deliver(&mut runtime).expect("delivered");
    assert!(pinned(&runtime, &m) && !pinned(&runtime, &n));

    let before = runtime.swap_kernel_pin(operator, Some(n.record.identity()), "test");
    assert_eq!(before.as_ref(), Ok(&Some(identity.clone())));
    assert!(pinned(&runtime, &n) && !pinned(&runtime, &m));

    let before = runtime.swap_kernel_pin(operator, None, "test");
    assert_eq!(before, Ok(Some(n.record.identity().clone())));
    assert!(!pinned(&runtime, &n) && !pinned(&runtime, &m));
    assert_eq!(runtime.swap_kernel_pin(operator, None, "test"), Ok(None));
    assert!(runtime.kernel_pin_refusals().next().is_none());
}

/// The report keeps the reason of the last change, not of a swap that is
/// refused or changes nothing.
#[test]
fn a_swap_keeps_its_reason_until_the_next_change() {
    let first = delivery("swap-first");
    let second = delivery("swap-second");
    let (mut runtime, _) = runtime(pinning(&first));
    let n = first.deliver(&mut runtime).expect("delivered");
    let m = second.deliver(&mut runtime).expect("delivered");
    let operator = &n.operator;
    let (of_n, of_m) = (n.record.identity(), m.record.identity());
    let changes = |runtime: &Runtime| runtime.kernel_swap_report().last_changes;
    let change = |from: Option<&KernelBundleIdentity>, to: Option<&KernelBundleIdentity>, why| {
        vec![KernelPinChange {
            operator: operator.clone(),
            from: from.cloned(),
            to: to.cloned(),
            cause: KernelPinCause::Swap {
                reason: String::from(why),
            },
        }]
    };
    assert_eq!(changes(&runtime), []);

    let swapped = runtime.swap_kernel_pin(operator, Some(of_m), "slower prompts");
    assert_eq!(swapped, Ok(Some(of_n.clone())));
    let after = change(Some(of_n), Some(of_m), "slower prompts");
    assert_eq!(changes(&runtime), after);

    for blank in ["", " \t"] {
        for bundle in [Some(of_n), None] {
            let refused = runtime.swap_kernel_pin(operator, bundle, blank);
            assert_eq!(refused, Err(KernelSwapError::BlankReason));
        }
    }
    let unknown = delivery("swap-third").identity;
    pin_refusal(runtime.swap_kernel_pin(operator, Some(&unknown), "refused"));
    let same = runtime.swap_kernel_pin(operator, Some(of_m), "again");
    assert_eq!(same, Ok(Some(of_m.clone())));
    assert_eq!(changes(&runtime), after);

    runtime
        .swap_kernel_pin(operator, None, "built-in only")
        .expect("unpins");
    assert_eq!(changes(&runtime), change(Some(of_m), None, "built-in only"));
}

/// Another Provider for the same architecture.
struct SecondProvider(ScriptedProvider);

const SECOND_PROVIDER: &str = "magnetar:provider/second";

impl Provider for SecondProvider {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata::new(SECOND_PROVIDER, "1", "test", "second")
    }
    fn register(&self, _: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        Some(&self.0)
    }
}

/// Delivers a kernel to the Reference CPU for [`ARCHITECTURE`], and asserts
/// that a gain measured on another target does not promote it, for `reason`.
fn assert_not_promoted_from(
    runtime: &mut Runtime,
    provider: &str,
    architecture: &str,
    reason: KernelPromotionError,
) {
    let kernel = delivery("elsewhere").deliver(runtime).expect("delivered");
    let operator = &kernel.operator;
    let device = DeviceTarget::Accelerator {
        architecture: architecture.into(),
    };
    let target = HardwareTarget::new(provider, device, 1).expect("target");
    let windows = ObservationWindows::new(10, 20).expect("windows");
    runtime
        .start_kernel_promotions(
            operator,
            target.clone(),
            PromotionPolicy::default()
                .with_qualified_workloads(["decode"])
                .expect("policy"),
            windows,
        )
        .expect("starts");
    let generation = |runtime: &mut Runtime, bundle| {
        runtime
            .kernel_generation(operator, bundle)
            .expect("known generation")
    };
    let evidence = AbEvidence {
        evidence_id: "gain".into(),
        target,
        workload_id: "decode".into(),
        candidate: generation(runtime, Some(kernel.record.identity())),
        incumbent: generation(runtime, None),
        interleaved: true,
        candidate_runs: 5,
        incumbent_runs: 5,
        gain_permille: 110,
        gain_lower_bound_permille: 80,
        quality_canary_passed: true,
        guards: GuardSet::default(),
        candidate_peak_memory_bytes: 1,
        candidate_p95_latency_us: 1,
        free_device_memory_bytes: 1 << 30,
        loaded_memory_bytes: 0,
    };

    assert_eq!(
        runtime.submit_kernel_evidence(operator, evidence, false),
        Err(reason.clone())
    );
    assert!(!runtime.kernel_registry().is_pinned(&kernel.kernel));
    let report = runtime.kernel_promotion_report(operator).expect("started");
    assert!(report.bundle.is_none() && report.decisions.is_empty());
    let budget = CampaignBudget::new(1, 1, 1, 1).expect("budget");
    let config = CampaignConfig::new(1, 0, 1, false).expect("config");
    let bundle = kernel.record.identity().clone();
    assert_eq!(
        runtime.start_tuning_campaign(operator, vec![bundle.clone()], budget, config),
        Err(TuningCampaignError::ElsewhereCandidate {
            bundle: Box::new(bundle),
            reason: Box::new(reason),
        })
    );
    assert_eq!(runtime.tuning_campaign_report(operator), None);
}

#[test]
fn a_bundle_of_another_provider_is_not_promoted_on_the_target() {
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(ScriptedProvider::new()))
        .register_provider(Arc::new(SecondProvider(ScriptedProvider::new())))
        .config(config())
        .build()
        .expect("runtime builds");
    let reason = KernelPromotionError::OtherProvider {
        provider: REFERENCE_CPU_PROVIDER_NAME.into(),
    };
    assert_not_promoted_from(&mut runtime, SECOND_PROVIDER, ARCHITECTURE, reason);
}

/// One Provider, two Devices of different architectures.
#[test]
fn a_bundle_for_another_architecture_is_not_promoted_on_the_target() {
    let provider = ScriptedProvider {
        second_device: Some("sm_80"),
        ..ScriptedProvider::new()
    };
    let (mut runtime, _) = runtime_with(provider, config());
    let reason = KernelPromotionError::OtherArchitecture {
        architecture: ARCHITECTURE.into(),
    };
    assert_not_promoted_from(&mut runtime, REFERENCE_CPU_PROVIDER_NAME, "sm_80", reason);
}

/// Promotions start on what the Provider reports of its Device, and on the
/// caller's word where it reports nothing.
#[test]
fn a_target_is_the_hardware_the_provider_reports() {
    let cpu = |features: &[&str]| DeviceTarget::Cpu {
        model: ARCHITECTURE.into(),
        features: features.iter().map(|name| (*name).to_owned()).collect(),
    };
    let accelerator = DeviceTarget::Accelerator {
        architecture: ARCHITECTURE.into(),
    };
    let start = |reported: Option<(DeviceTarget, u32)>, target: (DeviceTarget, u32)| {
        let provider = ScriptedProvider {
            hardware: reported.map(|(device, driver_major)| HardwareIdentity {
                device,
                driver_major,
            }),
            ..ScriptedProvider::new()
        };
        let (mut runtime, _) = runtime_with(provider, config());
        let target =
            HardwareTarget::new(REFERENCE_CPU_PROVIDER_NAME, target.0, target.1).expect("target");
        let started = runtime.start_kernel_promotions(
            &matmul().id.operator,
            target.clone(),
            PromotionPolicy::default(),
            ObservationWindows::new(10, 20).expect("windows"),
        );
        let found = runtime.hardware_target(REFERENCE_CPU_PROVIDER_NAME, device().id());
        (started, found, target)
    };

    for (device, driver) in [(accelerator.clone(), 13), (cpu(&["avx2", "fma"]), 1)] {
        let identity = (device, driver);
        let (started, found, target) = start(Some(identity.clone()), identity);
        assert_eq!((started, found), (Ok(()), Ok(target)));
    }
    let (started, found, _) = start(None, (accelerator.clone(), 12));
    assert_eq!(started, Ok(()));
    assert_eq!(found, Err(KernelPromotionError::UnreportedHardware));

    for (reported, claimed) in [
        ((accelerator.clone(), 13), (accelerator.clone(), 12)),
        ((cpu(&["avx2"]), 1), (cpu(&["avx2", "fma"]), 1)),
        ((cpu(&[]), 1), (accelerator.clone(), 1)),
    ] {
        let (started, found, target) = start(Some(reported), claimed);
        let refused = KernelPromotionError::OtherHardware {
            target: target.key(),
            reported: vec![found.expect("reported").key()],
        };
        assert_eq!(started, Err(refused));
    }
    // A report that is no target is an error, not the caller's word.
    let (started, _, _) = start(Some((accelerator.clone(), 0)), (accelerator, 1));
    assert_eq!(
        started,
        Err(KernelPromotionError::Controller(
            TuningPromotionError::ZeroDriverMajor
        ))
    );

    let (runtime, _) = runtime(config());
    assert_eq!(
        runtime.hardware_target("magnetar:provider/absent", device().id()),
        Err(KernelPromotionError::UnknownProvider {
            provider: "magnetar:provider/absent".into()
        })
    );
}

/// A Device of the architecture that reports nothing.
const SILENT_DEVICE: &str = "cpu:2";

/// A [`ScriptedProvider`] with two more Devices of its architecture: the
/// second (`SECOND_DEVICE`) reports driver 12, the third reports nothing.
struct SeveralDevices {
    inner: ScriptedProvider,
}

impl Provider for SeveralDevices {
    fn metadata(&self) -> ProviderMetadata {
        self.inner.metadata()
    }
    fn register(&self, registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        self.inner.register(registry)
    }
    fn health(&self) -> ProviderHealth {
        self.inner.health()
    }
    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        self.inner.status_snapshot()
    }
    fn devices(&self) -> Vec<Arc<dyn Device>> {
        let mut devices = self.inner.devices();
        for id in [SECOND_DEVICE, SILENT_DEVICE] {
            devices.push(Arc::new(DeviceDescriptor::new(DeviceMetadata::new(
                DeviceId::new(id),
                "sibling",
                DeviceType::Cpu,
                REFERENCE_CPU_PROVIDER_NAME,
            ))));
        }
        devices
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        self.inner.kernel_advertisements()
    }
    fn initialize(&self) -> Result<(), ProviderError> {
        self.inner.initialize()
    }
    fn shutdown(&self) -> Result<(), ProviderError> {
        self.inner.shutdown()
    }
    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.inner.execution_api()
    }
    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        Some(self)
    }
    fn hardware_identity(&self, device: &DeviceId) -> Option<HardwareIdentity> {
        match device.as_str() {
            SECOND_DEVICE => Some(HardwareIdentity {
                device: DeviceTarget::Accelerator {
                    architecture: ARCHITECTURE.into(),
                },
                driver_major: 12,
            }),
            SILENT_DEVICE => None,
            _ => self.inner.hardware_identity(device),
        }
    }
}

impl ProviderKernelPreparationApi for SeveralDevices {
    fn capability(&self) -> KernelPreparationCapability {
        KernelPreparationCapability {
            targets: self
                .devices()
                .iter()
                .map(|device| KernelPreparationTarget {
                    device: DeviceBinding::new(device.id().clone()),
                    format: KernelArtifactFormat::new("nvidia", "cubin"),
                    architecture: ARCHITECTURE.to_owned(),
                    limits: CudaLaunchLimits::default(),
                })
                .collect(),
        }
    }

    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError> {
        self.inner.prepare(request)
    }

    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError> {
        self.inner.release(id)
    }
}

#[test]
fn a_target_is_one_of_several_devices_of_one_architecture() {
    let accelerator = || DeviceTarget::Accelerator {
        architecture: ARCHITECTURE.into(),
    };
    let target = |driver: u32| {
        HardwareTarget::new(REFERENCE_CPU_PROVIDER_NAME, accelerator(), driver).expect("target")
    };
    // A fresh runtime per start: one operator starts once.
    let fresh = || {
        let inner = ScriptedProvider {
            hardware: Some(HardwareIdentity {
                device: accelerator(),
                driver_major: 13,
            }),
            ..ScriptedProvider::new()
        };
        Runtime::builder()
            .register_provider(Arc::new(SeveralDevices { inner }))
            .config(config())
            .build()
            .expect("runtime builds")
    };
    let start = |driver: u32| {
        fresh().start_kernel_promotions(
            &matmul().id.operator,
            target(driver),
            PromotionPolicy::default(),
            ObservationWindows::new(10, 20).expect("windows"),
        )
    };

    let runtime = fresh();
    let found = |device: &DeviceId| runtime.hardware_target(REFERENCE_CPU_PROVIDER_NAME, device);
    assert_eq!(found(device().id()), Ok(target(13)));
    assert_eq!(found(&DeviceId::new(SECOND_DEVICE)), Ok(target(12)));
    assert_eq!(
        found(&DeviceId::new(SILENT_DEVICE)),
        Err(KernelPromotionError::UnreportedHardware)
    );

    // Either reporting Device's target starts; the silent Device does not
    // make the start fail.
    assert_eq!(start(13), Ok(()));
    assert_eq!(start(12), Ok(()));
    // A third driver is refused, and both reports are named, in device order.
    assert_eq!(
        start(11),
        Err(KernelPromotionError::OtherHardware {
            target: target(11).key(),
            reported: vec![target(13).key(), target(12).key()],
        })
    );
}

#[test]
fn a_refused_swap_changes_nothing() {
    let mut kept = delivery("swap-kept");
    let revoked = delivery("swap-revoked");
    let absent = delivery("swap-absent");
    let (mut runtime, _) = runtime(pinning(&kept));
    let n = kept.deliver(&mut runtime).expect("delivered");
    let m = revoked.deliver(&mut runtime).expect("delivered");
    let other = OperatorId::magnetar("silu-mul", 1, crate::OperatorFamily::Activation);
    let digest = revoked.descriptor.manifest_digest.clone();
    kept.trust = kept.trust.revoke_manifest_digest(&digest);
    assert_eq!(runtime.revoke_delivered_kernels(&kept.trust).len(), 1);
    let revision = runtime.kernel_registry().revision();

    let identity = |delivery: &Delivery| delivery.identity.clone();
    for (operator, bundle, reason) in [
        (
            &n.operator,
            identity(&absent),
            KernelPinRefusalReason::Absent,
        ),
        (
            &n.operator,
            m.record.identity().clone(),
            KernelPinRefusalReason::Revoked,
        ),
        (
            &other,
            n.record.identity().clone(),
            KernelPinRefusalReason::OtherOperator,
        ),
    ] {
        let refusal = pin_refusal(runtime.swap_kernel_pin(operator, Some(&bundle), "test"));
        assert_eq!(refusal.reason, reason);
        assert_eq!((&refusal.operator, &refusal.bundle), (operator, &bundle));
    }
    assert_eq!(runtime.kernel_registry().revision(), revision);
    // A kernel the registry no longer accepts.
    let provider = n.provider.clone();
    runtime
        .kernel_registry_mut()
        .invalidate_provider(&provider, "test");
    let invalidated = runtime.kernel_registry().revision();
    let refusal =
        pin_refusal(runtime.swap_kernel_pin(&n.operator, Some(n.record.identity()), "test"));
    assert!(matches!(
        refusal.reason,
        KernelPinRefusalReason::NotPrepared(KernelDeliveryError {
            cause: KernelDeliveryCause::Registry(_),
            ..
        })
    ));

    assert_eq!(runtime.kernel_registry().revision(), invalidated);
    assert!(runtime.kernel_registry().is_pinned(&n.kernel));
    assert!(runtime.kernel_pin_refusals().next().is_none());
}

/// Source guard: the delivery path holds no file write. It covers
/// `kernel_delivery.rs` and the validation it calls, the body of
/// `validate_kernel_exchange_archive`. `extract_kernel_exchange_archive`
/// writes entries as it reads them and is outside this guard.
#[test]
fn a_delivered_archive_is_never_written_to_disk() {
    const FILE_APIS: [&str; 7] = [
        "std::fs",
        "fs::",
        "File::create",
        "File::options",
        "OpenOptions",
        "tempfile",
        "tempdir",
    ];
    let delivery = include_str!("../kernel_delivery.rs");
    let manifest = include_str!("../../../magnetar-kernel/src/kernel_artifact_manifest.rs");
    let start = manifest
        .find("pub fn validate_kernel_exchange_archive(")
        .expect("the validation is in the manifest module");
    let body = &manifest[start..];
    // The function's closing brace is the first one at column 0.
    let validate = &body[..body.find("\n}\n").expect("the function ends") + 2];
    for (name, source) in [
        ("kernel_delivery.rs", delivery),
        ("validate_kernel_exchange_archive", validate),
    ] {
        for api in FILE_APIS {
            assert!(
                !source.contains(api),
                "{name} must not touch the disk: found `{api}`"
            );
        }
    }
}

#[test]
fn a_served_manifest_with_another_digest_than_the_declared_one_is_refused() {
    // The source serves another bundle whole, and that bundle is signed,
    // evidenced and trusted: only the declared digest is wrong, so the refusal
    // is the digest check's and nothing else.
    let served = delivery("served");
    let mut declared = delivery("declared");
    declared.source.bytes = served.source.bytes.clone();
    declared.descriptor.declared_size = served.source.bytes.len() as u64;
    declared.signature = served.signature.clone();
    declared.evidence = served.evidence.clone();
    declared.identity = served.identity.clone();
    let error = refused_before_the_provider(config(), &declared, KernelDeliveryStep::Ingestion);
    assert_eq!(
        error.cause,
        KernelDeliveryCause::Refused("the manifest is not the one the source described".into()),
        "{error}"
    );
}

/// Permission is per format: a publisher's `nvidia:cubin` permission does not
/// let the same publisher run another format.
#[test]
fn a_permission_for_one_format_does_not_cover_another() {
    let delivery = delivery_with("shared-object", |manifest| {
        manifest.artifacts[0].blob.format = KernelArtifactFormat::new("cpu", "shared-object");
    });
    refused_before_the_provider(config(), &delivery, KernelDeliveryStep::Permission);
}

#[test]
fn a_trusted_bundle_without_permission_names_the_missing_permission() {
    let mut config = config();
    config.kernel_execution = Default::default();
    let error = refused_before_the_provider(
        config,
        &delivery("named-permission"),
        KernelDeliveryStep::Permission,
    );
    let text = error.to_string();
    assert!(text.contains("no execution permission"), "{text}");
    for name in [REFERENCE_CPU_PROVIDER_NAME, "nvidia:cubin", PUBLISHER] {
        assert!(text.contains(name), "{text}");
    }
}

/// A revoked key, manifest digest or blob stays revoked when the same bundle
/// is delivered again, even though the store it is delivered with no longer
/// lists the revocation. The kernel is not selected again.
#[test]
fn a_revocation_survives_re_import_through_delivery() {
    type Revoke = fn(&Delivery) -> KernelTrustStore;
    let cases: [(&str, Revoke); 3] = [
        ("key", |delivery| {
            let key_id = delivery.signature.as_ref().unwrap().key_id.clone();
            delivery.trust.clone().revoke_key(key_id)
        }),
        ("manifest", |delivery| {
            delivery
                .trust
                .clone()
                .revoke_manifest_digest(&delivery.descriptor.manifest_digest)
        }),
        ("blob", |delivery| {
            delivery
                .trust
                .clone()
                .revoke_manifest_digest(&delivery.blob())
        }),
    ];
    for (case, revoke) in cases {
        let delivery = delivery(case);
        let (mut runtime, script) = runtime(config());
        let kernel = delivery.deliver(&mut runtime).expect("delivered").kernel;
        let revocations = runtime.revoke_delivered_kernels(&revoke(&delivery));
        assert_eq!(revocations.len(), 1, "{case}");

        let error = delivery.deliver(&mut runtime).expect_err(case);
        assert_eq!(
            script.requests.lock().unwrap().len(),
            1,
            "{case}: the Provider prepared the revoked bundle again"
        );
        assert_eq!(error.step, KernelDeliveryStep::Trust, "{case}: {error}");
        assert!(
            runtime.kernel_registry().is_kernel_revoked(&kernel),
            "{case}"
        );
        assert!(
            runtime
                .kernel_registry()
                .selectable_entries()
                .all(|entry| entry.advertisement.id != kernel),
            "{case}: a revoked kernel is selectable again"
        );
    }
}
