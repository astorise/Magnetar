//! The path from a Kernel Artifact Source to a prepared, registered kernel:
//! source, bounded staging, ingestion validation, trust, permission,
//! qualification evidence, target, Provider preparation, registration beside
//! the built-in kernels (`define-kernel-artifact-sources` task 2.4,
//! `prepare-prebuilt-cuda-kernels` section 2).
//!
//! This code decides whether foreign machine code may be loaded, so it denies
//! by default: with an empty [`crate::RuntimeConfig`] nothing is prepared.
//! Eligibility is decided by `KernelDeliveryRecord::advance_prepared` alone.
//!
//! The Provider call is apart from the Runtime, so that preparation never
//! holds it: [`Runtime::begin_kernel_delivery`], then
//! [`KernelPreparationTicket::prepare`], on any thread, then
//! [`Runtime::complete_kernel_delivery`].
//!
//! A prepared kernel changes nothing that runs until it is pinned, by the
//! configuration ([`crate::RuntimeConfig::kernel_pins`]) or by
//! [`Runtime::swap_kernel_pin`].

mod campaign_result;
mod documents;
mod promotion;
mod release;
mod trial;
mod tuning;

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(crate) use trial::TrialPinError;

pub use campaign_result::{
    KERNEL_CAMPAIGN_RESULT_SCHEMA, KernelCampaignRefusal, KernelCampaignResult,
};
pub use documents::{
    KERNEL_QUALIFICATION_EVIDENCE_SCHEMA, KernelDocumentError, kernel_signature_document,
    parse_kernel_signature, parse_qualification_evidence, qualification_evidence_document,
};
pub use promotion::{
    KernelPromotionError, KernelPromotionHold, KernelPromotionReport, KernelPromotionResume,
};
pub use release::{
    KernelPinCause, KernelPinChange, KernelSwapReport, KernelSwapState, KernelSwapStatus,
};

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    sync::Arc,
};

use magnetar_core::artifact_signature::SignatureRecord;

use crate::affinity::{DeviceBinding, ExecutionContextId, ProviderBinding};
use crate::kernel::{
    KernelAdvertisement, KernelId, KernelOperandShapes, KernelOperatorVersionRange,
};
use crate::kernel_artifact::{
    CompiledKernelArtifactId, PreparedKernel, PreparedKernelGeneration, PreparedKernelId,
    PreparedKernelIdAllocator,
};
use crate::kernel_artifact_ingestion::{
    ArtifactSourceAuthority, IngestionDecisionKind, IngestionError, IngestionPipelineContext,
    IngestionTransactionIdAllocator, KernelIngestionPolicy, KernelIngestionTransaction,
    ObservedIngestionSource, evaluate_validated_manifest,
};
use crate::kernel_artifact_manifest::{
    KernelBlobDigest, KernelManifestArtifact, KernelManifestError,
    KernelRuntimeCompatibilityContext, ValidatedKernelManifest, evaluate_target_compatibility,
};
use crate::kernel_artifact_source::{
    KernelArtifactSource, KernelArtifactSourceKind, KernelBundleIdentity, SourceBundleDescriptor,
    SourceError, SourceReadLimits, authorize_source_locator, signed_digest_string,
    stage_bounded_bundle,
};
use crate::kernel_delivery_lifecycle::{
    KernelDeliveryRecord, KernelDeliveryStage, KernelLifecycleError, KernelStageAuthority,
};
use crate::kernel_execution_trust::{
    KernelExecutionPolicy, KernelTrustDecision, KernelTrustOutcome, KernelTrustStore,
    PreparationRefusal, PreparationRequest, preparation_eligibility,
};
use crate::kernel_preparation::{
    KernelPreparationError, KernelPreparationRequest, KernelPreparationTarget,
    artifact_launch_descriptor, specialized_operand_shapes,
};
use crate::kernel_qualification::{
    KernelQualificationEvidence, KernelQualificationRefusal, KernelQualificationSubject,
    verify_kernel_qualification,
};
use crate::kernel_registry::KernelRegistryError;
use crate::operator::OperatorId;
use crate::provider::Provider;
use crate::runtime::Runtime;
use crate::{ComputeDType, LaunchDescriptor, TensorLayoutKind, TensorRole};

use crate::kernel_execution_config::{KernelExecutionConfigError, load_kernel_execution_policy};

/// Ids of delivered Prepared Kernels start here, far from the allocators
/// that count built-in ones from the start.
const PREPARED_ID_BASE: u64 = 1 << 62;

/// The one tensor layout an external kernel is prepared for.
const LAYOUT: TensorLayoutKind = TensorLayoutKind::Contiguous;

/// What the caller hands the Runtime to deliver one bundle. Everything here
/// is checked; nothing here grants anything by itself.
pub struct KernelDeliveryRequest<'a> {
    pub source: &'a dyn KernelArtifactSource,
    pub descriptor: &'a SourceBundleDescriptor,
    pub limits: SourceReadLimits,
    pub trust: &'a KernelTrustStore,
    /// The publisher's signature over the manifest digest
    /// ([`parse_kernel_signature`]).
    pub signature: Option<&'a SignatureRecord>,
    /// Evidence a test bench produced ([`parse_qualification_evidence`]).
    pub evidence: &'a [KernelQualificationEvidence],
    pub operator: OperatorId,
    pub provider: ProviderBinding,
    pub device: DeviceBinding,
}

/// The step of the delivery path that refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelDeliveryStep {
    Source,
    Staging,
    Ingestion,
    Trust,
    Permission,
    Qualification,
    Target,
    Preparation,
    Registration,
}

impl KernelDeliveryStep {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Staging => "staging",
            Self::Ingestion => "ingestion",
            Self::Trust => "trust",
            Self::Permission => "permission",
            Self::Qualification => "qualification",
            Self::Target => "target",
            Self::Preparation => "preparation",
            Self::Registration => "registration",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum KernelDeliveryCause {
    Source(SourceError),
    Manifest(KernelManifestError),
    Ingestion(IngestionError),
    IngestionDecision(IngestionDecisionKind),
    Configuration(KernelExecutionConfigError),
    Eligibility(PreparationRefusal),
    Qualification(KernelQualificationRefusal),
    Preparation(KernelPreparationError),
    Lifecycle(KernelLifecycleError),
    Registry(KernelRegistryError),
    /// A fact about the bundle, the target or the Provider's answer.
    Refused(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelDeliveryError {
    pub step: KernelDeliveryStep,
    pub cause: KernelDeliveryCause,
}

impl fmt::Display for KernelDeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kernel delivery refused at {}: ", self.step.id())?;
        match &self.cause {
            KernelDeliveryCause::Source(error) => write!(f, "{error}"),
            KernelDeliveryCause::Manifest(error) => write!(f, "{error}"),
            KernelDeliveryCause::Ingestion(error) => write!(f, "{error}"),
            KernelDeliveryCause::IngestionDecision(decision) => write!(f, "{decision:?}"),
            KernelDeliveryCause::Configuration(error) => write!(f, "{error}"),
            KernelDeliveryCause::Eligibility(refusal) => write!(f, "{refusal}"),
            KernelDeliveryCause::Qualification(refusal) => write!(f, "{refusal}"),
            KernelDeliveryCause::Preparation(error) => write!(f, "{error:?}"),
            KernelDeliveryCause::Lifecycle(error) => write!(f, "{error}"),
            KernelDeliveryCause::Registry(error) => write!(f, "{error}"),
            KernelDeliveryCause::Refused(reason) => f.write_str(reason),
        }
    }
}

impl Error for KernelDeliveryError {}

fn refuse(step: KernelDeliveryStep, cause: KernelDeliveryCause) -> KernelDeliveryError {
    KernelDeliveryError { step, cause }
}

fn refused(step: KernelDeliveryStep, reason: impl Into<String>) -> KernelDeliveryError {
    refuse(step, KernelDeliveryCause::Refused(reason.into()))
}

/// Why a pin asked for is not in force.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelPinRefusalReason {
    /// No kernel of the bundle has been prepared.
    Absent,
    /// The kernel was revoked after it was prepared.
    Revoked,
    /// The kernel was released once nothing used it: the bundle must be
    /// delivered again.
    Released,
    /// A delivery of the pinned bundle, or its pin, was refused.
    NotPrepared(KernelDeliveryError),
    /// The bundle's kernel serves another operator.
    OtherOperator,
}

/// A pin asked for, which selection goes on without.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelPinRefusal {
    pub operator: OperatorId,
    pub bundle: KernelBundleIdentity,
    pub reason: KernelPinRefusalReason,
}

impl fmt::Display for KernelPinRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "kernel pin of {} to {} refused: ",
            self.operator,
            signed_digest_string(self.bundle.manifest_digest())
        )?;
        match &self.reason {
            KernelPinRefusalReason::Absent => f.write_str("no such kernel is prepared"),
            KernelPinRefusalReason::Revoked => f.write_str("the kernel is revoked"),
            KernelPinRefusalReason::Released => {
                f.write_str("the kernel is released: deliver the bundle again")
            }
            KernelPinRefusalReason::NotPrepared(error) => write!(f, "{error}"),
            KernelPinRefusalReason::OtherOperator => {
                f.write_str("the kernel serves another operator")
            }
        }
    }
}

/// Why [`Runtime::swap_kernel_pin`] changed nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelSwapError {
    BlankReason,
    Refused(KernelPinRefusal),
}

impl fmt::Display for KernelSwapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankReason => f.write_str("the reason of the swap is blank"),
            Self::Refused(refusal) => write!(f, "{refusal}"),
        }
    }
}

impl Error for KernelSwapError {}

/// A kernel this Runtime prepared and registered.
#[derive(Clone, Debug)]
pub struct DeliveredKernel {
    pub kernel: KernelId,
    pub operator: OperatorId,
    pub provider: ProviderBinding,
    pub device: DeviceBinding,
    /// The accelerator architecture, or CPU model, it was prepared for.
    pub architecture: String,
    /// Stops at `Prepared`: `Benchmarked` and `Ready` need benchmark
    /// evidence.
    pub record: KernelDeliveryRecord,
    pub revoked: bool,
    /// A kernel never pinned is not released merely for being unpinned.
    was_pinned: bool,
    format: String,
    signature: Option<SignatureRecord>,
    /// The Provider's handle, until it is released.
    handle: Option<PreparedKernelId>,
}

/// What revoking a delivered kernel did.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelRevocation {
    pub kernel: KernelId,
    /// Why the Provider still holds it, if it does. The next re-evaluation
    /// tries again.
    pub release_error: Option<KernelPreparationError>,
}

#[derive(Default)]
pub(crate) struct KernelDeliveryState {
    delivered: BTreeMap<String, DeliveredKernel>,
    /// The bundle asked for each operator: the configuration's, until a swap.
    pins: BTreeMap<OperatorId, KernelBundleIdentity>,
    pin_refusals: BTreeMap<OperatorId, KernelPinRefusal>,
    /// Manifest digests revoked while this Runtime ran: a later store that
    /// forgets a revocation does not bring the bundle back.
    revoked_manifests: BTreeSet<KernelBlobDigest>,
    /// The bundle each operator's last swap replaced, kept to swap back to.
    rollback: BTreeMap<OperatorId, KernelBundleIdentity>,
    last_changes: BTreeMap<OperatorId, KernelPinChange>,
    /// The bundles of each operator numbered as generations, from 1, in the
    /// order first asked for. A number outlives its kernel.
    generations: BTreeMap<OperatorId, Vec<KernelBundleIdentity>>,
    promotions: BTreeMap<OperatorId, promotion::OperatorPromotion>,
    /// Digests of the signed campaign results that promoted a candidate. A
    /// result in the set is refused as a replay. Only promotions are kept: a
    /// result that waits for an operator or is rejected changes nothing.
    promoted_results: BTreeSet<KernelBlobDigest>,
    /// Whether a kernel or an old set of pins may be waiting for release.
    release_pending: bool,
    /// A kernel trial is running one of its arms: nothing is released.
    trial_step: bool,
    /// The pinned kernels dispatched, while a trial's warm-up counts them.
    trial_dispatched: Option<BTreeSet<KernelId>>,
    counters: release::Counters,
    prepared_ids: Option<PreparedKernelIdAllocator>,
    transactions: IngestionTransactionIdAllocator,
}

impl KernelDeliveryState {
    /// Every configured pin starts refused: nothing is prepared yet.
    pub(crate) fn new(pins: &BTreeMap<OperatorId, KernelBundleIdentity>) -> Self {
        Self {
            pins: pins.clone(),
            pin_refusals: pins
                .iter()
                .map(|(operator, bundle)| {
                    let refusal = KernelPinRefusal {
                        operator: operator.clone(),
                        bundle: bundle.clone(),
                        reason: KernelPinRefusalReason::Absent,
                    };
                    (operator.clone(), refusal)
                })
                .collect(),
            ..Self::default()
        }
    }
}

/// The longest swap reason kept; a longer one is cut at a character boundary.
pub const KERNEL_SWAP_REASON_MAX_BYTES: usize = 256;

fn kept_reason(reason: &str) -> String {
    let mut end = reason.len().min(KERNEL_SWAP_REASON_MAX_BYTES);
    while !reason.is_char_boundary(end) {
        end -= 1;
    }
    reason[..end].to_owned()
}

/// Why the Provider still holds `id`, or why it cannot be asked: a missing
/// Provider or a Provider without the preparation API is a refusal, so the
/// kernel is not counted as released and the next drain asks again.
fn release_handle(
    provider: Option<&Arc<dyn Provider>>,
    id: &PreparedKernelId,
) -> Option<KernelPreparationError> {
    let Some(provider) = provider else {
        return Some(KernelPreparationError::ProviderFailure(format!(
            "no Provider to release {id}"
        )));
    };
    let Some(api) = provider.kernel_preparation_api() else {
        return Some(KernelPreparationError::ProviderFailure(format!(
            "the Provider cannot release {id}"
        )));
    };
    api.release(id).err()
}

/// The Provider's preparation, released unless the Runtime keeps it.
struct PreparedGuard {
    provider: Arc<dyn Provider>,
    id: PreparedKernelId,
    armed: bool,
}

impl Drop for PreparedGuard {
    fn drop(&mut self) {
        if self.armed
            && let Some(api) = self.provider.kernel_preparation_api()
        {
            // Nothing dispatched this kernel: it was never registered.
            let _ = api.release(&self.id);
        }
    }
}

/// What both halves of a delivery carry to registration.
struct Admitted {
    runtime: ExecutionContextId,
    bundle: KernelBundleIdentity,
    manifest_digest: KernelBlobDigest,
    blob: KernelBlobDigest,
    format: String,
    operator: OperatorId,
    provider_binding: ProviderBinding,
    device: DeviceBinding,
    architecture: String,
    dtype: ComputeDType,
    shapes: KernelOperandShapes,
    signature: Option<SignatureRecord>,
    /// At `Qualified`.
    record: KernelDeliveryRecord,
}

/// An admitted bundle, ready for the Provider. It owns its staged bytes and
/// borrows nothing from the Runtime; dropping it discards them.
pub struct KernelPreparationTicket {
    admitted: Admitted,
    provider: Arc<dyn Provider>,
    request: KernelPreparationRequest,
}

impl KernelPreparationTicket {
    /// Asks the Provider to prepare. Cold path: it may take as long as the
    /// Provider takes.
    pub fn prepare(self) -> Result<PreparedKernelDelivery, KernelDeliveryError> {
        let api = self.provider.kernel_preparation_api().ok_or_else(|| {
            refused(
                KernelDeliveryStep::Preparation,
                "the Provider no longer prepares kernels",
            )
        })?;
        let handle = api.prepare(self.request).map_err(|error| {
            refuse(
                KernelDeliveryStep::Preparation,
                KernelDeliveryCause::Preparation(error),
            )
        })?;
        Ok(PreparedKernelDelivery {
            admitted: self.admitted,
            advertisement: handle.advertisement,
            guard: PreparedGuard {
                provider: self.provider,
                id: handle.id,
                armed: true,
            },
        })
    }
}

/// A prepared kernel not yet registered. Dropping it releases it.
pub struct PreparedKernelDelivery {
    admitted: Admitted,
    advertisement: KernelAdvertisement,
    guard: PreparedGuard,
}

/// Trust, with a revoked blob counting as a revoked bundle.
fn evaluate_trust(
    store: &KernelTrustStore,
    manifest: &KernelBlobDigest,
    blobs: &BTreeSet<&KernelBlobDigest>,
    signature: Option<&SignatureRecord>,
) -> KernelTrustDecision {
    let mut decision = store.evaluate(manifest, signature);
    if blobs.iter().any(|blob| {
        store
            .revoked_manifest_digests
            .contains(&signed_digest_string(blob))
    }) {
        decision.outcome = KernelTrustOutcome::Revoked;
        decision.publisher = None;
        decision.reason = "blob digest revoked".into();
    }
    decision
}

fn eligibility_step(refusal: &PreparationRefusal) -> KernelDeliveryStep {
    match refusal {
        PreparationRefusal::Untrusted { .. } | PreparationRefusal::RevokedOrQuarantined => {
            KernelDeliveryStep::Trust
        }
        PreparationRefusal::NoPublisherToPermit | PreparationRefusal::PermissionMissing { .. } => {
            KernelDeliveryStep::Permission
        }
        PreparationRefusal::NotQualified => KernelDeliveryStep::Qualification,
        PreparationRefusal::TargetIncompatible => KernelDeliveryStep::Target,
    }
}

/// Whether `artifact` implements `operator` and nothing else.
fn implements(artifact: &KernelManifestArtifact, operator: &OperatorId) -> bool {
    artifact.semantic_binding.as_ref().is_some_and(|binding| {
        binding.operators.len() == 1
            && &binding.operators[0] == operator
            && binding.is_version_compatible(operator.version())
    })
}

/// The one artifact to prepare: the one the Provider can load, or the only
/// one there is, so that the refusal names what is wrong with it.
fn choose_artifact<'a>(
    validated: &'a ValidatedKernelManifest,
    operator: &OperatorId,
    targets: &[KernelPreparationTarget],
) -> Result<&'a KernelManifestArtifact, KernelDeliveryError> {
    let candidates: Vec<_> = validated
        .manifest
        .artifacts
        .iter()
        .filter(|artifact| implements(artifact, operator))
        .collect();
    let loadable: Vec<_> = candidates
        .iter()
        .filter(|artifact| matching_target(artifact, targets).is_some())
        .collect();
    match (loadable.as_slice(), candidates.as_slice()) {
        ([artifact], _) => Ok(**artifact),
        ([], [artifact]) => Ok(*artifact),
        _ => Err(refused(
            KernelDeliveryStep::Target,
            "the bundle does not hold exactly one artifact for this operator and target",
        )),
    }
}

fn matching_target<'a>(
    artifact: &KernelManifestArtifact,
    targets: &'a [KernelPreparationTarget],
) -> Option<&'a KernelPreparationTarget> {
    targets.iter().find(|target| {
        target.format == artifact.blob.format
            && artifact.target.architecture.as_deref() == Some(target.architecture.as_str())
    })
}

/// What the Runtime verifies of an artifact against a target. A constraint it
/// cannot verify refuses the artifact.
fn check_target(
    validated: &ValidatedKernelManifest,
    artifact: &KernelManifestArtifact,
    targets: &[KernelPreparationTarget],
    provider: &str,
) -> Result<(LaunchDescriptor, String), String> {
    let target = matching_target(artifact, targets)
        .ok_or("the Provider loads no such format and architecture on this Device")?;
    let constraints = &artifact.target;
    if constraints.device_type.is_some()
        || constraints.hardware_vendor.is_some()
        || constraints.execution_environment.is_some()
        || !constraints.device_features.is_empty()
        || !constraints.runtime_driver_compatibility.is_empty()
        || !constraints.memory_classes.is_empty()
        || !artifact.specialization.device_features.is_empty()
    {
        return Err("the artifact declares a target constraint the Runtime cannot verify".into());
    }
    if artifact.specialization.quantization_profile.is_some() || !artifact.dependencies.is_empty() {
        return Err("quantized artifacts and artifact dependencies are not prepared".into());
    }
    evaluate_target_compatibility(
        constraints,
        &KernelRuntimeCompatibilityContext {
            provider_id: Some(provider.to_owned()),
            architecture: Some(target.architecture.clone()),
            ..Default::default()
        },
    )
    .map_err(|error| error.to_string())?;
    let launch = artifact_launch_descriptor(&validated.manifest, artifact, target)
        .map_err(|error| error.to_string())?;
    Ok((launch, target.architecture.clone()))
}

fn specialization_dtype(artifact: &KernelManifestArtifact) -> Option<ComputeDType> {
    match artifact.specialization.dtype.as_deref() {
        Some("f32") => Some(ComputeDType::Float32),
        Some("bf16") => Some(ComputeDType::BrainFloat16),
        _ => None,
    }
}

/// The advertisement a Provider returned is untrusted: it must claim exactly
/// what was asked, under a name no other kernel has.
fn check_advertisement(
    advertisement: &KernelAdvertisement,
    admitted: &Admitted,
) -> Result<(), &'static str> {
    let id = &advertisement.id;
    let blob = signed_digest_string(&admitted.blob);
    if id.name.trim().is_empty() {
        return Err("the kernel has no name");
    }
    if id.provider != admitted.provider_binding {
        return Err("the kernel names another Provider");
    }
    if id.operator != admitted.operator
        || advertisement.implemented_operator != admitted.operator
        || id.operator_versions != KernelOperatorVersionRange::exact(admitted.operator.version())
    {
        return Err("the kernel claims another operator or operator version");
    }
    if advertisement.devices.len() != 1 || !advertisement.devices.contains(&admitted.device) {
        return Err("the kernel claims another Device");
    }
    let Some(artifact) = &advertisement.artifact else {
        return Err("the kernel is not bound to its artifact");
    };
    if artifact.compiled_artifact != CompiledKernelArtifactId::from_digest(blob.clone())
        || artifact.build_fingerprint != Some(admitted.bundle.key())
        || artifact.source_artifact.is_some()
        || id
            .build_fingerprint
            .as_ref()
            .is_some_and(|fingerprint| *fingerprint != blob)
    {
        return Err("the kernel is bound to another artifact");
    }
    if id.conformance_profile.is_some() || advertisement.fusion.is_some() {
        return Err("a prepared kernel claims no conformance profile and no fusion");
    }
    Ok(())
}

/// Holds the kernel to what its artifact was admitted and qualified for,
/// whatever wider use the Provider advertises: selection then leaves every
/// other request to the built-in kernel.
fn narrow_to_specialization(
    advertisement: &mut KernelAdvertisement,
    admitted: &Admitted,
) -> Result<(), &'static str> {
    let roles = [TensorRole::Input, TensorRole::Output];
    if roles.iter().any(|role| {
        advertisement
            .supported_dtypes
            .get(role)
            .is_some_and(|dtypes| !dtypes.is_empty() && !dtypes.contains(&admitted.dtype))
    }) {
        return Err("the kernel does not claim the dtype it was built for");
    }
    if !advertisement.supported_layouts.is_empty()
        && !advertisement.supported_layouts.contains(&LAYOUT)
    {
        return Err("the kernel does not claim the layout it was built for");
    }
    advertisement.supported_dtypes = roles
        .map(|role| (role, BTreeSet::from([admitted.dtype])))
        .into();
    advertisement.supported_layouts = BTreeSet::from([LAYOUT]);
    advertisement.shape.rank = None;
    advertisement.shape.static_dimensions.clear();
    advertisement.shape.operands = Some(admitted.shapes.clone());
    Ok(())
}

impl Runtime {
    /// Delivers one bundle from its source to a registered kernel. Blocks in
    /// the Provider; use the two halves to prepare off this thread.
    pub fn deliver_kernel(
        &mut self,
        request: &KernelDeliveryRequest<'_>,
        clock: &mut dyn FnMut() -> u64,
    ) -> Result<DeliveredKernel, KernelDeliveryError> {
        let prepared = self.begin_kernel_delivery(request, clock)?.prepare();
        match prepared {
            Ok(prepared) => self.complete_kernel_delivery(prepared, request.trust),
            Err(error) => {
                self.record_pin_refusal(
                    &request.operator,
                    &request.descriptor.manifest_digest,
                    &error,
                );
                Err(error)
            }
        }
    }

    /// Every check that comes before the Provider. A refusal leaves nothing
    /// staged, prepared or registered.
    pub fn begin_kernel_delivery(
        &mut self,
        request: &KernelDeliveryRequest<'_>,
        clock: &mut dyn FnMut() -> u64,
    ) -> Result<KernelPreparationTicket, KernelDeliveryError> {
        self.admit_kernel(request, clock).inspect_err(|error| {
            self.record_pin_refusal(
                &request.operator,
                &request.descriptor.manifest_digest,
                error,
            );
        })
    }

    /// What the operator's configuration lets a local or OCI source read.
    pub(crate) fn kernel_source_authority(&self) -> ArtifactSourceAuthority {
        ArtifactSourceAuthority {
            authorized_prefixes: self
                .runtime_config()
                .kernel_sources
                .iter()
                .filter(|prefix| !prefix.is_empty())
                .cloned()
                .collect(),
            ..Default::default()
        }
    }

    fn admit_kernel(
        &mut self,
        request: &KernelDeliveryRequest<'_>,
        clock: &mut dyn FnMut() -> u64,
    ) -> Result<KernelPreparationTicket, KernelDeliveryError> {
        use KernelDeliveryStep as Step;

        let source = request.source;
        let authority = self.kernel_source_authority();
        authorize_source_locator(source.kind(), source.locator(), &authority)
            .map_err(|error| refuse(Step::Source, KernelDeliveryCause::Source(error)))?;
        let observed = match source.kind() {
            KernelArtifactSourceKind::ComponentServed => ObservedIngestionSource::ComponentServed {
                component_digest: source.locator().to_owned(),
            },
            KernelArtifactSourceKind::LocalPath => ObservedIngestionSource::DeploymentPackage,
            KernelArtifactSourceKind::OciLocator | KernelArtifactSourceKind::Cache => {
                ObservedIngestionSource::ExternalArtifactSource
            }
        };
        let policy = KernelIngestionPolicy::production_default("runtime-kernel-delivery");
        let mut transaction = KernelIngestionTransaction::new(
            self.kernel_delivery.transactions.allocate(),
            observed,
            policy.version.clone(),
            Default::default(),
        );
        // The staged bytes live in this frame only.
        let staged = stage_bounded_bundle(
            &mut transaction,
            source,
            request.descriptor,
            &request.limits,
            clock,
        )
        .map_err(|error| refuse(Step::Staging, KernelDeliveryCause::Source(error)))?;
        transaction
            .mark_validating()
            .map_err(|error| refuse(Step::Ingestion, KernelDeliveryCause::Ingestion(error)))?;
        let mut contents = validate_archive(&staged.bytes, &request.limits, &transaction)?;
        if contents.validated.digest != request.descriptor.manifest_digest {
            return Err(refused(
                Step::Ingestion,
                "the manifest is not the one the source described",
            ));
        }
        let validated = contents.validated.clone();
        let bundle = KernelBundleIdentity::from_manifest(&validated.manifest);

        let trust = evaluate_trust(
            request.trust,
            &validated.digest,
            &bundle.blob_digests().collect(),
            request.signature,
        );
        // What this store now revokes stops serving even if its delivery was
        // accepted: the same bundle, or anything its revoked key signed.
        if trust.outcome == KernelTrustOutcome::Revoked {
            let permissions = self.execution_policy()?;
            self.revoke_ineligible(request.trust, &permissions, |delivered| {
                delivered.record.identity().manifest_digest() == &validated.digest
                    || delivered
                        .signature
                        .as_ref()
                        .zip(trust.key_id.as_ref())
                        .is_some_and(|(signature, key)| signature.key_id.eq_ignore_ascii_case(key))
            });
        }

        let provider_name = request.provider.as_str();
        let provider = self.providers().provider_arc(provider_name).filter(|_| {
            self.providers()
                .registry()
                .devices_for_provider(provider_name)
                .any(|device| DeviceBinding::new(device.id().clone()) == request.device)
        });
        let targets: Vec<KernelPreparationTarget> = provider
            .as_ref()
            .and_then(|provider| provider.kernel_preparation_api())
            .map(|api| api.capability().targets)
            .unwrap_or_default()
            .into_iter()
            .filter(|target| target.device == request.device)
            .collect();
        let artifact = choose_artifact(&validated, &request.operator, &targets)?;
        // The launch descriptor belongs to the manifest: artifacts of one
        // format that do not all implement the same thing cannot share it.
        if validated.manifest.artifacts.iter().any(|other| {
            other.blob.format == artifact.blob.format
                && (other.semantic_binding != artifact.semantic_binding
                    || other.specialization != artifact.specialization)
        }) {
            return Err(refused(
                Step::Target,
                "one launch descriptor cannot serve the bundle's differing artifacts",
            ));
        }
        let blob = artifact.blob.digest.clone();
        let format = artifact.blob.format.stable_key();

        let permissions = self.execution_policy()?;
        let target = check_target(&validated, artifact, &targets, provider_name);
        let qualification = match (
            &self.runtime_config().kernel_qualification,
            &provider,
            artifact.target.architecture.as_deref(),
            specialization_dtype(artifact),
        ) {
            (Some(requirement), Some(provider), Some(architecture), Some(dtype)) => {
                verify_kernel_qualification(
                    request.evidence,
                    requirement,
                    &KernelQualificationSubject {
                        bundle: &bundle,
                        blob: &blob,
                        operator: &request.operator,
                        architecture,
                        provider: provider_name,
                        provider_version: &provider.metadata().version,
                        dtype,
                        layout: LAYOUT,
                    },
                )
            }
            _ => Err(KernelQualificationRefusal::Missing),
        };

        let eligibility = PreparationRequest {
            provider: provider_name,
            artifact_format: &format,
            qualified: qualification.is_ok(),
            target_compatible: target.is_ok(),
            revoked_or_quarantined: self
                .kernel_delivery
                .revoked_manifests
                .contains(&validated.digest),
        };
        if let Err(refusal) = preparation_eligibility(&trust, &permissions, &eligibility) {
            let step = eligibility_step(&refusal);
            let cause = match (&refusal, qualification, target) {
                (PreparationRefusal::NotQualified, Err(refusal), _) => {
                    KernelDeliveryCause::Qualification(refusal)
                }
                (PreparationRefusal::TargetIncompatible, _, Err(reason)) => {
                    KernelDeliveryCause::Refused(reason)
                }
                _ => KernelDeliveryCause::Eligibility(refusal),
            };
            return Err(refuse(step, cause));
        }
        let (launch, architecture) = target.map_err(|reason| refused(Step::Target, reason))?;
        let (Some(dtype), Some(shapes)) = (
            specialization_dtype(artifact),
            specialized_operand_shapes(&request.operator, &artifact.specialization),
        ) else {
            return Err(refused(
                Step::Target,
                "the specialization does not fix the kernel's dtype and shapes",
            ));
        };
        let provider =
            provider.ok_or_else(|| refused(Step::Target, "no such Provider and Device"))?;

        let outcome = evaluate_validated_manifest(
            &mut transaction,
            contents.validated,
            &IngestionPipelineContext {
                trust_policy_approved: trust.outcome == KernelTrustOutcome::Trusted,
                signed: request.signature.is_some(),
                // The verdict names a publisher only for a signature it verified.
                signature_verified: trust.publisher.is_some(),
                // Not computed here: `preparation_eligibility` above returns
                // `NotQualified` for an unqualified candidate, so reaching this
                // gate means the qualification is current.
                qualification_current: true,
                ..Default::default()
            },
            &policy,
        )
        .map_err(|error| refuse(Step::Ingestion, KernelDeliveryCause::Ingestion(error)))?;
        if outcome.decision != IngestionDecisionKind::Accept {
            return Err(refuse(
                Step::Ingestion,
                KernelDeliveryCause::IngestionDecision(outcome.decision),
            ));
        }

        let mut record = KernelDeliveryRecord::discovered(bundle.clone(), provider_name);
        for (stage, authority) in [
            (KernelDeliveryStage::Staged, KernelStageAuthority::Gateway),
            (
                KernelDeliveryStage::Accepted,
                KernelStageAuthority::IngestionPolicy,
            ),
            (
                KernelDeliveryStage::Qualified,
                KernelStageAuthority::Qualification,
            ),
        ] {
            record
                .advance(stage, authority)
                .map_err(|error| refuse(Step::Ingestion, KernelDeliveryCause::Lifecycle(error)))?;
        }
        // The gate, before the Provider sees a byte. Registration runs it
        // again on the record.
        record
            .clone()
            .advance_prepared(&trust, &permissions, &eligibility)
            .map_err(|error| refuse(Step::Permission, KernelDeliveryCause::Lifecycle(error)))?;

        let bytes = contents
            .blobs
            .remove(&blob)
            .ok_or_else(|| refused(Step::Ingestion, "the bundle does not hold the blob"))?;
        let preparation = KernelPreparationRequest {
            bundle: bundle.clone(),
            blob: blob.clone(),
            bytes,
            format: artifact.blob.format.clone(),
            architecture: architecture.clone(),
            launch,
            semantic: artifact
                .semantic_binding
                .clone()
                .ok_or_else(|| refused(Step::Target, "no semantic binding"))?,
            specialization: artifact.specialization.clone(),
            device: request.device.clone(),
        };
        let capability = provider
            .kernel_preparation_api()
            .map(|api| api.capability())
            .unwrap_or_default();
        preparation
            .check_target(&capability)
            .map_err(|error| refuse(Step::Target, KernelDeliveryCause::Preparation(error)))?;
        Ok(KernelPreparationTicket {
            admitted: Admitted {
                runtime: self.context().id(),
                bundle,
                manifest_digest: validated.digest.clone(),
                blob,
                format,
                operator: request.operator.clone(),
                provider_binding: request.provider.clone(),
                device: request.device.clone(),
                architecture,
                dtype,
                shapes,
                signature: request.signature.cloned(),
                record,
            },
            provider,
            request: preparation,
        })
    }

    /// Registers a prepared kernel under Provider authority as generation 1,
    /// and pins it if the configuration does. Trust is evaluated again: it
    /// may have changed while the Provider worked. A refusal releases the
    /// kernel.
    pub fn complete_kernel_delivery(
        &mut self,
        prepared: PreparedKernelDelivery,
        trust: &KernelTrustStore,
    ) -> Result<DeliveredKernel, KernelDeliveryError> {
        let operator = prepared.admitted.operator.clone();
        let manifest = prepared.admitted.manifest_digest.clone();
        self.register_delivered_kernel(prepared, trust)
            .inspect_err(|error| self.record_pin_refusal(&operator, &manifest, error))
    }

    fn register_delivered_kernel(
        &mut self,
        prepared: PreparedKernelDelivery,
        store: &KernelTrustStore,
    ) -> Result<DeliveredKernel, KernelDeliveryError> {
        use KernelDeliveryStep as Step;
        let PreparedKernelDelivery {
            admitted,
            mut advertisement,
            mut guard,
        } = prepared;
        // A Provider that hands out a live handle twice must not have it
        // released from under the first kernel.
        if self.kernel_delivery.delivered.values().any(|delivered| {
            delivered.provider == admitted.provider_binding && delivered.handle == Some(guard.id)
        }) {
            guard.armed = false;
            return Err(refused(
                Step::Registration,
                "the Provider returned a handle already in use",
            ));
        }
        if admitted.runtime != self.context().id() {
            return Err(refused(
                Step::Registration,
                "another Runtime admitted this kernel",
            ));
        }

        let trust = evaluate_trust(
            store,
            &admitted.manifest_digest,
            &admitted.bundle.blob_digests().collect(),
            admitted.signature.as_ref(),
        );
        let permissions = self.execution_policy()?;
        let mut record = admitted.record.clone();
        record
            .advance_prepared(
                &trust,
                &permissions,
                &PreparationRequest {
                    provider: admitted.provider_binding.as_str(),
                    artifact_format: &admitted.format,
                    qualified: true,
                    target_compatible: true,
                    revoked_or_quarantined: self
                        .kernel_delivery
                        .revoked_manifests
                        .contains(&admitted.manifest_digest),
                },
            )
            .map_err(|error| {
                let step = match &error {
                    KernelLifecycleError::PreparationRefused(refusal) => eligibility_step(refusal),
                    _ => Step::Registration,
                };
                refuse(step, KernelDeliveryCause::Lifecycle(error))
            })?;

        check_advertisement(&advertisement, &admitted)
            .and_then(|()| narrow_to_specialization(&mut advertisement, &admitted))
            .map_err(|reason| refused(Step::Registration, reason))?;
        let name = &advertisement.id.name;
        if self
            .kernel_registry()
            .entries()
            .any(|entry| &entry.advertisement.id.name == name)
            || guard
                .provider
                .kernel_advertisements()
                .iter()
                .any(|built_in| &built_in.id.name == name)
        {
            return Err(refused(
                Step::Registration,
                "the kernel's name is already taken",
            ));
        }

        let kernel = advertisement.id.clone();
        let registry_error =
            |error| refuse(Step::Registration, KernelDeliveryCause::Registry(error));
        let allocator = self
            .kernel_delivery
            .prepared_ids
            .get_or_insert_with(|| PreparedKernelIdAllocator::starting_after(PREPARED_ID_BASE));
        let id = allocator.allocate();
        let mut generation = PreparedKernel::new(
            id,
            kernel.clone(),
            CompiledKernelArtifactId::from_digest(signed_digest_string(&admitted.blob)),
            admitted.provider_binding.clone(),
            admitted.device.clone(),
            PreparedKernelGeneration::new(1),
        );
        generation
            .mark_ready()
            .map_err(|error| refused(Step::Registration, error.to_string()))?;
        let registry = self.kernel_registry_mut();
        registry
            .register_external_advertisement(advertisement)
            .map_err(registry_error)?;
        registry.register_prepared_kernel(generation);
        if let Err(error) = registry.promote_generation(&kernel, id) {
            registry.revoke_kernel(&kernel, "promotion failed");
            return Err(registry_error(error));
        }
        // Before the Runtime keeps the handle: a kernel it cannot pin is
        // released, not left registered with nobody to revoke it.
        if self.kernel_delivery.pins.get(&admitted.operator) == Some(&admitted.bundle) {
            let registry = self.kernel_registry_mut();
            if let Err(error) = registry.pin_kernel(&kernel) {
                registry.revoke_kernel(&kernel, "pinning failed");
                return Err(registry_error(error));
            }
            self.kernel_delivery.pin_refusals.remove(&admitted.operator);
            // The set this one replaced may now be unused.
            self.kernel_delivery.release_pending = true;
        }

        let was_pinned = self.kernel_registry().is_pinned(&kernel);
        let delivered = DeliveredKernel {
            kernel: kernel.clone(),
            operator: admitted.operator.clone(),
            provider: admitted.provider_binding,
            device: admitted.device,
            architecture: admitted.architecture,
            record,
            revoked: false,
            was_pinned,
            format: admitted.format,
            signature: admitted.signature,
            handle: Some(guard.id),
        };
        guard.armed = false;
        self.kernel_delivery
            .delivered
            .insert(kernel.stable_key(), delivered.clone());
        Ok(delivered)
    }

    /// Evaluates every delivered kernel against `trust` again and revokes
    /// those no longer trusted or permitted: they are not selected again,
    /// pinned or not, and the built-in kernels serve.
    pub fn revoke_delivered_kernels(&mut self, trust: &KernelTrustStore) -> Vec<KernelRevocation> {
        let Ok(permissions) = self.execution_policy() else {
            // Unreadable permissions permit nothing.
            return self.revoke_ineligible(trust, &KernelExecutionPolicy::default(), |_| true);
        };
        self.revoke_ineligible(trust, &permissions, |_| true)
    }

    fn revoke_ineligible(
        &mut self,
        store: &KernelTrustStore,
        permissions: &KernelExecutionPolicy,
        concerned: impl Fn(&DeliveredKernel) -> bool,
    ) -> Vec<KernelRevocation> {
        let keys: Vec<String> = self
            .kernel_delivery
            .delivered
            .iter()
            .filter(|(_, delivered)| concerned(delivered))
            .map(|(key, _)| key.clone())
            .collect();
        let mut revocations = Vec::new();
        for key in keys {
            let delivered = &self.kernel_delivery.delivered[&key];
            let identity = delivered.record.identity().clone();
            let trust = evaluate_trust(
                store,
                identity.manifest_digest(),
                &identity.blob_digests().collect(),
                delivered.signature.as_ref(),
            );
            let eligible = preparation_eligibility(
                &trust,
                permissions,
                &PreparationRequest {
                    provider: delivered.provider.as_str(),
                    artifact_format: &delivered.format,
                    qualified: true,
                    target_compatible: true,
                    revoked_or_quarantined: delivered.revoked,
                },
            );
            if eligible.is_ok() || (delivered.revoked && delivered.handle.is_none()) {
                continue;
            }
            let (kernel, operator, handle, first) = (
                delivered.kernel.clone(),
                delivered.operator.clone(),
                delivered.handle,
                !delivered.revoked,
            );
            let provider = self.providers().provider_arc(delivered.provider.as_str());
            if first {
                self.kernel_delivery.counters.revocations += 1;
                self.kernel_delivery.release_pending = true;
                let was_pinned = self.kernel_registry().is_pinned(&kernel);
                let in_flight = self.runtime_config().kernel_revocation_in_flight;
                self.kernel_registry_mut().revoke_kernel_with_policy(
                    &kernel,
                    "no longer trusted or permitted",
                    in_flight,
                );
                self.kernel_delivery
                    .revoked_manifests
                    .insert(identity.manifest_digest().clone());
                if was_pinned {
                    // The built-in kernels serve from here: a pin change.
                    let change = KernelPinChange {
                        operator: operator.clone(),
                        from: Some(identity.clone()),
                        to: None,
                        cause: KernelPinCause::Revocation,
                    };
                    self.kernel_delivery
                        .last_changes
                        .insert(operator.clone(), change);
                    let refusal = KernelPinRefusal {
                        operator: operator.clone(),
                        bundle: identity,
                        reason: KernelPinRefusalReason::Revoked,
                    };
                    self.kernel_delivery.pin_refusals.insert(operator, refusal);
                }
            }
            let release_error = handle.and_then(|id| release_handle(provider.as_ref(), &id));
            if let Some(delivered) = self.kernel_delivery.delivered.get_mut(&key) {
                delivered.revoked = true;
                if release_error.is_none() && delivered.handle.take().is_some() {
                    self.kernel_delivery.counters.releases += 1;
                }
            }
            revocations.push(KernelRevocation {
                kernel,
                release_error,
            });
        }
        revocations
    }

    /// The kernels this Runtime delivered, revoked ones included.
    pub fn delivered_kernels(&self) -> impl Iterator<Item = &DeliveredKernel> {
        self.kernel_delivery.delivered.values()
    }

    /// Pins the delivered kernel of `bundle` for `operator`, or no kernel
    /// with `None`, in one change, and returns the bundle that was pinned:
    /// swapping back to it is the rollback. Only later requests see the
    /// change. The kernel replaced stays prepared until the operator's next
    /// swap or [`Self::end_kernel_rollback`]. [`Self::kernel_swap_report`]
    /// keeps `reason` until the next change, cut to
    /// [`KERNEL_SWAP_REASON_MAX_BYTES`].
    pub fn swap_kernel_pin(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
        reason: &str,
    ) -> Result<Option<KernelBundleIdentity>, KernelSwapError> {
        if reason.trim().is_empty() {
            return Err(KernelSwapError::BlankReason);
        }
        let cause = KernelPinCause::Swap {
            reason: kept_reason(reason),
        };
        self.change_kernel_pin(operator, bundle, cause)
            .map_err(KernelSwapError::Refused)
    }

    fn change_kernel_pin(
        &mut self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
        cause: KernelPinCause,
    ) -> Result<Option<KernelBundleIdentity>, KernelPinRefusal> {
        let (unpin, pin) = self.pin_change(operator, bundle)?;
        let previous = self.pinned_bundle(operator).cloned();
        if let Err(error) = self.kernel_registry_mut().swap_pins(&unpin, &pin) {
            let error = refuse(
                KernelDeliveryStep::Registration,
                KernelDeliveryCause::Registry(error),
            );
            let bundle = bundle.expect("only a pin can be refused");
            return Err(KernelPinRefusal {
                operator: operator.clone(),
                bundle: bundle.clone(),
                reason: KernelPinRefusalReason::NotPrepared(error),
            });
        }
        for delivered in self.kernel_delivery.delivered.values_mut() {
            delivered.was_pinned |= pin.contains(&delivered.kernel);
        }
        self.record_swap(operator, previous.as_ref(), bundle, cause);
        match bundle {
            Some(bundle) => self
                .kernel_delivery
                .pins
                .insert(operator.clone(), bundle.clone()),
            None => self.kernel_delivery.pins.remove(operator),
        };
        self.kernel_delivery.pin_refusals.remove(operator);
        Ok(previous)
    }

    /// The kernels to unpin and to pin so that `bundle` alone serves
    /// `operator`, or why it cannot.
    fn pin_change(
        &self,
        operator: &OperatorId,
        bundle: Option<&KernelBundleIdentity>,
    ) -> Result<(Vec<KernelId>, Vec<KernelId>), KernelPinRefusal> {
        let refusal = |bundle: &KernelBundleIdentity, reason| KernelPinRefusal {
            operator: operator.clone(),
            bundle: bundle.clone(),
            reason,
        };
        let delivered = &self.kernel_delivery.delivered;
        let serves = |kernel: &&DeliveredKernel| kernel.operator == *operator;
        let mut pin = Vec::new();
        if let Some(bundle) = bundle {
            let of_bundle = || {
                delivered
                    .values()
                    .filter(|kernel| kernel.record.identity() == bundle)
            };
            pin = of_bundle()
                .filter(serves)
                .filter(|kernel| !kernel.revoked && kernel.handle.is_some())
                .map(|kernel| kernel.kernel.clone())
                .collect();
            if pin.is_empty() {
                let reason = if of_bundle().any(|kernel| serves(&kernel) && kernel.revoked) {
                    KernelPinRefusalReason::Revoked
                } else if of_bundle().any(|kernel| serves(&kernel)) {
                    KernelPinRefusalReason::Released
                } else if of_bundle().next().is_some() {
                    KernelPinRefusalReason::OtherOperator
                } else {
                    KernelPinRefusalReason::Absent
                };
                return Err(refusal(bundle, reason));
            }
        }
        let unpin = delivered
            .values()
            .filter(serves)
            .map(|kernel| kernel.kernel.clone())
            .collect();
        Ok((unpin, pin))
    }

    /// The delivered bundle that serves `operator`, if one does.
    fn pinned_bundle(&self, operator: &OperatorId) -> Option<&KernelBundleIdentity> {
        let registry = self.kernel_registry();
        self.kernel_delivery
            .delivered
            .values()
            .find(|kernel| kernel.operator == *operator && registry.is_pinned(&kernel.kernel))
            .map(|kernel| kernel.record.identity())
    }

    /// The pins asked for, by the configuration or a swap, that are not in
    /// force, and why.
    pub fn kernel_pin_refusals(&self) -> impl Iterator<Item = &KernelPinRefusal> {
        self.kernel_delivery.pin_refusals.values()
    }

    fn execution_policy(&self) -> Result<KernelExecutionPolicy, KernelDeliveryError> {
        load_kernel_execution_policy(&self.runtime_config().kernel_execution).map_err(|error| {
            refuse(
                KernelDeliveryStep::Permission,
                KernelDeliveryCause::Configuration(error),
            )
        })
    }

    fn record_pin_refusal(
        &mut self,
        operator: &OperatorId,
        manifest: &KernelBlobDigest,
        error: &KernelDeliveryError,
    ) {
        let Some(bundle) = self.kernel_delivery.pins.get(operator).cloned() else {
            return;
        };
        // A pin already in force stays in force.
        if bundle.manifest_digest() != manifest
            || !self.kernel_delivery.pin_refusals.contains_key(operator)
        {
            return;
        }
        let refusal = KernelPinRefusal {
            operator: operator.clone(),
            bundle,
            reason: KernelPinRefusalReason::NotPrepared(error.clone()),
        };
        self.kernel_delivery
            .pin_refusals
            .insert(operator.clone(), refusal);
    }
}

/// Archives are not read on wasm32, so nothing is prepared there.
#[cfg(target_arch = "wasm32")]
fn validate_archive(
    _bytes: &[u8],
    _limits: &SourceReadLimits,
    _transaction: &KernelIngestionTransaction,
) -> Result<ArchiveContents, KernelDeliveryError> {
    Err(refused(
        KernelDeliveryStep::Ingestion,
        "kernel bundle archives are not read on this target",
    ))
}

#[cfg(target_arch = "wasm32")]
struct ArchiveContents {
    validated: ValidatedKernelManifest,
    blobs: BTreeMap<KernelBlobDigest, Arc<[u8]>>,
}

/// Entry cap for a delivered archive: the manifest plus its blobs and any
/// directory entries. It equals `KernelManifestLimits::default().max_artifacts`
/// (256). A bundle with 256 distinct embedded blobs also carries its manifest,
/// so it needs 257 entries and this cap refuses it; the cap is kept as is.
#[cfg(not(target_arch = "wasm32"))]
const KERNEL_ARCHIVE_MAX_ENTRIES: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
fn validate_archive(
    bytes: &[u8],
    limits: &SourceReadLimits,
    transaction: &KernelIngestionTransaction,
) -> Result<crate::kernel_artifact_manifest::KernelExchangeArchiveContents, KernelDeliveryError> {
    use crate::kernel_artifact_manifest::{
        KernelExchangeArchiveLimits, validate_kernel_exchange_archive,
    };
    validate_kernel_exchange_archive(
        bytes,
        &transaction.quotas.manifest_limits,
        &KernelExchangeArchiveLimits {
            max_entries: KERNEL_ARCHIVE_MAX_ENTRIES,
            max_entry_decompressed_bytes: limits.max_total_bytes,
            max_total_decompressed_bytes: limits.max_total_bytes,
        },
    )
    .map_err(|error| {
        refuse(
            KernelDeliveryStep::Ingestion,
            KernelDeliveryCause::Manifest(error),
        )
    })
}

#[cfg(test)]
pub(crate) mod tests;
