//! A campaign result made outside the Runtime: a signed document that names a
//! candidate bundle and what was measured of it. It grants nothing. Its
//! measurements are decided like the caller's own, by
//! [`Runtime::submit_kernel_evidence`].

use std::{collections::BTreeSet, error::Error, fmt};

use magnetar_core::artifact_signature::decode_hex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::*;
use crate::ab_comparison::AbSpec;
use crate::device::DeviceId;
use crate::kernel_artifact_manifest::{
    KernelManifestLimits, parse_operator, scan_manifest_structure,
};
use crate::kernel_artifact_source::signed_digest_string;
use crate::kernel_execution_trust::SigningPurpose;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardComparison, GuardSet, HardwareTarget, PromotionRecord,
    TrialFigures, TuningPromotionError, is_identifier,
};

/// The schema of a campaign result. It also tells the document apart from
/// anything else signed with the same key.
pub const KERNEL_CAMPAIGN_RESULT_SCHEMA: &str = "magnetar.kernel-campaign-result.v1";

/// What a campaign result is signed with.
const SIGNATURE_ALGORITHM: &str = "ed25519";

/// A campaign result: made by a finished kernel trial
/// (`KernelTrial::campaign_result`) or parsed. Parsing checks its form only.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelCampaignResult {
    /// The evidence id.
    pub id: String,
    pub operator: OperatorId,
    pub target: HardwareTarget,
    /// The manifest digest of the bundle measured.
    pub candidate: KernelBlobDigest,
    /// The manifest digest of the bundle it was measured against; `None` for
    /// the built-in kernels.
    pub based_on: Option<KernelBlobDigest>,
    pub workload: String,
    pub interleaved: bool,
    pub candidate_runs: u32,
    pub incumbent_runs: u32,
    pub gain_permille: i32,
    pub gain_lower_bound_permille: i32,
    pub correctness_passed: bool,
    pub guards: GuardSet,
    pub candidate_peak_memory_bytes: u64,
    pub candidate_p95_latency_us: u64,
    /// Execution privileges asked for. Any of them refuses the result.
    pub requested_privileges: Vec<String>,
}

/// Why a campaign result changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelCampaignRefusal {
    /// Over the size or nesting limit, a duplicate key, or not JSON.
    Document(KernelManifestError),
    Schema {
        schema: String,
    },
    /// A field is missing, unknown or of the wrong form.
    Malformed {
        reason: String,
    },
    Target(TuningPromotionError),
    Unsigned,
    /// No authorized key signed these bytes, or the key or document is revoked.
    Untrusted(KernelTrustDecision),
    Privilege {
        privilege: String,
    },
    /// Measured on another target than the operator's promotions.
    OtherTarget,
    /// Measured against another bundle than the one in force.
    Stale {
        based_on: Option<KernelBlobDigest>,
        in_force: Option<KernelBlobDigest>,
    },
    /// The candidate was not delivered to this Runtime for the operator.
    NotDelivered {
        candidate: KernelBlobDigest,
    },
    CandidateRevoked {
        candidate: KernelBlobDigest,
    },
    Promotion(KernelPromotionError),
    /// This document already promoted a candidate in this Runtime. A swap
    /// back to its `based_on` does not make it apply again.
    Replayed,
}

impl fmt::Display for KernelCampaignRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let named = |bundle: &Option<KernelBlobDigest>| {
            bundle
                .as_ref()
                .map_or_else(|| "the built-in kernels".to_owned(), ToString::to_string)
        };
        f.write_str("campaign result refused: ")?;
        match self {
            Self::Document(error) => write!(f, "{error}"),
            Self::Schema { schema } => write!(f, "unsupported schema '{schema}'"),
            Self::Malformed { reason } => f.write_str(reason),
            Self::Target(error) => write!(f, "{error}"),
            Self::Unsigned => f.write_str("it is not signed"),
            Self::Untrusted(decision) => f.write_str(&decision.reason),
            Self::Privilege { privilege } => write!(f, "it asks for the privilege '{privilege}'"),
            Self::OtherTarget => f.write_str("it was measured on another target"),
            Self::Stale { based_on, in_force } => write!(
                f,
                "it was measured against {}, and {} is in force",
                named(based_on),
                named(in_force)
            ),
            Self::NotDelivered { candidate } => {
                write!(f, "{candidate} was not delivered for the operator")
            }
            Self::CandidateRevoked { candidate } => write!(f, "{candidate} is revoked"),
            Self::Promotion(error) => write!(f, "{error}"),
            Self::Replayed => f.write_str("it already promoted a candidate in this Runtime"),
        }
    }
}

impl Error for KernelCampaignRefusal {}

/// The document, as it is read and as it is written.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Document {
    schema: String,
    id: String,
    operator: Value,
    target: Target,
    candidate: String,
    /// Null is a value here: the field is required.
    #[serde(deserialize_with = "Deserialize::deserialize")]
    based_on: Option<String>,
    workload: String,
    interleaved: bool,
    candidate_runs: u32,
    incumbent_runs: u32,
    gain_permille: i32,
    gain_lower_bound_permille: i32,
    correctness_passed: bool,
    guards: Guards,
    candidate_peak_memory_bytes: u64,
    candidate_p95_latency_us: u64,
    requested_privileges: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    provider: String,
    driver_major: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu: Option<Cpu>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cpu {
    model: String,
    features: BTreeSet<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Guards {
    ttft: Guard,
    tpot: Guard,
    p95_latency: Guard,
    peak_memory: Guard,
    error_rate: Guard,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Guard {
    regression_permille: i32,
    significant: bool,
}

/// The detached signature of a campaign result, with the field names of a
/// kernel manifest's signature.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SignatureDocument {
    algorithm: String,
    key_id: String,
    signed_digest: String,
    /// In hex.
    signature: String,
}

impl From<Guard> for GuardComparison {
    fn from(guard: Guard) -> Self {
        Self {
            regression_permille: guard.regression_permille,
            significant: guard.significant,
        }
    }
}

impl From<GuardComparison> for Guard {
    fn from(guard: GuardComparison) -> Self {
        Self {
            regression_permille: guard.regression_permille,
            significant: guard.significant,
        }
    }
}

fn malformed(reason: impl Into<String>) -> KernelCampaignRefusal {
    KernelCampaignRefusal::Malformed {
        reason: reason.into(),
    }
}

fn identifier(field: &str, value: String) -> Result<String, KernelCampaignRefusal> {
    if is_identifier(&value) {
        Ok(value)
    } else {
        Err(malformed(format!("{field} is not a valid identifier")))
    }
}

fn digest(field: &str, text: &str) -> Result<KernelBlobDigest, KernelCampaignRefusal> {
    text.strip_prefix("sha256:")
        .map(|value| KernelBlobDigest {
            algorithm: "sha256".into(),
            value: value.into(),
        })
        .filter(KernelBlobDigest::is_well_formed)
        .ok_or_else(|| malformed(format!("{field} is not 'sha256:<64 lowercase hex>'")))
}

/// Whether the arrays of `value` are lists of strings, the only ones there are.
/// The derived readers take an array for a structure too, and its fields would
/// go unnamed.
fn names_its_fields(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().all(Value::is_string),
        Value::Object(fields) => fields.values().all(names_its_fields),
        _ => true,
    }
}

/// Reads an untrusted JSON object, in the order of manifest v1: size limit,
/// then the duplicate-key and nesting scan, then the value.
fn untrusted_json(text: &str) -> Result<Value, KernelCampaignRefusal> {
    let limits = KernelManifestLimits::default();
    if text.len() > limits.max_manifest_bytes {
        return Err(KernelCampaignRefusal::Document(
            KernelManifestError::TooLarge {
                limit: limits.max_manifest_bytes,
                actual: text.len(),
            },
        ));
    }
    scan_manifest_structure(text, &limits).map_err(KernelCampaignRefusal::Document)?;
    let value: Value = serde_json::from_str(text).map_err(|error| {
        KernelCampaignRefusal::Document(KernelManifestError::InvalidJson {
            reason: error.to_string(),
        })
    })?;
    if value.is_object() && names_its_fields(&value) {
        Ok(value)
    } else {
        Err(malformed("an object is expected where another value is"))
    }
}

/// `trust` without its pinned digests. A pin is for a development bundle: it
/// signs nothing.
fn signers(trust: &KernelTrustStore) -> KernelTrustStore {
    KernelTrustStore {
        pinned_manifest_digests: BTreeSet::new(),
        ..trust.clone()
    }
}

fn to_json(document: &impl Serialize) -> Result<String, KernelCampaignRefusal> {
    serde_json::to_string_pretty(document).map_err(|error| malformed(error.to_string()))
}

/// Parses the signature of a campaign result, for
/// [`Runtime::submit_campaign_result`]. Nothing is verified here.
pub fn parse_campaign_signature(text: &str) -> Result<SignatureRecord, KernelCampaignRefusal> {
    let document: SignatureDocument = serde_json::from_value(untrusted_json(text)?)
        .map_err(|error| malformed(format!("signature: {error}")))?;
    if document.algorithm != SIGNATURE_ALGORITHM {
        return Err(malformed(format!(
            "signature: unsupported algorithm '{}'",
            document.algorithm
        )));
    }
    let signature = decode_hex(&document.signature)
        .ok_or_else(|| malformed("signature: not 128 hex digits"))?;
    Ok(SignatureRecord::new(
        document.key_id,
        signature,
        document.signed_digest,
    ))
}

/// The JSON document of a signature, which [`parse_campaign_signature`] reads.
pub fn campaign_signature_document(
    signature: &SignatureRecord,
) -> Result<String, KernelCampaignRefusal> {
    let hex = signature.signature.iter();
    to_json(&SignatureDocument {
        algorithm: SIGNATURE_ALGORITHM.into(),
        key_id: signature.key_id.clone(),
        signed_digest: signature.signed_digest.clone(),
        signature: hex.map(|byte| format!("{byte:02x}")).collect(),
    })
}

impl KernelCampaignResult {
    /// What a finished comparison measured of `candidate` against `based_on`.
    #[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
    pub(crate) fn of_comparison(
        operator: &OperatorId,
        candidate: &KernelBundleIdentity,
        based_on: Option<&KernelBundleIdentity>,
        evidence: AbEvidence,
    ) -> Self {
        Self {
            id: evidence.evidence_id,
            operator: operator.clone(),
            target: evidence.target,
            candidate: candidate.manifest_digest().clone(),
            based_on: based_on.map(|bundle| bundle.manifest_digest().clone()),
            workload: evidence.workload_id,
            interleaved: evidence.interleaved,
            candidate_runs: evidence.candidate_runs,
            incumbent_runs: evidence.incumbent_runs,
            gain_permille: evidence.gain_permille,
            gain_lower_bound_permille: evidence.gain_lower_bound_permille,
            correctness_passed: evidence.quality_canary_passed,
            guards: evidence.guards,
            candidate_peak_memory_bytes: evidence.candidate_peak_memory_bytes,
            candidate_p95_latency_us: evidence.candidate_p95_latency_us,
            requested_privileges: Vec::new(),
        }
    }

    /// The JSON document of this result, whose exact bytes are what is signed.
    /// [`Self::parse`] gives this result back, unless it was built by hand with
    /// an identifier that the parser refuses.
    pub fn document(&self) -> Result<String, KernelCampaignRefusal> {
        let operator = &self.operator;
        let (architecture, cpu) = match self.target.device() {
            DeviceTarget::Accelerator { architecture } => (Some(architecture.clone()), None),
            DeviceTarget::Cpu { model, features } => {
                let (model, features) = (model.clone(), features.clone());
                (None, Some(Cpu { model, features }))
            }
        };
        to_json(&Document {
            schema: KERNEL_CAMPAIGN_RESULT_SCHEMA.into(),
            id: self.id.clone(),
            operator: json!({
                "namespace": operator.namespace(),
                "name": operator.name(),
                "version": operator.version(),
                "family": operator.family().id(),
            }),
            target: Target {
                provider: self.target.provider().into(),
                driver_major: self.target.driver_major(),
                architecture,
                cpu,
            },
            candidate: signed_digest_string(&self.candidate),
            based_on: self.based_on.as_ref().map(signed_digest_string),
            workload: self.workload.clone(),
            interleaved: self.interleaved,
            candidate_runs: self.candidate_runs,
            incumbent_runs: self.incumbent_runs,
            gain_permille: self.gain_permille,
            gain_lower_bound_permille: self.gain_lower_bound_permille,
            correctness_passed: self.correctness_passed,
            guards: Guards {
                ttft: self.guards.ttft.into(),
                tpot: self.guards.tpot.into(),
                p95_latency: self.guards.p95_latency.into(),
                peak_memory: self.guards.peak_memory.into(),
                error_rate: self.guards.error_rate.into(),
            },
            candidate_peak_memory_bytes: self.candidate_peak_memory_bytes,
            candidate_p95_latency_us: self.candidate_p95_latency_us,
            requested_privileges: self.requested_privileges.clone(),
        })
    }

    /// Parses an untrusted document: its size and structure, then its fields.
    pub fn parse(text: &str) -> Result<Self, KernelCampaignRefusal> {
        let value = untrusted_json(text)?;
        // Before the fields: another schema has other ones.
        if let Some(schema) = value.get("schema").and_then(Value::as_str)
            && schema != KERNEL_CAMPAIGN_RESULT_SCHEMA
        {
            return Err(KernelCampaignRefusal::Schema {
                schema: schema.into(),
            });
        }
        let document: Document =
            serde_json::from_value(value).map_err(|error| malformed(error.to_string()))?;

        let known = ["namespace", "name", "version", "family"];
        if let Some(field) = document
            .operator
            .as_object()
            .and_then(|object| object.keys().find(|key| !known.contains(&key.as_str())))
        {
            return Err(malformed(format!("unknown field `operator.{field}`")));
        }
        let operator =
            parse_operator(&document.operator).map_err(KernelCampaignRefusal::Document)?;
        let target = document.target;
        let device = match (target.architecture, target.cpu) {
            (Some(architecture), None) => DeviceTarget::Accelerator { architecture },
            (None, Some(cpu)) => DeviceTarget::Cpu {
                model: cpu.model,
                features: cpu.features,
            },
            _ => return Err(malformed("target names one of `architecture` and `cpu`")),
        };
        let target = HardwareTarget::new(&target.provider, device, target.driver_major)
            .map_err(KernelCampaignRefusal::Target)?;
        let guards = document.guards;
        Ok(Self {
            id: identifier("id", document.id)?,
            operator,
            target,
            candidate: digest("candidate", &document.candidate)?,
            based_on: document
                .based_on
                .map(|text| digest("based_on", &text))
                .transpose()?,
            workload: identifier("workload", document.workload)?,
            interleaved: document.interleaved,
            candidate_runs: document.candidate_runs,
            incumbent_runs: document.incumbent_runs,
            gain_permille: document.gain_permille,
            gain_lower_bound_permille: document.gain_lower_bound_permille,
            correctness_passed: document.correctness_passed,
            guards: GuardSet {
                ttft: guards.ttft.into(),
                tpot: guards.tpot.into(),
                p95_latency: guards.p95_latency.into(),
                peak_memory: guards.peak_memory.into(),
                error_rate: guards.error_rate.into(),
            },
            candidate_peak_memory_bytes: document.candidate_peak_memory_bytes,
            candidate_p95_latency_us: document.candidate_p95_latency_us,
            requested_privileges: document.requested_privileges,
        })
    }

    /// Reads a signed document and makes the checks of
    /// [`Runtime::submit_campaign_result`] that need no Runtime: its form, its
    /// signature, the privileges it asks for, and whether `trust` revokes its
    /// candidate's manifest.
    pub fn verify(
        document: &str,
        signature: &SignatureRecord,
        trust: &KernelTrustStore,
    ) -> Result<Self, KernelCampaignRefusal> {
        let result = Self::authenticate(document, Some(signature), trust)?;
        result.admit(trust)?;
        Ok(result)
    }

    fn authenticate(
        document: &str,
        signature: Option<&SignatureRecord>,
        trust: &KernelTrustStore,
    ) -> Result<Self, KernelCampaignRefusal> {
        let result = Self::parse(document)?;
        let signature = signature.ok_or(KernelCampaignRefusal::Unsigned)?;
        let digest = KernelBlobDigest::of_bytes(document.as_bytes());
        let decision =
            signers(trust).evaluate_for(SigningPurpose::CampaignResult, &digest, Some(signature));
        if decision.is_trusted() {
            Ok(result)
        } else {
            Err(KernelCampaignRefusal::Untrusted(decision))
        }
    }

    fn admit(&self, trust: &KernelTrustStore) -> Result<(), KernelCampaignRefusal> {
        if let Some(privilege) = self.requested_privileges.first() {
            return Err(KernelCampaignRefusal::Privilege {
                privilege: privilege.clone(),
            });
        }
        let candidate = signed_digest_string(&self.candidate);
        if trust.revoked_manifest_digests.contains(&candidate) {
            return Err(KernelCampaignRefusal::CandidateRevoked {
                candidate: self.candidate.clone(),
            });
        }
        Ok(())
    }
}

impl Runtime {
    /// The device memory in use now on `device` of the Provider of `target`:
    /// its declared total less the free memory its Provider reads. The trial
    /// path takes the same reading at its start. 0 when the Provider reports
    /// no free memory, or the Device declares no total, so the full peak is
    /// compared, as before this reading existed.
    fn memory_in_use(&self, target: &HardwareTarget, device: &DeviceId) -> u64 {
        let provider = target.provider();
        let Some(free) = self
            .providers()
            .provider_arc(provider)
            .and_then(|provider| provider.free_memory_bytes(device))
        else {
            return 0;
        };
        let total = self
            .providers()
            .registry()
            .devices_for_provider(provider)
            .find(|known| known.id() == device)
            .map_or(0, |known| known.metadata().memory_capacity);
        total.saturating_sub(free)
    }

    /// Decides a campaign result and, if it promotes, pins its candidate, as
    /// [`Self::submit_kernel_evidence`] does.
    ///
    /// `signature` is over `sha256:<hex>` of the exact bytes of `document`.
    /// The keys `trust` authorizes are those that may sign campaign results;
    /// its pinned digests are not read. The candidate must have been delivered
    /// to this Runtime for the operator, and be revoked neither there nor in
    /// `trust`: not its manifest, a blob or the key that signed the bundle.
    /// Delivery required trust, permission and qualification evidence, so this
    /// is the qualification check. `free_device_memory_bytes` is the caller's,
    /// a fact of this machine. The loaded figure is the runtime's own reading
    /// of the memory in use on the candidate's Device at submission (see
    /// `memory_in_use`), so the free-memory rule compares what the
    /// candidate adds over it.
    ///
    /// A refusal changes neither the pin nor the promotions.
    pub fn submit_campaign_result(
        &mut self,
        document: &str,
        signature: Option<&SignatureRecord>,
        trust: &KernelTrustStore,
        free_device_memory_bytes: u64,
        operator_approves_manual: bool,
    ) -> Result<PromotionRecord, KernelCampaignRefusal> {
        use KernelCampaignRefusal as Refusal;

        let result = KernelCampaignResult::authenticate(document, signature, trust)?;
        let document_digest = KernelBlobDigest::of_bytes(document.as_bytes());
        // After the signature: only a signed result can be replayed.
        if self
            .kernel_delivery
            .promoted_results
            .contains(&document_digest)
        {
            return Err(Refusal::Replayed);
        }
        result.admit(trust)?;
        let operator = &result.operator;
        let promotion = self
            .kernel_delivery
            .promotions
            .get(operator)
            .ok_or(Refusal::Promotion(KernelPromotionError::NotStarted))?;
        if result.target != *promotion.controller.target() {
            return Err(Refusal::OtherTarget);
        }
        let in_force = self
            .pinned_bundle(operator)
            .map(KernelBundleIdentity::manifest_digest);
        if result.based_on.as_ref() != in_force {
            return Err(Refusal::Stale {
                in_force: in_force.cloned(),
                based_on: result.based_on,
            });
        }
        let of_candidate = || {
            self.delivered_kernels().filter(|kernel| {
                kernel.operator == *operator
                    && kernel.record.identity().manifest_digest() == &result.candidate
            })
        };
        let signers = signers(trust);
        // As a delivery judges its bundle: by its blobs and its signer too.
        let revoked_in_trust = of_candidate().any(|kernel| {
            let bundle = kernel.record.identity();
            let verdict = evaluate_trust(
                &signers,
                bundle.manifest_digest(),
                &bundle.blob_digests().collect(),
                kernel.signature.as_ref(),
            );
            verdict.outcome == KernelTrustOutcome::Revoked
        });
        let Some((bundle, device)) = of_candidate()
            .find(|kernel| !kernel.revoked && !revoked_in_trust)
            .map(|kernel| (kernel.record.identity().clone(), kernel.device.id().clone()))
        else {
            let delivered = of_candidate().next().is_some();
            let candidate = result.candidate;
            return Err(if delivered {
                Refusal::CandidateRevoked { candidate }
            } else {
                Refusal::NotDelivered { candidate }
            });
        };
        // The runtime's own reading at submission, as a trial takes it at its
        // start. The signed document has no loaded figure.
        let loaded_memory_bytes = self.memory_in_use(&result.target, &device);
        // The bundle was found delivered above, so it has a number; a refusal
        // here is the same one as for an undelivered candidate.
        let candidate = self
            .kernel_generation(operator, Some(&bundle))
            .ok_or_else(|| Refusal::NotDelivered {
                candidate: result.candidate.clone(),
            })?;
        let spec = AbSpec {
            evidence_id: result.id,
            workload_id: result.workload,
            target: result.target,
            candidate,
            incumbent: self.generation_in_force(operator),
            free_device_memory_bytes,
            loaded_memory_bytes,
        };
        let figures = TrialFigures {
            interleaved: result.interleaved,
            candidate_runs: result.candidate_runs,
            incumbent_runs: result.incumbent_runs,
            gain_permille: result.gain_permille,
            gain_lower_bound_permille: result.gain_lower_bound_permille,
            quality_canary_passed: result.correctness_passed,
            guards: result.guards,
            candidate_peak_memory_bytes: result.candidate_peak_memory_bytes,
            candidate_p95_latency_us: result.candidate_p95_latency_us,
        };
        let evidence = AbEvidence::from_verified_signed_result(spec, figures);
        let record = self
            .submit_kernel_evidence(operator, evidence, operator_approves_manual)
            .map_err(Refusal::Promotion)?;
        if record.promoted {
            self.kernel_delivery
                .promoted_results
                .insert(document_digest);
        }
        Ok(record)
    }
}
