//! Signed campaign results drive the live pin of a production model, over the
//! two kernels of `kernel_promotion_tests`
//! (`run-bounded-external-autotuning` tasks 3.2 and 3.3).

use ed25519_dalek::{Signer, SigningKey};
use magnetar_core::artifact_signature::{PublisherIdentity, SignatureRecord, key_id_for};
use serde_json::{Value, json};

use super::kernel_promotion_tests::{
    Campaign, P95_REGRESSION, policy, start, start_on, start_under_policy, target_of, windows,
};
use super::kernel_release_tests::{load, load_on};
use super::*;
use crate::kernel_artifact::PreparedKernelGeneration;
use crate::kernel_artifact_manifest::{KernelBlobDigest, KernelManifestError};
use crate::kernel_artifact_source::signed_digest_string;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{ARCHITECTURE, ScriptedProvider};
use crate::kernel_execution_trust::{KernelTrustOutcome, KernelTrustStore, SigningPurpose};
use crate::reference_cpu::REFERENCE_CPU_PROVIDER_NAME;
use crate::tuning_promotion::{
    AbEvidence, DeviceTarget, GuardComparison, GuardSet, ObservationOutcome, PromotionDecision,
    PromotionRecord, RejectReason, TuningPromotionError,
};
use crate::{
    KernelCampaignRefusal, KernelCampaignResult, KernelPromotionError, KernelSwapState, OperatorId,
    campaign_signature_document, parse_campaign_signature,
};

pub(super) const FREE_MEMORY: u64 = 8 << 30;

pub(super) fn key() -> SigningKey {
    SigningKey::from_bytes(&[9; 32])
}

/// The store that authorizes `key` to sign campaign results.
pub(super) fn signers() -> KernelTrustStore {
    KernelTrustStore::default().trust_publisher_key(
        key().verifying_key().to_bytes(),
        PublisherIdentity::new("optimization-plane"),
    )
}

fn digest_of(document: &str) -> KernelBlobDigest {
    KernelBlobDigest::of_bytes(document.as_bytes())
}

pub(super) fn sign_with(key: &SigningKey, document: &str) -> SignatureRecord {
    let signed = signed_digest_string(&digest_of(document));
    SignatureRecord::new(
        key_id_for(&key.verifying_key().to_bytes()),
        key.sign(signed.as_bytes()).to_bytes(),
        signed,
    )
}

fn manifest_of(kernel: &DeliveredKernel) -> String {
    signed_digest_string(kernel.record.identity().manifest_digest())
}

/// `n+1` measured against `n`, with an 11% gain.
fn result(campaign: &Campaign) -> Value {
    let operator = &campaign.operator;
    let guard = |regression: i32| json!({"regression_permille": regression, "significant": false});
    json!({
        "schema": "magnetar.kernel-campaign-result.v1",
        "id": "campaign-1",
        "operator": {
            "namespace": operator.namespace(),
            "name": operator.name(),
            "version": operator.version(),
            "family": operator.family().id(),
        },
        "target": {
            "provider": REFERENCE_CPU_PROVIDER_NAME,
            "driver_major": 1,
            "architecture": ARCHITECTURE,
        },
        "candidate": manifest_of(&campaign.next),
        "based_on": manifest_of(&campaign.n),
        "workload": "qwen-decode",
        "interleaved": true,
        "candidate_runs": 6,
        "incumbent_runs": 7,
        "gain_permille": 110,
        "gain_lower_bound_permille": 80,
        "correctness_passed": true,
        "guards": {
            "ttft": guard(1),
            "tpot": guard(2),
            "p95_latency": guard(3),
            "peak_memory": guard(4),
            "error_rate": guard(5),
        },
        "candidate_peak_memory_bytes": 1000u64 << 20,
        "candidate_p95_latency_us": 900,
        "requested_privileges": [],
    })
}

/// In the order of the structure they are read into.
const DOCUMENT_FIELDS: [&str; 17] = [
    "schema",
    "id",
    "operator",
    "target",
    "candidate",
    "based_on",
    "workload",
    "interleaved",
    "candidate_runs",
    "incumbent_runs",
    "gain_permille",
    "gain_lower_bound_permille",
    "correctness_passed",
    "guards",
    "candidate_peak_memory_bytes",
    "candidate_p95_latency_us",
    "requested_privileges",
];

fn with(mut document: Value, field: &str, value: Value) -> String {
    document[field] = value;
    document.to_string()
}

fn submit(
    campaign: &mut Campaign,
    document: &str,
    signature: Option<&SignatureRecord>,
    trust: &KernelTrustStore,
    approved: bool,
) -> Result<PromotionRecord, KernelCampaignRefusal> {
    campaign
        .model
        .model
        .submit_campaign_result(document, signature, trust, FREE_MEMORY, approved)
}

fn submit_signed(
    campaign: &mut Campaign,
    document: &str,
) -> Result<PromotionRecord, KernelCampaignRefusal> {
    let signature = sign_with(&key(), document);
    submit(campaign, document, Some(&signature), &signers(), false)
}

#[test]
fn a_signed_result_of_eleven_percent_is_promoted_with_what_it_measured() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let document = result(&campaign).to_string();
    let record = submit_signed(&mut campaign, &document).expect("admitted");
    assert_eq!(record.decision, PromotionDecision::AutoPromote);
    assert!(record.promoted);
    let guard = |regression_permille| GuardComparison {
        regression_permille,
        significant: false,
    };
    assert_eq!(
        record.evidence,
        AbEvidence {
            evidence_id: "campaign-1".into(),
            target: target_of(ARCHITECTURE),
            workload_id: "qwen-decode".into(),
            candidate: PreparedKernelGeneration::new(2),
            incumbent: PreparedKernelGeneration::new(1),
            interleaved: true,
            candidate_runs: 6,
            incumbent_runs: 7,
            gain_permille: 110,
            gain_lower_bound_permille: 80,
            quality_canary_passed: true,
            guards: GuardSet {
                ttft: guard(1),
                tpot: guard(2),
                p95_latency: guard(3),
                peak_memory: guard(4),
                error_rate: guard(5),
            },
            candidate_peak_memory_bytes: 1000 << 20,
            candidate_p95_latency_us: 900,
            free_device_memory_bytes: FREE_MEMORY,
            loaded_memory_bytes: 0,
        }
    );
    assert_eq!(campaign.report().decisions, [record]);
    campaign.assert_serves(Some(&next));
}

#[test]
fn the_callers_free_memory_bounds_the_candidate() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let document = result(&campaign).to_string();
    let signature = sign_with(&key(), &document);
    let record = campaign
        .model
        .model
        .submit_campaign_result(&document, Some(&signature), &signers(), 1 << 30, false)
        .expect("admitted");
    assert!(matches!(
        record.decision,
        PromotionDecision::Reject(RejectReason::FreeMemoryBudgetExceeded { .. })
    ));
    campaign.assert_serves(Some(&n));
}

/// A campaign on a Device of 1600 MiB, of which the model occupies 900 MiB
/// (more than half) when the result is submitted: 700 MiB free then. The
/// candidate's peak is 1000 MiB, so it adds 100 MiB over the model.
fn campaign_on_a_loaded_device() -> Campaign {
    let scripted = ScriptedProvider::new().with_device_memory(1600 << 20);
    let campaign = start_on(load_on(scripted));
    campaign.free_memory(&[700 << 20]);
    campaign
}

#[test]
fn a_model_over_half_the_device_is_admitted_when_the_candidate_adds_little() {
    let mut campaign = campaign_on_a_loaded_device();
    let next = campaign.next.clone();
    let document = result(&campaign).to_string();
    let signature = sign_with(&key(), &document);
    // The caller's free figure is 1100 MiB: 90 % of it is 990 MiB, which the
    // full 1000 MiB peak exceeds, but the 100 MiB the candidate adds fits.
    let record = campaign
        .model
        .model
        .submit_campaign_result(&document, Some(&signature), &signers(), 1100 << 20, false)
        .expect("admitted");
    assert_eq!(record.evidence.loaded_memory_bytes, 900 << 20);
    assert_eq!(record.decision, PromotionDecision::AutoPromote);
    assert!(record.promoted);
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_candidate_adding_over_ninety_percent_of_the_free_memory_is_refused() {
    let mut campaign = campaign_on_a_loaded_device();
    let n = campaign.n.clone();
    let document = result(&campaign).to_string();
    let signature = sign_with(&key(), &document);
    // 90 % of the caller's 100 MiB free is 90 MiB; the candidate adds 100 MiB.
    let record = campaign
        .model
        .model
        .submit_campaign_result(&document, Some(&signature), &signers(), 100 << 20, false)
        .expect("admitted");
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::FreeMemoryBudgetExceeded {
            bytes: 100 << 20,
            free_bytes: 100 << 20,
        })
    );
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_signed_result_of_seven_percent_waits_for_an_operator() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let mut document = result(&campaign);
    document["gain_permille"] = json!(70);
    document["gain_lower_bound_permille"] = json!(40);
    let document = document.to_string();
    let signature = sign_with(&key(), &document);
    let record = submit(
        &mut campaign,
        &document,
        Some(&signature),
        &signers(),
        false,
    );
    let record = record.expect("admitted");
    assert_eq!(record.decision, PromotionDecision::OfferManual);
    assert!(!record.promoted);
    campaign.assert_serves(Some(&n));

    let record = submit(&mut campaign, &document, Some(&signature), &signers(), true);
    assert!(record.expect("admitted").promoted);
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_result_measured_against_the_built_in_kernels_is_promoted_over_them() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let operator = campaign.operator.clone();
    campaign
        .model
        .model
        .swap_kernel_pin(&operator, None, "test")
        .expect("unpins");
    let document = with(result(&campaign), "based_on", Value::Null);
    assert!(
        submit_signed(&mut campaign, &document)
            .expect("admitted")
            .promoted
    );
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_rolled_back_result_is_barred() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let document = result(&campaign).to_string();
    assert!(
        submit_signed(&mut campaign, &document)
            .expect("admitted")
            .promoted
    );
    assert!(matches!(
        campaign.observe(P95_REGRESSION),
        ObservationOutcome::RolledBack(_)
    ));

    // The same bytes are refused as a replay before the promotion's own bar.
    let refusal = submit_signed(&mut campaign, &document).expect_err("replayed");
    assert_eq!(refusal, KernelCampaignRefusal::Replayed);
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_swapped_back_result_is_refused_as_a_replay() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let document = result(&campaign).to_string();
    assert!(
        submit_signed(&mut campaign, &document)
            .expect("admitted")
            .promoted
    );
    campaign.assert_serves(Some(&next));
    campaign.model.pin(&n);
    campaign.assert_serves(Some(&n));

    let refusal = submit_signed(&mut campaign, &document).expect_err("replayed");
    assert_eq!(refusal, KernelCampaignRefusal::Replayed);
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_refused_result_does_not_enter_the_replay_set() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let document = result(&campaign).to_string();
    // Based on `n`, so refused as stale while `next` is in force.
    campaign.model.pin(&next);
    let refusal = submit_signed(&mut campaign, &document).expect_err("stale");
    assert!(matches!(refusal, KernelCampaignRefusal::Stale { .. }));

    campaign.model.pin(&n);
    assert!(
        submit_signed(&mut campaign, &document)
            .expect("admitted once the bundle in force matches")
            .promoted
    );
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_signed_result_on_a_workload_the_policy_does_not_name_is_rejected() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let document = with(result(&campaign), "workload", json!("qwen-prefill"));
    let record = submit_signed(&mut campaign, &document).expect("decided");
    assert_eq!(
        record.decision,
        PromotionDecision::Reject(RejectReason::UnqualifiedWorkload)
    );
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_promotion_by_a_result_releases_what_the_last_swap_kept() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let third = campaign.model.bundle("n+2");
    let other = campaign.model.deliver(&third);
    campaign.model.pin(&other);
    campaign.model.pin(&n);
    let document = result(&campaign).to_string();
    assert!(
        submit_signed(&mut campaign, &document)
            .expect("admitted")
            .promoted
    );
    assert_eq!(campaign.model.state(&other), KernelSwapState::Released);
}

/// What a case submits, and the store it is judged by.
struct Submission {
    document: String,
    signature: Option<SignatureRecord>,
    trust: KernelTrustStore,
}

/// The store that authorizes `key` to publish bundles only.
fn bundle_only_signers() -> KernelTrustStore {
    KernelTrustStore::default().trust_publisher_key_for(
        key().verifying_key().to_bytes(),
        PublisherIdentity::new("optimization-plane"),
        &[SigningPurpose::BundlePublishing],
    )
}

/// `document`, signed by the authorized key.
fn signed(document: String) -> Submission {
    Submission {
        signature: Some(sign_with(&key(), &document)),
        document,
        trust: signers(),
    }
}

type Case = (
    &'static str,
    fn(&mut Campaign) -> Submission,
    fn(&KernelCampaignRefusal) -> bool,
);

fn untrusted(refusal: &KernelCampaignRefusal, outcome: KernelTrustOutcome) -> bool {
    matches!(refusal, KernelCampaignRefusal::Untrusted(decision) if decision.outcome == outcome)
}

fn malformed(refusal: &KernelCampaignRefusal, naming: &str) -> bool {
    matches!(refusal, KernelCampaignRefusal::Malformed { reason } if reason.contains(naming))
}

fn unsigned(campaign: &mut Campaign) -> Submission {
    Submission {
        signature: None,
        ..signed(result(campaign).to_string())
    }
}

fn unauthorized(document: String) -> Submission {
    Submission {
        signature: Some(sign_with(&SigningKey::from_bytes(&[8; 32]), &document)),
        ..signed(document)
    }
}

fn pinned(submission: Submission) -> Submission {
    Submission {
        trust: submission
            .trust
            .pin_manifest_digest(&digest_of(&submission.document)),
        ..submission
    }
}

const CASES: &[Case] = &[
    (
        "a key authorized for bundle publishing only",
        |campaign| {
            let document = result(campaign).to_string();
            Submission {
                signature: Some(sign_with(&key(), &document)),
                document,
                trust: bundle_only_signers(),
            }
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Untrusted),
    ),
    ("unsigned", unsigned, |refusal| {
        *refusal == KernelCampaignRefusal::Unsigned
    }),
    (
        "unsigned, its digest pinned",
        |campaign| pinned(unsigned(campaign)),
        |refusal| *refusal == KernelCampaignRefusal::Unsigned,
    ),
    (
        "unauthorized key, its digest pinned",
        |campaign| pinned(unauthorized(result(campaign).to_string())),
        |refusal| untrusted(refusal, KernelTrustOutcome::Untrusted),
    ),
    (
        "unauthorized key, for another target, asking a privilege",
        |campaign| {
            let mut document = result(campaign);
            document["target"]["driver_major"] = json!(2);
            unauthorized(with(document, "requested_privileges", json!(["load-code"])))
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Untrusted),
    ),
    (
        "revoked key",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            let key_id = key_id_for(&key().verifying_key().to_bytes());
            Submission {
                trust: submission.trust.revoke_key(key_id),
                ..submission
            }
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Revoked),
    ),
    (
        "revoked document",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            Submission {
                trust: submission
                    .trust
                    .revoke_manifest_digest(&digest_of(&submission.document)),
                ..submission
            }
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Revoked),
    ),
    (
        "one byte changed after signing",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            Submission {
                document: submission.document.replace("campaign-1", "campaign-2"),
                ..submission
            }
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Invalid),
    ),
    (
        "one byte changed, the signed digest with it",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            let document = submission.document.replace("campaign-1", "campaign-2");
            let mut signature = submission.signature.expect("signed");
            signature.signed_digest = signed_digest_string(&digest_of(&document));
            Submission {
                document,
                signature: Some(signature),
                trust: submission.trust,
            }
        },
        |refusal| untrusted(refusal, KernelTrustOutcome::Invalid),
    ),
    (
        "asks a privilege",
        |campaign| {
            signed(with(
                result(campaign),
                "requested_privileges",
                json!(["load-code"]),
            ))
        },
        |refusal| {
            *refusal
                == KernelCampaignRefusal::Privilege {
                    privilege: "load-code".into(),
                }
        },
    ),
    (
        "another architecture",
        |campaign| {
            let mut document = result(campaign);
            document["target"]["architecture"] = json!("sm_86");
            signed(document.to_string())
        },
        |refusal| *refusal == KernelCampaignRefusal::OtherTarget,
    ),
    (
        "another driver",
        |campaign| {
            let mut document = result(campaign);
            document["target"]["driver_major"] = json!(2);
            signed(document.to_string())
        },
        |refusal| *refusal == KernelCampaignRefusal::OtherTarget,
    ),
    (
        "measured against the built-in kernels",
        |campaign| signed(with(result(campaign), "based_on", Value::Null)),
        |refusal| {
            matches!(
                refusal,
                KernelCampaignRefusal::Stale {
                    based_on: None,
                    in_force: Some(_)
                }
            )
        },
    ),
    (
        "measured against another bundle",
        |campaign| {
            let next = manifest_of(&campaign.next);
            signed(with(result(campaign), "based_on", json!(next)))
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::Stale { .. }),
    ),
    (
        "candidate never delivered",
        |campaign| {
            let never = signed_digest_string(
                &campaign
                    .model
                    .bundle("n+2")
                    .identity
                    .manifest_digest()
                    .clone(),
            );
            signed(with(result(campaign), "candidate", json!(never)))
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::NotDelivered { .. }),
    ),
    (
        "candidate delivered for another operator",
        |campaign| {
            let other = OperatorId::new("magnetar", "other", 1, campaign.operator.family());
            campaign
                .model
                .model
                .start_kernel_promotions(&other, target_of(ARCHITECTURE), policy(), windows())
                .expect("starts");
            let mut document = result(campaign);
            document["operator"]["namespace"] = json!("magnetar");
            document["operator"]["name"] = json!("other");
            document["operator"]["version"] = json!(1);
            signed(with(document, "based_on", Value::Null))
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::NotDelivered { .. }),
    ),
    (
        "revoked candidate",
        |campaign| {
            let second = campaign.model.bundle("n+1");
            let revoked = second
                .trust
                .clone()
                .revoke_manifest_digest(second.identity.manifest_digest());
            campaign.model.model.revoke_delivered_kernels(&revoked);
            signed(result(campaign).to_string())
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::CandidateRevoked { .. }),
    ),
    (
        "candidate revoked in the store it is judged by",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            Submission {
                trust: submission
                    .trust
                    .revoke_manifest_digest(campaign.next.record.identity().manifest_digest()),
                ..submission
            }
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::CandidateRevoked { .. }),
    ),
    (
        "candidate's blob revoked in that store",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            let blob = campaign.next.record.identity().blob_digests().next();
            Submission {
                trust: submission
                    .trust
                    .revoke_manifest_digest(blob.expect("the bundle holds a blob")),
                ..submission
            }
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::CandidateRevoked { .. }),
    ),
    (
        "candidate's signer revoked in that store",
        |campaign| {
            let submission = signed(result(campaign).to_string());
            let signature = campaign.model.bundle("n+1").signature;
            Submission {
                trust: submission
                    .trust
                    .revoke_key(signature.expect("signed").key_id.clone()),
                ..submission
            }
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::CandidateRevoked { .. }),
    ),
    (
        "wrong schema",
        |campaign| {
            signed(with(
                result(campaign),
                "schema",
                json!("magnetar.kernel-campaign-result.v2"),
            ))
        },
        |refusal| matches!(refusal, KernelCampaignRefusal::Schema { .. }),
    ),
    (
        "unknown field",
        |campaign| signed(with(result(campaign), "approved", json!(true))),
        |refusal| malformed(refusal, "approved"),
    ),
    (
        "unknown field of the operator",
        |campaign| {
            let mut document = result(campaign);
            document["operator"]["revision"] = json!(2);
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "operator.revision"),
    ),
    (
        "unknown guard",
        |campaign| {
            let mut document = result(campaign);
            document["guards"]["energy"] = document["guards"]["ttft"].clone();
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "energy"),
    ),
    (
        "an array for the document, with a value for each field",
        |campaign| {
            let document = result(campaign);
            let mut values: Vec<_> = DOCUMENT_FIELDS.map(|field| document[field].clone()).into();
            values[0] = json!("another schema");
            signed(Value::Array(values).to_string())
        },
        |refusal| malformed(refusal, "an object is expected"),
    ),
    (
        "an array for a guard",
        |campaign| {
            let mut document = result(campaign);
            document["guards"]["ttft"] = json!([1, false]);
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "an object is expected"),
    ),
    (
        "duplicate key",
        |campaign| {
            let document = result(campaign).to_string();
            signed(document.replacen('{', "{\"gain_permille\":500,", 1))
        },
        |refusal| {
            matches!(
                refusal,
                KernelCampaignRefusal::Document(KernelManifestError::DuplicateKey { .. })
            )
        },
    ),
    (
        "missing field",
        |campaign| {
            let mut document = result(campaign);
            document.as_object_mut().unwrap().remove("interleaved");
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "interleaved"),
    ),
    (
        "missing base",
        |campaign| {
            let mut document = result(campaign);
            document.as_object_mut().unwrap().remove("based_on");
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "based_on"),
    ),
    (
        "missing guard",
        |campaign| {
            let mut document = result(campaign);
            document["guards"].as_object_mut().unwrap().remove("tpot");
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "tpot"),
    ),
    (
        "oversized",
        |campaign| {
            let padding = " ".repeat(8 * 1024 * 1024);
            signed(result(campaign).to_string() + &padding)
        },
        |refusal| {
            matches!(
                refusal,
                KernelCampaignRefusal::Document(KernelManifestError::TooLarge { .. })
            )
        },
    ),
    (
        "id outside the alphabet",
        |campaign| signed(with(result(campaign), "id", json!("campaign 1"))),
        |refusal| malformed(refusal, "id"),
    ),
    (
        "workload outside the alphabet",
        |campaign| signed(with(result(campaign), "workload", json!(""))),
        |refusal| malformed(refusal, "workload"),
    ),
    (
        "digest in upper case",
        |campaign| {
            let upper = manifest_of(&campaign.next)
                .to_uppercase()
                .replace("SHA256", "sha256");
            signed(with(result(campaign), "candidate", json!(upper)))
        },
        |refusal| malformed(refusal, "candidate"),
    ),
    (
        "architecture and CPU both",
        |campaign| {
            let mut document = result(campaign);
            document["target"]["cpu"] = json!({"model": "epyc", "features": []});
            signed(document.to_string())
        },
        |refusal| malformed(refusal, "one of"),
    ),
    (
        "no driver version",
        |campaign| {
            let mut document = result(campaign);
            document["target"]["driver_major"] = json!(0);
            signed(document.to_string())
        },
        |refusal| *refusal == KernelCampaignRefusal::Target(TuningPromotionError::ZeroDriverMajor),
    ),
];

#[test]
fn a_key_authorized_for_campaign_results_promotes_a_result() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let document = result(&campaign).to_string();
    let signature = sign_with(&key(), &document);
    let trust = KernelTrustStore::default().trust_publisher_key_for(
        key().verifying_key().to_bytes(),
        PublisherIdentity::new("optimization-plane"),
        &[SigningPurpose::CampaignResult],
    );
    let record =
        submit(&mut campaign, &document, Some(&signature), &trust, false).expect("admitted");
    assert!(record.promoted);
    campaign.assert_serves(Some(&next));
}

#[test]
fn a_refused_result_changes_neither_what_serves_nor_the_report() {
    for (name, submission, expected) in CASES {
        let mut campaign = start();
        let n = campaign.n.clone();
        let submission = submission(&mut campaign);
        let before = campaign.report();
        let refusal = submit(
            &mut campaign,
            &submission.document,
            submission.signature.as_ref(),
            &submission.trust,
            true,
        )
        .expect_err(name);
        assert!(expected(&refusal), "{name}: {refusal}");
        assert_eq!(campaign.report(), before, "{name}");
        campaign.assert_serves(Some(&n));
    }
}

#[test]
fn a_result_for_an_operator_without_promotions_is_refused() {
    let mut started = start();
    let document = result(&started).to_string();
    let signature = sign_with(&key(), &document);
    let mut model = load();
    let first = model.bundle("n");
    let second = model.bundle("n+1");
    let n = model.deliver(&first);
    model.deliver(&second);
    model.pin(&n);
    assert_eq!(
        model.model.submit_campaign_result(
            &document,
            Some(&signature),
            &signers(),
            FREE_MEMORY,
            true
        ),
        Err(KernelCampaignRefusal::Promotion(
            KernelPromotionError::NotStarted
        ))
    );
    started.model = model;
    let serving = started.serving();
    assert_eq!(serving, BTreeSet::from([n.kernel.name.clone()]));
}

#[test]
fn a_held_operator_refuses_a_signed_result_that_would_promote() {
    let mut by_operator = start();
    let operator = by_operator.operator.clone();
    by_operator
        .model
        .model
        .hold_kernel_promotions(&operator, "frozen")
        .expect("held");
    for mut campaign in [by_operator, start_under_policy("frozen")] {
        let n = campaign.n.clone();
        let document = result(&campaign).to_string();
        let before = campaign.report();
        assert_eq!(
            submit_signed(&mut campaign, &document),
            Err(KernelCampaignRefusal::Promotion(
                KernelPromotionError::Held {
                    reason: "frozen".into()
                }
            ))
        );
        assert_eq!(campaign.report(), before);
        campaign.assert_serves(Some(&n));
    }
}

#[test]
fn a_cpu_target_is_read_with_its_model_and_features() {
    let campaign = start();
    let mut document = result(&campaign);
    let target = document["target"].as_object_mut().unwrap();
    target.remove("architecture");
    target.insert(
        "cpu".into(),
        json!({"model": "epyc", "features": ["avx2", "fma"]}),
    );
    let parsed = KernelCampaignResult::parse(&document.to_string()).expect("parses");
    assert_eq!(
        parsed.target.device(),
        &DeviceTarget::Cpu {
            model: "epyc".into(),
            features: BTreeSet::from(["avx2".into(), "fma".into()]),
        }
    );
}

#[test]
fn a_document_is_read_back_unchanged() {
    let campaign = start();
    let mut cpu = result(&campaign);
    let target = cpu["target"].as_object_mut().unwrap();
    target.remove("architecture");
    let device = json!({"model": "epyc", "features": ["avx2", "fma"]});
    target.insert("cpu".into(), device);
    cpu["based_on"] = Value::Null;
    cpu["requested_privileges"] = json!(["filesystem"]);
    for document in [result(&campaign), cpu] {
        let parsed = KernelCampaignResult::parse(&document.to_string()).expect("parses");
        let written = parsed.document().expect("written");
        assert_eq!(serde_json::from_str::<Value>(&written).unwrap(), document);
        assert_eq!(KernelCampaignResult::parse(&written), Ok(parsed));
    }
}

#[test]
fn a_signature_document_is_read_back_and_verified_as_before() {
    let mut campaign = start();
    let document = result(&campaign).to_string();
    let signature = sign_with(&key(), &document);
    let written = campaign_signature_document(&signature).expect("written");
    let read = parse_campaign_signature(&written);
    assert_eq!(read.as_ref(), Ok(&signature));
    let record = submit(
        &mut campaign,
        &document,
        read.as_ref().ok(),
        &signers(),
        false,
    );
    assert!(record.expect("admitted").promoted);
}

#[test]
fn a_malformed_signature_document_is_refused() {
    let signature = sign_with(&key(), "{}");
    let document: Value =
        serde_json::from_str(&campaign_signature_document(&signature).expect("written"))
            .expect("JSON");
    for (field, value, expected) in [
        ("algorithm", json!("rsa"), "unsupported algorithm 'rsa'"),
        ("signature", json!("ab"), "128 hex digits"),
        ("signature", json!("zz".repeat(64)), "128 hex digits"),
        ("signature", json!("+f".repeat(64)), "128 hex digits"),
        ("signature", Value::Null, "invalid type"),
        ("public_key", json!("ab"), "unknown field `public_key`"),
    ] {
        let refusal = parse_campaign_signature(&with(document.clone(), field, value))
            .expect_err("a malformed signature");
        assert!(malformed(&refusal, expected), "{field}: {refusal:?}");
    }
    for field in ["algorithm", "key_id", "signed_digest", "signature"] {
        let mut without = document.clone();
        without.as_object_mut().unwrap().remove(field);
        let refusal = parse_campaign_signature(&without.to_string()).expect_err("a missing field");
        assert!(malformed(&refusal, field), "{field}: {refusal:?}");
    }
    let values: Vec<_> = ["algorithm", "key_id", "signed_digest", "signature"]
        .map(|field| document[field].clone())
        .into();
    let refusal = parse_campaign_signature(&Value::Array(values).to_string());
    assert!(malformed(
        &refusal.expect_err("an array"),
        "an object is expected"
    ));
    let twice = document
        .to_string()
        .replacen('{', "{\"key_id\":\"other\",", 1);
    assert!(matches!(
        parse_campaign_signature(&twice),
        Err(KernelCampaignRefusal::Document(
            KernelManifestError::DuplicateKey { .. }
        ))
    ));
}
