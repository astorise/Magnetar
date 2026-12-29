//! Kept in its own file so coverage tooling classifies it as test source.

use std::fs;

use magnetar_core::artifact_signature::key_id_for;

use super::*;
use crate::kernel_bundle_directory::tests::{Scratch, configured, put, runtime};
use crate::kernel_delivery::tests::{Delivery, delivery};
use crate::kernel_delivery::{
    DeliveredKernel, KernelDeliveryError, KernelDeliveryRequest, KernelDeliveryStep,
};
use crate::kernel_execution_trust::KernelTrustStore;
use crate::kernel_qualification::ShapeEnvelope;

fn json_of(document: &str) -> Value {
    serde_json::from_str(document).expect("JSON")
}

fn with(mut document: Value, field: &str, value: Value) -> String {
    document[field] = value;
    document.to_string()
}

fn without(mut document: Value, field: &str) -> String {
    document.as_object_mut().unwrap().remove(field);
    document.to_string()
}

fn malformed_by<T: fmt::Debug>(read: Result<T, KernelDocumentError>, naming: &str) {
    match read {
        Err(KernelDocumentError::Malformed { reason }) if reason.contains(naming) => {}
        other => panic!("not refused by {naming:?}: {other:?}"),
    }
}

#[test]
fn a_malformed_signature_document_is_refused() {
    let signature = delivery("signature").signature.expect("signed");
    let document = json_of(&kernel_signature_document(&signature).expect("written"));
    for (field, value, expected) in [
        ("algorithm", json!("rsa"), "unsupported algorithm 'rsa'"),
        ("signature", json!("ab"), "128 hex digits"),
        ("signature", json!("zz".repeat(64)), "128 hex digits"),
        ("signature", json!("+f".repeat(64)), "128 hex digits"),
        ("signature", Value::Null, "invalid type"),
        ("public_key", json!("ab"), "unknown field `public_key`"),
    ] {
        malformed_by(
            parse_kernel_signature(&with(document.clone(), field, value)),
            expected,
        );
    }
    let fields = ["algorithm", "key_id", "signed_digest", "signature"];
    for field in fields {
        malformed_by(
            parse_kernel_signature(&without(document.clone(), field)),
            field,
        );
    }
    let values = fields.map(|field| document[field].clone()).to_vec();
    malformed_by(
        parse_kernel_signature(&Value::Array(values).to_string()),
        "an object is expected",
    );
    let twice = document
        .to_string()
        .replacen('{', "{\"key_id\":\"other\",", 1);
    assert!(matches!(
        parse_kernel_signature(&twice),
        Err(KernelDocumentError::Document(
            KernelManifestError::DuplicateKey { .. }
        ))
    ));
}

/// The text of each file an operator has for one bundle, beside the bundle.
struct Files {
    trust: String,
    signature: String,
    evidence: String,
}

impl Files {
    fn of(delivery: &Delivery) -> Self {
        let keys = delivery.trust.trusted_publisher_keys.values();
        let entries: String = keys
            .map(|(key, publisher)| {
                let hex: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
                format!(
                    "  {}:\n    public_key: {hex}\n    publisher:\n      name: {}\n",
                    key_id_for(key),
                    publisher.name
                )
            })
            .collect();
        Self {
            trust: format!(
                "schema: magnetar-component-trust\nschema_version: 1\ntrusted_publisher_keys:\n{entries}"
            ),
            signature: kernel_signature_document(delivery.signature.as_ref().expect("signed"))
                .expect("written"),
            evidence: qualification_evidence_document(&delivery.evidence[0]).expect("written"),
        }
    }

    /// Writes the files and the bundle, then delivers what is read back. The
    /// operator that the bundle implements is the one its evidence names.
    fn deliver(&self, delivery: &Delivery) -> Result<DeliveredKernel, KernelDeliveryError> {
        let digest = &delivery.identity.manifest_digest().value;
        let scratch = Scratch::new(&format!("documents-{digest}"));
        let through_a_file = |name: &str, text: &str| {
            let path = scratch.0.join(name);
            fs::write(&path, text).expect("writes");
            fs::read_to_string(path).expect("reads")
        };
        let trust = through_a_file("trust.yaml", &self.trust);
        let signature = through_a_file("signature.json", &self.signature);
        let evidence = through_a_file("evidence.json", &self.evidence);
        let directory = scratch.dir("bundles");
        put(&directory, delivery, delivery);
        let (mut runtime, _) = runtime(configured(delivery, &[&directory]));
        let (source, descriptor) = runtime
            .resolve_kernel_bundle(delivery.identity.manifest_digest())
            .expect("resolved");
        let evidence = parse_qualification_evidence(&evidence).expect("evidence");
        let operator = evidence.operator.clone();
        runtime.deliver_kernel(
            &KernelDeliveryRequest {
                source: &source,
                descriptor: &descriptor,
                trust: &KernelTrustStore::from_trust_store_document(&trust).expect("a store"),
                signature: Some(&parse_kernel_signature(&signature).expect("a signature")),
                evidence: &[evidence],
                operator,
                ..delivery.request()
            },
            &mut || 0,
        )
    }
}

#[test]
fn a_kernel_is_delivered_from_files_alone() {
    let delivery = delivery("from files");
    let delivered = Files::of(&delivery).deliver(&delivery).expect("delivered");
    assert_eq!(delivered.record.identity(), &delivery.identity);
    assert_eq!(delivered.operator, delivery.operator);
}

#[test]
fn evidence_read_from_a_file_refuses_as_the_bench_said() {
    let delivery = delivery("rejected");
    let files = Files::of(&delivery);
    for (evidence, changed) in [
        (
            with(json_of(&files.evidence), "status", json!("rejected")),
            "rejected",
        ),
        (
            with(json_of(&files.evidence), "suite", json!("another@1")),
            "of another suite",
        ),
        (
            with(json_of(&files.evidence), "architecture", json!("sm_00")),
            "of another architecture",
        ),
    ] {
        let files = Files {
            evidence,
            ..Files::of(&delivery)
        };
        let error = files.deliver(&delivery).expect_err(changed);
        assert_eq!(error.step, KernelDeliveryStep::Qualification, "{changed}");
    }
}

type Settle = fn(&mut QualificationRecord);

/// The evidence of `delivery("settled")` once `settle` changed its record.
fn evidence_after(settle: Settle) -> KernelQualificationEvidence {
    let mut evidence = delivery("settled").evidence.remove(0);
    let QualificationRecord {
        identity,
        profile,
        oracle,
        ..
    } = evidence.record;
    evidence.record = QualificationRecord::new(identity, profile, oracle);
    settle(&mut evidence.record);
    evidence
}

fn qualify(record: &mut QualificationRecord) {
    record.start_qualifying().unwrap();
    record.mark_qualified(None).unwrap();
}

#[test]
fn an_evidence_document_is_read_back_unchanged() {
    let settled: [Settle; 5] = [
        qualify,
        |record| {
            record.start_qualifying().unwrap();
            record.reject().unwrap();
        },
        |record| {
            qualify(record);
            record.revoke("wrong on \"NaN\"\n").unwrap();
        },
        |record| {
            qualify(record);
            record.expire("driver major version change").unwrap();
        },
        |record| {
            record.identity.dtype = [ComputeDType::BrainFloat16].into();
            qualify(record);
        },
    ];
    for settle in settled {
        let evidence = evidence_after(settle);
        let document = qualification_evidence_document(&evidence).expect("written");
        assert_eq!(parse_qualification_evidence(&document), Ok(evidence));
    }
}

#[test]
fn evidence_that_its_document_cannot_say_is_not_written() {
    let beyond: [(&str, Settle); 6] = [
        ("limited to some shapes", |record| {
            record.start_qualifying().unwrap();
            record
                .mark_qualified(Some(ShapeEnvelope::default()))
                .unwrap();
        }),
        ("not settled", |record| record.start_qualifying().unwrap()),
        ("of two dtypes", |record| {
            record.identity.dtype.insert(ComputeDType::BrainFloat16);
            qualify(record);
        }),
        ("of another dtype", |record| {
            record.identity.dtype = [ComputeDType::Float16].into();
            qualify(record);
        }),
        ("of no layout", |record| {
            record.identity.layout.clear();
            qualify(record);
        }),
        ("of one toolchain", |record| {
            record.identity.compiler_toolchain_fingerprint = Some("nvrtc 13.5".into());
            qualify(record);
        }),
    ];
    for (what, settle) in beyond {
        let written = qualification_evidence_document(&evidence_after(settle));
        assert_eq!(written, Err(unwritable()), "{what}");
    }
}

#[test]
fn a_malformed_evidence_document_is_refused() {
    let document = json_of(&Files::of(&delivery("malformed")).evidence);
    for (field, value, expected) in [
        ("manifest", json!("sha256:ab"), "manifest is not"),
        ("blobs", json!(["ab"]), "blobs is not"),
        ("blobs", json!([]), "not one of the bundle's blobs"),
        ("artifact", json!("sha512:ab"), "artifact is not"),
        (
            "artifact",
            json!(format!("sha256:{}", "0".repeat(64))),
            "not one of the bundle's blobs",
        ),
        ("dtype", json!("f64"), "unknown variant `f64`"),
        ("layout", json!("strided"), "unknown variant `strided`"),
        ("status", json!("qualifying"), "unknown variant"),
        ("status", json!("revoked"), "has a reason"),
        ("status", json!("expired"), "has a reason"),
        ("reason", json!("none"), "no other has one"),
        ("profile", json!("baseline-correctness@1"), "invalid type"),
        ("envelope", json!("[1, 4]"), "unknown field `envelope`"),
    ] {
        malformed_by(
            parse_qualification_evidence(&with(document.clone(), field, value)),
            expected,
        );
    }
    let mut operator = document["operator"].clone();
    operator["shape"] = json!("4");
    malformed_by(
        parse_qualification_evidence(&with(document.clone(), "operator", operator)),
        "unknown field `operator.shape`",
    );
    for field in document.as_object().expect("an object").keys() {
        malformed_by(
            parse_qualification_evidence(&without(document.clone(), field)),
            field,
        );
    }
    let other = with(
        document,
        "schema",
        json!("magnetar.kernel-campaign-result.v1"),
    );
    assert_eq!(
        parse_qualification_evidence(&other),
        Err(KernelDocumentError::Schema {
            schema: "magnetar.kernel-campaign-result.v1".into()
        })
    );
}
