use std::collections::BTreeMap;

use super::*;
use crate::KernelArtifactTrust;
use crate::kernel_artifact_manifest::{
    KernelManifestLimits, KernelSignatureEnvelope, ValidatedKernelManifest, parse_manifest_json,
};

const COMPILED_BLOB: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000003";
const MODEL_ARTIFACT: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000002";

fn limits() -> KernelManifestLimits {
    KernelManifestLimits::default()
}

/// An envelope of one operator variant (`cpu-avx512`, bundle `first`), one
/// compiled graph variant, and any extra variant text.
fn envelope_text(first: &KernelBlobDigest, extra_variant: &str) -> String {
    format!(
        r#"{{
  "schema": "magnetar:accelerator-package@1",
  "name": "optimized-matmul",
  "version": "1.0.0",
  "semantic_binding": {{ "operator": "magnetar:operator/matmul", "version": 1 }},
  "variants": [
    {{ "id": "cpu-avx512", "kind": "operator-kernel", "provider": "cpu-native",
       "format": "magnetar:cpu-elf@1", "requirements": {{ "features": ["avx512f"] }},
       "bundle": "{first}" }},
    {{ "id": "npu-graph", "kind": "compiled-graph", "provider": "intel-npu",
       "format": "openvino:compiled-model", "blob": "{COMPILED_BLOB}",
       "binding": {{
         "granularity": "instance",
         "model": {{ "artifact": "{MODEL_ARTIFACT}" }},
         "toolchain": {{ "sdk": "s", "compiler": "c", "driver": "d", "runtime": "r" }},
         "accelerator": {{ "vendor": "intel", "generation": "npu4" }},
         "memory": {{ "device_bytes": 1024, "host_bytes": 0 }}
       }} }}{extra_variant}
  ]
}}"#,
        first = first
    )
}

/// A validated bundle whose single artifact implements
/// `magnetar:operator/matmul` version 1, and whose manifest carries a
/// signature when `signed`. The seed makes each bundle's digest distinct.
fn bundle(signed: bool, seed: u8) -> ValidatedKernelManifest {
    let artifact = format!("sha256:{seed:064x}");
    let text = format!(
        r#"{{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {{
      "role": "compiled-kernel",
      "format": "magnetar:cpu-elf@1",
      "digest": "{artifact}",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        {{ "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" }}
      ]
    }}
  ]
}}"#
    );
    let mut manifest = parse_manifest_json(&text, &limits()).expect("bundle manifest parses");
    if signed {
        manifest.trust.signature = Some(signature_over(&manifest.digest()));
    }
    let digest = manifest.digest();
    ValidatedKernelManifest { manifest, digest }
}

fn signature_over(digest: &KernelBlobDigest) -> KernelSignatureEnvelope {
    KernelSignatureEnvelope {
        algorithm: "ed25519".into(),
        key_id: Some("release-key".into()),
        signed_digest: digest.clone(),
        signature_material: KernelBlobDigest::of_bytes(b"material"),
        certificate_chain_reference: None,
    }
}

fn by_digest(
    entries: Vec<ValidatedKernelManifest>,
) -> BTreeMap<KernelBlobDigest, ValidatedKernelManifest> {
    entries
        .into_iter()
        .map(|entry| (entry.digest.clone(), entry))
        .collect()
}

fn resolved(outcome: &VariantOutcome) -> &ResolvedVariant {
    match outcome {
        VariantOutcome::Resolved(resolved) => resolved,
        other => panic!("expected a resolved variant, got {other:?}"),
    }
}

#[test]
fn envelope_parses_with_one_operator_and_one_compiled_graph_variant() {
    let envelope =
        AcceleratorPackageEnvelope::parse(&envelope_text(&bundle(false, 1).digest, ""), &limits())
            .expect("a valid envelope parses");
    assert_eq!(envelope.variants.len(), 2);
    assert_eq!(
        envelope.variants[0].kind,
        AcceleratorVariantKind::OperatorKernel
    );
    assert_eq!(
        envelope.variants[1].kind,
        AcceleratorVariantKind::CompiledGraph
    );
    assert!(envelope.variants[1].binding.is_some());
    assert_eq!(
        envelope.variants[0].requirements.get("features"),
        Some(&vec!["avx512f".to_string()])
    );
}

#[test]
fn duplicate_key_is_rejected_before_any_reference_is_resolved() {
    let text = envelope_text(&bundle(false, 1).digest, "").replacen(
        "\"name\": \"optimized-matmul\",",
        "\"name\": \"optimized-matmul\", \"name\": \"other\",",
        1,
    );
    let outcome = AcceleratorPackageEnvelope::parse(&text, &limits());
    assert!(
        matches!(
            outcome,
            Err(AcceleratorPackageError::Manifest(
                KernelManifestError::DuplicateKey { .. }
            ))
        ),
        "{outcome:?}"
    );
}

#[test]
fn unknown_kind_is_refused() {
    let text = envelope_text(&bundle(false, 1).digest, "").replacen(
        "\"kind\": \"operator-kernel\"",
        "\"kind\": \"cuda-graph\"",
        1,
    );
    assert_eq!(
        AcceleratorPackageEnvelope::parse(&text, &limits()),
        Err(AcceleratorPackageError::UnknownKind {
            variant: "cpu-avx512".into(),
            kind: "cuda-graph".into(),
        })
    );
}

#[test]
fn oversized_envelope_is_refused_by_the_manifest_v1_limit() {
    let small = KernelManifestLimits {
        max_manifest_bytes: 64,
        ..KernelManifestLimits::default()
    };
    assert!(matches!(
        AcceleratorPackageEnvelope::parse(&envelope_text(&bundle(false, 1).digest, ""), &small),
        Err(AcceleratorPackageError::Manifest(
            KernelManifestError::TooLarge { .. }
        ))
    ));
}

#[test]
fn reference_must_match_the_kind() {
    let digest = bundle(false, 1).digest;
    let text = envelope_text(&digest, "").replacen(
        &format!("\"bundle\": \"{digest}\""),
        &format!("\"bundle\": \"{digest}\", \"blob\": \"{digest}\""),
        1,
    );
    assert_eq!(
        AcceleratorPackageEnvelope::parse(&text, &limits()),
        Err(AcceleratorPackageError::ReferenceKindMismatch {
            variant: "cpu-avx512".into(),
            kind: "operator-kernel",
        })
    );
}

#[test]
fn duplicate_variant_ids_are_refused() {
    let digest = bundle(false, 1).digest;
    let extra = format!(
        r#",
    {{ "id": "cpu-avx512", "kind": "operator-kernel", "provider": "cpu-native",
       "format": "magnetar:cpu-elf@1", "bundle": "{digest}" }}"#
    );
    assert_eq!(
        AcceleratorPackageEnvelope::parse(&envelope_text(&digest, &extra), &limits()),
        Err(AcceleratorPackageError::DuplicateVariantId {
            id: "cpu-avx512".into()
        })
    );
}

#[test]
fn signed_envelope_over_an_unsigned_bundle_grants_no_trust() {
    let unsigned = bundle(false, 1);
    let text = envelope_text(&unsigned.digest, "").replacen(
        "\"variants\": [",
        &format!(
            "\"signature\": {{ \"algorithm\": \"ed25519\", \"signed_digest\": \"{}\", \"signature_material\": \"{}\" }},\n  \"variants\": [",
            unsigned.digest, MODEL_ARTIFACT
        ),
        1,
    );
    let envelope = AcceleratorPackageEnvelope::parse(&text, &limits()).expect("parses");
    assert!(envelope.signature.is_some());
    let bundles = by_digest(vec![unsigned]);
    // The verifier accepts every signature: the bundle carries none, and the
    // envelope's signature must not stand in for it.
    let verify = |_: &KernelSignatureEnvelope, _: &KernelBlobDigest| true;
    let outcomes = resolve_operator_variants(&envelope, &bundles, &verify);
    assert_eq!(resolved(&outcomes[0]).trust, KernelArtifactTrust::Untrusted);
}

#[test]
fn each_variant_takes_its_own_bundle_trust_independently() {
    let unsigned = bundle(false, 1);
    let signed = bundle(true, 2);
    let extra = format!(
        r#",
    {{ "id": "cpu-avx2", "kind": "operator-kernel", "provider": "cpu-native",
       "format": "magnetar:cpu-elf@1", "bundle": "{}" }}"#,
        signed.digest
    );
    let envelope =
        AcceleratorPackageEnvelope::parse(&envelope_text(&unsigned.digest, &extra), &limits())
            .expect("parses");
    let signed_digest = signed.digest.clone();
    let bundles = by_digest(vec![unsigned, signed]);
    let verify =
        move |_: &KernelSignatureEnvelope, digest: &KernelBlobDigest| *digest == signed_digest;
    let outcomes = resolve_operator_variants(&envelope, &bundles, &verify);
    assert_eq!(resolved(&outcomes[0]).trust, KernelArtifactTrust::Untrusted);
    assert_eq!(resolved(&outcomes[2]).trust, KernelArtifactTrust::Trusted);
}

#[test]
fn a_bundle_missing_from_the_lot_pipeline_is_refused_not_guessed() {
    let absent = bundle(false, 7).digest;
    let envelope =
        AcceleratorPackageEnvelope::parse(&envelope_text(&absent, ""), &limits()).expect("parses");
    let outcomes = resolve_operator_variants(&envelope, &BTreeMap::new(), &|_, _| true);
    assert_eq!(
        outcomes[0],
        VariantOutcome::Refused {
            variant_id: "cpu-avx512".into(),
            reason: VariantRefusal::BundleNotResolved { bundle: absent },
        }
    );
}

#[test]
fn a_verified_signature_on_the_bundle_is_what_makes_it_trusted() {
    let signed = bundle(true, 3);
    let envelope = AcceleratorPackageEnvelope::parse(&envelope_text(&signed.digest, ""), &limits())
        .expect("parses");
    let bundles = by_digest(vec![signed]);
    let accept = |_: &KernelSignatureEnvelope, _: &KernelBlobDigest| true;
    let reject = |_: &KernelSignatureEnvelope, _: &KernelBlobDigest| false;
    assert_eq!(
        resolved(&resolve_operator_variants(&envelope, &bundles, &accept)[0]).trust,
        KernelArtifactTrust::Trusted
    );
    assert_eq!(
        resolved(&resolve_operator_variants(&envelope, &bundles, &reject)[0]).trust,
        KernelArtifactTrust::Untrusted
    );
}

#[test]
fn compiled_graph_is_never_an_operator_candidate() {
    let signed = bundle(true, 4);
    let envelope = AcceleratorPackageEnvelope::parse(&envelope_text(&signed.digest, ""), &limits())
        .expect("parses");
    let bundles = by_digest(vec![signed]);
    let outcomes = resolve_operator_variants(&envelope, &bundles, &|_, _| true);
    assert_eq!(
        outcomes[1],
        VariantOutcome::Refused {
            variant_id: "npu-graph".into(),
            reason: VariantRefusal::NotAnOperatorKernel,
        }
    );
    let operators: Vec<&str> = envelope
        .variants_of_kind(AcceleratorVariantKind::OperatorKernel)
        .map(|variant| variant.id.as_str())
        .collect();
    assert_eq!(operators, vec!["cpu-avx512"]);
    assert_eq!(
        envelope
            .variants_of_kind(AcceleratorVariantKind::CompiledGraph)
            .count(),
        1
    );
}

#[test]
fn operator_variant_whose_bundle_implements_another_operator_is_refused() {
    let mut other = bundle(true, 5);
    let text = r#"{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {
      "role": "compiled-kernel",
      "format": "magnetar:cpu-elf@1",
      "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000005",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        { "namespace": "magnetar:operator", "name": "softmax", "version": 1, "family": "linear-algebra" }
      ]
    }
  ]
}"#;
    other.manifest = parse_manifest_json(text, &limits()).expect("parses");
    other.digest = other.manifest.digest();
    let envelope = AcceleratorPackageEnvelope::parse(&envelope_text(&other.digest, ""), &limits())
        .expect("parses");
    let outcomes = resolve_operator_variants(&envelope, &by_digest(vec![other]), &|_, _| true);
    assert_eq!(
        outcomes[0],
        VariantOutcome::Refused {
            variant_id: "cpu-avx512".into(),
            reason: VariantRefusal::SemanticBindingMismatch,
        }
    );
}

#[test]
fn canonical_digest_ignores_key_order_and_whitespace() {
    let digest = bundle(false, 1).digest;
    let envelope =
        AcceleratorPackageEnvelope::parse(&envelope_text(&digest, ""), &limits()).expect("parses");
    let reordered = format!(
        r#"{{"variants":[{{"bundle":"{digest}","format":"magnetar:cpu-elf@1","requirements":{{"features":["avx512f"]}},"provider":"cpu-native","kind":"operator-kernel","id":"cpu-avx512"}},{{"blob":"{COMPILED_BLOB}","binding":{{"toolchain":{{"runtime":"r","driver":"d","compiler":"c","sdk":"s"}},"accelerator":{{"generation":"npu4","vendor":"intel"}},"granularity":"instance","memory":{{"host_bytes":0,"device_bytes":1024}},"model":{{"artifact":"{MODEL_ARTIFACT}"}}}},"format":"openvino:compiled-model","provider":"intel-npu","kind":"compiled-graph","id":"npu-graph"}}],"semantic_binding":{{"version":1,"operator":"magnetar:operator/matmul"}},"version":"1.0.0","name":"optimized-matmul","schema":"magnetar:accelerator-package@1"}}"#
    );
    let again = AcceleratorPackageEnvelope::parse(&reordered, &limits()).expect("parses");
    assert_eq!(envelope.digest(), again.digest());
    let canonical = envelope.canonical_bytes().expect("canonical");
    let round = AcceleratorPackageEnvelope::parse(
        std::str::from_utf8(&canonical).expect("utf8"),
        &limits(),
    )
    .expect("canonical bytes parse");
    assert_eq!(round, envelope);
}

#[test]
fn fused_kernel_resolves_only_against_a_bundle_with_a_fused_binding() {
    let single = bundle(true, 6);
    let fused_text = r#"{
  "schema": "magnetar:kernel-manifest@1.0",
  "artifacts": [
    {
      "role": "compiled-kernel",
      "format": "magnetar:cpu-elf@1",
      "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000007",
      "size": 4,
      "storage_mode": "embedded",
      "operators": [
        { "namespace": "magnetar:operator", "name": "matmul", "version": 1, "family": "linear-algebra" },
        { "namespace": "magnetar:operator", "name": "silu", "version": 1, "family": "activation" }
      ]
    }
  ]
}"#;
    let mut fused = bundle(true, 7);
    fused.manifest = parse_manifest_json(fused_text, &limits()).expect("fused manifest parses");
    fused.digest = fused.manifest.digest();
    let fused_variant = format!(
        r#",
    {{ "id": "cpu-fused", "kind": "fused-kernel", "provider": "cpu-native",
       "format": "magnetar:cpu-elf@1", "bundle": "{}" }}"#,
        fused.digest
    );
    let envelope = AcceleratorPackageEnvelope::parse(
        &envelope_text(&single.digest, &fused_variant),
        &limits(),
    )
    .expect("parses");
    let bundles = by_digest(vec![single.clone(), fused.clone()]);
    let outcomes = resolve_operator_variants(&envelope, &bundles, &|_, _| true);
    assert_eq!(
        resolved(&outcomes[2]).kind,
        AcceleratorVariantKind::FusedKernel
    );
    assert_eq!(resolved(&outcomes[2]).bundle, fused.digest);

    // A single-Operator bundle cannot stand in for a fused kernel.
    let wrong = format!(
        r#",
    {{ "id": "cpu-fused-wrong", "kind": "fused-kernel", "provider": "cpu-native",
       "format": "magnetar:cpu-elf@1", "bundle": "{}" }}"#,
        single.digest
    );
    let envelope =
        AcceleratorPackageEnvelope::parse(&envelope_text(&single.digest, &wrong), &limits())
            .expect("parses");
    let outcomes = resolve_operator_variants(&envelope, &bundles, &|_, _| true);
    assert_eq!(
        outcomes[2],
        VariantOutcome::Refused {
            variant_id: "cpu-fused-wrong".into(),
            reason: VariantRefusal::SemanticBindingMismatch,
        }
    );
}
