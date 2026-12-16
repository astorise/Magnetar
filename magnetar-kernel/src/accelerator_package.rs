//! Accelerator Package Envelope (`prepare-compiled-graph-artifacts` tasks 1.1
//! and 1.2; design D1; spec `accelerator-package`).
//!
//! An envelope groups the variants of one semantic binding across Providers
//! and kinds:
//!
//! - `operator-kernel` and `fused-kernel` variants reference a Kernel Exchange
//!   Bundle by its manifest digest;
//! - `compiled-graph` variants reference a blob and carry a
//!   [`CompiledGraphBinding`] (see [`crate::compiled_graph`]).
//!
//! The envelope grants nothing. Its own signature is parsed and kept, but it
//! never decides trust, qualification or selection: each operator variant is
//! resolved to its bundle and takes that bundle's trust decision, unchanged,
//! through lots 0 to 2 ([`resolve_operator_variants`]). A compiled graph is
//! never an operator kernel candidate, and an operator kernel is never a graph
//! segment.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::compiled_graph::{
    CompiledGraphBinding, CompiledGraphError, array_of, digest_of, digest_value, known_fields,
    object_of, required, string_of, u32_of,
};
use crate::kernel_artifact_manifest::{
    KernelBlobDigest, KernelManifestError, KernelManifestLimits, KernelSignatureEnvelope,
    ValidatedKernelManifest, scan_manifest_structure,
};
use crate::{KernelArtifactTrust, evaluate_artifact_trust};

/// The schema of an accelerator package envelope.
pub const ACCELERATOR_PACKAGE_SCHEMA: &str = "magnetar:accelerator-package@1";

/// The kind of a variant. Kinds are not interchangeable (see the module doc).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AcceleratorVariantKind {
    OperatorKernel,
    FusedKernel,
    CompiledGraph,
}

impl AcceleratorVariantKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::OperatorKernel => "operator-kernel",
            Self::FusedKernel => "fused-kernel",
            Self::CompiledGraph => "compiled-graph",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "operator-kernel" => Self::OperatorKernel,
            "fused-kernel" => Self::FusedKernel,
            "compiled-graph" => Self::CompiledGraph,
            _ => return None,
        })
    }

    /// Whether the kind is a kernel, resolved to a bundle (not a graph).
    pub const fn is_operator(self) -> bool {
        matches!(self, Self::OperatorKernel | Self::FusedKernel)
    }
}

/// What a variant points at: a Kernel Exchange Bundle by manifest digest, or a
/// content-addressed blob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcceleratorVariantReference {
    Bundle(KernelBlobDigest),
    Blob(KernelBlobDigest),
}

/// One variant of an envelope. `requirements` and `provider` are inputs to
/// eligibility, never decisions.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceleratorVariant {
    pub id: String,
    pub kind: AcceleratorVariantKind,
    pub provider: String,
    pub format: String,
    pub requirements: BTreeMap<String, Vec<String>>,
    pub reference: AcceleratorVariantReference,
    pub binding: Option<CompiledGraphBinding>,
}

/// The semantic binding an envelope groups: one Operator, `namespace/name`
/// and a version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticBindingRef {
    pub namespace: String,
    pub name: String,
    pub version: u32,
}

/// A parsed accelerator package envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceleratorPackageEnvelope {
    pub name: String,
    pub version: String,
    pub semantic_binding: SemanticBindingRef,
    pub variants: Vec<AcceleratorVariant>,
    /// The envelope's own signature. Recorded only: it never grants trust.
    pub signature: Option<KernelSignatureEnvelope>,
}

/// Why an envelope, or one of its variants, is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum AcceleratorPackageError {
    /// Size, nesting, duplicate-key or JSON failures, from manifest v1's parser.
    Manifest(KernelManifestError),
    SchemaUnsupported {
        schema: String,
    },
    Malformed {
        field: String,
        reason: String,
    },
    UnknownField {
        field: String,
    },
    UnknownKind {
        variant: String,
        kind: String,
    },
    DuplicateVariantId {
        id: String,
    },
    ReferenceKindMismatch {
        variant: String,
        kind: &'static str,
    },
    TooManyVariants {
        limit: usize,
    },
    Compiled(CompiledGraphError),
}

/// Why one variant does not resolve to an operator candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VariantRefusal {
    /// A compiled graph is never an operator kernel candidate.
    NotAnOperatorKernel,
    BundleNotResolved {
        bundle: KernelBlobDigest,
    },
    SemanticBindingMismatch,
}

/// The result of resolving one operator variant. Trust is the bundle's own
/// decision under the production policy; the envelope adds nothing to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedVariant {
    pub variant_id: String,
    pub kind: AcceleratorVariantKind,
    pub provider: String,
    pub bundle: KernelBlobDigest,
    pub trust: KernelArtifactTrust,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VariantOutcome {
    Resolved(ResolvedVariant),
    Refused {
        variant_id: String,
        reason: VariantRefusal,
    },
}

impl AcceleratorPackageEnvelope {
    /// Checks the envelope's own consistency: unique variant ids, the kind and
    /// reference of each variant agreeing, and a valid compiled-graph binding.
    pub fn validate(&self) -> Result<(), AcceleratorPackageError> {
        non_empty(&self.name, "name")?;
        non_empty(&self.version, "version")?;
        non_empty(
            &self.semantic_binding.namespace,
            "semantic_binding.operator",
        )?;
        non_empty(&self.semantic_binding.name, "semantic_binding.operator")?;
        if self.variants.len() > KernelManifestLimits::default().max_artifacts {
            return Err(AcceleratorPackageError::TooManyVariants {
                limit: KernelManifestLimits::default().max_artifacts,
            });
        }
        let mut ids = BTreeSet::new();
        for variant in &self.variants {
            if !ids.insert(variant.id.as_str()) {
                return Err(AcceleratorPackageError::DuplicateVariantId {
                    id: variant.id.clone(),
                });
            }
            non_empty(&variant.id, "variants[].id")?;
            non_empty(&variant.provider, "variants[].provider")?;
            non_empty(&variant.format, "variants[].format")?;
            match (variant.kind, &variant.reference, &variant.binding) {
                (kind, AcceleratorVariantReference::Bundle(_), None) if kind.is_operator() => {}
                (
                    AcceleratorVariantKind::CompiledGraph,
                    AcceleratorVariantReference::Blob(_),
                    Some(binding),
                ) => {
                    binding
                        .validate()
                        .map_err(AcceleratorPackageError::Compiled)?;
                }
                (kind, _, _) => {
                    return Err(AcceleratorPackageError::ReferenceKindMismatch {
                        variant: variant.id.clone(),
                        kind: kind.id(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The variants of one kind, in envelope order. Operator selection asks
    /// for the operator kinds only; segment substitution asks for
    /// `compiled-graph` only.
    pub fn variants_of_kind(
        &self,
        kind: AcceleratorVariantKind,
    ) -> impl Iterator<Item = &AcceleratorVariant> {
        self.variants
            .iter()
            .filter(move |variant| variant.kind == kind)
    }

    /// The canonical JSON bytes of the envelope: sorted keys, compact form.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, AcceleratorPackageError> {
        let value = self.to_canonical_value()?;
        Ok(serde_json::to_vec(&value).expect("canonical envelope is always representable as JSON"))
    }

    /// The envelope's content digest over its canonical bytes.
    pub fn digest(&self) -> Result<KernelBlobDigest, AcceleratorPackageError> {
        Ok(KernelBlobDigest::of_bytes(&self.canonical_bytes()?))
    }

    fn to_canonical_value(&self) -> Result<Value, AcceleratorPackageError> {
        let mut root = Map::new();
        root.insert(
            "schema".into(),
            Value::String(ACCELERATOR_PACKAGE_SCHEMA.into()),
        );
        root.insert("name".into(), Value::String(self.name.clone()));
        root.insert("version".into(), Value::String(self.version.clone()));
        let mut binding = Map::new();
        binding.insert(
            "operator".into(),
            Value::String(format!(
                "{}/{}",
                self.semantic_binding.namespace, self.semantic_binding.name
            )),
        );
        binding.insert("version".into(), Value::from(self.semantic_binding.version));
        root.insert("semantic_binding".into(), Value::Object(binding));
        let mut variants = Vec::with_capacity(self.variants.len());
        for variant in &self.variants {
            let mut entry = Map::new();
            entry.insert("id".into(), Value::String(variant.id.clone()));
            entry.insert("kind".into(), Value::String(variant.kind.id().into()));
            entry.insert("provider".into(), Value::String(variant.provider.clone()));
            entry.insert("format".into(), Value::String(variant.format.clone()));
            if !variant.requirements.is_empty() {
                let requirements: Map<String, Value> = variant
                    .requirements
                    .iter()
                    .map(|(key, values)| {
                        (
                            key.clone(),
                            Value::Array(values.iter().cloned().map(Value::String).collect()),
                        )
                    })
                    .collect();
                entry.insert("requirements".into(), Value::Object(requirements));
            }
            match &variant.reference {
                AcceleratorVariantReference::Bundle(digest) => {
                    entry.insert("bundle".into(), digest_value(digest));
                }
                AcceleratorVariantReference::Blob(digest) => {
                    entry.insert("blob".into(), digest_value(digest));
                }
            }
            if let Some(binding) = &variant.binding {
                entry.insert(
                    "binding".into(),
                    binding
                        .to_canonical_value()
                        .map_err(AcceleratorPackageError::Compiled)?,
                );
            }
            variants.push(Value::Object(entry));
        }
        root.insert("variants".into(), Value::Array(variants));
        if let Some(signature) = &self.signature {
            root.insert("signature".into(), signature_value(signature));
        }
        Ok(Value::Object(root))
    }

    /// Parses untrusted envelope JSON. The order is the one of manifest v1:
    /// size limit, then the duplicate-key and nesting scan, then the JSON
    /// value, then the fields. Nothing is resolved here.
    pub fn parse(
        text: &str,
        limits: &KernelManifestLimits,
    ) -> Result<Self, AcceleratorPackageError> {
        if text.len() > limits.max_manifest_bytes {
            return Err(AcceleratorPackageError::Manifest(
                KernelManifestError::TooLarge {
                    limit: limits.max_manifest_bytes,
                    actual: text.len(),
                },
            ));
        }
        scan_manifest_structure(text, limits).map_err(AcceleratorPackageError::Manifest)?;
        let value: Value = serde_json::from_str(text).map_err(|error| {
            AcceleratorPackageError::Manifest(KernelManifestError::InvalidJson {
                reason: error.to_string(),
            })
        })?;
        let root = object(&value, "envelope")?;
        let schema = string(root, "schema", "envelope")?;
        if schema != ACCELERATOR_PACKAGE_SCHEMA {
            return Err(AcceleratorPackageError::SchemaUnsupported {
                schema: schema.into(),
            });
        }
        known_fields(
            root,
            "envelope",
            &[
                "schema",
                "name",
                "version",
                "semantic_binding",
                "variants",
                "signature",
            ],
        )
        .map_err(|error| {
            map_field_error(error, |field| AcceleratorPackageError::UnknownField {
                field,
            })
        })?;
        let binding = object(
            required_field(root, "semantic_binding")?,
            "semantic_binding",
        )?;
        known_fields(binding, "semantic_binding", &["operator", "version"]).map_err(|error| {
            map_field_error(error, |field| AcceleratorPackageError::UnknownField {
                field,
            })
        })?;
        let operator = string(binding, "operator", "semantic_binding")?;
        let (namespace, name) = operator
            .rsplit_once('/')
            .ok_or_else(|| malformed("semantic_binding.operator", "expected 'namespace/name'"))?;
        let variants_value = array(required_field(root, "variants")?, "variants")?;
        if variants_value.len() > limits.max_artifacts {
            return Err(AcceleratorPackageError::TooManyVariants {
                limit: limits.max_artifacts,
            });
        }
        let variants = variants_value
            .iter()
            .map(parse_variant)
            .collect::<Result<Vec<_>, _>>()?;
        let signature = root.get("signature").map(parse_signature).transpose()?;
        let envelope = Self {
            name: string(root, "name", "envelope")?.into(),
            version: string(root, "version", "envelope")?.into(),
            semantic_binding: SemanticBindingRef {
                namespace: namespace.into(),
                name: name.into(),
                version: u32_of(binding, "version", "semantic_binding")
                    .map_err(AcceleratorPackageError::Compiled)?,
            },
            variants,
            signature,
        };
        envelope.validate()?;
        Ok(envelope)
    }
}

/// Resolves every operator variant of `envelope` to its bundle, independently
/// of the others. `bundles` holds the bundles that passed the lot 0 to 2
/// pipeline, keyed by manifest digest; a variant whose bundle is absent is
/// refused. A variant is trusted only when its bundle's own signature verifies
/// under `verify_signature` (the production policy); the envelope's signature
/// and the variant's requirements never enter that decision. A compiled graph
/// is refused as an operator candidate.
pub fn resolve_operator_variants(
    envelope: &AcceleratorPackageEnvelope,
    bundles: &BTreeMap<KernelBlobDigest, ValidatedKernelManifest>,
    verify_signature: &dyn Fn(&KernelSignatureEnvelope, &KernelBlobDigest) -> bool,
) -> Vec<VariantOutcome> {
    envelope
        .variants
        .iter()
        .map(|variant| resolve_one(envelope, variant, bundles, verify_signature))
        .collect()
}

fn resolve_one(
    envelope: &AcceleratorPackageEnvelope,
    variant: &AcceleratorVariant,
    bundles: &BTreeMap<KernelBlobDigest, ValidatedKernelManifest>,
    verify_signature: &dyn Fn(&KernelSignatureEnvelope, &KernelBlobDigest) -> bool,
) -> VariantOutcome {
    let refused = |reason| VariantOutcome::Refused {
        variant_id: variant.id.clone(),
        reason,
    };
    if !variant.kind.is_operator() {
        return refused(VariantRefusal::NotAnOperatorKernel);
    }
    let AcceleratorVariantReference::Bundle(digest) = &variant.reference else {
        return refused(VariantRefusal::NotAnOperatorKernel);
    };
    let Some(validated) = bundles.get(digest) else {
        return refused(VariantRefusal::BundleNotResolved {
            bundle: digest.clone(),
        });
    };
    if !bundle_implements(validated, envelope, variant.kind) {
        return refused(VariantRefusal::SemanticBindingMismatch);
    }
    let policy_approved = validated
        .manifest
        .trust
        .signature
        .as_ref()
        .is_some_and(|signature| verify_signature(signature, &validated.digest));
    VariantOutcome::Resolved(ResolvedVariant {
        variant_id: variant.id.clone(),
        kind: variant.kind,
        provider: variant.provider.clone(),
        bundle: validated.digest.clone(),
        trust: evaluate_artifact_trust(policy_approved),
    })
}

/// Whether one artifact of the bundle carries exactly the envelope's Operator
/// as its primary Operator. A fused kernel carries more than one Operator, an
/// operator kernel exactly one.
fn bundle_implements(
    bundle: &ValidatedKernelManifest,
    envelope: &AcceleratorPackageEnvelope,
    kind: AcceleratorVariantKind,
) -> bool {
    let binding = &envelope.semantic_binding;
    bundle.manifest.artifacts.iter().any(|artifact| {
        artifact.semantic_binding.as_ref().is_some_and(|semantic| {
            let Some(primary) = semantic.operators.first() else {
                return false;
            };
            let arity_matches = match kind {
                AcceleratorVariantKind::FusedKernel => semantic.operators.len() > 1,
                _ => semantic.operators.len() == 1,
            };
            arity_matches
                && primary.namespace() == binding.namespace
                && primary.name() == binding.name
                && primary.version() == binding.version
        })
    })
}

fn parse_variant(value: &Value) -> Result<AcceleratorVariant, AcceleratorPackageError> {
    let object = object(value, "variants[]")?;
    known_fields(
        object,
        "variants[]",
        &[
            "id",
            "kind",
            "provider",
            "format",
            "requirements",
            "bundle",
            "blob",
            "binding",
        ],
    )
    .map_err(|error| {
        map_field_error(error, |field| AcceleratorPackageError::UnknownField {
            field,
        })
    })?;
    let id = string(object, "id", "variants[]")?.to_string();
    let kind_text = string(object, "kind", "variants[]")?;
    let kind = AcceleratorVariantKind::parse(kind_text).ok_or_else(|| {
        AcceleratorPackageError::UnknownKind {
            variant: id.clone(),
            kind: kind_text.into(),
        }
    })?;
    let requirements = match object.get("requirements") {
        None => BTreeMap::new(),
        Some(value) => {
            let requirements = object_of(value, "variants[].requirements")
                .map_err(AcceleratorPackageError::Compiled)?;
            let mut parsed = BTreeMap::new();
            for (key, values) in requirements {
                let values = array(values, "variants[].requirements")?
                    .iter()
                    .map(|value| {
                        value
                            .as_str()
                            .map(str::to_string)
                            .ok_or_else(|| malformed("variants[].requirements", "expected strings"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                parsed.insert(key.clone(), values);
            }
            parsed
        }
    };
    let (reference, binding) = match kind {
        AcceleratorVariantKind::CompiledGraph => {
            if object.contains_key("bundle") {
                return Err(AcceleratorPackageError::ReferenceKindMismatch {
                    variant: id,
                    kind: kind.id(),
                });
            }
            let blob = digest_of(required_field(object, "blob")?, "variants[].blob")
                .map_err(AcceleratorPackageError::Compiled)?;
            let binding = CompiledGraphBinding::from_json(required_field(object, "binding")?)
                .map_err(AcceleratorPackageError::Compiled)?;
            (AcceleratorVariantReference::Blob(blob), Some(binding))
        }
        _ => {
            if object.contains_key("blob") || object.contains_key("binding") {
                return Err(AcceleratorPackageError::ReferenceKindMismatch {
                    variant: id,
                    kind: kind.id(),
                });
            }
            let bundle = digest_of(required_field(object, "bundle")?, "variants[].bundle")
                .map_err(AcceleratorPackageError::Compiled)?;
            (AcceleratorVariantReference::Bundle(bundle), None)
        }
    };
    Ok(AcceleratorVariant {
        id,
        kind,
        provider: string(object, "provider", "variants[]")?.into(),
        format: string(object, "format", "variants[]")?.into(),
        requirements,
        reference,
        binding,
    })
}

fn parse_signature(value: &Value) -> Result<KernelSignatureEnvelope, AcceleratorPackageError> {
    let object = object(value, "signature")?;
    known_fields(
        object,
        "signature",
        &[
            "algorithm",
            "key_id",
            "signed_digest",
            "signature_material",
            "certificate_chain_reference",
        ],
    )
    .map_err(|error| {
        map_field_error(error, |field| AcceleratorPackageError::UnknownField {
            field,
        })
    })?;
    Ok(KernelSignatureEnvelope {
        algorithm: string(object, "algorithm", "signature")?.into(),
        key_id: object
            .get("key_id")
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_string)
                    .ok_or_else(|| malformed("signature.key_id", "expected a string"))
            })
            .transpose()?,
        signed_digest: digest_of(
            required_field(object, "signed_digest")?,
            "signature.signed_digest",
        )
        .map_err(AcceleratorPackageError::Compiled)?,
        signature_material: digest_of(
            required_field(object, "signature_material")?,
            "signature.signature_material",
        )
        .map_err(AcceleratorPackageError::Compiled)?,
        certificate_chain_reference: object
            .get("certificate_chain_reference")
            .map(|value| digest_of(value, "signature.certificate_chain_reference"))
            .transpose()
            .map_err(AcceleratorPackageError::Compiled)?,
    })
}

fn signature_value(signature: &KernelSignatureEnvelope) -> Value {
    let mut object = Map::new();
    object.insert(
        "algorithm".into(),
        Value::String(signature.algorithm.clone()),
    );
    if let Some(key_id) = &signature.key_id {
        object.insert("key_id".into(), Value::String(key_id.clone()));
    }
    object.insert(
        "signed_digest".into(),
        digest_value(&signature.signed_digest),
    );
    object.insert(
        "signature_material".into(),
        digest_value(&signature.signature_material),
    );
    if let Some(chain) = &signature.certificate_chain_reference {
        object.insert("certificate_chain_reference".into(), digest_value(chain));
    }
    Value::Object(object)
}

fn non_empty(value: &str, field: &str) -> Result<(), AcceleratorPackageError> {
    if value.trim().is_empty() {
        return Err(malformed(field, "must not be empty"));
    }
    Ok(())
}

fn malformed(field: impl Into<String>, reason: impl Into<String>) -> AcceleratorPackageError {
    AcceleratorPackageError::Malformed {
        field: field.into(),
        reason: reason.into(),
    }
}

fn object<'a>(
    value: &'a Value,
    field: &str,
) -> Result<&'a Map<String, Value>, AcceleratorPackageError> {
    object_of(value, field).map_err(AcceleratorPackageError::Compiled)
}

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a Vec<Value>, AcceleratorPackageError> {
    array_of(value, field).map_err(AcceleratorPackageError::Compiled)
}

fn string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    parent: &str,
) -> Result<&'a str, AcceleratorPackageError> {
    string_of(object, key, parent).map_err(AcceleratorPackageError::Compiled)
}

fn required_field<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Value, AcceleratorPackageError> {
    required(object, key, "envelope").map_err(AcceleratorPackageError::Compiled)
}

/// `known_fields` reports unknown keys as a [`CompiledGraphError`]; this maps
/// them to the envelope's own error.
fn map_field_error(
    error: CompiledGraphError,
    unknown: impl FnOnce(String) -> AcceleratorPackageError,
) -> AcceleratorPackageError {
    match error {
        CompiledGraphError::UnknownField { field } => unknown(field),
        other => AcceleratorPackageError::Compiled(other),
    }
}

#[cfg(test)]
mod tests;
