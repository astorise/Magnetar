//! Planning check for quantized KV storage formats (`quantize-and-tier-kv-storage`,
//! D08 task 2.3).
//!
//! A selected KV format is accepted for a role (K or V) only when the attention
//! implementation declares that it can consume that format, and declares the
//! scale metadata (for formats whose values need one) and the layout metadata
//! it reads them with. Otherwise planning either rejects the profile with a
//! structured error, or, only when the caller has explicitly authorised it,
//! records a conversion to `f32` in the plan. Nothing falls back silently.

use std::collections::BTreeMap;
use std::fmt;

use magnetar_provider_api::KvStorePrecision;

/// Whether values stored in `precision` need a scale to be read back: a GGUF
/// block scale for `q8_0`, `q4_0` and `q2_0`, or a norm for TurboQuant. `f32`
/// and `bf16` carry their values directly.
pub fn format_requires_scale(precision: KvStorePrecision) -> bool {
    !matches!(precision, KvStorePrecision::F32 | KvStorePrecision::Bf16)
}

/// The metadata an attention implementation declares it reads with for one
/// storage format.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MetadataSupport {
    /// The implementation applies the format's scales (block scales or norms).
    pub scale: bool,
    /// The implementation reads the format with an explicit layout description.
    pub layout: bool,
}

/// What an attention implementation can consume, per KV storage format.
///
/// Built only from declarations: a format absent from the description is not
/// consumable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttentionKvCapability {
    implementation: &'static str,
    formats: BTreeMap<KvStorePrecision, MetadataSupport>,
}

/// Why an attention implementation cannot consume a format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapabilityGap {
    /// No declaration covers the format.
    Undeclared,
    /// The format needs scales and the implementation does not apply them.
    MissingScaleMetadata,
    /// The implementation does not declare the layout it reads the format with.
    MissingLayoutMetadata,
}

impl AttentionKvCapability {
    /// An empty description for `implementation`, which consumes no format.
    pub fn new(implementation: &'static str) -> Self {
        Self {
            implementation,
            formats: BTreeMap::new(),
        }
    }

    /// Declares `precision` with `support`, replacing any earlier declaration.
    pub fn declare(mut self, precision: KvStorePrecision, support: MetadataSupport) -> Self {
        self.formats.insert(precision, support);
        self
    }

    pub fn implementation(&self) -> &'static str {
        self.implementation
    }

    /// The metadata declared for `precision`, if any.
    pub fn support(&self, precision: KvStorePrecision) -> Option<MetadataSupport> {
        self.formats.get(&precision).copied()
    }

    /// `Ok` when the implementation can consume `precision` with the metadata
    /// that format requires; otherwise the first gap found.
    pub fn consumes(&self, precision: KvStorePrecision) -> Result<(), CapabilityGap> {
        let support = self.support(precision).ok_or(CapabilityGap::Undeclared)?;
        if format_requires_scale(precision) && !support.scale {
            return Err(CapabilityGap::MissingScaleMetadata);
        }
        if !support.layout {
            return Err(CapabilityGap::MissingLayoutMetadata);
        }
        Ok(())
    }
}

/// The reference CPU attention, which dequantizes every storage format on read
/// through the provider-api block codec and the TurboQuant round trip. It
/// declares every format, with the scale and layout metadata each one needs.
pub fn reference_cpu_attention_capability() -> AttentionKvCapability {
    KvStorePrecision::ALL.into_iter().fold(
        AttentionKvCapability::new("reference-cpu-attention"),
        |capability, precision| {
            capability.declare(
                precision,
                MetadataSupport {
                    scale: format_requires_scale(precision),
                    layout: true,
                },
            )
        },
    )
}

/// One of the two KV roles a format is selected for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvRole {
    K,
    V,
}

impl KvRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::K => "K",
            Self::V => "V",
        }
    }
}

/// Whether a non-native format may be converted to `f32` before use. The
/// default refuses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvConversionPolicy {
    #[default]
    Reject,
    /// The caller authorises a conversion to `f32` for roles the attention
    /// cannot consume directly. The conversion is recorded in the plan.
    AllowConversionToF32,
}

/// A requested KV profile: one format for K and one for V.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvFormatRequest {
    pub k: KvStorePrecision,
    pub v: KvStorePrecision,
    pub conversion: KvConversionPolicy,
}

/// How one role is stored and read in the accepted plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvRolePlan {
    /// Stored in the requested format and consumed directly.
    Native(KvStorePrecision),
    /// Stored in `from`, converted to `to` (always `f32`) before attention.
    Converted {
        from: KvStorePrecision,
        to: KvStorePrecision,
    },
}

/// An accepted profile. Every role is either native or an authorised,
/// recorded conversion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvFormatPlan {
    pub implementation: &'static str,
    pub k: KvRolePlan,
    pub v: KvRolePlan,
}

impl KvFormatPlan {
    /// The number of roles whose format is converted before use.
    pub fn conversions(&self) -> usize {
        [self.k, self.v]
            .into_iter()
            .filter(|role| matches!(role, KvRolePlan::Converted { .. }))
            .count()
    }

    pub fn role(&self, role: KvRole) -> KvRolePlan {
        match role {
            KvRole::K => self.k,
            KvRole::V => self.v,
        }
    }
}

/// A structured refusal. Nothing is planned when one is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvFormatPlanError {
    /// The attention cannot consume `precision` for `role`, and conversion was
    /// not authorised.
    Unconsumable {
        role: KvRole,
        precision: KvStorePrecision,
        gap: CapabilityGap,
        implementation: &'static str,
    },
    /// Conversion was authorised, but the attention cannot consume the `f32`
    /// target either, so there is nothing to convert into.
    ConversionTargetUnsupported {
        role: KvRole,
        precision: KvStorePrecision,
        implementation: &'static str,
    },
}

impl fmt::Display for KvFormatPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unconsumable {
                role,
                precision,
                gap,
                implementation,
            } => write!(
                f,
                "{} KV format {} is not consumable by {implementation} ({gap:?}); \
                 conversion was not authorised",
                role.as_str(),
                precision.as_str()
            ),
            Self::ConversionTargetUnsupported {
                role,
                precision,
                implementation,
            } => write!(
                f,
                "{} KV format {} has no consumable f32 target in {implementation}",
                role.as_str(),
                precision.as_str()
            ),
        }
    }
}

impl std::error::Error for KvFormatPlanError {}

fn plan_role(
    role: KvRole,
    precision: KvStorePrecision,
    conversion: KvConversionPolicy,
    capability: &AttentionKvCapability,
) -> Result<KvRolePlan, KvFormatPlanError> {
    let gap = match capability.consumes(precision) {
        Ok(()) => return Ok(KvRolePlan::Native(precision)),
        Err(gap) => gap,
    };
    let implementation = capability.implementation();
    // f32 is its own conversion target: there is nothing to convert into.
    if conversion == KvConversionPolicy::Reject || precision == KvStorePrecision::F32 {
        return Err(KvFormatPlanError::Unconsumable {
            role,
            precision,
            gap,
            implementation,
        });
    }
    if capability.consumes(KvStorePrecision::F32).is_err() {
        return Err(KvFormatPlanError::ConversionTargetUnsupported {
            role,
            precision,
            implementation,
        });
    }
    Ok(KvRolePlan::Converted {
        from: precision,
        to: KvStorePrecision::F32,
    })
}

/// Plans `request` against what `capability` can consume. K and V are checked
/// independently; the first refusal in K-then-V order is returned.
pub fn plan_kv_formats(
    request: KvFormatRequest,
    capability: &AttentionKvCapability,
) -> Result<KvFormatPlan, KvFormatPlanError> {
    let k = plan_role(KvRole::K, request.k, request.conversion, capability)?;
    let v = plan_role(KvRole::V, request.v, request.conversion, capability)?;
    Ok(KvFormatPlan {
        implementation: capability.implementation(),
        k,
        v,
    })
}
