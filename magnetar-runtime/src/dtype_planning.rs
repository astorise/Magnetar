//! Planning-time dtype eligibility for native half precision
//! (`execute-native-half-precision`, tasks 2.3 and 3.3).
//!
//! Before execution, each graph operator is resolved to one explicit outcome
//! in the selected dtype (for example F16 or BF16). A candidate is a Provider
//! declaration of `(operator, dtype)` with the Device architecture, alignment
//! and accumulation it requires. For every operator, in graph order, the
//! planner tries, and reports, the first outcome that holds:
//!
//! 1. `Native`: a declared candidate for the operator's own dtype passes every
//!    gate.
//! 2. `AuthorizedConversion`: the policy lists exactly `(required, to)` and a
//!    candidate for `to` passes every gate. The cast appears in the plan.
//! 3. `BaselineFallback`: the policy names a baseline dtype, different from the
//!    required one, and a candidate for it passes every gate.
//! 4. `Unsupported`: none of the above. The refusal names the operator, the
//!    dtype and every gate that failed.
//!
//! Gates are checked in this order: Device dtype, Device SM, accumulation,
//! alignment. A candidate that fails a Device gate is never advertised, and
//! no implicit cast is ever inserted. Alignment uses checked remainders and a
//! zero alignment never matches. The planner is pure and has no production
//! callers yet.

use std::collections::BTreeSet;
use std::fmt;

use magnetar_core::compute_types::ComputeDType;

/// One operator of the graph, in graph order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphOperator {
    pub name: String,
    /// The dtype the operator must run in: the selected profile dtype.
    pub dtype: ComputeDType,
    /// The accumulation dtype the operator requires.
    pub accumulation: ComputeDType,
    /// Dimensions every candidate's alignment must divide. Empty when the
    /// operator has no shape constraint.
    pub dims: Vec<u64>,
}

/// A Provider declaration: `operator` runs natively in `dtype` when the Device
/// and the operator's shape satisfy the declared requirements.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeDeclaration {
    pub operator: String,
    pub dtype: ComputeDType,
    /// Minimum Device SM (compute capability, for example 80). Zero means no
    /// requirement.
    pub min_sm: u32,
    /// Every dimension must be a multiple of this value. Zero never matches.
    pub alignment: u64,
    /// The accumulation dtype the kernel uses.
    pub accumulation: ComputeDType,
}

/// The declarations of one Provider. Providers are listed in preference order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderDeclaration {
    pub provider: String,
    pub declarations: Vec<NativeDeclaration>,
}

/// The Device facts the planner may rely on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceProfile {
    pub sm: u32,
    /// The dtypes the Device executes at all.
    pub dtypes: BTreeSet<ComputeDType>,
}

/// What the caller authorises. The default authorises nothing.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DtypePolicy {
    /// Conversions the caller allows, as exact `(from, to)` pairs.
    pub allow_cast_to: BTreeSet<(ComputeDType, ComputeDType)>,
    /// The baseline dtype the caller allows a whole operator to fall back to.
    pub baseline: Option<ComputeDType>,
}

/// Why one candidate was refused. Each variant names one gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateRejection {
    /// The Device does not execute this dtype.
    DeviceLacksDtype { dtype: ComputeDType },
    /// The Device SM is below the declared minimum.
    DeviceSmBelowMinimum { required: u32, actual: u32 },
    /// The candidate accumulates in a different dtype than the operator requires.
    AccumulationMismatch {
        required: ComputeDType,
        declared: ComputeDType,
    },
    /// The declared alignment is zero and can never be satisfied.
    InvalidAlignment,
    /// A dimension is not a multiple of the declared alignment, for example a
    /// tail shape that does not fill a Tensor Core tile.
    Misaligned { dim: u64, alignment: u64 },
}

impl fmt::Display for CandidateRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceLacksDtype { dtype } => {
                write!(f, "device does not execute {dtype:?}")
            }
            Self::DeviceSmBelowMinimum { required, actual } => {
                write!(f, "device sm {actual} is below the required sm {required}")
            }
            Self::AccumulationMismatch { required, declared } => write!(
                f,
                "accumulates in {declared:?} but the operator requires {required:?}"
            ),
            Self::InvalidAlignment => write!(f, "declared alignment is zero"),
            Self::Misaligned { dim, alignment } => {
                write!(
                    f,
                    "dimension {dim} is not a multiple of alignment {alignment}"
                )
            }
        }
    }
}

/// The outcome for one operator. Every variant names the operator it decides.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DtypeDecision {
    /// The operator runs natively in its own dtype on `provider`.
    Native {
        operator: String,
        provider: String,
        dtype: ComputeDType,
    },
    /// An explicit, policy-authorised cast from `from` to `to` runs before the
    /// operator, which then runs on `provider` in `to`.
    AuthorizedConversion {
        operator: String,
        provider: String,
        from: ComputeDType,
        to: ComputeDType,
        reason: String,
    },
    /// The whole operator runs in the policy baseline `dtype` on `provider`.
    BaselineFallback {
        operator: String,
        provider: String,
        dtype: ComputeDType,
        reason: String,
    },
    /// No permitted outcome exists. `reason` lists every refused candidate.
    Unsupported {
        operator: String,
        dtype: ComputeDType,
        reason: String,
    },
}

/// The ordered decisions for a graph: one per operator, in graph order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DtypePlan {
    pub decisions: Vec<DtypeDecision>,
}

impl DtypePlan {
    /// True when no operator is `Unsupported`.
    pub fn is_accepted(&self) -> bool {
        !self
            .decisions
            .iter()
            .any(|decision| matches!(decision, DtypeDecision::Unsupported { .. }))
    }

    /// The number of explicit conversions the plan inserts.
    pub fn conversions(&self) -> usize {
        self.decisions
            .iter()
            .filter(|decision| matches!(decision, DtypeDecision::AuthorizedConversion { .. }))
            .count()
    }
}

/// A `(provider, operator, dtype)` triple the Device can execute.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct AdvertisedDtype {
    pub provider: String,
    pub operator: String,
    pub dtype: ComputeDType,
}

/// Device-level gates: the dtype and SM checks, which do not depend on shape.
fn device_gate(
    declaration: &NativeDeclaration,
    device: &DeviceProfile,
) -> Result<(), CandidateRejection> {
    if !device.dtypes.contains(&declaration.dtype) {
        return Err(CandidateRejection::DeviceLacksDtype {
            dtype: declaration.dtype,
        });
    }
    if device.sm < declaration.min_sm {
        return Err(CandidateRejection::DeviceSmBelowMinimum {
            required: declaration.min_sm,
            actual: device.sm,
        });
    }
    Ok(())
}

/// All gates for one candidate running `operator`.
fn gate(
    declaration: &NativeDeclaration,
    operator: &GraphOperator,
    device: &DeviceProfile,
) -> Result<(), CandidateRejection> {
    device_gate(declaration, device)?;
    if declaration.accumulation != operator.accumulation {
        return Err(CandidateRejection::AccumulationMismatch {
            required: operator.accumulation,
            declared: declaration.accumulation,
        });
    }
    if declaration.alignment == 0 {
        return Err(CandidateRejection::InvalidAlignment);
    }
    for &dim in &operator.dims {
        if dim.checked_rem(declaration.alignment) != Some(0) {
            return Err(CandidateRejection::Misaligned {
                dim,
                alignment: declaration.alignment,
            });
        }
    }
    Ok(())
}

/// Refusals collected while searching for a candidate: provider and gate.
type Refusals = Vec<(String, CandidateRejection)>;

/// The first provider, in preference order, whose declaration for `operator`
/// in `dtype` passes every gate. Refused candidates are appended to `refusals`.
fn first_native(
    operator: &GraphOperator,
    dtype: ComputeDType,
    providers: &[ProviderDeclaration],
    device: &DeviceProfile,
    refusals: &mut Refusals,
) -> Option<String> {
    for provider in providers {
        for declaration in provider.declarations.iter().filter(|declaration| {
            declaration.operator == operator.name && declaration.dtype == dtype
        }) {
            match gate(declaration, operator, device) {
                Ok(()) => return Some(provider.provider.clone()),
                Err(rejection) => refusals.push((provider.provider.clone(), rejection)),
            }
        }
    }
    None
}

fn refusal_reason(dtype: ComputeDType, refusals: &Refusals) -> String {
    if refusals.is_empty() {
        return format!(
            "no provider declares a {dtype:?} candidate and the policy authorises no conversion or baseline"
        );
    }
    refusals
        .iter()
        .map(|(provider, rejection)| format!("{provider}: {rejection}"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn plan_operator(
    operator: &GraphOperator,
    providers: &[ProviderDeclaration],
    device: &DeviceProfile,
    policy: &DtypePolicy,
) -> DtypeDecision {
    let mut refusals = Refusals::new();
    if let Some(provider) = first_native(operator, operator.dtype, providers, device, &mut refusals)
    {
        return DtypeDecision::Native {
            operator: operator.name.clone(),
            provider,
            dtype: operator.dtype,
        };
    }
    for &(from, to) in &policy.allow_cast_to {
        if from != operator.dtype || to == from {
            continue;
        }
        if let Some(provider) = first_native(operator, to, providers, device, &mut refusals) {
            return DtypeDecision::AuthorizedConversion {
                operator: operator.name.clone(),
                reason: format!(
                    "{from:?} candidate refused; cast to {to:?} authorised by policy and run on {provider}"
                ),
                provider,
                from,
                to,
            };
        }
    }
    if let Some(baseline) = policy.baseline
        && baseline != operator.dtype
        && let Some(provider) = first_native(operator, baseline, providers, device, &mut refusals)
    {
        return DtypeDecision::BaselineFallback {
            operator: operator.name.clone(),
            reason: format!(
                "{:?} candidate refused; policy-approved {baseline:?} baseline run on {provider}",
                operator.dtype
            ),
            provider,
            dtype: baseline,
        };
    }
    DtypeDecision::Unsupported {
        operator: operator.name.clone(),
        dtype: operator.dtype,
        reason: refusal_reason(operator.dtype, &refusals),
    }
}

/// Plans the dtype of every operator in `graph`, in order. Pure and
/// deterministic: the same inputs always produce the same plan.
pub fn plan_dtypes(
    graph: &[GraphOperator],
    providers: &[ProviderDeclaration],
    device: &DeviceProfile,
    policy: &DtypePolicy,
) -> DtypePlan {
    DtypePlan {
        decisions: graph
            .iter()
            .map(|operator| plan_operator(operator, providers, device, policy))
            .collect(),
    }
}

/// The candidates the Device can execute at the device level, regardless of
/// shape. A candidate that fails a Device gate is absent, so it is never
/// advertised.
pub fn advertised_dtypes(
    providers: &[ProviderDeclaration],
    device: &DeviceProfile,
) -> BTreeSet<AdvertisedDtype> {
    providers
        .iter()
        .flat_map(|provider| {
            provider
                .declarations
                .iter()
                .filter(|declaration| device_gate(declaration, device).is_ok())
                .map(|declaration| AdvertisedDtype {
                    provider: provider.provider.clone(),
                    operator: declaration.operator.clone(),
                    dtype: declaration.dtype,
                })
        })
        .collect()
}
