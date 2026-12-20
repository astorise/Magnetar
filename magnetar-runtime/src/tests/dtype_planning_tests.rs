use crate::dtype_planning::{
    AdvertisedDtype, CandidateRejection, DeviceProfile, DtypeDecision, DtypePolicy, GraphOperator,
    NativeDeclaration, ProviderDeclaration, advertised_dtypes, plan_dtypes,
};
use magnetar_core::compute_types::ComputeDType;
use std::collections::BTreeSet;

const MATMUL: &str = "matmul";
const TENSOR_CORE: &str = "cuda-tensor-core";
const REFERENCE: &str = "reference-cpu";

fn decl(
    dtype: ComputeDType,
    min_sm: u32,
    alignment: u64,
    accumulation: ComputeDType,
) -> NativeDeclaration {
    NativeDeclaration {
        operator: MATMUL.into(),
        dtype,
        min_sm,
        alignment,
        accumulation,
    }
}

/// Tensor Core: F16 from SM 70, BF16 from SM 80, both on an 8-element tile,
/// accumulating in F32.
fn tensor_core() -> ProviderDeclaration {
    ProviderDeclaration {
        provider: TENSOR_CORE.into(),
        declarations: vec![
            decl(ComputeDType::Float16, 70, 8, ComputeDType::Float32),
            decl(ComputeDType::BrainFloat16, 80, 8, ComputeDType::Float32),
        ],
    }
}

/// The Reference CPU baseline: F32 on any Device, no alignment.
fn reference() -> ProviderDeclaration {
    ProviderDeclaration {
        provider: REFERENCE.into(),
        declarations: vec![decl(ComputeDType::Float32, 0, 1, ComputeDType::Float32)],
    }
}

fn providers() -> Vec<ProviderDeclaration> {
    vec![tensor_core(), reference()]
}

fn device(sm: u32, dtypes: &[ComputeDType]) -> DeviceProfile {
    DeviceProfile {
        sm,
        dtypes: dtypes.iter().copied().collect::<BTreeSet<_>>(),
    }
}

fn ampere() -> DeviceProfile {
    device(
        80,
        &[
            ComputeDType::Float16,
            ComputeDType::BrainFloat16,
            ComputeDType::Float32,
        ],
    )
}

fn matmul(dtype: ComputeDType, dims: &[u64]) -> GraphOperator {
    GraphOperator {
        name: MATMUL.into(),
        dtype,
        accumulation: ComputeDType::Float32,
        dims: dims.to_vec(),
    }
}

fn one(operator: GraphOperator, device: &DeviceProfile, policy: &DtypePolicy) -> DtypeDecision {
    let plan = plan_dtypes(&[operator], &providers(), device, policy);
    assert_eq!(plan.decisions.len(), 1);
    plan.decisions[0].clone()
}

fn policy_cast(from: ComputeDType, to: ComputeDType) -> DtypePolicy {
    DtypePolicy {
        allow_cast_to: BTreeSet::from([(from, to)]),
        baseline: None,
    }
}

fn baseline_f32() -> DtypePolicy {
    DtypePolicy {
        allow_cast_to: BTreeSet::new(),
        baseline: Some(ComputeDType::Float32),
    }
}

#[test]
fn native_candidate_is_selected_when_device_and_shape_pass() {
    let decision = one(
        matmul(ComputeDType::Float16, &[64, 128, 256]),
        &ampere(),
        &DtypePolicy::default(),
    );
    assert_eq!(
        decision,
        DtypeDecision::Native {
            operator: MATMUL.into(),
            provider: TENSOR_CORE.into(),
            dtype: ComputeDType::Float16,
        }
    );
}

#[test]
fn native_is_preferred_over_an_authorised_conversion() {
    let decision = one(
        matmul(ComputeDType::Float16, &[64, 64]),
        &ampere(),
        &policy_cast(ComputeDType::Float16, ComputeDType::Float32),
    );
    assert!(
        matches!(decision, DtypeDecision::Native { .. }),
        "{decision:?}"
    );
}

#[test]
fn tail_shape_is_misaligned_and_falls_back_to_baseline() {
    let decision = one(
        matmul(ComputeDType::Float16, &[64, 100, 256]),
        &ampere(),
        &baseline_f32(),
    );
    assert!(
        matches!(
            decision,
            DtypeDecision::BaselineFallback { ref provider, dtype: ComputeDType::Float32, .. }
                if provider == REFERENCE
        ),
        "{decision:?}"
    );
}

#[test]
fn misaligned_tail_without_authorised_baseline_is_unsupported_and_named() {
    let decision = one(
        matmul(ComputeDType::Float16, &[64, 100]),
        &ampere(),
        &DtypePolicy::default(),
    );
    match decision {
        DtypeDecision::Unsupported {
            operator,
            dtype,
            reason,
        } => {
            assert_eq!(operator, MATMUL);
            assert_eq!(dtype, ComputeDType::Float16);
            assert!(reason.contains("dimension 100 is not a multiple of alignment 8"));
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn baseline_is_not_used_without_policy_authorisation() {
    let decision = one(
        matmul(ComputeDType::Float16, &[100]),
        &ampere(),
        &DtypePolicy::default(),
    );
    assert!(
        matches!(decision, DtypeDecision::Unsupported { .. }),
        "{decision:?}"
    );
}

#[test]
fn sm_below_minimum_rejects_bf16_and_names_both_sms() {
    let sm70 = device(70, &[ComputeDType::BrainFloat16, ComputeDType::Float32]);
    let plan = plan_dtypes(
        &[matmul(ComputeDType::BrainFloat16, &[64, 64])],
        &providers(),
        &sm70,
        &DtypePolicy::default(),
    );
    assert!(!plan.is_accepted());
    match &plan.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => {
            assert!(
                reason.contains("device sm 70 is below the required sm 80"),
                "{reason}"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn sm_exactly_at_minimum_is_accepted() {
    let sm80 = device(80, &[ComputeDType::BrainFloat16]);
    let decision = one(
        matmul(ComputeDType::BrainFloat16, &[64, 64]),
        &sm80,
        &DtypePolicy::default(),
    );
    assert!(
        matches!(decision, DtypeDecision::Native { .. }),
        "{decision:?}"
    );
}

#[test]
fn device_without_the_dtype_never_runs_it_natively() {
    // SM 80 meets the BF16 minimum, but the Device does not execute BF16.
    let no_bf16 = device(80, &[ComputeDType::Float16, ComputeDType::Float32]);
    let plan = plan_dtypes(
        &[matmul(ComputeDType::BrainFloat16, &[64, 64])],
        &providers(),
        &no_bf16,
        &baseline_f32(),
    );
    assert!(matches!(
        plan.decisions[0],
        DtypeDecision::BaselineFallback { .. }
    ));
    let rejected = plan_dtypes(
        &[matmul(ComputeDType::BrainFloat16, &[64, 64])],
        &providers(),
        &no_bf16,
        &DtypePolicy::default(),
    );
    match &rejected.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => {
            assert!(
                reason.contains("device does not execute BrainFloat16"),
                "{reason}"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn accumulation_mismatch_rejects_candidate() {
    let providers = vec![ProviderDeclaration {
        provider: TENSOR_CORE.into(),
        declarations: vec![decl(ComputeDType::Float16, 70, 8, ComputeDType::Float16)],
    }];
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[64])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    match &plan.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => assert!(
            reason.contains("accumulates in Float16 but the operator requires Float32"),
            "{reason}"
        ),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn zero_alignment_is_never_satisfied() {
    let providers = vec![ProviderDeclaration {
        provider: TENSOR_CORE.into(),
        declarations: vec![decl(ComputeDType::Float16, 70, 0, ComputeDType::Float32)],
    }];
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[64])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    match &plan.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => {
            assert!(reason.contains("declared alignment is zero"), "{reason}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn alignment_uses_checked_remainders_on_extreme_dimensions() {
    let providers = vec![ProviderDeclaration {
        provider: TENSOR_CORE.into(),
        declarations: vec![decl(ComputeDType::Float16, 70, 3, ComputeDType::Float32)],
    }];
    // u64::MAX is 3 * 6148914691236517205 exactly, so it is aligned to 3, while
    // u64::MAX - 1 is not. No value overflows the check.
    let aligned = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[u64::MAX, 9, 0])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    assert!(matches!(aligned.decisions[0], DtypeDecision::Native { .. }));
    let misaligned = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[u64::MAX - 1])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    match &misaligned.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => assert!(
            reason.contains(&format!("dimension {} is not a multiple", u64::MAX - 1)),
            "{reason}"
        ),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn rejection_display_is_stable() {
    assert_eq!(
        CandidateRejection::Misaligned {
            dim: 100,
            alignment: 8
        }
        .to_string(),
        "dimension 100 is not a multiple of alignment 8"
    );
    assert_eq!(
        CandidateRejection::DeviceSmBelowMinimum {
            required: 80,
            actual: 70
        }
        .to_string(),
        "device sm 70 is below the required sm 80"
    );
}

#[test]
fn conversion_requires_the_exact_policy_pair() {
    // The policy authorises BF16 to F32 only, so an F16 operator is refused.
    let decision = one(
        matmul(ComputeDType::Float16, &[100]),
        &ampere(),
        &policy_cast(ComputeDType::BrainFloat16, ComputeDType::Float32),
    );
    assert!(
        matches!(decision, DtypeDecision::Unsupported { .. }),
        "{decision:?}"
    );
}

#[test]
fn authorised_conversion_is_explicit_in_the_plan() {
    let decision = one(
        matmul(ComputeDType::Float16, &[100]),
        &ampere(),
        &policy_cast(ComputeDType::Float16, ComputeDType::Float32),
    );
    match decision {
        DtypeDecision::AuthorizedConversion {
            operator,
            provider,
            from,
            to,
            reason,
        } => {
            assert_eq!(operator, MATMUL);
            assert_eq!(provider, REFERENCE);
            assert_eq!(from, ComputeDType::Float16);
            assert_eq!(to, ComputeDType::Float32);
            assert!(reason.contains("cast to Float32 authorised"), "{reason}");
        }
        other => panic!("expected AuthorizedConversion, got {other:?}"),
    }
}

#[test]
fn conversion_is_preferred_over_baseline_fallback() {
    let policy = DtypePolicy {
        allow_cast_to: BTreeSet::from([(ComputeDType::Float16, ComputeDType::Float32)]),
        baseline: Some(ComputeDType::Float32),
    };
    let decision = one(matmul(ComputeDType::Float16, &[100]), &ampere(), &policy);
    assert!(
        matches!(decision, DtypeDecision::AuthorizedConversion { .. }),
        "{decision:?}"
    );
}

#[test]
fn no_conversion_is_inserted_without_any_policy() {
    // F32 is available on the reference provider, but nothing authorises a cast.
    let decision = one(
        matmul(ComputeDType::Float16, &[100]),
        &ampere(),
        &DtypePolicy::default(),
    );
    assert!(!matches!(
        decision,
        DtypeDecision::AuthorizedConversion { .. }
    ));
}

#[test]
fn identity_pair_is_never_a_conversion() {
    // An F32 operator whose only F32 candidate is misaligned. The policy lists
    // (F32, F32), which must not be treated as a cast, so the refusal names the
    // reference candidate exactly once.
    let providers = vec![ProviderDeclaration {
        provider: REFERENCE.into(),
        declarations: vec![decl(ComputeDType::Float32, 0, 8, ComputeDType::Float32)],
    }];
    let policy = policy_cast(ComputeDType::Float32, ComputeDType::Float32);
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float32, &[100])],
        &providers,
        &ampere(),
        &policy,
    );
    let decision = plan.decisions[0].clone();
    match decision {
        DtypeDecision::Unsupported { reason, .. } => {
            assert_eq!(reason.matches(REFERENCE).count(), 1, "{reason}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn baseline_equal_to_required_dtype_is_not_a_fallback() {
    // The operator's own F32 candidate is misaligned. The F32 baseline must not
    // be reused as a fallback for the F32 operator.
    let providers = vec![ProviderDeclaration {
        provider: REFERENCE.into(),
        declarations: vec![decl(ComputeDType::Float32, 0, 8, ComputeDType::Float32)],
    }];
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float32, &[100])],
        &providers,
        &ampere(),
        &baseline_f32(),
    );
    match &plan.decisions[0] {
        DtypeDecision::Unsupported { reason, .. } => {
            // The single refusal of the operator's own candidate, with no
            // second attempt at the same dtype as a baseline.
            assert_eq!(reason.matches(REFERENCE).count(), 1, "{reason}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn baseline_must_pass_its_own_gates_to_be_used() {
    // The policy names BF16 as baseline, but its only candidate needs SM 80 and
    // 8-element alignment, and the shape is misaligned on an SM 80 Device.
    let policy = DtypePolicy {
        allow_cast_to: BTreeSet::new(),
        baseline: Some(ComputeDType::BrainFloat16),
    };
    let decision = one(matmul(ComputeDType::Float16, &[100]), &ampere(), &policy);
    assert!(
        matches!(decision, DtypeDecision::Unsupported { .. }),
        "{decision:?}"
    );
}

#[test]
fn baseline_fallback_names_the_baseline_and_provider() {
    let decision = one(
        matmul(ComputeDType::Float16, &[100]),
        &ampere(),
        &baseline_f32(),
    );
    match decision {
        DtypeDecision::BaselineFallback {
            operator,
            provider,
            dtype,
            reason,
        } => {
            assert_eq!(operator, MATMUL);
            assert_eq!(provider, REFERENCE);
            assert_eq!(dtype, ComputeDType::Float32);
            assert!(reason.contains("policy-approved Float32 baseline run on reference-cpu"));
        }
        other => panic!("expected BaselineFallback, got {other:?}"),
    }
}

#[test]
fn first_provider_in_preference_order_wins() {
    let providers = vec![
        ProviderDeclaration {
            provider: "first".into(),
            declarations: vec![decl(ComputeDType::Float16, 0, 1, ComputeDType::Float32)],
        },
        ProviderDeclaration {
            provider: "second".into(),
            declarations: vec![decl(ComputeDType::Float16, 0, 1, ComputeDType::Float32)],
        },
    ];
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    assert!(matches!(
        &plan.decisions[0],
        DtypeDecision::Native { provider, .. } if provider == "first"
    ));
}

#[test]
fn refused_first_provider_falls_through_to_the_next() {
    let providers = vec![
        ProviderDeclaration {
            provider: "strict".into(),
            declarations: vec![decl(ComputeDType::Float16, 0, 16, ComputeDType::Float32)],
        },
        ProviderDeclaration {
            provider: "loose".into(),
            declarations: vec![decl(ComputeDType::Float16, 0, 1, ComputeDType::Float32)],
        },
    ];
    let plan = plan_dtypes(
        &[matmul(ComputeDType::Float16, &[24])],
        &providers,
        &ampere(),
        &DtypePolicy::default(),
    );
    assert!(matches!(
        &plan.decisions[0],
        DtypeDecision::Native { provider, .. } if provider == "loose"
    ));
}

#[test]
fn declarations_for_other_operators_are_ignored() {
    let decision = one(
        GraphOperator {
            name: "softmax".into(),
            dtype: ComputeDType::Float16,
            accumulation: ComputeDType::Float32,
            dims: vec![],
        },
        &ampere(),
        &DtypePolicy::default(),
    );
    match decision {
        DtypeDecision::Unsupported { reason, .. } => {
            assert_eq!(
                reason,
                "no provider declares a Float16 candidate and the policy authorises no conversion or baseline"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn plan_is_ordered_in_graph_order_and_reproducible() {
    let graph = vec![
        matmul(ComputeDType::Float16, &[64, 64]),
        matmul(ComputeDType::Float16, &[100]),
        matmul(ComputeDType::BrainFloat16, &[64]),
    ];
    let policy = baseline_f32();
    let first = plan_dtypes(&graph, &providers(), &ampere(), &policy);
    let second = plan_dtypes(&graph, &providers(), &ampere(), &policy);
    assert_eq!(first, second);
    assert!(matches!(
        &first.decisions[0],
        DtypeDecision::Native { provider, dtype: ComputeDType::Float16, .. } if provider == TENSOR_CORE
    ));
    assert!(matches!(
        &first.decisions[1],
        DtypeDecision::BaselineFallback { provider, dtype: ComputeDType::Float32, .. } if provider == REFERENCE
    ));
    assert!(matches!(
        &first.decisions[2],
        DtypeDecision::Native { provider, dtype: ComputeDType::BrainFloat16, .. } if provider == TENSOR_CORE
    ));
    assert!(first.is_accepted());
    assert_eq!(first.conversions(), 0);
}

#[test]
fn accepted_plan_counts_conversions_and_rejects_unsupported() {
    let graph = vec![matmul(ComputeDType::Float16, &[100])];
    let converted = plan_dtypes(
        &graph,
        &providers(),
        &ampere(),
        &policy_cast(ComputeDType::Float16, ComputeDType::Float32),
    );
    assert!(converted.is_accepted());
    assert_eq!(converted.conversions(), 1);
    let refused = plan_dtypes(&graph, &providers(), &ampere(), &DtypePolicy::default());
    assert!(!refused.is_accepted());
    assert_eq!(refused.conversions(), 0);
}

#[test]
fn advertisement_excludes_candidates_the_device_cannot_run() {
    let advertised = advertised_dtypes(
        &providers(),
        &device(70, &[ComputeDType::Float16, ComputeDType::Float32]),
    );
    let expected = BTreeSet::from([
        AdvertisedDtype {
            provider: TENSOR_CORE.into(),
            operator: MATMUL.into(),
            dtype: ComputeDType::Float16,
        },
        AdvertisedDtype {
            provider: REFERENCE.into(),
            operator: MATMUL.into(),
            dtype: ComputeDType::Float32,
        },
    ]);
    assert_eq!(advertised, expected);
}

#[test]
fn advertisement_on_sm_below_minimum_omits_tensor_core_bf16() {
    let advertised = advertised_dtypes(
        &providers(),
        &device(
            70,
            &[
                ComputeDType::Float16,
                ComputeDType::BrainFloat16,
                ComputeDType::Float32,
            ],
        ),
    );
    assert!(
        !advertised
            .iter()
            .any(|entry| entry.dtype == ComputeDType::BrainFloat16)
    );
    assert_eq!(advertised.len(), 2);
}

#[test]
fn advertisement_on_full_device_lists_every_declaration() {
    let advertised = advertised_dtypes(&providers(), &ampere());
    assert_eq!(advertised.len(), 3);
}
