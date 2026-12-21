use crate::kv_format_planning::{
    AttentionKvCapability, CapabilityGap, KvConversionPolicy, KvFormatPlanError, KvFormatRequest,
    KvRole, KvRolePlan, MetadataSupport, format_requires_scale, plan_kv_formats,
    reference_cpu_attention_capability,
};
use magnetar_provider_api::KvStorePrecision;

/// The four declaration states a single format can be in.
#[derive(Clone, Copy, Debug)]
enum Declared {
    Undeclared,
    NoScale,
    NoLayout,
    Full,
}

const DECLARED: [Declared; 4] = [
    Declared::Undeclared,
    Declared::NoScale,
    Declared::NoLayout,
    Declared::Full,
];

/// A capability declaring `precision` in state `declared`. With `with_f32`, the
/// implementation also declares `f32` in full, as a conversion target.
fn capability(
    precision: KvStorePrecision,
    declared: Declared,
    with_f32: bool,
) -> AttentionKvCapability {
    let support = match declared {
        Declared::Undeclared => None,
        Declared::NoScale => Some(MetadataSupport {
            scale: false,
            layout: true,
        }),
        Declared::NoLayout => Some(MetadataSupport {
            scale: true,
            layout: false,
        }),
        Declared::Full => Some(MetadataSupport {
            scale: true,
            layout: true,
        }),
    };
    let mut capability = AttentionKvCapability::new("test-attention");
    if let Some(support) = support {
        capability = capability.declare(precision, support);
    }
    if with_f32 {
        capability = capability.declare(
            KvStorePrecision::F32,
            MetadataSupport {
                scale: false,
                layout: true,
            },
        );
    }
    capability
}

/// The gap the spec requires for `precision` in `declared`, `None` when it is
/// consumable.
fn expected_gap(precision: KvStorePrecision, declared: Declared) -> Option<CapabilityGap> {
    match declared {
        Declared::Undeclared => Some(CapabilityGap::Undeclared),
        Declared::NoScale if format_requires_scale(precision) => {
            Some(CapabilityGap::MissingScaleMetadata)
        }
        Declared::NoScale => None,
        Declared::NoLayout => Some(CapabilityGap::MissingLayoutMetadata),
        Declared::Full => None,
    }
}

fn both(precision: KvStorePrecision, conversion: KvConversionPolicy) -> KvFormatRequest {
    KvFormatRequest {
        k: precision,
        v: precision,
        conversion,
    }
}

#[test]
fn every_format_by_declaration_state_reports_the_required_gap() {
    for precision in KvStorePrecision::ALL {
        for declared in DECLARED {
            let cap = capability(precision, declared, false);
            assert_eq!(
                cap.consumes(precision).err(),
                expected_gap(precision, declared),
                "{} with {declared:?}",
                precision.as_str()
            );
        }
    }
}

#[test]
fn scale_is_required_exactly_for_block_and_turboquant_formats() {
    let needing: Vec<_> = KvStorePrecision::ALL
        .into_iter()
        .filter(|precision| format_requires_scale(*precision))
        .collect();
    assert_eq!(
        needing,
        vec![
            KvStorePrecision::Q8_0,
            KvStorePrecision::Q4_0,
            KvStorePrecision::Q2_0,
            KvStorePrecision::Tq4,
            KvStorePrecision::Tq3,
        ]
    );
    assert!(!format_requires_scale(KvStorePrecision::F32));
    assert!(!format_requires_scale(KvStorePrecision::Bf16));
}

#[test]
fn every_format_by_declaration_state_by_policy_is_accepted_or_refused_structurally() {
    for precision in KvStorePrecision::ALL {
        for declared in DECLARED {
            for with_f32 in [false, true] {
                let cap = capability(precision, declared, with_f32);
                // With `with_f32`, the f32 declaration is the capability's own, so an
                // f32 request is consumable whatever `declared` says about it.
                let gap = if with_f32 && precision == KvStorePrecision::F32 {
                    None
                } else {
                    expected_gap(precision, declared)
                };
                for conversion in [
                    KvConversionPolicy::Reject,
                    KvConversionPolicy::AllowConversionToF32,
                ] {
                    let result = plan_kv_formats(both(precision, conversion), &cap);
                    let context = format!(
                        "{} {declared:?} f32={with_f32} {conversion:?}",
                        precision.as_str()
                    );
                    match (gap, conversion) {
                        (None, _) => {
                            let plan = result.unwrap_or_else(|error| panic!("{context}: {error}"));
                            assert_eq!(plan.k, KvRolePlan::Native(precision), "{context}");
                            assert_eq!(plan.v, KvRolePlan::Native(precision), "{context}");
                            assert_eq!(plan.conversions(), 0, "{context}");
                        }
                        (Some(gap), KvConversionPolicy::Reject) => {
                            assert_eq!(
                                result,
                                Err(KvFormatPlanError::Unconsumable {
                                    role: KvRole::K,
                                    precision,
                                    gap,
                                    implementation: "test-attention",
                                }),
                                "{context}"
                            );
                        }
                        (Some(gap), KvConversionPolicy::AllowConversionToF32) => {
                            if precision == KvStorePrecision::F32 {
                                assert_eq!(
                                    result,
                                    Err(KvFormatPlanError::Unconsumable {
                                        role: KvRole::K,
                                        precision,
                                        gap,
                                        implementation: "test-attention",
                                    }),
                                    "{context}"
                                );
                            } else if with_f32 {
                                let plan =
                                    result.unwrap_or_else(|error| panic!("{context}: {error}"));
                                let converted = KvRolePlan::Converted {
                                    from: precision,
                                    to: KvStorePrecision::F32,
                                };
                                assert_eq!(plan.k, converted, "{context}");
                                assert_eq!(plan.v, converted, "{context}");
                                assert_eq!(plan.conversions(), 2, "{context}");
                            } else {
                                assert_eq!(
                                    result,
                                    Err(KvFormatPlanError::ConversionTargetUnsupported {
                                        role: KvRole::K,
                                        precision,
                                        implementation: "test-attention",
                                    }),
                                    "{context}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_format_without_scale_metadata_is_refused_before_any_conversion_is_considered() {
    let cap = capability(KvStorePrecision::Q8_0, Declared::NoScale, true);
    let error = plan_kv_formats(
        both(KvStorePrecision::Q8_0, KvConversionPolicy::Reject),
        &cap,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        KvFormatPlanError::Unconsumable {
            gap: CapabilityGap::MissingScaleMetadata,
            ..
        }
    ));
    assert!(error.to_string().contains("q8_0"));
}

#[test]
fn bf16_is_accepted_without_scale_metadata() {
    let cap = capability(KvStorePrecision::Bf16, Declared::NoScale, false);
    let plan = plan_kv_formats(
        both(KvStorePrecision::Bf16, KvConversionPolicy::Reject),
        &cap,
    )
    .expect("bf16 carries no scale");
    assert_eq!(plan.k, KvRolePlan::Native(KvStorePrecision::Bf16));
}

#[test]
fn k_and_v_are_planned_independently_and_the_first_refusal_is_k() {
    let cap = reference_cpu_attention_capability().declare(
        KvStorePrecision::Q4_0,
        MetadataSupport {
            scale: false,
            layout: true,
        },
    );
    // Q4_0 without scales is refused for both roles; K is reported first.
    let request = KvFormatRequest {
        k: KvStorePrecision::Q4_0,
        v: KvStorePrecision::Q8_0,
        conversion: KvConversionPolicy::Reject,
    };
    let error = plan_kv_formats(request, &cap).unwrap_err();
    assert!(matches!(
        error,
        KvFormatPlanError::Unconsumable {
            role: KvRole::K,
            precision: KvStorePrecision::Q4_0,
            ..
        }
    ));

    // V alone is a conversion; K stays native and the conversion is recorded.
    let request = KvFormatRequest {
        k: KvStorePrecision::Bf16,
        v: KvStorePrecision::Q4_0,
        conversion: KvConversionPolicy::AllowConversionToF32,
    };
    let plan = plan_kv_formats(request, &cap).expect("V converts under authorisation");
    assert_eq!(plan.k, KvRolePlan::Native(KvStorePrecision::Bf16));
    assert_eq!(
        plan.role(KvRole::V),
        KvRolePlan::Converted {
            from: KvStorePrecision::Q4_0,
            to: KvStorePrecision::F32,
        }
    );
    assert_eq!(plan.conversions(), 1);
    assert_eq!(plan.implementation, "reference-cpu-attention");
}

#[test]
fn the_reference_cpu_attention_consumes_every_format_with_its_metadata() {
    let cap = reference_cpu_attention_capability();
    for precision in KvStorePrecision::ALL {
        assert_eq!(cap.consumes(precision), Ok(()), "{}", precision.as_str());
        let support = cap.support(precision).expect("declared");
        assert!(support.layout);
        assert_eq!(support.scale, format_requires_scale(precision));
    }
}

#[test]
fn redeclaring_a_format_replaces_the_earlier_declaration() {
    let cap = AttentionKvCapability::new("test-attention")
        .declare(
            KvStorePrecision::Tq4,
            MetadataSupport {
                scale: true,
                layout: true,
            },
        )
        .declare(
            KvStorePrecision::Tq4,
            MetadataSupport {
                scale: false,
                layout: true,
            },
        );
    assert_eq!(
        cap.consumes(KvStorePrecision::Tq4),
        Err(CapabilityGap::MissingScaleMetadata)
    );
}
