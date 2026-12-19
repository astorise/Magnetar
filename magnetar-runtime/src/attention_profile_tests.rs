//! Unit tests for `attention_profile`: every rejection reason, GQA edge
//! cases, workspace fallback, reference retention, deterministic selection
//! and odd-shape safety.
//!
//! Kept in its own file so coverage tooling classifies it as test source.

use crate::attention_profile::{
    AttentionChoice, AttentionDType, AttentionMask, AttentionPhase, AttentionProfile,
    AttentionRequest, CandidateRejection, RejectionReason, declared_profiles, plan_attention,
};

const FLASH: &str = "flash-tiled-f32";
const SDPA: &str = "sdpa-decode-f32";

/// A decode step: 14 query heads over 2 KV heads (group 7), 512 keys, 64
/// dimensions, causal. Both declared profiles accept it.
fn decode() -> AttentionRequest {
    AttentionRequest {
        phase: AttentionPhase::IncrementalDecode,
        dtype: AttentionDType::Float32,
        mask: AttentionMask::Causal,
        batch: 1,
        query_heads: 14,
        kv_heads: 2,
        query_len: 1,
        context_len: 512,
        head_dim: 64,
    }
}

/// A prefill over 16 rows, which only the tiled profile serves.
fn prefill() -> AttentionRequest {
    AttentionRequest {
        phase: AttentionPhase::Prefill,
        query_len: 16,
        context_len: 16,
        ..decode()
    }
}

fn reasons(plan: &crate::attention_profile::AttentionPlan) -> Vec<(&'static str, RejectionReason)> {
    plan.rejections
        .iter()
        .map(|CandidateRejection { profile, reason }| (*profile, *reason))
        .collect()
}

fn fixed_workspace(_: u64, _: u64, _: u64, _: u64) -> Option<u64> {
    Some(100)
}

fn synthetic(
    id: &'static str,
    workspace: crate::attention_profile::WorkspaceFormula,
) -> AttentionProfile {
    AttentionProfile {
        id,
        masks: &[AttentionMask::Causal],
        phases: &[AttentionPhase::IncrementalDecode],
        dtypes: &[AttentionDType::Float32],
        head_dims: &[64],
        max_context: 4096,
        max_group_size: 8,
        max_query_len: 1,
        workspace,
    }
}

#[test]
fn declared_profiles_are_both_selectable_and_the_smaller_workspace_wins() {
    let plan = plan_attention(&decode(), &declared_profiles(), u64::MAX);
    // Tiled: 1 * 14 * (64 + 2) * 4 = 3696 bytes. Materialized: 1 * 14 * 512 * 4.
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
    assert_eq!(plan.workspace_bytes, 3696);
    assert!(plan.rejections.is_empty());
}

#[test]
fn an_unsupported_mask_rejects_every_candidate_and_keeps_the_reference() {
    let request = AttentionRequest {
        mask: AttentionMask::SlidingWindow,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(
        reasons(&plan),
        vec![
            (
                FLASH,
                RejectionReason::UnsupportedMask(AttentionMask::SlidingWindow)
            ),
            (
                SDPA,
                RejectionReason::UnsupportedMask(AttentionMask::SlidingWindow)
            ),
        ]
    );
}

#[test]
fn a_padding_mask_is_served_only_by_the_profile_that_declares_it() {
    let request = AttentionRequest {
        mask: AttentionMask::Padding,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
    assert_eq!(
        reasons(&plan),
        vec![(
            SDPA,
            RejectionReason::UnsupportedMask(AttentionMask::Padding)
        )]
    );
}

#[test]
fn a_decode_only_profile_rejects_prefill_and_the_tiled_profile_takes_it() {
    let plan = plan_attention(&prefill(), &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
    assert_eq!(
        reasons(&plan),
        vec![(SDPA, RejectionReason::Phase(AttentionPhase::Prefill))]
    );
}

#[test]
fn an_unsupported_dtype_is_named_for_every_candidate() {
    let request = AttentionRequest {
        dtype: AttentionDType::Float16,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(
        reasons(&plan),
        vec![
            (FLASH, RejectionReason::Dtype(AttentionDType::Float16)),
            (SDPA, RejectionReason::Dtype(AttentionDType::Float16)),
        ]
    );
}

#[test]
fn a_context_longer_than_the_profile_is_rejected_as_too_long() {
    let request = AttentionRequest {
        context_len: 4097,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    let too_long = RejectionReason::ContextTooLong {
        context_len: 4097,
        max_context: 4096,
    };
    assert_eq!(reasons(&plan), vec![(FLASH, too_long), (SDPA, too_long)]);
}

#[test]
fn a_context_at_the_limit_is_accepted() {
    let request = AttentionRequest {
        context_len: 4096,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
}

#[test]
fn an_empty_context_is_rejected_for_every_candidate() {
    let request = AttentionRequest {
        context_len: 0,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(
        reasons(&plan),
        vec![
            (FLASH, RejectionReason::EmptyContext),
            (SDPA, RejectionReason::EmptyContext)
        ]
    );
}

#[test]
fn an_unsupported_head_dimension_is_named() {
    let request = AttentionRequest {
        head_dim: 80,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(
        reasons(&plan),
        vec![
            (FLASH, RejectionReason::HeadDimUnsupported(80)),
            (SDPA, RejectionReason::HeadDimUnsupported(80)),
        ]
    );
}

#[test]
fn zero_query_or_kv_heads_is_a_named_head_arrangement_rejection() {
    for (query_heads, kv_heads) in [(0, 2), (14, 0), (0, 0)] {
        let request = AttentionRequest {
            query_heads,
            kv_heads,
            ..decode()
        };
        let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
        assert_eq!(plan.choice, AttentionChoice::Reference);
        assert_eq!(
            reasons(&plan),
            vec![
                (FLASH, RejectionReason::ZeroHeads),
                (SDPA, RejectionReason::ZeroHeads)
            ],
            "heads {query_heads}/{kv_heads}"
        );
    }
}

#[test]
fn more_kv_heads_than_query_heads_is_rejected() {
    let request = AttentionRequest {
        query_heads: 2,
        kv_heads: 4,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    let reason = RejectionReason::KvHeadsExceedQueryHeads {
        query_heads: 2,
        kv_heads: 4,
    };
    assert_eq!(reasons(&plan), vec![(FLASH, reason), (SDPA, reason)]);
}

#[test]
fn query_heads_that_are_not_a_multiple_of_kv_heads_are_rejected() {
    let request = AttentionRequest {
        query_heads: 7,
        kv_heads: 2,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    let reason = RejectionReason::GroupingNotIntegral {
        query_heads: 7,
        kv_heads: 2,
    };
    assert_eq!(reasons(&plan), vec![(FLASH, reason), (SDPA, reason)]);
}

#[test]
fn gqa_group_ratios_at_the_edges_are_decided_exactly() {
    // (query heads, KV heads, accepted by the declared profiles)
    let cases = [
        (1, 1, true),   // plain multi-head attention: group 1
        (8, 1, true),   // group equal to the maximum (8)
        (9, 1, false),  // one past the maximum
        (14, 2, true),  // Qwen2.5 layout: group 7
        (8, 8, true),   // group 1 again, with equal heads
        (14, 4, false), // 14 is not a multiple of 4
        (2, 4, false),  // more KV heads than query heads
    ];
    for (query_heads, kv_heads, accepted) in cases {
        let request = AttentionRequest {
            query_heads,
            kv_heads,
            ..decode()
        };
        let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
        let chosen = matches!(plan.choice, AttentionChoice::Optimized(_));
        assert_eq!(chosen, accepted, "heads {query_heads}/{kv_heads}");
    }
}

#[test]
fn a_group_larger_than_the_profile_maximum_is_named_with_its_size() {
    let request = AttentionRequest {
        query_heads: 18,
        kv_heads: 2,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    let reason = RejectionReason::GroupSizeUnsupported {
        group_size: 9,
        max_group_size: 8,
    };
    assert_eq!(reasons(&plan), vec![(FLASH, reason), (SDPA, reason)]);
}

#[test]
fn an_empty_batch_or_query_is_rejected() {
    let no_batch = AttentionRequest {
        batch: 0,
        ..decode()
    };
    let no_query = AttentionRequest {
        query_len: 0,
        ..decode()
    };
    for request in [no_batch, no_query] {
        let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
        assert_eq!(plan.choice, AttentionChoice::Reference);
        assert_eq!(
            reasons(&plan),
            vec![
                (FLASH, RejectionReason::EmptyShape),
                (SDPA, RejectionReason::EmptyShape)
            ]
        );
    }
}

#[test]
fn a_workspace_that_overflows_is_named_instead_of_wrapping() {
    let request = AttentionRequest {
        batch: u64::MAX,
        ..decode()
    };
    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(
        reasons(&plan),
        vec![
            (FLASH, RejectionReason::WorkspaceOverflow),
            (SDPA, RejectionReason::WorkspaceOverflow),
        ]
    );
}

#[test]
fn workspace_over_headroom_falls_back_to_the_reference_path() {
    // The tiled profile needs 3696 bytes, the materialized one 28672.
    let plan = plan_attention(&decode(), &declared_profiles(), 3695);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(plan.workspace_bytes, 0);
    assert_eq!(
        reasons(&plan),
        vec![
            (
                FLASH,
                RejectionReason::WorkspaceOverHeadroom {
                    required_bytes: 3696,
                    headroom_bytes: 3695,
                },
            ),
            (
                SDPA,
                RejectionReason::WorkspaceOverHeadroom {
                    required_bytes: 28672,
                    headroom_bytes: 3695,
                },
            ),
        ]
    );
}

#[test]
fn workspace_exactly_at_headroom_is_accepted() {
    let plan = plan_attention(&decode(), &declared_profiles(), 3696);
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
    assert_eq!(plan.workspace_bytes, 3696);
}

#[test]
fn a_candidate_over_headroom_yields_to_a_smaller_one_that_fits() {
    let profiles = [
        synthetic("big", |_, _, _, _| Some(500)),
        synthetic("small", |_, _, _, _| Some(50)),
    ];
    let plan = plan_attention(&decode(), &profiles, 100);
    assert_eq!(plan.choice, AttentionChoice::Optimized("small"));
    assert_eq!(plan.workspace_bytes, 50);
}

#[test]
fn reference_is_retained_when_no_profile_is_declared() {
    let plan = plan_attention(&decode(), &[], u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(plan.workspace_bytes, 0);
    assert!(plan.rejections.is_empty());
}

#[test]
fn reference_is_retained_and_every_candidate_is_named_when_none_qualifies() {
    let request = AttentionRequest {
        dtype: AttentionDType::BFloat16,
        ..prefill()
    };
    let profiles = declared_profiles();
    let plan = plan_attention(&request, &profiles, u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Reference);
    assert_eq!(plan.rejections.len(), profiles.len());
    for (rejection, profile) in plan.rejections.iter().zip(&profiles) {
        assert_eq!(rejection.profile, profile.id);
    }
}

#[test]
fn a_smaller_workspace_wins_over_a_smaller_id() {
    let profiles = [
        synthetic("a-profile", |_, _, _, _| Some(200)),
        synthetic("z-profile", |_, _, _, _| Some(100)),
    ];
    let plan = plan_attention(&decode(), &profiles, u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Optimized("z-profile"));
    assert_eq!(plan.workspace_bytes, 100);
}

#[test]
fn equal_workspaces_break_ties_by_profile_id_whatever_the_order() {
    let forward = [
        synthetic("beta", fixed_workspace),
        synthetic("alpha", fixed_workspace),
    ];
    let backward = [
        synthetic("alpha", fixed_workspace),
        synthetic("beta", fixed_workspace),
    ];
    let first = plan_attention(&decode(), &forward, u64::MAX);
    let second = plan_attention(&decode(), &backward, u64::MAX);
    assert_eq!(first.choice, AttentionChoice::Optimized("alpha"));
    assert_eq!(first.choice, second.choice);
    assert_eq!(first.workspace_bytes, second.workspace_bytes);
}

#[test]
fn the_same_inputs_always_produce_the_same_plan() {
    let profiles = declared_profiles();
    let first = plan_attention(&decode(), &profiles, 10_000);
    for _ in 0..8 {
        assert_eq!(plan_attention(&decode(), &profiles, 10_000), first);
    }
}

#[test]
fn odd_shapes_never_panic_and_never_select_an_undeclared_profile() {
    let values = [0_u64, 1, 2, 3, u64::MAX];
    let profiles = declared_profiles();
    for &batch in &values {
        for &query_heads in &values {
            for &kv_heads in &values {
                for &query_len in &values {
                    for &context_len in &values {
                        for &head_dim in &values {
                            for phase in
                                [AttentionPhase::Prefill, AttentionPhase::IncrementalDecode]
                            {
                                let request = AttentionRequest {
                                    phase,
                                    dtype: AttentionDType::Float32,
                                    mask: AttentionMask::Causal,
                                    batch,
                                    query_heads,
                                    kv_heads,
                                    query_len,
                                    context_len,
                                    head_dim,
                                };
                                for headroom in [0, u64::MAX] {
                                    let plan = plan_attention(&request, &profiles, headroom);
                                    assert!(plan.rejections.len() <= profiles.len());
                                    match plan.choice {
                                        AttentionChoice::Optimized(id) => {
                                            assert!(profiles.iter().any(|p| p.id == id));
                                            assert!(
                                                plan.rejections.iter().all(|r| r.profile != id),
                                                "a selected profile is never also rejected"
                                            );
                                        }
                                        AttentionChoice::Reference => {
                                            assert_eq!(plan.workspace_bytes, 0);
                                            assert_eq!(plan.rejections.len(), profiles.len());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_multi_row_decode_is_rejected_by_the_single_row_profile() {
    // 32 query rows against 32 keys, within every other limit of the profile
    // and with room in the headroom: only the query length rules it out.
    let request = AttentionRequest {
        batch: 1,
        query_heads: 1,
        kv_heads: 1,
        query_len: 32,
        context_len: 32,
        head_dim: 64,
        ..decode()
    };

    let plan = plan_attention(&request, &declared_profiles(), u64::MAX);
    assert_eq!(plan.choice, AttentionChoice::Optimized(FLASH));
    assert_eq!(
        reasons(&plan),
        vec![(
            SDPA,
            RejectionReason::QueryLenUnsupported {
                query_len: 32,
                max_query_len: 1
            }
        )]
    );

    // With only the single-row profile available, the reference path serves it.
    let alone = plan_attention(
        &request,
        &[crate::attention_profile::SDPA_DECODE_F32],
        u64::MAX,
    );
    assert_eq!(alone.choice, AttentionChoice::Reference);
}

#[test]
fn a_single_row_decode_is_still_accepted_by_the_single_row_profile() {
    let plan = plan_attention(&decode(), &declared_profiles(), u64::MAX);
    assert!(reasons(&plan).is_empty());
}
