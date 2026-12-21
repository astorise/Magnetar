//! Tests of `fusion_qualification`: every pattern qualifies on the Reference
//! CPU Provider, every rejection reason is reachable, the cost rules and the
//! tolerance rules are exact at their boundaries, and the harness is
//! deterministic.

use crate::execution_graph::{ExecutionGraph, ExecutionNodeId, TensorAliasing, TensorEdgeId};
use crate::fusion_qualification::*;
use crate::graph_fusion::FUSED_NODE_NAMES;
use crate::{ComputeDType, DTypeDescriptor, OperatorFamily, OperatorId};

const SHAPE: MatmulShape = MatmulShape { m: 3, k: 37, n: 21 };

fn policy() -> QualificationPolicy {
    QualificationPolicy::default()
}

fn case(shape: MatmulShape, magnitude: f32) -> QualificationCase {
    QualificationCase {
        shape,
        seed: 7,
        magnitude,
    }
}

/// Replaces the Operator of `node` in `graph`, keeping its family.
fn set_operator(graph: &mut ExecutionGraph, node: &str, operator: &str) {
    let node = graph
        .nodes
        .get_mut(&ExecutionNodeId::new(node))
        .expect("the node exists");
    node.operator = OperatorId::magnetar(operator, 1, OperatorFamily::Tensor);
}

/// Runs `qualify_with` over `cases` on the `silu-mul` pair. The case with
/// index `tampered` uses a fused graph whose `mul` is swapped for `add`: the
/// same outputs and launches, different values.
fn qualify_with_one_tampered(cases: &[QualificationCase], tampered: usize) -> QualificationReport {
    let mut index = 0;
    qualify_with("silu-mul", cases, &policy(), |case| {
        let honest = index != tampered;
        index += 1;
        let unfused = FusionPattern::SiluMul.unfused_graph(case.shape);
        let (fused, fusions) = if honest {
            FusionPattern::SiluMul.fuse(&unfused)
        } else {
            let (mut fused, fusions) = FusionPattern::SiluMul.fuse(&unfused);
            set_operator(&mut fused, "act", "add");
            (fused, fusions)
        };
        Ok((unfused, fused, fusions))
    })
    .expect("the harness runs")
}

#[test]
fn every_pattern_qualifies_on_the_reference_provider_with_zero_error() {
    for pattern in FusionPattern::ALL {
        let report = qualify_pattern(pattern, &default_cases(), &policy()).expect("runs");
        assert_eq!(report.pattern, pattern.id());
        assert_eq!(
            report.verdict,
            QualificationVerdict::Qualified,
            "{pattern:?}"
        );
        assert_eq!(report.cases_checked, default_cases().len());
        // The Reference CPU fused Operators are the pairs they replace.
        assert_eq!(report.max_abs_error, 0.0, "{pattern:?}");
        assert_eq!(report.max_rel_error, 0.0, "{pattern:?}");
        assert!(
            report.fused.launches < report.unfused.launches,
            "{pattern:?}"
        );
        assert!(
            report.fused.workspace_bytes <= report.unfused.workspace_bytes,
            "{pattern:?}"
        );
    }
}

#[test]
fn pattern_ids_are_the_fused_node_names_the_runtime_emits() {
    let mut ids: Vec<&str> = FusionPattern::ALL.iter().map(|p| p.id()).collect();
    ids.sort_unstable();
    let mut names = FUSED_NODE_NAMES.to_vec();
    names.sort_unstable();
    assert_eq!(ids, names);
}

#[test]
fn costs_are_derived_from_the_plans_of_both_paths() {
    let unfused = FusionPattern::MatmulBias.unfused_graph(SHAPE);
    let (fused, count) = FusionPattern::MatmulBias.fuse(&unfused);
    assert_eq!(count, 1);
    // Two launches in a chain: one barrier, and the `p` intermediate
    // (3 x 21 f32) is the workspace.
    assert_eq!(
        path_cost(&unfused).unwrap(),
        PathCost {
            launches: 2,
            synchronization_points: 1,
            workspace_bytes: 3 * 21 * 4,
        }
    );
    // One fused launch, no barrier, no workspace.
    assert_eq!(
        path_cost(&fused).unwrap(),
        PathCost {
            launches: 1,
            synchronization_points: 0,
            workspace_bytes: 0,
        }
    );
}

#[test]
fn the_gated_pattern_costs_four_launches_and_three_intermediates() {
    let shape = MatmulShape {
        m: 2,
        k: 129,
        n: 33,
    };
    let unfused = FusionPattern::GatedMatmul.unfused_graph(shape);
    let (fused, count) = FusionPattern::GatedMatmul.fuse(&unfused);
    assert_eq!(count, 3, "silu-mul plus the two matmuls");
    let intermediate = 2 * 33 * 4;
    assert_eq!(
        path_cost(&unfused).unwrap(),
        PathCost {
            launches: 4,
            // gate and up matmuls, then silu, then mul.
            synchronization_points: 2,
            workspace_bytes: 3 * intermediate,
        }
    );
    assert_eq!(
        path_cost(&fused).unwrap(),
        PathCost {
            launches: 1,
            synchronization_points: 0,
            workspace_bytes: 0,
        }
    );
}

#[test]
fn a_refused_second_pass_leaves_the_gated_pattern_unfused() {
    let mut unfused = FusionPattern::GatedMatmul.unfused_graph(SHAPE);
    // The up projection is no longer a matmul, so `gated-matmul` is refused
    // while `silu-mul` would still apply.
    set_operator(&mut unfused, "up_mm", "gelu");
    let (graph, count) = FusionPattern::GatedMatmul.fuse(&unfused);
    assert_eq!(count, 0);
    assert_eq!(graph, unfused);
}

#[test]
fn a_pass_that_refuses_every_candidate_applies_nothing() {
    // An aliased intermediate is refused by `graph_fusion`, so the pattern
    // is not qualified: the harness rejects it as NoFusionApplied.
    let report = qualify_with("matmul-bias", &[case(SHAPE, 1.0)], &policy(), |case| {
        let mut unfused = FusionPattern::MatmulBias.unfused_graph(case.shape);
        let edge = unfused
            .edges
            .get_mut(&TensorEdgeId::new("p"))
            .expect("the intermediate exists");
        edge.aliasing = TensorAliasing::MayAlias(TensorEdgeId::new("p"));
        let (fused, count) = FusionPattern::MatmulBias.fuse(&unfused);
        assert_eq!(count, 0);
        Ok((unfused, fused, count))
    })
    .unwrap();
    assert_eq!(
        report.verdict,
        QualificationVerdict::Rejected {
            reason: RejectionReason::NoFusionApplied
        }
    );
}

#[test]
fn a_zero_fusion_count_is_rejected_even_with_identical_graphs() {
    let unfused = FusionPattern::SiluMul.unfused_graph(SHAPE);
    let inputs = BTreeMapInputs::for_graph(&unfused, 1.0);
    let outcome = qualify_case(&unfused, &unfused, 0, &inputs.0, &policy()).unwrap();
    assert_eq!(
        outcome.verdict,
        QualificationVerdict::Rejected {
            reason: RejectionReason::NoFusionApplied
        }
    );
}

/// The inputs of a graph for the tests below.
struct BTreeMapInputs(std::collections::BTreeMap<TensorEdgeId, crate::tensor::HostTensor>);

impl BTreeMapInputs {
    fn for_graph(graph: &ExecutionGraph, magnitude: f32) -> Self {
        let mut inputs = std::collections::BTreeMap::new();
        for (id, edge) in &graph.edges {
            if graph.nodes.values().any(|node| node.outputs.contains(id)) {
                continue;
            }
            let shape = edge.descriptor.shape.dimensions.clone();
            let count = shape.iter().product::<u64>() as usize;
            let values = seeded_values(7, id.as_str(), count, magnitude);
            inputs.insert(
                id.clone(),
                crate::tensor::HostTensor::new(shape, values).unwrap(),
            );
        }
        Self(inputs)
    }
}

#[test]
fn a_fused_path_with_a_missing_output_is_rejected_as_an_output_mismatch() {
    let unfused = FusionPattern::MatmulBias.unfused_graph(SHAPE);
    let mut fused = unfused.clone();
    // Drop the bias add and its output: the fused path returns `p` instead.
    fused.nodes.remove(&ExecutionNodeId::new("bias_add"));
    fused.edges.remove(&TensorEdgeId::new("y"));
    let inputs = BTreeMapInputs::for_graph(&unfused, 1.0);
    let outcome = qualify_case(&unfused, &fused, 1, &inputs.0, &policy()).unwrap();
    assert_eq!(
        outcome.verdict,
        QualificationVerdict::Rejected {
            reason: RejectionReason::OutputMismatch {
                edge: "y".to_string()
            }
        }
    );
}

#[test]
fn a_tampered_fused_path_is_rejected_for_exceeding_the_tolerance() {
    let report = qualify_with_one_tampered(&[case(SHAPE, 1.0)], 0);
    match report.verdict {
        QualificationVerdict::Rejected {
            reason:
                RejectionReason::ToleranceExceeded {
                    max_abs_error,
                    max_rel_error,
                },
        } => {
            assert!(max_abs_error > 0.0);
            assert!(max_rel_error > 0.0);
        }
        other => panic!("expected a tolerance rejection, got {other:?}"),
    }
    assert!(report.max_abs_error > 0.0);
}

#[test]
fn a_non_finite_disagreement_is_rejected_before_the_tolerance_is_judged() {
    // With the 1e30 inputs the unfused `p + bias` overflows to infinity, and
    // `p * bias` does not carry the same sign: the classes differ.
    let report = qualify_with_one_tampered(&[case(SHAPE, 1e30)], 0);
    assert!(
        matches!(
            report.verdict,
            QualificationVerdict::Rejected {
                reason: RejectionReason::NonFiniteMismatch { .. }
            }
        ),
        "got {:?}",
        report.verdict
    );
}

#[test]
fn the_report_stops_at_the_first_rejected_case() {
    let cases = [
        case(MatmulShape { m: 1, k: 1, n: 1 }, 1.0),
        case(SHAPE, 1.0),
        case(MatmulShape { m: 2, k: 5, n: 3 }, 1.0),
    ];
    let report = qualify_with_one_tampered(&cases, 1);
    assert_eq!(report.cases_checked, 2);
    assert!(matches!(
        report.verdict,
        QualificationVerdict::Rejected { .. }
    ));
}

#[test]
fn the_report_takes_the_largest_cost_and_error_over_the_cases() {
    let cases = [
        case(MatmulShape { m: 1, k: 1, n: 1 }, 1.0),
        case(SHAPE, 1.0),
    ];
    let report = qualify_pattern(FusionPattern::MatmulBias, &cases, &policy()).unwrap();
    assert_eq!(report.cases_checked, 2);
    assert_eq!(report.unfused.workspace_bytes, 3 * 21 * 4);
    assert_eq!(report.unfused.launches, 2);
    assert_eq!(report.fused.workspace_bytes, 0);
    assert_eq!(report.fused.launches, 1);
}

#[test]
fn an_empty_case_list_qualifies_with_no_cases() {
    let report = qualify_pattern(FusionPattern::SiluMul, &[], &policy()).unwrap();
    assert_eq!(report.cases_checked, 0);
    assert_eq!(report.verdict, QualificationVerdict::Qualified);
}

#[test]
fn an_unsupported_dtype_is_refused_before_evaluation() {
    let unfused = FusionPattern::SiluMul.unfused_graph(SHAPE);
    let mut fused = unfused.clone();
    fused
        .edges
        .get_mut(&TensorEdgeId::new("up"))
        .unwrap()
        .descriptor
        .dtype = DTypeDescriptor::portable(ComputeDType::Float16);
    let inputs = BTreeMapInputs::for_graph(&unfused, 1.0);
    let error = qualify_case(&unfused, &fused, 1, &inputs.0, &policy()).unwrap_err();
    assert_eq!(
        error,
        HarnessError::UnsupportedDType {
            edge: "up".to_string()
        }
    );
}

#[test]
fn a_graph_with_a_cycle_has_no_cost() {
    let mut graph = FusionPattern::SiluMul.unfused_graph(SHAPE);
    // `act` now reads `y`, which `mul` produces from `sg`, which `act` makes.
    graph
        .nodes
        .get_mut(&ExecutionNodeId::new("act"))
        .unwrap()
        .inputs = vec![TensorEdgeId::new("y")];
    assert!(matches!(
        path_cost(&graph),
        Err(HarnessError::InvalidGraph { .. })
    ));
}

#[test]
fn a_chain_of_three_nodes_has_two_barriers_and_only_intermediates_as_workspace() {
    let graph = FusionPattern::GatedMatmul.unfused_graph(SHAPE);
    let cost = path_cost(&graph).unwrap();
    assert_eq!(cost.synchronization_points, 2);
    // Inputs and the output are not workspace: three intermediates only.
    assert_eq!(cost.workspace_bytes, 3 * 3 * 21 * 4);
}

#[test]
fn invalid_tolerances_are_refused_by_every_entry_point() {
    for tolerance in [
        Tolerance {
            absolute: f64::NAN,
            relative: 0.0,
        },
        Tolerance {
            absolute: f64::INFINITY,
            relative: 0.0,
        },
        Tolerance {
            absolute: 0.0,
            relative: -1.0,
        },
    ] {
        let policy = QualificationPolicy {
            tolerance,
            ..QualificationPolicy::default()
        };
        assert_eq!(
            qualify_pattern(FusionPattern::MatmulBias, &default_cases(), &policy),
            Err(HarnessError::InvalidTolerance)
        );
    }
}

#[test]
fn a_zero_tolerance_is_valid_and_exact_outputs_pass_it() {
    let policy = QualificationPolicy {
        tolerance: Tolerance {
            absolute: 0.0,
            relative: 0.0,
        },
        ..QualificationPolicy::default()
    };
    let report = qualify_pattern(FusionPattern::MatmulResidual, &default_cases(), &policy).unwrap();
    assert_eq!(report.verdict, QualificationVerdict::Qualified);
}

#[test]
fn identical_values_have_zero_error() {
    let stats = compare_values(&[1.0, -2.5], &[1.0, -2.5], DEFAULT_TOLERANCE).unwrap();
    assert_eq!(stats, ErrorStats::EMPTY);
}

#[test]
fn the_absolute_bound_is_inclusive() {
    let at_bound = Tolerance {
        absolute: 0.5,
        relative: 0.0,
    };
    let stats = compare_values(&[0.5], &[0.0], at_bound).unwrap();
    assert!(stats.within_tolerance);
    let below = Tolerance {
        absolute: 0.4999,
        relative: 0.0,
    };
    assert!(
        !compare_values(&[0.5], &[0.0], below)
            .unwrap()
            .within_tolerance
    );
}

#[test]
fn the_relative_bound_is_taken_against_the_unfused_value() {
    let tight = Tolerance {
        absolute: 0.0,
        relative: 0.05,
    };
    let stats = compare_values(&[1.1], &[1.0], tight).unwrap();
    assert!(!stats.within_tolerance);
    assert!((stats.max_rel_error - 0.1).abs() < 1e-6);
    let loose = Tolerance {
        absolute: 0.0,
        relative: 0.2,
    };
    assert!(
        compare_values(&[1.1], &[1.0], loose)
            .unwrap()
            .within_tolerance
    );
}

#[test]
fn a_difference_against_an_unfused_zero_is_infinitely_relative() {
    let stats = compare_values(
        &[1e-3],
        &[0.0],
        Tolerance {
            absolute: 1e-2,
            relative: 0.0,
        },
    )
    .unwrap();
    assert!(stats.within_tolerance);
    assert!(stats.max_rel_error.is_infinite());
    let zero = compare_values(
        &[0.0],
        &[0.0],
        Tolerance {
            absolute: 0.0,
            relative: 0.0,
        },
    )
    .unwrap();
    assert_eq!(zero.max_rel_error, 0.0);
}

#[test]
fn the_largest_error_and_the_failure_of_any_element_are_kept() {
    let stats = compare_values(
        &[0.1, 0.5],
        &[0.0, 0.0],
        Tolerance {
            absolute: 0.0,
            relative: 0.0,
        },
    )
    .unwrap();
    assert_eq!(stats.max_abs_error, 0.5);
    assert!(!stats.within_tolerance);
    // One element out of tolerance fails the pair even when the other passes.
    let mixed = compare_values(
        &[5.0, 0.0],
        &[0.0, 0.0],
        Tolerance {
            absolute: 1.0,
            relative: 0.0,
        },
    )
    .unwrap();
    assert!(!mixed.within_tolerance);
}

#[test]
fn matching_non_finite_values_are_equal_and_not_compared() {
    let stats = compare_values(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5],
        Tolerance {
            absolute: 0.6,
            relative: 0.0,
        },
    )
    .unwrap();
    assert_eq!(stats.max_abs_error, 0.5);
    assert!(stats.within_tolerance);
}

#[test]
fn a_non_finite_value_facing_a_finite_one_is_a_mismatch_in_either_direction() {
    let tolerance = DEFAULT_TOLERANCE;
    let fused_nan = compare_values(&[f32::NAN], &[1.0], tolerance).unwrap_err();
    assert_eq!(fused_nan.fused, ValueClass::Nan);
    assert_eq!(fused_nan.unfused, ValueClass::Finite);
    assert_eq!(fused_nan.index, 0);
    let unfused_nan = compare_values(&[1.0, 2.0], &[0.0, f32::NAN], tolerance).unwrap_err();
    assert_eq!(unfused_nan.index, 1);
    assert_eq!(unfused_nan.unfused, ValueClass::Nan);
    let infinite = compare_values(&[f32::INFINITY], &[3.0], tolerance).unwrap_err();
    assert_eq!(infinite.fused, ValueClass::PositiveInfinity);
    let opposite = compare_values(&[f32::NEG_INFINITY], &[f32::INFINITY], tolerance).unwrap_err();
    assert_eq!(opposite.fused, ValueClass::NegativeInfinity);
    assert_eq!(opposite.unfused, ValueClass::PositiveInfinity);
}

#[test]
fn classify_names_each_class() {
    assert_eq!(classify(0.0), ValueClass::Finite);
    assert_eq!(classify(f32::MAX), ValueClass::Finite);
    assert_eq!(classify(f32::NAN), ValueClass::Nan);
    assert_eq!(classify(f32::INFINITY), ValueClass::PositiveInfinity);
    assert_eq!(classify(f32::NEG_INFINITY), ValueClass::NegativeInfinity);
}

#[test]
fn a_blank_justification_does_not_excuse_extra_launches() {
    let fused = PathCost {
        launches: 3,
        synchronization_points: 0,
        workspace_bytes: 0,
    };
    let unfused = PathCost {
        launches: 2,
        ..fused
    };
    assert_eq!(
        cost_rejection(fused, unfused, &policy()),
        Some(RejectionReason::MoreLaunches {
            fused: 3,
            unfused: 2
        })
    );
    let blank = QualificationPolicy {
        launch_justification: Some("   ".to_string()),
        ..QualificationPolicy::default()
    };
    assert!(cost_rejection(fused, unfused, &blank).is_some());
    let justified = QualificationPolicy {
        launch_justification: Some("a documented extra launch".to_string()),
        ..QualificationPolicy::default()
    };
    assert_eq!(cost_rejection(fused, unfused, &justified), None);
}

#[test]
fn a_blank_justification_does_not_excuse_extra_workspace() {
    let fused = PathCost {
        launches: 1,
        synchronization_points: 0,
        workspace_bytes: 8,
    };
    let unfused = PathCost {
        workspace_bytes: 4,
        ..fused
    };
    assert_eq!(
        cost_rejection(fused, unfused, &policy()),
        Some(RejectionReason::MoreWorkspace {
            fused: 8,
            unfused: 4
        })
    );
    let blank = QualificationPolicy {
        workspace_justification: Some(String::new()),
        ..QualificationPolicy::default()
    };
    assert!(cost_rejection(fused, unfused, &blank).is_some());
    let justified = QualificationPolicy {
        workspace_justification: Some("a documented staging buffer".to_string()),
        ..QualificationPolicy::default()
    };
    assert_eq!(cost_rejection(fused, unfused, &justified), None);
}

#[test]
fn equal_or_smaller_costs_are_not_rejected() {
    let cost = PathCost {
        launches: 2,
        synchronization_points: 1,
        workspace_bytes: 16,
    };
    assert_eq!(cost_rejection(cost, cost, &policy()), None);
    let smaller = PathCost {
        launches: 1,
        synchronization_points: 0,
        workspace_bytes: 0,
    };
    assert_eq!(cost_rejection(smaller, cost, &policy()), None);
}

#[test]
fn seeded_values_are_deterministic_bounded_and_name_dependent() {
    let first = seeded_values(9, "a", 64, 2.0);
    assert_eq!(first, seeded_values(9, "a", 64, 2.0));
    assert_eq!(first.len(), 64);
    assert!(first.iter().all(|value| value.abs() <= 2.0));
    assert_ne!(first, seeded_values(9, "b", 64, 2.0));
    assert_ne!(first, seeded_values(10, "a", 64, 2.0));
}

#[test]
fn the_default_cases_include_tail_shapes_and_overflowing_magnitudes() {
    let cases = default_cases();
    assert_eq!(cases.len(), 8);
    assert!(
        cases
            .iter()
            .any(|c| c.shape == MatmulShape { m: 1, k: 1, n: 1 })
    );
    assert!(cases.iter().any(|c| c.magnitude >= 1e6));
    assert!(cases.iter().any(|c| c.magnitude >= 1e30));
}

#[test]
fn tensors_of_different_shapes_are_not_compared() {
    let tensor = |shape: Vec<u64>| {
        let count = shape.iter().product::<u64>() as usize;
        crate::tensor::HostTensor::new(shape, vec![1.0; count]).unwrap()
    };
    assert_eq!(
        compare_tensors(&tensor(vec![2, 4]), &tensor(vec![8]), DEFAULT_TOLERANCE),
        Err(TensorMismatch::Shape)
    );
    assert_eq!(
        compare_tensors(&tensor(vec![2, 4]), &tensor(vec![4, 2]), DEFAULT_TOLERANCE),
        Err(TensorMismatch::Shape)
    );
    assert_eq!(
        compare_tensors(&tensor(vec![2, 4]), &tensor(vec![2, 4]), DEFAULT_TOLERANCE),
        Ok(ErrorStats::EMPTY)
    );
    // Equal shapes over data of another length: `HostTensor` fields are
    // public, so a malformed pair can be built and must not be compared
    // over the shorter prefix.
    let short = crate::tensor::HostTensor {
        shape: vec![2, 4],
        data: vec![1.0; 3],
    };
    assert_eq!(
        compare_tensors(&tensor(vec![2, 4]), &short, DEFAULT_TOLERANCE),
        Err(TensorMismatch::Shape)
    );
}

/// Replaces the whole Operator identity of `node`, so a test can give a
/// built-in name a foreign namespace or an unsupported version.
fn set_operator_id(graph: &mut ExecutionGraph, node: &str, operator: OperatorId) {
    graph
        .nodes
        .get_mut(&ExecutionNodeId::new(node))
        .expect("the node exists")
        .operator = operator;
}

#[test]
fn a_foreign_namespace_or_unsupported_version_is_not_run_as_the_built_in_operator() {
    let unfused = FusionPattern::SiluMul.unfused_graph(SHAPE);
    let (fused, fusions) = FusionPattern::SiluMul.fuse(&unfused);
    let inputs = BTreeMapInputs::for_graph(&unfused, 1.0);
    let honest = qualify_case(&unfused, &fused, fusions, &inputs.0, &policy());
    assert!(honest.is_ok(), "the untouched graphs still run");

    for operator in [
        OperatorId::new("acme", "mul", 1, OperatorFamily::Tensor),
        OperatorId::magnetar("mul", 99, OperatorFamily::Tensor),
    ] {
        let mut tampered = unfused.clone();
        set_operator_id(&mut tampered, "act", operator.clone());
        let error = qualify_case(&tampered, &fused, fusions, &inputs.0, &policy())
            .expect_err("an operator the Provider does not advertise must not run");
        assert_eq!(
            error,
            HarnessError::NoAdvertisement {
                operator: operator.to_string()
            }
        );
    }
}
