use crate::DeviceBinding;
use crate::moe_expert_placement::{
    ExpertKey, ExpertPlacement, ExpertPlacementInputs, ExpertPlacementRejection, ExpertSpec,
    evaluate_proposal, plan_rebalance,
};
use crate::multi_device_placement::MultiDevicePlacementGeneration;
use magnetar_core::DeviceId;
use std::collections::{BTreeMap, BTreeSet};

fn dev(name: &str) -> DeviceBinding {
    DeviceBinding::new(DeviceId::new(name))
}

fn key(expert: u32) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

fn devices(names: &[&str]) -> BTreeSet<DeviceBinding> {
    names.iter().map(|name| dev(name)).collect()
}

fn generation(value: u64) -> MultiDevicePlacementGeneration {
    MultiDevicePlacementGeneration::new(value)
}

/// Every expert on the named Devices, generation 1.
fn placement(pairs: &[(u32, &[&str])]) -> ExpertPlacement {
    let replicas = pairs
        .iter()
        .map(|(expert, names)| (key(*expert), devices(names)))
        .collect();
    ExpertPlacement::new(generation(1), replicas).expect("valid placement")
}

fn spec(bytes: u64, demand: u64) -> ExpertSpec {
    ExpertSpec { bytes, demand }
}

/// Two Devices with ample memory, one link of `link_bytes`.
fn two_devices(link_bytes: u64) -> ExpertPlacementInputs {
    two_devices_with_minimum(1, link_bytes)
}

fn two_devices_with_minimum(minimum: u64, link_bytes: u64) -> ExpertPlacementInputs {
    ExpertPlacementInputs::new(minimum)
        .expect("inputs")
        .with_device(dev("gpu0"), 1_000)
        .expect("gpu0")
        .with_device(dev("gpu1"), 1_000)
        .expect("gpu1")
        .with_link(dev("gpu0"), dev("gpu1"), link_bytes)
        .expect("link")
}

/// Four experts, one hot (demand 100) and three cold (demand 10), all on gpu0.
fn skewed_inputs() -> ExpertPlacementInputs {
    skewed_inputs_with_minimum(1)
}

fn skewed_inputs_with_minimum(minimum: u64) -> ExpertPlacementInputs {
    two_devices_with_minimum(minimum, 1_000)
        .with_expert(key(0), spec(10, 100))
        .expect("e0")
        .with_expert(key(1), spec(10, 10))
        .expect("e1")
        .with_expert(key(2), spec(10, 10))
        .expect("e2")
        .with_expert(key(3), spec(10, 10))
        .expect("e3")
}

fn skewed_placement() -> ExpertPlacement {
    placement(&[
        (0, &["gpu0"]),
        (1, &["gpu0"]),
        (2, &["gpu0"]),
        (3, &["gpu0"]),
    ])
}

#[test]
fn balance_improves_on_skewed_demand() {
    let inputs = skewed_inputs();
    let current = skewed_placement();

    let plan = plan_rebalance(&inputs, &current).expect("rebalance accepted");

    assert_eq!(plan.cost.max_load_before, 130);
    assert_eq!(plan.cost.max_load_after, 65);
    assert_eq!(plan.placement.generation().value(), 2);
    assert_eq!(plan.cost.device_load_after[&dev("gpu0")], 65);
    assert_eq!(plan.cost.device_load_after[&dev("gpu1")], 65);
    for expert in 0..4 {
        let replicas = plan.placement.replicas(key(expert)).expect("covered");
        assert!(
            !replicas.is_empty(),
            "expert {expert} must stay on a Device"
        );
    }
}

#[test]
fn duplication_respects_memory_and_link_budgets() {
    let hot_and_cold = |gpu1_budget: u64, link_bytes: u64| {
        ExpertPlacementInputs::new(1)
            .expect("inputs")
            .with_device(dev("gpu0"), 1_000)
            .expect("gpu0")
            .with_device(dev("gpu1"), gpu1_budget)
            .expect("gpu1")
            .with_link(dev("gpu0"), dev("gpu1"), link_bytes)
            .expect("link")
            .with_expert(key(0), spec(100, 1_000))
            .expect("hot")
            .with_expert(key(1), spec(100, 1))
            .expect("cold")
    };
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu0"])]);

    // The hot expert is duplicated onto gpu1 with exactly enough room and link.
    let plan = plan_rebalance(&hot_and_cold(100, 100), &current).expect("duplicated");
    assert_eq!(
        plan.placement.replicas(key(0)),
        Some(&devices(&["gpu0", "gpu1"]))
    );
    assert_eq!(plan.placement.replicas(key(1)), Some(&devices(&["gpu0"])));
    assert_eq!(plan.cost.duplicated_bytes, 100);
    assert_eq!(plan.cost.bytes_moved, 100);
    assert_eq!(plan.cost.link_usage[&(dev("gpu0"), dev("gpu1"))], 100);

    // One byte short on the link: no duplication, and no move is feasible.
    assert_eq!(
        plan_rebalance(&hot_and_cold(100, 99), &current),
        Err(ExpertPlacementRejection::InsufficientImprovement {
            before_max_load: 1_001,
            after_max_load: 1_001,
            required: 1,
        })
    );
    // One byte short on gpu1's memory: same outcome.
    assert_eq!(
        plan_rebalance(&hot_and_cold(99, 100), &current),
        Err(ExpertPlacementRejection::InsufficientImprovement {
            before_max_load: 1_001,
            after_max_load: 1_001,
            required: 1,
        })
    );
}

#[test]
fn affinity_is_honoured_by_search_and_proposals() {
    let inputs = two_devices(1_000)
        .with_expert(key(0), spec(10, 1_000))
        .expect("pinned hot")
        .with_expert(key(1), spec(10, 500))
        .expect("free cold")
        .with_affinity(key(0), [dev("gpu0")])
        .expect("pin");
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu0"])]);

    let plan = plan_rebalance(&inputs, &current).expect("rebalance accepted");
    assert_eq!(plan.placement.replicas(key(0)), Some(&devices(&["gpu0"])));
    assert_eq!(plan.placement.replicas(key(1)), Some(&devices(&["gpu1"])));

    let proposal = BTreeMap::from([
        (key(0), devices(&["gpu0", "gpu1"])),
        (key(1), devices(&["gpu1"])),
    ]);
    assert_eq!(
        evaluate_proposal(&inputs, &current, &proposal),
        Err(ExpertPlacementRejection::AffinityViolated {
            expert: key(0),
            device: dev("gpu1"),
        })
    );
}

#[test]
fn rebalance_violating_link_or_memory_is_rejected_and_current_is_kept() {
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu0"])]);
    let before = current.clone();
    let tight_link = ExpertPlacementInputs::new(1)
        .expect("inputs")
        .with_device(dev("gpu0"), 1_000)
        .expect("gpu0")
        .with_device(dev("gpu1"), 100)
        .expect("gpu1")
        .with_link(dev("gpu0"), dev("gpu1"), 50)
        .expect("link")
        .with_expert(key(0), spec(100, 1_000))
        .expect("hot")
        .with_expert(key(1), spec(100, 1))
        .expect("cold");

    let over_link = BTreeMap::from([
        (key(0), devices(&["gpu0", "gpu1"])),
        (key(1), devices(&["gpu0"])),
    ]);
    assert_eq!(
        evaluate_proposal(&tight_link, &current, &over_link),
        Err(ExpertPlacementRejection::LinkCapacityExceeded {
            from: dev("gpu0"),
            to: dev("gpu1"),
            required_bytes: 100,
            capacity_bytes: 50,
        })
    );
    assert_eq!(current, before);
    assert_eq!(current.generation().value(), 1);

    let roomy_link = ExpertPlacementInputs::new(1)
        .expect("inputs")
        .with_device(dev("gpu0"), 1_000)
        .expect("gpu0")
        .with_device(dev("gpu1"), 100)
        .expect("gpu1")
        .with_link(dev("gpu0"), dev("gpu1"), 1_000)
        .expect("link")
        .with_expert(key(0), spec(100, 1_000))
        .expect("hot")
        .with_expert(key(1), spec(100, 1))
        .expect("cold");
    let over_memory = BTreeMap::from([(key(0), devices(&["gpu1"])), (key(1), devices(&["gpu1"]))]);
    assert_eq!(
        evaluate_proposal(&roomy_link, &current, &over_memory),
        Err(ExpertPlacementRejection::MemoryBudgetExceeded {
            device: dev("gpu1"),
            required_bytes: 200,
            budget_bytes: 100,
        })
    );
    assert_eq!(current, before);
    assert_eq!(current.generation().value(), 1);
}

#[test]
fn minimum_improvement_gate_rejects_small_gains() {
    let current = skewed_placement();
    assert_eq!(
        ExpertPlacementInputs::new(0),
        Err(ExpertPlacementRejection::InvalidInput(
            "minimum improvement must be at least 1"
        ))
    );

    // The same search reaches a maximum of 65 (a gain of 65); a minimum of 100
    // refuses it.
    let demanding = skewed_inputs_with_minimum(100);
    assert_eq!(
        plan_rebalance(&demanding, &current),
        Err(ExpertPlacementRejection::InsufficientImprovement {
            before_max_load: 130,
            after_max_load: 65,
            required: 100,
        })
    );

    // A proposal that keeps the current placement is never an improvement.
    let unchanged = BTreeMap::from([
        (key(0), devices(&["gpu0"])),
        (key(1), devices(&["gpu0"])),
        (key(2), devices(&["gpu0"])),
        (key(3), devices(&["gpu0"])),
    ]);
    assert!(matches!(
        evaluate_proposal(&demanding, &current, &unchanged),
        Err(ExpertPlacementRejection::InsufficientImprovement { .. })
    ));
}

#[test]
fn no_path_without_a_declared_link_is_refused() {
    let inputs = ExpertPlacementInputs::new(1)
        .expect("inputs")
        .with_device(dev("gpu0"), 1_000)
        .expect("gpu0")
        .with_device(dev("gpu1"), 1_000)
        .expect("gpu1")
        .with_device(dev("gpu2"), 1_000)
        .expect("gpu2")
        .with_link(dev("gpu0"), dev("gpu2"), 1_000)
        .expect("only link")
        .with_expert(key(0), spec(10, 100))
        .expect("e0");
    let current = placement(&[(0, &["gpu0"])]);

    let proposal = BTreeMap::from([(key(0), devices(&["gpu0", "gpu1"]))]);
    assert_eq!(
        evaluate_proposal(&inputs, &current, &proposal),
        Err(ExpertPlacementRejection::NoPath {
            expert: key(0),
            to: dev("gpu1"),
        })
    );

    // The search never uses the missing pair: its replica goes to gpu2.
    let plan = plan_rebalance(&inputs, &current).expect("rebalance accepted");
    assert_eq!(
        plan.placement.replicas(key(0)),
        Some(&devices(&["gpu0", "gpu2"]))
    );
}

#[test]
fn rebalance_is_deterministic_and_ties_go_to_lower_expert_then_device() {
    let inputs = two_devices(1_000)
        .with_expert(key(0), spec(10, 10))
        .expect("e0")
        .with_expert(key(1), spec(10, 10))
        .expect("e1");
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu0"])]);

    let first = plan_rebalance(&inputs, &current).expect("accepted");
    let second = plan_rebalance(&inputs, &current).expect("accepted");
    assert_eq!(first, second);

    // Moving either expert gives the same objective; the lower expert key moves.
    assert_eq!(first.placement.replicas(key(0)), Some(&devices(&["gpu1"])));
    assert_eq!(first.placement.replicas(key(1)), Some(&devices(&["gpu0"])));
    assert_eq!(first.cost.max_load_after, 10);
}

#[test]
fn route_owner_is_one_replica_and_stable_under_unrelated_removal() {
    let full = placement(&[(0, &["gpu0", "gpu1", "gpu2"])]);
    let reduced = placement(&[(0, &["gpu0", "gpu1"])]);
    let mut counts: BTreeMap<DeviceBinding, u32> = BTreeMap::new();

    for route in 0..3_000u64 {
        let owner = full.route_owner(key(0), route).expect("owner").clone();
        assert!(full.replicas(key(0)).expect("set").contains(&owner));
        assert_eq!(full.route_owner(key(0), route), Some(&owner));
        *counts.entry(owner.clone()).or_default() += 1;

        if owner != dev("gpu2") {
            assert_eq!(
                reduced.route_owner(key(0), route),
                Some(&owner),
                "route {route} changed owner although its owner stayed"
            );
        }
    }
    for device in ["gpu0", "gpu1", "gpu2"] {
        let share = counts[&dev(device)];
        assert!(
            (750..=1_250).contains(&share),
            "{device} owns {share} of 3000 routes"
        );
    }
}

#[test]
fn structural_refusals_are_named() {
    assert_eq!(
        ExpertPlacementInputs::new(1)
            .expect("inputs")
            .with_device(dev("gpu0"), 1)
            .expect("gpu0")
            .with_device(dev("gpu0"), 1),
        Err(ExpertPlacementRejection::InvalidInput("duplicate device"))
    );
    assert_eq!(
        ExpertPlacementInputs::new(1)
            .expect("inputs")
            .with_expert(key(0), spec(0, 1)),
        Err(ExpertPlacementRejection::InvalidInput(
            "expert bytes must be non-zero"
        ))
    );
    assert_eq!(
        ExpertPlacementInputs::new(1)
            .expect("inputs")
            .with_device(dev("gpu0"), 1)
            .expect("gpu0")
            .with_link(dev("gpu0"), dev("gpu0"), 1),
        Err(ExpertPlacementRejection::InvalidInput(
            "link endpoints must differ"
        ))
    );
    assert_eq!(
        ExpertPlacement::new(generation(0), BTreeMap::new()),
        Err(ExpertPlacementRejection::InvalidInput(
            "generation must be non-zero"
        ))
    );

    // An expert with no declared size or a current placement missing an
    // expert is refused, never guessed.
    let inputs = two_devices(1_000)
        .with_expert(key(0), spec(10, 1))
        .expect("e0")
        .with_expert(key(1), spec(10, 1))
        .expect("e1");
    let missing = placement(&[(0, &["gpu0"])]);
    assert_eq!(
        plan_rebalance(&inputs, &missing),
        Err(ExpertPlacementRejection::UncoveredExpert(key(1)))
    );
    let unknown = placement(&[(0, &["gpu0"]), (1, &["gpu0"]), (2, &["gpu0"])]);
    assert_eq!(
        plan_rebalance(&inputs, &unknown),
        Err(ExpertPlacementRejection::UnknownExpert(key(2)))
    );
}

#[test]
fn a_squared_load_sum_overflow_is_a_named_rejection() {
    // Four Devices each hold one expert of demand 2^63: every load fits u64,
    // but the sum of their squares is exactly 2^128.
    let mut inputs = ExpertPlacementInputs::new(1).expect("inputs");
    let mut replicas = BTreeMap::new();
    for index in 0..4u32 {
        let name = format!("gpu{index}");
        inputs = inputs
            .with_device(dev(&name), 1)
            .expect("device")
            .with_expert(key(index), spec(1, 1u64 << 63))
            .expect("expert");
        replicas.insert(key(index), devices(&[&name]));
    }
    let current = ExpertPlacement::new(generation(1), replicas).expect("valid placement");

    let rejection = plan_rebalance(&inputs, &current).expect_err("the objective overflows");
    assert!(
        matches!(rejection, ExpertPlacementRejection::InvalidInput(reason) if reason.contains("overflow")),
        "expected a named overflow rejection, got {rejection:?}"
    );
}

const HUGE: u64 = 1 << 63;

fn overflow_inputs(
    devices_and_budgets: &[(&str, u64)],
    links: &[(&str, &str)],
) -> ExpertPlacementInputs {
    let mut inputs = ExpertPlacementInputs::new(1).expect("inputs");
    for (name, budget) in devices_and_budgets {
        inputs = inputs.with_device(dev(name), *budget).expect("device");
    }
    for (from, to) in links {
        inputs = inputs.with_link(dev(from), dev(to), HUGE).expect("link");
    }
    inputs
}

#[test]
fn a_duplicated_byte_product_overflow_is_a_named_rejection() {
    // One expert of 2^63 bytes replicated from gpu0 onto three more Devices:
    // every budget and link holds it, but 3 * 2^63 does not fit.
    let names = ["gpu0", "gpu1", "gpu2", "gpu3"];
    let budgets: Vec<(&str, u64)> = names.iter().map(|name| (*name, HUGE)).collect();
    let inputs = overflow_inputs(
        &budgets,
        &[("gpu0", "gpu1"), ("gpu0", "gpu2"), ("gpu0", "gpu3")],
    )
    .with_expert(key(0), spec(HUGE, 6))
    .expect("expert");
    let current = placement(&[(0, &["gpu0"])]);
    let proposed = BTreeMap::from([(key(0), devices(&names))]);

    assert_eq!(
        evaluate_proposal(&inputs, &current, &proposed).expect_err("the cost overflows"),
        ExpertPlacementRejection::InvalidInput("placement duplicated byte cost overflow")
    );
}

#[test]
fn a_duplicated_byte_sum_overflow_is_a_named_rejection() {
    // Two experts, each replicated once: each product is 2^63, their sum is not.
    let budgets = [
        ("gpu0", HUGE),
        ("gpu1", HUGE),
        ("gpu2", HUGE),
        ("gpu3", HUGE),
    ];
    let inputs = overflow_inputs(&budgets, &[("gpu0", "gpu2"), ("gpu1", "gpu3")])
        .with_expert(key(0), spec(HUGE, 10))
        .expect("e0")
        .with_expert(key(1), spec(HUGE, 10))
        .expect("e1");
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu1"])]);
    let proposed = BTreeMap::from([
        (key(0), devices(&["gpu0", "gpu2"])),
        (key(1), devices(&["gpu1", "gpu3"])),
    ]);

    assert_eq!(
        evaluate_proposal(&inputs, &current, &proposed).expect_err("the sum overflows"),
        ExpertPlacementRejection::InvalidInput("placement duplicated byte cost overflow")
    );
}

#[test]
fn a_moved_byte_sum_overflow_is_a_named_rejection() {
    // Two 2^63-byte experts each move to a new Device and nothing is duplicated,
    // so only the bytes moved reach 2^64. A small hot expert on gpu0 gives the
    // move a real load improvement.
    let budgets = [
        ("gpu0", u64::MAX),
        ("gpu1", HUGE),
        ("gpu2", HUGE),
        ("gpu3", HUGE),
    ];
    let inputs = overflow_inputs(&budgets, &[("gpu0", "gpu2"), ("gpu1", "gpu3")])
        .with_expert(key(0), spec(HUGE, 5))
        .expect("e0")
        .with_expert(key(1), spec(HUGE, 5))
        .expect("e1")
        .with_expert(key(2), spec(1, 100))
        .expect("hot");
    let current = placement(&[(0, &["gpu0"]), (1, &["gpu1"]), (2, &["gpu0"])]);
    let proposed = BTreeMap::from([
        (key(0), devices(&["gpu2"])),
        (key(1), devices(&["gpu3"])),
        (key(2), devices(&["gpu0"])),
    ]);

    assert_eq!(
        evaluate_proposal(&inputs, &current, &proposed).expect_err("the moved sum overflows"),
        ExpertPlacementRejection::InvalidInput("placement moved byte cost overflow")
    );
}
