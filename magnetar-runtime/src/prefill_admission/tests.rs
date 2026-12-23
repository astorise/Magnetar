use super::*;

fn dev(name: &str) -> DeviceId {
    DeviceId::new(name)
}

fn demand(name: &str, bytes: u64) -> PrefillDeviceDemand {
    PrefillDeviceDemand {
        device: dev(name),
        lower_bound_bytes: bytes,
    }
}

#[test]
fn disabled_admission_queries_nothing_and_refuses_nothing() {
    let asked = std::cell::Cell::new(false);
    let result = admit_prefill(
        false,
        |_| {
            asked.set(true);
            Some(0)
        },
        &[demand("gpu0", 1 << 40)],
    );
    assert!(result.is_ok());
    assert!(!asked.get(), "a disabled check must not query the Device");
}

#[test]
fn unknown_free_memory_is_never_a_refusal() {
    let result = admit_prefill(true, |_| None, &[demand("gpu0", u64::MAX)]);
    assert!(result.is_ok());
}

#[test]
fn a_bound_within_the_budget_is_admitted() {
    // free 1000, budget 900: a bound of 900 is exactly on the line.
    let result = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 900)]);
    assert!(result.is_ok());
}

#[test]
fn a_bound_above_the_budget_is_refused_with_the_shortfall_named() {
    let refusal = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 901)]).unwrap_err();
    assert_eq!(refusal.device, dev("gpu0"));
    assert_eq!(refusal.budget_bytes(), 900);
    assert_eq!(refusal.shortfall_bytes(), 1);
    let text = refusal.to_string();
    assert!(text.contains("before its first layer"), "{text}");
    assert!(text.contains("shortfall 1 bytes"), "{text}");
}

#[test]
fn a_bound_that_exceeds_free_memory_is_refused_even_when_free_is_tiny() {
    // The lower bound alone is above what the Device has: the strictest
    // case of the rule, reached without any estimate of attention.
    let refusal = admit_prefill(true, |_| Some(176 << 20), &[demand("gpu1", 1 << 30)]);
    assert!(refusal.is_err());
}

#[test]
fn only_the_device_that_cannot_hold_its_demand_is_named() {
    let answers = |device: &DeviceId| match device.as_str() {
        "gpu0" => Some(10_000),
        "gpu1" => Some(100),
        _ => None,
    };
    let refusal = admit_prefill(
        true,
        answers,
        &[
            demand("gpu0", 1_000),
            demand("gpu1", 1_000),
            demand("gpu2", u64::MAX),
        ],
    )
    .unwrap_err();
    assert_eq!(refusal.device, dev("gpu1"));
}

#[test]
fn residual_stream_bound_scales_with_rows_and_saturates() {
    assert_eq!(residual_stream_lower_bound(16_384, 2048), 16_384 * 2048 * 4);
    assert_eq!(residual_stream_lower_bound(u64::MAX, 2), u64::MAX);
}

#[test]
fn budget_comparison_is_exact_for_large_values() {
    let free = u64::MAX;
    let budget = budget_of(free);
    assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget)]).is_ok());
    assert!(admit_prefill(true, |_| Some(free), &[demand("gpu0", budget + 1)]).is_err());
}

mod activation_peaks {
    use super::*;
    use crate::binding::{DeviceBinding, ProviderBinding};
    use crate::capability::CapabilityVersion;
    use crate::compute_types::ShapeDescriptor;
    use crate::execution_graph::{
        ExecutionGraphId, ExecutionGraphPhase, ExecutionNode, GraphKvCacheBehavior,
        GraphKvCacheMetadata,
    };
    use crate::kernel::{KernelId, KernelImplementationFamily, KernelOperatorVersionRange};
    use crate::kernel_execution_plan::{
        ExecutionGraphSemanticFingerprint, PlanNodeBinding, PreparedExecutionPhase,
        PreparedExecutionPlanGeneration, PreparedExecutionPlanId, PreparedExecutionPlanScope,
    };
    use crate::layer_placement::LayerSegment;
    use crate::operator::{OperatorFamily, OperatorId};

    fn descriptor(dtype: ComputeDType, dims: &[u64]) -> TensorDescriptor {
        TensorDescriptor::materialized(
            ShapeDescriptor::new(dims.to_vec()),
            DTypeDescriptor::portable(dtype),
        )
    }

    fn f32_edge(id: &str, dims: &[u64]) -> (String, TensorDescriptor) {
        (id.into(), descriptor(ComputeDType::Float32, dims))
    }

    /// A graph of `(node, operator, inputs, outputs)` over `edges`. Producers
    /// and readers are filled in from the nodes, like the Component builders do.
    fn graph(
        nodes: &[(&str, &str, &[&str], &[&str])],
        edges: &[(String, TensorDescriptor)],
    ) -> ExecutionGraph {
        let mut graph = ExecutionGraph::new(
            ExecutionGraphId::new("peak-test"),
            ExecutionGraphPhase::Prefill,
        );
        for (id, descriptor) in edges {
            graph = graph.with_edge(TensorEdge::new(
                TensorEdgeId::new(id.as_str()),
                descriptor.clone(),
            ));
        }
        for (id, operator, inputs, outputs) in nodes {
            let node_id = ExecutionNodeId::new(*id);
            let mut node = ExecutionNode::new(
                node_id.clone(),
                OperatorId::magnetar(*operator, 1, OperatorFamily::LinearAlgebra),
            );
            for input in *inputs {
                node = node.with_input(TensorEdgeId::new(*input));
                if let Some(edge) = graph.edges.get_mut(&TensorEdgeId::new(*input)) {
                    edge.consumers.insert(node_id.clone());
                }
            }
            for output in *outputs {
                node = node.with_output(TensorEdgeId::new(*output));
                if let Some(edge) = graph.edges.get_mut(&TensorEdgeId::new(*output)) {
                    edge.producer = Some(node_id.clone());
                }
            }
            graph = graph.with_node(node);
        }
        graph
    }

    /// A plan with one binding per `(nodes, device)`.
    fn plan(bindings: &[(&[&str], &str)]) -> PreparedExecutionPlan {
        let mut plan = PreparedExecutionPlan::new(
            PreparedExecutionPlanId::new("peak-plan").unwrap(),
            PreparedExecutionPlanGeneration::new(1),
            ExecutionGraphSemanticFingerprint::new("sha256:peak").unwrap(),
            PreparedExecutionPlanScope::for_phase(PreparedExecutionPhase::Prefill),
        )
        .unwrap();
        for (nodes, device) in bindings {
            let provider = ProviderBinding::new("magnetar:provider/test");
            let kernel = KernelId::new(
                provider.clone(),
                "k",
                CapabilityVersion::new(1, 0, 0),
                OperatorId::magnetar("k", 1, OperatorFamily::LinearAlgebra),
                KernelOperatorVersionRange::exact(1),
                KernelImplementationFamily::CpuScalar,
            );
            let binding = PlanNodeBinding::new(
                nodes.iter().map(|node| ExecutionNodeId::new(*node)),
                kernel,
                provider,
            )
            .unwrap()
            .with_device(DeviceBinding::new(dev(device)));
            plan.add_node_binding(binding).unwrap();
        }
        plan
    }

    /// One binding per node, all on `device`.
    fn plan_on(graph: &ExecutionGraph, device: &str) -> PreparedExecutionPlan {
        let nodes: Vec<String> = graph.nodes.keys().map(|id| id.to_string()).collect();
        let bindings: Vec<(Vec<&str>, &str)> = nodes
            .iter()
            .map(|node| (vec![node.as_str()], device))
            .collect();
        let bindings: Vec<(&[&str], &str)> = bindings
            .iter()
            .map(|(nodes, device)| (nodes.as_slice(), *device))
            .collect();
        plan(&bindings)
    }

    /// A decoder-shaped chain over 4 rows of width 8 (2 bytes per element
    /// resident: h0 64 B, h1 256 B, h2 64 B, h3 64 B, h4 64 B):
    ///
    /// ```text
    /// n1 embedding  (ids, table)      -> h0
    /// n2 matmul     (h0, w_up)        -> h1
    /// n3 matmul     (h1, h0, w_down)  -> h2
    /// n4 add        (h0, h2)          -> h3
    /// n5 norm       (h3)              -> h4
    /// n6 matmul     (h4, w_head)      -> logits   (the LM head)
    /// ```
    fn chain(logits_width: u64) -> ExecutionGraph {
        graph(
            &[
                (
                    "n1",
                    "embedding",
                    &["input.token_ids", "weight.table"],
                    &["h0"],
                ),
                ("n2", "matmul", &["h0", "weight.up"], &["h1"]),
                ("n3", "matmul", &["h1", "h0", "weight.down"], &["h2"]),
                ("n4", "add", &["h0", "h2"], &["h3"]),
                ("n5", "norm", &["h3"], &["h4"]),
                ("n6", "matmul", &["h4", "weight.head"], &["logits"]),
            ],
            &[
                f32_edge("input.token_ids", &[4]),
                f32_edge("weight.table", &[50, 8]),
                f32_edge("weight.up", &[8, 32]),
                f32_edge("weight.down", &[32, 8]),
                f32_edge("weight.head", &[8, logits_width]),
                f32_edge("h0", &[4, 8]),
                f32_edge("h1", &[4, 32]),
                f32_edge("h2", &[4, 8]),
                f32_edge("h3", &[4, 8]),
                f32_edge("h4", &[4, 8]),
                f32_edge("logits", &[4, logits_width]),
            ],
        )
    }

    fn peak_of(
        graph: &ExecutionGraph,
        plan: &PreparedExecutionPlan,
        device: &str,
    ) -> (u64, String) {
        let peaks = activation_peaks(graph, plan, None);
        let peak = peaks.get(&dev(device)).expect("the device has a peak");
        (peak.bytes, peak.node.to_string())
    }

    #[test]
    fn the_peak_is_the_busiest_nodes_distinct_inputs_and_outputs() {
        let graph = chain(50);
        let plan = plan_on(&graph, "gpu0");
        // n3 holds h1 (256) + h0 (64) + h2 (64); weights and ids are not
        // activations, and n2 holds only h0 + h1 (320).
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (384, "n3".into()));
    }

    #[test]
    fn an_edge_a_node_lists_twice_counts_once() {
        let mut graph = chain(50);
        graph
            .edges
            .get_mut(&TensorEdgeId::new("h3"))
            .unwrap()
            .descriptor = descriptor(ComputeDType::Float32, &[4, 400]);
        graph
            .nodes
            .get_mut(&ExecutionNodeId::new("n4"))
            .unwrap()
            .inputs = vec![
            TensorEdgeId::new("h0"),
            TensorEdgeId::new("h0"),
            TensorEdgeId::new("h2"),
        ];
        let plan = plan_on(&graph, "gpu0");
        // n4 holds h0 (64) once, h2 (64) and h3 (3200).
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (3328, "n4".into()));
    }

    #[test]
    fn the_lm_head_and_final_outputs_are_not_counted_for_every_row() {
        // The head's logits hold 100,000 columns for each of the 4 rows in
        // the graph, but only the last row is computed.
        let graph = chain(100_000);
        let plan = plan_on(&graph, "gpu0");
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (384, "n3".into()));
    }

    #[test]
    fn a_final_output_without_a_recognized_head_is_left_out_but_its_inputs_stay() {
        // The last node is no matmul, so no head is recognized: its output
        // has no reader and is a final output, but its input h4 is resident.
        let mut graph = chain(100_000);
        graph
            .nodes
            .get_mut(&ExecutionNodeId::new("n6"))
            .unwrap()
            .operator = OperatorId::magnetar("softcap", 1, OperatorFamily::LinearAlgebra);
        graph
            .edges
            .get_mut(&TensorEdgeId::new("h4"))
            .unwrap()
            .descriptor = descriptor(ComputeDType::Float32, &[4, 800]);
        let plan = plan_on(&graph, "gpu0");
        // n6 holds h4 (6400) and not the 800,000-byte logits.
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (6464, "n5".into()));
    }

    #[test]
    fn views_aliases_kv_and_recurrent_edges_are_never_counted() {
        let baseline = chain(50);
        let plan = plan_on(&baseline, "gpu0");
        let mut aliased = chain(50);
        // h1 is written in place over h0: one buffer, counted as h0 only.
        aliased
            .edges
            .get_mut(&TensorEdgeId::new("h1"))
            .unwrap()
            .aliasing = TensorAliasing::MustAlias(TensorEdgeId::new("h0"));
        assert_eq!(peak_of(&aliased, &plan, "gpu0").0, 192);
        let mut viewed = chain(50);
        viewed
            .edges
            .get_mut(&TensorEdgeId::new("h1"))
            .unwrap()
            .descriptor = descriptor(ComputeDType::Float32, &[4, 32]).with_view(
            crate::compute_types::ViewDescriptor::from_resource(
                crate::compute_types::TensorResourceId::new("edge.h0"),
                0,
                vec![32, 1],
            ),
        );
        assert_eq!(peak_of(&viewed, &plan, "gpu0").0, 192);
        let mut kv = chain(50);
        kv.edges.get_mut(&TensorEdgeId::new("h1")).unwrap().kv_cache = Some(GraphKvCacheMetadata {
            cache_id: "kv.0.k".into(),
            behavior: GraphKvCacheBehavior::Append,
            paged: false,
            compatibility_key: "k".into(),
        });
        assert_eq!(peak_of(&kv, &plan, "gpu0").0, 192);
    }

    #[test]
    fn an_edge_inside_a_multi_node_binding_is_left_out() {
        // A fusion may fold n2 and n3 into one Kernel: h1 is then never
        // materialized, but h0 and h2 still are.
        let graph = chain(50);
        let plan = plan(&[
            (&["n1"], "gpu0"),
            (&["n2", "n3"], "gpu0"),
            (&["n4"], "gpu0"),
            (&["n5"], "gpu0"),
            (&["n6"], "gpu0"),
        ]);
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (192, "n4".into()));
    }

    #[test]
    fn the_bound_follows_the_graph_after_fusion() {
        // silu(a x gate) * (a x up): the gated-matmul fusion folds three nodes
        // and the gate, up and silu edges are never materialized.
        let unfused = graph(
            &[
                ("m1", "matmul", &["a", "weight.gate"], &["g"]),
                ("m2", "matmul", &["a", "weight.up"], &["u"]),
                ("silu", "silu", &["g"], &["s"]),
                ("mul", "mul", &["s", "u"], &["o"]),
                ("use", "consumer", &["o"], &["end"]),
                ("src", "producer", &[], &["a"]),
            ],
            &[
                f32_edge("a", &[4, 8]),
                f32_edge("weight.gate", &[8, 64]),
                f32_edge("weight.up", &[8, 64]),
                f32_edge("g", &[4, 64]),
                f32_edge("u", &[4, 64]),
                f32_edge("s", &[4, 64]),
                f32_edge("o", &[4, 64]),
                f32_edge("end", &[1]),
            ],
        );
        let (silu_mul, first) = crate::graph_fusion::fuse_silu_mul(&unfused);
        let (fused, second) = crate::graph_fusion::fuse_gated_matmul(&silu_mul);
        assert_eq!((first, second), (1, 2), "both passes fold");
        // Unfused, `mul` holds s + u + o (3 x 512 bytes). Fused, the one node
        // holds a (64) and o (512): the folded edges are in no node.
        let before = peak_of(&unfused, &plan_on(&unfused, "gpu0"), "gpu0");
        let after = peak_of(&fused, &plan_on(&fused, "gpu0"), "gpu0");
        assert_eq!(before, (3 * 512, "mul".into()));
        assert_eq!(after, (64 + 512, "m1".into()));
    }

    #[test]
    fn each_node_counts_on_its_own_device_and_a_crossing_edge_only_where_it_is_produced() {
        // n1 on gpu0; n2 and n3 on gpu1; n4 on gpu0 again.
        let graph = chain(50);
        let plan = plan(&[
            (&["n1"], "gpu0"),
            (&["n2", "n3"], "gpu1"),
            (&["n4"], "gpu0"),
            (&["n5"], "gpu0"),
            (&["n6"], "gpu0"),
        ]);
        // gpu1: n2 holds h1 only (h0 comes from gpu0: not known to be copied),
        // n3 holds h1 and h2 (h0 crosses too); h1 is inside the two-node
        // binding, so it may not be materialized at all.
        let gpu1 = peak_of(&graph, &plan, "gpu1");
        assert_eq!(gpu1, (64, "n3".into()));
        // gpu0: n1 holds h0; n4 holds h0 and h3 (h2 was made on gpu1).
        let gpu0 = peak_of(&graph, &plan, "gpu0");
        assert_eq!(gpu0, (128, "n4".into()));
    }

    #[test]
    fn a_node_the_plan_does_not_bind_to_a_device_counts_nowhere() {
        let graph = chain(50);
        let plan = plan(&[(&["n1"], "gpu0")]);
        let peaks = activation_peaks(&graph, &plan, None);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[&dev("gpu0")].bytes, 64, "only n1's own output");
    }

    #[test]
    fn with_a_layer_placement_a_node_counts_on_the_device_of_its_weights() {
        // Two layers. A Provider with two Devices advertises its Kernels on
        // the first one, so the plan names it for every node.
        let graph = graph(
            &[
                ("up0", "matmul", &["h0", "weight.layers.0.up"], &["u0"]),
                ("mul0", "mul", &["u0", "s0"], &["m0"]),
                ("act0", "silu", &["u0"], &["s0"]),
                ("down0", "matmul", &["m0", "weight.layers.0.down"], &["h1"]),
                ("up1", "matmul", &["h1", "weight.layers.1.up"], &["u1"]),
                ("down1", "matmul", &["u1", "weight.layers.1.down"], &["h2"]),
                (
                    "both",
                    "matmul",
                    &["u0", "u1", "weight.layers.0.x", "weight.layers.1.x"],
                    &["b"],
                ),
                ("end", "norm", &["h2", "b", "weight.norm"], &["out"]),
            ],
            &[
                f32_edge("h0", &[4, 8]),
                f32_edge("h1", &[4, 8]),
                f32_edge("h2", &[4, 8]),
                f32_edge("u0", &[4, 32]),
                f32_edge("s0", &[4, 32]),
                f32_edge("m0", &[4, 32]),
                f32_edge("u1", &[4, 64]),
                f32_edge("b", &[4, 8]),
                f32_edge("out", &[4, 8]),
            ],
        );
        let plan = plan_on(&graph, "gpu0");
        let on_one = activation_peaks(&graph, &plan, None);
        assert_eq!(on_one.len(), 1);
        assert_eq!(on_one[&dev("gpu0")].node.as_str(), "both");

        let segment = |device: &str, first_layer, end_layer| LayerSegment {
            device: dev(device),
            first_layer,
            end_layer,
        };
        let placement =
            LayerPlacement::new(vec![segment("gpu0", 0, 1), segment("gpu1", 1, 2)], 2).unwrap();
        let peaks = activation_peaks(&graph, &plan, Some(&placement));
        // gpu0: `mul0` holds the most (3 x 256 bytes) but reads no weight, so
        // where it runs is not known; `up0` holds u0, and h1 from `down0`,
        // whose own input m0 is of a node that counts nowhere, is smaller.
        assert_eq!(peaks[&dev("gpu0")].bytes, 256);
        assert_eq!(peaks[&dev("gpu0")].node.as_str(), "up0");
        // gpu1: `down1` holds u1 and h2; `up1` holds u1, its input h1 being
        // made on gpu0; `both` has weights on two Devices.
        assert_eq!(peaks[&dev("gpu1")].bytes, 512 + 64);
        assert_eq!(peaks[&dev("gpu1")].node.as_str(), "down1");
        assert_eq!(peaks.len(), 2);
    }

    #[test]
    fn a_resident_element_is_counted_as_narrow_as_a_provider_may_keep_it() {
        // Floating point: bf16 at most, whatever the descriptor says.
        for dtype in [ComputeDType::Float32, ComputeDType::Float64] {
            assert_eq!(resident_floor_bytes(&descriptor(dtype, &[4, 8])), 64);
        }
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::BrainFloat16, &[4, 8])),
            64
        );
        // Integers (token ids, positions) at their own width.
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::UInt32, &[8])),
            32
        );
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::SInt64, &[8])),
            64
        );
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::UInt16, &[8])),
            16
        );
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::UInt8, &[8])),
            8
        );
        // A narrower declared storage wins.
        let stored = descriptor(ComputeDType::UInt32, &[8])
            .with_storage_dtype(DTypeDescriptor::portable(ComputeDType::UInt8));
        assert_eq!(resident_floor_bytes(&stored), 8);
        // A packed layout counts its bits.
        let mut packed = descriptor(ComputeDType::Float32, &[8]);
        packed.layout = LayoutDescriptor::PackedQuantized {
            method: "q4".into(),
            bits_per_value: 4,
            group_size: None,
            scale_dtype: None,
            zero_point_dtype: None,
            packing_order: None,
            dequantization_requirements: None,
        };
        assert_eq!(resident_floor_bytes(&packed), 4);
        // An overflowing shape counts nothing instead of wrapping.
        assert_eq!(
            resident_floor_bytes(&descriptor(ComputeDType::Float32, &[u64::MAX, 2])),
            0
        );
    }

    #[test]
    fn an_integer_activation_is_not_counted_at_four_bytes() {
        // A produced position edge of u16: its 8 rows are 16 bytes, not 32.
        let graph = graph(
            &[
                ("pos", "position-range", &[], &["ids"]),
                ("use", "consumer", &["ids"], &["out"]),
                ("sink", "consumer", &["out"], &["end"]),
            ],
            &[
                (String::from("ids"), descriptor(ComputeDType::UInt16, &[8])),
                f32_edge("out", &[1]),
                f32_edge("end", &[1]),
            ],
        );
        let plan = plan_on(&graph, "gpu0");
        assert_eq!(peak_of(&graph, &plan, "gpu0"), (16 + 2, "use".into()));
    }

    #[test]
    fn the_refusal_names_what_dominates_the_bound() {
        let mut refusal = admit_prefill(true, |_| Some(1000), &[demand("gpu0", 901)]).unwrap_err();
        assert_eq!(refusal.dominant, None);
        assert!(!refusal.to_string().contains("dominated"));
        refusal.dominant = Some(PrefillDominantPart::Node {
            node: ExecutionNodeId::new("layers.3.attn"),
            operator: "attention".into(),
        });
        let text = refusal.to_string();
        assert!(
            text.contains("dominated by node 'layers.3.attn' (attention)"),
            "{text}"
        );
        assert!(text.contains("shortfall 1 bytes"), "{text}");
        refusal.dominant = Some(PrefillDominantPart::ResidualStream);
        assert!(
            refusal
                .to_string()
                .contains("dominated by the residual stream")
        );
        refusal.dominant = Some(PrefillDominantPart::KvHistory { bytes: 800 });
        assert!(
            refusal
                .to_string()
                .contains("dominated by the KV history of 800 bytes")
        );
    }
}
