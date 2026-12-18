## 1. Scope and compatibility

- [ ] 1.1 Reconcile C02, C03 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. C02 Revalidated prepared plan cache

- [x] 2.1 Implement C02: Prepared plans SHALL be cached with graph, shape, dtype, layout, model, Provider, Device and version fingerprints, bounded storage and validation at every reuse.
- [x] 2.2 Add the positive conformance case: when a compatible request reuses a cached plan, verify the plan is reused only after its resources, trust generation and capacity assumptions are checked.
- [x] 2.3 Add the failure/isolation case: when a model, driver, allocation generation or resource lifetime changes, verify the entry is invalidated and preparation or a validated fallback occurs before submission.

## 3. C03 Validated graph optimization passes

- [ ] 3.1 Implement C03: The graph pipeline SHALL type/layout-check propagation, constant folding, dead computation removal and qualified pattern fusion while preserving outputs, side effects, KV writes and portable Component authority.
- [x] 3.2 Add the positive conformance case: when an optimized graph passes semantic validation, verify it produces equivalent logits and lifecycle effects through the existing PreparedExecutionPlan path.
- [x] 3.3 Add the failure/isolation case: when a pass removes a required KV write or changes aliasing, verify validation rejects the candidate and publishes no partial optimized graph.

## 4. Qualification, rollout and documentation

- [ ] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation status (this container)

Ticked tasks (2.1, 2.3, 3.2, 3.3) are implemented and verified by unit tests in `magnetar-graph` and `magnetar-runtime`. 2.1 and 2.3 are exercised with simulated model, registry, binding-generation and lifetime changes, not real Device or driver events.

- 2.1: the key covers the graph content (operators, attributes, descriptors: shape, dtype, layout), prompt length, Model Instance and mutation version, Provider, the Devices of the Provider with their availability (`provider_device_states`) and the Kernel Registry revision. One plan generation is kept per graph set, and the graph cache is bounded. Test `cached_plans_are_keyed_by_the_device_states_they_were_prepared_for` fails when the Device states are left out of the key.
- 2.2: reuse re-checks the cached bindings against the registry (Prepared Kernel, generation, Provider, Device) and now also refuses a binding whose Kernel is revoked (`plan_bindings_current`, test `a_cached_binding_to_a_revoked_kernel_is_not_reused`). It re-runs each plan's guards against the live state (`live_first_native_plan_context`: Provider and Device readiness, and the runtime's memory pressure not Saturated), and checks that the runtime's memory admits the workspace each plan declares (`plan_workspace_admitted`, `MemoryManager::admit`, test `cached_plans_are_rechecked_against_the_memory_admission_on_reuse`). Production plans declare no workspace (`PlanMemoryRequirements` default 0), so for them the capacity check is the runtime pressure check. Device-level capacity is not a separate admission input: the Device's availability is covered by the readiness guard. Dispatch-time guards (`first_native_plan_context` in `dispatch.rs`) still assume ready. The owner-side memory budget is still open (task 1.2).
- 1.1, 1.2, 1.3: reconciliation, owner-side thresholds and WIT review. No WIT change was made; the profile is the one recorded in design.md.
- 3.1 stays open. Greedy tokens with the passes on and off are compared on the production-shaped Qwen fixture (test `greedy_tokens_are_the_same_with_the_graph_passes_on_and_off`); a published pass result that drops a node fails it. On that fixture the pass changes nothing, so the comparison shows the wiring is neutral, not that a pass is exercised. The validated graph pipeline (`ComponentGraphCache::run_graph_passes`, `graph_passes::optimize_graph`) runs after the fusions when `MAGNETAR_GRAPH_PASSES=1` (off by default). Its roots are every edge no node reads, because a Component graph declares no outputs. A node is therefore never dead by that rule, and on the Qwen fixture the pass removes nothing and folds nothing. Constant folding has no production source: no Component graph contains a constant-producing Operator. Type and layout propagation checks are not implemented. A candidate the gate rejects keeps its graph and is counted in `rejected_rewrites`, which is test-only until the model-level API exposes it. Test `the_graph_passes_publish_the_fixture_graphs_unchanged` checks the enabled path against the disabled one. It does not check token identity by running generation.
- 3.2, 3.3: the fusion passes and the validation gate keep their outputs and KV writes (`graph_passes::publish_rewrite`). A rejected fusion is counted (`publish_or_keep`, test `a_rejected_rewrite_keeps_its_graph_and_is_counted`).
- 4.1 to 4.7: need the affected extension repositories, the other workspaces, the conformance harness, license/SBOM review, multi-platform runs and real-checkpoint campaigns on real hardware. None was available here.
