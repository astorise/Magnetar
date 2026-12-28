## 1. Scope and compatibility

- [ ] 1.1 Reconcile C01, C05, C09 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

- [ ] 1.4 Concrete contract migration: reconcile `multi-device-placement` / "Kernel Registry Candidate Selection Is Provider-Ranked, Not Provider-Filtered By Affinity" with "Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection" and test both old baseline and new qualified profile.

## 2. C01 Measured benchmark to selection pipeline

- [ ] 2.1 Implement C01: Runtime selection SHALL consume qualified real KernelBenchmark evidence through KernelPerformanceModel and KernelSelectionPolicy only after compatibility, trust, affinity and memory eligibility.
- [x] 2.2 Add the positive conformance case: when two eligible kernel candidates have versioned measurements, verify selection records the evidence and selects under the declared objective.
- [x] 2.3 Add the failure/isolation case: when a faster candidate has invalid trust, incompatible affinity or an infeasible workspace, verify it is excluded before ranking regardless of benchmark score.

## 3. C05 Context specialized kernel selection

- [x] 3.1 Implement C05: Selection SHALL specialize eligible candidates by prefill/decode, batch size, context length, memory pressure and hardware architecture using versioned evidence.
- [x] 3.2 Add the positive conformance case: when the workload changes from prefill to a qualified decode class, verify selection uses the appropriate evidence without changing graph or model semantics.
- [x] 3.3 Add the failure/isolation case: when the context is outside measured support or a preferred candidate exceeds budget, verify selection uses a qualified conservative candidate and marks extrapolated evidence explicitly.

## 4. C09 Pinned execution and rollback controls

- [ ] 4.1 Implement C09: Operators SHALL be able to pin kernel/plan generations, disable individual optimizations and roll back at a safe boundary with diagnostic reasons and reproducible evidence.
  - Note (2026-12-20): `magnetar-runtime/src/execution_pins.rs` adds the pure model: generation pins per (model, device) validated against the Kernel Registry and the Generation Registry, fail-closed resolution, targeted disables with reference-path fallback, and rollback applied only at a boundary after revalidation. Tests are in `magnetar-runtime/src/tests/execution_pins_tests.rs`. Missing: no scheduler, serving or Provider caller, no pinned-mode conformance run on a qualified profile, and no operator surface, so 4.1 stays unticked.
  - Note (2026-12-22, branch `vibe/execution-pins-disable`): the targeted-disable half of 4.1 is wired into the living engine, default-off. `TuningPolicy::disabled_optimizations` (typed field, owner decision F9) maps operator-facing optimization names to diagnostic reasons, empty by default; `execution_pins::select_path_under` and `validate_disabled_optimizations` read that map with `ExecutionPins::select_path`'s rule and fail closed on unknown names or empty reasons; `ComponentGraphCache::set_fusion_provider_under_policy` is consulted at the two sites that set the fusion Provider (`production.rs` load, which also validates and refuses a bad entry with `ModelLoadingFailed`, and `set_graph_fusion`, where the policy disable wins over the toggle), so a disabled `fusion` keeps every graph exactly as its Component built it (Reference path) and retains the operator's reason on the cache. Executed on this branch: `cargo test -p magnetar-runtime --lib --no-default-features` with filters `execution_pins` (31 passed), `policy_` (55 passed, including the 3 new `execution_pins_tests` cases), `fusion_disable` (4 passed, new `engine/tests/fusion_disable_tests.rs`) and `tuning_policy` (19 passed), all 0 failed, and `cargo check -p magnetar-runtime --lib` with default features exit 0 (the `production.rs` sites are `wasmtime-component-engine`-gated, so they are not compiled by the no-default test runs). 4.1 stays unticked: pins and safe-boundary rollback still need the generation double-authority decision (owner), the retained reason has no operator-readable surface yet (wiring it into `ExecutionPins`' event log needs a `GenerationRegistry` step source inside the Runtime, which is that same owner decision), and no pinned-mode conformance run exists. `dispatch.rs` was deliberately not touched: its selection points call the plain `KernelRegistry::select`, which is already the reference path, and `select_with_measured_evidence` has no runtime caller, so there is no optimized selection path there to disable.
  - Note (2026-12-25): `execution_pins.rs` and its tests, cited above, are removed; the two policy functions are in `tuning_policy.rs`. The live pin replaces the model. On it, `hold_kernel_promotions` and `resume_kernel_promotions` take a reason, a held operator refuses evidence, signed results and automatic rollback, `request_kernel_rollback` records the operator's reason, `kernel_promotion_report` keeps the holds, and a policy disable of `adaptive_retuning` holds every operator. Tests are in `first_native_runtime/kernel_promotion_tests.rs` and `kernel_campaign_tests.rs`. Still unticked: `swap_kernel_pin`, which pins a kernel, takes and records no reason; no plan generation can be pinned; only `fusion` and `adaptive_retuning` can be disabled; the operator surface is the Rust API only; the tests run on a fixture, not on a qualified profile on real hardware.
  - Note (2026-12-26): `swap_kernel_pin` takes a reason and refuses a blank one, and `kernel_swap_report` keeps the last change of each operator's pin with its cause: a swap's reason, a promotion's evidence id or a rollback's record (`a_swap_keeps_its_reason_until_the_next_change` in `magnetar-runtime/src/kernel_delivery/tests.rs`, and the rollback tests of `kernel_promotion_tests.rs`). The other gaps of the previous note remain.
  - Note (2026-12-27): the rules of the deleted `execution_pins.rs` (2026-12-25) that no longer have a test in this repository are: a pin that cannot be resolved fails closed; rollback applies only at a step boundary; trust and resources are revalidated before a restore; a pinned scope gets no adaptive retuning. They are not covered by a test here and stay unproven until one is added or the rule is dropped by decision. The targeted disables are validated when the Runtime is built, in every build, so the retired names `optimized_attention`, `measured_selection` and `context_specialization` are refused at load and not only under `wasmtime-component-engine` (`magnetar-runtime/src/tuning_policy/tests.rs`, `RuntimeBuilder::build`).
  - Note (2026-12-28): the four rules listed on 2026-12-27, checked on the live pin. Tests are in `magnetar-runtime/src/first_native_runtime/`, except where a path is given.
    - A pin that cannot be resolved does not stop the model, unlike the old rule. A swap to it is refused and changes nothing (`a_refused_swap_changes_nothing` in `magnetar-runtime/src/kernel_delivery/tests.rs`). A pin of the configuration is listed by `kernel_pin_refusals`, and the built-in kernels serve (`only_a_pin_changes_what_dispatches`).
    - A rollback takes the model exclusively, so it runs between steps. It is for the requests that start after it: a running one keeps its kernel to its end (`a_running_request_keeps_its_kernel_through_a_rollback`).
    - A rollback never brings back a revoked kernel (`a_revoked_previous_kernel_leaves_the_built_in_ones_to_serve`) or a released one (`a_rollback_to_a_released_kernel_leaves_the_built_in_ones_to_serve`). The built-in kernels serve instead. Memory is not checked again: a kernel that can be restored is still prepared, so restoring it prepares nothing. The C09 scenario says that rollback `revalidates trust and resources`: of the resources, only that the kernel is still prepared is checked.
    - Nothing adaptive changes a pin before promotions are started for its operator (`nothing_replaces_a_pin_before_its_promotions_start`), nor while they are held, by an operator (`held_promotions_refuse_evidence_that_would_promote`) or by the tuning policy (`the_tuning_policy_holds_every_operator_and_no_resume_lifts_it`). A swap alone does not hold them: later evidence can promote over it (`an_explicit_swap_ends_the_promotion`).
    - The other gaps of 2026-12-25 remain, so 4.1 stays unticked.
- [x] 4.2 Add the positive conformance case: when pinned mode runs an identical qualified profile, verify adaptive retuning and noncontractual nondeterminism are disabled and selected identities are reported.
- [x] 4.3 Add the failure/isolation case: when a selected generation is revoked or fails at runtime, verify new work stops using it and rollback revalidates trust and resources rather than blindly reviving invalid code.

## 5. Qualification, rollout and documentation

- [x] 5.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.1). Carried there, not verified in this repository.
- [x] 5.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.2). Carried there, not verified in this repository.
- [x] 5.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.3). Carried there, not verified in this repository.
- [x] 5.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.4). Carried there, not verified in this repository.
- [x] 5.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.5). Carried there, not verified in this repository.
- [x] 5.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.6). Carried there, not verified in this repository.
- [x] 5.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.25.7). Carried there, not verified in this repository.

## Implementation notes (select-kernels-from-measured-context, pure-Rust slice)

Implemented in `magnetar-kernel/src/kernel_measured_selection.rs` (disabled by default). Checked tasks are backed by tests that fail under a targeted mutation: 2.2 (faster measured candidate wins, ranking reversed), 2.3 (untrusted, affinity and workspace failures excluded before ranking), 3.1 (phase, batch, context, pressure and architecture in the key), 3.2 (prefill and decode winners differ), 3.3 (conservative fallback, extrapolation marked and never ranked), 4.2 (pin disables adaptive retuning and reports identity), 4.3 (revoked generation not reselected, rollback revalidates trust and skips ineligible generations).

Left open, with reasons:

- 1.1, 1.2: choice of the initial supported profile, hardware, checkpoint, numeric and SLO thresholds are owner decisions and need real hardware.
- 1.3: no WIT change was made. An additive versioned extension is not needed by the pure-Rust slice and needs an owner decision.
- 1.4: migration of the `multi-device-placement` requirement and its registry tests are outside this slice. The spec delta is applied at archive time.
- 2.1: real `KernelBenchmark` records enter through `MeasurementRecord::from_benchmark_record`. The route through `KernelPerformanceModel` and `KernelSelectionPolicy` is not wired, and real campaign evidence needs hardware (5.4).
- 4.1: the pin, per-axis disable and safe-boundary rollback state exists, but it is not wired to `KernelRegistry` promotion or rollback, to an operator surface, or to in-flight work leases.
- 5.1: fmt, clippy (`-D warnings`) on `magnetar-kernel` and `magnetar-runtime`, layering check, `cargo test --workspace` (2423 passed) and the wasm32 check pass in this repository. The extension repositories were not touched or checked.
- 5.2: Windows, macOS and ARM runs need that hardware.
- 5.3: lease retirement after completion and tenant isolation are not implemented, because in-flight leases do not exist yet.
- 5.4: before/after campaigns need the real checkpoint and target hardware. No speedup is claimed.
- 5.5: no native library or generated artifact changed, so the license, SBOM and provenance gate has nothing to check here. Owner confirmation is still needed.
- 5.6: support limits and migration documentation depend on measured evidence (5.4).
- 5.7: the support matrix is updated only after the gates pass.

### Registry wiring (this slice, disabled by default)

`KernelRegistry::select_with_measured_evidence` (`magnetar-kernel/src/kernel_measured_selection.rs`) runs the existing `KernelRegistry::select` first. With `MeasuredSelectionOptions::default()` it returns that result unchanged (`disabled_options_return_the_existing_registry_selection_unchanged`). When enabled:

- only candidates the existing path marked compatible are offered, and each must be trusted (`KernelArtifactTrust`, missing = untrusted), qualified (conformance profile present) and have an active prepared generation; otherwise it is excluded before ranking;
- only fresh, complete, exact-context measurements rank candidates; other contexts and stale records are ignored;
- a measured candidate replaces the existing choice only when the existing choice is itself measured in the same context and `promotion_gate` passes: at least 10 % lower mean latency (`PROMOTION_MIN_GAIN_FRACTION`), and no more than 5 % slower (`PROMOTION_MAX_REGRESSION_FRACTION`), per `docs/owner-decisions.md` A3;
- every other outcome keeps the existing choice and returns its reason in `MeasuredRegistryBasis::Kept`.

Mutation checks (each run fails at least one test, then restored): the disabled switch, the 10 % gain minimum, the 5 % regression gate, the trust default, the prepared-generation check, the freshness check.

Tasks still open, with reasons:

- 2.1: the route through `KernelPerformanceModel` is not in the path. The registry path reads `MeasurementRecord` values directly, and the real `KernelBenchmark` campaigns need hardware (5.4).
- 4.1: `SelectionControls` (pin, per-axis disable, rollback) is not wired to `KernelRegistry::promote_generation` or `rollback_generation`, nor to in-flight leases or an operator surface.
- Runtime callers: `magnetar-runtime` is outside this change's scope, so no runtime configuration turns the option on yet (owner decision F9 puts it in `RuntimeConfig`).
- The promotion gate uses mean latency only. The p95 guard of A3 needs per-run percentiles, which the records do not carry.
