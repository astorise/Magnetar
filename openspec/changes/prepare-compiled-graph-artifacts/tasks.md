Status: **Proposed (RFC lot 4).** Tasks 1.1, 1.2, 2.1 to 2.3 and 4.3 are implemented and tested (`magnetar-kernel`: `accelerator_package`, `compiled_graph`; `docs/architecture/compiled-graph-artifacts.md`), off every execution path. The rest is open, each with its reason below. Requires lots 0 to 2. Each Provider row is gated on its own change.

## 1. Envelope

- [x] 1.1 `magnetar-kernel`: `magnetar:accelerator-package@1` parsing with manifest v1's limits; canonical digest; variant kinds; bundle and blob references.
- [x] 1.2 Resolution of operator and fused variants through lots 0 to 2; an envelope grants nothing (tests: a signed envelope with an unsigned bundle, a duplicate key, an unknown kind).

## 2. Compiled graphs

- [x] 2.1 `CompiledGraphBinding` and `SegmentSignature` types and validation (design D2).
- [x] 2.2 Exact segment matching on prepared execution graphs; instance matching by Model Artifact; toolchain and accelerator checks against Provider reports.
- [x] 2.3 Memory Manager admission of declared memory, and reconciliation after preparation.
- [ ] 2.4 Plans with a matched segment dispatched to the prepared graph; swap through new instances and plan revisions with lot 2 leases.
  - Open: the plan dispatch and the swap need the Runtime plan code and lot 2 generation leases, which sit in files outside this pass. Nothing dispatches to a compiled graph yet.
- [ ] 2.5 Tests with a fixture Provider that "prepares" a compiled graph as a known composition of Reference CPU kernels:
  - a match; a weight-digest mismatch; a driver mismatch;
  - an under-declared memory report;
  - a swap with requests in flight;
  - a compiled graph offered as an operator kernel.
  - Open: the swap case with requests in flight depends on 2.4. Match, weight digest, driver, under-declared memory and the operator refusal are covered by `magnetar-kernel/src/compiled_graph/tests.rs` and `accelerator_package/tests.rs`.
  - Verified 2026-12-22 (Windows, worktree `vibe/compiled-graph-verify` @ origin/main 2cd127bc, scenario→test read in code and run): a match → `compiled_graph/tests.rs:146` `exact_segment_matches_the_region_in_graph_order` (fixture Provider "preparing" the composition: `:393` `fixture_provider_composition_is_a_match_not_an_operator`); a weight-digest mismatch → `:162` `weight_digest_mismatch_keeps_the_plan_on_operator_kernels`; a driver mismatch → `:178` `driver_mismatch_makes_the_variant_ineligible_on_that_device`; an under-declared memory report → `:204` `under_declared_memory_fails_preparation`; a compiled graph offered as an operator kernel → `accelerator_package/tests.rs:282` `compiled_graph_is_never_an_operator_candidate`. All five pass on Windows (`cargo test -p magnetar-kernel -- compiled_graph`: 23 passed, 0 failed). Still open: a swap with requests in flight has no test anywhere in `compiled_graph/` or `accelerator_package/` (it depends on 2.4 and the lot 2 leases), so 2.5 stays unchecked.

## 3. Providers (each in its gating change)

- [ ] 3.1 WGPU operator kernels from `wgsl`, after `integrate-wgpu-production-compute`. Pipeline compilation is recorded as cold-path compilation.
  - Open: needs the gating change `integrate-wgpu-production-compute` (a Provider compute path).
- [ ] 3.2 ROCm operator kernels from HSACO, after `qualify-rocm-compute-profiles`.
  - Open: needs the gating change `qualify-rocm-compute-profiles` and the ROCm Provider.
- [ ] 3.3 Metal operator kernels from `metallib`, after `evaluate-native-metal-prefill`.
  - Open: needs the gating change `evaluate-native-metal-prefill` and the Metal Provider.
- [ ] 3.4 Intel NPU and QNN compiled graphs, after G04 (`evaluate-hardware-gated-npu-compute`) and on real hardware.
  - Open: needs G04 (`evaluate-hardware-gated-npu-compute`) and real Intel NPU or QNN hardware.
- [ ] 3.5 Optionally, IREE as a producer of compiled graphs (C07, `evaluate-iree-provider-compilation`).
  - Open: needs IREE as a producer (`evaluate-iree-provider-compilation`).

## 4. Validation and documentation

- [ ] 4.1 `cargo fmt`, `clippy -D warnings`, tests of both workspaces; Linux, Windows and macOS for the envelope and matching code.
  - Open: Linux is covered by this pass (fmt, clippy, layering, wasm32, workspace tests). Windows and macOS need runners this pass does not have.
  - Windows evidence 2026-12-22 (local run, worktree `vibe/compiled-graph-verify` @ 2cd127bc, cargo/rustc 1.100.1, `CARGO_TARGET_DIR` local to the worktree): `cargo fmt --all -- --check` exit 0; `cargo fmt -p magnetar-kernel -- --check` exit 0; `cargo clippy -p magnetar-kernel --all-targets -- -D warnings` exit 0 (no warnings, 4m23s); `cargo test -p magnetar-kernel` exit 0 (372 passed, 0 failed, 65.79s; doc-tests 0). This covers the envelope and matching code of `magnetar-kernel` on Windows. Still open: macOS (no runner here), and the full "tests of both workspaces" (root workspace plus `submodule-workspace`) on Windows — only `magnetar-kernel` was built and tested in this run — so 4.1 stays unchecked.
- [ ] 4.2 `docs/architecture/accelerator-support-matrix.md`, with every cell at its evidenced status. Updated only with recorded runs.
  - Open: the matrix may only record evidenced runs, and none exists for these Providers yet.
- [x] 4.3 `docs/architecture/compiled-graph-artifacts.md`: envelopes, kinds, compiled graphs, substitution.
- [x] 4.4 RFC questions 7 and 8: answer 7 recorded (design D6), 8 referred to G04.
  - Verified 2026-12-22: design D6 of this change (`openspec/changes/prepare-compiled-graph-artifacts/design.md`, "D6. Answers to RFC questions") records the answer to Q7 (a separate envelope with an exact model and weight binding; manifest v1 unchanged) and defers Q8 to G04. The RFC table records both: `docs/rfcs/README.md:28` answer 7 ("lot 4 design, D1 and D6" — D1 is "Envelope, not a manifest v2", which answers the schema part of Q7) and `docs/rfcs/README.md:29` answer 8 (deferred to `evaluate-hardware-gated-npu-compute` (G04)).
