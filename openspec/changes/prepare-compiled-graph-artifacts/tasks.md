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
- [ ] 4.2 `docs/architecture/accelerator-support-matrix.md`, with every cell at its evidenced status. Updated only with recorded runs.
  - Open: the matrix may only record evidenced runs, and none exists for these Providers yet.
- [x] 4.3 `docs/architecture/compiled-graph-artifacts.md`: envelopes, kinds, compiled graphs, substitution.
- [ ] 4.4 RFC questions 7 and 8: answer 7 recorded (design D6), 8 referred to G04.
  - Open: outside this pass. The RFC table in `docs/rfcs/README.md` already records answers 7 and 8, referring to design D6 and G04.
