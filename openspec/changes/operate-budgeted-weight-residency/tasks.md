## 1. Scope and compatibility

- [x] 1.1 Reconcile D02, D03, D04, D05, D11 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - (a) Read proposal.md, design.md, specs/weight-residency-planning/spec.md and openspec/specs/{memory,model-loading,device-memory-pool,execution-stream}/spec.md; resource-affinity by heading only. Key: memory "Memory Admission"; model-loading "Model Residency Plan" and "Model Residency"; device-memory-pool "Pending Reclaim Is Not Free"; execution-stream "Source Remains Alive During Transfer".
  - (b) The base already contained the opt-in residency planner (`weight_residency.rs`), the synchronous simulated stream (`weight_streaming.rs`) and `Runtime::enable_weight_residency`. This increment adds the separate Provider-backed asynchronous path (`weight_streaming_async.rs`) and wires it through `Runtime::plan_provider_weight_stream` / `begin_provider_weight_stream`; it does not present the simulated path as Provider movement.
  - (c) Initial implementation profile, recorded in `docs/owner-decisions.md` K1 (taken by the tech lead under the owner's delegation, 2026-12-25, ratified by the owner on 2026-12-29): the experimental, opt-in Reference CPU f32 path. No owner authorization was recorded for this increment when it was taken; Reference CPU was selected under the delegation, between Reference CPU and a CUDA CI run. This supersedes the earlier 2026-12-21 limitation to the simulated `test-streaming` profile for implementation only; it does not waive any qualification gate. No CUDA, performance, real-checkpoint or production-support claim is made.
- [x] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Resolved by the decisions in `docs/owner-decisions.md` (A-series owner decisions; K1 was taken under the owner's delegation, then ratified on 2026-12-29), not by a measurement:
    - Upstream exit gates: `A07` (`qualify-real-checkpoint-performance`), `C02` (`cache-and-optimize-prepared-graphs`, archived with its qualification open), `D01` (`attribute-redacted-inference-costs`, archived) and `D06` (`operate-paged-kv-storage`, archived). They are exit-gate prerequisites. Open ones stay open in their own changes, and per A2 their absence leaves the dependent qualification gates open here rather than weakening them.
    - Hardware access (A1, A2, K1): the Reference CPU f32 baseline is the implementation profile selected for this increment (K1, ratified by the owner on 2026-12-29); one 12 GB-class CUDA GPU on the `arc-gpu-magnetar` CI runner remains the only qualification hardware. CUDA was not run here and stays `skipped`, as does every other backend.
    - Checkpoint authorization (A2): Qwen component, dense and Qwen1.5-MoE checkpoints whose licence allows publishing derived measurements. No other checkpoint is authorized.
    - Thresholds and budgets (A3 to A6): default rule is identical greedy tokens over 128 new tokens and at most 0.5 % pinned-perplexity delta; opt-in at most 2 %; promotion blocked above 5 % TPOT or TTFT regression at p50 and p95 and needs a 10 % gain; model plus KV plus workspace at most 90 % of free device memory; 5 hot runs; 1, 4, 16 and 32 sessions.
    - Not a result: these are limits to qualify against. The qualification gates (real-checkpoint campaigns) are carried by `astorise/Magnetar-server`, change `qualify-magnetar-runtime-through-service`, section 5.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.
  - No WIT change was made by this change. The diff from the initial base `cfae14db` contains no `.wit` file, and the new streaming path introduces no portable operator, state envelope or result schema. proposal.md and design.md say "No WIT change is assumed"; old/new linking therefore has no changed interface to exercise, without claiming that unrun cross-platform gates passed.
  - The only WIT-touching commit found is 73341c0b (model-component-graph.wit), which belongs to serve-expert-popularity-from-components, not to this change.
  - Any future extension is governed by docs/owner-decisions.md C1 (line 154): reuse current WIT first; an additive, versioned change with negotiation, an Unsupported path and a migration test, written before implementation.

## 2. D02 Explicit weight residency planning

- [x] 2.1 Implement D02: WeightResidencyPlan SHALL extend existing MemoryManager pools and ResourceAffinity with bounded resident, pinned, streamed, prefetch and evict decisions, generation identities and explicit movement.
- [x] 2.2 Add the positive conformance case: when a model plan assigns weights to SSD, RAM and VRAM tiers, verify each replica or transfer has an accounted lease and affinity-compatible consumer.
- [x] 2.3 Add the failure/isolation case: when an eviction targets an in-flight or pinned weight, verify the transition waits or is rejected without invalidating active execution.

## 3. D03 Measured cost aware residency

- [x] 3.1 Implement D03: Residency policy SHALL use size, observed frequency, predicted next use, I/O and conversion costs and memory pressure with bounded decisions and auditable evidence.
- [x] 3.2 Add the positive conformance case: when competing residency choices fit the admitted budget, verify the selected policy is compared against fixed-budget alternatives using transfer and stall cost.
- [x] 3.3 Add the failure/isolation case: when predictions are missing or oscillate, verify a conservative bounded policy and hysteresis prevent unbounded thrashing.

## 4. D04 Authorized bounded weight streaming

- [x] 4.1 Implement D04: Streaming SHALL read only authorized validated local artifact ranges through bounded host/device buffers and asynchronous prefetch with explicitly supported Provider movement.
  - Implemented for the experimental Reference CPU profile only; the tick holds for the Reference CPU profile only. The parent reproduced 24/24 async tests after merge `2a768d14` (local run); an independent follow-up review found no remaining blocker or major finding. This checks the implementation task, not the real-hardware qualified-execution scenario in 4.2 or the promotion gates in section 7.
- [ ] 4.2 Add the positive conformance case: when a model larger than Device memory executes through a supported streaming profile, verify peak memory respects admission and I/O bytes, stalls and useful prefetch are measured.
  - Partial implementation evidence only: the simulated planner and the Reference CPU async tests exercise a logical device budget smaller than the artifact, account I/O and observe real overlapping reads. They do not execute a real checkpoint on a physical Device smaller than the model, and they do not qualify stalls, useful-prefetch benefit, tail latency or production memory. Those measurements remain open here and in the real-checkpoint gates below.
- [x] 4.3 Add the failure/isolation case: when a source read fails, bytes change or the Provider lacks the required operation, verify the affected generation is rejected or safely aborted without publishing unverified weights.

## 5. D05 Completion safe staged buffers

- [x] 5.1 Implement D05: Double/triple buffering SHALL enforce EMPTY to INFLIGHT to READY to LEASED to RECLAIM transitions and publish READY only after successful I/O, validation and Device synchronization.
- [x] 5.2 Add the positive conformance case: when a prefetched buffer finishes all required operations, verify consumers acquire the correct generation and reclamation waits for CompletionToken fences.
- [x] 5.3 Add the failure/isolation case: when I/O fails or cancellation races with an in-flight copy, verify the buffer never becomes READY and is quarantined or reclaimed only after completion is safe.

## 6. D11 Pressure driven memory admission

- [x] 6.1 Implement D11: Memory control SHALL enforce separate and total quotas for weights, KV, workspace, prefetch and captures, using gradual completion-safe evictions and explicit admission/rejection.
- [x] 6.2 Add the positive conformance case: when memory pressure rises during concurrent generation, verify admission and evictions respect reservations and report the exhausted class.
- [x] 6.3 Add the failure/isolation case: when no compatible eviction or transfer can meet the budget, verify new work is rejected or queued by policy without implicit migration or stealing active leases.

## 7. Qualification, rollout and documentation

- [ ] 7.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.1). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.2). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.3). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.4). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.5). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.6). Carried there; no server qualification is claimed here, and local evidence does not close that gate.
- [ ] 7.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.7). Carried there; no server qualification is claimed here, and local evidence does not close that gate.

## Implementation status

The pre-existing planner is in `magnetar-runtime/src/weight_residency.rs` and remains off by default. Residency is switched on per Runtime with `Runtime::enable_weight_residency`; a Runtime without it keeps no residency state.

This increment adds a separate, experimental opt-in path in `magnetar-runtime/src/weight_streaming_async.rs`, wired through `Runtime::plan_provider_weight_stream` and `begin_provider_weight_stream`. Support is derived from Provider metadata (`Upload`, f32, dense layout, raw-byte host encoding and host staging) and from the default-false `supports_host_tensor_weight_streaming` execution capability. Reference CPU is the only current opt-in (owner decision K1); the older `weight_streaming.rs` path remains synchronous and simulated.

Each layer carries its exact payload identity, artifact offset, length and SHA-256. The planner refuses unauthorized, out-of-bounds, unvalidated, unaligned, out-of-order, overlapping and over-budget ranges before any read. A worker uses bounded relative-offset `map_payload` reads when available, otherwise one exact whole-range `read_payload`; length and digest are verified again by the Runtime. Real worker threads provide prefetch overlap. MemoryManager admissions cover host payload staging (`2 * len + chunk`), Provider read-back (`2 * len`) and device payload storage (`len`); host room is harvested before each admission. Consumers receive only Provider read-back bytes whose length and digest are re-verified. Failure, cancellation and drop join workers and release Provider storage and admissions.

Evidence reproduced by the parent on the post-merge tree (merge `2a768d14` plus the implementation diff; later edits only update these records):

- `cargo test --locked -p magnetar-runtime weight_streaming_async -- --nocapture`: 24 passed after merge.
- Full post-merge `cargo test --locked -p magnetar-runtime --lib`, a local run (no CI run backs this figure; the checks include no Windows job): 2491 passed, 2 failed, 2 ignored. The only failures are the same Windows-specific `kernel_bundle_directory` case-insensitive NTFS fixture and `kernel_delivery` CRLF source scan; all files involved are identical to `origin/main` and outside this diff. The CI test job runs on Ubuntu.
- Targeted parent runs before merge also passed: 46 weight-residency, 17 memory-planning, 145+2 Reference CPU, 1 compute-data-movement, 59+3 conformance and 104 provider-api tests. The post-merge full run introduced no additional failure.
- `cargo fmt --all -- --check`: passed. All-target clippy with `-D warnings` passed for both changed crates before merge; post-merge `--lib` clippy, rustdoc with `-D warnings` and the wasm32 check passed. Post-merge all-target clippy on Windows stops on unused Unix imports in the unchanged upstream `kernel_bundle_directory/tests.rs`; this is not hidden or patched in this change.

Open scope and limits:

- 4.1 covers the Reference CPU correctness/accounting increment only. It is not a CUDA, performance, real-checkpoint or production-qualification claim.
- 4.2 stays open: no physical Device smaller than a real checkpoint was executed, and stalls, useful-prefetch benefit, tail latency and production memory were not qualified.
- Teardown: the joins in `abort` (run by `cancel` and by dropping a running run) are not bounded by a timeout, so a stalled payload source blocks the owner that drops or cancels the run. A device allocation whose Provider storage release is refused stays counted after the abort; `live_device_bytes` and `memory_used_bytes` report it.
- 7.1 to 7.7 stay open. Local tests do not close the Magnetar-server qualification, cross-platform, tenant/session, licence/SBOM, rollback, roadmap or archive gates.
- Payload-source and Provider joins are blocking; a source that never returns also blocks abort. This is documented in the runner and is not presented as interruptible cancellation.
- The pre-existing conformance asymmetry between raw `compute_advertisement` and `effective_compute_advertisement` is outside this diff; the new Reference CPU upload behavior has its own targeted test.
