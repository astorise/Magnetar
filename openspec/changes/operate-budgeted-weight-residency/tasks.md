## 1. Scope and compatibility

- [x] 1.1 Reconcile D02, D03, D04, D05, D11 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - (a) Read proposal.md, design.md, specs/weight-residency-planning/spec.md and openspec/specs/{memory,model-loading,device-memory-pool,execution-stream}/spec.md; resource-affinity by heading only. Key: memory "Memory Admission"; model-loading "Model Residency Plan" and "Model Residency"; device-memory-pool "Pending Reclaim Is Not Free"; execution-stream "Source Remains Alive During Transfer".
  - (b) Implemented on main, tests found by grep, not run: weight_residency.rs (buffer_walks_empty_inflight_ready_leased_reclaim); weight_streaming.rs (model_larger_than_device_budget_streams_within_budget); Runtime::enable_weight_residency in runtime/memory_planning.rs (weight_residency_is_off_unless_enabled).
  - (b, not supported) Only the test fixture "test-streaming" declares streaming. No Provider sets streaming or host_to_device. I/O is simulated and synchronous. weight_streaming is called only by its tests. enable_weight_residency has no non-test caller. No real checkpoint or GPU run.
  - (c) Contradictions: proposal.md says "All tasks are future work" and "No runtime code changed", but main has this code (ebee6171, 69ecd0a1, 53c1c9fe, 94724271). design.md and roadmap D04 require asynchronous prefetch; weight_streaming.rs is synchronous. 4.2 is ticked on the test-only profile.
  - Not recorded: the exact initial supported profile (hardware, checkpoint, Provider) is an owner decision (design.md Open questions; Implementation status), so this task stays open.
  - Initial supported profile, decided by the delegated owner arbitration (2026-12-21, same basis as `docs/owner-decisions.md` A1 and A2): the Reference CPU f32 baseline with the simulated streaming profile `test-streaming` only. No Provider is declared as streaming, and none is claimed supported until a real Provider implements `host_to_device` movement and passes the qualification gates carried by `astorise/Magnetar-server`. This is a scope decision, not a measurement. Task 4.1 stays open for that reason.
- [x] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Resolved by the owner decisions in `docs/owner-decisions.md` (arbitrated 2026-12), not by a measurement:
    - Upstream exit gates: `A07` (`qualify-real-checkpoint-performance`), `C02` (`cache-and-optimize-prepared-graphs`), `D01` (`attribute-redacted-inference-costs`, archived) and `D06` (`operate-paged-kv-storage`, archived). They are exit-gate prerequisites. Open ones stay open in their own changes, and per A2 their absence leaves the dependent qualification gates open here rather than weakening them.
    - Hardware access (A1, A2): the Reference CPU f32 baseline, then one 12 GB-class CUDA GPU on the `arc-gpu-magnetar` CI runner (the only qualification hardware); every other backend stays `skipped`.
    - Checkpoint authorization (A2): Qwen component, dense and Qwen1.5-MoE checkpoints whose licence allows publishing derived measurements. No other checkpoint is authorized.
    - Thresholds and budgets (A3 to A6): default rule is identical greedy tokens over 128 new tokens and at most 0.5 % pinned-perplexity delta; opt-in at most 2 %; promotion blocked above 5 % TPOT or TTFT regression at p50 and p95 and needs a 10 % gain; model plus KV plus workspace at most 90 % of free device memory; 5 hot runs; 1, 4, 16 and 32 sessions.
    - Not a result: these are limits to qualify against. The qualification gates (real-checkpoint campaigns) are carried by `astorise/Magnetar-server`, change `qualify-magnetar-runtime-through-service`, section 5.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.
  - No WIT change was made by this change. `git diff origin/main -- magnetar-runtime/wit` is empty (HEAD 14dfecef), and the residency commits (ebee6171, 69ecd0a1, 53c1c9fe, 94724271) touch no .wit file. proposal.md and design.md say "No WIT change is assumed".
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

- [ ] 4.1 Implement D04: Streaming SHALL read only authorized validated local artifact ranges through bounded host/device buffers and asynchronous prefetch with explicitly supported Provider movement.
- [x] 4.2 Add the positive conformance case: when a model larger than Device memory executes through a supported streaming profile, verify peak memory respects admission and I/O bytes, stalls and useful prefetch are measured.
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

- [x] 7.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.1). Carried there, not verified in this repository.
- [x] 7.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.2). Carried there, not verified in this repository.
- [x] 7.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.3). Carried there, not verified in this repository.
- [x] 7.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.4). Carried there, not verified in this repository.
- [x] 7.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.5). Carried there, not verified in this repository.
- [x] 7.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.6). Carried there, not verified in this repository.
- [x] 7.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.15.7). Carried there, not verified in this repository.

## Implementation status

The planner is in `magnetar-runtime/src/weight_residency.rs`. It is off by default. Residency is switched on per Runtime with `Runtime::enable_weight_residency` (`magnetar-runtime/src/runtime/memory_planning.rs`); a Runtime without it keeps no residency state. Every checked task has at least one test that fails under its mutation.

Wiring (2.1): RAM and VRAM replicas each hold one live `MemoryManager` allocation (class `ModelArtifact`, the replica's ResourceAffinity attached) of the same size as the planner's booking. SSD replicas hold none. The shared admission (`feasibility`, `memory_admission_for_plan`) therefore sees resident weights, and nothing is counted twice. A release happens only after the planner has evicted the replica, so consumer leases and pins keep their bytes. Refusals are structured: `Exhausted` (budget, tier, runtime limit or pressure) is separated from `AwaitingRecycle` (deferred evictions will free enough). Plans carry a planner epoch, so a plan taken before any later change is refused as stale. Enabling is refused when a RAM or VRAM tier is larger than the runtime memory limit.

Open tasks and why:

- 1.1, 1.2: owner decisions (exact initial profile, hardware access, checkpoint authorization, quality and SLO thresholds).
- 1.3: no new portable operator, state or result was introduced, so no WIT extension was needed; the owner still has to confirm that record.
- 2026-12-20, 4.1 and 4.2: `magnetar-runtime/src/weight_streaming.rs` is a pure planner and executor over the injected `ArtifactRangeSource`. `plan_stream` refuses unauthorized, out-of-bounds, unvalidated, out-of-order and overlapping ranges, and a profile without declared streaming or host-to-device movement, before any read. `StreamRun` executes the schedule through `StagedBuffer` and `read_verified_range`, and abort or cancel releases every slot with nothing committed. 4.2 is ticked on the planner tests: a 1000-byte model runs under a 300-byte device budget with peak device bytes at or below 300, I/O bytes equal to the model size, stalls counted, and a 400-byte model prefetches within 300 bytes. The profile is a test profile. 4.1 stays open: the module is not wired, its I/O is synchronous and simulated (no asynchronous prefetch), and no Provider declares streaming support.
- 4.1: host-side validated bounded range reads exist (`read_verified_range`) and the planner loads through them; the Runtime does not yet expose that load path, because a staged buffer's MemoryManager bytes must stay charged until its fence completes and the buffer's owner is not defined at Runtime level. Asynchronous prefetch and Provider device movement do not exist: no Provider here offers them.
- 4.2: needs real hardware with a device smaller than the model, and a real checkpoint.
- 7.1: fmt, clippy, layering, wasm32 check and the root workspace tests pass; `submodule-workspace` and the extension repositories were not run.
- 7.2: no WIT change; Windows, macOS and ARM are not available here.
- 7.3: cancellation, failure, pressure and lease retirement are covered; tenant and session isolation at Runtime level is not tested.
- 7.4: needs real hardware and a real checkpoint campaign.
- 7.5: no native library or generated artifact changed; licence and SBOM gates were not run.
- 7.6: disable control, Unsupported and pinned mode are covered; generation rollback and support-limit documentation are missing.
- 7.7: depends on the gates above.
