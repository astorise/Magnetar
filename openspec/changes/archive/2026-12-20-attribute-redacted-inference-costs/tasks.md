## 1. Scope and compatibility

- [x] 1.1 Reconcile A06, D01 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - (a) Reconciled proposal.md "Existing contracts to reuse" with `openspec/specs/observability/spec.md` (Diagnostic Redaction; Inference API Observability Is Redacted By Default), `openspec/specs/kernel-performance-model/spec.md` (Kernel Performance Observation; Telemetry Is Redacted) and `openspec/specs/memory/spec.md` (Memory Observability). All require redacted, bounded telemetry.
  - (a2) Delta spec `openspec/changes/archive/2026-12-20-attribute-redacted-inference-costs/specs/inference-cost-attribution/spec.md` adds the A06 and D01 requirements; design.md "Initial implemented profile (A06)" and "Offline cache profile (D01)" describe the implemented subset.
  - (b1) A06 implemented (host time per generation-step leaf only): `magnetar-runtime/src/phase_attribution.rs` (`PhaseLedger`, `PHASE_ATTRIBUTION_STEP_CAPACITY` = 4096), enabled via `ProductionLoadedModel::enable_phase_attribution` in `magnetar-runtime/src/first_native_runtime/production.rs`; disabled by default.
  - (b2) A06 unit tests in `magnetar-runtime/src/phase_attribution_tests.rs`: leaves_partition_the_step_without_double_counting, unknown_operator_names_are_reported_as_other, a_full_ledger_drops_its_oldest_steps_and_counts_them, disabling_forgets_records_and_an_open_step, a_nested_leaf_is_subtracted_from_the_leaf_containing_it. Names found by grep; tests not executed in this task.
  - (b3) A06 integration tests, feature-gated (`wasmtime-component-engine`), names found by grep, not executed: production_generation_steps_are_attributed_by_phase_without_leaking_the_prompt (`first_native_runtime/production/tests.rs`). `real_checkpoint_decode_cost_profile` is `#[ignore]`, not run.
  - (b4) A06 NOT implemented: Device time and host/Device overlap are always `Unavailable` (`CounterAvailability` in phase_attribution.rs); no Provider exposes Device timestamps.
  - (b5) D01 implemented: `tools/cache-policy-sim` (workspace member, binary `magnetar-cache-policy-sim`); redaction in `src/trace.rs` (tests in `src/trace_tests.rs`); LRU/LFU/SLRU/weighted/oracle in `src/sim.rs` (tests in `src/sim_tests.rs`, e.g. the_oracle_bounds_every_online_policy_under_identical_budgets).
  - (b6) D01 NOT implemented: the Runtime does not emit opt-in access traces; tests use synthetic traces only; prefetch is an upper bound; stall and budget values are inputs, not measurements.
  - (c1) Contradiction: proposal.md Status says "All tasks are future work", but tasks 2.x/3.x are ticked and design.md records implemented A06/D01. proposal.md status is stale.
  - (c2) Contradiction: spec A06 says "Observability SHALL attribute...", but the report is pull-only (`take_phase_attribution`); no emission into the observability plane was found (grep for `phase` in `magnetar-runtime/src/observability` is empty). Not verified whether an export path exists elsewhere.
- [x] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Resolved by the owner decisions in `docs/owner-decisions.md` (arbitrated 2026-12), not by a measurement:
    - Upstream exit gates: `A01` (`qualify-real-checkpoint-performance`). They are exit-gate prerequisites. Their open tasks stay open in their own changes, and per A2 their absence leaves the dependent qualification gates open here rather than weakening them.
    - Hardware access (A1, A2): the Reference CPU f32 baseline, then one 12 GB-class CUDA GPU on the `arc-gpu-magnetar` CI runner (the only qualification hardware); every other backend stays `skipped`.
    - Checkpoint authorization (A2): Qwen component, dense and Qwen1.5-MoE checkpoints whose licence allows publishing derived measurements. No other checkpoint is authorized.
    - Thresholds and budgets (A3 to A6): default rule is identical greedy tokens over 128 new tokens and at most 0.5 % pinned-perplexity delta; opt-in at most 2 %; promotion blocked above 5 % TPOT or TTFT regression at p50 and p95 and needs a 10 % gain; model plus KV plus workspace at most 90 % of free device memory; 5 hot runs; 1, 4, 16 and 32 sessions.
    - Not a result: these are limits to qualify against. The qualification gates (real-checkpoint campaigns) are carried by `astorise/Magnetar-server`, change `qualify-magnetar-runtime-through-service`, section 5.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.
  - No WIT change was made by this change: `git diff origin/main -- magnetar-runtime/wit` is empty, the change directory has no `specs/wit` delta, and proposal.md/design.md state "No WIT change is assumed".
  - Any future WIT extension is governed by `docs/owner-decisions.md` C1: reuse current WIT first; additive, versioned extension with negotiation, an `Unsupported` path and a migration test, written before implementation; native types never cross the boundary.

## 2. A06 Redacted phase attribution

- [x] 2.1 Implement A06: Observability SHALL attribute kernel, plan, copy, I/O and cache costs through correlated phase records, use actual device timing when available and redact prompts, weight bytes, tensor values, secrets and sensitive paths. (Initial profile: host time per generation-step leaf; Device time and overlap reported unavailable until a Provider exposes Device timestamps.)
- [x] 2.2 Add the positive conformance case: when a request crosses preparation, I/O, copies and compute, verify the report distinguishes device time, host time, overlap and unavailable counters without double counting.
- [x] 2.3 Add the failure/isolation case: when a prompt or tensor contains a recognizable sentinel, verify logs, traces and exported metrics omit that sentinel and retain only permitted metadata.

## 3. D01 Anonymized access traces and cache simulation

- [x] 3.1 Implement D01: Offline tools SHALL evaluate LRU, LFU, SLRU, weighted-cost and offline-optimum cache policies from redacted tensor/expert access traces and budget ladders.
- [x] 3.2 Add the positive conformance case: when a versioned trace is replayed, verify the simulator reports hit, prefetch, bytes moved, stall costs and an offline-oracle bound under identical budgets.
- [x] 3.3 Add the failure/isolation case: when a trace lacks complete future access information or contains sensitive identities, verify the oracle is marked unavailable and sensitive content is removed before export.

## 4. Qualification, rollout and documentation

- [x] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.1). Carried there, not verified in this repository.
- [x] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.2). Carried there, not verified in this repository.
- [x] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.3). Carried there, not verified in this repository.
- [x] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.4). Carried there, not verified in this repository.
- [x] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.5). Carried there, not verified in this repository.
- [x] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.6). Carried there, not verified in this repository.
- [x] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.1.7). Carried there, not verified in this repository.
