## 1. Scope and compatibility

- [ ] 1.1 Reconcile D08, D09 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D08 Qualified quantized KV storage

- [ ] 2.1 Implement D08: Quantized INT8, FP8 or Q4 KV SHALL be enabled only with compatible attention kernels, explicit scale/layout metadata and context-length quality qualification.
- [ ] 2.2 Add the positive conformance case: when a supported long-context generation uses quantized pages, verify memory savings and quality/latency are measured across declared context lengths.
- [x] 2.3 Add the failure/isolation case: when the attention implementation cannot consume the selected KV format, verify planning rejects the profile or performs an explicitly authorized conversion before use.

## 3. D09 Explicit KV tier movement

- [ ] 3.1 Implement D09: KV offload/resume across GPU, RAM and SSD SHALL use bounded, completion-aware transfers with declared costs, integrity checks and optional measured prefetch.
- [x] 3.2 Add the positive conformance case: when a session resumes from an admitted lower-tier KV copy, verify fresh Device leases are bound and transfer cost is compared with re-prefill.
- [x] 3.3 Add the failure/isolation case: when a page is corrupted, unavailable or still being written, verify restore fails atomically without reusing stale KV and an authorized re-prefill or error is reported.

## 4. Qualification, rollout and documentation

- [x] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.1). Carried there, not verified in this repository.
- [x] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.2). Carried there, not verified in this repository.
- [x] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.3). Carried there, not verified in this repository.
- [x] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.4). Carried there, not verified in this repository.
- [x] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.5). Carried there, not verified in this repository.
- [x] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.6). Carried there, not verified in this repository.
- [x] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.22.7). Carried there, not verified in this repository.

## Status of this implementation pass (Reference CPU, opt-in, default off)

Implemented as new modules, with no change to the default `f32` path:

- `magnetar-runtime/src/kv_format_planning.rs`: `AttentionKvCapability` (per-format scale and layout declarations), `plan_kv_formats` (native, or a conversion to `f32` recorded in the plan only under `AllowConversionToF32`), structured `KvFormatPlanError`. Tests: `src/tests/kv_format_planning_tests.rs`.
- `magnetar-runtime/src/kv_tier_store.rs`: bounded GPU/RAM/SSD tiers with abstract transfer costs, per-page SHA-256 checksums, begin/write/commit copies (a page still being written is unrestorable), offload from a `KvPagePool` under a read fence, atomic restore that binds fresh pool leases, explicit re-prefill fallback, cost comparison in units. Tests: `src/tests/kv_tier_store_tests.rs`.

Ticked: 2.3 (planning rejects or explicitly converts; each format by capability state tested), 3.2 (pool-level: fresh pool leases bound, cost compared with re-prefill; there is no Device binding), 3.3 (corruption, missing commit, unavailable tier, target conflict and pool exhaustion all restore nothing).

Open, with reasons:

- 1.1, 1.2, 1.3: scope reconciliation, owner thresholds, hardware and checkpoint authorisation are not settled (docs/owner-decisions.md B1 is still under its checkpoint campaign).
- 2.1: the planning check exists, but quantized pages are not yet wired into the engine's attention path, and the context-length quality qualification has not been run.
- 2.2: needs long-context measurement (512 to 16,384 tokens); the synthetic fixture has a 32-position context.
- 3.1: the tiers are modelled in memory, so no real GPU, RAM or SSD transfer happens; measured prefetch is not implemented, and bounded transfers are a per-page bound only.
- 4.x: requires real hardware, real checkpoints, licence/SBOM review and the campaigns; none is run here.

Not done (note corrected 2026-12-21): ~~the Qwen greedy-token equality after restore — the existing `export_session_state` / `import_session_state` path has no end-to-end greedy test to extend~~. That claim is stale: greedy continuation after restore equals uninterrupted generation is tested end to end by `greedy_continuation_after_restore_equals_uninterrupted_generation` (`first_native_runtime/session_steps/state_transfer/tests.rs:260`, commit 1c489711) and its seeded stochastic counterpart (`:297`), plus `greedy_offload_then_restore_continues_like_uninterrupted_generation` and the seeded stochastic one (`session_steps/tests/offload_tests.rs:199` and `:237`). What remains open: wiring the tier store to a live session was not feasible in this pass, so the restore is verified at the page-pool and step-session level only — `offload_step_session` / `restore_step_session` (`session_steps/offload.rs`) and `plan_offload` / `apply_offload_plan` (`kv_offload_policy.rs`) have no caller outside their own modules and tests (grep, 2026-12-21).

Status of the offload pass (3.1, still unticked):

- `magnetar-runtime/src/first_native_runtime/session_steps/offload.rs` (new, opt-in): `offload_step_session` exports a step session's committed KV through `step_export_state` and stores the envelope bytes as one checksummed entry in `KvTierStore` (`put_entry`). `restore_step_session` verifies the entry's checksum first, then calls `step_import_state`, and consumes the entry only on success. `RestoreChoice` defaults to `AlwaysRestore`; `CheaperOfRestoreAndReprefill` compares the declared restore and re-prefill units and returns `Reprefill` when re-prefill is cheaper.
- `kv_tier_store.rs`: opaque entries (`put_entry`, `read_entry`, `discard_entry`, `compare_entry_cost`) bounded by the store's `max_transfer_bytes`.
- Tests: `session_steps/tests/offload_tests.rs` (8 tests: greedy and seeded continuation after restore, corrupted entry refused, over-bound entry refused, default restore, cost-gated re-prefill and restore, consumption on restore).
- Not ticked: the module is not wired into a scheduler, no live serving path calls it, and tiers are in-memory models with abstract costs. There is no measured prefetch, no real GPU, RAM or SSD transfer, and no completion-aware overlap with decode, so the spec's bounded, completion-aware transfer and measured prefetch are not met.

Status of the offload policy pass (3.1, still unticked):

- `magnetar-runtime/src/kv_offload_policy.rs` (new, pure): `plan_offload` returns an ordered `OffloadPlan` from pool pressure (high/low watermarks in permille with hysteresis through `PressureState`), candidates (idle-longest first, never pinned or in-flight, bounded by a per-step byte budget and the target tier's free capacity) and the store's declared tier costs. `decide_restore` takes restore or re-prefill from the store's own `compare_cost`. `prefetch_hint` fires only with a caller-measured restore latency. `apply_offload_plan` is a thin pool-level executor over `KvTierStore::offload`.
- Tests: `src/tests/kv_offload_policy_tests.rs` (11 tests). Each planner guard (pinned, in-flight, budget, idle order, low-watermark stop, hysteresis, prefetch gate, restore gate, tier capacity) was mutation-checked and fails when removed.
- Not ticked, because the remaining gap is wiring: nothing calls `plan_offload` or `apply_offload_plan` from a live serving path; the executor works on pool sequences, not on a real step session (no offload-plan-then-`restore_step_session` test through a model session); no measured prefetch is produced by any caller; the store's availability cannot be read, so an unavailable tier surfaces only as an executor error; and transfers remain in-memory with abstract costs, with no completion-aware overlap with decode.
