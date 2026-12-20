## 1. Scope and compatibility

- [ ] 1.1 Reconcile E03, E04 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. E03 Asynchronous CPU GPU scheduling

- [ ] 2.1 Implement E03: Runtime scheduling SHALL overlap preparation of batch N+1 with forward execution of N using immutable metadata generations, explicit dependencies and completion barriers.
  - [x] 2.1a Runtime contract on the continuous serving loop (`serving_loop`): configurable pipeline depth via `ContinuousServingLoop::with_pipeline_depth` (default `new` = depth 1, same behavior); step N+1 is planned while N is in flight with an explicit `depends_on`; a session of any in-flight step is never replanned; planned steps are immutable and carry no outputs before `complete_step`; completion is in planning order (barrier); `fail_step` fails only that step's sessions; KV commitments retire only after every step holding them completes or fails. Driven by `overlap_scheduling::serving_pipeline::drive_pipelined` with a simulated deferred executor. Covered by depth-two tests in `serving_loop/tests.rs` and `overlap_scheduling/tests.rs`; mutations that break the in-flight exclusion, retirement, failure isolation, the successor window or the default depth each fail targeted tests.
  - [ ] 2.1b Second execution context (thread or device queue) that runs N while N+1 is prepared. Open: the Reference CPU path has none, and the simulated executor runs nothing concurrently.
  - [ ] 2.1c Service wiring: `serve_on_production_model_with` still uses depth one and the synchronous `StepServingExecutor`. Open until a deferred executor exists for the production path.
- [ ] 2.2 Add the positive conformance case: when independent schedule preparation overlaps device work, verify trace evidence demonstrates overlap with correct output attribution and bounded buffers.
- [x] 2.3 Add the failure/isolation case: when cancellation, metadata mutation or a failed completion races with overlap, verify dependent submissions are withheld and resources remain protected until failure resolution.

## 3. E04 Batch class graph replay

- [ ] 3.1 Implement E04: Serving SHALL bind CUDA replay to admitted batch classes with bounded padding, valid KV/weight leases, observable cache behavior and an uncaptured fallback.
- [ ] 3.2 Add the positive conformance case: when a request batch fits a qualified replay class, verify padding, useful token work, capture memory and replay benefit are measured.
- [x] 3.3 Add the failure/isolation case: when the batch changes shape, loses a lease or exceeds a class budget, verify the class is invalidated or uncaptured execution is selected without stale binding reuse.

## 4. Qualification, rollout and documentation

- [x] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.1). Carried there, not verified in this repository.
- [x] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.2). Carried there, not verified in this repository.
- [x] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.3). Carried there, not verified in this repository.
- [x] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.4). Carried there, not verified in this repository.
- [x] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.5). Carried there, not verified in this repository.
- [x] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.6). Carried there, not verified in this repository.
- [x] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.17.7). Carried there, not verified in this repository.

## Implementation status (runtime-side contract, Reference CPU)

Update (serving loop depth): `ContinuousServingLoop` now takes a configurable in-flight depth. Depth one is the default and keeps every existing serving test unchanged. Depth two lets step N+1 be planned while N is in flight, with the in-flight exclusion, `depends_on`, in-order completion, per-step `fail_step` and retirement-after-completion rules above. The executor used in those tests is simulated and deterministic: there is no second execution context, so the tests show the ordering and attribution contract, not device overlap and not any speedup.

Implemented in `magnetar-runtime`: `overlap_scheduling` (E03 pipeline state machine, trace evidence, fences, lease retention) and `batch_class_replay` (E04 admitted classes, capture and padding accounting, lease-bound selection, invalidation, uncaptured fallback). Both are unit/contract tested. Wiring: `Scheduler::with_overlap_scheduling` drives the overlap pipeline from `submit_next`, `complete`, `fail` and `cancel` (off by default; with it off, scheduling is unchanged), and `ContinuousBatchingManager::enable_batch_class_replay` with `select_decode_replay` (off by default). Neither is called from the Reference CPU generation path, and neither is bound to CUDA Provider replay.

- 2.3 and 3.3 are ticked: the failure, cancellation, lease-loss and stale-binding cases are verified against the runtime-side contract.
- 2.1 and 3.1 stay open: the overlap contract is wired into the Scheduler behind a flag, but no device work overlaps and CUDA replay binding does not exist; the replay selection has no capture to bind to.
- 2.2 stays open: overlap is evidenced in the trace of the contract, not against device work.
- 3.2 stays open: padding and capture accounting are tested, but replay benefit needs CUDA hardware.
- 1.1 to 1.3, 4.1 to 4.7 stay open: owner decisions, real hardware and checkpoints, qualification campaigns, and the full multi-workspace gate are not available in this container.

### What still blocks 2.1 and 2.2 on the Reference CPU

The one-step-in-flight limit of `serve-continuous-batches-with-qos` is no longer a blocker: the loop accepts a pipeline depth (task 2.1a). What remains is that the production executor (`StepServingExecutor`) runs each step synchronously, and the Reference CPU path has no second execution context (a thread or device queue) to run step N while N+1 is prepared. Until that exists, 2.1b, 2.1c and 2.2 stay open. The serving service keeps depth one and does not call the pipelined driver. Nothing here changes the default: overlap remains behind `Scheduler::with_overlap_scheduling`, which is off by default.

Open for 2.2: overlap evidenced against device work (not only in the simulated trace), with bounded buffers measured on that path.
