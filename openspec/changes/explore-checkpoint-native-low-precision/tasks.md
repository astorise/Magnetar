## 1. Scope and compatibility

- [ ] 1.1 Reconcile B05 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. B05 Conditional low precision exploration

- [ ] 2.1 Implement B05: FP8, MXFP4, INT8 and trained low-bit alternatives SHALL remain profile-gated experiments until checkpoint semantics, per-layer precision and target hardware support are jointly qualified.
- [ ] 2.2 Add the positive conformance case: when a matching checkpoint and Device are available for an experiment, verify the report records layer precision, saturation/error behavior and measured quality/memory/performance.
- [ ] 2.3 Add the failure/isolation case: when the checkpoint or hardware does not support the requested format, verify the experiment remains Unsupported and higher-precision execution is preserved.

## 3. Qualification, rollout and documentation

- [x] 3.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.1). Carried there, not verified in this repository.
- [x] 3.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.2). Carried there, not verified in this repository.
- [x] 3.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.3). Carried there, not verified in this repository.
- [x] 3.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.4). Carried there, not verified in this repository.
- [x] 3.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.5). Carried there, not verified in this repository.
- [x] 3.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.6). Carried there, not verified in this repository.
- [x] 3.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.10.7). Carried there, not verified in this repository.
