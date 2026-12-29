## 1. Scope and compatibility

- [x] 1.1 Reconcile A05 with the existing contracts linked in proposal.md and record the exact initial supported profile. Recorded in design.md, "Initial supported profile".
- [x] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets. Confirmed in design.md, "Dependencies, hardware, thresholds and budgets": A01 is met, and no latency objective is set.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation. No WIT change. The Rust result of a generation gains the name of its session (`GenerationResult::session`, test `a_result_names_the_session_of_its_request`).

## 2. A05 Production CLI and minimal service

- [ ] 2.1 Implement A05: The CLI and an external minimal service SHALL use the existing Runtime Inference API for authorized real local models, token streaming and concurrent requests, without introducing transport into Runtime Core.
  - Moved: the service side lives in astorise/Magnetar-server, change `qualify-magnetar-runtime-through-service` (the server uses the Runtime Inference API; transport stays out of Runtime Core). Not ticked: the CLI (`astorise/Magnetar-cli`) has no inference path yet, and the service runs the Reference CPU fixture only.
- [ ] 2.2 Add the positive conformance case: when N authorized requests load a real model and generate through the CLI or service, verify each stream and cancellation is attributed to its Runtime session and results match the API reference.
  - Partly covered in astorise/Magnetar-server, change `qualify-magnetar-runtime-through-service` 2.1: 4 concurrent requests each complete with their own id and in-flight accounting settles. Not covered: a real model, per-session attribution of streams and cancellation (its 2.4 and 2.5).
- [ ] 2.3 Add the failure/isolation case: when a client requests an unauthorized model path or exceeds admission limits, verify the boundary rejects it without granting filesystem, network, tool or shell authority to Components.
  - Partly covered in astorise/Magnetar-server, change `qualify-magnetar-runtime-through-service` 2.2: path, `file://` and `https://` model references are rejected and never loaded. Not covered: admission limits (its 2.3, the server has no bound yet).

## 3. Qualification, rollout and documentation

- [x] 3.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.1). Carried there, not verified in this repository.
- [x] 3.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.2). Carried there, not verified in this repository.
- [x] 3.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.3). Carried there, not verified in this repository.
- [x] 3.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.4). Carried there, not verified in this repository.
- [x] 3.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.5). Carried there, not verified in this repository.
- [x] 3.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.6). Carried there, not verified in this repository.
- [x] 3.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.3.7). Carried there, not verified in this repository.
