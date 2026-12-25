## 1. Scope and compatibility

- [ ] 1.1 Reconcile C06, C08 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. C06 Bounded off path autotuning

- [ ] 2.1 Implement C06: Autotuning SHALL run outside token dispatch on already-qualified candidates with explicit compute/memory/time budgets, canaries, hysteresis and rollback at safe generation boundaries.
  - Note (2026-12-20): `magnetar-runtime/src/tuning_campaign.rs` is the campaign state machine: qualified candidates only, explicit budgets, canary against the incumbent, hysteresis, cool-down, and promotion through `TargetPromotionController` and `GenerationRegistry`. Nothing calls it. It is not wired into the scheduler, token dispatch or a Provider, and no production caller exists. Rollback after promotion is not in the campaign (it stays with `TargetPromotionController::observe`). The task stays unticked.
- [x] 2.2 Add the positive conformance case: when a tuning campaign yields a qualified improvement, verify a new generation is promoted after canary checks while in-flight work retains its original leases.
  - Note (2026-12-20): proven on the real campaign, controller and registry in `magnetar-runtime/src/tests/tuning_campaign_tests.rs` (`promotes_through_the_registry_after_hysteresis_and_canary`, `in_flight_plan_keeps_its_original_generation_across_promotion`).
- [x] 2.3 Add the failure/isolation case: when canary tail latency regresses or campaign budgets are exhausted, verify promotion stops and the last valid generation remains available without blocking decode.
  - Note (2026-12-20): proven in `magnetar-runtime/src/tests/tuning_campaign_tests.rs` (canary regression, tolerance boundary, compute/memory/wall/evaluation exhaustion, and exhaustion during the canary), each checking that the registry still resolves the prior generation.

## 3. C08 External optimization campaign boundary

- [ ] 3.1 Implement C08: The external Optimization Plane SHALL produce benchmark evidence, signed artifacts and recommendations; Runtime SHALL verify admission and control promotion without granting the plane inference resource or decode-loop compilation authority.
  - Note (2026-12-25): not ticked. The Runtime half is live: `Runtime::submit_campaign_result` (`magnetar-runtime/src/kernel_delivery/campaign_result.rs`) verifies a signed campaign result and drives the kernel promotion with it. No Optimization Plane exists in this repository, and nothing here produces or signs a result.
- [x] 3.2 Add the positive conformance case: when a signed campaign result is proposed, verify Runtime verifies provenance, qualification and current compatibility before accepting a new generation.
  - Note (2026-12-25): proven on the live pin of a production model over the scripted Provider, in `magnetar-runtime/src/first_native_runtime/kernel_campaign_tests.rs` (`a_signed_result_of_eleven_percent_is_promoted_with_what_it_measured`, `a_signed_result_of_seven_percent_waits_for_an_operator`, `a_result_measured_against_the_built_in_kernels_is_promoted_over_them`). Qualification is that the candidate was delivered, which requires its evidence. No real device and no real campaign.
- [x] 3.3 Add the failure/isolation case: when a recommendation is unsigned, stale, revoked or requests execution privileges, verify Runtime rejects it and continues the qualified pinned generation.
  - Note (2026-12-25): proven in the same file (`a_refused_result_changes_neither_what_serves_nor_the_report`, `a_result_for_an_operator_without_promotions_is_refused`): each refusal checks the kernels the next requests launch.

## 4. Qualification, rollout and documentation

- [x] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.1). Carried there, not verified in this repository.
- [x] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.2). Carried there, not verified in this repository.
- [x] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.3). Carried there, not verified in this repository.
- [x] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.4). Carried there, not verified in this repository.
- [x] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.5). Carried there, not verified in this repository.
- [x] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.6). Carried there, not verified in this repository.
- [x] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.24.7). Carried there, not verified in this repository.
