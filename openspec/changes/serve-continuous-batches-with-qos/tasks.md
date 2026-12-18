## 1. Scope and compatibility

- [ ] 1.1 Reconcile E01, E02, E05, E06 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. E01 Production continuous batching loop

- [ ] 2.1 Implement E01: Runtime SHALL admit real production sessions into mixed decode steps with isolated KV, stop conditions, token commits and stream attribution through existing batching contracts.
- [x] 2.2 Add the positive conformance case: when requests enter and leave a running batch, verify each result matches its per-session reference and released slots are reused only after completion.
- [x] 2.3 Add the failure/isolation case: when one session cancels or errors during a submitted step, verify only its future work stops and other sessions retain their correct state and outputs.

## 3. E02 Fair chunked prefill

- [x] 3.1 Implement E02: The scheduler SHALL split supported long prefills by token/time budgets while preserving absolute positions and fair access for active decode work.
- [x] 3.2 Add the positive conformance case: when long prompts arrive during decode traffic, verify bounded prefill chunks produce the reference logits and report TTFT/TPOT fairness.
- [x] 3.3 Add the failure/isolation case: when a chunk would exceed memory or the model does not support segmentation, verify admission defers or explicitly rejects chunking without publishing partial invalid KV.

## 4. E05 Local cost aware request routing

- [ ] 4.1 Implement E05: Runtime SHALL route locally among eligible Model Instances using context length, occupied KV, FLOP quota, pressure and TTFT/TPOT objectives after affinity and admission validation.
- [x] 4.2 Add the positive conformance case: when several compatible local execution candidates are available, verify routing records its costs and preserves session-affine placement unless movement is explicitly authorized.
- [x] 4.3 Add the failure/isolation case: when the lowest-cost candidate conflicts with active KV affinity, verify it is excluded rather than causing implicit session migration.

## 5. E06 Serving QoS and bounded streaming

- [ ] 5.1 Implement E06: Serving SHALL enforce profile-defined priority, deadlines, fairness, starvation protection, backpressure, per-session cancellation and request budgets.
- [x] 5.2 Add the positive conformance case: when sessions at concurrency 1, 4, 16 or 32 run when capacity permits, verify tail latency, starvation and cancellation behavior are measured under the declared policy.
- [x] 5.3 Add the failure/isolation case: when a slow stream consumer or expired deadline exhausts its budget, verify bounded buffering and policy-driven cancellation protect other sessions and preserve completion safety.

## 6. Qualification, rollout and documentation

- [ ] 6.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 6.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 6.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 6.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 6.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 6.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 6.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation status (runtime-side, Reference CPU)

`serving_loop` now has an E02 prefill time budget (`ServingPolicy::prefill_time_budget_micros` over an estimated per-token cost, deterministic) and a driver (`drive_to_completion`, `serve_precomputed`, `ServingEntry`; default `Direct`). The loop is not yet driving real per-step generation: sessions are served from token sequences produced ahead of time on the Reference CPU, so the loop schedules delivery, backpressure and cancellation, not per-step compute. `serving_routing` is not wired (no production path selects among several local Model Instances). Tasks stay unticked: E01 and E02 are not yet driven by production generation, and the qualification items remain open.

## Implementation status (service requests carry generation parameters)

Wired: `ServingSessionSpec` (`first_native_runtime/session_steps.rs`) carries each session's `GenerationParameters` and `StopConditions`. Selection is the generation loop's `loop_selected_token`, through the step session's selection. EOS stopping is the loop's `stop_reason_for`. As in the loop, the EOS token is delivered and then the session stops, through the new `StepOutcome::StopAfter`. The served result reports each session's `SessionOutcome` (Completed, Stopped or Failed). The deadline is the loop's `deadline_step`, unchanged. Serving refuses, with `InvalidRequest`, sampling without greedy selection, speculation, adapter sets, request-level KV precision, logits processors, and stop tokens or sequences.

Evidence, on Reference CPU with the registered Qwen fixture: `serving_sessions_select_and_stop_like_the_loop_under_their_own_settings`, `serving_eos_output_policy_matches_the_loop_under_either_policy`, `serving_refuses_the_settings_it_does_not_carry`. Mutation checks: removing the loop's stop check, and delivering EOS as an ordinary token, each fail these tests. Dropping the loop's prefix credit fails `serving_prefix_reuse_matches_the_loop_and_counts_bound_rows`.

## Implementation status (stop tokens, chunked-prefill fairness, admission)

Serving now carries stop token ids (`validate_serving_spec` refuses only stop patterns, stop text sequences and prepared sequences). A stop token is delivered and then the session stops, as the EOS token is. Evidence: `serving_stop_tokens_match_the_loop_and_leave_other_sessions_alone`. Mutation: removing `StopToken` from the stop branch of `StepServingExecutor::emit` fails it.

Chunked prefill on the production model: `chunked_prefill_beside_decode_keeps_reference_tokens_and_step_fairness` checks that both sessions serve the loop's tokens, that the long prompt takes `ceil(len / chunk)` plan steps to its first token, and that the decoding session emits one token per step from its first token on. `ServedOnModel::metrics` now reports each session's step-count metrics. Mutation: removing the loop's per-step chunk cap in `plan_step` fails it. Ticked 3.1 to 3.3 with these caveats:
- 3.2: TTFT and TPOT are measured in plan steps, not wall-clock time. Wall-clock fairness on real hardware belongs to 6.4.
- 3.3: `admission_defers_without_partial_kv_for_memory_and_unsegmentable_prompts` checks that a session over the KV budget waits with nothing committed, and that an unsegmentable prompt is never prefilled in part. Mutations: removing the KV admission check, and planning a partial chunk for an unsegmentable prompt, each fail it. Submission-time rejection was already covered by `submit_rejects_invalid_requests_without_changing_state`.

Not ticked, with reasons:
- 2.1: stop text sequences, prepared stop sequences and wall-clock `max_generation_millis` are still not carried by serving requests. The serving path is opt-in (`serve_on_production_model_with`), not the default service path (`A05` is not wired).
- 4.1: `serving_routing.rs` is not wired. The production path holds one Model Instance, so there is no candidate set to route among. 4.2 and 4.3 remain ticked on the contract tests.
- 5.1: no QoS profile is defined in `docs/owner-decisions.md`, and the task requires "profile-defined" policy. The loop enforces the budgets of its `ServingPolicy` (priority with aging, deadlines, backpressure, cancellation, KV budget), but there is no profile to enforce against.
- 6.x: qualification, real hardware and rollout were not run.
