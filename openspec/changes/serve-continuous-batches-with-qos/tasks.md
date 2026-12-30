## 1. Scope and compatibility

- [x] 1.1 Reconcile E01, E02, E05, E06 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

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

- [x] 6.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.1). Carried there, not verified in this repository.
- [x] 6.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.2). Carried there, not verified in this repository.
- [x] 6.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.3). Carried there, not verified in this repository.
- [x] 6.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.4). Carried there, not verified in this repository.
- [x] 6.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.5). Carried there, not verified in this repository.
- [x] 6.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.6). Carried there, not verified in this repository.
- [x] 6.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.26.7). Carried there, not verified in this repository.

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

## Implementation status (stop patterns, stop sequences, wall-clock budget)

Serving now carries the loop's full stop set. Stop token patterns and prepared stop sequences are accepted as they are. Text stop sequences are resolved on the model's tokenizer as `generate()` resolves them (`prepared_stop_conditions`), and every stop token is range-checked. A pattern or sequence stop is delivered with its tokens, as the loop keeps them, and the session stops (`StopSequence` joins the stop branch of `StepServingExecutor::emit`). The EOS output policy is unchanged: only an EOS stop withholds its token.

`max_generation_millis` is `ServingSessionSpec::max_generation_millis`, read on a `ServingClock`. `serve_on_production_model_with` uses `SystemServingClock` (the monotonic `Instant` the loop's own deadline reads). `serve_on_production_model_with_clock` takes any clock, a closure included, so tests are deterministic. The budget starts when the batch is served. A session whose budget has run out selects no further token, and its outcome is `Cancelled { DeadlineExpired }`. The executor reports this as its stop, and the served outcome is relabelled, because `StepOutcome` has no cancel variant (see the open item below).

Evidence: `serving_stop_sequences_match_the_loop_and_keep_their_tokens` (a token pattern and a text sequence, each against the loop, with another session beside them), `serving_budget_stops_before_the_next_token_on_the_injected_clock`, `serving_budget_of_zero_delivers_nothing_and_a_generous_one_changes_nothing`. `serving_refuses_the_settings_it_does_not_carry` now refuses an out-of-range stop token instead of stop sequences. Mutations, each failing the named tests: disabling the budget check (the two budget tests), stop sequences not stopping (the stop-sequence test), stop sequences withholding their last token (the stop-sequence test), text stop sequences not prepared (the stop-sequence test), and budget expiry reported as the loop outcome (the two budget tests).

Not ticked, with reasons:
- 2.1: the stop conditions now match the loop, but the production path is still opt-in (`serve_on_production_model_with`). The default service path does not go through serving (`A05` is not wired), so production sessions do not yet run through the mixed-step loop by default.
- 4.1: `instance_routing.rs` (`route_instance`) builds the candidates from the live `ModelInstanceManager`. It excludes instances the manager does not admit for generation (`generation_reference`), instances with no load snapshot, and instances whose memory quota has no headroom for the request. It passes artifact and adapter-set compatibility to `serving_routing::route`, which applies affinity, KV capacity, FLOP quota and TTFT before ranking. Tests: `tests/instance_routing_tests.rs`. The Runtime entry `Runtime::route_generation_instance` (`runtime/generation_routing.rs`) builds the load snapshots from state the Runtime holds: each instance's KV tokens and pages in the shared KV page pool, the pool's free pages (capacity is the instance's own tokens plus the pool's free tokens), and pressure as the share of pool pages the instance holds. FLOP quota is always required and TTFT is required when the request sets a TTFT objective; a missing figure refuses the route with `MissingSignal` and is never guessed. `select_instance` returns the chosen instance with its considered and excluded log. Tests: `tests/generation_routing_tests.rs`. Not ticked: nothing in the default generation path calls the entry, and no test routes a request end to end and generates on the chosen instance (the production generation fixtures are not driven through the routed instance). Remaining: a production caller that supplies FLOP quota and TTFT, and an end-to-end test that generates on the routed instance. 4.2 and 4.3 remain ticked on the contract tests.
- 5.1: `docs/owner-decisions.md` I4 defines the `interactive` and `batch` profiles by priority class, chunking, deferral and aging. It sets no chunk sizes and no priority values, so applying them to `ServingPolicy` would mean choosing numbers I4 leaves unset. Still open; the profile defaults and the open priority question are in the QoS section below. The priority, deadline, backpressure and cancellation enforcement is in the loop.
- 6.x: qualification, real hardware and rollout were not run.

The open item about a cancel variant is resolved in the next section.

## Implementation status (executor cancel outcome, QoS profiles)

`StepOutcome::Cancel(CancelReason)` (`serving_loop.rs`): an executor cancels a session directly. The loop records `Cancelled { reason }`, stops the session's future work, and releases its KV commitment as the other finishes do. A session in the step in flight keeps its commitment until that step completes, as with `cancel`. Like a failure, a cancel is accepted whether or not the step expected a token. The budget expiry on the production path now returns `Cancel(DeadlineExpired)`. The relabelling workaround is removed: the executor's `expired` set, `expired_sessions`, and the outcome override in `serve_on_production_model_with_clock`. The served outcomes are unchanged, and the existing budget tests pass without edits.

`QosProfile` (`serving_loop.rs`, opt-in, not a default): `Interactive` (the default) is priority class 1 with a prefill chunk of 256 tokens. `Batch` is priority class 0 with a chunk of 1024 tokens and aging of 32 steps. These are defaults, to be confirmed by campaign 6.4. They are counted in plan steps and tokens, and no wall-clock target is claimed. `QosProfile::policy` builds the policy and `QosProfile::request` builds the request. `Interactive` keeps the base policy's aging, since the brief sets none for it. A profile policy is still validated: a step budget under two of the profile's chunks is refused. `ServingSessionSpec::qos` (`None` by default) applies a profile to the batch in `serve_on_production_model_with_clock`. Every session of one batch must name the same profile, or none. Mixed batches are refused with `InvalidRequest`.

Priority direction (decided): the loop schedules the larger priority value first, and I4 makes `interactive` the highest class, so `Interactive` is class 1 and `Batch` is class 0. Batch aging raises a waiting batch session one level per 32 steps, so it never starves.

Evidence: loop tests `executor_cancel_records_its_reason_and_releases_the_slot`, `executor_cancel_on_a_partial_prefill_chunk_is_accepted_and_releases_the_slot`, `executor_cancel_keeps_a_later_in_flight_step_and_retires_only_its_own_slot` (depth two), `qos_profile_defaults_and_numbers_are_as_declared`, `batch_profile_policy_takes_1024_token_chunks_and_ages_every_32_steps`, `interactive_profile_policy_takes_256_token_chunks_and_keeps_the_base_aging`, `a_profile_policy_is_refused_when_the_step_budget_cannot_hold_two_chunks`. Production-path tests `serving_qos_profile_keeps_the_loops_tokens`, `serving_qos_profile_is_applied_to_the_policy_and_refused_when_it_cannot_hold`, `serving_refuses_a_batch_that_mixes_qos_profiles`.

Mutation checks (each run restored the file, and the restore was byte-compared): cancel recorded as `Stopped`, cancel ignored in decode, cancel ignored on a partial prefill, cancel refused on a non-emitting chunk, cancel reason replaced by `Requested`, batch priority 0, batch chunk 256, batch aging not applied, mixed profiles not refused, profile policy not applied to the batch, and budget expiry reported as `Stop`. Each was killed by the tests named above.

Not ticked, with reasons:
- 2.1: unchanged from the section above. The production path stays opt-in, and the default service path does not run through serving.
- 5.1: the profile builders and opt-in entry exist and are tested. It stays open for two reasons. The numbers are defaults that 6.4 must confirm. The qualification part is also open.

## Implementation status (routed-generation e2e, 2026-12-22)

A local Reference CPU end-to-end test now routes a request and generates on the chosen instance: `routed_request_generates_on_the_chosen_instance` in `magnetar-runtime/src/first_native_runtime/routing_e2e_tests.rs` (run: `cargo test -p magnetar-runtime --lib routed_request_generates_on_the_chosen_instance`). One shared Runtime holds two instances of the embedded Qwen fixture over a small real KV page pool (64 pages at the default page size, replaced before any cache exists). A real generation on the first instance, with its session left open, commits real KV pages to the shared pool; `Runtime::route_generation_instance` is then called with caller-injected `InstanceSignalOverrides` (FLOP quota and TTFT figures, which the Runtime does not hold). The test asserts the router chooses the unpressured second instance with considered costs read from real pool state (101 vs 100: one held page of 64 is 1 percent pressure on a FLOP cost of 100), that no instance is excluded under the injected figures and the TTFT objective, and that a generation driven on the chosen instance produces the reference greedy tokens. The spike behind it also confirmed a shared Runtime loads two fixture instances and generates on each with identical tokens, with no production change.

Proven: the opt-in routing entry reads real shared-Runtime KV state end to end, honors caller-injected FLOP/TTFT figures, and the chosen instance really generates the reference tokens. Not proven, and why 4.1 stays unticked: the injected figures are test fixtures, not measured telemetry; TTFT is counted in plan steps, not wall-clock time; the test drives the entry directly, the default generation path still does not call it, and no production caller supplies real FLOP/TTFT figures. Remaining for 4.1: a production caller that supplies FLOP quota and TTFT and routes in the default generation path. No other task box is changed by this note.

## Implementation status (sessions served as they arrive, 2026-12-30)

The serving path took a batch known in advance and returned once all of it was done, so no host could use it: its requests arrive while others run. `ProductionLoadedModel::serve` (`first_native_runtime/session_steps/arrivals.rs`) is the entry for that. It returns a `ProductionServing`, on which a host calls `submit`, `step` and `cancel`: a session joins at any step and leaves when it ends, and each step returns the sessions' stream events and their results. The scheduler and the executor are the ones the batch entry runs on, and the batch entry keeps its behaviour.

- A served session is prepared as `generate_streaming` prepares its request, and both select tokens with the same code (`StepSelector`, `inference_api/step_selection.rs`, taken out of the generation loop). Serving therefore carries sampling and its penalties and token lists, planned sampling, output constraints and a request-level KV precision, which it refused before. It still refuses speculation and adapter sets, and with `prefix_scope` an output constraint or a request-level KV precision, as `generate` does.
- A prompt of one chunk runs whole, through the loop's own prefill: a chunk would pad it to the chunk's length. A longer one runs in chunks only where `ProductionLoadedModel::splits_prompts` allows it. Recurrent state and copied history would take in the padding of the last chunk, so those models run each prompt in one step, and the policy's `max_step_tokens` has to hold it. A span needed the history-prefill contract, which only the Reference CPU is given, although it never used it: it now needs what the generation loop's own chunks need, a history kept in place and no tensor parallelism, so the optimized CPU Provider splits prompts too. Prefix reuse keeps its condition.
- A session whose prefill is refused for lack of memory beside others goes back to waiting, with nothing of it kept, until one of them ends (`StepOutcome::Defer`). It keeps its place: a session that came later does not pass it. Alone, it fails, as in the loop.
- A session that ends is released at once, and `ContinuousServingLoop::forget` drops what the scheduler kept of it. Dropping the `ProductionServing` cancels what is left.
- The wall-clock budget runs from the submission, so the wait for a turn counts. It is read before each chunk of a prompt too, since a chunk waits for the other sessions (`serving_budget_stops_between_two_chunks_of_a_prompt`).

What it is not: the sessions of one step run one after the other on the Device. A long answer or a long prompt no longer holds the others back, but the sessions together get no more tokens per second. A tensor batch of the decode steps is not written.

Evidence, on the Reference CPU with the registered Qwen fixture (`session_steps/tests/arrivals_tests.rs`): every answer equals `generate_streaming`'s for the same request, events, text and result included, and only names and durations are left out of the comparison. The tests cover sessions that arrive and leave, each carried setting, a long prompt beside a session that decodes, models that do not split prompts, cancellation while running and while waiting, a failing session, a request refused at once, the priority of an interactive session, a budget spent waiting, a scheduler that cannot go on, memory that holds one session at a time, and what stays allocated after the sessions. The scheduler's part is in `serving_loop/tests.rs`. Mutation checks: 18 deliberate faults in the scheduler, the executor and the entry are each caught by at least one of these tests.

Ticked: 1.1 and 1.3, on the profile recorded in `design.md`. Not ticked:

- 1.2: `B07` (`qualify-fusion-and-optimized-attention`), which E02 depends on, has not passed its exit gates.
- 2.1: no host calls `serve` yet. The service still answers one request of a model after the other.
- 5.1: the chunk and aging numbers are still to be confirmed by a campaign, and the profiles' policies now apply to a session's priority only: the chunk is the policy's, one for all the sessions served together.
