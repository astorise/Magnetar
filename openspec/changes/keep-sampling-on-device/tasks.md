## 1. Scope and compatibility

- [x] 1.1 Reconcile B10 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - Recorded 2026-12-18 against origin/main f3e9837a. Profile `keep-sampling-on-device/initial-reference-cpu`:
    - Target: Reference CPU in pure Rust, F32 logits, single Device (the planner's `ProviderSamplingCapability` is a resolved description, not a Device selection).
    - Opt-in and default-off: `DeviceSamplingOptIn::Off` by default; fallback default `FallbackPolicy::Reject`.
    - Supported processors (Reference executor and simulated Device): `BannedTokenMask`, `RepetitionPenalty`, `FrequencyPenalty`, `PresencePenalty`, `Temperature`, `TopK`, `TopP`, `MinP`, `StopTokenMask`. Any other kind is rejected with `NoReferenceImplementation`, whatever the Device supports.
    - Selection: greedy when `greedy`, `!sampling_enabled` or temperature 0 (lowest index among maxima); otherwise stochastic. The draw is the production draw: `stream_position(seed, step)` (one SplitMix64 step over `seed ^ step * golden`), then one more SplitMix64 step mapped to `[0, 1)` at `f32` precision, a stateless draw per step. The planner's stochastic selection calls the production `softmax` and `sample_index`, so both use one implementation.
    - Reused types: `LogitsProcessorKind`, `GenerationParameters`, `SamplingStopMetadata`. The existing `logit_bias` processor does not exist in the code, so it is not in the profile.
    - Reconciliation with the `sampling` spec: the planner preserves the request's processor order. The production sampler applies the canonical `processor_order`. `SamplingPlanRequest::from_generation_parameters` builds a request in that order (keeping only the processors the planner implements, and rejecting typical-p and allowed-token lists it cannot run). The planner's request-order constructor is unchanged. The existing `SamplingPolicy::allow_provider_assisted` (default true, governs the greedy Device step from the earlier change) is independent of the planner's opt-in, which is default off.
    - Resolved: the planner's stochastic draw is the production draw (see the selection bullet above). A Device plan and the Reference plan agree with `select_next_token` token by token for the same seed, step, logits and history (`canonical_request_matches_the_production_sampler_over_seeded_runs`, `sampling_draw_is_the_production_two_advance_f32_draw`, `stochastic_choice_on_an_exact_boundary_uses_the_f32_draw`).
    - Open parity gaps, not decided here: (a) min-p. The planner runs `MinP`, but `select_next_token` rejects min-p with `MinPUnsupported` (pinned by `production_rejects_min_p_so_min_p_has_no_production_parity`), so min-p has no production counterpart to match. (b) Stop masking. The planner masks EOS and stop tokens by `generated_count`, and also masks EOS. The production sampler masks only stop tokens, by `step_index`. These agree only when no EOS id is set and the two counters are equal. Neither gap is exercised by the parity tests.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Open. `docs/owner-decisions.md` has no B10-specific decision. Hardware, checkpoint, thresholds and budgets are not decided, and this environment has no Device hardware.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.
  - Open. No WIT change was made. The planner is a Runtime-internal Rust API. Whether Device execution needs a versioned WIT operator depends on the Provider hook, which is not designed yet.

## 2. B10 Device resident logits and sampling

- [ ] 2.1 Implement B10: Provider-assisted sampling SHALL keep supported logits processing and token selection on Device, preserve ordered processors, RNG and stop semantics, and transfer only policy-required outputs.
  - Partly implemented, not wired. `magnetar-runtime/src/sampling_plan.rs` provides the planner (`plan_sampling`), the Reference executor (`ReferencePlan::decide`) and a simulated Device executor (`DevicePlan::decide`, one token record transferred per step). Both share the production draw and selection with `sampling.rs`. `generation.rs` is unchanged, and no real Device executes processors. Open until the Provider execution hook and the wiring below exist.
- [ ] 2.2 Add the positive conformance case: when a seeded multi-step generation uses device sampling, verify token decisions and quality satisfy the reference profile and traces show no full-logit host round trip in decode.
  - Partly verified, open. Verified in the simulated Device: token-by-token equality over seeded 48-step generations (`device_matches_reference_token_by_token_over_a_seeded_generation`), bitwise per-processor equality including ties, and one transferred value per step. Open: quality on a real checkpoint against the reference profile, and decode traces from real hardware.
- [x] 2.3 Add the failure/isolation case: when a requested processor is unsupported on Device, verify the planner explicitly uses an allowed reference path or rejects before starting the request.
  - Verified in the planner tests: `unsupported_processor_is_rejected_before_the_request_starts`, `allowed_fallback_runs_reference_and_records_the_reason`, `stochastic_selection_unsupported_rejects_or_falls_back_by_policy`, `processor_without_reference_implementation_is_rejected_even_when_opted_out`. Six mutations each failed the intended tests (recorded in the commit message).

### Hook still needed to wire the planner into generation (not implemented)

1. In the generation loop, call `plan_sampling` once per request, before the first step, with the request's processors, parameters, seed and stop metadata, and the Device capability resolved by Runtime Resolution. Store the `SamplingPlan` with the request state. A `Reject` error fails the request before it starts.
2. For `SamplingPlan::Reference`, keep the existing `select_next_token` path and record the `ReferenceReason` in diagnostics. Existing behaviour does not change while the opt-in is off.
3. For `SamplingPlan::Device`, add a Provider execution call (an extension of `ProviderExecutionApi`, in the same style as `select_greedy_column`) that takes the logits resource and row, the ordered processor list with parameters, the seed, the step index and the stop metadata, and returns the token and stop kind only. This is a Provider-side mechanism, so the trait change lives in `magnetar-provider-api`, and any WIT change is task 1.3.
4. Build the request with `SamplingPlanRequest::from_generation_parameters` so that the planner uses the production processor order. The draw is already aligned (see 1.1). The min-p and stop-mask gaps in 1.1 must be resolved before a request that uses them can take the Device path.

## 3. Qualification, rollout and documentation

- [ ] 3.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
  - Open in full. Done in this change: fmt, layering-check, both `magnetar-runtime` checks, workspace clippy with `-D warnings`, workspace tests. Not done: conformance in the affected extension repositories, and the baseline F32 gate on real Devices.
- [ ] 3.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
  - Open. No WIT change. The wasm32 check passes. Windows, macOS and ARM are not tested here.
- [ ] 3.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
  - Open. The planner holds no leases and no Device state, so these paths do not exist yet.
- [ ] 3.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
  - Open. No appropriate hardware is available here. Nothing is measured, and nothing is marked passed.
- [ ] 3.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
  - Open. No dependency or native artifact changed (Cargo.toml and Cargo.lock untouched).
- [ ] 3.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
  - Open. The disable control and the fallback exist in the planner (opt-in off, `AllowReference`), but no production path uses them yet.
- [ ] 3.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.
  - Open. The roadmap is not updated, because the gates are not passed.
