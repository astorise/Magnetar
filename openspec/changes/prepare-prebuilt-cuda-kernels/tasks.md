Status: **In progress (RFC lot 1).** The CUDA Provider prepares external CUBINs
and the Runtime serves them when pinned. The default configuration prepares
none.

## 1. Contracts

- [x] 1.1 `magnetar-kernel`: `KernelPreparationCapability`, `KernelPreparationRequest`, `PreparedKernelHandle`, `KernelPreparationError` (incompatible target, missing symbol, invalid launch descriptor, resource limit, in use, Provider failure).
- [x] 1.2 `magnetar-provider-api`: `Provider::kernel_preparation_api()` defaulting to `None`; `ProviderKernelPreparationApi` (`capability`, `prepare`, `release`).
- [x] 1.3 `magnetar:cuda-launch@1`: parsing into `LaunchDescriptor` and validation against the semantic binding, the specialization and Device limits (design D2), with structured errors.

## 2. Runtime

- [ ] 2.1 After lot 0 eligibility, request preparation on the Runtime-selected Device. Register the returned advertisement under Provider authority, bound to the bundle identity, as generation 1. Record the stages prepared and ready.
  Open: the Runtime does not choose the Device, and nothing records ready, which needs the benchmark evidence of lot 2. What is done is 2.4.
- [x] 2.2 The explicit pin `(operator, bundle identity)` from policy configuration: refused when ineligible, recorded in dispatch observations.
  Tests: `only_a_pin_changes_what_dispatches`, `a_pin_to_a_refused_bundle_records_why`, `re_evaluation_revokes_a_kernel_the_store_no_longer_trusts`. A refused pin is listed by `Runtime::kernel_pin_refusals`.
- [x] 2.3 Preparation and release stay off the token path (asserted by a test that runs a decode while preparation is pending).
  Test: `a_turn_decodes_while_a_preparation_is_blocked`, with a scripted Provider.
- [x] 2.4 The part of 2.1 that lot 1 delivers: after lot 0 eligibility, request preparation on the Device that the delivery request names, checked against the Runtime's registry. Register the returned advertisement under Provider authority, bound to the bundle identity, as generation 1. Record the stage prepared.
  Tests: `an_eligible_bundle_is_prepared_and_registered_beside_the_built_in`, `the_device_the_request_names_is_the_one_served`, `an_advertisement_claiming_something_else_is_released`.

## 3. CUDA Provider

- [x] 3.1 `nvidia:cubin` preparation: architecture check against the compute capability, in-memory module load, entry resolution, launch-descriptor checks against Device limits.
- [x] 3.2 Generic launch from a descriptor on the Provider stream, with device-resident inputs and outputs.
- [x] 3.3 Step capture references to prepared kernels; `release` returns in use while referenced; a module's last reference is dropped on release, on a refused preparation, or when the executor is dropped.
  Unticked 2026-12-25 (tech-lead review of #628, issue #667 task 1): no test fails if a prepared module stays loaded after `release` or shutdown; the Provider tests check `InUse` and a successful release only. Tick it again with a test that reads a counter of loaded modules on the executor after `release` and after shutdown.
  Ticked again 2026-12-28: `a_module_is_unloaded_by_release_a_refusal_or_the_executor_on_real_hardware` ([CUDA Provider PR 137](https://github.com/astorise/Magnetar-provider-CUDA/pull/137), in the pinned commit) reads the module's `Arc` strong count: 1 while a capture holds the kernel, where `release` returns in use; 0 after a refused second preparation (that copy only), after `release`, and after the executor is dropped with a kernel still prepared. Passed on an RTX 3060 (run 51811342897, 304 passed).
  Reworded 2026-12-28 (issue #753): the box now says what the test checks. The test reads the strong count, not a loaded-module counter; it returns early without a Device, so the Device run is its only evidence; it drops the executor and calls no shutdown, so 3.3 does not claim one.
- [x] 3.4 Built-in advertisements unchanged; a revoked or failed prepared kernel leaves the built-in one selected.

Evidence for 3.1, 3.2 and 3.4, and for the tested part of 3.3: `src/executor/prepared/tests.rs` of [CUDA Provider PR 130](https://github.com/astorise/Magnetar-provider-CUDA/pull/130), whose Device tests passed on an RTX 3060 (run 51744914489, 295 passed):
  - 3.1: `refused_preparations_leave_the_built_in_serving_on_real_hardware`;
  - 3.2: `prepared_kernels_match_the_reference_cpu_on_real_hardware`;
  - 3.3: `a_capture_keeps_its_prepared_kernel_and_replays_it_on_real_hardware`;
  - 3.4: the test of 3.1 for a refusal; for a revocation, `external_kernel_serves_a_real_checkpoint`, which revokes the kernel in the middle of a request and gets the same tokens.

## 4. Fixture and CI

- [x] 4.1 `tools/kernel-bundle-fixture`: compile checked-in `silu_mul.cu` and `rmsnorm.cu` with NVRTC to an `sm_86` CUBIN; write a Kernel Exchange Bundle with the launch extension; sign the manifest digest with an ephemeral job key.
  Test: `nvrtc_compiles_each_fixture_into_a_bundle`. It skips on a machine without NVRTC, and fails there when `MAGNETAR_REQUIRE_CUDA=1`.
- [x] 4.2 A GPU job (`gpu-runner-smoke.yml`):
  - build the fixtures;
  - configure a test trust store and permission set limited to the job key and `nvidia:cubin` on the CUDA Provider;
  - ingest, qualify, prepare, pin, run.
  The `external-kernel` group runs `external_kernel_serves_a_real_checkpoint`. Run 51735359432 (2026-12-25, one RTX 3060, `sm_86`): passed, with the CUDA Provider at `6147ba52`. Run 51790115513 (same day and Device): passed again with the Provider at `d4d393d8`, the kernel read from a `kernel-package` Component. Same errors, tokens and peak memory; TPOT p50 4.24 ms built-in, 4.28 ms external.

## 5. Tests and qualification

- [x] 5.1 Contract tests: no capability; ineligible artifact; missing symbol; an unknown parameter kind; an index past the binding; a block over the limit; a mismatched architecture; release while captured.
  In this repository:
  - no capability: `a_provider_without_the_capability_prepares_nothing`;
  - ineligible artifact: `an_untrusted_bundle_is_refused`, `a_revoked_manifest_key_or_blob_is_refused`, `a_publisher_without_permission_is_refused`, `missing_and_stale_evidence_are_refused`;
  - unknown parameter kind: `rejects_unknown_parameter_kinds_and_extra_keys`;
  - index past the binding: `rejects_input_output_and_dimension_indices_outside_contract`;
  - block over the limit: `rejects_block_grid_shared_memory_and_arithmetic_overflow`;
  - mismatched architecture: `a_bundle_for_another_architecture_is_refused`, `target_check_binds_device_format_architecture_and_staged_bytes`;
  - release while captured, Runtime side: `a_refused_release_is_reported_and_tried_again`, `a_revocation_drops_every_captured_step`, `a_pin_swap_drops_the_captured_steps_of_the_old_pins` (both in `magnetar-runtime/src/first_native_runtime/engine/tests/step_tests.rs`).

  In the CUDA Provider (`src/executor/prepared/tests.rs`):
  - missing symbol, block over the limit, mismatched architecture: `refused_preparations_leave_the_built_in_serving_on_real_hardware` (Device), `driver_refusals_map_to_preparation_errors`;
  - index past the binding: `a_hand_built_descriptor_is_checked_again`;
  - release while captured: `a_capture_keeps_its_prepared_kernel_and_replays_it_on_real_hardware` (Device), `a_referenced_or_unknown_kernel_is_not_released`.
- [x] 5.2 Differential qualification on the GPU against the Reference CPU kernel, over the specialization's shapes with tails, before preparation is offered to selection.
  The bench in `tools/kernel-bundle-fixture/src/bench.rs`, within 1e-5 for `silu-mul` and 1e-4 for `rmsnorm`, absolute and relative. Run 51735359432, each kernel over eight shapes from `[1, 1]` to the served one:
  - `silu-mul`: 4.8e-7 absolute and 1.8e-7 relative at most;
  - `rmsnorm` (the scale-less kernel): 6.0e-7 absolute and 3.5e-7 relative at most;

  That `rmsnorm` had no weight. The one the fixture ships now multiplies by it: 1.4e-6 absolute and 3.7e-7 relative at most, over its eight shapes from `[1, 1]` to `[1, 896]` (run 52244288748, job 161560644969, log line `[qualification] RmsNorm on sm_86`: max absolute 1.43e-6, max relative 3.67e-7, tolerance 1e-4).
- [x] 5.3 Real checkpoint (Qwen2.5-0.5B, CUDA Provider, greedy):
  - built-in versus pinned external `silu-mul`, then `rmsnorm`, on the same job;
  - identical tokens;
  - TTFT, TPOT, p50/p95, peak device memory, preparation time and the first launch recorded in this file.
  `external_kernel_serves_a_real_checkpoint` covers `silu-mul`, with the `gated-matmul` fusion off in both arms so that the operator is dispatched. Run 51735359432, a 5-token prompt, 32 tokens, five requests an arm after warm-up:

  | | built-in | external |
  |---|---|---|
  | TTFT p50 / p95 | 11.2 / 11.9 ms | 11.4 / 11.7 ms |
  | TPOT p50 / p95 | 4.24 / 4.27 ms | 4.27 / 4.32 ms |
  | between tokens p50 / p95 | 4.22 / 4.42 ms | 4.24 / 4.46 ms |
  | peak Device memory | 1239.1 MiB | 1239.1 MiB |

  The tokens are the same, in the request revoked mid-generation too. Delivery takes 0.61 ms, preparation included; preparation alone 0.11 ms and the first launch 0.023 ms for `silu-mul` (0.15 and 0.023 ms for `rmsnorm`). The external kernel computes what the built-in one does, so the same speed is the expected result: the run shows that the delivery path costs nothing per token within the noise of 5 requests (TPOT p50 4.24 against 4.27 ms, inside the p95 spread of 4.27 to 4.32 ms).

  Then `rmsnorm`, whose nodes bind a weight (`bound_inputs`), with the CUDA Provider at `e445741e`, which prepares that form. Run 52244288748, the same prompt and counts, the three arms on one job:

  | | built-in | external `silu-mul` | external `silu-mul` and `rmsnorm` |
  |---|---|---|---|
  | TTFT p50 / p95 | 11.2 / 11.3 ms | 11.4 / 11.6 ms | 11.5 / 11.8 ms |
  | TPOT p50 / p95 | 4.28 / 4.30 ms | 4.29 / 4.32 ms | 4.41 / 4.43 ms |
  | between tokens p50 / p95 | 4.23 / 4.45 ms | 4.25 / 4.48 ms | 4.39 / 4.53 ms |
  | peak Device memory | 1239.1 MiB | 1239.1 MiB | 1239.1 MiB |

  The tokens are the same in the three arms, and in the request whose two kernels are revoked halfway. `rmsnorm` is prepared in 0.16 ms, first launched in 0.023 ms, and delivered in 2.61 ms (`silu-mul`: 0.11, 0.024 and 2.15 ms).

  Delivery of `rmsnorm` (2.61 ms) is the wall time of one `deliver_kernel` call in `tests_external_kernel.rs`, which reads the source, checks trust, signature and evidence, then prepares and registers the kernel. The 0.16 ms preparation and the 0.023 ms first launch come from the separate qualification bench, not from that call, so the remaining 2.4 ms is not explained by this run.

  Open question: the 2.4 ms of `rmsnorm` delivery is not explained, and no cause is recorded. The `silu-mul` delivery (2.15 ms, against 0.11 and 0.024 ms of preparation and first launch) leaves about 2.0 ms unexplained as well, and the `rmsnorm` delivery is 0.46 ms slower than it.

  Issue #753 (investigated on 2026-12-30, not closed): the suspected cause of the 2.0-2.4 ms is that `release_unused_kernels()` drains inside the timed region of `ProductionLoadedModel::deliver_kernel` (`production.rs:2185`, added by commit `7b1c6552` on 2026-12-25), so one delivery would also pay the previous arm's CUDA graph captures (cuGraphDestroy + cudaFree). The evidence is correlational, not a measurement of the drain: run 51735359432, before `7b1c6552`, measured the `silu-mul` delivery at 0.61 ms; run 52244288748, after it, measured 2.15 ms. The drain itself was not timed: the described steps sum to about 0.4-0.8 ms and the balance is attributed to the drain by subtraction, not measured. The `rmsnorm`-`silu-mul` gap (+0.46 ms) is likewise attributed, not measured (a heavier drain and a larger archive, 11776 vs 8192 B, are the hypothesis). The confirmation measures proposed at investigation time (timing `release_unused_kernels()` alone, swap/replay/graph-cache counters) were not run.

  Bound: no TTFT, TPOT or memory bound is asserted (tech-lead decision): timings on the shared runner vary from run to run, so the figures are recorded as evidence only. No test asserts a TTFT, TPOT or memory figure, and the tables are copied by hand from the run, so CI does not catch a regression in them.

  Peak Device memory (`LowWater` in `tests_external_kernel.rs`) is the largest fall of the Provider's free-memory figure below its reading before the model load, taken as the lowest reading of each arm: one at the arm's start, after the delivery, and one after each streamed token (about 32 a run). The figure is the driver's free memory plus the pool's idle memory and the expert cache's (`src/executor.rs` at `e445741e`). So it is sampled per token, not continuously, and a dip between two readings is not seen. The three arms read 1239.1 MiB because each arm's lowest reading is the same. The measure does not resolve one module: the third arm's extra module is loaded in its delivery, before that arm's first reading, and the test does not measure that module's size, so it is not known whether its memory is in the figure.

  The external `rmsnorm` adds 0.12 ms a token to the external `silu-mul` arm (TPOT p50 4.29 to 4.41 ms) and 0.13 ms to the built-in arm (4.28 ms), outside the spread of the runs: about 2.5 µs for each of the 49 norms. It sums in the built-in kernel's order and writes the same expression, but takes its block size and its shared memory at launch, where the built-in kernel has them as constants. The run does not separate the two. This is the fixture's kernel, not a cost of the delivery path: `silu-mul` goes through the same path at the built-in speed.
- [x] 5.4 `cargo fmt`, `clippy -D warnings`, tests of both workspaces and the CUDA Provider's. In the `quality` checks a merge requires, and in the CUDA Provider's CI.

## 6. Documentation

- [x] 6.1 `docs/architecture/kernel-artifact-sources.md`: preparation, the launch descriptor, the experiment's evidence.
- [x] 6.2 The CUDA Provider README: precompiled kernel preparation, its limits (CUBIN only, declarative launches) and the execution permission it requires. See [CUDA Provider PR 93](https://github.com/astorise/Magnetar-provider-CUDA/pull/93).
- [x] 6.3 RFC acceptance criteria 4, 5 and 9 (section 13), checked against the recorded evidence. Met for `silu-mul`; the RFC's follow-up of lot 1 cites the runs.

## 7. Inherited items

- [ ] 7.1 The absorbed latent decode's TPOT at least the expanded form's after a short prompt (inherited from `cache-latent-attention-history` 5.3, closed there on 2026-11-25 with the gap accepted). Run 44195880740: 13.02 ms with the f32 latent history and 13.45 ms with the tq4 one, against 12.25 ms expanded; of the 13 ms per step, the replay takes 7.1 ms and the logits' materialization 4.9 ms. A candidate workload for the first kernel this change prepares: measure it before and after on the GPU runner. Baseline decision (2026-12-30, owner): the before/after measure takes the current runner state as its baseline, not the November figures. Since nightly 47513835524 (2026-12-05) the DeepSeek step capture is broken (10 "captured step failed" a run, CaptureUnsupported on the expanding latent keys; TPOT about 101-114 ms, TTFT about 2.3-2.7 s), so the healthy November baseline no longer describes what the runner measures: nightly 45012654715 (2026-11-22) gave f32 12.66 ms and tq4 12.76 ms (replay 6.90 ms and materialization 4.79 ms a step), against 12.24 ms expanded on nightly 44072891633 (2026-11-17), the figure cited above as 12.25 ms. Two regressions stand in between: 2026-11-25 (12.7 to 34.8 ms, rmsnorm outside the replay) and 2026-12-05 (35.6 to about 101 ms, capture broken).
