## 1. Scope and compatibility

- [x] 1.1 Reconcile A01, A02, A03, A04, A07, A08 with the existing contracts linked in proposal.md and record the exact initial supported profile. Initial profile recorded in design.md ("Initial implemented profile").
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Note (2026-12-22, audit finding #432): the cross-format profile `q8_0-gguf-vs-hf-bf16-v1` and its `max_abs_logit_difference: 0.5` in `integration-tests/production-loading/src/tests_deepseek_v2_real_checkpoint.rs` are PROVISIONAL screening only, not a qualification threshold. The 0.5 is anchored to the single measurement of run 50766931858 (max |logit difference| 3.806e-1; tightened from a 1.0 placeholder, git 615c9902 then a5ecb76f); no owner decision A3-A6 ratified it, and a passing run ticks no task. Task 1.2 remains open (7.1 to 7.3 deliver the comparison, not this profile's qualification), and the owner-decision A3 gates (identical greedy tokens over 128 new tokens and the pinned-perplexity delta) and the A08 downstream-quality and lifecycle gates remain open.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation. No WIT change: the harness only observes the existing streaming boundary.

## 2. A01 Real checkpoint performance harness

- [x] 2.1 Implement A01: The qualification harness SHALL execute pinned Qwen2.5-0.5B-Instruct multi-step generation and record TTFT, TPOT, throughput, p50/p95 latency, RSS/VRAM, utilization, I/O bytes, context and batch sizes. Implemented by `tools/inference-qualification` and `integration-tests/production-loading/src/tests_real_checkpoint_qualification.rs`; device memory is recorded as not-measured until a Provider exposes device-memory telemetry.
- [x] 2.2 Add the positive conformance case: when a real checkpoint completes prefill and multiple decode steps, verify the report contains measured phase timings, token counts and resource peaks tied to the run.
- [x] 2.3 Add the failure/isolation case: when only synthetic fixture execution is available, verify the run is labeled fixture-only and cannot qualify production performance.

## 3. A02 Numerical and lifecycle reference corpus

- [x] 3.1 Implement A02: The harness SHALL maintain checkpoint-bound token/logit references, per-dtype tolerances, and streaming, resume and cancellation checks against Reference CPU and each qualified Provider. Implemented by `tools/inference-qualification::numerics`, `ProductionLoadedModel::generate_streaming_with_logits` and `integration-tests/production-loading/src/tests_real_checkpoint_numerics.rs`, against the checked-in Reference CPU corpus.
- [x] 3.2 Add the positive conformance case: when CPU and CUDA execute the same pinned checkpoint and token inputs, verify logits and tokens are compared under the declared numerical profile and lifecycle events are checked. GPU run 41008921749 (RTX 3060): CUDA tokens identical to the independent corpus, max |logit difference| 6.6e-5; streaming, cancellation and resume checks pass.
- [x] 3.3 Add the failure/isolation case: when logits exceed the declared tolerance despite identical decoded text, verify qualification fails and preserves the differential evidence.

## 4. A03 Hardware capability evidence

- [ ] 4.1 Implement A03: The qualification matrix SHALL distinguish AVX2, AVX-512, NEON, CUDA SM, graph capture, FP16/BF16, bandwidth, HIP and WGPU support using discovered hardware and executed tests.
- [ ] 4.2 Add the positive conformance case: when a target machine completes capability probes and real compute tests, verify the report names the tested Device and separates discovery, compute and production validation.
- [x] 4.3 Add the failure/isolation case: when required hardware is absent, verify the target is explicitly skipped with a reason and no production capability is claimed.

## 5. A04 Repeatable cold and warm campaigns

- [x] 5.1 Implement A04: Campaigns SHALL separate cold and warm runs, control ordering and interference, perform at least five post-warmup repetitions when reasonably affordable, and report median, dispersion and uncertainty keyed by code, model, Provider and driver identities.
- [x] 5.2 Add the positive conformance case: when repeated runs of an identical profile finish, verify raw samples and aggregate statistics are retained with the warmup and ordering protocol.
- [x] 5.3 Add the failure/isolation case: when five repetitions are unaffordable or results overlap measurement noise, verify the exception and uncertainty are recorded and no unsupported speedup is promoted.

## 6. A07 Fixed budget memory campaigns

- [ ] 6.1 Implement A07: Qualification SHALL compare memory-ladder and fixed-budget split profiles with enforced budgets, OOM injection and CPU/GPU saturation, accounting for weights, KV, workspace and capture/prefetch overhead.
- [ ] 6.2 Add the positive conformance case: when two residency strategies execute under the same total budget, verify reports compare throughput and tail latency alongside actual memory and I/O usage.
- [ ] 6.3 Add the failure/isolation case: when a strategy exceeds the admitted budget or exhausts capacity, verify the run reports structured OOM/admission failure rather than an invalid speedup.

## 7. A08 Downstream quality qualification

- [x] 7.1 Implement A08: Numerical qualification SHALL include pinned perplexity or targeted task/conformance datasets and explicit acceptance thresholds in addition to token identity. Implemented by `tools/inference-qualification::quality` with the pinned corpus `quality-corpus-v1.txt` and A3's bounds, and used by `integration-tests/production-loading/src/tests_kv_precision_quality.rs`; see design.md, "Downstream quality (A08)". What is proven here is the harness, on the synthetic bundle: its first real-checkpoint evidence is task 7.2.
- [x] 7.2 Add the positive conformance case: when a lower-precision or alternative model path is evaluated, verify logit errors and downstream quality deltas are compared with the declared baseline and dataset revisions. `a_lower_precision_path_is_compared_with_its_baseline_and_dataset` and, on a loaded model, `fixture_kv_quality_is_held_to_its_profile`; on a real checkpoint with the pinned corpus, run 51453753006 compares six KV precisions of Qwen2.5 0.5B with f32 and refuses two (`quantize-kv-history`, "K and V in their own precision").
- [x] 7.3 Add the failure/isolation case: when text looks plausible but the quality threshold is breached, verify the profile fails qualification and retains its higher-precision fallback. `identical_tokens_do_not_hide_a_breached_quality_threshold`; on a loaded model, `fixture_kv_quality_is_held_to_its_profile` breaches a tighter threshold with identical tokens and then runs the retained f32 path, bit for bit.
- [x] 7.4 Settle the CUDA Provider's default for the decode-step matmuls over packed weights. Int8 activations were the default and break A3's rule for one: they change the greedy tokens of 18 to 28 texts of 48 on three GGUF checkpoints, where `f32` activations change none (run 51680853135, design.md, "Evidence: GGUF weights read packed"). The owner decided on 2026-12-25 (`docs/owner-decisions.md`, J1 and J2): `f32` is the default for the formats that have Kernels for it and int8 an option. `Q4_0`, `Q4Zp`, `IQ4_NL` and `IQ4_XS` got `f32` Kernels for it. The expert arena, `Q2_K`, `Q3_K` and the IQ2 and IQ3 formats run on int8 activations only: J2 records them as an exception, and 7.5 measures them.
- [ ] 7.5 Measure what int8 activations cost the formats that have no other Kernel on CUDA (`Q2_K`, `Q3_K`, the IQ2 and IQ3 formats, and the expert arena): perplexity and greedy tokens against the same weights with `f32` activations or dequantized, held to A3's 2 % for an option. Write `f32` Kernels for the ones that exceed it.
  - Judged by: the perplexity change against the same weights with `f32` activations or dequantized, at most 2 % (A3's opt-in bound). A change above 2 % ends the exception for that format and its `f32` Kernel is written; within 2 % the exception stands.
  - Texts: the 48 texts of `quality-corpus-v1`, 512 tokens each, 128 greedy tokens, as in run 51680853135 (`design.md`, "Evidence: GGUF weights read packed").
  - Checkpoints: open. This change names none for these formats; the packed-weights run used Qwen2.5 0.5B `Q8_0` and 1.5B `Q4_K_M` and `Q5_K_M`, none of which is int8-only.
  - Open: whether greedy tokens also gate the exception. A3's same-token rule is for a default, and J2 keeps int8 as the default for these formats under an exception.
- [ ] 7.6 Bring the `f32` decode-step Kernels of `Q4_K`, `Q5_K` and `IQ4` closer to their int8 ones, with the same tokens as the dequantized weights. On run 51728366714 they cost 41 % more time per token in `Q4_K_M` and 91 % more in `IQ4_XS` (Mistral-7B, `docs/owner-decisions.md`, J2).
- [ ] 7.7 Decide the default of the optimized CPU Provider's int8 activations (`MAGNETAR_CPU_INT8_ACTIVATIONS`, which rounds by default) and measure it against A3's rule. J2 does not cover it (`docs/owner-decisions.md`, J2).

## 8. Qualification, rollout and documentation

- [x] 8.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.1). Carried there, not verified in this repository.
- [x] 8.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.2). Carried there, not verified in this repository.
- [x] 8.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.3). Carried there, not verified in this repository.
- [x] 8.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.4). Carried there, not verified in this repository.
- [x] 8.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.5). Carried there, not verified in this repository.
- [x] 8.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.6). Carried there, not verified in this repository.
- [x] 8.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.21.7). Carried there, not verified in this repository.
