## Why

The owner ratified decisions I8 (half precision for the weights and the KV history), J2 (`f32` activations by default for packed weights on CUDA, int8 as an option) and K1 on 2026-12-29, without new evidence. The evidence behind them is narrow: the packed-weights comparison was run on one card (an RTX 3060) and on the Qwen2.5 family, and no test holds a half-precision weight and a packed weight in one model. This change closes those gaps, so the decisions rest on measurements and tests and can be reopened by them.

## What Changes

- A real-Provider test holds a half-precision weight and a packed weight in one model and generates from it (box 5 of #579).
- The packed-weights quality suite, `f32` against int8 activations, runs on the checkpoints the GPU workflow can load beyond Qwen2.5 0.5B `Q8_0`: Qwen2.5 1.5B `Q4_K_M` and `Q5_K_M` at longer contexts, Gemma 4 E2B `q4_0` as a second family, and Mistral 7B `Q4_K_M`, which does not fit dequantized and so needs a stated reference.
- A test that fails when the `q4_0` V-history decode is broken, and a GPU run with perplexity and greedy tokens against an `f32` history (boxes 6 and 1 of #580).
- A measurement of what the `f32` default costs per format, and the list of formats that still have only int8 Kernels, with an experiment per candidate recovery. A candidate must keep the greedy tokens of the `f32` path.

Status: **Proposed implementation; production status requires the qualification gates below.** All tasks are future work. Nothing of the archived `execute-native-half-precision` is ticked, moved or archived by this change.

## Capabilities

### New Capabilities

- `reduced-precision-qualification`: what must be shown before the half-precision scope and the packed-activation default are widened or kept: a mixed-storage model, the per-checkpoint rule, the V-decode check, and the reference for a checkpoint that does not fit dequantized.

### Modified Capabilities

None. The requirements of `native-half-precision-execution`, `direct-quantized-execution` and `quantized-kv-history` do not change; this change adds evidence requirements.

## Impact

Owning layer: Provider execution (CUDA Provider) and the Magnetar quality suites in `integration-tests/production-loading`. Implementation lives mostly in `astorise/Magnetar-provider-CUDA` (an OpenSpec change of its own for any Kernel) and in the Magnetar workflows `turboquant-kv-gains.yml` and `gpu-runner-smoke.yml`. No WIT contract changes. No new authority: GPU runs go through the existing CI runner, one at a time, and downloads are the pinned checkpoints the workflow already lists.

Non-goals: new Kernels in this repository, changing a default before the measurement says so, other Providers (ROCm, Metal, OpenVINO), and activations in half precision (decision I8 keeps them `f32`).

## Dependencies

- [`execute-native-half-precision`](../archive/2026-12-28-execute-native-half-precision/proposal.md): archived with tasks 2.1, 2.4, 3.1, 3.2, 3.3 and 4.1 to 4.7 open.
- [`qualify-real-checkpoint-performance`](../qualify-real-checkpoint-performance/proposal.md): task 7.4, which settled the default, and its design table of the 48-text run.
- `docs/owner-decisions.md`: I8, J1, J2, K1, ratified on 2026-12-29.
- Issues [#579](https://github.com/astorise/Magnetar/issues/579) (box 5), [#580](https://github.com/astorise/Magnetar/issues/580) (boxes 1 and 6) and [#577](https://github.com/astorise/Magnetar/issues/577) (box 3).
