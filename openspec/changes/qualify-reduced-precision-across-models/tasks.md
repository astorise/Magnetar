## 1. Scope and constraints

- [ ] 1.1 Record in `design.md` the exact initial profile: the checkpoints, contexts and the card of each task below, and that no task of the archived `execute-native-half-precision` is ticked, moved or archived by this change.
- [x] 1.2 Decide the reference for a checkpoint that does not fit dequantized (Mistral 7B `Q4_K_M`) and show, on the checkpoints that fit, that the packed `f32` path equals the dequantized reference on every text; record both in `design.md`.
  - Note (2026-12-29): the suite takes the packed `f32` path as the reference with `MAGNETAR_PACKED_QUALITY_REFERENCE=packed` (workflow input `packed_reference`); the default is unchanged. Tests: `a_packed_reference_runs_no_dequantized_path_and_starts_with_the_default`, `a_misspelt_reference_is_refused_and_not_run_as_the_default` (`integration-tests/production-loading/src/tests_packed_weights_quality.rs`). Ticked once `design.md` recorded both (decision 1 and "Measurements"): the packed `f32` path gave the same 128 greedy tokens as the dequantized weights on 8 of 8 texts in each of the four runs of task 3.1 and in run 52501312286, with a mean logit error of about 6e-6 and a largest of 2.6e-4.

## 2. Half-precision and packed weights in one model

- [x] 2.1 Choose the checkpoint and the two weights (one held in half precision, one packed), name the Provider that executes both, and record why in `design.md`.
- [x] 2.2 Add a real-Provider test that generates greedy tokens from that model and compares tokens and logits with the reference; the test fails when either weight is read in the wrong format (box 5 of #579). Run it on CI and cite the run.
  - Re-scoped 2026-12-30: the Provider that executes both on CI without a GPU is the optimized CPU Provider (`design.md`, "Half-held and packed weights in one model"), so the run to cite is the CI of the pull request that adds the test; the run on the GPU CI is task 2.4. Tests: `a_half_held_weight_and_a_packed_weight_give_the_reference_tokens_and_logits`, `a_weight_with_one_value_f16_cannot_hold_is_held_as_f32`, `a_misread_of_either_weight_moves_the_logits_by_more_than_the_limit`. Ticked on the run of the pull request that added them: [52675830705](https://github.com/astorise/Magnetar/actions/runs/52675830705) (`Quality`, job `quality / submodule workspace tests`, head `44cdc844`, merged as `d30241a4`), where the four tests passed. The largest logit difference from the Reference CPU was 1.6e-6 against a limit of 1e-4.
- [x] 2.3 Add the case where the Provider declines a format: the report names the weight and the fallback, and the run does not count as packed.
  - Test `a_provider_that_declines_a_format_is_reported_with_the_weight_and_its_fallback`: the optimized CPU Provider declining packed weights, and the Reference CPU Provider, each report `mlp.down_proj` as dequantized from Q8_0 (declined by the Provider), hold it as `f32`, give the Reference's tokens, and do not count as packed. Ticked on the same run, 52675830705, where `a_provider_that_declines_a_format_is_reported_with_the_weight_and_its_fallback` passed.
- [x] 2.4 Run the same model on the CUDA Provider on the GPU CI, with the same assertions on the form and the bytes held of each weight, and cite the run.
  - Test `mixed_weight_storage_on_cuda`, run on the GPU CI with the `mixed_weights` input: [run 52680572003](https://github.com/astorise/Magnetar/actions/runs/52680572003) (RTX 3060, head `bc4bf6da`; the pull request that added it adds only this text). The form is the CPU Provider's (down packed, the run counts as packed); the CUDA Provider holds the gate in 131,076 bytes, the up in 262,144 and the down in 73,732; the tokens are the Reference CPU's and the largest logit difference is 1.2e-6. No mutation was run on the GPU (`design.md`).

## 3. Packed activations across checkpoints and lengths

- [x] 3.1 Run the packed-weights suite on Qwen2.5 1.5B `Q4_K_M` and `Q5_K_M` at 2048 and 4096 tokens (`MAGNETAR_KV_QUALITY_CASES`), one GPU run at a time, and cite each run.
  - Runs (2026-12-29, RTX 3060, 8 texts each, all green): 52562338168 (`Q4_K_M`, 2048, `main` at `20ea86fe`), 52567154436 (`Q5_K_M`, 2048, `0cea405e`), 52570295858 (`Q4_K_M`, 4096, `8483c723`), 52574257585 (`Q5_K_M`, 4096, `f8d96d36`). Packed with `f32` activations gave the same 128 greedy tokens on 8 of 8 texts in each; with int8 activations on 5, 3, 3 and 7 of 8. The time per token with int8 was higher than with `f32` in all four (7.02 against 6.33, 8.19 against 7.05, 8.17 against 7.43, 9.31 against 8.18 ms).
- [x] 3.2 Run it on Gemma 4 E2B `q4_0` at the largest context that fits dequantized; record the context that does not fit.
  - Note (2026-12-29): run 52581322294 (2048 tokens, `main` at `f8d96d36`) failed before any text: loading the dequantized reference ran the card out of memory (`CUDA_ERROR_OUT_OF_MEMORY` writing `layers.26.per_layer_embedding`). No context fits dequantized: loading the weights is what overflows, so the context does not matter. It was run with the packed reference at 2048 tokens, 8 texts: run 52601490730 (`main` at `21f92dc3`, green): int8 activations kept the default's tokens on 7 of 8 texts, +0.2794 % perplexity, mean logit error 0.11, 12.95 ms per token against 12.56. Larger contexts were not tried.
- [x] 3.3 Run it on Mistral 7B `Q4_K_M` against the reference of task 1.2.
  - Run 52605312600 (`main` at `21f92dc3`, green), 512 tokens, 8 texts, the packed `f32` path as reference (task 1.2): int8 activations kept its tokens on 6 of 8 texts (text 3 from token 5, text 7 from 122), +0.0541 % perplexity, mean logit error 0.022, 17.66 ms per token against 17.44. Only 512 tokens were run: a longer context was not tried.
- [x] 3.4 Report per checkpoint and length: texts with the same greedy tokens, perplexity change, logit error, time per token, and the first differing token of each text that differs. Add the rows to the table of `qualify-real-checkpoint-performance/design.md`, and say which cases were not run.
  - Note (2026-12-30): the rows are in `openspec/changes/qualify-real-checkpoint-performance/design.md`, section "Packed weights, f32 and int8 activations, per checkpoint and length" (six runs, 12 rows). Cases not run: Gemma 4 E2B `q4_0` against its dequantized weights (they do not fit the card, and run 52581322294 ran out of memory at load), Gemma 4 E2B at any context but 2048, Mistral 7B `Q4_K_M` at any context but 512 and against its dequantized weights (they do not fit the card), and other architectures and sizes.
- [x] 3.5 If the `f32` default changes a token on any case, record it in `docs/owner-decisions.md` as a reason to reopen J2 for that format; do not change the default in this change.
  - Note (2026-12-30): the default changed no token on the 32 Qwen2.5 1.5B texts; for Gemma 4 E2B `q4_0` and Mistral 7B `Q4_K_M` it could not be compared because the default is the reference, so no reason to reopen J2 was found on the cases run and none can be excluded for those two formats; `docs/owner-decisions.md` is unchanged and the default is unchanged.

## 4. The q4_0 V-history decode

- [ ] 4.1 Add or cite a test that fails when the `q4_0` V decode is broken, and show once that it fails with the decode changed (box 6 of #580).
- [ ] 4.2 Run a GPU comparison of a `q4_0` V history with an `f32` history on the checkpoints of the Qwen and Mistral campaign, with perplexity and greedy tokens, and cite the run.
- [ ] 4.3 Re-run the Qwen and Mistral campaign on a head of `main`, or state in `design.md` that its numbers are for commit `ed9ba8ce` (box 1 of #580).

## 5. What the f32 default costs and what could recover it

- [ ] 5.1 Tabulate the time per token with `f32` and with int8 activations per format on the checkpoints of tasks 3.1 to 3.3, and the memory of each.
- [ ] 5.2 List the formats that have only int8 Kernels at the pin used, from the Provider's code and a test, not from memory.
- [ ] 5.3 For each format whose gap is above the noise of the run, write one experiment (an `f32`-activation Kernel, a tile change, a fusion) with the expected gain and the check that its greedy tokens equal the `f32` path's; open an OpenSpec change in `astorise/Magnetar-provider-CUDA` for each one worth building and record it here as moved, unticked.

## 6. Qualification and documentation

- [ ] 6.1 Run `openspec validate --all --strict` and the link check of `docs`, `openspec` and `README.md`.
- [ ] 6.2 Update `docs/owner-decisions.md` with what the runs show for I8 and J2, without changing a decision the owner has not reopened.
- [ ] 6.3 Tick the matching boxes of #577, #579 and #580 with a comment citing the run or the test, and close an issue only when all its boxes are done.
- [ ] 6.4 Archive only completed scope.
