## Context

`docs/owner-decisions.md` records I8, J1, J2 and K1 as ratified on 2026-12-29 "without new evidence". The measured basis is run 51680853135 (48 texts of 512 tokens; Qwen2.5 0.5B `Q8_0`, 1.5B `Q4_K_M`, 1.5B `Q5_K_M`) and run 52501312286 (8 texts, 0.5B `Q8_0`, on a pin that holds Magnetar-provider-CUDA#131): packed with `f32` activations gives the same 128 greedy tokens on every text, int8 activations change the tokens of 18 to 28 of 48 texts and save 4 % (`Q8_0`) to 41 % (`Q5_K_M`) of the time per token. Both ran on one RTX 3060.

`openspec/specs/native-half-precision-execution` states what the code does, not the whole of the archived change. No test holds a half-precision weight and a packed weight in one model: the CPU Provider has real-Provider numeric tests for each alone (`matmul_kernels_and_lookups_read_compact_weights`, `packed_matmuls_match_the_reference_cpu`), and the Reference CPU declines packed weights.

The weights of Mistral 7B `Q4_K_M` do not fit the card dequantized, so the usual reference of the suite (the same checkpoint dequantized to `f32`) does not exist for it.

## Goals / Non-Goals

**Goals:**
- Show a mixed half/packed model generating on a real Provider path.
- Say, per checkpoint and length, whether `f32` activations keep every greedy token (A3's rule for a default) and what int8 changes.
- Show that the `q4_0` V decode is guarded by a test that fails when it breaks.
- Quantify the cost of the `f32` default and name what could recover it without changing a token.

**Non-Goals:**
- Changing a default, a Kernel or a decision before a measurement says so.
- Other Providers and other cards; one card stays the qualification hardware (A1, A2).
- Half-precision activations.

## Decisions

1. **The reference of a checkpoint that does not fit dequantized is the packed `f32`-activation path, once that path has matched the dequantized reference on every checkpoint that does fit.** Alternatives: the CPU Reference (too slow for 128 tokens over many texts at 7B) or a smaller quantization of the same model (a different model). The consequence is stated in the report: for Mistral 7B, "same tokens" means the same as the `f32` packed path, not as a dequantized one.
2. **One GPU run at a time**, dispatched through `turboquant-kv-gains.yml` with a checkpoint list of one or two labels, because the runner is shared with the daily smoke run (about 2.5 hours) and the pod stays `Pending` while it runs. A run that cannot start is not a result.
3. **A task is ticked on a test or a cited run as worded.** A moved task stays unticked until its target change closes it.
4. **A candidate recovery is an experiment first.** It is built in the Provider repository, under that repository's own change, and enters this change only as a measured row. If it changes a greedy token it is an option, not the default (A3).

## Half-held and packed weights in one model

Chosen and recorded for task 2.1 (2026-12-30).

- **Checkpoint.** A one-layer `qwen2` GGUF that the test writes (`integration-tests/production-loading/src/tests_mixed_weight_storage.rs`), not a public one: no public checkpoint holds a matrix of 65,536 values or more whose values are all exactly F16 (the least a CPU Provider keeps as 2-byte bits) next to a Q8_0 matrix, and a checkpoint cannot be made to. Its width is 32 and its intermediate size 2048, so that three weights have 65,536 values each.
- **The two weights.** `mlp.gate_proj`, written with values that are all exactly F16 and held in half precision (131,072 bytes); `mlp.down_proj`, written as Q8_0 blocks and held packed (69,632 bytes). `mlp.up_proj` is the control: the same size with one value F16 cannot hold, so it stays `f32` (262,144 bytes). The other nine weights are smaller than the threshold and stay `f32`.
- **The Provider that executes both** is the optimized CPU Provider (`NativeCpuProvider`) with packed weights accepted and `f32` activations, so that the numbers are those of the weights alone. The Reference CPU Provider is the reference (it holds everything as `f32` and expands the packed weight at load) and, with the same Provider declining packed weights, the case of task 2.3. The packed case is exercised on the optimized CPU Provider, not on the Reference CPU.
- **What fails and what does not.** The test asserts the form and the bytes held of each weight, the same greedy tokens as the Reference CPU, and logits within 1e-4 of it. Float rounding of the same sums gave 1.6e-6; the gate truncated to bfloat16 and the down matrix's block scales one F16 step off, simulated on the Reference CPU, gave 2.2e-3 and 3.6e-4. Making the gate hold a value F16 cannot hold, or declining packed weights, each failed the test on the assertion that names it.
- **On the CUDA Provider (task 2.4).** The same model and the same assertions, through `mixed_weight_storage_on_cuda`, run on the GPU CI with the workflow's `mixed_weights` input ([run 52680572003](https://github.com/astorise/Magnetar/actions/runs/52680572003), RTX 3060, head `bc4bf6da`). The form of every weight is the CPU Provider's: `mlp.down_proj` packed (Q8_0), the run counts as packed. The bytes it holds differ, because the CUDA Provider counts what it allocates: the gate 131,076 (the bits and a one-value `f32` placeholder no Kernel reads), the up 262,144, the down 73,732 (32 `i8` quants and an `f32` scale a block, and the placeholder). The tokens are the Reference CPU's and the largest logit difference is 1.2e-6, so the CPU's limit of 1e-4 holds for it. The mutation checks above were run on the CPU Provider; the CUDA test has the same assertions, and no mutation was run on the GPU.
- **Not covered.** A real checkpoint with both forms is not tested, on either Provider.

## Measurements

All on the RTX 3060 of the CI runner, `main` at the commit of each run, 8 texts, 128 greedy tokens, dispatched one at a time through `turboquant-kv-gains.yml` (`packed_weights`, and `packed_reference` for the last two). "Same tokens" is the number of texts whose 128 greedy tokens are those of the reference; "default" is the packed path with `f32` activations, "int8" the packed path with int8 activations. Times are per token, in ms. The reference of the first rows is the checkpoint dequantized to `f32`; for Gemma and Mistral 7B it is the default packed path, because their weights do not fit the card dequantized.

| Checkpoint | Tokens | Reference | Default: same tokens, change in perplexity, mean logit error | int8: same tokens, change in perplexity, mean logit error | Time: dequantized / default / int8 | Run |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B `Q8_0` | 512 | dequantized | 8 of 8, -, - | 4 of 8, +0.0822 %, - | 7.23 / 3.38 / - | [52501312286](https://github.com/astorise/Magnetar/actions/runs/52501312286) |
| Qwen2.5 1.5B `Q4_K_M` | 2048 | dequantized | 8 of 8, -0.0000 %, 6.9e-6 | 5 of 8, -0.0392 %, 5.0e-2 | 21.03 / 6.33 / 7.02 | [52562338168](https://github.com/astorise/Magnetar/actions/runs/52562338168) |
| Qwen2.5 1.5B `Q5_K_M` | 2048 | dequantized | 8 of 8, -0.0000 %, 6.4e-6 | 3 of 8, +0.1056 %, 4.9e-2 | 21.02 / 7.05 / 8.19 | [52567154436](https://github.com/astorise/Magnetar/actions/runs/52567154436) |
| Qwen2.5 1.5B `Q4_K_M` | 4096 | dequantized | 8 of 8, +0.0000 %, 6.3e-6 | 3 of 8, +0.0046 %, 4.9e-2 | 22.23 / 7.43 / 8.17 | [52570295858](https://github.com/astorise/Magnetar/actions/runs/52570295858) |
| Qwen2.5 1.5B `Q5_K_M` | 4096 | dequantized | 8 of 8, -0.0000 %, 6.1e-6 | 7 of 8, +0.0003 %, 5.0e-2 | 22.24 / 8.18 / 9.31 | [52574257585](https://github.com/astorise/Magnetar/actions/runs/52574257585) |
| Gemma 4 E2B `q4_0` | 2048 | packed default | reference | 7 of 8, +0.2794 %, 1.1e-1 | none / 12.56 / 12.95 | [52601490730](https://github.com/astorise/Magnetar/actions/runs/52601490730) |
| Mistral 7B `Q4_K_M` | 512 | packed default | reference | 6 of 8, +0.0541 %, 2.2e-2 | none / 17.44 / 17.66 | [52605312600](https://github.com/astorise/Magnetar/actions/runs/52605312600) |

The texts that differ with int8, each from its first differing token: Qwen2.5 1.5B `Q4_K_M` at 2048, text 3 from token 6, 4 from 10, 6 from 9; `Q5_K_M` at 2048, text 0 from 56, 1 from 1, 4 from 1, 6 from 101, 7 from 8; `Q4_K_M` at 4096, text 0 from 93, 1 from 77, 2 from 44, 3 from 94, 4 from 50; `Q5_K_M` at 4096, text 0 from 2; Gemma, text 1 from 3; Mistral 7B, text 3 from 5 and 7 from 122.

Reading, which is about these cases and no others:

- **The default keeps the greedy tokens of the dequantized weights**: 32 of 32 texts in the four Qwen2.5 1.5B runs (and 8 of 8 on 0.5B `Q8_0`), with a mean logit error of about 6e-6 and a largest of 2.6e-4. That is float rounding, not bit equality, and it is what task 1.2 means by "equals". It is the evidence for decision 1.
- **int8 activations change tokens** on 14 of the 32 Qwen texts, and on 1 of 8 for Gemma and 2 of 8 for Mistral 7B against the default. A3's rule (a default keeps the same tokens on every text) fails for int8 on every case here, and holds for the default on every case where it can be checked.
- **The default is about three times faster than the dequantized weights** (21 to 22 ms against 6.3 to 8.2 ms on Qwen2.5 1.5B) and **int8 was not faster than the default in any of the six runs at 512 tokens or more here**: 1 to 16 % slower (7.02 against 6.33, 8.19 against 7.05, 8.17 against 7.43, 9.31 against 8.18, 12.95 against 12.56, 17.66 against 17.44). The earlier 512-token measurement that showed int8 faster (8.08 ms against 6.18 ms, in the context above) is not what 2048 and 4096 tokens show. One run per case: the sign is the same in all six, the size of each gap is not established.
- So **J2 stands on this evidence**: the default costs nothing measurable against int8 at these lengths on this card, and it is the one that keeps tokens. Where it stays open: no case has the default checked against dequantized weights for Gemma or Mistral 7B, because they cannot be loaded that way; the 0.5B `Q8_0` and 512-token rows are older and carry fewer columns; and the cost of `f32` on formats that have only int8 Kernels (Open Questions) is not measured here.

Not run: Gemma at any context but 2048, Mistral 7B at any context but 512, either of them at 4096, and Qwen2.5 0.5B `Q8_0` again at the lengths above.

## The `q4_0` V history

Both runs are on the RTX 3060 of the CI runner, `main` at `92d95519` (which holds the `q4_0` V history and its decode), `bf16/q4_0` (a bfloat16 K beside a `q4_0` V) against the `f32` history, 128 greedy tokens per text, dispatched one at a time through `turboquant-kv-gains.yml`. The older numbers for commit `ed9ba8ce` stay in `quantize-kv-history/design.md` as the first measurement.

| Checkpoint | Tokens | Texts | Same 128 tokens | Same first token | Perplexity change | Mean / max logit error | Time per token, `f32` / `bf16/q4_0` | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B `Q8_0` | 512 | 48 | 13 of 48 | 45 of 48 | +0.7545 % | 0.149 / 3.58 | 3.40 / 3.40 ms | [52702301482](https://github.com/astorise/Magnetar/actions/runs/52702301482) |
| Qwen2.5 0.5B `Q8_0` | 4096 | 8 | 1 of 8 | 8 of 8 | +1.1115 % | 0.153 / 2.15 | 4.50 / 4.23 ms | [52702301482](https://github.com/astorise/Magnetar/actions/runs/52702301482) |
| Mistral 7B `Q4_K_M` | 512 | 48 | 17 of 48 | 48 of 48 | +0.0202 % | 0.067 / 7.63 | 17.50 / 17.21 ms | [52704701935](https://github.com/astorise/Magnetar/actions/runs/52704701935) |
| Mistral 7B `Q4_K_M` | 4096 | 8 | 2 of 8 | 8 of 8 | -0.0997 % | 0.069 / 5.22 | 21.73 / 19.74 ms | [52704701935](https://github.com/astorise/Magnetar/actions/runs/52704701935) |

The history is 3.12 times smaller than the `f32` one. Reading, about these cases and no others: A3's opt-in rule (perplexity delta at most 2 %) holds on all four; its default rule (identical greedy tokens on the whole set, perplexity delta at most 0.5 %) fails on all four, because the tokens differ on most texts. So `bf16/q4_0` stays an option, never the default. The decode is guarded by hardware tests: with its zero point changed from 8 to 7, five of them fail ([52713553862](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52713553862), listed in task 4.1) and pass on the unchanged `main` ([52532685067](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52532685067)). Not run: the other checkpoints of the campaign, and 16384 tokens.

## Risks / Trade-offs

- [The mixed-storage test needs a model whose weights the Provider can hold both ways] → pick the checkpoint and the two weights in task 2.1 before writing the test, and record why.
- [A longer context, or Gemma, may not fit the card with the dequantized reference] → record the largest context and the checkpoint that fit, and say which cases were not run, as run 51680853135 did.
- [`f32` may fail A3's rule on a checkpoint that int8 passes by luck of the texts] → report all cases, not the pass count alone, with the text and position of the first differing token.
- [Provider work is in another repository and may land after this change] → the tasks that wait for it stay open and name it.

## Open Questions

- Which formats still have only int8 Kernels at the pin used by the run (the design table lists `Q2_K`, `Q3_K`, IQ2, IQ3 and the expert arena as of Magnetar-provider-CUDA#131).
- Whether Gemma 4 E2B `q4_0` fits the card dequantized at the contexts of task 3.2. Answered by run 52581322294: it does not, at any context, because loading the weights alone runs the card out of memory (`CUDA_ERROR_OUT_OF_MEMORY` writing `layers.26.per_layer_embedding`); it was measured with the packed reference instead (run 52601490730).
