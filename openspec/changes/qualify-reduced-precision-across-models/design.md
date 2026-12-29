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

## Risks / Trade-offs

- [The mixed-storage test needs a model whose weights the Provider can hold both ways] → pick the checkpoint and the two weights in task 2.1 before writing the test, and record why.
- [A longer context, or Gemma, may not fit the card with the dequantized reference] → record the largest context and the checkpoint that fit, and say which cases were not run, as run 51680853135 did.
- [`f32` may fail A3's rule on a checkpoint that int8 passes by luck of the texts] → report all cases, not the pass count alone, with the text and position of the first differing token.
- [Provider work is in another repository and may land after this change] → the tasks that wait for it stay open and name it.

## Open Questions

- Which formats still have only int8 Kernels at the pin used by the run (the design table lists `Q2_K`, `Q3_K`, IQ2, IQ3 and the expert arena as of Magnetar-provider-CUDA#131).
- Whether Gemma 4 E2B `q4_0` fits the card dequantized at the contexts of task 3.2.
