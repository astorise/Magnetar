## 1. Scope and constraints

- [ ] 1.1 Record in `design.md` the exact initial profile: the checkpoints, contexts and the card of each task below, and that no task of the archived `execute-native-half-precision` is ticked, moved or archived by this change.
- [ ] 1.2 Decide the reference for a checkpoint that does not fit dequantized (Mistral 7B `Q4_K_M`) and show, on the checkpoints that fit, that the packed `f32` path equals the dequantized reference on every text; record both in `design.md`.

## 2. Half-precision and packed weights in one model

- [ ] 2.1 Choose the checkpoint and the two weights (one held in half precision, one packed), name the Provider that executes both, and record why in `design.md`.
- [ ] 2.2 Add a real-Provider test that generates greedy tokens from that model and compares tokens and logits with the reference; the test fails when either weight is read in the wrong format (box 5 of #579). Run it on the GPU CI and cite the run.
- [ ] 2.3 Add the case where the Provider declines a format: the report names the weight and the fallback, and the run does not count as packed.

## 3. Packed activations across checkpoints and lengths

- [ ] 3.1 Run the packed-weights suite on Qwen2.5 1.5B `Q4_K_M` and `Q5_K_M` at 2048 and 4096 tokens (`MAGNETAR_KV_QUALITY_CASES`), one GPU run at a time, and cite each run.
- [ ] 3.2 Run it on Gemma 4 E2B `q4_0` at the largest context that fits dequantized; record the context that does not fit.
- [ ] 3.3 Run it on Mistral 7B `Q4_K_M` against the reference of task 1.2.
- [ ] 3.4 Report per checkpoint and length: texts with the same greedy tokens, perplexity change, logit error, time per token, and the first differing token of each text that differs. Add the rows to the table of `qualify-real-checkpoint-performance/design.md`, and say which cases were not run.
- [ ] 3.5 If the `f32` default changes a token on any case, record it in `docs/owner-decisions.md` as a reason to reopen J2 for that format; do not change the default in this change.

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
