## Context

[`prefill-packed-weights-on-tensor-cores`](../archive/2026-11-24-prefill-packed-weights-on-tensor-cores/design.md) measured two terms first (3.05 times the f32 path at 4,096 tokens) and replaced them by three: two exceed the f32 tolerance on a gated matmul whose products cancel. Integer products were a non-goal.

astorise/Magnetar-provider-CUDA#98 brought two terms back as the default, on two prompts and 64 tokens. That was not enough evidence for a default, and more prompts showed why; astorise/Magnetar-provider-CUDA#99 made them an option before any Magnetar pin took them.

## Decisions

### 1. Options, not defaults

A3 of `docs/owner-decisions.md`: a default Kernel gives identical greedy tokens on the whole qualification set. Over 48 texts of 600 tokens from this repository, 128 tokens generated each, neither does (below). The rule says what follows: opt-in, with the cost written down.

### 2. Precise projections win over both

`MAGNETAR_CUDA_PRECISE_PROJECTIONS=1` already means that every packed projection keeps three terms. An operator who asks for precision gets it whatever the other settings are.

### 3. Int8 reads the codes the weight is made of

The weight enters as its own int8 codes with one f32 scale a run of 32 (`Q6_K`: two scales; `Q4_K`'s per-run constant is a separate small product), so the weight is exact. Only the prompt's activations are rounded, to 8 bits a run of 32, which decode steps and prompts of up to 64 tokens already do by default. Formats without such codes keep the bfloat16 terms.

## Evidence

One RTX 3060, chunked prefills of at most 2,048 rows, medians of 3 (run 51358293966):

| Time to first token | Three terms | Two terms | Int8 |
|---|---|---|---|
| Mistral 7B `Q4_K_M`, 512 tokens | 3,659 ms | 2,389 ms | 788 ms |
| Mistral 7B `Q4_K_M`, 4,096 tokens | 22,960 ms | 12,818 ms | 6,805 ms |
| Qwen2.5 0.5B `Q8_0`, 4,096 tokens | 1,305 ms | 788 ms | 328 ms |
| Gemma 4 E2B `Q4_0`, 4,096 tokens | 16,098 ms | 13,415 ms | 11,237 ms |

48 texts of 600 tokens from this repository's files, 128 greedy tokens each, against three terms, and the perplexity of the 128 tokens that follow each text, fed one at a time (run 51367029693). **That run is red**: the test passed on each of the three checkpoints and gave the numbers below; a fourth execution, a control with the decode steps' activations in f32, then stopped before it loaded the model, on a tokenizer identifier the test had built wrong. No number below comes from it. Run 51449843435, green, measured Qwen again: every number of its row is the same. Mistral's and Gemma's rows come from the red run alone.

| | Two terms: texts with every token the same | Perplexity | Int8: texts with every token the same | Perplexity |
|---|---|---|---|---|
| Mistral 7B `Q4_K_M` | 39 | -0.014 % | 34 | -0.023 % |
| Qwen2.5 0.5B `Q8_0` | 22 | -0.157 % | 15 | +0.446 % |
| Gemma 4 E2B `Q4_0` | 41 | +0.019 % | 37 | +0.343 % |

- Three terms run a second time give the same tokens on all 144 texts, with no divergence at the first step and no change of perplexity: what differs is the setting's doing.
- The first token is the same on all 48 texts with two terms, and on 48, 45 and 46 with int8.
- Two terms change the first step's logits by a KL divergence of 1.1e-5 at most, and still end on another token where three terms preferred theirs by up to 0.2. A small difference in the prompt's history grows over the steps. Rounding activations to int8, which decode steps do by default, is what makes it grow, on Qwen at least: with the activations in f32 (`MAGNETAR_CUDA_INT8_ACTIVATIONS=0`, run 51449843435), two terms give the three-term tokens on all 48 texts, the perplexity changes by -0.0002 %, and the first step's divergence is at most 5.6e-9. This explains the differences; it is no part of A3's rule, which judges the settings a user gets.
- That control says nothing of int8 prefills. They need the int8 activations, so without them the row the report calls `int8` ran two terms, and shows the same numbers.
- Both options are within the 2 % that A3 allows an option. The texts are this repository's, not the pinned slice of A5, which does not exist yet: the numbers must be taken again on it when it does.

## Risks

- **An operator turns an option on and compares token for token.** The options are named for what they trade, and the numbers above are where they are described.
