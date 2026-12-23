## Context

[`prefill-packed-weights-on-tensor-cores`](../archive/2026-11-24-prefill-packed-weights-on-tensor-cores/design.md) measured two terms first (3.05 times the f32 path at 4,096 tokens) and replaced them by three: two exceed the f32 tolerance on a gated matmul whose products cancel. Integer products were a non-goal.

astorise/Magnetar-provider-CUDA#98 brought two terms back as the default, on two prompts and 64 tokens. That was not enough evidence for a default, and more prompts showed why; astorise/Magnetar-provider-CUDA#99 made them an option before any Magnetar pin took them.

## Decisions

### 1. Options, not defaults

A3 of `docs/owner-decisions.md`: a default Kernel gives identical greedy tokens on the whole qualification set. Over 48 texts of 600 tokens from this repository, 32 tokens generated each, neither does (below). The rule says what follows: opt-in, with the cost written down.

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

48 texts of 600 tokens, 32 greedy tokens each, against three terms (same run):

| | Two terms: texts with every token the same | KL of the first step, mean | Int8: texts with every token the same | KL of the first step, mean |
|---|---|---|---|---|
| Mistral 7B `Q4_K_M` | 39 | 2.2e-8 | 37 | 1.2e-4 |
| Qwen2.5 0.5B `Q8_0` | 36 | 5.4e-7 | 28 | 2.4e-3 |
| Gemma 4 E2B `Q4_0` | 45 | 7.5e-8 | 39 | 3.0e-3 |

The first token is the same on all 48 texts, except on two of them with Qwen and int8.

## Risks

- **An operator turns an option on and compares token for token.** The options are named for what they trade, and the numbers above are where they are described.
