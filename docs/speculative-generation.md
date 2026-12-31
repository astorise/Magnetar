# Speculative generation

A request can ask the Runtime to guess its next tokens and to check several of
them in one pass of the model. A pass over 5 tokens costs less than 5 decode
steps, so the request goes faster when the guesses are right. The answer does
not change.

It is off by default.

## Asking for it

```rust
let parameters = GenerationParameters::default().with_speculation(SpeculationSettings {
    enabled: true,
    ..SpeculationSettings::default()
});
```

| Setting | Default | Meaning |
|---|---|---|
| `max_draft_tokens` | 4 | Most tokens guessed for one pass, up to 7. |
| `source` | n-gram of 3 | Where guesses come from: the tokens that followed the same 3 tokens earlier in the prompt or the answer. Nothing is guessed when the last 3 tokens are new. |
| `min_acceptance_rate` | 0.25 | Below this share of right guesses over 8 passes, the request stops guessing. |

`MAGNETAR_DISABLE_SPECULATION=1` turns it off for the whole process, whatever
requests ask for.

The number of tokens guessed follows the request: it goes down when guesses are
wrong and up when they are right. `GenerationUsage::speculation` counts the
tokens guessed and accepted.

## What is guaranteed

The tokens are those of the same request without speculation, for greedy
selection and for sampling with the same seed. Penalties, token lists, `top_k`,
`top_p`, `min_p` and processors apply as usual.

The Runtime selects each token from the model's own output, with the request's
own random stream, and keeps a guess only when it is the token selected. The
stream advances once per token, as without guesses.

One limit: this assumes that the Provider computes the same output for a token
alone and for a token in a pass. When it rounds the two differently, two tokens
that are almost equally likely can be exchanged.

This was checked on the Reference CPU, with tokens selected by the host and by a
test Device, and with the requests below on the optimized CPU Provider and on an
RTX 3060.

## What it gains

`Qwen2.5-0.5B-Instruct` in f32, answers of 150 tokens. Tokens per second after
the first one: median and range of 5 runs. Sampling is at temperature 0.7,
`top_p` 0.9 and seed 1.

On the optimized CPU Provider, on a hosted runner of GitHub with 4 CPUs (Intel
Xeon 6975P-C):

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 28.4 (28.0–28.6) | 66.7 (65.5–67.7) | 62.6 (61.5–62.8) |
| | sampled | 27.9 (27.4–28.4) | 64.9 (63.0–65.9) | 59.7 (59.5–60.3) |
| Turn a list into JSON | greedy | 28.9 (28.7–29.2) | 35.9 (35.7–36.5) | 33.0 (32.8–33.4) |
| | sampled | 27.0 (26.6–28.1) | 34.2 (33.5–35.1) | 31.1 (31.0–32.2) |
| Write a story | greedy | 28.1 (27.7–28.7) | 28.7 (28.2–29.5) | 28.2 (28.2–29.0) |
| | sampled | 27.1 (27.0–27.7) | 27.7 (27.4–28.0) | 27.4 (27.1–27.7) |

On an RTX 3060:

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 227 (226–231) | 300 (261–302) | 346 (292–351) |
| | sampled | 225 (223–227) | 246 (243–247) | 273 (273–276) |
| Turn a list into JSON | greedy | 235 (231–236) | 230 (220–233) | 228 (221–232) |
| | sampled | 235 (234–236) | 211 (210–212) | 215 (213–216) |
| Write a story | greedy | 235 (232–236) | 234 (223–234) | 231 (223–234) |
| | sampled | 231 (230–231) | 228 (227–229) | 226 (226–228) |

Every run gave exactly the tokens of the run without speculation: on each
machine 90 runs, for the three requests, the two selections, 2, 4 and 7 guesses,
and 5 runs of each. The requests and the timing are the test
`real_checkpoint_speculation` of `integration-tests/production-loading`. The
figures are those of runs
[52845855782](https://github.com/astorise/Magnetar/actions/runs/52845855782) for
the CPU and
[52790829591](https://github.com/astorise/Magnetar/actions/runs/52790829591) for
the GPU.

- **Text copied from the prompt gains.** With up to 4 guesses, 107 of the 132
  tokens guessed for the class were right.
- **Text that repeats nothing loses about 2 % at most.** The story made between 4 and
  23 guesses in 150 tokens. A step without a guess is an ordinary step.
- **The JSON is in between.** 43 of its 95 guesses were right. That gains 24 to
  27 % on the CPU. On the GPU it loses 2 % with greedy selection and 10 % with
  sampling.
- **A pass costs more steps on a GPU.** A pass that checks 4 guesses takes 1.6
  steps on the CPU and 2.9 on the GPU. Its tokens are selected on the host, which
  takes longer when sampling.
- **The first token does not come sooner.** Only the tokens after it are guessed.

The first two passes of each length are slower: the first runs operator by
operator, the second is recorded, and the next ones replay the recording. The
figures for the GPU need a CUDA Provider that replays these passes at later
positions
([astorise/Magnetar-provider-CUDA#157](https://github.com/astorise/Magnetar-provider-CUDA/pull/157)).
With an older one they all run operator by operator.

## Several requests at once

A request served beside others (`ProductionLoadedModel::serve`) may ask for it
too. It guesses only while it is the only one that decodes. When several do,
one pass runs a step of them all, which gains more, and on any text. On a model
whose requests cannot share a pass, each one guesses.

What such a pass verified comes out one token per step.

A model with recurrent state verifies no guess. `generate` refuses the request.
A served one is answered without guesses, and its result says so.

Through a service on an RTX 3060, up to 7 guesses take the rewriting of a Python
class from 227 to 325 tokens per second, but cost 12 % on a list turned into
JSON, 8 % on a story and 19 % on four requests at once, because each request
records its passes again. A client that arrives meanwhile waits 171 ms for its
first token instead of 33
([run 52812370340](https://github.com/astorise/Magnetar/actions/runs/52812370340)).
Ask for guesses where most answers copy their prompt.

## What it does not serve

These requests are refused when they ask for speculation: a constrained output
and a KV precision of their own. So are stop sequences and stop tokens other
than the end of sequence, unless the request is served
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
