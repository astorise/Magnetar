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

`Qwen2.5-0.5B-Instruct`, answers of 150 tokens, 5 repeats. Tokens per second
after the first one: median and range. Sampling is at temperature 0.7 and
`top_p` 0.9.

On the optimized CPU Provider, with four cloud cores:

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 25.5 (25.0–26.2) | 58.4 (55.6–60.0) | 60.9 (57.3–63.3) |
| | sampled | 24.6 (23.7–25.4) | 54.5 (53.2–56.5) | 57.5 (57.3–59.5) |
| Turn a list into JSON | greedy | 25.7 (25.1–26.3) | 30.7 (29.7–32.0) | 28.7 (27.7–30.1) |
| | sampled | 25.7 (25.3–26.0) | 31.5 (31.0–31.9) | 29.6 (28.0–30.1) |
| Write a story | greedy | 27.4 (27.2–27.8) | 28.4 (26.7–29.2) | 28.4 (26.9–29.9) |
| | sampled | 26.8 (26.1–28.6) | 27.1 (26.5–27.5) | 26.8 (26.0–28.5) |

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
figures of the GPU are those of
[run 52790829591](https://github.com/astorise/Magnetar/actions/runs/52790829591).

- **Text copied from the prompt gains.** With up to 4 guesses, 107 of the 132
  tokens guessed for the class were right.
- **Text that repeats nothing loses at most 2 %.** The story made between 4 and
  23 guesses in 150 tokens. A step without a guess is an ordinary step.
- **The JSON is in between.** 43 of its 95 guesses were right. That gains 20 % on
  the CPU, and loses 2 % with greedy selection and 10 % with sampling on the GPU.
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
