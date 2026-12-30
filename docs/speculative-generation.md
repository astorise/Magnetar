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
test Device, and on the optimized CPU Provider with the requests below. No GPU
has been compared yet.

## What it gains

`Qwen2.5-0.5B-Instruct` in f32 on the optimized CPU Provider, on a hosted runner
of GitHub with 4 CPUs (AMD EPYC 9V74), answers of 150 tokens. Tokens per second
after the first one: median and range of 5 runs. Sampling is at temperature 0.7,
`top_p` 0.9 and seed 1.

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 31.7 (31.5–32.1) | 66.8 (65.5–66.9) | 66.1 (63.8–66.4) |
| | sampled | 30.8 (30.7–30.9) | 64.2 (61.9–64.4) | 63.3 (63.3–63.7) |
| Turn a list into JSON | greedy | 31.7 (31.7–31.8) | 36.0 (36.0–36.3) | 34.0 (33.8–34.1) |
| | sampled | 30.6 (30.4–30.8) | 35.1 (34.6–35.3) | 33.2 (33.2–33.4) |
| Write a story | greedy | 32.1 (32.1–32.3) | 31.9 (31.4–32.2) | 31.6 (31.5–31.8) |
| | sampled | 31.1 (31.0–31.1) | 30.9 (30.7–30.9) | 30.5 (30.4–30.6) |

Every run gave exactly the tokens of the run without speculation: 90 runs, for
the three requests, the two selections, 2, 4 and 7 guesses, and 5 runs of each.
The requests and the timing are the test `real_checkpoint_speculation` of
`integration-tests/production-loading`, and the figures are those of
[run 52841951763](https://github.com/astorise/Magnetar/actions/runs/52841951763).

- **Text copied from the prompt gains.** Of 132 tokens guessed for the class, 107
  were right.
- **An answer that repeats its own structure gains less.** 43 of the 95 guesses
  for the JSON were right, and it goes 14 % faster.
- **Other text loses next to nothing.** The story made 17 guesses in 150 tokens
  and 4 were right. It is 1 % slower with up to 4 guesses, 2 % with up to 7.
- **The first token does not come sooner.** Only the tokens after it are guessed.

These figures are for one CPU. A GPU has not been measured yet.

## What it does not serve

These requests are refused when they ask for speculation: a constrained output,
stop sequences or stop tokens other than the end of sequence, and a KV precision
of their own. So are requests served beside others
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
