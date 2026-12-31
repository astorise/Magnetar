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
| `source` | n-gram of 3 | Where guesses come from: the tokens that followed the same words earlier in the prompt or the answer. |
| `min_acceptance_rate` | 0.25 | Below this share of right guesses over 8 passes, the request stops guessing. |

`MAGNETAR_DISABLE_SPECULATION=1` turns it off for the whole process, whatever
requests ask for.

The number of tokens guessed follows the request: it goes down when guesses are
wrong and up when they are right. `GenerationUsage::speculation` counts the
tokens guessed and accepted.

## What is guaranteed

The tokens are those of the same request without speculation when the host
selects them, for greedy selection and for sampling with the same seed.
Penalties, token lists, `top_k`, `top_p`, `min_p` and processors apply as usual.

The Runtime selects each token from the model's own output, with the request's
own random stream, and keeps a guess only when it is the token selected. The
stream advances once per token, as without guesses.

One limit: this assumes that the Provider computes the same output for a token
alone and for a token in a pass. When it rounds the two differently, two tokens
that are almost equally likely can be exchanged.

A request that speculates always has its tokens selected by the host. Without
speculation, a Provider may select them on its Device: both then apply the same
rules, but this was compared only with a test Provider that selects on the
Reference CPU, never on a real Device.

The guarantee was checked on the Reference CPU, and on the optimized CPU Provider
with the requests below. No GPU has been compared yet.

## What it gains

`Qwen2.5-0.5B-Instruct` in f32 on the optimized CPU Provider, on a hosted runner
of GitHub with 4 CPUs (AMD EPYC 9V74), answers of 150 tokens. Tokens per second
after the first one: median and range of 5 runs. Sampling is at temperature 0.7,
`top_p` 0.9 and seed 1.

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 29.8 (28.2–30.2) | 52.4 (50.2–53.3) | 53.4 (50.8–54.4) |
| | sampled | 28.3 (27.5–28.6) | 49.4 (49.0–50.6) | 50.5 (49.2–51.6) |
| Turn a list into JSON | greedy | 29.5 (28.6–29.7) | 28.7 (28.5–29.0) | 28.8 (27.9–29.0) |
| | sampled | 28.2 (26.2–28.2) | 27.2 (26.0–27.8) | 27.2 (26.4–28.0) |
| Write a story | greedy | 29.6 (28.3–29.9) | 28.6 (26.9–29.0) | 28.2 (27.8–29.0) |
| | sampled | 28.0 (27.2–28.7) | 27.5 (27.1–27.8) | 27.0 (26.4–27.5) |

Every run gave exactly the tokens of the run without speculation: 90 runs, for
the three requests, the two selections, 2, 4 and 7 guesses, and 5 runs of each.
The requests and the timing are the test `real_checkpoint_speculation` of
`integration-tests/production-loading`. The figures are those of the job
[sampled requests speculate](https://github.com/astorise/Magnetar/actions/runs/52841951763/job/163577581357),
which builds commit `58bbd24b` of this repository.

- **Text copied from the prompt gains.** Of 137 tokens guessed for the class, 108
  were right.
- **Other text loses a little**, 2 to 5 %. Its few guesses are nearly all wrong.
  A step without a guess costs what it costs without speculation.
- **The JSON stops guessing too soon.** Its first guesses, taken from the prompt,
  are mostly wrong (3 right of 13). The request then stops for good, before its
  own structure starts to repeat.
- **The first token does not come sooner.** Only the tokens after it are guessed.

These figures are for one CPU. A GPU has not been measured yet.

## What it does not serve

These requests are refused when they ask for speculation: a constrained output,
stop sequences or stop tokens other than the end of sequence, and a KV precision
of their own. So are requests served beside others
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
