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

The tokens are those of the same request without speculation, for greedy
selection and for sampling with the same seed. Penalties, token lists, `top_k`,
`top_p`, `min_p` and processors apply as usual.

The Runtime selects each token from the model's own output, with the request's
own random stream, and keeps a guess only when it is the token selected. The
stream advances once per token, as without guesses.

One limit: this assumes that the Provider computes the same output for a token
alone and for a token in a pass. When it rounds the two differently, two tokens
that are almost equally likely can be exchanged.

## What it gains

`Qwen2.5-0.5B-Instruct` in f32 on the optimized CPU Provider, four cloud cores,
answers of 150 tokens, 5 repeats. Tokens per second after the first one: median
and range for greedy selection, then the medians of three seeds for sampling
(temperature 0.7, `top_p` 0.9).

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 41.1 (30.9–41.6) | 70.0 (66.2–76.1) | 83.9 (76.5–86.0) |
| | sampled | 37.3–39.6 | 64.4–68.4 | 74.4–77.8 |
| Turn a list into JSON | greedy | 34.3 (27.2–43.5) | 30.1 (27.2–39.4) | 31.4 (26.6–41.8) |
| | sampled | 29.9–33.3 | 25.0–31.7 | 29.0–34.9 |
| Write a story | greedy | 38.7 (36.1–42.2) | 38.8 (34.7–40.5) | 38.5 (28.9–40.5) |
| | sampled | 36.4–39.0 | 36.1–37.9 | 36.1–38.1 |

Every run gave exactly the tokens of the run without speculation.

- **Text copied from the prompt gains.** Of 137 tokens guessed for the class, 108
  were right.
- **Other text gains nothing.** Few guesses are made, and a step without a guess
  costs what it costs without speculation.
- **The JSON gains nothing yet.** Its first guesses, taken from the prompt, are
  mostly wrong (3 right of 13). The request then stops guessing for good, before
  its own structure starts to repeat.
- **The first token does not come sooner.** Only the tokens after it are guessed.

These figures are for one CPU. A GPU has not been measured yet.

## What it does not serve

These requests are refused when they ask for speculation: a constrained output,
stop sequences or stop tokens other than the end of sequence, and a KV precision
of their own. So are requests served beside others
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
