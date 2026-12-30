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

## What it gains

`Qwen2.5-0.5B-Instruct` in f32 on the optimized CPU Provider, four cloud cores,
answers of 150 tokens, 5 repeats. Tokens per second after the first one: median
and range for greedy selection, then the medians of three seeds for sampling
(temperature 0.7, `top_p` 0.9).

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 31.5 (26.9–37.2) | 57.6 (51.2–66.6) | 73.0 (58.6–76.0) |
| | sampled | 27.6–29.4 | 52.1–57.5 | 55.3–60.7 |
| Turn a list into JSON | greedy | 32.9 (26.2–42.0) | 35.1 (30.6–41.3) | 34.6 (29.8–39.3) |
| | sampled | 26.6–31.1 | 29.9–35.4 | 28.7–32.8 |
| Write a story | greedy | 27.5 (26.3–30.5) | 27.7 (27.0–30.5) | 28.1 (27.0–30.8) |
| | sampled | 25.7–27.8 | 26.2–27.2 | 25.6–28.5 |

Every run gave exactly the tokens of the run without speculation.

- **Text copied from the prompt gains.** Of 132 tokens guessed for the class, 107
  were right.
- **Other text neither gains nor loses.** The story made 17 guesses in 150
  tokens, and a step without a guess costs what it costs without speculation.
- **The JSON gains little.** 43 of its 95 guesses were right, which about pays
  for the passes that check them. The difference is within the spread of the
  runs.
- **The first token does not come sooner.** Only the tokens after it are guessed.

These figures are for one CPU. A GPU has not been measured yet.

## What it does not serve

These requests are refused when they ask for speculation: a constrained output,
stop sequences or stop tokens other than the end of sequence, and a KV precision
of their own. So are requests served beside others
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
