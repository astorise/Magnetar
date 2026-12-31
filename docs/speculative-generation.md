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

The tokens are those of the same request without speculation when the host
selects them, for greedy selection and for sampling with the same seed.
Penalties, token lists, `top_k`, `top_p`, `min_p` and processors apply as usual.

The Runtime selects each token from the model's own output, with the request's
own random stream, and keeps a guess only when it is the token selected. The
stream advances once per token, as without guesses.

One limit: this assumes that the Provider computes the same output for a token
alone and for a token in a pass. When it rounds the two differently, two tokens
that are almost equally likely can be exchanged.

The host selects the tokens of a pass that checks guesses. Without speculation,
and at a step without a guess, a Provider may select them on its Device: both then
apply the same rules. A test Provider that selects on the Reference CPU is what
checks that in every run of the tests. On a real Device, the requests below were
compared once
(`openspec/changes/verify-speculative-and-mtp-generation/tasks.md`).

The guarantee was checked on the Reference CPU, and on the optimized CPU Provider
with the requests below.

## What it gains

`Qwen2.5-0.5B-Instruct` in f32, answers of 150 tokens. Tokens per second after
the first one: median and range of 5 runs. Sampling is at temperature 0.7,
`top_p` 0.9 and seed 1.

On the optimized CPU Provider, on a hosted runner of GitHub with 4 CPUs (Intel
Xeon Platinum 8370C):

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 27.2 (26.3–27.6) | 56.7 (55.7–57.3) | 52.5 (51.4–53.1) |
| | sampled | 26.8 (26.3–26.9) | 54.2 (50.1–54.6) | 50.8 (50.0–51.1) |
| Turn a list into JSON | greedy | 27.7 (27.5–28.1) | 33.3 (31.4–33.7) | 30.5 (30.2–30.7) |
| | sampled | 26.4 (26.3–27.1) | 31.8 (31.1–32.3) | 29.3 (28.9–29.6) |
| Write a story | greedy | 28.3 (28.0–29.0) | 28.2 (27.7–28.9) | 28.2 (27.6–29.3) |
| | sampled | 27.1 (26.8–27.2) | 27.2 (26.6–27.3) | 26.8 (26.0–27.1) |

Every run gave exactly the tokens of the run without speculation: 90 runs, for
the three requests, the two selections, 2, 4 and 7 guesses, and 5 runs of each.
The requests and the timing are the test `real_checkpoint_speculation` of
`integration-tests/production-loading`. The figures and the counts of guesses are
those of
[run 52923534998](https://github.com/astorise/Magnetar/actions/runs/52923534998),
which builds commit `1a781eaf` of this repository.

- **Text copied from the prompt gains.** With up to 4 guesses, 107 of the 132
  tokens guessed for the class were right.
- **Text that repeats nothing gains nothing.** The story made between 4 and 23
  guesses in 150 tokens, and its speed stays within the ranges. A step without a
  guess is an ordinary step.
- **The JSON is in between.** 43 of its 95 guesses were right with up to 4
  guesses. That gains 20 %.
- **A longer pass costs more.** A pass that checks 1, 2, 4 or 7 guesses takes
  45.5, 51.5, 70.0 or 114.5 ms there, and a step without a guess 37.1 ms. Here 7
  guesses gain less than 4.
- **The first token does not come sooner.** Only the tokens after it are guessed.

The first two passes of each length are slower: the first runs operator by
operator, the second is recorded, and the next ones replay the recording.

No figure is given for a GPU. The CUDA Provider pinned by this repository does
not replay these passes at a later position, and runs them operator by operator.

## Several requests at once

A request served beside others (`ProductionLoadedModel::serve`) may ask for it
too. It guesses only while it is the only one that decodes. When several do,
one pass runs a step of them all, which gains more, and on any text. On a model
whose requests cannot share a pass, each one guesses.

What such a pass verified comes out one token per step.

A model with recurrent state verifies no guess. `generate` refuses the request.
A served one is answered without guesses, and its result says so.

Ask for guesses where most answers copy their prompt. On other text they can cost
more than they gain, above all on a GPU: each request records its passes again,
and a client that arrives waits for the pass that runs
(measured in `openspec/changes/speculate-in-served-sessions/tasks.md`, 2.1).

## What it does not serve

These requests are refused when they ask for speculation: a constrained output
and a KV precision of their own. So are stop sequences and stop tokens other
than the end of sequence, unless the request is served
(`ProductionLoadedModel::serve`).

A model whose Component does not export `build-extend-graph` answers without
guesses, and the result says so (`SpeculationUnsupported`).
