## Why

A request can ask the Runtime to guess its next tokens and to check several in one pass (`verify-speculative-and-mtp-generation`). On an RTX 3060, rewriting a Python class goes from 227 to 346 tokens per second that way ([run 52790829591](https://github.com/astorise/Magnetar/actions/runs/52790829591)).

Only a request run on its own can ask for it. `ProductionLoadedModel::serve` refuses it, and it is what a service runs: no HTTP client gets that gain today, even when it is the only one.

## What Changes

- A served session whose request asks for speculation verifies its guesses in the steps where it is the only one that decodes.
- When several sessions decode, they share a pass as today, and none guesses. A model whose sessions cannot share a pass lets each of them guess.
- A pass can verify several tokens. They are delivered one per step, so the serving loop, its streams and its accounts are unchanged.
- Stop tokens and stop sequences work beside speculation in a served session. A request run on its own still refuses the two together.

## Capabilities

### Modified Capabilities

- `continuous-batching`: a served session may speculate, and its answer does not depend on it.

## Impact

- `magnetar-runtime`: the served sessions (`first_native_runtime/session_steps`). Nothing is added to the public API: `ProductionServing::submit` accepts what it refused.
- A service has to set `GenerationParameters::speculation` to use it. That is `astorise/Magnetar-server`, OpenSpec change `qualify-magnetar-runtime-through-service`, task 3.4.

## Dependencies

- `verify-speculative-and-mtp-generation`: the verification pass, its recording and the source of guesses.
- `serve-continuous-batches-with-qos` and `decode-sessions-in-one-pass`: the served sessions and their shared pass.

## Compatibility and authority

No WIT interface changes. Speculation stays off by default, and `MAGNETAR_DISABLE_SPECULATION` turns it off here too.

## Non-goals

- Guesses of several sessions in one pass.
- Speculation on by default, for a model or a service (`verify-speculative-and-mtp-generation`, task 2.3).
