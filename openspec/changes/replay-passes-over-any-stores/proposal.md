## Why

A recorded pass of several sessions serves one group only: the same stores, and each session as far ahead of the others as when it was captured. A session that arrives, ends, or runs a step more than the others makes another group. That group runs a pass node by node and has the next one captured before it replays anything.

With clients that ask one question after the other, groups change all the time. On an RTX 3060 with `Qwen2.5-0.5B-Instruct`, a replay takes 5.5 to 5.9 ms, a pass node by node about 16.6 ms and a capture about 19 ms. Four clients lost 7.6 s of 41.2 s that way, and two clients 3.8 s of 40.8 s ([run 52832622802](https://github.com/astorise/Magnetar/actions/runs/52832622802)).

## What Changes

- A Provider may replay a captured pass over other KV stores than the captured ones, each row at any position. It says so, and one check of the stores is shared by all Providers.
- On such a Provider, one recording serves every group of as many sessions under the same pinned Kernels and the same adapters, as long as no store is larger than the captured one in its row.
- A group with a larger store has the pass captured again at once. The new recording takes the place of the old one.
- On a Provider without it, a pass of several sessions runs node by node and is not recorded.

## Capabilities

### Modified Capabilities

- `continuous-batching`: which sessions the recording of a shared pass serves, and what a Provider checks before it replays one over other stores.

## Impact

- `magnetar-provider-api`: `ProviderExecutionApi` gains `replays_on_other_stores` and `replay_step_on`, both with a default. `operator_semantics` gains `CapturedRowStores` and `PlacedRowStores`, the shared check.
- `magnetar-runtime`: the recorded passes, and the order of the sessions in a pass.
- The optimized CPU and CUDA Providers implement the two methods in their own repositories.

## Dependencies

- `decode-sessions-in-one-pass`: the shared pass and its recordings. This change replaces the rule of its requirement "A Recorded Pass Serves Its Own Sessions" and of its decision D8, so it is archived after it.
- `select-shared-rows-on-device`: the measurement starts from it.

## Compatibility and authority

Each session gets the logits of its own step, as before. A Provider that captures steps and does not implement the new methods keeps its recordings of lone sessions. It no longer replays the passes of several: none is pinned here that advertises the by-row operators.

The Runtime decides which stores a replay fills. The Provider refuses, before it runs anything, those that do not fit.

## Non-goals

- Verification passes: they fill one session's stores, and keep their rule.
- Stores in a compact precision: their sessions decode alone.
- Models spread over several Devices.
