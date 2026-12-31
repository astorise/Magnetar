## Why

Between two passes of served sessions the Device waits for the host. The host commits each session's token, records its evidence, turns it into text and reports it, plans the next step and prepares the pass. On an RTX 3060, `Qwen2.5-0.5B-Instruct`, that takes 0.2 ms of each 4.2 ms step of a client alone, 0.9 of 6.6 ms with four clients and 1.8 of 11.4 ms with eight ([run 52904624154](https://github.com/astorise/Magnetar/actions/runs/52904624154), medians).

None of it decides what the next pass computes. Once the tokens are known, so is the pass: the same recording over the same stores, one row further.

## What Changes

- The Runtime gives the Device the next pass of the same sessions as soon as it has their tokens, then does its own part of the step while the Device runs it. The step that needs the pass only reads its results.
- A Provider says whether its replays run behind the caller (`ProviderExecutionApi::replays_in_background`, `false` by default). Without it nothing changes.
- A session alone then decodes in recorded passes of one row, which begin early too.
- `MAGNETAR_LAUNCH_AHEAD=0`, or `ProductionLoadedModel::set_launch_ahead`, turns it off.

## Capabilities

### Modified Capabilities

- `continuous-batching`: when a pass may begin, and what waits for it.

## Impact

- `magnetar-provider-api`: one method with a default. No implementation breaks.
- `magnetar-runtime`: the served sessions. The generation loop and a step session that its caller drives do not change.
- `magnetar-provider-cuda` says that its replays run behind the caller.

## Non-goals

- Running host work on another thread, or planning a step before the tokens of the last one are known (`overlap-scheduling-and-batch-replay`).
- Beginning a pass that is not a replay, a verification pass or a prompt early.
- The passes of sessions that guess their next tokens: they are known only once the guesses are.
