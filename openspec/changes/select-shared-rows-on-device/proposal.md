## Why

A session that decodes alone has its token selected on the Device: the Provider reads one row of 151,936 scores where it is, and the host gets a token. A pass of several sessions did not. It brought every row to the host, copied each one, and each session searched its own there.

With four clients on an RTX 3060, a service spent 5.3 s of 40.7 s in the host part of the shared step and 3.1 s in those searches ([run 52825732384](https://github.com/astorise/Magnetar/actions/runs/52825732384)).

Each pass over several rows also took a copy of its execution plan and checked it: about 1 ms on the CPU used for development. A replay does not read that plan.

## What Changes

- A replayed pass of several sessions asks the Provider for the token, or the candidates, of each row under its session's own rules. The logits stay on the Device when every row is settled.
- A pass that is replayed prepares no plan. Whether the model is ready is asked at every pass, as an ordinary step does.

## Capabilities

### Modified Capabilities

- `continuous-batching`: where the tokens of a shared pass are selected, and what a replayed pass still checks.

## Impact

- `magnetar-runtime`: the shared step, the recorded passes and the served sessions. Nothing changes in the public API.
- Providers: none. `select_greedy_column` and `select_sampling_candidates` already take the row.

## Dependencies

- `keep-sampling-on-device`: the plans that ask for a token or its candidates, and the rules that settle them.
- `decode-sessions-in-one-pass`: the shared pass and its replay.
- `serve-prompts-with-shared-graphs`: the measurement starts from it.

## Compatibility and authority

Each session gets the tokens it had: its selection follows the same rules on the same scores. `MAGNETAR_DEVICE_SELECTION=0` turns this off with the rest.

## Non-goals

- The first two passes of a group, which run node by node and are captured: they still bring their logits to the host.
- The rows of a verification pass.
- One request to the Provider for all rows.
