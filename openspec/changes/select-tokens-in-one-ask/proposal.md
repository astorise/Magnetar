## Why

A replayed pass of several sessions asks the Provider for the token of each session, one row after the other. On a GPU each ask is an upload of the rules, one or two launches and a download that waits for them. The loop itself is short: what costs is going back and forth.

With one session on an RTX 3060, a drawn step takes 0.23 ms longer than a greedy one, of which 0.07 ms is the draw on the host ([run 51589936510](https://github.com/astorise/Magnetar/actions/runs/51589936510)). The rest is one more launch, a larger upload and their waits. Eight sessions that draw pay for it eight times in each pass.

## What Changes

- `ProviderExecutionApi::select_rows` asks for the token, or the candidates, of several rows of the logits together. By default it asks for them one after the other with the two methods that exist, so nothing changes for a Provider that does not implement it.
- The Runtime asks for all rows of a shared pass in one call. A session alone goes the same way with one row.
- The CUDA Provider answers with one upload, two launches at most and one download, whatever the rows look for.

## Capabilities

### Modified Capabilities

- `continuous-batching`: how the rows of a shared pass are asked for.

## Impact

- `magnetar-provider-api`: one method with a default, and the two types of its request and answer. No implementation breaks.
- `magnetar-runtime`: the selection after a replay. Nothing changes in the public API.
- `magnetar-provider-cuda`: the kernels of both selections, which become one pair for any number of rows.

## Dependencies

- `keep-sampling-on-device`: what is asked for in a row, and what settles it.
- `select-shared-rows-on-device`: the shared pass whose rows are selected on the Device.

## Compatibility and authority

Each session gets the token it had: the Provider answers each row as it does alone, and the Runtime checks each answer as before.

## Non-goals

- Drawing on the Device: the host still draws from the candidates.
- Rows of a verification pass.
- Launching the selection together with the next pass.
