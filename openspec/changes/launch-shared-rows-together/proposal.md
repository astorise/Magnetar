## Why

The CUDA Provider runs a by-row operator as each session's own step runs: a rotation, two cache writes, a split and a merge of the attention for each row. With the rotation of Q and that of K, a layer makes 6 launches for one session and 24 for four, over 24 layers in `Qwen2.5-0.5B-Instruct`.

On an RTX 3060, the replayed step of one session takes 4.0 ms, of which 3.4 ms are its matmuls. The replayed pass of four takes 5.9 ms, of which 4.3 ms are matmuls ([run 52897828553](https://github.com/astorise/Magnetar/actions/runs/52897828553), and [run 52895061776](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52895061776) for the matmuls). What is left, 0.6 ms for one session and 1.6 ms for four, grows with the number of launches while each uses a small part of the card.

## What Changes

- The CUDA Provider launches the rotation, the cache writes, the split and the merge once for all the rows of a pass, up to the 16 that `attention-by-row` takes. A layer makes 5 launches however many sessions share it.
- Each row keeps the bits of its session's own step.
- A replay over other stores writes fewer words: a row's position and stores once a layer for its writes and its attention.

## Capabilities

### Modified Capabilities

- `continuous-batching`: how the CUDA Provider launches the rows of a shared pass.

## Impact

- `Magnetar-provider-CUDA` only: Kernels that take a table of rows, and one module that launches them. The Kernels that serve one session go back to what they were before `replay-passes-over-any-stores`.
- No change to the Provider API, to the operators or to the Runtime.

## Dependencies

- `decode-sessions-in-one-pass`: the by-row operators.
- `replay-passes-over-any-stores`: the words that a replay gives each row.
- `run-short-prompts-on-tensor-cores`: the measurement starts from it.

## Compatibility and authority

The results are the same, bit for bit. The Runtime decides which sessions share a pass, as before.

## Non-goals

- Compact KV stores: their sessions decode alone.
- The matmuls of a pass.
