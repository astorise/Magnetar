## Decisions

### D1. A table of rows goes to the launch by value

What differs from one row to the other is its position, the addresses of its session's two stores and the number of chunks of keys its attention is split into. A launch takes them for 16 rows in a structure of 520 bytes, among its parameters. A captured launch keeps them. No buffer on the Device holds them, so none has to be allocated or filled before a pass that is not replayed.

What a replay adds to them stays in the table of `replay-passes-over-any-stores`: three words for each row, read by the write, the split and the merge of a layer.

### D2. The blocks of a row are those of its own launch

The body of each Kernel is the one that serves one session. A dimension of the grid gives the row: the split has one block for each chunk, KV head and row, the merge one for each head and row. A row with a smaller store than the largest has fewer chunks, and its other blocks end at once. So a row is computed in the same order and with the same operations as alone, and has the same bits.

The partial results of a row follow those of the row before, at a distance set by the largest store of the pass. They need as many times more room as there are rows. A capture refuses to allocate, as before: the pass that runs node by node before it has already grown the buffer.

### D3. One Kernel writes K and V

Both are new rows of the same width, so one launch writes them.

### D4. The Kernels of one session no longer move their stores

`replay-passes-over-any-stores` made these Kernels add a word to the addresses of their stores, only because a by-row operator launched them. They are again what they were.

## Measurement

On an RTX 3060, commit `a68443d` of the CUDA Provider against `de259bb` ([run 52904624154](https://github.com/astorise/Magnetar/actions/runs/52904624154)). Both replay a recording over any stores.

The rotation, cache writes and attention of the 24 layers of `Qwen2.5-0.5B`, in a captured pass, in ms. `shared_rows_times` prints them:

| Sessions | 256 rows, together | each alone | 2,048 rows, together | each alone |
| --- | --- | --- | --- | --- |
| 1 | 0.28 | 0.27 | 0.34 | 0.35 |
| 2 | 0.28 | 0.54 | 0.62 | 0.86 |
| 4 | 0.32 | 1.08 | 0.96 | 1.71 |
| 8 | 0.35 | 2.18 | 1.51 | 3.39 |
| 16 | 0.55 | 4.68 | 2.74 | 6.78 |

`magnetar-server` with 1 to 8 clients that ask one question after the other for 30 s. Each version ran twice, in the order before, after, after, before:

| Clients | Tokens/s before | after | Gain | Replayed pass of all clients, ms |
| --- | --- | --- | --- | --- |
| 1 | 211.9, 212.1 | 213.1, 212.9 | +0.5 % | 4.0 → 4.0 |
| 2 | 315.2, 315.1 | 333.8, 333.6 | +5.9 % | 4.8 → 4.4 |
| 4 | 470.4, 467.4 | 525.1, 524.9 | +12.0 % | 5.9 → 5.0 |
| 8 | 495.6, 497.8 | 592.0, 590.2 | +19.0 % | 10.0 → 7.9 |

## Risks

- The structure must be laid out alike in Rust and in CUDA C++: 8-byte fields only, their size and the number of rows checked by a test without a Device, and each field by the tests on one.
- A pass whose rows have stores of very different sizes launches blocks that do nothing. The Runtime orders sessions by the size of their stores before it splits them into passes.
