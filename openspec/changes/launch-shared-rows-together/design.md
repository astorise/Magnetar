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

MEASURE

## Risks

- The structure must be laid out alike in Rust and in CUDA C++: 8-byte fields only, their size and the number of rows checked by a test without a Device, and each field by the tests on one.
- A pass whose rows have stores of very different sizes launches blocks that do nothing. The Runtime orders sessions by the size of their stores before it splits them into passes.
