## Context

`ComponentGraphCache` keeps, for one loaded model, the graphs of each length with their prepared plans. `ProductionLoadedModel::serve` runs prompts in chunks of at most `max_prefill_chunk_tokens` rows (256 in Magnetar-server).

Before this change a served prompt of `n` tokens asked for two pairs of graphs: the pair of its bucket or of `n` rows, and the pair of its chunks when it had several. The first one's prefill graph never ran then: only its decode graph and its plan served.

A probe compared the decode graphs of prompts of 5, 8 and 16 tokens: they differ in their name only. The decode graph of any length therefore gives the same tokens.

## Decisions

### D1. Two classes in the cache

A length is shared when requests of different lengths run its graph: a prompt bucket, the chunk of the generation loop, a length of a served pass, a pass over several rows. The other lengths are those of one prompt.

Each class evicts its own least recently used graph: 32 shared lengths, 8 exact ones. One bound of 32 for all would be simpler, and a run of long unusual prompts through `generate` would still evict the shared graphs.

By default a service meets 21 shared lengths: 10 buckets, the 4 multiples of 32 from 160 to 256, and 7 passes of 2 to 8 rows. The generation loop adds its chunk of 2,048. An operator who configures more than 32 gets the least recently used ones evicted, as before. The bounds are numbers of graphs, not bytes.

### D2. A served prompt takes the length of its longest pass

`serve` tells the cache the longest pass, and the end of the serving withdraws it. Meanwhile the length of a prompt is:

- its bucket, when one holds it;
- the longest pass, when the prompt runs in several;
- otherwise the next multiple of 32, at most the longest pass. Without buckets, it is the prompt's own length: `MAGNETAR_PREFILL_REPLAY=0` turns off the padding of every prompt that runs in one pass. One that runs in several still takes the longest pass (D4).

The session is then prepared against the same pair that runs its passes. The engine asks the same function at each step, so the plan and the graph agree.

A multiple of 32 adds 16 rows on average to a prompt of 129 to 256 tokens. On the CPU used for development that costs about as much as the 70 ms it saves; on the GPU it costs nothing that shows.

### D3. Those lengths are padded, not recorded

A prompt padded to a bucket also takes pooled KV stores, and its pass is recorded: the intermediates of a recorded pass stay in Device memory. For 256 rows of a 7B model that would be over 2 GiB. A prompt padded to a longer length therefore keeps stores of its own and runs node by node, as it did at its exact length.

### D4. The last pass is as short as its rows

The span prefill fixed one length for all the passes of a prompt, and padded the last one to it. Now each pass takes the shortest shared length that holds it. The stores already leave room for the longest pass, and the session's prefill plan follows the graph, under the kernels the session is pinned to.

Without buckets, the last pass keeps the longest length, as before this change. It cannot do without padding: at its exact length it would need a graph of its own.

The padding of a last pass may take positions past the model's context. No row of the prompt reads what those rows compute, and the stores have room for them.

The generation loop keeps one graph for every pass, as `chunked-prefill` requires.

### D5. A graph that is missing is kept once built

The engine builds the graph of a request that no longer finds it. It did not keep the result, so such a request would have built it at each step. No measurement showed it. It keeps the result now.

## Measurement

`Qwen2.5-0.5B-Instruct` through Magnetar-server on one RTX 3060, for 40 s with each number of clients. A client asks its next question when it has its answer. The questions have 0 to 40 short notes, up to about 700 tokens, and the answers 40 to 200 tokens. Before: [run 52819278187](https://github.com/astorise/Magnetar/actions/runs/52819278187). After: [run 52825732384](https://github.com/astorise/Magnetar/actions/runs/52825732384).

| Clients | Tokens per second | Answers | Opening the sessions |
| --- | --- | --- | --- |
| 1 | 184.1, then 205.3 (+12 %) | 75, then 83 | 4.15 s, then 0.31 s |
| 2 | 195.5, then 235.7 (+21 %) | 86, then 102 | 6.30 s, then 0.29 s |
| 4 | 253.8, then 312.6 (+23 %) | 105, then 130 | 7.04 s, then 0.27 s |

There is one run of each. The rest of the gain comes from what no longer waits: with several clients, a session that opens holds back all the others.

The last pass of a long prompt takes 17 to 20 ms there, where it took 31.

On a 4-core CPU the rate stays the same with 2 clients (29.5, then 29.3 tokens per second) and with 4 (33.9, then 33.8), because the passes take nearly all the time. Its one-client figures are not comparable: the same 256-row passes took 1.37 s in one run and 0.91 s in the other. A last pass of 2 rows takes 0.08 s there, where it took over 1 s.

## Risks

- The first request of each length still waits for its graph. A service that has just started meets up to 21 of them.
- A pass of another length may select another kernel on a GPU, whose rows differ within the tolerance the Provider is qualified for. That is so for buckets already.
