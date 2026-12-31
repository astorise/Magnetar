## Why

Before a prompt runs, the Runtime needs the graphs of its length: the Component builds them, the fusions rewrite them, and a plan is prepared. That takes 120 ms on the i7-7700 of the GPU runner, and nothing else runs meanwhile. A cache of eight lengths is there to avoid it.

A service defeats that cache. Ten prompt buckets, the chunks and the passes over several rows make about twenty lengths that requests share, and each prompt of more than 128 tokens adds its own. With four clients asking one question after another on an RTX 3060, opening their sessions takes 7.0 s of 40.6 s ([run 52819278187](https://github.com/astorise/Magnetar/actions/runs/52819278187)).

The last pass of a long prompt has a cost of the same kind: two rows left over run a graph of 256 rows. That is 31 ms instead of 20 on that GPU, and over a second on a CPU.

## What Changes

- The cache keeps the graphs of shared lengths apart from those of exact prompt lengths, each with its own bound. Unusual lengths no longer evict the graphs that every request uses.
- While sessions are served, no prompt has a graph of its own length. A prompt of several passes prepares the graph of its passes only. One that is longer than every bucket and runs in one pass is padded to a multiple of 32 rows.
- Each pass of a served prompt runs the shortest shared graph that holds its rows, the last one included.
- A request whose graph left the cache builds it once more, and not at each of its steps.

## Capabilities

### Modified Capabilities

- `continuous-batching`: the lengths that the passes of a served prompt may have.
- `optimized-prepared-plans`: what the cache of Component graphs keeps.

## Impact

- `magnetar-runtime`: the graph cache, the served sessions and the step API's spans. Nothing changes in the public API.
- Memory: a graph pair of `Qwen2.5-0.5B-Instruct` (24 layers) takes 3 MiB of host memory. By default a service meets 14 lengths of prompts, a pair each, and 7 of passes over several rows, a single graph each: about 50 MiB, where the eight pairs kept before took 24. The bounds allow 40 pairs, 120 MiB. It grows with the number of layers.

## Dependencies

- `serve-continuous-batches-with-qos`: the served sessions and their chunks.
- `decode-sessions-in-one-pass` and `speculate-in-served-sessions`: the passes over several rows, whose graphs share the cache.

## Compatibility and authority

No WIT interface changes: a Component is asked for fewer lengths. `MAGNETAR_PREFILL_REPLAY=0` still means that a prompt of one pass is not padded.

## Non-goals

- The generation loop (`generate`, `generate_streaming`): its prompts keep their exact length above the largest bucket, and its chunks keep theirs.
- Recording the passes of more than 128 rows. Their intermediates would stay in Device memory, which a large model does not have to spare.
- A faster fusion or a faster Component build.
