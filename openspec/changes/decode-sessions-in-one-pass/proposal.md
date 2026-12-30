## Why

`serve-continuous-batches-with-qos` lets sessions join and leave a running serving, but the steps of the sessions run one after the other on the Device. A second client no longer waits for the first one's answer, and the clients together get no more tokens than one would alone.

Both were measured on an RTX 3060 with Qwen2.5-0.5B-Instruct (Magnetar run 52689690487). The first token of a short question asked during a long answer goes from 2.06 s to 0.05 s. Four long answers asked at once get 229 pieces per second, against 231 when the server answers them one by one.

A decode step of one session reads every weight of the model to compute one row. A pass of several rows reads them once. On a 4-core container with the optimized CPU Provider and the same model, a pass of one row takes 22.8 ms and each further row adds about 2.8 ms: that was measured on passes that extend one sequence, whose products are the ones a pass over several sessions would run. Four sessions would then cost about 31 ms in one pass, against 91 ms in four.

## What Changes

- Two operators join the catalog, `rope-by-row` and `attention-by-row`. They are `rope` and `attention` over rows that belong to as many sessions: each row has its own position, and attends to the KV stores of its own session.
- The Runtime builds the graph of a shared pass from the extend graph the model's Component already gives, and runs the decode step of up to 16 sessions in it.
- Serving uses it for the sessions that decode at the same step. Sessions that cannot share a pass decode alone, as today.
- The Reference CPU implements both operators.

## Capabilities

### Modified Capabilities

- `continuous-batching`: one pass may run the decode step of several sessions, and each session's result stays its own.
- `operator`: the by-row forms of `rope` and `attention`, which only the Runtime emits.

## Impact

- `magnetar-core`: two catalog entries and their attribute schemas.
- `magnetar-provider-api`: the reading and the checks of a by-row invocation, shared by the Providers that implement it.
- `magnetar-runtime`: the graph rewriting, the pass, its use by the serving loop, the Reference CPU's Kernels.
- Provider repositories: a Provider that advertises neither operator keeps today's behaviour. The optimized CPU and CUDA Providers get theirs in their own repositories.

## Dependencies

- `serve-continuous-batches-with-qos`, whose serving loop runs the passes.

## Compatibility and authority

No WIT interface changes: a Component does not know the pass exists, and a graph in which it emits one of the two operators is refused. The Runtime decides which sessions share a pass and keeps every session's KV history. A Provider only computes the rows it is given.

## Non-goals

- Prompts in one pass. They stay one after the other, in chunks.
- Sessions of models with recurrent state, histories in a compact precision, tensor parallelism and layers split over several Devices. Those sessions decode alone.
- Speculative steps of several sessions in one pass.
