## Context

A decode step runs the Component's decode graph over one token. The Component's extend graph, which the Runtime already uses to verify draft tokens, runs `B` tokens at consecutive positions of one sequence, over the same stores. Only two of its operators relate a row to another or to a position: `rope`, whose `position_offset` is the position of the first row, and `attention`, which writes the rows into one history and lets each attend to it. Every other operator of a decoder computes row `i` of its output from row `i` of its activations and from weights.

## Decisions

### D1. The extend graph, with two operators replaced

The Runtime takes the extend graph of `B` rows and replaces `rope` by `rope-by-row` and `attention` by `attention-by-row`. The KV edges of the graph become `2 × B` store inputs per layer. Nothing is asked of the Component: its graph carries the model's own order of operations, and a new export would have to be written for every model.

The rewriting only accepts what it knows. An operator outside a fixed list, a matrix product of two activations, an attribute of `attention` the by-row form does not have, a history another operator reads, recurrent state or a graph input it cannot fill: any of these leaves the graph as it is, and its sessions decode alone. The answer is kept with the graph, so it is worked out once.

### D2. Positions are an input, not attributes

A Provider that captures a decode step replays it with other inputs. Positions held in attributes would make each step a new plan. The positions are one `[B]` tensor, read by both operators: a session's next position is also the number of rows its stores hold. They are whole numbers in f32, exact up to 2^24, and a larger one is refused.

### D3. One dispatch per layer, stores among the inputs

`attention-by-row` writes each row of K and V into its session's stores, then attends. A separate write operator would double the dispatches, and the rows must be in place before the attention reads them. The stores are declared as mutated inputs. The operator checks everything before the first write: shapes, room in each store, and that no two rows share a store.

An invocation takes at most 16 rows, so 36 inputs. A pass of more sessions is split.

### D4. A row equals the lone step

On the Reference CPU a row of a pass has the bits of the step its session would have run alone. The tests compare logits bit for bit, so any mixing of two sessions shows.

An optimized Provider may round a product of one row and a product of several rows differently, because it picks another code path. Its rows then differ from a lone step in the last bits, as prompt chunks already do. Each Provider says which of the two it gives when it adds the operators, and whether sharing is on by default there is decided on its measurements.

### D5. Which sessions share a pass

Sessions that await a decode step, run under the same pinned Kernels and the same adapter set, keep f32 histories in place on the same Provider and have room for a row. The serving loop groups the sessions of a step by pins and adapters, and runs one pass per group of two or more.

A session older than a Kernel revocation decodes alone: its own step applies the revocation policy, which may end it. A session at its limit makes its group decode alone for that step, and its own step reports the limit.

### D6. A pass that fails costs no answer

A pass writes only rows after those each session has committed. If it fails, no session has moved, and each runs its step alone, over the same row. The serving loop then runs 64 steps without a shared pass before it tries again, so a lasting failure costs one pass in 65 and not one per step.

### D7. Only the Runtime emits the operators

`attention-by-row` writes into its inputs. A Component that could emit it would name any tensor of its graph as a store, a weight included. The operator scope, which every Component graph is checked against, does not list either operator, so such a graph is refused.

### D8. A group of sessions replays its pass

A lone decode step is run node by node once, captured the second time and replayed from then on, by a Provider that captures steps. A pass run node by node each time could cost more than the replayed steps it stands for. A group therefore follows the same sequence.

A recording holds the stores it fills and where in each it writes, and a replay moves every position by the same number of rows. So a recording serves one group: the same graph, the same pinned Kernels, the same stores, and each session as many rows ahead of the first as when it was captured. A session that joins, leaves or runs a step more than the others makes another group. The order in which the sessions come does not matter, as the pass sorts them by store.

Each group has resources of its own for the inputs, the intermediates and the logits. Two groups that shared them would replace the storage the other's recording reads, and a Provider that checks it refuses to replay. This costs memory for each group, so only the last four that ran keep a recording, and fewer when they hold more than 1 GiB together, or what `MAGNETAR_PREFILL_REPLAY_BYTES` says: the bound of recorded prompts, counted apart. A recording goes with the stores it fills: with the request when they are the request's, and with the set when they are the pool's, so later requests in the same sets replay it.

A group whose capture failed runs its passes node by node and does not try again.

A pass that fails or panics half way leaves its sessions as they were. A capture it had begun is discarded even on a panic: the Provider would otherwise record whatever runs next. What the pass had allocated goes with the next pass that runs node by node, or with its requests.

`replay-passes-over-any-stores` replaces the rule of one recording for each group: one recording serves every group of as many sessions whose stores fit it.

## Alternatives not taken

- **A batch dimension in every tensor.** It is what a graph made for batching has. Every Component and every Kernel of every Provider would change.
- **Paged attention over a shared store.** The catalog names it, no Provider implements it for this use, and moving the histories into one store would change how sessions are admitted, exported and released.

## Risks

- A model whose graph is not rewritten gets nothing, silently. The refusal is a text in the graph cache, not yet reported to the operator of a service.
- A pass is as long as its longest history. A session with a short history waits for the others' attention.
- The gain is estimated from passes over one sequence. It is to be measured on each Provider (tasks 3.3 and 4.3).
