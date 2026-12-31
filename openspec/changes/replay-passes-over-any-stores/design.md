## Context

A recording repeats captured work. Under `decode-sessions-in-one-pass` a replay could change one thing, an offset added to every position. So the recording named the stores it filled and how far ahead of each other the sessions were.

The passes of a service were counted by group on the load of `serve-prompts-with-shared-graphs`: up to six answers per session, sessions that come and go. The rules were then compared by simulation on that sequence of groups, with the times of the GPU run.

## Decisions

### D1. A replay names the stores and gives the positions

`replay_step_on` takes pairs: a captured store, and the one in its place. The positions come with the inputs, since the pass reads them from one (D2 of `decode-sessions-in-one-pass`). A store that no pair replaces is used itself, and one that is replaced may have been released since.

### D2. A store may be smaller than the captured one, never larger

The captured work covers as many rows as the captured store has. Over a smaller store it ends at the session's own rows: what lies past them is masked for a row, as it is in any store that is not full. Over a larger one it could miss rows. So a recording fits every store that is no larger than its own, row by row.

### D3. The largest stores come first

A pass sorts its sessions by the size of their stores. Two groups of as many sessions can then be compared row by row, and the recording of the group with the largest stores serves the most groups. When more sessions decode than a pass takes, they are sorted before they are split: the first pass has the largest stores, and the others replay its recording.

### D4. One recording for each number of sessions

The key of a recording is the graph, the pinned Kernels and the adapters. The graph depends on the number of rows, so there is one recording for each number of sessions. A group whose stores do not fit has the pass captured again at once, without a pass node by node: the intermediates are in place. The new recording replaces the old one.

Keeping several sizes for each number was simulated too. It saved nothing measurable: sizes are powers of two, so the largest is reached after a few groups.

Eight recordings are held, the ones last used, and fewer when they hold more than 1 GiB together (`MAGNETAR_PREFILL_REPLAY_BYTES`, D8 of `decode-sessions-in-one-pass`). Each holds its intermediates and its logits. They no longer end with the sessions, so they are given back when the Device runs short of memory, before a prompt is made to wait. A pass whose capture failed is remembered as one of the eight.

### D5. No recording without the new methods

A Provider that replays only on the captured stores would need the old rule beside the new one. Such a Provider runs these passes node by node.

The Providers that `repositories.lock` pins have neither the by-row operators nor these methods: with them nothing here runs, and the sessions decode one by one. The operators are in [astorise/Magnetar-provider-CPU#66](https://github.com/astorise/Magnetar-provider-CPU/pull/66) and [astorise/Magnetar-provider-CUDA#158](https://github.com/astorise/Magnetar-provider-CUDA/pull/158). The two methods are on the branch `claude/replay-over-other-stores` of each, tasks 3.1 and 3.2.

### D6. The check is written once

`CapturedRowStores` gathers, while the invocations of a pass are captured, the stores of each row and everything else they touch. It then checks a replay: each store exists, has the captured width, no more rows than captured and room at its row's position, serves one row, and is read by nothing else. A Provider that implements `replay_step_on` is meant to use it, and the test Provider of the Runtime does.

The Runtime cannot tell whether a Provider made this check, so it relies on its own. It gives each row the stores of that row's session and no others. Before it asks for a replay, it has seen that each store exists, has no more rows than the captured one and has room for one more, and that each session is in the pass once. What is left to the Provider is what any Kernel is trusted with: to read and write the stores it was given. Each Provider shows it with its own tests, against sessions that decode alone.

It has two parts. Where the stores go stays true for as long as the Provider's tensors do not change, and the rows' positions change at every step. The groups of a service mostly replay several times in a row, so a Provider may keep the first part. The CUDA Provider does: it counts the changes of its table of buffers, and looks at the stores again only when the count moved.

### D7. How a Provider moves a store is its own business

The CPU Provider runs its recorded calls over the stores it is given. The CUDA Provider captures a graph whose Kernels read an address shift for each store beside the position they already read from the Device. A replay writes those numbers and launches the graph. The alternative was to change the arguments of the graph's nodes, one driver call for each Kernel that touches a store.

## Measurement

`Qwen2.5-0.5B-Instruct` through Magnetar-server on one RTX 3060. Clients ask one question after the other, 40 s for each number of clients. One job ran the server before, after, after and before ([run 52868726712](https://github.com/astorise/Magnetar/actions/runs/52868726712)). Before is the head of `select-shared-rows-on-device` with the CUDA Provider at 5d6ca52. After is this change with the CUDA Provider at 2cb531c. Both carry the same counters.

| Clients | Tokens per second, before | After | Time lost to passes that were not replayed, before | After |
| --- | --- | --- | --- | --- |
| 1 | 205.3 and 205.0 | 208.5 and 208.3 (+2 %) | 2.8 % | 2.8 to 2.9 % |
| 2 | 282.5 and 282.3 | 304.6 and 304.8 (+8 %) | 9.2 to 9.3 % | 4.2 to 4.3 % |
| 4 | 368.5 and 371.1 | 443.9 and 443.6 (+20 %) | 18.3 to 18.4 % | 3.0 % |

The time lost is what the captures and the passes node by node took beyond replays of as many rows. At four clients, 37 shared passes were captured in place of 272 and 274. At two clients, most of what remains is the steps of a session that is alone for a while: those recordings still belong to one session's stores.

A first version looked at every store at each replay. It gave +4 % and +16 % ([run 52863865434](https://github.com/astorise/Magnetar/actions/runs/52863865434)): the host spent 0.53 ms before each replay of four rows, where it had spent 0.19 ms. Keeping the first part of the check (D6) brought that to 0.17 ms. It serves the replays of a lone session too, which is the gain at one client.

## Risks

- A recording holds the intermediates of the largest number of sessions for as long as the model is loaded, or until memory is short.
- A captured store with many rows makes every replay launch the work of that many rows. Chunks past the end of a session return at once, but they are launched.
