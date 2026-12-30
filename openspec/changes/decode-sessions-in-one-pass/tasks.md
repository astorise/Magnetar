## 1. Operators and Reference CPU

- [x] 1.1 Define `rope-by-row` and `attention-by-row` in the catalog, with the reading and the checks of an invocation in `magnetar-provider-api`.
- [x] 1.2 Implement both on the Reference CPU. Tests: each row equals its session's own `rope` and `attention`; nothing is written when a check fails.
- [x] 1.3 Refuse both in a Component's graph.

## 2. The pass

- [x] 2.1 Build the graph of a pass from the Component's extend graph, and refuse a graph it does not know how to share. Tests over a real Component's graph.
- [x] 2.2 Run the decode step of several sessions in one pass. Tests: logits equal to a lone step bit for bit, sessions that join and leave, a session whose token cannot commit, another precision, two sets of pins, a revocation.
- [x] 2.3 Leave every session unchanged when a pass fails.
- [x] 2.4 Use the pass in the serving loop. Tests: the tokens of each request alone, one pass per adapter set, a failed pass that costs no answer.

## 3. Optimized CPU Provider (its own repository)

- [ ] 3.1 Implement both operators, with the Reference CPU as the oracle.
- [ ] 3.2 State whether a row of a pass equals the lone step there, and test it.
- [ ] 3.3 Measure 1, 2, 4 and 8 sessions of a real checkpoint, with and without the pass, and decide the default.

## 4. CUDA Provider (its own repository)

- [ ] 4.1 Implement both operators, positions bounded in the Kernel, with the captured decode steps kept.
- [ ] 4.2 State whether a row of a pass equals the lone step there, and test it.
- [ ] 4.3 Measure 1, 2, 4 and 8 sessions of a real checkpoint on the GPU, with and without the pass, and decide the default.

## 5. Service

- [ ] 5.1 Pin the Providers and measure the service with several clients.
- [ ] 5.2 Report to the operator of a service whether its model shares passes, and why not.

## Implementation status (2026-12-30)

- Recorded passes (design D8) are written in the Runtime: a group of sessions runs its first pass node by node, captures the second one and replays it. Evidence, on a test Provider that captures steps and refuses a recording whose storage was replaced: `session_steps/tests/shared_replay_tests.rs`, where every logits row is compared bit for bit with the same session alone on the Reference CPU. What a replayed pass gains over one run node by node is given below, for a CPU and for a GPU.
- `ProductionLoadedModel::sessions_per_decode_pass` says how many sessions one pass serves on a loaded model, or why each decodes alone. A service can report it (5.2).
- The optimized CPU Provider has both operators in [astorise/Magnetar-provider-CPU#66](https://github.com/astorise/Magnetar-provider-CPU/pull/66). Tasks 3.1 to 3.3 are ticked once it is pinned here. A row of either operator has the bits of its session's own step there, and is tested for it. A whole pass need not: the vector Kernels round a dense product of several rows and one of a single row differently. On a three-layer test model, the logits of a pass and of the lone steps differ by at most 1.6e-5, and the greedy tokens are the same.

Measured through the server on `Qwen2.5-0.5B-Instruct`, answers asked at once, in pieces of text per second, all sessions together: median and range ([run 52840970415](https://github.com/astorise/Magnetar/actions/runs/52840970415)). One server binary runs as three processes, and `tools/measure_shared_pass.py` of the branch `claude/measure-replays-of-a-pass` asks them in turn. The binary holds this change's code at 288a980e, a switch that chooses the column, and the operators of [astorise/Magnetar-provider-CPU#66](https://github.com/astorise/Magnetar-provider-CPU/pull/66) and [astorise/Magnetar-provider-CUDA#158](https://github.com/astorise/Magnetar-provider-CUDA/pull/158), neither pinned here.

RTX 3060, answers of 300 tokens, 5 repeats:

| Answers at once | Each session alone | One pass, node by node | One pass, replayed |
|---|---|---|---|
| 1 | 232.5 (231.8–235.6) | 229.7 (228.5–235.7) | 229.8 (228.6–235.7) |
| 2 | 233.3 (231.8–234.6) | 131.6 (128.8–139.3) | 297.7 (290.7–311.7) |
| 4 | 233.2 (232.4–234.5) | 230.8 (226.6–231.3) | 458.8 (448.0–468.1) |
| 8 | 181.7 (180.1–185.6) | 352.1 (243.3–367.6) | 464.3 (315.8–484.3) |

i7-7700 limited to 3 CPUs, answers of 60 tokens, 7 repeats:

| Answers at once | Each session alone | One pass, node by node | One pass, replayed |
|---|---|---|---|
| 1 | 22.5 (22.4–23.2) | 23.0 (22.7–23.7) | 23.4 (23.0–24.2) |
| 2 | 22.3 (22.2–22.8) | 34.0 (32.9–34.6) | 41.2 (39.4–41.5) |
| 4 | 22.3 (22.3–22.6) | 60.9 (59.5–61.6) | 72.6 (71.2–73.5) |
| 8 | 21.7 (21.1–22.3) | 84.0 (74.5–89.1) | 99.2 (91.7–102.9) |

- Every answer has the text the same request gets alone.
- A lone answer shares nothing, so its three columns measure the same thing.
- On the GPU the replay is what makes sharing pay: run node by node, a pass of 2 loses 44 % and one of 4 gains nothing. Replayed, they gain 28 % and 97 %. At 8 the ranges of the two kinds of pass overlap.
- On the CPU, replaying adds 18 to 21 % to a shared pass, beyond the ranges from 2 answers on.
- An earlier version of the CUDA operators lost 34 % at 2 answers, replayed ([run 52754373607](https://github.com/astorise/Magnetar/actions/runs/52754373607)). [astorise/Magnetar-provider-CUDA#156](https://github.com/astorise/Magnetar-provider-CUDA/pull/156) has since given products of a few rows their own Kernels.
- Tasks 3.1 to 3.3 and 4.1 to 4.3 stay open until the two Providers are pinned here.
