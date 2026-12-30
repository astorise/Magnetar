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

- Recorded passes (design D8) are written in the Runtime: a group of sessions runs its first pass node by node, captures the second one and replays it. Evidence, on a test Provider that captures steps and refuses a recording whose storage was replaced: `session_steps/tests/shared_replay_tests.rs`, where every logits row is compared bit for bit with the same session alone on the Reference CPU. What a replayed pass gains over one run node by node is given below for a CPU, and is not measured yet on a GPU.
- `ProductionLoadedModel::sessions_per_decode_pass` says how many sessions one pass serves on a loaded model, or why each decodes alone. A service can report it (5.2).
- The optimized CPU Provider has both operators on a branch of its own repository (`claude/run-rows-of-several-sessions`), which needs this change on `main` to build in its CI. Tasks 3.1 to 3.3 are ticked once it is pinned here. A row of either operator has the bits of its session's own step there, and is tested for it. A whole pass need not: the vector Kernels round a dense product of several rows and one of a single row differently. On a three-layer test model, the logits of a pass and of the lone steps differ by at most 1.6e-5, and the greedy tokens are the same.

Measured through the server, `Qwen2.5-0.5B-Instruct`, four cloud cores, answers of 60 tokens asked at once, median and range of 5 repeats, in pieces of text per second:

| Answers at once | Each session alone | One replayed pass | Node by node (other runs) | Replayed (same other runs) |
|---|---|---|---|---|
| 1 | 30.5 (23.8–37.3) | 34.1 (27.1–40.5) | 25.9 (25.6–37.2) | 27.9 (23.1–39.5) |
| 2 | 29.4 (26.4–36.0) | 47.2 (42.6–53.1) | 34.3 (32.2–45.6) | 41.4 (37.8–56.5) |
| 4 | 29.9 (28.9–35.8) | 80.8 (71.2–85.0) | 60.5 (54.4–81.9) | 73.2 (62.8–89.7) |
| 8 | 27.3 (23.6–32.6) | 105.2 (90.3–119.8) | 88.2 (68.1–102.2) | 96.1 (72.6–122.7) |

Every answer has the text the same request gets alone. The machine is noisy: the gain of sharing a pass is far beyond the ranges, that of replaying it is within them, and a lone answer shows no difference. Sharing is therefore to stay on wherever the CPU Provider offers the operators.
