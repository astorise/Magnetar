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

- Recorded passes (design D8) are written in the Runtime: a group of sessions runs its first pass node by node, captures the second one and replays it. Evidence, on a test Provider that captures steps and refuses a recording whose storage was replaced: `session_steps/tests/shared_replay_tests.rs`, where every logits row is compared bit for bit with the same session alone on the Reference CPU. What a replayed pass gains over one run node by node is not measured yet.
