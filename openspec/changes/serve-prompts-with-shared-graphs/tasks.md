## 1. Runtime

- [x] 1.1 Bound the graphs of shared lengths and those of exact prompt lengths apart. Tests: a run of unusual lengths evicts no shared graph, each bound holds, a served length counts as exact once nothing is served.
- [x] 1.2 Give a served prompt the graph of its longest pass, and no graph of its own length. Tests: answers of prompts of 1 to 20 tokens against the generation loop at exact lengths, and the lengths that were built.
- [x] 1.3 Run each pass with the shortest shared graph that holds it. Tests: the last pass of prompts of several remainders.
- [x] 1.4 Keep out of the pool and of the recordings what is padded beyond the buckets.
- [x] 1.5 Keep a graph that a running request had to build again.

## 2. Measurement

- [x] 2.1 Measure a service on a GPU with 1, 2 and 4 clients before and after. The table is in `design.md`: +12 %, +21 % and +23 % tokens per second.
