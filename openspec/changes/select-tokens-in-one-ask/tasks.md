## 1. Runtime

- [x] 1.1 Let a Provider select several rows in one call, one after the other by default. Test: the answers of the first rows are kept up to the first that is missing or does not settle its step.
- [x] 1.2 Ask for the rows of a shared pass in one call. Test: sessions with different rules get the tokens they get alone, and the Provider is asked once a pass.

## 2. Provider

- [ ] 2.1 Answer it in one submission in the CUDA Provider. Test on a GPU: each row of a grouped ask gets the answer of a selection by the host.

  Written, with its test, on the Provider's branch `claude/select-several-rows`. The box is ticked when it is merged and pinned: until then, the pinned Provider answers for one row at a time.
- [ ] 2.2 Pin it.

## 3. Measurement

- [x] 3.1 Measure a service on a GPU with 1 to 8 clients, rows asked for one by one and together: throughput, and the same answers.
