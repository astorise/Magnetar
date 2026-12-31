## 1. Runtime

- [x] 1.1 Let a row name the columns it allows, and check the answers against them. Test: random requests with a mask, a list of allowed tokens or both get what the whole row gives, bit for bit, and an answer outside the mask is not used.
- [x] 1.2 Ask for every allowed token when there are few. Test: up to 256 of them settle any valid request.
- [x] 1.3 Select the tokens of a constrained session on the Device. Test: constrained and other sessions share replayed passes without any logits read to the host, and each gets the answer it gets alone. The same in the generation loop.

## 2. Provider

- [ ] 2.1 Read the list in the CUDA Provider's kernels. Test on a GPU: rows with few, most or all columns allowed, asked for together, get what a selection on the host gives.
- [ ] 2.2 Pin it.

## 3. Measurement

- [ ] 3.1 Measure a service on a GPU with constrained clients, alone and beside others, before and after: throughput, and the same greedy answers.
