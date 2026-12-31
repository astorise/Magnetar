## 1. CUDA Provider (its own repository)

- [x] 1.1 Compute the pipelined matmuls in blocks of 32 x 32 to 64 x 64 outputs, chosen from the shape and the card. Tests: the choice, and each block against the Reference CPU.
- [x] 1.2 Round the sums at least every 64 inners. Test: sums of 10,240 products of one sign.
- [x] 1.3 Take the products of 17 to 63 rows whose dimensions are multiples of 8, with three terms an activation. Tests: the same, and rows of a pass of 16 against one-row passes.
- [ ] 1.4 Pin it.

## 2. Measurement

- [x] 2.1 Time candidate blocks on a GPU, and their errors, before the choice.
- [x] 2.2 Time a prompt pass before and after.
- [x] 2.3 Measure a service with 1, 2 and 4 clients before and after.
- [ ] 2.4 Hold prompts of 24 to 512 tokens to A3 on a real checkpoint, against the CUDA cores: the same 128 greedy tokens and the perplexity. Record what the Kernels before gave from 64 tokens.
