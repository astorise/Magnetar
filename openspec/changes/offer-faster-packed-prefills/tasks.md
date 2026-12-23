## 1. CUDA Provider

- [ ] 1.1 Two terms as an option, off by default (astorise/Magnetar-provider-CUDA#99), with the conformance test that the default gives the three-term values bit for bit.
- [ ] 1.2 Int8 products as an option, off by default, with their conformance test on `Q8_0`, `Q4_K` and `Q6_K`.
- [ ] 1.3 Pin the Provider that has both.

## 2. Qualification

- [x] 2.1 Time to first token and 32 greedy tokens over 48 texts, on three checkpoints (run 51358293966, `design.md`).
- [ ] 2.2 The numbers of A3 for each option: 128 greedy tokens and the perplexity of the 128 tokens that follow each text; an option stays only if its perplexity change is at most 2 %.
