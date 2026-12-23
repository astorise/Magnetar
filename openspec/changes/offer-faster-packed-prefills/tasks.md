## 1. CUDA Provider

- [x] 1.1 Two terms as an option, off by default (astorise/Magnetar-provider-CUDA#99, merged), with the conformance test that the default gives the three-term values bit for bit.
- [x] 1.2 Int8 products as an option, off by default (astorise/Magnetar-provider-CUDA#101, merged), with their conformance test on `Q8_0`, `Q4_K` and `Q6_K`.
- [x] 1.3 Pin the Provider that has both (`repositories.lock`, 2738eea4).

## 2. Qualification

- [x] 2.1 Time to first token on three checkpoints (run 51358293966, `design.md`).
- [x] 2.2 The numbers of A3 for each option over 48 texts and three checkpoints: 128 greedy tokens, and the perplexity of the 128 tokens that follow, whose change must be at most 2 %. The largest is +0.45 % (run 51367029693, `design.md`).
