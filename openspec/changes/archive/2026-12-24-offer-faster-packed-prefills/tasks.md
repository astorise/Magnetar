## 1. CUDA Provider

Tests 1.1 and 1.2 name need a GPU: without one they return at once and report success. They run on the Provider's GPU runner: 252 passed on the pinned commit (astorise/Magnetar-provider-CUDA, run 51413804944).

- [x] 1.1 Two terms as an option, off by default (astorise/Magnetar-provider-CUDA#99, merged), with the conformance test that the default gives the three-term values bit for bit.
- [x] 1.2 Int8 products as an option, off by default (astorise/Magnetar-provider-CUDA#101, merged), with their conformance test on `Q8_0`, `Q4_K` and `Q6_K`.
- [x] 1.3 Pin the Provider that has both (`repositories.lock`, 2738eea4 at the time; the pin has moved since).

Two scenarios of the specification had no test when the change was finished: precise projections win over both options, and int8 products leave a format they do not read alone. astorise/Magnetar-provider-CUDA#111 adds both (`precise_projections_win_over_the_faster_packed_prefills`, and the `Q5_K` case of `int8_long_prefills_against_packed_weights_match_reference_cpu`). They passed on the GPU runner at `49323f84` (astorise/Magnetar-provider-CUDA, run 51540668583) and at that change's last commit, `ee4f77fc` (run 51545285316).

## 2. Qualification

- [x] 2.1 Time to first token on three checkpoints (run 51358293966, `design.md`).
- [x] 2.2 The numbers of A3 for each option over 48 texts and three checkpoints: 128 greedy tokens, and the perplexity of the 128 tokens that follow, whose change must be at most 2 %. The largest is +0.45 %, Qwen2.5 0.5B with int8, measured twice with the same result: run 51449843435 is green. Mistral 7B and Gemma 4 E2B were measured in run 51367029693, whose three measurements passed and whose job is red for a control that ran after them (`design.md`).
