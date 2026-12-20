## 1. Scope and compatibility

- [x] 1.1 (initial profile: Qwen1.5-MoE-A2.7B, see design.md) Reconcile F02, F05, B09 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [x] 1.3 (`model-config.mixture-of-experts`, WIT 1.5.0, additive) Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. F02 Complete MoE model execution

- [ ] 2.1 Implement F02: MoE Components SHALL represent router, top-k, expert/shared-expert graphs and lifecycles through portable Capabilities while Runtime owns residency and Providers own execution.
- [ ] 2.2 Add the positive conformance case: when a real MoE checkpoint performs prefill and multi-step decode, verify routing, combination weights, expert utilization and logits match the qualified reference.
- [ ] 2.3 Add the failure/isolation case: when routing produces invalid expert identities or insufficient admitted capacity, verify validation fails or uses an explicitly supported fallback before any invalid expert access.
  - Partial: `magnetar-runtime/src/moe_expert_cache.rs` refuses out-of-range layer/expert ids and over-capacity routings with named errors before any lookup or load (tests in `magnetar-runtime/src/tests/moe_expert_cache_tests.rs`). Remaining: a live Model Component/Provider routing path that calls it, and the fallback decision for a real MoE checkpoint (Qwen1.5-MoE-A2.7B).

## 3. F05 Trace driven expert residency

- [ ] 3.1 Implement F05: MoE expert caching SHALL use validated traces, hot-layer pinning and top-k prefetch under explicit admission and completion-safe staged buffers.
  - Partial: a pure, deterministic policy in `magnetar-runtime/src/moe_expert_cache.rs` (hot-layer pinning under a pin budget, top-k prefetch ranked from past steps of a validated trace, size admission, LRU/LFU eviction with a hold window, per-step transfer and staged-byte bounds, caller-unit costs). Remaining: a live Provider caller that issues the loads and prefetches, completion-safe staged buffers (transfers complete inside the call today), and the Provider-side memory accounting. Not ticked: no live caller exists.
- [ ] 3.2 Add the positive conformance case: when a real expert access distribution drives a fixed-budget policy, verify useful hit rate, misprefetch, I/O stalls and imbalance are compared against baseline policies.
- [ ] 3.3 Add the failure/isolation case: when routing shifts abruptly or prefetched experts are unused, verify bounded eviction/hysteresis protects active experts and prevents runaway transfer or memory use.
  - Partial: synthetic-trace tests cover pinned and in-flight protection, the hold window, the abrupt-shift transfer and staged bounds, misprefetch counting and LRU/LFU baselines with hand-computed hits. Remaining: the same checks driven by a real checkpoint's expert access distribution and a live Provider, and the comparison of useful hit rate, I/O stalls and imbalance against baselines on real hardware. Not ticked: no measured campaign exists.

## 4. B09 Quantized expert kernels

- [ ] 4.1 Implement B09: Providers SHALL qualify grouped quantized expert GEMM and fused dispatch/gather/scatter against the portable MoE routing and accumulation semantics.
- [ ] 4.2 Add the positive conformance case: when a supported top-k expert batch executes, verify outputs match unfused expert references including ordering, shared experts and quantization metadata.
- [ ] 4.3 Add the failure/isolation case: when expert routing is empty, skewed or contains unsupported packed layouts, verify the supported fallback or structured rejection preserves token ownership and never reads another expert buffer.

## 5. Qualification, rollout and documentation

- [x] 5.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.1). Carried there, not verified in this repository.
- [x] 5.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.2). Carried there, not verified in this repository.
- [x] 5.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.3). Carried there, not verified in this repository.
- [x] 5.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.4). Carried there, not verified in this repository.
- [x] 5.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.5). Carried there, not verified in this repository.
- [x] 5.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.6). Carried there, not verified in this repository.
- [x] 5.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.7.7). Carried there, not verified in this repository.
