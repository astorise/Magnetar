## 1. Scope and compatibility

- [ ] 1.1 Reconcile B06, B07 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. B06 Qualified fused kernels

- [ ] 2.1 Implement B06: Providers SHALL qualify RMSNorm plus residual, RoPE plus QKV, SiLU/SwiGLU plus MatMul and epilogue fusion against the unfused graph with equivalent ordering, aliasing and dtype semantics.
  - Harness-level evidence only (not ticked, 2026-12-20): `magnetar-runtime/src/fusion_qualification.rs` (pure `qualify_pattern`) and `fusion_qualification_tests.rs` (32 tests) qualify the four existing passes (`matmul-bias`, `matmul-residual`, `silu-mul`, `gated-matmul`) against their unfused graphs on the Reference CPU Provider, over seeded tail-shape and large-magnitude inputs. The Reference CPU fused Operators are defined as the unfused pairs they replace, so the measured error is zero by construction. RMSNorm plus residual and RoPE plus QKV have no fusion pass and are not covered. No other Provider or Device is qualified.
- [ ] 2.2 Add the positive conformance case: when a validated fusion pattern is selected, verify fused outputs meet numerical tolerances and launches, synchronization and workspace are compared with the unfused path.
  - Not ticked (2026-12-20): no real checkpoint was run. The harness compares tolerance, launches, synchronization points and workspace on synthetic inputs only.
- [ ] 2.3 Add the failure/isolation case: when an alias, layout or shape violates the fusion preconditions, verify the unfused qualified path is selected and no partial graph rewrite is published.
  - Unit-level evidence only (not ticked): `magnetar-graph/src/graph_fusion/tests.rs` (11 tests). Each fusion of `matmul-bias`, `matmul-residual`, `silu-mul` and `gated-matmul` is refused on any aliased folded tensor, on a dtype, view, storage or layout mismatch, or on a shape mismatch, and the graph comes back byte-identical. The gate (`graph_passes::publish_rewrite`) rejects a candidate built over aliasing the caller no longer holds. Before this change, `graph_fusion` compared shapes only and accepted dtype/layout mismatches; five of these tests fail on the previous code.
  - Remaining: exercise the same refusals through a Provider on the runtime graph path (`graph_cache` `fuse`), check that the unfused qualified kernels are selected there, and run the matching conformance on a real Device. Not run in this change.

## 3. B07 Optimized attention profiles

- [ ] 3.1 Implement B07: Providers SHALL implement explicitly qualified FlashAttention-style or SDPA attention profiles covering GQA, masks, long contexts, prefill and incremental decode with declared workspace and dtype limits.
- [ ] 3.2 Add the positive conformance case: when supported GQA and masking cases execute through a real checkpoint, verify logits, KV growth, memory and phase latency match the profile acceptance criteria.
- [ ] 3.3 Add the failure/isolation case: when a mask, context length or head arrangement is unsupported, verify planning rejects that optimized candidate and retains a valid reference attention path.
  - Unit-level evidence only (not ticked): `magnetar-runtime/src/attention_profile.rs` (pure `plan_attention`) and `attention_profile_tests.rs` (25 tests). It names every rejection (phase, dtype, unsupported mask, empty shape, zero or mismatched heads, non-integral GQA grouping, group size, head dimension, empty or too long context, workspace overflow, workspace over headroom), keeps the reference path when nothing qualifies, and breaks ties by profile id. The declared profiles `flash-tiled-f32` and `sdpa-decode-f32` carry declared limits only.
  - Remaining: no Provider advertises these profiles and graph planning does not call `plan_attention`. Still to do: wire it into planning, run the profiles' kernels against the reference path, and run the positive case of 3.2 on a real checkpoint. The declared limits (4096 context, group 8, head dimensions 64 and 128, `f32`) are not measured. No checkpoint run was made here.

## 4. Qualification, rollout and documentation

- [ ] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.
