## 1. Scope and compatibility

- [ ] 1.1 Reconcile D07, E07 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D07 Operational compatible prefix cache

- [ ] 2.1 Implement D07: Prefix reuse SHALL use versioned tokenized fingerprints including model, tokenizer, template, adapter, position, attention configuration, dtype/layout and sharing scope; Radix/Trie choices SHALL be benchmarked.
- [x] 2.2 Add the positive conformance case: when compatible authorized sessions reuse a sealed prefix, verify prefill work is skipped only for the validated prefix and retained KV pages remain owned.
- [x] 2.3 Add the failure/isolation case: when tokens match but adapter, tenant scope or model identity differs, verify the lookup is a safe miss and no cross-session state is exposed.

## 3. E07 Measured prefix savings in batches

- [x] 3.1 Implement E07: Batch scheduling SHALL integrate compatible prefix reuse and report actual avoided prefill tokens/time separately from cache lookups and prefetch hits.
- [ ] 3.2 Add the positive conformance case: when a batch contains requests with authorized common prefixes, verify results match uncached generation and useful saved-prefill work is reported.
- [x] 3.3 Add the failure/isolation case: when prefix sharing increases memory pressure or crosses a privacy scope, verify admission uses a safe miss or eviction without counting lookup hits as performance savings.

## 4. Qualification, rollout and documentation

- [ ] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation status (runtime-side slice, Reference CPU contract tests only)

Ticked: 1.3 (no WIT or portable schema change was made; none is needed by this slice), 2.3 (adapter and tenant mismatch are safe misses with no entry identity returned; covered by `prefix_cache_adapter_mismatch_is_a_safe_miss` and `prefix_cache_tenant_scope_mismatch_is_a_safe_miss_without_entry_identity`), 3.1 (avoided prefill tokens are reported per step and in a ledger separate from lookups; time is not measured, and there is no prefetch concept in this runtime), 3.3 (High or Saturated memory pressure and invalid boundaries are safe misses; covered by `prefix_reuse_under_pressure_or_invalid_boundary_is_a_safe_miss`; pressure is injected, not produced by sharing).

Ticked in this pass: 2.2 (`lookup_validated_prefix_skips_only_that_prefix_and_keeps_backing_kv_owned`, batching contract test). The boundary comes from a real `Runtime::lookup_prefix_cache` over a sealed, Runtime-owned backing cache; only the validated 3-token prefix is skipped (1 token computed), the backing cache stays sealed and owned, the slot references the entry, and a miss skips nothing. Scope: scheduler and cache level. Lease retirement while the slot is in flight is not covered (4.3).

Not ticked, with reasons:
- 1.1: the initial supported profile is not recorded; it depends on the 1.2 owner decisions.
- 1.2: needs owner decisions and access: upstream exit gates, hardware, checkpoint authorization, numeric and SLO thresholds.
- 2.1: versioned fingerprints are not added (the existing fingerprint plus compatibility check is used), and the Radix/Trie benchmark is not done.
- 3.2: no end-to-end comparison against uncached generation. The generation loop in `inference_api` runs its own whole-prompt prefill and does not consume batch prefill steps, so the scheduler's skip is not on the executed path.
- 4.1: not run across both workspaces and extension repositories. Run here: `magnetar-runtime` contract tests (211 pass), clippy on `magnetar-runtime`, layering check, rustfmt. The full `cargo test -p magnetar-runtime` could not complete because the container disk filled.
- 4.2: no WIT change was made, and the Linux, Windows, macOS and ARM matrix was not run.
- 4.3: cancellation, lease retirement and device-loss paths are not exercised by this change.
- 4.4: real-checkpoint, real-hardware campaigns; not possible in this container.
- 4.5: license, SBOM and provenance gates not run; no native library or generated artifact changed.
- 4.6: targeted disable and rollback were not verified for this change.
- 4.7: depends on the gates above passing; not updated.

## Implementation status (engine slice: copy-on-bind prefix prefill, Reference CPU)

Engine-level prefix reuse is implemented on the step API (`step_prefill_from_prefix`, `first_native_runtime/session_steps.rs`): the prefix's committed f32 rows are copied into stores the reusing session admits, and only the suffix runs (span prefill from the boundary). Sharing is opt-in by an explicit scope key (`begin_step_session_in_scope`); sessions without the same key never share. Tests on the real Qwen Component, Reference CPU: `prefix_reuse_matches_uncached_generation` (three boundary and span-length combinations, equal to the uncached tokens, and the prefix still equals its own uncached run afterwards), `prefix_reuse_is_refused_across_scopes`, `prefix_reuse_under_bf16_kv_is_a_safe_miss`, `bound_prefix_stores_are_released_when_the_reusing_session_finishes`.

Not ticked, with reasons:
- 3.2: the engine-level comparison is done, but the batch scheduler does not apply it. The serving loop still runs whole-prompt prefill for prefix-sharing requests, and no saved-prefill figure is reported from this path, so the "useful saved-prefill work is reported" half is not met.
- 2.1, 2.3: unchanged. The prefix index does not yet produce scoped keys for the batch path.
- 4.3: lease retirement while a slot is in flight is not covered by this slice.

Pre-existing, found while testing and not changed here: after a session finishes, its graph intermediates (`edge.*`, `layerN.*` outputs) stay admitted under the session's KV-cache owner, so a finished session leaves about 60 live allocations on the tiny fixture, with or without prefix reuse. The bound prefix stores themselves are released.
