## 1. Scope and compatibility

- [ ] 1.1 Reconcile F06, F08 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. F06 Multiplexed LoRA inference

- [ ] 2.1 Implement F06: LoRA/QLoRA inference SHALL validate base-model and target-module compatibility, use dedicated bounded adapter slots and avoid copying the full base model for each adaptation.
- [ ] 2.2 Add the positive conformance case: when concurrent authorized sessions use distinct compatible adapters, verify outputs match isolated adapted references and KV/prefix keys distinguish adapter identities.
- [x] 2.3 Add the failure/isolation case: when an adapter changes during active work or an unsupported composition is requested, verify the change is rejected or performed at an explicit safe boundary with incompatible cache invalidation.

## 3. F08 Concurrent model instance management

- [ ] 3.1 Implement F08: Runtime SHALL manage multiple Model Instances with explicit warmup, per-model quotas/reservations and model-bound kernel compatibility and cache identities.
- [ ] 3.2 Add the positive conformance case: when multiple real models share admitted local resources, verify warmup and request latency are measured without cross-model state or weight aliasing.
- [x] 3.3 Add the failure/isolation case: when one model reloads, exceeds quota or changes generation, verify only dependent plans/caches are invalidated and unrelated admitted models retain valid leases.

## 4. Qualification, rollout and documentation

- [ ] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation notes (this container)

Wired into Runtime paths, off by default:

- F08 (3.1): `ModelInstanceQuotaLedger` (`model_instance_quota.rs`) is held by `ModelInstanceManager` once `Runtime::enable_model_memory_quota` is called. Each created instance reserves and charges its residency bytes; unload credits and unregisters them; `reload` goes through unload and create. `Runtime::create_model_instance` also checks `MemoryManager` feasibility for the residency when the quota is on. KV pages and adapter bytes are charged to the owning instance as keyed charges (`ModelCharge::KvCache`, `ModelCharge::AdapterPool`): a keyed charge is replaced, never added, so each resource is charged once. `Runtime::reserve_model_memory_quota` grows the quota for KV and adapter headroom.
- F06 (2.1): `AdapterSlotPool` (`adapter_slots.rs`) is held per Model Instance via `Runtime::enable_model_adapter_slots`. Attach requires a Ready or Idle instance. Adapter activation and eviction update the `AdapterPool` charge, and release and retire credit it (`ModelInstanceManager::attach_adapter`, `sync_adapter_charge`). A refused attach changes nothing. Runtime test `runtime_adapter_slots_charge_the_model_quota_and_eviction_releases_it` (`tests/memory_quota_tests.rs`); mutations that skip the activation charge or the retire credit make it fail.
- Adapter identity in the KV key: `KvCacheCompatibility::adapter` carries the adapter set, and KV and prefix reuse share one scope check (`AdapterSetId::effective`). `kv_cache/tests.rs` (`adapter_identity_scopes_kv_reuse_to_its_adapter_set`) covers it. No production path sets the adapter on KV caches yet.

Checked, with a mutation that makes the test fail:

- 2.3: the active-lease refusal in `AdapterSlotPool::retire` (`adapter_change_is_rejected_during_active_work_and_applied_at_safe_boundary`).
- 3.3: adapter change on one model leaves the other model's dependencies intact (`reload_and_adapter_change_on_one_model_leave_other_models_intact`).

Left unchecked, with reasons:

- 1.3: design record only (no WIT change), with no code or test. Not verified.
- 2.1: no LoRA forward path exists, so adapters are accounted but never applied to activations. Base-model and target-module compatibility is checked (`validate_adapter_compatibility`), and slots are bounded.
- 2.2: partly done. `tests/multiplex_conformance_tests.rs` (`two_concurrent_sessions_with_distinct_adapters_match_isolated_adapted_references`) runs two interleaved sessions on distinct adapter leases of `AdapterSlotPool` against isolated references, and checks that KV and prefix keys separate the adapters. The adapted forward is test-local (`base + 2.0 * B(A h)` via `reference_cpu::matmul`), since the Runtime has no LoRA apply path, so parity is not proven for a production kernel. Mutation check: dropping the adapter set on attach fails it. Kept unticked until a production adapter forward exists.
- 3.1: partly done. `model_warmup.rs` adds an explicit per-model `Cold/Warming/Ready/Failed` tracker with an injected clock (`ManualWarmupClock` in tests; warmup latency is not measured, no real model is loaded) and `ModelBoundIdentity` cache scopes that always include the model id and generation. Mutation checks on the scope string, on generation bump and on the Cold guard each fail their tests. Not wired into `ModelInstanceManager` or the KV/prefix production paths, so the Runtime does not yet use them. Per-model quotas and reservations were already implemented before this change.
- Wiring needed (not done, `runtime.rs` and `first_native_runtime/` are out of this change's file zone): `ModelInstanceManager::create` would register the model in a `ModelWarmupTracker`, warmup would call `begin`/`complete`/`fail` around provider initialization, and `unload`/`reload` would call `invalidate`. KV and prefix compatibility would take the `ModelBoundIdentity::cache_scope` for the Model Instance. An accessor on the Runtime would expose the tracker for read-only status.
- 3.2: no multi-model conformance case was run.
- 4.x: the other workspaces, hardware, cross-platform, and real-checkpoint campaigns are not available in this container.
