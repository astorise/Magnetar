## 1. Scope and compatibility

- [ ] 1.1 Reconcile F06, F08 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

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

- F08 (3.1): `ModelInstanceQuotaLedger` (`model_instance_quota.rs`) is held by `ModelInstanceManager` once `Runtime::enable_model_memory_quota` is called. Each created instance reserves and charges its residency bytes; unload credits and unregisters them; `reload` goes through unload and create. `Runtime::create_model_instance` also checks `MemoryManager` feasibility for the residency when the quota is on. Not done: explicit warmup and model-bound kernel compatibility, so 3.1 stays unchecked.
  KV pages and adapter bytes are charged to the owning instance as keyed charges (`ModelCharge::KvCache`, `ModelCharge::AdapterPool`): a keyed charge is replaced, never added, so each resource is charged once. A KV commit that would exceed the quota is refused before it changes anything; a prefix fork past the quota is removed again; release, eviction, truncation and unload credit the charge. The quota is sized to residency at creation, so `Runtime::reserve_model_memory_quota` grows it for KV and adapter headroom. Not done: explicit warmup and model-bound kernel compatibility, so 3.1 stays unchecked. In-crate first_native_runtime paths reach the manager through `kv_caches_mut` only to change per-layer tensor bindings, recurrent state and quantization metadata, or to forget released caches. None of them changes the page table, and every page change goes through the Runtime wrappers that reconcile the quota.
- F06 (2.1): `AdapterSlotPool` (`adapter_slots.rs`) is held per Model Instance via `Runtime::enable_model_adapter_slots`. Attach requires a Ready or Idle instance. Unload is refused while leases are held and drops the pool. No LoRA forward path exists, so inference parity (2.2) is not claimed and 2.1 stays unchecked.
- 2.2 and 3.2: not verified. The key part is in place: `KvCacheCompatibility::adapter` carries the adapter set, and KV and prefix reuse share one scope check (`AdapterSetId::effective`). A cache computed under set X is refused under Y or none, and captured KV state carries the set as its adapter digest. No positive multi-model conformance case was run, and no production path sets the adapter on KV caches yet, so 2.2 stays unchecked.
