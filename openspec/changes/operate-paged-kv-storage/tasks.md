## 1. Scope and compatibility

- [x] 1.1 Reconcile D06 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - Reconciled: there is one page pool. The graph-layer `KvPagePool` (lease ledger in `magnetar-graph`) is removed, because `magnetar-graph` ranks below `magnetar-runtime` and cannot adapt the runtime pool. The `device-memory-pool` contract test (`magnetar-runtime/tests/contract_tests/memory_pool.rs`) now exercises `magnetar_runtime::kv_page_pool::KvPagePool`, with the same assertions: a page shared with a prefix is not recycled while a read is open or another owner holds it, and the pool grows.
  - Initial supported profile: `KvPagePool` in ledger mode (no row storage; Provider-owned K/V tensors are not moved) behind `KvCacheManager`, 16-token pages; row mode (F32, Reference CPU) for contract tests. The budget is the fixed default of 2^20 pages from `KvCacheManager::new`, or, through `KvCacheManager::with_memory_budget`, the pages that fit the `MemoryManager`'s `max_runtime_bytes`. No Provider page operations, no WIT surface. Prefix fork, rollback (truncate) and tenant-scoped reads exist on `KvCacheManager` but no production path calls them yet.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D06 Operational paged KV pool

- [x] 2.1 Implement D06: KV storage SHALL implement page leases, reference counts, copy-on-write, fragmentation accounting and garbage collection, recycling pages only after all CompletionTokens and owners release them.
- [x] 2.2 Add the positive conformance case: when two sequences share sealed pages and one appends, verify copy-on-write isolates mutations and only unreferenced completed pages return to the pool.
- [x] 2.3 Add the failure/isolation case: when a sequence is cancelled while attention still reads its pages, verify future work stops but pages remain leased until completion; pool exhaustion returns a structured admission result.

## 3. Qualification, rollout and documentation

- [ ] 3.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 3.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 3.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
  - Covered: session isolation on release (`releasing_one_session_retires_only_its_pages`), release and eviction retiring pages, bounded-ledger refusal with no partial cache or page change, MemoryManager admission refusal while exhausted (`magnetar-runtime/src/kv_cache/tests.rs`); cancelled reads keeping pages leased (`kv_page_pool/tests.rs`).
  - Added: tenant isolation on `KvCacheManager` (`one_tenant_cannot_fork_read_release_or_evict_another_tenants_cache`: fork, begin/complete read, release and evict by another tenant are refused as `CacheNotFound` and change nothing), fence completion by its tenant after the cache is forgotten (`a_fence_completes_for_its_tenant_after_the_cache_is_forgotten`), and invalid reuse across model instances refused before any page is shared (`reuse_across_model_instances_is_refused_before_any_pages_are_shared`).
  - Not covered: failure of a production decode step after page admission, retirement waiting on a read fence that production code holds (no production path opens fences yet), and Provider-side tensor isolation. Left unchecked until those exist and the Provider path is exercised.
- [ ] 3.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 3.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 3.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 3.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.
