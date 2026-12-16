## 1. Scope and compatibility

- [ ] 1.1 Reconcile D02, D03, D04, D05, D11 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D02 Explicit weight residency planning

- [ ] 2.1 Implement D02: WeightResidencyPlan SHALL extend existing MemoryManager pools and ResourceAffinity with bounded resident, pinned, streamed, prefetch and evict decisions, generation identities and explicit movement.
- [x] 2.2 Add the positive conformance case: when a model plan assigns weights to SSD, RAM and VRAM tiers, verify each replica or transfer has an accounted lease and affinity-compatible consumer.
- [x] 2.3 Add the failure/isolation case: when an eviction targets an in-flight or pinned weight, verify the transition waits or is rejected without invalidating active execution.

## 3. D03 Measured cost aware residency

- [x] 3.1 Implement D03: Residency policy SHALL use size, observed frequency, predicted next use, I/O and conversion costs and memory pressure with bounded decisions and auditable evidence.
- [x] 3.2 Add the positive conformance case: when competing residency choices fit the admitted budget, verify the selected policy is compared against fixed-budget alternatives using transfer and stall cost.
- [x] 3.3 Add the failure/isolation case: when predictions are missing or oscillate, verify a conservative bounded policy and hysteresis prevent unbounded thrashing.

## 4. D04 Authorized bounded weight streaming

- [ ] 4.1 Implement D04: Streaming SHALL read only authorized validated local artifact ranges through bounded host/device buffers and asynchronous prefetch with explicitly supported Provider movement.
- [ ] 4.2 Add the positive conformance case: when a model larger than Device memory executes through a supported streaming profile, verify peak memory respects admission and I/O bytes, stalls and useful prefetch are measured.
- [x] 4.3 Add the failure/isolation case: when a source read fails, bytes change or the Provider lacks the required operation, verify the affected generation is rejected or safely aborted without publishing unverified weights.

## 5. D05 Completion safe staged buffers

- [x] 5.1 Implement D05: Double/triple buffering SHALL enforce EMPTY to INFLIGHT to READY to LEASED to RECLAIM transitions and publish READY only after successful I/O, validation and Device synchronization.
- [x] 5.2 Add the positive conformance case: when a prefetched buffer finishes all required operations, verify consumers acquire the correct generation and reclamation waits for CompletionToken fences.
- [x] 5.3 Add the failure/isolation case: when I/O fails or cancellation races with an in-flight copy, verify the buffer never becomes READY and is quarantined or reclaimed only after completion is safe.

## 6. D11 Pressure driven memory admission

- [x] 6.1 Implement D11: Memory control SHALL enforce separate and total quotas for weights, KV, workspace, prefetch and captures, using gradual completion-safe evictions and explicit admission/rejection.
- [x] 6.2 Add the positive conformance case: when memory pressure rises during concurrent generation, verify admission and evictions respect reservations and report the exhausted class.
- [x] 6.3 Add the failure/isolation case: when no compatible eviction or transfer can meet the budget, verify new work is rejected or queued by policy without implicit migration or stealing active leases.

## 7. Qualification, rollout and documentation

- [ ] 7.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 7.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 7.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
- [ ] 7.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 7.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 7.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 7.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation status

Checked tasks are implemented in `magnetar-runtime/src/weight_residency.rs` (disabled by default) and each has a test that fails under the matching mutation. The planner is a logical ledger: it does not allocate through `MemoryManager` and does not talk to a Provider.

Open tasks and why:

- 1.1, 1.2: owner decisions (exact initial profile, hardware access, checkpoint authorization, quality and SLO thresholds).
- 1.3: no new portable operator, state or result was introduced, so no WIT extension was needed; the owner still has to confirm that record.
- 2.1: `MemoryManager` pools and `ResourceAffinity` are not extended; the planner keeps its own tier ledger.
- 4.1: host-side validated bounded range reads exist (`read_verified_range`); asynchronous prefetch and Provider device movement do not.
- 4.2: needs real hardware with a device smaller than the model, and a real checkpoint.
- 7.1: fmt, clippy, layering, wasm32 check and the root workspace tests pass; `submodule-workspace` and the extension repositories were not run.
- 7.2: no WIT change; Windows, macOS and ARM are not available here.
- 7.3: cancellation, failure, pressure and lease retirement are covered; tenant and session isolation at Runtime level is not tested.
- 7.4: needs real hardware and a real checkpoint campaign.
- 7.5: no native library or generated artifact changed; licence and SBOM gates were not run.
- 7.6: disable control, Unsupported and pinned mode are covered; generation rollback and support-limit documentation are missing.
- 7.7: depends on the gates above.
