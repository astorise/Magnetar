## 1. Scope and compatibility

- [ ] 1.1 Reconcile D10, G07 with the existing contracts linked in proposal.md and record the exact initial supported profile.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D10 Versioned inference state snapshot

- [ ] 2.1 Implement D10: Local serialization SHALL capture a consistent committed token boundary and model/component/tokenizer/adapter identities, KV or recurrent state, RNG, positions, dtype/layout, version and checksums without native handles.
  Note: met on the KV branch only (Float32 contiguous KV, Reference CPU); recurrent state is refused, which the "KV or recurrent" wording allows. Verified by `captured_snapshot_carries_its_position_identities_and_rng_and_round_trips_the_wire` and the bit-flip test in `src/tests/inference_state_roundtrip_tests.rs`.
- [x] 2.2 Add the positive conformance case: when a compatible snapshot is restored into newly admitted resources, verify subsequent generation follows its declared numerical and RNG continuity profile.
  Note: met on the Reference CPU step session (`step_export_state` / `step_import_state` in `first_native_runtime/session_steps/state_transfer.rs`). `greedy_continuation_after_restore_equals_uninterrupted_generation` and `seeded_stochastic_continuation_after_restore_equals_uninterrupted_generation` (`state_transfer/tests.rs`) pass; each fails when the restored history is dropped, the restored K/V is zeroed, or the RNG is reset. Token identity: the envelope (format version 2) carries a `sha256` digest of the prompt and committed token ids (`token_identity_digest`); restore recomputes it from the caller's tokens and refuses a mismatch (`TokenIdentityMismatch`) before admission, so nothing is published and a single-use envelope stays unspent. A version 1 envelope has no identity and is refused (`TokenIdentityAbsent`) unless the destination sets `accept_unidentified_state`. Covered by `restore_refuses_a_different_prompt_and_publishes_nothing_then_accepts_the_right_one`, `restore_refuses_different_committed_tokens_of_the_same_length`, `restore_refuses_truncated_and_extended_committed_tokens` and `an_old_format_envelope_is_refused_without_opt_in_and_restores_with_it`, each failing when the restore check is removed. Limits: the Runtime-level `import_session_state` path has no tokens, so it carries no token identity; restore binds the Reference CPU Provider and in-place history only (copy-based is refused); the envelope is admitted through a caller-owned `InferenceStateStore`.
- [x] 2.3 Add the failure/isolation case: when the snapshot is truncated, incompatible, untrusted or exceeds destination quotas, verify restore rejects before publishing session state and releases only safely completed allocations.

## 3. G07 Authorized portable state export import

- [x] 3.1 Implement G07: InferenceStateExport/Import SHALL define a versioned bounded envelope with model digests, dtype/layout, positions, component/adapter/tokenizer and state identities, integrity and explicit source/destination authorization; native handles SHALL NOT cross nodes.
- [x] 3.2 Add the positive conformance case: when an authorized destination imports a compatible snapshot, verify it validates trust and capacity and binds fresh local resources before atomically exposing the resumed session.
- [x] 3.3 Add the failure/isolation case: when the envelope is replayed outside its authorization, corrupted or incompatible, verify import rejects it without state publication and reports a redacted compatibility reason.

## 4. Qualification, rollout and documentation

- [ ] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing.
- [ ] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips.
- [ ] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion.
  Note: partly done. Covered: replayed single-use envelope, cross-tenant refusal (no allocation, envelope not spent), non-f32 restore refused, and every single-bit corruption refused with nothing published. Not done: cancellation, memory pressure beyond the existing quota refusals, and lease retirement waiting for completion.
- [ ] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed.
- [ ] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change.
- [ ] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements.
- [ ] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope.

## Implementation notes (this container)

Implemented: `magnetar-runtime/src/inference_state.rs` (codec, capture, admission, store, bound restore) with unit tests in `inference_state/tests.rs`; layer entry in `quality/layers.toml`.

Runtime entry points, off by default: `Runtime::enable_inference_state_transfer(budget)` turns them on. `Runtime::export_session_state` captures the session's single live KV cache into an encoded envelope. `Runtime::import_session_state` creates a new session, admits the envelope against the destination template (model, revision, tokenizer, component, adapter, layout, tenant, destination, expiry, replay), binds it into fresh Provider resources and MemoryManager allocations, and attaches the restored cache to the new session. Any refusal removes the new session and releases what was admitted. Runtime tests (in `inference_state/tests.rs`) cover the round trip, a refusal per field with no session published and the envelope left unconsumed, tampering, tenant mismatch, replay, and the disabled default. Mutations that drop the cache attachment, or keep the session after a failed import, make them fail.

Left unchecked, with reasons:

- 1.1: the module doc records the supported profile, but there is no test for it. It is a design record, not an implemented and verified item.
- 1.2: owner decisions and external resources (hardware, checkpoint authorization, thresholds, SLOs, upstream gates A02/D06). Not available in this container.
- 1.3: no WIT change was made. The envelope is a Runtime-local Rust type, not a Component-facing schema. Whether the cross-node envelope becomes WIT-visible is an owner decision, and that WIT design has not been done.
- 2.1: live capture is implemented for Float32 contiguous KV on the Reference CPU (`capture_kv_state`). Identities come from the cache's compatibility record, including the adapter set digest. Still missing: recurrent state is refused, not captured.
- 2.2: done on the Reference CPU step session (see the note under 2.2). Export is already on main (`step_export_state`, `inspectable_rng` re-exported from `first_native_runtime`); restore is `step_import_state`. The envelope's token identity (digest of prompt and committed ids, format v2) is now checked on restore, which closes the wrong-prompt and wrong-history gap; an identity-less (v1) envelope is refused without the explicit opt-in. Limits: copy-based engines are refused; the Runtime-level replay ledger is not used by the step path; the Runtime-level `import_session_state` path carries no token identity.
- 4.1 to 4.7: the other workspaces and extension repositories are not present here. No cross-platform, cancellation/lease, real-checkpoint, license/SBOM, disable-control or roadmap-matrix work was done. Hardware and campaign evidence is not available in this container.
- Limit: a quota refusal after admission (the restored pages do not fit the owning Model Instance's quota) has already consumed a single-use envelope, so it must be exported again.
