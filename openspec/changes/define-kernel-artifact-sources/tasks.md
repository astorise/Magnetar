Status: **Proposed (RFC lot 0).** Tasks 1.1 to 1.4, 2.1, 2.3, 3.1 to 3.4 and 4.1 and 4.3 are implemented and tested. Open items are marked `[ ]` with their reason on the following line. Decisions applied: `docs/owner-decisions.md` C4, C7, D1.

## 1. Kernel Artifact Source

- [x] 1.1 `magnetar-kernel`:
  - `KernelArtifactSource` (descriptors, `read_chunk`), `SourceBundleDescriptor` (manifest digest, declared size as a claim) and `SourceKind` (Component-served, local path, OCI locator, cache);
  - `ObservedIngestionSource::ComponentServed { component_digest }`.
- [x] 1.2 The gateway read loop: chunk cap, oversized-chunk rejection, cumulative quota, chunk-count limit, deadline, progressive sha256, staging into `KernelIngestionTransaction`. OCI and local sources are reached only through `ArtifactSourceAuthority`.
- [x] 1.3 `KernelBundleIdentity` (manifest digest plus verified blob digest set) as the key of trust, cache, registry and audit records; the transport digest is recorded for audit only.
- [x] 1.4 `KernelDeliveryStage` and the transition table of design D4, each transition with its authority; the record is derived from ingestion and registry state, never authoritative.

## 2. Kernel execution trust

- [x] 2.1 `KernelTrustStore`: trusted publisher keys, revoked keys and pinned manifest digests; envelope verification over the manifest digest with `magnetar_core::artifact_signature::verify_signature`; outcomes trusted, untrusted, revoked, invalid.
- [ ] 2.2 `KernelExecutionPermission` (Provider identity, artifact format, publisher), denied by default, loaded from deployment configuration. (open: the type and the deny-by-default `KernelExecutionPolicy` exist, but no deployment configuration loader. It belongs in the typed `RuntimeConfig` (owner decision F9), which is outside this crate.)
- [x] 2.3 `preparation_eligibility(bundle, provider, envelope)`: trusted, permitted, qualified, target-compatible, not revoked or quarantined. `evaluate_artifact_trust(bool)` stays for callers without a store.

## 3. Tests

- [x] 3.1 Sources (the corrupt-archive scenario is tested at the archive extraction path, `extract_kernel_exchange_archive`, which is where a corrupt archive is actually caught):
  - an in-memory source and a scripted adversarial source: size lie, oversized chunk, endless reads, past the deadline, wrong digest, corrupt archive;
  - each scenario of `kernel-artifact-source` as a test;
  - a repacked bundle resolving to the same identity.

  Evidence: `cargo test -p magnetar-kernel corrupt` → 4 passed, 0 failed (the 3 new corrupt-archive tests plus `kernel_exchange_bundle_rejects_corrupted_blob`); `cargo test -p magnetar-kernel` → 372 passed, 0 failed (full crate suite, shared CARGO_TARGET_DIR).
  - in-memory source: `bounded_read_stages_exact_bytes_and_hashes_them`; scripted adversarial source (magnetar-kernel/src/kernel_artifact_source/tests.rs): size lie `declared_size_is_a_claim_checked_against_actual_bytes` and `source_that_keeps_returning_bytes_past_the_quota_fails_at_the_quota`, oversized chunk `oversized_chunk_is_rejected_before_any_byte_is_kept`, endless reads `endless_source_is_stopped_by_the_chunk_limit`, past the deadline `source_answering_past_the_deadline_is_cancelled`, wrong digest `wrong_pinned_transport_digest_is_refused`;
  - corrupt archive (new, magnetar-kernel/src/kernel_artifact_manifest/tests.rs): `kernel_exchange_archive_corrupt_tar_truncated_mid_entry_leaves_partial_extraction`, `kernel_exchange_archive_corrupt_non_tar_bytes_are_rejected`, `kernel_exchange_archive_corrupt_invalid_gzip_stream_is_rejected`. Behavior pinned: extraction streams entries to disk as they are read, so an archive corrupted mid-stream returns a structured Err (`KernelManifestError::InternalError`) but leaves a PARTIAL extraction on disk — every entry completed before the corruption point in full, and the cut entry with only the bytes read before the cut (the tar reader reports the short read as end-of-entry; the failure only surfaces on the next header, "unexpected EOF during skip"). The destination must never be treated as a valid bundle after an Err: validation rejects the truncated blob (`BundleBlobSizeMismatch` / `BundleBlobDigestMismatch`). Non-tar bytes (header checksum unparseable) and an invalid gzip stream ("invalid gzip header") fail before any byte is written;
  - scenarios of the `kernel-artifact-source` spec: "a source serves a bundle" → `bounded_read_stages_exact_bytes_and_hashes_them`, `successful_read_moves_the_transaction_to_staged`; "a source cannot redirect the Runtime" → `locators_outside_the_source_authority_are_refused`; "the declared size is a lie" → `declared_size_is_a_claim_checked_against_actual_bytes`; "an oversized chunk" → `oversized_chunk_is_rejected_before_any_byte_is_kept`; "a source that never finishes" → `endless_source_is_stopped_by_the_chunk_limit`, `source_answering_past_the_deadline_is_cancelled`; "a repacked bundle" → `transport_digest_does_not_change_the_bundle_identity`; "a transport digest is not trust" → trust evaluation is keyed on the manifest digest only (`pinned_manifest_digest_does_not_trust_another_manifest`, `signature_over_another_digest_is_invalid`) and the read path refuses a wrong transport pin (`wrong_pinned_transport_digest_is_refused`); the delivery-lifecycle scenarios ("delivery does not execute", "a skipped stage is refused", "a kernel-package Component asks to register") are covered under task 3.4 (`receiving_bytes_does_not_imply_preparation`, `checked_preparation_skips_are_still_refused_before_trust_is_read`, `component_registration_authority_still_cannot_register_kernels`);
  - repacked bundle resolving to the same identity: `transport_digest_does_not_change_the_bundle_identity`.
- [x] 3.2 Trust:
  - a valid signature, a signature over another digest, a revoked key, envelope metadata alone, a pinned digest;
  - a trusted Component serving an unsigned bundle;
  - a valid signature under a key the operator has not authorized;
  - a Component serving its own public key.

  A check that no WIT or host call carries key material or a signing operation.
- [x] 3.3 Permission: trusted without permission, permission per format, revocation after qualification.
- [x] 3.4 The lifecycle: delivery without preparation, a skipped stage refused, `KernelRegistrationAuthority::Component` still refused.
- [x] 3.5 `cargo fmt`, `clippy -D warnings` and the tests of both workspaces; `magnetar-kernel` on `wasm32-unknown-unknown` (the source and trust types build there; OCI and file sources are native only). Done 2026-12-21 on `origin/main` (66138a39) with every pinned repository fetched (`tools/repositories.sh fetch`, `components/kev` included, which is what blocked this in the original checkout): `cargo fmt --all -- --check` clean on both workspaces; `cargo clippy --locked --manifest-path submodule-workspace/Cargo.toml --workspace --all-targets --all-features -- -D warnings` passes (one capped `dead_code` warning in the pinned external `magnetar-loader-gguf`, not a workspace member); `cargo check -p magnetar-kernel --target wasm32-unknown-unknown` passes. The tests of both workspaces run on every pull request in CI — `quality / test` (root workspace) and `quality / submodule integration` (submodule-workspace, strictly `--locked`, which also verifies the lock lines against the fetched `components/kev`) — and are green on the pull request that records this. `components/kev` at its pin declares no `magnetar-kernel` dependency, so no unverified lock lines remained to check.

## 4. Documentation

- [x] 4.1 `docs/architecture/kernel-artifact-sources.md`:
  - the vocabulary (Kernel Exchange Bundle, Kernel Artifact Source, `kernel-package` role, `OperatorKernel` / `FusedKernel` / `CompiledGraph`);
  - the four identities and the delivery lifecycle;
  - trust versus execution permission.
- [ ] 4.2 (open: the `SECURITY.md` part. No loading path uses the trust store yet, so it is not an implemented control. The link from `kernel-registry-dispatch.md` is done.) Link it from `docs/architecture/kernel-registry-dispatch.md` and from `SECURITY.md`'s implemented controls once implemented.
- [x] 4.3 Record the answers to RFC questions 1, 3 and 4 (design D5) in the RFC's follow-up notes.

### Delivery gate (this slice)

`KernelDeliveryRecord` (`magnetar-kernel/src/kernel_delivery_lifecycle.rs`) no longer reaches `Prepared` through `advance`, which now returns `PreparationNotChecked`. The only path is `advance_prepared`, which first checks the provider name, then the stage order, then `preparation_eligibility` (not revoked, trusted, permitted for the Provider and format, qualified, target compatible). A refusal leaves the stage unchanged. Tests: `plain_advance_cannot_reach_prepared_without_the_trust_check`, `unverified_bundle_is_refused_preparation_and_stays_qualified`, `trusted_bundle_without_permission_is_refused_preparation`, `preparation_by_another_provider_is_refused`, `verified_and_permitted_bundle_is_prepared_by_the_provider`. Mutation checks: removing the eligibility call and removing the `PreparationNotChecked` guard each fail a test.

Still open: no runtime loader drives `KernelDeliveryRecord` yet, so the gate is not reachable from a deployment. 2.2 (the permission loader, owner decision F9) and 4.2 (the `SECURITY.md` link) are unchanged.
