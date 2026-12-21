Status: **Proposed (RFC lot 0).** Tasks 1.1 to 1.4, 2.1, 2.3, 3.2 to 3.5 and 4.1 and 4.3 are implemented and tested. Open items are marked `[ ]` with their reason on the following line. Decisions applied: `docs/owner-decisions.md` C4, C7, D1.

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

- [ ] 3.1 Sources (open: the corrupt-archive scenario is not tested; it needs the archive extraction path with a destination directory):
  - an in-memory source and a scripted adversarial source: size lie, oversized chunk, endless reads, past the deadline, wrong digest, corrupt archive;
  - each scenario of `kernel-artifact-source` as a test;
  - a repacked bundle resolving to the same identity.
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
