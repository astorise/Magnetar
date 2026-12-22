Status: **Proposed (RFC lot 5, optional).** No task is fully implemented yet. Requires lots 0 to 4. The library repository is created only on the team's decision.

## 1. Publication

- [ ] 1.1 `tools/release-publish`: the accelerator package and kernel evidence media types; evidence as OCI referrers; manual-dispatch publication; tests for the media types and the no-overwrite rule.
- [ ] 1.2 The evidence document format (design D2) and its validation in `magnetar-kernel`; revalidation against the local target.

Partial-slice note (2026-12-22, worktree `Magnetar-publish-oci`, branch `vibe/publish-oci-local`; updated 2026-12-22 after Codex review P2 on PR #449): a **local, credential-free, additive slice of 1.1 only** is implemented in `tools/release-publish`: the exact media type constants `application/vnd.magnetar.accelerator-package.v1+json` and `application/vnd.magnetar.kernel-evidence.v1+json` with non-collision tests; additive OCI 1.1 referrer representation (`artifactType`/`subject` on `OciManifest`, skipped when `None` so existing manifest serialization is unchanged) with a `build_evidence_referrer_manifest` constructor; and an opt-in `write_oci_layout_no_overwrite` guard with tests proving an existing destination is refused and that plain `write_oci_layout` behavior is unchanged. The guard reserves the destination **atomically** (a lock file created with `OpenOptions::create_new(true)`, acquired before the existing-layout check and held until the write finishes, removed by a `Drop` guard in all cases; a lock left behind after a crash conservatively blocks reuse until a human removes it), and a deterministic two-thread `Barrier` test proves that of two concurrent writers on an initially empty directory exactly one succeeds, the other fails closed, `verify_oci_layout` passes and the temporary lock is cleaned up. **Not delivered, and 1.1 stays unchecked:** manual-dispatch publication (no workflow change, no registry push, nothing published), any public CLI for the new kinds, and any `ArtifactKind` variant. **1.2 stays unchecked:** at the time of that PR no evidence document format existed; see the 2026-12-22 `Magnetar-kernel-evidence` note below for the format/validation slice since delivered — local-target revalidation and Runtime wiring remain missing. No `Magnetar-accelerators` repository was created.

Partial-slice note (2026-12-22, worktree `Magnetar-kernel-evidence`, branch `vibe/kernel-evidence-format`): an **additive slice of 1.2's first half only** is implemented in `magnetar-kernel`: a new `kernel_evidence` module defining the design-D2 evidence document format (schema `magnetar:kernel-evidence@1`; media type constant `application/vnd.magnetar.kernel-evidence.v1+json` mirroring `tools/release-publish`) with bounded parsing that reuses the existing authorities — `KernelManifestLimits`/`scan_manifest_structure` (size, duplicate-key, nesting), the shared `compiled_graph` field helpers and `digest_of`, `QualificationProfile` (`name@version`), `CorrectnessOracleIdentity`, `BenchmarkProfile`/`BenchmarkMetrics`, and the manifest's own status vocabulary via `parse_evidence_status` (extracted from `parse_evidence`, behavior-preserving) — plus `validate()` for hand-constructed documents and 11 tests (nominal parsing, missing fields, malformed digests, limits, invalid oracle, unknown schema/fields/status/profiles, non-finite benchmark metrics). The target (Device/driver/Provider revision) is recorded as **descriptive strings only**, mirroring `KernelEvidenceReference`'s `device_context`/`provider_context`: no comparison semantics. **Not delivered, and 1.2 stays unchecked:** revalidation against the local target (the canonical driver/Device comparison keys are not defined) and any Runtime wiring or consumer (no production code builds a local target identity; `validate_artifact_ingestion` takes no evidence input; lot 2 is unimplemented). A parsed document grants nothing: no trust, qualification, selection or publication decision. 1.1 also stays unchecked (see the note above). No `Magnetar-accelerators` repository was created. Updated 2026-12-22 after Codex review P2 on PR #452: `validate()` now also refuses non-finite benchmark metrics (NaN and infinities, naming the exact field; no qualification threshold invented; JSON parsing unchanged), the tests moved to the dedicated sibling `magnetar-kernel/src/kernel_evidence/tests.rs` per the CI test-code-placement guard (vendor example identifiers now live only in that skipped tests file, per the provider-device isolation guard), and `kernel_evidence = "kernel"` was registered in `quality/layers.toml` (layering-check green).

## 2. Library

- [ ] 2.1 The repository layout and CI (design D1):
  - builds from source per target;
  - qualification on target hardware;
  - benchmarks on Magnetar's campaign jobs;
  - signing and publication.
- [ ] 2.2 The first packages: the lot 1 `silu-mul` and `rmsnorm` CUDA variants and the lot 3 CPU variants, with evidence.

## 3. Third-party ports

- [ ] 3.1 `ported_from` provenance in the manifest; the license allowlist check; attribution blobs; SBOM entries.
- [ ] 3.2 A first port, with its attribution and qualification: `silu_and_mul` from `kernels-community/activation` (Apache-2.0) as a `fused-kernel` variant of `silu-mul`, compared with the built-in and lot 1 kernels.

## 4. Discovery, installation, revocation

- [ ] 4.1 `magnetar kernels list`: read-only, configured sources only, filtered by local hardware and loaded operators, with evidence status; no bundle bytes fetched (tested with a source that fails on any blob read).
- [ ] 4.2 `magnetar kernels install`: through lots 0 to 2, with local qualification, and no promotion unless requested.
- [ ] 4.3 The revocation feed: a signed list with a sequence number, explicit refresh, refusal of a replayed list, local application; offline file import.

## 5. External optimizers

- [ ] 5.1 Document and test C08 outputs (bundle, envelope, evidence) entering through publication or a local source, with Magnetar's promotion rules unchanged.

## 6. Validation and documentation

- [ ] 6.1 `cargo fmt`, `clippy -D warnings`, tests of both workspaces and `tools/release-publish`.
- [ ] 6.2 `docs/architecture/kernel-artifact-sources.md`: publication, evidence, ports, discovery and revocation. `SECURITY.md`: the revocation feed.
- [ ] 6.3 Show, in `magnetar kernels list`, the band a local comparison would need (10% automatic, 5% to 10% manual, lot 2 design D6). Published evidence is labelled as informative only.
