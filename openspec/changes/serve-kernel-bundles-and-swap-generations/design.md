## Context

- The engine hosts Components with Wasmtime under `StoreLimits`, fuel and epoch interruption (`magnetar-engine/src/component_wasmtime.rs`). Component Artifacts are verified against `ComponentTrustStore` (digest pins, Ed25519 publisher keys).
- The registry models prepared generations, atomic promotion, rollback with a retention window, and revocation with an in-flight policy (`kernel_registry.rs`). Ready Plans avoid repeated registry resolution (`Ready Plan Avoids Repeated Full Registry Resolution`, `Registry Change Does Not Mutate Existing Plan`).
- Step captures exist on both Providers:
  - the CUDA Provider: CUDA graphs, keyed by the decode graph fingerprint and pooled KV store set;
  - the optimized CPU Provider: recorded invocations.

  A capture key does not yet include which prepared kernel generations the capture launched.

## Goals / Non-Goals

**Goals:**

- Serve bytes from a Component with no authority beyond returning bytes.
- Promote, roll back and revoke without a restart, without mutating running work, and without releasing a module still referenced.

**Non-Goals:**

- Streaming WIT, Component-driven selection, cross-process isolation of kernels.

## Decisions

### D1. The WIT contract

```wit
package magnetar:kernel-source@0.1.0;

interface source {
  enum availability {
    /// The Component serves the bytes through `read-chunk`.
    embedded,
    /// The Runtime may resolve the manifest digest from an operator-authorized source.
    resolvable,
  }

  record bundle-descriptor {
    /// A label for diagnostics; never an identity.
    label: string,
    /// "sha256:<hex>" of the canonical kernel.manifest.json.
    manifest-digest: string,
    /// Declared size of the bundle archive in bytes: a claim the Runtime bounds.
    size: u64,
    availability: availability,
  }

  variant read-error {
    unknown-bundle,
    out-of-range,
    unavailable(string),
  }

  list-bundles: func() -> list<bundle-descriptor>;

  read-chunk: func(manifest-digest: string, offset: u64, max-bytes: u32)
    -> result<list<u8>, read-error>;
}

world kernel-package {
  export source;
}
```

- The bytes are the archive of a Kernel Exchange Bundle (the `application/vnd.magnetar.kernel-bundle.v1+tar+gzip` format). The existing extractor, path safety and validation apply unchanged.
- `manifest-digest` names the manifest only. The bundle identity is established after extraction (lot 0, D1).
- Chunked, synchronous reads are the MVP. An asynchronous or stream resource can come in `0.2.0` without changing `0.1.0`.

### D2. The host

- Verify the Component Artifact as any Component. Instantiate it with an empty linker, so any import fails linking.
- Apply `StoreLimits` (linear memory cap), fuel per call and an epoch deadline per call. A trap or exhaustion is a source failure for that transaction only.
- Drive `list-bundles` and `read-chunk` through the lot 0 gateway. Each Component call is one bounded chunk.
- A `resolvable` descriptor is resolved by the Runtime from operator-configured sources through `ArtifactSourceAuthority`, looking up the manifest digest. The Component supplies nothing else: no URL, no credentials.
- Decision (2026-12-27, Magnetar#665 box 4, taken under the owner's delegation, not ratified): `Runtime::resolve_kernel_bundle` serves any digest held by an operator-configured absolute directory, not only the digests a Component named. The function takes no Component input, and the operator's directory is the trust boundary: a Component's list is a bounded claim with no authority, and delivery still checks the blob digest, the extractor, the manifest and the trust of the bytes. Filtering on Component-named digests is deferred: it needs per-source state and an API change, and no production caller needs it (the callers today are tests). Revisit it if a kernel directory can ever be written by a less trusted party, or if a Component becomes the only source of names.
- Decision (2026-12-28, taken under the owner's delegation, not ratified): an OCI source is a local OCI image layout, a directory the operator configures and fills with a registry client. The Runtime gets no registry client. A client would bring TLS, authentication, redirects and credentials into the process that serves requests, to do what `oras cp --to-oci-layout` does outside it. The layout is what `release-publish` already writes, so publication and reading are tested against each other. A bundle is found by an annotation of its image manifest that names the kernel manifest digest. Without it, a lookup would have to open every bundle. The annotation is a claim, and delivery still checks the bundle's own manifest. Revisit it if a deployment needs the Runtime to fetch a bundle by itself.
- The observed source is `ComponentServed { component_digest }` for embedded bytes, and the authorized OCI locator for resolved ones.

### D3. Who holds a kernel

Each delivered bundle gets its own `KernelId`, at generation 1, so a generation is one delivered kernel.

- A lease is not counted per generation. A plan holds the `KernelPinSet` it was prepared under, and the set is in use while a plan refers to it (the count of its shared reference, less the registry's own). There is no bookkeeping per token.
- A cached plan is not a holder: the drain drops the cached plans of every set not in force before it counts. A running request owns a copy of its plan. A closed step session and a registered prefix give their set up.
- A recording or decode program is not a holder. It is keyed on the set's id, and is dropped once the set has no holder, before the kernel is released. Set ids are never reused, except that of the empty set, which is dropped like the others.
- A kernel is to be released once it was pinned, is not pinned now and is not kept for rollback, or is revoked. A replaced kernel is released when no set in use contains it. A revoked one is released at once (D5). A refused release is tried again when no set in use contains the kernel.
- The registry then forgets a released, unrevoked kernel, so that the bundle can be delivered again.
- `ProductionLoadedModel` does this; a host driving a `Runtime` alone releases only on revocation.
- A leak shows up in the report as a draining kernel whose holders never reach zero.
- Decision (2026-12-28, taken under the owner's delegation, not ratified): the model of several generations of one `KernelId` (`kernel_generation_leases.rs`, never wired) is removed. A bundle always gets its own `KernelId`, so nothing could have given it a second generation. Task 2.1's notes name the live test of each rule that still applies, and the removed tests that have none.

### D4. Promotion boundary

- A change of pin is the live promotion. The safe boundary is the plan: a plan prepared before it keeps its kernels, and the next plan picks the new ones.
- A request that is mid-decode keeps its plan, hence its kernels, to completion. This matches `Plan Switch Occurs At Safe Generation Boundary` and `Dynamic Tuning Publication Preserves In-Flight Execution`.
- The Runtime's recording keys carry the plan's pin set id; Provider capture keys are unchanged. A step under another set records again.
- Promotion of another generation of one `KernelId` is not live.

### D5. Rollback and revocation

- **Rollback** swaps back to the bundle the operator's last swap replaced. The window holds that one bundle, until the operator's next swap or until the host ends it. A released bundle is refused (`Released`) and must be delivered again.
- **Revocation** removes the kernel from selection immediately and asks the Provider to release it at once, whatever requests hold it: a running request selects again at its next step, so none dispatches the kernel again. The Provider refuses (`InUse`) while a capture or a launch needs the kernel, and the release is retried once no request holds it.
- `RevocationInFlightPolicy`, set by the deployment, applies to a step session whose pins hold the revoked kernel:
  - `AllowToComplete` (default): it completes, never on the revoked kernel;
  - `CancelIfSafe`: it is cancelled at the next step boundary;
  - `FailClosed` and `ProviderSpecific`: it fails there with a structured error, as no Provider has a policy of its own.
- The check also runs between a step and its commit: a revocation that lands after a step ran refuses its token under the policy, so the token is not committed.
- A refused session is closed by the model, so the kernel is released without waiting for the host.
- Revocation survives re-import (`Revocation Survives Re-Import`).

### D6. Promotion policy (RFC Q9, decided)

The decision is per hardware target: the Provider identity, the Device architecture or CPU model with its feature set, and the driver or runtime major version.

- **Evidence.** The candidate generation and the active one are run interleaved on the same host, on a qualified workload. Model, weights, prompts, precision, batch and memory policy are identical (RFC section 11). Each generation gets at least 10 measured runs (a policy minimum).
- **Gain.** The relative reduction of the workload's primary latency metric (end-to-end request latency, or TTFT or TPOT when the workload profile names it). Its 95% confidence interval comes from a bootstrap over the runs, and the gain counts only when that interval excludes zero.
- **No significant regression.** TTFT, TPOT, p95 request latency, peak memory and error rate are guarded. A significant degradation beyond the tolerance (2% by default, a policy parameter) blocks promotion, as does any correctness failure.
- **Bands:**

  | Significant gain | Outcome |
  | --- | --- |
  | 10% or more | automatic promotion on that target |
  | from 5% to below 10% | manual promotion by an operator possible |
  | below 5% | no promotion |

- **Automatic rollback.** After any promotion, the guarded metrics are watched on that target during an observation window. A significant regression against the pre-promotion baseline, a correctness check failure or an error triggers a rollback within the rollback window (D5). The generation is then barred from automatic re-promotion on that target until a new comparison.
- **Evidence from elsewhere** (another target, published evidence from lot 5) informs, but never promotes.
- **Pins.** The explicit pin of lot 1 stays an experiment control, recorded as a pin, not a promotion.

### D7. Answers to RFC questions

- **Q2, the WIT interface:** chunked reads for the MVP, a stream resource later, and manifest identity only in WIT (D1).
- **Q5, the activation boundary:** the plan, with capture keys carrying generations (D4).
- **Q9, benchmarks and thresholds:** D6.

## Risks / Trade-offs

- **Recapture after promotion costs one warm step per pooled store set.** That cost is paid once per promotion, not per token.
- **Lease accounting across the CUDA executor adds bookkeeping** to capture creation and release. These are not per-token paths, because a replay reuses the lease taken at capture.
- **A kernel-package Component could serve a bundle larger than useful.** The gateway quota bounds it whatever the Component does.
- **A comparison costs benchmark time on the target**: at least 10 runs per generation, interleaved. It runs off the token path, as a cold-path campaign, and only for ready generations.
- **The 2% tolerance on guarded metrics is a default.** Each deployment sets it in its policy, like the minimum number of runs.

## Open Questions

- Whether kernel-package Components are discovered from a configured directory or named explicitly in deployment configuration. Proposed: explicit configuration, like Model Artifacts.
