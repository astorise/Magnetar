# Kernel Artifact Sources And Execution Trust

Status: lot 0 of the [accelerator packages RFC](../rfcs/accelerator-packages-2026-11-23.md),
implemented by
[`define-kernel-artifact-sources`](../../openspec/changes/define-kernel-artifact-sources/proposal.md).
The contracts are in `magnetar-kernel`: `kernel_artifact_source`,
`kernel_execution_trust` and `kernel_delivery_lifecycle`. Nothing loads an
external kernel yet. That is lot 1.

## Vocabulary

- **Kernel Exchange Bundle**: a manifest v1 (`kernel.manifest.json`) with its
  blobs, packed as an archive. Defined by `kernel_artifact_manifest`.
- **Kernel Artifact Source**: where bundle bytes come from. Four kinds:
  `ComponentServed`, `LocalPath`, `OciLocator`, `Cache`
  (`KernelArtifactSourceKind`). A source describes bundles and serves chunked
  reads. It never grants trust.
- **`kernel-package` Component role**: a Component that acts only as a Kernel
  Artifact Source. It exports bytes, imports nothing, selects no Provider or
  Device, and registers nothing. Its WIT world is lot 2.
- **Accelerator artifact kinds**: `OperatorKernel`, `FusedKernel` and
  `CompiledGraph`. Only the names are reserved here. `CompiledGraph` is
  specified in lot 4.

## Four identities

| Identity | Definition | Used for |
| --- | --- | --- |
| Manifest digest | sha256 of the canonical manifest bytes (`KernelManifestV1::digest`) | the signed value; pins and revocations |
| Blob digest | sha256 of one blob (`KernelBlobDigest`) | integrity of each blob |
| Bundle identity | `KernelBundleIdentity`: the manifest digest plus the blob digests it references | trust, cache, registry and audit keys |
| Transport digest | sha256 of one packaging as transported (`KernelTransportDigest`) | audit only; a pin the deployment may set |

A repacked bundle keeps its identity: the identity is derived from the
manifest alone. A transport digest never grants trust and never selects a
cache entry.

## Bounded source reads

The gateway drives the read loop (`read_bounded_bundle`), not the source. The
policy is `SourceReadLimits`:

- every request is at most `chunk_bytes`, and a chunk longer than requested is
  rejected before any of its bytes are kept;
- the cumulative quota `max_total_bytes` is enforced whatever the descriptor
  declares: after the quota, one probe byte is requested, and any byte fails;
- `max_chunks` bounds the number of chunks;
- `deadline_ticks`, measured on a caller-supplied clock, cancels the read;
- the bytes must total the declared size. The declared size is a claim;
- the transport digest is computed progressively, and checked against a
  pinned value when the descriptor carries one.

`stage_bounded_bundle` runs the read on an ingestion transaction (`Created` to
`Staged`, cancelled on failure). The staged bytes then go to the existing
ingestion validation, which is unchanged.

`LocalPath` and `OciLocator` sources are reached only if
`ArtifactSourceAuthority` authorizes their locator (`authorize_source_locator`).
A `ComponentServed` source needs no locator authority: the deployment loaded the
Component. A locator a manifest names on its own authority is never followed.

## Trust versus execution permission

These are two decisions.

**Trust** answers whether the bytes were published by someone the operator
trusts (`KernelTrustStore::evaluate`). It verifies an Ed25519 signature over
the manifest digest string (`sha256:<hex>`) with the verifier Components and
Models use (`magnetar_core::artifact_signature`). The outcomes are `Trusted`,
`Untrusted`, `Revoked` and `Invalid`.

- The key must be in the operator's `trusted_publisher_keys`. A valid signature
  under any other key is `Untrusted`. A Component's own key gains nothing.
- A revoked digest or a revoked key is `Revoked`.
- Envelope metadata (`KernelSignatureEnvelope`) is not an input. Its
  `signature_material` is a digest-typed field, so it cannot carry a 64-byte
  Ed25519 signature. A verified signature is carried as a `SignatureRecord`.
- A pinned manifest digest is `Trusted` without a publisher. It is for
  development, and it never matches an execution permission.
- Unsigned bundles are `Untrusted` under the production policy.

**Execution permission** answers whether a Provider may execute a format from a
publisher on this deployment (`KernelExecutionPolicy`). It is denied by default.
A permission is one `(provider, artifact format, publisher)` triple. Trust,
qualification and a Component's signature never add one.

`preparation_eligibility` checks, in order: not revoked or quarantined, trusted,
permitted, qualified, target compatible. The first failing condition is the
refusal.

### Trust-store document

Kernels read the same trust-store document as Components and Models
(`KernelTrustStore::from_trust_store_document`, owner decision C4). They use its
`trusted_publisher_keys`, `revoked_digests` and `revoked_keys`, and ignore the
rest. The document keeps its current schema name, `magnetar-component-trust`.
There is one revocation mechanism.

### Signing and authorization

Signing is decentralized: each publisher signs its bundles with its own key,
outside the Runtime. Authorization is centralized: the operator lists the public
keys the Runtime accepts. No private key reaches the Runtime or a Component, and
no WIT contract carries key material or a signing operation. A test scans the
Runtime WIT files for these.

## Delivery lifecycle

`KernelDeliveryRecord` moves one bundle, for one Provider, through
`KernelDeliveryStage`:

```text
discovered -> staged -> accepted -> qualified -> prepared -> benchmarked
           -> ready -> active -> draining -> retired
                                  active -> rolled-back
           staged -> quarantined | rejected      (terminal)
```

Each transition needs one authority (`required_authority`): the gateway stages;
the ingestion policy accepts, quarantines or rejects; qualification qualifies;
the Provider prepares; the benchmark profile benchmarks; the registry makes a
candidate ready, drains and retires; promotion activates and rolls back.

A later stage that skips one on the main path is refused, and the error names
the missing stage. Staging does not imply preparation, and preparation does not
imply activation. The record is derived: `stage_from_ingestion` maps ingestion
state onto it, and the authoritative state stays in ingestion and the registry.

## Preparation contracts

The optional `Provider::kernel_preparation_api` defaults to absent. It is
independent of source compilation. The Runtime must authorize and qualify a
bundle before a Provider may prepare it. A request carries the selected
Device, bundle identity, staged bytes and digest, operator binding,
specialization, format, architecture and launch descriptor. The target check
looks for the blob in the bundle, recomputes its digest and matches a Device,
format and architecture together. A prepared handle pairs a Provider ID with
its advertisement. A Provider must refuse release while a capture uses it.

The required `magnetar:cuda-launch@1` extension is data. The parser accepts
one catalog operator with contiguous f32 or bf16 tensors. It checks parameter
indices, typed constants, block dimensions and product, each grid axis and
dynamic shared memory. A single grid expression sets X and defaults Y and Z
to one. The three-axis form is an array. A derived axis uses ceil division
by a positive integer. For example, a flat grid can use
`{"ceil_div":{"element_count":{"input":0}},"by":256}`.

Derived sizes use exact specialization dimensions. Matmul binds its two
inputs to `[m,k]` and `[k,n]`, silu-mul to two `[rows,width]` tensors and
rmsnorm to `[rows,width]` and a weight of length `width` when required.
Other derived shapes, optional inputs and unbounded i32 attributes are
rejected. The Provider still needs to enforce invocation shapes and the
actual Device limits before use.

The `magnetar:cpu-elf@1` metadata models the feature mask of the CPU
Provider's C table. Target and host architecture must match. Only a subset
of the host's usable, policy-capped features is eligible. Unknown bits and
bits for another architecture fail closed. Native code would run in process
without isolation.

These are contract checks. No external image is loaded, pinned, launched or
benchmarked by this path. Hardware qualification and capture lifetime tests
remain pending.

## Non-goals

- Executing an external kernel (lot 1), the `kernel-package` WIT world and
  generation hot swap (lot 2), a CPU native ABI (lot 3), compiled graphs
  (lot 4), publication (lot 5).
- Online revocation checks, key distribution, or a Tachyon dependency.
- Treating a digest, a signature or a passing test as proof that native code is
  harmless. The execution permission is a deployment decision.
