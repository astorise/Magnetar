# Kernel Artifact Sources And Execution Trust

Status: lot 0 of the [accelerator packages RFC](../rfcs/accelerator-packages-2026-11-23.md),
implemented by
[`define-kernel-artifact-sources`](../../openspec/changes/archive/2026-12-25-define-kernel-artifact-sources/proposal.md).
The contracts are in `magnetar-kernel`: `kernel_artifact_source`,
`kernel_execution_trust` and `kernel_delivery_lifecycle`. The Runtime path that
delivers a bundle to a Provider is `magnetar-runtime`'s `kernel_delivery`
(lot 1). No released Provider has been qualified for external kernels.

## Vocabulary

- **Kernel Exchange Bundle**: a manifest v1 (`kernel.manifest.json`) with its
  blobs, packed as an archive. Defined by `kernel_artifact_manifest`.
- **Kernel Artifact Source**: where bundle bytes come from. Four kinds:
  `ComponentServed`, `LocalPath`, `OciLocator`, `Cache`
  (`KernelArtifactSourceKind`). A source describes bundles and serves chunked
  reads. It never grants trust.
- **`kernel-package` Component role**: a Component that acts only as a Kernel
  Artifact Source. It exports bytes, imports nothing, selects no Provider or
  Device, and registers nothing. Its WIT world is
  `magnetar:kernel-source@0.1.0` (below).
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

## Kernel-package Components

A `kernel-package` Component exports `source` (`list-bundles`, `read-chunk`) of
`magnetar:kernel-source@0.1.0`. `WasmtimeComponentEngine::load_kernel_package`
hosts it (see the [Component Runtime](component-runtime.md)), and
`ComponentServedSource` in `magnetar-runtime` makes it a `ComponentServed`
source whose locator is the digest of the verified artifact.

The listing is read once. It is refused whole if it holds more than 256
bundles, a label over 256 bytes, a manifest digest that is not
`sha256:<64 lowercase hex>`, or one digest twice. Declared sizes and chunks are
bounded by the gateway, and the bytes are validated like those of any source.

An `embedded` bundle is read through `read-chunk`. A `resolvable` one is only
named (`ComponentServedSource::resolvable`): the Runtime looks its manifest
digest up in the operator's sources. No configuration field names a
kernel-package Component: the embedding deployment loads it.

## Bundle directories

`Runtime::resolve_kernel_bundle` takes a manifest digest and returns the first
entry of `kernel_sources`, in sorted order, that holds the bundle, with a
descriptor. An entry that holds a file named `oci-layout` is an OCI image layout
(next section). Any other is a `KernelBundleDirectory` (a `LocalPath` source).
There, the bundle is the regular file
`<64 lowercase hex of the manifest digest>.tar` directly in the directory. Other
names, subdirectories and symbolic links are ignored. The size is that of the
file, never the Component's claim. `deliver_kernel` then checks the locator and
the content as for any source.

Only the operator's configuration names directories, by absolute paths: any
other entry is skipped here. Only the operator should be able to write in them.
A process that swaps a file while it is being read cannot have another kernel
accepted, but a FIFO put there at that moment would block the delivery.

## OCI image layouts

`KernelBundleLayout` (an `OciLocator` source) reads a directory laid out by the
OCI Image Layout Specification, version 1.0.0: what `release-publish
oci-manifest` writes, and what a registry client copies an image into, for
example `oras cp --to-oci-layout`. The Runtime has no registry client: it never
opens a connection, follows no tag, and holds no registry credential. The
operator copies the image and configures the directory.

A bundle is an image manifest that `index.json` names, with exactly one layer of
type `application/vnd.magnetar.kernel-bundle.v1+tar+gzip` and the annotation
`org.magnetar.kernel-manifest-digest`, whose value is the bundle's manifest
digest (`sha256:<64 lowercase hex>`). An entry is ignored if:

- it is something else, such as a Component or an evidence referrer;
- its manifest is over 64 KiB, or is not the content its size and digest name;
- it has no annotation. That is the case of a bundle published before
  `release-publish` wrote one.

A layout of another version, an index over 1 MiB or one that names more than 256
manifests is refused whole. If two images name one bundle, the first in the
index is used. An entry of `kernel_sources` that cannot serve the bundle does
not hide the next one. A file of the layout that is a symbolic link is refused.
A link in place of the `blobs` directory is followed: only the operator should be
able to write in the layout, and the bytes read are checked against their digests
either way.

Three digests stay apart. The image digest is what a registry addresses. The
layer digest is the transport digest, which the gateway checks against the bytes
it reads. The kernel manifest digest is the bundle's identity: the annotation
only claims it, and the delivery refuses a bundle whose own manifest has another
one. A bundle has the same identity whether a Component embeds it or a layout
holds it.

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
- A pinned manifest digest is `Trusted` without a publisher, even when the
  bundle is also signed. It is for development, and it never matches an
  execution permission: `Runtime::deliver_kernel` refuses such a bundle at the
  permission step.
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
rmsnorm to `[rows,width]` and a weight of length `width`. An optional input,
such as that weight, is accepted only when the specialization lists it in
`bound_inputs` and the kernel is passed it. Other derived shapes and
unbounded i32 attributes are rejected. The Provider still needs to enforce
invocation shapes and the actual Device limits before use.

The `magnetar:cpu-elf@1` metadata models the feature mask of the CPU
Provider's C table. Target and host architecture must match. Only a subset
of the host's usable, policy-capped features is eligible. Unknown bits and
bits for another architecture fail closed. Native code would run in process
without isolation.

These are contract checks. The Runtime's tests use a scripted Provider. The
CUDA Provider prepares CUBINs; no other Provider prepares anything.

`tools/kernel-bundle-fixture` compiles checked-in `silu-mul` and `rmsnorm`
sources with NVRTC and signs them with the caller's key; its `rmsnorm` binds the
weight, as most models do. The Device test
`external_kernel_serves_a_real_checkpoint` of
`integration-tests/production-loading` qualifies them against the Reference CPU
and serves them pinned on Qwen2.5-0.5B, `silu-mul` alone and then both (the
`external-kernel` group of the GPU smoke test). The fixture also writes a
`kernel-package` Component at run time (`component::kernel_package`): the test
gets `silu-mul` from one that embeds it, and `rmsnorm` from a configured
directory, by the digest the same Component names. On an RTX 3060 (run
52244288748, CUDA Provider at `e445741e`) both stayed within 2e-6 of the
Reference CPU and gave the built-in kernels' tokens. `silu-mul` ran at the
built-in speed, 4.29 ms a token against 4.28; with the fixture's `rmsnorm` beside
it, 4.41 ms. The other figures are in the tasks of
`prepare-prebuilt-cuda-kernels`.

## Runtime delivery

`Runtime::deliver_kernel` takes a source, a bundle descriptor, read limits, a
trust store, a signature record, qualification evidence, an operator, a Provider
and a Device. It runs these steps in order:

```text
source -> staging -> ingestion -> trust -> permission -> qualification
       -> target -> preparation -> registration
```

A refusal names its step (`KernelDeliveryError`) and leaves nothing staged,
prepared or registered.

It denies by default. An empty `RuntimeConfig` prepares nothing:

| Field | Grants |
| --- | --- |
| `kernel_sources` | locator prefixes a local or OCI source may be read from, whole path segments only; a locator with `..` is refused |
| `kernel_execution` | (Provider, artifact format, publisher) permissions |
| `kernel_qualification` | the suite version and profile evidence must meet |
| `kernel_pins` | which prepared kernel serves an operator |

No file format or environment variable fills these. A Component gains nothing
by serving a bundle.

A host that delivers a kernel its operator put on disk reads each part from a
file:

| File | Read by |
| --- | --- |
| the bundle, `<manifest digest>.tar` | `resolve_kernel_bundle`, on the Runtime or on a loaded model |
| the trust store | `KernelTrustStore::from_trust_store_document` |
| the publisher's signature | `parse_kernel_signature`, the document `campaign-result sign` writes for a result |
| the evidence of the test bench | `parse_qualification_evidence` |

The operator to deliver is the one the evidence names.

**Archive.** The staged bytes are a tar or tar.gz archive. It is read in memory,
with a cap on what decompresses, and is never written to disk. On `wasm32` no
archive is read, so nothing is prepared.

**Qualified** means current evidence (`KernelQualificationEvidence`) about this
bundle, blob, operator, architecture, Provider version, dtype and layout. The
oracle must not be the Provider under test. Evidence limited to a shape envelope
does not count. A rejected, revoked or expired record about the same blob,
operator and architecture outweighs any pass. Evidence is not signed: the
embedding deployment is trusted to pass what its test bench produced.

A bench gives it to another host as a JSON document
(`qualification_evidence_document`):

```json
{
  "schema": "magnetar.kernel-qualification-evidence.v1",
  "manifest": "sha256:<manifest digest>",
  "blobs": ["sha256:<blob digest>"],
  "operator": { "namespace": "magnetar", "name": "rmsnorm", "version": 1, "family": "normalization" },
  "artifact": "sha256:<digest of the qualified blob>",
  "architecture": "sm_86",
  "provider_version": "0.1.0",
  "dtype": "f32",
  "layout": "contiguous",
  "suite": "kernel-bundle-bench@1",
  "profile": { "name": "baseline-correctness", "version": 1 },
  "oracle": { "provider": "magnetar:provider/reference-cpu", "version": "0.1.0" },
  "status": "qualified"
}
```

`status` is `qualified`, `rejected`, `revoked` or `expired`. The last two have a
`reason`. An unknown field refuses the document. What it cannot say, such as a
shape envelope, is refused when it is written, not left out: read back without
it, the evidence would claim more than the bench found. This file is the
operator's word, like the trust store. Whoever can write it can qualify a
kernel, but cannot make an untrusted publisher's kernel run.

**Target.** A target constraint the Runtime cannot verify refuses the artifact:
device type or features, vendor, execution environment, driver compatibility,
memory classes, quantization and dependencies. One launch descriptor serves the
whole manifest, so artifacts of one format must agree on operator and
specialization.

**Provider answer.** The advertisement is untrusted. It must name the requested
Provider, operator, Device and artifact, under a name no other kernel has.
Otherwise the kernel is released. Whatever wider use it claims, the Runtime
registers the kernel for the dtype, layout and exact tensor shapes of its
specialization only.

**Preparing off the token path.** `begin_kernel_delivery` runs every check.
`KernelPreparationTicket::prepare` calls the Provider and borrows nothing from
the Runtime, so it can run on another thread while turns decode.
`complete_kernel_delivery` evaluates trust again, then registers.

**Record.** The delivery record stops at `Prepared`. `Benchmarked` and `Ready`
need benchmark evidence, which is lot 2.

## Pins

A prepared external kernel changes nothing that runs. It is selected only when
`kernel_pins` or a swap names its operator and bundle identity, and only for a
request already bound to its Provider and Device. A kernel is built for one set
of shapes: a decode step and a prompt need one each. The built-in kernel serves
every other node.

`Runtime::swap_kernel_pin` changes a pin while the Runtime runs. It pins a
delivered, unrevoked kernel for the operator, or none with `None`, in one change,
and returns the bundle that was pinned: swapping back to it is the rollback. A
refused swap changes nothing. `kernel_pins` is only the initial choice.

A swap needs a reason. `kernel_swap_report` keeps the last change of each
operator's pin: from which bundle, to which, and its cause. That is the reason
of a swap, the evidence id of a promotion, or the record of a rollback. It is
kept in memory only.

A pin that is not in force is listed by `Runtime::kernel_pin_refusals`: no such
kernel, a refused delivery, a revoked kernel or a released one. Selection goes
on without it.
A pinned dispatch carries `pinned-kernel=<name>` in the per-node event and
`selection: pinned` in the selection observation.

## Promotion

A promotion is a swap of the pin decided from measurements
(`serve-kernel-bundles-and-swap-generations` design D6). `swap_kernel_pin` stays
an experiment control.

`start_kernel_promotions` gives one operator a `TargetPromotionController` on a
`HardwareTarget`: a registered Provider, an architecture (or CPU model) it
prepares kernels for, and a driver or runtime major version.
`Runtime::hardware_target` gives the one a Provider reports of a Device
(`Provider::hardware_identity`), and promotions do not start on another. A
Provider that reports nothing leaves the driver version, and a CPU's features,
to the caller's word. A generation is what serves the
operator: 0 is the built-in kernels, and `kernel_generation` numbers each
delivered bundle. A bundle keeps its number once released and delivered again.

Nothing runs a workload by itself. `compare_interleaved` turns interleaved runs
into the evidence that `submit_kernel_evidence` takes: the runs of a
[kernel trial](#kernel-trial), or the caller's own. Evidence for another target
never promotes, nor does evidence measured on a workload the policy does not name.

| Significant gain | Outcome |
| --- | --- |
| 10% or more | promoted |
| from 5% to below 10% | promoted with an operator's approval |
| below 5%, or a 95% interval that includes zero | refused |

A significant regression of TTFT, TPOT, p95 latency, peak memory or error rate
beyond the tolerance refuses any gain, as does a failed correctness check. The
policy (`PromotionPolicy`) sets the tolerance (2%, or less), the runs per arm
(5, or more), optional budgets for peak memory and p95 latency, and the
qualified workloads (`with_qualified_workloads`). The default policy names none,
so it promotes nothing. A workload is named by its id: the Runtime does not
check what is run under it. The candidate must also fit in 90% of the free
device memory. A candidate that cannot be pinned, that was delivered to another
Provider than the target's or that was prepared for another architecture is not
promoted, and the controller does not change.

Windows are in ticks, which the caller advances with
`advance_kernel_promotions`: there is no clock. `observe_promoted_kernel` takes
the guarded metrics against the baseline. A regression or a correctness failure
inside the observation window pins the previous generation back, releases the
regressed kernel and bars it until evidence with a new id. If the previous
bundle can no longer be pinned (revoked or released), the built-in kernels
serve. `request_kernel_rollback` does the same for an operator within the
rollback window, and its record keeps the operator's reason. When that window
ends, the replaced kernel is released.

A swap or a revocation made elsewhere that changes what serves ends the
promotion in progress: the controller continues from what serves and keeps its
decisions, rollbacks and bars. After a revocation the kernel the promotion
replaced is still released at the end of its rollback window; after a swap it
is up to that swap. `kernel_promotion_report` gives these, the target
and the bundle in force. All of it lives as long as the Runtime. A pin is per
operator, not per target: a Runtime with several Providers or Devices has one
pin for all, and the target only scopes the evidence.

### Kernel trial

A kernel trial has a loaded model (`ProductionLoadedModel`) measure a candidate
against what serves the operator. Either may be the built-in kernels.
`begin_kernel_trial` takes the candidate, a workload and a `KernelTrialConfig`,
and returns a `KernelTrial` that the caller holds. Each `step_kernel_trial` runs
one arm once: every request of the workload twice, or, for a warm-up step, three
times (see below). The caller chooses when, for example while idle: a step takes
the model mutably, so no request runs beside it, and nothing is on the token
path. A hold does not prevent a trial.

The first two steps warm the incumbent and the candidate up and are not counted.
A warm-up runs the workload three times: once with the replay of steps and
prefills off, to see what each arm dispatches, then twice so that the steps to
replay are recorded.
Measured runs then alternate, the incumbent first, for `measured_pairs` pairs,
at least the policy's minimum. `comparison` then gives the `AbComparison` for
`submit_kernel_evidence` or `submit_tuning_evidence`.

A trial changes nothing that serves. An arm's pins are in force for one step
only and are no swap: no report, campaign or rollback slot changes, and no
kernel is released during a step. The pins of a trial arm are not pin changes
either: they do not appear in `kernel_swap_report().last_changes`, and they do
not count in its `swaps`. Only `swap_kernel_pin` records a change (the arms set
the registry's pins directly, with `enter_trial_arm` and `leave_trial_arm`).
The trial holds both arms' pin sets, so their recordings stay between steps;
once it is over or dropped, the next drain forgets them.

A run records the mean TTFT and TPOT of its requests, the p95 of their
end-to-end latencies and the primary latency the workload names. A step changes
the pins, which ends every cached plan. So a measured run runs the workload
twice and times the second pass only: the first prepares the plans, and leaves
both arms in the same state whatever the host ran before the step. The failures,
the tokens and the memory of both passes count. When a run timed its only pass,
the candidate's first token came 1.7 ms later on an RTX 3060, even with one image
in both arms (run 52244288748). The cause is not known (task 3.6 of
`serve-kernel-bundles-and-swap-generations`). The timed second pass does not show
it; what the untimed pass takes in each arm was not measured. The run's peak memory
is the Device's total memory (declared, else configured) less the lowest free
memory the Provider reports at a token. It includes the recordings of both arms,
so it compares runs and is not the footprint of one kernel, and it only covers
the Device of the trial's kernels. Memory taken and given back between two
readings is not seen: a delivered kernel can declare none, but a built-in one may
use some. The Provider is read at the start of each request and at every
token. A peak inside a request's prefill, before its first token, is seen only
through the reading at the start: the Runtime has no other reading there.
`free_device_memory_bytes` of the evidence is the free memory the trial read when
it began, not a figure of the caller. `loaded_memory_bytes` is the memory in use
at that reading (the device total less that free memory). It is already counted in
the candidate's peak, so the free-memory rule (at most 90 percent of the free
memory at load) compares the memory the candidate adds, the peak less the loaded
memory, and the absolute peak budget still compares the full peak. A campaign
result document carries no loaded figure: its loaded figure is the runtime's own
reading at submission, the same as a trial's, not a figure the signer states. A
Provider that reports no free memory, or a Device that declares no total, gives 0,
so the full peak is compared.

A failed request counts as an error of its run. A greedy token that differs from
the incumbent's warm-up makes a run incorrect, which the comparison refuses. The
trial is refused at the start if a request is not greedy, takes the step path or
asks for fewer than two new tokens, if the workload's id is not a valid
identifier or is not one the policy names, or if the Provider reports no free
memory. A Provider that stops reporting in the middle of a step ends the trial
with the same error, after the memory it did report is charged. It only runs on
the loaded model that began it: a step on another is refused, and the trial goes
on. It ends with a named error if the pins changed between two steps, the
candidate was revoked or released, an arm did not dispatch its kernel (or the
built-in arm dispatched a delivered one), an incumbent warm-up request failed,
or a run had no latency to measure. Another operator's change of pins ends it
too.

On an RTX 3060 (run 52253968554) a trial of one image under two identities found
no significant gain, as it should, and the same TTFT in both arms, 11.6 and
11.7 ms. While a run timed its only pass (run 52244288748), the candidate's was
1.7 ms longer, and the TTFT guard rejected a kernel that was not slower.

The test that runs these trials, `a_loaded_model_measures_real_kernels`, took
about 45 s in that run (log lines 07:11:16.9 to 07:12:01.5), and the tuning
campaign after the second trial about 14 s of it (07:11:47.9 to 07:12:01.5),
of which 9.8 s were charged as compute. The three tests of the suite took
176.7 s together. The GPU step's timestamps do not separate the tests, so
these figures come from the log. The cause of the late first token is still open:
it is task 3.6 of `serve-kernel-bundles-and-swap-generations`, which stays unticked
(issue #754 is closed).

### Hold

`hold_kernel_promotions` holds one operator until `resume_kernel_promotions`;
both take a reason. While held, what serves changes only by an operator's act or
a revocation: `submit_kernel_evidence`, and so a campaign result, and
`observe_promoted_kernel` are refused as `Held` with nothing recorded, so no
rollback is automatic. `swap_kernel_pin`, `request_kernel_rollback` and
`advance_kernel_promotions` still act. Ticks count against the windows as usual.

A swap is not a hold. Once promotions are started, evidence that comes after a
`swap_kernel_pin` can still promote another kernel over that pin. To keep a pin,
hold the operator. Before promotions are started, only a swap or a revocation
changes what serves.

A tuning policy that disables `adaptive_retuning`
(`TuningPolicy::disabled_optimizations`) holds every operator from the start,
with its reason, and no resume lifts it. Promotions do not start under a policy
with an unknown name or a blank reason. `kernel_promotion_report` says whether
the operator is held and why, and keeps each hold: its tick, the generation then
in force, its reason, and the tick and reason of the resume.

### Disabled optimization names

`TuningPolicy::disabled_optimizations` takes only the names `fusion` and
`adaptive_retuning`, each with a non-blank reason. The names
`optimized_attention`, `measured_selection` and `context_specialization` are
retired. `RuntimeBuilder::build` refuses a configuration that names one of them,
or any other unknown name, or a blank reason, with
`RuntimeConfigError::DisabledOptimization`. The check runs in every build.
`Runtime::initialize` panics on the same configuration.

Migration: before this change, the refusal of a retired name happened only in
builds with the `wasmtime-component-engine` feature, at model load. Elsewhere a
retired name loaded silently and disabled nothing. Remove the retired entries
from the tuning configuration. Such a configuration now stops at Runtime build
in every build, so an operator who relied on the silent load must drop the
entry first. A disable that was meant to hold a path must use `fusion` or
`adaptive_retuning`, which are the only names that act.

### Tuning campaign

A tuning campaign is a gate the caller runs in front of one operator's
promotion. It is not the [campaign result](#campaign-results) below, which is
one signed document measured elsewhere and decided at once. A tuning campaign
is unsigned, lives in the Runtime, takes the caller's own measurements step by
step, and submits to the promotion only what passed it.

`start_tuning_campaign` takes an ordered list of delivered bundles, a
`CampaignBudget` and a `CampaignConfig`. It is refused when promotions are not
started or are held, when a campaign is running, when the list is empty, longer
than the evaluation budget or has a duplicate, and for a candidate that was not
delivered for the operator, is revoked, released or barred, was delivered to
another Provider or for another architecture than the target's, or is what
serves. One campaign at most per operator.

For each candidate in turn:

1. `submit_tuning_evidence` needs `hysteresis_rounds` consecutive rounds that
   qualify for automatic or manual promotion. A round that does not qualify
   drops the candidate.
2. `observe_tuning_canary` needs `canary_windows` windows whose tail latency
   stays within the policy's tolerance of the incumbent's. A regression stops
   the campaign. After a promotion by the campaign, windows inside
   `cooldown_ticks` are not counted. Give the cool-down at least the length of
   the observation window: a second promotion ends the observation of the first,
   and with it the automatic rollback to what served before.
3. The last window submits the last evidence as `submit_kernel_evidence` does:
   same decision, pin, rollback window and record. A manual offer that the
   configuration does not approve ends the campaign awaiting an operator.

The budgets are evidence rounds, the compute ticks and memory bytes the caller
reports with `charge_tuning_campaign`, and the ticks of
`advance_kernel_promotions` since the start. Exceeding one exhausts the
campaign. The campaign also stops if what serves changes without it (swap,
revocation, rollback, promotion on other evidence) or if the candidate whose
turn it is was revoked or released. An exhausted, stopped or ended campaign
never changes what serves, and a new one can start.

While the operator is held, only `end_tuning_campaign` and
`tuning_campaign_report` act: the other steps are refused as `Held` and spend no
budget, though ticks still count. Nothing here measures, spawns a thread, reads
a clock or runs on a token step.

A host with a loaded model can leave the measuring to a `KernelTuner`. It starts
the campaign, advances the ticks, and calls
`ProductionLoadedModel::step_kernel_tuning` while it is idle. Idle is the host's
contract, and on one loaded model the types enforce it: a request and a step both
take the model mutably, so a step never runs during a request. A host that shares
the model across threads holds its lock for both. One call does at most one step
of one arm of a [kernel trial](#kernel-trial): a measured run, or a warm-up step,
which runs the workload three times. Or it gives the campaign a finished trial:
evidence, or a canary window. A canary window is a whole trial.
Its sample is the mean p95 of each arm, the candidate rounded up and the
incumbent down. After every run the tuner charges the campaign the microseconds
the step took and the rise of the Device memory peak, in bytes, the memory of a step that fails
included. A campaign
started again, even over the same candidates, gets a trial of its own and its own
charges. Evidence ids are `<prefix>:<manifest digest>:<round>`, the round numbered
across the process, so two tuners never give one id, whatever prefix they share.
Nothing is measured while the operator is held or once the campaign is over. A candidate
that gives other tokens than what serves, or that the workload never runs, is
given up: the next one takes its turn, or the campaign stops if it was in its
canary. Another error of a trial is returned and the trial starts again, within
the compute budget.

## Campaign results

A campaign run outside the Runtime proposes its result as a JSON document. It
names a delivered bundle and what was measured of it, and
`submit_campaign_result` decides it. The document grants nothing: it loads no
code, permits no publisher and qualifies no bundle.

So a kernel measured on one machine can be promoted on others:

1. The host that measures runs a [kernel trial](#kernel-trial) and writes the
   bytes of `trial.campaign_result(id, bootstrap)?.document()?` to a file.
2. `campaign-result sign` signs that file. The private key stays with whoever
   measured: the Runtime reads public keys only.
3. The operator of the other machine checks the pair with
   `campaign-result verify`, against its own trust store.
4. Its host passes the document and `parse_kernel_signature` of the signature
   file to `submit_campaign_result`.

```bash
openssl genpkey -algorithm ed25519 -out bench.pem
cargo run -p campaign-result -- sign --result result.json --key bench.pem --out signature.json
cargo run -p campaign-result -- verify --result result.json --signature signature.json \
    --trust-store trust.yaml
```

`sign` prints the key id and the public key, which the operator adds to
`trusted_publisher_keys` once it has checked them with the measurer. It signs
nothing but a campaign result, and overwrites no file.

The document:

```json
{
  "schema": "magnetar.kernel-campaign-result.v1",
  "id": "campaign-1",
  "operator": {"namespace": "...", "name": "...", "version": 1, "family": "..."},
  "target": {"provider": "...", "driver_major": 12, "architecture": "sm_86"},
  "candidate": "sha256:<64 lowercase hex>",
  "based_on": null,
  "workload": "qwen-decode",
  "interleaved": true,
  "candidate_runs": 5,
  "incumbent_runs": 5,
  "gain_permille": 110,
  "gain_lower_bound_permille": 80,
  "correctness_passed": true,
  "guards": {
    "ttft": {"regression_permille": 0, "significant": false},
    "tpot": {"regression_permille": 0, "significant": false},
    "p95_latency": {"regression_permille": 0, "significant": false},
    "peak_memory": {"regression_permille": 0, "significant": false},
    "error_rate": {"regression_permille": 0, "significant": false}
  },
  "candidate_peak_memory_bytes": 1048576000,
  "candidate_p95_latency_us": 900,
  "requested_privileges": []
}
```

Every field is required and no other is accepted. A CPU target has
`"cpu": {"model": "...", "features": []}` instead of `architecture`. `candidate`
and `based_on` are manifest digests; `based_on` is the bundle measured against,
`null` for the built-in kernels. The free device memory is not in the document:
the caller passes it.

The signature is an Ed25519 `SignatureRecord` over `sha256:<hex>` of the
document's exact bytes, carried beside it: reformatting the document breaks it.
Its file has the fields `algorithm` (`ed25519`), `key_id`, `signed_digest` and
`signature`, in hex. The deployment decides who may sign
results by the `KernelTrustStore` it passes: its publisher keys, revoked keys
and revoked digests. A revoked digest refuses the document or the candidate it
names, as does the revocation of a blob of the candidate or of the key that
signed its bundle. Its pinned digests are not read. A signed measurement is the signer's
word: the Runtime does not measure again.

The result is refused, and nothing changes, at the first of these:

1. it is over the size or nesting limit, has a duplicate key, or a field is
   wrong;
2. it is unsigned;
3. the document or key is revoked, the key is not authorized, or the signature
   does not verify;
4. the document was already promoted in this Runtime (`Replayed`);
5. it asks for an execution privilege;
6. the store revokes the candidate's manifest;
7. the operator's promotions are not started;
8. its target is not theirs;
9. `based_on` is not the bundle in force;
10. the candidate was not delivered to this Runtime for the operator, or is
   revoked there, or the store revokes one of its blobs or its signer. Delivery required trust, permission and qualification evidence, so
   this is the qualification check.

Then the measurements are decided as in [Promotion](#promotion). The record
returned says whether the candidate was promoted: a gain of 7% waits for an
operator's approval, and a rolled back result is barred. An explicit
`swap_kernel_pin` back to the previous bundle bars nothing for the candidate's
own kernel, but the document itself is not replayable: the Runtime keeps the
digest of each signed document that promoted a candidate, and a later
submission of the same bytes is refused as `Replayed`, after the signature
check and before any other. A document that waits for an operator, is
rejected, or is refused at any step is not kept, so it can be submitted again.
The set lives as long as the Runtime; it is not persisted, so a restart forgets
it.

## Release

`ProductionLoadedModel` releases a kernel nothing uses any more. A host that
drives a `Runtime` alone releases only revoked kernels, as below.

A kernel is to be released once it has been pinned, is not pinned now and is not
kept for rollback, or once it is revoked. A kernel delivered and never pinned
stays. Each operator keeps one bundle for rollback: the one its last swap
replaced. The operator's next swap ends that window, and
`end_kernel_rollback` ends it at once.

A request's plans hold the set of pins they were prepared under, so a set is in
use while a plan still refers to it. Cached plans are dropped first and do not
count. A closed step session and a registered prefix hold no set. The empty set,
under which only built-in kernels serve, counts like any other. A replaced
kernel waits until no set in use contains it. Then, in this order:

1. every recording and decode program made under a set nobody holds is dropped;
2. the Provider releases the kernel;
3. the registry forgets it, unless it is revoked. Pinning the bundle is refused
   as `Released` until it is delivered again.

A release the Provider refuses is asked again by the next drain. The model
drains when a request ends, after a delivery, a swap or a revocation, and when a
host calls `release_unused_kernels`. While nothing is replaced or revoked, a
drain costs one comparison, and no token step does any of this.

A Runtime that is dropped releases every kernel it still holds, pinned or not;
unloading a model drops its Runtime. The Provider can outlive it and prepares a
bundle once, so a kernel left there would be refused to the next model.

`kernel_swap_report` gives each delivered kernel's bundle, operator and state
(prepared, pinned, kept for rollback, draining or released, and whether it is
revoked), and counts swaps, rollbacks, revocations and releases. A draining
kernel counts the plans that hold it, so one that is never let go shows there.

## Revocation

`Runtime::revoke_delivered_kernels` evaluates every delivered kernel again. One
whose bundle, blob or publisher key is revoked, or which is no longer trusted or
permitted, is revoked in the registry and released at once, whatever requests
hold it: none dispatches it again. A delivery that meets a revocation does the
same for what it revokes. The Runtime does not watch the trust store: the
deployment must call this when the store changes. A release the Provider refuses
(`InUse`) is reported, and retried by the next call or by a model's drain once
no request holds the kernel.

A request keeps the pins it started with: its plans record them, and whatever
prepares a plan for it again selects under them. A pin change reaches only the
requests that start after it. Recordings are keyed by the pin set, so none is
replayed for a plan of other pins.

A revocation reaches a running request too. At its next step the request selects
its kernels again, under the same pins and without the revoked kernel. Every
captured step and decode program is dropped, since a replay reads no registry.
That gives up what a capture held, so a later attempt can release it.

`RuntimeConfig::kernel_revocation_in_flight` says what a step session does when
the pins it holds contain a revoked kernel. The pins decide, not what the next
step would launch: rows the kernel already computed count too. The revocation's
observation names the policy.

| Policy | The session |
| --- | --- |
| `AllowToComplete` (default) | completes, as above, without the revoked kernel |
| `CancelIfSafe` | is refused its next step with `GenerationCancelled` |
| `FailClosed` | is refused its next step with `KernelRevoked`, which names the kernel |
| `ProviderSpecific` | as `FailClosed`: no Provider has a policy of its own |

A refused session is closed at once, so its KV and its kernels are given up
without waiting for the host. The tokens it committed stay valid. A step that
ran before the revocation is refused at its commit, and its token is not kept. In
a served batch, `CancelIfSafe` gives `StepOutcome::Cancel`. `generate` and
`generate_streaming` hold the model to their end, so no revocation reaches them.
Rows of a registered prefix or of an exported state that the revoked kernel
computed stay.

## Non-goals

- Measuring workloads to promote or roll back on its own (lot 2), a CPU native
  ABI (lot 3), compiled graphs (lot 4), publication (lot 5).
- Online revocation checks, key distribution, or a Tachyon dependency.
- Treating a digest, a signature or a passing test as proof that native code is
  harmless. The execution permission is a deployment decision.
