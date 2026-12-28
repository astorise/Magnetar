## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers D02, D03, D04, D05, D11 and belongs at the following boundary: Runtime MemoryManager; Provider movement; authorized local loaders. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `D02` (P1, effort L): Explicit weight residency planning.
- `D03` (P1, effort L): Measured cost aware residency.
- `D04` (P1, effort L): Authorized bounded weight streaming.
- `D05` (P1, effort L): Completion safe staged buffers.
- `D11` (P1, effort L): Pressure driven memory admission.

Add a logical WeightResidencyPlan over existing pools and replicas. Use measured cost and a conservative policy when predictions fail. Model buffers as EMPTY/INFLIGHT/READY/LEASED/RECLAIM and commit a generation only after I/O, integrity and Device fences. Quotas include captures and prefetch as well as weights/KV/workspace.

Status: **Experimental, opt-in implementation on the Reference CPU f32 profile; production status and promotion require the qualification gates below.** The bounded asynchronous Provider-backed streaming path has Runtime code and tests in this change; the residency planner was already on `main` (see tasks.md 1.1(b)). This is a correctness and accounting increment, not a performance, CUDA or production-qualification claim. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `weight-residency-planning`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

None by default; profile-specific replacements, where required, are enumerated in the delta specs and compatibility section.

## Impact

Owning layer: Runtime MemoryManager; Provider movement; authorized local loaders. This increment changes Runtime and Provider API code and adds conformance tests in Magnetar. Any further Component, Provider, Format or Loader repository work requires its own validation and pinned revision update. No WIT or canonical specification is changed by this increment.

Existing contracts to reuse:
- [`memory`](../../specs/memory/spec.md)
- [`device-memory-pool`](../../specs/device-memory-pool/spec.md)
- [`resource-affinity`](../../specs/resource-affinity/spec.md)
- [`model-loading`](../../specs/model-loading/spec.md)
- [`execution-stream`](../../specs/execution-stream/spec.md)

## Dependencies

- `A07`: [`qualify-real-checkpoint-performance`](../qualify-real-checkpoint-performance/proposal.md).
- `C02`: [`cache-and-optimize-prepared-graphs`](../archive/2026-12-28-cache-and-optimize-prepared-graphs/proposal.md).
- `D01`: [`attribute-redacted-inference-costs`](../archive/2026-12-20-attribute-redacted-inference-costs/proposal.md).
- `D06`: [`operate-paged-kv-storage`](../archive/2026-12-20-operate-paged-kv-storage/proposal.md).

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside D02, D03, D04, D05, D11 except the explicitly named qualification and compatibility prerequisites.
