## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers F02, F05, B09 and belongs at the following boundary: Model Component routing semantics; Runtime residency; Provider expert kernels. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `F02` (P2, effort XL): Complete MoE model execution.
- `F05` (P2, effort XL): Trace driven expert residency.
- `B09` (P2, effort XL): Quantized expert kernels.

Implement router/top-k/shared expert graphs, then qualify expert kernels and trace-driven cache policies with bounded hot-layer pinning and top-k prefetch. Distinguish a portable MoE correctness path from later grouped/fused quantized optimization.

Status: **Proposed implementation; production status requires the qualification gates below.** All tasks are future work; authoring or validating this proposal does not implement an optimization. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `moe-execution`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

None by default; profile-specific replacements, where required, are enumerated in the delta specs and compatibility section.

## Impact

Owning layer: Model Component routing semantics; Runtime residency; Provider expert kernels. Implementation may span Magnetar and the appropriate pinned Component, Provider, Format or Loader repositories; submodule revisions are updated only after their own validation. No runtime code, dependencies, WIT or canonical specifications are changed by this proposal.

Existing contracts to reuse:
- [`model-component`](../../specs/model-component/spec.md)
- [`execution-graph`](../../specs/execution-graph/spec.md)
- [`operator`](../../specs/operator/spec.md)
- [`memory`](../../specs/memory/spec.md)
- [`provider-roadmap`](../../specs/provider-roadmap/spec.md)

## Dependencies

- `B03`: [`execute-direct-quantized-weights`](../archive/2026-12-24-execute-direct-quantized-weights/proposal.md).
- `D01`: [`attribute-redacted-inference-costs`](../archive/2026-12-20-attribute-redacted-inference-costs/proposal.md).
- `D02`: [`operate-budgeted-weight-residency`](../operate-budgeted-weight-residency/proposal.md).
- `D05`: [`operate-budgeted-weight-residency`](../operate-budgeted-weight-residency/proposal.md).

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside F02, F05, B09 except the explicitly named qualification and compatibility prerequisites.
