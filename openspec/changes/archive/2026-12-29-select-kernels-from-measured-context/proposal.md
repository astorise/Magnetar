## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers C01, C05, C09 and belongs at the following boundary: Runtime selection policy; benchmark tools. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `C01` (P0, effort L): Measured benchmark to selection pipeline.
- `C05` (P1, effort L): Context specialized kernel selection.
- `C09` (P1, effort M): Pinned execution and rollback controls.

Connect real benchmark results to the existing performance model and eligibility pipeline. Index by workload phase and hardware context, record provenance and sample uncertainty, and support pinned selections, targeted disable controls and safe generation rollback.

Status: **Proposed implementation; production status requires the qualification gates below.** All tasks are future work; authoring or validating this proposal does not implement an optimization. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `measured-kernel-selection`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

- `multi-device-placement`: replace "Kernel Registry Candidate Selection Is Provider-Ranked, Not Provider-Filtered By Affinity" with "Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection" for the explicitly qualified profile; retain the baseline outside that scope.

## Impact

Owning layer: Runtime selection policy; benchmark tools. Implementation may span Magnetar and the appropriate pinned Component, Provider, Format or Loader repositories; submodule revisions are updated only after their own validation. No runtime code, dependencies, WIT or canonical specifications are changed by this proposal.

Existing contracts to reuse:
- [`kernel-performance-model`](../../../specs/kernel-performance-model/spec.md)
- [`kernel-selection-policy`](../../../specs/kernel-selection-policy/spec.md)
- [`kernel-registry`](../../../specs/kernel-registry/spec.md)
- [`generation`](../../../specs/generation/spec.md)

## Dependencies

- `A01`: [`qualify-real-checkpoint-performance`](../../qualify-real-checkpoint-performance/proposal.md).
- `A06`: [`attribute-redacted-inference-costs`](../2026-12-20-attribute-redacted-inference-costs/proposal.md).
- `C02`: [`cache-and-optimize-prepared-graphs`](../2026-12-28-cache-and-optimize-prepared-graphs/proposal.md), for `C05` and `C09` only. `C01` does not depend on it: `C01` comes first, `C02` and `C03` depend on `C01`, and `C05` and `C09` follow `C02`.

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside C01, C05, C09 except the explicitly named qualification and compatibility prerequisites.
