## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers A05 and belongs at the following boundary: CLI and a transport adapter outside Runtime Core. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `A05` (P0, effort L): Production CLI and minimal service.

Reuse authorized production loading and Runtime sessions for CLI streaming and a minimal concurrent service. Keep authentication, filesystem roots, request size limits and endpoint authorization at the adapter boundary; default to local-only binding until explicitly configured.

Status: **Proposed implementation; production status requires the qualification gates below.** Tasks 1.1 to 1.3 and 2.1 to 2.3 are ticked: the scope was reconciled, and the CLI and the minimal service were built outside this repository, in astorise/Magnetar-cli and astorise/Magnetar-server, with their conformance checks. Tasks 3.1 to 3.7 (qualification, rollout and documentation) were moved to astorise/Magnetar-server, OpenSpec change `qualify-magnetar-runtime-through-service`, tasks 5.3.1 to 5.3.7, which are still open there and are not verified in this repository. Authoring or validating this proposal does not implement an optimization. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `production-inference-serving-boundary`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

- `inference-api`: the result of a generation names the session of its request.

## Impact

Owning layer: CLI and a transport adapter outside Runtime Core. Implementation may span Magnetar and the appropriate pinned Component, Provider, Format or Loader repositories; submodule revisions are updated only after their own validation. No runtime code, dependencies, WIT or canonical specifications are changed by this proposal.

Existing contracts to reuse:
- [`cli-boundary`](../../../specs/cli-boundary/spec.md)
- [`inference-api`](../../../specs/inference-api/spec.md)
- [`production-generation-api`](../../../specs/production-generation-api/spec.md)
- [`server-api-roadmap`](../../../specs/server-api-roadmap/spec.md)

## Dependencies

- `A01`: [`qualify-real-checkpoint-performance`](../../qualify-real-checkpoint-performance/proposal.md).

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside A05 except the explicitly named qualification and compatibility prerequisites.
