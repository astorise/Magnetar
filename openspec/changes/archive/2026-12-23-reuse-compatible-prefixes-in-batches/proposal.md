## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers D07, E07 and belongs at the following boundary: Runtime prefix index and scheduler. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `D07` (P1, effort L): Operational compatible prefix cache.
- `E07` (P1, effort M): Measured prefix savings in batches.

Use versioned compatibility keys and policy-scoped sealed page ownership. Compare Radix/Trie indexing empirically; integrate matches into batch admission and measure saved prefill rather than lookup counts.

Status: **Proposed implementation; production status requires the qualification gates below.** When this was written, all tasks were future work; `tasks.md` says what was built since, and what was not. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `production-prefix-reuse`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

None by default; profile-specific replacements, where required, are enumerated in the delta specs and compatibility section.

## Impact

Owning layer: Runtime prefix index and scheduler. Implementation may span Magnetar and the appropriate pinned Component, Provider, Format or Loader repositories; submodule revisions are updated only after their own validation. No runtime code, dependencies, WIT or canonical specifications are changed by this proposal.

Existing contracts to reuse:
- [`prefix-cache`](../../../specs/prefix-cache/spec.md)
- [`kv-cache`](../../../specs/kv-cache/spec.md)
- [`generation`](../../../specs/generation/spec.md)
- [`continuous-batching`](../../../specs/continuous-batching/spec.md)

## Dependencies

- `A02`: [`qualify-real-checkpoint-performance`](../../qualify-real-checkpoint-performance/proposal.md).
- `D06`: [`operate-paged-kv-storage`](../2026-12-20-operate-paged-kv-storage/proposal.md).
- `E01`: [`serve-continuous-batches-with-qos`](../../serve-continuous-batches-with-qos/proposal.md).

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside D07, E07 except the explicitly named qualification and compatibility prerequisites.

## Not carried into the main specification

Removed from the delta and from the synced `openspec/specs/production-prefix-reuse/spec.md` on 2026-12-23: no code or test of this change enforces it. It stays here as the intended gate for the qualification, which `astorise/Magnetar-server` carries (change `qualify-magnetar-runtime-through-service`), and is not a requirement of the built behaviour.

> Requirement (not enforced): production-prefix-reuse promotion gate. This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.
>
> Scenario (not enforced): Evidence is incomplete. WHEN only a contract, fixture, simulated Device, discovery result or hardware skip is available, THEN the support matrix does not label this profile production-validated or claim a measured end-to-end speedup.
>
> Scenario (not enforced): Performance conflicts with eligibility. WHEN a proposed faster path violates trust, affinity, memory admission or Component authority, THEN it is rejected before dispatch regardless of measured speed.

Also left out:

- The "explicitly selected profile with its required dependencies and authorized resources" of the two "Qualified execution" scenarios: the reuse was run on fixtures only.
- The avoided prefill **time** of E07: only avoided tokens are counted.
- "Radix/Trie choices SHALL be benchmarked" of D07: it asks for a comparison, not for a behaviour. The comparison is in `design.md`.
