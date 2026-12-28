## Why

The 29 October 2026 inference optimization roadmap identifies execution gaps beyond Magnetar v1.0.0. Existing contracts provide the foundation, but do not establish production performance for this scope. This change covers B03, B04 and belongs at the following boundary: Formats and loaders; Providers; Runtime validation. It extends local AI execution or its explicitly separated tooling; cluster orchestration remains outside Magnetar Core.

## What Changes

- `B03` (P0, effort XL): Direct GGUF quantized execution.
- `B04` (P1, effort L): Direct GPTQ and AWQ matrix execution.

Preserve validated packed bytes and quantization metadata from GGUF/GPTQ/AWQ ingestion through preparation. Qualify Q8_0 before Q4_K/Q5_K, then GPTQ/AWQ; model calibration identity and packing variants explicitly. Distinguish direct kernels from any opted-in dequantizing fallback.

Status: **Implemented and archived on 2026-12-24; not qualified for production.** The qualification gates (tasks 4.1 to 4.7) moved to astorise/Magnetar-server and were not verified here. Indicative waves, dependencies, priorities, acceptance profiles and unresolved decisions are recorded in the [roadmap coverage index](../../../../docs/roadmaps/inference-optimizations-2026-2028.md).

## Capabilities

### New Capabilities

- `direct-quantized-execution`: an implementation/qualification profile for this work, extending the existing capabilities listed below rather than replacing their baseline contracts.

### Modified Capabilities

None by default; profile-specific replacements, where required, are enumerated in the delta specs and compatibility section.

## Impact

Owning layer: Formats and loaders; Providers; Runtime validation. Implementation may span Magnetar and the appropriate pinned Component, Provider, Format or Loader repositories; submodule revisions are updated only after their own validation. No runtime code, dependencies, WIT or canonical specifications are changed by this proposal.

Existing contracts to reuse:
- [`gguf-format`](https://github.com/astorise/Magnetar-format-GGUF/blob/HEAD/openspec/specs/gguf-format/spec.md)
- [`gguf-model-ingestion`](https://github.com/astorise/Magnetar-loader-GGUF/blob/HEAD/openspec/specs/gguf-model-ingestion/spec.md)
- [`huggingface-model-ingestion`](https://github.com/astorise/Magnetar-loader-HuggingFace/blob/HEAD/openspec/specs/huggingface-model-ingestion/spec.md)
- [`tensor`](../../../specs/tensor/spec.md)
- [`provider-roadmap`](../../../specs/provider-roadmap/spec.md)

## Dependencies

- `A08`: [`qualify-real-checkpoint-performance`](../../qualify-real-checkpoint-performance/proposal.md).
- `B01`: [`execute-native-half-precision`](../2026-12-28-execute-native-half-precision/proposal.md).
- `B02`: [`execute-native-half-precision`](../2026-12-28-execute-native-half-precision/proposal.md).

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

Keep the existing F32/single-Device first-native profile valid. Components import only authorized portable graph/model/compute/state Capabilities and export model graph or scoped result Capabilities where this scope needs them; tooling-only changes add no Component imports/exports. They never choose Providers or Devices or receive native handles. Provider implementations expose real Devices and only qualified compute/movement profiles; native kernels, allocation, streams, events and compiler objects remain Provider-owned. Runtime derives ResourceAffinity and resolves eligible candidates before ranking.

No WIT change is assumed by this draft. Prefer existing contracts. If new portable operators, state or result schemas are necessary, first design a versioned additive WIT extension, validate old/new linking and reject unsupported profiles explicitly; do not alter existing signatures in place. Stateful work uses versioned leases, committed token boundaries and completion-safe retirement, and revalidates trust, affinity and capacity after failure. No optimization creates implicit movement or grants filesystem, network, process, source-control, secret or service authority. Any external adapter declares explicit allowed sources, destinations and identities outside Runtime Core.

## Non-goals

- No claim of delivered performance or production support from contracts, fixtures or Device discovery alone.
- No vendor code in Runtime Core, model-family Provider or native types in WIT.
- No automatic checkpoint downloads, cluster management or mandatory Tachyon dependency.
- No work outside B03, B04 except the explicitly named qualification and compatibility prerequisites.
