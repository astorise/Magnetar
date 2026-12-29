## Why

Qwen3.8-Flash-Next (`qwen4_exp`, `IQ2_XS`) on the CUDA Provider is 1.2 to 1.6 times Strata's figures on the same node, and what remains is not the Device's compute.

| Measure (two GPUs, one run each, one pod, layer split `5,3`) | Magnetar | Strata (run 48482270287) | Ratio |
| --- | ---: | ---: | ---: |
| First token of a short question | 1.35 to 1.41 s | 0.85 s | 1.6 |
| Decode step | 56 to 57 ms | 40.2 ms | 1.4 |
| Warm 4K prefill | 21.3 to 21.6 s | 17.34 s | 1.2 |

Rounds 25 to 32 of [`support-qwen38-flash-next`](../../support-qwen38-flash-next/design.md) hold the measurements. A decode step in which every expert is resident costs 40 ms on the Device against 43 ms for Strata. The difference is how cache misses are served: about 14 to 15 ms of host time a step (routing 2.6 to 3 ms, file reads 8.7 to 10.1 ms, launch 1.5 ms), serialized with the Device by 48 host routing round trips a step (one per MoE layer) in a step the Runtime walks node by node with host replay. The barriers of [`compile-decode-programs-at-load`](../2026-12-23-compile-decode-programs-at-load/proposal.md) are the target design of its section 2, which is not implemented. Strata serves a layer's misses on three lanes (the Device cache, DMA from locked host memory, and a share computed in place on the CPU) and keeps that work inside the Device's time (round 26). What Provider-side policy can still win is bounded: a perfect static profile of the question about 6 ms, launching resident experts first 2 to 5 ms with a rounding risk, and a host tier nothing under a 24 GiB container (round 32).

Where the code lives makes this harder to change:

- **Model-specific semantics accumulate in the core.** `magnetar-provider-api/src/operator_semantics` holds the reference semantics of Mamba 2 and 3, differential attention, gated-delta, `ngram_ple`, `qsa_select`, sigmoid routing and others. A model family adds a semantic there and an implementation in every Provider.
- **The CUDA Provider mixes two things.** Its sources are about 30,600 lines of Rust and 12,000 lines of CUDA that NVRTC compiles at initialization, and 25 distinct `MAGNETAR_*` variables tune it. They hold model-specific kernels (`qwen3_5.rs`, `gated_residual.rs`, `qsa_select.rs`, `ngram_ple.rs`) and a model-independent MoE offload machinery of about 4,400 lines (arena, host tier, reader pool, routing trace, look-ahead options) that the Gemma 4 `gguf-moe` path already shares.
- **The Qwen Component only describes a graph.** Its `lib.rs` is 1,563 lines and calls the `graph-builder` Capability.

Contracts for compiling and caching kernels exist and have no user: `ProviderKernelCompilationApi` negotiates a `KernelSourceFormat` and no Provider implements it; `KernelArtifactCache` is content-addressed and qualified; lots 0 to 5 of the [accelerator packages RFC](../../../../docs/rfcs/accelerator-packages-2026-11-23.md) cover trust, launch descriptors and delivery for binaries.

The question this change records: could a Component ship the model-specific kernels and routing it needs as a verified, portable program that a Provider compiles at load and caches, and would that, with Device-side routing and a miss lane, close the gap? It does not answer it. It orders the measurements that decide it.

## What Changes

Exploration only. No code, no WIT and no spec delta.

- **Three tracks, separable.** A (where code lives), B (kernel programs shipped by a Component, with their JIT and cache), C (decode performance). C does not wait for B, and B is not justified by the decode gap alone.
- **Three forms of what a Component ships** (O1 signed CUDA C per backend, O2 a closed IR with a verifier and per-backend lowerings, O3 the same IR for glue, routing and small kernels with the heavy kernels staying Provider intrinsics), with O3 recorded as the provisional recommendation.
- **Three spikes with a readout and a decision rule each:** the ceiling of a CPU lane (S1), Device-side routing with a slot table and a miss queue (S2), and reading misses without a CPU copy inside a 24 GiB container (S3).
- **A decision gate** after the spikes: track B is justified by performance, by portability only, or not now. Spec deltas are written only after it.
- **What does not move to a Component:** the arena, the host tier, the reader pool, DMA, eviction and every native handle stay with the Provider.
- **Four decisions recorded on 2026-12-11 with the maintainer** (design D9 to D12): the Runtime owns the host-memory budget and hands each Provider a quota declared by configuration; an optimizer of the declared values in low-load phases is an optional stage of track A, never an authority; S2 is folded into task 2.5 of `compile-decode-programs-at-load` and both read one Device buffer; the CPU lane's behaviour is declared by configuration, its mechanism stays with the Provider that owns the Device and its kernels come from the CPU Provider, and nothing ships before S1.
- **The overlaps with pending changes**, with the boundary each keeps.

## Capabilities

### New Capabilities

None yet. A candidate, `component-shipped-kernel-programs`, is named in the design and created only after the decision gate.

### Modified Capabilities

None.

## Impact

Owning layer: Runtime kernel compilation and the CUDA Provider first, Model Components later. This change touches no code.

Existing contracts to reuse:
- [`provider-kernel-compilation`](../../../specs/provider-kernel-compilation/spec.md)
- [`kernel-artifact`](../../../specs/kernel-artifact/spec.md)
- [`kernel-cache`](../../../specs/kernel-cache/spec.md)
- [`kernel-execution-plan`](../../../specs/kernel-execution-plan/spec.md)
- [`kernel-registry`](../../../specs/kernel-registry/spec.md)
- [`execution-graph`](../../../specs/execution-graph/spec.md)
- [`model-component-graph-contract`](../../../specs/model-component-graph-contract/spec.md)

## Dependencies

None as prerequisites. Related changes, each keeping its own scope (the boundaries are in the design):

- [`compile-decode-programs-at-load`](../2026-12-23-compile-decode-programs-at-load/proposal.md): the decode program, its segments and its barriers. Only its host replay has landed (tasks 1.1, 1.3, 1.6 and 4.4); the segmented capture with barriers (section 2) is not implemented, so a step still runs node by node.
- [`execute-and-cache-moe-experts`](../../execute-and-cache-moe-experts/proposal.md) and [`operate-budgeted-weight-residency`](../../operate-budgeted-weight-residency/proposal.md): Runtime policy for expert residency and memory admission.
- [`enforce-local-multigpu-and-expert-placement`](../../enforce-local-multigpu-and-expert-placement/proposal.md): placement across Devices.
- [`define-kernel-artifact-sources`](../2026-12-25-define-kernel-artifact-sources/proposal.md), [`prepare-prebuilt-cuda-kernels`](../../prepare-prebuilt-cuda-kernels/proposal.md), [`prepare-compiled-graph-artifacts`](../../prepare-compiled-graph-artifacts/proposal.md), [`publish-accelerator-packages`](../../publish-accelerator-packages/proposal.md): delivery of binaries and compiled graphs.
- [`evaluate-iree-provider-compilation`](../../evaluate-iree-provider-compilation/proposal.md): a compiler behind a Provider, the closest alternative to a Magnetar IR.
- [`run-bounded-external-autotuning`](../2026-12-29-run-bounded-external-autotuning/proposal.md): campaigns outside the hot path, for qualified kernel candidates. Whether it also covers declared policy values (design D10) is open.
- [`support-qwen38-flash-next`](../../support-qwen38-flash-next/proposal.md): the checkpoint, the baseline and the measured rounds.

## Compatibility and authority

The principles of the accelerator packages RFC hold unchanged for every option this change considers:

1. A Component describes semantics and proposes artifacts; it selects no Provider or Device and holds no native pointer.
2. The Runtime stays the authority on admission, constraints, resources, selection, promotion and rollback.
3. The Provider owns compilation, loading, native handles, execution and release.
4. No compilation or qualification blocks the token decode path.
5. A digest proves the identity of bytes, not their innocuity or a permission to execute.
6. A specialized kernel replaces a known-correct one only when it is admissible, qualified and measured to be useful.

## Non-goals

- Choosing or defining a language or an IR, writing a lowering, a verifier or an interpreter.
- Landing any spike on `main`; spikes run on measurement branches and their results are recorded in the design.
- Moving any code out of a Provider or the core crate.
- Changing the default of any Provider tuning variable.
- Deciding to ship a CPU lane before S1 reports.
