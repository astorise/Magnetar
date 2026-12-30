## Why

The warm decode step of Qwen3.8-Flash-Next (`qwen4_exp`, `IQ2_XS`) on the CUDA Provider takes 61 ms, against 43 ms for Strata (23.3 tokens/s) on the same prompts. It is the measure where Magnetar is closest to Strata, and the one where recent Device-side work stopped paying.

Run 47075686626 (RTX 3060, one GPU, 8 steps with a Device event around each node, median step 68 ms with the events and 61 ms without) puts the step this way:

| Part of a warm step | ms a step |
| --- | ---: |
| Gaps between nodes: the Device waits for the next dispatch (6,836 gaps over 8 steps, about 855 nodes a step, 28 µs each) | 24.3 |
| `moe-experts` (48 calls, the host's routing round trip included) | 18.2 |
| `gated-delta-mixer` (36 calls) | 12.2 |
| `gated-residual` (96 calls) | 8.4 |
| `matmul` (217 calls) | 7.0 |
| every other node | about 5 |

Two earlier results say the step is not bound by what the Device computes:

- Fusing the gated residual took its Device time from 11.0 to 8.4 ms a step and the median warm step stayed between 60 and 64 ms (runs 47045678112, 47064515704, 47075686626).
- The ninth round of `support-qwen38-flash-next` measured the host inside the nodes for 37.5 ms of a 65 ms step; the rest is the Runtime's work between nodes.

The Runtime already has the tools that would remove that overhead, and `qwen4_exp` cannot use any of them:

- **Step capture and replay** (`capture-and-replay-cuda-graphs`) turns a decode step into one replay. It is refused for graphs with recurrent state (`!graphs.recurrent` in `first_native_runtime/kv_state.rs`: "a replay would bypass the executor that binds and stages the recurrent state"), and `moe-experts` forbids capture because it downloads the router logits and routes on the host inside the invocation.
- **Graph fusion passes** (`cache-and-optimize-prepared-graphs` C03) cover `matmul-bias`, `matmul-residual`, `silu-mul` and `gated-matmul`, the patterns of a dense Qwen2 layer. None of the nodes that dominate a `qwen4_exp` step matches.
- **Prepared plans and graphs are cached** per prompt length, so the Component is not asked to rebuild the graph each step and a Kernel is not selected again. What remains per step is the node-by-node walk itself.

The `support-qwen38-flash-next` change already names the missing piece: task 1.8, "step replay with paired committed/pending buffers". This change set out to add the rest of the path from the Component's graph to a replayable decode step, and to move the preparation to model load, where it would overlap the weight ingestion (about 310 s for this export). It delivers the replay, and neither the paired buffers nor the preparation at load ("Not built" below).

## What Changes

Scope settled on 2026-12-23 (decision I5 of [`docs/owner-decisions.md`](../../../../docs/owner-decisions.md)): what follows is what the Runtime does. The part of the first proposal that is not built is listed under "Not built".

- **A decode program**, built from two consecutive decode steps of a request that the Runtime ran per node. The Runtime records every Kernel submission and Provider-side copy of both steps, accepts the differences a position explains (an advancing attribute, the resource a state or a history input reads, a KV resource's first dimension, the rows of a table read by row), and replays the second step with those patches. It is the Runtime's: a Component supplies the graph only, never sees the program and receives no handle to it.
- **Recurrent state under replay.** A replayed step binds the state the protocol says is current and stages what it produced as pending, with the code of the per-node step, so accepting or discarding a token has the same effect. That code now stages the states of a step together or not at all: a copy refused half way used to leave some of them pending, which the retry of the step then read, on both paths.
- **What a program is bound to.** The Model Instance's mutation version and the Kernel Registry's revision; when one changes, the step runs per node and a program is built again.
- **A disable control** (`MAGNETAR_DECODE_PROGRAM=0`, `ProductionLoadedModel::set_decode_program`) that also drops the programs held, and counters with the reason of the latest refusal.
- **The measurement that came first**: the per-node cost of the Runtime's dispatch loop, 33.1 ms of a 62.1 ms step (task 1.1).

### Not built

- **Segmented capture with barriers** (a step replayed as 49 CUDA graphs around 48 live expert calls), and the paired state buffers it needs. A replayed step costs the Runtime 2.9 to 4.1 ms (nine configurations, runs 49020636710, 50594151213 and 50599087047), against 47.5 ms for a protocol step on two GPUs: removing all of it would gain less than the 10 % that decision A3 asks for. The CUDA Provider keeps the barrier's mechanism on its own roadmap (F5).
- **Preparation at load.** The program needs two steps of its own request, whose cost is two per-node steps a request. Nothing is prepared at load, whatever the change's name says.
- **New fusion passes.** They belong to `qualify-fusion-and-optimized-attention`, which owns the qualification of a pass.

## Capabilities

### New Capabilities

- `compiled-decode-programs`: the contract for building, replaying, invalidating and disabling a decode program, recurrent state included.

### Modified Capabilities

None by default. The delta specs name the existing requirements this extends (`cuda-graph-replay` C04, `optimized-prepared-plans` C02 and C03, the recurrent-state requirements of `support-qwen38-flash-next`) without changing their text.

## Impact

Owning layer: Runtime first-native execution (`decode_program.rs`, `kv_state.rs`, `recurrent_state.rs`, `engine/step_replay.rs`, `graph_execution.rs`). Neither the Provider API nor a Provider changes.

Existing contracts to reuse:
- [`execution-graph`](../../../specs/execution-graph/spec.md)
- [`kernel-execution-plan`](../../../specs/kernel-execution-plan/spec.md)
- [`execution-stream`](../../../specs/execution-stream/spec.md)
- [`kernel-cache`](../../../specs/kernel-cache/spec.md)
- [`memory`](../../../specs/memory/spec.md)
- `cuda-graph-replay`: repository `astorise/Magnetar-provider-CUDA`, `openspec/specs/cuda-graph-replay/spec.md`

## Dependencies

- [`capture-and-replay-cuda-graphs`](../2026-11-25-capture-and-replay-cuda-graphs/proposal.md) (C04, implemented): the capture and replay mechanism this change extends.
- [`reuse-decode-captures-across-requests`](../2026-11-24-reuse-decode-captures-across-requests/proposal.md): the precedent for recording a decode step once and binding it per request.
- [`cache-and-optimize-prepared-graphs`](../2026-12-28-cache-and-optimize-prepared-graphs/proposal.md) (C02, C03): the graph and plan caches and the fusion passes.
- [`support-qwen38-flash-next`](../../support-qwen38-flash-next/proposal.md): the recurrent state protocol (task 1.8) and the `qwen4_exp` export used as the qualification checkpoint.
- [`execute-and-cache-moe-experts`](../../execute-and-cache-moe-experts/proposal.md): the expert tables and the arena the barrier invocation drives.

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

No WIT change. A Component keeps building its graph through the `graph-builder` Capability and imports nothing new. It never selects a Provider, a Kernel or a native implementation and never receives a native handle: the decode program is derived by the Runtime from the validated graph, and a fused node is produced only by a Runtime pass, never by a Component.

Every new path has a disable control and falls back to the per-node step, which stays the reference for equality: replayed and per-node steps produce the same logits, recurrent state and tokens.

## Non-goals

- No JIT compilation of a Component's WebAssembly: Wasmtime already compiles the Component, which runs once per graph and is not on the decode step's path.
- No native code, Kernel or handle supplied by a Component.
- No routing on the Device and no change to which experts a token uses; the host routing round trip stays.
- No work on expert cache misses (the Strata protocol's 94 ms step against the warm 61 ms): that is the arena's admission and prefetch policy, tracked in `support-qwen38-flash-next`.
- No claim of delivered performance from this proposal alone: the figures above are the measured baseline, not a result.

## Promotion gate (not built)

Removed from the synced main spec (`openspec/specs/compiled-decode-programs/spec.md`) on 2026-12-23: no code or test enforces it. The "performance conflicts with eligibility" scenario in particular (a faster path that violates trust, affinity, memory admission or Component authority is rejected before dispatch) has no enforcement behind it. It stays here as the intended gate for a later change that would build it, and it is not a requirement of the built behaviour.

> This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.
>
> Scenario (not enforced): Evidence is incomplete. WHEN only a contract, fixture, simulated Device, discovery result or hardware skip is available, THEN the support matrix does not label this profile production-validated or claim a measured end-to-end speedup.
>
> Scenario (not enforced): Performance conflicts with eligibility. WHEN a proposed faster path violates trust, affinity, memory admission or Component authority, THEN it is rejected before dispatch regardless of measured speed.
