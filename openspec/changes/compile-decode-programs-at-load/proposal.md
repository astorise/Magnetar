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

The `support-qwen38-flash-next` change already names the missing piece: task 1.8, "step replay with paired committed/pending buffers". This change adds the rest of the path from the Component's graph to a replayable decode step, and moves the preparation to model load, where it overlaps the weight ingestion (about 310 s for this export) instead of costing a step.

## What Changes

- **A decode program**, prepared when the model loads, that the Runtime derives from the decode graph a Component built:
  - the fused nodes its Provider advertises;
  - the Kernels selected once, with the buffers and weight resources they read;
  - the cut points where the step needs the host (the barrier invocations, today `moe-experts`).

  The Component supplies the graph only, as before. The program is Runtime-owned and Provider-executed; a Component never sees it, selects it or receives a handle to it.
- **Segmented capture with barriers.** The captured step becomes an ordered list of captured segments and live barrier invocations. A segment replays as one CUDA graph launch; a barrier runs through its normal path with the attributes the replay advanced. On `qwen4_exp` a step then replays 49 segments and runs 48 barrier invocations (one routing round trip each) instead of walking about 855 nodes.
- **Recurrent state under replay** (task 1.8 of `support-qwen38-flash-next`): the state's committed and pending buffers alternate, so a replayed step reads one and writes the other, and accepting or discarding a token has the effect it has on an unreplayed step.
- **Load-time preparation and per-request binding.** The program's kernels, buffers and first capture are prepared while the weights load; a request only binds its KV rows and state buffers, as pooled decode captures already do across requests (`reuse-decode-captures-across-requests`).
- **Fusion passes for the nodes this model spends its step in**, each kept only where a before/after measurement on the real export shows a gain. The dense-model precedent applies: `rmsnorm-matmul` was bit-identical, removed 49 launches a step and was not kept, because each block repeated the normalization.
- **A measurement first.** Before the Runtime or the Provider API changes, the per-node cost of the Runtime's dispatch loop is profiled on the host, because 28 µs a node is inferred from Device gaps and not yet attributed to a cause.

## Capabilities

### New Capabilities

- `compiled-decode-programs`: the contract for preparing, replaying, invalidating and disabling a decode program, including barrier invocations and recurrent state.

### Modified Capabilities

None by default. The delta specs name the existing requirements this extends (`cuda-graph-replay` C04, `optimized-prepared-plans` C02 and C03, the recurrent-state requirements of `support-qwen38-flash-next`) without changing their text.

## Impact

Owning layer: Runtime first-native execution (`kv_state.rs`, `recurrent_state.rs`, `engine.rs`, `graph_execution.rs`), the Provider API's step-capture methods (additive), and the CUDA Provider (segment capture, barrier execution, expert slot indirection).

Existing contracts to reuse:
- [`execution-graph`](../../specs/execution-graph/spec.md)
- [`kernel-execution-plan`](../../specs/kernel-execution-plan/spec.md)
- [`execution-stream`](../../specs/execution-stream/spec.md)
- [`kernel-cache`](../../specs/kernel-cache/spec.md)
- [`memory`](../../specs/memory/spec.md)
- [`cuda-graph-replay`](../../../providers/cuda/openspec/specs/cuda-graph-replay/spec.md)

## Dependencies

- [`capture-and-replay-cuda-graphs`](../archive/2026-11-25-capture-and-replay-cuda-graphs/proposal.md) (C04, implemented): the capture and replay mechanism this change extends.
- [`reuse-decode-captures-across-requests`](../archive/2026-11-24-reuse-decode-captures-across-requests/proposal.md): the precedent for recording a decode step once and binding it per request.
- [`cache-and-optimize-prepared-graphs`](../cache-and-optimize-prepared-graphs/proposal.md) (C02, C03): the graph and plan caches and the fusion passes.
- [`support-qwen38-flash-next`](../support-qwen38-flash-next/proposal.md): the recurrent state protocol (task 1.8) and the `qwen4_exp` export used as the qualification checkpoint.
- [`execute-and-cache-moe-experts`](../execute-and-cache-moe-experts/proposal.md): the expert tables and the arena the barrier invocation drives.

Dependencies are exit-gate prerequisites, not a ban on independent design or hardware experiments.

## Compatibility and authority

No WIT change. A Component keeps building its graph through the `graph-builder` Capability and imports nothing new. It never selects a Provider, a Kernel or a native implementation and never receives a native handle: the decode program is derived by the Runtime from the validated graph, and a fused node is produced only by a Runtime pass, never by a Component.

The Provider API's step-capture methods gain additive, defaulted members (a Provider that does not implement them keeps today's behavior and today's `Unsupported` outcome). Every new path has a disable control and falls back to the per-node step, which stays the reference for equality: replayed and per-node steps produce the same tokens and logits within the declared tolerance. A program is invalidated, and the step runs per node, when a resource it touched changes storage, the instance's mutation version, the Provider, the Kernel Registry revision or the arena's expert slot assignment changes.

## Non-goals

- No JIT compilation of a Component's WebAssembly: Wasmtime already compiles the Component, which runs once per graph and is not on the decode step's path.
- No native code, Kernel or handle supplied by a Component.
- No routing on the Device and no change to which experts a token uses; the host routing round trip stays, and segments are cut at it.
- No work on expert cache misses (the Strata protocol's 94 ms step against the warm 61 ms): that is the arena's admission and prefetch policy, tracked in `support-qwen38-flash-next`.
- No claim of delivered performance from this proposal alone: the figures above are the measured baseline, not a result.
