## Context

The decode step of `qwen4_exp` on two RTX 3060 (12 GB) is 56 to 57 ms with the best layer split, against 40.2 ms for Strata on the same node and the same limits (rounds 25 to 31 of `support-qwen38-flash-next`; Strata run 48482270287). The Device's share is on par: 40 ms when every expert is resident, against 43 ms. The gap is the miss path: file reads 8.7 to 10.1 ms, routing 2.6 to 3 ms and launch 1.5 ms of host time a step, serialized with the Device by 48 host routing round trips a step, one per MoE layer, in a step the Runtime walks node by node (the host replay of `compile-decode-programs-at-load`; its segmented capture with barriers, section 2, is not implemented).

What the rounds have already bounded, so this change does not re-measure it:

| Lever | Result | Round |
| --- | --- | --- |
| A perfect static profile of the question as the cache's content | about 6 ms at most | 26 |
| Launching resident experts before the misses' reads (`MAGNETAR_CUDA_HITS_FIRST`) | -5 ms (one GPU) and -2 ms (two GPUs) on the protocol, +8 and +4 ms on a warm step, and the sum's order changes the rounding (a near-tie flipped "France" to "Germany") | code comment, `expert_tables.rs` |
| A pinned host tier | no gain under a 24 GiB container: it is sized for each Device, so 2 x 12 GiB pinned starves the page cache and the job was killed (exit 137) | 32 |
| Serving every miss from locked memory | about 47 ms at best, so about 4 ms above Strata's 43 ms of the same part (an estimate, not measured) | 26 |

Strata's engine serves a layer's misses on three lanes (the Device cache, DMA from locked host memory, a share computed in place on the CPU). Nothing in Magnetar's Provider API or in a Component can express that today, and the CPU lane is bounded by the node: a 3-CPU quota on an i7-7700 (AVX2, no AVX-512). The CPU Provider measures about 1.9 ms an expert (an upper bound: 0.92 s for a whole step), and Strata's kernels appear about ten times faster (an estimate from reading its source, not a measurement).

What exists on the contract side:

| Piece | State |
| --- | --- |
| `ProviderKernelCompilationApi` (`submit`, `poll`, `cancel`, `result`, `release`) | contract in `magnetar-kernel`; a request carries a `KernelSourceFormat`, a Provider advertises the formats it accepts and a request in another format is rejected before compilation; no Provider implements it |
| `KernelArtifactCache` | content-addressed, with qualification records; a cache hit implies neither trust, qualification, compatibility nor activation |
| Accelerator packages RFC, lots 0 and 1 | binaries: sources, trust, a launch descriptor (`magnetar:cuda-launch@1`) in "a closed vocabulary, never code"; preparation never compiles source |
| CUDA Provider | compiles its embedded CUDA source with NVRTC at initialization |
| `magnetar-provider-api/src/operator_semantics` | reference semantics of the model-specific operators, written by hand, one set for the core and one in each Component that carries a reference |

## Goals / Non-Goals

**Goals:**

- State the three tracks and their independence, so decode performance is not held for a language and a language is not justified by a number it cannot move.
- Record the forms a Component could ship and the provisional recommendation, with what would change it.
- Define the spikes that decide whether the miss path can close the gap, with readouts and decision rules fixed before they run.
- Record where this change touches pending changes and which one keeps each boundary.

**Non-Goals:**

- Any language design, IR, verifier, interpreter or lowering.
- Any change to a Provider, a Component, the core crates or a WIT package.
- Any decision on a CPU lane before S1 reports.

## Decisions

### D1. Three tracks, separable

```
 A. Where code lives          B. Shipped kernel programs         C. Decode performance
 (hygiene, one policy         (what a Component ships, JIT        (Device routing, miss lane,
  object for Provider          at load, content-addressed          CPU lane)
  tuning, no model names       cache, reference interpreter)
  in generic machinery)
```

- C does not need B: Device routing, a slot table, a miss queue and a miss lane are native Provider work and can be measured as such.
- B does not need C: its reasons are portability (one program lowered to each backend instead of one implementation per Provider), shipping a model's kernels with the model, and a verifiable program instead of native code the Runtime must trust.
- A needs neither. It is a clean-up that makes both cheaper.
- A program in B changes no millisecond by itself. The GPU part of the step is already on par and stays hand-written.

### D2. What stays with the Provider

The arena, the host tier, the reader pool, DMA, eviction, the routing trace and every handle stay with the Provider (principle 3). They are not Qwen's: the Gemma 4 `gguf-moe` path already runs through the same expert tables with mixed whole and table experts. Their 25 `MAGNETAR_*` variables are the sign of a missing policy object: a declared, validated set of settings with one place that bounds the sum of what the Devices ask for (round 32 showed no one does). That object is track A and does not wait for anything here.

### D3. What can move to a Component

Architecture-specific operator semantics and kernels: gated-delta mixer, the `q_proj` split, gated residual, sigmoid routing with its bias, and the families listed in `operator_semantics`. A Component would ship them as data a Provider compiles; the Provider and the Runtime keep the authority listed in the proposal.

Candidate names: **kernel program** for what a Component ships. "Decode program" already names the Runtime-owned prepared step of `compile-decode-programs-at-load`, and "compiled graph" is the kind of lot 4; neither may be reused.

### D4. What a Component ships (provisional)

| | O1: CUDA C signed, one per backend | O2: a closed IR, a verifier, a lowering per backend | O3: the same IR for glue, routing and small kernels; heavy kernels stay Provider intrinsics |
| --- | --- | --- | --- |
| Cost | low | high (CUDA, ROCm, Metal, WGSL, CPU SIMD) | medium at the start: one backend and an interpreter |
| Portable | no | yes | yes, except the intrinsics |
| Verifiable | no: native code a policy must trust (RFC section 10) | yes: no pointers, bounded loops, bounded access to declared buffers | yes |
| Dequantizing matmul and tensor-core kernels | maximal speed | at risk: a basic language will not match hand-tuned kernels | maximal speed |
| Qualification reference | by hand | the interpreter | the interpreter |
| New contract | a `KernelSourceFormat` | a `KernelSourceFormat` and an IR specification | the same plus a list of named intrinsics |

Provisionally O3, because the Device's share of the step is already on par and only glue, routing, compaction and elementwise stages are in play. It would change if S1 to S3 show that no program of that kind is needed (then B is portability only) or that the intrinsic list grows to the whole kernel set (then O2 is O1 with extra steps).

A candidate capability, `component-shipped-kernel-programs`, is created after the gate of the staging section and not before.

### D5. The JIT and its cache

- **Provider-side.** The Provider compiles, through `ProviderKernelCompilationApi` and a new `KernelSourceFormat` (principle 3). The Runtime verifies the program, keys the cache and decides eligibility.
- **At load.** Compilation happens while the weights ingest (about 310 s for this export), never on the decode path (principle 4). The NVRTC compile time of the 12,000 lines of CUDA is not recorded in any round and must be measured before a load-time budget is promised.
- **Cache key.** At least the program's digest, the target architecture, the compiler's identity and version, and the specialization constants (head dimensions, quantization format). `KernelCacheKey` already takes a compatibility context.
- **A cache hit is not eligibility.** The existing `kernel-cache` requirement stands: a hit implies neither trust, qualification, compatibility nor activation.

### D6. The reference is the interpreter

Today a model-specific operator has a hand-written reference in the core crate and sometimes another in the Component (`qwen35_delta_reference.rs`, `qwen35_mixer_reference.rs`), and each Provider is qualified against them. With a program, the interpreter running the same text is the reference, and the hand-written one is retired only after both agree on the qualification suites. During migration the native implementation stays the oracle: the compiled program must agree within the declared tolerance and be no slower than a bound fixed in advance.

### D7. Correctness with a CPU lane

Computing a share of a layer's experts on the CPU makes the result depend on the cache's content: the order of the sum and the rounding change with the lane an expert took. The `HITS_FIRST` near-tie flip already shows that this is not hypothetical. Two choices, to be made before any CPU lane ships:

- a declared tolerance on logits and an acceptance rule on tokens, with qualification exercising each lane and their mixes (Strata's choice, to be confirmed by reading its qualification, which I have not done);
- a fixed accumulation order (an `fp32` buffer summed in expert order), which costs speed and may remove part of the gain.

### D8. Scope of a language, if built

- A closed vocabulary: typed buffers declared by the program, scalar arithmetic, elementwise and reduction operations, `top_k`, table lookup, scan or compaction, gather and scatter, and a call of a named Provider intrinsic. No pointers, no unbounded loops, no access outside a declared buffer, no side effect other than writing a declared output.
- Derived from what S2 had to express, not designed ahead of it. The graph-builder WIT warns against claiming a generality no Component needs yet, and this applies here.
- An interpreter first. One lowering (CUDA C text for NVRTC) second. Other backends only when a second Provider needs the same program.

## Spikes

They run on measurement branches, one GPU job at a time, and their results are recorded in this design. None lands on `main` as a feature.

### S1. The ceiling of a CPU lane

- **Question.** How many experts can the node's CPUs finish inside the Device's 40 ms step?
- **Method.** An AVX2 dequantizing matrix-vector kernel for `IQ2_XS` over the gate, up and down projections of one expert; microseconds an expert measured on the runner with its 3-CPU quota, alone and with the Runtime's own host threads running (reads and routing).
- **Readout.** `absorbable misses = (cores left x 40 ms) / (microseconds an expert)`, set against the misses a step takes (311 of 1,440 lookups a step on one GPU with the 16 GiB tier, round 25; the two-GPU figure from the trace).
- **Decision rule (proposed).** Fewer than about 10 % of a step's misses absorbable: no CPU lane, and the miss path is a Device and DMA problem only. This needs no GPU time.

### S2. Device routing, a slot table and a miss queue

- **Question.** Can routing and the lookup of an expert's slot move onto the Device, with the misses leaving it as a queue the host serves, and can a captured segment wait on that service without ending?
- **Method.** Native kernels in the CUDA Provider: `top_k` over the router's logits, a table from expert to slot kept in Device memory, a compaction of the misses into pinned host memory. Whether a captured segment can wait on a flag the host writes (a stream memory operation inside a graph) is **not verified**; confirm it in the driver documentation and on the node's driver before building on it.
- **Readout.** The chosen expert ids bit-identical to the host's routing on the recorded trace (the 549,999 lookups of round 26); the step's time with the host routing round trips removed, against the current node-by-node step.
- **Decision rule (proposed).** Routing and launch together are 4 to 5 ms of the 14 to 15 ms, so S2 pays alone only up to about that. It is a go if it is bit-identical and shortens the step, and it is judged together with S3.

### S3. Reading misses without a CPU copy

- **Question.** Can the Device read an expert's bytes from the host mapping without the CPU copying them, and what does making that mapping readable cost in a 24 GiB container?
- **Method.** Register the mapped file range for Device access, read through it from a kernel, and record `memory.events`, the container's file cache and the step's time. Whether a file-backed mapping can be registered this way is **not verified**.
- **Decision rule (proposed).** Stop if the registration shrinks the file cache the way the 12 GiB tier did (2.6 GiB against 23.3 GiB, round 32) or raises `oom_kill`.

S2 and S3 together are bounded by about 47 ms (D1 table). Beyond it only a CPU lane helps, which S1 decides.

## Staging

1. **Stage 0: S1, S2, S3.** S1 needs no GPU. The others use the node one job at a time, and a lost runner is not re-run.
2. **Decision gate.** Record in this design: the ceiling the spikes found, whether track B is justified by performance, by portability only or not now, and the answers to the open questions. Spec deltas are written after it and not before.
3. **Stage A, any time:** the Provider's policy object and a bound on the sum of the Devices' host memory. It is a change of its own.
4. **Stage B1:** the minimal IR with its interpreter and one CUDA lowering behind a Provider setting that is off by default, with the native implementation as oracle.
5. **Stage B2:** one model-specific operator moved into the Qwen Component, then the others one at a time, each against its oracle.

The complete chain (IR, verifier, interpreter, lowering, cache, qualification, specifications) is several lots of the accelerator packages RFC. It is not estimated here.

## Boundaries with pending changes

Checked on 2026-12-11 by parsing the 35 pending changes' spec deltas and proposals and by keyword search; the prose of each was not read in full.

| Change | Overlap | Boundary |
| --- | --- | --- |
| `compile-decode-programs-at-load` | only its host replay has landed; its section 2 (segmented capture, barriers, task 2.5 making the barrier's launches replayable from a Device slot buffer) would change where the host routing round trips fall; the program is Runtime-derived from the graph | this change adds no node; S2 builds the Device routing and the slot table that task 2.5 needs and is judged with it; a node or an attribute for Device routing is that change's delta if S2 goes |
| `execute-and-cache-moe-experts` | F05 trace-driven residency and hot-layer pinning are Runtime policy; the arena and tier are Provider-private | the Provider keeps the mechanics; policy inputs would come from F05 |
| `operate-budgeted-weight-residency` | D11 pressure-driven admission with quotas that include prefetch; the host tier is sized for each Device by an environment variable | one authority for host-memory budgets; no textual conflict today |
| `enforce-local-multigpu-and-expert-placement` | `Balanced` placement; `MAGNETAR_LAYER_PLACEMENT_SHARES` merged as an override | reconcile when that change is implemented; its tasks were not read in detail |
| `define-kernel-artifact-sources`, `prepare-prebuilt-cuda-kernels` | the binary path and a closed launch descriptor | two paths stay apart: lot 1 never compiles source, a kernel program is compiled |
| `prepare-compiled-graph-artifacts` | the `CompiledGraph` kind | a kernel program is not a compiled graph; the names stay distinct (D3) |
| `evaluate-iree-provider-compilation` | C07 is a compiler behind a Provider, an alternative lowering | an IR would be one more `KernelSourceFormat`; reuse that experiment's compile time, memory and steady-state measurements when choosing |
| `run-bounded-external-autotuning` | campaigns outside the hot path | none: compilation is at load |

## Risks / Trade-offs

- **A language with one backend is a CUDA C generator with extra steps.** The lowering cost scales with backends and the parser is the small part. The portability argument holds only when a second Provider needs the same program.
- **Generated kernels may not match hand-written ones.** Hence D4's intrinsics and the oracle of D6.
- **A verifier bug is a native-code vulnerability.** It must fail closed and be fuzzed, and the RFC's trust policy for executable code still applies to the lowered artifact (principle 5).
- **Two sources of truth during migration.** The native implementation and the program coexist until the program has passed qualification.
- **Load time and cache invalidation.** A compiler upgrade invalidates every entry; the cold start is unmeasured.
- **The spikes may show the gap cannot be closed on this node.** Then B stays justified by portability alone and the decode gap stays.
- **A WIT change.** A Component that ships programs needs an export or a Capability. It is not designed here and would be an additive version of `model-component-graph`.

## Open Questions

1. Is the first goal the portability and hygiene of B, or closing the gap to Strata with C? The order of the staging follows the answer.
2. Must a shipped program be safe by construction, or is a Component signed by its owner trusted to ship CUDA C (O1)?
3. How many backends beyond CUDA are expected soon (ROCm, Metal, WGPU)? They are what repays a lowering.
4. For a CPU lane: a declared tolerance or a fixed accumulation order (D7)?
5. Is the cache's policy declared by the Component with native code behind it, or entirely native?
6. Who owns the host-memory budget the host tier and a miss lane draw from: the Runtime's residency plan or the Provider?
