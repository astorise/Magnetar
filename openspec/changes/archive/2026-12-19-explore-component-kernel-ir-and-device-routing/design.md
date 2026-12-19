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

Closed at the gate (2026-12-19, below): O1 is ruled out by D13, and O2 and O3 wait with track B. No capability is created.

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

### D9. The host-memory budget: the Runtime owns it, a configuration declares it

Recorded on 2026-12-11 with the maintainer, answering open question 6.

- **One authority.** The Runtime is the single authority for the host memory that an expert tier, a reserve or a miss queue draws from. It holds one bound for the node and a quota for each Device inside the residency plan of `operate-budgeted-weight-residency`, whose D11 already requires separate and total quotas for weights, KV, workspace, prefetch and captures. Which of those quotas covers an expert tier is not decided here (open question 7).
- **The Provider receives a quota.** It sizes its arena, tier and lane under it and no longer reads the size from an environment variable. Round 32 is the reason: two tiers of 12 GiB, each sized for one Device, pinned 24 GiB in a 24 GiB container and the job was killed.
- **A declared configuration.** A hard bound for the node, stated as a share of the container's `memory.max` that leaves the page cache its part (under 24 GiB the page cache is the host tier that works, rounds 28 and 32), and a share for each Device. Both are validated at load and the sum is checked against the bound.
- **Migration.** The `MAGNETAR_*` variables stay as overrides until the quota exists, with their defaults unchanged. This is track A's policy object and does not wait for the spikes.

### D10. An optimizer in low-load phases is a stage of track A, optional, and comes after the configuration

Recorded on 2026-12-11 with the maintainer.

- **Configuration first.** A fixed, declared set of values (tier size, reserve, layer split, CPU-lane share) is what ships. An optimizer is an extension point on top of it, not a prerequisite for anything in this change, and not for closing the decode gap.
- **A proposer, never an authority.** An optimizer would propose values for a few numeric settings inside an envelope the configuration declares. The proposals are data. The Runtime admits them through qualification, a canary, hysteresis and rollback; the optimizer holds no privilege and runs outside the decode path.
- **It competes for the same resources.** It uses the node's memory and its 3-CPU quota, which the loaded models also use. It must yield as soon as load returns, and its use of host memory counts against the quota of D9.
- **What exists today.** `run-bounded-external-autotuning` specifies campaigns outside the decode path, canaries, immutable generations, hysteresis and rollback for qualified kernel candidates. It does not cover policy parameters such as a budget share, and it does not name a language model as a proposer. Covering them is a delta of that change or a change of its own (open question 7).
- **A model may not be needed.** About five numeric settings can be searched without one. Whether a language model adds anything is not established.

### D11. S2 and task 2.5 of `compile-decode-programs-at-load` share one Device buffer

Recorded on 2026-12-11 with the maintainer.

- **Shared by data.** One Device buffer owned by the Provider holds the table from expert to slot and the queue of misses, with a stable layout. A captured segment receives it as a buffer argument. The launches of a barrier (task 2.5, which reads the experts' slots from a Device buffer) and the routing kernels of S2 read the same buffer, so routing and the slot table are built once, and a segment stays replayable when the slots change because only the buffer's content changes.
- **No code sharing mechanism is needed.** No function pointer on the Device and no dynamic parallelism: a buffer argument is enough.
- **The JIT and its cache (D5) are compatible and not required.** At load they specialize constants such as the number of experts and the top-k. They are not on S2's critical path.
- **S2 is folded into task 2.5** as the spike that precedes it, placed after tasks 2.1 to 2.4 of that change. If S2 passes, its kernels are 2.5's implementation. What S2 had to establish first, whether a captured segment can wait on a flag the host writes, stages 2 and 3a established: the wait is a kernel that polls a flag in mapped host memory (not a stream memory operation), and a captured layer and a captured step of 48 layers waited for the host and passed. The Runtime does not capture the decode steps of models with recurrent or history inputs, so the production path is the per-node queue of stage 3b. Had it not been possible, a segment would end at the barrier and the shared buffer would still hold.

### D12. The CPU lane: the mechanism with the Provider that owns the Device, the kernels from the CPU Provider, the behaviour declared by configuration

Recorded on 2026-12-11 with the maintainer, answering open question 4 in part.

- **Configuration.** Whether the lane exists, how many cores it may use, the largest share of a layer's misses it takes, and the accumulation mode of D7 (a declared tolerance or a fixed order) are settings. A feedback controller may move the share at run time inside the declared bound. An optimizer (D10) may propose values, never exceed the bound.
- **The mechanism** (choosing the misses, sending them, adding the result into the Device's accumulation) lives with the Provider that owns the Device. **The expert kernels** come from the CPU Provider, whose AVX2 changes (`execute-quantized-weights-on-cpu`, `optimize-cpu-simd-and-locality`, `load-specialized-cpu-kernels`) have no task done, or, in track B, from the same program lowered to the CPU.
- **Reserved cores.** The 3-CPU quota is shared with the Runtime's host threads and with the other loaded models, so the configuration reserves cores and the lane never takes more.
- **Nothing ships before S1 and D7's choice.** If S1 finds fewer than about 10 % of a step's misses absorbable, there is no lane and no configuration for it. The default of the accumulation mode is a fixed order, a declared tolerance being opt-in (owner decision F13, `docs/owner-decisions.md`, recorded on 2026-12-19).
- **Where it is tracked.** Task 4.3 of `support-qwen38-flash-next` is attributed to `enforce-local-multigpu-and-expert-placement`. This change moves nothing.

### D13. What a Component may ship for a kernel

Recorded on 2026-12-19 under the owner's delegation, from `docs/owner-decisions.md` (D1) and the kernel sources of `define-kernel-artifact-sources`. It answers whether the Qwen Component could inject an optimized kernel binary.

- **No native code on a Component's own signature.** A Component signed by its owner is not trusted to deliver native CUDA C or a compiled kernel (owner decision D1). This rules out O1 of D4 until a verifier has a track record.
- **An optimized binary reaches a Provider as a kernel package, never through the Component.** The model WIT has no association between a Component and a kernel bundle: the Runtime resolves bundles from an independent catalog by policy. A bundle is trusted only when its key is in the operator's `trusted_publisher_keys`, a Component's own key gains nothing, and execution is denied by default for each Provider, format and publisher (`docs/architecture/kernel-artifact-sources.md`, lines 70 to 101; the "Suivi lot 0" answers to Q3 and Q4 of the accelerator packages RFC).
- **The only kernel form a Component could ship itself is a closed program** behind the fail-closed, fuzzed verifier D1 requires, which is track B, and track B waits (gate below).

## Spikes

They run on measurement branches, one GPU job at a time, and their results are recorded in this design. None lands on `main` as a feature.

### S1. The ceiling of a CPU lane

- **Question.** How many experts can the node's CPUs finish inside the Device's 40 ms step?
- **Method.** An AVX2 dequantizing matrix-vector kernel for `IQ2_XS` over the gate, up and down projections of one expert; microseconds an expert measured on the runner with its 3-CPU quota, alone and with the Runtime's own host threads running (reads and routing).
- **Readout.** `absorbable misses = (cores left x 40 ms) / (microseconds an expert)`, set against the misses a step takes (311 of 1,440 lookups a step on one GPU with the 16 GiB tier, round 25; the two-GPU figure from the trace).
- **Decision rule (proposed).** Fewer than about 10 % of a step's misses absorbable: no CPU lane, and the miss path is a Device and DMA problem only. This needs no GPU time.
- **Result (round 33 of `support-qwen38-flash-next`, run 48828386224).** The experts of the export are not `IQ2_XS`: gate and up are `IQ2_S` (34 layers), `IQ2_XXS` (11) and `IQ1_M` (3), and down is `Q2_0`. On the runner an expert takes 814 us on one thread with the kernels as they were and 617 us with 256-value activation blocks and register accumulators, so the kernels alone could absorb 47 / 94 / 139 % (one, two, three threads) of a step's 311 misses before, and 63 / 122 / 181 % after. The rule's "no lane" branch is therefore not taken. The figure is a ceiling of the kernels: Strata's own pool takes about 2.8 times its kernels in a layer-joined step, the factor of a pool of ours is not measured, and the 256-value blocks need the tolerance of D7.
- **Step model over the recorded misses (`tools/cpu_lane_step_model.py`, no GPU).** The one-GPU trace (44,112 decode layer-groups) shows the decode path missing 2.48 experts a layer on average (p50 2, p90 5, p99 9, at most 10), about 119 experts a step, and 96 % of the missed experts miss all three matrices. With a layer taking 0.81 ms when every expert is held (39 ms over 48 layers) and the path that exists costing 0.14 ms for each missed expert (calibrated so that the step without a lane is 55.7 ms, against 55 to 57 ms measured), a lane that serves the missed experts while the Device computes the held ones gives, with two threads:

  | Expert on the CPU | Device work the lane hides in: 0.4 ms of a layer | 0.8 ms of a layer |
  |---|---|---|
  | ours, 0.62 ms (mask 18) | 69.1 ms | 56.0 ms |
  | Strata's kernel, 0.40 ms | 53.6 ms | 44.6 ms |

  Today's step is 55.7 ms. Read each lane against the path without a lane at the same miss count (the tool's thinned table), with our kernels and two threads: with a 0.4 ms window the lane is slower at every miss count tried (69.1 ms against 55.7 at today's 119 misses a step, 43.7 against 41.8 at 20); with a 0.8 ms window it ties at 119 (56.0 against 55.7) and gains 1.5 ms at 100 misses, 2.8 at 80, 3.5 at 67 and 3.8 ms (8 %) at 50, then less (2.4 ms at 20). With one thread and a 0.8 ms window it is slower than no lane down to about 35 misses a step and about even at 20. With Strata's kernel cost (0.40 ms), two threads and 0.8 ms it gains 11.1 ms at today's 119 misses. The reading is that, with our kernels, the lane gains at most about 4 ms over the path without it and only if the window is wide enough, while the miss count moves the step more (55.7 ms at 119 misses, 48.4 at 67, 41.8 at 20, with no lane); the kernel cost decides whether the lane is worth building.
- **What the model leaves out.** The window (the Device's time between the router's answer and the layer's end) and the cost of handing activations over and getting the result back are not measured; the lane's contention with the host's own thread and the reader pool inside the 3-CPU quota is not modelled; one trace, one GPU, one calibration scalar, and the factor of about 2.8 that a real pool paid over its kernels in Strata's benchmark is not applied. It ranks which parameter decides, it does not predict a step.
- **What would settle it.** The window from the Device's timeline (S2's capture, no extra GPU job beyond it) and the miss count after the arena and placement levers, then this model again with measured values.

### S2. Device routing, a slot table and a miss queue

- **Question.** Can routing and the lookup of an expert's slot move onto the Device, with the misses leaving it as a queue the host serves, and can a captured segment wait on that service without ending?
- **Method.** Native kernels in the CUDA Provider: `top_k` over the router's logits, a table from expert to slot kept in Device memory, a compaction of the misses into pinned host memory. Whether a captured segment can wait on a flag the host writes (a stream memory operation inside a graph) was not verified when this was written; the probe below verified it.
- **Readout.** The chosen expert ids bit-identical to the host's routing on the recorded trace (the 549,999 lookups of round 26); the step's time with the host routing round trips removed, against the current node-by-node step.
- **Decision rule (proposed).** Routing and launch together are 4 to 5 ms of the 14 to 15 ms, so S2 pays alone only up to about that. It is a go if it is bit-identical and shortens the step, and it is judged together with S3.
- **Result of the part that needs no build (the Provider's `host_mapping_probe` example, runs 49090385566 and 49091334466 of `qwen4exp-cuda.yml` with `host_probe`, one run each on one pod: driver 13.05, two RTX 3060).** A captured segment can wait on a flag the host writes. A graph captured as `[kernel, cuStreamWaitValue32 on a host-registered flag, kernel]` instantiates and launches; with the flag unset, 100 ms later the second kernel had not run and the stream still answered `CUDA_ERROR_NOT_READY`; once the host wrote the flag the graph finished 8 to 15 microseconds later (GPU 0: 13 and 12 us, GPU 1: 8 and 15 us). The round trip of a host flag read by a spinning kernel and answered in another host flag has a median of 2.2 us on GPU 0 and 3.2 us on GPU 1 (p99 2.6 and 3.6 us); through `cuStreamWaitValue32` and a kernel it is 3.3 and 4.3 us. On both devices `CAN_USE_STREAM_MEM_OPS_V1` reads 0 and `CAN_USE_64_BIT_STREAM_MEM_OPS` reads 1; the 32-bit wait worked.
- **What the build needs (read in the Provider's code, not measured).** The routing kernel exists: `moe_route_kernel` (one warp a token, softmax and top-k in `moe_route`'s order of operations, ties to the lower expert, capturable; its sums are warp sums, so the weights may differ from the host's sequential sums in the last ulp while the ids follow the same order). What keeps the decode out of a captured graph is `moe_experts_tables`: it forbids capture, takes the router's logits on the host, routes them there, resolves each expert's slot in the arena on the host (`ensure_all`) and passes the slots to the grouped decode kernels (`arena_experts_decode`) as arguments. Each layer therefore pays a copy of the logits to the host and a wait, the host's routing and bookkeeping, and the launches: the 4 to 5 ms of S2's bound, about 80 to 100 us a layer. S2's build is then: (1) a slot table on the Device (class, table and expert to slot, or -1) that `ensure_all` keeps in step with the arena; (2) after `moe_route_kernel`, a lookup that writes the missed matrices to a queue in mapped host memory with a sequence number; (3) variants of the grouped decode kernels that read their slots from Device memory instead of arguments; (4) a host thread that spins on the sequence number (2 to 3 us a round trip, measured above), serves the misses through `ensure_all`, updates the table and writes the flag the captured segment waits on (3 to 4 us); (5) `forbid_in_capture` lifted for that path. A layer whose experts are all held then needs no host work at all.
- **What the probe leaves open for S2.** It is a latency figure, not a step. What a host barrier costs in the decode today is not measured, so no step time follows; a wait inside the production decode graph, among its other nodes and with the miss traffic on the same link, is not tried. The build the readout asks for (Device routing, the slot table, the miss queue, the expert ids bit-identical on the recorded trace) is not started.
- **Result of stage 1 (task 2.5, Magnetar-provider-CUDA#83, GPU job of the PR: 186 tests passed, one run on the node's two RTX 3060).** Built: a slot table on the Device that `ensure_all` keeps in step with the arena (evictions, insertions, abandoned loads), a lookup kernel after `moe_route_kernel` that writes the six offsets and the weight of each chosen expert, or lists it as missed, and slot-reading variants of the three grouped decode kernels (the by-value entries are unchanged). `moe_route_kernel` served 256 experts at most (8 a lane); the export has 512, so it now takes 16 a lane. Agreement: the chosen ids equal `moe_route`'s at 8, 256 and 512 experts for top-k 1, 2 and 10, normalized or not, with distinct, tied and edge-tied logits (weights within 1e-5 relative); the layer's output equals the host-resolved launch's within 1e-4 of its scale on the same arena; the missed experts the lookup lists are the ones the arena does not hold; with an arena of eight slots a class, the table follows three evictions. Host time of the layer, experts held (median of 50, min and max): **48.3 us (47.3 to 94.8)** against **104.3 us (103.6 to 147.7)** for the host-resolved layer on the same fixture. The rule above asked for under about 20 us, so **that part of the rule is not met**. Reading, which is mine and not a measurement: what is left is the host's cost of about six launches and the allocations of the layer's outputs, which a captured segment does not pay (the host launches the graph once a step), so the figure that settles the question is the step's time at stage 3, not this one. Uncaptured, the routed layer would take about 2.3 ms of the step instead of 5. Limits: the fixture has 8 experts and top-k 2 (the launches are the same count at 512 and 10, the kernels' time is not); one token only; the routed path does not refresh the arena's recency, so a held expert the Device reads is invisible to the eviction order (stage 2 must give the lookup that job); the missed experts are listed, not served; the layer is not capturable yet (it allocates and `forbid_in_capture` still holds); the Device kernels use warp sums and `expf`, so the weights and sums differ from the host's in the last ulps.
- **Result of stage 2 (task 2.6, Magnetar-provider-CUDA#84, GPU job 49103310749: 187 tests passed, one run on the node's two RTX 3060; 64 experts, top-k 10, IQ2_S gate and up, Q2_0 down, experts read from host memory).** Built: one routed layer captured into a graph as `[zero the output, route, look up slots, signal, wait on the host's flag, reset, look up again, quantize, gated, quantize, down, combine]`. The signal kernel copies the missed ids to words in mapped page-locked memory and, when nothing missed, sets the flag itself, so a layer whose experts are held needs no host work; otherwise it raises a request word. The host takes the request, clears it, loads the missed matrices on the arena's own copy stream (copy and unpacking both there, since the Kernels' stream is blocked by the wait), uploads the slot-table update on that stream, waits for the stream, and writes the flag. The graph's first node zeroes the output because the combine kernel adds into it and a replay would otherwise double it. The captured layer's output equals the host-resolved layer's within 1e-4 of the scale, the chosen experts are the expected ones, all ten ran after the wait, and the host got exactly the requests it should: 10 missed (cold) 30 matrices in 1 request; 0 missed no request over 21 launches; 3 missed (five windows) 9 matrices in 1 request each; 10 missed (three windows) 30 matrices in 1 request each. The signal carries every expert the router chose, not only the missed ones, and the host serves them in a fresh epoch with the held ones first, so a miss evicts what the layer does not read and never what it reads after the wait (Codex's review of the PR found the first version unable to evict at all in a cache used only through this path). A second GPU test (run 49105092481, 188 tests passed) serves six windows of three experts from an arena of eight slots a class, with the layer's held experts as the least recently used in two of them: every output equals the host-resolved layer's, every expert runs, and the arena evicts.
- **Timings of stage 2 (one run, one pod; wall time from before the threads start to after the readback, so it includes spawning them).** 0 missed: 98 us for the first launch, median 102 us (87 to 137) over 20 more. 3 missed: 608 to 740 us, of which the host served 475 to 595 us for 9 matrices (about 55 to 65 us a matrix). 10 missed: 1,581 to 1,651 us, of which the host served 1,456 to 1,486 us for 30 matrices (about 49 us a matrix). The wall time exceeds the host's serving time by 110 to 200 us, about what the 0-missed case costs by itself, so the wait and wake add roughly tens of microseconds; that last step is an inference, not a separate measurement. The experts come from host memory here, so the serving times are a floor: a real step reads files.
- **A hazard the stage found (empirical; the cause is not known).** While a captured layer's stream wait is pending, `cuEventDestroy` on a staging event, and `cuEventSynchronize` on an event an earlier load recorded, do not return, although `cuStreamQuery` reports the copy stream idle and synchronizing the copy stream returns (runs 49100081366, 49101798003 and 49102566026; leaking the events removed the hang, destroying them after the graph finished does not hang). The miss path therefore keeps the events it replaces and the cache destroys them with `reap_retired_events` when no layer is waiting; stage 3 has to call it at the end of each step. The other hazards the stage met are the ones its design already avoids: a load queued on the Kernels' stream or an upload on it would wait behind the wait, and a flag written before the copy stream finishes would let the layer read slots not yet unpacked.
- **What stage 2 leaves open.** One layer, not a step: the integration with the Provider's `KernelCapture`, pooled outputs and `forbid_in_capture`, 48 waits in one graph, the router's logits taken from the Device's buffers inside a captured step (the executor downloads them to the host today), a layer index in the signal so one host loop can serve every layer's tables, the recency of the experts of a layer that asks the host for nothing (only a served layer refreshes its experts), and the step's time against the 47 ms estimate (task 2.7). Earlier layers' slots need no protection from a later layer's service by stream order: the signal kernel of a layer runs after the kernels of the layers before it. Nothing in the Runtime calls this path.
- **Result of stage 3a (task 2.7, Magnetar-provider-CUDA#85, GPU run 49106662278: 189 tests passed, one run on one pod on the node's two RTX 3060).** Built: each routed layer captured as `[zero the output, route, lookup, signal kernel, wait for the host's flag, reset the flag, lookup again, quantize, gated kernel, quantize, down kernel, combine]`. A captured step of 48 routed layers, the number of waits of a decode step, each waiting for the host, measured in that run: cold round 102.7 ms for 48 requests; hot round (nothing missed) 1.75 ms; a round in which three experts a layer are new 33.0 ms. The test `a_captured_step_waits_for_the_host_at_each_of_its_layers` passed. The captured step is a tested mechanism and a measurement tool; it is not the production path of models with recurrent or history inputs (next bullet).
- **Plan correction for stage 3 (facts from the Runtime and the stage 3b plan, no measurement yet).** The Runtime does not capture the decode steps of models with recurrent or history inputs; it replays them node by node. A whole-step captured graph therefore cannot carry these waits on the production path of such a model (Qwen3.8 Flash Next is one). The production path of stage 3 is the per-node routed queue of stage 3b, task 2.8: each routed MoE layer's launches are queued on the Kernels' stream without capture inside the per-node MoE experts path, with one host server thread per executor that serves the missed experts, behind `MAGNETAR_CUDA_ROUTED_DECODE=1`; the node-by-node host path stays the oracle and the fallback. Estimated, not measured, to gain about 2.7 ms a step by itself; its purpose is the base for overlapping the hits with the misses' reads, a recency ring and a CPU lane. Status: built, merged and measured on one GPU (next bullet).

- **Result of stage 3b (task 2.8, Magnetar-provider-CUDA#86 merged as `00a076e`; GPU runs 49132614346 with the mode and 49139956128 without it, one GPU, one pod).** Built: each routed MoE layer's launches are queued on the Kernels' stream without capture, `[zero the output, route, lookup, signal kernel, wait for the host's flag and reset it, lookup again, quantize, gated kernel, quantize, down kernel, combine]`, and one host thread per executor polls the shared words, serves the misses on the arena's copy stream and releases the wait. The mode is opt-in (`MAGNETAR_CUDA_ROUTED_DECODE=1`) and needs `CUDA_MODULE_LOADING=EAGER` from the start of the process: the driver loads a kernel's code at its first launch, and that load does not go ahead while another kernel of the context runs, so a first launch made during a layer's wait never returns, and neither does the wait (this was the freeze of the first hardware runs). The tests that wait on the host run in a child process with that setting. On the recorded protocol (three questions asked three times, one GPU, the Provider's own arena, the six steps of 99 tokens of the second and third appearances) the decode step's median was 62.5 ms with the mode and 76.5 ms without it, the first token 1.79 s against 2.21 s. One run for each arm, and the file cache was not in the same state (the arm without the mode read 98 to 1,971 MB from the storage in the third appearance, the arm with it none), so the gain is not attributable to the mode alone; the measurement and its limits are in the design of `support-qwen38-flash-next` (D12, Magnetar#368, open when this was written).
- **What stage 3b does not establish.** The 47 ms estimate is for two GPUs with the shares 5,3, and it is not tested: the first two-GPU run of the mode (run 49145691349, its one-GPU step first, on the same Provider tree as the measured run) printed five of its nine passes in the usual seven minutes and then nothing for 63 minutes, until it was cancelled by hand. The cause is not found: one hang in two runs with the mode on. Magnetar-provider-CUDA#87 (merged as `72040e2`) bounds the executor's wait for the stream (120 s): past it the state of the server thread, the executor and the signal is printed and kept as a failure, the layers' waits are let through, and the server is given up (the executor takes the host's way from then on), so that a serve still under way cannot leave a flag set for a later layer. The next hang is an error with a state, not a silent wait. The multi-GPU rig prints no server line yet. Task 2.9 is the two-GPU measurement.

- **Result of the hang and of stage 3b on two GPUs (task 2.9; GPU runs 49194254098, 49200931351 and 49634836513, one run each on one pod; the Provider change is Magnetar-provider-CUDA#88, open when this was written).**
  - *What the hang was.* A run with the stall watch armed (49194254098, one GPU, the mode on, 240 s) printed the threads of the process after 54 steps without progress: the test thread ran at 100 % CPU in `sched_yield` under `cuLaunchKernel` (from `quantize_activations`), while the server's thread sat in `pthread_mutex_lock` under `cuStreamQuery`, with a request pending that it had not taken (layer 23, five experts missed) and 46 layers announced against the Device at layer 23 (`13438` queued, `13392` seen). The container had no memory event (`oom 0`) and GPU 0 read 100 %. My reading, not a measurement: the driver's queue of launches was full, the launch spun inside the driver holding a lock the thread's query needed, the Device waited for the thread to release a layer's wait, and the thread waited for the lock. The earlier watchdog and the first dump both called `cuStreamQuery`, which is why neither printed. About 46 launches a layer is derived from that dump (a queue of about a thousand over 22 layers, the depth assumed), not counted.
  - *The change.* The wait kernel counts the waits it passes in the words shared with the host, and the executor holds a layer back, outside every lock the thread needs, while it is `MAGNETAR_CUDA_ROUTED_LOOKAHEAD` layers (6 by default, 0 for no bound) ahead of that count.
  - *One GPU, with it.* Run 49200931351 finished the protocol's nine requests and the 4K prompt in 56 minutes with no stall: decode medians of the second and third appearances 58 to 67 ms (62.5 ms in all), first token 1.67 s. Five of the six runs with the mode before the change stalled, so one pass is an indication; no run with the bound off was made.
  - *Two GPUs, shares 5,3.* Run 49634836513 finished in 56 minutes with no stall. Medians of the second and third appearances of the three questions: decode **50.5 ms** (47 to 54), first token **1.31 s**, the 4K prompt **21.7 and 21.9 s**. The same configuration without the mode (runs 49020 and 48816) gave 47.5 ms in both (45 to 49), 1.00 and 0.98 s, and 20.9 to 21.5 s on the 4K prompt. The mode is **3 ms slower on the decode step, 0.3 s slower to the first token and 0.3 to 0.8 s slower on the 4K prompt (medians of the second and third runs)**: the 47 ms estimate is not met and the mode does not close the gap to Strata (40.2 ms, 0.85 s, 17.34 s), at 1.26 times its decode step against 1.18 times without the mode.
  - *Limits.* One run, one pod; the file cache's state was not made equal between the arms; the first token's and the 4K prompt's differences are not explained. The multi-GPU rig still prints no server line, so that the mode ran on both executors rests on the report's host columns, which read 0 MB from the files and 0.0 ms of host time a step as the one-GPU runs with the mode do (the mode off reads 42.8 MB and 8.5 ms on GPU 0), and on the environment variable applying to every executor of the process; it is not proven by a line of the server.
  - *Reading (mine, not measured).* The gain on one GPU (76.5 to 62.5 ms, about 295 misses a step) came from the host's per-layer work, which a routed layer does not pay. With two GPUs the arenas hold most of the experts (GPU 0 misses about 90 matrices of 900 a step, GPU 1 about one of 540), the host's time is about 10 ms a step in all, and a layer that misses still stops the Device until the thread has served it, so the mode hides no transfer. It stays opt-in and off by default; it is not the lever for the two-GPU decode step.

### S3. Reading misses without a CPU copy

- **Question.** Can the Device read an expert's bytes from the host mapping without the CPU copying them, and what does making that mapping readable cost in a 24 GiB container?
- **Method.** Register the mapped file range for Device access, read through it from a kernel, and record `memory.events`, the container's file cache and the step's time. Whether a file-backed mapping can be registered this way was not verified when this was written; the probe below verified it.
- **Decision rule (proposed).** Stop if the registration shrinks the file cache the way the 12 GiB tier did (2.6 GiB against 23.3 GiB, round 32) or raises `oom_kill`.
- **Result (the same two runs; a 3 GiB file the probe writes, evicts and maps read-only).** A read-only file mapping registers for the Device, with `READ_ONLY` (with or without `DEVICEMAP`); without `READ_ONLY` the driver answers `CUDA_ERROR_INVALID_VALUE`. Registering takes 0.33 to 0.63 s for 1 GiB and 0.14 to 0.94 s for 3 GiB (the second run, with the pages already read, took 0.14 s). In the container (a 24 GiB limit) 3 GiB registered added no anonymous memory (`anon` 37 to 42 MiB throughout): `file` went from 2,216 to 5,288 MiB, the pages mapped, `unevictable` and `Mlocked` stayed 0 and `memory.events` stayed at 0 for `high`, `max`, `oom` and `oom_kill`. The registered pages are the page cache's own, so unlike the pinned tier of round 32 nothing is held twice; unregistering changed nothing, unmapping and removing the file brought `file` back to 2,216 MiB. The decision rule is not triggered at this size.
- **Rates.** GPU 0 (x16): a 256 MiB copy from the pageable mapping 7.8 to 9.0 GB/s warm (1.9 to 2.0 GB/s for the first read, from the disk), from the registered mapping 11.7 to 12.0 GB/s, a kernel reading it in place 6.3 to 6.6 GB/s (a plain read kernel, not tuned). GPU 1 (x4): about 2.9 to 3.0 GB/s by every road, the link is the limit. Pieces of 480 KiB, the size of an expert matrix, at random places of the warm file, GPU 0: CPU copy into pinned staging and then to the Device (the arena's road, without its reading and unpacking) 93 us a piece (5.3 GB/s); from the pageable mapping 83 us one at a time and 62 us eight in flight; from the registered mapping 46 us one at a time and 44 us eight in flight (10.6 and 11.3 GB/s); read in place by a kernel 48 us. GPU 1: staging 207 us, registered 167 us, in place 169 us.
- **What it is worth, from the recorded routing (`tools/expert_tier_coverage.py` on the 5,3 trace, GPU 0: 80 matrices missed a step, 6,454 distinct pairs of 15,360).** If every missed matrix of GPU 0 travelled the registered road the saving is at most 80 x (93 - 46) us = 3.8 ms a step (3.2 ms with the fit's 86 us a matrix), an upper bound. The share of the misses a registered range holds: 4 GiB 56 % (an oracle that picks the pairs that missed most in this trace, which the repeated questions favour) or 25 % (the first pairs of Strata's ranking); 6 GiB 75 % or 37 %; 8 GiB 93 % or 48 %; 10 GiB 100 % or 58 %. A 6 GiB range chosen by Strata's ranking is therefore worth about 1.2 to 1.4 ms, and 2.4 to 2.8 ms at best with an oracle ranking. GPU 1 gains nothing at the shares 5,3: it misses almost nothing, and its link is the limit.
- **What the probe leaves open for S3.** The step's time (readout), the integration (the loader's mapping, who owns the registered ranges, how they count in the host budget of D9), the cost of registering a working set at start (0.05 to 0.6 s a GiB, by how warm the pages are), a range of the 12 GiB scale of round 32, and whether the kernel can reclaim a registered page under memory pressure (a pinned page is expected not to be, `memory.stat` does not show it as unevictable; no pressure was applied).

Bounds together (task 2.4, recorded on 2026-12-19). S2 was built and measured on two GPUs: the routed decode mode took the step from 47.5 ms (45 to 49, two runs without it) to 50.5 ms (47 to 54, run 49634836513), so it gives nothing at the shares 5,3 instead of the 4 to 5 ms of its bound. S3 is worth 1 to 3 ms a step by the recorded routing (1.2 to 1.4 ms with a 6 GiB range chosen by Strata's ranking, 2.4 to 2.8 ms with an oracle ranking, 3.8 ms if every miss of GPU 0 took it), and was not built. Together they leave the step at about 44.5 to 46.5 ms at best, against Strata's 40.2 ms: 4 to 6 ms (11 to 16 %) stay. S3 alone is 2 to 6 % of the step, under the 10 % gain owner decision A3 asks before a candidate is promoted, so it is not worth a default by itself. S1's step model puts a CPU lane built on our kernels at no gain at today's miss count. One run per arm on one pod; the readings are bounds, not a forecast.

## Staging

1. **Stage 0: S1, S2, S3.** S1 needs no GPU. The others use the node one job at a time, and a lost runner is not re-run.
2. **Decision gate.** Record in this design: the ceiling the spikes found, whether track B is justified by performance, by portability only or not now, and the answers to the open questions. Spec deltas are written after it and not before.
3. **Stage A, any time:** the Provider's policy object, the host-memory quota the Runtime hands it (D9) and a bound on the sum of the Devices' host memory. It is a change of its own. An optional optimizer of the declared values (D10) comes after it.
4. **Stage B1:** the minimal IR with its interpreter and one CUDA lowering behind a Provider setting that is off by default, with the native implementation as oracle.
5. **Stage B2:** one model-specific operator moved into the Qwen Component, then the others one at a time, each against its oracle.

The complete chain (IR, verifier, interpreter, lowering, cache, qualification, specifications) is several lots of the accelerator packages RFC. It is not estimated here.

## Decision gate (2026-12-19)

Passed under the owner's delegation, with `docs/owner-decisions.md` as the authority (F15, F16).

- **Track B is not justified now.** By performance: the spikes show the gap is not in what a kernel program would express. S2 built Device routing, a slot table and a miss queue natively, without any language, and the mode is no faster on two GPUs; S3 is a copy-path change; S1 finds no gain for a lane at today's misses. By portability: no backend beyond the CPU reference and one consumer CUDA GPU is in the supported profile (owner decision A1), so a lowering has no second user to repay it (Risks, first item).
- **What reopens it.** A backend that qualifies and needs the same model-specific kernels as CUDA, or a measured gap that track A and the native levers cannot close (F15).
- **What the provisional choice of D4 became.** O3 was the right shape for what S2 needed, and S2 needed no program at all; O1 is ruled out by D13. No spec delta for an IR, a kernel program Capability or a `KernelSourceFormat` is written.
- **Track A goes on independently** (F16): `govern-provider-tuning-and-host-memory` holds it. Its optimizer of declared values is a change of its own, outside `run-bounded-external-autotuning`, with no language model in it (F12, D10).
- **The decode gap stays a native question**: fewer misses (a ranking built from Magnetar's own routing traces, owner decision G2), the hiding of what remains, and the node's second link (GPU 1 on PCIe x4). None of it needs track B.

## Boundaries with pending changes

Checked on 2026-12-11 by parsing the 35 pending changes' spec deltas and proposals and by keyword search; the prose of each was not read in full.

| Change | Overlap | Boundary |
| --- | --- | --- |
| `compile-decode-programs-at-load` | only its host replay has landed; its section 2 (segmented capture, barriers, task 2.5 making the barrier's launches replayable from a Device slot buffer) would change where the host routing round trips fall; the program is Runtime-derived from the graph | this change adds no node; S2 is folded into task 2.5 as the spike that precedes it and both read one Device buffer (D11); a node or an attribute for Device routing is that change's delta if S2 goes |
| `execute-and-cache-moe-experts` | F05 trace-driven residency and hot-layer pinning are Runtime policy; the arena and tier are Provider-private | the Provider keeps the mechanics; policy inputs would come from F05 |
| `operate-budgeted-weight-residency` | D11 pressure-driven admission with quotas that include prefetch; the host tier is sized for each Device by an environment variable | the Runtime is the one authority for host-memory budgets and hands each Provider a quota (D9); which of D11's quotas covers an expert tier is open; no textual conflict today |
| `enforce-local-multigpu-and-expert-placement` | `Balanced` placement; `MAGNETAR_LAYER_PLACEMENT_SHARES` merged as an override | reconcile when that change is implemented; its tasks were not read in detail |
| `define-kernel-artifact-sources`, `prepare-prebuilt-cuda-kernels` | the binary path and a closed launch descriptor | two paths stay apart: lot 1 never compiles source, a kernel program is compiled |
| `prepare-compiled-graph-artifacts` | the `CompiledGraph` kind | a kernel program is not a compiled graph; the names stay distinct (D3) |
| `evaluate-iree-provider-compilation` | C07 is a compiler behind a Provider, an alternative lowering | an IR would be one more `KernelSourceFormat`; reuse that experiment's compile time, memory and steady-state measurements when choosing |
| `run-bounded-external-autotuning` | campaigns outside the hot path, for qualified kernel candidates; an optimizer of declared policy values (D10) would use the same mechanism | none for compilation, which is at load; policy parameters are not covered today and would be that change's delta or a change of their own |

## Risks / Trade-offs

- **A language with one backend is a CUDA C generator with extra steps.** The lowering cost scales with backends and the parser is the small part. The portability argument holds only when a second Provider needs the same program.
- **Generated kernels may not match hand-written ones.** Hence D4's intrinsics and the oracle of D6.
- **A verifier bug is a native-code vulnerability.** It must fail closed and be fuzzed, and the RFC's trust policy for executable code still applies to the lowered artifact (principle 5).
- **Two sources of truth during migration.** The native implementation and the program coexist until the program has passed qualification.
- **Load time and cache invalidation.** A compiler upgrade invalidates every entry; the cold start is unmeasured.
- **The spikes may show the gap cannot be closed on this node.** Then B stays justified by portability alone and the decode gap stays.
- **A WIT change.** A Component that ships programs needs an export or a Capability. It is not designed here and would be an additive version of `model-component-graph`.

## Open Questions

Answered on 2026-12-19 from `docs/owner-decisions.md`, the authority the owner set for the open questions of these designs.

1. **First goal.** Track A first, independently of the gate; track B not now (F15, F16).
2. **Trust.** Safe by construction, with a mandatory verifier that fails closed and is fuzzed; a Component signed by its owner is not trusted to ship CUDA C (D1). See D13.
3. **Backends.** None beyond the CPU reference and one consumer CUDA GPU until its own repository qualifies against the same suites (A1).
4. **CPU-lane correctness.** A fixed accumulation order by default, a declared tolerance opt-in (F13). D7 and D12 follow it.
5. **Cache policy.** Native to the Runtime; a Component declares hints only and never carries native code behind the cache (F14).
6. Resolved on 2026-12-11 (D9): the Runtime owns the host-memory budget and hands the Provider a quota.
7. **Quotas and the optimizer.** An expert tier uses the shared prefetch quota of `operate-budgeted-weight-residency` (its D11), no new class (F11); the optimizer of policy values is its own change, outside `run-bounded-external-autotuning`, with no language model (F12).
