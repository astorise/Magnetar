## Outcome (2026-12-23)

The host replay is built, on by default and measured; the captured segments, the load-time preparation and the new fusion passes are not built and leave this change (decision I5). The sections below keep the reasoning; the ones that describe what is not built say so in their title.

**What the delivered contract gives up.** The first delta spec was written for captured segments. Two of its requirements do not carry over to the host replay, and leave on purpose:

- *"Replay SHALL NOT allocate a resource per step."* A captured graph has the addresses of its buffers in it, so its state needs a fixed pair of buffers. A host replay hands the Provider a new invocation each time, and it does allocate at every step, through the Memory Manager, what the per-node step allocates: a copy of each recurrent state (`copy_tensor_admitted`), the workspaces (`allocate_workspace`), and the outputs whose size follows the position (`admit_kernel_output`). Their cost is inside the 2.9 to 4.1 ms of the table above. Removing them is the work of a captured replay (task 3.1), not of this one.
- *"Memory admission refuses the program."* A program holds no memory of its own, on the Device or in the arena: there is no budget to check before it is built and nothing to refuse. The admissions of a replayed step are the per-node step's, and a refusal is the step's error ("Invalidation and fallback").

One key of the first design is not compared: the Provider. A program belongs to one request, and the KV cache, the state and the weights that request reads are in the storage of one Provider, so another one cannot take the request over. A change in the Provider's status, features or advertisements moves the Kernel Registry's revision, which is compared. The graph's fingerprint is not compared either: the program comes from two steps of the request's own decode graph.

The *discarded attempt* stays required, and is tested on models with recurrent state (task 3.4).

**What a program gives.** The warm decode step of the real `qwen4_exp` export (the second warm pass, 8 tokens, tokens equal to the per-node step's), from the reports of the last three runs of `qwen4exp-cuda.yml` that kept one:

| run | configuration | with programs | per node | Runtime's own time in a replayed step |
| --- | --- | ---: | ---: | ---: |
| 49020636710 | one GPU | 42 ms | 59 ms | 4.1 ms |
| 49020636710 | one GPU, the 4K prompts' job | 40 ms | 59 ms | 3.5 ms |
| 49020636710 | two GPUs | 41 ms | 63 ms | 3.1 ms |
| 50594151213 | one GPU | 42 ms | 65 ms | 4.1 ms |
| 50594151213 | one GPU, the 4K prompts' job | 39 ms | 62 ms | 3.6 ms |
| 50594151213 | two GPUs | 40 ms | 63 ms | 2.9 ms |
| 50599087047 | one GPU | 40 ms | 63 ms | 3.7 ms |
| 50599087047 | one GPU, the 4K prompts' job | 40 ms | 60 ms | 3.9 ms |
| 50599087047 | two GPUs | 41 ms | 63 ms | 3.0 ms |

The last column is the `StepReplay` leaf of the phase ledger, exclusive of the Kernels' leaves, over the five replayed steps of a pass.

**Why the rest is not built.** The Runtime's own time was 33.1 ms a step when this change was written, and the plan was to remove it with captured segments. The host replay removed 29 to 30 ms of it. What is left to a captured segment on the Runtime's side is 2.9 to 4.1 ms. It would also take the Provider's launches off the host, but the step no longer waits for them: the warm step is at the Device's own time, which `support-qwen38-flash-next` puts at 40.2 ms (the two-GPU cost model's step with no miss; the all-hit steps measured 41 to 43 ms). The protocol's step is 47.5 ms on two GPUs (run 49020636710, shares 5,3), and its difference from 40 ms is the misses' transfers, which a captured segment does not touch. So the whole gain in reach is under the 10 % threshold of decision A3, before paying for 48 barriers a step; and the one mechanism measured that keeps the host out of a layer (the routed decode mode, S2 of the archived `explore-component-kernel-ir-and-device-routing`) gave 76.5 to 62.5 ms on one GPU and lost 3 ms on two.

**When to reopen it.** If a profile shows the `StepReplay` leaf, or the Provider's launches, holding more than 10 % of a step that the Device does not hide: a model with many small nodes and few misses, or a faster Device. The design below is then the starting point.

## Context

The warm decode step of `qwen4_exp` takes 61 ms on one RTX 3060; Strata takes 43 ms. Repository inspection for this proposal used `011d30d0` (main on 2026-12-03); the measurement is run 47075686626 (the step's timeline). Canonical specs and implemented paths at that revision take precedence over this text. This is proposed work, not a measured result.

### What the step spends its time on

Run 47075686626, warm pass, a Device event around each node (median step 68 ms with the events, 61 ms without):

| Part | ms a step | Per call |
| --- | ---: | --- |
| gaps between nodes | 24.3 | 28 µs, about 855 a step |
| `moe-experts` | 18.2 | 0.38 ms, 48 a step |
| `gated-delta-mixer` | 12.2 | 0.34 ms, 36 a step |
| `gated-residual` | 8.4 | 88 µs, 96 a step |
| `matmul` | 7.0 | 32 µs, 217 a step |

The step is not bound by what the Device computes: fusing the gated residual took its Device time from 11.0 to 8.4 ms and the median step stayed between 60 and 64 ms. The ninth round of `support-qwen38-flash-next` measured 37.5 ms of a 65 ms step on the host inside the nodes and attributed the rest to the Runtime between them.

### Where the host's time goes (task 1.1, run 47277808375)

The Runtime's phase ledger (A06) times every leaf of a step on the host clock, exclusive of the leaves nested in it. Run 47277808375 reads it for the last warm pass of the real export on one RTX 3060, nodes not synchronized, 7 decode steps, 823 nodes a step, **62.1 ms a step** (the table lists every leaf, in ms a step):

| Part | ms a step | Per node | What it is |
| --- | ---: | ---: | --- |
| Provider, `KernelExecute` | 27.3 | | `submit_kernel` and `complete_kernel` on the host: `moe-experts` 10.4 (48 a step, 218 µs), the 244 nodes the ledger labels `other` (the mixers, the gated residuals and the small nodes) 7.8 (32 µs), `matmul` 3.5 (217 a step, 16 µs), `gated-matmul` 1.3, `rope` 1.1, the rest 3.2 |
| Runtime, `NodeDispatch` | 12.4 | 15 µs | building the invocation and its plan around the Provider's call, exclusive of the leaves below (20 µs for the 244 `other` nodes, 12.7 µs for a `matmul`) |
| Runtime, `NodeInputResolve` | 4.8 | 5.8 µs | reading each input's resource back and binding it |
| Runtime, `KernelResolve` | 3.5 | 4.3 µs | the prepared plan's binding, the advertisement and the dispatch plan, revalidated |
| Runtime, not in any leaf | 5.7 | | the loop's own work and the state's staging (below) |
| Runtime, the KV appends | 1.9 | 54 µs | 36 appends a step |
| Runtime, the rest of the step | 4.7 | | observations 1.5, commit 1.0, output binding 0.8, sampling and logits 1.0, graph, KV and input preparation 0.4 |
| the Device's last kernels | 1.7 | | `OutputMaterialize`: the logits' download, which waits for the stream |

The Runtime's own work is **33.1 ms a step, 53 % of it**; the Provider's launches are 27.3 ms (44 %). The Device's nodes add up to about 37 ms of the 61 ms of the timeline in the proposal: the step is bound by the host, and by the Runtime's 15 µs of bookkeeping and the Provider's 16 to 32 µs of launching a node about as much each. The "28 µs a node" of Device idle time is the sum of the two.

The same loop on a tiny `qwen4_exp` checkpoint with the CPU Providers (callgrind, the instructions collected inside `execute_first_native_graph_nodes`, 352 M, 2,114 node dispatches) says what the per-node work is made of: `malloc` and `free` are 30 % of the instructions, `memcpy` 9 %, `memcmp` 7 % (the string keys of the maps), and the Runtime's side of a node (everything but the Provider's `submit_kernel`, which is 35 %) is about 109,000 instructions, 54,000 of them in the dispatch itself: validating the invocation against the advertisement 6.8 %, building the output target 4.8 %, dropping the dispatch plan 4.6 %, admitting the outputs to the Memory Manager 4.2 %, revalidating the plan 3.6 %, dropping the invocation 3.5 %, cloning the Kernel identifier 3.2 %, building the plan 2.7 %, the recurrent bindings, rebuilt every step, 2.6 %. Nothing in it is computation: it is the same validation and the same allocations for the same 823 nodes, every step.

What the run does not say: the 5.7 ms in no leaf. The ledger has no leaf for the recurrent state's binding and staging (36 copies a step) or for the alias check of the pure operators' outputs, which scans the step's bindings. A replay removes them whatever they are; what is left of the 5.7 ms in a replayed step is read in the ledger once a program exists, and a leaf is added to it then if the remainder is large.

### What the Runtime already does, and why it stops short for this model

- **Graphs and plans are cached.** `CachedGraphs` keeps the graphs a Component built for a prompt length, with their execution order, and the Prepared Execution Plans last prepared for them (`prepared_plans`, keyed by instance, mutation version, Provider and Kernel Registry revision). A step does not call the Component and does not select a Kernel again. The Component is not on the step's path.
- **A step can be captured and replayed** (`capture_step`, `replay_decode_step`, `Provider::begin_step_capture`, `end_step_capture`, `replay_step`). The CUDA Provider captures the stream into a CUDA graph; the integer attributes in `STEP_ADVANCING_ATTRIBUTES` (`position_offset`, `key_count`, `row_offset`) are read from a device-resident replay offset, so a replay at the next position changes no kernel argument. A decode step is recorded once per store set and reused across requests (`execute_pooled_decode_step`).
- **That path is closed to this model twice.** `kv_state.rs` refuses it when the graph has recurrent state (`!graphs.recurrent`, with the trace "decode step with Runtime-owned state"), because a replay would bypass the executor that binds and stages the state. And `moe-experts` downloads the router logits and routes on the host inside its invocation (`run_moe_experts_tables`), which the CUDA Provider forbids in a capture (`forbid_in_capture`).
- **The fusion passes target a dense layer.** `graph_fusion.rs` folds `matmul-bias`, `matmul-residual`, `silu-mul` and `gated-matmul`. A `qwen4_exp` step is dominated by `moe-experts`, `gated-delta-mixer`, `gated-residual` and the small nodes around them.

## Goals / Non-Goals

Goals: make the decode step of a Model Instance whose Component describes recurrent state and expert routing replayable, and keep every result equal to the per-node step. (Preparing it while the weights load was a goal too; it leaves with I5.) Reuse the capture and replay contracts, the plan caches and the fusion pass mechanism. Evidence decides what stays: a pass or a program that does not shorten the measured step is dropped.

Non-goals: see `proposal.md`. In particular there is no compilation of the Component's WebAssembly, no WIT change, no routing on the Device and no work on expert cache misses.

## Decisions

### What is compiled, and by whom

A Component describes a graph through `graph-builder`: operators, attributes, edges, weight and KV references. It supplies no executable and, by C04, never selects or receives a native implementation. Wasmtime compiles the Component itself, and it runs once for each graph it builds.

What this change compiles is the graph the Runtime validated: a **decode program**. The Runtime owns it, binds it to the instance's mutation version and the Kernel Registry's revision, and submits its Kernels to the Provider. A Component cannot request, inspect or influence a program beyond the graph it already builds.

### Three stages (not built)

1. **Prepare, at load.** While the weights are ingested (about 310 s for this export, mostly digest verification, so this adds nothing to the load time), the Runtime:
   - runs the fusion passes the Provider advertises;
   - selects the Kernels once;
   - asks the Provider to specialize and warm what it can without a request: NVRTC modules for the shapes and formats of this model, the capture's buffers (`prepare_capture` already reserves what the next capture needs), the expert arena's plan.
2. **Bind, once per request or store set.** The request's KV rows, recurrent state buffers and inputs are bound to the program. The first decode step of a store set is the recording; later requests of the set replay it, as pooled decode captures do.
3. **Replay, every step.** The Runtime advances the position offset and replays the program.

Prepare stops short of capturing a step at load: the graph a prompt length produces, and the KV and state resources a request owns, exist only with a request. What the prepare stage can move before the first request, and what only the first step can do, is an open question that task 1.3 answers by reading which attributes the decode graph of two prompt lengths differ in.

### Program structure: segments and barriers (not built)

A decode program is an ordered list of items:

- a **segment**: consecutive invocations the Provider captured into one executable (one CUDA graph on CUDA);
- a **barrier**: an invocation the Provider declared as needing the host in the middle of its execution, run live through its normal path with the attributes the replay advanced.

The Provider declares barriers, per Operator, through an additive member of the Provider API; the Runtime does not infer them, and a Provider that declares none gets one segment, today's behavior. The CUDA Provider declares `moe-experts`. On `qwen4_exp` a step is then 49 segments and 48 barriers: the router's matmul is the last node of a segment, the barrier downloads its logits and routes, and the next segment starts at the expert output's first consumer.

While recording, the Provider ends the capture before a barrier, lets the barrier run live and begins a new capture after it. The barrier's own launches (a decode step's grouped expert kernels) stay live; making them a replayable graph that reads expert slots from a Device buffer is a later increment (task 2.5) that only needs the arena's slot addresses to stay valid, and an eviction between steps is exactly what invalidation covers.

### Recurrent state under a captured replay (not built)

Today a step reads the pending state of the current attempt, else the committed one, else zeros, and copies its output under an attempt-unique resource (`RECURRENT_STATE_GENERATION`); accepting the token commits the pending values with the KV layers, and discarding the attempt releases them.

A replay cannot allocate a resource per step, so each state edge gets a **pair of buffers**: a step reads the one the protocol says is current and writes the other, and the Runtime swaps their roles when the token is accepted. A discarded attempt leaves the committed buffer untouched because the step never wrote to it. The program holds two executables per segment that touches state (reading A and writing B, and the reverse), or one executable whose state addresses come from a Device-side selector; which one is cheaper in capture memory is measured in task 3.2. This is task 1.8 of `support-qwen38-flash-next`, which stays open: nothing here has the paired buffers it asks for.

### Invalidation and fallback

Everything a replay needs is checked before its first Kernel runs, because a step that stops half way would have to run again: the Model Instance's mutation version and the Kernel Registry's revision are the ones the program was built under, each state and history it reads is present, and each row table it gathers from is still read by row. A Kernel stops being active only under a new revision of the registry, so a program never names a revoked one. When a check fails the step runs per node, is observed, and a new program is built from the steps after it. `MAGNETAR_STEP_CAPTURE_TRACE=1` names the reason.

Once the first Kernel has run, an error is the step's error. The program submits the Kernels of the per-node step with the same admissions, so the per-node step would meet the same refusal; running it again would hide a failure or repeat a cancelled step. The program is dropped with the error. A retry is correct because the pending state is staged last, after every Kernel has succeeded and the outputs are read, as on the per-node path, and is staged whole or not at all; every output is replaced, and KV rows land beyond the committed ones.

A program lives as long as its request. The step takes it out of the engine's map while it runs and borrows the Runtime exclusively, and every path that releases a program needs that borrow, so a program is not released under a replay in flight. This holds by construction; no test proves it.

A disable control turns programs off for a Model Instance (`MAGNETAR_DECODE_PROGRAM=0`, and `ProductionLoadedModel::set_decode_program(false)` beside the existing `set_graph_fusion`) and drops the ones held. With it off, the step is the per-node step this change is measured against.

### Fusion passes for this model (not built)

New passes use the existing mechanism (a node whose single output feeds one consumer is folded into it, the fused node keeps the consumer's output edge, a pass runs only when the Provider advertises the fused Operator). Candidates are the chains around the dominant nodes: the mixer's small operators (`rope`, `concat`, `split`, `row-scale`, `activation`, `mul`, `residual-add`), `gated-residual` with its `inject` and `final` variants, and the router's `matmul` with the `moe-experts` input. A pass needs evidence of its own, because the dense precedent says a fusion that is bit-identical and removes launches can still lose: `rmsnorm-matmul` removed 49 launches a decode step and moved campaign TPOT from 4.7 to 4.8 ms. Inside a program most launches are already folded into a segment, so a pass is kept only when it also shortens the segment's Device time.

### Qualification

The qualification checkpoint is the real `qwen4_exp` export. A change is accepted when, on the same prompts and the same runner:

- replayed and per-node steps give the same tokens on the real export, and the same logits and recurrent state bit for bit on the tiny checkpoints (the replay executes the same Kernels in the same order);
- the warm median step falls, over at least five runs after a warm-up, with the Device-event timeline showing the gaps removed and not moved;
- the Strata protocol's decode and first-token figures do not get worse;
- cancellation, a discarded attempt, an arena eviction between two steps and a second request behave as on the per-node path.

## Risks / Trade-offs

Of the host replay:

- **Two per-node steps a request.** A program serves the request it was built from, so each request pays two steps before it replays, about 40 ms on the real export.
- **A step that fails is not run again.** An error after the first Kernel is the step's, including a Kernel that is found inactive then, which only a change of the registry during the step could cause and the exclusive borrow of the Runtime excludes.

Of the captured replay (not built), kept for the change that would reopen it:

- **The 28 µs a node is attributed (task 1.1), and it is not one cause.** Run 47277808375 puts 33.1 ms a step in the Runtime's per-node work and 27.3 ms in the Provider's launches, 53 % and 44 % of a 62.1 ms step. A change that shortens only the Runtime's walk (caching the validated dispatch of each node, or replaying the Provider's recorded submissions from the host) leaves the 27.3 ms of launches in place, against the Device's 37 ms, so that the barriers' round trips and the variation of a launch decide which of the two bounds the step; a replay of the captured segments would remove both. The host replay delivered here is the first kind.
- **The gain is bounded by the barriers.** Each of the 48 routing round trips still drains the stream and refills it. A program removes the node-by-node walk between them, not the round trips themselves; a step cannot go below what 48 round trips and the experts' own time cost.
- **Capture memory and instantiation.** 49 segments and two executables for state-touching ones hold more graph memory than one captured step. The Device has about 2.4 GiB free after the arena in the warm pass; that budget would have to be checked through the Memory Manager before such a program is admitted.
- **Expert arena addresses.** Barriers run live, so no segment holds an expert address. A later increment that captures a barrier's launches has to treat the arena's slot assignment as part of the program's fingerprint.
- **Equality with the per-node step.** A fused node may sum in another order. The tolerance is the one this model already shows between thread counts, and an unexplained difference blocks the pass.
- **The first request still records.** A program prepared at load shortens later steps, not the first one's capture. If the prepare stage cannot move the capture itself (open question 1), the first step of a store set costs one per-node step plus the instantiation.

### What changes from one decode step to the next

Measured on two consecutive per-node decode steps of one request (the tiny `qwen4_exp` checkpoints through a Provider that keeps every value resident, and the submission trace of the real export). The decode graph is the same object for every step of a request; the Kernel submissions differ only in:

- the integer attributes of `STEP_ADVANCING_ATTRIBUTES` (a RoPE's `position_offset`, an attention's `key_count`, a KV write's `row_offset`), by exactly one;
- the resource a recurrent state input reads: the previous step's staged output, under a new generation;
- the resource a copy-based KV history read (the cache's committed generation), and the first dimension of every KV resource (the history, its append and the attention that reads it), by exactly one row;
- the rows a node reads from a row table, which depend on the step's tokens.

Nothing else differs: not the Kernels, the other attributes, the workspaces, the other shapes or the other resources.

### A host replay comes first

The Runtime spends 33 ms of a 62 ms warm step (823 nodes) outside the Provider: for every node it resolves the inputs, selects or revalidates a dispatch plan, builds the invocation and releases what it made. The Provider's launches take 27 ms and the Device about 37 ms, so the step is bound by the host. A CUDA graph removes both, but needs the segmented capture and the recurrent state work of sections 2 and 3. The measured differences above allow a first increment that needs neither.

A **host replay** builds the program from two consecutive per-node steps. The Runtime records every Kernel submission and every Provider-side copy of a step (`decode_program.rs`), then diffs the two records one event at a time. A difference is accepted only when it is one of the four above; each is turned into a patch (an attribute advancing from its value, a state or history input bound to the resource the step at hand reads, a first dimension advancing from its value, a row-table input gathered for the step's tokens). Anything else (another Kernel, another attribute, a host-written resource, a bounded history, a shape that changed some other way, a result the Kernels do not write) declines the program for the request, which keeps running per node. A later step replays the second record with the patches applied, submits and completes each Kernel through the same Provider calls, and stages the recurrent state as the per-node step does.

Measured on the real `IQ2_XS` export on the CUDA Provider of the GPU runner (run 47291658105, `qwen4exp-cuda.yml` on the branch `claude/decode-program-host-replay`, merged since; the prompt "The capital of France is", 16 tokens, the second warm pass, then the same prompt with `set_decode_program(false)`): the three passes built 3 programs and replayed 39 steps, none declined or invalidated, and the tokens equal the per-node step's.

| configuration | with programs | per node |
| --- | ---: | ---: |
| one GPU, expert cache 5 GiB | 42 ms (24.1 tokens/s) | 61 ms (16.4 tokens/s) |
| two GPUs, layers balanced, cache 6 GiB | 43 ms (23.4 tokens/s) | 66 ms (15.2 tokens/s) |
| one GPU, cache 3 GiB (the prompt's experts do not all stay on the Device) | 83 ms (12.1 tokens/s) | 95 ms (10.5 tokens/s) |
| one GPU, each node synchronized (`MAGNETAR_CUDA_SYNC_NODES=1`), cache 3 GiB | 111 ms | 151 ms |

The step falls by the Runtime's own cost (19 to 23 ms of the 33 ms the host profile measured) while the experts are on the Device. Once their reads from the files dominate (3 GiB of cache, and the Strata protocol's short question: 81 ms on one GPU, 60 ms on two), the step is bound by the storage and a program saves only what the Runtime cost. Strata's 23.3 tokens/s is therefore matched on a warm step whose experts are cached, not on the protocol's decode, whose misses are a non-goal of this change.

The per-node step stays the reference: a program only ever repeats what the per-node step did, the logits, the state and the tokens must be those of the per-node step, and `MAGNETAR_DECODE_PROGRAM=0` or `set_decode_program(false)` turns programs off. A request that cannot be replayed by a step capture (its history is kept by copy, or its Provider cannot capture) is a program's candidate; a request the capture serves is not.

## Migration and rollback

The host replay landed on by default, behind its disable control; turning it off gives the per-node step. No public schema, WIT or Provider API changes.

## Open questions

1. Which parts of the decode graph depend on the prompt length? If two lengths differ only in advancing attributes, one program per model serves every request and the prepare stage can capture at load with a synthetic one-token request. If shapes differ, the program is per prompt length and only the Kernel selection and the NVRTC modules move to load. (Answered for consecutive steps of one request, see above; the host replay is built per request from its own steps. Whether one program serves several requests is not pursued: two per-node steps a request, about 40 ms more than two replayed ones, is what it would save.)
2. ~~Does the host profile put the cost in the dispatch loop, in the recurrent state staging or in the barrier's handoff?~~ The dispatch loop and the Provider's launches (task 1.1: 33.1 and 27.3 ms of a 62.1 ms step); the barrier's handoff is inside the 10.4 ms of `moe-experts` and the state's staging is part of the 5.7 ms that no leaf covers. The phases keep their order.
3. (Closed by F5 and I5: the CUDA Provider's roadmap.) Should the barrier's own launches become a replayable graph in this change, or stay with the CUDA Provider's own roadmap (fewer launches per expert, top-k on the Device)?
4. (Left to `qualify-fusion-and-optimized-attention`.) Which fused nodes does the Provider API name: a closed list in the Runtime, as today, or a Provider-advertised pattern? A closed list keeps Components and Providers decoupled and is the default here.
5. (Closed by F5: yes, and the boundary is a barrier; no segment is captured today.) Do two GPUs (layer placement) cut a program at the segment boundary between Devices, and is that boundary a barrier?

Numerical and downstream-quality thresholds, resource budgets and the SLO of the Strata protocol are fixed per qualification profile before promotion; they gate promotion, not the creation of this proposal.
