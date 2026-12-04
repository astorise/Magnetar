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

### What the Runtime already does, and why it stops short for this model

- **Graphs and plans are cached.** `CachedGraphs` keeps the graphs a Component built for a prompt length, with their execution order, and the Prepared Execution Plans last prepared for them (`prepared_plans`, keyed by instance, mutation version, Provider and Kernel Registry revision). A step does not call the Component and does not select a Kernel again. The Component is not on the step's path.
- **A step can be captured and replayed** (`capture_step`, `replay_decode_step`, `Provider::begin_step_capture`, `end_step_capture`, `replay_step`). The CUDA Provider captures the stream into a CUDA graph; the integer attributes in `STEP_ADVANCING_ATTRIBUTES` (`position_offset`, `key_count`, `row_offset`) are read from a device-resident replay offset, so a replay at the next position changes no kernel argument. A decode step is recorded once per store set and reused across requests (`execute_pooled_decode_step`).
- **That path is closed to this model twice.** `kv_state.rs` refuses it when the graph has recurrent state (`!graphs.recurrent`, with the trace "decode step with Runtime-owned state"), because a replay would bypass the executor that binds and stages the state. And `moe-experts` downloads the router logits and routes on the host inside its invocation (`run_moe_experts_tables`), which the CUDA Provider forbids in a capture (`forbid_in_capture`).
- **The fusion passes target a dense layer.** `graph_fusion.rs` folds `matmul-bias`, `matmul-residual`, `silu-mul` and `gated-matmul`. A `qwen4_exp` step is dominated by `moe-experts`, `gated-delta-mixer`, `gated-residual` and the small nodes around them.

## Goals / Non-Goals

Goals: make the decode step of a Model Instance whose Component describes recurrent state and expert routing replayable, prepare as much of it as possible while the weights load, and keep every result equal to the per-node step. Reuse the capture and replay contracts, the plan caches and the fusion pass mechanism. Evidence decides what stays: a pass or a program that does not shorten the measured step is dropped.

Non-goals: see `proposal.md`. In particular there is no compilation of the Component's WebAssembly, no WIT change, no routing on the Device and no work on expert cache misses.

## Decisions

### What is compiled, and by whom

A Component describes a graph through `graph-builder`: operators, attributes, edges, weight and KV references. It supplies no executable and, by C04, never selects or receives a native implementation. Wasmtime compiles the Component itself, and it runs once for each graph it builds.

What this change compiles is the graph the Runtime validated: a **decode program**. The Runtime owns it, keys it like a prepared plan (graph fingerprint, instance, mutation version, Provider, Kernel Registry revision) and hands the Provider the parts the Provider executes. A Component cannot request, inspect or influence a program beyond the graph it already builds.

### Three stages

1. **Prepare, at load.** While the weights are ingested (about 310 s for this export, mostly digest verification, so this adds nothing to the load time), the Runtime:
   - runs the fusion passes the Provider advertises;
   - selects the Kernels once;
   - asks the Provider to specialize and warm what it can without a request: NVRTC modules for the shapes and formats of this model, the capture's buffers (`prepare_capture` already reserves what the next capture needs), the expert arena's plan.
2. **Bind, once per request or store set.** The request's KV rows, recurrent state buffers and inputs are bound to the program. The first decode step of a store set is the recording; later requests of the set replay it, as pooled decode captures do.
3. **Replay, every step.** The Runtime advances the position offset and replays the program.

Prepare stops short of capturing a step at load: the graph a prompt length produces, and the KV and state resources a request owns, exist only with a request. What the prepare stage can move before the first request, and what only the first step can do, is an open question that task 1.3 answers by reading which attributes the decode graph of two prompt lengths differ in.

### Program structure: segments and barriers

A decode program is an ordered list of items:

- a **segment**: consecutive invocations the Provider captured into one executable (one CUDA graph on CUDA);
- a **barrier**: an invocation the Provider declared as needing the host in the middle of its execution, run live through its normal path with the attributes the replay advanced.

The Provider declares barriers, per Operator, through an additive member of the Provider API; the Runtime does not infer them, and a Provider that declares none gets one segment, today's behavior. The CUDA Provider declares `moe-experts`. On `qwen4_exp` a step is then 49 segments and 48 barriers: the router's matmul is the last node of a segment, the barrier downloads its logits and routes, and the next segment starts at the expert output's first consumer.

While recording, the Provider ends the capture before a barrier, lets the barrier run live and begins a new capture after it. The barrier's own launches (a decode step's grouped expert kernels) stay live; making them a replayable graph that reads expert slots from a Device buffer is a later increment (task 2.5) that only needs the arena's slot addresses to stay valid, and an eviction between steps is exactly what invalidation covers.

### Recurrent state under replay

Today a step reads the pending state of the current attempt, else the committed one, else zeros, and copies its output under an attempt-unique resource (`RECURRENT_STATE_GENERATION`); accepting the token commits the pending values with the KV layers, and discarding the attempt releases them.

A replay cannot allocate a resource per step, so each state edge gets a **pair of buffers**: a step reads the one the protocol says is current and writes the other, and the Runtime swaps their roles when the token is accepted. A discarded attempt leaves the committed buffer untouched because the step never wrote to it. The program holds two executables per segment that touches state (reading A and writing B, and the reverse), or one executable whose state addresses come from a Device-side selector; which one is cheaper in capture memory is measured in task 3.2. This is task 1.8 of `support-qwen38-flash-next`, and that task is checked off when tasks 3.x land.

### Invalidation and fallback

A program is invalidated, and the step runs per node, when any resource a segment touched changes storage, the instance's mutation version, the Provider, the Kernel Registry revision or a store set's binding changes, or when the replay offset leaves a bound the capture recorded (`StepReplayError::Invalidated`). A failed replay runs the step again per node: a step is idempotent, its KV rows land beyond the committed rows and every output is replaced, and the pending state it did not commit is released. `MAGNETAR_STEP_CAPTURE_TRACE=1` names the reason.

A disable control turns the program off for a Model Instance (`MAGNETAR_DECODE_PROGRAM=0`, and `ProductionLoadedModel::set_decode_program(false)` beside the existing `set_graph_fusion`). With it off, the step is the per-node step this change is measured against.

### Fusion passes for this model

New passes use the existing mechanism (a node whose single output feeds one consumer is folded into it, the fused node keeps the consumer's output edge, a pass runs only when the Provider advertises the fused Operator). Candidates are the chains around the dominant nodes: the mixer's small operators (`rope`, `concat`, `split`, `row-scale`, `activation`, `mul`, `residual-add`), `gated-residual` with its `inject` and `final` variants, and the router's `matmul` with the `moe-experts` input. A pass needs evidence of its own, because the dense precedent says a fusion that is bit-identical and removes launches can still lose: `rmsnorm-matmul` removed 49 launches a decode step and moved campaign TPOT from 4.7 to 4.8 ms. Inside a program most launches are already folded into a segment, so a pass is kept only when it also shortens the segment's Device time.

### Qualification

The qualification checkpoint is the real `qwen4_exp` export. A change is accepted when, on the same prompts and the same runner:

- replayed and per-node steps give the same tokens, with logits equal within the tolerance the per-node step has across thread counts and runs (the replay executes the same Kernels in the same order, so bit equality is the expectation and a difference is investigated, not accepted);
- the warm median step falls, over at least five runs after a warm-up, with the Device-event timeline showing the gaps removed and not moved;
- the Strata protocol's decode and first-token figures do not get worse;
- cancellation, a discarded attempt, an arena eviction between two steps and a second request on the same store set behave as on the per-node path.

## Risks / Trade-offs

- **The 28 µs a node is inferred, not attributed.** It is the Device's idle time between nodes. The host is the likely cause, but the Runtime's dispatch loop, the recurrent state staging and the barrier's own handoff are three different fixes. Task 1.1 profiles the host before any interface changes, and the order of the phases follows its result.
- **The gain is bounded by the barriers.** Each of the 48 routing round trips still drains the stream and refills it. A program removes the node-by-node walk between them, not the round trips themselves; a step cannot go below what 48 round trips and the experts' own time cost.
- **Capture memory and instantiation.** 49 segments and two executables for state-touching ones hold more graph memory than one captured step. The Device has about 2.4 GiB free after the arena in the warm pass; the budget is checked through the Memory Manager before a program is admitted.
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

Measured on the real `IQ2_XS` export on the CUDA Provider of the GPU runner (run 47291658105, `qwen4exp-cuda.yml` on this change's branch; the prompt "The capital of France is", 16 tokens, the second warm pass, then the same prompt with `set_decode_program(false)`): the three passes built 3 programs and replayed 39 steps, none declined or invalidated, and the tokens equal the per-node step's.

| configuration | with programs | per node |
| --- | ---: | ---: |
| one GPU, expert cache 5 GiB | 42 ms (24.1 tokens/s) | 61 ms (16.4 tokens/s) |
| two GPUs, layers balanced, cache 6 GiB | 43 ms (23.4 tokens/s) | 66 ms (15.2 tokens/s) |
| one GPU, cache 3 GiB (the prompt's experts do not all stay on the Device) | 83 ms (12.1 tokens/s) | 95 ms (10.5 tokens/s) |
| one GPU, each node synchronized (`MAGNETAR_CUDA_SYNC_NODES=1`), cache 3 GiB | 111 ms | 151 ms |

The step falls by the Runtime's own cost (19 to 23 ms of the 33 ms the host profile measured) while the experts are on the Device. Once their reads from the files dominate (3 GiB of cache, and the Strata protocol's short question: 81 ms on one GPU, 60 ms on two), the step is bound by the storage and a program saves only what the Runtime cost. Strata's 23.3 tokens/s is therefore matched on a warm step whose experts are cached, not on the protocol's decode, whose misses are a non-goal of this change.

The per-node step stays the reference: a program only ever repeats what the per-node step did, the logits and tokens must be those of the per-node step, and `MAGNETAR_DECODE_PROGRAM=0` or `set_decode_program(false)` turns programs off. A request that cannot be replayed by a step capture (its history is kept by copy, or its Provider cannot capture) is a program's candidate; a request the capture serves is not.

## Migration and rollback

Land the host profile and the equality tests on the per-node path first. Add the Provider API members with defaults, so every Provider keeps today's behavior. Land segmented capture with barriers on the CUDA Provider behind the disable control, off by default until qualified, then recurrent state, then load-time preparation. Each step can be reverted by the disable control without touching the others, and the per-node step stays the reference path. No public schema changes.

## Open questions

1. Which parts of the decode graph depend on the prompt length? If two lengths differ only in advancing attributes, one program per model serves every request and the prepare stage can capture at load with a synthetic one-token request. If shapes differ, the program is per prompt length and only the Kernel selection and the NVRTC modules move to load. (Answered for consecutive steps of one request, see above; the host replay is built per request from its own steps. Whether one program serves several requests is still open.)
2. Does the host profile put the cost in the dispatch loop, in the recurrent state staging or in the barrier's handoff? The answer reorders the phases.
3. Should the barrier's own launches become a replayable graph in this change, or stay with the CUDA Provider's own roadmap (fewer launches per expert, top-k on the Device)?
4. Which fused nodes does the Provider API name: a closed list in the Runtime, as today, or a Provider-advertised pattern? A closed list keeps Components and Providers decoupled and is the default here.
5. Do two GPUs (layer placement) cut a program at the segment boundary between Devices, and is that boundary a barrier?

Numerical and downstream-quality thresholds, resource budgets and the SLO of the Strata protocol are fixed per qualification profile before promotion; they gate promotion, not the creation of this proposal.
