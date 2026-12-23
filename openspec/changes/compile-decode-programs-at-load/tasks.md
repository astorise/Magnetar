> **Scope settled on 2026-12-23** (decision I5 of `docs/owner-decisions.md`, "Outcome" in `design.md`). The host replay of task 1.6 is the change's delivery. A task marked **Not built** is closed without its work: the box says that nothing is left to do here, not that the thing exists.

## 1. Measurement and scope

- [x] 1.1 Profile the host side of a warm `qwen4_exp` decode step (the Runtime's dispatch loop, the recurrent state staging, the `moe-experts` handoff) and attribute the 24 ms of gaps between nodes to a cause. Record the profile with the run it comes from. The order of sections 2 to 4 follows this result.
  - Result (run 47277808375, the last warm pass, 7 decode steps, 62.1 ms a step, 823 nodes): the Runtime's own work is 33.1 ms (53 %: dispatching 12.4, resolving inputs 4.8, resolving Kernels 3.5, KV appends 1.9, 5.7 in no leaf), the Provider's launches 27.3 ms (44 %: `moe-experts` 10.4, the 244 `other` nodes 7.8, `matmul` 3.5), the logits' download 1.7. Both are per node and both go with a replay; the order of sections 2 to 4 stands. The 5.7 ms in no leaf stays unattributed (the ledger has no leaf for the state's binding and staging); a replay removes it, and the replayed step's remainder is read then.
- [x] 1.2 Record the baseline the change is measured against: warm median step, the Device-event timeline, the Strata protocol's decode and first-token figures, on the real export, five runs after a warm-up, with the runner and driver.
  - Recorded, with fewer repeats than asked. The baseline is the per-node step of the same run and model, with programs turned off: 59 to 65 ms on nine configurations of runs 49020636710, 50594151213 and 50599087047 (`design.md`, "Outcome"), after 61 to 67 ms in runs 47291658105 and 47308711074. Each run gives one median over a pass of 7 decode steps, not five passes after a warm-up. Device timeline: run 47075686626. Protocol, two GPUs: 47.5 ms a step, first token 1.00 s (run 49020636710). Runner: two RTX 3060 (12 GB), CUDA driver API 13.05.
- [x] 1.3 Compare the decode graphs a Component builds for two prompt lengths and list which nodes, attributes and edges differ (open question 1), and which of them are `STEP_ADVANCING_ATTRIBUTES`. Measured on consecutive decode steps of one request, which is what a program repeats: see "What changes from one decode step to the next" in `design.md`.
- [x] 1.4 Confirm upstream dependencies, hardware access, checkpoint authorization, the logits tolerance and the memory budget of the Device (graph memory beside the expert arena).
  - Settled by the decisions A1 to A3 (one 12 GB-class CUDA GPU on the project's runner, the `qwen4_exp` export already used by `support-qwen38-flash-next`, identical greedy tokens). The logits tolerance is the per-node step's, 1e-3 on the tiny checkpoints. A program holds no Device memory of its own: it admits the outputs the per-node step admits, so there is no graph memory to budget beside the arena.
- [x] 1.5 Prefer the current WIT and Provider API. Design the additive Provider API members (barrier declaration, segmented capture) with their defaults before implementing them.
  - No member was added: a program uses the calls of the per-node step (`submit_kernel`, `complete_kernel`, `copy_tensor_admitted`), so every Provider that keeps its values resident is served. The barrier and segment members were not designed (I5).
- [x] 1.6 Land the Runtime's host replay of the decode step (the first increment, before section 2): record two consecutive per-node steps, diff them under a closed set of patches, and replay the second one's Kernel submissions without the per-node dispatch work. No Provider API member is added; the equality test on the tiny `qwen4_exp` checkpoints holds the program to the per-node step.

## 2. Segmented capture with barriers

- [x] 2.1 Add the defaulted Provider API member that declares an Operator a barrier, and the step-capture request/response extension that records a step as ordered segments and barriers. A Provider that declares no barrier captures one segment, as today.
  - **Not built** (I5): no captured segment, so no barrier to declare.
- [x] 2.2 CUDA Provider: end the stream capture before a barrier invocation, run it live, begin a new capture after it, and replay the items in order. Declare `moe-experts` a barrier.
  - **Not built** (I5): the barrier's mechanism belongs to the CUDA Provider's roadmap (F5).
- [x] 2.3 Positive conformance: on a graph with a barrier in the middle, the replayed step produces the per-node step's outputs, KV rows and lifecycle effects.
  - **Not built** (I5): no segment to test.
- [x] 2.4 Failure and isolation: when an expert arena eviction, a resource storage change or an offset out of bounds invalidates a segment, replay fails with `Invalidated`, runs nothing, and the per-node step runs; no stale address is read.
  - **Not built** (I5): no segment holds an address. The host replay's own invalidation is tested (6.3).
- [x] 2.5 (Later increment) Make the barrier's own launches a replayable graph that reads the experts' slots from a Device buffer, if the profile of 1.1 shows the handoff is what is left.
  - **Not built** (I5): its spike was built and measured as S2 of the archived `explore-component-kernel-ir-and-device-routing`: 76.5 to 62.5 ms on one GPU, 47.5 to 50.5 ms on two. It is the Provider's opt-in routed decode mode (`MAGNETAR_CUDA_ROUTED_DECODE`), not a part of a decode program.

## 3. Recurrent state under replay

- [x] 3.1 Give each recurrent state edge a pair of buffers whose roles the Runtime swaps on commit, so a replayed step needs no per-step resource. This is task 1.8 of `support-qwen38-flash-next`; check it off when this section lands.
  - **Not built** (I5): a replayed step stages its state by a copy, as the per-node step does. Paired buffers only serve a captured graph.
- [x] 3.2 Choose between two executables per state-touching segment and one executable with a Device-side selector by measured capture memory and replay time.
  - **Not built** (I5): no executable to choose.
- [x] 3.3 Positive conformance: replayed steps equal the unreplayed steps, token by token, over an accepted run, with the committed state matching after every accept.
  - Done for the host replay: `a_decode_program_replays_the_tiny_qwen4_exp_steps_like_the_per_node_path` holds every step's logits to the reference with programs on and off, on three checkpoints with recurrent state. A wrong state after an accept would move the next step's logits.
- [x] 3.4 Failure and isolation: a discarded attempt, a rejected token and a cancellation leave the committed state untouched and the next step correct; a second request on the same store set does not read the first one's state.
  - Done for the host replay, except the discarded attempt on a recurrent model. A failed step retried, a request released between replayed steps and a second request on the same engine give the per-node step's logits bit for bit (`decode_program/tests.rs`), on a model with KV history only. The state is staged last, by the function of the per-node path. A program and a rejected draft do not meet: a verification pass runs per node (`session_steps/verify.rs`).
- [x] 3.5 Lift the `!graphs.recurrent` refusal in `kv_state.rs` only for Providers that report support for recurrent replay; keep the trace reason for the others.
  - **Not built** (I5): the refusal stays, with its trace reason. A step capture still does not serve a recurrent graph; a program does.

## 4. Load-time preparation and binding

- [x] 4.1 Derive the decode program from the validated graph at load: the fusion passes the Provider advertises, the Kernel selection, the segment boundaries. Key it like a prepared plan and revalidate it on every reuse (instance mutation version, Provider, Kernel Registry revision).
  - **Not built** (I5): the program is built from two observed steps of each request, not at load. The revalidation the task asks for is done: the instance's mutation version and the Kernel Registry's revision are checked before each replay (2026-12-23), beside the state, the history and the Kernels.
- [x] 4.2 Ask the Provider to specialize and warm, before the first request, what needs no request (NVRTC modules, capture buffers, the expert arena's plan), overlapped with the weight ingestion; report the time it adds to the load.
  - **Not built** (I5): nothing is prepared at load.
- [x] 4.3 Bind a request's KV rows, state buffers and inputs to the program; record the first decode step of a store set and replay it for the next requests of that set.
  - **Not built** (I5): a program serves its own request. Sharing it would save two per-node steps a request, about 40 ms.
- [x] 4.4 Add the disable control (`MAGNETAR_DECODE_PROGRAM=0` and `ProductionLoadedModel::set_decode_program`) and the structured trace reason for every fallback to the per-node step. Landed with 1.6: the reason of a declined request is traced with `MAGNETAR_STEP_CAPTURE_TRACE=1` and kept in `ProductionLoadedModel::decode_program_stats()`.
- [x] 4.5 Admit the program's graph memory through the Memory Manager; refuse the program, not the request, when the Device has no room.
  - No graph memory exists to admit. An admission refused during a replay is the step's error, since the per-node step makes the same admissions (`design.md`, "Invalidation and fallback").

## 5. Fusion passes for the nodes of this model

- [x] 5.1 Extend `graph_fusion.rs` with the passes the profile of 1.1 and the timeline justify (the mixer's small operators, `gated-residual` with `inject` and `final`, the router's `matmul` with the `moe-experts` input), each advertised by the Provider and each bit-identical or inside the declared tolerance.
  - **Not built** (I5): left to `qualify-fusion-and-optimized-attention`, which owns the qualification of a pass.
- [x] 5.2 For each pass, measure the warm step with and without it inside a program. Keep a pass only if the step falls; record a dropped pass with its numbers, as `rmsnorm-matmul` was.
  - **Not built** (I5): same.
- [x] 5.3 Add the failure case: a pass that would remove a KV write, a state write or change aliasing is rejected and publishes no partial graph.
  - **Not built** (I5): same.

## 6. Qualification, rollout and documentation

- [x] 6.1 Run affected cargo fmt/check/clippy/tests and conformance in both workspaces and the CUDA Provider repository; keep the baseline F32 tests passing.
  - Run on 2026-12-23 for the invalidation change (formatting, clippy with warnings denied, the workspace tests with and without the Wasmtime engine, the `production-loading` tests). The CUDA Provider repository does not change.
- [x] 6.2 Validate any changed Provider API against the Providers that do not implement the new members, the OpenSpec deltas and the native/wasm boundary. No WIT change is expected.
  - No WIT and no Provider API member changed; the delta validates with `openspec validate --all --strict`.
- [x] 6.3 Exercise cancellation, failure, memory pressure, invalid artifact or state reuse and session isolation; prove a program's retirement waits for its in-flight replays.
  - `decode_program/tests.rs`, bit for bit against the per-node steps: a Kernel that fails at the 1st, 5th and 12th submission of a replayed step, then the retry; a request released between replayed steps, then another request; the instance mutated between two steps, before and after the program is built; programs turned off and on in the middle of a request; a Provider whose capture serves the step, or fails. Memory pressure on the runner: with a 3 GiB arena, whose experts are evicted between steps, 111 ms against 147 per node with the same tokens (run 47308711074). A program is not released under a replay: the step owns it and holds the Runtime exclusively while it runs. Not injected: a refusal of the Memory Manager itself during a replay.
- [x] 6.4 Run before/after campaigns on the real export and real hardware: the warm median step, the Device timeline, the Strata protocol, tail latency and total memory, with tokens identical to the per-node step. Do not mark skipped hardware passed.
  - The warm step of nine configurations on the real export, tokens identical, in `design.md` ("Outcome"); the Strata protocol in rounds 19 and later of `support-qwen38-flash-next`. Tail latency and total memory were not measured apart; a program adds no Device memory.
- [x] 6.5 Verify the targeted disable control, the per-node fallback, pinned mode and rollback; record the limits and the measurements in `support-qwen38-flash-next`'s decision log.
  - The disable control, the refusal and the return to the per-node step are tested (6.3) and measured (the "per node" column). The limits and measurements are in rounds 18 and 19 of that decision log. Pinned mode does not apply: a program selects no Kernel.
- [x] 6.6 Update the support matrix with the measured maturity only after the gates pass; archive only completed scope.
  - No row of a support matrix names this profile, and none is added: the capability keeps its promotion gate. The scope left is the delivered one, ready to archive.
