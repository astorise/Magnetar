## 1. Measurement and scope

- [x] 1.1 Profile the host side of a warm `qwen4_exp` decode step (the Runtime's dispatch loop, the recurrent state staging, the `moe-experts` handoff) and attribute the 24 ms of gaps between nodes to a cause. Record the profile with the run it comes from. The order of sections 2 to 4 follows this result.
  - Result (run 47277808375, the last warm pass, 7 decode steps, 62.1 ms a step, 823 nodes): the Runtime's own work is 33.1 ms (53 %: dispatching 12.4, resolving inputs 4.8, resolving Kernels 3.5, KV appends 1.9, 5.7 in no leaf), the Provider's launches 27.3 ms (44 %: `moe-experts` 10.4, the 244 `other` nodes 7.8, `matmul` 3.5), the logits' download 1.7. Both are per node and both go with a replay; the order of sections 2 to 4 stands. The 5.7 ms in no leaf stays unattributed (the ledger has no leaf for the state's binding and staging); a replay removes it, and the replayed step's remainder is read then.
- [ ] 1.2 Record the baseline the change is measured against: warm median step, the Device-event timeline, the Strata protocol's decode and first-token figures, on the real export, five runs after a warm-up, with the runner and driver.
- [x] 1.3 Compare the decode graphs a Component builds for two prompt lengths and list which nodes, attributes and edges differ (open question 1), and which of them are `STEP_ADVANCING_ATTRIBUTES`. Measured on consecutive decode steps of one request, which is what a program repeats: see "What changes from one decode step to the next" in `design.md`.
- [ ] 1.4 Confirm upstream dependencies, hardware access, checkpoint authorization, the logits tolerance and the memory budget of the Device (graph memory beside the expert arena).
- [ ] 1.5 Prefer the current WIT and Provider API. Design the additive Provider API members (barrier declaration, segmented capture) with their defaults before implementing them.
- [x] 1.6 Land the Runtime's host replay of the decode step (the first increment, before section 2): record two consecutive per-node steps, diff them under a closed set of patches, and replay the second one's Kernel submissions without the per-node dispatch work. No Provider API member is added; the equality test on the tiny `qwen4_exp` checkpoints holds the program to the per-node step.

## 2. Segmented capture with barriers

- [ ] 2.1 Add the defaulted Provider API member that declares an Operator a barrier, and the step-capture request/response extension that records a step as ordered segments and barriers. A Provider that declares no barrier captures one segment, as today.
- [ ] 2.2 CUDA Provider: end the stream capture before a barrier invocation, run it live, begin a new capture after it, and replay the items in order. Declare `moe-experts` a barrier.
- [ ] 2.3 Positive conformance: on a graph with a barrier in the middle, the replayed step produces the per-node step's outputs, KV rows and lifecycle effects.
- [ ] 2.4 Failure and isolation: when an expert arena eviction, a resource storage change or an offset out of bounds invalidates a segment, replay fails with `Invalidated`, runs nothing, and the per-node step runs; no stale address is read.
- [ ] 2.5 (Later increment) Make the barrier's own launches a replayable graph that reads the experts' slots from a Device buffer, if the profile of 1.1 shows the handoff is what is left.

## 3. Recurrent state under replay

- [ ] 3.1 Give each recurrent state edge a pair of buffers whose roles the Runtime swaps on commit, so a replayed step needs no per-step resource. This is task 1.8 of `support-qwen38-flash-next`; check it off when this section lands.
- [ ] 3.2 Choose between two executables per state-touching segment and one executable with a Device-side selector by measured capture memory and replay time.
- [ ] 3.3 Positive conformance: replayed steps equal the unreplayed steps, token by token, over an accepted run, with the committed state matching after every accept.
- [ ] 3.4 Failure and isolation: a discarded attempt, a rejected token and a cancellation leave the committed state untouched and the next step correct; a second request on the same store set does not read the first one's state.
- [ ] 3.5 Lift the `!graphs.recurrent` refusal in `kv_state.rs` only for Providers that report support for recurrent replay; keep the trace reason for the others.

## 4. Load-time preparation and binding

- [ ] 4.1 Derive the decode program from the validated graph at load: the fusion passes the Provider advertises, the Kernel selection, the segment boundaries. Key it like a prepared plan and revalidate it on every reuse (instance mutation version, Provider, Kernel Registry revision).
- [ ] 4.2 Ask the Provider to specialize and warm, before the first request, what needs no request (NVRTC modules, capture buffers, the expert arena's plan), overlapped with the weight ingestion; report the time it adds to the load.
- [ ] 4.3 Bind a request's KV rows, state buffers and inputs to the program; record the first decode step of a store set and replay it for the next requests of that set.
- [x] 4.4 Add the disable control (`MAGNETAR_DECODE_PROGRAM=0` and `ProductionLoadedModel::set_decode_program`) and the structured trace reason for every fallback to the per-node step. Landed with 1.6: the reason of a declined request is traced with `MAGNETAR_STEP_CAPTURE_TRACE=1` and kept in `ProductionLoadedModel::decode_program_stats()`.
- [ ] 4.5 Admit the program's graph memory through the Memory Manager; refuse the program, not the request, when the Device has no room.

## 5. Fusion passes for the nodes of this model

- [ ] 5.1 Extend `graph_fusion.rs` with the passes the profile of 1.1 and the timeline justify (the mixer's small operators, `gated-residual` with `inject` and `final`, the router's `matmul` with the `moe-experts` input), each advertised by the Provider and each bit-identical or inside the declared tolerance.
- [ ] 5.2 For each pass, measure the warm step with and without it inside a program. Keep a pass only if the step falls; record a dropped pass with its numbers, as `rmsnorm-matmul` was.
- [ ] 5.3 Add the failure case: a pass that would remove a KV write, a state write or change aliasing is rejected and publishes no partial graph.

## 6. Qualification, rollout and documentation

- [ ] 6.1 Run affected cargo fmt/check/clippy/tests and conformance in both workspaces and the CUDA Provider repository; keep the baseline F32 tests passing.
- [ ] 6.2 Validate any changed Provider API against the Providers that do not implement the new members, the OpenSpec deltas and the native/wasm boundary. No WIT change is expected.
- [ ] 6.3 Exercise cancellation, failure, memory pressure, invalid artifact or state reuse and session isolation; prove a program's retirement waits for its in-flight replays.
- [ ] 6.4 Run before/after campaigns on the real export and real hardware: the warm median step, the Device timeline, the Strata protocol, tail latency and total memory, with tokens identical to the per-node step. Do not mark skipped hardware passed.
- [ ] 6.5 Verify the targeted disable control, the per-node fallback, pinned mode and rollback; record the limits and the measurements in `support-qwen38-flash-next`'s decision log.
- [ ] 6.6 Update the support matrix with the measured maturity only after the gates pass; archive only completed scope.
