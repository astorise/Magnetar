## 1. Framing and scope

- [x] 1.1 Record the three tracks, the forms a Component could ship, the spikes, the decision gate and the boundaries with pending changes (this change's proposal and design).
- [ ] 1.2 Answer the open questions of the design with the maintainers (first goal, trust model, expected backends, CPU-lane correctness, cache policy) and record the answers in the design. The owner of the host-memory budget is answered (D9); the CPU lane's accumulation default and the quota of an expert tier (questions 4 and 7) are still open.
- [ ] 1.3 Reconcile with the pending changes named in the design's boundaries table before any spec delta is written, starting with `operate-budgeted-weight-residency` and `execute-and-cache-moe-experts`.
- [x] 1.4 Record the decisions on the host-memory budget, the optimizer in low-load phases, S2's place against task 2.5 and the CPU lane's place (design D9 to D12).

## 2. Spikes (measurement branches, results recorded in the design)

- [x] 2.1 S1: measure an AVX2 `IQ2_XS` expert kernel on the runner with its CPU quota and record the share of a step's misses the CPUs can absorb inside the Device's step, against the proposed 10 % threshold. Measured on the experts' actual formats (`IQ2_S`, `IQ2_XXS`, `IQ1_M` and `Q2_0`); 47 to 139 % as a kernel-only ceiling, see S1 in the design and round 33 of `support-qwen38-flash-next`. A GPU-free step model over the recorded misses (`tools/cpu_lane_step_model.py`) puts a lane built on our kernels at no gain over today's path at today's miss count, so the lane is judged after S2 measures the hiding window and the misses are cut.
- [ ] 2.2 S2 (folded into task 2.5 of `compile-decode-programs-at-load`, placed after its tasks 2.1 to 2.4; one Device buffer for the slot table and the miss queue, D11): verify in the driver documentation and on the node's driver whether a captured segment can wait on a host-written flag; build Device routing, a slot table and a miss queue natively, check the chosen expert ids bit-identical to the host's routing on the recorded trace, and measure the step without the host routing round trips. The first clause is verified (S2 in the design: a captured segment waits on a host-written flag, 8 to 15 us after the flag); the build and the step measurement are open.
- [x] 2.3 S3: verify whether a file-backed mapping can be registered for Device reads; measure the container's file cache, `memory.events` and the step's time, and stop if the file cache collapses as it did with the 12 GiB tier. Registers with `READ_ONLY`; 3 GiB registered added no anonymous memory and no event, and a 480 KiB piece moves in 46 us instead of 93 us on GPU 0; 1 to 3 ms a step by the recorded routing, 3.8 ms at most (S3 in the design). The step's time itself and the pressure behaviour were not measured.
- [ ] 2.4 Record the combined ceiling of S2 and S3 against the 47 ms estimate and the remaining gap to Strata's 40.2 ms.

## 3. Decision gate and follow-up

- [ ] 3.1 Record whether track B is justified by performance, by portability only or not now, and what the spikes changed in the provisional choice of D4.
- [ ] 3.2 If B goes on, propose a new change with its spec deltas (the kernel program Capability, the IR, the `KernelSourceFormat`, the intrinsics list); if not, record why and archive this change.
- [ ] 3.3 Propose the track A change (a policy object for the Provider's tuning, the host-memory quota the Runtime hands each Provider and a bound on the sum of the Devices' host memory, D9) independently of the gate.
- [ ] 3.5 After 3.3, decide whether an optional optimizer of the declared policy values belongs in `run-bounded-external-autotuning` or in a change of its own, and whether it needs a language model at all (D10).
- [ ] 3.4 Run `openspec validate --all --strict` and update the roadmap coverage index only for what the spikes established.
