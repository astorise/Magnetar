## 1. Framing and scope

- [x] 1.1 Record the three tracks, the forms a Component could ship, the spikes, the decision gate and the boundaries with pending changes (this change's proposal and design).
- [ ] 1.2 Answer the open questions of the design with the maintainers (first goal, trust model, expected backends, CPU-lane correctness, cache policy, owner of the host-memory budget) and record the answers in the design.
- [ ] 1.3 Reconcile with the pending changes named in the design's boundaries table before any spec delta is written, starting with `operate-budgeted-weight-residency` and `execute-and-cache-moe-experts`.

## 2. Spikes (measurement branches, results recorded in the design)

- [ ] 2.1 S1: measure an AVX2 `IQ2_XS` expert kernel on the runner with its CPU quota and record the share of a step's misses the CPUs can absorb inside the Device's step, against the proposed 10 % threshold.
- [ ] 2.2 S2: verify in the driver documentation and on the node's driver whether a captured segment can wait on a host-written flag; build Device routing, a slot table and a miss queue natively, check the chosen expert ids bit-identical to the host's routing on the recorded trace, and measure the step without the host routing round trips.
- [ ] 2.3 S3: verify whether a file-backed mapping can be registered for Device reads; measure the container's file cache, `memory.events` and the step's time, and stop if the file cache collapses as it did with the 12 GiB tier.
- [ ] 2.4 Record the combined ceiling of S2 and S3 against the 47 ms estimate and the remaining gap to Strata's 40.2 ms.

## 3. Decision gate and follow-up

- [ ] 3.1 Record whether track B is justified by performance, by portability only or not now, and what the spikes changed in the provisional choice of D4.
- [ ] 3.2 If B goes on, propose a new change with its spec deltas (the kernel program Capability, the IR, the `KernelSourceFormat`, the intrinsics list); if not, record why and archive this change.
- [ ] 3.3 Propose the track A change (a policy object for the Provider's tuning and a bound on the sum of the Devices' host memory) independently of the gate.
- [ ] 3.4 Run `openspec validate --all --strict` and update the roadmap coverage index only for what the spikes established.
