## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated C01, C05, C09 outcomes through Runtime selection policy; benchmark tools, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Connect real benchmark results to the existing performance model and eligibility pipeline. Index by workload phase and hardware context, record provenance and sample uncertainty, and support pinned selections, targeted disable controls and safe generation rollback.

### Initial profile (tasks 1.1 to 1.3)

**Status: experimental.** It says what has been run, not what is supported: the promotion gate of this change's spec is not passed, and the qualification on real checkpoints is carried by astorise/Magnetar-server.

Recorded on 2026-12-28 from the code on `main`. Two paths use measurements, and only the first one serves requests.

1. **A delivered kernel, measured and then pinned.** A loaded model runs a workload on what serves and on the candidate in turn (`step_kernel_trial`), `compare_interleaved` gives the gain with its interval, and `submit_kernel_evidence` moves the operator's pin. This is where C09 acts, and where C01 has real evidence.
2. **Measured selection in the registry.** `KernelRegistry::select_with_measured_evidence` ranks the candidates that `select` accepted by the records of one context (C05: phase, batch, context length, memory pressure, architecture). It is off by default. Nothing in the Runtime calls it or gives it records, and nothing feeds `KernelPerformanceModel`.

The profile is what the first path has been run on:

| Item | Value |
| --- | --- |
| Run | 52253968554 (2026-12-28), Magnetar `a6ea145e`, CUDA Provider `e445741e`. Its trial code is the one Magnetar#760 merged. The `external-kernel` step passed; the job failed later, in two steps of another suite |
| Checkpoint | Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Device | one RTX 3060 of the CI runner, driver 595.71.05. That Provider reports no driver, so the evidence carries the figure the test gives it (1). The same scenarios run on the Reference CPU for conformance |
| Precision | bf16 weights, f32 activations, f32 KV: the defaults, no switch set |
| Kernels | the built-in ones, and one delivered bundle, `silu-mul` |
| Workload | two prompts of a few tokens, 32 new greedy tokens each, one request at a time |
| Warm-up | one step an arm, the workload three times. A measured run runs the workload twice and times the second pass |
| Evidence | 10 interleaved runs an arm, TPOT as the primary figure |
| Budgets | none declared: the policy's peak-memory and p95 budgets are optional. The free-memory rule applies |
| Not run | 4, 16 and 32 sessions; contexts of 512, 4,096 and 16,384 tokens; 128 new tokens or more; pinned perplexity |
| Off by default | promotions, which the host starts for each operator, and measured selection |
| Disables | `fusion` and `adaptive_retuning` by name, or a hold on one operator |

Outside it: a choice between two built-in kernels, several requests in a batch, long contexts, several Devices, and any other backend. They keep the registry's own choice.

How the contracts linked in the proposal hold on the first path:

| Contract | What holds | What does not |
| --- | --- | --- |
| `kernel-selection-policy` | Filter before rank: a candidate is trusted, permitted, qualified and prepared before it can be measured. Selection and promotion are distinct: evidence moves a pin, and the registry then selects as usual. The promotion bands and the rollback window are the hysteresis. | The policy's own ranking and hysteresis functions are not called. |
| `kernel-performance-model` | Evidence is bound to its hardware target and its workload. It never makes a kernel eligible. No measurement runs inside a request. An operator who needs reproducible runs disables `adaptive_retuning`. | No observation of real requests is aggregated, so drift is not detected. |
| `kernel-registry` | A change of pin is atomic, gives a new revision and leaves existing plans as they are. A revoked kernel is not selected. | C09 asks for generations to be pinned. Each delivered bundle has its own `KernelId`, so a pin names a bundle. |
| `generation` | A request keeps its kernels to its end, unless one is revoked. | |

Two things to settle before task 2.1:

- Both paths decide when a faster kernel replaces another, with different gates. The first compares interleaved runs and refuses a guarded regression beyond 2 % (A6). The second compares two mean latencies and refuses a regression beyond 5 % (A3). Called together they could disagree.
- The task asks for evidence to go through `KernelPerformanceModel` and `KernelSelectionPolicy`. The first path uses neither, so it does not meet the task as worded. Either the second path gets a caller and feeds both, or the owner changes what the task asks.

Gates and budgets (task 1.2):

- Hardware and checkpoints: A1 and A2. The CI runner is the only qualification hardware; every other backend is `skipped`.
- Thresholds: A3 and A6. The promotion decision enforces part of them: a gain of at least 10 % to promote by itself, between 5 % and 10 % to offer the choice to an operator; at most 2 % of regression on a guarded metric; at least 5 runs an arm; a memory rule.
- Not enforced by that decision: A3's quality gate. A trial checks that the greedy tokens of its own workload are the incumbent's, here two prompts of 32 tokens, not 128 new tokens on every prompt of the qualification set. Nothing measures pinned perplexity.
- Memory: what the candidate adds is compared with 90 % of the free Device memory at load. That is the tech lead's reading of A3, not ratified by the owner.
- SLO budgets: none is set. A deployment can declare a peak-memory and a p95 latency budget.
- Exit gates: `A06` is archived. `A01` is open. The part of `C02` that this needs, plans checked again at each reuse, is done; that change leaves only task 3.1, on `C03`, open.

### Identity, eligibility and recovery

Inputs retain validated artifact/model/Component identities, dtype/layout, phase, shape and version provenance where relevant. Runtime checks trust, ResourceAffinity, capability support and MemoryManager admission before policy ranks candidates. Plans and state reference immutable generations and opaque leases. Cancellation stops future submissions; in-flight work retains its leases until completion. On Device loss or incompatible state, invalidate affected work and replan or fail explicitly; never silently rebind resources or restore an untrusted generation.

### Compatibility and WIT evolution

Preserve existing F32 and single-Device baseline fixtures and public request semantics. Reuse current WIT and Rust contracts first. Before implementation requires new graph operators, state envelopes or result types, record their exact versioned portable schema, negotiation, unsupported behavior and migration tests; native API types are prohibited. A new precision or model profile is opt-in until its validation evidence supports promotion. Vendor implementations stay in their repositories, followed by an explicit parent submodule pin update.

### Authority and isolation

Tools and service/transport adapters use caller-authorized inputs and bounded operations. Inference and Components gain no ambient filesystem, network, process, source-control or secret authority. Local source streaming checks artifact ranges and identity. External campaigns/artifacts are untrusted until verified. Snapshot or distributed data remains tenant-scoped and requires authorization in addition to checksums; signing keys and credentials never enter reports.

### Qualification and rollout

Use the shared real-checkpoint harness and baseline corpus rather than inventing isolated pass criteria. A profile records checkpoint revision/digests, code and Provider SHAs, hardware/driver, flags, dtype, shape, budgets and warmup. Exercise 1/4/16/32 sessions, 512/4096/16384-token contexts and 128-512 generated tokens only inside model/backend/capacity limits; report every skipped combination. Repeat at least five warm runs when affordable and document exceptions, uncertainty and cold costs. Check logits and downstream quality with declared thresholds; token identity alone is insufficient. Measure TTFT, TPOT/ITL p50/p95/p99, aggregate/per-request throughput, launch/phase/copy/I/O costs, RSS/VRAM, fragmentation, useful cache savings and energy only when valid telemetry exists.

Promotion requires appropriate real hardware and a real checkpoint, error/cancellation/memory-pressure/isolation tests, before/after evidence, a disable control and a qualified fallback or structured Unsupported result. Experimental features remain disabled by default until qualified. Run existing Rust, WIT, OpenSpec, license/SBOM/signature and artifact-reproducibility gates for affected code. Compare tail latency and total memory as well as throughput, under the same budget. Publish limitations and do not infer a blanket speedup from heterogeneous runs.

## Risks / Trade-offs

- Performance scores never override trust, ResourceAffinity or MemoryManager feasibility.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
