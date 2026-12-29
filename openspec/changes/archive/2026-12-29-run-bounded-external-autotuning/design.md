## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated C06, C08 outcomes through External Optimization Plane; Runtime admission and promotion, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Reuse qualification, artifact signing and ingestion rather than adding a privileged runtime compiler. Run budgeted campaigns outside decode, canary eligible candidates, then publish immutable generations with hysteresis and rollback.

### Initial profile (tasks 1.1 to 1.3)

**Status: experimental.** It says what has been run, not what is supported: the promotion gate of this change's spec is not passed, and the qualification on real checkpoints is carried by astorise/Magnetar-server.

Recorded on 2026-12-28 from the code on `main`.

- **C06.** A host starts a campaign over bundles it already delivered (`start_tuning_campaign`), then asks a `KernelTuner` for one step at a time (`step_kernel_tuning`). A step runs the workload on one arm. The campaign only submits evidence: the operator's promotion decides and moves the pin.
- **C08.** The Runtime verifies a signed campaign result (`submit_campaign_result`) and decides on its figures as on its own. No Optimization Plane exists in this repository.

| Item | Value |
| --- | --- |
| Run | 52253968554 (2026-12-28), Magnetar `a6ea145e`, CUDA Provider `e445741e`. Its trial code is the one Magnetar#760 merged. The `external-kernel` step passed; the job failed later, in two steps of another suite |
| Checkpoint | Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Device | one RTX 3060 of the CI runner, driver 595.71.05. That Provider reports no driver, so the evidence carries the figure the test gives it (1). A scripted Provider for each refusal |
| Precision | bf16 weights, f32 activations, f32 KV: the defaults, no switch set |
| Candidates | delivered bundles of one operator, measured one after the other |
| Workload | two prompts of a few tokens, 32 new greedy tokens each, one request at a time, 10 interleaved runs an arm |
| Warm-up | one step an arm, the workload three times. A measured run runs the workload twice and times the second pass |
| Budgets of that run | 4 evaluations, 10 minutes of runs, 1 GiB, 1,000 ticks. Each is explicit and at least 1; none has a default |
| Not run | 4, 16 and 32 sessions; contexts of 512, 4,096 and 16,384 tokens; 128 new tokens or more; pinned perplexity |
| Off by default | everything: no campaign starts by itself, and none starts on an operator that is held |

Outside it: generating or specializing kernels, a schedule that finds idle time by itself, several operators at once, and results from another hardware target.

How the contracts linked in the proposal hold:

| Contract | What holds | What does not |
| --- | --- | --- |
| `kernel-autotuning` | Bounded, with explicit budgets. The kernel that serves stays until a promotion. The winner is advice to the promotion. No source is generated. A step and a request both take the model exclusively, so a step never runs inside a request. | A request that arrives during a step waits for its end. Nobody measured that wait; the budget charged to the campaign for its 22 runs in run 52253968554 was 15.7 s, so about 0.7 s a run on average (a charge, not a measured duration). Specialization templates and the tuning cache are not used: `kernel_autotuning.rs` has no caller in the Runtime. |
| `kernel-optimization-orchestration` | A result is not authoritative: its signature, its target, what it was measured against and the candidate's delivery are checked, and a request for an execution privilege is refused. Inference does not depend on an optimizer. | `kernel_optimization_orchestration.rs` is run by the conformance report only. |
| `generated-kernel-qualification` | A candidate is delivered only with its qualification evidence. Tuning is not qualification. | |
| `kernel-artifact-ingestion` | A candidate comes in like any other bundle. A campaign result carries no kernel, only its digest. | |

Gates and budgets (task 1.2):

- Hardware and checkpoints: A1 and A2.
- Thresholds: A3 and A6. `PromotionPolicy`, which a deployment can only tighten, enforces the gain bands, the 2 % tolerance, the minimum of 5 runs and a memory rule. It does not check A3's quality gate: a trial compares the greedy tokens of its own workload only (two prompts of 32 tokens, not 128 on every prompt), and nothing measures pinned perplexity.
- Memory: what a candidate adds is compared with 90 % of the free Device memory at load. That is the tech lead's reading of A3, not ratified by the owner.
- SLO budgets: none is set. A deployment can declare a peak-memory and a p95 latency budget.
- Exit gates: `C05` is implemented in the registry's measured selection, which nothing calls yet. `C01` is open (task 2.1 of its change).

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

- External recommendations are untrusted inputs and cannot mutate in-flight leases or execute commands in inference.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
