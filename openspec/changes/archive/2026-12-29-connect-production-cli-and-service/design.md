## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated A05 outcomes through CLI and a transport adapter outside Runtime Core, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Initial supported profile

Recorded on 2026-12-29, from the code of [`Magnetar-cli`](https://github.com/astorise/Magnetar-cli) and [`Magnetar-server`](https://github.com/astorise/Magnetar-server). It stays experimental (promotion gate of the delta spec): no latency or memory objective is promised.

| | `magnetar-cli run` and `chat` | `magnetar-server` |
| --- | --- | --- |
| Model | A directory holding a Hugging Face checkpoint, of a family the bundled Qwen Component runs. `Qwen2.5-0.5B-Instruct` is the one tried | The same |
| Device | Optimized CPU Provider | The same, or one CUDA GPU (feature `cuda`, off by default) |
| Requests | One | N at a time. A model generates for one after the other, in order of arrival: batching them is E01, not A05 |
| Stream | Each token's text on stdout | Server-sent events, one per token that has text |
| Cancellation | At the next token once nobody reads the output. Ctrl-C ends the process | At the next token once the client leaves |
| Authorized models | The path that the user typed | Direct subdirectories of `--model-dir`, by name |
| Limits | `--max-tokens` | `--max-concurrent-requests` (off by default), `max_tokens`, and the 2 MB of a request's body |
| Access | The user's own | `127.0.0.1` unless `--host` says otherwise, and an optional key |

Not in it: embeddings, GGUF files, several GPUs, prefix reuse, speculation and adapters.

### Reconciliation with the existing contracts

- **`cli-boundary`:** the CLI resolves the path, reads the files and renders the stream. The Runtime receives an authorized bundle and a prompt.
- **`inference-api` and `production-generation-api`:** both programs load with `ProductionLoadedModel` and generate with `generate_streaming`. Neither has an inference path of its own. One thing was missing: the Runtime opens a session for each request but did not say which, so a host could attribute a stream to a name of its own only. `GenerationResult::session` names it now, for a cancelled generation too.
- **`server-api-roadmap`:** the server is the optional OpenAI-compatible facade. It has no session endpoints and no cancellation endpoint: a client cancels by leaving. It has no readiness endpoint either: `/health` tells liveness only.
- **Components:** they get no authority from a request. The Component engine refuses an import of files, sockets or the environment that nobody authorized (`component_wasi_imports_fail_closed_without_authorization`), and neither program authorizes one.

No WIT change: requests, results and events cross the Rust API only.

### Dependencies, hardware, thresholds and budgets

- **Dependency:** A05 depends on A01, which is met (`qualify-real-checkpoint-performance` 2.1 to 2.3). What is still open there is A03, A07 and part of A08.
- **Hardware:** any CPU for the first profile of [A1](../../../../docs/owner-decisions.md), and the RTX 3060 of the `arc-gpu-magnetar` runner for the second one (A2).
- **Checkpoint:** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0). CI uses a tiny checkpoint with made-up weights, which proves the path and nothing about a real model.
- **Threshold:** the programs add no arithmetic, so what they answer is compared with the Runtime API exactly: same tokens and same text, on the same Provider. The numeric quality of that Provider is the A02 and A08 gates.
- **Budgets:** the admission of the Runtime's MemoryManager. No objective of latency is set, which keeps this profile experimental.

## Decisions

### Implementation boundary and data flow

Reuse authorized production loading and Runtime sessions for CLI streaming and a minimal concurrent service. Keep authentication, filesystem roots, request size limits and endpoint authorization at the adapter boundary; default to local-only binding until explicitly configured.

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

- A service request grants no ambient tool, process, network or filesystem authority to inference.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
