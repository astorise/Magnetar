## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated D07, E07 outcomes through Runtime prefix index and scheduler, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Use versioned compatibility keys and policy-scoped sealed page ownership. Compare Radix/Trie indexing empirically; integrate matches into batch admission and measure saved prefill rather than lookup counts.

### Prefix lookup: linear scan against a token trie (D07)

Measured by hand with `prefix_lookup_timing_scan_against_trie`, which is not run by default: it asserts that both indexes give the right answer and prints the times, which no test bounds. The comparison the test suite checks is the counted one, `counted_lookup_costs_on_a_synthetic_prefix_set` (comparisons per lookup, pinned). Conditions of the table below (release build, host CPU, `Intel Xeon Processor @ 2.30GHz` virtual machine, 4 vCPUs; microseconds per lookup, median of three runs of 15 samples each). "Scan" is the production `reusable_prefix_index`, which recomputes the compatibility and the SHA-256 fingerprint of each candidate that passes the token test and is longer than the best one so far. "Trie" walks an uncompressed token trie and runs the same compatibility check on the one entry it finds. In the hit and miss columns the registered prefixes share every token but the last. In the nested columns each one extends the one before it, as the turns of a conversation registered in order do, so the scan fingerprints all of them. 64 entries is past the production cap of 8.

| registered | tokens | scan, hit | trie, hit | scan, miss | trie, miss | scan, nested | trie, nested |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 4.40 | 4.65 | 0.01 | 0.35 | - | - |
| 1 | 1024 | 7.42 | 12.95 | 0.05 | 5.60 | - | - |
| 1 | 4096 | 17.44 | 41.75 | 0.18 | 22.32 | - | - |
| 8 | 64 | 4.26 | 4.51 | 0.06 | 0.39 | 35.24 | 4.76 |
| 8 | 1024 | 9.15 | 15.89 | 0.63 | 6.34 | 82.44 | 15.55 |
| 8 | 4096 | 24.03 | 45.35 | 1.70 | 24.75 | 165.97 | 47.88 |
| 64 | 64 | 6.80 | 6.03 | 0.63 | 0.37 | 404.24 | 6.88 |
| 64 | 1024 | 15.56 | 16.15 | 3.86 | 5.59 | 469.93 | 12.95 |
| 64 | 4096 | 41.58 | 41.61 | 13.73 | 22.84 | 1124.64 | 40.63 |

The three runs differ by up to 1.6 times on a row.

The table comes from hand runs of the ignored test, not from a check: no test asserts these times, and no test pins the choice below. A slower scan would not be caught. Decision (a judgement on those figures): the linear scan stays, although the trie is faster for nested prefixes. With unrelated prefixes it is faster than the trie at up to 8 entries, because it compares slices where the trie follows one node per token. Nested prefixes are its worst case: at the cap of 8, 4,096 tokens took 139 to 178 microseconds against 42 to 48 for the trie. That is under 0.2 ms once per request, for a prefill of thousands of tokens avoided. If it ever matters, testing the longest candidate first gives the same answer with one fingerprint and no index. A larger cap would need this measured again. A path-compressed radix tree was not built.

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

- Identical text is insufficient when tokens, template, adapter, positions or sharing authorization differ.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
