## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated B10 outcomes through Runtime sampling policy; Provider-assisted execution, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Represent device logits with existing opaque resources and qualify ordered processor chains, seeded RNG and selected-token readback. Generation still owns token commit, stop conditions and KV advancement.

### Identity, eligibility and recovery

Inputs retain validated artifact/model/Component identities, dtype/layout, phase, shape and version provenance where relevant. Runtime checks trust, ResourceAffinity, capability support and MemoryManager admission before policy ranks candidates. Plans and state reference immutable generations and opaque leases. Cancellation stops future submissions; in-flight work retains its leases until completion. On Device loss or incompatible state, invalidate affected work and replan or fail explicitly; never silently rebind resources or restore an untrusted generation.

### Compatibility and WIT evolution

Preserve existing F32 and single-Device baseline fixtures and public request semantics. Reuse current WIT and Rust contracts first. Before implementation requires new graph operators, state envelopes or result types, record their exact versioned portable schema, negotiation, unsupported behavior and migration tests; native API types are prohibited. A new precision or model profile is opt-in until its validation evidence supports promotion. Vendor implementations stay in their repositories, followed by an explicit parent submodule pin update.

### Authority and isolation

Tools and service/transport adapters use caller-authorized inputs and bounded operations. Inference and Components gain no ambient filesystem, network, process, source-control or secret authority. Local source streaming checks artifact ranges and identity. External campaigns/artifacts are untrusted until verified. Snapshot or distributed data remains tenant-scoped and requires authorization in addition to checksums; signing keys and credentials never enter reports.

### Qualification and rollout

Use the shared real-checkpoint harness and baseline corpus rather than inventing isolated pass criteria. A profile records checkpoint revision/digests, code and Provider SHAs, hardware/driver, flags, dtype, shape, budgets and warmup. Exercise 1/4/16/32 sessions, 512/4096/16384-token contexts and 128-512 generated tokens only inside model/backend/capacity limits; report every skipped combination. Repeat at least five warm runs when affordable and document exceptions, uncertainty and cold costs. Check logits and downstream quality with declared thresholds; token identity alone is insufficient. Measure TTFT, TPOT/ITL p50/p95/p99, aggregate/per-request throughput, launch/phase/copy/I/O costs, RSS/VRAM, fragmentation, useful cache savings and energy only when valid telemetry exists.

Promotion requires appropriate real hardware and a real checkpoint, error/cancellation/memory-pressure/isolation tests, before/after evidence, a disable control and a qualified fallback or structured Unsupported result. Experimental features remain disabled by default until qualified. Run existing Rust, WIT, OpenSpec, license/SBOM/signature and artifact-reproducibility gates for affected code. Compare tail latency and total memory as well as throughput, under the same budget. Publish limitations and do not infer a blanket speedup from heterogeneous runs.

### Host baseline

Before any sampling moves to the Device, greedy selection without probability metadata, masks, penalties or top-k/top-p takes a one-pass host path (`fast_greedy_selection`), tested against the general path on random scores. On an RTX 3060 with Qwen2.5-0.5B (GPU CI run 41718804397) it cut host sampling from 0.48 to 0.20 ms per token, and campaign TPOT from 5.3 to 5.0 ms (199.0 tok/s), logits and tokens unchanged. What remains is the 151936-value logits download and one pass over it, which this change targets.

### Host stochastic sampling

The general path (`select_next_token`) also ran several passes over the whole vocabulary for a stochastic request. Three of them went, with the same bits in every result field:

- The penalties visit the history's distinct tokens instead of looking up every vocabulary entry.
- The softmax takes each `exp` once, and reads only what top-k left.
- Top-p without top-k sorts the scores within 17 of the maximum instead of the whole vocabulary. A term below `exp(-17)` is under half an ulp of a sum that is at least 1, so it cannot change the denominator. The rest is sorted only when the cut reaches it, and a maximum that is not finite or a NaN score takes the full sort as before.

The previous sampler is kept in the tests as the oracle: 12,000 random requests compare every result field by its bits, errors included. Lowering the bound to 10, dropping the tail and reordering the penalties each fail at least three tests.

Median host time for one token, on a shared 4-core development machine whose load moves these figures by about 30 %, two runs each. These are not runner figures, and the bench is not in the repository:

| Vocabulary, peaked logits | Request | Before | After |
| --- | --- | ---: | ---: |
| 151,936 | temperature | 2.6 to 3.1 ms | 1.4 to 1.5 ms |
| 151,936 | temperature, top-p 0.9 | 15.4 to 19.7 ms | 1.0 ms |
| 151,936 | temperature, repetition penalty over 500 tokens | 4.7 to 5.1 ms | 2.0 to 2.2 ms |
| 248,320 | temperature, top-p 0.9 | 27.2 to 29.9 ms | 1.8 to 2.2 ms |
| 248,320 | temperature, repetition penalty over 500 tokens | 7.5 to 9.0 ms | 4.0 to 5.3 ms |

Temperature with top-k 50 gains little or nothing measurable. Top-p over flat logits still sorts nearly the whole vocabulary (about 15 ms at 151,936 and 26 to 32 ms at 248,320); a model's logits are rarely flat.

What this leaves for a Device hook: 1 to 5 ms for a stochastic token, plus the download of the logits. That is a few percent of a decode step of tens of milliseconds, and a fifth or more of the 4.4 ms step below. The hook is therefore still worth designing for small models, and no longer urgent for large ones.

### Device greedy selection (first step)

A plain greedy step whose logits nobody observes asks the engine to select its token where the logits are. `ProviderExecutionApi::select_greedy_column` (`None` by default) takes the logits resource and row, the excluded columns (special, stop and banned tokens, from the same `excluded_candidate_positions` the host path uses) and the temperature. It returns the column host greedy selection would pick: the highest finite score after the temperature division, ties going to the lowest column. A replayed decode step calls it instead of downloading its logits row. The generation loop then builds the `SamplingResult` the one-pass host path returns. Otherwise, the step downloads its logits and selects on the host as before: when the Provider cannot select, when nothing is eligible, for per-node steps, and for observed logits.

The CUDA Provider maps each eligible column to a 64-bit key: the score's bits in an order-preserving unsigned form (-0 as +0) above the column's complement. `atomicMax` keeps the largest key, so the answer does not depend on block order, and only 8 bytes are downloaded. The Runtime test checks every replayed step's Provider-selected token against host sampling of the same logits. The CUDA conformance test checks the kernel against a host selection with ties, signed zeros, non-finite scores, exclusions and four temperatures.

RTX 3060, Qwen2.5-0.5B, GPU CI run 41806201426: campaign TPOT median 4.7 -> 4.4 ms (213.4 -> 229.6 tok/s). Host sampling (0.22 ms per token) is gone from the decode step. CUDA tokens still match Reference CPU's, and CUDA logits stay within 1.3e-5 of the independent corpus.

### Device candidates for drawn and penalized steps

A step that draws, or that applies penalties, still reads few columns: those its rules can choose. `ProviderExecutionApi::select_sampling_candidates` (`None` by default) takes the logits resource and row, the excluded columns, the columns to return whatever their score (the history's, when there are penalties), a margin and a limit. It returns every eligible column that scores at least the highest one minus the margin, with its score, and that cut. A replayed decode step asks for them instead of downloading its row, as it does for a greedy column.

The Provider decides nothing. The host applies the penalties, the temperature and the cuts to the candidates with the code it applies to a whole row, then draws from the same random stream. It keeps the result only when the columns left out cannot have changed it, and downloads the row otherwise:

- At least one candidate must stay above the cut after the penalties and the temperature. The maximum is then among them.
- With top-k, at least `k` candidates must stay above the cut. They hold the `k` best, and top-p reads nothing else.
- With top-p alone, the cut must be at least 17 below the scaled maximum, past which a term no longer changes the softmax's denominator (Host stochastic sampling), and the nucleus must close before the cut. The margin asked for is 18 times the temperature; a penalty that lowers the maximum uses the slack.

So the token, its rank, its probability and the random state are the same bits either way. The Provider is not asked when a rule needs the whole row: a draw with neither top-k nor top-p, an allowed-token list or mask, an external processor, or probability metadata over every candidate.

This needs no WIT change. The hook joins `magnetar-provider-api`, whose default answers `None`: an older Provider keeps the path it had. No Component sees it. It differs from the wiring item that foresaw a call returning the token and its stop kind. Keeping the draw on the host leaves one implementation of the random stream, for a transfer of about 4 KB (more when over 512 candidates are close) in place of 8 bytes.

Worst case: `always` is not bounded by `CANDIDATE_LIMIT` (16,384). The limit counts only the columns returned besides `always`, so a long penalized history can make the answer approach the full row: each column costs 8 bytes downloaded (a column and its score) against 4 bytes for the row, so the download can reach about twice the row's size. No code change: the bound is stated here, and the path is still correct, only slower.

It is on by default, since it changes no result. `MAGNETAR_DEVICE_SELECTION=0`, or `ProductionLoadedModel::set_device_selection(false)`, downloads every row again, greedy steps included.

24,000 random requests compare it with the sampler over the whole row: 3,377 drawn, 229 greedy and 3,101 penalized results settled from candidates, none different. A replayed decode does the same on the Qwen fixture.

Measured on one RTX 3060 with the real Qwen2.5-0.5B-Instruct in `f32`, run 51589936510: 256 new tokens, one prompt, seed 7, one loaded instance, median of 5 runs a side, alternating host and Device. Times are in ms per decode step. "Host" is `set_device_selection(false)`.

| Request | TPOT host | TPOT Device | Change | Sampling host | Sampling Device | Row copy host | Row copy Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy | 4.527 | 4.185 | -7.6 % | 0.218 | 0.002 | 0.038 | 0.000 |
| greedy, repetition 1.1 | 4.794 | 4.232 | -11.7 % | 0.473 | 0.003 | 0.039 | 0.000 |
| temperature 0.7, top-p 0.8, top-k 20, repetition 1.1 (the checkpoint's defaults) | 6.712 | 4.450 | -33.7 % | 2.310 | 0.125 | 0.045 | 0.003 |
| temperature 0.7, top-p 0.95 | 5.443 | 4.412 | -18.9 % | 1.129 | 0.068 | 0.040 | 0.001 |
| temperature 1.0, top-p 0.95 | 5.700 | 4.778 | -16.2 % | 1.391 | 0.424 | 0.040 | 0.006 |

- The ten measured runs of a request gave the 256 token ids of a first run that read every row. The path changes no token, so it has no quality of its own to qualify.
- The plain greedy row was already selected on the Device before this change. The other four are what the candidates bring.
- The greedy requests read no row in decode. A drawn step whose candidates do not settle it still does: the copy time puts them at about 7 %, 3 % and 15 % of the steps of the three drawn requests. Their nucleus is not closed, or fewer than `k` columns are above the cut. These steps make most of the sampling time left in the Device column.
- A larger model gains the same milliseconds on a longer step. No other checkpoint, Device or batch size is measured.

## Risks / Trade-offs

- A faster sampler cannot reorder penalties or claim deterministic equality across profiles that only promise distributional equivalence.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
