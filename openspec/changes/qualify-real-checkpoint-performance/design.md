## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated A01, A02, A03, A04, A07, A08 outcomes through Qualification tooling; Runtime and Provider measurements, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Extend the existing production-loading integration harness with immutable run manifests and raw samples. Keep fast fixture checks separate from manual/nightly real-checkpoint campaigns. Compare internal baseline improvements separately from external-engine comparisons.

### Initial implemented profile

The first increment covers A01 and A04 fully and A03 for discovery and explicit skips:

- `tools/inference-qualification` (root workspace, serde/sha2 only) owns the report model: an immutable `RunManifest` whose SHA-256 names the report file, raw per-request `GenerationTrace`s (token arrival offsets at the public streaming boundary), derived TTFT/TPOT/ITL/throughput, procfs-based interval resource usage (peak RSS reset per interval when the kernel allows, `rchar`/`read_bytes`, CPU cores), nearest-rank p50/p95/p99 plus MAD dispersion, a noise-aware comparison that only promotes improvements clearing the combined noise band with at least five samples per side, and the A03 three-stage (discovery/compute/production) capability matrix.
- `integration-tests/production-loading/src/tests_real_checkpoint_qualification.rs` drives `ProductionLoadedModel`: one load, one cold request, one warmup and five measured greedy requests on the same resident instance. The per-PR lane runs the tiny synthetic bundle and must be labeled `fixture_only`; the `#[ignore]`d manual/nightly lane runs pinned `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775` (digest recomputed before use) on Reference CPU and, when a Device exists, CUDA.
- Profile: F32, batch 1, concurrency 1, plain-text prompt, 16 generated tokens by default. All 24 standard grid cells are recorded as skipped with their reason.
- GPU CI (`gpu-runner-smoke.yml`) runs the campaign on CUDA with 128 new tokens. It first ran 32: 7 x 128 tokens did not finish in 90 minutes on an RTX 3060 (run 41008921749, ~1.9 s/token already at 5-21 positions). `bound-memory-manager-bookkeeping` removed the growth with history (run 41051599580: TPOT 1.31-1.34 s, flat) and `attribute-redacted-inference-costs` removed most of the fixed per-step cost (run 41088755268: TPOT median 135 ms, warm TTFT median 1.24 s, 7.4 tok/s). The design's grid cells with 512-16384-token contexts stay recorded as skipped. Each finished request is printed and appended to `progress-<provider>.jsonl` so a timeout still leaves evidence, and the per-token latency growth (least-squares slope of inter-token latency over position) is reported with the warm statistics.
- A diagnostic, non-gating `real_checkpoint_decode_cost_profile` reports, for one 64-token request, inter-token latency per 8-position bucket, the time inside versus outside the Runtime's own prefill/decode steps, and Runtime events per token; it feeds `attribute-redacted-inference-costs` (A06) rather than qualifying anything.
- A02: `ProductionLoadedModel::generate_streaming_with_logits` (additive; observation only, existing entry points unchanged) hands each step's full pre-sampling logits to the harness. A `LogitReference` keeps per step the sampled token, the top 32 logits and a SHA-256 of the full vector. The checked-in corpus `integration-tests/production-loading/fixtures/qualification/qwen2.5-0.5b-instruct-7ae5576-reference-cpu-f32.json` (Reference CPU, pinned prompt token ids, 16 greedy tokens) is the reference every Provider is compared to, so GPU CI compares CUDA to Reference CPU without re-running it. Initial profile `f32-cross-provider-v1`: identical greedy tokens and the reference's top 8 logits within 5e-2 absolute; failures keep every step's differences. Lifecycle checks on the same instance: stream order and a single final `Finished`, capture not changing tokens, cancellation keeping exactly the delivered prefix, and resume from prompt + prefix reproducing the remaining tokens with logits inside the profile.
- No WIT change. Device memory is `not_measured` until a Provider exposes telemetry; A07 is a pending gate, the A08 comparison is described below, and the A02 evidence is a separate artifact, so no campaign report from this increment can qualify production performance.

### Long-context campaign cells

`MAGNETAR_QUALIFICATION_CONTEXT_TOKENS` (comma-separated, none by default) adds one campaign per listed prompt length after the short prompt.
- **The prompt.** A long prompt holds exactly that many tokens: a passage's tokens repeated, then the short prompt's question. Every length therefore asks the same question.
- **The report.** The cell actually run is no longer listed again among the skipped standard cells.
- **The GPU job.** It runs 512 and 4096: the grid cells (1 session, 512 or 4096 context, 128 generated).

They showed where long contexts spend their time (run 41845390146, RTX 3060, Qwen2.5-0.5B):

| Prompt tokens | Warm TTFT median | TPOT median | Decode |
|---|---|---|---|
| 5 | 15.0 ms | 4.4 ms | 229 tok/s |
| 512 | 743 ms | 5.8 ms | 173 tok/s |
| 4096 | 9381 ms | 16.4 ms | 61 tok/s |

`qualify-fusion-and-optimized-attention` records the kernels that cut this to 220 ms and 3372 ms TTFT, and to 4.8 ms and 6.7 ms TPOT.

### Packed weights, f32 and int8 activations, per checkpoint and length (qualify-reduced-precision-across-models, 3.4)

Six GPU runs of the packed-weights suite on the RTX 3060 CI runner, 8 texts per run, 128 greedy tokens per text. "Default" is the packed path with `f32` activations, "int8" the packed path with int8 activations. The reference is the checkpoint dequantized to `f32`, except for Gemma 4 E2B `q4_0` and Mistral 7B `Q4_K_M`, whose dequantized weights do not fit the card: there the reference is the packed `f32` path, so the default row is the reference and its comparison cells are `-`. Times are per token, in ms. The first differing token is given per text that differs, as the run reports it.

| Checkpoint | Context tokens | Reference | Path | Texts with the same tokens | Perplexity change | Mean logit error | Time per token (ms) | First differing token | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 1.5B `Q4_K_M` | 2048 | dequantized | default | 8 of 8 | -0.0000 % | 6.942e-6 | 6.33 | none | [52562338168](https://github.com/astorise/Magnetar/actions/runs/52562338168) |
| Qwen2.5 1.5B `Q4_K_M` | 2048 | dequantized | int8 | 5 of 8 | -0.0392 % | 4.975e-2 | 7.02 | text 3 from 6, text 4 from 10, text 6 from 9 | [52562338168](https://github.com/astorise/Magnetar/actions/runs/52562338168) |
| Qwen2.5 1.5B `Q5_K_M` | 2048 | dequantized | default | 8 of 8 | -0.0000 % | 6.392e-6 | 7.05 | none | [52567154436](https://github.com/astorise/Magnetar/actions/runs/52567154436) |
| Qwen2.5 1.5B `Q5_K_M` | 2048 | dequantized | int8 | 3 of 8 | +0.1056 % | 4.938e-2 | 8.19 | text 0 from 56, text 1 from 1, text 4 from 1, text 6 from 101, text 7 from 8 | [52567154436](https://github.com/astorise/Magnetar/actions/runs/52567154436) |
| Qwen2.5 1.5B `Q4_K_M` | 4096 | dequantized | default | 8 of 8 | +0.0000 % | 6.285e-6 | 7.43 | none | [52570295858](https://github.com/astorise/Magnetar/actions/runs/52570295858) |
| Qwen2.5 1.5B `Q4_K_M` | 4096 | dequantized | int8 | 3 of 8 | +0.0046 % | 4.948e-2 | 8.17 | text 0 from 93, text 1 from 77, text 2 from 44, text 3 from 94, text 4 from 50 | [52570295858](https://github.com/astorise/Magnetar/actions/runs/52570295858) |
| Qwen2.5 1.5B `Q5_K_M` | 4096 | dequantized | default | 8 of 8 | -0.0000 % | 6.132e-6 | 8.18 | none | [52574257585](https://github.com/astorise/Magnetar/actions/runs/52574257585) |
| Qwen2.5 1.5B `Q5_K_M` | 4096 | dequantized | int8 | 7 of 8 | +0.0003 % | 4.965e-2 | 9.31 | text 0 from 2 | [52574257585](https://github.com/astorise/Magnetar/actions/runs/52574257585) |
| Gemma 4 E2B `q4_0` | 2048 | packed f32 (default is the reference) | default | - | - | - | 12.56 | - | [52601490730](https://github.com/astorise/Magnetar/actions/runs/52601490730) |
| Gemma 4 E2B `q4_0` | 2048 | packed f32 (default is the reference) | int8 | 7 of 8 | +0.2794 % | 1.102e-1 | 12.95 | text 1 from 3 | [52601490730](https://github.com/astorise/Magnetar/actions/runs/52601490730) |
| Mistral 7B `Q4_K_M` | 512 | packed f32 (default is the reference) | default | - | - | - | 17.44 | - | [52605312600](https://github.com/astorise/Magnetar/actions/runs/52605312600) |
| Mistral 7B `Q4_K_M` | 512 | packed f32 (default is the reference) | int8 | 6 of 8 | +0.0541 % | 2.197e-2 | 17.66 | text 3 from 5, text 7 from 122 | [52605312600](https://github.com/astorise/Magnetar/actions/runs/52605312600) |

The Qwen2.5 0.5B `Q8_0` run at 512 tokens (run 52501312286) is not in this table; its figures are in the Measurements section of `qualify-reduced-precision-across-models/design.md`. The run of Gemma 4 E2B `q4_0` with the dequantized reference (run 52581322294) failed at load and has no row.

**Cases not run**

- Gemma 4 E2B `q4_0` against its dequantized weights: they do not fit the card, so the default's tokens against them were never compared.
- Gemma 4 E2B `q4_0` at any context other than 2048 (larger contexts were not tried).
- Mistral 7B `Q4_K_M` at any context other than 512, and against its dequantized weights, which do not fit the card.
- Other architectures and sizes.

### Downstream quality (A08)

`tools/inference-qualification::quality` holds a lower-precision or alternative path to the baseline path of the same checkpoint. Both run each text greedily for 128 tokens, an end token included, then forced through the 128 tokens that follow it.

- **The dataset.** `integration-tests/production-loading/fixtures/qualification/quality-corpus-v1.txt`: 48 pieces of this repository's documentation, specifications and sources (MIT), about 205,000 characters, as they were at commit `efea80b0`. The harness checks its SHA-256 before use. It never changes: another text is another revision, and perplexities compare within one revision only. Until then the harness read the repository's current files, so two commits measured two texts.
- **The thresholds.** A `QualityProfile` declares, before the candidate runs, the baseline path, the dataset, the number of texts, the greedy tokens a text and A3's bounds: `a3-default-v1` asks for the same tokens on every text and a perplexity within 0.5 %, `a3-opt-in-v1` for a perplexity within 2 %. A change in either direction counts. A limit on the logits is optional, because those derived so far (A4) do not hold on real checkpoints; without one their largest and mean differences are reported.
- **A failure.** The comparison keeps both measurements, each diverging text and every reason, and `selected_path` stays on the baseline. Evidence that is missing, not finite, cut short, or taken on another dataset, checkpoint or number of greedy tokens is a failure, never a pass. A fixture can pass, but `qualifies_production` stays false; so it does for a pass against a profile looser than A3's rule for a default. A test reads A3's two bounds and its token count from `docs/owner-decisions.md`.
- **Where it runs.** `tests_kv_precision_quality.rs` uses it for KV precisions: on the synthetic bundle in the per-PR lane, and on real checkpoints through the `quality` input of `turboquant-kv-gains.yml`, which uploads the comparisons as JSON. That run measures every precision and fails only for one named in `quality_defaults` that A3 does not allow as a default; nothing else in the Runtime refuses a precision for its quality. The measurements `quantize-kv-history` records so far used the earlier, moving texts.

### Evidence: GGUF weights read packed (A08)

Run 51680853135, green, one RTX 3060, Magnetar at commit `a98bba8e`, whose `repositories.lock` pins the CUDA Provider at `03325f24` (`main` pinned `f4226e3f` when this was written). Each checkpoint is loaded three times: dequantized to `f32`, which is the reference; packed, multiplied with `f32` activations; packed, with the activations of the decode-step matmuls rounded to int8, which was the Provider's default at that commit. 48 texts of 512 tokens from `magnetar-quality-corpus` v1, 128 tokens each, as above; the times are medians over the texts (`packed_weights_quality_on_cuda`, the `packed_weights` input of `turboquant-kv-gains.yml`; the report prints only those medians, so the per-text timings are not archived).

| Checkpoint | Weights | On the Device | Texts with the same 128 greedy tokens | Perplexity change | Mean abs logit error | Time per token | To the first token |
|---|---|---|---|---|---|---|---|
| Qwen2.5 0.5B `Q8_0` | dequantized | 2,404 MiB | reference | reference | reference | 7.23 ms | 242 ms |
| | packed, f32 activations | 639 MiB | 48 of 48 | 0.0000 % | 8.5e-6 | 3.41 ms | 192 ms |
| | packed, int8 activations | 639 MiB | 30 of 48 | +0.05 % | 0.050 | 3.28 ms | 192 ms |
| Qwen2.5 1.5B `Q4_K_M` | dequantized | 6,779 MiB | reference | reference | reference | 20.00 ms | 860 ms |
| | packed, f32 activations | 1,060 MiB | 48 of 48 | 0.0000 % | 5.6e-6 | 8.08 ms | 698 ms |
| | packed, int8 activations | 1,060 MiB | 26 of 48 | +0.08 % | 0.050 | 6.18 ms | 698 ms |
| Qwen2.5 1.5B `Q5_K_M` | dequantized | 6,779 MiB | reference | reference | reference | 20.00 ms | 860 ms |
| | packed, f32 activations | 1,220 MiB | 48 of 48 | 0.0000 % | 5.5e-6 | 12.47 ms | 700 ms |
| | packed, int8 activations | 1,220 MiB | 20 of 48 | +0.16 % | 0.050 | 7.38 ms | 699 ms |

- **Packed with `f32` activations passes A3's rule for a default** on the three checkpoints: the same tokens on every text, for 3.8 to 6.4 times fewer bytes and 1.6 to 2.5 times the decode speed of the dequantized weights.
- **Int8 activations were the Provider's default at that run and do not pass A3's rule.** They change the tokens of 18 to 28 texts of 48, so by A3 they are an option: their perplexity stays within its 2 %. Run 43030585200 measured them with the switch off by default (`MAGNETAR_CUDA_INT8_ACTIVATIONS=1` turned them on); its archived entry reports that each of three checkpoints (Qwen2.5-0.5B `Q8_0`, Mistral 7B `Q8_0`, Mistral 7B `Q4_K_M`) generated the same 64 token ids as with `f32` activations, and then made int8 the default for the decode-step packed matmuls (design of the archived `execute-direct-quantized-weights`, "Int8 activations with `__dp4a`").
- **What they buy depends on the format**: against `f32` activations, 4 % less time a token on `Q8_0`, 24 % on `Q4_K_M`, 41 % on `Q5_K_M`. Since Magnetar-provider-CUDA#131, `Q2_K`, `Q3_K`, IQ2, IQ3 and the expert arena still read packed with int8 activations only, while new `f32`-activation Kernels cover `Q4_0`, `Q4Zp`, `IQ4_NL` and `IQ4_XS`. The change of default does not cover the int8-only formats, which are not measured here (task 7.5).
- **Re-run on the pin that holds Magnetar-provider-CUDA#131**: run 52501312286, green, one RTX 3060, Magnetar at commit `9df27e50`, whose `repositories.lock` pins the CUDA Provider at `cd17c3f1`, 47 commits after #131. Qwen2.5 0.5B `Q8_0`, 8 texts of 512 tokens (`MAGNETAR_KV_QUALITY_CASES=512x8`), 128 greedy tokens each. Packed with `f32` activations: the same tokens on 8 of 8 texts, perplexity 7.59346 against 7.59346 dequantized (-0.0000 %), mean absolute logit error 8.085e-6, 3.38 ms a token against 7.23 ms, 192 ms to the first token against 241 ms. Packed with int8 activations: the same tokens on 4 of 8 texts, perplexity +0.0822 %, mean absolute logit error 0.0498, 3.29 ms a token. That agrees with the table above (48 of 48 and 30 of 48 on the 48 texts); this run did not repeat the Q4_K_M and Q5_K_M checkpoints.
- **Not covered**: other architectures and lengths. The weights of Mistral 7B do not fit this card dequantized.
- **Run and CI status.** The packed-weights quality test runs only from `turboquant-kv-gains.yml`, which is `workflow_dispatch` only. `gpu-runner-smoke.yml` runs on `workflow_dispatch` and a daily schedule, not on pull requests, so no GPU check runs on the pull request that changes this evidence.

The default is `f32` activations, with int8 ones on request (task 7.4): J1 in `docs/owner-decisions.md`, confirmed as J2 by the tech lead under the owner's delegation, then ratified by the owner on 2026-12-29.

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

- No quality threshold is inferred from plausible text or a theoretical weight-size ratio.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
