## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated B01, B02 outcomes through Runtime typed resources; loaders; CUDA Provider, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Supported profile

What the change qualifies, by decision I8, taken under the owner's delegation and not ratified by the owner ([`docs/owner-decisions.md`](../../../../docs/owner-decisions.md)):

| | Stored as | Where it is `f32` |
|---|---|---|
| Dense weights | bfloat16 or F16 bits, for a matrix of at least 65,536 values whose every value is exactly one | Converted inside the Kernel, value by value; for good when an operand without such a Kernel reads the weight |
| KV history | `f32`, or `bf16` on request ([`quantize-kv-history`](../../quantize-kv-history/proposal.md)) | Converted inside the attention Kernel |
| Activations and intermediates | `f32` | Split into two `bf16` terms at the entry of a Tensor Core matmul |
| Sums | `f32` | Always |

Tensor Core matmuls read `bf16` weights. An F16 weight takes the CUDA-core Kernels: the matrices it was added for are an embedding table and an output head, and a prefill computes the head for its last row only.

Evidence for the Tensor Core paths: the CUDA Provider's Tensor Core tests return early without a Device, so a run without a GPU proves nothing about them; only the GPU runs prove them, and a CPU-only CI reports them as passed, not as skipped, because `kernels_or_skip` in `providers/cuda/src/tests_conformance.rs` returns before any assertion without printing `SKIPPED` and without failing under `MAGNETAR_REQUIRE_CUDA=1` (for example `tensor_core_matmul_keeps_f32_activation_precision`, `tensor_core_matmul_keeps_activations_near_f32_max_finite`, `tensor_core_attention_keeps_large_finite_values_finite` and `long_prefill_matmuls_run_in_row_blocks`).

F16 storage is in astorise/Magnetar-provider-CUDA#128 and astorise/Magnetar-provider-CPU#55, pinned by astorise/Magnetar#594 (`providers/cuda` f4226e3f, `providers/cpu` d104e15a in `repositories.lock`). Both Providers store a matrix of at least 65,536 values as F16 bits only when every value is exactly representable in F16 (exact-only); a bfloat16-exact matrix is stored as bfloat16 bits first. Smaller weights, and any weight not exact in either encoding, stay `f32`.

`ProductionLoadedModel::held_weights` gives, for each weight, the bytes the Memory Manager accounts beside those the Provider says it holds at the moment of the call (`ProviderExecutionApi::stored_weight_bytes`). A weight expanded for good after some tokens shows there. It is the Provider's own word, so task 2.2 checks it beside residency and copy traces, not instead of them. A Provider that does not implement the query is reported as silent, not as holding nothing.

### Initial profile: lossless bfloat16 weight storage (task 1.1)

The first increment keeps every activation, intermediate, KV row and accumulation in f32, and changes only how weights are stored.

- **Why it comes first.** After `capture-and-replay-cuda-graphs`, a Qwen2.5-0.5B decode step on an RTX 3060 is bound by the Device: the f32 weights it reads (1.98 GB) take about 5.5 ms of its 8.0 ms at the card's bandwidth.
- **Why it is lossless.** The pinned checkpoint stores every weight as BF16. The f32 weights the Runtime materializes are exact upcasts of those values, so storing them as bfloat16 again loses nothing.

**Contract.** `ProviderExecutionApi::write_weight_tensor` writes a Model Instance weight. A weight is never written again while its instance lives, so a Provider may keep it in any representation that reproduces every value exactly. The default writes it like any tensor. Graphs, descriptors, Operators, WIT and MemoryManager admission are unchanged: weights stay f32 tensors to every caller.

**CUDA Provider.**
- A weight is stored compact, as its bfloat16 bits, when:
  - it is a matrix of at least 65 536 values;
  - every one of its values has the low 16 bits of its f32 encoding at zero.
- The matmul family reads a compact `b`, and the embedding lookup a compact table. Both convert each value back to the same f32 inside the Kernel, with the same accumulation order, so their results are bit-identical.
- Any other Kernel argument expands the weight to f32, for good, on first use: correct, but without the saving.
- Downloads, buffer copies, peer copies and step capture addresses handle compact buffers.

**Limits.**
- MemoryManager admission still counts 4 bytes per weight value, so it overstates the Device memory compact weights use.
- A BF16 checkpoint whose weights are transformed before materialization so that they stop being bfloat16 values, or an F16 one whose weights stop being exact F16 values, keeps f32 weights for those values.
- It covered weights only. The `bf16` KV history came with [`quantize-kv-history`](../../quantize-kv-history/design.md), and the Tensor Core matmuls and attention over `bf16` weights with [`qualify-fusion-and-optimized-attention`](../../qualify-fusion-and-optimized-attention/design.md) (runs 41904874231 and 41999569272). Activations stay `f32` (owner decision I8).

### Evidence for the initial profile

Real Qwen2.5-0.5B, greedy, on an RTX 3060, GPU CI run 41688972164 (Runtime e808b4a, CUDA Provider with this change). The baseline is run 41652697101, with f32 weights:

| | f32 weights | bfloat16 weights |
|---|---|---|
| Campaign TPOT median (128 tokens, 5 runs) | 8.0 ms (125.6 tok/s) | 5.3 ms (187.8 tok/s) |
| Warm TTFT median | 42.5 ms | 33.9 ms |
| Waiting for the Device per replayed step | 6.84 ms | 4.25 ms |
| Peak RSS | 1.38 GB | 1.38 GB |

- CUDA logits stay within 1.3e-5 of the independent corpus: the same maximum difference as with f32 weights.
- Replayed steps are still bit-identical to per-node ones, and 13 of 16 steps still replay.
- A first attempt converted each whole weight before its upload and raised peak RSS to 1.66 GB (run 41686324411). Uploading a chunk of 1 Mi values at a time removed that.

Device time of one decode matmul per projection shape (run 41718804397, `decode_matmul_bandwidth`, 200 back-to-back launches, so the smallest shapes read as their launch cost):

| `[1, k] x [k, n]` | f32 | bfloat16 |
|---|---|---|
| 896 x 896 (Q, O) | 13.1 us, 246 GB/s | 5.5 us, 293 GB/s |
| 896 x 128 (K, V) | 4.8 us | 4.9 us |
| 896 x 4864 (gate, up) | 55.4 us, 314 GB/s | 30.4 us, 286 GB/s |
| 4864 x 896 (down) | 55.6 us, 313 GB/s | 35.8 us, 243 GB/s |
| 896 x 151936 (LM head) | 1601 us, 340 GB/s | 823 us, 331 GB/s |

- The projections take about 117 us per layer in bfloat16 against 83 us at the card's 360 GB/s; the K and V matmuls are launch-bound and the down projection reaches the lowest bandwidth. They are the next decode GEMV targets.
- Issuing each split-K slice's next 8 weight loads before adding their products (the same adds in the same order, so the same results) keeps more bytes in flight: TPOT 5.0 -> 4.8 ms, 208.6 tok/s (run 41782528330), the down projection 35.8 -> 30.7 us, 896 x 896 5.5 -> 5.0 us. CUDA logits unchanged (1.335e-5).
- Also splitting `k` across blocks, with the last block of a tile adding the partial sums in block order, was not kept: TPOT 5.0 ms (run 41784908855). The 896 x 896 projections slowed to 8.0 us, and the 896 x 128 ones barely moved, being launch-bound rather than short of SMs.
- Prefill: a multi-row matmul used to run one split-K block per row, so a 16-token prompt read each weight 16 times. The multi-row split-K Kernels serve up to 8 rows per block and load each weight once for all of them. Each row's products are still added in the one-row Kernel's order, so every row is bit-identical to it (tested for matmul, matmul-bias, matmul-residual and gated-matmul, f32 and compact weights). Warm TTFT median 30.3 -> 27.3 ms (runs 41806201426 -> 41817700810), TPOT unchanged at 4.4 ms.
- A prefill now downloads only the last row of its logits (`ProviderExecutionApi::read_tensor_rows`, `MaterializedEdges::LastRow`), the only row generation samples: 600 KB instead of 9.7 MB for a 16-token prompt. On the campaign's prompt the effect is within TTFT run-to-run spread (fastest run 26.6 vs 26.5 ms, run 41819510428; the campaign flags 10.5 % dispersion); it grows with prompt length.
- A compact Kernel reading 8 weights per load was not kept. Taken for every shape, it raised TPOT to 6.4 ms (run 41715792007): 256 columns per block leave 896-column projections 4 blocks for 28 SMs. On the LM head alone it saved 18 us (805 against 823 us), not worth its Kernel.

### Residency and copy trace (task 2.2)

Qwen2.5-0.5B on an RTX 3060, dense GPU suite, run 51750784736. The CUDA Provider reports the bytes it holds for each weight and the bytes that cross the host bus.

| | Bytes |
|---|---|
| 291 weights counted as f32 | 2,403.9 MiB |
| 291 weights as held | 1,202.1 MiB |
| Uploaded by the load | 1,260,477,952 (1,202.1 MiB) |
| Uploaded while generating 32 tokens | 624 |

- Every matrix of at least 65 536 values is held in two bytes a value, before and after the 32 tokens.
- Each weight crosses the bus once, in the form it is held in. Smaller matrices and vectors are held in f32.

Repeat on the pinned Provider (issue #637). Scheduled GPU run [52727101289](https://github.com/astorise/Magnetar/actions/runs/52727101289), created 2026-12-30 10:04 UTC, head `b31474fe`, one RTX 3060, with `providers/cuda` pinned at `cd17c3f1` in `repositories.lock`. The step `Test the real public checkpoint on Reference CPU and real CUDA` passed and printed: `291 weights: 1202.1 MiB held of 2403.9 MiB accounted, 0 not reported (0.0 MiB accounted); 1260477952 bytes uploaded at load, 624 for 32 tokens`. These figures equal the first-commit figures above (run 51750784736). The checkpoint is still BF16 only, so the F16 case (task 2.4) stays open.

### Packed and half-held weights through a real Provider path (issue #579, box 5)

Checked by reading source at the pins in `repositories.lock`: astorise/Magnetar-provider-CPU `d104e15a`, astorise/Magnetar-provider-CUDA `b00dbe33`. Nothing was run, and no GPU is present in the checking environment.

- **Reference CPU declines packed weights.** The trait default `ProviderExecutionApi::write_packed_weight_tensor` returns `PackedWeightWrite::Declined` (`magnetar-provider-api/src/provider_api.rs:371` to 373). `ReferenceCpuExecutor` (`magnetar-runtime/src/reference_cpu.rs:4367`) does not override it, so Model Loading dequantizes the weight to f32 there (`magnetar-runtime/src/first_native_runtime/weights.rs:748`).
- **Packed, through the CPU Provider.** `executor_stores_packed_weights` (CPU `src/native/tests.rs:507`) stores a packed Q4K weight on `NativeCpuExecutor`, checks that it reads back as its dequantization (line 518), and that an executor built with packed weights off declines it (lines 522 to 526). `every_weight_form_reports_the_bytes_it_holds` (line 533) writes each of the 17 packed `FORMATS` through `write_packed_weight_tensor` and asserts the bytes held (loop at lines 540 to 546).
- **Half-held, through the CPU Provider.** The same test writes exact bfloat16 and F16 weights as compact (loop over `ENCODINGS`, lines 551 to 561) and asserts two bytes a value held after the write and after a read, and four after a write of f32 values.
- **Packed and half-held, through the CUDA Provider.** `every_weight_form_reports_the_bytes_it_holds` (CUDA `src/tests_conformance.rs:5122`) covers dense f32 (lines 5139 to 5141), bfloat16 (5143 to 5145), F16 (5146 to 5148) and the packed formats, Q4_0 included (5173, written at 5187 to 5192). Without a device it prints `SKIPPED` and returns (5126 to 5131), so it is GPU-only.
- **Generation with packed weights, real checkpoints.** `real_public_q8_0_gguf_checkpoint_generates_on_cuda` (`integration-tests/production-loading/src/tests_gguf_real_checkpoint_smoke.rs:744`) and the packed assertion `assert_kept_packed` (line 375) cover a real Q8_0 export on CUDA. Both are `#[ignore]`d and need a downloaded checkpoint, so they were not run here.
- **Not a Provider path.** `held_weights_follow_what_the_provider_holds_now` (`magnetar-runtime/src/first_native_runtime/production/tests.rs:271`) halves the held bytes of the listed weights in `ReplayingExecutor::stored_weight_bytes` (`magnetar-runtime/src/first_native_runtime/tests.rs:6967` to 6972). It checks the Runtime's accounting only. The halving is by fiat, not a Provider storing a half-held weight.
- **Not found.** No test was found that generates tokens with a model holding both half-held and packed weights through a Provider. The packed case and the half-held case are each exercised through a Provider's storage, but not together in one generation, and the packed case has no Reference CPU path at all. Task 5 of issue #579 stays open.

### Implementation boundary and data flow

Propagate storage, compute and accumulation dtypes independently through tensor metadata, graph validation and Kernel Registry eligibility. Materialize native half storage; keep F32 reductions explicit. CUDA owns Tensor Core kernels and alignment handling, and Reference CPU remains the correctness oracle.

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

- Do not turn the mandatory F32 first-native baseline into a mandatory half-precision requirement.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.
