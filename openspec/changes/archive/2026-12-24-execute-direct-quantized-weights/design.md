## Context

This draft is derived from roadmap proposal 1.0 (2026-10-29), whose reference commit is `09976e7792e610a04aa2b8af6c6991ba7bcbc225`. Repository inspection for this proposal used `acbb95cab732f01ace7dbc4203ebf698cd7a5fa6`. Canonical specs and implemented paths at the latter revision take precedence over historical roadmap wording. This is proposed work, not a stable new API or measured result.

## Goals / Non-Goals

Deliver the explicitly enumerated B03, B04 outcomes through Formats and loaders; Providers; Runtime validation, preserving existing trust, resolution, lifetime and portable Component contracts. Reuse the baseline contracts linked from proposal.md. Broader roadmap work is split into independent changes; adopting an inspiration project or copying its implementation is not a goal.

## Decisions

### Implementation boundary and data flow

Preserve validated packed bytes and quantization metadata from GGUF/GPTQ/AWQ ingestion through preparation. Qualify Q8_0 before Q4_K/Q5_K, then GPTQ/AWQ; model calibration identity and packing variants explicitly. Distinguish direct kernels from any opted-in dequantizing fallback.

A Provider may decline a packed weight, and the load then stages its `f32` values: a working model, four to eighteen times larger in memory than its artifact for those weights. The load therefore records the form of each weight (`magnetar-runtime/src/weight_storage.rs`), with the reason when it is not the artifact's: declined by the Provider, or not offered because its rows are not whole blocks or it is no matrix. A loader may also dequantize a tensor whose quantization the Runtime has no packed format for: the Hugging Face loader does for AWQ, BitsAndBytes and some GPTQ projections. It then declares the quantization it undid, and the record names it. The record belongs to the Model Instance and goes with its weights when it unloads. It names what is stored, not which Kernel reads it: that stays the Provider's evidence.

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

- Malformed block metadata or silent F32 expansion must fail qualification before performance claims.
- A performance win can be below measurement noise or transfer cost; stop promotion until evidence meets the declared objective and uncertainty threshold.
- Wider hardware coverage is constrained by actual machines; record missing hardware as skipped, not passed, and deliver at most a contract or POC for that target.

## Migration and rollback

Land compatibility scaffolding and baseline tests before optimized execution. Keep new paths selectable and disableable by profile. Drain or fence old generations at safe boundaries; in-flight references remain alive. Roll back only to a still-trusted, resource-compatible qualified generation. If no safe fallback exists, return a structured error. Document any public schema migration before implementation and preserve supported old readers/linkers during the declared compatibility window.

## Open questions

Select exact hardware/checkpoint, numerical and downstream-quality thresholds, resource budgets and SLOs per qualification profile before promoting it. The roadmap's reference CPU/CUDA and Qwen checkpoint are the initial comparison, not evidence that other targets are available. Any Tachyon-facing interface additionally needs its independent repository audit and owner agreement. These decisions gate implementation promotion, not creation of this proposal.

## Evidence: Q8_0 phase 1 on CUDA (RTX 3060)

Checkpoint: Qwen/Qwen2.5-0.5B-Instruct-GGUF `qwen2.5-0.5b-instruct-q8_0.gguf`
(revision `9217f5db79a29953eb74d5343926648285ec7e67`), loaded through the
Qwen Model Component (architecture family `qwen2`, artifact format `gguf`),
greedy decoding of 64 tokens after a warm-up request. GPU Runner Smoke Test
run 42243870149 (commit `f57c764`):

| Mode | Load | Warm TTFT | TPOT (64 tokens) |
|---|---|---|---|
| Packed weights stored (`MAGNETAR_CUDA_PACKED_WEIGHTS` unset) | 732 ms | 13.8 ms | 4.50 ms |
| Packed weights declined (`MAGNETAR_CUDA_PACKED_WEIGHTS=0`, dequantized to f32 at load) | 4276 ms | 14.3 ms | 7.20 ms |

Both modes generate the same 64 token ids (" Paris. The capital of the United
States is Washington, D. C. …"); the CI step fails if they differ.

What runs packed in phase 1: quantized projections are stored as the
checkpoint's transposed `[out, in]` blocks (`layout=transposed`); decode
matmuls of up to 64 rows read them packed (`q8_matmul_rows_kernel`), the
gated MLP reads both projections in one launch with no intermediate
(`q8_gated_matmul_rows_kernel`, so the decode step still captures into a
CUDA graph), and the embedding reads its table row by row. Longer prefill
matmuls dequantize the weight for that call only (phase 2: Tensor Core
prefill from packed weights).

Capture finding: a device buffer freed while a CUDA graph capture is in
progress records a driver error that cudarc reports at the next driver
call. The CUDA Provider now takes that deferred error before ending a
capture, so an aborted capture always ends and the error fails the capture
instead of a later, unrelated call.

### Mistral-7B-Instruct-v0.3 Q8_0 on CUDA (RTX 3060, 12 GB)

`bartowski/Mistral-7B-Instruct-v0.3-GGUF@61fd4167fff3ab01ee1cfe0da183fa27a944db48`
(`Mistral-7B-Instruct-v0.3-Q8_0.gguf`, 7.7 GB, Apache-2.0), served by the
Llama Model Component (the file declares `general.architecture = llama`;
the GGUF loader restores llama.cpp's query/key row permutation and
rebuilds the SentencePiece tokenizer). GPU Runner Smoke Test run
42260791015 (commit `0c4186c`): load 50.6 s, warm TTFT 13 prompt tokens
68.2 ms, TPOT 41.4 ms over 64 greedy tokens; text "Paris.\n\n## What is the
capital of France in 2021?\n\nParis…". It fits the Device only packed: the
f32 dequantized form (28 GB) cannot run there, so there is no declined
control for this profile.

## Evidence: packed Q4_K (with Q6_K dequantized) on the RTX 3060

GPU Runner Smoke Test run 42986314772 (commit `ee188ac`): the CUDA Q4_K
conformance test (decode matmul, bias and residual addends, gated matmul,
exact download) passes on the GPU, and Mistral-7B-Instruct-v0.3 `Q4_K_M`
loads and answers "Paris".

| Kernel, one token | `Q8_0` | `Q4_K` |
|---|---|---|
| `[4096, 4096]` | 66.4 us (269 GB/s) | 57.4 us (164 GB/s) |
| `[4096, 14336]` | 204.8 us (305 GB/s) | 176.4 us (187 GB/s) |
| `[14336, 4096]` | 224.0 us (279 GB/s) | 189.8 us (174 GB/s) |

| Mistral 7B, one GPU | TPOT | TTFT | Load |
|---|---|---|---|
| `Q8_0` | 28.09 ms | 74.3 ms | 50.7 s |
| `Q4_K_M` | 34.98 ms | 99.7 ms | 42.6 s |

`Q4_K` reads 47 % fewer bytes but its first decode Kernel is
compute-bound (integer-to-float conversion of every nibble, software f16
conversion per lane), and `Q4_K_M`'s `Q6_K` tensors (output head, half
of `ffn_down`, `attn_v`) are dequantized to bf16 at load, so the export
is slower per token than `Q8_0`. Next: exact cheap conversions in the
Q4_K Kernels, then packed `Q6_K`.

### Two columns per warp (run 43004068146, commit `0b508bd`)

Cheaper conversions (magic-number nibble to float, `cvt.f32.f16`) changed
nothing; giving each warp two output columns, so every activation load
and scale decode serves two weight rows, did:

| Kernel, one token | `Q4_K` before | `Q4_K` two columns |
|---|---|---|
| `[2048, 2048]` | -- | 17.5 us (135 GB/s) |
| `[4096, 4096]` | 57.4 us (164 GB/s) | 51.2 us (184 GB/s) |
| `[4096, 14336]` | 176.4 us (187 GB/s) | 149.5 us (221 GB/s) |
| `[14336, 4096]` | 189.8 us (174 GB/s) | 179.8 us (184 GB/s) |
| `[2048, 151936]` | -- | 994.9 us (176 GB/s) |

Mistral 7B `Q4_K_M`, one GPU: TPOT 33.54 ms (was 34.98), TTFT 85.2 ms,
still "Paris". The rest of the gap to `Q8_0` (28.0 ms) is the `Q6_K`
tensors: about 1.2 G weights (output head, `attn_v`, half of
`ffn_down`) read as bf16 are 2.4 GB per token against 3.4 GB for all
`Q4_K` tensors; packed `Q6_K` (0.82 byte per weight) would cut a token's
reads from about 5.8 GB to about 4.4 GB. Packed `Q6_K` is next.

### Packed `Q6_K` (run 43023005841, commit `c447c4f`)

`Q6_K` projections are now stored packed: each super-block's 208 bytes of
quants and sub-block scales (16-byte aligned) and its `d` as an f32
apart; `q6k_matmul_rows_kernel` reads two columns per warp. The CUDA
`Q6_K` conformance test (exact download, matmul with bias and residual
addends) passes on the GPU.

| Kernel, one token | `Q6_K` |
|---|---|
| Mistral `attn_v` `[4096, 1024]` | 24.0 us (143 GB/s) |
| Mistral `ffn_down` `[14336, 4096]` | 233.2 us (207 GB/s) |
| Mistral output head `[4096, 32768]` | 386.4 us (285 GB/s) |

| Mistral 7B, one GPU | TPOT | TTFT | Load |
|---|---|---|---|
| `Q8_0` | 28.04 ms | 76.7 ms | 50.4 s |
| `Q4_K_M`, `Q6_K` as bf16 | 33.54 ms | 85.2 ms | 42.3 s |
| `Q4_K_M`, `Q6_K` packed | 25.38 ms | 74.8 ms | 26.9 s |

`Q4_K_M` is now 9 % faster per token than `Q8_0` with 47 % less VRAM
for its weights, and generates the same 64 token ids as `Q8_0` ("Paris").
The `Q4_K` and small `Q6_K` Kernels still reach 145-220 GB/s against
270-305 GB/s for `Q8_0`: their remaining cost is per-value decoding, not
bytes.

### Int8 activations with `__dp4a` (run 43030585200, commit `74b71be`)

With `MAGNETAR_CUDA_INT8_ACTIVATIONS=1` (off by default) a packed decode
matmul quantizes its activation rows per 32-value block (signed bytes,
one f32 scale) and multiplies with `__dp4a`. The conformance test against
the Reference CPU on the rounded activations passes on the GPU.

| Kernel, one token | f32 activations | int8 activations |
|---|---|---|
| `Q8_0` `[4096, 4096]` | 67.3 us (265 GB/s) | 64.6 us (276 GB/s) |
| `Q8_0` `[4096, 14336]` | 204.7 us (305 GB/s) | 199.4 us (313 GB/s) |
| `Q8_0` `[14336, 4096]` | 223.8 us (279 GB/s) | 200.0 us (312 GB/s) |
| `Q4_K` `[4096, 4096]` | 52.8 us (179 GB/s) | 39.3 us (240 GB/s) |
| `Q4_K` `[4096, 14336]` | 148.2 us (223 GB/s) | 108.4 us (305 GB/s) |
| `Q4_K` `[14336, 4096]` | 179.4 us (184 GB/s) | 118.8 us (278 GB/s) |
| `Q6_K` `[4096, 1024]` | 23.8 us (145 GB/s) | 17.9 us (192 GB/s) |
| `Q6_K` `[14336, 4096]` | 232.8 us (207 GB/s) | 197.3 us (244 GB/s) |
| `Q6_K` `[4096, 32768]` | 381.0 us (289 GB/s) | 336.9 us (327 GB/s) |

| One GPU | TPOT f32 / int8 | TTFT f32 / int8 |
|---|---|---|
| Qwen2.5-0.5B `Q8_0` | 3.32 / 3.27 ms | 13.2 / 13.2 ms |
| Mistral 7B `Q8_0` | 28.06 / 26.13 ms | 76.9 / 39.4 ms |
| Mistral 7B `Q4_K_M` | 25.40 / 17.54 ms | 75.4 / 34.0 ms |

All three generate exactly the same 64 token ids as with f32 activations.
The short prompt's prefill (at most 64 rows) also goes through the
packed Kernels, hence the TTFT halving. `Q4_K_M` with int8 activations
runs at 17.54 ms per token, 37 % faster than `Q8_0` with f32 activations.

Int8 activations are therefore the default for the decode-step packed
matmuls; `MAGNETAR_CUDA_INT8_ACTIVATIONS=0` keeps f32 activations (the
disable control the gguf suite runs, reporting any token difference as
a warning).

Tensor parallelism (run 43043157212): with f32 activations, Qwen2.5-0.5B
`Q8_0` in tensor parallel (captured and uncaptured) generates exactly the
one-GPU tokens; with int8 activations it diverges at the sixth token
(" Paris. The capital of France is Paris..." instead of "... of the
United States ..."), still answering "Paris". The reduction sums the row
shards' partials in another order, an ulp that a rounding boundary can
turn into a whole quantization step, so exact equality with one GPU is
only required with f32 activations. Mistral 7B `Q8_0` in tensor parallel
with int8 activations generates the one-GPU tokens, at 19.31 ms per token
(20.6 ms with f32 activations, 26.10 ms on one GPU).

## Evidence: packed Q2_K and Q3_K (run 43060525679, commit `614a3cb`)

`Q2_K` and `Q3_K` are dequantized by ports of `dequantize_row_q2_K` and
`dequantize_row_q3_K` that match gguf-py bit for bit, and read packed on
CUDA with int8 activations only (without them a matmul dequantizes the
weight for the call). The CUDA conformance test for both formats passes
on the GPU.

| Kernel, one token, int8 activations | `Q3_K` | `Q2_K` |
|---|---|---|
| `[4096, 4096]` | 36.7 us (197 GB/s) | 30.1 us (183 GB/s) |
| `[4096, 14336]` | 94.7 us (266 GB/s) | 80.4 us (240 GB/s) |
| `[14336, 4096]` | 96.1 us (262 GB/s) | 81.7 us (236 GB/s) |

| Mistral 7B, one GPU, int8 activations | File | TPOT | TTFT | Load |
|---|---|---|---|---|
| `Q8_0` | 7.7 GB | 26.12 ms | 39.5 ms | 51.0 s |
| `Q4_K_M` | 4.4 GB | 17.50 ms | 33.7 ms | 26.7 s |
| `Q3_K_M` | 3.5 GB | 16.28 ms | 36.1 ms | 21.9 s |
| `Q2_K` | 2.7 GB | 13.34 ms | 30.0 ms | 14.9 s |

Both answer "Paris. The capital of Germany is Berlin. ...".


## Evidence: packed IQ4_XS and IQ4_NL (run 43077027825, commit `a0fa2d0`)

`IQ4_NL` and `IQ4_XS` are dequantized by ports of `dequantize_row_iq4_nl`
and `dequantize_row_iq4_xs` that match gguf-py bit for bit, and read
packed on CUDA with int8 activations only. Their first Kernels looked
the 16-entry non-linear table up in constant memory and ran at 32 GB/s
(Mistral 7B at 110 ms per token): lanes reading different entries
serialize the warp. The table now lives in four immediate words and
`__byte_perm` selects each byte.

| Kernel, one token, int8 activations | constant-memory table | `__byte_perm` |
|---|---|---|
| `IQ4_XS` `[4096, 4096]` | 280.0 us (32 GB/s) | 36.8 us (242 GB/s) |
| `IQ4_XS` `[4096, 14336]` | 1013.0 us (31 GB/s) | 109.1 us (286 GB/s) |
| `IQ4_XS` `[14336, 4096]` | 979.3 us (32 GB/s) | 109.4 us (285 GB/s) |
| `IQ4_NL` `[4096, 14336]` | 950.4 us (35 GB/s) | 118.4 us (279 GB/s) |

| Mistral 7B, one GPU | File | TPOT | TTFT | Load |
|---|---|---|---|---|
| `IQ4_XS` | 3.9 GB | 17.47 ms | 47.6 ms | 35.3 s |
| `IQ4_NL` | 4.1 GB | 18.11 ms | 46.6 ms | 29.1 s |

Both generate the same token ids as `Q8_0` ("Paris." ...).

## Evidence: packed IQ2 and IQ3 (run 43085955878, commit `5fee34b`)

`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S` are dequantized by
ports of llama.cpp's routines over grids generated from gguf-py (bit
exact), and read packed on CUDA with int8 activations, the grid copied to
shared memory per block. The i-quant conformance test passes on the GPU.

| Kernel, `[1, 4096] x [4096, 14336]`, int8 activations | Time | Bandwidth |
|---|---|---|
| `IQ3_XXS` | 99.5 us | 226 GB/s |
| `IQ3_S` | 115.0 us | 219 GB/s |
| `IQ2_XXS` | 87.8 us | 172 GB/s |
| `IQ2_XS` | 96.3 us | 176 GB/s |
| `IQ2_S` | 126.8 us | 148 GB/s |

| Mistral 7B, one GPU | File | TPOT | TTFT | Load |
|---|---|---|---|---|
| `IQ3_M` | 3.3 GB | 17.69 ms | 61.8 ms | 18.2 s |
| `IQ3_XXS` | 2.8 GB | 17.53 ms | 54.7 ms | 18.0 s |
| `IQ2_M` | 2.5 GB | 18.85 ms | 53.1 ms | 15.1 s |
| `IQ2_XS` | 2.2 GB | 16.25 ms | 46.0 ms | 14.5 s |
| `IQ2_XXS` | 2.0 GB | 15.09 ms | 43.3 ms | 13.3 s |

All five answer "Paris". The 2- and 3-bit i-quants decode no faster
than `Q4_K_M` (17.5 ms): their Kernels are bound by grid lookups and sign
handling, not bytes; their value is fitting larger models.

## Evidence: real Q5_K_M, and the recorded forms (run 51583923653, commit `8ae6286c`)

One RTX 3060; the CPU rows are the optimized CPU Provider with 3 threads on
the same node. 64 greedy tokens after "The capital of France is", second
request of the process. "Forms" is what the load recorded for each weight
(task 2.3). The steps cited here passed; the run is marked failed because of
its GPTQ quality step, which was repeated since (below).

| Checkpoint | Provider | Forms | Load | TTFT | TPOT |
|---|---|---|---|---|---|
| Qwen2.5 1.5B `Q5_K_M` | CUDA | 169 packed `Q5_K` 882.1 MiB, 29 packed `Q6_K` 337.6 MiB, 141 full precision 0.6 MiB | 7.3 s | 20.6 ms | 15.63 ms |
| Qwen2.5 1.5B `Q5_K_M` | CPU | the same | 7.3 s | 244.8 ms | 93.39 ms |
| Qwen2.5 0.5B `Q8_0` | CUDA | 170 packed `Q8_0` 638.5 MiB, 121 full precision 0.3 MiB | 4.6 s | 4.6 ms | 2.99 ms |
| Qwen2.5 0.5B `Q8_0`, `MAGNETAR_CUDA_PACKED_WEIGHTS=0` | CUDA | 170 dequantized from `Q8_0` 2403.6 MiB, 121 full precision 0.3 MiB | 8.8 s | 12.3 ms | 6.93 ms |
| Qwen2.5 0.5B `Q8_0` | CPU | as packed on CUDA | 4.3 s | 70.5 ms | 33.41 ms |

No quantized matrix was dequantized unless it was asked for. The `Q5_K_M`
answers "Paris" and gives the same 64 tokens on both Providers.

The `Q5_K_M` decode step is slower on CUDA than it should be: 15.63 ms for a
1.3 GB file, where the 4.4 GB `Q4_K_M` of Mistral 7B takes 16.77 ms in the
same run. Its step was not captured. The gated product had one Kernel for two
matrices of one format among some formats only; `Q5_K`, `Q6_K` and mixed
pairs took two products and a combination, whose outputs are allocated, which
a captured step forbids. The whole step then runs node by node. The cause is
in the CUDA Provider and does not change a result.

astorise/Magnetar-provider-CUDA#117 gives those products a buffer that a
captured step may use. With it, at commit `794ed40`, the same checkpoint and
prompt take 6.87 ms a token and 14.3 ms to the first one, and the 63 decode
steps are replayed (run 51598350707, branch `claude/measure-gated-capture`,
commit `0b530cfa`). Its merge is in the pinned Provider since
astorise/Magnetar#553.

## Evidence: GPTQ-Int4 as `Q4_0` blocks

Qwen2.5-0.5B-Instruct-GPTQ-Int4, as its publisher released it. The Hugging
Face loader rewrites its 168 symmetric projections as `Q4_0` blocks with the
same values. One RTX 3060, 64 tokens, second request, run 51583923653:

| Weights | Forms | Load | TTFT | TPOT |
|---|---|---|---|---|
| packed, int8 activations (default) | 168 packed `Q4_0` 192.0 MiB, 123 full precision 1038.9 MiB | 5.1 s | 5.7 ms | 3.23 ms |
| packed, `f32` activations | the same | 5.3 s | 50.6 ms | 45.40 ms |
| dequantized | 168 dequantized 1365.0 MiB, 123 full precision 1038.9 MiB | 6.7 s | 11.5 ms | 6.16 ms |
| packed, optimized CPU Provider, 3 threads | as packed | 5.6 s | 65.4 ms | 30.10 ms |

- With `f32` activations, the packed and the dequantized weights give the same
  64 tokens, and so does the CPU. That is the conformance check. It is not a
  mode to run: `Q4_0` has no captured `f32` Kernel, so the step runs node by
  node.
- With int8 activations on CUDA the text leaves the other three at the 42nd
  token. All four answer "Paris".
- The full precision part is the embedding and the output head, which this
  export does not quantize.
- Run 51624954203 (below) repeats the four rows within 2 % on TPOT, and the
  equal tokens.

**Against the unquantized checkpoint.** 48 texts of the pinned corpus, 512
tokens each, 128 tokens scored after each; one RTX 3060, run 51624954203, job
159569845480, on commit `10e63092` of astorise/Magnetar#544. What that branch
took from `main` afterwards is the pins of the CUDA and CPU Providers
(astorise/Magnetar#553 and #555) and text.

| | Unquantized | GPTQ, packed | GPTQ, dequantized |
|---|---|---|---|
| Weights | 2403.9 MiB | 1230.9 MiB | 2403.9 MiB |
| Perplexity over 6,144 tokens | 8.310 | 9.242 (+11.2 %) | 9.237 (+11.2 %) |
| Median TTFT | 54.1 ms | 192.8 ms | 244.6 ms |
| TPOT | 4.48 ms | 3.47 ms | 6.47 ms |
| Mean, largest logit difference | | 0.675, 11.09 | 0.673, 11.15 |
| Same most likely token | | 5,258 of 6,144 | 5,262 of 6,144 |

- No text keeps the 128 greedy tokens of the unquantized model.
- Packed and dequantized differ by 0.06 % in perplexity, the rounding of the
  activations to int8.
- Packed, a token takes 23 % less time than unquantized and 46 % less than
  dequantized. The first token takes over three times the unquantized time: a
  prompt of more than 64 rows dequantizes the weights it multiplies.
- An earlier run on another branch (51598350707) gives the same perplexities,
  logit differences and counts.

The same job compares them on the optimized CPU Provider, 3 threads, over 4 of
these texts. The perplexity goes from 10.451 to 11.768 (+12.6 %), the most
likely token is the same at 433 of 512 positions, and a token takes 33.22 ms
instead of 44.31 ms. Four texts show that the CPU reads the blocks as CUDA does;
they are too few to measure the export.

The loss is the export's, not the reading's. A separate decoder (NumPy, from
the GPTQ layout alone) compared all 168 projections with the original weights:
the relative error has a median of 0.150 and a maximum of 0.243, which is what
4 bits with one scale per 128 weights leaves. That comparison was run by hand
and is not in the repository.

A3 sets no threshold here, since it compares two paths over one checkpoint. The
test does fail when the perplexity moves by more than 25 %. That bound judges
the reading: codes or scales taken from the wrong place are expected to lose
far more than the export does.

## Evidence: AWQ as `Q4Zp` blocks

Qwen2.5-0.5B-Instruct-AWQ, as its publisher released it. The Hugging Face
loader rewrites its 168 projections as `Q4Zp` blocks: 32 codes behind the scale
and the zero point of their group, 5 bits a value, with the same values. One RTX
3060, 64 tokens, second request, run 51649177413, job 159650575336, on commit
`e02cd3ea` of astorise/Magnetar#557:

| Weights | Forms | Load | TTFT | TPOT |
|---|---|---|---|---|
| packed, int8 activations (default) | 168 packed `Q4Zp` 213.3 MiB, 123 full precision 1038.9 MiB | 7.0 s | 5.8 ms | 3.28 ms |
| packed, `f32` activations | the same | 7.0 s | 50.4 ms | 45.70 ms |
| dequantized | 168 dequantized 1365.0 MiB, 123 full precision 1038.9 MiB | 8.7 s | 11.4 ms | 6.21 ms |
| packed, optimized CPU Provider, 3 threads | as packed | 7.3 s | 66.0 ms | 33.10 ms |

- With `f32` activations, the packed and the dequantized weights give the same
  64 tokens. That is the conformance check, not a mode to run: `Q4Zp` has no
  captured `f32` Kernel, so the step runs node by node.
- With int8 activations the text leaves the other two at the 4th token. The CPU,
  which rounds its activations too, follows CUDA up to the 59th. All four answer
  "Paris".

**Against the unquantized checkpoint.** 48 texts of the pinned corpus, 512
tokens each, 128 tokens scored after each, same job:

| | Unquantized | AWQ, packed |
|---|---|---|
| Weights | 2403.9 MiB | 1252.2 MiB |
| Perplexity over 6,144 tokens | 8.310 | 9.545 (+14.9 %) |
| Median TTFT | 54.0 ms | 193.3 ms |
| TPOT | 4.48 ms | 3.54 ms |
| Mean, largest logit difference | | 0.693, 17.38 |
| Same most likely token | | 5,125 of 6,144 |

- No text keeps the 128 greedy tokens of the unquantized model.
- A token takes 21 % less time than unquantized. The first token takes over
  three times as long, for GPTQ's reason: a prompt of more than 64 rows
  dequantizes the weights it multiplies.
- The GPTQ export of the same model loses 11.2 % on the same texts.
- A3 sets no threshold here, as for GPTQ: the test fails above 25 %, which judges
  the reading and not the export.

**The loss is the export's, not the blocks'.** This part was run by hand, on the
optimized CPU Provider with 4 threads of a shared machine: 3 texts of 600
tokens, 128 scored after each. The last column is the same comparison before
`Q4Zp`, when the loader could only dequantize AWQ.

| | Unquantized | AWQ, packed | AWQ, dequantized on request |
|---|---|---|---|
| Perplexity over 384 tokens | 9.223 | 10.919 (+18.4 %) | 10.903 (+18.2 %) |
| Same most likely token | | 320 of 384 | 323 of 384 |

- 384 tokens are few. They compare two readings of one export, and are no
  measurement of it.
- A separate decoder (NumPy, from the AWQ layout alone) gives the values the
  loader used to stage for all 168 projections. After removing the scale AWQ
  moves between layers, their error against the original weights has a median of
  0.120 and a maximum of 0.211.

**After that run** the branch took a check of the loader that changes no value:
an AWQ bundle that declares another packing than `gemm`, or another width than
4 bits, is refused by name. AutoAWQ's `gemv` layout stores a projection the
other way round, and the tensors of a square one have as many elements in both,
so the shapes alone let it through. The host's dequantization also refuses the
`Q4Zp` blocks `PackedWeight::new` refuses (`9def2209`).
