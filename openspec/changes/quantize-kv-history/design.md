## Context

In-place KV history: per layer, one K and one V store resource of `[capacity, kv_heads * head_dim]` f32 rows; `kv-write` appends the step's rows at `row_offset`, attention reads the first `key_count` rows (`append-kv-history-in-place`). CUDA keeps both as f32 `CudaDeviceBuffer`s, which already support a compact representation for weights (bf16, packed quantized formats).

KV size per token, f32: `2 x layers x kv_heads x head_dim x 4` bytes.

| Model | Per token f32 | 4,096 tokens | 32,768 tokens |
|---|---|---|---|
| Qwen2.5-0.5B (24 x 2 x 64) | 24 KiB | 96 MiB | 768 MiB |
| Llama 3.2 1B (16 x 8 x 64) | 64 KiB | 256 MiB | 2 GiB |
| Mistral 7B (32 x 8 x 128) | 256 KiB | 1 GiB | 8 GiB |

| Precision | Bytes per value | Ratio to f32 |
|---|---|---|
| `f32` | 4 | 1 |
| `bf16` | 2 | 2.0x smaller |
| `q8_0` | 34/32 | 3.8x |
| `q4_0` | 18/32 | 7.1x |

## Goals / Non-Goals

**Goals:** cut KV memory 2-7x with measured, bounded quality loss; turn the savings into admitted capacity; speed up long-context decode attention by reading fewer bytes; keep the logical f32 contract so Components and the WIT graph contract are untouched.

**Non-Goals:** see the proposal.

## Decisions

### 1. Precision is a Runtime policy, storage is the Provider's

The Runtime decides the precision per Model Instance (instance setting, request override, environment control) among those the selected Provider advertises for both `kv-write` and every attention variant the plan uses; if a precision is not advertised for one of them, the plan falls back to the next advertised precision, ending at `f32`, and records why. The store resources keep their logical f32 descriptor for the graph; their admitted size uses the stored precision. The Provider allocates the store in that precision and owns its layout.

Alternative rejected: a new graph-visible dtype on the KV resources, which would change the WIT graph contract and every Component for what is a storage choice.

### 2. Block layout

`q8_0` / `q4_0` / `q2_0` blocks of 32 values along a row, never crossing a head (`head_dim` is a multiple of 32 for every supported model), each block one f16 scale and a payload of 8-bit, 4-bit or 2-bit codes, rows contiguous so `row_offset` and `key_count` keep their meaning. The scales live in a separate array aligned for vector loads (as for packed weights on CUDA), so a K chunk loads as one payload span and one scale span. `bf16` stores rounded halves.

The byte layouts are in `magnetar-provider-api/src/kv_block_codec.rs`, the Reference CPU codecs: `q8_0` is GGUF `block_q8_0` (34 bytes, `d * q`, `d = max|x| / 127`) and `q4_0` is GGUF `block_q4_0` (18 bytes, `d * (q - 8)`, `d = max / -8`), both byte-compatible with the existing GGUF dequantizers. `q2_0` is 10 bytes per 32 values (Decision 7).

### 3. Writing

`kv-write` quantizes the incoming f32 rows in the same kernel that writes them (one warp per block, as `quantize_activations_q8_kernel`), at the captured step's advancing offset, so step capture keeps one launch per store and allocates nothing. Rollback stays copy-free: rows past the committed count are overwritten later, whatever their precision.

### 4. Reading

Every attention kernel already stages K and V chunks into shared memory; the quantized variants load compact payloads and scales and dequantize into the same shared tiles, leaving the softmax and accumulation code unchanged (f32). Variants: split-KV decode, grouped-query decode (64- and 128-dim heads), block and tiled prefill, Tensor Core prefill (dequantize into the bf16 tiles it already uses). A second step evaluates int8 `q . k` with `__dp4a` against quantized queries for `q8_0` K in decode, kept only if faster and within the quality bounds.

### 5. Compatibility and multi-GPU

The precision pair (K, V) joins the KV compatibility key and the layout metadata: prefix reuse and resumed sessions require equal precision, else they re-prefill. Tensor parallelism replicates attention and its stores per member, each in the same precision; layer segments keep each store on its layer's Device.

### 6. Qualification

Campaigns at 512, 4,096 and 16,384 tokens (where they fit) for Qwen2.5-0.5B, Qwen2.5-1.5B, Llama 3.2 1B and Mistral 7B, each precision against `f32` on the same Provider: max and mean logit error at every generated position, greedy token agreement over 128 tokens, a perplexity proxy (teacher-forced negative log-likelihood on a fixed text) whose relative change has a declared threshold, VRAM per token, the longest context admitted on a 12 GB Device, TPOT and TTFT. Promotion of a default requires all thresholds on every profile.

## Risks / Trade-offs

- [Quality loss grows with context and is model-dependent (outlier channels in K)] -> K and V precisions independent; thresholds per profile; `q4_0` K not proposed as a default.
- [Dequantization in attention costs compute] -> measured per variant; at long context the kernels are bandwidth-bound, so fewer bytes should win; short contexts may keep `bf16`. Measured for `bf16`: they are not, and it does not ("Evidence" below).
- [Non-determinism between precisions confuses reuse] -> precision in the compatibility key; never read a store in another precision.
- [Admission reports savings the Provider does not realize] -> admission uses the size the Provider reports for the store, and the spec requires that report to equal the Provider's actual allocation. Evidence status (2026-12-22 audit, finding #442; block-codec slice on worktree `vibe/kv-actual-allocation-evidence-1-5`, initially at cc274076 and rebased onto 49bbe822 after PR #463; PR #465 follow-up corrections at be01ea28): the Provider-reported/admitted leg is proven -- the conformance test compares the admitted size against `kv_store_stored_bytes` called through the same trait object the dispatch admitted with. The allocated leg is proven for f32 and the block codecs: the Reference CPU persists bf16/q8_0/q4_0/q2_0 stores as their compact codec bytes (exactly the default formula, so no report override) and dequantizes on read, with `first_native_runtime/kv_store_allocation_tests.rs` checking admitted == report == measured actual from real persisted buffer lengths (mutation-checked against the pre-fix f32-mirror behavior). Honest scope of that measurement (PR #465 review): the persisted-buffer measurement detects f32-mirror/residue divergence from the report, but a compact store's byte vector is sized with the same `kv_row_bytes` arithmetic the default report uses, so admitted == report == measured does NOT independently validate that formula -- the formula-versus-codec-bytes leg is covered separately by the provider-api test `stored_bytes_are_the_bytes_the_codec_writes`. Intended behavior changes of the slice, recorded as such (PR #465 review): `copy_tensor_admitted` preserves a compact store's bytes and admits the copy at the compact size; a plain whole-tensor `write_tensor` on a compact id replaces it with an f32 mirror and removes its compact status; the compact `kv-write` fast path applies only to in-place writes (first output == the input store id), a missing or distinct output id falling through to the mirror path, which leaves the compact input unchanged and stores the computed full tensor under the distinct output, round-tripping the written rows through the public codec round trip when the input is a compact store so the distinct output keeps the pre-task-1.5 f32-mirror numerics. Dequantization cost NOT benchmarked (PR #465 review): attention and full-tensor reads still dequantize compact stores on every read and their cost has not been measured, so no performance win is claimed; the KV-commit presence check now asks `resident_shape` (metadata) first with a `read_tensor_value` compatibility fallback for Providers that implement only the older read path, but that avoids dequantization only for the presence check, not for attention/full reads. Remaining gate (task 1.5 stays unticked): TurboQuant stores still hold a full f32 `HostTensor` mirror (`vec![0.0; capacity * width]`) plus precision metadata while reporting the compact formula size, so for TurboQuant the report is not the actual allocation; their compact layout would change the report and must preserve the pool accounting reconciled by task 1.6, so it is deferred to a follow-up built on that reconciliation, with history-reset semantics tests. The spec leg "that size SHALL equal the Provider's actual allocation" is unchanged, proven only for f32 and the block codecs, not waived for TurboQuant, and no host mirror is exempted from it. Pool-set accounting is reconciled (task 1.6, merged in PR #463 at 49bbe822): `kv_set_bytes_with_provider_report` accounts each compact non-f32 store with a head at the same Provider report used by dispatch, while other stores keep the Runtime formula accounting and exact heads are never added twice. The divergent pool-budget, exact-head and default-geometry tests pass locally (20 focused `kv_pool` tests); this slice's PR CI remains a separate gate.

## Evidence: bf16 on the CUDA Provider

Run 51401401563, one RTX 3060, the CUDA Provider of astorise/Magnetar-provider-CUDA#102, K and V in the same precision. Texts are pieces of this repository's prose and code; the logits and the perplexity are over the 128 tokens that follow each text, fed one at a time. f32 is the reference and ran once a text, so nothing here shows what a second f32 run repeats; on 144 other texts of 600 tokens it gave the same tokens and the same perplexity (run 51367029693, "three terms, again"). The texts change with this repository: perplexities compare within one run only.

| Checkpoint | Texts | Texts with f32's 128 greedy tokens | Perplexity change | Max abs logit error | Mean abs logit error |
|---|---|---|---|---|---|
| Mistral 7B `Q4_K_M` | 48 of 600 tokens | 34 | -0.040 % | 5.87 | 0.025 |
| | 8 of 4,096 | 8 | +0.152 % | 4.15 | 0.025 |
| | 2 of 16,384 | 2 | -0.012 % | 1.69 | 0.025 |
| Qwen2.5 0.5B `Q8_0` | 48 of 600 tokens | 18 | +0.005 % | 0.97 | 0.061 |
| | 8 of 4,096 | 3 | -0.004 % | 1.02 | 0.063 |
| | 2 of 16,384 | 2 | -0.082 % | 0.61 | 0.060 |

| Mistral 7B, prompt | 4,096 tokens | 16,384 | 22,528 | 30,720 |
|---|---|---|---|---|
| Time to first token, f32 / bf16 | 22.8 / 22.5 s | 101.3 / 95.0 s | out of memory / 134.4 s | not run / 189.6 s |
| Time per token, f32 / bf16 | 23.97 / 24.21 ms | 43.19 / 44.37 ms | out of memory / 54.29 ms | not run / 67.56 ms |

What this says against the rules (`docs/owner-decisions.md`, A3 and A4):

- **bf16 is an option, not a default.** The greedy tokens are not f32's on every text, on either checkpoint, so B1's first candidate fails A3. The perplexity change is far inside the 2 % of an option and inside the 0.5 % of a default. f32 stays the default.
- **The logit limits A4 derived from the synthetic fixture (0.18 and 0.02 for bf16) do not hold on real checkpoints**: the largest error is 3 to 33 times its limit and the mean 1.2 to 3 times, where the perplexity barely moves. They must be derived again from the campaigns before they gate anything; Qwen2.5 1.5B and Llama 3.2 1B have not run.
- **A4's logit limits are not applied by the quality measurement.** `kv_precision_quality_on_cuda` (`integration-tests/production-loading/src/tests_kv_precision_quality.rs`) prints the maximum and mean logit differences against f32 and gates nothing on them: the limits above do not hold on real checkpoints, so gating on them would gate on numbers known to be wrong. Its gate is A3 alone, and only for the precisions the run declares a default (`MAGNETAR_KV_QUALITY_DEFAULTS`, the workflow's `quality_defaults` input); no precision is declared one by this evidence, since bf16 is an option. Each report records the commit it was measured at.
- **bf16 doubles the history the Device holds**: 128 KiB a token instead of 256 KiB for Mistral 7B, whose 22,528- and 30,720-token prompts now run on a 12 GB card.
- **Half the bytes do not make a decode step faster**: 0.97 to 1.01 times f32's speed on both checkpoints. The expectation under "Risks" that long contexts are bandwidth-bound is wrong for these Kernels. [`speed-up-decode-attention-on-codes`](../archive/2026-11-24-speed-up-decode-attention-on-codes/design.md) had seen the f32 and code Kernels cost about the same per key and KV head before its last step halved the code Kernel's time. Reading fewer bytes pays only with a Kernel that is not held back elsewhere, which `q8_0` needs too.

## Migration Plan

`f32` stays the default. `bf16` and `q8_0` land behind the control, are qualified, then a default may be promoted per Provider. Rollback is the control set to `f32`; persisted KV snapshots (D09) carry their precision and are re-prefilled when incompatible.

### 7. q2_0 is lossy and stays opt-in

`q2_0` is 2.5 bits per value (12.8x smaller than f32). Its levels are `d * (c - 1)`, `c` in `0..=3`, the level set of the repository's `Q2_0` weight format, over 32-value blocks; the encoder picks `d` from `max|x| * {0.5, 0.625, ..., 1.0}` by least squared error per block, because no single fixed scale suits both bulk values and outliers. Measured on this repository's reference codecs (relative RMS error of the round trip, `kv_block_codec` tests):

| Sample | bf16 | q8_0 | q4_0 | q2_0 |
|---|---|---|---|---|
| Gaussian-like | 0.0017 | 0.0035 | 0.057 | 0.287 |
| With outlier channels (every 16th value x12) | 0.0016 | 0.010 | 0.196 | 0.367 |

These are reconstruction errors on synthetic data, not model quality. Even so, `q2_0` loses roughly a third of the signal's RMS, so it must not be a default for any Provider or profile. It is selectable per request, instance or environment (`MAGNETAR_KV_PRECISION=q2_0`) only, and each profile needs the campaigns of task group 4 (logit error, greedy agreement, perplexity proxy against f32) to pass before it is reported as validated.

## Open Questions

- Default after qualification: `bf16` (near-lossless) or `q8_0` (3.8x).
- Whether K and V defaults differ (`q8_0` K with `q4_0` V).
- `q4_0` scheme: symmetric blocks or asymmetric per-channel for K.
