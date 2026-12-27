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

Run 51401401563, one RTX 3060, the CUDA Provider of astorise/Magnetar-provider-CUDA#102, K and V in the same precision. Texts are pieces of this repository's prose and code; the logits and the perplexity are over the 128 tokens that follow each text, fed one at a time. f32 is the reference and ran once a text, so nothing here shows what a second f32 run repeats; on 144 other texts of 600 tokens it gave the same tokens and the same perplexity. No green run records this: the run once cited for it, 51367029693, concluded failure. The texts change with this repository: perplexities compare within one run only.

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
- **Half the bytes did not make a decode step faster with the Kernels of that run** (the staged ones changed this, see `q8_0` below): 0.97 to 1.01 times f32's speed on both checkpoints. The expectation under "Risks" that long contexts are bandwidth-bound is wrong for these Kernels. [`speed-up-decode-attention-on-codes`](../archive/2026-11-24-speed-up-decode-attention-on-codes/design.md) had seen the f32 and code Kernels cost about the same per key and KV head before its last step halved the code Kernel's time. Reading fewer bytes pays only with a Kernel that is not held back elsewhere, which `q8_0` needs too.

## Evidence: q8_0 on the CUDA Provider

Run 51425932391, one RTX 3060, the CUDA Provider of astorise/Magnetar-provider-CUDA#105 (`0a70b900`), K and V in the same precision, the same kind of texts as above. That Provider also has the staged decode attention of astorise/Magnetar-provider-CUDA#104, so its times per token replace the ones above. The run ended in error on its last case: Mistral 7B's second text of 16,384 tokens ran out of Device memory. The same case had passed with f32 and bf16 alone, so it is the third precision run between them that no longer fits; the cause is not established. The first text's results were not written. Its log holds the three Qwen 0.5B `q8_0` summaries of the table below, which match it, but no Mistral 7B `q8_0` summary: the Mistral 7B `q8_0` rows of the table could not be matched to that log and stand as recorded then. No passing run of this workflow records these pure `q8_0` figures; the passing runs with a `q8_0` value are 51541869853 (timings only) and 51553221643 (`bf16` K with `q8_0` V, not pure `q8_0`).

| Checkpoint | Texts | Texts with f32's 128 greedy tokens, bf16 / q8_0 | Perplexity change, bf16 / q8_0 | Mean abs logit error, bf16 / q8_0 |
|---|---|---|---|---|
| Mistral 7B `Q4_K_M` | 48 of 600 tokens | 34 / 28 | -0.040 / -0.012 % | 0.025 / 0.028 |
| | 8 of 4,096 | 8 / 7 | +0.152 / -0.040 % | 0.025 / 0.030 |
| Qwen2.5 0.5B `Q8_0` | 48 of 600 tokens | 18 / 3 | +0.005 / -0.847 % | 0.061 / 0.219 |
| | 8 of 4,096 | 3 / 0 | -0.004 / -2.836 % | 0.063 / 0.268 |
| | 2 of 16,384 | 2 / 0 | -0.082 / -2.331 % | 0.060 / 0.259 |

| Prompt | 4,096 tokens | 16,384 | 22,528 | 30,720 |
|---|---|---|---|---|
| Mistral 7B, time to first token, f32 / bf16 / q8_0 | 22.9 / 22.5 / 23.0 s | 101.5 / 95.3 / 101.8 s | out of memory / 134.7 / 146.8 s | not run / 190.1 / 212.7 s |
| Mistral 7B, time per token | 22.40 / 20.65 / 20.35 ms | 37.36 / 30.69 / 29.08 ms | out of memory / 35.75 / 33.38 ms | not run / 42.34 / 39.22 ms |
| Qwen2.5 0.5B, time to first token | 1.28 / 1.25 / 1.31 s | 6.56 / 5.88 / 6.66 s | 10.08 / 8.69 / 10.15 s | 15.54 / 12.92 / 15.64 s |
| Qwen2.5 0.5B, time per token | 4.69 / 4.48 / 4.52 ms | 8.19 / 7.54 / 7.50 ms | 9.92 / 9.07 / 8.93 ms | 12.10 / 10.83 / 10.82 ms |

What this says:

- **`q8_0` is an option for Mistral 7B and not for Qwen2.5 0.5B.** On the first it moves the perplexity by no more than 0.04 %. On the second it moves it by 2.8 and 2.3 % at 4,096 and 16,384 tokens, past the 2 % of an option. The change is a lower perplexity, but A3 bounds the distance to f32, not its sign, and no text of those lengths keeps f32's greedy tokens. The option holds per checkpoint, never for the precision alone.
- **It holds 3.8 times f32's history**: 68 KiB a token instead of 256 KiB for Mistral 7B.
- **It buys little speed over `bf16`**: a time per token 5 to 7 % lower on Mistral 7B from 16,384 tokens on, and within 2 % on Qwen2.5 0.5B. Its prefills take as long as f32's, up to 21 % longer than bf16's, because they expand the layer's history to f32 first.
- **Fewer bytes now make a decode step faster.** With the staged Kernels bf16 decodes 1.22 times as fast as f32 at 16,384 tokens on Mistral 7B and 1.09 times on Qwen2.5 0.5B. The earlier 0.97 to 1.01 was the old Kernel's limit, not the format's. (The runs of the next sections time these Kernels again, beside `bf16` K with `q8_0` V.)

## Note: how the Qwen2.5 texts were cut (2026-12-24)

Every Qwen2.5 campaign up to run 51541869853 ran before the GGUF loader read
`tokenizer.ggml.pre` (astorise/Magnetar-loader-GGUF#40). Its text was split by
GPT-2's pattern: 18 % more tokens on the quality corpus than Qwen's own rule
gives, and none of the 48 texts encoded as the checkpoint expects. Mistral 7B's
tokenizer was not affected.

The comparisons stand as comparisons: both precisions read the same ids. What
they say of Qwen2.5 on well-formed text was not established by those runs; the
last section's run does it. The byte and speed figures do not depend on the ids. The 48 texts are 512 tokens long from here on:
the shortest share of the corpus now holds 721, for the prompt and the 128
tokens that follow it.

## Evidence: K and V in their own precision

Run 51453753006, green, one RTX 3060, Qwen2.5 0.5B `Q8_0`, the CUDA Provider of astorise/Magnetar-provider-CUDA#108 (`1735189c`). These are the first numbers on the pinned corpus (`magnetar-quality-corpus` v1): its texts are not those of the two campaigns above, so neither are the values. The run declared no precision a default. `qualifies_production()` checks A3's own values for a default since astorise/Magnetar#517, merged after the run: it was not applied to these numbers, and no row would pass it, as each one changes the greedy tokens of some texts.

| K / V | Bytes a token | Perplexity change, 48 texts of 600 tokens | 8 of 4,096 | 2 of 16,384 | Texts of 600 tokens with f32's 128 greedy tokens | Largest logit error, 600 tokens | Time per token at 16,384 |
|---|---|---|---|---|---|---|---|
| f32 / f32 | 24,576 | - | - | - | - | - | 7.89 ms |
| bf16 / bf16 | 12,288 | +0.18 % | +0.13 % | -0.55 % | 15 | 1.5 | 7.31 ms |
| q8_0 / q8_0 | 6,528 | +2.03 % | +1.36 % | +0.62 % | 1 | 16.4 | 7.19 ms |
| q8_0 / f32 | 15,552 | +1.86 % | +1.10 % | +0.24 % | 2 | 16.8 | 9.51 ms |
| f32 / q8_0 | 15,552 | +0.04 % | +0.04 % | -0.18 % | 19 | 1.2 | 9.42 ms |
| q8_0 / bf16 | 9,408 | +2.04 % | +1.58 % | -0.36 % | 1 | 16.7 | 10.65 ms |
| bf16 / q8_0 | 9,408 | +0.09 % | -0.30 % | -0.71 % | 17 | 1.0 | 10.62 ms |

- **K carries the loss.** The three rows whose K is `q8_0` have a largest logit error above 16 and one or two texts with f32's tokens. The three others stay near 1, with 15 to 19 texts. `q8_0` in V alone costs no more than `bf16` in both. Why K suffers is not established; values far above the rest of their block of 32, which set its scale, would do it.
- **`bf16` K with `q8_0` V is the smallest pair that is an option at the three lengths**, 2.6 times under f32. `q8_0` in both, and `q8_0` K with `bf16` V, exceed the 2 % at 600 tokens.
- **A mixed pair was slow in that run**, by 45 % against `bf16` in both at 16,384 tokens. The Provider's staged Kernels read K and V in one precision; for any other pair it first expanded the compact stores to f32 at every step. A pair worth offering needs its own Kernels, which `bf16` K with `q8_0` V now has (below). The five others are still expanded.
- One small checkpoint: nothing here says that another one's K suffers as much. Mistral 7B's does not (above).

## Evidence: Kernels for bf16 K beside q8_0 V

Run 51541869853, green, one RTX 3060, the CUDA Provider of astorise/Magnetar-provider-CUDA#111 (`49323f84`), 64 tokens after one prompt a length. The pin is that change's merge, `331a122e`: since the measured commit its `kernels.cu` has not changed, and `decode_attention_kernel` picks the same Kernel for each of the pairs measured. Milliseconds per token:

| Checkpoint | Prompt | f32 | bf16 | q8_0 | bf16 / q8_0 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B `Q8_0` | 4,096 tokens | 4.82 | 4.57 | 4.58 | 4.60 |
| | 16,384 | 8.35 | 7.65 | 7.59 | 7.67 |
| Mistral 7B `Q4_K_M` | 4,096 | 22.58 | 20.78 | 20.41 | 20.27 |
| | 16,384 | 37.49 | 30.78 | 29.17 | 29.40 |

- **The pair no longer costs speed.** At 16,384 tokens it decodes within 1 % of `bf16` in both on Qwen2.5 0.5B, where it took 45 % longer, and in 4.5 % less time on Mistral 7B, for 1.3 times fewer bytes.
- **Its quality is the one measured above**: these Kernels give, bit for bit, what the f32 ones give on the same stored values. On Mistral 7B the pair's quality has not been measured.
- **Its prefill still goes through f32** (`attention_valued` expands the history of the layer it computes) and takes as long as f32's: 6.62 s against 5.86 s for `bf16` at 16,384 tokens on Qwen2.5 0.5B, 101.6 against 95.3 s on Mistral 7B.

## Evidence: bf16 K beside q4_0 V, and Qwen2.5 on its own tokens

Commits of the runs below, as GitHub records them: runs 51600952404 and 51656629202 ran the Magnetar branch `claude/measure-q4-0-decode` at `24a873a5`; run 51674657269 ran `claude/record-q4-0-kv` at `ed9ba8ce` (a merge of `main`, itself an ancestor of today's `main`). None was made on the head of `main` as it is today; a re-run on it is still open (issue #580, box 1).

Three runs on one RTX 3060. The first two use a CUDA Provider that reads a `q4_0` V in place beside a `bf16` K (`013e4d27`; its KV Kernels compile to the same code as those of `19ecf2cd`, the merge of astorise/Magnetar-provider-CUDA#124), the third `19ecf2cd` itself:

- Run 51600952404, green, Qwen2.5 0.5B `Q8_0`. The loader of that run splits text as the checkpoint asks (astorise/Magnetar-loader-GGUF#40). It is commit `dbeca0c1`, and the pinned `7009a5f0` is that pull request's merge: both have the same tree, `bb272cc8ec9c7bc8ad313ffd116814a75c939cb6`. These numbers replace the earlier ones of this checkpoint, whose texts were cut wrong.
- Run 51656629202, Mistral 7B `Q4_K_M`. It ended in error on its last case, the second text of 16,384 tokens: no Device memory was left at layer 31. The first text had passed, but its results are written with the second's. Everything below but its last case was measured before that.
- Run 51674657269, green, that last case with f32 and `bf16` K beside `q4_0` V alone.

All use `magnetar-quality-corpus` v1, and score the 128 tokens that follow each text.

| Checkpoint | K / V | Bytes a token | Perplexity change, 48 texts of 512 tokens | 8 of 4,096 | 2 of 16,384 | Texts with f32's 128 greedy tokens, same lengths | Mean abs logit error, 512 / 4,096 tokens |
|---|---|---|---|---|---|---|---|
| Qwen2.5 0.5B | bf16 / bf16 | 12,288 | -0.02 % | -0.16 % | +0.55 % | 28 of 48, 3 of 8, 1 of 2 | 0.061 / 0.062 |
| | q8_0 / q8_0 | 6,528 | +1.76 % | +2.10 % | +1.86 % | 9 of 48, 0 of 8, 0 of 2 | 0.192 / 0.235 |
| | bf16 / q8_0 | 9,408 | -0.04 % | +0.03 % | -0.43 % | 31 of 48, 2 of 8, 1 of 2 | 0.063 / 0.065 |
| | bf16 / q4_0 | 7,872 | +0.59 % | +1.14 % | +0.44 % | 8 of 48, 0 of 8, 0 of 2 | 0.164 / 0.169 |
| Mistral 7B | bf16 / q8_0 | 100,352 | +0.01 % | -0.02 % | not measured | 33 of 48, 5 of 8 | 0.025 / 0.025 |
| | bf16 / q4_0 | 83,968 | -0.07 % | -0.10 % | +0.22 % | 15 of 48, 0 of 8, 1 of 2 | 0.073 / 0.074 |

Milliseconds per token, 64 tokens after one prompt a length. Each row's figures are from the run in its Run column, all checked against that run's timing step (its log's KV gains table). Run 51656629202 is a failed run: its timing step passed, and it ended in error later, in its quality step.

| Checkpoint | Prompt | f32 | bf16 | q8_0 | bf16 / q8_0 | bf16 / q4_0 | Run |
|---|---|---|---|---|---|---|---|
| Qwen2.5 0.5B `Q8_0` | 4,096 tokens | 4.88 | 4.64 | 4.58 | 4.61 | 4.64 | 51600952404 |
| | 16,384 | 8.54 | 7.65 | 7.61 | 7.89 | 7.70 | 51600952404 |
| Mistral 7B `Q4_K_M` | 4,096 | 22.63 | not run | not run | 20.25 | 20.49 | 51656629202 |
| | 16,384 | 37.45 | not run | not run | 29.51 | 29.10 | 51656629202 |

- **`bf16` K with `q4_0` V is an option on both checkpoints**, within A3's 2 % at every length measured, for 3.12 times fewer bytes than f32. That verdict rests on the perplexity alone, and the 16,384-token one on two texts: run 51674657269's log reads "2 texts of 16384 tokens" (texts 1 and 2 of 2), so the +0.22 % is the change over those two texts only.
- **It changes the output far more often than a `q8_0` V.** Most texts leave f32's greedy tokens within the 128, and all 8 of 4,096 tokens do, on both checkpoints. Its mean logit error is 2.6 times that of a `q8_0` V on Qwen2.5 0.5B and 2.9 to 3 times on Mistral 7B. `f32` stays the default: no compact precision keeps the greedy tokens of every text.
- **On Mistral 7B's two texts of 16,384 tokens** (run 51674657269), one keeps f32's 128 greedy tokens and the other leaves them at the 58th; the mean absolute logit error over those two texts is 0.064. In the same run the median time per token is 29.50 ms against 37.67 for f32, 22 % less.
- **Against `bf16` in both**, it takes as long a token on Qwen2.5 0.5B, in one run. On Mistral 7B `bf16` was not in these runs: run 51541869853 gives it 30.78 ms at 16,384 tokens against 29.10 in run 51656629202, on another build: nothing says the pair is slower, and the gain is not established.
- **It is no faster than `bf16` K with `q8_0` V**, within 3 % either way. What it buys is memory: 1.2 times fewer bytes.
- **On Qwen2.5 0.5B the bits still matter more in K than in V.** `bf16` K with a 4-bit V costs less perplexity than `q8_0` in both, which exceeds the 2 % at 4,096 tokens and stays no option.
- **On its own tokens, Qwen2.5 0.5B gives the same verdicts as before**: `bf16`, and `bf16` K with `q8_0` V, are options; `q8_0` in both is not.
- **Its prefill goes through f32**, like `q8_0`'s, and takes as long as f32's: 6.6 s at 16,384 tokens on Qwen2.5 0.5B, 101.6 s on Mistral 7B.
- **The memory error is the one of run 51425932391**: the same case, in a run of three precisions too. With f32 and `bf16` alone it had passed. The case passed again with f32 and `bf16` K beside `q4_0` V alone (run 51674657269). The log does not name the precision that failed. The Device's allocation pool then had 10.5 GiB in use, where the weights and the largest history, f32's, take about 8.1, and no KV store was kept between runs (`MAGNETAR_KV_POOL_BYTES=0`). What holds the rest is not established.

## Test coverage of the q4_0 V decode (issue #580, box 6)

Checked at the pin of astorise/Magnetar-provider-CUDA in `repositories.lock` (`b00dbe33`), by reading its source only; nothing was run, and no GPU is present in the checking environment.

- The decode that reads a `q4_0` V is the bfloat16 K beside `q4_0` V path: `kernels.rs` dispatches `(Bf16, Q4_0)` to `bf16_q4_attention_kernel` (around line 450), with the `attention_split_*_bf16_q4_kernel` Kernels of `kernels.cu` (lines 3097 and 3367 to 3370).
- `attention_over_compact_kv_stores_equals_f32_attention_and_matches_the_cpu` (`src/tests_conformance.rs:2857`) runs decode and prefill cases for the pair `[Bf16, Q4_0]` (`COMPACT_PAIRS`, lines 2433 to 2438). It requires bit equality with f32 attention over the rounded values, and `assert_close` with the Reference CPU attention over the values the shared codec stores (`stored_rows`). A decode that reads the `q4_0` V wrongly would differ from both, so this is the test that should fail on that breakage. The coverage gate at line 3049 requires at least 22 cases for each pair beyond bf16/bf16.
- `other_reads_of_compact_kv_stores_equal_their_f32_values` (`src/tests_conformance.rs:3159`) compares attention over `q4_0` stores with attention over their `expand_kv` output, bit for bit. Both sides are Kernels, so it catches a disagreement between the attention decode and the expansion Kernel, not a fault they share.
- `a_block_kv_store_holds_the_shared_codecs_blocks` (`src/tests_conformance.rs:2681`, `check_block_kv_store(Q4_0, ..)`) checks the bytes `kv-write` stores against the shared codec. It is a write check, not a decode check.
- Magnetar: `q4_0_is_the_gguf_block_and_reads_back_within_one_step` (`magnetar-provider-api/src/kv_block_codec/tests.rs:118`) tests the shared CPU codec's decode, which the CUDA tests use as their oracle. It runs no CUDA Kernel, so it does not show that the Kernel decodes correctly.
- Limit: the CUDA tests above return with a silent `None` when no device opens (`kernels_or_skip`, `src/tests_conformance.rs:106` to 120; `chain_fixture_or_skip`, `src/tests_hardware_hot_path.rs:56` to 60). Neither checks `MAGNETAR_REQUIRE_CUDA`, which only `a_required_device_opens_and_its_kernels_load` (`src/tests.rs:15` to 25) reads. On a CPU-only CI these tests prove nothing. Whether the GPU runner runs them at this pin was not checked.
- Not shown: no mutation of the q4_0 V decode was run, so "fails when the decode is broken" is read from the assertions, not observed. Box 6 stays unticked.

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
- Whether K and V defaults differ. On Qwen2.5 0.5B it is K that needs the bits, so `bf16` K with `q8_0` or `q4_0` V rather than `q8_0` K with `q4_0` V.
- `q4_0` scheme: symmetric blocks or asymmetric per-channel for K.
