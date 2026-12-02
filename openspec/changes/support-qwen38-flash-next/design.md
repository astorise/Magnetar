## Context

### Target model

Qwen3.8-Flash-Next is published as Hugging Face `model_type` `qwen4_exp` under the qwen-community-1.0 license. It has 180B parameters: 125B in the transformer and 51B in an n-gram embedding table. About 6B are active per token.

| Part | Geometry |
| --- | --- |
| Layers | 48: three Gated DeltaNet (GDN, `linear_attention`) then one QSA (`full_attention`), repeated 12 times; hidden 2560 |
| GDN mixer | 16 key heads, 48 value heads, head dim 128, depthwise convolution kernel 4 |
| QSA attention | 24 query heads, 2 KV heads, head dim 256, partial rotary 0.25, interleaved M-RoPE sections [11, 11, 10], rope theta 1e7 |
| QSA indexer | 4 heads, 1 KV head, dim 128, token budget 2048, compression ratio 4 |
| MoE | 512 experts, top-10, plus a gated shared expert; expert intermediate 640 |
| Gated residual | 4 residual streams (`hc_count`), low-rank 320 |
| N-gram PLE | n-gram size 3, base 20M rows, 8 heads per n-gram, 128 shards, dim 2560, added at layer 2 (weights under `layers.1.ple.*`) |
| Other | vocabulary 248,320; one MTP layer; a vision tower (out of scope) |

The experts hold about 120.8B parameters: 242 GB in BF16, ~68 GB at 4.5 bits per weight, ~38 GB at 2.5 bits. The always-active part is about 4.2B parameters. The n-gram table has 51B parameters, read sparsely: a few rows per token.

### Reference: Strata on the GPU runner

Run 45446491115 on `arc-gpu-magnetar` (2 × RTX 3060 12 GB, i7-7700, 31 GB RAM, NVMe) used Strata d46f5f2 and ISTA-DASLab IQ2_XS (39.2 GB model, 28.8 GB n-gram table). Context was 8192 with an int8 KV cache.

How Strata placed the model:
- Layers are split across both GPUs.
- Experts are rewritten once into a 33 GiB file and mapped from the SSD. The page cache holds about 24 GB; the process itself uses 7–9 GB.
- The GPU expert cache holds 6,483 of 24,576 experts in 8.57 GiB, with 87–98 % hits once warm.
- The n-gram table stays on the SSD.

Results, as median and range, with no drafting:

| Measure | Result |
| --- | --- |
| Decode | 23.3 tokens/s (16.1–34.1) |
| TTFT, ~46-token prompt | 1.15 s |
| Prefill, 4,019 tokens | 353 tokens/s |

With DFlash2 drafting, decode reaches 38.3 tokens/s. The no-drafting column is Magnetar's target; `benchmark/README.md` has the details.

### What Magnetar already has

- **Graph contract.** `TensorEdge.recurrent_state` carries `GraphRecurrentStateMetadata {resource_id, layer, slot, behavior: Input|Output, compatibility_key}`. `ExecutionGraph::recurrent_state_bindings()` validates exactly one consumed input and one produced output per slot, with the same shape. The Runtime checks that prefill, decode and segment graphs agree on schemas (`validate_recurrent_graph_pair`, `validate_segment_recurrent_scope`).
- **WIT 1.11.0.** `recurrent-resource(layer, slot, shape)`, `recurrent-input(resource-id)` (a new sequence starts from zeros) and `recurrent-output(resource-id, edge-id)` (commit with the accepted token, atomically with KV; a failure preserves the previous generation).
- **Operator.** `gated-delta-mixer` takes 13 inputs and produces 3 outputs: the activation, the next convolution state and the next recurrent state. It has f32 Reference semantics in magnetar-provider-api, checked against Transformers fixtures (synthetic tensors, and real Qwen3.5-0.8B-Base first-mixer weights). The first-native dispatcher already runs it, with state passed as ordinary tensors.
- **Refusals.** `plan_execution_graph`, `prepared_plans.rs` and `execute_first_native_graph_nodes` all refuse any graph with a recurrent edge.
- **Reused pieces.** MoE routing and experts (`execute-and-cache-moe-experts`), packed i-quants (IQ2/IQ3), layer segments across two GPUs, and budgeted weight residency (`operate-budgeted-weight-residency`, `enforce-local-multigpu-and-expert-placement`).

## Goals / Non-Goals

**Goals**
- Lot 1: recurrent graphs run in the first-native Runtime with the WIT semantics, on Reference CPU, cpu-native and CUDA.
- Lot 2: Qwen3.5-0.8B-Base (Apache-2.0) generates the same greedy tokens as Transformers. It is the dense, small proof of the GDN hybrid.
- Lots 3–6: Qwen3.8-Flash-Next runs on `arc-gpu-magnetar` within reach of Strata's no-drafting numbers.

**Non-Goals**
- The vision tower and multimodal input.
- Continuous batching, prefix reuse and speculative verification for recurrent graphs before their own lots. Until then they are refused or bypassed explicitly.
- BF16 checkpoints of the full model on the runner: 242 GB of experts do not fit.

## Decisions

### D1. Recurrent state is a session resource committed with KV

The state belongs to the step's KV cache. `KvCache` holds, per graph resource id, the committed value and the value pending in the current attempt (`RecurrentStateResourceBinding`: resource, allocation, shape, compatibility key), admitted under the session's memory owner.

**Execution**
- The executor binds each input edge to the pending value, else the committed value, else a zero tensor of the layout's shape. A caller-supplied state input is refused.
- After a successful step, each output edge's value is copied under an attempt-unique resource and becomes the pending value, replacing (and releasing) the previous one. A failed step stages nothing.
- `KvUpdateTransaction::commit` adopts the pending values once every KV layer is promoted and releases the values they replace.
- Discarding the attempt's pending KV releases its pending state. Releasing the request's state, or the cache, releases everything.

Rejected alternative: copy the output over the input in place. A failed or partial step would then corrupt the only copy of the state, which the WIT forbids.

### D2. Passes, padding and commit

- Passes of one attempt (a prefill run in several exact-length passes) read the attempt's pending state.
- The state is committed with the accepted token, as KV is, so the first decode step reads the prefill's state.
- Prefill buckets and the chunk graph right-pad the prompt. Padding rows would advance the state, so a model whose graphs carry recurrent state prefills at the prompt's exact length: buckets and chunking are turned off for it.
- Layer segments do not commit through the KV transaction; they refuse recurrent graphs until segment commits carry the state. Each slot would then stay on its segment's device; the scope check already exists.

### D3. Explicit refusals until each feature has its lot

A graph with recurrent bindings:
- is not captured for step replay, in prefill or decode. The trace (`MAGNETAR_STEP_CAPTURE_TRACE=1`) gives the reason, until replay alternates paired committed/pending buffers (lot 1b).
- does not reuse a prefix: state cannot be rebuilt from a KV prefix. The first-native engine has no cross-request prefix reuse yet; when it lands, it bypasses recurrent models with an observation.
- is refused by continuous batching and speculative verification, which the first-native engine does not run yet either.

No path silently runs with stale or shared state.

### D4. Kernels

- The Reference CPU semantics remain the oracle.
- cpu-native gets a decode form (one token: update the recurrent state, read the output) and a chunked prefill form.
- CUDA gets the same two forms: the decode form is one block per value head, the prefill form is a chunked scan.
- Both are qualified against the Reference within tolerance, including state outputs, before any advertisement.

### D5. Qwen3.5 graph in the Qwen Component

- The Component recognizes the Qwen3.5 text configuration (`layer_types`, `linear_*` geometry, gated full attention with partial rotary).
- It emits, per layer, either a `gated-delta-mixer` node with two recurrent slots (`conv`, `delta`) or a gated attention block with KV.
- Operators missing from the catalog for the attention block are added additively with Reference semantics. Norm and gate formulas are copied from the pinned Transformers source, not assumed.

### D6. Flash-Next blocks (lots 3–6)

- QSA, the four-stream gated residual and the n-gram PLE are new portable operators. Their semantics come from the pinned upstream modeling source of D7 and are checked against fixtures generated from it, as for Qwen3.5.
- The n-gram table is a disk-resident weight. The residency manager reads only the hashed rows each step needs; it is never fully admitted.
- Experts reuse the MoE operator and are placed by the residency policy:
  - mapped or in RAM;
  - an adaptive GPU cache sized to free VRAM;
  - misses computed by the CPU Provider in place, rather than uploaded.

### D8. The n-gram table is read by row and never admitted (task 4.4)

Choices here follow performance: a decode step must not wait on the disk.

**What the code does today.** Three things stop a table of about 320 million rows from running:
- Model Loading reads each tensor whole into a `HostTensor` (`stream_stage_tensor`) and stages it as a Provider resource. Peak host memory is one tensor, which for this table is over 100 GB in `f32`.
- `ngram-embedding` takes the table as a dense input, and its Reference semantics cap every tensor at 67,108,864 elements.
- The payload source is only borrowed (`&dyn ProductionArtifactPayloadSource`) during the load, so nothing could read a row later.

**What a step costs.** Every layer with an n-gram embedding reads `heads` rows per token, `(ngram_size - 1) * heads_per_ngram`: 16 to 48. The real model has one such layer (D7), so a decode token reads 16 to 48 random rows of a few hundred bytes, and a prefill chunk `chunk * heads`; a model with tens of such layers would read up to about 1,700. The Strata reference decodes at 23 tokens/s, 43 ms per token, so the lookup has to hide behind compute. Measured on this development VM's virtual disk with a 1 GiB file of 256-byte rows (indicative only: a real NVMe is faster, the ranking is what matters), cold cache, 1,728 rows:

| Access | Time |
|---|---|
| `pread` one row at a time | 158 ms |
| `pread` on 16 threads | 77 ms |
| `mmap`, page faults one at a time | 238 ms |
| `mmap`, one `madvise(WILLNEED)` per row, then read | **13 ms** |
| any of them, warm (page cache) | 0.2 to 1 ms |

A batched `WILLNEED` queues every read at once, so the kernel keeps the device's queue full without any threads of ours; it is 6 times faster than the best threaded `pread` and 18 times faster than faulting page by page. Hot n-grams stay in the page cache, which makes a Runtime row cache pointless until a measurement says otherwise.

**Measured through the whole stack** (`an_ngram_table_read_by_row_is_measured_against_one_staged_whole`; the tiny model, 18 prompt tokens and 11 decoded, unoptimized build, 16 heads of 32 values, tables of 245 MB and 820 MB made by `make_tiny_qwen4_exp.py ... big`; every run matches `transformers`):

| Table | Provider | Decode, mean per token | Load of the model (Runtime) |
|---|---|---|---|
| 245 MB read by row, page cache dropped after the loader read the bundle | Reference CPU / optimized CPU | 24 ms / 19 ms | 24 ms |
| 245 MB read by row, warm | same | 28 ms / 21 ms | 26 to 32 ms |
| 245 MB staged whole | same | **704 ms / 520 ms** | 1.3 to 1.5 s |
| 820 MB read by row, cold / warm | same | 22 ms / 20 ms (cold), 32 ms / 19 ms (warm) | 24 to 27 ms |
| 820 MB staged whole | not possible: the operator refuses a table of more than 67 million elements | | |

Reading by row is 27 to 29 times faster per decoded token than staging the table, even for a table that fits: the dense operator takes the whole table as an input at every step and checks every element finite, work that grows with the table and not with the rows a step reads. It is the only way to run the full-size table at all. A cold page cache is not measurable at 16 rows a token: the difference between cold and warm is within the noise (a few milliseconds either way), as the micro-benchmark above predicts (16 rows at about 0.1 ms each, with the hint issued a step ahead). The prefetch is therefore cheap insurance, not what makes the difference: it matters for a prefill chunk or a model with many such layers.

**What the measurement also showed: the full read at ingestion.** The loader hashes every tensor while it reads the bundle (a shard's digest and each tensor's, in 64 KiB blocks, so memory stays bounded): 6 s for 245 MB and 19 s for 820 MB in an unoptimized build, by far the larger part of loading and nothing to do with how the Runtime reads the table. That build hashes at about 43 MB/s. Measured with a release build on the same VM, SHA-256 runs at about 1 GB/s on one core and 2.2 GB/s on four from a cold cache (3.8 GB/s warm): 820 MB is under a second, and a table of about 100 GB is on the order of a minute and a half on one core.

**Decision (task 4.4, last item): the digest stays whole, and the shards are read side by side.**
- *Whole, because it is the trust anchor.* The Runtime evaluates a bundle's digest before it materializes anything, and a table mapped for rows cannot be checked again row by row, so ingestion is its only check. Hashing a table lazily would trust bytes not yet seen; sampling would let a changed byte pass. Neither is worth a saving that parallelism gives without the risk.
- *Side by side.* `parse_shards` (Magnetar-loader-HuggingFace#33) hands each shard to one of at most `available_parallelism` threads, dynamically (an atomic index, so a long shard does not hold up the others), and returns the results in shard order, so the first error a caller meets is the first bad shard's whichever thread finished first. A checkpoint of one file is one sequential pass (a SHA-256 is one stream of bytes) and gains nothing; a sharded one, which a table of this size is, reads and hashes its shards in parallel.
- *Nothing is hashed twice.* Mapping a stacked table checks no digest (a derived tensor declares none), so the one pass at ingestion is the only one for the table. A plain tensor that declares a digest is hashed again when it is mapped, in 1 MiB blocks; that is the one case of a second read, and it is a tensor stored whole, not a sharded table.

**Options.**
- *A. A row-addressed resource in every Provider* (a new `TensorValue` or resource kind). Rejected: the largest blast radius for a weight read a few dozen times per token, and each Provider would reimplement the I/O.
- *B. A Runtime-side gather over a memory-mapped table (chosen).* The table stays in its artifact. The Runtime keeps a `RowTable` per Model Instance and uploads nothing.
- *C. Prefetching the whole table into RAM.* Rejected: it does not fit.

**Design.**
- *Mapped access.* The payload source gains `map_payload`, returning a `MappedPayload`: a read-only mapping of a tensor's bytes that the *source* owns (the Runtime sees no path, handle or pointer, and has no `unsafe`; the one `unsafe`, `memmap2`'s mapping, stays in the loader). `Ok(None)` means the source cannot map, and the table is staged whole as before. A table made of several shards (`stack_ngram_shards`) is one mapping to the Runtime: the loader concatenates its shards' mappings. A row is read by copying its bytes out of the mapping and converting them to `f32`; there is no intermediate buffer.
- *One prefetch per step.* When a step starts, its token ids are a host input and the layers' context states are bound (zeros on a new sequence, else the pending or committed state). The executor computes the row ids of every layer's `ngram-embedding` from them (`NgramEmbedding::row_ids`, the operator's own shared hash, so there is one definition) and hints all of them at once, sorted and merged by page, before the first node runs. The reads then overlap the compute of the layers before the first embedding, and each node finds its rows resident. Every layer's context is the same `ngram_size - 1` tokens, so the executor reads one layer's state, not each: from the host input when it is the new sequence's zeros, else one download of a few values, once per step. That download is a synchronization only on a Provider that keeps state on a Device, and then it costs next to nothing: the step starts after the previous step's logits were read for sampling, so the stream is idle. (Deriving the context from the committed token history would avoid even that, at the price of threading the history through every call that executes a graph: a prefill, a chunk, a decode and a replay. The read is kept until a Device Provider runs this model and a measurement says otherwise.) A step whose ids are not a host input (a captured replay's resident input) cannot name its rows: it runs per node.
- *Gathered form.* `ngram-embedding` gets an optional boolean attribute `gathered_rows`. When set, its third input is the rows already read, `[T * heads, head_dim]` in (token, head) order, and the operator does no lookup: it reshapes them to `[T, heads * head_dim]` and computes the next context as before. The Kernel feature `ngram-embedding-gathered-rows` is required only then. The result is byte-for-byte the dense form's, since no arithmetic touches the rows; a test checks that the rows the executor names are the rows the dense operator reads.
- *Dispatch.* At a node that reads a row table the executor reads its rows (`RowTable::read_rows`) as the node's third input and dispatches the node with `gathered_rows` set on a copy of the node; the prepared plan and the graph are those of the dense node. A Provider that does not advertise the feature rejects the node at dispatch. A node whose table is staged runs unchanged: the dense step is the default and nothing about it moves.
- *Head sizes.* A head's row count is its place in a sequence of consecutive primes above `vocab_base`, shared by every layer: layer `L`'s heads are the `L * heads + 1`-th to the `(L + 1) * heads`-th. The sequence is kept as far as it was asked for. Finding each head's prime by trial division from the base cost a layer's whole step and grew with its index (tens of milliseconds a layer at 10 million, so seconds per token over tens of layers), for the dense operator as well.
- *Loading.* The Runtime derives the row-addressed set from the architecture (`layers.{L}.ple.table` of each layer that declares an n-gram embedding) and `stream_stage_tensor` registers those instead of staging them. Because the source that maps owns its file, the Runtime keeps only the `RowTable` on the instance (no `Arc` of the source). The source verifies the table's digest while streaming it once in bounded chunks when it maps, so the integrity check keeps its guarantee without holding the table. A table counts in the residency budget as mapped bytes, never as resident weight.
- *Prefill.* A chunk reads `chunk * heads` rows per layer; sorting by offset merges adjacent pages and the chunk size bounds the gather buffer. A read that fails fails the step, with nothing partially written.

**Out of scope.** The GGUF export keeps its n-gram table in a separate file (task 5.1) and gets its own segments. CUDA does not advertise `ngram-embedding` at all yet; the gathered form needs only the host read and a small upload (a few hundred KiB per step), so it adds nothing to that gap.

**Tests.** The `ple` bundle matches `transformers` with its table row-addressed. The model instance holds no resource for the table. A step reads at most `T * heads` rows per layer and none of the rest. The dense and gathered forms agree, and a table larger than the operator's element cap runs through the gathered form.

### D7. The pinned `qwen4_exp` source and what it defines

The reference is Transformers' own `models/qwen4_exp` (Apache-2.0, "Copyright 2026 The Qwen Team and The HuggingFace Inc. team"), not Strata's engine. Transformers 5.23.0 and 5.24.1 both ship it. The executable reference is the installed 5.23.0:

| File (5.23.0) | SHA-256 |
| --- | --- |
| `modular_qwen4_exp.py` | `a5350d43d3bd8169c566200ad7efc87580d39da0371eeaf3b3e14e6f9696dde2` |
| `modeling_qwen4_exp.py` | `6bba060180c7f3c9d4d208941bbc2dfffb8933698ca332ef86179ce72355b3c0` |
| `configuration_qwen4_exp.py` | `8dfb0ef09612a7eea896672798d9a3e735b1d00e0caf935072d2cffe5afce9ab` |

5.24.1 (wheel `505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f`) differs only in the cache argument's name (`past_key_values` → `cache`), the model output classes and imports; its numerics are the same. The model card names no modeling file and the checkpoint's `config.json` is not read here, so tensor names and configuration values come from the loader's own tests (lot 5), not from this table.

What the source defines, as Magnetar must reproduce it:

- **Residual streams.** The embedding is repeated `hc_count` times along the feature axis, so the residual is `[T, hc_count * hidden]`. A decoder layer has no input or post-attention norm. Each block (mixer or attention, then MoE) is wrapped as:
  1. `GatedResidual(h)` gives `mixed [T, hidden]`, `h` itself, and `injection [T, hc_count]`;
  2. the block runs on `mixed`;
  3. `h' = h + block_out[:, None, :] * injection[:, :, None]` (flattened back to `[T, hc_count * hidden]`).

  `GatedResidual` is: `n = grouped_rmsnorm(h)` (groups of `hidden`, the weight `[hc_count * hidden]` as `1 + w`); `m = sigmoid(up(silu(down(n) / hc_count)))`, `[T, hc_count, hidden]`; `mixed = mean over streams of (m * n)`; `injection = 2 * sigmoid(inject(n) / hc_count)`. The final `hyper_connection_mixer` is the same without `injection`, and its output feeds the LM head directly (there is no final norm).
- **Per-layer embedding (PLE).** Only on a linear-attention layer (layer 2 in the real model). Before the layer's first `GatedResidual`, `h += PLE(h, token_ids)`: the n-gram embedding `e` (`ple_embed_dim`) feeds `key = grouped_rmsnorm(key_proj(e))` per stream and `value = value_proj(e)`; `gate = sum(key * grouped_rmsnorm(h)) / sqrt(hidden)`, then `signed_sqrt`, `sigmoid`; `gated = sigmoid(gate) * value`; the output is `gated + silu(depthwise_conv1d(grouped_rmsnorm(gated)))`, with kernel `ple_conv_kernel_size` and dilation `ngram_size`, so it keeps `(kernel - 1) * ngram_size` past columns of state.
- **N-gram ids.** Per layer and head: `ids = remainder(xor_k(shifted_token_k * multiplier_k), head_vocab_size) + head_offset`. The multipliers come from splitmix64 and the seed; head vocabulary sizes are consecutive primes above `ngram_vocab_size_base`. Tokens shift right within an EOS-delimited segment, and the two previous token ids are state, like a convolution state.
- **QSA.** An `indexed_attention` layer is the Qwen3.5 gated attention (per-head q/k norms, partial rotary, `[query | gate]` projection) plus an indexer. For each query the indexer takes the visible keys, groups complete blocks of `indexer_compress_ratio` tokens, and averages the raw index keys per block, normalizes them, and rotates them at the block's first position. The block's score is `sum over indexer heads of relu(q · k) / sqrt(index_dim)`. The `indexer_budget / ratio` best blocks are kept, every token of those blocks plus the incomplete tail block is attended, and the result masks ordinary causal attention. The indexer's raw keys `[T, index_dim]` are an extra cache per layer.
- **Dense equivalence.** With `budget = 2048` and `ratio = 4`, a query that sees at most `budget + ratio - 1 = 2051` tokens keeps every block, so QSA equals dense causal attention. Only longer contexts select.
- **MoE.** Qwen3-Next's router (softmax, top-k, `norm_topk_prob`) with a shared expert; the router normalization is checked against the existing operator in lot 3.5.
- **Linear attention.** The Qwen3.5 gated-delta mixer, with the output gate's activation `output_gate_type` (`silu` or `sigmoid`).

### D9. The ISTA-DASLab GGUF export, as its headers declare it

Read on 2026-11-26 with `tools/gguf_inventory.py`, from the first 48 MiB of each file by HTTP range (no download of the 68 GB): `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` at revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09`, pack `IQ2_XS`, two files.

**Two files.** `...-00001-of-00002.gguf` (39.2 GB) holds 1,223 tensors and all the metadata. `...-00002-of-00002.gguf` (28.8 GB, the same bytes for every pack) holds one tensor, `per_layer_token_embd.weight`, type `IQ4_NL`, `ne = [160, 320001536]`: the n-gram table, 320,001,536 rows of 160 values, each row 5 blocks of 18 bytes (90 bytes). Both carry `split.no`, `split.count` 2 and `split.tensors.count` 1224; the loader reads `model.gguf` alone today.

**Metadata** (architecture `qwen4exp`, `general.file_type` 20, alignment the default 32): `block_count` 48, `embedding_length` 2560, `attention.head_count` 24, `head_count_kv` 2, `key_length` and `value_length` 256, `rope.freq_base` 1e7, `rope.dimension_count` 64 with `rope.dimension_sections` [11, 11, 10, 0], `layer_norm_rms_epsilon` 1e-6, `full_attention_interval` 4, `expert_count` 512, `expert_used_count` 10, `expert_feed_forward_length` and `expert_shared_feed_forward_length` 640, `ssm.conv_kernel` 4, `ssm.state_size` 128, `ssm.group_count` 16, `ssm.time_step_rank` 48, `ssm.inner_size` 6144, `hyper_connection.count` 4 and `low_rank` 320, `attention.indexer.head_count` 4, `indexer.key_length` 128, `indexer.top_k` 2048, `attention.compress_ratios` (48 values: 4 on every fourth layer from the fourth, 0 elsewhere), `ple.layers` [1], `ple.ngram_size` 3, `ple.heads_per_ngram` 8, `ple.conv_kernel` 4, `ple.eos_token_id` 248044, `embedding_length_per_layer_input` 160, and the three hash arrays the Hugging Face loader leaves out because the operator derives them: `ple.layer_multipliers` [23703573157769, 20109073645365, 8052911324071], `ple.head_offsets` and `ple.head_vocab_sizes` (16 heads: 20000003, 20000023, 20000033, 20000047, 20000059, ..., consecutive primes above 20,000,000; offsets are their running sums). The tokenizer is `gpt2` with the `qwen35` pre-tokenizer; the chat template is embedded.

**Tensors** (names are llama.cpp's; `ne[0]` is the input width):
- Always: `token_embd.weight` and `output.weight` (`IQ4_XS`, [2560, 248320]), `output_hc_{down [10240, 320], up [320, 10240]}` (BF16) and `output_hc_norm` (F32, 10240).
- Every block: `hc_{attn,ffn}_{down,up,inject,norm}` (the gated residual: down/up BF16 [10240, 320] / [320, 10240], inject BF16 [10240, 4], norm F32); the MoE `ffn_gate_inp` (router, BF16 [2560, 512]), `ffn_{gate,up}_exps` ([2560, 640, 512]) and `ffn_down_exps` ([640, 2560, 512]), the shared expert `ffn_{gate,up,down}_shexp` and `ffn_gate_inp_shexp` (BF16 [2560]).
- 36 gated-delta blocks: `attn_qkv` ([2560, 10240]: queries and keys 2 x 2048, values 6144), `attn_gate` ([2560, 6144], the output gate), `ssm_conv1d` (F32 [4, 10240]), `ssm_a`, `ssm_dt.bias` (F32 [48]), `ssm_alpha`, `ssm_beta` (BF16 [2560, 48]), `ssm_norm` (F32 [128]), `ssm_out` ([6144, 2560]).
- 12 attention blocks (3, 7, ..., 47): `attn_q` ([2560, 12288]: 24 heads of 256, queries and gate), `attn_k`, `attn_v` ([2560, 512]), `attn_output` ([6144, 2560]), `attn_q_norm`, `attn_k_norm` (F32 [256]), and the indexer: `indexer.q_proj` ([2560, 512]), `indexer.k_proj` ([2560, 128]) (BF16), `indexer.q_norm`, `indexer.k_norm` (F32 [128]).
- Block 1 only: the PLE: `ple_key` (BF16 [2560, 10240]), `ple_value` (BF16 [2560, 2560]), `ple_conv1d` (F16 [4, 10240]), `ple_norm_{key,query,conv}` (F32 [10240]).

**Types** (this answers the first open question). `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ2_S` and `IQ2_XXS` are Magnetar formats already. Two are not: `IQ1_M` (gate and up experts of 3 of the 48 layers: 6 tensors, 1.10 GB) and **type id 42, Strata's `Q2_0`** (every `ffn_down_exps` and 5 shared-expert down projections: 53 tensors, 11.33 GB, not in llama.cpp): 64 values in 18 bytes, an `f16` scale `d` then 16 bytes of 2-bit codes, value `j` in byte `j / 4` at bit `2 * (j % 4)`, meaning `(code - 1) * d` (Strata's `engine/src/split/src/gguf.cpp` and `tensor_convert.hpp`, MIT). The routed experts' gate and up are `IQ2_S` (34 layers), `IQ2_XXS` (11) and `IQ1_M` (3): non-uniform, per layer. Bytes by type sum to 39.21 GB, the file's size less its header.

**The n-gram hash is the one Magnetar derives.** The 16 `ple.head_vocab_sizes` are the first 16 primes above 20,000,000 (the ones `NgramPle::head_vocab_sizes` returns for PLE layer 0, `ple.layers` = [1] being the first PLE layer), the `ple.head_offsets` their running sums, and the table has 320,001,536 rows, the 320,001,446 those primes add up to, padded by 90 to a multiple of 512. The three `ple.layer_multipliers` are exactly `NgramPle::multipliers` for seed 1234 (the Hugging Face loader's default), PLE layer index 0 and a vocabulary of 248,320 (found by searching vocabulary sizes from 240,000 to 262,144: only 248,320 reproduces all three). So the GGUF export and the Hugging Face configuration index the same rows, and the operator needs nothing from the three arrays: the GGUF loader reads them only to check them against its derivation and refuses a file that disagrees.

**Conventions the data shows** (F32 tensors read by range from block 0, 3 and the output): `ssm_a` is negative everywhere (-158.0 to -0.03): it is `-exp(A_log)`, as llama.cpp's Qwen3-Next export stores it, and Strata's kernel uses it as is (`g = softplus(a + dt_bias) * ssm_a`); the canonical `a_log` is `ln(-ssm_a)`. The norm weights are the *effective* multipliers (`attn_q_norm` 0.65 to 1.59, mean 1.28; Strata multiplies by them with no offset): where the Component applies its `norm_weight_offset` of 1, the loader subtracts it. `ssm_norm` (mean 0.97) is a plain weight, the one RMSNorm the Component does not offset. The `hc_*_norm` (mean 0.94, some values negative), the n-gram embedding's `ple_norm_*` and the indexer's norms are effective multipliers like `attn_q_norm`: Strata's graph applies every one of them as a plain multiplication, and the Component adds its offset to all of them (the residual streams' `gated-residual` nodes, `ngram-ple`, the per-head query and key norms and the indexer's `qsa-select`), so the loader subtracts 1 from each (`qwen4exp_values.rs`). This corrects an earlier reading of the `hc_*_norm` as plain weights.

The fused `attn_q` needs no conversion: Strata reads it as, per head, the query then the gate (`ggml_view_3d` with a stride of twice the head width), which is the Hugging Face order the Component's `q_proj` of width `2 * q_dim` already has.

**The value heads are tiled.** llama.cpp's converter (Strata's `strata-gguf-py/converter/conversion/qwen.py`, `_reorder_v_heads`) reorders the value heads of the linear-attention layers from the Hugging Face order, where consecutive heads share a key head (heads `3k .. 3k + 2` read key head `k`), to a tiled one, where head `v` reads key head `v % 16`. It does so in every per-head tensor: the V rows of `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`, the V channels of `ssm_conv1d` and the **columns** of `ssm_out`. Strata's kernels repeat the key heads in that tiled way. The columns of `ssm_out` are quantized in blocks of 256 values (a head is 128), so a loader cannot put them back in the Hugging Face order without re-encoding the weights; the mixer reads the order instead (D10).

### D10. Tiled value heads: an operator attribute the Runtime sets from the checkpoint

The `gated-delta-mixer` takes an optional `value_head_order`: `grouped` (the default, the Hugging Face order) or `tiled`. It changes one thing, which key head a value head reads (`v / group` or `v % key_heads`); every per-head tensor is indexed by the value head, in whatever order the checkpoint wrote it. A Kernel that honours `tiled` advertises the feature `gated-delta-tiled-value-heads`, and a graph that asks for it does not run on one that does not. The shared semantics, the Reference CPU, the optimized CPU Provider (which runs the shared recurrence between its projections) and the CUDA kernel (`gdn_delta_kernel`) honour it. A test builds a tiled checkpoint by permuting a grouped one's heads and checks the outputs agree and the states are the permuted states.

It is a property of the checkpoint, not of the model, so it is not in `model-config` and the contract stays at 1.15.0: a Component describes the model in the canonical order and is right for both exports. The GGUF loader sets `DecoderExtensions::tiled_value_heads`; when the Runtime builds a Component's graph, `GraphBuilderCapability::set_node_attribute_defaults` puts `value_head_order = "tiled"` on the `gated-delta-mixer` nodes the Component did not give the attribute. Refused alternatives: putting the heads back in order in the loader (impossible for `ssm_out`'s columns, above), and permuting the mixer's output in the graph (no permute operator, and an extra operator in every linear layer of the decode step).

### D11. Experts are read by expert from a mapped table and cached by the Provider that computes them (tasks 4.1 to 4.3)

**What the export is.** From the block layouts of the real header: 24,576 experts (48 layers of 512), each gate, up and down matrix of a layer in one tensor. An expert takes 1.51 MB in the 34 `IQ2_S` layers (gate and up `IQ2_S`, down `Q2_0`), 1.31 MB in the 11 `IQ2_XXS` layers and 1.18 MB in the 3 `IQ1_M` ones: 35.5 GB of the pack's 39.2 GB. The other 3.8 GB (embeddings, attention, the gated-delta layers, the shared experts, the residual streams' mixers) is read at every token. A decode token selects 10 of 512 experts in each of 48 layers: 480 experts, 0.7 GB, if none is cached. The runner has two 12 GB GPUs and 31 GB of RAM, so the experts fit in neither. Strata's reference run (above) kept a 33 GiB expert file mapped (about 24 GB of it in the page cache) and a GPU cache of 6,483 experts in 8.57 GiB, with 87 to 98 % hits once warm.

**What Magnetar does today.** A layer's stacked expert tensor (`moe.experts_{gate,up,down}_proj`) is a weight like any other: the Runtime stages it whole into the Provider. 35 GB cannot be admitted, and the three changes that name the problem (`operate-budgeted-weight-residency`, `execute-and-cache-moe-experts`, `enforce-local-multigpu-and-expert-placement`) are proposals with no task done.

**Decision.** The same shape as D8, for experts. The Runtime does not stage an expert tensor; it keeps it as an **expert table**, mapped read-only through `map_payload` (the loaders already provide it) and addressed by (layer, projection, expert). An expert is one contiguous byte range of the stored, transposed packed layout (stored rows `[e * width, (e + 1) * width)`), so reading one is one read. The `moe-experts` operator gets a *gathered* form (feature `moe-experts-gathered`): besides the router's inputs it receives the packed matrices of the experts the step selected, each once (the union over the step's tokens), and the ids it selected, and returns what the dense form returns. A step knows its experts only after the router node has run, so the first form reads at the node, from the page cache, and hints `WILLNEED` for the selected ranges first; prefetching a layer ahead from the previous token's selection, as Strata does, is an optimization to measure, not to assume.

**What was built (4.1, CPU).** Two refinements of the text above, found when it was written as code.

- *The table is a weight resource of the Provider, and the kernel is the Provider's.* The Provider API has `ExpertTable` (a mapped byte source, a packed format, the expert count and each expert's rows) beside `reads_expert_tables()` and `write_expert_table`. The Runtime asks `reads_expert_tables()` before it maps anything; when it is true, a layer's `experts_{gate,up,down}_proj` is mapped (`map_payload`) and written as a table, and the weight binding is the table's resource, which the graph hands to the `moe-experts` node as it hands any weight. An expert is the contiguous bytes of its rows in the stored, transposed layout, so `expert(e)` is a packed weight over one read range. A Provider that does not read tables, or a source that cannot map, gets the tensors staged whole as before: one behaviour, not two models.
- *There is no gathered operator form.* The operator stays as D1 of `execute-and-cache-moe-experts` defines it, so the Reference semantics remain its one definition. A Provider that holds tables computes the dense node by routing with the shared `moe_route`, grouping the step's tokens by expert, hinting and reading each chosen expert once, and running its three packed matmuls over just the tokens that chose it. The executor does not read the selection and dispatch a second node; the node reads where it computes, which is also where a device cache (4.2) sits. A form that is not the plain one (sigmoid routing, another activation, experts not all local) is declined by the table-reading kernel and runs as before: the dense kernel then finds the tensor through the Provider's `materialize`, which reads the table whole (`ExpertTable::whole`) and keeps it packed, as staging it would have (the tiny Gemma 4 checkpoints, whose experts are GELU and scaled, take this path).

**Baseline (4.1, CPU, run 46627542343).** The whole export runs on the optimized CPU Provider of the runner and generates ` Paris. The capital of Germany is Berlin` for `The capital of France is`: the experts are 144 tables, none staged, and a decode step reads exactly the 480 experts the router chose (692,480,000 bytes, 10 of 512 in each of 48 layers), so the design's "0.7 GB a token" is what the run reads. It takes 12.5 s a decode step (0.08 tokens/s; 11.6 to 13.3 s over seven steps) and 30.2 s for the 6-token prefill, against Strata's 23.3 tokens/s and 1.15 s. The process holds 7.9 GiB at its peak and the page cache 24 GiB. Ingestion hashes all 68 GB (316 s), a cost D8's mapped tables do not avoid and a candidate for a cheaper digest.

**Profile of a decode step (run 46639732536, the same prompt cold then warm).** The experts are not what makes it slow. Of a warm pass of 109 s (one prefill and seven decode steps), `moe-experts` takes 5.8 s: 0.05 s routing, 0.62 s copying 7 GB of experts out of the mapping and 5.1 s in the packed matmuls, that is 0.7 s a decode step. Cold, the copying is 6.4 s of the pass (3.9 s of it in the prefill, which reads 2.2 GB), 0.25 to 0.6 s a decode step: the page cache already held what the digests had just read, and dropping it needs a right the runner's container does not give. What takes the time is **`gated-delta-mixer`, 84.5 s of the 109 (293 ms a call, 36 layers a step), and `gated-residual`, 15.8 s (20 ms a call, 96 a step)**, and 3,008 "packed weights expanded to f32" for 43.9 s. Cause: the mixer's projections in the export are packed (`attn_qkv` and `ssm_out` `IQ4_XS`, `attn_gate` `IQ3_S`), and the optimized Provider declined a packed projection, so the Reference kernel ran: every weight dequantized to f32, then multiplied by one thread. `gated-residual` had no optimized Kernel at all, so its three BF16 weights (`[10240, 320]`) were expanded for each call. Fixed in the Provider (the packed matmul reads a packed projection, `gated-residual` runs over the same projection path, its normalization and elementwise parts being the shared semantics, now split from its projections), and measured again (run 46645961108, same export and prompt, the same sentence): a warm decode step takes **1.20 s** instead of 12.17 s (cold 1.59 s), a warm prefill of the 6 tokens 3.3 s instead of 24.1 s, the pass of eight steps 11.7 s instead of 109 s; the mixer takes 8.8 ms a call instead of 293 and `gated-residual` 0.74 ms instead of 20, and 32 weights are expanded to f32 in the pass instead of 3,008. What is left of a warm pass: `moe-experts` 5.7 s (49 %: 0.61 s copying the experts, 5.0 s in their packed matmuls), the mixer 2.5 s, the n-gram embedding 1.5 s (187 ms a step, one layer), `gated-residual-final` 0.15 s. **The container is allowed 3 CPUs** (`available_parallelism` 3, though the machine shows 8: every figure above is on 3 threads); at 2 threads a warm step takes 1.56 s (1.30 times as long) and at 4 (more than the 3 CPUs) 1.53 s. The experts are now the largest part, and their packed matmuls (about 10 ms an expert's three matrices, serial across the experts of a layer, each parallel over its rows) are the first thing 4.2 and the Provider's own kernels have to beat. **The logits depend on the thread count, by the size of the int8 activations' noise (runs 46657735642 and 46668005484).** At 2 threads the real export generated other tokens from the third one (`271 760` against `561 6511`; the 3-thread top-2 margin there is 0.365). The container allows 3 CPUs, and the full logits of each pass say this. **Nothing depends on timing or on the reload:** two passes at 3 threads, cold and warm, a second load of the model at 3 threads, and a second load at 1 thread are each **identical bit for bit** to the first at all eight steps. **The thread count does move them, from the first step, from the same context:** at the prefill the largest difference is 0.83 at 2 threads and 0.67 at 1 thread against 3, the root mean square 0.142 and 0.121, against a largest logit of 15.6 (about 1 %); it stays there over the steps (1 thread against 3: rms 0.12 to 0.19, largest 0.60 to 1.15), and the top token holds except at the step whose margin is 0.365 (2 threads). **And it is the size of the int8 noise:** the same 3 threads with f32 activations instead of int8 ones differ from the int8 pass by rms 0.06 to 0.17 (largest 0.28 to 0.88), the same order, with the same tokens (and a decode step of 4.08 s instead of 1.21 s: the int8 path is what makes it fast). The Kernels themselves do not move: the Provider's differential tests at the real export's shapes (the packed matmul and axpy in the 16 formats, the dense products on bf16 and f32 weights, the gated-delta mixer on `IQ4_XS` and `IQ3_S`, `gated-residual`, `moe-experts` over tables) give the same values at 1 to 8 threads to within 1e-5. Reading: the only thread-dependent arithmetic is f32 summation order (a dense product on a narrow weight sums partial products by blocks of rows when there is more than one thread), a difference of about 1e-7; the int8 quantization of the activations rounds each 32-value block to 127 levels, so a difference that small flips some roundings, a flip is a step of 0.8 % of the block's largest value, and by the next layers the roundings have decorrelated: each thread count draws its own realization of the same quantization noise, which is about 0.1 on logits of 15 and larger than a margin of 0.365 once in a few steps. That is not a defect in a Kernel, but it means that a top-2 margin below about 0.5 is not reproducible across thread counts, nor between int8 and f32 activations, and that a qualification against another engine's tokens (Strata's, `transformers`' at this size) has to be read with it. **Confirmed (run 46690329107): the same model with f32 activations, loaded at 3, 2 and 1 threads, gives logits that agree to 4e-5 at most (rms 4e-6 to 6e-6, against a largest logit of 15.6 to 20.7, at every step), with the same tokens.** So the thread count moves the result by f32 summation order alone, and the int8 rounding of the activations multiplies that by about 25,000 (rms 5e-6 to 0.14) into a different draw of its own noise, which is itself about 0.07 to 0.17 (the f32 pass against the int8 one, 3 threads). Neither is a defect of a Kernel; the int8 path is the choice of speed against reproducibility across thread counts, and f32 activations are the way to compare a run with another engine's logits when the margins matter (at a cost of 3.4 times: a decode step of 4.06 s at 3 threads, 5.70 s at 2 and 10.80 s at 1, a prefill of 13.3, 18.4 and 35.1 s). Timing, for the record: a warm decode step takes 1.20 s at 3 threads, 1.54 s at 2 and 2.34 s at 1, and the warm prefill 3.25 s, 4.57 s and 7.04 s. A fit of `serial + parallel / threads` to the three decode times gives about 0.6 s a step that does not scale, half of the step at 3 threads (the f32 pass, whose compute is larger, scales almost with the threads). It is a fit, not a measurement, but what the per-Kernel profile shows single-threaded in that range is the gated-delta mixer's recurrence and convolution between its projections (0.3 s a step over 36 layers; its 48 value heads are independent) and the n-gram embedding (0.19 s a step, one layer): the next things to parallelize before the experts' own matmuls.

**The mixer's recurrence across the pool (run 46700588068, the same export and prompt, 3 CPUs).** The gated-delta recurrence updates 48 value heads of a 128 by 128 state, and the heads share nothing: it now runs one head per task on the pool (`gated_delta_head_step` over contiguous rows, bit-identical to the column by column scan, and a `TaskRunner` the Provider backs with its pool). The same sentence comes out, and a warm decode step takes **1.14 s instead of 1.20 s** (cold pass and the six steps after the first within 1.12 to 1.19 s), the warm prefill 2.92 s instead of 3.25 s, and the mixer **6.2 ms a call instead of 8.8** (1.80 s of a warm pass of 10.9 s, 2.54 s of 11.7 before). That is less than the fit of the decode times at 1, 2 and 3 threads led to expect (about 0.6 s a step that does not scale, which this change had been aimed at): the mixer was 0.32 s of it, and it still takes 0.22 s a step. What does not scale is, by the per-Kernel profile and the phase attribution of the decode steps (3.2 s of 8.0 s in the Kernels the Provider does not label separately), the mixer's remainder (it copies and checks its 3 MB recurrent state several times a call, converts and activates its 10,240 channels and normalizes on one thread), the n-gram embedding (0.19 s a step, 192 ms a call on one thread, one layer) and `gated-residual`'s elementwise part (0.07 s a step). The experts do scale (their matmuls take 13.6 s at 1 thread and 4.9 s at 3). The next candidates, in order of what they hold: the n-gram embedding, then the mixer's copies of its state.

**The n-gram embedding's projections across the pool (run 46710216303, the same export and prompt, 3 CPUs).** `ngram-ple` expanded its key and value projections (bf16, `[10240, 2560]` and `[2560, 2560]`) to f32 and multiplied them on one thread in the Reference kernel, 192 ms a call; the Provider now computes them as dense products reading the weights in place across the pool, and the shared semantics keep the norms, the gate and the convolution (`ngram_ple_from_projections`). The same sentence comes out, and the call takes **3.3 ms**: a warm decode step takes **0.96 s instead of 1.14 s** (1.20 s before the mixer's recurrence ran across the pool), the warm prefill 2.62 s instead of 2.92 s, the warm pass of eight steps 9.4 s instead of 10.9 s, and 16 packed weights are expanded to f32 in it instead of 32. At 2 and 1 threads a decode step takes 1.26 s and 2.13 s (1.50 s and 2.32 s before), with the same tokens at both: the fit of `serial + parallel / threads` to the three times now puts about **0.38 s a step off the threads** (0.55 s before), 0.4 of the step at 3 threads. What is left of it, by the per-Kernel profile, is the mixer's remainder (1.79 s of the pass, 0.22 s a step: it copies and checks its 3 MB recurrent state several times a call, converts and activates its 10,240 channels and normalizes on one thread), `gated-residual`'s elementwise part and `gated-residual-final` (about 0.1 s a step together) and the experts' copy out of the mapping (0.04 s); the experts' matmuls (5.6 s of the 9.4) now are the largest part of a step and scale. The logits move a little with the projections' summation order (the top-2 margins of the steps went from 0.751, 0.713, 0.365 to 0.851, 0.883, 0.156 at the first three), as the int8 rounding makes any such change draw another realization of its noise; the tokens did not.

**The mixer's states read in place, and the recurrence's checks across the pool (run 46719103636, the same export and prompt, 3 CPUs).** Timed phase by phase at the export's dimensions (an ignored test of the CPU Provider), a mixer call at one token and three threads took 4.3 ms: 1.8 ms for the four input projections (bandwidth: the packed weights are read once), 1.7 ms for the recurrence and its checks, 0.64 ms for the output projection, 0.3 ms for copying the 3 MB of states and the small weights out of storage before it started. In the recurrence, the head arithmetic was 0.3 ms: the rest was a serial scan of the whole initial state, a serial copy of it and a serial scan of the whole result. Each head now copies its own slice of the initial state on its own thread, refuses it if it is not finite and checks its own results while they are in cache (same refusals, pinned by a test), and the Provider hands the mixer the stored states and weights under the storage lock, while the pool runs, instead of copies. The call takes 3.95 ms locally and **4.85 ms in the run (6.21 ms before)**: `gated-delta-mixer` is 1.40 s of the warm pass instead of 1.79 s, a warm decode step takes **0.92 s instead of 0.96 s**, the warm prefill 2.61 s, and 1.25 s and 2.10 s at 2 and 1 threads (1.26 s and 2.13 s before). The tokens, the logits of the warm pass (identical to the cold pass bit for bit) and the top-2 margins are exactly those of the previous run: the change moves no value. The fit puts about **0.35 s a step off the threads** (0.38 s before), 0.38 of the step at 3 threads. What is left of the mixer is mostly weights being read (the input and output projections, 2.4 of its 3.95 ms) and about 0.6 ms of convolution, gates and normalization on one thread, which would save 1.5% of a step if parallelized and is not worth restructuring the buffers it writes; `gated-residual`'s elementwise part and `gated-residual-final` (0.09 s a step together) and the experts' copy (0.04 s) are the other non-scaling parts. The experts' matmuls (5.0 of the 9.0 s) are the step's largest part and they scale: the rest of the way to a faster step is theirs (4.2, the GPU cache), not the mixer's.

**Tiers.** (1) The mapped file on disk. (2) The host page cache. (3) A Provider-owned device cache of expert slots (4.2), sized to the VRAM the weights, KV and workspace leave, keyed by (layer, projection, expert), evicting the least recently used, with hit rates reported through cost attribution (D01). A miss uploads the expert (1.4 MB) or, when that is dearer, is computed on the CPU in place (4.3), chosen by measured cost, not by a rule.

**Order.** (1) 4.1 on the CPU Providers alone: expert tables, the gathered form, the executor reading the selection, tiny fixtures against `transformers`, then the real export on the CPU. It is slow (0.7 GB a token from the page cache) but it is the first time the whole model runs on the runner, and the baseline 4.2 is measured against. (2) 4.2, the CUDA cache, which needs a GPU and the kernels of 3.2. (3) 4.3.

**Risks.** Prefill touches nearly every expert of a layer (a 4,019-token prompt makes 40,000 selections over 512 experts), so a chunk must read a layer's union once, not once per token: 0.77 GB per layer from the page cache. The page cache is shared with the n-gram table's few rows and the OS: 24 GB is what Strata saw, not a guarantee. The CPU Providers' packed kernels for `IQ2_S`, `IQ2_XXS`, `IQ1_M` and `Q2_0` exist (the last two are the portable path, not AVX2); how fast they are on 640-wide experts is unmeasured.

### D12. The CUDA path: what runs on the Device, how an expert gets there, and what a step may cost (tasks 3.2, 4.2, 4.3, 6)

**The target.** Strata decodes at 23.3 tokens/s on this runner (43 ms a token) with 87 to 98 % of its expert reads served by a 8.57 GiB cache of 6,483 experts. The optimized CPU Provider's warm decode step is 0.92 s (D11): the CPU is out of the race, and what is left of it is the baseline.

**What a decode token has to move (estimates, to be replaced by the first runs).** 480 experts a token (10 of 512 in each of 48 layers), 692 MB in the export's packed forms (a measurement, D11). At the Device's memory bandwidth (360 GB/s on a 3060) the experts' bytes cost about 2 ms if they are resident; from the page cache over PCIe at 12 GB/s, 58 ms: so a step at Strata's speed needs a hit rate in the high 80s, and the reads of the missing experts to leave the critical path (copies on their own stream, the next layer's expert reads started while this layer computes). The other weights of a token (attention, the gated-delta mixers, the shared experts, the head) are 3.8 GB resident, and 6 B active parameters at about 2.5 bits is the order of 2 GB a token: the roofline of one 3060 is about 10 ms a token for everything, so 43 ms is a budget of launches and syncs as much as of bandwidth: about 800 nodes and 1,440 expert launches a token must not cost 20 µs each.

**Order.**

1. *The graph runs on CUDA at all* (this change's first step): the attention that reads a token selection (`attention_selected_kernel`), and the seven operators that were missing (the four-stream gated residual and its variants, the feature repeat, the QSA selection, the n-gram embedding and PLE) through the shared semantics on the host. Right for a few thousand values a node. Measured on the runner: the seven tiny checkpoints match `transformers` within 5e-6 (tasks 4.2).
2. *Experts by table with a cache* (task 4.2, first form): `reads_expert_tables` on CUDA; `moe-experts` over three tables routes on the host from the router's logits, runs each chosen expert once on the tokens that chose it with the packed `gated_matmul` and `matmul` Kernels, and keeps the experts' matrices in a cache of the Device's free memory (the first miss decides the budget: free memory less a tenth, at least 2 GiB), least recently used out. `Q2_0` (every down projection, 11.3 GB) is read as the `Q4_0` it expands to, exactly (`expand_q2_0_to_q4_0`), twice the bytes of the file's; `IQ1_M` (the gate and up of three layers) is uploaded dequantized until it has a Kernel. Any other form of the operator stages the tables whole and runs dense. The cache counts hits, misses, evictions and the bytes read.
3. *The real export on CUDA*, cold, warm and warm again, with the cache's counts: the first measured step, and where its time goes.
4. *Then, by what the measurement says*, in this order of expected return: a grouped experts Kernel (one launch for a layer's experts instead of six per expert); slots reused in place with the expansion done on the Device and the copies on their own stream; replacing the host forms of the residual and the n-gram embedding with Kernels (`ngram-ple`'s two projections on the Device first); an `IQ1_M` Kernel; the second GPU (layers split, the cache doubled); captured steps (the host routing breaks a capture, so the router would move to the Device with a fixed-size expert list); CPU computation of misses in place (task 4.3) where a miss costs more than computing the expert on the host.

**First measurements on the runner (real export on the CUDA Provider, one RTX 3060 of two, `The capital of France is`, 8 tokens; runs 46772036668, 46778681649 and 46785451061 of `qwen4exp-cuda.yml`).** The whole model runs on CUDA with the 144 expert tables mapped and none staged, and every pass generates the CPU's exact sentence (` Paris. The capital of Germany is Berlin`, the same 8 tokens). It is slow, and the profile says why:

| | decode step (warm, median) | `moe-experts` per step | other operators per step | expert-matrix hit rate warm |
| --- | ---: | ---: | ---: | ---: |
| host forms download and expand their weights at every call | 3.46 s | | | 0 % (cache cut to 0.64 GiB) |
| host forms keep their weights expanded (3 GiB cache) | 2.5 to 3.1 s | 1.61 s | 1.39 s | 22 to 34 % (cache cut to 1.2 to 1.7 GiB) |
| gated residual on the Device, cache recycles its memory (5 GiB) | 2.59 s | 2.15 s | 0.52 s | 1 % (cache cut to 1 GiB) |
| CPU Provider, for reference | 0.92 s | 0.54 s | 0.24 s | |
| Strata | 0.043 s | | | 87 to 98 % |

- **The host forms cost more than the experts.** Downloading a gated residual's bfloat16 weights (3.3 million values each) and computing it with one thread, about a hundred times a token, was 1 s of the step; on the Device (a norm Kernel, the existing projection Kernel reading the weights where they are, and one small Kernel each for the rest) the other operators fell from 1.39 s to 0.52 s a step.
- **A miss cost 4 ms an expert**, 20 s of a 30 s pass at 14,500 misses: the host expanded `Q2_0` to `Q4_0` (1 ms of it, measured), split every block and copied from pageable memory; a hit costs about 50 microseconds of launches (0.13 to 0.38 s of host time a pass).
- **The Device ran out of memory in the gated-delta mixer** while the allocation pool reserved 11.44 GiB for 6 to 9 GiB used: a cache that allocates two arrays and frees two per matrix fragments the pool, and a Kernel that wants one large block (the mixer's) cannot find it. Giving memory back and retrying (a quarter of the cache each time) made the run finish and shrank the cache to a fifth of its budget, which is why its hit rate stayed near zero.
- **Hence the arena**: the cache's matrices live in one allocation, cut into slots per geometry; a miss reads the file straight into page-locked memory, copies it asynchronously and one Kernel unpacks it on the Device (nothing converted on the host); the pool sees the arena once. The same change moves the n-gram PLE to the Device. Their numbers are the next table.

**What is not decided here.** The hit rate this model gets with a cache of 12 % of its experts (Strata's is measured at 26 %); whether the prompts of the Strata protocol (`strata_bench.py`) route more evenly than a one-line prompt; whether the second GPU is worth a pipeline split or a second cache. Each is a measurement the steps above produce.

## Risks / Trade-offs

- **QSA and residual semantics.** They are defined by D7's pinned source, which is public and Apache-2.0. Fixtures come from running that source, never from Strata's binary engine.
- **Lot 1 replay cost.** Disabling step replay for recurrent graphs costs decode speed. Mitigation: lot 1b restores it with paired buffers.
- **Mapped experts on a slow SSD.** Misses can dominate decode. Mitigation: measure hit rate and miss latency in the same way as Strata's logs.
- **License.** The qwen-community-1.0 license must be reviewed before CI downloads the checkpoint. No weights are committed.

## Open Questions

- Ties in the indexer's top-k. PyTorch's `topk` does not define them, and the `relu` makes zero scores common (a block scores zero when every head's dot product is negative). Magnetar breaks ties toward the lower block, so a result is reproducible. The fixture generator picks a seed whose top-k has no tie at its cut, so the comparison with Transformers is exact. On the real model a tie at the cut may select a different, equally scored block than Transformers does; the qualification compares logits and tokens, not selections.
- ~~Whether the n-gram hash and shard layout is stable across the GGUF and Hugging Face exports~~: yes for the hash (D9: the GGUF's primes, offsets and multipliers equal the operator's derivation for seed 1234 and vocabulary 248,320). The table is one tensor in the GGUF's second file, `IQ4_NL`, where the Hugging Face bundle holds shards in `f32`, `f16` or `bf16`.
- ~~Which GGUF tensor types ISTA-DASLab uses beyond IQ2_XS/IQ3_XXS/Q2_0~~: answered by D9. Of them, `IQ1_M` and Strata's `Q2_0` have a Magnetar format since task 5.1's format item (CPU; CUDA declines them until 3.2), and the kernels for the others on the experts' path (`IQ2_S`, `IQ2_XXS`) are CPU and CUDA matmuls, not the `moe-experts` operator's packed form (to check).
