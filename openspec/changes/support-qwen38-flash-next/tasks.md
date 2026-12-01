## 1. Recurrent state lifecycle (Runtime)

- [x] 1.1 Planner: `plan_execution_graph` plans recurrent graphs, with a `PreserveRecurrentState` step per state output.
- [x] 1.2 Prepared plans: the refusal is gone; state edges need no Kernel.
- [x] 1.3 Session state: `KvCache` holds each slot's committed and pending `RecurrentStateResourceBinding`, admitted under the session and released with the cache.
- [x] 1.4 Executor: inputs bind to the pending value, else the committed value, else zeros; caller-supplied state inputs are refused. Outputs are copied under attempt-unique resources once the step succeeds.
- [x] 1.5 `KvUpdateTransaction::commit` adopts the pending values after the KV layers; discarding pending KV releases them; releasing the request releases everything.
- [x] 1.6 Refusals and bypasses:
  - recurrent graphs are never captured or replayed (prefill and decode), with a traced reason;
  - their prefills are never padded (buckets and chunking turned off for the model);
  - layer segments refuse them.

  The first-native engine has no cross-request prefix reuse, continuous batching or speculative verification yet, so there is nothing for those refusals to intercept.
- [x] 1.7 Tests:
  - `recurrent_state_starts_at_zero_and_commits_only_accepted_steps`: zero start, pending versus committed, a failing step, discard, superseded and released values, restart from zero;
  - `recurrent_state_inputs_are_runtime_owned_and_need_a_cache`;
  - `gated_delta_state_lives_in_the_runtime_across_steps`: fixture prefix and pass equal the full prefill, decode after commit, retry after discard, reset;
  - planner tests in magnetar-graph and magnetar-engine.

  Engine-level checks of the guards (no padding, no capture) run with the Qwen3.5 graph in 2.7.
- [ ] 1.8 (1b) Step replay with paired committed/pending buffers, equal to the unreplayed steps.

## 2. Qwen3.5 hybrid graph (Qwen Component, Providers)

- [x] 2.1 Pin the modeling source and list the missing operators. The source is Transformers 2f1bc5e (`modeling_qwen3_5.py`, SHA-256 `c4d847b7…`); the installed 5.23.0 copy differs only in the cache argument's name.
  - Already in the catalog: per-head `rmsnorm`, the half-split `rope` over the rotary dimension (M-RoPE reduces to it for text, where all three positions are equal), grouped `attention`, the sigmoid `activation`, `mul`, the gated MLP and `gated-delta-mixer`.
  - Missing: the zero-centered norm `x · (1 + w)` and the per-head `[query | gate]` split of `q_proj`.
- [x] 2.2 Add the missing forms additively, with Reference CPU semantics and a fixture.
  - `rmsnorm.weight_offset` and `split.head_count` are gated by the `rmsnorm-weight-offset` and `split-per-head` Kernel features. The executor now forwards both attributes; it dropped them before.
  - The fixture `qwen35-attention-reference.json` comes from the pinned `Qwen3_5Attention`. `qwen35_gated_attention_block_matches_pinned_reference` matches it on the Reference CPU.
  - The CPU and CUDA Providers do not advertise these features yet (2.5, 2.6).
- [x] 2.3 Qwen Component: build the hybrid graphs.
  - [x] Runtime side: `model-config` 1.13.0 adds `linear-attention` and `decoder-variants` (record `decoder-variant-config`). Both must be read when declared, and the host keeps linking 1.2.0–1.12.0. The WIT's `recurrent-resource` comment is updated.
  - [x] Linear layers have no KV row width, and the Runtime derives their mixer weight shapes (plus the gated `q_proj` and the q/k norms).
  - [x] `gated-delta-mixer` takes an optional token mask (12 inputs), since the engine feeds no mask.
  - [x] Component 0.5.0 (digest `sha256:136e96ac…`, families `qwen3_5`/`qwen3_5_text`) reads both functions and, for Qwen3.5 only, the layer layout (a Qwen2 graph still leaves a declared layout unread, so the Runtime refuses it). It emits:
    - for a linear layer, a `gated-delta-mixer` with `conv`/`delta` recurrent slots;
    - for a full-attention layer, the gated block with per-head q/k norms and partial rotary;
    - zero-centered norms throughout.
  - [x] End to end: `tests_qwen3_5_logits::a_qwen3_5_hybrid_bundle_matches_transformers`.
    - Setup: a tiny random `qwen3_5_text` bundle, 2 linear and 2 gated full-attention layers, through the Hugging Face loader, the rebuilt Component and the Reference CPU.
    - Result: the 12 greedy tokens equal `transformers` 5.23's and the top-8 logits agree within 1.1e-5, across the prefill and 11 decode steps that carry the recurrent state.
- [x] 2.4 Hugging Face loader:
  - `qwen3_5`/`qwen3_5_text` are parsed: layer types, `linear_*` geometry, partial rotary from `rope_parameters`, output gate, and norm offset 1.
  - Mixer tensors are named without `proj`, so they keep checkpoint `[out, in]` order; `conv1d` `[C, 1, K]` becomes `[C, K]`.
  - The vision tower and MTP head are left out.
  - Tested against the pinned 0.8B-Base `config.json` and the names in its safetensors header (488 tensors).
- [ ] 2.5 CPU Provider.
  - [x] `rmsnorm.weight_offset` and a `split` kernel (with `head_count`) are implemented and advertised. The executor passes a resident `split` input through.
  - [x] The tiny hybrid checkpoint matches `transformers` on the Reference CPU Provider (1.1e-5) and on cpu-native (8.6e-6).
  - [x] cpu-native runs `gated-delta-mixer` natively.
    - Before: it fell back to the Reference kernel, which expanded the compact bf16 projection weights to f32 at every call (about 10M values per layer and token) and multiplied on one thread.
    - Now: the four input projections and the output projection are cpu-native's dense matmuls over the compact weights, across the pool. The rest runs the shared semantics, split out as `gated_delta_mixer_from_projections`, which reproduces the whole mixer bit for bit (unit test).
    - `gated_delta_mixer_reads_compact_weights` checks the outputs and both states against the Reference over a masked prefill and a decode step, with nothing expanded to f32.
    - Real 0.8B-Base: 16 tokens in 2.2 s instead of 22.6 s, still 16/16 equal to `transformers` (max |logit diff| 3.1e-5).
  - [ ] Parallel recurrence (heads across the pool) and a chunked prefill form, once long prompts are measured.
- [x] 2.6 CUDA: the same forms (norm offset, per-head split, both mixer forms), qualified on the GPU runner.
  - [x] Kernels:
    - the `rmsnorm` weight offset;
    - `split` per head, through a multi-output dispatch path;
    - `gated-delta-mixer`: projections through the existing matmul against `[out, in]` weights; convolution, gates, q/k norms, the delta rule (one thread per value column, state in registers, `key_dim` ≤ 128) and the gated norm, following the shared f32 semantics term by term.

    All three are advertised.
  - [x] A CPU emulation of the `.cu` Kernels matches `gated_delta_mixer` exactly, all three outputs, at the test geometry and at 0.8B's (16/16 heads of 128). The case is a masked five-token prefill, then a decode step from the returned states.
  - [x] GPU runner, run 45535601445 (RTX 3060, `gpu-runner-smoke.yml`'s `hybrid` group):
    - `qwen3_5_norm_offset_and_per_head_split_match_reference_cpu` and `gated_delta_mixer_matches_reference_cpu_across_steps` pass. The latter covers f32 weights and a 512-wide geometry read compact (bf16).
    - The first run (45534147734) caught `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`: the delta rule's register-held state column does not fit 1024-thread blocks. It now runs in 64-thread blocks with `__launch_bounds__`.
  - [x] The mixer's `[out, in]` projections use `gdn_project_kernel`: one warp per output column reads its contiguous weight row, f32 or bf16. The generic matmul read it with a stride of `k`. Packed weights keep the matmul path.
- [x] 2.7 Qualify Qwen3.5-0.8B-Base (revision dc7cdfe…, digest pinned) on Reference CPU, cpu-native and CUDA:
  - last-position logits against Transformers;
  - 16 greedy tokens equal;
  - evidence recorded here.

  - [x] Reference corpus: `tools/qualification/qwen3_5_reference_logits.py` runs `transformers` 5.23.0's `Qwen3_5ForConditionalGeneration` in f32, greedy, recomputing the whole sequence at each step. Prompt: "The capital of France is", 16 tokens. Output: `fixtures/qualification/qwen3.5-0.8b-base-dc7cdfe-transformers-f32.json`, bound to the weights digest `sha256:c2b1e5a1…`. The narrowest step-1 top-2 margin is 0.011.
  - [x] Reference CPU and cpu-native: `tests_qwen3_5_real_checkpoint` (ignored; `MAGNETAR_QWEN35_REAL_CHECKPOINT_DIR`, profile `f32_cross_provider`). One prefill, then 15 decode steps that carry the 18 mixers' recurrent states and the 6 attention layers' KV:

    | Provider | max \|logit diff\| | Tokens | Time (16 tokens) |
    |---|---|---|---|
    | Reference CPU | 3.2e-5 | 16/16 equal | 74.6 s |
    | cpu-native (4 threads) | 2.8e-5 | 16/16 equal | 22.6 s |
    | cpu-native, native mixer (2.5) | 3.1e-5 | 16/16 equal | 2.2 s |
    | CUDA, RTX 3060 (run 45535601445) | 1.5e-5 | 16/16 equal | 484 ms |

    Output: `[11751, 13, 561, 6511, 314, 31868, 369, 35938, 13, 561, 6511, 314, 279, 24844, 369, 36492]` (2026-11-25, x86-64 container).
  - [x] CUDA, on the GPU runner: in the table above. The same run gave cpu-native 2.9e-5, 16/16 tokens, 2.1 s on the runner's CPU.

## 3. Qwen3.8-Flash-Next blocks

- [x] 3.1 Pin a reviewable upstream modeling source for `qwen4_exp` (QSA, gated residual, n-gram PLE, MoE gate).
  - Transformers' `models/qwen4_exp` (Apache-2.0), pinned in design D7 by file SHA-256: the installed 5.23.0 is the executable reference, and 5.24.1 differs only in API names. D7 records the semantics.
  - QSA equals dense attention up to 2,051 visible tokens.
- [ ] 3.2 QSA attention with its indexer: operator, Reference semantics and fixtures.
  - [x] `qsa_select` Reference semantics (a query's kept tokens: block keys averaged, normalized, rotated at the block start, scored by `relu` sums, top `budget / ratio` blocks plus the incomplete tail). Checked against Transformers' `Qwen4ExpTextQSAIndexer` on 20 queries that prune (`the_qsa_selection_matches_the_pinned_transformers_indexer`). Ties go to the lower block, and the fixture's seed has none at the cut.
  - [x] `qsa-select` is in the catalog (queries, raw index keys and the key norm's weight in; ascending token positions padded with -1 out). The Reference CPU Providers run it, cpu-native included, and the first-native Runtime dispatches it as a graph node (`the_qsa_selection_runs_as_a_graph_node`).
  - [x] An `attention` form that reads the selection on the Reference CPU (feature `attention-token-selection`, attribute `token_selection`, the selection as the fourth input: ascending key positions per query, `-1` padding). It matches Transformers' `Qwen4ExpTextAttention` on the fixture where the selection prunes (largest difference with dense attention 2.9), and a selection naming every causal key equals dense attention (`the_selected_attention_matches_the_pinned_transformers_module`). It runs as a first-native graph node after `qsa-select` (`the_selected_attention_runs_as_a_graph_node`). Malformed selections (no readable key, fractional or unordered positions, a row missing) are refused.
  - [x] The same form on the two CPU Providers: the Reference CPU Provider advertises the feature and the optimized one hands the form to the Reference kernel, whose values the shared semantics define (`selected_attention_runs_the_reference_form_on_the_native_provider`: grouped heads, a window, a scale, a padded selection; dense attention differs where the selection skips keys). A native kernel is a speed item for long contexts and waits for a model that needs it.
  - [ ] The same form on CUDA. Until a Provider advertises the feature, the Runtime does not send it the node; a graph can attend densely instead, which equals QSA up to 2,051 visible tokens.
  - [x] The raw index keys `[T, head_dim]` are a KV store of their own per full-attention layer, numbered after the decoder layers (`kv_layer_count`: K rows of the indexer's head width, no V rows, like a latent history's missing values). The Component writes them with `kv-resource(layer_count + n, k)`, so the Runtime hands `qsa-select` every key so far at each decode step (`indexed_layers_keep_their_index_keys_in_stores_after_the_decoder_layers`). The pooled block keys of complete blocks never change, so a Provider may cache them; the Reference semantics pool them per call.
- [x] 3.3 Four-stream gated residual (`hc_count` 4, low-rank 320): operator, Reference semantics and fixtures.
  - [x] `gated_residual`, `gated_residual_inject` and `repeat_features` Reference semantics, checked against `Qwen4ExpTextGatedResidual` and the decoder layer's closing step (`the_gated_residual_matches_the_pinned_transformers_module`).
  - [x] `gated-residual` (mixed input and write weights), `gated-residual-final` (the final mixer, which has no write weights), `gated-residual-inject` and `repeat-features` are in the catalog and run on the Reference CPU Providers and as first-native graph nodes (`the_gated_residual_operators_run_as_graph_nodes`). The catalog's shape rule is `Any`; the semantics validate every shape.
- [ ] 3.4 N-gram PLE: hashed row lookup from a disk-resident table, added at layer 2; Reference semantics and fixtures.
  - [x] `ngram_embedding` (hash, EOS-delimited segments, next context) and `ngram_ple` (gate, dilated convolution, history) Reference semantics. The head primes and the hash multipliers equal Transformers' exactly; embeddings and output match on a second PLE layer, and two chunks carrying the context and history equal the whole sequence (`the_ngram_ple_matches_the_pinned_transformers_layer`).
  - [x] `ngram-embedding` (ids and context in, embeddings and next context out) and `ngram-ple` (with its convolution history as an explicit state) are in the catalog and run as first-native graph nodes, carrying both states between two runs (`the_ngram_ple_runs_as_graph_nodes_with_its_states`).
  - [ ] The table is a weight read by row and never admitted whole (4.4, design D8). Today the operator takes it as a dense input.
  - [ ] f32 tensors cannot hold the real table's row numbers (about 320M, past 2^24), so the lookup stays one operator from token ids to rows.
- [x] 3.5 MoE 512 / top-10 with a gated shared expert on the existing MoE operator.
  - The routing needs no change: Qwen3-Next's router is softmax over every expert, top-k, renormalized, with a tie to the lower expert, which `moe_route` computes with `normalize_top_k`.
  - `the_moe_block_matches_through_the_existing_operator` runs `Qwen4ExpTextSparseMoeBlock` against `moe-experts` plus a sigmoid-gated shared expert. The stacked `gate_up_proj [E, 2I, H]` and `down_proj [E, H, I]` map onto the operator's `gate`/`up [H, E*I]` and `down [I, E*H]`; the loaders do that mapping.
- [ ] 3.6 Qwen Component: recognize `qwen4_exp` and emit its graph; refuse it explicitly until 3.2–3.5 are qualified.
  - [x] The `gated-delta-mixer` operator takes `output_gate_type` (`silu`, the default, or `sigmoid`), with the kernel feature `gated-delta-sigmoid-output-gate` required only for `sigmoid`. The shared semantics, both CPU Providers (`gated_delta_graph_honours_the_output_gate_type` at the Runtime, `gated_delta_mixer_reads_compact_weights` on cpu-native) and the CUDA gated norm (`gdn_gated_norm_kernel`; its conformance test runs both gates at two geometries) implement it. `sigmoid(z) * z` equals the `silu` output element by element and the two next states do not change. The CUDA kernel compiles on the GPU runner only; the hardware run is queued with the next campaign.
  - [x] `model-config` 1.14.0 (host side): `hyper-connections`, `ngram-embeddings`, `token-selection` and `linear-attention-gate` are WIT functions with their records, encoded by the host, listed among the functions a Component must read when declared, and validated against the architecture (`qwen4_exp_decoder_forms_are_exposed_and_must_be_read`, `decoder_extensions_validate_against_the_architecture`). The Runtime serves 1.14.0 alongside 1.2.0 to 1.13.0. `components/qwen`'s WIT, its graph and the rebuilt wasm follow together.
  - [x] The Component (`components/qwen`, WIT 1.14.0, wasm rebuilt and repinned) reads the four functions and builds Qwen4-Exp's residual streams: the embedding repeated into the streams, each layer's mixer (gated-delta with `output_gate_type`, or the gated attention) and mixture of experts reading a `gated-residual` mix and written back with `gated-residual-inject`, and the final `gated-residual-final` mix feeding the LM head. The Runtime sizes the stream and indexer weights (`qwen4_exp_residual_streams_and_indexer_derive_their_weight_shapes`) and the HF loader reads the configuration and tensor names (`qwen4_exp_declares_streams_embeddings_indexer_gate_and_experts`, `normalizes_qwen4_exp_tensors`).
  - [x] The Component builds each indexed layer's selection: the indexer's query projection, per-head norm and rotary, the raw key projection appended to the layer's index store, `qsa-select`, and the attention's fourth input. The dense-attention limit of 2,051 tokens is gone. The Component still refuses Qwen4-Exp as a segment of a graph (a segment would hand the streams to the next one).
  - [x] Tiny `qwen4_exp` bundles against Transformers 5.23 on the Reference CPU and the optimized CPU Provider (`tests_qwen4_exp_logits`; `fixtures/qwen4_exp/`): 4 layers (two gated-delta, two gated attention with an indexer), 4 streams, 4 experts with a gated shared expert, 18-token prompt and 12 greedy steps. The `silu` gate differs from Transformers' logits by at most 1.7e-6 (3.7e-6 on cpu-native) and the `sigmoid` gate by 2.1e-6, with the same tokens.
  - [x] The same with an n-gram embedding in layer 0 (`fixtures/qwen4_exp/ple`: 16 hashed heads, convolution kernel 4, dilation 3, the table in four shards): the Component adds the embedding to every stream before the layer's first block, with its token context and convolution history as recurrent states. The context is held relative to the end token (so a new sequence's zero state is the end-token fill) and the largest logit difference from Transformers is 3.0e-7 on the Reference CPU and 1.8e-6 on cpu-native.
  - [x] An indexer that prunes (`fixtures/qwen4_exp/prune`: budget 8 in blocks of 2, so a query keeps at most 9 tokens): the same 4-layer bundle with other weights, an 18-token prompt and 12 greedy steps. Pruning moves Transformers' own logits by 0.08 to 0.64 from the tenth position (the same weights with a budget of 64), and the Component matches Transformers within 1.2e-6 on the Reference CPU Provider and 1.8e-6 on the optimized CPU Provider (`a_qwen4_exp_pruning_indexer_bundle_matches_transformers`), the prefill's and every decode step's selection included.

## 4. Expert and table residency

- [ ] 4.1 Disk-mapped and RAM expert tiers under the residency budget (task #41, `operate-budgeted-weight-residency`). Design D11: expert tables mapped, never staged; a gathered `moe-experts` form. CPU Providers first.
  - [x] Expert tables: a layer's stacked expert tensors (`moe.experts_{gate,up,down}_proj`, block-quantized, transposed storage) are offered to the Provider as `ExpertTable`s over the loader's read-only mapping instead of staged, when the Provider says it `reads_expert_tables()`; a source that cannot map, or a Provider that does not read tables (the Reference one), has them staged whole as before. A table is a weight resource of the Provider, accounted as one page (4,096 bytes) against the residency budget, not the 1.2 to 1.5 MB an expert takes.
  - [x] ~~The gathered `moe-experts` form~~ Not needed, and not built (D11, "What was built"): the operator is unchanged, and the Provider that holds the tables computes the dense node by reading the experts the router chose, so the Reference semantics stay the one definition of the operator.
  - [x] The optimized CPU Provider's `moe-experts` takes the router's choice (`moe_route`, the shared semantics), groups the step's tokens by expert, hints the chosen experts (`WILLNEED` on a mapping) and reads each chosen expert's three matrices once per step, whatever the number of tokens that chose it. A graph that is not the plain form (a sigmoid-routed or non-`silu` one) is declined and run dense.
  - [x] The export-convention GGUF with block-quantized experts (`gguf_experts`: 16 experts of width 64, `Q8_0` gate and `Q4_0` up and down) matches `transformers` on both CPU Providers (4.6e-6 and 4.3e-6), with all twelve expert tensors mapped, none read whole, and 649,600 bytes of experts read against the 3,440,640 that every expert at every step would take (at most 680,960, the chosen experts alone). The Hugging Face `stacked` bundle holds `f32` experts, which are not a packed form, so it is staged and unchanged.
  - [x] The real export on the CPU Providers of the runner: the first tokens, the bytes read a token and the time, as the baseline of 4.2. Run 46627542343 of `.github/workflows/qwen4exp-real-export.yml` (arc-gpu-magnetar, i7-7700 with 8 threads, 31 GB RAM; the job does not use the GPUs): the IQ2_XS export, `The capital of France is`, generates ` Paris. The capital of Germany is Berlin` (8 greedy tokens, finite logits). 144 expert tensors are mapped as tables and none is read whole; the n-gram table is mapped. Ingestion 316 s (the loader hashes 68 GB), loading 6.9 s. Prefill of the 6-token prompt 30.2 s (2.23 GB of experts read); each decode step 11.6 to 13.3 s (median 12.5 s, 0.08 tokens/s) and exactly 692,480,000 bytes of experts: 480 experts, 10 in each of 48 layers, whatever the step. The process peaks at 7.9 GiB and the page cache at 24 GiB of the 35.5 GB of experts. Strata's reference (23.3 tokens/s, 1.15 s first token) is about 290 times faster. Where the 12 s go (the experts' IQ2/IQ1 matmuls, the 3.8 GB read at every token, the page cache) is not measured yet. One run, short prompt, no numerical reference at this size.
- [ ] 4.2 Adaptive GPU expert cache sized to free VRAM, with hit-rate observations.
- [ ] 4.3 CPU computation of expert misses in place (`enforce-local-multigpu-and-expert-placement`).
- [ ] 4.4 N-gram table rows read on demand, never admitted whole (design D8).
  - [x] `ngram-embedding` takes `gathered_rows` (feature `ngram-embedding-gathered-rows`): Reference semantics, catalog and both CPU Providers advertise it (the shared hyper-stream entry point computes it, so cpu-native needs no kernel). `the_gathered_ngram_rows_equal_the_dense_lookup` checks that the rows named by the operator's own `row_ids`, handed over gathered, give the dense lookup's embeddings and next context bit for bit, and that a wrong row count is refused.
  - [x] The Runtime side of the mapping: `ProductionArtifactPayloadSource::map_payload` and the `MappedPayload` contract (no `unsafe`, no path or handle; the source that maps owns its file, so the payload source need not be retained), `RowTable` (rows read in order, converted from `f32`, `f16` or `bf16`, and `prefetch` merging the rows' pages into sorted spans), tables kept on the instance beside its weight bindings (`row_table`), and `stream_materialize_model_instance_weights_with_row_tables`, which maps the tables a manifest's n-gram layers name (`row_addressed_tables`) instead of staging them. A source that cannot map a table stages it whole; one whose mapping fails fails the load. The instance is ready with the table bound only as a row table.
  - [x] The Hugging Face loader maps (Magnetar-loader-HuggingFace#32): a `memmap2` mapping of a range of a weight file (`mapping.rs`, the crate's only `unsafe`, with `#![deny(unsafe_code)]` elsewhere), a table's shards read as one in shard order, the digest of a range that declares one hashed in 1 MiB blocks, `madvise(WILLNEED)` for `prefetch` on Unix. A quantized, transposed or computed tensor has no bytes to map and is read whole as before; the transposing and derived-`lm_head` wrappers forward the request for every other tensor. `a_qwen4_exp_ngram_table_is_mapped_from_the_bundle_files` runs the `ple` bundle through that real mapping with nothing in between: the loader maps its one table, the Runtime never reads it whole, and the logits are `transformers`'.
  - [x] The first-native executor (`row_gather`): at the start of a step it computes the row ids of every `ngram-embedding` node that reads a row table from the step's token ids and one layer's context, hints all of them to their mappings at once, and at each node reads its rows as the third input and dispatches the node with `gathered_rows` (design D8, "One prefetch per step" and "Dispatch"). Its unit tests check that the rows are those the operator's own hash names in (token, head) order, that each is in a hinted span, that a dense step plans nothing, that a wrong context or a table shorter than the hash needs is refused, and where the tokens and context come from. A captured step cannot name its rows and runs per node.
  - [x] A head's row count is looked up in a kept sequence of primes, not searched again from the base for each layer and step (`the_head_row_counts_are_the_primes_a_direct_search_finds`).
  - [x] The `ple` bundle matches `transformers` with its table mapped (in memory, by a test payload source): the instance holds no resource for it, the Runtime never reads it whole, rows are read from the mapping and hinted first (`a_qwen4_exp_ngram_table_read_by_row_matches_transformers`, on both CPU Providers).
  - [x] Decode time with the table read by row against the same table staged whole, through the loader's real mapping (`an_ngram_table_read_by_row_is_measured_against_one_staged_whole`, ignored, with tables of 245 MB and 820 MB made by `make_tiny_qwen4_exp.py ... big`): 19 to 24 ms a token by row against 520 to 704 ms staged whole (27 to 29 times), a model load of 24 ms against 1.3 to 1.5 s, and the 820 MB table, past the operator's 67 million element cap, runs only by row. A cold page cache is within the noise at 16 rows a token (design D8, "Measured through the whole stack").
  - [x] The loader hashes every tensor while it reads a bundle (a shard's digest and each tensor's, in blocks, so memory stays bounded), a full read of the weights at every load. Measured with a release build: SHA-256 runs at about 1 GB/s on one core and 2.2 GB/s on four (the 19 s for 820 MB was an unoptimized build). Decided: the digest stays whole (it is the trust anchor, and a mapped table cannot be checked again row by row), and the shards are read and hashed side by side, in shard order, with the first bad shard's error (Magnetar-loader-HuggingFace#33; `many_shards_are_parsed_in_parallel_and_keep_their_order`, `the_error_of_several_bad_shards_is_the_first_in_shard_order`). Design D8, "What the measurement also showed".

## 5. Loaders

- [ ] 5.1 GGUF: the ISTA-DASLab Qwen3.8-Flash-Next export (architecture keys, tensor types, n-gram file).
  - [x] The export's headers read and recorded (design D9): metadata keys, the 1,224 tensors and their types, the two files, and what the F32 data shows (`ssm_a` is `-exp(A_log)`; norm weights are effective multipliers). `tools/gguf_inventory.py` reproduces it from the first 48 MiB of a file or URL.
  - [x] The n-gram hash and row layout equal the operator's derivation (primes, offsets, multipliers for seed 1234, vocabulary 248,320).
  - [x] `loaders/gguf` reads a split file set (`split.no`, `split.count`): the n-gram table lives in the second file. `model.gguf` alone, or a llama.cpp set (`<name>-00001-of-0000N.gguf`...) found in the directory; each shard declares its place, the tensors add up to `split.tensors.count`, a tensor in two files is refused, and the manifest is anchored on every file's digest.
  - [x] The value heads' tiled order (D10): the `gated-delta-mixer`'s `value_head_order` attribute and feature on the shared semantics, the Reference CPU, the optimized CPU Provider and the CUDA kernel, with the equivalence test (a tiled checkpoint is the grouped one permuted); `DecoderExtensions::tiled_value_heads` and the graph builder's per-session node attribute defaults carry it from the loader to the Component's nodes. The CUDA kernel's test (`gated_delta_mixer_matches_reference_cpu_across_steps`) runs on a GPU.
  - [x] `loaders/gguf` reads the `qwen4exp` keys into the architecture configuration (`hyper-connections`, `ngram-embeddings`, `token-selection`, `linear-attention-gate`, experts with a shared expert, the layer pattern from `full_attention_interval`) and checks the three hash arrays against the derivation.
  - [x] Its tensors take the names `loaders/huggingface` gives the same weights (`linear_attn.in_qkv`, `attn_hyper.down`, `ple.key`...; `normalize_qwen4exp_tensor_name`, checked on each kind of tensor of the export), with the conversions: `a_log = ln(-ssm_a)` and the norm offset subtracted where the Component adds it (`qwen4exp_values.rs`, tested on a small file). The fused `attn_q` needs none (D9: it is the Hugging Face order already). The stacked experts reach the Component through the readers `qwen2moe` already has; the whole file's logits against Transformers are the item below.
  - [x] A tiny `qwen4_exp` GGUF written from a Hugging Face bundle (`fixtures/qwen4_exp/gguf/`, `make_qwen4_exp_gguf.py`: the export's names and keys, tiled value heads, `ssm_a`, norms stored as `1 + w`, the n-gram table outside the blocks) generates the same tokens as `transformers` and matches its logits to 1.8e-6 on the Reference CPU Provider and 2.6e-6 on the optimized one (`tests_qwen4_exp_logits`), also with the n-gram table mapped and read by row. Declaring the heads grouped, or leaving the norms or the decay as stored, each fails it. The Component's manifest declares the family `qwen4exp`.
  - [x] Packed formats the export needs and Magnetar lacked: Strata's `Q2_0` (type 42, 64 values in 18 bytes) and `IQ1_M` (type 29). Format, dequantization (checked bit for bit against gguf-py on real blocks of the export: three `IQ1_M` super-blocks, four `Q2_0` blocks repacked to `Q4_0` as Strata does), `formats/gguf` and `loaders/gguf` types and block sizes, and the optimized CPU Provider's runs. `Q2_0` fits the CPU runs as two 32-value runs of `code - 1`; `IQ1_M` folds its `+-1/8` group offset into the integer run (`q = 8 * grid +- 1`, scale `dl / 8`), the same product. The CUDA Provider declines both until 3.2's kernels (the Runtime then hands it the weight dequantized).
  - [x] The n-gram table read by row from a packed `IQ4_NL` tensor: `RowTable` decodes `IQ4_NL` rows (160 values, 5 blocks, 90 bytes), and `loaders/gguf` maps the tensor read-only from its own file through every wrapper. A test reads rows of a small table through the whole stack.
- [ ] 5.2 Hugging Face: `qwen4_exp` configuration and tensor names.
  - [x] Configuration (residual streams, n-gram embeddings, indexer, gate, experts in every layer with the default routing; no dense MLP width) and the names of the stream mixers, indexer, shared expert and its gate (which is read as `[in, out]`), checked on a Transformers `save_pretrained` bundle with per-expert tensors.
  - [x] The n-gram embedding's table shards stacked in order into one table, its projections, norms and depthwise convolution named and shaped, and its integer hash buffers (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) left out: the operator derives them from the configuration, and its primes and multipliers equal Transformers' (3.4).
  - [x] The indexer's fused `index_qk_proj` is split by rows into `index_q_proj` (the query heads) and `index_k_proj` (the key head), so the Component applies each by itself (`a_fused_indexer_projection_is_split_into_queries_and_key`; an inconsistent or undeclared indexer is refused).
  - [x] Stacked routed experts (`mlp.experts.gate_up_proj` `[E, 2I, H]`, each expert's gate rows before its up rows, and `mlp.experts.down_proj` `[E, H, I]`), the layout `transformers` holds in memory. The loader restacks them like Gemma 4's, with no change: `fixtures/qwen4_exp/stacked` is the `dense` bundle rewritten that way (`stack_qwen4_exp_experts.py`; `transformers` generates the same 12 tokens from it) and matches `transformers` within 1.7e-6 on the Reference CPU Provider and 4.5e-6 on the optimized one (`a_qwen4_exp_stacked_experts_bundle_matches_transformers`). Which layout the real checkpoint uses is unknown until its header is read: the model card names no modeling file (design D7), so both layouts are covered.

## 6. Qualification against Strata

- [ ] 6.1 Review the qwen-community-1.0 license for CI downloads.
- [ ] 6.2 Benchmark GPU suite running Magnetar on the Strata protocol (`strata_bench.py` prompts, context 8192, IQ2_XS).
- [ ] 6.3 Record decode, TTFT and 4K prefill against the reference (23.3 tokens/s, 1.15 s, 353 tokens/s), with placement, hit rate and memory.

## 7. Drafting

- [ ] 7.1 MTP drafting with per-token recurrent state snapshots for verification (`verify-speculative-and-mtp-generation`).
