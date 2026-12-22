## 1. Runtime

- [x] 1.1 KV precision policy: instance setting, request override, `MAGNETAR_KV_PRECISION` (K and V), resolution against Provider advertisements with recorded fallback, `f32` default.
- [x] 1.2 Memory Manager admission at the Provider-reported stored size; conformance test that admitted and allocated sizes match.
- [x] 1.3 Precision in KV layout metadata and the compatibility key; prefix reuse and resumed sessions reject a precision mismatch.
- [x] 1.4 Report the precision, bytes per token and longest admitted context in qualification outputs.

## 2. CUDA Provider: bf16

- [ ] 2.1 `bf16` stores: `kv-write` rounding, capture-safe at the advancing offset; download/expand to f32.
- [ ] 2.2 Attention variants (split-KV decode, grouped-query 64/128, block, tiled, Tensor Core prefill) reading `bf16` K and V into their shared tiles.
- [ ] 2.3 Conformance against the Reference CPU on the dequantized history, 1-4,096 keys, causal and windowed, decode and prefill, captured and uncaptured.

## 3. CUDA Provider: q8_0 (then q4_0)

- [ ] 3.1 `q8_0` stores (payload and aligned scale arrays), quantizing `kv-write`.
- [ ] 3.2 Dequantizing attention variants; measure an int8 `q . k` (`__dp4a`) decode variant and keep it only if faster within thresholds.
- [ ] 3.3 Conformance as in 2.3; K and V precisions independent.
- [ ] 3.4 `q4_0` V (and optionally K) after the `q8_0` campaign.

## 4. Qualification

- [ ] 4.1 Campaigns at 512/4,096/16,384 tokens for Qwen2.5-0.5B/1.5B, Llama 3.2 1B, Mistral 7B: logit error, greedy agreement over 128 tokens, perplexity proxy, VRAM per token, longest admitted context on 12 GB, TPOT, TTFT, per precision against `f32`.
- [ ] 4.2 Declare thresholds; promote a default per Provider only when every profile passes; record evidence in this design.
- [ ] 4.3 Tensor-parallel and layer-segment runs with quantized KV (Mistral 7B on two GPUs).

## 5. Documentation

- [ ] 5.1 Document the precisions, controls, memory formulas, measured quality per model and the default.
- [x] 5.2 Point `quantize-and-tier-kv-storage` D08 at this change.

Evidence for 1.2 (2026-12-22, worktree `vibe/kv-history-12` on origin/main 5c407546, local `CARGO_TARGET_DIR`, nothing pushed). The admission path is `first_native_runtime/graph_execution.rs:2654-2715`: a new non-f32 KV store is admitted through the Memory Manager at `provider.kv_store_stored_bytes(...)` (the Provider-reported stored size, `magnetar-provider-api/src/provider_api.rs:585-601`, whose doc cites this task) via `admit_kernel_output_bytes` (`magnetar-graph/src/memory.rs:4045-4073`), then created by the Provider in that precision with `write_zeroed_kv_store_with_exact_head`. Executed proofs:
- `cargo test -p magnetar-runtime --no-default-features --lib kv_pool` -- 16 passed, 0 failed, including the new conformance test `first_native_runtime::kv_pool::tests::a_compact_store_is_admitted_at_its_providers_reported_stored_size` (`first_native_runtime/kv_pool/tests.rs`): a bf16 request prefill, then for every K and V store of the pooled set -- the Provider created the store in bf16 (`ReferenceCpuExecutor::kv_store_precision`), the Memory Manager ledger allocation's `size_bytes` equals `kv_store_stored_bytes` called through the same `Arc<dyn ProviderExecutionApi>` the dispatch admitted with, and the admitted size is below the logical f32 descriptor's size. Admitted == Provider-reported == the store the Provider allocated in that precision.
- `cargo test -p magnetar-provider-api` -- 89 passed, 0 failed, including `kv_block_codec::tests::stored_bytes_are_the_bytes_the_codec_writes` (bf16, q8_0, q4_0, q2_0: `stored_bytes` equals the bytes `encode_kv_row` actually writes) and `turboquant::tests::stored_sizes_are_the_bytes_the_codec_packs` (Tq3/Tq4 with exact heads): the reported size equals the bytes the store occupies.
- Full `cargo test -p magnetar-runtime --no-default-features --lib`: 1905 passed, 12 failed; the same 12 fail on the untouched origin/main tree (verified by stashing this change: 1904 passed, same 12) -- pre-existing failures in `engine::tests::step_tests` (2) and `prefill_buckets::tests` (10), unrelated to 1.2.
- Not run locally: the wasmtime-gated `first_native_runtime::production::tests::a_request_kv_override_admits_its_stores_at_their_stored_size` (`production/tests.rs:230`, pool bytes == stored size for F32/Bf16/Q8_0/Q4_0/Q2_0 plus a request override); a local wasmtime build is too long. CI runs it on every PR: `quality.yml` "Run tests" (`cargo test --locked --workspace --all-targets`, default features) and "Test Wasmtime Component Engine".
- Caveat, honestly noted: the Reference CPU's default `kv_store_stored_bytes` is the same layout formula the Runtime computes, and it holds f32 host mirrors, so no executed test yet makes a Provider report a divergent layout; the dispatch calls the report through the trait object, so an overriding Provider is honored by construction, and the byte-level "allocated" half rests on the codec tests above.
