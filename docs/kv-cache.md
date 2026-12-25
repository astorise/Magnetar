# KV Cache Model

The KV cache is Runtime-owned inference state for reusable transformer
attention key/value data. It is not an Inference Session, Model Artifact,
Provider handle, Device handle, Scheduler state, raw model buffer, prompt store,
or prefix-cache index.

Runtime owns KV cache identity, lifecycle, compatibility validation, memory
accounting, residency, Resource Affinity, policy, cleanup, and redacted
observability.

## Scope

KV cache scope is explicit:

- `operation`: cache exists for one generation operation.
- `session`: cache is tied to an Inference Session policy and lifecycle.
- `model-instance`: cache is tied to a loaded model context.
- `prefix-cache`: cache may be reused through a future prefix-cache index.
- `batch-slot`: cache is assigned to a future batching slot.
- `runtime-cache`: cache may outlive the immediate owner under Runtime policy.

## Lifecycle

KV cache lifecycle is represented by stable states:

- `allocating`: memory or provider resources are being reserved.
- `empty`: cache exists without usable token state.
- `prefilling`: prompt tokens are populating the cache.
- `ready`: cache can be reused for decode.
- `active`: cache is being read or appended.
- `sealed`: cache is read-only.
- `evicting`: cache cleanup has started.
- `evicted`: cache contents are unavailable.
- `invalid`: cache must not be reused.
- `released`: resources have been released.
- `failed`: creation or use failed.

Transitions are explicit. Terminal or invalid cache state cannot be silently
reused.

## Compatibility

Reuse requires compatibility across model identity, model architecture,
revision, tokenizer identity, tokenizer vocabulary, prefix fingerprint,
position encoding, attention implementation, layout, dtype, quantization,
Provider/Device residency, Resource Affinity, and policy.

Mismatches are reported through structured `KvCacheError` categories such as
`CacheModelMismatch`, `CacheTokenizerMismatch`, `CachePromptMismatch`,
`CacheDTypeMismatch`, `CacheProviderMismatch`, and `CacheDeviceMismatch`.

## Prefix Fingerprint

Prefix fingerprints are derived from validated token IDs plus relevant model
and tokenizer metadata. They do not include raw prompt text by default and do
not grant authority by themselves.

Prefix-cache indexing remains a future policy layer around KV cache state.

## Memory

KV cache allocations use `MemoryAllocationClass::KvCache` and are requested
through `MemoryManager`. Layout metadata records storage dtype, compute dtype,
capacity, current token length, batch and sequence dimensions, position range,
and contiguous, paged, block-based, or provider-opaque layout shape.

Runtime releases associated Memory Manager allocations when KV cache resources
are evicted, released, or cleaned up through session close or expiry.

## Stored Precision

A model's K and V histories are stored as `f32` unless another precision is
asked for. The graph does not change: `kv-write` still takes f32 rows, and
`attention` gives what it would give on f32 rows equal to the stored values.
**`f32` is the default on every Provider.** Every other precision is an option
that costs quality; which one is acceptable depends on the checkpoint.

| Precision | Bytes a head's row of `d` values | Head widths | Under f32, `d` = 128 |
|---|---|---|---|
| `f32` | `4 d` | any | 1x |
| `bf16` | `2 d` | any | 2.0x |
| `q8_0` | `34 d / 32` | multiples of 32 | 3.8x |
| `q4_0` | `18 d / 32` | multiples of 32 | 7.1x |
| `q2_0` | `10 d / 32` | multiples of 32 | 12.8x |
| `tq4` | `d / 2 + 4` | powers of two from 8 | 7.5x |
| `tq3` | `3 d / 8 + 4` | powers of two from 8 | 9.8x |

The CUDA Provider and the Reference CPU store `bf16`, `q8_0`, `q4_0`, `tq4` and
`tq3`; only the Reference CPU stores `q2_0`. The CPU Provider accepts `tq4`
and `tq3` but keeps the rounded values in `f32`: it shows their effect on a
model's output and saves no memory.

### Asking for a precision

- **For the process:** `MAGNETAR_KV_PRECISION` names K and V;
  `MAGNETAR_KV_PRECISION_K` and `MAGNETAR_KV_PRECISION_V` go before it for their
  own role. A name that is not in the table stops the model's load.
- **For a loaded model:** `ProductionLoadedModel::request_kv_precisions`, before
  its first prefill.
- **For one request:** `GenerationParameters::with_kv_precisions`. Requests that
  reuse a prefix or speculate refuse it.

A precision the Provider does not advertise, or that a layer's head width does
not allow, falls back to `f32` for that role. The reason is printed on standard
error (`[kv precision] ...`); for a precision asked for the process or the model,
`ProductionLoadedModel::kv_precision_resolution` also returns it.

A `tq4` or `tq3` store keeps its first 1,024 rows in f32 as well;
`MAGNETAR_KV_EXACT_ROWS` changes that number, and 0 keeps none.

A history is only continued in the precision it was written in: the precision is
part of its layout metadata and of its compatibility key.

### Memory

A token takes, over the layers that keep a history of their own:

```text
sum over layers of  K heads x bytes(K precision, K head width)
                  + V heads x bytes(V precision, V head width)
```

| Bytes a token, K and V alike | `f32` | `bf16` | `q8_0` | `tq4` | `tq3` |
|---|---|---|---|---|---|
| Qwen2.5 0.5B (24 layers x 2 heads x 64) | 24,576 | 12,288 | 6,528 | 3,456 | 2,688 |
| Llama 3.2 1B (16 x 8 x 64) | 65,536 | 32,768 | 17,408 | 9,216 | 7,168 |
| Mistral 7B (32 x 8 x 128) | 262,144 | 131,072 | 69,632 | 34,816 | 26,624 |

A store holds its whole capacity from the start, not only the tokens written so
far. The f32 head of a TurboQuant store comes on top: `min(rows, capacity)` times
the f32 bytes a token. `ProductionLoadedModel::kv_bytes_per_token` and
`kv_context_tokens_within` give these figures for a loaded model, without that
head. Stores that outlive their request stay in a pool of at most
`MAGNETAR_KV_POOL_BYTES` bytes, 1 GiB by default.

### Measured quality

On the CUDA Provider, against f32, over the 128 tokens that follow each text. An
option may change the perplexity by 2 % at most. A default may change it by 0.5 %
at most and must also keep f32's greedy tokens on every text, which none of these
does ([`owner-decisions.md`](owner-decisions.md), A3).

| Checkpoint | K / V | Under f32 | Perplexity change at 512 / 4,096 / 16,384 tokens | Texts of 512 tokens with f32's greedy tokens | An option? |
|---|---|---|---|---|---|
| Mistral 7B `Q4_K_M` | `bf16` / `bf16` | 2.0x | -0.04 / +0.15 / -0.01 % (*) | 34 of 48 (*) | yes |
| | `q8_0` / `q8_0` | 3.8x | -0.01 / -0.04 % (*) / not measured | 28 of 48 (*) | yes, up to 4,096 tokens |
| | `bf16` / `q8_0` | 2.6x | +0.01 / -0.02 % / not measured | 33 of 48 | yes, up to 4,096 tokens |
| | `bf16` / `q4_0` | 3.1x | -0.07 / -0.10 / +0.22 % | 15 of 48 | yes |
| Qwen2.5 0.5B `Q8_0` | `bf16` / `bf16` | 2.0x | -0.02 / -0.16 / +0.55 % | 28 of 48 | yes |
| | `bf16` / `q8_0` | 2.6x | -0.04 / +0.03 / -0.43 % | 31 of 48 | yes |
| | `bf16` / `q4_0` | 3.1x | +0.59 / +1.14 / +0.44 % | 8 of 48 | yes |
| | `q8_0` / `q8_0` | 3.8x | +1.76 / +2.10 / +1.86 % | 9 of 48 | no |

(*) On an earlier set of texts, 600 tokens long instead of 512: these two rows do
not compare with the others. On Qwen2.5 0.5B it is K that needs the bits, not V.

On the CUDA Provider a decode step reads four choices in place: `bf16` for both
K and V, `q8_0` for both, and `bf16` K with `q8_0` or `q4_0` V. At 16,384 tokens
each takes 8 to 22 % less time a token than f32 on these two checkpoints. Any
other mix of `f32`, `bf16`, `q8_0` and `q4_0` is first expanded to f32 at every
step: on Qwen2.5 0.5B a step of the mixes measured took 19 to 35 % longer than
f32's (run 51453753006). Expanding changes nothing over the same stored values,
but the stored values are rounded: `q8_0` K beside f32 V moved that checkpoint's
perplexity by +1.86 % at 600 tokens, on the earlier texts.

Nothing here covers another checkpoint: measure it first, with the
`turboquant-kv-gains.yml` workflow. `tq4`, `tq3` and `q2_0` have not been
measured against these limits. The campaigns, with speeds, are in the design of
[`quantize-kv-history`](../openspec/changes/quantize-kv-history/design.md).

## Resource Affinity

KV cache residency implies Resource Affinity. Provider-owned or Device-bound
cache constrains future reuse. Runtime rejects incompatible placement or
requires explicit movement, rebuild, or rejection according to policy.

Clients cannot forge cache affinity. Runtime derives affinity from owned cache
state and validates requested placement against it.

## Provider And Device

Providers may own native KV cache resources, but raw provider cache handles stay
inside Runtime/Provider internals. Portable APIs expose only opaque Runtime
KV cache identity.

Device-bound cache cannot be used on another Device without explicit Runtime
movement or rebuild. Provider and Device unavailability, drain, pressure, or
reset can invalidate, evict, or block cache use according to policy.

## Session And Generation

Sessions may reference KV cache resources through `SessionPolicy::kv_cache_policy`
and `SessionResources::kv_cache`. Session policy controls cache budget, reuse,
sharing, persistence, privacy, and cleanup on close.

Generation creates or populates cache during prefill, reads and appends cache
during decode, and validates compatibility before reuse through Runtime-managed
cache references.

## Sealing

A sealed KV cache is read-only. It may be eligible for prefix reuse or sharing
when policy allows it. Mutation of sealed cache is rejected unless Runtime forks,
copies, references, or rebuilds according to capability and policy.

## Eviction

Eviction may be triggered by memory pressure, session close, TTL expiry, model
unload, Provider drain, Device unavailability, explicit release, policy change,
or Runtime shutdown. Eviction records redacted observations and releases Memory
Manager resources.

## Invalidation

Invalidation prevents reuse. Causes include model mismatch, tokenizer mismatch,
prompt mismatch, position mismatch, dtype/layout mismatch, Provider or Device
loss, corruption detection, cancellation policy, generation error, session
policy change, and Runtime shutdown.

## Cancellation

Cancellation policy defines whether partially populated cache is released,
invalidated, retained, sealed up to a valid prefix, moved to future prefix-cache
policy, or quarantined for diagnostics. Conservative policy releases or
invalidates partial state by default.

## Privacy

KV cache is sensitive inference state because it is derived from prompts.
Runtime does not expose raw cache content, raw prompt text, or raw provider
handles by default. Observability is redacted and cache sharing requires
explicit policy.

Components do not receive raw KV cache contents or provider-native handles.

## Browser Compatibility

The KV cache model is platform-neutral. Browser targets may use reduced support
based on WebAssembly linear memory, browser memory limits, and future WebGPU
buffers. Unsupported features return structured errors and do not require
Wasmtime or native Provider loading.

## Non-Goals

This model does not define the full prefix-cache index, continuous batching,
paged-attention implementation, provider-specific KV cache ABI, remote or
distributed cache storage, cross-node movement, persistent cache across Runtime
restarts, sampling behavior, chat history storage, or raw cache export.
