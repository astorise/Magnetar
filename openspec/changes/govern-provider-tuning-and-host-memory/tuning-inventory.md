# Tuning inventory and classification (tasks 1.1 to 1.4)

Status: written on 2026-12-16 in the worktree of branch `worktree-agent-a106a03b4d13f9daa`,
which merges `claude/eager-babbage-qa4su4` (owner decisions in `docs/owner-decisions.md`).
No code of any `MAGNETAR_*` variable is migrated here: this document decides where each
value belongs (owner decision F10) and records what the code does today.

Rule applied (F10): a variable that sets a memory or performance budget becomes a field of
`RuntimeConfig::tuning` (`magnetar-runtime/src/tuning_policy.rs`); a diagnostic stays an
environment switch. Where a variable is neither (a path, a kill switch), the row says so and
states the reason.

## 1.1 Hand-off method (decided)

- Trait: `ProviderExecutionApi` in `magnetar-provider-api/src/provider_api.rs`.
- Method: `fn apply_host_memory_quota(&self, quota: &HostMemoryQuota) -> Result<(), ProviderExecutionError>`,
  additive, default `Ok(())`. A Provider that pins nothing ignores the quota; one that pins
  overrides it.
- Quota type: `HostMemoryQuota` in `magnetar-provider-api/src/host_memory.rs` (bound
  `Option<u64>`, one share per `DeviceId`, validated by `HostMemoryQuota::new`).
- Accounting helper for a Provider that pins: `HostMemoryLedger` (same module), whose
  `reserve` checks the device share, then the bound, before counting anything.
- Call site: `apply_production_host_memory_quota` in
  `magnetar-runtime/src/first_native_runtime/production.rs`, called before
  `apply_production_layer_placement` and therefore before any weight write or pinned allocation.
- Free-memory query (H1): `fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64>` on the
  `Provider` trait, default `None` (unknown).

## 1.2 Who allocates (decided: P3, the Provider allocates, enforces and reports)

Grep of this checkout for `alloc_pinned`, `cuMemHostAlloc`, `cuMemHostRegister`, `mlock`,
`hipHost`, `PinnedHostSlice`: no match. The CUDA Provider (`providers/cuda`) is not present in
this checkout, so its three sites (`expert_arena.rs`, `host_tier.rs`, `host_signal.rs`) are taken
from `design.md`, read on 2026-12-13, and are not re-verified here. Page-locking needs the Device's
CUDA context, which the Provider holds, so the Provider keeps the allocation and the Runtime keeps
the budget. The Runtime side of the reporting is built (task 2.4): `ProviderExecutionApi::reported_pinned_host_bytes`
and `MemoryManager::set_reported_pinned_bytes`, counted in its pinned limit without a second count.
The CUDA Provider must call its ledger on each pinned allocation; that is outside this checkout.

## 1.4 Where the explicit configuration is declared (decided)

`RuntimeConfig::tuning` (a typed field, default = no change). A Component manifest default is
not built (F9 allows it later; it would be overridden by the field, never the reverse).
Environment overrides keep their present names and meanings and are read where they are read
today; the precedence "explicit, then environment, then default" of P4 is not yet applied to
the migrated values (none are migrated).

## 1.3 Inventory of `MAGNETAR_*` names read by production code in this checkout

Names found by `grep` of string literals in `magnetar-runtime/src`, `magnetar-provider-api/src`,
`magnetar-graph/src`, `magnetar-kernel/src`, `magnetar-engine/src`, `magnetar-model/src`
(test files excluded). `MAGNETAR_RUNTIME_VERSION` is a constant, never read from the
environment, and is not listed.

| Variable | Read at | Type and unit | Default when unset | Class | Decision (F10) | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `MAGNETAR_KV_POOL_BYTES` | `runtime/.../kv_pool.rs` (`KvStorePool::default`) | bytes | 1 GiB (`DEFAULT_KV_POOL_BYTES`) | size | policy field `memory` | Unit read as bytes. Which memory it bounds (host or Device) is read as Device: it bounds the pool of KV stores that the Provider holds. Not confirmed by a run. |
| `MAGNETAR_PREFILL_REPLAY_BYTES` | `runtime/.../engine.rs` (`StepReplay::default`) | bytes | 1 GiB (`DEFAULT_PREFILL_INTERMEDIATE_BYTES`) | size | policy field `memory` | Read as Device: it is compared with the sizes of the bucket namespaces' tensor residencies on the Provider. Not confirmed by a run. |
| `MAGNETAR_KV_EXACT_ROWS` | `runtime/.../kv_pool.rs` (`KvPrecisions::from_env`) | rows | 1024 (`DEFAULT_KV_EXACT_ROWS`) | count | policy field, precision group | A malformed value is an error (not a silent default). Keep that behaviour in the field's validation. |
| `MAGNETAR_KV_PRECISION`, `_K`, `_V` | `runtime/.../kv_pool.rs` (`KvPrecisions::from_env`) | format name | the type's default, `f32` (owner decision B1 keeps it) | mode | policy field, precision group | An unknown name is an error. `q8_0` is not a default until the campaign passes. |
| `MAGNETAR_PREFILL_CHUNK` | `runtime/.../prefill_chunks.rs` | tokens (`0` = off) | 2048 | size | policy field `performance` | Bounds the activation of one pass, so it is also a memory value. |
| `MAGNETAR_PREFILL_BUCKETS` | `runtime/.../production.rs`, `prefill_buckets.rs` | comma list of rows | `8,16,24,32,40,48,56,64,96,128` | list | policy field `performance` | The doc comment of `set_prefill_buckets` still gives 16, 32, 64, 128 (design, Inventory). Fix the comment when migrated. |
| `MAGNETAR_PREFILL_REPLAY` | `runtime/.../production.rs`, `prefill_buckets.rs` | switch, `0` = off | on | switch | policy field `performance` | |
| `MAGNETAR_DECODE_PROGRAM` | `runtime/.../engine.rs` | switch, `0` = off | on | switch | policy field `performance` | |
| `MAGNETAR_MULTI_GPU` | `runtime/.../production.rs` | mode, `tensor` | any other value or unset: layer placement | mode | policy field `topology` | Chooses the parallel mode for several Devices. |
| `MAGNETAR_LAYER_PLACEMENT` | `provider-api/src/layer_placement.rs` | policy text | the Runtime's default policy | mode | policy field `topology` | Already Runtime-side. The pattern of P1 for the Runtime's own config. |
| `MAGNETAR_LAYER_PLACEMENT_SHARES` | `provider-api/src/layer_placement.rs` | list of shares per Device | equal split | list (budget share) | policy field `memory`, per Device | Same meaning as `device_shares` of `TuningPolicy`; the two must be unified when this moves (design, Boundaries). Not migrated here. |
| `MAGNETAR_QWEN_COMPONENT_PATH` | `runtime/.../production.rs` | path | none | path | **stays environment** | Not a tuning value: it locates an artifact. Its explicit form is the Component configuration (C7), a separate change. |
| `MAGNETAR_DISABLE_SPECULATION` | `runtime/src/speculative_generation.rs` | switch | speculation on | kill switch | **stays environment** | Operational kill switch, used to turn a feature off without a configuration. To confirm with the owner: if it is moved, the environment must keep working as an override. |
| `MAGNETAR_STEP_CAPTURE_TRACE` | `runtime/.../graph_execution.rs`; also read by the CUDA Provider | switch, `1` = on | off | diagnostic | **stays environment** | Shared with the CUDA Provider. Diagnostics are not tuning values (proposal). |

Totals for this checkout: 16 names (`MAGNETAR_KV_PRECISION`, `_K` and `_V` are three of them).
13 move to the policy in a later step; 3 stay environment (`MAGNETAR_QWEN_COMPONENT_PATH`,
`MAGNETAR_DISABLE_SPECULATION`, `MAGNETAR_STEP_CAPTURE_TRACE`, the last a diagnostic).

### CUDA Provider (not in this checkout; from `design.md`, read on 2026-12-13)

The design records 28 distinct names in `providers/cuda`, test hooks excluded: 22 to tune
(4 sizes, 3 counts, 3 modes, 11 switches, 1 path) and 6 diagnostics (`EXPERT_TRACE`,
`HOST_TIMINGS`, `NODE_EVENTS`, `SYNC_NODES`, `TRACE_MEMORY`, `STEP_CAPTURE_TRACE`). The
design's table of 11 values (cache bytes, host tier MiB, packed matmul rows, routed stuck
seconds, ring, expert readers, prompt readers, KV pool, prefill replay, KV exact rows, prefill
chunk) is the source of the sizes and counts; the remaining names must be listed row by row
when the CUDA checkout is available. Task 1.3 stays open for that reason.

## Open decisions named by this inventory

1. `MAGNETAR_DISABLE_SPECULATION`: kill switch (environment) or policy switch. Proposed:
   environment, pending the owner.
2. Whether `MAGNETAR_KV_POOL_BYTES` and `MAGNETAR_PREFILL_REPLAY_BYTES` count Device bytes
   (read here as Device) must be confirmed by a run before they join the Device share.
3. The unified `device_shares` of the policy and `MAGNETAR_LAYER_PLACEMENT_SHARES`.
