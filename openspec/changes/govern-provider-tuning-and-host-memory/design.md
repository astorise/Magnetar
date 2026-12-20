## Context

Stage A of [`explore-component-kernel-ir-and-device-routing`](../archive/2026-12-19-explore-component-kernel-ir-and-device-routing/design.md) (decisions D9 and D10, recorded on 2026-12-11 with the maintainer). It needs no spike and moves no performance number. It closes a safety gap that round 32 of [`support-qwen38-flash-next`](../support-qwen38-flash-next/design.md) hit, and it gives every later setting (tier size, reserve, layer split, CPU-lane share) one declared place.

What the code does today (read on 2026-12-13, Provider checkout `6ab6604`, Magnetar `main` `f9331ede`):

| Question | Answer | Where |
| --- | --- | --- |
| Who bounds pinned host memory? | The Runtime has a field, `max_pinned_host_bytes` (0 is unbounded, and the check only runs when it is above 0), and `allow_native_pinned_memory`. | `magnetar-graph/src/memory.rs`, `MemoryManagerConfig` |
| Does the CUDA Provider draw from it? | No. It page-locks through `alloc_pinned` in the arena's ring slots and in the host tier, and through `cuMemHostAlloc` in the host signal. | `providers/cuda/src/kernels/{expert_arena,host_tier,host_signal}.rs` |
| What caps a host tier? | 60 % of the smaller of `MemTotal` and the container's `memory.max`, for each tier. Each Device has its own cache and tier, and nothing sums them. | `host_tier.rs`, `safe_limit` and `share_of` |
| How are the CUDA Provider's values set? | 28 distinct `MAGNETAR_*` names in its sources, test hooks excluded: 6 diagnostics (`EXPERT_TRACE`, `HOST_TIMINGS`, `NODE_EVENTS`, `SYNC_NODES`, `TRACE_MEMORY`, `STEP_CAPTURE_TRACE`) and 22 values to tune. Some have a process-global setter (`set_host_tier_mib`, `set_look_ahead`, `set_packed_matmul_max_rows`, `set_expert_seed`), some a builder on one cache (`with_arena_budget`, `with_host_tier`, `with_ring`); the variable is read where the value is used. | `prefill_options.rs`, `expert_tables.rs`, `expert_seed.rs` |
| What is the pattern for a Runtime-owned decision? | The layer placement: the Runtime plans it, `ProviderExecutionApi::apply_layer_placement` hands it over before any weight is written, and a default method accepts "nothing to do". | `magnetar-provider-api/src/{layer_placement,provider_api}.rs` |
| Where does the Runtime already call the Provider before weights are written? | `apply_production_layer_placement` in `magnetar-runtime/src/first_native_runtime/production.rs`. It knows the Devices there, plans the layers and calls `apply_layer_placement`. The CUDA expert arena and the routed server (which owns the signal words) are both created lazily, ahead of the first expert node, after that call, so a quota handed at the same place arrives before any tier, ring slot or signal exists. | `production.rs` |
| Are there other page-locking calls? | None in the workspace or its submodules outside tests and examples: `alloc_pinned`, `cuMemHostAlloc`, `cuMemHostRegister`, `mlock`, `hipHost*` and `PinnedHostSlice` appear only in the three CUDA sites above. The S3 probe example (`examples/host_mapping_probe.rs`) calls `cuMemHostRegister` and is not production code. | grep on 2026-12-13 |
| What does a Device budget cover? | Weights, KV, workspace, transient, transfer buffer, headroom. No host-memory class, no expert tier, no miss queue. | `magnetar-runtime/src/multi_device_placement.rs`, `DeviceMemoryBudget` |

The Runtime's own `MAGNETAR_*` reads (13 distinct names in `magnetar-runtime`, test files and test hooks excluded, including `MAGNETAR_KV_POOL_BYTES` and `MAGNETAR_PREFILL_REPLAY_BYTES`; `MAGNETAR_STEP_CAPTURE_TRACE` is also among the CUDA Provider's six diagnostics) are not migrated here. Task 1.3 inventories them to decide whether they belong to the same policy.

## Inventory (task 1.3)

Read from the code on 2026-12-13, one row for each name; five rows were re-checked against the source (the cache reserves, the host tier's shift, the prefill buckets, the multi-capture switch). Classes of the names the CUDA Provider reads, corrected on 2026-12-19 from its source (the table of each name, its bounds and its decision is in `tuning-inventory.md`): 29 names, 2 sizes, 6 counts, 2 modes, 12 switches, 1 path (the seed) and 6 diagnostics. The first count (28, with 4 sizes) took into the Provider four of the Runtime's names in the table below. The 13 names of the Runtime: 4 sizes, 1 list (the prefill buckets), 4 modes, 2 switches, 1 path and 1 diagnostic shared with the Provider. The values that migrate first (task 3.4) are the sizes, then the counts:

| Value | Type and unit | Default when unset | Programmatic override |
| --- | --- | --- | --- |
| `MAGNETAR_CUDA_EXPERT_CACHE_BYTES` | bytes | free Device memory minus a reserve that depends on the reader (below) | `with_arena_budget`, `with_budget` |
| `MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB` | MiB, shifted to bytes at the read | 0 (tier off) | `set_host_tier_mib` (MiB), `with_host_tier` (bytes) |
| `MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS` | rows, must be above 0 | 64 | `set_packed_matmul_max_rows` |
| `MAGNETAR_CUDA_ROUTED_STUCK_SECONDS` | seconds, must be above 0 | 120 | none; read on every call |
| `MAGNETAR_CUDA_EXPERT_RING` | staging buffers | 64; below 16 is clamped to 16 | `with_ring` |
| `MAGNETAR_CUDA_EXPERT_READERS` | threads | adaptive: 3 warm, 8 cold; `0` means 16 | none |
| `MAGNETAR_CUDA_PROMPT_READERS` | threads, must be above 0 | 16 | `set_prefill_options` |
| `MAGNETAR_KV_POOL_BYTES` | bytes | 1 GiB | none public |
| `MAGNETAR_PREFILL_REPLAY_BYTES` | bytes | 1 GiB | none public |
| `MAGNETAR_KV_EXACT_ROWS` | rows | 1024 | `KvPrecisions::with_exact_rows` |
| `MAGNETAR_PREFILL_CHUNK` | tokens | 2048 | `set_prefill_chunk` |

`MAGNETAR_KV_POOL_BYTES` and `MAGNETAR_PREFILL_REPLAY_BYTES` bound Provider-resident tensors (the pooled KV stores, the recorded prefill intermediates): Device memory on CUDA, never page-locked, so neither joins the pinned quota (task 1.3).

What the inventory shows, and what P4 has to settle:

- **One name, two readers, different results.** `MAGNETAR_CUDA_EXPERT_CACHE_BYTES` is read by the arena (reserve `max(total/8, 1 GiB)`, or `max(total/5, 3 GiB)` under pressure) and by the cache's own budget (reserve `max(total/10, 2 GiB)`). A builder overrides only its own reader.
- **Units differ.** The host tier's variable and setter are in MiB; its builder is in bytes.
- **A parse failure is handled in three ways.** Most values fall back to the default silently, the KV precision values turn an invalid text into an error, and an unknown mode text (look-ahead, tensor cores, multi-GPU) becomes the default.
- **The time of the read differs.** Some are read once at construction, some once for the process, some on every call. The precedence of P4 needs one rule for when a configured value takes effect.
- **A comment contradicts the code.** The documentation of `ProductionLoadedModel::set_prefill_buckets` gives the default buckets as 16, 32, 64 and 128; the constant is 8, 16, 24, 32, 40, 48, 56, 64, 96 and 128.
- **No class for a time limit.** `MAGNETAR_CUDA_ROUTED_STUCK_SECONDS` is a duration; the classes of P4 gain a duration, or it is a size with a unit.
- **`MAGNETAR_STEP_CAPTURE_TRACE` is read by the Provider and by the Runtime.** A diagnostic stays in both; it is the one name two crates share.

## Goals / Non-Goals

**Goals**

- One declared, typed and bounded set of tuning values for a Provider, validated at load.
- One Runtime-owned budget of pinned host memory, split across the Devices, that a Provider draws from and cannot exceed.
- A refusal that names the exhausted class, where today the kernel kills the container.
- The effective values and the quota in a run's report.

**Non-Goals**

- A new default value for any setting. A default moves only with a measurement and in its own change.
- An optimizer of the values (D10). The bounds a value declares are what one would need; no proposer, canary or rollback is built here.
- A choice of which quota of `operate-budgeted-weight-residency` D11 covers an expert tier (open question 1).
- The CPU lane, the routed decode mode, kernel programs, and any move of code to a Component.

## Decisions

### P1. The Runtime computes the quota, and hands it over before the Provider pins anything

The shape is that of `apply_layer_placement`: an additive method of the Provider API with a default that does nothing, called after the Provider's Devices are known and before any pinned allocation. A Provider that pins nothing keeps the default. Its name and exact signature are task 1.1's output, after reading `ProviderExecutionApi` and `production.rs`.

The quota holds the node bound and one share for each Device. The Runtime validates it at load: each share is within the node bound, and the shares sum to no more than the bound.

### P2. One bound counts three kinds of draw

The arena's ring slots, the host tier and the host signal words are all page-locked and all count. The signal words are one small allocation for each routed server, that is one for each Device that runs the routed decode mode (`HostSignal::new` in `routed_server.rs`; a few tens of bytes of words, which the driver rounds up to a page). They are required for correctness, so they are reserved first and never refused; the tier is what gives way. The arena cannot work without its ring slots and the tier is optional, so under pressure the tier is cut or refused before a ring slot is.

### P3. The Provider allocates, enforces locally and reports; the Runtime checks the sum and sees the total

Page-locking needs the Device's CUDA context, which the Provider holds. The leading option is therefore that the Provider keeps allocating, refuses locally anything beyond its share, and reports the pinned bytes it holds so that the Runtime's own accounting (`pinned_bytes`) includes them. The alternative is that the manager allocates on the Provider's behalf. Task 1.2 decides, and it must read how the manager's pinned placements are built before choosing. The part of 1.2 that is a grep is done (the table above): the three sites are the only ones, so either option touches the CUDA Provider alone. The hand-off of P1 can sit next to `apply_layer_placement` in `apply_production_layer_placement`; the lazy creation of the arena and of the routed server means nothing is pinned before it.

### P4. A value is declared, and its source is fixed

Each tuning value has: a name; a type and a unit; a default; bounds; the Provider that owns it; and a class (size, count or switch). It is resolved in this order: explicit configuration; the legacy environment override with its present name and meaning; the default. A value outside its bounds, or of the wrong type, is rejected at load, and the error names the value and the source it came from.

Diagnostics are not tuning values. They stay environment switches read where they are used, because they must not require a configuration to turn on.

Where the explicit configuration is declared (a field of `RuntimeConfig`, a file, or the Component's manifest) is open question 3: `RuntimeConfig` carries a `MemoryManagerConfig` today, but production loading reads the environment.

### P5. Defaults do not move, with one safety exception

With no configuration, every value and every size equals today's. One thing changes on purpose. The 60 % share of `memory.max` that capped each tier becomes the node bound that the Devices' tiers share, instead of applying to each tier on its own. For one Device, nothing changes. For several, the sum of the tiers is capped by the same share that capped one tier before. A run that asked for more than that was at risk of being killed and no longer is.

This does not say 60 % is right. Rounds 28 and 32 show that under 24 GiB the page cache is the host tier that works and that pinned memory beyond a small amount costs decode time. Changing the share, or the tier's default of zero, needs its own measurement.

### P6. The effective values are in the report

At load the Provider prints one line with the values in force and the quota it received (the expert arena already prints one line about its size). A run's report then says what ran. The measurement protocol has lacked this: the arena capacity and the tier of a run are read from other lines today, and the routed mode's environment from the workflow's input.

### P7. An optimizer is not in this change

D10 puts an optimizer after the configuration, as a proposer inside an envelope the configuration declares, admitted through the Runtime's qualification, canary, hysteresis and rollback. The bounds of P4 are that envelope. Whether `run-bounded-external-autotuning` covers policy values, or a change of its own does, stays open question 2 of that decision.

### P8. One channel carries the declared values from the Runtime to each Provider

P4 says what a value is. P8 says how it reaches the Provider, so that each Provider does not write its own reader.

- **Declaration.** `ProviderExecutionApi::tuning_declarations` lists a Provider's values (`magnetar-provider-api`, `provider_tuning`). Each one has a name, the environment variable that set it before the policy, a kind, bounds and a default. The kind is also the class of P4: a size in a unit, a count of a unit, one of a set of modes, or a switch. The default is `None` when the Provider computes it itself, for example from the Device. The trait's default declares nothing.
- **Configuration.** `TuningPolicy.provider_values` maps a Provider's name to explicit values (F9: a typed `RuntimeConfig` field). It is empty by default. The production loaders build their own Runtime, so an embedder declares the configuration once for the process with `set_production_runtime_config`, as it pushes the Qwen Component with `register_qwen_component_artifact`. Every production load that starts afterwards builds its Runtime with it. With nothing declared the loaders get `RuntimeConfig::default()`, as before. The same call makes the pinned quota's node share (`TuningPolicy.host_memory`) reachable in production: until now the loaders never passed a configuration, so the share was always unset there.
- **Resolution.** At load, before the host memory quota (P1) and before placement or any weight write, the Runtime resolves each declared value: the configured value first, then the variable, then the default. A blank variable counts as unset. A value out of bounds, of the wrong kind, or unreadable stops the load with an error that names the value, the text and its source. So does a configured name the Provider does not declare, and a configured value for a Provider that has no execution API. Nothing is clamped.
- **Hand-off.** `ProviderExecutionApi::apply_tuning` receives the resolved values, each with its source, and the Provider prints them in its load line (P6). A Provider that declares nothing, with nothing configured for it, is not called.
- **A Provider without the Runtime** (its own tests, a benchmark) calls `ProviderTuning::resolve` with no configuration and reads what it read before.

What this changes for a run with nothing configured: a variable text that a reader used to drop silently for its default is now refused at load. This is P4's rule, and it is the only behavior change. The migration of 3.4 declares the values group by group, so each group's refusal arrives with its own pull request.

## Evidence (tasks 4.1 to 4.3)

Recorded on 2026-12-20, on `main` at `15daf4db` with the CUDA Provider pinned at `f3c33bb`.

### Checks (4.1)

- Repository root: `cargo fmt --all -- --check` passes. `cargo clippy --locked -p magnetar-runtime -p magnetar-provider-api -p magnetar-graph --all-targets -- -D warnings` passes. `cargo test --locked` on the same three crates: 2155 passed, 0 failed, 2 ignored.
- CUDA Provider (`providers/cuda`): `cargo fmt --all -- --check` and `cargo clippy --locked --all-targets -- -D warnings` pass. `cargo test --locked`: 225 passed, 0 failed, 15 ignored. The ignored tests need a GPU, and that machine has none.
- `openspec validate govern-provider-tuning-and-host-memory --strict` passes (OpenSpec 1.2.0). The Provider's GPU tests ran in the `module / gpu` jobs of its pull requests on the runner: astorise/Magnetar-provider-CUDA#89 ran 207 tests including the two quota tests, #90 ran 231.

### The two-GPU pair (4.2)

Two runs of `.github/workflows/qwen4exp-cuda.yml` with the same inputs (real export, protocol only, two GPUs, one long run, the `base` long variant) and the Provider's defaults: no routed decode, no layer-placement shares, the workflow's default arena of 6 GiB a GPU.

- **A**: run 50594151213 on `main` at `15daf4db`, CUDA Provider at `f3c33bb` (Track A's merge `3db0287` plus a module rename, PR 91, with no runtime effect).
- **B**: run 50599087047 on the measurement branch `claude/track-a-baseline-pin` at `686b5736`: the same Magnetar commit with only the CUDA Provider pin moved back to `4a6b05a`, its commit before Track A.

Two GPUs, Strata protocol, A / B:

| Request | First token (s) | Decode median (s) | Decode-step misses |
| --- | --- | --- | --- |
| Short question, run 1 | 3.45 / 3.45 | 0.057 / 0.058 | 6259 (90.8 % hits, 2950 MB read) / same |
| Short question, runs 2 and 3 | 1.67, 1.68 / 1.67, 1.68 | 0.055 / 0.055 | 5961 (91.3 % hits, 2820 MB) / same |

- 4K prompt (three runs, s): 23.24, 21.86, 21.87 / 23.42, 21.85, 21.77.
- One GPU, same protocol in the same runs: decode median 0.062 and 0.061 s / 0.062 and 0.063 s on runs 2 and 3; first token 1.97 and 1.87 s / 1.89 and 1.93 s; 311.5 misses (149.7 MB) a decode step in both.
- Misses a step on each GPU are identical in A and B: GPU 0 63.2 then 60.2, GPU 1 65.9 then 63.8.

Load lines. The arena line is the same in both (`expert arena: 6.03 GiB for 4 geometries (budget 6.00 GiB)` on two GPUs). Run A prints two lines that run B does not, because they did not exist before Track A. The first, verbatim:

```
cuda pinned host memory: quota unbounded, shares none for 2 Device(s); expert ring 64 slots (default); host tier 0 MiB asked (default), each Device's tier within 7372 MiB (60 % of 24576 MiB, shared by 2 Devices); routed shared words not reserved (routed decode mode off)
```

The second is a `cuda tuning:` line that lists each value with its source, for example `expert_cache_bytes 6442450944 bytes (MAGNETAR_CUDA_EXPERT_CACHE_BYTES), expert_host_tier_mib 0 MiB (default), expert_ring_slots 64 (default), expert_readers adaptive (default), prompt_readers 16 (default), packed_matmul_max_rows 64 (default), routed_stuck_seconds 120 (default), routed_lookahead 6 (default), ...`.

Conclusion: nothing moved. The expert cache counts match to the unit, the decode and first-token medians match, and the 4K prompt is within 1 %. It is not a performance claim.

### Limits

One run each, one pod, one host. With nothing declared the quota is unbounded (the runner declares no node share), the host tier is off and the routed mode is off. The quota's refusals, the tier giving way and the reservation of the shared words did not run on the GPU in this pair. The Provider's GPU tests in #89 cover them.

### Variables that moved to the policy (4.3)

14 of the Provider's 23 tuning values move to the policy, as `tuning-inventory.md` decides under F10; 9 stay environment. Each variable below keeps working as an override under its present name.

- Sizes: `MAGNETAR_CUDA_EXPERT_CACHE_BYTES`, `MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`.
- Counts: `MAGNETAR_CUDA_EXPERT_RING`, `MAGNETAR_CUDA_EXPERT_READERS`, `MAGNETAR_CUDA_PROMPT_READERS`, `MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS`, `MAGNETAR_CUDA_ROUTED_STUCK_SECONDS`, `MAGNETAR_CUDA_ROUTED_LOOKAHEAD`.
- Modes: `MAGNETAR_CUDA_EXPERT_LOOKAHEAD`, `MAGNETAR_CUDA_EXPERT_TENSOR_CORES`.
- Switches: `MAGNETAR_CUDA_EXPERT_PRELOAD`, `MAGNETAR_CUDA_INT8_PROJECTIONS`, `MAGNETAR_CUDA_HITS_FIRST`, `MAGNETAR_CUDA_ROUTED_DECODE`.

Stay environment: `MAGNETAR_CUDA_MULTI_CAPTURE`, `_TENSOR_CORES`, `_PACKED_WEIGHTS`, `_INT8_ACTIVATIONS`, `_EXPERT_TABLES`, `_FUSED_GATED_RESIDUAL`, `_PRECISE_PROJECTIONS`, `_HOST_FORMS` and `_EXPERT_SEED`, plus the diagnostics.

## Boundaries with pending changes

| Change | Overlap | Boundary |
| --- | --- | --- |
| `operate-budgeted-weight-residency` | D11 requires separate and total quotas for weights, KV, workspace, prefetch and captures, with admission and rejection. | This change defines the host-memory quota and the hand-off. Which D11 class an expert tier or a miss queue falls in is not decided here; whichever it is, the Provider draws from one quota. No textual conflict. |
| `run-bounded-external-autotuning` | C06 and C08: campaigns outside the decode path for qualified kernel candidates. | Kernel candidates only. Policy values are outside it today. This change adds none of its machinery. |
| `enforce-local-multigpu-and-expert-placement` | `MAGNETAR_LAYER_PLACEMENT` and `_SHARES`, Runtime-side. | The placement stays as it is and is the pattern. Moving the shares into the declared configuration is a later step. |
| `serve-expert-popularity-from-components` | The rankings seed the arena; the tier and arena sizes come from the Provider. | Independent. The rankings choose what to hold; this change bounds how much memory holds it. |
| `explore-component-kernel-ir-and-device-routing` | D9 and D10 are recorded there. | This is the change D9 and D10 name. |

## Risks / Trade-offs

- **A bound that is too tight costs decode time.** The page cache is the host tier that works under 24 GiB; the quota must leave it its part. The share is a setting, and no default is chosen here.
- **Two sources of truth during migration.** The environment overrides and the declared values coexist. Each group of variables moves in its own step, with the same effective value before and after.
- **A reserved signal must never be the thing that fails.** If a Device's share is smaller than its signal words (one page), loading fails with the exhausted class named, and no decode starts.
- **The Runtime's `max_pinned_host_bytes` is 0 by default, which means unbounded.** Treating 0 as a bound of zero would change behavior. P5 keeps it, and the quota the Runtime computes is what bounds the Provider.
- **A configuration that is easy to write wrongly.** Validation at load names the value and its source; there is no silent clamp.

## What this design does not establish

- Whether a bound on pinned memory changes any measured number. It is expected not to, since the defaults are kept, and one two-GPU run of the protocol checks it. It is one run on one pod. Run on 2026-12-20 with the defaults: nothing moved (section "Evidence (tasks 4.1 to 4.3)").
- The right node share. The 60 % is today's constant.
- That the Provider's three allocation sites are the only ones that page-lock. Task 1.2 greps for the others (the CPU Provider, the loader).

## Open Questions

1. Which quota of `operate-budgeted-weight-residency` D11 covers an expert tier and a miss queue: prefetch, or a new class? (Shared with open question 7 of the exploration.)
2. Does `run-bounded-external-autotuning` cover policy values with a model as an optional proposer, or does a change of its own? (D10; not needed before an optimizer exists.)
3. Where is the explicit configuration declared: a `RuntimeConfig` field, a file read at load, or the Component's manifest?
4. Does the Provider allocate and report (P3, leading), or does the manager allocate for it?
