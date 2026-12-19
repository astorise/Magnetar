## Why

Round 32 of [`support-qwen38-flash-next`](../support-qwen38-flash-next/design.md) killed a GPU job: two host tiers of 12 GiB, each sized for one Device, pinned 24 GiB in a container limited to 24 GiB. Three facts of the code explain it and none of them is specific to that run (read on 2026-12-13, Provider checkout `6ab6604`):

- **The Provider's cap counts one tier, never the node.** `safe_limit` in `providers/cuda/src/kernels/host_tier.rs` caps a tier at 60 % of the smaller of the host's `MemTotal` and the container's `memory.max`. Each Device has its own cache and its own tier, so two tiers can together reach 1.2 times the container's limit.
- **The Runtime already has a bound, and the Provider does not draw from it.** `MemoryManagerConfig` (`magnetar-graph/src/memory.rs`) carries `max_pinned_host_bytes` (0 means unbounded) and `allow_native_pinned_memory`. The CUDA Provider page-locks memory by calling `alloc_pinned` (the arena's ring slots, the host tier) and `cuMemHostAlloc` (the host signal words) itself. None of it goes through the manager, so the Runtime neither limits nor sees it.
- **The values that decide the sizes have no single home.** The CUDA Provider's sources read 28 distinct `MAGNETAR_*` variables (test hooks excluded): 22 values to tune (sizes, counts, switches) and 6 diagnostics. Some also have a process-global setter (`set_host_tier_mib`, `set_look_ahead`, `set_packed_matmul_max_rows`), some a builder on one cache (`with_arena_budget`, `with_host_tier`, `with_ring`), and the variable is read where the value is used. Nothing checks that the values agree with one another or with the node, and a run's report does not say which ones were in force.

The layer placement is the pattern to follow: the Runtime decides it and hands it to the Provider through `ProviderExecutionApi::apply_layer_placement` before any weight is written, and `MAGNETAR_LAYER_PLACEMENT_SHARES` is a Runtime-side override, not a Provider's private variable.

The maintainer decided on 2026-12-11 (D9 and D10 of [`explore-component-kernel-ir-and-device-routing`](../archive/2026-12-19-explore-component-kernel-ir-and-device-routing/design.md)) that the Runtime owns the host-memory budget, that a configuration declares it, and that an optimizer of the declared values, if any, comes after the configuration. That exploration names this work "stage A, a change of its own". This is that change.

## What Changes

- **A declared tuning policy for a Provider.** Each value has a name, a type, a unit, a default, bounds, the Provider that owns it and a class (size, count or switch). A value is resolved in a fixed order: explicit configuration, then the legacy environment override, then the default. A value outside its bounds is rejected at load, naming the value. Diagnostics (traces, timings, node events) stay environment switches and are not part of the policy.
- **A host-memory quota handed by the Runtime.** A bound for the node, stated as a share of the container's `memory.max` that leaves the page cache its part, and a share for each Device. Both are validated at load, and the sum of the shares must fit the bound. The Runtime hands the quota to the Provider before the Provider pins anything, in the shape of `apply_layer_placement`: an additive method with a default that keeps today's behavior.
- **A Provider that draws pinned memory from its quota.** The expert arena's ring slots, the host tier and the host signal words count against it. A request beyond the quota is refused explicitly (a smaller tier, or an admission failure naming the exhausted class), not left to the kernel's out-of-memory killer.
- **An observable result.** At load the Provider reports the effective values and the quota it received, so a run's report says what ran.
- **No default changes.** With no configuration, every value and every size equals what it is today. A new default is a separate change with its own measurement.
- **Not here:** an optimizer of the values (D10; the bounds the policy declares are what one would need), the CPU lane, the routed decode mode, moving any code to a Component (track B), and the choice of which quota class of `operate-budgeted-weight-residency` D11 covers an expert tier (open question 1 of the design).

## Capabilities

### New Capabilities

- `provider-tuning-policy`: declared, bounded tuning values for a Provider, and one Runtime-owned budget of pinned host memory that a Provider draws from.

### Modified Capabilities

None. `operate-budgeted-weight-residency` is pending and its D11 quotas are not on `main`; the boundary with it is in the design.

## Impact

- **`magnetar-provider-api`:** one additive method with a default (nothing to do) and the quota type. A Provider that pins nothing is unaffected.
- **`magnetar-runtime`:** computes the node bound and the shares, validates their sum, and hands them over before the first allocation.
- **`providers/cuda`:** draws its three kinds of pinned allocation from the quota and reads its declared values from the policy; the environment variables keep their meaning as overrides.
- **No kernel, graph or decode-path change.** One two-GPU run of the protocol on the implementation branch checks only that nothing moved.
