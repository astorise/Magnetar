## Why

A Provider's expert cache starts empty. The first appearance of a prompt reads its experts from files (or from the host tier) while the Device waits, and that first appearance is what a short question's first token costs: 1.35 to 1.41 s against Strata's 0.85 s on the same node, with a prompt hit rate of 39 to 55 % against 87 to 98 % for Strata (rounds 29 to 31 of [`support-qwen38-flash-next`](../../support-qwen38-flash-next/design.md)).

Strata starts its cache from a ranking of every `(layer, expert)` pair of the checkpoint, the most routed first (`expert-profile.bin`, format `STRP`). The ranking is a measured property of a checkpoint, not of an engine or a Provider, so it belongs with the Component that describes the checkpoint, and every Model Component can serve one for its own mixture of experts, now with Strata's and later with rankings computed from Magnetar's own routing traces.

What a ranking buys is bounded by what was measured. Replaying the recorded routing of one GPU (21,190 lookup groups, 549,999 lookups, two distinct questions asked in seven episodes, `tools/expert_policy_replay.py`) with the arena's own LRU, plain and then seeded with Strata's Qwen3.8-Flash-Next ranking (the `lru-profile` policy: the arena starts holding the ranking's matrices per class, hottest first, then runs as plain LRU), at the recorded number of slots and at larger ones. The trace is the `expert-trace.txt` of Magnetar run 48495499785 (the real export with `MAGNETAR_CUDA_EXPERT_TRACE` on, an artifact that GitHub keeps for 90 days); the ranking is Strata's `expert-profile.bin` for this checkpoint (sha256 `8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf`, the file the Qwen Component bundles as `flash-next-48x512.strp`); and each row of the table is `python3 tools/expert_policy_replay.py --policies lru,lru-profile --profile flash-next-48x512.strp --slot-scale <1.0, 2.0 or 2.83> expert-trace.txt`, whose output also prints the share of lookups where the plain replay agrees with the real hit or miss (100.00 %, 85.00 % and 77.87 %). The `lru-profile` policy and the `--profile` and `--slot-scale` options are in this pull request. The hit rates are those of the first appearance of each question, plain LRU then seeded:

| Slots | Short question, prompt | Short question, decode steps | Long question, prompt | Long question, decode steps |
| --- | ---: | ---: | ---: | ---: |
| As recorded | 0.0 then 20.7 % | 73.1 then 79.4 % | 12.2 then 15.0 % | 78.4 then 78.4 % |
| Twice | 0.0 then 39.2 % | 73.1 then 86.6 % | 25.3 then 50.8 % | 91.7 then 91.8 % |
| 2.83 times | 0.0 then 57.4 % | 73.1 then 91.7 % | 25.3 then 69.4 % | 93.2 then 94.7 % |

After the first appearance of a question the arena holds what that question routed, and the later appearances are identical with and without the ranking: the steady state is set by the capacity, not by the prior. At the recorded number of slots the replay finds the real hit or miss of every lookup (100.00 %); at larger arenas it is a prediction, not a measurement (85.00 % and 77.87 % of the lookups agree with the real ones, because the arena differs).

The replay has two questions only. A list of the most used matrices taken from the long question covers 56 % of the short one's decode lookups at 18 % of the capacity and 74 % at 36 %, and one taken from the short question covers only 24.5 % of the long one's: two questions are too few to size a general ranking, and the effect on a real first token is not measured.

## What Changes

- **A contract export.** `magnetar:model-component-graph@1.20.0` adds an optional world export `expert-priors: func() -> option<expert-ranking>`: the layer count, the routed experts per layer, the pairs as `layer << 16 | expert`, the most routed first, and a `source` string. It is advisory and an earlier Component, which cannot export it, means `none`. It exists in `magnetar-component-api` on a branch; the contract is added there first.
- **The Qwen Component serves three rankings.** Strata's Qwen3.8-Flash-Next (48 layers of 512 experts), pruned Coder (48 of 256) and Qwen3.6-35B-A3B (40 of 256) files, bundled unchanged with Strata's MIT license and notice, selected by the shape `model-config` declares. To compile against 1.20.0 the Component also builds the two history-aware prefill exports of 1.19.0 as a prefill continued from committed state; that part is unverified against the Runtime and gates the landing (design D5).
- **The Runtime asks once and validates.** After `model-config` is bound for a Model Instance the Runtime invokes `expert-priors` once, checks the ranking against `model-config` and hands a valid one to the Providers as an advisory hint, within the host-memory quota it already owns (design D9 of [`explore-component-kernel-ir-and-device-routing`](../2026-12-19-explore-component-kernel-ir-and-device-routing/design.md)).
- **A Provider may seed its expert cache from it.** The CUDA Provider orders its first admissions by rank, per class, within its arena. No Provider has to use the hint, and none may change a result because of it.
- **A measurement decides whether it stays.** One GPU job compares the first appearance of each question with and without the seeding at the same capacity, with the hit rates and the first token in the same run.
- **Our own rankings come later.** A builder of rankings from Magnetar's routing traces is a change of its own; the same export serves its output for any mixture-of-experts Component.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-component-graph-contract`: an optional advisory expert-priors export, how the Runtime validates and uses it.

## Impact

Owning layer: Model Component contract, then Runtime (Component Engine, Provider hint), then Providers. Code touched later, not by this change: `magnetar-component-api` (the contract), `magnetar-runtime` (its copy of the contract and the invocation), `components/qwen` (the rankings), `providers/cuda` (the seeding).

Existing contracts to reuse:
- [`model-component-graph-contract`](../../../specs/model-component-graph-contract/spec.md)
- [`provider-api-crate`](../../../specs/provider-api-crate/spec.md)

## Dependencies

- [`explore-component-kernel-ir-and-device-routing`](../2026-12-19-explore-component-kernel-ir-and-device-routing/design.md), design D9: the Runtime owns the host-memory budget and hands each Provider a quota. A seeded arena is filled within that quota.
- [`execute-and-cache-moe-experts`](../../execute-and-cache-moe-experts/proposal.md) and [`operate-budgeted-weight-residency`](../../operate-budgeted-weight-residency/proposal.md): Runtime policy for expert residency. This change adds a hint to that policy and no new authority.
- [`support-qwen38-flash-next`](../../support-qwen38-flash-next/proposal.md): the checkpoint, the cache measurements and the replay.

## Compatibility and authority

- A ranking never changes a result. A Runtime or a Provider that ignores it computes the same tokens.
- A Component proposes the ranking and selects no Provider or Device. The Runtime validates it as untrusted data and the Provider decides what it seeds.
- A Component that does not export `expert-priors` keeps linking, and a Runtime that does not invoke it loses nothing.

## Non-goals

- Computing rankings from Magnetar's traces, or any online adaptation of a ranking.
- Changing a Provider's eviction or admission policy beyond the order of its first admissions.
- A ranking for a checkpoint of another shape than the three bundled, or for a Component other than Qwen.
- Choosing the host-memory quota (design D9 of the exploration change).
