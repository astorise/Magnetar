## Why

The expert rankings a Model Component serves today are Strata's, bundled unchanged with Strata's MIT license ([`serve-expert-popularity-from-components`](../archive/2026-12-28-serve-expert-popularity-from-components/proposal.md), tasks 2.1 and 2.3). They cover three checkpoints Strata chose to rank. Every other mixture-of-experts checkpoint Magnetar runs has no ranking, and the three it has depend on a third party's measurement we cannot reproduce or extend.

Magnetar records its own routing. With `MAGNETAR_CUDA_EXPERT_TRACE` on, the CUDA Provider writes what the expert arena was asked for, group by group, with whether it held each matrix — the trace `tools/expert_policy_replay.py` parses and replays (run 48495499785's `expert-trace.txt`: 21,190 lookup groups, 549,999 lookups). A ranking is a count of those lookups per `(layer, expert)` pair, the most routed first, and the replay already shows the shape of the idea: its `usage-seeded` policy starts the arena from the most used matrices of the whole trace, and its `belady-decode` policy gives an empty-arena decode reference to compare a built ranking against — informative only, since a ranking-seeded arena starts with residents it did not earn and can exceed that reference on the same trace.

What the recorded evidence also shows is the limit to design around. The one recorded trace holds two distinct questions in seven episodes, and [`serve-expert-popularity-from-components`](../archive/2026-12-28-serve-expert-popularity-from-components/proposal.md) reads it plainly: two questions are too few to size a general ranking, and a list taken from one question covers the other poorly in both directions. A ranking built from Magnetar's traces is only as good as the prompts it was built from, so the change is as much about declaring those prompts as about counting lookups.

## What Changes

- **A builder tool in this repository.** `tools/` gains a builder that reads one or more expert traces (`MAGNETAR_CUDA_EXPERT_TRACE` output, the format `tools/expert_policy_replay.py` parses) together with a prompts manifest — the questions asked, their template, their lengths, the checkpoint identity (Component digest and model revision) — counts the lookups per `(layer, expert)` pair under a declared weighting of decode against prompt lookups (design D1), and emits an STRP v1 file (the format `tools/expert_policy_replay.py --profile` reads: magic, version, layers, experts, slots, pair count, then the pairs hottest first) plus a provenance sidecar.
- **A ranking declares what it was built from.** The `source` string the `expert-priors` export already carries (contract 1.20.0, advisory, display-only) declares the builder and its version, the prompts manifest identity, and the digests of the traces read. A ranking is *representative* for the prompt distribution its manifest declares, not universally; nothing in the Runtime or a Provider may treat it as more than that (design D2).
- **The same export serves it.** The built STRP is bundled by a Component the way Strata's files are — in `Magnetar-component-Qwen` first, selected by the shape `model-config` declares — and served through the existing `expert-priors` export. No WIT change, no new contract version, no Provider behavior change.
- **A measurement decides whether it stays.** As task 4.2 of `serve-expert-popularity-from-components` did for Strata's ranking: replay plain LRU against LRU seeded with the built ranking on prompts *held out* from the builder's manifest, then one GPU run comparing the first appearance of each question with and without the seeding at the same capacity.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-component-graph-contract`: what the `source` string of a trace-built ranking declares (provenance and representativeness). The export itself, its optionality and its advisory nature are unchanged.

## Impact

Owning layer: Runtime tooling (`tools/`), then the Model Component repositories that bundle the output, then the measurement. No Runtime crate changes; no Provider changes; no WIT changes.

Existing contracts to reuse:
- [`model-component-graph-contract`](../../specs/model-component-graph-contract/spec.md) — the `expert-priors` export of 1.20.0 and the Runtime's validation of it (design D2 of `serve-expert-popularity-from-components`)

Explicit non-goals:
- No change to the `expert-priors` export, its types or its validation.
- No claim that a trace-built ranking generalizes beyond its declared prompts; the measurement on held-out prompts is what earns that claim, per ranking.
- No replacement of Strata's bundled files until a built ranking measures at least as well on the same replay and GPU comparison.
- No Provider-side use of provenance beyond display; seeding stays the Provider's opt-in decision within its quota.

## Dependencies

- [`serve-expert-popularity-from-components`](../archive/2026-12-28-serve-expert-popularity-from-components/proposal.md): the `expert-priors` export (contract 1.20.0), the Runtime's invocation and validation, and the seeding measurement method this change reuses. Its task 5.1 is this change.
- [`support-qwen38-flash-next`](../support-qwen38-flash-next/proposal.md): the checkpoint, the trace and `tools/expert_policy_replay.py`, whose `--profile` reader defines the STRP v1 format the builder emits.
- [`execute-and-cache-moe-experts`](../execute-and-cache-moe-experts/proposal.md) and [`operate-budgeted-weight-residency`](../operate-budgeted-weight-residency/proposal.md): expert residency policy; this change adds no authority to it.
