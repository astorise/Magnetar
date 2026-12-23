## Context

A Provider that caches expert matrices (the CUDA Provider's arena, its host tier) starts empty and learns what a conversation routes. The first appearance of a prompt therefore pays the file reads, and for a short question that is most of the first token.

Strata starts its cache from `expert-profile.bin` (format `STRP` version 1): the magic, five little-endian `u32` (version, layers, experts per layer, slots, pairs), then `pairs` entries of `(u16 layer, u16 expert)`, the most routed first, then one `i32` rank per `(layer, expert)`. It is a global ranking of pairs: each card's cache is filled with the pairs of its layers, hottest first, until its free memory is used, so the per-layer shares come out of the ranking and are not stored. Four such files ship with Strata (checked by parsing them): 48 layers of 512 experts (Qwen3.8-Flash-Next), a variant of it calibrated for another backend, 48 of 256 (the pruned Coder) and 40 of 256 (Qwen3.6-35B-A3B). The one for the Intel backend is not bundled: it ranks the same shape differently (its first 12,560 pairs overlap the main one's by 71.3 %) and is calibrated for hardware this project does not run.

The contract already has the shape of a Component serving data for the active Model Instance (`model-config` flows the other way, Runtime to Component), optional exports ("Added in 1.19.0; earlier Components need not export this function"), and a Runtime that invokes exports by name.

## Goals / Non-Goals

**Goals**
- Let a Model Component serve an advisory ranking of its checkpoint's experts, with the data in the Component and not in a Provider or the Runtime.
- Start with Strata's measured rankings, unchanged, for the three checkpoints it covers, and keep room for rankings computed from Magnetar's own traces for any mixture-of-experts Component.
- Keep it advisory: no result depends on it, and no Provider is obliged to use it.

**Non-Goals**
- Computing rankings, online adaptation of a ranking, or any change of a Provider's eviction policy.
- A ranking for any other Component or shape than the three bundled.
- The host-memory quota (design D9 of the exploration change).

## Decisions

### D1. A contract export, not a side channel

`expert-priors: func() -> option<expert-ranking>` in `model-component-graph-producer`, added in 1.20.0, with `expert-ranking { layers: u32, experts-per-layer: u32, pairs: list<u32>, source: string }` in its own interface `expert-popularity`. A pair is `layer << 16 | expert`, the most routed first. The contract is the repository's place for what a Component tells the Runtime, versions are immutable and additive, and a custom section of the Wasm file would bypass both the checksum and the additivity check. The cost is that a Component compiled against 1.20.0 must implement every export of the world (D5).

The function takes no argument: the Component reads `model-config` itself, as its graph builders do.

### D2. The Runtime treats it as untrusted data

Before a ranking is handed on, the Runtime checks that `layers` and `experts-per-layer` equal `model-config`'s `num-hidden-layers` and the declared mixture of experts, that every pair is in range and appears once, and that the list is no longer than `layers * experts-per-layer` and within a size bound it declares. A ranking that fails is dropped with a diagnostic; the Model Instance loads and runs as if the export were absent. `source` is bounded in length and is only ever displayed.

### D3. Asked once per Model Instance, and a hint, not a command

The Runtime invokes `expert-priors` once, after `model-config` is bound for the Model Instance, and keeps the result. It hands a valid ranking to each Provider that declares it can use one, as an optional hint beside the host-memory quota it already owns (D9 of the exploration change). The Provider decides what to seed and how much, within the quota. A Provider that ignores it computes the same tokens.

The hint is an optional Provider capability with an absent default, not part of the execution API (owner decision C8): `Provider::expert_popularity_api` returns the API of a Provider that can use a ranking, `None` otherwise. The Runtime calls it once for each Model Instance, after the host-memory quota is applied and the weights are written and before any request, so a Provider seeds an empty cache whose bounds are already known. An error is kept with the instance as a diagnostic and costs the hint alone. The Provider receives the checked ranking in order, not scores (C9).

### D4. Keyed by shape, selected by the Component

The Component picks its ranking from the layer count and the routed experts per layer `model-config` declares. Two checkpoints of the same shape that route differently get a ranking that costs the second a worse cold start and nothing else. If shape collisions matter later, a key on the checkpoint's identity can be added to the same export as a new optional field in a later version, not by editing this one.

### D5. Qwen reaches 1.20.0 by implementing the two history exports

A Component compiled against 1.20.0 implements every export of the world, so Qwen, whose contract is 1.14.0 and which has four exports, must also implement `build-prefill-graph-with-history` and `build-prefill-graph-segment-with-history` (1.19.0). It builds them as a prefill continued from committed state, the way its decode builder continues a session: the absolute first position (`position_offset = cached-token-count`), the pass's keys and values appended to the KV cache, and the recurrent states read and written through their resources, which its graphs already declare in every phase.

This is unverified against the Runtime. Its checks (`history_decode_planning::validate_history_prefill_graph`, the recurrent-scope check of a segment and the expected graph bounds in `component_graphs.rs`) have not been run against a Qwen graph, and the Component's tests cover the rankings only. Qwen is not repinned in `repositories.lock`, and nothing lands, until a Runtime test builds a history prefill from the Qwen Component for a Qwen3.5 reference fixture and passes those checks, and a cached continuation gives the same logits as the whole prompt.

### D6. The ranking files are bundled unchanged, with their license

`data/strata/` holds the three `STRP` files byte for byte and Strata's MIT license text. The Component's tests parse each file, check that its pairs are a permutation of every `(layer, expert)` once and that its own rank table agrees with the pairs, and pin its SHA-256, so a changed file is a failing test. The Component's wasm grows by about 0.37 MB (196,632 + 98,328 + 81,944 bytes). Strata is under the MIT license (copyright 2026 Niko1221 and the Strata contributors) and Magnetar is MIT: the notice and permission text stay with the files.

### D7. Landing order

1. The contract in `magnetar-component-api` (1.20.0, with its checksum, provenance and the additivity test).
2. The Runtime's own copy of the contract moves to 1.20.0 (`tools/check_component_contract_copy.py` compares it with the API repository's). Whether the Component Engine instantiates a component that names the types-only `expert-popularity` instance is unverified and is the first task of this step; a Runtime that cannot would refuse every 1.20.0 Component.
3. The Runtime invokes and validates `expert-priors` (D2, D3) and hands the hint to Providers.
4. Qwen is repinned (D5's condition).
5. A Provider seeds from it, behind its own switch, and one GPU job measures it.

Qwen can only be repinned after step 2, because a Runtime still at 1.19.0 would receive a 1.20.0 Component it was not built for.

## Measurement

One GPU job on the real export, one run per case: the protocol of the earlier rounds (three questions asked three times) with the arena at the Provider's own size, with and without the seeding and nothing else changed. Readout: the prompt and decode hit rates of the first appearance of each question, the first token of each, and the arena's size; a second readout with the ranking limited to the first N pairs, N chosen from the arena's capacity.

Proposed decision rule, to be confirmed with the maintainers: keep the seeding if the prompt hit rate of the first appearance rises by at least ten points and no later appearance gets worse; otherwise leave it off by default and keep the export.

The replay of the proposal predicts a gain on the first appearance only, and a gain that grows with the capacity. The run says whether it is worth a Provider switch.

## Risks / Trade-offs

- **The gain is a cold-start gain.** The replay shows none after the first appearance, and the decode gap to Strata is not closed by this change.
- **Two questions are too few to know that a ranking generalizes.** Strata's rankings were calibrated on other prompts, and the replay uses one of them against our recording: the gain on the recording is a measure of how much Strata's calibration resembles it, not of how much a real conversation gains.
- **A shared shape can carry a wrong ranking** (D4). The cost is bounded: the cache fills as it would without a prior.
- **The history exports are a feature of their own.** Qwen takes on 1.19.0's obligations to serve a 1.20.0 export; if they cannot be made correct soon, Qwen cannot serve a ranking through the contract, because a contract only adds to the one before it, and D1 rejects a side channel.
- **The Runtime may not instantiate the new interface.** D7 puts that check first.

## Open Questions

1. **Where the hint lives in the Provider API** (D3). Resolved by owner decision C8: an optional Provider capability.
2. **The size bound of a ranking** (D2). Resolved by owner decision C8: 24,576 pairs, 98,304 bytes as a list of `u32`, the size of the largest bundled file. A Component whose checkpoint has more pairs must itself list only its hottest 24,576: the Runtime does not truncate, it drops a longer ranking whole (`TooLong`), and the instance runs without one.
3. **The decision rule** of the measurement (ten points of prompt hit rate on the first appearance).
4. **Whether a ranking should also carry per-pair weights** (a count of routings) for Providers that want to size a tier by coverage. Strata's file stores only the rank, so the bundled rankings cannot.
5. **A second source of rankings**: who builds them from Magnetar's routing traces, with which prompts, and who declares them representative (the replay's two questions are not).
