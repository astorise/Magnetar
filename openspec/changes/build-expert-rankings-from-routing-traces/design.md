# Design

Status: **Proposed.** Decisions below are the ones the proposal leaves open; each is recorded here when made.

## D1. The weighting of decode against prompt lookups

A prompt scans its experts and can flush the arena; a decode step reuses what the prompt left. Counting every lookup equally would rank pairs a single long prompt touched once above pairs every decode step reuses. The builder SHALL declare its weighting in the provenance sidecar (default to be measured: decode lookups at full weight, prompt lookups at a declared fraction), and the replay's `belady-decode` oracle bounds what any weighting can earn on the decode hit rate. Open: the default fraction, chosen from the replay on the recorded trace before the first ranking is built.

Note (2026-12-22, tasks 1.1/1.2 slice): the builder requires an explicit `--prompt-weight` (exact rational, 0 <= w <= 1, decode fixed to 1) and chooses no default — the default fraction stays open here (task 1.3) rather than being invented by the tool.

## D2. What "representative" means

A ranking is representative for the prompt distribution its manifest declares — the questions, their template, their lengths, the checkpoint identity — and nothing else. The declaration travels in the `source` string (display-only) and in the provenance sidecar next to the STRP file. A ranking SHALL NOT be described as general unless a measurement on prompts held out from its manifest shows it (task 4 below). This bound comes from the recorded evidence: two questions in the one recorded trace cover each other poorly in both directions.

## D3. Where the builder lives

`tools/`, next to `tools/expert_policy_replay.py`, which already parses the trace format and reads STRP v1 profiles (`--profile`): the builder emits exactly what the replay reads, so every built ranking is immediately replayable. The builder is a Python tool with no Runtime crate dependency; cross-platform consideration is limited to the tool (paths, digests), not to native Runtime code.

## D4. The measurement that earns a ranking

Two arms, mirroring task 4.2 of `serve-expert-popularity-from-components`: (1) replay plain LRU against LRU seeded with the built ranking (`lru-profile`) on prompts held out from the builder's manifest, at the recorded arena size and larger; (2) one GPU run comparing the first appearance of each question with and without the seeding at the same capacity. A built ranking replaces nothing until both arms measure at least as well as the Strata ranking they would sit beside.
