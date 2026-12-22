# Design

Status: **Proposed.** Decisions below are the ones the proposal leaves open; each is recorded here when made.

## D1. The weighting of decode against prompt lookups

A prompt scans its experts and can flush the arena; a decode step reuses what the prompt left. Counting every lookup equally would rank pairs a single long prompt touched once above pairs every decode step reuses. The builder SHALL declare its weighting in the provenance sidecar (default to be measured: decode lookups at full weight, prompt lookups at a declared fraction), and the replay's `belady-decode` oracle bounds what any weighting can earn on the decode hit rate. Open: the default fraction, chosen from the replay on the recorded trace before the first ranking is built.

Note (2026-12-22, tasks 1.1/1.2 slice): the builder requires an explicit `--prompt-weight` (exact rational, 0 <= w <= 1, decode fixed to 1) and chooses no default — the default fraction stays open here (task 1.3) rather than being invented by the tool.

## D2. What "representative" means

A ranking is representative for the prompt distribution its manifest declares — the questions, their template, their lengths, the checkpoint identity — and nothing else. The declaration travels in the `source` string (display-only) and in the provenance sidecar next to the STRP file. A ranking SHALL NOT be described as general unless a measurement on prompts held out from its manifest shows it (task 4 below). This bound comes from the recorded evidence: two questions in the one recorded trace cover each other poorly in both directions.

Note (2026-12-22, PR #455 review issuecomment-7963821492): the `source` string format is DECIDED — the existing spec is satisfied literally, not weakened. `source` carries the COMPLETE prompts manifest identity as deterministic canonical JSON, `json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=False)` — schema, checkpoint `component_digest`/`model_revision`/`layers`/`experts_per_layer`, `template`, and every question `id`/`text`/`length_tokens` — alongside the builder name/version, the manifest SHA-256 and every trace SHA-256, in the format `... prompts manifest sha256 <digest> canonical <json>, traces sha256 ...; display-only ...`. No sidecar field was removed and the schema version is unchanged (`magnetar:expert-ranking-provenance@1`). Limitation: the `source` size scales with the manifest (every question text is embedded), so the Component export bounds remain with tasks 3.1/3.3 and any size cap is a Component-side decision; the Component repin/serving (task 3.2) remains open — the source format is decided, the serving is not.

## D3. Where the builder lives

`tools/`, next to `tools/expert_policy_replay.py`, which already parses the trace format and reads STRP v1 profiles (`--profile`): the builder emits exactly what the replay reads, so every built ranking is immediately replayable. The builder is a Python tool with no Runtime crate dependency; cross-platform consideration is limited to the tool (paths, digests), not to native Runtime code.

## D4. The measurement that earns a ranking

Two arms, mirroring task 4.2 of `serve-expert-popularity-from-components`: (1) replay plain LRU against LRU seeded with the built ranking (`lru-profile`) on prompts held out from the builder's manifest, at the recorded arena size and larger; (2) one GPU run comparing the first appearance of each question with and without the seeding at the same capacity. A built ranking replaces nothing until both arms measure at least as well as the Strata ranking they would sit beside.

## Publication atomicity (open, task 1.4)

Recorded 2026-12-22 (PR #455 review issuecomment-7963821492): the builder currently writes the STRP first and the sidecar second, so a sidecar write failure can leave an STRP without its provenance sidecar. Publication is NOT claimed failure-atomic, and no rushed two-file rename protocol is implemented in the task-1.1 slice. Task 1.4 (open, unticked) requires, before Component bundling (task 3.1): temporary files for both outputs, a documented rename/cleanup protocol that preserves any pre-existing outputs, and fault-injection tests for the failure of each write and each rename.

## Corrections (2026-12-22, PR #455 review)

- **Filesystem aliases (Codex P2).** The first slice compared normalized absolute paths only; a symlink or hardlink aliasing an input (or the output aliasing the sidecar) would not be caught and opening `wb` could destroy an input. The check now uses `os.path.samefile` for existing files plus normalized `realpath`/`normcase` when either side does not exist yet (only FileNotFoundError may mean no existing identity; unexpected stat OSErrors fail closed through the OSError handler), comparing every output/sidecar against every input and against each other before any write. Regression tests: symlink output → trace (skipped on the Windows session that lacks symlink privilege, WinError 1314; platform-neutral for Ubuntu CI), hardlink output → trace, and hardlinked output+sidecar on one inode — all refused with the inputs unchanged, and all failing on the pre-correction code.
- **STRP header slots (blocker).** Evidence: all three measured Strata binaries carry header slots == pairs == layers*experts (48x512 → 24576, 48x256 → 12288, 40x256 → 10240) with file size == 24 + 4*pairs + 4*slots; no available consumer reads header offset 16 (`expert_policy_replay.read_profile` discards it, `Magnetar-component-Qwen expert_priors.rs parse` ignores it) and no available source defines its semantics; the real trace's arena sizes are per-class S values (559/4479/6346/2053), so one scalar arena value is not valid shape metadata. Decision: `checkpoint.slots` is removed from the initial manifest schema (now refused as an unknown field); the header slots field is DERIVED as layers*experts_per_layer (real 48x512 value 24576; the per-class arena values stay out of the header), validated <= uint32 before allocation/packing; the sidecar records `strp_slots` and an explicit `strp_slots_semantics` note (derived value, semantics unverified, no current consumer reads offset 16) and its `shape` no longer claims arena slots. No D1 measurement was started.
