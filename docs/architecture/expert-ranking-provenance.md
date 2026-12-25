# Trace-Built Expert Rankings: Construction, Provenance, Representativeness

Status: tooling implemented by the OpenSpec change
[`build-expert-rankings-from-routing-traces`](../../openspec/changes/build-expert-rankings-from-routing-traces/proposal.md)
(tasks 1.1, 1.2, 1.4, 2.1 and 2.2 done; task 1.3, the Component bundling
3.x and the measurement 4.x remain open). The builder lives in `tools/` next to
[`tools/expert_policy_replay.py`](../../tools/expert_policy_replay.py); no
Runtime crate, Provider or WIT contract changes. The `expert-priors` export
(added in 1.20.0; the Runtime copy is 1.21.0, advisory) that would serve a
built ranking is unchanged. This document describes what the code does
today and claims nothing the open tasks have not measured.

## How a ranking is built

A ranking counts what the expert arena was asked for. With
`MAGNETAR_CUDA_EXPERT_TRACE` on, the CUDA Provider writes the trace
`tools/expert_policy_replay.py` parses: lookup groups recording whether each
lookup is a decode or a prompt lookup and whether the arena held the matrix.
`tools/build_expert_ranking.py` (version 0.3.0, Python stdlib only, reusing the
replay's `parse` and `table_layers` — no duplicated trace parser) reads one or
more such traces together with a prompts manifest and emits two files:

- an **STRP v1 ranking** — the format `expert_policy_replay.py --profile` reads
  and `Magnetar-component-Qwen`'s `expert_priors.rs` parses: magic `STRP`,
  version 1, layers, experts per layer, slots (derived as
  `layers*experts_per_layer`; no current consumer reads header offset 16 and
  its semantics are unverified), the observed pair count, then the observed
  `(layer, expert)` pairs hottest first as uint16 halves, then the complete
  `layers*experts` i32 inverse rank table (-1 for an unobserved pair, the
  pair's zero-based rank otherwise);
- a **provenance sidecar** (schema `magnetar:expert-ranking-provenance@1`,
  deterministic JSON), described below.

Counting and ordering, exactly as the code does them:

- every lookup is counted per `(layer, expert)` pair across all input traces;
  decode lookups weigh 1, prompt lookups weigh the exact rational
  `--prompt-weight` (decimal or fraction, `0 <= w <= 1`). The weight is
  **required**: the CLI chooses no default of its own. The provisional
  in-sample selection of design D1 (prompt weight 1/4 on the one recorded
  trace) is recorded in the change's design, is not wired into the tool, and
  is not a measured-general default (task 1.3 open);
- counts are exact rationals (`fractions.Fraction`);
- pairs are ordered by weighted count descending, then layer ascending, then
  expert ascending (recorded in the sidecar as `tie_break`); only observed
  pairs are emitted — no order is invented for unobserved pairs;
- a looked-up table without a parseable layer, or a pair outside the
  manifest's declared shape, is refused with an error naming the pair and the
  shape.

The prompts manifest (schemas `magnetar:expert-prompts@1` and `@2`) declares
the questions asked (id, verbatim text, `length_tokens`), the template (empty
when the harness passes raw plain text), and the checkpoint identity:
`component_digest`, `model_revision`, `layers`, `experts_per_layer`. Unknown
fields, unknown schemas, booleans where integers are expected and malformed
shapes are refused, so the identity cannot be silently misread. There is
deliberately no arena `slots` field: the recorded trace's arena sizes are
per-class values, not one scalar.

Publication is failure-atomic for errors the process can handle (task 1.4):
both outputs are written and flushed to temporary files, the sidecar is
renamed into place first and the STRP after it, so an STRP never appears
without a sidecar beside it; a failure restores what was there before. The
sidecar carries the STRP's digest (`strp_sha256`), and **a pair is published
when the STRP's bytes have that digest**. It is not crash-atomic: a process
killed between the two renames leaves a state the digest shows and another
build repairs. Nothing reads the digest yet — bundling (task 3.1, open) must
check it before taking a pair.

## What the provenance declares

The sidecar declares, deterministically (sorted keys, indent, trailing
newline):

- the builder name and version;
- the exact weights as strings (decode `"1"`, prompt the exact rational);
- the full parsed manifest identity, the manifest path and its SHA-256 over
  the raw bytes;
- every trace read, with its path and SHA-256;
- the shape, `strp_slots` (the derived header value) with an explicit
  `strp_slots_semantics` note (derived value, semantics unverified, no current
  consumer reads offset 16);
- the observed and total pair counts, the tie-break, and per-pair raw
  decode/prompt counts with the exact weighted count;
- the STRP path and `strp_sha256`;
- a display-only `source` string intended for the Component export (task 3.2,
  open).

The `source` string carries the **complete** prompts manifest identity as
deterministic canonical JSON — `json.dumps(manifest, sort_keys=True,
separators=(',', ':'), ensure_ascii=False)`: schema, checkpoint
`component_digest`/`model_revision`/`layers`/`experts_per_layer`, `template`,
and every question `id`/`text`/`length_tokens`, including any
`representativeness` declaration — next to the builder name/version, the
manifest SHA-256 and every trace SHA-256, ending with `display-only
provenance, representative only for the declared manifest`. Its size scales
with the manifest (every question text is embedded); any export size bound is
a Component-side decision (tasks 3.1/3.3, open).

**Display-only means display-only.** Per the change's spec delta on
`model-component-graph-contract`, the specification requires that no token a
Model Instance computes depends on the declaration; that the Runtime validates
a trace-built ranking exactly as it validates any ranking (shape, pairs,
bounds) and carries the declaration through to display and diagnostics
unchanged; that no Provider treats a declared ranking as representative of any
distribution other than the one its manifest declares; that seeding stays the
Provider's opt-in decision within its quota, and that a request whose prompts
fall outside the declared manifest computes the same tokens as without the
ranking — only which experts are resident first may differ. The specification
also requires that a ranking whose `source` declares no prompts manifest
(Strata's bundled files, a hand-written ranking) is served and validated
exactly as before, and that nothing infers representativeness from its
absence. No built ranking is served yet, so these requirements are not
exercised by a served ranking today.

## What representativeness means — and does not mean

A ranking is **representative for the prompt distribution its manifest
declares, and nothing else** (design D2). Schema `magnetar:expert-prompts@2`
adds an optional `representativeness` object with exactly three required
nonempty string fields — `distribution` (the target distribution), `basis`
(the evidence or decision behind the claim) and `limitations` (what the
declaration does not cover). The declaration is the manifest author's claim,
not a measurement: it travels verbatim inside the manifest identity, so the
sidecar and the display-only `source` string carry it automatically. A
`representativeness` field in an `@1` manifest is refused as an unknown field,
so the schema version always says exactly what was declared.

What it does **not** mean:

- **Not general.** No ranking may be described as general unless a measurement
  on prompts held out from its manifest shows it. The recorded evidence argues
  against assuming it: two questions in the one recorded trace cover each
  other poorly in both directions.
- **The first manifest is narrow.**
  [`first-prompts-manifest.json`](../../openspec/changes/build-expert-rankings-from-routing-traces/first-prompts-manifest.json)
  declares exactly four questions from one harness — the recorded qwen4exp CUDA
  harness's Strata-protocol prompt family — on one checkpoint
  (Qwen3.8-Flash-Next IQ2_XS, 48 layers x 512 experts), asked in two recorded
  runs. It is not declared representative of user traffic, of other prompt
  families, or of other checkpoints. Its own `limitations` record the
  unresolved discrepancies rather than silently resolving them: the
  cold/warm-pass prompt's length (5 tokens by two independent tokenizer
  implementations, "6-token" in another change's prose), the model revision
  and Component pin not verifiable against the runs' own downloads, the empty
  template (raw plain text, no chat template), and the 4,032-token long prompt
  deliberately not declared (its verbatim text would scale the display-only
  `source` string by tens of KB while the export bounds are an open task
  3.1/3.3 decision).
- **No held-out or GPU result exists.** Tasks 4.1 (held-out replay), 4.2 (one
  GPU run) and 4.3 (the replacement decision rule of design D4) are open; a
  built ranking replaces nothing until both arms measure at least as well as
  the Strata ranking beside it. No Component bundles a built ranking yet
  (tasks 3.1–3.3 open), so no trace-built `source` string is served today.

## Where the evidence lives

- the change directory
  [`openspec/changes/build-expert-rankings-from-routing-traces/`](../../openspec/changes/build-expert-rankings-from-routing-traces/proposal.md):
  [proposal](../../openspec/changes/build-expert-rankings-from-routing-traces/proposal.md),
  [design](../../openspec/changes/build-expert-rankings-from-routing-traces/design.md)
  (D1 weighting, D2 representativeness, D4 measurement),
  [tasks](../../openspec/changes/build-expert-rankings-from-routing-traces/tasks.md),
  the spec delta, `first-prompts-manifest.json` and `d1-weight-study.json`;
- the tools:
  [`tools/build_expert_ranking.py`](../../tools/build_expert_ranking.py),
  [`tools/expert_policy_replay.py`](../../tools/expert_policy_replay.py),
  [`tools/expert_weight_study.py`](../../tools/expert_weight_study.py), and
  their tests in `tools/tests/`.
