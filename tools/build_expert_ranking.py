#!/usr/bin/env python3
"""Builds an expert popularity ranking (STRP v1) from MAGNETAR_CUDA_EXPERT_TRACE routing traces.

usage: build_expert_ranking.py TRACE [TRACE ...] --manifest JSON --output STRP
                                    --prompt-weight W [--sidecar JSON]

Reads one or more expert-arena traces (the format tools/expert_policy_replay.py
parses; this tool reuses its parse() and table_layers(), it does not re-implement
the trace parser) together with a prompts manifest, counts every lookup per
(layer, expert) pair under an explicit decode/prompt weighting (design D1 of
openspec/changes/build-expert-rankings-from-routing-traces), and emits:

  - an STRP v1 file (the format `expert_policy_replay.py --profile` reads and
    Magnetar-component-Qwen's expert_priors.rs parses): the magic 'STRP', five
    little-endian uint32 (version 1, layers, experts_per_layer, slots, observed
    pair count), then the observed pairs as two little-endian uint16 each,
    hottest first, then a complete layers*experts i32 inverse rank table
    (-1 for an unobserved pair, the pair's zero-based rank otherwise). The
    header `slots` field (offset 16) is DERIVED as layers*experts_per_layer:
    all three measured Strata STRP files carry slots == pairs ==
    layers*experts and no current consumer reads offset 16
    (replay.read_profile discards it, expert_priors.rs parse ignores it), so
    its semantics are unverified and no arena scalar is put there (the real
    trace's per-class arena S values are per-class, not one scalar);
  - a JSON provenance sidecar (schema magnetar:expert-ranking-provenance@1)
    carrying the builder identity, the exact weights, the full manifest
    identity, the SHA-256 of the manifest and of every trace, the shape, the
    per-pair raw and weighted counts, the tie-break and a display-only
    `source` string for the Component export (task 3.2). The `source` string
    carries the COMPLETE prompts manifest identity as deterministic canonical
    JSON — json.dumps(manifest, sort_keys=True, separators=(',', ':'),
    ensure_ascii=False): schema, checkpoint component_digest/model_revision/
    layers/experts_per_layer, template, and every question
    id/text/length_tokens — next to the builder name/version, the manifest
    SHA-256 and every trace SHA-256, in the format '... prompts manifest
    sha256 <digest> canonical <json>, traces sha256 ...; display-only ...'.
    Limitation: the `source` size scales with the manifest (every question
    text is embedded); any export size bound is a Component-side decision
    (tasks 3.1/3.3), and the Component repin/serving (task 3.2) remains open.

Only observed pairs are emitted, hottest first; no order is invented for
unobserved pairs. Pairs are ordered by weighted count descending, then layer
ascending, then expert ascending (recorded in the sidecar as `tie_break`).
Counts are exact rationals (fractions.Fraction): decode lookups weigh 1,
prompt lookups weigh exactly --prompt-weight.

--prompt-weight is REQUIRED and accepts an exact rational as a decimal
("0.5") or a fraction ("1/2"), with 0 <= weight <= 1. Requiring the weight
deliberately chooses no D1 default of its own: the PROVISIONAL IN-SAMPLE
selection (prompt weight 1/4, task 1.3, which remains open pending held-out
evidence) is recorded in design.md D1 of
openspec/changes/build-expert-rankings-from-routing-traces, not wired into
this CLI and not claimed as a measured-general default.

Prompts manifest (versioned formats, schemas magnetar:expert-prompts@1 and
magnetar:expert-prompts@2; tasks 2.1/2.2 of
openspec/changes/build-expert-rankings-from-routing-traces):

  {
    "schema": "magnetar:expert-prompts@1" | "magnetar:expert-prompts@2",
    "checkpoint": {
      "component_digest": "<nonempty string>",
      "model_revision": "<nonempty string>",
      "layers": <positive integer <= 65536>,
      "experts_per_layer": <positive integer <= 65536>
    },
    "template": "<string, empty allowed>",
    "questions": [
      {"id": "<nonempty unique string>", "text": "<nonempty string>",
       "length_tokens": <nonnegative integer>},
      ...
    ],
    "representativeness": {              // @2 only, optional
      "distribution": "<nonempty string>",
      "basis": "<nonempty string>",
      "limitations": "<nonempty string>"},
    "tokenizer": {                       // @2 only, optional
      "name": "<nonempty string>", "repository": "<nonempty string>",
      "revision": "<40 lowercase hex>", "file": "<nonempty string>",
      "file_sha256": "<64 lowercase hex>", "vocab_sha256": "<64 lowercase hex>",
      "merges_sha256": "<64 lowercase hex>"}
  }

@1 is the initial format and keeps loading unchanged. @2 adds the optional
`representativeness` object: how a prompt set is declared representative of a
distribution (design D2, task 2.1). The declaration is the manifest author's
claim, carried verbatim into the sidecar and the display-only `source` string
(the canonical manifest JSON embeds it); it declares the target distribution,
the basis (the evidence or decision behind the claim) and the limitations.
It is NOT a measurement: per design D2 a ranking is representative only for
the distribution its manifest declares, and no ranking may be described as
general unless a measurement on prompts held out from its manifest shows it
(task 4). A `representativeness` field in an @1 manifest is refused as an
unknown field, so the version always says exactly what was declared.
@2 also takes an optional `tokenizer` object naming the tokenizer that produced
the questions' `length_tokens`: its name, the Hugging Face repository and the
commit `revision` the GGUF `file` was read from, that file's SHA-256 and the
SHA-256 of its vocabulary and merges. Every field is required when the object
is present, and an @1 manifest refuses it as an unknown field.

The shape lives in `checkpoint` because the STRP header needs it and a
looked-up (layer, expert) outside it is refused; it is only `layers` and
`experts_per_layer` (their product must fit the uint32 header field). There
is deliberately no arena `slots` field: the real trace's arena sizes are
per-class S values, not one scalar, and the STRP header's offset-16 field is
derived as layers*experts_per_layer (see above). Unknown fields (a `slots`
field included), unknown schemas, booleans where integers are expected and
malformed shapes are refused, so the manifest identity cannot be silently
misread.

Every output is serialized in memory before anything is written; output and
sidecar paths that alias any input (a trace or the manifest) — by normalized
real path, symlink or hardlink (os.path.samefile on existing files) — or that
alias each other are refused before either file is opened.

Publication (task 1.4): the sidecar carries the STRP's digest (`strp_sha256`),
and a pair is published when the STRP's bytes have that digest. Both outputs
are written and flushed to temporary files beside their targets, a sidecar
already there is copied to a third one, then the sidecar is renamed into place
and the STRP after it. So:

  - any failure leaves the files that were there before, or none: when the
    second rename fails, the previous sidecar is put back (or the new one
    removed), and the temporary files are removed;
  - an STRP never appears without a sidecar beside it. A process killed between
    the two renames leaves the new sidecar with the previous STRP, or with
    none: the digest tells, and building again repairs it. A killed build can
    also leave temporary files, named `.<output>.<hex>.tmp`;
  - two builds of the same output at once can leave one's sidecar with the
    other's STRP: the digest tells.

An output that exists and is not a regular file is refused; a symbolic link is
followed and its target replaced.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import struct
import sys
from fractions import Fraction

import expert_policy_replay as replay

BUILDER_NAME = "tools/build_expert_ranking.py"
BUILDER_VERSION = "0.3.0"
MANIFEST_SCHEMA_V1 = "magnetar:expert-prompts@1"
MANIFEST_SCHEMA_V2 = "magnetar:expert-prompts@2"
MANIFEST_SCHEMAS = (MANIFEST_SCHEMA_V1, MANIFEST_SCHEMA_V2)
PROVENANCE_SCHEMA = "magnetar:expert-ranking-provenance@1"
TIE_BREAK = "weighted count descending, then layer ascending, then expert ascending"
MAX_PAIR_HALF = 65536  # layers and experts_per_layer fit the uint16 halves of a pair
MAX_U32 = (1 << 32) - 1


class BuildError(Exception):
    """A refused build: the message names the cause for the operator."""


def _is_int(value):
    """True for a JSON integer, False for a bool (bool is a subclass of int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _require_object(value, what, keys):
    if not isinstance(value, dict):
        raise BuildError(f"{what} must be an object")
    unknown = sorted(set(value) - set(keys))
    if unknown:
        raise BuildError(f"{what} has unknown field(s): {', '.join(unknown)}")
    missing = sorted(set(keys) - set(value))
    if missing:
        raise BuildError(f"{what} is missing field(s): {', '.join(missing)}")


def _require_nonempty_string(value, what):
    if not isinstance(value, str) or not value:
        raise BuildError(f"{what} must be a nonempty string")


TOKENIZER_FIELDS = ["name", "repository", "revision", "file", "file_sha256",
                    "vocab_sha256", "merges_sha256"]
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _validate_tokenizer(tokenizer):
    """The @2 `tokenizer` object: the tokenizer that produced length_tokens.
    The revision is the Hugging Face repository commit the GGUF shard was read
    from (40 lowercase hex); the digests are lowercase SHA-256 hex."""
    _require_object(tokenizer, "tokenizer", TOKENIZER_FIELDS)
    for field in ("name", "repository", "file"):
        _require_nonempty_string(tokenizer[field], f"tokenizer.{field}")
    for field, pattern in (("revision", _HEX40), ("file_sha256", _HEX64),
                           ("vocab_sha256", _HEX64), ("merges_sha256", _HEX64)):
        value = tokenizer[field]
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise BuildError(f"tokenizer.{field} must be lowercase hex of the right length")


def load_manifest(path):
    """Reads and validates the prompts manifest; returns (manifest, raw bytes)."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        doc = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BuildError(f"{path}: the manifest is not valid JSON: {error}")
    if not isinstance(doc, dict):
        raise BuildError("the manifest must be an object")
    required = ["schema", "checkpoint", "template", "questions"]
    unknown = sorted(set(doc) - set(required) - {"representativeness", "tokenizer"})
    if unknown:
        raise BuildError(f"the manifest has unknown field(s): {', '.join(unknown)}")
    missing = sorted(set(required) - set(doc))
    if missing:
        raise BuildError(f"the manifest is missing field(s): {', '.join(missing)}")
    if doc["schema"] not in MANIFEST_SCHEMAS:
        raise BuildError(f"{path}: unknown manifest schema {doc['schema']!r} "
                         f"(expected one of {', '.join(repr(s) for s in MANIFEST_SCHEMAS)})")
    if "representativeness" in doc:
        if doc["schema"] != MANIFEST_SCHEMA_V2:
            raise BuildError(f"the manifest has unknown field(s): representativeness "
                             f"(it is defined only by {MANIFEST_SCHEMA_V2!r})")
        _require_object(doc["representativeness"], "representativeness",
                        ["distribution", "basis", "limitations"])
        for field in ("distribution", "basis", "limitations"):
            _require_nonempty_string(doc["representativeness"][field],
                                     f"representativeness.{field}")
    if "tokenizer" in doc:
        if doc["schema"] != MANIFEST_SCHEMA_V2:
            raise BuildError(f"the manifest has unknown field(s): tokenizer "
                             f"(it is defined only by {MANIFEST_SCHEMA_V2!r})")
        _validate_tokenizer(doc["tokenizer"])
    checkpoint = doc["checkpoint"]
    _require_object(checkpoint, "checkpoint",
                    ["component_digest", "model_revision", "layers", "experts_per_layer"])
    _require_nonempty_string(checkpoint["component_digest"], "checkpoint.component_digest")
    _require_nonempty_string(checkpoint["model_revision"], "checkpoint.model_revision")
    for field in ("layers", "experts_per_layer"):
        value = checkpoint[field]
        if not _is_int(value) or value <= 0:
            raise BuildError(f"checkpoint.{field} must be a positive integer")
        if value > MAX_PAIR_HALF:
            raise BuildError(f"checkpoint.{field} must be at most {MAX_PAIR_HALF} "
                             f"(the uint16 half of an STRP pair)")
    product = checkpoint["layers"] * checkpoint["experts_per_layer"]
    if product > MAX_U32:
        raise BuildError(f"checkpoint.layers * checkpoint.experts_per_layer = {product} "
                         f"exceeds the uint32 STRP header field (max {MAX_U32})")
    if not isinstance(doc["template"], str):
        raise BuildError("template must be a string (empty allowed)")
    questions = doc["questions"]
    if not isinstance(questions, list) or not questions:
        raise BuildError("questions must be a nonempty array")
    seen_ids = set()
    for index, question in enumerate(questions):
        what = f"questions[{index}]"
        _require_object(question, what, ["id", "text", "length_tokens"])
        _require_nonempty_string(question["id"], f"{what}.id")
        if question["id"] in seen_ids:
            raise BuildError(f"{what}.id {question['id']!r} is repeated")
        seen_ids.add(question["id"])
        _require_nonempty_string(question["text"], f"{what}.text")
        if not _is_int(question["length_tokens"]) or question["length_tokens"] < 0:
            raise BuildError(f"{what}.length_tokens must be a nonnegative integer")
    return doc, raw


def parse_prompt_weight(text):
    """The exact prompt weight: a decimal or fraction string, 0 <= weight <= 1."""
    try:
        weight = Fraction(text.strip())
    except (ValueError, ZeroDivisionError):
        raise BuildError(f"--prompt-weight {text!r} is not an exact rational "
                         f"(decimal or fraction, e.g. 0.5 or 1/2)")
    if not 0 <= weight <= 1:
        raise BuildError(f"--prompt-weight must satisfy 0 <= weight <= 1, got {text!r}")
    return weight


def count_lookups(trace_paths, shape):
    """Counts every lookup per (layer, expert) across the traces.

    Returns {(layer, expert): [decode_lookups, prompt_lookups]}. A looked-up
    table without a parseable layer, or a pair outside the manifest shape, is
    refused with an error naming the pair and the shape.
    """
    layers, experts = shape["layers"], shape["experts_per_layer"]
    counts = {}
    for path in trace_paths:
        try:
            _, tables, _, groups = replay.parse(path)
        except Exception as error:
            raise BuildError(f"{path}: unparseable trace: {error}")
        layer_of = replay.table_layers(tables)
        for decode, _, _, lookups in groups:
            for table, expert, _, _ in lookups:
                if table not in layer_of:
                    raise BuildError(f"{path}: looked-up table {table} has no parseable layer "
                                     f"(its name does not match 'layers.<n>.'; "
                                     f"known tables: {sorted(tables)})")
                layer = layer_of[table]
                if not (0 <= layer < layers and 0 <= expert < experts):
                    raise BuildError(f"{path}: looked-up pair (layer {layer}, expert {expert}) "
                                     f"is outside the manifest shape "
                                     f"(layers {layers}, experts_per_layer {experts})")
                slot = counts.setdefault((layer, expert), [0, 0])
                slot[0 if decode else 1] += 1
    return counts


def rank_pairs(counts, prompt_weight):
    """Orders the observed pairs hottest first under the exact weighting.

    Returns [(layer, expert, decode, prompt, weighted)] sorted by weighted
    count descending, then layer ascending, then expert ascending.
    """
    ranked = []
    for (layer, expert), (decode, prompt) in counts.items():
        weighted = Fraction(decode) + Fraction(prompt) * prompt_weight
        ranked.append((layer, expert, decode, prompt, weighted))
    ranked.sort(key=lambda item: (-item[4], item[0], item[1]))
    return ranked


def emit_strp(shape, ranked):
    """The STRP v1 bytes: header, observed pairs hottest first, inverse rank table.

    The header `slots` field (offset 16) is derived as layers*experts_per_layer:
    all three measured Strata files carry slots == pairs == layers*experts and
    no current consumer reads offset 16, so no independent arena scalar is
    emitted there. The product is checked against the uint32 header field
    before any allocation or packing.
    """
    layers, experts = shape["layers"], shape["experts_per_layer"]
    slots = layers * experts
    if slots > MAX_U32:
        raise BuildError(f"layers * experts_per_layer = {slots} exceeds the uint32 "
                         f"STRP header field (max {MAX_U32})")
    parts = [struct.pack("<4s5I", b"STRP", 1, layers, experts, slots, len(ranked))]
    for layer, expert, _, _, _ in ranked:
        parts.append(struct.pack("<HH", layer, expert))
    table = [-1] * (layers * experts)
    for rank, (layer, expert, _, _, _) in enumerate(ranked):
        table[layer * experts + expert] = rank
    parts.append(struct.pack(f"<{len(table)}i", *table))
    return b"".join(parts)


def build_sidecar(manifest, manifest_raw, manifest_path, trace_paths, shape,
                  prompt_weight, ranked, strp_path, strp_bytes):
    """The deterministic provenance sidecar bytes (sorted keys, indent, newline)."""
    traces = []
    for path in trace_paths:
        with open(path, "rb") as f:
            traces.append({"path": path, "sha256": hashlib.sha256(f.read()).hexdigest()})
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    trace_digests = " ".join(entry["sha256"] for entry in traces)
    # The COMPLETE prompts manifest identity as deterministic canonical JSON
    # (decided source format, PR #455 review issuecomment-7963821492): schema,
    # checkpoint component_digest/model_revision/layers/experts_per_layer,
    # template, and every question id/text/length_tokens. Limitation: the
    # source size scales with the manifest; Component export bounds remain
    # with tasks 3.1/3.3 and the Component repin/serving (task 3.2) is open.
    canonical_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False)
    layers, experts = shape["layers"], shape["experts_per_layer"]
    source = (f"{BUILDER_NAME} {BUILDER_VERSION}, prompts manifest {manifest['schema']} "
              f"sha256 {manifest_digest} canonical {canonical_manifest}, "
              f"traces sha256 {trace_digests}; display-only "
              f"provenance, representative only for the declared manifest")
    doc = {
        "schema": PROVENANCE_SCHEMA,
        "builder": {"name": BUILDER_NAME, "version": BUILDER_VERSION},
        "weights": {"decode": "1", "prompt": str(prompt_weight)},
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_digest,
        "traces": traces,
        "shape": {"layers": layers, "experts_per_layer": experts},
        "strp_slots": layers * experts,
        "strp_slots_semantics": (
            "the STRP header slots field (offset 16) is derived as "
            "layers*experts_per_layer because all three measured Strata STRP files "
            "carry header slots == pairs == layers*experts (48x512 -> 24576, "
            "48x256 -> 12288, 40x256 -> 10240) with file size 24 + 4*pairs + "
            "4*slots; the field's semantics are unverified and no current consumer "
            "reads offset 16 (expert_policy_replay.read_profile discards it, "
            "Magnetar-component-Qwen expert_priors.rs parse ignores it), so no "
            "per-class arena scalar from the trace is emitted there"),
        "pairs": {"observed": len(ranked), "total": layers * experts},
        "tie_break": TIE_BREAK,
        "ranking": [
            {"rank": rank, "layer": layer, "expert": expert,
             "decode_lookups": decode, "prompt_lookups": prompt,
             "weighted_count": str(weighted)}
            for rank, (layer, expert, decode, prompt, weighted) in enumerate(ranked)
        ],
        "strp": strp_path,
        "strp_sha256": hashlib.sha256(strp_bytes).hexdigest(),
        "source": source,
    }
    return (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _realpath(path):
    return os.path.normcase(os.path.realpath(path))


def _aliases(first, second):
    """True when two paths name the same file, symlinks and hardlinks included.

    Existing files are compared by identity with os.path.samefile; when either
    side does not exist yet (FileNotFoundError) the normalized real paths are
    compared instead, which still catches a symlinked parent directory. Any
    other OSError propagates so the caller fails closed.
    """
    try:
        return os.path.samefile(first, second)
    except FileNotFoundError:
        return _realpath(first) == _realpath(second)


def check_output_paths(output, sidecar, inputs):
    """Refuses output/sidecar paths aliasing an input or each other, before any write."""
    for label, path in (("--output", output), ("--sidecar", sidecar)):
        for input_path in inputs:
            if _aliases(path, input_path):
                raise BuildError(f"{label} {path!r} aliases an input file "
                                 f"({input_path!r}); refusing to overwrite it")
    if _aliases(output, sidecar):
        raise BuildError("--output and --sidecar name the same file")


def _write_temporary(target, data):
    """Writes `data`, flushed to disk, to a new file beside `target`; returns its path."""
    directory, name = os.path.split(target)
    temporary = os.path.join(directory, f".{name}.{secrets.token_hex(8)}.tmp")
    f = open(temporary, "xb")
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(target):
            shutil.copymode(target, temporary)
    except BaseException:
        _remove_if_present(temporary)
        raise
    return temporary


def _remove_if_present(path):
    try:
        os.remove(path)
    except OSError:
        pass


def publish(strp_path, strp_bytes, sidecar_path, sidecar_bytes):
    """Publishes both outputs; a failure restores the files that were there before.

    A killed process restores nothing: the module's documentation says what it
    can leave.
    """
    strp, sidecar = os.path.realpath(strp_path), os.path.realpath(sidecar_path)
    for path in (strp, sidecar):
        if os.path.exists(path) and not os.path.isfile(path):
            raise BuildError(f"{path!r} exists and is not a regular file")
    new_strp = new_sidecar = previous_sidecar = None
    try:
        new_strp = _write_temporary(strp, strp_bytes)
        new_sidecar = _write_temporary(sidecar, sidecar_bytes)
        if os.path.exists(sidecar):
            with open(sidecar, "rb") as f:
                previous_sidecar = _write_temporary(sidecar, f.read())
        os.replace(new_sidecar, sidecar)
        os.replace(new_strp, strp)
    except BaseException as error:
        # A rename takes its temporary file away: the sidecar's gone and the
        # STRP's still there is the one state to undo.
        if (new_sidecar is not None and not os.path.exists(new_sidecar)
                and os.path.exists(new_strp)):
            try:
                if previous_sidecar is None:
                    os.remove(sidecar)
                else:
                    os.replace(previous_sidecar, sidecar)
            except OSError as undo:
                kept, previous_sidecar = previous_sidecar, None
                raise BuildError(
                    f"{strp!r} was not published ({error}) and {sidecar!r}, which is the "
                    f"new sidecar, could not be undone ({undo})"
                    + (f"; the previous one is in {kept!r}" if kept else "")) from error
        raise
    finally:
        for temporary in (new_strp, new_sidecar, previous_sidecar):
            if temporary is not None:
                _remove_if_present(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build an STRP v1 expert ranking from routing traces and a prompts manifest.")
    parser.add_argument("traces", nargs="+", metavar="TRACE",
                        help="one or more MAGNETAR_CUDA_EXPERT_TRACE traces")
    parser.add_argument("--manifest", required=True, help="the prompts manifest JSON")
    parser.add_argument("--output", required=True, help="the STRP file to write")
    parser.add_argument("--prompt-weight", required=True,
                        help="exact prompt lookup weight (decimal or fraction, 0 <= w <= 1); "
                             "decode lookups weigh 1")
    parser.add_argument("--sidecar", default=None,
                        help="the provenance sidecar JSON (default: OUTPUT.provenance.json)")
    args = parser.parse_args(argv)

    sidecar_path = args.sidecar if args.sidecar else args.output + ".provenance.json"
    try:
        prompt_weight = parse_prompt_weight(args.prompt_weight)
        manifest, manifest_raw = load_manifest(args.manifest)
        shape = {field: manifest["checkpoint"][field]
                 for field in ("layers", "experts_per_layer")}
        counts = count_lookups(args.traces, shape)
        ranked = rank_pairs(counts, prompt_weight)
        # Everything is serialized before anything is written.
        strp_bytes = emit_strp(shape, ranked)
        sidecar_bytes = build_sidecar(manifest, manifest_raw, args.manifest, args.traces,
                                      shape, prompt_weight, ranked, args.output,
                                      strp_bytes)
        check_output_paths(args.output, sidecar_path, list(args.traces) + [args.manifest])
        publish(args.output, strp_bytes, sidecar_path, sidecar_bytes)
    except BuildError as error:
        print(f"build_expert_ranking: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"build_expert_ranking: {error}", file=sys.stderr)
        return 1
    except (MemoryError, struct.error) as error:
        print(f"build_expert_ranking: cannot emit the STRP for this shape: {error}",
              file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({len(ranked)} observed pairs of "
          f"{shape['layers'] * shape['experts_per_layer']}) and {sidecar_path}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
