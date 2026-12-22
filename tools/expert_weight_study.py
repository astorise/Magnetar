#!/usr/bin/env python3
"""Evaluates the D1 prompt-weight grid on one recorded expert-arena trace (task 1.3).

The mechanical selection is PROVISIONAL and IN-SAMPLE: task 1.3 remains open until
held-out evidence supports a default.

usage: expert_weight_study.py TRACE --layers N --experts-per-layer M --output JSON
                                   [--expect-sha256 HEX]

For each prompt weight w on the exact rational grid {0, 1/8, 1/4, 3/8, 1/2, 5/8,
3/4, 7/8, 1} (decode weight fixed to 1), this tool builds the ranking exactly as
tools/build_expert_ranking.py does — count_lookups, rank_pairs, emit_strp — writes
the STRP to a temporary file outside the repository, reads it back through
expert_policy_replay.read_profile (round-trip check), seeds the arena with
profile_seeds, and replays the lru-profile policy on the whole trace. It records
the exact integer hits/lookups (and exact fraction strings) overall, per episode,
and at each episode's first appearance (its first decode group and its prompt
groups). The lookup counts are weight-independent, so count_lookups runs once
outside the weight loop; everything downstream of it runs per weight.

Two comparators are computed once on the same trace: plain lru and
belady-decode. One gate is mandatory and aborts the study without writing any
measurement when it fails:

  - harness gate: the plain lru replay must reproduce the trace's own hit/miss
    on every lookup (agree[0] == agree[1] == total lookups, nonzero), or the
    trace does not replay as recorded and no weight means anything.

The belady-decode comparison is INFORMATIVE ONLY, never a validity gate:
belady-decode starts from an empty arena and works online from the sequence,
while lru-profile starts seeded from the ranking built on this same trace, so
a seeded profile can exceed belady-decode's decode hits (the seed is
information belady-decode does not have). The JSON records both numbers and
whether the inequality holds on this trace, whatever the answer.

The mechanical selection rule is fixed in advance: maximize overall decode hits,
then overall prompt hits, then the smallest w. It is not a measured-general
default: the ranking and replay use the same trace, so the JSON marks the
result provisional and in-sample. All weights are reported, not only the
winner; if seeding is worse than plain LRU the JSON says so.

The output JSON (schema magnetar:expert-weight-study@1, deterministic: sorted
keys, indent, trailing newline) carries the trace's SHA-256 and basename (never
an absolute local path), the shape, the arenas, the grid, the mandatory harness
gate's exact numbers, the informative belady-decode comparison, the
comparators, every weight's metrics, the selected weight and the selection
rule and an explicit provisional/in-sample evaluation status. Python stdlib only;
it imports build_expert_ranking and
expert_policy_replay rather than duplicating their parsers, ranking or replay.

Limits, by design: the fit is on this one recorded trace only; no held-out or
generalization claim is made (design D2, tasks 2.x/4.x stay open).
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from fractions import Fraction

import build_expert_ranking as builder
import expert_policy_replay as replay

STUDY_NAME = "tools/expert_weight_study.py"
STUDY_VERSION = "0.1.0"
STUDY_SCHEMA = "magnetar:expert-weight-study@1"
GRID = [Fraction(i, 8) for i in range(9)]  # 0, 1/8, 1/4, ..., 1
DECODE_WEIGHT = Fraction(1)
SELECTION_RULE = ("maximize overall decode hits, then overall prompt hits, "
                  "then the smallest prompt weight w")
EVALUATION_STATUS = ("provisional in-sample selection on the recorded trace; "
                     "held-out evaluation is required before treating the selected "
                     "weight as a default")
HARNESS_RULE = ("the plain lru replay must reproduce the trace's own hit/miss on "
                "every lookup (agree[0] == agree[1] == total lookups, nonzero)")
ORACLE_NOTE = ("informative only, never a validity gate: belady-decode starts from an "
               "empty arena and works online from the sequence, while lru-profile starts "
               "seeded from the ranking built on this same trace, so a seeded profile can "
               "exceed belady-decode's decode hits")
PROFILE_PAIR_LIMIT = 1 << 30  # as many of the profile's first pairs as fit (the replay CLI default)
TOP_PAIRS = 10  # how many of each weight's hottest pairs the JSON records as evidence
# Required by replay.replay's signature; the lru / lru-profile / belady-decode
# policies used here do not read these values.
MARGIN = 1.5
DECAY = 0.7
SEED = 1


class StudyError(Exception):
    """A refused study: the message names the cause for the operator."""


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def hit_rate(hits, lookups):
    """The exact hit rate as a fraction string ('0' when there were no lookups)."""
    if lookups == 0:
        return "0"
    return str(Fraction(hits, lookups))


def metrics(lookups, hits):
    return {"lookups": lookups, "hits": hits, "hit_rate": hit_rate(hits, lookups)}


def aggregate(eps, per_group):
    """Overall, per-episode and first-appearance metrics of one replay.

    per_group is replay.replay's per-group list of (group index, decode,
    lookups, hits). An episode's first appearance is its first decode group and
    its prompt groups: what the episode finds in the arena the previous
    episode's decode left behind.
    """
    ep_of_group = {}
    for k, ep in enumerate(eps):
        for g in range(ep["first"], ep["last"] + 1):
            ep_of_group[g] = k
    overall = {"decode": [0, 0], "prompt": [0, 0]}
    per_ep = [{"decode": [0, 0], "prompt": [0, 0]} for _ in eps]
    first_decode = [None] * len(eps)
    prompt_groups = [[] for _ in eps]
    for gi, is_decode, n, h in per_group:
        k = ep_of_group[gi]
        kind = "decode" if is_decode else "prompt"
        overall[kind][0] += n
        overall[kind][1] += h
        per_ep[k][kind][0] += n
        per_ep[k][kind][1] += h
        if is_decode:
            if first_decode[k] is None:
                first_decode[k] = (gi, n, h)
        else:
            prompt_groups[k].append((gi, n, h))
    return {
        "overall": {kind: metrics(*overall[kind]) for kind in ("decode", "prompt")},
        "episodes": [
            {"episode": k,
             "decode": metrics(*per_ep[k]["decode"]),
             "prompt": metrics(*per_ep[k]["prompt"])}
            for k in range(len(eps))
        ],
        "first_appearance": [
            {"episode": k,
             "first_decode_group": (None if first_decode[k] is None else
                                    dict({"group": first_decode[k][0]},
                                         **metrics(first_decode[k][1], first_decode[k][2]))),
             "prompt_groups": dict({"count": len(prompt_groups[k]),
                                    "first_group": (prompt_groups[k][0][0] if prompt_groups[k]
                                                    else None),
                                    "last_group": (prompt_groups[k][-1][0] if prompt_groups[k]
                                                   else None)},
                                   **metrics(sum(n for _, n, _ in prompt_groups[k]),
                                             sum(h for _, _, h in prompt_groups[k])))}
            for k in range(len(eps))
        ],
    }


def run_policy(groups, arenas, policy, nexts, seeds=None):
    """One replay of the whole trace; popularity is unused by these policies."""
    popularity = defaultdict(int)
    return replay.replay(groups, arenas, policy, MARGIN, DECAY, SEED, popularity, nexts, seeds)


def check_harness(agree, total_lookups):
    """The mandatory harness gate: plain lru must reproduce the trace's own hit/miss."""
    if total_lookups <= 0 or agree[0] != total_lookups or agree[1] != total_lookups:
        raise StudyError(
            f"harness gate failed: the plain lru replay agrees with the trace's own "
            f"hit/miss on {agree[1]} of {agree[0]} lookups but the trace has "
            f"{total_lookups}; the trace does not replay as recorded, so no prompt "
            f"weight is measured")


def oracle_comparison(belady_decode_hits, weight_results):
    """The INFORMATIVE belady-decode comparison; never refuses (see ORACLE_NOTE)."""
    max_profile = max(e["metrics"]["overall"]["decode"]["hits"] for e in weight_results)
    return {"informative_only": True, "note": ORACLE_NOTE,
            "belady_decode_overall_decode_hits": belady_decode_hits,
            "max_lru_profile_overall_decode_hits": max_profile,
            "belady_decode_at_least_max_lru_profile": belady_decode_hits >= max_profile}


def select_weight(weight_results):
    """The selection rule fixed in advance (see SELECTION_RULE)."""
    def key(entry):
        overall = entry["metrics"]["overall"]
        return (-overall["decode"]["hits"], -overall["prompt"]["hits"], entry["weight"])
    return min(weight_results, key=key)


def run_weight(index, weight, counts, shape, tables, groups, arenas, eps, nexts, tmpdir):
    """The per-weight pipeline: rank, emit STRP, round-trip, seed, replay lru-profile."""
    ranked = builder.rank_pairs(counts, weight)
    strp_path = os.path.join(tmpdir, f"rank-{index}.strp")
    with open(strp_path, "wb") as f:
        f.write(builder.emit_strp(shape, ranked))
    layers, experts, pairs = replay.read_profile(strp_path)
    if ((layers, experts) != (shape["layers"], shape["experts_per_layer"])
            or pairs != [(layer, expert) for layer, expert, _, _, _ in ranked]):
        raise StudyError(f"internal error: the STRP built at prompt weight {weight} "
                         f"does not round-trip through read_profile")
    seeds = replay.profile_seeds(pairs, tables, groups, PROFILE_PAIR_LIMIT)
    per_group, prompt_stats, _ = run_policy(groups, arenas, "lru-profile", nexts, seeds)
    agg = aggregate(eps, per_group)
    if [agg["overall"]["prompt"]["lookups"], agg["overall"]["prompt"]["hits"]] != prompt_stats:
        raise StudyError(f"internal error: the prompt totals disagree at prompt weight {weight}")
    return {
        "weight": weight,
        "observed_pairs": len(ranked),
        "top_pairs": [
            {"rank": rank, "layer": layer, "expert": expert,
             "decode_lookups": decode, "prompt_lookups": prompt,
             "weighted_count": str(weighted)}
            for rank, (layer, expert, decode, prompt, weighted) in enumerate(ranked[:TOP_PAIRS])
        ],
        "profile_round_trip": {"layers": layers, "experts_per_layer": experts,
                               "pairs": len(pairs), "matches_ranking": True},
        "metrics": agg,
    }


def run_study(trace_path, shape, expect_sha256=None):
    """Runs the whole study and returns the JSON-able document (no file written)."""
    for field in ("layers", "experts_per_layer"):
        if not isinstance(shape[field], int) or shape[field] <= 0:
            raise StudyError(f"shape {field} must be a positive integer")
    digest = sha256_of(trace_path)
    if expect_sha256 is not None and digest != expect_sha256.strip().lower():
        raise StudyError(f"{os.path.basename(trace_path)}: SHA-256 {digest} does not "
                         f"match the expected {expect_sha256}")
    _, tables, arenas, groups = replay.parse(trace_path)
    total_lookups = sum(len(g[3]) for g in groups)
    if total_lookups == 0:
        raise StudyError(f"{os.path.basename(trace_path)}: the trace has no lookups")
    eps = replay.episodes(groups)
    nexts, nexts_decode = replay.lookup_nexts(groups)
    # the comparators, computed once on the same trace
    lru_per_group, _, agree = run_policy(groups, arenas, "lru", nexts)
    check_harness(agree, total_lookups)
    lru_agg = aggregate(eps, lru_per_group)
    belady_per_group, _, _ = run_policy(groups, arenas, "belady-decode", nexts_decode)
    belady_agg = aggregate(eps, belady_per_group)
    real_per_group = [(gi, decode, len(lookups), sum(1 for l in lookups if l[3]))
                      for gi, (decode, _, _, lookups) in enumerate(groups)]
    real_agg = aggregate(eps, real_per_group)
    # the lookup counts are weight-independent (count_lookups takes no weight);
    # they are computed once and every weight ranks them
    counts = builder.count_lookups([trace_path], shape)
    weight_results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for index, weight in enumerate(GRID):
            weight_results.append(run_weight(index, weight, counts, shape, tables,
                                             groups, arenas, eps, nexts, tmpdir))
    selected = select_weight(weight_results)
    return {
        "schema": STUDY_SCHEMA,
        "tool": {"name": STUDY_NAME, "version": STUDY_VERSION},
        "trace": {"name": os.path.basename(trace_path), "sha256": digest,
                  "groups": len(groups), "lookups": total_lookups, "episodes": len(eps)},
        "shape": {"layers": shape["layers"], "experts_per_layer": shape["experts_per_layer"]},
        "arenas": [{"first_group": first,
                    "slots": {str(c): n for c, n in sorted(slots.items())}}
                   for slots, first in arenas],
        "decode_weight": str(DECODE_WEIGHT),
        "grid": [str(w) for w in GRID],
        "evaluation_status": EVALUATION_STATUS,
        "selection_rule": SELECTION_RULE,
        "selected_weight": str(selected["weight"]),
        "gates": {
            "harness": {"rule": HARNESS_RULE, "passed": True,
                        "agree": [agree[0], agree[1]], "total_lookups": total_lookups},
        },
        "oracle_comparison": oracle_comparison(belady_agg["overall"]["decode"]["hits"],
                                                weight_results),
        "comparators": {"real": real_agg, "lru": lru_agg, "belady-decode": belady_agg},
        "results": [
            {"prompt_weight": str(entry["weight"]),
             "observed_pairs": entry["observed_pairs"],
             "top_pairs": entry["top_pairs"],
             "profile_round_trip": entry["profile_round_trip"],
             "metrics": entry["metrics"]}
            for entry in weight_results
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate the D1 prompt-weight grid in-sample (provisional selection).")
    parser.add_argument("trace", help="a MAGNETAR_CUDA_EXPERT_TRACE trace")
    parser.add_argument("--layers", type=int, required=True, help="the checkpoint's layers")
    parser.add_argument("--experts-per-layer", type=int, required=True,
                        help="the checkpoint's experts per layer")
    parser.add_argument("--output", required=True, help="the study JSON to write")
    parser.add_argument("--expect-sha256", default=None,
                        help="refuse unless the trace's SHA-256 equals this hex digest")
    args = parser.parse_args(argv)
    shape = {"layers": args.layers, "experts_per_layer": args.experts_per_layer}
    try:
        try:
            if os.path.samefile(args.output, args.trace):
                raise StudyError(f"--output {args.output!r} aliases the trace; refusing "
                                 f"to overwrite it")
        except FileNotFoundError:
            pass
        doc = run_study(args.trace, shape, args.expect_sha256)
        payload = (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
        with open(args.output, "wb") as f:
            f.write(payload)
    except StudyError as error:
        print(f"expert_weight_study: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"expert_weight_study: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.output}: provisional in-sample selected prompt weight {doc['selected_weight']} "
          f"of grid {doc['grid']} on {doc['trace']['lookups']} lookups "
          f"(sha256 {doc['trace']['sha256']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
