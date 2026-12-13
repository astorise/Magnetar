#!/usr/bin/env python3
"""How many of a GPU's missed expert matrices a range of registered host memory of N GiB would serve.

usage: expert_tier_coverage.py TRACE:BOUNDARY [--profile STRP] [--gpu 0|1] [--questions 3] [--layers 48]

TRACE is a MAGNETAR_CUDA_EXPERT_TRACE file of the two-GPU step (the workflow's `expert_trace` input) and BOUNDARY the
number of layers its run put on GPU 0 (23 for the default split, 30 for the shares 5,3). The misses are the ones the
run observed on that GPU's own layers, in the decode steps of the second and later rounds of the questions; a pair is
a (layer, expert), three matrices of about 0.47 MB each.

For a range of N GiB that the Provider would register (a read-only mapping of the files, read by the Device without a
copy by the CPU), the tool prints the share of the missed matrices that fall in it when the range holds
  * the pairs that missed the most in this very trace (an oracle: the questions repeat, so it favours the range);
  * the first pairs of Strata's ranking (--profile, an STRP v1 file, restricted to the GPU's layers);
  * the pairs of that ranking after the first 5,500, the ones an arena of this size does not already hold.
It also prints where the misses sit in the ranking, in buckets of 2,000 pairs.

It says nothing of the time of a step. A piece of 480 KiB moved from the registered mapping takes about half the time
of the same piece copied by the CPU into pinned staging and then to the Device (host_mapping_probe, run
49091334466); the share printed here is how many misses could take that road.
"""
import argparse
import collections
import importlib.util
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = load("expert_split_study", "expert_split_study.py")
replay = study.replay
PER_EXPERT_MIB = 3 * 480 / 1024  # three matrices of about 0.47 MB


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace", help="TRACE:BOUNDARY")
    ap.add_argument("--profile", help="an STRP v1 file (Strata's expert-profile.bin)")
    ap.add_argument("--gpu", type=int, default=0, choices=(0, 1))
    ap.add_argument("--questions", type=int, default=3, help="the first rounds of the questions, left out as cold")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--skip", type=int, default=5500, help="pairs an arena already holds, for the third column")
    args = ap.parse_args()

    tr = study.Trace(args.trace, args.layers)
    lo, hi = (0, tr.boundary) if args.gpu == 0 else (tr.boundary, tr.layers)
    long = [k for k, e in enumerate(tr.episodes) if e["decode"] >= study.LONG_STEPS * tr.layers]
    warm = set(long[args.questions:])
    rank = {}
    if args.profile:
        _layers, _experts, pairs = replay.read_profile(args.profile)
        for i, pair in enumerate(p for p in pairs if lo <= p[0] < hi):
            rank[pair] = i

    misses = collections.Counter()
    for gi, g in enumerate(tr.groups):
        if not g[0] or tr.episode_of[gi] not in warm or not g[3]:
            continue
        if not lo <= tr.layer_of[g[3][0][0]] < hi:
            continue
        for table, expert, _cls, hit in g[3]:
            if not hit:
                misses[(tr.layer_of[table], expert)] += 1
    total = sum(misses.values())
    if not total:
        sys.exit("no decode miss on that GPU in the rounds counted")
    steps = sum(tr.episodes[k]["decode"] for k in warm) / tr.layers
    print(f"GPU {args.gpu} (layers {lo}..{hi - 1}), warm decode: {steps:.0f} steps, {total / steps:.1f} matrices missed a step, "
          f"{len(misses)} distinct pairs missed of {(hi - lo) * tr.experts}")
    print(f"\nshare of the missed matrices a registered range of N GiB holds ({int(1024 / PER_EXPERT_MIB)} pairs a GiB):")
    head = f"{'GiB':>5} {'pairs':>6} | {'oracle':>8}"
    if rank:
        head += f" | {'ranking, top':>13} | {'ranking, after ' + str(args.skip):>22}"
    print(head)
    ordered = [k for k, _ in misses.most_common()]
    for gib in (1, 2, 4, 6, 8, 10, 12):
        n = int(gib * 1024 / PER_EXPERT_MIB)
        line = f"{gib:5d} {n:6d} | {100 * sum(misses[k] for k in ordered[:n]) / total:7.1f}%"
        if rank:
            top = sum(c for k, c in misses.items() if rank.get(k, 1 << 30) < n) / total
            after = sum(c for k, c in misses.items() if args.skip <= rank.get(k, 1 << 30) < args.skip + n) / total
            line += f" | {100 * top:12.1f}% | {100 * after:21.1f}%"
        print(line)
    if rank:
        buckets = collections.Counter(min(rank.get(k, 1 << 30) // 2000, 8) for k in misses for _ in range(misses[k]))
        print("\nmisses by rank bucket of 2,000 pairs (the last is beyond):", " ".join(f"{100 * buckets[b] / total:.0f}%" for b in range(9)))


if __name__ == "__main__":
    main()
