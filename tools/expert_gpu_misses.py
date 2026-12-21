#!/usr/bin/env python3
"""Counts, for each GPU, the experts a decode step misses, from a trace of two arenas.

usage: expert_gpu_misses.py TRACE --boundary N [--layers 48]

TRACE is a MAGNETAR_CUDA_EXPERT_TRACE file written by the two-GPU step (the workflow's `expert_trace` input):
both GPUs' arenas write one file, and a lookup carries no arena, but a table's name carries its layer (`...layers.N.moe...` or `blk.N....`), and the
layers split across the GPUs at a boundary: layers below N are the first GPU's, the others the second's. N is the
split the run used (23 for the default of two equal GPUs, 30 for the shares 5,3); the run's report names it.

For each GPU the tool prints the slots of its arena (the `S` lines of the file in blocks, one arena each), the
hit rate of the matrices its decode steps asked for, and the experts a decode step misses (an expert is missed
when any of its three matrices is), by episode: a prompt, then the decode steps that follow it.
"""
import argparse
import importlib.util
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("replay", os.path.join(here, "expert_policy_replay.py"))
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

LAYER = re.compile(r"(?:blk|layers)\.(\d+)\.")


def arena_blocks(path):
    """The slots of each arena in file order: an `S` line for a class already in the block starts the next arena."""
    blocks, cur = [], {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p or p[0] not in ("S", "G"):
                continue
            if p[0] == "G":
                if cur:
                    blocks.append(cur)
                    cur = {}
                continue
            c = int(p[1])
            if c in cur:
                blocks.append(cur)
                cur = {}
            cur[c] = int(p[2])
    if cur:
        blocks.append(cur)
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--boundary", type=int, required=True, help="layers below this are the first GPU's")
    ap.add_argument("--layers", type=int, default=48)
    args = ap.parse_args()
    classes, tables, _arenas, groups = replay.parse(args.trace)
    layer_of = {}
    for index, name in tables.items():
        m = LAYER.search(name)
        if m:
            layer_of[index] = int(m.group(1))
    blocks = arena_blocks(args.trace)
    print(f"{len(groups)} groups; {len(blocks)} arena(s) in the file")
    for i, block in enumerate(blocks):
        print(f"  arena {i}: slots by class {dict(sorted(block.items()))}, {sum(block.values())} in all")

    episodes, cur = [], None
    skipped = 0
    for decode, _ahead, _now, lookups in groups:
        if not lookups:
            continue
        layer = layer_of.get(lookups[0][0])
        if layer is None:
            skipped += 1
            continue
        gpu = 0 if layer < args.boundary else 1
        if not decode:
            if cur is None or cur["steps"]:
                cur = {"prompt": [0, 0], "steps": [], "decode": {0: [0, 0, 0], 1: [0, 0, 0]}}
                episodes.append(cur)
            for _t, _e, _c, hit in lookups:
                cur["prompt"][0] += 1
                cur["prompt"][1] += hit
        else:
            if cur is None:
                cur = {"prompt": [0, 0], "steps": [], "decode": {0: [0, 0, 0], 1: [0, 0, 0]}}
                episodes.append(cur)
            experts = {}
            for _t, expert, _c, hit in lookups:
                experts.setdefault(expert, []).append(hit)
            d = cur["decode"][gpu]
            d[0] += len(lookups)
            d[1] += sum(h for hs in experts.values() for h in hs)
            d[2] += sum(1 for hs in experts.values() if not all(hs))
            cur["steps"].append(layer)
    if skipped:
        print(f"{skipped} groups had no table with a layer in its name and were left out")

    print(f"\nlayers 0..{args.boundary - 1} on GPU 0, {args.boundary}..{args.layers - 1} on GPU 1")
    print("episode  decode steps   GPU 0: hit %  missed experts a step     GPU 1: hit %  missed experts a step     both")
    totals = {0: [0, 0, 0], 1: [0, 0, 0]}
    nsteps = 0
    for i, ep in enumerate(episodes):
        steps = len(ep["steps"]) / args.layers
        if not steps:
            continue
        row = []
        both = 0.0
        for gpu in (0, 1):
            looks, hits, missed = ep["decode"][gpu]
            for k in range(3):
                totals[gpu][k] += ep["decode"][gpu][k]
            row.append((100.0 * hits / looks if looks else 0.0, missed / steps))
            both += missed / steps
        nsteps += steps
        print(f"{i:5d}    {steps:8.0f}        {row[0][0]:6.1f}        {row[0][1]:8.1f}"
              f"                {row[1][0]:6.1f}        {row[1][1]:8.1f}             {both:6.1f}")
    if nsteps:
        parts = []
        both = 0.0
        for gpu in (0, 1):
            looks, hits, missed = totals[gpu]
            parts.append((100.0 * hits / looks if looks else 0.0, missed / nsteps))
            both += missed / nsteps
        print(f"  all    {nsteps:8.0f}        {parts[0][0]:6.1f}        {parts[0][1]:8.1f}"
              f"                {parts[1][0]:6.1f}        {parts[1][1]:8.1f}             {both:6.1f}")
    else:
        print("no decode step in the trace")


if __name__ == "__main__":
    main()
