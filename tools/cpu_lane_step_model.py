#!/usr/bin/env python3
"""Models a decode step with a CPU lane over the recorded per-layer misses of the CUDA Provider's expert arena.

usage: cpu_lane_step_model.py TRACE [--layer-ms 0.8125] [--exposed-ms 0.14] [--join-ms 0.05]

TRACE is a MAGNETAR_CUDA_EXPERT_TRACE file (the same one tools/expert_policy_replay.py reads). Its decode groups
are one layer's lookups of one token step, with whether the arena had each matrix: from them the tool takes how
many experts a layer misses (an expert is missed when any of its three matrices is).

The model of a layer, when a CPU lane serves the experts the arena misses while the Device computes the ones it holds:

    layer = (layer_ms - window) + max(window, ceil(served / threads) * expert_ms + join_ms)
            + exposed_ms * (misses beyond the lane's cap)

  layer_ms     what a layer takes when every expert hits (the warm pass's step over the layers)
  window       the Device's time between the router's answer and the layer's end: the time the lane's work
               can hide in. NOT MEASURED; the tool tries two values
  expert_ms    what the CPU takes to compute one routed expert (gate, up and down matrices)
  threads      the lane's threads (the runner has a quota of 3 CPUs, and the host's own thread needs one)
  join_ms      what handing the activations to the CPU and getting the result back costs. NOT MEASURED
  exposed_ms   what the path that exists today (read, copy, unpack, launch) costs the step for each missed expert;
               it is calibrated so that the step without a lane comes out at the measured one

It does not model the lane's contention with the host's own threads, the transfers, or two GPUs. It is a way to
see which of its parameters decide the result, not a prediction.
"""
import argparse
import importlib.util
import math
import os
import random
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("replay", os.path.join(here, "expert_policy_replay.py"))
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

LAYERS = 48


def missed_experts_per_layer(path):
    """For each decode group of the trace, how many of its experts the arena was missing a matrix of."""
    _, _, _, groups = replay.parse(path)
    out = []
    for decode, _ahead, _now, lookups in groups:
        if not decode:
            continue
        hits = {}
        for _table, expert, _class, hit in lookups:
            hits.setdefault(expert, []).append(hit)
        out.append(sum(1 for h in hits.values() if not all(h)))
    if not out:
        sys.exit(f"{path}: the trace has no decode groups, so there is no decode step to model")
    return out


def step_ms(missed, layer_ms, exposed_ms, join_ms, expert_ms, threads, window, cap):
    """The mean step: the sum over 48 layers, averaged over the recorded steps."""
    total = 0.0
    for m in missed:
        lane = min(m, cap)
        lane_ms = math.ceil(lane / threads) * expert_ms + join_ms if lane else 0.0
        total += (layer_ms - window) + max(window, lane_ms) + exposed_ms * max(0, m - cap)
    return total * LAYERS / len(missed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--layer-ms", type=float, default=39.0 / LAYERS)
    ap.add_argument("--exposed-ms", type=float, default=None, help="default: calibrated to --measured-ms")
    ap.add_argument("--measured-ms", type=float, default=55.7)
    ap.add_argument("--join-ms", type=float, default=0.05)
    args = ap.parse_args()
    missed = missed_experts_per_layer(args.trace)
    n = len(missed)
    per_step = sum(missed) * LAYERS / n
    exposed = args.exposed_ms
    if exposed is None:
        # With no decode miss in the trace there is nothing to calibrate the path that exists on: the step is
        # then the layer cost alone, and the cost of a missed expert is left at zero.
        exposed = (args.measured_ms - args.layer_ms * LAYERS) / per_step if per_step else 0.0
    ordered = sorted(missed)
    print(f"{n} decode layer-groups; experts missed per layer: mean {sum(missed) / n:.2f}, p50 {ordered[n // 2]}, "
          f"p90 {ordered[int(.9 * n)]}, p99 {ordered[int(.99 * n)]}, max {ordered[-1]}; {per_step:.1f} a step")
    print(f"layer {args.layer_ms:.4f} ms with every expert held; the path that exists costs {exposed:.3f} ms "
          f"per missed expert (the step without a lane: "
          f"{step_ms(missed, args.layer_ms, exposed, 0, 1, 1, .5, 0):.1f} ms)")
    kernels = ((0.40, "Strata's kernel"), (0.62, "ours, mask 18"), (1.14, "Strata's pool, its benchmark"))
    for window in (0.4, 0.8):
        print(f"\nwindow {window} ms, join {args.join_ms} ms: a step in ms, by lane cap (experts a layer sends to the lane)")
        print("  expert ms                              threads    cap 3   cap 5     all")
        for expert_ms, label in kernels:
            for threads in (1, 2):
                row = "  ".join(f"{step_ms(missed, args.layer_ms, exposed, args.join_ms, expert_ms, threads, window, c):6.1f}"
                                for c in (3, 5, 99))
                print(f"  {expert_ms:4.2f} ({label:28s}) {threads}        {row}")
    if not per_step:
        print("\nthe trace has no decode miss: nothing to thin, the step is the layer cost alone")
        return
    random.seed(7)
    print("\nthe recorded layers thinned (each missed expert kept with probability p: a larger arena or a better policy)")
    print("each lane column is to be read against the 'no lane' column of the same row, which has the same misses")
    print("  misses a step   no lane   ours 2 thr w0.4   ours 2 thr w0.8   ours 1 thr w0.8   Strata's 2 thr w0.8")
    for target in (119, 100, 80, 67, 50, 35, 20):
        p = min(1.0, target / per_step)
        thin = [sum(1 for _ in range(m) if random.random() < p) for m in missed]
        got = sum(thin) * LAYERS / n
        cells = [step_ms(thin, args.layer_ms, exposed, 0, 1, 1, .5, 0)]
        for expert_ms, threads, window in ((0.62, 2, 0.4), (0.62, 2, 0.8), (0.62, 1, 0.8), (0.40, 2, 0.8)):
            cells.append(step_ms(thin, args.layer_ms, exposed, args.join_ms, expert_ms, threads, window, 99))
        print(f"  {got:6.1f}         " + "       ".join(f"{c:6.1f}" for c in cells))


if __name__ == "__main__":
    main()
