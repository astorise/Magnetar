#!/usr/bin/env python3
"""Offline study of the layer split on two GPUs: which boundary leaves the decode step the least to wait for.

usage: expert_split_study.py TRACE_A:BOUNDARY_A TRACE_B:BOUNDARY_B [--reports REPORT_A REPORT_B]
                             [--cost F,A0,A1] [--from 16 --to 40 --step 2] [--questions 3] [--layers 48]

Each TRACE is a MAGNETAR_CUDA_EXPERT_TRACE file of the two-GPU step (the workflow's `expert_trace` input) and each
BOUNDARY the number of layers its run put on GPU 0 (23 for the default split of two equal GPUs, 30 for the shares
5,3). Two traces with two different boundaries are needed: they give, for each GPU, the slots of its arena at two
layer counts, and the study draws the line through them to size the arena of any other boundary.

What it does, for each boundary of the sweep:
  1. sizes each GPU's arena: the slots of the line above, shared between the classes of matrices in proportion to
     the matrices the GPU hosts (the rule holds to one slot on the four arenas of run 49020636710);
  2. replays the arena's LRU on each GPU's own layers (`expert_policy_replay.py`; with the real arenas the replay
     agrees with the trace on every lookup) over the decode steps of the second and later rounds of the questions;
  3. turns the experts a GPU misses a step into milliseconds with a cost for each GPU: a step takes
     F + A0 * m0 + A1 * m1 ms for m0 and m1 matrices missed on GPU 0 and GPU 1. F, A0, A1 are given with --cost or
     fitted by least squares from the per-question decode medians and per-GPU misses of two run reports
     (--reports), the warm rounds only. The defaults are the fit of run 49020636710 (12 steps, rms 0.62 ms).

The routing is the trace's own, so the experts asked for do not depend on the split; a trace of the other split gives
the second column of each sweep. --policy belady-decode replays the optimum an offline policy could reach on the
decode lookups alone (a prompt's misses may be admitted when a decode lookup needs them), the bound any cache policy
working from this routing has to respect at that capacity; --scale0 and --scale1 multiply each GPU's slots, to ask
what more memory on a GPU would buy (the questions repeat, so extra capacity is favoured). The output ranks boundaries; it is not a timing. The cost fit has three parameters
on six distinct configurations, and the slot line comes from two points, so a boundary far from the two used is an
extrapolation. Only the questions' arenas are replayed: the trace's groups from the arena of the long prompts on are
left out.
"""
import argparse
import collections
import importlib.util
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = load("expert_policy_replay", "expert_policy_replay.py")
gpu_misses = load("expert_gpu_misses", "expert_gpu_misses.py")
LAYER = gpu_misses.LAYER
DEFAULT_COST = (40.2, 0.086, 0.190)
LONG_STEPS = 50  # an episode with this many decode steps or more is one of the questions' (a checkpoint has 7)


class Trace:
    def __init__(self, spec, layers):
        path, _, boundary = spec.rpartition(":")
        if not path or not boundary.isdigit():
            sys.exit(f"{spec}: expected TRACE:BOUNDARY")
        self.path, self.boundary, self.layers = path, int(boundary), layers
        classes, tables, arenas, groups = replay.parse(path)
        # the questions' arenas come first; the one the long prompts rebuild starts the third entry
        cut = arenas[2][1] if len(arenas) > 2 else len(groups)
        self.groups = groups[:cut]
        self.layer_of = {i: int(LAYER.search(name).group(1)) for i, name in tables.items() if LAYER.search(name)}
        class_of = {}
        self.experts = 0
        for _decode, _ahead, _now, lookups in self.groups:
            for table, expert, cls, _hit in lookups:
                class_of.setdefault(table, cls)
                self.experts = max(self.experts, expert + 1)
        missing = [t for t in class_of if t not in self.layer_of]
        if missing:
            sys.exit(f"{path}: {len(missing)} tables carry no layer in their name")
        self.per_layer = collections.defaultdict(collections.Counter)
        for table, cls in class_of.items():
            self.per_layer[self.layer_of[table]][cls] += 1
        blocks = gpu_misses.arena_blocks(path)
        if len(blocks) < 2:
            sys.exit(f"{path}: fewer than two arenas in the file; is it a two-GPU trace?")
        self.observed = [dict(blocks[0]), dict(blocks[1])]
        self.episodes = replay.episodes(self.groups)
        self.episode_of = {}
        for k, e in enumerate(self.episodes):
            for i in range(e["first"], e["last"] + 1):
                self.episode_of[i] = k

    def split(self):
        return (self.boundary, self.layers - self.boundary)


def slot_lines(a, b):
    """For each GPU, slots(layers) as the line through the two traces' observed arenas."""
    out = []
    for gpu in (0, 1):
        la, lb = a.split()[gpu], b.split()[gpu]
        sa, sb = sum(a.observed[gpu].values()), sum(b.observed[gpu].values())
        if la == lb:
            sys.exit("the two traces put the same number of layers on a GPU: use two different boundaries")
        out.append((la, sa, (sb - sa) / (lb - la)))
    return out


def arena_for(trace, gpu, lo, hi, lines):
    la, sa, slope = lines[gpu]
    total = round(sa + slope * ((hi - lo) - la))
    demand = collections.Counter()
    for layer in range(lo, hi):
        for cls, n in trace.per_layer[layer].items():
            demand[cls] += n * trace.experts
    whole = sum(demand.values())
    return {cls: int(total * n / whole) for cls, n in demand.items()}


def next_uses(groups):
    """For each lookup in order, the position of the next decode lookup of the same matrix: what an oracle of the
    decode steps alone needs (a prompt's lookups are not priced, so they are not an objective)."""
    flat = [(cls, (table, expert), g[0]) for g in groups for (table, expert, cls, _hit) in g[3]]
    last, out = {}, [0] * len(flat)
    for i in range(len(flat) - 1, -1, -1):
        key = flat[i][:2]
        out[i] = last.get(key, 1 << 60)
        if flat[i][2]:
            last[key] = i
    return out


def run(trace, boundary, lines, questions, observed=False, policy="lru", scales=(1.0, 1.0)):
    """Per GPU: slots, decode misses a step (matrices), decode hit rate (%), prompt hit rate (%), agreement with the trace."""
    steps_of = lambda e: e["decode"] / trace.layers  # a decode step is one group for each layer
    long = [k for k, e in enumerate(trace.episodes) if e["decode"] >= LONG_STEPS * trace.layers]
    warm = set(long[questions:])
    steps = sum(steps_of(trace.episodes[k]) for k in warm)
    out = []
    for gpu, (lo, hi) in enumerate(((0, boundary), (boundary, trace.layers))):
        idx = [i for i, g in enumerate(trace.groups) if g[3] and lo <= trace.layer_of[g[3][0][0]] < hi]
        slots = trace.observed[gpu] if observed else arena_for(trace, gpu, lo, hi, lines)
        slots = {c: max(1, round(n * scales[gpu])) for c, n in slots.items()}
        sub = [trace.groups[i] for i in idx]
        per_group, _prompt, agree = replay.replay(sub, [(slots, 0)], policy, 1.5, 0.7, 1, {}, next_uses(sub) if policy == "belady-decode" else None)
        d_miss = d_all = p_miss = p_all = 0
        for gi, decode, n, hits in per_group:
            if trace.episode_of[idx[gi]] not in warm:
                continue
            if decode:
                d_miss, d_all = d_miss + n - hits, d_all + n
            else:
                p_miss, p_all = p_miss + n - hits, p_all + n
        out.append(dict(slots=sum(slots.values()), misses=d_miss / steps, hit=100 * (1 - d_miss / d_all) if d_all else 0.0,
                        prompt=100 * (1 - p_miss / p_all) if p_all else 0.0, agree=100 * agree[1] / max(1, agree[0])))
    return out


def solve(a, b):
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(m[k][i]))
        m[i], m[p] = m[p], m[i]
        for k in range(i + 1, n):
            f = m[k][i] / m[i][i]
            for j in range(i, n + 1):
                m[k][j] -= f * m[i][j]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def report_points(path):
    """(decode ms, matrices missed a step on GPU 0, on GPU 1) of the warm rounds (run 2 and later) of a protocol report."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", open(path).read())
    decode = {(int(m.group(1)), int(m.group(2))): float(m.group(3)) * 1000 for m in re.finditer(
        r"^\| question (\d+), run (\d+) \| \d+ \| [^|]*\| ([\d.]+) s \|", text, re.M)}
    misses = {(int(m.group(1)), int(m.group(2)), int(m.group(3))): float(m.group(4)) for m in re.finditer(
        r"question (\d+), run (\d+), GPU (\d), a decode step: ([\d.]+) misses of", text)}
    return [(ms, misses[(q, r, 0)], misses[(q, r, 1)]) for (q, r), ms in sorted(decode.items())
            if r >= 2 and (q, r, 0) in misses and (q, r, 1) in misses]


def fit_cost(paths):
    pts = [p for path in paths for p in report_points(path)]
    if len(pts) < 4:
        sys.exit(f"only {len(pts)} warm points in the reports: not enough to fit three parameters")
    rows = [[1.0, m0, m1] for _, m0, m1 in pts]
    a = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    b = [sum(r[i] * y for r, (y, _, _) in zip(rows, pts)) for i in range(3)]
    f, a0, a1 = solve(a, b)
    rms = (sum((y - (f + a0 * m0 + a1 * m1)) ** 2 for y, m0, m1 in pts) / len(pts)) ** 0.5
    print(f"cost fitted on {len(pts)} warm steps: {f:.1f} + {a0:.3f} * m0 + {a1:.3f} * m1 ms (rms {rms:.2f} ms)")
    return f, a0, a1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace_a")
    ap.add_argument("trace_b")
    ap.add_argument("--reports", nargs=2, help="the two runs' report.md, to fit the cost of a miss on each GPU")
    ap.add_argument("--cost", help="F,A0,A1 in ms and ms a matrix (default %s)" % ",".join(map(str, DEFAULT_COST)))
    ap.add_argument("--from", dest="lo", type=int, default=16)
    ap.add_argument("--to", dest="hi", type=int, default=40)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--questions", type=int, default=3, help="distinct questions: the first round of them is cold and left out")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--policy", choices=("lru", "belady-decode"), default="lru",
                    help="the arena's policy to replay (belady-decode: the offline optimum of the decode lookups alone)")
    ap.add_argument("--scale0", type=float, default=1.0, help="multiplies GPU 0's slots")
    ap.add_argument("--scale1", type=float, default=1.0, help="multiplies GPU 1's slots")
    args = ap.parse_args()
    a, b = Trace(args.trace_a, args.layers), Trace(args.trace_b, args.layers)
    lines = slot_lines(a, b)
    if args.reports:
        cost = fit_cost(args.reports)
    elif args.cost:
        cost = tuple(float(x) for x in args.cost.split(","))
        if len(cost) != 3:
            sys.exit("--cost wants F,A0,A1")
    else:
        cost = DEFAULT_COST
    f, a0, a1 = cost
    print(f"cost of a step: {f:.1f} + {a0:.3f} * m0 + {a1:.3f} * m1 ms for m0 and m1 matrices missed on GPU 0 and GPU 1")
    for t in (a, b):
        real = run(t, t.boundary, lines, args.questions, observed=True)
        print(f"{os.path.basename(os.path.dirname(t.path)) or t.path}: with its real arenas the replay agrees with the trace on "
              f"{real[0]['agree']:.1f} % and {real[1]['agree']:.1f} % of the lookups (GPU 0, GPU 1)")
    boundaries = sorted(set(range(args.lo, args.hi + 1, args.step)) | {a.boundary, b.boundary})
    for t in (a, b):
        print(f"\nrouting of {t.path} (its own split puts {t.boundary} layers on GPU 0), the second and later rounds of the questions")
        print(" B  | slots GPU 0 + GPU 1 | decode hit % GPU 0 / GPU 1 | missed matrices / 3 a step, GPU 0 + GPU 1 | step | prompt hit % GPU 0 / GPU 1")
        best = None
        rows = []
        for boundary in boundaries:
            g0, g1 = run(t, boundary, lines, args.questions, policy=args.policy, scales=(args.scale0, args.scale1))
            step = f + a0 * g0["misses"] + a1 * g1["misses"]
            rows.append((boundary, g0, g1, step))
            best = step if best is None else min(best, step)
        for boundary, g0, g1, step in rows:
            mark = "  <- this run's split" if boundary == t.boundary else ""
            mark += "  <- lowest" if step == best else ""
            print(f"{boundary:3d} | {g0['slots']:6d} + {g1['slots']:6d} | {g0['hit']:5.1f} / {g1['hit']:5.1f} | "
                  f"{g0['misses'] / 3:5.1f} + {g1['misses'] / 3:5.1f} = {(g0['misses'] + g1['misses']) / 3:5.1f} | "
                  f"{step:5.1f} ms | {g0['prompt']:5.1f} / {g1['prompt']:5.1f}{mark}")


if __name__ == "__main__":
    main()
