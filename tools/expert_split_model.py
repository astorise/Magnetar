"""Offline model of the two-GPU layer split: replays the real arena's LRU on each GPU's own layers.

usage: expert_split_model.py TRACE [MB_PER_S_GPU0 MB_PER_S_GPU1 [L,L,...]]

TRACE is the expert trace (MAGNETAR_CUDA_EXPERT_TRACE) of a one-GPU run of the three-question protocol.
GPU 0 holds layers [0, L), GPU 1 layers [L, 48), each with its own arena of 12,700 matrices (what each GPU
of the two-GPU run held). Copy times are the misses of a prompt (or of a decode step) times 0.48 MB over
each GPU's host-to-device throughput, summed because one token goes through the GPUs one after the other.
The throughputs are assumptions (default 12,000 and 3,500 MB/s): the model ranks splits, it does not time them.
"""
import importlib.util, pathlib, re, sys
from collections import defaultdict

spec = importlib.util.spec_from_file_location("replay_tool", str(pathlib.Path(__file__).with_name("expert_policy_replay.py")))
tool = importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)

classes, tables, arenas, groups = tool.parse(sys.argv[1])
layer_of = {}
for t, name in tables.items():
    m = re.search(r"\.layers\.(\d+)\.", name)
    layer_of[t] = int(m.group(1)) if m else None
n_layers = 1 + max(v for v in layer_of.values() if v is not None)
MB_PER_MATRIX = 0.48           # measured: 2106 MB / 4468 misses, 2776 / 5661 on the real run
SCALE = 12700 / 13437          # one GPU's arena of the 2-GPU run (12,976 and 12,465 matrices) over the 1-GPU one
B0, B1 = float(sys.argv[2]) if len(sys.argv) > 2 else 12000.0, float(sys.argv[3]) if len(sys.argv) > 3 else 3200.0  # MB/s

def split(lo, hi):
    out = []
    for decode, ahead, now, lookups in groups:
        out.append((decode, ahead, now, [x for x in lookups if lo <= (layer_of.get(x[0]) or 0) < hi]))
    return out

def scaled_arenas():
    return [({c: max(1, int(n * SCALE)) for c, n in slots.items()}, first) for slots, first in arenas]

eps = tool.episodes(groups)
def run(lo, hi):
    g = split(lo, hi)
    per_group, prompt, _ = tool.replay(g, scaled_arenas(), "lru", 1.5, 0.7, 1, defaultdict(int), [0] * sum(len(x[3]) for x in g))
    by_ep = []
    for ep in eps:
        pm = dm = pl = dl = steps = 0
        for gi, decode, n, hits in per_group[ep["first"]: ep["last"] + 1]:
            if decode:
                dm += n - hits; dl += n; steps += 1
            else:
                pm += n - hits; pl += n
        by_ep.append((pm, pl, dm, dl, steps))
    return by_ep

print(f"{len(groups)} groups, {len(eps)} episodes, {n_layers} layers; per-GPU link {B0:.0f} / {B1:.0f} MB/s")
print("episode 2 and later of each question (the arena has met the model); misses in the prompt / per token's decode step (48 layer groups); copy time modelled as misses*0.48 MB / link")
print(f"{'L':>3} | {'prompt miss G0':>14} {'G1':>7} | {'copy s G0':>9} {'G1':>6} {'total':>6} | {'decode miss/step G0':>19} {'G1':>6} | {'copy ms/step G0':>15} {'G1':>5} {'total':>6}")
for L in range(14, 37, 2) if len(sys.argv) < 5 else [int(x) for x in sys.argv[4].split(",")]:
    a, b = run(0, L), run(L, n_layers)
    # last episodes of the protocol are the third run of each question: average the last three episodes
    sel = range(max(0, len(eps) - 3), len(eps))
    pm0 = sum(a[i][0] for i in sel) / len(sel); pm1 = sum(b[i][0] for i in sel) / len(sel)
    dm0 = sum(a[i][2] * n_layers / max(1, a[i][4]) for i in sel) / len(sel); dm1 = sum(b[i][2] * n_layers / max(1, b[i][4]) for i in sel) / len(sel)
    c0, c1 = pm0 * MB_PER_MATRIX / B0, pm1 * MB_PER_MATRIX / B1
    d0, d1 = dm0 * MB_PER_MATRIX / B0 * 1000, dm1 * MB_PER_MATRIX / B1 * 1000
    print(f"{L:>3} | {pm0:>14.0f} {pm1:>7.0f} | {c0:>9.2f} {c1:>6.2f} {c0+c1:>6.2f} | {dm0:>19.1f} {dm1:>6.1f} | {d0:>15.1f} {d1:>5.1f} {d0+d1:>6.1f}")
