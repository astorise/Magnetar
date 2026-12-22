#!/usr/bin/env python3
"""Replays the CUDA Provider's expert-arena trace (MAGNETAR_CUDA_EXPERT_TRACE) under several cache policies.

usage: expert_policy_replay.py TRACE [--margin 1.5] [--decay 0.7] [--seed 1] [--profile STRP [--profile-pairs N]]
                                      [--slot-scale F]

The trace is what the real arena was asked for, group by group, with whether it had each matrix. The
real arena's own policy (LRU per class, admit every miss, a group's own matrices protected) is replayed
first and must find the same hits as the real one did; the other policies are then compared on the same
sequence. A policy that does not admit a miss still computes it (from a scratch slot the real arena would
have to reserve): the replay counts it as a miss, as the real arena would pay for it.

Policies:
  lru          the arena as it is (checked against the trace's h/m)
  lru-decode   LRU, but a prompt's misses are not admitted (a prompt scans the experts and flushes the arena)
  lru-profile  the arena as it is, but it starts holding the pairs (layer, expert) of a ranked profile (Strata's
               STRP file: the hottest pairs first), each class filled with its pairs' matrices in rank order, as
               Strata starts its expert cache. Needs --profile.
  usage        decode misses are admitted by usage (a decayed count of the lookups) against a sampled victim
               with a margin, as Strata's tier does (a prompt's misses are not admitted)
  usage-seeded the same, the arena starting with the most used matrices of the whole trace (a profile)
  usage-all    admission by use for every lookup, a prompt's included: a prompt's misses are admitted too when
               their use beats the sampled victim's by the margin (a matrix a prompt reads once is not)
  belady       an oracle: it evicts the matrix whose next lookup, a prompt's included, is the furthest
               (decode misses admitted, prompt not). It is the best that sequence allows for the total
               misses, not a strict bound on the decode hit rate alone: an objective of decode lookups
               only could keep a matrix an imminent prompt does not need, and beat it there.
  belady-decode the oracle of the decode lookups alone: its next use is the next decode lookup of the matrix, and a
               prompt's misses may be admitted (the prompt loads the matrix anyway) when a decode lookup
               needs it sooner than the victim's. It bounds the decode hit rate of policies that start from
               an empty arena and work online from this sequence; a policy seeded from a ranking built on
               the same trace (lru-profile) starts with residents it did not earn and can exceed it, so the
               comparison against it is informative, not a validity gate.
"""
import argparse
import heapq
import random
import re
import struct
import sys
from collections import OrderedDict, defaultdict

INF = 1 << 60  # the "no next use" sentinel returned by lookup_nexts


def parse(path):
    classes, slots, tables = {}, {}, {}
    arenas = []  # (slots by class, first group index)
    groups = []  # (decode, ahead, now, [(table, expert, class, hit)])
    cur = None
    pending_slots = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "K":
                classes[int(p[1])] = p[2]
            elif p[0] == "S":
                pending_slots[int(p[1])] = int(p[2])
            elif p[0] == "T":
                tables[int(p[1])] = p[2]
            elif p[0] == "G":
                if pending_slots:
                    arenas.append((dict(pending_slots), len(groups)))
                    pending_slots = {}
                cur = (p[1] == "1", p[2] == "b", int(p[3]), [])
                groups.append(cur)
            else:
                cur[3].append((int(p[0]), int(p[1]), int(p[2]), p[3] == "h"))
    if pending_slots:
        arenas.append((dict(pending_slots), len(groups)))
    return classes, tables, arenas, groups


def episodes(groups):
    """Splits the groups into runs: an episode is a prompt's groups (several tokens) then the decode that follows."""
    out, cur = [], None
    for i, (decode, ahead, now, lookups) in enumerate(groups):
        if not decode and (cur is None or cur["decode"] > 0):
            cur = {"first": i, "decode": 0, "prompt_lookups": 0}
            out.append(cur)
        if cur is None:
            cur = {"first": i, "decode": 0, "prompt_lookups": 0}
            out.append(cur)
        if decode:
            cur["decode"] += 1
        else:
            cur["prompt_lookups"] += len(lookups)
        cur["last"] = i
    return out


def lookup_nexts(groups):
    """The next use of each lookup's matrix, as (nexts, nexts_decode).

    Lookups are flattened in group order: flat position i is the i-th lookup
    line of the trace. nexts[i] is the flat position of the next lookup of the
    same (class, (table, expert)) matrix after i, or INF when there is none.
    nexts_decode[i] is the next use of the matrix as a decode lookup, whatever
    kind of lookup asks now (a prompt lookup does not count as a use), or INF.
    """
    flat = []
    is_decode = []
    for decode, ahead, now, lookups in groups:
        for (t, e, c, hit) in lookups:
            flat.append((c, (t, e)))
            is_decode.append(decode)
    last = {}
    nexts = [0] * len(flat)
    for i in range(len(flat) - 1, -1, -1):
        nexts[i] = last.get(flat[i], INF)
        last[flat[i]] = i
    # the next use of a matrix as a decode lookup, whatever kind of lookup asks now
    last = {}
    nexts_decode = [0] * len(flat)
    for i in range(len(flat) - 1, -1, -1):
        nexts_decode[i] = last.get(flat[i], INF)
        if is_decode[i]:
            last[flat[i]] = i
    return nexts, nexts_decode


def read_profile(path):
    """The ranked (layer, expert) pairs of an STRP v1 file: 'STRP', five uint32 (version, layers, experts, slots,
    pairs), then the pairs, hottest first, as two uint16 each. What follows them (a rank table) is not read."""
    blob = open(path, "rb").read()
    if blob[:4] != b"STRP":
        raise SystemExit(f"{path}: not an STRP profile")
    version, layers, experts, _, n = struct.unpack_from("<5I", blob, 4)
    if version != 1 or len(blob) < 24 + 4 * n:
        raise SystemExit(f"{path}: not an STRP v1 profile")
    return layers, experts, [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def table_layers(tables):
    """table id -> layer, from names such as '...layers.12.moe.experts_gate_proj'."""
    out = {}
    for t, name in tables.items():
        m = re.search(r"layers\.(\d+)\.", name)
        if m:
            out[t] = int(m.group(1))
    return out


def profile_seeds(profile_pairs, tables, groups, limit):
    """Per class, the matrices (table, expert) of the profile's first `limit` pairs, in rank order."""
    layer_of = table_layers(tables)
    class_of = {}
    for _, _, _, lookups in groups:
        for (t, e, c, hit) in lookups:
            class_of.setdefault(t, c)
    by_layer = defaultdict(list)
    for t, layer in layer_of.items():
        if t in class_of:
            by_layer[layer].append(t)
    seeds = defaultdict(list)
    for layer, expert in profile_pairs[:limit]:
        for t in sorted(by_layer.get(layer, [])):
            seeds[class_of[t]].append((t, expert))
    return seeds


class Arena:
    """One class's slots under a policy: an LRU order, and a list for sampling a victim in O(1)."""

    def __init__(self, slots):
        self.slots = slots
        self.lru = OrderedDict()  # key -> last use
        self.keys = []
        self.index = {}

    def full(self):
        return len(self.lru) >= self.slots

    def add(self, key, now):
        self.lru[key] = now
        self.index[key] = len(self.keys)
        self.keys.append(key)

    def remove(self, key):
        del self.lru[key]
        i = self.index.pop(key)
        last = self.keys.pop()
        if i < len(self.keys):
            self.keys[i] = last
            self.index[last] = i

    def touch(self, key, now):
        self.lru[key] = now
        self.lru.move_to_end(key)


def replay(groups, arenas, policy, margin, decay, seed, popularity, nexts, seeds=None):
    rng = random.Random(seed)
    stats = defaultdict(lambda: [0, 0])  # group index -> [lookups, hits] for decode
    prompt_stats = [0, 0]
    usage = defaultdict(float)
    residents = {}
    agree = [0, 0]
    arena_at = {first: slots for slots, first in arenas}
    decode_groups = 0
    heaps = {}
    next_of = {}
    pos = 0
    per_group = []
    for gi, (decode, ahead, now, lookups) in enumerate(groups):
        if gi in arena_at:
            residents = {c: Arena(n) for c, n in arena_at[gi].items()}
            usage.clear()
            heaps = {c: [] for c in residents}
            next_of = {}
            if policy == "lru-profile":
                for c, arena in residents.items():
                    for key in (seeds or {}).get(c, [])[: arena.slots]:
                        arena.add(key, -1)
            if policy == "usage-seeded":
                by_class = defaultdict(list)
                for key, count in popularity.items():
                    by_class[key[2]].append((count, key))
                for c, arena in residents.items():
                    for count, key in sorted(by_class[c], reverse=True)[: arena.slots]:
                        arena.add(key[:2], -1)
                        usage[(key[0], key[1])] = count
        if decode:
            decode_groups += 1
            if policy.startswith("usage") and decode_groups % (48 * 4) == 0:
                for key in usage:
                    usage[key] *= decay
        admit_on_miss = decode or policy in ("lru", "lru-profile", "usage-all", "belady-decode")
        hits = 0
        for (t, e, c, real_hit) in lookups:
            key = (t, e)
            arena = residents[c]
            if policy.startswith("usage") and (decode or policy == "usage-all"):
                usage[key] += 1
            hit = key in arena.lru
            if policy in ("belady", "belady-decode"):
                nxt = nexts[pos]
                if hit:
                    next_of[(c, key)] = nxt
                    heapq.heappush(heaps[c], (-nxt, key))
            pos += 1
            if policy == "lru":
                agree[0] += 1
                agree[1] += hit == real_hit
            if hit:
                arena.touch(key, now)
                hits += 1
                continue
            if not admit_on_miss:
                continue
            if not arena.full():
                arena.add(key, now)
                if policy in ("belady", "belady-decode"):
                    next_of[(c, key)] = nexts[pos - 1]
                    heapq.heappush(heaps[c], (-nexts[pos - 1], key))
                continue
            if policy in ("belady", "belady-decode"):
                heap = heaps[c]
                skipped = []
                victim = None
                while heap:
                    neg, k = heapq.heappop(heap)
                    if next_of.get((c, k)) != -neg or k not in arena.lru:
                        continue
                    if arena.lru[k] >= now:
                        skipped.append((neg, k))
                        continue
                    victim = (neg, k)
                    break
                for item in skipped:
                    heapq.heappush(heap, item)
                if victim is None:
                    continue
                # admit only when the new matrix is needed sooner than the victim
                if nexts[pos - 1] >= -victim[0]:
                    heapq.heappush(heap, victim)
                    continue
                arena.remove(victim[1])
                next_of.pop((c, victim[1]), None)
                arena.add(key, now)
                next_of[(c, key)] = nexts[pos - 1]
                heapq.heappush(heap, (-nexts[pos - 1], key))
                continue
            if policy.startswith("usage"):
                # a sampled victim: the least used of 32 residents not touched by this group
                sample = [k for k in (rng.choice(arena.keys) for _ in range(32)) if arena.lru[k] < now]
                if not sample:
                    continue
                victim = min(sample, key=lambda k: usage[k])
                if usage[key] < usage[victim] + margin:
                    continue
                arena.remove(victim)
                arena.add(key, now)
                continue
            # lru / lru-decode: the least recent resident of the class not touched by this group
            for k, last in arena.lru.items():
                if last < now:
                    arena.remove(k)
                    arena.add(key, now)
                    break
        per_group.append((gi, decode, len(lookups), hits))
        if not decode:
            prompt_stats[0] += len(lookups)
            prompt_stats[1] += hits
    return per_group, prompt_stats, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--decay", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--policies", default="lru,lru-decode,usage,usage-all,usage-seeded,belady")
    ap.add_argument("--profile", help="an STRP v1 file (Strata's expert-profile.bin) for the lru-profile policy")
    ap.add_argument("--profile-pairs", type=int, default=1 << 30,
                    help="how many of the profile's first pairs may seed the arena (default: as many as fit)")
    ap.add_argument("--slot-scale", type=float, default=1.0,
                    help="multiplies every class's slots, to ask what a larger arena (a second GPU) would find")
    args = ap.parse_args()
    classes, tables, arenas, groups = parse(args.trace)
    if args.slot_scale != 1.0:
        arenas = [({c: max(1, round(n * args.slot_scale)) for c, n in slots.items()}, first) for slots, first in arenas]
    seeds = None
    if args.profile:
        _, _, pairs = read_profile(args.profile)
        seeds = profile_seeds(pairs, tables, groups, args.profile_pairs)
    eps = episodes(groups)
    n_lookups = sum(len(g[3]) for g in groups)
    print(f"{len(groups)} groups, {n_lookups} lookups, {len(arenas)} arena(s), {len(eps)} episode(s); "
          f"slots {arenas[0][0] if arenas else {}}", file=sys.stderr)
    popularity = defaultdict(int)
    for decode, ahead, now, lookups in groups:
        for (t, e, c, hit) in lookups:
            if decode:
                popularity[(t, e, c)] += 1
    nexts, nexts_decode = lookup_nexts(groups)
    results = {}
    for policy in args.policies.split(","):
        results[policy] = replay(groups, arenas, policy, args.margin, args.decay, args.seed, popularity,
                                  nexts_decode if policy == "belady-decode" else nexts, seeds)
    if "lru" in results:
        a = results["lru"][2]
        print(f"replay of the arena's own policy finds the real hit/miss of {a[1]} of {a[0]} lookups "
              f"({100.0 * a[1] / max(1, a[0]):.2f} %)")
    head = ["episode", "decode steps"] + list(results)
    rows = []
    real = []
    ep_of_group = {}
    for k, ep in enumerate(eps):
        for g in range(ep["first"], ep["last"] + 1):
            ep_of_group[g] = k
    real_by_ep = defaultdict(lambda: [0, 0])
    for gi, (decode, ahead, now, lookups) in enumerate(groups):
        if decode:
            r = real_by_ep[ep_of_group[gi]]
            r[0] += len(lookups)
            r[1] += sum(1 for l in lookups if l[3])
    print("decode hit rate (%), by episode (a prompt then its decode steps); 'real' is the trace's own")
    names = ["real"] + list(results)
    print("  ".join(f"{h:>12}" for h in ["episode", "steps"] + names))
    by_policy = {}
    for policy, (per_group, _, _) in results.items():
        agg = defaultdict(lambda: [0, 0])
        for gi, is_decode, n, h in per_group:
            if not is_decode:
                continue
            a = agg[ep_of_group[gi]]
            a[0] += n
            a[1] += h
        by_policy[policy] = agg
    for k, ep in enumerate(eps):
        if ep["decode"] == 0:
            continue
        cells = [f"{k:>12}", f"{ep['decode'] // 48:>12}"]
        r = real_by_ep[k]
        cells.append(f"{100.0 * r[1] / max(1, r[0]):>12.1f}")
        for policy in results:
            a = by_policy[policy][k]
            cells.append(f"{100.0 * a[1] / max(1, a[0]):>12.1f}")
        print("  ".join(cells))
    # the prompt of each episode: what it finds in the arena the previous episode's decode left behind
    print("prompt hit rate (%), by episode; 'real' is the trace's own")
    print("  ".join(f"{h:>12}" for h in ["episode", "lookups"] + names))
    real_prompt = defaultdict(lambda: [0, 0])
    for gi, (decode, ahead, now, lookups) in enumerate(groups):
        if not decode:
            r = real_prompt[ep_of_group[gi]]
            r[0] += len(lookups)
            r[1] += sum(1 for l in lookups if l[3])
    prompt_by_policy = {}
    for policy, (per_group, _, _) in results.items():
        agg = defaultdict(lambda: [0, 0])
        for gi, is_decode, n, h in per_group:
            if is_decode:
                continue
            a = agg[ep_of_group[gi]]
            a[0] += n
            a[1] += h
        prompt_by_policy[policy] = agg
    for k, ep in enumerate(eps):
        r = real_prompt[k]
        if r[0] == 0 or ep["decode"] == 0:
            continue
        cells = [f"{k:>12}", f"{r[0]:>12}", f"{100.0 * r[1] / max(1, r[0]):>12.1f}"]
        for policy in results:
            a = prompt_by_policy[policy][k]
            cells.append(f"{100.0 * a[1] / max(1, a[0]):>12.1f}")
        print("  ".join(cells))
    print("misses per decode step (1,440 lookups at 48 layers x 30 matrices), last episode with decode:")
    k = max(i for i, ep in enumerate(eps) if ep["decode"] > 0)
    steps = max(1, eps[k]["decode"] // 48)
    r = real_by_ep[k]
    print(f"  real {(r[0] - r[1]) / steps:.1f}", end="")
    for policy in results:
        a = by_policy[policy][k]
        print(f"  {policy} {(a[0] - a[1]) / steps:.1f}", end="")
    print()


if __name__ == "__main__":
    main()
