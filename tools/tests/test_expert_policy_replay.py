"""Tests for tools/expert_policy_replay.py (OpenSpec build-expert-rankings-from-routing-traces 1.3).

Covers the lookup_nexts() extraction (known next-use indexes, the INF sentinel,
equality with the pre-refactor inline computation) and proves the refactor
preserves the CLI behavior: the golden stdout/stderr below were captured from
the HEAD (pre-refactor) script on GOLDEN_TRACE with the profile built in-process
the same way this test builds it.

Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tools/tests -p "test_*.py" -v
"""
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS_DIR)

import build_expert_ranking as builder  # noqa: E402
import expert_policy_replay as replay  # noqa: E402

REPLAY = os.path.join(TOOLS_DIR, "expert_policy_replay.py")

# The synthetic trace the golden output was captured on (two classes, two
# episodes, evictions in both classes; the h/m flags are what plain LRU replays).
GOLDEN_TRACE = """\
K 1 moe
K 2 moe-two
S 1 2
S 2 1
T 0 model.layers.0.moe.experts_gate_proj
T 1 model.layers.0.moe.experts_up_proj
T 2 model.layers.1.moe.experts_gate_proj
T 3 model.layers.1.moe.experts_up_proj
G 0 x 0
0 0 1 m
0 1 1 m
2 0 2 m
G 1 x 1
0 0 1 h
0 0 1 h
2 1 2 m
G 1 x 2
0 0 1 h
2 1 2 h
G 0 x 3
1 0 1 m
3 1 2 m
G 1 x 4
0 0 1 h
1 0 1 h
3 1 2 h
G 1 x 5
2 0 2 m
2 0 2 h
"""

GOLDEN_SHAPE = {"layers": 2, "experts_per_layer": 2}
GOLDEN_POLICIES = "lru,lru-decode,belady,belady-decode,lru-profile"

# Captured from the HEAD (pre-refactor) expert_policy_replay.py on GOLDEN_TRACE
# with --profile <STRP built at prompt weight 1/2> --policies GOLDEN_POLICIES
# --seed 1. Compared with universal newlines, so line endings do not matter.
GOLDEN_STDOUT_LINES = (
    "replay of the arena's own policy finds the real hit/miss of 15 of 15 lookups (100.00 %)",
    "decode hit rate (%), by episode (a prompt then its decode steps); 'real' is the trace's own",
    '     episode         steps          real           lru    lru-decode        belady  belady-decode   lru-profile',
    '           0             0          80.0          80.0          60.0          60.0          80.0          80.0',
    '           1             0          80.0          80.0          40.0          40.0          80.0          80.0',
    "prompt hit rate (%), by episode; 'real' is the trace's own",
    '     episode       lookups          real           lru    lru-decode        belady  belady-decode   lru-profile',
    '           0             3           0.0           0.0           0.0           0.0           0.0          33.3',
    '           1             2           0.0           0.0           0.0           0.0           0.0           0.0',
    'misses per decode step (1,440 lookups at 48 layers x 30 matrices), last episode with decode:',
    '  real 1.0  lru 1.0  lru-decode 3.0  belady 3.0  belady-decode 1.0  lru-profile 1.0',
)
GOLDEN_STDERR_LINES = (
    '6 groups, 15 lookups, 1 arena(s), 2 episode(s); slots {1: 2, 2: 1}',
)


def reference_lookup_nexts(groups):
    """The pre-refactor inline computation, copied verbatim from HEAD's main().

    The refactor must preserve it exactly; this reference lets the tests compare
    lookup_nexts() against it on any groups structure.
    """
    flat = []
    is_decode = []
    for decode, ahead, now, lookups in groups:
        for (t, e, c, hit) in lookups:
            flat.append((c, (t, e)))
            is_decode.append(decode)
    last = {}
    nexts = [0] * len(flat)
    INF = 1 << 60
    for i in range(len(flat) - 1, -1, -1):
        nexts[i] = last.get(flat[i], INF)
        last[flat[i]] = i
    last = {}
    nexts_decode = [0] * len(flat)
    for i in range(len(flat) - 1, -1, -1):
        nexts_decode[i] = last.get(flat[i], INF)
        if is_decode[i]:
            last[flat[i]] = i
    return nexts, nexts_decode


class LookupNextsTest(unittest.TestCase):
    def test_known_next_use_indexes(self):
        # flat positions: 0:A(decode) 1:A(prompt) 2:B(prompt) 3:A(decode)
        groups = [
            (True, False, 0, [(0, 0, 1, True)]),
            (False, False, 1, [(0, 0, 1, False), (0, 1, 1, False)]),
            (True, False, 2, [(0, 0, 1, True)]),
        ]
        nexts, nexts_decode = replay.lookup_nexts(groups)
        # next use of the same (class, (table, expert)) whatever the kind
        self.assertEqual(nexts, [1, 3, replay.INF, replay.INF])
        # next use as a DECODE lookup: the prompt at position 1 is not a use,
        # so position 0's next decode use is position 3, not position 1
        self.assertEqual(nexts_decode, [3, 3, replay.INF, replay.INF])

    def test_inf_sentinel_for_a_matrix_never_used_again(self):
        groups = [
            (True, False, 0, [(0, 0, 1, True), (0, 1, 1, True)]),
            (True, False, 1, [(0, 0, 1, True)]),
        ]
        nexts, nexts_decode = replay.lookup_nexts(groups)
        self.assertEqual(replay.INF, 1 << 60)
        self.assertEqual(nexts, [2, replay.INF, replay.INF])
        self.assertEqual(nexts_decode, [2, replay.INF, replay.INF])

    def test_same_matrix_in_different_classes_is_a_different_key(self):
        groups = [
            (True, False, 0, [(0, 0, 1, True)]),
            (True, False, 1, [(0, 0, 2, True)]),
            (True, False, 2, [(0, 0, 1, True)]),
        ]
        nexts, nexts_decode = replay.lookup_nexts(groups)
        self.assertEqual(nexts, [2, replay.INF, replay.INF])
        self.assertEqual(nexts_decode, [2, replay.INF, replay.INF])

    def test_empty_groups(self):
        self.assertEqual(replay.lookup_nexts([]), ([], []))

    def test_matches_the_pre_refactor_inline_computation(self):
        structures = [
            [],
            [(True, False, 0, [(0, 0, 1, True)])],
            [
                (False, False, 0, [(0, 0, 1, False), (0, 1, 1, False), (2, 0, 2, False)]),
                (True, False, 1, [(0, 0, 1, True), (0, 0, 1, True), (2, 1, 2, False)]),
                (True, False, 2, [(0, 0, 1, True), (2, 1, 2, True)]),
                (False, False, 3, [(1, 0, 1, False), (3, 1, 2, False)]),
                (True, False, 4, [(0, 0, 1, True), (1, 0, 1, True), (3, 1, 2, True)]),
                (True, False, 5, [(2, 0, 2, False), (2, 0, 2, True)]),
            ],
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = os.path.join(directory, "trace.txt")
            with open(trace, "w") as f:
                f.write(GOLDEN_TRACE)
            _, _, _, groups = replay.parse(trace)
            structures.append(groups)
        for groups in structures:
            self.assertEqual(replay.lookup_nexts(groups), reference_lookup_nexts(groups))


class CliPreservationTest(unittest.TestCase):
    """The refactor preserves the CLI behavior: golden output from the HEAD script."""

    def test_cli_output_matches_the_pre_refactor_golden(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = os.path.join(directory, "golden-trace.txt")
            with open(trace, "w") as f:
                f.write(GOLDEN_TRACE)
            counts = builder.count_lookups([trace], GOLDEN_SHAPE)
            ranked = builder.rank_pairs(counts, Fraction(1, 2))
            profile = os.path.join(directory, "golden.strp")
            with open(profile, "wb") as f:
                f.write(builder.emit_strp(GOLDEN_SHAPE, ranked))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [sys.executable, REPLAY, trace, "--profile", profile,
                 "--policies", GOLDEN_POLICIES, "--seed", "1"],
                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "\n".join(GOLDEN_STDOUT_LINES) + "\n")
        self.assertEqual(result.stderr, "\n".join(GOLDEN_STDERR_LINES) + "\n")


if __name__ == "__main__":
    unittest.main()
