"""Tests for tools/expert_weight_study.py (OpenSpec build-expert-rankings-from-routing-traces 1.3).

The happy-path trace is small enough that every number is known by construction
(hand-simulated against tools/expert_policy_replay.py's replay semantics):

  shape 1 layer x 2 experts, one class with ONE slot; matrices A=(t0,e0) and
  C=(t0,e1). The prompt group looks A up four times; the decode groups look up
  C, C, C, then A. Counts: pair (0,0)=A has prompt 4, decode 1 (weighted 1+4w);
  pair (0,1)=C has prompt 0, decode 3 (weighted 3). So C ranks first for
  w < 1/2 and A ranks first for w >= 1/2 (the w=1/2 tie breaks by expert
  ascending). With one slot the seed is the top pair's matrix:
    - seed C (w < 1/2):  the prompt's first A miss evicts C; decode hits 2/4,
      prompt hits 3/4;
    - seed A (w >= 1/2): the prompt hits all four A lookups; decode hits 2/4,
      prompt hits 4/4.
  Selection rule (decode hits, then prompt hits, then smallest w) therefore
  selects w = 1/2. Plain lru agrees with the trace's flags on all 8 lookups
  (the mandatory harness gate); belady-decode finds 2 decode hits, recorded as
  an INFORMATIVE comparison only — belady-decode starts from an empty arena
  while lru-profile starts seeded, so it is not a universal upper bound for
  seeded profiles (SEED_BEATS_BELADY_TRACE below demonstrates a seed beating
  it, and the study records that honestly instead of refusing).

TWO_EPISODE_TRACE is a second deterministic trace (two episodes, ranking
invariant across the grid) whose per-episode and first-appearance metrics are
known by construction, so the episode-boundary mapping is tested directly
rather than only through the real trace's JSON.

Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tools/tests -p "test_*.py" -v
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS_DIR)

import expert_weight_study as study  # noqa: E402

HAPPY_SHAPE = {"layers": 1, "experts_per_layer": 2}

HAPPY_TRACE = """\
K 1 moe
S 1 1
T 0 model.layers.0.moe.experts_gate_proj
G 0 x 0
0 0 1 m
0 0 1 h
0 0 1 h
0 0 1 h
G 1 x 1
0 1 1 m
G 1 x 2
0 1 1 h
G 1 x 3
0 1 1 h
G 1 x 4
0 0 1 m
"""

# The seed (built from the same trace) beats belady-decode on the decode hits:
# belady-decode starts empty and misses the first A, the seeded lru-profile
# hits both. belady-decode is therefore NOT a universal upper bound for seeded
# profiles; the study must complete and record the comparison as informative.
SEED_BEATS_BELADY_TRACE = """\
K 1 moe
S 1 1
T 0 model.layers.0.moe.experts_gate_proj
G 1 x 0
0 0 1 m
G 1 x 1
0 0 1 h
"""

# The same trace with a wrong hit/miss flag: plain lru cannot reproduce it.
HARNESS_REFUSAL_TRACE = """\
K 1 moe
S 1 1
T 0 model.layers.0.moe.experts_gate_proj
G 1 x 0
0 0 1 m
G 1 x 1
0 0 1 m
"""

# Two episodes, one slot, ranking invariant across the grid (pair (0,0)=A has
# decode 2 / prompt 3, pair (0,1)=C has decode 2 / prompt 1, so A ranks first
# at every weight including the w=0 tie). Hand-simulated against the replay
# semantics; every number below was verified by construction:
#   episode 0 = groups 0-2 (prompt G0: A,A; decode G1: A; decode G2: C)
#   episode 1 = groups 3-5 (prompt G3: C,A; decode G4: A; decode G5: C)
# lru-profile (seed A) at every weight: overall decode 1/4, prompt 3/4;
#   ep0 decode 1/2 prompt 2/2, ep1 decode 0/2 prompt 1/2;
#   first appearance ep0: first decode group 1 (1/1), prompt group 0 (2/2);
#   first appearance ep1: first decode group 4 (0/1), prompt group 3 (1/2).
# plain lru == the trace's flags: overall decode 1/4, prompt 2/4;
# belady-decode (informative): overall decode 2/4, prompt 2/4.
TWO_EPISODE_TRACE = """\
K 1 moe
S 1 1
T 0 model.layers.0.moe.experts_gate_proj
G 0 x 0
0 0 1 m
0 0 1 h
G 1 x 1
0 0 1 h
G 1 x 2
0 1 1 m
G 0 x 3
0 1 1 h
0 0 1 m
G 1 x 4
0 0 1 m
G 1 x 5
0 1 1 m
"""

# prompt weight -> (decode hits, decode lookups, prompt hits, prompt lookups, top pair)
HAPPY_CURVE = {
    "0": (2, 4, 3, 4, (0, 1)),
    "1/8": (2, 4, 3, 4, (0, 1)),
    "1/4": (2, 4, 3, 4, (0, 1)),
    "3/8": (2, 4, 3, 4, (0, 1)),
    "1/2": (2, 4, 4, 4, (0, 0)),
    "5/8": (2, 4, 4, 4, (0, 0)),
    "3/4": (2, 4, 4, 4, (0, 0)),
    "7/8": (2, 4, 4, 4, (0, 0)),
    "1": (2, 4, 4, 4, (0, 0)),
}


def write_file(directory, name, content):
    path = os.path.join(directory, name)
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as f:
        f.write(content)
    return path


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class StudyCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_study_cli(self, argv):
        """Runs the CLI in-process; returns (code, stderr)."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = study.main(argv)
        return code, stderr.getvalue()

    def run_happy(self, extra_argv=()):
        trace = write_file(self.dir, "happy.txt", HAPPY_TRACE)
        out = os.path.join(self.dir, "study.json")
        code, err = self.run_study_cli(
            [trace, "--layers", "1", "--experts-per-layer", "2",
             "--output", out] + list(extra_argv))
        self.assertEqual(code, 0, err)
        raw = read_bytes(out)
        return trace, out, raw, json.loads(raw)


class HappyPathTest(StudyCase):
    def test_selected_weight_and_exact_curve_are_as_constructed(self):
        _, _, _, doc = self.run_happy()
        self.assertEqual(doc["selected_weight"], "1/2")
        self.assertEqual(doc["evaluation_status"], study.EVALUATION_STATUS)
        self.assertIn("provisional", doc["evaluation_status"])
        self.assertIn("held-out", doc["evaluation_status"])
        self.assertEqual(doc["grid"], ["0", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8", "1"])
        self.assertEqual(doc["decode_weight"], "1")
        self.assertEqual(len(doc["results"]), 9)
        for entry in doc["results"]:
            dh, dl, ph, pl, top = HAPPY_CURVE[entry["prompt_weight"]]
            overall = entry["metrics"]["overall"]
            self.assertEqual((overall["decode"]["hits"], overall["decode"]["lookups"]), (dh, dl),
                             entry["prompt_weight"])
            self.assertEqual((overall["prompt"]["hits"], overall["prompt"]["lookups"]), (ph, pl),
                             entry["prompt_weight"])
            self.assertEqual(overall["decode"]["hit_rate"], str(Fraction(dh, dl)))
            self.assertEqual(overall["prompt"]["hit_rate"], str(Fraction(ph, pl)))
            # the ranking order changes at w = 1/2 exactly as constructed
            self.assertEqual((entry["top_pairs"][0]["layer"], entry["top_pairs"][0]["expert"]), top)
            self.assertEqual(entry["observed_pairs"], 2)
            self.assertEqual(entry["profile_round_trip"],
                             {"layers": 1, "experts_per_layer": 2, "pairs": 2,
                              "matches_ranking": True})

    def test_gates_record_the_exact_numbers(self):
        _, _, _, doc = self.run_happy()
        harness = doc["gates"]["harness"]
        self.assertTrue(harness["passed"])
        self.assertEqual(harness["agree"], [8, 8])
        self.assertEqual(harness["total_lookups"], 8)
        self.assertEqual(list(doc["gates"]), ["harness"])  # the only mandatory gate
        comparison = doc["oracle_comparison"]
        self.assertTrue(comparison["informative_only"])
        self.assertIn("empty arena", comparison["note"])
        self.assertEqual(comparison["belady_decode_overall_decode_hits"], 2)
        self.assertEqual(comparison["max_lru_profile_overall_decode_hits"], 2)
        self.assertTrue(comparison["belady_decode_at_least_max_lru_profile"])

    def test_comparators_are_reported_side_by_side_with_every_weight(self):
        _, _, _, doc = self.run_happy()
        # plain lru and the oracle are reported next to all nine weights, so a
        # seeding worse than plain LRU would be visible, not hidden
        self.assertEqual(sorted(doc["comparators"]), ["belady-decode", "lru", "real"])
        for name in ("real", "lru", "belady-decode"):
            overall = doc["comparators"][name]["overall"]
            self.assertEqual((overall["decode"]["hits"], overall["decode"]["lookups"]), (2, 4))
            self.assertEqual((overall["prompt"]["hits"], overall["prompt"]["lookups"]), (3, 4))
        self.assertEqual(len(doc["results"]), 9)

    def test_per_episode_and_first_appearance_metrics(self):
        _, _, _, doc = self.run_happy()
        entry = next(e for e in doc["results"] if e["prompt_weight"] == "1/2")
        episodes = entry["metrics"]["episodes"]
        self.assertEqual(len(episodes), 1)
        self.assertEqual((episodes[0]["decode"]["hits"], episodes[0]["decode"]["lookups"]), (2, 4))
        self.assertEqual((episodes[0]["prompt"]["hits"], episodes[0]["prompt"]["lookups"]), (4, 4))
        fa = entry["metrics"]["first_appearance"]
        self.assertEqual(len(fa), 1)
        self.assertEqual(fa[0]["first_decode_group"],
                         {"group": 1, "lookups": 1, "hits": 0, "hit_rate": "0"})
        self.assertEqual(fa[0]["prompt_groups"],
                         {"count": 1, "first_group": 0, "last_group": 0,
                          "lookups": 4, "hits": 4, "hit_rate": "1"})
        low = next(e for e in doc["results"] if e["prompt_weight"] == "0")
        self.assertEqual(low["metrics"]["first_appearance"][0]["prompt_groups"]["hits"], 3)

    def test_json_identity_and_no_absolute_local_paths(self):
        trace, _, raw, doc = self.run_happy()
        self.assertEqual(doc["schema"], "magnetar:expert-weight-study@1")
        self.assertEqual(doc["tool"], {"name": "tools/expert_weight_study.py", "version": "0.1.0"})
        self.assertEqual(doc["trace"]["name"], "happy.txt")
        self.assertEqual(doc["trace"]["sha256"], hashlib.sha256(read_bytes(trace)).hexdigest())
        self.assertEqual(doc["trace"]["lookups"], 8)
        self.assertEqual(doc["trace"]["groups"], 5)
        self.assertEqual(doc["trace"]["episodes"], 1)
        self.assertEqual(doc["shape"], {"layers": 1, "experts_per_layer": 2})
        self.assertEqual(doc["arenas"], [{"first_group": 0, "slots": {"1": 1}}])
        self.assertIn("maximize overall decode hits", doc["selection_rule"])
        text = raw.decode("utf-8")
        self.assertNotIn(self.dir, text)
        self.assertNotIn(self.dir.replace("\\", "\\\\"), text)
        self.assertNotIn(os.path.basename(self.dir), text)
        # deterministic serialization: sorted keys, indent, trailing newline
        self.assertEqual(raw, (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))

    def test_expect_sha256_accepts_the_matching_digest(self):
        trace = write_file(self.dir, "happy.txt", HAPPY_TRACE)
        digest = hashlib.sha256(read_bytes(trace)).hexdigest()
        _, _, _, doc = self.run_happy(extra_argv=["--expect-sha256", digest.upper()])
        self.assertEqual(doc["trace"]["sha256"], digest)


class TwoEpisodeTest(StudyCase):
    """Episode-boundary mapping on a deterministic two-episode trace.

    Every expected number is known by construction (see TWO_EPISODE_TRACE);
    the ranking is invariant across the grid, so all nine weights must record
    identical metrics and the selection rule picks the smallest w.
    """

    def run_two_episode(self):
        trace = write_file(self.dir, "two-ep.txt", TWO_EPISODE_TRACE)
        out = os.path.join(self.dir, "two.json")
        code, err = self.run_study_cli([trace, "--layers", "1", "--experts-per-layer", "2",
                                        "--output", out])
        self.assertEqual(code, 0, err)
        return json.loads(read_bytes(out))

    def test_episode_boundaries_and_first_appearance_are_mapped_exactly(self):
        doc = self.run_two_episode()
        self.assertEqual(doc["trace"]["episodes"], 2)
        self.assertEqual(doc["trace"]["groups"], 6)
        self.assertEqual(doc["trace"]["lookups"], 8)
        self.assertEqual(doc["gates"]["harness"]["agree"], [8, 8])
        self.assertEqual(doc["selected_weight"], "0")  # full tie -> smallest w
        expected_overall = {"decode": {"lookups": 4, "hits": 1, "hit_rate": "1/4"},
                            "prompt": {"lookups": 4, "hits": 3, "hit_rate": "3/4"}}
        expected_episodes = [
            {"episode": 0,
             "decode": {"lookups": 2, "hits": 1, "hit_rate": "1/2"},
             "prompt": {"lookups": 2, "hits": 2, "hit_rate": "1"}},
            {"episode": 1,
             "decode": {"lookups": 2, "hits": 0, "hit_rate": "0"},
             "prompt": {"lookups": 2, "hits": 1, "hit_rate": "1/2"}},
        ]
        expected_first_appearance = [
            {"episode": 0,
             "first_decode_group": {"group": 1, "lookups": 1, "hits": 1, "hit_rate": "1"},
             "prompt_groups": {"count": 1, "first_group": 0, "last_group": 0,
                               "lookups": 2, "hits": 2, "hit_rate": "1"}},
            {"episode": 1,
             "first_decode_group": {"group": 4, "lookups": 1, "hits": 0, "hit_rate": "0"},
             "prompt_groups": {"count": 1, "first_group": 3, "last_group": 3,
                               "lookups": 2, "hits": 1, "hit_rate": "1/2"}},
        ]
        for entry in doc["results"]:
            metrics = entry["metrics"]
            self.assertEqual(metrics["overall"], expected_overall, entry["prompt_weight"])
            self.assertEqual(metrics["episodes"], expected_episodes, entry["prompt_weight"])
            self.assertEqual(metrics["first_appearance"], expected_first_appearance,
                             entry["prompt_weight"])

    def test_comparators_map_the_same_episode_boundaries(self):
        doc = self.run_two_episode()
        # the trace's own flags and plain lru agree exactly (the harness gate)
        for name in ("real", "lru"):
            comp = doc["comparators"][name]
            self.assertEqual(comp["overall"]["decode"], {"lookups": 4, "hits": 1, "hit_rate": "1/4"})
            self.assertEqual(comp["overall"]["prompt"], {"lookups": 4, "hits": 2, "hit_rate": "1/2"})
            self.assertEqual([e["decode"]["hits"] for e in comp["episodes"]], [1, 0])
            self.assertEqual([e["prompt"]["hits"] for e in comp["episodes"]], [1, 1])
            fa = comp["first_appearance"]
            self.assertEqual([e["first_decode_group"]["group"] for e in fa], [1, 4])
            self.assertEqual([e["first_decode_group"]["hits"] for e in fa], [1, 0])
            self.assertEqual([e["prompt_groups"]["first_group"] for e in fa], [0, 3])
            self.assertEqual([e["prompt_groups"]["hits"] for e in fa], [1, 1])
        # belady-decode is recorded as an informative comparator
        belady = doc["comparators"]["belady-decode"]
        self.assertEqual(belady["overall"]["decode"], {"lookups": 4, "hits": 2, "hit_rate": "1/2"})
        self.assertEqual(belady["overall"]["prompt"], {"lookups": 4, "hits": 2, "hit_rate": "1/2"})
        comparison = doc["oracle_comparison"]
        self.assertTrue(comparison["informative_only"])
        self.assertEqual(comparison["belady_decode_overall_decode_hits"], 2)
        self.assertEqual(comparison["max_lru_profile_overall_decode_hits"], 1)
        self.assertTrue(comparison["belady_decode_at_least_max_lru_profile"])


class SelectionRuleTest(unittest.TestCase):
    def entry(self, weight, decode_hits, prompt_hits):
        return {"weight": Fraction(weight),
                "metrics": {"overall": {"decode": {"hits": decode_hits},
                                         "prompt": {"hits": prompt_hits}}}}

    def test_decode_hits_dominate_prompt_hits(self):
        results = [self.entry("1/4", 5, 100), self.entry("1/2", 6, 0)]
        self.assertEqual(study.select_weight(results)["weight"], Fraction(1, 2))

    def test_prompt_hits_break_a_decode_tie(self):
        results = [self.entry("1/4", 5, 3), self.entry("1/2", 5, 4)]
        self.assertEqual(study.select_weight(results)["weight"], Fraction(1, 2))

    def test_smallest_weight_breaks_a_full_tie(self):
        results = [self.entry("1/2", 5, 4), self.entry("1/8", 5, 4), self.entry("1/4", 5, 4)]
        self.assertEqual(study.select_weight(results)["weight"], Fraction(1, 8))


class GateUnitTest(unittest.TestCase):
    def test_harness_gate_accepts_a_full_agreement(self):
        study.check_harness([8, 8], 8)  # must not raise

    def test_harness_gate_refuses_partial_or_empty_agreement(self):
        for agree, total in (([8, 7], 8), ([7, 7], 8), ([0, 0], 0), ([8, 8], 0)):
            with self.assertRaises(study.StudyError, msg=f"{agree} of {total}"):
                study.check_harness(agree, total)

    def test_oracle_comparison_is_informative_and_never_refuses(self):
        entry = {"weight": Fraction(1, 2),
                 "metrics": {"overall": {"decode": {"hits": 5}}}}
        holds = study.oracle_comparison(5, [entry])
        self.assertTrue(holds["informative_only"])
        self.assertTrue(holds["belady_decode_at_least_max_lru_profile"])
        self.assertEqual(holds["belady_decode_overall_decode_hits"], 5)
        self.assertEqual(holds["max_lru_profile_overall_decode_hits"], 5)
        # a seeded profile ahead of belady-decode is recorded, not refused
        beaten = study.oracle_comparison(4, [entry])
        self.assertFalse(beaten["belady_decode_at_least_max_lru_profile"])
        self.assertEqual(beaten["belady_decode_overall_decode_hits"], 4)
        self.assertEqual(beaten["max_lru_profile_overall_decode_hits"], 5)


class RefusalTest(StudyCase):
    def test_harness_gate_failure_aborts_without_writing(self):
        trace = write_file(self.dir, "bad.txt", HARNESS_REFUSAL_TRACE)
        out = os.path.join(self.dir, "bad.json")
        code, err = self.run_study_cli([trace, "--layers", "1", "--experts-per-layer", "1",
                                        "--output", out])
        self.assertEqual(code, 1)
        self.assertIn("harness gate failed", err)
        self.assertFalse(os.path.exists(out))

    def test_seed_beating_belady_decode_is_recorded_informatively_not_refused(self):
        trace = write_file(self.dir, "seed.txt", SEED_BEATS_BELADY_TRACE)
        out = os.path.join(self.dir, "seed.json")
        code, err = self.run_study_cli([trace, "--layers", "1", "--experts-per-layer", "1",
                                        "--output", out])
        self.assertEqual(code, 0, err)
        doc = json.loads(read_bytes(out))
        # the harness gate still passed on this trace
        self.assertEqual(doc["gates"]["harness"]["agree"], [2, 2])
        comparison = doc["oracle_comparison"]
        self.assertTrue(comparison["informative_only"])
        self.assertFalse(comparison["belady_decode_at_least_max_lru_profile"])
        self.assertEqual(comparison["belady_decode_overall_decode_hits"], 1)
        self.assertEqual(comparison["max_lru_profile_overall_decode_hits"], 2)

    def test_expect_sha256_mismatch_aborts_without_writing(self):
        trace = write_file(self.dir, "happy.txt", HAPPY_TRACE)
        out = os.path.join(self.dir, "study.json")
        code, err = self.run_study_cli([trace, "--layers", "1", "--experts-per-layer", "2",
                                        "--output", out, "--expect-sha256", "deadbeef"])
        self.assertEqual(code, 1)
        self.assertIn("SHA-256", err)
        self.assertFalse(os.path.exists(out))

    def test_output_aliasing_the_trace_is_refused_and_the_trace_is_unchanged(self):
        trace = write_file(self.dir, "happy.txt", HAPPY_TRACE)
        before = read_bytes(trace)
        code, err = self.run_study_cli([trace, "--layers", "1", "--experts-per-layer", "2",
                                        "--output", trace])
        self.assertEqual(code, 1)
        self.assertIn("aliases the trace", err)
        self.assertEqual(read_bytes(trace), before)

    def test_nonpositive_shape_is_refused(self):
        trace = write_file(self.dir, "happy.txt", HAPPY_TRACE)
        out = os.path.join(self.dir, "study.json")
        code, err = self.run_study_cli([trace, "--layers", "0", "--experts-per-layer", "2",
                                        "--output", out])
        self.assertEqual(code, 1)
        self.assertIn("positive integer", err)
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
