"""Tests for tools/build_expert_ranking.py (OpenSpec build-expert-rankings-from-routing-traces 1.2).

Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tools/tests -p "test_*.py" -v
"""
import collections
import contextlib
import hashlib
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
sys.path.insert(0, TOOLS_DIR)

import build_expert_ranking as builder  # noqa: E402
import expert_policy_replay as replay  # noqa: E402

REPLAY = os.path.join(TOOLS_DIR, "expert_policy_replay.py")

SHAPE = {"layers": 2, "experts_per_layer": 4}


def manifest_doc(**overrides):
    doc = {
        "schema": "magnetar:expert-prompts@1",
        "checkpoint": {
            "component_digest": "sha256:component-digest",
            "model_revision": "rev-1",
            "layers": SHAPE["layers"],
            "experts_per_layer": SHAPE["experts_per_layer"],
        },
        "template": "chat-template",
        "questions": [{"id": "q1", "text": "What is 2+2?", "length_tokens": 5}],
    }
    doc.update(overrides)
    return doc


# Trace A: known counts. Prompt group then two decode groups.
#   (0,0): prompt 1, decode 3   (0,1): prompt 1, decode 0
#   (1,0): prompt 1, decode 0   (1,1): prompt 0, decode 2
TRACE_A = """\
K 1 moe
S 1 8
T 0 model.layers.0.moe.experts_gate_proj
T 1 model.layers.0.moe.experts_up_proj
T 2 model.layers.1.moe.experts_gate_proj
T 3 model.layers.1.moe.experts_up_proj
G 0 x 0
0 0 1 h
0 1 1 m
2 0 1 h
G 1 x 1
0 0 1 h
0 0 1 h
2 1 1 m
G 1 x 2
0 0 1 h
2 1 1 h
"""

# Trace B: the D1 weighting changes the order. (0,0): prompt 5, decode 1;
# (1,1): prompt 0, decode 3. At weight 1: (0,0)=6 > (1,1)=3. At weight 0:
# (0,0)=1 < (1,1)=3.
TRACE_B = """\
K 1 moe
S 1 8
T 0 model.layers.0.moe.experts_gate_proj
T 2 model.layers.1.moe.experts_gate_proj
G 0 x 0
0 0 1 h
0 0 1 h
0 0 1 h
0 0 1 h
0 0 1 h
G 1 x 1
0 0 1 h
2 1 1 h
2 1 1 h
2 1 1 h
"""

# Trace A2: a second trace whose counts add to trace A's (decode-only).
TRACE_A2 = """\
K 1 moe
S 1 8
T 0 model.layers.0.moe.experts_gate_proj
T 2 model.layers.1.moe.experts_gate_proj
G 1 x 0
0 0 1 h
2 1 1 h
"""


def write_file(directory, name, content):
    path = os.path.join(directory, name)
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as f:
        f.write(content)
    return path


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class BuilderCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def manifest(self, doc=None, name="manifest.json"):
        return write_file(self.dir, name, json.dumps(doc or manifest_doc()))

    def trace(self, content, name="trace.txt"):
        return write_file(self.dir, name, content)

    def run_builder(self, argv):
        """Runs the CLI in-process; returns (code, stderr)."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = builder.main(argv)
        return code, stderr.getvalue()

    def build(self, traces, weight="1", doc=None, output="rank.strp", sidecar=None):
        manifest = self.manifest(doc)
        out = os.path.join(self.dir, output)
        argv = list(traces) + ["--manifest", manifest, "--output", out,
                               "--prompt-weight", weight]
        if sidecar:
            argv += ["--sidecar", os.path.join(self.dir, sidecar)]
        code, err = self.run_builder(argv)
        self.assertEqual(code, 0, err)
        side = os.path.join(self.dir, sidecar) if sidecar else out + ".provenance.json"
        with open(out, "rb") as f:
            strp = f.read()
        with open(side, "rb") as f:
            provenance = json.loads(f.read())
        return strp, provenance, out, side

    def pairs_of(self, strp):
        magic, version, layers, experts, slots, n = struct.unpack_from("<4s5I", strp, 0)
        self.assertEqual(magic, b"STRP")
        self.assertEqual(version, 1)
        return [(layer, expert)
                for layer, expert in (struct.unpack_from("<HH", strp, 24 + 4 * i)
                                      for i in range(n))]


class KnownCountsTest(BuilderCase):
    def test_synthetic_trace_ranks_exactly_as_counted(self):
        trace = self.trace(TRACE_A)
        strp, provenance, _, _ = self.build([trace], weight="1")
        # weight 1: (0,0)=4, (1,1)=2, (0,1)=1, (1,0)=1; the tie (0,1)/(1,0)
        # breaks by layer ascending.
        self.assertEqual(self.pairs_of(strp), [(0, 0), (1, 1), (0, 1), (1, 0)])
        ranking = {entry["rank"]: entry for entry in provenance["ranking"]}
        self.assertEqual((ranking[0]["decode_lookups"], ranking[0]["prompt_lookups"]), (3, 1))
        self.assertEqual(ranking[0]["weighted_count"], "4")
        self.assertEqual((ranking[1]["decode_lookups"], ranking[1]["prompt_lookups"]), (2, 0))
        self.assertEqual(ranking[1]["weighted_count"], "2")
        self.assertEqual(ranking[2]["weighted_count"], "1")
        self.assertEqual(ranking[3]["weighted_count"], "1")
        self.assertEqual(provenance["pairs"], {"observed": 4, "total": 8})
        self.assertEqual(provenance["weights"], {"decode": "1", "prompt": "1"})

    def test_tie_break_is_deterministic_and_recorded(self):
        trace = self.trace(TRACE_A)
        first, prov1, _, _ = self.build([trace], weight="1", output="a.strp")
        second, prov2, _, _ = self.build([trace], weight="1", output="b.strp")
        self.assertEqual(first, second)
        # the sidecars differ only in the output path they record
        self.assertEqual(prov1["ranking"], prov2["ranking"])
        self.assertEqual(prov1["tie_break"], prov2["tie_break"])
        self.assertEqual(prov1["manifest_sha256"], prov2["manifest_sha256"])
        self.assertIn("layer ascending", prov1["tie_break"])
        # equal weighted counts (1 and 1) order by (layer, expert) ascending
        self.assertEqual(self.pairs_of(first)[2:], [(0, 1), (1, 0)])


class WeightingTest(BuilderCase):
    def test_d1_weighting_changes_the_order_as_declared(self):
        trace = self.trace(TRACE_B)
        at_one, prov_one, _, _ = self.build([trace], weight="1", output="w1.strp")
        at_zero, prov_zero, _, _ = self.build([trace], weight="0", output="w0.strp")
        self.assertEqual(self.pairs_of(at_one), [(0, 0), (1, 1)])   # 6 vs 3
        self.assertEqual(self.pairs_of(at_zero), [(1, 1), (0, 0)])  # 3 vs 1
        self.assertEqual(prov_one["weights"]["prompt"], "1")
        self.assertEqual(prov_zero["weights"]["prompt"], "0")

    def test_exact_rational_weight(self):
        trace = self.trace(TRACE_B)
        _, provenance, _, _ = self.build([trace], weight="1/3", output="w3.strp")
        self.assertEqual(provenance["weights"]["prompt"], "1/3")
        by_pair = {(e["layer"], e["expert"]): e for e in provenance["ranking"]}
        # (1,1): decode 3 -> 3; (0,0): decode 1 + prompt 5 * 1/3 = 8/3 < 3,
        # so (1,1) ranks first at this weight
        self.assertEqual(provenance["ranking"][0]["weighted_count"], "3")
        self.assertEqual((provenance["ranking"][0]["layer"], provenance["ranking"][0]["expert"]),
                         (1, 1))
        entry = by_pair[(0, 0)]
        self.assertEqual(entry["weighted_count"], str(Fraction(8, 3)))
        self.assertEqual(Fraction(entry["weighted_count"]), Fraction(8, 3))

    def test_decimal_and_fraction_weights_agree(self):
        trace = self.trace(TRACE_B)
        decimal, _, _, _ = self.build([trace], weight="0.5", output="d.strp")
        fraction, _, _, _ = self.build([trace], weight="1/2", output="f.strp")
        self.assertEqual(decimal, fraction)


class RefusalTest(BuilderCase):
    def test_pair_outside_the_declared_shape_is_refused(self):
        trace = self.trace("""\
K 1 moe
S 1 8
T 0 model.layers.0.moe.experts_gate_proj
G 0 x 0
0 7 1 h
G 1 x 1
0 0 1 h
""")
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", os.path.join(self.dir, "o.strp"),
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("(layer 0, expert 7)", err)
        self.assertIn("layers 2, experts_per_layer 4", err)

    def test_layer_outside_the_declared_shape_is_refused(self):
        # table 5 is named layers.5, outside the manifest's 2 layers
        trace = self.trace("""\
K 1 moe
S 1 8
T 5 model.layers.5.moe.experts_gate_proj
T 0 model.layers.0.moe.experts_gate_proj
G 0 x 0
5 0 1 h
G 1 x 1
0 0 1 h
""", name="trace_layer.txt")
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", os.path.join(self.dir, "o.strp"),
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("(layer 5, expert 0)", err)

    def test_looked_up_table_without_a_parseable_layer_is_refused(self):
        trace = self.trace("""\
K 1 moe
S 1 8
T 9 model.norm.weight
G 0 x 0
9 0 1 h
G 1 x 1
T 0 model.layers.0.moe.experts_gate_proj
0 0 1 h
""")
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", os.path.join(self.dir, "o.strp"),
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("no parseable layer", err)
        self.assertIn("table 9", err)

    def test_output_aliasing_an_input_is_refused_and_nothing_is_written(self):
        trace = self.trace(TRACE_A)
        manifest = self.manifest()
        before = read_bytes(trace)
        code, err = self.run_builder([trace, "--manifest", manifest,
                                      "--output", trace, "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("aliases an input", err)
        self.assertEqual(read_bytes(trace), before)
        manifest_before = read_bytes(manifest)
        code, err = self.run_builder([trace, "--manifest", manifest,
                                      "--output", os.path.join(self.dir, "o.strp"),
                                      "--sidecar", manifest,
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("aliases an input", err)
        self.assertEqual(read_bytes(manifest), manifest_before)


class RoundTripTest(BuilderCase):
    def test_strp_round_trips_through_replay_read_profile(self):
        trace = self.trace(TRACE_A)
        strp, _, out, _ = self.build([trace], weight="1")
        layers, experts, pairs = replay.read_profile(out)
        self.assertEqual((layers, experts), (2, 4))
        self.assertEqual(pairs, [(0, 0), (1, 1), (0, 1), (1, 0)])

    def test_strp_round_trips_through_the_replay_cli(self):
        # CLI acceptance/smoke leg ONLY: test_strp_round_trips_through_replay_read_profile
        # (above) is the test asserting the exact pairs via read_profile. This
        # subprocess only proves the replay CLI accepts the emitted STRP
        # end-to-end (exit 0, the policy runs); do NOT rely on its rounded
        # stdout to assert the ranking.
        trace = self.trace(TRACE_A)
        _, _, out, _ = self.build([trace], weight="1")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, REPLAY, trace, "--profile", out, "--policies", "lru-profile"],
            capture_output=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn(b"lru-profile", result.stdout)

    def test_inverse_rank_table_marks_emitted_ranks_and_minus_one_elsewhere(self):
        trace = self.trace(TRACE_A)
        strp, _, _, _ = self.build([trace], weight="1")
        magic, version, layers, experts, slots, n = struct.unpack_from("<4s5I", strp, 0)
        # the header slots field is DERIVED as layers*experts_per_layer
        self.assertEqual((magic, version, layers, experts, n), (b"STRP", 1, 2, 4, 4))
        self.assertEqual(slots, layers * experts)
        table_at = 24 + 4 * n
        self.assertEqual(len(strp), table_at + 4 * layers * experts)
        observed = {(0, 0): 0, (1, 1): 1, (0, 1): 2, (1, 0): 3}
        for layer in range(layers):
            for expert in range(experts):
                stored = struct.unpack_from("<i", strp, table_at + 4 * (layer * experts + expert))[0]
                expected = observed.get((layer, expert), -1)
                self.assertEqual(stored, expected, f"pair ({layer}, {expert})")


class SidecarTest(BuilderCase):
    def test_sidecar_digests_match_the_inputs(self):
        trace = self.trace(TRACE_A)
        trace2 = self.trace(TRACE_A2, name="trace2.txt")
        manifest_path = self.manifest()
        _, provenance, _, side = self.build([trace, trace2], weight="1/2")
        self.assertEqual(provenance["manifest_sha256"],
                         hashlib.sha256(read_bytes(manifest_path)).hexdigest())
        self.assertEqual([os.path.basename(t["path"]) for t in provenance["traces"]],
                         ["trace.txt", "trace2.txt"])
        for entry, path in zip(provenance["traces"], [trace, trace2]):
            self.assertEqual(entry["sha256"], hashlib.sha256(read_bytes(path)).hexdigest())
        self.assertIn(provenance["manifest_sha256"], provenance["source"])
        for entry in provenance["traces"]:
            self.assertIn(entry["sha256"], provenance["source"])
        self.assertIn(builder.BUILDER_NAME, provenance["source"])
        self.assertIn(builder.BUILDER_VERSION, provenance["source"])
        self.assertEqual(provenance["schema"], "magnetar:expert-ranking-provenance@1")
        self.assertEqual(provenance["manifest"]["checkpoint"]["component_digest"],
                         "sha256:component-digest")
        # the sidecar shape carries no arena slots; the derived header value and
        # its unverified semantics are recorded explicitly
        self.assertEqual(provenance["shape"], {"layers": 2, "experts_per_layer": 4})
        self.assertEqual(provenance["strp_slots"], 8)
        self.assertIn("unverified", provenance["strp_slots_semantics"])
        self.assertIn("offset 16", provenance["strp_slots_semantics"])
        self.assertTrue(provenance["strp"])
        # deterministic serialization: sorted keys, indent, trailing newline
        raw = read_bytes(side)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(raw, (json.dumps(provenance, sort_keys=True, indent=2) + "\n").encode())

    def test_multiple_traces_add_their_counts(self):
        trace = self.trace(TRACE_A)
        trace2 = self.trace(TRACE_A2, name="trace2.txt")
        strp, provenance, _, _ = self.build([trace, trace2], weight="1")
        self.assertEqual(self.pairs_of(strp), [(0, 0), (1, 1), (0, 1), (1, 0)])
        top = provenance["ranking"][0]
        self.assertEqual((top["layer"], top["expert"]), (0, 0))
        self.assertEqual((top["decode_lookups"], top["prompt_lookups"]), (4, 1))
        self.assertEqual(top["weighted_count"], "5")


class SourceManifestIdentityTest(BuilderCase):
    """PR #455 review (issuecomment-7963821492): the display-only `source`
    string carries the COMPLETE prompts manifest identity as deterministic
    canonical JSON, next to the builder/version and all digests."""

    def test_source_carries_the_complete_canonical_manifest_identity(self):
        doc = manifest_doc()
        # a second question with non-ASCII text proves every question
        # id/text/length_tokens is embedded and ensure_ascii=False is used
        doc["questions"].append({"id": "q2", "text": "Größe?", "length_tokens": 7})
        trace = self.trace(TRACE_A)
        _, provenance, _, _ = self.build([trace], weight="1", doc=doc)
        source = provenance["source"]
        # the exact canonical manifest JSON of the decided format
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False)
        self.assertIn(canonical, source)
        # explicit schema and checkpoint identity
        self.assertIn('"schema":"magnetar:expert-prompts@1"', source)
        self.assertIn('"component_digest":"sha256:component-digest"', source)
        self.assertIn('"model_revision":"rev-1"', source)
        self.assertIn('"layers":2', source)
        self.assertIn('"experts_per_layer":4', source)
        # explicit template and every question id/text/length_tokens
        self.assertIn('"template":"chat-template"', source)
        self.assertIn('"id":"q1"', source)
        self.assertIn('"text":"What is 2+2?"', source)
        self.assertIn('"length_tokens":5', source)
        self.assertIn('"id":"q2"', source)
        self.assertIn('"text":"Größe?"', source)
        self.assertIn('"length_tokens":7', source)
        # builder name/version and the manifest/trace digests are still carried
        self.assertIn(builder.BUILDER_NAME, source)
        self.assertIn(builder.BUILDER_VERSION, source)
        self.assertIn(provenance["manifest_sha256"], source)
        for entry in provenance["traces"]:
            self.assertIn(entry["sha256"], source)
        # the display-only framing is preserved
        self.assertIn("display-only", source)


class ManifestValidationTest(BuilderCase):
    def assert_refused(self, doc):
        path = self.manifest(doc)
        with self.assertRaises(builder.BuildError):
            builder.load_manifest(path)

    def test_unknown_schema_is_refused(self):
        self.assert_refused(manifest_doc(schema="magnetar:expert-prompts@3"))

    def test_unknown_fields_are_refused(self):
        doc = manifest_doc()
        doc["extra"] = 1
        self.assert_refused(doc)
        doc = manifest_doc()
        doc["checkpoint"]["extra"] = 1
        self.assert_refused(doc)
        doc = manifest_doc()
        doc["questions"][0]["extra"] = 1
        self.assert_refused(doc)

    def test_bools_are_not_integers(self):
        doc = manifest_doc()
        doc["checkpoint"]["layers"] = True
        self.assert_refused(doc)
        doc = manifest_doc()
        doc["questions"][0]["length_tokens"] = False
        self.assert_refused(doc)

    def test_malformed_shapes_are_refused(self):
        for mutate in (
            lambda d: d["checkpoint"].update(layers=0),
            lambda d: d["checkpoint"].update(layers=70000),
            lambda d: d["checkpoint"].update(experts_per_layer=-1),
            lambda d: d["checkpoint"].update(component_digest=""),
            lambda d: d.update(template=5),
            lambda d: d.update(questions=[]),
            lambda d: d.update(questions=[{"id": "q1", "text": "a", "length_tokens": 1},
                                          {"id": "q1", "text": "b", "length_tokens": 2}]),
            lambda d: d["questions"][0].update(length_tokens=-1),
            lambda d: d["questions"][0].update(text=""),
        ):
            doc = manifest_doc()
            mutate(doc)
            self.assert_refused(doc)

    def test_minimal_valid_manifest_is_accepted(self):
        doc = manifest_doc(template="", questions=[{"id": "q", "text": "t", "length_tokens": 0}])
        path = self.manifest(doc)
        loaded, _ = builder.load_manifest(path)
        self.assertEqual(loaded["template"], "")
        self.assertEqual(loaded["questions"][0]["length_tokens"], 0)


class RepresentativenessDeclarationTest(BuilderCase):
    """Task 2.1 (design D2): schema magnetar:expert-prompts@2 adds the optional
    `representativeness` declaration — the target distribution, its basis and
    its limitations — carried verbatim into the sidecar and the display-only
    `source` string. @1 keeps loading unchanged and refuses the field."""

    def manifest_v2(self, representativeness=None, **overrides):
        doc = manifest_doc(schema="magnetar:expert-prompts@2")
        if representativeness is not None:
            doc["representativeness"] = representativeness
        doc.update(overrides)
        return doc

    DECLARATION = {
        "distribution": "the recorded qwen4exp harness prompt family on this checkpoint",
        "basis": "every question text is the verbatim output of the harness's prompt constructors",
        "limitations": "four questions, one checkpoint, no held-out measurement (task 4.1 open)",
    }

    def test_v2_with_a_declaration_is_accepted_and_carried_into_the_sidecar_and_source(self):
        doc = self.manifest_v2(representativeness=dict(self.DECLARATION))
        trace = self.trace(TRACE_A)
        _, provenance, _, side = self.build([trace], weight="1", doc=doc)
        # the sidecar carries the declaration verbatim, inside the manifest identity
        self.assertEqual(provenance["manifest"]["representativeness"], self.DECLARATION)
        self.assertEqual(provenance["manifest"]["schema"], "magnetar:expert-prompts@2")
        # the display-only source string carries it in the canonical manifest JSON
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False)
        self.assertIn(canonical, provenance["source"])
        self.assertIn('"distribution":"the recorded qwen4exp harness prompt family on this checkpoint"',
                      provenance["source"])
        self.assertIn("display-only", provenance["source"])
        # deterministic serialization of the sidecar is preserved
        raw = read_bytes(side)
        self.assertEqual(raw, (json.dumps(provenance, sort_keys=True, indent=2) + "\n").encode())

    def test_v2_without_a_declaration_is_accepted(self):
        # the declaration is optional: a manifest may declare no representativeness
        doc = self.manifest_v2()
        path = self.manifest(doc)
        loaded, _ = builder.load_manifest(path)
        self.assertNotIn("representativeness", loaded)

    def test_v1_keeps_loading_unchanged(self):
        path = self.manifest(manifest_doc())
        loaded, _ = builder.load_manifest(path)
        self.assertEqual(loaded["schema"], "magnetar:expert-prompts@1")

    def test_v1_refuses_the_representativeness_field(self):
        doc = manifest_doc()
        doc["representativeness"] = dict(self.DECLARATION)
        path = self.manifest(doc)
        with self.assertRaises(builder.BuildError) as raised:
            builder.load_manifest(path)
        self.assertIn("unknown field", str(raised.exception))
        self.assertIn("representativeness", str(raised.exception))

    def test_malformed_declarations_are_refused(self):
        for mutate in (
            lambda d: d["representativeness"].update(extra="x"),
            lambda d: d["representativeness"].pop("basis"),
            lambda d: d["representativeness"].update(distribution=""),
            lambda d: d["representativeness"].update(limitations=5),
            lambda d: d["representativeness"].update(basis=True),
            lambda d: d.update(representativeness="none"),
        ):
            doc = self.manifest_v2(representativeness=dict(self.DECLARATION))
            mutate(doc)
            path = self.manifest(doc)
            with self.assertRaises(builder.BuildError, msg=str(mutate)):
                builder.load_manifest(path)

    def test_the_declaration_does_not_change_the_ranking(self):
        # the declaration is display-only provenance: the same questions and
        # trace give byte-identical STRP bytes with and without it
        trace = self.trace(TRACE_A)
        plain, _, _, _ = self.build([trace], weight="1", doc=manifest_doc(),
                                    output="plain.strp")
        declared, _, _, _ = self.build(
            [trace], weight="1",
            doc=self.manifest_v2(representativeness=dict(self.DECLARATION)),
            output="declared.strp")
        self.assertEqual(plain, declared)

    def test_two_builds_of_a_declared_manifest_are_byte_identical(self):
        doc = self.manifest_v2(representativeness=dict(self.DECLARATION))
        trace = self.trace(TRACE_A)
        first, prov1, _, _ = self.build([trace], weight="1", doc=doc, output="a.strp")
        second, prov2, _, _ = self.build([trace], weight="1", doc=doc, output="b.strp")
        self.assertEqual(first, second)
        self.assertEqual(prov1["manifest"], prov2["manifest"])
        self.assertEqual(prov1["source"].split(", traces sha256")[0],
                         prov2["source"].split(", traces sha256")[0])


class FirstPromptsManifestTest(unittest.TestCase):
    """Issue #578 (follow-up to PR #576), task 1, and the PR #576 review
    follow-up on line endings: the committed first prompts manifest is pinned
    so that editing it fails a test — its SHA-256 over the RAW working-tree
    bytes, exactly what the builder hashes for `manifest_sha256`, its four
    question ids with their lengths, and its loadability through the builder's
    own strict validation. The path-specific `.gitattributes` `eol=lf` rule
    (asserted below) keeps those raw bytes LF on every checkout, so the pinned
    digest is the committed blob's digest on any platform and a CRLF working
    copy fails here instead of silently recording a different sidecar digest."""

    MANIFEST_REL = os.path.join("openspec", "changes",
                                "build-expert-rankings-from-routing-traces",
                                "first-prompts-manifest.json")
    # SHA-256 of the raw file bytes (LF), i.e. the committed git blob
    MANIFEST_SHA256 = "35a12ff16e6c2fc8f065c7009a89b1fc51d1d160248ec351525e284bab345198"
    QUESTIONS = [("capital-france", 5), ("harbour-compiler-venus", 60),
                 ("proof-orchestra-glaciers", 60), ("market-enzymes-notebook", 66)]

    def test_the_committed_first_manifest_is_pinned_and_loads(self):
        path = os.path.join(REPO_ROOT, self.MANIFEST_REL)
        with open(path, "rb") as f:
            raw = f.read()
        # the raw bytes, exactly what builder.load_manifest hashes — no
        # normalization: a CRLF working copy must fail here, not silently
        # record a different sidecar manifest_sha256
        self.assertNotIn(b"\r\n", raw,
                         "the manifest must be LF in the working tree (the "
                         ".gitattributes eol=lf rule guarantees it on fresh "
                         "checkouts); re-checkout the file if your copy is CRLF")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.MANIFEST_SHA256)
        doc = json.loads(raw)
        self.assertEqual(doc["schema"], "magnetar:expert-prompts@2")
        self.assertEqual([(q["id"], q["length_tokens"]) for q in doc["questions"]],
                         self.QUESTIONS)
        self.assertEqual((doc["checkpoint"]["layers"],
                          doc["checkpoint"]["experts_per_layer"]), (48, 512))
        self.assertEqual(sorted(doc["representativeness"]),
                         ["basis", "distribution", "limitations"])
        # each trace hash is recorded together with its run and commit (issue #578 task 3)
        basis = doc["representativeness"]["basis"]
        for run, commit, digest in (
            ("48495499785", "be86ec90122afa7d9e1687b583839b5eb20a5131",
             "219835271055b094e1cdc30b2f452d0f2270c3f090fc34eeec245c375a50259f"),
            ("48512819431", "b9835cbae88d81b1342059bd78c5af959d02b93d",
             "bef1092e595072544baa3d317b8d47dd4c68fb4bff8b05c7ffe0d7a56d04e171"),
        ):
            self.assertIn(run, basis)
            self.assertIn(commit, basis)
            self.assertIn(digest, basis)
        # the tokenizer that produced length_tokens: the revision the runs' workflows
        # pin (qwen4exp-cuda.yml REVISION, checked against FIRST_SHA256), and the digests
        tokenizer = doc["tokenizer"]
        self.assertEqual(sorted(tokenizer), sorted(builder.TOKENIZER_FIELDS))
        self.assertEqual(tokenizer["repository"], "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF")
        self.assertEqual(tokenizer["revision"], "ed59f92082b1e93c0e96d60a8b11aab089b52f09")
        self.assertEqual(tokenizer["file"],
                         "IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf")
        self.assertEqual(tokenizer["file_sha256"],
                         "92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7")
        self.assertEqual(tokenizer["vocab_sha256"],
                         "5ee0f927bcaa4b9fe85c244776ae9487468e427f83e053fc81f2a186f14936a3")
        self.assertEqual(tokenizer["merges_sha256"],
                         "7e299304d9ad9dc312acdbcb1f6ccf0dce1256bf1aa986d651f13814dfd27e7b")
        # and the manifest loads through the builder's own strict validation
        loaded, _ = builder.load_manifest(path)
        self.assertEqual([q["id"] for q in loaded["questions"]],
                         [qid for qid, _ in self.QUESTIONS])

    def test_the_gitattributes_eol_rule_keeps_the_manifest_lf_on_every_checkout(self):
        # the builder hashes raw manifest bytes, so the file must be LF in
        # every working tree; the path-specific rule is what guarantees it
        # regardless of core.autocrlf
        with open(os.path.join(REPO_ROOT, ".gitattributes"), encoding="utf-8") as f:
            rules = f.read()
        manifest_rule = self.MANIFEST_REL.replace(os.sep, "/") + " text eol=lf"
        self.assertIn(manifest_rule, rules)


class TokenizerFieldTest(BuilderCase):
    """Issue #578 item 2: the @2 `tokenizer` object records the tokenizer name,
    repository and commit revision, and the digests of the GGUF file, vocabulary
    and merges that produced `length_tokens`. It is optional in @2, required
    whole when present, refused by @1, and each field is checked for shape."""

    def manifest_v2(self):
        return manifest_doc(schema="magnetar:expert-prompts@2")

    TOKENIZER = {
        "name": "GGUF-embedded byte-level BPE",
        "repository": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "revision": "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
        "file": "IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
        "file_sha256": "92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7",
        "vocab_sha256": "5ee0f927bcaa4b9fe85c244776ae9487468e427f83e053fc81f2a186f14936a3",
        "merges_sha256": "7e299304d9ad9dc312acdbcb1f6ccf0dce1256bf1aa986d651f13814dfd27e7b",
    }

    def test_v2_with_a_tokenizer_is_accepted_and_returned(self):
        doc = self.manifest_v2()
        doc["tokenizer"] = dict(self.TOKENIZER)
        loaded, _ = builder.load_manifest(self.manifest(doc))
        self.assertEqual(loaded["tokenizer"], self.TOKENIZER)

    def test_v2_without_a_tokenizer_is_accepted(self):
        loaded, _ = builder.load_manifest(self.manifest(self.manifest_v2()))
        self.assertNotIn("tokenizer", loaded)

    def test_v1_refuses_the_tokenizer_field(self):
        doc = manifest_doc()
        doc["tokenizer"] = dict(self.TOKENIZER)
        with self.assertRaises(builder.BuildError) as raised:
            builder.load_manifest(self.manifest(doc))
        self.assertIn("unknown field", str(raised.exception))
        self.assertIn("tokenizer", str(raised.exception))

    def test_a_tokenizer_missing_any_field_is_refused(self):
        for field in self.TOKENIZER:
            doc = self.manifest_v2()
            doc["tokenizer"] = {k: v for k, v in self.TOKENIZER.items() if k != field}
            with self.assertRaises(builder.BuildError, msg=field) as raised:
                builder.load_manifest(self.manifest(doc))
            self.assertIn(field, str(raised.exception))

    def test_malformed_tokenizer_fields_are_refused(self):
        for field, bad in (
            ("revision", "main"),
            ("revision", "ED59F92082B1E93C0E96D60A8B11AA089B52F09"),
            ("revision", "ed59f920"),
            ("file_sha256", "92cee27a"),
            ("vocab_sha256", "5" * 63 + "G"),
            ("merges_sha256", ""),
            ("name", ""),
            ("file", 7),
        ):
            doc = self.manifest_v2()
            doc["tokenizer"] = dict(self.TOKENIZER, **{field: bad})
            with self.assertRaises(builder.BuildError, msg=f"{field}={bad!r}"):
                builder.load_manifest(self.manifest(doc))
        doc = self.manifest_v2()
        doc["tokenizer"] = dict(self.TOKENIZER, extra="x")
        with self.assertRaises(builder.BuildError):
            builder.load_manifest(self.manifest(doc))
        doc = self.manifest_v2()
        doc["tokenizer"] = "none"
        with self.assertRaises(builder.BuildError):
            builder.load_manifest(self.manifest(doc))


class FilesystemAliasTest(BuilderCase):
    """Correction A regressions: symlink/hardlink aliases refused before any write."""

    def test_symlink_output_to_a_trace_is_refused_and_the_trace_is_unchanged(self):
        trace = self.trace(TRACE_A)
        link = os.path.join(self.dir, "link.strp")
        try:
            os.symlink(trace, link)
        except OSError as error:
            self.skipTest(f"this platform cannot create symlinks: {error}")
        before = read_bytes(trace)
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", link, "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("aliases an input", err)
        self.assertEqual(read_bytes(trace), before)

    def test_hardlink_output_to_a_trace_is_refused_and_the_trace_is_unchanged(self):
        trace = self.trace(TRACE_A)
        link = os.path.join(self.dir, "hard.strp")
        try:
            os.link(trace, link)
        except OSError as error:
            self.skipTest(f"this platform cannot create hardlinks: {error}")
        before = read_bytes(trace)
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", link, "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("aliases an input", err)
        self.assertEqual(read_bytes(trace), before)

    def test_hardlinked_output_and_sidecar_on_one_inode_are_refused_before_either_changes(self):
        trace = self.trace(TRACE_A)
        shared = write_file(self.dir, "shared.bin", b"original-shared-bytes")
        out = os.path.join(self.dir, "out.strp")
        side = os.path.join(self.dir, "side.json")
        try:
            os.link(shared, out)
            os.link(shared, side)
        except OSError as error:
            self.skipTest(f"this platform cannot create hardlinks: {error}")
        code, err = self.run_builder([trace, "--manifest", self.manifest(),
                                      "--output", out, "--sidecar", side,
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("name the same file", err)
        # refused before either output was opened: the shared inode is untouched
        self.assertEqual(read_bytes(shared), b"original-shared-bytes")
        self.assertEqual(read_bytes(out), b"original-shared-bytes")
        self.assertEqual(read_bytes(side), b"original-shared-bytes")


class PublicationTest(BuilderCase):
    """Task 1.4: a build that fails leaves the files that were there before.

    Failures are injected at these calls only: creating, writing and flushing
    each temporary file, and the two renames. Not injected: chmod (copymode),
    removing a temporary file during cleanup, and any call outside publish().
    A process killed between the renames is not undone: it leaves a pair that
    the sidecar's digest gives away (see the killed-process test).
    """

    def setUp(self):
        super().setUp()
        self.out = os.path.join(self.dir, "rank.strp")
        self.side = self.out + ".provenance.json"
        self.argv = [self.trace(TRACE_B), "--manifest", self.manifest(),
                     "--output", self.out, "--prompt-weight"]

    def files(self):
        return {name: read_bytes(os.path.join(self.dir, name))
                for name in os.listdir(self.dir)}

    def assert_published_pair(self):
        digest = json.loads(read_bytes(self.side))["strp_sha256"]
        self.assertEqual(digest, hashlib.sha256(read_bytes(self.out)).hexdigest())

    @contextlib.contextmanager
    def injected(self, step, call, error=OSError("injected")):
        """Makes call number `call` (from 1) of `step` raise `error`.

        Steps: "open" (creating a temporary file), "write" (writing its bytes;
        half of them reach the file before the error), "fsync" (flushing it)
        and "replace" (a rename). Yields a Counter of how often each step ran.
        """
        counts = collections.Counter()

        def hit(name):
            counts[name] += 1
            if name == step and counts[name] == call:
                raise error

        class Temporary:
            def __init__(self, f):
                self.f = f

            def __enter__(self):
                self.f.__enter__()
                return self

            def __exit__(self, *exc):
                return self.f.__exit__(*exc)

            def write(self, data):
                try:
                    hit("write")
                except BaseException:
                    self.f.write(data[: len(data) // 2])
                    raise
                return self.f.write(data)

            def flush(self):
                return self.f.flush()

            def fileno(self):
                return self.f.fileno()

        real_open, real_fsync, real_replace = open, os.fsync, os.replace

        def fake_open(path, mode="r", *args, **kwargs):
            if mode != "xb":
                return real_open(path, mode, *args, **kwargs)
            hit("open")
            return Temporary(real_open(path, mode, *args, **kwargs))

        def fake_fsync(fd):
            hit("fsync")
            return real_fsync(fd)

        def fake_replace(source, target):
            hit("replace")
            return real_replace(source, target)

        with mock.patch.object(builder, "open", fake_open, create=True), \
                mock.patch.object(os, "fsync", fake_fsync), \
                mock.patch.object(os, "replace", fake_replace):
            yield counts

    # Every step that can fail, in the order the publication runs them: the
    # three temporary files are created, written and flushed (the third copies
    # a sidecar already there), then the two renames.
    STEPS = [("open", 1), ("open", 2), ("open", 3),
             ("write", 1), ("write", 2), ("write", 3),
             ("fsync", 1), ("fsync", 2), ("fsync", 3),
             ("replace", 1), ("replace", 2)]

    def test_a_failed_step_leaves_the_previous_pair(self):
        self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        before = self.files()
        for error in (OSError("injected"), KeyboardInterrupt()):
            for step, call in self.STEPS:
                with self.subTest(step=(step, call), error=type(error).__name__):
                    with self.injected(step, call, error) as counts:
                        if isinstance(error, OSError):
                            code, err = self.run_builder(self.argv + ["0"])
                            self.assertEqual(code, 1)
                            self.assertIn("injected", err)
                        else:
                            with self.assertRaises(KeyboardInterrupt):
                                self.run_builder(self.argv + ["0"])
                    self.assertGreaterEqual(counts[step], call)
                    self.assertEqual(self.files(), before)
        self.assertEqual(self.run_builder(self.argv + ["0"])[0], 0)
        self.assertEqual(set(self.files()), set(before), "no temporary file is left")
        self.assertNotEqual(read_bytes(self.out), before["rank.strp"])
        self.assert_published_pair()

    def test_a_failed_step_of_a_first_build_leaves_no_output(self):
        before = self.files()
        for step, call in self.STEPS:
            if call == 3:
                continue  # No sidecar to copy.
            with self.subTest(step=(step, call)):
                with self.injected(step, call) as counts:
                    self.assertEqual(self.run_builder(self.argv + ["1"])[0], 1)
                self.assertGreaterEqual(counts[step], call)
                self.assertEqual(self.files(), before)

    def test_an_interruption_after_the_last_rename_keeps_the_new_pair(self):
        self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        before = self.files()
        real, calls = os.replace, []

        def replace(source, target):
            real(source, target)
            calls.append(target)
            if len(calls) == 2:
                raise KeyboardInterrupt

        with mock.patch.object(os, "replace", replace):
            with self.assertRaises(KeyboardInterrupt):
                self.run_builder(self.argv + ["0"])
        self.assertEqual(set(self.files()), set(before))
        self.assertNotEqual(read_bytes(self.out), before["rank.strp"])
        self.assert_published_pair()

    # Runs the builder in a child process that sends itself SIGKILL right after
    # its first rename: no handler and no cleanup runs, as after an OOM kill or
    # a power cut. Sending the signal from the child at that point is
    # deterministic, unlike a parent that kills it at a random moment.
    KILLED = """
import os, signal, sys
sys.path.insert(0, sys.argv[1])
import build_expert_ranking as builder
real = os.replace
def replace(source, target):
    real(source, target)
    os.kill(os.getpid(), signal.SIGKILL)
os.replace = replace
builder.main(sys.argv[2:])
"""

    @unittest.skipIf(os.name == "nt", "SIGKILL is POSIX-only")
    def test_a_process_killed_between_the_renames_leaves_a_pair_the_digest_gives_away(self):
        def kill(weight):
            killed = subprocess.run(
                [sys.executable, "-B", "-c", self.KILLED, TOOLS_DIR, *self.argv, weight])
            self.assertEqual(killed.returncode, -signal.SIGKILL)

        # A first build: the sidecar is in place, the STRP is not.
        kill("1")
        self.assertFalse(os.path.exists(self.out))
        self.assertTrue(os.path.exists(self.side))
        self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        self.assert_published_pair()

        # A rebuild: the new sidecar is in place with the previous STRP. The
        # digest does not match that STRP, and another build repairs the pair.
        previous = read_bytes(self.out)
        kill("0")
        self.assertEqual(read_bytes(self.out), previous)
        digest = json.loads(read_bytes(self.side))["strp_sha256"]
        self.assertNotEqual(digest, hashlib.sha256(previous).hexdigest())
        self.assertEqual(self.run_builder(self.argv + ["0"])[0], 0)
        self.assert_published_pair()

    def test_the_sidecar_is_in_place_before_the_strp_appears(self):
        real, seen = os.replace, []

        def replace(source, target):
            if target == os.path.realpath(self.out):
                digest = json.loads(read_bytes(self.side))["strp_sha256"]
                seen.append(digest == hashlib.sha256(read_bytes(source)).hexdigest())
            real(source, target)

        with mock.patch.object(os, "replace", replace):
            self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        self.assertEqual(seen, [True])
        self.assert_published_pair()

    def test_a_failed_undo_names_the_file_that_keeps_the_previous_sidecar(self):
        self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        before = self.files()
        real, calls = os.replace, []

        def replace(source, target):
            calls.append(target)
            if len(calls) >= 2:
                raise OSError(f"injected {len(calls)}")
            real(source, target)

        with mock.patch.object(os, "replace", replace):
            code, err = self.run_builder(self.argv + ["0"])
        self.assertEqual(code, 1)
        self.assertIn("injected 2", err)
        self.assertIn("injected 3", err)
        after = self.files()
        kept = set(after) - set(before)
        self.assertEqual(len(kept), 1)
        self.assertIn(next(iter(kept)), err)
        self.assertEqual(after[next(iter(kept))], before["rank.strp.provenance.json"])
        self.assertEqual(after["rank.strp"], before["rank.strp"])

    def test_an_output_that_is_not_a_regular_file_is_refused(self):
        os.mkdir(self.side)
        before = os.listdir(self.dir)
        code, err = self.run_builder(self.argv + ["1"])
        self.assertEqual(code, 1)
        self.assertIn("not a regular file", err)
        self.assertEqual(os.listdir(self.dir), before)

    @unittest.skipIf(os.name == "nt", "POSIX links and permissions")
    def test_a_link_is_followed_and_permissions_are_kept(self):
        target = write_file(self.dir, "target.strp", b"previous")
        os.chmod(target, 0o640)
        os.symlink(target, self.out)
        self.assertEqual(self.run_builder(self.argv + ["1"])[0], 0)
        self.assertTrue(os.path.islink(self.out))
        self.assertEqual(os.stat(target).st_mode & 0o777, 0o640)
        self.assert_published_pair()


class StrpHeaderSlotsTest(BuilderCase):
    """Correction B regressions: the header slots field is derived, not manifest metadata."""

    def test_manifest_without_slots_is_accepted_and_header_slots_is_derived(self):
        # shape 3x5: any former independent slots value would differ from 15
        doc = manifest_doc()
        doc["checkpoint"]["layers"] = 3
        doc["checkpoint"]["experts_per_layer"] = 5
        trace = self.trace(TRACE_A)
        strp, provenance, _, _ = self.build([trace], weight="1", doc=doc)
        magic, version, layers, experts, slots, n = struct.unpack_from("<4s5I", strp, 0)
        self.assertEqual((magic, version), (b"STRP", 1))
        self.assertEqual((layers, experts), (3, 5))
        self.assertEqual(slots, 15)  # derived layers*experts at header offset 16
        self.assertEqual(slots, layers * experts)
        self.assertEqual(provenance["strp_slots"], 15)
        self.assertNotIn("slots", provenance["shape"])
        self.assertNotIn("slots", provenance["manifest"]["checkpoint"])

    def test_checkpoint_slots_is_refused_as_an_unknown_field(self):
        doc = manifest_doc()
        doc["checkpoint"]["slots"] = 8
        path = self.manifest(doc)
        with self.assertRaises(builder.BuildError) as raised:
            builder.load_manifest(path)
        self.assertIn("unknown field", str(raised.exception))
        self.assertIn("slots", str(raised.exception))

    def test_layers_times_experts_above_uint32_is_refused_before_allocation(self):
        doc = manifest_doc()
        doc["checkpoint"]["layers"] = 65536
        doc["checkpoint"]["experts_per_layer"] = 65536
        path = self.manifest(doc)
        with self.assertRaises(builder.BuildError) as raised:
            builder.load_manifest(path)
        self.assertIn("exceeds the uint32", str(raised.exception))
        # through the CLI: a clean failure and no output file created
        trace = self.trace(TRACE_A)
        out = os.path.join(self.dir, "overflow.strp")
        code, err = self.run_builder([trace, "--manifest", path, "--output", out,
                                      "--prompt-weight", "1"])
        self.assertEqual(code, 1)
        self.assertIn("exceeds the uint32", err)
        self.assertFalse(os.path.exists(out))


class WeightValidationTest(unittest.TestCase):
    def test_out_of_range_and_malformed_weights_are_refused(self):
        for text in ("2", "-1/2", "1.5", "abc", "1/0", ""):
            with self.assertRaises(builder.BuildError, msg=text):
                builder.parse_prompt_weight(text)

    def test_boundary_and_exact_weights_are_accepted(self):
        self.assertEqual(builder.parse_prompt_weight("0"), Fraction(0))
        self.assertEqual(builder.parse_prompt_weight("1"), Fraction(1))
        self.assertEqual(builder.parse_prompt_weight("0.5"), Fraction(1, 2))
        self.assertEqual(builder.parse_prompt_weight("1/2"), Fraction(1, 2))
        self.assertEqual(builder.parse_prompt_weight(" 0.25 "), Fraction(1, 4))

    def test_prompt_weight_is_required_by_the_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = write_file(directory, "t.txt", TRACE_A)
            manifest = write_file(directory, "m.json", json.dumps(manifest_doc()))
            with self.assertRaises(SystemExit) as raised:
                with contextlib.redirect_stderr(io.StringIO()):
                    builder.main([trace, "--manifest", manifest,
                                  "--output", os.path.join(directory, "o.strp")])
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
