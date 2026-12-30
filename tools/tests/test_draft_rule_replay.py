"""Tests of tools/draft_rule_replay.py."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from draft_rule_replay import RULES, guesses, main, replay, speed  # noqa: E402

RECORDED = ROOT / "openspec/changes/verify-speculative-and-mtp-generation/answers-that-chose-the-draft-rule.jsonl"


class DraftRuleReplay(unittest.TestCase):
    def test_guesses_follow_the_latest_occurrence_of_the_longest_run(self):
        history = [1, 2, 3, 7, 9, 2, 3, 8, 1, 2, 3]
        self.assertEqual(guesses(history, 2, 1, 3), [7, 9])
        self.assertEqual(guesses(history, 2, 1, 2), [8, 1])
        self.assertEqual(guesses([1, 2, 3, 9, 2, 3], 4, 3, 3), [], "only two tokens repeat")
        self.assertEqual(guesses([5], 4, 1, 3), [])

    def test_a_pass_gives_its_right_guesses_and_the_token_after_them(self):
        prompt = [1, 2, 3, 4, 5, 6]
        # A step, a pass that is right up to its third guess, then a step.
        plain, passes, right = replay(prompt, [2, 3, 4, 5, 9, 9], 4, (1, 3))
        self.assertEqual((passes, right), ([4], 3))
        self.assertEqual(plain + sum([right, len(passes)]) + 1, 6)

    def test_no_guess_costs_nothing(self):
        record = {"prompt": [1, 2, 3], "answer": [4, 5, 6, 7]}
        self.assertEqual(speed(record, 4, (3, 3), (1.52, 0.2), 400), 1.0)

    def test_it_finds_the_counts_that_the_runtime_reported(self):
        """Guessed and right for greedy answers of 150 tokens (run 52841951763 for the first two)."""
        reported = {
            "code": {2: (104, 88), 4: (132, 107), 7: (160, 116)},
            "json": {2: (76, 38), 4: (95, 43), 7: (93, 33)},
            "prose": {2: (13, 9), 4: (17, 10), 7: (24, 11)},
        }
        records = [json.loads(line) for line in RECORDED.read_text().splitlines()]
        for record in records:
            if record["seed"] == 0 and record["name"] in reported:
                for most, counts in reported.pop(record["name"]).items():
                    _, passes, right = replay(record["prompt"], record["answer"][:150], most, RULES["3"])
                    self.assertEqual((sum(passes), right), counts, (record["name"], most))
        self.assertEqual(reported, {})

    def test_the_table_has_a_line_for_each_rule(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            main([str(RECORDED), "--max-tokens", "20", "--costs", "1:0"])
        lines = [line for line in printed.getvalue().splitlines() if line.startswith("| 1.0 +")]
        self.assertEqual(len(lines), 2 * len(RULES))


if __name__ == "__main__":
    unittest.main()
