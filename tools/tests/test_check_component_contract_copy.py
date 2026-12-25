"""Tests for the download in tools/check_component_contract_copy.py.

Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tools/tests -p "test_*.py" -v
"""
import contextlib
import http.client
import io
import os
import sys
import unittest
import urllib.error
from unittest import mock

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
sys.path.insert(0, TOOLS_DIR)

import check_component_contract_copy as check  # noqa: E402


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "scripted", None, None)


class TruncatedBody(io.BytesIO):
    """A response whose body is cut short while it is read."""

    def read(self, *args):
        raise http.client.IncompleteRead(b"part")


class DownloadTest(unittest.TestCase):
    def run_check(self, responses):
        """The exit code, the output and how many downloads were tried when the
        server answers with `responses` in turn. `self.sleeps` is how many
        pauses were taken."""
        output = io.StringIO()
        here = os.getcwd()
        os.chdir(REPO_ROOT)
        try:
            with (
                mock.patch.object(sys, "argv", ["check"]),
                mock.patch("time.sleep") as sleep,
                mock.patch("urllib.request.urlopen", side_effect=responses) as urlopen,
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(output),
            ):
                code = check.main()
        finally:
            os.chdir(here)
        self.sleeps = sleep.call_count
        return code, output.getvalue(), urlopen.call_count

    def contract(self):
        with open(os.path.join(REPO_ROOT, check.RUNTIME_FILE), "rb") as file:
            return io.BytesIO(file.read())

    def test_a_busy_server_is_tried_again(self):
        code, output, tries = self.run_check(
            [http_error(503), urllib.error.URLError("reset"), self.contract()]
        )
        self.assertEqual((code, tries), (0, 3), output)

    def test_a_server_that_stays_busy_fails_without_blaming_the_version(self):
        code, output, tries = self.run_check([http_error(503)] * 9)
        self.assertEqual((code, tries), (1, 4), output)
        self.assertIn("Nothing was compared", output)
        self.assertNotIn("Release the version", output)

    def test_a_missing_version_fails_at_once(self):
        code, output, tries = self.run_check([http_error(404)])
        self.assertEqual((code, tries), (1, 1), output)
        self.assertIn("Release the version", output)

    def test_an_unauthorised_or_forbidden_download_fails_at_once(self):
        for code in (401, 403):
            with self.subTest(code=code):
                result, output, tries = self.run_check([http_error(code)])
                self.assertEqual((result, tries, self.sleeps), (1, 1, 0), output)
                self.assertIn("Nothing was compared", output)

    def test_a_body_cut_short_is_tried_again(self):
        code, output, tries = self.run_check([TruncatedBody(b"part"), self.contract()])
        self.assertEqual((code, tries, self.sleeps), (0, 2, 1), output)

    def test_a_bad_status_line_is_tried_again(self):
        code, output, tries = self.run_check(
            [http.client.BadStatusLine("garbage"), self.contract()]
        )
        self.assertEqual((code, tries, self.sleeps), (0, 2, 1), output)

    def test_a_body_that_stays_cut_short_fails_after_the_pauses(self):
        code, output, tries = self.run_check([TruncatedBody(b"part") for _ in range(4)])
        self.assertEqual((code, tries, self.sleeps), (1, 4, 3), output)
        self.assertIn("Nothing was compared", output)

    def test_a_bad_status_line_that_stays_fails_after_the_pauses(self):
        code, output, tries = self.run_check([http.client.BadStatusLine("garbage")] * 4)
        self.assertEqual((code, tries, self.sleeps), (1, 4, 3), output)
        self.assertIn("Nothing was compared", output)

    def test_another_file_fails(self):
        code, output, tries = self.run_check([io.BytesIO(b"package other;")])
        self.assertEqual((code, tries), (1, 1), output)
        self.assertIn("differs", output)


if __name__ == "__main__":
    unittest.main()
