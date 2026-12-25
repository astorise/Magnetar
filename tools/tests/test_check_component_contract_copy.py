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


class DownloadTest(unittest.TestCase):
    def run_check(self, responses):
        """The exit code, the output and how many downloads were tried when the
        server answers with `responses` in turn."""
        output = io.StringIO()
        here = os.getcwd()
        os.chdir(REPO_ROOT)
        try:
            with (
                mock.patch.object(sys, "argv", ["check"]),
                mock.patch("time.sleep"),
                mock.patch("urllib.request.urlopen", side_effect=responses) as urlopen,
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(output),
            ):
                code = check.main()
        finally:
            os.chdir(here)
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

    def test_an_unauthorized_server_fails_at_once(self):
        for status in (401, 403):
            with self.subTest(status=status):
                code, output, tries = self.run_check([http_error(status)])
                self.assertEqual((code, tries), (1, 1), output)
                self.assertIn("Nothing was compared", output)
                self.assertNotIn("Release the version", output)

    def test_a_truncated_answer_is_tried_again(self):
        code, output, tries = self.run_check(
            [http.client.IncompleteRead(b"partial"), self.contract()]
        )
        self.assertEqual((code, tries), (0, 2), output)

    def test_a_garbled_status_line_is_tried_again(self):
        code, output, tries = self.run_check(
            [http.client.BadStatusLine("garbage"), self.contract()]
        )
        self.assertEqual((code, tries), (0, 2), output)

    def test_a_server_that_stays_truncated_fails_without_blaming_the_version(self):
        code, output, tries = self.run_check([http.client.IncompleteRead(b"")] * 9)
        self.assertEqual((code, tries), (1, 4), output)
        self.assertIn("Nothing was compared", output)
        self.assertNotIn("Release the version", output)

    def test_another_file_fails(self):
        code, output, tries = self.run_check([io.BytesIO(b"package other;")])
        self.assertEqual((code, tries), (1, 1), output)
        self.assertIn("differs", output)


if __name__ == "__main__":
    unittest.main()
