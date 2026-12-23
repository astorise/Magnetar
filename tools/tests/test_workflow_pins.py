"""The workflows run nothing fetched without a fixed version and checksum.

rustup comes from .github/actions/install-rustup, which checks it against its
SHA-256, and a container image is named with its digest: a tag can be moved.
"""
import re
import unittest
from pathlib import Path

GITHUB = Path(__file__).resolve().parents[2] / ".github"
FILES = sorted([*GITHUB.glob("workflows/*.yml"), *GITHUB.glob("actions/*/action.yml")])
# `image: name` of a container, or the `default: name` of an image input.
IMAGE = re.compile(r"^\s*(?:image|default):\s*[\"']?([\w.-]+/[\w./-]+:[^\s\"']+)", re.M)
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")
PIPED_TO_A_SHELL = re.compile(r"\b(?:curl|wget)\b[^\n]*\|\s*(?:sudo\s+)?(?:ba)?sh\b")


def bare_images(text):
    return [image for image in IMAGE.findall(text) if not DIGEST.search(image)]


class WorkflowPins(unittest.TestCase):
    def test_every_image_has_a_digest_and_they_agree(self):
        images = set()
        for file in FILES:
            text = file.read_text()
            self.assertEqual(bare_images(text), [], file.name)
            images.update(IMAGE.findall(text))
        cuda = {image for image in images if image.startswith("nvidia/cuda:")}
        self.assertEqual(len(cuda), 1, "the GPU jobs run in one image")

    def test_no_download_is_piped_to_a_shell(self):
        for file in FILES:
            joined = file.read_text().replace("\\\n", " ")
            self.assertEqual(PIPED_TO_A_SHELL.findall(joined), [], file.name)

    def test_the_checks_see_what_they_forbid(self):
        self.assertEqual(bare_images("  image: nvidia/cuda:13.5.1-devel\n"), ["nvidia/cuda:13.5.1-devel"])
        self.assertTrue(PIPED_TO_A_SHELL.search("curl -sSf https://sh.rustup.rs | sh -s -- -y"))


if __name__ == "__main__":
    unittest.main()
