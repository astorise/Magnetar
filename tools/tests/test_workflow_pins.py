"""The workflows run nothing fetched without a fixed version and checksum.

rustup comes from tools/install-rustup.sh, which checks it against its SHA-256,
and a container image is named with its digest: a tag can be moved.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted([*ROOT.glob(".github/workflows/*.yml"), *ROOT.glob("tools/*.sh")])
# `image: name` of a container or its short form `container: name`, with a tag
# or none; and the `default: name:tag` of an image input. An expression is not
# a name: the input it reads has its own default.
IMAGE = re.compile(
    r"^\s*(?:-\s+)?(?:(?:image|container):[ \t]*[\"']?([\w.-][^\s\"']*)"
    r"|default:[ \t]*[\"']?((?:[\w.-]+/)*[\w.-]*[a-z][\w.-]*:[^\s\"']+))",
    re.M,
)
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")
SHELL = r"(?:\S*/)?(?:ba|da|z|k)?sh\b"
# `curl ... | sh`, then `sh -c "$(curl ...)"`, `bash <(curl ...)`,
# `eval "$(curl ...)"` and `source <(curl ...)`.
RUNS_A_DOWNLOAD = re.compile(
    r"\b(?:curl|wget)\b[^\n]*\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:env\s+)?" + SHELL
    + r"|(?:^|[\s;&|(])(?:" + SHELL + r"|eval|source|\.)\s[^\n;|]*(?:\$\(|<\(|`)\s*(?:curl|wget)\b",
    re.M,
)


def images_of(text):
    return [named or default for named, default in IMAGE.findall(text)]


def bare_images(text):
    return [image for image in images_of(text) if not DIGEST.search(image)]


class WorkflowPins(unittest.TestCase):
    def test_every_image_has_a_digest_and_they_agree(self):
        images = set()
        for file in FILES:
            text = file.read_text()
            self.assertEqual(bare_images(text), [], file.name)
            images.update(images_of(text))
        cuda = {image for image in images if image.startswith("nvidia/cuda:")}
        self.assertEqual(len(cuda), 1, "the GPU jobs run in one image")

    def test_no_download_is_run_by_a_shell(self):
        for file in FILES:
            joined = file.read_text().replace("\\\n", " ")
            self.assertEqual(RUNS_A_DOWNLOAD.findall(joined), [], file.name)

    def test_the_checks_see_what_they_forbid(self):
        for line, image in [
            ("      image: nvidia/cuda:13.5.1-devel", "nvidia/cuda:13.5.1-devel"),
            ("      image: ubuntu:24.04", "ubuntu:24.04"),
            ("      image: 'ubuntu'", "ubuntu"),
            ("    container: ubuntu:24.04", "ubuntu:24.04"),
            ("        default: ubuntu:24.04", "ubuntu:24.04"),
            ("        default: ghcr.io/a/b:1", "ghcr.io/a/b:1"),
        ]:
            self.assertEqual(bare_images(line + "\n"), [image], line)
        for script in [
            "curl -sSf https://sh.rustup.rs | sh -s -- -y",
            "curl -sSf https://a.example |\n  sudo -E bash -",
            "wget -qO- https://a.example | /bin/bash",
            'sh -c "$(curl -fsSL https://a.example)"',
            '/bin/bash -c "$(wget -qO- https://a.example)"',
            "bash <(curl -s https://a.example)",
            'eval "$(curl -s https://a.example)"',
            "source <(curl -s https://a.example)",
        ]:
            self.assertTrue(RUNS_A_DOWNLOAD.search(script), script)

    def test_the_checks_leave_the_rest_alone(self):
        for line in [
            "    container:",
            "      image: ${{ inputs.gpu-container-image }}",
            "      image: ubuntu@sha256:" + "0" * 64,
            "        default: 600x48,4096x8",
            '        default: ""',
        ]:
            self.assertEqual(bare_images(line + "\n"), [], line)
        for script in [
            "curl -fsSL https://a.example -o file.sh",
            "curl -s https://a.example | sha256sum",
            'version="$(curl -s https://a.example)"',
            'tools/check.sh "$(curl -s https://a.example)"',
        ]:
            self.assertFalse(RUNS_A_DOWNLOAD.search(script), script)


if __name__ == "__main__":
    unittest.main()
