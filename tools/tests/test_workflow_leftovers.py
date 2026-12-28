"""A job of a GPU runner starts without what an earlier job left.

The runner's volume, with its temporary directory, outlives the job: what a job
uploads from that directory, or clones into it, it removes first. Otherwise it
uploads another run's reports as its own, or fails on a file that exists.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted(ROOT.glob(".github/workflows/*.yml"))
JOB = re.compile(r"^  ([\w-]+):[ \t]*\n((?:(?:    .*|[ \t]*|  #.*)\n)+)", re.M)
UPLOADED = re.compile(r"^\s+(?:path:\s*)?\$\{\{ runner\.temp \}\}/([\w.-]+)/?\s*$", re.M)
CLONED = re.compile(r"\bgit (?:clone|init)\b[^\n]*\"\$RUNNER_TEMP/([\w.-]+)\"")
REMOVED = re.compile(r"^        run: rm -rf ((?:\"\$RUNNER_TEMP/[\w.-]+\" ?)+)$", re.M)


def leftovers(workflow):
    """The directories a GPU job of `workflow` uses without removing them first."""
    found = []
    for name, job in JOB.findall(workflow[workflow.index("\njobs:") + 1 :] + "\n"):
        if "runs-on: arc-gpu" not in job:
            continue
        for directory in sorted({*UPLOADED.findall(job), *CLONED.findall(job)}):
            removal = next(
                (m.start() for m in REMOVED.finditer(job) if f'/{directory}"' in m[1]), None
            )
            uses = [job.find(f"$RUNNER_TEMP/{directory}"), job.find(f"runner.temp }}}}/{directory}")]
            uses += [job.find(f'"$RUNNER_TEMP"/{directory}')]
            if removal is None or removal > min(use for use in uses if use >= 0):
                found.append((name, directory))
    return found


class WorkflowLeftovers(unittest.TestCase):
    def test_gpu_jobs_remove_what_they_reuse(self):
        seen = {}
        for path in WORKFLOWS:
            text = path.read_text()
            self.assertEqual(leftovers(text), [], path.name)
            seen[path.name] = len(REMOVED.findall(text))
        self.assertGreaterEqual(seen["gpu-runner-smoke.yml"], 1)

    def test_a_job_that_keeps_leftovers_is_found(self):
        job = (
            "\njobs:\n  real:\n    runs-on: arc-gpu-magnetar\n    steps:\n{}"
            '      - run: git clone url "$RUNNER_TEMP/engine"\n'
            "      - uses: actions/upload-artifact\n        with:\n"
            "          path: ${{{{ runner.temp }}}}/reports\n"
        )
        clean = '      - name: x\n        run: rm -rf "$RUNNER_TEMP/reports" "$RUNNER_TEMP/engine"\n'
        self.assertEqual(leftovers(job.format("")), [("real", "engine"), ("real", "reports")])
        self.assertEqual(leftovers(job.format(clean)), [])
        self.assertEqual(leftovers(job.format("").replace("arc-gpu-magnetar", "ubuntu-latest")), [])


if __name__ == "__main__":
    unittest.main()
