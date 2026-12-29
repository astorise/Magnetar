"""A job of a GPU runner starts without what an earlier job left.

The runner's volume, with its temporary directory, outlives the job: what a job
uploads from that directory, or clones into it, a removal of that directory must
come before the first step that uses it. Otherwise it uploads another run's
reports as its own, or fails on a file that exists. The test checks that order
only, not that the removal is the step right after `actions/checkout`.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted(ROOT.glob(".github/workflows/*.yml"))
JOB = re.compile(r"^  ([\w-]+):[ \t]*\n((?:(?:    .*|[ \t]*|  #.*)\n)+)", re.M)
UPLOADED = re.compile(
    r"^\s+(?:path:\s*)?(?:\$\{\{ runner\.temp \}\}|\$RUNNER_TEMP|\"\$RUNNER_TEMP\")/([\w.-]+)(?:/[\w./-]*)?\s*$",
    re.M,
)
CLONED = re.compile(r"\bgit (?:clone|init)\b[^\n]*\"\$RUNNER_TEMP/([\w.-]+)\"")
# A removal is a line of `rm -rf` on quoted $RUNNER_TEMP paths: as a single-line
# `run:`, or as one line of a multi-line `run: |` block.
REMOVED = re.compile(r"^[ \t]*(?:run: )?rm -rf ((?:\"\$RUNNER_TEMP/[\w.-]+\" ?)+)[ \t]*$", re.M)


def first_use(job, directory):
    """Where a step first uses `directory` under $RUNNER_TEMP, or None.

    The name must end at the path's end, so `strata` does not match `strata-data`.
    """
    use = re.compile(
        r"(?:\$RUNNER_TEMP|runner\.temp \}\}|\"\$RUNNER_TEMP\")/" + re.escape(directory) + r"(?![\w.-])"
    )
    match = use.search(job)
    return match.start() if match else None


def leftovers(workflow):
    """The directories a GPU job of `workflow` uses without removing them first."""
    found = []
    for name, job in JOB.findall(workflow[workflow.index("\njobs:") + 1 :] + "\n"):
        if "runs-on: arc-gpu" not in job:
            continue
        for directory in sorted({*UPLOADED.findall(job), *CLONED.findall(job)}):
            removal = next(
                (
                    m.start()
                    for m in REMOVED.finditer(job)
                    if f'"$RUNNER_TEMP/{directory}"' in m[1]
                ),
                None,
            )
            use = first_use(job, directory)
            if use is not None and (removal is None or removal > use):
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

    def test_an_upload_from_a_nested_path_is_found(self):
        job = (
            "\njobs:\n  real:\n    runs-on: arc-gpu-magnetar\n    steps:\n"
            '      - run: git clone url "$RUNNER_TEMP/engine"\n'
            "      - uses: actions/upload-artifact\n        with:\n"
            "          path: ${{ runner.temp }}/reports/sub/\n"
        )
        self.assertEqual(leftovers(job), [("real", "engine"), ("real", "reports")])

    def test_an_upload_written_with_runner_temp_is_found(self):
        job = (
            "\njobs:\n  real:\n    runs-on: arc-gpu-magnetar\n    steps:\n"
            '      - run: git clone url "$RUNNER_TEMP/engine"\n'
            "      - uses: actions/upload-artifact\n        with:\n"
            "          path: $RUNNER_TEMP/reports\n"
        )
        self.assertEqual(leftovers(job), [("real", "engine"), ("real", "reports")])

    def test_a_removal_in_a_multi_line_run_block_counts(self):
        job = (
            "\njobs:\n  real:\n    runs-on: arc-gpu-magnetar\n    steps:\n"
            "      - name: x\n        run: |\n          set -eu\n"
            '          rm -rf "$RUNNER_TEMP/reports" "$RUNNER_TEMP/engine"\n'
            '      - run: git clone url "$RUNNER_TEMP/engine"\n'
            "      - uses: actions/upload-artifact\n        with:\n"
            "          path: ${{ runner.temp }}/reports\n"
        )
        self.assertEqual(leftovers(job), [])

    def test_a_use_of_strata_data_is_not_a_use_of_strata(self):
        job = (
            "\njobs:\n  real:\n    runs-on: arc-gpu-magnetar\n    steps:\n"
            '      - run: cp a "$RUNNER_TEMP/strata-data/a"\n'
            '      - name: x\n        run: rm -rf "$RUNNER_TEMP/strata"\n'
            '      - run: git clone url "$RUNNER_TEMP/strata"\n'
        )
        self.assertEqual(leftovers(job), [])


if __name__ == "__main__":
    unittest.main()
