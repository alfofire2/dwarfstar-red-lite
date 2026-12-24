"""dev88: the properties of the workflow files that other tools and the release rules rely on (read as text)."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


class CiWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.text = (WORKFLOWS / "ci.yml").read_text()

    def test_pushes_only_on_main_and_main_runs_are_not_cancelled(self):
        self.assertIn("  push:\n    branches: [main]\n  pull_request:\n", self.text)
        self.assertIn("github.ref == 'refs/heads/main' && github.sha || github.ref", self.text)
        self.assertIn("cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}", self.text)

    def test_both_jobs_install_the_test_packages(self):
        self.assertEqual(self.text.count("ruff markdown-it-py==3.0.0 jinja2"), 2)
        self.assertIn("skipped '(jinja2|markdown-it-py) not installed'", self.text)

    def test_the_release_script_finds_the_jobs(self):
        self.assertIn("    name: Linux / ", self.text)
        self.assertIn("    name: macOS / ", self.text)

    def test_runner_input_and_packaging(self):
        self.assertIn("runs-on: ${{ inputs.macos_runner || 'macos-latest' }}", self.text)
        self.assertIn("if: github.ref == 'refs/heads/main' || github.event_name == 'workflow_dispatch'", self.text)
        self.assertIn("scripts/package_release.sh", self.text)


if __name__ == "__main__":
    unittest.main()
