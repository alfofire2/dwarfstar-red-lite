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
        # the guard greps for these reasons: a reworded one would stop it without a word
        for name, reason in (("test_native_server_tools.py", "jinja2"), ("test_native_server_qwen4.py", "jinja2"),
                             ("test_site.py", "markdown-it-py")):
            self.assertIn(f'"{reason} not installed"', (ROOT / "tests" / name).read_text(), name)

    def test_the_release_script_finds_the_jobs(self):
        self.assertIn("    name: Linux / ", self.text)
        self.assertIn("    name: macOS / ", self.text)

    def test_runner_input_and_packaging(self):
        self.assertIn("runs-on: ${{ inputs.macos_runner || 'macos-latest' }}", self.text)
        self.assertIn("if: github.ref == 'refs/heads/main' || github.event_name == 'workflow_dispatch'", self.text)
        self.assertIn("scripts/package_release.sh", self.text)


class BottleWorkflowTests(unittest.TestCase):
    def test_only_a_dispatch_starts_it_and_the_default_is_a_dry_run(self):
        text = (WORKFLOWS / "bottle.yml").read_text()
        head = text.split("\njobs:")[0]
        self.assertIn("on:\n  workflow_dispatch:\n", head)
        for trigger in ("push:", "pull_request:", "schedule:", "release:"):
            self.assertNotIn(trigger, head)
        self.assertRegex(head, r"dry_run:(\n        .*)*?\n        default: true\n")
        self.assertIn("if: ${{ inputs.dry_run == false }}", text)
        self.assertNotIn("github.event.inputs", text)
        self.assertIn("--latest=false", text)
        self.assertEqual(text.count("contents: write"), 1)
        # a release cannot be taken back: only after every pour, only from main, and the pour must have poured
        self.assertIn("needs: [build, pour]", text)
        self.assertIn('[[ "$GITHUB_REF" == refs/heads/main ]] ||', text)
        self.assertIn('grep -q "Pouring redlite" install.log', text)


if __name__ == "__main__":
    unittest.main()
