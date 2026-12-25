import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CommunityFilesTests(unittest.TestCase):
    def test_security_policy_uses_private_reporting_and_no_address(self):
        text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("security/advisories/new", text)
        self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.\w+", text))

    def test_security_policy_says_what_the_loopback_refusal_does_not_cover(self):
        text = re.sub(r"\s+", " ", (ROOT / "SECURITY.md").read_text(encoding="utf-8"))   # lines wrap
        self.assertNotIn("Only `redlite serve --qwen4 --native` refuses", text)   # service install refuses too
        for part in ("Do not open a public issue", "`redlite serve --qwen4 --native` refuses a non-loopback `--host`",
                     "`redlite service install`", "`--host` passed after `--engine-args`", "`/v1/health`",
                     "The other `redlite serve` modes do not refuse", "not a sandbox"):
            self.assertIn(part, text)

    def test_hardware_report_form_requires_the_six_things(self):
        form = (ROOT / ".github/ISSUE_TEMPLATE/hardware-report.yml").read_text(encoding="utf-8")
        fields = {m.group(1): part for part in form.split("\n  - type: ")
                  for m in [re.search(r"\n    id: (\w+)", part)] if m}
        for name in ("mac_model", "memory", "macos", "model_file", "command", "numbers"):
            self.assertIn("required: true", fields[name], name)

    def test_notice_lists_the_copied_iq2_xxs_grid(self):
        self.assertIn("IQ2_XXS", (ROOT / "NOTICE.md").read_text(encoding="utf-8"))

    def test_contributing_states_the_build_and_the_honesty_rule(self):
        text = re.sub(r"\s+", " ", (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8"))   # lines wrap
        for part in ("make test", "scripts/dev/local_ci.sh", "tested without a model", "hardware-report.yml",
                     "No new dependency", "One topic per pull request", "No claim for a machine it did not run on"):
            self.assertIn(part, text)
