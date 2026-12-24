"""The public pages (README, site, the guides under docs/): no stale claim, no command that does not parse."""
import contextlib
import importlib.util
import io
import json
import re
import shlex
import unittest
from pathlib import Path

from redlite.cli import build_parser
from redlite.model_catalog import resolve_variant

ROOT = Path(__file__).resolve().parents[1]
# the docs/ pages from INSTALL on appear with the README split; a missing file is skipped
PUBLIC = ("README.md", "site/index.html", "docs/FINDINGS.md", "docs/MEMORY.md", "docs/INSTALL.md",
          "docs/USAGE.md", "docs/CODING_AGENTS.md", "docs/QWEN4.md", "docs/PERFORMANCE_RECORDS.md",
          "docs/CORRECTNESS.md", "docs/LAUNCHER.md", "docs/DEVELOPMENT.md", "docs/DS4_ADAPTATION.md")
STALE = (
    "this one model", "one model family", "another model, Qwen3-Next", "on every change", "MTP (48 GiB Macs)",
    "is a stronger coding agent",
    "LM Studio and MLX", "only one measured here", "The `24gb` alias selects the IQ2_XXS build",
    "download [24gb|balanced|quality]", "Never tried:** 16 GiB", "nobody has tried it",
    "Nothing has been measured on a 16 GiB Mac", "49 checks", "**Two files.**",
    "only run on Apple M4 chips so far", "All share one engine state", "blob/main/CLAUDE.md",
    "30 GB of memory", "51 such checks", "rose to 46–53", "llama.cpp itself runs out of GPU memory",
    "now starts at 2048 context", "until native Metal expert streaming is", "Each change is checked",
)
_spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "dev" / "build_site.py")
build_site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_site)      # markdown-it is imported inside its main() only


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def flat(name):
    return re.sub(r"\s+", " ", read(name))


def public_pages():
    return [p for p in PUBLIC if (ROOT / p).is_file()]


def documented_commands():
    for page in public_pages():
        # pair every fence, then pick the language: a regex for shell openers only takes the closing fence of a
        # ```text block for an opener and skips the block after it
        for lang, block in re.findall(r"^```(\w*)[^\n]*\n(.*?)^```", read(page), re.M | re.S):
            if lang not in ("", "bash", "sh"):
                continue
            for line in block.replace("\\\n", " ").split("\n"):
                for part in re.split(r"&&|;|\|", line.split(" #")[0]):
                    m = re.match(r"^(?:[A-Z_]+=\S+ +)*(?:sudo +)?(?:\./bin/)?redlite +(.*)$", part.strip())
                    if m:
                        yield page, m.group(1)


class PublicTextTests(unittest.TestCase):
    def test_stale_claims_are_gone(self):
        self.assertEqual([f"{p}: {s}" for p in public_pages() for s in STALE if s in flat(p)], [])

    def test_structured_data_parses(self):
        blocks = re.findall(r'<script type="application/ld\+json">(.*?)</script>', read("site/index.html"), re.S)
        self.assertEqual(len(blocks), 2)
        for block in blocks:
            json.loads(block)

    def test_readme_keeps_the_nav_anchors(self):
        text = re.sub(r"^```.*?^```", "", read("README.md"), flags=re.M | re.S)
        seen = {}
        anchors = {build_site.slug(h, seen) for h in re.findall(r"^#{1,4} +(.+)$", text, re.M)}
        self.assertLessEqual({"install", "measured-performance", "limits", "faq", "problems"}, anchors)

    def test_every_documented_redlite_command_parses(self):
        commands = list(documented_commands())
        self.assertGreater(len(commands), 30)   # 32 on the three Markdown pages at ee851cb
        for page, args in commands:
            with self.subTest(page=page, args=args), contextlib.redirect_stderr(io.StringIO()):
                ns = build_parser().parse_args(shlex.split(args, comments=True))
                if ns.command == "download":
                    resolve_variant(ns.variant)

    def test_runtime_table_does_not_claim_qwen4_on_24gib(self):
        heading = "### Two runtimes"
        table = next(read(p).split(heading, 1)[1].split("\n## ", 1)[0] for p in public_pages() if heading in read(p))
        native = {c[1].strip(): c[2] for c in (line.split("|") for line in table.split("\n")) if len(c) > 2}
        self.assertIn("Qwen4 graph", native["What runs the model"])
        self.assertIn("Qwen4: M4 Max 48 GiB only", native["Validated on"])

    def test_source_quick_starts_clone_first(self):
        clone = "git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite"
        self.assertGreaterEqual(sum(read(p).count(clone) for p in public_pages()), 2)   # native and launcher

    def test_launcher_quick_start_uses_the_file_it_downloads(self):
        heading = "## Launcher (0.2): requirements and quick start"
        section = next(read(p).split(heading, 1)[1].split("\n## CLI", 1)[0]
                       for p in public_pages() if heading in read(p))
        alias = re.search(r"redlite download (\S+) --dir models", section).group(1)
        self.assertEqual(set(re.findall(r"models/([\w.-]+\.gguf)", section)), {resolve_variant(alias).filename})


if __name__ == "__main__":
    unittest.main()
