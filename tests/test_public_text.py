"""The public pages (README, site, the guides under docs/): no stale claim, no command that does not parse."""
import contextlib
import hashlib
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
    "reaches 36–38 on the same Mac", "45 to 46 against", "45–46 vs", "45–46 tok/s", "~360<",
    "12 of 12 tasks of the hard", "suite: 12 of 12", "12 of 12 tasks with no loop", "CG2 passed 12 of 12",
    "differ in near-ties", "all passed on IQ2_XXS for release", "(prompt lookup): agent sessions", "exactly: agent sessions decode",
    "M4 Pro 24 GiB, 46.0", "launcher gives 36–38.", "M4 Pro 24 GiB.†",
    "One user measured 22 tok/s", "A user measured 22 tok/s", "where llama.cpp takes about 290 s",
    "97 tok/s with MTP (0.5.0", "file 87 to 90", "3-bit file, while MLX", "limit, against 36–38.",
    "measured the same day (90.9 vs 69.3 tok/s, release 0.9.2, 8 October 2026; in 0.5.0: 86.2",
    "context: 8 of 10 tasks twice; llama.cpp 7 and 8",
    "M1, M2 and M3 have never run it", "separately validated 48.41", "writing code, one run per", "no compiler, no source",
    "newer Homebrew asks to trust", "stays loaded (26.2", "Should run well", "Runs great (not measured)",
    "two Macs it was measured",
)
NOTE = "† Measured on an M4 Pro 24 GiB before 2026-12-20."
PAGE_NOTE = "Every M4 Pro 24 GiB number on this page was measured before 2026-12-20."    # a guide with no daggers


def note_of(page):
    # README, the site and every guide that carries daggers: each block is marked and the page has NOTE
    return NOTE if page == "site/index.html" or "†" in read(page) else PAGE_NOTE


MEM24 = re.compile(r"M4 Pro|M4 PRO")    # every 24 GiB speed in these pages was measured on it
SPEED = re.compile(r"tok/s|T/S|tokens per second")
DATED = re.compile(r"†|no longer available")
HEADLINES = (("README.md", "A local coding worker on a 48 GiB Mac"), ("README.md", "llama.cpp,** at pinned"),
             ("README.md", "48 GiB, every expert resident"), ("site/index.html", "Red Lite 0.5.0 decoded"),
             ("site/index.html", "on Bartowski's IQ2_XXS: 86.2"), ("site/index.html", "Prefill at 1,100"),
             ("site/index.html", "about 105 tok"), ("site/index.html", "llama.cpp's 76.2"),
             ("docs/QWEN4.md", "Both engines on the same day"))
# 24 GiB speeds that MEM24 and SPEED cannot see (the block does not name the machine, or gives a percentage or a time):
# found by these words, in whichever public page holds them. A new sentence of this kind needs its words here.
DATED_PLACES = ("controlled sweep completed all three depths", "Interactive Metal inference succeeded",
                "Raised GPU limit:", "raise the GPU limit for", "on a 24 GiB Mac with the", "with MTP on a 24 GiB Mac",
                "no task over 270 s", "tokens read in 22 minutes", "at 6–29 s per task")
_spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "dev" / "build_site.py")
build_site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_site)      # markdown-it is imported inside its main() only


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def flat(name):
    return re.sub(r"\s+", " ", read(name))


def public_pages():
    return [p for p in PUBLIC if (ROOT / p).is_file()]


def blocks(name):
    text = read(name)
    if name.endswith(".md"):
        # a list item (with its sub-items) and a table row are blocks of their own: a mark must not cover its neighbours
        return re.split(r"\n\s*\n|\n(?=- |\d+\. |\|)", text)
    parts = [m.group(0) for m in re.finditer(r"<(tr|p|li|details)\b[^>]*>.*?</\1>", text, re.S)]
    return parts + [l for l in text.split("\n") if '"text":' in l or re.match(r'\s+"\d\d": \{', l)]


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

    def test_24gib_speeds_are_dated(self):
        for page in public_pages():
            # a benchmark table has its unit in the header only: a row with a number cell counts too
            hits = [b for b in blocks(page) if MEM24.search(b)
                    and (SPEED.search(b) or 'class="num"' in b or re.match(r"\|.*\|\s*\**\d", b))]
            if not hits:
                continue
            if note_of(page) == NOTE:
                self.assertEqual([b[:80] for b in hits if not DATED.search(b)], [], page)
                self.assertIn(NOTE, flat(page), page)
                if page.startswith("docs/"):      # in a guide the note comes before the first such number
                    self.assertLess(read(page).index(NOTE), read(page).index(hits[0]), page)
            else:
                self.assertIn(PAGE_NOTE, read(page), page)
                self.assertLess(read(page).index(PAGE_NOTE), read(page).index(hits[0]) + len(hits[0]), page)
        for marker in DATED_PLACES:
            found = [(page, b) for page in public_pages() for b in blocks(page) if marker in b]
            self.assertTrue(found, marker)
            for page, block in found:
                self.assertIn("†", block, marker)
                self.assertIn(note_of(page), flat(page), marker)

    def test_memory_page_keeps_the_24gib_note(self):
        self.assertIn(PAGE_NOTE, read("docs/MEMORY.md"))      # no block there holds an M4 Pro speed, so nothing else pins it

    def test_site_first_screen_and_diagram_name_what_runs(self):
        site = read("site/index.html")
        self.assertIn("QWEN4-35B-A3B", site.split('class="supported"', 1)[1].split("</p>", 1)[0])
        diagram = site.split('<svg class="arch"', 1)[1].split("</svg>", 1)[0]
        self.assertEqual(diagram.count("redlite serve"), diagram.count("redlite serve --native"))

    def test_llama_cpp_headlines_name_the_commit_and_date(self):
        for page, marker in HEADLINES:
            found = [b for b in blocks(page) if marker in b]
            self.assertTrue(found, f"{page}: {marker}")
            for block in found:
                self.assertRegex(block, r"7798007a2|3a4d304", marker)
                self.assertRegex(block, r"2026|0\.\d+\.\d+", marker)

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
        self.assertIn("`redlite serve --qwen4` (the default engine)", table)
        self.assertIn("Qwen4: measured on the M4 Max 48 GiB only", table)

    def test_source_quick_starts_clone_first(self):
        clone = "git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite"
        self.assertGreaterEqual(sum(read(p).count(clone) for p in public_pages()), 2)   # native and launcher

    def test_launcher_quick_start_uses_the_file_it_downloads(self):
        heading = "## Launcher (0.2): requirements and quick start"
        section = next(read(p).split(heading, 1)[1].split("\n## CLI", 1)[0]
                       for p in public_pages() if heading in read(p))
        alias = re.search(r"redlite download (\S+) --dir models", section).group(1)
        self.assertEqual(set(re.findall(r"models/([\w.-]+\.gguf)", section)), {resolve_variant(alias).filename})


# the rows of the hardware table: Mac (GiB), Qwen3-Next 80B / Coder, Qwen4 35B, measured on
HARDWARE = (("16", "runs from the SSD, not validated", "not tried", "one user report (M5, Coder CF2, release 0.9.4)"),
            ("24", "yes", "not measured", "M4 Pro 24 GiB, until 2026-12-20"),
            ("32–36", "should work, not measured", "not measured", "none"),
            ("48", "yes, every expert resident", "yes", "M4 Max 48 GiB"),
            ("64", "should work, not measured", "not measured", "none"))


class FirstScreenTests(unittest.TestCase):
    def test_hardware_table_rows(self):
        head = read("README.md").split("\n## Install")[0]
        fit = read("site/index.html").split('<h2 id="fit">', 1)[1].split("</table>", 1)[0]
        for mem, *cells in HARDWARE:
            more = " or more" if mem == "64" else ""
            self.assertIn("| " + " | ".join([f"{mem} GiB{more}"] + cells) + " |", head)
            row = "".join(f"<td>{c}</td>" for c in [f"{mem} GB{more}"] + cells)
            self.assertIn(f"<tr>{row.replace('GiB', 'GB')}</tr>", fit)

    def test_readme_first_screen_names_both_products_and_every_mac(self):
        head = read("README.md").split("\n## Install")[0]
        for text in ("Qwen3-Next", "Qwen4-35B-A3B", "24 GiB Mac", "48 GiB Mac", "| Your Mac |",
                     "| 16 GiB", "| 24 GiB", "| 32–36 GiB", "| 48 GiB", "| 64 GiB or more"):
            self.assertIn(text, head)

    def test_fit_check_says_what_qwen4_does_on_every_size(self):
        entries = re.findall(r'^\s+"(?:16|24|32|48|64)": \{.*$', read("site/index.html"), re.M)
        self.assertEqual(len(entries), 5)
        for entry in entries:
            self.assertIn("Qwen4", entry)

    def test_metadata_and_social_card_follow_the_headline(self):
        site = read("site/index.html")
        for pattern in (r"<title>[^<]*", r'property="og:title" content="[^"]*',
                        r'name="twitter:title" content="[^"]*', r'"description": "[^"]*'):
            self.assertIn("Qwen4", re.search(pattern, site).group(0))
        for pattern in (r'name="description" content="[^"]*', r"<h1>.*?</h1>"):
            self.assertIn("Qwen4", re.search(pattern, site).group(0))
        self.assertIn("on 48 GB", read("docs/img/social-preview.svg"))
        png = (ROOT / "docs/img/social-preview.png").read_bytes()
        self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (1280, 640))
        # the card of release 0.11.0 has the same size: a card that was not rendered again must not pass
        self.assertNotEqual(hashlib.sha256(png).hexdigest(),
                            "c36c40370470d8d880ada53bea6de3b5492867386445d256a77b1bd2cdf0ba44")


class QuickStartTests(unittest.TestCase):
    def test_the_two_quick_starts_are_marked_and_complete(self):
        need = {"a": ("brew install redlite", "redlite download 24gb", "redlite chat"),
                "b": ("npm install -g @earendil-works/pi-coding-agent", "redlite download qwen4-ista-iq3s",
                      "redlite download qwen4-table", "redlite delegate --native --build ista-iq3s")}
        for mark, lines in need.items():
            block = re.search(rf"<!-- quickstart:{mark} -->\n```bash\n(.*?)```", read("README.md"), re.S)
            self.assertIsNotNone(block, mark)
            for line in lines:
                self.assertIn(line, block.group(1))
        readme = read("README.md")
        self.assertNotIn("download mtp", readme.split("<!-- quickstart:a -->")[1].split("```")[1])
        self.assertIn("brew install redlite node", readme.split("<!-- quickstart:b -->")[1].split("```")[1])
        self.assertIn("pip install -U huggingface_hub\nexport PATH=", read("docs/INSTALL.md"))      # the tarball block
        after_b = read("README.md").split("<!-- quickstart:b -->")[1].split("```", 2)[2][:600]
        self.assertIn("kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)", after_b)
        entry = re.search(r'^\s+"24": \{.*$', read("site/index.html"), re.M).group(0)
        self.assertNotIn("download mtp &&", entry)


class SplitReadmeTests(unittest.TestCase):
    def test_readme_is_short_and_links_every_moved_page(self):
        text = read("README.md")
        self.assertLessEqual(len(text.splitlines()), 270)
        for name in ("INSTALL", "USAGE", "CODING_AGENTS", "QWEN4", "PERFORMANCE_RECORDS", "CORRECTNESS",
                     "LAUNCHER", "DEVELOPMENT"):
            self.assertIn(f"docs/{name}.md", text)
            self.assertIn(f"{name}.md", read("docs/README.md"))


if __name__ == "__main__":
    unittest.main()
