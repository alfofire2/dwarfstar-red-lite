# dev88 track G: What the README and the site say, and whether it is true today

> Read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first: the machine, the variables, the
> branches, the lock, the report block and the shape of a work package. This page adds only what track G needs.
> Line numbers are those of `ee851cb`. After your first edit they move: locate by the search string.

**Goal:** every sentence a newcomer reads in the README and on the site is true today, traceable to a record, and
shows both things the project does.

**Architecture:** G1 and G2 change sentences in place and add `tests/test_public_text.py`, which fails when an old
sentence comes back, a documented command stops parsing or a 24 GiB speed loses its date. G3 and G4 rewrite the first
screen and the two quick starts. G5 moves most of the README into pages under `docs/` without rewording them. G6
adds three community files.

**Files**

| File | Work package | What it is for |
| --- | --- | --- |
| `tests/test_public_text.py` (new) | G1, extended by G2 to G5 | checks on the public text, standard library only |
| `tests/test_site.py` | G1 | also checks `#fragment` links between built pages |
| `README.md`, `site/index.html` | G1 to G5 (G5: README only) | the two public pages |
| `docs/FINDINGS.md`, `docs/MEMORY.md` | G1, G2 | stale sentences, the dated note |
| `docs/img/social-preview.svg` (new), `docs/img/social-preview.png` | G3 | the social card and its source |
| `docs/INSTALL.md`, `USAGE.md`, `CODING_AGENTS.md`, `QWEN4.md`, `PERFORMANCE_RECORDS.md`, `CORRECTNESS.md`, `LAUNCHER.md`, `DEVELOPMENT.md` (new, all under `docs/`) | G5 | what leaves the README |
| `docs/DS4_ADAPTATION.md`, `docs/README.md` | G5 | the name section; index rows |
| `SECURITY.md`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/hardware-report.yml`, `tests/test_community_files.py` (new) | G6 | community files and their test |
| `docs/REDLITE_DEV88_PUBLIC.md` (new) | G1 to G5 | the track's result page |

**Track constraints**

- Keep these README anchors: `#install`, `#measured-performance`, `#limits`, `#faq`, `#problems` (the README's and the site's navigation use them).
- The site keeps its look: no new CSS rule, no new script; reuse the classes already in `site/index.html`.
- Nothing is claimed about Ollama or LM Studio except that they were not measured.
- No new comparison: every number shown with another engine is one already recorded in the repository, with its commit and date.
- Never write that only Red Lite runs an 80B model on 24 GiB: llama.cpp ran the same file there (README, *Measured performance*).
- A sentence you cannot settle from a file in the repository (or in the pinned `.deps` checkouts) is not changed; it goes to "needs the owner or a measurement".
- Do not touch `CHANGELOG.md`, `docs/WHAT_DID_NOT_WORK.md`, `docs/ROADMAP.md`, `redlite/`, `Formula/`, `.github/workflows/`, any `docs/REDLITE_DEV*` page other than the result page.
- The README says "GiB", the site says "GB" where it says it today.
- If track A has already merged support for non-text content or token counting into `main`, the sentences "no images, no token counting" (README:186, site lines 54 and 566) are its business: report it in "Open", do not guess.
- Branches: G1 and G2 on `dev88/public-text`; G3 and G4 on `dev88/first-screen`, cut after `dev88/public-text` is in `main`; G5 on `dev88/readme-split`, cut from the head of `dev88/first-screen`; G6 on `dev88/community-files`, cut from `main`. The integrator pushes and opens the pull requests; G3, G5 and G6 are not merged without the owner.

**Commands of this track** (all CPU only; G4 alone takes the lock)

```bash
# once; markdown-it-py is what .github/workflows/pages.yml installs
python3 -m venv "$DEV88_OUT/venv-site" && "$DEV88_OUT/venv-site/bin/pip" install markdown-it-py==3.0.0
PY="$DEV88_OUT/venv-site/bin/python"
# the loop: edit, then
PYTHONPATH=. "$PY" -m unittest tests.test_public_text tests.test_site tests.test_charts -v
# before a hand-over
"$PY" scripts/dev/build_site.py "$DEV88_OUT/G/_site"      # prints "N pages, M search sections -> .../_site"
PATH="$DEV88_OUT/venv-site/bin:$PATH" make test            # ends "OK" (skips are fine)
ruff check redlite tests --select E9,F63,F7,F82
```

Without `markdown-it-py`, `tests/test_site.py` is silently skipped: in the `-v` output
`test_internal_links_resolve` must say `ok`, not `skipped`.

**Review focus**

1. An old sentence survives in a second copy (a `<meta>` tag, a JSON-LD block, a script string, a wrapped line). Pinned by `test_stale_claims_are_gone` and `test_structured_data_parses` (G1).
2. A documented command block downloads one file and then uses another, or no longer parses. Pinned by `test_launcher_quick_start_uses_the_file_it_downloads` and `test_every_documented_redlite_command_parses` (G1).
3. A 24 GiB speed reads as current, also where the unit is in a table header or the machine is named in the paragraph
   before. Pinned by `test_24gib_speeds_are_dated` (G2).
4. A moved or renamed heading breaks an anchor without any error. Pinned by `test_readme_keeps_the_nav_anchors` and the fragment check in `tests/test_site.py` (G1).
5. The Qwen4 quick start works only on a Mac that already has the default build: `serve --qwen4` without a build name looks for UD-Q4_K_XL, which the quick start does not download. Pinned by `test_the_two_quick_starts_are_marked_and_complete` (G4) and the clean-shell run.

---

## G1. Correct false and stale statements

**Outcome:** no sentence in the public pages contradicts the code, a record or another sentence.

**Files**
- Create: `tests/test_public_text.py`, `docs/REDLITE_DEV88_PUBLIC.md`.
- Modify: `README.md`, `site/index.html`, `docs/FINDINGS.md`, `docs/MEMORY.md` (items below), `tests/test_site.py:33` (search `if not path:`).

**Interfaces**
- Produces, used by G2 to G5: in `tests/test_public_text.py` the names `ROOT`, `PUBLIC`, `read(name)`, `flat(name)`, `public_pages()`, `STALE` and the class `PublicTextTests`.

**Decisions**
- The list of items and their new sentences is below. Keep each file's line wrapping style (about 118 columns in Markdown).
- A second reader, not the implementer, checks every item against its source before the branch is merged.

### The items

Each is: where (line at `ee851cb`), **now**, **source** that settles it, **new**.

1. README:9. **Now** "A native Metal runtime written for this one model." **Source** `native/redmetal_qwen4.m` (a second model, README:175-275). **New** "A native Metal runtime written for the Qwen models it runs."
2. README:357-358, README:787, site:44, site:344-345, site:402. **Now** "one model family". **Source** the same. **New**, in order:
   - README:356-358 "Red Lite applies the same idea to other models, Qwen3-Next and Qwen4, and to smaller Macs:" and "- a few Qwen models;"
   - README:787 "- a few Qwen models, not a generic UI wrapper;"
   - site:44 "Red Lite applies its idea to Qwen3-Next and Qwen4 and to smaller Macs: a few Qwen models, hardware-specific code, ..." (rest unchanged)
   - site:344-345 "DwarfStar Red Lite is a narrow C, Objective-C and Metal engine for a few Qwen models: Qwen3-Next-80B-A3B, Qwen3-Coder-Next and, from release 0.10.0, Qwen4-35B-A3B."
   - site:402 "Narrow on purpose: a few Qwen models, checked end to end."
   - site:641-642 (the visible copy of the site:44 answer) "Red Lite applies its idea to Qwen3-Next and Qwen4 and to
     smaller Macs."
3. README:45, README:387-388, site:656. **Now** "checked against llama.cpp on every change". **Source** `.github/workflows/ci.yml` runs without a model; `CLAUDE.md`, "Working conventions". **New** "... before a native change is merged, on a Mac that has the model". The same in `docs/FINDINGS.md:249`: "Each change is checked" becomes "Each native change is checked".
4. README:109. **Now** "**Faster answers with MTP (48 GiB Macs).**" **Source** README:118-125 and `docs/FINDINGS.md:88-90` (24 GiB with a raised GPU limit uses MTP). **New** "**Faster answers with MTP (every expert resident).**"
5. README:176. **Now** "is a stronger coding agent than Qwen3-Coder-Next." **Source** `docs/REDLITE_DEV86_QWEN4_PLAN.md:43-44`: both passed 12 of 12; no record shows more. **New** "passed the same 12 of 12 tasks of the hard agent suite as Red Lite CG2 in less than half the time (286 and 291 s a run on llama.cpp against 710 and 984 s, M4 Max, December 2026); no measurement shows it stronger on harder work."
6. README:365 and README:368. **Now** "the only one measured here" and "**Ollama, LM Studio and MLX** were not measured." **Source** `benchmarks/m4-dev76-mlx-sameday.json`, `docs/REDLITE_DEV76_MLX_SAMEDAY.md`. **New**:
   - "- **llama.cpp,** at pinned commits, on the same files:"
   - "- **MLX** was measured on Qwen3-Coder-Next. The latest run (M4 Max 48 GiB, 8 October 2026): CF2 decoded 99.3 tok/s against 87–90 for mlx-lm 0.32.0 with its 3-bit file, while MLX read the prompt faster (about 1,435 against 1,070 tok/s) and used about twice the memory."
   - "- **Ollama and LM Studio** were not measured."
7. site:46 and site:645-646. **Now** "Ollama, LM Studio and MLX were not measured." **Source** as item 6. **New** "MLX was measured on Qwen3-Coder-Next; in the latest run (M4 Max 48 GiB, 8 October 2026) Red Lite CF2 decoded 99.3 tok/s and mlx-lm 0.32.0 with its 3-bit file 87 to 90, while MLX read the prompt faster. Ollama and LM Studio were not measured."
8. README:370. **Now** "all for this one model." **New** "all written for the Qwen models it runs."
9. README:375. **Now** "- **Never tried:** 16 GiB." **Source** README:558-560 (a user measured on 16 GB). **New** `- **Not measured by the project:** 16 GiB (one user report is under [Limits](#limits)).`
10. README:515. **Now** "Nothing has been measured on a 16 GiB Mac." **New** `The project has measured nothing on a 16 GiB Mac (one user report is under [Limits](#limits)).`
11. site:905, the `d` of fit entry `"16"` and its `r`. **Now** "... but nobody has tried it on 16 GB. A report would be welcome." **New** `d`: "The project has not measured a 16 GB Mac. One user measured 22 tok/s in short answers and 15 to 17 in agent sessions with a 2 GiB cache (--cache-mib 2048) on release 0.9.4. Nothing is validated there." `r`: "NO MEASUREMENT BY THE PROJECT".
12. README:519-522. **Now** "49 checks on IQ2_XXS; on IQ3_XXS 36 checks, plus 13 ... skipped". **Source** `CHANGELOG.md:45-49` (0.11.0: 60 of 60); `scripts/regress_m4.sh` (13 stage tools skip another layout). **New** "(`scripts/regress_m4.sh MODEL`: 60 checks, all passed on IQ2_XXS for release 0.11.0; on a file with another layout the 13 dense stage tools that only know the IQ2_XXS layout are skipped)."
13. `docs/FINDINGS.md:250`. **Now** "runs 51 such checks." **New** "runs 60 such checks."
14. README:541-546. **Now** "**Two files.** The native runtime is validated on Bartowski's IQ2_XXS and IQ3_XXS ..." **Source** `docs/REDLITE_DEV42_CODER_NEXT.md:24-25`, `docs/REDLITE_DEV54_QUANT_MIX.md:55`, `docs/REDLITE_DEV58_DENSE_PRECISION.md:65`, `docs/REDLITE_DEV64_48GB.md:92`, `docs/REDLITE_DEV85_CODING_M4MAX.md:67`, `CHANGELOG.md:782` (CF2). **New**:

    ```
    - **Which files (Qwen3-Next).** The native runtime has been checked against llama.cpp on Bartowski's IQ2_XXS and
      IQ3_XXS of Qwen3-Next-80B-A3B-Instruct and of Qwen3-Coder-Next, and on Red Lite's own E3, F2, CF2, G2 and CG2
      files; for G2 and CG2 a few checks differ in near-ties (`docs/REDLITE_DEV64_48GB.md`,
      `docs/REDLITE_DEV85_CODING_M4MAX.md`). Routed experts may be IQ2_XS, IQ1_M, IQ3_XXS or IQ3_S; dense tensors
      F32, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S or IQ4_XS. Other files of the same model use
      more types and are not supported natively (the launcher handles them). The Qwen4 builds are listed under
      [Install](#install).
    ```
15. README:578. **Now** "Red Lite has only run on Apple M4 chips so far." **Source** README:553-556, `docs/WHAT_DID_NOT_WORK.md:346` (a user's M5). **New** "The project has only tested Apple M4 chips (a user's report from an M5 is issue #80)." The next sentence stays.
16. README:670-677, launcher step 3. **Now** `redlite download 24gb --dir models` and "The `24gb` alias selects the IQ2_XXS build." **Source** `redlite/model_catalog.py:190` (`24gb` is F2) and `:193` (`bartowski-24gb` is IQ2_XXS); the later steps use the IQ2_XXS path. **New** `redlite download bartowski-24gb --dir models` and "The `bartowski-24gb` alias selects Bartowski's IQ2_XXS build, the file the launcher was field-validated with."
17. README:95-98 ("From source") and README:645-647 (launcher step 1). **Now** no clone step. **New**: first line of the source block `git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite`; in step 1 the line `cd dwarfstar-red-lite` becomes that line.
18. README:743. **Now** `redlite download [24gb|balanced|quality]`. **Source** `redlite download --help` (any key or alias, default `24gb`). **New** `redlite download [NAME]      # a key or alias of redlite models (default 24gb)`.
19. site:414. **Now** "All share one engine state." **Source** `redlite/runner.py:48` (`chat` runs `redlite-generate`, `serve` runs `redlite-server`: separate processes). **New** "All run on the same engine."
20. site:472. **Now** "SEE ... CLAUDE.md ... THE ENGINE NOTES ... FOR THE FULL DRAWING." **Source** `CLAUDE.md` has no drawing. **New** `RUNTIME MAP · SIMPLIFIED. SEE <a href="docs/REDLITE_DEV18_ENGINE.html">THE ENGINE NOTES</a>.`
21. site:652. **Now** "30 GB of memory". **Source** `docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:64` (30.0 GiB). **New** "30 GiB of memory".
22. `docs/MEMORY.md:40-41`. **Now** "Red Lite now starts at 2048 context." **Source** `redlite/planner.py:47-57` (`_default_context`). **New** "For a resident model of 17 GiB or more on a 24 GiB Mac, the launcher starts at 4096 context on the field-validated M4 Pro profile and at 2048 on any other. Use a longer context only after running `redlite sweep` and inspecting swap and Memory Pressure."
23. `docs/MEMORY.md:55-57`. **Now** "... until native Metal expert streaming is implemented and validated." **Source** README:541-545 (native streaming exists; Q4_K experts are not among its types). **New** "The Q4_K_M path is the launcher's: bounded SSD-backed expert residency on CPU/Accelerate. The native Metal runtime streams experts from the SSD only for the expert types listed under Limits in the README, which do not include that file's."
24. `docs/FINDINGS.md:179-180`. **Now** "the 24 GiB numbers rose to 46–53 tok/s decode and about 360 tok/s ingestion." **Source** `benchmarks/m4pro-dev77-093.json`. **New** "the 24 GiB numbers rose to 53.3 tok/s decode on the same IQ2_XXS file (59.1 with Qwen3-Coder-Next CF2, which read a 1,405-token prompt at 447 tok/s), every expert resident (release 0.9.3, M4 Pro, 8 October 2026)."
25. `docs/FINDINGS.md:260`. **Now** "llama.cpp itself runs out of GPU memory there with the whole model resident." **Source** `docs/WHAT_DID_NOT_WORK.md:274` (that was the oracle tool; the launcher runs llama.cpp on 24 GiB). **New** "The llama.cpp oracle (`redlite-ref-llama`) runs out of GPU memory there with the whole model resident."
26. README:392 and README:414 (search `- **Model:** Qwen3-Next` and `implementation of the Qwen3-Next graph`). **Now**
    the list of what runs and the runtime table name Qwen3 only. **Source** README:175-275. **New**
    `- **Model:** Qwen3-Next-80B-A3B-Instruct (Qwen4-35B-A3B has its own paragraph under [Install](#install)).` and
    "implementation of the Qwen3-Next graph and, from 0.10.0, of the Qwen4 graph".

**Needs the owner or a measurement** (copy this list into the result page; change nothing):
- README:809, "a separately validated 48.41 GB Qwen3-Next run on a 16 GB M1": the repository does not say whose run it was.
- How many of the 60 regression checks pass on the IQ3_XXS file today (no record).
- `redlite/cli.py:671-672` suggests `redlite download qwen4-24gb`, a build never measured on 24 GiB (code, not text).
- `NOTICE.md` lists the Qwen3 pins only; whether the Qwen4 llama.cpp, pi and the model licences belong there.
- The GitHub repository description (outside the repository).
- README:825, what hosted CI runs: track F owns the CI text.
- site:592-595, `delegate`'s loop guard, tool-call timeout and retries: true, but tested with a fake pi only
  (`docs/REDLITE_DEV86_SUBAGENT.md`, its last section). Whether the site says so.
- site, search `matches its CPU reference`: the strict expert-set check failed on a second long text until its
  tolerance was raised to 2e-04 (`CHANGELOG.md:57-65`). Whether the site gives the lengths checked, as README:247-248 does.

### Steps

- [ ] Create the worktree on `dev88/public-text`, install the virtual environment above, run `tests.test_site` and
  `tests.test_charts` once: `test_internal_links_resolve ... ok`. If it fails only on links inside
  `docs/REDLITE_DEV88_PLAN_*.html`, those are the plan's own pages, which you may not edit: list them under "Open" and
  read "OK" for this test, here and in every later step of this track, as "no other broken link".
- [ ] In `tests/test_site.py`, make links with a path also check their fragment. Before the loop over pages add

  ```python
  ids_of = {p.resolve(): set(re.findall(r'\bid="([^"]+)"', p.read_text(encoding="utf-8")))
            for p in out.rglob("*.html")}
  ```
  and after the `if not target.exists():` block add `elif frag and target.suffix == ".html" and unquote(frag) not in ids_of.get(target, set()): broken.append(f"{page.relative_to(out)}: {url}")`. Run it: it passes on the unchanged text. If it reports a link, that link is broken on `main`: fix it if it is in the four public files, else report.
- [ ] Write `tests/test_public_text.py`:

  ```python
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
      "now starts at 2048 context", "until native Metal expert streaming is",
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

      def test_launcher_quick_start_uses_the_file_it_downloads(self):
          heading = "## Launcher (0.2): requirements and quick start"
          section = next(read(p).split(heading, 1)[1].split("\n## CLI", 1)[0]
                         for p in public_pages() if heading in read(p))
          alias = re.search(r"redlite download (\S+) --dir models", section).group(1)
          self.assertEqual(set(re.findall(r"models/([\w.-]+\.gguf)", section)), {resolve_variant(alias).filename})


  if __name__ == "__main__":
      unittest.main()
  ```
- [ ] Run it: `test_stale_claims_are_gone` FAILS and lists the old phrases, `test_launcher_quick_start_uses_the_file_it_downloads` FAILS (`RedLite-F2` against `IQ2_XXS`), the other three pass.
- [ ] Apply items 1 to 26. Run again: all five pass, and `tests.test_site` and `tests.test_charts` pass.
- [ ] Write the G1 section of `docs/REDLITE_DEV88_PUBLIC.md` (see Result page).
- [ ] Commit: `dev88: correct false and stale statements in the public pages`.

**Acceptance:** the loop command ends `OK` with no skip; `build_site.py` prints its line; `make test` ends `OK`;
`git diff --stat main` shows only the files listed.

**Traps**
- A phrase wrapped over two lines is invisible to `grep`; the test flattens the text for this reason. Markdown emphasis stays in the flattened text (`**Two files.**`).
- `site/index.html` holds the same answers twice: in the visible FAQ and in the JSON-LD. A raw `"` inside a JSON-LD string breaks the block.
- `tests/fixtures/perplexity_corpus.txt` contains README sentences. It is frozen: do not "fix" it.
- Old release tables that say what a past release passed (59 checks, `docs/FINDINGS.md:227`) are history, not stale.

**Result page.** `docs/REDLITE_DEV88_PUBLIC.md`, title "Red Lite dev88: the public text", a section "G1" with the 26
items (where, source), the "needs the owner or a measurement" list, and a "Scope boundary": text only, checked against
repository records, nothing measured. "Entries for shared files": CHANGELOG, under Unreleased, "Docs: README and site
corrected (see `docs/REDLITE_DEV88_PUBLIC.md`)".

---

## G2. Like-for-like claims

**Outcome:** a reader sees, next to every headline speed, on what file, machine and release or date it was measured,
against which llama.cpp commit, and whether it needs `sudo`.

**Files**
- Modify: `README.md` (41-44, 54-55, 244, 347-352, 364-367, 428-439, 631, 807), `site/index.html` (42, 46, 54, 543-553, 590-591, 638, 645-646, 658-660, 906-907), `docs/FINDINGS.md` (8-10), `docs/MEMORY.md` (heading "24 GiB default"), `tests/test_public_text.py`.

**Interfaces**
- Produces: in the test module `NOTE`, `HEADLINES`, `DATED_PLACES`, `blocks(name)`; G3 edits one `HEADLINES` entry.

**Decisions**
- The note, exact, once in every public page that uses the mark: `† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.`
- README and site: every paragraph, list, table row or FAQ answer that quotes a speed of the M4 Pro (the only 24 GiB machine) carries `†` (inside JSON-LD: the words "no longer available"). Pages under `docs/`: the note once, before the first such number.
- llama.cpp commits: `7798007a2` (Qwen3-Next, pinned 2 September 2026) and `3a4d304` (Qwen4, pinned 10 December 2026); source `third_party/README.md`.
- Upstream's expert cache, exact sentence: "llama.cpp has since gained its own MoE expert cache (`--moe-cache-mib`, off by default). None of the llama.cpp numbers here uses it." Source: `$REDLITE_MAIN/.deps/llama.cpp-qwen4/common/arg.cpp:2764`; `redlite/` passes no such option.
- The prefill figure "~360" (site:544) has no record for F2 with every expert resident: it becomes "not recorded".

**Text**

README:41-42 becomes:

```
- **An 80B model on a 24 GiB MacBook Pro** (file F2, M4 Pro, 4 October 2026†): about 34 tok/s decode with the
  default settings; about 45, and 49–58 with MTP speculative decoding (which never changes the answer), after raising
  macOS's GPU memory limit with `sudo` (`redlite gpu-limit`). On Bartowski's IQ2_XXS, the file the llama.cpp launcher
  was measured with (llama.cpp 7798007a2: 36–38 tok/s, 2 September 2026), Red Lite 0.5.0 gave 32.5 at the default
  limit and 46.0 with it raised (3 October 2026).
```
with the `NOTE` as its own paragraph after that bullet list.

README:364-367 becomes:

```
- **llama.cpp,** at pinned commits, on the same files (Bartowski's IQ2_XXS, llama.cpp 7798007a2 of 2 September 2026):
  - on an M4 Max 48 GiB, Red Lite 0.5.0 decoded 86.2 tok/s (3 October 2026) against 72.5 (30 September): 19 % faster;
  - on an M4 Pro 24 GiB, 46.0 with every expert resident and 32.5 at the default limit, against 36–38.†
  - llama.cpp has since gained its own MoE expert cache (`--moe-cache-mib`, off by default). None of the llama.cpp
    numbers here uses it.
```

Other places:

| Where | Change |
| --- | --- |
| README:43-44 | "... passed 12 of 12 harder agent tasks on a 24 GiB Mac against 7.†" |
| README:54-55 | "... 128K works on a 24 GiB Mac too (M4 Pro, CF2: 127,390 tokens read in 22 minutes).†" (`docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:35`) |
| README:244 | "**llama.cpp at 3a4d304, Unsloth's UD-Q4_K_XL with the MTP head:** ..." |
| README:347-352 | after "F2" add "(4 October 2026)†" |
| README:428-429 | "- **48 GiB, every expert resident** (M4 Max; Bartowski's IQ2_XXS unless named): decode is 31 % faster than llama.cpp 7798007a2 measured the same day (90.9 vs 69.3 tok/s, release 0.9.2, 8 October 2026; in 0.5.0: 86.2 against 72.5), 97 tok/s with MTP (0.5.0, median of six prompts, +20 % over plain decoding)." |
| README:433-439 and 439-440 | `†` once in each bullet that names 24 GiB; add "(M4 Pro)" where the machine is not named |
| site:46 (JSON-LD answer) | "On Bartowski's IQ2_XXS, Red Lite 0.5.0 decoded 86.2 tokens per second on an M4 Max 48 GiB against 72.5 for llama.cpp at commit 7798007a2 (3 October and 30 September 2026). On an M4 Pro 24 GiB, a Mac no longer available, it gave 46.0 with every expert resident and 32.5 at the default GPU limit, against 36 to 38 for the same llama.cpp. llama.cpp's own expert cache, added since, is not used in these numbers." followed by the MLX sentences of G1 item 7 |
| site:645-646 | "Against llama.cpp 7798007a2 (pinned, 2 September 2026) on Bartowski's IQ2_XXS: 86.2 vs 72.5 tok/s on an M4 Max 48 GiB (release 0.5.0, 3 October 2026), and 46.0 (every expert resident) or 32.5 (default limit) vs 36–38 on an M4 Pro 24 GiB.† llama.cpp's own expert cache, added since, is not used in these numbers." then the MLX sentences |
| site:42 (JSON-LD) | "... 34 tokens per second on an M4 Pro 24 GiB with nothing to configure (file F2, 4 October 2026; that Mac is no longer available). With a GPU limit raised with sudo every expert stays on the GPU: ..." (rest unchanged) |
| site:54 (JSON-LD) | "(about 105 tokens per second on code ..." becomes "(llama.cpp 3a4d304, December 2026: about 105 tokens per second on code on an M4 Max 48 GB, with its default file, Unsloth's UD-Q4_K_XL)" |
| site:590-591 | "... thinking on, the MTP draft, a 262K context; llama.cpp 3a4d304, December 2026: about 105 tok/s on code on an M4 Max 48 GB with its default file, Unsloth's UD-Q4_K_XL." |
| site:658-660 (the visible FAQ "Does it run Qwen4?") | "(llama.cpp 3a4d304, December 2026: about 105 tok/s on code on an M4 Max 48 GB, with its default file, Unsloth's UD-Q4_K_XL)" |
| README:631 (search `controlled sweep completed all three`) | "... with zero observed swap growth†:" |
| README:807 (search `Interactive Metal inference succeeded`) | "†" after "**30.7–40.7 tok/s**" |
| site:638 | add "†" after "M4 Pro 24 GiB" |
| site:543-547 | "M4 Pro, 24 GB†" in the three M4 Pro rows; MODE cells end "· 4 Oct 2026" (rows 1 to 3) and "· 0.5.0" (the two M4 Max rows); row 2 prefill "not recorded" |
| site:551-553 | "Prefill at 1,100 · 8,192 tokens where two numbers are given, else at 8,192. Against llama.cpp 7798007a2 (pinned, 2 September 2026) on Bartowski's IQ2_XXS, generation on the M4 Max was 19% faster (86.2 in release 0.5.0, 3 October 2026, against 72.5 on 30 September)." then `<br>` and `NOTE`, then the existing link |
| site:906, site:907 (`r` strings) | "REF · M4 PRO 24 GB†: ..." and "NOT MEASURED · CLOSEST REFERENCE: M4 PRO 24 GB†" |
| `docs/FINDINGS.md` after line 10, `docs/MEMORY.md` under "## 24 GiB default" | the `NOTE` paragraph |

### Steps

- [ ] Add to `tests/test_public_text.py`: the five phrases below at the end of `STALE`, and

  ```python
  # in STALE: "reaches 36–38 on the same Mac", "45 to 46 against", "45–46 vs", "45–46 tok/s", "~360<"
  NOTE = "† Measured on an M4 Pro 24 GiB before 2026-12-20."
  MEM24 = re.compile(r"M4 Pro|M4 PRO")    # every 24 GiB speed in these pages was measured on it
  SPEED = re.compile(r"tok/s|T/S|tokens per second")
  DATED = re.compile(r"†|no longer available")
  HEADLINES = (("README.md", "An 80B model on a 24 GiB MacBook Pro"), ("README.md", "llama.cpp,** at pinned"),
               ("README.md", "48 GiB, every expert resident"), ("site/index.html", "Red Lite 0.5.0 decoded"),
               ("site/index.html", "Against llama.cpp 7798007a2"), ("site/index.html", "Prefill at 1,100"),
               ("site/index.html", "about 105 tok"))
  # 24 GiB speeds whose block does not name the machine: found by these words, in whichever public page holds them
  DATED_PLACES = ("controlled sweep completed all three depths", "Interactive Metal inference succeeded")


  def blocks(name):
      text = read(name)
      if name.endswith(".md"):
          return re.split(r"\n\s*\n", text)
      parts = [m.group(0) for m in re.finditer(r"<(tr|p|li|details)\b[^>]*>.*?</\1>", text, re.S)]
      return parts + [l for l in text.split("\n") if '"text":' in l or re.match(r'\s+"\d\d": \{', l)]
  ```
  and two methods of `PublicTextTests`:

  ```python
      def test_24gib_speeds_are_dated(self):
          for page in public_pages():
              # the site's benchmark table has its unit in the header only: a row with numbers counts too
              hits = [b for b in blocks(page) if MEM24.search(b) and (SPEED.search(b) or 'class="num"' in b)]
              if not hits:
                  continue
              if page in ("README.md", "site/index.html"):
                  self.assertEqual([b[:80] for b in hits if not DATED.search(b)], [], page)
                  self.assertIn(NOTE, flat(page), page)
              else:
                  self.assertIn(NOTE, read(page), page)
                  self.assertLess(read(page).index(NOTE), read(page).index(hits[0]) + len(hits[0]), page)
          for marker in DATED_PLACES:
              found = [(page, b) for page in public_pages() for b in blocks(page) if marker in b]
              self.assertTrue(found, marker)
              for page, block in found:
                  self.assertIn("†", block, marker)
                  self.assertIn(NOTE, flat(page), marker)

      def test_llama_cpp_headlines_name_the_commit_and_date(self):
          for page, marker in HEADLINES:
              found = [b for b in blocks(page) if marker in b]
              self.assertTrue(found, f"{page}: {marker}")
              for block in found:
                  self.assertRegex(block, r"7798007a2|3a4d304", marker)
                  self.assertRegex(block, r"2026|0\.\d+\.\d+", marker)
  ```
- [ ] Run: the two new tests and `test_stale_claims_are_gone` FAIL.
- [ ] Make the changes above. Where `test_24gib_speeds_are_dated` still prints a block that is not in the table (a release table, the Limits list, the chart's alt text), add `†` after its first "M4 Pro"; change no number.
- [ ] Run: `OK`. Then `git diff main -- README.md site/index.html | grep '^+' | grep -o '[0-9][0-9.,]*' | sort -u` and check that every number printed is in the G1 or G2 tables of this page or was already in the removed lines.
- [ ] Add the G2 section to the result page and commit: `dev88: every headline speed names its file, machine, date and llama.cpp commit`.

**Acceptance:** as G1, plus the number check of the last step explains every number.

**Traps**
- Two llama.cpp pairs exist for the M4 Max (86.2 vs 72.5 in 0.5.0, not the same day; 90.9 vs 69.3 in 0.9.2, same day). Keep each where it is now; do not promote the larger one.
- 46.0 and 36–38 are the same file (IQ2_XXS); 45 and 49–58 are F2. The old sentence mixed them.
- `docs/img/*.svg` are generated: do not edit them (`tests/test_charts.py`). The date goes in the text around a chart.

**Result page.** Section "G2": the table of changed places with the record behind each number
(`benchmarks/m4pro-24gb-sweep-2026-09-02.json`, `m4pro-24gb-dev51-full-residency.json`, `m4pro-dev61-streaming.json`,
`m4max-48gb-dev58-dense-precision.json`, `m4max-48gb-0.4.0.json`, `m4max-48gb-0.5.0.json`, `charts.json`). If you find
a number in these two pages with no record, list it under "needs the owner or a measurement".

---

## G3. First screen: two products, a hardware table

**Outcome:** the first screen of the README and of the site shows the 80B model on a 24 GB Mac and the Qwen4 coding
worker on a 48 GB Mac as equals, with a table that says which Mac runs what.

**Files**
- Modify: `README.md` (8-9 and 33-59: from "Red Lite runs" to the end of the first chart), `site/index.html` (6-7, 12-13, 19-20, 27, 33, 342-352, the fit section at 506-531 search `id="fit"`, fit entries 905-909), `tests/test_public_text.py`.
- Create: `docs/img/social-preview.svg`. Replace: `docs/img/social-preview.png`.

**Interfaces**
- Consumes: `flat`, `read`, `HEADLINES`, `NOTE` from G1 and G2.

**Decisions**
- Logo, badges, navigation, author line and every section from "## Install" on stay.
- The speeds of the Qwen4 bullet are from 23 December 2026, one day before release 0.11.0: say the date, not the release.

**README, lines 8-9:**

```html
  <b>Qwen3-Next-80B on a 24 GiB Mac. A local Qwen4 coding worker on a 48 GiB Mac.</b><br>
  Native Metal runtimes written for these models.<br>
```

**README, replacing lines 33-55** (the intro, the bullets and G2's `NOTE` paragraph). The block below is the whole new
text: G2's llama.cpp comparison of the 80B case is not repeated here, it stays in the FAQ.

```
Red Lite runs large Qwen mixture-of-experts models locally on Apple Silicon Macs: a native engine in C, Objective-C
and Metal, in the spirit of antirez's [DwarfStar](https://dwarfstar.sh/). It does two things, depending on your Mac.

- **An 80B model on a 24 GiB Mac.** Qwen3-Next-80B-A3B or Qwen3-Coder-Next: 80 billion parameters, about 3 billion
  used per token, the experts streamed from the SSD. With file F2 on an M4 Pro (4 October 2026): 34 tok/s with the
  default settings; 45, and 49–58 with MTP, after raising macOS's GPU memory limit with `sudo`
  (`redlite gpu-limit`).†
- **A local coding worker on a 48 GiB Mac.** Qwen4-35B-A3B on Red Lite's own Metal server, with reasoning and tool
  calls: `redlite delegate --native` hands it one coding task, and a Claude Code skill lets a planner plan and review
  while the local model writes. With ISTA-DASLab's IQ3_S on an M4 Max (23 December 2026), writing code: 74.6 tok/s
  without MTP drafts and 98 with two; llama.cpp 3a4d304, the same day and file: 76.2 and 111. llama.cpp stays the
  default engine of `redlite serve --qwen4`.

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

| Your Mac | Qwen3-Next 80B / Coder | Qwen4 35B worker | Measured on |
| --- | --- | --- | --- |
| 16 GiB | runs from the SSD, not validated | not tried | one user report (release 0.9.4) |
| 24 GiB | yes | not measured | M4 Pro 24 GiB, until 2026-12-20 |
| 32–36 GiB | should work, not measured | not measured | none |
| 48 GiB | yes, every expert resident | yes | M4 Max 48 GiB |
| 64 GiB or more | should work, not measured | not measured | none |

The project has only tested M4 chips. M1, M2 and M3 have never run it.

Also:
- **Better 2-bit files:** <the existing bullet, unchanged>
- **Checked against llama.cpp** <the existing bullet, unchanged>
- **A local OpenAI-compatible server:** <the existing bullet, unchanged>
- **The model's full 262K context:** <the existing bullet, unchanged>
```
"<the existing bullet, unchanged>" means: keep that bullet's current words; delete the Qwen4 bullet (the second
product replaces it) and the old 80B bullet. After the existing `decode_m4pro.svg` paragraph add:

```html
<p align="center">
  <img src="docs/img/qwen4_engines_decode.svg" alt="Qwen4 decode speed on the M4 Max 48 GiB by number of MTP drafts, Red Lite's native runtime and llama.cpp">
</p>
```

**Site, exact strings:**

| Where | New |
| --- | --- |
| `<title>` | `DwarfStar Red Lite: Qwen3-Next 80B on a 24 GB Mac, a Qwen4 coding worker on 48 GB` |
| meta description | `A DwarfStar-inspired local LLM runtime for Apple Silicon. Runs Qwen3-Next-80B-A3B and Qwen3-Coder-Next on a 24 GB Mac with experts streamed from the SSD, and Qwen4-35B-A3B as a local coding worker with its own Metal server on a 48 GB Mac. OpenAI-compatible API. Open source, MIT.` |
| `og:title`, `twitter:title` | `DwarfStar Red Lite: 80B on a 24 GB Mac, a Qwen4 coding worker on 48 GB` |
| `og:description` | `Qwen3-Next 80B on a 24 GB Mac with experts streamed from the SSD; Qwen4-35B-A3B as a local coding worker on a 48 GB Mac. Native Metal, OpenAI-compatible server.` |
| `twitter:description` | `80B on a 24 GB Mac, a local Qwen4 coding worker on 48 GB. Native Metal, OpenAI-compatible server.` |
| JSON-LD `description` (line 27) | `A local LLM runtime for Apple Silicon that runs Qwen3-Next-80B-A3B and Qwen3-Coder-Next on Macs with 24 GB of memory and Qwen4-35B-A3B as a coding sub-agent on Macs with 48 GB, in native Metal, inspired by DwarfStar.` |
| JSON-LD `keywords` | the existing list plus `Qwen4` |
| eyebrow | `<b>Red Lite</b> · local inference on 24 GB and 48 GB Macs` |
| h1 | `<h1>Run an <em>80B</em> model on a 24&nbsp;GB Mac.<br>Or a <em>Qwen4</em> coding worker on 48&nbsp;GB.</h1>` |
| lede | `DwarfStar Red Lite is a narrow C, Objective-C and Metal engine for a few Qwen models. On 24 GB it streams the experts of an 80B model from the SSD; on 48 GB it serves Qwen4-35B-A3B to your coding agent, with reasoning and tool calls. Both behind an OpenAI-compatible API.` |
| supported | `SUPPORTED: <b>QWEN3-NEXT 80B</b> · <b>QWEN3-CODER-NEXT</b> · <b>QWEN4 35B</b> · MIT LICENSE · C / OBJECTIVE-C / METAL · <b>80B ON 24GB</b> · <b>262K CONTEXT</b>` |

In the fit section, before `<div class="fit">`, add the README's table as HTML, with the markup the benchmarks table
uses (`<div class="table-scroll"><table><thead><tr><th>...`), headings `YOUR MAC`, `QWEN3-NEXT 80B / CODER`,
`QWEN4 35B WORKER`, `MEASURED ON`, the same five rows with "GB" for "GiB". No speeds in it.

Append to each fit entry's `d`:

| Entry | Sentence |
| --- | --- |
| `"16"` | ` Qwen4 has not been tried on 16 GB.` |
| `"24"` | ` Qwen4 has not been measured on 24 GB.` |
| `"32"` | ` With --native, Qwen4 would start with a 4 GiB expert cache and a 65,536-token context (not measured).` |
| `"48"` | ` For Qwen4 as a coding worker: redlite download qwen4-ista-iq3s, redlite download qwen4-table, then redlite delegate --native --build ista-iq3s.` |
| `"64"` | ` Qwen4 has not been measured on 64 GB.` |

**Social card.** `docs/img/social-preview.svg`, `viewBox="0 0 1280 640"`, `width="1280" height="640"`: background
`#0A0D18`; `<image href="logo.svg" x="80" y="170" width="300" height="300"/>`; text from x=440, font
`-apple-system, Helvetica, sans-serif`: "DwarfStar Red Lite" (y=230, 72px bold, `#E9EBF4`); "Qwen3-Next 80B on a 24 GB
Mac." (y=330, 40px, `#FFB070`); "A Qwen4 coding worker on 48 GB." (y=390, 40px, `#FFB070`); "Native Metal runtimes
written for these models." (y=460, 30px, `#9AA1B9`); "github.com/alfofire2/dwarfstar-red-lite" (y=550, 28px,
`#8C88A3`). Render it with headless Chrome, which needs no lock:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=1 --window-size=1280,640 \
  --screenshot="$PWD/docs/img/social-preview.png" "file://$PWD/docs/img/social-preview.svg"
```

### Steps

- [ ] Create `dev88/first-screen` from `main` with G1 and G2 in it.
- [ ] Add to `tests/test_public_text.py` (with `import hashlib` among the imports), and replace the first `HEADLINES` entry with `("README.md", "A local coding worker on a 48 GiB Mac")`:

  ```python
  class FirstScreenTests(unittest.TestCase):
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
          self.assertIn("on 48 GB", read("docs/img/social-preview.svg"))
          png = (ROOT / "docs/img/social-preview.png").read_bytes()
          self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (1280, 640))
          # the card of release 0.11.0 has the same size: a card that was not rendered again must not pass
          self.assertNotEqual(hashlib.sha256(png).hexdigest(),
                              "c36c40370470d8d880ada53bea6de3b5492867386445d256a77b1bd2cdf0ba44")
  ```
- [ ] Run: the three tests FAIL.
- [ ] Make the README changes, then the site changes, then the card. Run: `OK`.
- [ ] Open the PNG and look: no clipped or overlapping text. If headless Chrome is not available, leave the PNG as it
  is and report `partial` (the third test then fails, as it must).
- [ ] Build the site and take two tall screenshots of the whole page (the hardware table is far below the first screen):

  ```bash
  mkdir -p "$DEV88_OUT/G3" && cp docs/img/social-preview.png "$DEV88_OUT/G3/"
  "$PY" scripts/dev/build_site.py "$DEV88_OUT/G/_site"
  for size in 1280,9000 500,12000; do
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --hide-scrollbars \
      --force-device-scale-factor=1 --window-size=$size \
      --screenshot="$DEV88_OUT/G3/site-${size%,*}.png" "file://$DEV88_OUT/G/_site/index.html"
  done
  ```
  Neither the headline nor the hardware table may be cut off or widen the page.
- [ ] Add the G3 section to the result page; commit: `dev88: first screen shows the 24 GiB model and the 48 GiB coding worker`.

**Acceptance:** loop command `OK`; `test_readme_keeps_the_nav_anchors` `ok`; `site-1280.png`, `site-500.png` and
`social-preview.png` in `$DEV88_OUT/G3/`.

**Traps**
- `--force-device-scale-factor=1` matters: without it a Retina Mac writes 2560x1280.
- The card's GitHub and social previews are cached by the sites that show them; nothing to do, do not rename the file (`og:image` names it).
- The `"24"` fit entry and others are single lines: the test reads one line per entry. Keep them so.

**Result page.** Section "G3": the sources of the two bullets (`m4pro-dev61-streaming.json`,
`m4max-48gb-dev58-dense-precision.json`, `docs/REDLITE_DEV87_ENGINES.md:55`); "Scope boundary": text and one image;
nothing measured; the owner decides the merge.

---

## G4. Tested shortest quick starts

**Outcome:** the two command blocks at the top of "Install" have each been run once from a clean shell, the output is
kept, and the site's quick commands say the same about MTP.

**Files**
- Modify: `README.md` (the Homebrew block at 63-71 and its following paragraph; the tarball block at 84-91), `site/index.html` (495, search `redlite download mtp`; the fit entry `"24"`, 906), `tests/test_public_text.py`.
- Create (outside git): `$DEV88_OUT/G4/quickstart-a.sh`, `quickstart-b.sh` and their logs.

**Decisions**
- Order under `## Install`: the sentence "Both quick starts use Homebrew (from release 0.5.5; no compiler, no source
  checkout)." (it replaces the old lead "**With Homebrew** ..."), lead A, block A, the MTP and doctor sentences, lead B,
  block B, the line about stopping the server, the Command Line Tools paragraph (unchanged), the tarball, the source.
- Block A, preceded by the line `<!-- quickstart:a -->` directly above its fence, under a bold lead "**Qwen3-Next 80B, one chat** (24 GiB or more):"

  ```bash
  brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite
  brew trust --tap alfofire2/redlite        # newer Homebrew asks to trust a third-party tap once
  brew install redlite
  redlite download 24gb                     # Red Lite F2 (19.3 GB)
  redlite chat
  ```
- Block B, marked `<!-- quickstart:b -->`, lead "**Qwen4 as a local coding worker** (48 GiB):"

  ```bash
  brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite
  brew trust --tap alfofire2/redlite
  brew install redlite node
  npm install -g @earendil-works/pi-coding-agent
  redlite download qwen4-ista-iq3s          # 16.6 GB, ISTA-DASLab's IQ3_S
  redlite download qwen4-table              # 11.5 GB, the n-gram table that build does not carry
  redlite delegate --native --build ista-iq3s --cwd PATH/TO/PROJECT "the task, and how to verify it"
  ```
- The MTP download leaves the block and becomes one sentence after block A: "`redlite download mtp` adds speculative decoding when every expert is resident (on 24 GiB, after raising the GPU limit; see *Faster answers with MTP*)." (README:110-111.) `redlite doctor` moves into the sentence "If something fails, `redlite doctor` says what is missing."
- The line under block B, exact: "The server `delegate` starts stays loaded (26.2 GiB at the 131,072-token context, M4 Max) until you stop it: `kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)`." (`docs/REDLITE_DEV87_CONTEXT.md`; the native server has no idle unload in 0.11.0.)
- Site, same rule for MTP: in step 2 the comment of `redlite download mtp` becomes `# 2.4 GB, used only with every expert resident`; in the fit entry `"24"` the command `c` becomes `redlite download 24gb && redlite chat`, and in its `d` "with MTP." becomes "with MTP (redlite download mtp).".
- The tarball block gains, before `redlite doctor`, the Hugging Face CLI that `redlite download` needs and that Homebrew would have installed:

  ```bash
  python3 -m venv ~/.redlite/venv && ~/.redlite/venv/bin/pip install -U huggingface_hub
  export PATH="$HOME/.redlite/venv/bin:$PATH"   # redlite download calls hf
  ```
- The run uses the release tarball of v0.11.0. The Homebrew lines are run only if the owner has said in the chat that redlite may be installed with Homebrew on this Mac; otherwise the result page says "Homebrew path: not run".
- The only downloads are `redlite-0.11.0-macos-arm64.tar.gz` and its `.sha256` from the v0.11.0 release of this repository, into `$DEV88_OUT/G4/`, and the `huggingface_hub` package into a temporary venv. No model is downloaded and nothing is installed globally (`npm install -g` is not run: record `pi --version`).
- Files: `$MODEL` and `$PLE` are on disk. The F2 file of block A is **not** on disk (19.3 GB). Do not download it unless the owner says so; run block A's chat on `$REDLITE_MAIN/models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf` instead and record "chat on F2: not run".

**Proving the download commands without downloading** (keep this output): run them with the release tarball's launcher
and an empty models folder (the `note` of `qwen4-ista-iq3s` appears only when no n-gram table is present; in the two
script logs, where the table is linked, there is none):

```bash
cd "$DEV88_OUT/G4" && tar -xzf redlite-0.11.0-macos-arm64.tar.gz
python3 -m venv venv-hf && venv-hf/bin/pip install -U huggingface_hub
for n in 24gb qwen4-ista-iq3s qwen4-table; do
  env REDLITE_MODELS="$(mktemp -d)" PATH="$PWD/venv-hf/bin:$PATH" \
      PYTHONPATH="$PWD/redlite-0.11.0-macos-arm64/python" python3 -m redlite.cli download $n --dry-run
done > downloads.log 2>&1
```

Each of the three must print

| NAME | `variant :` starts | `command :` contains |
| --- | --- | --- |
| `24gb` | `redlite_f2 (19.3 GB` | `alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF Qwen3-Next-80B-A3B-Instruct-RedLite-F2.gguf` |
| `qwen4-ista-iq3s` | `qwen4_ista_iq3s (16.6 GB` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, `--local-dir .../qwen4/ISTA-IQ3_S`, then a `note` naming `qwen4-table` |
| `qwen4-table` | `qwen4_table (11.5 GB` | `unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` |

and the file exists where the command says:
`curl -s -o /dev/null -w '%{http_code}\n' -I https://huggingface.co/REPO/resolve/main/FILE` prints `200` or `302`.

### Steps

- [ ] Add to `tests/test_public_text.py`:

  ```python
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
          after_b = read("README.md").split("<!-- quickstart:b -->")[1].split("```", 2)[2][:600]
          self.assertIn("kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)", after_b)
          entry = re.search(r'^\s+"24": \{.*$', read("site/index.html"), re.M).group(0)
          self.assertNotIn("download mtp &&", entry)
  ```
- [ ] Run: FAILS on mark `a`. Edit the README and the two places of the site. Run: `OK`.
- [ ] Download the two release files; `shasum -a 256 -c` prints `OK`.
- [ ] Before any server: `curl -s 127.0.0.1:8080/health` prints nothing. If something answers, stop and report: it is not yours to stop, and `delegate` would use it.
- [ ] Write the two scripts. Each makes a temporary `HOME`, links the model files into it, and runs the tarball lines of the README followed by the quick-start lines after `brew install`, with `--dry-run` added to the `download` lines. Script B, in full (A is the same with its own links, `printf 'Explain in one sentence why the sky is blue.\n/quit\n' | redlite chat`, and no server to stop):

  ```bash
  # run as  $GPU env -i HOME="$H" TERM=xterm PATH="$TOOLS:/usr/bin:/bin:/usr/sbin:/sbin" \
  #     zsh -f "$DEV88_OUT/G4/quickstart-b.sh" "$DEV88_OUT/G4" "$MODEL" "$PLE"
  # H=$(mktemp -d); TOOLS = the folders of python3 (3.10 or later), node, pi (command -v)
  set -ex
  mkdir -p ~/.redlite/models/qwen4/ISTA-IQ3_S ~/.redlite/models/qwen4/UD-Q4_K_XL ~/project ~/dl
  ln -s "$2" ~/.redlite/models/qwen4/ISTA-IQ3_S/
  ln -s "$3" ~/.redlite/models/qwen4/UD-Q4_K_XL/
  cp "$1"/redlite-0.11.0-macos-arm64.tar.gz* ~/dl/ && cd ~/dl
  shasum -a 256 -c redlite-0.11.0-macos-arm64.tar.gz.sha256
  tar -xzf redlite-0.11.0-macos-arm64.tar.gz
  export PATH="$PWD/redlite-0.11.0-macos-arm64/bin:$PATH"
  alias redlite="PYTHONPATH=$PWD/redlite-0.11.0-macos-arm64/python python3 -m redlite.cli"
  python3 -m venv ~/.redlite/venv && ~/.redlite/venv/bin/pip install -U huggingface_hub
  export PATH="$HOME/.redlite/venv/bin:$PATH"
  redlite doctor
  pi --version
  redlite download qwen4-ista-iq3s --dry-run
  redlite download qwen4-table --dry-run
  cd ~/project
  printf 'def add(a, b):\n    return a - b\n' > calc.py
  printf 'import unittest\nfrom calc import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n' > test_calc.py
  set +e
  redlite delegate --native --build ista-iq3s --cwd ~/project "calc.add returns the wrong result. Fix it. Verify with: python3 -m unittest -q"
  echo "delegate exit $?"
  python3 -m unittest -q; echo "tests exit $?"
  pid=$(lsof -ti tcp:8080 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid     # the server this script started
  ```
- [ ] Run both through `$GPU` in the background, output into `$DEV88_OUT/G4/quickstart-a.log` and `-b.log`.
- [ ] Run the download checks above, then the `curl` check of each file, appending to `$DEV88_OUT/G4/downloads.log`.
- [ ] If a line fails as written, fix the README line, copy the fixed line into the script, and run that script again.
  The script never differs from the README in any other way. A failure that needs a code change: stop and report.
- [ ] Add the G4 section to the result page; commit: `dev88: two quick starts, each run once from a clean shell`.

**Acceptance:** A's log shows `[redlite] model ...IQ2_XXS.gguf` (or F2 if the owner allowed the download), one
answer and a clean exit; B's log shows `DELEGATE DONE`, `delegate exit 0` and `tests exit 0`; `downloads.log` shows
the three variants and a `200` or `302` per file; `curl -s 127.0.0.1:8080/health` prints nothing afterwards.

**Traps**
- A clean `PATH` finds `/usr/bin/python3`, which is 3.9 with Apple's Command Line Tools; the launcher needs 3.10 (`pyproject.toml`). Put a 3.10+ `python3` first and keep the README's "Python 3.10 or later".
- `redlite download --dry-run` still needs `hf` on `PATH` and creates the target folder.
- On a 48 GiB Mac `redlite chat` picks the best file present, not necessarily the one just downloaded: the temporary `HOME` holds only the file under test.
- Homebrew refuses to build when the Command Line Tools are older than macOS (README, the paragraph that starts "The formula installs prebuilt binaries"); fixing that needs `sudo`: stop, do not try.
- `delegate` leaves its server running; kill only the PID listening on the port your script opened.
- A shell alias works in a `zsh -f` script; in `bash` it would need `shopt -s expand_aliases`.

**Result page.** Section "G4": machine, date, macOS, which lines were run as written and which not (Homebrew, F2,
`npm`, the downloads), the last lines of both logs with the temporary home written as `$H`. These runs check commands:
no speed is quoted from them.

---

## G5. README split

**Outcome:** the README is about 260 lines and everything it held is one link away, word for word.

**Files**
- Create: the eight pages of the table below. Modify: `README.md`, `docs/DS4_ADAPTATION.md`, `docs/README.md`, `tests/test_public_text.py`.

**Decisions.** What goes where, by search string in the README after G4:

| From the README | To |
| --- | --- |
| "The formula installs prebuilt binaries" (the Command Line Tools paragraph), "**Without Homebrew: the release tarball**", "**From source:**" | `docs/INSTALL.md` |
| "**Faster answers with MTP", "**24 GiB Macs: raise the GPU limit", "**Long contexts in less memory" | `docs/USAGE.md` |
| "**Coding agents" up to "**Qwen4-35B-A3B, a local coding sub-agent" | `docs/CODING_AGENTS.md` |
| "**Qwen4-35B-A3B, a local coding sub-agent" up to the steering paragraph | `docs/QWEN4.md` |
| steering, F2, state directory, G2, chat defaults, sampler and server paragraphs; "## What runs", "### Two runtimes" | `docs/USAGE.md` |
| "## Measured performance": the `<p>` with the two M4 Max charts, the summary bullet "**Qwen4-35B-A3B as a sub-agent**", and everything after the summary bullets | `docs/PERFORMANCE_RECORDS.md` |
| "## Correctness" | `docs/CORRECTNESS.md` |
| "## Tools", "# Launcher (0.2)", "## Launcher (0.2): requirements and quick start", "## CLI", "## What is and is not validated" | `docs/LAUNCHER.md` |
| "## The name, and DwarfStar" | the end of `docs/DS4_ADAPTATION.md` |
| "## Development" | `docs/DEVELOPMENT.md` |

The README keeps, in this order: header, first screen, `## Install` (the two quick starts with their sentences, the
line "If `brew install` says the Command Line Tools are too old, see" linking `docs/INSTALL.md`, one paragraph each on
the tarball and the source build linking the same page, a line linking `USAGE.md`, `CODING_AGENTS.md`, `QWEN4.md`),
`## Measured performance` (the remaining summary bullets and the line
`Charts: [decode](docs/img/decode_m4max.svg), [ingestion](docs/img/prefill_m4max.svg).`), `## FAQ` (whole, it holds the
comparisons), `## Limits` (whole), `## Problems?`, `## More` (one table: page, what it holds), `## License`.

With FAQ and Limits whole this comes to about 260 lines (an estimate from the section sizes at `ee851cb`). If it ends
above 270, report the count and what is left; do not cut or reword to fit.

- Each new page starts with `# ` and a title ("Installing Red Lite", "Using the native runtime", "Coding agents", "Qwen4-35B-A3B", "Performance records", "Correctness", "The launcher and the CLI", "Development") and one sentence saying it was part of the README. A page that carries `†` has the `NOTE` paragraph right after that sentence (`test_24gib_speeds_are_dated` wants it before the first such number).
- Moved text is not reworded. Only links change: `docs/img/x.svg` becomes `img/x.svg`, `docs/X.md` becomes `X.md`, `LICENSE` and other root files become `../LICENSE`, an in-page `#install` becomes `../README.md#install`. A "see above" that now points to another page gets a link.
- `docs/README.md`: one row per new page in the "Start here" table.

### Steps

- [ ] Create `dev88/readme-split` from the head of `dev88/first-screen`; `cp README.md "$DEV88_OUT/G5/README.before.md"`.
- [ ] Add to `tests/test_public_text.py`:

  ```python
  class SplitReadmeTests(unittest.TestCase):
      def test_readme_is_short_and_links_every_moved_page(self):
          text = read("README.md")
          self.assertLessEqual(len(text.splitlines()), 270)
          for name in ("INSTALL", "USAGE", "CODING_AGENTS", "QWEN4", "PERFORMANCE_RECORDS", "CORRECTNESS",
                       "LAUNCHER", "DEVELOPMENT"):
              self.assertIn(f"docs/{name}.md", text)
              self.assertIn(f"{name}.md", read("docs/README.md"))
  ```
- [ ] Run: FAILS. Move the text. Run the loop: `OK`, including the launcher test (it now finds its section in `docs/LAUNCHER.md`) and the fragment check.
- [ ] Check that nothing was lost:

  ```bash
  python3 - "$DEV88_OUT/G5/README.before.md" <<'EOF'
  import pathlib, re, sys
  def norm(line):
      return re.sub(r'(\]\(|src="|href=")(?:\.\./|docs/)', r'\1', line).strip()
  new = ["README.md", "docs/DS4_ADAPTATION.md"] + [f"docs/{n}.md" for n in ("INSTALL", "USAGE", "CODING_AGENTS",
         "QWEN4", "PERFORMANCE_RECORDS", "CORRECTNESS", "LAUNCHER", "DEVELOPMENT")]
  have = {norm(l) for f in new for l in pathlib.Path(f).read_text().split("\n")}
  missing = [l for l in pathlib.Path(sys.argv[1]).read_text().split("\n") if l.strip() and norm(l) not in have]
  print(len(missing)); print("\n".join(missing))
  EOF
  ```
  Every line it prints is one you changed on purpose (a link, a "see above"): copy them with their replacements into the result page. Any other line: put it back.
- [ ] Add the G5 section to the result page with the map above; commit: `dev88: README split into guides under docs/`.

**Acceptance:** `wc -l README.md` between 180 and 270; the loop command `OK`; the lines printed by the check are all in
the result page.

**Traps**
- `test_every_documented_redlite_command_parses` asserts more than 30 commands across the public pages: it fails if a page holding commands is missing from `PUBLIC`.
- Links from outside the repository (model cards, posts) to README anchors that move will land at the top of the page. List the moved anchors in the pull request text.
- A new page must not reuse `docs/ARCHITECTURE.md` or `docs/BENCHMARK.md`: they exist and say something else.

**Result page.** Section "G5": the map (heading or lead sentence, new page), the changed lines, "Scope boundary": moved,
not reworded, not re-verified.

---

## G6. SECURITY.md, CONTRIBUTING.md, a hardware report template

**Outcome:** someone can report a security problem privately, contribute knowing the rules, and send a hardware report
with everything needed.

**Files**
- Create: `SECURITY.md`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/hardware-report.yml`, `tests/test_community_files.py`.
- Modify: nothing else.

**Decisions**

`SECURITY.md`, in full:

```markdown
# Security

## Reporting a problem

Report a security problem through GitHub's private vulnerability reporting:
<https://github.com/alfofire2/dwarfstar-red-lite/security/advisories/new> (the repository's Security tab, "Report a
vulnerability"). Do not open a public issue for it. Say which version (`redlite --version`), which command or server,
and how to reproduce it. No response time is promised. Fixes go into the next release; only the latest release is
supported.

## What runs with what rights

- `redlite-server` and `redlite-qwen4-server` listen on 127.0.0.1 unless `--host` says otherwise. They speak plain
  HTTP: do not expose them to a network you do not trust.
- `--api-key-file FILE` makes every request but `GET /health` need the key. Without it, anyone who reaches the port
  can use the model. Only `redlite serve --qwen4 --native` refuses to listen beyond loopback without a key.
- `redlite delegate` lets the local model edit files and run commands through pi, with your user's rights. `--cwd`
  is where it starts, not a sandbox: its commands can read and change anything your user can.
- The model weights, llama.cpp and pi are third-party software: report their problems to their projects.
```

`CONTRIBUTING.md`, these sections in this order, with these contents:
1. "Build and test": `make test` (no model, no Metal needed); `ruff check redlite tests --select E9,F63,F7,F82`; `scripts/dev/local_ci.sh` (macOS or Linux; runs ruff, compileall, `make native`, `make sanitize`, `make test` and prints `LOCAL CI: PASS`), required before a merge; a change under `native/` also needs the model checks on Apple Silicon (`scripts/regress_m4.sh MODEL`, and for Qwen4 `scripts/dev/qwen4_metal_check.sh MODEL`).
2. "Changes": branch from `main`; one topic per pull request; no new dependency in `redlite/`; llama.cpp is an oracle and is never copied or linked into a runtime binary.
3. "The honesty rule": say "implemented", "tested without a model" and "measured" as three different things; a measurement names the machine, date, file and command; no claim for a machine it did not run on; an attempt that was reverted goes into `docs/WHAT_DID_NOT_WORK.md` with its number.
4. "Hardware reports": link `https://github.com/alfofire2/dwarfstar-red-lite/issues/new?template=hardware-report.yml`; list the six things it asks for.

`.github/ISSUE_TEMPLATE/hardware-report.yml`, in full:

```yaml
name: Hardware report
description: What Red Lite did on your Mac, working or not
title: "Hardware report: "
body:
  - type: markdown
    attributes:
      value: A report from a Mac we have not tested is useful even when everything works. Remove anything private (names, home paths) before you paste.
  - type: input
    id: mac_model
    attributes:
      label: Mac model and chip
      placeholder: MacBook Air, Apple M2
    validations:
      required: true
  - type: input
    id: memory
    attributes:
      label: Unified memory (GiB)
    validations:
      required: true
  - type: input
    id: macos
    attributes:
      label: macOS version
    validations:
      required: true
  - type: input
    id: model_file
    attributes:
      label: Model file
      placeholder: Qwen3-Next-80B-A3B-Instruct-RedLite-F2.gguf
    validations:
      required: true
  - type: textarea
    id: command
    attributes:
      label: Command you ran
      render: shell
    validations:
      required: true
  - type: textarea
    id: numbers
    attributes:
      label: Numbers and output
      description: The --stats line or the server log lines, and what went wrong if something did
      render: shell
    validations:
      required: true
  - type: textarea
    id: doctor
    attributes:
      label: Output of redlite doctor
      render: shell
```

### Steps

- [ ] Create `dev88/community-files` from `main`. Write `tests/test_community_files.py`:

  ```python
  import re
  import unittest
  from pathlib import Path

  ROOT = Path(__file__).resolve().parents[1]


  class CommunityFilesTests(unittest.TestCase):
      def test_security_policy_uses_private_reporting_and_no_address(self):
          text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
          self.assertIn("security/advisories/new", text)
          self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.\w+", text))

      def test_hardware_report_form_requires_the_six_things(self):
          form = (ROOT / ".github/ISSUE_TEMPLATE/hardware-report.yml").read_text(encoding="utf-8")
          fields = {m.group(1): part for part in form.split("\n  - type: ")
                    for m in [re.search(r"\n    id: (\w+)", part)] if m}
          for name in ("mac_model", "memory", "macos", "model_file", "command", "numbers"):
              self.assertIn("required: true", fields[name], name)

      def test_contributing_states_the_build_and_the_honesty_rule(self):
          text = re.sub(r"\s+", " ", (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8"))   # lines wrap
          for part in ("make test", "scripts/dev/local_ci.sh", "tested without a model", "hardware-report.yml"):
              self.assertIn(part, text)
  ```
- [ ] Run `PYTHONPATH=. python3 -m unittest tests.test_community_files -v`: three errors, files missing.
- [ ] Write the three files. Run: three `ok`. `ruby -ryaml -e 'YAML.load_file(ARGV[0]); puts "ok"' .github/ISSUE_TEMPLATE/hardware-report.yml` prints `ok`.
- [ ] Commit: `dev88: security policy, contributing guide, hardware report form`.

**Acceptance:** the two commands above; `make test` ends `OK`.

**Traps**
- The security link answers only after the owner enables private vulnerability reporting (Settings, Code security). Say so under "Open" in the report and in the pull request text.
- The issue form appears on GitHub only once it is on the default branch; it cannot be tried from the branch.
- This branch does not create `docs/REDLITE_DEV88_PUBLIC.md` (G1 does, on another branch): write the G6 paragraph in the report.

**Result page.** None on this branch. In `$DEV88_OUT/G6/report.md`, field "Shared files": a "G6" paragraph for the
result page (the three files; nothing measured; reporting must be enabled by the owner); for README "Problems?": link
the hardware report form; CHANGELOG, under Unreleased: "Community files: SECURITY.md, CONTRIBUTING.md, a hardware
report form."
