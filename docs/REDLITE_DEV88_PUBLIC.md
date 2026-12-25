# Red Lite dev88: the public text

Track G of the dev88 plan (`docs/REDLITE_DEV88_PLAN_G_PUBLIC.md`): what the README and the site say, and whether it
is true today.

## Scope boundary

Text, in `README.md`, `site/index.html`, `docs/FINDINGS.md` and `docs/MEMORY.md`, plus their tests, and from G3 one
image, the social card (`docs/img/social-preview.svg` and `.png`). Every changed sentence was checked against a file in
the repository. For G1 to G3 nothing was measured and nothing ran on the GPU; G4 ran the two quick starts on the M4 Max
to check their commands, and no speed is quoted from those runs. G5 moved most of the README into pages under `docs/`:
moved, not reworded, not re-verified. The owner decides the merge of G3 and G5. For G1 and G2,
independent reviews checked the items against their sources; their minor findings are under *Reviewers' findings*. A second reader
then made an independent read of the whole diff against the sources (an Opus model, not the author of the text); what
it found is under *Second reader's findings*.

`tests/test_public_text.py` fails when an old sentence comes back, when a documented `redlite` command no longer
parses, when the launcher quick start names another file than the one it downloads, when a source quick start loses its
clone line or when the runtime table stops limiting Qwen4 to the M4 Max. It also fails when a block that names the
M4 Pro and holds a tok/s figure or a benchmark table row lacks its mark and note (in Markdown each top-level list item
and each table row is taken on its own; nested sub-items share their parent's mark), or when a headline comparison
loses its llama.cpp commit or its date. A 24 GiB speed whose block does not name the M4 Pro, or that is given as a
percentage or a time, is not found this way: those found so far are listed by their words in `DATED_PLACES`, and any
other goes unnoticed until its words are added there. On the site only `tr`, `p`, `li` and `details` elements, the
JSON-LD text lines and the fit-check lines are read: a speed in a `div`, a `figcaption` or an image's `alt` is not
seen. `docs/MEMORY.md` holds no block with an M4 Pro speed, so its note is checked by a test of its own.
`tests/test_site.py` now also checks `#fragment` links between built pages; it found no broken one.

## G1

Item numbers are those of the plan page. Line numbers in the sources are those of commit `21867bc`.

| # | Where | What changed | Source that settles it |
|---|---|---|---|
| 1 | README header | written for the Qwen models it runs | `native/redmetal_qwen4.m:1-6` |
| 2 | README FAQ and design list, site (four places and a heading) | a few Qwen models, not one model family | `native/redmetal_qwen4.m:1-6` |
| 3 | README (two places), site FAQ, FINDINGS 7 | llama.cpp checks run before a native change is merged, not on every change | `.github/workflows/ci.yml:3-5` (no model in CI), `CLAUDE.md:145-146` |
| 4 | README, MTP heading | every expert resident, not 48 GiB Macs | `docs/FINDINGS.md:90-91` |
| 5 | README, Qwen4 paragraph | "stronger coding agent" replaced by the hard-suite record | `docs/REDLITE_DEV86_QWEN4_PLAN.md:11,43-44`, `docs/REDLITE_DEV85_CODING_M4MAX.md:3,97-102` |
| 6, 7 | README FAQ, site FAQ (visible and JSON-LD) | MLX was measured; Ollama and LM Studio were not | `docs/REDLITE_DEV76_MLX_SAMEDAY.md:14-18`, `benchmarks/m4-dev76-mlx-sameday.json:3,6-31,41` |
| 8 | README FAQ | written for the Qwen models it runs | `native/redmetal_qwen4.m:1-6` |
| 9, 10, 11 | README (two places), site fit check for 16 GB | 16 GiB is not measured by the project; one user report exists | GitHub issue #80; `docs/WHAT_DID_NOT_WORK.md:346-347` |
| 12, 13 | README, Correctness; FINDINGS 7 | 60 checks, all passed for release 0.11.0 | `CHANGELOG.md:45-49`, `scripts/regress_m4.sh:89-117` (no skip only on the IQ2_XXS layout) |
| 14 | README, Limits | the list of checked files | `docs/REDLITE_DEV42_CODER_NEXT.md:25`, `docs/REDLITE_DEV54_QUANT_MIX.md:55`, `docs/REDLITE_DEV58_DENSE_PRECISION.md:65`, `docs/REDLITE_DEV64_48GB.md:92`, `docs/REDLITE_DEV85_CODING_M4MAX.md:67`, `CHANGELOG.md:782` |
| 15 | README, Problems | a user's M5 report is named | `docs/WHAT_DID_NOT_WORK.md:346` |
| 16 | README, launcher step 3 | downloads `bartowski-24gb`, the file the next steps use | `redlite/model_catalog.py:190,193` |
| 17 | README, from source and launcher step 1 | the clone step | `README.md:66` (the repository URL of the `brew tap` line) |
| 18 | README, CLI list | `redlite download [NAME]` | `redlite/cli.py:961` |
| 19 | site, "One engine, every interface" | all run on the same engine; the card names `serve --native` | `redlite/runner.py:47-52`, `redlite/cli.py:804-815` |
| 20 | site, architecture note | links the engine notes, promises no drawing | `docs/REDLITE_DEV18_ENGINE.md:1` |
| 21 | site, context answer | 30 GiB | `docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:64` |
| 22 | `docs/MEMORY.md`, default context | 4096 on the validated M4 Pro profile, 2048 on any other | `redlite/planner.py:47-57` |
| 23 | `docs/MEMORY.md`, Q4_K_M | native streaming exists, not for that file's experts | `README.md:541-545` |
| 24 | FINDINGS 6 | the 24 GiB numbers of release 0.9.3 | `benchmarks/m4pro-dev77-093.json:3,41-43,80,93` |
| 25 | FINDINGS 7 | it was the llama.cpp oracle that ran out of GPU memory | `docs/WHAT_DID_NOT_WORK.md:274` |
| 26 | README, What runs and the runtime table | Qwen4 is named; the runtime table gives its entry points and says it was validated on the M4 Max only | `README.md:175-181`, `CHANGELOG.md:319-322`, `redlite/cli.py:658-660` |

Two places differ from the plan's wording:

- **Item 5.** The plan dated both times "December 2026". CG2's 710 and 984 s were measured on 2026-10-20/21
  (`docs/REDLITE_DEV85_CODING_M4MAX.md:3`), and on Red Lite, not llama.cpp. The sentence gives each its own date.
- **Item 19.** With only the planned sentence, "All run on the same engine" would have covered plain
  `redlite serve`, which is the llama.cpp launcher (`redlite/cli.py:804-815`). The card now says
  `redlite serve --native`.

### Needs the owner or a measurement

Nothing here was changed. Line numbers are those of `ee851cb`.

- README:809, "a separately validated 48.41 GB Qwen3-Next run on a 16 GB M1": the repository does not say whose run it
  was.
- How many of the 60 regression checks pass on the IQ3_XXS file today (no record).
- `redlite/cli.py:671-672` suggests `redlite download qwen4-24gb`, a build never measured on 24 GiB (code, not text).
- `NOTICE.md` lists the Qwen3 pins only; whether the Qwen4 llama.cpp, pi and the model licences belong there.
- The GitHub repository description (outside the repository).
- README:825, what hosted CI runs: track F owns the CI text.
- site:592-595, `delegate`'s loop guard, tool-call timeout and retries: true, but tested with a fake pi only
  (`docs/REDLITE_DEV86_SUBAGENT.md`, its last section). Whether the site says so.
- site, search `matches its CPU reference`: the strict expert-set check failed on a second long text until its
  tolerance was raised to 2e-04 (`CHANGELOG.md:57-65`). Whether the site gives the lengths checked, as
  README:247-248 does.

### Seen and left as it is

- Item 23's sentence on streamed expert types is about the Qwen3-Next file that page plans for. It does not describe
  the Qwen4 runtime, which has its own builds.
- "No images, no token counting" (README and site) still holds on this branch: track A is not in `main`.

## G2

Every headline speed now says on what file, machine and release or date it was measured and, where llama.cpp is
compared, at which commit. A dagger marks the M4 Pro speeds; its note says the machine is gone and that release
0.10.0 or later was never run on 24 GiB (`CHANGELOG.md:319` dates 0.10.0 to 2026-12-21, `README.md:188` the loss of
the machine to 2026-12-20). No number was measured. Line numbers below are those of commit `2bb9bf9`.

| Changed place | What it says now | Record that settles it |
|---|---|---|
| README:41-45 | F2: 34 tok/s default; 45 and 49-58 with the limit raised (4 October 2026). IQ2_XXS: 32.5 and 46.0 in 0.5.0 (3 October), llama.cpp 36-38 (2 September) | `benchmarks/m4pro-dev61-streaming.json:3,33-44`, `m4max-48gb-dev58-dense-precision.json:3,6,75-80`, `m4pro-24gb-dev51-cache-sweep.json:4,9`, `m4pro-24gb-dev51-full-residency.json:4,5,9`, `m4pro-24gb-sweep-2026-09-02.json:2,18-20`, `third_party/README.md:7-9` |
| README:58 | 127,390 tokens read in 22 minutes, M4 Pro, CF2 | `docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:35` |
| README:253 | llama.cpp at 3a4d304 | `third_party/README.md:12-14`, `benchmarks/m4max-dev86-qwen4-files.json` (`engine`) |
| README:359 | F2's 34 tok/s dated | `benchmarks/m4pro-dev61-streaming.json:3,33-44` |
| README:375-379; site:46, 650-652 | 86.2 (0.5.0, 3 October) against 72.5 (30 September), llama.cpp 7798007a2, IQ2_XXS; 46.0 and 32.5 against 36-38 on the M4 Pro | `benchmarks/m4max-48gb-0.5.0.json:3,4,7`, `m4max-48gb-0.4.0.json:7,25`, and the M4 Pro records of row 1 |
| README:377-379; site:46, 650-652 | llama.cpp's own expert cache, `--moe-cache-mib`, is in none of these numbers | pinned checkout `.deps/llama.cpp-qwen4/common/arg.cpp:2764` (main checkout, not in git); no file under `redlite/` passes the option |
| README:443-446 | 90.9 against 69.3 the same day (0.9.2, 8 October), in 0.5.0 86.2 against 72.5; 97 tok/s with MTP in 0.5.0 | `benchmarks/charts.json:8,42-44,56`, `m4max-48gb-dev45-mtp.json:15`, `CHANGELOG.md:789` |
| site:42 | F2, 4 October 2026, the limit raised with sudo | as row 1 |
| site:54, 594-595, 668 | about 105 tok/s on code with UD-Q4_K_XL is llama.cpp 3a4d304, December 2026, M4 Max | `benchmarks/m4max-dev86-qwen4-speculation.json:130-133`, `docs/REDLITE_DEV86_SUBAGENT.md:278`, `docs/REDLITE_DEV86_QWEN4_PLAN.md:39` (105.9 and 106 on UD-Q4_K_XL), `third_party/README.md:12-14` |
| site:543-545 | M4 Pro rows dated 4 October 2026 | `benchmarks/m4pro-dev61-streaming.json:3,86-97`, `m4max-48gb-dev58-dense-precision.json:3,75-80` |
| site:544 | prefill of F2 with every expert resident: "not recorded" instead of "~360" | no record. The 360 in `benchmarks/m4max-48gb-0.5.0.json:16` is the 4 GiB cache; F2's 350 and 367 are too (`docs/REDLITE_DEV61_STREAMING_24GB.md:52-58`) |
| site:546-547 | M4 Max rows are release 0.5.0 (the 97 with MTP is its dev45 milestone) | `benchmarks/m4max-48gb-0.5.0.json:3,7-8`, `m4max-48gb-dev45-mtp.json:15` |
| site:551-556 | llama.cpp commit and both dates, then the note | as row "README:375-379" |
| README:47, 53, 64, 122, 127, 145, 151, 158, 310, 314, 361, 454, 456, 521, 522, 528, 568, 650, 826; site:915-916 | the dagger only, no number changed | the block quotes an M4 Pro speed |
| `docs/FINDINGS.md:13`, `docs/MEMORY.md:40` | the note | as the first paragraph |
| site:544, 642-643 | the F2 row with every expert resident and the visible 24 GB answer say the limit is raised with `sudo`; the answer also names F2 and 4 October 2026 | `README.md:123-124,360`, `benchmarks/m4pro-dev61-streaming.json:3,33-44` |
| README:281-282; site:616-617 | the same-day comparison names llama.cpp 3a4d304 and the M4 Max | `benchmarks/m4max-dev87-qwen4-engines.json:10`, `docs/REDLITE_DEV87_ENGINES.md:11`; M4 Max in the record's file name |

README:448-454 also got the dagger and the words "M4 Pro" on the IQ2_XXS bullet
(`benchmarks/m4pro-dev77-093.json:2-4` names the machine of release 0.9.3's numbers).

The number check of the plan page: every number on an added line of this package is in its tables or was on a removed
line, except 127,390 and 22 (`docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:35`) and the two commit hashes.

### Needs the owner or a measurement

- The prefill speed of F2 with every expert resident on a 24 GiB Mac: no record, and no 24 GiB Mac to make one.

### Seen and left as it is

- site, the Qwen4 answer (visible and JSON-LD) now reads "a pinned llama.cpp (llama.cpp 3a4d304, ...)". The wording
  is the plan page's; dropping the second "llama.cpp" is an edit of taste.
- `docs/REDLITE_DEV86_QWEN4_PLAN.md:720` calls the 105.2 tok/s run UD-Q4_K_XL; that run was llama.cpp on ISTA IQ3_S
  (the same page, lines 371-383, and `CHANGELOG.md:609-610`). UD-Q4_K_XL has its own figures, 97.8 in one run and
  105.9 in another on code (`docs/REDLITE_DEV86_SUBAGENT.md:268,278`), so the site's "about 105" is the higher one.
- The launcher's preset table in the README has no dagger of its own: the sentence above it carries the mark.
- `docs/img/decode_m4pro.svg` is generated and carries no date inside the picture; the alt text and the note do.
- The plan's sentence "llama.cpp has since gained its own MoE expert cache" is about llama.cpp at the Qwen4 pin. No
  comparison with a current llama.cpp was run (plan section 6).

## Reviewers' findings

Line numbers are those of commit `f3c1c51`.

| # | Where | What it says now | Record that settles it |
|---|---|---|---|
| 1 | README:164, 183, 255; FINDINGS:427 | all six tasks of the hard agent suite in both of two runs (CF2: 5 and 4 of 6), not "12 of 12 tasks" | `docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md:108`, `docs/REDLITE_DEV85_CODING_M4MAX.md:97-100`, `docs/REDLITE_DEV86_QWEN4_PLAN.md:43-44,975` |
| 2 | site:351 | the "SUPPORTED" line names Qwen4-35B-A3B | `README.md:182-187` |
| 3 | site:433, 466 | the diagram and its aria-label say `redlite serve --native` | `redlite/cli.py:811-833` |
| 4 | README:538 | the 60 of 60 run was on the M4 Max 48 GiB | `CHANGELOG.md:67-69` |
| 5 | README:561 | near-ties, and for G2 also one wording test | `docs/REDLITE_DEV64_48GB.md:92-99`, `docs/REDLITE_DEV85_CODING_M4MAX.md:67-74` |
| 6 | README:377, 455; site:46, 652 | the M4 Pro pair has release 0.5.0 and 3 October 2026; the launcher's 36-38 has llama.cpp 7798007a2 and 2 September 2026 | `benchmarks/m4pro-24gb-dev51-full-residency.json:4-5,17-18`, `m4pro-24gb-sweep-2026-09-02.json:2`, `third_party/README.md:7-9` |
| 7, 8, 9 | `tests/test_public_text.py`, this page | the FAQ marker no longer holds the hash it checks; README's "22 minutes" and "6-29 s per task" are pinned, and so is the note in `docs/MEMORY.md`; the scope boundary says what is not read | the test file |
| settled | README:52; site:577 | "15-25 % faster" is named as an M4 Max figure | `docs/FINDINGS.md:366-368` |

Left as it is, not settled here:

- README, Qwen4 paragraph: "no measurement shows it stronger on harder work" does not mention the Aider polyglot
  comparison (31.5 % against CG2's 59.8 %, thinking off), which its own record calls not a fair measure
  (`docs/REDLITE_DEV86_QWEN4_PLAN.md:51-53`). Whether to mention it is the owner's choice.
- site:433-441: the diagram's model box and aria-label name the Qwen3 files only (the first screen is G3's).
- CF2's "12 of 12 harder tasks" (README, site) is another suite, four tasks with three runs each
  (`docs/REDLITE_DEV63_CODER_QUANT_SAMPLING.md:32`), and was not changed.

## Second reader's findings

Line numbers are those of the commit that adds this table.

| # | Public text | What it says now | Record that settles it |
|---|---|---|---|
| 1 | site:913; README:582 | the 16 GB user report names the issue, the chip, the file (CF2), the release, the cache and the earlier crash | GitHub issue #80 (the report's body: hardware and model table, summary, sections 1 to 5); `docs/WHAT_DID_NOT_WORK.md:346-347` |
| 2 | README:287-288; site:618 | the native xhard runs had one draft, llama.cpp two; later native runs with two drafts passed 6 to 10 | `docs/REDLITE_DEV87_ENGINES.md:11-14,20-23`, `benchmarks/m4max-dev87-qwen4-engines.json:8-11`, `docs/REDLITE_DEV87_INDEXER.md:103-115` |
| 3 | README:183-186 | the hard-suite result names UD-Q4_K_XL on llama.cpp and both temperatures | `docs/REDLITE_DEV86_QWEN4_PLAN.md:43-46,973-975`, `docs/REDLITE_DEV85_CODING_M4MAX.md:90,97-100` |
| 4 | README:446-448 | the 0.5.0 pair is of different days, 3 October and 30 September | `benchmarks/m4max-48gb-0.5.0.json:4`, `m4max-48gb-0.4.0.json:5-7,25` |
| 5 | README:448; site:547 | 97 tok/s with MTP is the dev45 build, against 80.6 plain in the same runs | `benchmarks/m4max-48gb-dev45-mtp.json:3-4,15` |
| 6 | README:434, 436 | the launcher column names `serve --qwen4` and where Qwen4 was measured | `redlite/cli.py:665-667`, `README.md:183-190` |
| 7 | README:263-264 | llama.cpp's hard-suite runs were UD-Q4_K_XL, 6 of 6 twice in 286 and 291 s | `docs/REDLITE_DEV86_SUBAGENT.md:761-765` |
| 8 | README:383; site:46, 652 | the MLX comparison names both files and sizes | `docs/REDLITE_DEV76_MLX_SAMEDAY.md:9-11`, `docs/REDLITE_DEV63_CODER_QUANT_SAMPLING.md:78` |
| 9 | README:380; site:46, 652 | the launcher's 36-38 is dated 2 September 2026 | `benchmarks/m4pro-24gb-sweep-2026-09-02.json:2` |
| 10 | `docs/MEMORY.md:40`, `docs/FINDINGS.md:13` | the note says it covers the page's M4 Pro numbers, with no dagger | the two pages hold no dagger elsewhere |

The dev45 run is not dated in the text: its record carries no date (git dates its commit, `628f172`, 2026-10-02).

## G3

The first screen of the README and of the site now shows two things as equals: the 80B model on a 24 GiB Mac and the
Qwen4 coding worker on a 48 GiB Mac, with a table of what runs on which Mac. The social card was rendered again. An independent review read it; see *Reviewer's findings on G3 and G4*. Line numbers below are those of the commit that adds this section.

| Text | Record that settles it |
|---|---|
| 80B bullet: F2 on the M4 Pro, 4 October 2026, 34 tok/s | `benchmarks/m4pro-dev61-streaming.json:3,33-44` |
| 80B bullet: 45, and 49-58 with MTP, the limit raised | `benchmarks/m4max-48gb-dev58-dense-precision.json:3,75-80`, `docs/REDLITE_DEV61_STREAMING_24GB.md:73` |
| Qwen4 bullet: 74.6 and 98 against 76.2 and 111, code, ISTA IQ3_S, M4 Max, 23 December 2026, llama.cpp 3a4d304 | `docs/REDLITE_DEV87_ENGINES.md:55`, `benchmarks/charts.json:1264` |
| Qwen4 bullet: `delegate --native`, the Claude Code skill, llama.cpp the default engine | `README.md:203,236,256,447` |
| table, 16 GiB | `README.md:595-598` (issue #80) |
| table, 24 and 48 GiB | `README.md:199-201,586-593` |
| table, 32-36 and 64 GiB or more | the site's fit entries, unchanged in this: "not measured" |
| "M1, M2 and M3 have never run it" | `README.md:405,588` |
| fit entries 16, 24, 64 (Qwen4 not tried or not measured) | `README.md:199-201` |
| fit entry 32 (4 GiB cache, 65,536 context with `--native`) | `redlite/cli.py:713,778` |
| fit entry 48 (the three commands; `delegate` with `--cwd` and a task, and it needs pi) | `README.md:213,256` |

Three places differ from the plan page:

- The site's "SUPPORTED" line says `QWEN4-35B-A3B`, not the plan's `QWEN4 35B`: the full name is a reviewer's
  correction (row 2 of *Reviewers' findings*) that `test_site_first_screen_and_diagram_name_what_runs` pins.
- The wrapper of the hardware table carries `style="margin-bottom:28px"` (the fit grid's gap): without it the table
  touched the chip buttons. No CSS rule was added.
- The two tall screenshots of the plan cannot show the table: the scroll section grows with the window height. Two
  more were taken of a copy of the built page with that section hidden (`fit-index-1280.png`, `fit-index-500.png`).

Checked at 1280 and 500 px wide in headless Chrome: the page is not wider than the window and the headline is not
clipped. At 500 px the hardware table was 525 px in a 452 px box and scrolled sideways; after the reviewer's
finding its headers may wrap (an inline style, no CSS rule) and it measures 452 px in the 452 px box. The hero text
reaches both window edges, as it does on `main`.

### Needs the owner or a measurement

- The native run of 23 December had two drafts with `--mtp-pmin 0.9` (same line). The released default also gates the
  first draft at 0.7 (`redlite/runner.py:301`), so the bullet gives the date and no release.
- The launcher's "48.41 GB Qwen3-Next run on a 16 GB M1" is gone (second reader): if the run's author can be named, the
  sentence can come back with the name.

### Seen and left as it is

- site: the architecture diagram and its `aria-label` still name the Qwen3 files only; G3's part of the page does not
  include them.
- The comparison with llama.cpp on the 80B model left the first screen, as the plan page says; it stays in the FAQ and
  in *Two runtimes*.

### Reviewer's findings on G3 and G4

Line numbers in this table are those of the commit that adds it.

| Text | Record that settles it |
|---|---|
| README, Qwen4 bullet: one run per setting, llama.cpp drafts with a separate Q8_0 MTP head | `benchmarks/charts.json:1264`, `docs/REDLITE_DEV87_ENGINES.md:10-12` |
| README header and intro; site title, meta, og, twitter and JSON-LD descriptions, eyebrow, h1, lede; social card: two products, native Metal for a few Qwen models, 80B with about 3B active and streamed from the SSD, Qwen4 as a coding worker with reasoning, tool calls and an OpenAI API | `CLAUDE.md:8`, `README.md:219-233`, `docs/FINDINGS.md:93-96`, `native/redmetal_qwen4.m:1-6` |
| README, the added Qwen4 chart | `benchmarks/charts.json:1261-1264` |
| table and fit entries, 32-36 and 64 GiB or more: not measured | `site/index.html:927,929`; no record names such a Mac (`README.md:429`) |
| fit entry 32: the command downloads no MTP head, the text says MTP needs every expert resident | `README.md:153-155`, `docs/FINDINGS.md:93-96` |
| fit entry 48: `delegate` with `--cwd`, a task and pi | `redlite/cli.py:1249-1251`, `README.md:264` |
| README, tarball paragraph: keep the venv's `export` out of `~/.zshrc` | `redlite/cli.py:247-253` (only `download` calls `hf`) |

`tests/test_public_text.py` now also pins the five rows of the hardware table in the README and on the site, "Qwen4"
in the meta description and the h1, and the parts of the quick starts the reviewer could undo unnoticed.

## G4

The two command blocks at the top of "Install" were each run once from a clean shell: 2026-12-25, Apple M4 Max 48 GiB,
macOS 27.3.1, with the release tarball of v0.11.0 (`env -i`, `zsh -f`, a temporary `HOME`, under the GPU lock). The
Homebrew lines were not run (Homebrew path: not run). These runs check commands: no speed is quoted from them. An independent review read it; see *Reviewer's findings on G3 and G4*. Line numbers below are those of the commit that adds this section.

| Text | Record that settles it |
|---|---|
| README:88, Homebrew asks to trust a third-party tap | `docs/REDLITE_DEV88_PLAN_F_RELEASE.md:1011` |
| README:90, 105, 106, sizes 19.3, 16.6 and 11.5 GB | the dry runs below; `redlite/model_catalog.py:39,162-183` |
| README:94-95, MTP needs every expert resident | `README.md:151-156`, `docs/FINDINGS.md:93-96` |
| README:110, 26.2 GiB at a 131,072-token context, M4 Max | `docs/REDLITE_DEV87_CONTEXT.md:37` (26.15 GiB, the server's peak process footprint), `README.md:311` |
| README:128-129, the tarball needs the Hugging Face CLI | `redlite/cli.py:247-253`, `Formula/redlite.rb:10` |
| site:495, the MTP head is 2.4 GB and used only with every expert resident | `redlite/model_catalog.py:129`, `README.md:151-156` |
| site:926, the 24 GB command no longer downloads the MTP head | the same |

**Block A** (`quickstart-a.log`): the tarball lines, `redlite doctor`, `redlite download 24gb --dry-run`, then
`redlite chat` with the question piped in. The F2 file is not on disk and was not downloaded: chat on F2: not run; the
chat ran on Bartowski's IQ2_XXS. Last lines, the temporary home written as `$H`:

```
you> redlite> The sky appears blue because shorter blue wavelengths of sunlight are scattered more by air molecules
and particles in the atmosphere than other colors, a phenomenon known as Rayleigh scattering.
[redlite] model Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf (best native model in $H/.redlite/models for 48 GiB RAM)
chat exit 0
health after: []
```

(The answer is wrapped here; the launcher's `[redlite]` lines go to stderr and land after it in the log.)

**Block B** (`quickstart-b.log`): the tarball lines, `redlite doctor`, `pi --version` (1.3.0, already installed), both
downloads with `--dry-run`, then `redlite delegate --native --build ista-iq3s` on a two-file project with one wrong
operator. `delegate` started its own `redlite-qwen4-server` (context 131072, MTP at depth 2, `server-b.log`). Last
lines:

```
DELEGATE DONE
## The local model's report
Fixed `calc.py` ... Tests pass.
## Files changed (1)
 M calc.py
delegate exit 0
Ran 1 test in 0.000s
OK
tests exit 0
health after: []
```

The server was still listening after `delegate` returned; the script's last line stopped it. `footprint(1)`, sampled
every 5 s from outside the script, read 18 GB and then 25 GB for that server during this short task (field
observation; process footprint, without the mapped dense weights).

**Downloads** (`downloads.log`, nothing downloaded): with an empty models folder, `24gb`, `qwen4-ista-iq3s` (with the
`note` naming `qwen4-table`) and `qwen4-table` print the variant, repository and file the plan page expects, and a
`HEAD` request for each file answered 302.

**Not run:** `brew tap`, `brew trust`, `brew install`; `npm install -g`; any model download; the chat on F2; the
`xattr` line (macOS did not refuse a binary); `redlite download mtp`. The task and `--cwd` of block B are the script's
own in place of the README's placeholders. No 24 GiB Mac was available.

**Differs from the plan page:**

- The two release files were not downloaded again: the copies in the main checkout's `dist/` were used, after their
  sha256 matched the digests GitHub gives for the v0.11.0 assets (`95414bc7...` and `41d3f39b...`).
- In each temporary `HOME`, `~/.redlite` was a link to a folder under `$DEV88_OUT/G4/`, so that the venv lives there.
  The scripts themselves do not know it.
- A wrapper (`run.sh`) checked under the GPU lock that port 8080 was free before each script.

### Needs the owner or a measurement

- The Homebrew path of both blocks has not been run on this Mac.
- Block A says "24 GiB or more"; release 0.11.0 has not run on a 24 GiB Mac.

### Seen and left as it is

- README, `redlite delegate`, "It stays loaded": 24.6 GiB resident at a 65536 context, another measure than the 26.2
  GiB above.

## G5

The README is now 260 lines (930 before). The rest is in eight new pages under `docs/` and at the end of
`docs/DS4_ADAPTATION.md`. The text was cut by line ranges with a script, so it is the same text: **moved, not reworded,
not re-verified**. Nothing was measured and nothing ran on the GPU. An independent review read it and found three minor points, applied or listed below.

| From the README (heading or lead sentence) | To |
|---|---|
| "The formula installs prebuilt binaries", "Without Homebrew: the release tarball", "From source:" | `docs/INSTALL.md` |
| "Faster answers with MTP", "24 GiB Macs: raise the GPU limit", "Long contexts in less memory" and its "Details:" line | `docs/USAGE.md` |
| "Use with a coding agent" and its command block | `docs/CODING_AGENTS.md` |
| "Qwen4-35B-A3B, a local coding sub-agent" up to "Plan of the native port and all numbers" | `docs/QWEN4.md` |
| "Steering" to "Server.", "What runs", "Two runtimes" | `docs/USAGE.md` |
| The two M4 Max charts, the bullet "Qwen4-35B-A3B as a sub-agent", "Method." to the end of "Measured performance" | `docs/PERFORMANCE_RECORDS.md` |
| "Correctness" | `docs/CORRECTNESS.md` |
| "Tools", "Launcher (0.2)", its requirements and quick start, "CLI", "What is and is not validated" | `docs/LAUNCHER.md` |
| "The name, and DwarfStar" | the end of `docs/DS4_ADAPTATION.md` |
| "Development" | `docs/DEVELOPMENT.md` |

The README keeps the header, the first screen, "Install" (the two quick starts and pointers), the short part of
"Measured performance", "FAQ", "Limits", "Problems?", the new table "More" and "License".

### Changed lines

The check of the plan page (every non-blank line of the README before G5 is in the new README or in one of the pages,
links aside) prints these 11 lines and no other:

| Line before | Now |
|---|---|
| `limit; see *Faster answers with MTP*). If something fails, ...` | the name links `docs/USAGE.md` |
| ``- **Raised GPU limit:** with `sudo` (see *24 GiB Macs* above) ...`` | the name links `docs/USAGE.md`; "above" removed |
| `a 24 GB Mac, try this. More in *The name, and DwarfStar*.` | the name links `docs/DS4_ADAPTATION.md` |
| `... (Qwen4-35B-A3B has its own paragraph under [Install](#install)).` | `has its own [page](QWEN4.md)` (in `USAGE.md`) |
| `  [Install](#install).` (Limits, "The Qwen4 builds are listed under") | `[Qwen4-35B-A3B](docs/QWEN4.md)` |
| `[Limits](#limits)).` (M4 Pro, dev47 build) | `../README.md#limits` (in `PERFORMANCE_RECORDS.md`) |
| `runtime, see [Install](#install).` | `../README.md#install` (in `LAUNCHER.md`) |
| `This section covers the launcher. For the native runtime, see *Measured performance*,` | the three names are links; "above" removed |
| `*Correctness* and *Limits* above.` | the same sentence |
| `## Correctness` | the page title `# Correctness` |
| `## Development` | the page title `# Development` |

The other link changes are the ones the plan page lists (`docs/img/` to `img/`, `docs/X.md` to `X.md`, `NOTICE.md` to
`../NOTICE.md`), which the check reads as the same line.

New text, all of it pointers. Line numbers are those of the README at `00eaa0a`.

| New text | Where | Source that settles it |
|---|---|---|
| each page's title and "This page was part of the README." | the eight pages | this package |
| the dagger note, copied | `USAGE.md`, `CODING_AGENTS.md`, `PERFORMANCE_RECORDS.md`, `LAUNCHER.md` | `README.md:46-47` |
| "If `brew install` says the Command Line Tools are too old, see" | README, Install | `README.md:112-116` |
| the tarball paragraph | README, Install | `README.md:118-121` |
| the source paragraph | README, Install | `README.md:136-141` |
| "`$M` is the model path set under From source." (the variable is now defined on another page) | `USAGE.md`, after the steering commands | `README.md:143` |
| "More:" line and the table "More" | README | the pages themselves |
| "Charts: decode, ingestion." | README, Measured performance | `docs/img/decode_m4max.svg`, `docs/img/prefill_m4max.svg`, the plan page's G5 Decisions |
| one row per new page, and the README's row rewritten | `docs/README.md`, "Start here" | the pages themselves |

Three moved lines also lost their em dash after the review, as the track's rule asks of added lines: two empty table
cells in `PERFORMANCE_RECORDS.md` now hold a hyphen, and one dash in `USAGE.md` is a colon.

### Tests

`SplitReadmeTests` keeps the README at 270 lines or less and every new page linked from it and from the index. Two
changes to the older checks, both because text moved: the headline "Both engines on the same day" is now looked for in
`docs/QWEN4.md`, and a guide under `docs/` that carries daggers is checked as the README is (every block that holds an
M4 Pro speed is marked, and the page has the dagger note before the first one), not only for the undaggered page note.

### Anchors that moved

`#install`, `#faq`, `#measured-performance`, `#limits` and `#problems` stay. A link from outside to one of these now
lands at the top of the README; the pull request should list them: `#what-runs`, `#two-runtimes` (now `USAGE.md`);
`#correctness` (`CORRECTNESS.md`); `#tools`, `#launcher-02`, `#launcher-02-requirements-and-quick-start`,
`#requirements`, `#24-gb-configurations`, `#field-validated-m4-pro--24-gib-presets`, `#quick-start`,
`#1-install-the-red-lite-cli`, `#2-build-the-two-pinned-engines`, `#3-download-the-24-gb-profile`,
`#4-ask-the-planner-what-to-do`, `#5-run-locally`, `#6-start-an-openai-compatible-server`, `#cli`,
`#override-the-execution-path`, `#what-is-and-is-not-validated` (`LAUNCHER.md`); `#the-name-and-dwarfstar`,
`#why-not-just-call-this-a-dwarfstar-fork` (`DS4_ADAPTATION.md`); `#development` (`DEVELOPMENT.md`).

### Seen and left as it is

- `scripts/release.sh:203` pointed to "README, What a release carries"; that list is now in `docs/DEVELOPMENT.md`, and
  after the review the script's message names that page.
- The top of `docs/DS4_ADAPTATION.md`, which the README now links to, describes v0.2 ("Qwen3-Next only"). The second
  reader asked for a note under its title; the sections themselves are not updated.
- The commands in `docs/USAGE.md` that use `./bin/redlite` and `models/` assume a source checkout, as they did where
  they stood in the README, after "From source".
- The site's link "see the README" for the release tarball (`guide.html#install`) still works: the README's "Install"
  has the tarball paragraph and the link to `INSTALL.md`.
- The line numbers of the README in the sections above are those of their own commits.

### Second reader's findings on the split

The same read covered this package. Line numbers are those of the commit that adds this table.

| Finding | Public file and line | What it says now | Source that settles it |
|---|---|---|---|
| MAJOR 7 | `docs/DS4_ADAPTATION.md:3` | the sections down to the name section describe release 0.2 | `CHANGELOG.md`, "0.3.0" and "0.10.0" |
| MINOR 15 | `docs/CORRECTNESS.md:6` | the two files are named | `docs/REDLITE_DEV31_IQ3.md`, `scripts/regress_m4.sh:89-95` |
| BLOCKER 2, carried | `docs/LAUNCHER.md:202` | the sentence on the oversized Q4 path moved here | as in the table of G3 to G6 |

## Second reader's findings (G3 to G6)

A second reader read the three branches of G3 to G6 against their sources; what it found on the first screen and the
quick starts is here. Line numbers are those of the commit that adds this table.

| Finding | Public file and line | What it says now | Source that settles it |
|---|---|---|---|
| BLOCKER 2 | README:59 | M4 tested; no record of a run on M1, M2 or M3 | no record in the repository names one |
| BLOCKER 2 | README:878 | the oversized Q4 path has no field record here | searched `git log -S"48.41"`, `third_party/`, `NOTICE.md`, `docs/`: the sentence arrived with v0.2.0 (`84052c4`) and no document says whose run it was |
| MAJOR 3 | README:43, site:54 | what each Qwen4 figure measured, and the ten-task decode speeds | `docs/REDLITE_DEV87_ENGINES.md:27-28,44-60`, `docs/REDLITE_DEV87_GATE.md:197-206`, `benchmarks/charts.json:1261-1264` |
| MAJOR 4 | README:86 | what of the quick starts was run | section G4, "Not run" |
| MAJOR 5 | README:116 | 26.2 GiB is the peak footprint; mapped weights not in it | `docs/REDLITE_DEV87_CONTEXT.md:28-37` |
| MAJOR 6 | site:927,929 | 32 and 64 GB: should work, not measured | the table on the same page; no record names such a Mac |
| MINOR 10 | README:83 | prebuilt binaries, Command Line Tools, release 0.11.0 | the formula paragraph below it; `delegate --native` is from 0.11.0 (`CHANGELOG.md`, 0.11.0) |
| MINOR 11 | README:53, site:516 | the report is one M5 with Coder CF2 | `README.md`, "Below 24 GiB"; GitHub issue #80 |
| MINOR 12 | site:925 | the command loads what the report ran | the same; `redlite download coder` and `redlite chat --coder --cache-mib 2048` parse (`redlite/cli.py`) |
| MINOR 13 | site:510 | two Macs, or a user's report | the 16 GB entry, issue #80 |
| MINOR 14 | README:94 | who needs `brew trust` | `docs/REDLITE_DEV88_PLAN_F_RELEASE.md:1011` |

## Entries for shared files

G1 to G5: moved to `CHANGELOG.md`, under "Unreleased"; G5's sentence on user-facing results to `CLAUDE.md`, "Working
conventions".
