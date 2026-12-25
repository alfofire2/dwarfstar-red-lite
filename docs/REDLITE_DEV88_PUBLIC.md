# Red Lite dev88: the public text

Track G of the dev88 plan (`docs/REDLITE_DEV88_PLAN_G_PUBLIC.md`): what the README and the site say, and whether it
is true today.

## Scope boundary

Text only, in `README.md`, `site/index.html`, `docs/FINDINGS.md` and `docs/MEMORY.md`, plus their tests. Every changed
sentence was checked against a file in the repository. Nothing was measured and nothing ran on the GPU. A second
reader has not yet checked the items against their sources (the plan asks for one before the merge).

`tests/test_public_text.py` fails when an old sentence comes back, when a documented `redlite` command no longer
parses, when the launcher quick start names another file than the one it downloads, when a source quick start loses its
clone line or when the runtime table stops limiting Qwen4 to the M4 Max. It also fails when a block that names the
M4 Pro and holds a tok/s figure or a benchmark table row lacks its mark and note (in Markdown each top-level list item
and each table row is taken on its own; nested sub-items share their parent's mark), or when a headline comparison
loses its llama.cpp commit or its date. A 24 GiB speed whose block does not name the M4 Pro, or that is given as a
percentage or a time, is not found this way: the known ones are listed by their words in `DATED_PLACES`, and a new one
goes unnoticed until its words are added there.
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
| 9, 10, 11 | README (two places), site fit check for 16 GB | 16 GiB is not measured by the project; one user report exists | `README.md:558-560` |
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

- Item 14's "for G2 and CG2 a few checks differ in near-ties": one of G2's three failures was a test for particular
  words in an answer, not a near-tie (`docs/REDLITE_DEV64_48GB.md:92-99`).
- Item 23's sentence on streamed expert types is about the Qwen3-Next file that page plans for. It does not describe
  the Qwen4 runtime, which has its own builds.
- "No images, no token counting" (README and site) still holds on this branch: track A is not in `main`.

## G2

Every headline speed now says on what file, machine and release or date it was measured and, where llama.cpp is
compared, at which commit. A dagger marks the M4 Pro speeds; its note says the machine is gone and that release
0.10.0 or later was never run on 24 GiB (`CHANGELOG.md:319` dates 0.10.0 to 2026-12-21, `README.md:188` the loss of
the machine to 2026-12-20). No number was measured. Line numbers below are those of this branch after the change.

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
- site:573-579: "agent sessions decode 15-25 % faster" is an M4 Max figure (`docs/FINDINGS.md:368-369`) in a
  paragraph whose only named machine is the M4 Pro.
- The launcher's preset table in the README has no dagger of its own: the sentence above it carries the mark.
- `docs/img/decode_m4pro.svg` is generated and carries no date inside the picture; the alt text and the note do.
- The plan's sentence "llama.cpp has since gained its own MoE expert cache" is about llama.cpp at the Qwen4 pin. No
  comparison with a current llama.cpp was run (plan section 6).

## Entries for shared files

**CHANGELOG.md**, under "Unreleased":

- Docs: README and site corrected (see `docs/REDLITE_DEV88_PUBLIC.md`).
- Docs: every headline speed names its file, machine, date and llama.cpp commit; M4 Pro speeds are marked as dated
  observations.

**CLAUDE.md**: nothing required by G1 or G2. Its first paragraph still says "one model family"; whether it follows the
public pages is the integrator's choice.

**docs/ROADMAP.md**, **docs/WHAT_DID_NOT_WORK.md**: nothing.
