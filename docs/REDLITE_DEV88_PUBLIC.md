# Red Lite dev88: the public text

Track G of the dev88 plan (`docs/REDLITE_DEV88_PLAN_G_PUBLIC.md`): what the README and the site say, and whether it
is true today.

## Scope boundary

Text only, in `README.md`, `site/index.html`, `docs/FINDINGS.md` and `docs/MEMORY.md`, plus their tests. Every changed
sentence was checked against a file in the repository. Nothing was measured and nothing ran on the GPU. Independent
reviews checked the items against their sources; their minor findings are under *Reviewers' findings*. A second reader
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

## G6

Three community files, `SECURITY.md`, `CONTRIBUTING.md` and `.github/ISSUE_TEMPLATE/hardware-report.yml`, with
`tests/test_community_files.py`; `NOTICE.md` gained the IQ2_XXS grid. Nothing measured. Line numbers are those of the
commit that adds this section.

| Text | Record that settles it |
|---|---|
| SECURITY: `redlite --version` | `redlite/cli.py:1059` |
| SECURITY: no response time | a decision, `docs/REDLITE_DEV88_PLAN_G_PUBLIC.md`, G6 |
| SECURITY: `serve` and the native servers listen on 127.0.0.1, plain HTTP | `redlite/cli.py:1172`, `native/redlite_native_server.c:2515` |
| SECURITY: the key covers every request but the two health paths | `native/redlite_native_server.c:1557-1558,1631` |
| SECURITY: llama-server takes the key file, its web UI pages stay open | `redlite/cli.py:808-810`; `tools/server/server-http.cpp:328-356` of llama.cpp at 3a4d304 |
| SECURITY: no `Origin` or `Host` check | `native/redlite_native_server.c`, request reading (no such header is read); not tried in a browser |
| SECURITY: a key file with no key, release 0.11.0 and `main` | `docs/REDLITE_DEV88_SERVICE.md`, "Key file checks"; `redlite/cli.py` at `v0.11.0`, `_api_key_file` (it checks only that the file exists) |
| SECURITY: which commands refuse beyond loopback | `redlite/cli.py:789-791,866-884`, `redlite/runner.py:308`, `native/redlite_native_server.c:2579-2580` |
| SECURITY: `delegate` runs pi with the user's rights, `--cwd` is no sandbox | `redlite/worker.py:302-304` (pi with its tools, run in `--cwd`) |
| SECURITY: third-party software | `NOTICE.md:10`, `redlite/model_catalog.py:136,162-167` |
| CONTRIBUTING: `make test`, ruff, `local_ci.sh` | `Makefile:9`, `CLAUDE.md:34,36,152`, `scripts/dev/local_ci.sh:18-23` |
| CONTRIBUTING: branch from `main`, no new dependency, one topic | `CLAUDE.md:25`, `docs/REDLITE_DEV88_PLAN.md:194`, the plan page's G6 |
| CONTRIBUTING: llama.cpp an oracle, some data tables copied | `docs/REDLITE_DEV88_PLAN.md:195`, `NOTICE.md` |
| CONTRIBUTING: the honesty rule | `CLAUDE.md:317,332`, `docs/REDLITE_DEV88_PLAN.md:134` |
| NOTICE: the IQ2_XXS grid | `native/redmetal_exec.m:81-83`, `native/redlite_native_iq2_xxs.c:6`, `redlite/iq2_reference.py:9` |

### Second reader's findings

A second reader read the branch against its sources. Line numbers are those of the commit that adds this table.

| Finding | Public file and line | What it says now | Source that settles it |
|---|---|---|---|
| 1 | `SECURITY.md:5` | no text change; the channel works only once the owner turns it on (first item below) | the repository setting, as the first reviewer read it |
| MAJOR 8 | `CONTRIBUTING.md:17` | oracle only for the native runtime; the launcher runs llama.cpp as a program | `CLAUDE.md`, "The pinned llama.cpp is an oracle only"; `NOTICE.md:9-11`; `redlite/runner.py` |
| MAJOR 9 | `SECURITY.md:8` | the support policy is gone | the owner set none |
| MINOR 16 | `SECURITY.md:15` | plain `serve MODEL` runs llama-server too; ssd-cpu takes no key | `redlite/cli.py:955-967`; `tools/server/server-http.cpp:197-216` of llama.cpp at 7798007a2 |

### Needs the owner

- **Before this reaches `main`:** turn on private vulnerability reporting (repository Settings, Code security). It was
  off when the reviewer asked GitHub (2026-12-25), so the link in `SECURITY.md` does not work and the file asks not to
  open a public issue.
- The issue form can be tried only once it is on the default branch.
- `SECURITY.md` names `redlite service install`, which is on `main` and not in release 0.11.0.
- A fault in one of the Red Lite quantized files is not third-party: whether `SECURITY.md` should ask for such reports.
- `redlite serve --qwen4 --native --engine-args --host 0.0.0.0` still passes without a key: code, not changed here.
  The same for an `Origin` or `Host` check in the native servers.
- The README's "Problems?" does not link the hardware report form.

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

## Entries for shared files

Moved to `CHANGELOG.md`, under "Unreleased".
