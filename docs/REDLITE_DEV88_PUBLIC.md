# Red Lite dev88: the public text

Track G of the dev88 plan (`docs/REDLITE_DEV88_PLAN_G_PUBLIC.md`): what the README and the site say, and whether it
is true today.

## Scope boundary

Text only, in `README.md`, `site/index.html`, `docs/FINDINGS.md` and `docs/MEMORY.md`, plus their tests. Every changed
sentence was checked against a file in the repository. Nothing was measured and nothing ran on the GPU. A second
reader has not yet checked the items against their sources (the plan asks for one before the merge).

`tests/test_public_text.py` fails when an old sentence comes back, when a documented `redlite` command no longer
parses, when the launcher quick start names another file than the one it downloads, when a source quick start loses its
clone line or when the runtime table stops limiting Qwen4 to the M4 Max. `tests/test_site.py` now also
checks `#fragment` links between built pages; it found no broken one.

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

## Entries for shared files

**CHANGELOG.md**, under "Unreleased":

- Docs: README and site corrected (see `docs/REDLITE_DEV88_PUBLIC.md`).

**CLAUDE.md**: nothing required by G1. Its first paragraph still says "one model family"; whether it follows the
public pages is the integrator's choice.

**docs/ROADMAP.md**, **docs/WHAT_DID_NOT_WORK.md**: nothing.
