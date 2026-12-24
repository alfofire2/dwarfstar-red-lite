# dev88: release tools

Track F of the [dev88 plan](REDLITE_DEV88_PLAN.md).

## Scope boundary

- Implemented: `scripts/release.sh check|build|publish` (F1); the new triggers, concurrency, test packages, runner
  input and packaging step of `.github/workflows/ci.yml` (F2); `.github/workflows/bottle.yml`, the bottle block
  kept by `scripts/dev/brew_formula.py`, the macOS 14 minimum of the formula (F3); the Python 3.10 check in
  `redlite/__init__.py` and the macOS warning of `redlite doctor` (F4).
- Tested without a model, on 2026-12-25 on the Apple M4 Max (macOS 27.3.1, `/bin/bash` 3.2.57): the script against a
  temporary repository with a bare origin, a fake `gh`, a fake `package_release.sh` and a fake `vtool`
  (`tests/test_release_script.py`, 21 tests). The line that reads `vtool -show-build` was also run once with the real
  `vtool` on throwaway binaries built for macOS 14.0 and 15.0, and on a missing file.
- F2, on the same Mac and day: `tests/test_workflows.py` (4 tests, the workflow read as text), a YAML load with
  PyYAML 6.0.1 and `make test` with jinja2 3.1.6 and markdown-it-py 4.2.0 installed (CI installs 3.0.0).
- Not checked: the new `ci.yml` has not run on GitHub, so its expressions, the Linux job's skip guard, the tests on
  Linux and the packaging step on a hosted runner are unverified. `actionlint` is not installed here and was not run.
- Not checked: no release was made with the script. It has not run against the real `gh` or the real origin, has not
  built a real tarball, and has not been run on Linux.
- F3, on the same Mac and day: `tests/test_brew_formula.py` (2 tests, the script run on throwaway tarballs, the
  bottle block written by hand), one more test in `tests/test_workflows.py` (the workflow read as text), `ruby -c` on
  the formula, a YAML load with PyYAML 6.0.1 and `bash -n` on every `run` step of `bottle.yml`. Run once by hand: the
  template with no bottle block gives the committed `Formula/redlite.rb` byte for byte. On this Mac
  the F3 tests in the dotted form, `python3 -m unittest tests.NAME`, need `PYTHONNOUSERSITE=1` (a `tests` package in
  the user site-packages hides the folder).
- Not checked: `bottle.yml` has never run (no dry run, no run number), so no bottle has been built, poured or
  published. `brew style`, `brew install` and `brew bottle` were not run.
- F4, on the same Mac and day: three tests in `tests/test_cli.py` (the old Python is a replaced `sys.version_info`
  under Python 3.12.3, the macOS versions are a replaced `platform.mac_ver`). Run once by hand: `/usr/bin/python3`
  3.9.6 with `-m redlite.cli --version` prints the line and exits 1; `redlite doctor` on macOS 27.3.1 prints no warning.
- Not checked: the doctor warning on a real Mac older than macOS 14 (there is none here).
- Measured: nothing.

## F1: `scripts/release.sh check / build / publish`

A release is refused, with one sentence saying why, from a branch other than `main`, a dirty checkout, a checkout that
is not `origin/main` after a fetch, versions that disagree, a missing changelog heading, a tag on another commit, an
existing `dist/` file (`check`, `build`) or a missing one (`publish`), and without a successful hosted Linux and macOS
job for that commit. `--allow-no-macos-ci` lets a dropped macOS job through with a note. `build` and `publish` then
check the tarball: its `.sha256`, the version and commit in `BUILDINFO`, and the minimum macOS of the five binaries.
`publish` prints its commands and runs them only with `--yes`.

Limits and traps:

- A local tag that differs from the tag of the same name on origin makes `git fetch --quiet --tags` fail without a
  word, and the script says `cannot fetch from origin`. `git fetch --tags origin` without `--quiet` names the tag.
- A `publish --yes` that fails after `gh release create` succeeded (the download or its checksum) is not resumed: a
  second run stops at `gh release create`. Look at the release and finish by hand.
- On the development Mac, `python3 -m unittest tests.test_release_script` fails to import: a `tests` package in the
  user site-packages hides the folder. Set `PYTHONNOUSERSITE=1`; `make test` is not affected.
- The main checkout's untracked `AGENTS.md` makes the script refuse there ("the tree is not clean"). It can go in
  `.git/info/exclude`.

## Hosted CI

What changed in `.github/workflows/ci.yml`, checked by reading and a YAML load only until the first run:

- Pushes start it only on `main`; pull requests and manual runs as before. A branch without a pull request gets no CI.
- On `main` there is one concurrency group per commit and nothing is cancelled; elsewhere a newer push replaces the
  older run.
- Both jobs install `markdown-it-py==3.0.0` and `jinja2`, so the three tests that were skipped run. The Linux job fails
  if a test reports one of the two as missing.
- A manual run takes the macOS runner label (`macos_runner`, default `macos-latest`).
- On `main` and on a manual run the macOS job also runs `scripts/package_release.sh`; its limit is 60 minutes (45
  before). The time packaging adds on a hosted runner has not been measured.
- A macOS job cancelled with "The job was not acquired by Runner" never ran: rerun it, change nothing.

Trap: `tests/test_site.py` renders every `docs/*.md`, so a broken link in a plan or result page turns the run red.
Three were broken in the plan pages as drafted: two `#limits` anchors quoted from README wording (G page) and a link to
track A's result page, which does not exist yet (A page). The quotes are now code spans.

## Homebrew bottle

- `.github/workflows/bottle.yml` starts only by hand. It builds the bottle on `macos-15` and pours it from a `file://`
  root on `macos-15`, `macos-26` and `xcode-27` with the developer tools removed. With `dry_run` (the default) it stops
  there; with `dry_run=false`, from `main` only, it publishes the release `bottles-X.Y.Z` and pushes a branch with the
  bottle block.
- `scripts/dev/brew_formula.py` keeps a bottle block only while `url` and `sha256` are those of the formula it
  replaces, and says so when it drops one.
- The formula and its template say `depends_on macos: :sonoma` in place of `depends_on :macos`.
- No bottle is published until the workflow has run with `dry_run=false`: `brew install` is still a source build.
- Not yet done, after the merge to `main`: the dry run (`gh workflow run bottle.yml -f version=0.11.0 -f
  dry_run=true`). The workflow can be dispatched only once it is on the default branch.
- After the first published bottle, the README paragraph and the sentence in `scripts/package_release.sh` that say
  there is no bottle change (the texts are in the track page, "After the first published bottle").
- The runner label `xcode-27` was looked up on 2026-12-25 (GitHub's changelog announces it, arm64 only); no run has
  used it.

## Start-time checks

- Below Python 3.10 the package stops at import with one line that names the version, the interpreter and a way out.
  The check is in `redlite/__init__.py`, which every entry point imports first. It has to stay syntax an old
  interpreter parses (`%` formatting, no f-string).
- This is a refusal by decision (`requires-python = ">=3.10"`, nothing is tested below it), not a bug fix: before it,
  Apple's Python 3.9.6 still printed `redlite 0.11.0`. Someone who runs the release tarball's launcher with only
  Apple's `python3` now gets the line.
- `redlite doctor` warns when macOS is older than 14 and keeps its exit code. `--json` has `macos` (string or null)
  and `macos_supported` (boolean or null), both null off macOS.

## Entries for shared files

From F1:

- CHANGELOG (Unreleased): "`scripts/release.sh check|build|publish`: a release is refused from a branch other than
  main, a dirty or stale checkout, disagreeing versions, a missing changelog heading, a misplaced tag, an existing
  dist file or without a hosted CI pass."
- CLAUDE.md (Commands): `scripts/release.sh check|build|publish X.Y.Z   # build needs $GPU; publish only prints without --yes`
- README, "What a release carries" (search `Steps: bump`): "Steps: bump `VERSION`, `pyproject.toml`,
  `redlite/__init__.py` and add the `## X.Y.Z` heading, merge, wait for the CI of `main`, then, each as its own
  command: `git pull`, `scripts/release.sh check X.Y.Z`, `scripts/release.sh build X.Y.Z`, one real-model answer with
  the tarball's binaries, `scripts/release.sh publish X.Y.Z --notes FILE` (read it, then add `--yes`), then the
  formula, then the bottle (the owner's step: `gh workflow run bottle.yml -f version=X.Y.Z -f dry_run=false` and the
  merge of its pull request). A release without that last step has no bottle."
- ROADMAP: none.
- WHAT_DID_NOT_WORK: "dev88 F1: on the development Mac a stray `tests` package in the user site-packages hides the
  repository's `tests/`, so `python3 -m unittest tests.NAME` cannot import any test module; `PYTHONNOUSERSITE=1`
  does."

From F2:

- CHANGELOG (Unreleased): "Hosted CI: pushes run only on main (pull requests as before), main runs are not cancelled,
  the three tests that were skipped run, the macOS job packages the release on main."
- README line 825 (search `runs the same on every push`): "runs the same on every pull request and push to main".
- CLAUDE.md, the paragraph starting "Hosted CI is": add "pushes only on main; a macOS job dropped with 'not acquired
  by Runner' is rerun, not fixed".
- ROADMAP: none.
- WHAT_DID_NOT_WORK: none.

From F3:

- CHANGELOG (Unreleased): "A `bottle` workflow (manual) builds and pour-tests a Homebrew bottle; `brew_formula.py`
  keeps a bottle block for the same tarball; the formula asks for macOS 14 or later."
- CLAUDE.md (Commands): `gh workflow run bottle.yml -f version=X.Y.Z   # dry run; -f dry_run=false publishes (owner, every release)`
- ROADMAP: none.
- WHAT_DID_NOT_WORK: none.

From F4:

- CHANGELOG (Unreleased): "Below Python 3.10 the launcher stops with one line; `redlite doctor` warns on macOS older
  than 14 and reports `macos` in `--json`."
- CLAUDE.md: none.
- ROADMAP: none.
- WHAT_DID_NOT_WORK: none.
