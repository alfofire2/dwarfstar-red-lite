# dev88 track F: guarded releases, hosted CI that answers, a Homebrew bottle

> Read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first, then this page. Branch
> `dev88/release-tools`, packages in the order F1, F2, F3, F4. Line numbers are those of commit `ee851cb`.

**Goal:** a release cannot be built from the wrong checkout, the hosted CI gives one answer per change, `brew install`
can work from a bottle, and an unsupported Python or macOS says so.

**Architecture:** `scripts/release.sh` checks every precondition before it builds or publishes. `ci.yml` runs one
macOS job per change. A dispatch-only workflow builds the bottle with `brew bottle`, pours it on runners without
developer tools, and only then may publish it. The Python check lives in `redlite/__init__.py`, which every entry
point imports.

**Files**

| File | Package | Responsibility |
| --- | --- | --- |
| `scripts/release.sh` (create) | F1 | check, build, publish |
| `tests/test_release_script.py` (create) | F1 | the script against a temporary repository; the versions agree |
| `.github/workflows/ci.yml` | F2 | triggers, concurrency, test packages, runner input, packaging |
| `tests/test_workflows.py` (create) | F2, F3 | properties of both workflow files |
| `.github/workflows/bottle.yml` (create) | F3 | build, pour, publish |
| `scripts/dev/brew_formula.py` | F3 | keep the bottle block, macOS minimum |
| `Formula/redlite.rb` | F3 | one line: macOS minimum |
| `tests/test_brew_formula.py` (create) | F3 | block retention, macOS minimum |
| `redlite/__init__.py` | F4 | Python 3.10 check |
| `redlite/cli.py` (`cmd_doctor` only) | F4 | macOS warning |
| `tests/test_cli.py` | F4 | both checks |
| `docs/REDLITE_DEV88_RELEASE.md` (create) | F1 to F4 | the track's result page |

**Track constraints**

- `scripts/release.sh` must run on macOS `/bin/bash` 3.2 (no `mapfile`, no associative arrays, no `${x,,}`, do not
  expand an empty array under `set -u`) and on Linux, where its tests also run.
- No new Python dependency. Tests read workflow files as text; PyYAML is used only in the hand checks below.
- Binaries of a release: minimum macOS exactly `14.0`. Bottle: built on `macos-15`, tag `arm64_sequoia`.
- Nothing in this track tags, publishes a release, or dispatches a workflow. Those are the integrator's and owner's.
- `VERSION`, `pyproject.toml`'s version, `pages.yml` and `mac-m4-field-validation.yml` are not touched.
- The line `__version__ = "X.Y.Z"` in `redlite/__init__.py` keeps exactly that form (F1 reads it with `sed`).

**Commands of this track** (all CPU only unless marked)

| What | Command |
| --- | --- |
| F1 loop | `bash -n scripts/release.sh && PYTHONPATH=. python3 -m unittest tests.test_release_script -v` |
| F2 loop | `PYTHONPATH=. python3 -m unittest tests.test_workflows -v` |
| F3 loop | `ruby -c Formula/redlite.rb && PYTHONPATH=. python3 -m unittest tests.test_workflows tests.test_brew_formula -v` |
| F4 loop | `PYTHONPATH=. python3 -m unittest tests.test_cli -v` |
| Before handing over | `ruff check redlite tests --select E9,F63,F7,F82` and `make test` |
| **Needs the lock** | `$GPU scripts/package_release.sh --out DIR` and `$GPU scripts/release.sh build X.Y.Z`: `build_engine.sh` runs a Metal self-test. No acceptance step of this track needs either. |

This track changes nothing under `native/`, so `local_ci.sh` is not required.

**Review focus**

| What bites a user | Pinned by |
| --- | --- |
| A pull failed and the old checkout is packaged (2026-12-24: release 0.10.1 was packaged again over `dist/`) | `test_refuses_a_checkout_behind_origin` (F1) |
| GitHub drops the macOS job and the run still looks mostly green | `test_refuses_without_a_successful_macos_job` (F1) |
| Something irreversible happens without being asked for | `test_publish_without_yes_changes_nothing` (F1), `test_only_a_dispatch_starts_it_and_the_default_is_a_dry_run` (F3) |
| A rewritten formula keeps the bottle of another tarball (checksum error at install) or loses a good one | `test_bottle_block_kept_only_for_the_same_tarball` (F3) |
| Apple's `/usr/bin/python3` (3.9) meets the launcher | `test_old_python_gets_one_line` (F4) |

---

## F1: `scripts/release.sh check / build / publish`

**Outcome:** packaging a stale, dirty, mislabelled or untested checkout stops with one sentence saying why.

**Files**

- Create: `scripts/release.sh` (mode 755), `tests/test_release_script.py`, `docs/REDLITE_DEV88_RELEASE.md`.
- Read, do not modify: `scripts/package_release.sh` (line 39 `VERSION=` reads the tree; lines 67-68 `COMMIT=` add
  `+dirty` only for unstaged changes; line 74 `echo "minos` writes the variable, not what the linker did; line 135
  `tar -C` overwrites an existing tarball).

**Interfaces**

- Consumes: job names of `ci.yml`, by prefix `Linux / ` and `macOS / ` (search `name: macOS`). F2 keeps them.
- Consumes: `scripts/package_release.sh` writes `dist/redlite-X.Y.Z-macos-arm64.tar.gz` and `.sha256`; the archive
  holds `redlite-X.Y.Z-macos-arm64/BUILDINFO` with lines `version  X`, `commit   H` (short hash), `minos    14.0`,
  and `bin/` with `redlite-generate redlite-server redlite-engine redlite-qwen4 redlite-qwen4-server`.
- Produces: `scripts/release.sh check|build|publish X.Y.Z [--allow-no-macos-ci]`;
  `publish` also takes `--notes FILE` (required) and `--yes`. Exit 0 ok, 1 refused, 2 usage.

**Decisions**

- The version is an argument of every subcommand: a stale tree that says 0.10.1 everywhere must not pass when the
  person means 0.11.0.
- The script starts `set -euo pipefail`; arguments are checked before anything runs. It resolves `--notes` to an
  absolute path, then `cd "$(dirname "$0")/.."`. One command per line; no `a && b; c` chains.
- Exit 2 with this line on stderr: an unknown subcommand, a missing version, a version that does not match
  `^[0-9]+\.[0-9]+\.[0-9]+$`, an unknown option, `--notes` or `--yes` outside `publish`, `publish` without `--notes`:
  `usage: release.sh check|build|publish X.Y.Z [--allow-no-macos-ci]   (publish: --notes FILE [--yes])`.
  A `--notes` file that does not exist: `release.sh: notes file not found: PATH`, exit 2.
- The versions are read with `tr -d '[:space:]' <VERSION`, `sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml` and
  `sed -n 's/^__version__ = "\(.*\)"$/\1/p' redlite/__init__.py`.
- Checks, in this order; the first failure prints `release.sh: <message>` to stderr and exits 1. The file list of
  check 2 goes to stderr too.

| # | Check | Message |
| --- | --- | --- |
| 1 | `git rev-parse --abbrev-ref HEAD` is `main` | `not on main (on BRANCH)` |
| 2 | `git status --porcelain` is empty | `the tree is not clean`, then the listed files |
| 3a | `git fetch --quiet --tags origin` succeeds | `cannot fetch from origin` |
| 3b | `git rev-parse HEAD` equals `git rev-parse origin/main` | `HEAD (SHORT) is not origin/main (SHORT): pull or push first, as its own command` |
| 4 | the argument, `VERSION`, `pyproject.toml`, `redlite/__init__.py` are equal | `versions disagree: asked X, VERSION A, pyproject.toml B, redlite/__init__.py C` |
| 5 | `CHANGELOG.md` has a heading line for X.Y.Z (command below) | `CHANGELOG.md has no "## X.Y.Z" heading` |
| 6 | tag `vX.Y.Z` is absent or `vX.Y.Z^{commit}` is HEAD | `tag vX.Y.Z exists on another commit (SHORT)` |
| 7 | `check`, `build`: `dist/NAME.tar.gz` does not exist | `dist/NAME.tar.gz already exists; move it away, it is not overwritten` |
| 7 | `publish`: it exists | `dist/NAME.tar.gz is missing; run build first` |
| 8 | both `gh` calls below succeed | `cannot read the CI runs with gh` |
| 8a | a successful job named `Linux / ...` for HEAD | `no successful Linux CI job for SHORT` |
| 8b | a successful job named `macOS / ...` for HEAD | `no successful macOS CI job for SHORT; rerun a dropped one (gh run rerun RUN_ID --failed) or pass --allow-no-macos-ci` |

- Check 5, with `V` the version (in bash 3.2 the pattern becomes `^## 0\.11\.0( |$)`; the real headings go on with a
  date after the space):

```bash
grep -qE "^## ${V//./\\.}( |$)" CHANGELOG.md
```

- `RUN_ID` in the message of 8b is literal text.
- With `--allow-no-macos-ci`, 8b prints to stdout
  `release.sh: NOTE: no successful macOS CI job for SHORT, going on because of --allow-no-macos-ci` and continues.
  Nothing skips 8a.
- CI is read with exactly these two calls (full 40-character hash: an abbreviated one finds no run), and the JSON is
  parsed with `python3 -c`, not with `--jq`:

```bash
gh run list --workflow ci.yml --commit "$(git rev-parse HEAD)" --json databaseId   # [{"databaseId":N},...]
gh run view "$id" --json jobs                                                      # {"jobs":[{"name":..,"conclusion":..},...]}
```

- `check` prints `check: OK X.Y.Z (SHORT)`.
- `build` = the checks, then `bash scripts/package_release.sh` (never `--no-build`), then the tarball assertions, then
  `build: OK dist/NAME.tar.gz` and one line: `now run one real-model answer with the tarball's binaries (README, What
  a release carries)`.
- Tarball assertions, one function used by `build` and `publish`, failures printed like those of the checks:
  1. `(cd dist && shasum -a 256 -c NAME.tar.gz.sha256)`, output discarded, else
     `dist/NAME.tar.gz.sha256 does not match the tarball; move both away and run build again` (a missing file fails the
     same way). Nothing is tagged or uploaded before this passes.
  2. Extract into `mktemp -d` (removed on exit). BUILDINFO `version` equals X.Y.Z, else
     `BUILDINFO says version V, expected X.Y.Z`; `commit` equals `git rev-parse --short HEAD`, else
     `BUILDINFO names commit H, HEAD is SHORT`.
  3. For each of the five binaries, in the order listed above,
     `m="$(vtool -show-build "$bin" 2>/dev/null | awk '$1=="minos"{print $2}')" || m=""` must be `14.0`, else
     `NAME_OF_BINARY has minimum macOS M, expected 14.0` (a missing binary fails the same way, M empty).

  If an assertion fails in `build`, delete the tarball and `.sha256` this run made.
- `publish` = the checks and the assertions, then the commands below in this order. Each is printed as `+ ...` (with
  `printf ' %q'`) and run only with `--yes`; without it the last line of the whole output is
  `nothing was run: add --yes`. When the tag is already on HEAD (a rerun after a failed upload) `git tag -a` alone is
  left out: the push and the rest stay.

```bash
git tag -a vX.Y.Z -m "Red Lite X.Y.Z" HEAD
git push origin vX.Y.Z
gh release create vX.Y.Z dist/NAME.tar.gz dist/NAME.tar.gz.sha256 --title "Red Lite X.Y.Z" --notes-file NOTES --verify-tag
gh release download vX.Y.Z --dir TMP --pattern "NAME.tar.gz*"
(cd TMP; shasum -a 256 -c NAME.tar.gz.sha256)
```

  `TMP` is made with `mktemp -d` only with `--yes`; without it the two lines that use it print the word `TMP`. The
  subshell line is printed as a fixed string, not through `%q`.
- After those commands (and before the `nothing was run` line), `publish` prints these lines and never runs them, with
  or without `--yes`. They are needed at every release, because a new tarball drops the old bottle block:

```
then, as the owner, each as its own command, on main:
  python3 scripts/dev/brew_formula.py X.Y.Z
  git commit -m "release X.Y.Z: Homebrew formula" Formula/redlite.rb
  git push origin main
  gh workflow run bottle.yml -f version=X.Y.Z -f dry_run=false
  when it has finished: merge the pull request of branch bottle/X.Y.Z (open it if the run printed a link)
```

**Steps**

- [ ] Write `tests/test_release_script.py`:

```python
"""dev88: scripts/release.sh against a temporary repository with a bare origin and a fake gh, package script and vtool."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = "1.2.3"
NAME = f"redlite-{V}-macos-arm64"
BINARIES = "redlite-generate redlite-server redlite-engine redlite-qwen4 redlite-qwen4-server"

FAKE_GH = r'''#!/usr/bin/env python3
import json, os, shutil, sys
a = sys.argv[1:]
with open(os.environ["FAKE_GH_LOG"], "a") as f:
    f.write(" ".join(a) + "\n")
jobs = os.environ.get("FAKE_GH_JOBS", "linux=success,macos=success")
if jobs == "error":
    sys.exit(1)
names = {"linux": "Linux / native + sanitize + tests + ruff", "macos": "macOS / local_ci.sh (Metal builds + self-tests)"}
if a[:2] == ["run", "list"]:
    print(json.dumps([{"databaseId": 7}] if jobs else []))
elif a[:2] == ["run", "view"]:
    print(json.dumps({"jobs": [{"name": names[k], "conclusion": c} for k, c in (j.split("=") for j in jobs.split(","))]}))
elif a[:2] == ["release", "create"]:
    open(a[a.index("--notes-file") + 1]).close()   # the script has changed directory: the path must still resolve
elif a[:2] == ["release", "download"]:
    out, tarball = a[a.index("--dir") + 1], "redlite-1.2.3-macos-arm64.tar.gz"
    for f in (tarball, tarball + ".sha256"):
        shutil.copy(os.path.join("dist", f), out)
    if os.environ.get("FAKE_GH_BAD_DOWNLOAD"):
        with open(os.path.join(out, tarball), "ab") as f:
            f.write(b"x")
'''

FAKE_PACKAGE = f'''#!/bin/bash
set -euo pipefail
if [[ $# -ne 0 ]]; then echo "package_release.sh was given $*" >&2; exit 1; fi   # build never passes --no-build
cd "$(dirname "$0")/.."
mkdir -p .deps/{NAME}/bin dist
for b in {BINARIES}; do echo x > .deps/{NAME}/bin/$b; done
printf 'version  %s\\ncommit   %s\\nminos    14.0\\n' "${{FAKE_VERSION:-{V}}}" "${{FAKE_COMMIT:-$(git rev-parse --short HEAD)}}" > .deps/{NAME}/BUILDINFO
tar -czf dist/{NAME}.tar.gz -C .deps {NAME}
cd dist && shasum -a 256 {NAME}.tar.gz > {NAME}.tar.gz.sha256
'''

FAKE_VTOOL = r'''#!/bin/sh
m=14.0
case "$2" in */redlite-qwen4-server) m="${FAKE_MINOS:-14.0}";; esac   # only the last binary of the five is wrong
printf '    minos %s\n' "$m"
'''


class ReleaseScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.repo, origin, tools = base / "work", base / "origin.git", base / "tools"
        tools.mkdir()
        for name, text in (("gh", FAKE_GH), ("vtool", FAKE_VTOOL)):
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        self.log = base / "gh.log"
        self.env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "FAKE_GH_LOG": str(self.log),
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=self.env)
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.repo)], check=True, env=self.env)
        (self.repo / "scripts").mkdir()
        shutil.copy(ROOT / "scripts" / "release.sh", self.repo / "scripts" / "release.sh")
        self.write("scripts/package_release.sh", FAKE_PACKAGE)
        self.write("VERSION", V + "\n")
        self.write("pyproject.toml", f'[project]\nversion = "{V}"\n')
        self.write("redlite/__init__.py", f'__version__ = "{V}"\n')
        self.write("CHANGELOG.md", f"# Changelog\n\n## {V} - 2026-01-01\n")
        self.write(".gitignore", "dist/\n.deps/\n")
        self.git("remote", "add", "origin", str(origin))
        self.commit_and_push()

    def write(self, rel, text):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True, env=self.env,
                              capture_output=True, text=True).stdout.strip()

    def commit_and_push(self):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        self.git("push", "-q", "-u", "origin", "main")

    def release(self, *args, cwd=None, **env):
        return subprocess.run(["bash", str(self.repo / "scripts" / "release.sh"), *args],
                              cwd=cwd, env={**self.env, **env}, capture_output=True, text=True)

    def refused(self, message, *args, **env):
        r = self.release(*(args or ("check", V)), **env)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("release.sh: " + message, r.stderr)
        return r.stderr

    def notes(self):
        self.write(".deps/notes.md", "notes\n")
        return str(self.repo / ".deps" / "notes.md")

    def test_check_passes_on_a_clean_main(self):
        r = self.release("check", V)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"check: OK {V}", r.stdout)
        self.assertIn("--commit " + self.git("rev-parse", "HEAD"), self.log.read_text())

    def test_usage(self):
        for args in ((), ("check",), ("check", "1.2"), ("check", V, "--yes"), ("publish", V)):
            self.assertEqual(self.release(*args).returncode, 2, args)

    def test_refuses_another_branch(self):
        self.git("checkout", "-q", "-b", "topic")
        self.refused("not on main (on topic)")

    def test_refuses_a_dirty_tree(self):
        self.write("VERSION", V + "\n\n")
        self.refused("the tree is not clean")
        self.git("checkout", "-q", "VERSION")
        self.write("redlite/stray.py", "x = 1\n")   # untracked: package_release.sh would ship it
        self.refused("the tree is not clean")

    def test_refuses_a_checkout_behind_origin(self):
        self.commit_and_push()
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")   # as stale as the checkout: only a fetch can tell
        self.assertIn("is not origin/main", self.refused("HEAD ("))

    def test_refuses_versions_that_disagree(self):
        self.refused("versions disagree: asked 1.2.4", "check", "1.2.4")
        self.write("pyproject.toml", '[project]\nversion = "1.2.4"\n')
        self.commit_and_push()
        self.refused(f"versions disagree: asked {V}, VERSION {V}, pyproject.toml 1.2.4, redlite/__init__.py {V}")

    def test_refuses_a_missing_changelog_heading(self):
        self.write("CHANGELOG.md", f"# Changelog\n\n## {V}0 - 2026-01-01\n")
        self.commit_and_push()
        self.refused(f'CHANGELOG.md has no "## {V}" heading')

    def test_tag_on_head_is_accepted_and_elsewhere_refused(self):
        self.git("tag", f"v{V}")
        self.assertEqual(self.release("check", V).returncode, 0)
        self.commit_and_push()
        self.refused(f"tag v{V} exists on another commit")

    def test_refuses_an_existing_dist_file(self):
        self.write(f"dist/{NAME}.tar.gz", "old")
        self.refused(f"dist/{NAME}.tar.gz already exists")
        self.refused(f"dist/{NAME}.tar.gz already exists", "build", V)
        self.assertEqual((self.repo / "dist" / f"{NAME}.tar.gz").read_text(), "old")

    def test_refuses_without_a_successful_macos_job(self):
        dropped = "linux=success,macos=cancelled"
        self.refused("no successful macOS CI job", FAKE_GH_JOBS=dropped)
        r = self.release("check", V, "--allow-no-macos-ci", FAKE_GH_JOBS=dropped)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("NOTE: no successful macOS CI job", r.stdout)
        for jobs in ("linux=failure,macos=success", ""):
            self.refused("no successful Linux CI job", "check", V, "--allow-no-macos-ci", FAKE_GH_JOBS=jobs)

    def test_refuses_when_origin_or_gh_cannot_be_read(self):
        self.refused("cannot read the CI runs with gh", FAKE_GH_JOBS="error")
        self.git("remote", "set-url", "origin", str(self.repo / "nowhere"))
        self.refused("cannot fetch from origin")

    def test_build_checks_the_tarball(self):
        r = self.release("build", V)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"build: OK dist/{NAME}.tar.gz", r.stdout)
        shutil.rmtree(self.repo / "dist")
        for env, message in (({"FAKE_COMMIT": "deadbee"}, "BUILDINFO names commit deadbee"),
                             ({"FAKE_VERSION": "9.9.9"}, "BUILDINFO says version 9.9.9"),
                             ({"FAKE_MINOS": "15.0"}, "redlite-qwen4-server has minimum macOS 15.0, expected 14.0")):
            self.refused(message, "build", V, **env)
            self.assertFalse((self.repo / "dist" / f"{NAME}.tar.gz").exists(), message)

    def test_publish_without_yes_changes_nothing(self):
        self.assertEqual(self.release("build", V).returncode, 0)
        notes = self.notes()
        r = self.release("publish", V, "--notes", notes)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"git push origin v{V}", r.stdout)
        self.assertIn(f"gh release create v{V} dist/{NAME}.tar.gz", r.stdout)
        self.assertIn(f"bottle.yml -f version={V} -f dry_run=false", r.stdout)
        self.assertEqual(self.git("tag"), "")
        self.assertNotIn("release create", self.log.read_text())
        r = self.release("publish", V, "--notes", notes, "--yes")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"refs/tags/v{V}", self.git("ls-remote", "--tags", "origin"))
        self.assertIn(f"release create v{V}", self.log.read_text())
        self.assertIn("--verify-tag", self.log.read_text())

    def test_publish_again_with_a_relative_notes_path(self):
        self.assertEqual(self.release("build", V).returncode, 0)
        self.notes()
        for _ in range(2):   # the second run finds the tag on HEAD, as after a failed upload
            r = self.release("publish", V, "--notes", "notes.md", "--yes", cwd=self.repo / ".deps")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.log.read_text().count("release download"), 2)

    def test_publish_checks_the_downloaded_copy(self):
        self.assertEqual(self.release("build", V).returncode, 0)
        r = self.release("publish", V, "--notes", self.notes(), "--yes", FAKE_GH_BAD_DOWNLOAD="1")
        self.assertNotEqual(r.returncode, 0, r.stdout)

    def test_publish_refuses_a_bad_checksum(self):
        self.assertEqual(self.release("build", V).returncode, 0)
        self.write(f"dist/{NAME}.tar.gz.sha256", f"{'0' * 64}  {NAME}.tar.gz\n")
        self.refused(f"dist/{NAME}.tar.gz.sha256 does not match", "publish", V, "--notes", self.notes(), "--yes")
        self.assertEqual(self.git("tag"), "")

    def test_publish_refuses_a_tarball_of_another_commit(self):
        self.assertEqual(self.release("build", V).returncode, 0)
        self.commit_and_push()
        self.refused("BUILDINFO names commit", "publish", V, "--notes", self.notes(), "--yes")


class RepositoryVersionTests(unittest.TestCase):
    def test_the_three_versions_agree(self):
        v = (ROOT / "VERSION").read_text().strip()
        self.assertIn(f'\nversion = "{v}"\n', (ROOT / "pyproject.toml").read_text())
        self.assertRegex((ROOT / "redlite" / "__init__.py").read_text(), rf'(?m)^__version__ = "{re.escape(v)}"$')
```

- [ ] Run the unittest half of the F1 loop: every `ReleaseScriptTests` test errors (`release.sh` not found), the
  version test passes.
- [ ] Write `scripts/release.sh` to the decisions above, `chmod +x` it.
- [ ] Run the F1 loop: `OK`.
- [ ] Create `docs/REDLITE_DEV88_RELEASE.md` (see Result page) and commit
  `dev88: scripts/release.sh, a release is checked before it is built or published`.

**Acceptance**

- The F1 loop ends `OK` (18 tests).
- In the worktree: `scripts/release.sh check 0.11.0` prints `release.sh: not on main (on dev88/release-tools)`,
  exit 1.

**Traps**

- The main checkout has an untracked `AGENTS.md` that no ignore file lists, so check 2 refuses there. That is
  intended; the owner can add it to `.git/info/exclude`. Do not weaken the check and do not stage the file.
- `git rev-parse vX.Y.Z` of an annotated tag gives the tag object, not the commit: use `vX.Y.Z^{commit}`.
- On the day this page was written the hosted run for `ee851cb` had Linux `success` and macOS `cancelled`: check 8b is
  not hypothetical.
- The pull-request run of a change has the branch head's hash, not the merge commit's. Only the push run on `main`
  counts for a release, so the person waits for it.
- Never chain a merge, a pull and the packaging in one command line.
- `%q` in bash writes `Red\ Lite\ 1.2.3`; that is correct and pasteable.

**Result page:** `docs/REDLITE_DEV88_RELEASE.md`, title "dev88: release tools", a "Scope boundary" (implemented;
tested without a model, with a fake `gh`; no release was made with the script), then one section per package. Under
"Entries for shared files":

- CHANGELOG (Unreleased): "`scripts/release.sh check|build|publish`: a release is refused from a branch other than
  main, a dirty or stale checkout, disagreeing versions, a missing changelog heading, a misplaced tag, an existing
  dist file or without a hosted CI pass."
- CLAUDE.md (Commands): `scripts/release.sh check|build|publish X.Y.Z   # build needs $GPU; publish only prints without --yes`.
- README, "What a release carries" (line 843, search `Steps: bump`): "Steps: bump `VERSION`, `pyproject.toml`,
  `redlite/__init__.py` and add the `## X.Y.Z` heading, merge, wait for the CI of `main`, then, each as its own
  command: `git pull`, `scripts/release.sh check X.Y.Z`, `scripts/release.sh build X.Y.Z`, one real-model answer with
  the tarball's binaries, `scripts/release.sh publish X.Y.Z --notes FILE` (read it, then add `--yes`), then the
  formula, then the bottle (the owner's step: `gh workflow run bottle.yml -f version=X.Y.Z -f dry_run=false` and the
  merge of its pull request). A release without that last step has no bottle."

---

## F2: hosted CI, one macOS job per change, no skipped tests, packaging exercised

**Outcome:** a branch commit starts one macOS job instead of two, runs on `main` are never cancelled, and the three
tests skipped today run.

**Files**

- Modify: `.github/workflows/ci.yml` (lines 7-10 `on:`, lines 15-17 `cancel-in-progress`, line 34 and line 73
  `pip install --upgrade ruff`, line 57 `make test`, lines 61-62 `runs-on: macos-latest`).
- Create: `tests/test_workflows.py`.

**Interfaces**

- Produces: job names `Linux / native + sanitize + tests + ruff` and `macOS / local_ci.sh (Metal builds +
  self-tests)` (unchanged; F1 reads their prefixes); dispatch input `macos_runner`.

**Decisions**

- The three tests skipped today: `SiteBuildTests.test_internal_links_resolve` (`tests/test_site.py`, needs
  `markdown_it`), `ToolCallTests.test_prompt_matches_the_jinja_templates` (`tests/test_native_server_tools.py`) and
  `Qwen4FormatTests.test_prompt_matches_the_jinja_template` (`tests/test_native_server_qwen4.py`, both need
  `jinja2`). `markdown-it-py==3.0.0` is the version `pages.yml` uses; `jinja2` is not pinned.
- The Linux job fails when one of those two packages is reported missing, by the skip reason, so that the three tests
  cannot silently stop running. It does not fail on other skips: some are deliberate, for example A8's SDK suite, which
  hosted CI skips by A8's own decision (`openai` and `anthropic` are not installed here).
- The concurrency group on `main` contains the commit hash. `cancel-in-progress: false` alone is not enough: GitHub
  keeps one pending run per group and cancels the older pending one.
- The complete file:

```yaml
name: CI

# Model-free checks for every pull request and every push to main (dev28; removed 2026-10-03 while hosted runners were
# paid, restored when the repository went public). The real-model parity suite cannot run on hosted runners: it is
# scripts/regress_m4.sh on a local Apple Silicon Mac. The macOS job runs scripts/dev/local_ci.sh: the same steps,
# plus the Metal builds and their model-free self-tests. On main and on a manual run it also packages the release.
# A macOS job cancelled with "The job was not acquired by Runner" is missing capacity, not a failure of the code:
# rerun it (gh run rerun RUN_ID --failed). Do not change code for it.
on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:
    inputs:
      macos_runner:
        description: "Label of the macOS runner"
        required: false
        default: macos-latest
        type: string

permissions:
  contents: read

# On main one group per commit, so that no run there is cancelled; elsewhere a newer push replaces the older run.
concurrency:
  group: ci-${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}

jobs:
  linux:
    name: Linux / native + sanitize + tests + ruff
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install Ruff and the test-only packages
        run: python -m pip install --upgrade ruff markdown-it-py==3.0.0 jinja2

      - name: Ruff (fatal errors)
        run: ruff check redlite tests --select E9,F63,F7,F82 --output-format=github

      - name: Compile Python sources
        run: python -m compileall -q redlite tests scripts

      - name: make native (portable subset, warnings are errors)
        shell: bash
        run: |
          set -o pipefail
          make native 2>&1 | tee native.log
          if grep -n 'warning:' native.log | grep -v 'is aliased to 512 bit'; then echo "::error::compiler warnings in make native"; exit 1; fi

      - name: make sanitize (ASan + UBSan, model-free tests, GGUF fuzz, server protocol tests)
        shell: bash
        run: |
          set -o pipefail
          make sanitize 2>&1 | tee sanitize.log
          if grep -n 'warning:' sanitize.log | grep -v 'is aliased to 512 bit'; then echo "::error::compiler warnings in make sanitize"; exit 1; fi

      - name: make test (the site and template tests must not be skipped)
        shell: bash
        run: |
          set -o pipefail
          make test 2>&1 | tee test.log
          if grep -nE "skipped '(jinja2|markdown-it-py) not installed'" test.log; then echo "::error::jinja2 or markdown-it-py is missing: a test was skipped"; exit 1; fi

  macos:
    name: macOS / local_ci.sh (Metal builds + self-tests)
    runs-on: ${{ inputs.macos_runner || 'macos-latest' }}
    timeout-minutes: 60
    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install Ruff and the test-only packages
        run: python -m pip install --upgrade ruff markdown-it-py==3.0.0 jinja2

      - name: scripts/dev/local_ci.sh
        shell: bash
        run: |
          bash scripts/dev/local_ci.sh || { for f in "${TMPDIR:-/tmp}"/redlite-local-ci/*.log; do echo "::group::$f"; tail -40 "$f"; echo "::endgroup::"; done; exit 1; }

      - name: Package the release tarball (main and manual runs)
        if: github.ref == 'refs/heads/main' || github.event_name == 'workflow_dispatch'
        shell: bash
        run: bash scripts/package_release.sh --out "$RUNNER_TEMP/dist"
```

**Steps**

- [ ] Write `tests/test_workflows.py`:

```python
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

    def test_the_release_script_finds_the_jobs(self):
        self.assertIn("    name: Linux / ", self.text)
        self.assertIn("    name: macOS / ", self.text)

    def test_runner_input_and_packaging(self):
        self.assertIn("runs-on: ${{ inputs.macos_runner || 'macos-latest' }}", self.text)
        self.assertIn("if: github.ref == 'refs/heads/main' || github.event_name == 'workflow_dispatch'", self.text)
        self.assertIn("scripts/package_release.sh", self.text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] Run the F2 loop: all but `test_the_release_script_finds_the_jobs` fail.
- [ ] Replace `ci.yml` with the file above. Run the F2 loop: `OK`.
- [ ] Check without running it (Acceptance below), add the "Hosted CI" section to the result page, then commit
  `dev88: CI runs once per change, runs the three skipped tests and packages the release on main`.

**Acceptance**

- YAML loads (PyYAML; YAML 1.1 reads the key `on` as `True`):

```bash
python3 -c "import yaml; d=yaml.safe_load(open('.github/workflows/ci.yml')); print(sorted(d[True])); print(d['jobs']['macos']['runs-on'])"
# ['pull_request', 'push', 'workflow_dispatch']
# ${{ inputs.macos_runner || 'macos-latest' }}
```

  If PyYAML is missing, install it in a virtual environment (`pip install pyyaml`). Run `actionlint` if it is
  already installed; do not install it.
- Read each expression against this table:

| Event | concurrency group ends in | cancels | runner | packages |
| --- | --- | --- | --- | --- |
| push to main | the commit hash | no | `macos-latest` (`inputs` is empty) | yes |
| pull request | `refs/pull/N/merge` | yes | `macos-latest` | no |
| dispatch on a branch | `refs/heads/BRANCH` | yes | the input | yes |

- With `jinja2` and `markdown-it-py` installed (`python3 -c "import jinja2, markdown_it"`), the tests pass and none
  is skipped for want of them:

```bash
mkdir -p "$DEV88_OUT/F2"
make test > "$DEV88_OUT/F2/test.log" 2>&1 && tail -3 "$DEV88_OUT/F2/test.log"          # shows OK
grep -cE "skipped '(jinja2|markdown-it-py) not installed'" "$DEV88_OUT/F2/test.log"   # 0
```

- After the merge (integrator): the Linux job of the `main` run is green, and the macOS job, once it gets a runner,
  shows `Packaged .../redlite-X.Y.Z-macos-arm64.tar.gz`.

**Traps**

- A macOS job that is `cancelled` after about 15 minutes with `The job was not acquired by Runner` never ran. Rerun
  it. Never change code or raise a timeout for it.
- Hosted macOS runners do run the Metal self-tests (`make native` passed on one). A Metal failure there is a real
  failure. Real models do not fit them.
- `timeout-minutes: 60` is raised from 45 because packaging builds four scripts again; the time it adds on a hosted
  runner has not been measured.
- A test that fails once it stops being skipped is a real defect (a broken site link, a template drift): fix it or
  report it, do not skip it again.
- A branch without a pull request now gets no CI.
- Once `test_site` runs in CI it renders every `docs/*.md`, the dev88 plan and result pages included: a broken link in
  any of them turns the run red.

**Result page:** section "Hosted CI" (what changed; checked by reading and YAML load only until the first run). Under
"Entries for shared files":

- CHANGELOG: "Hosted CI: pushes run only on main (pull requests as before), main runs are not cancelled, the three
  tests that were skipped run, the macOS job packages the release on main."
- README line 825 (search `runs the same on every push`): "runs the same on every pull request and push to main".
- CLAUDE.md, the paragraph starting "Hosted CI is": add "pushes only on main; a macOS job dropped with 'not acquired
  by Runner' is rerun, not fixed".

---

## F3: Homebrew bottle workflow

**Outcome:** once a bottle is published, `brew install redlite` on macOS 15 or later pours it and asks for no Command
Line Tools.

**Files**

- Create: `.github/workflows/bottle.yml`, `tests/test_brew_formula.py`.
- Modify: `scripts/dev/brew_formula.py` (line 23 `TEMPLATE`, line 29 `license "MIT"`, line 33 `depends_on :macos`,
  line 81 `def main`, line 92 `write_text`, and the module docstring); `Formula/redlite.rb` (line 11
  `depends_on :macos`); `tests/test_workflows.py`.
- Not in this package: `README.md`, `scripts/package_release.sh` (see "After the first published bottle").

**Interfaces**

- Consumes: `tests/test_workflows.py` (`WORKFLOWS`), the released tarball named by the formula.
- Produces: `brew_formula.TEMPLATE` with format fields `repo url version sha bottle`;
  `brew_formula.bottle_block(old: str, url: str, sha: str) -> str`; workflow `bottle` with inputs `version` (string)
  and `dry_run` (boolean, default true); artifact `bottle` holding the renamed `.tar.gz` and the `redlite.rb` with
  brew's block; release `bottles-X.Y.Z`.

**Decisions**

- `depends_on macos: :sonoma` **replaces** `depends_on :macos`, in template and formula. Both lines together are a
  `brew style` offence (`Remove redundant depends_on :macos`).
- A bottle block is kept only when the formula being replaced has the same `url` and `sha256` as the one being
  written; otherwise it is dropped. `bottle block not kept (another tarball): run the bottle workflow` is printed
  only when the replaced formula had a block that is dropped, not when it had none. A kept block for another tarball
  would make every install fail.
- The algorithm (in `main`, before writing; `old` is the content of `a.out` or `""`):

```python
def bottle_block(old: str, url: str, sha: str) -> str:
    """The bottle block of the formula being replaced, only while it is still for the same tarball."""
    m = re.search(r"^  bottle do\n.*?^  end\n", old, re.M | re.S)
    return "\n" + m.group(0) if m and f'url "{url}"' in old and f'sha256 "{sha}"' in old else ""

# in main, after bottle = bottle_block(old, url, digest)
if "  bottle do\n" in old and not bottle:
    print("bottle block not kept (another tarball): run the bottle workflow")
```

  In `TEMPLATE`, `  license "MIT"` + empty line becomes `  license "MIT"\n{bottle}\n` (with an empty `bottle` the
  output is byte-identical to today's, apart from the macOS line).
- Add to the docstring: "After the formula is committed, run the bottle workflow (`bottle.yml`) with dry_run=false:
  every release needs its own bottle."
- No test compares `Formula/redlite.rb` with the whole of `TEMPLATE`: a release branch may change `TEMPLATE` while the
  formula still is the last release's (the 0.11.0 release commit did), and `release.sh` refuses a commit whose CI is
  red. The test checks the one line this package adds to both.
- The pour is tested from a local `file://` root_url in **both** modes, before anything is published, because a
  published release is immutable. `cellar:` and `sha256` come from `brew bottle`; nobody types them.
- The complete workflow:

```yaml
name: bottle

# A Homebrew bottle of a released version (dev88). Manual runs only. With dry_run (the default) the bottle stays a
# workflow artifact. Without it the release bottles-X.Y.Z is published: it is immutable, one attempt per version, and
# it is the owner's step.
on:
  workflow_dispatch:
    inputs:
      version:
        description: "X.Y.Z; Formula/redlite.rb on this ref already points at it"
        required: true
        type: string
      dry_run:
        description: "No release and no pull request"
        required: false
        default: true
        type: boolean

permissions:
  contents: read

concurrency:
  group: bottle-${{ inputs.version }}
  cancel-in-progress: false

defaults:
  run:
    shell: bash

env:
  V: ${{ inputs.version }}
  HOMEBREW_NO_AUTO_UPDATE: "1"
  HOMEBREW_NO_INSTALL_CLEANUP: "1"

jobs:
  build:
    name: Build the bottle (macos-15)
    runs-on: macos-15
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4

      - name: The formula is the one of this version
        run: |
          [[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "::error::version must be X.Y.Z"; exit 1; }
          grep -qF "version \"$V\"" Formula/redlite.rb
          grep -qF "/releases/download/v$V/" Formula/redlite.rb

      - name: brew install --build-bottle, brew test, brew bottle
        run: |
          brew update
          brew tap alfofire2/redlite "https://github.com/$GITHUB_REPOSITORY"
          brew trust --tap alfofire2/redlite
          formula="$(brew --repo alfofire2/redlite)/Formula/redlite.rb"
          cp Formula/redlite.rb "$formula"
          brew install --build-bottle alfofire2/redlite/redlite
          brew test alfofire2/redlite/redlite
          mkdir -p "$RUNNER_TEMP/out"
          cd "$RUNNER_TEMP/out"
          brew bottle --json --no-rebuild \
            --root-url="https://github.com/$GITHUB_REPOSITORY/releases/download/bottles-$V" alfofire2/redlite/redlite
          brew bottle --merge --write --no-commit ./redlite--*.bottle.json
          cp "$formula" redlite.rb
          for f in redlite--*.bottle.tar.gz; do mv "$f" "redlite-${f#redlite--}"; done
          rm -f ./*.json
          test -f "redlite-$V.arm64_sequoia.bottle.tar.gz"
          grep -A4 "bottle do" redlite.rb

      - uses: actions/upload-artifact@v4
        with:
          name: bottle
          path: ${{ runner.temp }}/out

  pour:
    name: Pour without developer tools
    needs: build
    strategy:
      fail-fast: false
      matrix:
        os: [macos-15, macos-26, xcode-27]
    runs-on: ${{ matrix.os }}
    timeout-minutes: 20
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: bottle
          path: /tmp/redlite-bottle

      - name: Remove the developer tools, then brew install must pour
        run: |
          brew update
          brew tap alfofire2/redlite "https://github.com/$GITHUB_REPOSITORY"
          brew trust --tap alfofire2/redlite
          formula="$(brew --repo alfofire2/redlite)/Formula/redlite.rb"
          cp /tmp/redlite-bottle/redlite.rb "$formula"
          sed -i '' 's|root_url ".*"|root_url "file:///tmp/redlite-bottle"|' "$formula"
          sudo rm -rf /Library/Developer/CommandLineTools
          for x in /Applications/Xcode*.app; do sudo mv "$x" "${x%.app}.off"; done
          sudo xcode-select --reset || true
          brew config > config.log
          grep -qx "CLT: N/A" config.log
          grep -qx "Xcode: N/A" config.log
          brew install alfofire2/redlite/redlite 2>&1 | tee install.log
          grep -q "Pouring redlite" install.log
          bin="$(brew --prefix)/bin"
          "$bin/redlite" --version | grep -qF "redlite $V"
          "$bin/redlite" doctor
          "$bin/redlite-generate" --help > /dev/null
          "$bin/redlite-qwen4-server" --help > /dev/null

  publish:
    name: Publish the bottle and open the pull request
    needs: [build, pour]
    if: ${{ inputs.dry_run == false }}
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      contents: write
      pull-requests: write
    env:
      GH_TOKEN: ${{ github.token }}
    steps:
      - uses: actions/checkout@v4

      - uses: actions/download-artifact@v4
        with:
          name: bottle
          path: /tmp/redlite-bottle

      - name: Release bottles-X.Y.Z, never "latest"
        run: |
          [[ "$GITHUB_REF" == refs/heads/main ]] || { echo "::error::publish from main only"; exit 1; }
          asset="$(echo /tmp/redlite-bottle/redlite-"$V".*.bottle.tar.gz)"
          gh release create "bottles-$V" "$asset" --target "$GITHUB_SHA" --latest=false \
            --title "Homebrew bottle $V" --notes "Homebrew bottle of release v$V, built by the bottle workflow."
          curl -fsSL "https://github.com/$GITHUB_REPOSITORY/releases/download/bottles-$V/$(basename "$asset")" | cmp - "$asset"

      - name: Pull request with the bottle block
        run: |
          cp /tmp/redlite-bottle/redlite.rb Formula/redlite.rb
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git checkout -b "bottle/$V"
          git commit -m "release $V: Homebrew bottle" Formula/redlite.rb
          git push origin "bottle/$V"
          gh pr create --base main --head "bottle/$V" --title "release $V: Homebrew bottle" \
            --body "The bottle block brew wrote for release bottles-$V." ||
            echo "::warning::no pull request (repository setting); open https://github.com/$GITHUB_REPOSITORY/compare/main...bottle/$V?expand=1"
```

**Steps**

- [ ] Write `tests/test_brew_formula.py`:

```python
"""dev88: scripts/dev/brew_formula.py keeps a bottle block only while it is for the same tarball."""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dev" / "brew_formula.py"
spec = importlib.util.spec_from_file_location("brew_formula", SCRIPT)
brew_formula = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brew_formula)

BLOCK = ('  bottle do\n'
         '    root_url "https://github.com/alfofire2/dwarfstar-red-lite/releases/download/bottles-1.2.3"\n'
         '    sha256 cellar: :any_skip_relocation, arm64_sequoia: "' + "a" * 64 + '"\n'
         '  end\n')


class BrewFormulaTests(unittest.TestCase):
    def test_bottle_block_kept_only_for_the_same_tarball(self):
        with tempfile.TemporaryDirectory() as d:
            tarball, out = Path(d) / "redlite-1.2.3-macos-arm64.tar.gz", Path(d) / "redlite.rb"
            tarball.write_bytes(b"one")

            def write():
                return subprocess.run([sys.executable, str(SCRIPT), "1.2.3", "--tarball", str(tarball), "--out", str(out)],
                                      check=True, capture_output=True, text=True).stdout

            self.assertNotIn("not kept", write())
            self.assertNotIn("bottle do", out.read_text())
            with_block = out.read_text().replace('  license "MIT"\n', '  license "MIT"\n\n' + BLOCK)
            out.write_text(with_block)
            write()
            self.assertEqual(out.read_text(), with_block)
            tarball.write_bytes(b"two")
            self.assertIn("bottle block not kept", write())
            self.assertNotIn("bottle do", out.read_text())

    def test_formula_and_template_need_macos_14(self):
        for text in ((ROOT / "Formula" / "redlite.rb").read_text(), brew_formula.TEMPLATE):
            self.assertIn("  depends_on macos: :sonoma\n", text)
            self.assertNotIn("depends_on :macos", text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] Add to `tests/test_workflows.py`:

```python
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
```

- [ ] Run the F3 loop: the three new tests fail.
- [ ] Change `brew_formula.py` and the one line of `Formula/redlite.rb`; add `bottle.yml`. Run the F3 loop: `OK`.
- [ ] Check the workflow without running it (Acceptance), add the "Homebrew bottle" section to the result page, then
  commit
  `dev88: a Homebrew bottle workflow; the formula asks for macOS 14 or later`.

**Acceptance**

- The F3 loop ends `OK`; `ruby -c Formula/redlite.rb` prints `Syntax OK`.
- YAML and shell syntax:

```bash
python3 - <<'EOF'
import subprocess, yaml
d = yaml.safe_load(open(".github/workflows/bottle.yml"))
print(list(d["jobs"]), d[True]["workflow_dispatch"]["inputs"]["dry_run"]["default"])
for job in d["jobs"].values():
    for step in job["steps"]:
        if "run" in step:
            subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)
print("shell OK")
EOF
# ['build', 'pour', 'publish'] True
# shell OK
```

- Read the three expressions: `inputs.dry_run == false` is true only for a real run (`inputs.*` is a boolean;
  `github.event.inputs.*` would be the string `"false"`); `needs: [build, pour]` means a failed pour publishes
  nothing; `runner.temp` is used only in a step's `with`.
- **Dry run (integrator, after the merge to `main`; the only dispatch allowed without the owner):**
  `gh workflow run bottle.yml -f version=0.11.0 -f dry_run=true`. Expected: `build` and the three `pour` jobs succeed,
  `publish` is skipped. This is the check of outcome O5 for the bottle.

**Traps** (from the study of Homebrew 7.0.19; each with its reason)

- A formula with no bottle is a source build whatever `def install` does, and only a source build runs the Command
  Line Tools checks. A formula that "only copies files" is what exists today.
- `v0.11.0` and later releases are immutable: no asset can be added. Hence `bottles-X.Y.Z`, and a deleted immutable
  release does not free its tag name: one publication per version.
- `--latest=false`, because the README links `releases/latest` for the tarball.
- `brew bottle` writes `redlite--X.Y.Z...` (two dashes) and downloads `redlite-X.Y.Z...` (one dash).
- `brew bottle` refuses a formula not installed with `--build-bottle`; without `--no-rebuild` it compares with
  `origin/HEAD` and may add `.1` to the name.
- A bottle pours on its macOS and newer ones only: `arm64_sequoia` covers 15, 26, 27. macOS 14 keeps the source path.
- `brew trust --tap` is required by Homebrew 7 for a third-party tap.
- `brew tap-new`'s workflows expect a repository named `homebrew-*`; do not use them.
- Removing the Command Line Tools removes `git`, so tap first. If `brew config` still finds Xcode, the `grep` fails:
  that is the guard, do not delete it.
- `set -o pipefail` (from `shell: bash`) is what makes `brew install | tee` fail.
- A `workflow_dispatch` workflow can be dispatched only once the file is on the default branch: it cannot be tried
  from the track branch.
- The repository does not allow Actions to create pull requests (read with
  `gh api repos/OWNER/REPO/actions/permissions/workflow` on 2026-12-24), so the last step prints a link instead of
  failing. Do not change the setting.
- A cask is not a way round: Homebrew quarantines it and the binaries are not notarized.
- A `pour` job that never gets a runner is capacity: rerun it.
- Every release drops the block (new `url` and `sha256`). Until the workflow has run for the new version,
  `brew install` and `brew upgrade` are source builds again.

**After the first published bottle** (integrator, not this branch): merge the bottle pull request, then

- README lines 73-77 (search `has no Homebrew bottle`): replace the paragraph with "Once a release's bottle is
  published, `brew install` on macOS 15 or later pours it and needs no Command Line Tools. Without a bottle, and on
  macOS 14, Homebrew asks for Command Line Tools that support your macOS (update them from Software Update), or use the
  tarball below."
- `scripts/package_release.sh` line 131 (search `The formula has no bottle`), inside the unquoted heredoc (keep the
  `\` before every backtick): replace that sentence, to the end of the paragraph, with "On macOS 15 or later it
  installs from the release's bottle once that is published; without one, and on macOS 14, Homebrew wants Command Line
  Tools that support your macOS, or use this tarball." (The tarball is packed before its bottle exists.)
- Run `brew install alfofire2/redlite/redlite` on a Mac whose tools are old (needs the owner's yes) and record the
  `Pouring` line.

**Result page:** section "Homebrew bottle": implemented and tested without a model; whether a dry run was done, with
its run number; that no bottle is published until it is. Under "Entries for shared files":

- CHANGELOG: "A `bottle` workflow (manual) builds and pour-tests a Homebrew bottle; `brew_formula.py` keeps a bottle
  block for the same tarball; the formula asks for macOS 14 or later."
- CLAUDE.md: `gh workflow run bottle.yml -f version=X.Y.Z   # dry run; -f dry_run=false publishes (owner, every release)`.

---

## F4: start-time checks of the Python and macOS versions

**Outcome:** an old Python gets one sentence instead of running unsupported, and `redlite doctor` warns below macOS 14.

**Files**

- Modify: `redlite/__init__.py` (line 1, `__version__`); `redlite/cli.py` (`cmd_doctor`, line 62; the `out = {` dict
  at line 66; line 94, search `macOS         :`); `tests/test_cli.py` (class `DoctorTests`, line 198).

**Interfaces**

- Consumes: `DoctorTests.run_doctor(home, project, engines, pi, *flags) -> (rc, stdout)`.
- Produces: `redlite doctor --json` keys `"macos"` (string or null) and `"macos_supported"` (boolean or null, null
  off macOS).

**Decisions**

- One check, in `redlite/__init__.py`, after `__version__`. Every entry point imports the package first: `bin/redlite`,
  the four console scripts of `pyproject.toml`, `python -m redlite.cli` (and `stream_cli`, `ffn_cli`, `topk_cli`), the
  Homebrew wrapper, the tarball alias, the server `delegate` starts. There is no `redlite/__main__.py`.

```python
import sys

__version__ = "0.11.0"

if sys.version_info < (3, 10):
    raise SystemExit("redlite: Python 3.10 or later is required, this is Python %d.%d (%s); run it with a newer one "
                     "(for example: brew install python@3.13)" % (sys.version_info[0], sys.version_info[1], sys.executable))
```

- The doctor warns when the major version is below 14, right after the `macOS` line, and the exit code does not
  change. The line, exactly:
  `WARNING       : macOS V is older than 14: the released binaries and the Homebrew formula need macOS 14 or later`

**Steps**

- [ ] Add to `tests/test_cli.py`, inside `DoctorTests`:

```python
    def test_macos_below_14_warns(self):
        import json
        import tempfile
        from unittest import mock
        from redlite import cli
        for version, old in (("13.6.1", True), ("14.0", False), ("26.7", False)):
            with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project, \
                    mock.patch.object(cli.platform, "system", return_value="Darwin"), \
                    mock.patch.object(cli.platform, "mac_ver", return_value=(version, ("", "", ""), "arm64")):
                rc, text = self.run_doctor(home, project, {"native_redlite_generate": True}, True)
                self.assertEqual(rc, 0)
                self.assertEqual("is older than 14" in text, old, version)
                report = json.loads(self.run_doctor(home, project, {"native_redlite_generate": True}, True, "--json")[1])
                self.assertEqual((report["macos"], report["macos_supported"]), (version, not old))
```

  and at the end of the file:

```python
class OldPythonTests(unittest.TestCase):
    """dev88: below Python 3.10 every entry point stops with one line."""

    def test_old_python_gets_one_line(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        code = ("import runpy, sys; sys.version_info = (3, 9, 6, 'final', 0); "
                "runpy.run_module(sys.argv[1], run_name='__main__')")
        for module in ("redlite.cli", "redlite.stream_cli", "redlite.ffn_cli", "redlite.topk_cli"):
            r = subprocess.run([sys.executable, "-c", code, module], cwd=root, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": str(root)})
            self.assertEqual(r.returncode, 1, module)
            self.assertEqual(r.stdout, "")
            self.assertRegex(r.stderr, r"^redlite: Python 3\.10 or later is required, this is Python 3\.9 \(.+\); [^\n]+\n$")
```

- [ ] Run the F4 loop: both new tests fail.
- [ ] Implement both changes. Run the F4 loop: `OK`; run the F1 loop too (the version line is still readable).
- [ ] Add the "Start-time checks" section to the result page, then commit
  `dev88: one line below Python 3.10, doctor warns below macOS 14`.

**Acceptance**

- The F4 loop ends `OK`.
- On a Mac with Apple's Python 3.9, `/usr/bin/python3 -m redlite.cli --version` prints the one line and exits 1.
- `ruff` and `make test` pass on the branch tip.

**Traps**

- At `ee851cb` `/usr/bin/python3` 3.9.6 still prints `redlite 0.11.0`: nothing breaks by itself. The refusal is a
  decision (`requires-python = ">=3.10"`, nothing is tested below it), not a bug fix.
- The check must stay valid syntax for old interpreters: `%` formatting, nothing newer in `__init__.py`.
- `tests/test_cli.py` has `unittest.main()` in the middle of the file; append classes at the end, as the others are.

**Result page:** section "Start-time checks". Under "Entries for shared files": CHANGELOG: "Below Python 3.10 the
launcher stops with one line; `redlite doctor` warns on macOS older than 14 and reports `macos` in `--json`."
