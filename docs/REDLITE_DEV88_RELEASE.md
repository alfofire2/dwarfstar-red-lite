# dev88: release tools

Track F of the [dev88 plan](REDLITE_DEV88_PLAN.md).

## Scope boundary

- Implemented: `scripts/release.sh check|build|publish` (F1).
- Tested without a model, on 2026-12-25 on the Apple M4 Max (macOS 27.3.1, `/bin/bash` 3.2.57): the script against a
  temporary repository with a bare origin, a fake `gh`, a fake `package_release.sh` and a fake `vtool`
  (`tests/test_release_script.py`, 18 tests). The line that reads `vtool -show-build` was also run once with the real
  `vtool` on throwaway binaries built for macOS 14.0 and 15.0, and on a missing file.
- Not checked: no release was made with the script. It has not run against the real `gh` or the real origin, has not
  built a real tarball, and has not been run on Linux.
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

## Entries for shared files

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
