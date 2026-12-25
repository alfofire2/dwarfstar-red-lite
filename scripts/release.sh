#!/usr/bin/env bash
# Check, build and publish a release. It is refused from the wrong, dirty, stale, mislabelled or untested checkout.
#
#   scripts/release.sh check|build|publish X.Y.Z [--allow-no-macos-ci]   (publish: --notes FILE [--yes])
#
# build packages with scripts/package_release.sh (it runs a Metal self-test: go through the GPU job lock).
# publish only prints its commands without --yes. Exit 0 ok, 1 refused, 2 usage. Runs on /bin/bash 3.2.
set -euo pipefail

usage() {
  echo "usage: release.sh check|build|publish X.Y.Z [--allow-no-macos-ci]   (publish: --notes FILE [--yes])" >&2
  exit 2
}

die() {
  echo "release.sh: $1" >&2
  exit 1
}

CMD="${1:-}"
V="${2:-}"
case "$CMD" in
  check|build|publish) ;;
  *) usage;;
esac
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || usage
shift 2
ALLOW_NO_MACOS=0
NOTES=""
YES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-no-macos-ci)
      ALLOW_NO_MACOS=1
      shift;;
    --notes)
      [[ "$CMD" == publish && $# -ge 2 ]] || usage
      NOTES="$2"
      shift 2;;
    --yes)
      [[ "$CMD" == publish ]] || usage
      YES=1
      shift;;
    *) usage;;
  esac
done
if [[ "$CMD" == publish ]]; then
  [[ -n "$NOTES" ]] || usage
  if [[ ! -f "$NOTES" ]]; then
    echo "release.sh: notes file not found: $NOTES" >&2
    exit 2
  fi
  NOTES="$(cd "$(dirname "$NOTES")" && pwd)/$(basename "$NOTES")"
fi
cd "$(dirname "$0")/.."

NAME="redlite-$V-macos-arm64"
TARBALL="dist/$NAME.tar.gz"
TAGGED=""     # commit of the tag vX.Y.Z, set by checks
UNPACK=""
DOWNLOAD=""
UNPROVEN=""   # set while the tarball this run built has not passed its assertions

cleanup() {
  rm -rf "$UNPACK" "$DOWNLOAD"
  if [[ -n "$UNPROVEN" ]]; then
    rm -f "$TARBALL" "$TARBALL.sha256"
  fi
}
trap cleanup EXIT

checks() {
  local branch status head short a b c ids id names passed

  branch="$(git rev-parse --abbrev-ref HEAD)"
  [[ "$branch" == main ]] || die "not on main (on $branch)"

  status="$(git status --porcelain --untracked-files=normal)"   # whatever status.showUntrackedFiles says
  if [[ -n "$status" ]]; then
    echo "release.sh: the tree is not clean" >&2
    echo "$status" >&2
    exit 1
  fi

  git fetch --quiet --tags origin || die "cannot fetch from origin"
  head="$(git rev-parse HEAD)"
  short="$(git rev-parse --short HEAD)"
  [[ "$head" == "$(git rev-parse origin/main)" ]] ||
    die "HEAD ($short) is not origin/main ($(git rev-parse --short origin/main)): pull or push first, as its own command"

  a="$(tr -d '[:space:]' <VERSION)"
  b="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml)"
  c="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' redlite/__init__.py)"
  [[ "$V" == "$a" && "$V" == "$b" && "$V" == "$c" ]] ||
    die "versions disagree: asked $V, VERSION $a, pyproject.toml $b, redlite/__init__.py $c"

  grep -qE "^## ${V//./\\.}( |$)" CHANGELOG.md || die "CHANGELOG.md has no \"## $V\" heading"

  TAGGED="$(git rev-parse -q --verify "v$V^{commit}")" || TAGGED=""
  [[ -z "$TAGGED" || "$TAGGED" == "$head" ]] ||
    die "tag v$V exists on another commit ($(git rev-parse --short "$TAGGED"))"

  if [[ "$CMD" == publish ]]; then
    [[ -e "$TARBALL" ]] || die "$TARBALL is missing; run build first"
  else
    [[ ! -e "$TARBALL" ]] || die "$TARBALL already exists; move it away, it is not overwritten"
  fi

  # the full hash: an abbreviated one finds no run
  ids="$(gh run list --workflow ci.yml --commit "$head" --json databaseId |
    python3 -c 'import json, sys; print(*[r["databaseId"] for r in json.load(sys.stdin)])')" ||
    die "cannot read the CI runs with gh"
  passed=""
  for id in $ids; do
    names="$(gh run view "$id" --json jobs |
      python3 -c 'import json, sys; print(*[j["name"] for j in json.load(sys.stdin)["jobs"] if j["conclusion"] == "success"], sep="\n")')" ||
      die "cannot read the CI runs with gh"
    passed="$passed$names"$'\n'
  done
  grep -q '^Linux / ' <<<"$passed" || die "no successful Linux CI job for $short"
  if ! grep -q '^macOS / ' <<<"$passed"; then
    [[ "$ALLOW_NO_MACOS" == 1 ]] ||
      die "no successful macOS CI job for $short; rerun a dropped one (gh run rerun RUN_ID --failed) or pass --allow-no-macos-ci"
    echo "release.sh: NOTE: no successful macOS CI job for $short, going on because of --allow-no-macos-ci"
  fi
}

assert_tarball() {
  local info got short b m

  (cd dist && shasum -a 256 -c "$NAME.tar.gz.sha256") >/dev/null 2>&1 ||
    die "$TARBALL.sha256 does not match the tarball; move both away and run build again"

  UNPACK="$(mktemp -d)"
  tar -xzf "$TARBALL" -C "$UNPACK" || die "$TARBALL cannot be unpacked"
  info="$UNPACK/$NAME/BUILDINFO"
  got="$(awk '$1=="version"{print $2}' "$info")" || got=""
  [[ "$got" == "$V" ]] || die "BUILDINFO says version $got, expected $V"
  got="$(awk '$1=="commit"{print $2}' "$info")" || got=""
  short="$(git rev-parse --short HEAD)"
  [[ "$got" == "$short" ]] || die "BUILDINFO names commit $got, HEAD is $short"

  # what the linker did: BUILDINFO's minos line only repeats the variable
  for b in redlite-generate redlite-server redlite-engine redlite-qwen4 redlite-qwen4-server; do
    m="$(vtool -show-build "$UNPACK/$NAME/bin/$b" 2>/dev/null | awk '$1=="minos"{print $2}')" || m=""
    [[ "$m" == 14.0 ]] || die "$b has minimum macOS $m, expected 14.0"
  done
}

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$YES" == 1 ]]; then
    "$@"
  fi
}

publish() {
  local tmp=TMP
  if [[ "$YES" == 1 ]]; then
    DOWNLOAD="$(mktemp -d)"
    tmp="$DOWNLOAD"
  fi
  if [[ -z "$TAGGED" ]]; then
    run git tag -a "v$V" -m "Red Lite $V" HEAD
  fi
  run git push origin "v$V"
  run gh release create "v$V" "$TARBALL" "$TARBALL.sha256" --title "Red Lite $V" --notes-file "$NOTES" --verify-tag
  run gh release download "v$V" --dir "$tmp" --pattern "$NAME.tar.gz*"
  echo "+ (cd $tmp; shasum -a 256 -c $NAME.tar.gz.sha256)"
  if [[ "$YES" == 1 ]]; then
    (
      cd "$tmp"
      shasum -a 256 -c "$NAME.tar.gz.sha256"
    )
  fi

  # never run here; needed at every release, because a new tarball drops the old bottle block
  cat <<EOF
then, as the owner, each as its own command, on main:
  python3 scripts/dev/brew_formula.py $V
  git commit -m "release $V: Homebrew formula" Formula/redlite.rb
  git push origin main
  gh workflow run bottle.yml -f version=$V -f dry_run=false
  when it has finished: merge the pull request of branch bottle/$V (open it if the run printed a link)
EOF
  if [[ "$YES" != 1 ]]; then
    echo "nothing was run: add --yes"
  fi
}

checks
case "$CMD" in
  check)
    echo "check: OK $V ($(git rev-parse --short HEAD))";;
  build)
    UNPROVEN=1   # checks() proved there was no tarball: whatever is there after a failure is this run's
    bash scripts/package_release.sh
    assert_tarball
    UNPROVEN=""
    echo "build: OK $TARBALL"
    echo "now run one real-model answer with the tarball's binaries (docs/DEVELOPMENT.md, What a release carries)";;
  publish)
    assert_tarball
    publish;;
esac
