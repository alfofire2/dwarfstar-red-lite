#!/usr/bin/env python3
"""dev57: write Formula/redlite.rb for a release (URL and SHA-256 of the release tarball).

    python3 scripts/dev/brew_formula.py 0.5.5                  # hashes dist/redlite-0.5.5-macos-arm64.tar.gz
    python3 scripts/dev/brew_formula.py 0.5.5 --url-base file:///dir --out /tmp/redlite.rb   # local test

The repository is its own tap: brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite, then
brew trust --tap alfofire2/redlite (Homebrew 7 refuses formulae from untrusted taps) and brew install redlite.
The formula installs the native binaries (Qwen3-Next and, from 0.10.0, Qwen4's redlite-qwen4 and
redlite-qwen4-server), the stdlib-only `redlite` CLI and the redlite-worker skill from the tarball, plus `hf` for
`redlite download`. Formula/redlite.rb is written only at a release: until then it stays the last release's.
After the formula is committed, run the bottle workflow (`bottle.yml`) with dry_run=false: every release needs
its own bottle.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "alfofire2/dwarfstar-red-lite"

TEMPLATE = '''class Redlite < Formula
  desc "Native Metal runtime for Qwen3-Next-80B-A3B and Qwen4-35B-A3B on Apple Silicon Macs"
  homepage "https://github.com/{repo}"
  url "{url}"
  version "{version}"
  sha256 "{sha}"
  license "MIT"
{bottle}
  depends_on arch: :arm64
  depends_on "hf"
  depends_on macos: :sonoma
  depends_on "python@3.13"

  def install
    bin.install Dir["bin/redlite-*"]
    libexec.install "python/redlite"
    libexec.install "python/integrations"   # the skill `redlite setup-claude-code` installs (read next to the package)
    (bin/"redlite").write <<~EOS
      #!/bin/sh
      PYTHONPATH="#{{libexec}}" exec "#{{Formula["python@3.13"].opt_bin}}/python3.13" -m redlite.cli "$@"
    EOS
  end

  def caveats
    <<~EOS
      Models go to ~/.redlite/models (set REDLITE_MODELS to change it):
        redlite download 24gb        # 19.3 GB, the Red Lite F2 file (48gb: IQ3_XXS for 48 GiB Macs)
        redlite download mtp         # 2.4 GB, the MTP head (faster decode, same output)
        redlite chat
      On a 24 GiB Mac, `redlite doctor` prints the GPU limit that keeps every expert resident.
      Qwen4-35B-A3B on Red Lite's own runtime (measured on a 48 GiB Mac only):
        redlite download qwen4-ista-iq3s && redlite download qwen4-table
        redlite serve --qwen4 ista-iq3s --native
      Without --native, --qwen4 runs llama.cpp at its own pin, not installed: build llama-server at the commit
      of the repository's scripts/bootstrap_qwen4.sh and set REDLITE_QWEN4_LLAMA_SERVER to it. A server
      `redlite delegate` starts is the native one with `redlite delegate --native --build ista-iq3s ...`
      (or REDLITE_DELEGATE_NATIVE=1). `redlite doctor` lists the Qwen4 pieces it finds.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/redlite --version")
    assert_match "redlite-generate", shell_output("#{{bin}}/redlite-generate --help 2>&1")
    assert_match "redlite-qwen4-server", shell_output("#{{bin}}/redlite-qwen4-server --help 2>&1")
    assert_predicate libexec/"integrations/claude-code/redlite-worker/SKILL.md", :exist?
  end
end
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bottle_block(old: str, url: str, sha: str) -> str:
    """The bottle block of the formula being replaced, only while it is still for the same tarball."""
    m = re.search(r"^  bottle do\n.*?^  end\n", old, re.M | re.S)
    return "\n" + m.group(0) if m and f'url "{url}"' in old and f'sha256 "{sha}"' in old else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("--tarball", help="default: dist/redlite-VERSION-macos-arm64.tar.gz")
    ap.add_argument("--url-base", help="override the URL's base (local tests: file:///dir)")
    ap.add_argument("--out", default=str(ROOT / "Formula" / "redlite.rb"))
    a = ap.parse_args()
    tarball = Path(a.tarball or ROOT / "dist" / f"redlite-{a.version}-macos-arm64.tar.gz")
    base = a.url_base or f"https://github.com/{REPO}/releases/download/v{a.version}"
    # the version is explicit: from "redlite-X-macos-arm64.tar.gz" Homebrew guesses "64" (seen on the M4 Pro, dev57c)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    old = out.read_text() if out.exists() else ""
    url, digest = f"{base}/{tarball.name}", sha256(tarball)
    bottle = bottle_block(old, url, digest)
    if "  bottle do\n" in old and not bottle:
        print("bottle block not kept (another tarball): run the bottle workflow")
    out.write_text(TEMPLATE.format(repo=REPO, url=url, version=a.version, sha=digest, bottle=bottle))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
