# Development

This page was part of the [README](../README.md).

Run tests:

```bash
make test
```

`scripts/dev/local_ci.sh` runs the model-free checks (ruff, `make native`, `make sanitize`,
`make test`) on macOS or Linux; the hosted CI (`.github/workflows/ci.yml`) runs the same on every pull request and push
to `main`. Everything that needs
Metal or the model runs locally with `scripts/regress_m4.sh MODEL`.

Build a binary release tarball (Apple Silicon only; `-mcpu=apple-m1`, macOS ≥ 14):

```bash
scripts/package_release.sh          # dist/redlite-<version>-macos-arm64.tar.gz + .sha256 (binaries + python/redlite)
python3 scripts/dev/brew_formula.py <version>   # Formula/redlite.rb for that tarball; commit it after the release
```

What a release carries, from 0.10.0:

- The tarball has `bin/redlite-qwen4` and `bin/redlite-qwen4-server` next to the Qwen3 tools (all built with
  `-mcpu=apple-m1`; the script runs their model-free selftests) and `python/integrations/claude-code/redlite-worker`
  for `redlite setup-claude-code`.
- `brew_formula.py` writes a formula that also installs `python/integrations`, tests `redlite-qwen4-server --help`
  and the skill, and says in its caveats that Qwen4's llama.cpp is not installed (`REDLITE_QWEN4_LLAMA_SERVER`, or
  `--native`).
- Steps: bump `VERSION`, `pyproject.toml`, `redlite/__init__.py` and add the `## X.Y.Z` heading, merge, wait for the
  CI of `main`, then, each as its own command: `git pull`, `scripts/release.sh check X.Y.Z`,
  `scripts/release.sh build X.Y.Z`, one real-model answer with the tarball's binaries,
  `scripts/release.sh publish X.Y.Z --notes FILE` (read it, then add `--yes`), then the formula, then the bottle (the
  owner's step: `gh workflow run bottle.yml -f version=X.Y.Z -f dry_run=false` and the merge of its pull request). A
  release without that last step has no bottle.

Inspect the launch command without executing it:

```bash
redlite run MODEL.gguf --dry-run
redlite serve MODEL.gguf --dry-run
```

See:

- [`docs/FINDINGS.md`](FINDINGS.md): results and charts;
- [`docs/README.md`](README.md): every milestone, with what was measured where;
- [`docs/ROADMAP.md`](ROADMAP.md);
- the launcher (0.2): [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/MEMORY.md`](MEMORY.md),
  [`docs/BENCHMARK.md`](BENCHMARK.md), [`docs/DS4_ADAPTATION.md`](DS4_ADAPTATION.md);
- [`NOTICE.md`](../NOTICE.md).
