# Contributing

## Build and test

- `make test`: the Python tests. No model and no Metal needed.
- `ruff check redlite tests --select E9,F63,F7,F82`
- `scripts/dev/local_ci.sh` (macOS or Linux): runs ruff, compileall, `make native`, `make sanitize` and `make test`,
  and prints `LOCAL CI: PASS`. It is required before a merge.
- A change under `native/` also needs the model checks on Apple Silicon: `scripts/regress_m4.sh MODEL`, and for Qwen4
  `scripts/dev/qwen4_metal_check.sh MODEL`.

## Changes

- Branch from `main`.
- One topic per pull request.
- No new dependency in `redlite/`.
- For the native runtime llama.cpp is an oracle only: its code is never copied or linked into a Red Lite binary. The
  launcher runs it as a separate program. Some of its data tables are copied. Third-party attribution is in
  [NOTICE.md](NOTICE.md).

## The honesty rule

- "Implemented", "tested without a model" and "measured" are three different things. Say which one you mean.
- A measurement names the machine, the date, the model file and the command.
- No claim for a machine it did not run on.
- An attempt that was reverted goes into [docs/WHAT_DID_NOT_WORK.md](docs/WHAT_DID_NOT_WORK.md) with its number.

## Hardware reports

Tell us what Red Lite did on your Mac, working or not, with the
[hardware report form](https://github.com/alfofire2/dwarfstar-red-lite/issues/new?template=hardware-report.yml).
It asks for six things:

1. Mac model and chip
2. Unified memory (GiB)
3. macOS version
4. Model file
5. The command you ran
6. Numbers and output

The output of `redlite doctor` helps too; that field is optional.
