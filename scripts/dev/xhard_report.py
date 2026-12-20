#!/usr/bin/env python3
"""dev86: one table from the JSON files of `agent_eval.py --suite xhard --json` runs.

    python3 scripts/dev/xhard_report.py .deps/weekend/xhard_*.json

Files are named xhard_NAME_EFFORT_DRIVER_rRUN.json; runs of one (NAME, EFFORT, DRIVER) share a row. Prints a
summary table (tasks passed and hidden-test score per run, wall time, tokens written, GPU energy, stops) and a
per-task table of scores, both as Markdown.
"""
import json
import sys
from pathlib import Path


def parse(path: Path):
    name, effort, driver, run = path.stem[len("xhard_"):].rsplit("_", 3)
    return (name, effort, driver), int(run.lstrip("r")), json.loads(path.read_text())


def summary(runs: dict) -> list[str]:
    out = ["| file | effort | driver | passed per run | hidden tests | wall min | tokens written (K) | GPU kJ | stops |",
           "|---|---|---|---|---:|---:|---:|---:|---|"]
    for (name, effort, driver), by_run in sorted(runs.items()):
        passed, score, wall, toks, kj, stops = [], [], [], [], [], []
        for _, tasks in sorted(by_run.items()):
            passed.append(f"{sum(bool(t['pass']) for t in tasks)}/{len(tasks)}")
            got, of = (sum(t["score"][i] for t in tasks if t.get("score")) for i in (0, 1))
            score.append(f"{100 * got / of:.1f} %" if of else "-")
            wall.append(f"{sum(t['wall_s'] for t in tasks) / 60:.0f}")
            toks.append(f"{sum(t.get('completion_tokens') or 0 for t in tasks) / 1000:.0f}")
            kj.append(f"{sum(t.get('gpu_j') or 0 for t in tasks) / 1000:.0f}")
            stops += [f"{t['id']}: {t['stopped']}" for t in tasks if t.get("stopped")]
            stops += [f"{t['id']}: retried ({', '.join(t['retried'])})" for t in tasks if t.get("retried")]
        cells = [name, effort, driver] + [", ".join(c) for c in (passed, score, wall, toks, kj)] + ["; ".join(stops) or "none"]
        out.append("| " + " | ".join(cells) + " |")
    return out


def per_task(runs: dict) -> list[str]:
    keys = sorted(runs)
    ids = list(dict.fromkeys(t["id"] for k in keys for tasks in runs[k].values() for t in tasks))
    out = ["| task | " + " | ".join(f"{n} {e} {d}" for n, e, d in keys) + " |", "|---|" + "---|" * len(keys)]
    for i in ids:
        row = []
        for k in keys:
            cell = []
            for _, tasks in sorted(runs[k].items()):
                t = next((t for t in tasks if t["id"] == i), None)
                cell.append("-" if t is None else f"{t['score'][0]}/{t['score'][1]}" if t.get("score") else "pass" if t["pass"] else "FAIL")
            row.append(", ".join(cell))
        out.append(f"| {i} | " + " | ".join(row) + " |")
    return out


def main(argv: list[str]) -> int:
    runs: dict = {}
    for p in map(Path, argv):
        key, run, tasks = parse(p)
        runs.setdefault(key, {})[run] = tasks
    if not runs:
        print(__doc__)
        return 2
    print("\n".join(summary(runs) + [""] + per_task(runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
