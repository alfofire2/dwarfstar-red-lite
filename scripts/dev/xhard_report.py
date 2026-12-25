#!/usr/bin/env python3
"""dev86: one table from the JSON files of `agent_eval.py --suite xhard --json` runs.

    python3 scripts/dev/xhard_report.py .deps/weekend/xhard_*.json

Files are named xhard_NAME_EFFORT_DRIVER_rRUN.json; runs of one (NAME, EFFORT, DRIVER) share a row. Prints a
summary table (tasks passed and hidden-test score per run, wall time, tokens written, GPU energy, stops) and a
per-task table of scores, both as Markdown. dev88: when a record has a planner's usage (--driver claude) a third table
gives it; a file with a FILE.limit beside it (a usage limit stopped that run) is left out.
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
            kj.append(f"{sum(t.get('gpu_j') or 0 for t in tasks) / 1000:.0f}" if any("gpu_j" in t for t in tasks) else "-")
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


def planner(runs: dict) -> list[str]:
    """dev88: what the planner of `--driver claude` used; nothing when no record has it."""
    if not any("planner_output_tokens" in t for by_run in runs.values() for tasks in by_run.values() for t in tasks):
        return []
    out = ["| file | effort | driver | planner model, effort, claude | passed per run | input K | cache write K "
           "| cache read K | output K | cost USD | planner edits | partial |", "|---|---|---|---|---|" + "---:|" * 7]
    for (name, effort, driver), by_run in sorted(runs.items()):
        who, cols = [], [[] for _ in range(8)]
        for _, tasks in sorted(by_run.items()):
            mine = [t for t in tasks if "planner_output_tokens" in t]
            row = [f"{sum(bool(t['pass']) for t in tasks)}/{len(tasks)}"] + ["-"] * 7
            if mine:
                who += [f"{t.get('planner_model')}, {t.get('planner_effort')}, {t.get('claude_version')}" for t in mine]
                row[1:5] = [f"{sum(t[f'planner_{k}_tokens'] for t in mine) / 1000:.1f}"
                            for k in ("input", "cache_write", "cache_read", "output")]
                partial = sum(bool(t.get("planner_usage_partial")) for t in mine)
                cost = sum(t.get("planner_cost_usd") or 0 for t in mine)   # a timed-out task has none
                row[5:] = [(">= " if partial else "") + f"{cost:.2f}",
                           str(sum(len(t.get("planner_edits") or []) for t in mine)), str(partial)]
            for col, value in zip(cols, row):
                col.append(value)
        cells = [name, effort, driver, "; ".join(dict.fromkeys(who)) or "-"] + [", ".join(c) for c in cols]
        out.append("| " + " | ".join(cells) + " |")
    return out


def main(argv: list[str]) -> int:
    runs: dict = {}
    for p in map(Path, argv):
        if Path(f"{p}.limit").exists():
            print(f"not aggregated (a usage limit stopped this run): {p.name}", file=sys.stderr)
            continue
        key, run, tasks = parse(p)
        runs.setdefault(key, {})[run] = tasks
    if not runs:
        print(__doc__)
        return 2
    third = planner(runs)
    print("\n".join(summary(runs) + [""] + per_task(runs) + ([""] + third if third else [])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
