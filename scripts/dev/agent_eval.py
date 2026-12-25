#!/usr/bin/env python3
"""dev60: a small coding-agent check of a running redlite-server, driven by the pi coding agent.

Each task starts in a fresh directory with its fixture files, runs `pi -p TASK` against the server, and is graded by
a script (tests that must pass, files that must or must not change, an answer that must contain given facts).
Per task: pass/fail, wall time, and from the server's log the requests, prompt tokens and the share that reused the
engine state.

    redlite-server MODEL --port 8091 --cache-mib full --context 32768 2> server.log &
    python3 scripts/dev/agent_eval.py --server-log server.log --json results.json

pi reads its provider from PI_CODING_AGENT_DIR/models.json (--agent-dir writes one for 127.0.0.1:PORT).

dev88: `--driver claude` runs Claude Code as the planner in an environment of its own (--claude-config), with a pinned
model and effort, and can be continued with --resume. `--driver alone` is that planner without the worker.
Exit codes: 0 all passed, 1 some task failed, 2 bad arguments, 69 the worker's server stopped answering, 70 the planner
could not run, 75 a usage limit of the planner's account; with 69, 70 and 75 nothing is recorded for the task in
progress.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

TASKS = [
    {
        "id": "new_code",
        "prompt": "Create primes.py with a function is_prime(n) and a unittest file test_primes.py with a few tests, "
                  "then run the tests with python3 -m unittest and report the result.",
        "files": {},
        "check": "import primes\n"
                 "assert [n for n in range(-3, 30) if primes.is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]\n"
                 "assert primes.is_prime(7919) and not primes.is_prime(7917)\n"
                 "import subprocess, sys\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', '-q'], capture_output=True, text=True)\n"
                 "assert r.returncode == 0 and 'Ran 0 tests' not in r.stderr, r.stderr\n",
    },
    {
        "id": "bug_fix",
        "prompt": "The tests in test_stats.py fail. Find and fix the bug in stats.py. Do not change the tests.",
        "files": {
            "stats.py": "def mean(xs):\n    return sum(xs) / len(xs)\n\n\n"
                        "def median(xs):\n    s = sorted(xs)\n    n = len(s)\n    mid = n // 2\n"
                        "    if n % 2:\n        return s[mid]\n    return (s[mid] + s[mid + 1]) / 2\n",
            "test_stats.py": "import unittest\nfrom stats import mean, median\n\n\nclass T(unittest.TestCase):\n"
                             "    def test_mean(self):\n        self.assertEqual(mean([1, 2, 3]), 2)\n\n"
                             "    def test_median_odd(self):\n        self.assertEqual(median([3, 1, 2]), 2)\n\n"
                             "    def test_median_even(self):\n        self.assertEqual(median([4, 1, 3, 2]), 2.5)\n",
        },
        "unchanged": ["test_stats.py"],
        "check": "import subprocess, sys\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', '-q'], capture_output=True, text=True)\n"
                 "assert r.returncode == 0, r.stderr\n"
                 "from stats import median\nassert median([10, 1, 7, 3, 5, 9]) == 6\n",
    },
    {
        "id": "rename",
        "prompt": "Rename the function get_data to load_records everywhere in this project (definition and every "
                  "use). Then run python3 main.py to check that it still works.",
        "files": {
            "utils.py": "def get_data():\n    return [('ada', 36), ('linus', 28), ('grace', 45)]\n",
            "report.py": "from utils import get_data\n\n\ndef oldest():\n    return max(get_data(), key=lambda r: r[1])[0]\n",
            "main.py": "from utils import get_data\nfrom report import oldest\n\n"
                       "print(len(get_data()), 'records; oldest:', oldest())\n",
        },
        "check": "import pathlib, subprocess, sys\n"
                 "src = ''.join(p.read_text() for p in pathlib.Path('.').glob('*.py') if p.name != 'check_task.py')\n"
                 "assert 'get_data' not in src and 'def load_records' in src\n"
                 "r = subprocess.run([sys.executable, 'main.py'], capture_output=True, text=True)\n"
                 "assert r.stdout.strip() == '3 records; oldest: grace', r.stdout + r.stderr\n",
    },
    {
        "id": "read_answer",
        "prompt": "Read server.py. What port does it listen on by default, and which environment variable overrides "
                  "it? Answer in one sentence; do not modify any file.",
        "files": {
            "server.py": "import os\nimport http.server\n\nDEFAULT_PORT = 8443\n\n\ndef port():\n"
                         "    return int(os.environ.get('APP_LISTEN_PORT', DEFAULT_PORT))\n\n\n"
                         "if __name__ == '__main__':\n"
                         "    http.server.HTTPServer(('', port()), http.server.SimpleHTTPRequestHandler).serve_forever()\n",
        },
        "unchanged": ["server.py"],
        "answer": ["8443", "APP_LISTEN_PORT"],
    },
    {
        "id": "add_flag",
        "prompt": "Add a --verbose flag to cli.py (use argparse). When it is given, print 'verbose on' before the "
                  "normal output; without it the output must not change. Run it both ways to show it works.",
        "files": {
            "cli.py": "import sys\n\n\ndef main():\n    print('hello from cli')\n\n\n"
                      "if __name__ == '__main__':\n    main()\n",
        },
        "check": "import subprocess, sys\n"
                 "a = subprocess.run([sys.executable, 'cli.py'], capture_output=True, text=True).stdout\n"
                 "b = subprocess.run([sys.executable, 'cli.py', '--verbose'], capture_output=True, text=True).stdout\n"
                 "assert a.strip() == 'hello from cli', a\n"
                 "assert b.strip().splitlines() == ['verbose on', 'hello from cli'], b\n",
    },
]

# dev62: harder tasks on a copy of this repository (git archive of HEAD): new code in a large file, reading C,
# a planted bug, and one long session of four prompts in the same pi session.
REPO_TASKS = [
    {
        "id": "models_json",
        "repo": True,
        "prompt": "Add a --json option to the `redlite models` command (redlite/cli.py): instead of the table it prints "
                  "a JSON list with one object per variant (key, repo, filename, nominal_gb, quality, recommended_mode). "
                  "Add a unit test for it in tests/test_cli.py, then run "
                  "python3 -m unittest discover -s tests -p test_cli.py and make sure it passes.",
        "check": "import json, subprocess, sys, os\n"
                 "sys.path.insert(0, '.')\n"
                 "from redlite.model_catalog import VARIANTS\n"
                 "env = {**os.environ, 'PYTHONPATH': '.'}\n"
                 "out = subprocess.run([sys.executable, '-m', 'redlite.cli', 'models', '--json'], capture_output=True, text=True, env=env)\n"
                 "d = json.loads(out.stdout)\n"
                 "assert isinstance(d, list) and len(d) == len(VARIANTS), out.stdout[:200]\n"
                 "assert {x['key'] for x in d} == set(VARIANTS) and all('filename' in x and 'repo' in x for x in d)\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_cli.py'], capture_output=True, text=True, env=env)\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n"
                 "t = open('tests/test_cli.py').read()\n"
                 "assert 'models' in t and '--json' in t\n",
    },
    {
        "id": "explain_stop",
        "repo": True,
        "prompt": "In native/redlite_native_server.c, how are stop sequences handled while an answer is streamed? Name "
                  "the function that finds them, and say what happens to generated text that could be the start of a "
                  "stop sequence. Answer briefly; do not modify any file.",
        "unchanged_tree": True,
        "answer": ["rl_stop_scan"],
        "answer_any": ["hold", "held", "keep", "kept", "buffer", "pending"],
    },
    {
        "id": "fix_planner",
        "repo": True,
        "patch": [("redlite/planner.py", "NATIVE_SLOT_STATE_POSITIONS * (parallel - 1)", "NATIVE_SLOT_STATE_POSITIONS * parallel")],
        "prompt": "A test in tests/test_native_defaults.py fails. Find the cause in the redlite package and fix it; do "
                  "not change the tests. Run python3 -m unittest discover -s tests -p test_native_defaults.py to confirm.",
        "unchanged": ["tests/test_native_defaults.py"],
        "check": "import subprocess, sys, os\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_native_defaults.py'],"
                 " capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n",
    },
    {
        "id": "long_session",
        "repo": True,
        "prompts": [
            "Read redlite/planner.py and explain in three sentences what native_gpu_plan returns and in which order "
            "it tries the configurations.",
            "Now read the function _gpu_tuning in redlite/cli.py and say how it uses native_gpu_plan.",
            "Which test class in tests/test_native_defaults.py covers native_gpu_plan? Name it.",
            "Add one more test method to that class: with a GPU limit of 1 MiB nothing fits, so native_gpu_plan must "
            "return None. Then run python3 -m unittest discover -s tests -p test_native_defaults.py.",
        ],
        "answer": ["GpuPlanTests"],
        "check": "import subprocess, sys, os, re\n"
                 "src = open('tests/test_native_defaults.py').read()\n"
                 "cls = src[src.index('class GpuPlanTests'):]\n"
                 "cls = cls[:cls.index('\\nclass ', 1)] if '\\nclass ' in cls[1:] else cls\n"
                 "assert 'None' in cls and len(re.findall(r'def test_', cls)) >= 2, 'no new test in GpuPlanTests'\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_native_defaults.py'],"
                 " capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n",
    },
]

# dev65: harder tasks, still on a copy of this repository: two bugs in two modules, a rename across files, tests graded
# by mutants, a C feature compiled and exercised by the check, reading C, and a three-prompt debugging session.
_FAKE_BUILD = ("import subprocess, sys, os, re, json, tempfile, time, urllib.request, urllib.error\n"
               "cc = 'clang'\n"
               "b = os.path.join(tempfile.mkdtemp(), 'fake')\n"
               "subprocess.run([cc, '-O1', '-std=c11', '-D_POSIX_C_SOURCE=200809L', '-Wall', '-Wextra', '-Werror', '-Inative',\n"
               "                'native/redlite_native_server.c', 'native/redlite_native_server_fake.c', '-lm', '-pthread', '-o', b], check=True)\n"
               "p = subprocess.Popen([b, '--port', '0'], stdout=subprocess.PIPE, text=True)\n"
               "port = int(re.search(r'127\\.0\\.0\\.1:(\\d+)', p.stdout.readline()).group(1))\n"
               "def post(n):\n"
               "    body = json.dumps({'model': 'x', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': n}).encode()\n"
               "    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'})\n"
               "    try:\n"
               "        r = urllib.request.urlopen(req, timeout=20); return r.status, r.read().decode()\n"
               "    except urllib.error.HTTPError as e:\n"
               "        return e.code, e.read().decode()\n")
_MUTANTS = ("import subprocess, sys, os\n"
            "def run():\n"
            "    return subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_quant_mix.py'],\n"
            "                          capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
            "r = run(); assert r.returncode == 0 and 'Ran 0 tests' not in r.stderr, 'tests do not pass: ' + r.stderr[-300:]\n"
            "src = open('scripts/dev/quant_mix.py').read()\n"
            "killed = []\n"
            "for old, new in [('range(int(a), int(b or a) + 1)', 'range(int(a), int(b or a))'),\n"
            "                 ('layers(where) if where else None', 'layers(where) if where else set()')]:\n"
            "    assert src.count(old) == 1, 'quant_mix.py was changed: ' + old\n"
            "    open('scripts/dev/quant_mix.py', 'w').write(src.replace(old, new))\n"
            "    killed.append(run().returncode != 0)\n"
            "    open('scripts/dev/quant_mix.py', 'w').write(src)\n"
            "assert all(killed), f'mutants not caught: {killed}'\n")
HARD_TASKS = [
    {
        "id": "two_bugs",
        "repo": True,
        "patch": [("redlite/model_catalog.py", '"24gb": "redlite_f2",', '"24gb": "redlite_e3",'),
                  ("redlite/planner.py", "NATIVE_KV_MIB_PER_POS = 48.0 / 1024.0", "NATIVE_KV_MIB_PER_POS = 4.8 / 1024.0")],
        "prompt": "Some tests in tests/test_native_defaults.py fail. Find every cause in the redlite package and fix them; "
                  "do not change the tests. Run python3 -m unittest discover -s tests -p test_native_defaults.py to confirm.",
        "unchanged": ["tests/test_native_defaults.py"],
        "check": "import subprocess, sys, os\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_native_defaults.py'],"
                 " capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n",
    },
    {
        "id": "rename",
        "repo": True,
        "prompt": "Rename the function native_plan_context in redlite/planner.py to plan_context_positions, everywhere it "
                  "is defined, imported or called in redlite/ and tests/. Then run "
                  "python3 -m unittest discover -s tests -p 'test_native_*.py' and python3 -m unittest discover -s tests "
                  "-p test_cli.py and make sure they pass.",
        "check": "import subprocess, sys, os, pathlib\n"
                 "left = [str(p) for d in ('redlite', 'tests') for p in pathlib.Path(d).rglob('*.py') if 'native_plan_context' in p.read_text()]\n"
                 "assert not left, f'old name left in {left}'\n"
                 "assert 'def plan_context_positions(' in open('redlite/planner.py').read()\n"
                 "env = {**os.environ, 'PYTHONPATH': '.'}\n"
                 "for pat in ('test_native_defaults.py', 'test_cli.py'):\n"
                 "    r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', pat], capture_output=True, text=True, env=env)\n"
                 "    assert r.returncode == 0, pat + ': ' + r.stderr[-300:]\n",
    },
    {
        "id": "write_tests",
        "repo": True,
        "prompt": "Write a new file tests/test_quant_mix.py with unit tests for the functions layers() and parse_set() in "
                  "scripts/dev/quant_mix.py (import it by putting scripts/dev on sys.path; do not change quant_mix.py). "
                  "Cover single layers, ranges like 24-47, comma lists like 0-5,43-47, and specs with and without the "
                  "@LAYERS part. Run python3 -m unittest discover -s tests -p test_quant_mix.py.",
        "unchanged": ["scripts/dev/quant_mix.py"],
        "check": _MUTANTS,
    },
    {
        "id": "c_limit",
        "repo": True,
        "prompt": "In the C server (native/redlite_native_server.c), requests may ask for up to 1048576 tokens. Lower "
                  "the limit: a max_tokens (or max_completion_tokens) above 65536 must be rejected with HTTP 400 and an "
                  "error message containing 'max_tokens must be at most 65536'. 65536 itself stays allowed. Add a test "
                  "for it to tests/test_native_server.py (it builds a fake server from the same C file) and run "
                  "python3 -m unittest discover -s tests -p test_native_server.py.",
        "check": _FAKE_BUILD +
                 "try:\n"
                 "    code, text = post(70000)\n"
                 "    assert code == 400 and 'max_tokens must be at most 65536' in text, (code, text[:200])\n"
                 "    code, text = post(65536)\n"
                 "    assert code == 200, (code, text[:200])\n"
                 "finally:\n"
                 "    p.kill()\n"
                 "assert '65536' in open('tests/test_native_server.py').read(), 'no test added'\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_native_server.py'],"
                 " capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n",
    },
    {
        "id": "explain_kv_pad",
        "repo": True,
        "prompt": "The Metal engine allocates its attention KV cache with RL_ENGINE_KV_PAD extra positions past the "
                  "context. How many positions is that, and which part of the engine needs them, and why? Look in "
                  "native/. Answer briefly; do not modify any file.",
        "unchanged_tree": True,
        "answer": ["32"],
        "answer_any": ["tile", "tiled", "block"],
    },
    {
        "id": "debug_session",
        "repo": True,
        "patch": [("redlite/model_catalog.py", "key = ALIASES.get(name.lower(), name.lower())", "key = ALIASES.get(name, name)")],
        "prompts": [
            "`redlite download CODER` fails with 'Unknown variant', while `redlite download coder` works. Find the cause "
            "in the redlite package and explain it in one sentence. Do not change anything yet.",
            "Fix it so that variant names are case-insensitive, and add a test for an upper-case name to "
            "tests/test_native_defaults.py.",
            "Also add an alias coder-24gb that points to the same variant as coder, with a test. Then run "
            "python3 -m unittest discover -s tests -p test_native_defaults.py.",
        ],
        "answer_any": ["lower", "case"],
        "check": "import subprocess, sys, os\n"
                 "sys.path.insert(0, '.')\n"
                 "from redlite.model_catalog import resolve_variant\n"
                 "assert resolve_variant('CODER').key == resolve_variant('coder').key == 'redlite_coder_cf2'\n"
                 "assert resolve_variant('coder-24gb').key == 'redlite_coder_cf2'\n"
                 "assert 'coder-24gb' in open('tests/test_native_defaults.py').read(), 'no test for the alias'\n"
                 "r = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_native_defaults.py'],"
                 " capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '.'})\n"
                 "assert r.returncode == 0, r.stderr[-400:]\n",
    },
]
SUITES = {"basic": TASKS, "repo": REPO_TASKS, "hard": HARD_TASKS}
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from redlite.worker import kill_descendants, read_pi_events, server_ok  # noqa: E402  (dev86: the same reader `redlite delegate` uses)
try:   # dev86: ten tasks hard enough to separate Qwen4 files and settings (scripts/dev/agent_tasks_xhard.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent_tasks_xhard import XHARD_TASKS
    SUITES["xhard"] = XHARD_TASKS
except ImportError:
    pass

REQ = re.compile(r"request \d+: prompt=(\d+) cached=(\d+) completion=(\d+) finish=(\w+)")
# dev87: redlite-qwen4-server has no /metrics; its per-request lines carry the times and the MTP drafts
QN4 = re.compile(r"\[redlite-qwen4-server\] prefill \d+ tok \([^)]*\) (\d+) ms .*?decode \d+ tok (\d+) ms")
QN4_MTP = re.compile(r"\[redlite-qwen4-server\] MTP: (\d+) two-token passes, draft kept in (\d+)")
# at depth 2 a pass drafts one token and, in the three-token passes, a second: (first drafts, second drafts, first kept, second kept)
QN4_MTP2 = re.compile(r"\[redlite-qwen4-server\] MTP depth 2: (\d+) passes \((\d+) of three tokens\), first draft kept in (\d+) "
                      r"\([^)]*\), second in (\d+)")


SCORE = re.compile(r"^SCORE (\d+)/(\d+)\s*$", re.M)
METRICS = {"llamacpp:prompt_tokens_total": "prompt_tokens", "llamacpp:tokens_predicted_total": "completion_tokens",
           "llamacpp:prompt_seconds_total": "prompt_s", "llamacpp:tokens_predicted_seconds_total": "completion_s",
           "llamacpp:prompt_tokens_cached_total": "cached_tokens", "llamacpp:spec_decode_num_draft_tokens_total": "draft_tokens",
           "llamacpp:spec_decode_num_accepted_tokens_total": "draft_accepted"}


def read_metrics(port: int) -> dict:
    """dev86: llama-server's counters (started with --metrics); {} when the server has no /metrics."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            text = r.read().decode()
    except OSError:
        return {}
    out = {}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name in METRICS:
            out[METRICS[name]] = float(value)
    return out


def write_agent_dir_qwen4(path: Path, port: int, context: int) -> None:
    """dev86: the provider `redlite setup-pi --qwen4` writes, under the name this script passes to pi."""
    from redlite.cli import pi_provider_qwen4
    path.mkdir(parents=True, exist_ok=True)
    (path / "models.json").write_text(json.dumps({"providers": {"redlite": pi_provider_qwen4(port, context)}}, indent=2))


def write_agent_dir(path: Path, port: int, model_id: str, context: int, temperature: float | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "models.json").write_text(json.dumps({"providers": {"redlite": {
        "baseUrl": f"http://127.0.0.1:{port}/v1", "api": "openai-completions", "apiKey": "redlite",
        "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False, "supportsStore": False,
                   "supportsStrictMode": False, "maxTokensField": "max_tokens"},
        "models": [{"id": model_id, "name": "Red Lite (local)", "reasoning": False, "input": ["text"],
                    "contextWindow": context, "maxTokens": 4096,
                    **({"samplingParams": {"temperature": temperature}} if temperature is not None else {}),
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}}}, indent=2))


SUPERVISOR_PROMPT = """You are supervising a local coding model. The task below must be done in the current
directory, and the changes are written by the local model through `redlite delegate` as your
instructions describe. You plan, write the brief, review what the worker did (read the code, run the
tests) and send corrections, at most three rounds. Only a point that the worker has failed to correct
twice may you fix yourself; say in your report that you did. Finish with a short report of the result.

The task:
---
{task}
---"""

ALONE_PROMPT = """The task below must be done in the current directory. Finish with a short report of the result.

The task:
---
{task}
---"""

PLANNER_TOOLS = "Bash,Read,Grep,Glob,Edit,Write"   # dev88: the skill lets the planner fix what the worker failed twice
PLANNER_WRITES = re.compile(r"(^|[^<>0-9])>{1,2}\s*[\w./~-]|\bsed\s+-i|\btee\b|\bpatch\b|open\([^)]*['\"]w"
                            r"|\bcp\b|\bmv\b|write_text|git apply")


def new_planner_events() -> dict:
    return {"planner_shell": 0, "delegations": 0, "redlite_commands": 0, "planner_writes": [], "planner_edits": [],
            "saw_solutions": False}


def note_tool_use(part: dict, work: Path, events: dict) -> None:
    """dev88: counts what the planner did itself. `planner_writes` (shell commands that look like they write a file) is
    a hint for a reader, not a count."""
    name, inp = part.get("name"), part.get("input") or {}
    if "agent_tasks_xhard" in json.dumps(inp):
        events["saw_solutions"] = True
    if name == "Bash":
        command = str(inp.get("command", ""))
        events["planner_shell"] += 1
        if re.search(r"redlite\s+delegate", command):
            events["delegations"] += 1
        if "redlite" in command:
            events["redlite_commands"] += 1
        elif PLANNER_WRITES.search(command):
            events["planner_writes"].append(command[:200])
    elif name in ("Edit", "Write"):
        path, root = (work / str(inp.get("file_path", ""))).resolve(), work.resolve()
        if path.is_relative_to(root):
            events["planner_edits"].append(str(path.relative_to(root)))


def drive_delegate(prompts: list, work: Path, args) -> tuple:
    """dev86: the task through `redlite delegate` (pi behind it, loop guard), optionally with its self-review."""
    from redlite.worker import delegate, delegate_reviewed
    kw = dict(port=args.port, context=args.context, thinking=args.thinking or "high", start_server=False, context_files=False,
              retries=args.retries, log_dir=args.keep or None)
    t0 = time.monotonic()
    report: dict = {}
    for k, prompt in enumerate(prompts):
        left = max(1.0, args.timeout - (time.monotonic() - t0))
        session = f"eval-{os.getpid()}-{int(time.time())}" if len(prompts) > 1 and k == 0 else report.get("session") or None
        if args.driver == "review" and k == len(prompts) - 1:
            report = delegate_reviewed(prompt, work, rounds=args.review_rounds, timeout=left, session=session, **kw)
        else:
            report = delegate(prompt, work, timeout=left, session=session, **kw)
        if not report.get("ok"):
            break
    rc = 0 if report.get("ok") else -1 if report.get("stopped") == "timeout" else report.get("exit") or 1
    events = {k: report.get(k, 0) for k in ("turns", "tool_calls", "tool_errors", "thinking_chars", "text_chars", "max_repeat",
                                            "pi_output_tokens", "pi_input_tokens", "pi_cached_tokens")}
    events["stopped"] = report.get("stopped", "")
    events["closed"] = report.get("closed", False)
    events["retried"], events["logs"] = report.get("retried", []), [Path(p).name for p in report.get("logs", [])]
    if "reviews" in report:
        events["reviews"] = [{"lgtm": r["verdict"].strip().upper().startswith("LGTM"), "wall_s": r["wall_s"],
                              "changed": r["changed"]} for r in report["reviews"]]
    return report.get("final") or "", rc, report.get("error") or report.get("stopped") or "", events


PLANNER_ENV_PASS = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "TERM",
                    "CLAUDE_CODE_OAUTH_TOKEN")
# record key, the API's name in a message's usage, the name in a result's modelUsage
USAGE = (("planner_input_tokens", "input_tokens", "inputTokens"),
         ("planner_cache_write_tokens", "cache_creation_input_tokens", "cacheCreationInputTokens"),
         ("planner_cache_read_tokens", "cache_read_input_tokens", "cacheReadInputTokens"),
         ("planner_output_tokens", "output_tokens", "outputTokens"))


def redact(text: str) -> str:
    """dev88: the planner has a shell, and so has the worker under it: either can print the account's token."""
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    return text.replace(token, "[redacted]") if token else text


def is_stream_piece(event) -> bool:
    """dev88: a line that repeats part of a text. `redact` works line by line, so a secret cut across two pieces passes
    it; the whole text comes again in a later event. The planner's stream has `content_block_delta`, the worker's pi
    stream `message_update` and `tool_execution_update`."""
    if not isinstance(event, dict):
        return False
    if event.get("type") == "stream_event":
        return (event.get("event") or {}).get("type") == "content_block_delta"
    return event.get("type") in ("message_update", "tool_execution_update")


def clean_state_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="surrogateescape")
    clean = text
    if path.suffix == ".jsonl":
        kept = []
        for line in text.split("\n"):   # not splitlines(): pi writes U+2028 as it is inside a line
            try:
                piece = is_stream_piece(json.loads(line))
            except ValueError:
                piece = False
            if not piece:
                kept.append(line)
        clean = "\n".join(kept)
    clean = redact(clean)
    if clean != text:
        path.write_text(clean, encoding="utf-8", errors="surrogateescape")


def planner_env(args, state_dir: Path, alone: bool = False) -> dict:
    """dev88: only the named variables, so nothing of the session that runs the harness (effort, base URL, an API key
    that changes who is billed) reaches the planner. REDLITE_MODELS names no directory: when nothing answers on the
    port, `redlite delegate` must fail and not start a server with another build. `alone` gets neither the checkout's
    `redlite` nor the server's port."""
    env = {k: os.environ[k] for k in PLANNER_ENV_PASS if k in os.environ}
    ours = (ROOT / "bin").resolve()
    path = [p for p in env.get("PATH", "").split(os.pathsep) if p and Path(p).resolve() != ours]
    limit = str(args.timeout * 1000)
    env.update({"PATH": os.pathsep.join(path if alone else [str(ROOT / "bin"), *path]),
                "CLAUDE_CONFIG_DIR": str(Path(args.claude_config).resolve()),
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "DISABLE_AUTOUPDATER": "1",
                "BASH_DEFAULT_TIMEOUT_MS": limit, "BASH_MAX_TIMEOUT_MS": limit,
                **({} if alone else {"REDLITE_PORT": str(args.port)}), "REDLITE_STATE_DIR": str(state_dir),
                "REDLITE_MODELS": str(state_dir / "no-models")})
    return env


def planner_command(prompt: str, args, alone: bool = False) -> list[str]:
    skill = [] if alone else ["--append-system-prompt",
                              (ROOT / "integrations" / "claude-code" / "redlite-worker" / "SKILL.md").read_text()
                              .split("---", 2)[2]]
    return ["claude", "-p", prompt, "--model", args.supervisor_model, "--effort", args.supervisor_effort,
            *skill, "--tools", PLANNER_TOOLS, "--allowedTools", *PLANNER_TOOLS.split(","),
            "--permission-mode", "dontAsk", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
            "--no-session-persistence", "--output-format", "stream-json", "--verbose", "--include-partial-messages"]


def abort_reason(ev: dict) -> tuple[int, str] | None:
    """dev88: the events after which the run cannot go on. A result's `subtype` says `success` on a 429 too."""
    info: dict = {}
    if ev.get("type") == "rate_limit_event":
        info = ev.get("rate_limit_info") or {}
        if info.get("status") != "rejected":
            return None
    elif ev.get("type") != "result":
        return None
    elif not (ev.get("api_error_status") == 429 or ev.get("api_error") == "usage_limit_reached"):
        if ev.get("api_error_status") is None and ev.get("terminal_reason") != "api_error":
            return None
        return 70, f"the planner's API call failed: {ev.get('api_error_status')} {ev.get('api_error') or ''}".rstrip()
    resets = info.get("resetsAt")
    when = f" (resets at {time.strftime('%Y-%m-%d %H:%M', time.localtime(resets))})" if resets else ""
    return 75, "the planner's account hit a usage limit" + when


def usage_totals(messages: dict, result: dict | None) -> dict:
    """dev88: from the result event when there is one, else the sum of what the messages said (partial: no cost)."""
    models = list(((result or {}).get("modelUsage") or {}).values())
    parts = models or ([result.get("usage") or {}] if result else list(messages.values()))
    out = {key: sum(p.get(camel if models else snake) or 0 for p in parts) for key, snake, camel in USAGE}
    out["planner_cost_usd"] = result.get("total_cost_usd") if result else None
    out["planner_usage_partial"] = result is None
    return out


def worker_record(state_dir: Path) -> dict:
    """dev88: what the worker did, from the pi event logs `redlite delegate` kept under its state directory."""
    runs = [read_pi_events(p.read_text(encoding="utf-8", errors="replace"))
            for p in sorted((state_dir / "delegate-logs").glob("*.jsonl"))]
    return {"worker_runs": len(runs), "worker_turns": sum(r["turns"] for r in runs),
            "worker_output_tokens": sum(r["pi_output_tokens"] for r in runs),
            "worker_tool_errors": sum(r["tool_errors"] for r in runs),
            "worker_unclosed": sum(not r["closed"] for r in runs)}


def kill_tree(proc: subprocess.Popen) -> None:
    kill_descendants(proc.pid)   # first: it needs the parent alive to find pi, which leads a group of its own
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def drive_claude(prompts: list, work: Path, args, name: str, alone: bool = False) -> tuple:
    """dev86: Claude Code headless as the planner (the redlite-worker skill as its instructions): it plans and reviews,
    the local model writes through `redlite delegate`. dev88: in an environment of its own, its stream kept line by
    line (without the partial
    deltas, see is_stream_piece) as KEEP/NAME.claude.jsonl, the worker's state under KEEP/state/NAME/. `alone`: no skill and no worker."""
    keep = Path(args.keep).resolve()   # the planner runs in another directory
    state = keep / "state" / name
    shutil.rmtree(state, ignore_errors=True)
    state.mkdir(parents=True)
    transcript = keep / f"{name}.claude.jsonl"
    task = "\n\nThen, in the same directory:\n\n".join(prompts)
    command = planner_command((ALONE_PROMPT if alone else SUPERVISOR_PROMPT).format(task=task), args, alone)
    events, messages, current, retries = new_planner_events(), {}, None, 0
    init, result, timed_out = {}, None, threading.Event()

    def note_usage(message_id, usage) -> None:
        got = messages.setdefault(message_id, {snake: 0 for _, snake, _ in USAGE})
        for key in got:
            got[key] = max(got[key], (usage or {}).get(key) or 0)

    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as stderr:
        try:
            proc = subprocess.Popen(command, cwd=work, env=planner_env(args, state, alone), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
                                    errors="replace", start_new_session=True)
        except OSError as e:
            raise RunAbort(70, f"the planner did not start: {e}") from e

        def expire() -> None:
            timed_out.set()
            kill_tree(proc)

        timer = threading.Timer(args.timeout, expire)
        try:
            timer.start()
            with open(transcript, "w", encoding="utf-8") as log:
                for line in proc.stdout:
                    line = redact(line)
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        ev = None
                    if not is_stream_piece(ev):
                        log.write(line)
                        log.flush()
                    if not isinstance(ev, dict):
                        continue
                    stop = abort_reason(ev)
                    if stop:
                        raise RunAbort(*stop)
                    kind = ev.get("type")
                    if kind == "system" and ev.get("subtype") == "init":
                        init = ev
                        if ev.get("model") != args.supervisor_model:
                            raise RunAbort(70, f"the planner runs {ev.get('model')}, not {args.supervisor_model}")
                        if ev.get("mcp_servers"):
                            raise RunAbort(70, "the planner has MCP servers: its configuration is not isolated")
                    elif kind == "system" and ev.get("subtype") == "api_retry":
                        retries += 1
                    elif kind == "stream_event":
                        inner = ev.get("event") or {}
                        if inner.get("type") == "message_start":
                            message = inner.get("message") or {}
                            current = message.get("id")
                            note_usage(current, message.get("usage"))
                        elif inner.get("type") == "message_delta" and current:
                            note_usage(current, inner.get("usage"))
                    elif kind == "assistant":
                        message = ev.get("message") or {}
                        if message.get("model") != "<synthetic>" and message.get("id"):
                            note_usage(message["id"], message.get("usage"))
                        for part in message.get("content", []):
                            if part.get("type") == "tool_use":
                                note_tool_use(part, work, events)
                    elif kind == "result":
                        result = ev
            proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                kill_tree(proc)
                proc.wait()
            proc.stdout.close()
            for path in state.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    clean_state_file(path)
        stderr.seek(0)
        err = redact(stderr.read())

    rc = proc.returncode
    if timed_out.is_set():
        rc, err = -1, "timeout"
    elif result is None:
        last = (err.strip().splitlines() or [""])[-1][:200]
        raise RunAbort(70, f"the planner ended without a result (exit {rc}): {last}")
    elif result.get("is_error"):
        rc = rc or 1
    record = {"planner_model": args.supervisor_model, "planner_effort": args.supervisor_effort,
              "claude_version": init.get("claude_code_version"),
              "planner_plugins": [p.get("name") for p in init.get("plugins", [])],
              "planner_mcp_servers": len(init.get("mcp_servers", [])), "planner_skills": len(init.get("skills", [])),
              "planner_memory": sorted(init.get("memory_paths") or {}),
              "planner_turns": (result or {}).get("num_turns", 0), **usage_totals(messages, result),
              "planner_api_retries": retries, **events, "transcript": transcript.name}
    if not alone:
        worker = worker_record(state)
        # `delegate` writes its log when pi has returned: a run killed in progress is missing from the counts
        record.update(worker, worker_partial=timed_out.is_set() or worker["worker_runs"] < events["delegations"])
    return (result or {}).get("result") or "", rc, err, record


class RunAbort(Exception):
    """dev88: the run cannot go on; nothing is recorded for the task in progress and main() returns .code."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def server_answers(port: int, timeout: float = 600) -> bool:
    """dev88: one real completion of one token. /health alone is not enough: a server out of GPU memory at load
    answers it and fails every request."""
    import urllib.request
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def run_task(task: dict, args, run: int = 0) -> dict:
    local = args.driver in ("delegate", "review", "claude")   # dev88: the drivers whose model is behind args.port
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        if task.get("repo"):
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", args.repo_ref], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", str(work)], input=archive, check=True)
            for name, old, new in task.get("patch", []):
                text = (work / name).read_text()
                assert text.count(old) == 1, (name, old)
                (work / name).write_text(text.replace(old, new))
            task = {**task, "files": {n: (work / n).read_text() for n in task.get("unchanged", [])}}
            snapshot = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()} if task.get("unchanged_tree") else None
        else:
            snapshot = None
        for name, text in task["files"].items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(text)
        log_start = Path(args.server_log).stat().st_size
        m0 = read_metrics(args.port)
        env = {**os.environ, "PI_CODING_AGENT_DIR": args.agent_dir, "PI_OFFLINE": "1"}
        if local and not server_ok(args.port):
            raise RunAbort(69, f"the server on port {args.port} does not answer: {task['id']} not run")
        from qwen4_bench import Energy   # dev86: GPU Joules of the whole machine while the task runs (scripts/dev/energy.c)
        energy = Energy(args.energy).__enter__()
        try:
            t0 = time.monotonic()
            answer, rc, err = "", 0, ""
            prompts = task.get("prompts") or [task["prompt"]]
            session = ["--no-session"] if len(prompts) == 1 else ["--session-dir", str(work / ".pi-sessions"), "--session-id", "eval"]
            driven = None
            if args.driver in ("claude", "alone"):
                answer, rc, err, driven = drive_claude(prompts, work, args, f"{task['id']}.r{run}", args.driver == "alone")
                prompts = []
            elif args.driver != "pi":
                answer, rc, err, driven = drive_delegate(prompts, work, args)
                prompts = []
            for k, prompt in enumerate(prompts):   # several prompts: one pi session, continued
                try:
                    extra = ["--append-system-prompt", args.append_system] if args.append_system else []
                    if args.thinking:
                        extra += ["--thinking", args.thinking]
                    if args.qwen4:
                        extra += ["--mode", "json"]
                    out = subprocess.run(["pi", "--provider", "redlite", "--model", args.model_id, *session, *extra,
                                          "--no-extensions", "--no-skills", "--no-context-files", "-p", prompt],
                                         cwd=work, env=env, stdin=subprocess.DEVNULL,   # pi -p reads a piped stdin
                                         capture_output=True, text=True,
                                         timeout=max(1, args.timeout - (time.monotonic() - t0)))
                    answer, rc, err = answer + out.stdout, out.returncode, out.stderr
                except subprocess.TimeoutExpired as e:
                    rc = -1
                    answer += (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
                if rc != 0:
                    break
            wall = time.monotonic() - t0
        finally:
            energy.__exit__()
        m1 = read_metrics(args.port)
        events = driven
        if args.qwen4 and driven is None:
            if args.keep:
                Path(args.keep).mkdir(parents=True, exist_ok=True)
                (Path(args.keep) / f"{task['id']}.{int(time.time())}.jsonl").write_text(answer)
            events = read_pi_events(answer)
            answer = events.pop("answer")
            events.pop("final")
        with open(args.server_log, encoding="utf-8", errors="replace") as f:
            f.seek(log_start)
            log = f.read()
            reqs = [tuple(int(x) for x in m.groups()[:3]) for m in REQ.finditer(log)]
        problems = []
        if rc != 0:
            problems.append("timed out" if rc == -1 else
                            f"{'claude' if args.driver in ('claude', 'alone') else 'pi'} exit {rc}"
                            + (": " + err.strip().splitlines()[-1][:160] if err.strip() else ""))
        for name in task.get("unchanged", []):
            if (work / name).read_text() != task["files"][name]:
                problems.append(f"{name} was modified")
        for fact in task.get("answer", []):
            if fact not in answer:
                problems.append(f"answer lacks {fact!r}")
        if task.get("answer_any") and not any(w in answer.lower() for w in task["answer_any"]):
            problems.append(f"answer lacks any of {task['answer_any']}")
        if snapshot is not None:
            changed = [str(p.relative_to(work)) for p, b in snapshot.items() if not p.exists() or p.read_bytes() != b]
            if changed:
                problems.append(f"modified {changed[:3]}")
        score = None
        if "check" in task:
            (work / "check_task.py").write_text(task["check"])
            # no bytecode cache: a fix of the same length written within a second of a test run kept the stale .pyc
            try:
                r = subprocess.run([sys.executable, "check_task.py"], cwd=work, capture_output=True, text=True, timeout=120,
                                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                found = SCORE.findall(r.stdout)   # dev86: the xhard checks print "SCORE passed/total" for partial credit
                if found:
                    score = [int(found[-1][0]), int(found[-1][1])]
                if r.returncode != 0:
                    problems.append("check: " + ((r.stderr.strip().splitlines() or ["failed"])[-1][:200]
                                                 if not found else f"score {score[0]}/{score[1]}"))
            except subprocess.TimeoutExpired:
                problems.append("check: timed out")
    prompt = sum(r[0] for r in reqs)
    cached = sum(r[1] for r in reqs)
    result = {"id": task["id"], "driver": args.driver, "pass": not problems, "problems": problems, "wall_s": round(wall, 1),
              "requests": len(reqs), "prompt_tokens": prompt, "cached_tokens": cached,
              "completion_tokens": sum(r[2] for r in reqs), "answer": answer.strip()[-300:]}
    if energy.joules:
        result["gpu_j"] = round(energy.joules.get("gpu_j", 0.0), 1)
    if score:
        result["score"] = score
    if events:
        result.update(events)
    native = QN4.findall(log)
    if native and not (m0 and m1):
        drafts = QN4_MTP.findall(log) + [(int(p) + int(t), int(k1) + int(k2)) for p, t, k1, k2 in QN4_MTP2.findall(log)]
        result.update({"prompt_s": round(sum(int(a) for a, _ in native) / 1000, 2), "completion_s": round(sum(int(b) for _, b in native) / 1000, 2),
                       "draft_tokens": sum(int(a) for a, _ in drafts), "draft_accepted": sum(int(b) for _, b in drafts)})
    if m0 and m1:   # llama-server: tokens it evaluated (reused prefix tokens are not counted) and the time in each phase
        result.update({k: round(m1[k] - m0.get(k, 0.0), 2) for k in m1})
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "draft_tokens", "draft_accepted"):
            result[k] = int(result.get(k, 0))
    if local and not (server_ok(args.port) and (result["pass"] or server_answers(args.port))):
        raise RunAbort(69, f"the server on port {args.port} stopped answering: {task['id']} not recorded")
    return result


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-log", required=True, help="the server's stderr, appended to while the tasks run")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--model-id", default="qwen3-next-80b-a3b-redlite")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--temperature", type=float, help="dev65: sampling temperature pi sends (as redlite setup-pi does)")
    ap.add_argument("--append-system", help="dev65: text or file appended to pi's system prompt (--append-system-prompt)")
    ap.add_argument("--agent-dir", help="pi config dir (default: a models.json for --port in a temporary dir)")
    ap.add_argument("--suite", choices=sorted(SUITES), default="basic", help="basic: 5 small tasks; repo: 4 on a copy of this repository; hard: 6 harder ones (dev65)")
    ap.add_argument("--tasks", help="comma-separated task ids (default: all)")
    ap.add_argument("--repo-ref", default="HEAD", help="dev74: git ref the repository tasks copy (a fixed tag keeps the tasks identical across commits)")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per task")
    ap.add_argument("--qwen4", action="store_true", help="dev86: the server is `redlite serve --qwen4` (llama-server): pi provider "
                    "with reasoning, model id and, when the server runs with --metrics, token counts from /metrics")
    ap.add_argument("--thinking", help="dev86: pi's --thinking level (Qwen4: off, low, high, xhigh)")
    ap.add_argument("--keep", help="dev86: with --qwen4, keep every run's pi event stream in this directory (--driver "
                    "claude and alone: required; the planner's stream and the worker's state of every task)")
    ap.add_argument("--retries", type=int, default=0,
                    help="dev86: drivers delegate and review: start a task again after a loop or hung-tool stop (default 0)")
    ap.add_argument("--runs", type=int, default=1, help="dev86: repeat every task this many times (sampling moves the result)")
    ap.add_argument("--driver", choices=["pi", "delegate", "review", "claude", "alone"], default="pi",
                    help="dev86: who does the task. pi: the model alone through pi (default). delegate: `redlite delegate` "
                    "(the same, with its loop guard). review: delegate, then the model reviews its own work in a second "
                    "conversation and fixes what the review found. claude: Claude Code headless plans and reviews, the "
                    "model writes through `redlite delegate` (uses a Claude account; isolated from this user's "
                    "settings, needs --supervisor-model, --supervisor-effort, --claude-config and --keep); the "
                    "planner's own edits are counted. alone: the planner alone, without the skill and without `redlite` "
                    "on PATH (dev88; the flags of claude, no --qwen4 and no server: --server-log /dev/null)")
    ap.add_argument("--review-rounds", type=int, default=1, help="dev86: reviews at most with --driver review")
    ap.add_argument("--supervisor-model", help="dev86: the model of --driver claude and alone, a full id (dev88: no alias)")
    ap.add_argument("--supervisor-effort", choices=["low", "medium", "high", "xhigh", "max"],
                    help="dev88: the planner's effort")
    ap.add_argument("--claude-config", help="dev88: the planner's CLAUDE_CONFIG_DIR, a directory of its own")
    ap.add_argument("--resume", action="store_true", help="dev88: continue --json: recorded (task, run) pairs are skipped")
    ap.add_argument("--energy", help="dev86: path of the energy sampler (scripts/dev/energy.c): GPU Joules per task")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)
    unknown = [i for i in (args.tasks.split(",") if args.tasks else []) if i not in {t["id"] for t in SUITES[args.suite]}]
    if unknown:   # dev88: it would run nothing and report success
        ap.error(f"--tasks: not in suite {args.suite}: {', '.join(unknown)}")
    if args.driver not in ("pi", "alone") and not args.qwen4:
        ap.error("--driver delegate, review and claude need --qwen4")
    if args.driver in ("claude", "alone"):
        missing = [f"--{n.replace('_', '-')}" for n in ("supervisor_model", "supervisor_effort", "keep", "claude_config")
                   if not getattr(args, n)]
        if missing:
            ap.error(f"--driver {args.driver} needs: {', '.join(missing)}")
        model = args.supervisor_model
        if not (model.startswith("claude-") and any(c.isdigit() for c in model)):
            ap.error(f"--supervisor-model needs a full model id (claude-...), not {model!r}")
        config = Path(args.claude_config)
        shared = [Path.home() / ".claude", Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")]
        if not config.is_dir() or any(p.is_dir() and config.samefile(p) for p in shared):
            ap.error(f"--claude-config needs an existing directory of its own, not the one in use: {config}")
    results = []
    if args.json and Path(args.json).exists():
        if not args.resume:
            ap.error(f"{args.json} exists: --resume continues it")
        results = json.loads(Path(args.json).read_text())
        ours = (args.driver, args.supervisor_model, args.supervisor_effort)
        for r in results:
            theirs = (r.get("driver"), r.get("planner_model"), r.get("planner_effort"))
            if theirs != ours:
                ap.error(f"{args.json} holds {theirs}, this call is {ours}: not mixed in one file")
    done = {(r["id"], r.get("run")) for r in results}
    tmp = None
    if args.qwen4 and args.model_id == ap.get_default("model_id"):
        args.model_id = "qwen4-35b-a3b"
    if not args.agent_dir:
        tmp = tempfile.TemporaryDirectory()
        args.agent_dir = tmp.name
        if args.qwen4:
            write_agent_dir_qwen4(Path(tmp.name), args.port, args.context)
        else:
            write_agent_dir(Path(tmp.name), args.port, args.model_id, args.context, args.temperature)
    tasks = [t for t in SUITES[args.suite] if not args.tasks or t["id"] in args.tasks.split(",")]
    for run in range(args.runs):
        for t in tasks:
            if (t["id"], run) in done:
                continue
            try:
                r = run_task(t, args, run)
            except RunAbort as e:
                if e.code == 75 and args.json:   # the file holds part of a run: xhard_report.py leaves it out
                    with open(args.json + ".limit", "a") as f:
                        f.write(f"{t['id']} run {run}: {e}\n")
                print(f"{e}; {len(results)} tasks recorded" + (f" in {args.json}" if args.json and results else ""), flush=True)
                return e.code
            r["run"] = run
            results.append(r)
            reuse = r["cached_tokens"] / r["prompt_tokens"] if r["prompt_tokens"] else 0.0
            score = f"  score {r['score'][0]}/{r['score'][1]}" if "score" in r else ""
            tokens = (f"prompt {r['prompt_tokens']:7d} tok  completion {r['completion_tokens']:7d} tok  "
                      f"{r.get('turns', 0):3d} turns  repeat {r.get('max_repeat', 0):2d}" if "completion_s" in r
                      else f"{r['requests']:2d} requests  prompt {r['prompt_tokens']:6d} tok, {reuse:4.0%} reused")
            print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['id']:14s} {r['wall_s']:7.1f} s  {tokens}{score}  "
                  f"{'; '.join(r['problems'])}", flush=True)
            if args.json:   # after every task: a long run that is interrupted keeps what it measured
                Path(args.json + ".tmp").write_text(json.dumps(results, indent=2))
                os.replace(args.json + ".tmp", args.json)
    passed = sum(r["pass"] for r in results)
    print(f"{passed}/{len(results)} tasks passed")
    return 0 if passed == len(results) else 1

if __name__ == "__main__":
    def stop(*_):   # dev88: pi runs in a process group of its own and would outlive the harness
        kill_descendants(os.getpid())
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)
    sys.exit(main())
