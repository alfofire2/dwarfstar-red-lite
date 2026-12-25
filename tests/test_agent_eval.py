"""dev88: scripts/dev/agent_eval.py with fakes (no model, no pi, no claude)."""
import contextlib
import http.server
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from quick_http import QuickThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_eval", ROOT / "scripts" / "dev" / "agent_eval.py")
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)


class LostServerTests(unittest.TestCase):
    def setUp(self):
        ae.SUITES["t"] = [{"id": x, "prompt": f"do {x}", "files": {"a.txt": "x\n"}, "check": "print('SCORE 1/1')\n"}
                          for x in "abc"]
        self.addCleanup(ae.SUITES.pop, "t")

    def test_a_server_that_stopped_answering_records_nothing(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "out.json"
        argv = ["--driver", "delegate", "--qwen4", "--server-log", os.devnull, "--port", "1", "--suite", "t",
                "--json", str(out)]
        failed = ("", 1, "the model request failed: 500", {})
        with mock.patch.object(ae, "drive_delegate", return_value=failed) as drive:
            with mock.patch.object(ae, "server_ok", return_value=True):
                with mock.patch.object(ae, "server_answers", return_value=False):
                    self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 1, False))
                with mock.patch.object(ae, "server_answers", return_value=True):     # a real failure is recorded
                    self.assertEqual((ae.main(argv), len(json.loads(out.read_text()))), (1, 3))
            drive.reset_mock()
            out.unlink()
            with mock.patch.object(ae, "server_ok", return_value=False):
                self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 0, False))

    def args(self, driver="delegate"):
        return ["--driver", driver, "--qwen4", "--server-log", os.devnull, "--port", "1", "--suite", "t"]

    def test_a_server_lost_during_a_task_records_nothing_even_if_it_passed(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "out.json"
        for driver in ("delegate", "review"):
            with mock.patch.object(ae, "drive_delegate", return_value=("", 0, "", {})), \
                    mock.patch.object(ae, "server_ok", side_effect=[True, False]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual((ae.main(self.args(driver) + ["--json", str(out)]), out.exists()), (69, False), driver)

    def test_the_energy_reader_is_closed_when_a_task_aborts(self):
        import qwen4_bench   # scripts/dev is on sys.path once agent_eval is loaded
        with mock.patch.object(qwen4_bench, "Energy") as energy, \
                mock.patch.object(ae, "drive_delegate", side_effect=ae.RunAbort(75, "limit")), \
                mock.patch.object(ae, "server_ok", return_value=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ae.main(self.args()), 75)
        energy.return_value.__enter__.return_value.__exit__.assert_called_once()

    def test_a_task_id_that_is_not_in_the_suite_is_an_error(self):
        err = io.StringIO()
        with mock.patch.object(ae, "drive_delegate") as drive, contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as e:
            ae.main(self.args() + ["--tasks", "a,nosuch"])
        self.assertEqual((e.exception.code, drive.call_count), (2, 0))
        self.assertIn("not in suite t: nosuch", err.getvalue())

    def test_server_answers_is_a_real_request(self):
        status = [200]

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status[0] if self.path == "/v1/chat/completions" else 404)
                self.end_headers()

            def log_message(self, *a):
                pass

        server = QuickThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        self.assertTrue(ae.server_answers(port))
        status[0] = 500
        self.assertFalse(ae.server_answers(port))


class PlannerTests(unittest.TestCase):
    def test_the_supervisor_prompt_follows_the_skill(self):
        self.assertIn("fix yourself", ae.SUPERVISOR_PROMPT)
        self.assertNotIn("never create or edit", ae.SUPERVISOR_PROMPT)

    def test_the_planners_own_edits_are_counted(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        work = Path(d.name)
        events = ae.new_planner_events()
        for name, inp in (("Bash", {"command": "./bin/redlite delegate --quiet fix it"}),
                          ("Bash", {"command": "sed -i '' s/a/b/ a.py"}),
                          ("Edit", {"file_path": str(work / "a.py")}), ("Write", {"file_path": "b.py"}),
                          ("Write", {"file_path": str(work.parent / "brief.md")}),
                          ("Read", {"file_path": "/x/scripts/dev/agent_tasks_xhard_solutions.py"})):
            ae.note_tool_use({"type": "tool_use", "name": name, "input": inp}, work, events)
        self.assertEqual(events, {"planner_shell": 2, "delegations": 1, "redlite_commands": 1,
                                  "planner_writes": ["sed -i '' s/a/b/ a.py"], "planner_edits": ["a.py", "b.py"],
                                  "saw_solutions": True})


FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
calls = here / "calls.jsonl"
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with open(calls, "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}) + "\n")
for line in (here / f"stream{n}.jsonl").read_text().splitlines():
    op = json.loads(line)
    if "do_sleep" in op:
        time.sleep(op["do_sleep"])
    elif "do_write" in op:
        p = Path(os.path.expandvars(op["do_write"])); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(os.path.expandvars(op["text"]))
    elif "do_stderr" in op:
        print(os.path.expandvars(op["do_stderr"]), file=sys.stderr, flush=True)
    elif "do_echo" in op:
        print(os.path.expandvars(json.dumps(op["do_echo"])), flush=True)
    elif "do_spawn" in op:
        c = subprocess.Popen(["sleep", "60"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (here / "grandchild.pid").write_text(str(c.pid))
    else:
        print(line, flush=True)
'''

# the three limit lines (REJECTED, SYNTHETIC, LIMIT_RESULT) have the shape of dev86's recorded invalid run
INIT = json.dumps({"type": "system", "subtype": "init", "claude_code_version": "0.0.0-test", "model": "claude-test-1",
                   "mcp_servers": [], "skills": [], "plugins": [{"name": "p"}], "memory_paths": {}})
START = json.dumps({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "m1", "usage": {
    "input_tokens": 7, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 1}}}})
DELTA = json.dumps({"type": "stream_event", "event": {"type": "message_delta", "usage": {"output_tokens": 40}}})
OK_RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 3, "result": "done",
                        "total_cost_usd": 0.25, "usage": {"input_tokens": 1, "output_tokens": 1},
                        "modelUsage": {"claude-test-1": {"inputTokens": 9, "cacheCreationInputTokens": 200,
                                                         "cacheReadInputTokens": 3000, "outputTokens": 500}}})
REJECTED = json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1797690000}})
SYNTHETIC = json.dumps({"type": "assistant", "error": "rate_limit", "message": {
    "id": "m2", "model": "<synthetic>", "content": [{"type": "text", "text": "limit"}],
    "usage": {"input_tokens": 0, "output_tokens": 0}}})
LIMIT_RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
                           "api_error": "usage_limit_reached", "terminal_reason": "api_error", "num_turns": 1,
                           "result": "limit", "total_cost_usd": 0, "usage": {}, "modelUsage": {}})


class ClaudeDriverTests(unittest.TestCase):
    def setUp(self):
        LostServerTests.setUp(self)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name).resolve()
        self.bin, self.config, self.keep = self.tmp / "bin", self.tmp / "config", self.tmp / "keep"
        for p in (self.bin, self.config, self.keep, self.tmp / "home" / ".claude"):
            p.mkdir(parents=True)
        (self.bin / "claude").write_text(FAKE_CLAUDE)
        (self.bin / "claude").chmod(0o755)
        self.out = self.tmp / "out.json"
        # a cleared environment: nothing of the session that runs the tests (a real token) reaches a fake or a message
        env = mock.patch.dict(os.environ, {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.tmp / "home")},
                              clear=True)
        env.start()
        self.addCleanup(env.stop)
        for name in ("server_ok", "server_answers"):
            patch = mock.patch.object(ae, name, return_value=True)
            patch.start()
            self.addCleanup(patch.stop)

    def run_eval(self, *extra, drop=()):
        flags = {"--driver": "claude", "--server-log": os.devnull, "--port": "1", "--suite": "t",
                 "--supervisor-model": "claude-test-1", "--supervisor-effort": "high",
                 "--claude-config": str(self.config), "--keep": str(self.keep), "--json": str(self.out)}
        argv = [] if "--qwen4" in drop else ["--qwen4"]
        argv += [a for k, v in flags.items() if k not in drop for a in (k, v)] + list(extra)
        self.output = io.StringIO()
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            code = ae.main(argv)
        return code, json.loads(self.out.read_text()) if self.out.exists() else []

    def stream(self, n, *lines):
        (self.bin / f"stream{n}.jsonl").write_text("".join(
            (x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines))

    def calls(self):
        p = self.bin / "calls.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def assert_dead(self, pid):
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        self.fail(f"process {pid} is alive")

    def test_the_planner_gets_only_the_whitelisted_environment(self):
        os.environ.update({"CLAUDECODE": "1", "CLAUDE_EFFORT": "low", "ANTHROPIC_BASE_URL": "http://x",
                           "ANTHROPIC_API_KEY": "fake-key", "CLAUDE_CODE_OAUTH_TOKEN": "fake-token-123",
                           "REDLITE_UNRELATED": "1"})
        self.stream(0, INIT, {"do_echo": {"type": "user", "message": {"content": [
            {"type": "tool_result", "content": "$CLAUDE_CODE_OAUTH_TOKEN"}]}}},
            {"do_write": "$REDLITE_STATE_DIR/delegate-logs/r.jsonl", "text": "$CLAUDE_CODE_OAUTH_TOKEN"}, OK_RESULT)
        self.run_eval("--tasks", "a")
        env, argv = self.calls()[0]["env"], self.calls()[0]["argv"]
        for k in ("CLAUDECODE", "CLAUDE_EFFORT", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "REDLITE_UNRELATED"):
            self.assertNotIn(k, env)
        state = self.keep / "state" / "a.r0"
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], str(self.config))
        self.assertEqual(env["REDLITE_STATE_DIR"], str(state))
        self.assertEqual(env["CLAUDE_CODE_OAUTH_TOKEN"], "fake-token-123")
        for k in ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
                  "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"):
            self.assertEqual(env[k], "1")
        self.assertEqual((env["BASH_DEFAULT_TIMEOUT_MS"], env["BASH_MAX_TIMEOUT_MS"]), ("900000", "900000"))
        self.assertEqual(env["REDLITE_MODELS"], str(state / "no-models"))
        self.assertFalse(Path(env["REDLITE_MODELS"]).exists())
        self.assertEqual(env["PATH"].split(os.pathsep)[0], str(ae.ROOT / "bin"))
        for flag, value in (("--model", "claude-test-1"), ("--effort", "high"), ("--tools", ae.PLANNER_TOOLS),
                            ("--permission-mode", "dontAsk"), ("--setting-sources", "")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        for flag in ("--strict-mcp-config", "--include-partial-messages", "--append-system-prompt",
                     "--disable-slash-commands", "--no-session-persistence"):
            self.assertIn(flag, argv)
        self.assertEqual((env["REDLITE_PORT"], env["DISABLE_AUTOUPDATER"]), ("1", "1"))
        tools = ["Bash", "Read", "Grep", "Glob", "Edit", "Write"]     # Edit and Write: the skill lets the planner fix
        self.assertEqual(argv[argv.index("--tools") + 1].split(","), tools)
        start = argv.index("--allowedTools") + 1
        self.assertEqual(argv[start:start + len(tools)], tools)
        written = self.out.read_text() + "".join(p.read_text() for p in self.keep.rglob("*") if p.is_file())
        self.assertNotIn("fake-token-123", written + self.output.getvalue())
        self.assertIn("[redacted]", (self.keep / "a.r0.claude.jsonl").read_text())

    def test_a_token_split_across_stream_deltas_is_in_no_file(self):
        os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = "fake-token-123"
        halves = ("fake-tok", "en-123")
        deltas = [{"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                     "delta": {"type": kind, key: half}}}
                  for kind, key in (("text_delta", "text"), ("input_json_delta", "partial_json")) for half in halves]
        whole = {"do_echo": {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "text", "text": "$CLAUDE_CODE_OAUTH_TOKEN"}]}}}
        # the worker's pi stream has the same pieces (message_update), in the planner's state directory
        pi = "\n".join(json.dumps(x) for x in [
            *({"type": "message_update", "assistantMessageEvent": {"delta": half}} for half in halves),
            {"type": "tool_execution_update", "partialResult": halves[0]},
            {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}],
                                                "usage": {"output": 11}}}])
        for n, driver in enumerate(("claude", "alone")):
            self.stream(n, INIT, START, *deltas, DELTA, whole,
                        {"do_write": "$REDLITE_STATE_DIR/delegate-logs/r.jsonl", "text": pi}, {"do_sleep": 60})
            _, records = self.run_eval("--driver", driver, "--tasks", "a", "--timeout", "3")
            r = records[0]
            self.assertEqual((r["planner_input_tokens"], r["planner_output_tokens"]), (7, 40), driver)
            if driver == "claude":
                self.assertEqual(r["worker_output_tokens"], 11)
            files = [p for p in self.keep.rglob("*") if p.is_file()]
            written = self.out.read_text() + "".join(p.read_text() for p in files)
            for secret in ("fake-token-123", *halves):
                self.assertNotIn(secret, written, (driver, secret))
            self.assertIn("[redacted]", (self.keep / "a.r0.claude.jsonl").read_text())
            self.out.unlink()

    def test_planner_usage_and_worker_runs_are_recorded(self):
        said = {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}],
                                                   "usage": {"output": 11}}}
        self.stream(0, INIT, START, DELTA, {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "redlite delegate --quiet x"}},
            {"type": "tool_use", "name": "Edit", "input": {"file_path": "a.txt"}}]}},
            {"do_write": "$REDLITE_STATE_DIR/delegate-logs/r.jsonl", "text": json.dumps(said)}, OK_RESULT)
        stale = self.keep / "state" / "a.r0" / "delegate-logs" / "old.jsonl"    # of an earlier, aborted try
        stale.parent.mkdir(parents=True)
        stale.write_text(json.dumps(said))
        _, records = self.run_eval("--tasks", "a")
        r = records[0]
        self.assertEqual((r["driver"], r["pass"], r["delegations"], r["planner_edits"]), ("claude", True, 1, ["a.txt"]))
        self.assertEqual((r["planner_input_tokens"], r["planner_cache_write_tokens"], r["planner_cache_read_tokens"],
                          r["planner_output_tokens"], r["planner_cost_usd"], r["planner_usage_partial"],
                          r["planner_turns"]), (9, 200, 3000, 500, 0.25, False, 3))
        self.assertEqual((r["worker_runs"], r["worker_output_tokens"], r["worker_unclosed"], r["worker_partial"]),
                         (1, 11, 0, False))
        self.assertEqual((r["planner_model"], r["planner_effort"], r["claude_version"]),
                         ("claude-test-1", "high", "0.0.0-test"))
        self.assertEqual((r["planner_plugins"], r["planner_mcp_servers"], r["planner_skills"], r["planner_memory"],
                          r["planner_api_retries"], r["transcript"]), (["p"], 0, 0, [], 0, "a.r0.claude.jsonl"))
        self.assertTrue((self.keep / "a.r0.claude.jsonl").read_text().startswith('{"type": "system"'))

    def test_usage_without_a_result_event_is_summed_and_marked_partial(self):
        m = {"m1": {"input_tokens": 7, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000,
                    "output_tokens": 40},
             "m2": {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                    "output_tokens": 2}}
        self.assertEqual(ae.usage_totals(m, None), {
            "planner_input_tokens": 8, "planner_cache_write_tokens": 100, "planner_cache_read_tokens": 1000,
            "planner_output_tokens": 42, "planner_cost_usd": None, "planner_usage_partial": True})

    def test_a_usage_limit_aborts_with_75_and_records_nothing_for_the_task(self):
        self.stream(0, INIT, OK_RESULT)
        self.stream(1, INIT, REJECTED, SYNTHETIC, LIMIT_RESULT)
        code, records = self.run_eval()
        self.assertEqual(code, 75)
        self.assertEqual([r["id"] for r in records], ["a"])
        self.assertEqual(len(self.calls()), 2)                                   # c never started
        marker = Path(str(self.out) + ".limit").read_text()
        self.assertIn("b run 0", marker)
        self.assertRegex(marker, r"\(resets at \d{4}-\d\d-\d\d \d\d:\d\d\)")
        self.assertEqual(ae.abort_reason(json.loads(REJECTED))[0], 75)            # either signal is enough
        self.assertEqual(ae.abort_reason(json.loads(LIMIT_RESULT))[0], 75)

    def test_a_delegation_without_a_log_marks_the_worker_counts_partial(self):
        self.stream(0, INIT, {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "redlite delegate x"}}]}}, OK_RESULT)
        _, records = self.run_eval("--tasks", "a")
        self.assertEqual((records[0]["worker_runs"], records[0]["worker_partial"]), (0, True))

    def test_the_token_is_redacted_from_the_planners_stderr(self):
        os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = "fake-token-123"
        self.stream(0, INIT, {"do_stderr": "bad token $CLAUDE_CODE_OAUTH_TOKEN"})
        self.assertEqual(self.run_eval("--tasks", "a"), (70, []))
        self.assertIn("bad token [redacted]", self.output.getvalue())
        self.assertNotIn("fake-token-123", self.output.getvalue())

    def test_each_usage_limit_signal_is_enough(self):
        for extra in ({"api_error_status": 429}, {"api_error": "usage_limit_reached"}):
            self.assertEqual(ae.abort_reason({"type": "result", **extra})[0], 75, extra)
        self.assertEqual(ae.abort_reason({"type": "result", "terminal_reason": "api_error"})[0], 70)

    def test_a_rejection_stops_a_hanging_planner_at_once(self):
        self.stream(0, INIT, {"do_spawn": 1}, REJECTED, {"do_sleep": 60})
        t0 = time.monotonic()
        self.assertEqual(self.run_eval("--tasks", "a"), (75, []))
        self.assertLess(time.monotonic() - t0, 20)
        self.assert_dead(int((self.bin / "grandchild.pid").read_text()))

    def test_a_warning_is_not_a_usage_limit(self):
        for status in ("allowed", "allowed_warning"):
            self.assertIsNone(ae.abort_reason({"type": "rate_limit_event", "rate_limit_info": {"status": status}}))

    def test_another_api_error_records_nothing(self):
        unauthorized = {**json.loads(LIMIT_RESULT), "api_error_status": 401, "api_error": "authentication_failed"}
        for n, lines in enumerate(((INIT, unauthorized),
                                   ({**json.loads(INIT), "model": "claude-other-2"}, OK_RESULT),
                                   ({**json.loads(INIT), "mcp_servers": [{"name": "m"}]}, OK_RESULT),
                                   (INIT,))):
            self.stream(n, *lines)
            self.assertEqual(self.run_eval("--tasks", "a"), (70, []), n)
            self.assertFalse(Path(str(self.out) + ".limit").exists())
        self.assertEqual(len(self.calls()), 4)

    def test_resume_skips_done_tasks_and_an_existing_json_is_refused(self):
        self.stream(0, INIT, OK_RESULT)
        self.stream(1, INIT, REJECTED, SYNTHETIC, LIMIT_RESULT)
        self.run_eval()
        before = self.out.read_text()
        with self.assertRaises(SystemExit) as e:                                  # no --resume
            self.run_eval()
        self.assertEqual((e.exception.code, self.out.read_text()), (2, before))
        self.assertIn("--resume continues it", self.output.getvalue())
        self.stream(2, INIT, OK_RESULT)
        self.stream(3, INIT, OK_RESULT)
        code, records = self.run_eval("--resume")
        self.assertEqual((code, [r["id"] for r in records], len(self.calls())), (0, ["a", "b", "c"], 4))
        self.assertTrue(Path(str(self.out) + ".limit").exists())                  # the marker stays
        with self.assertRaises(SystemExit):
            self.run_eval("--resume", "--supervisor-effort", "low")

    def test_a_timeout_kills_the_group_and_keeps_usage(self):
        self.stream(0, INIT, START, DELTA, {"do_spawn": 1}, {"do_sleep": 60})
        _, records = self.run_eval("--tasks", "a", "--timeout", "3")
        r = records[0]
        self.assertEqual(r["problems"], ["timed out"])
        self.assertEqual((r["planner_input_tokens"], r["planner_output_tokens"], r["planner_usage_partial"]),
                         (7, 40, True))
        self.assertTrue(r["worker_partial"])
        self.assert_dead(int((self.bin / "grandchild.pid").read_text()))

    def test_the_planner_flags_are_required(self):
        def refused(message, *extra, drop=()):
            with self.assertRaises(SystemExit) as e:
                self.run_eval(*extra, drop=drop)
            self.assertEqual(e.exception.code, 2)
            self.assertIn(message, self.output.getvalue())

        flags = ("--supervisor-model", "--supervisor-effort", "--keep", "--claude-config")
        refused("--driver claude needs: " + ", ".join(flags), drop=flags)
        for flag in flags[:3]:
            refused(f"--driver claude needs: {flag}\n", drop=(flag,))
        refused("--driver alone needs: --keep\n", "--driver", "alone", drop=("--keep",))
        refused("--supervisor-model needs a full model id (claude-...), not 'sonnet'", "--supervisor-model", "sonnet")
        refused("--claude-config", "--claude-config", str(self.tmp / "home" / ".claude"))
        refused("--claude-config", "--claude-config", str(self.tmp / "nowhere"))
        os.environ["CLAUDE_CONFIG_DIR"] = str(self.config)                        # the harness's own
        refused("--claude-config")
        self.assertEqual(self.calls(), [])

    def test_alone_has_no_skill_no_repo_bin_and_needs_no_server(self):
        os.environ["PATH"] = f"{ae.ROOT / 'bin'}{os.pathsep}{os.environ['PATH']}"
        self.stream(0, INIT, OK_RESULT)
        with mock.patch.object(ae, "server_ok", return_value=False):
            code, records = self.run_eval("--driver", "alone", "--tasks", "a", drop=("--qwen4",))
        argv, env = self.calls()[0]["argv"], self.calls()[0]["env"]
        self.assertEqual(code, 0)
        self.assertNotIn("--append-system-prompt", argv)
        self.assertEqual(argv[argv.index("-p") + 1], ae.ALONE_PROMPT.format(task="do a"))
        self.assertNotIn("redlite", ae.ALONE_PROMPT)
        self.assertNotIn(str(ae.ROOT / "bin"), env["PATH"].split(os.pathsep))
        self.assertNotIn("REDLITE_PORT", env)
        self.assertIn("REDLITE_MODELS", env)
        for flag, value in (("--model", "claude-test-1"), ("--effort", "high"), ("--tools", ae.PLANNER_TOOLS)):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertEqual((records[0]["driver"], records[0]["redlite_commands"]), ("alone", 0))
        self.assertEqual([k for k in records[0] if k.startswith("worker_")], [])

    def test_sigterm_kills_the_planner_tree(self):
        self.stream(0, INIT, {"do_spawn": 1}, {"do_sleep": 60})
        p = subprocess.Popen(
            [sys.executable, ae.__file__, "--driver", "alone", "--suite", "xhard", "--tasks", "stale_report",
             "--server-log", os.devnull, "--port", "1", "--supervisor-model", "claude-test-1",
             "--supervisor-effort", "high", "--claude-config", str(self.config), "--keep", str(self.keep),
             "--json", str(self.out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        pid_file = self.bin / "grandchild.pid"
        deadline = time.monotonic() + 30
        while not (pid_file.exists() and pid_file.read_text()):
            self.assertIsNone(p.poll(), "the harness ended before the planner spawned its child")
            self.assertLess(time.monotonic(), deadline, "no grandchild")
            time.sleep(0.05)
        p.terminate()
        self.assertEqual(p.wait(timeout=20), 143)
        self.assert_dead(int(pid_file.read_text()))


if __name__ == "__main__":
    unittest.main()
