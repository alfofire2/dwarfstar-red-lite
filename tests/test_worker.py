"""dev86: `redlite delegate` (redlite/worker.py) without a model, a server or pi: the pieces that read and report."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from redlite import worker
from redlite.cli import build_parser


def event(kind, **kw):
    return json.dumps({"type": kind, **kw})


def assistant(*parts, output=10):
    return event("message_end", message={"role": "assistant", "content": list(parts),
                                         "usage": {"input": 100, "output": output, "cacheRead": 50}})


class WorkerTests(unittest.TestCase):
    def test_repeats_counts_the_most_frequent_run(self):
        self.assertEqual(worker.repeats("too short"), 0)
        self.assertEqual(worker.repeats(" ".join(f"w{i}" for i in range(40))), 1)
        loop = "wait, hold on, let me reconsider this step once more because it may be wrong. "
        self.assertGreaterEqual(worker.repeats("start of the reasoning " + loop * 7), 6)

    def test_a_loop_is_one_passage_back_to_back_not_an_idiom_that_comes_back(self):
        loop = "wait, hold on, let me reconsider this step once more because it may be wrong. "
        self.assertTrue(worker.looping("start of the reasoning " + loop * 7))
        self.assertFalse(worker.looping("start of the reasoning " + loop * 4))
        self.assertTrue(worker.looping("so " + "no " * 80))
        counted = "".join(f"attempt {i}: the parser still fails on the third line of the fixture, so try it again. "
                          for i in range(8))
        self.assertTrue(worker.looping(counted))
        # the stop this replaces: a model that drafts code in its reasoning writes the same guard in every branch
        idiom = 'if len(p) != 3: return "ERR args" try: q = int(p[2]) except ValueError: return "ERR parse" '
        draft = "".join(f"branch {i} of the command table takes its own {i * 7} arguments and returns case {i} here. "
                        + idiom + f"then it calls handler number {i} and formats the answer as the old code did. "
                        for i in range(9))
        self.assertGreaterEqual(worker.repeats(draft), 6)
        self.assertFalse(worker.looping(draft))
        self.assertFalse(worker.looping("too short"))
        self.assertFalse(worker.looping(" ".join(f"w{i}" for i in range(400))))

    def test_events_are_summed_and_the_last_text_is_the_report(self):
        text = "\n".join([
            "not json",
            event("message_end", message={"role": "user", "content": [{"type": "text", "text": "task"}]}),
            assistant({"type": "thinking", "thinking": "plan " * 30}, {"type": "toolCall", "name": "bash"}),
            event("tool_execution_end", toolName="bash", isError=False),
            event("tool_execution_end", toolName="edit", isError=True),
            assistant({"type": "text", "text": "first note"}),
            assistant({"type": "text", "text": "Done: fixed it."}, output=7),
        ])
        r = worker.read_pi_events(text)
        self.assertEqual((r["turns"], r["tool_calls"], r["tool_errors"]), (3, 2, 1))
        self.assertEqual(r["final"], "Done: fixed it.")
        self.assertEqual(r["pi_output_tokens"], 27)
        self.assertEqual(r["thinking_chars"], 150)
        self.assertIn("first note", r["answer"])

    def test_changed_files_with_and_without_git(self):
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            (cwd / "a.py").write_text("1\n")
            (cwd / "gone.py").write_text("x\n")
            before_git, before = worker.git_changes(cwd), worker.snapshot(cwd)
            self.assertIsNone(before_git)
            (cwd / "a.py").write_text("22\n")
            (cwd / "sub").mkdir()
            (cwd / "sub" / "b.py").write_text("3\n")
            (cwd / "gone.py").unlink()
            self.assertEqual(worker.changed_files(cwd, before_git, before), [" D gone.py", " M a.py", "?? sub/b.py"])
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            subprocess.run(["git", "init", "-q", str(cwd)], check=True)
            (cwd / "old.py").write_text("already untracked\n")
            before_git, before = worker.git_changes(cwd), worker.snapshot(cwd)
            (cwd / "new.py").write_text("1\n")
            # what was dirty before the run is not the model's doing
            self.assertEqual(worker.changed_files(cwd, before_git, before), ["?? new.py"])

    def test_pi_command(self):
        cmd = worker.pi_command("qwen4-35b-a3b", "do it", "high", None, None, True)
        self.assertEqual(cmd[-2:], ["-p", "do it"])
        self.assertIn("--no-session", cmd)
        self.assertNotIn("--no-context-files", cmd)
        self.assertEqual(cmd[cmd.index("--thinking") + 1], "high")
        cmd = worker.pi_command("m", "t", None, ("/s", "fix1"), "extra", False)
        self.assertNotIn("--thinking", cmd)
        self.assertEqual(cmd[cmd.index("--session-id") + 1], "fix1")
        self.assertIn("--no-context-files", cmd)

    def test_report_text(self):
        base = {"ok": True, "exit": 0, "final": "All tests pass.", "changed": [" M a.py"], "wall_s": 6.7, "turns": 5,
                "tool_calls": 4, "tool_errors": 0, "pi_output_tokens": 517, "thinking_chars": 45, "session": "", "stopped": ""}
        text = worker.format_report(base)
        self.assertTrue(text.startswith("DELEGATE DONE"))
        self.assertIn(" M a.py", text)
        self.assertIn("All tests pass.", text)
        self.assertIn("looping", worker.format_report({**base, "ok": False, "exit": 125, "stopped": "loop"}))
        self.assertIn("time limit", worker.format_report({**base, "ok": False, "exit": 124, "stopped": "timeout"}))
        self.assertIn("--session s1", worker.format_report({**base, "session": "s1"}))
        self.assertTrue(worker.format_report({"ok": False, "error": "no server"}).startswith("DELEGATE FAILED: no server"))

    def test_cli_arguments(self):
        args = build_parser().parse_args(["delegate", "--cwd", "/tmp/x", "--session", "s", "fix", "the", "bug"])
        self.assertEqual((args.task, args.thinking, args.port, args.session), (["fix", "the", "bug"], "high", 8080, "s"))
        self.assertEqual(args.tool_timeout, 600)
        self.assertEqual(build_parser().parse_args(["delegate", "--tool-timeout", "0", "x"]).tool_timeout, 0)

    def run_fake_pi(self, ends_after_kill: bool):
        """A fake pi: starts a tool call whose command (`sleep 1000`, in a group of its own as pi does) never returns,
        and ends the call only when the command dies, or never."""
        body = f"""
import json, subprocess, sys, time
def say(**e): print(json.dumps(e), flush=True)
say(type="tool_execution_start", toolCallId="c1", toolName="bash", args={{"command": "sleep 1000"}})
child = subprocess.Popen(["sleep", "1000"], start_new_session=True)
child.wait()
if not {ends_after_kill}:
    time.sleep(1000)
say(type="tool_execution_end", toolCallId="c1", toolName="bash", isError=True)
say(type="message_end", message={{"role": "assistant", "content": [{{"type": "text", "text": "it hung, moved on"}}]}})
"""
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "pi.py"
            fake.write_text(body)
            lines = []
            t0 = time.monotonic()
            out = worker.run_pi([sys.executable, str(fake)], Path(d), d, timeout=60, progress=lines.append,
                                tool_timeout=0.5, grace=1.0)
            return out, time.monotonic() - t0, lines

    def test_a_hung_tool_call_is_killed_and_the_run_goes_on(self):
        (text, rc, reason, killed), elapsed, lines = self.run_fake_pi(ends_after_kill=True)
        self.assertEqual((rc, killed), (0, 1))
        self.assertEqual(worker.read_pi_events(text)["final"], "it hung, moved on")
        self.assertTrue(any("killed" in line for line in lines))
        self.assertLess(elapsed, 10)

    def test_a_tool_call_that_survives_the_kill_stops_the_run(self):
        (text, rc, reason, killed), elapsed, _ = self.run_fake_pi(ends_after_kill=False)
        self.assertEqual((rc, reason, killed), (126, "tool call hung", 1))
        self.assertLess(elapsed, 10)
        base = {"ok": False, "exit": 126, "stopped": reason, "final": "", "changed": [], "wall_s": 2, "turns": 0,
                "tool_calls": 0, "tool_errors": 0, "pi_output_tokens": 0, "thinking_chars": 0, "tool_timeouts": 1}
        text = worker.format_report(base)
        self.assertIn("tool call hung", text)
        self.assertIn("1 tool call(s) killed", text)

    def test_a_looping_run_is_started_again_and_its_events_are_kept(self):
        fake = '''#!/usr/bin/env python3
import json, os, sys, time
with open("argv.txt", "a") as f:
    f.write(" ".join(sys.argv[1:]).replace("\\n", " ") + "\\n")
def out(**e):
    print(json.dumps(e), flush=True)
if not os.path.exists("second"):
    open("second", "w").close()
    out(type="message_start")
    loop = "wait, hold on, let me reconsider this step once more because it may be wrong. "
    for _ in range(60):
        out(type="message_update", assistantMessageEvent={"type": "thinking_delta", "delta": loop})
    time.sleep(60)
else:
    open("result.txt", "w").write("done")
    out(type="message_end", message={"role": "assistant", "content": [{"type": "text", "text": "done on the second try"}],
                                     "usage": {"input": 7, "output": 5, "cacheRead": 0}})
'''
        with tempfile.TemporaryDirectory() as d:
            bin_dir, work, logs = Path(d) / "bin", Path(d) / "work", Path(d) / "logs"
            bin_dir.mkdir(), work.mkdir()
            (bin_dir / "pi").write_text(fake)
            (bin_dir / "pi").chmod(0o755)
            lines = []
            with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}), \
                    mock.patch.object(worker, "server_ok", return_value=True):
                kw = dict(port=1, start_server=False, timeout=120, log_dir=logs, progress=lines.append)
                r = worker.delegate("write result.txt", work, retries=1, **kw)
                (work / "second").unlink()
                alone = worker.delegate("write result.txt", work, **kw)    # retries defaults to 0: the stop is reported
            argv = (work / "argv.txt").read_text().splitlines()
            self.assertEqual((r["ok"], r["exit"], r["retried"], r["final"]), (True, 0, ["loop"], "done on the second try"))
            self.assertEqual((r["turns"], r["pi_output_tokens"], len(r["logs"])), (1, 5, 2))
            self.assertIn("thinking_delta", Path(r["logs"][0]).read_text())
            self.assertTrue(any(c.endswith("result.txt") for c in r["changed"]))
            self.assertNotIn("previous attempt", argv[0])
            self.assertIn("previous attempt at this task", argv[1])
            self.assertIn("write result.txt", argv[1])
            self.assertTrue(any("starting again (1 of 1)" in line for line in lines))
            self.assertIn("started again 1 time(s) after a stop (loop)", worker.format_report(r))
            self.assertEqual((alone["ok"], alone["exit"], alone["stopped"], alone["retried"]), (False, 125, "loop", []))
            self.assertEqual(len(list(logs.glob("*.jsonl"))), 3)

    def test_no_server_and_no_start_is_a_clear_failure(self):
        with tempfile.TemporaryDirectory() as d:
            r = worker.delegate("task", Path(d), port=1, start_server=False)
        self.assertFalse(r["ok"])
        self.assertTrue("pi coding agent" in r["error"] or "no Qwen4 server" in r["error"])


if __name__ == "__main__":
    unittest.main()
