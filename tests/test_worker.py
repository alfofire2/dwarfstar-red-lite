"""dev86: `redlite delegate` (redlite/worker.py) without a model, a server or pi: the pieces that read and report."""
import errno
import fcntl
import http.server
import io
import json
import os
import shutil
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from redlite import worker
from redlite.cli import build_parser
from quick_http import QuickHTTPServer


def event(kind, **kw):
    return json.dumps({"type": kind, **kw})


def assistant(*parts, output=10):
    return event("message_end", message={"role": "assistant", "content": list(parts),
                                         "usage": {"input": 100, "output": output, "cacheRead": 50}})


REPORT_BASE = {"ok": True, "exit": 0, "changed": [], "wall_s": 1, "turns": 1, "tool_calls": 0, "tool_errors": 0,
               "pi_output_tokens": 1, "thinking_chars": 0, "session": "", "stopped": "", "logs": ["/s/run.jsonl"]}


def git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                   capture_output=True)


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

    def test_changed_files_includes_a_file_that_was_dirty_before(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            (top / "sub").mkdir()
            git(top, "init", "-q")
            names = ("a.py", "b.py", "sub/c.py", "sub/d.py")
            for n in names:
                (top / n).write_text("1\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "one")
            for n in names:
                (top / n).write_text("22\n")
            (top / "my file.py").write_text("u\n")
            before_git, before, head = worker.file_state(top / "sub")
            (top / "a.py").write_text("333\n")
            (top / "sub" / "c.py").write_text("1\n")       # reverted to HEAD
            (top / "sub" / "d.py").unlink()
            (top / "my file.py").write_text("uu\n")
            (top / "new.py").write_text("n\n")
            self.assertEqual(worker.changed_files(top / "sub", before_git, before, head),
                             [" D sub/d.py", " M a.py", " M sub/c.py", "?? my file.py", "?? new.py"])

    def test_changed_files_includes_what_the_worker_committed(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            git(top, "init", "-q")
            (top / "a.py").write_text("1\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "one")
            before_git, before, head = worker.file_state(top)
            (top / "a.py").write_text("22\n")
            (top / "n.py").write_text("n\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "two")
            self.assertEqual(worker.changed_files(top, before_git, before, head), ["A  n.py", "M  a.py"])
        with tempfile.TemporaryDirectory() as d:        # no commit yet
            top = Path(d)
            git(top, "init", "-q")
            before_git, before, head = worker.file_state(top)
            self.assertEqual(head, worker.EMPTY_TREE)
            (top / "n.py").write_text("n\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "one")
            self.assertEqual(worker.changed_files(top, before_git, before, head), ["A  n.py"])
        self.assertIn("HEAD moved during the run: aaaaaaa..bbbbbbb",
                      worker.format_report({**REPORT_BASE, "final": "f", "commits": "aaaaaaa..bbbbbbb"}))

    def test_a_git_status_that_fails_after_the_run_lists_no_false_changes(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            git(top, "init", "-q")
            (top / "a.py").write_text("1\n")
            (top / "b.py").write_text("1\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "one")
            (top / "a.py").write_text("22\n")
            before_git, before, head = worker.file_state(top)
            shutil.rmtree(top / ".git")
            self.assertEqual(worker.changed_files(top, before_git, before, head),
                             ["(file list unavailable: git status failed after the run)"])

    def test_delegate_reports_files_commits_and_commands_from_a_subdirectory(self):
        pi = ("#!/usr/bin/env python3\n"
              "import json, subprocess\n"
              "open('c.py', 'w').write('333\\n')\n"                     # dirty before the call, written again
              "open('n.py', 'w').write('n\\n')\n"
              "git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@t']\n"
              "subprocess.run(git + ['add', 'n.py'], check=True)\n"
              "subprocess.run(git + ['commit', '-qm', 'two'], check=True)\n"
              "def say(**e): print(json.dumps(e), flush=True)\n"
              "say(type='tool_execution_start', toolCallId='1', toolName='bash', args={'command': 'make'})\n"
              "say(type='tool_execution_end', toolCallId='1', toolName='bash', isError=False, result={'content': []})\n"
              "say(type='message_end', message={'role': 'assistant', 'content': [{'type': 'text', 'text': 'done'}]})\n")
        with tempfile.TemporaryDirectory() as d:
            bin_dir, top = Path(d) / "bin", Path(d) / "work"
            bin_dir.mkdir()
            (top / "sub").mkdir(parents=True)
            (bin_dir / "pi").write_text(pi)
            (bin_dir / "pi").chmod(0o755)
            git(top, "init", "-q")
            (top / "sub" / "c.py").write_text("1\n")
            git(top, "add", "-A")
            git(top, "commit", "-qm", "one")
            (top / "sub" / "c.py").write_text("22\n")
            with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}), \
                    mock.patch.object(worker, "server_ok", return_value=True):
                r = worker.delegate("task", top / "sub", port=8099, timeout=60, log_dir=Path(d) / "logs")
        self.assertEqual(r["changed"], [" M sub/c.py", "A  sub/n.py"])
        self.assertRegex(r["commits"], r"^[0-9a-f]{7}\.\.[0-9a-f]{7}$")
        self.assertEqual((r["closed"], r["commands"]), (True, [{"command": "make", "status": "ok"}]))

    def test_bash_arguments_that_are_not_an_object_do_not_lose_the_report(self):
        for args in ("ls", ["ls"], None):
            r = worker.read_pi_events(event("tool_execution_start", toolCallId="1", toolName="bash", args=args))
            self.assertEqual(r["commands"], [{"command": "", "status": "did not finish"}])

    def test_the_report_is_capped_and_points_at_the_log(self):
        text = worker.format_report({**REPORT_BASE, "final": "A" * 1400 + "B" * 3000 + "C" * 600})
        self.assertIn("A" * 1400 + "\n[... 3000 characters left out", text)
        self.assertIn("in /s/run.jsonl ...]\n" + "C" * 600, text)
        self.assertNotIn("BB", text)
        self.assertIn("A" * 2000, worker.format_report({**REPORT_BASE, "final": "A" * 2000}))

    def test_a_run_without_a_closing_message_is_marked(self):
        narrate = assistant({"type": "text", "text": "Now I run the tests."}, {"type": "toolCall", "name": "bash"})
        r = worker.read_pi_events(narrate)
        self.assertEqual((r["closed"], r["final"]), (False, "Now I run the tests."))
        text = worker.format_report({**REPORT_BASE, "final": r["final"], "closed": False})
        self.assertIn("(no closing report: the run ended without a final message", text)
        self.assertIn("Now I run the tests.", text)
        self.assertIn("the model wrote no text", worker.format_report({**REPORT_BASE, "final": "", "closed": False}))
        self.assertTrue(worker.read_pi_events(narrate + "\n" + assistant({"type": "text", "text": "Done."}))["closed"])
        self.assertFalse(worker.read_pi_events(assistant({"type": "thinking", "thinking": "hm"}))["closed"])

    def test_the_last_commands_are_listed_with_their_exit_status(self):
        def start(i, c):
            return event("tool_execution_start", toolCallId=i, toolName="bash", args={"command": c})

        def end(i, t, bad):
            return event("tool_execution_end", toolCallId=i, toolName="bash", isError=bad,
                         result={"content": [{"type": "text", "text": t}]})

        r = worker.read_pi_events("\n".join([
            start("1", "a"), end("1", "fine", False), start("2", "python3 t.py\necho"),
            end("2", "boom\n\nCommand exited with code 1", True), start("3", "x"), end("3", "aborted", True),
            start("4", "sleep 999")]))
        self.assertEqual(r["commands"], [{"command": "a", "status": "ok"},
                                         {"command": "python3 t.py echo", "status": "exit 1"},
                                         {"command": "x", "status": "failed"},
                                         {"command": "sleep 999", "status": "did not finish"}])
        many = [x for i in range(7) for x in (start(str(i), f"c{i}"), end(str(i), "", False))]
        self.assertEqual([c["command"] for c in worker.read_pi_events("\n".join(many))["commands"]],
                         ["c2", "c3", "c4", "c5", "c6"])
        self.assertIn("- exit 1: python3 t.py echo",
                      worker.format_report({**REPORT_BASE, "final": "f", "commands": r["commands"]}))
        self.assertIn("(the worker ran no command)",
                      worker.format_report({**REPORT_BASE, "final": "f", "commands": []}))

    def test_a_fix_round_brings_its_own_commands(self):
        first = {"ok": True, "exit": 0, "final": "did it", "changed": [], "wall_s": 1, "closed": False,
                 "commands": [{"command": "a", "status": "ok"}]}
        review = {"ok": True, "final": "1. a.py: wrong", "changed": [], "wall_s": 1}
        fix = {"ok": True, "exit": 0, "final": "fixed", "changed": [], "wall_s": 1, "closed": True,
               "commands": [{"command": "b", "status": "exit 1"}]}
        with mock.patch.object(worker, "delegate", side_effect=[first, review, fix]):
            r = worker.delegate_reviewed("task", Path("."), rounds=1)
        self.assertEqual((r["closed"], r["commands"]), (fix["closed"], fix["commands"]))

    def test_the_skill_asks_for_quiet_and_no_sleep_polling(self):
        skill = (Path(worker.__file__).resolve().parents[1]
                 / "integrations/claude-code/redlite-worker/SKILL.md").read_text()
        skill = " ".join(skill.split())                                   # the file wraps its lines
        self.assertIn("--session NAME --quiet --task-file -", skill)
        self.assertIn("Do not poll it with `sleep`", skill)
        self.assertIn("fix that point", skill)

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

    def test_an_answer_cut_at_the_output_limit_is_a_stop_and_is_started_again(self):
        fake = '''#!/usr/bin/env python3
import json, os, sys
with open("argv.txt", "a") as f:
    f.write(" ".join(sys.argv[1:]).replace("\\n", " ") + "\\n")
first = not os.path.exists("second")
open("second", "w").close()
text = "Now I write the file.<tool_call>\\n<function=write>" if first else "written in two steps"
if not first:
    open("result.txt", "w").write("done")
print(json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "length" if first else "stop",
                  "content": [{"type": "text", "text": text}], "usage": {"input": 7, "output": 32768 if first else 5}}}), flush=True)
'''
        with tempfile.TemporaryDirectory() as d:
            bin_dir, work = Path(d) / "bin", Path(d) / "work"
            bin_dir.mkdir(), work.mkdir()
            (bin_dir / "pi").write_text(fake)
            (bin_dir / "pi").chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}), \
                    mock.patch.object(worker, "server_ok", return_value=True):
                kw = dict(port=1, start_server=False, timeout=120, log_dir=Path(d) / "logs")
                r = worker.delegate("write result.txt", work, retries=1, **kw)
                (work / "second").unlink()
                alone = worker.delegate("write result.txt", work, **kw)
            argv = (work / "argv.txt").read_text().splitlines()
            self.assertEqual((r["ok"], r["exit"], r["retried"], r["final"]), (True, 0, ["answer cut"], "written in two steps"))
            self.assertIn("reached the output limit", argv[1])
            self.assertNotIn("cut", r)
            self.assertEqual((alone["ok"], alone["exit"], alone["stopped"]), (False, 123, "answer cut"))
            self.assertTrue(worker.format_report(alone).startswith("DELEGATE STOPPED: the model's answer was cut"))
            long_cut = worker.format_report({**alone, "final": "x" * 5000 + "the end"})
            self.assertIn("(the cut answer, 5007 characters; its end:)", long_cut)
            self.assertLess(len(long_cut), 1500)

    def test_no_server_and_no_start_is_a_clear_failure(self):
        with tempfile.TemporaryDirectory() as d:
            r = worker.delegate("task", Path(d), port=1, start_server=False)
        self.assertFalse(r["ok"])
        self.assertTrue("pi coding agent" in r["error"] or "no Qwen4 server" in r["error"])


FAKE_PI = """#!/usr/bin/env python3
import json
print(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}],
                                                       "usage": {"input": 1, "output": 1, "cacheRead": 0}}}), flush=True)
"""

FAKE_PI_REFUSED = """#!/usr/bin/env python3
import json
print(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                       "errorMessage": "401: invalid API key"}}), flush=True)
"""


class RefusedRequestTests(unittest.TestCase):
    """pi exits 0 when the server refuses the request (a key it was not given, a server error): not a DONE."""

    def test_a_refused_request_is_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            bin_dir, work = Path(d) / "bin", Path(d) / "work"
            bin_dir.mkdir(), work.mkdir()
            (bin_dir / "pi").write_text(FAKE_PI_REFUSED)
            (bin_dir / "pi").chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}), \
                    mock.patch.object(worker, "server_ok", return_value=True):
                r = worker.delegate("task", work, port=8099, timeout=60, log_dir=Path(d) / "logs")
        self.assertEqual((r["ok"], r["exit"]), (False, 1))
        text = worker.format_report(r)
        self.assertTrue(text.startswith("DELEGATE FAILED: the model request failed: 401"), text)
        self.assertIn("--api-key-file", text)

    def test_an_error_pi_recovered_from_is_not_a_failure(self):
        refused = json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error"}})
        fine = json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}})
        self.assertEqual(worker.read_pi_events(refused)["model_error"], "the request failed")
        self.assertEqual(worker.read_pi_events(refused + "\n" + fine)["model_error"], "")



class StartedServerTests(unittest.TestCase):
    """The server `redlite delegate` starts by itself: its command line, checked without starting anything."""

    def test_server_command(self):
        base = [sys.executable, "-m", "redlite.cli", "serve", "--qwen4"]
        self.assertEqual(worker.server_command(8080, 131072), base + ["--port", "8080", "--context", "131072"])
        self.assertEqual(worker.server_command(8090, None, "/m/ISTA.gguf", 600),
                         base + ["/m/ISTA.gguf", "--port", "8090", "--idle-unload", "600"])

    def delegate_with_fake_server(self, exits: bool = False, **kw):
        started = []
        real_popen = subprocess.Popen

        def popen(cmd, *a, **k):
            if "serve" not in cmd:
                return real_popen(cmd, *a, **k)    # the fake pi
            started.append(cmd)
            return mock.Mock(poll=lambda: 3 if exits else None, returncode=3)

        with tempfile.TemporaryDirectory() as d:
            bin_dir, work = Path(d) / "bin", Path(d) / "work"
            bin_dir.mkdir(), work.mkdir()
            (bin_dir / "pi").write_text(FAKE_PI)
            (bin_dir / "pi").chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}), \
                    mock.patch.object(worker, "STATE_DIR", Path(d) / "state"), \
                    mock.patch.object(worker, "server_ok", side_effect=lambda port, host="127.0.0.1": bool(started) and not exits), \
                    mock.patch.object(worker.subprocess, "Popen", side_effect=popen), \
                    mock.patch.object(worker.time, "sleep"), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                r = worker.delegate("task", work, port=8099, timeout=60, log_dir=Path(d) / "logs", **kw)
        return r, started, err.getvalue()

    def test_build_and_idle_unload_reach_the_started_server(self):
        r, started, err = self.delegate_with_fake_server()
        self.assertTrue(r["ok"])
        self.assertEqual(started[0][4:], ["--qwen4", "--port", "8099", "--context", "131072"])   # defaults unchanged
        self.assertIn("waiting up to 600 s", err)
        r, started, _ = self.delegate_with_fake_server(build="/m/ISTA.gguf", idle_unload=900, context=65536)
        self.assertEqual((r["ok"], r["final"]), (True, "done"))
        self.assertEqual(started[0][4:], ["--qwen4", "/m/ISTA.gguf", "--port", "8099", "--context", "65536",
                                          "--idle-unload", "900"])

    def test_a_server_that_exits_fails_at_once(self):
        r, started, err = self.delegate_with_fake_server(exits=True)
        self.assertFalse(r["ok"])
        self.assertIn("qwen4-server-8099.log", r["error"])
        self.assertIn("exited with code 3", err)

    def test_an_installed_service_is_waited_for(self):
        from redlite import service
        for host in ("127.0.0.1", "0.0.0.0", "::"):   # all of them answer on 127.0.0.1
            with self.subTest(host=host), \
                    mock.patch.object(service, "installed_address", return_value=(host, 8099)), \
                    mock.patch.object(service, "loaded", return_value=True), \
                    mock.patch.object(service, "start", return_value=0) as start, \
                    mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                    mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                    mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertTrue(worker.ensure_server(8099, 1024))
                start.assert_called_once_with()   # a cleanly stopped service is loaded and does not run
                self.assertIn("the login service is loaded for port 8099", err.getvalue())
                self.assertEqual(worker.server_log(8099), service.log_path())
        with mock.patch.object(service, "installed_address", return_value=("127.0.0.1", 8080)), \
                mock.patch.object(service, "loaded") as loaded:
            r, started, _ = self.delegate_with_fake_server()   # another port: started as always, launchd not asked
        self.assertTrue(r["ok"] and len(started) == 1)
        loaded.assert_not_called()

    def test_the_installed_service_is_never_doubled(self):
        from redlite import service
        patches = (mock.patch.object(service, "installed_address", return_value=("127.0.0.1", 8099)),
                   mock.patch.object(service, "loaded", return_value=True), mock.patch.object(service, "start", return_value=0))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(worker, "server_ok", return_value=False), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertFalse(worker.ensure_server(8099, 1024, wait=0))
            with mock.patch.object(worker.shutil, "which", return_value="/x/pi"), \
                    mock.patch.object(worker.time, "monotonic", side_effect=[0, 10 ** 9]):
                error = worker.delegate("x", Path("."), port=8099, context=1024)["error"]
        self.assertIn("the login service did not answer", error)
        self.assertIn("redlite service status", error)
        self.assertNotIn("redlite serve --qwen4", error)
        for host, loaded in (("127.0.0.1", False), ("192.168.1.2", True)):   # neither is waited for
            with self.subTest(host=host, loaded=loaded), \
                    mock.patch.object(service, "installed_address", return_value=(host, 8099)), \
                    mock.patch.object(service, "loaded", return_value=loaded):
                r, started, _ = self.delegate_with_fake_server()
                self.assertTrue(r["ok"] and len(started) == 1)

    def delegate_kw(self, argv, command):
        from redlite import cli, service
        seen = {}
        with mock.patch.object(service, "installed_command", return_value=command), \
                mock.patch.object(service, "loaded", return_value=True), \
                mock.patch.object(worker, "delegate", side_effect=lambda task, cwd, **kw: seen.update(kw) or
                                  {"ok": True, "error": "x"}), \
                mock.patch.object(worker, "format_report", return_value=""), \
                mock.patch("sys.stdout", new_callable=io.StringIO), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            cli.main(["delegate", "--quiet", "--port", "8099", *argv, "x"])
        return seen, err.getvalue()

    def test_a_running_service_overrides_the_options_of_a_server_delegate_would_start(self):
        command = ["/x/llama-server", "-m", "/m.gguf", "--port", "8099", "-c", "65536"]
        with tempfile.TemporaryDirectory() as d:
            kw, err = self.delegate_kw(["--build", d, "--context", "131072", "--native", "--state-dir", d], command)
        self.assertEqual(kw["context"], 65536)
        self.assertEqual(err.count("\n"), 1, err)
        for word in ("login service", "--build", "--context", "--native", "--state-dir", "65536"):
            self.assertIn(word, err)
        kw, err = self.delegate_kw([], [*command, "--ctx-size", "32768"])   # the engine takes the last one
        self.assertEqual((kw["context"], err), (32768, ""))
        kw, err = self.delegate_kw([], command[:-2])   # no context on its command line: delegate's own
        self.assertEqual((kw["context"], err), (131072, ""))
        kw, err = self.delegate_kw(["--context", "4096", "--port", "8100"], command)   # not the service's port
        self.assertEqual((kw["context"], err), (4096, ""))

    def test_a_service_that_cannot_be_started_is_not_waited_for(self):
        from redlite import service
        with mock.patch.object(service, "serves", return_value=True), \
                mock.patch.object(service, "start", return_value=5), \
                mock.patch.object(worker, "server_ok", return_value=False), \
                mock.patch.object(worker.time, "sleep", side_effect=AssertionError("waited")), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertFalse(worker.ensure_server(8099, 1024))
        self.assertIn("kickstart failed (exit 5)", err.getvalue())

    def test_a_second_delegate_waits_for_the_first_ones_server(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO), \
                open(Path(d) / "qwen4-server-8099.lock", "w") as first:
            fcntl.flock(first, fcntl.LOCK_EX)
            self.assertTrue(worker.ensure_server(8099, 1024))

    def test_a_server_somebody_else_loads_is_waited_for(self):
        from redlite import service
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", side_effect=[False, False, True]), \
                mock.patch.object(service, "port_busy", return_value="in use"), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch.object(worker.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertTrue(worker.ensure_server(8099, 1024))
        self.assertIn("port 8099", err.getvalue())

    def test_the_wait_for_somebody_elses_server_ends(self):
        from redlite import service
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", return_value=False), \
                mock.patch.object(service, "port_busy", return_value="in use"), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a second server")), \
                mock.patch.object(worker.time, "monotonic", side_effect=[0, 3, 6]), \
                mock.patch.object(worker.time, "sleep", side_effect=[None, AssertionError("still waiting")]) as sleep, \
                mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertFalse(worker.ensure_server(8099, 1024, wait=5))
            sleep.assert_called_once_with(2)   # it waited, then gave up

    def test_a_port_nobody_can_take_is_not_waited_for(self):
        from redlite import service
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker.shutil, "which", return_value="/x/pi"), \
                mock.patch.object(worker, "server_ok", return_value=False), \
                mock.patch.object(worker, "foreign_server", return_value=None), \
                mock.patch.object(service.socket.socket, "bind", side_effect=OSError(errno.EACCES, "Permission denied")), \
                mock.patch.object(service.socket, "create_connection", side_effect=ConnectionRefusedError), \
                mock.patch.object(worker.subprocess, "Popen", side_effect=AssertionError("a server")), \
                mock.patch.object(worker.time, "sleep", side_effect=AssertionError("waited")):
            r = worker.delegate("x", Path(d), port=81, context=1024)
        self.assertEqual(r, {"ok": False, "error": "cannot listen on 127.0.0.1:81: Permission denied"})

    def test_a_server_that_never_answers_is_stopped(self):
        for waits, signals in (([0], [signal.SIGTERM]), ([subprocess.TimeoutExpired("x", 30), 0], [signal.SIGTERM, signal.SIGKILL])):
            proc = mock.Mock(pid=4242, returncode=None, poll=lambda: None, wait=mock.Mock(side_effect=waits))
            with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                    mock.patch.object(worker, "server_ok", return_value=False), \
                    mock.patch.object(worker.subprocess, "Popen", return_value=proc), \
                    mock.patch.object(worker.os, "killpg") as kill, mock.patch("sys.stderr", new_callable=io.StringIO):
                self.assertFalse(worker.ensure_server(8099, 1024, wait=0))
            self.assertEqual(kill.mock_calls, [mock.call(4242, s) for s in signals])

    def test_an_interrupted_wait_stops_the_server_it_started(self):
        proc = mock.Mock(pid=4242, returncode=None, poll=lambda: None, wait=mock.Mock(return_value=0))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(worker, "STATE_DIR", Path(d)), \
                mock.patch.object(worker, "server_ok", return_value=False), \
                mock.patch.object(worker.subprocess, "Popen", return_value=proc), \
                mock.patch.object(worker.time, "sleep", side_effect=KeyboardInterrupt), \
                mock.patch.object(worker.os, "killpg") as kill, mock.patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(KeyboardInterrupt):
                worker.ensure_server(8099, 1024)
            kill.assert_called_once_with(4242, signal.SIGTERM)
            with open(Path(d) / "qwen4-server-8099.lock") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # freed for the next one

    def test_cli_options_and_environment(self):
        args = build_parser().parse_args(["delegate", "x"])
        self.assertEqual((args.build, args.idle_unload), (None, None))
        env = {"REDLITE_DELEGATE_BUILD": "ista-iq3s", "REDLITE_DELEGATE_IDLE_UNLOAD": "600"}
        with mock.patch.dict(os.environ, env):
            args = build_parser().parse_args(["delegate", "x"])
            self.assertEqual((args.build, args.idle_unload), ("ista-iq3s", 600))
            args = build_parser().parse_args(["delegate", "--build", "swift-q4", "--idle-unload", "30", "x"])
            self.assertEqual((args.build, args.idle_unload), ("swift-q4", 30))
        for bad in ({"REDLITE_DELEGATE_IDLE_UNLOAD": "0"}, {}):
            with mock.patch.dict(os.environ, bad), mock.patch("sys.stderr", new_callable=io.StringIO) as err, \
                    self.assertRaises(SystemExit):
                build_parser().parse_args(["delegate", "x"] + ([] if bad else ["--idle-unload", "-5"]))
            self.assertIn("--idle-unload", err.getvalue())

    def test_the_build_is_resolved_as_redlite_serve_resolves_it(self):
        from redlite import cli
        with tempfile.TemporaryDirectory() as d:
            part1 = Path(d) / "qwen4" / "ISTA-IQ3_S" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
            part1.parent.mkdir(parents=True)
            part1.write_bytes(b"x")
            seen = {}
            with mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                    mock.patch.object(worker, "delegate", side_effect=lambda task, cwd, **kw: seen.update(kw) or
                                      {"ok": True, "error": "x"}), \
                    mock.patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(cli.main(["delegate", "--build", "ISTA-IQ3_S", "--idle-unload", "60", "x"]), 0)
                self.assertEqual((seen["build"], seen["idle_unload"]), (str(part1), 60))
                with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
                    cli.main(["delegate", "--build", "no-such-build", "x"])
                self.assertIn("No Qwen4 model 'no-such-build'", err.getvalue())
                cli.main(["delegate", "--no-start", "--build", "no-such-build", "x"])   # nothing is started: not checked
                self.assertIsNone(seen["build"])

    def test_native_and_key_file_reach_the_started_server(self):
        base = [sys.executable, "-m", "redlite.cli", "serve", "--qwen4"]
        self.assertEqual(worker.server_command(8080, 65536, "/m/a.gguf", native=True, state_dir="/s", api_key_file="/k"),
                         base + ["/m/a.gguf", "--port", "8080", "--context", "65536", "--native", "--state-dir", "/s",
                                 "--api-key-file", "/k"])
        with tempfile.TemporaryDirectory() as d:
            keyfile = Path(d) / "key"
            keyfile.write_text(FAKE_KEY + "\n")
            r, started, err = self.delegate_with_fake_server(native=True, context=65536, api_key_file=str(keyfile))
        self.assertTrue(r["ok"])
        self.assertEqual(started[0][4:], ["--qwen4", "--port", "8099", "--context", "65536", "--native",
                                          "--api-key-file", str(keyfile)])
        self.assertNotIn(FAKE_KEY, " ".join(started[0]) + err + json.dumps(r))


FAKE_KEY = "fake-key-for-tests-0123456789"


class DelegateNativeAndKeyTests(unittest.TestCase):
    def run_cli(self, argv, env=None, ram_gib=48):
        from redlite import cli
        seen = {}
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(cli, "detect", return_value=mock.Mock(ram_bytes=ram_gib * 1024 ** 3)), \
                mock.patch.object(worker, "delegate", side_effect=lambda task, cwd, **kw: seen.update(kw) or
                                  {"ok": True, "error": "x"}), \
                mock.patch("sys.stdout", new_callable=io.StringIO), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            try:
                cli.main(["delegate", *argv, "x"])
            except SystemExit:
                pass
        return seen, err.getvalue()

    def test_context_native_state_dir_and_errors(self):
        seen, _ = self.run_cli([])
        self.assertEqual((seen["context"], seen["native"], seen["api_key_file"]), (131072, False, None))
        seen, _ = self.run_cli(["--native"])   # dev87: the native server's default, 131072 from 40 GiB of RAM
        self.assertEqual((seen["context"], seen["native"]), (131072, True))
        seen, _ = self.run_cli(["--native"], ram_gib=24)
        self.assertEqual((seen["context"], seen["native"]), (65536, True))
        seen, _ = self.run_cli([], {"REDLITE_DELEGATE_NATIVE": "1"})
        self.assertEqual((seen["context"], seen["native"]), (131072, True))
        self.assertEqual(self.run_cli(["--native", "--context", "32768"])[0]["context"], 32768)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_cli(["--native", "--state-dir", d])[0]["state_dir"], str(Path(d).resolve()))
        self.assertEqual(self.run_cli(["--native", "--idle-unload", "60"])[0]["idle_unload"], 60)
        for argv, word in ((["--state-dir", "/tmp"], "--state-dir"),
                           (["--api-key-file", "/no/such/key"], "API key file not found")):
            seen, err = self.run_cli(argv)
            self.assertEqual(seen, {}, argv)
            self.assertIn(word, err)

    def test_the_probe_sends_no_key_and_delegate_writes_only_the_command(self):
        got = []

        class Health(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                got.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok","model":"qwen4-35b-a3b"}')

            def log_message(self, *a):
                pass

        # a fake pi that keeps the models.json it was given and is refused
        fake = '''#!/usr/bin/env python3
import json, os, shutil
shutil.copy(os.path.join(os.environ["PI_CODING_AGENT_DIR"], "models.json"), "models.json")
print(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                       "errorMessage": "401: invalid API key"}}), flush=True)
'''
        srv = QuickHTTPServer(("127.0.0.1", 0), Health)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                bin_dir, work, keyfile = Path(d) / "bin", Path(d) / "work", Path(d) / "my key"
                bin_dir.mkdir(), work.mkdir()
                (bin_dir / "pi").write_text(fake)
                (bin_dir / "pi").chmod(0o755)
                keyfile.write_text(FAKE_KEY + "\n")
                kw = dict(port=srv.server_port, timeout=60, log_dir=Path(d) / "logs", start_server=False)
                with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}):
                    r = worker.delegate("task", work, api_key_file=str(keyfile), **kw)
                    models = (work / "models.json").read_text()   # what pi was given
                    bare = worker.delegate("task", work, **kw)
                written = [p.read_text() for p in Path(d).rglob("*") if p.is_file() and p != keyfile]
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(set(got), {None})
        self.assertEqual(json.loads(models)["providers"]["redlite"]["apiKey"], f"!head -n 1 '{keyfile}'")
        self.assertNotIn(FAKE_KEY, "".join(written) + json.dumps(r) + worker.format_report(r))
        self.assertIn("refused the key", r["error"])
        self.assertIn("--api-key-file FILE", bare["error"])


class FakeEngine(http.server.BaseHTTPRequestHandler):
    """Answers GET /health and GET /v1/models with a (status, body) each."""
    health = models = (404, "")

    def do_GET(self):
        status, body = {"/health": self.health, "/v1/models": self.models}.get(self.path, (404, ""))
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


def serve_fake(test: unittest.TestCase, health: tuple[int, str], models: tuple[int, str] = (404, "")) -> int:
    """Starts a FakeEngine for the rest of the test; returns its port."""
    srv = QuickHTTPServer(("127.0.0.1", 0), type("Engine", (FakeEngine,), {"health": health, "models": models}))
    test.addCleanup(srv.server_close)
    test.addCleanup(srv.shutdown)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_port


class ForeignServerTests(unittest.TestCase):
    OK = (200, '{"status":"ok"}')

    def test_who_answers_on_the_port(self):
        mine = (200, '{"data":[{"id":"qwen4-35b-a3b"}]}')
        for health, models, want in (
                ((200, '{"status":"ok","model":"qwen4-35b-a3b"}'), (404, ""), None),
                ((200, '{"status":"ok","model":"other"}'), mine, "it serves other"),
                (self.OK, mine, None),
                ((503, '{"error":{"message":"Loading model"}}'), mine, None),
                (self.OK, (200, '{"data":[{"id":"other"}]}'), "it serves other"),
                (self.OK, (200, '{"data":[]}'), "it is not a Red Lite server"),
                (self.OK, (200, "<html>"), "it is not a Red Lite server"),
                ((200, "[1]"), (200, '{"data":[7]}'), "it is not a Red Lite server"),
                ((404, ""), (404, ""), "it is not a Red Lite server"),
                (self.OK, (401, ""), None),
                ((503, ""), (503, ""), None)):
            with self.subTest(health=health, models=models):
                self.assertEqual(worker.foreign_server(serve_fake(self, health, models), "qwen4-35b-a3b"), want)

    def test_nobody_or_a_server_still_loading_is_no_stranger(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.listen()   # it lets the probe wait and never answers
            self.assertIsNone(worker.foreign_server(port, "qwen4-35b-a3b"))
        self.assertIsNone(worker.foreign_server(port, "qwen4-35b-a3b"))   # nobody there

    def test_delegate_refuses_a_stranger(self):
        port = serve_fake(self, (200, '{"status":"ok","model":"other"}'))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "pi").write_text(FAKE_PI)
            (Path(d) / "pi").chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}):
                r = worker.delegate("task", Path(d), port=port, timeout=60, log_dir=Path(d) / "logs")
        self.assertFalse(r["ok"])
        self.assertIn(f"port {port} is taken by another server (it serves other): stop it or pass another --port", r["error"])

    def test_a_stranger_is_looked_for_before_and_after_the_wait(self):
        for answers, waited in ((["it serves other"], 0), ([None, "it serves other"], 1)):
            with self.subTest(answers=answers), tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(worker.shutil, "which", return_value="/x/pi"), \
                    mock.patch.object(worker, "server_ok", return_value=False), \
                    mock.patch.object(worker, "foreign_server", side_effect=answers), \
                    mock.patch.object(worker, "ensure_server", return_value=True) as ensure, \
                    mock.patch.object(worker, "run_pi", side_effect=AssertionError("pi was started")):
                r = worker.delegate("x", Path(d), port=8099)
            self.assertIn("port 8099 is taken by another server (it serves other)", r["error"])
            self.assertEqual(ensure.call_count, waited)


class StoppedDelegateTests(unittest.TestCase):
    FAKE_PI_THAT_HANGS = """#!/usr/bin/env python3
import os, subprocess, time
child = subprocess.Popen(["sleep", "1000"], start_new_session=True)   # as pi starts a bash command
with open("pids.new", "w") as f:
    f.write(f"{os.getpid()} {child.pid}")
os.rename("pids.new", "pids")
time.sleep(1000)
"""

    def wait_for(self, test, seconds: float, what: str):
        end = time.monotonic() + seconds
        while not (value := test()):
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.05)
        return value

    def gone(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    def test_ctrl_c_and_sigterm_stop_pi(self):
        port = serve_fake(self, (200, '{"status":"ok","model":"qwen4-35b-a3b"}'))
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as d:
                bin_dir, work = Path(d) / "bin", Path(d) / "work"
                bin_dir.mkdir(), work.mkdir()
                (bin_dir / "pi").write_text(self.FAKE_PI_THAT_HANGS)
                (bin_dir / "pi").chmod(0o755)
                pids: list[int] = []
                # a test run started with `&` hands down an ignored SIGINT, and Python then never raises KeyboardInterrupt
                proc = subprocess.Popen(
                    [sys.executable, "-m", "redlite.cli", "delegate", "--no-start", "--context", "4096", "--port",
                     str(port), "--cwd", str(work), "x"],
                    preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                         "PYTHONPATH": str(Path(worker.__file__).resolve().parents[1]),
                         "REDLITE_STATE_DIR": str(Path(d) / "state")})
                try:
                    pids = [int(p) for p in self.wait_for(
                        lambda: (work / "pids").is_file() and (work / "pids").read_text().split(), 60, "pi did not start")]
                    proc.send_signal(sig)
                    self.assertEqual(proc.wait(60), code)
                    for pid in pids:
                        self.wait_for(lambda: self.gone(pid), 30, f"process {pid} was left behind")
                finally:   # a run that fails must not leave them either
                    for pid in (proc.pid, *pids):
                        try:
                            if pid != proc.pid or proc.poll() is None:
                                os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait()


if __name__ == "__main__":
    unittest.main()
