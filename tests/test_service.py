"""dev88: redlite service with a fake launchctl and a temporary HOME: nothing here reaches the real launchd."""
import contextlib
import http.server
import io
import os
from pathlib import Path
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from redlite import cli, runner, service

GIB = 1024 ** 3
KEY = "fake-key-for-tests-0123456789"
REAL_HEALTH, REAL_RUN = service.health, subprocess.run
FAKE_LAUNCHCTL = """#!/bin/sh
echo "$@" >> "$FAKE_DIR/calls"
case "$1" in
  print) [ -f "$FAKE_DIR/loaded" ] || exit 113 ;;
  bootstrap) if [ -f "$FAKE_DIR/leaving" ]; then rm "$FAKE_DIR/leaving"; exit 5; fi; touch "$FAKE_DIR/loaded" ;;
  bootout) rm -f "$FAKE_DIR/loaded" ;;
esac
exit 0
"""


def run_by_name(cmd, *args, **kw):
    """In place of subprocess.run: a path instead of a name would reach the real launchd."""
    if cmd[0] not in ("launchctl", "tail"):
        raise AssertionError(f"not run by its bare name: {cmd}")
    return REAL_RUN(cmd, *args, **kw)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name).resolve()
        for name in ("bin", "home", "models", "state"):
            (d / name).mkdir()
        (d / "bin" / "launchctl").write_text(FAKE_LAUNCHCTL)
        (d / "bin" / "launchctl").chmod(0o755)
        (d / "models" / "m.gguf").write_bytes(b"x")
        (d / "key").write_text(KEY + "\n")
        env = {"PATH": f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}", "HOME": str(d / "home"), "FAKE_DIR": str(d)}
        for p in (mock.patch.dict(os.environ, env), mock.patch.object(cli, "NATIVE_MODELS_DIR", d / "models"),
                  mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)),
                  mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]),
                  mock.patch.object(service, "health", return_value='{"status":"ok"}'), mock.patch.object(service.time, "sleep"),
                  mock.patch.object(service.subprocess, "run", side_effect=run_by_name)):
            p.start()
            self.addCleanup(p.stop)
        self.assertEqual(shutil.which("launchctl"), str(d / "bin" / "launchctl"))   # never the real one
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.plist = d / "home" / "Library" / "LaunchAgents" / "com.redlite.server.plist"
        self.logfile = d / "home" / "Library" / "Logs" / "redlite" / "server.log"
        self.serve = ["--qwen4", str(d / "models" / "m.gguf"), "--native", "--port", str(self.port), "--api-key-file", str(d / "key")]
        self.target = f"gui/{os.getuid()}/com.redlite.server"
        self.enable = f"enable {self.target}"
        self.bootstrap = f"bootstrap gui/{os.getuid()} {self.plist}"

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(["service", *argv])
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def calls(self):
        f = self.d / "calls"
        lines = f.read_text().splitlines() if f.exists() else []
        f.unlink(missing_ok=True)
        return lines

    def dry_plist(self, *argv):
        rc, out, err = self.run_cli("install", "--dry-run", *argv)
        self.assertEqual(rc, 0, err)
        return plistlib.loads(out[out.index("<?xml"):out.index("</plist>") + 8].encode()), out + err

    def test_dry_run_prints_an_absolute_plist_and_runs_nothing(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.d)
        with mock.patch.dict(os.environ, {"RL_QWEN4_KV_F16": "1", "HF_TOKEN": "secret"}):
            p, text = self.dry_plist("--", "--qwen4", "models/m.gguf", "--native", "--api-key-file", "key", "--state-dir", "state")
        args, env = p.pop("ProgramArguments"), p.pop("EnvironmentVariables")
        self.assertTrue(args[0].startswith("/") and args[0].endswith("/redlite-qwen4-server"), args)
        self.assertEqual(args[1], str(self.d / "models" / "m.gguf"))
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))
        self.assertEqual(args[args.index("--state-dir") + 1], str(self.d / "state"))
        self.assertEqual(p, {"Label": "com.redlite.server", "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False},
                             "ThrottleInterval": 60, "ExitTimeOut": 30, "ProcessType": "Interactive", "Umask": 0o077,
                             "StandardOutPath": str(self.logfile), "StandardErrorPath": str(self.logfile)})
        self.assertEqual((env["PATH"], env["RL_QWEN4_KV_F16"]), (service.AGENT_PATH, "1"))
        self.assertTrue(all(k == "PATH" or k.startswith("RL_") for k in env), env)
        self.assertNotIn(KEY, text)
        self.assertIn(f"$ launchctl {self.enable}\n$ launchctl {self.bootstrap}\n", text)
        self.assertEqual((self.calls(), self.plist.exists(), self.logfile.parent.exists()), ([], False, False))

    def test_install_status_restart_uninstall(self):
        self.assertEqual(self.run_cli("status")[0], 3)
        self.calls()
        rc, out, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual((rc, self.calls()), (0, [f"print {self.target}", self.enable, self.bootstrap]), err)
        self.assertEqual(self.plist.stat().st_mode & 0o777, 0o644)
        self.assertEqual(service.installed_address(), ("127.0.0.1", self.port))
        self.assertNotIn(KEY, self.plist.read_text() + out + err)
        rc, out, _ = self.run_cli("status")
        self.assertEqual(rc, 0)
        self.assertIn('{"status":"ok"}', out)
        with mock.patch.object(service, "health", return_value=None):
            self.assertEqual(self.run_cli("status")[0], 1)
        self.calls()
        self.logfile.write_text("small")
        self.assertEqual((self.run_cli("restart")[0], self.calls()[-1]), (0, f"kickstart -k {self.target}"))
        self.assertFalse(self.logfile.with_name("server.log.1").exists())
        os.truncate(self.logfile, service.LOG_LIMIT + 1)
        self.assertEqual(self.run_cli("restart")[0], 0)
        self.assertEqual(self.logfile.with_name("server.log.1").stat().st_size, service.LOG_LIMIT + 1)
        self.assertEqual((self.run_cli("uninstall")[0], self.plist.exists()), (0, False))
        self.assertIn(f"bootout {self.target}", self.calls())
        self.assertEqual((self.run_cli("uninstall")[0], self.run_cli("restart")[0]), (0, 3))

    def test_install_again_replaces_the_running_service(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.calls()
        (self.d / "leaving").touch()   # the first bootstrap after the bootout fails
        self.assertEqual(self.run_cli("install", "--", *self.serve, "--context", "65536")[0], 0)
        self.assertEqual(self.calls(), [f"print {self.target}", f"bootout {self.target}", f"print {self.target}",
                                        self.enable, self.bootstrap, self.bootstrap])
        self.assertIn("65536", plistlib.loads(self.plist.read_bytes())["ProgramArguments"])

    def test_a_service_that_never_answers_is_reported(self):
        with mock.patch.object(service, "health", return_value=None):
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual(rc, 1)
        self.assertIn("redlite service logs", err)

    def test_a_busy_port_is_refused_before_anything_is_written(self):
        for host in ("127.0.0.1", "0.0.0.0"):   # a listener on every interface takes 127.0.0.1 too
            with self.subTest(host=host), socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                other.bind((host, self.port))
                other.listen()
                rc, _, err = self.run_cli("install", "--", *self.serve)
                self.assertEqual((rc, self.plist.exists()), (2, False))
                self.assertIn("in use", err)
                self.assertEqual(self.calls(), [f"print {self.target}"])
        self.assertIsNone(service.port_busy("127.0.0.1", self.port))

    @unittest.skipUnless(sys.platform == "darwin", "Linux lets a second SO_REUSEADDR socket bind while nobody listens")
    def test_a_port_held_by_a_loading_server_is_busy(self):
        for held in ("127.0.0.1", "0.0.0.0"):
            for wanted in ("127.0.0.1", "0.0.0.0"):
                with self.subTest(held=held, wanted=wanted), socket.socket() as other:
                    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    other.bind((held, self.port))   # no listen: redlite-qwen4-server while it loads (B1)
                    self.assertIn("cannot listen on", service.port_busy(wanted, self.port) or "")

    def test_a_key_file_or_loopback_without_one(self):
        bare = self.serve[:-2]
        rc, _, err = self.run_cli("install", "--dry-run", "--", *bare)
        self.assertEqual(rc, 2)
        self.assertIn("--api-key-file FILE", err)
        self.assertNotIn("--api-key-file", self.dry_plist("--no-api-key", "--", *bare)[0]["ProgramArguments"])
        llama = [a for a in bare if a != "--native"] + ["--host", "0.0.0.0"]
        for argv in (llama, [*bare, "--engine-args", "--host", "0.0.0.0"]):   # the engine takes the last --host
            rc, _, err = self.run_cli("install", "--dry-run", "--no-api-key", "--", *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("loopback", err)

    def test_llama_cpp_and_keep_awake(self):
        args = self.dry_plist("--keep-awake", "--", *[a for a in self.serve if a != "--native"])[0]["ProgramArguments"]
        self.assertEqual(args[:2], ["/usr/bin/caffeinate", "-s"])
        self.assertTrue(args[2].endswith("/llama-server"), args)
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))

    def test_what_the_service_does_not_run(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        for argv, word in (((), "--qwen4"), (("--", "--native"), "--qwen4"), (("--", *self.serve, "--dry-run"), "--dry-run"),
                           (("--", *self.serve, "--engine-args", "--state-dir", "state"), "full path"),
                           (("--", *[a for a in self.serve if a != "--native"], "--state-dir", "state"), "--state-dir"),
                           (("--", *self.serve, "--port", "0"), "port")):
            rc, _, err = self.run_cli("install", *argv)
            self.assertEqual((rc, self.plist.exists()), (2, False), argv)
            self.assertIn(word, err)

    def test_a_protected_folder_is_a_warning(self):
        model = self.d / "home" / "Downloads" / "m.gguf"
        model.parent.mkdir()
        model.write_bytes(b"x")
        self.serve[1] = str(model)
        self.assertIn("a folder macOS protects", self.dry_plist("--", *self.serve)[1])

    def test_health_reads_the_body(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b'{"status":"ok","loaded":false}')

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.assertEqual(REAL_HEALTH("127.0.0.1", srv.server_port), '{"status":"ok","loaded":false}')
        self.assertIsNone(REAL_HEALTH("127.0.0.1", self.port))


if __name__ == "__main__":
    unittest.main()
