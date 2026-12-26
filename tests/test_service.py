"""dev88: redlite service with a fake launchctl and a temporary HOME: nothing here reaches the real launchd."""
import contextlib
import errno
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
from quick_http import QuickHTTPServer

GIB = 1024 ** 3
KEY = "fake-key-for-tests-0123456789"
REAL_HEALTH, REAL_RUN, REAL_PROPS = service.health, subprocess.run, service.props_status
# Files in FAKE_DIR choose the failure: nogui, bootstrap_rc, bootout_fails (exit 5, the job stays), polls (the job leaves
# after that many prints), print (what `print` of the loaded job says)
FAKE_LAUNCHCTL = """#!/bin/sh
echo "$@" >> "$FAKE_DIR/calls"
cd "$FAKE_DIR"
case "$1" in
  print)
    case "$2" in */com.redlite.server) ;; *) [ -f nogui ] && exit 112; exit 0 ;; esac
    if [ -f polls ]; then n=$(cat polls); if [ "$n" -gt 0 ]; then echo $((n - 1)) > polls; else rm polls loaded; fi; fi
    [ -f loaded ] || exit 113
    [ -f print ] && cat print ;;
  bootstrap)
    [ -f bootstrap_rc ] && exit "$(cat bootstrap_rc)"
    if [ -f leaving ]; then rm leaving; exit 5; fi
    touch loaded ;;
  bootout)
    [ -f bootout_fails ] && exit 5
    if [ -f slow ]; then echo 3 > polls; else rm -f loaded; fi ;;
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
                  mock.patch.object(service, "props_status", return_value=401),
                  mock.patch.object(service.subprocess, "run", side_effect=run_by_name)):
            p.start()
            self.addCleanup(p.stop)
        self.assertEqual(shutil.which("launchctl"), str(d / "bin" / "launchctl"))   # never the real one
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.plist = d / "home" / "Library" / "LaunchAgents" / "com.redlite.server.plist"
        self.logfile = d / "home" / "Library" / "Logs" / "redlite" / "server.log"
        self.serve = ["--qwen4", str(d / "models" / "m.gguf"), "--port", str(self.port), "--api-key-file", str(d / "key")]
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
            p, text = self.dry_plist("--", "--qwen4", "models/m.gguf", "--api-key-file", "key")
        args, env = p.pop("ProgramArguments"), p.pop("EnvironmentVariables")
        self.assertTrue(args[0].startswith("/") and args[0].endswith("/llama-server"), args)
        self.assertEqual(args[args.index("-m") + 1], str(self.d / "models" / "m.gguf"))
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))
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
        self.assertEqual((rc, self.calls()), (0, [f"print {self.target}", self.enable, self.bootstrap, f"print {self.target}"]), err)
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
                                        self.enable, self.bootstrap, self.bootstrap, f"print {self.target}"])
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
    def test_a_bound_port_that_does_not_listen_is_busy(self):
        for held in ("127.0.0.1", "0.0.0.0"):
            for wanted in ("127.0.0.1", "0.0.0.0"):
                with self.subTest(held=held, wanted=wanted), socket.socket() as other:
                    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    other.bind((held, self.port))   # no listen: redlite-qwen4-server while it loads
                    self.assertIn("cannot listen on", service.port_busy(wanted, self.port) or "")

    def test_a_key_file_or_loopback_without_one(self):
        bare = self.serve[:-2]
        rc, _, err = self.run_cli("install", "--dry-run", "--", *bare)
        self.assertEqual(rc, 2)
        self.assertIn("--api-key-file FILE", err)
        self.assertNotIn("--api-key-file", self.dry_plist("--no-api-key", "--", *bare)[0]["ProgramArguments"])
        llama = bare + ["--host", "0.0.0.0"]
        for argv in (llama, [*bare, "--engine-args", "--host", "0.0.0.0"]):   # the engine takes the last --host
            rc, _, err = self.run_cli("install", "--dry-run", "--no-api-key", "--", *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("loopback", err)

    def test_llama_cpp_and_keep_awake(self):
        args = self.dry_plist("--keep-awake", "--", *self.serve)[0]["ProgramArguments"]
        self.assertEqual(args[:2], ["/usr/bin/caffeinate", "-s"])
        self.assertTrue(args[2].endswith("/llama-server"), args)
        self.assertEqual(args[args.index("--api-key-file") + 1], str(self.d / "key"))

    def test_what_the_service_does_not_run(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        for argv, word in (((), "--qwen4"), (("--", "--native"), "--qwen4"), (("--", *self.serve, "--dry-run"), "--dry-run"),
                           (("--", *self.serve, "--engine-args", "--state-dir", "state"), "full path"),
                           (("--", *self.serve, "--state-dir", "state"), "--state-dir"),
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

    def fake_server(self, props, port=0, health=b'{"status":"ok"}'):
        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization"), self.headers.get("x-api-key")))
                self.send_response(200 if self.path == "/health" else props)
                self.end_headers()
                if self.path == "/health":
                    self.wfile.write(health)

            def log_message(self, *a):
                pass
        srv = QuickHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def test_health_reads_the_body(self):
        srv = self.fake_server(404, health=b'{"status":"ok","loaded":false}')
        self.assertEqual(REAL_HEALTH("127.0.0.1", srv.server_port), '{"status":"ok","loaded":false}')
        self.assertIsNone(REAL_HEALTH("127.0.0.1", self.port))
        self.assertIsNone(REAL_HEALTH("127.0.0.1", self.fake_server(404, health=b"loading").server_port))

    def test_engine_arguments_hold_a_checked_key_file(self):
        (self.d / "empty").write_text("")
        for serve in (self.serve[:-2], self.serve):   # also after a good --api-key-file of serve itself
            for extra, word in ((["--api-key-file", str(self.d / "empty")], "empty first line"),
                                (["--api-key-file"], "needs a file"),
                                (["--api_key_file", str(self.d / "empty")], "empty first line")):
                rc, out, err = self.run_cli("install", "--dry-run", "--no-api-key", "--", *serve, "--engine-args", *extra)
                self.assertEqual((rc, out), (2, ""), extra)
                self.assertIn(word, err)

    def test_an_empty_key_file_stops_serve_and_install(self):
        (self.d / "key").write_text("")
        for serve in (self.serve, [*self.serve, "--native"]):
            rc, out, err = self.run_cli("install", "--dry-run", "--", *serve)
            self.assertEqual((rc, out), (2, ""))
            self.assertIn("empty first line", err)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["serve", *serve, "--dry-run"])

    def test_a_key_on_the_command_line_is_refused(self):
        bare = self.serve[:-2]
        for extra in (["--api-key", KEY], [f"--api-key={KEY}"], ["--api-k", KEY], ["--engine-args", "--api-key", KEY],
                      ["--engine-args", "--api_key", KEY]):
            for flags in (["--dry-run", "--no-api-key"], []):
                rc, out, err = self.run_cli("install", *flags, "--", *bare, *extra)
                self.assertEqual((rc, self.plist.exists(), self.calls()), (2, False, []), extra)
                self.assertIn("readable by every user", err)
                self.assertIn("--api-key-file", err)
                self.assertNotIn(KEY, out + err)

    def test_props_status_sends_no_key(self):
        srv = self.fake_server(401)
        self.assertEqual(REAL_PROPS("127.0.0.1", srv.server_port), 401)
        self.assertEqual(REAL_PROPS("0.0.0.0", srv.server_port), 401)
        self.assertEqual(self.seen, [("/props", None, None)] * 2)
        self.assertIsNone(REAL_PROPS("127.0.0.1", self.port))

    def test_a_server_that_answers_without_the_key_is_reported(self):
        for p in (mock.patch.object(service, "props_status", REAL_PROPS), mock.patch.object(service, "port_busy", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        for props, rc in ((200, 1), (404, 1), (503, 1), (401, 0)):
            with self.subTest(props=props):
                srv = self.fake_server(props, self.port)
                got, out, err = self.run_cli("install", "--", *self.serve)
                self.assertEqual(got, rc, err)
                self.assertEqual("without a key" in err, bool(rc))
                self.assertEqual("service answers on" in out, not rc)
                got, _, err = self.run_cli("status")
                self.assertEqual((got, "without a key" in err), (rc, bool(rc)))
                self.assertNotIn(KEY, out + err)
                srv.shutdown()
                srv.server_close()
        rc, _, err = self.run_cli("status")   # health (mocked) answers, /props does not: not called safe
        self.assertEqual(rc, 1)
        self.assertIn("could not be checked", err)

    def test_without_a_key_props_is_not_asked(self):
        with mock.patch.object(service, "props_status", side_effect=AssertionError("asked")):
            self.assertEqual(self.run_cli("install", "--no-api-key", "--", *self.serve[:-2])[0], 0)
            self.assertEqual(self.run_cli("status")[0], 0)

    def test_the_native_server_as_a_service(self):
        serve = [*self.serve, "--native", "--state-dir", str(self.d / "state"), "--idle-unload", "900"]
        args = self.dry_plist("--", *serve)[0]["ProgramArguments"]
        self.assertTrue(args[0].startswith("/") and args[0].endswith("/redlite-qwen4-server"), args)
        self.assertEqual(args[1], str(self.d / "models" / "m.gguf"))
        for flag, value in (("--port", str(self.port)), ("--state-dir", str(self.d / "state")), ("--idle-unload", "900"),
                            ("--api-key-file", str(self.d / "key"))):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual((self.calls(), self.plist.exists()), ([], False))
        rc, _, err = self.run_cli("install", "--", *serve)
        self.assertEqual(rc, 0, err)
        self.assertEqual(plistlib.loads(self.plist.read_bytes())["ProgramArguments"], args)
        self.assertEqual(service.installed_context(), 131072)   # what delegate tells pi

    def test_an_address_nobody_can_take_is_not_a_busy_port(self):
        for code in (errno.EACCES, errno.EADDRNOTAVAIL):
            why = os.strerror(code)
            with self.subTest(why=why), mock.patch.object(service.socket.socket, "bind", side_effect=OSError(code, why)):
                with self.assertRaisesRegex(service.PortError, f"^cannot listen on 127.0.0.1:{self.port}: {why}$"):
                    service.port_busy("127.0.0.1", self.port)
                rc, _, err = self.run_cli("install", "--", *self.serve)
                self.assertEqual((rc, self.plist.exists()), (2, False))
                self.assertIn(why, err)
        with mock.patch.object(service.socket.socket, "bind", side_effect=OSError(errno.EADDRINUSE, "in use")):
            self.assertIn("may still be loading", service.port_busy("127.0.0.1", self.port))

    def test_localhost_is_installed_as_127_0_0_1_and_ipv6_loopback_is_refused(self):
        p, text = self.dry_plist("--", *self.serve, "--host", "localhost")
        args = p["ProgramArguments"]
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertNotIn("localhost", args)
        self.assertIn("--host localhost is installed as 127.0.0.1", text)
        self.assertNotIn("would start its own", text)
        for extra in (["--host", "::1"], ["--engine-args", "--host", "::1"]):
            rc, _, err = self.run_cli("install", "--", *self.serve, *extra)
            self.assertEqual((rc, self.plist.exists(), self.calls()), (2, False, []), extra)
            self.assertIn("use 127.0.0.1", err)

    def test_other_secrets_on_the_command_line_are_refused(self):
        for extra in (["--apikey", KEY], ["--hf-token", KEY], [f"--hf_token={KEY}"], ["-hft", KEY], [f"--api_secret={KEY}"]):
            for serve in (["--engine-args", *extra], extra):
                rc, out, err = self.run_cli("install", "--dry-run", "--", *self.serve, *serve)
                self.assertEqual((rc, out, self.calls()), (2, "", []), serve)
                self.assertIn("readable by every user", err)
                self.assertNotIn(KEY, err)

    def test_the_copied_variables_are_named_without_their_values(self):
        with mock.patch.dict(os.environ, {"RL_QWEN4_KV_F16": "1", "RL_SOMETHING": KEY}):
            _, out, err = self.run_cli("install", "--dry-run", "--", *self.serve)
            self.assertIn("RL_QWEN4_KV_F16, RL_SOMETHING", err)
            self.assertNotIn(KEY, err)
            rc, out, err = self.run_cli("install", "--", *self.serve)
            self.assertEqual(rc, 0, err)
            self.assertIn("RL_QWEN4_KV_F16, RL_SOMETHING", err)
            self.assertNotIn(KEY, out + err)

    def test_health_of_another_server_is_not_our_own(self):
        (self.d / "print").write_text("x = {\n\tstate = spawn scheduled\n\trc = {\n\t\tstate = running\n\t}\n}\n")
        rc, out, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual(rc, 1, out)
        self.assertNotIn("service answers on", out)
        for word in ("something else answers", "is not running", "redlite service uninstall"):
            self.assertIn(word, err)
        for text in ("x = {\n\tstate = running\n\truns = 1\n}\n", "nothing to parse\n"):
            (self.d / "print").write_text(text)
            self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0, text)

    def test_an_interrupted_or_unanswered_install_says_the_job_stays(self):
        for health, rc in ((mock.Mock(return_value=None), 1), (mock.Mock(side_effect=KeyboardInterrupt), 130)):
            with mock.patch.object(service, "health", health):
                got, _, err = self.run_cli("install", "--", *self.serve)
            self.assertEqual(got, rc, err)
            for word in ("stays loaded", "keeps starting it", "redlite service logs", "redlite service uninstall"):
                self.assertIn(word, err)

    def test_a_server_that_launchd_started_again_ends_the_wait(self):
        (self.d / "print").write_text("x = {\n\tstate = spawn scheduled\n\truns = 3\n}\n")
        health = mock.Mock(return_value=None)
        with mock.patch.object(service, "health", health):
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual((rc, health.call_count), (1, 1))
        self.assertIn("the server exited 2 times", err)
        self.assertIn("stays loaded", err)

    def test_uninstall_keeps_the_plist_of_a_job_that_stays(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        (self.d / "bootout_fails").touch()
        rc, out, err = self.run_cli("uninstall")
        self.assertEqual((rc, self.plist.exists(), out), (1, True, ""), err)
        for word in ("still loaded", "exit 5", f"launchctl bootout {self.target}", "log out"):
            self.assertIn(word, err)
        written = self.plist.read_bytes()
        self.calls()
        rc, _, err = self.run_cli("install", "--", *self.serve, "--context", "65536")
        self.assertEqual((rc, self.plist.read_bytes()), (1, written), err)
        self.assertIn("did not stop", err)
        self.assertNotIn(self.bootstrap, self.calls())
        (self.d / "bootout_fails").unlink()
        (self.d / "slow").touch()   # the job stays loaded for a few polls
        self.assertEqual((self.run_cli("uninstall")[0], self.plist.exists()), (0, False))

    def test_a_reinstall_waits_for_the_old_process_to_give_up_the_port(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        with mock.patch.object(service, "port_busy", side_effect=["taken", "taken", None]):
            self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        with mock.patch.object(service, "port_busy", return_value="taken") as busy:
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual((rc, busy.call_count), (2, 10))
        for word in ("taken", "old service was stopped", "redlite service restart"):
            self.assertIn(word, err)

    def test_a_plist_deleted_by_hand(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.plist.unlink()
        with mock.patch.object(service, "health", side_effect=AssertionError("which port?")):
            rc, out, _ = self.run_cli("status")
        self.assertEqual(rc, 1)
        self.assertIn("plist is missing", out)
        with socket.socket() as other:
            other.bind(("127.0.0.1", self.port))
            other.listen()
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual(rc, 2)
        self.assertIn("redlite service uninstall", err)
        rc, out, _ = self.run_cli("uninstall")
        self.assertEqual(rc, 0)
        self.assertIn("stopped", out)
        self.assertNotIn("no service installed", out)
        self.assertIn("no service installed", self.run_cli("uninstall")[1])

    def test_port_busy_on_every_interface_sees_an_ipv4_listener(self):
        for held in ("127.0.0.1", "0.0.0.0"):
            with self.subTest(held=held), socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                other.bind((held, self.port))
                other.listen()
                self.assertIsNotNone(service.port_busy("::", self.port))

    def test_restart_enables_a_loaded_job_too(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.calls()
        self.assertEqual(self.run_cli("restart")[0], 0)
        self.assertEqual(self.calls(), [f"print {self.target}", self.enable, f"kickstart -k {self.target}"])
        out = self.run_cli("restart", "--dry-run")[1]
        self.assertLess(out.index(f"launchctl {self.enable}"), out.index("launchctl kickstart -k"))

    def test_no_gui_login_session(self):
        for name, content in (("bootstrap_rc", "125"), ("bootstrap_rc", "5"), ):
            (self.d / name).write_text(content)
            if content == "5":
                (self.d / "nogui").touch()
            for argv in (("install", "--", *self.serve), ("restart",)):
                rc, _, err = self.run_cli(*argv)
                self.assertEqual((rc, self.plist.exists()), (1, True), argv)
                for word in (f"exit {content}", "no GUI login session", "at the next login"):
                    self.assertIn(word, err)
                self.assertNotIn("redlite service restart", err)

    def test_logs(self):
        rc, _, err = self.run_cli("logs")
        self.assertEqual(rc, 1)
        self.assertIn("no log yet", err)
        self.logfile.parent.mkdir(parents=True)
        self.logfile.write_text("one\ntwo\n")
        run = mock.Mock(return_value=mock.Mock(returncode=7))
        with mock.patch.object(service.subprocess, "run", run):
            self.assertEqual(self.run_cli("logs", "-n", "1", "-f")[0], 7)
        run.assert_called_once_with(["tail", "-n", "1", "-F", str(self.logfile)])
        self.assertEqual(self.run_cli("logs")[0], 0)

    def test_launchctl_failures_and_a_job_that_is_not_loaded(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        (self.d / "loaded").unlink()
        rc, _, err = self.run_cli("status")
        self.assertEqual(rc, 0, err)
        self.calls()
        rc, out, _ = self.run_cli("restart", "--dry-run")
        self.assertEqual((rc, self.calls()), (0, []))
        for line in (f"kickstart -k {self.target}", self.enable, self.bootstrap):
            self.assertIn(f"$ launchctl {line}\n", out)
        self.assertEqual(self.run_cli("restart")[0], 0)
        self.assertEqual(self.calls(), [f"print {self.target}", self.enable, self.bootstrap])
        def refused(*args):
            return 5 if args[0] == "bootstrap" else 113 if args == ("print", self.target) else 0
        with mock.patch.object(service, "launchctl", side_effect=refused):
            for argv in (("install", "--", *self.serve), ("restart",)):
                rc, _, err = self.run_cli(*argv)
                self.assertEqual((rc, self.plist.exists()), (1, True), argv)
                self.assertIn("bootstrap failed (exit 5)", err)
        with mock.patch.object(service, "loaded", return_value=True), mock.patch.object(service, "health", return_value=None):
            rc, out, _ = self.run_cli("status")
        self.assertEqual(rc, 1)
        for words in ("may still be loading its model", "redlite service logs", "only if the log shows it stopped"):
            self.assertIn(words, out)

    def test_a_loaded_service_is_kept_when_the_new_port_is_busy(self):
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.calls()
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            rc, _, _ = self.run_cli("install", "--", *self.serve, "--port", str(other.getsockname()[1]))
        self.assertEqual((rc, self.calls()), (2, [f"print {self.target}"]))
        with mock.patch.object(service, "port_busy", return_value="taken after the bootout"):
            rc, _, err = self.run_cli("install", "--", *self.serve)
        self.assertEqual(rc, 2)
        self.assertIn("taken after the bootout", err)
        self.assertNotIn(self.bootstrap, self.calls())

    def test_install_rotates_the_log_and_uninstall_waits(self):
        self.logfile.parent.mkdir(parents=True)
        self.logfile.touch()
        os.truncate(self.logfile, service.LOG_LIMIT + 1)
        self.assertEqual(self.run_cli("install", "--", *self.serve)[0], 0)
        self.assertTrue(self.logfile.with_name("server.log.1").exists())
        with mock.patch.object(service, "loaded", side_effect=[True, True, False]) as loaded:
            self.assertEqual(self.run_cli("uninstall")[0], 0)
        self.assertEqual(loaded.call_count, 3)

    def test_a_port_outside_the_range_is_refused(self):
        for port in ("0", "-1", "65536", "70000"):
            rc, _, err = self.run_cli("install", "--", *self.serve, "--port", port)
            self.assertEqual((rc, self.plist.exists(), self.calls()), (2, False, []), port)
            self.assertIn("1 to 65535", err)
        rc, _, err = self.run_cli("install", "--dry-run", "--", *self.serve, "--engine-args", "--port", "x")
        self.assertEqual(rc, 2)
        self.assertIn("1 to 65535", err)

    def test_a_host_delegate_does_not_ask_is_noted(self):
        self.assertIn("redlite delegate on this Mac", self.dry_plist("--", *self.serve, "--host", "192.168.1.2")[1])


if __name__ == "__main__":
    unittest.main()
