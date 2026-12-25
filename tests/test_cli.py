import unittest

from redlite.cli import build_parser


class CliTests(unittest.TestCase):
    def setUp(self):
        self.p = build_parser()

    def test_run_regular_args_not_swallowed(self):
        a = self.p.parse_args(["run", "x.gguf", "-p", "hello", "-n", "10", "--single-turn", "--dry-run"])
        self.assertEqual(a.prompt, "hello")
        self.assertEqual(a.tokens, 10)
        self.assertTrue(a.single_turn)
        self.assertTrue(a.dry_run)

    def test_engine_args_are_remainder(self):
        a = self.p.parse_args(["run", "x.gguf", "--engine-args", "--temp", "0.5"])
        self.assertEqual(a.extra, ["--temp", "0.5"])

    def test_native_chat_defaults(self):
        a = self.p.parse_args(["chat"])
        self.assertIsNone(a.model)  # dev31: chosen at run time among models/ (redlite.planner.select_native_model)
        self.assertEqual(a.context, 4096)
        self.assertIsNone(a.cache_mib)  # chosen from RAM at run time (redlite.planner.native_defaults)
        self.assertIsNone(a.batch)
        self.assertEqual(a.max_tokens, 256)
        self.assertEqual(a.temperature, 0.7)
        self.assertEqual(a.top_k, 40)
        self.assertEqual(a.top_p, 0.95)

    def test_native_chat_accepts_model_override(self):
        a = self.p.parse_args(["chat", "x.gguf"])
        self.assertEqual(a.model, "x.gguf")

    def test_native_chat_options(self):
        a = self.p.parse_args([
            "chat", "x.gguf", "--prompt", "ciao", "--system", "Rispondi in italiano",
            "-c", "2048", "--cache-mib", "1024", "-n", "64",
            "--temperature", "0", "--top-k", "0", "--top-p", "1", "--seed", "42",
            "--stats", "--no-stream", "--dry-run", "--batch", "64",
        ])
        self.assertEqual(a.batch, 64)
        self.assertEqual(a.prompt, "ciao")
        self.assertEqual(a.system, "Rispondi in italiano")
        self.assertEqual(a.context, 2048)
        self.assertEqual(a.cache_mib, 1024)
        self.assertEqual(a.max_tokens, 64)
        self.assertEqual(a.temperature, 0.0)
        self.assertEqual(a.top_k, 0)
        self.assertEqual(a.top_p, 1.0)
        self.assertEqual(a.seed, 42)
        self.assertTrue(a.stats)
        self.assertTrue(a.no_stream)
        self.assertTrue(a.dry_run)

    def test_sweep_contexts(self):
        a = self.p.parse_args(["sweep", "x.gguf", "--contexts", "2048,4096,8192"])
        self.assertEqual(a.contexts, [2048, 4096, 8192])

    def test_models_json_flag(self):
        import json
        import sys
        from io import StringIO
        import unittest
        from unittest.mock import patch

        # Test --json flag outputs JSON list
        a = self.p.parse_args(["models", "--json"])
        self.assertTrue(a.json)

        # Mock sys.stdout to capture output
        with patch('sys.stdout', new=StringIO()) as out:
            # Need to re-run cmd_models since it's a function, not a method
            from redlite.cli import cmd_models
            cmd_models(a)
            output = out.getvalue()
            data = json.loads(output)
            self.assertIsInstance(data, list)
            self.assertGreater(len(data), 0)
            self.assertEqual(set(data[0].keys()), {"key", "repo", "filename", "nominal_gb", "quality", "recommended_mode"})


if __name__ == "__main__":
    unittest.main()


class SteerArgsTests(unittest.TestCase):
    def test_chat_passes_steering_options(self):
        import argparse
        from redlite.cli import _steer_args
        a = argparse.Namespace(steer="v.f32", steer_layers="12-23", steer_strength=0.3, steer_tokens=None, history="h.txt")
        self.assertEqual(_steer_args(a), ["--steer", "v.f32", "--steer-layers", "12-23", "--steer-strength", "0.3", "--history", "h.txt"])
        self.assertEqual(_steer_args(argparse.Namespace(steer=None, steer_layers=None, steer_strength=None, steer_tokens=None)), [])


class InstalledLayoutTests(unittest.TestCase):
    """dev57: REDLITE_MODELS overrides the models folder; native binaries are also found on PATH."""

    def test_models_dir_override(self):
        import os
        import subprocess
        import sys
        out = subprocess.check_output([sys.executable, "-c", "from redlite.cli import NATIVE_MODELS_DIR; print(NATIVE_MODELS_DIR)"],
                                      env={**os.environ, "REDLITE_MODELS": "/tmp/rl-models-test"}, text=True)
        self.assertEqual(out.strip(), "/tmp/rl-models-test")

    def test_native_binary_from_path(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from redlite import runner
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "redlite-generate"
            exe.write_text("#!/bin/sh\n"); exe.chmod(0o755)
            with patch.object(runner, "REDMETAL_BIN", Path(d) / "missing"), patch.dict(os.environ, {"PATH": d}):
                self.assertEqual(runner.native_generate(), exe)


class DetectMissingDirTests(unittest.TestCase):
    def test_detect_on_missing_nested_dir(self):
        from redlite.hardware import detect
        self.assertGreater(detect("/tmp/rl-missing-a/b/c").free_disk_bytes, 0)


class SetupPiTests(unittest.TestCase):
    """dev61: redlite setup-pi adds the provider and keeps the others."""

    def test_merges_into_existing_models_json(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "models.json").write_text(json.dumps({"providers": {"ollama": {"baseUrl": "x"}}}))
            out = subprocess.run([sys.executable, "-m", "redlite.cli", "setup-pi", "--port", "8091", "--context", "16384"],
                                 env={**os.environ, "PI_CODING_AGENT_DIR": d}, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            cfg = json.loads((Path(d) / "models.json").read_text())
            self.assertEqual(set(cfg["providers"]), {"ollama", "redlite"})
            red = cfg["providers"]["redlite"]
            self.assertEqual(red["baseUrl"], "http://127.0.0.1:8091/v1")
            self.assertEqual(red["models"][0]["contextWindow"], 16384)
            self.assertEqual(red["models"][0]["samplingParams"], {"temperature": 0.3})   # dev63: no agent loops at 0.3

    def test_api_key_file_and_host(self):
        """pi reads the key from the file at request time: models.json holds the command, not the key."""
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            key = Path(d) / "my key"
            key.write_text("placeholder-key\n")
            env = {**os.environ, "PI_CODING_AGENT_DIR": d}
            out = subprocess.run([sys.executable, "-m", "redlite.cli", "setup-pi", "--qwen4", "--host", "mac.local",
                                  "--api-key-file", str(key)], env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            text = (Path(d) / "models.json").read_text()
            self.assertNotIn("placeholder-key", text)
            red = json.loads(text)["providers"]["redlite-qwen4"]
            self.assertEqual(red["baseUrl"], "http://mac.local:8080/v1")
            self.assertEqual(red["apiKey"], f"!head -n 1 '{key.resolve()}'")
            self.assertEqual(subprocess.run(red["apiKey"][1:], shell=True, capture_output=True, text=True).stdout.strip(),
                             "placeholder-key")
            self.assertIn("--api-key-file", out.stdout)
            out = subprocess.run([sys.executable, "-m", "redlite.cli", "setup-pi", "--api-key-file", str(Path(d) / "no")],
                                 env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 2)
            self.assertIn("API key file not found", out.stderr)

    def test_base_url(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "PI_CODING_AGENT_DIR": d}
            def setup(*argv):
                return subprocess.run([sys.executable, "-m", "redlite.cli", "setup-pi", *argv], env=env, capture_output=True, text=True)
            for bad in ("https://m.example", "m.example/v1", "ftp://m.example/v1", "https:///v1", "https://[::1/v1",
                        "https://m.example/?x=/v1", "https://m.example/#/v1", "https://m.example:abc/v1",
                        "https://m.example:99999/v1", "https://exa mple/v1"):
                out = setup("--qwen4", "--base-url", bad)
                self.assertEqual(out.returncode, 2, bad)
                self.assertIn("ending in /v1", out.stderr)
            self.assertFalse((Path(d) / "models.json").exists())
            for flags, name in ((["--qwen4"], "redlite-qwen4"), ([], "redlite")):
                out = setup(*flags, "--host", "other", "--port", "9", "--base-url", "https://m.example/v1/")
                self.assertEqual(out.returncode, 0, out.stderr)
                cfg = json.loads((Path(d) / "models.json").read_text())["providers"][name]
                self.assertEqual(cfg["baseUrl"], "https://m.example/v1")
                self.assertIn("https://m.example/v1", out.stdout)
                self.assertNotIn("start the server", out.stdout)

    def test_permissions_are_kept_or_private(self):
        import os
        import stat
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "PI_CODING_AGENT_DIR": d}
            cmd = [sys.executable, "-m", "redlite.cli", "setup-pi"]
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            path = Path(d) / "models.json"
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)   # new file: private
            import json
            red = json.loads(path.read_text())["providers"]["redlite"]["models"][0]
            self.assertEqual(red["contextWindow"], 65536)   # dev65: 64K by default (16/18 hard tasks against 10/18 at 32K)
            path.chmod(0o640)
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)   # existing file: unchanged


class DoctorTests(unittest.TestCase):
    """dev86: redlite doctor reports the Qwen4 pieces and still succeeds when they are missing."""

    def run_doctor(self, home, project, engines, pi, *flags):
        import io
        import os
        from unittest import mock
        from redlite import cli
        hw = mock.Mock(is_apple_silicon=True, system="Darwin", machine="arm64", chip="Apple M4 Max", ram_gib=48.0,
                       ram_bytes=48 << 30, logical_cpus=16, perf_cpus=12, free_disk_gib=100.0)
        cwd = os.getcwd()
        try:
            os.chdir(project)
            with mock.patch.dict(os.environ, {"HOME": str(home)}), \
                    mock.patch.object(cli, "detect", return_value=hw), \
                    mock.patch.object(cli, "snapshot", return_value=None), \
                    mock.patch.object(cli, "gpu_wired_limit_mib", return_value=0), \
                    mock.patch.object(cli, "engine_status", return_value=engines), \
                    mock.patch.object(cli.shutil, "which", side_effect=lambda n: f"/bin/{n}" if n != "pi" or pi else None), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                rc = cli.main(["doctor", *flags])
        finally:
            os.chdir(cwd)
        return rc, out.getvalue()

    def test_qwen4_pieces(self):
        import json
        import tempfile
        from pathlib import Path
        from redlite import cli
        missing = {"qwen4_llama_server": False, "native_redlite_qwen4": False, "native_redlite_qwen4_server": False}
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project:
            rc, text = self.run_doctor(home, project, missing, False)
            self.assertEqual(rc, 0)   # optional pieces missing: not a failure
            self.assertIn("qwen4_llama_server         : NOT BUILT", text)
            self.assertIn("native_redlite_qwen4_server: NOT BUILT", text)
            self.assertIn("pi           : MISSING", text)
            self.assertIn("worker skill  : not installed (redlite setup-claude-code)", text)
            for base, body in ((Path(home), cli.CLAUDE_SKILL.read_text()), (Path(project), "an older skill\n")):
                f = base / ".claude" / "skills" / "redlite-worker" / "SKILL.md"
                f.parent.mkdir(parents=True)
                f.write_text(body)
            rc, text = self.run_doctor(home, project, dict.fromkeys(missing, True), True)
            self.assertIn("native_redlite_qwen4       : READY", text)
            self.assertIn("pi           : OK", text)
            self.assertIn("worker skill  : global, project (older copy: run redlite setup-claude-code again)", text)
            rc, text = self.run_doctor(home, project, missing, True, "--json")
            report = json.loads(text)
            self.assertEqual(report["worker_skill"], {"global": "current", "project": "outdated"})
            self.assertTrue(report["dependencies"]["pi"])
            self.assertFalse(report["engines"]["qwen4_llama_server"])

    def test_macos_below_14_warns(self):
        import json
        import tempfile
        from unittest import mock
        from redlite import cli
        warning = ("WARNING       : macOS 13.6.1 is older than 14: the released binaries and the Homebrew formula need "
                   "macOS 14 or later\n")
        for version, old in (("13.6.1", True), ("14.0", False), ("26.7", False)):
            with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project, \
                    mock.patch.object(cli.platform, "system", return_value="Darwin"), \
                    mock.patch.object(cli.platform, "mac_ver", return_value=(version, ("", "", ""), "arm64")):
                rc, text = self.run_doctor(home, project, {"native_redlite_generate": True}, True)
                self.assertEqual(rc, 0)
                self.assertEqual("is older than 14" in text, old, version)
                self.assertEqual(warning in text, old, version)
                report = json.loads(self.run_doctor(home, project, {"native_redlite_generate": True}, True, "--json")[1])
                self.assertEqual((report["macos"], report["macos_supported"]), (version, not old))


    def test_macos_is_null_off_macos(self):
        import json
        import tempfile
        from unittest import mock
        from redlite import cli
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project, \
                mock.patch.object(cli.platform, "system", return_value="Linux"):
            report = json.loads(self.run_doctor(home, project, {"native_redlite_generate": True}, True, "--json")[1])
        self.assertEqual((report["macos"], report["macos_supported"]), (None, None))


class ServeNativeEngineArgsTests(unittest.TestCase):
    def test_qwen3_native_refuses_engine_args(self):
        """redlite-server takes no pass-through arguments: they used to be dropped without a word."""
        import io
        from unittest import mock
        from redlite import cli
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
            cli.main(["serve", "--native", "m.gguf", "--dry-run", "--engine-args", "--foo"])
        self.assertIn("--engine-args is not passed to redlite-server", err.getvalue())


class OldPythonTests(unittest.TestCase):
    """dev88: below Python 3.10 every entry point stops with one line."""

    def test_old_python_gets_one_line(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        code = ("import runpy, sys; sys.version_info = (3, 9, 6, 'final', 0); "
                "runpy.run_module(sys.argv[1], run_name='__main__')")
        for module in ("redlite.cli", "redlite.stream_cli", "redlite.ffn_cli", "redlite.topk_cli"):
            r = subprocess.run([sys.executable, "-c", code, module], cwd=root, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": str(root)})
            self.assertEqual(r.returncode, 1, module)
            self.assertEqual(r.stdout, "")
            self.assertRegex(r.stderr, r"^redlite: Python 3\.10 or later is required, this is Python 3\.9 \(.+\); [^\n]+\n$")
