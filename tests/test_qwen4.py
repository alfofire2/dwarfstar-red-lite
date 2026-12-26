"""dev86: Qwen4-35B-A3B in the launcher (model-free: file selection, the llama-server command, pi's provider)."""
import errno
import io
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from redlite import cli, runner
from redlite.cli import pi_provider_qwen4
from redlite.hardware import GIB
from redlite.model_catalog import resolve_variant
from redlite.planner import (qwen4_context, qwen4_file, qwen4_models, qwen4_table, resolve_qwen4_model,
                             select_qwen4_model, select_qwen4_native_model)


class Qwen4Tests(unittest.TestCase):
    def test_catalog_downloads_both_parts_into_the_qwen4_folder(self):
        v = resolve_variant("qwen4")
        self.assertEqual(v.filename, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
        self.assertEqual(v.extra_files, ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",))
        self.assertEqual(v.subdir, "qwen4")
        self.assertEqual(resolve_variant("qwen4-24gb").key, "qwen4_iq3")
        self.assertEqual(resolve_variant("24gb").extra_files, ())   # the Qwen3 variants are unchanged

    def test_selection_by_ram(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(select_qwen4_model(d, 48 * GIB))
            for quant in ("UD-Q4_K_XL", "UD-Q6_K_XL", "UD-IQ3_XXS"):
                f = qwen4_file(d, quant)
                f.parent.mkdir(parents=True)
                f.touch()
            self.assertIn("UD-Q4_K_XL", select_qwen4_model(d, 48 * GIB).name)
            self.assertIn("UD-IQ3_XXS", select_qwen4_model(d, 24 * GIB).name)
            qwen4_file(d, "UD-Q4_K_XL").unlink()
            self.assertIn("UD-Q6_K_XL", select_qwen4_model(d, 48 * GIB).name)
        self.assertEqual(qwen4_context("x/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), 262144)
        self.assertEqual(qwen4_context("x/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"), 131072)
        self.assertEqual(qwen4_context("other.gguf"), 32768)

    def test_a_build_without_its_table_borrows_the_smallest_one(self):
        with tempfile.TemporaryDirectory() as d:
            own = qwen4_file(d, "UD-Q4_K_XL")
            own.parent.mkdir(parents=True)
            own.write_bytes(b"x")
            other = Path(d) / "qwen4" / "ISTA-IQ3_S" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
            other.parent.mkdir(parents=True)
            other.write_bytes(b"x")
            self.assertIsNone(qwen4_table(other, d))             # nothing to borrow yet
            big = Path(d) / "qwen4" / "UD-Q6_K_XL" / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
            big.parent.mkdir(parents=True)
            big.write_bytes(b"xxxx")
            part2 = own.with_name(own.name.replace("00001-of", "00002-of"))
            part2.write_bytes(b"xx")
            self.assertEqual(qwen4_table(other, d), part2)       # the smaller of the two tables
            self.assertIsNone(qwen4_table(own, d))               # its own second part is next to it
            self.assertIsNone(qwen4_table(Path(d) / "single.gguf", d))
        with mock.patch.object(runner, "_first_existing", return_value=Path("/x/llama-server")):
            self.assertIn("--ple t.gguf", " ".join(runner.qwen4_server_cmd("m.gguf", "127.0.0.1", 8080, 4096, ple="t.gguf")))

    def test_part1_only_builds_land_one_per_folder(self):
        expected = {
            "qwen4-ista-iq3s": "qwen4/ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "qwen4-ista-iq3xxs": "qwen4/ISTA-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "qwen4-swift-iq3s": "qwen4/SWIFT-ISTA-IQ3_S/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "qwen4-swift-q4": "qwen4/SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf",
            "qwen4-table": "qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        }
        for alias, path in expected.items():
            v = resolve_variant(alias)
            self.assertEqual(f"{v.subdir}/{v.filename}", path)
            self.assertEqual((v.extra_files, v.recommended_mode), ((), "llama-qwen4"))
        self.assertEqual(resolve_variant("qwen4").subdir, "qwen4")   # the unsloth builds do not move
        self.assertEqual(qwen4_context("x/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf"), 131072)
        self.assertEqual(qwen4_context("x/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"), 131072)

    def test_names_resolve_in_both_layouts_and_find_the_downloaded_table(self):
        with tempfile.TemporaryDirectory() as d:
            files = {   # the catalog's layout, and the hand-made one with the extra Q4_K_XL level
                "ista-iq3s": "qwen4/ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                "swift-q4": "qwen4/SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf",
                "q4": "qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            }
            for rel in files.values():
                (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / rel).write_bytes(b"x")
            for name, rel in files.items():
                self.assertEqual(resolve_qwen4_model(d, name), Path(d) / rel)
            self.assertEqual(resolve_qwen4_model(d, "qwen4-swift-q4"), Path(d) / files["swift-q4"])
            self.assertEqual(resolve_qwen4_model(d, "ISTA-IQ3_S"), Path(d) / files["ista-iq3s"])   # a folder
            self.assertEqual(len(qwen4_models(d)), 3)
            with self.assertRaises(ValueError) as e:
                resolve_qwen4_model(d, "ista-iq3xxs")
            self.assertIn("SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf", str(e.exception))
            model = Path(d) / files["swift-q4"]
            self.assertIsNone(qwen4_table(model, d))
            v = resolve_variant("qwen4-table")
            table = Path(d) / v.subdir / v.filename   # where `redlite download qwen4-table` puts it
            table.write_bytes(b"xx")
            self.assertEqual(qwen4_table(model, d), table)
            self.assertIn("UD-Q4_K_XL", select_qwen4_model(d, 48 * GIB).name)   # the default order is unchanged
            self.assertIsNone(select_qwen4_model(d, 24 * GIB))

    def test_without_a_default_build_the_builds_present_are_named(self):
        """Only an ISTA-DASLab or Swift build on disk: serve --qwen4 with no name says which names to pass."""
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            for rel in ("qwen4/ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                        "qwen4/SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf"):
                (Path(d) / rel).parent.mkdir(parents=True)
                (Path(d) / rel).write_bytes(b"x")
            with self.assertRaises(SystemExit):
                cli.main(["serve", "--qwen4", "--dry-run"])
        self.assertIn("redlite delegate --build NAME", err.getvalue())
        self.assertIn("\n  ISTA-IQ3_S\n  SWIFT-Q4_K_XL", err.getvalue())   # names resolve_qwen4_model takes

    def test_delegate_help_lists_the_exit_codes(self):
        text = cli.build_parser()._subparsers._group_actions[0].choices["delegate"].format_help()
        for line in ("124  DELEGATE STOPPED: time limit", "125  DELEGATE STOPPED", "126  DELEGATE STOPPED",
                     "1    DELEGATE FAILED", "with --native", "--api-key-file", "130, 143  interrupted"):
            self.assertIn(line, text)

    def test_server_command(self):
        with mock.patch.object(runner, "_first_existing", return_value=Path("/x/llama-server")):
            cmd = runner.qwen4_server_cmd("m.gguf", "127.0.0.1", 8080, 262144, "mtp.gguf", ["--foo"])
            plain = runner.qwen4_server_cmd("m.gguf", "127.0.0.1", 8080, 4096)
        text = " ".join(cmd)
        self.assertIn("-m m.gguf --alias qwen4-35b-a3b", text)
        self.assertIn("-c 262144", text)
        self.assertIn("--parallel 1", text)   # four slots at 262K ran out of GPU memory
        self.assertIn("-md mtp.gguf --spec-type draft-mtp --spec-draft-n-max 2", text)
        self.assertEqual(cmd[-1], "--foo")
        self.assertNotIn("-md", plain)

    def test_idle_unload_reaches_the_dry_run_command_line(self):
        def dry_run(*extra):
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                    mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                    mock.patch.object(runner, "_first_existing", return_value=Path("/x/llama-server")), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                model = Path(d) / "m.gguf"
                model.write_bytes(b"x")
                self.assertEqual(cli.main(["serve", "--qwen4", str(model), "--dry-run", *extra]), 0)
            return out.getvalue()
        self.assertNotIn("--sleep-idle-seconds", dry_run())   # not passed by default
        self.assertIn("--sleep-idle-seconds 45", dry_run("--idle-unload", "45"))
        for bad in ("0", "-5", "x"):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
                cli.main(["serve", "--qwen4", "--idle-unload", bad, "--dry-run"])
            self.assertIn("--idle-unload", err.getvalue())

    def test_native_server_command(self):
        """dev86: redlite serve --qwen4 --native runs redlite-qwen4-server, not llama-server."""
        with mock.patch.object(runner, "_first_existing", return_value=Path("/x/redlite-qwen4-server")):
            cmd = runner.qwen4_native_server_cmd("m.gguf", "127.0.0.1", 8080, 65536, "t.gguf", 18432, True, 256, ["--foo"])
            plain = runner.qwen4_native_server_cmd("m.gguf", "127.0.0.1", 8080, 4096, mtp=False)
        self.assertEqual(cmd[:2], ["/x/redlite-qwen4-server", "m.gguf"])
        text = " ".join(cmd)
        for part in ("--host 127.0.0.1", "--port 8080", "--context 65536", "--cache-mib 18432", "--ple t.gguf", "--batch 256",
                     "--mtp --mtp-depth 2 --mtp-pmin1 0.7"):   # dev87: two drafts behind the first-draft gate
            self.assertIn(part, text)
        self.assertEqual(cmd[-1], "--foo")   # after the defaults: the server keeps the last value of an option
        self.assertNotIn("--mtp", plain)
        self.assertNotIn("--ple", plain)
        self.assertNotIn("--batch", plain)
        self.assertNotIn("--state-dir", plain)
        with mock.patch.object(runner, "_first_existing", return_value=Path("/x/redlite-qwen4-server")):
            kept = runner.qwen4_native_server_cmd("m.gguf", "127.0.0.1", 8080, 4096, state_dir="/s")
        self.assertEqual(kept[kept.index("--state-dir"):kept.index("--state-dir") + 2], ["--state-dir", "/s"])

    def test_state_dir_reaches_the_dry_run_command_line(self):
        """dev87: redlite serve --qwen4 --native --state-dir DIR; a missing DIR, or no --native, is refused."""
        def dry_run(*extra):
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                    mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                    mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                model = Path(d) / "m.gguf"
                model.write_bytes(b"x")
                states = Path(d) / "states"
                states.mkdir()
                self.assertEqual(cli.main(["serve", "--qwen4", str(model), "--dry-run", "--port", "8080",
                                           *[x.replace("@", str(states)) for x in extra]]), 0)
            return out.getvalue(), str(states.resolve())
        text, states = dry_run("--native", "--state-dir", "@")
        self.assertIn(f"--state-dir {states}", text)
        self.assertNotIn("--state-dir", dry_run("--native")[0])
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
            dry_run("--state-dir", "@")   # llama-server has no state files
        self.assertIn("--state-dir", err.getvalue())
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
            dry_run("--native", "--state-dir", "@/missing")
        self.assertIn("not a directory", err.getvalue())

    def test_kv_f16_reaches_the_native_server(self):
        """dev87: --kv f16 passes through to redlite-qwen4-server; half K/V counts less memory; llama-server has no --kv."""
        import os

        def dry_run(*extra):
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                    mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                    mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                model = Path(d) / "m.gguf"
                model.write_bytes(b"x")
                self.assertEqual(cli.main(["serve", "--qwen4", str(model), "--dry-run", *extra]), 0)
            return out.getvalue()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RL_QWEN4_KV_F16", None)
            self.assertNotIn("--kv", dry_run("--native"))
            self.assertIn("--kv f16", dry_run("--native", "--kv", "f16"))
            self.assertIn("--kv f32", dry_run("--native", "--kv", "f32"))
            big = dry_run("--native", "--context", "262144", "--kv", "f16")
            self.assertIn("K/V f16", big)
            self.assertNotIn("or --kv f16", big)
            os.environ["RL_QWEN4_KV_F16"] = "1"   # inherited by the server
            self.assertIn("K/V f16", dry_run("--native"))
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
            dry_run("--kv", "f16")
        self.assertIn("--native", err.getvalue())
        self.assertAlmostEqual(cli.qwen4_native_gib(65536, 18432) - cli.qwen4_native_gib(65536, 18432, "f16"), 1.375)

    def test_native_flag_reaches_the_dry_run_command_line(self):
        def dry_run(ram_gib, *extra):
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                    mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=ram_gib * GIB)), \
                    mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                model = Path(d) / "m.gguf"
                model.write_bytes(b"x")
                self.assertEqual(cli.main(["serve", "--qwen4", "--native", str(model), "--dry-run", *extra]), 0)
            return out.getvalue()
        text = dry_run(48)
        self.assertIn("redlite-qwen4-server", text)
        self.assertNotIn("llama-server", text)
        self.assertIn("--context 131072", text)
        self.assertIn("--cache-mib 18432", text)
        self.assertNotIn("warning", text)
        self.assertIn("warning: a full context of 262144 takes about 36 GiB", dry_run(48, "--context", "262144"))
        self.assertIn("or --kv f16", dry_run(48, "--context", "262144"))
        self.assertIn("--mtp", text)
        small = dry_run(24)
        self.assertIn("--context 65536", small)
        self.assertIn("--cache-mib 4096", small)
        self.assertNotIn("--mtp", small)
        text = dry_run(48, "--context", "16384", "--cache-mib", "8192", "--no-mtp", "--port", "9000")
        for part in ("--context 16384", "--cache-mib 8192", "--port 9000"):
            self.assertIn(part, text)
        self.assertNotIn("--mtp", text)
        self.assertIn("--mtp-pmin1 0.7 --idle-unload 30", dry_run(48, "--idle-unload", "30"))
        self.assertIn("without --state-dir", dry_run(48, "--idle-unload", "30"))
        # --engine-args reach redlite-qwen4-server, which refuses an option it does not know at start
        self.assertIn("--cache-mib 18432 --mtp --mtp-depth 2 --mtp-pmin1 0.7 --queue 4", dry_run(48, "--engine-args", "--queue", "4"))
        self.assertNotIn("--api-key-file", text)

    def test_idle_unload_needs_qwen4(self):
        for argv in (["serve", "--native", "--idle-unload", "30"], ["serve", "m.gguf", "--idle-unload", "30"]):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as stop:
                cli.main(argv)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--idle-unload needs --qwen4", err.getvalue())

    def test_a_busy_port_stops_serve_before_the_engine(self):
        with tempfile.TemporaryDirectory() as d, socket.socket() as other, \
                mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                mock.patch.object(cli, "run_qwen4_server", return_value=0) as run, \
                mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            model = Path(d) / "m.gguf"
            model.write_bytes(b"x")
            other.bind(("127.0.0.1", 0))
            other.listen()
            argv, port = ["serve", "--qwen4", str(model)], ["--port", str(other.getsockname()[1])]
            for rest in (port, ["--native", *port], ["--native", "--engine-args", *port]):   # the engine takes the last --port
                err.seek(0), err.truncate()
                with self.assertRaises(SystemExit) as stop:
                    cli.main(argv + rest)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("in use", err.getvalue())
                run.assert_not_called()
            self.assertEqual(cli.main(argv + port + ["--dry-run"]), 0)   # a dry run does not look at the port
            run.assert_called_once()

    def test_an_address_serve_cannot_take_stops_it_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                mock.patch.object(cli, "run_qwen4_server", side_effect=AssertionError("started")), \
                mock.patch.object(socket, "create_connection", side_effect=ConnectionRefusedError), \
                mock.patch.object(socket.socket, "bind", side_effect=OSError(errno.EACCES, "Permission denied")), \
                mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            model = Path(d) / "m.gguf"
            model.write_bytes(b"x")
            with self.assertRaises(SystemExit) as stop:
                cli.main(["serve", "--qwen4", str(model), "--native", "--port", "81"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("cannot listen on 127.0.0.1:81: Permission denied\n", err.getvalue())

    def test_native_takes_the_first_build_on_disk(self):
        ista = "ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        swift = "SWIFT-Q4_K_XL/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf"
        ud = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        other = "MINE/x-00001-of-00002.gguf"
        for present, want in (([swift, ista], ista), ([swift, other], swift), ([other], other), ([ista, ud], ista),
                              ([ud, swift], ud), ([], None)):
            with tempfile.TemporaryDirectory() as d:
                for rel in present:
                    (Path(d) / "qwen4" / rel).parent.mkdir(parents=True)
                    (Path(d) / "qwen4" / rel).write_bytes(b"x")
                self.assertEqual(select_qwen4_native_model(d, 48 * GIB), Path(d) / "qwen4" / want if want else None, present)

    def test_native_without_a_name_or_a_file(self):
        """What serve does with the choice: --native alone takes the ISTA build, llama.cpp keeps its own default."""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as stop:
                cli.main(["serve", "--qwen4", "--native", "--dry-run"])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("redlite download qwen4-ista-iq3s, and redlite download qwen4-table", err.getvalue())
            for rel in ("ISTA-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"):
                (Path(d) / "qwen4" / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / "qwen4" / rel).write_bytes(b"x")
            for argv, name in ((["--native"], "GSQ-RCO-IQ3_S"), ([], "UD-Q4_K_XL")):
                out.seek(0), out.truncate()
                self.assertEqual(cli.main(["serve", "--qwen4", *argv, "--dry-run"]), 0)
                self.assertIn(f"model Qwen4-35B-A3B-{name}-00001", out.getvalue())

    def test_native_server_beyond_loopback_needs_a_key_file(self):
        with tempfile.TemporaryDirectory() as d:
            key = Path(d) / "key"
            key.write_text("placeholder\n")

            def dry_run(*extra):
                with mock.patch.object(cli, "NATIVE_MODELS_DIR", Path(d)), \
                        mock.patch.object(cli, "detect", return_value=mock.Mock(is_apple_silicon=True, ram_bytes=48 * GIB)), \
                        mock.patch.object(runner, "_first_existing", side_effect=lambda paths: paths[0]), \
                        mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                    model = Path(d) / "m.gguf"
                    model.write_bytes(b"x")
                    self.assertEqual(cli.main(["serve", "--qwen4", str(model), "--dry-run", *extra]), 0)
                return out.getvalue()

            for host in ("0.0.0.0", "192.168.1.5", "::", "mac.local"):
                with self.subTest(host=host), mock.patch("sys.stderr", new_callable=io.StringIO) as err, \
                        self.assertRaises(SystemExit):
                    dry_run("--native", "--host", host)
                self.assertIn("--api-key-file FILE", err.getvalue())
            for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
                self.assertIn("redlite-qwen4-server", dry_run("--native", "--host", host))
            # dev88: the server takes the last --host, also one among the engine arguments
            for extra in (["--engine-args", "--host", "0.0.0.0"],
                          ["--engine-args", "--host", "127.0.0.1", "--host", "mac.local"]):
                with self.subTest(extra=extra), mock.patch("sys.stderr", new_callable=io.StringIO) as err, \
                        self.assertRaises(SystemExit):
                    dry_run("--native", *extra)
                self.assertIn("--api-key-file FILE", err.getvalue())
            dry_run("--native", "--host", "0.0.0.0", "--engine-args", "--host", "127.0.0.1")
            dry_run("--native", "--engine-args", "--host", "0.0.0.0", "--api-key-file", str(key))
            text = dry_run("--native", "--host", "0.0.0.0", "--api-key-file", str(key))
            self.assertIn(f"--api-key-file {key.resolve()}", text)
            self.assertNotIn("placeholder", text)   # the path goes to the server, never the key
            # the key file through --engine-args still counts (the recipe written for llama-server)
            self.assertIn(f"--api-key-file {key}", dry_run("--native", "--host", "0.0.0.0", "--engine-args", "--api-key-file", str(key)))
            # llama-server (no --native) takes the same option, and --engine-args keeps working
            self.assertIn(f"--api-key-file {key.resolve()}", dry_run("--host", "0.0.0.0", "--api-key-file", str(key)))
            self.assertIn(f"--api-key-file {key}", dry_run("--host", "0.0.0.0", "--engine-args", "--api-key-file", str(key)))
            # dev88: llama-server without a key beyond loopback starts, with a warning on stderr
            def warned(*extra):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                    out = dry_run(*extra)
                self.assertNotIn("warning: this server", out)
                return err.getvalue()

            for extra in (["--host", "0.0.0.0"], ["--engine-args", "--host", "mac.local"]):
                self.assertIn(f"warning: this server on {extra[-1]} answers anyone", warned(*extra))
            for extra in ([], ["--host", "0.0.0.0", "--engine-args", "--host", "127.0.0.1"],
                          ["--host", "0.0.0.0", "--api-key-file", str(key)],
                          ["--host", "0.0.0.0", "--engine-args", "--api-key-file", str(key)],
                          ["--host", "0.0.0.0", "--engine-args", "--api-key", "placeholder"]):
                with self.subTest(extra=extra):
                    self.assertNotIn("answers anyone", warned(*extra))
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
                dry_run("--native", "--api-key-file", str(Path(d) / "missing"))
            self.assertIn("API key file not found", err.getvalue())

    def test_pi_provider_maps_only_the_efforts_the_template_knows(self):
        p = pi_provider_qwen4(8080, 262144)
        m = p["models"][0]
        self.assertEqual(m["id"], runner.QWEN4_MODEL_ID)
        self.assertTrue(m["reasoning"])
        self.assertEqual({k for k, v in m["thinkingLevelMap"].items() if v}, {"off", "low", "high", "xhigh"})
        self.assertEqual(m["contextWindow"], 262144)
        self.assertEqual(m["maxTokens"], 32768)


if __name__ == "__main__":
    unittest.main()


class ModelsFolderTests(unittest.TestCase):
    def test_models_folder_is_absolute(self):
        # dev88: a login service starts in /, so no path on its command line may be relative
        root = Path(__file__).resolve().parents[1]
        r = subprocess.run([sys.executable, "-c", "from redlite import cli; print(cli.NATIVE_MODELS_DIR)"], cwd=root,
                           env={**os.environ, "REDLITE_MODELS": "models", "PYTHONPATH": str(root)},
                           capture_output=True, text=True, check=True)
        self.assertTrue(r.stdout.strip().startswith("/"), r.stdout)


class InstalledLayoutTests(unittest.TestCase):
    """The Qwen4 pieces outside a checkout: the native tools as redlite-server is found (the checkout's .deps/redmetal,
    then PATH), Qwen4's llama-server through REDLITE_QWEN4_LLAMA_SERVER, the skill next to the packaged launcher."""

    @staticmethod
    def exe(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        return path

    def test_native_qwen4_tools_from_the_checkout_then_path(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            checkout, on_path = Path(d) / "redmetal", Path(d) / "bin"
            for name in ("redlite-qwen4", "redlite-qwen4-server"):
                self.exe(on_path / name)
            env = {"PATH": str(on_path)}
            with mock.patch.object(runner, "REDMETAL_BIN", checkout), mock.patch.dict(os.environ, env):
                self.assertEqual(runner.native_qwen4(), on_path / "redlite-qwen4")
                self.assertEqual(runner.native_qwen4_server(), on_path / "redlite-qwen4-server")
                self.assertTrue(runner.engine_status()["native_redlite_qwen4_server"])
                self.exe(checkout / "redlite-qwen4-server")
                self.assertEqual(runner.native_qwen4_server(), checkout / "redlite-qwen4-server")   # a checkout first
                cmd = runner.qwen4_native_server_cmd("m.gguf", "127.0.0.1", 8080, 4096)
                self.assertEqual(cmd[0], str(checkout / "redlite-qwen4-server"))
            with mock.patch.object(runner, "REDMETAL_BIN", checkout / "none"), mock.patch.dict(os.environ, {"PATH": d}):
                self.assertRaises(FileNotFoundError, runner.native_qwen4)
                self.assertFalse(runner.engine_status()["native_redlite_qwen4"])

    def test_qwen4_llama_server_from_the_variable_or_the_checkout_never_path(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            bin_dir = Path(d) / "llama" / "build" / "bin"
            external = self.exe(Path(d) / "elsewhere" / "llama-server")
            on_path = self.exe(Path(d) / "path" / "llama-server")
            clean = {k: v for k, v in os.environ.items() if k != runner.QWEN4_LLAMA_ENV}
            with mock.patch.object(runner, "QWEN4_LLAMA_BIN", bin_dir), \
                    mock.patch.dict(os.environ, {**clean, "PATH": str(on_path.parent)}, clear=True):
                self.assertRaises(FileNotFoundError, runner.qwen4_llama_server)   # a llama-server on PATH is not used
                self.assertFalse(runner.engine_status()["qwen4_llama_server"])
                checkout = self.exe(bin_dir / "llama-server")
                self.assertEqual(runner.qwen4_llama_server(), checkout)
                with mock.patch.dict(os.environ, {runner.QWEN4_LLAMA_ENV: str(external)}):
                    self.assertEqual(runner.qwen4_llama_server(), external)
                    self.assertEqual(runner.qwen4_server_cmd("m.gguf", "127.0.0.1", 8080, 4096)[0], str(external))
                with mock.patch.dict(os.environ, {runner.QWEN4_LLAMA_ENV: str(Path(d) / "missing")}):
                    self.assertRaises(FileNotFoundError, runner.qwen4_llama_server)   # set: only it, no fallback
                    self.assertFalse(runner.engine_status()["qwen4_llama_server"])

    def test_setup_claude_code_from_the_tarball_layout(self):
        """scripts/package_release.sh puts the skill folder next to the launcher package (python/integrations)."""
        import os
        import shutil
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            py = Path(d) / "python"
            shutil.copytree(root / "redlite", py / "redlite", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(root / "integrations" / "claude-code" / "redlite-worker",
                            py / "integrations" / "claude-code" / "redlite-worker")
            project = Path(d) / "project"
            out = subprocess.run([sys.executable, "-m", "redlite.cli", "setup-claude-code", "--project", str(project)],
                                 cwd=d, env={**os.environ, "PYTHONPATH": str(py)}, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            installed = project / ".claude" / "skills" / "redlite-worker" / "SKILL.md"
            self.assertEqual(installed.read_text(),
                             (root / "integrations" / "claude-code" / "redlite-worker" / "SKILL.md").read_text())
