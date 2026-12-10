"""dev86: Qwen4-35B-A3B in the launcher (model-free: file selection, the llama-server command, pi's provider)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from redlite import runner
from redlite.cli import pi_provider_qwen4
from redlite.hardware import GIB
from redlite.model_catalog import resolve_variant
from redlite.planner import qwen4_context, qwen4_file, select_qwen4_model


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
