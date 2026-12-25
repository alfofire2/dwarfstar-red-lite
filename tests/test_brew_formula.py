"""dev88: scripts/dev/brew_formula.py keeps a bottle block only while it is for the same tarball."""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dev" / "brew_formula.py"
spec = importlib.util.spec_from_file_location("brew_formula", SCRIPT)
brew_formula = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brew_formula)

BLOCK = ('  bottle do\n'
         '    root_url "https://github.com/alfofire2/dwarfstar-red-lite/releases/download/bottles-1.2.3"\n'
         '    sha256 cellar: :any_skip_relocation, arm64_sequoia: "' + "a" * 64 + '"\n'
         '  end\n')


class BrewFormulaTests(unittest.TestCase):
    def test_bottle_block_kept_only_for_the_same_tarball(self):
        with tempfile.TemporaryDirectory() as d:
            tarball, out = Path(d) / "redlite-1.2.3-macos-arm64.tar.gz", Path(d) / "redlite.rb"
            tarball.write_bytes(b"one")

            def write(*args):
                return subprocess.run([sys.executable, str(SCRIPT), "1.2.3", "--tarball", str(tarball), "--out", str(out),
                                       *args], check=True, capture_output=True, text=True).stdout

            self.assertNotIn("not kept", write())
            self.assertNotIn("bottle do", out.read_text())
            with_block = out.read_text().replace('  license "MIT"\n', '  license "MIT"\n\n' + BLOCK)
            out.write_text(with_block)
            write()
            self.assertEqual(out.read_text(), with_block)
            self.assertIn("bottle block not kept", write("--url-base", "https://example.test/x"))   # same bytes, other url
            self.assertNotIn("bottle do", out.read_text())
            out.write_text(with_block)
            tarball.write_bytes(b"two")
            self.assertIn("bottle block not kept", write())
            self.assertNotIn("bottle do", out.read_text())

    def test_formula_and_template_need_macos_14(self):
        for text in ((ROOT / "Formula" / "redlite.rb").read_text(), brew_formula.TEMPLATE):
            self.assertIn("  depends_on macos: :sonoma\n", text)
            self.assertNotIn("depends_on :macos", text)


if __name__ == "__main__":
    unittest.main()
