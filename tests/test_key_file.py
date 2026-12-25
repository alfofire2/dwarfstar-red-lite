"""dev88: what `--api-key-file` accepts, the same for every engine, so that "the key is the first line" is true
everywhere: llama-server skips empty and `#` lines, takes every other line as a key, trims nothing and, with no line
left, serves without authentication."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

from redlite import cli

KEY = "fake-key-for-tests-0123456789"
B = KEY.encode()


class KeyFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()

    def refused(self, path):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            cli._check_key_file(path)
        text = err.getvalue()
        self.assertEqual((e.exception.code, len(text.splitlines())), (2, 1), text)
        self.assertIn(str(path), text)
        self.assertNotIn(KEY, text + str(e.exception))
        return text

    def test_good_files(self):
        f = self.d / "key"
        for data in (B, B + b"\n", B + b"\n\n", b"k" * 512 + b"\n", b"a#!~\n"):
            f.write_bytes(data)
            self.assertEqual(cli._check_key_file(f), str(f), data)

    def test_bad_files(self):
        f = self.d / "key"
        for data, why in ((b"", "empty first line"), (b"\n" + B + b"\n", "empty first line"), (b"   \n" + B, "blank"),
                          (b"#" + B + b"\n", "#"), (B + b"\r\n", "carriage return"), (b" " + B + b"\n", "blank"),
                          (B + b" \n", "blank"), (B + b"\t\n", "blank"), (B + b" x\n", "visible ASCII"),
                          (B + b"\xc3\xa8\n", "visible ASCII"), (B + b"\0\n", "visible ASCII"),
                          (b"k" * 513 + b"\n", "longer than 512"), (B + b"\nother\n", "more than the key"),
                          (B + b"\n\n" + B + b"\n", "more than the key"), (B + b"\n# " + B + b"\n", "more than the key"),
                          (B + b"\n" * 4096, "larger than 4096")):
            f.write_bytes(data)
            self.assertIn(why, self.refused(f), data[:60])

    def test_not_a_readable_file(self):
        self.assertIn("not found", self.refused(self.d / "missing"))
        self.assertIn("not a regular file", self.refused(self.d))
        f = self.d / "key"
        f.write_bytes(B)
        f.chmod(0)
        if os.geteuid():   # root reads it anyway
            self.assertIn("cannot be read", self.refused(f))

    def test_an_empty_option_value_is_not_no_key(self):
        args = cli.build_parser().parse_args(["serve", "--qwen4", "--api-key-file", ""])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli._api_key_file(args)


if __name__ == "__main__":
    unittest.main()
