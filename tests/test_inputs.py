"""Verify the input pins and rejection of changed files without downloading data."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
FETCH = ROOT / "tools" / "fetch_pinned.py"


class InputTests(unittest.TestCase):
    def test_all_model_urls_use_a_commit(self):
        pinned = runpy.run_path(str(FETCH))["pinned"]
        sources = runpy.run_path(str(ROOT / "paper" / "fetch.py"))["items"]
        self.assertEqual(len(sources), 8)
        for name, (url, _) in sources.items():
            with self.subTest(name=name):
                if name in {"11.txt", "1342.txt", "1661.txt"}:
                    self.assertEqual(pinned(url), url)
                else:
                    self.assertRegex(pinned(url), r"/resolve/[0-9a-f]{40}/")
                    self.assertEqual(pinned(url).split("/")[-1], url.split("/")[-1])
        with self.assertRaises(ValueError):
            pinned("https://example.org/model")

    def test_never_overwrite_a_changed_input(self):
        first = next(iter(runpy.run_path(str(ROOT / "paper" / "fetch.py"))["items"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / first
            path.write_bytes(b"mismatch")
            log = io.StringIO()
            with patch.object(sys, "argv", [str(FETCH), "--inputs", folder]), \
                    patch("urllib.request.urlopen") as network, \
                    contextlib.redirect_stderr(log), self.assertRaises(SystemExit) as failure:
                runpy.run_path(str(FETCH), run_name="__main__")
            self.assertEqual(failure.exception.code, 2)
            network.assert_not_called()
            self.assertIn(first, log.getvalue())
            self.assertEqual(path.read_bytes(), b"mismatch")


if __name__ == "__main__":
    unittest.main()
