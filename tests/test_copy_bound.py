"""Proposition 18. Exact certificate, data integrity and a direct softmax check."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


PAPER = Path(__file__).resolve().parents[1] / "paper"
DATA = PAPER / "results" / "mini_blocks.csv"
VERIFY = [sys.executable, "-IBS", str(PAPER / "copy_bound.py")]


class CopyBoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with DATA.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            cls.header = next(rows)
            cls.row, = (r for r in rows if r[:6] == "mini 2 2 1661 15 2".split())

    def test_certificate(self):
        result = subprocess.check_output([*VERIFY, str(DATA)], text=True)
        self.assertIn("all 16 normalized CSV entries", result)
        self.assertIn("all 24 orders require N >= 151,552,772,968", result)
        self.assertIn("52 copies per symbol suffice at mean TV < 0.010709", result)

    def test_reject_mismatched_data(self):
        bad = self.row.copy()
        bad[self.header.index("matrix")] = " ".join(["1"] * 16)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "example.csv"
            for rows, message in [([bad], "Rounding failed"),
                                  ([self.row, self.row], "Target must be unique")]:
                with path.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows([self.header, *rows])
                result = subprocess.run([*VERIFY, str(path)], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_free_queries_directly(self):
        # Evaluate the 208 actual logits on the archived block.
        # This numerical regression is separate from the interval proof.
        matrix = np.array(self.row[self.header.index("matrix")].split(), dtype=float)
        target = matrix.reshape(4, 4)
        target /= target.sum(axis=1, keepdims=True)
        keys = []
        for i, sign in enumerate((-1, 1)):
            z = target[i+2].copy()
            z[0] -= 1/47 - z[1]
            z[1] = 1/47
            w = (48*z - 1)/25
            keys.append(sign*(12 + np.log(target[i])/10000))
            keys.extend([sign*(12 + np.log(w))]*25)
        self.assertEqual(np.shape(keys), (52, 4))
        logits = np.array([-10000, 10000, -1, 1])[:, None, None] * np.array(keys)
        scores = np.exp(logits - logits.max(axis=(1, 2), keepdims=True))
        q = scores.sum(axis=1) / scores.sum(axis=(1, 2))[:, None]
        self.assertLess(np.abs(q - target).sum()/8, 0.010709)


if __name__ == "__main__":
    unittest.main()
