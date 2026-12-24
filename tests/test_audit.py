import csv
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from scalar_attention_audit import audit, project_values, routing_bound

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
NATIVE = PAPER / "results" / "native.npz"


class Tests(unittest.TestCase):
    def test_reference_input(self):
        with np.load(NATIVE, allow_pickle=False) as arrays:
            rows = audit(arrays["P"], arrays["V"], arrays["D"], relative=0.2)
        with (PAPER / "results/native.csv").open() as f:
            expected = [r for r in csv.DictReader(f) if
                        tuple(r[x] for x in ["model", "layer", "book", "window"]) ==
                        ("mini", "2", "11", "81")]
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(expected), 4)
        for result, ref in zip(rows, expected):
            self.assertEqual(result["head"], int(ref["head"]))
            self.assertAlmostEqual(result["mean_tv"]["lower"], float(ref["layered_tv"]))
            self.assertAlmostEqual(result["single"]["lower"], float(ref["single_lower"]))
            self.assertAlmostEqual(result["compensated"]["lower"], float(ref["joint_lower"]))
        self.assertEqual(rows[0]["compensated"]["status"], "ruled_out")
        self.assertEqual(rows[2]["mean_tv"]["status"], "ruled_out")
        self.assertEqual(rows[2]["single"]["status"], "unresolved")

    def test_uniform_and_repeated_copy(self):
        p = np.ones((8, 4)) / 4
        self.assertEqual(audit(p)[0]["mean_tv"]["status"], "uniform_fits")
        for n in [1, 2, 4]:
            self.assertAlmostEqual(routing_bound(np.repeat(np.eye(3), n, axis=0)), 1/6)
        silent = np.array([[1,0,0,0], [0,1,0,0], [0,0,.5,.5]])
        self.assertEqual(audit(silent, tv=.01)[0]["mean_tv"]["status"], "unresolved")

    def test_projection(self):
        rng = np.random.default_rng(413)
        p = rng.dirichlet(np.ones(5), (2, 7))
        v = rng.normal(size=(2, 5, 3))
        w = rng.normal(size=(13, 6))
        V = project_values(v, w)
        D = (p @ v).transpose(1, 0, 2).reshape(7, 6) @ w.T + .35
        np.testing.assert_allclose((p @ V).sum(0) + .35, D)
        self.assertEqual(len(audit(p, V, D)), 2)
        with self.assertRaisesRegex(ValueError, "bias"):
            audit(p, V, D * .01)

    def test_compensation(self):
        # Swapping the two heads' routing preserves D and makes head 1 uniform.
        P = np.stack([np.eye(16), np.ones((16,16)) / 16])
        V = np.stack([np.eye(16), np.eye(16)])
        a = audit(P, V, head=1)[0]
        self.assertEqual(a["single"]["status"], "ruled_out")
        self.assertEqual(a["compensated"]["lower"], 0)
        self.assertEqual(a["compensated"]["status"], "unresolved")

    def test_inputs(self):
        for bad in [np.array([[-.01,1.01]]), np.array([[np.nan]]), np.zeros((3,3)),
                    np.ones((1,3,4,1)), np.ones((0,2,2)), np.array([[1j]])]:
            with self.assertRaises(ValueError):
                audit(bad)
        for opts in [dict(head=0),dict(tv=-.1),dict(relative=np.inf),
                     dict(V=np.zeros((3,4))),dict(D=np.eye(3))]:
            with self.assertRaises(ValueError):
                audit(np.eye(3), **opts)

    def test_cli(self):
        args = [sys.executable, "-B", "-m", "scalar_attention_audit", str(NATIVE),
                "--head", "1", "--relative", ".2", "--json"]
        rows = json.loads(subprocess.check_output(args, cwd=ROOT))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["compensated"]["status"], "ruled_out")

    def test_paper_snapshot(self):
        for line in (PAPER / "SHA256SUMS.txt").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            self.assertEqual(digest, hashlib.sha256((PAPER / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
