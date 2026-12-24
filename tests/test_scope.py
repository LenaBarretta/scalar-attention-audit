"""The numerical decisions concern unmasked replacements, even for masked inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scalar_attention_audit import audit


ROOT = Path(__file__).resolve().parents[1]


class ReplacementScopeTests(unittest.TestCase):
    def test_causal_scalar_head(self):
        # q_i = 1 and k_j = 5j, with a causal mask. Subtract 5i for stability.
        keys = 5.0 * np.arange(64)
        p = np.exp(np.where(keys <= keys[:, None], keys - keys[:, None], -np.inf))
        p /= p.sum(axis=1, keepdims=True)
        result, = audit(p)
        self.assertIn("unmasked", result["replacement_scope"])
        self.assertIn("causal mask", result["warnings"][0])
        self.assertEqual(result["mean_tv"]["status"], "ruled_out")
        self.assertAlmostEqual(result["mean_tv"]["lower"], 0.8665400679712769)

    def test_copy_and_dense_heads(self):
        p = np.stack([np.eye(8), np.full((8, 8), 1 / 8)])
        copy, dense = audit(p)
        self.assertIn("copying", copy["warnings"][0])
        self.assertEqual(copy["mean_tv"]["status"], "ruled_out")
        self.assertEqual(dense["warnings"], [])
        self.assertEqual(dense["mean_tv"]["status"], "uniform_fits")
        self.assertEqual(audit(p, head=2), [dense])

    def test_exact_square_pattern_only(self):
        tiny = np.eye(3)
        tiny[0, 2] = 1e-20
        for p in [np.eye(1), np.eye(3, 4), tiny]:
            result, = audit(p)
            self.assertEqual(result["warnings"], [])
            self.assertIn("unmasked", result["replacement_scope"])

    def test_cli_scopes_warnings_to_affected_heads(self):
        p = np.stack([np.full((8, 8), 1 / 8), np.eye(8)])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "heads.npy"
            np.save(path, p)
            cmd = [sys.executable, "-B", "-m", "scalar_attention_audit", str(path)]
            text = subprocess.check_output(cmd, cwd=ROOT, text=True)
            self.assertIn("Warning for head 2.", text)
            self.assertNotIn("Warning for head 1.", text)
            dense = subprocess.check_output([*cmd, "--head", "1"], cwd=ROOT, text=True)
            self.assertIn("unmasked", dense)
            self.assertNotIn("Warning", dense)
            raw = subprocess.check_output([*cmd, "--json"], cwd=ROOT, text=True)
            self.assertEqual(json.loads(raw), audit(p))


if __name__ == "__main__":
    unittest.main()
