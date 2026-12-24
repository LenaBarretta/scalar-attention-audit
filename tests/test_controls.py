"""Check the comparison archive and its offline verifier in both CI jobs."""
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest


CONTROLS = Path(__file__).resolve().parents[1] / "paper" / "controls"


class ControlTests(unittest.TestCase):
    def test_checksums(self):
        entries = (CONTROLS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        expected = {name: digest for digest, name in (line.split("  ", 1) for line in entries)}
        self.assertEqual(len(entries), 14)
        self.assertEqual(len(expected), len(entries))
        for name, digest in expected.items():
            with self.subTest(name=name):
                data = (CONTROLS / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_control_data_and_rational_examples(self):
        report = subprocess.check_output(
            [sys.executable, "-IBS", str(CONTROLS / "verify.py")], text=True
        )
        self.assertIn("Totals: (865, 867, 273, 217)", report)
        self.assertIn("d4_paired output better than mix4: 69", report)
        self.assertIn("PASS: rational constants.", report)


if __name__ == "__main__":
    unittest.main()
