"""Reproduce the exact notebook bytes measured in eight *rejected* development studies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("V70_REPO", str(HERE.parents[3])))
BASE = REPO / "Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"


class HistoricalNotebookTests(unittest.TestCase):
    def test_receipt_notebook_hashes(self):
        experiments = [
            ("cold", "rebuild.py", dict(pulse="pulse-fa2", coast="coast-fa2", coast2="coast2-fa1",
                                        coast3="coast3-fa1", reset="reset-fa2")),
            ("recovery", "build.py", dict(overlay="fitted-fa2", econ="econ-fa2", timing="timing-fa2")),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            for lane, builder, arms in experiments:
                directory = HERE / "experiments" / lane
                for arm, name in arms.items():
                    with self.subTest(lane=lane, arm=arm):
                        receipt = json.loads((directory / f"{name}.json").read_bytes())
                        artifact = Path(temp_dir) / f"{lane}-{arm}.ipynb"
                        subprocess.run([sys.executable, str(directory / builder), str(BASE), arm,
                                        str(artifact)], check=True)
                        self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), receipt["sha256"])


if __name__ == "__main__":
    unittest.main()
