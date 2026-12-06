"""Loader for an independently retrieved official Kaggle metric.

This is NOT the official metric implementation. No approximate fallback.
Download the official notebook with:
    kaggle kernels pull metric/squares-in-squares -p official_source -m
Review the source and record its SHA-256 before executing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import tempfile


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_metric(path, expected_sha256):
    path = Path(path)
    if sha256(path).lower() != expected_sha256.lower():
        raise ValueError("Official source checksum mismatch")
    if path.suffix == ".ipynb":
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n\n".join(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "metric.py"
            script.write_text(source, encoding="utf-8")
            namespace = runpy.run_path(str(script))
    elif path.suffix == ".py":
        namespace = runpy.run_path(str(path))
    else:
        raise ValueError("Expected reviewed .ipynb or .py source")
    score = namespace.get("score")
    if not callable(score):
        raise RuntimeError("Official source does not expose score(); inspect its API")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    load_metric(args.source, args.sha256)
    print("Official score callable loaded; scoring parity not yet established.")
