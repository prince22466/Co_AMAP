"""Decode the committed gzip artifacts and verify their exact original hashes."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def restore(root=HERE):
    manifest = json.loads((root / "artifacts.json").read_text(encoding="utf-8"))
    for name, spec in manifest.items():
        path = root / name
        raw = (root / spec["gzip"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["gzip_sha256"]:
            raise ValueError(f"compressed artifact hash mismatch: {name}")
        content = gzip.decompress(raw)
        digest = hashlib.sha256(content).hexdigest()
        if len(content) != spec["bytes"] or digest != spec["sha256"]:
            raise ValueError(f"decoded artifact hash mismatch: {name}")
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"refusing to overwrite differing local artifact: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
        print(f"Verified {name}: {digest}")

if __name__ == "__main__":
    restore()
