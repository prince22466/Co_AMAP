"""Reassemble checked gzip parts and restore the exact original experiment files."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def restore(root=HERE):
    for name, spec in json.loads((root / "artifacts.json").read_text()).items():
        blocks = []
        for part in spec["parts"]:
            block = (root / part["path"]).read_bytes()
            if hashlib.sha256(block).hexdigest() != part["sha256"]:
                raise ValueError(f'part hash mismatch: {part["path"]}')
            blocks.append(block)
        packed = b"".join(blocks)
        if hashlib.sha256(packed).hexdigest() != spec["gzip_sha256"]:
            raise ValueError(f"gzip hash mismatch: {name}")
        content = gzip.decompress(packed)
        if len(content) != spec["bytes"] or hashlib.sha256(content).hexdigest() != spec["sha256"]:
            raise ValueError(f"original hash mismatch: {name}")
        path = root / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"refusing to overwrite differing local artifact: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
        print(f"Verified {name}")

if __name__ == "__main__":
    restore()
