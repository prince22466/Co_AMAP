"""Lossless reconstruction of the complete recorded model and training/verification artifacts."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent

def restore(root=HERE):
    manifest = json.loads((root / "artifacts.json").read_text())
    blocks = []
    for part in manifest["parts"]:
        block = (root / part["path"]).read_bytes()
        if len(block) != part["bytes"] or hashlib.sha256(block).hexdigest() != part["sha256"]:
            raise ValueError(f'part mismatch: {part["path"]}')
        blocks.append(block)
    payload = b"".join(blocks)
    if hashlib.sha256(payload).hexdigest() != manifest["zip_sha256"]:
        raise ValueError("archive hash mismatch")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if set(archive.namelist()) != set(manifest["files"]) or len(archive.namelist()) != len(manifest["files"]):
            raise ValueError("artifact archive listing mismatch")
        for name, spec in manifest["files"].items():
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"invalid artifact path: {name}")
            content = archive.read(name)
            if len(content) != spec["bytes"] or hashlib.sha256(content).hexdigest() != spec["sha256"]:
                raise ValueError(f"file mismatch: {name}")
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"refusing to overwrite differing local artifact: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(content)
            print(f"Verified {name}")

if __name__ == "__main__":
    restore()
